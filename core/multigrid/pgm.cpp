// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/multigrid/pgm.hpp"

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/mpi.hpp>
#include <ginkgo/core/base/polymorphic_object.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/distributed/base.hpp>
#include <ginkgo/core/distributed/matrix.hpp>
#include <ginkgo/core/distributed/partition.hpp>
#include <ginkgo/core/distributed/partition_helpers.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/matrix/coo.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/identity.hpp>
#include <ginkgo/core/matrix/row_gatherer.hpp>
#include <ginkgo/core/matrix/sparsity_csr.hpp>

#include "core/base/device_matrix_data_kernels.hpp"
#include "core/base/dispatch_helper.hpp"
#include "core/base/iterator_factory.hpp"
#include "core/base/utils.hpp"
#include "core/components/fill_array_kernels.hpp"
#include "core/components/format_conversion_kernels.hpp"
#include "core/config/config_helper.hpp"
#include "core/distributed/index_map_kernels.hpp"
#include "core/matrix/csr_builder.hpp"
#include "core/multigrid/pgm_kernels.hpp"
#include <ginkgo/core/multigrid/multigrid_level_builder.hpp>
#include "core/base/kernel_declaration.hpp"


namespace gko {
namespace multigrid {
namespace pgm {
namespace {


GKO_REGISTER_OP(pgm, match_edge);
GKO_REGISTER_OP(pgm, count_unagg);
GKO_REGISTER_OP(pgm, renumber);
GKO_REGISTER_OP(pgm, find_strongest_neighbor);
GKO_REGISTER_OP(pgm, assign_to_exist_agg);
GKO_REGISTER_OP(pgm, sort_agg);
GKO_REGISTER_OP(pgm, map_row);
GKO_REGISTER_OP(pgm, map_col);
GKO_REGISTER_OP(components, sort_row_major);
GKO_REGISTER_OP(pgm, count_unrepeated_nnz);
GKO_REGISTER_OP(pgm, compute_coarse_coo);
GKO_REGISTER_OP(components, fill_array);
GKO_REGISTER_OP(components, fill_seq_array);
GKO_REGISTER_OP(components, convert_idxs_to_ptrs);
GKO_REGISTER_OP(pgm, gather_index);


}  // anonymous namespace
}  // namespace pgm
namespace index_map {
namespace {


GKO_REGISTER_OP(index_map, map_to_global);


}
}  // namespace index_map

namespace {


template <typename ValueType, typename IndexType>
std::tuple<std::shared_ptr<matrix::RowGatherer<IndexType>>,
           std::shared_ptr<matrix::SparsityCsr<ValueType, IndexType>>>
build_prolong_restrict_from_agg(std::shared_ptr<const Executor> exec,
                                const gko::array<IndexType>& agg,
                                IndexType num_agg, size_type fine_dim)
{
    auto prolong_op = share(matrix::RowGatherer<IndexType>::create(
        exec, dim<2>{fine_dim, static_cast<size_type>(num_agg)}, agg));
    const IndexType num = agg.get_size();
    gko::array<IndexType> row_idxs(exec, agg);
    array<IndexType> restrict_col_idxs(exec, num);
    array<IndexType> restrict_row_ptrs(exec, num_agg + 1);

    exec->run(pgm::make_fill_seq_array(restrict_col_idxs.get_data(), num));
    exec->run(pgm::make_sort_agg(num, row_idxs.get_data(),
                                  restrict_col_idxs.get_data()));
    exec->run(pgm::make_convert_idxs_to_ptrs(
        row_idxs.get_data(), num, num_agg, restrict_row_ptrs.get_data()));

    auto restrict_mtx =
        share(matrix::SparsityCsr<ValueType, IndexType>::create(
            exec, dim<2>{static_cast<size_type>(num_agg), fine_dim},
            std::move(restrict_col_idxs), std::move(restrict_row_ptrs)));
    return std::make_tuple(prolong_op, restrict_mtx);
}


template <typename ValueType, typename IndexType>
std::shared_ptr<matrix::Csr<ValueType, IndexType>> generate_coarse(
    std::shared_ptr<const Executor> exec,
    const matrix::Csr<ValueType, IndexType>* fine_csr, IndexType num_agg,
    const gko::array<IndexType>& agg, IndexType off_diag_num_agg,
    const gko::array<IndexType>& off_diag_agg)
{
    const auto num = fine_csr->get_size()[0];
    const auto nnz = fine_csr->get_num_stored_elements();
    gko::array<IndexType> row_idxs(exec, nnz);
    gko::array<IndexType> col_idxs(exec, nnz);
    gko::array<ValueType> vals(exec, nnz);
    exec->copy_from(exec, nnz, fine_csr->get_const_values(), vals.get_data());

    if (nnz == 0) {
        return matrix::Csr<ValueType, IndexType>::create(
            exec, dim<2>(num_agg, off_diag_num_agg));
    }

    exec->run(pgm::make_map_row(num, fine_csr->get_const_row_ptrs(),
                                agg.get_const_data(), row_idxs.get_data()));
    exec->run(pgm::make_map_col(nnz, fine_csr->get_const_col_idxs(),
                                off_diag_agg.get_const_data(),
                                col_idxs.get_data()));
    exec->run(pgm::make_sort_row_major(nnz, row_idxs.get_data(),
                                       col_idxs.get_data(), vals.get_data()));
    size_type coarse_nnz = 0;
    exec->run(pgm::make_count_unrepeated_nnz(nnz, row_idxs.get_const_data(),
                                             col_idxs.get_const_data(),
                                             &coarse_nnz));
    auto coarse_coo = matrix::Coo<ValueType, IndexType>::create(
        exec,
        gko::dim<2>{static_cast<size_type>(num_agg),
                    static_cast<size_type>(off_diag_num_agg)},
        coarse_nnz);
    exec->run(pgm::make_compute_coarse_coo(
        nnz, row_idxs.get_const_data(), col_idxs.get_const_data(),
        vals.get_const_data(), coarse_coo->get_device_view()));
    auto coarse_csr = matrix::Csr<ValueType, IndexType>::create(exec);
    coarse_csr->move_from(coarse_coo);
    return std::move(coarse_csr);
}


template <typename ValueType, typename IndexType>
std::shared_ptr<matrix::Csr<ValueType, IndexType>> generate_coarse(
    std::shared_ptr<const Executor> exec,
    const matrix::Csr<ValueType, IndexType>* fine_csr, IndexType num_agg,
    const gko::array<IndexType>& agg)
{
    return generate_coarse(exec, fine_csr, num_agg, agg, num_agg, agg);
}


}  // namespace


template <typename ValueType, typename IndexType>
typename Pgm<ValueType, IndexType>::parameters_type
Pgm<ValueType, IndexType>::parse(const config::pnode& config,
                                 const config::registry& context,
                                 const config::type_descriptor& td_for_child)
{
    auto params = Pgm<ValueType, IndexType>::build();
    config::config_check_decorator config_check(config);
    if (auto& obj = config_check.get("max_iterations")) {
        params.with_max_iterations(config::get_value<unsigned>(obj));
    }
    if (auto& obj = config_check.get("max_unassigned_ratio")) {
        params.with_max_unassigned_ratio(config::get_value<double>(obj));
    }
    if (auto& obj = config_check.get("deterministic")) {
        params.with_deterministic(config::get_value<bool>(obj));
    }
    if (auto& obj = config_check.get("skip_sorting")) {
        params.with_skip_sorting(config::get_value<bool>(obj));
    }

    return params;
}


template <typename ValueType, typename IndexType>
IndexType Pgm<ValueType, IndexType>::generate_aggregates(
    std::shared_ptr<const matrix::Csr<ValueType, IndexType>> local_matrix)
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    using real_type = remove_complex<ValueType>;
    using weight_csr_type = remove_complex<csr_type>;
    agg_.resize_and_reset(local_matrix->get_size()[0]);
    auto exec = this->get_executor();
    const auto num_rows = local_matrix->get_size()[0];
    array<IndexType> strongest_neighbor(this->get_executor(), num_rows);
    array<IndexType> intermediate_agg(this->get_executor(),
                                      parameters_.deterministic * num_rows);

    exec->run(pgm::make_fill_array(agg_.get_data(), agg_.get_size(),
                                   -one<IndexType>()));
    IndexType num_unagg = num_rows;
    IndexType num_unagg_prev = num_rows;
    auto abs_mtx = local_matrix->compute_absolute();
    auto weight_mtx = gko::as<weight_csr_type>(abs_mtx->transpose());
    auto half_scalar = initialize<matrix::Dense<real_type>>({0.5}, exec);
    auto identity = matrix::Identity<real_type>::create(exec, num_rows);
    abs_mtx->apply(half_scalar, identity, half_scalar, weight_mtx);
    auto diag = weight_mtx->extract_diagonal();
    for (int i = 0; i < parameters_.max_iterations; i++) {
        exec->run(pgm::make_find_strongest_neighbor(
            weight_mtx.get(), diag.get(), agg_, strongest_neighbor));
        exec->run(pgm::make_match_edge(strongest_neighbor, agg_));
        exec->run(pgm::make_count_unagg(agg_, &num_unagg));
        if (num_unagg == 0 || num_unagg == num_unagg_prev ||
            num_unagg < parameters_.max_unassigned_ratio * num_rows) {
            break;
        }
        num_unagg_prev = num_unagg;
    }
    if (num_unagg != 0 && parameters_.deterministic) {
        intermediate_agg = agg_;
    }
    if (num_unagg != 0) {
        exec->run(pgm::make_assign_to_exist_agg(weight_mtx.get(), diag.get(),
                                                agg_, intermediate_agg));
    }
    IndexType num_agg = 0;
    exec->run(pgm::make_renumber(agg_, &num_agg));
    return num_agg;
}


#if GINKGO_BUILD_MPI


template <typename ValueType, typename IndexType>
template <typename GlobalIndexType>
array<GlobalIndexType> Pgm<ValueType, IndexType>::communicate_off_diag_agg(
    std::shared_ptr<const experimental::distributed::Matrix<
        ValueType, IndexType, GlobalIndexType>>
        matrix,
    std::shared_ptr<
        experimental::distributed::Partition<IndexType, GlobalIndexType>>
        coarse_partition,
    const array<IndexType>& local_agg)
{
    auto exec = matrix->get_executor();
    const auto comm = matrix->get_communicator();
    auto coll_comm = matrix->row_gatherer_->get_collective_communicator();
    auto total_send_size = coll_comm->get_send_size();
    auto total_recv_size = coll_comm->get_recv_size();
    auto row_gatherer = matrix->row_gatherer_;

    array<IndexType> send_agg(exec, total_send_size);
    exec->run(pgm::make_gather_index(
        send_agg.get_size(), local_agg.get_const_data(),
        row_gatherer->get_const_send_idxs(), send_agg.get_data()));

    // There is no index map on the coarse level yet, so map the local indices
    // to global indices on the coarse level manually
    array<GlobalIndexType> send_global_agg(exec, send_agg.get_size());
    exec->run(index_map::make_map_to_global(
        to_device_const(coarse_partition.get()),
        device_segmented_array<const GlobalIndexType>{}, comm.rank(), send_agg,
        experimental::distributed::index_space::local, send_global_agg));

    array<GlobalIndexType> off_diag_agg(exec, total_recv_size);

    auto use_host_buffer = experimental::mpi::requires_host_buffer(exec, comm);
    array<GlobalIndexType> host_recv_buffer(exec->get_master());
    array<GlobalIndexType> host_send_buffer(exec->get_master());
    if (use_host_buffer) {
        host_recv_buffer.resize_and_reset(total_recv_size);
        host_send_buffer.resize_and_reset(total_send_size);
        exec->get_master()->copy_from(exec, total_send_size,
                                      send_global_agg.get_data(),
                                      host_send_buffer.get_data());
    }

    const auto send_ptr = use_host_buffer ? host_send_buffer.get_const_data()
                                          : send_global_agg.get_const_data();
    auto recv_ptr =
        use_host_buffer ? host_recv_buffer.get_data() : off_diag_agg.get_data();
    exec->synchronize();
    coll_comm
        ->i_all_to_all_v(use_host_buffer ? exec->get_master() : exec, send_ptr,
                         recv_ptr)
        .wait();
    if (use_host_buffer) {
        exec->copy_from(exec->get_master(), total_recv_size, recv_ptr,
                        off_diag_agg.get_data());
    }
    return off_diag_agg;
}


#endif


template <typename ValueType, typename IndexType>
void Pgm<ValueType, IndexType>::generate()
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    using prolong_type = matrix::RowGatherer<IndexType>;
    using restrict_type = matrix::SparsityCsr<ValueType, IndexType>;
    auto exec = this->get_executor();

    auto result = MultigridLevelBuilder<ValueType, IndexType>::convert_to_csr(
        exec, system_matrix_, parameters_.skip_sorting);
    auto pgm_op = result.csr_matrix;
    if (result.was_converted) {
        this->set_fine_op(pgm_op);
    }

#if GINKGO_BUILD_MPI
    if (std::dynamic_pointer_cast<
            const experimental::distributed::DistributedBase>(system_matrix_)) {
        auto convert_fine_op = [&](auto matrix) {
            using global_index_type = typename std::decay_t<
                decltype(*matrix)>::result_type::global_index_type;
            auto exec = as<LinOp>(matrix)->get_executor();
            auto comm = as<experimental::distributed::DistributedBase>(matrix)
                            ->get_communicator();
            auto fine = share(
                experimental::distributed::
                    Matrix<ValueType, IndexType, global_index_type>::create(
                        exec, comm,
                        matrix::Csr<ValueType, IndexType>::create(exec),
                        matrix::Csr<ValueType, IndexType>::create(exec)));
            matrix->convert_to(fine);
            this->set_fine_op(fine);
        };
        auto setup_fine_op = [&](auto matrix) {
            auto diag_csr = std::dynamic_pointer_cast<const csr_type>(
                matrix->get_diag_matrix());
            auto off_diag_csr = std::dynamic_pointer_cast<const csr_type>(
                matrix->get_off_diag_matrix());
            if (!parameters_.skip_sorting || !diag_csr || !off_diag_csr) {
                using global_index_type =
                    typename std::decay_t<decltype(*matrix)>::global_index_type;
                convert_fine_op(
                    as<ConvertibleTo<experimental::distributed::Matrix<
                        ValueType, IndexType, global_index_type>>>(matrix));
            }
        };

        using fst_mtx_type =
            experimental::distributed::Matrix<ValueType, IndexType, IndexType>;
        using snd_mtx_type =
            experimental::distributed::Matrix<ValueType, IndexType, int64>;
        if (auto obj =
                std::dynamic_pointer_cast<const fst_mtx_type>(system_matrix_)) {
            setup_fine_op(obj);
        } else if (auto obj = std::dynamic_pointer_cast<const snd_mtx_type>(
                       system_matrix_)) {
            setup_fine_op(obj);
        } else {
            run<ConvertibleTo, fst_mtx_type, snd_mtx_type>(system_matrix_,
                                                           convert_fine_op);
        }

        auto distributed_setup = [&](auto matrix) {
            using global_index_type =
                typename std::decay_t<decltype(*matrix)>::global_index_type;

            auto exec = gko::as<LinOp>(matrix)->get_executor();
            auto comm =
                gko::as<experimental::distributed::DistributedBase>(matrix)
                    ->get_communicator();
            auto pgm_local_op =
                gko::as<const csr_type>(matrix->get_diag_matrix());
            auto num_agg = this->generate_aggregates(pgm_local_op);

            if (MultigridLevelBuilder<ValueType, IndexType>::
                    handle_empty_if_needed(this, exec, num_agg,
                                           pgm_local_op->get_size()[0],
                                           pgm_local_op)) {
                return;
            }

            auto [prolong_op, restrict_op] =
                build_prolong_restrict_from_agg<ValueType, IndexType>(
                    exec, agg_, num_agg, pgm_local_op->get_size()[0]);
            auto diag_coarse = generate_coarse(exec, pgm_local_op.get(),
                                               num_agg, agg_);

            // create the coarse partition
            auto coarse_local_size =
                static_cast<int64>(diag_coarse->get_size()[0]);
            auto coarse_partition = gko::share(
                experimental::distributed::build_partition_from_local_size<
                    IndexType, global_index_type>(exec, comm,
                                                  coarse_local_size));

            auto off_diag_agg =
                communicate_off_diag_agg(matrix, coarse_partition, agg_);

            auto coarse_imap =
                experimental::distributed::index_map<IndexType,
                                                     global_index_type>(
                    exec, coarse_partition, comm.rank(), off_diag_agg);

            auto off_diag_map = coarse_imap.map_to_local(
                off_diag_agg,
                experimental::distributed::index_space::non_local);

            auto off_diag_csr =
                as<const csr_type>(matrix->get_off_diag_matrix());
            auto result_off_diag_csr = generate_coarse(
                exec, off_diag_csr.get(),
                static_cast<IndexType>(diag_coarse->get_size()[0]), agg_,
                static_cast<IndexType>(coarse_imap.get_non_local_size()),
                off_diag_map);

            auto coarse = share(
                experimental::distributed::
                    Matrix<ValueType, IndexType, global_index_type>::create(
                        exec, comm, std::move(coarse_imap), diag_coarse,
                        result_off_diag_csr));
            auto restrict_distributed = share(
                experimental::distributed::
                    Matrix<ValueType, IndexType, global_index_type>::create(
                        exec, comm,
                        dim<2>(coarse->get_size()[0],
                               gko::as<LinOp>(matrix)->get_size()[0]),
                        restrict_op));
            auto prolong_distributed = share(
                experimental::distributed::
                    Matrix<ValueType, IndexType, global_index_type>::create(
                        exec, comm,
                        dim<2>(gko::as<LinOp>(matrix)->get_size()[0],
                               coarse->get_size()[0]),
                        prolong_op));
            MultigridLevelBuilder<ValueType, IndexType>::finalize_level(
                this, prolong_distributed, coarse, restrict_distributed);
        };

        run<fst_mtx_type, snd_mtx_type>(this->get_fine_op(), distributed_setup);
    } else
#endif  // GINKGO_BUILD_MPI
    {
        auto num_agg = this->generate_aggregates(pgm_op);

        if (MultigridLevelBuilder<ValueType, IndexType>::handle_empty_if_needed(
                this, exec, num_agg, pgm_op->get_size()[0], pgm_op)) {
            return;
        }

        auto [prolong_op, restrict_op] =
            build_prolong_restrict_from_agg<ValueType, IndexType>(
                exec, agg_, num_agg, pgm_op->get_size()[0]);
        auto coarse_op =
            generate_coarse(exec, pgm_op.get(), num_agg, agg_);

        MultigridLevelBuilder<ValueType, IndexType>::finalize_level(
            this, prolong_op, coarse_op, restrict_op);
    }
}


#define GKO_DECLARE_PGM(ValueType, IndexType) class Pgm<ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_PGM);


}  // namespace multigrid
}  // namespace gko
