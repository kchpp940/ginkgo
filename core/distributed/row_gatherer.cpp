// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/distributed/row_gatherer.hpp"

#include <algorithm>
#include <numeric>

#include <ginkgo/core/base/dense_cache.hpp>
#include <ginkgo/core/base/event.hpp>
#include <ginkgo/core/base/precision_dispatch.hpp>
#include <ginkgo/core/distributed/dense_communicator.hpp>
#include <ginkgo/core/distributed/neighborhood_communicator.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/matrix/dense.hpp>

#include "core/base/dispatch_helper.hpp"
#include "core/base/event_kernels.hpp"

namespace gko {
namespace experimental {
namespace distributed {


namespace event {
namespace {
GKO_REGISTER_OPERATION(record_event, event::record_event);
}
}  // namespace event


template <typename LocalIndexType>
mpi::request RowGatherer<LocalIndexType>::apply_async(ptr_param<const LinOp> b,
                                                      ptr_param<LinOp> x) const
{
    return apply_async(b, x, send_cache_);
}


template <typename LocalIndexType>
mpi::request RowGatherer<LocalIndexType>::apply_async(
    ptr_param<const LinOp> b, ptr_param<LinOp> x,
    gko::detail::GenericDenseCache& workspace) const
{
    auto ev = this->apply_prepare(b, workspace);
    return this->apply_finalize(b, x, ev, workspace);
}

template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event>
RowGatherer<LocalIndexType>::apply_prepare(ptr_param<const LinOp> b) const
{
    return apply_prepare(b, send_cache_);
}

template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event>
RowGatherer<LocalIndexType>::apply_prepare(
    ptr_param<const LinOp> b, gko::detail::GenericDenseCache& workspace) const
{
    std::shared_ptr<const gko::detail::Event> ev = nullptr;
    auto exec = this->get_executor();
    auto use_host_buffer =
        mpi::requires_host_buffer(exec, coll_comm_->get_base_communicator());
    auto mpi_exec = use_host_buffer ? exec->get_master() : exec;

    // dispatch global vector
    run<Vector,
        double, float, std::complex<double>, std::complex<float>>(
        make_temporary_clone(exec, b).get(), [&](const auto* b_global) {
            using ValueType =
                typename std::decay_t<decltype(*b_global)>::value_type;
            auto b_local = b_global->get_local_vector();

            dim<2> send_size(coll_comm_->get_send_size(),
                             b_local->get_size()[1]);
            auto send_buffer =
                workspace.get<ValueType>(mpi_exec, send_size);
            b_local->row_gather(&send_idxs_, send_buffer);
            b_local->get_executor()->run(event::make_record_event(ev));
        });
    return ev;
}


template <typename LocalIndexType>
mpi::request RowGatherer<LocalIndexType>::apply_finalize(
    ptr_param<const LinOp> b, ptr_param<LinOp> x,
    std::shared_ptr<const gko::detail::Event> ev) const
{
    auto req = apply_finalize(b, x, ev, send_cache_);
    return req;
}

template <typename LocalIndexType>
mpi::request RowGatherer<LocalIndexType>::apply_finalize(
    ptr_param<const LinOp> b, ptr_param<LinOp> x,
    std::shared_ptr<const gko::detail::Event> ev,
    gko::detail::GenericDenseCache& workspace) const
{
    mpi::request req;

    auto exec = this->get_executor();
    auto use_host_buffer =
        mpi::requires_host_buffer(exec, coll_comm_->get_base_communicator());
    auto mpi_exec = use_host_buffer ? exec->get_master() : exec;

    GKO_THROW_IF_INVALID(
        !use_host_buffer || mpi_exec->memory_accessible(x->get_executor()),
        "The receive buffer uses device memory, but MPI support of device "
        "memory is not available or host buffer were explicitly requested. "
        "Please provide a host buffer or enable MPI support for device "
        "memory.");

    // dispatch global vector
    run<Vector,
        double, float, std::complex<double>, std::complex<float>>(
        make_temporary_clone(exec, b).get(), [&](const auto* b_global) {
            using ValueType =
                typename std::decay_t<decltype(*b_global)>::value_type;
            // dispatch local vector with the same precision as the global
            // vector
            distributed::precision_dispatch<ValueType>(
                [&](auto* x_global) {
                    auto b_local = b_global->get_local_vector();

                    dim<2> send_size(coll_comm_->get_send_size(),
                                     b_local->get_size()[1]);
                    auto send_buffer =
                        workspace.get<ValueType>(mpi_exec, send_size);

                    auto recv_ptr = x_global->get_local_values();
                    auto send_ptr = send_buffer->get_values();
                    ev->synchronize();
                    mpi::contiguous_type type(
                        b_local->get_size()[1],
                        mpi::type_impl<ValueType>::get_type());
                    req = coll_comm_->i_all_to_all_v(
                        mpi_exec, send_ptr, type.get(), recv_ptr, type.get());
                },
                x.get());
        });
    return req;
}


template <typename LocalIndexType>
mpi::request RowGatherer<LocalIndexType>::apply_async_batched(
    const std::vector<ptr_param<const LinOp>>& batch_b,
    const std::vector<ptr_param<LinOp>>& batch_x) const
{
    GKO_THROW_IF_INVALID(batch_b.size() == batch_x.size(),
                         "batch_b and batch_x must have the same size");
    GKO_THROW_IF_INVALID(!batch_b.empty(), "batch must not be empty");
    auto ev = this->apply_prepare_batched(batch_b, send_cache_);
    return this->apply_finalize_batched(batch_b, batch_x, ev, send_cache_);
}


template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event>
RowGatherer<LocalIndexType>::apply_prepare_batched(
    const std::vector<ptr_param<const LinOp>>& batch_b,
    gko::detail::GenericDenseCache& workspace) const
{
    std::shared_ptr<const gko::detail::Event> ev = nullptr;
    auto exec = this->get_executor();
    auto use_host_buffer =
        mpi::requires_host_buffer(exec, coll_comm_->get_base_communicator());
    auto mpi_exec = use_host_buffer ? exec->get_master() : exec;

    GKO_THROW_IF_INVALID(!batch_b.empty(), "batch must not be empty");

    run<Vector,
        double, float, std::complex<double>, std::complex<float>>(
        make_temporary_clone(exec, batch_b[0].get()).get(),
        [&](const auto* b0_global) {
            using ValueType =
                typename std::decay_t<decltype(*b0_global)>::value_type;
            size_type total_cols = 0;
            std::vector<size_type> col_offsets(batch_b.size());
            std::vector<size_type> ncols_list(batch_b.size());
            for (size_t i = 0; i < batch_b.size(); ++i) {
                auto b_global = gko::as<
                    Vector<ValueType>>(batch_b[i].get());
                auto ncols =
                    b_global->get_local_vector()->get_size()[1];
                col_offsets[i] = total_cols;
                ncols_list[i] = ncols;
                total_cols += ncols;
            }

            dim<2> send_size(coll_comm_->get_send_size(), total_cols);
            auto send_buffer =
                workspace.get<ValueType>(mpi_exec, send_size);

            for (size_t i = 0; i < batch_b.size(); ++i) {
                auto b_global = gko::as<
                    Vector<ValueType>>(batch_b[i].get());
                auto b_local = b_global->get_local_vector();
                auto ncols = ncols_list[i];
                auto sub_view = send_buffer->create_submatrix(
                    span{size_type(0),
                         size_type(coll_comm_->get_send_size())},
                    span{col_offsets[i],
                         col_offsets[i] + ncols});
                b_local->row_gather(&send_idxs_, sub_view.get());
            }
            mpi_exec->run(event::make_record_event(ev));
        });
    return ev;
}


template <typename LocalIndexType>
mpi::request RowGatherer<LocalIndexType>::apply_finalize_batched(
    const std::vector<ptr_param<const LinOp>>& batch_b,
    const std::vector<ptr_param<LinOp>>& batch_x,
    std::shared_ptr<const gko::detail::Event> ev,
    gko::detail::GenericDenseCache& workspace) const
{
    mpi::request req;
    auto exec = this->get_executor();
    auto use_host_buffer =
        mpi::requires_host_buffer(exec, coll_comm_->get_base_communicator());
    auto mpi_exec = use_host_buffer ? exec->get_master() : exec;

    GKO_THROW_IF_INVALID(!batch_b.empty(), "batch must not be empty");

    run<Vector,
        double, float, std::complex<double>, std::complex<float>>(
        make_temporary_clone(exec, batch_b[0].get()).get(),
        [&](const auto* b0_global) {
            using ValueType =
                typename std::decay_t<decltype(*b0_global)>::value_type;

            size_type total_cols = 0;
            std::vector<size_type> col_offsets(batch_b.size());
            std::vector<size_type> ncols_list(batch_b.size());
            for (size_t i = 0; i < batch_b.size(); ++i) {
                auto b_global = gko::as<
                    Vector<ValueType>>(batch_b[i].get());
                auto ncols =
                    b_global->get_local_vector()->get_size()[1];
                col_offsets[i] = total_cols;
                ncols_list[i] = ncols;
                total_cols += ncols;
            }

            dim<2> send_size(coll_comm_->get_send_size(), total_cols);
            auto send_buffer =
                workspace.get<ValueType>(mpi_exec, send_size);

            dim<2> recv_size(coll_comm_->get_recv_size(), total_cols);
            auto recv_buffer =
                matrix::Dense<ValueType>::create(mpi_exec, recv_size);

            ev->synchronize();
            mpi::contiguous_type type(
                total_cols,
                mpi::type_impl<ValueType>::get_type());
            req = coll_comm_->i_all_to_all_v(
                mpi_exec, send_buffer->get_values(), type.get(),
                recv_buffer->get_values(), type.get());

            req.wait();

            for (size_t i = 0; i < batch_x.size(); ++i) {
                auto x_local = gko::as<
                    matrix::Dense<ValueType>>(batch_x[i].get());
                auto recv_sub = recv_buffer->create_submatrix(
                    span{size_type(0),
                         size_type(coll_comm_->get_recv_size())},
                    span{col_offsets[i],
                         col_offsets[i] + ncols_list[i]});
                x_local->copy_from(recv_sub.get());
            }
        });
    return req;
}


template <typename LocalIndexType>
HaloLayout<LocalIndexType> RowGatherer<LocalIndexType>::build_halo_layout(
    const std::vector<ptr_param<const LinOp>>& batch_b,
    const array<comm_index_type>& remote_targets,
    const array<int64>& access_counts,
    const std::vector<size_type>& row_block_sizes,
    const std::vector<size_type>& rhs_num_cols) const
{
    GKO_THROW_IF_INVALID(rhs_num_cols.size() == batch_b.size(),
                         "rhs_num_cols must match batch_b size");
    const auto n_remote = remote_targets.get_size();
    GKO_THROW_IF_INVALID(row_block_sizes.size() == n_remote,
                         "row_block_sizes must match remote_targets size");
    HaloLayout<LocalIndexType> layout;
    const auto n_rhs = static_cast<size_type>(batch_b.size());
    layout.num_remote_ranks = n_remote;
    layout.original_row_block_sizes = row_block_sizes;

    std::vector<comm_index_type> ranks(remote_targets.get_const_data(),
                                       remote_targets.get_const_data() +
                                           n_remote);
    std::vector<int64> freqs(access_counts.get_const_data(),
                             access_counts.get_const_data() + n_remote);

    std::vector<size_type> order(n_remote);
    std::iota(order.begin(), order.end(), size_type(0));
    std::stable_sort(order.begin(), order.end(),
                     [&](size_type a, size_type b) {
                         return freqs[a] > freqs[b];
                     });

    layout.remote_ranks.resize(n_remote);
    layout.access_frequencies.resize(n_remote);
    layout.row_offsets.resize(n_remote + 1, 0);
    for (size_type i = 0; i < n_remote; ++i) {
        const auto seg = order[i];
        layout.remote_ranks[i] = ranks[seg];
        layout.access_frequencies[i] = freqs[seg];
        layout.row_offsets[i + 1] =
            layout.row_offsets[i] + row_block_sizes[seg];
    }

    layout.rhs_col_group.resize(n_remote);
    for (size_type i = 0; i < n_remote; ++i) {
        layout.rhs_col_group[i].resize(n_rhs);
        std::iota(layout.rhs_col_group[i].begin(),
                  layout.rhs_col_group[i].end(), size_type(0));
    }

    layout.rhs_num_cols = rhs_num_cols;
    size_type total_cols = 0;
    for (size_type i = 0; i < n_rhs; ++i) {
        total_cols += rhs_num_cols[i];
    }
    layout.col_to_rhs_and_local.resize(total_cols);
    layout.rhs_col_to_new.resize(n_rhs);
    size_type new_col = 0;
    for (size_type i = 0; i < n_rhs; ++i) {
        const auto ncols = rhs_num_cols[i];
        layout.rhs_col_to_new[i].resize(ncols);
        for (size_type j = 0; j < ncols; ++j) {
            layout.col_to_rhs_and_local[new_col] = {i, j};
            layout.rhs_col_to_new[i][j] = new_col;
            ++new_col;
        }
    }
    return layout;
}


template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event>
RowGatherer<LocalIndexType>::apply_prepare_batched(
    const std::vector<ptr_param<const LinOp>>& batch_b,
    const HaloLayout<LocalIndexType>& layout,
    gko::detail::GenericDenseCache& workspace) const
{
    std::shared_ptr<const gko::detail::Event> ev = nullptr;
    auto exec = this->get_executor();
    auto use_host_buffer =
        mpi::requires_host_buffer(exec, coll_comm_->get_base_communicator());
    auto mpi_exec = use_host_buffer ? exec->get_master() : exec;

    GKO_THROW_IF_INVALID(!batch_b.empty(), "batch must not be empty");
    GKO_THROW_IF_INVALID(
        layout.rhs_num_cols.size() == batch_b.size(),
        "HaloLayout rhs_num_cols must match batch_b size");

    run<Vector,
        double, float, std::complex<double>, std::complex<float>>(
        make_temporary_clone(exec, batch_b[0].get()).get(),
        [&](const auto* b_global) {
            using ValueType =
                typename std::decay_t<decltype(*b_global)>::value_type;
            auto b_local = b_global->get_local_vector();

            dim<2> send_size(coll_comm_->get_send_size(),
                             b_local->get_size()[1]);
            auto send_buffer =
                workspace.get<ValueType>(mpi_exec, send_size);
            b_local->row_gather(&send_idxs_, send_buffer);
            b_local->get_executor()->run(event::make_record_event(ev));
        });
    return ev;
}


template <typename LocalIndexType>
mpi::request RowGatherer<LocalIndexType>::apply_finalize_batched(
    const std::vector<ptr_param<const LinOp>>& batch_b,
    ptr_param<LinOp> recv_out,
    const HaloLayout<LocalIndexType>& layout,
    std::shared_ptr<const gko::detail::Event> ev,
    gko::detail::GenericDenseCache& workspace) const
{
    mpi::request req;
    auto exec = this->get_executor();
    auto use_host_buffer =
        mpi::requires_host_buffer(exec, coll_comm_->get_base_communicator());
    auto mpi_exec = use_host_buffer ? exec->get_master() : exec;

    GKO_THROW_IF_INVALID(!batch_b.empty(), "batch must not be empty");
    GKO_THROW_IF_INVALID(
        layout.rhs_num_cols.size() == batch_b.size(),
        "HaloLayout rhs_num_cols must match batch_b size");

    run<Vector,
        double, float, std::complex<double>, std::complex<float>>(
        make_temporary_clone(exec, batch_b[0].get()).get(),
        [&](const auto* b0_global) {
            using ValueType =
                typename std::decay_t<decltype(*b0_global)>::value_type;

            size_type total_cols = 0;
            for (size_t i = 0; i < batch_b.size(); ++i) {
                total_cols += layout.rhs_num_cols[i];
            }

            dim<2> send_size(coll_comm_->get_send_size(), total_cols);
            auto send_buffer =
                workspace.get<ValueType>(mpi_exec, send_size);

            distributed::precision_dispatch<ValueType>(
                [&](auto* recv_out_global) {
                    auto recv_ptr = recv_out_global->get_local_values();
                    auto send_ptr = send_buffer->get_values();
                    ev->synchronize();
                    mpi::contiguous_type type(
                        total_cols,
                        mpi::type_impl<ValueType>::get_type());
                    req = coll_comm_->i_all_to_all_v(
                        mpi_exec, send_ptr, type.get(), recv_ptr,
                        type.get());
                    req.wait();
                },
                recv_out.get());
        });
    return req;
}


namespace detail {


template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event> apply_prepare(
    const RowGatherer<LocalIndexType>* rg, ptr_param<const LinOp> b)
{
    return rg->apply_prepare(b);
}


template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event> apply_prepare(
    const RowGatherer<LocalIndexType>* rg, ptr_param<const LinOp> b,
    gko::detail::GenericDenseCache& workspace)
{
    return rg->apply_prepare(b, workspace);
}


template <typename LocalIndexType>
mpi::request apply_finalize(const RowGatherer<LocalIndexType>* rg,
                            ptr_param<const LinOp> b, ptr_param<LinOp> x,
                            std::shared_ptr<const gko::detail::Event> ev)
{
    return rg->apply_finalize(b, x, ev);
}


template <typename LocalIndexType>
mpi::request apply_finalize(const RowGatherer<LocalIndexType>* rg,
                            ptr_param<const LinOp> b, ptr_param<LinOp> x,
                            std::shared_ptr<const gko::detail::Event> ev,
                            gko::detail::GenericDenseCache& workspace)
{
    return rg->apply_finalize(b, x, ev, workspace);
}


template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event> apply_prepare_batched(
    const RowGatherer<LocalIndexType>* rg,
    const std::vector<ptr_param<const LinOp>>& batch_b,
    gko::detail::GenericDenseCache& workspace)
{
    return rg->apply_prepare_batched(batch_b, workspace);
}


template <typename LocalIndexType>
mpi::request apply_finalize_batched(
    const RowGatherer<LocalIndexType>* rg,
    const std::vector<ptr_param<const LinOp>>& batch_b,
    const std::vector<ptr_param<LinOp>>& batch_x,
    std::shared_ptr<const gko::detail::Event> ev,
    gko::detail::GenericDenseCache& workspace)
{
    return rg->apply_finalize_batched(batch_b, batch_x, ev, workspace);
}


#define GKO_DECLARE_TEST_APPLY_PREPARE(IndexType)            \
    std::shared_ptr<const gko::detail::Event> apply_prepare( \
        const RowGatherer<IndexType>*, ptr_param<const LinOp>)

#define GKO_DECLARE_TEST_APPLY_PREPARE_WORKSPACE(IndexType)    \
    std::shared_ptr<const gko::detail::Event> apply_prepare(   \
        const RowGatherer<IndexType>*, ptr_param<const LinOp>, \
        gko::detail::GenericDenseCache&)

#define GKO_DECLARE_TEST_APPLY_FINALIZE(IndexType)                            \
    mpi::request apply_finalize(const RowGatherer<IndexType>* rg,             \
                                ptr_param<const LinOp> b, ptr_param<LinOp> x, \
                                std::shared_ptr<const gko::detail::Event> ev)

#define GKO_DECLARE_TEST_APPLY_FINALIZE_WORKSPACE(IndexType)                  \
    mpi::request apply_finalize(const RowGatherer<IndexType>* rg,             \
                                ptr_param<const LinOp> b, ptr_param<LinOp> x, \
                                std::shared_ptr<const gko::detail::Event> ev, \
                                gko::detail::GenericDenseCache&)

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_TEST_APPLY_PREPARE);
GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_TEST_APPLY_PREPARE_WORKSPACE);
GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_TEST_APPLY_FINALIZE);
GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_TEST_APPLY_FINALIZE_WORKSPACE);

#undef GKO_DECLARE_TEST_APPLY_PREPARE
#undef GKO_DECLARE_TEST_APPLY_PREPARE_WORKSPACE
#undef GKO_DECLARE_TEST_APPLY_FINALIZE
#undef GKO_DECLARE_TEST_APPLY_FINALIZE_WORKSPACE


#define GKO_DECLARE_TEST_APPLY_PREPARE_BATCHED(IndexType)                 \
    std::shared_ptr<const gko::detail::Event> apply_prepare_batched(      \
        const RowGatherer<IndexType>*,                                    \
        const std::vector<ptr_param<const LinOp>>&,                       \
        gko::detail::GenericDenseCache&)

#define GKO_DECLARE_TEST_APPLY_FINALIZE_BATCHED(IndexType)                \
    mpi::request apply_finalize_batched(                                  \
        const RowGatherer<IndexType>*,                                    \
        const std::vector<ptr_param<const LinOp>>&,                       \
        const std::vector<ptr_param<LinOp>>&,                             \
        std::shared_ptr<const gko::detail::Event>,                        \
        gko::detail::GenericDenseCache&)

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_TEST_APPLY_PREPARE_BATCHED);
GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_TEST_APPLY_FINALIZE_BATCHED);

#undef GKO_DECLARE_TEST_APPLY_PREPARE_BATCHED
#undef GKO_DECLARE_TEST_APPLY_FINALIZE_BATCHED


}  // namespace detail


template <typename LocalIndexType>
dim<2> RowGatherer<LocalIndexType>::get_size() const
{
    return size_;
}


template <typename LocalIndexType>
std::shared_ptr<const mpi::CollectiveCommunicator>
RowGatherer<LocalIndexType>::get_collective_communicator() const
{
    return coll_comm_;
}


template <typename T>
T global_add(std::shared_ptr<const Executor> exec,
             const mpi::communicator& comm, const T& value)
{
    T result;
    comm.all_reduce(std::move(exec), &value, &result, 1, MPI_SUM);
    return result;
}


template <typename LocalIndexType>
template <typename GlobalIndexType>
RowGatherer<LocalIndexType>::RowGatherer(
    std::shared_ptr<const Executor> exec,
    std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm,
    const index_map<LocalIndexType, GlobalIndexType>& imap)
    : EnablePolymorphicObject<RowGatherer>(exec),
      DistributedBase(coll_comm->get_base_communicator()),
      size_(dim<2>{global_add(exec, coll_comm->get_base_communicator(),
                              imap.get_non_local_size()),
                   imap.get_global_size()}),
      coll_comm_(std::move(coll_comm)),
      send_idxs_(exec),
      send_cache_()
{
    // check that the coll_comm_ and imap have the same recv size
    // the same check for the send size is not possible, since the
    // imap doesn't store send indices
    GKO_THROW_IF_INVALID(
        coll_comm_->get_recv_size() == imap.get_non_local_size(),
        "The collective communicator doesn't match the index map.");

    auto comm = coll_comm_->get_base_communicator();
    auto inverse_comm = coll_comm_->create_inverse();

    auto mpi_exec =
        mpi::requires_host_buffer(exec, coll_comm_->get_base_communicator())
            ? exec->get_master()
            : exec;
    auto temp_remote_local_idxs =
        make_temporary_clone(mpi_exec, &imap.get_remote_local_idxs());

    send_idxs_.set_executor(mpi_exec);
    send_idxs_.resize_and_reset(coll_comm_->get_send_size());
    inverse_comm
        ->i_all_to_all_v(exec, temp_remote_local_idxs->get_const_flat_data(),
                         send_idxs_.get_data())
        .wait();
    send_idxs_.set_executor(exec);
}


template <typename LocalIndexType>
const LocalIndexType* RowGatherer<LocalIndexType>::get_const_send_idxs() const
{
    return send_idxs_.get_const_data();
}


template <typename LocalIndexType>
size_type RowGatherer<LocalIndexType>::get_num_send_idxs() const
{
    return send_idxs_.get_size();
}


template <typename LocalIndexType>
std::unique_ptr<RowGatherer<LocalIndexType>>
RowGatherer<LocalIndexType>::create(std::shared_ptr<const Executor> exec,
                                    mpi::communicator comm)
{
    return std::unique_ptr<RowGatherer>(new RowGatherer(
        std::move(exec),
        mpi::detail::create_default_collective_communicator(comm)));
}


template <typename LocalIndexType>
RowGatherer<LocalIndexType>::RowGatherer(std::shared_ptr<const Executor> exec,
                                         mpi::communicator comm)
    : RowGatherer(std::move(exec),
                  mpi::detail::create_default_collective_communicator(comm))
{}


template <typename LocalIndexType>
std::unique_ptr<RowGatherer<LocalIndexType>>
RowGatherer<LocalIndexType>::create(
    std::shared_ptr<const Executor> exec,
    std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm_template)
{
    return std::unique_ptr<RowGatherer>(
        new RowGatherer(std::move(exec), std::move(coll_comm_template)));
}


template <typename LocalIndexType>
RowGatherer<LocalIndexType>::RowGatherer(
    std::shared_ptr<const Executor> exec,
    std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm_template)
    : EnablePolymorphicObject<RowGatherer>(exec),
      DistributedBase(coll_comm_template->get_base_communicator()),
      coll_comm_(std::move(coll_comm_template)),
      send_idxs_(exec)
{}


template <typename LocalIndexType>
RowGatherer<LocalIndexType>::RowGatherer(RowGatherer&& o) noexcept
    : EnablePolymorphicObject<RowGatherer>(o.get_executor()),
      DistributedBase(o.get_communicator()),
      send_idxs_(o.get_executor())
{
    *this = std::move(o);
}


template <typename LocalIndexType>
RowGatherer<LocalIndexType>& RowGatherer<LocalIndexType>::operator=(
    const RowGatherer& o)
{
    if (this != &o) {
        size_ = o.get_size();
        coll_comm_ = o.coll_comm_;
        send_idxs_ = o.send_idxs_;
    }
    return *this;
}


template <typename LocalIndexType>
RowGatherer<LocalIndexType>& RowGatherer<LocalIndexType>::operator=(
    RowGatherer&& o)
{
    if (this != &o) {
        size_ = std::exchange(o.size_, dim<2>{});
        coll_comm_ = std::exchange(
            o.coll_comm_, mpi::detail::create_default_collective_communicator(
                              o.get_communicator()));
        send_idxs_ = std::move(o.send_idxs_);
    }
    return *this;
}


template <typename LocalIndexType>
RowGatherer<LocalIndexType>::RowGatherer(const RowGatherer& o)
    : EnablePolymorphicObject<RowGatherer>(o.get_executor()),
      DistributedBase(o.get_communicator()),
      send_idxs_(o.get_executor())
{
    *this = o;
}


#define GKO_DECLARE_ROW_GATHERER(IndexType) class RowGatherer<IndexType>

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_ROW_GATHERER);

#undef GKO_DECLARE_ROW_GATHERER


#define GKO_DECLARE_ROW_GATHERER_CONSTRUCTOR(_ltype, _gtype)          \
    RowGatherer<_ltype>::RowGatherer(                                 \
        std::shared_ptr<const Executor> exec,                         \
        std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm, \
        const index_map<_ltype, _gtype>& imap)

GKO_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE(
    GKO_DECLARE_ROW_GATHERER_CONSTRUCTOR);

#undef GKO_DECLARE_ROW_GATHERER_CONSTRUCTOR


}  // namespace distributed
}  // namespace experimental
}  // namespace gko
