// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/multigrid/fixed_coarsening.hpp"

#include <algorithm>
#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/polymorphic_object.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/identity.hpp>
#include <ginkgo/core/matrix/row_gatherer.hpp>
#include <ginkgo/core/matrix/sparsity_csr.hpp>

#include "core/base/utils.hpp"
#include "core/components/fill_array_kernels.hpp"
#include "core/matrix/csr_builder.hpp"


namespace gko {
namespace multigrid {
namespace fixed_coarsening {
namespace {


GKO_REGISTER_OPERATION(fill_array, components::fill_array);
GKO_REGISTER_OPERATION(fill_seq_array, components::fill_seq_array);


}  // anonymous namespace
}  // namespace fixed_coarsening


template <typename ValueType, typename IndexType>
void FixedCoarsening<ValueType, IndexType>::generate()
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    using sparsity_type = matrix::SparsityCsr<ValueType, IndexType>;
    using real_type = remove_complex<ValueType>;
    auto exec = this->get_executor();
    const auto num_rows = this->system_matrix_->get_size()[0];

    if (num_rows == 0) {
        auto [empty_prolong, empty_coarse, empty_restrict] =
            multigrid::create_empty_multigrid_level<ValueType, IndexType>(
                exec, num_rows);
        this->set_multigrid_level(empty_prolong, empty_coarse, empty_restrict);
        return;
    }

    const csr_type* fixed_coarsening_op =
        dynamic_cast<const csr_type*>(system_matrix_.get());
    std::shared_ptr<const csr_type> fixed_coarsening_op_shared_ptr{};
    if (!parameters_.skip_sorting || !fixed_coarsening_op) {
        fixed_coarsening_op_shared_ptr = convert_to_with_sorting<csr_type>(
            exec, system_matrix_, parameters_.skip_sorting);
        fixed_coarsening_op = fixed_coarsening_op_shared_ptr.get();
        this->set_fine_op(fixed_coarsening_op_shared_ptr);
    }

    GKO_ASSERT(parameters_.coarse_rows.get_data() != nullptr);
    const size_type coarse_dim = parameters_.coarse_rows.get_size();
    if (coarse_dim == 0) {
        auto [empty_prolong, empty_coarse, empty_restrict] =
            multigrid::create_empty_multigrid_level<ValueType, IndexType>(
                exec, num_rows);
        this->set_multigrid_level(empty_prolong, empty_coarse, empty_restrict);
        return;
    }
    GKO_ASSERT(coarse_dim <= static_cast<size_type>(num_rows));

    gko::array<IndexType> host_coarse_rows(
        exec->get_master(), parameters_.coarse_rows.get_size());
    host_coarse_rows.get_executor()->copy_from(
        parameters_.coarse_rows.get_executor(), coarse_dim,
        parameters_.coarse_rows.get_const_data(), host_coarse_rows.get_data());

    auto host_data = host_coarse_rows.get_data();
    for (size_type i = 0; i < coarse_dim; i++) {
        GKO_ASSERT(host_data[i] >= 0 && host_data[i] < static_cast<IndexType>(num_rows));
    }
    std::sort(host_data, host_data + coarse_dim);
    auto last = std::unique(host_data, host_data + coarse_dim);
    const size_type unique_coarse_dim =
        static_cast<size_type>(last - host_data);
    if (unique_coarse_dim == 0) {
        auto [empty_prolong, empty_coarse, empty_restrict] =
            multigrid::create_empty_multigrid_level<ValueType, IndexType>(
                exec, num_rows);
        this->set_multigrid_level(empty_prolong, empty_coarse, empty_restrict);
        return;
    }

    gko::array<IndexType> normalized_coarse_rows(exec, unique_coarse_dim);
    exec->copy_from(exec->get_master(), unique_coarse_dim, host_data,
                    normalized_coarse_rows.get_data());

    auto fine_dim = system_matrix_->get_size()[0];
    auto restrict_op = share(
        csr_type::create(exec, gko::dim<2>{unique_coarse_dim, fine_dim},
                         unique_coarse_dim,
                         fixed_coarsening_op->get_strategy()));
    exec->copy_from(normalized_coarse_rows.get_executor(), unique_coarse_dim,
                    normalized_coarse_rows.get_const_data(),
                    restrict_op->get_col_idxs());
    exec->run(fixed_coarsening::make_fill_array(restrict_op->get_values(),
                                                unique_coarse_dim,
                                                one<ValueType>()));
    exec->run(
        fixed_coarsening::make_fill_seq_array(restrict_op->get_row_ptrs(),
                                              unique_coarse_dim + 1));

    auto prolong_op = gko::as<csr_type>(share(restrict_op->transpose()));

    auto coarse_matrix =
        share(csr_type::create(exec, gko::dim<2>{unique_coarse_dim, unique_coarse_dim}));
    coarse_matrix->set_strategy(fixed_coarsening_op->get_strategy());
    auto tmp = csr_type::create(exec, gko::dim<2>{fine_dim, unique_coarse_dim});
    tmp->set_strategy(fixed_coarsening_op->get_strategy());
    fixed_coarsening_op->apply(prolong_op, tmp);
    restrict_op->apply(tmp, coarse_matrix);

    this->set_multigrid_level(prolong_op, coarse_matrix, restrict_op);
}


#define GKO_DECLARE_FIXED_COARSENING(ValueType, IndexType) \
    class FixedCoarsening<ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_FIXED_COARSENING);


}  // namespace multigrid
}  // namespace gko
