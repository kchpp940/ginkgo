// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/multigrid/fixed_coarsening.hpp"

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

#include <ginkgo/core/multigrid/multigrid_level_builder.hpp>
#include "core/base/utils.hpp"
#include "core/base/kernel_declaration.hpp"
#include "core/components/fill_array_kernels.hpp"
#include "core/components/format_conversion_kernels.hpp"


namespace gko {
namespace multigrid {
namespace fixed_coarsening {
namespace {


GKO_REGISTER_OP(components, fill_array);
GKO_REGISTER_OP(components, fill_seq_array);


}  // anonymous namespace
}  // namespace fixed_coarsening


namespace {


template <typename ValueType, typename IndexType>
std::tuple<std::shared_ptr<matrix::RowGatherer<IndexType>>,
           std::shared_ptr<matrix::SparsityCsr<ValueType, IndexType>>>
build_prolong_restrict_from_coarse_rows(
    std::shared_ptr<const Executor> exec,
    const gko::array<IndexType>& coarse_rows, size_type fine_dim)
{
    auto coarse_dim = coarse_rows.get_size();
    auto prolong_op = share(matrix::RowGatherer<IndexType>::create(
        exec, dim<2>{fine_dim, coarse_dim}, coarse_rows));

    array<IndexType> restrict_row_ptrs(exec, coarse_dim + 1);
    array<IndexType> restrict_col_idxs(exec, coarse_dim);

    exec->copy_from(exec, coarse_dim, coarse_rows.get_const_data(),
                    restrict_col_idxs.get_data());
    exec->run(fixed_coarsening::make_fill_seq_array(
        restrict_row_ptrs.get_data(), coarse_dim + 1));

    auto restrict_mtx = share(matrix::SparsityCsr<ValueType, IndexType>::create(
        exec, dim<2>{coarse_dim, fine_dim}, std::move(restrict_col_idxs),
        std::move(restrict_row_ptrs)));

    return std::make_tuple(prolong_op, restrict_mtx);
}


}  // namespace


template <typename ValueType, typename IndexType>
void FixedCoarsening<ValueType, IndexType>::generate()
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    auto exec = this->get_executor();
    const auto num_rows = this->system_matrix_->get_size()[0];

    auto result = MultigridLevelBuilder<ValueType, IndexType>::convert_to_csr(
        exec, system_matrix_, parameters_.skip_sorting);
    if (result.was_converted) {
        this->set_fine_op(result.csr_matrix);
    }

    GKO_ASSERT(parameters_.coarse_rows.get_data() != nullptr);
    GKO_ASSERT(parameters_.coarse_rows.get_size() > 0);
    auto coarse_dim = parameters_.coarse_rows.get_size();

    if (MultigridLevelBuilder<ValueType, IndexType>::handle_empty_if_needed(
            this, exec, static_cast<IndexType>(coarse_dim), num_rows,
            result.csr_matrix)) {
        return;
    }

    auto [prolong_op, restrict_op] =
        build_prolong_restrict_from_coarse_rows<ValueType, IndexType>(
            exec, parameters_.coarse_rows, num_rows);

    MultigridLevelBuilder<ValueType, IndexType>::build_with_galerkin(
        this, result.csr_matrix, prolong_op, restrict_op);
}


#define GKO_DECLARE_FIXED_COARSENING(ValueType, IndexType) \
    class FixedCoarsening<ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_FIXED_COARSENING);


}  // namespace multigrid
}  // namespace gko
