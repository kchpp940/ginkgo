// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/multigrid/multigrid_level_builder.hpp"

#include <ginkgo/core/base/utils.hpp>

#include "core/base/utils.hpp"


namespace gko {
namespace multigrid {


template <typename ValueType, typename IndexType>
typename MultigridLevelBuilder<ValueType, IndexType>::CsrConversionResult
MultigridLevelBuilder<ValueType, IndexType>::convert_to_csr(
    std::shared_ptr<const Executor> exec,
    std::shared_ptr<const LinOp> system_matrix, bool skip_sorting)
{
    CsrConversionResult result;
    result.csr_matrix =
        std::dynamic_pointer_cast<const csr_type>(system_matrix);
    result.was_converted = false;

    if (!skip_sorting || !result.csr_matrix) {
        result.csr_matrix = convert_to_with_sorting<csr_type>(
            exec, system_matrix, skip_sorting);
        result.was_converted = true;
    }

    return result;
}


template <typename ValueType, typename IndexType>
std::shared_ptr<typename MultigridLevelBuilder<ValueType, IndexType>::csr_type>
MultigridLevelBuilder<ValueType, IndexType>::build_coarse_matrix_galerkin(
    std::shared_ptr<const LinOp> fine_op,
    std::shared_ptr<const LinOp> prolong_op,
    std::shared_ptr<const LinOp> restrict_op)
{
    auto exec = fine_op->get_executor();
    auto coarse_dim = prolong_op->get_size()[1];
    auto fine_dim = fine_op->get_size()[0];

    auto tmp = share(csr_type::create(exec, dim<2>{fine_dim, coarse_dim}));
    auto coarse_matrix =
        share(csr_type::create(exec, dim<2>{coarse_dim, coarse_dim}));

    fine_op->apply(prolong_op, tmp);
    restrict_op->apply(tmp, coarse_matrix);

    return coarse_matrix;
}


#define GKO_DECLARE_MULTIGRID_LEVEL_BUILDER(ValueType, IndexType) \
    class MultigridLevelBuilder<ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_MULTIGRID_LEVEL_BUILDER);


}  // namespace multigrid
}  // namespace gko
