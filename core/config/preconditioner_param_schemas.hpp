#ifndef GKO_CORE_CONFIG_PRECONDITIONER_PARAM_SCHEMAS_HPP_
#define GKO_CORE_CONFIG_PRECONDITIONER_PARAM_SCHEMAS_HPP_


#include <tuple>
#include <string>

#include "core/config/config_schema.hpp"
#include "core/config/enum_mappings.hpp"
#include "ginkgo/core/base/types.hpp"
#include "ginkgo/core/preconditioner/gauss_seidel.hpp"
#include "ginkgo/core/preconditioner/ic.hpp"
#include "ginkgo/core/preconditioner/ilu.hpp"
#include "ginkgo/core/preconditioner/isai.hpp"
#include "ginkgo/core/preconditioner/jacobi.hpp"
#include "ginkgo/core/preconditioner/sor.hpp"


namespace gko {
namespace config {
namespace schema {


using gko::precision_reduction;
using gko::preconditioner::isai_type;


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_jacobi_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using RealType = remove_complex<ValueType>;
    return std::make_tuple(
        make_value_param<uint32>(
            "max_block_size",
            [&params](auto v) { params.with_max_block_size(v); },
            "Maximum block size for block-Jacobi"),
        make_value_param<uint32>(
            "max_block_stride",
            [&params](auto v) { params.with_max_block_stride(v); },
            "Maximum block stride"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_value_param<precision_reduction>(
            "storage_optimization",
            [&params](auto v) { params.with_storage_optimization(v); },
            "Storage optimization / precision reduction"),
        make_value_param<RealType>(
            "accuracy",
            [&params](auto v) { params.with_accuracy(v); },
            "Accuracy threshold for adaptive blocking"),
        make_value_param<bool>(
            "aggregate_l1",
            [&params](auto v) { params.with_aggregate_l1(v); },
            "Whether to aggregate L1 norms"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_sor_schema(ParamsType& params)
{
    using RealType = remove_complex<ValueType>;
    return std::make_tuple(
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_value_param<bool>(
            "symmetric",
            [&params](auto v) { params.with_symmetric(v); },
            "Whether to use symmetric SOR (SSOR)"),
        make_value_param<RealType>(
            "relaxation_factor",
            [&params](auto v) { params.with_relaxation_factor(v); },
            "Relaxation factor (omega)"),
        make_factory_param<const LinOpFactory>(
            "l_solver",
            [&params](auto v) { params.with_l_solver(std::move(v)); },
            "Lower triangular solver factory"),
        make_factory_param<const LinOpFactory>(
            "u_solver",
            [&params](auto v) { params.with_u_solver(std::move(v)); },
            "Upper triangular solver factory"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_precon_ic_schema(ParamsType& params)
{
    return std::make_tuple(
        make_factory_param<const LinOpFactory>(
            "l_solver",
            [&params](auto v) { params.with_l_solver(std::move(v)); },
            "Lower triangular solver factory"),
        make_factory_param<const LinOpFactory>(
            "factorization",
            [&params](auto v) { params.with_factorization(std::move(v)); },
            "Inner factorization factory"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_precon_ilu_schema(ParamsType& params)
{
    return std::make_tuple(
        make_factory_param<const LinOpFactory>(
            "l_solver",
            [&params](auto v) { params.with_l_solver(std::move(v)); },
            "Lower triangular solver factory"),
        make_factory_param<const LinOpFactory>(
            "u_solver",
            [&params](auto v) { params.with_u_solver(std::move(v)); },
            "Upper triangular solver factory"),
        make_factory_param<const LinOpFactory>(
            "factorization",
            [&params](auto v) { params.with_factorization(std::move(v)); },
            "Inner factorization factory"));
}


template <isai_type IsaiType, typename ValueType, typename IndexType,
          typename ParamsType>
auto make_isai_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using RealType = remove_complex<ValueType>;
    return std::make_tuple(
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_value_param<int>(
            "sparsity_power",
            [&params](auto v) { params.with_sparsity_power(v); },
            "Power for sparsity pattern computation"),
        make_value_param<size_type>(
            "excess_limit",
            [&params](auto v) { params.with_excess_limit(v); },
            "Excess system size limit"),
        make_factory_param<const LinOpFactory>(
            "excess_solver_factory",
            [&params](auto v) {
                params.with_excess_solver_factory(std::move(v));
            },
            "Excess system solver factory"),
        make_value_param<RealType>(
            "excess_solver_reduction",
            [&params](auto v) { params.with_excess_solver_reduction(v); },
            "Excess solver reduction factor"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_gauss_seidel_schema(ParamsType& params)
{
    return std::make_tuple(
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_value_param<bool>(
            "symmetric",
            [&params](auto v) { params.with_symmetric(v); },
            "Whether to use symmetric Gauss-Seidel"),
        make_factory_param<const LinOpFactory>(
            "l_solver",
            [&params](auto v) { params.with_l_solver(std::move(v)); },
            "Lower triangular solver factory"),
        make_factory_param<const LinOpFactory>(
            "u_solver",
            [&params](auto v) { params.with_u_solver(std::move(v)); },
            "Upper triangular solver factory"));
}


}  // namespace schema
}  // namespace config
}  // namespace gko


#endif  // GKO_CORE_CONFIG_PRECONDITIONER_PARAM_SCHEMAS_HPP_
