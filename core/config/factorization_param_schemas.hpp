#ifndef GKO_CORE_CONFIG_FACTORIZATION_PARAM_SCHEMAS_HPP_
#define GKO_CORE_CONFIG_FACTORIZATION_PARAM_SCHEMAS_HPP_


#include <tuple>
#include <string>

#include "core/config/config_schema.hpp"
#include "core/config/enum_mappings.hpp"
#include "ginkgo/core/factorization/cholesky.hpp"
#include "ginkgo/core/factorization/ic.hpp"
#include "ginkgo/core/factorization/ilu.hpp"
#include "ginkgo/core/factorization/lu.hpp"
#include "ginkgo/core/factorization/par_ic.hpp"
#include "ginkgo/core/factorization/par_ict.hpp"
#include "ginkgo/core/factorization/par_ilu.hpp"
#include "ginkgo/core/factorization/par_ilut.hpp"


namespace gko {
namespace config {
namespace schema {


using gko::factorization::incomplete_algorithm;
using gko::experimental::factorization::symbolic_type;


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_lu_schema(ParamsType& params)
{
    using Csr = matrix::Csr<ValueType, IndexType>;
    using SparsityCsr = matrix::SparsityCsr<ValueType, IndexType>;
    return std::make_tuple(
        make_stored_obj_param<const SparsityCsr>(
            "symbolic_factorization",
            [&params](auto v) {
                params.with_symbolic_factorization(std::move(v));
            },
            "Pre-computed symbolic factorization"),
        make_enum_param<symbolic_type>(
            "symbolic_algorithm",
            [&params](auto v) { params.with_symbolic_algorithm(v); },
            "Symbolic factorization algorithm"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_ilu_schema(ParamsType& params)
{
    using Csr = matrix::Csr<ValueType, IndexType>;
    return std::make_tuple(
        make_strategy_param<Csr>(
            "l_strategy",
            [&params](auto v) { params.with_l_strategy(std::move(v)); },
            "L factor storage strategy"),
        make_strategy_param<Csr>(
            "u_strategy",
            [&params](auto v) { params.with_u_strategy(std::move(v)); },
            "U factor storage strategy"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_enum_param<incomplete_algorithm>(
            "algorithm",
            [&params](auto v) { params.with_algorithm(v); },
            "Incomplete factorization algorithm"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_ic_schema(ParamsType& params)
{
    using Csr = matrix::Csr<ValueType, IndexType>;
    return std::make_tuple(
        make_strategy_param<Csr>(
            "l_strategy",
            [&params](auto v) { params.with_l_strategy(std::move(v)); },
            "L factor storage strategy"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_value_param<bool>(
            "both_factors",
            [&params](auto v) { params.with_both_factors(v); },
            "Whether to generate both L and L^H factors"),
        make_enum_param<incomplete_algorithm>(
            "algorithm",
            [&params](auto v) { params.with_algorithm(v); },
            "Incomplete factorization algorithm"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_parilu_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using Csr = matrix::Csr<ValueType, IndexType>;
    return std::make_tuple(
        make_value_param<size_type>(
            "iterations",
            [&params](auto v) { params.with_iterations(v); },
            "Number of parallel ILU iterations"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_strategy_param<Csr>(
            "l_strategy",
            [&params](auto v) { params.with_l_strategy(std::move(v)); },
            "L factor storage strategy"),
        make_strategy_param<Csr>(
            "u_strategy",
            [&params](auto v) { params.with_u_strategy(std::move(v)); },
            "U factor storage strategy"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_parilut_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using Csr = matrix::Csr<ValueType, IndexType>;
    return std::make_tuple(
        make_value_param<size_type>(
            "iterations",
            [&params](auto v) { params.with_iterations(v); },
            "Number of parallel ILUT iterations"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_value_param<bool>(
            "approximate_select",
            [&params](auto v) { params.with_approximate_select(v); },
            "Whether to use approximate selection for fill-in"),
        make_value_param<bool>(
            "deterministic_sample",
            [&params](auto v) { params.with_deterministic_sample(v); },
            "Whether to use deterministic sampling"),
        make_value_param<double>(
            "fill_in_limit",
            [&params](auto v) { params.with_fill_in_limit(v); },
            "Fill-in limit factor"),
        make_strategy_param<Csr>(
            "l_strategy",
            [&params](auto v) { params.with_l_strategy(std::move(v)); },
            "L factor storage strategy"),
        make_strategy_param<Csr>(
            "u_strategy",
            [&params](auto v) { params.with_u_strategy(std::move(v)); },
            "U factor storage strategy"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_parict_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using Csr = matrix::Csr<ValueType, IndexType>;
    return std::make_tuple(
        make_value_param<size_type>(
            "iterations",
            [&params](auto v) { params.with_iterations(v); },
            "Number of parallel ICT iterations"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_value_param<bool>(
            "approximate_select",
            [&params](auto v) { params.with_approximate_select(v); },
            "Whether to use approximate selection for fill-in"),
        make_value_param<bool>(
            "deterministic_sample",
            [&params](auto v) { params.with_deterministic_sample(v); },
            "Whether to use deterministic sampling"),
        make_value_param<double>(
            "fill_in_limit",
            [&params](auto v) { params.with_fill_in_limit(v); },
            "Fill-in limit factor"),
        make_strategy_param<Csr>(
            "l_strategy",
            [&params](auto v) { params.with_l_strategy(std::move(v)); },
            "L factor storage strategy"),
        make_strategy_param<Csr>(
            "lt_strategy",
            [&params](auto v) { params.with_lt_strategy(std::move(v)); },
            "L^H factor storage strategy"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_paric_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using Csr = matrix::Csr<ValueType, IndexType>;
    return std::make_tuple(
        make_value_param<size_type>(
            "iterations",
            [&params](auto v) { params.with_iterations(v); },
            "Number of parallel IC iterations"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"),
        make_strategy_param<Csr>(
            "l_strategy",
            [&params](auto v) { params.with_l_strategy(std::move(v)); },
            "L factor storage strategy"),
        make_value_param<bool>(
            "both_factors",
            [&params](auto v) { params.with_both_factors(v); },
            "Whether to generate both L and L^H factors"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_cholesky_schema(ParamsType& params)
{
    using SparsityCsr = matrix::SparsityCsr<ValueType, IndexType>;
    return std::make_tuple(
        make_stored_obj_param<const SparsityCsr>(
            "symbolic_factorization",
            [&params](auto v) {
                params.with_symbolic_factorization(std::move(v));
            },
            "Pre-computed symbolic factorization"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"));
}


}  // namespace schema
}  // namespace config
}  // namespace gko


#endif  // GKO_CORE_CONFIG_FACTORIZATION_PARAM_SCHEMAS_HPP_
