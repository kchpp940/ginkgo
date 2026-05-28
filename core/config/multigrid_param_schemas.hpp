#ifndef GKO_CORE_CONFIG_MULTIGRID_PARAM_SCHEMAS_HPP_
#define GKO_CORE_CONFIG_MULTIGRID_PARAM_SCHEMAS_HPP_


#include <tuple>
#include <string>

#include "core/config/config_schema.hpp"
#include "core/config/enum_mappings.hpp"
#include "ginkgo/core/base/types.hpp"
#include "ginkgo/core/multigrid/pgm.hpp"
#include "ginkgo/core/solver/multigrid.hpp"
#include "ginkgo/core/stop/criterion.hpp"


namespace gko {
namespace config {
namespace schema {


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_pgm_schema(ParamsType& params)
{
    return std::make_tuple(
        make_value_param<unsigned>(
            "max_iterations",
            [&params](auto v) { params.with_max_iterations(v); },
            "Maximum aggregation iterations"),
        make_value_param<double>(
            "max_unassigned_ratio",
            [&params](auto v) { params.with_max_unassigned_ratio(v); },
            "Maximum ratio of unassigned nodes (0.0-1.0)"),
        make_value_param<bool>(
            "deterministic",
            [&params](auto v) { params.with_deterministic(v); },
            "Whether to use deterministic aggregation"),
        make_value_param<bool>(
            "skip_sorting",
            [&params](auto v) { params.with_skip_sorting(v); },
            "Whether to skip sorting of column indices"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_multigrid_schema(ParamsType& params, const registry& context,
                           const type_descriptor& td)
{
    using size_type = gko::size_type;
    using LinOpFactoryConst = const gko::LinOpFactory;
    using CriterionFactory = const stop::CriterionFactory;
    using mid_smooth_type = solver::multigrid::mid_smooth_type;
    using cycle_type = solver::multigrid::cycle;
    return std::make_tuple(
        make_factory_vector_param<CriterionFactory>(
            "criteria",
            [&params](auto v) {
                params.with_criteria(std::move(v));
            },
            "Stopping criteria factories"),
        make_factory_vector_param<LinOpFactoryConst>(
            "mg_level",
            [&params](auto v) {
                params.with_mg_level(std::move(v));
            },
            "Multigrid level factories"),
        make_factory_vector_param<LinOpFactoryConst>(
            "pre_smoother",
            [&params](auto v) {
                params.with_pre_smoother(std::move(v));
            },
            "Pre-smoother factories"),
        make_factory_vector_param<LinOpFactoryConst>(
            "post_smoother",
            [&params](auto v) {
                params.with_post_smoother(std::move(v));
            },
            "Post-smoother factories"),
        make_factory_vector_param<LinOpFactoryConst>(
            "mid_smoother",
            [&params](auto v) {
                params.with_mid_smoother(std::move(v));
            },
            "Mid-smoother factories"),
        make_value_param<bool>(
            "post_uses_pre",
            [&params](auto v) { params.with_post_uses_pre(v); },
            "Whether post-smoother reuses pre-smoother"),
        make_enum_param<mid_smooth_type>(
            "mid_case",
            [&params](auto v) { params.with_mid_case(v); },
            "Mid-smoother application mode"),
        make_value_param<size_type>(
            "max_levels",
            [&params](auto v) { params.with_max_levels(v); },
            "Maximum number of multigrid levels"),
        make_value_param<size_type>(
            "min_coarse_rows",
            [&params](auto v) { params.with_min_coarse_rows(v); },
            "Minimum rows on coarsest level"),
        make_factory_vector_param<LinOpFactoryConst>(
            "coarsest_solver",
            [&params](auto v) {
                params.with_coarsest_solver(std::move(v));
            },
            "Coarsest level solver factories"),
        make_enum_param<cycle_type>(
            "cycle",
            [&params](auto v) { params.with_cycle(v); },
            "Multigrid cycle type"),
        make_value_param<size_type>(
            "kcycle_base",
            [&params](auto v) { params.with_kcycle_base(v); },
            "K-cycle base level"),
        make_value_param<double>(
            "kcycle_rel_tol",
            [&params](auto v) { params.with_kcycle_rel_tol(v); },
            "K-cycle relative tolerance"),
        make_value_param<std::complex<double>>(
            "smoother_relax",
            [&params](auto v) { params.with_smoother_relax(v); },
            "Smoother relaxation factor"),
        make_value_param<size_type>(
            "smoother_iters",
            [&params](auto v) { params.with_smoother_iters(v); },
            "Number of smoother iterations"),
        make_enum_param<solver::initial_guess_mode>(
            "default_initial_guess",
            [&params](auto v) { params.with_default_initial_guess(v); },
            "Default initial guess mode"));
}


template <typename ParamsType>
auto make_multigrid_schema_non_template(ParamsType& params,
                                        const registry& context,
                                        const type_descriptor& td)
{
    return make_multigrid_schema<double, int32>(params, context, td);
}


}  // namespace schema
}  // namespace config
}  // namespace gko


#endif  // GKO_CORE_CONFIG_MULTIGRID_PARAM_SCHEMAS_HPP_
