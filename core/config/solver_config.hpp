// SPDX-FileCopyrightText: 2017 - 2025 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_CONFIG_SOLVER_CONFIG_HPP_
#define GKO_CORE_CONFIG_SOLVER_CONFIG_HPP_

#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/config/registry.hpp>

#include "core/config/config_helper.hpp"
#include "core/config/dispatch.hpp"

namespace gko {
namespace config {


namespace detail {


template <typename SolverParam, typename = void>
struct has_mixed_precision : std::false_type {};


template <typename SolverParam>
struct has_mixed_precision<SolverParam,
                           std::void_t<decltype(std::declval<SolverParam>()
                                                    .with_mixed_precision(
                                                        std::declval<
                                                            gko::solver::
                                                                MixedPrecisionConfig>()))>>
    : std::true_type {};


}  // namespace detail


template <typename SolverParam>
inline void common_solver_parse(SolverParam& params,
                                config_check_decorator& config_check,
                                const registry& context,
                                type_descriptor td_for_child)
{
    if (auto& obj = config_check.get("generated_preconditioner")) {
        params.with_generated_preconditioner(
            gko::config::get_stored_obj<const LinOp>(obj, context));
    }
    if (auto& obj = config_check.get("criteria")) {
        params.with_criteria(
            gko::config::parse_or_get_criteria(obj, context, td_for_child));
    }
    if (auto& obj = config_check.get("preconditioner")) {
        params.with_preconditioner(
            gko::config::parse_or_get_factory<const LinOpFactory>(
                obj, context, td_for_child));
    }
    if constexpr (detail::has_mixed_precision<SolverParam>::value) {
        if (auto& obj = config_check.get("mixed_precision")) {
            ::gko::solver::MixedPrecisionConfig mp_config;
            if (obj.get_tag() == pnode::tag_t::map) {
                const auto& map = obj.get_map();
                if (auto it = map.find("inner_solver"); it != map.end()) {
                    mp_config.inner_solver =
                        gko::config::parse_or_get_factory<const LinOpFactory>(
                            it->second, context, td_for_child);
                }
                if (auto it = map.find("generated_inner_solver");
                    it != map.end()) {
                    mp_config.generated_inner_solver =
                        gko::config::get_stored_obj<const LinOp>(it->second,
                                                                 context);
                }
                if (auto it = map.find("generated_inner_system_matrix");
                    it != map.end()) {
                    mp_config.generated_inner_system_matrix =
                        gko::config::get_stored_obj<const LinOp>(it->second,
                                                                 context);
                }
                if (auto it = map.find("relaxation_factor");
                    it != map.end()) {
                    mp_config.relaxation_factor =
                        gko::config::get_value<double>(it->second);
                }
                if (auto it = map.find("default_initial_guess");
                    it != map.end()) {
                    mp_config.default_initial_guess =
                        gko::config::get_value<
                            ::gko::solver::initial_guess_mode>(it->second);
                }
            }
            params.with_mixed_precision(mp_config);
        }
    }
}


}  // namespace config
}  // namespace gko

#endif  // GKO_CORE_CONFIG_SOLVER_CONFIG_HPP_
