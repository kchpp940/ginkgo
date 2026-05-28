// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_CONFIG_SOLVER_PARAM_SCHEMAS_HPP_
#define GKO_CORE_CONFIG_SOLVER_PARAM_SCHEMAS_HPP_


#include <tuple>

#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/solver/cb_gmres.hpp>
#include <ginkgo/core/solver/chebyshev.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/solver/idr.hpp>
#include <ginkgo/core/solver/ir.hpp>
#include <ginkgo/core/solver/solver_base.hpp>
#include <ginkgo/core/stop/criterion.hpp>

#include "core/config/config_schema.hpp"


namespace gko {
namespace config {
namespace schema {


template <typename ValueType, typename ParamsType>
auto make_common_solver_schema(ParamsType& params, const registry& context,
                               const type_descriptor& td)
{
    using LinOp = gko::LinOp;
    using CriterionFactory = const stop::CriterionFactory;
    using LinOpFactoryConst = const gko::LinOpFactory;
    return std::make_tuple(
        make_stored_obj_param<const LinOp>(
            "generated_preconditioner",
            [&params](auto v) {
                params.with_generated_preconditioner(std::move(v));
            },
            "Pre-computed preconditioner stored in the registry"),
        make_factory_vector_param<CriterionFactory>(
            "criteria",
            [&params](auto v) {
                params.with_criteria(std::move(v));
            },
            "Stopping criteria factories"),
        make_factory_param<LinOpFactoryConst>(
            "preconditioner",
            [&params](auto v) {
                params.with_preconditioner(std::move(v));
            },
            "Inner preconditioner factory"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_gmres_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using ortho_method = solver::gmres::ortho_method;
    return std::make_tuple(
        make_value_param<size_type>(
            "krylov_dim",
            [&params](auto v) { params.with_krylov_dim(v); },
            "Krylov subspace dimension"),
        make_value_param<bool>(
            "flexible",
            [&params](auto v) { params.with_flexible(v); },
            "Whether to use flexible GMRES variant"),
        make_enum_param<ortho_method>(
            "ortho_method",
            [&params](auto v) { params.with_ortho_method(v); },
            "Orthogonalization method"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_cb_gmres_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using storage_precision =
        typename solver::cb_gmres::storage_precision;
    return std::make_tuple(
        make_value_param<size_type>(
            "krylov_dim",
            [&params](auto v) { params.with_krylov_dim(v); },
            "Krylov subspace dimension"),
        make_enum_param<storage_precision>(
            "storage_precision",
            [&params](auto v) { params.with_storage_precision(v); },
            "Compressed basis storage precision"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_idr_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    using real_type = gko::remove_complex<ValueType>;
    return std::make_tuple(
        make_value_param<size_type>(
            "subspace_dim",
            [&params](auto v) { params.with_subspace_dim(v); },
            "IDR(s) subspace dimension"),
        make_value_param<real_type>(
            "kappa",
            [&params](auto v) { params.with_kappa(v); },
            "IDR(s) kappa parameter"),
        make_value_param<bool>(
            "deterministic",
            [&params](auto v) { params.with_deterministic(v); },
            "Whether to use deterministic IDR variant"),
        make_value_param<bool>(
            "complex_subspace",
            [&params](auto v) { params.with_complex_subspace(v); },
            "Whether to use complex subspace for real problems"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_ir_schema(ParamsType& params, const registry& context,
                    const type_descriptor& td)
{
    using size_type = gko::size_type;
    using LinOp = gko::LinOp;
    using LinOpFactoryConst = const gko::LinOpFactory;
    using CriterionFactory = const stop::CriterionFactory;
    return std::make_tuple(
        make_factory_vector_param<CriterionFactory>(
            "criteria",
            [&params](auto v) {
                params.with_criteria(std::move(v));
            },
            "Stopping criteria factories"),
        make_factory_param<LinOpFactoryConst>(
            "solver",
            [&params](auto v) {
                params.with_solver(std::move(v));
            },
            "Inner solver factory"),
        make_stored_obj_param<const LinOp>(
            "generated_solver",
            [&params](auto v) { params.with_generated_solver(std::move(v)); },
            "Pre-computed inner solver stored in the registry"),
        make_value_param<ValueType>(
            "relaxation_factor",
            [&params](auto v) { params.with_relaxation_factor(v); },
            "Richardson iteration relaxation factor"),
        make_enum_param<solver::initial_guess_mode>(
            "default_initial_guess",
            [&params](auto v) { params.with_default_initial_guess(v); },
            "Default initial guess mode"));
}


template <typename ValueType, typename IndexType, typename ParamsType>
auto make_chebyshev_schema(ParamsType& params)
{
    using size_type = gko::size_type;
    return std::make_tuple(
        make_enum_param<solver::initial_guess_mode>(
            "default_initial_guess",
            [&params](auto v) { params.with_default_initial_guess(v); },
            "Default initial guess mode"));
}


}  // namespace schema
}  // namespace config
}  // namespace gko


#endif  // GKO_CORE_CONFIG_SOLVER_PARAM_SCHEMAS_HPP_
