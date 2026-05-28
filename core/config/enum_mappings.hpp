// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_CONFIG_ENUM_MAPPINGS_HPP_
#define GKO_CORE_CONFIG_ENUM_MAPPINGS_HPP_


#include <ginkgo/core/factorization/incomplete_factorization.hpp>
#include <ginkgo/core/factorization/lu.hpp>
#include <ginkgo/core/preconditioner/isai.hpp>
#include <ginkgo/core/solver/cb_gmres.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/solver/multigrid.hpp>
#include <ginkgo/core/solver/solver_base.hpp>
#include <ginkgo/core/solver/triangular.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/config/enum_parser.hpp"


namespace gko {
namespace config {


GKO_DEFINE_ENUM_MAPPING(gko::solver::initial_guess_mode,
                        {{"zero", gko::solver::initial_guess_mode::zero},
                         {"rhs", gko::solver::initial_guess_mode::rhs},
                         {"provided",
                          gko::solver::initial_guess_mode::provided}});

GKO_DEFINE_ENUM_MAPPING(gko::solver::gmres::ortho_method,
                        {{"mgs", gko::solver::gmres::ortho_method::mgs},
                         {"cgs", gko::solver::gmres::ortho_method::cgs},
                         {"cgs2", gko::solver::gmres::ortho_method::cgs2}});

GKO_DEFINE_ENUM_MAPPING(
    gko::solver::multigrid::mid_smooth_type,
    {{"both", gko::solver::multigrid::mid_smooth_type::both},
     {"post_smoother",
      gko::solver::multigrid::mid_smooth_type::post_smoother},
     {"pre_smoother",
      gko::solver::multigrid::mid_smooth_type::pre_smoother},
     {"standalone",
      gko::solver::multigrid::mid_smooth_type::standalone}});

GKO_DEFINE_ENUM_MAPPING(gko::solver::multigrid::cycle,
                        {{"v", gko::solver::multigrid::cycle::v},
                         {"w", gko::solver::multigrid::cycle::w},
                         {"f", gko::solver::multigrid::cycle::f}});

GKO_DEFINE_ENUM_MAPPING(gko::factorization::incomplete_algorithm,
                        {{"sparselib",
                          gko::factorization::incomplete_algorithm::sparselib},
                         {"syncfree",
                          gko::factorization::incomplete_algorithm::syncfree}});

GKO_DEFINE_ENUM_MAPPING(
    gko::experimental::factorization::symbolic_type,
    {{"general",
      gko::experimental::factorization::symbolic_type::general},
     {"near_symmetric",
      gko::experimental::factorization::symbolic_type::near_symmetric},
     {"symmetric",
      gko::experimental::factorization::symbolic_type::symmetric}});

GKO_DEFINE_ENUM_MAPPING(gko::solver::trisolve_algorithm,
                        {{"sparselib",
                          gko::solver::trisolve_algorithm::sparselib},
                         {"syncfree",
                          gko::solver::trisolve_algorithm::syncfree}});

GKO_DEFINE_ENUM_MAPPING(gko::preconditioner::isai_type,
                        {{"lower", gko::preconditioner::isai_type::lower},
                         {"upper", gko::preconditioner::isai_type::upper},
                         {"general", gko::preconditioner::isai_type::general},
                         {"spd", gko::preconditioner::isai_type::spd}});

GKO_DEFINE_ENUM_MAPPING(
    gko::solver::cb_gmres::storage_precision,
    {{"keep", gko::solver::cb_gmres::storage_precision::keep},
     {"reduce1", gko::solver::cb_gmres::storage_precision::reduce1},
     {"reduce2", gko::solver::cb_gmres::storage_precision::reduce2},
     {"integer", gko::solver::cb_gmres::storage_precision::integer},
     {"ireduce1", gko::solver::cb_gmres::storage_precision::ireduce1},
     {"ireduce2", gko::solver::cb_gmres::storage_precision::ireduce2}});

GKO_DEFINE_ENUM_MAPPING(gko::stop::mode,
                        {{"absolute", gko::stop::mode::absolute},
                         {"initial_resnorm", gko::stop::mode::initial_resnorm},
                         {"rhs_norm", gko::stop::mode::rhs_norm}});


}  // namespace config
}  // namespace gko


#endif  // GKO_CORE_CONFIG_ENUM_MAPPINGS_HPP_
