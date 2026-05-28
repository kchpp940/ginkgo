// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <exception>
#include <string>

#include <gtest/gtest.h>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/factorization/incomplete_factorization.hpp>
#include <ginkgo/core/factorization/lu.hpp>
#include <ginkgo/core/preconditioner/isai.hpp>
#include <ginkgo/core/solver/cb_gmres.hpp>
#include <ginkgo/core/solver/gmres.hpp>
#include <ginkgo/core/solver/multigrid.hpp>
#include <ginkgo/core/solver/solver_base.hpp>
#include <ginkgo/core/solver/triangular.hpp>
#include <ginkgo/core/stop/residual_norm.hpp>

#include "core/config/enum_mappings.hpp"


using namespace gko::config;


TEST(EnumParser, ParseOrthoMethodMgs)
{
    pnode node{"mgs"};
    auto val = parse_enum<gko::solver::gmres::ortho_method>("ortho_method", node);
    ASSERT_EQ(val, gko::solver::gmres::ortho_method::mgs);
}


TEST(EnumParser, ParseOrthoMethodCgs)
{
    pnode node{"cgs"};
    auto val = parse_enum<gko::solver::gmres::ortho_method>("ortho_method", node);
    ASSERT_EQ(val, gko::solver::gmres::ortho_method::cgs);
}


TEST(EnumParser, ParseOrthoMethodCgs2)
{
    pnode node{"cgs2"};
    auto val = parse_enum<gko::solver::gmres::ortho_method>("ortho_method", node);
    ASSERT_EQ(val, gko::solver::gmres::ortho_method::cgs2);
}


TEST(EnumParser, ParseOrthoMethodInvalid)
{
    pnode node{"invalid_value"};
    ASSERT_THROW(
        parse_enum<gko::solver::gmres::ortho_method>("ortho_method", node),
        gko::InvalidStateError);
}


TEST(EnumParser, ParseCycleV)
{
    pnode node{"v"};
    auto val = parse_enum<gko::solver::multigrid::cycle>("cycle", node);
    ASSERT_EQ(val, gko::solver::multigrid::cycle::v);
}


TEST(EnumParser, ParseCycleW)
{
    pnode node{"w"};
    auto val = parse_enum<gko::solver::multigrid::cycle>("cycle", node);
    ASSERT_EQ(val, gko::solver::multigrid::cycle::w);
}


TEST(EnumParser, ParseCycleF)
{
    pnode node{"f"};
    auto val = parse_enum<gko::solver::multigrid::cycle>("cycle", node);
    ASSERT_EQ(val, gko::solver::multigrid::cycle::f);
}


TEST(EnumParser, ParseMidSmoothTypeBoth)
{
    pnode node{"both"};
    auto val =
        parse_enum<gko::solver::multigrid::mid_smooth_type>("mid_case", node);
    ASSERT_EQ(val, gko::solver::multigrid::mid_smooth_type::both);
}


TEST(EnumParser, ParseMidSmoothTypeStandalone)
{
    pnode node{"standalone"};
    auto val =
        parse_enum<gko::solver::multigrid::mid_smooth_type>("mid_case", node);
    ASSERT_EQ(val, gko::solver::multigrid::mid_smooth_type::standalone);
}


TEST(EnumParser, ParseIncompletAlgorithmSparselib)
{
    pnode node{"sparselib"};
    auto val =
        parse_enum<gko::factorization::incomplete_algorithm>("algorithm", node);
    ASSERT_EQ(val, gko::factorization::incomplete_algorithm::sparselib);
}


TEST(EnumParser, ParseIncompletAlgorithmSyncfree)
{
    pnode node{"syncfree"};
    auto val =
        parse_enum<gko::factorization::incomplete_algorithm>("algorithm", node);
    ASSERT_EQ(val, gko::factorization::incomplete_algorithm::syncfree);
}


TEST(EnumParser, ParseSymbolicTypeGeneral)
{
    pnode node{"general"};
    auto val = parse_enum<gko::experimental::factorization::symbolic_type>(
        "symbolic_algorithm", node);
    ASSERT_EQ(val, gko::experimental::factorization::symbolic_type::general);
}


TEST(EnumParser, ParseSymbolicTypeNearSymmetric)
{
    pnode node{"near_symmetric"};
    auto val = parse_enum<gko::experimental::factorization::symbolic_type>(
        "symbolic_algorithm", node);
    ASSERT_EQ(val,
              gko::experimental::factorization::symbolic_type::near_symmetric);
}


TEST(EnumParser, ParseSymbolicTypeSymmetric)
{
    pnode node{"symmetric"};
    auto val = parse_enum<gko::experimental::factorization::symbolic_type>(
        "symbolic_algorithm", node);
    ASSERT_EQ(val, gko::experimental::factorization::symbolic_type::symmetric);
}


TEST(EnumParser, ParseTrisolveAlgorithmSparselib)
{
    pnode node{"sparselib"};
    auto val = parse_enum<gko::solver::trisolve_algorithm>("algorithm", node);
    ASSERT_EQ(val, gko::solver::trisolve_algorithm::sparselib);
}


TEST(EnumParser, ParseTrisolveAlgorithmSyncfree)
{
    pnode node{"syncfree"};
    auto val = parse_enum<gko::solver::trisolve_algorithm>("algorithm", node);
    ASSERT_EQ(val, gko::solver::trisolve_algorithm::syncfree);
}


TEST(EnumParser, ParseInitialGuessModeZero)
{
    pnode node{"zero"};
    auto val =
        parse_enum<gko::solver::initial_guess_mode>("default_initial_guess",
                                                    node);
    ASSERT_EQ(val, gko::solver::initial_guess_mode::zero);
}


TEST(EnumParser, ParseInitialGuessModeRhs)
{
    pnode node{"rhs"};
    auto val =
        parse_enum<gko::solver::initial_guess_mode>("default_initial_guess",
                                                    node);
    ASSERT_EQ(val, gko::solver::initial_guess_mode::rhs);
}


TEST(EnumParser, ParseInitialGuessModeProvided)
{
    pnode node{"provided"};
    auto val =
        parse_enum<gko::solver::initial_guess_mode>("default_initial_guess",
                                                    node);
    ASSERT_EQ(val, gko::solver::initial_guess_mode::provided);
}


TEST(EnumParser, ParseInitialGuessModeInvalid)
{
    pnode node{"invalid"};
    ASSERT_THROW(parse_enum<gko::solver::initial_guess_mode>(
                     "default_initial_guess", node),
                 gko::InvalidStateError);
}


TEST(EnumParser, ParseIsaiTypeLower)
{
    pnode node{"lower"};
    auto val =
        parse_enum<gko::preconditioner::isai_type>("isai_type", node);
    ASSERT_EQ(val, gko::preconditioner::isai_type::lower);
}


TEST(EnumParser, ParseIsaiTypeUpper)
{
    pnode node{"upper"};
    auto val =
        parse_enum<gko::preconditioner::isai_type>("isai_type", node);
    ASSERT_EQ(val, gko::preconditioner::isai_type::upper);
}


TEST(EnumParser, ParseIsaiTypeGeneral)
{
    pnode node{"general"};
    auto val =
        parse_enum<gko::preconditioner::isai_type>("isai_type", node);
    ASSERT_EQ(val, gko::preconditioner::isai_type::general);
}


TEST(EnumParser, ParseIsaiTypeSpd)
{
    pnode node{"spd"};
    auto val =
        parse_enum<gko::preconditioner::isai_type>("isai_type", node);
    ASSERT_EQ(val, gko::preconditioner::isai_type::spd);
}


TEST(EnumParser, ParseIsaiTypeInvalid)
{
    pnode node{"invalid"};
    ASSERT_THROW(
        parse_enum<gko::preconditioner::isai_type>("isai_type", node),
        gko::InvalidStateError);
}


TEST(EnumParser, GetValidValuesOrthoMethod)
{
    auto values =
        get_valid_values<gko::solver::gmres::ortho_method>();
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values[0], "mgs");
    EXPECT_EQ(values[1], "cgs");
    EXPECT_EQ(values[2], "cgs2");
}


TEST(EnumParser, GetValidValuesCycle)
{
    auto values = get_valid_values<gko::solver::multigrid::cycle>();
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values[0], "v");
    EXPECT_EQ(values[1], "w");
    EXPECT_EQ(values[2], "f");
}


TEST(EnumParser, GetValidValuesStringIncompletAlgorithm)
{
    auto str =
        get_valid_values_string<gko::factorization::incomplete_algorithm>();
    EXPECT_EQ(str, "sparselib, syncfree");
}


TEST(EnumParser, GetValidValuesStringMidSmoothType)
{
    auto str =
        get_valid_values_string<gko::solver::multigrid::mid_smooth_type>();
    EXPECT_EQ(str, "both, post_smoother, pre_smoother, standalone");
}


TEST(EnumParser, ErrorMessageContainsValidValues)
{
    pnode node{"nonexistent"};
    try {
        parse_enum<gko::solver::gmres::ortho_method>("ortho_method", node);
        FAIL() << "Expected InvalidStateError";
    } catch (const gko::InvalidStateError& e) {
        std::string msg = e.what();
        EXPECT_NE(msg.find("mgs"), std::string::npos);
        EXPECT_NE(msg.find("cgs"), std::string::npos);
        EXPECT_NE(msg.find("cgs2"), std::string::npos);
    }
}


TEST(EnumParser, ParseStoragePrecisionKeep)
{
    pnode node{"keep"};
    auto val =
        parse_enum<gko::solver::cb_gmres::storage_precision>(
            "storage_precision", node);
    ASSERT_EQ(val, gko::solver::cb_gmres::storage_precision::keep);
}


TEST(EnumParser, ParseStoragePrecisionReduce1)
{
    pnode node{"reduce1"};
    auto val =
        parse_enum<gko::solver::cb_gmres::storage_precision>(
            "storage_precision", node);
    ASSERT_EQ(val, gko::solver::cb_gmres::storage_precision::reduce1);
}


TEST(EnumParser, ParseStoragePrecisionReduce2)
{
    pnode node{"reduce2"};
    auto val =
        parse_enum<gko::solver::cb_gmres::storage_precision>(
            "storage_precision", node);
    ASSERT_EQ(val, gko::solver::cb_gmres::storage_precision::reduce2);
}


TEST(EnumParser, ParseStoragePrecisionInteger)
{
    pnode node{"integer"};
    auto val =
        parse_enum<gko::solver::cb_gmres::storage_precision>(
            "storage_precision", node);
    ASSERT_EQ(val, gko::solver::cb_gmres::storage_precision::integer);
}


TEST(EnumParser, ParseStoragePrecisionIreduce1)
{
    pnode node{"ireduce1"};
    auto val =
        parse_enum<gko::solver::cb_gmres::storage_precision>(
            "storage_precision", node);
    ASSERT_EQ(val, gko::solver::cb_gmres::storage_precision::ireduce1);
}


TEST(EnumParser, ParseStoragePrecisionIreduce2)
{
    pnode node{"ireduce2"};
    auto val =
        parse_enum<gko::solver::cb_gmres::storage_precision>(
            "storage_precision", node);
    ASSERT_EQ(val, gko::solver::cb_gmres::storage_precision::ireduce2);
}


TEST(EnumParser, ParseStoragePrecisionInvalid)
{
    pnode node{"invalid"};
    ASSERT_THROW(
        parse_enum<gko::solver::cb_gmres::storage_precision>(
            "storage_precision", node),
        gko::InvalidStateError);
}


TEST(EnumParser, ParseStopModeAbsolute)
{
    pnode node{"absolute"};
    auto val = parse_enum<gko::stop::mode>("baseline", node);
    ASSERT_EQ(val, gko::stop::mode::absolute);
}


TEST(EnumParser, ParseStopModeInitialResnorm)
{
    pnode node{"initial_resnorm"};
    auto val = parse_enum<gko::stop::mode>("baseline", node);
    ASSERT_EQ(val, gko::stop::mode::initial_resnorm);
}


TEST(EnumParser, ParseStopModeRhsNorm)
{
    pnode node{"rhs_norm"};
    auto val = parse_enum<gko::stop::mode>("baseline", node);
    ASSERT_EQ(val, gko::stop::mode::rhs_norm);
}


TEST(EnumParser, ParseStopModeInvalid)
{
    pnode node{"invalid"};
    ASSERT_THROW(parse_enum<gko::stop::mode>("baseline", node),
                 gko::InvalidStateError);
}


TEST(EnumParser, GetValidValuesStoragePrecision)
{
    auto values =
        get_valid_values<gko::solver::cb_gmres::storage_precision>();
    ASSERT_EQ(values.size(), 6u);
    EXPECT_EQ(values[0], "keep");
    EXPECT_EQ(values[1], "reduce1");
    EXPECT_EQ(values[2], "reduce2");
    EXPECT_EQ(values[3], "integer");
    EXPECT_EQ(values[4], "ireduce1");
    EXPECT_EQ(values[5], "ireduce2");
}


TEST(EnumParser, GetValidValuesStopMode)
{
    auto values = get_valid_values<gko::stop::mode>();
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values[0], "absolute");
    EXPECT_EQ(values[1], "initial_resnorm");
    EXPECT_EQ(values[2], "rhs_norm");
}
