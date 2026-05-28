// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/config/property_tree.hpp>
#include <ginkgo/core/config/registry.hpp>
#include <ginkgo/core/config/type_descriptor.hpp>
#include <ginkgo/core/solver/solver_base.hpp>

#include "core/config/config_schema.hpp"
#include "core/config/enum_mappings.hpp"


using namespace gko::config;
using namespace gko::config::schema;


TEST(ConfigSchema, ValueParamParsesBool)
{
    pnode::map_type map;
    map["flag"] = pnode{true};
    pnode config(map);
    registry context;
    type_descriptor td;
    bool result = false;
    auto schema = std::make_tuple(
        make_value_param<bool>("flag", [&result](auto v) { result = v; },
                               "A boolean flag"));

    config_check_decorator check(config);
    parse_params(schema, check, config, context, td);

    EXPECT_TRUE(result);
}


TEST(ConfigSchema, ValueParamParsesInt)
{
    pnode::map_type map;
    map["count"] = pnode{42};
    pnode config(map);
    registry context;
    type_descriptor td;
    int result = 0;
    auto schema = std::make_tuple(
        make_value_param<int>("count", [&result](auto v) { result = v; },
                              "Count value"));

    config_check_decorator check(config);
    parse_params(schema, check, config, context, td);

    EXPECT_EQ(result, 42);
}


TEST(ConfigSchema, ValueParamParsesDouble)
{
    pnode::map_type map;
    map["factor"] = pnode{3.14};
    pnode config(map);
    registry context;
    type_descriptor td;
    double result = 0.0;
    auto schema = std::make_tuple(
        make_value_param<double>("factor", [&result](auto v) { result = v; },
                                 "Relaxation factor"));

    config_check_decorator check(config);
    parse_params(schema, check, config, context, td);

    EXPECT_NEAR(result, 3.14, 1e-10);
}


TEST(ConfigSchema, ValueParamSkipsMissingKey)
{
    pnode config(pnode::map_type{});
    registry context;
    type_descriptor td;
    int result = 99;
    auto schema = std::make_tuple(
        make_value_param<int>("missing_key",
                              [&result](auto v) { result = v; }, "Optional"));

    config_check_decorator check(config);
    parse_params(schema, check, config, context, td);

    EXPECT_EQ(result, 99);
}


TEST(ConfigSchema, EnumParamParsesValidValue)
{
    pnode::map_type map;
    map["mode"] = pnode{std::string{"zero"}};
    pnode config(map);
    registry context;
    type_descriptor td;
    gko::solver::initial_guess_mode result =
        gko::solver::initial_guess_mode::rhs;
    auto schema = std::make_tuple(make_enum_param<gko::solver::initial_guess_mode>(
        "mode", [&result](auto v) { result = v; }, "Initial guess mode"));

    config_check_decorator check(config);
    parse_params(schema, check, config, context, td);

    EXPECT_EQ(result, gko::solver::initial_guess_mode::zero);
}


TEST(ConfigSchema, EnumParamThrowsOnInvalidValue)
{
    pnode::map_type map;
    map["mode"] = pnode{std::string{"invalid"}};
    pnode config(map);
    registry context;
    type_descriptor td;
    gko::solver::initial_guess_mode result =
        gko::solver::initial_guess_mode::zero;
    auto schema = std::make_tuple(make_enum_param<gko::solver::initial_guess_mode>(
        "mode", [&result](auto v) { result = v; }, "Initial guess mode"));

    config_check_decorator check(config);
    EXPECT_THROW(
        parse_params(schema, check, config, context, td),
        gko::InvalidStateError);
}


TEST(ConfigSchema, EnumParamSkipsMissingKey)
{
    pnode config(pnode::map_type{});
    registry context;
    type_descriptor td;
    auto result = gko::solver::initial_guess_mode::rhs;
    auto schema = std::make_tuple(make_enum_param<gko::solver::initial_guess_mode>(
        "mode", [&result](auto v) { result = v; }, "Initial guess mode"));

    config_check_decorator check(config);
    parse_params(schema, check, config, context, td);

    EXPECT_EQ(result, gko::solver::initial_guess_mode::rhs);
}


TEST(ConfigSchema, MultipleParamsParseCorrectly)
{
    pnode::map_type map;
    map["krylov_dim"] = pnode{static_cast<gko::int64>(100)};
    map["flexible"] = pnode{true};
    pnode config(map);
    registry context;
    type_descriptor td;
    gko::size_type krylov = 0;
    bool flexible = false;
    auto schema = std::make_tuple(
        make_value_param<gko::size_type>(
            "krylov_dim", [&krylov](auto v) { krylov = v; },
            "Krylov subspace dimension"),
        make_value_param<bool>(
            "flexible", [&flexible](auto v) { flexible = v; },
            "Flexible variant"));

    config_check_decorator check(config);
    parse_params(schema, check, config, context, td);

    EXPECT_EQ(krylov, 100u);
    EXPECT_TRUE(flexible);
}


TEST(ConfigSchema, GenerateDocProducesOutput)
{
    auto schema = std::make_tuple(
        make_value_param<gko::size_type>(
            "krylov_dim", [](auto) {}, "Krylov subspace dimension"),
        make_value_param<bool>("flexible", [](auto) {}, "Flexible variant"),
        make_enum_param<gko::solver::initial_guess_mode>(
            "default_initial_guess", [](auto) {}, "Initial guess mode"));

    auto doc = generate_doc(schema);

    EXPECT_NE(doc.find("krylov_dim"), std::string::npos);
    EXPECT_NE(doc.find("value"), std::string::npos);
    EXPECT_NE(doc.find("flexible"), std::string::npos);
    EXPECT_NE(doc.find("default_initial_guess"), std::string::npos);
    EXPECT_NE(doc.find("enum"), std::string::npos);
    EXPECT_NE(doc.find("Krylov subspace dimension"), std::string::npos);
}


TEST(ConfigSchema, GenerateDocShowsEnumValues)
{
    auto schema = std::make_tuple(
        make_enum_param<gko::solver::initial_guess_mode>(
            "default_initial_guess", [](auto) {}, "Initial guess mode"));

    auto doc = generate_doc(schema);

    EXPECT_NE(doc.find("zero"), std::string::npos);
    EXPECT_NE(doc.find("rhs"), std::string::npos);
    EXPECT_NE(doc.find("provided"), std::string::npos);
}


TEST(ConfigSchema, GenerateDocShowsRequiredTag)
{
    auto schema = std::make_tuple(
        make_required_param<value_tag, int>(
            "solver_type", [](auto) {}, "The solver type to use"));

    auto doc = generate_doc(schema);

    EXPECT_NE(doc.find("[required]"), std::string::npos);
}


TEST(ConfigSchema, GenerateDocCustomIndent)
{
    auto schema = std::make_tuple(
        make_value_param<int>("x", [](auto) {}, "X coordinate"));

    auto doc = generate_doc(schema, "    ");

    EXPECT_NE(doc.find("    - x:"), std::string::npos);
}


TEST(ConfigSchema, TagLabelReturnsCorrectStrings)
{
    EXPECT_EQ(gko::config::schema::tag_label<gko::config::schema::value_tag>(),
              "value");
    EXPECT_EQ(gko::config::schema::tag_label<gko::config::schema::enum_tag>(),
              "enum");
    EXPECT_EQ(
        gko::config::schema::tag_label<gko::config::schema::factory_tag>(),
        "factory");
    EXPECT_EQ(gko::config::schema::tag_label<
                  gko::config::schema::factory_vector_tag>(),
              "factory[]");
    EXPECT_EQ(
        gko::config::schema::tag_label<gko::config::schema::stored_obj_tag>(),
        "stored_obj");
    EXPECT_EQ(
        gko::config::schema::tag_label<gko::config::schema::strategy_tag>(),
        "strategy");
}
