// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_CONFIG_CONFIG_SCHEMA_HPP_
#define GKO_CORE_CONFIG_CONFIG_SCHEMA_HPP_


#include <functional>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/config/property_tree.hpp>
#include <ginkgo/core/config/registry.hpp>
#include <ginkgo/core/config/type_descriptor.hpp>

#include "core/config/config_helper.hpp"
#include "core/config/enum_parser.hpp"


namespace gko {
namespace config {
namespace schema {


struct value_tag {};
struct enum_tag {};
struct factory_tag {};
struct factory_vector_tag {};
struct stored_obj_tag {};
struct strategy_tag {};
struct required_tag {};
struct optional_tag {};


template <typename Tag, typename ParamType, typename SetterFunc,
          typename RequirementTag = optional_tag>
struct param_descriptor {
    using tag_type = Tag;
    using param_type = ParamType;
    using requirement_tag = RequirementTag;

    std::string name;
    SetterFunc setter;
    std::string doc;
};


template <typename Tag, typename ParamType, typename SetterFunc>
auto make_param(std::string name, SetterFunc setter, std::string doc = "")
{
    return param_descriptor<Tag, ParamType, SetterFunc, optional_tag>{
        std::move(name), std::move(setter), std::move(doc)};
}


template <typename Tag, typename ParamType, typename SetterFunc>
auto make_required_param(std::string name, SetterFunc setter,
                         std::string doc = "")
{
    return param_descriptor<Tag, ParamType, SetterFunc, required_tag>{
        std::move(name), std::move(setter), std::move(doc)};
}


template <typename ParamType, typename SetterFunc>
auto make_value_param(std::string name, SetterFunc setter,
                      std::string doc = "")
{
    return make_param<value_tag, ParamType>(std::move(name), std::move(setter),
                                            std::move(doc));
}


template <typename ParamType, typename SetterFunc>
auto make_enum_param(std::string name, SetterFunc setter,
                     std::string doc = "")
{
    return make_param<enum_tag, ParamType>(std::move(name), std::move(setter),
                                           std::move(doc));
}


template <typename ParamType, typename SetterFunc>
auto make_factory_param(std::string name, SetterFunc setter,
                        std::string doc = "")
{
    return make_param<factory_tag, ParamType>(std::move(name), std::move(setter),
                                              std::move(doc));
}


template <typename ParamType, typename SetterFunc>
auto make_factory_vector_param(std::string name, SetterFunc setter,
                               std::string doc = "")
{
    return make_param<factory_vector_tag, ParamType>(
        std::move(name), std::move(setter), std::move(doc));
}


template <typename ParamType, typename SetterFunc>
auto make_stored_obj_param(std::string name, SetterFunc setter,
                           std::string doc = "")
{
    return make_param<stored_obj_tag, ParamType>(
        std::move(name), std::move(setter), std::move(doc));
}


template <typename ParamType, typename SetterFunc>
auto make_strategy_param(std::string name, SetterFunc setter,
                         std::string doc = "")
{
    return make_param<strategy_tag, ParamType>(std::move(name),
                                               std::move(setter),
                                               std::move(doc));
}


namespace detail {


template <typename ParamDesc>
void parse_one_impl(const ParamDesc& desc, config_check_decorator& config,
                    const registry& context, const type_descriptor& td,
                    value_tag)
{
    if (auto& obj = config.get(desc.name)) {
        desc.setter(get_value<typename ParamDesc::param_type>(obj));
    }
}


template <typename ParamDesc>
void parse_one_impl(const ParamDesc& desc, config_check_decorator& config,
                    const registry& context, const type_descriptor& td,
                    enum_tag)
{
    if (auto& obj = config.get(desc.name)) {
        desc.setter(parse_enum<typename ParamDesc::param_type>(
            desc.name, obj));
    }
}


template <typename ParamDesc>
void parse_one_impl(const ParamDesc& desc, config_check_decorator& config,
                    const registry& context, const type_descriptor& td,
                    factory_tag)
{
    if (auto& obj = config.get(desc.name)) {
        desc.setter(parse_or_get_factory<typename ParamDesc::param_type>(
            obj, context, td));
    }
}


template <typename ParamDesc>
void parse_one_impl(const ParamDesc& desc, config_check_decorator& config,
                    const registry& context, const type_descriptor& td,
                    factory_vector_tag)
{
    if (auto& obj = config.get(desc.name)) {
        desc.setter(parse_or_get_factory_vector<typename ParamDesc::param_type>(
            obj, context, td));
    }
}


template <typename ParamDesc>
void parse_one_impl(const ParamDesc& desc, config_check_decorator& config,
                    const registry& context, const type_descriptor& td,
                    stored_obj_tag)
{
    if (auto& obj = config.get(desc.name)) {
        desc.setter(get_stored_obj<typename ParamDesc::param_type>(
            obj, context));
    }
}


template <typename ParamDesc>
void parse_one_impl(const ParamDesc& desc, config_check_decorator& config,
                    const registry& context, const type_descriptor& td,
                    strategy_tag)
{
    if (auto& obj = config.get(desc.name)) {
        desc.setter(
            get_strategy<typename ParamDesc::param_type>(obj));
    }
}


template <typename ParamDesc>
void check_required_impl(const ParamDesc& desc, const pnode& config,
                         required_tag)
{
    if (!config.get(desc.name)) {
        GKO_MISSING_CONFIG_ENTRY(desc.name.c_str());
    }
}


template <typename ParamDesc>
void check_required_impl(const ParamDesc& desc, const pnode& config,
                         optional_tag)
{}


template <typename ParamDesc>
void parse_one(const ParamDesc& desc, config_check_decorator& config,
               const pnode& config_node, const registry& context,
               const type_descriptor& td)
{
    check_required_impl(desc, config_node,
                        typename ParamDesc::requirement_tag{});
    parse_one_impl(desc, config, context, td, typename ParamDesc::tag_type{});
}


template <typename... Params, size_t... Is>
void parse_params_impl(const std::tuple<Params...>& params,
                       config_check_decorator& config,
                       const pnode& config_node, const registry& context,
                       const type_descriptor& td, std::index_sequence<Is...>)
{
    (parse_one(std::get<Is>(params), config, config_node, context, td), ...);
}


}  // namespace detail


template <typename Tag>
std::string tag_label()
{
    return "unknown";
}

template <>
inline std::string tag_label<value_tag>()
{
    return "value";
}

template <>
inline std::string tag_label<enum_tag>()
{
    return "enum";
}

template <>
inline std::string tag_label<factory_tag>()
{
    return "factory";
}

template <>
inline std::string tag_label<factory_vector_tag>()
{
    return "factory[]";
}

template <>
inline std::string tag_label<stored_obj_tag>()
{
    return "stored_obj";
}

template <>
inline std::string tag_label<strategy_tag>()
{
    return "strategy";
}


namespace detail {


template <typename ParamDesc>
void append_doc(const ParamDesc& desc, std::ostringstream& oss,
                const std::string& indent)
{
    oss << indent << "- " << desc.name << ": "
        << tag_label<typename ParamDesc::tag_type>();
    if constexpr (std::is_same_v<typename ParamDesc::requirement_tag,
                                  required_tag>) {
        oss << " [required]";
    }
    if (!desc.doc.empty()) {
        oss << " - " << desc.doc;
    }
    if constexpr (std::is_same_v<typename ParamDesc::tag_type, enum_tag>) {
        oss << " (values: "
            << get_valid_values_string<typename ParamDesc::param_type>()
            << ")";
    }
    oss << "\n";
}


template <typename... Params, size_t... Is>
void generate_doc_impl(const std::tuple<Params...>& params,
                       std::ostringstream& oss, const std::string& indent,
                       std::index_sequence<Is...>)
{
    (append_doc(std::get<Is>(params), oss, indent), ...);
}


}  // namespace detail


template <typename... Params>
void parse_params(const std::tuple<Params...>& params,
                  config_check_decorator& config, const pnode& config_node,
                  const registry& context, const type_descriptor& td)
{
    detail::parse_params_impl(params, config, config_node, context, td,
                              std::index_sequence_for<Params...>{});
}


template <typename... Params>
std::string generate_doc(const std::tuple<Params...>& params,
                         const std::string& indent = "  ")
{
    std::ostringstream oss;
    detail::generate_doc_impl(params, oss, indent,
                              std::index_sequence_for<Params...>{});
    return oss.str();
}


}  // namespace schema
}  // namespace config
}  // namespace gko


#endif  // GKO_CORE_CONFIG_CONFIG_SCHEMA_HPP_
