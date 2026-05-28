// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_CONFIG_ENUM_PARSER_HPP_
#define GKO_CORE_CONFIG_ENUM_PARSER_HPP_


#include <string>
#include <utility>
#include <vector>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/config/property_tree.hpp>


namespace gko {
namespace config {


template <typename EnumType>
struct enum_mapping {};


#define GKO_DEFINE_ENUM_MAPPING(EnumType, ...)                            \
    template <>                                                           \
    struct enum_mapping<EnumType> {                                       \
        using enum_type = EnumType;                                       \
        using entry_type = std::pair<std::string, enum_type>;             \
        static const std::vector<entry_type>& get_entries()               \
        {                                                                 \
            static const std::vector<entry_type> entries = {__VA_ARGS__}; \
            return entries;                                               \
        }                                                                 \
    }


template <typename EnumType>
inline EnumType parse_enum(const std::string& key, const pnode& config)
{
    const auto str = config.get_string();
    const auto& entries = enum_mapping<EnumType>::get_entries();
    for (const auto& pair : entries) {
        if (pair.first == str) {
            return pair.second;
        }
    }
    std::string valid_values = "[";
    for (const auto& pair : entries) {
        valid_values += " " + pair.first;
    }
    valid_values += " ]";
    GKO_INVALID_STATE("The value >" + str +
                      "< is invalid for the entry >" + key +
                      "<. Valid values are: " + valid_values);
}


template <typename EnumType>
inline std::vector<std::string> get_valid_values()
{
    std::vector<std::string> result;
    const auto& entries = enum_mapping<EnumType>::get_entries();
    result.reserve(entries.size());
    for (const auto& pair : entries) {
        result.push_back(pair.first);
    }
    return result;
}


template <typename EnumType>
inline std::string get_valid_values_string()
{
    std::string result;
    const auto& entries = enum_mapping<EnumType>::get_entries();
    for (const auto& pair : entries) {
        if (!result.empty()) {
            result += ", ";
        }
        result += pair.first;
    }
    return result;
}


template <typename EnumType>
inline std::string get_enum_doc()
{
    return std::string(typeid(EnumType).name()) + ": " +
           get_valid_values_string<EnumType>();
}


}  // namespace config
}  // namespace gko


#endif  // GKO_CORE_CONFIG_ENUM_PARSER_HPP_
