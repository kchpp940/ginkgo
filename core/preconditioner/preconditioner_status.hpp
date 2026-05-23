// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_PRECONDITIONER_PRECONDITIONER_STATUS_HPP_
#define GKO_CORE_PRECONDITIONER_PRECONDITIONER_STATUS_HPP_


#include <string>
#include <type_traits>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>


namespace gko {
namespace preconditioner {
namespace status {


/**
 * Status flags for preconditioner generation.
 */
enum class pivot_status : int {
    success = 0,
    zero_pivot = 1,
    near_zero_pivot = 2,
    non_finite_value = 3
};


/**
 * Helper to get a human-readable type name.
 */
template <typename T>
std::string get_type_name()
{
    if (std::is_same<T, float>::value) return "float";
    if (std::is_same<T, double>::value) return "double";
    if (std::is_same<T, std::complex<float>>::value) return "std::complex<float>";
    if (std::is_same<T, std::complex<double>>::value) return "std::complex<double>";
    if (std::is_same<T, int32>::value) return "int32";
    if (std::is_same<T, int64>::value) return "int64";
    return "unknown";
}


/**
 * Checks if any pivot failure occurred and throws an exception with detailed
 * information about the preconditioner type and value type.
 *
 * @tparam ValueType  the value type used in the preconditioner
 * @tparam IndexType  the index type used in the preconditioner
 *
 * @param status_array  array of status flags, one per pivot/block
 * @param num_elements  number of elements to check
 * @param preconditioner_name  name of the preconditioner for error messages
 *
 * @throws InvalidState if any pivot failure is detected
 */
template <typename ValueType, typename IndexType>
void check_pivot_status(const array<int>& status_array, size_type num_elements,
                        const std::string& preconditioner_name)
{
    bool has_zero_pivot = false;
    bool has_near_zero_pivot = false;
    size_type first_zero_pivot = 0;
    size_type first_near_zero_pivot = 0;

    for (size_type i = 0; i < num_elements; ++i) {
        const auto status = static_cast<pivot_status>(status_array.get_const_data()[i]);
        if (status == pivot_status::zero_pivot && !has_zero_pivot) {
            has_zero_pivot = true;
            first_zero_pivot = i;
        } else if (status == pivot_status::near_zero_pivot && !has_near_zero_pivot) {
            has_near_zero_pivot = true;
            first_near_zero_pivot = i;
        }
    }

    if (has_zero_pivot) {
        GKO_INVALID_STATE(preconditioner_name +
                          "<" + get_type_name<ValueType>() + ", " +
                          get_type_name<IndexType>() +
                          ">: zero pivot detected at index " +
                          std::to_string(first_zero_pivot) +
                          ", preconditioner generation failed");
    }
    if (has_near_zero_pivot) {
        GKO_INVALID_STATE(
            preconditioner_name +
            "<" + get_type_name<ValueType>() + ", " +
            get_type_name<IndexType>() +
            ">: near-zero pivot detected at index " +
            std::to_string(first_near_zero_pivot) +
            ", preconditioner generation failed");
    }
}


/**
 * Checks if any value in the array is non-finite and throws an exception with
 * detailed information about the preconditioner type and value type.
 *
 * @tparam ValueType  the value type used in the preconditioner
 * @tparam IndexType  the index type used in the preconditioner
 *
 * @param values  array of values to check
 * @param num_elements  number of elements to check
 * @param preconditioner_name  name of the preconditioner for error messages
 *
 * @throws InvalidState if any non-finite value is detected
 */
template <typename ValueType, typename IndexType>
void check_non_finite(const array<ValueType>& values, size_type num_elements,
                      const std::string& preconditioner_name)
{
    for (size_type i = 0; i < num_elements; ++i) {
        if (!is_finite(values.get_const_data()[i])) {
            GKO_INVALID_STATE(
                preconditioner_name +
                "<" + get_type_name<ValueType>() + ", " +
                get_type_name<IndexType>() +
                ">: non-finite value detected at index " +
                std::to_string(i) +
                ", preconditioner generation failed");
        }
    }
}


}  // namespace status
}  // namespace preconditioner
}  // namespace gko


#endif  // GKO_CORE_PRECONDITIONER_PRECONDITIONER_STATUS_HPP_

