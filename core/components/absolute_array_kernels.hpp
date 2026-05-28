// SPDX-FileCopyrightText: 2017 - 2024 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_COMPONENTS_ABSOLUTE_ARRAY_KERNELS_HPP_
#define GKO_CORE_COMPONENTS_ABSOLUTE_ARRAY_KERNELS_HPP_

#if !defined(GKO_INTERNAL)
#error 
    "This header is internal to Ginkgo and must not be included by external code. "
    "It contains kernel declarations used exclusively by backend compilation units."
#endif



#include <memory>

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>

#include "core/base/kernel_framework.hpp"


namespace gko {
namespace kernels {


#define GKO_DECLARE_INPLACE_ABSOLUTE_ARRAY_KERNEL(ValueType)                 \
    void inplace_absolute_array(std::shared_ptr<const DefaultExecutor> exec, \
                                ValueType* data, size_type num_entries)

#define GKO_DECLARE_OUTPLACE_ABSOLUTE_ARRAY_KERNEL(ValueType)                 \
    void outplace_absolute_array(std::shared_ptr<const DefaultExecutor> exec, \
                                 const ValueType* in, size_type num_entries,  \
                                 remove_complex<ValueType>* out)


#define GKO_DECLARE_ALL_AS_TEMPLATES                      \
    template <typename ValueType>                         \
    GKO_DECLARE_INPLACE_ABSOLUTE_ARRAY_KERNEL(ValueType); \
    template <typename ValueType>                         \
    GKO_DECLARE_OUTPLACE_ABSOLUTE_ARRAY_KERNEL(ValueType)


GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES(components,
                                        GKO_DECLARE_ALL_AS_TEMPLATES);


#undef GKO_DECLARE_ALL_AS_TEMPLATES


}  // namespace kernels
}  // namespace gko


#endif  // GKO_CORE_COMPONENTS_ABSOLUTE_ARRAY_KERNELS_HPP_
