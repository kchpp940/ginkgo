// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_MATRIX_SPARSE_CONVERSION_PIPELINE_KERNELS_HPP_
#define GKO_CORE_MATRIX_SPARSE_CONVERSION_PIPELINE_KERNELS_HPP_


#include <ginkgo/core/base/device_matrix_data.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/types.hpp>

#include "core/base/kernel_declaration.hpp"


namespace gko {
namespace kernels {
namespace sparse_conversion {


#define GKO_DECLARE_ALL_AS_TEMPLATES                                          \
    template <typename ValueType, typename IndexType>                         \
    void preprocess_device_data(                                              \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        device_matrix_data<ValueType, IndexType>* data)


GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES(sparse_conversion,
                                        GKO_DECLARE_ALL_AS_TEMPLATES);


#undef GKO_DECLARE_ALL_AS_TEMPLATES


}  // namespace sparse_conversion
}  // namespace kernels
}  // namespace gko


#endif  // GKO_CORE_MATRIX_SPARSE_CONVERSION_PIPELINE_KERNELS_HPP_
