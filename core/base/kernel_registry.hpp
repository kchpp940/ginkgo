// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_BASE_KERNEL_REGISTRY_HPP_
#define GKO_CORE_BASE_KERNEL_REGISTRY_HPP_


#if !defined(GKO_INTERNAL)
#error \
    "This header is internal to Ginkgo and must not be included by external code. " \
    "It provides the kernel registration framework used exclusively by backend " \
    "compilation units. Include core/base/kernel_framework.hpp for the full kernel framework."
#endif


#include "core/base/kernel_instantiation.hpp"


/**
 * @file kernel_registry.hpp
 *
 * @brief Unified kernel registration and instantiation framework.
 *
 * This header provides a centralized mechanism for registering kernel
 * instantiations across all backends. Instead of repeating identical
 * instantiation lists in each backend's kernel files, kernels are registered
 * once in module-specific registry files, and backend files include the
 * registry to automatically generate all instantiations.
 *
 * ## Problem Statement
 *
 * Before this framework, adding a new kernel required:
 * 1. Adding GKO_DECLARE_*_KERNEL macro in core/module/kernels.hpp
 * 2. Adding template implementation in reference/module/kernels.cpp
 * 3. Adding GKO_BACKEND_INSTANTIATE_* call in reference/module/kernels.cpp
 * 4. Repeating steps 2-3 for omp, cuda, hip, dpcpp backends
 * 5. Potentially updating common/unified or common/cuda_hip as well
 *
 * ## Solution
 *
 * With this framework:
 * 1. Add GKO_DECLARE_*_KERNEL macro in core/module/kernels.hpp
 * 2. Add template implementation in the appropriate backend file(s)
 * 3. Register the kernel once in core/module/kernel_instantiations.hpp
 * 4. All backends automatically pick up the instantiation via the registry
 *
 * ## Usage
 *
 * In `core/module/kernel_instantiations.hpp`:
 * @code
 *   #pragma once
 *
 *   #include "core/base/kernel_registry.hpp"
 *   #include "core/module/kernels.hpp"
 *
 *   GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE,
 *                          GKO_DECLARE_CSR_SPMV_KERNEL);
 *   GKO_INSTANTIATE_KERNEL(GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_TYPE,
 *                          GKO_DECLARE_CG_INITIALIZE_KERNEL);
 * @endcode
 *
 * In a backend kernel file (e.g., `omp/module/kernels.cpp`):
 * @code
 *   #include "core/module/kernels.hpp"
 *   // ... kernel implementations ...
 *   #include "core/module/kernel_instantiations.hpp"
 * @endcode
 */


// clang-format off


/**
 * @defgroup kernel_registry Kernel Registration Macros
 * @{
 */

/**
 * Registers a single kernel for instantiation.
 *
 * @param _instantiator  The instantiation macro (e.g.,
 *                       GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE)
 * @param _kernel_macro  The kernel declaration macro (e.g.,
 *                       GKO_DECLARE_CSR_SPMV_KERNEL)
 */
#define GKO_INSTANTIATE_KERNEL(_instantiator, _kernel_macro)                \
    _instantiator(_kernel_macro);

/**
 * Registers a kernel with additional arguments for the instantiator.
 *
 * @param _instantiator  The instantiation macro
 * @param _kernel_macro  The kernel declaration macro
 * @param ...            Additional arguments to pass to the instantiator
 */
#define GKO_INSTANTIATE_KERNEL_ARGS(_instantiator, _kernel_macro, ...)      \
    _instantiator(_kernel_macro, __VA_ARGS__);

/** @} */  // end of kernel_registry group


#endif  // GKO_CORE_BASE_KERNEL_REGISTRY_HPP_
