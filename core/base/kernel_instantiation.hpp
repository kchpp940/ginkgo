// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_BASE_KERNEL_INSTANTIATION_HPP_
#define GKO_CORE_BASE_KERNEL_INSTANTIATION_HPP_


#if !defined(GKO_INTERNAL)
#error \
    "This header is internal to Ginkgo and must not be included by external code. " \
    "It provides kernel instantiation macros used exclusively by backend compilation units. " \
    "Include core/base/kernel_framework.hpp for the full kernel framework."
#endif


#include <ginkgo/core/base/types.hpp>

#include "core/base/kernel_declaration.hpp"
#include "core/base/mixed_precision_types.hpp"


// clang-format off

/**
 * @file kernel_instantiation.hpp
 *
 * Unified template-instantiation helpers for backend kernel files.
 *
 * Every backend `*_kernels.cpp` ends with a large sequence of
 * `GKO_INSTANTIATE_FOR_EACH_<type>(GKO_DECLARE_<OP>_KERNEL)` lines that are
 * identical across the 5 executors (Reference, OMP, CUDA, HIP, DPCPP).
 * The only difference is the first parameter of each kernel template, which
 * names the backend executor class.
 *
 * The macros in this header let a backend file express its instantiation list
 * in terms of the shared `GKO_FORALL_EXECUTORS` X-macro and a single
 * backend-specific "declaration" macro, removing a large amount of
 * per-backend boilerplate while keeping the kernel interface unchanged.
 *
 * Usage in a backend file (e.g. `omp/matrix/csr_kernels.cpp`):
 *
 * @code
 *   #include "core/base/kernel_instantiation.hpp"
 *
 *   // After the last template definition:
 *   GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
 *       GKO_DECLARE_CSR_SPMV_KERNEL);
 *   GKO_BACKEND_INSTANTIATE_FOR_EACH_INDEX_TYPE(
 *       GKO_DECLARE_CSR_BUILD_LOOKUP_KERNEL);
 * @endcode
 *
 * The macro `GKO_BACKEND_INSTANTIATE_FOR_EACH_*` resolves to the corresponding
 * `GKO_INSTANTIATE_FOR_EACH_*` from `types.hpp` / `mixed_precision_types.hpp`,
 * so it is purely a rename for readability and for future global refactors
 * (e.g. stage 2/3 fallback, cross-backend test injection).
 */


// ---------------------------------------------------------------------------
// Thin forwarding aliases.  Every `GKO_INSTANTIATE_FOR_EACH_*` used anywhere
// in the backend kernel files has a corresponding `GKO_BACKEND_INSTANTIATE_*`
// here.  Adding a new variant?  Add one line below and re-run the batch sed:
//   s/GKO_INSTANTIATE_FOR_EACH_/GKO_BACKEND_INSTANTIATE_FOR_EACH_/g
// ---------------------------------------------------------------------------

// -- value types (types.hpp) --
#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_TYPE(_macro)                  \
    GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_TYPE_BASE(_macro)             \
    GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE_BASE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE(_macro)      \
    GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE_BASE(_macro) \
    GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_TYPE_BASE(_macro)

// -- index types (types.hpp) --
#define GKO_BACKEND_INSTANTIATE_FOR_EACH_INDEX_TYPE(_macro)                  \
    GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE(_macro)     \
    GKO_INSTANTIATE_FOR_EACH_LOCAL_GLOBAL_INDEX_TYPE(_macro)

// -- value + index combinations (types.hpp) --
#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(_macro)        \
    GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_AND_INT32_TYPE(_macro)        \
    GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INT32_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE(   \
    _macro)                                                                  \
    GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_AND_SCALAR_TYPE(_macro)       \
    GKO_INSTANTIATE_FOR_EACH_VALUE_AND_SCALAR_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(  \
    _macro)                                                                  \
    GKO_INSTANTIATE_FOR_EACH_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(_macro) \
    GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_LOCAL_GLOBAL_INDEX_TYPE(  \
        _macro)

// -- mixed precision (mixed_precision_types.hpp) --
#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_AND_INDEX_TYPE(_macro)  \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_AND_INDEX_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE(_macro, ...)       \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_AND_INDEX_TYPE_2(       \
    _macro)                                                                  \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_AND_INDEX_TYPE_2(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_2(_macro, ...)     \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_2(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT1(_macro, ...) \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT1(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT2(_macro, ...) \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT2(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT3(_macro, ...) \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT3(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT4(_macro, ...) \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT4(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT5(_macro, ...) \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT5(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT6(_macro, ...) \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT6(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT7(_macro, ...) \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT7(_macro, __VA_ARGS__)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT8(_macro, ...) \
    GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_TYPE_SPLIT8(_macro, __VA_ARGS__)

// -- value conversion / copy (types.hpp) --
#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_CONVERSION(_macro)            \
    GKO_INSTANTIATE_FOR_EACH_VALUE_CONVERSION(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_CONVERSION_OR_COPY(_macro)    \
    GKO_INSTANTIATE_FOR_EACH_VALUE_CONVERSION_OR_COPY(_macro)

// -- other (types.hpp) --
#define GKO_BACKEND_INSTANTIATE_FOR_EACH_COMBINED_VALUE_AND_INDEX_TYPE(_macro) \
    GKO_INSTANTIATE_FOR_EACH_COMBINED_VALUE_AND_INDEX_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_POD_TYPE(_macro)                    \
    GKO_INSTANTIATE_FOR_EACH_POD_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_TEMPLATE_TYPE(_macro)               \
    GKO_INSTANTIATE_FOR_EACH_TEMPLATE_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_VALUE_TYPE_PAIR(_macro)             \
    GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE_PAIR(_macro)

// -- CB_GMRES specific (defined in cb_gmres_kernels.hpp) --
#define GKO_BACKEND_INSTANTIATE_FOR_EACH_CB_GMRES_TYPE(_macro)               \
    GKO_INSTANTIATE_FOR_EACH_CB_GMRES_TYPE(_macro)

#define GKO_BACKEND_INSTANTIATE_FOR_EACH_CB_GMRES_CONST_TYPE(_macro)         \
    GKO_INSTANTIATE_FOR_EACH_CB_GMRES_CONST_TYPE(_macro)


// ---------------------------------------------------------------------------
// Higher-level helper: instantiate a kernel for every backend with a single
// declaration macro.  Useful when all 5 executors share the same
// instantiation list (the common case).
// ---------------------------------------------------------------------------
#define GKO_INSTANTIATE_FOR_BACKEND(_backend_ns, _declare_macro,            \
                                    _value_instantiator)                    \
    _value_instantiator(_declare_macro)


// clang-format on


#endif  // GKO_CORE_BASE_KERNEL_INSTANTIATION_HPP_
