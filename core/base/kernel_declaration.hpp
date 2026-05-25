// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_BASE_KERNEL_DECLARATION_HPP_
#define GKO_CORE_BASE_KERNEL_DECLARATION_HPP_


#include <ginkgo/core/base/exception_helpers.hpp>


// clang-format off

// ---------------------------------------------------------------------------
// Executor list
// ---------------------------------------------------------------------------

/**
 * Unified X-macro over every supported kernel executor namespace.
 *
 * Any macro logic that needs to iterate the executor backends should call
 * @p X with the (namespace-name, executor-class) pair for each backend.
 * This is the single source of truth for the executor list; any new backend
 * (or removal of an existing one) only needs to touch this macro.
 *
 * @param X  a macro taking two arguments:
 *            - the namespace name (e.g. `omp`, `cuda`)
 *            - the corresponding executor class name (e.g. `OmpExecutor`)
 */
#define GKO_FORALL_EXECUTORS(X)                                              \
    X(omp, OmpExecutor)                                                      \
    X(cuda, CudaExecutor)                                                    \
    X(reference, ReferenceExecutor)                                          \
    X(hip, HipExecutor)                                                      \
    X(dpcpp, DpcppExecutor)


/**
 * Expands @p X inside every executor's kernel namespace for a given
 * sub-namespace @p _kernel_namespace.
 *
 * Equivalent to, for each executor backend E:
 * @code
 *   namespace E { namespace _kernel_namespace { __VA_ARGS__; } }
 * @endcode
 *
 * @param _kernel_namespace  the kernel sub-namespace (e.g. `csr`, `ell`)
 * @param ...                any sequence of declarations / templates to
 *                           emit in each namespace
 */
#define GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES(_kernel_namespace, ...)      \
    namespace omp {                                                          \
    namespace _kernel_namespace {                                            \
    __VA_ARGS__;                                                             \
    }                                                                        \
    }                                                                        \
    namespace cuda {                                                         \
    namespace _kernel_namespace {                                            \
    __VA_ARGS__;                                                             \
    }                                                                        \
    }                                                                        \
    namespace reference {                                                    \
    namespace _kernel_namespace {                                            \
    __VA_ARGS__;                                                             \
    }                                                                        \
    }                                                                        \
    namespace hip {                                                          \
    namespace _kernel_namespace {                                            \
    __VA_ARGS__;                                                             \
    }                                                                        \
    }                                                                        \
    namespace dpcpp {                                                        \
    namespace _kernel_namespace {                                            \
    __VA_ARGS__;                                                             \
    }                                                                        \
    }                                                                        \
    static_assert(true,                                                      \
                  "This assert is used to counter the false positive extra " \
                  "semi-colon warnings")


// ---------------------------------------------------------------------------
// Operation registration helpers
// ---------------------------------------------------------------------------
//
// The standard pattern in every core/*.cpp file is:
//
//   GKO_REGISTER_OPERATION(foo, csr::foo);
//   GKO_REGISTER_OPERATION(bar, csr::bar);
//
// where the operation name equals the kernel's local name (only the namespace
// qualifier differs).  GKO_REGISTER_OP shortens this while keeping
// GKO_REGISTER_OPERATION itself fully functional.

/**
 * Register a kernel whose local name equals the operation name.
 *
 * `GKO_REGISTER_OP(csr, spmv)` expands to
 * `GKO_REGISTER_OPERATION(spmv, csr::spmv)`.
 *
 * @param _ns   the kernel namespace (e.g. `csr`, `dense`)
 * @param _name the kernel / operation name
 */
#define GKO_REGISTER_OP(_ns, _name)                                            \
    GKO_REGISTER_OPERATION(_name, _ns::_name)


/**
 * Batch-register multiple kernels inside one namespace.  Shorthand for
 * repeated GKO_REGISTER_OP calls.
 *
 * @code
 *   GKO_REGISTER_OPS(csr, spmv, advanced_spmv, spgemm);
 * @endcode
 *
 * @param _ns    the kernel sub-namespace (e.g. `csr`, `dense`)
 * @param ...    one or more kernel local names
 */
#define GKO_REGISTER_OPS(_ns, ...)                                             \
    GKO_DETAIL_FOR_EACH(GKO_DETAIL_REGISTER_ONE, _ns, __VA_ARGS__)

#define GKO_DETAIL_REGISTER_ONE(_ns, _name)                                   \
    GKO_REGISTER_OP(_ns, _name)


// ---------------------------------------------------------------------------
// Fallback helpers
// ---------------------------------------------------------------------------
//
// These helpers provide controlled fallback to the master (reference) executor
// at specific call sites, rather than as a global dispatch layer.  They are
// intended for use where a kernel is known to be unimplemented on some
// backends (i.e. the backend source contains GKO_NOT_IMPLEMENTED).

/**
 * Clone an object to the master executor, run a compound statement on it,
 * and let the clone go out of scope automatically.
 *
 * Usage pattern (typical for `write(mat_data&)` methods):
 * @code
 *   GKO_WITH_MASTER_CLONE(this, master_obj, {
 *       data = {master_obj->get_size(), {}};
 *       for (size_type i = 0; i < data.size[0]; ++i) {
 *           // access host-side data via master_obj->get_const_...()
 *       }
 *   });
 * @endcode
 *
 * @param _ptr   pointer to the object to clone (usually `this`)
 * @param _var   name of the master-clone variable
 * @param ...    compound statement executed with `_var` in scope
 */
#define GKO_WITH_MASTER_CLONE(_ptr, _var, ...)                                  \
    do {                                                                       \
        auto _var = ::gko::make_temporary_clone(                               \
            (_ptr)->get_executor()->get_master(), (_ptr));                     \
        do {                                                                   \
            __VA_ARGS__                                                        \
        } while (0);                                                           \
    } while (0)


/**
 * Run an operation with automatic fallback to the master executor if the
 * backend kernel throws gko::NotImplemented.
 *
 * Usage:
 * @code
 *   GKO_RUN_WITH_FALLBACK(exec, make_spmv(a, b, c));
 * @endcode
 *
 * This is equivalent to:
 *   try { op->run(exec); }
 *   catch (const gko::NotImplemented&) { op->run(exec->get_master()); }
 *
 * @param _exec  executor to run on
 * @param _op    operation to run (e.g. make_spmv(...))
 */
#define GKO_RUN_WITH_FALLBACK(_exec, _op)                                      \
    do {                                                                       \
        try {                                                                  \
            (_exec)->run(_op);                                                 \
        } catch (const ::gko::NotImplemented&) {                               \
            (_exec)->get_master()->run(_op);                                   \
        }                                                                      \
    } while (0)


// ---------------------------------------------------------------------------
// Variadic for-each (NARG-based, up to 30 arguments)
// ---------------------------------------------------------------------------

#define GKO_DETAIL_NARG(...) GKO_DETAIL_NARG_(__VA_ARGS__, GKO_DETAIL_RSEQ_N())
#define GKO_DETAIL_NARG_(...) GKO_DETAIL_ARG_N(__VA_ARGS__)
#define GKO_DETAIL_ARG_N(                                                      \
    _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16,   \
    _17, _18, _19, _20, _21, _22, _23, _24, _25, _26, _27, _28, _29, _30, N,  \
    ...)                                                                       \
    N
#define GKO_DETAIL_RSEQ_N()                                                    \
    30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, \
        12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0

#define GKO_DETAIL_FOR_EACH_1(_f, _ns, _x)       _f(_ns, _x)
#define GKO_DETAIL_FOR_EACH_2(_f, _ns, _x, ...)  _f(_ns, _x) GKO_DETAIL_FOR_EACH_1(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_3(_f, _ns, _x, ...)  _f(_ns, _x) GKO_DETAIL_FOR_EACH_2(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_4(_f, _ns, _x, ...)  _f(_ns, _x) GKO_DETAIL_FOR_EACH_3(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_5(_f, _ns, _x, ...)  _f(_ns, _x) GKO_DETAIL_FOR_EACH_4(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_6(_f, _ns, _x, ...)  _f(_ns, _x) GKO_DETAIL_FOR_EACH_5(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_7(_f, _ns, _x, ...)  _f(_ns, _x) GKO_DETAIL_FOR_EACH_6(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_8(_f, _ns, _x, ...)  _f(_ns, _x) GKO_DETAIL_FOR_EACH_7(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_9(_f, _ns, _x, ...)  _f(_ns, _x) GKO_DETAIL_FOR_EACH_8(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_10(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_9(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_11(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_10(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_12(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_11(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_13(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_12(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_14(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_13(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_15(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_14(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_16(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_15(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_17(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_16(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_18(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_17(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_19(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_18(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_20(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_19(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_21(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_20(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_22(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_21(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_23(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_22(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_24(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_23(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_25(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_24(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_26(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_25(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_27(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_26(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_28(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_27(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_29(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_28(_f, _ns, __VA_ARGS__)
#define GKO_DETAIL_FOR_EACH_30(_f, _ns, _x, ...) _f(_ns, _x) GKO_DETAIL_FOR_EACH_29(_f, _ns, __VA_ARGS__)

#define GKO_DETAIL_FOR_EACH(f, ...)                                           \
    GKO_DETAIL_PASTE(GKO_DETAIL_FOR_EACH_, GKO_DETAIL_NARG(__VA_ARGS__))      \
    (f, __VA_ARGS__)

#define GKO_DETAIL_PASTE_(a, b) a##b
#define GKO_DETAIL_PASTE(a, b)  GKO_DETAIL_PASTE_(a, b)


// clang-format on


#endif  // GKO_CORE_BASE_KERNEL_DECLARATION_HPP_
