// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_SOLVER_MIXED_REFINEMENT_STRATEGY_HPP_
#define GKO_PUBLIC_CORE_SOLVER_MIXED_REFINEMENT_STRATEGY_HPP_


#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>


namespace gko {
namespace solver {
namespace mixed {


/**
 * The MixedRefinementStrategy captures the precision choices for a
 * mixed-precision iterative refinement solver.
 *
 * Ginkgo's Krylov solvers (CG, GMRES, BiCGSTAB, ...) are templated on a single
 * `ValueType`, which determines the precision of the system matrix, the
 * iteration vectors, the preconditioner and the stopping criterion.  To
 * express the mixed-precision workflow ("run the inner Krylov solver in a
 * lower precision while keeping the matrix / residual / convergence test in
 * a higher precision"), this strategy decouples the four precision
 * dimensions explicitly:
 *
 *   1. matrix_precision         - precision used for the system matrix A
 *   2. residual_precision       - precision used for the residual r = b - A x
 *   3. preconditioner_precision - precision used by the inner preconditioner
 *   4. krylov_precision         - precision used for the Krylov iteration
 *                                 vectors and the inner solve
 *   5. stopping_precision       - precision used by the convergence
 *                                 criterion
 *
 * Any of the five dimensions can be set independently.  The strategy also
 * exposes two logical aggregates that match the two most common use cases:
 *
 *   - outer_precision = matrix_precision = residual_precision
 *     = stopping_precision.  This is the precision of the surrounding
 *     iterative-refinement loop.
 *   - inner_precision = preconditioner_precision = krylov_precision.
 *     This is the precision in which the inner Krylov solver and its
 *     preconditioner run.
 *
 * The strategy is used both at compile time (as a type) and at run time
 * (via `parameters_type`) by `MixedRefinement` and the
 * `mixed_apply_one_iteration` helper.
 *
 * @tparam OuterPrecision   precision of the outer refinement loop (vectors
 *                          `b`, `x` and the residual).
 * @tparam InnerPrecision   precision used by the inner Krylov solver and its
 *                          preconditioner.
 *
 * @ingroup solver
 * @ingroup mixed_precision
 */
template <typename OuterPrecision = default_precision,
          typename InnerPrecision = next_precision_base<OuterPrecision>>
struct MixedRefinementStrategy {
    /** Precision of the outer iterative-refinement loop. */
    using outer_precision = OuterPrecision;
    /** Precision of the inner Krylov solver and its preconditioner. */
    using inner_precision = InnerPrecision;

    /** Precision of the system matrix (default: outer_precision). */
    using matrix_precision = OuterPrecision;
    /** Precision of the residual (default: outer_precision). */
    using residual_precision = OuterPrecision;
    /** Precision of the preconditioner (default: inner_precision). */
    using preconditioner_precision = InnerPrecision;
    /** Precision of the Krylov vectors (default: inner_precision). */
    using krylov_precision = InnerPrecision;
    /** Precision of the stopping criterion (default: outer_precision). */
    using stopping_precision = OuterPrecision;
};


/**
 * Convenience alias for the default two-level mixed-precision strategy:
 * outer precision is the library default (double), inner precision is float.
 */
using DefaultMixedRefinementStrategy =
    MixedRefinementStrategy<double, float>;


}  // namespace mixed
}  // namespace solver
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_SOLVER_MIXED_REFINEMENT_STRATEGY_HPP_
