// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_SOLVER_KRYLOV_WORKSPACE_HPP_
#define GKO_CORE_SOLVER_KRYLOV_WORKSPACE_HPP_


#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/stop/criterion.hpp>
#include <ginkgo/core/stop/stopping_status.hpp>


namespace gko {
namespace solver {
namespace detail {


/**
 * IDs for the common workspace entries that every Krylov solver needs.
 * Solvers pass these to the context so it doesn't need to know about
 * the solver's specific workspace_traits.
 */
struct CommonWorkspaceIds {
    int one;
    int minus_one;
    int stop;
    int tmp;
};


/**
 * Signature for the iteration logging callback.
 * Decoupled from the specific log::Logger event signature - the solver
 * is responsible for forwarding these parameters to whatever logging
 * mechanism it uses.
 */
using iteration_logger_fn = std::function<void(
    int iter, const LinOp* r, const LinOp* residual_norm,
    const LinOp* implicit_sq, const array<stopping_status>* status,
    bool stopped)>;


/**
 * KrylovSolverContext encapsulates all the shared workspace management
 * boilerplate that every Krylov solver (CG, BiCGSTAB, GMRES, CGS, ...)
 * repeats inside its `apply_dense_impl`.
 *
 * Boundary design principles:
 *  1. No dependency on solver-specific workspace_traits
 *  2. No direct dependency on log::Logger event signatures
 *  3. No hardcoded stopping criterion IDs
 *  4. Solver pointer is private - only expose necessary interfaces
 *
 * It owns:
 *  - `setup_workspace()` call
 *  - common workspace allocations (`one_op`, `neg_one_op`, `stop_status`,
 *    `reduction_tmp`)
 *  - initial residual computation `r = b - A * x`
 *  - stop criterion generation
 *  - the iteration counter and `one_changed` bookkeeping
 *
 * After constructing a `KrylovSolverContext`, a solver only needs to:
 *  1. Allocate its *solver-specific* vectors/scalars (e.g. `p`, `z`, `q` for CG)
 *  2. Run its own initialization kernel on those vectors
 *  3. Hand the iteration formula as a callback to one of the `run_*_loop`
 *     methods, which manages stop-check, logging and loop flow.
 *
 * @tparam SolverBaseT  the solver base class (e.g. `EnablePreconditionedIterativeSolver`)
 * @tparam ValueType    the solver's value type (e.g. `double`)
 * @tparam VectorType   the dense vector type (may be distributed)
 */
template <typename SolverBaseT, typename ValueType, typename VectorType>
class KrylovSolverContext {
public:
    using LocalVector = matrix::Dense<ValueType>;
    using NormVector = typename LocalVector::absolute_type;

    /**
     * Proxy object for stop criterion updates.
     * Decouples the context from direct exposure of the stop criterion pointer.
     */
    class StopUpdater {
    public:
        StopUpdater(stop::Criterion* crit) : crit_{crit} {}

        template <typename... Args>
        auto num_iterations(Args&&... args)
        {
            return crit_->update().num_iterations(std::forward<Args>(args)...);
        }

        template <typename... Args>
        auto update(Args&&... args)
        {
            return crit_->update(std::forward<Args>(args)...);
        }

    private:
        stop::Criterion* crit_;
    };

    /**
     * Creates the shared Krylov workspace context.
     *
     * @param solver        pointer to the solver base instance, used for
     *                      `setup_workspace()` and workspace allocation calls.
     * @param dense_b       the right-hand side vector(s)
     * @param dense_x       the initial guess / solution vector(s)
     * @param ids           common workspace IDs for one, minus_one, stop, tmp
     * @param logger        callback for iteration completion events. The solver
     *                      is responsible for forwarding to its own logging.
     */
    KrylovSolverContext(SolverBaseT* solver, std::shared_ptr<const Executor> exec,
                        const VectorType* dense_b, VectorType* dense_x,
                        CommonWorkspaceIds ids,
                        iteration_logger_fn logger)
        : solver_{solver},
          exec_{std::move(exec)},
          dense_b_{dense_b},
          dense_x_{dense_x},
          num_rhs_{dense_b->get_size()[1]},
          ids_{std::move(ids)},
          log_iteration_{std::move(logger)}
    {
        solver_->setup_workspace();

        one_op_ =
            solver_->template create_workspace_fixed_scalar<ValueType>(
                ids_.one, 1, one<ValueType>());
        neg_one_op_ =
            solver_->template create_workspace_fixed_scalar<ValueType>(
                ids_.minus_one, 1, -one<ValueType>());
        stop_status_ = &solver_->template create_workspace_array<
            stopping_status>(ids_.stop, num_rhs_);
        reduction_tmp_ = &solver_->template create_workspace_array<char>(
            ids_.tmp);
    }

    /**
     * Computes the initial residual `r = b - A * x`.
     * This is the standard initial residual computation for Krylov methods.
     *
     * @param r  the residual vector to write into
     */
    void compute_initial_residual(VectorType* r) const
    {
        solver_->get_system_matrix()->apply(neg_one_op_, dense_x_, one_op_, r);
    }

    /**
     * Generates the stop criterion from the solver's criterion factory,
     * passing it the system matrix, b, x, and residual vector.
     *
     * @param r  the residual vector passed to the criterion
     * @return   the generated stop criterion
     */
    std::unique_ptr<stop::Criterion> generate_stop_criterion(
        const VectorType* r) const
    {
        return solver_->get_stop_criterion_factory()->generate(
            solver_->get_system_matrix(),
            std::shared_ptr<const LinOp>(dense_b_, [](const LinOp*) {}),
            dense_x_, r);
    }

    /**
     * Creates a workspace vector with the same size/stride/type as `templ`.
     * Wraps `create_workspace_op_with_config_of`.
     */
    VectorType* make_vector(int id, const VectorType* templ) const
    {
        return solver_->create_workspace_op_with_config_of(id, templ);
    }

    /**
     * Creates a workspace vector with a custom size but the same type as
     * `templ`. Wraps `create_workspace_op_with_type_of`.
     */
    VectorType* make_vector_with_size(int id, const VectorType* templ,
                                      dim<2> global_size,
                                      dim<2> local_size) const
    {
        return solver_->create_workspace_op_with_type_of(
            id, templ, global_size, local_size);
    }

    /**
     * Creates a workspace scalar (1 x num_rhs).
     * Wraps `create_workspace_scalar<ValueType>`.
     */
    LocalVector* make_scalar(int id) const
    {
        return solver_->template create_workspace_scalar<ValueType>(id,
                                                                   num_rhs_);
    }

    /**
     * Creates a workspace scalar of custom type and size.
     */
    template <typename ScalarType>
    matrix::Dense<ScalarType>* make_typed_scalar(int id,
                                                 size_type cols) const
    {
        return solver_->template create_workspace_scalar<ScalarType>(id, cols);
    }

    /**
     * Creates a workspace array of custom element type and size.
     * @tparam ElementType  the element type of the array (e.g. size_type)
     */
    template <typename ElementType>
    array<ElementType>& make_array(int id, size_type size) const
    {
        return solver_->template create_workspace_array<ElementType>(id, size);
    }

    /**
     * Creates a workspace op with custom type and size.
     * For GMRES's special-sized matrices (Hessenberg, etc.).
     */
    template <typename LinOpType, typename... Args>
    LinOpType* make_op(int id, Args&&... args) const
    {
        return solver_->template create_workspace_op<LinOpType>(
            id, std::forward<Args>(args)...);
    }

    const matrix::Dense<ValueType>* one_op() const { return one_op_; }
    const matrix::Dense<ValueType>* neg_one_op() const { return neg_one_op_; }
    array<stopping_status>& stop_status() const { return *stop_status_; }
    array<char>& reduction_tmp() const { return *reduction_tmp_; }
    const VectorType* dense_b() const { return dense_b_; }
    VectorType* dense_x() const { return dense_x_; }
    size_type num_rhs() const { return num_rhs_; }
    std::shared_ptr<const Executor> exec() const { return exec_; }

    /**
     * Performs the stop criterion check and logs the iteration event.
     * Used by the loop helpers, but also exposed for solvers like BiCGSTAB
     * that need extra intermediate stop checks inside an iteration.
     *
     * @param stopping_id    the relative stopping ID to pass to check()
     * @param iter           current iteration number
     * @param r              current residual vector
     * @param implicit_sq    implicit squared residual norm (or nullptr for
     *                       explicit norm solvers)
     * @param residual_norm  explicit residual norm (or nullptr for implicit
     *                       norm solvers)
     * @param check_solution whether to pass the solution to the criterion
     *                       (second `bool` argument to `check()`)
     * @return true if all RHS have converged
     */
    bool check_and_log(uint8 stopping_id, int iter, const VectorType* r,
                       const LinOp* implicit_sq, const LinOp* residual_norm,
                       bool check_solution = true)
    {
        const auto& updater = stop_criterion_->update()
                                  .num_iterations(iter)
                                  .residual(r)
                                  .solution(dense_x_);
        if (implicit_sq) {
            updater.implicit_sq_residual_norm(implicit_sq);
        }
        if (residual_norm) {
            updater.residual_norm(residual_norm);
        }
        const bool all_stopped = updater.check(
            stopping_id, check_solution, stop_status_, &one_changed_);
        log_iteration_(iter, r, residual_norm, implicit_sq, stop_status_,
                       all_stopped);
        return all_stopped;
    }

    /**
     * Sets the stop criterion to use for `check_and_log` calls.
     * Must be called before running the loop.
     */
    void set_stop_criterion(std::unique_ptr<stop::Criterion> crit)
    {
        stop_criterion_ = std::move(crit);
    }

    /**
     * Returns a proxy for updating the stop criterion.
     * For BiCGSTAB's intermediate stop checks that need custom residual.
     */
    StopUpdater stop_updater() const { return StopUpdater{stop_criterion_.get()}; }

    /**
     * Runs a Krylov iteration loop for solvers that use an *implicit squared
     * residual norm* (e.g. CG, BiCGSTAB, CGS).  The stop criterion uses
     * `.implicit_sq_residual_norm(rho)` and the logger receives `rho` as the
     * `implicit_tau_sq` argument.
     *
     * The loop follows the standard implicit-norm Krylov flow:
     *   1. Call `compute_metrics(iter)` to compute `rho` from the current
     *      residual `r`.
     *   2. Perform the stop criterion check and log `iteration_complete`.
     *   3. If all RHS have converged, exit the loop.
     *   4. Otherwise call `update(iter)` to compute the next `x` and `r` using
     *      the solver's iteration formula.
     *
     * @param stopping_id    the relative stopping ID to pass to check()
     * @param r                current residual vector (passed to stop/log)
     * @param rho              the implicit squared residual norm scalar
     *                         (written by `compute_metrics`)
     * @param compute_metrics  callable `void(int iter)` that computes `rho`
     *                         from the current residual `r`
     * @param update           callable `bool(int iter)` that performs the
     *                         solver-specific iteration update (computes next
     *                         x and r). Return `true` to terminate the loop
     *                         early (e.g. for intermediate convergence).
     */
    template <typename MetricsFn, typename UpdateFn>
    void run_implicit_sq_norm_loop(uint8 stopping_id, const VectorType* r,
                                   const LinOp* rho,
                                   MetricsFn&& compute_metrics,
                                   UpdateFn&& update)
    {
        int iter = -1;
        while (true) {
            ++iter;
            compute_metrics(iter);
            const bool all_stopped =
                check_and_log(stopping_id, iter, r, rho,
                              /*residual_norm=*/nullptr, true);
            if (all_stopped) break;
            if (update(iter)) break;
        }
    }

    /**
     * Runs a Krylov iteration loop for solvers that use an *explicit residual
     * norm* (e.g. GMRES). The stop criterion uses `.residual_norm(norm)` and
     * the logger receives `norm` as the `tau` argument.
     *
     * The loop follows the standard explicit-norm Krylov flow:
     *   1. Perform the stop criterion check using the *current*
     *      `residual_norm` (computed in the previous iteration or during
     *      setup).
     *   2. Log `iteration_complete`.
     *   3. If all RHS have converged, exit the loop.
     *   4. Otherwise call `body(iter)` to perform the solver's iteration
     *      formula, which computes the next iterate and updates
     *      `residual_norm`.
     *
     * @param stopping_id    the relative stopping ID to pass to check()
     * @param residual      current residual vector
     * @param residual_norm the explicit residual norm scalar. Must be valid
     *                      (i.e. computed from `residual`) before entering
     *                      the loop.
     * @param body          callable `bool(int iter)` performing the
     *                      solver-specific iteration update. Should update
     *                      `residual_norm` for the next iteration's stop
     *                      check. Return `true` to terminate the loop early.
     */
    template <typename BodyFn>
    void run_explicit_norm_loop(uint8 stopping_id, const VectorType* residual,
                                const LinOp* residual_norm, BodyFn&& body)
    {
        int iter = -1;
        while (true) {
            ++iter;
            const bool all_stopped =
                check_and_log(stopping_id, iter, residual,
                              /*implicit_sq=*/nullptr, residual_norm, false);
            if (all_stopped) break;
            if (body(iter)) break;
        }
    }

private:
    SolverBaseT* solver_;
    std::shared_ptr<const Executor> exec_;
    const VectorType* dense_b_;
    VectorType* dense_x_;
    size_type num_rhs_;
    CommonWorkspaceIds ids_;
    iteration_logger_fn log_iteration_;

    const matrix::Dense<ValueType>* one_op_;
    const matrix::Dense<ValueType>* neg_one_op_;
    array<stopping_status>* stop_status_;
    array<char>* reduction_tmp_;
    bool one_changed_{};

    std::unique_ptr<stop::Criterion> stop_criterion_;
};


}  // namespace detail
}  // namespace solver
}  // namespace gko


#endif  // GKO_CORE_SOLVER_KRYLOV_WORKSPACE_HPP_
