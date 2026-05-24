// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_SOLVER_MIXED_REFINEMENT_HPP_
#define GKO_PUBLIC_CORE_SOLVER_MIXED_REFINEMENT_HPP_


#include <memory>
#include <utility>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/config/registry.hpp>
#include <ginkgo/core/config/type_descriptor.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/identity.hpp>
#include <ginkgo/core/solver/mixed_refinement_strategy.hpp>
#include <ginkgo/core/solver/solver_base.hpp>
#include <ginkgo/core/stop/combined.hpp>
#include <ginkgo/core/stop/criterion.hpp>
#include <ginkgo/core/stop/iteration.hpp>


namespace gko {
namespace solver {
namespace mixed {


/**
 * MixedRefinement is a configurable iterative-refinement wrapper that runs an
 * inner Krylov solver (CG, GMRES, BiCGSTAB, ...) in a different precision
 * than the surrounding refinement loop.
 *
 * The outer loop (matrix-vector product, residual computation, convergence
 * check) runs in the `ValueType` precision of this LinOp, while the inner
 * Krylov solver is generated with the precision requested by
 * `parameters.inner_value_type` (or, equivalently, by the `Strategy`
 * compile-time parameter of `apply_with_strategy`).  This fully decouples
 * the four precision dimensions:
 *
 *   - matrix precision        (== ValueType of this solver)
 *   - residual precision      (== ValueType of this solver)
 *   - preconditioner precision(== parameters.inner_value_type)
 *   - Krylov iteration vector precision (== parameters.inner_value_type)
 *   - stopping-criterion precision (== ValueType of this solver)
 *
 * The inner solver is built via the standard Ginkgo factory parameter
 * `generated_inner_solver` / `inner_solver`, so the same refinement scheme
 * can be reused with any Krylov solver (CG, GMRES, BiCGSTAB, ...) on any
 * executor (Reference, OpenMP, CUDA, HIP, DPC++).
 *
 * Typical usage:
 * @code
 *   // Build an inner solver in single precision
 *   auto inner_factory =
 *       solver::Cg<float>::build()
 *           .with_criteria(
 *               stop::Iteration::build().with_max_iters(20))
 *           .on(exec);
 *   // Wrap it in a double-precision mixed-precision refinement
 *   auto solver =
 *       solver::mixed::MixedRefinement<double>::build()
 *           .with_inner_solver(inner_factory)
 *           .with_criteria(stop::ResidualNorm<>::build()
 *                              .with_reduction_factor(1e-12))
 *           .on(exec)
 *           ->generate(system_matrix_double);
 *   solver->apply(b, x);
 * @endcode
 *
 * The same code works verbatim if `Cg<float>` is replaced with
 * `Gmres<float>` or `Bicgstab<float>`.
 *
 * @tparam ValueType  precision of the outer refinement loop (matrix,
 *                    residual, convergence criterion, vectors `b` and `x`).
 *
 * @ingroup solver
 * @ingroup mixed_precision
 * @ingroup LinOp
 */
template <typename ValueType = default_precision>
class MixedRefinement
    : public EnableLinOp<MixedRefinement<ValueType>>,
      public EnableSolverBase<MixedRefinement<ValueType>>,
      public EnableIterativeBase<MixedRefinement<ValueType>>,
      public EnableApplyWithInitialGuess<MixedRefinement<ValueType>>,
      public Transposable {
    friend class EnableLinOp<MixedRefinement>;
    friend class EnablePolymorphicObject<MixedRefinement, LinOp>;
    friend class EnableApplyWithInitialGuess<MixedRefinement>;
    GKO_ASSERT_SUPPORTED_VALUE_TYPE;

public:
    using value_type = ValueType;
    using transposed_type = MixedRefinement<ValueType>;

    std::unique_ptr<LinOp> transpose() const override;

    std::unique_ptr<LinOp> conj_transpose() const override;

    bool apply_uses_initial_guess() const override
    {
        return this->get_default_initial_guess() ==
               initial_guess_mode::provided;
    }

    /** Returns the inner Krylov solver (stored by the factory). */
    std::shared_ptr<const LinOp> get_inner_solver() const
    {
        return inner_solver_;
    }

    /** Replaces the inner Krylov solver. */
    void set_inner_solver(std::shared_ptr<const LinOp> new_inner_solver);

    MixedRefinement& operator=(const MixedRefinement&);
    MixedRefinement& operator=(MixedRefinement&&);
    MixedRefinement(const MixedRefinement&);
    MixedRefinement(MixedRefinement&&);

    class Factory;

    struct parameters_type
        : enable_iterative_solver_factory_parameters<parameters_type, Factory> {
        /**
         * Factory for the inner Krylov solver.  The inner solver typically
         * runs in a lower precision than this solver, e.g. `Cg<float>`
         * inside a `MixedRefinement<double>`.
         */
        std::shared_ptr<const LinOpFactory> GKO_DEFERRED_FACTORY_PARAMETER(
            inner_solver);

        /**
         * Already-generated inner solver.  If provided, `inner_solver` is
         * ignored.  The generated solver should already have the correct
         * precision (typically `InnerValueType`) and the correct executor.
         */
        std::shared_ptr<const LinOp> GKO_FACTORY_PARAMETER_SCALAR(
            generated_inner_solver, nullptr);

        /**
         * Optional low-precision clone of the system matrix.  If provided,
         * it will be passed as the system matrix to the inner solver
         * factory, avoiding an automatic precision conversion.  It must
         * have the same sparsity pattern (and size) as the outer matrix.
         */
        std::shared_ptr<const LinOp> GKO_FACTORY_PARAMETER_SCALAR(
            generated_inner_system_matrix, nullptr);

        /**
         * Relaxation factor for the outer Richardson update:
         *   x += relaxation_factor * correction
         * Defaults to 1.
         */
        ValueType GKO_FACTORY_PARAMETER_SCALAR(relaxation_factor,
                                               value_type{1});

        /**
         * Default initial guess mode.  The available options are listed
         * under initial_guess_mode.
         */
        initial_guess_mode GKO_FACTORY_PARAMETER_SCALAR(
            default_initial_guess, initial_guess_mode::provided);
    };

    GKO_ENABLE_LIN_OP_FACTORY(MixedRefinement, parameters, Factory);
    GKO_ENABLE_BUILD_METHOD(Factory);

    static parameters_type parse(const config::pnode& config,
                                 const config::registry& context,
                                 const config::type_descriptor& td_for_child =
                                     config::make_type_descriptor<ValueType>());

    /**
     * Run a single iteration of the mixed-precision refinement with a
     * compile-time strategy.  This helper is what lets CG, GMRES and
     * BiCGSTAB share the same refinement logic: the outer refinement
     * loop always looks the same, regardless of which inner Krylov solver
     * is plugged in.
     *
     * This is a thin convenience wrapper around `apply` that exposes the
     * strategy type explicitly, primarily intended for generic code that
     * builds solvers from a strategy type.
     *
     * @tparam Strategy  a MixedRefinementStrategy-like type whose
     *                   `outer_precision` must equal `ValueType` of this
     *                   solver.
     */
    template <typename Strategy>
    void apply_with_strategy(const LinOp* b, LinOp* x) const
    {
        static_assert(
            std::is_same<typename Strategy::outer_precision,
                         ValueType>::value,
            "Strategy::outer_precision must match MixedRefinement ValueType");
        this->apply(b, x);
    }

protected:
    void apply_impl(const LinOp* b, LinOp* x) const override;

    template <typename VectorType>
    void apply_dense_impl(const VectorType* b, VectorType* x,
                          initial_guess_mode guess) const;

    void apply_impl(const LinOp* alpha, const LinOp* b, const LinOp* beta,
                    LinOp* x) const override;

    void apply_with_initial_guess_impl(const LinOp* b, LinOp* x,
                                       initial_guess_mode guess) const override;

    void apply_with_initial_guess_impl(const LinOp* alpha, const LinOp* b,
                                       const LinOp* beta, LinOp* x,
                                       initial_guess_mode guess) const override;

    void set_relaxation_factor(
        std::shared_ptr<const matrix::Dense<ValueType>> new_factor);

    explicit MixedRefinement(std::shared_ptr<const Executor> exec)
        : EnableLinOp<MixedRefinement>(std::move(exec))
    {}

    explicit MixedRefinement(const Factory* factory,
                             std::shared_ptr<const LinOp> system_matrix)
        : EnableLinOp<MixedRefinement>(
              factory->get_executor(),
              gko::transpose(system_matrix->get_size())),
          EnableSolverBase<MixedRefinement>{std::move(system_matrix)},
          EnableIterativeBase<MixedRefinement>{
              stop::combine(factory->get_parameters().criteria)},
          parameters_{factory->get_parameters()}
    {
        auto exec = this->get_executor();
        auto outer_matrix = this->get_system_matrix();
        if (parameters_.generated_inner_solver) {
            this->set_inner_solver(parameters_.generated_inner_solver);
        } else if (parameters_.inner_solver) {
            // If the user supplied a low-precision matrix, hand it to the
            // inner factory.  Otherwise, convert the outer matrix to the
            // inner precision (the factory's own value type).
            std::shared_ptr<const LinOp> inner_matrix =
                parameters_.generated_inner_system_matrix;
            if (!inner_matrix) {
                inner_matrix = convert_or_clone_inner_matrix(
                    outer_matrix, parameters_.inner_solver);
            }
            this->set_inner_solver(
                parameters_.inner_solver->generate(inner_matrix));
        } else {
            // Fall back to the identity operator, which has no precision
            // coupling and is executor-agnostic.
            this->set_inner_solver(matrix::Identity<ValueType>::create(
                exec, this->get_size()[0]));
        }
        this->set_default_initial_guess(parameters_.default_initial_guess);
        relaxation_factor_ = gko::initialize<matrix::Dense<ValueType>>(
            {parameters_.relaxation_factor}, exec);
    }

private:
    // Best-effort conversion of the outer matrix to the inner solver's
    // precision.  We try to obtain the target precision from the factory's
    // parameters_type::value_type if available, and fall back to cloning the
    // outer matrix unchanged otherwise.
    static std::shared_ptr<const LinOp> convert_or_clone_inner_matrix(
        std::shared_ptr<const LinOp> outer_matrix,
        std::shared_ptr<const LinOpFactory> inner_factory);

    std::shared_ptr<const LinOp> inner_solver_{};
    std::shared_ptr<const matrix::Dense<ValueType>> relaxation_factor_{};
};


}  // namespace mixed


/**
 * Workspace traits for MixedRefinement<ValueType>.
 *
 * The workspace stores the outer residual, a temporary correction vector
 * (used to hold the output of the inner solver) and the one/minus_one
 * scalars for the residual update.
 */
template <typename ValueType>
struct workspace_traits<mixed::MixedRefinement<ValueType>> {
    using Solver = mixed::MixedRefinement<ValueType>;

    static int num_vectors(const Solver&);
    static int num_arrays(const Solver&);
    static std::vector<std::string> op_names(const Solver&);
    static std::vector<std::string> array_names(const Solver&);
    static std::vector<int> scalars(const Solver&);
    static std::vector<int> vectors(const Solver&);

    // residual vector (outer precision)
    constexpr static int residual = 0;
    // inner solver output / correction (outer precision)
    constexpr static int correction = 1;
    // constant 1.0 scalar
    constexpr static int one = 2;
    // constant -1.0 scalar
    constexpr static int minus_one = 3;

    // stopping status array
    constexpr static int stop = 0;
};


/**
 * Implementation of `solver::build_mixed_refinement`, declared in
 * solver_base.hpp.
 *
 * Builds a `mixed::MixedRefinement<OuterValueType>` from a Krylov solver's
 * parameters.  The inner solver is taken from
 * `params.mixed_precision.generated_inner_solver` or
 * `params.mixed_precision.inner_solver`.  The outer loop runs in
 * `OuterValueType` precision and uses the Krylov solver's `criteria`.
 */
template <typename OuterValueType, typename ParametersType>
std::unique_ptr<LinOp> build_mixed_refinement(
    const ParametersType& params,
    std::shared_ptr<const Executor> exec,
    std::shared_ptr<const LinOp> system_matrix)
{
    using MixedRefinementType = mixed::MixedRefinement<OuterValueType>;

    const auto& mp = params.mixed_precision;

    std::shared_ptr<const LinOp> inner_solver;
    if (mp.generated_inner_solver) {
        inner_solver = mp.generated_inner_solver;
    } else if (!mp.inner_solver.is_empty()) {
        auto inner_factory = mp.inner_solver.on(exec);
        std::shared_ptr<const LinOp> inner_matrix =
            mp.generated_inner_system_matrix;
        if (!inner_matrix) {
            inner_matrix =
                gko::clone(inner_factory->get_executor(), system_matrix);
        }
        inner_solver = inner_factory->generate(inner_matrix);
    } else {
        inner_solver = matrix::Identity<OuterValueType>::create(
            exec, system_matrix->get_size()[0]);
    }

    return MixedRefinementType::build()
        .with_generated_inner_solver(inner_solver)
        .with_criteria(stop::combine(params.criteria))
        .with_relaxation_factor(
            static_cast<OuterValueType>(mp.relaxation_factor))
        .with_default_initial_guess(mp.default_initial_guess)
        .on(exec)
        ->generate(system_matrix);
}


}  // namespace solver


}  // namespace gko


#endif  // GKO_PUBLIC_CORE_SOLVER_MIXED_REFINEMENT_HPP_
