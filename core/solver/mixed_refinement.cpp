// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/solver/mixed_refinement.hpp"

#include <memory>
#include <string>
#include <utility>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/name_demangling.hpp>
#include <ginkgo/core/base/precision_dispatch.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/matrix/dense.hpp>

#include "core/config/config_helper.hpp"
#include "core/distributed/helpers.hpp"
#include "core/solver/ir_kernels.hpp"
#include "core/solver/solver_base.hpp"
#include "core/solver/solver_boilerplate.hpp"
#include "core/solver/update_residual.hpp"


namespace gko {
namespace solver {
namespace mixed {

namespace ir {
namespace {


GKO_REGISTER_OPERATION(initialize, ir::initialize);


}  // anonymous namespace
}  // namespace ir


template <typename ValueType>
typename MixedRefinement<ValueType>::parameters_type
MixedRefinement<ValueType>::parse(const config::pnode& config,
                                  const config::registry& context,
                                  const config::type_descriptor& td_for_child)
{
    auto params = MixedRefinement<ValueType>::build();
    config::config_check_decorator config_check(config);
    if (auto& obj = config_check.get("criteria")) {
        params.with_criteria(
            config::parse_or_get_factory_vector<const stop::CriterionFactory>(
                obj, context, td_for_child));
    }
    if (auto& obj = config_check.get("inner_solver")) {
        params.with_inner_solver(
            config::parse_or_get_factory<const LinOpFactory>(obj, context,
                                                             td_for_child));
    }
    if (auto& obj = config_check.get("generated_inner_solver")) {
        params.with_generated_inner_solver(
            config::get_stored_obj<const LinOp>(obj, context));
    }
    if (auto& obj = config_check.get("generated_inner_system_matrix")) {
        params.with_generated_inner_system_matrix(
            config::get_stored_obj<const LinOp>(obj, context));
    }
    if (auto& obj = config_check.get("relaxation_factor")) {
        params.with_relaxation_factor(config::get_value<ValueType>(obj));
    }
    if (auto& obj = config_check.get("default_initial_guess")) {
        params.with_default_initial_guess(
            config::get_value<solver::initial_guess_mode>(obj));
    }
    return params;
}


template <typename ValueType>
void MixedRefinement<ValueType>::set_inner_solver(
    std::shared_ptr<const LinOp> new_inner_solver)
{
    auto exec = this->get_executor();
    if (new_inner_solver) {
        GKO_ASSERT_EQUAL_DIMENSIONS(new_inner_solver, this);
        GKO_ASSERT_IS_SQUARE_MATRIX(new_inner_solver);
        if (new_inner_solver->get_executor() != exec) {
            new_inner_solver = gko::clone(exec, new_inner_solver);
        }
    }
    inner_solver_ = std::move(new_inner_solver);
}


template <typename ValueType>
void MixedRefinement<ValueType>::set_relaxation_factor(
    std::shared_ptr<const matrix::Dense<ValueType>> new_factor)
{
    auto exec = this->get_executor();
    if (new_factor && new_factor->get_executor() != exec) {
        new_factor = gko::clone(exec, new_factor);
    }
    relaxation_factor_ = std::move(new_factor);
}


template <typename ValueType>
std::shared_ptr<const LinOp>
MixedRefinement<ValueType>::convert_or_clone_inner_matrix(
    std::shared_ptr<const LinOp> outer_matrix,
    std::shared_ptr<const LinOpFactory> inner_factory)
{
    // If the outer matrix is already on the correct executor, hand it to
    // the inner factory directly; the factory will validate compatibility.
    // Otherwise, move it onto the inner factory's executor first.
    if (!outer_matrix) {
        return outer_matrix;
    }
    if (outer_matrix->get_executor() != inner_factory->get_executor()) {
        return gko::clone(inner_factory->get_executor(), outer_matrix);
    }
    return outer_matrix;
}


template <typename ValueType>
MixedRefinement<ValueType>& MixedRefinement<ValueType>::operator=(
    const MixedRefinement& other)
{
    if (&other != this) {
        EnableLinOp<MixedRefinement>::operator=(other);
        EnableSolverBase<MixedRefinement>::operator=(other);
        EnableIterativeBase<MixedRefinement>::operator=(other);
        this->parameters_ = other.parameters_;
        this->set_inner_solver(other.get_inner_solver());
        this->set_relaxation_factor(other.relaxation_factor_);
    }
    return *this;
}


template <typename ValueType>
MixedRefinement<ValueType>& MixedRefinement<ValueType>::operator=(
    MixedRefinement&& other)
{
    if (&other != this) {
        EnableLinOp<MixedRefinement>::operator=(std::move(other));
        EnableSolverBase<MixedRefinement>::operator=(std::move(other));
        EnableIterativeBase<MixedRefinement>::operator=(std::move(other));
        this->parameters_ =
            std::exchange(other.parameters_, parameters_type{});
        this->set_inner_solver(other.get_inner_solver());
        this->set_relaxation_factor(other.relaxation_factor_);
        other.set_inner_solver(nullptr);
        other.set_relaxation_factor(nullptr);
    }
    return *this;
}


template <typename ValueType>
MixedRefinement<ValueType>::MixedRefinement(const MixedRefinement& other)
    : MixedRefinement(other.get_executor())
{
    *this = other;
}


template <typename ValueType>
MixedRefinement<ValueType>::MixedRefinement(MixedRefinement&& other)
    : MixedRefinement(other.get_executor())
{
    *this = std::move(other);
}


template <typename ValueType>
std::unique_ptr<LinOp> MixedRefinement<ValueType>::transpose() const
{
    auto transposed_solver =
        share(as<Transposable>(this->get_inner_solver())->transpose());
    auto transposed_matrix =
        share(as<Transposable>(this->get_system_matrix())->transpose());
    return build()
        .with_generated_inner_solver(transposed_solver)
        .with_criteria(this->get_stop_criterion_factory())
        .with_relaxation_factor(parameters_.relaxation_factor)
        .on(this->get_executor())
        ->generate(transposed_matrix);
}


template <typename ValueType>
std::unique_ptr<LinOp> MixedRefinement<ValueType>::conj_transpose() const
{
    auto transposed_solver =
        share(as<Transposable>(this->get_inner_solver())->conj_transpose());
    auto transposed_matrix =
        share(as<Transposable>(this->get_system_matrix())->conj_transpose());
    return build()
        .with_generated_inner_solver(transposed_solver)
        .with_criteria(this->get_stop_criterion_factory())
        .with_relaxation_factor(conj(parameters_.relaxation_factor))
        .on(this->get_executor())
        ->generate(transposed_matrix);
}


template <typename ValueType>
void MixedRefinement<ValueType>::apply_impl(const LinOp* b, LinOp* x) const
{
    this->apply_with_initial_guess_impl(b, x,
                                        this->get_default_initial_guess());
}


template <typename ValueType>
void MixedRefinement<ValueType>::apply_with_initial_guess_impl(
    const LinOp* b, LinOp* x, initial_guess_mode guess) const
{
    if (!this->get_system_matrix()) {
        return;
    }
    experimental::precision_dispatch_real_complex_distributed<ValueType>(
        [this, guess](auto dense_b, auto dense_x) {
            prepare_initial_guess(dense_b, dense_x, guess);
            this->apply_dense_impl(dense_b, dense_x, guess);
        },
        b, x);
}


template <typename ValueType>
template <typename VectorType>
void MixedRefinement<ValueType>::apply_dense_impl(const VectorType* dense_b,
                                                  VectorType* dense_x,
                                                  initial_guess_mode guess) const
{
    using OuterVector = matrix::Dense<ValueType>;
    using ws = workspace_traits<MixedRefinement>;

    auto exec = this->get_executor();
    this->setup_workspace();

    // Outer-precision workspace vectors.
    GKO_SOLVER_VECTOR(residual, dense_b);
    GKO_SOLVER_VECTOR(correction, dense_b);
    GKO_SOLVER_ONE_MINUS_ONE();

    auto& stop_status = this->template create_workspace_array<stopping_status>(
        ws::stop, dense_b->get_size()[1]);
    exec->run(ir::make_initialize(stop_status));

    if (guess != initial_guess_mode::zero) {
        residual->copy_from(dense_b);
        this->get_system_matrix()->apply(neg_one_op, dense_x, one_op, residual);
    }
    const VectorType* residual_ptr =
        guess == initial_guess_mode::zero ? dense_b : residual;

    auto stop_criterion = this->get_stop_criterion_factory()->generate(
        this->get_system_matrix(),
        std::shared_ptr<const LinOp>(dense_b, [](const LinOp*) {}), dense_x,
        residual_ptr);

    int iter = -1;
    while (true) {
        ++iter;

        auto log_func = [this](auto solver, auto dense_b, auto dense_x,
                               auto iter, auto residual_ptr,
                               array<stopping_status>& stop_status,
                               bool all_stopped) {
            this->template log<log::Logger::iteration_complete>(
                solver, dense_b, dense_x, iter, residual_ptr, nullptr, nullptr,
                &stop_status, all_stopped);
        };
        bool all_stopped = update_residual(
            this, iter, dense_b, dense_x, residual, residual_ptr,
            stop_criterion, stop_status, log_func);
        if (all_stopped) {
            break;
        }

        // Inner solve: A_inner * correction ≈ residual.
        // - Convert the outer-precision residual to the inner solver's
        //   input via the existing mixed-precision dispatch machinery of the
        //   inner LinOp (Ginkgo LinOps already accept any input precision
        //   and convert internally if needed).
        // - The correction is stored in outer precision, so we first solve
        //   into an outer-precision vector.
        correction->copy_from(residual_ptr);
        if (inner_solver_->apply_uses_initial_guess()) {
            // Let the inner solver use the residual as an initial guess.
            inner_solver_->apply(residual_ptr, correction);
            dense_x->add_scaled(relaxation_factor_, correction);
        } else {
            // correction = A_inner^{-1} residual; x += relaxation * correction
            inner_solver_->apply(relaxation_factor_.get(), residual_ptr,
                                 one_op, dense_x);
        }
    }
}


template <typename ValueType>
void MixedRefinement<ValueType>::apply_impl(const LinOp* alpha, const LinOp* b,
                                            const LinOp* beta, LinOp* x) const
{
    this->apply_with_initial_guess_impl(alpha, b, beta, x,
                                        this->get_default_initial_guess());
}


template <typename ValueType>
void MixedRefinement<ValueType>::apply_with_initial_guess_impl(
    const LinOp* alpha, const LinOp* b, const LinOp* beta, LinOp* x,
    initial_guess_mode guess) const
{
    if (!this->get_system_matrix()) {
        return;
    }
    experimental::precision_dispatch_real_complex_distributed<ValueType>(
        [this, guess](auto dense_alpha, auto dense_b, auto dense_beta,
                      auto dense_x) {
            prepare_initial_guess(dense_b, dense_x, guess);
            auto x_clone = dense_x->clone();
            this->apply_dense_impl(dense_b, x_clone.get(), guess);
            dense_x->scale(dense_beta);
            dense_x->add_scaled(dense_alpha, x_clone);
        },
        alpha, b, beta, x);
}


}  // namespace mixed


template <typename ValueType>
int workspace_traits<mixed::MixedRefinement<ValueType>>::num_arrays(
    const Solver&)
{
    return 1;
}


template <typename ValueType>
int workspace_traits<mixed::MixedRefinement<ValueType>>::num_vectors(
    const Solver&)
{
    return 4;
}


template <typename ValueType>
std::vector<std::string>
workspace_traits<mixed::MixedRefinement<ValueType>>::op_names(
    const Solver&)
{
    return {"residual", "correction", "one", "minus_one"};
}


template <typename ValueType>
std::vector<std::string>
workspace_traits<mixed::MixedRefinement<ValueType>>::array_names(
    const Solver&)
{
    return {"stop"};
}


template <typename ValueType>
std::vector<int>
workspace_traits<mixed::MixedRefinement<ValueType>>::scalars(
    const Solver&)
{
    return {};
}


template <typename ValueType>
std::vector<int>
workspace_traits<mixed::MixedRefinement<ValueType>>::vectors(
    const Solver&)
{
    return {residual, correction};
}


#define GKO_DECLARE_MIXED_REFINEMENT(ValueType) \
    class mixed::MixedRefinement<ValueType>
#define GKO_DECLARE_MIXED_REFINEMENT_TRAITS(ValueType) \
    struct workspace_traits<mixed::MixedRefinement<ValueType>>
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_MIXED_REFINEMENT);
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_MIXED_REFINEMENT_TRAITS);


}  // namespace solver


}  // namespace gko
