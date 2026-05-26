// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/solver/bicgstab.hpp"

#include <string>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/precision_dispatch.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/solver/solver_base.hpp>

#include "core/config/config_helper.hpp"
#include "core/config/solver_config.hpp"
#include "core/distributed/helpers.hpp"
#include "core/solver/bicgstab_kernels.hpp"
#include "core/solver/krylov_workspace.hpp"
#include "core/solver/solver_boilerplate.hpp"
#include "core/base/kernel_declaration.hpp"

namespace gko {
namespace solver {
namespace bicgstab {
namespace {


GKO_REGISTER_OP(bicgstab, initialize);
GKO_REGISTER_OP(bicgstab, step_1);
GKO_REGISTER_OP(bicgstab, step_2);
GKO_REGISTER_OP(bicgstab, step_3);
GKO_REGISTER_OP(bicgstab, finalize);


}  // anonymous namespace
}  // namespace bicgstab


template <typename ValueType>
typename Bicgstab<ValueType>::parameters_type Bicgstab<ValueType>::parse(
    const config::pnode& config, const config::registry& context,
    const config::type_descriptor& td_for_child)
{
    auto params = solver::Bicgstab<ValueType>::build();
    config::config_check_decorator config_check(config);
    config::common_solver_parse(params, config_check, context, td_for_child);

    return params;
}


template <typename ValueType>
std::unique_ptr<LinOp> Bicgstab<ValueType>::transpose() const
{
    return build()
        .with_generated_preconditioner(
            share(as<Transposable>(this->get_preconditioner())->transpose()))
        .with_criteria(this->get_stop_criterion_factory())
        .on(this->get_executor())
        ->generate(
            share(as<Transposable>(this->get_system_matrix())->transpose()));
}


template <typename ValueType>
std::unique_ptr<LinOp> Bicgstab<ValueType>::conj_transpose() const
{
    return build()
        .with_generated_preconditioner(share(
            as<Transposable>(this->get_preconditioner())->conj_transpose()))
        .with_criteria(this->get_stop_criterion_factory())
        .on(this->get_executor())
        ->generate(share(
            as<Transposable>(this->get_system_matrix())->conj_transpose()));
}


template <typename ValueType>
void Bicgstab<ValueType>::apply_impl(const LinOp* b, LinOp* x) const
{
    if (!this->get_system_matrix()) {
        return;
    }
    experimental::precision_dispatch_real_complex_distributed<ValueType>(
        [this](auto dense_b, auto dense_x) {
            this->apply_dense_impl(dense_b, dense_x);
        },
        b, x);
}


template <typename ValueType>
template <typename VectorType>
void Bicgstab<ValueType>::apply_dense_impl(const VectorType* dense_b,
                                           VectorType* dense_x) const
{
    using std::swap;
    using Traits = workspace_traits<Bicgstab>;
    using SolverBase = EnablePreconditionedIterativeSolver<ValueType, Bicgstab<ValueType>>;
    using Context = detail::KrylovSolverContext<SolverBase, ValueType, VectorType>;

    constexpr uint8 RelativeStoppingId{1};

    Context ctx{const_cast<SolverBase*>(static_cast<const SolverBase*>(this)),
                this->get_executor(),
                dense_b, dense_x,
                detail::CommonWorkspaceIds{Traits::one, Traits::minus_one,
                                           Traits::stop, Traits::tmp},
                [this, dense_b, dense_x](
                    int iter, const LinOp* r, const LinOp* residual_norm,
                    const LinOp* implicit_sq,
                    const array<stopping_status>* status, bool stopped) {
                    this->template log<log::Logger::iteration_complete>(
                        this, dense_b, dense_x, iter, r, residual_norm,
                        implicit_sq, status, stopped);
                }};

    auto r = ctx.make_vector(Traits::r, dense_b);
    auto z = ctx.make_vector(Traits::z, dense_b);
    auto y = ctx.make_vector(Traits::y, dense_b);
    auto v = ctx.make_vector(Traits::v, dense_b);
    auto s = ctx.make_vector(Traits::s, dense_b);
    auto t = ctx.make_vector(Traits::t, dense_b);
    auto p = ctx.make_vector(Traits::p, dense_b);
    auto rr = ctx.make_vector(Traits::rr, dense_b);

    auto alpha = ctx.make_scalar(Traits::alpha);
    auto beta = ctx.make_scalar(Traits::beta);
    auto gamma = ctx.make_scalar(Traits::gamma);
    auto prev_rho = ctx.make_scalar(Traits::prev_rho);
    auto rho = ctx.make_scalar(Traits::rho);
    auto omega = ctx.make_scalar(Traits::omega);

    // r = dense_b
    // prev_rho = rho = omega = alpha = beta = gamma = 1.0
    // rr = v = s = t = z = y = p = 0
    // stop_status = 0x00
    ctx.exec()->run(bicgstab::make_initialize(
        gko::detail::get_local(dense_b)->get_const_device_view(),
        gko::detail::get_local(r)->get_device_view(),
        gko::detail::get_local(rr)->get_device_view(),
        gko::detail::get_local(y)->get_device_view(),
        gko::detail::get_local(s)->get_device_view(),
        gko::detail::get_local(t)->get_device_view(),
        gko::detail::get_local(z)->get_device_view(),
        gko::detail::get_local(v)->get_device_view(),
        gko::detail::get_local(p)->get_device_view(),
        prev_rho->get_device_view(), rho->get_device_view(),
        alpha->get_device_view(), beta->get_device_view(),
        gamma->get_device_view(), omega->get_device_view(),
        ctx.stop_status()));

    ctx.compute_initial_residual(r);
    ctx.set_stop_criterion(ctx.generate_stop_criterion(r));
    rr->copy_from(r);

    /* Memory movement summary:
     * 31n * values + 2 * matrix/preconditioner storage
     * 2x SpMV:                4n * values + 2 * storage
     * 2x Preconditioner:      4n * values + 2 * storage
     * 3x dot                  6n
     * 1x norm2                 n
     * 1x step 1 (fused axpys) 4n
     * 1x step 2 (axpy)        3n
     * 1x step 3 (fused axpys) 7n
     * 2x norm2 residual       2n
     */
    int iter = -1;
    while (true) {
        ++iter;
        // compute_metrics: rho = dot(rr, r)
        rr->compute_conj_dot(r, rho, ctx.reduction_tmp());

        const bool all_stopped = ctx.check_and_log(RelativeStoppingId, iter, r, rho, nullptr, true);
        if (all_stopped) break;

        // tmp = rho / prev_rho * alpha / omega
        // p = r + tmp * (p - omega * v)
        ctx.exec()->run(bicgstab::make_step_1(
            gko::detail::get_local(r)->get_const_device_view(),
            gko::detail::get_local(p)->get_device_view(),
            gko::detail::get_local(v)->get_const_device_view(),
            rho->get_const_device_view(), prev_rho->get_const_device_view(),
            alpha->get_const_device_view(), omega->get_const_device_view(),
            ctx.stop_status()));

        // y = preconditioner * p
        this->get_preconditioner()->apply(p, y);
        // v = A * y
        this->get_system_matrix()->apply(y, v);
        // beta = dot(rr, v)
        rr->compute_conj_dot(v, beta, ctx.reduction_tmp());
        // alpha = rho / beta
        // s = r - alpha * v
        ctx.exec()->run(bicgstab::make_step_2(
            gko::detail::get_local(r)->get_const_device_view(),
            gko::detail::get_local(s)->get_device_view(),
            gko::detail::get_local(v)->get_const_device_view(),
            rho->get_const_device_view(), alpha->get_device_view(),
            beta->get_const_device_view(), ctx.stop_status()));

        // intermediate stop check: use s for criterion but r for logging
        bool one_changed{};
        const bool inner_stopped =
            ctx.stop_updater().update()
                .num_iterations(iter)
                .residual(s)
                .implicit_sq_residual_norm(rho)
                .check(RelativeStoppingId, false, &ctx.stop_status(),
                       &one_changed);
        if (one_changed) {
            ctx.exec()->run(bicgstab::make_finalize(
                gko::detail::get_local(ctx.dense_x())->get_device_view(),
                gko::detail::get_local(y)->get_const_device_view(),
                alpha->get_const_device_view(), ctx.stop_status()));
        }
        this->template log<log::Logger::iteration_complete>(
            this, ctx.dense_b(), ctx.dense_x(), iter, r, nullptr, rho,
            &ctx.stop_status(), inner_stopped);
        if (inner_stopped) break;

        // z = preconditioner * s
        this->get_preconditioner()->apply(s, z);
        // t = A * z
        this->get_system_matrix()->apply(z, t);
        // gamma = dot(s, t)
        s->compute_conj_dot(t, gamma, ctx.reduction_tmp());
        // beta = dot(t, t)
        t->compute_conj_dot(t, beta, ctx.reduction_tmp());
        // omega = gamma / beta
        // x = x + alpha * y + omega * z
        // r = s - omega * t
        ctx.exec()->run(bicgstab::make_step_3(
            gko::detail::get_local(ctx.dense_x())->get_device_view(),
            gko::detail::get_local(r)->get_device_view(),
            gko::detail::get_local(s)->get_const_device_view(),
            gko::detail::get_local(t)->get_const_device_view(),
            gko::detail::get_local(y)->get_const_device_view(),
            gko::detail::get_local(z)->get_const_device_view(),
            alpha->get_const_device_view(), beta->get_const_device_view(),
            gamma->get_const_device_view(), omega->get_device_view(),
            ctx.stop_status()));
        swap(prev_rho, rho);
    }
}


template <typename ValueType>
void Bicgstab<ValueType>::apply_impl(const LinOp* alpha, const LinOp* b,
                                     const LinOp* beta, LinOp* x) const
{
    if (!this->get_system_matrix()) {
        return;
    }
    experimental::precision_dispatch_real_complex_distributed<ValueType>(
        [this](auto dense_alpha, auto dense_b, auto dense_beta, auto dense_x) {
            auto x_clone = dense_x->clone();
            this->apply_dense_impl(dense_b, x_clone.get());
            dense_x->scale(dense_beta);
            dense_x->add_scaled(dense_alpha, x_clone);
        },
        alpha, b, beta, x);
}


template <typename ValueType>
int workspace_traits<Bicgstab<ValueType>>::num_arrays(const Solver&)
{
    return 2;
}


template <typename ValueType>
int workspace_traits<Bicgstab<ValueType>>::num_vectors(const Solver&)
{
    return 16;
}


template <typename ValueType>
std::vector<std::string> workspace_traits<Bicgstab<ValueType>>::op_names(
    const Solver&)
{
    return {
        "r",   "z",     "y",     "v",         "s",     "t",
        "p",   "rr",    "alpha", "beta",      "gamma", "prev_rho",
        "rho", "omega", "one",   "minus_one",
    };
}


template <typename ValueType>
std::vector<std::string> workspace_traits<Bicgstab<ValueType>>::array_names(
    const Solver&)
{
    return {"stop", "tmp"};
}


template <typename ValueType>
std::vector<int> workspace_traits<Bicgstab<ValueType>>::scalars(const Solver&)
{
    return {alpha, beta, gamma, prev_rho, rho, omega};
}


template <typename ValueType>
std::vector<int> workspace_traits<Bicgstab<ValueType>>::vectors(const Solver&)
{
    return {r, z, y, v, s, t, p, rr};
}


#define GKO_DECLARE_BICGSTAB(ValueType) class Bicgstab<ValueType>
#define GKO_DECLARE_BICGSTAB_TRAITS(ValueType) \
    struct workspace_traits<Bicgstab<ValueType>>
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_BICGSTAB);
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_BICGSTAB_TRAITS);


}  // namespace solver
}  // namespace gko
