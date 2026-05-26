// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/solver/cg.hpp"

#include <string>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/name_demangling.hpp>
#include <ginkgo/core/base/precision_dispatch.hpp>
#include <ginkgo/core/base/utils.hpp>

#include "core/config/config_helper.hpp"
#include "core/config/solver_config.hpp"
#include "core/distributed/helpers.hpp"
#include "core/solver/cg_kernels.hpp"
#include "core/solver/krylov_workspace.hpp"
#include "core/solver/solver_boilerplate.hpp"
#include "core/base/kernel_declaration.hpp"

namespace gko {
namespace solver {
namespace cg {
namespace {


GKO_REGISTER_OP(cg, initialize);
GKO_REGISTER_OP(cg, step_1);
GKO_REGISTER_OP(cg, step_2);


}  // anonymous namespace
}  // namespace cg


template <typename ValueType>
typename Cg<ValueType>::parameters_type Cg<ValueType>::parse(
    const config::pnode& config, const config::registry& context,
    const config::type_descriptor& td_for_child)
{
    auto params = solver::Cg<ValueType>::build();
    config::config_check_decorator config_check(config);
    config::common_solver_parse(params, config_check, context, td_for_child);

    return params;
}


template <typename ValueType>
std::unique_ptr<LinOp> Cg<ValueType>::transpose() const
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
std::unique_ptr<LinOp> Cg<ValueType>::conj_transpose() const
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
void Cg<ValueType>::apply_impl(const LinOp* b, LinOp* x) const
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
void Cg<ValueType>::apply_dense_impl(const VectorType* dense_b,
                                     VectorType* dense_x) const
{
    using std::swap;
    using Traits = workspace_traits<Cg>;
    using SolverBase = EnablePreconditionedIterativeSolver<ValueType, Cg<ValueType>>;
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
    auto p = ctx.make_vector(Traits::p, dense_b);
    auto q = ctx.make_vector(Traits::q, dense_b);

    auto beta = ctx.make_scalar(Traits::beta);
    auto prev_rho = ctx.make_scalar(Traits::prev_rho);
    auto rho = ctx.make_scalar(Traits::rho);

    // r = dense_b
    // rho = 0.0
    // prev_rho = 1.0
    // z = p = q = 0
    ctx.exec()->run(cg::make_initialize(
        gko::detail::get_local(dense_b)->get_const_device_view(),
        gko::detail::get_local(r)->get_device_view(),
        gko::detail::get_local(z)->get_device_view(),
        gko::detail::get_local(p)->get_device_view(),
        gko::detail::get_local(q)->get_device_view(),
        prev_rho->get_device_view(), rho->get_device_view(),
        ctx.stop_status()));

    ctx.compute_initial_residual(r);
    ctx.set_stop_criterion(ctx.generate_stop_criterion(r));

    /* Memory movement summary:
     * 18n * values + matrix/preconditioner storage
     * 1x SpMV:           2n * values + storage
     * 1x Preconditioner: 2n * values + storage
     * 2x dot             4n
     * 1x step 1 (axpy)   3n
     * 1x step 2 (axpys)  6n
     * 1x norm2 residual   n
     */
    ctx.run_implicit_sq_norm_loop(
        RelativeStoppingId, r, rho,
        [&](int /*iter*/) {  // compute_metrics: z = M*r, rho = dot(r,z)
            this->get_preconditioner()->apply(r, z);
            r->compute_conj_dot(z, rho, ctx.reduction_tmp());
        },
        [&](int /*iter*/) {  // update: step_1, SpMV, step_2
            // tmp = rho / prev_rho
            // p = z + tmp * p
            ctx.exec()->run(cg::make_step_1(
                gko::detail::get_local(p)->get_device_view(),
                gko::detail::get_local(z)->get_const_device_view(),
                rho->get_const_device_view(),
                prev_rho->get_const_device_view(), ctx.stop_status()));
            // q = A * p
            this->get_system_matrix()->apply(p, q);
            // beta = dot(p, q)
            p->compute_conj_dot(q, beta, ctx.reduction_tmp());
            // tmp = rho / beta
            // x = x + tmp * p
            // r = r - tmp * q
            ctx.exec()->run(cg::make_step_2(
                gko::detail::get_local(ctx.dense_x())->get_device_view(),
                gko::detail::get_local(r)->get_device_view(),
                gko::detail::get_local(p)->get_const_device_view(),
                gko::detail::get_local(q)->get_const_device_view(),
                beta->get_const_device_view(), rho->get_const_device_view(),
                ctx.stop_status()));
            swap(prev_rho, rho);
            return false;
        });
}


template <typename ValueType>
void Cg<ValueType>::apply_impl(const LinOp* alpha, const LinOp* b,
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
int workspace_traits<Cg<ValueType>>::num_arrays(const Solver&)
{
    return 2;
}


template <typename ValueType>
int workspace_traits<Cg<ValueType>>::num_vectors(const Solver&)
{
    return 9;
}


template <typename ValueType>
std::vector<std::string> workspace_traits<Cg<ValueType>>::op_names(
    const Solver&)
{
    return {
        "r", "z", "p", "q", "beta", "prev_rho", "rho", "one", "minus_one",
    };
}


template <typename ValueType>
std::vector<std::string> workspace_traits<Cg<ValueType>>::array_names(
    const Solver&)
{
    return {"stop", "tmp"};
}


template <typename ValueType>
std::vector<int> workspace_traits<Cg<ValueType>>::scalars(const Solver&)
{
    return {beta, prev_rho, rho};
}


template <typename ValueType>
std::vector<int> workspace_traits<Cg<ValueType>>::vectors(const Solver&)
{
    return {r, z, p, q};
}


#define GKO_DECLARE_CG(ValueType) class Cg<ValueType>
#define GKO_DECLARE_CG_TRAITS(ValueType) struct workspace_traits<Cg<ValueType>>
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_CG);
GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_CG_TRAITS);


}  // namespace solver
}  // namespace gko
