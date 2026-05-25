// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_BASE_NUMERICAL_SAFETY_HPP_
#define GKO_PUBLIC_CORE_BASE_NUMERICAL_SAFETY_HPP_


#include <iostream>
#include <string>

#include <ginkgo/core/base/exception.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/log/logger.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/diagonal.hpp>
#include <ginkgo/core/matrix/identity.hpp>


namespace gko {


/**
 * Describes the numerical safety policy used by preconditioner factories when
 * the underlying factorization or preconditioner generation encounters a
 * numerical issue (zero or near-zero pivot, singular diagonal block, excess
 * system exceeding the limit, etc.).
 *
 * The policy is honored by the preconditioner / factorization factories
 * (currently Jacobi, ILU, ParILU / factorization::Ilu and ISAI) at the
 * factory-construction stage, before the generated preconditioner is handed
 * to the solver.  By default the strict policy is used, which preserves the
 * historical behavior of Ginkgo.
 *
 * - strict:            throw on any numerical failure (default).
 * - identity_fallback: when generation fails, fall back to the identity
 *                      preconditioner so the outer solver can continue.
 * - diagonal_perturbation: before running the factorization, add a small
 *                      epsilon to the diagonal of the source matrix in an
 *                      attempt to remove the singularity.  The amount of
 *                      perturbation is controlled by the
 *                      `diagonal_perturbation` parameter of each factory.
 * - diagnose:          perform the generation with the strict policy, but
 *                      emit a diagnostic message through the executor's
 *                      logger callback whenever a numerical failure is
 *                      detected, then fall back to the identity
 *                      preconditioner.
 */
enum class numerical_safety_policy {
    strict,
    identity_fallback,
    diagonal_perturbation,
    diagnose
};


/**
 * Returns a human-readable name of the numerical safety policy.
 *
 * @param policy  the policy to name
 * @return a null-terminated C string with the name of the policy
 */
inline const char* to_string(numerical_safety_policy policy) noexcept
{
    switch (policy) {
    case numerical_safety_policy::strict:
        return "strict";
    case numerical_safety_policy::identity_fallback:
        return "identity_fallback";
    case numerical_safety_policy::diagonal_perturbation:
        return "diagonal_perturbation";
    case numerical_safety_policy::diagnose:
        return "diagnose";
    }
    return "unknown";
}


/**
 * Returns an identity preconditioner (identity LinOp of the correct size) that
 * can be returned as a fallback.
 *
 * @tparam ValueType  value type used for the identity
 * @param exec  executor on which the identity will be created
 * @param size  number of rows / columns of the source matrix
 *
 * @return a shared pointer to an Identity LinOp
 */
template <typename ValueType = default_precision>
std::shared_ptr<const LinOp> make_identity_fallback(
    std::shared_ptr<const Executor> exec, size_type size)
{
    return share(matrix::Identity<ValueType>::create(exec, size));
}


/**
 * Emits a diagnostic message about a numerical failure.  The message is
 * written to `std::cerr` and also forwarded to any logger registered on the
 * executor via the `operation_launched` event, so that user-defined loggers
 * can capture the diagnostic.
 *
 * @param exec  the executor associated with the failing operation
 * @param component  a string identifying the preconditioner / factorization
 *                   that triggered the failure (e.g. "preconditioner::Jacobi")
 * @param policy  the numerical safety policy that was in effect
 * @param what  a free-form description of the failure
 */
inline void emit_numerical_safety_diagnostic(
    std::shared_ptr<const Executor> exec, const std::string& component,
    numerical_safety_policy policy, const std::string& what)
{
    const std::string message = "[ginkgo " + component + " policy=" +
                                to_string(policy) + "] " + what;
    std::cerr << message << std::endl;
    // also forward through the executor logging machinery so that users who
    // attached loggers to the executor can pick up the diagnostic.
    if (exec) {
        for (const auto& logger : exec->get_loggers()) {
            logger->template on<6>(exec.get(),
                                  static_cast<const Operation*>(nullptr));
        }
    }
}


namespace detail {


/**
 * Adds a small epsilon to the diagonal entries of a CSR matrix.  Entries
 * missing on the diagonal cause the helper to throw a NotSupported error, as
 * rebuilding the sparsity pattern is out of scope for this helper.
 *
 * @tparam ValueType  value type of the matrix
 * @tparam IndexType  index type of the matrix
 * @param mtx  the CSR matrix that will be modified in place
 * @param eps  the scalar value to add to each diagonal entry
 */
template <typename ValueType, typename IndexType>
void add_diagonal_perturbation(matrix::Csr<ValueType, IndexType>* mtx,
                               ValueType eps)
{
    if (!mtx || eps == zero<ValueType>()) {
        return;
    }
    const auto size = static_cast<IndexType>(mtx->get_size()[0]);
    const auto row_ptrs = mtx->get_const_row_ptrs();
    const auto col_idxs = mtx->get_const_col_idxs();
    auto values = mtx->get_values();
    for (IndexType row = 0; row < size; ++row) {
        const auto begin = row_ptrs[row];
        const auto end = row_ptrs[row + 1];
        bool found = false;
        for (auto nz = begin; nz < end; ++nz) {
            if (col_idxs[nz] == row) {
                values[nz] += eps;
                found = true;
                break;
            }
        }
        if (!found) {
            GKO_NOT_SUPPORTED(mtx);
        }
    }
}


}  // namespace detail

/**
 * Status code returned by factorization and preconditioner generation
 * kernels to indicate whether numerical issues were encountered during the
 * computation.  Factory layers can inspect this status and apply the
 * configured numerical_safety_policy (strict, identity_fallback,
 * diagonal_perturbation or diagnose).
 */
enum class factorization_status {
    success,
    zero_pivot,
    near_zero_pivot,
    singular_block,
    overflow,
    unknown_failure
};

/**
 * Returns a human-readable name of the factorization status.
 *
 * @param status  the status to name
 * @return a null-terminated C string with the name of the status
 */
inline const char* to_string(factorization_status status) noexcept
{
    switch (status) {
    case factorization_status::success:
        return "success";
    case factorization_status::zero_pivot:
        return "zero_pivot";
    case factorization_status::near_zero_pivot:
        return "near_zero_pivot";
    case factorization_status::singular_block:
        return "singular_block";
    case factorization_status::overflow:
        return "overflow";
    case factorization_status::unknown_failure:
        return "unknown_failure";
    }
    return "unknown";
}

/**
 * Returns true if the factorization_status indicates a failure that should
 * trigger the numerical safety policy.
 */
inline bool is_failure(factorization_status status) noexcept
{
    return status != factorization_status::success;
}


namespace detail {

/**
 * Detects zero or near-zero diagonal entries in a CSR matrix.  This is the
 * common kernel-layer check used by ILU / ISAI preconditioners to detect
 * potential numerical issues before or after the factorization.
 *
 * @tparam ValueType  value type of the matrix
 * @tparam IndexType  index type of the matrix
 * @param mtx  the CSR matrix to inspect
 * @param eps  threshold below which a diagonal entry is considered "near zero"
 * @return factorization_status::success, zero_pivot or near_zero_pivot
 */
template <typename ValueType, typename IndexType>
factorization_status detect_diagonal_issues(
    const matrix::Csr<ValueType, IndexType>* mtx,
    remove_complex<ValueType> eps)
{
    if (!mtx) {
        return factorization_status::unknown_failure;
    }
    using real_type = remove_complex<ValueType>;
    const auto size = static_cast<IndexType>(mtx->get_size()[0]);
    const auto row_ptrs = mtx->get_const_row_ptrs();
    const auto col_idxs = mtx->get_const_col_idxs();
    const auto values = mtx->get_const_values();
    auto status = factorization_status::success;
    for (IndexType row = 0; row < size; ++row) {
        const auto begin = row_ptrs[row];
        const auto end = row_ptrs[row + 1];
        for (auto nz = begin; nz < end; ++nz) {
            if (col_idxs[nz] == row) {
                const real_type abs_diag =
                    gko::abs(real(values[nz]));
                if (abs_diag == zero<real_type>()) {
                    return factorization_status::zero_pivot;
                }
                if (abs_diag < eps) {
                    status = factorization_status::near_zero_pivot;
                }
                break;
            }
        }
    }
    return status;
}

/**
 * Detects zero or near-zero diagonal entries in a dense array (used by
 * Jacobi's scalar-diagonal path and by the ISAI triangular inverse).
 *
 * @tparam ValueType  value type of the array
 * @param n  number of entries
 * @param diag  pointer to the diagonal values
 * @param eps  threshold for "near zero"
 * @return factorization_status
 */
template <typename ValueType>
factorization_status detect_dense_diagonal_issues(
    size_type n, const ValueType* diag,
    remove_complex<ValueType> eps)
{
    using real_type = remove_complex<ValueType>;
    auto status = factorization_status::success;
    for (size_type i = 0; i < n; ++i) {
        const real_type abs_val = gko::abs(real(diag[i]));
        if (abs_val == zero<real_type>()) {
            return factorization_status::zero_pivot;
        }
        if (abs_val < eps) {
            status = factorization_status::near_zero_pivot;
        }
    }
    return status;
}

}  // namespace detail


}  // namespace gko


#endif  // GKO_PUBLIC_CORE_BASE_NUMERICAL_SAFETY_HPP_
