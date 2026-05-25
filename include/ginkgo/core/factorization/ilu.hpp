// SPDX-FileCopyrightText: 2017 - 2025 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_FACTORIZATION_ILU_HPP_
#define GKO_PUBLIC_CORE_FACTORIZATION_ILU_HPP_


#include <memory>

#include <ginkgo/core/base/composition.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/numerical_safety.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/config/config.hpp>
#include <ginkgo/core/config/registry.hpp>
#include <ginkgo/core/factorization/incomplete_factorization.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/identity.hpp>

#include <limits>


namespace gko {
/**
 * @brief The Factorization namespace.
 *
 * @ingroup factor
 */
namespace factorization {


/**
 * Represents an incomplete LU factorization -- ILU(0) -- of a sparse matrix.
 *
 * More specifically, it consists of a lower unitriangular factor $L$ and
 * an upper triangular factor $U$ with sparsity pattern
 * $\mathcal S(L + U)$ = $\mathcal S(A)$
 * fulfilling $LU = A$ at every non-zero location of $A$.
 *
 * @tparam ValueType  Type of the values of all matrices used in this class
 * @tparam IndexType  Type of the indices of all matrices used in this class
 *
 * @ingroup factor
 * @ingroup LinOp
 */
template <typename ValueType = gko::default_precision,
          typename IndexType = gko::int32>
class Ilu : public Composition<ValueType> {
    GKO_ASSERT_SUPPORTED_VALUE_AND_INDEX_TYPE;

public:
    using value_type = ValueType;
    using index_type = IndexType;
    using matrix_type = matrix::Csr<ValueType, IndexType>;

    std::shared_ptr<const matrix_type> get_l_factor() const
    {
        // Can be `static_cast` since the type is guaranteed in this class
        return std::static_pointer_cast<const matrix_type>(
            this->get_operators()[0]);
    }

    std::shared_ptr<const matrix_type> get_u_factor() const
    {
        // Can be `static_cast` since the type is guaranteed in this class
        return std::static_pointer_cast<const matrix_type>(
            this->get_operators()[1]);
    }

    // Remove the possibility of calling `create`, which was enabled by
    // `Composition`
    template <typename... Args>
    static std::unique_ptr<Composition<ValueType>> create(Args&&... args) =
        delete;

    GKO_CREATE_FACTORY_PARAMETERS(parameters, Factory)
    {
        /**
         * Strategy which will be used by the L matrix. The default value
         * `nullptr` will result in the strategy `classical`.
         */
        std::shared_ptr<typename matrix_type::strategy_type>
            GKO_FACTORY_PARAMETER_SCALAR(l_strategy, nullptr);

        /**
         * Strategy which will be used by the U matrix. The default value
         * `nullptr` will result in the strategy `classical`.
         */
        std::shared_ptr<typename matrix_type::strategy_type>
            GKO_FACTORY_PARAMETER_SCALAR(u_strategy, nullptr);

        /**
         * The `system_matrix`, which will be given to this factory, must be
         * sorted (first by row, then by column) in order for the algorithm
         * to work. If it is known that the matrix will be sorted, this
         * parameter can be set to `true` to skip the sorting (therefore,
         * shortening the runtime).
         * However, if it is unknown or if the matrix is known to be not sorted,
         * it must remain `false`, otherwise, this factorization might be
         * incorrect.
         */
        bool GKO_FACTORY_PARAMETER_SCALAR(skip_sorting, false);

        /**
         * Select the implementation which is supposed to be used for
         * the incomplete factorization. This only matters for the
         * CUDA/HIP/REFERENCE executor where the choice is between the Ginkgo
         * (syncfree) and the cuSPARSE/hipSPARSE/reference (sparselib)
         * implementation. Default is sparselib.
         */
        incomplete_algorithm GKO_FACTORY_PARAMETER_SCALAR(
            algorithm, incomplete_algorithm::sparselib);

        /**
         * The numerical safety policy used during the factorization.  See
         * gko::numerical_safety_policy for a description of the available
         * policies.  The default is `strict`, which preserves the historical
         * behavior of the incomplete LU factorization.
         */
        numerical_safety_policy GKO_FACTORY_PARAMETER_SCALAR(
            numerical_safety, numerical_safety_policy::strict);

        /**
         * Amount of diagonal perturbation added to the source matrix before
         * running the factorization when the `numerical_safety` policy is set
         * to `diagonal_perturbation`.  The value is added to every diagonal
         * entry of the source matrix.  The default value is machine epsilon of
         * the underlying value type.
         */
        remove_complex<value_type> GKO_FACTORY_PARAMETER_SCALAR(
            diagonal_perturbation,
            static_cast<remove_complex<value_type>>(
                std::numeric_limits<remove_complex<value_type>>::epsilon()));
    };
    GKO_ENABLE_LIN_OP_FACTORY(Ilu, parameters, Factory);
    GKO_ENABLE_BUILD_METHOD(Factory);

    /**
     * Create the parameters from the property_tree.
     * Because this is directly tied to the specific type, the value/index type
     * settings within config are ignored and type_descriptor is only used
     * for children configs.
     *
     * @param config  the property tree for setting
     * @param context  the registry
     * @param td_for_child  the type descriptor for children configs. The
     *                      default uses the value/index type of this class.
     *
     * @return parameters
     */
    static parameters_type parse(
        const config::pnode& config, const config::registry& context,
        const config::type_descriptor& td_for_child =
            config::make_type_descriptor<ValueType, IndexType>());

protected:
    Ilu(const Factory* factory, std::shared_ptr<const gko::LinOp> system_matrix)
        : Composition<ValueType>{factory->get_executor()},
          parameters_{factory->get_parameters()}
    {
        if (parameters_.l_strategy == nullptr) {
            parameters_.l_strategy =
                std::make_shared<typename matrix_type::classical>();
        }
        if (parameters_.u_strategy == nullptr) {
            parameters_.u_strategy =
                std::make_shared<typename matrix_type::classical>();
        }
        const auto policy = parameters_.numerical_safety;
        const auto eps = parameters_.diagonal_perturbation;
        auto exec = this->get_executor();
        auto check_u_diagonal = [&]() {
            auto u_csr = dynamic_cast<const matrix::Csr<ValueType, IndexType>*>(
                this->get_operators()[1].get());
            if (u_csr) {
                return detail::detect_diagonal_issues(u_csr, eps);
            }
            return factorization_status::success;
        };
        auto do_generate = [&](std::shared_ptr<const LinOp> source) {
            this->generate_l_u(source, parameters_.skip_sorting)
                ->move_to(this);
            return check_u_diagonal();
        };
        auto make_identity_fallback = [&]() {
            auto id = share(matrix::Identity<ValueType>::create(
                exec, system_matrix->get_size()[0]));
            Composition<ValueType>::create(id, id)->move_to(this);
        };
        if (policy == numerical_safety_policy::diagonal_perturbation) {
            try {
                if (const auto csr =
                        std::dynamic_pointer_cast<
                            const matrix::Csr<ValueType, IndexType>>(
                            system_matrix)) {
                    auto cloned = share(csr->clone());
                    detail::add_diagonal_perturbation(
                        cloned.get(),
                        static_cast<ValueType>(eps));
                    auto status = do_generate(cloned);
                    if (is_failure(status) &&
                        (policy == numerical_safety_policy::identity_fallback ||
                         policy == numerical_safety_policy::diagnose)) {
                        emit_numerical_safety_diagnostic(
                            exec, "factorization::Ilu", policy,
                            std::string("kernel reported ") +
                                to_string(status) +
                                " on U-factor after diagonal perturbation");
                        make_identity_fallback();
                    }
                    return;
                }
            } catch (const Error&) {
                // fall through to strict / fallback logic below
            }
        }
        try {
            auto status = do_generate(system_matrix);
            if (is_failure(status)) {
                if (policy == numerical_safety_policy::diagnose) {
                    emit_numerical_safety_diagnostic(
                        exec, "factorization::Ilu", policy,
                        std::string("kernel reported ") + to_string(status) +
                            " on U-factor");
                }
                if (policy == numerical_safety_policy::identity_fallback ||
                    policy == numerical_safety_policy::diagnose) {
                    make_identity_fallback();
                    return;
                }
                throw NotSupported(__FILE__, __LINE__, __func__,
                    std::string("factorization::Ilu kernel reported ") +
                        to_string(status) + " on U-factor");
            }
        } catch (const Error& e) {
            if (policy == numerical_safety_policy::diagnose) {
                emit_numerical_safety_diagnostic(
                    exec, "factorization::Ilu", policy, e.what());
            }
            if (policy == numerical_safety_policy::identity_fallback ||
                policy == numerical_safety_policy::diagnose) {
                make_identity_fallback();
                return;
            }
            throw;
        }
    }

    /**
     * Generates the incomplete LU factors, which will be returned as a
     * composition of the lower (first element of the composition) and the
     * upper factor (second element). The dynamic type of L is l_matrix_type,
     * while the dynamic type of U is u_matrix_type.
     *
     * @param system_matrix  the source matrix used to generate the factors.
     *                       @note: system_matrix must be convertible to a Csr
     *                              Matrix, otherwise, an exception is thrown.
     * @param skip_sorting  determines if the sorting of system_matrix can be
     *                      skipped (therefore, marking that it is already
     *                      sorted)
     * @return  A Composition, containing the incomplete LU factors for the
     *          given system_matrix (first element is L, then U)
     */
    std::unique_ptr<Composition<ValueType>> generate_l_u(
        const std::shared_ptr<const LinOp>& system_matrix,
        bool skip_sorting) const;
};


}  // namespace factorization
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_FACTORIZATION_ILU_HPP_
