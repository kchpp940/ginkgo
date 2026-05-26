// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_MULTIGRID_MULTIGRID_LEVEL_BUILDER_HPP_
#define GKO_PUBLIC_CORE_MULTIGRID_MULTIGRID_LEVEL_BUILDER_HPP_


#include <memory>
#include <tuple>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/identity.hpp>


namespace gko {
namespace multigrid {


/**
 * @internal
 * A helper class that provides shared utilities and workflow orchestration
 * for building multigrid levels.
 *
 * This class encapsulates the strategy-agnostic parts of multigrid level
 * construction that are shared by both PGM and FixedCoarsening:
 * - CSR conversion with optional sorting
 * - Empty coarse level detection and identity fallback
 * - Coarse matrix generation via Galerkin product
 * - Level finalization (set_multigrid_level)
 *
 * Strategy-specific operations (aggregate computation, aggregate-based
 * prolong/restrict/coarse generation) remain in the individual strategy
 * implementations, as they rely on strategy-specific kernels.
 *
 * The builder provides two orchestration methods:
 * - build_with_galerkin(): for strategies using Galerkin product (FixedCoarsening)
 * - finalize_level_with_coarse(): for strategies with pre-computed coarse (PGM)
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @ingroup Multigrid
 */
template <typename ValueType, typename IndexType>
class MultigridLevelBuilder {
public:
    using csr_type = matrix::Csr<ValueType, IndexType>;

    /**
     * Result structure holding the output of CSR conversion.
     */
    struct CsrConversionResult {
        std::shared_ptr<const csr_type> csr_matrix;
        bool was_converted;
    };

    /**
     * Full result of building one multigrid level.
     */
    struct LevelResult {
        std::shared_ptr<LinOp> prolong_op;
        std::shared_ptr<LinOp> coarse_op;
        std::shared_ptr<LinOp> restrict_op;
    };

    /**
     * Converts a system matrix to CSR format with optional sorting.
     *
     * @param exec  the executor to use
     * @param system_matrix  the input system matrix
     * @param skip_sorting  whether to skip sorting if matrix is already CSR
     * @return a struct containing the CSR matrix and a conversion flag
     */
    static CsrConversionResult convert_to_csr(
        std::shared_ptr<const Executor> exec,
        std::shared_ptr<const LinOp> system_matrix, bool skip_sorting);

    /**
     * Checks if the coarse level is empty (zero aggregates).
     *
     * @param num_agg  the number of aggregates (coarse dimension)
     * @return true if there are no aggregates
     */
    static bool is_empty_coarse_level(size_type num_agg)
    {
        return num_agg == 0;
    }

    /**
     * Handles an empty coarse level by returning identity operators and
     * cloning the fine operator as the coarse operator.
     *
     * @param exec  the executor to use
     * @param fine_dim  the fine dimension
     * @param fine_op  the fine operator to clone for coarse
     * @return a LevelResult with identity prolong/restrict and cloned coarse
     */
    static LevelResult handle_empty_coarse_level(
        std::shared_ptr<const Executor> exec, size_type fine_dim,
        std::shared_ptr<const LinOp> fine_op)
    {
        LevelResult result;
        result.prolong_op = matrix::Identity<ValueType>::create(exec, fine_dim);
        result.restrict_op = matrix::Identity<ValueType>::create(exec, fine_dim);
        result.coarse_op = share(fine_op->clone());
        return result;
    }

    /**
     * Generates a coarse matrix using the Galerkin product:
     * coarse_op = restrict_op * fine_op * prolong_op
     *
     * @param fine_op  the fine operator
     * @param prolong_op  the prolongation operator
     * @param restrict_op  the restriction operator
     * @return the coarse operator as a CSR matrix
     */
    static std::shared_ptr<csr_type> build_coarse_matrix_galerkin(
        std::shared_ptr<const LinOp> fine_op,
        std::shared_ptr<const LinOp> prolong_op,
        std::shared_ptr<const LinOp> restrict_op);

    /**
     * Builds a complete multigrid level using the Galerkin approach.
     *
     * This is the main entry point for FixedCoarsening-style strategies.
     * Workflow:
     * 1. Handle empty coarse level → return identity operators
     * 2. Generate coarse matrix via Galerkin product
     * 3. Finalize the level
     *
     * @tparam MultigridLevelType  the multigrid level type
     * @param level  the multigrid level to finalize
     * @param fine_op  the fine operator
     * @param prolong_op  the prolongation operator (from strategy)
     * @param restrict_op  the restriction operator (from strategy)
     */
    template <typename MultigridLevelType>
    static void build_with_galerkin(MultigridLevelType* level,
                                    std::shared_ptr<const LinOp> fine_op,
                                    std::shared_ptr<const LinOp> prolong_op,
                                    std::shared_ptr<const LinOp> restrict_op)
    {
        auto coarse_op =
            build_coarse_matrix_galerkin(fine_op, prolong_op, restrict_op);
        finalize_level(level, prolong_op, coarse_op, restrict_op);
    }

    /**
     * Finalizes a multigrid level with a pre-computed coarse matrix.
     *
     * This is the main entry point for PGM-style strategies that compute
     * the coarse matrix via aggregate mapping.
     *
     * @tparam MultigridLevelType  the multigrid level type
     * @param level  the multigrid level to finalize
     * @param prolong_op  the prolongation operator (from strategy)
     * @param coarse_op  the pre-computed coarse operator (from strategy)
     * @param restrict_op  the restriction operator (from strategy)
     */
    template <typename MultigridLevelType>
    static void finalize_level(MultigridLevelType* level,
                               std::shared_ptr<const LinOp> prolong_op,
                               std::shared_ptr<const LinOp> coarse_op,
                               std::shared_ptr<const LinOp> restrict_op)
    {
        level->set_multigrid_level(std::move(prolong_op),
                                   std::move(coarse_op),
                                   std::move(restrict_op));
    }

    /**
     * Checks if the coarse level is empty and handles it if needed.
     *
     * This is a convenience method for strategies to call at the start of
     * their generation process.
     *
     * @tparam MultigridLevelType  the multigrid level type
     * @param level  the multigrid level
     * @param exec  the executor
     * @param num_agg  the number of aggregates
     * @param fine_dim  the fine dimension
     * @param fine_op  the fine operator
     * @return true if the level was handled as empty (caller should return),
     *         false otherwise (caller should continue with normal build)
     */
    template <typename MultigridLevelType>
    static bool handle_empty_if_needed(MultigridLevelType* level,
                                       std::shared_ptr<const Executor> exec,
                                       IndexType num_agg, size_type fine_dim,
                                       std::shared_ptr<const LinOp> fine_op)
    {
        if (is_empty_coarse_level(num_agg)) {
            auto result = handle_empty_coarse_level(exec, fine_dim, fine_op);
            finalize_level(level, result.prolong_op, result.coarse_op,
                           result.restrict_op);
            return true;
        }
        return false;
    }

private:
    MultigridLevelBuilder() = delete;
};


}  // namespace multigrid
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_MULTIGRID_MULTIGRID_LEVEL_BUILDER_HPP_
