// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_BASE_ASSEMBLY_STRATEGY_HPP_
#define GKO_PUBLIC_CORE_BASE_ASSEMBLY_STRATEGY_HPP_


#include <type_traits>

#include <ginkgo/core/base/device_matrix_data.hpp>
#include <ginkgo/core/base/matrix_data.hpp>
#include <ginkgo/core/base/types.hpp>


namespace gko {
namespace experimental {


/**
 * Bitflag encoding the set of canonicalization passes that can be applied to a
 * sparse matrix before it is stored in a specific format.
 *
 * These flags are intentionally designed to be composable: they can be combined
 * using the binary `|` and `&` operators.  The typical pre-processing pipeline
 * is:
 *
 * 1. @ref duplicate_policy::sum   - merge duplicate (row, column) entries
 *                                   by summing up their values.
 * 2. @ref sort_policy::row_major  - sort entries in row-major order
 *                                   (by row index, then by column index).
 * 3. @ref zero_policy::remove     - remove entries whose value is zero.
 *
 * A convenience alias @ref canonical_assembly is provided which combines the
 * three canonical passes described above.  @ref no_assembly can be used to
 * bypass any pre-processing when the caller already guarantees that the input
 * satisfies the invariants required by the target format.
 */
enum class assembly_strategy : unsigned {
    /** Do not perform any canonicalization step. */
    none = 0u,
    /** Sum up all duplicate (row, column) entries. */
    sum_duplicates = 1u << 0,
    /** Sort entries in row-major (row, then column) order. */
    sort_row_major = 1u << 1,
    /** Remove entries with zero value. */
    remove_zeros = 1u << 2,
};


GKO_ATTRIBUTES constexpr assembly_strategy operator|(
    assembly_strategy lhs, assembly_strategy rhs) noexcept
{
    using underlying = std::underlying_type_t<assembly_strategy>;
    return static_cast<assembly_strategy>(static_cast<underlying>(lhs) |
                                          static_cast<underlying>(rhs));
}


GKO_ATTRIBUTES constexpr assembly_strategy operator&(
    assembly_strategy lhs, assembly_strategy rhs) noexcept
{
    using underlying = std::underlying_type_t<assembly_strategy>;
    return static_cast<assembly_strategy>(static_cast<underlying>(lhs) &
                                          static_cast<underlying>(rhs));
}


GKO_ATTRIBUTES constexpr assembly_strategy operator~(
    assembly_strategy rhs) noexcept
{
    using underlying = std::underlying_type_t<assembly_strategy>;
    return static_cast<assembly_strategy>(~static_cast<underlying>(rhs));
}


GKO_ATTRIBUTES constexpr bool any(assembly_strategy s) noexcept
{
    using underlying = std::underlying_type_t<assembly_strategy>;
    return static_cast<underlying>(s) != underlying{0};
}


/**
 * Convenience combination: sum duplicates, sort in row-major order and remove
 * zero entries.  This produces the canonical, deduplicated representation that
 * every sparse matrix format in Ginkgo can consume.
 */
constexpr assembly_strategy canonical_assembly =
    assembly_strategy::sum_duplicates | assembly_strategy::sort_row_major |
    assembly_strategy::remove_zeros;


/** No canonicalization; the input is used as-is. */
constexpr assembly_strategy no_assembly = assembly_strategy::none;


/**
 * Applies the canonicalization steps described by @p strategy to @p data in
 * place.  The execution order follows the pipeline described on
 * @ref assembly_strategy: sum duplicates, sort row-major, remove zeros.
 *
 * @tparam ValueType  value type of the device_matrix_data
 * @tparam IndexType  index type of the device_matrix_data
 *
 * @param data  device_matrix_data to canonicalize in place.
 * @param strategy  bitflag describing which canonicalization steps to run.
 */
template <typename ValueType, typename IndexType>
void apply_assembly_strategy(device_matrix_data<ValueType, IndexType>& data,
                             assembly_strategy strategy)
{
    if (any(strategy & assembly_strategy::sum_duplicates)) {
        data.sum_duplicates();
    }
    if (any(strategy & assembly_strategy::sort_row_major) &&
        !any(strategy & assembly_strategy::sum_duplicates)) {
        // sum_duplicates already sorts, avoid a redundant sort pass.
        data.sort_row_major();
    }
    if (any(strategy & assembly_strategy::remove_zeros)) {
        data.remove_zeros();
    }
}


/**
 * Host-side counterpart of @ref apply_assembly_strategy: applies the same
 * canonicalization pipeline to a @ref matrix_data object in place.
 *
 * @tparam ValueType  value type of the matrix_data
 * @tparam IndexType  index type of the matrix_data
 *
 * @param data  matrix_data to canonicalize in place.
 * @param strategy  bitflag describing which canonicalization steps to run.
 */
template <typename ValueType, typename IndexType>
void apply_assembly_strategy(matrix_data<ValueType, IndexType>& data,
                             assembly_strategy strategy)
{
    if (any(strategy & assembly_strategy::sum_duplicates)) {
        data.sum_duplicates();
    }
    if (any(strategy & assembly_strategy::sort_row_major) &&
        !any(strategy & assembly_strategy::sum_duplicates)) {
        data.sort_row_major();
    }
    if (any(strategy & assembly_strategy::remove_zeros)) {
        data.remove_zeros();
    }
}


/**
 * Returns the default assembly strategy that every sparse matrix format in
 * Ginkgo uses when the caller does not specify one explicitly.
 *
 * The default is always @ref assembly_strategy::none for **all** formats
 * (Csr, Coo, Ell, Sellp, distributed::Matrix) to preserve the historical
 * behaviour: the caller is responsible for supplying input that already
 * satisfies the format invariants (e.g. row-major sorted entries for Csr).
 *
 * Users who want a fully canonicalized representation can pass
 * @ref canonical_assembly (or any combination of flags) explicitly to the
 * strategy-aware `read` / `read_distributed` overloads.
 *
 * @tparam MatrixType  one of Csr, Coo, Ell, Sellp, distributed::Matrix.
 * @return @ref assembly_strategy::none.
 */
template <typename MatrixType>
constexpr assembly_strategy default_assembly_strategy_for() noexcept
{
    return assembly_strategy::none;
}


/**
 * Converts a matrix from one sparse format to another, applying the given
 * canonicalization strategy during the conversion.
 *
 * This function converts `source` to `target` via a @ref matrix_data
 * intermediate, applying @p strategy to the intermediate data before
 * feeding it to `target->read`.  This is the canonical way to ensure that
 * the target matrix receives deduplicated, sorted and zero-filtered input,
 * regardless of the source format.
 *
 * @tparam Source  a sparse matrix type that implements
 *                 `WritableToMatrixData`.
 * @tparam Target  a sparse matrix type that implements
 *                 `ReadableFromMatrixData`.
 *
 * @param source  the source matrix to convert from.
 * @param target  the target matrix to convert into.
 * @param strategy  the canonicalization steps to apply.
 */
template <typename Target, typename Source>
void convert_with_strategy(const Source* source, Target* target,
                           assembly_strategy strategy)
{
    using value_type = typename Source::value_type;
    using index_type = typename Source::index_type;
    matrix_data<value_type, index_type> data;
    source->write(data);
    apply_assembly_strategy(data, strategy);
    target->read(data, strategy);
}


/**
 * Converts a matrix from one sparse format to another, using the target's
 * stored assembly strategy (see @c get_assembly_strategy).
 *
 * This is a convenience overload that delegates to the three-argument
 * version with @p strategy equal to `target->get_assembly_strategy()`.
 *
 * @tparam Source  a sparse matrix type that implements
 *                 `WritableToMatrixData`.
 * @tparam Target  a sparse matrix type that implements
 *                 `ReadableFromMatrixData` and has a
 *                 `get_assembly_strategy()` method.
 *
 * @param source  the source matrix to convert from.
 * @param target  the target matrix to convert into.
 */
template <typename Target, typename Source>
void convert_with_strategy(const Source* source, Target* target)
{
    convert_with_strategy(source, target, target->get_assembly_strategy());
}


}  // namespace experimental
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_BASE_ASSEMBLY_STRATEGY_HPP_
