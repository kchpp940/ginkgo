// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_MATRIX_SPARSE_CONVERSION_PIPELINE_HPP_
#define GKO_PUBLIC_CORE_MATRIX_SPARSE_CONVERSION_PIPELINE_HPP_


#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/device_matrix_data.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/matrix_data.hpp>
#include <ginkgo/core/base/temporary_clone.hpp>
#include <ginkgo/core/base/types.hpp>


namespace gko {
namespace matrix {

template <typename ValueType>
class Dense;

namespace conversion {


/**
 * @addtogroup sparse_conversion
 *
 * @brief Common preprocessing operations for device_matrix_data.
 *
 * These operations are shared across all sparse matrix formats (CSR, COO, ELL,
 * SELL-P) and should be used instead of duplicating the logic in each format.
 *
 * @{
 */

/**
 * Preprocesses device_matrix_data by sorting in row-major order, summing
 * duplicates and removing zeros.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param data  the device_matrix_data to preprocess (modified in-place)
 */
template <typename ValueType, typename IndexType>
void preprocess_device_data(device_matrix_data<ValueType, IndexType>& data);

/**
 * Converts row indices to row pointers.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 * @tparam RowPtrType  type of row pointer elements
 *
 * @param exec  the executor
 * @param row_idxs  the row indices array
 * @param num_rows  the number of rows
 * @param row_ptrs  the output row pointer array (must have size num_rows + 1)
 */
template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_row_idxs_to_ptrs(std::shared_ptr<const Executor> exec,
                              const array<IndexType>& row_idxs,
                              size_type num_rows,
                              array<RowPtrType>* row_ptrs);

/**
 * Converts row pointers to row indices.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 * @tparam RowPtrType  type of row pointer elements
 *
 * @param exec  the executor
 * @param row_ptrs  the row pointer array (must have size num_rows + 1)
 * @param num_rows  the number of rows
 * @param row_idxs  the output row indices array
 */
template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_row_ptrs_to_idxs(std::shared_ptr<const Executor> exec,
                              const array<RowPtrType>& row_ptrs,
                              size_type num_rows,
                              array<IndexType>* row_idxs);

/**
 * Creates a device_matrix_data from host matrix_data.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param exec  the executor
 * @param data  the host matrix_data
 *
 * @return a device_matrix_data containing the same entries as the input
 */
template <typename ValueType, typename IndexType>
device_matrix_data<ValueType, IndexType> create_device_data_from_host(
    std::shared_ptr<const Executor> exec,
    const matrix_data<ValueType, IndexType>& data);

/**
 * Common implementation for read(const mat_data&) across sparse formats.
 * Converts host data to device data and delegates to the device read.
 *
 * @tparam MatrixType  the sparse matrix type
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param matrix  the matrix to read into
 * @param data  the host matrix_data
 */
template <typename MatrixType, typename ValueType, typename IndexType>
void read_from_host_data(MatrixType* matrix,
                         const matrix_data<ValueType, IndexType>& data);

/**
 * Common implementation for read(const device_mat_data&) across sparse formats.
 * Copies the arrays from the input data.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param exec  the executor
 * @param data  the device_matrix_data to read from
 * @param values  the output values array
 * @param col_idxs  the output column indices array
 *
 * @return the copied row indices array
 */
template <typename ValueType, typename IndexType>
array<IndexType> copy_arrays_from_device_data(
    std::shared_ptr<const Executor> exec,
    const device_matrix_data<ValueType, IndexType>& data,
    array<ValueType>* values, array<IndexType>* col_idxs);

/**
 * Common implementation for read(const device_mat_data&) across sparse formats.
 * Copies all three arrays from the input data.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param exec  the executor
 * @param data  the device_matrix_data to read from
 * @param values  the output values array
 * @param col_idxs  the output column indices array
 * @param row_idxs  the output row indices array
 */
template <typename ValueType, typename IndexType>
void copy_arrays_from_device_data(
    std::shared_ptr<const Executor> exec,
    const device_matrix_data<ValueType, IndexType>& data,
    array<ValueType>* values, array<IndexType>* col_idxs,
    array<IndexType>* row_idxs);

/**
 * Common implementation for read(device_mat_data&&) across sparse formats.
 * Moves the arrays from the input data.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param data  the device_matrix_data to read from (will be emptied)
 * @param values  the output values array
 * @param col_idxs  the output column indices array
 *
 * @return the moved row indices array
 */
template <typename ValueType, typename IndexType>
array<IndexType> move_arrays_from_device_data(
    device_matrix_data<ValueType, IndexType>&& data, array<ValueType>* values,
    array<IndexType>* col_idxs);

/**
 * Common implementation for read(device_mat_data&&) across sparse formats.
 * Moves all three arrays from the input data.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param data  the device_matrix_data to read from (will be emptied)
 * @param values  the output values array
 * @param col_idxs  the output column indices array
 * @param row_idxs  the output row indices array
 */
template <typename ValueType, typename IndexType>
void move_arrays_from_device_data(
    device_matrix_data<ValueType, IndexType>&& data, array<ValueType>* values,
    array<IndexType>* col_idxs, array<IndexType>* row_idxs);

/**
 * Computes the number of nonzeros per row from row pointers.
 *
 * @tparam RowPtrType  type of row pointer elements
 *
 * @param exec  the executor
 * @param row_ptrs  the row pointer array (must have size num_rows + 1)
 * @param num_rows  the number of rows
 * @param row_nnz  the output array of nonzeros per row
 */
template <typename RowPtrType>
void convert_row_ptrs_to_sizes(std::shared_ptr<const Executor> exec,
                               const array<RowPtrType>& row_ptrs,
                               size_type num_rows,
                               array<size_type>* row_nnz);

/**
 * Common implementation for same-format precision conversion.
 * Copies values and column indices arrays.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param src_values  source values array
 * @param src_col_idxs  source column indices array
 * @param size  matrix size
 * @param dst_values  target values array
 * @param dst_col_idxs  target column indices array
 * @param result  target matrix (for set_size)
 */
template <typename MatrixType, typename ValueType, typename IndexType>
void copy_values_cols_and_size(const array<ValueType>& src_values,
                               const array<IndexType>& src_col_idxs,
                               dim<2> size, array<ValueType>* dst_values,
                               array<IndexType>* dst_col_idxs,
                               MatrixType* result);

/**
 * Common implementation for same-format precision conversion for CSR.
 * Copies values, column indices and row pointers.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param src_values  source values array
 * @param src_col_idxs  source column indices array
 * @param src_row_ptrs  source row pointers array
 * @param size  matrix size
 * @param dst_values  target values array
 * @param dst_col_idxs  target column indices array
 * @param dst_row_ptrs  target row pointers array
 * @param result  target matrix (for set_size)
 */
template <typename MatrixType, typename ValueType, typename IndexType,
          typename RowPtrType>
void copy_csr_arrays_and_size(const array<ValueType>& src_values,
                              const array<IndexType>& src_col_idxs,
                              const array<RowPtrType>& src_row_ptrs,
                              dim<2> size, array<ValueType>* dst_values,
                              array<IndexType>* dst_col_idxs,
                              array<RowPtrType>* dst_row_ptrs,
                              MatrixType* result);

/**
 * Common implementation for same-format precision conversion for COO.
 * Copies values, column indices and row indices.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param src_values  source values array
 * @param src_col_idxs  source column indices array
 * @param src_row_idxs  source row indices array
 * @param size  matrix size
 * @param dst_values  target values array
 * @param dst_col_idxs  target column indices array
 * @param dst_row_idxs  target row indices array
 * @param result  target matrix (for set_size)
 */
template <typename MatrixType, typename ValueType, typename IndexType>
void copy_coo_arrays_and_size(const array<ValueType>& src_values,
                              const array<IndexType>& src_col_idxs,
                              const array<IndexType>& src_row_idxs,
                              dim<2> size, array<ValueType>* dst_values,
                              array<IndexType>* dst_col_idxs,
                              array<IndexType>* dst_row_idxs,
                              MatrixType* result);

/**
 * Common implementation for same-format precision conversion for ELL.
 * Copies values, column indices and ELL-specific parameters.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param src_values  source values array
 * @param src_col_idxs  source column indices array
 * @param src_num_stored  source num_stored_elements_per_row
 * @param src_stride  source stride
 * @param size  matrix size
 * @param dst_values  target values array
 * @param dst_col_idxs  target column indices array
 * @param dst_num_stored  target num_stored_elements_per_row
 * @param dst_stride  target stride
 * @param result  target matrix (for set_size)
 */
template <typename MatrixType, typename ValueType, typename IndexType>
void copy_ell_arrays_and_size(
    const array<ValueType>& src_values,
    const array<IndexType>& src_col_idxs, size_type src_num_stored,
    size_type src_stride, dim<2> size, array<ValueType>* dst_values,
    array<IndexType>* dst_col_idxs, size_type* dst_num_stored,
    size_type* dst_stride, MatrixType* result);

/**
 * Common implementation for same-format precision conversion for SELL-P.
 * Copies values, column indices and SELL-P-specific parameters.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param src_values  source values array
 * @param src_col_idxs  source column indices array
 * @param src_slice_lengths  source slice lengths array
 * @param src_slice_sets  source slice sets array
 * @param src_slice_size  source slice size
 * @param src_stride_factor  source stride factor
 * @param size  matrix size
 * @param dst_values  target values array
 * @param dst_col_idxs  target column indices array
 * @param dst_slice_lengths  target slice lengths array
 * @param dst_slice_sets  target slice sets array
 * @param dst_slice_size  target slice size
 * @param dst_stride_factor  target stride factor
 * @param result  target matrix (for set_size)
 */
template <typename MatrixType, typename ValueType, typename IndexType>
void copy_sellp_arrays_and_size(
    const array<ValueType>& src_values,
    const array<IndexType>& src_col_idxs,
    const array<size_type>& src_slice_lengths,
    const array<int64>& src_slice_sets, size_type src_slice_size,
    size_type src_stride_factor, dim<2> size, array<ValueType>* dst_values,
    array<IndexType>* dst_col_idxs, array<size_type>* dst_slice_lengths,
    array<int64>* dst_slice_sets, size_type* dst_slice_size,
    size_type* dst_stride_factor, MatrixType* result);

/**
 * Common implementation for converting any sparse matrix to Dense.
 *
 * @tparam SparseMatrixType  the source sparse matrix type
 * @tparam KernelBuilder  the kernel builder type (lambda)
 * @tparam ValueType  the value type
 *
 * @param matrix  the source sparse matrix
 * @param result  the target dense matrix
 * @param kernel_builder  a function that takes tmp_result and returns the kernel
 */
template <typename SparseMatrixType, typename KernelBuilder,
          typename ValueType>
void convert_sparse_to_dense(const SparseMatrixType* matrix,
                             Dense<ValueType>* result,
                             const KernelBuilder& kernel_builder);

/**
 * Common implementation for move_to when it just delegates to convert_to.
 *
 * @tparam MatrixType  the source matrix type
 * @tparam ResultType  the target matrix type
 *
 * @param matrix  the source matrix
 * @param result  the target matrix
 */
template <typename MatrixType, typename ResultType>
void move_via_convert(MatrixType* matrix, ResultType* result);

/**
 * Converts a CSR matrix to a COO matrix.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param csr_values  the CSR values array
 * @param csr_col_idxs  the CSR column indices array
 * @param csr_row_ptrs  the CSR row pointers array
 * @param num_rows  the number of rows
 * @param size  the matrix size
 * @param exec  the executor
 * @param coo_values  the output COO values array
 * @param coo_col_idxs  the output COO column indices array
 * @param coo_row_idxs  the output COO row indices array
 */
template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_csr_to_coo(std::shared_ptr<const Executor> exec,
                        const array<ValueType>& csr_values,
                        const array<IndexType>& csr_col_idxs,
                        const array<RowPtrType>& csr_row_ptrs,
                        size_type num_rows, dim<2> size,
                        array<ValueType>* coo_values,
                        array<IndexType>* coo_col_idxs,
                        array<IndexType>* coo_row_idxs);

/**
 * Converts a COO matrix to a CSR matrix.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 *
 * @param coo_values  the COO values array
 * @param coo_col_idxs  the COO column indices array
 * @param coo_row_idxs  the COO row indices array
 * @param num_nonzeros  the number of nonzeros
 * @param size  the matrix size
 * @param exec  the executor
 * @param csr_values  the output CSR values array
 * @param csr_col_idxs  the output CSR column indices array
 * @param csr_row_ptrs  the output CSR row pointers array
 */
template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_coo_to_csr(std::shared_ptr<const Executor> exec,
                        const array<ValueType>& coo_values,
                        const array<IndexType>& coo_col_idxs,
                        const array<IndexType>& coo_row_idxs,
                        size_type num_nonzeros, dim<2> size,
                        array<ValueType>* csr_values,
                        array<IndexType>* csr_col_idxs,
                        array<RowPtrType>* csr_row_ptrs);

/**
 * Moves COO data to CSR (move semantics version of convert_coo_to_csr).
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 * @tparam RowPtrType  type of row pointer elements
 *
 * @param exec  the executor
 * @param coo_values  the COO values array (moved)
 * @param coo_col_idxs  the COO column indices array (moved)
 * @param coo_row_idxs  the COO row indices array
 * @param num_nonzeros  the number of nonzeros
 * @param size  the matrix size
 * @param csr_values  the output CSR values array
 * @param csr_col_idxs  the output CSR column indices array
 * @param csr_row_ptrs  the output CSR row pointers array
 */
template <typename ValueType, typename IndexType, typename RowPtrType>
void move_coo_to_csr(std::shared_ptr<const Executor> exec,
                     array<ValueType>&& coo_values,
                     array<IndexType>&& coo_col_idxs,
                     const array<IndexType>& coo_row_idxs,
                     size_type num_nonzeros, dim<2> size,
                     array<ValueType>* csr_values,
                     array<IndexType>* csr_col_idxs,
                     array<RowPtrType>* csr_row_ptrs);

/**
 * Converts CSR data to SparsityCsr format.
 *
 * @tparam ValueType  precision of matrix elements
 * @tparam IndexType  precision of matrix indexes
 * @tparam RowPtrType  type of row pointer elements
 *
 * @param src_col_idxs  the CSR column indices array
 * @param src_row_ptrs  the CSR row pointers array
 * @param size  the matrix size
 * @param dst_col_idxs  the output SparsityCsr column indices array
 * @param dst_row_ptrs  the output SparsityCsr row pointers array
 * @param dst_value  the output SparsityCsr value array
 * @param result  the target matrix (for set_size)
 */
template <typename SparsityCsrType, typename ValueType, typename IndexType,
          typename RowPtrType>
void convert_csr_to_sparsity_csr(
    const array<IndexType>& src_col_idxs,
    const array<RowPtrType>& src_row_ptrs, dim<2> size,
    array<IndexType>* dst_col_idxs, array<RowPtrType>* dst_row_ptrs,
    array<ValueType>* dst_value, SparsityCsrType* result);

/** @} */


}  // namespace conversion
}  // namespace matrix
}  // namespace gko


#endif  // GKO_PUBLIC_CORE_MATRIX_SPARSE_CONVERSION_PIPELINE_HPP_
