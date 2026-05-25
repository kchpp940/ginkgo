// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/matrix/sparse_conversion_pipeline.hpp"

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/utils.hpp>

#include "core/base/device_matrix_data_kernels.hpp"
#include "core/components/format_conversion_kernels.hpp"
#include "core/base/kernel_declaration.hpp"


namespace gko {
namespace matrix {
namespace conversion {
namespace {


GKO_REGISTER_OPERATION(aos_to_soa, components::aos_to_soa);
GKO_REGISTER_OPERATION(convert_idxs_to_ptrs, components::convert_idxs_to_ptrs);
GKO_REGISTER_OPERATION(convert_ptrs_to_idxs, components::convert_ptrs_to_idxs);
GKO_REGISTER_OPERATION(convert_ptrs_to_sizes, components::convert_ptrs_to_sizes);
GKO_REGISTER_OPERATION(sort_row_major, components::sort_row_major);
GKO_REGISTER_OPERATION(remove_zeros, components::remove_zeros);
GKO_REGISTER_OPERATION(sum_duplicates, components::sum_duplicates);


}  // anonymous namespace


template <typename ValueType, typename IndexType>
void preprocess_device_data(device_matrix_data<ValueType, IndexType>& data)
{
    data.sum_duplicates();
    data.remove_zeros();
}


template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_row_idxs_to_ptrs(std::shared_ptr<const Executor> exec,
                              const array<IndexType>& row_idxs,
                              size_type num_rows,
                              array<RowPtrType>* row_ptrs)
{
    auto local_row_idxs = make_temporary_clone(exec, &row_idxs);
    exec->run(make_convert_idxs_to_ptrs(
        local_row_idxs->get_const_data(), local_row_idxs->get_size(),
        num_rows, row_ptrs->get_data()));
}


template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_row_ptrs_to_idxs(std::shared_ptr<const Executor> exec,
                              const array<RowPtrType>& row_ptrs,
                              size_type num_rows,
                              array<IndexType>* row_idxs)
{
    auto local_row_ptrs = make_temporary_clone(exec, &row_ptrs);
    exec->run(make_convert_ptrs_to_idxs(local_row_ptrs->get_const_data(),
                                        num_rows, row_idxs->get_data()));
}


template <typename ValueType, typename IndexType>
device_matrix_data<ValueType, IndexType> create_device_data_from_host(
    std::shared_ptr<const Executor> exec,
    const matrix_data<ValueType, IndexType>& data)
{
    return device_matrix_data<ValueType, IndexType>::create_from_host(exec,
                                                                      data);
}


template <typename MatrixType, typename ValueType, typename IndexType>
void read_from_host_data(MatrixType* matrix,
                         const matrix_data<ValueType, IndexType>& data)
{
    matrix->read(device_matrix_data<ValueType, IndexType>::create_from_host(
        matrix->get_executor(), data));
}


template <typename ValueType, typename IndexType>
array<IndexType> copy_arrays_from_device_data(
    std::shared_ptr<const Executor> exec,
    const device_matrix_data<ValueType, IndexType>& data,
    array<ValueType>* values, array<IndexType>* col_idxs)
{
    *values = make_const_array_view(data.get_executor(),
                                    data.get_num_stored_elements(),
                                    data.get_const_values());
    *col_idxs = make_const_array_view(data.get_executor(),
                                      data.get_num_stored_elements(),
                                      data.get_const_col_idxs());
    return make_const_array_view(data.get_executor(),
                                 data.get_num_stored_elements(),
                                 data.get_const_row_idxs())
        .copy_to_array();
}


template <typename ValueType, typename IndexType>
void copy_arrays_from_device_data(
    std::shared_ptr<const Executor> exec,
    const device_matrix_data<ValueType, IndexType>& data,
    array<ValueType>* values, array<IndexType>* col_idxs,
    array<IndexType>* row_idxs)
{
    *values = make_const_array_view(data.get_executor(),
                                    data.get_num_stored_elements(),
                                    data.get_const_values());
    *col_idxs = make_const_array_view(data.get_executor(),
                                      data.get_num_stored_elements(),
                                      data.get_const_col_idxs());
    *row_idxs = make_const_array_view(data.get_executor(),
                                      data.get_num_stored_elements(),
                                      data.get_const_row_idxs());
}


template <typename ValueType, typename IndexType>
array<IndexType> move_arrays_from_device_data(
    device_matrix_data<ValueType, IndexType>&& data, array<ValueType>* values,
    array<IndexType>* col_idxs)
{
    auto arrays = data.empty_out();
    *values = std::move(arrays.values);
    *col_idxs = std::move(arrays.col_idxs);
    return std::move(arrays.row_idxs);
}


template <typename ValueType, typename IndexType>
void move_arrays_from_device_data(
    device_matrix_data<ValueType, IndexType>&& data, array<ValueType>* values,
    array<IndexType>* col_idxs, array<IndexType>* row_idxs)
{
    auto arrays = data.empty_out();
    *values = std::move(arrays.values);
    *col_idxs = std::move(arrays.col_idxs);
    *row_idxs = std::move(arrays.row_idxs);
}


template <typename RowPtrType>
void convert_row_ptrs_to_sizes(std::shared_ptr<const Executor> exec,
                               const array<RowPtrType>& row_ptrs,
                               size_type num_rows,
                               array<size_type>* row_nnz)
{
    auto local_row_ptrs = make_temporary_clone(exec, &row_ptrs);
    exec->run(make_convert_ptrs_to_sizes(local_row_ptrs->get_const_data(),
                                         num_rows, row_nnz->get_data()));
}


template <typename MatrixType, typename ResultType>
void move_via_convert(MatrixType* matrix, ResultType* result)
{
    matrix->convert_to(result);
}


template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_csr_to_coo(std::shared_ptr<const Executor> exec,
                        const array<ValueType>& csr_values,
                        const array<IndexType>& csr_col_idxs,
                        const array<RowPtrType>& csr_row_ptrs,
                        size_type num_rows, dim<2> size,
                        array<ValueType>* coo_values,
                        array<IndexType>* coo_col_idxs,
                        array<IndexType>* coo_row_idxs)
{
    *coo_values = csr_values;
    *coo_col_idxs = csr_col_idxs;
    coo_row_idxs->resize_and_reset(csr_values.get_size());
    convert_row_ptrs_to_idxs<ValueType, IndexType, RowPtrType>(
        exec, csr_row_ptrs, num_rows, coo_row_idxs);
}


template <typename ValueType, typename IndexType, typename RowPtrType>
void convert_coo_to_csr(std::shared_ptr<const Executor> exec,
                        const array<ValueType>& coo_values,
                        const array<IndexType>& coo_col_idxs,
                        const array<IndexType>& coo_row_idxs,
                        size_type num_nonzeros, dim<2> size,
                        array<ValueType>* csr_values,
                        array<IndexType>* csr_col_idxs,
                        array<RowPtrType>* csr_row_ptrs)
{
    *csr_values = coo_values;
    *csr_col_idxs = coo_col_idxs;
    csr_row_ptrs->resize_and_reset(size[0] + 1);
    convert_row_idxs_to_ptrs<ValueType, IndexType, RowPtrType>(
        exec, coo_row_idxs, size[0], csr_row_ptrs);
}


template <typename ValueType, typename IndexType, typename RowPtrType>
void move_coo_to_csr(std::shared_ptr<const Executor> exec,
                     array<ValueType>&& coo_values,
                     array<IndexType>&& coo_col_idxs,
                     const array<IndexType>& coo_row_idxs,
                     size_type num_nonzeros, dim<2> size,
                     array<ValueType>* csr_values,
                     array<IndexType>* csr_col_idxs,
                     array<RowPtrType>* csr_row_ptrs)
{
    *csr_values = std::move(coo_values);
    *csr_col_idxs = std::move(coo_col_idxs);
    csr_row_ptrs->resize_and_reset(size[0] + 1);
    convert_row_idxs_to_ptrs<ValueType, IndexType, RowPtrType>(
        exec, coo_row_idxs, size[0], csr_row_ptrs);
}


template <typename SparsityCsrType, typename ValueType, typename IndexType,
          typename RowPtrType>
void convert_csr_to_sparsity_csr(
    const array<IndexType>& src_col_idxs,
    const array<RowPtrType>& src_row_ptrs, dim<2> size,
    array<IndexType>* dst_col_idxs, array<RowPtrType>* dst_row_ptrs,
    array<ValueType>* dst_value, SparsityCsrType* result)
{
    *dst_col_idxs = src_col_idxs;
    *dst_row_ptrs = src_row_ptrs;
    if (!dst_value->get_data()) {
        *dst_value =
            array<ValueType>(result->get_executor(), {one<ValueType>()});
    }
    result->set_size(size);
}


template <typename MatrixType, typename ValueType, typename IndexType>
void copy_values_cols_and_size(const array<ValueType>& src_values,
                               const array<IndexType>& src_col_idxs,
                               dim<2> size, array<ValueType>* dst_values,
                               array<IndexType>* dst_col_idxs,
                               MatrixType* result)
{
    *dst_values = src_values;
    *dst_col_idxs = src_col_idxs;
    result->set_size(size);
}


template <typename MatrixType, typename ValueType, typename IndexType,
          typename RowPtrType>
void copy_csr_arrays_and_size(const array<ValueType>& src_values,
                              const array<IndexType>& src_col_idxs,
                              const array<RowPtrType>& src_row_ptrs,
                              dim<2> size, array<ValueType>* dst_values,
                              array<IndexType>* dst_col_idxs,
                              array<RowPtrType>* dst_row_ptrs,
                              MatrixType* result)
{
    *dst_values = src_values;
    *dst_col_idxs = src_col_idxs;
    *dst_row_ptrs = src_row_ptrs;
    result->set_size(size);
}


template <typename MatrixType, typename ValueType, typename IndexType>
void copy_coo_arrays_and_size(const array<ValueType>& src_values,
                              const array<IndexType>& src_col_idxs,
                              const array<IndexType>& src_row_idxs,
                              dim<2> size, array<ValueType>* dst_values,
                              array<IndexType>* dst_col_idxs,
                              array<IndexType>* dst_row_idxs,
                              MatrixType* result)
{
    *dst_values = src_values;
    *dst_col_idxs = src_col_idxs;
    *dst_row_idxs = src_row_idxs;
    result->set_size(size);
}


template <typename MatrixType, typename ValueType, typename IndexType>
void copy_ell_arrays_and_size(
    const array<ValueType>& src_values,
    const array<IndexType>& src_col_idxs, size_type src_num_stored,
    size_type src_stride, dim<2> size, array<ValueType>* dst_values,
    array<IndexType>* dst_col_idxs, size_type* dst_num_stored,
    size_type* dst_stride, MatrixType* result)
{
    *dst_values = src_values;
    *dst_col_idxs = src_col_idxs;
    *dst_num_stored = src_num_stored;
    *dst_stride = src_stride;
    result->set_size(size);
}


template <typename MatrixType, typename ValueType, typename IndexType>
void copy_sellp_arrays_and_size(
    const array<ValueType>& src_values,
    const array<IndexType>& src_col_idxs,
    const array<size_type>& src_slice_lengths,
    const array<int64>& src_slice_sets, size_type src_slice_size,
    size_type src_stride_factor, dim<2> size, array<ValueType>* dst_values,
    array<IndexType>* dst_col_idxs, array<size_type>* dst_slice_lengths,
    array<int64>* dst_slice_sets, size_type* dst_slice_size,
    size_type* dst_stride_factor, MatrixType* result)
{
    *dst_values = src_values;
    *dst_col_idxs = src_col_idxs;
    *dst_slice_lengths = src_slice_lengths;
    *dst_slice_sets = src_slice_sets;
    *dst_slice_size = src_slice_size;
    *dst_stride_factor = src_stride_factor;
    result->set_size(size);
}


template <typename SparseMatrixType, typename KernelBuilder,
          typename ValueType>
void convert_sparse_to_dense(const SparseMatrixType* matrix,
                             Dense<ValueType>* result,
                             const KernelBuilder& kernel_builder)
{
    auto exec = matrix->get_executor();
    auto tmp_result = make_temporary_output_clone(exec, result);
    tmp_result->resize(matrix->get_size());
    tmp_result->fill(zero<ValueType>());
    exec->run(kernel_builder(tmp_result.get()));
}


template void convert_row_ptrs_to_sizes<int32>(std::shared_ptr<const Executor>,
                                               const array<int32>&, size_type,
                                               array<size_type>*);
template void convert_row_ptrs_to_sizes<int64>(std::shared_ptr<const Executor>,
                                               const array<int64>&, size_type,
                                               array<size_type>*);


}  // namespace conversion
}  // namespace matrix
}  // namespace gko
