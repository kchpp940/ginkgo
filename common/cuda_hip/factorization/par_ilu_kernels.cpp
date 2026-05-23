// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/factorization/par_ilu_kernels.hpp"

#include "common/cuda_hip/base/math.hpp"
#include "common/cuda_hip/base/runtime.hpp"
#include "common/cuda_hip/base/types.hpp"
#include "common/cuda_hip/components/memory.hpp"
#include "common/cuda_hip/components/thread_ids.hpp"


namespace gko {
namespace kernels {
namespace GKO_DEVICE_NAMESPACE {
/**
 * @brief The parallel ilu factorization namespace.
 *
 * @ingroup factor
 */
namespace par_ilu_factorization {


constexpr int default_block_size{512};


namespace kernel {


template <typename ValueType, typename IndexType>
__global__ __launch_bounds__(default_block_size) void compute_l_u_factors(
    size_type num_elements, const IndexType* __restrict__ row_idxs,
    const IndexType* __restrict__ col_idxs,
    const ValueType* __restrict__ values,
    const IndexType* __restrict__ l_row_ptrs,
    const IndexType* __restrict__ l_col_idxs, ValueType* __restrict__ l_values,
    const IndexType* __restrict__ u_row_ptrs,
    const IndexType* __restrict__ u_col_idxs, ValueType* __restrict__ u_values,
    int* __restrict__ pivot_status)
{
    const auto elem_id = thread::get_thread_id_flat<IndexType>();
    if (elem_id < num_elements) {
        const auto row = row_idxs[elem_id];
        const auto col = col_idxs[elem_id];
        const auto val = values[elem_id];
        auto l_idx = l_row_ptrs[row];
        auto u_idx = u_row_ptrs[col];
        ValueType sum{val};
        ValueType last_operation{};
        while (l_idx < l_row_ptrs[row + 1] && u_idx < u_row_ptrs[col + 1]) {
            const auto l_col = l_col_idxs[l_idx];
            const auto u_col = u_col_idxs[u_idx];
            last_operation = zero<ValueType>();
            if (l_col == u_col) {
                last_operation = load_relaxed(l_values + l_idx) *
                                 load_relaxed(u_values + u_idx);
                sum -= last_operation;
            }
            l_idx += (l_col <= u_col);
            u_idx += (u_col <= l_col);
        }
        sum += last_operation;  // undo the last operation
        if (row > col) {
            const auto diag_val =
                load_relaxed(u_values + (u_row_ptrs[col + 1] - 1));
            const auto abs_diag = abs(diag_val);
            const auto eps =
                std::numeric_limits<remove_complex<ValueType>>::epsilon() *
                static_cast<remove_complex<ValueType>>(1e3);
            if (abs_diag < eps) {
                // Mark pivot failure instead of writing NaN
                if (abs_diag == zero<remove_complex<ValueType>>()) {
                    pivot_status[col] = 1;  // zero_pivot
                } else {
                    pivot_status[col] = 2;  // near_zero_pivot
                }
                store_relaxed(l_values + (l_idx - 1), zero<ValueType>());
            } else {
                auto to_write = sum / diag_val;
                if (is_finite(to_write)) {
                    store_relaxed(l_values + (l_idx - 1), to_write);
                }
            }
        } else {
            auto to_write = sum;
            if (is_finite(to_write)) {
                store_relaxed(u_values + (u_idx - 1), to_write);
            }
        }
    }
}


}  // namespace kernel


template <typename ValueType, typename IndexType>
void compute_l_u_factors(
    std::shared_ptr<const DefaultExecutor> exec, size_type iterations,
    matrix::view::coo<const ValueType, const IndexType> system_matrix,
    matrix::Csr<ValueType, IndexType>* l_factor,
    matrix::Csr<ValueType, IndexType>* u_factor,
    array<int>& pivot_status)
{
    iterations = (iterations == 0) ? 10 : iterations;
    const auto num_elements = system_matrix.num_stored_elements;
    const auto num_rows = u_factor->get_size()[0];
    const auto block_size = default_block_size;
    const auto grid_dim = static_cast<uint32>(
        ceildiv(num_elements, static_cast<size_type>(block_size)));
    // Initialize pivot_status to success (0) on device
    if (num_rows > 0) {
        array<int> host_pivot_status{exec->get_master(), num_rows};
        for (size_type i = 0; i < num_rows; ++i) {
            host_pivot_status.get_data()[i] = 0;
        }
        exec->copy_from(exec->get_master(), num_rows,
                        host_pivot_status.get_const_data(),
                        pivot_status.get_data());
    }
    if (grid_dim > 0) {
#ifdef GKO_COMPILING_HIP
        if constexpr (sizeof(remove_complex<ValueType>) == sizeof(int16)) {
            // HIP does not support 16bit atomic operation
            GKO_NOT_SUPPORTED(system_matrix);
        } else
#endif
        {
            for (size_type i = 0; i < iterations; ++i) {
                kernel::compute_l_u_factors<<<grid_dim, block_size, 0,
                                              exec->get_stream()>>>(
                    num_elements, system_matrix.row_idxs,
                    system_matrix.col_idxs,
                    as_device_type(system_matrix.values),
                    l_factor->get_const_row_ptrs(),
                    l_factor->get_const_col_idxs(),
                    as_device_type(l_factor->get_values()),
                    u_factor->get_const_row_ptrs(),
                    u_factor->get_const_col_idxs(),
                    as_device_type(u_factor->get_values()),
                    pivot_status.get_data());
            }
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PAR_ILU_COMPUTE_L_U_FACTORS_KERNEL);


}  // namespace par_ilu_factorization
}  // namespace GKO_DEVICE_NAMESPACE
}  // namespace kernels
}  // namespace gko
