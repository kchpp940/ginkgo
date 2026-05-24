// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_DISTRIBUTED_ROW_GATHERER_HPP_
#define GKO_PUBLIC_CORE_DISTRIBUTED_ROW_GATHERER_HPP_


#include <ginkgo/config.hpp>


#if GINKGO_BUILD_MPI


#include <ginkgo/core/base/dense_cache.hpp>
#include <ginkgo/core/base/event.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/mpi.hpp>
#include <ginkgo/core/distributed/base.hpp>
#include <ginkgo/core/distributed/collective_communicator.hpp>
#include <ginkgo/core/distributed/index_map.hpp>


namespace gko {
namespace experimental {
namespace distributed {


template <typename LocalIndexType>
class RowGatherer;


namespace detail {


// give access to test function on protected function
template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event> apply_prepare(
    const RowGatherer<LocalIndexType>* rg, ptr_param<const LinOp> b);

// give access to test function on protected function
template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event> apply_prepare(
    const RowGatherer<LocalIndexType>* rg, ptr_param<const LinOp> b,
    gko::detail::GenericDenseCache& workspace);

// give access to test function on protected function
template <typename LocalIndexType>
mpi::request apply_finalize(const RowGatherer<LocalIndexType>* rg,
                            ptr_param<const LinOp> b, ptr_param<LinOp> x,
                            std::shared_ptr<const gko::detail::Event>);

// give access to test function on protected function
template <typename LocalIndexType>
mpi::request apply_finalize(const RowGatherer<LocalIndexType>* rg,
                            ptr_param<const LinOp> b, ptr_param<LinOp> x,
                            std::shared_ptr<const gko::detail::Event>,
                            gko::detail::GenericDenseCache& workspace);


template <typename LocalIndexType>
std::shared_ptr<const gko::detail::Event> apply_prepare_batched(
    const RowGatherer<LocalIndexType>* rg,
    const std::vector<ptr_param<const LinOp>>& batch_b,
    gko::detail::GenericDenseCache& workspace);


template <typename LocalIndexType>
mpi::request apply_finalize_batched(
    const RowGatherer<LocalIndexType>* rg,
    const std::vector<ptr_param<const LinOp>>& batch_b,
    const std::vector<ptr_param<LinOp>>& batch_x,
    std::shared_ptr<const gko::detail::Event> ev,
    gko::detail::GenericDenseCache& workspace);


}  // namespace detail


/**
 * Describes the layout of a batched halo exchange. RHS columns are
 * partitioned into groups so that each group is identified by the set
 * of remote ranks (partitions) whose data it needs. Groups are ordered
 * by the total access frequency of their remote ranks (descending)
 * so that hot remote partitions share a single contiguous halo
 * exchange. Columns are re-ordered inside the group according to
 * `col_perm`. After communication the inverse permutation
 * `col_inv_perm` restores the original column ordering.
 *
 * @tparam LocalIndexType  the local index type of the associated
 *                         RowGatherer
 */
template <typename LocalIndexType>
struct HaloLayout {
    /** Number of remote ranks (partitions) in the layout. */
    size_type num_remote_ranks{0};
    /** Remote rank id for each segment (size = num_remote_ranks). */
    std::vector<comm_index_type> remote_ranks{};
    /**
     * Row offsets in send/recv buffers grouped by remote rank
     * (size = num_remote_ranks + 1). After layout construction the
     * segments are ordered by descending access frequency so that
     * hot remote partitions share a contiguous row range.
     */
    std::vector<size_type> row_offsets{};
    /**
     * Row block sizes in the *original* (pre-layout) order, one per
     * remote rank. This is used when materializing the layout-aware
     * send buffer so that rows can be gathered per remote-rank block
     * in the frequency-sorted order.
     */
    std::vector<size_type> original_row_block_sizes{};
    /** Cumulative access frequency per remote rank (size = num_remote_ranks). */
    std::vector<int64> access_frequencies{};
    /**
     * Per-remote-rank RHS column group. For remote rank `r`,
     * `rhs_col_group[r]` contains the indices (in [0, num_rhs)) of the
     * RHS vectors whose columns are to be packed contiguously for
     * remote rank `r`. The concatenation of these groups, in the
     * order of `remote_ranks`, defines the column layout of the
     * send/recv buffers.
     */
    std::vector<std::vector<size_type>> rhs_col_group{};
    /**
     * Column mapping: `col_to_rhs_and_local[new_col]` returns the
     * original RHS index `i` and the local column index `j` within
     * that RHS such that column `new_col` in the packed buffer
     * corresponds to column `j` of RHS `i` in the original layout.
     * Size = total number of RHS columns.
     */
    std::vector<std::pair<size_type, size_type>> col_to_rhs_and_local{};
    /**
     * Inverse mapping. `rhs_col_to_new[i][j]` gives the column
     * index in the packed buffer that corresponds to column `j` of
     * RHS `i`.
     * Size = num_rhs, each inner vector has size = ncols of that RHS.
     */
    std::vector<std::vector<size_type>> rhs_col_to_new{};
    /**
     * For each original RHS index i, `rhs_num_cols[i]` is the number
     * of columns of that RHS. Size = num_rhs.
     */
    std::vector<size_type> rhs_num_cols{};
};


/**
 * The distributed::RowGatherer gathers the rows of distributed::Vector that
 * are located on other processes.
 *
 * Example usage:
 * ```c++
 * auto coll_comm = std::make_shared<mpi::neighborhood_communicator>(comm,
 *                                                                   imap);
 * auto rg = distributed::RowGatherer<int32>::create(exec, coll_comm, imap);
 *
 * auto b = distributed::Vector<double>::create(...);
 * auto x = matrix::Dense<double>::create(...);
 *
 * auto req = rg->apply_async(b, x);
 * // users can do some computation that doesn't modify b, or access x
 * req.wait();
 * // x now contains the gathered rows of b
 * ```
 *
 * @note The output vector for the apply_async functions *must* use an executor
 *       that is compatible with the MPI implementation. In particular, if the
 *       MPI implementation is not GPU aware, then the output vector *must* use
 *       a CPU executor. Otherwise, an exception will be thrown.
 *
 * @tparam LocalIndexType  the index type for the stored indices
 */
template <typename LocalIndexType = int32>
class RowGatherer final
    : public EnablePolymorphicObject<RowGatherer<LocalIndexType>>,
      public EnablePolymorphicAssignment<RowGatherer<LocalIndexType>>,
      public DistributedBase {
    friend class EnablePolymorphicObject<RowGatherer, PolymorphicObject>;
    template <typename ValueT, typename LocalIndexT, typename GlobalIndexT>
    friend class Matrix;
    // for test purpose
    friend std::shared_ptr<const gko::detail::Event>
    detail::apply_prepare<LocalIndexType>(const RowGatherer* rg,
                                          ptr_param<const LinOp> b);
    friend std::shared_ptr<const gko::detail::Event> detail::apply_prepare<
        LocalIndexType>(const RowGatherer* rg, ptr_param<const LinOp> b,
                        gko::detail::GenericDenseCache& workspace);
    friend mpi::request detail::apply_finalize<LocalIndexType>(
        const RowGatherer* rg, ptr_param<const LinOp> b, ptr_param<LinOp> x,
        std::shared_ptr<const gko::detail::Event>);
    friend mpi::request detail::apply_finalize<LocalIndexType>(
        const RowGatherer* rg, ptr_param<const LinOp> b, ptr_param<LinOp> x,
        std::shared_ptr<const gko::detail::Event>,
        gko::detail::GenericDenseCache& workspace);
    friend std::shared_ptr<const gko::detail::Event>
    detail::apply_prepare_batched<LocalIndexType>(
        const RowGatherer* rg,
        const std::vector<ptr_param<const LinOp>>& batch_b,
        gko::detail::GenericDenseCache& workspace);
    friend mpi::request detail::apply_finalize_batched<LocalIndexType>(
        const RowGatherer* rg,
        const std::vector<ptr_param<const LinOp>>& batch_b,
        const std::vector<ptr_param<LinOp>>& batch_x,
        std::shared_ptr<const gko::detail::Event> ev,
        gko::detail::GenericDenseCache& workspace);

public:
    /**
     * Asynchronous version of LinOp::apply.
     *
     * @warning Only one mpi::request can be active at any given time. Calling
     *          this function again without waiting on the previous mpi::request
     *          will lead to undefined behavior.
     *
     * @param b  the input distributed::Vector.
     * @param x  the output matrix::Dense with the rows gathered from b. Its
     *           executor has to be compatible with the MPI implementation, see
     *           the class documentation.
     *
     * @return  a mpi::request for this task. The task is guaranteed to
     *          be completed only after `.wait()` has been called on it.
     */
    [[nodiscard]] mpi::request apply_async(ptr_param<const LinOp> b,
                                           ptr_param<LinOp> x) const;

    /**
     * Asynchronous version of LinOp::apply.
     *
     * @warning Calling this multiple times with the same workspace and without
     *          waiting on each previous request will lead to incorrect
     *          data transfers.
     *
     * @param b  the input distributed::Vector.
     * @param x  the output matrix::Dense with the rows gathered from b. Its
     *           executor has to be compatible with the MPI implementation, see
     *           the class documentation.
     * @param workspace  a workspace to store temporary data for the operation.
     *                   This might not be modified before the request is
     *                   waited on.
     *
     * @return  a mpi::request for this task. The task is guaranteed to
     *          be completed only after `.wait()` has been called on it.
     */
    [[nodiscard]] mpi::request apply_async(
        ptr_param<const LinOp> b, ptr_param<LinOp> x,
        gko::detail::GenericDenseCache& workspace) const;

    /**
     * Batched asynchronous halo exchange for multiple RHS vectors.
     * All input vectors must share the same partition (communicator) and
     * value type. The outputs must be pre-allocated Dense matrices with
     * dimensions compatible with the halo row count.
     *
     * All vectors in the batch are communicated in a single MPI call,
     * reducing per-vector communication overhead in multi-RHS scenarios.
     *
     * @warning Only one mpi::request can be active at any given time. Calling
     *          this function again without waiting on the previous mpi::request
     *          will lead to undefined behavior.
     *
     * @param batch_b  vector of input distributed::Vector pointers.
     * @param batch_x  vector of output matrix::Dense pointers, one per input.
     *
     * @return  a mpi::request for the batched communication.
     */
    [[nodiscard]] mpi::request apply_async_batched(
        const std::vector<ptr_param<const LinOp>>& batch_b,
        const std::vector<ptr_param<LinOp>>& batch_x) const;

    /**
     * Returns the size of the row gatherer.
     */
    dim<2> get_size() const;

    /**
     * Get the used collective communicator.
     */
    std::shared_ptr<const mpi::CollectiveCommunicator>
    get_collective_communicator() const;

    /**
     * Read access to the (local) rows indices
     */
    const LocalIndexType* get_const_send_idxs() const;

    /**
     * Returns the number of (local) row indices.
     */
    size_type get_num_send_idxs() const;

    /**
     * Creates a distributed::RowGatherer from a given collective communicator
     * and index map.
     *
     * @TODO: using a segmented array instead of the imap would probably be
     *        more general
     *
     * @tparam GlobalIndexType  the global index type of the index map
     *
     * @param exec  the executor
     * @param coll_comm  the collective communicator
     * @param imap  the index map defining which rows to gather
     *
     * @note The coll_comm and imap have to be compatible. The coll_comm must
     *       send and recv exactly as many rows as the imap defines.
     * @note This is a collective operation, all participating processes have
     *       to execute this operation.
     *
     * @return  a shared_ptr to the created distributed::RowGatherer
     */
    template <typename GlobalIndexType = int64,
              typename = std::enable_if_t<sizeof(GlobalIndexType) >=
                                          sizeof(LocalIndexType)>>
    static std::unique_ptr<RowGatherer> create(
        std::shared_ptr<const Executor> exec,
        std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm,
        const index_map<LocalIndexType, GlobalIndexType>& imap)
    {
        return std::unique_ptr<RowGatherer>(
            new RowGatherer(std::move(exec), std::move(coll_comm), imap));
    }

    /*
     * Create method for an empty RowGatherer.
     */
    static std::unique_ptr<RowGatherer> create(
        std::shared_ptr<const Executor> exec, mpi::communicator comm);

    /*
     * Create method for an empty RowGatherer with an template for the
     * collective communicator.
     *
     * This is mainly used for creating a new RowGatherer with the same runtime
     * type for the collective communicator, e.g.:
     * ```c++
     * auto rg = RowGatherer<>::create(
     *   exec, std::make_shared<mpi::NeighborhoodCommunicator>(comm));
     * ...
     * rg = RowGatherer<>::create(
     *   exec,
     *   rg->get_collective_communicator()->create_with_same_type(comm, &imap),
     *   imap);
     * ```
     */
    static std::unique_ptr<RowGatherer> create(
        std::shared_ptr<const Executor> exec,
        std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm_template);

    RowGatherer(const RowGatherer& o);

    RowGatherer(RowGatherer&& o) noexcept;

    RowGatherer& operator=(const RowGatherer& o);

    RowGatherer& operator=(RowGatherer&& o);

    /**
     * Build a HaloLayout for the given batch of RHS vectors.
     *
     * The layout groups remote partitions (ranks) by descending
     * access frequency (as accumulated on the associated index_map)
     * and places all RHS columns that depend on a given partition
     * contiguously in the send/recv buffers. RHS columns are then
     * written into the send buffer in the order dictated by the
     * HaloLayout and read back from the recv buffer through the
     * inverse permutation.
     *
     * The caller is expected to pass the remote target ids,
     * per-rank access counts and per-rank row block sizes (the number
     * of rows that this process needs to send to each remote rank)
     * from the index_map / RowGatherer on which this RowGatherer was
     * built.
     *
     * @param batch_b            the batch of input distributed Vectors
     * @param remote_targets     array of remote rank ids (from index_map)
     * @param access_counts      per-rank access counts (from index_map)
     * @param row_block_sizes    per-remote-rank row counts in send_idxs_
     * @param rhs_num_cols       per-RHS column counts
     * @return  the HaloLayout describing the grouping / permutation
     */
    HaloLayout<LocalIndexType> build_halo_layout(
        const std::vector<ptr_param<const LinOp>>& batch_b,
        const array<comm_index_type>& remote_targets,
        const array<int64>& access_counts,
        const std::vector<size_type>& row_block_sizes,
        const std::vector<size_type>& rhs_num_cols) const;

    /**
     * Layout-aware variant of apply_prepare_batched. Writes each
     * RHS vector's send rows into the permuted column positions
     * described by `layout`.
     */
    std::shared_ptr<const gko::detail::Event> apply_prepare_batched(
        const std::vector<ptr_param<const LinOp>>& batch_b,
        const HaloLayout<LocalIndexType>& layout,
        gko::detail::GenericDenseCache& workspace) const;

    /**
     * Layout-aware variant of apply_finalize_batched. Performs the
     * non-blocking all-to-allv and writes the received halo data into
     * the caller-supplied `recv_out` Dense. The caller is then
     * responsible for performing the off-diagonal multiplication on
     * `recv_out` and scattering the results into the per-RHS output
     * matrices through the inverse permutation in `layout`.
     */
    mpi::request apply_finalize_batched(
        const std::vector<ptr_param<const LinOp>>& batch_b,
        ptr_param<LinOp> recv_out,
        const HaloLayout<LocalIndexType>& layout,
        std::shared_ptr<const gko::detail::Event> ev,
        gko::detail::GenericDenseCache& workspace) const;

protected:
    std::shared_ptr<const gko::detail::Event> apply_prepare(
        ptr_param<const LinOp> b) const;

    std::shared_ptr<const gko::detail::Event> apply_prepare(
        ptr_param<const LinOp> b,
        gko::detail::GenericDenseCache& workspace) const;

    mpi::request apply_finalize(
        ptr_param<const LinOp> b, ptr_param<LinOp> x,
        std::shared_ptr<const gko::detail::Event>) const;

    mpi::request apply_finalize(
        ptr_param<const LinOp> b, ptr_param<LinOp> x,
        std::shared_ptr<const gko::detail::Event>,
        gko::detail::GenericDenseCache& workspace) const;

    std::shared_ptr<const gko::detail::Event> apply_prepare_batched(
        const std::vector<ptr_param<const LinOp>>& batch_b,
        gko::detail::GenericDenseCache& workspace) const;

    mpi::request apply_finalize_batched(
        const std::vector<ptr_param<const LinOp>>& batch_b,
        const std::vector<ptr_param<LinOp>>& batch_x,
        std::shared_ptr<const gko::detail::Event> ev,
        gko::detail::GenericDenseCache& workspace) const;

private:
    /**
     * @copydoc RowGatherer::create(std::shared_ptr<const
     *          Executor>, std::shared_ptr<const mpi::CollectiveCommunicator>,
     *          const index_map<LocalIndexType, GlobalIndexType>&)
     */
    template <typename GlobalIndexType>
    RowGatherer(std::shared_ptr<const Executor> exec,
                std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm,
                const index_map<LocalIndexType, GlobalIndexType>& imap);

    /**
     * @copydoc RowGatherer::create(std::shared_ptr<const
     *          Executor>, mpi::communicator)
     */
    RowGatherer(std::shared_ptr<const Executor> exec, mpi::communicator comm);

    /**
     * @copydoc RowGatherer::create(std::shared_ptr<const
     *          Executor>, std::shared_ptr<const mpi::CollectiveCommunicator>)
     */
    RowGatherer(
        std::shared_ptr<const Executor> exec,
        std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm_template);

    dim<2> size_;
    std::shared_ptr<const mpi::CollectiveCommunicator> coll_comm_;
    array<LocalIndexType> send_idxs_;
    mutable gko::detail::GenericDenseCache send_cache_;
};


}  // namespace distributed
}  // namespace experimental
}  // namespace gko

#endif
#endif  // GKO_PUBLIC_CORE_DISTRIBUTED_ROW_GATHERER_HPP_
