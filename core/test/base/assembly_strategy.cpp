// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include <ginkgo/core/base/assembly_strategy.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/coo.hpp>


namespace {


TEST(AssemblyStrategy, DefaultFlagsAreZero)
{
    using gko::experimental::assembly_strategy;

    auto s = assembly_strategy::none;

    ASSERT_EQ(static_cast<unsigned>(s), 0u);
    ASSERT_FALSE(gko::experimental::any(s));
}


TEST(AssemblyStrategy, BitwiseOrCombinesFlags)
{
    using gko::experimental::assembly_strategy;

    auto s = assembly_strategy::sum_duplicates |
             assembly_strategy::sort_row_major;

    ASSERT_TRUE(gko::experimental::any(s));
    ASSERT_TRUE(gko::experimental::any(
        s & assembly_strategy::sum_duplicates));
    ASSERT_TRUE(gko::experimental::any(
        s & assembly_strategy::sort_row_major));
    ASSERT_FALSE(gko::experimental::any(
        s & assembly_strategy::remove_zeros));
}


TEST(AssemblyStrategy, BitwiseAndIsolatesFlags)
{
    using gko::experimental::assembly_strategy;

    auto s = assembly_strategy::sum_duplicates |
             assembly_strategy::remove_zeros;

    ASSERT_TRUE(gko::experimental::any(
        s & assembly_strategy::sum_duplicates));
    ASSERT_TRUE(gko::experimental::any(
        s & assembly_strategy::remove_zeros));
    ASSERT_FALSE(gko::experimental::any(
        s & assembly_strategy::sort_row_major));
}


TEST(AssemblyStrategy, BitwiseNotClearsFlags)
{
    using gko::experimental::assembly_strategy;

    auto s = assembly_strategy::sum_duplicates |
             assembly_strategy::sort_row_major;
    auto cleared = s & ~assembly_strategy::sum_duplicates;

    ASSERT_FALSE(gko::experimental::any(
        cleared & assembly_strategy::sum_duplicates));
    ASSERT_TRUE(gko::experimental::any(
        cleared & assembly_strategy::sort_row_major));
}


TEST(AssemblyStrategy, CanonicalAssemblyCombinesAll)
{
    using gko::experimental::assembly_strategy;

    auto s = gko::experimental::canonical_assembly;

    ASSERT_TRUE(gko::experimental::any(
        s & assembly_strategy::sum_duplicates));
    ASSERT_TRUE(gko::experimental::any(
        s & assembly_strategy::sort_row_major));
    ASSERT_TRUE(gko::experimental::any(
        s & assembly_strategy::remove_zeros));
}


TEST(AssemblyStrategy, NoAssemblyEqualsNone)
{
    using gko::experimental::assembly_strategy;

    ASSERT_EQ(static_cast<unsigned>(gko::experimental::no_assembly),
              static_cast<unsigned>(assembly_strategy::none));
}


TEST(AssemblyStrategy, ApplyToMatrixDataSumDuplicates)
{
    using gko::experimental::apply_assembly_strategy;
    using gko::experimental::assembly_strategy;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 2.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));

    apply_assembly_strategy(data, assembly_strategy::sum_duplicates);

    ASSERT_EQ(data.nonzeros.size(), 2);
    EXPECT_EQ(data.nonzeros[0], nnz(0, 0, 3.0));
    EXPECT_EQ(data.nonzeros[1], nnz(1, 1, 3.0));
}


TEST(AssemblyStrategy, ApplyToMatrixDataSortRowMajor)
{
    using gko::experimental::apply_assembly_strategy;
    using gko::experimental::assembly_strategy;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(2, 2, 1.0));
    data.nonzeros.push_back(nnz(0, 1, 2.0));
    data.nonzeros.push_back(nnz(0, 0, 3.0));

    apply_assembly_strategy(data, assembly_strategy::sort_row_major);

    ASSERT_EQ(data.nonzeros.size(), 3);
    EXPECT_EQ(data.nonzeros[0], nnz(0, 0, 3.0));
    EXPECT_EQ(data.nonzeros[1], nnz(0, 1, 2.0));
    EXPECT_EQ(data.nonzeros[2], nnz(2, 2, 1.0));
}


TEST(AssemblyStrategy, ApplyToMatrixDataRemoveZeros)
{
    using gko::experimental::apply_assembly_strategy;
    using gko::experimental::assembly_strategy;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 1, 0.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));

    apply_assembly_strategy(data, assembly_strategy::remove_zeros);

    ASSERT_EQ(data.nonzeros.size(), 2);
    EXPECT_EQ(data.nonzeros[0], nnz(0, 0, 1.0));
    EXPECT_EQ(data.nonzeros[1], nnz(1, 1, 3.0));
}


TEST(AssemblyStrategy, ApplyToMatrixDataCanonicalAssembly)
{
    using gko::experimental::apply_assembly_strategy;
    using gko::experimental::assembly_strategy;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(2, 2, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 2.0));
    data.nonzeros.push_back(nnz(0, 1, 0.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));

    apply_assembly_strategy(data,
                            gko::experimental::canonical_assembly);

    ASSERT_EQ(data.nonzeros.size(), 3);
    EXPECT_EQ(data.nonzeros[0], nnz(0, 0, 3.0));
    EXPECT_EQ(data.nonzeros[1], nnz(1, 1, 3.0));
    EXPECT_EQ(data.nonzeros[2], nnz(2, 2, 1.0));
}


TEST(AssemblyStrategy, ApplyToMatrixDataNoneDoesNothing)
{
    using gko::experimental::apply_assembly_strategy;
    using gko::experimental::assembly_strategy;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(2, 2, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 2.0));
    data.nonzeros.push_back(nnz(0, 1, 0.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));
    auto orig_size = data.nonzeros.size();

    apply_assembly_strategy(data, assembly_strategy::none);

    ASSERT_EQ(data.nonzeros.size(), orig_size);
}


TEST(AssemblyStrategy, SumDuplicatesSkipsRedundantSort)
{
    using gko::experimental::apply_assembly_strategy;
    using gko::experimental::assembly_strategy;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 2.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));

    // sum_duplicates already sorts; verify combining with sort_row_major
    // still produces correct result.
    apply_assembly_strategy(
        data, assembly_strategy::sum_duplicates |
                  assembly_strategy::sort_row_major);

    ASSERT_EQ(data.nonzeros.size(), 2);
    EXPECT_EQ(data.nonzeros[0], nnz(0, 0, 3.0));
    EXPECT_EQ(data.nonzeros[1], nnz(1, 1, 3.0));
}


TEST(AssemblyStrategy, ConvertWithStrategyCooToCsr)
{
    using gko::experimental::convert_with_strategy;
    using gko::experimental::canonical_assembly;
    using gko::experimental::assembly_strategy;
    using Coo = gko::matrix::Coo<double, int>;
    using Csr = gko::matrix::Csr<double, int>;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    auto exec = gko::ReferenceExecutor::create();

    // Create a COO matrix with duplicates, unsorted entries and zeros
    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(2, 2, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 2.0));
    data.nonzeros.push_back(nnz(0, 1, 0.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));

    auto coo = Coo::create(exec);
    coo->read(data, assembly_strategy::none);

    // Convert to CSR with canonical assembly strategy
    auto csr = Csr::create(exec);
    convert_with_strategy(coo.get(), csr.get(), canonical_assembly);

    // The result should be deduplicated, sorted and zero-filtered
    ASSERT_EQ(csr->get_num_stored_elements(), 3);
    EXPECT_EQ(csr->get_const_col_idxs()[0], 0);
    EXPECT_EQ(csr->get_const_values()[0], 3.0);
    EXPECT_EQ(csr->get_const_col_idxs()[1], 1);
    EXPECT_EQ(csr->get_const_values()[1], 3.0);
    EXPECT_EQ(csr->get_const_col_idxs()[2], 2);
    EXPECT_EQ(csr->get_const_values()[2], 1.0);
}


TEST(AssemblyStrategy, ConvertWithStrategyUsesTargetStoredStrategy)
{
    using gko::experimental::convert_with_strategy;
    using gko::experimental::canonical_assembly;
    using gko::experimental::assembly_strategy;
    using Coo = gko::matrix::Coo<double, int>;
    using Csr = gko::matrix::Csr<double, int>;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    auto exec = gko::ReferenceExecutor::create();

    // Create a COO matrix with duplicates, unsorted entries and zeros
    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(2, 2, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 2.0));
    data.nonzeros.push_back(nnz(0, 1, 0.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));

    auto coo = Coo::create(exec);
    coo->read(data, assembly_strategy::none);

    // Set the target's strategy to canonical
    auto csr = Csr::create(exec);
    csr->set_assembly_strategy(canonical_assembly);

    // Convert using the target's stored strategy
    convert_with_strategy(coo.get(), csr.get());

    ASSERT_EQ(csr->get_num_stored_elements(), 3);
    EXPECT_EQ(csr->get_const_col_idxs()[0], 0);
    EXPECT_EQ(csr->get_const_values()[0], 3.0);
}


TEST(AssemblyStrategy, GetSetAssemblyStrategy)
{
    using gko::experimental::assembly_strategy;
    using gko::experimental::canonical_assembly;
    using Csr = gko::matrix::Csr<double, int>;

    auto exec = gko::ReferenceExecutor::create();
    auto csr = Csr::create(exec);

    // Default is none
    ASSERT_EQ(csr->get_assembly_strategy(), assembly_strategy::none);

    // Set and verify
    csr->set_assembly_strategy(canonical_assembly);
    ASSERT_EQ(csr->get_assembly_strategy(), canonical_assembly);
}


TEST(AssemblyStrategy, ConvertToUsesTargetStrategy)
{
    using gko::experimental::assembly_strategy;
    using gko::experimental::canonical_assembly;
    using Coo = gko::matrix::Coo<double, int>;
    using Csr = gko::matrix::Csr<double, int>;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    auto exec = gko::ReferenceExecutor::create();

    // Create a COO with duplicates, unsorted, zeros
    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(2, 2, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 2.0));
    data.nonzeros.push_back(nnz(0, 1, 0.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));

    auto coo = Coo::create(exec);
    coo->read(data, assembly_strategy::none);

    // Set target's strategy to canonical
    auto csr = Csr::create(exec);
    csr->set_assembly_strategy(canonical_assembly);

    // convert_to should use target's stored strategy
    coo->convert_to(csr.get());

    ASSERT_EQ(csr->get_num_stored_elements(), 3);
    EXPECT_EQ(csr->get_const_col_idxs()[0], 0);
    EXPECT_EQ(csr->get_const_values()[0], 3.0);
}


TEST(AssemblyStrategy, MoveToUsesTargetStrategy)
{
    using gko::experimental::assembly_strategy;
    using gko::experimental::canonical_assembly;
    using Coo = gko::matrix::Coo<double, int>;
    using Csr = gko::matrix::Csr<double, int>;
    using mat_data = gko::matrix_data<double, int>;
    using nnz = mat_data::nonzero_type;

    auto exec = gko::ReferenceExecutor::create();

    mat_data data(gko::dim<2>{3, 3});
    data.nonzeros.push_back(nnz(2, 2, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 1.0));
    data.nonzeros.push_back(nnz(0, 0, 2.0));
    data.nonzeros.push_back(nnz(0, 1, 0.0));
    data.nonzeros.push_back(nnz(1, 1, 3.0));

    auto coo = Coo::create(exec);
    coo->read(data, assembly_strategy::none);

    auto csr = Csr::create(exec);
    csr->set_assembly_strategy(canonical_assembly);

    // move_to should use target's stored strategy
    coo->move_to(csr.get());

    ASSERT_EQ(csr->get_num_stored_elements(), 3);
    EXPECT_EQ(csr->get_const_col_idxs()[0], 0);
    EXPECT_EQ(csr->get_const_values()[0], 3.0);
}


}  // namespace
