gko_test_mpi_common(assembly MPI_SIZE 3 LABELS distributed)
gko_test_mpi_common(matrix MPI_SIZE 3 LABELS distributed)
gko_test_mpi_common(
    partition_helpers
    MPI_SIZE
    3
    LABELS
    distributed
)
gko_test_mpi_common(vector MPI_SIZE 3 LABELS distributed)
gko_test_mpi_common(
    row_gatherer
    MPI_SIZE
    6
    LABELS
    distributed
    RESOURCE_LOCAL_CORES
    2
)
