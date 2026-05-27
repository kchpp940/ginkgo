gko_test_mpi(helpers MPI_SIZE 1 LABELS distributed)
gko_test_mpi(matrix MPI_SIZE 1 LABELS distributed)
gko_test_mpi(collective_communicator MPI_SIZE 6 LABELS distributed)
gko_test_mpi(row_gatherer MPI_SIZE 6 LABELS distributed)
gko_test_mpi(vector_cache MPI_SIZE 3 LABELS distributed)

add_subdirectory(preconditioner)
add_subdirectory(solver)
