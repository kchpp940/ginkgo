gko_test_cuda(array EXECUTABLE_NAME array_test RESOURCE_TYPE cudagpu)
gko_test_cuda(cuda_executor)
gko_test_cuda(index_set RESOURCE_TYPE cudagpu)
if(GINKGO_HAVE_HWLOC)
    find_package(NUMA)
    if(NUMA_FOUND)
        gko_test_cuda(
            cuda_executor_topology
            ADDITIONAL_LIBRARIES
            NUMA::NUMA
        )
    else()
        message(STATUS "NUMA not found, disabling HWLOC test.")
    endif()
endif()
gko_test_cuda(exception_helpers)
gko_test_cuda(kernel_launch)
gko_test_cuda(lin_op RESOURCE_TYPE cudagpu)
gko_test_cuda(math)
gko_test_cuda(memory EXECUTABLE_NAME memory_test RESOURCE_TYPE cudagpu)
gko_test_cuda(scoped_device_id)
