gko_test_hip(hip_executor)
gko_test_hip(index_set RESOURCE_TYPE hipgpu)
if(GINKGO_HAVE_HWLOC)
    find_package(NUMA)
    if(NUMA_FOUND)
        gko_test_hip(
            hip_executor_topology
            ADDITIONAL_LIBRARIES
            NUMA::NUMA
        )
    else()
        message(STATUS "NUMA not found, disabling HWLOC test.")
    endif()
endif()
gko_test_hip(kernel_launch)
gko_test_hip(lin_op RESOURCE_TYPE hipgpu)
gko_test_hip(math)
gko_test_hip(memory EXECUTABLE_NAME memory_test RESOURCE_TYPE hipgpu)
set(additional_libs)
if(hipfft_FOUND)
    set(additional_libs hip::hipfft)
endif()
gko_test_hip(
    exception_helpers
    ADDITIONAL_LIBRARIES
    roc::hipblas
    roc::hipsparse
    hip::hiprand
    roc::rocrand
    ${additional_libs}
)
gko_test_hip(scoped_device_id)
