set(gko_test_resource_args "RESOURCE_LOCAL_CORES;RESOURCE_TYPE")
set(gko_test_single_args "MPI_SIZE;EXECUTABLE_NAME;${gko_test_resource_args}")
set(gko_test_multi_args
    "DISABLE_EXECUTORS;ADDITIONAL_LIBRARIES;ADDITIONAL_INCLUDES;LABELS"
)
set(gko_test_option_args "NO_RESOURCES;NO_GTEST_MAIN")

include(${CMAKE_CURRENT_LIST_DIR}/create_test.cmake)

set(GKO_TEST_LOG_DIR "${CMAKE_BINARY_DIR}/Testing/Temporary"
    CACHE PATH "Directory for test failure logs")

function(gko_test_set_failure_log test_name test_target_name)
    set(log_file "${GKO_TEST_LOG_DIR}/${test_name}.log")
    set_tests_properties(
        ${test_name}
        PROPERTIES
            ENVIRONMENT "GTEST_OUTPUT=xml:${log_file}.xml"
    )
endfunction()

function(gko_test_core test_name)
    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    add_executable(${test_target_name} ${test_name}.cpp)
    target_link_libraries(${test_target_name})
    ginkgo_set_test_target_properties(${test_target_name} "_cpu" ${ARGN})

    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_core
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    set(test_binary_name ${test_name})
    if(test_core_EXECUTABLE_NAME)
        set(test_binary_name ${test_core_EXECUTABLE_NAME})
    endif()
    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_binary_name}")

    set_target_properties(
        ${test_target_name}
        PROPERTIES OUTPUT_NAME ${test_binary_name}
    )
    add_test(
        NAME ${full_test_name}
        COMMAND ${test_target_name}
        WORKING_DIRECTORY "$<TARGET_FILE_DIR:ginkgo>"
    )

    ginkgo_add_resource_requirement(${full_test_name} ${ARGN})

    set(core_labels "core;${test_core_LABELS}")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "${core_labels}"
    )

    gko_test_set_failure_log(${full_test_name} ${test_target_name})
endfunction()

function(gko_test_reference test_name)
    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    add_executable(${test_target_name} ${test_name}.cpp)
    target_link_libraries(${test_target_name})
    ginkgo_set_test_target_properties(${test_target_name} "_cpu" ${ARGN})

    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_ref
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    set(test_binary_name ${test_name})
    if(test_ref_EXECUTABLE_NAME)
        set(test_binary_name ${test_ref_EXECUTABLE_NAME})
    endif()
    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_binary_name}")

    set_target_properties(
        ${test_target_name}
        PROPERTIES OUTPUT_NAME ${test_binary_name}
    )
    add_test(
        NAME ${full_test_name}
        COMMAND ${test_target_name}
        WORKING_DIRECTORY "$<TARGET_FILE_DIR:ginkgo>"
    )

    ginkgo_add_resource_requirement(${full_test_name} ${ARGN})

    set(ref_labels "reference;${test_ref_LABELS}")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "${ref_labels}"
    )

    gko_test_set_failure_log(${full_test_name} ${test_target_name})
endfunction()

function(gko_test_device test_name)
    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_device
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    set(added_labels "")
    if(GINKGO_BUILD_OMP AND NOT ("omp" IN_LIST test_device_DISABLE_EXECUTORS))
        ginkgo_create_common_test_internal(
            ${test_name}
            OmpExecutor
            omp
            ${ARGN}
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_omp")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "device;omp;${test_device_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_omp)
        list(APPEND added_labels "omp")
    endif()
    if(GINKGO_BUILD_HIP AND NOT ("hip" IN_LIST test_device_DISABLE_EXECUTORS))
        ginkgo_create_common_test_internal(
            ${test_name}
            HipExecutor
            hip
            ${ARGN}
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_hip")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "device;hip;${test_device_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_hip)
        list(APPEND added_labels "hip")
    endif()
    if(GINKGO_BUILD_CUDA AND NOT ("cuda" IN_LIST test_device_DISABLE_EXECUTORS))
        ginkgo_create_common_test_internal(
            ${test_name}
            CudaExecutor
            cuda
            ${ARGN}
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_cuda")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "device;cuda;${test_device_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_cuda)
        list(APPEND added_labels "cuda")
    endif()
    if(GINKGO_BUILD_SYCL AND NOT ("dpcpp" IN_LIST test_device_DISABLE_EXECUTORS))
        ginkgo_create_common_test_internal(
            ${test_name}
            DpcppExecutor
            dpcpp
            ${ARGN}
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_dpcpp")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "device;dpcpp;${test_device_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_dpcpp)
        list(APPEND added_labels "dpcpp")
    endif()
endfunction()

function(gko_test_device_common test_name)
    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_device
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    set(GKO_PREPROCESSOR_FILENAME_HELPER
        "*/\n#line 5 \"${CMAKE_CURRENT_SOURCE_DIR}/${test_name}.cpp\"\n/*"
    )

    if(
        GINKGO_BUILD_SYCL
        AND NOT ("dpcpp" IN_LIST test_device_DISABLE_EXECUTORS)
    )
        ginkgo_create_common_test_internal(
            ${test_name}
            DpcppExecutor
            dpcpp
            ${ARGN}
        )
        target_compile_options(
            ${test_target_name}_dpcpp
            PRIVATE ${GINKGO_DPCPP_FLAGS}
        )
        configure_file(${test_name}.cpp ${test_name}.dp.cpp @ONLY)
        gko_add_sycl_to_target(
            TARGET ${test_target_name}_dpcpp
            SOURCES ${test_name}.dp.cpp
        )
        target_link_options(
            ${test_target_name}_dpcpp
            PRIVATE -fsycl-device-lib=all -fsycl-device-code-split=per_kernel
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_dpcpp")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "device;dpcpp;${test_device_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_dpcpp)
    endif()
    if(
        GINKGO_BUILD_OMP
        AND NOT ("omp" IN_LIST test_device_DISABLE_EXECUTORS)
    )
        ginkgo_create_common_test_internal(${test_name} OmpExecutor omp ${ARGN})
        target_link_libraries(${test_target_name}_omp PUBLIC OpenMP::OpenMP_CXX)
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_omp")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "device;omp;${test_device_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_omp)
    endif()
    if(
        GINKGO_BUILD_CUDA
        AND NOT ("cuda" IN_LIST test_device_DISABLE_EXECUTORS)
    )
        configure_file(${test_name}.cpp ${test_name}.cu @ONLY)
        ginkgo_create_cuda_test_internal(
            ${test_name}_cuda
            ${CMAKE_CURRENT_BINARY_DIR}/${test_name}.cu
            ${test_target_name}_cuda
            ${ARGN}
        )
        target_compile_definitions(
            ${test_target_name}_cuda
            PRIVATE EXEC_TYPE=CudaExecutor GKO_DEVICE_NAMESPACE=cuda
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_cuda")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "device;cuda;${test_device_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_cuda)
    endif()
    if(
        GINKGO_BUILD_HIP
        AND NOT ("hip" IN_LIST test_device_DISABLE_EXECUTORS)
    )
        configure_file(${test_name}.cpp ${test_name}.hip.cpp @ONLY)
        ginkgo_create_hip_test_internal(
            ${test_name}_hip
            ${CMAKE_CURRENT_BINARY_DIR}/${test_name}.hip.cpp
            ${test_target_name}_hip
            ${ARGN}
        )
        target_compile_definitions(
            ${test_target_name}_hip
            PRIVATE EXEC_TYPE=HipExecutor GKO_DEVICE_NAMESPACE=hip
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_hip")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "device;hip;${test_device_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_hip)
    endif()
endfunction()

function(gko_test_mpi test_name)
    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_mpi
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    if(NOT test_mpi_MPI_SIZE)
        set(test_mpi_MPI_SIZE 1)
    endif()

    if(test_mpi_MPI_SIZE GREATER MPIEXEC_MAX_NUMPROCS)
        message(
            WARNING
            "Disabling MPI test: ${test_name}. Only ${MPIEXEC_MAX_NUMPROCS} "
            "MPI processes available but ${test_mpi_MPI_SIZE} processes required."
        )
        return()
    endif()

    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    add_executable(${test_target_name} ${test_name}.cpp)
    target_link_libraries(${test_target_name})
    ginkgo_set_test_target_properties(${test_target_name} "_cpu" ${ARGN})

    set(test_binary_name ${test_name})
    if(test_mpi_EXECUTABLE_NAME)
        set(test_binary_name ${test_mpi_EXECUTABLE_NAME})
    endif()
    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_binary_name}")

    set_target_properties(
        ${test_target_name}
        PROPERTIES OUTPUT_NAME ${test_binary_name}
    )
    add_test(
        NAME ${full_test_name}
        COMMAND
            ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
            ${test_mpi_MPI_SIZE} "$<TARGET_FILE:${test_target_name}>"
        WORKING_DIRECTORY "$<TARGET_FILE_DIR:ginkgo>"
    )

    ginkgo_add_resource_requirement(${full_test_name} ${ARGN})

    set(mpi_labels "mpi;distributed;${test_mpi_LABELS}")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "${mpi_labels}"
    )

    gko_test_set_failure_log(${full_test_name} ${test_target_name})
endfunction()

function(gko_test_mpi_common test_name)
    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_mpi
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    if(NOT test_mpi_MPI_SIZE)
        set(test_mpi_MPI_SIZE 1)
    endif()

    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})

    if(
        GINKGO_BUILD_OMP
        AND NOT ("omp" IN_LIST test_mpi_DISABLE_EXECUTORS)
    )
        ginkgo_create_common_test_internal(
            ${test_name}
            OmpExecutor
            omp
            ${ARGN}
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_omp")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "mpi;device;omp;distributed;${test_mpi_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_omp)
    endif()
    if(
        GINKGO_BUILD_HIP
        AND NOT ("hip" IN_LIST test_mpi_DISABLE_EXECUTORS)
    )
        ginkgo_create_common_test_internal(
            ${test_name}
            HipExecutor
            hip
            ${ARGN}
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_hip")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "mpi;device;hip;distributed;${test_mpi_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_hip)
    endif()
    if(
        GINKGO_BUILD_CUDA
        AND NOT ("cuda" IN_LIST test_mpi_DISABLE_EXECUTORS)
    )
        ginkgo_create_common_test_internal(
            ${test_name}
            CudaExecutor
            cuda
            ${ARGN}
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_cuda")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "mpi;device;cuda;distributed;${test_mpi_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_cuda)
    endif()
    if(
        GINKGO_BUILD_SYCL
        AND NOT ("dpcpp" IN_LIST test_mpi_DISABLE_EXECUTORS)
    )
        ginkgo_create_common_test_internal(
            ${test_name}
            DpcppExecutor
            dpcpp
            ${ARGN}
        )
        file(
            RELATIVE_PATH
            REL_BINARY_DIR
            ${PROJECT_BINARY_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        set(full_test_name "${REL_BINARY_DIR}/${test_name}_dpcpp")
        set_tests_properties(
            ${full_test_name}
            PROPERTIES LABELS "mpi;device;dpcpp;distributed;${test_mpi_LABELS}"
        )
        gko_test_set_failure_log(${full_test_name} ${test_target_name}_dpcpp)
    endif()

    ginkgo_create_common_test_internal(
        ${test_name}
        ReferenceExecutor
        reference
        REFERENCE
        ${ARGN}
    )
    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_name}_reference")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "mpi;reference;distributed;${test_mpi_LABELS}"
    )
    gko_test_set_failure_log(${full_test_name} ${test_target_name}_reference)
endfunction()

function(gko_test_device_and_reference test_name)
    gko_test_device(${test_name} ${ARGN})

    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_dr
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    set(test_target_name ${test_target_name}_reference)
    add_executable(${test_target_name} ${test_name}.cpp)

    target_compile_definitions(
        ${test_target_name}
        PRIVATE
            EXEC_TYPE=ReferenceExecutor
            GKO_COMPILING_REFERENCE
            GKO_DEVICE_NAMESPACE=reference
    )

    ginkgo_set_test_target_properties(${test_target_name} "_reference" ${ARGN})

    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_name}_reference")
    set_target_properties(
        ${test_target_name}
        PROPERTIES OUTPUT_NAME ${test_name}_reference
    )
    add_test(
        NAME ${full_test_name}
        COMMAND ${test_target_name}
        WORKING_DIRECTORY "$<TARGET_FILE_DIR:ginkgo>"
    )

    set(ref_labels "reference;${test_dr_LABELS}")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "${ref_labels}"
    )

    gko_test_set_failure_log(${full_test_name} ${test_target_name})
endfunction()

function(gko_test_cuda test_name)
    ginkgo_create_cuda_test(${test_name} ${ARGN})

    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_cuda
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_name}")
    set(existing_labels "")
    get_property(
        existing_labels
        TEST ${full_test_name}
        PROPERTY LABELS
    )
    set(cuda_labels "device;cuda;${test_cuda_LABELS};${existing_labels}")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "${cuda_labels}"
    )

    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    gko_test_set_failure_log(${full_test_name} ${test_target_name})
endfunction()

function(gko_test_hip test_name)
    ginkgo_create_hip_test(${test_name} ${ARGN})

    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_hip
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_name}")
    set(existing_labels "")
    get_property(
        existing_labels
        TEST ${full_test_name}
        PROPERTY LABELS
    )
    set(hip_labels "device;hip;${test_hip_LABELS};${existing_labels}")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "${hip_labels}"
    )

    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    gko_test_set_failure_log(${full_test_name} ${test_target_name})
endfunction()

function(gko_test_omp test_name)
    ginkgo_create_omp_test(${test_name} ${ARGN})

    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_omp
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_name}")
    set(existing_labels "")
    get_property(
        existing_labels
        TEST ${full_test_name}
        PROPERTY LABELS
    )
    set(omp_labels "device;omp;${test_omp_LABELS};${existing_labels}")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "${omp_labels}"
    )

    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    gko_test_set_failure_log(${full_test_name} ${test_target_name})
endfunction()

function(gko_test_dpcpp test_name)
    ginkgo_create_dpcpp_test(${test_name} ${ARGN})

    cmake_parse_arguments(
        PARSE_ARGV
        1
        test_dpcpp
        "${gko_test_option_args}"
        "${gko_test_single_args}"
        "${gko_test_multi_args}"
    )

    file(
        RELATIVE_PATH
        REL_BINARY_DIR
        ${PROJECT_BINARY_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    set(full_test_name "${REL_BINARY_DIR}/${test_name}")
    set(existing_labels "")
    get_property(
        existing_labels
        TEST ${full_test_name}
        PROPERTY LABELS
    )
    set(dpcpp_labels "device;dpcpp;${test_dpcpp_LABELS};${existing_labels}")
    set_tests_properties(
        ${full_test_name}
        PROPERTIES LABELS "${dpcpp_labels}"
    )

    ginkgo_build_test_name(${test_name} test_target_name ${ARGN})
    gko_test_set_failure_log(${full_test_name} ${test_target_name})
endfunction()

function(gko_print_test_summary)
    message(STATUS "")
    message(STATUS "=== Ginkgo Test Configuration Summary ===")
    message(STATUS "Test categories:")
    message(STATUS "  - core:                   gko_test_core()")
    message(STATUS "  - reference:              gko_test_reference()")
    message(STATUS "  - device:                 gko_test_device() / gko_test_device_common()")
    message(STATUS "  - device + reference:     gko_test_device_and_reference()")
    message(STATUS "  - device backend:         gko_test_cuda() / gko_test_hip()")
    message(STATUS "                            gko_test_omp() / gko_test_dpcpp()")
    message(STATUS "  - mpi:                    gko_test_mpi() / gko_test_mpi_common()")
    message(STATUS "")
    message(STATUS "Filter tests with:")
    message(STATUS "  ctest -L core       # Run only core tests")
    message(STATUS "  ctest -L reference  # Run only reference tests")
    message(STATUS "  ctest -L device     # Run only device tests")
    message(STATUS "  ctest -L mpi        # Run only MPI tests")
    message(STATUS "  ctest -L cuda       # Run only CUDA tests")
    message(STATUS "  ctest -L distributed # Run only distributed/MPI tests")
    message(STATUS "")
    message(STATUS "Failure logs: ${GKO_TEST_LOG_DIR}")
    message(STATUS "=========================================")
    message(STATUS "")
endfunction()
