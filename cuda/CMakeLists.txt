
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

include(${PROJECT_SOURCE_DIR}/cmake/template_instantiation.cmake)
add_instantiation_files(
    ${PROJECT_SOURCE_DIR}/common/cuda_hip
    matrix/csr_kernels.instantiate.cpp
    CSR_INSTANTIATE
)
add_instantiation_files(
    ${PROJECT_SOURCE_DIR}/common/cuda_hip
    matrix/fbcsr_kernels.instantiate.cpp
    FBCSR_INSTANTIATE
)
add_instantiation_files(
    ${PROJECT_SOURCE_DIR}/common/cuda_hip
    solver/batch_bicgstab_launch.instantiate.cpp
    BATCH_BICGSTAB_INSTANTIATE1
)
add_instantiation_files(
    ${PROJECT_SOURCE_DIR}/cuda
    solver/batch_bicgstab_launch.instantiate.cu
    BATCH_BICGSTAB_INSTANTIATE2
)
add_instantiation_files(
    ${PROJECT_SOURCE_DIR}/common/cuda_hip
    solver/batch_cg_launch.instantiate.cpp
    BATCH_CG_INSTANTIATE1
)
add_instantiation_files(
    ${PROJECT_SOURCE_DIR}/cuda
    solver/batch_cg_launch.instantiate.cu
    BATCH_CG_INSTANTIATE2
)
list(
    APPEND
    GKO_UNIFIED_COMMON_SOURCES
    ${PROJECT_SOURCE_DIR}/common/unified/matrix/dense_kernels.instantiate.cpp
)

set(GKO_CUDA_SOURCES
    ${BATCH_BICGSTAB_INSTANTIATE1}
    ${BATCH_BICGSTAB_INSTANTIATE2}
    ${BATCH_CG_INSTANTIATE1}
    ${BATCH_CG_INSTANTIATE2}
    ${CSR_INSTANTIATE}
    ${FBCSR_INSTANTIATE}
    ${GKO_CUDA_HIP_COMMON_SOURCES}
    ${GKO_UNIFIED_COMMON_SOURCES}
    base/device.cpp
    base/event_kernels.cpp
    base/exception.cpp
    base/executor.cpp
    base/memory.cpp
    base/nvtx.cpp
    base/scoped_device_id.cpp
    base/stream.cpp
    base/timer.cpp
    base/version.cpp
    matrix/fft_kernels.cu
    preconditioner/batch_jacobi_kernels.cu
    solver/batch_bicgstab_kernels.cu
    solver/batch_cg_kernels.cu
    solver/lower_trs_kernels.cu
    solver/upper_trs_kernels.cu
)

if(GINKGO_JACOBI_FULL_OPTIMIZATIONS)
    set(GKO_CUDA_JACOBI_BLOCK_SIZES)
    foreach(blocksize RANGE 1 32)
        list(APPEND GKO_CUDA_JACOBI_BLOCK_SIZES ${blocksize})
    endforeach()
else()
    set(GKO_CUDA_JACOBI_BLOCK_SIZES
        1 2 4 8 13 16 32
    )
endif()
jacobi_generated_files(GKO_CUDA_JACOBI_SOURCES "${GKO_CUDA_JACOBI_BLOCK_SIZES}")
foreach(
    source_file
    IN
    LISTS
        GKO_UNIFIED_COMMON_SOURCES
        GKO_CUDA_HIP_COMMON_SOURCES
        GKO_CUDA_JACOBI_SOURCES
        CSR_INSTANTIATE
        FBCSR_INSTANTIATE
        BATCH_BICGSTAB_INSTANTIATE1
        BATCH_BICGSTAB_INSTANTIATE2
        BATCH_CG_INSTANTIATE1
        BATCH_CG_INSTANTIATE2
)
    set_source_files_properties(${source_file} PROPERTIES LANGUAGE CUDA)
endforeach(source_file)
list(APPEND GKO_CUDA_SOURCES ${GKO_CUDA_JACOBI_SOURCES})

string(
    REPLACE
    ";"
    ","
    GKO_JACOBI_BLOCK_SIZES_CODE
    "${GKO_CUDA_JACOBI_BLOCK_SIZES}"
)
configure_file(
    ${Ginkgo_SOURCE_DIR}/common/cuda_hip/preconditioner/jacobi_common.hpp.in
    common/cuda_hip/preconditioner/jacobi_common.hpp
)

set(GKO_CUDA_COMPILE_OPTIONS "")
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    list(APPEND GKO_CUDA_COMPILE_OPTIONS
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    )
    if(MSVC)
        list(APPEND GKO_CUDA_COMPILE_OPTIONS
            $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
        )
    else()
        list(APPEND GKO_CUDA_COMPILE_OPTIONS
            $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
        )
    endif()
endif()

set(GKO_CUDA_COMPILE_DEFINITIONS "")
if(GINKGO_CUDA_CUSTOM_THRUST_NAMESPACE)
    list(APPEND GKO_CUDA_COMPILE_DEFINITIONS
        THRUST_CUB_WRAPPED_NAMESPACE=gko
    )
endif()

set(GKO_CUDA_PRIVATE_LIBRARIES
    CUDA::cudart
    CUDA::cublas
    CUDA::cusparse
    CUDA::curand
    CUDA::cufft
    nvtx::nvtx
)
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13)
    list(APPEND GKO_CUDA_PRIVATE_LIBRARIES Thrust)
endif()

ginkgo_setup_backend_target(
    cuda
    SOURCES ${GKO_CUDA_SOURCES}
    COMPILE_OPTIONS ${GKO_CUDA_COMPILE_OPTIONS}
    COMPILE_DEFINITIONS ${GKO_CUDA_COMPILE_DEFINITIONS}
    INCLUDE_DIRECTORIES ${CMAKE_CURRENT_BINARY_DIR}
    PRIVATE_LINK_LIBRARIES ${GKO_CUDA_PRIVATE_LIBRARIES}
)

if(GINKGO_CHECK_CIRCULAR_DEPS)
    set(check_header_def "GKO_COMPILING_CUDA;GKO_DEVICE_NAMESPACE=cuda")
    if(GINKGO_CUDA_CUSTOM_THRUST_NAMESPACE)
        set(check_header_def
            "${check_header_def};THRUST_CUB_WRAPPED_NAMESPACE=gko"
        )
    endif()
    ginkgo_check_headers(ginkgo_cuda "${check_header_def}")
endif()

if(GINKGO_BUILD_TESTS)
    add_subdirectory(test)
endif()
