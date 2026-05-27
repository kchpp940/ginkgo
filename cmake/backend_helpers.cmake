
set_property(GLOBAL PROPERTY GINKGO_BACKENDS_LIST "")
set(GINKGO_BACKENDS "" CACHE INTERNAL "")
set(GINKGO_BACKEND_ENABLED_REFERENCE OFF CACHE INTERNAL "")
set(GINKGO_BACKEND_ENABLED_OMP OFF CACHE INTERNAL "")
set(GINKGO_BACKEND_ENABLED_CUDA OFF CACHE INTERNAL "")
set(GINKGO_BACKEND_ENABLED_HIP OFF CACHE INTERNAL "")
set(GINKGO_BACKEND_ENABLED_DPCPP OFF CACHE INTERNAL "")

function(ginkgo_add_object_library name)
    add_library(${name} OBJECT ${ARGN})
    ginkgo_compile_features(${name})
    ginkgo_default_includes(${name})
    target_include_directories(${name} PUBLIC ${Ginkgo_SOURCE_DIR})
    set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

function(ginkgo_add_device_library name)
    add_library(${name} ${ARGN})
    ginkgo_compile_features(${name})
    ginkgo_default_includes(${name})
    if(GINKGO_HAVE_HWLOC)
        target_link_libraries(${name} PUBLIC hwloc)
    endif()
    set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

function(ginkgo_register_backend backend_name)
    set(options REQUIRES_DEVICE_OBJECT)
    set(one_value_args
        OPTION_NAME
        NAMESPACE
        COMPILE_DEF
        DEVICE_OBJECT_TARGET
        DEVICE_SOURCE
        DEVICE_COMPILE_DEF
    )
    set(multi_value_args
        DEPENDENCIES
        CROSS_DEPENDENCIES
        STUB_DEPENDENCIES
    )
    cmake_parse_arguments(
        GKO_BACKEND
        "${options}"
        "${one_value_args}"
        "${multi_value_args}"
        ${ARGN}
    )

    set(GINKGO_BACKENDS "${GINKGO_BACKENDS};${backend_name}" CACHE INTERNAL "")
    set_property(GLOBAL APPEND PROPERTY GINKGO_BACKENDS_LIST "${backend_name}")

    string(TOUPPER "${backend_name}" backend_upper)
    set(GINKGO_BACKEND_${backend_upper}_OPTION "${GKO_BACKEND_OPTION_NAME}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_NAMESPACE "${GKO_BACKEND_NAMESPACE}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_COMPILE_DEF "${GKO_BACKEND_COMPILE_DEF}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_DEVICE_OBJECT "${GKO_BACKEND_DEVICE_OBJECT_TARGET}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_DEVICE_SOURCE "${GKO_BACKEND_DEVICE_SOURCE}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_DEVICE_COMPILE_DEF "${GKO_BACKEND_DEVICE_COMPILE_DEF}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_DEPENDENCIES "${GKO_BACKEND_DEPENDENCIES}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_CROSS_DEPENDENCIES "${GKO_BACKEND_CROSS_DEPENDENCIES}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_STUB_DEPENDENCIES "${GKO_BACKEND_STUB_DEPENDENCIES}" CACHE INTERNAL "")
    set(GINKGO_BACKEND_${backend_upper}_REQUIRES_DEVICE_OBJECT "${GKO_BACKEND_REQUIRES_DEVICE_OBJECT}" CACHE INTERNAL "")

    if(${GKO_BACKEND_OPTION_NAME})
        set(GINKGO_BACKEND_ENABLED_${backend_upper} ON CACHE INTERNAL "")
    endif()
endfunction()

function(ginkgo_get_backend_var backend_name var_name output_var)
    string(TOUPPER "${backend_name}" backend_upper)
    set(${output_var} "${GINKGO_BACKEND_${backend_upper}_${var_name}}" PARENT_SCOPE)
endfunction()

function(ginkgo_backend_is_enabled backend_name output_var)
    string(TOUPPER "${backend_name}" backend_upper)
    set(${output_var} "${GINKGO_BACKEND_ENABLED_${backend_upper}}" PARENT_SCOPE)
endfunction()

function(ginkgo_backend_target_name backend_name output_var)
    set(${output_var} "ginkgo_${backend_name}" PARENT_SCOPE)
endfunction()

function(ginkgo_setup_backend_target backend_name)
    set(options SKIP_DEFAULT_INCLUDES SKIP_INSTALL)
    set(one_value_args TARGET_VAR)
    set(multi_value_args
        SOURCES
        PUBLIC_LINK_LIBRARIES
        PRIVATE_LINK_LIBRARIES
        COMPILE_DEFINITIONS
        COMPILE_OPTIONS
        INCLUDE_DIRECTORIES
    )
    cmake_parse_arguments(
        GKO_SETUP
        "${options}"
        "${one_value_args}"
        "${multi_value_args}"
        ${ARGN}
    )

    string(TOUPPER "${backend_name}" backend_upper)
    ginkgo_backend_target_name("${backend_name}" target_name)
    ginkgo_get_backend_var("${backend_name}" "DEVICE_OBJECT" device_object)
    ginkgo_get_backend_var("${backend_name}" "COMPILE_DEF" compile_def)
    ginkgo_get_backend_var("${backend_name}" "NAMESPACE" ns)
    ginkgo_get_backend_var("${backend_name}" "DEPENDENCIES" deps)
    ginkgo_get_backend_var("${backend_name}" "CROSS_DEPENDENCIES" cross_deps)

    if(device_object)
        add_library(${target_name} $<TARGET_OBJECTS:${device_object}> "")
    else()
        add_library(${target_name} "")
    endif()

    if(GKO_SETUP_SOURCES)
        target_sources(${target_name} PRIVATE ${GKO_SETUP_SOURCES})
    endif()

    target_compile_definitions(
        ${target_name}
        PRIVATE ${compile_def} GKO_DEVICE_NAMESPACE=${ns}
    )

    if(GKO_SETUP_COMPILE_DEFINITIONS)
        target_compile_definitions(${target_name} PRIVATE ${GKO_SETUP_COMPILE_DEFINITIONS})
    endif()

    if(GKO_SETUP_COMPILE_OPTIONS)
        target_compile_options(${target_name} PRIVATE ${GKO_SETUP_COMPILE_OPTIONS})
    endif()

    if(GKO_SETUP_INCLUDE_DIRECTORIES)
        target_include_directories(${target_name} PRIVATE ${GKO_SETUP_INCLUDE_DIRECTORIES})
    endif()

    target_link_libraries(${target_name} PUBLIC ${deps})

    if(GKO_SETUP_PUBLIC_LINK_LIBRARIES)
        target_link_libraries(${target_name} PUBLIC ${GKO_SETUP_PUBLIC_LINK_LIBRARIES})
    endif()

    if(GKO_SETUP_PRIVATE_LINK_LIBRARIES)
        target_link_libraries(${target_name} PRIVATE ${GKO_SETUP_PRIVATE_LINK_LIBRARIES})
    endif()

    if(cross_deps)
        foreach(dep ${cross_deps})
            target_link_libraries(${target_name} PRIVATE ${dep})
        endforeach()
    endif()

    ginkgo_compile_features(${target_name})

    if(NOT GKO_SETUP_SKIP_DEFAULT_INCLUDES)
        ginkgo_default_includes(${target_name})
    endif()

    if(NOT GKO_SETUP_SKIP_INSTALL)
        ginkgo_install_library(${target_name})
    endif()

    if(GKO_SETUP_TARGET_VAR)
        set(${GKO_SETUP_TARGET_VAR} "${target_name}" PARENT_SCOPE)
    endif()
endfunction()

function(ginkgo_create_backend_stub backend_name)
    ginkgo_backend_target_name("${backend_name}" target_name)
    ginkgo_get_backend_var("${backend_name}" "DEVICE_OBJECT" device_object)
    ginkgo_get_backend_var("${backend_name}" "DEPENDENCIES" deps)
    ginkgo_get_backend_var("${backend_name}" "STUB_DEPENDENCIES" stub_deps)

    string(TOLOWER "${backend_name}" backend_lower)
    set(stub_source "${CMAKE_CURRENT_SOURCE_DIR}/${backend_lower}_hooks.cpp")

    if(NOT EXISTS "${stub_source}")
        set(stub_source "${Ginkgo_SOURCE_DIR}/core/device_hooks/${backend_lower}_hooks.cpp")
    endif()

    add_library(${target_name} $<TARGET_OBJECTS:${device_object}> "${stub_source}")
    target_link_libraries(${target_name} PUBLIC ${deps})

    if(stub_deps)
        foreach(dep ${stub_deps})
            target_link_libraries(${target_name} PRIVATE ${dep})
        endforeach()
    endif()

    ginkgo_compile_features(${target_name})
    ginkgo_default_includes(${target_name})
    ginkgo_install_library(${target_name})
endfunction()

function(ginkgo_add_backend_headers_check backend_name)
    ginkgo_backend_target_name("${backend_name}" target_name)
    ginkgo_get_backend_var("${backend_name}" "COMPILE_DEF" compile_def)
    ginkgo_get_backend_var("${backend_name}" "NAMESPACE" ns)

    if(GINKGO_CHECK_CIRCULAR_DEPS)
        ginkgo_check_headers(
            ${target_name}
            "${compile_def};GKO_DEVICE_NAMESPACE=${ns}"
        )
    endif()
endfunction()

function(ginkgo_backend_collect_enabled_targets output_var)
    set(targets "")
    foreach(backend ${GINKGO_BACKENDS})
        ginkgo_backend_is_enabled("${backend}" is_enabled)
        if(is_enabled)
            ginkgo_backend_target_name("${backend}" target_name)
            list(APPEND targets "${target_name}")
        endif()
    endforeach()
    set(${output_var} "${targets}" PARENT_SCOPE)
endfunction()

function(ginkgo_backend_collect_all_targets output_var)
    set(targets "")
    get_property(backends GLOBAL PROPERTY GINKGO_BACKENDS_LIST)
    foreach(backend ${backends})
        ginkgo_backend_target_name("${backend}" target_name)
        list(APPEND targets "${target_name}")
    endforeach()
    set(${output_var} "${targets}" PARENT_SCOPE)
endfunction()

function(ginkgo_create_device_object backend_name)
    ginkgo_get_backend_var("${backend_name}" "DEVICE_OBJECT" device_target)
    ginkgo_get_backend_var("${backend_name}" "DEVICE_SOURCE" device_source)
    ginkgo_get_backend_var("${backend_name}" "DEVICE_COMPILE_DEF" device_compile_def)
    ginkgo_backend_is_enabled("${backend_name}" is_enabled)

    ginkgo_add_object_library(${device_target} "${device_source}")

    if(device_compile_def AND is_enabled)
        target_compile_definitions(
            ${device_target}
            PRIVATE ${device_compile_def}
        )
    endif()
endfunction()

function(ginkgo_initialize_backends)
    ginkgo_register_backend(
        reference
        OPTION_NAME GINKGO_BUILD_REFERENCE
        NAMESPACE reference
        COMPILE_DEF GKO_COMPILING_REFERENCE
        DEVICE_OBJECT_TARGET ginkgo_reference_device
        DEVICE_SOURCE dummy.cpp
        DEPENDENCIES ginkgo_device
        STUB_DEPENDENCIES ginkgo_omp
    )

    ginkgo_register_backend(
        omp
        OPTION_NAME GINKGO_BUILD_OMP
        NAMESPACE omp
        COMPILE_DEF GKO_COMPILING_OMP
        DEVICE_OBJECT_TARGET ginkgo_omp_device
        DEVICE_SOURCE executor.cpp
        DEPENDENCIES ginkgo_device Threads::Threads
        CROSS_DEPENDENCIES
            $<$<NOT:$<BOOL:${GINKGO_BUILD_CUDA}>>:ginkgo_cuda>
            $<$<NOT:$<BOOL:${GINKGO_BUILD_HIP}>>:ginkgo_hip>
            $<$<NOT:$<BOOL:${GINKGO_BUILD_SYCL}>>:ginkgo_dpcpp>
        STUB_DEPENDENCIES ginkgo_cuda ginkgo_hip ginkgo_dpcpp
    )

    ginkgo_register_backend(
        cuda
        OPTION_NAME GINKGO_BUILD_CUDA
        NAMESPACE cuda
        COMPILE_DEF GKO_COMPILING_CUDA
        DEVICE_OBJECT_TARGET ginkgo_cuda_device
        DEVICE_SOURCE executor.cpp
        DEVICE_COMPILE_DEF GKO_COMPILING_CUDA_DEVICE
        DEPENDENCIES ginkgo_device ${CMAKE_DL_LIBS}
    )

    ginkgo_register_backend(
        hip
        OPTION_NAME GINKGO_BUILD_HIP
        NAMESPACE hip
        COMPILE_DEF GKO_COMPILING_HIP
        DEVICE_OBJECT_TARGET ginkgo_hip_device
        DEVICE_SOURCE executor.cpp
        DEVICE_COMPILE_DEF GKO_COMPILING_HIP_DEVICE
        DEPENDENCIES ginkgo_device
    )

    ginkgo_register_backend(
        dpcpp
        OPTION_NAME GINKGO_BUILD_SYCL
        NAMESPACE dpcpp
        COMPILE_DEF GKO_COMPILING_DPCPP
        DEVICE_OBJECT_TARGET ginkgo_dpcpp_device
        DEVICE_SOURCE executor.cpp
        DEVICE_COMPILE_DEF GKO_COMPILING_DPCPP_DEVICE
        DEPENDENCIES ginkgo_device
    )
endfunction()
