
get_property(GINKGO_BACKENDS GLOBAL PROPERTY GINKGO_BACKENDS_LIST)
foreach(backend ${GINKGO_BACKENDS})
    ginkgo_backend_is_enabled("${backend}" is_enabled)
    if(NOT is_enabled)
        ginkgo_create_backend_stub("${backend}")
    endif()
endforeach()
