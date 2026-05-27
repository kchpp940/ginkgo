
ginkgo_add_device_library(ginkgo_device machine_topology.cpp device.cpp)
ginkgo_install_library(ginkgo_device)

add_subdirectory(reference)
add_subdirectory(omp)
add_subdirectory(cuda)
add_subdirectory(hip)
add_subdirectory(dpcpp)
