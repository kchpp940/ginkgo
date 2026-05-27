list(APPEND CTEST_CUSTOM_COVERAGE_EXCLUDE
  # Exclude list set by cmake
  

  # Exclude try_compile sources from coverage results:
  "/CMakeFiles/CMakeTmp/"

  ".*/third_party/.*"

  ".*/doc/.*"

  ".*/benchmark/.*"

  ".*/examples/.*"

  ".*/c\\+\\+/.*"
)

set(CTEST_SOURCE_DIRECTORY "/Users/pkcha/ginkgo" CACHE STRING "" FORCE)
set(CTEST_BINARY_DIRECTORY "/Users/pkcha/ginkgo/build_test_mpi" CACHE STRING "" FORCE)


set(CTEST_COVERAGE_EXTRA_FLAGS "-p")
