gko_test_hip(fbcsr_kernels RESOURCE_TYPE hipgpu)
if(hipfft_FOUND)
    gko_test_hip(fft_kernels)
endif()
