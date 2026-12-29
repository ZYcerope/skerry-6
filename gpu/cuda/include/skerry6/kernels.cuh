#pragma once

#include <cstdint>
#include <cuda_runtime.h>

extern "C" cudaError_t skerry6_rgb_to_chw_normalize(
    const std::uint8_t* rgb,
    float* output,
    int pixel_count,
    const float* mean,
    const float* inv_std,
    cudaStream_t stream);
