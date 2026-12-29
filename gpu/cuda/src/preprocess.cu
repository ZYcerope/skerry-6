#include <cstdint>
#include <cuda_runtime.h>

#include "skerry6/kernels.cuh"

namespace {

__global__ void rgb_to_chw_normalize_kernel(
    const std::uint8_t* rgb,
    float* output,
    int pixel_count,
    float r_mean,
    float r_inv_std,
    float g_mean,
    float g_inv_std,
    float b_mean,
    float b_inv_std) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixel_count) {
        return;
    }
    int base = idx * 3;
    output[idx] = (static_cast<float>(rgb[base]) / 255.0f - r_mean) * r_inv_std;
    output[pixel_count + idx] = (static_cast<float>(rgb[base + 1]) / 255.0f - g_mean) * g_inv_std;
    output[2 * pixel_count + idx] = (static_cast<float>(rgb[base + 2]) / 255.0f - b_mean) * b_inv_std;
}

}

extern "C" cudaError_t skerry6_rgb_to_chw_normalize(
    const std::uint8_t* rgb,
    float* output,
    int pixel_count,
    const float* mean,
    const float* inv_std,
    cudaStream_t stream) {
    if (rgb == nullptr || output == nullptr || mean == nullptr || inv_std == nullptr || pixel_count <= 0) {
        return cudaErrorInvalidValue;
    }
    int threads = 256;
    int blocks = (pixel_count + threads - 1) / threads;
    rgb_to_chw_normalize_kernel<<<blocks, threads, 0, stream>>>(
        rgb,
        output,
        pixel_count,
        mean[0],
        inv_std[0],
        mean[1],
        inv_std[1],
        mean[2],
        inv_std[2]);
    return cudaGetLastError();
}
