#pragma once

#include "kernels/gdn/types.hpp"
#include "kernels/common/reduction.hip.hpp"
#include <hip/hip_runtime.h>

namespace minfer::gdn {
namespace {
constexpr unsigned width = Shape::width;

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

constexpr unsigned lanes = 64;
__device__ inline float wave_sum(float x) {
    return minfer::wave_sum(x);
}

// Two wave64 reductions per head. All lanes need the result.
__device__ float head_sum(float x) {
    __shared__ float sums[2];
    x = wave_sum(x);
    if (threadIdx.x % lanes == 0)
        sums[threadIdx.x / lanes] = x;
    __syncthreads();
    const float total = sums[0] + sums[1];
    __syncthreads();
    return total;
}

// One wave reduces both halves of a head in the same order as head_sum.
__device__ float inverse_norm(float a, float b, float epsilon) {
    const float sum = wave_sum(a * a) + wave_sum(b * b);
    return rsqrtf(__shfl(sum, 0, lanes) + epsilon);
}

__device__ void prepare(const float *src, float *dst, float epsilon) {
    const unsigned lane = threadIdx.x;
    const float a = src[lane], b = src[lane + lanes];
    const float inv = inverse_norm(a, b, epsilon);
    dst[lane] = a * inv;
    dst[lane + lanes] = b * inv;
}
} // namespace
} // namespace minfer::gdn
