#pragma once

#include "kernels/common/reduction.hip.hpp"
#include "kernels/gemm/matmul.hpp"
#include <hip/hip_runtime.h>

namespace minfer::residual {
// One 512-thread block owns one HC group. Keep the original wave's
// strided FP32 sum and eight-lane quantization order on both TP2 paths.
__device__ __forceinline__ void normalize_group(float4 v, float4 w, float epsilon,
                                               unsigned i, float *output, quant::Activations x,
                                               float *inv_out = nullptr) {
    constexpr unsigned width = 2048;
    const unsigned tid = threadIdx.x;
    __shared__ float4 updated[width / 4];
    __shared__ float inverse;
    updated[tid] = v;
    __syncthreads();
    if (tid < 64) {
        float squares = 0;
#pragma unroll
        for (unsigned j = 0; j < width / 64; ++j) {
            const float value = reinterpret_cast<const float *>(updated)[tid + j * 64];
            squares = fmaf(value, value, squares);
        }
        const float inv = rsqrtf(wave_sum(squares) / width + epsilon);
        if (!tid) {
            inverse = inv;
            if (inv_out)
                *inv_out = inv;
        }
    }
    __syncthreads();
    const float4 y = v * inverse * w;
    reinterpret_cast<float4 *>(output)[i] = y;

    // Eight neighboring lanes own one 32-value quantization block.
    float peak = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
#pragma unroll
    for (unsigned offset = 4; offset; offset >>= 1)
        peak = fmaxf(peak, __shfl_xor(peak, offset, 8));
    const float scale = peak / 127.f;
    if (i % 8 == 0)
        x.scales[i / 8] = scale;
    uint32_t word = 0;
    if (scale != 0) {
        const float values[] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const int8_t q = int8_t(roundf(values[j] / scale));
            word |= uint32_t(uint8_t(q)) << (8 * j);
        }
    }
    reinterpret_cast<uint32_t *>(x.values)[i] = word;
}
} // namespace minfer::residual
