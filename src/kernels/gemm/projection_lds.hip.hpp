#pragma once
#include "kernels/gemm/projection.hpp"
#include "kernels/common/reduction.hip.hpp"
#include <hip/hip_runtime.h>

namespace minfer {
namespace detail {
// Eight waves share a 16-row x 16-token tile. The two 64-wide K
// steps preserve both the lane-local FMA order and the wave reduction.
template <unsigned Width, unsigned Rows, bool Vector>
__global__ void project_lds_f32(const float *__restrict__ weights, const float *__restrict__ input,
                           float *output) {
    static_assert(Width % 128 == 0 && Rows % 16 == 0);
    __shared__ alignas(16) float panels[Vector ? 2 : 1][32][128];
    const unsigned tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const unsigned row = (wave % 4) * 4, token = (wave / 4) * 8;
    // Adjacent blocks reuse a weight tile across four batches of 16 tokens.
    const bool grouped = Vector && Rows >= 256 && gridDim.x == Rows / 4;
    const unsigned group = grouped ? 4 : 1;
    const unsigned first_row = (grouped ? blockIdx.x / 4 : blockIdx.x) * 16;
    const unsigned first_token = (blockIdx.y * group + (grouped ? blockIdx.x % 4 : 0)) * 16;
    float sums[8][4]{};
#pragma unroll 1
    for (unsigned base = 0; base < Width; base += 128) {
        // Alternate panels so the next load cannot overwrite a slow wave's data.
        auto &panel = panels[Vector ? (base / 128) % 2 : 0];
        if constexpr (Vector) {
            // Each half-wave stages one complete row of each plane.
            const unsigned r = tid / 32, v = tid % 32;
            const auto *w = weights + (first_row + r) * Width + base;
            const auto *x = input + (first_token + r) * Width + base;
            reinterpret_cast<float4 *>(panel[r])[v] = reinterpret_cast<const float4 *>(w)[v];
            reinterpret_cast<float4 *>(panel[16 + r])[v] = reinterpret_cast<const float4 *>(x)[v];
        } else {
#pragma unroll
            for (unsigned i = 0; i < 16; i += 4) {
                const unsigned r = i + tid / 128, k = tid % 128;
                panel[r][k] = weights[(first_row + r) * Width + base + k];
                panel[16 + r][k] = input[(first_token + r) * Width + base + k];
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned step = 0; step < 128; step += 64) {
            float w[4];
#pragma unroll
            for (unsigned r = 0; r < 4; ++r)
                w[r] = panel[row + r][step + lane];
#pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                const float x = panel[16 + token + t][step + lane];
#pragma unroll
                for (unsigned r = 0; r < 4; ++r)
                    sums[t][r] += x * w[r];
            }
        }
        if constexpr (!Vector)
            __syncthreads();
    }
#pragma unroll
    for (unsigned t = 0; t < 8; ++t) {
        wave_sum_first(sums[t]);
        if (!lane) {
            const unsigned offset = (first_token + token + t) * Rows + first_row + row;
            *reinterpret_cast<float4 *>(output + offset) =
                make_float4(sums[t][0], sums[t][1], sums[t][2], sums[t][3]);
        }
    }
}
} // namespace detail

// Specialize only the requested packed FP32 shape. All other layouts and
// partial tiles use the standard projection, including its input validation.
template <unsigned Width, unsigned Rows>
hipError_t project_lds(const quant::Binding &matrix, const float *input, float *output,
                       unsigned tokens, hipStream_t stream) {
    static_assert(Width && Rows && Width <= UINT32_MAX / Rows &&
                  Width <= UINT32_MAX / 4096 && Rows <= UINT32_MAX / 4096);
    const auto &l = matrix.layout;
    if (!input || !output || !matrix.payload || !tokens || tokens > 4096 || tokens % 16 ||
        l.type != quant::Type::f32 || l.rows != Rows || l.k != Width ||
        l.payload_stride != Width * sizeof(float) ||
        reinterpret_cast<uintptr_t>(matrix.payload) % alignof(float) ||
        reinterpret_cast<uintptr_t>(output) % alignof(float4))
        return project(matrix, input, output, tokens, stream);
    const auto *weights = reinterpret_cast<const float *>(matrix.payload);
    const bool aligned = ((reinterpret_cast<uintptr_t>(weights) |
                           reinterpret_cast<uintptr_t>(input)) % alignof(float4)) == 0;
    const unsigned group = aligned && Rows >= 256 && tokens % 64 == 0 ? 4 : 1;
    const dim3 grid(Rows / 16 * group, tokens / (16 * group));
    if (aligned)
        detail::project_lds_f32<Width, Rows, true><<<grid, 512, 0, stream>>>(weights, input, output);
    else
        detail::project_lds_f32<Width, Rows, false><<<grid, 512, 0, stream>>>(weights, input, output);
    return hipGetLastError();
}
} // namespace minfer
