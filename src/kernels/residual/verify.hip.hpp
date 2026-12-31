#pragma once

#include "kernels/residual/residual.hip.hpp"

namespace minfer::residual {
namespace {
// One block per HC Down row. All tokens use the same unpacked weights.
// Preserve the eight independent FMA chains and reduction tree of gemv_wave_pairs.
template <quant::Type T, unsigned Tokens>
__global__ __launch_bounds__(256) void verify_down(
    const char *payload, size_t stride, const uint16_t *scales,
    quant::Activations x, float *out) {
    using Traits = quant::QuantTraits<T>;
    __shared__ float2 terms[Tokens][256];
    const unsigned row = blockIdx.x, b = threadIdx.x;
    const auto w = Traits::unpack(
        reinterpret_cast<const typename Traits::Packed *>(payload + row * stride)[b]);
    const float ws = quant::fp16(scales[row * 256 + b]);
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
        const unsigned j = t * 256 + b;
        const auto v = reinterpret_cast<const quant::Int8Block *>(x.values)[j];
        terms[t][b] = make_float2(float(quant::dot32(w, v)), ws * x.scales[j]);
    }
    __syncthreads();
    if (b < Tokens * 8) {
        const unsigned t = b / 8, lane = b % 8;
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 32; ++i) {
            const auto term = terms[t][lane + i * 8];
            sum += term.x * term.y;
        }
#pragma unroll
        for (int offset = 4; offset; offset /= 2)
            sum += __shfl_down(sum, offset, 8);
        if (!lane)
            out[t * gridDim.x + row] = sum;
    }
}

// One 32-element activation group per token, four HC streams per group.
// Reuse the same Up weights for every verification row.
template <quant::Type T, unsigned Tokens>
__global__ __launch_bounds__(1024) void verify_up(
    Groups s, const char *payload, size_t stride, const uint16_t *scales,
    const float *projected, const float *normalized, float *mixed,
    quant::Activations next, float *injection) {
    using Traits = quant::QuantTraits<T>;
    __shared__ quant::Int8Block low[Tokens][8];
    __shared__ float xs[Tokens][8], gate[Tokens][4][32];
    const unsigned tid = threadIdx.x, lane = tid % 8;
    const unsigned base = blockIdx.x * 32, g = tid / 256, d = tid / 8 % 32;
    const unsigned row = g * s.width + base + d;
    const auto packed = reinterpret_cast<const typename Traits::Packed *>(payload + row * stride)[lane];
    const float ws = quant::fp16(scales[row * 8 + lane]);
    for (unsigned j = tid; j < Tokens * 256; j += 1024) {
        const unsigned t = j / 256, i = j % 256;
        const float v = projected[t * (injection ? 260 : 256) + i] / s.count;
        up_quantize_value<T == quant::Type::iq4>(v * sigmoid(v),
            {reinterpret_cast<int8_t *>(low[t]), xs[t]}, i);
    }
    if (injection && !blockIdx.x && tid < Tokens * 4) {
        const unsigned j = tid;
        injection[j] = projected[j / 4 * 260 + 256 + j % 4] / s.count;
    }
    __syncthreads();
    const auto w = Traits::unpack(packed);
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
        // Match the decode accumulator, including the initial zero addition.
        // Folding this product into the first shuffle sum can change rounding.
        float sum = 0;
        sum += quant::dot32(w, low[t][lane]) * (ws * xs[t][lane]);
        if constexpr (T == quant::Type::iq4) {
            sum += up_dpp<0x104>(sum);
            sum += up_dpp<0x102>(sum);
            sum += up_dpp<0x101>(sum);
        } else {
#pragma unroll
            for (int offset = 4; offset; offset /= 2)
                sum += __shfl_down(sum, offset, 8);
        }
        if (!lane)
            gate[t][g][d] = sum;
    }
    __syncthreads();
    if (tid < Tokens * 32) {
        const unsigned t = tid / 32, i = tid % 32;
        float sum = 0;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            sum += normalized[t * 8192 + j * s.width + base + i] * (1.f / (1.f + expf(-gate[t][j][i])));
        const unsigned k = t * 2048 + base + i;
        const float v = sum / s.count;
        mixed[k] = v;
        up_quantize_value<T == quant::Type::iq4>(v, next, k);
    }
}
} // namespace
} // namespace minfer::residual
