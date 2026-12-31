#pragma once

#include "kernels/gdn/common.hip.hpp"
#include "kernels/quant/activation.hip.hpp"
#include "kernels/quant/dot.hip.hpp"

namespace minfer::gdn {
namespace {
__device__ __forceinline__ void shift_history(float *history, const float *qkvz,
                                              unsigned channels, unsigned base, unsigned stride) {
    for (unsigned c = base; c < channels; c += stride) {
        const float h1 = history[c + channels];
        const float h2 = history[c + 2 * channels];
        const float x = qkvz[c];
        history[c] = h1;
        history[c + channels] = h2;
        history[c + 2 * channels] = x;
    }
}
template <OutputGate Gate>
__device__ __forceinline__ float output_gate(float z) {
    if constexpr (Gate == OutputGate::silu)
        return z * sigmoid(z);
    return sigmoid(z);
}

template <OutputGate Gate>
__global__ void normalize(const float *core, const float *z, const float *norm, float epsilon,
                          float *out, unsigned channels, unsigned values,
                          float *history = nullptr, const float *qkvz = nullptr,
                          unsigned history_channels = 0) {
    if (history)
        shift_history(history, qkvz, history_channels, blockIdx.x * blockDim.x + threadIdx.x,
                      gridDim.x * blockDim.x);
    const unsigned i = blockIdx.x * width + threadIdx.x;
    const float x = core[i];
    const float inv = rsqrtf(head_sum(x * x) / width + epsilon);
    out[i] = x * inv * norm[threadIdx.x] * output_gate<Gate>(z[i + (blockIdx.x / values) * channels]);
}

// Normalize and quantization epilogue: each block is one (token, value head)
// and width==128 matches one grouped K/128 segment.
template <OutputGate Gate, bool TokenMajor = false>
__global__ void normalize_output(const float *core, const float *z, const float *norm, float epsilon,
                                 quant::Activations out, unsigned tokens, unsigned channels,
                                 unsigned values, float *history = nullptr,
                                 const float *qkvz = nullptr, unsigned history_channels = 0) {
    if (history)
        shift_history(history, qkvz, history_channels, blockIdx.x * blockDim.x + threadIdx.x,
                      gridDim.x * blockDim.x);
    const unsigned token = blockIdx.x / values;
    const unsigned head = blockIdx.x % values;
    const unsigned i = blockIdx.x * width + threadIdx.x;
    const float x = core[i];
    const float inv = rsqrtf(head_sum(x * x) / width + epsilon);
    const float v = x * inv * norm[threadIdx.x] *
                    output_gate<Gate>(z[i + token * channels]);
    const size_t k0 = size_t(head) * width + threadIdx.x;
    const size_t gi = (k0 / 128) * size_t(tokens) * 128 + size_t(token) * 128 + (k0 % 128);
    quant::quantize_value(v, out, TokenMajor ? i : gi);
}

// One wave normalizes both halves of a head in head_sum order. Replicate the
// token in each block's LDS while prefetching a contiguous range of output
// rows so the grid can spread across all CUs without changing row arithmetic.
template <OutputGate Gate>
__global__ __launch_bounds__(1024) void normalize_project(
    const char *payload, size_t stride, const uint16_t *scales, float *output,
    const float *core, const float *z, const float *norm, float epsilon, unsigned rows,
    float *history = nullptr, const float *qkvz = nullptr, unsigned history_channels = 0) {
    static_assert(width == 128);
    if (history)
        shift_history(history, qkvz, history_channels, blockIdx.x * blockDim.x + threadIdx.x,
                      gridDim.x * blockDim.x);
    __shared__ quant::Int8Block data[64];
    __shared__ float scale[64];
    const unsigned t = threadIdx.x, lane = t % 16;
    const unsigned row_begin = unsigned((size_t(blockIdx.x) * rows) / gridDim.x);
    const unsigned row_end = unsigned((size_t(blockIdx.x + 1) * rows) / gridDim.x);
    const unsigned row = row_begin + t / 16;
    const bool active = row < row_end;
    quant::Int8Block packed[4];
    uint16_t ws[4];
    if (active) {
        const auto *weights =
            reinterpret_cast<const quant::Int8Block *>(payload + row * stride);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            packed[j] = weights[lane + j * 16];
            ws[j] = scales[row * 64 + lane + j * 16];
        }
    }

    const unsigned i = t / 64 * width + t % 64;
    const float a = core[i], b = core[i + 64];
    const float sq = wave_sum(a * a) + wave_sum(b * b);
    const float inv = rsqrtf(__shfl(sq, 0, 64) / width + epsilon);
    quant::Activations x{reinterpret_cast<int8_t *>(data), scale};
    quant::quantize_value(a * inv * norm[t % 64] * output_gate<Gate>(z[i]), x, i);
    quant::quantize_value(b * inv * norm[t % 64 + 64] * output_gate<Gate>(z[i + 64]), x, i + 64);
    __syncthreads();
    if (!active)
        return;

    // Compute 16 integer dots in parallel, then replay both groups of 8
    // in the same FMA order and reduction tree as the token-major GEMV.
    float sum = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned block = lane + j * 16;
        const float factor = quant::fp16(ws[j]) * scale[block];
        const int term = quant::dot32(packed[j], data[block]);
#pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
            const unsigned src = lane % 8 + k * 8;
            sum = __fmaf_rn(float(__shfl(term, src, 16)), __shfl(factor, src, 16), sum);
        }
    }
#pragma unroll
    for (int offset = 4; offset; offset /= 2)
        sum += __shfl_down(sum, offset, 8);
    if (lane == 0)
        output[row] = sum;
}
} // namespace
} // namespace minfer::gdn
