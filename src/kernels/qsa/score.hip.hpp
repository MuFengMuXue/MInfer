#pragma once

#include "kernels/qsa/types.hpp"
#include "kernels/qsa/layout.hpp"
#include <hip/hip_runtime.h>
#include "kernels/common/reduction.hip.hpp"
#include "kernels/quant/traits.hip.hpp"

namespace minfer::qsa {
namespace {
__global__ void score_groups(Index s, const uint16_t *pooled, Workspace tmp, unsigned position,
                             unsigned stride) {
    const unsigned t = blockIdx.y, p = blockIdx.x;
    const unsigned complete = (position + t + 1) / s.group;
    if (p >= complete || complete <= s.top_tokens / s.group)
        return;
    const auto *key = pooled + size_t(p) * s.width;
    const bool packed = packed_index_keys(s);
    float sum = 0;
    for (unsigned h = 0; h < s.heads; ++h) {
        const auto *q = tmp.query + (size_t(t) * s.heads + h) * s.width;
        float score = 0;
        for (unsigned i = threadIdx.x; i < s.width; i += 64) {
            const unsigned offset = packed ? packed_key_offset(i) : i;
            score += q[i] * quant::fp16(key[offset]);
        }
        sum += fmaxf(0.f, wave_sum(score));
    }
    if (!threadIdx.x)
        tmp.scores[size_t(t) * stride + p] = sum * rsqrtf(float(s.width));
}

template <bool Packed, unsigned Keys>
__device__ __forceinline__ void load_keys(const uint16_t *pooled, unsigned first, unsigned complete,
                                          float (&k)[Keys][8]) {
    const unsigned lane = threadIdx.x % 16;
#pragma unroll
    for (unsigned j = 0; j < Keys; ++j) {
        const auto *key = pooled + size_t(min(first + j * 4, complete - 1)) * 128;
        if constexpr (Packed) {
            const auto bits = *reinterpret_cast<const uint4 *>(key + lane * 8);
            k[j][0] = quant::fp16(uint16_t(bits.x));
            k[j][1] = quant::fp16(uint16_t(bits.x >> 16));
            k[j][2] = quant::fp16(uint16_t(bits.y));
            k[j][3] = quant::fp16(uint16_t(bits.y >> 16));
            k[j][4] = quant::fp16(uint16_t(bits.z));
            k[j][5] = quant::fp16(uint16_t(bits.z >> 16));
            k[j][6] = quant::fp16(uint16_t(bits.w));
            k[j][7] = quant::fp16(uint16_t(bits.w >> 16));
        } else {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                k[j][i] = quant::fp16(key[lane + i * 16]);
        }
    }
}

// Each 16-lane row reuses one query across Keys pooled keys. Fold XOR 32
// and 16 locally, preserving both the two-term FMA and the reduction order.
template <bool KeepInWave = false, unsigned Keys>
__device__ __forceinline__ void score_row(const float (&k)[Keys][8], Workspace tmp, unsigned t,
                                          unsigned first, unsigned complete, unsigned stride,
                                          unsigned width) {
    const unsigned lane = threadIdx.x % 16;
    float sum[Keys]{};
#pragma unroll
    for (unsigned h = 0; h < 4; ++h) {
        const auto *q = tmp.query + (size_t(t) * 4 + h) * 128 + lane;
#pragma unroll
        for (unsigned j = 0; j < Keys; ++j) {
            float part[4];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                part[i] = fmaf(q[i * 16 + 64], k[j][i + 4], q[i * 16] * k[j][i]);
            float x = (part[0] + part[2]) + (part[1] + part[3]);
            x += dpp_source<0x108>(x);
            x += dpp_source<0x104>(x);
            x += dpp_source<0x4e>(x);
            x += dpp_source<0xb1>(x);
            sum[j] += fmaxf(0.f, x);
            // Keep the final DPP add and head accumulation before the
            // lane-zero store branch. The empty constraint emits no instruction.
            if constexpr (KeepInWave)
                asm("" : "+v"(sum[j]));
        }
    }
#pragma unroll
    for (unsigned j = 0; j < Keys; ++j) {
        const unsigned p = first + j * 4;
        if (!lane && p < complete)
            tmp.scores[size_t(t) * stride + p] = sum[j] * rsqrtf(float(width));
    }
}

template <bool Packed, unsigned Keys>
__device__ __forceinline__ void score_tile(const uint16_t *pooled, Workspace tmp, unsigned t,
                                           unsigned first, unsigned complete, unsigned stride,
                                           unsigned width) {
    float k[Keys][8];
    load_keys<Packed, Keys>(pooled, first, complete, k);
    score_row(k, tmp, t, first, complete, stride, width);
}

// Keep eight pooled keys in one wave across sixteen causal queries. Schedule
// adjacent waves over a panel of keys before moving to the next query tile.
constexpr unsigned query_rows = 16, wave_keys = 8, panel_waves = 64;
inline dim3 shared_score_grid(unsigned groups, unsigned tokens) {
    constexpr unsigned panel_keys = panel_waves * wave_keys;
    return dim3(((tokens + query_rows - 1) / query_rows) * panel_waves,
                (groups + panel_keys - 1) / panel_keys);
}

template <bool Packed>
__global__ void score_shared_keys(const uint16_t *pooled, Workspace tmp, unsigned position,
                                  unsigned stride, unsigned limit, unsigned width, unsigned tokens) {
    const unsigned base = blockIdx.x / panel_waves * query_rows;
    const unsigned start = (blockIdx.y * panel_waves + blockIdx.x % panel_waves) * wave_keys;
    const unsigned last = min(base + query_rows, tokens);
    const unsigned available = (position + last) / 4;
    if (start >= available || available <= limit)
        return;

    const unsigned first = start + threadIdx.x / 16;
    float k[wave_keys / 4][8];
    load_keys<Packed, wave_keys / 4>(pooled, first, available, k);
#pragma unroll 1
    for (unsigned t = base; t < last; ++t) {
        const unsigned complete = (position + t + 1) / 4;
        if (start < complete && complete > limit)
            score_row<Packed>(k, tmp, t, first, complete, stride, width);
    }
}

template <bool Packed>
__global__ void score_tiles(const uint16_t *pooled, Workspace tmp, unsigned position,
                            unsigned stride, unsigned limit, unsigned width) {
    const unsigned t = blockIdx.y, complete = (position + t + 1) / 4;
    if (blockIdx.x * 16 >= complete || complete <= limit)
        return;
    score_tile<Packed, 4>(pooled, tmp, t, blockIdx.x * 16 + threadIdx.x / 16, complete, stride, width);
}

// Eight groups per wave. Cap the captured grid independently of context
// capacity and stride over the active prefix for longer sequences.
template <bool Packed>
__global__ void score_decode(const uint16_t *pooled, Workspace tmp, unsigned position,
                             const unsigned *device, unsigned stride, unsigned limit, unsigned width) {
    const unsigned complete = ((device ? *device : position) + 1) / 4;
    if (complete <= limit)
        return;
    for (unsigned first = blockIdx.x * 8; first < complete; first += gridDim.x * 8)
        score_tile<Packed, 2>(pooled, tmp, 0, first + threadIdx.x / 16, complete, stride, width);
}
} // namespace
} // namespace minfer::qsa
