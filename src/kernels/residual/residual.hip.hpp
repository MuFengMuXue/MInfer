#pragma once

#include "kernels/norm/norm.hpp"
#include "kernels/quant/activation.hip.hpp"
#include "kernels/quant/dot.hip.hpp"
#include "kernels/common/bf16.hip.hpp"
#include <hip/hip_runtime.h>

namespace minfer::residual {
namespace {
__device__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

template <int Control>
__device__ __forceinline__ float up_dpp(float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), Control, 15, 15, true));
}

// DPP/Swizzle peak reduction is bit-identical to quantize_value. Decode keeps
// shfl for Q8, while Prefill uses DPP for both Q8 and IQ4.
template <bool Dpp>
__device__ __forceinline__ void up_quantize_value(float value, quant::Activations x, size_t i) {
    if constexpr (!Dpp) {
        quant::quantize_value(value, x, i);
    } else {
        float peak = fabsf(value);
        peak = fmaxf(peak, up_dpp<0x128>(peak));
        peak = fmaxf(peak, up_dpp<0x124>(peak));
        peak = fmaxf(peak, up_dpp<0x122>(peak));
        peak = fmaxf(peak, up_dpp<0x121>(peak));
        peak = fmaxf(peak, __int_as_float(__builtin_amdgcn_ds_swizzle(
                                   __float_as_int(peak), 0x401f)));
        const float scale = peak / 127.0f;
        if (i % 32 == 0)
            x.scales[i / 32] = scale;
        x.values[i] = scale == 0 ? 0 : int8_t(roundf(value / scale));
    }
}

__global__ void activate(const float *projected, unsigned low_width, unsigned rows, unsigned groups,
                         float *low, float *injection) {
    const unsigned t = blockIdx.x;
    for (unsigned i = threadIdx.x; i < rows; i += blockDim.x) {
        const float x = projected[t * rows + i] / groups;
        if (i < low_width)
            low[t * low_width + i] = x * sigmoid(x);
        else
            injection[t * groups + i - low_width] = x;
    }
}

// Decode keeps the activated low-rank vector through token-major quantization.
// low_width is 32-aligned, so each aligned half-wave owns one 32-value block
// exactly like quantize_blocks.
__global__ void activate_quantize(const float *projected, unsigned low_width, unsigned rows,
                                  unsigned groups, float *low, float *injection,
                                  quant::Activations x) {
    const unsigned t = blockIdx.x;
    for (unsigned i = threadIdx.x; i < rows; i += blockDim.x) {
        const float raw = projected[t * rows + i] / groups;
        if (i < low_width) {
            const size_t gi = size_t(t) * low_width + i;
            const float v = raw * sigmoid(raw);
            low[gi] = v;
            quant::quantize_value(v, x, gi);
        } else {
            injection[t * groups + i - low_width] = raw;
        }
    }
}

__global__ void collapse(Groups s, const float *normalized, const float *gate, float *mixed) {
    const unsigned t = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.width)
        return;
    float sum = 0;
    for (unsigned g = 0; g < s.count; ++g) {
        const unsigned j = (t * s.count + g) * s.width + i;
        sum += normalized[j] * sigmoid(gate[j]);
    }
    mixed[t * s.width + i] = sum / s.count;
}

__global__ void inject(Groups s, const float *injection, const float *block, float *residual,
                       const uint16_t *peer) {
    const unsigned t = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.width)
        return;
    float x = block[t * s.width + i];
    if (peer)
        x = unpack_bf16(pack_bf16(x)) + unpack_bf16(peer[size_t(t) * s.width + i]);
    for (unsigned g = 0; g < s.count; ++g) {
        const unsigned j = t * s.count + g;
        residual[j * s.width + i] += 2.f * sigmoid(injection[j]) * x;
    }
}

// The four 32-row panels for one dimension tile belong to this block.
// Regroup the 128 outputs in LDS before mixing so no full gate is written.
template <quant::Type T, bool Recompute = false>
__global__ __launch_bounds__(256, 2)
void up_mixed(const char *__restrict__ weights, size_t stride,
              const uint16_t *__restrict__ scales, quant::Activations x,
              const float *__restrict__ norm, float *__restrict__ out, quant::Activations dst,
              unsigned tokens, const float *__restrict__ inv = nullptr,
              const float *__restrict__ weight = nullptr) {
    using quant::Int8Block;
    using quant::QuantTraits;
    struct Panel {
        Int8Block w[128][4];
        uint16_t wd[4][128];
        struct { Int8Block q[4]; uint4 pad; } a[64];
        float ad[64][4];
    };
    __shared__ union {
        Panel panel;
        float gate[64][128];
    } sm;
    const unsigned tid = threadIdx.x, tx = tid % 32, ty = tid / 32;
    const unsigned dim = blockIdx.x * 32, tok = blockIdx.y * 64;
    const unsigned col = tid / 4, k = tid % 4;
    using Packed = typename QuantTraits<T>::Packed;
    // Each half-wave accumulates 16 rows for two sets of 32 tokens.
    // Unroll both fixed loops so the next panel's loads can overlap
    // the current dot products without staging all residuals in registers.
    float acc[2][16]{};
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
        const unsigned i = (p * tokens + tok + col) * 4 + k;
        sm.panel.a[col].q[k] = reinterpret_cast<const Int8Block *>(x.values)[i];
        sm.panel.ad[col][k] = x.scales[i];
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned row = dim + col % 32 + (col / 32 + j * 2) * 2048;
            const auto raw = reinterpret_cast<const Packed *>(weights + row * stride)[p * 4 + k];
            sm.panel.w[col + 64 * j][k ^ (col >> 4)] = QuantTraits<T>::unpack(raw);
            sm.panel.wd[k][col + 64 * j] = scales[row * 8 + p * 4 + k];
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const auto a0 = sm.panel.a[tx].q[b], a1 = sm.panel.a[tx + 32].q[b];
            const float d0 = sm.panel.ad[tx][b], d1 = sm.panel.ad[tx + 32][b];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const unsigned row = ty * 16 + r;
                const auto w = sm.panel.w[row][b ^ (ty & 3)];
                const float d = quant::fp16(sm.panel.wd[b][row]);
                acc[0][r] += quant::dot32(w, a0) * (d * d0);
                acc[1][r] += quant::dot32(w, a1) * (d * d1);
            }
        }
        __syncthreads();
    }
    // XOR only within each 32-column group. After the transpose a half-wave
    // owns one complete quantization block of the mixed vector.
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int r = 0; r < 16; ++r)
            sm.gate[tx + 32 * h][(ty * 16 + r) ^ tx] = acc[h][r];
    float nw4[4]{};
    if constexpr (Recompute) {
#pragma unroll
        for (int g = 0; g < 4; ++g)
            nw4[g] = weight[g * 2048 + dim + tx];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned t = ty + 8 * j;
        const unsigned i = (tok + t) * 2048 + dim + tx;
        float4 inv4{};
        if constexpr (Recompute)
            inv4 = *reinterpret_cast<const float4 *>(inv + (tok + t) * 4);
        float sum = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float v = sm.gate[t][g * 32 + (tx ^ (t & 31))];
            float nval;
            if constexpr (Recompute) {
                const float rv = norm[(tok + t) * 8192 + g * 2048 + dim + tx];
                const float iv = g == 0 ? inv4.x : g == 1 ? inv4.y : g == 2 ? inv4.z : inv4.w;
                nval = __fmul_rn(__fmul_rn(rv, iv), nw4[g]);
            } else {
                nval = norm[(tok + t) * 8192 + g * 2048 + dim + tx];
            }
            sum += nval * (1.f / (1.f + expf(-v)));
        }
        const float v = sum * 0.25f;
        out[i] = v;
        const unsigned index = ((dim / 128) * tokens + tok + t) * 128 + dim % 128 + tx;
        up_quantize_value<true>(v, dst, index);
    }
}

// Decode HC Up + collapse, with optional input activation and output quantization.
// One block owns 32 consecutive dims for all four groups: 64 eight-lane row
// groups each process two rows, keeping the original Width=8 dot/scale/FMA
// order and reduce<8> tree. After the LDS gate barrier, lanes 0..31 reproduce
// the original group-0..3 sum and, when the next branch consumes INT8, the same
// half-wave quantize_value mapping as quantize_blocks (32-value blocks).
template <quant::Type T, bool Activate, bool Quantize>
__global__ __launch_bounds__(512) void decode_up_mixed_kernel(
    Groups s, const char *__restrict__ weights, size_t stride,
    const uint16_t *__restrict__ scales, const int8_t *__restrict__ low_values,
    const float *__restrict__ low_scales, const float *__restrict__ normalized,
    float *__restrict__ mixed, quant::Activations next,
    const float *__restrict__ projected, float *__restrict__ injection) {
    using quant::Int8Block;
    using Traits = quant::QuantTraits<T>;
    using Packed = typename Traits::Packed;
    constexpr unsigned kblocks = 8;
    __shared__ float gate[4][32];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 7u;
    const unsigned rg = tid >> 3;
    const unsigned base = blockIdx.x * 32;
    const auto row_at = [&](unsigned half) {
        const unsigned r = rg + 64 * half;
        return (r >> 5) * s.width + base + (r & 31u);
    };
    const auto load = [&](unsigned row) {
        return reinterpret_cast<const Packed *>(weights + size_t(row) * stride)[lane];
    };
    constexpr bool prefetch = Activate && T == quant::Type::q8;
    Packed prefetched[2];
    uint16_t factors[2];
    if constexpr (prefetch) {
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned row = row_at(half);
            prefetched[half] = load(row);
            factors[half] = scales[size_t(row) * kblocks + lane];
        }
    }

    // Leave Down's row parallelism intact. Every Up block needs all eight
    // quantized low blocks, so build a private copy instead of a global pass.
    const Int8Block *low_blocks = reinterpret_cast<const Int8Block *>(low_values);
    const float *xsc = low_scales;
    if constexpr (Activate) {
        __shared__ Int8Block local[kblocks];
        __shared__ float local_scales[kblocks];
        constexpr unsigned low = kblocks * 32;
        if (tid < low) {
            const float raw = projected[tid] / s.count;
            quant::quantize_value(raw * sigmoid(raw),
                                  {reinterpret_cast<int8_t *>(local), local_scales}, tid);
        } else if (injection && !blockIdx.x && tid < low + s.count) {
            injection[tid - low] = projected[tid] / s.count;
        }
        __syncthreads();
        low_blocks = local;
        xsc = local_scales;
    }
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned row = row_at(half);
        const auto values = Traits::unpack(prefetch ? prefetched[half] : load(row));
        const auto ws = prefetch ? factors[half] : scales[size_t(row) * kblocks + lane];
        const float scale = quant::fp16(ws) * xsc[lane];
        float sum = 0;
        sum += quant::dot32(values, low_blocks[lane]) * scale;
#pragma unroll
        for (int offset = 4; offset; offset /= 2)
            sum += __shfl_down(sum, offset, 8);
        if (lane == 0)
            gate[(rg >> 5) + 2 * half][rg & 31u] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned d = tid;
        const unsigned i = base + d;
        float sum = 0;
#pragma unroll
        for (unsigned g = 0; g < 4; ++g) {
            const unsigned j = g * s.width + i;
            sum += normalized[j] * (1.f / (1.f + expf(-gate[g][d])));
        }
        const float v = sum / s.count;
        mixed[i] = v;
        if constexpr (Quantize)
            quant::quantize_value(v, next, i);
    }
}

// Decode HC Up for four groups: one 1024-thread block owns 64 consecutive dims
// (two adjacent 32-value quantization blocks). 32 blocks fit all 60 CUs without
// the 64-block double-loaded CU tail; each 8-lane row group still owns two rows
// in the original Width=8 dot/scale/FMA and reduce<8> order. The activation is
// quantized once per block into LDS. Q8 issues both rows' weight loads before
// that barrier; IQ4 issues them after the barrier and uses DPP/Swizzle for the
// bit-identical row reduction and quantization peak.
template <quant::Type T, bool Activate, bool Quantize>
__global__ __launch_bounds__(1024) void decode_up_mixed_pair_kernel(
    Groups s, const char *__restrict__ weights, size_t stride,
    const uint16_t *__restrict__ scales, const int8_t *__restrict__ low_values,
    const float *__restrict__ low_scales, const float *__restrict__ normalized,
    float *__restrict__ mixed, quant::Activations next,
    const float *__restrict__ projected, float *__restrict__ injection) {
    using quant::Int8Block;
    using Traits = quant::QuantTraits<T>;
    using Packed = typename Traits::Packed;
    constexpr unsigned kblocks = 8;
    const unsigned base = blockIdx.x * 64u;
    __shared__ float gate[4][64];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 7u;
    const unsigned rg = tid >> 3; // 0..127
    const auto row_at = [&](unsigned half) {
        const unsigned r = rg + 128u * half;
        return (r >> 6) * s.width + base + (r & 63u);
    };
    const auto load = [&](unsigned row) {
        return reinterpret_cast<const Packed *>(weights + size_t(row) * stride)[lane];
    };
    Packed prefetched[2];
    uint16_t factors[2];
    if constexpr (T == quant::Type::q8) {
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned row = row_at(half);
            prefetched[half] = load(row);
            factors[half] = scales[size_t(row) * kblocks + lane];
        }
    }
    const Int8Block *low_blocks = reinterpret_cast<const Int8Block *>(low_values);
    const float *xsc = low_scales;
    if constexpr (Activate) {
        __shared__ Int8Block local[kblocks];
        __shared__ float local_scales[kblocks];
        constexpr unsigned low = kblocks * 32;
        if (tid < low) {
            const float raw = projected[tid] / s.count;
            up_quantize_value<T == quant::Type::iq4>(
                raw * sigmoid(raw), {reinterpret_cast<int8_t *>(local), local_scales}, tid);
        } else if (injection && !blockIdx.x && tid < low + s.count) {
            injection[tid - low] = projected[tid] / s.count;
        }
        __syncthreads();
        low_blocks = local;
        xsc = local_scales;
    }
    if constexpr (T != quant::Type::q8) {
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned row = row_at(half);
            prefetched[half] = load(row);
            factors[half] = scales[size_t(row) * kblocks + lane];
        }
    }
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const auto values = Traits::unpack(prefetched[half]);
        const float scale = quant::fp16(factors[half]) * xsc[lane];
        float sum = 0;
        sum += quant::dot32(values, low_blocks[lane]) * scale;
        if constexpr (T == quant::Type::iq4) {
            sum += up_dpp<0x104>(sum);
            sum += up_dpp<0x102>(sum);
            sum += up_dpp<0x101>(sum);
        } else {
#pragma unroll
            for (int offset = 4; offset; offset /= 2)
                sum += __shfl_down(sum, offset, 8);
        }
        if (lane == 0) {
            const unsigned r = rg + 128u * half;
            gate[r >> 6][r & 63u] = sum;
        }
    }
    __syncthreads();
    if (tid < 64) {
        const unsigned d = tid;
        const unsigned i = base + d;
        float sum = 0;
#pragma unroll
        for (unsigned g = 0; g < 4; ++g) {
            const unsigned j = g * s.width + i;
            sum += normalized[j] * (1.f / (1.f + expf(-gate[g][d])));
        }
        const float v = sum / s.count;
        mixed[i] = v;
        if constexpr (Quantize)
            up_quantize_value<T == quant::Type::iq4>(v, next, i);
    }
}
} // namespace
} // namespace minfer::residual
