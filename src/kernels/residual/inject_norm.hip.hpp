#pragma once

#include "kernels/norm/norm.hpp"
#include "kernels/quant/activation.hip.hpp"
#include "kernels/common/reduction.hip.hpp"
#include "kernels/common/bf16.hip.hpp"
#include <hip/hip_runtime.h>

namespace minfer::residual {
namespace {
template <unsigned Width, bool WriteNorm = true>
__global__ __launch_bounds__(256, 2)
void inject_normalize_grouped(Groups s, unsigned tokens, const float *input_injection,
                              const float *block, float *residual, const float *weight,
                              float *output, quant::Activations x, const uint16_t *peer,
                              float *inv_out) {
    static_assert(Width % 128 == 0);
    __shared__ float sum[Width];
    const unsigned tid = threadIdx.x;
    const unsigned token = blockIdx.x;
    const uint16_t *prow = peer ? peer + size_t(token) * Width : nullptr;
    for (unsigned i = tid; i < Width; i += 256) {
        float b = block[size_t(token) * Width + i];
        if (prow)
            b = unpack_bf16(pack_bf16(b)) + unpack_bf16(prow[i]);
        sum[i] = b;
    }
    __syncthreads();
    const unsigned group = tid / 64;
    const unsigned lane = tid % 64;
    const unsigned base = (token * s.count + group) * Width + lane;
    const unsigned affine = group * Width + lane;
    const float sig = 1.f / (1.f + expf(-input_injection[token * s.count + group]));
    const float coeff = 2.f * sig;
    float values[Width / 64];
    float squares = 0;
#pragma unroll
    for (unsigned j = 0; j < Width / 64; ++j) {
        const unsigned local = lane + j * 64;
        const unsigned i = base + j * 64;
        const float v = residual[i] + coeff * sum[local];
        residual[i] = v;
        values[j] = v;
        squares = fmaf(v, v, squares);
    }
    const float inv = rsqrtf(wave_sum(squares) / s.width + s.epsilon);
    if (inv_out && lane == 0)
        inv_out[token * s.count + group] = inv;
    const unsigned half = lane & ~31u;
    const unsigned sub = lane & 31u;
#pragma unroll
    for (unsigned j = 0; j < Width / 64; ++j) {
        const float v = values[j] * inv * weight[affine + j * 64];
        if constexpr (WriteNorm)
            output[base + j * 64] = v;
        const unsigned k0 = group * Width + j * 64 + half;
        const size_t gi = (size_t(k0 / 128) * tokens + token) * 128 + (k0 % 128) + sub;
        quant::quantize_value(v, x, gi);
    }
}

// Bitwise-exact optimized kernel for inject_rms_norm_grouped<2048>. It keeps
// the original 64-lane group ownership and sequential per-lane square order,
// but transposes each half-wave's normalized values through an XOR-swizzled
// 16 KiB LDS buffer in two 16-block phases. Each 32-value quantization block
// is then shared by two lanes (one 32-lane xor shuffle for the peak) and
// written as packed uint4/dword stores, replacing the original five-step
// cross-lane peak reduction and per-byte stores. Shared memory aliases the
// 8 KiB injection block staging only after pass 1, so the static footprint is
// 16 KiB. Restrict pointers let the compiler batch weight loads and residual
// writes instead of serializing around potential aliasing.
template <unsigned Width, bool WriteNorm = true, bool VecLoad = false>
__global__ __launch_bounds__(256, 2)
void inject_normalize_grouped_optimized(Groups s, unsigned tokens,
                                        const float *__restrict__ input_injection,
                                        const float *__restrict__ block,
                                        float *__restrict__ residual,
                                        const float *__restrict__ weight,
                                        float *__restrict__ output, quant::Activations x,
                                        const uint16_t *__restrict__ peer, float *__restrict__ inv_out) {
    static_assert(Width == 2048);
    int8_t *__restrict__ out_values = x.values;
    float *__restrict__ out_scales = x.scales;
    __shared__ alignas(16) union {
        float sum[Width];
        float xpose[Width * 2];
    } sm;
    const unsigned tid = threadIdx.x;
    const unsigned token = blockIdx.x;
    const uint16_t *prow = peer ? peer + size_t(token) * Width : nullptr;
    if constexpr (VecLoad) {
        const auto *block4 = reinterpret_cast<const float4 *>(block + size_t(token) * Width);
        auto *sum4 = reinterpret_cast<float4 *>(sm.sum);
        if (prow) {
            const auto *peer8 = reinterpret_cast<const uint2 *>(prow);
#pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
                const unsigned v = tid + k * 256;
                const float4 b = block4[v];
                const uint2 p = peer8[v];
                const uint16_t p0 = uint16_t(p.x & 0xffffu), p1 = uint16_t(p.x >> 16);
                const uint16_t p2 = uint16_t(p.y & 0xffffu), p3 = uint16_t(p.y >> 16);
                sum4[v] = make_float4(
                    unpack_bf16(pack_bf16(b.x)) + unpack_bf16(p0),
                    unpack_bf16(pack_bf16(b.y)) + unpack_bf16(p1),
                    unpack_bf16(pack_bf16(b.z)) + unpack_bf16(p2),
                    unpack_bf16(pack_bf16(b.w)) + unpack_bf16(p3));
            }
        } else {
#pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
                const unsigned v = tid + k * 256;
                sum4[v] = block4[v];
            }
        }
    } else {
        for (unsigned i = tid; i < Width; i += 256) {
            float b = block[size_t(token) * Width + i];
            if (prow)
                b = unpack_bf16(pack_bf16(b)) + unpack_bf16(prow[i]);
            sm.sum[i] = b;
        }
    }
    __syncthreads();
    const unsigned group = tid / 64;
    const unsigned lane = tid % 64;
    const unsigned base = (token * s.count + group) * Width + lane;
    const unsigned affine = group * Width + lane;
    const float sig = 1.f / (1.f + expf(-input_injection[token * s.count + group]));
    const float coeff = 2.f * sig;
    float values[Width / 64];
    float squares = 0;
#pragma unroll
    for (unsigned j = 0; j < Width / 64; ++j) {
        const unsigned offset = j * 64;
        const float v = residual[base + offset] + coeff * sm.sum[lane + offset];
        residual[base + offset] = v;
        values[j] = v;
        squares = fmaf(v, v, squares);
    }
    const float inv = rsqrtf(wave_sum(squares) / s.width + s.epsilon);
    if (inv_out && lane == 0)
        inv_out[token * s.count + group] = inv;
    __syncthreads();
    const unsigned hw = lane / 32;
    const unsigned sub = lane & 31;
    float *mat = sm.xpose + (group * 2 + hw) * 512;
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
#pragma unroll
        for (unsigned jj = 0; jj < 16; ++jj) {
            const unsigned j = p * 16 + jj;
            const float v = values[j] * inv * weight[affine + j * 64];
            if constexpr (WriteNorm)
                output[base + j * 64] = v;
            mat[jj * 32 + (sub ^ jj)] = v;
        }
        __syncthreads();
        const unsigned b = sub & 15u;
        const unsigned hv = sub >> 4;
        const unsigned j = p * 16 + b;
        float vals[16];
#pragma unroll
        for (unsigned r = 0; r < 16; ++r) {
            const unsigned pos = hv * 16 + r;
            vals[r] = mat[b * 32 + (pos ^ b)];
        }
        float peak = 0;
#pragma unroll
        for (unsigned r = 0; r < 16; ++r)
            peak = fmaxf(peak, fabsf(vals[r]));
        peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
        const float scale = peak / 127.0f;
        const unsigned k0 = group * Width + j * 64 + hw * 32;
        const unsigned q = k0 / 128;
        const unsigned subblock = (k0 % 128) / 32;
        if (hv == 0)
            out_scales[(size_t(q) * tokens + token) * 4 + subblock] = scale;
        int8_t *dst8 = out_values + ((size_t(q) * tokens + token) * 128 + (k0 % 128) + hv * 16);
        uint32_t *dst = reinterpret_cast<uint32_t *>(dst8);
        if (scale == 0) {
#pragma unroll
            for (unsigned c = 0; c < 4; ++c)
                dst[c] = 0;
        } else {
#pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                uint32_t word = 0;
#pragma unroll
                for (unsigned r = 0; r < 4; ++r) {
                    const int8_t qv = int8_t(roundf(vals[c * 4 + r] / scale));
                    word |= uint32_t(uint8_t(qv)) << (8 * r);
                }
                dst[c] = word;
            }
        }
        if (p == 0)
            __syncthreads();
    }
}
// Decode-specialized split of the optimized kernel: one 64-thread block per
// residual group, so the four groups execute on independent CUs. The caller
// restricts this path to aligned block/weight input without a peer. Each lane keeps
// the exact same FP32 reduction order and each block keeps the exact same
// two-phase 16-block LDS transpose / 32-value quantization order.
template <unsigned Width, bool WriteNorm = true>
__global__ __launch_bounds__(64)
void inject_normalize_grouped_split(Groups s, unsigned tokens,
                                    const float *__restrict__ input_injection,
                                    const float *__restrict__ block,
                                    float *__restrict__ residual,
                                    const float *__restrict__ weight,
                                    float *__restrict__ output, quant::Activations x,
                                    float *__restrict__ inv_out) {
    static_assert(Width == 2048);
    int8_t *__restrict__ out_values = x.values;
    float *__restrict__ out_scales = x.scales;
    __shared__ union {
        float sum[Width];
        float xpose[Width / 2];
    } sm;
    __shared__ float sw[Width];
    const unsigned idx = blockIdx.x;
    const unsigned token = idx / s.count;
    const unsigned group = idx % s.count;
    const unsigned lane = threadIdx.x;
    const unsigned base = idx * Width + lane;
    const float4 *src4 =
        reinterpret_cast<const float4 *>(block + size_t(token) * Width);
    const float4 *w4 = reinterpret_cast<const float4 *>(weight + size_t(group) * Width);
    float4 *dst4 = reinterpret_cast<float4 *>(sm.sum);
    float4 *sw4 = reinterpret_cast<float4 *>(sw);
#pragma unroll
    for (unsigned i = lane; i < Width / 4; i += 64) {
        dst4[i] = src4[i];
        sw4[i] = w4[i];
    }
    __syncthreads();
    const float sig = 1.f / (1.f + expf(-input_injection[idx]));
    const float coeff = 2.f * sig;
    float values[Width / 64];
    float squares = 0;
#pragma unroll
    for (unsigned j = 0; j < Width / 64; ++j) {
        const unsigned offset = j * 64;
        const float v = residual[base + offset] + coeff * sm.sum[lane + offset];
        residual[base + offset] = v;
        values[j] = v;
        squares = fmaf(v, v, squares);
    }
    const float inv = rsqrtf(wave_sum(squares) / s.width + s.epsilon);
    if (inv_out && lane == 0)
        inv_out[idx] = inv;
    __syncthreads();
    const unsigned hw = lane / 32;
    const unsigned sub = lane & 31;
    float *mat = sm.xpose + hw * 512;
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
#pragma unroll
        for (unsigned jj = 0; jj < 16; ++jj) {
            const unsigned j = p * 16 + jj;
            const float v = values[j] * inv * sw[lane + j * 64];
            if constexpr (WriteNorm)
                output[base + j * 64] = v;
            mat[jj * 32 + (sub ^ jj)] = v;
        }
        __syncthreads();
        const unsigned b = sub & 15u;
        const unsigned hv = sub >> 4;
        const unsigned j = p * 16 + b;
        float vals[16];
#pragma unroll
        for (unsigned r = 0; r < 16; ++r) {
            const unsigned pos = hv * 16 + r;
            vals[r] = mat[b * 32 + (pos ^ b)];
        }
        float peak = 0;
#pragma unroll
        for (unsigned r = 0; r < 16; ++r)
            peak = fmaxf(peak, fabsf(vals[r]));
        peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
        const float scale = peak / 127.0f;
        const unsigned k0 = group * Width + j * 64 + hw * 32;
        const unsigned q = k0 / 128;
        const unsigned subblock = (k0 % 128) / 32;
        if (hv == 0)
            out_scales[(size_t(q) * tokens + token) * 4 + subblock] = scale;
        int8_t *dst8 = out_values + ((size_t(q) * tokens + token) * 128 + (k0 % 128) + hv * 16);
        uint32_t *dst = reinterpret_cast<uint32_t *>(dst8);
        if (scale == 0) {
#pragma unroll
            for (unsigned c = 0; c < 4; ++c)
                dst[c] = 0;
        } else {
#pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                uint32_t word = 0;
#pragma unroll
                for (unsigned r = 0; r < 4; ++r) {
                    const int8_t qv = int8_t(roundf(vals[c * 4 + r] / scale));
                    word |= uint32_t(uint8_t(qv)) << (8 * r);
                }
                dst[c] = word;
            }
        }
        if (p == 0)
            __syncthreads();
    }
}

// Token-major for verification, equivalent to grouped layout for a single token.
// Eight waves update four channels per lane. Only the sum of squares needs
// the original wave's strided order, so share the updated row for that pass.
__global__ __launch_bounds__(512)
void inject_normalize_decode(Groups s, const float *__restrict__ injection,
                              const float *__restrict__ block, float *__restrict__ residual,
                              const float *__restrict__ weight, float *__restrict__ output,
                              quant::Activations x, float *inv_out) {
    constexpr unsigned width = 2048;
    const unsigned t = blockIdx.y;
    injection += t * 4;
    block += t * width;
    residual += t * 4 * width;
    output += t * 4 * width;
    x.values += t * 4 * width;
    x.scales += t * 4 * width / 32;
    __shared__ float4 updated[width / 4];
    __shared__ float inverse;
    const unsigned tid = threadIdx.x, group = blockIdx.x;
    const unsigned i = group * (width / 4) + tid;
    const float coeff = 2.f * (1.f / (1.f + expf(-injection[group])));
    const float4 w = reinterpret_cast<const float4 *>(weight)[i];
    const float4 v = reinterpret_cast<float4 *>(residual)[i] +
                     coeff * reinterpret_cast<const float4 *>(block)[tid];
    reinterpret_cast<float4 *>(residual)[i] = v;
    updated[tid] = v;
    __syncthreads();
    if (tid < 64) {
        float squares = 0;
#pragma unroll
        for (unsigned j = 0; j < width / 64; ++j) {
            const float value = reinterpret_cast<const float *>(updated)[tid + j * 64];
            squares = fmaf(value, value, squares);
        }
        const float inv = rsqrtf(wave_sum(squares) / s.width + s.epsilon);
        if (!tid) {
            inverse = inv;
            if (inv_out)
                inv_out[t * 4 + group] = inv;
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
} // namespace
} // namespace minfer::residual
