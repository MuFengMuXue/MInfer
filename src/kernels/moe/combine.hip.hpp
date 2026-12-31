#pragma once

#include "kernels/gemm/matmul.hpp"
#include "kernels/common/bf16.hip.hpp"
#include "kernels/quant/dot.hip.hpp"
#include <hip/hip_runtime.h>

namespace minfer::moe {
namespace {
__global__ void combine(const float *partial, const float *probability, float *output,
                        unsigned width, unsigned k, float *peer, bool peer_bf16) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width)
        return;
    const unsigned base = blockIdx.y * k;
    float sum = 0;
    for (unsigned i = base; i < base + k; ++i)
        sum += probability[i] * partial[size_t(i) * width + col];
    const size_t index = size_t(blockIdx.y) * width + col;
    output[index] = sum;
    if (peer_bf16)
        reinterpret_cast<uint16_t *>(peer)[index] = pack_bf16(sum);
    else if (peer)
        peer[index] = sum;
}

__global__ void add_shared(const float *shared, const float *logits, float *output, unsigned width,
                           float *peer, bool peer_bf16) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < width) {
        const size_t i = size_t(blockIdx.y) * width + col;
        const float gate = logits ? 1.f / (1.f + expf(-logits[blockIdx.y])) : 1.f;
        const float sum = output[i] + shared[i] * gate;
        output[i] = sum;
        if (peer_bf16)
            reinterpret_cast<uint16_t *>(peer)[i] = pack_bf16(sum);
        else if (peer)
            peer[i] = sum;
    }
}

// Decode shared expert Down (Q8_0, 8-lane row chain) followed by routed
// combine and gated add_shared in the original FP32 order. Each lane keeps
// the old gemv<Q8, Width=8> block loop and shfl_down tree; lane 0 performs
// the serial slot accumulation and final shared gate.
__global__ __launch_bounds__(128) void shared_down_combine(
    quant::Binding down, quant::Activations hidden, const float *partial,
    const float *probability, const float *logits, unsigned width, unsigned top_k,
    float *output, float *peer, bool peer_bf16) {
    constexpr unsigned lane_width = 8;
    const unsigned lane = threadIdx.x & (lane_width - 1);
    const unsigned col = blockIdx.x * (128 / lane_width) + threadIdx.x / lane_width;
    if (col >= width)
        return;
    const auto &l = down.layout;
    const unsigned blocks = unsigned(l.k / 32);
    const auto *payload = down.payload + size_t(col) * l.payload_stride;
    const auto *scales = reinterpret_cast<const uint16_t *>(down.scales);
    const auto *xblocks = reinterpret_cast<const quant::Int8Block *>(hidden.values);
    float sum = 0;
    for (unsigned b = lane; b < blocks; b += lane_width) {
        const auto values = reinterpret_cast<const quant::Int8Block *>(payload)[b];
        const float scale = quant::fp16(scales[size_t(col) * blocks + b]) * hidden.scales[b];
        sum += quant::dot32(values, xblocks[b]) * scale;
    }
#pragma unroll
    for (int offset = lane_width / 2; offset; offset /= 2)
        sum += __shfl_down(sum, offset, lane_width);
    if (lane == 0) {
        float combined = 0;
        for (unsigned i = 0; i < top_k; ++i)
            combined = __fmaf_rn(probability[i], partial[size_t(i) * width + col], combined);
        const float gate = logits ? 1.f / (1.f + expf(-logits[0])) : 1.f;
        const float total = __fmaf_rn(sum, gate, combined);
        output[col] = total;
        if (peer_bf16)
            reinterpret_cast<uint16_t *>(peer)[col] = pack_bf16(total);
        else if (peer)
            peer[col] = total;
    }
}

// K=256: eight lanes cover one row. Keep the same scale rounding and
// reduction tree as decode_down (routed) and shared_down_combine (shared).
template <quant::Type T>
__device__ __forceinline__ float down_row_256(const quant::Binding &w, quant::Activations x,
                                              unsigned row, unsigned slot, unsigned lane) {
    using Traits = quant::QuantTraits<T>;
    const auto *payload = w.payload + size_t(row) * w.layout.payload_stride;
    const auto packed = reinterpret_cast<const typename Traits::Packed *>(payload)[lane];
    const auto *scales = reinterpret_cast<const uint16_t *>(w.scales);
    const unsigned bi = slot * 8 + lane;
    const float scale = quant::fp16(scales[size_t(row) * 8 + lane]) * x.scales[bi];
    const auto input = reinterpret_cast<const quant::Int8Block *>(x.values)[bi];
    float sum = 0;
    sum += quant::dot32(Traits::unpack(packed), input) * scale;
    if constexpr (T == quant::Type::iq4) {
        // decode_down preserves the three zero partners of the old wave64 tree.
        sum = __fadd_rn(sum, 0.f);
        sum = __fadd_rn(sum, 0.f);
        sum = __fadd_rn(sum, 0.f);
    }
#pragma unroll
    for (int offset = 4; offset; offset /= 2)
        sum += __shfl_down(sum, offset, 8);
    return sum;
}

// Each block owns eight output columns. Waves 0..7 project one routed
// slot each, while wave 8 projects the shared expert and merges in slot order.
template<bool Verify = false>
__global__ __launch_bounds__(576) void decode_down_combine(
    quant::Binding routed, quant::Binding shared, quant::Activations routed_hidden,
    quant::Activations shared_hidden, const unsigned *ids, const float *probability,
    const float *logits, unsigned width, float *output, float *peer, bool peer_bf16) {
    if constexpr (Verify) {
        const unsigned t = blockIdx.y;
        ids += t * 8;
        probability += t * 8;
        logits += t;
        output += t * width;
        routed_hidden.values += t * 2048;
        routed_hidden.scales += t * 64;
        shared_hidden.values += t * 256;
        shared_hidden.scales += t * 8;
    }
    __shared__ float partial[8][8];
    const unsigned slot = threadIdx.x / 64, lane = threadIdx.x % 8;
    const unsigned sub = threadIdx.x / 8 % 8;
    const unsigned col = blockIdx.x * 8 + sub;
    float sum = 0;
    if (slot < 8) {
        const unsigned row = ids[slot] * width + col;
        const float value = down_row_256<quant::Type::iq4>(routed, routed_hidden, row, slot, lane);
        if (!lane)
            partial[slot][sub] = value;
    } else {
        sum = down_row_256<quant::Type::q8>(shared, shared_hidden, col, 0, lane);
    }
    __syncthreads();
    if (slot == 8 && !lane) {
        float combined = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            combined = __fmaf_rn(probability[i], partial[i][sub], combined);
        const float gate = logits ? 1.f / (1.f + expf(-logits[0])) : 1.f;
        const float total = __fmaf_rn(sum, gate, combined);
        output[col] = total;
        if (peer_bf16)
            reinterpret_cast<uint16_t *>(peer)[col] = pack_bf16(total);
        else if (peer)
            peer[col] = total;
    }
}

constexpr unsigned reduce_width = 2048, reduce_k = 8;
// Full-width BF16 uses 1024 threads x 2 columns so each warp issues fully coalesced
// 8-byte partial loads, 8-byte local float2 stores and 4-byte peer stores.
// FP32 keeps 512 threads x 4 columns with one 16-byte store per lane.
template <bool Bf16> constexpr unsigned reduce_columns = Bf16 ? 2 : 4;

// Four adjacent columns per lane for FP32 or a half-width BF16 publication.
template <bool Bf16>
__device__ __forceinline__ void reduce_four(const float *partial, const float *probability,
                                            const float *logits, float *output, float *peer,
                                            unsigned t) {
    constexpr unsigned width = reduce_width, top_k = reduce_k;
    constexpr unsigned columns = reduce_columns<false>;
    static_assert(columns == 4);
    const unsigned col = threadIdx.x * columns;
    const unsigned i = t * width + col;
    const float gate = logits ? 1.f / (1.f + expf(-logits[t])) : 1.f;
    float4 acc{};
#pragma unroll
    for (unsigned k = 0; k < top_k; ++k) {
        const unsigned slot = t * top_k + k;
        const float p = probability[slot];
        const auto *row =
            reinterpret_cast<const float4 *>(partial + size_t(slot) * width + col);
        const auto v = *row;
        acc.x += p * v.x;
        acc.y += p * v.y;
        acc.z += p * v.z;
        acc.w += p * v.w;
    }
    const auto *local = reinterpret_cast<const float4 *>(output + i);
    const auto v = *local;
    acc.x += v.x * gate;
    acc.y += v.y * gate;
    acc.z += v.z * gate;
    acc.w += v.w * gate;
    *reinterpret_cast<float4 *>(output + i) = acc;
    if constexpr (Bf16) {
        const unsigned xy = unsigned(pack_bf16(acc.x)) | (unsigned(pack_bf16(acc.y)) << 16);
        const unsigned zw = unsigned(pack_bf16(acc.z)) | (unsigned(pack_bf16(acc.w)) << 16);
        reinterpret_cast<uint2 *>(peer)[i / 4] = make_uint2(xy, zw);
    } else {
        *reinterpret_cast<float4 *>(peer + i) = acc;
    }
}

// Bound the auxiliary grid so the other stream can dispatch Down concurrently.
__global__ void reduce_shared_slice(const float *__restrict__ partial,
                                   const float *__restrict__ probability, const float *logits,
                                   float *__restrict__ output, float *__restrict__ peer,
                                   unsigned tokens) {
    for (unsigned t = blockIdx.x; t < tokens; t += gridDim.x)
        reduce_four<true>(partial, probability, logits, output, peer, t);
}

// One block owns a token. Down already restored token-major top-k order.
// Shared Down writes directly to output, so each thread consumes its own
// shared values before replacing them with the local FP32 partial.
template <bool Bf16>
__global__ void reduce_shared(const float *__restrict__ partial,
                              const float *__restrict__ probability, const float *logits,
                              float *__restrict__ output, float *__restrict__ peer) {
    constexpr unsigned width = reduce_width, top_k = reduce_k;
    const unsigned t = blockIdx.x;
    if constexpr (Bf16) {
        constexpr unsigned columns = reduce_columns<true>;
        static_assert(columns == 2);
        const unsigned col = threadIdx.x * columns;
        const unsigned i = t * width + col;
        const float gate = logits ? 1.f / (1.f + expf(-logits[t])) : 1.f;
        float2 acc{};
#pragma unroll
        for (unsigned k = 0; k < top_k; ++k) {
            const unsigned slot = t * top_k + k;
            const float p = probability[slot];
            const auto *row =
                reinterpret_cast<const float2 *>(partial + size_t(slot) * width + col);
            const auto v = *row;
            acc.x += p * v.x;
            acc.y += p * v.y;
        }
        const auto *local = reinterpret_cast<const float2 *>(output + i);
        const auto v = *local;
        acc.x += v.x * gate;
        acc.y += v.y * gate;
        *reinterpret_cast<float2 *>(output + i) = acc;
        const unsigned packed =
            unsigned(pack_bf16(acc.x)) | (unsigned(pack_bf16(acc.y)) << 16);
        reinterpret_cast<unsigned *>(peer)[i / 2] = packed;
    } else {
        reduce_four<false>(partial, probability, logits, output, peer, t);
    }
}
} // namespace
} // namespace minfer::moe
