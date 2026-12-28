#pragma once
#include <hip/hip_runtime.h>
#include "kernels/quant/activation.hip.hpp"
#include "kernels/quant/dot.hip.hpp"
#include "kernels/quant/traits.hip.hpp"
#include "kernels/common/swiglu.hip.hpp"
#include "kernels/common/softcap.hip.hpp"

namespace minfer::quant {

__device__ __forceinline__ float swiglu_policy_value(float gate, float up, bool gelu,
                                                      float gate_cap, float up_cap) {
    if (!gelu) {
        if (!gate_cap && !up_cap)
            return swiglu_value(gate, up);
        return swiglu_value(softcap_value(gate, gate_cap), softcap_value(up, up_cap));
    }
    const float x = softcap_value(gate, gate_cap);
    const float y = softcap_value(up, up_cap);
    return 0.5f * x * (1.f + tanhf(0.79788456f * x * (1.f + 0.044715f * x * x))) * y;
}

// Shared LDS scratch for decode dense/shared Gate/Up. The same layout is used
// by the standalone kernel and by model kernels that schedule these rows on a
// subset of their blocks.
struct DecodeGateUpShared {
    static constexpr unsigned kblocks = 64;
    static constexpr unsigned rows_per_block = 32;
    static constexpr unsigned lanes = 16;
    Int8Block sx[kblocks];
    float sxs[kblocks];
    float values[rows_per_block];
    int gterms[rows_per_block * kblocks];
    int uterms[rows_per_block * kblocks];
    uint16_t gscales[rows_per_block * kblocks];
    uint16_t uscales[rows_per_block * kblocks];
};

// Compute one 32-row block of dense/shared decode Gate/Up:
// workers compute all 64 integer block dots and stage them with the FP16
// weight scales in LDS; the first eight chain lanes replay the original
// lane=b%8, b+=8 accumulation order (explicit FMA with the rounded scale
// product), reduce<8>, activation policy, and 32-value quantization exactly.
// All 512 threads of the block must call this function together.
template <Type T>
__device__ __forceinline__ void decode_gate_up_dense_rows(
    DecodeGateUpShared &sm,
    const char *__restrict__ gate_payload, size_t gate_stride,
    const uint16_t *__restrict__ gate_scales,
    const char *__restrict__ up_payload, size_t up_stride,
    const uint16_t *__restrict__ up_scales,
    Activations input, Activations hidden, unsigned rows, unsigned row_base,
    bool gelu, float gate_cap, float up_cap) {
    using Traits = QuantTraits<T>;
    using Packed = typename Traits::Packed;
    constexpr unsigned kblocks = DecodeGateUpShared::kblocks;
    constexpr unsigned rows_per_block = DecodeGateUpShared::rows_per_block;
    constexpr unsigned Lanes = DecodeGateUpShared::lanes;
    const unsigned tid = threadIdx.x;
    for (unsigned b = tid; b < kblocks; b += 32 * Lanes) {
        sm.sx[b] = reinterpret_cast<const Int8Block *>(input.values)[b];
        sm.sxs[b] = input.scales[b];
    }
    __syncthreads();
    const unsigned row_local = tid / Lanes;
    const unsigned helper = tid % Lanes;
    const unsigned row = row_base + row_local;
    if (row < rows) {
        const size_t wi = row;
        const auto *gate = reinterpret_cast<const Packed *>(gate_payload + wi * gate_stride);
        const auto *up = reinterpret_cast<const Packed *>(up_payload + wi * up_stride);
        const unsigned swz = (row_local * 8u) & (kblocks - 1);
        for (unsigned b = helper; b < kblocks; b += Lanes) {
            const auto gv = Traits::unpack(gate[b]);
            const auto uv = Traits::unpack(up[b]);
            const unsigned idx = row_local * kblocks + ((b + swz) & (kblocks - 1));
            sm.gterms[idx] = dot32(gv, sm.sx[b]);
            sm.uterms[idx] = dot32(uv, sm.sx[b]);
            sm.gscales[idx] = gate_scales[wi * kblocks + b];
            sm.uscales[idx] = up_scales[wi * kblocks + b];
        }
    }
    __syncthreads();
    if (tid < rows_per_block * 8) {
        const unsigned owner_row = tid >> 3;
        const unsigned chain = tid & 7u;
        const size_t wi = size_t(row_base) + owner_row;
        if (wi < rows) {
            const unsigned swz = (owner_row * 8u) & (kblocks - 1);
            float gs = 0, us = 0;
#pragma unroll 1
            for (unsigned b = chain; b < kblocks; b += 8) {
                const unsigned idx = owner_row * kblocks + ((b + swz) & (kblocks - 1));
                const float gscale = fp16(sm.gscales[idx]) * sm.sxs[b];
                const float uscale = fp16(sm.uscales[idx]) * sm.sxs[b];
                gs = __fmaf_rn(float(sm.gterms[idx]), gscale, gs);
                us = __fmaf_rn(float(sm.uterms[idx]), uscale, us);
            }
#pragma unroll
            for (int offset = 4; offset; offset /= 2) {
                gs += __shfl_down(gs, offset, 8);
                us += __shfl_down(us, offset, 8);
            }
            if (chain == 0)
                sm.values[owner_row] = swiglu_policy_value(gs, us, gelu, gate_cap, up_cap);
        }
    }
    __syncthreads();
    if (tid < 32) {
        const size_t i = size_t(row_base) + tid;
        if (i < size_t(rows))
            quantize_value(sm.values[tid], hidden, i);
    }
}

// Same exact 8-lane replay as decode_gate_up_dense_rows, but a configurable
// number of rows per block and 64 worker lanes per row (one K block per lane),
// writing FP32 hidden values so quantization can use a separate grid.
struct DecodeGateUpSmallShared {
    static constexpr unsigned kblocks = 64;
    static constexpr unsigned rows_per_block = 8;
    static constexpr unsigned lanes = 64;
    Int8Block sx[kblocks];
    float sxs[kblocks];
    int gterms[rows_per_block * kblocks];
    int uterms[rows_per_block * kblocks];
    uint16_t gscales[rows_per_block * kblocks];
    uint16_t uscales[rows_per_block * kblocks];
    float values[rows_per_block];
};

template <Type T>
__device__ __forceinline__ void decode_gate_up_dense_fp32_rows(
    DecodeGateUpSmallShared &sm,
    const char *__restrict__ gate_payload, size_t gate_stride,
    const uint16_t *__restrict__ gate_scales,
    const char *__restrict__ up_payload, size_t up_stride,
    const uint16_t *__restrict__ up_scales,
    Activations input, float *__restrict__ output, unsigned rows, unsigned row_base,
    bool gelu, float gate_cap, float up_cap) {
    using Traits = QuantTraits<T>;
    using Packed = typename Traits::Packed;
    constexpr unsigned kblocks = DecodeGateUpSmallShared::kblocks;
    constexpr unsigned rows_per_block = DecodeGateUpSmallShared::rows_per_block;
    const unsigned tid = threadIdx.x;
    if (tid < kblocks) {
        sm.sx[tid] = reinterpret_cast<const Int8Block *>(input.values)[tid];
        sm.sxs[tid] = input.scales[tid];
    }
    __syncthreads();
    const unsigned row_local = tid / 64u;
    const unsigned helper = tid % 64u;
    const unsigned row = row_base + row_local;
    if (row_local < rows_per_block && row < rows) {
        const size_t wi = row;
        const auto *gate = reinterpret_cast<const Packed *>(gate_payload + wi * gate_stride);
        const auto *up = reinterpret_cast<const Packed *>(up_payload + wi * up_stride);
        const unsigned swz = (row_local * 8u) & (kblocks - 1);
        const unsigned b = helper;
        const unsigned idx = row_local * kblocks + ((b + swz) & (kblocks - 1));
        sm.gterms[idx] = dot32(Traits::unpack(gate[b]), sm.sx[b]);
        sm.uterms[idx] = dot32(Traits::unpack(up[b]), sm.sx[b]);
        sm.gscales[idx] = gate_scales[wi * kblocks + b];
        sm.uscales[idx] = up_scales[wi * kblocks + b];
    }
    __syncthreads();
    if (tid < rows_per_block * 8) {
        const unsigned owner_row = tid >> 3;
        const unsigned chain = tid & 7u;
        if (row_base + owner_row < rows) {
            const unsigned swz = (owner_row * 8u) & (kblocks - 1);
            float gs = 0, us = 0;
#pragma unroll 1
            for (unsigned b = chain; b < kblocks; b += 8) {
                const unsigned idx = owner_row * kblocks + ((b + swz) & (kblocks - 1));
                const float gscale = fp16(sm.gscales[idx]) * sm.sxs[b];
                const float uscale = fp16(sm.uscales[idx]) * sm.sxs[b];
                gs = __fmaf_rn(float(sm.gterms[idx]), gscale, gs);
                us = __fmaf_rn(float(sm.uterms[idx]), uscale, us);
            }
#pragma unroll
            for (int offset = 4; offset; offset /= 2) {
                gs += __shfl_down(gs, offset, 8);
                us += __shfl_down(us, offset, 8);
            }
            if (chain == 0)
                sm.values[owner_row] = swiglu_policy_value(gs, us, gelu, gate_cap, up_cap);
        }
    }
    __syncthreads();
    if (tid < rows_per_block) {
        const unsigned row = row_base + tid;
        if (row < rows)
            output[row] = sm.values[tid];
    }
}

} // namespace minfer::quant
