#pragma once

#include "kernels/moe/decode_gate_up.hip.hpp"

namespace minfer::moe {
namespace {
// A bit identifies a (token, top-8 slot) pair. Only the first occurrence
// loads the expert weights, but every result retains its original slot.
__global__ __launch_bounds__(512) void verify_routes(
    const float *logits, unsigned *ids, float *probability, unsigned long long *masks) {
    __shared__ unsigned selected[64];
    __shared__ unsigned long long owners[256];
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < 256; i += blockDim.x)
        owners[i] = 0;
    select_routes_top8_device(tid % 64, tid / 64, logits, selected, probability, nullptr);
    __syncthreads();
    const unsigned slots = blockDim.x / 8;
    if (tid < slots) {
        ids[tid] = selected[tid];
        atomicOr(&owners[selected[tid]], 1ull << tid);
    }
    __syncthreads();
    if (tid < slots) {
        const auto mask = owners[selected[tid]];
        masks[tid] = unsigned(__builtin_ctzll(mask)) == tid ? mask : 0;
    }
}

// One wave per output row and token tile. All tokens in the tile use the
// same weights. Keep the FP32 router's lane order and the shared expert's
// eight independent FMA chains identical to single-token decode.
template<unsigned Tile>
__global__ __launch_bounds__(64) void verify_router_shared(
    quant::Binding router, quant::Binding gate, quant::Binding sg, quant::Binding su,
    const float *input, quant::Activations x, float *logits, float *shared_logits, float *shared,
    unsigned tokens) {
    constexpr unsigned rows = 256, blocks = 64;
    const unsigned first = blockIdx.y * Tile, lane = threadIdx.x;
    if (blockIdx.x >= rows) {
        const unsigned row = blockIdx.x - rows;
        const auto *w = reinterpret_cast<const float *>(row < rows
            ? router.payload + row * router.layout.payload_stride : gate.payload);
        float sums[Tile]{};
#pragma unroll 4
        for (unsigned i = lane; i < 2048; i += 64) {
            const float weight = w[i];
#pragma unroll
            for (unsigned j = 0; j < Tile; ++j) {
                const unsigned t = min(first + j, tokens - 1);
                sums[j] = __fmaf_rn(input[t * 2048 + i], weight, sums[j]);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < Tile; ++j) {
            const float sum = wave_sum(sums[j]);
            if (!lane && first + j < tokens) {
                if (row < rows)
                    logits[(first + j) * rows + row] = sum;
                else
                    shared_logits[first + j] = sum;
            }
        }
        return;
    }
    const unsigned row = blockIdx.x;
    const auto g = reinterpret_cast<const quant::Int8Block *>(sg.payload + row * sg.layout.payload_stride)[lane];
    const auto u = reinterpret_cast<const quant::Int8Block *>(su.payload + row * su.layout.payload_stride)[lane];
    const float gs = quant::fp16(reinterpret_cast<const uint16_t *>(sg.scales)[row * blocks + lane]);
    const float us = quant::fp16(reinterpret_cast<const uint16_t *>(su.scales)[row * blocks + lane]);
    __shared__ float4 terms[Tile][blocks + 8];
#pragma unroll
    for (unsigned j = 0; j < Tile; ++j) {
        const unsigned i = min(first + j, tokens - 1) * blocks + lane;
        const auto v = reinterpret_cast<const quant::Int8Block *>(x.values)[i];
        terms[j][lane] = make_float4(float(quant::dot32(g, v)), float(quant::dot32(u, v)),
                                     gs * x.scales[i], us * x.scales[i]);
    }
    __syncthreads();
    const unsigned j = lane / 8, chain = lane % 8;
    if (j < Tile && first + j < tokens) {
        float gate_sum = 0, up_sum = 0;
#pragma unroll
        for (unsigned b = 0; b < 8; ++b) {
            const auto term = terms[j][chain + 8 * b];
            gate_sum = __fmaf_rn(term.x, term.z, gate_sum);
            up_sum = __fmaf_rn(term.y, term.w, up_sum);
        }
#pragma unroll
        for (int offset = 4; offset; offset /= 2) {
            gate_sum += __shfl_down(gate_sum, offset, 8);
            up_sum += __shfl_down(up_sum, offset, 8);
        }
        if (!chain)
            shared[(first + j) * rows + row] =
                quant::swiglu_policy_value(gate_sum, up_sum, false, 0, 0);
    }
}

__global__ __launch_bounds__(512) void verify_gate_up(
    quant::Binding gate, quant::Binding up, quant::Activations x, const unsigned *ids,
    const unsigned long long *masks, float *routed) {
    constexpr unsigned rows = 256, blocks = 64;
    const unsigned first = blockIdx.y;
    auto mask = masks[first];
    if (!mask)
        return;
    const unsigned lane = threadIdx.x % 64, row = blockIdx.x * 8 + threadIdx.x / 64;
    const unsigned wi = ids[first] * rows + row;
    using Traits = quant::QuantTraits<quant::Type::iq4>;
    const auto gv = Traits::unpack(reinterpret_cast<const Traits::Packed *>(
        gate.payload + wi * gate.layout.payload_stride)[lane]);
    const auto uv = Traits::unpack(reinterpret_cast<const Traits::Packed *>(
        up.payload + wi * up.layout.payload_stride)[lane]);
    const auto gs = quant::fp16(reinterpret_cast<const uint16_t *>(gate.scales)[wi * blocks + lane]);
    const auto us = quant::fp16(reinterpret_cast<const uint16_t *>(up.scales)[wi * blocks + lane]);
    do {
        const unsigned slot = __builtin_ctzll(mask);
        const unsigned xi = slot / 8 * blocks + lane;
        const auto v = reinterpret_cast<const quant::Int8Block *>(x.values)[xi];
        const float scale = x.scales[xi];
        // Round the products before the first shuffle, just as in decode.
        // Otherwise HIP contracts the multiply into the first wave addition.
        float sums[] = {__fmaf_rn(float(quant::dot32(gv, v)), gs * scale, 0.f),
                        __fmaf_rn(float(quant::dot32(uv, v)), us * scale, 0.f)};
        wave_sum_first(sums);
        if (!lane)
            routed[slot * rows + row] = quant::swiglu_policy_value(sums[0], sums[1], false, 0, 0);
        mask &= mask - 1;
    } while (mask);
}
} // namespace
} // namespace minfer::moe
