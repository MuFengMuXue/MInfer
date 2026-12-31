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

// The shared expert does not depend on routing. Run its Q8 rows alongside
// both FP32 projections and preserve the decode FMA chain in each lane.
__global__ __launch_bounds__(512) void verify_router_shared(
    quant::Binding router, quant::Binding gate, quant::Binding sg, quant::Binding su,
    const float *input, quant::Activations x, float *logits, float *shared_logits, float *shared) {
    constexpr unsigned rows = 256, blocks = 64;
    const unsigned task = blockIdx.y;
    if (blockIdx.x < 32) {
        __shared__ quant::DecodeGateUpSmallShared sm;
        quant::decode_gate_up_dense_fp32_rows<quant::Type::q8>(
            sm, sg.payload, sg.layout.payload_stride, reinterpret_cast<const uint16_t *>(sg.scales),
            su.payload, su.layout.payload_stride, reinterpret_cast<const uint16_t *>(su.scales),
            {x.values + task * 2048, x.scales + task * blocks}, shared + task * rows, rows,
            blockIdx.x * 8, false, 0, 0);
        return;
    }
    const unsigned row = (blockIdx.x - 32) * 8 + threadIdx.x / 64;
    if (row > 256)
        return;
    const auto *w = reinterpret_cast<const float *>(row < 256
        ? router.payload + row * router.layout.payload_stride : gate.payload);
    const unsigned lane = threadIdx.x % 64;
    float sum = 0;
#pragma unroll
    for (unsigned i = lane; i < 2048; i += 64)
        sum = __fmaf_rn(input[task * 2048 + i], w[i], sum);
    sum = wave_sum(sum);
    if (!lane) {
        if (row < 256)
            logits[task * 256 + row] = sum;
        else
            shared_logits[task] = sum;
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
