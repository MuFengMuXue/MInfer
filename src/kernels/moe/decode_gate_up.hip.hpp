#pragma once

#include "kernels/moe/routing.hip.hpp"
#include "kernels/moe/gate_up_rows.hip.hpp"

namespace minfer::moe {
namespace {
// Single-stream Decode fusion: blocks [0, shared_blocks) compute the shared
// expert Q8 Gate/Up rows while one extra block's first wave executes Top-8
// selection. There is no cross-block data dependency or barrier between the
// two parts; each block follows one uniform path.
template <quant::Type T>
__global__ __launch_bounds__(512) void decode_select_shared_kernel(
    const char *__restrict__ gate_payload, size_t gate_stride,
    const uint16_t *__restrict__ gate_scales,
    const char *__restrict__ up_payload, size_t up_stride,
    const uint16_t *__restrict__ up_scales, quant::Activations input,
    quant::Activations hidden, unsigned rows, bool gelu, float gate_cap, float up_cap,
    const float *__restrict__ logits, unsigned *__restrict__ ids,
    float *__restrict__ probability, unsigned *__restrict__ order) {
    __shared__ quant::DecodeGateUpShared sm;
    const unsigned shared_blocks = (rows + 31u) / 32u;
    if (blockIdx.x < shared_blocks) {
        quant::decode_gate_up_dense_rows<T>(
            sm, gate_payload, gate_stride, gate_scales, up_payload, up_stride, up_scales, input,
            hidden, rows, blockIdx.x * 32u, gelu, gate_cap, up_cap);
        return;
    }
    if (blockIdx.x == shared_blocks && threadIdx.x < 64)
        select_routes_top8_device(threadIdx.x, 0, logits, ids, probability, order);
}

// Fuses routed and shared Gate/Up FP32 projections and Top-8 selection in one
// launch. Routed block 0 publishes the complete Top-8 ids and probabilities; every
// other routed block only finds its own slot's winner. Routed blocks process
// eight rows per slot and shared blocks use the exact 8-lane replay helper;
// both keep their original accumulation trees and only write FP32 hidden.
template <quant::Type T, bool Dpp>
__global__ __launch_bounds__(512) void decode_gate_up_pair_fp32_kernel(
    const char *__restrict__ gate_payload, size_t gate_stride,
    const uint16_t *__restrict__ gate_scales,
    const char *__restrict__ up_payload, size_t up_stride,
    const uint16_t *__restrict__ up_scales, quant::Activations input,
    float *__restrict__ routed_output, unsigned routed_rows, unsigned experts, unsigned slots,
    unsigned repeat, bool gelu, float gate_cap, float up_cap,
    const char *__restrict__ sgate_payload, size_t sgate_stride,
    const uint16_t *__restrict__ sgate_scales,
    const char *__restrict__ sup_payload, size_t sup_stride,
    const uint16_t *__restrict__ sup_scales, float *__restrict__ shared_output,
    unsigned shared_rows, bool shared_gelu, float shared_gate_cap, float shared_up_cap,
    const float *__restrict__ logits, unsigned *__restrict__ routing_ids,
    float *__restrict__ probability, unsigned *__restrict__ routing_order) {
    constexpr unsigned kblocks = 64, rows_per_block = 8;
    __shared__ quant::DecodeGateUpSmallShared sm;
    __shared__ unsigned local_ids[8];
    __shared__ float local_probability[8];
    const unsigned routed_tiles = routed_rows / rows_per_block;
    const unsigned routed_blocks = routed_tiles * slots;
    const unsigned shared_blocks = (shared_rows + rows_per_block - 1u) / rows_per_block;
    // Give shared work the first grid positions. Logical routed block 0
    // still publishes Top-8, and the slot and output order stay unchanged.
    unsigned block = blockIdx.x;
    if constexpr (Dpp)
        block = block < shared_blocks ? block + routed_blocks : block - shared_blocks;
    if (block < routed_blocks) {
        const unsigned slot = block / routed_tiles;
        const unsigned tile = block % routed_tiles;
        const unsigned tid = threadIdx.x, row_in_block = tid >> 6, lane = tid & 63;
        if (block == 0) {
            if (tid < 64)
                select_routes_top8_device(tid, 0, logits, local_ids, local_probability, nullptr);
        } else if (tid < 64) {
            const unsigned winner = select_route_slot_device<Dpp>(tid, logits, slot);
            if (tid == 0)
                local_ids[slot] = winner;
        }
        // Wave 1 can stage the input while wave 0 selects the expert.
        if (row_in_block == (Dpp ? 1u : 0u)) {
            const size_t xi = size_t(slot / repeat) * kblocks + lane;
            sm.sx[lane] = reinterpret_cast<const quant::Int8Block *>(input.values)[xi];
            sm.sxs[lane] = input.scales[xi];
        }
        __syncthreads();
        if (block == 0 && tid < 8) {
            routing_ids[tid] = local_ids[tid];
            probability[tid] = local_probability[tid];
            if (routing_order)
                routing_order[tid] = tid;
        }
        const unsigned expert = local_ids[slot];
        if (expert >= experts)
            return;
        const size_t base = size_t(expert) * routed_rows;
        const unsigned row = tile * rows_per_block + row_in_block;
        if (row >= routed_rows)
            return;
        const size_t wi = base + row;
        using Traits = quant::QuantTraits<T>;
        const auto *gate = reinterpret_cast<const typename Traits::Packed *>(
            gate_payload + wi * gate_stride);
        const auto *up =
            reinterpret_cast<const typename Traits::Packed *>(up_payload + wi * up_stride);
        const auto gv = Traits::unpack(gate[lane]);
        const auto uv = Traits::unpack(up[lane]);
        float gs = 0, us = 0;
        gs += quant::dot32(gv, sm.sx[lane]) *
              (quant::fp16(gate_scales[wi * kblocks + lane]) * sm.sxs[lane]);
        us += quant::dot32(uv, sm.sx[lane]) *
              (quant::fp16(up_scales[wi * kblocks + lane]) * sm.sxs[lane]);
        if constexpr (Dpp) {
            float sums[] = {gs, us};
            wave_sum_first(sums);
            gs = sums[0];
            us = sums[1];
        } else {
#pragma unroll
            for (int offset = 32; offset; offset /= 2) {
                gs += __shfl_down(gs, offset, 64);
                us += __shfl_down(us, offset, 64);
            }
        }
        if (lane == 0)
            routed_output[size_t(slot) * routed_rows + row] =
                quant::swiglu_policy_value(gs, us, gelu, gate_cap, up_cap);
        return;
    }
    const unsigned shared_tile = block - routed_blocks;
    if (shared_tile < shared_blocks) {
        quant::decode_gate_up_dense_fp32_rows<quant::Type::q8>(
            sm, sgate_payload, sgate_stride, sgate_scales, sup_payload, sup_stride, sup_scales,
            input, shared_output, shared_rows, shared_tile * rows_per_block, shared_gelu,
            shared_gate_cap, shared_up_cap);
    }
}
// Fused Gate/Up FP32 production and 32-value quantization. The original
// routed/shared block grids stay unchanged; each group of four blocks (32
// hidden rows) counts completions with one atomic, and the last block reads
// the staged FP32 rows and writes INT8 hidden/scales using the same
// quantize_value order as quantize_pair. Only one quantization tail is
// emitted for both routed and shared blocks.
template <quant::Type T, bool Dpp>
__global__ __launch_bounds__(512, 8) void decode_gate_up_pair_quant_kernel(
    const char *__restrict__ gate_payload, size_t gate_stride,
    const uint16_t *__restrict__ gate_scales,
    const char *__restrict__ up_payload, size_t up_stride,
    const uint16_t *__restrict__ up_scales, quant::Activations input,
    float *__restrict__ routed_output, quant::Activations routed_hidden, unsigned routed_rows,
    unsigned experts, unsigned slots, unsigned repeat, bool gelu, float gate_cap, float up_cap,
    const char *__restrict__ sgate_payload, size_t sgate_stride,
    const uint16_t *__restrict__ sgate_scales,
    const char *__restrict__ sup_payload, size_t sup_stride,
    const uint16_t *__restrict__ sup_scales, float *__restrict__ shared_output,
    quant::Activations shared_hidden, unsigned shared_rows, bool shared_gelu,
    float shared_gate_cap, float shared_up_cap, const float *__restrict__ logits,
    unsigned *__restrict__ routing_ids, float *__restrict__ probability,
    unsigned *__restrict__ routing_order, unsigned *__restrict__ counts) {
    constexpr unsigned kblocks = 64, rows_per_block = 8, rows_per_group = 32;
    __shared__ quant::DecodeGateUpSmallShared sm;
    __shared__ unsigned local_ids[8];
    __shared__ float local_probability[8];
    const unsigned tid = threadIdx.x;
    const unsigned routed_tiles = routed_rows / rows_per_block;
    const unsigned routed_blocks = routed_tiles * slots;
    const unsigned shared_blocks = (shared_rows + rows_per_block - 1u) / rows_per_block;
    unsigned block = blockIdx.x;
    if constexpr (Dpp)
        block = block < shared_blocks ? block + routed_blocks : block - shared_blocks;
    float *staging = nullptr;
    quant::Activations hidden{};
    size_t group_base = 0;
    unsigned group = 0, group_blocks = 0;
    if (block < routed_blocks) {
        const unsigned slot = block / routed_tiles;
        const unsigned tile = block % routed_tiles;
        const unsigned row_in_block = tid >> 6, lane = tid & 63;
        if (block == 0) {
            if (tid < 64)
                select_routes_top8_device(tid, 0, logits, local_ids, local_probability, nullptr);
        } else if (tid < 64) {
            const unsigned winner = select_route_slot_device<Dpp>(tid, logits, slot);
            if (tid == 0)
                local_ids[slot] = winner;
        }
        if (row_in_block == (Dpp ? 1u : 0u)) {
            const size_t xi = size_t(slot / repeat) * kblocks + lane;
            sm.sx[lane] = reinterpret_cast<const quant::Int8Block *>(input.values)[xi];
            sm.sxs[lane] = input.scales[xi];
        }
        __syncthreads();
        if (block == 0 && tid < 8) {
            routing_ids[tid] = local_ids[tid];
            probability[tid] = local_probability[tid];
            if (routing_order)
                routing_order[tid] = tid;
        }
        const unsigned expert = local_ids[slot];
        if (expert >= experts)
            return;
        const unsigned row = tile * rows_per_block + row_in_block;
        if (row >= routed_rows)
            return;
        const size_t wi = size_t(expert) * routed_rows + row;
        using Traits = quant::QuantTraits<T>;
        const auto *gate = reinterpret_cast<const typename Traits::Packed *>(
            gate_payload + wi * gate_stride);
        const auto *up =
            reinterpret_cast<const typename Traits::Packed *>(up_payload + wi * up_stride);
        const auto gv = Traits::unpack(gate[lane]);
        const auto uv = Traits::unpack(up[lane]);
        float gs = 0, us = 0;
        gs += quant::dot32(gv, sm.sx[lane]) *
              (quant::fp16(gate_scales[wi * kblocks + lane]) * sm.sxs[lane]);
        us += quant::dot32(uv, sm.sx[lane]) *
              (quant::fp16(up_scales[wi * kblocks + lane]) * sm.sxs[lane]);
        if constexpr (Dpp) {
            float sums[] = {gs, us};
            wave_sum_first(sums);
            gs = sums[0];
            us = sums[1];
        } else {
#pragma unroll
            for (int offset = 32; offset; offset /= 2) {
                gs += __shfl_down(gs, offset, 64);
                us += __shfl_down(us, offset, 64);
            }
        }
        if (lane == 0) {
            const size_t out_base = size_t(slot) * routed_rows + tile * rows_per_block;
            routed_output[out_base + row_in_block] =
                quant::swiglu_policy_value(gs, us, gelu, gate_cap, up_cap);
        }
        staging = routed_output;
        hidden = routed_hidden;
        group_base = size_t(slot) * routed_rows + (tile / 4u) * rows_per_group;
        group = slot * (routed_tiles / 4u) + tile / 4u;
        group_blocks = 4u;
    } else {
        const unsigned shared_tile = block - routed_blocks;
        if (shared_tile >= shared_blocks)
            return;
        quant::decode_gate_up_dense_fp32_rows<quant::Type::q8>(
            sm, sgate_payload, sgate_stride, sgate_scales, sup_payload, sup_stride, sup_scales,
            input, shared_output, shared_rows, shared_tile * rows_per_block, shared_gelu,
            shared_gate_cap, shared_up_cap);
        staging = shared_output;
        hidden = shared_hidden;
        group_base = size_t(shared_tile / 4u) * rows_per_group;
        group = (routed_rows / rows_per_group) * slots + shared_tile / 4u;
        group_blocks = 4u;
    }
    // Publish all eight writes through the block leader. The last RMW
    // acquires the preceding producers before the block reads their rows.
    __shared__ unsigned last;
    __syncthreads();
    if (tid == 0) {
        const unsigned old = __hip_atomic_fetch_add(&counts[group], 1u, __ATOMIC_ACQ_REL,
                                                    __HIP_MEMORY_SCOPE_AGENT);
        last = old + 1u == group_blocks;
        if (last)
            __hip_atomic_store(&counts[group], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (last && tid < rows_per_group)
        quant::quantize_value(staging[group_base + tid], hidden, group_base + tid);
}
} // namespace
} // namespace minfer::moe
