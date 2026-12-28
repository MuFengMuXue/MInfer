#pragma once

#include "kernels/moe/grouped.hip.hpp"
#include "kernels/moe/gate_up_rows.hip.hpp"
#include "kernels/common/reduction.hip.hpp"

namespace minfer::quant {
namespace {
// Eight lanes per row retain the grouped GEMM dot products and reduction tree.
// Stage all eight routed inputs once for 32 rows of both projections.
constexpr unsigned geglu_blocks = 88;
__global__ __launch_bounds__(256, 2)
void fused_geglu(Matrix gate, Matrix up, Activations input, Activations hidden, Routing g) {
    using Traits = QuantTraits<Type::iq4>;
    constexpr unsigned cols = ExpertTile::wide_columns;
    static_assert(cols == 8 && group == 8);
    const auto tile = g.wide_tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned tid = threadIdx.x, lane = tid % 8;
    const unsigned first = blockIdx.x * 32;
    const unsigned expert = g.ids[g.order[tile.first]];
    const unsigned row = tid / 8;
    const unsigned wi = expert * gate.rows + first + row;
    const auto *blocks = reinterpret_cast<const Int8Block *>(input.values);
    __shared__ WidePanel<1> panel[3];
    const unsigned col = tid / 32;
    // Pad with the last valid slot. Only real columns store results.
    const unsigned token = g.order[tile.first + min(col, tile.count - 1)] / g.repeat;
#pragma unroll
    for (unsigned part = 0; part < 3; ++part) {
        const unsigned k = part * 32 + tid % 32;
        if (k < geglu_blocks) {
            const unsigned j = token * geglu_blocks + k;
            panel[part].put(tid, blocks[j], input.scales[j]);
        }
    }
    __syncthreads();
    float a[cols]{}, b[cols]{};
#pragma unroll 1
    for (unsigned i = lane; i < geglu_blocks; i += 8) {
        const auto x = Traits::unpack(gate.load<Traits::Packed>(wi, i));
        const auto y = Traits::unpack(up.load<Traits::Packed>(wi, i));
        const float sx = fp16(gate.scales[size_t(wi) * geglu_blocks + i]);
        const float sy = fp16(up.scales[size_t(wi) * geglu_blocks + i]);
#pragma unroll
        for (unsigned c = 0; c < cols; ++c) {
            const unsigned j = c * 32 + i % 32;
            const auto v = panel[i / 32].get(j);
            const float s = panel[i / 32].scales[j];
            a[c] += dot32(x, v) * (sx * s);
            b[c] += dot32(y, v) * (sy * s);
            // Bound the number of live LDS reads on gfx906.
            if (c % 2 == 1)
                __builtin_amdgcn_sched_barrier(0);
        }
    }
    // Transpose into complete 32-value quantization groups.
    __shared__ float pairs[2][cols][32];
#pragma unroll
    for (unsigned c = 0; c < cols; ++c) {
        const float l = reduce_eight_first(a[c]);
        const float r = reduce_eight_first(b[c]);
        if (!lane) {
            pairs[0][c][row] = l;
            pairs[1][c][row] = r;
        }
    }
    __syncthreads();
    const unsigned c = tid / 32, offset = tid % 32;
    if (c < tile.count) {
        const unsigned slot = g.order[tile.first + c];
        const float value = swiglu_policy_value(pairs[0][c][offset], pairs[1][c][offset], true, 0, 0);
        quantize_value(value, hidden, size_t(slot) * gate.rows + first + offset);
    }
}

// One workgroup produces one complete 32-value activation block for each
// routed slot. Keep 64 K lanes. A 16-slot group uses eight waves to
// cover 16 independent quantization groups with the same epilogue.
constexpr unsigned expert_blocks = 64;
template <unsigned Columns>
constexpr unsigned expert_threads = Columns == ExpertTile::long_columns ? 512 : 256;

template <Type T, unsigned Columns, unsigned Rows = 1>
__global__ __launch_bounds__(expert_threads<Columns>, 2)
void fused_expert(Matrix gate, Matrix up, Activations input, Activations hidden, Routing g) {
    using Traits = QuantTraits<T>;
    constexpr unsigned expert_waves = expert_threads<Columns> / expert_blocks;
    constexpr unsigned panel_slots = WidePanel<4>::entries / expert_blocks;
    static_assert(Columns % expert_waves == 0 && Columns % panel_slots == 0);
    static_assert(expert_threads<Columns> >= Columns * 32);
    __shared__ WidePanel<4> inputs[Columns / panel_slots];
    __shared__ float2 pairs[Columns][32];
    const auto *tiles = Columns == ExpertTile::long_columns ? g.long_tiles
                        : Columns == ExpertTile::wide_columns ? g.wide_tiles : g.tiles;
    const auto tile = tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned tid = threadIdx.x, lane = tid % expert_blocks, wave = tid / expert_blocks;
    const unsigned expert = g.ids[g.order[tile.first]];
    const unsigned first = blockIdx.x * 32;
    const auto *blocks = reinterpret_cast<const Int8Block *>(input.values);
#pragma unroll
    for (unsigned p = 0; p < Columns / expert_waves; ++p) {
        const unsigned c = p * expert_waves + wave;
        if (c < tile.count) {
            const unsigned slot = g.order[tile.first + c];
            const unsigned i = (slot / g.repeat) * expert_blocks + lane;
            inputs[c / panel_slots].put((c % panel_slots) * expert_blocks + lane, blocks[i],
                                       input.scales[i]);
        }
    }
    __syncthreads();

    // Each wave visits rows spaced by the wave count. Pair two rows and
    // two slots in the experimental path, keeping the same 32-row epilogue.
    static_assert(Rows == 1 || Rows == 2);
    constexpr unsigned batch = Rows;
#pragma unroll 1
    for (unsigned r = wave; r < 32; r += expert_waves * Rows) {
        Int8Block a[Rows], b[Rows];
        float sa[Rows], sb[Rows];
#pragma unroll
        for (unsigned y = 0; y < Rows; ++y) {
            const unsigned row = expert * gate.rows + first + r + y * expert_waves;
            a[y] = Traits::unpack(gate.load<typename Traits::Packed>(row, lane));
            b[y] = Traits::unpack(up.load<typename Traits::Packed>(row, lane));
            const size_t i = size_t(row) * expert_blocks + lane;
            sa[y] = fp16(gate.scales[i]);
            sb[y] = fp16(up.scales[i]);
        }
#pragma unroll
        for (unsigned base = 0; base < Columns; base += batch) {
            if (base >= tile.count)
                continue;
            float sums[2 * Rows * batch]{};
#pragma unroll
            for (unsigned col = 0; col < batch; ++col) {
                const unsigned c = base + col;
                if (c >= tile.count)
                    continue;
                const auto &panel = inputs[c / panel_slots];
                const unsigned j = (c % panel_slots) * expert_blocks + lane;
                const auto x = panel.get(j);
                const float sx = panel.scales[j];
#pragma unroll
                for (unsigned y = 0; y < Rows; ++y) {
                    const unsigned i = 2 * (col * Rows + y);
                    sums[i] = 0.f + dot32(a[y], x) * (sa[y] * sx);
                    sums[i + 1] = 0.f + dot32(b[y], x) * (sb[y] * sx);
                }
            }
            if constexpr (Rows == 2) {
                // Keep the next batch out of this reduction's live range on gfx906.
                __builtin_amdgcn_sched_barrier(0);
                wave_sum_first(sums);
            } else {
                sums[0] = reduce<64>(sums[0]);
                sums[1] = reduce<64>(sums[1]);
            }
            // An odd tail writes zeros to its unused LDS column only.
            if (!lane) {
#pragma unroll
                for (unsigned col = 0; col < batch; ++col) {
#pragma unroll
                    for (unsigned y = 0; y < Rows; ++y) {
                        const unsigned i = 2 * (col * Rows + y);
                        pairs[base + col][r + y * expert_waves] = make_float2(sums[i], sums[i + 1]);
                    }
                }
            }
        }
    }
    __syncthreads();
    // Each half-wave now owns a complete quantization group.
    const unsigned c = tid / 32, r = tid % 32;
    if (c < tile.count) {
        const unsigned slot = g.order[tile.first + c];
        const float2 v = pairs[c][r];
        quantize_value(swiglu_value(v.x, v.y), hidden, size_t(slot) * gate.rows + first + r);
    }
}

// Decode routed Gate/Up: one block computes 32 consecutive intermediate rows
// for one slot (two rounds of 16 wave64 rows). Both projections share one LDS
// copy of the 64 activation blocks; each wave reproduces grouped<T> reduce<64>
// exactly, then applies the policy and writes one 32-value quant block.
template <Type T>
__global__ __launch_bounds__(1024, 1) void decode_gate_up(
    Matrix gate, Matrix up, Activations input, Activations hidden, const unsigned *ids,
    unsigned experts, unsigned slots, unsigned rows, unsigned repeat, bool gelu, float gate_cap,
    float up_cap) {
    using Traits = QuantTraits<T>;
    constexpr unsigned kblocks = 64;
    const unsigned tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const unsigned slot = blockIdx.y;
    __shared__ Int8Block sx[kblocks];
    __shared__ float sxs[kblocks];
    __shared__ float values[32];
    if (tid < kblocks) {
        const size_t xi = size_t(slot / repeat) * kblocks + tid;
        sx[tid] = reinterpret_cast<const Int8Block *>(input.values)[xi];
        sxs[tid] = input.scales[xi];
    }
    __syncthreads();
    const unsigned expert = ids ? ids[slot] : 0u;
    if (expert >= experts)
        return;
    const size_t base = size_t(expert) * rows;
    const unsigned row_base = blockIdx.x * 32;
#pragma unroll
    for (unsigned round = 0; round < 2; ++round) {
        const unsigned row = row_base + round * 16 + wave;
        if (row < rows) {
            const size_t wi = base + row;
            const auto gv = Traits::unpack(gate.load<typename Traits::Packed>(wi, lane));
            const auto uv = Traits::unpack(up.load<typename Traits::Packed>(wi, lane));
            float gs = 0, us = 0;
            gs += dot32(gv, sx[lane]) * (fp16(gate.scales[wi * kblocks + lane]) * sxs[lane]);
            us += dot32(uv, sx[lane]) * (fp16(up.scales[wi * kblocks + lane]) * sxs[lane]);
            gs = reduce<kblocks>(gs);
            us = reduce<kblocks>(us);
            if (lane == 0)
                values[round * 16 + wave] =
                    swiglu_policy_value(gs, us, gelu, gate_cap, up_cap);
        }
    }
    __syncthreads();
    if (tid < 32) {
        const size_t i = size_t(slot) * rows + row_base + tid;
        quant::quantize_value(values[tid], hidden, i);
    }
}

// Dense/shared expert decode Gate/Up: old path is gemv Width=8, so each row's
// eight lanes accumulate eight K blocks sequentially before the 4/2/1 tree.
// One 256-thread block owns 32 rows (one 32-value quant block): 32 groups of
// eight lanes compute Gate+Up, apply the policy, and write quantized hidden.
template <Type T>
__global__ __launch_bounds__(256) void decode_gate_up_dense(
    Matrix gate, Matrix up, Activations input, Activations hidden, unsigned rows, bool gelu,
    float gate_cap, float up_cap) {
    using Traits = QuantTraits<T>;
    constexpr unsigned kblocks = 64;
    const unsigned tid = threadIdx.x, lane = tid & 7u, row = blockIdx.x * 32 + (tid >> 3);
    __shared__ Int8Block sx[kblocks];
    __shared__ float sxs[kblocks];
    __shared__ float values[32];
    for (unsigned b = tid; b < kblocks; b += 256) {
        sx[b] = reinterpret_cast<const Int8Block *>(input.values)[b];
        sxs[b] = input.scales[b];
    }
    __syncthreads();
    if (row < rows) {
        const size_t wi = row;
        float gs = 0, us = 0;
#pragma unroll 1
        for (unsigned b = lane; b < kblocks; b += 8) {
            const auto gv = Traits::unpack(gate.load<typename Traits::Packed>(wi, b));
            const auto uv = Traits::unpack(up.load<typename Traits::Packed>(wi, b));
            gs += dot32(gv, sx[b]) * (fp16(gate.scales[wi * kblocks + b]) * sxs[b]);
            us += dot32(uv, sx[b]) * (fp16(up.scales[wi * kblocks + b]) * sxs[b]);
        }
#pragma unroll
        for (int offset = 4; offset; offset /= 2) {
            gs += __shfl_down(gs, offset, 8);
            us += __shfl_down(us, offset, 8);
        }
        if (lane == 0)
            values[tid >> 3] = swiglu_policy_value(gs, us, gelu, gate_cap, up_cap);
    }
    __syncthreads();
    if (tid < 32) {
        const size_t i = size_t(blockIdx.x) * 32 + tid;
        if (i < size_t(rows) * 1)
            quant::quantize_value(values[tid], hidden, i);
    }
}

// The two halves project the same 32 rows of Gate and Up independently.
// Share the activation in LDS, then quantize one complete SwiGLU group.
__global__ __launch_bounds__(512) void decode_gate_up_iq4_128(
    Matrix gate, Matrix up, Activations input, Activations hidden) {
    using Traits = QuantTraits<Type::iq4>;
    constexpr unsigned blocks = 128;
    __shared__ Int8Block x[blocks];
    __shared__ float scales[blocks], projected[64];
    const unsigned tid = threadIdx.x, lane = tid % 8, slot = tid / 8;
    const unsigned row = blockIdx.x * 32 + slot % 32;
    if (tid < blocks) {
        x[tid] = reinterpret_cast<const Int8Block *>(input.values)[tid];
        scales[tid] = input.scales[tid];
    }
    __syncthreads();
    const Matrix w = slot < 32 ? gate : up;
    float sum = 0.f;
#pragma unroll 4
    for (unsigned i = 0; i < blocks; i += 8) {
        const unsigned b = i + lane;
        const auto val = Traits::unpack(w.load<Traits::Packed>(row, b));
        const float scale = fp16(w.scales[size_t(row) * blocks + b]) * scales[b];
        sum += dot32(val, x[b]) * scale;
    }
    sum = reduce<8>(sum);
    if (!lane)
        projected[slot] = sum;
    __syncthreads();
    if (tid < 32)
        quantize_value(swiglu_value(projected[tid], projected[tid + 32]), hidden,
                       size_t(blockIdx.x) * 32 + tid);
}

// Helper-lane version of dense/shared decode Gate/Up. The reusable row block
// lives in kernels/moe/gate_up_rows.hip.hpp so model kernels can schedule
// the same computation on a subset of blocks without duplicating the math.
template <Type T>
__global__ __launch_bounds__(512) void decode_gate_up_dense_helpers(
    Matrix gate, Matrix up, Activations input, Activations hidden, unsigned rows, bool gelu,
    float gate_cap, float up_cap) {
    __shared__ DecodeGateUpShared sm;
    decode_gate_up_dense_rows<T>(
        sm, gate.payload, gate.stride, gate.scales, up.payload, up.stride, up.scales,
        input, hidden, rows, blockIdx.x * DecodeGateUpShared::rows_per_block, gelu, gate_cap,
        up_cap);
}
} // namespace
} // namespace minfer::quant
