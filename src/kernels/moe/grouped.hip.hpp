#pragma once

#include "kernels/gemm/matrix.hip.hpp"
#include "kernels/common/reduction.hip.hpp"
#include <type_traits>

namespace minfer::quant {
namespace {
template <Type T, unsigned Width = 64>
__global__ void grouped(Matrix w, Activations x, float *output, Routing g) {
    const unsigned slot = g.order[blockIdx.y];
    if (slot >= g.slots || g.ids[slot] >= g.experts)
        return;
    const size_t row = size_t(g.ids[slot]) * w.rows;
    w.payload += row * w.stride;
    w.scales += row * w.blocks;
    const size_t block = size_t(slot / g.repeat) * w.blocks;
    x.values += block * 32;
    x.scales += block;
    multiply_vector<T, Width>(w, x, output + size_t(slot) * w.rows);
}

__device__ __forceinline__ float reduce_eight_first(float value) {
    value += dpp_source<0x104>(value); // row_shl:4
    value += dpp_source<0x4e>(value);  // quad lanes 2,3,0,1
    value += dpp_source<0xb1>(value);  // quad lanes 1,0,3,2
    return value;
}

constexpr unsigned paired_down_blocks = 11; // Gemma 4 expert Down, K=352

// Reuse each unpacked weight block across routed columns, keeping the
// grouped GEMV K partition and writing directly to token-major slots.
template <Type T, unsigned Width, unsigned Columns, bool Fold = false, unsigned Rows = 1>
__global__ __launch_bounds__(threads, 2)
void grouped_gemm(Matrix w, Activations x, float *output, Routing g) {
    static_assert(Rows == 1 || (Rows == 2 && Width == 8));
    static_assert(!Fold || Width == 8);
    using Traits = QuantTraits<T>;
    // Keep the original four-slot path. Eight 64-bit activation offsets spill
    // on gfx906, so range-check the wide path on the host and index by block.
    constexpr bool wide = Columns == ExpertTile::wide_columns;
    using Index = std::conditional_t<wide, unsigned, size_t>;
    const auto *tiles = wide ? g.wide_tiles : g.tiles;
    const auto tile = tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned row = (blockIdx.x * (threads / Width) + threadIdx.x / Width) * Rows;
    constexpr bool staged = Fold && Rows == 2;
    static_assert(!staged || (wide && T == Type::iq4));
    const auto *blocks = reinterpret_cast<const Int8Block *>(x.values);
    __shared__ WidePanel<1, Columns * paired_down_blocks> panel;
    if constexpr (staged) {
        // All row groups share the entire K dimension. Replicate the last
        // slot for padding so every lane can read the panel unconditionally.
        static_assert(panel.entries <= threads);
        const unsigned tid = threadIdx.x;
        if (tid < panel.entries) {
            const unsigned c = min(tid / paired_down_blocks, tile.count - 1);
            const unsigned slot = g.order[tile.first + c];
            const unsigned i = slot * paired_down_blocks + tid % paired_down_blocks;
            panel.put(tid, blocks[i], x.scales[i]);
        }
        __syncthreads();
    }
    if (row >= w.rows)
        return;
    const unsigned lane = threadIdx.x % Width;
    const unsigned expert = g.ids[g.order[tile.first]];
    const unsigned weight_row = expert * w.rows + row;
    unsigned slots[Columns]{};
    Index inputs[Columns]{};
#pragma unroll
    for (unsigned c = 0; c < Columns; ++c) {
        if (c < tile.count) {
            slots[c] = g.order[tile.first + c];
            inputs[c] = Index(slots[c] / g.repeat) * w.blocks;
        }
    }
    float acc[Rows][Columns]{};
    const unsigned count = staged ? paired_down_blocks : w.blocks;
#pragma unroll 1
    for (unsigned b = lane; b < count; b += Width) {
        Int8Block values[Rows];
        float scale[Rows];
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            values[r] = Traits::unpack(w.load<typename Traits::Packed>(weight_row + r, b));
            scale[r] = fp16(w.scales[size_t(weight_row + r) * w.blocks + b]);
        }
#pragma unroll
        for (unsigned c = 0; c < Columns; ++c) {
            // Paired rows mask only the stores.
            if (Rows == 1 && c >= tile.count)
                continue;
            const Index i = staged ? c * paired_down_blocks + b : inputs[c] + b;
            const auto input = staged ? panel.get(i) : blocks[i];
            const float xs = staged ? panel.scales[i] : x.scales[i];
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                // Fold the first W16 shuffle locally. Round each product
                // before adding its partner to avoid contracting into FMA.
                const float dot = dot32(values[r], input);
                const float factor = scale[r] * xs;
                if constexpr (Fold) {
                    float product;
                    asm("v_mul_f32 %0, %1, %2" : "=v"(product) : "v"(dot), "v"(factor));
                    acc[r][c] += product;
                } else {
                    acc[r][c] += dot * factor;
                }
            }
            // Limit live LDS reads to two columns on gfx906.
            if constexpr (staged)
                if (c % 2 == 1)
                    __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (unsigned c = 0; c < Columns; ++c) {
        if (c < tile.count) {
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const float sum = (Fold || Rows == 2) ? reduce_eight_first(acc[r][c])
                                                      : reduce<Width>(acc[r][c]);
                if (!lane)
                    output[size_t(slots[c]) * w.rows + row + r] = sum;
            }
        }
    }
}

// Decode MoE Down: K=256 is only eight quant blocks. One 8-lane group owns
// one output row (16 rows per 128-thread block), instead of the old 64-lane
// row where 56 lanes were idle. Preserve old Width=64 reduction by adding the
// three zero-only reduction levels before the effective 4/2/1 tree.
template <Type T>
__global__ __launch_bounds__(threads, 2) void decode_down(Matrix w, Activations x, float *output,
                                                           Routing g) {
    using Traits = QuantTraits<T>;
    const unsigned tid = threadIdx.x, lane = tid & 7u;
    const unsigned row = blockIdx.x * groups + tid / 8u;
    const unsigned slot = blockIdx.y;
    if (row >= w.rows)
        return;
    const unsigned expert = g.ids[slot];
    if (expert >= g.experts)
        return;
    const size_t wi = size_t(expert) * w.rows + row;
    const auto packed = w.load<typename Traits::Packed>(wi, lane);
    const auto values = Traits::unpack(packed);
    const size_t bi = size_t(slot) * w.blocks + lane;
    const auto *blocks = reinterpret_cast<const Int8Block *>(x.values);
    const float scale = fp16(w.scales[wi * w.blocks + lane]) * x.scales[bi];
    float sum = 0;
    sum += dot32(values, blocks[bi]) * scale;
    // Old reduce<64> first combines with lanes 32/16/8, all exactly +0.
    sum = __fadd_rn(sum, 0.f);
    sum = __fadd_rn(sum, 0.f);
    sum = __fadd_rn(sum, 0.f);
#pragma unroll
    for (int offset = 4; offset; offset /= 2)
        sum += __shfl_down(sum, offset, 8);
    if (lane == 0)
        output[size_t(slot) * w.rows + row] = sum;
}

constexpr unsigned down_rows = 4;
constexpr unsigned down_tile_rows = down_rows * groups;

// K=256, one input per slot. Eight lanes cover four contiguous output
// rows, reusing each activation block across all four private weights.
template <Type T, unsigned Columns>
__global__ void down_r4(Matrix w, Activations x, float *output, Routing g) {
    using Traits = QuantTraits<T>;
    static_assert(group == 8 && (Columns == ExpertTile::wide_columns || Columns == ExpertTile::long_columns));
    const auto *tiles = Columns == ExpertTile::long_columns ? g.long_tiles : g.wide_tiles;
    const auto tile = tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned lane = threadIdx.x % group;
    const unsigned row = blockIdx.x * down_tile_rows + (threadIdx.x / group) * down_rows;
    const unsigned expert = g.ids[g.order[tile.first]];
    const auto *blocks = reinterpret_cast<const Int8Block *>(x.values);
    unsigned slots[Columns];
#pragma unroll
    for (unsigned c = 0; c < Columns; ++c)
        slots[c] = g.order[tile.first + min(c, tile.count - 1)];

    Int8Block values[down_rows];
    float scales[down_rows];
#pragma unroll
    for (unsigned r = 0; r < down_rows; ++r) {
        const unsigned wi = expert * w.rows + row + r;
        values[r] = Traits::unpack(w.load<typename Traits::Packed>(wi, lane));
        scales[r] = fp16(w.scales[size_t(wi) * group + lane]);
    }
#pragma unroll
    for (unsigned c = 0; c < Columns; ++c) {
        if (c >= tile.count)
            continue;
        const unsigned i = slots[c] * group + lane;
        const auto block = blocks[i];
        const float scale = x.scales[i];
        float v[down_rows];
#pragma unroll
        for (unsigned r = 0; r < down_rows; ++r)
            v[r] = reduce_eight_first(0.f + dot32(values[r], block) * (scales[r] * scale));
        if (!lane) {
            auto *dst = output + size_t(slots[c]) * w.rows + row;
            *reinterpret_cast<float4 *>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}
} // namespace
} // namespace minfer::quant
