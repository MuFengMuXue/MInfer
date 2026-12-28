#pragma once

#include "kernels/gemm/matrix.hip.hpp"
#include "kernels/common/reduction.hip.hpp"

namespace minfer::quant {
namespace {
template <Type T, unsigned Columns>
__global__ __launch_bounds__(threads, 2) void gemm(Matrix w, Activations x, float *output,
                                                   unsigned tokens) {
    using Traits = QuantTraits<T>;
    using Packed = typename Traits::Packed;
    using Tile = RowTile<T>;
    constexpr unsigned stage = Tile::stage;
    __shared__ Packed weights[stage * threads];
    __shared__ uint16_t scales[stage * threads];
    __shared__ Int8Block inputs[Columns][group];
    __shared__ float factors[Columns][group];
    float acc[tile_rows][Columns]{};
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % group;
    const unsigned first = blockIdx.x * groups * tile_rows;
    const unsigned row = first + (tid / group) * tile_rows;
    const unsigned token = blockIdx.y * Columns;

    for (unsigned base = 0; base < w.blocks; base += group) {
        const unsigned b = base + lane;
        if (tid < Columns * group) {
            const unsigned col = tid / group;
            const bool valid = token + col < tokens && b < w.blocks;
            // Mask tail lanes with a zero scale. Avoid private copies of zero blocks.
            const size_t i = valid ? size_t(token + col) * w.blocks + b : 0;
            inputs[col][lane] = reinterpret_cast<const Int8Block *>(x.values)[i];
            factors[col][lane] = valid ? x.scales[i] : 0.0f;
        }
#pragma nounroll
        for (unsigned start = 0; start < tile_rows; start += stage) {
            // Consecutive loader groups copy adjacent rows within each stage.
#pragma unroll
            for (unsigned j = 0; j < stage; ++j) {
                const unsigned i = tid + j * threads;
                const unsigned r = first + Tile::loader_row(i, start);
                const bool valid = r < w.rows && b < w.blocks;
                weights[i] = w.load<Packed>(valid ? r : 0, valid ? b : 0);
                scales[i] = valid ? w.scales[size_t(r) * w.blocks + b] : 0;
            }
            __syncthreads();
#pragma unroll
            for (unsigned j = 0; j < stage; ++j) {
                // One lane owns this (row, K block) across all token columns.
                const unsigned i = Tile::slot(tid, j);
                const auto values = Traits::unpack(weights[i]);
                const float scale = fp16(scales[i]);
#pragma unroll
                for (unsigned c = 0; c < Columns; ++c)
                    acc[j][c] += dot32(values, inputs[c][lane]) * (scale * factors[c][lane]);
            }
            __syncthreads();
            Tile::rotate(acc);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < tile_rows; ++r) {
#pragma unroll
        for (unsigned c = 0; c < Columns; ++c) {
            const float sum = reduce<group>(acc[r][c]);
            if (lane == 0 && row + r < w.rows && token + c < tokens)
                output[size_t(token + c) * w.rows + row + r] = sum;
        }
    }
}

constexpr unsigned wide_threads = wide_columns * group;
static_assert(wide_threads == 256);

struct WideTile {
    unsigned row, token;
};

// Schedule adjacent token tiles of a row together for L2 reuse.
__device__ WideTile wide_tile() {
    constexpr unsigned span = 4;
    const unsigned y = blockIdx.y / span * span;
    const unsigned count = min(span, gridDim.y - y);
    const unsigned index = (blockIdx.y - y) * gridDim.x + blockIdx.x;
    return {(index / count) * wide_columns, (y + index % count) * wide_columns};
}

template <class Packed>
__device__ Packed wide_weight(Matrix w, unsigned row, unsigned b, float &scale) {
    const bool valid = row < w.rows && b < w.blocks;
    scale = valid ? fp16(w.scales[size_t(row) * w.blocks + b]) : 0.f;
    return w.load<Packed>(valid ? row : 0, valid ? b : 0);
}

template <unsigned Chunk>
__device__ void stage_inputs(WidePanel<Chunk> &inputs, Activations x, unsigned blocks,
                             unsigned tokens, unsigned token, unsigned b) {
    const bool valid = token < tokens && b < blocks;
    const size_t i = valid ? size_t(token) * blocks + b : 0;
    const auto input = reinterpret_cast<const Int8Block *>(x.values)[i];
    inputs.put(threadIdx.x, input, valid ? x.scales[i] : 0.f);
}

// Repack one 32x32 tile into contiguous 16-byte writes. All K lanes
// participate in the stores, including those that did not own a sum.
__device__ inline void publish_tile(const float *tile_data, WideTile tile, unsigned rows,
                                    unsigned tokens, float *output, float *peer) {
    __syncthreads();
    const unsigned token = tile.token + threadIdx.x / 8;
    const unsigned row = tile.row + (threadIdx.x % 8) * 4;
    if (token < tokens && row < rows) {
        const auto v = reinterpret_cast<const float4 *>(tile_data)[threadIdx.x];
        const size_t i = (size_t(token) * rows + row) / 4;
        reinterpret_cast<float4 *>(output)[i] = v;
        reinterpret_cast<float4 *>(peer)[i] = v;
    }
}

// Interleave eight independent sums at each level of the original 4/2/1 tree.
// Only lane zero of each eight-lane group consumes a complete result.
template <unsigned N>
__device__ __forceinline__ void reduce_short(float (&acc)[N]) {
    static_assert(N % 8 == 0);
#pragma unroll
    for (unsigned base = 0; base < N; base += 8) {
#pragma unroll
        for (unsigned i = base; i < base + 8; ++i)
            acc[i] += dpp_source<0x104>(acc[i]);
#pragma unroll
        for (unsigned i = base; i < base + 8; ++i)
            acc[i] += dpp_source<0x4e>(acc[i]);
#pragma unroll
        for (unsigned i = base; i < base + 8; ++i)
            acc[i] += dpp_source<0xb1>(acc[i]);
    }
}

// Four wave64s share a 32x32 tile. A wave covers eight tokens and all
// 32 rows. Keep exactly the eight K lanes and reduction order of GEMV.
template <bool Mirror, bool Short = false>
__global__ __launch_bounds__(wide_threads, 2)
void wide_q8(Matrix w, Activations x, float *output, unsigned tokens, float *peer) {
    if constexpr (Short)
        w.blocks = group;
    alignas(16) __shared__ float sums[wide_columns * wide_columns];
    __shared__ WidePanel<Short ? 4 : 1> weights, inputs;
    const auto tile = wide_tile();
    const unsigned tid = threadIdx.x, lane = tid % group;
    const unsigned row = (tid % 64) / group;
    const unsigned token = (tid / 64) * 8;

    float acc[4][8]{};
    for (unsigned base = 0; base < w.blocks; base += group) {
        float scale;
        const auto packed = wide_weight<Int8Block>(w, tile.row + tid / group, base + lane, scale);
        weights.put(tid, packed, scale);
        stage_inputs(inputs, x, w.blocks, tokens, tile.token + tid / group, base + lane);
        __syncthreads();
#pragma unroll
        for (unsigned c = 0; c < 8; ++c) {
            const unsigned src = (token + c) * group + lane;
            const auto a = inputs.get(src);
#pragma unroll
            for (unsigned r = 0; r < 4; ++r) {
                const unsigned dst = (row + r * 8) * group + lane;
                acc[r][c] += dot32(weights.get(dst), a) * (weights.scales[dst] * inputs.scales[src]);
            }
        }
        __syncthreads();
    }
    if constexpr (Short) {
#pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            reduce_short(acc[r]);
    }
#pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        const unsigned out_row = tile.row + row + r * 8;
#pragma unroll
        for (unsigned c = 0; c < 8; ++c) {
            const unsigned out_token = tile.token + token + c;
            const float sum = Short ? acc[r][c] : reduce<group>(acc[r][c]);
            if constexpr (Mirror) {
                if (!lane)
                    sums[(token + c) * wide_columns + row + r * 8] = sum;
            } else if (!lane && out_row < w.rows && out_token < tokens) {
                output[size_t(out_token) * w.rows + out_row] = sum;
            }
        }
    }
    if constexpr (Mirror)
        publish_tile(sums, tile, w.rows, tokens, output, peer);
}

// Each wave owns eight rows across all 32 tokens. Only the owning K lane
// expands the nibbles, once per block, with no expanded weights in LDS.
template <bool Mirror, bool Short = false>
__global__ __launch_bounds__(wide_threads, 2)
void wide_iq4(Matrix w, Activations x, float *output, unsigned tokens, float *peer) {
    if constexpr (Short)
        w.blocks = group;
    alignas(16) __shared__ float sums[wide_columns * wide_columns];
    using Traits = QuantTraits<Type::iq4>;
    // Eight distinct K lanes read 4 words each across 32 LDS banks.
    __shared__ WidePanel<4> inputs;
    const auto tile = wide_tile();
    const unsigned tid = threadIdx.x, lane = tid % group;
    const unsigned row = tile.row + tid / group;
    float acc[wide_columns]{};
    for (unsigned base = 0; base < w.blocks; base += group) {
        float scale;
        const auto packed = wide_weight<Traits::Packed>(w, row, base + lane, scale);
        stage_inputs(inputs, x, w.blocks, tokens, tile.token + tid / group, base + lane);
        __syncthreads();
        const auto values = Traits::unpack(packed);
#pragma unroll
        for (unsigned c = 0; c < wide_columns; ++c) {
            const unsigned src = c * group + lane;
            acc[c] += dot32(values, inputs.get(src)) * (scale * inputs.scales[src]);
        }
        __syncthreads();
    }
    if constexpr (Short)
        reduce_short(acc);
#pragma unroll
    for (unsigned c = 0; c < wide_columns; ++c) {
        const float sum = Short ? acc[c] : reduce<group>(acc[c]);
        if constexpr (Mirror) {
            if (!lane)
                sums[c * wide_columns + tid / group] = sum;
        } else if (!lane && row < w.rows && tile.token + c < tokens) {
            output[size_t(tile.token + c) * w.rows + row] = sum;
        }
    }
    if constexpr (Mirror)
        publish_tile(sums, tile, w.rows, tokens, output, peer);
}
} // namespace
} // namespace minfer::quant
