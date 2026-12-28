#pragma once

#include "kernels/moe/policy.hpp"
#include "kernels/gemm/matmul.hpp"
#include <hip/hip_runtime.h>
#include <type_traits>

namespace minfer::moe {
namespace {
constexpr unsigned wave = 64;

template <class T> __device__ T prefix(T value, unsigned lane) {
#pragma unroll
    for (unsigned step = 1; step < wave; step *= 2) {
        const T prev = __shfl_up(value, step, wave);
        if (lane >= step)
            value += prev;
    }
    return value;
}

template <unsigned Columns>
__device__ void write_tiles(quant::ExpertTile *tiles, unsigned index, unsigned start,
                            unsigned count, unsigned slots, unsigned experts) {
    for (unsigned i = 0; i < count; i += Columns)
        tiles[index++] = {start + i, min(count - i, Columns)};
    if (threadIdx.x + 1 == experts)
        while (index < quant::tile_capacity<Columns>(slots, experts))
            tiles[index++] = {0, 0};
}

// Scan one 16-bit field per count: slots, four-slot tiles and optionally
// eight- and sixteen-slot tiles. Each sum is bounded by the 65535 slots allowed by apply().
template <bool Wide, bool Long = false>
__global__ void group_slots(const unsigned *ids, unsigned *order, unsigned slots,
                            quant::ExpertTile *tiles, unsigned experts, unsigned *offsets,
                            quant::ExpertTile *wide_tiles, quant::ExpertTile *long_tiles = nullptr) {
    static_assert(!Long || Wide);
    using Scan = std::conditional_t<Wide, unsigned long long, unsigned>;
    __shared__ unsigned counts[max_experts];
    __shared__ Scan totals[max_experts / wave];
    const unsigned e = threadIdx.x, lane = e % wave, w = e / wave;
    counts[e] = 0;
    __syncthreads();
    for (unsigned i = e; i < slots; i += blockDim.x)
        atomicAdd(&counts[ids[i]], 1u);
    __syncthreads();

    constexpr unsigned columns = quant::ExpertTile::columns;
    constexpr unsigned wide = quant::ExpertTile::wide_columns;
    constexpr unsigned span = quant::ExpertTile::long_columns;
    const unsigned count = counts[e];
    const unsigned groups = tiles ? (count + columns - 1) / columns : 0;
    Scan packed = count | (groups << 16);
    if constexpr (Wide)
        packed |= Scan((count + wide - 1) / wide) << 32;
    if constexpr (Long)
        packed |= Scan((count + span - 1) / span) << 48;
    const Scan sum = prefix(packed, lane);
    if (lane == wave - 1)
        totals[w] = sum;
    __syncthreads();
    Scan before = sum - packed;
    for (unsigned j = 0; j < w; ++j)
        before += totals[j];
    if (e >= experts)
        return;

    unsigned start = before & 0xffff;
    if (tiles)
        write_tiles<columns>(tiles, (before >> 16) & 0xffff, start, count, slots, experts);
    if constexpr (Wide)
        write_tiles<wide>(wide_tiles, (before >> 32) & 0xffff, start, count, slots, experts);
    if constexpr (Long)
        write_tiles<span>(long_tiles, before >> 48, start, count, slots, experts);
    if (offsets) {
        offsets[e] = start;
        if (e + 1 == experts)
            offsets[experts] = slots;
    } else if (count) {
        // Avoid a second launch for short batches or callers without scratch.
        for (unsigned i = 0; i < slots; ++i)
            if (ids[i] == e)
                order[start++] = i;
    }
}

// Each expert has a disjoint output interval. Rank matches in increasing
// slot order instead of letting the order of atomic writes decide the layout.
__global__ void build_repacked_tiles(const unsigned *offsets, unsigned experts, unsigned slots,
                                     quant::ExpertTile *tiles) {
    __shared__ unsigned off_a[max_experts], off_b[max_experts], off_c[max_experts];
    const unsigned columns = quant::repacked_tile_columns(slots, experts);
    const unsigned cap_a = quant::repacked_tile_a_capacity(slots, experts, columns);
    const unsigned total = quant::repacked_tile_capacity(slots, experts);
    for (unsigned i = threadIdx.x; i < total; i += blockDim.x)
        tiles[i] = {0, 0};
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned a = 0, b = 0, c = 0;
        for (unsigned e = 0; e < experts; ++e) {
            const unsigned count = offsets[e + 1] - offsets[e];
            off_a[e] = a;
            off_b[e] = b;
            off_c[e] = c;
            const unsigned full = count / columns, rem = count % columns;
            a += full + (rem > columns / 2);
            if (columns == 64)
                c += rem > 0 && rem <= 16;
            b += columns == 64 ? (rem > 16 && rem <= 32)
                               : (columns == 32 ? (rem > 0 && rem <= 16)
                                                : (rem > 0 && rem <= 8));
        }
    }
    __syncthreads();
    const unsigned base_b = cap_a, base_c = cap_a + experts;
    for (unsigned e = threadIdx.x; e < experts; e += blockDim.x) {
        const unsigned start = offsets[e], count = offsets[e + 1] - start;
        const unsigned full = count / columns, rem = count % columns;
        unsigned ia = off_a[e], ib = off_b[e], ic = off_c[e];
        for (unsigned j = 0; j < full; ++j)
            tiles[ia++] = {start + j * columns, columns};
        if (rem > columns / 2) {
            tiles[ia] = {start + full * columns, rem};
        } else if (columns == 64) {
            if (rem > 16)
                tiles[base_b + ib] = {start + full * columns, rem};
            else if (rem > 0)
                tiles[base_c + ic] = {start + full * columns, rem};
        } else if (columns == 32) {
            if (rem > 0)
                tiles[base_b + ib] = {start + full * columns, rem};
        } else if (rem > 0) {
            tiles[base_b + ib] = {start + full * columns, rem};
        }
    }
}

__global__ void scatter_slots(const unsigned *ids, unsigned *order, unsigned slots,
                              const unsigned *offsets) {
    const unsigned e = blockIdx.x, lane = threadIdx.x;
    unsigned pos = offsets[e];
    const unsigned end = offsets[e + 1];
    for (unsigned base = 0; pos < end && base < slots; base += wave) {
        const unsigned i = base + lane;
        const bool match = i < slots && ids[i] == e;
        const auto mask = __ballot(match);
        if (match)
            order[pos + __popcll(mask & ((1ULL << lane) - 1))] = i;
        pos += __popcll(mask);
    }
}
} // namespace
} // namespace minfer::moe
