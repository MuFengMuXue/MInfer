#pragma once

#include "kernels/quant/dot.hip.hpp"

namespace minfer::quant {
constexpr unsigned threads = 128;
constexpr unsigned group = 8;
constexpr unsigned groups = threads / group;
constexpr unsigned tile_rows = 8;

template <Type T> struct RowTile {
    using Packed = typename QuantTraits<T>::Packed;
    // Limit the packed slab to 8 KiB for either type.
    static constexpr unsigned stage = 8192 / (sizeof(Packed) * threads);
    static_assert(tile_rows % stage == 0);

    static constexpr unsigned loader_row(unsigned slot, unsigned start) {
        const auto index = slot / group;
        return (index / stage) * tile_rows + start + index % stage;
    }

    static constexpr unsigned slot(unsigned tid, unsigned row_in_stage) {
        return ((tid / group) * stage + row_in_stage) * group + tid % group;
    }

    // Keep the current stage at fixed register indices. After all stages
    // the original row order is restored, without unrolling the entire K step.
    template <unsigned Columns> static constexpr void rotate(float (&acc)[tile_rows][Columns]) {
#pragma unroll
        for (unsigned j = 0; j < stage; ++j) {
#pragma unroll
            for (unsigned c = 0; c < Columns; ++c) {
                const float saved = acc[j][c];
#pragma unroll
                for (unsigned i = j; i + stage < tile_rows; i += stage)
                    acc[i][c] = acc[i + stage][c];
                acc[tile_rows - stage + j][c] = saved;
            }
        }
    }
};
} // namespace minfer::quant
