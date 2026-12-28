#pragma once

#include <hip/hip_runtime.h>
#include "kernels/attention/attention.hpp"
#include "kernels/quant/dot.hip.hpp"
#include "kernels/common/reduction.hip.hpp"

namespace minfer::attention {
namespace {
using quant::Int8Block;

// Eight Q8 blocks per 256-channel head. A wave reads adjacent
// positions of the same block, including its scale.
__device__ __forceinline__ size_t key_block(unsigned head, unsigned block,
                                            unsigned position, unsigned capacity) {
    return (size_t(head) * 8 + block) * capacity + position;
}

__device__ __forceinline__ size_t value_group(unsigned position, unsigned heads, unsigned head) {
    return size_t(position / 4) * heads + head;
}

template <bool Gated>
__device__ __forceinline__ float apply_gate(float value, const float *query, size_t row,
                                            unsigned width, unsigned i) {
    if constexpr (Gated)
        return value / (1.f + expf(-query[(2 * row + 1) * width + i]));
    return value;
}
} // namespace
} // namespace minfer::attention
