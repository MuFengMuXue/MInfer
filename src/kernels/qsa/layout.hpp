#pragma once

#include "kernels/qsa/types.hpp"
#include <hip/hip_runtime.h>

namespace minfer::qsa {
// The production shape uses sixteen lanes per score row. Store each lane's
// eight FP16 channels contiguously so load_keys can issue one 16-byte load.
__host__ __device__ __forceinline__ constexpr bool packed_index_keys(const Index &s) {
    return s.packed_keys && s.width == 128 && s.heads == 4 && s.group == 4;
}

// Natural channel c = lane + 16 * i maps to lane * 8 + i.
__host__ __device__ __forceinline__ constexpr unsigned packed_key_offset(unsigned c) {
    return (c & 15u) * 8u + (c >> 4);
}
} // namespace minfer::qsa
