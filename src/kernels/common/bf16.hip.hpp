#pragma once
#include <hip/hip_runtime.h>

namespace minfer {
// Round to nearest, ties to even. Keep NaNs distinct from infinities.
__device__ __forceinline__ uint16_t pack_bf16(float value) {
    const unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return (bits >> 16) | 0x40U;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

__device__ __forceinline__ float unpack_bf16(uint16_t value) {
    return __uint_as_float(unsigned(value) << 16);
}
} // namespace minfer
