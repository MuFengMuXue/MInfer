#pragma once

#include "kernels/quant/traits.hip.hpp"

namespace minfer::quant {

// The sum of 32 signed byte products fits in int32, including -128 * -128.
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
    int dot32(const Int8Block &w, const Int8Block &x) {
    int sum = 0;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (unsigned i = 0; i < 8; ++i) {
#if defined(__HIP_DEVICE_COMPILE__)
        sum = __builtin_amdgcn_sdot4(int(w.words[i]), int(x.words[i]), sum, false);
#else
        for (unsigned shift = 0; shift < 32; shift += 8)
            sum += int8_t(w.words[i] >> shift) * int8_t(x.words[i] >> shift);
#endif
    }
    return sum;
}

} // namespace minfer::quant
