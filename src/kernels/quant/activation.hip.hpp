#pragma once

#include "kernels/gemm/matmul.hpp"
#include <hip/hip_runtime.h>

namespace minfer::quant {
template <int Control>
__device__ __forceinline__ float quant_peak_dpp(float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), Control, 15, 15, true));
}

// Each active half-wave owns one aligned block of 32 consecutive values.
// The DPP/swizzle peak reduction is bit-identical to XOR 16, 8, 4, 2, 1.
__device__ inline void quantize_value(float value, Activations x, size_t i) {
    float peak = fabsf(value);
    peak = fmaxf(peak, quant_peak_dpp<0x128>(peak));
    peak = fmaxf(peak, quant_peak_dpp<0x124>(peak));
    peak = fmaxf(peak, quant_peak_dpp<0x122>(peak));
    peak = fmaxf(peak, quant_peak_dpp<0x121>(peak));
    peak = fmaxf(peak, __int_as_float(__builtin_amdgcn_ds_swizzle(
                               __float_as_int(peak), 0x401f))); // XOR 16
    const float scale = peak / 127.0f;
    if (i % 32 == 0)
        x.scales[i / 32] = scale;
    x.values[i] = scale == 0 ? 0 : int8_t(roundf(value / scale));
}
} // namespace minfer::quant
