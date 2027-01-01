#pragma once
#include <hip/hip_runtime.h>
namespace minfer {
// Only the first lane of each group consumes the result. At each level
// only the lower half needs a valid partner from the upper half.
template <int Control>
__device__ __forceinline__ float dpp_source(float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), Control, 15, 15, true));
}

// Aligned groups of eight. Only lane zero in each group consumes the
// result. The three row shifts preserve the 4, 2, 1 shuffle-down tree.
__device__ __forceinline__ float sum8_first(float x) {
    x += dpp_source<0x104>(x);
    x += dpp_source<0x102>(x);
    x += dpp_source<0x101>(x);
    return x;
}

// One wave per independent reduction on gfx906. The lane order is the same
// as XOR 32, 16, 8, 4, 2, 1; DPP and swizzle avoid the extra LDS bpermutes.
__device__ inline float wave_sum(float x) {
    x += __shfl_xor(x, 32, 64);
    x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401f)); // XOR 16
    x += dpp_source<0x128>(x); // row_ror:8, XOR 8 after the XOR 16 step
    x += dpp_source<0x124>(x); // row_ror:4, XOR 4 after the XOR 8 step
    x += dpp_source<0x4e>(x);  // XOR 2
    x += dpp_source<0xb1>(x);  // XOR 1
    return x;
}

// Reduce independent projections one level at a time to interleave DPP
// dependencies. Only lane zero writes out each complete 64-block sum.
template <unsigned N>
__device__ __forceinline__ void wave_sum_first(float (&v)[N]) {
#pragma unroll
    for (unsigned i = 0; i < N; ++i)
        v[i] += __shfl_down(v[i], 32, 64);
#pragma unroll
    for (unsigned i = 0; i < N; ++i)
        v[i] += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v[i]), 0x401f)); // XOR 16
#pragma unroll
    for (unsigned i = 0; i < N; ++i)
        v[i] += dpp_source<0x108>(v[i]); // row_shl:8
#pragma unroll
    for (unsigned i = 0; i < N; ++i)
        v[i] += dpp_source<0x104>(v[i]);
#pragma unroll
    for (unsigned i = 0; i < N; ++i)
        v[i] += dpp_source<0x4e>(v[i]);
#pragma unroll
    for (unsigned i = 0; i < N; ++i)
        v[i] += dpp_source<0xb1>(v[i]);
}
} // namespace minfer
