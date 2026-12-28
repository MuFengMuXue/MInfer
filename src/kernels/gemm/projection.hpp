#pragma once
#include "kernels/quant/layout.hpp"
#include <hip/hip_runtime_api.h>
#include <cstddef>

namespace minfer {
enum class Projection { standard, blocked };

hipError_t project(const quant::Binding &matrix, const float *input, float *output, unsigned tokens,
                   hipStream_t stream, Projection mode = Projection::standard);

struct F32ProjectionTarget {
    const quant::Binding *matrix;
    float *output;
};
inline constexpr unsigned shared_f32_width = 2048;
inline constexpr unsigned shared_f32_max_targets = 4;

// Single-token FP32 projections sharing one activation in LDS. Up to four
// targets are concatenated row-wise; each wave computes one row with the same
// per-lane FMA order and wave_sum tree as multiply<f32>. Returns
// hipErrorNotSupported when the width or any matrix layout is not supported so
// callers can fall back to project().
hipError_t project_shared_f32(const float *input, unsigned width,
                              const F32ProjectionTarget *targets, unsigned count,
                              hipStream_t stream);
}
