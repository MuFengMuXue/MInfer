#pragma once

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace minfer {
namespace quant {
struct Activations;
}

// Layout [token][group][width], affine weights [group][width].
struct Groups {
    unsigned width, count;
    float epsilon;
    constexpr unsigned channels() const { return width * count; }
    bool valid(unsigned tokens) const {
        return width && count && epsilon > 0 && std::isfinite(epsilon) && tokens && tokens <= 4096 &&
               width <= INT32_MAX / tokens / count;
    }
};

// Scale by a host constant or by a single device-resident layer weight.
hipError_t scale_values(float *values, unsigned count, float factor, const float *device_factor,
                        hipStream_t stream);

// Apply the scalar to the normalized values before the learned weights.
hipError_t scaled_rms_norm(Groups shape, unsigned tokens, const float *input, float scale,
                           const float *weight, float *output, hipStream_t stream);

hipError_t unit_rms_norm(Groups shape, unsigned tokens, float *values, hipStream_t stream);

hipError_t rms_norm(Groups shape, unsigned tokens, const float *input, const float *weight,
                    float *output, hipStream_t stream);

// Keep the FP32 output for consumers that also need the normalized values.
hipError_t rms_norm_quantize(Groups shape, unsigned tokens, const float *input, const float *weight,
                             float *output, quant::Activations x, hipStream_t stream, bool fuse);

// Write both the FP32 normalized output and the repacked grouped activation
// layout [K/128][token][128] with [K/128][token][4] FP32 scales.
bool rms_norm_grouped_supported(Groups shape, unsigned tokens);
hipError_t rms_norm_grouped(Groups shape, unsigned tokens, const float *input,
                            const float *weight, float *output, quant::Activations x,
                            hipStream_t stream, float *inv_out = nullptr);
} // namespace minfer
