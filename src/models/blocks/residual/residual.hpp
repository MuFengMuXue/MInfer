#pragma once
#include "kernels/gemm/matmul.hpp"
#include "kernels/norm/norm.hpp"

namespace minfer::residual {
struct Weights {
    const float *norm;
    quant::Binding down, up;
};

struct Workspace {
    quant::Activations x;
    float *normalized, *projected, *low, *gate;
    // Optional second output. Must survive until the next branch consumes mixed.
    quant::Activations grouped_mixed{};
    // Optional separate quantized low-rank buffer when Down fuses activation/quantization.
    quant::Activations low_x{};
    // Optional [token][group] inverse RMS saved instead of full FP32 normalized.
    float *inv{};
    // Decode-only fused HC Up + collapse (+ optional attention input quantize).
    bool decode_up{};
    quant::Activations next_input{};
    bool normalized_ready{}; // mailbox already updated state, normalized and x
};

// Fused TP2 injection update + next grouped RMSNorm + grouped quantization.
bool inject_rms_norm_grouped_supported(Groups shape, unsigned tokens);
hipError_t inject_rms_norm_grouped(Groups shape, unsigned tokens, const float *injection,
                                   const float *block, float *residual, const float *weight,
                                   float *output, quant::Activations x, hipStream_t stream,
                                   const uint16_t *peer = nullptr, float *inv_out = nullptr);

bool up_mixed_supported(Groups shape, const quant::Binding &up, unsigned tokens);
// Decode HC Up (k=256, 4x2048 rows) + collapse (+ optional token-major
// quantization of the mixed vector). Exact order preserved.
bool decode_up_mixed_supported(Groups shape, const quant::Binding &up);

hipError_t mix_verify(Groups s, unsigned tokens, Weights w, float *state, Workspace tmp, float *mixed,
                      float *injection, const float *previous, hipStream_t stream, bool fuse_norm);

// A down projection with no extra rows is the final output mixer.
// Otherwise the last group-count rows produce the injection logits.
hipError_t mix(Groups s, unsigned tokens, Weights weights, float *residual, Workspace tmp,
               float *mixed, float *injection, hipStream_t stream, bool fuse_norm = false,
               const float *previous_injection = nullptr, const float *previous_block = nullptr,
               const uint16_t *previous_peer = nullptr);
hipError_t combine(Groups s, unsigned tokens, const float *injection, const float *block,
                   float *residual, hipStream_t stream, const uint16_t *peer = nullptr);
} // namespace minfer::residual
