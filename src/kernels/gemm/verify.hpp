#pragma once

#include "kernels/gemm/matmul.hpp"

namespace minfer::quant {
bool verify_q8_supported(const Binding &w);
// Token-major K=2048 activations and output [tokens][w.rows], for 2..8 tokens.
hipError_t verify_q8(const Binding &w, Activations a, unsigned tokens, float *out,
                     hipStream_t stream);
} // namespace minfer::quant
