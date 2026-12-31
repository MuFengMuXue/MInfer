#pragma once

#include "kernels/gemm/matmul.hpp"

namespace minfer::quant {
bool verify_q8_supported(const Binding &w);
// Two independent K=2048 vectors, two consecutive output rows [2][w.rows].
hipError_t verify_q8(const Binding &w, Activations a, Activations b, float *out,
                     hipStream_t stream);
} // namespace minfer::quant
