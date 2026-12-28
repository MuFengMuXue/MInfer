#pragma once

#include "kernels/ffn/policy.hpp"
#include "kernels/common/swiglu.hip.hpp"
#include "kernels/common/softcap.hip.hpp"

namespace minfer::ffn {
namespace {
__global__ void swiglu(float *gate, const float *up, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        gate[i] = swiglu_value(gate[i], up[i]);
}

__global__ void gated(float *gate, const float *up, unsigned count, Policy policy) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const float x = softcap_value(gate[i], policy.gate_cap);
    const float y = softcap_value(up[i], policy.up_cap);
    if (policy.activation == Activation::silu)
        gate[i] = swiglu_value(x, y);
    else
        gate[i] = 0.5f * x * (1.f + tanhf(0.79788456f * x * (1.f + 0.044715f * x * x))) * y;
}
} // namespace
} // namespace minfer::ffn
