#pragma once
#include <hip/hip_runtime.h>

namespace minfer {
__device__ inline float swiglu_value(float gate, float up) {
    return (gate / (1.f + expf(-gate))) * up;
}
} // namespace minfer
