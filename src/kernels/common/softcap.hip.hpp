#pragma once
#include <hip/hip_runtime.h>

namespace minfer {
__device__ inline float softcap_value(float x, float cap) {
    return cap > 0 ? cap * tanhf(x / cap) : x;
}
} // namespace minfer
