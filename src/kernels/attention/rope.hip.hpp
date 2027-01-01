#pragma once
#include "kernels/attention/attention.hpp"
#include "kernels/common/reduction.hip.hpp"

namespace minfer::attention {
// Each wave owns one text head. The first half of each rotary pair is
// separated by dimensions/2 unless the checkpoint uses adjacent pairs.
__device__ inline void rotate(float *x, Rotation rope, unsigned position) {
    const unsigned pairs = rope.dimensions / 2;
    for (unsigned i = threadIdx.x; i < pairs; i += 64) {
        // Phase rounding at long positions can change the last selected pool.
        double angle = double(position) * pow(double(rope.base), -double(i) / pairs);
        if (rope.factors)
            angle /= rope.factors[i];
        double sn, cs;
        sincos(angle, &sn, &cs);
        const unsigned lo = rope.interleaved ? 2 * i : i;
        const unsigned hi = rope.interleaved ? lo + 1 : i + pairs;
        const float a = x[lo], b = x[hi];
        x[lo] = a * cs - b * sn;
        x[hi] = a * sn + b * cs;
    }
    __syncthreads();
}

__device__ inline void normalize_rotate(float *x, const float *norm, unsigned width, Rotation rope,
                                        unsigned position) {
    float squares = 0;
    for (unsigned i = threadIdx.x; i < width; i += 64)
        squares += x[i] * x[i];
    const float inv = rsqrtf(wave_sum(squares) / width + rope.epsilon);
    for (unsigned i = threadIdx.x; i < width; i += 64)
        x[i] *= inv * norm[i];
    __syncthreads();
    rotate(x, rope, position);
}
} // namespace minfer::attention
