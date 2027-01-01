#pragma once

#include "kernels/ple/types.hpp"
#include "kernels/norm/norm.hpp"
#include "kernels/quant/traits.hip.hpp"
#include "kernels/common/reduction.hip.hpp"
#include <hip/hip_runtime.h>

namespace minfer::ple {
namespace {
using namespace quant;

__device__ float gate_factor(float dot) {
    const float root = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float score = dot == 0 ? 0 : copysignf(root, dot);
    return 1.f / (1.f + expf(-score));
}

// One wave owns a whole group. Preserve the strided 32-element chains
// and the wave reductions used by rms_norm and gate_value.
__global__ void normalized_gate(Groups s, const float *key, const float *query, const float *value,
                                const float *kn, const float *qn, const float *cn,
                                float *gate, float *gated, float *normalized) {
    constexpr unsigned width = 2048;
    const unsigned base = blockIdx.x * width + threadIdx.x;
    const unsigned weight = blockIdx.x % s.count * width + threadIdx.x;
    const unsigned v = blockIdx.x / s.count * width + threadIdx.x;
    float ks = 0, qs = 0;
#pragma unroll
    for (unsigned i = 0; i < width; i += 64) {
        const float k = key[base + i], q = query[base + i];
        ks = fmaf(k, k, ks);
        qs = fmaf(q, q, qs);
    }
    const float ki = rsqrtf(wave_sum(ks) / width + s.epsilon);
    const float qi = rsqrtf(wave_sum(qs) / width + s.epsilon);
    float dot = 0;
#pragma unroll
    for (unsigned i = 0; i < width; i += 64) {
        const float k = key[base + i] * ki * kn[weight + i];
        const float q = query[base + i] * qi * qn[weight + i];
        dot = fmaf(k, q, dot);
    }
    const float factor = gate_factor(wave_sum(dot) * rsqrtf(float(width)));
    if (!threadIdx.x)
        gate[blockIdx.x] = factor;
    float vs = 0, g[width / 64];
#pragma unroll
    for (unsigned j = 0; j < width / 64; ++j) {
        g[j] = factor * value[v + 64 * j];
        vs = fmaf(g[j], g[j], vs);
        gated[base + 64 * j] = g[j];
    }
    const float vi = rsqrtf(wave_sum(vs) / width + s.epsilon);
#pragma unroll
    for (unsigned j = 0; j < width / 64; ++j)
        normalized[base + 64 * j] = g[j] * vi * cn[weight + 64 * j];
}

__global__ void gate_value(Groups s, const float *key, const float *query, const float *value,
                           float *gate, float *gated) {
    const unsigned base = blockIdx.x * s.width;
    float dot = 0;
    for (unsigned i = threadIdx.x; i < s.width; i += 64)
        dot += key[base + i] * query[base + i];
    dot = wave_sum(dot) * rsqrtf(float(s.width));
    const float factor = gate_factor(dot);
    if (threadIdx.x == 0)
        gate[blockIdx.x] = factor;
    const unsigned start = blockIdx.x / s.count * s.width;
    for (unsigned i = threadIdx.x; i < s.width; i += 64)
        gated[base + i] = factor * value[start + i];
}

__device__ float tap(const void *filter, Type type, size_t i) {
    if (type == Type::f32)
        return static_cast<const float *>(filter)[i];
    const auto bits = static_cast<const uint16_t *>(filter)[i];
    return type == Type::bf16 ? __uint_as_float(unsigned(bits) << 16) : fp16(bits);
}

// Materialize partial prefixes before causal overwrites the live ring.
// For each slot, find its most recent write at or before the prefix end.
__global__ void snapshot_ring(unsigned channels, unsigned length, const unsigned *position,
                              const float *ring, const float *normalized, Snapshots snapshots) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned slot = i / channels;
    if (slot >= length)
        return;
    const unsigned last = blockIdx.y;
    const unsigned age = ((*position + last) % length + length - slot) % length;
    snapshots.ring[last * snapshots.stride + i] =
        age <= last ? normalized[(last - age) * channels + i % channels] : ring[i];
}

// A lane owns one channel across the chunk. Read the oldest tap before
// overwriting its ring slot, including when the chunk wraps multiple times.
__global__ void causal(unsigned channels, unsigned tokens, unsigned position,
                       const unsigned *position_device, History h, const void *filter, Type type,
                       const float *normalized, const float *gated, float *convolved,
                       float *residual) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    const unsigned length = (h.taps - 1) * h.dilation;
    const auto base = size_t(c) * h.taps;
    const unsigned base_position = position_device ? *position_device : position;
    for (unsigned t = 0; t < tokens; ++t) {
        const unsigned pos = base_position + t;
        const unsigned i = t * channels + c;
        float sum = normalized[i] * tap(filter, type, base + h.taps - 1);
        for (unsigned j = 1; j < h.taps; ++j) {
            const unsigned lag = j * h.dilation;
            if (pos >= lag) {
                const size_t slot = (pos - lag) % length;
                sum += h.ring[slot * channels + c] * tap(filter, type, base + h.taps - 1 - j);
            }
        }
        h.ring[size_t(pos % length) * channels + c] = normalized[i];
        const float activated = sum / (1.f + expf(-sum));
        convolved[i] = activated;
        residual[i] += gated[i] + activated;
    }
}
} // namespace
} // namespace minfer::ple
