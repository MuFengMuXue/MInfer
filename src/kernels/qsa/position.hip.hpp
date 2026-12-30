#pragma once

#include "kernels/qsa/prepare.hip.hpp"
#include "kernels/qsa/layout.hpp"
#include "kernels/qsa/score.hip.hpp"

namespace minfer::qsa {
namespace {
__global__ void store_keys_at(const float *key, uint16_t *raw, const unsigned *position,
                              unsigned width) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        const size_t base = size_t(*position) * width;
        raw[base + i] = __builtin_bit_cast(uint16_t, _Float16(key[i]));
    }
}

__global__ void pool_keys_at(Index s, State state, const float *norm, const unsigned *position) {
    const unsigned pos = *position;
    if ((pos + 1) % s.group != 0)
        return;
    pool_row(s, state, norm, (pos + 1) / s.group - 1);
}

__global__ void rotate_queries_at(Index s, float *queries, const float *norm,
                                  const unsigned *position) {
    rotate_row(s, queries + blockIdx.x * s.width, norm, *position);
}

__global__ void score_groups_at(Index s, const uint16_t *pooled, Workspace tmp,
                                const unsigned *position, unsigned stride) {
    const unsigned t = blockIdx.y, p = blockIdx.x;
    const unsigned complete = (*position + t + 1) / s.group;
    if (p >= complete || complete <= s.top_tokens / s.group)
        return;
    const auto *key = pooled + size_t(p) * s.width;
    const bool packed = packed_index_keys(s);
    float sum = 0;
    for (unsigned h = 0; h < s.heads; ++h) {
        const auto *q = tmp.query + (size_t(t) * s.heads + h) * s.width;
        float score = 0;
        for (unsigned i = threadIdx.x; i < s.width; i += 64) {
            const unsigned offset = packed ? packed_key_offset(i) : i;
            score += q[i] * quant::fp16(key[offset]);
        }
        sum += fmaxf(0.f, wave_sum(score));
    }
    if (!threadIdx.x)
        tmp.scores[size_t(t) * stride + p] = sum * rsqrtf(float(s.width));
}

__global__ void choose_at_serial(Index s, Workspace tmp, const unsigned *position, unsigned stride) {
    const unsigned t = blockIdx.x, lane = threadIdx.x;
    const unsigned complete = (*position + t + 1) / s.group;
    const unsigned limit = s.top_tokens / s.group;
    uint8_t *keep = tmp.keep + size_t(t) * stride;
    if (complete <= limit) {
        for (unsigned p = lane; p < complete; p += 64)
            keep[p] = 1;
        return;
    }
    const float *scores = tmp.scores + size_t(t) * stride;
    unsigned cutoff = 0;
    for (unsigned bit = 1u << 30; bit; bit >>= 1) {
        const unsigned candidate = cutoff | bit;
        unsigned count = 0;
        for (unsigned p = lane; p < complete; p += 64)
            count += __float_as_uint(scores[p]) >= candidate;
        for (unsigned shift = 32; shift; shift /= 2)
            count += __shfl_xor(count, shift, 64);
        if (count >= limit)
            cutoff = candidate;
    }
    unsigned better = 0;
    for (unsigned p = lane; p < complete; p += 64)
        better += __float_as_uint(scores[p]) > cutoff;
    for (unsigned shift = 32; shift; shift /= 2)
        better += __shfl_xor(better, shift, 64);
    unsigned equal = 0;
    for (unsigned start = 0; start < complete; start += 64) {
        const unsigned p = start + lane;
        const unsigned bits = p < complete ? __float_as_uint(scores[p]) : UINT32_MAX;
        const auto ties = __ballot(bits == cutoff);
        const unsigned before = __popcll(ties & ((1ULL << lane) - 1));
        if (p < complete)
            keep[p] = bits > cutoff || (bits == cutoff && better + equal + before < limit);
        equal += __popcll(ties);
    }
}
} // namespace
} // namespace minfer::qsa
