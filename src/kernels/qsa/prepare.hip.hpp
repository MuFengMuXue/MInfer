#pragma once

#include "kernels/qsa/types.hpp"
#include "kernels/qsa/layout.hpp"
#include <hip/hip_runtime.h>
#include "kernels/attention/rope.hip.hpp"
#include "kernels/quant/traits.hip.hpp"

namespace minfer::qsa {
namespace {
__global__ void store_keys(const float *key, uint16_t *raw, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        raw[i] = __builtin_bit_cast(uint16_t, _Float16(key[i]));
}

__device__ void pool_row(Index s, State state, const float *norm, unsigned pool) {
    const unsigned start = pool * s.group;
    __shared__ float x[256];
    for (unsigned i = threadIdx.x; i < s.width; i += 64) {
        float sum = 0;
        for (unsigned j = 0; j < s.group; ++j)
            sum += quant::fp16(state.raw[size_t(start + j) * s.width + i]);
        x[i] = sum / s.group;
    }
    __syncthreads();
    attention::normalize_rotate(x, norm, s.width, s.rotation, start);
    const bool packed = packed_index_keys(s);
    for (unsigned i = threadIdx.x; i < s.width; i += 64) {
        const unsigned offset = packed ? packed_key_offset(i) : i;
        state.pooled[size_t(pool) * s.width + offset] =
            __builtin_bit_cast(uint16_t, _Float16(x[i]));
    }
}

__global__ void pool_keys(Index s, State state, const float *norm, unsigned first) {
    pool_row(s, state, norm, first + blockIdx.x);
}

__device__ void rotate_row(Index s, float *row, const float *norm, unsigned position) {
    __shared__ float x[256];
    for (unsigned i = threadIdx.x; i < s.width; i += 64)
        x[i] = row[i];
    __syncthreads();
    attention::normalize_rotate(x, norm, s.width, s.rotation, position);
    for (unsigned i = threadIdx.x; i < s.width; i += 64)
        row[i] = x[i];
}

__global__ void rotate_queries(Index s, float *queries, const float *norm, unsigned position) {
    float *row = queries + (size_t(blockIdx.y) * s.heads + blockIdx.x) * s.width;
    rotate_row(s, row, norm, position + blockIdx.y);
}

// Block zero owns the current raw key and any newly completed pool. Other
// blocks rotate independent query heads. Scoring starts on the same stream
// only after both the pooled key and the queries have been published.
__global__ void prepare_decode(Index s, State state, Workspace tmp, const float *key_norm,
                               const float *query_norm, unsigned position, const unsigned *device) {
    const unsigned pos = device ? *device : position;
    if (blockIdx.x) {
        rotate_row(s, tmp.query + (blockIdx.x - 1) * s.width, query_norm, pos);
        return;
    }
    // Each lane reads back its own FP16 channels in pool_row, preserving
    // the rounding of the standalone store even for the last key.
    for (unsigned i = threadIdx.x; i < s.width; i += 64)
        state.raw[size_t(pos) * s.width + i] = __builtin_bit_cast(uint16_t, _Float16(tmp.key[i]));
    if ((pos + 1) % s.group == 0)
        pool_row(s, state, key_norm, (pos + 1) / s.group - 1);
}
} // namespace
} // namespace minfer::qsa
