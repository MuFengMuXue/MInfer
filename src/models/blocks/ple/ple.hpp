#pragma once

#include "kernels/ple/types.hpp"
#include "kernels/norm/norm.hpp"
#include "kernels/gemm/matmul.hpp"

namespace minfer::ple {
struct Weights {
    quant::Binding table, key, value;
    const float *key_norm, *query_norm, *conv_norm;
    const void *filter; // [channel][tap], oldest first
    quant::Type filter_type = quant::Type::f16;
};

struct Workspace {
    quant::Activations x;
    uint32_t *indices;
    float *embedding, *key, *value, *normalized_key, *query, *gate;
    float *gated, *normalized, *convolved;
};

// Rows are host indices in token-major order. Keep them valid until the stream completes.
hipError_t apply(Groups shape, Weights w, History history, Workspace tmp, std::span<const uint32_t> rows,
                 unsigned position, float *residual, hipStream_t stream);

// Graph-friendly path: row IDs and absolute position live in device memory
// and are updated outside the captured graph.
hipError_t apply_device(Groups shape, Weights w, History history, Workspace tmp,
                        const uint32_t *rows, unsigned row_count, const unsigned *position,
                        float *residual, hipStream_t stream, Snapshots snapshots = {});
} // namespace minfer::ple
