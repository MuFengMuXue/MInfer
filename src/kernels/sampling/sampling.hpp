#pragma once
#include <hip/hip_runtime_api.h>

namespace minfer {

hipError_t softcap(float *values, unsigned count, float cap, hipStream_t stream);

struct LogPartition {
    double sum;
    float peak, target;
};

// One vocabulary shard's greedy candidate. index is the global vocabulary id.
struct GreedyCandidate {
    float value;
    uint32_t index;
    uint32_t nonfinite;
};

// First global maximum: larger value wins, equal values choose the smaller id.
inline uint32_t greedy_choice(const GreedyCandidate &a, const GreedyCandidate &b) {
    if (b.value > a.value || (b.value == a.value && b.index < a.index))
        return b.index;
    return a.index;
}

// Reduce one vocabulary shard after projection and softcap. Every element is
// checked for NaN/Inf; first maximum within the shard follows vocabulary order.
// Partial storage holds vocab_candidate_partials entries per row.
constexpr unsigned vocab_candidate_partials = 32;
hipError_t vocab_candidate(const float *logits, unsigned width, unsigned first,
                           GreedyCandidate *out, GreedyCandidate *partials,
                           hipStream_t stream, const uint32_t *allowed = nullptr, unsigned rows = 1);

// One vocabulary shard per GPU, one partition function per input position.
hipError_t log_partition(const float *logits, unsigned width, unsigned first,
                         const unsigned *targets, unsigned rows, LogPartition *out,
                         hipStream_t stream);

// Either input may alias the output.
hipError_t add_f32(const float *a, const float *b, float *out, unsigned count, hipStream_t stream);
inline hipError_t sum_tp2(const float *rank0, const float *rank1, float *out, unsigned count,
                          hipStream_t stream) {
    return add_f32(rank0, rank1, out, count, stream);
}
// Direct P2P only. Round the local partial to the same precision as its mirror.
hipError_t sum_tp2_bf16(float *local, const uint16_t *peer, unsigned count, hipStream_t stream);
hipError_t add_tp2_bf16_f32(float *state, const float *local, const uint16_t *peer,
                            unsigned count, hipStream_t stream);
} // namespace minfer
