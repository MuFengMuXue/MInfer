#pragma once

#include "minfer.hpp"
#include <hip/hip_runtime_api.h>

namespace minfer::core {

// One writer per flag. Keep the sequence and error latch off the remote
// payload's cache lines. Sequence arithmetic is modulo 2^32.
struct alignas(128) DecodeHeader {
    unsigned ready[2];
    unsigned sequence;
    unsigned stopped;
    // Each additional verification row has an independent handshake.
    // The error latch is shared so a timeout stops all subsequent rows.
    unsigned extra_ready[7][2];
    unsigned extra_sequence[7];
    unsigned readers[8]; // four local HC consumers per stripe
};
static_assert(sizeof(DecodeHeader) == 256);

struct DecodePort {
    DecodeHeader *storage{};
    DecodeHeader *local{}, *remote{};
    unsigned *failure{}, *mapped_failure{};
};

constexpr size_t decode_bytes(unsigned width) {
    return sizeof(DecodeHeader) + 2 * size_t(width) * sizeof(float);
}

struct DecodeNorm {
    const float *injection, *weight;
    float *state, *normalized;
    int8_t *values;
    float *scales;
    float epsilon;
};

hipError_t decode_sum_norm(unsigned rank, DecodePort port, float *partial, unsigned tokens,
                           DecodeNorm norm, hipStream_t stream);

bool decode_enabled();
hipError_t decode_sum(unsigned rank, DecodePort port, float *partial, unsigned width,
                      hipStream_t stream);

} // namespace minfer::core
