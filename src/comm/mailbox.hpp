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
};

struct DecodePort {
    DecodeHeader *storage{};
    DecodeHeader *local{}, *remote{};
    unsigned *failure{}, *mapped_failure{};
};

constexpr size_t decode_bytes(unsigned width) {
    return sizeof(DecodeHeader) + 2 * size_t(width) * sizeof(float);
}

bool decode_enabled();
hipError_t decode_sum(unsigned rank, DecodePort port, float *partial, unsigned width,
                      hipStream_t stream);

} // namespace minfer::core
