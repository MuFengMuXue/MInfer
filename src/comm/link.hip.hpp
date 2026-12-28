#pragma once

#include <hip/hip_runtime_api.h>

namespace minfer::core {

struct alignas(128) Mailbox {
    unsigned sequence;
    unsigned payload[8];
};

struct Status {
    unsigned errors;
    unsigned timeout_sequence;
};

hipError_t produce(hipStream_t stream, unsigned* data, unsigned words, unsigned seed);
hipError_t transfer(hipStream_t stream, const unsigned* source, unsigned* peer, unsigned words);
hipError_t transfer_bounded(hipStream_t stream, const unsigned* source, unsigned* peer,
                            unsigned words, unsigned blocks);
hipError_t verify(hipStream_t stream, const unsigned* data, unsigned words, unsigned seed,
                  Status* status);
hipError_t ping_pong(hipStream_t stream, int id, Mailbox* local, Mailbox* peer,
                     unsigned rounds, bool with_payload, Status* status);

} // namespace minfer::core
