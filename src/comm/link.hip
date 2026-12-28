#include <hip/hip_runtime.h>
#include "comm/link.hip.hpp"

namespace minfer::core {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned blocks = 1024;

__device__ unsigned pattern(unsigned index, unsigned seed) {
    return (index * 0x9e3779b9u) ^ seed;
}

__global__ void fill(unsigned* data, unsigned words, unsigned seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        data[i] = pattern(i, seed);
}

__global__ void send(const unsigned* source, unsigned* peer, unsigned words) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        peer[i] = source[i];
}

__global__ void scan(const unsigned* data, unsigned words, unsigned seed, Status* status) {
    unsigned bad = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        bad += data[i] != pattern(i, seed);
    if (bad)
        atomicAdd(&status->errors, bad);
}

template<bool payload>
__device__ void publish(Mailbox* peer, unsigned seq, unsigned sender) {
    if constexpr (payload) {
        for (unsigned i = 0; i < 8; ++i)
            peer->payload[i] = pattern(i, 2 * seq + sender);
    }
    __threadfence_system();
    __hip_atomic_store(&peer->sequence, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

template<bool payload>
__global__ void handshake(unsigned id, Mailbox* local, Mailbox* peer, unsigned rounds,
                          Status* status) {
    // A reply acknowledges consumption. Neither writer can overwrite unread payload.
    for (unsigned seq = 1; seq <= rounds; ++seq) {
        if (id == 0)
            publish<payload>(peer, seq, id);

        const auto start = clock64();
        while (__hip_atomic_load(&local->sequence, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
            if (clock64() - start > 2000000000LL) {
                status->timeout_sequence = seq;
                return;
            }
        }
        if constexpr (payload) {
            for (unsigned i = 0; i < 8; ++i) {
                if (local->payload[i] != pattern(i, 2 * seq + (1 - id)))
                    ++status->errors;
            }
        }
        if (id == 1)
            publish<payload>(peer, seq, id);
    }
}

} // namespace

hipError_t produce(hipStream_t stream, unsigned* data, unsigned words, unsigned seed) {
    fill<<<blocks, threads, 0, stream>>>(data, words, seed);
    return hipGetLastError();
}

hipError_t transfer(hipStream_t stream, const unsigned* source, unsigned* peer, unsigned words) {
    send<<<blocks, threads, 0, stream>>>(source, peer, words);
    return hipGetLastError();
}

hipError_t transfer_bounded(hipStream_t stream, const unsigned* source, unsigned* peer,
                            unsigned words, unsigned blocks) {
    if (!blocks)
        return hipErrorInvalidValue;
    send<<<blocks, threads, 0, stream>>>(source, peer, words);
    return hipGetLastError();
}

hipError_t verify(hipStream_t stream, const unsigned* data, unsigned words, unsigned seed,
                  Status* status) {
    scan<<<blocks, threads, 0, stream>>>(data, words, seed, status);
    return hipGetLastError();
}

hipError_t ping_pong(hipStream_t stream, int id, Mailbox* local, Mailbox* peer,
                     unsigned rounds, bool with_payload, Status* status) {
    if (with_payload)
        handshake<true><<<1, 1, 0, stream>>>(id, local, peer, rounds, status);
    else
        handshake<false><<<1, 1, 0, stream>>>(id, local, peer, rounds, status);
    return hipGetLastError();
}

} // namespace minfer::core
