#include "comm/mailbox.hpp"
#include "kernels/residual/decode_norm.hip.hpp"
#include <cstdlib>
#include <string_view>
#include <hip/hip_runtime.h>

namespace minfer::core {
namespace {

// A single workgroup owns the whole vector. Both ranks publish before
// waiting. To publish s+2, the peer must have received our s+1, which
// our stream only publishes after finishing all reads of slot s.
__global__ void exchange_row(unsigned rank, DecodeHeader *local, DecodeHeader *remote,
                             unsigned *failure, float *partial, unsigned width) {
    __shared__ unsigned seq, stop;
    if (threadIdx.x == 0) {
        seq = local->sequence + 1;
        stop = local->stopped;
    }
    __syncthreads();
    if (stop)
        return;

    const unsigned slot = seq & 1;
    const size_t offset = size_t(slot) * width;
    auto *dst = reinterpret_cast<float *>(remote + 1) + offset;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        dst[i] = partial[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(&remote->ready[slot], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const auto start = clock64();
        while (__hip_atomic_load(&local->ready[slot], __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
            if (clock64() - start > 2000000000LL) {
                // Later exchanges on this stream must not publish or wait.
                local->stopped = 1;
                *failure = 1;
                stop = 1;
                break;
            }
        }
        local->sequence = seq;
        for (auto &reader : local->reader_sequence[0])
            reader = seq;
    }
    __syncthreads();
    if (stop)
        return;
    const auto *src = reinterpret_cast<const float *>(local + 1) + offset;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        partial[i] = rank ? src[i] + partial[i] : partial[i] + src[i];
}

// Keep each lane's local values live across the handshake. Multiple
// vectors cover wider rows. Verification assigns each 2048-value stripe
// its own pair of flags so no grid-wide synchronization is required.
template <unsigned Vectors, bool Striped = false, bool Normalize = false>
__global__ __launch_bounds__(512) void exchange_row_vec(unsigned rank, DecodeHeader *local,
                                                        DecodeHeader *remote, unsigned *failure,
                                                        float *partial, unsigned width,
                                                        DecodeNorm norm = {}) {
    __shared__ unsigned seq, stop;
    const unsigned tid = threadIdx.x;
    static_assert(!Striped || Vectors == 1);
    static_assert(!Normalize || Striped);
    const unsigned stripe = Striped ? blockIdx.x : 0;
    const bool sender = !Normalize || blockIdx.y == 0;
    const unsigned group = sender ? 0 : blockIdx.y - 1;
    auto &sequence = !sender ? local->reader_sequence[stripe][group]
                           : (stripe ? local->extra_sequence[stripe - 1] : local->sequence);
    if (tid == 0) {
        seq = sequence + 1;
        stop = __hip_atomic_load(&local->stopped, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    // Read the local partial while lane zero obtains the mailbox sequence.
    const auto *own = reinterpret_cast<const float4 *>(partial);
    const unsigned count = width / 4;
    float4 value[Vectors]{};
#pragma unroll
    for (unsigned j = 0; j < Vectors; ++j) {
        const unsigned i = tid + (stripe + j) * 512;
        if (i < count)
            value[j] = own[i];
    }
    // Prepare local HC inputs before waiting for the remote partial.
    const unsigned hc = (stripe * 4 + group) * 512 + tid;
    float4 state{}, weight{};
    float coeff{};
    if (!sender) {
        state = reinterpret_cast<const float4 *>(norm.state)[hc];
        weight = reinterpret_cast<const float4 *>(norm.weight)[group * 512 + tid];
        coeff = 2.f * (1.f / (1.f + expf(-norm.injection[stripe * 4 + group])));
    }
    __syncthreads();
    if (stop)
        return;

    const unsigned slot = seq & 1;
    const size_t offset = size_t(slot) * width;
    // One workgroup publishes each row while four independent groups
    // prepare the HC inputs and acquire the peer row. The next launch on
    // this stream cannot reuse a slot until all four readers have finished.
    if (sender) {
        auto *dst = reinterpret_cast<float4 *>(reinterpret_cast<float *>(remote + 1) + offset);
#pragma unroll
        for (unsigned j = 0; j < Vectors; ++j) {
            const unsigned i = tid + (stripe + j) * 512;
            if (i < count)
                dst[i] = value[j];
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            auto *tx = stripe ? remote->extra_ready[stripe - 1] : remote->ready;
            __hip_atomic_store(&tx[slot], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            sequence = seq;
            if constexpr (!Normalize)
                for (auto &reader : local->reader_sequence[stripe])
                    reader = seq;
        }
        if constexpr (Normalize)
            return;
    }
    if (tid == 0) {
        auto *rx = stripe ? local->extra_ready[stripe - 1] : local->ready;
        if constexpr (Normalize)
            sequence = seq;
        const auto start = clock64();
        while (__hip_atomic_load(&rx[slot], __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
            if (clock64() - start > 2000000000LL) {
                __hip_atomic_store(&local->stopped, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(failure, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                stop = 1;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    if (stop)
        return;
    __builtin_amdgcn_buffer_wbinvl1();
    const auto *src =
        reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(local + 1) + offset);
#pragma unroll
    for (unsigned j = 0; j < Vectors; ++j) {
        const unsigned i = tid + (stripe + j) * 512;
        if (i >= count)
            continue;
        const float4 peer = src[i];
        float4 out;
        if (rank) {
            out.x = __fadd_rn(peer.x, value[j].x);
            out.y = __fadd_rn(peer.y, value[j].y);
            out.z = __fadd_rn(peer.z, value[j].z);
            out.w = __fadd_rn(peer.w, value[j].w);
        } else {
            out.x = __fadd_rn(value[j].x, peer.x);
            out.y = __fadd_rn(value[j].y, peer.y);
            out.z = __fadd_rn(value[j].z, peer.z);
            out.w = __fadd_rn(value[j].w, peer.w);
        }
        if constexpr (Normalize) {
            const float4 v = state + coeff * out;
            reinterpret_cast<float4 *>(norm.state)[hc] = v;
            residual::normalize_group(v, weight, norm.epsilon, hc, norm.normalized,
                                      {norm.values, norm.scales});
        } else
            reinterpret_cast<float4 *>(partial)[i] = out;
    }
}

bool vector_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_DECODE_MAILBOX_VEC");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

bool aligned16(const void *ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % alignof(float4) == 0;
}

} // namespace

hipError_t decode_sum_norm(unsigned rank, DecodePort port, float *partial, unsigned tokens,
                           DecodeNorm norm, hipStream_t stream) {
    if (rank > 1 || !tokens || tokens > 8 || !port.local || !port.remote || !port.mapped_failure ||
        !partial || !norm.injection || !norm.weight || !norm.state || !norm.normalized ||
        !norm.values || !norm.scales || !(norm.epsilon > 0))
        return hipErrorInvalidValue;
    if (!vector_enabled() ||
        !aligned16(partial) || !aligned16(norm.weight) || !aligned16(norm.state) ||
        !aligned16(norm.normalized) || !aligned16(norm.values))
        return hipErrorNotSupported;
    exchange_row_vec<1, true, true><<<dim3(tokens, 5), 512, 0, stream>>>(
        rank, port.local, port.remote, port.mapped_failure, partial, tokens * 2048, norm);
    return hipGetLastError();
}

hipError_t decode_sum(unsigned rank, DecodePort port, float *partial, unsigned width,
                      hipStream_t stream) {
    const void *local_payload = reinterpret_cast<const char *>(port.local) + sizeof(DecodeHeader);
    const void *remote_payload = reinterpret_cast<const char *>(port.remote) + sizeof(DecodeHeader);
    const bool vector = vector_enabled() && width && width % 4 == 0 && width / 4 <= 4096 &&
                        aligned16(partial) && aligned16(local_payload) &&
                        aligned16(remote_payload);
    if (vector && width > 2048 && width % 2048 == 0)
        exchange_row_vec<1, true><<<width / 2048, 512, 0, stream>>>(
            rank, port.local, port.remote, port.mapped_failure, partial, width);
    else if (vector && width > 8192)
        exchange_row_vec<8><<<1, 512, 0, stream>>>(
            rank, port.local, port.remote, port.mapped_failure, partial, width);
    else if (vector && width > 4096)
        exchange_row_vec<4><<<1, 512, 0, stream>>>(
            rank, port.local, port.remote, port.mapped_failure, partial, width);
    else if (vector && width > 2048)
        exchange_row_vec<2><<<1, 512, 0, stream>>>(
            rank, port.local, port.remote, port.mapped_failure, partial, width);
    else if (vector)
        exchange_row_vec<1><<<1, 512, 0, stream>>>(
            rank, port.local, port.remote, port.mapped_failure, partial, width);
    else
        exchange_row<<<1, 256, 0, stream>>>(rank, port.local, port.remote, port.mapped_failure,
                                            partial, width);
    return hipGetLastError();
}
} // namespace minfer::core
