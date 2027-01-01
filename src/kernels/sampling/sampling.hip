#include "kernels/sampling/sampling.hpp"
#include "kernels/common/bf16.hip.hpp"
#include "kernels/common/softcap.hip.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace minfer {
namespace {
constexpr unsigned threads = 256;

__global__ void cap_values(float *values, unsigned count, float cap) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = softcap_value(values[i], cap);
}

__global__ void partition(const float *logits, unsigned width, unsigned first,
                          const unsigned *targets, LogPartition *out) {
    const unsigned lane = threadIdx.x;
    const auto *row = logits + size_t(blockIdx.x) * width;
    __shared__ float maxima[threads];
    __shared__ double sums[threads];
    float local = -INFINITY;
    for (unsigned i = lane; i < width; i += threads)
        local = fmaxf(local, row[i]);
    maxima[lane] = local;
    __syncthreads();
    for (unsigned step = threads / 2; step; step /= 2) {
        if (lane < step)
            maxima[lane] = fmaxf(maxima[lane], maxima[lane + step]);
        __syncthreads();
    }
    const float peak = maxima[0];
    double sum = 0;
    for (unsigned i = lane; i < width; i += threads)
        sum += exp(double(row[i]) - peak);
    sums[lane] = sum;
    __syncthreads();
    for (unsigned step = threads / 2; step; step /= 2) {
        if (lane < step)
            sums[lane] += sums[lane + step];
        __syncthreads();
    }
    if (!lane) {
        const unsigned index = targets[blockIdx.x] - first;
        out[blockIdx.x] = {sums[0], peak, index < width ? row[index] : 0.f};
    }
}

constexpr unsigned candidate_threads = 256;
constexpr unsigned candidate_waves = candidate_threads / 64;
static_assert(minfer::vocab_candidate_partials <= 64);

__device__ __forceinline__ void merge_candidate(float &value, unsigned &index, unsigned &bad,
                                                float other, unsigned other_index,
                                                unsigned other_bad) {
    if (other > value || (other == value && other_index < index)) {
        value = other;
        index = other_index;
    }
    bad |= other_bad;
}

__device__ __forceinline__ void wave_reduce_candidate(float &value, unsigned &index,
                                                      unsigned &bad) {
#pragma unroll
    for (int mask = 32; mask; mask >>= 1) {
        const float other = __shfl_xor(value, mask);
        const unsigned other_index = __shfl_xor(index, mask);
        const unsigned other_bad = __shfl_xor(bad, mask);
        merge_candidate(value, index, bad, other, other_index, other_bad);
    }
}

template<bool masked>
__global__ __launch_bounds__(candidate_threads)
void vocab_candidate_partial(const float *row, unsigned width, unsigned first,
                             GreedyCandidate *partials, const uint32_t *allowed) {
    row += size_t(blockIdx.y) * width;
    partials += blockIdx.y * gridDim.x;
    __shared__ float values[candidate_waves];
    __shared__ unsigned indices[candidate_waves];
    __shared__ unsigned nonfinite[candidate_waves];
    const unsigned tid = threadIdx.x;
    const unsigned stride = gridDim.x * candidate_threads;
    float value = -INFINITY;
    unsigned index = UINT32_MAX;
    unsigned bad = 0;
    for (unsigned i = blockIdx.x * candidate_threads + tid; i < width; i += stride) {
        const float x = row[i];
        if (!isfinite(x))
            bad = 1;
        if constexpr (masked) {
            const unsigned id = first + i;
            if (!(allowed[id / 32] & (1u << (id % 32))))
                continue;
        }
        merge_candidate(value, index, bad, x, i, 0);
    }
    wave_reduce_candidate(value, index, bad);
    if ((tid & 63u) == 0) {
        const unsigned wave = tid >> 6;
        values[wave] = value;
        indices[wave] = index;
        nonfinite[wave] = bad;
    }
    __syncthreads();
    if (tid < 64) {
        value = tid < candidate_waves ? values[tid] : -INFINITY;
        index = tid < candidate_waves ? indices[tid] : UINT32_MAX;
        bad = tid < candidate_waves ? nonfinite[tid] : 0;
        wave_reduce_candidate(value, index, bad);
        if (tid == 0)
            partials[blockIdx.x] = {value, index == UINT32_MAX ? UINT32_MAX : first + index,
                                    bad};
    }
}

__global__ void vocab_candidate_final(const GreedyCandidate *partials, unsigned count,
                                      GreedyCandidate *out) {
    const unsigned tid = threadIdx.x;
    partials += blockIdx.x * count;
    float value = tid < count ? partials[tid].value : -INFINITY;
    unsigned index = tid < count ? partials[tid].index : UINT32_MAX;
    unsigned bad = tid < count ? partials[tid].nonfinite : 0;
    wave_reduce_candidate(value, index, bad);
    if (tid == 0)
        out[blockIdx.x] = {value, index, bad};
}

__global__ void add(const float *a, const float *b, float *out, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = a[i] + b[i];
}
__global__ void add_bf16(float *local, const uint16_t *peer, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        local[i] = unpack_bf16(pack_bf16(local[i])) + unpack_bf16(peer[i]);
}
__global__ void add_bf16_f32(float *state, const float *local, const uint16_t *peer,
                             unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float partial = unpack_bf16(pack_bf16(local[i])) + unpack_bf16(peer[i]);
        state[i] = state[i] + partial;
    }
}
} // namespace

hipError_t sum_tp2_bf16(float *local, const uint16_t *peer, unsigned count, hipStream_t stream) {
    if (!local || !peer || !count)
        return hipErrorInvalidValue;
    add_bf16<<<1 + (count - 1) / 256, 256, 0, stream>>>(local, peer, count);
    return hipGetLastError();
}

hipError_t add_tp2_bf16_f32(float *state, const float *local, const uint16_t *peer,
                            unsigned count, hipStream_t stream) {
    if (!state || !local || !peer || !count)
        return hipErrorInvalidValue;
    add_bf16_f32<<<1 + (count - 1) / 256, 256, 0, stream>>>(state, local, peer, count);
    return hipGetLastError();
}

hipError_t softcap(float *values, unsigned count, float cap, hipStream_t stream) {
    if (!values || !count || !std::isfinite(cap) || cap < 0)
        return hipErrorInvalidValue;
    if (!cap)
        return hipSuccess;
    cap_values<<<1 + (count - 1) / threads, threads, 0, stream>>>(values, count, cap);
    return hipGetLastError();
}

hipError_t vocab_candidate(const float *logits, unsigned width, unsigned first,
                           GreedyCandidate *out, GreedyCandidate *partials,
                           hipStream_t stream, const uint32_t *allowed, unsigned rows) {
    if (!logits || !out || !partials || !width || !rows || rows > 65535 || first > UINT32_MAX - width)
        return hipErrorInvalidValue;
    const unsigned blocks = std::min(vocab_candidate_partials,
                                     (width + candidate_threads - 1) / candidate_threads);
    const dim3 grid(blocks, rows);
    if (allowed)
        vocab_candidate_partial<true><<<grid, candidate_threads, 0, stream>>>(
            logits, width, first, partials, allowed);
    else
        vocab_candidate_partial<false><<<grid, candidate_threads, 0, stream>>>(
            logits, width, first, partials, nullptr);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    vocab_candidate_final<<<rows, 64, 0, stream>>>(partials, blocks, out);
    return hipGetLastError();
}

hipError_t log_partition(const float *logits, unsigned width, unsigned first,
                         const unsigned *targets, unsigned rows, LogPartition *out,
                         hipStream_t stream) {
    if (!logits || !targets || !out || !rows || !width || width > INT32_MAX || first > UINT32_MAX - width)
        return hipErrorInvalidValue;
    partition<<<rows, threads, 0, stream>>>(logits, width, first, targets, out);
    return hipGetLastError();
}

hipError_t add_f32(const float *a, const float *b, float *out, unsigned count,
                   hipStream_t stream) {
    if (!a || !b || !out || !count)
        return hipErrorInvalidValue;
    add<<<1 + (count - 1) / 256, 256, 0, stream>>>(a, b, out, count);
    return hipGetLastError();
}
} // namespace minfer
