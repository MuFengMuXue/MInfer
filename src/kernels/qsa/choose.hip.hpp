#pragma once

#include "kernels/qsa/types.hpp"
#include <hip/hip_runtime.h>

namespace minfer::qsa {
namespace {
// Nonnegative float scores have the same order as their unsigned bits.
// Find the kth score, then consume equal scores in chronological order.
__global__ void choose_serial(Index s, Workspace tmp, unsigned position, unsigned stride) {
    const unsigned t = blockIdx.x, lane = threadIdx.x;
    const unsigned complete = (position + t + 1) / s.group;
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

// Four wave64s share one token. Scores are cached once in LDS when the
// active complete-group count fits; each wave owns a contiguous segment so
// the ordered equal-score prefix keeps the serial kernel's tie rule.
constexpr unsigned choose_lds_max = 4608;

template <bool Device>
__global__ __launch_bounds__(256, 1) void choose_parallel(
    Index s, Workspace tmp, unsigned position, const unsigned *position_device, unsigned stride) {
    const unsigned t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 6;
    const unsigned lane = tid & 63u;
    const unsigned pos = Device ? *position_device + t : position + t;
    const unsigned complete = (pos + 1u) / s.group;
    const unsigned limit = s.top_tokens / s.group;
    uint8_t *keep = tmp.keep + size_t(t) * stride;
    if (complete <= limit) {
        for (unsigned p = tid; p < complete; p += 256u)
            keep[p] = 1;
        return;
    }
    const float *scores = tmp.scores + size_t(t) * stride;
    const bool use_lds = complete <= choose_lds_max;
    __shared__ uint32_t cache[choose_lds_max];
    __shared__ uint32_t partial[2][4];
    __shared__ uint32_t s_better[4], s_equal[4];
    if (use_lds) {
        for (unsigned p = tid; p < complete; p += 256u)
            cache[p] = __float_as_uint(scores[p]);
        __syncthreads();
    }
    auto bits_at = [&](unsigned p) -> uint32_t {
        return use_lds ? cache[p] : __float_as_uint(scores[p]);
    };
    const unsigned chunk = (complete + 3u) / 4u;
    const unsigned start = min(wave * chunk, complete);
    const unsigned end = min(start + chunk, complete);
    unsigned cutoff = 0;
    unsigned phase = 0;
    for (unsigned bit = 1u << 30; bit; bit >>= 1) {
        const unsigned candidate = cutoff | bit;
        uint32_t count = 0;
        for (unsigned p = start + lane; p < end; p += 64u)
            count += bits_at(p) >= candidate;
        for (unsigned shift = 32; shift; shift >>= 1)
            count += __shfl_xor(count, shift, 64);
        if (lane == 0)
            partial[phase][wave] = count;
        __syncthreads();
        const uint32_t total = partial[phase][0] + partial[phase][1] +
                               partial[phase][2] + partial[phase][3];
        if (total >= limit)
            cutoff = candidate;
        phase ^= 1u;
    }
    uint32_t better = 0, equal = 0;
    for (unsigned p = start + lane; p < end; p += 64u) {
        const uint32_t bits = bits_at(p);
        better += bits > cutoff;
        equal += bits == cutoff;
    }
    for (unsigned shift = 32; shift; shift >>= 1) {
        better += __shfl_xor(better, shift, 64);
        equal += __shfl_xor(equal, shift, 64);
    }
    if (lane == 0) {
        s_better[wave] = better;
        s_equal[wave] = equal;
    }
    __syncthreads();
    const uint32_t better_total = s_better[0] + s_better[1] + s_better[2] + s_better[3];
    uint32_t equal_before = 0;
    for (unsigned w = 0; w < wave; ++w)
        equal_before += s_equal[w];
    uint32_t equal_here = 0;
    for (unsigned base = start; base < end; base += 64u) {
        const unsigned p = base + lane;
        const uint32_t bits = p < end ? bits_at(p) : UINT32_MAX;
        const unsigned long long ties = __ballot(bits == cutoff);
        const uint32_t before = __popcll(ties & ((1ULL << lane) - 1));
        if (p < end)
            keep[p] = uint8_t(bits > cutoff ||
                              (bits == cutoff &&
                               better_total + equal_before + equal_here + before < limit));
        equal_here += uint32_t(__popcll(ties));
    }
}


// The first four waves scan the 256 buckets in descending order. After
// each pass rank is relative to the winning bucket, including ties.
template <bool TrackCount = false, unsigned Waves>
__device__ __forceinline__ unsigned radix_step(uint32_t (&hist)[Waves][256], unsigned shift,
                                               unsigned mask, unsigned &rank, unsigned &prefix,
                                               unsigned &known) {
    __shared__ uint32_t wtotal[4];
    __shared__ uint32_t digit, above, matches;
    const unsigned tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const unsigned bin = 255u - tid;
    unsigned count = 0, scan = 0;
    if (tid == 0) {
        digit = 0;
        above = 0;
    }
    if (tid < 256) {
#pragma unroll
        for (unsigned w = 0; w < Waves; ++w)
            count += hist[w][bin];
        scan = count;
#pragma unroll
        for (unsigned offset = 1; offset < 64; offset <<= 1) {
            const unsigned prev = __shfl_up(scan, offset, 64);
            if (lane >= offset)
                scan += prev;
        }
        if (lane == 63)
            wtotal[wave] = scan;
    }
    __syncthreads();
    if (tid < 256) {
        for (unsigned w = 0; w < wave; ++w)
            scan += wtotal[w];
        if (bin <= mask && scan >= rank && scan - count < rank) {
            digit = bin;
            if constexpr (TrackCount)
                matches = count;
            above = scan - count;
        }
    }
    __syncthreads();
    prefix |= digit << shift;
    rank -= above;
    known |= mask << shift;
    return TrackCount ? matches : 0;
}

// Four-pass 8-bit radix selection for the same 31-bit nonnegative score order.
// Each pass histograms the next 8 (last 7) bits of values matching the chosen
// prefix, then selects the boundary bucket with a warp prefix scan of 256
// bins in reverse order. The tie/order mask pass is identical to
// choose_parallel; the resulting cutoff and keep bytes are bitwise identical.
template <bool Device>
__global__ __launch_bounds__(256, 1) void choose_radix(
    Index s, Workspace tmp, unsigned position, const unsigned *position_device, unsigned stride) {
    const unsigned t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned wave = tid >> 6;
    const unsigned lane = tid & 63u;
    const unsigned pos = Device ? *position_device + t : position + t;
    const unsigned complete = (pos + 1u) / s.group;
    const unsigned limit = s.top_tokens / s.group;
    uint8_t *keep = tmp.keep + size_t(t) * stride;
    if (complete <= limit) {
        for (unsigned p = tid; p < complete; p += 256u)
            keep[p] = 1;
        return;
    }
    const float *scores = tmp.scores + size_t(t) * stride;
    const bool use_lds = complete <= choose_lds_max;
    __shared__ uint32_t cache[choose_lds_max];
    __shared__ uint32_t hist[4][256];
    __shared__ uint32_t s_better[4], s_equal[4];
    if (use_lds) {
        for (unsigned p = tid; p < complete; p += 256u)
            cache[p] = __float_as_uint(scores[p]);
        __syncthreads();
    }
    auto bits_at = [&](unsigned p) -> uint32_t {
        return use_lds ? cache[p] : __float_as_uint(scores[p]);
    };
    const unsigned chunk = (complete + 3u) / 4u;
    const unsigned start = min(wave * chunk, complete);
    const unsigned end = min(start + chunk, complete);
    constexpr unsigned shifts[4] = {23, 15, 7, 0};
    constexpr uint32_t digit_masks[4] = {0xffu, 0xffu, 0xffu, 0x7fu};
    uint32_t prefix = 0, known = 0, rank = limit;
#pragma unroll
    for (unsigned pass = 0; pass < 4; ++pass) {
        const unsigned shift = shifts[pass];
        const uint32_t dmask = digit_masks[pass];
        for (unsigned i = tid; i < 4 * 256; i += 256)
            (&hist[0][0])[i] = 0;
        __syncthreads();
        for (unsigned p = start + lane; p < end; p += 64u) {
            const uint32_t bits = bits_at(p);
            if ((bits & known) == prefix)
                atomicAdd(&hist[wave][(bits >> shift) & dmask], 1u);
        }
        __syncthreads();
        radix_step(hist, shift, dmask, rank, prefix, known);
    }
    const uint32_t cutoff = prefix;
    uint32_t better = 0, equal = 0;
    for (unsigned p = start + lane; p < end; p += 64u) {
        const uint32_t bits = bits_at(p);
        better += bits > cutoff;
        equal += bits == cutoff;
    }
    for (unsigned shift = 32; shift; shift >>= 1) {
        better += __shfl_xor(better, shift, 64);
        equal += __shfl_xor(equal, shift, 64);
    }
    if (lane == 0) {
        s_better[wave] = better;
        s_equal[wave] = equal;
    }
    __syncthreads();
    const uint32_t better_total = s_better[0] + s_better[1] + s_better[2] + s_better[3];
    uint32_t equal_before = 0;
    for (unsigned w = 0; w < wave; ++w)
        equal_before += s_equal[w];
    uint32_t equal_here = 0;
    for (unsigned base = start; base < end; base += 64u) {
        const unsigned p = base + lane;
        const uint32_t bits = p < end ? bits_at(p) : UINT32_MAX;
        const unsigned long long ties = __ballot(bits == cutoff);
        const uint32_t before = __popcll(ties & ((1ULL << lane) - 1));
        if (p < end)
            keep[p] = uint8_t(bits > cutoff ||
                              (bits == cutoff &&
                               better_total + equal_before + equal_here + before < limit));
        equal_here += uint32_t(__popcll(ties));
    }
}

// One query row per block. Each wave owns a contiguous slice so equal scores can
// be consumed in time order without sorting or a second kernel.
template <unsigned Keys, bool EmitIds = false, bool Stream = false>
__global__ __launch_bounds__(1024, 1) void choose_registers(
    float *scores, uint8_t *keep, unsigned position, const unsigned *device,
    unsigned group, unsigned limit, unsigned stride) {
    constexpr unsigned waves = 16;
    const unsigned tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const unsigned t = blockIdx.x;
    const unsigned complete = ((device ? *device : position) + t + 1) / group;
    scores += size_t(t) * stride;
    keep += size_t(t) * stride;
    // Prefill tiles can mix dense and sparse rows; dense rows have no scores.
    if (complete <= limit) {
        for (unsigned p = tid; p < complete; p += 1024)
            keep[p] = 1;
        return;
    }
    const unsigned chunk = (complete + waves - 1) / waves;
    const unsigned start = min(wave * chunk, complete);
    const unsigned end = min(start + chunk, complete);
    // Keep the first Keys rows per wave in VGPRs. Only the excess
    // participates in the streaming passes, with no context-length cap.
    const unsigned tail = start + 64 * Keys;
    uint32_t keys[Keys];
#pragma unroll
    for (unsigned i = 0; i < Keys; ++i) {
        const unsigned p = start + lane + 64 * i;
        keys[i] = p < end ? __float_as_uint(scores[p]) : UINT32_MAX;
    }
    __shared__ uint32_t hist[waves][256];
    // Valid scores have sign bit zero. Reject padding in the prefix test.
    constexpr bool mask_only = !EmitIds && !Stream;
    unsigned matches = 0;
    unsigned prefix = 0, known = 0x80000000u, rank = limit;
#pragma unroll 1
    for (unsigned pass = 0; pass < 4; ++pass) {
        const unsigned shift = pass == 3 ? 0 : 23 - pass * 8;
        const unsigned mask = pass == 3 ? 127 : 255;
        for (unsigned i = lane; i < 256; i += 64)
            hist[wave][i] = 0;
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < Keys; ++i) {
            const unsigned bits = keys[i];
            if ((bits & known) == prefix)
                atomicAdd(&hist[wave][(bits >> shift) & mask], 1u);
        }
        if constexpr (Stream) {
#pragma unroll 4
            for (unsigned p = tail + lane; p < end; p += 64) {
                const unsigned bits = __float_as_uint(scores[p]);
                if ((bits & known) == prefix)
                    atomicAdd(&hist[wave][(bits >> shift) & mask], 1u);
            }
        }
        __syncthreads();
        matches = radix_step<mask_only>(hist, shift, mask, rank, prefix, known);
        // The prefix is the lower bound of the winning bucket. Once the
        // entire bucket fits, no lower bits can change the mask.
        if constexpr (mask_only) {
            if (rank == matches)
                break;
        }
    }

    if constexpr (EmitIds) {
        // Cache two predicate bits per key. Once every wave has finished
        // reading its keys, the score row can hold the compact group IDs.
        static_assert(Keys <= 32);
        unsigned above = 0, tied = 0;
#pragma unroll
        for (unsigned i = 0; i < Keys; ++i) {
            above |= unsigned(keys[i] != UINT32_MAX && keys[i] > prefix) << i;
            tied |= unsigned(keys[i] == prefix) << i;
        }
        unsigned better = __popc(above), equal = __popc(tied);
        if constexpr (Stream) {
            // Cache overflow predicates before reusing scores for IDs.
            // No wave may read scores after the counts barrier below.
            for (unsigned p = tail + lane; p < end; p += 64) {
                const unsigned bits = __float_as_uint(scores[p]);
                better += bits > prefix;
                equal += bits == prefix;
                keep[p] = unsigned(bits > prefix) | (unsigned(bits == prefix) << 1);
            }
        }
        for (unsigned d = 32; d; d >>= 1) {
            better += __shfl_xor(better, d, 64);
            equal += __shfl_xor(equal, d, 64);
        }
        __shared__ uint2 counts[waves];
        if (!lane)
            counts[wave] = make_uint2(better, equal);
        __syncthreads();
        unsigned preceding = 0, prior_ties = 0;
        for (unsigned w = 0; w < wave; ++w) {
            preceding += counts[w].x;
            prior_ties += counts[w].y;
        }
        // rank is the remaining quota at the cutoff. Only its first
        // rank ties contribute to the prefix of the ordered output.
        unsigned offset = preceding + min(prior_ties, rank);
        auto *ids = reinterpret_cast<unsigned *>(scores);
        const auto lower = (1ULL << lane) - 1;
        for (unsigned base = start; base < end; base += 64) {
            unsigned flags = (above & 1u) | ((tied & 1u) << 1);
            if constexpr (Stream) {
                if (base >= tail)
                    flags = base + lane < end ? keep[base + lane] : 0;
            }
            const auto ties = __ballot(flags & 2u);
            const bool live = (flags & 1u) ||
                ((flags & 2u) && prior_ties + __popcll(ties & lower) < rank);
            const auto chosen = __ballot(live);
            if (base + lane < end)
                keep[base + lane] = live;
            if (live)
                ids[offset + __popcll(chosen & lower)] = base + lane;
            offset += __popcll(chosen);
            prior_ties += __popcll(ties);
            above >>= 1;
            tied >>= 1;
        }
        return;
    }

    if constexpr (mask_only) {
        // When every cutoff tie fits, waves can write independently.
        if (rank == matches) {
#pragma unroll
            for (unsigned i = 0; i < Keys; ++i) {
                const unsigned p = start + lane + 64 * i;
                if (p < end)
                    keep[p] = keys[i] >= prefix;
            }
            return;
        }
    }

    // rank now counts exactly how many equal keys to keep.
    unsigned equal = 0;
#pragma unroll
    for (unsigned i = 0; i < Keys; ++i)
        equal += keys[i] == prefix;
    if constexpr (Stream) {
        for (unsigned p = tail + lane; p < end; p += 64)
            equal += __float_as_uint(scores[p]) == prefix;
    }
    for (unsigned offset = 32; offset; offset >>= 1)
        equal += __shfl_xor(equal, offset, 64);
    __shared__ unsigned ties[waves];
    if (!lane)
        ties[wave] = equal;
    __syncthreads();
    unsigned prior = 0;
    for (unsigned w = 0; w < wave; ++w)
        prior += ties[w];
    // Reread once instead of unrolling the ordered writes (SGPR spills).
    for (unsigned base = start; base < end; base += 64) {
        const unsigned p = base + lane;
        const unsigned bits = p < end ? __float_as_uint(scores[p]) : UINT32_MAX;
        const auto ballot = __ballot(bits == prefix);
        const unsigned before = __popcll(ballot & ((1ULL << lane) - 1));
        if (p < end)
            keep[p] = bits > prefix || (bits == prefix && prior + before < rank);
        prior += __popcll(ballot);
    }
}
} // namespace
} // namespace minfer::qsa
