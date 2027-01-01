#pragma once

#include "kernels/common/reduction.hip.hpp"
#include "kernels/moe/policy.hpp"
#include "kernels/quant/activation.hip.hpp"

namespace minfer::moe {
namespace {
__device__ bool better(float x, unsigned id, float best, unsigned winner) {
    return x > best || (x == best && id < winner);
}

// Both scoring functions are monotone. Select in logit space, then transform
// only the winners. Keep the unscaled softmax specialization free of bias loads.
template<bool standard>
__global__ void select_routes(const float *logits, unsigned experts, unsigned k,
                              unsigned *ids, float *probability, Routing routing,
                              const float *bias, const float *scale, unsigned *order) {
    __shared__ float scores[max_experts];
    const unsigned lane = threadIdx.x;
    const unsigned base = blockIdx.x * k;
    if (order) {
        for (unsigned i = lane; i < k; i += 64)
            order[base + i] = base + i;
    }
    for (unsigned e = lane; e < experts; e += 64) {
        float x = logits[blockIdx.x * experts + e];
        if (!standard && bias)
            x += bias[e];
        scores[e] = fmaxf(x, -INFINITY);
    }
    __syncthreads();
    float peak = 0, total = 0;
    for (unsigned pick = 0; pick < k; ++pick) {
        float best = -INFINITY;
        unsigned winner = UINT32_MAX;
        for (unsigned e = lane; e < experts; e += 64) {
            const float value = scores[e];
            if (better(value, e, best, winner)) {
                best = value;
                winner = e;
            }
        }
        for (unsigned mask = 32; mask; mask >>= 1) {
            const float value = __shfl_xor(best, mask);
            const unsigned id = __shfl_xor(winner, mask);
            if (better(value, id, best, winner)) {
                best = value;
                winner = id;
            }
        }
        if (!lane) {
            if (!pick)
                peak = best;
            float weight;
            if (standard || routing.score == Score::topk_softmax) {
                weight = expf(best - peak);
            } else {
                // Rescale all winners equally when even the largest sigmoid
                // could underflow. The common factor cancels in normalization.
                const float shift = routing.score == Score::normalized_sigmoid ? fminf(peak, 0.f) : 0.f;
                weight = expf(fminf(best, 0.f) - shift) / (1.f + expf(-fabsf(best)));
            }
            ids[base + pick] = winner;
            probability[base + pick] = weight;
            total += weight;
            scores[winner] = NAN; // Exclude this ID even when the remaining logits are -inf.
        }
        __syncthreads();
    }
    if (!lane) {
        for (unsigned i = 0; i < k; ++i) {
            auto &p = probability[base + i];
            if constexpr (standard) {
                p /= total;
            } else {
                if (routing.score != Score::sigmoid && total > 0)
                    p /= total;
                p *= routing.scale;
                if (scale)
                    p *= scale[ids[base + i]];
            }
        }
    }
}

// One wave selects eight of 128 experts. The low ballot wins ties
// across halves; ctz selects the lowest remaining ID within a half.
__global__ __launch_bounds__(64) void select_routes_top8_scaled(
    const float *logits, unsigned *ids, float *probability, const float *scale, unsigned *order) {
    constexpr unsigned k = 8;
    const unsigned lane = threadIdx.x, base = blockIdx.x * k;
    const auto *row = logits + blockIdx.x * 128;
    float low = fmaxf(row[lane], -INFINITY);
    float high = fmaxf(row[lane + 64], -INFINITY);
    float selected = 0;
    unsigned id = 0;
#pragma unroll
    for (unsigned pick = 0; pick < k; ++pick) {
        // NaN marks a removed candidate, distinct from a live -inf.
        float best = fmaxf(fmaxf(low, high), -INFINITY);
        best = fmaxf(best, __shfl_xor(best, 32));
        best = fmaxf(best, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(best), 0x401f)));
        best = fmaxf(best, dpp_source<0x128>(best));
        best = fmaxf(best, dpp_source<0x124>(best));
        best = fmaxf(best, dpp_source<0x4e>(best));
        best = fmaxf(best, dpp_source<0xb1>(best));
        const auto lo = __ballot(low == best);
        const auto hi = __ballot(high == best);
        const unsigned winner = lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll(hi);
        if (lane == pick) {
            selected = best;
            id = winner;
        }
        if (lane == winner)
            low = NAN;
        if (lane + 64 == winner)
            high = NAN;
    }
    const float peak = __shfl(selected, 0);
    const float weight = lane < k ? expf(selected - peak) : 0.f;
    // Replay the generic softmax sum in pick order before applying expert scales.
    float total = 0;
#pragma unroll
    for (unsigned i = 0; i < k; ++i)
        total += __shfl(weight, i);
    if (lane < k) {
        ids[base + lane] = id;
        probability[base + lane] = (total > 0 ? weight / total : weight) * scale[id];
        if (order)
            order[base + lane] = base + lane;
    }
}

// Specialized top-8 selection for 256 experts on one wave. Each lane holds
// four logits in registers; ballots find the smallest expert ID matching the
// reduced maximum, avoiding the shared score updates and ID shuffles of the
// generic loop. Weights are computed in parallel across lanes 0..7, then lane
// 0 replays the original sequential sum; the total is broadcast by shuffle so
// the kernel has no block barrier and can be inlined into a 128-thread block.
__device__ __forceinline__ void select_routes_top8_device(
    unsigned lane, unsigned token, const float *__restrict__ logits,
    unsigned *__restrict__ ids, float *__restrict__ probability,
    unsigned *__restrict__ order) {
    constexpr unsigned experts = 256, k = 8;
    const unsigned base = token * k;
    if (order && lane < k)
        order[base + lane] = base + lane;
    float values[4];
    unsigned eids[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned e = lane + 64 * j;
        values[j] = fmaxf(logits[token * experts + e], -INFINITY);
        eids[j] = e;
    }
    float assigned_best = 0;
#pragma unroll
    for (unsigned pick = 0; pick < k; ++pick) {
        float best = -INFINITY;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if (values[j] > best)
                best = values[j];
        // Same XOR 32..1 tree as the shuffle loop, but DPP removes the
        // per-step shuffle latency; ballots below still pick the lowest ID.
        best = fmaxf(best, __shfl_xor(best, 32));
        best = fmaxf(best, __int_as_float(__builtin_amdgcn_ds_swizzle(
                               __float_as_int(best), 0x401f))); // XOR 16
        best = fmaxf(best, dpp_source<0x128>(best));
        best = fmaxf(best, dpp_source<0x124>(best));
        best = fmaxf(best, dpp_source<0x4e>(best));
        best = fmaxf(best, dpp_source<0xb1>(best));
        uint64_t match = __ballot(values[0] == best);
        unsigned winner;
        if (match) {
            winner = __builtin_ctzll(match);
        } else {
            match = __ballot(values[1] == best);
            if (match) {
                winner = 64 + __builtin_ctzll(match);
            } else {
                match = __ballot(values[2] == best);
                if (match) {
                    winner = 128 + __builtin_ctzll(match);
                } else {
                    match = __ballot(values[3] == best);
                    winner = 192 + __builtin_ctzll(match);
                }
            }
        }
        if (lane == pick) {
            assigned_best = best;
            ids[base + pick] = winner;
        }
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if (eids[j] == winner)
                values[j] = NAN;
    }
    const float peak = __shfl(assigned_best, 0);
    float weight = 0;
    if (lane < k)
        weight = expf(assigned_best - peak);
    float total = 0;
#pragma unroll
    for (unsigned i = 0; i < k; ++i) {
        const float wi = __shfl(weight, i);
        if (lane == 0)
            total += wi;
    }
    total = __shfl(total, 0);
    if (lane < k)
        probability[base + lane] = weight / total;
}

__global__ __launch_bounds__(64) void select_routes_top8(
    const float *__restrict__ logits, unsigned *__restrict__ ids,
    float *__restrict__ probability, unsigned *__restrict__ order) {
    select_routes_top8_device(threadIdx.x, blockIdx.x, logits, ids, probability, order);
}

// The shared-expert gate is one F32 row. Combine its per-token dot product
// with route selection so prefill launches one fewer projection kernel.
__device__ __forceinline__ void shared_gate_row_device(
    unsigned lane, unsigned token, const float *__restrict__ input,
    const float *__restrict__ weight, unsigned width, float *__restrict__ output) {
    const float *x = input + size_t(token) * width;
    float sum = 0;
    for (unsigned i = lane; i < width; i += 64)
        sum += x[i] * weight[i];
    sum = wave_sum(sum);
    if (!lane)
        output[token] = sum;
}

__global__ __launch_bounds__(64) void select_routes_top8_gate(
    const float *__restrict__ logits, unsigned *__restrict__ ids,
    float *__restrict__ probability, unsigned *__restrict__ order,
    const float *__restrict__ input, const float *__restrict__ gate_weight,
    float *__restrict__ shared_logits, unsigned width) {
    shared_gate_row_device(threadIdx.x, blockIdx.x, input, gate_weight, width, shared_logits);
    select_routes_top8_device(threadIdx.x, blockIdx.x, logits, ids, probability, order);
}

// Return only the expert selected at pick `target` (0..7) with the same
// tie/NaN rules as select_routes_top8_device, stopping after that pick.
template <bool Dpp>
__device__ __forceinline__ unsigned select_route_slot_device(unsigned lane,
                                                             const float *__restrict__ logits,
                                                             unsigned target) {
    float values[4];
    unsigned eids[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned e = lane + 64 * j;
        values[j] = fmaxf(logits[e], -INFINITY);
        eids[j] = e;
    }
    unsigned winner = 0;
    for (unsigned pick = 0; pick <= target; ++pick) {
        float best = -INFINITY;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if (values[j] > best)
                best = values[j];
        if constexpr (Dpp) {
            // Rotate within each 16-lane row, then combine the four row maxima.
            // Only the maximum value moves. Ballots below still break ties by id.
            best = fmaxf(best, dpp_source<0x128>(best));
            best = fmaxf(best, dpp_source<0x124>(best));
            best = fmaxf(best, dpp_source<0x122>(best));
            best = fmaxf(best, dpp_source<0x121>(best));
            best = fmaxf(best, __int_as_float(__builtin_amdgcn_ds_swizzle(
                                   __float_as_int(best), 0x401f))); // XOR 16
            best = fmaxf(best, __shfl_xor(best, 32));
        } else {
#pragma unroll
            for (unsigned mask = 32; mask; mask >>= 1) {
                const float other = __shfl_xor(best, mask);
                if (other > best)
                    best = other;
            }
        }
        uint64_t match = __ballot(values[0] == best);
        if (match) {
            winner = __builtin_ctzll(match);
        } else {
            match = __ballot(values[1] == best);
            if (match) {
                winner = 64 + __builtin_ctzll(match);
            } else {
                match = __ballot(values[2] == best);
                if (match) {
                    winner = 128 + __builtin_ctzll(match);
                } else {
                    match = __ballot(values[3] == best);
                    winner = 192 + __builtin_ctzll(match);
                }
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            if (eids[j] == winner)
                values[j] = NAN;
    }
    return winner;
}

// Decode-quantize and top-8 selection are independent after the router
// projection. Quantize uses 128-thread blocks to cover the input; one extra
// block runs selection on its first 64 lanes (one wave), saving a launch and
// overlapping both operations across CUs.
__global__ __launch_bounds__(128) void quantize_input_select_top8(
    const float *__restrict__ input, quant::Activations x, unsigned blocks,
    const float *__restrict__ logits, unsigned *__restrict__ ids,
    float *__restrict__ probability, unsigned *__restrict__ order) {
    const unsigned qblocks = (blocks + 3) / 4;
    if (blockIdx.x == qblocks) {
        if (threadIdx.x < 64)
            select_routes_top8_device(threadIdx.x, 0, logits, ids, probability, order);
        return;
    }
    const size_t i = size_t(blockIdx.x) * 128 + threadIdx.x;
    if (i / 32 < blocks)
        quant::quantize_value(input[i], x, i);
}
} // namespace
} // namespace minfer::moe
