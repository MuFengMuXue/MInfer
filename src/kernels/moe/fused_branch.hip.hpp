#pragma once

#include "kernels/ffn/policy.hpp"
#include "kernels/moe/policy.hpp"
#include "comm/mailbox.hpp"
#include "kernels/quant/activation.hip.hpp"
#include "kernels/quant/dot.hip.hpp"
#include "kernels/quant/traits.hip.hpp"
#include "kernels/common/reduction.hip.hpp"
#include "kernels/common/softcap.hip.hpp"
#include "kernels/common/swiglu.hip.hpp"
#include <hip/hip_cooperative_groups.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace minfer::moe {
namespace {
namespace cg = cooperative_groups;

constexpr unsigned fused_blocks = 60, fused_threads = 512;
constexpr quant::Type mix_down_type = quant::Type::iq4;
constexpr quant::Type mix_up_type = quant::Type::iq4;
constexpr quant::Type expert_type = quant::Type::iq4;
constexpr quant::Type shared_type = quant::Type::q8;

struct MatrixDesc {
    const char *payload;
    const uint16_t *scales;
    unsigned rows, blocks, stride;
};

struct FloatMatrixDesc {
    const char *payload;
    unsigned rows, k;
    size_t stride;
};

struct FusedParams {
    unsigned width, groups, channels, low_width, hidden, experts, top_k;
    unsigned expert_rows, shared_rows, rank;
    float epsilon;
    const float *norm;
    MatrixDesc mix_down, mix_up;
    FloatMatrixDesc router, shared_gate;
    MatrixDesc routed_gate, routed_up, routed_down;
    MatrixDesc shared_gate_w, shared_up_w, shared_down_w;
    ffn::Policy routed_policy, shared_policy;
    float *residual, *injection, *mixed, *partial;
    core::DecodeHeader *local, *remote;
    unsigned *failure;
    float *normalized, *projected, *low, *gate, *logits, *shared_logit, *probability;
    unsigned *ids, *order;
    quant::Activations norm_x, low_x, input_x, routed_hidden, shared_hidden;
    float *routed_partial, *shared_partial;
    float routed_gate_cap, routed_up_cap, shared_gate_cap, shared_up_cap;
    bool routed_gelu, shared_gelu;
};

template <quant::Type T>
__device__ __forceinline__ typename quant::QuantTraits<T>::Packed load_packed(const MatrixDesc &w,
                                                                              unsigned row,
                                                                              unsigned block) {
    return reinterpret_cast<const typename quant::QuantTraits<T>::Packed *>(
        w.payload + size_t(row) * w.stride)[block];
}

template <unsigned Width>
__device__ __forceinline__ float reduce_down(float value) {
#pragma unroll
    for (int offset = Width / 2; offset; offset /= 2)
        value += __shfl_down(value, offset, Width);
    return value;
}

__device__ __forceinline__ bool better(float x, unsigned id, float best, unsigned winner) {
    return x > best || (x == best && id < winner);
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float swiglu_policy_value(float gate, float up, bool gelu,
                                                      float gate_cap, float up_cap) {
    if (!gelu) {
        if (!gate_cap && !up_cap)
            return swiglu_value(gate, up);
        return swiglu_value(softcap_value(gate, gate_cap), softcap_value(up, up_cap));
    }
    const float x = softcap_value(gate, gate_cap);
    const float y = softcap_value(up, up_cap);
    return 0.5f * x * (1.f + tanhf(0.79788456f * x * (1.f + 0.044715f * x * x))) * y;
}

__device__ __forceinline__ void barrier(cg::grid_group &g) {
    g.sync();
}

__global__ __launch_bounds__(fused_threads, 1) void fused_decode_branch_kernel(FusedParams p) {
    cg::grid_group g = cg::this_grid();
    if (!g.is_valid()) {
        if (blockIdx.x == 0 && threadIdx.x == 0 && p.failure)
            *p.failure = 1;
        return;
    }
    if (__hip_atomic_load(&p.local->stopped, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM))
        return;

    __shared__ int down_terms[8][8][32];
    __shared__ float route_scores[max_experts];
    __shared__ quant::Int8Block gu_sx[64];
    __shared__ float gu_scales[64];
    __shared__ float gu_values[32];
    __shared__ unsigned s_seq, s_stop;
    __shared__ union P1Shared {
        float sum[2048];
        float xpose[4096];
    } p1_sm;

    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x;
    const unsigned wave = tid >> 6;
    const unsigned lane64 = tid & 63u;
    const unsigned lane8 = tid & 7u;
    const unsigned global = bid * blockDim.x + tid;
    const unsigned total_threads = gridDim.x * blockDim.x;
    const unsigned total_waves = gridDim.x * 8u;
    const unsigned total_groups8 = gridDim.x * (blockDim.x / 8u);
    const unsigned global_group8 = bid * (blockDim.x / 8u) + (tid >> 3);
    const unsigned lane32 = tid & 31u;

    // P1: inject the upstream attention partial into the gated residual,
    // compute grouped RMSNorm and quantize the normalized residual using the
    // XOR-swizzled two-pass layout of inject_normalize_grouped_optimized.
    if (bid == 0) {
        const bool active = tid < 256u;
        if (active)
            for (unsigned i = tid; i < p.width; i += 256u)
                p1_sm.sum[i] = p.partial[i];
        __syncthreads();
        float values[32];
        float inv = 0.f;
        unsigned group = 0, lane = 0, base = 0, affine = 0;
        if (active) {
            group = tid / 64u;
            lane = tid % 64u;
            base = group * p.width + lane;
            affine = group * p.width + lane;
            const float sig = sigmoid(p.injection[group]);
            const float coeff = 2.f * sig;
            float squares = 0.f;
#pragma unroll
            for (unsigned j = 0; j < 32u; ++j) {
                const unsigned offset = j * 64u;
                const float v = p.residual[base + offset] + coeff * p1_sm.sum[lane + offset];
                p.residual[base + offset] = v;
                values[j] = v;
                squares = fmaf(v, v, squares);
            }
            inv = rsqrtf(minfer::wave_sum(squares) / float(p.width) + p.epsilon);
        }
        __syncthreads();
        const unsigned hw = lane / 32u;
        const unsigned sub = lane & 31u;
        float *mat = p1_sm.xpose + (group * 2u + hw) * 512u;
#pragma unroll
        for (unsigned pass = 0; pass < 2u; ++pass) {
            if (active) {
#pragma unroll
                for (unsigned jj = 0; jj < 16u; ++jj) {
                    const unsigned j = pass * 16u + jj;
                    const float v = values[j] * inv * p.norm[affine + j * 64u];
                    p.normalized[base + j * 64u] = v;
                    mat[jj * 32u + (sub ^ jj)] = v;
                }
            }
            __syncthreads();
            if (active) {
                const unsigned b = sub & 15u;
                const unsigned hv = sub >> 4;
                const unsigned j = pass * 16u + b;
                float vals[16];
#pragma unroll
                for (unsigned r = 0; r < 16u; ++r) {
                    const unsigned pos = hv * 16u + r;
                    vals[r] = mat[b * 32u + (pos ^ b)];
                }
                float peak = 0.f;
#pragma unroll
                for (unsigned r = 0; r < 16u; ++r)
                    peak = fmaxf(peak, fabsf(vals[r]));
                peak = fmaxf(peak, __shfl_xor(peak, 16, 32));
                const float scale = peak / 127.f;
                const unsigned k0 = group * p.width + j * 64u + hw * 32u;
                const unsigned q = k0 / 128u;
                const unsigned subblock = (k0 % 128u) / 32u;
                if (hv == 0)
                    p.norm_x.scales[q * 4u + subblock] = scale;
                int8_t *dst8 = p.norm_x.values + k0 + hv * 16u;
                uint32_t *dst = reinterpret_cast<uint32_t *>(dst8);
                if (scale == 0) {
#pragma unroll
                    for (unsigned c = 0; c < 4u; ++c)
                        dst[c] = 0;
                } else {
#pragma unroll
                    for (unsigned c = 0; c < 4u; ++c) {
                        uint32_t word = 0;
#pragma unroll
                        for (unsigned r = 0; r < 4u; ++r) {
                            const int8_t qv = int8_t(roundf(vals[c * 4u + r] / scale));
                            word |= uint32_t(uint8_t(qv)) << (8u * r);
                        }
                        dst[c] = word;
                    }
                }
            }
            if (pass == 0)
                __syncthreads();
        }
    }
    barrier(g);

    // P2: HC Down, reproducing gemv_wave<IQ4> per row. Enumerate rows by
    // wave-major global slot so all CUs receive work without idle blocks.
    const unsigned down_row = wave * gridDim.x + bid;
    if (down_row < p.mix_down.rows) {
        const unsigned chain = lane64 & 7u;
        const unsigned helper = lane64 >> 3;
        const auto *blocks = reinterpret_cast<const quant::Int8Block *>(p.norm_x.values);
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned t = helper * 4u + q;
            const unsigned b = chain + 8u * t;
            const auto packed = load_packed<mix_down_type>(p.mix_down, down_row, b);
            const auto values = quant::QuantTraits<mix_down_type>::unpack(packed);
            down_terms[wave][chain][t ^ chain] = quant::dot32(values, blocks[b]);
        }
    }
    __syncthreads();
    if (down_row < p.mix_down.rows) {
        float sum = 0.f;
        if (lane64 < 8u) {
            const unsigned chain = lane64;
#pragma unroll
            for (unsigned t = 0; t < 32; ++t) {
                const unsigned b = chain + 8u * t;
                const float scale =
                    quant::fp16(p.mix_down.scales[size_t(down_row) * p.mix_down.blocks + b]) *
                    p.norm_x.scales[b];
                sum += down_terms[wave][chain][t ^ chain] * scale;
            }
        }
        sum = reduce_down<8>(sum);
        if (lane64 == 0)
            p.projected[down_row] = sum;
    }
    barrier(g);

    // P3: activate the low-rank residual and quantize it for HC Up.
    if (bid == 0) {
        if (tid < 128u) {
            const unsigned rows = p.low_width + p.groups;
            for (unsigned i = tid; i < rows; i += 128u) {
                const float raw = p.projected[i] / float(p.groups);
                if (i < p.low_width) {
                    const float v = raw * sigmoid(raw);
                    p.low[i] = v;
                    quant::quantize_value(v, p.low_x, i);
                } else {
                    p.injection[i - p.low_width] = raw;
                }
            }
        }
    }
    barrier(g);

    // P4: HC Up, reproducing gemv<IQ4> Width=8.
    for (unsigned row = global_group8; row < p.mix_up.rows; row += total_groups8) {
        float sum = 0.f;
        const auto *blocks = reinterpret_cast<const quant::Int8Block *>(p.low_x.values);
        for (unsigned b = lane8; b < p.mix_up.blocks; b += 8u) {
            const auto packed = load_packed<mix_up_type>(p.mix_up, row, b);
            const auto values = quant::QuantTraits<mix_up_type>::unpack(packed);
            const float scale =
                quant::fp16(p.mix_up.scales[size_t(row) * p.mix_up.blocks + b]) *
                p.low_x.scales[b];
            sum += quant::dot32(values, blocks[b]) * scale;
        }
        sum = reduce_down<8>(sum);
        if (lane8 == 0)
            p.gate[row] = sum;
    }
    barrier(g);

    // P5: gated collapse to the FFN input.
    for (unsigned i = bid + tid * gridDim.x; i < p.hidden; i += total_threads) {
        float sum = 0.f;
        for (unsigned group = 0; group < p.groups; ++group) {
            const unsigned j = group * p.width + i;
            sum += p.normalized[j] * sigmoid(p.gate[j]);
        }
        p.mixed[i] = sum / float(p.groups);
    }
    barrier(g);

    // P6: quantize the FFN input, compute router logits and the shared gate.
    // Spread 32-lane quant groups across all blocks (wave-major global slot).
    {
        const unsigned input_blocks = p.hidden / 32u;
        const unsigned group = (tid >> 5) * gridDim.x + bid;
        if (group < input_blocks) {
            const unsigned i = group * 32u + lane32;
            quant::quantize_value(p.mixed[i], p.input_x, i);
        }
    }
    for (unsigned row = wave * gridDim.x + bid; row < p.experts; row += total_waves) {
        const auto *rowp = reinterpret_cast<const float *>(p.router.payload + size_t(row) * p.router.stride);
        float sum = 0.f;
        for (unsigned i = lane64; i < p.router.k; i += 64u)
            sum += p.mixed[i] * rowp[i];
        sum = minfer::wave_sum(sum);
        if (lane64 == 0)
            p.logits[row] = sum;
    }
    if (bid == 0 && wave == 0) {
        const auto *rowp = reinterpret_cast<const float *>(p.shared_gate.payload);
        float sum = 0.f;
        for (unsigned i = lane64; i < p.shared_gate.k; i += 64u)
            sum += p.mixed[i] * rowp[i];
        sum = minfer::wave_sum(sum);
        if (lane64 == 0)
            p.shared_logit[0] = sum;
    }
    barrier(g);

    // P7: select top-k routes and compute shared Gate/Up. Load the shared
    // quantized input once into LDS for both shared and routed projections.
    if (tid < 64u) {
        gu_sx[tid] = reinterpret_cast<const quant::Int8Block *>(p.input_x.values)[tid];
        gu_scales[tid] = p.input_x.scales[tid];
    }
    __syncthreads();
    if (bid == 0) {
        if (tid < 64u) {
            for (unsigned i = tid; i < p.top_k; i += 64u)
                p.order[i] = i;
            for (unsigned e = tid; e < p.experts; e += 64u)
                route_scores[e] = fmaxf(p.logits[e], -INFINITY);
        }
        __syncthreads();
        float peak = 0.f, total = 0.f;
        for (unsigned pick = 0; pick < p.top_k; ++pick) {
            if (tid < 64u) {
                float best = -INFINITY;
                unsigned winner = UINT32_MAX;
                for (unsigned e = tid; e < p.experts; e += 64u) {
                    const float value = route_scores[e];
                    if (better(value, e, best, winner)) {
                        best = value;
                        winner = e;
                    }
                }
                for (unsigned mask = 32; mask; mask >>= 1) {
                    const float value = __shfl_xor(best, mask, 64);
                    const unsigned id = __shfl_xor(winner, mask, 64);
                    if (better(value, id, best, winner)) {
                        best = value;
                        winner = id;
                    }
                }
                if (tid == 0) {
                    if (!pick)
                        peak = best;
                    const float weight = expf(best - peak);
                    p.ids[pick] = winner;
                    p.probability[pick] = weight;
                    total += weight;
                    route_scores[winner] = NAN;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            for (unsigned i = 0; i < p.top_k; ++i)
                p.probability[i] /= total;
        }
    }
    const unsigned shared_tiles = p.shared_rows / 32u;
    for (unsigned tile = bid; tile < shared_tiles; tile += gridDim.x) {
        const unsigned row = tile * 32u + (tid >> 3);
        if (tid < 256u && row < p.shared_rows) {
            const size_t wi = row;
            float gs = 0.f, us = 0.f;
#pragma unroll 1
            for (unsigned b = lane8; b < 64u; b += 8u) {
                const auto gv = quant::QuantTraits<shared_type>::unpack(
                    load_packed<shared_type>(p.shared_gate_w, unsigned(wi), b));
                const auto uv = quant::QuantTraits<shared_type>::unpack(
                    load_packed<shared_type>(p.shared_up_w, unsigned(wi), b));
                gs += quant::dot32(gv, gu_sx[b]) *
                      (quant::fp16(p.shared_gate_w.scales[wi * p.shared_gate_w.blocks + b]) *
                       gu_scales[b]);
                us += quant::dot32(uv, gu_sx[b]) *
                      (quant::fp16(p.shared_up_w.scales[wi * p.shared_up_w.blocks + b]) *
                       gu_scales[b]);
            }
#pragma unroll
            for (int offset = 4; offset; offset /= 2) {
                gs += __shfl_down(gs, offset, 8);
                us += __shfl_down(us, offset, 8);
            }
            if (lane8 == 0)
                gu_values[tid >> 3] =
                    swiglu_policy_value(gs, us, p.shared_gelu, p.shared_gate_cap, p.shared_up_cap);
        }
        __syncthreads();
        if (tid < 32u) {
            const unsigned i = tile * 32u + tid;
            if (i < p.shared_rows)
                quant::quantize_value(gu_values[tid], p.shared_hidden, i);
        }
        __syncthreads();
    }
    barrier(g);

    // P8a: routed Gate/Up FP32 (one wave per row, balanced across all blocks)
    // and shared Down. Routed activations land in the now idle gate plane.
    const unsigned routed_rows = p.top_k * p.expert_rows;
    for (unsigned r = wave * gridDim.x + bid; r < routed_rows; r += total_waves) {
        const unsigned slot = r / p.expert_rows;
        const unsigned row = r % p.expert_rows;
        const unsigned expert = p.ids[slot];
        if (expert < p.experts) {
            const size_t wi = size_t(expert) * p.expert_rows + row;
            const auto gv = quant::QuantTraits<expert_type>::unpack(
                load_packed<expert_type>(p.routed_gate, unsigned(wi), lane64));
            const auto uv = quant::QuantTraits<expert_type>::unpack(
                load_packed<expert_type>(p.routed_up, unsigned(wi), lane64));
            float gs = 0.f, us = 0.f;
            gs += quant::dot32(gv, gu_sx[lane64]) *
                  (quant::fp16(p.routed_gate.scales[wi * p.routed_gate.blocks + lane64]) *
                   gu_scales[lane64]);
            us += quant::dot32(uv, gu_sx[lane64]) *
                  (quant::fp16(p.routed_up.scales[wi * p.routed_up.blocks + lane64]) *
                   gu_scales[lane64]);
            gs = reduce_down<64>(gs);
            us = reduce_down<64>(us);
            if (lane64 == 0)
                p.gate[r] = swiglu_policy_value(gs, us, p.routed_gelu, p.routed_gate_cap,
                                                p.routed_up_cap);
        }
    }
    // Shared Down: gemv<Q8> Width=8 over the shared hidden activations.
    for (unsigned row = global_group8; row < p.hidden; row += total_groups8) {
        float sum = 0.f;
        const auto *blocks = reinterpret_cast<const quant::Int8Block *>(p.shared_hidden.values);
        for (unsigned b = lane8; b < p.shared_down_w.blocks; b += 8u) {
            const auto packed = load_packed<shared_type>(p.shared_down_w, row, b);
            const auto values = quant::QuantTraits<shared_type>::unpack(packed);
            const float scale =
                quant::fp16(p.shared_down_w.scales[size_t(row) * p.shared_down_w.blocks + b]) *
                p.shared_hidden.scales[b];
            sum += quant::dot32(values, blocks[b]) * scale;
        }
        sum = reduce_down<8>(sum);
        if (lane8 == 0)
            p.shared_partial[row] = sum;
    }
    barrier(g);

    // P8b: quantize the routed Gate/Up values. Each 32-lane group owns one
    // contiguous hidden block; blocks are spread across the grid.
    {
        const unsigned hidden_blocks = p.top_k * (p.expert_rows / 32u);
        if (tid < 32u) {
            for (unsigned block = bid; block < hidden_blocks; block += gridDim.x) {
                const unsigned i = block * 32u + tid;
                quant::quantize_value(p.gate[i], p.routed_hidden, i);
            }
        }
    }
    barrier(g);

    // P9: routed Down, reproducing decode_down<IQ4> including the three
    // zero-only high reductions before the effective 4/2/1 tree.
    const unsigned total_down = p.top_k * p.hidden;
    for (unsigned idx = global_group8; idx < total_down; idx += total_groups8) {
        const unsigned slot = idx / p.hidden;
        const unsigned row = idx % p.hidden;
        const unsigned expert = p.ids[slot];
        if (expert >= p.experts)
            continue;
        const size_t wi = size_t(expert) * p.hidden + row;
        const auto packed = load_packed<expert_type>(p.routed_down, unsigned(wi), lane8);
        const auto values = quant::QuantTraits<expert_type>::unpack(packed);
        const size_t bi = size_t(slot) * p.routed_down.blocks + lane8;
        const auto *blocks = reinterpret_cast<const quant::Int8Block *>(p.routed_hidden.values);
        const float scale =
            quant::fp16(p.routed_down.scales[wi * p.routed_down.blocks + lane8]) *
            p.routed_hidden.scales[bi];
        float sum = quant::dot32(values, blocks[bi]) * scale;
        sum = __fadd_rn(sum, 0.f);
        sum = __fadd_rn(sum, 0.f);
        sum = __fadd_rn(sum, 0.f);
#pragma unroll
        for (int offset = 4; offset; offset /= 2)
            sum += __shfl_down(sum, offset, 8);
        if (lane8 == 0)
            p.routed_partial[size_t(slot) * p.hidden + row] = sum;
    }
    barrier(g);

    // P10: combine routed slots and add the gated shared expert.
    for (unsigned col = bid + tid * gridDim.x; col < p.hidden; col += total_threads) {
        float sum = 0.f;
        for (unsigned i = 0; i < p.top_k; ++i)
            sum += p.probability[i] * p.routed_partial[size_t(i) * p.hidden + col];
        const float gate = 1.f / (1.f + expf(-p.shared_logit[0]));
        sum = sum + p.shared_partial[col] * gate;
        p.partial[col] = sum;
    }
    barrier(g);

    // P11: one fused TP2 FP32 exchange (production DecodeHeader protocol).
    if (bid == 0) {
        if (tid == 0) {
            s_seq = p.local->sequence + 1u;
            s_stop = p.local->stopped;
        }
        __syncthreads();
        if (!s_stop) {
            const unsigned seq = s_seq;
            const unsigned slot = seq & 1u;
            const size_t offset = size_t(slot) * p.hidden;
            auto *dst = reinterpret_cast<float *>(p.remote + 1) + offset;
            for (unsigned i = tid; i < p.hidden; i += blockDim.x)
                dst[i] = p.partial[i];
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&p.remote->ready[slot], seq, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
                const auto start = clock64();
                while (__hip_atomic_load(&p.local->ready[slot], __ATOMIC_ACQUIRE,
                                         __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
                    if (clock64() - start > 2000000000LL) {
                        p.local->stopped = 1;
                        if (p.failure)
                            *p.failure = 1;
                        break;
                    }
                }
                p.local->sequence = seq;
                for (auto &reader : p.local->reader_sequence[0])
                    reader = seq;
            }
            __syncthreads();
        }
    }
    barrier(g);
    if (p.local->stopped)
        return;
    const unsigned seq = p.local->sequence;
    const unsigned slot = seq & 1u;
    const auto *src = reinterpret_cast<const float *>(p.local + 1) + size_t(slot) * p.hidden;
    for (unsigned i = global; i < p.hidden; i += total_threads) {
        const float own = p.partial[i];
        const float peer = src[i];
        p.partial[i] = p.rank ? peer + own : own + peer;
    }
}
} // namespace
} // namespace minfer::moe
