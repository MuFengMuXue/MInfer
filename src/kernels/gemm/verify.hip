#include "kernels/common/reduction.hip.hpp"
#include "kernels/gemm/verify.hpp"
#include "kernels/gemm/matrix.hip.hpp"
#include "kernels/quant/activation.hip.hpp"
#include <cfloat>

namespace minfer::quant {
namespace {
struct Projection {
    Matrix w;
    float *out;
};

template<unsigned N> struct Projections {
    Projection targets[N];
};

// Share each weight load across all tokens. Preserve the eight single-token
// FMA chains and their reduction order for every output. Three- and four-row
// verification use one-wave two-row blocks; other widths keep four-row blocks
// where their larger shared-memory footprint still wins on gfx906.
template<unsigned Tokens, Type T, unsigned N, bool Compact = false>
__global__ __launch_bounds__((Tokens == 3 || Tokens == 4) ? 64 : 128)
void verify_kernel(Projections<N> projections, Activations a,
                   const unsigned *ids = nullptr) {
    static_assert(!Compact || Tokens == 1);
    // Each block belongs to exactly one projection. Keep its output stride
    // independent so Q/K/V and GDN gates need no subsequent split.
    constexpr bool narrow = Tokens == 3 || Tokens == 4;
    constexpr unsigned rows_per_block = narrow ? 2 : 4;
    constexpr unsigned threads = narrow ? 64 : 128;
    unsigned start = blockIdx.x * rows_per_block;
    auto [w, out] = projections.targets[0];
#pragma unroll
    for (unsigned i = 1; i < N; ++i) {
        if (start >= w.rows) {
            start -= w.rows;
            w = projections.targets[i].w;
            out = projections.targets[i].out;
        }
    }
    constexpr unsigned blocks = 64;
    __shared__ float2 terms[Tokens][rows_per_block][blocks + 8];
    const unsigned tid = threadIdx.x, lane = tid % 64;
    Int8Block weights[2];
    float scales[2];
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        unsigned row = narrow ? start + i : start + tid / 64 + i * 2;
        if constexpr (Tokens == 1)
            row = ids[row];
        weights[i] = QuantTraits<T>::unpack(w.template load<typename QuantTraits<T>::Packed>(row, lane));
        scales[i] = fp16(w.scales[size_t(row) * blocks + lane]);
    }
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
        const unsigned idx = t * blocks + lane;
        const auto x = reinterpret_cast<const Int8Block *>(a.values)[idx];
        const float xs = a.scales[idx];
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned r = narrow ? i : tid / 64 + i * 2;
            terms[t][r][lane] = make_float2(float(dot32(weights[i], x)), scales[i] * xs);
        }
    }
    __syncthreads();
    for (unsigned j = tid; j < Tokens * rows_per_block * 8; j += threads) {
        const unsigned token = j / (rows_per_block * 8),
                       r = j / 8 % rows_per_block, chain = j % 8;
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float2 term = terms[token][r][chain + i * 8];
            sum = __fmaf_rn(term.x, term.y, sum);
        }
        sum = sum8_first(sum);
        if (!chain) {
            const unsigned group = start + r;
            if constexpr (Compact)
                out[group] = sum;
            else {
                unsigned row = group;
                if constexpr (Tokens == 1)
                    row = ids[row];
                out[size_t(token) * w.rows + row] = sum;
            }
        }
    }
}

// Qwen4 draft only. A wave compares two groups of 32 interleaved vocabulary
// rows. Keep adjacent token IDs in different groups to reduce collisions.
constexpr unsigned blocks = 64;
__device__ unsigned token_id(unsigned slot, unsigned rows) {
    return (slot % 32) * (rows / 32) + slot / 32;
}

__global__ void pack_signs(Matrix w, unsigned *table) {
    const unsigned slot = blockIdx.x * 4 + threadIdx.x / 64;
    const unsigned row = token_id(slot, w.rows), b = threadIdx.x % 64;
    const auto *q = reinterpret_cast<const int8_t *>(w.payload + row * w.stride) + b * 32;
    const float scale = fp16(w.scales[row * blocks + b]);
    unsigned bits = 0;
    int norm = 0;
#pragma unroll
    for (unsigned i = 0; i < 32; ++i) {
        bits |= unsigned(q[i] * scale < 0) << i;
        norm += abs(int(q[i]));
    }
    table[((b >> 2) * w.rows + slot) * 4 + (b & 3)] = bits;
    const float magnitude = reduce<64>(norm * fabsf(scale));
    if (!b)
        table[blocks * w.rows + slot] = __float_as_uint(magnitude);
}

// Requantize each Q8 activation block to signed four-bit planes.
__global__ void pack_planes(Activations x, uint4 *planes) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    const int v = __float2int_rn(x.values[i] * (7.f / 127.f));
    uint4 p;
    const unsigned shift = threadIdx.x & 32;
    p.x = __ballot(v & 1) >> shift;
    p.y = __ballot(v & 2) >> shift;
    p.z = __ballot(v & 4) >> shift;
    p.w = __ballot(v & 8) >> shift;
    if (!(i % 32))
        planes[i / 32] = p;
}

// Quantize and pack four-bit planes in one pass for the draft head.
__global__ void quantize_planes(const float *input, Activations x, uint4 *planes,
                                unsigned blocks) {
    const unsigned i = blockIdx.x * 128 + threadIdx.x;
    if (i / 32 >= blocks)
        return;
    quantize_value(input[i], x, i);
    const int v = __float2int_rn(x.values[i] * (7.f / 127.f));
    uint4 p;
    const unsigned shift = threadIdx.x & 32;
    p.x = __ballot(v & 1) >> shift;
    p.y = __ballot(v & 2) >> shift;
    p.z = __ballot(v & 4) >> shift;
    p.w = __ballot(v & 8) >> shift;
    if (!(i % 32))
        planes[i / 32] = p;
}

__device__ __forceinline__ int screen_dot(unsigned neg, uint4 p) {
    // XOR complements the bits of negative-weight entries. The signed
    // four-bit complement is -v-1, hence one correction per negative.
    return __popc(neg ^ p.x) + 2 * __popc(neg ^ p.y) +
           4 * __popc(neg ^ p.z) - 8 * __popc(neg ^ p.w) + __popc(neg);
}

template <bool Clear>
__global__ void screen(const unsigned *table, unsigned rows, const uint4 *planes,
                       const float *scales, float *out, unsigned *ids) {
    const unsigned slot = blockIdx.x * 64 + threadIdx.x;
    const unsigned row = token_id(slot, rows);
    // The greedy reducer treats nonfinite logits as an error.
    if constexpr (Clear)
        out[slot] = -FLT_MAX;
    const auto *packed = reinterpret_cast<const uint4 *>(table);
    float score = 0;
#pragma unroll 4
    for (unsigned g = 0; g < blocks / 4; ++g) {
        const uint4 masks = packed[g * rows + slot];
        const unsigned b = 4 * g;
        score += screen_dot(masks.x, planes[b]) * scales[b];
        score += screen_dot(masks.y, planes[b + 1]) * scales[b + 1];
        score += screen_dot(masks.z, planes[b + 2]) * scales[b + 2];
        score += screen_dot(masks.w, planes[b + 3]) * scales[b + 3];
    }
    score *= __uint_as_float(table[blocks * rows + slot]);
    unsigned best = row;
#pragma unroll
    for (int i = 16; i; i /= 2) {
        const float other = __shfl_down(score, i, 32);
        const unsigned id = __shfl_down(best, i, 32);
        if (other > score || (other == score && id < best)) {
            score = other;
            best = id;
        }
    }
    if (!(slot % 32))
        ids[slot / 32] = best;
}

__device__ __forceinline__ void shortlist_merge(float &value, unsigned &index, unsigned &bad,
                                                float other, unsigned other_index,
                                                unsigned other_bad) {
    if (other > value || (other == value && other_index < index)) {
        value = other;
        index = other_index;
    }
    bad |= other_bad;
}

__device__ __forceinline__ void shortlist_reduce_wave(float &value, unsigned &index, unsigned &bad) {
#pragma unroll
    for (int mask = 32; mask; mask >>= 1) {
        shortlist_merge(value, index, bad, __shfl_xor(value, mask),
                        __shfl_xor(index, mask), __shfl_xor(bad, mask));
    }
}

__global__ __launch_bounds__(1024) void shortlist_candidate(
        const unsigned *ids, const float *scores, unsigned groups, unsigned first,
        GreedyCandidate *out) {
    constexpr unsigned waves = 16;
    __shared__ float values[waves];
    __shared__ unsigned indices[waves], bads[waves];
    const unsigned tid = threadIdx.x;
    float value = -INFINITY;
    unsigned index = UINT32_MAX, bad = 0;
    for (unsigned g = tid; g < groups; g += blockDim.x) {
        const float score = scores[g];
        const unsigned row = ids[g];
        bad |= !isfinite(score);
        shortlist_merge(value, index, bad, score, row, 0);
    }
    shortlist_reduce_wave(value, index, bad);
    if ((tid & 63u) == 0) {
        const unsigned wave = tid >> 6;
        values[wave] = value;
        indices[wave] = index;
        bads[wave] = bad;
    }
    __syncthreads();
    if (tid < 64) {
        value = tid < waves ? values[tid] : -INFINITY;
        index = tid < waves ? indices[tid] : UINT32_MAX;
        bad = tid < waves ? bads[tid] : 0;
        shortlist_reduce_wave(value, index, bad);
        if (tid == 0)
            out[0] = {value, index == UINT32_MAX ? UINT32_MAX : first + index, bad};
    }
}

// One wave projects an embedding and its four HC streams. The first half of
// each concatenated row is identical. Share its dot products, then
// continue each FMA chain with the corresponding hidden-state blocks.
template <Type T> __global__ void project_draft(Matrix w, Activations x, float *out) {
    using Traits = QuantTraits<T>;
    __shared__ float2 terms[5][blocks];
    const unsigned row = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const auto e = Traits::unpack(w.load<typename Traits::Packed>(row, lane));
    const auto h = Traits::unpack(w.load<typename Traits::Packed>(row, blocks + lane));
    const float es = fp16(w.scales[row * 128 + lane]);
    const float hs = fp16(w.scales[row * 128 + blocks + lane]);
#pragma unroll
    for (unsigned i = 0; i < 5; ++i) {
        const unsigned src = (i ? gridDim.y + 4 * t + i - 1 : t) * blocks + lane;
        const auto a = reinterpret_cast<const Int8Block *>(x.values)[src];
        terms[i][lane] = make_float2(float(dot32(i ? h : e, a)), (i ? hs : es) * x.scales[src]);
    }
    __syncthreads();
    if (lane < 32) {
        const unsigned stream = lane / 8, chain = lane % 8;
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const auto term = terms[0][chain + i * 8];
            sum = __fmaf_rn(term.x, term.y, sum);
        }
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const auto term = terms[1 + stream][chain + i * 8];
            sum = __fmaf_rn(term.x, term.y, sum);
        }
        sum = sum8_first(sum);
        if (!chain)
            out[(4 * t + stream) * w.rows + row] = sum;
    }
}
// Each token has two independent RMS reductions. Preserve the original
// 64-lane FMA chains, including the single reduction over all four HC streams.
template<unsigned Width>
__device__ __forceinline__ void norm_input(const float *input, const float *weight,
                                           float epsilon, Activations x, unsigned offset,
                                           float *values) {
    const unsigned tid = threadIdx.x;
#pragma unroll
    for (unsigned i = tid; i < Width; i += 1024)
        values[i] = input[i];
    __syncthreads();
    __shared__ float inverse;
    if (tid < 64) {
        float squares = 0;
#pragma unroll
        for (unsigned i = tid; i < Width; i += 64)
            squares = fmaf(values[i], values[i], squares);
        const float inv = rsqrtf(wave_sum(squares) / Width + epsilon);
        if (!tid)
            inverse = inv;
    }
    __syncthreads();
#pragma unroll
    for (unsigned i = tid; i < Width; i += 1024)
        quantize_value(values[i] * inverse * weight[i], x, offset + i);
}

__global__ __launch_bounds__(1024) void draft_norm(const float *embedding, const float *residual,
                                                   const float *enorm, const float *hnorm,
                                                   float epsilon, Activations x) {
    __shared__ float values[8192];
    const unsigned t = blockIdx.x;
    if (!blockIdx.y)
        norm_input<2048>(embedding + t * 2048, enorm, epsilon, x, t * 2048, values);
    else
        norm_input<8192>(residual + t * 8192, hnorm, epsilon, x,
                         gridDim.x * 2048 + t * 8192, values);
}

bool draft_supported(const Binding &w, unsigned tokens) {
    return tokens && tokens <= 7 && w.layout.k == 4096 && w.layout.rows == 2048 &&
           token_major_projection_supported(w, tokens * 4);
}

hipError_t launch_draft(const Binding &w, Activations x, unsigned tokens,
                        float *out, hipStream_t stream) {
    Matrix m{w.payload, reinterpret_cast<const uint16_t *>(w.scales), 2048, 128,
             w.layout.payload_stride};
    if (w.layout.type == Type::q8)
        project_draft<Type::q8><<<dim3(m.rows, tokens), 64, 0, stream>>>(m, x, out);
    else
        project_draft<Type::iq4><<<dim3(m.rows, tokens), 64, 0, stream>>>(m, x, out);
    return hipGetLastError();
}

} // namespace

hipError_t draft_eh(const Binding &w, const float *input, Activations x, unsigned tokens,
                    float *out, hipStream_t stream) {
    if (!draft_supported(w, tokens))
        return hipErrorNotSupported;
    if (!out || reinterpret_cast<uintptr_t>(x.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    const auto status = quantize(input, x, tokens * 5, 2048, stream);
    if (status != hipSuccess)
        return status;
    return launch_draft(w, x, tokens, out, stream);
}

hipError_t draft_eh_norm(const Binding &w, const float *embedding, const float *residual,
                         const float *enorm, const float *hnorm, float epsilon, Activations x,
                         unsigned tokens, float *out, hipStream_t stream) {
    if (!draft_supported(w, tokens))
        return hipErrorNotSupported;
    if (!embedding || !residual || !enorm || !hnorm || !(epsilon > 0) || !x.values ||
        !x.scales || !out || reinterpret_cast<uintptr_t>(x.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    draft_norm<<<dim3(tokens, 2), 1024, 0, stream>>>(embedding, residual, enorm, hnorm, epsilon, x);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    return launch_draft(w, x, tokens, out, stream);
}

size_t draft_table_words(const Binding &w) {
    if (!verify_q8_supported(w) || w.layout.rows % 128)
        return 0;
    return w.layout.rows * (blocks + 1);
}

size_t draft_shortlist_workspace_words(const Binding &w) {
    if (!draft_table_words(w))
        return 0;
    // Planes (4 * blocks words), group ids, and compact exact scores.
    return 4 * blocks + 2 * (w.layout.rows / 32);
}

hipError_t build_draft_table(const Binding &w, unsigned *table, hipStream_t stream) {
    if (!draft_table_words(w) || !table)
        return hipErrorInvalidValue;
    Matrix m{w.payload, reinterpret_cast<const uint16_t *>(w.scales), unsigned(w.layout.rows),
             blocks, w.layout.payload_stride};
    pack_signs<<<m.rows / 4, 256, 0, stream>>>(m, table);
    return hipGetLastError();
}

hipError_t draft_shortlist(const Binding &w, const unsigned *table, Activations x, float *out,
                           unsigned *workspace, hipStream_t stream) {
    Matrix m{w.payload, reinterpret_cast<const uint16_t *>(w.scales), unsigned(w.layout.rows),
             blocks, w.layout.payload_stride};
    if (!draft_table_words(w) || !table || !x.values || !x.scales || !out || !workspace ||
        reinterpret_cast<uintptr_t>(workspace) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(x.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    auto *planes = reinterpret_cast<uint4 *>(workspace);
    auto *ids = workspace + 4 * blocks;
    pack_planes<<<8, 256, 0, stream>>>(x, planes);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    screen<true><<<m.rows / 64, 64, 0, stream>>>(table, m.rows, planes, x.scales, out, ids);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    verify_kernel<1, Type::q8><<<m.rows / 128, 128, 0, stream>>>(Projections<1>{{{m, out}}}, x, ids);
    return hipGetLastError();
}

hipError_t draft_shortlist_candidate(const Binding &w, const unsigned *table,
                                     const float *input, Activations x, unsigned first,
                                     GreedyCandidate *out, unsigned *workspace,
                                     hipStream_t stream) {
    Matrix m{w.payload, reinterpret_cast<const uint16_t *>(w.scales), unsigned(w.layout.rows),
             blocks, w.layout.payload_stride};
    const size_t words = draft_shortlist_workspace_words(w);
    if (!words || !table || !input || !x.values || !x.scales || !out || !workspace ||
        reinterpret_cast<uintptr_t>(workspace) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(x.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    auto *planes = reinterpret_cast<uint4 *>(workspace);
    const unsigned groups = m.rows / 32;
    auto *ids = workspace + 4 * blocks;
    auto *scores = reinterpret_cast<float *>(ids + groups);
    quantize_planes<<<(m.blocks * 32 + 127) / 128, 128, 0, stream>>>(input, x, planes, m.blocks);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    screen<false><<<m.rows / 64, 64, 0, stream>>>(table, m.rows, planes, x.scales, nullptr, ids);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    verify_kernel<1, Type::q8, 1, true><<<m.rows / 128, 128, 0, stream>>>(
        Projections<1>{{{m, scores}}}, x, ids);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    shortlist_candidate<<<1, 1024, 0, stream>>>(ids, scores, groups, first, out);
    return hipGetLastError();
}

bool verify_q8_supported(const Binding &w) {
    return w.layout.type == Type::q8 && w.layout.k == 2048 && w.layout.rows % 4 == 0 &&
           dense_supported(w, 1);
}

template<unsigned N, Type T = Type::q8>
static hipError_t launch_verify(std::initializer_list<MatmulTarget> targets, Activations a,
                                unsigned tokens, hipStream_t stream) {
    if (targets.size() != N || !a.values || !a.scales ||
        reinterpret_cast<uintptr_t>(a.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    Projections<N> projections{};
    unsigned rows = 0, i = 0;
    for (auto [weight, output] : targets) {
        if (!weight || !output || weight->layout.type != T || weight->layout.k != 2048 ||
            weight->layout.rows % 4 || weight->layout.rows > UINT32_MAX - rows || !dense_supported(*weight, 1))
            return hipErrorInvalidValue;
        const auto &w = *weight;
        projections.targets[i++] = {{w.payload, reinterpret_cast<const uint16_t *>(w.scales),
                                     unsigned(w.layout.rows), 64, w.layout.payload_stride}, output};
        rows += w.layout.rows;
    }
    switch (tokens) {
    case 2: verify_kernel<2, T><<<rows / 4, 128, 0, stream>>>(projections, a); break;
    case 3: verify_kernel<3, T><<<rows / 2, 64, 0, stream>>>(projections, a); break;
    case 4: verify_kernel<4, T><<<rows / 2, 64, 0, stream>>>(projections, a); break;
    case 5: verify_kernel<5, T><<<rows / 4, 128, 0, stream>>>(projections, a); break;
    case 6: verify_kernel<6, T><<<rows / 4, 128, 0, stream>>>(projections, a); break;
    case 7: verify_kernel<7, T><<<rows / 4, 128, 0, stream>>>(projections, a); break;
    case 8: verify_kernel<8, T><<<rows / 4, 128, 0, stream>>>(projections, a); break;
    default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

hipError_t verify_q8(const Binding &w, Activations a, unsigned tokens, float *out,
                     hipStream_t stream) {
    return launch_verify<1>({{&w, out}}, a, tokens, stream);
}

hipError_t verify_shared(std::initializer_list<MatmulTarget> targets, Activations a,
                         unsigned tokens, hipStream_t stream) {
    if (targets.size() == 2) {
        if (targets.begin()->weight && targets.begin()->weight->layout.type == Type::iq4)
            return launch_verify<2, Type::iq4>(targets, a, tokens, stream);
        return launch_verify<2>(targets, a, tokens, stream);
    }
    if (targets.size() != 3)
        return hipErrorInvalidValue;
    return launch_verify<3>(targets, a, tokens, stream);
}
} // namespace minfer::quant
