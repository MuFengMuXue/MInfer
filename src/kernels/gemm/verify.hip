#include "kernels/gemm/verify.hpp"
#include "kernels/gemm/matrix.hip.hpp"
#include <cfloat>

namespace minfer::quant {
namespace {
// Share each weight load across all tokens. Preserve the eight single-token
// FMA chains and their reduction order for every output.
template<unsigned Tokens>
__global__ __launch_bounds__(128) void verify_q8_kernel(Matrix w, Activations a, float *out,
                                                           const unsigned *ids = nullptr) {
    constexpr unsigned blocks = 64;
    __shared__ float2 terms[Tokens][4][blocks + 8];
    const unsigned tid = threadIdx.x, lane = tid % 64;
    Int8Block weights[2];
    float scales[2];
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        unsigned row = blockIdx.x * 4 + tid / 64 + i * 2;
        if constexpr (Tokens == 1)
            row = ids[row];
        weights[i] = w.load<Int8Block>(row, lane);
        scales[i] = fp16(w.scales[size_t(row) * blocks + lane]);
    }
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
        const unsigned idx = t * blocks + lane;
        const auto x = reinterpret_cast<const Int8Block *>(a.values)[idx];
        const float xs = a.scales[idx];
#pragma unroll
        for (unsigned i = 0; i < 2; ++i)
            terms[t][tid / 64 + i * 2][lane] = make_float2(float(dot32(weights[i], x)), scales[i] * xs);
    }
    __syncthreads();
    for (unsigned j = tid; j < Tokens * 32; j += 128) {
        const unsigned token = j / 32, r = j / 8 % 4, chain = j % 8;
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float2 term = terms[token][r][chain + i * 8];
            sum = __fmaf_rn(term.x, term.y, sum);
        }
        sum = reduce<8>(sum);
        if (!chain) {
            unsigned row = blockIdx.x * 4 + r;
            if constexpr (Tokens == 1)
                row = ids[row];
            out[size_t(token) * w.rows + row] = sum;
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
    table[b * w.rows + slot] = bits;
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

__global__ void screen(const unsigned *table, unsigned rows, const uint4 *planes,
                       const float *scales, float *out, unsigned *ids) {
    const unsigned slot = blockIdx.x * 64 + threadIdx.x;
    const unsigned row = token_id(slot, rows);
    // The greedy reducer treats nonfinite logits as an error.
    out[slot] = -FLT_MAX;
    float score = 0;
#pragma unroll 8
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned neg = table[b * rows + slot];
        const auto p = planes[b];
        // XOR complements the bits of negative-weight entries. The signed
        // four-bit complement is -v-1, hence one correction per negative.
        const int dot = __popc(neg ^ p.x) + 2 * __popc(neg ^ p.y) +
                        4 * __popc(neg ^ p.z) - 8 * __popc(neg ^ p.w) + __popc(neg);
        score += dot * scales[b];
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
        sum = reduce<8>(sum);
        if (!chain)
            out[(4 * t + stream) * w.rows + row] = sum;
    }
}
} // namespace

hipError_t draft_eh(const Binding &w, const float *input, Activations x, unsigned tokens,
                    float *out, hipStream_t stream) {
    if (!tokens || tokens > 7 || w.layout.k != 4096 ||
        w.layout.rows != 2048 || !token_major_projection_supported(w, tokens * 4))
        return hipErrorNotSupported;
    if (!out || reinterpret_cast<uintptr_t>(x.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    const auto status = quantize(input, x, tokens * 5, 2048, stream);
    if (status != hipSuccess)
        return status;
    Matrix m{w.payload, reinterpret_cast<const uint16_t *>(w.scales), 2048, 128,
             w.layout.payload_stride};
    if (w.layout.type == Type::q8)
        project_draft<Type::q8><<<dim3(m.rows, tokens), 64, 0, stream>>>(m, x, out);
    else
        project_draft<Type::iq4><<<dim3(m.rows, tokens), 64, 0, stream>>>(m, x, out);
    return hipGetLastError();
}

size_t draft_table_words(const Binding &w) {
    if (!verify_q8_supported(w) || w.layout.rows % 128)
        return 0;
    return w.layout.rows * (blocks + 1);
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
    screen<<<m.rows / 64, 64, 0, stream>>>(table, m.rows, planes, x.scales, out, ids);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    verify_q8_kernel<1><<<m.rows / 128, 128, 0, stream>>>(m, x, out, ids);
    return hipGetLastError();
}

bool verify_q8_supported(const Binding &w) {
    return w.layout.type == Type::q8 && w.layout.k == 2048 && w.layout.rows % 4 == 0 &&
           dense_supported(w, 1);
}

hipError_t verify_q8(const Binding &w, Activations a, unsigned tokens, float *out,
                     hipStream_t stream) {
    if (!verify_q8_supported(w) || !a.values || !a.scales || !out ||
        reinterpret_cast<uintptr_t>(a.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    Matrix m{w.payload, reinterpret_cast<const uint16_t *>(w.scales), unsigned(w.layout.rows),
             64, w.layout.payload_stride};
    switch (tokens) {
    case 2: verify_q8_kernel<2><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 3: verify_q8_kernel<3><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 4: verify_q8_kernel<4><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 5: verify_q8_kernel<5><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 6: verify_q8_kernel<6><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 7: verify_q8_kernel<7><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 8: verify_q8_kernel<8><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
} // namespace minfer::quant
