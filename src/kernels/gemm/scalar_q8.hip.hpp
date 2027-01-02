#pragma once

#include "kernels/gemm/repacked.hip.hpp"

namespace minfer::quant::repacked {
// Transpose 16-byte pieces for coalesced lane-per-row reads. Keep the resident
// row layout intact for decode and reuse this temporary space on the same stream.
template <Type T>
__global__ void transpose_q8(WRow w, uint4 *payload, uint16_t *scales) {
    __shared__ uint4 q[16][17];
    __shared__ uint16_t d[16][18];
    const unsigned x = threadIdx.x, y = threadIdx.y;
    const unsigned row = blockIdx.y * 16, piece = blockIdx.x * 16;
    const unsigned group = row & ~63u;
    const unsigned local = row % 64;
    const auto *src = reinterpret_cast<const uint4 *>(w.payload + (row + y) * w.stride);
    if constexpr (T == Type::iq4) {
        if (piece + x < w.blocks) {
            q[y][x] = src[piece + x];
            d[y][x] = w.scales[(row + y) * w.blocks + piece + x];
        } else {
            q[y][x] = make_uint4(0, 0, 0, 0);
            d[y][x] = 0;
        }
    } else {
        q[y][x] = src[piece + x];
        if (piece < w.blocks)
            d[y][x] = w.scales[(row + y) * w.blocks + piece + x];
    }
    __syncthreads();
    if constexpr (T == Type::iq4) {
        // Expand one complete IQ4_NL block after the transpose. The two
        // int8 halves share the original FP16 scale, with no requantization.
        const unsigned out_piece = piece + y;
        if (out_piece >= w.blocks)
            return;
        const auto v = QuantTraits<T>::unpack(__builtin_bit_cast(Nibbles, q[x][y]));
        const unsigned i = group * w.blocks * 2 + out_piece * 128 + local + x;
        payload[i] = make_uint4(v.words[0], v.words[1], v.words[2], v.words[3]);
        payload[i + 64] = make_uint4(v.words[4], v.words[5], v.words[6], v.words[7]);
        scales[group * w.blocks + out_piece * 64 + local + x] = d[x][y];
    } else {
        payload[group * w.blocks * 2 + (piece + y) * 64 + local + x] = q[x][y];
        if (piece < w.blocks)
            scales[group * w.blocks + (piece + y) * 64 + local + x] = d[x][y];
    }
}

// gfx906 wave64: 64 rows x 32 tokens. The caller provides a full tile,
// contiguous transposed Q8 payload + fp16 scales and a multiple of 128 in K.
struct Q8Stripe {
    int __attribute__((ext_vector_type(4))) q[4];
    uint16_t d[2];
};

__device__ __forceinline__ void q8_dot_pair(const Q8Stripe &current, const int8_t *x, const float *xs,
                                            unsigned token, unsigned tokens, unsigned b, unsigned nb,
                                            int &hint, float (&acc)[32]) {
    constexpr int T = 32;
    using Word16 = int __attribute__((ext_vector_type(16)));
    using Scale2 = float __attribute__((ext_vector_type(2)));
    const unsigned pos = (nb / 4 * tokens + token) * 128 + nb % 4 * 32 + (threadIdx.x % 32) * 128 +
                         ((threadIdx.x % 64) / 32) * 32;
    // Consume the first prefetched word via the scalar path. The remaining
    // lanes warm cache lines for the upcoming scalar reads.
    const int val = __builtin_amdgcn_readfirstlane(hint);
    hint = *reinterpret_cast<const int *>(x + pos);
    float d[2] = {fp16(current.d[0]), fp16(current.d[1])};
    for (int l = 0; l < 2; l++)
        d[l] = __builtin_canonicalizef(d[l]);
    const unsigned base = (b / 4 * tokens + token) * 4 + b % 4;
    const auto *values = reinterpret_cast<const Word16 *>(x + 32 * base);
    const auto *scales = reinterpret_cast<const Scale2 *>(xs + base);
    struct Pair {
        Word16 q[2];
        Scale2 d[2];
    };
    auto fetch = [&](int j) {
        Pair p;
        for (int u = 0; u < 2; u++) {
            p.q[u] = values[(j + u) * 2];
            p.d[u] = scales[(j + u) * 2];
        }
        return p;
    };
    Pair pending = fetch(0);
    auto do_fetch = [&](int j) {
        if (j + 2 < T) {
            __builtin_amdgcn_sched_barrier(0);
            pending = fetch(j + 2);
            __builtin_amdgcn_sched_barrier(0);
        }
    };
#pragma unroll
    for (int j = 0; j < T; j += 2) {
        __builtin_amdgcn_sched_barrier(0);
        const Pair cur = pending;
#pragma unroll
        for (int u = 0; u < 2; u++) {
#pragma unroll
            for (int l = 0; l < 2; l++) {
                int sum = 0;
#pragma unroll
                for (int h = 0; h < 8; h++) {
                    sum = __builtin_amdgcn_sdot4(
                        ((j == 0 && u == 0 && h == 0 && l == 0) ? val : cur.q[u][8 * l + h]),
                        current.q[2 * l + h / 4][h % 4], sum, false);
                }
                __builtin_amdgcn_sched_barrier(0);
                acc[j + u] += float(sum) * (cur.d[u][l] * d[l]);
                if (u == 0 && l == 0)
                    do_fetch(j);
            }
        }
    }
}

__device__ __forceinline__ void q8_scalar_hip(const WRow &w, const int8_t *x, const float *xs,
                                             unsigned row, unsigned token, unsigned tokens,
                                             float (&acc)[32]) {
    // The transpose packs 32 payload bytes and a 2-byte scale per block
    // in separate planes. The whitelisted shapes fit this 32-bit range.
    auto buf = __builtin_amdgcn_make_buffer_rsrc(const_cast<char *>(w.payload), 0,
                                                 w.rows * w.blocks * 34, 0x20000);
    const unsigned lane = threadIdx.x % 64;
    const unsigned wo = (row & ~63u) * w.blocks * 32 + lane * 16;
    const unsigned so = w.rows * w.blocks * 32 + ((row & ~63u) * w.blocks + lane) * 2;
    auto load = [&](unsigned b) {
        Q8Stripe p;
#pragma unroll
        for (int i = 0; i < 4; i++)
            p.q[i] = __builtin_amdgcn_raw_buffer_load_b128(buf, wo + 1024 * i, b * 2048, 0);
#pragma unroll
        for (int i = 0; i < 2; i++)
            p.d[i] = __builtin_amdgcn_raw_buffer_load_b16(buf, so + 128 * i, b * 128, 0);
        return p;
    };
    int hint = *reinterpret_cast<const int *>(x + 128 * (token + lane % 32) + 32 * (lane / 32));
    // Alternate the weight buffers to avoid copying live VGPRs at the loop edge.
    Q8Stripe w0 = load(0), w1{};
    const unsigned end = w.blocks;
    for (unsigned off = 0; off < end; off += 4) {
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            // Keep each half in its own basic block. Otherwise LLVM can coalesce
            // both halves' scale reads and spill the scalar register file.
            if (off + 2 * half >= end)
                continue;
            if (half == 0) {
                const unsigned nb = (off + 2 < end) ? off + 2 : 0;
                w1 = load(nb);
                q8_dot_pair(w0, x, xs, token, tokens, off, nb, hint, acc);
            } else {
                const unsigned nb = (off + 4 < end) ? off + 4 : 0;
                w0 = load(nb);
                q8_dot_pair(w1, x, xs, token, tokens, off + 2, nb, hint, acc);
            }
        }
    }
}

inline constexpr unsigned local_q8_row_blocks = 8; // 2048 rows per grid.z slice

// A wave accumulates 64 rows by 32 tokens. Scalar activation loads are
// shared by all lanes. Local projections share cache lines across four waves.
template <bool PeerBf16 = false, bool StreamOutput = false>
__global__ __launch_bounds__(PeerBf16 ? 128 : 256, 2) void dense_q8_scalar(
    WRow w, const int8_t *__restrict__ x, const float *__restrict__ xs,
    float *__restrict__ out, unsigned tokens, uint16_t *__restrict__ peer = nullptr) {
    constexpr int T = 32;
    const unsigned lane = threadIdx.x % 64;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    unsigned row, token;
    if constexpr (PeerBf16) {
        // 2048 output rows, two waves per block. Four consecutive blocks
        // reuse the same 128 rows across four 32-token tiles.
        row = (blockIdx.y % 4 * 4 + blockIdx.x / 4) * 128 + wave * 64 + lane;
        token = (blockIdx.y / 4 * 4 + blockIdx.x % 4) * T;
    } else {
        const unsigned blocks = StreamOutput ? local_q8_row_blocks : gridDim.x;
        row = (blockIdx.z * blocks + blockIdx.x) * 256 + wave * 64 + lane;
        token = blockIdx.y * T;
    }
    float acc[T]{};

    q8_scalar_hip(w, x, xs, row, token, tokens, acc);

#pragma unroll
    for (int j = 0; j < T; j++) {
        const unsigned i = (token + j) * w.rows + row;
        // Stream the large local QKV result to avoid displacing inputs
        // still reused by the other workgroups.
        if constexpr (StreamOutput)
            __builtin_nontemporal_store(acc[j], out + i);
        else
            out[i] = acc[j];
        if constexpr (PeerBf16)
            peer[i] = pack_bf16(acc[j]);
    }
}

// General row-sliced variant: local FP32 partial plus BF16 peer inbox write.
// Keeps the same 32-token tiles and row ownership as dense_q8_scalar.
__global__ __launch_bounds__(256, 2) void dense_q8_scalar_peer(
    WRow w, const int8_t *__restrict__ x, const float *__restrict__ xs,
    float *__restrict__ out, unsigned tokens, uint16_t *__restrict__ peer) {
    constexpr int T = 32;
    const unsigned lane = threadIdx.x % 64;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const unsigned blocks = gridDim.x;
    const unsigned row = (blockIdx.z * blocks + blockIdx.x) * 256 + wave * 64 + lane;
    const unsigned token = blockIdx.y * T;
    float acc[T]{};

    q8_scalar_hip(w, x, xs, row, token, tokens, acc);

#pragma unroll
    for (int j = 0; j < T; j++) {
        const unsigned i = (token + j) * w.rows + row;
        out[i] = acc[j];
        peer[i] = pack_bf16(acc[j]);
    }
}

// Same row-sliced schedule with an FP32 peer inbox for models that cannot
// exchange BF16 partials across the post-norm boundary.
__global__ __launch_bounds__(256, 2) void dense_q8_scalar_peer_f32(
    WRow w, const int8_t *__restrict__ x, const float *__restrict__ xs,
    float *__restrict__ out, unsigned tokens, float *__restrict__ peer) {
    constexpr int T = 32;
    const unsigned lane = threadIdx.x % 64;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const unsigned blocks = gridDim.x;
    const unsigned row = (blockIdx.z * blocks + blockIdx.x) * 256 + wave * 64 + lane;
    const unsigned token = blockIdx.y * T;
    float acc[T]{};

    q8_scalar_hip(w, x, xs, row, token, tokens, acc);

#pragma unroll
    for (int j = 0; j < T; j++) {
        const unsigned i = (token + j) * w.rows + row;
        out[i] = acc[j];
        peer[i] = acc[j];
    }
}
} // namespace minfer::quant::repacked
