#pragma once

#include "kernels/gemm/repacked.hip.hpp"
#include "kernels/gemm/scalar_q8_gfx906.hip.hpp"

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

__device__ __forceinline__ void q8_scalar_hip(const WRow &w, const int8_t *x, const float *xs,
                                             unsigned row, unsigned token, unsigned tokens,
                                             float (&acc)[32]) {
    constexpr int T = 32;
    const unsigned lane = threadIdx.x % 64;
    using Word4 = int __attribute__((ext_vector_type(4)));
    using Word16 = int __attribute__((ext_vector_type(16)));
    using Scale2 = float __attribute__((ext_vector_type(2)));
    struct Weights {
        Word4 q[4];
        uint16_t d[2];
    };
    auto load = [&](unsigned b) {
        Weights p;
#pragma unroll
        for (int i = 0; i < 4; i++)
            p.q[i] = reinterpret_cast<const Word4 *>(
                w.payload)[(row & ~63u) * w.blocks * 2 + (2 * b + i) * 64 + lane];
#pragma unroll
        for (int i = 0; i < 2; i++)
            p.d[i] = w.scales[(row & ~63u) * w.blocks + (b + i) * 64 + lane];
        return p;
    };

    Weights next = load(0);
#pragma unroll 1
    for (unsigned b = 0; b < w.blocks; b += 2) {
        if (b + 2 < w.blocks) {
            // Touch the next activation lines through the vector cache ahead
            // of scalar reads. The two half waves cover the two K blocks.
            const unsigned i = ((b + 2) / 4 * tokens + token + lane % T) * 4 + (b + 2) % 4;
            int hint = *reinterpret_cast<const int *>(x + 32 * i + (lane / T) * 32);
            asm volatile("" ::"v"(hint));
        }
        const Weights current = next;
        if (b + 2 < w.blocks)
            next = load(b + 2);
        float d[2] = {fp16(current.d[0]), fp16(current.d[1])};
        const unsigned base = (b / 4 * tokens + token) * 4 + b % 4;
        const auto *values = reinterpret_cast<const Word16 *>(x + 32 * base);
        const auto *scales = reinterpret_cast<const Scale2 *>(xs + base);
        struct Pair {
            Word16 q[2];
            Scale2 d[2];
        };
        auto fetch = [&](int j) {
            Pair p;
#pragma unroll
            for (int u = 0; u < 2; u++) {
                p.q[u] = values[(j + u) * 2];
                p.d[u] = scales[(j + u) * 2];
            }
            return p;
        };
        Pair pending = fetch(0);
#pragma unroll
        for (int j = 0; j < T; j += 2) {
            const Pair cur = pending;
            if (j + 2 < T)
                pending = fetch(j + 2);
#pragma unroll
            for (int u = 0; u < 2; u++) {
#pragma unroll
                for (int l = 0; l < 2; l++) {
                    int sum = 0;
#pragma unroll
                    for (int h = 0; h < 8; h++)
                        sum = __builtin_amdgcn_sdot4(cur.q[u][8 * l + h],
                                                     current.q[2 * l + h / 4][h % 4], sum, false);
                    acc[j + u] += float(sum) * (cur.d[u][l] * d[l]);
                }
            }
        }
    }
}

inline constexpr unsigned local_q8_row_blocks = 8; // 2048 rows per grid.z slice

// A wave accumulates 64 rows by 32 tokens. Scalar activation loads are
// shared by all lanes. Local projections share cache lines across four waves.
template <bool Scheduled, bool PeerBf16 = false, bool StreamOutput = false>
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

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && defined(__OPTIMIZE__)
    if constexpr (Scheduled)
        q8_gfx906(w, x, xs, row, token, tokens, acc);
    else
#endif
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
template <bool Scheduled>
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

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && defined(__OPTIMIZE__)
    if constexpr (Scheduled)
        q8_gfx906(w, x, xs, row, token, tokens, acc);
    else
#endif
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
template <bool Scheduled>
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

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && defined(__OPTIMIZE__)
    if constexpr (Scheduled)
        q8_gfx906(w, x, xs, row, token, tokens, acc);
    else
#endif
        q8_scalar_hip(w, x, xs, row, token, tokens, acc);

#pragma unroll
    for (int j = 0; j < T; j++) {
        const unsigned i = (token + j) * w.rows + row;
        out[i] = acc[j];
        peer[i] = acc[j];
    }
}
} // namespace minfer::quant::repacked
