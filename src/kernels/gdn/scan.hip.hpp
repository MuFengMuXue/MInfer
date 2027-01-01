#pragma once

#include "kernels/gdn/common.hip.hpp"
#include "kernels/gdn/scan_gfx906.hip.hpp"

namespace minfer::gdn {
namespace {
__device__ void prepare_gates(Shape s, Weights w, const float *ba, float *gates,
                              unsigned token, unsigned h) {
    const unsigned i = 2 * token * s.values + h;
    const float alpha = ba[i + s.values] + w.bias[h];
    const float softplus = alpha > 20.f ? alpha : log1pf(expf(alpha));
    gates[i] = sigmoid(ba[i]);
    gates[i + s.values] = expf(w.a[h] * softplus);
}

// Normalize once per key head, shared by every value column and its sibling heads.
__global__ void prepare_scan(Shape s, Weights w, const float *conv, const float *ba,
                             float *qk, float *gates, unsigned channels) {
    const unsigned token = blockIdx.x / s.keys, key = blockIdx.x % s.keys;
    const unsigned stride = s.keys * width;
    const unsigned src = token * channels + key * width;
    const unsigned dst = 2 * token * stride + key * width;
    prepare(conv + src, qk + dst, s.epsilon);
    prepare(conv + src + stride, qk + dst + stride, s.epsilon);
    const unsigned repeat = s.values / s.keys;
    for (unsigned j = threadIdx.x; j < repeat; j += lanes) {
        const unsigned h = key + j * s.keys;
        prepare_gates(s, w, ba, gates, token, h);
    }
}

// One block owns a head. Each wave computes one token from immutable QKVZ
// and the incoming three samples, including the snapshot for that prefix.
__global__ void prepare_verify(Shape s, Weights w, const float *input, const float *ba,
                               float *history, float *snapshots, size_t pitch, float *conv,
                               float *qk, float *gates) {
    const unsigned head = blockIdx.x, t = threadIdx.x / lanes, lane = threadIdx.x % lanes;
    // One extra block computes all beta and decay values in parallel with convolution.
    if (head == 2 * s.keys + s.values) {
        if (lane < s.values)
            prepare_gates(s, w, ba, gates, t, lane);
        return;
    }
    const unsigned channels = (2 * s.keys + s.values) * width;
    const unsigned stride = channels + s.values * width;
    const bool last = t + 1 == blockDim.x / lanes;
    float *dst = last ? history : snapshots + t * pitch;
    float y[2], past[2][3];
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned c = head * width + lane + j * lanes;
        const auto *f = w.conv + 4 * c;
        auto sample = [&](unsigned i) {
            return i < 3 ? history[i * channels + c] : input[(i - 3) * stride + c];
        };
        const float h0 = sample(t), h1 = sample(t + 1), h2 = sample(t + 2);
        const float x = input[t * stride + c];
        const float sum = f[0] * h0 + f[1] * h1 + f[2] * h2 + f[3] * x;
        y[j] = sum * sigmoid(sum);
        past[j][0] = h1;
        past[j][1] = h2;
        past[j][2] = x;
    }
    // All waves must finish reading history before the final wave replaces it.
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned c = head * width + lane + j * lanes;
#pragma unroll
        for (unsigned i = 0; i < 3; ++i)
            dst[i * channels + c] = past[j][i];
    }
    const unsigned offset = head * width + lane;
    conv[t * channels + offset] = y[0];
    conv[t * channels + offset + lanes] = y[1];
    if (head < 2 * s.keys) {
        const float inv = inverse_norm(y[0], y[1], s.epsilon);
        const unsigned i = t * 2 * s.keys * width + offset;
        qk[i] = y[0] * inv;
        qk[i + lanes] = y[1] * inv;
    }
}

// Each lane pair keeps identical state. The low lane computes the current
// output while the high lane predicts the next token in the same row order.
constexpr unsigned dual_columns = lanes / 2;
template <bool Verify = false>
__global__ __launch_bounds__(lanes, 1)
void update_dual(Shape s, const float *qk, float *matrix, const float *gates, const float *conv,
                 float *core, unsigned tokens, unsigned channels, float *snapshots = nullptr,
                 size_t pitch_floats = 0) {
    static_assert(width == 2 * lanes);
    constexpr unsigned blocks_per_head = width / dual_columns;
    const unsigned lane = threadIdx.x, h = blockIdx.x / blocks_per_head;
    const unsigned t = (blockIdx.x % blocks_per_head) * dual_columns + lane % dual_columns;
    const bool predict = lane >= dual_columns;
    const unsigned key = (h % s.keys) * width, stride = s.keys * width;
    __shared__ float panel[3][width]; // Two alternating K rows and the current Q.
    float *column = matrix + h * width * width + t;
    float state[width];
#pragma unroll
    for (unsigned i = 0; i < width; ++i)
        state[i] = column[i * width];

    auto load = [&](unsigned row, float *dst) {
        const unsigned offset = row * stride + key + lane;
        dst[lane] = qk[offset];
        dst[lane + lanes] = qk[offset + lanes];
    };
    // Reconstruct the first prediction from the incoming state at every chunk.
    load(1, panel[0]);
    __syncthreads();
    float prediction = 0;
    float decay = gates[s.values + h];
#pragma unroll
    for (unsigned i = 0; i < width; ++i) {
        if (i % (Verify ? 8 : 16) == 0)
            __builtin_amdgcn_sched_barrier(0);
        prediction = fmaf(state[i] * decay, panel[0][i], prediction);
    }

    for (unsigned j = 0; j < tokens; ++j) {
        // Discard the last prediction without reading beyond this chunk.
        const unsigned next = min(j + 1, tokens - 1), cur = j & 1;
        load(2 * j, panel[2]);
        load(2 * next + 1, panel[1 - cur]);
        const float next_decay = gates[(2 * next + 1) * s.values + h];
        const float factor = predict ? next_decay : 1.f;
        const float v = conv[j * channels + 2 * stride + h * width + t];
        const float delta = gates[2 * j * s.values + h] * (v - prediction);
        __syncthreads();

        float sum = 0;
        const float *coeff = panel[predict ? 1 - cur : 2];
#pragma unroll
        for (unsigned i = 0; i < width; ++i) {
            if (i % (Verify ? 8 : 16) == 0)
                __builtin_amdgcn_sched_barrier(0);
            // Round K * delta first. Tie the FMA destination to the old
            // state register to avoid spilling the 128 loop-carried values.
            const float kd = panel[cur][i] * delta;
            asm("v_fma_f32 %0, %0, %1, %2" : "+v"(state[i]) : "v"(decay), "v"(kd));
            sum = fmaf(state[i] * factor, coeff[i], sum);
        }
        prediction = __shfl(sum, lane % dual_columns + dual_columns, lanes);
        if (!predict)
            core[(j * s.values + h) * width + t] = sum * rsqrtf(float(width));
        // Both lanes of each pair hold identical state. Let the low lane
        // publish the first half of the rows and the high lane the second
        // half, so one store instruction covers both segments. Keep the state
        // live for the next token instead of reloading a full matrix.
        if constexpr (Verify) {
            const bool live = j + 1 == tokens;
            float *dst = live ? column
                : snapshots + j * pitch_floats + h * width * width + t;
            float *half = dst + (predict ? (width / 2) * width : 0);
#pragma unroll
            for (unsigned i = 0; i < width / 2; ++i) {
                const float value = predict ? state[i + width / 2] : state[i];
                if (live)
                    half[i * width] = value;
                else
                    __builtin_nontemporal_store(value, &half[i * width]);
            }
        }
        decay = next_decay;
        __syncthreads();
    }
    if constexpr (!Verify) {
        float *half = column + (predict ? (width / 2) * width : 0);
#pragma unroll
        for (unsigned i = 0; i < width / 2; ++i)
            half[i * width] = predict ? state[i + width / 2] : state[i];
    }
}

template <unsigned Parts> struct ScanRow {
    static constexpr unsigned rows = width / Parts;
    static constexpr unsigned columns = lanes / Parts;
    float4 q[rows / 4], k[rows / 4];
    float beta, decay, value;

    __device__ __forceinline__ void load(Shape s, const float *qk, const float *gates,
                                         const float *conv, unsigned channels, unsigned token,
                                         unsigned h, unsigned col, unsigned first) {
        const unsigned stride = s.keys * width;
        const unsigned offset = token * 2 * stride + (h % s.keys) * width + first;
#pragma unroll
        for (unsigned i = 0; i < rows / 4; ++i) {
            q[i] = reinterpret_cast<const float4 *>(qk + offset)[i];
            k[i] = reinterpret_cast<const float4 *>(qk + offset + stride)[i];
        }
        const unsigned g = token * 2 * s.values + h;
        beta = gates[g];
        decay = gates[g + s.values];
        // col already spans all value heads in this token.
        value = conv[token * channels + 2 * stride + col];
    }

    __device__ __forceinline__ float sum(float x) const {
#pragma unroll
        for (unsigned mask = columns; mask < lanes; mask *= 2)
            x += __shfl_xor(x, mask, lanes);
        return x;
    }

    __device__ __forceinline__ float advance(float (&state)[rows]) const {
        float pred = 0;
#pragma unroll
        for (unsigned i = 0; i < rows / 4; ++i) {
            pred = fmaf(state[4 * i] * decay, k[i].x, pred);
            pred = fmaf(state[4 * i + 1] * decay, k[i].y, pred);
            pred = fmaf(state[4 * i + 2] * decay, k[i].z, pred);
            pred = fmaf(state[4 * i + 3] * decay, k[i].w, pred);
        }
        const float delta = beta * (value - sum(pred));
        float result = 0;
#pragma unroll
        for (unsigned i = 0; i < rows / 4; ++i) {
            float *v = state + 4 * i;
            v[0] = fmaf(v[0], decay, k[i].x * delta);
            v[1] = fmaf(v[1], decay, k[i].y * delta);
            v[2] = fmaf(v[2], decay, k[i].z * delta);
            v[3] = fmaf(v[3], decay, k[i].w * delta);
            result = fmaf(q[i].x, v[0], result);
            result = fmaf(q[i].y, v[1], result);
            result = fmaf(q[i].z, v[2], result);
            result = fmaf(q[i].w, v[3], result);
        }
        return sum(result) * rsqrtf(float(width));
    }

};

// A wave divides each column into Parts contiguous bands. Only the two dot
// products cross lanes. Keep the same reduction tree across batch boundaries.
template <unsigned Parts>
__global__ __launch_bounds__(lanes, 1) void scan_columns(
    Shape s, float *matrix, const float *qk, const float *gates, const float *conv,
    float *core, unsigned tokens, unsigned channels) {
    using Row = ScanRow<Parts>;
    const unsigned band = threadIdx.x / Row::columns;
    const unsigned first = band * Row::rows;
    const unsigned col = blockIdx.x * Row::columns + threadIdx.x % Row::columns;
    const unsigned h = col / width;
    float *base = matrix + (h * width + first) * width + col % width;
    float state[Row::rows];
#pragma unroll
    for (unsigned i = 0; i < Row::rows; ++i)
        state[i] = base[i * width];

    Row a, b;
    a.load(s, qk, gates, conv, channels, 0, h, col, first);
    unsigned t = 0;
    for (; t + 1 < tokens; t += 2) {
        b.load(s, qk, gates, conv, channels, t + 1, h, col, first);
        const float x = a.advance(state);
        if (t + 2 < tokens)
            a.load(s, qk, gates, conv, channels, t + 2, h, col, first);
        const float y = b.advance(state);
        if (!band) {
            core[t * s.values * width + col] = x;
            core[(t + 1) * s.values * width + col] = y;
        }
    }
    if (t < tokens) {
        const float x = a.advance(state);
        if (!band)
            core[t * s.values * width + col] = x;
    }
#pragma unroll
    for (unsigned i = 0; i < Row::rows; ++i)
        base[i * width] = state[i];
}

#if defined(__HIP_DEVICE_COMPILE__)
template <int CTRL>
__device__ __forceinline__ float gdn_dpp(float x) {
    const int v = __float_as_int(x);
    // All lanes participate. A move lets LLVM fold the shuffle into v_add_f32_dpp.
    return __int_as_float(__builtin_amdgcn_mov_dpp(v, CTRL, 0xF, 0xF, true));
}
template <unsigned N>
__device__ __forceinline__ float gdn_pairwise_sum(float (&p)[N]) {
#pragma unroll
    for (unsigned len = N / 2; len >= 1; len /= 2) {
#pragma unroll
        for (unsigned i = 0; i < len; ++i)
            p[i] = p[2 * i] + p[2 * i + 1];
    }
    return p[0];
}
template <unsigned LPC>
__device__ __forceinline__ float gdn_group_sum(float x) {
    x += gdn_dpp<0xB1>(x); // XOR 1
    x += gdn_dpp<0x4E>(x); // XOR 2
    // Each quartet now has identical sums. Mirroring eight lanes picks
    // the other quartet in one instruction without changing the sum order.
    x += gdn_dpp<0x141>(x); // ROW_HALF_MIRROR
    if constexpr (LPC == 16)
        x += gdn_dpp<0x140>(x); // ROW_MIRROR combines the two octets.
    return x;
}
#endif

enum class ScanAsm { disabled, pairwise, serial_fma };

// With 16 lanes each lane owns half the adjacent pairs of the 8-lane layout.
// The first DPP add replaces the last local pairwise add, preserving the tree.
// The first eight lanes each keep one step for a single batched output store.
template <unsigned Parts, unsigned LPC = 8, unsigned COLS = 8, bool FullTiles = false,
          ScanAsm Mode = ScanAsm::disabled, unsigned Values = 16>
__global__ __launch_bounds__(COLS * LPC, 1) void scan_columns_ct(
    Shape s, float *matrix, const float *qk, const float *gates, const float *conv,
    float *core, unsigned tokens, unsigned channels) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(Parts == 8 && ((LPC == 8 && (COLS == 8 || COLS == 32)) ||
                                 (LPC == 16 && COLS == 16)));
    static_assert(Mode == ScanAsm::disabled || (FullTiles && LPC == 16 && COLS == 16));
    static_assert(Mode == ScanAsm::disabled || Values == 16 || Values == 24);
    constexpr unsigned TT = 8;
    constexpr unsigned B = width / LPC / 2; // row pairs per lane
    constexpr unsigned B4 = B / 4;
    constexpr unsigned HI4 = width / 8;
    const unsigned tid = threadIdx.x;
    const unsigned sub = tid % LPC;
    const unsigned col_local = tid / LPC;
    const unsigned block_col = blockIdx.x * COLS;
    const unsigned col = block_col + col_local;
    const unsigned h = col / width;
    const unsigned col_w = col % width;
    const unsigned key = (h % s.keys) * width;
    const unsigned qk_stride = s.keys * width;

    struct Tile {
        float4 k[TT][width / 4], q[TT][width / 4];
        float v[TT][COLS], beta[TT], decay[TT];
    };
    __shared__ Tile tiles[2];

    float state[2 * B];
#pragma unroll
    for (unsigned j = 0; j < B; ++j) {
        state[j] = matrix[(h * width + sub * B + j) * width + col_w];
        state[B + j] = matrix[(h * width + width / 2 + sub * B + j) * width + col_w];
    }
    const float scale = rsqrtf(float(width));

    auto store_state = [&]() {
#pragma unroll
        for (unsigned j = 0; j < B; ++j) {
            matrix[(h * width + sub * B + j) * width + col_w] = state[j];
            matrix[(h * width + width / 2 + sub * B + j) * width + col_w] = state[B + j];
        }
    };
#if defined(__gfx906__) && defined(__OPTIMIZE__)
    if constexpr (Mode != ScanAsm::disabled) {
        static_assert(sizeof(Tile) == 8768 && __builtin_offsetof(Tile, q) == 4096 &&
                      __builtin_offsetof(Tile, v) == 8192 && __builtin_offsetof(Tile, beta) == 8704 &&
                      __builtin_offsetof(Tile, decay) == 8736);
        using Local = __attribute__((address_space(3))) char;
        const unsigned base = unsigned(reinterpret_cast<uintptr_t>((Local *)tiles));
        scan_chunks_gfx906<Mode == ScanAsm::serial_fma, Values>(
            state, base, qk, conv, gates, core, tokens, scale);
        store_state();
        return;
    }
#endif

    auto lds_index = [](unsigned i4) {
        const unsigned half = i4 / HI4;
        const unsigned r = i4 % HI4;
        const unsigned ssub = r / B4;
        const unsigned j = r % B4;
        return (half * B4 + j) * LPC + ssub;
    };

    constexpr unsigned lanes_per_tile = COLS * LPC;
    static_assert((TT * (width / 4)) % lanes_per_tile == 0);
    constexpr unsigned loads = TT * (width / 4) / lanes_per_tile;
    struct Pending {
        float4 q[loads], k[loads];
        float v, beta, decay;
    };
    auto fetch = [&](unsigned t0) {
        Pending next{};
        const unsigned nt = FullTiles ? TT : min(TT, tokens - t0);
        const float *qsrc = qk + size_t(t0) * 2 * qk_stride + key;
#pragma unroll
        for (unsigned j = 0; j < loads; ++j) {
            const unsigned idx = tid + j * lanes_per_tile;
            const unsigned tt = idx / (width / 4);
            const unsigned i4 = idx % (width / 4);
            if (tt < nt) {
                const float *row = qsrc + size_t(tt) * 2 * qk_stride + 4 * i4;
                next.q[j] = *reinterpret_cast<const float4 *>(row);
                next.k[j] = *reinterpret_cast<const float4 *>(row + qk_stride);
            }
        }
        if (tid < nt * COLS)
            next.v = conv[size_t(t0 + tid / COLS) * channels + 2 * qk_stride + block_col + tid % COLS];
        if (tid < nt) {
            const unsigned g = (t0 + tid) * 2 * s.values + h;
            next.beta = gates[g];
            next.decay = gates[g + s.values];
        }
        return next;
    };

    // Keep the next global reads in registers until the current tile is consumed.
    // Alternating LDS buffers lets one barrier publish stores and retire prior reads.
    Pending next = fetch(0);
    for (unsigned t0 = 0; t0 < tokens; t0 += TT) {
        Tile &tile = tiles[(t0 / TT) & 1];
#pragma unroll
        for (unsigned j = 0; j < loads; ++j) {
            const unsigned idx = tid + j * lanes_per_tile;
            const unsigned tt = idx / (width / 4);
            const unsigned li = lds_index(idx % (width / 4));
            tile.q[tt][li] = next.q[j];
            tile.k[tt][li] = next.k[j];
        }
        if (tid < TT * COLS)
            tile.v[tid / COLS][tid % COLS] = next.v;
        if (tid < TT) {
            tile.beta[tid] = next.beta;
            tile.decay[tid] = next.decay;
        }
        __syncthreads();
        if (t0 + TT < tokens)
            next = fetch(t0 + TT);
        const unsigned nt = FullTiles ? TT : min(TT, tokens - t0);
        float result = 0.f, pending = 0.f;
#pragma unroll
        for (unsigned tt = 0; tt < nt; ++tt) {
            // Limit scheduling across unrolled steps to bound live LDS reads.
            if constexpr (FullTiles)
                __builtin_amdgcn_sched_barrier(0);
            const float decay = tile.decay[tt];
            const float beta = tile.beta[tt];
            const float value = tile.v[tt][col_local];
            float p[B];
#pragma unroll
            for (unsigned j = 0; j < B4; ++j) {
                const float4 klo = tile.k[tt][j * LPC + sub];
                const float4 khi = tile.k[tt][(B4 + j) * LPC + sub];
                p[4 * j + 0] = __fmul_rn(state[4 * j + 0], klo.x);
                p[4 * j + 1] = __fmul_rn(state[4 * j + 1], klo.y);
                p[4 * j + 2] = __fmul_rn(state[4 * j + 2], klo.z);
                p[4 * j + 3] = __fmul_rn(state[4 * j + 3], klo.w);
                p[4 * j + 0] = __fmaf_rn(state[B + 4 * j + 0], khi.x, p[4 * j + 0]);
                p[4 * j + 1] = __fmaf_rn(state[B + 4 * j + 1], khi.y, p[4 * j + 1]);
                p[4 * j + 2] = __fmaf_rn(state[B + 4 * j + 2], khi.z, p[4 * j + 2]);
                p[4 * j + 3] = __fmaf_rn(state[B + 4 * j + 3], khi.w, p[4 * j + 3]);
            }
            const float kv = gdn_group_sum<LPC>(gdn_pairwise_sum(p));
            // Only kv feeds the recurrence. Interleave the preceding output's
            // DPP chain with this step, keeping both reduction trees intact.
            if constexpr (FullTiles) {
                if (tt != 0) {
                    const float attn = gdn_group_sum<LPC>(pending);
                    if (sub == tt - 1)
                        result = attn;
                }
            }
            const float dm = __fmaf_rn(-decay, kv, value);
            const float delta = __fmul_rn(dm, beta);
            float a[B];
#pragma unroll
            for (unsigned j = 0; j < B4; ++j) {
                const float4 klo = tile.k[tt][j * LPC + sub];
                const float4 khi = tile.k[tt][(B4 + j) * LPC + sub];
                const float4 qlo = tile.q[tt][j * LPC + sub];
                const float4 qhi = tile.q[tt][(B4 + j) * LPC + sub];
                const float g0 = __fmul_rn(decay, state[4 * j + 0]);
                const float g1 = __fmul_rn(decay, state[4 * j + 1]);
                const float g2 = __fmul_rn(decay, state[4 * j + 2]);
                const float g3 = __fmul_rn(decay, state[4 * j + 3]);
                const float g4 = __fmul_rn(decay, state[B + 4 * j + 0]);
                const float g5 = __fmul_rn(decay, state[B + 4 * j + 1]);
                const float g6 = __fmul_rn(decay, state[B + 4 * j + 2]);
                const float g7 = __fmul_rn(decay, state[B + 4 * j + 3]);
                const float s0 = __fmaf_rn(klo.x, delta, g0);
                const float s1 = __fmaf_rn(klo.y, delta, g1);
                const float s2 = __fmaf_rn(klo.z, delta, g2);
                const float s3 = __fmaf_rn(klo.w, delta, g3);
                const float s4 = __fmaf_rn(khi.x, delta, g4);
                const float s5 = __fmaf_rn(khi.y, delta, g5);
                const float s6 = __fmaf_rn(khi.z, delta, g6);
                const float s7 = __fmaf_rn(khi.w, delta, g7);
                state[4 * j + 0] = s0;
                state[4 * j + 1] = s1;
                state[4 * j + 2] = s2;
                state[4 * j + 3] = s3;
                state[B + 4 * j + 0] = s4;
                state[B + 4 * j + 1] = s5;
                state[B + 4 * j + 2] = s6;
                state[B + 4 * j + 3] = s7;
                a[4 * j + 0] = __fmul_rn(s0, qlo.x);
                a[4 * j + 1] = __fmul_rn(s1, qlo.y);
                a[4 * j + 2] = __fmul_rn(s2, qlo.z);
                a[4 * j + 3] = __fmul_rn(s3, qlo.w);
                a[4 * j + 0] = __fmaf_rn(s4, qhi.x, a[4 * j + 0]);
                a[4 * j + 1] = __fmaf_rn(s5, qhi.y, a[4 * j + 1]);
                a[4 * j + 2] = __fmaf_rn(s6, qhi.z, a[4 * j + 2]);
                a[4 * j + 3] = __fmaf_rn(s7, qhi.w, a[4 * j + 3]);
            }
            if constexpr (FullTiles) {
                pending = gdn_pairwise_sum(a);
            } else {
                const float attn = gdn_group_sum<LPC>(gdn_pairwise_sum(a));
                if (sub == tt)
                    result = attn;
            }
        }
        if constexpr (FullTiles) {
            const float attn = gdn_group_sum<LPC>(pending);
            if (sub == TT - 1)
                result = attn;
        }
        if (sub < nt)
            core[size_t(t0 + sub) * s.values * width + col] = result * scale;
    }
    store_state();
#endif
}
} // namespace
} // namespace minfer::gdn
