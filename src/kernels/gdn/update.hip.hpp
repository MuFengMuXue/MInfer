#pragma once

#include "kernels/gdn/common.hip.hpp"
#include <type_traits>

namespace minfer::gdn {
namespace {
template <unsigned Tile = 0, bool Verify = false>
__global__ void convolve(unsigned tokens, unsigned channels, unsigned stride, const float *input,
                         const float *filter, float *history, float *out,
                         float *snapshots = nullptr, size_t pitch_floats = 0) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    const float *w = filter + c * 4;
    const unsigned begin = blockIdx.y * Tile;
    const unsigned end = Tile ? min(tokens, begin + Tile) : tokens;
    // Only tile zero touches history. Other tiles read their three preceding
    // samples directly from immutable QKVZ, independently of launch order.
    const float *prior = begin ? input + (begin - 3) * stride : history;
    const unsigned pitch = begin ? stride : channels;
    float h0 = prior[c], h1 = prior[c + pitch], h2 = prior[c + 2 * pitch];
    for (unsigned j = begin; j < end; ++j) {
        const float x = input[j * stride + c];
        const float sum = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        out[j * channels + c] = sum * sigmoid(sum);
        h0 = h1;
        h1 = h2;
        h2 = x;
        if constexpr (Verify) {
            static_assert(!Tile);
            if (j + 1 < tokens) {
                auto *dst = snapshots + j * pitch_floats + c;
                dst[0] = h0;
                dst[channels] = h1;
                dst[2 * channels] = h2;
            }
        }
    }
    if constexpr (Tile) {
        static_assert(Tile >= 3);
        if (!begin) {
#pragma unroll
            for (unsigned i = 0; i < 3; ++i)
                history[c + i * channels] = input[(tokens - 3 + i) * stride + c];
        }
        return;
    }
    history[c] = h0;
    history[c + channels] = h1;
    history[c + 2 * channels] = h2;
}

// Limit the lifetime of prefetched LDS values without splitting either FP32 sum.
template <bool Prepared>
__device__ __forceinline__ void schedule_rows(unsigned i) {
    if constexpr (Prepared) {
        if (i % 32 == 0)
            __builtin_amdgcn_sched_barrier(0);
    }
}

template <class Input>
__global__ __launch_bounds__(lanes, 1) void update(Shape s, Input input, float *matrix,
                                                   const float *ba, const float *conv, float *core,
                                                   unsigned tokens, unsigned channels) {
    constexpr bool prepared = !std::is_same_v<Input, Weights>;
    const unsigned h = blockIdx.x / 2, t = (blockIdx.x % 2) * lanes + threadIdx.x;
    const unsigned key = (h % s.keys) * width;
    __shared__ float q[width], k[width];
    // Keep a complete column in registers across tokens with coalesced state I/O.
    float *column = matrix + h * width * width + t;
    if constexpr (prepared) {
        float state[width];
#pragma unroll
        for (unsigned i = 0; i < width; ++i)
            state[i] = column[i * width];

        for (unsigned j = 0; j < tokens; ++j) {
            const auto *qn = input + j * 2 * s.keys * width + key;
            const auto *kn = qn + s.keys * width;
            q[threadIdx.x] = qn[threadIdx.x];
            k[threadIdx.x] = kn[threadIdx.x];
            q[threadIdx.x + lanes] = qn[threadIdx.x + lanes];
            k[threadIdx.x + lanes] = kn[threadIdx.x + lanes];
            __syncthreads();
            const float beta = ba[h];
            const float decay = ba[s.values + h];
            const float v = conv[(2 * s.keys + h) * width + t];
            float prediction = 0;
#pragma unroll
            for (unsigned i = 0; i < width; ++i) {
                schedule_rows<prepared>(i);
                prediction += (state[i] * decay) * k[i];
            }
            const float delta = beta * (v - prediction);
            float result = 0;
            // Round k * delta first, as in the original two-pass FP32 recurrence.
#pragma unroll
            for (unsigned i = 0; i < width; ++i) {
                schedule_rows<prepared>(i);
                state[i] = fmaf(state[i], decay, k[i] * delta);
                result += q[i] * state[i];
            }
            core[(j * s.values + h) * width + t] = result * rsqrtf(float(width));
            __syncthreads();
            ba += 2 * s.values;
            conv += channels;
        }
#pragma unroll
        for (unsigned i = 0; i < width; ++i)
            column[i * width] = state[i];
    } else {
        // The unprepared path has too many live values to keep the column in
        // registers without spilling. Keep it in per-thread LDS instead.
        __shared__ float state[width][lanes];
#pragma unroll
        for (unsigned i = 0; i < width; ++i)
            state[i][threadIdx.x] = column[i * width];

        for (unsigned j = 0; j < tokens; ++j) {
            prepare(conv + key, q, s.epsilon);
            prepare(conv + s.keys * width + key, k, s.epsilon);
            __syncthreads();
            const float beta = sigmoid(ba[h]);
            const float alpha = ba[s.values + h] + input.bias[h];
            const float softplus = alpha > 20.f ? alpha : log1pf(expf(alpha));
            const float decay = expf(input.a[h] * softplus);
            const float v = conv[(2 * s.keys + h) * width + t];
            float prediction = 0;
#pragma unroll
            for (unsigned i = 0; i < width; ++i)
                prediction += (state[i][threadIdx.x] * decay) * k[i];
            const float delta = beta * (v - prediction);
            float result = 0;
            // Round k * delta first, as in the original two-pass FP32 recurrence.
#pragma unroll
            for (unsigned i = 0; i < width; ++i) {
                state[i][threadIdx.x] = fmaf(state[i][threadIdx.x], decay, k[i] * delta);
                result += q[i] * state[i][threadIdx.x];
            }
            core[(j * s.values + h) * width + t] = result * rsqrtf(float(width));
            __syncthreads();
            ba += 2 * s.values;
            conv += channels;
        }
#pragma unroll
        for (unsigned i = 0; i < width; ++i)
            column[i * width] = state[i][threadIdx.x];
    }
}

// Both single-token variants distribute a column across 16 groups. Ordered
// stages individual operands in LDS; the opt-in variant sums groups first.
template <bool Ordered>
__global__ __launch_bounds__(512) void update_decode_tiled(
        Shape s, Weights w, float *matrix, const float *ba, const float *conv, float *core) {
    constexpr unsigned W = width, COLS = 32, GROUPS = 16, R = W / GROUPS;
    const unsigned h = blockIdx.x / (W / COLS), tile = blockIdx.x % (W / COLS);
    const unsigned tid = threadIdx.x, c = tid & 31u, g = tid >> 5;
    const unsigned vv = tile * COLS + c, kh = h % s.keys;
    __shared__ float sq[W], sk[W];
    __shared__ float s_beta, s_decay;
    float *colptr = matrix + (size_t(h) * W + g * R) * W + vv;
    float sv[R];
#pragma unroll
    for (unsigned i = 0; i < R; ++i)
        sv[i] = __builtin_nontemporal_load(&colptr[i * W]);
    if (tid < 128) {
        const unsigned lane = tid % lanes;
        const float *src = conv + (kh + (tid / lanes) * s.keys) * W;
        float *dst = tid < lanes ? sq : sk;
        const float a = src[lane], b = src[lane + lanes];
        const float sum = wave_sum(a * a) + wave_sum(b * b);
        const float inv = rsqrtf(__shfl(sum, 0, lanes) + s.epsilon);
        dst[lane] = a * inv;
        dst[lane + lanes] = b * inv;
    }
    if (tid == 0) {
        s_beta = sigmoid(ba[h]);
        const float alpha = ba[s.values + h] + w.bias[h];
        const float softplus = alpha > 20.f ? alpha : log1pf(expf(alpha));
        s_decay = expf(w.a[h] * softplus);
    }
    __syncthreads();
    const float decay = s_decay, beta = s_beta;
    const float value = conv[(2 * s.keys + h) * W + vv];
    if constexpr (Ordered) {
        // Four adjacent rows per column allow vector LDS reads. One lane per
        // column replays each LPC1 FMA chain in increasing row order.
        __shared__ float data[W / 4][COLS][4], delta[COLS];
#pragma unroll
        for (unsigned i = 0; i < R; ++i)
            data[(g * R + i) / 4][c][i % 4] = sv[i] * decay;
        __syncthreads();
        if (g == 0) {
            float pred = 0;
#pragma unroll
            for (unsigned i = 0; i < W; ++i)
                pred = fmaf(data[i / 4][c][i % 4], sk[i], pred);
            delta[c] = beta * (value - pred);
        }
        __syncthreads();
        // Use the original state, not the rounded product used for prediction.
        const float d = delta[c];
#pragma unroll
        for (unsigned i = 0; i < R; ++i) {
            const float v = fmaf(sv[i], decay, sk[g * R + i] * d);
            data[(g * R + i) / 4][c][i % 4] = v;
            __builtin_nontemporal_store(v, &colptr[i * W]);
        }
        __syncthreads();
        if (g == 0) {
            float acc = 0;
#pragma unroll
            for (unsigned i = 0; i < W; ++i)
                acc = fmaf(data[i / 4][c][i % 4], sq[i], acc);
            core[h * W + vv] = acc * rsqrtf(float(W));
        }
        return;
    }

    __shared__ float red_p[GROUPS][COLS], red_o[GROUPS][COLS];
    float pred = 0;
#pragma unroll
    for (unsigned i = 0; i < R; ++i)
        pred += (sv[i] * decay) * sk[g * R + i];
    red_p[g][c] = pred;
    __syncthreads();
    float kv = 0;
#pragma unroll
    for (unsigned gg = 0; gg < GROUPS; ++gg)
        kv += red_p[gg][c];
    const float delta = beta * (value - kv);
    float out = 0;
#pragma unroll
    for (unsigned i = 0; i < R; ++i) {
        sv[i] = fmaf(sv[i], decay, sk[g * R + i] * delta);
        out += sq[g * R + i] * sv[i];
        __builtin_nontemporal_store(sv[i], &colptr[i * W]);
    }
    red_o[g][c] = out;
    __syncthreads();
    if (g == 0) {
        float acc = 0;
#pragma unroll
        for (unsigned gg = 0; gg < GROUPS; ++gg)
            acc += red_o[gg][c];
        core[h * W + vv] = acc * rsqrtf(float(W));
    }
}

// Single-token ordered decode with the four-tap depthwise convolution folded in.
// Every block computes the Q/K convolution it needs from the pre-convolution
// history (duplicated across blocks sharing a key head). 288 threads compute
// one channel each into the data LDS scratch before the normalization prepare;
// Q/K conv output and history are written exactly once (history by the following
// normalize kernel).
__global__ __launch_bounds__(512) void update_decode_fused(
        Shape s, Weights w, float *matrix, const float *ba, const float *qkvz,
        float *history, float *conv_out, float *core) {
    constexpr unsigned W = width, COLS = 32, GROUPS = 16, R = W / GROUPS;
    const unsigned h = blockIdx.x / (W / COLS), tile = blockIdx.x % (W / COLS);
    const unsigned tid = threadIdx.x, c = tid & 31u, g = tid >> 5;
    const unsigned vv = tile * COLS + c, kh = h % s.keys;
    const unsigned channels = (2u * s.keys + s.values) * W;
    __shared__ float sq[W], sk[W];
    __shared__ float s_beta, s_decay;
    __shared__ float data[W * COLS], delta[COLS];
    float *colptr = matrix + (size_t(h) * W + g * R) * W + vv;
    // The first 288 elements stage convolution until the second barrier.
    // Afterwards the same storage holds [W/4][COLS][4] state tiles.
    const auto cell = [&](unsigned row) -> float & {
        return data[(row / 4 * COLS + c) * 4 + row % 4];
    };
    const bool conv_thread = tid < 2 * W + COLS;
    unsigned ch = 0;
    bool conv_write = false;
    float f0 = 0, f1 = 0, f2 = 0, f3 = 0, h0 = 0, h1 = 0, h2 = 0, x = 0;
    if (conv_thread) {
        if (tid < W)
            ch = kh * W + tid;
        else if (tid < 2 * W)
            ch = (kh + s.keys) * W + (tid - W);
        else {
            ch = (2 * s.keys + h) * W + tile * COLS + (tid - 2 * W);
            conv_write = true;
        }
        const float *f = w.conv + size_t(ch) * 4;
        f0 = f[0]; f1 = f[1]; f2 = f[2]; f3 = f[3];
        h0 = history[ch];
        h1 = history[ch + channels];
        h2 = history[ch + 2 * channels];
        x = qkvz[ch];
    }
    float sv[R];
#pragma unroll
    for (unsigned i = 0; i < R; ++i)
        sv[i] = __builtin_nontemporal_load(&colptr[i * W]);
    if (conv_thread) {
        const float sum = f0 * h0 + f1 * h1 + f2 * h2 + f3 * x;
        const float v = sum * sigmoid(sum);
        data[tid] = v;
        if (conv_write || (h < s.keys && tile == 0))
            conv_out[ch] = v;
    }
    __syncthreads();
    float value = 0;
    if (tid < COLS)
        value = data[2 * W + tid];
    if (tid < 128) {
        const unsigned lane = tid & 63u;
        const bool second = tid >= 64u;
        const unsigned off = second ? W : 0u;
        const float a = data[off + lane];
        const float b = data[off + lane + 64u];
        float *dst = tid < lanes ? sq : sk;
        const float sum = wave_sum(a * a) + wave_sum(b * b);
        const float inv = rsqrtf(__shfl(sum, 0, lanes) + s.epsilon);
        dst[lane] = a * inv;
        dst[lane + lanes] = b * inv;
    }
    if (tid == 0) {
        s_beta = sigmoid(ba[h]);
        const float alpha = ba[s.values + h] + w.bias[h];
        const float softplus = alpha > 20.f ? alpha : log1pf(expf(alpha));
        s_decay = expf(w.a[h] * softplus);
    }
    __syncthreads();
    const float decay = s_decay, beta = s_beta;
    // Four adjacent rows per column allow vector LDS reads. One lane per
    // column replays each LPC1 FMA chain in increasing row order.
#pragma unroll
    for (unsigned i = 0; i < R; ++i)
        cell(g * R + i) = sv[i] * decay;
    __syncthreads();
    if (g == 0) {
        float pred = 0;
#pragma unroll
        for (unsigned i = 0; i < W; ++i)
            pred = fmaf(cell(i), sk[i], pred);
        delta[c] = beta * (value - pred);
    }
    __syncthreads();
    // Use the original state, not the rounded product used for prediction.
    const float d = delta[c];
#pragma unroll
    for (unsigned i = 0; i < R; ++i) {
        const float v = fmaf(sv[i], decay, sk[g * R + i] * d);
        cell(g * R + i) = v;
        __builtin_nontemporal_store(v, &colptr[i * W]);
    }
    __syncthreads();
    if (g == 0) {
        float acc = 0;
#pragma unroll
        for (unsigned i = 0; i < W; ++i)
            acc = fmaf(cell(i), sq[i], acc);
        core[h * W + vv] = acc * rsqrtf(float(W));
    }
}

} // namespace
} // namespace minfer::gdn
