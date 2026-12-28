#pragma once

#include "kernels/gemm/matrix.hip.hpp"

namespace minfer::quant {
namespace {
template <Type T> __global__ void gemv(Matrix w, Activations x, float *output) {
    // Match GEMM K partitioning so a chunk boundary cannot change the next quantized input.
    multiply_vector<T, group>(w, x, output);
}

struct SharedMatmulTarget {
    const char *payload;
    const uint16_t *scales;
    size_t stride;
    float *output;
    unsigned rows;
};

// Concatenate up to four target matrices in row space. Each 8-lane group still
// owns one row with lane=b%8 and the same block loop, scale product, FMA add
// and reduce<8> tree as multiply_vector<T, 8>.
template <Type T>
__global__ __launch_bounds__(128) void shared_matmul_kernel(
    const char *__restrict__ xvalues, const float *__restrict__ xscales,
    SharedMatmulTarget t0, SharedMatmulTarget t1, SharedMatmulTarget t2,
    SharedMatmulTarget t3, unsigned blocks) {
    using Traits = QuantTraits<T>;
    using Packed = typename Traits::Packed;
    const unsigned tid = threadIdx.x, lane = tid & 7u, row_in_block = tid >> 3;
    const unsigned row = blockIdx.x * 16 + row_in_block;
    unsigned rem = row;
    const char *payload = nullptr;
    const uint16_t *scales = nullptr;
    size_t stride = 0;
    float *output = nullptr;
    unsigned local = 0;
    if (rem < t0.rows) {
        payload = t0.payload; scales = t0.scales; stride = t0.stride; output = t0.output;
        local = rem;
    } else {
        rem -= t0.rows;
        if (rem < t1.rows) {
            payload = t1.payload; scales = t1.scales; stride = t1.stride; output = t1.output;
            local = rem;
        } else {
            rem -= t1.rows;
            if (rem < t2.rows) {
                payload = t2.payload; scales = t2.scales; stride = t2.stride; output = t2.output;
                local = rem;
            } else {
                rem -= t2.rows;
                if (rem < t3.rows) {
                    payload = t3.payload; scales = t3.scales; stride = t3.stride;
                    output = t3.output; local = rem;
                }
            }
        }
    }
    if (!output)
        return;
    const auto *xb = reinterpret_cast<const Int8Block *>(xvalues);
    const char *base = payload + size_t(local) * stride;
    float sum = 0;
    for (unsigned b = lane; b < blocks; b += 8) {
        const auto packed = reinterpret_cast<const Packed *>(base)[b];
        const auto values = Traits::unpack(packed);
        const float scale = fp16(scales[size_t(local) * blocks + b]) * xscales[b];
        sum += dot32(values, xb[b]) * scale;
    }
    sum = reduce<8>(sum);
    if (lane == 0)
        output[local] = sum;
}

__device__ __forceinline__ bool locate_shared_row(
    const SharedMatmulTarget &t0, const SharedMatmulTarget &t1, const SharedMatmulTarget &t2,
    const SharedMatmulTarget &t3, unsigned row, const char *&payload,
    const uint16_t *&scales, size_t &stride, float *&output, unsigned &local) {
    unsigned rem = row;
    if (rem < t0.rows) {
        payload = t0.payload; scales = t0.scales; stride = t0.stride; output = t0.output;
        local = rem;
    } else {
        rem -= t0.rows;
        if (rem < t1.rows) {
            payload = t1.payload; scales = t1.scales; stride = t1.stride; output = t1.output;
            local = rem;
        } else {
            rem -= t1.rows;
            if (rem < t2.rows) {
                payload = t2.payload; scales = t2.scales; stride = t2.stride; output = t2.output;
                local = rem;
            } else {
                rem -= t2.rows;
                if (rem < t3.rows) {
                    payload = t3.payload; scales = t3.scales; stride = t3.stride;
                    output = t3.output; local = rem;
                } else {
                    output = nullptr;
                }
            }
        }
    }
    return output != nullptr;
}

// Each pair of eight-lane groups loads two consecutive K steps. Replay
// the two dots in order before applying the original eight-lane reduction.
template <unsigned Blocks, bool Shared = false, bool StageInput = false>
__global__ void gemv_iq4_pairs(Activations x, SharedMatmulTarget t0, SharedMatmulTarget t1,
                               SharedMatmulTarget t2, SharedMatmulTarget t3) {
    static_assert(Blocks % 16 == 0);
    // Large projections amortize one cooperative input load over 16 rows.
    // All lanes participate before any incomplete output row can return.
    if constexpr (StageInput) {
        static_assert(Blocks == 128 && !Shared);
        __shared__ Int8Block values[Blocks];
        __shared__ float scales[Blocks];
        if (threadIdx.x < Blocks) {
            values[threadIdx.x] = reinterpret_cast<const Int8Block *>(x.values)[threadIdx.x];
            scales[threadIdx.x] = x.scales[threadIdx.x];
        }
        __syncthreads();
        x = {reinterpret_cast<int8_t *>(values), scales};
    }
    const unsigned row = blockIdx.x * ((StageInput ? 256 : threads) / 16) + threadIdx.x / 16;
    const unsigned lane = threadIdx.x % 16;
    auto target = t0;
    unsigned local = row;
    if constexpr (Shared) {
        if (!locate_shared_row(t0, t1, t2, t3, row, target.payload, target.scales,
                               target.stride, target.output, local))
            return;
    } else if (row >= t0.rows) {
        return;
    }
    using Traits = QuantTraits<Type::iq4>;
    const auto *base = reinterpret_cast<const Traits::Packed *>(
        target.payload + size_t(local) * target.stride);
    const auto *scales = target.scales + size_t(local) * Blocks;
    float sum = 0.f;
#pragma unroll 2
    for (unsigned i = 0; i < Blocks; i += 16) {
        const unsigned b = i + lane;
        const int dot = dot32(Traits::unpack(base[b]), reinterpret_cast<const Int8Block *>(x.values)[b]);
        const float scale = fp16(scales[b]) * x.scales[b];
        const int other = __shfl_down(dot, 8, 16);
        const float other_scale = __shfl_down(scale, 8, 16);
        sum += dot * scale;
        sum += other * other_scale;
    }
    sum = reduce<8>(sum);
    if (!lane)
        target.output[local] = sum;
}

// Each pair of lanes reads one Q8 block as two adjacent 16-byte loads.
// Combine the integer halves before scaling, preserving the eight FP32 chains.
template <unsigned Blocks, bool Shared = false>
__global__ __launch_bounds__(256) void gemv_q8_halves(
    Activations x, SharedMatmulTarget t0, SharedMatmulTarget t1 = {},
    SharedMatmulTarget t2 = {}, SharedMatmulTarget t3 = {}) {
    static_assert(Blocks % 8 == 0 && Blocks <= 256);
    __shared__ Int8Block values[Blocks];
    __shared__ float scales[Blocks];
    const unsigned tid = threadIdx.x;
    if (tid < Blocks) {
        values[tid] = reinterpret_cast<const Int8Block *>(x.values)[tid];
        scales[tid] = x.scales[tid];
    }
    __syncthreads();

    const unsigned row = blockIdx.x * 16 + tid / 16;
    const unsigned lane = tid % 16;
    auto target = t0;
    unsigned local = row;
    if constexpr (Shared) {
        if (!locate_shared_row(t0, t1, t2, t3, row, target.payload, target.scales,
                               target.stride, target.output, local))
            return;
    } else if (row >= t0.rows) {
        return;
    }
    const auto *base = reinterpret_cast<const uint4 *>(target.payload + size_t(local) * target.stride);
    const auto *ws = target.scales + size_t(local) * Blocks;
    float sum = 0.f;
#pragma unroll 4
    for (unsigned i = 0; i < Blocks; i += 8) {
        const unsigned b = i + lane / 2;
        const uint4 a = base[2 * i + lane];
        const uint4 q = reinterpret_cast<const uint4 *>(values)[2 * i + lane];
        int dot = __builtin_amdgcn_sdot4(a.x, q.x, 0, false);
        dot = __builtin_amdgcn_sdot4(a.y, q.y, dot, false);
        dot = __builtin_amdgcn_sdot4(a.z, q.z, dot, false);
        dot = __builtin_amdgcn_sdot4(a.w, q.w, dot, false);
        dot += __shfl_xor(dot, 1, 16);
        sum += dot * (fp16(ws[b]) * scales[b]);
    }
#pragma unroll
    for (int offset = 8; offset >= 2; offset /= 2)
        sum += __shfl_down(sum, offset, 16);
    if (!lane)
        target.output[local] = sum;
}

// Four rows from one target. Both waves reuse the activation registers for
// two rows each. The eight owners per row replay the original FMA chains.
constexpr unsigned shared_pair_rows = 4;
__global__ __launch_bounds__(128) void shared_matmul_pairs_q8(
    const char *__restrict__ xvalues, const float *__restrict__ xscales,
    SharedMatmulTarget t0, SharedMatmulTarget t1, SharedMatmulTarget t2,
    SharedMatmulTarget t3) {
    constexpr unsigned kblocks = 64;
    // Offset adjacent rows by eight pairs to spread the chain owners across banks.
    __shared__ float2 pairs[shared_pair_rows][kblocks + 8];
    const unsigned tid = threadIdx.x, lane = tid % 64;
    const char *payload = nullptr;
    const uint16_t *scales = nullptr;
    size_t stride = 0;
    float *output = nullptr;
    unsigned local = 0;
    if (!locate_shared_row(t0, t1, t2, t3, blockIdx.x * shared_pair_rows, payload, scales,
                           stride, output, local))
        return;

    const auto x = reinterpret_cast<const Int8Block *>(xvalues)[lane];
    const float xs = xscales[lane];
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned r = tid / 64 + i * 2;
        const size_t row = size_t(local) + r;
        const auto w = reinterpret_cast<const Int8Block *>(payload + row * stride)[lane];
        const float scale = fp16(scales[row * kblocks + lane]) * xs;
        pairs[r][lane] = make_float2(float(dot32(w, x)), scale);
    }
    __syncthreads();
    if (tid < shared_pair_rows * 8) {
        const unsigned owner = tid / 8, chain = tid % 8;
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const auto pair = pairs[owner][chain + 8 * i];
            sum = __fmaf_rn(pair.x, pair.y, sum);
        }
        sum = reduce<8>(sum);
        if (chain == 0)
            output[local + owner] = sum;
    }
}

// Helper-lane variant of shared_matmul_kernel for K=2048 (64 blocks): 64
// worker lanes compute one block dot each per row into LDS, then the original
// 8-lane chain owners replay the b=chain+8*t FMA order and reduce<8> tree.
template <Type T, unsigned RowsPerBlock>
__global__ __launch_bounds__(RowsPerBlock * 64) void shared_matmul_helper_kernel(
    const char *__restrict__ xvalues, const float *__restrict__ xscales,
    SharedMatmulTarget t0, SharedMatmulTarget t1, SharedMatmulTarget t2,
    SharedMatmulTarget t3, unsigned blocks) {
    using Traits = QuantTraits<T>;
    using Packed = typename Traits::Packed;
    constexpr unsigned kblocks = 64;
    __shared__ Int8Block sx[kblocks];
    __shared__ float sxs[kblocks];
    __shared__ int terms[RowsPerBlock][kblocks];
    __shared__ uint16_t wsc[RowsPerBlock][kblocks];
    const unsigned tid = threadIdx.x;
    const unsigned row_local = tid / 64u;
    const unsigned helper = tid & 63u;
    const unsigned row = blockIdx.x * RowsPerBlock + row_local;
    if (tid < kblocks) {
        sx[tid] = reinterpret_cast<const Int8Block *>(xvalues)[tid];
        sxs[tid] = xscales[tid];
    }
    __syncthreads();
    const char *payload = nullptr;
    const uint16_t *scales = nullptr;
    size_t stride = 0;
    float *output = nullptr;
    unsigned local = 0;
    if (locate_shared_row(t0, t1, t2, t3, row, payload, scales, stride, output, local)) {
        const char *base = payload + size_t(local) * stride;
        const auto packed = reinterpret_cast<const Packed *>(base)[helper];
        terms[row_local][helper] = dot32(Traits::unpack(packed), sx[helper]);
        wsc[row_local][helper] = scales[size_t(local) * blocks + helper];
    }
    __syncthreads();
    if (tid < RowsPerBlock * 8) {
        const unsigned owner_row = tid >> 3, chain = tid & 7u;
        const unsigned owner_index = blockIdx.x * RowsPerBlock + owner_row;
        const char *opayload = nullptr;
        const uint16_t *oscales = nullptr;
        size_t ostride = 0;
        float *ooutput = nullptr;
        unsigned olocal = 0;
        if (locate_shared_row(t0, t1, t2, t3, owner_index, opayload, oscales, ostride, ooutput,
                              olocal)) {
            float sum = 0;
#pragma unroll
            for (unsigned t = 0; t < 8; ++t) {
                const unsigned b = chain + 8 * t;
                const float scale = fp16(wsc[owner_row][b]) * sxs[b];
                sum = __fmaf_rn(float(terms[owner_row][b]), scale, sum);
            }
#pragma unroll
            for (int offset = 4; offset; offset /= 2)
                sum += __shfl_down(sum, offset, 8);
            if (chain == 0)
                ooutput[olocal] = sum;
        }
    }
}

// HC Down decode has only 17 workgroups in gemv<T> (260 rows / 16 rows per
// block). Give each row one wave64: split the 32 integer dot terms of each
// old 8-lane chain across 8 helper lanes, then let the 8 chain owners replay
// the exact old scale-multiply/accumulate order and reduce<8> tree.
template <Type T>
__global__ __launch_bounds__(64) void gemv_wave(Matrix w, Activations x, float *output) {
    using Traits = QuantTraits<T>;
    using Packed = typename Traits::Packed;
    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned chain = tid & 7u;
    const unsigned helper = tid >> 3;
    const auto *blocks = reinterpret_cast<const Int8Block *>(x.values);
    __shared__ int terms[8][32];
#pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned t = helper * 4 + q;
        const unsigned b = chain + 8 * t;
        const auto packed = w.load<Packed>(row, b);
        const auto values = Traits::unpack(packed);
        terms[chain][t ^ chain] = dot32(values, blocks[b]);
    }
    __syncthreads();
    float sum = 0;
    if (tid < 8) {
        const unsigned b0 = chain;
#pragma unroll 1
        for (unsigned t = 0; t < 32; ++t) {
            const unsigned b = b0 + 8 * t;
            const float scale = fp16(w.scales[size_t(row) * w.blocks + b]) * x.scales[b];
            sum += terms[chain][t ^ chain] * scale;
        }
    }
    sum = reduce<8>(sum);
    if (tid == 0)
        output[row] = sum;
}

// Coalesced multi-row HC Down GEMV: one 256-thread block owns R consecutive
// rows. All 256 weights/x blocks for a row are loaded in one contiguous
// 32-byte-per-lane pass; activation blocks and scales are shared across the
// R rows, scales are staged in LDS to remove the old serial global loads, and
// the 8 chain owners replay the exact old accumulation and reduce<8> order.
template <Type T, unsigned R>
__global__ __launch_bounds__(256) void gemv_wave_rows(Matrix w, Activations x, float *output) {
    using Traits = QuantTraits<T>;
    using Packed = typename Traits::Packed;
    const unsigned begin = blockIdx.x * R, b = threadIdx.x;
    __shared__ int terms[R][8][32];
    __shared__ uint16_t wsc[R][256];
    __shared__ float xsc[256];
    const unsigned chain = b & 7u, t = b >> 3;
    const auto xblock = reinterpret_cast<const Int8Block *>(x.values)[b];
    const float xscale = x.scales[b];
    uint16_t ws[R];
    int dots[R];
#pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        const unsigned row = begin + r;
        const bool valid = row < w.rows;
        ws[r] = valid ? w.scales[size_t(row) * 256 + b] : uint16_t(0);
        dots[r] = valid ? dot32(Traits::unpack(w.load<Packed>(valid ? row : 0, b)), xblock) : 0;
    }
#pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        wsc[r][b] = ws[r];
        terms[r][chain][t ^ chain] = dots[r];
    }
    xsc[b] = xscale;
    __syncthreads();
    if (threadIdx.x < 8 * R) {
        const unsigned r = threadIdx.x >> 3, ch = threadIdx.x & 7u;
        if (begin + r < w.rows) {
            float sum = 0;
#pragma unroll
            for (unsigned tt = 0; tt < 32; ++tt) {
                const unsigned bb = ch + 8 * tt;
                sum += terms[r][ch][tt ^ ch] * (fp16(wsc[r][bb]) * xsc[bb]);
            }
#pragma unroll
            for (int offset = 4; offset; offset /= 2)
                sum += __shfl_down(sum, offset, 8);
            if (ch == 0)
                output[begin + r] = sum;
        }
    }
}

// Single-token, 256 K blocks. Each producer prepares one FMA's operands.
// Keep them separate in LDS so the eight owners retain the original rounding,
// chain order and reduction tree.
template <Type T>
__global__ __launch_bounds__(256) void gemv_wave_pairs(Matrix w, Activations x, float *output) {
    using Traits = QuantTraits<T>;
    const unsigned row = blockIdx.x, b = threadIdx.x;
    __shared__ float2 operands[256];
    const auto packed = w.load<typename Traits::Packed>(row, b);
    const auto activation = reinterpret_cast<const Int8Block *>(x.values)[b];
    const float scale = fp16(w.scales[size_t(row) * 256 + b]) * x.scales[b];
    const int dot = dot32(Traits::unpack(packed), activation);
    operands[b] = make_float2(float(dot), scale);
    __syncthreads();

    if (b < 8) {
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 32; ++i) {
            const auto pair = operands[b + 8 * i];
            sum += pair.x * pair.y;
        }
        sum = reduce<8>(sum);
        if (!b)
            output[row] = sum;
    }
}
} // namespace
} // namespace minfer::quant
