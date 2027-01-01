#include "kernels/gemm/projection.hpp"
#include "kernels/quant/traits.hip.hpp"
#include "kernels/common/reduction.hip.hpp"
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <string_view>

namespace minfer {
namespace {
using quant::Type;

template <Type T>
__global__ void multiply(const char *data, size_t stride, unsigned width, const float *input,
                         float *output) {
    const char *row = data + blockIdx.x * stride;
    const float *x = input + size_t(blockIdx.y) * width;
    float sum = 0;
    for (unsigned i = threadIdx.x; i < width; i += 64) {
        float w;
        if constexpr (T == Type::f32)
            w = reinterpret_cast<const float *>(row)[i];
        else {
            const uint16_t bits = reinterpret_cast<const uint16_t *>(row)[i];
            if constexpr (T == Type::bf16)
                w = __uint_as_float(unsigned(bits) << 16);
            else
                w = quant::fp16(bits);
        }
        sum += x[i] * w;
    }
    sum = wave_sum(sum);
    if (!threadIdx.x)
        output[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
}

// Qwen3.8-27B TP2 stacks 24 beta and 24 alpha rows. Keep one wave
// per row for decode. In prefill, reuse each rounded activation across rows.
template <unsigned Rows>
__global__ void gdn_dot2(const char *data, size_t stride, const float *input, float *output) {
    using Pair = _Float16 __attribute__((ext_vector_type(2)));
    using Floats = float __attribute__((ext_vector_type(2)));
    constexpr unsigned width = 5120;
    const unsigned row = blockIdx.x * Rows;
    const auto *x = reinterpret_cast<const Floats *>(input + blockIdx.y * width);
    float sums[Rows]{};
    #pragma unroll 4
    for (unsigned i = threadIdx.x; i < width / 2; i += 64) {
        const Pair v = __builtin_convertvector(x[i], Pair);
        #pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const auto *w = reinterpret_cast<const Pair *>(data + (row + r) * stride);
            sums[r] = __builtin_amdgcn_fdot2(w[i], v, sums[r], false);
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        const float sum = wave_sum(sums[r]);
        if (!threadIdx.x)
            output[blockIdx.y * 48 + row + r] = sum;
    }
}

bool gdn_dot2_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_GDN_FP16_DOT2");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

enum class PrefillF32 { standard, wave, invalid };

PrefillF32 prefill_f32() {
    const char *env = std::getenv("MINFER_PREFILL_F32");
    const std::string_view mode = env ? env : "wave";
    if (mode == "standard")
        return PrefillF32::standard;
    if (mode == "wave")
        return PrefillF32::wave;
    return PrefillF32::invalid;
}

// Each wave reuses a weight across tokens and an input across rows. Keep
// the same K sequence per lane and the same reduction tree as multiply.
template <unsigned Rows, unsigned Tokens, unsigned Steps, bool Interleave = false>
__global__ void blocked_f32(const float *weights, size_t stride, unsigned width,
                            const float *input, float *output, unsigned tokens) {
    const unsigned row = blockIdx.x * Rows;
    const unsigned first = blockIdx.y * Tokens;
    const unsigned lane = threadIdx.x;
    float sums[Tokens][Rows]{};
    for (unsigned base = lane; base < width; base += Steps * 64) {
#pragma unroll
        for (unsigned s = 0; s < Steps; ++s) {
            // Widen before adding the unrolled offset so gfx906 can fold it into loads.
            const size_t k = Interleave ? size_t(base) + s * 64 : base + s * 64;
            float w[Rows];
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r)
                w[r] = weights[(row + r) * stride + k];
#pragma unroll
            for (unsigned t = 0; t < Tokens; ++t) {
                // Duplicate the last input for padding. Only valid rows are stored.
                const unsigned src = min(first + t, tokens - 1);
                const float x = input[size_t(src) * width + k];
#pragma unroll
                for (unsigned r = 0; r < Rows; ++r)
                    sums[t][r] += x * w[r];
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
        if constexpr (Interleave)
            wave_sum_first(sums[t]);
        if (first + t >= tokens)
            break;
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const float sum = Interleave ? sums[t][r] : wave_sum(sums[t][r]);
            if (!lane)
                output[size_t(first + t) * (gridDim.x * Rows) + row + r] = sum;
        }
    }
}

struct SharedF32Target {
    const float *weight;
    size_t stride;
    unsigned rows;
    float *output;
};

// Block128: two waves each compute one output row over a shared 8 KiB LDS
// copy of the input. Row selection concatenates up to four target matrices.
template <unsigned Width>
__global__ __launch_bounds__(128) void shared_f32_kernel(const float *__restrict__ input,
                                                         SharedF32Target t0, SharedF32Target t1,
                                                         SharedF32Target t2, SharedF32Target t3) {
    static_assert(Width == 2048);
    __shared__ float sx[Width];
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < Width; i += 128)
        sx[i] = input[i];
    __syncthreads();
    const unsigned wave = tid >> 6, lane = tid & 63;
    const unsigned row = blockIdx.x * 2 + wave;
    unsigned rem = row;
    const float *base = nullptr;
    size_t stride = 0;
    float *out = nullptr;
    unsigned local = 0;
    if (rem < t0.rows) {
        base = t0.weight; stride = t0.stride; out = t0.output; local = rem;
    } else {
        rem -= t0.rows;
        if (rem < t1.rows) {
            base = t1.weight; stride = t1.stride; out = t1.output; local = rem;
        } else {
            rem -= t1.rows;
            if (rem < t2.rows) {
                base = t2.weight; stride = t2.stride; out = t2.output; local = rem;
            } else {
                rem -= t2.rows;
                if (rem < t3.rows) {
                    base = t3.weight; stride = t3.stride; out = t3.output; local = rem;
                }
            }
        }
    }
    if (!out)
        return;
    const float *w = base + size_t(local) * stride;
    float sum = 0;
#pragma unroll
    for (unsigned t = 0; t < Width / 64; ++t) {
        const unsigned i = lane + 64 * t;
        sum = __fmaf_rn(sx[i], w[i], sum);
    }
    sum = wave_sum(sum);
    if (!lane)
        out[local] = sum;
}

template <unsigned Rows, unsigned Tokens, unsigned Steps, bool Interleave = false>
hipError_t launch_f32(const quant::Binding &matrix, const float *input, float *output,
                      unsigned tokens, hipStream_t stream) {
    const auto &l = matrix.layout;
    if (l.rows % Rows || l.k % (Steps * 64)) {
        multiply<Type::f32><<<dim3(l.rows, tokens), 64, 0, stream>>>(
            matrix.payload, l.payload_stride, l.k, input, output);
    } else {
        const dim3 grid(l.rows / Rows, (tokens + Tokens - 1) / Tokens);
        blocked_f32<Rows, Tokens, Steps, Interleave><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const float *>(matrix.payload), l.payload_stride / sizeof(float),
            l.k, input, output, tokens);
    }
    return hipGetLastError();
}
} // namespace

hipError_t project(const quant::Binding &matrix, const float *input, float *output, unsigned tokens,
                   hipStream_t stream, Projection mode) {
    const auto &l = matrix.layout;
    const unsigned bytes = l.type == Type::f32 ? 4 : 2;
    if (!input || !output || !matrix.payload || !tokens || tokens > 4096 || !l.k || l.k > INT32_MAX ||
        !l.rows || l.rows > INT32_MAX || l.payload_stride < l.k * bytes || l.payload_stride % bytes ||
        reinterpret_cast<uintptr_t>(matrix.payload) % bytes)
        return hipErrorInvalidValue;
    auto launch = [&]<Type T>() {
        multiply<T><<<dim3(l.rows, tokens), 64, 0, stream>>>(matrix.payload, l.payload_stride, l.k,
                                                             input, output);
        return hipGetLastError();
    };
    switch (l.type) {
    case Type::bf16:
        return launch.template operator()<Type::bf16>();
    case Type::f16:
        if (l.k == 5120 && l.rows == 48 && l.payload_stride % 4 == 0 &&
            reinterpret_cast<uintptr_t>(matrix.payload) % 4 == 0 &&
            reinterpret_cast<uintptr_t>(input) % 8 == 0 && gdn_dot2_enabled()) {
            if (tokens >= 32)
                gdn_dot2<4><<<dim3(12, tokens), 64, 0, stream>>>(matrix.payload, l.payload_stride, input, output);
            else
                gdn_dot2<1><<<dim3(48, tokens), 64, 0, stream>>>(matrix.payload, l.payload_stride, input, output);
            return hipGetLastError();
        }
        return launch.template operator()<Type::f16>();
    case Type::f32:
        if (mode == Projection::blocked && tokens == 1)
            return launch_f32<1, 1, 8>(matrix, input, output, tokens, stream);
        if (mode == Projection::blocked && tokens >= 8)
            return launch_f32<4, 8, 2>(matrix, input, output, tokens, stream);
        // Explicit blocked projection modes keep their own schedule.
        if (mode == Projection::standard && tokens >= 4) {
            static const auto prefill = prefill_f32();
            if (prefill == PrefillF32::invalid)
                return hipErrorInvalidValue;
            if (prefill == PrefillF32::wave)
                return launch_f32<4, 4, 2, true>(matrix, input, output, tokens, stream);
        }
        return launch.template operator()<Type::f32>();
    default:
        return hipErrorInvalidValue;
    }
}

hipError_t project_shared_f32(const float *input, unsigned width,
                              const F32ProjectionTarget *targets, unsigned count,
                              hipStream_t stream) {
    if (!input || !targets || !count || count > shared_f32_max_targets)
        return hipErrorInvalidValue;
    if (width != shared_f32_width)
        return hipErrorNotSupported;
    SharedF32Target desc[shared_f32_max_targets]{};
    uint64_t total = 0;
    for (unsigned i = 0; i < count; ++i) {
        const quant::Binding *b = targets[i].matrix;
        if (!b || !targets[i].output)
            return hipErrorInvalidValue;
        const auto &l = b->layout;
        if (l.type != Type::f32 || l.k != width || !l.rows || l.rows > INT32_MAX || !b->payload ||
            l.payload_stride < l.k * 4 || l.payload_stride % 4 ||
            reinterpret_cast<uintptr_t>(b->payload) % 4)
            return hipErrorNotSupported;
        total += l.rows;
        if (total > INT32_MAX)
            return hipErrorNotSupported;
        desc[i] = {reinterpret_cast<const float *>(b->payload), l.payload_stride / sizeof(float),
                   unsigned(l.rows), targets[i].output};
    }
    const unsigned blocks = unsigned((total + 1) / 2);
    shared_f32_kernel<shared_f32_width><<<blocks, 128, 0, stream>>>(
        input, desc[0], desc[1], desc[2], desc[3]);
    return hipGetLastError();
}
} // namespace minfer
