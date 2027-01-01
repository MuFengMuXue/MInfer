#include "kernels/norm/norm.hpp"
#include "kernels/quant/activation.hip.hpp"
#include "kernels/common/reduction.hip.hpp"
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <string_view>

namespace minfer {
namespace {
__global__ void scale_kernel(float *values, unsigned count, float factor, const float *device_factor) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] *= device_factor ? *device_factor : factor;
}

template<bool Scaled, bool Weighted = true>
__global__ void normalize(Groups s, const float *input, const float *weight, float *output, float scale) {
    const unsigned base = blockIdx.x * s.width;
    const unsigned group = blockIdx.x % s.count;
    float squares = 0;
    for (unsigned i = threadIdx.x; i < s.width; i += 64) {
        const float value = input[base + i];
        squares += value * value;
    }
    const float inv = rsqrtf(wave_sum(squares) / s.width + s.epsilon);
    for (unsigned i = threadIdx.x; i < s.width; i += 64) {
        float value = input[base + i] * inv;
        if constexpr (Scaled)
            value *= scale;
        output[base + i] = Weighted ? value * weight[group * s.width + i] : value;
    }
}

// Vectorized decode norm. The first wave replays normalize's strided
// chain and wave reduction in the original order. Widths above 4096 use
// fewer than width / 4 threads and loop over float4 vectors.
template <unsigned width, bool Scaled = false, unsigned threads = width / 4>
__global__ __launch_bounds__(threads)
void normalize_decode(const float *input, const float *weight, float *output, float epsilon,
                      float scale = 1.f) {
    static_assert(width % 256 == 0 && width <= 8192);
    static_assert(threads >= 64 && threads <= 1024 && threads % 64 == 0);
    constexpr unsigned vectors = width / 4;
    constexpr unsigned per_thread = (vectors + threads - 1) / threads;
    __shared__ float values[width];
    __shared__ float inverse;
    const unsigned tid = threadIdx.x;
    const unsigned base = blockIdx.x * width;
    float4 v[per_thread];
#pragma unroll
    for (unsigned j = 0; j < per_thread; ++j) {
        const unsigned i = tid + j * threads;
        if (i < vectors) {
            v[j] = reinterpret_cast<const float4 *>(input + base)[i];
            reinterpret_cast<float4 *>(values)[i] = v[j];
        }
    }
    __syncthreads();
    if (tid < 64) {
        float squares = 0;
#pragma unroll
        for (unsigned j = 0; j < width / 64; ++j) {
            const float value = values[tid + j * 64];
            squares = fmaf(value, value, squares);
        }
        const float inv = rsqrtf(wave_sum(squares) / width + epsilon);
        if (!tid)
            inverse = inv;
    }
    __syncthreads();
    auto apply = [&](float value, float weight) {
        value *= inverse;
        if constexpr (Scaled)
            value *= scale;
        return value * weight;
    };
#pragma unroll
    for (unsigned j = 0; j < per_thread; ++j) {
        const unsigned i = tid + j * threads;
        if (i < vectors) {
            const float4 w = reinterpret_cast<const float4 *>(weight + base)[i];
            const float4 y{apply(v[j].x, w.x), apply(v[j].y, w.y),
                           apply(v[j].z, w.z), apply(v[j].w, w.w)};
            reinterpret_cast<float4 *>(output + base)[i] = y;
        }
    }
}

// Prefill path for a single 5120-wide group. Load the row once through
// shared memory, preserve normalize's lane reduction order, then write the
// scaled weight product with coalesced float4 stores.
template <unsigned width, unsigned threads>
__global__ __launch_bounds__(threads)
void normalize_prefill(const float *input, const float *weight, float *output, float epsilon) {
    static_assert(width % 256 == 0 && threads >= 64 && threads <= 1024 && threads % 64 == 0);
    constexpr unsigned vectors = width / 4;
    constexpr unsigned per_thread = (vectors + threads - 1) / threads;
    __shared__ float values[width];
    __shared__ float inverse;
    const unsigned tid = threadIdx.x;
    const unsigned base = blockIdx.x * width;
    float4 v[per_thread];
#pragma unroll
    for (unsigned j = 0; j < per_thread; ++j) {
        const unsigned i = tid + j * threads;
        if (i < vectors) {
            v[j] = reinterpret_cast<const float4 *>(input + base)[i];
            reinterpret_cast<float4 *>(values)[i] = v[j];
        }
    }
    __syncthreads();
    if (tid < 64) {
        float squares = 0;
#pragma unroll
        for (unsigned j = 0; j < width / 64; ++j) {
            const float value = values[tid + j * 64];
            squares = fmaf(value, value, squares);
        }
        const float inv = rsqrtf(wave_sum(squares) / width + epsilon);
        if (!tid)
            inverse = inv;
    }
    __syncthreads();
    const float inv = inverse;
#pragma unroll
    for (unsigned j = 0; j < per_thread; ++j) {
        const unsigned i = tid + j * threads;
        if (i < vectors) {
            const float4 w = reinterpret_cast<const float4 *>(weight)[i];
            const float4 y{v[j].x * inv * w.x, v[j].y * inv * w.y,
                           v[j].z * inv * w.z, v[j].w * inv * w.w};
            reinterpret_cast<float4 *>(output + base)[i] = y;
        }
    }
}

// Preserve normalize's lane order. Each lane retains its strided input
// until the wave has the inverse RMS, then emits both output formats.
template <unsigned Width>
__global__ __launch_bounds__(64, 2)
void normalize_quantized(Groups s, const float *input, const float *weight,
                         float *output, quant::Activations x) {
    static_assert(Width % 64 == 0);
    const unsigned base = blockIdx.x * Width + threadIdx.x;
    const unsigned affine = (blockIdx.x % s.count) * Width + threadIdx.x;
    float values[Width / 64];
    float squares = 0;
#pragma unroll
    for (unsigned j = 0; j < Width / 64; ++j) {
        const float v = input[base + j * 64];
        values[j] = v;
        // The unrolled loop can otherwise round the second square first.
        // Match the sequential FMA chain in normalize, starting at lane + 0.
        squares = fmaf(v, v, squares);
    }
    const float inv = rsqrtf(wave_sum(squares) / s.width + s.epsilon);
#pragma unroll
    for (unsigned j = 0; j < Width / 64; ++j) {
        const unsigned i = base + j * 64;
        const float v = values[j] * inv * weight[affine + j * 64];
        output[i] = v;
        quant::quantize_value(v, x, i);
    }
}

// Same lane order and FMA chain as normalize_quantized, but writes the
// quantized values in the grouped [K/128][token][128] layout consumed by
// repacked GEMM while keeping the FP32 normalized output for collapse.
template <unsigned Width, bool WriteNorm = true>
__global__ __launch_bounds__(64, 2)
void normalize_grouped(Groups s, unsigned tokens, const float *input, const float *weight,
                       float *output, quant::Activations x, float *inv_out) {
    static_assert(Width % 128 == 0);
    const unsigned lane = threadIdx.x;
    const unsigned group = blockIdx.x % s.count;
    const unsigned token = blockIdx.x / s.count;
    const unsigned base = blockIdx.x * Width + lane;
    const unsigned affine = group * Width + lane;
    float values[Width / 64];
    float squares = 0;
#pragma unroll
    for (unsigned j = 0; j < Width / 64; ++j) {
        const float v = input[base + j * 64];
        values[j] = v;
        squares = fmaf(v, v, squares);
    }
    const float inv = rsqrtf(wave_sum(squares) / s.width + s.epsilon);
    if (inv_out && lane == 0)
        inv_out[blockIdx.x] = inv;
    const unsigned half = lane & ~31u;
    const unsigned sub = lane & 31u;
#pragma unroll
    for (unsigned j = 0; j < Width / 64; ++j) {
        const float v = values[j] * inv * weight[affine + j * 64];
        if constexpr (WriteNorm)
            output[base + j * 64] = v;
        const unsigned k0 = group * Width + j * 64 + half;
        const size_t gi = (size_t(k0 / 128) * tokens + token) * 128 + (k0 % 128) + sub;
        quant::quantize_value(v, x, gi);
    }
}

} // namespace
hipError_t scale_values(float *values, unsigned count, float factor, const float *device_factor,
                        hipStream_t stream) {
    if (!values || !count)
        return hipErrorInvalidValue;
    scale_kernel<<<1 + (count - 1) / 256, 256, 0, stream>>>(values, count, factor, device_factor);
    return hipGetLastError();
}

namespace {
bool use_multiwave(unsigned tokens, const float *input, const float *weight, float *output) {
    static const bool multiwave_enabled = [] {
        const char *e = std::getenv("MINFER_NORM_MULTIWAVE");
        return !e || std::string_view(e) != "0";
    }();
    const bool aligned = (reinterpret_cast<uintptr_t>(input) |
                          reinterpret_cast<uintptr_t>(weight) |
                          reinterpret_cast<uintptr_t>(output)) % alignof(float4) == 0;
    return multiwave_enabled && tokens == 1 && aligned;
}
} // namespace

hipError_t scaled_rms_norm(Groups s, unsigned tokens, const float *input, float scale,
                           const float *weight, float *output, hipStream_t stream) {
    if (!s.valid(tokens) || !input || !weight || !output || !std::isfinite(scale))
        return hipErrorInvalidValue;
    if (s.width == 2816 && use_multiwave(tokens, input, weight, output))
        normalize_decode<2816, true><<<s.count, 704, 0, stream>>>(input, weight, output, s.epsilon, scale);
    else
        normalize<true><<<tokens * s.count, 64, 0, stream>>>(s, input, weight, output, scale);
    return hipGetLastError();
}

hipError_t unit_rms_norm(Groups s, unsigned tokens, float *values, hipStream_t stream) {
    if (!s.valid(tokens) || !values)
        return hipErrorInvalidValue;
    normalize<false, false><<<tokens * s.count, 64, 0, stream>>>(s, values, nullptr, values, 1.f);
    return hipGetLastError();
}

hipError_t rms_norm(Groups s, unsigned tokens, const float *input, const float *weight, float *output,
                    hipStream_t stream) {
    if (!s.valid(tokens) || !input || !weight || !output)
        return hipErrorInvalidValue;
    const bool aligned = (reinterpret_cast<uintptr_t>(input) |
                          reinterpret_cast<uintptr_t>(weight) |
                          reinterpret_cast<uintptr_t>(output)) % alignof(float4) == 0;
    if (aligned && tokens > 1 && s.count == 1 && s.width == 5120) {
        static const bool enabled = [] {
            const char *e = std::getenv("MINFER_NORM_PREFILL");
            return !e || std::string_view(e) != "0";
        }();
        if (enabled) {
            normalize_prefill<5120, 1024><<<tokens, 1024, 0, stream>>>(
                input, weight, output, s.epsilon);
            return hipGetLastError();
        }
    }
    const bool multiwave = use_multiwave(tokens, input, weight, output);
    if (multiwave && s.width == 2048)
        normalize_decode<2048><<<s.count, 512, 0, stream>>>(input, weight, output, s.epsilon);
    else if (multiwave && s.width == 2816)
        normalize_decode<2816><<<s.count, 704, 0, stream>>>(input, weight, output, s.epsilon);
    else if (multiwave && s.width == 4096)
        normalize_decode<4096><<<s.count, 1024, 0, stream>>>(input, weight, output, s.epsilon);
    else if (multiwave && s.width == 5120)
        normalize_decode<5120, false, 1024><<<s.count, 1024, 0, stream>>>(
            input, weight, output, s.epsilon);
    else
        normalize<false><<<tokens * s.count, 64, 0, stream>>>(s, input, weight, output, 1.f);
    return hipGetLastError();
}

hipError_t rms_norm_quantize(Groups s, unsigned tokens, const float *input, const float *weight,
                             float *output, quant::Activations x, hipStream_t stream, bool fuse) {
    if (!s.valid(tokens) || !input || !weight || !output || !x.values || !x.scales ||
        s.channels() % 32)
        return hipErrorInvalidValue;
    if (fuse && tokens > 1 && s.width == 2048) {
        normalize_quantized<2048><<<tokens * s.count, 64, 0, stream>>>(s, input, weight, output, x);
        return hipGetLastError();
    }
    const auto status = rms_norm(s, tokens, input, weight, output, stream);
    if (status != hipSuccess)
        return status;
    return quant::quantize(output, x, tokens, s.channels(), stream);
}


bool rms_norm_grouped_supported(Groups s, unsigned tokens) {
    return s.valid(tokens) && s.width == 2048 && s.channels() % 128 == 0;
}

hipError_t rms_norm_grouped(Groups s, unsigned tokens, const float *input,
                            const float *weight, float *output, quant::Activations x,
                            hipStream_t stream, float *inv_out) {
    if (!rms_norm_grouped_supported(s, tokens) || !input || !weight || !(output || inv_out) ||
        !x.values || !x.scales)
        return hipErrorInvalidValue;
    if (output)
        normalize_grouped<2048, true><<<tokens * s.count, 64, 0, stream>>>(
            s, tokens, input, weight, output, x, inv_out);
    else
        normalize_grouped<2048, false><<<tokens * s.count, 64, 0, stream>>>(
            s, tokens, input, weight, output, x, inv_out);
    return hipGetLastError();
}
} // namespace minfer
