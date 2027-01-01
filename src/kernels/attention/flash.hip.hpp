#pragma once

#include "kernels/attention/flash_common.hip.hpp"
#include "kernels/quant/activation.hip.hpp"

namespace minfer::attention {
namespace {
__device__ float dot(Q8 query, size_t q, Q8 key, size_t k, unsigned blocks) {
    float sum = 0;
    for (unsigned b = 0; b < blocks; ++b) {
        const auto a = reinterpret_cast<const Int8Block *>(query.data)[q + b];
        const auto w = reinterpret_cast<const Int8Block *>(key.data)[k + b];
        const float scale = quant::fp16(query.scales[q + b]) * quant::fp16(key.scales[k + b]);
        sum += quant::dot32(w, a) * scale;
    }
    return sum;
}

// Waves process disjoint tiles of the same head. Only their online softmax
// states cross wave boundaries, so no context-sized score buffer is needed.
// The running maximum rescales both the denominator and the weighted values.
template <unsigned Waves, bool Gated, unsigned MaxWidth = 256, bool Window = false,
          bool Packed = false, bool QuantOut = false>
__global__ void flash(Cache cache, Mask mask, Q8 query, const float *qg, unsigned position,
                      const unsigned *position_device, float *output, bool unit_score,
                      quant::Activations out_quant = {}) {
    static_assert(!QuantOut || (Waves == 1 && MaxWidth == 256 && !Window));
    const auto &s = cache.heads;
    constexpr unsigned parts = MaxWidth / 64;
    const unsigned t = blockIdx.y, h = blockIdx.x, lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const unsigned kv = h / (s.queries / s.kv_heads);
    const unsigned pos0 = position_device ? *position_device : position;
    const unsigned end = pos0 + t + 1;
    const unsigned complete = mask.flags ? end / mask.group : 0;
    const size_t row = size_t(t) * s.queries + h;
    static_assert(!Packed || (Waves == 1 && MaxWidth == 256 && !Window));
    const unsigned blocks = Packed ? 8 : s.width / 32;
    __shared__ float partial[Waves][MaxWidth];
    __shared__ float maxima[Waves], sums[Waves];
    float accum[parts] = {};
    float maximum = -INFINITY, denom = 0;
    const unsigned begin = Window && end > s.window ? end - s.window : 0;
    // Preserve wave assignment and reduction order relative to a full
    // causal attention with the expired prefix masked out.
    const unsigned tile = begin / (64 * Waves) * (64 * Waves);
    for (size_t start = tile + wave * 64; start < end; start += 64 * Waves) {
        const unsigned p = start + lane;
        bool visible = p >= begin && p < end;
        if (visible && mask.flags && p < complete * mask.group)
            visible = mask.flags[size_t(t) * mask.stride + p / mask.group] != 0;
        float score = -INFINITY;
        if (visible) {
            const unsigned key_row = Window ? p % cache.rows : p;
            const size_t k = (size_t(key_row) * s.kv_heads + kv) * blocks;
            score = dot(query, row * blocks, cache.key, k, blocks) * (unit_score ? 1.f : rsqrtf(float(s.width)));
        }
        float next = score;
        for (int m = 32; m; m /= 2)
            next = fmaxf(next, __shfl_xor(next, m, 64));
        if (next == -INFINITY)
            continue;
        next = fmaxf(maximum, next);
        const float rescale = expf(maximum - next);
        const float weight = visible ? expf(score - next) : 0.f;

        denom = denom * rescale + wave_sum(weight);
        maximum = next;
        for (unsigned j = 0; j < parts; ++j)
            accum[j] *= rescale;
        const unsigned limit = min(64u, end - unsigned(start));
        if constexpr (Packed) {
            // Four adjacent channels share a value scale. Issue the loads for
            // several positions together, retaining the causal accumulation order.
            constexpr unsigned batch = 16;
            for (unsigned base = 0; base < limit; base += batch) {
                char4 values[batch];
                float scales[batch];
#pragma unroll
                for (unsigned k = 0; k < batch; ++k) {
                    // Clamp the last tile to a committed position. Padded lanes
                    // have zero softmax weight and never contribute to the sum.
                    const unsigned j = min(base + k, limit - 1);
                    const size_t v = (start + j) * s.kv_heads + kv;
                    values[k] = reinterpret_cast<const char4 *>(cache.value.data)[v * 64 + lane];
                    scales[k] = quant::fp16(cache.value.scales[v * 8 + lane / 8]);
                }
#pragma unroll
                for (unsigned k = 0; k < batch; ++k) {
                    const float w = __shfl(weight, base + k, 64);
                    if (w == 0)
                        continue;
                    const auto data = values[k];
                    const float scale = scales[k];
                    accum[0] += w * (scale * data.x);
                    accum[1] += w * (scale * data.y);
                    accum[2] += w * (scale * data.z);
                    accum[3] += w * (scale * data.w);
                }
            }
        } else {
            for (unsigned j = 0; j < limit; ++j) {
                const float w = __shfl(weight, j, 64);
                if (w == 0)
                    continue;
                const unsigned pos = unsigned(start) + j;
                const unsigned value_row = Window ? pos % cache.rows : pos;
                const size_t base = (size_t(value_row) * s.kv_heads + kv) * s.width;
#pragma unroll
                for (unsigned part = 0; part < parts; ++part) {
                    const unsigned i = part * 64 + lane;
                    if (i < s.width) {
                        const float scale = quant::fp16(cache.value.scales[(base + i) / 32]);
                        accum[part] += w * (scale * cache.value.data[base + i]);
                    }
                }
            }
        }
    }
    if constexpr (Waves > 1) {
        if (lane == 0) {
            maxima[wave] = maximum;
            sums[wave] = denom;
        }
        for (unsigned part = 0; part < parts; ++part)
            partial[wave][part * 64 + lane] = accum[part];
        __syncthreads();
        // Each reducer owns one channel. Empty waves contribute zero.
        for (unsigned i = threadIdx.x; i < s.width; i += 64 * Waves) {
            float peak = maxima[0];
            for (unsigned j = 1; j < Waves; ++j)
                peak = fmaxf(peak, maxima[j]);
            if (peak == -INFINITY) {
                output[row * s.width + i] = 0;
                continue;
            }
            float numerator = 0, total = 0;
            for (unsigned j = 0; j < Waves; ++j) {
                const float scale = expf(maxima[j] - peak);
                numerator += scale * partial[j][i];
                total += scale * sums[j];
            }
            output[row * s.width + i] =
                apply_gate<Gated>(numerator / total, qg, row, s.width, i);
        }
        return;
    }
#pragma unroll
    for (unsigned part = 0; part < parts; ++part) {
        const unsigned i = Packed ? lane * 4 + part : part * 64 + lane;
        if (i < s.width) {
            const auto y = apply_gate<Gated>(denom ? accum[part] / denom : 0.f, qg, row, s.width, i);
            output[row * s.width + i] = y;
            if constexpr (QuantOut && !Packed)
                quant::quantize_value(y, out_quant, row * 256 + i);
            if constexpr (QuantOut && Packed)
                accum[part] = y;
        }
    }
    if constexpr (QuantOut && Packed) {
        // Eight adjacent lanes own one Q8 block, four contiguous values each.
        float peak = fmaxf(fmaxf(fabsf(accum[0]), fabsf(accum[1])),
                           fmaxf(fabsf(accum[2]), fabsf(accum[3])));
#pragma unroll
        for (int offset = 4; offset; offset /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, offset, 8));
        const float scale = peak / 127.f;
        if (!(lane % 8))
            out_quant.scales[row * 8 + lane / 8] = scale;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            out_quant.values[row * 256 + lane * 4 + j] = scale == 0 ? 0 : int8_t(roundf(accum[j] / scale));
    }
}
} // namespace
} // namespace minfer::attention
