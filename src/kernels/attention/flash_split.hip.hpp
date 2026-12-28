#pragma once

#include "kernels/attention/flash_common.hip.hpp"
#include "kernels/quant/activation.hip.hpp"

namespace minfer::attention {
namespace {
// Single-token tiled Flash split into Parts key-sequence waves. Parts=8
// preserves the original eight wave sequences and merge order bit-for-bit;
// larger Parts changes the online Softmax association and is opt-in.
template <unsigned Parts, bool Gated, bool BlockKey, bool BlockValue, bool Sparse = false,
          bool StageQK = false, bool Prefetch = false, bool Dense = false,
          unsigned MaxWidth = 256, bool Window = false, bool UnitScore = false>
__global__ __launch_bounds__(UnitScore ? 64 : Dense ? 256 : 512)
void flash_split_wave(Cache cache, Mask mask, Q8 query, unsigned position,
                      const unsigned *position_device, float *workspace, bool compact = false) {
    static_assert(!Prefetch || StageQK);
    static_assert(!Dense || (!Sparse && StageQK && BlockKey && BlockValue && Parts == 8));
    static_assert(MaxWidth == 256 || MaxWidth == 512);
    static_assert(!BlockKey || MaxWidth == 256);
    static_assert(!BlockValue || MaxWidth == 256);
    static_assert(!StageQK || MaxWidth == 256);
    const auto &s = cache.heads;
    constexpr unsigned width = MaxWidth, waves = Parts;
    constexpr unsigned blocks_per_head = width / 32;
    constexpr unsigned chunks = width / 256;
    const unsigned head = blockIdx.x / waves;
    const unsigned wave = blockIdx.x % waves;
    const unsigned lane = threadIdx.x % 64;
    const unsigned kv = head / (s.queries / s.kv_heads);
    const unsigned pos0 = position_device ? *position_device : position;
    const unsigned end = pos0 + 1;
    const unsigned begin = Window && end > s.window ? end - s.window : 0;
    const unsigned complete = mask.flags ? end / mask.group : 0;
    const size_t row = head;
    float accum[width / 64]{};
    float denom = 0, peak = -INFINITY;
    auto visible_at = [&](unsigned p) {
        if (Window && p < begin)
            return false;
        return p < end && (p >= complete * mask.group || mask.flags[p / mask.group] != 0);
    };
    auto score_at = [&](unsigned p, bool visible) __attribute__((always_inline)) {
        float score = 0;
        if (visible) {
            const unsigned key_row = Window ? p % cache.rows : p;
            const size_t key = (size_t(key_row) * s.kv_heads + kv) * blocks_per_head;
            constexpr unsigned unroll = (UnitScore || Dense) ? 8 : StageQK ? 4 : 2;
#pragma unroll unroll
            for (unsigned b = 0; b < blocks_per_head; ++b) {
                const size_t index = BlockKey ? key_block(kv, b, p, cache.rows) : key + b;
                const auto k = reinterpret_cast<const Int8Block *>(cache.key.data)[index];
                const float ks = quant::fp16(cache.key.scales[index]);
                const size_t q = row * blocks_per_head + b;
                const auto a = reinterpret_cast<const Int8Block *>(query.data)[q];
                score += quant::dot32(k, a) * (quant::fp16(query.scales[q]) * ks);
            }
        }
        if constexpr (UnitScore)
            return visible ? score : -INFINITY;
        else
            return visible ? score * (width == 256 ? (1.f / 16.f) : rsqrtf(float(width))) : -INFINITY;
    };
    auto consume = [&](unsigned start, bool visible, float v) __attribute__((always_inline)) {
        float next = v;
#pragma unroll
        for (int m = 32; m; m /= 2)
            next = fmaxf(next, __shfl_xor(next, m, 64));
        next = fmaxf(peak, next);
        const float rescale = expf(peak - next);
        const float weight = visible ? expf(v - next) : 0.f;
        denom = denom * rescale + wave_sum(weight);
        peak = next;
#pragma unroll
        for (unsigned i = 0; i < width / 64; ++i)
            accum[i] *= rescale;
        const unsigned limit = min(64u, end - start);
        // Skip the prefix excluded by the sliding window before reading V.
        // Anchor at its first key so even a ring shorter than 64 wraps at most once.
        const unsigned first = UnitScore && Window && begin > start ? begin - start : 0;
        const unsigned anchor = UnitScore && Window ? (start + first) % cache.rows : 0;
        auto physical = [&](unsigned offset) {
            if constexpr (UnitScore && Window) {
                const unsigned i = anchor + (offset - first);
                return i >= cache.rows ? i - cache.rows : i;
            }
            return Window ? (start + offset) % cache.rows : start + offset;
        };
        struct Payload { uint4 data; ushort4 scales; };
        auto load = [&](unsigned j) __attribute__((always_inline)) {
            const size_t group = value_group(start + j, s.kv_heads, kv);
            return Payload{reinterpret_cast<const uint4 *>(cache.value.data)[group * 64 + lane],
                           reinterpret_cast<const ushort4 *>(cache.value.scales)[group * 8 + lane / 8]};
        };
        auto add_values = [&]<unsigned N>(unsigned j, Payload buffered = {}) __attribute__((always_inline)) {
            if constexpr (!BlockValue && width > 256) {
                // Wider token-major heads keep the same per-channel key order;
                // each lane covers one char4 in each 256-channel chunk.
                char4 values[chunks][N];
                float scales[chunks][N];
#pragma unroll
                for (unsigned u = 0; u < N; ++u) {
                    const unsigned pos = physical(j + u);
                    const size_t row_base = (size_t(pos) * s.kv_heads + kv) * width;
#pragma unroll
                    for (unsigned c = 0; c < chunks; ++c) {
                        const size_t base = row_base + c * 256 + lane * 4;
                        values[c][u] = reinterpret_cast<const char4 *>(cache.value.data)[base / 4];
                        scales[c][u] = quant::fp16(cache.value.scales[base / 32]);
                    }
                }
#pragma unroll
                for (unsigned u = 0; u < N; ++u) {
                    const float w = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(weight), j + u));
                    if (Dense || w != 0) {
#pragma unroll
                        for (unsigned c = 0; c < chunks; ++c) {
                            const auto bytes = values[c][u];
                            const float scale = scales[c][u];
                            accum[c * 4 + 0] += w * (scale * bytes.x);
                            accum[c * 4 + 1] += w * (scale * bytes.y);
                            accum[c * 4 + 2] += w * (scale * bytes.z);
                            accum[c * 4 + 3] += w * (scale * bytes.w);
                        }
                    }
                }
                return;
            }
            char4 values[N];
            float scales[N];
            if constexpr (BlockValue) {
                if constexpr (N == 4) {
                    struct Four { char4 row[4]; };
                    const auto data = Prefetch ? buffered : load(j);
                    const auto rows = __builtin_bit_cast(Four, data.data);
                    const auto d = data.scales;
#pragma unroll
                    for (unsigned u = 0; u < 4; ++u)
                        values[u] = rows.row[u];
                    scales[0] = quant::fp16(d.x);
                    scales[1] = quant::fp16(d.y);
                    scales[2] = quant::fp16(d.z);
                    scales[3] = quant::fp16(d.w);
                } else {
                    const size_t group = value_group(start + j, s.kv_heads, kv);
                    const size_t vec = group * 64 + lane, scale = group * 8 + lane / 8;
                    values[0] = reinterpret_cast<const char4 *>(cache.value.data)[vec * 4 + j % 4];
                    scales[0] = quant::fp16(cache.value.scales[scale * 4 + j % 4]);
                }
            } else {
#pragma unroll
                for (unsigned u = 0; u < N; ++u) {
                    const unsigned pos = physical(j + u);
                    const size_t base = (size_t(pos) * s.kv_heads + kv) * width + lane * 4;
                    values[u] = reinterpret_cast<const char4 *>(cache.value.data)[base / 4];
                    scales[u] = quant::fp16(cache.value.scales[base / 32]);
                }
            }
#pragma unroll
            for (unsigned u = 0; u < N; ++u) {
                const auto bytes = values[u];
                const float scale = scales[u];
                const float v[] = {scale * bytes.x, scale * bytes.y, scale * bytes.z, scale * bytes.w};
                const float w = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(weight), j + u));
                if (Dense || w != 0) {
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i)
                        accum[i] += w * v[i];
                }
            }
        };
        unsigned j = first;
        if constexpr (Sparse) {
            auto groups = __ballot(visible && lane % 4 == 0 && lane + 4 <= limit);
            if constexpr (Prefetch) {
                if (groups) {
                    unsigned offset = __ffsll(groups) - 1;
                    auto current = load(offset);
                    // Issue the next visible load before consuming the current
                    // group. Keep the original order, including the scalar tail.
                    groups &= groups - 1;
                    while (groups) {
                        const unsigned next_offset = __ffsll(groups) - 1;
                        const auto ahead = load(next_offset);
                        add_values.template operator()<4>(offset, current);
                        current = ahead;
                        offset = next_offset;
                        groups &= groups - 1;
                    }
                    add_values.template operator()<4>(offset, current);
                }
            } else {
                while (groups) {
                    const unsigned offset = __ffsll(groups) - 1;
                    add_values.template operator()<4>(offset);
                    groups &= groups - 1;
                }
            }
            j = limit & ~3u;
        } else {
            // A complete dense tile has 16 packed V loads. Expose them together
            // while keeping the original lane order and a bounded tail.
            if constexpr (Dense) {
                if (limit == 64) {
#pragma unroll
                    for (unsigned k = 0; k < 64; k += 4)
                        add_values.template operator()<4>(k);
                    return;
                }
            }
            if constexpr (UnitScore) {
                // One wave per block leaves room for longer V prefetches.
                // Preserve the key order, including the four-key and scalar tails.
                constexpr unsigned span = width == 512 ? 16 : 8;
                for (; j + span <= limit; j += span)
                    add_values.template operator()<span>(j);
            }
            for (; j + 4 <= limit; j += 4)
                add_values.template operator()<4>(j);
        }
        for (; j < limit; ++j)
            add_values.template operator()<1>(j);
    };
    if constexpr (Dense) {
        // Four waves score consecutive tiles into LDS. Only wave zero updates
        // the online softmax and V, in the same order across every refill.
        constexpr unsigned span = 32, step = 64 * waves;
        __shared__ float scores[span][64];
        const unsigned worker = threadIdx.x / 64;
        for (unsigned base = wave * 64; base < end; base += span * step) {
            const unsigned count = min(span, (end - base + step - 1) / step);
            for (unsigned i = worker; i < count; i += blockDim.x / 64) {
                const unsigned p = base + i * step + lane;
                scores[i][lane] = score_at(p, p < end);
            }
            __syncthreads();
            if (!worker) {
                for (unsigned i = 0; i < count; ++i) {
                    const unsigned start = base + i * step;
                    consume(start, start + lane < end, scores[i][lane]);
                }
            }
            if (base + span * step < end)
                __syncthreads();
        }
        if (worker)
            return;
    } else if constexpr (StageQK) {
        // One block per original wave sequence. Workers only produce QK scores.
        // Wave zero consumes tiles in order, including across LDS refills, so
        // the online softmax, V accumulation and final merge stay bitwise stable.
        static_assert(Parts == 8 && BlockKey && BlockValue && Sparse);
        constexpr unsigned span = 32, step = 64 * waves;
        __shared__ float scores[span][64];
        __shared__ unsigned long long active[span];
        const unsigned worker = threadIdx.x / 64;
        auto replay = [&](unsigned total, auto address) __attribute__((always_inline)) {
            for (unsigned base = 0; base < total; base += span) {
                const unsigned count = min(span, total - base);
                for (unsigned tile = worker; tile < count; tile += blockDim.x / 64) {
                    const unsigned p = address(base + tile) + lane;
                    const bool visible = visible_at(p);
                    const auto bits = __ballot(visible);
                    if (!lane)
                        active[tile] = bits;
                    scores[tile][lane] = score_at(p, visible);
                }
                __syncthreads();
                if (!worker) {
                    for (unsigned tile = 0; tile < count; ++tile) {
                        const auto bits = active[tile];
                        if (bits)
                            consume(address(base + tile), (bits >> lane) & 1, scores[tile][lane]);
                    }
                }
                if (base + span < total)
                    __syncthreads();
            }
        };
        const unsigned first = wave * 64;
        const unsigned tiles = end > first ? (end - first + step - 1) / step : 0;
        if (!compact || end <= 32768) {
            replay(tiles, [&](unsigned i) { return first + i * step; });
        } else {
            // Compact only addresses, preserving partitions, lanes and softmax order.
            constexpr unsigned window = 256;
            __shared__ unsigned starts[window], selected;
            for (unsigned base = 0; base < tiles; base += window) {
                if (!worker) {
                    unsigned count = 0;
                    for (unsigned i = base; i < min(tiles, base + window); i += 64) {
                        const unsigned start = first + (i + lane) * step;
                        // Include partial tiles unconditionally. Do not read past
                        // the complete groups or assume an aligned mask pointer.
                        bool live = start < end;
                        if (start + 64 <= end) {
                            uint4 bytes;
                            __builtin_memcpy(&bytes, mask.flags + start / 4, sizeof(bytes));
                            live = (bytes.x | bytes.y | bytes.z | bytes.w) != 0;
                        }
                        const auto bits = __ballot(live);
                        if (live)
                            starts[count + __popcll(bits & ((1ULL << lane) - 1))] = start;
                        count += __popcll(bits);
                    }
                    if (!lane)
                        selected = count;
                }
                __syncthreads();
                replay(selected, [&](unsigned i) { return starts[i]; });
                if (base + window < tiles)
                    __syncthreads();
            }
        }
        if (worker)
            return;
    } else {
        const unsigned tile = Window ? begin / (64 * waves) * (64 * waves) : 0;
        for (unsigned start = tile + wave * 64; start < end; start += 64 * waves) {
            const unsigned p = start + lane;
            const bool visible = visible_at(p);
            if (__any(visible))
                consume(start, visible, score_at(p, visible));
        }
    }
    const size_t partials = size_t(s.queries) * waves * width;
    const size_t stats = partials + size_t(head) * waves;
    if constexpr (width == 256) {
        const size_t partial = (size_t(head) * waves + wave) * width + lane * 4;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            workspace[partial + i] = accum[i];
    } else {
#pragma unroll
        for (unsigned c = 0; c < chunks; ++c) {
            const size_t partial = (size_t(head) * waves + wave) * width + c * 256 + lane * 4;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                workspace[partial + i] = accum[c * 4 + i];
        }
    }
    if (!lane) {
        workspace[stats + wave] = peak;
        workspace[stats + size_t(s.queries) * waves + wave] = denom;
    }
}

template <unsigned Parts, bool Gated, bool QuantOut, unsigned MaxWidth = 256>
__global__ __launch_bounds__(256) void flash_split_merge(const Cache cache, const float *qg,
                                                         float *output, const float *workspace,
                                                         quant::Activations out_quant) {
    static_assert(!QuantOut || MaxWidth == 256);
    const auto &s = cache.heads;
    constexpr unsigned width = MaxWidth, waves = Parts;
    const unsigned head = blockIdx.x;
    const size_t row = head;
    const size_t partials = size_t(s.queries) * waves * width;
    const float *partial = workspace + size_t(head) * waves * width;
    const float *maxima = workspace + partials + size_t(head) * waves;
    const float *sums = workspace + partials + size_t(s.queries) * waves + size_t(head) * waves;
    float maximum = maxima[0];
    for (unsigned j = 1; j < waves; ++j)
        maximum = fmaxf(maximum, maxima[j]);
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        float numerator = 0, total = 0;
        for (unsigned j = 0; j < waves; ++j) {
            const float factor = expf(maxima[j] - maximum);
            numerator += factor * partial[j * width + i];
            total += factor * sums[j];
        }
        const float value = apply_gate<Gated>(numerator / total, qg, row, width, i);
        if constexpr (QuantOut)
            quant::quantize_value(value, out_quant, size_t(head) * width + i);
        else
            output[row * width + i] = value;
    }
}
} // namespace
} // namespace minfer::attention
