#pragma once

#include "kernels/attention/flash_common.hip.hpp"
#include "kernels/quant/activation.hip.hpp"
#include <type_traits>

namespace minfer::attention {
namespace {
// A wave visits the same 64-key tiles as flash<8>. Group adjacent heads
// of one KV head so the expensive V conversion feeds several queries.
// Parts == 0 merges eight waves in LDS. Split decode launches one wave
// per block and leaves gating and output quantization to flash_split_merge.
template <unsigned Heads, bool Gated, bool BlockKey = false, bool BlockValue = false,
          bool Sparse = false, bool QuantOut = false, unsigned Parts = 0, bool Indexed = false,
          bool Compact = false, bool Dense = false, bool PairRows = false,
          unsigned MaxWidth = 256, bool Window = false, bool UnitScore = false,
          bool PrefetchV = false>
__global__ __launch_bounds__(MaxWidth == 512 ? 512 : 1024)
void flash_grouped(Cache cache, Mask mask, Q8 query, const float *qg, unsigned position,
                   const unsigned *position_device, float *output, quant::Activations out_quant,
                   unsigned tokens) {
    const auto &s = cache.heads;
    constexpr unsigned width = MaxWidth, waves = Parts ? Parts : 8;
    constexpr unsigned blocks_per_head = width / 32;
    constexpr unsigned chunks = (width + 255) / 256;
    static_assert(!Compact || (Sparse && !Parts && Heads == 4));
    static_assert(!Indexed || (Parts && BlockValue && !Sparse));
    static_assert(!Parts || (!QuantOut && !Sparse));
    static_assert(Heads == 1 || Heads == 2 || Heads == 4 || Heads == 6 || Heads == 8 || Heads == 16);
    static_assert(!Dense || (!Sparse && !Parts && (Heads == 4 || Heads == 6) && BlockKey && BlockValue));
    static_assert(!PairRows || (Dense && QuantOut));
    static_assert(width == 128 || width == 256 || width == 512);
    static_assert(!QuantOut || width == 256);
    static_assert(!Parts || width == 256);
    static_assert(!Window || (!BlockKey && !BlockValue && !Indexed && !PairRows));
    constexpr unsigned query_rows = PairRows ? 2 : 1, queries = Heads * query_rows;
    using BlockIndex = std::conditional_t<PairRows, unsigned, size_t>;
    // Keep the 512-wide accumulators in registers by carrying uniform
    // statistics in SGPRs and limiting the live QK blocks to one.
    constexpr bool scalar_stats = width == 512 || Dense ||
                                  (Sparse && Heads == 4 && QuantOut && Gated && BlockKey && BlockValue);
    static_assert(!PrefetchV || Sparse);
    constexpr bool prefetched_q8 = PrefetchV && QuantOut && Gated && BlockKey && BlockValue;
    // Unit-score SWA can broadcast a wave-uniform key index via readlane.
    constexpr bool tiled = Parts || Heads != 2 || UnitScore;
    // Start the longest causal rows first to shorten the grid tail.
    // In a pair, t is the later row. Even alignment puts both causal ends
    // in the same 64-key tile, so every visited tile has a key for both.
    const unsigned t = tiled ? (gridDim.y - blockIdx.y) * query_rows - 1 : blockIdx.y;
    const unsigned head = (Parts ? blockIdx.x / waves : blockIdx.x) * Heads;
    const unsigned kv = head / (s.queries / s.kv_heads);
    const unsigned lane = threadIdx.x % 64;
    const unsigned local_wave = tiled ? __builtin_amdgcn_readfirstlane(threadIdx.x / 64)
                                      : threadIdx.x / 64;
    const unsigned wave = Parts ? blockIdx.x % waves : local_wave;
    const unsigned pos0 = position_device ? *position_device : position;
    const unsigned physical_end = pos0 + t + 1;
    const unsigned end = Indexed ? mask.selected * 4 + physical_end % 4 : physical_end;
    const unsigned begin = Window && end > s.window ? end - s.window : 0;
    const unsigned complete = mask.flags ? end / mask.group : 0;
    const size_t row = size_t(t) * s.queries + head;
    auto query_row = [&](unsigned h) {
        if constexpr (PairRows)
            return row + h % Heads - (h / Heads) * s.queries;
        return row + h;
    };
    float accum[queries][width / 64]{}, denom[queries]{}, peak[queries];
#pragma unroll
    for (unsigned h = 0; h < queries; ++h)
        peak[h] = -INFINITY;

    auto consume = [&](unsigned start) __attribute__((always_inline)) {
        const unsigned logical = start + lane;
        bool visible = logical < end && (!Window || logical >= begin);
        unsigned p = logical;
        if constexpr (Indexed) {
            // A partial last group is always visible and is not in the list.
            if (visible)
                p = (logical / 4 < mask.selected ? mask.ids[logical / 4] : physical_end / 4)
                    * 4 + logical % 4;
        }
        if constexpr (Compact) {
            if (visible && p < complete * 4)
                visible = mask.flags[size_t(t) * mask.stride + p / 4] != 0;
        } else if (!PairRows && !Indexed && visible && mask.flags && p < complete * mask.group) {
            visible = mask.flags[size_t(t) * mask.stride + p / mask.group] != 0;
        }
        if (!PairRows && !__any(visible))
            return;
        float score[queries]{};
        if (visible) {
            const unsigned key_row = Window ? p % cache.rows : p;
            const size_t key = (size_t(key_row) * s.kv_heads + kv) * blocks_per_head;
            // Limit live QK blocks when multiple queries share a wave.
#pragma clang loop unroll_count(scalar_stats ? 1 : 2)
            for (unsigned b = 0; b < blocks_per_head; ++b) {
                const BlockIndex index = BlockKey ? key_block(kv, b, p, cache.rows) : key + b;
                const auto k = reinterpret_cast<const Int8Block *>(cache.key.data)[index];
                const float ks = quant::fp16(cache.key.scales[index]);
#pragma unroll
                for (unsigned h = 0; h < queries; ++h) {
                    const size_t q = query_row(h) * blocks_per_head + b;
                    const auto a = reinterpret_cast<const Int8Block *>(query.data)[q];
                    score[h] += quant::dot32(k, a) * (quant::fp16(query.scales[q]) * ks);
                }
            }
        }
        float weights[queries];
#pragma unroll
        for (unsigned h = 0; h < queries; ++h) {
            const bool live = PairRows ? logical < end - h / Heads : visible;
            const float scaled = UnitScore
                ? score[h]
                : score[h] * (width == 256 ? (1.f / 16.f) : rsqrtf(float(width)));
            const float v = live ? scaled : -INFINITY;
            float next = v;
            if constexpr (PairRows || Compact || prefetched_q8) {
                // Match the lane exchanges of wave_sum without extra bpermutes.
                next = fmaxf(next, __shfl_xor(next, 32, 64));
                next = fmaxf(next, __int_as_float(__builtin_amdgcn_ds_swizzle(
                                       __float_as_int(next), 0x401f)));
                next = fmaxf(next, dpp_source<0x128>(next));
                next = fmaxf(next, dpp_source<0x124>(next));
                next = fmaxf(next, dpp_source<0x4e>(next));
                next = fmaxf(next, dpp_source<0xb1>(next));
            } else {
#pragma unroll
                for (int m = 32; m; m /= 2)
                    next = fmaxf(next, __shfl_xor(next, m, 64));
            }
            next = fmaxf(peak[h], next);
            const float rescale = expf(peak[h] - next);
            weights[h] = live ? expf(v - next) : 0.f;
            if constexpr (PairRows) {
                // Only lane zero's denominator survives the broadcast below.
                float sum[1]{weights[h]};
                wave_sum_first(sum);
                denom[h] = denom[h] * rescale + sum[0];
            } else {
                denom[h] = denom[h] * rescale + wave_sum(weights[h]);
            }
            peak[h] = next;
            if constexpr (scalar_stats) {
                // XOR reductions give every lane the same maximum and sum.
                // Carry these across tiles as wave-uniform scalars.
                peak[h] = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(peak[h])));
                denom[h] = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(denom[h])));
            }
#pragma unroll
            for (unsigned i = 0; i < width / 64; ++i)
                accum[h][i] *= rescale;
        }
        const unsigned limit = min(64u, end - start);
        auto add_values = [&]<unsigned N>(unsigned j) __attribute__((always_inline)) {
            if constexpr (!BlockValue && width > 256) {
                static_assert(tiled);
                char4 values[chunks][N];
                float scales[chunks][N];
#pragma unroll
                for (unsigned u = 0; u < N; ++u) {
                    const unsigned pos = Window ? (start + j + u) % cache.rows : start + j + u;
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
#pragma unroll
                    for (unsigned c = 0; c < chunks; ++c) {
                        const auto bytes = values[c][u];
                        const float scale = scales[c][u];
                        const float v[] = {scale * bytes.x, scale * bytes.y, scale * bytes.z, scale * bytes.w};
#pragma unroll
                        for (unsigned h = 0; h < queries; ++h) {
                            const float w = __int_as_float(
                                __builtin_amdgcn_readlane(__float_as_int(weights[h]), j + u));
                            if (w != 0) {
#pragma unroll
                                for (unsigned i = 0; i < 4; ++i)
                                    accum[h][c * 4 + i] += w * v[i];
                            }
                        }
                    }
                }
                return;
            }
            if constexpr (!BlockValue && width == 128) {
                // Two adjacent channels per lane cover the 128-wide head with
                // aligned 16-bit value loads.
                uint16_t values[N];
                float scales[N];
#pragma unroll
                for (unsigned u = 0; u < N; ++u) {
                    const unsigned pos = Window ? (start + j + u) % cache.rows : start + j + u;
                    const size_t base = (size_t(pos) * s.kv_heads + kv) * width + lane * 2;
                    values[u] = *reinterpret_cast<const uint16_t *>(cache.value.data + base);
                    scales[u] = quant::fp16(cache.value.scales[base / 32]);
                }
#pragma unroll
                for (unsigned u = 0; u < N; ++u) {
                    const float scale = scales[u];
                    const float v0 = scale * float(int8_t(uint8_t(values[u])));
                    const float v1 = scale * float(int8_t(uint8_t(values[u] >> 8)));
#pragma unroll
                    for (unsigned h = 0; h < queries; ++h) {
                        const float w = tiled
                            ? __int_as_float(__builtin_amdgcn_readlane(
                                  __float_as_int(weights[h]), j + u))
                            : __shfl(weights[h], j + u, 64);
                        if (Dense || Compact || w != 0) {
                            accum[h][0] += w * v0;
                            accum[h][1] += w * v1;
                        }
                    }
                }
                return;
            }
            char4 values[N];
            float scales[N];
            if constexpr (BlockValue) {
                const unsigned source = Indexed ? __builtin_amdgcn_readlane(p, j) : start + j;
                const size_t group = value_group(source, s.kv_heads, kv);
                const BlockIndex vec = group * 64 + lane, scale = group * 8 + lane / 8;
                if constexpr (N == 4) {
                    struct Four { char4 row[4]; };
                    const auto packed = reinterpret_cast<const uint4 *>(cache.value.data)[vec];
                    const auto rows = __builtin_bit_cast(Four, packed);
                    const auto d = reinterpret_cast<const ushort4 *>(cache.value.scales)[scale];
#pragma unroll
                    for (unsigned u = 0; u < 4; ++u)
                        values[u] = rows.row[u];
                    scales[0] = quant::fp16(d.x);
                    scales[1] = quant::fp16(d.y);
                    scales[2] = quant::fp16(d.z);
                    scales[3] = quant::fp16(d.w);
                } else {
                    // Never read the unwritten suffix of the last group.
                    values[0] = reinterpret_cast<const char4 *>(cache.value.data)[vec * 4 + j % 4];
                    scales[0] = quant::fp16(cache.value.scales[scale * 4 + j % 4]);
                }
            } else {
#pragma unroll
                for (unsigned u = 0; u < N; ++u) {
                    const unsigned pos = Window ? (start + j + u) % cache.rows : start + j + u;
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
#pragma unroll
                for (unsigned h = 0; h < queries; ++h) {
                    // All lanes consume the same key. Broadcast its FP32
                    // probability without requantizing either operand.
                    const float w = tiled
                        ? __int_as_float(__builtin_amdgcn_readlane(__float_as_int(weights[h]), j + u))
                        : __shfl(weights[h], j + u, 64);
                    // Compact visits only visible groups and the causal tail.
                    // A zero softmax weight contributes zero for finite Q8 values.
                    if (Dense || Compact || w != 0) {
#pragma unroll
                        for (unsigned i = 0; i < 4; ++i)
                            accum[h][i] += w * v[i];
                    }
                }
            }
        };
        unsigned j = 0;
        if constexpr (Sparse) {
            // One bit per complete four-position group, consumed in the
            // original order. Leave the unfinished suffix to the scalar loop.
            auto groups = __ballot(visible && lane % 4 == 0 && lane + 4 <= limit);
            if constexpr (PrefetchV && BlockValue) {
                struct Payload { uint4 data; ushort4 scales; };
                auto load_values = [&](unsigned j) __attribute__((always_inline)) {
                    const unsigned source = Indexed ? __builtin_amdgcn_readlane(p, j) : start + j;
                    const size_t group = value_group(source, s.kv_heads, kv);
                    const BlockIndex vec = group * 64 + lane, scale = group * 8 + lane / 8;
                    return Payload{reinterpret_cast<const uint4 *>(cache.value.data)[vec],
                                   reinterpret_cast<const ushort4 *>(cache.value.scales)[scale]};
                };
                auto add_buffered = [&](unsigned j, const Payload &payload)
                                         __attribute__((always_inline)) {
                    struct Four { char4 row[4]; };
                    const auto rows = __builtin_bit_cast(Four, payload.data);
                    char4 values[4];
                    float scales[4];
#pragma unroll
                    for (unsigned u = 0; u < 4; ++u)
                        values[u] = rows.row[u];
                    scales[0] = quant::fp16(payload.scales.x);
                    scales[1] = quant::fp16(payload.scales.y);
                    scales[2] = quant::fp16(payload.scales.z);
                    scales[3] = quant::fp16(payload.scales.w);
#pragma unroll
                    for (unsigned u = 0; u < 4; ++u) {
                        const auto bytes = values[u];
                        const float scale = scales[u];
                        const float v[] = {scale * bytes.x, scale * bytes.y, scale * bytes.z,
                                           scale * bytes.w};
#pragma unroll
                        for (unsigned h = 0; h < queries; ++h) {
                            const float w = tiled
                                ? __int_as_float(__builtin_amdgcn_readlane(
                                      __float_as_int(weights[h]), j + u))
                                : __shfl(weights[h], j + u, 64);
                            // Only complete visible groups reach this loop. As in
                            // compact tiles, zero times a finite Q8 value adds zero.
                            if (Compact || prefetched_q8 || w != 0) {
#pragma unroll
                                for (unsigned i = 0; i < 4; ++i)
                                    accum[h][i] += w * v[i];
                            }
                        }
                    }
                };
                if (groups) {
                    unsigned offset = __ffsll(groups) - 1;
                    auto current = load_values(offset);
                    // Issue the next visible group before consuming the current
                    // one, preserving the original order and scalar tail.
                    groups &= groups - 1;
                    while (groups) {
                        const unsigned next_offset = __ffsll(groups) - 1;
                        const auto ahead = load_values(next_offset);
                        add_buffered(offset, current);
                        current = ahead;
                        offset = next_offset;
                        groups &= groups - 1;
                    }
                    add_buffered(offset, current);
                }
            } else {
                while (groups) {
                    const unsigned offset = __ffsll(groups) - 1;
                    add_values.template operator()<4>(offset);
                    groups &= groups - 1;
                }
            }
            j = limit & ~3u;
        } else if constexpr (tiled || (!BlockValue && !Sparse && UnitScore)) {
            // Keep two adjacent groups in flight without changing accumulation order.
            if constexpr (Dense && !PairRows) {
#pragma unroll 2
                for (; j + 4 <= limit; j += 4)
                    add_values.template operator()<4>(j);
            } else {
                for (; j + 4 <= limit; j += 4)
                    add_values.template operator()<4>(j);
            }
        }
        for (; j < limit; ++j)
            add_values.template operator()<1>(j);
    };

    constexpr unsigned step = 64 * waves;
    if constexpr (Compact) {
        // One lane checks the 16 group flags of one tile. Replay only live
        // tiles in the original wave order, keeping all 64 lane positions.
        const auto *flags = mask.flags + size_t(t) * mask.stride;
        for (unsigned base = wave * 64; base < end; base += 64 * step) {
            const unsigned start = base + lane * step;
            uint4 bytes{};
            if (start + 64 <= end)
                __builtin_memcpy(&bytes, flags + start / 4, sizeof(bytes));
            // The last partial tile may contain an unpooled suffix.
            auto live = __ballot((bytes.x | bytes.y | bytes.z | bytes.w) ||
                                 (start < end && start + 64 > end));
            while (live) {
                consume(base + (__ffsll(live) - 1) * step);
                live &= live - 1;
            }
        }
    } else {
        const unsigned tile = Window ? begin / (64 * waves) * (64 * waves) : 0;
        for (unsigned start = tile + wave * 64; start < end; start += step)
            consume(start);
    }

    if constexpr (Parts) {
        const size_t stats = size_t(s.queries) * waves * width;
#pragma unroll
        for (unsigned h = 0; h < Heads; ++h) {
            const size_t part = (row + h) * waves + wave;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                output[part * width + lane * 4 + i] = accum[h][i];
            if (!lane) {
                output[stats + part] = peak[h];
                output[stats + size_t(s.queries) * waves + part] = denom[h];
            }
        }
        return;
    }
    constexpr unsigned local_waves = 8;
    __shared__ float partial[2][local_waves][width];
    __shared__ float maxima[queries][local_waves], sums[queries][local_waves];
    // Rebuild the thread index from live wave/lane IDs to avoid spilling
    // threadIdx.x across the paired attention loop on gfx906.
    const unsigned thread = PairRows ? wave * 64 + lane : threadIdx.x;
    // Reuse the same two LDS slots across heads and query rows.
    constexpr unsigned batch = Heads == 1 ? 1 : 2;
    for (unsigned first = 0; first < queries; first += batch) {
        if (first)
            __syncthreads();
#pragma unroll
        for (unsigned h = first; h < first + batch; ++h) {
            if (!lane) {
                maxima[h][wave] = peak[h];
                sums[h][wave] = denom[h];
            }
            if constexpr (width == 128) {
#pragma unroll
                for (unsigned i = 0; i < 2; ++i)
                    partial[h % 2][wave][lane * 2 + i] = accum[h][i];
            } else if constexpr (width == 256) {
#pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                    partial[h % 2][wave][lane * 4 + i] = accum[h][i];
            } else {
#pragma unroll
                for (unsigned c = 0; c < chunks; ++c) {
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i)
                        partial[h % 2][wave][c * 256 + lane * 4 + i] = accum[h][c * 4 + i];
                }
            }
        }
        __syncthreads();
        for (unsigned item = thread; item < batch * width; item += 512) {
            const unsigned h = first + item / width, i = item % width;
            float maximum = maxima[h][0];
            for (unsigned j = 1; j < local_waves; ++j)
                maximum = fmaxf(maximum, maxima[h][j]);
            float numerator = 0, total = 0;
            for (unsigned j = 0; j < local_waves; ++j) {
                const float factor = expf(maxima[h][j] - maximum);
                numerator += factor * partial[h % 2][j][i];
                total += factor * sums[h][j];
            }
            const float value =
                apply_gate<Gated>(numerator / total, qg, query_row(h), width, i);
            if constexpr (QuantOut) {
                const unsigned k = (head + (PairRows ? h % Heads : h)) * width + i;
                const unsigned q = k / 128;
                const unsigned token = PairRows ? t - h / Heads : t;
                quant::quantize_value(value, out_quant,
                                      (size_t(q) * tokens + token) * 128 + (k % 128));
            } else {
                output[(row + h) * width + i] = value;
            }
        }
    }
}
} // namespace
} // namespace minfer::attention
