#include "kernels/attention/attention.hpp"
#include "kernels/attention/rope.hip.hpp"
#include "kernels/attention/flash.hip.hpp"
#include "kernels/attention/flash_split.hip.hpp"
#include "kernels/attention/flash_grouped.hip.hpp"
#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace minfer::attention {
static __global__ void gate_kernel(float *values, const float *gate, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] *= 1.f / (1.f + expf(-gate[i]));
}

hipError_t apply_gate(float *values, const float *gate, unsigned count, hipStream_t stream) {
    gate_kernel<<<(count + 255) / 256, 256, 0, stream>>>(values, gate, count);
    return hipGetLastError();
}

namespace {
bool unit_prefill_grouped_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_UNIT_PREFILL_GROUPED");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}
bool gqa128_prefill_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_GQA128_PREFILL");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}
enum class PairAccess { off, indexed, dense };
constexpr unsigned indexed_parts = 32;
constexpr unsigned dense_parts = 64;

template <QkNorm Norm, bool Gated, bool BlockKey, bool BlockValue, unsigned MaxWidth, bool Window>
__global__ void prepare(Rotation rotation, bool normalize_value, Cache cache, Input in, Q8 query, unsigned position,
                        const unsigned *position_device) {
    const auto &s = cache.heads;
    const unsigned h = blockIdx.x, t = blockIdx.y;
    const bool q = h < s.queries;
    const bool v = h >= s.queries + s.kv_heads;
    const unsigned head = q ? h : (h - s.queries) % s.kv_heads;
    const unsigned count = q ? s.queries : s.kv_heads;
    const size_t row = size_t(t) * count + head;
    const float *source =
        q ? in.query + (Gated ? 2 : 1) * row * s.width
          : (v ? in.value : in.key) + row * s.width;
    const Q8 dst = q ? query : (v ? cache.value : cache.key);
    const unsigned pos0 = position_device ? *position_device : position;
    // RoPE and mask coordinates remain absolute when physical rows wrap.
    const unsigned slot_row = Window ? (pos0 + t) % cache.rows : pos0 + t;
    const size_t base = (q ? row : size_t(slot_row) * count + head) * s.width;
    __shared__ float x[MaxWidth];
    for (unsigned i = threadIdx.x; i < s.width; i += 64)
        x[i] = source[i];
    __syncthreads();
    if (!v) {
        if constexpr (Norm == QkNorm::rms)
            normalize_rotate(x, q ? in.query_norm : in.key_norm, s.width, rotation, pos0 + t);
        else
            rotate(x, rotation, pos0 + t);
    } else if (normalize_value) {
        float squares = 0;
        for (unsigned i = threadIdx.x; i < s.width; i += 64)
            squares += x[i] * x[i];
        const float inv = rsqrtf(wave_sum(squares) / s.width + rotation.epsilon);
        for (unsigned i = threadIdx.x; i < s.width; i += 64)
            x[i] *= inv;
        __syncthreads();
    }
    for (unsigned i = threadIdx.x; i < s.width; i += 64) {
        float peak = fabsf(x[i]);
        for (int mask = 16; mask; mask /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
        const float scale = peak / 127.f;
        const size_t block = BlockKey && !q && !v
            ? key_block(head, i / 32, slot_row, cache.rows) : (base + i) / 32;
        size_t data_index = block * 32 + i % 32, scale_index = block;
        if (BlockValue && v) {
            const size_t group = value_group(slot_row, count, head);
            const unsigned slot = slot_row % 4;
            data_index = ((group * 64 + i / 4) * 4 + slot) * 4 + i % 4;
            scale_index = (group * 8 + i / 32) * 4 + slot;
        }
        if (i % 32 == 0)
            dst.scales[scale_index] = __builtin_bit_cast(uint16_t, _Float16(scale));
        dst.data[data_index] = scale == 0 ? 0 : int8_t(roundf(x[i] / scale));
    }
}

bool valid(Q8 x) {
    return x.data && x.scales && reinterpret_cast<uintptr_t>(x.data) % alignof(Int8Block) == 0 &&
           reinterpret_cast<uintptr_t>(x.scales) % 2 == 0;
}
} // namespace

bool quantized_output_supported(const Options &options, const Cache &cache, unsigned tokens) {
    const auto &s = cache.heads;
    if (!s.kv_heads || !tokens)
        return false;
    const bool window = s.window && s.window < cache.capacity;
    const bool tiled = !options.unit_score && (options.tiled_flash || s.block_key || s.block_value) &&
                       cache.capacity >= 512 && s.width == 256 && !window;
    if (!options.unit_score && !window && cache.capacity < 512 && s.width == 256 && tokens <= 8)
        return true;
    if (tokens == 1)
        return tiled && s.width % 128 == 0;
    const bool four_heads = tiled && (s.queries / s.kv_heads) % 4 == 0;
    return four_heads && s.width % 128 == 0;
}

bool Rotation::valid(unsigned width, QkNorm norm) const {
    return dimensions <= width && dimensions % 2 == 0 && base > 0 && std::isfinite(base) &&
           (norm == QkNorm::none || (epsilon > 0 && std::isfinite(epsilon)));
}

size_t split_flash_workspace(const Options &options, const Cache &cache, unsigned tokens) {
    const auto &s = cache.heads;
    const bool staged = options.stage_decode_qk && options.skip_masked_values &&
                        s.block_key && s.block_value;
    const unsigned staged_parts = options.paired_decode ? indexed_parts : 8;
    const unsigned parts = options.split_parts ? options.split_parts : (staged ? staged_parts : 0);
    if (!parts || (parts != 8 && parts != 16 && parts != 32 && parts != 64) ||
        tokens != 1 || !s.valid())
        return 0;
    const bool window = s.window && s.window < cache.capacity;
    const bool tiled = !options.unit_score && (options.tiled_flash || s.block_key || s.block_value) &&
                       cache.capacity >= 512 && s.width == 256 && !window;
    const bool unit_split = options.unit_score && !s.block_key && !s.block_value &&
                            (s.width == 256 || s.width == 512);
    if (tiled || unit_split)
        return size_t(s.queries) * parts * (size_t(s.width) + 2);
    return 0;
}

hipError_t append(Options options, Cache cache, Mask mask, unsigned position, unsigned tokens,
                  QueryLayout layout, Input in, Q8 query, float *output, hipStream_t stream,
                  quant::Activations output_quant, const unsigned *position_device,
                  float *split_workspace, bool cache_only) {
    const auto &s = cache.heads;
    const bool window = s.window && s.window < cache.capacity;
    const bool dynamic_position = position_device != nullptr;
    const unsigned max_end = dynamic_position ? cache.capacity : position + tokens;
    if (!tokens || tokens > 4096 || cache.capacity > INT32_MAX ||
        (dynamic_position ? tokens > cache.capacity : (position > cache.capacity ||
                                                       tokens > cache.capacity - position)) ||
        !s.valid() || cache.rows > cache.capacity ||
        cache.rows < (window ? std::min(cache.capacity, s.window - 1 + tokens) : cache.capacity) ||
        !options.rotation.valid(s.width, options.qk_norm) || !options.valid_norms(in.query_norm, in.key_norm) ||
        !valid(cache.key) || !valid(cache.value) || !in.key || !in.value ||
        (!cache_only && (!valid(query) || !in.query || !output)) ||
        (cache_only && (output_quant.values || output_quant.scales)) ||
        (mask.flags && (!mask.group || mask.stride < max_end / mask.group)))
        return hipErrorInvalidValue;
    const bool blocked = s.block_key || s.block_value;
    if ((options.normalize_value && !(options.rotation.epsilon > 0)) ||
        (blocked && (options.unit_score || !s.supports_blocks(cache.capacity))) ||
        (s.block_value && (cache.rows % 4 || reinterpret_cast<uintptr_t>(cache.value.scales) % alignof(ushort4))))
        return hipErrorInvalidValue;
    const bool tiled = !options.unit_score && (options.tiled_flash || blocked) && cache.capacity >= 512 && s.width == 256 && !window;
    const bool unit_split = tokens == 1 && options.unit_score && !s.block_key && !s.block_value &&
                            (s.width == 256 || s.width == 512) && options.split_parts;
    const bool unit_prefill = tokens > 1 && options.unit_score && !s.block_key && !s.block_value &&
                              unit_prefill_grouped_enabled() &&
                              ((s.width == 256 && window && (s.queries / s.kv_heads) % 2 == 0) ||
                               (s.width == 512 && !window && (s.queries / s.kv_heads) % 4 == 0));
    const bool gqa128_prefill = tokens > 1 && !options.unit_score && s.width == 128 &&
                                !s.block_key && !s.block_value && !mask.flags &&
                                cache.capacity >= 512 && s.queries > s.kv_heads &&
                                (s.queries / s.kv_heads) % 4 == 0 &&
                                gqa128_prefill_enabled();
    const bool four_heads = tiled && (s.queries / s.kv_heads) % 4 == 0;
    const bool quant = output_quant.values || output_quant.scales;
    if (quant && (!output_quant.values || !output_quant.scales))
        return hipErrorInvalidValue;
    if (quant && !quantized_output_supported(options, cache, tokens))
        return hipErrorNotSupported;
    // The cache format must not depend on position, mask or batch size.
    // prepare enumerates Q, K, V in order. Hide only the Q heads in its
    // local descriptor, preserving the exact cache layout and RoPE math.
    auto preparation = cache;
    if (cache_only)
        preparation.heads.queries = 0;
    const dim3 prepare_grid(preparation.heads.queries + 2 * s.kv_heads, tokens);
    const dim3 grid(s.queries, tokens);
    auto launch = [&]<bool Gated, bool BlockKey, bool BlockValue, unsigned MaxWidth = 256,
                      bool Window = false>() {
        if (options.qk_norm == QkNorm::rms)
            prepare<QkNorm::rms, Gated, BlockKey, BlockValue, MaxWidth, Window>
                <<<prepare_grid, 64, 0, stream>>>(options.rotation, options.normalize_value, preparation, in, query, position, position_device);
        else
            prepare<QkNorm::none, Gated, BlockKey, BlockValue, MaxWidth, Window>
                <<<prepare_grid, 64, 0, stream>>>(options.rotation, options.normalize_value, preparation, in, query, position, position_device);
        const auto status = hipGetLastError();
        if (status != hipSuccess || cache_only)
            return status;
        if (unit_split && split_workspace) {
            auto run_unit = [&]<unsigned Parts>() -> hipError_t {
                auto wave = [&]<unsigned W, bool Win>() -> hipError_t {
                    flash_split_wave<Parts, Gated, false, false, false, false, false, false,
                                     W, Win, true>
                        <<<s.queries * Parts, 64, 0, stream>>>(
                            cache, mask, query, position, position_device, split_workspace);
                    return hipGetLastError();
                };
                hipError_t launch_status;
                if (s.width == 256)
                    launch_status = window ? wave.template operator()<256, true>()
                                           : wave.template operator()<256, false>();
                else
                    launch_status = window ? wave.template operator()<512, true>()
                                           : wave.template operator()<512, false>();
                if (launch_status != hipSuccess)
                    return launch_status;
                if (s.width == 256) {
                    flash_split_merge<Parts, Gated, false, 256>
                        <<<s.queries, 256, 0, stream>>>(cache, in.query, output, split_workspace, {});
                } else {
                    flash_split_merge<Parts, Gated, false, 512>
                        <<<s.queries, 256, 0, stream>>>(cache, in.query, output, split_workspace, {});
                }
                return hipGetLastError();
            };
            switch (options.split_parts) {
            case 8: return run_unit.template operator()<8>();
            case 16: return run_unit.template operator()<16>();
            case 32: return run_unit.template operator()<32>();
            case 64: return run_unit.template operator()<64>();
            default: return hipErrorInvalidValue;
            }
        }
        if (unit_prefill) {
            auto run = [&]<unsigned Heads, unsigned W, bool Win>() -> hipError_t {
                flash_grouped<Heads, Gated, false, false, false, false, 0, false, false, false,
                              false, W, Win, true>
                    <<<dim3(s.queries / Heads, tokens), 512, 0, stream>>>(
                        cache, mask, query, in.query, position, position_device, output, {}, tokens);
                return hipGetLastError();
            };
            if (s.width == 256)
                return run.template operator()<2, 256, true>();
            return run.template operator()<4, 512, false>();
        }
        if (gqa128_prefill) {
            const unsigned ratio = s.queries / s.kv_heads;
            auto run = [&]<unsigned Heads>() -> hipError_t {
                flash_grouped<Heads, Gated, false, false, false, false, 0, false, false, false,
                              false, 128, Window, false>
                    <<<dim3(s.queries / Heads, tokens), 512, 0, stream>>>(
                        cache, mask, query, in.query, position, position_device, output, {}, tokens);
                return hipGetLastError();
            };
            if (ratio % 8 == 0)
                return run.template operator()<8>();
            return run.template operator()<4>();
        }
        if (tiled && tokens == 1) {
            const unsigned parts = options.split_parts;
            const bool sparse = BlockValue && options.skip_masked_values && mask.flags &&
                                mask.group == 4;
            const bool staged = !parts && options.stage_decode_qk && BlockKey && sparse;
            if ((parts || staged) && split_workspace) {
                auto run_split = [&]<unsigned Parts, bool StageQK = false, bool Prefetch = false,
                                     PairAccess Access = PairAccess::off>() -> hipError_t {
                    const unsigned blocks = s.queries * Parts;
                    if constexpr (Access != PairAccess::off) {
                        constexpr bool indexed = Access == PairAccess::indexed;
                        flash_grouped<2, false, true, true, false, false, Parts, indexed>
                            <<<blocks / 2, 64, 0, stream>>>(cache, mask, query, nullptr, position,
                                                           position_device, split_workspace, {}, 0);
                    } else if constexpr (StageQK)
                        flash_split_wave<Parts, Gated, true, true, true, true, Prefetch>
                            <<<blocks, 512, 0, stream>>>(
                                cache, mask, query, position, position_device, split_workspace,
                                options.compact_decode_tiles);
                    else if (Parts == 8 && options.dense_flash && BlockKey && BlockValue && !mask.flags)
                        flash_split_wave<8, Gated, true, true, false, true, false, true>
                            <<<blocks, 256, 0, stream>>>(
                                cache, {}, query, position, position_device, split_workspace);
                    else if (sparse)
                        flash_split_wave<Parts, Gated, BlockKey, BlockValue, true>
                            <<<blocks, 64, 0, stream>>>(
                                cache, mask, query, position, position_device, split_workspace);
                    else
                        flash_split_wave<Parts, Gated, BlockKey, BlockValue>
                            <<<blocks, 64, 0, stream>>>(
                                cache, mask, query, position, position_device, split_workspace);
                    const auto split_status = hipGetLastError();
                    if (split_status != hipSuccess)
                        return split_status;
                    if (quant)
                        flash_split_merge<Parts, Gated, true><<<s.queries, 256, 0, stream>>>(
                            cache, in.query, output, split_workspace, output_quant);
                    else
                        flash_split_merge<Parts, Gated, false><<<s.queries, 256, 0, stream>>>(
                            cache, in.query, output, split_workspace, {});
                    return hipGetLastError();
                };
                if (options.paired_decode && BlockKey && BlockValue &&
                    (s.queries / s.kv_heads) % 2 == 0) {
                    if (staged && mask.ids && mask.selected && mask.selected <= mask.stride)
                        return run_split.template operator()<indexed_parts, false, false,
                                                             PairAccess::indexed>();
                    if (parts == dense_parts && !mask.flags)
                        return run_split.template operator()<dense_parts, false, false,
                                                             PairAccess::dense>();
                }
                if (staged && options.prefetch_decode_v)
                    return run_split.template operator()<8, true, true>();
                if (staged) return run_split.template operator()<8, true>();
                if (parts == 8) return run_split.template operator()<8>();
                if (parts == 16) return run_split.template operator()<16>();
                if (parts == 32) return run_split.template operator()<32>();
                return run_split.template operator()<64>();
            } else if (sparse) {
                if (quant)
                    flash_grouped<1, Gated, BlockKey, BlockValue, true, true>
                        <<<grid, 512, 0, stream>>>(cache, mask, query, in.query, position,
                                                   position_device, output, output_quant, 1u);
                else
                    flash_grouped<1, Gated, BlockKey, BlockValue, true><<<grid, 512, 0, stream>>>(
                        cache, mask, query, in.query, position, position_device, output, {}, 0);
            } else {
                if (quant)
                    flash_grouped<1, Gated, BlockKey, BlockValue, false, true>
                        <<<grid, 512, 0, stream>>>(cache, mask, query, in.query, position,
                                                   position_device, output, output_quant, 1u);
                else
                    flash_grouped<1, Gated, BlockKey, BlockValue><<<grid, 512, 0, stream>>>(
                        cache, mask, query, in.query, position, position_device, output, {}, 0);
            }
        } else if (four_heads && BlockValue && options.skip_masked_values && mask.flags && mask.group == 4) {
            auto run_sparse = [&]<bool Prefetch>() -> hipError_t {
                // Compact long-context tiles usually contain a single visible
                // V group, so keep their original load schedule. Prefetch the
                // regular sparse tiles where each wave consumes several groups.
                if (quant && Gated && BlockKey && options.compact_prefill_tiles &&
                    !dynamic_position && max_end >= 32768)
                    flash_grouped<4, true, true, true, true, true, 0, false, true, false,
                                  false, 256, false, false, false>
                        <<<dim3(s.queries / 4, tokens), 512, 0, stream>>>(
                            cache, mask, query, in.query, position, position_device, output,
                            output_quant, tokens);
                else if (quant)
                    flash_grouped<4, Gated, BlockKey, BlockValue, true, true, 0, false, false,
                                  false, false, 256, false, false, Prefetch>
                        <<<dim3(s.queries / 4, tokens), 512, 0, stream>>>(
                            cache, mask, query, in.query, position, position_device, output,
                            output_quant, tokens);
                else
                    flash_grouped<4, Gated, BlockKey, BlockValue, true, false, 0, false, false,
                                  false, false, 256, false, false, Prefetch>
                        <<<dim3(s.queries / 4, tokens), 512, 0, stream>>>(
                            cache, mask, query, in.query, position, position_device, output, {}, 0);
                return hipGetLastError();
            };
            if (options.prefetch_sparse_v)
                return run_sparse.template operator()<true>();
            return run_sparse.template operator()<false>();
        } else if (four_heads) {
            if (options.dense_flash && BlockKey && BlockValue && !mask.flags && quant) {
                // Pair adjacent queries only when their causal ends cannot straddle
                // a tile. The largest 32-bit KV index addresses a char4 of V.
                const bool pair_rows = !dynamic_position && tokens >= 512 && max_end >= 2048 &&
                    ((position | tokens) & 1u) == 0 &&
                    size_t(cache.rows) * s.kv_heads <= UINT32_MAX / 64;
                if (pair_rows)
                    flash_grouped<4, Gated, true, true, false, true, 0, false, false, true, true>
                        <<<dim3(s.queries / 4, tokens / 2), 512, 0, stream>>>(
                            cache, {}, query, in.query, position, nullptr, output, output_quant, tokens);
                else
                    flash_grouped<4, Gated, true, true, false, true, 0, false, false, true>
                        <<<dim3(s.queries / 4, tokens), 512, 0, stream>>>(
                            cache, {}, query, in.query, position, position_device, output,
                            output_quant, tokens);
            } else if (quant)
                flash_grouped<4, Gated, BlockKey, BlockValue, false, true>
                    <<<dim3(s.queries / 4, tokens), 512, 0, stream>>>(
                        cache, mask, query, in.query, position, position_device, output,
                        output_quant, tokens);
            else
                flash_grouped<4, Gated, BlockKey, BlockValue>
                    <<<dim3(s.queries / 4, tokens), 512, 0, stream>>>(
                        cache, mask, query, in.query, position, position_device, output, {}, 0);
        } else if (!Window && !options.unit_score && options.pair_prefill && tokens > 1 && cache.capacity >= 512 && s.width == 256 &&
            (s.queries / s.kv_heads) % 6 == 0) {
            // Group all six local query heads sharing one KV head on 27B GQA.
            if constexpr (BlockKey && BlockValue)
                flash_grouped<6, Gated, true, true, false, false, 0, false, false, true>
                    <<<dim3(s.queries / 6, tokens), 512, 0, stream>>>(
                        cache, mask, query, in.query, position, position_device, output, {}, 0);
            else
                flash_grouped<6, Gated, BlockKey, BlockValue><<<dim3(s.queries / 6, tokens), 512, 0, stream>>>(
                    cache, mask, query, in.query, position, position_device, output, {}, 0);
        } else if (!Window && !options.unit_score && options.pair_prefill && tokens > 1 && cache.capacity >= 512 && s.width == 256 &&
            (s.queries / s.kv_heads) % 2 == 0)
            flash_grouped<2, Gated, BlockKey, BlockValue><<<dim3(s.queries / 2, tokens), 512, 0, stream>>>(
                cache, mask, query, in.query, position, position_device, output, {}, 0);
        else if (!Window && !options.unit_score && tokens > 1 && cache.capacity >= 512 && s.width == 256 &&
            (BlockKey || BlockValue))
            flash_grouped<1, Gated, BlockKey, BlockValue><<<grid, 512, 0, stream>>>(
                cache, mask, query, in.query, position, position_device, output, {}, 0);
        else if (cache.capacity >= 512)
            flash<8, Gated, MaxWidth, Window><<<grid, 512, 0, stream>>>(
                cache, mask, query, in.query, position, position_device, output, options.unit_score);
        else if (quant) {
            if (Gated && (tokens > 1 || dynamic_position))
                flash<1, true, 256, false, true, true><<<grid, 64, 0, stream>>>(
                    cache, mask, query, in.query, position, position_device, output, false, output_quant);
            else
                flash<1, Gated, 256, false, false, true><<<grid, 64, 0, stream>>>(
                    cache, mask, query, in.query, position, position_device, output, false, output_quant);
        }
        else if (Gated && !Window && s.width == 256 && (tokens > 1 || dynamic_position))
            flash<1, true, 256, false, true><<<grid, 64, 0, stream>>>(
                cache, mask, query, in.query, position, position_device, output, options.unit_score);
        else
            flash<1, Gated, MaxWidth, Window><<<grid, 64, 0, stream>>>(
                cache, mask, query, in.query, position, position_device, output, options.unit_score);
        return hipGetLastError();
    };
    auto dispatch = [&]<bool Gated>() {
        // The ring uses token-major storage. Keep modulo arithmetic and
        // the 512-channel accumulators out of the tiled fast path.
        if (s.width > 256)
            return window ? launch.template operator()<Gated, false, false, 512, true>()
                          : launch.template operator()<Gated, false, false, 512>();
        if (window)
            return launch.template operator()<Gated, false, false, 256, true>();
        if (s.block_key)
            return s.block_value ? launch.template operator()<Gated, true, true>()
                                 : launch.template operator()<Gated, true, false>();
        return s.block_value ? launch.template operator()<Gated, false, true>()
                             : launch.template operator()<Gated, false, false>();
    };
    switch (layout) {
    case QueryLayout::plain:
        return dispatch.template operator()<false>();
    case QueryLayout::sigmoid_gate:
        return dispatch.template operator()<true>();
    }
    return hipErrorInvalidValue;
}
} // namespace minfer::attention
