#include "models/blocks/qsa/qsa.hpp"
#include "kernels/qsa/prepare.hip.hpp"
#include "kernels/qsa/score.hip.hpp"
#include "kernels/qsa/choose.hip.hpp"
#include "kernels/attention/pack.hip.hpp"
#include "kernels/qsa/position.hip.hpp"
#include "kernels/gemm/projection_lds.hip.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace minfer::qsa {
namespace {
bool decode_index(Index s) {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_QSA_DECODE_INDEX");
        return !e || std::string_view(e) != "0";
    }();
    return enabled && s.tiled_scores && s.width == 128 && s.heads == 4 && s.group == 4;
}

hipError_t launch_decode_index(Index s, State state, Weights w, Workspace tmp, unsigned position,
                               const unsigned *device, bool selection, unsigned stride,
                               hipStream_t stream) {
    prepare_decode<<<selection ? 1 + s.heads : 1, 64, 0, stream>>>(
        s, state, tmp, w.key_norm, w.query_norm, position, device);
    const auto status = hipGetLastError();
    if (status != hipSuccess || !selection)
        return status;
    const unsigned groups = device ? stride : (position + 1) / s.group;
    const unsigned blocks = std::min(1024u, (groups + 7) / 8);
    if (packed_index_keys(s))
        score_decode<true><<<blocks, 64, 0, stream>>>(state.pooled, tmp, position, device, stride,
                                                     s.top_tokens / s.group, s.width);
    else
        score_decode<false><<<blocks, 64, 0, stream>>>(state.pooled, tmp, position, device, stride,
                                                      s.top_tokens / s.group, s.width);
    return hipGetLastError();
}

bool parallel_choose() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_QSA_CHOOSE_PARALLEL");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}
bool radix_choose() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_QSA_CHOOSE_RADIX");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}
bool shared_keys() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_QSA_SHARED_KEYS");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

bool shared_projection() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_QSA_SHARED_PROJECTION");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

Selection row_selection(Index s, unsigned position, unsigned tokens) {
    static const bool registers = [] {
        const char *e = std::getenv("MINFER_QSA_CHOOSE_REG");
        return !e || std::string_view(e) != "0";
    }();
    const unsigned complete = (position + tokens) / s.group;
    if (tokens == 1) {
        // The first row must be sparse. The last sets the register budget.
        const unsigned first = (position + 1) / s.group;
        if (first <= s.top_tokens / s.group)
            return Selection::inactive;
        if (!registers || !parallel_choose() || !radix_choose() || first < 2048)
            return Selection::standard;
        if (complete <= 1024 * 8)
            return Selection::reg8;
        if (complete <= 1024 * 32)
            return Selection::reg32;
        return Selection::wide;
    }
    if (!registers || !parallel_choose() || !radix_choose() || tokens < 256)
        return Selection::standard;
    if (complete <= 1024 * 8)
        return Selection::reg8;
    if (complete <= 1024 * 32)
        return Selection::reg32;
    return Selection::wide;
}

template <bool Device>
hipError_t launch_choose(Selection mode, Index s, Workspace tmp, unsigned tokens, unsigned position,
                         const unsigned *device, unsigned stride, bool emit_ids,
                         attention::Mask &mask, hipStream_t stream) {
    const unsigned limit = s.top_tokens / s.group;
    const bool indexed = emit_ids && tokens == 1 && s.group == 4;
    const bool registers = mode == Selection::reg8 || mode == Selection::reg32 ||
                           mode == Selection::wide;
    if (registers) {
        auto launch = [&]<unsigned Keys, bool Stream = false>() {
            if (indexed)
                choose_registers<Keys, true, Stream><<<tokens, 1024, 0, stream>>>(
                    tmp.scores, tmp.keep, position, device, s.group, limit, stride);
            else
                choose_registers<Keys, false, Stream><<<tokens, 1024, 0, stream>>>(
                    tmp.scores, tmp.keep, position, device, s.group, limit, stride);
        };
        // Decode keeps its fixed selection key; prefill picks the smallest
        // power-of-two register budget covering 16 waves of 64 keys each.
        unsigned keys = mode == Selection::reg8 ? 8 : 32;
        if (tokens > 1) {
            const unsigned complete = (position + tokens) / s.group;
            const unsigned need = (complete + 16 * 64 - 1) / (16 * 64);
            keys = need <= 1 ? 1 : need <= 2 ? 2 : need <= 4 ? 4 : need <= 8 ? 8 : need <= 16 ? 16 : 32;
        }
        const bool stream = mode == Selection::wide;
        if (keys == 1)
            launch.template operator()<1>();
        else if (keys == 2)
            launch.template operator()<2>();
        else if (keys == 4)
            launch.template operator()<4>();
        else if (keys == 8)
            launch.template operator()<8>();
        else if (keys == 16)
            launch.template operator()<16>();
        else if (stream)
            launch.template operator()<32, true>();
        else
            launch.template operator()<32>();
    } else if (parallel_choose()) {
        if (radix_choose())
            choose_radix<Device><<<tokens, 256, 0, stream>>>(s, tmp, position, device, stride);
        else
            choose_parallel<Device><<<tokens, 256, 0, stream>>>(s, tmp, position, device, stride);
    } else if constexpr (Device)
        choose_at_serial<<<1, 64, 0, stream>>>(s, tmp, device, stride);
    else
        choose_serial<<<tokens, 64, 0, stream>>>(s, tmp, position, stride);
    if (auto err = hipGetLastError(); err != hipSuccess)
        return err;

    mask = {tmp.keep, s.group, stride};
    if (indexed) {
        auto *ids = reinterpret_cast<unsigned *>(tmp.scores);
        if (!registers) {
            // Standard selection only emits a mask.
            attention::pack_groups<<<1, 1024, 0, stream>>>(tmp.keep, ids, position, device);
            if (auto err = hipGetLastError(); err != hipSuccess)
                return err;
        }
        mask.ids = ids;
        mask.selected = limit;
    }
    return hipSuccess;
}
} // namespace

Selection decode_selection(Index s, unsigned position) {
    return s.group ? row_selection(s, position, 1) : Selection::inactive;
}

hipError_t select(Index s, State state, Weights w, Workspace tmp, const float *input, unsigned capacity,
                  unsigned position, unsigned tokens, attention::Mask &mask, hipStream_t stream, bool emit_ids,
                  bool keys_only) {
    mask = {};
    if (!tokens || tokens > 4096 || capacity > INT32_MAX || position > capacity ||
        tokens > capacity - position || !s.group || !s.top_tokens || s.top_tokens % s.group)
        return hipErrorInvalidValue;
    const unsigned stride = capacity / s.group;
    const unsigned limit = s.top_tokens / s.group;
    if (stride <= limit)
        return hipSuccess;
    if (!s.width || s.width > 256 || !s.heads || s.heads > 65535 || !s.rotation.valid(s.width) ||
        !state.raw || !state.pooled || !tmp.query || !tmp.key || !tmp.keep || !tmp.scores ||
        !w.query_norm || !w.key_norm || w.query.layout.rows != s.heads * s.width ||
        w.key.layout.rows != s.width || w.query.layout.k != w.key.layout.k ||
        (packed_index_keys(s) && reinterpret_cast<uintptr_t>(state.pooled) % 16))
        return hipErrorInvalidValue;
    // Full FP32 panels use the same reduction tree as the wave projection.
    // Other types, strides and shapes fall back inside project_lds.
    const bool lds = s.lds_projection && tokens >= 256 && tokens % 16 == 0;
    const unsigned first = position / s.group;
    const unsigned end = (position + tokens) / s.group;
    bool fused_query = false;
    hipError_t status = hipSuccess;
    if (!keys_only && shared_projection() && !lds && tokens == 1 && end > limit) {
        const F32ProjectionTarget targets[2] = {
            {&w.key, tmp.key},
            {&w.query, tmp.query},
        };
        status = project_shared_f32(input, w.key.layout.k, targets, 2, stream);
        if (status == hipSuccess)
            fused_query = true;
        else if (status != hipErrorNotSupported)
            return status;
    }
    if (!fused_query) {
        status = lds ? project_lds<2048, 128>(w.key, input, tmp.key, tokens, stream)
                     : project(w.key, input, tmp.key, tokens, stream);
        if (status != hipSuccess)
            return status;
    }
    if (tokens == 1 && (fused_query || end <= limit) && decode_index(s)) {
        status = launch_decode_index(s, state, w, tmp, position, nullptr, end > limit, stride, stream);
        if (status != hipSuccess || end <= limit)
            return status;
    } else {
        const size_t count = size_t(tokens) * s.width;
        store_keys<<<(count + 255) / 256, 256, 0, stream>>>(tmp.key, state.raw + size_t(position) * s.width,
                                                            count);
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
        if (end > first) {
            pool_keys<<<end - first, 64, 0, stream>>>(s, state, w.key_norm, first);
            status = hipGetLastError();
            if (status != hipSuccess)
                return status;
        }
        if (keys_only || end <= limit)
            return hipSuccess;
        if (!fused_query) {
            status = lds ? project_lds<2048, 512>(w.query, input, tmp.query, tokens, stream)
                         : project(w.query, input, tmp.query, tokens, stream);
            if (status != hipSuccess)
                return status;
        }
        rotate_queries<<<dim3(s.heads, tokens), 64, 0, stream>>>(s, tmp.query, w.query_norm, position);
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
        const bool tiled = s.tiled_scores && s.width == 128 && s.heads == 4 &&
                           s.group == 4 && tokens > 1;
        const unsigned rows = score_rows(tokens, stride);
        for (unsigned offset = 0; offset < tokens; offset += rows) {
            const unsigned n = std::min(rows, tokens - offset);
            const unsigned pos = position + offset;
            const unsigned groups = (pos + n) / s.group;
            auto tile = tmp;
            tile.query += size_t(offset) * s.heads * s.width;
            tile.keep += size_t(offset) * stride;
            // Dense rows still need all-visible flags when a later row is sparse.
            if (groups > limit) {
                if (tiled && n >= 128 && groups >= 1024 && shared_keys()) {
                    if (packed_index_keys(s))
                        score_shared_keys<true><<<shared_score_grid(groups, n), 64, 0, stream>>>(
                            state.pooled, tile, pos, stride, limit, s.width, n);
                    else
                        score_shared_keys<false><<<shared_score_grid(groups, n), 64, 0, stream>>>(
                            state.pooled, tile, pos, stride, limit, s.width, n);
                } else if (tiled) {
                    if (packed_index_keys(s))
                        score_tiles<true><<<dim3((groups + 15) / 16, n), 64, 0, stream>>>(
                            state.pooled, tile, pos, stride, limit, s.width);
                    else
                        score_tiles<false><<<dim3((groups + 15) / 16, n), 64, 0, stream>>>(
                            state.pooled, tile, pos, stride, limit, s.width);
                } else
                    score_groups<<<dim3(groups, n), 64, 0, stream>>>(
                        s, state.pooled, tile, pos, stride);
                if (auto err = hipGetLastError(); err != hipSuccess)
                    return err;
            }
            const auto mode = row_selection(s, pos, n);
            attention::Mask part{};
            status = launch_choose<false>(mode, s, tile, n, pos, nullptr, stride,
                                          emit_ids && tokens == 1, part, stream);
            if (status != hipSuccess)
                return status;
            if (!offset)
                mask = part;
        }
        return hipSuccess;
    }
    const auto mode = decode_selection(s, position);
    return launch_choose<false>(mode, s, tmp, tokens, position, nullptr, stride, emit_ids,
                                mask, stream);
}

hipError_t select_device(Index s, State state, Weights w, Workspace tmp, const float *input,
                         unsigned capacity, const unsigned *position, Selection mode,
                         attention::Mask &mask, hipStream_t stream, bool emit_ids) {
    mask = {};
    const bool selection = mode != Selection::inactive;
    if (capacity > INT32_MAX || !position || !s.group || !s.top_tokens || s.top_tokens % s.group)
        return hipErrorInvalidValue;
    const unsigned stride = capacity / s.group;
    const unsigned limit = s.top_tokens / s.group;
    if (stride <= limit)
        return hipSuccess;
    if (!s.width || s.width > 256 || !s.heads || s.heads > 65535 || !s.rotation.valid(s.width) ||
        !state.raw || !state.pooled || !tmp.query || !tmp.key || !tmp.keep || !tmp.scores ||
        !w.query_norm || !w.key_norm || w.query.layout.rows != s.heads * s.width ||
        w.key.layout.rows != s.width || w.query.layout.k != w.key.layout.k ||
        (packed_index_keys(s) && reinterpret_cast<uintptr_t>(state.pooled) % 16))
        return hipErrorInvalidValue;
    bool fused_query = false;
    hipError_t status = hipSuccess;
    if (shared_projection() && selection) {
        const F32ProjectionTarget targets[2] = {
            {&w.key, tmp.key},
            {&w.query, tmp.query},
        };
        status = project_shared_f32(input, w.key.layout.k, targets, 2, stream);
        if (status == hipSuccess)
            fused_query = true;
        else if (status != hipErrorNotSupported)
            return status;
    }
    if (!fused_query) {
        status = project(w.key, input, tmp.key, 1, stream);
        if (status != hipSuccess)
            return status;
    }
    if ((fused_query || !selection) && decode_index(s)) {
        status = launch_decode_index(s, state, w, tmp, 0, position, selection, stride, stream);
        if (status != hipSuccess || !selection)
            return status;
    } else {
        store_keys_at<<<(s.width + 255) / 256, 256, 0, stream>>>(tmp.key, state.raw, position, s.width);
        if (auto err = hipGetLastError(); err != hipSuccess)
            return err;
        pool_keys_at<<<1, 64, 0, stream>>>(s, state, w.key_norm, position);
        if (auto err = hipGetLastError(); err != hipSuccess)
            return err;
        if (!selection)
            return hipSuccess;
        if (!fused_query) {
            status = project(w.query, input, tmp.query, 1, stream);
            if (status != hipSuccess)
                return status;
        }
        rotate_queries_at<<<dim3(s.heads, 1), 64, 0, stream>>>(s, tmp.query, w.query_norm, position);
        if (auto err = hipGetLastError(); err != hipSuccess)
            return err;
        score_groups_at<<<dim3(stride, 1), 64, 0, stream>>>(s, state.pooled, tmp, position, stride);
        if (auto err = hipGetLastError(); err != hipSuccess)
            return err;
    }
    return launch_choose<true>(mode, s, tmp, 1, 0, position, stride, emit_ids, mask, stream);
}
} // namespace minfer::qsa
