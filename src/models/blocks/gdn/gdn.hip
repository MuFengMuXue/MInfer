#include "models/blocks/gdn/gdn.hpp"
#include "kernels/gdn/update.hip.hpp"
#include "kernels/gdn/scan.hip.hpp"
#include "kernels/gdn/output.hip.hpp"
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace minfer::gdn {
namespace {
unsigned projection_grid() {
    static const unsigned blocks = [] {
        const char *e = std::getenv("MINFER_GDN_PROJECT_BLOCKS");
        if (!e)
            return 60u;
        const char *end = e + std::strlen(e);
        unsigned value = 0;
        const auto result = std::from_chars(e, end, value);
        if (result.ec != std::errc{} || result.ptr != end)
            return 0u;
        return value ? value : 32u;
    }();
    return blocks;
}
} // namespace

bool decode_projection_supported(Shape s, const quant::Binding &w, unsigned tokens) {
    return tokens == 1 && s.values == 16 && w.layout.type == quant::Type::q8 &&
           w.layout.k == 2048 && w.layout.rows == 2048 && quant::dense_supported(w, tokens);
}

hipError_t verify(Shape s, Weights w, State state, Snapshots snapshots,
                  const float *qkvz, const float *ba, Outputs out, float *prepared,
                  unsigned tokens, hipStream_t stream) {
    const auto channels = s.channels();
    if (tokens < 2 || tokens > 8 || s.keys != 8 || s.values != 16 ||
        !snapshots.first.history || !snapshots.first.matrix ||
        snapshots.pitch_floats < 3 * channels + s.values * width * width ||
        !state.matrix || !state.history || !w.conv || !w.bias || !w.a || !w.norm ||
        !qkvz || !ba || !out.conv || !out.core || !out.output_x.values ||
        !out.output_x.scales || !prepared || !(s.epsilon > 0))
        return hipErrorInvalidValue;
    float *gates = prepared + tokens * 2 * s.keys * width;
    prepare_verify<<<channels / width + 1, tokens * lanes, 0, stream>>>(
        s, w, qkvz, ba, state.history, snapshots.first.history, snapshots.pitch_floats,
        out.conv, prepared, gates);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    update_dual<true><<<s.values * (width / dual_columns), lanes, 0, stream>>>(
        s, prepared, state.matrix, gates, out.conv, out.core, tokens, channels,
        snapshots.first.matrix, snapshots.pitch_floats);
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    const auto finish = [&]<OutputGate Gate>() {
        normalize_output<Gate, true><<<tokens * s.values, width, 0, stream>>>(
            out.core, qkvz + channels, w.norm, s.epsilon, out.output_x, tokens, channels, s.values);
    };
    if (s.gate == OutputGate::silu)
        finish.template operator()<OutputGate::silu>();
    else
        finish.template operator()<OutputGate::sigmoid>();
    return hipGetLastError();
}

hipError_t step(Shape s, Weights w, State state, const float *qkvz, const float *ba, Outputs out,
                hipStream_t stream) {
    return apply(s, w, state, qkvz, ba, out, 1, stream);
}

hipError_t apply(Shape s, Weights w, State state, const float *qkvz, const float *ba, Outputs out,
                 unsigned tokens, hipStream_t stream, Scan scan) {
    if (!s.keys || !s.values || s.values % s.keys || s.values > UINT32_MAX / (width * width) ||
        !(s.epsilon > 0) || !w.conv || !w.bias || !w.a || !w.norm || !state.matrix ||
        !state.history || !qkvz || !ba || !out.conv || !out.core)
        return hipErrorInvalidValue;
    const unsigned project_blocks = out.projection ? projection_grid() : 0;
    if (out.projection) {
        // Each 1024-thread block covers at most 64 rows. Reject incomplete
        // grids before convolution or recurrence can mutate the session.
        const auto rows = out.projection->layout.rows;
        if (project_blocks > rows || uint64_t(project_blocks) * 64 < rows ||
            !out.projected || out.gated || out.output_x.values || out.output_x.scales ||
            !decode_projection_supported(s, *out.projection, tokens))
            return hipErrorInvalidValue;
    } else if (!out.gated || out.projected)
        return hipErrorInvalidValue;
    const unsigned stride = s.channels() + s.values * width;
    if (!tokens || tokens > UINT32_MAX / stride)
        return hipErrorInvalidValue;
    const unsigned parts = scan.lanes_per_column;
    if (parts != 1 && (scan.prepare_prefill || scan.dual_prefill ||
                       (parts != 4 && parts != 8 && parts != 16)))
        return hipErrorInvalidValue;
    if (scan.colthread && (parts != 8 || (scan.colthread_columns != 8 &&
                                           scan.colthread_columns != 16 &&
                                           scan.colthread_columns != 32)))
        return hipErrorInvalidValue;
    const bool precompute = scan.floats(s, tokens) != 0;
    if (precompute && (!scan.scratch || reinterpret_cast<uintptr_t>(scan.scratch) % alignof(float4)))
        return hipErrorInvalidValue;
    static const bool fuse_conv_enabled = [] {
        const char *e = std::getenv("MINFER_GDN_CONV_FUSED");
        return !e || std::string_view(e) != "0";
    }();
    const bool fuse_conv = fuse_conv_enabled && tokens == 1 && !precompute &&
        scan.decode == DecodeUpdate::ordered;
    constexpr unsigned tile = 8;
    if (!fuse_conv) {
        if (scan.tile_conv && tokens > tile && tokens <= 4096) {
            const dim3 grid(s.channels() / width, (tokens + tile - 1) / tile);
            convolve<tile><<<grid, width, 0, stream>>>(tokens, s.channels(), stride, qkvz, w.conv,
                                                       state.history, out.conv);
        } else {
            convolve<><<<s.channels() / width, width, 0, stream>>>(tokens, s.channels(), stride, qkvz,
                                                                   w.conv, state.history, out.conv);
        }
        if (auto status = hipGetLastError(); status != hipSuccess)
            return status;
    }
    if (!precompute) {
        if (fuse_conv)
            update_decode_fused<<<s.values * 4, 512, 0, stream>>>(
                s, w, state.matrix, ba, qkvz, state.history, out.conv, out.core);
        else if (tokens == 1 && scan.decode == DecodeUpdate::ordered)
            update_decode_tiled<true><<<s.values * 4, 512, 0, stream>>>(
                s, w, state.matrix, ba, out.conv, out.core);
        else if (tokens == 1 && scan.decode == DecodeUpdate::tiled)
            update_decode_tiled<false><<<s.values * 4, 512, 0, stream>>>(
                s, w, state.matrix, ba, out.conv, out.core);
        else
            update<<<2 * s.values, lanes, 0, stream>>>(s, w, state.matrix, ba, out.conv, out.core,
                                                       tokens, s.channels());
    } else {
        float *gates = scan.scratch + tokens * 2 * s.keys * width;
        prepare_scan<<<tokens * s.keys, lanes, 0, stream>>>(s, w, out.conv, ba, scan.scratch,
                                                            gates, s.channels());
        if (auto status = hipGetLastError(); status != hipSuccess)
            return status;
        auto launch = [&]<unsigned N>() {
            const unsigned blocks = s.values * width / ScanRow<N>::columns;
            if (scan.colthread) {
                if constexpr (N == 8) {
                    const unsigned cols = scan.colthread_columns;
                    const unsigned ct_blocks = s.values * width / cols;
                    if (cols == 16 && tokens % 8 == 0) {
                        static const ScanAsm mode = [] {
                            const char *enable = std::getenv("MINFER_GDN_SCAN_ASM");
                            if (enable && std::string_view(enable) == "0")
                                return ScanAsm::disabled;
                            const char *fma = std::getenv("MINFER_GDN_SCAN_FMA");
                            return fma && std::string_view(fma) == "1"
                                ? ScanAsm::serial_fma : ScanAsm::pairwise;
                        }();
                        auto full = [&]<ScanAsm Mode, unsigned Values>() {
                            scan_columns_ct<N, 16, 16, true, Mode, Values>
                                <<<ct_blocks, 16 * 16, 0, stream>>>(
                                    s, state.matrix, scan.scratch, gates, out.conv, out.core, tokens,
                                    s.channels());
                        };
                        // Both assembly modes use 32-bit byte offsets from the conv base.
                        const bool ok = mode != ScanAsm::disabled && s.keys == 8 &&
                            (s.values == 16 || s.values == 24) &&
                            tokens <= (uint64_t{1} << 32) / (uint64_t(s.channels()) * sizeof(float));
                        if (!ok)
                            full.template operator()<ScanAsm::disabled, 16>();
                        else if (s.values == 16) {
                            if (mode == ScanAsm::serial_fma)
                                full.template operator()<ScanAsm::serial_fma, 16>();
                            else
                                full.template operator()<ScanAsm::pairwise, 16>();
                        } else {
                            if (mode == ScanAsm::serial_fma)
                                full.template operator()<ScanAsm::serial_fma, 24>();
                            else
                                full.template operator()<ScanAsm::pairwise, 24>();
                        }
                    } else if (cols == 16)
                        scan_columns_ct<N, 16, 16><<<ct_blocks, 16 * 16, 0, stream>>>(
                            s, state.matrix, scan.scratch, gates, out.conv, out.core, tokens,
                            s.channels());
                    else if (cols == 32)
                        scan_columns_ct<N, 8, 32><<<ct_blocks, 32 * 8, 0, stream>>>(
                            s, state.matrix, scan.scratch, gates, out.conv, out.core, tokens,
                            s.channels());
                    else
                        scan_columns_ct<N, 8, 8><<<ct_blocks, 8 * 8, 0, stream>>>(
                            s, state.matrix, scan.scratch, gates, out.conv, out.core, tokens,
                            s.channels());
                }
            } else {
                scan_columns<N><<<blocks, lanes, 0, stream>>>(
                    s, state.matrix, scan.scratch, gates, out.conv, out.core, tokens, s.channels());
            }
        };
        if (scan.dual_prefill)
            update_dual<<<s.values * (width / dual_columns), lanes, 0, stream>>>(
                s, scan.scratch, state.matrix, gates, out.conv, out.core, tokens, s.channels());
        else if (parts == 1)
            update<<<2 * s.values, lanes, 0, stream>>>(s, static_cast<const float *>(scan.scratch),
                                                       state.matrix, gates, out.conv, out.core,
                                                       tokens, s.channels());
        else if (parts == 4)
            launch.template operator()<4>();
        else if (parts == 8)
            launch.template operator()<8>();
        else
            launch.template operator()<16>();
    }
    if (auto status = hipGetLastError(); status != hipSuccess)
        return status;
    const auto finish = [&]<OutputGate Gate>() {
        if (out.projection) {
            const auto &p = *out.projection;
            normalize_project<Gate><<<project_blocks, 1024, 0, stream>>>(
                p.payload, p.layout.payload_stride, reinterpret_cast<const uint16_t *>(p.scales),
                out.projected, out.core, qkvz + s.channels(), w.norm, s.epsilon,
                unsigned(p.layout.rows), fuse_conv ? state.history : nullptr,
                fuse_conv ? qkvz : nullptr, fuse_conv ? s.channels() : 0);
        } else if (out.output_x.values && out.output_x.scales)
            normalize_output<Gate><<<tokens * s.values, width, 0, stream>>>(
                out.core, qkvz + s.channels(), w.norm, s.epsilon, out.output_x, tokens, s.channels(),
                s.values, fuse_conv ? state.history : nullptr, fuse_conv ? qkvz : nullptr,
                fuse_conv ? s.channels() : 0);
        else
            normalize<Gate><<<tokens * s.values, width, 0, stream>>>(
                out.core, qkvz + s.channels(), w.norm, s.epsilon, out.gated, s.channels(), s.values,
                fuse_conv ? state.history : nullptr, fuse_conv ? qkvz : nullptr,
                fuse_conv ? s.channels() : 0);
    };
    if (s.gate == OutputGate::silu)
        finish.template operator()<OutputGate::silu>();
    else
        finish.template operator()<OutputGate::sigmoid>();
    return hipGetLastError();
}
} // namespace minfer::gdn
