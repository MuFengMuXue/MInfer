#include "models/blocks/common/linear.hpp"
#include "runtime/device.hpp"
#include "kernels/gemm/projection.hpp"
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace minfer::engine {
using core::check;

bool Linear::apply(const quant::Binding &w, const float *input, float *output,
                   quant::Activations x, float *peer, bool bf16) const {
    if (w.layout.scale == quant::Scale::none) {
        check(project(w, input, output, n, stream), rank, "floating projection");
    } else if (!peer) {
        check(quant::project_quantized(w, input, x, output, n, stream), rank, "quantized projection");
    } else {
        const auto repacked = quant::project_repacked(w, input, x, output, n, stream, peer, bf16);
        if (bf16 || repacked != hipErrorNotSupported) {
            check(repacked, rank, "repacked direct quantized projection");
            return true;
        }
        check(quant::quantize(input, x, n, w.layout.k, stream), rank, "quantize activation");
        const auto status = quant::matmul(w, x, output, n, stream, 0, peer);
        if (status != hipErrorNotSupported) {
            check(status, rank, "direct quantized projection");
            return true;
        }
        check(quant::matmul(w, x, output, n, stream), rank, "quantized projection");
    }
    return false;
}

void Linear::shared(const float *input, quant::Activations ready, quant::Activations x,
                    std::initializer_list<Target> targets, std::span<char> workspace) const {
    if (!targets.size())
        return;
    const auto width = targets.begin()->weight.layout.k;
    bool repack = true;
    for (const auto &t : targets) {
        if (t.weight.layout.k != width)
            throw std::invalid_argument("inconsistent shared projection widths");
        repack = repack && quant::repacked_supported(t.weight, n);
    }
    if (!repack) {
        // Single-token decode projects several matrices from the same input
        // through the standard token-major quantize + matmul path.
        static const bool shared_quantize_enabled = [] {
            const char *e = std::getenv("MINFER_SHARED_QUANTIZE");
            return !e || std::string_view(e) != "0";
        }();
        bool token_major = shared_quantize_enabled && n > 0 && input && x.values && x.scales;
        for (const auto &t : targets)
            token_major = token_major && quant::token_major_projection_supported(t.weight, n);
        if (token_major) {
            quant::Activations qx = x;
            if (n == 1 && ready.values && ready.scales)
                qx = ready;
            else
                check(quant::quantize(input, x, n, width, stream), rank, "quantize shared input");
            static const bool multi_enabled = [] {
                const char *e = std::getenv("MINFER_SHARED_QUANT_MULTI");
                return !e || std::string_view(e) != "0";
            }();
            if (multi_enabled && n == 1 && targets.size() >= 2 &&
                targets.size() <= quant::matmul_shared_max_targets) {
                quant::MatmulTarget multi[quant::matmul_shared_max_targets];
                unsigned count = 0;
                for (const auto &t : targets)
                    multi[count++] = {&t.weight, t.output};
                const auto status = quant::matmul_shared(qx, multi, count, stream);
                if (status == hipSuccess)
                    return;
                if (status != hipErrorNotSupported)
                    check(status, rank, "shared quantized projection");
            }
            for (const auto &t : targets)
                check(quant::matmul(t.weight, qx, t.output, n, stream), rank, t.name);
            return;
        }
        // Mixed stacks may contain one repacked IQ4_NL target and FP16
        // targets. Run the repacked targets before apply() reuses x.
        bool quantized = false;
        for (const auto &t : targets) {
            if (!quant::repacked_supported(t.weight, n) || n < 32)
                continue;
            quant::Activations rx = ready;
            if (!rx.values) {
                if (!quantized) {
                    check(quant::quantize_repacked(input, x, n, width, stream), rank,
                          "quantize shared input");
                    quantized = true;
                }
                rx = x;
            }
            check(quant::matmul_repacked(t.weight, rx, t.output, n, stream, nullptr, false,
                                         workspace),
                  rank, t.name);
        }
        for (const auto &t : targets)
            if (!quant::repacked_supported(t.weight, n) || n < 32)
                apply(t.weight, input, t.output, x);
        return;
    }
    if (!ready.values) {
        check(quant::quantize_repacked(input, x, n, width, stream), rank, "quantize shared input");
        ready = x;
    }
    for (const auto &t : targets)
        check(quant::matmul_repacked(t.weight, ready, t.output, n, stream, nullptr, false, workspace),
              rank, t.name);
}
} // namespace minfer::engine
