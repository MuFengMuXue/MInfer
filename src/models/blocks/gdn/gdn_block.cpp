#include "models/blocks/gdn/gdn_block.hpp"
#include "runtime/device.hpp"
#include "kernels/gemm/verify.hpp"
#include <algorithm>
#include <cstdlib>
#include <span>
#include <string_view>

namespace minfer::engine {
namespace {
// The same activation storage is reused after all input projections finish.
quant::Activations workspace(Scratch &tmp, unsigned n, size_t hidden, size_t width,
                             const quant::Binding &output) {
    if (!n || n > 4096 || !hidden || hidden > INT32_MAX || !width || width > INT32_MAX ||
        output.layout.k != width || output.layout.rows != hidden)
        throw std::invalid_argument("invalid local attention projection dimensions");
    return tmp.activations(n * std::max(hidden, width));
}

bool gdn_output_quant_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_GDN_OUTPUT_QUANT");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

bool gdn_decode_project_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_GDN_DECODE_PROJECT");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

bool finish_gdn(Linear batch, Scratch tmp, gdn::Shape shape, const GdnWeights &w,
                gdn::State state, gdn::Scan scan, const float *qkvz, const float *ba,
                float *gated, quant::Activations x, float *output, float *peer, bool bf16,
                std::span<char> shared_workspace = {}) {
    const size_t n = batch.n;
    const size_t width = size_t(shape.values) * shape.width;
    const size_t channels = 2 * size_t(shape.keys) * shape.width + width;
    const bool fused_output = n >= 32 && quant::repacked_supported(*w.output, n) &&
        reinterpret_cast<uintptr_t>(x.values) % alignof(uint4) == 0 &&
        reinterpret_cast<uintptr_t>(x.scales) % alignof(float) == 0 &&
        reinterpret_cast<uintptr_t>(output) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(w.output->payload) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(w.output->scales) % 2 == 0 &&
        (!peer || reinterpret_cast<uintptr_t>(peer) % 16 == 0);
    const bool output_quant_enabled = gdn_output_quant_enabled();
    if (n == 1)
        scan = gdn::Scan{.decode = scan.decode};
    if (fused_output && output_quant_enabled) {
        // The recurrence scratch is free after apply on this stream. The
        // quantized output x was allocated before this region.
        const std::span<char> workspace = shared_workspace.empty()
            ? std::span<char>{tmp.next, tmp.left} : shared_workspace;
        gdn::Outputs outputs{tmp.take(n * channels), tmp.take(n * width), gated, x};
        if (const auto count = scan.floats(shape, batch.n))
            scan.scratch = tmp.take(count);
        core::check(gdn::apply(shape, w.recurrence, state, qkvz, ba, outputs, n, batch.stream,
                               scan),
                    batch.rank, "GDN recurrence");
        const bool use_workspace = bf16 || !shared_workspace.empty();
        core::check(quant::matmul_repacked(*w.output, x, output, n, batch.stream, peer, bf16,
                                          use_workspace ? workspace : std::span<char>{}),
                    batch.rank, "GDN output projection");
        return peer != nullptr;
    }
    const bool decode_quant = output_quant_enabled && n == 1 && !peer && !bf16 &&
        quant::token_major_projection_supported(*w.output, n) && x.values && x.scales &&
        reinterpret_cast<uintptr_t>(x.values) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(x.scales) % alignof(float) == 0;
    const bool project = decode_quant && gdn_decode_project_enabled() &&
        gdn::decode_projection_supported(shape, *w.output, batch.n);
    gdn::Outputs outputs{tmp.take(n * channels), tmp.take(n * width),
                         project ? nullptr : gated};
    if (project) {
        outputs.projection = w.output;
        outputs.projected = output;
    } else if (decode_quant) {
        outputs.output_x = x;
    }
    if (const auto count = scan.floats(shape, batch.n))
        scan.scratch = tmp.take(count);
    core::check(gdn::apply(shape, w.recurrence, state, qkvz, ba, outputs, n, batch.stream, scan),
                batch.rank, "GDN recurrence");
    if (project)
        return false;
    if (decode_quant) {
        core::check(quant::matmul(*w.output, x, output, n, batch.stream), batch.rank,
                    "GDN output projection");
        return false;
    }
    return batch.apply(*w.output, gated, output, x, peer, bf16);
}
} // namespace

bool GdnVerify::project(Linear batch, Scratch scratch, const GdnWeights &w,
                      quant::Activations first, unsigned tokens) {
    if (!first.values || tokens < 2 || tokens > 8 || !quant::verify_q8_supported(*w.qkv_gate) ||
        !quant::verify_q8_supported(*w.beta_alpha))
        return false;
    count = tokens;
    qkvz = scratch.take(tokens * w.qkv_gate->layout.rows);
    ba = scratch.take(tokens * w.beta_alpha->layout.rows);
    tmp = scratch;
    core::check(quant::verify_shared({{w.qkv_gate, qkvz}, {w.beta_alpha, ba}}, first, tokens,
                                     batch.stream), batch.rank, "verification GDN projections");
    return true;
}

void GdnVerify::finish_batch(Linear batch, gdn::Shape shape, const GdnWeights &w,
                             gdn::State state, gdn::Snapshots snapshots, float *output) const {
    const unsigned width = shape.values * shape.width;
    auto work = tmp;
    const auto x = work.activations(count * width);
    gdn::Outputs out{work.take(count * shape.channels()), work.take(count * width), nullptr, x};
    auto *prepared = work.take(count * (2 * shape.keys * shape.width + 2 * shape.values));
    core::check(gdn::verify(shape, w.recurrence, state, snapshots, qkvz, ba, out, prepared,
                            count, batch.stream), batch.rank, "verification GDN recurrence");
    core::check(quant::verify_q8(*w.output, x, count, output, batch.stream),
                batch.rank, "verification GDN output");
}

void GdnVerify::finish(unsigned row, Linear batch, gdn::Shape shape, const GdnWeights &w,
                     gdn::State state, gdn::Scan scan, float *output) const {
    const size_t width = size_t(shape.values) * shape.width;
    const auto qrows = w.qkv_gate->layout.rows, brows = w.beta_alpha->layout.rows;
    if (row >= count || batch.n != 1 || qrows != shape.channels() + width || brows != 2 * shape.values)
        throw std::invalid_argument("invalid verification GDN dimensions");
    auto work = tmp;
    auto *gated = work.take(width);
    auto x = workspace(work, 1, w.qkv_gate->layout.k, width, *w.output);
    finish_gdn(batch, work, shape, w, state, scan, qkvz + row * qrows, ba + row * brows,
               gated, x, output, nullptr, false);
}

bool run_gdn(Linear batch, Scratch tmp, gdn::Shape shape, const GdnWeights &w,
             gdn::State state, gdn::Scan scan, const float *input, quant::Activations ready,
             float *output, float *peer, bool bf16, std::span<char> shared_workspace) {
    const size_t n = batch.n;
    const size_t width = size_t(shape.values) * shape.width;
    const size_t channels = 2 * size_t(shape.keys) * shape.width + width;
    if (!shape.keys || channels + width > INT32_MAX ||
        w.qkv_gate->layout.rows != channels + width || w.beta_alpha->layout.rows != 2 * shape.values)
        throw std::invalid_argument("invalid local GDN projection dimensions");
    auto *qkvz = tmp.take(n * (channels + width));
    auto *ba = tmp.take(n * 2 * shape.values);
    auto *gated = tmp.take(n * width);
    auto x = workspace(tmp, batch.n, w.qkv_gate->layout.k, width, *w.output);
    const std::span<char> shared = shared_workspace.empty()
        ? std::span<char>{tmp.next, tmp.left} : shared_workspace;
    batch.shared(input, ready, x, {{*w.qkv_gate, qkvz, "GDN QKVZ projection"},
                                   {*w.beta_alpha, ba, "GDN beta/alpha projection"}}, shared);
    return finish_gdn(batch, tmp, shape, w, state, scan, qkvz, ba, gated, x, output, peer, bf16,
                      shared_workspace);
}


} // namespace minfer::engine
