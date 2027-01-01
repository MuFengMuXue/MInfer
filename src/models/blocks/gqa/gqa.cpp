#include "models/blocks/gqa/gqa.hpp"
#include "runtime/device.hpp"
#include <algorithm>
#include <cstdlib>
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
} // namespace

bool run_gqa(Linear batch, Scratch tmp, attention::Options options, attention::QueryLayout layout,
             const GqaWeights &w, attention::Cache cache, unsigned position,
             const float *input, quant::Activations ready, float *output,
             float *peer, bool bf16, attention::Mask mask, const unsigned *position_device,
             std::span<char> shared_workspace) {
    for (const auto *matrix : {w.query, w.key, w.value, w.output}) {
        if (!matrix || !matrix->payload ||
            (matrix->layout.scale != quant::Scale::none && !matrix->scales))
            throw std::invalid_argument("missing GQA projection weights or scales");
    }
    if (!options.valid_norms(w.query_norm, w.key_norm))
        throw std::invalid_argument("GQA normalization weights do not match the Q/K norm mode");
    const auto &shape = cache.heads;
    const size_t width = size_t(shape.queries) * shape.width;
    const size_t kv = size_t(shape.kv_heads) * shape.width;
    const size_t n = batch.n;
    auto x = workspace(tmp, batch.n, w.query->layout.k, width, *w.output);
    const auto rows = layout == attention::QueryLayout::sigmoid_gate ? 2 * width : width;
    if (!kv || kv > width || w.query->layout.rows != rows ||
        w.key->layout.rows != kv || w.value->layout.rows != kv)
        throw std::invalid_argument("invalid local Q/K/V projection dimensions");
    auto *q = tmp.take(n * rows);
    auto *key = tmp.take(n * kv);
    // Shared K/V uses the raw projection twice. Only K receives RoPE.
    auto *value = w.value == w.key ? key : tmp.take(n * kv);
    if (w.gate && (layout != attention::QueryLayout::plain || w.gate->layout.rows != width))
        throw std::invalid_argument("invalid separate GQA gate");
    auto *gate = w.gate ? tmp.take(n * width) : nullptr;
    auto *context = tmp.take(n * width);
    attention::Q8 query{tmp.take<int8_t>(n * width), tmp.take<uint16_t>(n * width / 32)};
    float *split = nullptr;
    if (const auto count = attention::split_flash_workspace(options, cache, batch.n)) {
        const size_t bytes = (count * sizeof(float) + 15) & ~size_t(15);
        if (bytes <= tmp.left)
            split = tmp.take<float>(count);
    }
    const std::span<char> workspace = shared_workspace.empty()
        ? std::span<char>{tmp.next, tmp.left} : shared_workspace;
    if (gate)
        batch.shared(input, ready, x, {{*w.query, q, "Q projection"}, {*w.key, key, "K projection"},
                                      {*w.value, value, "V projection"}, {*w.gate, gate, "gate projection"}},
                     workspace);
    else if (value == key)
        batch.shared(input, ready, x, {{*w.query, q, "Q projection"}, {*w.key, key, "KV projection"}},
                     workspace);
    else
        batch.shared(input, ready, x, {{*w.query, q, "Q projection"}, {*w.key, key, "K projection"},
                                   {*w.value, value, "V projection"}},
                     workspace);
    const attention::Input projected{q, key, value, w.query_norm, w.key_norm};
    static const bool quant_output_enabled = [] {
        const char *e = std::getenv("MINFER_ATTN_OUTPUT_QUANT");
        return !e || std::string_view(e) != "0";
    }();
    static const bool decode_quant_enabled = [] {
        const char *e = std::getenv("MINFER_ATTN_DECODE_OUTPUT_QUANT");
        return !e || std::string_view(e) != "0";
    }();
    const bool fused_decode_output = !gate && quant_output_enabled && decode_quant_enabled && n == 1 &&
        !peer && !bf16 && attention::quantized_output_supported(options, cache, n) &&
        quant::token_major_projection_supported(*w.output, n) && x.values && x.scales &&
        reinterpret_cast<uintptr_t>(x.values) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(x.scales) % alignof(float) == 0;
    if (fused_decode_output) {
        core::check(attention::append(options, cache, mask, position, batch.n, layout, projected,
                                      query, context, batch.stream, x, position_device, split),
                    batch.rank, "GQA attention");
        core::check(quant::matmul(*w.output, x, output, n, batch.stream), batch.rank,
                    "GQA output projection");
        return false;
    }
    const bool fused_output = !gate && quant_output_enabled && n >= 32 &&
        attention::quantized_output_supported(options, cache, n) &&
        quant::repacked_supported(*w.output, n) &&
        reinterpret_cast<uintptr_t>(x.values) % alignof(uint4) == 0 &&
        reinterpret_cast<uintptr_t>(x.scales) % alignof(float) == 0 &&
        reinterpret_cast<uintptr_t>(output) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(w.output->payload) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(w.output->scales) % 2 == 0 &&
        (!peer || reinterpret_cast<uintptr_t>(peer) % 16 == 0);
    if (fused_output) {
        core::check(attention::append(options, cache, mask, position, batch.n, layout, projected,
                                      query, context, batch.stream, x, position_device, split),
                    batch.rank, "GQA attention");
        const bool use_workspace = bf16 || !shared_workspace.empty();
        core::check(quant::matmul_repacked(*w.output, x, output, n, batch.stream, peer, bf16,
                                          use_workspace ? workspace : std::span<char>{}),
                    batch.rank, "GQA output projection");
        return peer != nullptr;
    }
    core::check(attention::append(options, cache, mask, position, batch.n, layout, projected,
                                  query, context, batch.stream, {}, position_device, split),
                batch.rank, "GQA attention");
    if (gate)
        core::check(attention::apply_gate(context, gate, n * width, batch.stream), batch.rank,
                    "attention output gate");
    const bool scalar_peer = !peer || bf16 || quant::scalar_ffn_workspace(*w.output, n) != 0;
    if (n >= 32 && quant::repacked_supported(*w.output, n) && scalar_peer && x.values &&
        x.scales) {
        core::check(quant::quantize_repacked(context, x, n, w.output->layout.k, batch.stream),
                    batch.rank, "GQA output quantize");
        core::check(quant::matmul_repacked(*w.output, x, output, n, batch.stream, peer, bf16,
                                           workspace),
                    batch.rank, "GQA output projection");
        return peer != nullptr;
    }
    return batch.apply(*w.output, context, output, x, peer, bf16);
}

} // namespace minfer::engine
