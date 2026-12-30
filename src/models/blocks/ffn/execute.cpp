#include "models/blocks/ffn/execute.hpp"
#include "runtime/device.hpp"
#include <algorithm>

namespace minfer::engine {
namespace {
// Check stacked row counts before a fused path can write into the workspace.
size_t intermediate(const ffn::Weights &w, size_t width, unsigned experts, unsigned slots) {
    const auto k = w.down.layout.k;
    if (!width || width % 32 || width > UINT32_MAX / slots ||
        !k || k % 32 || k > UINT32_MAX / slots ||
        w.gate.layout.k != width || w.up.layout.k != width ||
        w.gate.layout.rows != experts * k || w.up.layout.rows != experts * k ||
        w.down.layout.rows != experts * width)
        throw std::invalid_argument("invalid local FFN projection dimensions");
    return slots * k;
}

ffn::Workspace workspace(Scratch &tmp, size_t count) {
    return {tmp.take(count), tmp.take(count), tmp.activations(count)};
}
} // namespace

bool dense_repacked(const ffn::Weights &w, unsigned n) {
    return quant::repacked_supported(w.gate, n) && quant::repacked_supported(w.up, n) &&
           quant::repacked_supported(w.down, n);
}

bool run_dense(Linear batch, Scratch tmp, const ffn::Weights &w, const float *input,
               quant::Activations ready, float *output, float *peer, bool bf16,
               std::span<char> weight_workspace) {
    const unsigned n = batch.n;
    if (!n || n > 4096 || !input || !output)
        throw std::invalid_argument("invalid dense FFN batch");
    const auto width = w.gate.layout.k;
    auto work = workspace(tmp, intermediate(w, width, 1, n));
    const bool grouped = dense_repacked(w, n);
    if (bf16 && (!peer || !grouped))
        throw std::invalid_argument("BF16 dense exchange requires a direct Down projection");
    auto x = ready;
    if (!grouped || !x.values || !x.scales) {
        x = tmp.activations(n * width);
        const auto status = grouped ? quant::quantize_repacked(input, x, n, width, batch.stream)
                                    : quant::quantize(input, x, n, width, batch.stream);
        core::check(status, batch.rank, "quantize dense FFN input");
    }
    const auto layout = grouped ? ffn::Layout::repacked : ffn::Layout::token_major;
    if (grouped && peer) {
        core::check(ffn::apply_hidden(w, work, x, n, batch.stream, nullptr, layout, weight_workspace),
                    batch.rank, "dense Gate/Up");
        core::check(quant::matmul_repacked(w.down, work.hidden, output, n, batch.stream, peer, bf16,
                                           weight_workspace),
                    batch.rank, "dense Down with peer write");
        return true;
    }
    core::check(ffn::apply(w, work, x, output, n, batch.stream, nullptr, nullptr, layout, weight_workspace),
                batch.rank, "dense FFN");
    return false;
}

bool run_moe(Linear batch, Scratch tmp, const moe::Weights &w, unsigned top_k,
             MoeTiles tiles, moe::SharedStream aux, const float *input,
             quant::Activations ready, ActivationLayout ready_layout, float *output, float *peer,
             bool bf16) {
    const unsigned n = batch.n;
    const auto &router = w.router.layout;
    if (!n || n > 4096 || !top_k || top_k > router.rows || router.rows > moe::max_experts ||
        n * top_k > 65535)
        throw std::invalid_argument("invalid MoE routing dimensions");
    const unsigned slots = n * top_k, experts = router.rows;
    const size_t width = router.k;
    const auto routed = intermediate(w.routed, width, experts, slots);
    const auto shared = w.shared.gate.payload ? intermediate(w.shared, width, 1, n) : 0;
    // Shared and routed projections reuse storage, but may differ in width.
    // Decode token-major ready planes are distinct from Prefill repacked ones.
    const bool token_ready = ready_layout == ActivationLayout::token_major &&
        ready.values && ready.scales;
    const bool repacked_ready = ready_layout == ActivationLayout::repacked &&
        ready.values && ready.scales;
    moe::Workspace work{tmp.take(n * experts), tmp.take<unsigned>(slots),
                        tmp.take<unsigned>(slots), tmp.take(slots),
                        w.shared_gate.payload ? tmp.take(n) : nullptr, tmp.activations(n * width),
                        workspace(tmp, std::max(routed, shared)), tmp.take(slots * width)};
    work.batch_offset = tiles.batch_offset;
    work.ready_input = token_ready ? ready : quant::Activations{};
    work.input_ready = token_ready;
    work.decode_counts = batch.moe_decode_counts;
    work.decode_count_capacity = batch.moe_decode_count_capacity;
    work.repacked_ready = repacked_ready;
    work.repacked_input = repacked_ready ? ready : tmp.activations(n * width);
    if (shared && n == 1)
        work.shared_hidden = tmp.activations(shared);
    work.repacked_tiles = tmp.take<quant::ExpertTile>(quant::repacked_tile_capacity(slots, experts));
    const bool long_gate_up = tiles.long_gate_up && tiles.wide_gate_up;
    const bool long_down = tiles.long_down && tiles.wide_down;
    if (slots > experts) {
        work.tiles = tmp.take<quant::ExpertTile>(quant::tile_capacity(slots, experts));
        work.offsets = tmp.take<unsigned>(experts + 1);
        if (tiles.wide_gate_up || tiles.wide_down) {
            constexpr auto columns = quant::ExpertTile::wide_columns;
            auto *table = tmp.take<quant::ExpertTile>(quant::tile_capacity<columns>(slots, experts));
            if (tiles.wide_gate_up)
                work.wide_tiles = table;
            if (tiles.wide_down)
                work.wide_down_tiles = table;
            constexpr auto span = quant::ExpertTile::long_columns;
            if ((long_gate_up || long_down) && slots >= experts * span) {
                work.long_tiles = tmp.take<quant::ExpertTile>(quant::tile_capacity<span>(slots, experts));
                work.long_gate_up = long_gate_up;
                work.long_down = long_down;
            }
        }
    }
    if (aux.stream && shared && n >= 256) {
        work.aux = aux;
        work.aux.hidden = tmp.activations(shared);
    }
    core::check(moe::apply(w, work, input, output, n, top_k, batch.stream, peer, bf16),
                batch.rank, "MoE");
    return peer != nullptr;
}
} // namespace minfer::engine
