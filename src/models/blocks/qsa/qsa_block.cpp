#include "models/blocks/qsa/qsa_block.hpp"
#include "runtime/device.hpp"
#include "kernels/gemm/verify.hpp"

namespace minfer::engine {

namespace {
attention::Mask select_mask(Linear batch, Scratch &tmp, attention::Options options,
                            attention::Cache cache, QsaIndex index, unsigned position,
                            const float *input, const unsigned *position_device,
                            qsa::Selection selection, bool keys_only = false) {
    attention::Mask mask{};
    if (index.state.raw) {
        const auto &shape = index.shape;
        if (!shape.group || (position_device && batch.n != 1))
            throw std::invalid_argument("invalid QSA group or device batch");
        const size_t pools = cache.capacity / shape.group;
        const size_t n = batch.n;
        qsa::Workspace work{tmp.take(n * shape.heads * shape.width), tmp.take(n * shape.width),
                            tmp.take(qsa::score_rows(batch.n, pools) * pools),
                            tmp.take<uint8_t>(n * pools)};
        const bool emit_ids = n == 1 && options.paired_decode && !options.split_parts &&
                              options.stage_decode_qk && options.skip_masked_values &&
                              cache.heads.block_key && cache.heads.block_value;
        const auto status = position_device
            ? qsa::select_device(shape, index.state, index.weights, work, input, cache.capacity,
                                 position_device, selection, mask, batch.stream, emit_ids)
            : qsa::select(shape, index.state, index.weights, work, input, cache.capacity, position,
                          batch.n, mask, batch.stream, emit_ids, keys_only);
        core::check(status, batch.rank, "QSA index");
    }
    return mask;
}
} // namespace

void fill_qsa(Linear batch, Scratch tmp, attention::Options options, const GqaWeights &w,
              attention::Cache cache, QsaIndex index, unsigned position, const float *input,
              quant::Activations ready) {
    const size_t kv = size_t(cache.heads.kv_heads) * cache.heads.width;
    if (!w.key || !w.value || !kv || w.key->layout.rows != kv || w.value->layout.rows != kv)
        throw std::invalid_argument("invalid draft KV projections");
    select_mask(batch, tmp, options, cache, index, position, input, nullptr,
                qsa::Selection::inactive, true);
    auto x = tmp.activations(batch.n * w.key->layout.k);
    auto *key = tmp.take(batch.n * kv);
    auto *value = tmp.take(batch.n * kv);
    if (batch.n >= 2 && batch.n <= 8 && ready.values && ready.scales &&
        quant::verify_q8_supported(*w.key) && quant::verify_q8_supported(*w.value)) {
        core::check(quant::verify_q8(*w.key, ready, batch.n, key, batch.stream), batch.rank, "draft K");
        core::check(quant::verify_q8(*w.value, ready, batch.n, value, batch.stream), batch.rank, "draft V");
    } else {
        batch.shared(input, ready, x, {{*w.key, key, "draft K"}, {*w.value, value, "draft V"}},
                     {tmp.next, tmp.left});
    }
    const attention::Input projected{nullptr, key, value, w.query_norm, w.key_norm};
    core::check(attention::append(options, cache, {}, position, batch.n,
                                  attention::QueryLayout::sigmoid_gate, projected, {}, nullptr,
                                  batch.stream, {}, nullptr, nullptr, true),
                batch.rank, "draft KV append");
}

bool verify_qsa(Linear batch, Scratch tmp, attention::Options options, attention::QueryLayout layout,
                const GqaWeights &w, attention::Cache cache, QsaIndex index, unsigned position,
                const float *input, quant::Activations ready, float *output,
                const unsigned *position_device, qsa::Selection selection) {
    constexpr unsigned width = 2048, qrows = 4096, kv = 256;
    const auto &heads = cache.heads;
    const unsigned n = batch.n;
    if (n < 2 || n > 8 || layout != attention::QueryLayout::sigmoid_gate ||
        heads.queries != 8 || heads.kv_heads != 1 || heads.width != kv || heads.window ||
        !ready.values || !ready.scales || !w.query || !w.key || !w.value || !w.output ||
        w.query->layout.rows != qrows || w.key->layout.rows != kv ||
        w.value->layout.rows != kv || w.output->layout.rows != width)
        return false;
    for (const auto *matrix : {w.query, w.key, w.value, w.output})
        if (!quant::verify_q8_supported(*matrix))
            return false;

    auto *q = tmp.take(n * qrows);
    auto *k = tmp.take(n * kv);
    auto *v = tmp.take(n * kv);
    auto *context = tmp.take(n * width);
    const auto x = tmp.activations(n * width);
    core::check(quant::verify_q8(*w.query, ready, n, q, batch.stream), batch.rank, "verify Q");
    core::check(quant::verify_q8(*w.key, ready, n, k, batch.stream), batch.rank, "verify K");
    core::check(quant::verify_q8(*w.value, ready, n, v, batch.stream), batch.rank, "verify V");

    // Below the tiled Flash threshold, both paths use one wave per head.
    // A single causal launch uses position_device[0] + row during graph replay.
    const bool together = !index.state.raw && cache.capacity < 512;
    const unsigned step = together ? n : 1;
    attention::Q8 query{tmp.take<int8_t>(step * width), tmp.take<uint16_t>(step * width / 32)};
    const bool fused = step == 1 && attention::quantized_output_supported(options, cache, 1);
    for (unsigned i = 0; i < n; i += step) {
        auto work = tmp;
        const auto *pos = position_device ? position_device + i : nullptr;
        const auto mask = select_mask({batch.rank, batch.stream, step}, work, options, cache, index,
                                      position + i, input + i * width, pos, selection);
        const auto count = attention::split_flash_workspace(options, cache, step);
        float *split = count && count * sizeof(float) <= work.left ? work.take(count) : nullptr;
        const attention::Input projected{q + i * qrows, k + i * kv, v + i * kv,
                                         w.query_norm, w.key_norm};
        const quant::Activations dst{x.values + i * width, x.scales + i * (width / 32)};
        core::check(attention::append(options, cache, mask, position + i, step, layout, projected,
                                      query, context + i * width, batch.stream,
                                      fused ? dst : quant::Activations{}, pos, split),
                    batch.rank, "verification QSA attention");
    }
    if (!fused)
        core::check(quant::quantize(context, x, n, width, batch.stream), batch.rank, "verify context");
    core::check(quant::verify_q8(*w.output, x, n, output, batch.stream), batch.rank, "verify QSA output");
    return true;
}

bool run_qsa(Linear batch, Scratch tmp, attention::Options options, attention::QueryLayout layout,
             const GqaWeights &weights, attention::Cache cache, QsaIndex index, unsigned position,
             const float *input, quant::Activations ready, float *output, float *peer, bool bf16,
             const unsigned *position_device, qsa::Selection selection) {
    const auto mask = select_mask(batch, tmp, options, cache, index, position, input,
                                  position_device, selection);
    // Start projections after the live mask in the same scratch arena.
    return run_gqa(batch, tmp, options, layout, weights, cache, position, input, ready, output,
                   peer, bf16, mask, position_device);
}

} // namespace minfer::engine
