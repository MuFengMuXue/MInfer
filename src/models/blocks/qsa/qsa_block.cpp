#include "models/blocks/qsa/qsa_block.hpp"
#include "runtime/device.hpp"

namespace minfer::engine {

bool run_qsa(Linear batch, Scratch tmp, attention::Options options, attention::QueryLayout layout,
             const GqaWeights &weights, attention::Cache cache, QsaIndex index, unsigned position,
             const float *input, quant::Activations ready, float *output, float *peer, bool bf16,
             const unsigned *position_device, qsa::Selection selection) {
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
                          batch.n, mask, batch.stream, emit_ids);
        core::check(status, batch.rank, "QSA index");
    }
    // Start projections after the live mask in the same scratch arena.
    return run_gqa(batch, tmp, options, layout, weights, cache, position, input, ready, output,
                   peer, bf16, mask, position_device);
}

} // namespace minfer::engine
