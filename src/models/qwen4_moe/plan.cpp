#include "models/qwen4_moe/config.hpp"
#include "weights/gguf.hpp"
#include "plan/hybrid.hpp"

namespace minfer::model {
using namespace q4;

const ExecutionPlan &q4::execution_plan() {
    // The current checkpoint has fixed topology. MTP is loaded separately
    // and does not participate in the ordinary prefill/decode sequence.
    static const ExecutionPlan plan = [] {
        std::array<LayerSpec, layers> weights;
        std::array<LayerUse, layers> order;
        for (unsigned i = 0; i < layers; ++i) {
            weights[i] = layer(i);
            order[i] = {i, i};
        }
        return ExecutionPlan(weights, order);
    }();
    return plan;
}

SessionLayout q4::session_layout(unsigned capacity, const ExecutionPlan &plan, unsigned batch) {
    if (!capacity || capacity > 1048576)
        throw std::invalid_argument("context 1..1048576 required");
    SessionLayout layout;
    layout.capacity = capacity;
    layout.recent_tokens = ngram - 1;
    layout.vocab = vocab;
    layout.allocate_kv(plan, batch);
    const size_t pools = capacity / pool_size;
    auto reserve = [](size_t &bytes, size_t count) {
        const auto offset = bytes;
        bytes += count;
        return offset;
    };
    auto reserve_index = [](size_t &bytes, size_t count) {
        bytes = (bytes + 15) & ~size_t(15);
        const auto offset = bytes;
        bytes += (count + 15) & ~size_t(15);
        return offset;
    };
    for (const auto &step : plan.steps()) {
        if (step.weight_id > mtp || (step.weight_id == mtp && plan.steps().size() != 1) ||
            step.spec != layer(step.weight_id))
            throw std::invalid_argument("execution plan does not match Qwen4 weights");
        auto &slot = layout.layers[step.state_id];
        const auto flags = step.spec.read_write();
        if (flags & recurrence)
            shape.reserve_gdn(layout, slot);
        if (flags & ple_history) {
            slot.taps = ple_taps;
            slot.dilation = ngram;
            slot.ple_bytes = (ple_taps - 1) * ngram * residual * sizeof(float);
            slot.ple_ring = reserve(layout.history_bytes, slot.ple_bytes);
        }
        if ((flags & index) && pools > index_top_k / pool_size) {
            slot.group = pool_size;
            slot.raw = reserve_index(layout.index_bytes, size_t(capacity) * index_dim * sizeof(uint16_t));
            slot.pooled = reserve_index(layout.index_bytes, pools * index_dim * sizeof(uint16_t));
        }
    }
    return layout;
}

attention::Options q4::local_attention(const Metadata &meta) {
    auto options = shape.attention_options(meta, architecture.name);
    if (!options.rotation.valid(index_dim))
        throw std::runtime_error("invalid Qwen4 index rotation");
    return options;
}

HybridConfig q4::configure(const Metadata &meta, unsigned capacity, unsigned batch) {
    const auto &plan = execution_plan();
    return {shape, plan, session_layout(capacity, plan, batch), local_attention(meta),
            320u << 10, "ffn_norm", indexer(meta), ple_hash(meta), experts, top_k, 2};
}

HybridConfig q4::configure_mtp(const Metadata &meta, unsigned capacity, unsigned batch) {
    // Block 40 shares the resident weights but owns a separate QSA timeline.
    static constexpr auto draft_shape = [] {
        auto s = shape;
        s.layers = layers + 1;
        return s;
    }();
    static const ExecutionPlan plan = [] {
        std::array<LayerSpec, layers + 1> weights{};
        weights[mtp] = layer(mtp);
        return ExecutionPlan(weights, std::array{LayerUse{mtp, 0}});
    }();
    auto storage = session_layout(capacity, plan, batch);
    storage.recent_tokens = 0; // No PLE in the draft layer.
    return {draft_shape, plan, std::move(storage), local_attention(meta),
            320u << 10, "ffn_norm", indexer(meta), {}, experts, top_k};
}

qsa::Index q4::indexer(const Metadata &meta) {
    return {index_heads, index_dim, pool_size, index_top_k, local_attention(meta).rotation};
}

minfer::ple::Hash q4::ple_hash(const Metadata &meta) {
    auto array = [&](const std::string &key, size_t expected) -> const std::vector<uint64_t> & {
        const auto it = meta.arrays.find("qwen4exp.ple." + key);
        if (it == meta.arrays.end() || it->second.size() != expected)
            throw std::runtime_error("invalid PLE " + key);
        return it->second;
    };
    const auto eos = meta.number("qwen4exp.ple.eos_token_id");
    if (eos >= vocab)
        throw std::runtime_error("invalid PLE EOS");
    minfer::ple::Hash hash{uint32_t(eos), array("layer_multipliers", ngram), {}};
    const auto &offsets = array("head_offsets", ple_heads);
    const auto &sizes = array("head_vocab_sizes", ple_heads);
    for (unsigned i = 0; i < ple_heads; ++i) {
        if (offsets[i] > UINT32_MAX || sizes[i] > UINT32_MAX)
            throw std::runtime_error("invalid PLE head range");
        hash.heads.push_back({uint32_t(offsets[i]), uint32_t(sizes[i])});
    }
    hash.validate(ple_rows);
    return hash;
}

} // namespace minfer::model
