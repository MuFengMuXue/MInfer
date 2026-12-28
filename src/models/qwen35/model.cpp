#include "models/qwen35/config.hpp"
#include "weights/hybrid.hpp"
#include "weights/gguf.hpp"
#include <algorithm>

namespace minfer::model::q35 {
namespace {
// Qwen3.5-9B text checkpoint. Reject other family sizes before allocating VRAM.
constexpr HybridShape shape{
    .hidden = 4096, .vocab = 248320, .layers = 32, .streams = 1,
    .q_heads = 16, .kv_heads = 4, .head = 256, .rotary = 64,
    .key_heads = 16, .value_heads = 32, .interval = 4,
    .query_layout = attention::QueryLayout::sigmoid_gate, .gdn_gate = gdn::OutputGate::silu};
constexpr unsigned intermediate = 12288, max_context = 262144;
static_assert(shape.valid() && intermediate % 2 == 0);

void validate(const Metadata &m) {
    const std::map<std::string, unsigned> expected{
        {"block_count", shape.layers}, {"context_length", max_context},
        {"embedding_length", shape.hidden}, {"feed_forward_length", intermediate},
        {"attention.head_count", shape.q_heads}, {"attention.head_count_kv", shape.kv_heads},
        {"attention.key_length", shape.head}, {"attention.value_length", shape.head},
        {"ssm.conv_kernel", shape.taps}, {"ssm.state_size", shape.state},
        {"ssm.group_count", shape.key_heads}, {"ssm.time_step_rank", shape.value_heads},
        {"ssm.inner_size", shape.values()}, {"full_attention_interval", shape.interval},
        {"rope.dimension_count", shape.rotary}};
    for (const auto &[key, value] : expected)
        if (m.number("qwen35." + key) != value)
            throw std::runtime_error("incompatible qwen35." + key);
    const auto sections = m.arrays.find("qwen35.rope.dimension_sections");
    if (sections == m.arrays.end() || sections->second != std::vector<uint64_t>{11, 11, 10, 0})
        throw std::runtime_error("incompatible qwen35.rope.dimension_sections");
    if (m.tokens.size() != shape.vocab || m.number("tokenizer.ggml.eos_token_id") >= shape.vocab)
        throw std::runtime_error("invalid Qwen3.5 vocabulary");
    (void)shape.attention_options(m, architecture.name);
}

void validate_type(const Tensor &expected, const Tensor &t) {
    if (expected.type == Type::q8 ? t.type != Type::q8 && t.type != Type::iq4
                                  : t.type != expected.type)
        throw std::runtime_error(t.name + " unsupported Qwen3.5 type " + format(t.type).name);
}

const ExecutionPlan &execution_plan() {
    static const ExecutionPlan plan = [] {
        std::array<LayerSpec, shape.layers> specs;
        std::array<LayerUse, shape.layers> order;
        for (unsigned i = 0; i < shape.layers; ++i) {
            specs[i] = {shape.full(i) ? Attention::gqa : Attention::gdn, FeedForward::dense,
                        intermediate, Residual::add, false,
                        shape.full(i) ? shape.local_heads() : attention::Geometry{}};
            order[i] = {i, i};
        }
        return ExecutionPlan(specs, order);
    }();
    return plan;
}

std::vector<Weight> schema() {
    using enum Placement;
    using enum Type;
    std::vector<Weight> weights;
    std::string prefix;
    auto add = [&](std::string name, std::vector<uint64_t> dims, Type type, Slice slice = {}) {
        weights.push_back({{prefix + name, std::move(dims), type}, std::move(slice)});
        validate_slice(weights.back());
    };
    add("token_embd.weight", {shape.hidden, shape.vocab}, q8, {host, {}});
    add("output.weight", {shape.hidden, shape.vocab}, q8, halves(rows, shape.vocab));
    add("output_norm.weight", {shape.hidden}, f32);
    for (const auto &step : execution_plan().steps()) {
        prefix = "blk." + std::to_string(step.weight_id) + ".";
        add("attn_norm.weight", {shape.hidden}, f32);
        add("post_attention_norm.weight", {shape.hidden}, f32);
        dense_weights(shape, step.spec.intermediate, add);
        if (step.spec.attention == Attention::gqa)
            gqa_weights(shape, add);
        else
            gdn_weights(shape, GdnProjections::separate, add);
    }
    return weights;
}

std::vector<RowStack> projections() {
    std::vector<RowStack> stacks;
    for (const auto &step : execution_plan().steps()) {
        if (step.spec.attention != Attention::gdn)
            continue;
        const auto p = "blk." + std::to_string(step.weight_id) + ".";
        stacks.push_back({p + "attn_qkv_gate.weight", p + "attn_qkv.weight", p + "attn_gate.weight"});
        stacks.push_back({p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight"});
    }
    return stacks;
}

SessionLayout session_layout(unsigned capacity, unsigned batch) {
    if (!capacity || capacity > max_context)
        throw std::invalid_argument("context exceeds Qwen3.5-9B limit");
    SessionLayout layout;
    layout.capacity = capacity;
    layout.vocab = shape.vocab;
    const auto &plan = execution_plan();
    layout.allocate_kv(plan, batch);
    for (const auto &step : plan.steps())
        if (step.spec.read_write() & recurrence)
            shape.reserve_gdn(layout, layout.layers[step.state_id]);
    return layout;
}

// Residual and normalized input persist. The three block workspaces overlap.
// Include all GDN scan scratch, both dense projections and Q8 activation scales.
constexpr size_t scratch_per_token() {
    const auto activation = [](size_t k) { return k + k / 32 * sizeof(float); };
    const size_t h = shape.hidden, ff = intermediate / 2, q = shape.q_heads * shape.head / 2;
    const size_t kv = shape.kv_heads * shape.head / 2;
    const size_t dense = 2 * ff * sizeof(float) + activation(ff) + activation(h);
    const size_t gqa = (shape.query_rows() / 2 + 2 * kv + q) * sizeof(float)
                     + q + q / 32 * sizeof(uint16_t) + activation(std::max(h, q));
    const size_t gdn = (shape.conv() + 3 * shape.values() / 2 + shape.keys()
                        + 2 * shape.value_heads) * sizeof(float)
                     + activation(std::max<size_t>(h, shape.values() / 2));
    return 2 * h * sizeof(float) + std::max({dense, gqa, gdn});
}

RuntimeMemory memory(unsigned context, unsigned batch, unsigned rows) {
    const auto layout = session_layout(context, batch);
    const size_t scores = std::min(rows, score_tile) * shape.shard_width() * sizeof(float);
    const size_t split = shape.local_heads().queries * 64 * (shape.head + 2) * sizeof(float);
    // Upper bound for optional split attention, greedy candidates and graph parameters.
    const size_t workspace = rows * scratch_per_token() + scores + split + (64u << 10);
    const auto checkpoint = plan_checkpoint(layout);
    return {2 * layout.history_bytes, layout.kv_bytes, 0, workspace, checkpoint.rank_bytes, 0};
}
} // namespace

constinit const Architecture architecture{"qwen35", {}, shape.hidden, validate, schema, validate_type,
                                         memory, "<|im_start|>", projections};

HybridConfig configure(const Metadata &meta, unsigned capacity, unsigned batch) {
    return {shape, execution_plan(), session_layout(capacity, batch),
            shape.attention_options(meta, architecture.name), scratch_per_token(),
            "post_attention_norm"};
}
} // namespace minfer::model::q35
