#include "models/gemma4/chat.hpp"
#include "weights/gguf.hpp"
#include "weights/hybrid.hpp"

namespace minfer::model::gemma4 {
namespace {
constexpr unsigned hidden = 2816, vocab = 262144, layers = 30, max_context = 262144;
constexpr unsigned experts = 128, top_k = 8, inner = 704, dense = 2112, window = 1024;

constexpr HybridShape shape{
    .hidden = hidden, .vocab = vocab, .layers = layers, .streams = 1,
    .q_heads = 16, .kv_heads = 2, .head = 512, .rotary = 512,
    .key_heads = 0, .value_heads = 0, .interval = 6,
    .query_layout = attention::QueryLayout::plain, .gdn_gate = gdn::OutputGate::silu};
static_assert(shape.valid());

constexpr attention::Geometry heads(unsigned layer) {
    return (layer + 1) % 6 ? attention::Geometry{8, 4, 256, window}
                           : attention::Geometry{8, 1, 512, 0};
}

void validate(const Metadata &m) {
    const std::map<std::string, unsigned> expected{
        {"block_count", layers}, {"context_length", max_context}, {"embedding_length", hidden},
        {"feed_forward_length", dense}, {"expert_count", experts}, {"expert_used_count", top_k},
        {"expert_feed_forward_length", inner}, {"attention.head_count", 16},
        {"attention.sliding_window", window}, {"attention.shared_kv_layers", 0},
        {"embedding_length_per_layer_input", 0}, {"attention.key_length", 512},
        {"attention.value_length", 512}, {"attention.key_length_swa", 256},
        {"attention.value_length_swa", 256}, {"rope.dimension_count", 512},
        {"rope.dimension_count_swa", 256}};
    for (const auto &[key, value] : expected)
        if (m.number("gemma4." + key) != value)
            throw std::runtime_error("incompatible gemma4." + key);
    for (const auto &[key, value] : std::map<std::string, float>{
             {"rope.freq_base", 1e6f}, {"rope.freq_base_swa", 1e4f},
             {"attention.layer_norm_rms_epsilon", 1e-6f}, {"final_logit_softcapping", 30.f}}) {
        const auto it = m.reals.find("gemma4." + key);
        if (it == m.reals.end() || float(it->second) != value)
            throw std::runtime_error("incompatible gemma4." + key);
    }
    const auto &kv = m.arrays.at("gemma4.attention.head_count_kv");
    const auto &swa = m.arrays.at("gemma4.attention.sliding_window_pattern");
    if (kv.size() != layers || swa.size() != layers)
        throw std::runtime_error("invalid Gemma 4 attention arrays");
    for (unsigned i = 0; i < layers; ++i)
        if (kv[i] != 2 * heads(i).kv_heads || swa[i] != bool(heads(i).window))
            throw std::runtime_error("incompatible Gemma 4 attention layer " + std::to_string(i));
    if (m.tokens.size() != vocab || m.strings.at("tokenizer.ggml.model") != "gemma4" ||
        m.number("tokenizer.ggml.bos_token_id") != 2 || m.number("tokenizer.ggml.eos_token_id") != 106 ||
        m.tokens[2] != "<bos>" || m.tokens[106] != "<turn|>" || m.tokens[1] != "<eos>")
        throw std::runtime_error("invalid Gemma 4 vocabulary");
}

void validate_type(const Tensor &expected, const Tensor &actual) {
    if (actual.type != expected.type)
        throw std::runtime_error(actual.name + " expected " + format(expected.type).name);
}

// Each source expert contains both projections. Gather all local gates first,
// then all local ups, so both can be bound as ordinary expert matrices.
Slice gate_up() {
    Slice result{Placement::rows, {}};
    for (unsigned rank : {0u, 1u})
        for (unsigned plane : {0u, 1u})
            for (unsigned e = 0; e < experts; ++e)
                result.ranges[rank].push_back({(2 * e + plane) * inner + rank * (inner / 2), inner / 2});
    return result;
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
    add("token_embd.weight", {hidden, vocab}, q8);
    add("output_norm.weight", {hidden}, f32);
    add("rope_freqs.weight", {256}, f32);
    for (unsigned i = 0; i < layers; ++i) {
        prefix = "blk." + std::to_string(i) + ".";
        const auto h = heads(i);
        const unsigned q = 2 * h.queries * h.width, kv = 2 * h.kv_heads * h.width;
        add("attn_q.weight", {hidden, q}, q8, halves(rows, q));
        add("attn_k.weight", {hidden, kv}, q8, halves(rows, kv));
        if (h.window)
            add("attn_v.weight", {hidden, kv}, q8, halves(rows, kv));
        add("attn_output.weight", {q, hidden}, q8, halves(columns, q));
        add("attn_q_norm.weight", {h.width}, f32);
        add("attn_k_norm.weight", {h.width}, f32);
        for (const auto *name : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
                                 "pre_ffw_norm_2.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight",
                                 "post_ffw_norm.weight", "ffn_gate_inp.scale"})
            add(name, {hidden}, f32);
        add("layer_output_scale.weight", {1}, f32);
        add("ffn_gate.weight", {hidden, dense}, q8, halves(rows, dense));
        add("ffn_up.weight", {hidden, dense}, q8, halves(rows, dense));
        add("ffn_down.weight", {dense, hidden}, q8, halves(columns, dense));
        add("ffn_gate_inp.weight", {hidden, experts}, f32);
        add("ffn_gate_up_exps.weight", {hidden, 2 * inner, experts}, iq4, gate_up());
        add("ffn_down_exps.weight", {inner, hidden, experts}, iq4, halves(columns, inner));
        add("ffn_down_exps.scale", {experts}, f32);
    }
    return weights;
}

std::vector<RowView> views(unsigned rank) {
    std::vector<RowView> result{{"output.weight", "token_embd.weight", rank * (vocab / 2), vocab / 2}};
    constexpr unsigned count = experts * (inner / 2);
    for (unsigned i = 0; i < layers; ++i) {
        const auto p = "blk." + std::to_string(i) + ".ffn_";
        result.push_back({p + "gate_exps.weight", p + "gate_up_exps.weight", 0, count});
        result.push_back({p + "up_exps.weight", p + "gate_up_exps.weight", count, count});
    }
    return result;
}

ExecutionPlan build_plan() {
    std::array<LayerSpec, layers> specs;
    std::array<LayerUse, layers> order;
    for (unsigned i = 0; i < layers; ++i) {
        specs[i] = {Attention::gqa, FeedForward::moe, inner, Residual::add, false, heads(i), top_k,
                    {ffn::Activation::gelu_tanh}, {ffn::Activation::gelu_tanh}};
        auto &s = specs[i];
        s.rotary = s.heads.width;
        s.rope_base = s.heads.window ? 1e4f : 1e6f;
        s.frequency_factors = s.shared_kv_projection = !s.heads.window;
        s.normalize_value = s.unit_score = s.parallel_ffn = true;
        order[i] = {i, i};
    }
    return ExecutionPlan(specs, order, 30.f);
}

const ExecutionPlan &plan() {
    static const auto instance = build_plan();
    return instance;
}

SessionLayout storage(unsigned context, unsigned batch) {
    if (!context || context > max_context)
        throw std::invalid_argument("context exceeds Gemma 4 26B limit");
    SessionLayout layout;
    layout.capacity = context;
    layout.vocab = vocab;
    layout.allocate_kv(plan(), batch);
    return layout;
}

// Includes routed partials, dense post-norm and independent router input.
constexpr size_t scratch = 320u << 10;
RuntimeMemory memory(unsigned context, unsigned batch, unsigned rows) {
    const auto layout = storage(context, batch);
    const size_t scores = size_t(std::min(rows, score_tile)) * (vocab / 2) * sizeof(float);
    return {0, layout.kv_bytes, 0, scores + size_t(rows) * scratch + (64u << 10),
            plan_checkpoint(layout).rank_bytes, 0};
}
} // namespace

HybridConfig configure(const Metadata &, unsigned context, unsigned batch) {
    HybridConfig config{shape, plan(), storage(context, batch), {{512, 1e6f, 1e-6f}}, scratch};
    config.experts = experts;
    config.top_k = top_k;
    config.embedding_scale = std::sqrt(float(hidden));
    return config;
}

constinit const Architecture architecture{"gemma4", {}, hidden, validate, schema, validate_type,
                                         memory, "<|turn>", nullptr, views, 1};
} // namespace minfer::model::gemma4
