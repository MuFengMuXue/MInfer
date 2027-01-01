#include "models/muse_glimmer/chat.hpp"
#include "weights/gguf.hpp"
#include "weights/hybrid.hpp"

namespace minfer::model::muse_glimmer {
namespace {
constexpr unsigned hidden = 6656, vocab = 202048, layers = 52, max_context = 1048576;
constexpr unsigned dense = 19968, window = 2048;

constexpr HybridShape shape{
    .hidden = hidden, .vocab = vocab, .layers = layers, .streams = 1,
    .q_heads = 32, .kv_heads = 2, .head = 128, .rotary = 0,
    .key_heads = 0, .value_heads = 0, .interval = 1,
    .query_layout = attention::QueryLayout::plain, .gdn_gate = gdn::OutputGate::silu};
static_assert(shape.valid());

constexpr attention::Geometry heads(unsigned layer) {
    return {16, 1, 128, (layer + 1) % 4 ? window : 0};
}

constexpr float logit_scale = 0.1961161345243454f;

void validate(const Metadata &m) {
    for (const auto &[key, value] : std::map<std::string, unsigned>{
             {"block_count", layers}, {"context_length", max_context}, {"embedding_length", hidden},
             {"feed_forward_length", dense}, {"attention.head_count", 32}, {"attention.head_count_kv", 2},
             {"attention.sliding_window", window}, {"attention.key_length", 128}, {"attention.value_length", 128}})
        if (m.number("muse-glimmer." + key) != value)
            throw std::runtime_error("incompatible muse-glimmer." + key);
    for (const auto &[key, value] : std::map<std::string, float>{
             {"rope.freq_base", 500000.f}, {"attention.layer_norm_rms_epsilon", 1e-5f},
             {"final_logit_softcapping", 20.f}, {"logit_scale", logit_scale}})
        if (float(m.reals.at("muse-glimmer." + key)) != value)
            throw std::runtime_error("incompatible muse-glimmer." + key);
    const auto &swa = m.arrays.at("muse-glimmer.attention.sliding_window_pattern");
    for (unsigned i = 0; i < layers; ++i)
        if (swa.size() != layers || swa[i] != bool(heads(i).window))
            throw std::runtime_error("invalid Glimmer sliding window pattern");
    if (m.tokens.size() != vocab || m.strings.at("tokenizer.ggml.pre") != "inkling2" ||
        m.number("tokenizer.ggml.bos_token_id") != 200000 || m.number("tokenizer.ggml.eos_token_id") != 200001 ||
        m.number("tokenizer.ggml.eot_token_id") != 200008 || m.tokens[200008] != "<|eot|>" ||
        m.tokens[200007] != "<|eom|>" || m.tokens[200000] != "<|begin_of_text|>" || m.tokens[200022] != "<|start|>" ||
        m.tokens[200023] != "<|message|>")
        throw std::runtime_error("invalid Glimmer vocabulary");
}

void validate_type(const Tensor &expected, const Tensor &actual) {
    if (actual.type != expected.type)
        throw std::runtime_error(actual.name + " expected " + format(expected.type).name);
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
    add("token_embd.weight", {hidden, vocab}, q8, {host, {}});
    add("output.weight", {hidden, vocab}, q8, halves(rows, vocab));
    add("output_norm.weight", {hidden}, f32);
    for (unsigned i = 0; i < layers; ++i) {
        prefix = "blk." + std::to_string(i) + ".";
        for (const auto *name : {"attn_norm.weight", "post_attention_norm.weight",
                                 "ffn_norm.weight", "post_ffw_norm.weight"})
            add(name, {hidden}, f32);
        add("attn_q_norm.weight", {128}, f32);
        add("attn_k_norm.weight", {128}, f32);
        add("attn_q.weight", {hidden, 4096}, iq4, halves(rows, 4096));
        add("attn_gate.weight", {hidden, 4096}, iq4, halves(rows, 4096));
        add("attn_k.weight", {hidden, 256}, iq4, halves(rows, 256));
        add("attn_v.weight", {hidden, 256}, q8, halves(rows, 256));
        add("attn_output.weight", {4096, hidden}, iq4, halves(columns, 4096));
        add("ffn_gate.weight", {hidden, dense}, iq4, halves(rows, dense));
        add("ffn_up.weight", {hidden, dense}, iq4, halves(rows, dense));
        add("ffn_down.weight", {dense, hidden}, iq4, halves(columns, dense));
    }
    return weights;
}

ExecutionPlan build_plan() {
    std::array<LayerSpec, layers> specs;
    std::array<LayerUse, layers> order;
    for (unsigned i = 0; i < layers; ++i) {
        specs[i] = {Attention::gqa, FeedForward::dense, dense / 2, Residual::add, false, heads(i)};
        // Global attention is NoPE. Only the three local layers per group rotate Q/K.
        if (specs[i].heads.window) {
            specs[i].rotary = 128;
            specs[i].rope_base = 500000.f;
        }
        specs[i].separate_attention_gate = true;
        specs[i].post_norm_epsilon = 1e-8f;
        order[i] = {i, i};
    }
    return ExecutionPlan(specs, order, 20.f);
}

const ExecutionPlan &plan() {
    static const auto instance = build_plan();
    return instance;
}

SessionLayout storage(unsigned context, unsigned batch) {
    if (!context || context > max_context)
        throw std::invalid_argument("context exceeds Glimmer limit");
    SessionLayout layout;
    layout.capacity = context;
    layout.vocab = vocab;
    layout.allocate_kv(plan(), batch);
    return layout;
}

constexpr size_t scratch = 192u << 10;
RuntimeMemory memory(unsigned context, unsigned batch, unsigned rows) {
    const auto layout = storage(context, batch);
    const size_t scores = size_t(std::min(rows, score_tile)) * (vocab / 2) * sizeof(float);
    return {0, layout.kv_bytes, 0, scores + size_t(rows) * scratch + (64u << 10),
            plan_checkpoint(layout).rank_bytes, 0};
}
} // namespace

HybridConfig configure(const Metadata &, unsigned context, unsigned batch) {
    HybridConfig config{shape, plan(), storage(context, batch), {{shape.rotary, 500000.f, 1e-5f, nullptr, true}}, scratch};
    config.normalize_embedding = true;
    config.logit_scale = logit_scale;
    return config;
}

constinit const Architecture architecture{"muse-glimmer", {}, hidden, validate, schema, validate_type,
                                         memory, "<|start|>", nullptr, nullptr, 200008};
} // namespace minfer::model::muse_glimmer
