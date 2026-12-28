#include "models/qwen4_moe/config.hpp"
#include "weights/gguf.hpp"
#include "weights/hybrid.hpp"
#include "models/blocks/qsa/qsa.hpp"

namespace minfer::model {
namespace {
using namespace q4;

using std::runtime_error;

void validate_meta(const Metadata &m) {
    const std::map<std::string, unsigned> expected{{"block_count", layers + 1},
                                                   {"nextn_predict_layers", 1},
                                                   {"embedding_length", hidden},
                                                   {"attention.head_count", q_heads},
                                                   {"attention.head_count_kv", kv_heads},
                                                   {"attention.key_length", head},
                                                   {"attention.value_length", head},
                                                   {"expert_count", experts},
                                                   {"expert_used_count", top_k},
                                                   {"expert_feed_forward_length", ff},
                                                   {"expert_shared_feed_forward_length", ff},
                                                   {"ssm.group_count", key_heads},
                                                   {"ssm.time_step_rank", value_heads},
                                                   {"ssm.state_size", state},
                                                   {"ssm.conv_kernel", shape.taps},
                                                   {"ssm.inner_size", values},
                                                   {"attention.indexer.top_k", index_top_k},
                                                   {"attention.indexer.head_count", index_heads},
                                                   {"attention.indexer.key_length", index_dim},
                                                   {"hyper_connection.count", streams},
                                                   {"hyper_connection.low_rank", mixer_rank},
                                                   {"embedding_length_per_layer_input", ple_width},
                                                   {"ple.ngram_size", ngram},
                                                   {"ple.heads_per_ngram", heads_per_order},
                                                   {"ple.conv_kernel", ple_taps},
                                                   {"rope.dimension_count", rotary_width}};
    for (const auto &[key, value] : expected) {
        if (m.number("qwen4exp." + key) != value)
            throw runtime_error("incompatible qwen4exp." + key);
    }
    auto require = [&](const std::string &key, const std::vector<uint64_t> &expected) {
        const auto it = m.arrays.find("qwen4exp." + key);
        if (it == m.arrays.end() || it->second != expected)
            throw runtime_error("incompatible qwen4exp." + key);
    };
    std::vector<uint64_t> ratios, recurrent;
    for (unsigned i = 0; i <= mtp; ++i) {
        const bool gdn = layer(i).attention == Attention::gdn;
        recurrent.push_back(gdn);
        ratios.push_back(gdn ? 0 : pool_size);
    }
    if (m.arrays.contains("qwen4exp.attention.recurrent_layers"))
        require("attention.recurrent_layers", recurrent);
    else if (m.number("qwen4exp.full_attention_interval") != shape.interval)
        throw runtime_error("incompatible attention interval");
    require("attention.compress_ratios", ratios);
    require("ple.layers", {q4::ple});
    require("rope.dimension_sections", {11, 11, 10, 0});
    (void)ple_hash(m);
}

void validate_type(const Tensor &expected, const Tensor &t) {
    if (t.type == Type::iq4_xs || t.type == Type::q4_1)
        throw runtime_error(t.name + " unsupported model type " + format(t.type).name);
    const bool matrix = expected.type == Type::q8;
    const bool floating = format(t.type).block == 1;
    const bool compatible =
        matrix || t.type == expected.type || (expected.type != Type::f32 && floating);
    if (!compatible)
        throw runtime_error(t.name + " invalid type " + format(t.type).name);
}

RuntimeMemory runtime_memory(unsigned context, unsigned batch, unsigned rows) {
    const auto session = session_layout(context, execution_plan(), batch);
    uint64_t index_bytes = session.index_bytes;
    if (index_bytes) {
        index_bytes += size_t(rows) * (index_heads + 1) * index_dim * sizeof(float);
        index_bytes += size_t(rows) * (context / pool_size) * (sizeof(float) + sizeof(uint8_t));
    }
    const auto checkpoint = plan_checkpoint(session);
    // Conservative reservation until all blocks report their scratch sizes.
    return {2 * session.history_bytes, session.kv_bytes, index_bytes, 1750000000ULL,
            checkpoint.rank_bytes, session.index_bytes};
}

} // namespace

constinit const Architecture q4::architecture{
    "qwen4exp", "per_layer_token_embd.weight", hidden, validate_meta, qwen4, validate_type,
    runtime_memory, "<|im_start|>"};

std::vector<Weight> qwen4() {
    using namespace q4;
    using enum Placement;
    using enum Type;
    std::vector<Weight> weights;
    std::string prefix;
    auto add = [&](std::string name, std::vector<uint64_t> dims, Type type, Slice slice = {}) {
        weights.push_back({{prefix + name, std::move(dims), type}, std::move(slice)});
        validate_slice(weights.back());
    };

    // Types here describe the Quartz reference. Bind actual GGUF types before planning.
    add("token_embd.weight", {hidden, vocab}, q8, {host, {}});
    add("per_layer_token_embd.weight", {ple_width, ple_rows}, q8, {host, {}});
    add("output.weight", {hidden, vocab}, q8, halves(rows, vocab));
    add("output_hc_norm.weight", {residual}, f32);
    add("output_hc_down.weight", {residual, mixer_rank}, q8);
    add("output_hc_up.weight", {mixer_rank, residual}, q8);

    for (unsigned i = 0; i <= mtp; ++i) {
        prefix = "blk." + std::to_string(i) + ".";
        const auto block = layer(i);
        for (std::string branch : {"hc_attn_", "hc_ffn_"}) {
            add(branch + "norm.weight", {residual}, f32);
            add(branch + "down_inject.weight", {residual, mixer_rank + streams}, q8);
            add(branch + "up.weight", {mixer_rank, residual}, q8);
        }
        const auto intermediate = block.intermediate;
        if (block.ffn == FeedForward::dense) {
            dense_weights(shape, intermediate, add);
        } else {
            add("ffn_gate_inp.weight", {hidden, experts}, f32);
            add("ffn_gate_inp_shexp.weight", {hidden}, f32);
            for (std::string op : {"ffn_gate_", "ffn_up_"}) {
                add(op + "exps.weight", {hidden, intermediate, experts}, q8, halves(rows, intermediate, experts));
                add(op + "shexp.weight", {hidden, intermediate}, q8, halves(rows, intermediate));
            }
            add("ffn_down_exps.weight", {intermediate, hidden, experts}, q8, halves(columns, intermediate));
            add("ffn_down_shexp.weight", {intermediate, hidden}, q8, halves(columns, intermediate));
        }

        if (block.attention == Attention::qsa) {
            gqa_weights(shape, add);
            add("indexer.q_proj.weight", {hidden, index_heads * index_dim}, bf16);
            add("indexer.k_proj.weight", {hidden, index_dim}, bf16);
            add("indexer.q_norm.weight", {index_dim}, f32);
            add("indexer.k_norm.weight", {index_dim}, f32);
        } else {
            gdn_weights(shape, GdnProjections::combined, add);
        }
        if (block.ple) {
            add("ple_key.weight", {hidden, residual}, q8);
            add("ple_value.weight", {hidden, hidden}, q8);
            add("ple_conv1d.weight", {ple_taps, residual}, f16);
            for (std::string op : {"key", "query", "conv"})
                add("ple_norm_" + op + ".weight", {residual}, f32);
        }
        if (i == mtp) {
            add("nextn.eh_proj.weight", {2 * hidden, hidden}, q8);
            add("nextn.enorm.weight", {hidden}, f32);
            add("nextn.hnorm.weight", {residual}, f32);
            add("nextn.hc_head_norm.weight", {residual}, f32);
            add("nextn.hc_head_down.weight", {residual, mixer_rank}, q8);
            add("nextn.hc_head_up.weight", {mixer_rank, residual}, q8);
        }
    }
    return weights;
}

} // namespace minfer::model
