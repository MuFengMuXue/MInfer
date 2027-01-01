#include "engine/hybrid/card.hpp"
#include "models/blocks/ple/workspace.hpp"
#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace minfer::engine {
using namespace hybrid_detail;

namespace {
bool allow_unit_decode_split() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_UNIT_DECODE_SPLIT");
        return !e || std::string_view(e) != "0";
    }();
    const char *parts = std::getenv("MINFER_QSA_FLASH_PARTS");
    return enabled && (!parts || std::string_view(parts) != "0");
}
} // namespace

void HybridRunner::Card::bind_plan(const model::ExecutionPlan &plan) {
    bound.clear();
    bound.reserve(plan.steps().size());
    ple_used = false;
    ple_table_rows = UINT32_MAX;
    for (const auto &step : plan.steps()) {
        const auto &spec = step.spec;
        const auto &b = blocks.at(step.weight_id);
        BoundStep bs{};
        bs.spec = spec;
        bs.attn_mixer = b.mixer(spec.residual);
        bs.ffn_mixer = b.mixer(spec.residual, ffn_norm);
        if (spec.ple) {
            ple_used = true;
            const auto &filter = b("ple_conv1d");
            bs.ple = {root("per_layer_token_embd"),
                      b("ple_key"),
                      b("ple_value"),
                      b.fp("ple_norm_key"),
                      b.fp("ple_norm_query"),
                      b.fp("ple_norm_conv"),
                      filter.payload,
                      filter.layout.type};
            ple_table_rows = unsigned(bs.ple.table.layout.rows);
        }
        if (spec.attention == model::Attention::gdn) {
            bs.gdn = {
                &b("attn_qkv_gate"),
                &b("ssm_beta_alpha"),
                &b("ssm_out"),
                {b.fp("ssm_conv1d"), b.fp("ssm_dt", ".bias"), b.fp("ssm_a", ""), b.fp("ssm_norm")}};
        } else {
            if (spec.attention == model::Attention::qsa)
                bs.index = {b("indexer.q_proj"), b("indexer.k_proj"), b.fp("indexer.q_norm"),
                            b.fp("indexer.k_norm")};
            bs.gqa = {&b("attn_q"), &b("attn_k"), spec.shared_kv_projection ? &b("attn_k") : &b("attn_v"),
                      &b("attn_output"), b.fp("attn_q_norm"), b.fp("attn_k_norm")};
        }
        if (spec.separate_attention_gate)
            bs.gqa.gate = &b("attn_gate");
        if (spec.post_norm_epsilon) {
            bs.post_attention = b.fp("post_attention_norm");
            bs.post_ffn = b.fp("post_ffw_norm");
        }
        if (spec.frequency_factors)
            bs.rope_factors = root.fp("rope_freqs");
        if (spec.parallel_ffn) {
            bs.dense = {b("ffn_gate"), b("ffn_up"), b("ffn_down"), spec.shared_activation};
            bs.moe = {b("ffn_gate_inp"), b.expert("exps", spec.activation), {}, {}, spec.routing};
            bs.moe.expert_scale = b.fp("ffn_down_exps", ".scale");
            bs.post_attention = b.fp("post_attention_norm");
            bs.pre_routed = b.fp("pre_ffw_norm_2");
            bs.router_scale = b.fp("ffn_gate_inp", ".scale");
            bs.post_dense = b.fp("post_ffw_norm_1");
            bs.post_routed = b.fp("post_ffw_norm_2");
            bs.post_ffn = b.fp("post_ffw_norm");
            bs.layer_scale = b.fp("layer_output_scale");
        } else if (spec.ffn == model::FeedForward::dense) {
            bs.dense = {b("ffn_gate"), b("ffn_up"), b("ffn_down"), spec.activation};
        } else {
            bs.moe = {b("ffn_gate_inp"), b.expert("exps", spec.activation), b("ffn_gate_inp_shexp"),
                      b.expert("shexp", spec.shared_activation), spec.routing};
        }
        bound.push_back(bs);
    }
    final_mixer = root.mixer(plan.residual());
    output_weight = root("output");
    token_table = root("token_embd");
}

void HybridRunner::Card::apply_ple(const BoundStep &step, ple::History history, unsigned pos,
                            std::span<const uint32_t> rows) {
    const auto groups = path.shape();
    const auto work = ple::workspace(scratch, groups, rows.size() / heads_for(step), rows.size());
    check(ple::apply(groups, step.ple, history, work, rows, pos, path.values(), stream), rank, "PLE");
}

void HybridRunner::Card::apply_ple_row(const BoundStep &step, ple::History history, unsigned pos,
                                       std::span<const uint32_t> rows, unsigned row) {
    const auto groups = path.shape();
    const auto work = ple::workspace(scratch, groups, rows.size() / heads_for(step), rows.size());
    float *residual = path.values() + size_t(row) * groups.channels();
    check(ple::apply(groups, step.ple, history, work, rows, pos, residual, stream), rank, "PLE");
}

void HybridRunner::Card::apply_ple_device(const BoundStep &step, ple::History history,
                                          const unsigned *position, unsigned row, unsigned tokens,
                                          ple::Snapshots snapshots) {
    const auto groups = path.shape();
    const unsigned heads = heads_for(step);
    const auto work = ple::workspace(scratch, groups, tokens, tokens * heads);
    check(ple::apply_device(groups, step.ple, history, work, ple_rows_dev + row * heads, tokens * heads,
                            position, path.values() + row * groups.channels(), stream, snapshots),
          rank, "PLE");
}

unsigned HybridRunner::Card::heads_for(const BoundStep &step) const {
    return path.shape().width / unsigned(step.ple.table.layout.k);
}

bool HybridRunner::Card::recurrent(const BoundStep &step, gdn::State state, unsigned n, float *out, float *peer,
                            bool bf16) {
    const gdn::Shape local{shape.key_heads / 2, shape.value_heads / 2, path.shape().epsilon,
                           shape.gdn_gate};
    return run_gdn({rank, stream, n}, scratch, local, step.gdn, state, gdn_scan, path.input(),
                   path.ready_input(), out, peer, bf16, {scalar_workspace, scalar_workspace_bytes});
}

bool HybridRunner::Card::recurrent_row(const BoundStep &step, gdn::State state,
                                       const float *input, quant::Activations ready, float *out) {
    const gdn::Shape local{shape.key_heads / 2, shape.value_heads / 2, path.shape().epsilon,
                           shape.gdn_gate};
    return run_gdn({rank, stream, 1}, scratch, local, step.gdn, state, gdn_scan, input, ready, out,
                   nullptr, false);
}

bool HybridRunner::Card::attend_row(const BoundStep &step, LayerState state, unsigned pos,
                                    const float *input, quant::Activations ready, float *out,
                                    const unsigned *device_pos, qsa::Selection selection) {
    const Linear batch{rank, stream, 1};
    auto options = step.options(attention);
    if (step.spec.attention == model::Attention::gqa) {
        const auto &heads = state.kv.heads;
        if (options.unit_score && !options.split_parts && allow_unit_decode_split())
            options.split_parts = 8;
        if (options.dense_flash && heads.block_key && heads.block_value && !options.split_parts)
            options.split_parts = 8;
        return run_gqa(batch, scratch, options, shape.query_layout, step.gqa, state.kv, pos, input,
                       ready, out, nullptr, false, {}, device_pos);
    }
    options.dense_flash = false;
    return run_qsa(batch, scratch, options, shape.query_layout, step.gqa, state.kv,
                   {index, state.index, step.index}, pos, input, ready, out, nullptr, false,
                   device_pos, selection);
}

bool HybridRunner::Card::feed_forward_row(const BoundStep &step, const float *input,
                                          quant::Activations ready, ActivationLayout ready_layout,
                                          float *out) {
    const Linear batch{rank, stream, 1, moe_decode_counts, moe_decode_count_capacity};
    if (step.spec.ffn == model::FeedForward::dense)
        return run_dense(batch, scratch, step.dense, input, ready, out, nullptr, false,
                         {scalar_workspace, scalar_workspace_bytes});
    auto tiles = moe_tiles;
    tiles.batch_offset = 0;
    return run_moe(batch, scratch, step.moe, step.spec.top_k, tiles, aux, input, ready,
                   ready_layout, out, nullptr, false);
}

bool HybridRunner::Card::attend(const BoundStep &step, LayerState state, unsigned pos, unsigned n,
                                float *out, float *peer, bool bf16, const unsigned *position,
                                qsa::Selection selection) {
    const Linear batch{rank, stream, n};
    auto options = step.options(attention);
    if (step.spec.attention == model::Attention::gqa) {
        const auto &heads = state.kv.heads;
        if (n == 1 && options.unit_score && !options.split_parts && allow_unit_decode_split())
            options.split_parts = 8;
        if (n == 1 && options.dense_flash && heads.block_key && heads.block_value &&
            !options.split_parts)
            options.split_parts = 8;
        return run_gqa(batch, scratch, options, shape.query_layout, step.gqa, state.kv, pos,
                       path.input(), path.ready_input(), out, peer, bf16, {}, position,
                       {scalar_workspace, scalar_workspace_bytes});
    }
    // A short QSA prefix can be unmasked. Keep its original dispatch.
    options.dense_flash = false;
    return run_qsa(batch, scratch, options, shape.query_layout, step.gqa, state.kv,
                   {index, state.index, step.index}, pos, path.input(), path.ready_input(), out,
                   peer, bf16, position, selection);
}

bool HybridRunner::Card::feed_forward(const BoundStep &step, unsigned n, float *out, float *peer,
                                bool bf16, unsigned batch_offset) {
    const Linear batch{rank, stream, n, moe_decode_counts, moe_decode_count_capacity};
    if (step.spec.ffn == model::FeedForward::dense)
        return run_dense(batch, scratch, step.dense, path.input(), path.ready_input(), out, peer, bf16,
                         {scalar_workspace, scalar_workspace_bytes});
    auto tiles = moe_tiles;
    tiles.batch_offset = batch_offset;
    return run_moe(batch, scratch, step.moe, step.spec.top_k, tiles, aux, path.input(),
                   path.ready_input(), path.ready_layout(), out, peer, bf16);
}

void HybridRunner::Card::scale_embedding(unsigned n, float scale) {
    if (normalize_embedding)
        check(unit_rms_norm(path.shape(), n, path.values(), stream), rank, "embedding RMSNorm");
    if (scale != 1.f)
        check(scale_values(path.values(), n * shape.hidden, scale, nullptr, stream), rank, "scale embeddings");
}

void HybridRunner::Card::update_branch(const BoundStep &step, bool ffn, float *out, unsigned n,
                                        const uint16_t *peer) {
    if (const auto *weight = ffn ? step.post_ffn : step.post_attention) {
        auto groups = path.shape();
        if (step.spec.post_norm_epsilon)
            groups.epsilon = step.spec.post_norm_epsilon;
        check(rms_norm(groups, n, out, weight, out, stream), rank, "branch post-norm");
    }
    path.update(out, n, peer);
}

// The first scratch span holds the normalized dense result between reductions.
// Both branches read the same residual. The router has a third normalization.
void HybridRunner::Card::project_branch(const BoundStep &step, unsigned n, bool routed, float *out) {
    const unsigned words = n * shape.hidden;
    auto tmp = scratch;
    tmp.take(words);
    auto *input = path.input_buffer();
    const auto *norm = routed ? step.pre_routed : step.ffn_mixer.norm;
    check(rms_norm(path.shape(), n, path.values(), norm, input, stream), rank, "branch input norm");
    const Linear batch{rank, stream, n};
    if (!routed) {
        run_dense(batch, tmp, step.dense, input, {}, out, nullptr, false,
                  {scalar_workspace, scalar_workspace_bytes});
        return;
    }
    auto *router = tmp.take(words);
    check(scaled_rms_norm(path.shape(), n, path.values(), 1.f / std::sqrt(float(shape.hidden)),
                          step.router_scale, router, stream), rank, "router norm");
    auto moe = step.moe;
    moe.router_input = router;
    run_moe(batch, tmp, moe, step.spec.top_k, moe_tiles, {}, input, {},
            ActivationLayout::none, out, nullptr, false);
}

void HybridRunner::Card::finish_branch(const BoundStep &step, unsigned n, bool routed, float *out) {
    const unsigned words = n * shape.hidden;
    auto tmp = scratch;
    auto *dense = tmp.take(words);
    const auto groups = path.shape();
    if (!routed) {
        check(rms_norm(groups, n, out, step.post_dense, dense, stream), rank, "dense post-norm");
        return;
    }
    check(rms_norm(groups, n, out, step.post_routed, out, stream), rank, "expert post-norm");
    check(add_f32(dense, out, out, words, stream), rank, "sum branches");
    check(rms_norm(groups, n, out, step.post_ffn, out, stream), rank, "FFN post-norm");
    path.update(out, n);
    check(scale_values(path.values(), words, 1.f, step.layer_scale, stream), rank, "layer output scale");
}

void HybridRunner::Card::output(unsigned start, unsigned count, float cap) {
    const auto *normalized = path.finish(scratch, final_mixer, start, count);
    auto tmp = scratch;
    Linear{rank, stream, count}.apply(output_weight, normalized, scores,
                                      tmp.activations(count * shape.hidden));
    if (logit_scale != 1.f)
        check(scale_values(scores, count * shard_width, logit_scale, nullptr, stream), rank, "scale logits");
    if (cap > 0)
        check(softcap(scores, count * shard_width, cap, stream), rank, "softcap logits");
}

void HybridRunner::Card::partition(std::span<const uint32_t> targets, LogPartition *host) {
    auto tmp = scratch;
    auto *ids = tmp.take<unsigned>(targets.size());
    auto *parts = tmp.take<LogPartition>(targets.size());
    check(hipMemcpyAsync(ids, targets.data(), targets.size_bytes(), hipMemcpyHostToDevice, stream), rank,
          "upload targets");
    check(log_partition(scores, shard_width, rank * shard_width, ids, targets.size(), parts, stream),
          rank, "partition vocabulary");
    check(hipMemcpyAsync(host, parts, targets.size() * sizeof(LogPartition), hipMemcpyDeviceToHost,
                         stream),
          rank, "read partition");
}

void HybridRunner::Card::read(float *host, unsigned count) {
    check(
        hipMemcpyAsync(host, scores, count * shard_width * sizeof(float), hipMemcpyDeviceToHost, stream),
        rank, "read vocabulary shard");
}

void HybridRunner::Card::greedy_rows(unsigned count) {
    auto tmp = scratch;
    auto *partials = tmp.take<GreedyCandidate>(count * vocab_candidate_partials);
    check(vocab_candidate(scores, shard_width, unsigned(rank) * shard_width, candidate,
                          partials, stream, nullptr, count), rank, "batch greedy candidates");
    read_greedy_rows(count);
}

void HybridRunner::Card::greedy_launch() {
    if (shortlist_greedy)
        return;
    check(
        vocab_candidate(scores, shard_width, rank * shard_width, candidate, candidate_partials, stream),
        rank, "greedy candidate");
}

void HybridRunner::Card::read_greedy() {
    check(hipMemcpyAsync(candidate_host, candidate, sizeof(GreedyCandidate), hipMemcpyDeviceToHost,
                         stream),
          rank, "read greedy candidate");
}

void HybridRunner::Card::read_greedy_rows(unsigned count) {
    check(hipMemcpyAsync(candidate_host, candidate, count * sizeof(GreedyCandidate),
                         hipMemcpyDeviceToHost, stream),
          rank, "read greedy candidates");
}

void HybridRunner::Card::greedy_candidate() {
    greedy_launch();
    read_greedy();
}

} // namespace minfer::engine
