#pragma once

#include "engine/hybrid/runner.hpp"
#include "models/blocks/ffn/execute.hpp"
#include "models/blocks/moe/fused_branch.hpp"
#include "models/blocks/ple/ple.hpp"
#include "models/blocks/residual/path.hpp"
#include "runtime/device.hpp"
#include "models/blocks/gdn/gdn_block.hpp"
#include "models/blocks/gqa/gqa.hpp"
#include "models/blocks/qsa/qsa_block.hpp"
#include "kernels/sampling/sampling.hpp"
#include "plan/hybrid.hpp"

#include <cstdlib>
#include <string>
#include <string_view>

namespace minfer::engine {
namespace hybrid_detail {
using core::check;
using quant::Binding;
using quant::Type;
using model::score_tile;

struct Bindings {
    const std::map<std::string, Binding> &weights;
    std::string prefix;

    const Binding &operator()(const std::string &name) const {
        return weights.at(prefix + name + ".weight");
    }
    const float *fp(const std::string &name, const std::string &suffix = ".weight") const {
        const auto &b = weights.at(prefix + name + suffix);
        if (b.layout.type != Type::f32)
            throw std::runtime_error(prefix + name + " requires F32");
        return reinterpret_cast<const float *>(b.payload);
    }
    residual::Weights mixer(model::Residual kind, const char *ffn_norm = nullptr) const {
        if (kind == model::Residual::add) {
            const auto name = prefix.empty() ? "output_norm" : ffn_norm ? ffn_norm : "attn_norm";
            return {fp(name), {}, {}};
        }
        const std::string branch = prefix.empty() ? "output_hc_" : ffn_norm ? "hc_ffn_" : "hc_attn_";
        return {fp(branch + "norm"), (*this)(branch + (prefix.empty() ? "down" : "down_inject")),
                (*this)(branch + "up")};
    }
    ffn::Weights expert(const std::string &suffix, ffn::Policy policy) const {
        return {(*this)("ffn_gate_" + suffix), (*this)("ffn_up_" + suffix),
                (*this)("ffn_down_" + suffix), policy};
    }
};

struct BoundStep {
    model::LayerSpec spec{};
    residual::Weights attn_mixer{}, ffn_mixer{};
    ple::Weights ple{};
    GdnWeights gdn{};
    qsa::Weights index{};
    GqaWeights gqa{};
    const float *rope_factors{};
    const float *post_attention{}, *pre_routed{}, *router_scale{}, *post_dense{},
                *post_routed{}, *post_ffn{}, *layer_scale{};

    attention::Options options(attention::Options defaults) const {
        if (spec.rotary) {
            defaults.rotation = {spec.rotary, spec.rope_base, defaults.rotation.epsilon, rope_factors,
                                 defaults.rotation.interleaved};
            defaults.normalize_value = spec.normalize_value;
            defaults.unit_score = spec.unit_score;
        }
        return defaults;
    }
    ffn::Weights dense{};
    moe::Weights moe{};
};

inline bool enabled(const char *name, bool default_value = false) {
    const char *env = std::getenv(name);
    if (!env)
        return default_value;
    if (std::string_view(env) == "0")
        return false;
    if (std::string_view(env) != "1")
        throw std::invalid_argument(std::string(name) + " must be 0 or 1");
    return true;
}

inline bool fuse_tp_norm(const core::Pair &pair, Groups groups, std::span<const model::LayerPlan> steps) {
    if (!pair.p2p() || groups.width != 2048 || groups.count != 4 || !enabled("MINFER_TP_NORM", true) ||
        !enabled("MINFER_RESIDUAL_DECODE_FUSED", true) || std::getenv("MINFER_INJECT_NORM") ||
        std::getenv("MINFER_INJECT_NORM_SPLIT") || std::getenv("MINFER_INJECT_NORM_MULTIWAVE"))
        return false;
    for (const auto &step : steps)
        if (step.spec.parallel_ffn || step.spec.residual != model::Residual::gated)
            return false;
    return true;
}

inline bool defer_decode_branch(const model::LayerSpec &spec, bool ffn, size_t si,
                                std::span<const model::LayerPlan> steps) {
    if (spec.residual != model::Residual::gated)
        return false;
    if (!ffn)
        return true; // Next branch is FFN of the same step (no PLE).
    if (si + 1 >= steps.size())
        return false;               // Keep the final output mixer separate.
    return !steps[si + 1].spec.ple; // Do not cross the PLE layer.
}

} // namespace hybrid_detail

struct HybridRunner::Card {
    using Bindings = hybrid_detail::Bindings;
    using BoundStep = hybrid_detail::BoundStep;

    const model::HybridShape &shape;
    unsigned shard_width;
    size_t scratch_per_token;
    const char *ffn_norm;
    bool normalize_embedding;
    float logit_scale;
    int rank;
    hipStream_t stream;
    moe::SharedStream aux{};
    const Bindings root;
    std::vector<Bindings> blocks;
    attention::Options attention;
    qsa::Index index;
    ResidualPath path;
    gdn::Scan gdn_scan{};
    MoeTiles moe_tiles{};
    char *storage{};
    size_t allocated{};
    char *scalar_workspace{};
    size_t scalar_workspace_bytes{};
    Scratch scratch{};
    float *scores{};
    std::vector<BoundStep> bound;
    residual::Weights final_mixer{};
    quant::Binding output_weight{};
    unsigned *draft_table{};
    bool shortlist_greedy{};
    quant::Binding token_table{};
    unsigned ple_table_rows{};
    unsigned ple_rows_capacity{};
    bool ple_used{};
    uint32_t *token_dev{}, *ple_rows_dev{};
    unsigned *position_dev{};
    unsigned *moe_decode_counts{};
    size_t moe_decode_count_capacity{};
    uint32_t *token_host{}, *ple_rows_host{};
    unsigned *position_host{};
    GreedyCandidate *candidate{};
    GreedyCandidate *candidate_partials{};
    GreedyCandidate *candidate_host{};
    struct GraphSlot {
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        bool attempted{};
        bool ready{};
        double build_ms{};
        unsigned nodes{};
        size_t captured_history{};
    };
    static constexpr unsigned max_parallel = 4;
    std::array<std::array<GraphSlot, size_t(qsa::Selection::count)>, max_parallel + 1> graphs{}; // Last slot is for causal verification.
    bool graph_broken{};
    moe::FusedDecodeBuffers fused{};
    void *fused_storage{};
    size_t fused_bytes{};
    bool fused_ready{};

    Card(int r, hipStream_t s, const model::ResidentWeights &weights, const model::HybridConfig &config);
    ~Card();
    void allocate(unsigned tokens, unsigned capacity, bool fuse_norm, unsigned ple_rows_max);
    bool allocate_fused(size_t step);
    void release_fused();
    void prepare_fused(const core::Pair &pair);
    void create_shared_stream();

    void bind_plan(const model::ExecutionPlan &plan);

    void apply_ple(const BoundStep &step, ple::History history, unsigned pos,
                   std::span<const uint32_t> rows);
    void apply_ple_row(const BoundStep &step, ple::History history, unsigned pos,
                       std::span<const uint32_t> rows, unsigned row);
    void apply_ple_device(const BoundStep &step, ple::History history, const unsigned *position,
                          unsigned row = 0, unsigned tokens = 1, ple::Snapshots snapshots = {});

    // PLE updates the residual consumed by the attention mixer. Keep this
    // dependency identical for ordinary submission and graph capture.
    template <class ApplyPle>
    void prepare_block(const BoundStep &step, bool ffn, unsigned n, const float *previous,
                       const uint16_t *peer, ApplyPle apply, core::Pair *exchange = nullptr) {
        if (!ffn && step.spec.ple)
            apply();
        bool quantize_next = !ffn;
        if (ffn && n == 1 && step.spec.ffn == model::FeedForward::moe && step.spec.top_k == 8 &&
            moe::decode_select_shared_supported(step.moe, n, step.spec.top_k, path.shape().width) &&
            residual::decode_up_mixed_supported(path.shape(), step.ffn_mixer.up))
            quantize_next = true;
        path.prepare(scratch, ffn ? step.ffn_mixer : step.attn_mixer, n, previous, peer, quantize_next, exchange);
    }

    void scale_embedding(unsigned n, float scale);
    void update_branch(const BoundStep &step, bool ffn, float *out, unsigned n, const uint16_t *peer);
    void project_branch(const BoundStep &step, unsigned n, bool routed, float *out);
    void finish_branch(const BoundStep &step, unsigned n, bool routed, float *out);
    unsigned heads_for(const BoundStep &step) const;
    bool recurrent(const BoundStep &step, gdn::State state, unsigned n, float *out, float *peer,
                   bool bf16);
    bool attend(const BoundStep &step, LayerState state, unsigned pos, unsigned n, float *out,
                float *peer, bool bf16, const unsigned *position = nullptr,
                qsa::Selection selection = qsa::Selection::inactive);
    bool feed_forward(const BoundStep &step, unsigned n, float *out, float *peer, bool bf16,
                      unsigned batch_offset = 0);
    bool recurrent_row(const BoundStep &step, gdn::State state, const float *input,
                       quant::Activations ready, float *out);
    bool attend_row(const BoundStep &step, LayerState state, unsigned pos, const float *input,
                    quant::Activations ready, float *out, const unsigned *device_pos = nullptr,
                    qsa::Selection selection = qsa::Selection::inactive);
    bool feed_forward_row(const BoundStep &step, const float *input, quant::Activations ready,
                          ActivationLayout ready_layout, float *out);

    // Empty tokens select the single uploaded device token during graph capture.
    void draft_input(std::span<const uint32_t> tokens, const float *source, bool prefill);
    void greedy_output(unsigned row, float cap, bool draft);
    void output(unsigned start, unsigned count, float cap);
    void partition(std::span<const uint32_t> targets, LogPartition *host);
    void read(float *host, unsigned count);
    void greedy_rows(unsigned count);
    void greedy_launch();
    void read_greedy();
    void read_greedy_rows(unsigned count);
    void greedy_candidate();
};

} // namespace minfer::engine
