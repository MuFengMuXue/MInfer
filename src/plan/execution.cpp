#include "plan/execution.hpp"
#include <stdexcept>

namespace minfer::model {
ExecutionPlan::ExecutionPlan(std::span<const LayerSpec> weights, std::span<const LayerUse> order,
                             float final_logit_cap) : logit_cap(final_logit_cap) {
    if (!std::isfinite(logit_cap) || logit_cap < 0)
        throw std::invalid_argument("invalid final logit softcap");
    if (order.empty())
        throw std::invalid_argument("empty execution plan");
    std::vector<bool> used(order.size());
    sequence.reserve(order.size());
    for (auto [weight, state] : order) {
        if (weight >= weights.size())
            throw std::invalid_argument("execution plan weight index out of range");
        if (state >= used.size() || used[state])
            throw std::invalid_argument("execution plan requires distinct, contiguous state slots");
        used[state] = true;
        const auto &spec = weights[weight];
        if (!spec.intermediate)
            throw std::invalid_argument("empty feed-forward intermediate");
        if (!spec.activation.valid() || !spec.shared_activation.valid() || !spec.routing.valid() ||
            (spec.ffn == FeedForward::moe
                ? !spec.top_k || spec.top_k > moe::max_experts
                : spec.top_k || spec.routing != moe::Routing{} || spec.shared_activation != ffn::Policy{}))
            throw std::invalid_argument("invalid feed-forward policy");
        if (spec.attention == Attention::gdn ? spec.heads != attention::Geometry{} : !spec.heads.valid())
            throw std::invalid_argument("invalid layer attention geometry");
        if (spec.separate_attention_gate && spec.attention != Attention::gqa)
            throw std::invalid_argument("separate attention gate requires GQA");
        if (spec.post_norm_epsilon && (spec.residual != Residual::add || spec.parallel_ffn ||
                                      !std::isfinite(spec.post_norm_epsilon) || spec.post_norm_epsilon < 0))
            throw std::invalid_argument("invalid sequential post-norm");
        if (spec.parallel_ffn && (spec.ffn != FeedForward::moe || spec.residual != Residual::add))
            throw std::invalid_argument("parallel FFN requires routed experts and an additive residual");
        if ((spec.rotary && (spec.rotary > spec.heads.width || spec.rotary % 2 ||
                            !(spec.rope_base > 0) || !std::isfinite(spec.rope_base))) ||
            (!spec.rotary && (spec.frequency_factors || spec.unit_score || spec.normalize_value)) ||
            (spec.shared_kv_projection && spec.attention != Attention::gqa) ||
            (spec.unit_score && (spec.heads.block_key || spec.heads.block_value)))
            throw std::invalid_argument("invalid per-layer attention options");
        // No implicit conversion between a single stream and a gated bank.
        if (!sequence.empty() && spec.residual != residual())
            throw std::invalid_argument("residual layout change requires explicit conversion");
        // A PLE update consumes the residual before the next mixer. The
        // final step also has to materialize its output before scoring.
        if (!sequence.empty())
            sequence.back().defer_after_ffn = spec.residual == Residual::gated && !spec.ple;
        sequence.push_back({weight, state, spec, false});
    }
}
} // namespace minfer::model
