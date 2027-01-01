#pragma once

#include "kernels/ffn/policy.hpp"
#include "kernels/moe/policy.hpp"
#include "kernels/attention/geometry.hpp"
#include <span>
#include <vector>

namespace minfer::model {

enum class Attention { gdn, qsa, gqa };
enum class FeedForward { dense, moe };
enum class Residual { gated, add };
enum State : unsigned { recurrence = 1, conv_history = 2, kv = 4, index = 8, ple_history = 16 };

// One physical block. State requirements follow the operators, not the order
// in which a model visits its weights.
struct LayerSpec {
    Attention attention;
    FeedForward ffn;
    unsigned intermediate;
    Residual residual;
    bool ple = false;
    attention::Geometry heads{};
    unsigned top_k = 0;
    ffn::Policy activation{}, shared_activation{};
    moe::Routing routing{};
    // Per-layer overrides for plain GQA. Zero rotary width inherits session defaults.
    unsigned rotary = 0;
    float rope_base = 0;
    bool frequency_factors = false, shared_kv_projection = false;
    bool normalize_value = false, unit_score = false;
    // Parallel dense and routed branches each normalize their TP2 sum before addition.
    bool parallel_ffn = false;
    bool separate_attention_gate = false;
    float post_norm_epsilon = 0;

    constexpr unsigned read_write() const {
        const unsigned mask = attention == Attention::gdn ? recurrence | conv_history
                            : attention == Attention::qsa ? kv | index : kv;
        return ple ? mask | ple_history : mask;
    }
    bool operator==(const LayerSpec &) const = default;
};

struct LayerUse {
    unsigned weight_id, state_id;
};

struct LayerPlan {
    unsigned weight_id, state_id;
    LayerSpec spec;
    bool defer_after_ffn;

    bool defer_update(bool ffn, unsigned tokens) const {
        return tokens > 1 && spec.residual == Residual::gated && (!ffn || defer_after_ffn);
    }
};

// Logical depth is the position in steps(). A repeated weight_id shares
// parameters only. Each step owns its writable state for the entire session.
class ExecutionPlan {
    std::vector<LayerPlan> sequence;
    float logit_cap;

public:
    ExecutionPlan(std::span<const LayerSpec> weights, std::span<const LayerUse> order,
                  float final_logit_cap = 0);
    float final_logit_cap() const { return logit_cap; }
    Residual residual() const { return sequence.front().spec.residual; }
    std::span<const LayerPlan> steps() const { return sequence; }
};
} // namespace minfer::model
