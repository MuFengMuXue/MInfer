#pragma once

#include "plan/hybrid_shape.hpp"
#include "models/blocks/ple/ngram.hpp"
#include "models/blocks/qsa/qsa.hpp"

namespace minfer::model {
// The plan and shape are immutable model definitions. Mutable state belongs to
// the session. Empty index and hash descriptors require no QSA/PLE storage.
struct HybridConfig {
    const HybridShape &shape;
    const ExecutionPlan &plan;
    SessionLayout storage;
    attention::Options attention;
    size_t scratch_per_token;
    const char *ffn_norm = "ffn_norm";
    qsa::Index index{};
    minfer::ple::Hash hash{};
    unsigned experts{}, top_k{};
    size_t fused_moe_step = SIZE_MAX;
    float embedding_scale = 1.f;
    bool normalize_embedding = false;
    float logit_scale = 1.f;
};

HybridConfig configure_hybrid(const Architecture &arch, const Metadata &meta, unsigned context,
                              unsigned batch);
} // namespace minfer::model
