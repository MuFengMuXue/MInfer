#pragma once

#include "kernels/attention/attention.hpp"
#include "kernels/quant/layout.hpp"
#include <cstddef>

namespace minfer::qsa {
struct Index {
    unsigned heads, width, group, top_tokens;
    attention::Rotation rotation;
    bool tiled_scores = true, lds_projection = false, packed_keys = false;
};

// Raw keys and pooled keys are FP16. Each rank maintains its own identical index.
struct State {
    uint16_t *raw, *pooled;
};

struct Weights {
    quant::Binding query, key;
    const float *query_norm, *key_norm;
};

// Only scores are recycled between tiles. Flash needs every mask row. A tile
// covers the whole chunk when its [rows][pools] score plane fits the budget,
// so short and medium contexts need one score and one choose launch instead of
// ceil(tokens / 256). Long contexts keep the 256-row minimum. Planning and
// execution share this function so the workspace size matches the loop bound.
inline constexpr size_t default_score_workspace_bytes = size_t(64) << 20;

inline unsigned score_rows(unsigned tokens, size_t pools,
                           size_t budget_bytes = default_score_workspace_bytes) {
    if (tokens < 256)
        return tokens;
    if (!pools)
        return 256;
    const size_t fit = budget_bytes / (pools * sizeof(float));
    if (fit < 256)
        return 256;
    if (fit >= tokens)
        return tokens;
    return unsigned(fit / 256 * 256);
}

struct Workspace {
    float *query, *key; // projected rows for this chunk
    float *scores;      // [score_rows(tokens, capacity/group)][capacity/group]
    uint8_t *keep;      // [tokens][capacity/group]
};
} // namespace minfer::qsa
