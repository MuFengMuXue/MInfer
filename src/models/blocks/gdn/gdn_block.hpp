#pragma once

#include "models/blocks/common/linear.hpp"
#include "models/blocks/common/scratch.hpp"
#include "models/blocks/gdn/gdn.hpp"

namespace minfer::engine {

struct GdnWeights {
    const quant::Binding *qkv_gate{}, *beta_alpha{}, *output{};
    gdn::Weights recurrence{};
};

// Only input projections are independent. Run recurrences in order
// with a history snapshot between them.
struct GdnVerify {
    unsigned count{};
    float *qkvz{}, *ba{};
    Scratch tmp{};
    bool project(Linear batch, Scratch scratch, const GdnWeights &w,
                 quant::Activations first, unsigned tokens);
    void finish_batch(Linear batch, gdn::Shape shape, const GdnWeights &w, gdn::State state,
                      gdn::Snapshots snapshots, float *output) const;
    void finish(unsigned row, Linear batch, gdn::Shape shape, const GdnWeights &w,
                gdn::State state, gdn::Scan scan, float *output) const;
};

bool run_gdn(Linear batch, Scratch tmp, gdn::Shape shape, const GdnWeights &weights,
             gdn::State state, gdn::Scan scan, const float *input, quant::Activations ready,
             float *output, float *peer = nullptr, bool bf16 = false,
             std::span<char> shared_workspace = {});

} // namespace minfer::engine
