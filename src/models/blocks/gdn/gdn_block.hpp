#pragma once

#include "models/blocks/common/linear.hpp"
#include "models/blocks/common/scratch.hpp"
#include "models/blocks/gdn/gdn.hpp"

namespace minfer::engine {

struct GdnWeights {
    const quant::Binding *qkv_gate{}, *beta_alpha{}, *output{};
    gdn::Weights recurrence{};
};

bool run_gdn(Linear batch, Scratch tmp, gdn::Shape shape, const GdnWeights &weights,
             gdn::State state, gdn::Scan scan, const float *input, quant::Activations ready,
             float *output, float *peer = nullptr, bool bf16 = false);

} // namespace minfer::engine
