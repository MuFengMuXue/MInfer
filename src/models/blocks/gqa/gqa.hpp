#pragma once

#include "models/blocks/common/linear.hpp"
#include "models/blocks/common/scratch.hpp"
#include "kernels/attention/attention.hpp"

namespace minfer::engine {

// All projection dimensions are local to one rank.
struct GqaWeights {
    const quant::Binding *query{}, *key{}, *value{}, *output{};
    // Only absent when the model explicitly selects attention::QkNorm::none.
    const float *query_norm{}, *key_norm{};
    const quant::Binding *gate{};
};

// A mask, when present, must outlive attention and lie outside the free scratch range.
// Returns whether the path published its output to the peer.
bool run_gqa(Linear batch, Scratch tmp, attention::Options options, attention::QueryLayout layout,
             const GqaWeights &weights, attention::Cache cache, unsigned position,
             const float *input, quant::Activations ready, float *output,
             float *peer = nullptr, bool bf16 = false, attention::Mask mask = {},
             const unsigned *position_device = nullptr,
             std::span<char> shared_workspace = {});

} // namespace minfer::engine
