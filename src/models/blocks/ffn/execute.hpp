#pragma once

#include "models/blocks/moe/moe.hpp"
#include "models/blocks/common/linear.hpp"
#include "models/blocks/common/scratch.hpp"

namespace minfer::engine {

struct MoeTiles {
    bool wide_gate_up = false, wide_down = false;
    bool long_gate_up = false, long_down = false;
    unsigned batch_offset = 0;
};

bool dense_repacked(const ffn::Weights &weights, unsigned tokens);

// Retain the local FP32 partial. Return true only if Down also wrote the peer inbox.
bool run_dense(Linear batch, Scratch tmp, const ffn::Weights &weights, const float *input,
               quant::Activations ready, float *output, float *peer = nullptr, bool bf16 = false,
               std::span<char> weight_workspace = {});

// Returns whether the output has already been published to the peer.
bool run_moe(Linear batch, Scratch tmp, const moe::Weights &weights, unsigned top_k,
             MoeTiles tiles, moe::SharedStream aux, const float *input,
             quant::Activations ready, ActivationLayout ready_layout, float *output, float *peer,
             bool bf16);

} // namespace minfer::engine
