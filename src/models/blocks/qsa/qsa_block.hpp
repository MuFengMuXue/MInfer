#pragma once

#include "models/blocks/gqa/gqa.hpp"
#include "models/blocks/qsa/qsa.hpp"

namespace minfer::engine {

struct QsaIndex {
    qsa::Index shape;
    qsa::State state;
    const qsa::Weights &weights;
};

bool run_qsa(Linear batch, Scratch tmp, attention::Options options, attention::QueryLayout layout,
             const GqaWeights &weights, attention::Cache cache, QsaIndex index, unsigned position,
             const float *input, quant::Activations ready, float *output, float *peer, bool bf16,
             const unsigned *position_device = nullptr,
             qsa::Selection selection = qsa::Selection::inactive);

} // namespace minfer::engine
