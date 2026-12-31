#pragma once

#include "models/blocks/gqa/gqa.hpp"
#include "models/blocks/qsa/qsa.hpp"

namespace minfer::engine {

struct QsaIndex {
    qsa::Index shape;
    qsa::State state;
    const qsa::Weights &weights;
};

// Only persistent state is needed for draft prompt and accepted-prefix replay.
void fill_qsa(Linear batch, Scratch tmp, attention::Options options, const GqaWeights &w,
              attention::Cache cache, QsaIndex index, unsigned position, const float *input,
              quant::Activations ready);

// Returns false before enqueueing work if the decode layout is unsupported.
bool verify_qsa(Linear batch, Scratch tmp, attention::Options options, attention::QueryLayout layout,
                const GqaWeights &weights, attention::Cache cache, QsaIndex index, unsigned position,
                const float *input, quant::Activations ready, float *output,
                const unsigned *position_device, qsa::Selection selection);

bool run_qsa(Linear batch, Scratch tmp, attention::Options options, attention::QueryLayout layout,
             const GqaWeights &weights, attention::Cache cache, QsaIndex index, unsigned position,
             const float *input, quant::Activations ready, float *output, float *peer, bool bf16,
             const unsigned *position_device = nullptr,
             qsa::Selection selection = qsa::Selection::inactive);

} // namespace minfer::engine
