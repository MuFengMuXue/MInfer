#pragma once
#include "kernels/moe/policy.hpp"
#include "models/blocks/ffn/ffn.hpp"

namespace minfer::moe {

struct Weights {
    quant::Binding router;
    ffn::Weights routed;
    quant::Binding shared_gate;
    ffn::Weights shared;
    Routing routing{};
    // Optional device vectors [expert]. Bias precedes scoring, scale follows normalization.
    const float *logit_bias = nullptr;
    const float *expert_scale = nullptr;
    const float *router_input = nullptr; // Optional independently normalized input for this invocation.
};

// Optional per-rank resources. Events are reused only after the main stream
// has enqueued its wait. Hidden must be disjoint from the routed workspace.
struct SharedStream {
    hipStream_t stream{};
    hipEvent_t ready{}, done{};
    quant::Activations hidden{};
};

// All buffers belong to one rank. slots = tokens * top_k.
struct Workspace {
    float *logits; // [token][expert]
    unsigned *ids, *order; // [slot], expert ID and stable expert-major permutation
    float *probability; // [slot], normalized over selected experts
    float *shared_logits; // [token], only for a gated shared expert
    quant::Activations input; // [token][width]
    ffn::Workspace ffn; // capacity for both routed and shared intermediates
    float *partial; // [slot][width], reused for shared outputs
    quant::ExpertTile *tiles = nullptr; // optional [quant::tile_capacity(slots, experts)]
    unsigned *offsets = nullptr; // optional [experts + 1] for parallel stable scatter
    // Both projections use the same expert order. If both request eight
    // columns they must point to the same tile_capacity<8> table.
    quant::ExpertTile *wide_tiles = nullptr; // Gate/Up
    quant::ExpertTile *wide_down_tiles = nullptr; // Down
    quant::ExpertTile *long_tiles = nullptr; // optional shared tile_capacity<16> table
    bool long_gate_up = false; // Gate/Up may use long_tiles
    bool long_down = false; // Down may use long_tiles
    quant::Activations repacked_input{}; // grouped activations for repacked Gate/Up
    quant::ExpertTile *repacked_tiles = nullptr; // adaptive tile table for repacked Gate/Up
    bool repacked_ready = false; // repacked_input already contains this invocation's input
    quant::Activations ready_input{}; // Decode token-major quantized FFN input (not repacked)
    quant::Activations shared_hidden{}; // Decode shared Gate/Up hidden, disjoint from ffn.hidden
    bool input_ready = false; // ready_input contains this invocation's token-major input
    unsigned *decode_counts = nullptr; // per-card zeroed counters for fused Gate/Up quant
    size_t decode_count_capacity = 0;
    SharedStream aux{};
    unsigned batch_offset = 0; // Already computed rows of the same logical batch.
};

struct VerifyWorkspace {
    float *logits, *shared_logits, *probability;
    unsigned *ids;
    unsigned long long *masks;
    float *routed, *shared;
    quant::Activations routed_hidden, shared_hidden;
};

// Qwen4 TP2 only. Unsupported layouts fall back before any work is enqueued.
hipError_t verify(const Weights &w, VerifyWorkspace tmp, const float *input,
                  quant::Activations ready, float *output, unsigned tokens, hipStream_t stream);

// Whether standard single-token Decode can fuse Top-8 route selection and
// shared-expert Gate/Up on one stream using already-quantized FFN input.
bool decode_select_shared_supported(const Weights &weights, unsigned tokens, unsigned top_k,
                                    unsigned width);

// Produces a local FP32 partial sum for the caller's TP2 exchange.
// Omit both shared bindings for routed-only models.
hipError_t apply(const Weights &w, Workspace tmp, const float *input, float *output,
                 unsigned tokens, unsigned top_k, hipStream_t stream, float *peer = nullptr,
                 bool peer_bf16 = false);

} // namespace minfer::moe
