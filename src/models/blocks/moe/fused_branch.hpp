#pragma once

#include "models/blocks/moe/moe.hpp"
#include "models/blocks/residual/residual.hpp"
#include "comm/mailbox.hpp"
#include "kernels/gemm/matmul.hpp"

namespace minfer::moe {

// Stable per-rank buffers for the fused residual+MoE decode branch. The
// mailbox fields are the production DecodeHeader/partial protocol.
struct FusedDecodeBuffers {
    float *residual; // [streams][width], persistent gated residual state
    float *injection; // [streams], injection logits overwritten by this branch
    float *mixed; // [hidden], FFN mixer input (also the path input buffer)
    float *partial; // [hidden], upstream partial in, reduced FFN output out
    core::DecodeHeader *local, *remote;
    unsigned *failure;
    unsigned rank;

    float *normalized; // [channels]
    quant::Activations norm_x; // [channels]
    float *projected; // [low + streams]
    float *low; // [low]
    quant::Activations low_x; // [low]
    float *gate; // [channels]

    quant::Activations input_x; // [hidden]
    float *logits; // [experts]
    float *shared_logit; // [1]
    unsigned *ids, *order; // [top_k]
    float *probability; // [top_k]
    quant::Activations routed_hidden; // [slots * expert_rows]
    quant::Activations shared_hidden; // [shared_rows]
    float *routed_partial; // [slots * hidden]
    float *shared_partial; // [hidden]
};

// Host capability checks: supported weights/shape/policy and actual device
// cooperative launch + residency for the compiled kernel.
bool fused_decode_branch_weights_supported(const residual::Weights &mixer, const Weights &moe,
                                           Groups shape, unsigned tokens, unsigned top_k);
bool fused_decode_branch_device_supported(int rank);

// Launch one cooperative kernel on the caller's current device/stream. The
// caller preflights both ranks and checks the result; graph capture must wrap
// this actual cooperative launch.
hipError_t launch_fused_decode_branch(const residual::Weights &mixer, const Weights &moe,
                                      Groups shape, unsigned tokens, unsigned top_k,
                                      const FusedDecodeBuffers &buffers, unsigned rank,
                                      hipStream_t stream);

} // namespace minfer::moe
