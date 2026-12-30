#pragma once
#include "kernels/ffn/policy.hpp"
#include "kernels/gemm/matmul.hpp"

namespace minfer::ffn {

struct Weights {
    quant::Binding gate, up, down;
    Policy policy{};
};

enum class Layout { token_major, repacked };

struct Workspace {
    float *gate, *up; // [slot][local intermediate]
    quant::Activations hidden; // quantized activation(gate) * up
};

// A dense or shared FFN has one slot per token. Routed slots share the input
// quantization, then each has its own intermediate vector for down projection.
hipError_t apply(const Weights &w, Workspace tmp, quant::Activations input, float *output,
                 unsigned tokens, hipStream_t stream, const quant::Routing *routes = nullptr,
                 const quant::ExpertTile *wide_down_tiles = nullptr,
                 Layout layout = Layout::token_major, std::span<char> workspace = {});
// Only compute the quantized hidden activation for callers fusing Down downstream.
hipError_t apply_hidden(const Weights &w, Workspace tmp, quant::Activations input,
                        unsigned tokens, hipStream_t stream,
                        const quant::Routing *routes = nullptr,
                        Layout layout = Layout::token_major, std::span<char> workspace = {});
hipError_t apply_down(const Weights &w, Workspace tmp, float *output, unsigned tokens,
                      hipStream_t stream, const quant::Routing *routes = nullptr,
                      const quant::ExpertTile *wide_down_tiles = nullptr);

} // namespace minfer::ffn
