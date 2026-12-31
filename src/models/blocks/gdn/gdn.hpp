#pragma once

#include "kernels/gdn/types.hpp"
#include "kernels/gemm/matmul.hpp"
#include <cstddef>
#include <hip/hip_runtime_api.h>

namespace minfer::gdn {

// All non-final verification rows write their state into separate session
// history planes. The final row writes the live state.
struct Snapshots {
    State first;
    size_t pitch_floats;
};

struct Outputs {
    float *conv, *core, *gated;
    // Optional grouped linear output for the output projection.
    quant::Activations output_x{};
    // Optional single-token projection, mutually exclusive with output_x and gated.
    const quant::Binding *projection{};
    float *projected{};
};

hipError_t verify(Shape shape, Weights weights, State state, Snapshots snapshots,
                  const float *qkvz, const float *ba, Outputs out, float *prepared,
                  unsigned tokens, hipStream_t stream);

bool decode_projection_supported(Shape s, const quant::Binding &w, unsigned tokens);

enum class DecodeUpdate { ordered, lpc1, tiled };

// Optional precomputation or cooperative scan. Keep one lane count for the entire sequence.
// Scratch holds normalized Q/K followed by beta and decay, aligned to 16 bytes.
struct Scan {
    unsigned lanes_per_column = 1;
    float *scratch = nullptr;
    bool prepare_prefill = false;
    bool dual_prefill = false; // Two complete, ordered dot products per column, not a split sum.
    bool tile_conv = false;
    bool colthread = false;    // tiled LDS staging, DPP reductions, batched output stores
    unsigned colthread_columns = 16;
    DecodeUpdate decode = DecodeUpdate::ordered;

    std::size_t floats(Shape s, unsigned tokens) const {
        if (lanes_per_column == 1 && (tokens == 1 || (!prepare_prefill && !dual_prefill)))
            return 0;
        return std::size_t(tokens) * (2 * s.keys * Shape::width + 2 * s.values);
    }
};

// Consume consecutive tokens in order. All inputs and outputs are token-major.
// Each token has channels + values * width QKVZ entries, 2 * values beta/alpha
// entries, channels convolution entries and values * width core/gated entries.
hipError_t apply(Shape shape, Weights weights, State state, const float *qkvz, const float *beta_alpha,
                 Outputs out, unsigned tokens, hipStream_t stream, Scan scan = {});

// Consume one token. The caller orders consecutive updates on the same stream.
hipError_t step(Shape shape, Weights weights, State state, const float *qkvz, const float *beta_alpha,
                Outputs out, hipStream_t stream);

} // namespace minfer::gdn
