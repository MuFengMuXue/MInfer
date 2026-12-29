#pragma once

#include "kernels/gemm/matmul.hpp"
#include <initializer_list>

namespace minfer::engine {

// One rank and token batch. A true return means the peer inbox was written.
struct Linear {
    int rank;
    hipStream_t stream;
    unsigned n;
    unsigned *moe_decode_counts = nullptr;
    size_t moe_decode_count_capacity = 0;

    bool apply(const quant::Binding &w, const float *input, float *output,
               quant::Activations scratch, float *peer = nullptr, bool bf16 = false) const;

    struct Target {
        const quant::Binding &weight;
        float *output;
        const char *name;
    };
    // Optional ready planes contain the same input in grouped layout.
    void shared(const float *input, quant::Activations ready, quant::Activations scratch,
                std::initializer_list<Target> targets, std::span<char> workspace = {}) const;
};
} // namespace minfer::engine
