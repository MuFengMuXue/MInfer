#pragma once

#include "models/blocks/residual/residual.hpp"
#include "models/blocks/common/scratch.hpp"
#include "plan/execution.hpp"
#include <array>

namespace minfer::core { class Pair; }

namespace minfer::engine {

// Per-rank storage persists across attention, FFN and output scoring. Only
// gated residuals need injection logits and a grouped projection workspace.
class ResidualPath {
    int rank;
    hipStream_t stream;
    model::Residual kind_;
    Groups groups;
    unsigned capacity{};
    bool fuse_norm{};
    float *state{}, *input_{}, *injection{};
    quant::Activations grouped{}, ready{}, decode_buf{};
    ActivationLayout ready_layout_{ActivationLayout::none};
    std::array<quant::Activations, 8> batch_ready_{};
    std::array<ActivationLayout, 8> batch_ready_layout_{};

    void normalize(Scratch tmp, residual::Weights weights, unsigned start, unsigned n,
                   bool final, const float *previous, const uint16_t *previous_peer,
                   bool quantize_next, core::Pair *exchange = nullptr);

public:
    ResidualPath(int rank, hipStream_t stream, model::Residual kind, Groups groups);
    void allocate(Scratch &scratch, unsigned tokens, bool fuse, bool grouped_input);
    void embed(Scratch tmp, const quant::Binding &table, std::span<const uint32_t> tokens);
    // Graph path: token row IDs are already in device memory; no host upload.
    void embed_device(const quant::Binding &table, const uint32_t *tokens, unsigned count);
    void prepare(Scratch tmp, residual::Weights weights, unsigned n, const float *previous,
                 const uint16_t *previous_peer = nullptr, bool quantize_next = false,
                 core::Pair *exchange = nullptr);
    // Decode batch: independent rows [0, n) in the state buffers, each with its
    // own deferred injection and quantized next input.
    void prepare_rows(Scratch tmp, residual::Weights weights, unsigned n, const float *previous,
                      bool quantize_next, bool verify, core::Pair *exchange = nullptr);
    void update(const float *block, unsigned n, const uint16_t *peer = nullptr);
    bool finish_verify(Scratch tmp, residual::Weights weights, unsigned n, quant::Activations output);
    const float *finish(Scratch tmp, residual::Weights weights, unsigned start, unsigned n);

    model::Residual kind() const { return kind_; }
    Groups shape() const { return groups; }
    float *values() const { return state; }
    float *injection_buffer() const { return injection; }
    float *input_buffer() const { return input_; }
    const float *input() const { return input_; }
    quant::Activations ready_input() const { return ready; }
    ActivationLayout ready_layout() const { return ready_layout_; }
    quant::Activations ready_row(unsigned row) const { return batch_ready_.at(row); }
    ActivationLayout ready_layout_row(unsigned row) const { return batch_ready_layout_.at(row); }
};
} // namespace minfer::engine
