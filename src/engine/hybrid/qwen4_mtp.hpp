#pragma once

#include "engine/hybrid/runner.hpp"

namespace minfer::engine {

// Single-sequence draft timeline. Consume the target's residual before its next append.
class Qwen4Mtp {
    HybridRunner &target;
    HybridRunner draft;
    uint32_t run(std::span<const uint32_t> tokens, unsigned row, bool prefill, bool score, bool recursive = false);

public:
    Qwen4Mtp(HybridRunner &target, const model::ResidentWeights &weights, const model::Metadata &meta);
    void fill(std::span<const uint32_t> prompt);
    uint32_t extend(uint32_t token);
    void catch_up(std::span<const uint32_t> accepted);
    uint32_t propose(uint32_t token, unsigned row);
};
} // namespace minfer::engine
