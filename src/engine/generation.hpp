#pragma once

#include "minfer.hpp"
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace minfer {
class Model;
}

namespace minfer::engine {

struct Handle {
    unsigned slot{};
    uint64_t generation{};
};

struct DecodeRow {
    Handle h{};
    uint32_t input{};
    unsigned position{};
};

enum class ReleaseMode { keep, clear };
enum class SlotPhase { prefill, decode, finished };

struct StepOutcome {
    Handle handle{};
    SlotPhase state{SlotPhase::finished};
    bool token_emitted{};
    bool cancelled{};
    bool failed{};
    std::string error;
    Generation result;
};

struct RoundResult {
    std::vector<StepOutcome> outcomes;
    unsigned width{};
    bool batched{};
};

// Engine-worker-only generation resource. Owns the model's long-lived runner,
// N physical slots and their paired prefix caches. It excludes all other
// mutable Model inference entry points for its lifetime.
class GenerationPool {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    explicit GenerationPool(Model &model);
    ~GenerationPool();
    GenerationPool(const GenerationPool &) = delete;
    GenerationPool &operator=(const GenerationPool &) = delete;

    unsigned parallel() const;
    unsigned context() const;
    unsigned batch() const;
    unsigned prefix_slots() const;
    const PlanOptions &options() const;
    bool batching_enabled() const;

    // Read-only deepest reusable prefix for this idle physical slot.
    size_t reusable(unsigned idle_slot, std::span<const uint32_t> prompt) const;

    // Establish a request cursor. The first prefill_one() performs resume/reset.
    Handle bind(unsigned idle_slot, std::span<const uint32_t> prompt, unsigned limit,
                GenerateCallbacks callbacks);

    // Advance at most one valid prefill chunk. When the prompt completes, its
    // first prediction is processed before returning.
    StepOutcome prefill_one(Handle h);

    // Advance each ready Decode request by at most one token.
    RoundResult decode_round(std::span<const Handle> ready);

    // Current accumulated result for a live handle.
    Generation status(Handle h) const;

    // Release one physical slot; the next bind may reuse it immediately.
    void retire(Handle h, ReleaseMode mode);

    bool valid(Handle h) const;
    bool broken() const;

private:
    // Internal stage-2 entry point used by decode_round.
    RoundResult decode_batch(std::vector<DecodeRow> rows);
};

} // namespace minfer::engine
