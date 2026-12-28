#pragma once

#include "engine/hybrid/runner.hpp"
#include "weights/gguf.hpp"
#include "minfer.hpp"
#include <optional>

namespace minfer::engine {
struct RunStorage {
    std::optional<HybridRunner> hybrid;
};

// Model definitions select weights and state. Dispatch once per session.
template <class F>
void with_run(const model::ModelPlan &plan, const model::ResidentWeights &weights,
              const PlanOptions &options, F &&execute, unsigned decode_hint = 0,
              RunStorage *resident = nullptr) {
    RunStorage local;
    auto &run = (resident ? resident : &local)->hybrid;
    if (!run)
        run.emplace(weights, model::configure_hybrid(plan.arch, plan.meta, options.context, options.batch),
                    options.context, options.batch, decode_hint, options.parallel);
    execute(*run);
}
} // namespace minfer::engine
