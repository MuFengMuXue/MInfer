#pragma once

#include "cache/prefix.hpp"
#include "engine/dispatch.hpp"
#include "tokenizer/tokenizer.hpp"
#include "minfer.hpp"
#include <atomic>
#include <memory>

namespace minfer {

struct Model::Impl {
    PlanOptions options;
    model::ModelPlan plan;
    model::Tokenizer tokenizer;
    model::ResidentWeights weights;
    Budget budget;
    struct Cached {
        // Destroy the runner (and drain both streams) before freeing host slots.
        engine::PrefixCache prefix;
        engine::RunStorage run;

        Cached(const PlanOptions &options, const Budget &, uint32_t boundary,
               uint64_t per_slot_pinned)
            : prefix(options.prefix_slots, per_slot_pinned, boundary, options.prefix_messages) {}
    };
    std::unique_ptr<Cached> cached;
    // Keep one benchmark runner resident so warmup builds decode graphs and
    // later timed runs reuse them instead of paying capture cost per call.
    std::unique_ptr<engine::RunStorage> bench_run;
    std::atomic_flag busy{};

    void acquire() {
        if (busy.test_and_set())
            throw std::logic_error("prefix cache already in use");
    }
    void release() { busy.clear(); }

    struct Access {
        Impl &owner;
        explicit Access(Impl &m) : owner(m) { owner.acquire(); }
        ~Access() { owner.release(); }
    };

    bool is_eos(uint32_t token) const {
        return token == eos || (token != UINT32_MAX && token == plan.arch.additional_eos);
    }
    const uint32_t eos = plan.meta.number("tokenizer.ggml.eos_token_id");

    void inference(unsigned hint, auto &&execute) {
        Access guard(*this);
        PlanOptions single = options;
        single.parallel = 1;
        if (!options.prefix_slots) {
            engine::with_run(plan, weights, single, [&](auto &run) {
                execute(run, nullptr);
            }, hint);
            return;
        }
        if (!cached) {
            const auto storage =
                model::configure_hybrid(plan.arch, plan.meta, options.context, options.batch).storage;
            const auto checkpoint = model::plan_checkpoint(storage);
            const uint64_t parallel = std::max(1u, options.parallel);
            const uint64_t per_slot_pinned = budget.prefix_pinned / parallel;
            if (checkpoint.rank_bytes > UINT64_MAX / 2 / options.prefix_slots / parallel ||
                2 * uint64_t(checkpoint.rank_bytes) * options.prefix_slots * parallel !=
                    budget.prefix_pinned)
                throw std::logic_error("prefix budget does not match session checkpoint");
            const auto &vocab = plan.meta.tokens;
            const auto marker = plan.arch.message_start;
            const auto it = !options.prefix_messages || marker.empty()
                ? vocab.end() : std::ranges::find(vocab, marker);
            const auto boundary = it == vocab.end() ? UINT32_MAX : uint32_t(it - vocab.begin());
            cached = std::make_unique<Cached>(options, budget, boundary, per_slot_pinned);
        }
        try {
            engine::with_run(plan, weights, single, [&](auto &run) {
                execute(run, &cached->prefix);
            }, 0, &cached->run);
        } catch (...) {
            // A partial append or failed transfer can invalidate either rank.
            cached.reset();
            throw;
        }
    }

    Impl(const std::filesystem::path &file, const PlanOptions &options,
         const std::function<void(const LoadProgress &)> &progress)
        : options(options), plan(model::open_model(file, options.ple)), tokenizer(plan.meta),
          budget(model::load(plan, options, weights, progress)) {}
};

} // namespace minfer
