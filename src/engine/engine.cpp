#include "cache/prefix.hpp"
#include "engine/model_impl.hpp"
#include "tokenizer/tokenizer.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>

namespace minfer {

Model::Model(const std::filesystem::path &file, const PlanOptions &options)
    : Model(file, options, {}) {}

Model::Model(const std::filesystem::path &file, const PlanOptions &options,
             const std::function<void(const LoadProgress &)> &progress)
    : impl(std::make_unique<Impl>(file, options, progress)) {}

Model::~Model() = default;

Link Model::link() const {
    return impl->weights.link;
}

std::size_t Model::vocab_size() const {
    return impl->plan.meta.tokens.size();
}

std::string Model::name() const {
    const auto it = impl->plan.meta.strings.find("general.name");
    return it == impl->plan.meta.strings.end() ? std::string{} : it->second;
}

std::optional<uint32_t> Model::special_token(std::string_view name) const {
    return impl->tokenizer.special_id(name);
}

std::vector<uint32_t> Model::tokenize_chat(std::span<const Message> messages,
                                           std::string effort, std::string_view tools) const {
    return impl->tokenizer.chat(messages, std::move(effort), tools);
}

std::vector<uint32_t> Model::tokenize_chat_prefix(std::string_view effort) const {
    return impl->tokenizer.chat_prefix(effort);
}

std::vector<uint32_t> Model::tokenize_chat_user(std::string_view text,
                                                std::string_view effort, bool history) const {
    return impl->tokenizer.chat_user(text, effort, history);
}

std::vector<uint32_t> Model::tokenize_chat_end() const {
    return impl->tokenizer.chat_end();
}

void Model::clear_prefix_cache() {
    Impl::Access guard(*impl);
    impl->cached.reset();
    impl->bench_run.reset();
}

double Perplexity::value() const {
    if (!scored)
        throw std::logic_error("no scored tokens");
    return std::exp(nll / scored);
}

Perplexity Model::perplexity(std::span<const uint32_t> tokens, bool verify) {
    const auto &options = impl->options;
    if (tokens.size() < 2 || options.context < 2)
        throw std::invalid_argument("scoring needs at least two tokens and context >= 2");
    Impl::Access guard(*impl);
    impl->cached.reset();
    Perplexity result;
    while (tokens.size() > 1) {
        const size_t predictions = std::min<size_t>(tokens.size(), options.context) - 1;
        engine::with_run(impl->plan, impl->weights, options, [&](auto &run) {
            for (size_t offset = 0; offset < predictions; offset += options.batch) {
                const size_t n = std::min<size_t>(options.batch, predictions - offset);
                run.score(tokens.subspan(offset, n), tokens.subspan(offset + 1, n), result, verify);
            }
        });
        // Reuse the last target as the first input of the next independent window.
        tokens = tokens.subspan(predictions);
    }
    return result;
}

namespace {
using PrefillProgress = std::function<bool(size_t, const PrefixStats &)>;

uint32_t prefill_greedy(auto &run, std::span<const uint32_t> prompt, size_t batch,
                        engine::PrefixCache *cache, PrefixStats &stats,
                        const PrefillProgress &progress = {}, bool *cancelled = nullptr) {
    if (cache)
        return cache->prefill_greedy(
            run.prefix_session(), prompt, batch,
            [&](auto part, unsigned offset) { return run.append_greedy(part, offset); },
            [&](size_t prefix, size_t total) { return run.can_split_prefill(prefix, total); }, stats,
            progress, cancelled);
    if (cancelled)
        *cancelled = false;
    stats = {0, 0, prompt.size(), 0};
    uint32_t token{};
    size_t processed = 0;
    while (!prompt.empty()) {
        const size_t n = std::min(prompt.size(), batch);
        token = run.append_greedy(prompt.first(n));
        prompt = prompt.subspan(n);
        processed += n;
        if (progress && !progress(processed, stats)) {
            if (cancelled)
                *cancelled = true;
            return 0;
        }
    }
    return token;
}
} // namespace

Benchmark Model::benchmark(std::span<const uint32_t> prompt, unsigned predict) {
    const auto &options = impl->options;
    if (prompt.empty() || predict < 2 || prompt.size() > options.context ||
        predict - 1 > options.context - prompt.size())
        throw std::invalid_argument("benchmark needs at least two generated tokens within context");
    Benchmark result;
    result.generated.reserve(predict);
    auto measure = [&](auto &run, engine::PrefixCache *cache) {
        for (int r : {0, 1})
            result.device_bytes[r] = impl->budget.weights[r] + run.device_bytes();
        result.pinned_bytes = impl->budget.pinned;

        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        result.generated.push_back(prefill_greedy(run, prompt, options.batch, cache, result.prefix));
        const auto ready = Clock::now();
        const auto first = Clock::now();
        // Keep a fixed amount of work even when the model emits EOS.
        for (unsigned i = 1; i < predict; ++i) {
            const auto input = result.generated.back();
            result.generated.push_back(run.append_greedy({&input, 1}));
            if (cache)
                cache->decoded(input);
        }
        const auto end = Clock::now();
        result.first_ms = std::chrono::duration<double, std::milli>(first - start).count();
        result.prefill_tps = prompt.size() / std::chrono::duration<double>(ready - start).count();
        result.decode_tps = (predict - 1) / std::chrono::duration<double>(end - first).count();
    };
    if (options.prefix_slots) {
        impl->inference(predict - 1, measure);
        return result;
    }
    Impl::Access guard(*impl);
    if (!impl->bench_run) {
        PlanOptions single = options;
        single.parallel = 1;
        impl->bench_run = std::make_unique<engine::RunStorage>();
        // A stable benchmark should exercise the same decode graph path as
        // long-running generation; warmup builds the graphs, timed runs reuse.
        impl->bench_run->hybrid.emplace(
            impl->weights,
            model::configure_hybrid(impl->plan.arch, impl->plan.meta, single.context, single.batch),
            single.context, single.batch, 0, 1);
    }
    auto &run = *impl->bench_run->hybrid;
    run.session().resume(std::span<const char>{}, std::span<const uint32_t>{});
    measure(run, nullptr);
    return result;
}

void Model::generate(std::span<const uint32_t> prompt, unsigned predict,
                     const std::function<void(uint32_t, std::string_view)> &emit) {
    if (!emit)
        throw std::invalid_argument("invalid generation request or context exceeded");
    GenerateCallbacks callbacks;
    callbacks.token = [&](uint32_t token, std::string_view piece) {
        emit(token, piece);
        return true;
    };
    (void)generate(prompt, predict, callbacks);
}

Generation Model::generate(std::span<const uint32_t> prompt, unsigned predict,
                           const GenerateCallbacks &callbacks) {
    using Clock = std::chrono::steady_clock;
    const auto &options = impl->options;
    if (prompt.empty() || !predict || !callbacks.token || prompt.size() > options.context ||
        predict - 1 > options.context - prompt.size())
        throw std::invalid_argument("invalid generation request or context exceeded");

    Generation result;
    result.prompt_tokens = prompt.size();
    result.finish = Generation::Finish::length;
    const auto start = Clock::now();
    auto elapsed_ms = [&] {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    impl->inference(predict - 1, [&](auto &run, engine::PrefixCache *cache) {
        PrefixStats stats;
        bool prefill_cancelled = false;
        size_t prefill_reports = 0;
        auto progress_prefill = [&](size_t processed, const PrefixStats &current) {
            ++prefill_reports;
            stats = current;
            result.prefix = current;
            if (!callbacks.progress)
                return true;
            return callbacks.progress(GenerationProgress{
                GenerationProgress::Phase::prefill, processed, prompt.size(), 0, elapsed_ms(), current});
        };
        auto token = prefill_greedy(run, prompt, options.batch, cache, stats, progress_prefill,
                                    &prefill_cancelled);
        result.prefix = stats;
        if (prefill_cancelled) {
            result.finish = Generation::Finish::cancelled;
            result.prefill_ms = result.total_ms = elapsed_ms();
            return;
        }
        if (!prefill_reports && callbacks.progress &&
            !callbacks.progress(GenerationProgress{GenerationProgress::Phase::prefill, prompt.size(),
                                                   prompt.size(), 0, elapsed_ms(), stats})) {
            result.finish = Generation::Finish::cancelled;
            result.prefill_ms = result.total_ms = elapsed_ms();
            return;
        }
        result.prefill_ms = elapsed_ms();
        result.ttft_ms = result.prefill_ms;
        result.prefill_tps =
            result.prefill_ms > 0 ? prompt.size() * 1000.0 / result.prefill_ms : 0.0;
        const auto first = Clock::now();
        unsigned generated = 0;
        auto finish = Generation::Finish::length;
        bool cancelled = false;
        const auto *constraint = callbacks.constraint;
        std::vector<uint32_t> mask;
        for (unsigned i = 0; i < predict; ++i) {
            if (constraint)
                token = constraint->adjust(token, impl->is_eos(token));
            if (impl->is_eos(token)) {
                finish = Generation::Finish::stop;
                break;
            }
            if (!callbacks.token(token, impl->tokenizer.piece(token))) {
                cancelled = true;
                break;
            }
            ++generated;
            result.generated_tokens = generated;
            const auto now = elapsed_ms();
            if (callbacks.progress &&
                !callbacks.progress(GenerationProgress{GenerationProgress::Phase::decode, generated,
                                                       predict, generated, now, stats})) {
                cancelled = true;
                break;
            }
            if (i + 1 == predict) {
                finish = Generation::Finish::length;
                break;
            }
            const auto input = token;
            token = run.append_greedy({&input, 1});
            if (constraint && constraint->active()) {
                auto allowed = [&](uint32_t id) {
                    return constraint->allows(id, impl->tokenizer.piece(id),
                                              impl->tokenizer.is_special(id), impl->is_eos(id));
                };
                if (!allowed(token)) {
                    const auto size = vocab_size();
                    mask.assign((size + 31) / 32, 0);
                    for (uint32_t id = 0; id < size; ++id)
                        if (allowed(id))
                            mask[id / 32] |= 1u << (id % 32);
                    token = run.reselect(mask);
                }
            }
            if (cache)
                cache->decoded(input);
        }
        result.finish = cancelled ? Generation::Finish::cancelled : finish;
        result.generated_tokens = generated;
        result.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - first).count();
        if (generated > 1 && result.decode_ms > 0)
            result.decode_tps = (generated - 1) * 1000.0 / result.decode_ms;
        result.total_ms = elapsed_ms();
    });
    return result;
}
} // namespace minfer
