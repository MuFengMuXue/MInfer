#include "engine/generation.hpp"
#include "engine/model_impl.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <utility>

namespace minfer::engine {

using Clock = std::chrono::steady_clock;

namespace {
struct RequestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

bool engine_fatal_message(std::string_view text) {
    return text.find("HIP ") != std::string_view::npos ||
           text.find("mailbox") != std::string_view::npos ||
           text.find("TP2") != std::string_view::npos ||
           text.find("graph launch") != std::string_view::npos ||
           text.find("session") != std::string_view::npos ||
           text.find("scratch") != std::string_view::npos ||
           text.find("decode exchange") != std::string_view::npos ||
           text.find("not enough") != std::string_view::npos;
}
} // namespace

struct GenerationPool::Impl {
    struct Cursor {
        Handle handle{};
        std::vector<uint32_t> prompt;
        unsigned limit{};
        unsigned generated{};
        uint32_t pending_input{};
        bool has_pending{};
        bool finished{};
        size_t prefill_reports{};
        SlotPhase phase{SlotPhase::prefill};
        PrefillCursor prefill;
        PrefixCache *cache{};
        Session *session{};
        GenerateCallbacks callbacks;
        Generation result;
        PrefixStats stats;
        Clock::time_point start{};
        Clock::time_point decode_start{};
        bool decode_started{};
    };

    struct Slot {
        bool occupied{};
        uint64_t generation{};
        Cursor cursor;
    };

    Model *model{};
    Model::Impl *mi{};
    PlanOptions options;
    std::vector<std::unique_ptr<PrefixCache>> caches;
    std::unique_ptr<HybridRunner> runner;
    std::array<Slot, 4> slots;
    uint64_t next_generation{1};
    bool broken_{};
    bool locked_{};
    bool serve_batch_{false};

    explicit Impl(Model &m) : model(&m), mi(m.impl.get()), options(m.impl->options) {
        if (options.parallel < 1 || options.parallel > 4)
            throw std::invalid_argument("parallel must be in 1..4");
        if (const char *setting = std::getenv("MINFER_SERVE_BATCH")) {
            const std::string_view value(setting);
            if (value == "0")
                serve_batch_ = false;
            else if (value == "1")
                serve_batch_ = true;
            else
                throw std::invalid_argument("MINFER_SERVE_BATCH must be 0 or 1");
        } else {
            // Qwen4 multi-row Decode was measured consistently faster; Qwen3.5
            // stays on the line-by-line path until its own gain is proven.
            serve_batch_ = mi->plan.arch.name == "qwen4exp";
        }
        mi->acquire();
        locked_ = true;
        try {
            const auto storage =
                model::configure_hybrid(mi->plan.arch, mi->plan.meta, options.context, options.batch)
                    .storage;
            if (options.prefix_messages &&
                (!options.prefix_slots || mi->plan.arch.message_start.empty()))
                throw std::invalid_argument(
                    "message checkpoints need prefix slots and a model message marker");
            if (options.prefix_slots) {
                const auto checkpoint = model::plan_checkpoint(storage);
                const uint64_t parallel = options.parallel;
                if (checkpoint.rank_bytes > UINT64_MAX / 2 / options.prefix_slots / parallel ||
                    2 * uint64_t(checkpoint.rank_bytes) * options.prefix_slots * parallel !=
                        mi->budget.prefix_pinned)
                    throw std::logic_error("prefix budget does not match session checkpoint");
                const uint64_t per_slot = mi->budget.prefix_pinned / parallel;
                const auto &vocab = mi->plan.meta.tokens;
                const auto marker = mi->plan.arch.message_start;
                const auto it = !options.prefix_messages || marker.empty()
                    ? vocab.end() : std::ranges::find(vocab, marker);
                const auto boundary = it == vocab.end() ? UINT32_MAX : uint32_t(it - vocab.begin());
                caches.reserve(options.parallel);
                for (unsigned i = 0; i < options.parallel; ++i)
                    caches.push_back(std::make_unique<PrefixCache>(
                        options.prefix_slots, per_slot, boundary, options.prefix_messages));
            }
            runner = std::make_unique<HybridRunner>(
                mi->weights,
                model::configure_hybrid(mi->plan.arch, mi->plan.meta, options.context, options.batch),
                options.context, options.batch, 0, options.parallel);
        } catch (...) {
            runner.reset();
            caches.clear();
            if (locked_)
                mi->release();
            locked_ = false;
            throw;
        }
    }

    ~Impl() {
        for (auto &slot : slots) {
            slot.cursor.callbacks = {};
            slot.cursor.cache = nullptr;
            slot.cursor.session = nullptr;
            slot.occupied = false;
        }
        // Drain execution resources before freeing the paired host caches.
        runner.reset();
        caches.clear();
        if (locked_ && mi) {
            mi->release();
            locked_ = false;
        }
    }

    Slot &slot_of(Handle h) {
        if (h.slot >= options.parallel)
            throw std::invalid_argument("handle slot outside pool");
        auto &s = slots[h.slot];
        if (!s.occupied || s.generation != h.generation)
            throw std::invalid_argument("stale generation handle");
        return s;
    }

    const Slot &slot_of(Handle h) const {
        if (h.slot >= options.parallel)
            throw std::invalid_argument("handle slot outside pool");
        const auto &s = slots[h.slot];
        if (!s.occupied || s.generation != h.generation)
            throw std::invalid_argument("stale generation handle");
        return s;
    }

    double elapsed_ms(const Cursor &c) const {
        return std::chrono::duration<double, std::milli>(Clock::now() - c.start).count();
    }

    const std::string &piece(uint32_t token) const { return mi->tokenizer.piece(token); }

    void update_prefix(Cursor &c) {
        c.stats = c.prefill.stats();
        c.result.prefix = c.stats;
    }

    bool report_prefill(Cursor &c) {
        update_prefix(c);
        if (!c.callbacks.progress)
            return true;
        ++c.prefill_reports;
        GenerationProgress p{};
        p.phase = GenerationProgress::Phase::prefill;
        p.processed = c.prefill.position();
        p.total = c.prompt.size();
        p.generated = 0;
        p.elapsed_ms = elapsed_ms(c);
        p.prefix = c.stats;
        try {
            return c.callbacks.progress(p);
        } catch (const std::exception &e) {
            throw RequestFailure(e.what());
        }
    }

    bool report_decode(Cursor &c) {
        if (!c.callbacks.progress)
            return true;
        GenerationProgress p{};
        p.phase = GenerationProgress::Phase::decode;
        p.processed = c.generated;
        p.total = c.limit;
        p.generated = c.generated;
        p.elapsed_ms = elapsed_ms(c);
        p.prefix = c.stats;
        try {
            return c.callbacks.progress(p);
        } catch (const std::exception &e) {
            throw RequestFailure(e.what());
        }
    }

    bool emit_token(Cursor &c, uint32_t token) {
        try {
            return c.callbacks.token(token, piece(token));
        } catch (const std::exception &e) {
            throw RequestFailure(e.what());
        }
    }

    void finish_result(Cursor &c, Generation::Finish finish) {
        c.result.finish = finish;
        c.result.generated_tokens = c.generated;
        c.result.prefix = c.stats;
        const auto now = elapsed_ms(c);
        if (c.decode_started) {
            const auto decode_ms = std::chrono::duration<double, std::milli>(
                Clock::now() - c.decode_start).count();
            c.result.decode_ms = decode_ms;
            if (c.generated > 1 && decode_ms > 0)
                c.result.decode_tps = (c.generated - 1) * 1000.0 / decode_ms;
        }
        c.result.total_ms = now;
    }

    StepOutcome finish_cancelled(Cursor &c) {
        StepOutcome out{};
        out.handle = c.handle;
        out.state = SlotPhase::finished;
        out.cancelled = true;
        if (!c.prefill.started() || !c.decode_started) {
            c.result.finish = Generation::Finish::cancelled;
            c.result.generated_tokens = c.generated;
            const auto now = elapsed_ms(c);
            c.result.prefill_ms = c.result.total_ms = now;
        } else {
            finish_result(c, Generation::Finish::cancelled);
        }
        c.phase = SlotPhase::finished;
        c.finished = true;
        out.result = c.result;
        c.callbacks = {};
        return out;
    }

    StepOutcome finish_failed(Cursor &c, const std::string &error) {
        StepOutcome out{};
        out.handle = c.handle;
        out.state = SlotPhase::finished;
        out.failed = true;
        out.error = error;
        c.result.finish = Generation::Finish::cancelled;
        c.result.generated_tokens = c.generated;
        c.result.total_ms = elapsed_ms(c);
        c.phase = SlotPhase::finished;
        c.finished = true;
        out.result = c.result;
        c.callbacks = {};
        return out;
    }

    StepOutcome accept_prediction(Cursor &c, uint32_t raw, bool first, bool next_ready) {
        StepOutcome out{};
        out.handle = c.handle;
        const auto *constraint = c.callbacks.constraint;
        uint32_t token = raw;
        try {
            if (constraint)
                token = constraint->adjust(token, mi->is_eos(token));
        } catch (const std::exception &e) {
            return finish_failed(c, e.what());
        }
        if (mi->is_eos(token)) {
            finish_result(c, Generation::Finish::stop);
            out.state = SlotPhase::finished;
            out.result = c.result;
            c.phase = SlotPhase::finished;
            c.finished = true;
            c.callbacks = {};
            return out;
        }
        bool keep = true;
        try {
            keep = emit_token(c, token);
        } catch (const RequestFailure &e) {
            return finish_failed(c, e.what());
        }
        if (!keep) {
            finish_result(c, Generation::Finish::cancelled);
            out.state = SlotPhase::finished;
            out.cancelled = true;
            out.result = c.result;
            c.phase = SlotPhase::finished;
            c.finished = true;
            c.callbacks = {};
            return out;
        }
        ++c.generated;
        c.result.generated_tokens = c.generated;
        out.token_emitted = true;
        keep = true;
        try {
            keep = report_decode(c);
        } catch (const RequestFailure &e) {
            return finish_failed(c, e.what());
        }
        if (!keep) {
            finish_result(c, Generation::Finish::cancelled);
            out.state = SlotPhase::finished;
            out.cancelled = true;
            out.result = c.result;
            c.phase = SlotPhase::finished;
            c.finished = true;
            c.callbacks = {};
            return out;
        }
        if (c.generated == c.limit) {
            finish_result(c, Generation::Finish::length);
            out.state = SlotPhase::finished;
            out.result = c.result;
            c.phase = SlotPhase::finished;
            c.finished = true;
            c.callbacks = {};
            return out;
        }
        (void)first;
        (void)next_ready;
        c.pending_input = token;
        c.has_pending = true;
        c.phase = SlotPhase::decode;
        out.state = SlotPhase::decode;
        out.result = c.result;
        return out;
    }

    StepOutcome finish_prompt(Cursor &c) {
        // Full-hit or short-prompt paths with no chunk progress line still report once.
        if (!c.prefill_reports) {
            try {
                if (!report_prefill(c))
                    return finish_cancelled(c);
            } catch (const RequestFailure &e) {
                return finish_failed(c, e.what());
            }
        }
        update_prefix(c);
        c.result.prefill_ms = elapsed_ms(c);
        c.result.ttft_ms = c.result.prefill_ms;
        c.result.prefill_tps = c.result.prefill_ms > 0
            ? c.prompt.size() * 1000.0 / c.result.prefill_ms : 0.0;
        c.result.prefill_ms = c.result.prefill_ms;
        c.decode_start = Clock::now();
        c.decode_started = true;
        const uint32_t raw = c.prefill.token();
        return accept_prediction(c, raw, true, true);
    }

    StepOutcome prefill_one(Handle h) {
        auto &s = slot_of(h);
        auto &c = s.cursor;
        if (c.phase != SlotPhase::prefill)
            throw std::invalid_argument("handle is not in prefill");
        if (!c.prefill.started()) {
            c.session = &runner->session(h.slot);
            c.cache = h.slot < caches.size() ? caches[h.slot].get() : nullptr;
            c.prefill.begin(*c.session, c.cache, c.prompt, options.batch,
                            [this](size_t prefix, size_t total) {
                                return runner->can_split_prefill(prefix, total);
                            });
            update_prefix(c);
        }
        StepOutcome out{};
        out.handle = h;
        PrefillCursor::Chunk chunk;
        if (!c.prefill.next(chunk)) {
            return finish_prompt(c);
        }
        uint32_t raw{};
        try {
            raw = runner->append_greedy(chunk.tokens, chunk.offset, h.slot);
        } catch (const std::exception &e) {
            if (!engine_fatal_message(e.what())) {
                return finish_failed(c, e.what());
            }
            broken_ = true;
            throw;
        }
        c.prefill.advance(chunk, raw);
        update_prefix(c);
        if (chunk.reports_progress) {
            try {
                if (!report_prefill(c))
                    return finish_cancelled(c);
            } catch (const RequestFailure &e) {
                return finish_failed(c, e.what());
            }
        }
        try {
            c.prefill.publish(chunk);
        } catch (...) {
            broken_ = true;
            throw;
        }
        if (c.prefill.done())
            return finish_prompt(c);
        out.state = SlotPhase::prefill;
        out.result = c.result;
        return out;
    }

    StepOutcome decode_one(Handle h) {
        auto &s = slot_of(h);
        auto &c = s.cursor;
        if (c.phase != SlotPhase::decode || !c.has_pending)
            throw std::invalid_argument("handle is not ready for decode");
        StepOutcome out{};
        out.handle = h;
        const uint32_t input = c.pending_input;
        auto *constraint = c.callbacks.constraint;
        uint32_t raw{};
        const bool doubled = true;
        (void)doubled;
        try {
            raw = runner->append_greedy(std::span<const uint32_t>(&input, 1), 0, h.slot);
        } catch (const std::exception &e) {
            if (!engine_fatal_message(e.what()))
                return finish_failed(c, e.what());
            broken_ = true;
            throw;
        }
        c.has_pending = false;
        if (c.cache)
            c.cache->decoded(input);
        // Reselect immediately on this row's scores before any other row runs.
        try {
            if (constraint && constraint->active()) {
                const auto vocab = mi->plan.meta.tokens.size();
                auto allowed = [&](uint32_t id) {
                    return constraint->allows(id, piece(id), mi->tokenizer.is_special(id), mi->is_eos(id));
                };
                if (!allowed(raw)) {
                    std::vector<uint32_t> mask((vocab + 31) / 32, 0);
                    for (uint32_t id = 0; id < vocab; ++id) {
                        if (allowed(id))
                            mask[id / 32] |= 1u << (id % 32);
                    }
                    try {
                        raw = runner->reselect(mask, h.slot);
                    } catch (const std::exception &e) {
                        const std::string_view msg(e.what());
                        if (msg.find("no token satisfies") != msg.npos ||
                            msg.find("nonfinite constrained") != msg.npos)
                            return finish_failed(c, e.what());
                        throw;
                    }
                }
            }
        } catch (const RequestFailure &e) {
            return finish_failed(c, e.what());
        } catch (const std::exception &e) {
            if (!engine_fatal_message(e.what()))
                return finish_failed(c, e.what());
            broken_ = true;
            throw;
        }
        return accept_prediction(c, raw, false, false);
    }

    RoundResult decode_batch_rows(std::span<const Handle> ready) {
        const unsigned width = unsigned(ready.size());
        RoundResult result;
        result.width = width;
        result.batched = true;
        result.outcomes.reserve(width);
        std::vector<DecodeRow> rows;
        rows.reserve(width);
        std::array<bool, 4> seen{};
        for (auto h : ready) {
            auto &s = slot_of(h);
            auto &c = s.cursor;
            if (c.phase != SlotPhase::decode || !c.has_pending ||
                h.slot >= 4 || seen[h.slot])
                throw std::logic_error("invalid batch decode handle");
            seen[h.slot] = true;
            const unsigned pos = unsigned(c.prompt.size() + c.generated - 1);
            rows.push_back({h, c.pending_input, pos});
        }
        std::vector<uint32_t> tokens;
        try {
            tokens = runner->decode_batch(rows);
        } catch (...) {
            broken_ = true;
            throw;
        }
        for (unsigned i = 0; i < width; ++i) {
            auto &c = slot_of(rows[i].h).cursor;
            c.has_pending = false;
            if (c.cache)
                c.cache->decoded(rows[i].input);
        }
        std::vector<uint32_t> final_tokens = tokens;
        std::vector<std::string> errors(width);
        for (unsigned i = 0; i < width; ++i) {
            auto &c = slot_of(rows[i].h).cursor;
            if (tokens[i] == UINT32_MAX) {
                errors[i] = "empty or nonfinite logits";
                continue;
            }
            const auto *constraint = c.callbacks.constraint;
            try {
                if (constraint && constraint->active()) {
                    const auto vocab = mi->plan.meta.tokens.size();
                    auto allowed = [&](uint32_t id) {
                        return constraint->allows(id, piece(id), mi->tokenizer.is_special(id),
                                                  mi->is_eos(id));
                    };
                    if (!allowed(tokens[i])) {
                        std::vector<uint32_t> mask((vocab + 31) / 32, 0);
                        for (uint32_t id = 0; id < vocab; ++id)
                            if (allowed(id))
                                mask[id / 32] |= 1u << (id % 32);
                        try {
                            final_tokens[i] = runner->reselect_row(i, mask);
                        } catch (const std::exception &e) {
                            const std::string_view msg(e.what());
                            if (msg.find("no token satisfies") != msg.npos ||
                                msg.find("nonfinite constrained") != msg.npos)
                                errors[i] = e.what();
                            else
                                throw;
                        }
                    }
                }
            } catch (const RequestFailure &e) {
                errors[i] = e.what();
            } catch (const std::exception &e) {
                if (!engine_fatal_message(e.what())) {
                    errors[i] = e.what();
                } else {
                    broken_ = true;
                    throw;
                }
            }
        }
        for (unsigned i = 0; i < width; ++i) {
            auto &c = slot_of(rows[i].h).cursor;
            if (!errors[i].empty()) {
                result.outcomes.push_back(finish_failed(c, errors[i]));
            } else {
                result.outcomes.push_back(accept_prediction(c, final_tokens[i], false, false));
            }
        }
        return result;
    }

    RoundResult decode_round(std::span<const Handle> ready) {
        RoundResult result;
        result.width = unsigned(ready.size());
        result.outcomes.reserve(ready.size());
        if (ready.empty())
            return result;
        if (serve_batch_ && ready.size() > 1)
            return decode_batch_rows(ready);
        for (auto h : ready)
            result.outcomes.push_back(decode_one(h));
        return result;
    }
};

GenerationPool::GenerationPool(Model &model) : impl(std::make_unique<Impl>(model)) {}
GenerationPool::~GenerationPool() = default;

unsigned GenerationPool::parallel() const { return impl->options.parallel; }
unsigned GenerationPool::context() const { return unsigned(impl->options.context); }
unsigned GenerationPool::batch() const { return unsigned(impl->options.batch); }
unsigned GenerationPool::prefix_slots() const { return impl->options.prefix_slots; }
const PlanOptions &GenerationPool::options() const { return impl->options; }
bool GenerationPool::batching_enabled() const { return impl->serve_batch_; }

size_t GenerationPool::reusable(unsigned idle_slot, std::span<const uint32_t> prompt) const {
    if (idle_slot >= impl->options.parallel || prompt.empty() ||
        prompt.size() > impl->options.context || idle_slot >= impl->caches.size())
        return 0;
    try {
        return impl->caches[idle_slot]->match(
            prompt, size_t(impl->options.batch),
            [this](size_t prefix, size_t total) {
                return impl->runner->can_split_prefill(prefix, total);
            });
    } catch (...) {
        return 0;
    }
}

Handle GenerationPool::bind(unsigned idle_slot, std::span<const uint32_t> prompt, unsigned limit,
                            GenerateCallbacks callbacks) {
    if (impl->broken_)
        throw std::runtime_error("generation executor unavailable");
    if (idle_slot >= impl->options.parallel)
        throw std::invalid_argument("slot outside parallel execution");
    auto &s = impl->slots[idle_slot];
    if (s.occupied)
        throw std::logic_error("slot already occupied");
    if (prompt.empty() || !limit || !callbacks.token ||
        prompt.size() > impl->options.context ||
        limit - 1 > impl->options.context - prompt.size())
        throw std::invalid_argument("invalid generation request or context exceeded");
    s.occupied = true;
    s.generation = impl->next_generation++;
    s.cursor = Impl::Cursor{};
    auto &c = s.cursor;
    c.handle = {idle_slot, s.generation};
    c.prompt.assign(prompt.begin(), prompt.end());
    c.limit = limit;
    c.result.prompt_tokens = c.prompt.size();
    c.result.finish = Generation::Finish::length;
    c.callbacks = std::move(callbacks);
    c.start = Clock::now();
    c.phase = SlotPhase::prefill;
    return c.handle;
}

StepOutcome GenerationPool::prefill_one(Handle h) { return impl->prefill_one(h); }
RoundResult GenerationPool::decode_round(std::span<const Handle> ready) {
    return impl->decode_round(ready);
}

Generation GenerationPool::status(Handle h) const {
    const auto &c = impl->slot_of(h).cursor;
    Generation r = c.result;
    r.generated_tokens = c.generated;
    r.prefix = c.stats;
    r.total_ms = impl->elapsed_ms(c);
    return r;
}

void GenerationPool::retire(Handle h, ReleaseMode mode) {
    if (h.slot >= impl->options.parallel)
        return;
    auto &s = impl->slots[h.slot];
    if (!s.occupied || s.generation != h.generation)
        return;
    if (mode == ReleaseMode::clear && h.slot < impl->caches.size() && impl->caches[h.slot])
        impl->caches[h.slot]->clear();
    auto &c = s.cursor;
    c.callbacks = {};
    c.prompt.clear();
    c.prefill = PrefillCursor{};
    c.cache = nullptr;
    c.session = nullptr;
    c.finished = true;
    c.phase = SlotPhase::finished;
    s.occupied = false;
}

bool GenerationPool::valid(Handle h) const {
    return h.slot < impl->options.parallel && impl->slots[h.slot].occupied &&
           impl->slots[h.slot].generation == h.generation;
}

bool GenerationPool::broken() const { return impl->broken_; }

RoundResult GenerationPool::decode_batch(std::vector<DecodeRow> rows) {
    RoundResult result;
    result.width = unsigned(rows.size());
    result.outcomes.reserve(rows.size());
    for (const auto &row : rows) {
        auto &c = impl->slot_of(row.h).cursor;
        if (c.pending_input != row.input ||
            c.prompt.size() + c.generated - 1 != row.position)
            throw std::logic_error("decode row cursor mismatch");
        result.outcomes.push_back(impl->decode_one(row.h));
    }
    return result;
}

} // namespace minfer::engine
