#include "server/server.hpp"
#include "server/tools.hpp"
#include "engine/generation.hpp"

#include "cli/log.hpp"
#include "minfer.hpp"
#include "httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace minfer::server {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr auto body_limit = size_t(64) << 20;
constexpr auto disconnect_interval = std::chrono::milliseconds(100);
constexpr auto ping_interval = std::chrono::seconds(15);
constexpr unsigned default_max_tokens = 4096;
constexpr unsigned default_decode_every = 40;
constexpr size_t max_queued_requests = 16;

int64_t now_seconds() {
    return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count());
}

volatile sig_atomic_t shutdown_signal_received = 0;
int shutdown_signal_fd = -1;

void handle_shutdown_signal(int) {
    shutdown_signal_received = 1;
    const char byte = 1;
    if (shutdown_signal_fd >= 0)
        (void)::write(shutdown_signal_fd, &byte, 1);
}

std::string dump_json(const json &value) {
    return value.dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string finish_reason(Generation::Finish finish) {
    switch (finish) {
    case Generation::Finish::stop: return "stop";
    case Generation::Finish::length: return "length";
    case Generation::Finish::cancelled: return "cancelled";
    }
    return "stop";
}

// Return the length of the longest prefix that does not end inside a UTF-8
// sequence. Invalid bytes are left for JSON's replacement error handler.
size_t utf8_complete_prefix(std::string_view text) {
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80) {
            ++i;
            continue;
        }
        size_t need = 0;
        if (c >= 0xc2 && c <= 0xdf)
            need = 2;
        else if (c >= 0xe0 && c <= 0xef)
            need = 3;
        else if (c >= 0xf0 && c <= 0xf4)
            need = 4;
        if (!need) {
            ++i;
            continue;
        }
        if (i + need > text.size())
            break;
        bool valid = true;
        for (size_t j = 1; j < need; ++j) {
            if ((static_cast<unsigned char>(text[i + j]) & 0xc0) != 0x80) {
                valid = false;
                break;
            }
        }
        if (!valid) {
            ++i;
            continue;
        }
        i += need;
    }
    return i;
}

struct SchedulerWake {
    std::mutex mutex;
    std::condition_variable cv;
};

constexpr size_t max_sse_bytes = size_t(1) << 20;
constexpr size_t max_sse_chunks = 4096;

struct Request {
    struct Chunk {
        bool reasoning{};
        std::string text;
    };

    int id{};
    std::vector<uint32_t> tokens;
    unsigned max_tokens{};
    bool stream{};
    tools::Turn tools;
    bool reasoning_mode{};
    uint32_t think_end{};
    std::atomic<bool> cancelled{false};
    std::weak_ptr<SchedulerWake> wake;

    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Chunk> chunks;
    size_t chunk_bytes{};
    std::string content;
    std::string reasoning;
    std::string pending_content;
    std::string pending_reasoning;
    std::string final_suffix;
    bool in_reasoning{};
    bool finished{};
    bool failed{};
    bool slow_client{};
    std::string error;
    Generation result;
    PrefixStats prefix_stats{};

    // Timing, monotonic; enqueue time is immutable after submission.
    Clock::time_point enqueued_at{};
    Clock::time_point bound_at{};
    Clock::time_point first_model_at{};
    Clock::time_point last_model_at{};
    Clock::time_point first_visible_at{};
    Clock::time_point completed_at{};
    double queue_ms{};
    bool has_model_token{};
    bool has_visible_token{};
    size_t model_tokens{};
    size_t emitted_turns{};
    std::vector<double> intervals_ms;

    // Only the engine thread touches the fields below.
    bool prefill_events{};
    size_t last_prefill_processed{};
    double last_prefill_elapsed_ms{};
    double prefill_ms{};

    void cancel() {
        cancelled.store(true, std::memory_order_relaxed);
        if (auto s = wake.lock()) {
            std::lock_guard lock(s->mutex);
            s->cv.notify_all();
        }
    }
};

class Service {
    engine::GenerationPool &pool;
    uint64_t context_;
    unsigned parallel_;
    unsigned decode_every_{default_decode_every};
    std::shared_ptr<SchedulerWake> wake_ = std::make_shared<SchedulerWake>();
    std::thread worker;

    struct Active {
        std::shared_ptr<Request> request;
        engine::Handle handle{};
        engine::SlotPhase phase{engine::SlotPhase::prefill};
        bool bound{};
    };
    std::array<Active, 4> active_{};
    std::deque<std::shared_ptr<Request>> queue;
    bool stopping_{};
    std::atomic<bool> failed_{};
    std::atomic<int> next_id{1};
    unsigned next_prefill_{};
    std::array<bool, 4> ever_used_{};
    std::array<uint64_t, 4> idle_since_{};
    uint64_t idle_clock_{};

    // Only the worker records steps and flushes. HTTP submitters can also
    // record completions when they reclaim cancelled entries in a full queue.
    std::mutex completions_mutex_;
    Clock::time_point window_start_{};
    bool window_active_{};
    unsigned window_tokens_{};
    unsigned window_steady_tokens_{};
    unsigned window_no_tokens_{};
    unsigned window_done_{};
    unsigned window_cancelled_{};
    unsigned window_failed_{};
    uint64_t round_id_{};
    uint64_t forward_count_{};
    size_t window_reused_{};
    size_t window_recomputed_{};
    std::array<unsigned, 5> window_widths_{};
    double max_prefill_block_ms_{};
    struct Latency {
        double queue_ms{}, ttft_ms{}, visible_ms{}, complete_ms{};
    };
    std::vector<Latency> window_latencies_;
    std::vector<double> window_intervals_ms_;
    std::function<void()> on_fatal_;

    double ms_between(Clock::time_point a, Clock::time_point b) const {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    static double percentile(std::vector<double> values, double q) {
        if (values.empty())
            return 0.0;
        std::ranges::sort(values);
        const size_t i = std::min(values.size() - 1, size_t(q * double(values.size() - 1)));
        return values[i];
    }

    unsigned active_count_locked() const {
        unsigned n = 0;
        for (const auto &a : active_)
            if (a.request)
                ++n;
        return n;
    }

    unsigned count_phase_locked(engine::SlotPhase phase) const {
        unsigned n = 0;
        for (const auto &a : active_)
            if (a.request && a.bound && a.phase == phase)
                ++n;
        return n;
    }

    void flush_window() {
        std::lock_guard stats_lock(completions_mutex_);
        if (!window_tokens_ && !window_done_ && !window_cancelled_ && !window_failed_ &&
            window_latencies_.empty()) {
            window_active_ = false;
            max_prefill_block_ms_ = 0.0;
            return;
        }
        unsigned running = 0, prefill = 0, decoding = 0, queued = 0;
        {
            std::lock_guard lock(wake_->mutex);
            running = active_count_locked();
            prefill = count_phase_locked(engine::SlotPhase::prefill);
            decoding = count_phase_locked(engine::SlotPhase::decode);
            queued = unsigned(queue.size());
        }
        const auto now = Clock::now();
        const double elapsed = window_active_ ? std::chrono::duration<double>(now - window_start_).count()
                                              : 0.0;
        const double tps = elapsed > 0 ? double(window_tokens_) / elapsed : 0.0;
        const double steady_tps = elapsed > 0 ? double(window_steady_tokens_) / elapsed : 0.0;
        std::string widths;
        for (unsigned w = 1; w < window_widths_.size(); ++w) {
            if (!window_widths_[w])
                continue;
            if (!widths.empty())
                widths += ',';
            widths += std::to_string(w) + ":" + std::to_string(window_widths_[w]);
        }
        if (widths.empty())
            widths = "none";
        minfer::cli::log_debug(
            "Serve window  #running: {}, #prefill: {}, #decoding: {}, #queued: {}, #batch: {}, "
            "#done: {}, #cancelled: {}, #failed: {}, #prompt-reused: {}, #prompt-recomputed: {}, "
            "#tg-tps: {:.1f}, #decode-tps: {:.1f}, #no-token: {}, #max-prefill-block-ms: {:.1f}",
            running, prefill, decoding, queued, widths, window_done_, window_cancelled_,
            window_failed_, window_reused_, window_recomputed_, tps, steady_tps,
            window_no_tokens_, max_prefill_block_ms_);
        if (!window_latencies_.empty()) {
            std::vector<double> queue_ms, ttft_ms, completion_ms;
            queue_ms.reserve(window_latencies_.size());
            ttft_ms.reserve(window_latencies_.size());
            completion_ms.reserve(window_latencies_.size());
            for (const auto &l : window_latencies_) {
                queue_ms.push_back(l.queue_ms);
                if (l.ttft_ms >= 0)
                    ttft_ms.push_back(l.ttft_ms);
                completion_ms.push_back(l.complete_ms);
            }
            const double q50 = percentile(ttft_ms, 0.5), q95 = percentile(ttft_ms, 0.95);
            const double qmax = ttft_ms.empty() ? 0.0 : *std::ranges::max_element(ttft_ms);
            const double i50 = percentile(window_intervals_ms_, 0.5);
            const double i95 = percentile(window_intervals_ms_, 0.95);
            const double imax = window_intervals_ms_.empty()
                                    ? 0.0 : *std::ranges::max_element(window_intervals_ms_);
            minfer::cli::log_debug(
                "Serve latency #queue-p50: {:.1f}, #ttft-p50: {:.1f}, #ttft-p95: {:.1f}, "
                "#ttft-max: {:.1f}, #interval-p50: {:.1f}, #interval-p95: {:.1f}, "
                "#interval-max: {:.1f}, #complete-max: {:.1f}",
                percentile(queue_ms, 0.5), q50, q95, qmax, i50, i95, imax,
                *std::ranges::max_element(completion_ms));
        }
        window_tokens_ = window_steady_tokens_ = window_no_tokens_ = 0;
        window_done_ = window_cancelled_ = window_failed_ = 0;
        window_reused_ = window_recomputed_ = 0;
        window_widths_.fill(0);
        max_prefill_block_ms_ = 0.0;
        window_latencies_.clear();
        window_intervals_ms_.clear();
        window_active_ = false;
    }

    void start_window() {
        if (!window_active_) {
            window_active_ = true;
            window_start_ = Clock::now();
        }
    }

    void maybe_window(unsigned added_tokens, unsigned width, bool batched = false) {
        window_tokens_ += added_tokens;
        if (width)
            window_widths_.at(batched ? width : 1) += batched ? 1 : width;
        if (decode_every_ && window_tokens_ >= decode_every_)
            flush_window();
    }

    size_t queued_count() const {
        std::lock_guard lock(wake_->mutex);
        return queue.size();
    }

    void log_prefill(Request &request, const GenerationProgress &progress) {
        const double hit = progress.total ? 100.0 * progress.prefix.reused / progress.total : 0.0;
        const size_t base = request.prefill_events == 0
                                ? std::min(progress.prefix.reused, progress.processed)
                                : request.last_prefill_processed;
        const size_t chunk = progress.processed >= base ? progress.processed - base : progress.processed;
        const double previous = request.prefill_events == 0 ? 0.0 : request.last_prefill_elapsed_ms;
        const double chunk_ms = std::max(0.0, progress.elapsed_ms - previous);
        const double chunk_tps = chunk && chunk_ms > 0 ? chunk * 1000.0 / chunk_ms : 0.0;
        const double usage =
            context_ ? 100.0 * double(progress.processed) / double(context_) : 0.0;
        minfer::cli::log_info(
            "Prefill batch  #token-usage: {:.1f}%, #cache-hit: {:.1f}%, #pp-tps: {:.1f}, #queue: {}",
            usage, hit, chunk_tps, queued_count());
    }

    void log_decode(const Request &request, const GenerationProgress &progress) {
        if (!decode_every_ || progress.generated == 0 || progress.generated % decode_every_ != 0)
            return;
        const double decode_ms = std::max(0.0, progress.elapsed_ms - request.prefill_ms);
        const double tps = progress.generated > 1 && decode_ms > 0
                               ? (progress.generated - 1) * 1000.0 / decode_ms
                               : 0.0;
        const double usage = context_
            ? 100.0 * double(request.tokens.size() + progress.generated) / double(context_) : 0.0;
        minfer::cli::log_info(
            "Decode batch   #token-usage: {:.1f}%, #token-gen: {}, #tg-tps: {:.1f}, #queue: {}",
            usage, progress.generated, tps, queued_count());
    }

    bool flush_pending_locked(Request &request, bool reasoning_channel, bool all) {
        auto &pending = reasoning_channel ? request.pending_reasoning : request.pending_content;
        if (pending.empty())
            return true;
        const size_t safe = all ? pending.size() : utf8_complete_prefix(pending);
        if (!safe)
            return true;
        if (request.chunks.size() >= max_sse_chunks ||
            request.chunk_bytes + safe > max_sse_bytes) {
            request.slow_client = true;
            request.failed = true;
            request.error = "slow_client";
            request.cancelled.store(true, std::memory_order_relaxed);
            request.finished = true;
            request.chunks.clear();
            request.chunk_bytes = 0;
            return false;
        }
        request.chunks.push_back({reasoning_channel, pending.substr(0, safe)});
        request.chunk_bytes += safe;
        pending.erase(0, safe);
        return true;
    }

    bool append_piece(const std::shared_ptr<Request> &request, uint32_t token, std::string_view piece) {
        if (request->cancelled.load(std::memory_order_relaxed))
            return false;
        const auto now = Clock::now();
        {
            std::lock_guard lock(request->mutex);
            if (!request->has_model_token) {
                request->has_model_token = true;
                request->first_model_at = now;
            } else {
                request->intervals_ms.push_back(ms_between(request->last_model_at, now));
            }
            request->last_model_at = now;
            ++request->model_tokens;
        }
        auto &tools = request->tools;
        if (!request->in_reasoning && tools.hold(token, piece))
            return true;
        bool slow = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->finished) {
                slow = request->slow_client;
            } else if (request->in_reasoning && token == request->think_end) {
                if (request->stream && !flush_pending_locked(*request, true, true))
                    slow = true;
                request->in_reasoning = false;
                request->tools.thinking = false;
            } else {
                const bool reasoning_channel = request->in_reasoning;
                if (request->stream) {
                    auto &pending = reasoning_channel ? request->pending_reasoning
                                                      : request->pending_content;
                    pending.append(piece);
                    if (!flush_pending_locked(*request, reasoning_channel, false))
                        slow = true;
                } else {
                    (reasoning_channel ? request->reasoning : request->content).append(piece);
                }
            }
        }
        if (slow) {
            minfer::cli::log_warn("Request {} slow_client", request->id);
            return false;
        }
        request->cv.notify_all();
        return true;
    }

    bool on_progress(const std::shared_ptr<Request> &request, const GenerationProgress &update) {
        if (update.phase == GenerationProgress::Phase::prefill) {
            log_prefill(*request, update);
            request->prefill_events = true;
            request->last_prefill_processed = update.processed;
            request->last_prefill_elapsed_ms = update.elapsed_ms;
            request->prefill_ms = update.elapsed_ms;
            request->prefix_stats = update.prefix;
            request->result.prefix = update.prefix;
        } else {
            log_decode(*request, update);
            request->prefix_stats = update.prefix;
        }
        return !request->cancelled.load(std::memory_order_relaxed);
    }

    GenerateCallbacks make_callbacks(const std::shared_ptr<Request> &request) {
        GenerateCallbacks callbacks;
        callbacks.token = [this, request](uint32_t token, std::string_view piece) {
            return append_piece(request, token, piece);
        };
        callbacks.progress = [this, request](const GenerationProgress &update) {
            return on_progress(request, update);
        };
        if (request->tools.constrained)
            callbacks.constraint = &request->tools;
        return callbacks;
    }

    void finish_waiting_cancelled(const std::shared_ptr<Request> &request) {
        Generation result;
        result.prompt_tokens = request->tokens.size();
        result.finish = Generation::Finish::cancelled;
        complete_request(request, result, false, {}, true, {});
    }

    void complete_request(const std::shared_ptr<Request> &request, Generation result, bool failed,
                          std::string error, bool cancelled, const std::string &tail) {
        if (result.finish == Generation::Finish::cancelled)
            cancelled = true;
        const auto now = Clock::now();
        bool publish = false;
        bool slow = false;
        Latency sample{};
        bool has_model = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->finished) {
                slow = request->slow_client;
            } else {
                if (!failed && !cancelled && !tail.empty()) {
                    if (request->stream)
                        request->final_suffix += tail;
                    else
                        request->content += tail;
                }
                if (request->stream) {
                    if (!flush_pending_locked(*request, true, true) ||
                        !flush_pending_locked(*request, false, true))
                        slow = true;
                }
                if (!slow) {
                    request->result = result;
                    request->failed = failed;
                    request->error = std::move(error);
                    request->completed_at = now;
                    request->finished = true;
                    publish = true;
                    // A queued cancellation waits until termination, never until epoch zero.
                    const auto end = request->bound_at == Clock::time_point{} ? now : request->bound_at;
                    sample.queue_ms = ms_between(request->enqueued_at, end);
                    sample.ttft_ms = request->has_model_token
                                         ? ms_between(request->enqueued_at, request->first_model_at)
                                         : -1.0;
                    sample.visible_ms = request->has_visible_token
                                            ? ms_between(request->enqueued_at,
                                                         request->first_visible_at)
                                            : -1.0;
                    sample.complete_ms = ms_between(request->enqueued_at, now);
                    has_model = request->has_model_token;
                }
            }
        }
        request->cv.notify_all();
        if (!publish) {
            if (slow)
                minfer::cli::log_warn("Request {} slow_client", request->id);
            return;
        }
        {
            std::lock_guard lock(completions_mutex_);
            window_latencies_.push_back(sample);
            if (!has_model)
                ++window_no_tokens_;
            for (double interval : request->intervals_ms)
                window_intervals_ms_.push_back(interval);
            window_reused_ += result.prefix.reused;
            window_recomputed_ += result.prefix.recomputed;
            if (failed)
                ++window_failed_;
            else if (cancelled)
                ++window_cancelled_;
            else
                ++window_done_;
        }
        if (failed)
            minfer::cli::log_error("Request 500 Internal Server Error: {}", request->error);
        else if (cancelled)
            minfer::cli::log_warn("Request 499 Client Closed");
        else
            minfer::cli::log_info("Request 200 OK");
        minfer::cli::log_debug(
            "Request latency #id={} #queue_ms={:.1f} #ttft_ms={:.1f} #visible_ms={:.1f} "
            "#complete_ms={:.1f} #tokens={} #intervals={}",
            request->id, sample.queue_ms, sample.ttft_ms, sample.visible_ms, sample.complete_ms,
            request->model_tokens, request->intervals_ms.size());
    }

    void release_active(unsigned slot, engine::ReleaseMode mode) {
        engine::Handle handle{};
        std::shared_ptr<Request> request;
        {
            std::lock_guard lock(wake_->mutex);
            handle = active_[slot].handle;
            request = std::move(active_[slot].request);
            active_[slot] = {};
            idle_since_[slot] = ++idle_clock_;
        }
        if (request && pool.valid(handle))
            pool.retire(handle, mode);
    }

    void cancel_active_requests() {
        for (unsigned slot = 0; slot < parallel_; ++slot) {
            std::shared_ptr<Request> request;
            engine::Handle handle{};
            bool bound = false;
            {
                std::lock_guard lock(wake_->mutex);
                if (!active_[slot].request)
                    continue;
                if (!active_[slot].request->cancelled.load(std::memory_order_relaxed))
                    continue;
                request = active_[slot].request;
                handle = active_[slot].handle;
                bound = active_[slot].bound;
            }
            if (!request)
                continue;
            Generation result;
            if (bound && pool.valid(handle)) {
                result = pool.status(handle);
                pool.retire(handle, engine::ReleaseMode::keep);
            }
            result.finish = Generation::Finish::cancelled;
            if (result.prompt_tokens == 0)
                result.prompt_tokens = request->tokens.size();
            result.generated_tokens = request->model_tokens;
            complete_request(request, result, false, {}, true, {});
            {
                std::lock_guard lock(wake_->mutex);
                if (active_[slot].request == request) {
                    active_[slot] = {};
                    idle_since_[slot] = ++idle_clock_;
                }
            }
        }
    }

    void drain_waiting_cancelled() {
        std::vector<std::shared_ptr<Request>> done;
        {
            std::lock_guard lock(wake_->mutex);
            for (auto it = queue.begin(); it != queue.end();) {
                const bool drop = (*it)->cancelled.load(std::memory_order_relaxed) ||
                                  stopping_;
                if (drop) {
                    done.push_back(std::move(*it));
                    it = queue.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (const auto &request : done)
            finish_waiting_cancelled(request);
    }

    void fail_all(const std::string &message) {
        failed_ = true;
        std::vector<std::shared_ptr<Request>> waiting;
        std::array<std::pair<std::shared_ptr<Request>, engine::Handle>, 4> actives{};
        {
            std::lock_guard lock(wake_->mutex);
            stopping_ = true;
            for (auto &request : queue) {
                request->cancelled.store(true, std::memory_order_relaxed);
                waiting.push_back(request);
            }
            queue.clear();
            for (unsigned slot = 0; slot < parallel_; ++slot) {
                if (active_[slot].request) {
                    active_[slot].request->cancelled.store(true, std::memory_order_relaxed);
                    actives[slot] = {active_[slot].request, active_[slot].handle};
                    active_[slot] = {};
                    idle_since_[slot] = ++idle_clock_;
                }
            }
        }
        wake_->cv.notify_all();
        for (const auto &request : waiting) {
            Generation result;
            result.prompt_tokens = request->tokens.size();
            result.finish = Generation::Finish::cancelled;
            complete_request(request, result, true, message, false, {});
        }
        for (const auto &[request, handle] : actives) {
            if (!request)
                continue;
            if (pool.valid(handle)) {
                Generation result = pool.status(handle);
                pool.retire(handle, engine::ReleaseMode::clear);
                complete_request(request, result, true, message, false, {});
            } else {
                Generation result;
                result.prompt_tokens = request->tokens.size();
                complete_request(request, result, true, message, false, {});
            }
        }
        flush_window();
        if (on_fatal_)
            on_fatal_();
    }

    void handle_outcome(unsigned slot, const engine::StepOutcome &outcome) {
        std::shared_ptr<Request> request;
        {
            std::lock_guard lock(wake_->mutex);
            if (active_[slot].request && active_[slot].handle.slot == outcome.handle.slot &&
                active_[slot].handle.generation == outcome.handle.generation)
                request = active_[slot].request;
        }
        if (!request)
            return;
        if (outcome.token_emitted && request->model_tokens > 1)
            ++window_steady_tokens_;
        if (outcome.state != engine::SlotPhase::finished) {
            std::lock_guard lock(wake_->mutex);
            if (active_[slot].request == request)
                active_[slot].phase = outcome.state;
            return;
        }
        Generation result = outcome.result;
        bool failed = outcome.failed;
        bool cancelled = outcome.cancelled ||
                         result.finish == Generation::Finish::cancelled;
        std::string error = outcome.error;
        std::string tail;
        if (!failed && !cancelled) {
            try {
                auto &tools = request->tools;
                if (!tools.tail.empty() &&
                    !(result.finish == Generation::Finish::stop && tools.finish(request->id))) {
                    if (tools.constrained && result.finish == Generation::Finish::stop)
                        throw std::runtime_error("generated tool arguments failed validation");
                    tail = tools.tail;
                }
            } catch (const std::exception &e) {
                failed = true;
                error = e.what();
            }
        }
        engine::ReleaseMode release = engine::ReleaseMode::keep;
        if (pool.valid(outcome.handle)) {
            pool.retire(outcome.handle, release);
        }
        {
            std::lock_guard lock(wake_->mutex);
            if (active_[slot].request == request) {
                active_[slot] = {};
                idle_since_[slot] = ++idle_clock_;
            }
        }
        complete_request(request, result, failed, error, cancelled, tail);
    }

    void admit_requests() {
        for (;;) {
            std::shared_ptr<Request> front;
            std::vector<unsigned> free_slots;
            {
                std::lock_guard lock(wake_->mutex);
                if (stopping_)
                    return;
                if (queue.empty())
                    return;
                front = queue.front();
                for (unsigned slot = 0; slot < parallel_; ++slot)
                    if (!active_[slot].request)
                        free_slots.push_back(slot);
                if (free_slots.empty())
                    return;
                if (front->cancelled.load(std::memory_order_relaxed))
                    return; // drained by caller next round
            }
            unsigned chosen = 0;
            bool have = false;
            struct Pick {
                size_t reuse{};
                bool blank{};
                uint64_t idle{};
                unsigned slot{};
            } pick{};
            auto better_pick = [](const Pick &a, const Pick &b) {
                if (a.reuse != b.reuse)
                    return a.reuse > b.reuse;
                if (a.reuse == 0 && a.blank != b.blank)
                    return a.blank > b.blank;
                if (a.idle != b.idle)
                    return a.idle < b.idle;
                return a.slot < b.slot;
            };
            for (unsigned slot : free_slots) {
                Pick p{pool.prefix_slots() ? pool.reusable(slot, front->tokens) : 0,
                       !ever_used_[slot], idle_since_[slot], slot};
                if (!have || better_pick(p, pick)) {
                    pick = p;
                    have = true;
                }
            }
            chosen = pick.slot;
            bool popped = false;
            {
                std::lock_guard lock(wake_->mutex);
                if (stopping_ || queue.empty() || queue.front() != front ||
                    front->cancelled.load(std::memory_order_relaxed) || active_[chosen].request)
                    return;
                queue.pop_front();
                active_[chosen].request = front;
                active_[chosen].phase = engine::SlotPhase::prefill;
                active_[chosen].bound = false;
                active_[chosen].handle = {};
                popped = true;
            }
            if (!popped)
                return;
            try {
                const auto start = Clock::now();
                auto callbacks = make_callbacks(front);
                auto handle = pool.bind(chosen, front->tokens, front->max_tokens, std::move(callbacks));
                front->bound_at = start;
                front->queue_ms = ms_between(front->enqueued_at, start);
                {
                    std::lock_guard lock(wake_->mutex);
                    if (active_[chosen].request == front) {
                        active_[chosen].handle = handle;
                        active_[chosen].bound = true;
                        active_[chosen].phase = engine::SlotPhase::prefill;
                    }
                }
                ever_used_[chosen] = true;
                minfer::cli::log_debug("#req={} bound: #slot={} #generation={} #queue_ms={:.1f}",
                                     front->id, handle.slot, handle.generation, front->queue_ms);
            } catch (const std::exception &e) {
                {
                    std::lock_guard lock(wake_->mutex);
                    if (active_[chosen].request == front) {
                        active_[chosen] = {};
                        idle_since_[chosen] = ++idle_clock_;
                    }
                }
                Generation result;
                result.prompt_tokens = front->tokens.size();
                complete_request(front, result, true, e.what(), false, {});
                return;
            }
        }
    }

    void run_round() {
        {
            std::unique_lock lock(wake_->mutex);
            for (;;) {
                if (stopping_ || !queue.empty() || active_count_locked() > 0)
                    break;
                wake_->cv.wait(lock);
            }
        }
        drain_waiting_cancelled();
        cancel_active_requests();
        admit_requests();

        std::vector<engine::Handle> ready;
        {
            std::lock_guard lock(wake_->mutex);
            for (unsigned slot = 0; slot < parallel_; ++slot) {
                const auto &a = active_[slot];
                if (a.request && a.bound && a.phase == engine::SlotPhase::decode &&
                    !a.request->cancelled.load(std::memory_order_relaxed))
                    ready.push_back(a.handle);
            }
        }
        if (!ready.empty()) {
            start_window();
            ++round_id_;
            auto round = pool.decode_round(ready);
            unsigned emitted = 0;
            for (const auto &out : round.outcomes)
                if (out.token_emitted)
                    ++emitted;
            forward_count_ += round.batched ? 1 : round.width;
            if (round.width > 1) {
                for (unsigned i = 0; i < round.outcomes.size(); ++i) {
                    const auto &out = round.outcomes[i];
                    int request_id = 0;
                    {
                        std::lock_guard lock(wake_->mutex);
                        if (active_[out.handle.slot].request)
                            request_id = active_[out.handle.slot].request->id;
                    }
                    minfer::cli::log_debug(
                        "round={} #req={} #slot={} #generation={} #row={} #prompt={} "
                        "#backend={} #forward={}",
                        round_id_, request_id, out.handle.slot, out.handle.generation, i,
                        out.result.prompt_tokens, round.batched ? "batch" : "line",
                        round.batched ? 1u : round.width);
                }
            }
            for (auto &out : round.outcomes)
                handle_outcome(out.handle.slot, out);
            maybe_window(emitted, round.width, round.batched);
        }
        if (failed_)
            return;

        unsigned prefill_slot = UINT32_MAX;
        {
            std::lock_guard lock(wake_->mutex);
            for (unsigned i = 0; i < parallel_; ++i) {
                const unsigned slot = (next_prefill_ + i) % parallel_;
                const auto &a = active_[slot];
                if (a.request && a.bound && a.phase == engine::SlotPhase::prefill &&
                    !a.request->cancelled.load(std::memory_order_relaxed)) {
                    prefill_slot = slot;
                    break;
                }
            }
        }
        if (prefill_slot != UINT32_MAX) {
            engine::Handle handle{};
            {
                std::lock_guard lock(wake_->mutex);
                handle = active_[prefill_slot].handle;
            }
            next_prefill_ = (prefill_slot + 1) % parallel_;
            start_window();
            const auto start = Clock::now();
            auto out = pool.prefill_one(handle);
            const double block_ms = ms_between(start, Clock::now());
            max_prefill_block_ms_ = std::max(max_prefill_block_ms_, block_ms);
            handle_outcome(prefill_slot, out);
            if (out.token_emitted)
                maybe_window(1, 0);
        }
        bool idle = false;
        {
            std::lock_guard lock(wake_->mutex);
            idle = active_count_locked() == 0 && queue.empty();
        }
        if (idle)
            flush_window();
    }

    void loop() {
        try {
            for (;;) {
                {
                    std::lock_guard lock(wake_->mutex);
                    if (stopping_ && active_count_locked() == 0 && queue.empty())
                        break;
                }
                run_round();
                bool stopping = false;
                unsigned active_count = 0;
                {
                    std::lock_guard lock(wake_->mutex);
                    stopping = stopping_;
                    active_count = active_count_locked();
                }
                if (stopping && active_count == 0)
                    break;
            }
            drain_waiting_cancelled();
            cancel_active_requests();
            flush_window();
        } catch (const PendingWork &error) {
            minfer::cli::log_error("{}", error.what());
            std::_Exit(3);
        } catch (const std::exception &error) {
            minfer::cli::log_error("Serve worker failed: {}", error.what());
            fail_all(error.what());
        }
    }

public:
    Service(engine::GenerationPool &pool, uint64_t context, unsigned parallel)
        : pool(pool), context_(context), parallel_(parallel) {
        if (const char *setting = std::getenv("MINFER_LOG_DECODE_EVERY")) {
            unsigned value{};
            const auto end = setting + std::strlen(setting);
            const auto parsed = std::from_chars(setting, end, value);
            if (parsed.ec == std::errc{} && parsed.ptr == end)
                decode_every_ = value;
        }
        worker = std::thread([this] { loop(); });
    }

    ~Service() {
        stop();
        if (worker.joinable())
            worker.join();
    }

    void set_fatal_handler(std::function<void()> handler) {
        std::lock_guard lock(wake_->mutex);
        on_fatal_ = std::move(handler);
    }

    void stop() {
        {
            std::lock_guard lock(wake_->mutex);
            stopping_ = true;
            for (unsigned slot = 0; slot < parallel_; ++slot)
                if (active_[slot].request)
                    active_[slot].request->cancelled.store(true, std::memory_order_relaxed);
            for (auto &request : queue)
                request->cancelled.store(true, std::memory_order_relaxed);
        }
        wake_->cv.notify_all();
    }

    bool failed() const { return failed_; }

    int id() { return next_id.fetch_add(1); }

    bool submit(std::shared_ptr<Request> request) {
        request->wake = wake_;
        request->enqueued_at = Clock::now();
        std::vector<std::shared_ptr<Request>> canceled;
        bool accepted = false;
        {
            std::lock_guard lock(wake_->mutex);
            if (stopping_)
                return false;
            if (queue.size() >= max_queued_requests) {
                for (auto it = queue.begin(); it != queue.end();) {
                    if ((*it)->cancelled.load(std::memory_order_relaxed)) {
                        canceled.push_back(std::move(*it));
                        it = queue.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (queue.size() < max_queued_requests) {
                queue.push_back(std::move(request));
                accepted = true;
            }
        }
        wake_->cv.notify_all();
        for (const auto &old : canceled)
            finish_waiting_cancelled(old);
        return accepted;
    }
};

json error_body(const std::string &message, const std::string &type = "invalid_request_error",
                const std::string &code = "") {
    json error = {{"message", message}, {"type", type}};
    if (!code.empty())
        error["code"] = code;
    return {{"error", std::move(error)}};
}

void send_error(httplib::Response &res, int status, const std::string &message,
                const std::string &type = "invalid_request_error", const std::string &code = "") {
    if (status >= 400 && status < 500) {
        const char *reason = "Bad Request";
        if (status == 404)
            reason = "Not Found";
        else if (status == 413)
            reason = "Content Too Large";
        else if (status == 429)
            reason = "Too Many Requests";
        minfer::cli::log_warn("Request {} {}: {}", status, reason, message);
    }
    res.status = status;
    res.set_content(dump_json(error_body(message, type, code)), "application/json");
}

bool json_integer(const json &value, int64_t &out) {
    if (value.is_number_unsigned()) {
        const auto v = value.get<uint64_t>();
        if (v > uint64_t(std::numeric_limits<int64_t>::max()))
            return false;
        out = int64_t(v);
        return true;
    }
    if (!value.is_number_integer())
        return false;
    out = value.get<int64_t>();
    return true;
}

std::string parse_reasoning_effort(const json &body) {
    if (!body.contains("reasoning_effort") || body["reasoning_effort"].is_null())
        return "off";
    const auto &value = body["reasoning_effort"];
    if (!value.is_string())
        throw std::invalid_argument("reasoning_effort must be a string");
    const auto effort = value.get<std::string>();
    if (effort == "off" || effort == "none")
        return "off";
    if (effort == "minimal" || effort == "low")
        return "low";
    if (effort == "medium" || effort == "high")
        return "high";
    if (effort == "xhigh" || effort == "max")
        return "xhigh";
    throw std::invalid_argument("unsupported reasoning_effort");
}

void parse_model(const json &body, const std::string &alias, const std::string &model_name) {
    if (!body.contains("model") || !body["model"].is_string())
        throw std::invalid_argument("model must be a string");
    const auto model = body["model"].get<std::string>();
    if (model.empty())
        throw std::invalid_argument("model must not be empty");
    if (model == alias || (!model_name.empty() && model == model_name))
        return;
    if (model_name.empty() || model_name == alias)
        throw std::invalid_argument("unknown model; expected " + alias);
    throw std::invalid_argument("unknown model; expected " + alias + " or " + model_name);
}

bool parse_stream(const json &body) {
    if (!body.contains("stream") || body["stream"].is_null())
        return false;
    if (!body["stream"].is_boolean())
        throw std::invalid_argument("stream must be a boolean");
    return body["stream"].get<bool>();
}

std::optional<long long> parse_limit(const json &body, const char *key) {
    if (!body.contains(key) || body[key].is_null())
        return std::nullopt;
    int64_t value{};
    if (!json_integer(body[key], value) || value < 1)
        throw std::invalid_argument(std::string(key) + " must be a positive integer");
    return value;
}

std::vector<Message> parse_messages(const json &body) {
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty())
        throw std::invalid_argument("messages must be a non-empty array");
    std::vector<Message> messages;
    messages.reserve(body["messages"].size());
    for (const auto &item : body["messages"]) {
        if (!item.is_object())
            throw std::invalid_argument("each message must be an object");
        if (!item.contains("role") || !item["role"].is_string())
            throw std::invalid_argument("message role must be a string");
        const bool call_only = item["role"] == "assistant" && item.contains("tool_calls") &&
            item["tool_calls"].is_array() && !item["tool_calls"].empty() &&
            (!item.contains("content") || item["content"].is_null());
        if (!call_only && (!item.contains("content") || !item["content"].is_string()))
            throw std::invalid_argument("message content must be a string (multimodal content is not supported)");
        auto role = item["role"].get<std::string>();
        if (role == "system" || role == "developer" || role == "user" || role == "assistant" || role == "tool") {
            if (role == "developer")
                role = "system";
        } else {
            throw std::invalid_argument("unsupported message role");
        }
        std::string reasoning;
        if (item.contains("reasoning_content") && !item["reasoning_content"].is_null()) {
            if (!item["reasoning_content"].is_string())
                throw std::invalid_argument("message reasoning_content must be a string");
            reasoning = item["reasoning_content"].get<std::string>();
        } else if (item.contains("reasoning") && !item["reasoning"].is_null()) {
            if (!item["reasoning"].is_string())
                throw std::invalid_argument("message reasoning must be a string");
            reasoning = item["reasoning"].get<std::string>();
        }
        messages.push_back(
            {std::move(role), call_only ? std::string{} : item["content"].get<std::string>(), std::move(reasoning)});
    }
    tools::history(body["messages"], messages);
    return messages;
}

json stream_chunk(int id, const std::string &alias, int64_t created, json delta, json finish) {
    return {{"id", "chatcmpl-" + std::to_string(id)},
            {"object", "chat.completion.chunk"},
            {"created", created},
            {"model", alias},
            {"choices", json::array({{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish)}}})}};
}

bool stream_response(const std::shared_ptr<Request> &request, const std::string &alias,
                     int64_t created, httplib::DataSink &sink) {
    auto write = [&](std::string_view text) {
        return sink.write(text.data(), text.size());
    };
    auto event = [&](const json &value) {
        const std::string text = "data: " + dump_json(value) + "\n\n";
        return write(text);
    };
    if (!event(stream_chunk(request->id, alias, created,
                            json{{"role", "assistant"}, {"content", ""}}, nullptr))) {
        request->cancel();
        sink.done();
        return false;
    }
    auto last_write = Clock::now();
    for (;;) {
        Request::Chunk chunk;
        bool has_chunk = false;
        bool finished = false;
        bool failed = false;
        std::string error;
        std::string final_suffix;
        Generation result;
        {
            std::unique_lock lock(request->mutex);
            request->cv.wait_for(lock, disconnect_interval, [&] {
                return !request->chunks.empty() || request->finished;
            });
            if (!request->chunks.empty()) {
                chunk = std::move(request->chunks.front());
                request->chunks.pop_front();
                request->chunk_bytes = request->chunk_bytes >= chunk.text.size()
                    ? request->chunk_bytes - chunk.text.size() : 0;
                if (!request->has_visible_token && !chunk.text.empty()) {
                    request->has_visible_token = true;
                    request->first_visible_at = Clock::now();
                }
                has_chunk = true;
            } else if (request->finished) {
                finished = true;
                failed = request->failed;
                error = request->error;
                final_suffix = request->final_suffix;
                result = request->result;
            } else {
                lock.unlock();
                if (!sink.is_writable()) {
                    request->cancel();
                    sink.done();
                    return false;
                }
                const auto now = Clock::now();
                if (now - last_write >= ping_interval) {
                    if (!write(": keep-alive\n\n")) {
                        request->cancel();
                        sink.done();
                        return false;
                    }
                    last_write = now;
                }
                continue;
            }
        }
        if (has_chunk) {
            json delta = chunk.reasoning ? json{{"reasoning_content", chunk.text}}
                                         : json{{"content", chunk.text}};
            if (!event(stream_chunk(request->id, alias, created, std::move(delta), nullptr))) {
                request->cancel();
                sink.done();
                return false;
            }
            last_write = Clock::now();
            continue;
        }
        if (!finished)
            continue;
        if (failed) {
            event(error_body(error, "server_error", "500"));
            write("data: [DONE]\n\n");
            sink.done();
            return true;
        }
        if (result.finish == Generation::Finish::cancelled) {
            sink.done();
            return false;
        }
        if (!final_suffix.empty()) {
            size_t offset = 0;
            while (offset < final_suffix.size()) {
                const size_t remaining = final_suffix.size() - offset;
                size_t take = std::min<size_t>(16384, remaining);
                const size_t safe = utf8_complete_prefix(
                    std::string_view(final_suffix).substr(offset, take));
                if (safe && safe < take)
                    take = safe;
                else if (safe)
                    take = safe;
                if (!take)
                    take = std::min<size_t>(16384, remaining);
                if (!event(stream_chunk(request->id, alias, created,
                                        json{{"content", final_suffix.substr(offset, take)}}, nullptr))) {
                    request->cancel();
                    sink.done();
                    return false;
                }
                offset += take;
                last_write = Clock::now();
            }
        }
        const int64_t prompt = static_cast<int64_t>(result.prompt_tokens);
        const int64_t generated = static_cast<int64_t>(result.generated_tokens);
        auto calls = request->tools.calls;
        if (!calls.empty()) {
            for (size_t i = 0; i < calls.size(); ++i)
                calls[i]["index"] = i;
            if (!event(stream_chunk(request->id, alias, created, json{{"tool_calls", calls}}, nullptr))) {
                request->cancel();
                sink.done();
                return false;
            }
        }
        json final = stream_chunk(request->id, alias, created, json::object(),
                                  calls.empty() ? finish_reason(result.finish) : "tool_calls");
        final["usage"] = {{"prompt_tokens", prompt},
                          {"completion_tokens", generated},
                          {"total_tokens", prompt + generated}};
        event(final);
        write("data: [DONE]\n\n");
        sink.done();
        return true;
    }
}
} // namespace

int run(Model &model, const Options &options) {
    httplib::Server http;
    http.new_task_queue = [] { return new httplib::ThreadPool(32, 64); };
    engine::GenerationPool pool(model);
    Service service(pool, options.context, options.parallel);
    service.set_fatal_handler([&] { http.stop(); });
    const int64_t model_created = now_seconds();
    const std::string model_name = model.name();

    http.set_payload_max_length(body_limit);
    http.set_exception_handler([&](const httplib::Request &request, httplib::Response &res,
                                   std::exception_ptr error) {
        std::string message = "internal error";
        try {
            if (error)
                std::rethrow_exception(error);
        } catch (const std::exception &e) {
            message = e.what();
        } catch (...) {
        }
        minfer::cli::log_error("{} {}: {}", request.method, request.path, message);
        send_error(res, 500, message, "server_error", "500");
    });

    http.Get("/health", [](const httplib::Request &, httplib::Response &res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });

    http.Get("/v1/models", [&](const httplib::Request &, httplib::Response &res) {
        json item = {{"id", options.alias}, {"object", "model"}, {"created", model_created},
                     {"owned_by", "minfer"}};
        res.set_content(dump_json(json{{"object", "list"}, {"data", json::array({item})}}),
                        "application/json");
    });

    http.Post("/v1/chat/completions", [&](const httplib::Request &request, httplib::Response &res) {
        const int64_t created = now_seconds();
        if (!request.has_header("Content-Length")) {
            send_error(res, 400, "Content-Length is required");
            return;
        }
        json body;
        try {
            body = json::parse(request.body);
        } catch (const json::parse_error &error) {
            const size_t offset =
                std::min(error.byte > 0 ? error.byte - 1 : size_t(0), request.body.size());
            size_t line = 1;
            size_t column = 1;
            for (size_t i = 0; i < offset; ++i) {
                if (request.body[i] == '\n') {
                    ++line;
                    column = 1;
                } else {
                    ++column;
                }
            }
            send_error(res, 400, "invalid JSON at line " + std::to_string(line) +
                                     ", column " + std::to_string(column));
            return;
        } catch (const std::exception &) {
            send_error(res, 400, "invalid JSON");
            return;
        }
        if (!body.is_object()) {
            send_error(res, 400, "request body must be a JSON object");
            return;
        }
        if (body.contains("stop") && !body["stop"].is_null()) {
            send_error(res, 400, "parameter stop is not supported");
            return;
        }

        try {
            parse_model(body, options.alias, model_name);
            const auto stream = parse_stream(body);
            const auto max_completion = parse_limit(body, "max_completion_tokens");
            const auto max_prompt = parse_limit(body, "max_tokens");
            const auto requested = max_completion ? max_completion : max_prompt;
            const auto messages = parse_messages(body);
            const auto effort = parse_reasoning_effort(body);
            tools::Turn turn;
            auto signatures = turn.configure(body);
            if (!signatures.empty()) {
                const auto open = model.special_token("<tool_call>");
                const auto close = model.special_token("</tool_call>");
                if (!open || !close)
                    throw std::invalid_argument("model does not support tool calls");
                turn.open = *open;
                turn.close = *close;
            }
            auto tokens = model.tokenize_chat(messages, effort, signatures);
            if (tokens.empty()) {
                send_error(res, 400, "messages produced an empty prompt");
                return;
            }
            const uint64_t prompt_tokens = tokens.size();
            if (prompt_tokens > options.context) {
                send_error(res, 400,
                           "prompt is too long: " + std::to_string(prompt_tokens) +
                               " tokens > " + std::to_string(options.context) + " maximum",
                           "invalid_request_error", "context_length_exceeded");
                return;
            }
            const uint64_t available = options.context - prompt_tokens + 1;
            uint64_t max_tokens = requested ? uint64_t(*requested)
                                            : std::min<uint64_t>(default_max_tokens, available);
            if (requested && max_tokens > available) {
                send_error(res, 400,
                           "max_tokens " + std::to_string(max_tokens) + " exceeds remaining context " +
                               std::to_string(available),
                           "invalid_request_error", "context_length_exceeded");
                return;
            }
            if (!max_tokens)
                throw std::invalid_argument("max_tokens must be a positive integer");
            if (max_tokens > std::numeric_limits<unsigned>::max())
                throw std::invalid_argument("max_tokens is too large");

            const auto think_end = model.special_token("</think>");
            if (effort != "off" && !think_end)
                throw std::runtime_error("model vocabulary is missing </think> token");

            auto req = std::make_shared<Request>();
            req->id = service.id();
            req->tools = std::move(turn);
            req->tokens = std::move(tokens);
            req->max_tokens = static_cast<unsigned>(max_tokens);
            req->stream = stream;
            req->reasoning_mode = effort != "off";
            req->in_reasoning = req->reasoning_mode;
            req->think_end = think_end.value_or(std::numeric_limits<uint32_t>::max());
            req->tools.thinking = req->in_reasoning;
            req->tools.think_end = req->think_end;
            if (!service.submit(req)) {
                send_error(res, 429, "request queue is full", "rate_limit_error", "queue_full");
                return;
            }
            minfer::cli::log_debug(
                "#req={} queued: #stream={} #prompt_tokens={} #max_tokens={}", req->id, stream,
                req->tokens.size(), req->max_tokens);

            if (stream) {
                res.set_header("Cache-Control", "no-cache");
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [req, alias = options.alias, created](size_t, httplib::DataSink &sink) {
                        return stream_response(req, alias, created, sink);
                    },
                    [req](bool success) {
                        if (!success)
                            req->cancel();
                    });
                return;
            }

            std::unique_lock lock(req->mutex);
            while (!req->finished) {
                if (req->cv.wait_for(lock, disconnect_interval, [&] { return req->finished; }))
                    break;
                lock.unlock();
                const bool closed = request.is_connection_closed();
                if (closed)
                    req->cancel();
                lock.lock();
                if (closed && !req->finished) {
                    lock.unlock();
                    return;
                }
            }
            const bool failed = req->failed;
            const std::string error = req->error;
            const auto result = req->result;
            const std::string content = req->content;
            const std::string reasoning = req->reasoning;
            lock.unlock();
            if (failed) {
                send_error(res, 500, error, "server_error", "500");
                return;
            }
            if (result.finish == Generation::Finish::cancelled) {
                send_error(res, 500, "generation cancelled", "server_error", "500");
                return;
            }
            const int64_t prompt = static_cast<int64_t>(result.prompt_tokens);
            const int64_t generated = static_cast<int64_t>(result.generated_tokens);
            json message = {{"role", "assistant"},
                            {"content", content},
                            {"reasoning_content", reasoning}};
            const auto &calls = req->tools.calls;
            if (!calls.empty()) {
                message["tool_calls"] = calls;
                if (content.empty())
                    message["content"] = nullptr;
            }
            json choice = {{"index", 0}, {"message", std::move(message)},
                           {"finish_reason", calls.empty() ? finish_reason(result.finish) : "tool_calls"}};
            json response = {{"id", "chatcmpl-" + std::to_string(req->id)},
                             {"object", "chat.completion"},
                             {"created", created},
                             {"model", options.alias},
                             {"choices", json::array({std::move(choice)})},
                             {"usage", {{"prompt_tokens", prompt},
                                        {"completion_tokens", generated},
                                        {"total_tokens", prompt + generated}}}};
            res.set_content(dump_json(response), "application/json");
        } catch (const std::invalid_argument &error) {
            send_error(res, 400, error.what());
        } catch (const std::exception &error) {
            send_error(res, 500, error.what(), "server_error", "500");
        }
    });

    http.set_error_handler([](const httplib::Request &, httplib::Response &res) {
        if (res.status >= 400 && res.body.empty()) {
            const std::string message = res.status == 404 ? "not found"
                                                          : (res.status == 413
                                                                 ? "request body too large"
                                                                 : "request failed");
            res.set_content(dump_json(error_body(message, "invalid_request_error",
                                                 std::to_string(res.status))),
                            "application/json");
        }
    });

    int signal_fds[2] = {-1, -1};
    std::thread signal_thread;
    if (::pipe(signal_fds) == 0) {
        for (int fd : signal_fds)
            (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
        (void)::fcntl(signal_fds[1], F_SETFL, O_NONBLOCK);
        shutdown_signal_fd = signal_fds[1];
        struct sigaction action{};
        action.sa_handler = handle_shutdown_signal;
        sigemptyset(&action.sa_mask);
        ::sigaction(SIGINT, &action, nullptr);
        ::sigaction(SIGTERM, &action, nullptr);
        signal_thread = std::thread([&, read_fd = signal_fds[0]] {
            char byte{};
            for (;;) {
                const ssize_t n = ::read(read_fd, &byte, 1);
                if (n < 0 && errno == EINTR)
                    continue;
                break;
            }
            if (!shutdown_signal_received)
                return;
            minfer::cli::log_info("shutting down");
            service.stop();
            http.stop();
        });
    } else {
        const int error = errno;
        minfer::cli::log_warn("cannot create shutdown signal pipe: {}", std::strerror(error));
    }

    const char *batch_env = std::getenv("MINFER_SERVE_BATCH");
    std::string batch_mode;
    if (pool.batching_enabled())
        batch_mode = "multi";
    else if (batch_env && std::string_view(batch_env) == "0")
        batch_mode = "line(MINFER_SERVE_BATCH=0)";
    else
        batch_mode = "line(model fallback: no stable gain)";
    minfer::cli::log_info(
        "serve config: parallel={} context={} batch={} batch_decode={} "
        "prefix_slots_per_slot={} prefix_checkpoints_total={}",
        options.parallel, options.context, options.batch, batch_mode, options.prefix_slots,
        uint64_t(options.prefix_slots) * options.parallel);
    minfer::cli::log_info("minfer serve listening on http://{}:{}", options.host, options.port);
    const bool listened = http.listen(options.host, options.port);

    shutdown_signal_fd = -1;
    if (signal_fds[1] >= 0) {
        (void)::close(signal_fds[1]);
        signal_fds[1] = -1;
    }
    if (signal_thread.joinable())
        signal_thread.join();
    if (signal_fds[0] >= 0)
        (void)::close(signal_fds[0]);

    if (!listened && !shutdown_signal_received) {
        minfer::cli::log_error("cannot listen on {}:{}", options.host, options.port);
        return 1;
    }
    minfer::cli::log_info("minfer serve stopped");
    return service.failed() ? 1 : 0;
}

} // namespace minfer::server
