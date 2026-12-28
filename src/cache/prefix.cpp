#include "cache/prefix.hpp"
#include "runtime/device.hpp"
#include <algorithm>
#include <tuple>

namespace minfer::engine {

namespace {
std::vector<size_t> make_cuts(std::span<const uint32_t> prompt, size_t batch, bool messages,
                              uint32_t boundary, size_t last, size_t &head) {
    std::vector<size_t> cuts;
    size_t pos = 0;
    while (pos < last) {
        const size_t end = std::min(last, pos + batch);
        if (messages) {
            ++pos;
            while (pos < end && prompt[pos] != boundary)
                ++pos;
            if (!head && pos < prompt.size() && prompt[pos] == boundary)
                head = pos;
        } else {
            pos = end;
        }
        cuts.push_back(pos);
    }
    return cuts;
}
} // namespace

PrefixCache::PrefixCache(unsigned count, size_t pinned_bytes, uint32_t message_start,
                         bool split_messages)
    : slots(count), boundary(message_start), messages(split_messages) {
    if (!count || !pinned_bytes || pinned_bytes % count)
        throw std::invalid_argument("invalid prefix cache budget");
    bytes = pinned_bytes / count;
    core::check(hipHostMalloc(&storage, pinned_bytes, hipHostMallocPortable), 0,
                "allocate prefix checkpoints");
}

PrefixCache::~PrefixCache() {
    if (storage)
        (void)hipHostFree(storage);
}

std::span<char> PrefixCache::history(const Slot &slot) {
    return {storage + (&slot - slots.data()) * bytes, bytes};
}

void PrefixCache::clear() {
    keys.clear();
    std::fill(slots.begin(), slots.end(), Slot{});
}

size_t PrefixCache::match(std::span<const uint32_t> prompt, size_t batch,
                          const std::function<bool(size_t, size_t)> &can_split,
                          uint32_t *next_greedy) const {
    const size_t common = size_t(std::ranges::mismatch(prompt, keys).in1 - prompt.begin());
    const size_t last = messages ? prompt.size() - 1 : prompt.size();
    size_t head = 0;
    const auto cuts = make_cuts(prompt, batch, messages, boundary, last, head);
    auto compatible = [&](size_t pos) {
        if (messages)
            return std::ranges::binary_search(cuts, pos);
        const auto offset = pos % batch;
        const auto start = pos - offset;
        return !offset || pos == last || can_split(offset, std::min(batch, last - start));
    };
    const Slot *hit = nullptr;
    for (const auto &s : slots) {
        if (s.position && s.position <= common && compatible(s.position) &&
            (!hit || s.position > hit->position))
            hit = &s;
    }
    if (next_greedy)
        *next_greedy = hit ? hit->next_greedy : 0;
    return hit ? hit->position : 0;
}

size_t PrefixCache::reserve_anchor(size_t last, size_t batch, size_t restored) {
    if (messages || slots.size() < 4 || last / batch < 8)
        return 0;

    // Keep an existing anchor across turns. All slots after the restore
    // point have already been invalidated.
    const auto anchor = std::ranges::find(slots, true, &Slot::early);
    if (anchor != slots.end())
        return anchor->position;

    const size_t target = (last / batch / 2) * batch;
    if (target > restored)
        return target; // A natural cut in the upcoming prefill.

    // Crossing the length threshold can turn a former tail slot into the
    // anchor. Never replay skipped rows to create a missing checkpoint.
    const auto saved = std::ranges::find(slots, target, &Slot::position);
    if (saved == slots.end())
        return 0;
    saved->early = true;
    return target;
}

PrefixCache::Slot &PrefixCache::victim(size_t head, size_t anchor) {
    // Value a checkpoint by avoided recomputation discounted by age.
    // Protect the shared message or batch start and the long-document anchor.
    auto priority = [&](const Slot &s) {
        const double value = double(s.position) / double(clock - s.used + 1);
        const bool keep = s.position == head || s.position == anchor;
        return std::tuple{s.position != 0, keep, value};
    };
    return *std::ranges::min_element(slots, {}, priority);
}

void PrefillCursor::begin(Session &session, PrefixCache *cache, std::span<const uint32_t> prompt,
                          size_t batch, const Split &can_split) {
    if (prompt.empty() || !batch)
        throw std::logic_error("inconsistent prefix session");
    session_ = &session;
    cache_ = cache;
    prompt_ = prompt;
    batch_ = batch;
    started_ = true;
    finished_ = false;
    hit_ = false;
    pos_ = 0;
    head_ = 0;
    anchor_ = 0;
    cut_index_ = 0;
    token_ = 0;
    cuts_.clear();
    messages_ = cache ? cache->messages : false;
    if (cache) {
        if (cache->bytes != session.checkpoint_bytes() ||
            cache->keys.size() != session.position())
            throw std::logic_error("inconsistent prefix session");
        common_ = size_t(std::ranges::mismatch(prompt, cache->keys).in1 - prompt.begin());
        last_ = messages_ ? prompt.size() - 1 : prompt.size();
        cuts_ = make_cuts(prompt, batch, messages_, cache->boundary, last_, head_);
        auto compatible = [&](size_t p) {
            if (messages_)
                return std::ranges::binary_search(cuts_, p);
            const auto offset = p % batch;
            const auto start = p - offset;
            return !offset || p == last_ || can_split(offset, std::min(batch, last_ - start));
        };
        PrefixCache::Slot *hit = nullptr;
        for (auto &s : cache->slots) {
            if (s.position && s.position <= common_ && compatible(s.position) &&
                (!hit || s.position > hit->position))
                hit = &s;
        }
        pos_ = hit ? hit->position : 0;
        // Reserve one extra checkpoint near the end of a long partial batch.
        const size_t tail = last_ % batch;
        if (!messages_ && cache->slots.size() >= 3 && tail && pos_ < last_) {
            const size_t start = last_ - tail;
            const size_t offset = pos_ > start ? pos_ - start : 0;
            if (offset)
                head_ = start;
            if (tail - offset >= 256) {
                const size_t prefix = (tail - 64) / 128 * 128;
                if (can_split(prefix, tail) && (!offset || can_split(offset, prefix))) {
                    cuts_.insert(cuts_.end() - 1, start + prefix);
                    head_ = start;
                }
            }
        }
        if (hit) {
            hit_ = true;
            session.resume(cache->history(*hit), prompt.first(pos_));
            hit->used = ++cache->clock;
            token_ = hit->next_greedy;
        } else {
            session.resume({}, {});
            token_ = 0;
        }
        for (auto &s : cache->slots)
            if (s.position > pos_)
                s = {};
        stats_ = {common_, pos_, prompt.size() - pos_, cache->bytes * cache->slots.size()};
        cache->keys.assign(prompt.begin(), prompt.begin() + pos_);
        anchor_ = cache->reserve_anchor(last_, batch, pos_);
    } else {
        common_ = 0;
        last_ = prompt.size();
        for (size_t p = 0; p < prompt.size();) {
            p = std::min(prompt.size(), p + batch);
            cuts_.push_back(p);
        }
        session.resume({}, {});
        stats_ = {0, 0, prompt.size(), 0};
        token_ = 0;
    }
    if (pos_ == prompt_.size())
        finished_ = true;
}

bool PrefillCursor::next(Chunk &out) {
    if (done())
        return false;
    while (cut_index_ < cuts_.size() && cuts_[cut_index_] <= pos_)
        ++cut_index_;
    size_t end = 0;
    size_t cut = SIZE_MAX;
    bool report = true;
    if (cut_index_ < cuts_.size()) {
        end = cuts_[cut_index_];
        cut = cut_index_;
        report = true;
    } else if (pos_ < prompt_.size()) {
        end = prompt_.size();
        report = cache_ ? false : true;
    } else {
        return false;
    }
    if (end <= pos_)
        return false;
    out.tokens = prompt_.subspan(pos_, end - pos_);
    out.offset = cache_ ? (messages_ ? 0u : unsigned(pos_ % batch_)) : 0u;
    out.end = end;
    out.cut_index = cut;
    out.reports_progress = report;
    return true;
}

void PrefillCursor::advance(const Chunk &chunk, uint32_t raw_token) {
    pos_ = chunk.end;
    token_ = raw_token;
    if (cache_) {
        cache_->keys.insert(cache_->keys.end(), chunk.tokens.begin(), chunk.tokens.end());
    }
    if (pos_ == prompt_.size())
        finished_ = true;
}

void PrefillCursor::publish(const Chunk &chunk) {
    if (!cache_ || chunk.cut_index == SIZE_MAX)
        return;
    const size_t end = chunk.end;
    const size_t i = chunk.cut_index;
    const size_t available = cache_->slots.size() - (anchor_ && anchor_ < end ? 1 : 0);
    if (end != head_ && end != anchor_ && cuts_.size() - i > available)
        return;
    auto &s = cache_->victim(head_, anchor_);
    s = {};
    session_->save_history(cache_->history(s));
    s = {pos_, ++cache_->clock, token_, end == anchor_};
}

uint32_t PrefixCache::prefill_greedy(Session &session, std::span<const uint32_t> prompt,
                                     size_t batch, const Append &append, const Split &can_split,
                                     PrefixStats &stats, const Progress &progress, bool *cancelled) {
    PrefillCursor cursor;
    cursor.begin(session, this, prompt, batch, can_split);
    bool reported = false;
    PrefillCursor::Chunk chunk;
    while (cursor.next(chunk)) {
        const uint32_t token = append(chunk.tokens, chunk.offset);
        cursor.advance(chunk, token);
        if (chunk.reports_progress) {
            reported = true;
            if (progress && !progress(cursor.position(), cursor.stats())) {
                if (cancelled)
                    *cancelled = true;
                return 0;
            }
        }
        cursor.publish(chunk);
    }
    if (!reported && progress && !progress(cursor.position(), cursor.stats())) {
        if (cancelled)
            *cancelled = true;
        return 0;
    }
    stats = cursor.stats();
    return cursor.token();
}

} // namespace minfer::engine
