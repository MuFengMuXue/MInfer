#pragma once

#include "engine/session.hpp"
#include <functional>

namespace minfer::engine {

// Checkpoints and a token lineage owned by one physical execution slot. Slots
// hold recurrent history and any wrapped ring rows, and are published only
// after both ranks finish copying.
class PrefixCache {
public:
    struct Slot {
        size_t position{};
        uint64_t used{};
        // Prediction after this position, before feeding it back to KV.
        uint32_t next_greedy{};
        // Protected early anchor for long raw-batch documents.
        bool early{};
    };

private:
    std::vector<Slot> slots;
    std::vector<uint32_t> keys;
    char *storage{};
    size_t bytes{};
    uint64_t clock{};
    uint32_t boundary;
    bool messages;

    std::span<char> history(const Slot &slot);
    size_t reserve_anchor(size_t last, size_t batch, size_t restored);
    Slot &victim(size_t head, size_t anchor);
    void reset_cursor(size_t pos);

public:
    PrefixCache(unsigned count, size_t pinned_bytes, uint32_t message_start,
                bool split_messages);
    ~PrefixCache();
    PrefixCache(const PrefixCache &) = delete;
    PrefixCache &operator=(const PrefixCache &) = delete;

    unsigned slot_count() const { return unsigned(slots.size()); }
    size_t bytes_per_slot() const { return bytes; }
    // Read-only deepest compatible checkpoint for this lineage. Never updates
    // LRU state, keys or device state.
    size_t match(std::span<const uint32_t> prompt, size_t batch,
                 const std::function<bool(size_t, size_t)> &can_split,
                 uint32_t *next_greedy = nullptr) const;

    // The model certifies that a split preserves its numerical path. Append
    // receives the offset within the original batch, zero in message mode.
    using Split = std::function<bool(size_t prefix, size_t total)>;
    using Append = std::function<uint32_t(std::span<const uint32_t>, unsigned offset)>;
    using Progress = std::function<bool(size_t processed, const PrefixStats &stats)>;
    uint32_t prefill_greedy(Session &session, std::span<const uint32_t> prompt, size_t batch,
                            const Append &append, const Split &can_split, PrefixStats &stats,
                            const Progress &progress = {}, bool *cancelled = nullptr);
    // Only tokens actually fed back to the model belong to the resident KV.
    void decoded(uint32_t input) { keys.push_back(input); }
    void clear();

    friend class PrefillCursor;
};

// Split, resumable prefill over one physical slot. When cache is null the
// fixed-batch cold path is used with no host checkpoints.
class PrefillCursor {
public:
    struct Chunk {
        std::span<const uint32_t> tokens;
        unsigned offset{};
        size_t end{};
        size_t cut_index{SIZE_MAX};
        bool reports_progress{};
    };

private:
    Session *session_{};
    PrefixCache *cache_{};
    std::span<const uint32_t> prompt_{};
    size_t batch_{};
    bool messages_{};
    std::vector<size_t> cuts_;
    size_t pos_{};
    size_t head_{};
    size_t anchor_{};
    size_t last_{};
    size_t common_{};
    mutable size_t cut_index_{};
    uint32_t token_{};
    bool started_{};
    bool finished_{};
    bool hit_{};
    PrefixStats stats_{};

public:
    using Split = PrefixCache::Split;

    void begin(Session &session, PrefixCache *cache, std::span<const uint32_t> prompt,
               size_t batch, const Split &can_split);
    bool next(Chunk &out);
    // Advance keys/position after the append transaction has committed.
    void advance(const Chunk &chunk, uint32_t raw_token);
    // Publish a checkpoint after progress/cancellation checks at the chunk boundary.
    void publish(const Chunk &chunk);

    bool done() const { return finished_ || pos_ == prompt_.size(); }
    bool started() const { return started_; }
    size_t position() const { return pos_; }
    uint32_t token() const { return token_; }
    const PrefixStats &stats() const { return stats_; }
    PrefixStats &stats() { return stats_; }
    bool empty_prompt() const { return prompt_.empty(); }
};

} // namespace minfer::engine
