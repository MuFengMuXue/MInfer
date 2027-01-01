#pragma once

#include "cache/layout.hpp"
#include "kernels/attention/attention.hpp"
#include "kernels/gdn/types.hpp"
#include "kernels/ple/types.hpp"
#include "kernels/qsa/types.hpp"
#include <array>
#include <memory>

namespace minfer::gdn { struct Snapshots; }

namespace minfer::engine {

// Pair of rank streams shared by all slots of one execution resource.
class Streams {
public:
    Streams();
    ~Streams();
    Streams(const Streams &) = delete;
    Streams &operator=(const Streams &) = delete;
    hipStream_t get(unsigned rank) const { return streams_.at(rank); }
    std::array<hipStream_t, 2> array() const { return streams_; }
    void synchronize() const;

private:
    std::array<hipStream_t, 2> streams_{};
    bool created_{};
};

struct LayerState {
    gdn::State gdn{};
    ple::History ple{};
    attention::Cache kv{};
    qsa::State index{};
};

// Single host owner. Enqueue all state updates on the corresponding rank's
// stream, writing KV and raw keys only in [position(), position() + count).
class Session {
public:
    explicit Session(model::SessionLayout layout);
    // Slots borrowing one execution stream pair keep independent device storage.
    Session(model::SessionLayout layout, Streams &streams);
    ~Session();
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;

    size_t device_bytes() const {
        return (planes + 2) * layout.history_bytes + layout.kv_bytes + layout.index_bytes;
    }
    unsigned position() const { return prefix[active].position; }
    std::span<const uint32_t> recent() const { return prefix[active].recent; }
    hipStream_t stream(unsigned rank) const { return streams_->get(rank); }

    bool available() const { return phase == Phase::ready || phase == Phase::committed; }
    // append starts a transaction. Layer pointers expire at commit or restore.
    void append(std::span<const uint32_t> tokens);
    LayerState layer(unsigned rank, unsigned id) const;
    void commit();
    // Commit a pending append after the caller has drained the shared streams.
    void commit_prepared();
    // Discard a pending append, or undo the last commit before the next append.
    void restore();

    // Checkpoints copy committed mutable history and, for true rings, the
    // effective local KV window. Positional arenas otherwise stay resident.
    size_t checkpoint_bytes() const;
    void save_history(std::span<char> host);
    void resume(std::span<const char> host, std::span<const uint32_t> tokens);

private:
    friend class HybridRunner;
    friend class Qwen4Mtp;
    void rewind_positional(unsigned pos);
    // One snapshot per possible partial commit. Captured graphs retain these addresses.
    unsigned planes{};
    void prepare_verify(unsigned width);
    ple::Snapshots reserve_ple_snapshots(unsigned rank, unsigned id, unsigned rows);
    gdn::Snapshots reserve_gdn_snapshots(unsigned rank, unsigned id, unsigned rows);
    void capture_row(unsigned rank, unsigned id, bool ple, unsigned row);
    void commit_prefix(std::span<const uint32_t> tokens);
    struct Prefix {
        unsigned position{};
        std::vector<uint32_t> recent;
    };
    struct Card {
        char *storage{};
        char *snapshots{};
        size_t captured{};
    };
    model::SessionLayout layout;
    model::CheckpointLayout checkpoint;
    std::unique_ptr<Streams> owned_streams;
    Streams *streams_{};
    std::array<Card, 2> cards{};
    std::array<Prefix, 2> prefix{};
    unsigned active{};
    enum class Phase { ready, pending, committed, failed };
    Phase phase = Phase::ready;
    Prefix next_prefix(std::span<const uint32_t> tokens) const;
    void init_storage();
    template <class Host, class Issue>
    void transfer_rank(int rank, unsigned position, Host *host, Issue &&issue) const;
    void drain();
    void abort_transfer() noexcept;
    void release() noexcept;
};

} // namespace minfer::engine
