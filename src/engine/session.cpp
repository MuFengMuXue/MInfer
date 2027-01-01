#include "engine/session.hpp"
#include "runtime/device.hpp"
#include "models/blocks/gdn/gdn.hpp"
#include <algorithm>
#include <utility>

namespace minfer::engine {
using core::check;

Streams::Streams() {
    core::DeviceGuard guard;
    try {
        for (int rank : {0, 1}) {
            check(hipSetDevice(rank), rank, "select session device");
            check(hipStreamCreateWithFlags(&streams_[rank], hipStreamNonBlocking), rank,
                  "session stream");
        }
        created_ = true;
        guard.restore();
    } catch (...) {
        for (int rank : {0, 1}) {
            if (streams_[rank] && hipSetDevice(rank) == hipSuccess)
                (void)hipStreamDestroy(streams_[rank]);
            streams_[rank] = nullptr;
        }
        throw;
    }
}

Streams::~Streams() {
    synchronize();
    int saved = -1;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    for (int rank : {0, 1}) {
        if (!streams_[rank])
            continue;
        if (hipSetDevice(rank) == hipSuccess)
            (void)hipStreamDestroy(streams_[rank]);
        streams_[rank] = nullptr;
    }
    if (captured)
        (void)hipSetDevice(saved);
}

void Streams::synchronize() const {
    int saved = -1;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    for (int rank : {0, 1}) {
        if (streams_[rank] && hipSetDevice(rank) == hipSuccess)
            (void)hipStreamSynchronize(streams_[rank]);
    }
    if (captured)
        (void)hipSetDevice(saved);
}

Session::Session(model::SessionLayout spec)
    : layout(std::move(spec)), checkpoint(model::plan_checkpoint(layout)),
      owned_streams(std::make_unique<Streams>()), streams_(owned_streams.get()) {
    init_storage();
}

Session::Session(model::SessionLayout spec, Streams &streams)
    : layout(std::move(spec)), checkpoint(model::plan_checkpoint(layout)), streams_(&streams) {
    init_storage();
}

void Session::init_storage() {
    const auto bytes = device_bytes();
    if (!layout.capacity || !layout.vocab || layout.layers.empty() || !bytes)
        throw std::invalid_argument("empty session layout");
    core::DeviceGuard guard;
    try {
        for (int rank : {0, 1}) {
            auto &card = cards[rank];
            check(hipSetDevice(rank), rank, "select session device");
            check(hipMalloc(&card.storage, bytes), rank, "allocate session state");
            if (layout.history_bytes)
                check(hipMemsetAsync(card.storage, 0, layout.history_bytes, stream(rank)), rank,
                      "initialize session history");
        }
        guard.restore();
    } catch (...) {
        release();
        throw;
    }
}

Session::~Session() {
    release();
}

void Session::release() noexcept {
    int saved = -1;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    if (streams_)
        streams_->synchronize();
    for (int r : {0, 1}) {
        auto &card = cards[r];
        if (hipSetDevice(r) != hipSuccess)
            continue;
        if (card.snapshots)
            (void)hipFree(card.snapshots);
        card.snapshots = nullptr;
        if (card.storage)
            (void)hipFree(card.storage);
        card.storage = nullptr;
    }
    owned_streams.reset();
    streams_ = nullptr;
    if (captured)
        (void)hipSetDevice(saved);
}

Session::Prefix Session::next_prefix(std::span<const uint32_t> tokens) const {
    Prefix next{position() + unsigned(tokens.size()), {}};
    const size_t keep = std::min<size_t>(layout.recent_tokens, tokens.size());
    const auto prior = recent().last(std::min<size_t>(recent().size(), layout.recent_tokens - keep));
    next.recent.assign(prior.begin(), prior.end());
    next.recent.insert(next.recent.end(), tokens.end() - keep, tokens.end());
    return next;
}

void Session::rewind_positional(unsigned pos) {
    if (!available() || pos > position() || layout.history_bytes || layout.recent_tokens ||
        !checkpoint.rings.empty())
        throw std::logic_error("cannot rewind non-positional state");
    prefix[active].position = pos;
    phase = Phase::ready;
}

void Session::prepare_verify(unsigned width) {
    if (width < 2 || (planes && planes != width - 1))
        throw std::invalid_argument("verification width must stay fixed per session");
    planes = width - 1;
    if (!available() || !layout.history_bytes || !checkpoint.rings.empty())
        throw std::logic_error("verification requires mutable history and positional KV");
    core::DeviceGuard guard;
    for (int r : {0, 1}) {
        auto &card = cards[r];
        if (!card.snapshots) {
            check(hipSetDevice(r), r, "select verification device");
            check(hipMalloc(&card.snapshots, planes * layout.history_bytes), r, "allocate verification history");
        }
        card.captured = 0;
    }
    guard.restore();
}

ple::Snapshots Session::reserve_ple_snapshots(unsigned rank, unsigned id, unsigned rows) {
    auto &card = cards.at(rank);
    const auto &slot = layout.layers.at(id);
    if (phase != Phase::pending || !card.snapshots || !slot.ple_bytes || rows != planes + 1 ||
        slot.ple_ring > layout.history_bytes || slot.ple_bytes > layout.history_bytes - slot.ple_ring ||
        layout.history_bytes % sizeof(float))
        throw std::logic_error("invalid verification PLE snapshots");
    card.captured += planes * slot.ple_bytes;
    return {reinterpret_cast<float *>(card.snapshots + slot.ple_ring), layout.history_bytes / sizeof(float)};
}

// The batched recurrence writes every partial prefix directly on the rank
// stream. As with capture_row, graph replay restores this accounting.
gdn::Snapshots Session::reserve_gdn_snapshots(unsigned rank, unsigned id, unsigned rows) {
    auto &card = cards.at(rank);
    const auto &slot = layout.layers.at(id);
    if (phase != Phase::pending || !card.snapshots || !slot.recurrent || rows != planes + 1 ||
        slot.convolution > layout.history_bytes || slot.gdn_bytes > layout.history_bytes - slot.convolution ||
        layout.history_bytes % sizeof(float))
        throw std::logic_error("invalid verification GDN snapshots");
    card.captured += planes * slot.gdn_bytes;
    return {{reinterpret_cast<float *>(card.snapshots + slot.convolution),
             reinterpret_cast<float *>(card.snapshots + slot.recurrence)},
            layout.history_bytes / sizeof(float)};
}

// Called on the layer's rank stream before the next row mutates its history.
// PLE and GDN can share a layer but update their histories at different points.
void Session::capture_row(unsigned rank, unsigned id, bool ple, unsigned row) {
    auto &card = cards.at(rank);
    const auto &slot = layout.layers.at(id);
    const size_t offset = ple ? slot.ple_ring : slot.convolution;
    const size_t bytes = ple ? slot.ple_bytes : slot.gdn_bytes;
    if (phase != Phase::pending || !card.snapshots || row >= planes || !bytes || offset > layout.history_bytes ||
        bytes > layout.history_bytes - offset)
        throw std::logic_error("invalid verification history range");
    check(hipMemcpyAsync(card.snapshots + row * layout.history_bytes + offset, card.storage + offset, bytes,
                         hipMemcpyDeviceToDevice, stream(rank)), rank, "capture verification history");
    card.captured += bytes;
}

// Keep the original append backup intact so restore() can still undo this commit.
// The rejected KV and QSA tail is outside the new prefix and overwritten on reuse.
void Session::commit_prefix(std::span<const uint32_t> tokens) {
    if (phase != Phase::pending || tokens.empty() || tokens.size() > planes ||
        prefix[1 - active].position != position() + planes + 1 ||
        cards[0].captured != planes * layout.history_bytes || cards[1].captured != planes * layout.history_bytes)
        throw std::logic_error("incomplete verification history");
    auto next = next_prefix(tokens);
    core::DeviceGuard guard;
    for (int r : {0, 1}) {
        auto &card = cards[r];
        check(hipSetDevice(r), r, "select verification device");
        check(hipMemcpyAsync(card.storage, card.snapshots + (tokens.size() - 1) * layout.history_bytes,
                             layout.history_bytes,
                             hipMemcpyDeviceToDevice, stream(r)), r, "restore verification history");
    }
    guard.restore();
    prefix[1 - active] = std::move(next);
    commit();
}

void Session::append(std::span<const uint32_t> tokens) {
    if (phase == Phase::failed || phase == Phase::pending)
        throw std::logic_error("session unavailable for append");
    if (tokens.empty() || tokens.size() > layout.max_append || tokens.size() > layout.capacity - position())
        throw std::invalid_argument("invalid session append length");
    for (auto token : tokens)
        if (token >= layout.vocab)
            throw std::invalid_argument("token outside session vocabulary");

    auto next = next_prefix(tokens);
    core::DeviceGuard guard;
    phase = Phase::failed;
    const auto bytes = layout.history_bytes;
    try {
        if (bytes) {
            // Keep the working history at offset 0 and back it up at offset bytes.
            // Working pointers stay fixed across steps for graph capture/replay.
            for (int r : {0, 1}) {
                const auto &card = cards[r];
                check(hipSetDevice(r), r, "select history device");
                check(hipMemcpyAsync(card.storage + bytes, card.storage, bytes,
                                     hipMemcpyDeviceToDevice, stream(r)), r, "backup session history");
            }
        }
    } catch (...) {
        abort_transfer();
        throw;
    }
    guard.restore();
    prefix[1 - active] = std::move(next);
    phase = Phase::pending;
}

LayerState Session::layer(unsigned rank, unsigned id) const {
    if (phase != Phase::pending)
        throw std::logic_error("session state requires an append");
    const auto &s = layout.layers.at(id);
    char *base = cards.at(rank).storage;
    // History is written in place in the fixed working slot; the backup slot
    // exists only for rollback in restore().
    char *history = base;
    char *kv = base + 2 * layout.history_bytes;
    char *index = kv + layout.kv_bytes;
    LayerState out;
    if (s.recurrent)
        out.gdn = {reinterpret_cast<float *>(history + s.convolution),
                   reinterpret_cast<float *>(history + s.recurrence)};
    if (s.taps)
        out.ple = {s.taps, s.dilation, reinterpret_cast<float *>(history + s.ple_ring)};
    if (s.kv_rows)
        out.kv = {layout.capacity, s.kv_rows, s.heads,
                  {reinterpret_cast<int8_t *>(kv + s.key), reinterpret_cast<uint16_t *>(kv + s.key_scales)},
                  {reinterpret_cast<int8_t *>(kv + s.value), reinterpret_cast<uint16_t *>(kv + s.value_scales)}};
    if (s.group)
        out.index = {reinterpret_cast<uint16_t *>(index + s.raw),
                     reinterpret_cast<uint16_t *>(index + s.pooled)};
    return out;
}

template <class Host, class Issue>
void Session::transfer_rank(int rank, unsigned position, Host *host, Issue &&issue) const {
    const size_t base = size_t(rank) * checkpoint.rank_bytes;
    if (layout.history_bytes)
        issue(host + base, cards[rank].storage, layout.history_bytes);
    model::for_each_ring_copy(layout, checkpoint, position, [&](const model::RingCopy &copy) {
        if (copy.bytes)
            issue(host + base + copy.host_offset, cards[rank].storage + copy.device_offset,
                  copy.bytes);
    });
}

void Session::drain() {
    // A stream error leaves device writes uncertain. Never publish that prefix.
    phase = Phase::failed;
    core::DeviceGuard guard;
    hipError_t error = hipSuccess;
    int failed = -1;
    for (int r : {0, 1}) {
        const auto select = hipSetDevice(r);
        const auto status = select == hipSuccess ? hipStreamSynchronize(stream(r)) : select;
        if (status != hipSuccess && error == hipSuccess) {
            error = status;
            failed = r;
        }
    }
    guard.restore();
    check(error, failed, "finish session append");
}

void Session::abort_transfer() noexcept {
    phase = Phase::failed;
    int saved = -1;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    for (int r : {0, 1}) {
        if (hipSetDevice(r) == hipSuccess && stream(r))
            (void)hipStreamSynchronize(stream(r));
    }
    if (captured)
        (void)hipSetDevice(saved);
}

void Session::commit() {
    if (phase != Phase::pending)
        throw std::logic_error("no pending session append");
    drain();
    active = 1 - active;
    phase = Phase::committed;
}

void Session::commit_prepared() {
    if (phase != Phase::pending)
        throw std::logic_error("no pending session append");
    active = 1 - active;
    phase = Phase::committed;
}

void Session::restore() {
    if (phase == Phase::pending) {
        drain();
    } else if (phase == Phase::committed) {
        active = 1 - active;
    } else {
        throw std::logic_error("no session state to restore");
    }
    const auto bytes = layout.history_bytes;
    if (bytes) {
        core::DeviceGuard guard;
        phase = Phase::failed;
        try {
            for (int r : {0, 1}) {
                const auto &card = cards[r];
                check(hipSetDevice(r), r, "select history device");
                check(hipMemcpyAsync(card.storage, card.storage + bytes, bytes,
                                     hipMemcpyDeviceToDevice, stream(r)), r,
                      "restore session history");
            }
            drain();
        } catch (...) {
            abort_transfer();
            throw;
        }
        guard.restore();
    }
    phase = Phase::ready;
}

size_t Session::checkpoint_bytes() const {
    return 2 * checkpoint.rank_bytes;
}

void Session::save_history(std::span<char> host) {
    if (phase != Phase::committed || host.size() != checkpoint_bytes())
        throw std::logic_error("invalid prefix checkpoint");
    const unsigned position = this->position();
    core::DeviceGuard guard;
    phase = Phase::failed;
    try {
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select checkpoint device");
            transfer_rank(r, position, host.data(), [&](char *destination, const char *source,
                                                         size_t bytes) {
                check(hipMemcpyAsync(destination, source, bytes, hipMemcpyDeviceToHost,
                                     stream(r)),
                      r, "save prefix checkpoint");
            });
        }
        drain();
    } catch (...) {
        abort_transfer();
        throw;
    }
    guard.restore();
    phase = Phase::committed;
}

void Session::resume(std::span<const char> host, std::span<const uint32_t> tokens) {
    if (phase == Phase::pending || phase == Phase::failed ||
        (tokens.empty() ? !host.empty() : host.size() != checkpoint_bytes()) ||
        tokens.size() > layout.capacity ||
        std::ranges::any_of(tokens, [&](auto id) { return id >= layout.vocab; }))
        throw std::logic_error("invalid prefix restore");
    const auto tail = tokens.last(std::min<size_t>(tokens.size(), layout.recent_tokens));
    Prefix next{unsigned(tokens.size()), {tail.begin(), tail.end()}};
    const auto bytes = layout.history_bytes;
    core::DeviceGuard guard;
    phase = Phase::failed;
    bool submitted = false;
    try {
        if (host.empty()) {
            if (bytes) {
                for (int r : {0, 1}) {
                    check(hipSetDevice(r), r, "select restore device");
                    check(hipMemsetAsync(cards[r].storage, 0, bytes, stream(r)), r,
                          "reset prefix history");
                }
                submitted = true;
            }
        } else {
            for (int r : {0, 1}) {
                check(hipSetDevice(r), r, "select restore device");
                transfer_rank(r, next.position, host.data(), [&](const char *destination,
                                                                 char *source, size_t count) {
                    check(hipMemcpyAsync(source, destination, count, hipMemcpyHostToDevice,
                                         stream(r)),
                          r, "load prefix checkpoint");
                    submitted = true;
                });
            }
        }
        if (submitted)
            drain();
    } catch (...) {
        abort_transfer();
        throw;
    }
    guard.restore();
    prefix[active] = std::move(next);
    phase = Phase::ready;
}
} // namespace minfer::engine
