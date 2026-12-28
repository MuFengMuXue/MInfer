#pragma once

#include "comm/exchange.hpp"
#include "comm/mailbox.hpp"

namespace minfer::core {

enum class PrefillExchange { sync, slots, direct };
PrefillExchange prefill_exchange();

// Both streams outlive the pair. Each producer, exchange and subsequent
// consumer must be enqueued on the same stream for its rank.
class Pair {
    Link mode;
    unsigned capacity, decode_width;
    DecodePort decode[2]{};
    bool poisoned = false;
    void setup_decode();
    PrefillExchange prefill;
    ExchangePort slots[2][2]{};
    // Direct double-slot only: dedicated streams/events for the async dense
    // send. Ownership stays with each rank's exchange port.
    hipStream_t comm[2]{};
    hipEvent_t async_ready[2][2]{};
    hipEvent_t async_sent[2][2]{};
    bool overlap_pending = false;
    unsigned overlap_slot = 0;
    unsigned overlap_words = 0;
    unsigned current = 0;
    unsigned slot_count() const { return prefill == PrefillExchange::sync ? 1 : 2; }
    bool enabled[2]{};
    void release() noexcept;
    void drain_overlap() noexcept;

public:
    Pair(Link mode, unsigned capacity, std::array<hipStream_t, 2> streams,
         unsigned decode_width = 0);
    Pair(const Pair &) = delete;
    Pair &operator=(const Pair &) = delete;
    ~Pair();
    // Capture these pointers before reduce advances to the next slot.
    float *partial(unsigned rank) const {
        return reinterpret_cast<float *>(slots[current][rank].source);
    }
    float *peer_inbox(unsigned rank) const {
        if (mode != Link::p2p || prefill != PrefillExchange::direct)
            return nullptr;
        return reinterpret_cast<float *>(slots[current][1 - rank].inbox);
    }
    size_t device_bytes() const {
        return slot_count() * 2 * size_t(capacity) * sizeof(float) +
               (decode_width && mode == Link::p2p ? decode_bytes(decode_width) : 0);
    }
    bool p2p() const { return mode == Link::p2p; }
    bool overlap_available() const {
        return mode == Link::p2p && prefill == PrefillExchange::direct && slot_count() == 2;
    }
    DecodePort decode_port(unsigned rank) const { return decode[rank]; }
    // Call only when both streams are drained.
    void check_decode() const;
    // Submit both ranks' sends for the current slot on per-rank comm streams
    // and advance current to the next slot for independent local work. The
    // caller must finish the saved slot with finish_overlap_reduce().
    void begin_overlap_send(unsigned words);
    // Wait for both local and peer async sends, then sum the saved slot into
    // each rank's local source. Leaves current on the following slot.
    void finish_overlap_reduce();
    // Error path: drain the main and comm streams before unwinding.
    void abort_overlap() noexcept;
    void reduce(unsigned words, bool decode_step = false,
                std::array<bool, 2> published = {}, bool multi_row = false,
                bool peer_bf16 = false, bool merge = true);
    // Capture/replay helper: submit one rank's decode mailbox kernel on its stream.
    void submit_decode(unsigned rank, unsigned words);
    // Safe only after both streams are drained. Keeps decode graph pointer capture stable.
    void reset_slots();
};

} // namespace minfer::core
