#include "comm/pair.hpp"
#include "comm/link.hip.hpp"
#include "runtime/device.hpp"
#include "kernels/sampling/sampling.hpp"
#include <cstdlib>

namespace minfer::core {

PrefillExchange prefill_exchange() {
    const char *env = std::getenv("MINFER_PREFILL_EXCHANGE");
    const std::string_view value = env ? env : "direct";
    if (value == "sync")
        return PrefillExchange::sync;
    if (value == "slots")
        return PrefillExchange::slots;
    if (value == "direct")
        return PrefillExchange::direct;
    throw std::invalid_argument("MINFER_PREFILL_EXCHANGE must be sync, slots or direct");
}

bool decode_enabled() {
    const char *value = std::getenv("MINFER_DECODE_MAILBOX");
    if (!value)
        return true;
    if (std::string_view(value) == "0")
        return false;
    if (std::string_view(value) == "1")
        return true;
    throw std::invalid_argument("MINFER_DECODE_MAILBOX must be 0 or 1");
}

Pair::Pair(Link link, unsigned count, std::array<hipStream_t, 2> streams, unsigned width)
    : mode(link), capacity(count), decode_width(width), prefill(prefill_exchange()) {
    if (width > capacity)
        throw std::invalid_argument("decode vector exceeds pair capacity");
    if (mode == Link::automatic || !capacity)
        throw std::invalid_argument("exchange needs a resolved link and positive capacity");
    DeviceGuard guard;
    const size_t bytes = count * sizeof(float);
    try {
        for (int r : {0, 1}) {
            const bool p2p = mode == Link::p2p;
            check(hipSetDevice(r), r, "select exchange device");
            if (p2p) {
                auto status = hipDeviceEnablePeerAccess(1 - r, 0);
                if (status == hipErrorPeerAccessAlreadyEnabled)
                    (void)hipGetLastError();
                else {
                    check(status, r, "enable exchange peer");
                    enabled[r] = true;
                }
            }
            for (unsigned i = 0; i < slot_count(); ++i) {
                auto &p = slots[i][r];
                p.stream = streams[r];
                if (p2p) {
                    check(hipExtMallocWithFlags(reinterpret_cast<void **>(&p.inbox), bytes,
                                                hipDeviceMallocUncached), r, "allocate P2P inbox");
                } else {
                    check(hipHostMalloc(&p.staging, bytes, hipHostMallocPortable), r, "allocate staging");
                    check(hipMalloc(&p.inbox, bytes), r, "allocate staging inbox");
                }
                check(hipMalloc(&p.source, bytes), r, "allocate partial sum");
                check(hipEventCreateWithFlags(&p.sent, hipEventDisableTiming), r, "create send event");
                check(hipEventCreateWithFlags(&p.arrived, hipEventDisableTiming), r, "create receive event");
            }
            if (p2p && prefill == PrefillExchange::direct && slot_count() == 2) {
                check(hipStreamCreateWithFlags(&comm[r], hipStreamNonBlocking), r,
                      "create overlap send stream");
                for (unsigned i = 0; i < slot_count(); ++i) {
                    check(hipEventCreateWithFlags(&async_ready[i][r], hipEventDisableTiming), r,
                          "create overlap ready event");
                    check(hipEventCreateWithFlags(&async_sent[i][r], hipEventDisableTiming), r,
                          "create overlap sent event");
                }
            }
        }
        if (decode_width)
            setup_decode();
        guard.restore();
    } catch (...) {
        release();
        throw;
    }
}

void Pair::setup_decode() {
    constexpr unsigned flags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
    const size_t bytes = decode_bytes(decode_width);
    for (int r : {0, 1}) {
        check(hipSetDevice(r), r, "select mailbox owner");
        auto &d = decode[r];
        if (mode == Link::p2p) {
            check(hipExtMallocWithFlags(reinterpret_cast<void **>(&d.storage), bytes,
                                        hipDeviceMallocUncached), r, "allocate decode slots");
            check(hipMemsetAsync(d.storage, 0, sizeof(DecodeHeader), slots[0][r].stream),
                  r, "clear decode flags");
            check(hipStreamSynchronize(slots[0][r].stream), r, "initialize decode flags");
        } else {
            check(hipHostMalloc(&d.storage, bytes, flags), r, "pin decode slots");
            *d.storage = {};
        }
        check(hipHostMalloc(&d.failure, sizeof(unsigned), flags), r, "pin decode status");
        *d.failure = 0;
        check(hipHostGetDevicePointer(reinterpret_cast<void **>(&d.mapped_failure), d.failure, 0),
              r, "map decode status");
    }
    for (int r : {0, 1}) {
        check(hipSetDevice(r), r, "select mailbox mapping");
        auto map = [&](DecodeHeader *ptr) {
            if (mode == Link::p2p)
                return ptr;
            DecodeHeader *address{};
            check(hipHostGetDevicePointer(reinterpret_cast<void **>(&address), ptr, 0),
                  r, "map decode slots");
            return address;
        };
        decode[r].local = map(decode[r].storage);
        decode[r].remote = map(decode[1 - r].storage);
    }
}

void Pair::check_decode() const {
    if (poisoned)
        throw std::runtime_error("incomplete decode exchange submission");
    for (int r : {0, 1})
        if (decode[r].failure && *decode[r].failure)
            throw std::runtime_error("decode mailbox timeout on HIP " + std::to_string(r));
}

Pair::~Pair() {
    release();
}

void Pair::release() noexcept {
    int saved = -1;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    for (int r : {0, 1})
        if (hipSetDevice(r) == hipSuccess) {
            if (comm[r])
                (void)hipStreamSynchronize(comm[r]);
            if (slots[0][r].stream)
                (void)hipStreamSynchronize(slots[0][r].stream);
        }
    for (int r : {0, 1}) {
        if (hipSetDevice(r) != hipSuccess)
            continue;
        for (auto &slot : slots) {
            auto &p = slot[r];
            if (p.sent)
                (void)hipEventDestroy(p.sent);
            if (p.arrived)
                (void)hipEventDestroy(p.arrived);
            if (p.inbox)
                (void)hipFree(p.inbox);
            if (p.source)
                (void)hipFree(p.source);
            if (p.staging)
                (void)hipHostFree(p.staging);
        }
        for (unsigned i = 0; i < 2; ++i) {
            if (async_sent[i][r])
                (void)hipEventDestroy(async_sent[i][r]);
            if (async_ready[i][r])
                (void)hipEventDestroy(async_ready[i][r]);
        }
        if (comm[r])
            (void)hipStreamDestroy(comm[r]);
        auto &d = decode[r];
        if (d.failure)
            (void)hipHostFree(d.failure);
        if (d.storage) {
            if (mode == Link::p2p)
                (void)hipFree(d.storage);
            else
                (void)hipHostFree(d.storage);
        }
        if (enabled[r])
            (void)hipDeviceDisablePeerAccess(1 - r);
    }
    if (captured)
        (void)hipSetDevice(saved);
}

void Pair::drain_overlap() noexcept {
    int saved = -1;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    for (int r : {0, 1}) {
        if (hipSetDevice(r) != hipSuccess)
            continue;
        if (comm[r])
            (void)hipStreamSynchronize(comm[r]);
        if (slots[0][r].stream)
            (void)hipStreamSynchronize(slots[0][r].stream);
    }
    overlap_pending = false;
    if (captured)
        (void)hipSetDevice(saved);
}

void Pair::abort_overlap() noexcept {
    if (overlap_pending)
        drain_overlap();
}

void Pair::reset_slots() {
    if (overlap_pending)
        drain_overlap();
    current = 0;
}

void Pair::begin_overlap_send(unsigned words) {
    if (!overlap_available())
        throw std::invalid_argument("overlap send requires direct P2P double slots");
    if (overlap_pending)
        throw std::logic_error("overlap send already pending");
    if (!words || words > capacity)
        throw std::invalid_argument("invalid TP2 sum length");
    DeviceGuard guard;
    const unsigned slot = current;
    auto &ports = slots[slot];
    overlap_pending = true;
    overlap_slot = slot;
    overlap_words = words;
    try {
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select overlap send device");
            check(hipEventRecord(async_ready[slot][r], ports[r].stream), r,
                  "record overlap ready");
            check(hipStreamWaitEvent(comm[r], async_ready[slot][r], 0), r,
                  "wait overlap ready");
            // Grid-stride send: four blocks saturate the P2P copy while leaving
            // the compute units available to the concurrent routed projection.
            constexpr unsigned overlap_blocks = 4;
            check(transfer_bounded(comm[r], ports[r].source, ports[1 - r].inbox, words,
                                   overlap_blocks), r, "remote overlap store");
            check(hipEventRecord(async_sent[slot][r], comm[r]), r, "record overlap sent");
        }
    } catch (...) {
        drain_overlap();
        throw;
    }
    current ^= 1;
    guard.restore();
}

void Pair::finish_overlap_reduce() {
    if (!overlap_pending)
        throw std::logic_error("no pending overlap send");
    DeviceGuard guard;
    const unsigned slot = overlap_slot;
    const unsigned words = overlap_words;
    auto &ports = slots[slot];
    try {
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select overlap sum device");
            auto &p = ports[r];
            // Waiting on the local send proves the comm stream no longer reads
            // source; waiting on the peer send proves inbox is fully written.
            check(hipStreamWaitEvent(p.stream, async_sent[slot][r], 0), r,
                  "wait local overlap send");
            check(hipStreamWaitEvent(p.stream, async_sent[slot][1 - r], 0), r,
                  "wait peer overlap send");
            check(hipEventRecord(p.arrived, p.stream), r, "record overlap arrival");
            auto *local = reinterpret_cast<float *>(p.source);
            auto *peer = reinterpret_cast<float *>(p.inbox);
            check(sum_tp2(r ? peer : local, r ? local : peer, local, words, p.stream), r,
                  "reduce overlap TP2");
        }
    } catch (...) {
        drain_overlap();
        throw;
    }
    overlap_pending = false;
    guard.restore();
}

void Pair::reduce(unsigned words, bool decode_step, std::array<bool, 2> published, bool multi_row,
                  bool peer_bf16, bool merge) {
    if (overlap_pending)
        throw std::logic_error("pending overlap send before reduce");
    auto &ports = slots[current];
    const bool async = multi_row && slot_count() == 2;
    if ((published[0] || published[1]) && (!async || !peer_inbox(0) || decode_step))
        throw std::invalid_argument("invalid direct TP2 exchange");
    if (peer_bf16 && (!published[0] || !published[1]))
        throw std::invalid_argument("BF16 exchange requires two direct producers");
    if (!merge && !peer_bf16)
        throw std::invalid_argument("deferred merge requires BF16 direct exchange");
    if (!words || words > capacity)
        throw std::invalid_argument("invalid TP2 sum length");
    DeviceGuard guard;
    if (decode_step && words == decode_width) {
        // A partial submission leaves the two device sequences out of step.
        if (poisoned)
            throw std::runtime_error("decode exchange unavailable");
        poisoned = true;
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select decode device");
            check(decode_sum(r, decode[r], partial(r), words, slots[0][r].stream), r, "decode sum");
        }
        guard.restore();
        poisoned = false;
        return;
    }
    // Publish both producers before either stream waits. Keep system fences
    // on the events even when the producer itself performed the remote stores.
    for (int r : {0, 1}) {
        if (published[r]) {
            check(hipSetDevice(r), r, "select direct producer");
            check(hipEventRecord(ports[r].sent, ports[r].stream), r, "record direct send");
        } else {
            send_buffer(mode, r, ports[r], ports[1 - r], words);
        }
    }
    for (int r : {0, 1}) {
        auto &p = ports[r];
        check(hipSetDevice(r), r, "select sum device");
        receive_buffer(mode, r, ports[1 - r], p, words);
        auto *local = partial(r);
        auto *peer = reinterpret_cast<float *>(p.inbox);
        if (!merge)
            continue;
        if (peer_bf16)
            check(sum_tp2_bf16(local, reinterpret_cast<const uint16_t *>(peer), words, p.stream),
                  r, "reduce BF16 TP2");
        else
            check(sum_tp2(r ? peer : local, r ? local : peer, local, words, p.stream), r, "reduce TP2");
    }
    if (async) {
        // The wait for send N+1 on each stream also orders the peer's
        // read of slot N (including staged H2D) before its reuse at N+2.
        current ^= 1;
    } else {
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select sum reader");
            check(hipStreamSynchronize(ports[r].stream), r, "finish TP2 sum");
        }
    }
    guard.restore();
}

void Pair::submit_decode(unsigned rank, unsigned words) {
    if (rank > 1 || !decode_width || words != decode_width)
        throw std::invalid_argument("invalid decode mailbox submission");
    DeviceGuard guard;
    check(hipSetDevice(rank), int(rank), "select decode device");
    check(decode_sum(rank, decode[rank], partial(rank), words, slots[0][rank].stream), int(rank),
          "decode sum");
}
} // namespace minfer::core
