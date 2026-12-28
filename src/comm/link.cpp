#include "runtime/device.hpp"
#include "comm/exchange.hpp"
#include "comm/link.hip.hpp"
#include "runtime/policy.hpp"

#include <cstring>
#include <thread>

namespace minfer::core {
namespace {

using Clock = std::chrono::steady_clock;
constexpr unsigned words = message_bytes / sizeof(unsigned);
constexpr unsigned timing_rounds = 1000;
static_assert(sizeof(Status) + sizeof(Mailbox) <= scratch_bytes);

void select(int id) {
    check(hipSetDevice(id), id, "select device");
}

struct Endpoint : ExchangePort {
    hipEvent_t start{}, stop{};
    Status* status{};
    Status* result{};
    Mailbox* mailbox{};
    Mailbox* mapped[2]{}; // address of each inbox as seen by this GPU
    bool enabled_peer{};
};

void enable_peer(int id, Endpoint& ep) {
    int can_access = 0;
    const std::string direction = "HIP " + std::to_string(id) + " -> " + std::to_string(1 - id);
    auto status = hipDeviceCanAccessPeer(&can_access, id, 1 - id);
    if (status == hipErrorPeerAccessUnsupported || status == hipErrorNotSupported) {
        (void)hipGetLastError();
        throw LinkRejected(direction + " " + hipGetErrorString(status));
    }
    check(status, id, "query peer");
    if (!can_access)
        throw LinkRejected(direction + " peer access unavailable");
    status = hipDeviceEnablePeerAccess(1 - id, 0);
    if (status == hipSuccess) {
        ep.enabled_peer = true;
        return;
    }
    (void)hipGetLastError();
    if (status == hipErrorPeerAccessAlreadyEnabled)
        return;
    if (status == hipErrorPeerAccessUnsupported || status == hipErrorNotSupported)
        throw LinkRejected(direction + " " + hipGetErrorString(status));
    check(status, id, "enable peer access");
}

void allocate(Endpoint& ep, int id, Link mode) {
    check(hipStreamCreateWithFlags(&ep.stream, hipStreamNonBlocking), id, "stream");
    check(hipEventCreateWithFlags(&ep.sent, hipEventDisableTiming), id, "send event");
    check(hipEventCreateWithFlags(&ep.arrived, hipEventDisableTiming), id, "receive event");
    check(hipEventCreate(&ep.start), id, "start event");
    check(hipEventCreate(&ep.stop), id, "stop event");
    check(hipMalloc(&ep.source, message_bytes), id, "allocate 8 MiB source");
    check(hipMalloc(&ep.status, sizeof(Status)), id, "allocate status");
    check(hipHostMalloc(&ep.result, sizeof(Status)), id, "pin status");
    if (mode == Link::p2p) {
        check(hipExtMallocWithFlags(reinterpret_cast<void**>(&ep.inbox), message_bytes,
                                    hipDeviceMallocUncached), id, "allocate 8 MiB uncached inbox");
        check(hipExtMallocWithFlags(reinterpret_cast<void**>(&ep.mailbox), sizeof(Mailbox),
                                    hipDeviceMallocUncached), id, "allocate uncached mailbox");
    } else {
        check(hipMalloc(&ep.inbox, message_bytes), id, "allocate 8 MiB inbox");
        check(hipHostMalloc(&ep.staging, message_bytes, hipHostMallocPortable), id,
              "pin 8 MiB staging");
        constexpr unsigned flags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
        check(hipHostMalloc(&ep.mailbox, sizeof(Mailbox), flags), id, "pin coherent mailbox");
    }
}

class Probe {
    Endpoint ep[2]{};
    const ProbeOptions& options;
    const Link mode;
    bool pending = false;

    void setup() {
        for (int id : {0, 1}) {
            select(id);
            if (mode == Link::p2p)
                enable_peer(id, ep[id]);
        }
        for (int id : {0, 1}) {
            select(id);
            allocate(ep[id], id, mode);
        }
        for (int id : {0, 1}) {
            select(id);
            for (int owner : {0, 1}) {
                auto& address = ep[id].mapped[owner];
                address = ep[owner].mailbox;
                if (mode == Link::host) {
                    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&address),
                                                  ep[owner].mailbox, 0), id, "map mailbox");
                }
            }
        }
    }

    // No allocation can be released or reused until BOTH streams have drained.
    void drain(const std::string& stage) {
        const auto deadline = Clock::now() + options.timeout;
        for (int id : {0, 1}) {
            select(id);
            auto ready = [&] {
                auto status = hipStreamQuery(ep[id].stream);
                if (status == hipErrorNotReady) {
                    std::this_thread::yield();
                    return false;
                }
                check(status, id, "query stream");
                return true;
            };
            wait_until_ready(ready, [&] { return Clock::now() >= deadline; },
                             "HIP " + std::to_string(id) + " " + stage);
        }
        pending = false;
    }

    void read_results(const std::string& stage) {
        for (int id : {0, 1}) {
            select(id);
            auto& e = ep[id];
            check(hipMemcpyAsync(e.result, e.status, sizeof(Status), hipMemcpyDeviceToHost,
                                 e.stream), id, "read status");
        }
        drain(stage);
        for (int id : {0, 1}) {
            const auto seq = ep[id].result->timeout_sequence;
            if (seq)
                throw PendingWork("HIP " + std::to_string(id) + " flag timeout at sequence " +
                                  std::to_string(seq));
        }
        for (int id : {0, 1}) {
            const auto errors = ep[id].result->errors;
            if (errors)
                throw LinkRejected("HIP " + std::to_string(id) + " " + stage + ": " +
                                   std::to_string(errors) + " incorrect words");
        }
    }

    double elapsed_ms(int id) {
        select(id);
        float ms = 0;
        check(hipEventElapsedTime(&ms, ep[id].start, ep[id].stop), id, "measure duration");
        if (!(ms > 0))
            throw std::runtime_error("invalid HIP event duration");
        return ms;
    }

    void measure_direction(int id, ProbeResult& result) {
        const int receiver = 1 - id;
        auto& from = ep[id];
        auto& to = ep[receiver];
        for (unsigned pass : {0u, 1u}) {
            const unsigned seed = 0x80000000u + 2 * pass + id;
            pending = true;
            select(id);
            check(produce(from.stream, from.source, words, seed), id, "prepare bandwidth probe");
            check(hipEventRecord(from.start, from.stream), id, "start bandwidth probe");
            send_buffer(mode, id, from, to, words);
            if (mode == Link::p2p)
                check(hipEventRecord(from.stop, from.stream), id, "stop peer bandwidth probe");
            receive_buffer(mode, receiver, from, to, words);
            if (mode == Link::host) {
                select(id);
                check(hipStreamWaitEvent(from.stream, to.arrived, 0), id, "wait for H2D");
                check(hipEventRecord(from.stop, from.stream), id, "stop host bandwidth probe");
            }
            select(receiver);
            check(hipMemsetAsync(to.status, 0, sizeof(Status), to.stream), receiver, "clear status");
            check(verify(to.stream, to.inbox, words, seed, to.status), receiver, "verify bandwidth probe");
            check(hipMemcpyAsync(to.result, to.status, sizeof(Status), hipMemcpyDeviceToHost,
                                 to.stream), receiver, "read bandwidth probe status");
            drain("bandwidth probe");
            if (to.result->errors)
                throw LinkRejected("HIP " + std::to_string(id) + " -> " + std::to_string(receiver) +
                                   " bandwidth probe: " + std::to_string(to.result->errors) + " incorrect words");
        }
        result.gb_per_second[id] = message_bytes / (elapsed_ms(id) * 1e6);
    }

    void exchange(unsigned round) {
        pending = true;
        for (int id : {0, 1}) {
            select(id);
            auto& e = ep[id];
            check(hipMemsetAsync(e.status, 0, sizeof(Status), e.stream), id, "clear status");
            check(produce(e.stream, e.source, words, 2 * round + id), id, "generate sequence");
        }
        const int first = round % 2;
        for (int id : {first, 1 - first}) {
            if (id != first)
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            send_buffer(mode, id, ep[id], ep[1 - id], words);
        }
        for (int id : {0, 1}) {
            auto& e = ep[id];
            select(id);
            receive_buffer(mode, id, ep[1 - id], e, words);
            check(verify(e.stream, e.inbox, words, 2 * round + (1 - id), e.status),
                  id, "verify received sequence");
        }
        read_results("exchange round " + std::to_string(round));
    }

    double handshake(unsigned rounds, bool payload) {
        pending = true;
        for (int id : {0, 1}) {
            select(id);
            auto& e = ep[id];
            check(hipMemsetAsync(e.status, 0, sizeof(Status), e.stream), id, "clear status");
            if (mode == Link::host)
                std::memset(e.mailbox, 0, sizeof(Mailbox));
            else
                check(hipMemsetAsync(e.mailbox, 0, sizeof(Mailbox), e.stream), id, "clear mailbox");
        }
        drain("reset mailboxes");
        pending = true;
        for (int id : {1, 0}) {
            select(id);
            auto& e = ep[id];
            if (id == 0)
                check(hipEventRecord(e.start, e.stream), id, "start RTT");
            check(ping_pong(e.stream, id, e.mapped[id], e.mapped[1 - id], rounds, payload, e.status),
                  id, "flag handshake");
            if (id == 0)
                check(hipEventRecord(e.stop, e.stream), id, "stop RTT");
        }
        read_results(payload ? "flag and payload" : "flag RTT");
        return elapsed_ms(0) * 1000.0 / rounds;
    }

public:
    Probe(const ProbeOptions& options, Link mode) : options(options), mode(mode) {}
    Probe(const Probe&) = delete;
    Probe& operator=(const Probe&) = delete;

    ~Probe() {
        if (pending)
            return;
        for (int id : {0, 1}) {
            auto& e = ep[id];
            if (hipSetDevice(id) != hipSuccess)
                continue;
            if (e.enabled_peer)
                (void)hipDeviceDisablePeerAccess(1 - id);
            for (auto event : {e.sent, e.arrived, e.start, e.stop})
                if (event)
                    (void)hipEventDestroy(event);
            if (e.stream)
                (void)hipStreamDestroy(e.stream);
            if (e.status)
                (void)hipFree(e.status);
            if (e.result)
                (void)hipHostFree(e.result);
            if (e.source)
                (void)hipFree(e.source);
            if (e.inbox)
                (void)hipFree(e.inbox);
            if (e.staging)
                (void)hipHostFree(e.staging);
            if (e.mailbox) {
                if (mode == Link::host)
                    (void)hipHostFree(e.mailbox);
                else
                    (void)hipFree(e.mailbox);
            }
        }
    }

    ProbeResult run() {
        setup();
        ProbeResult result{};
        result.link = mode;
        result.message_bytes = message_bytes;
        try {
            for (int id : {0, 1})
                measure_direction(id, result);
            for (unsigned round = 1; round <= options.rounds; ++round)
                exchange(round);
            handshake(options.rounds, true);
            handshake(32, false);
            result.round_trip_us = handshake(timing_rounds, false);
        } catch (const std::exception& error) {
            if (pending)
                throw PendingWork(error.what());
            throw;
        }
        return result;
    }
};

} // namespace
} // namespace minfer::core

namespace minfer {

ProbeResult preflight(const ProbeOptions& options) {
    core::validate(options);
    const auto devices = core::inspect_devices(core::required_bytes);
    core::DeviceGuard guard;
    int version = 0;
    core::check(hipRuntimeGetVersion(&version), -1, "runtime version");
    auto result = core::choose_link(options.link, [&](Link link) {
        return core::Probe(options, link).run();
    });
    guard.restore();
    result.devices = devices;
    result.hip_version = version;
    return result;
}

} // namespace minfer
