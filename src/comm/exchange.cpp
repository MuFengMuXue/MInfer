#include "comm/exchange.hpp"
#include "runtime/device.hpp"
#include "comm/link.hip.hpp"

namespace minfer::core {

void send_buffer(Link mode, int sender, const ExchangePort& from, const ExchangePort& to,
                 unsigned words) {
    DeviceGuard guard;
    check(hipSetDevice(sender), sender, "select sender");
    if (mode == Link::p2p) {
        check(transfer(from.stream, from.source, to.inbox, words), sender, "remote store");
    } else if (mode == Link::host) {
        check(hipMemcpyAsync(from.staging, from.source, words * sizeof(unsigned),
                             hipMemcpyDeviceToHost, from.stream), sender, "D2H staging");
    } else {
        throw std::invalid_argument("exchange requires a resolved link");
    }
    // Keep the default system fences on both events.
    check(hipEventRecord(from.sent, from.stream), sender, "record send");
    guard.restore();
}

void receive_buffer(Link mode, int receiver, const ExchangePort& from, const ExchangePort& to,
                    unsigned words) {
    DeviceGuard guard;
    check(hipSetDevice(receiver), receiver, "select receiver");
    check(hipStreamWaitEvent(to.stream, from.sent, 0), receiver, "wait for sender");
    if (mode == Link::host) {
        check(hipMemcpyAsync(to.inbox, from.staging, words * sizeof(unsigned),
                             hipMemcpyHostToDevice, to.stream), receiver, "H2D staging");
    }
    check(hipEventRecord(to.arrived, to.stream), receiver, "record arrival");
    guard.restore();
}

} // namespace minfer::core
