#pragma once

#include "minfer.hpp"

namespace minfer::core {

constexpr std::size_t message_bytes = 8 << 20;
constexpr std::size_t scratch_bytes = 4096;
constexpr std::size_t required_bytes = 2 * message_bytes + scratch_bytes;

inline void validate(const ProbeOptions& options) {
    if (options.rounds == 0 || options.rounds > 1000000)
        throw std::invalid_argument("rounds must be in [1, 1000000]");
    if (options.timeout.count() < 1 || options.timeout.count() > 600000)
        throw std::invalid_argument("timeout-ms must be in [1, 600000]");
}

inline void check_count(int count) {
    if (count < 2)
        throw std::runtime_error("TP2 requires HIP 0 and HIP 1, visible devices: " +
                                 std::to_string(count) + ", missing: " + std::to_string(2 - count));
}

inline void validate_device(int id, const DeviceInfo& device,
                            std::size_t minimum_free = required_bytes) {
    const std::string label = "HIP " + std::to_string(id) + " " + device.name + " ";
    if (device.arch.substr(0, device.arch.find(':')) != "gfx906" ||
        device.compute_units != 60 || device.wave_size != 64)
        throw std::runtime_error(label + device.arch + ", CU=" +
                                 std::to_string(device.compute_units) + ", wave=" +
                                 std::to_string(device.wave_size) + ", expected MI50 gfx906/60/64");
    if (device.free_bytes < minimum_free)
        throw std::runtime_error(label + "probe memory short by " +
                                 std::to_string(minimum_free - device.free_bytes) + " bytes");
}

// Only a refused peer connection or a *completed* integrity check may retry.
struct LinkRejected : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline ProbeResult choose_link(Link requested, auto&& probe) {
    if (requested == Link::host)
        return probe(Link::host);
    try {
        return probe(Link::p2p);
    } catch (const LinkRejected& error) {
        if (requested != Link::automatic)
            throw;
        auto result = probe(Link::host);
        result.fallback_reason = error.what();
        return result;
    }
}

inline void wait_until_ready(auto&& ready, auto&& expired, const std::string& stage) {
    while (!ready()) {
        if (expired())
            throw PendingWork(stage + " timed out, terminating TP2 initialization");
    }
}

} // namespace minfer::core
