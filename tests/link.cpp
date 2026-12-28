#include "runtime/policy.hpp"

#include <iostream>
#include <string_view>
#include <vector>

namespace {

using namespace minfer;
using namespace minfer::core;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::logic_error(message);
}

template<class Error>
void expect(auto&& action, std::string_view message) {
    try {
        action();
    } catch (const Error& error) {
        require(std::string_view(error.what()).contains(message), "wrong diagnostic");
        return;
    }
    throw std::logic_error("expected exception");
}

void devices() {
    expect<std::runtime_error>([] { check_count(0); }, "missing: 2");
    expect<std::runtime_error>([] { check_count(1); }, "missing: 1");
    check_count(2);
    DeviceInfo d{"MI50", "gfx906:sramecc+:xnack-", "0000:01:00.0", 60, 64,
                 32ULL << 30, required_bytes};
    validate_device(0, d);
    --d.free_bytes;
    expect<std::runtime_error>([&] { validate_device(1, d); }, "short by 1 bytes");
    d.name = "AMD Radeon Pro VII";
    d.total_bytes = (16ULL << 30) - (16ULL << 20);
    d.free_bytes = required_bytes;
    validate_device(1, d);
    d.wave_size = 32;
    expect<std::runtime_error>([&] { validate_device(1, d); }, "wave=32");
    d.wave_size = 64;
    d.compute_units = 64;
    expect<std::runtime_error>([&] { validate_device(0, d); }, "CU=64");
    d.compute_units = 60;
    d.arch = "gfx9060";
    expect<std::runtime_error>([&] { validate_device(1, d); }, "HIP 1");
}

void selection() {
    std::vector<Link> attempts;
    auto success = [&](Link mode) {
        attempts.push_back(mode);
        ProbeResult result{};
        result.link = mode;
        return result;
    };
    auto refuse = [&](Link mode) {
        if (mode == Link::host)
            return success(mode);
        attempts.push_back(mode);
        throw LinkRejected("peer check failed");
    };

    auto result = choose_link(Link::automatic, success);
    require(result.link == Link::p2p && attempts == std::vector{Link::p2p}, "auto prefers peer");
    attempts.clear();
    result = choose_link(Link::automatic, refuse);
    require(result.link == Link::host && result.fallback_reason == "peer check failed",
            "auto must preserve rejection reason");
    require(attempts == std::vector{Link::p2p, Link::host}, "retry exactly once");
    attempts.clear();
    expect<LinkRejected>([&] { choose_link(Link::p2p, refuse); }, "peer check failed");
    require(attempts == std::vector{Link::p2p}, "forced peer cannot retry");
    attempts.clear();
    choose_link(Link::host, refuse);
    require(attempts == std::vector{Link::host}, "forced host bypasses peer");
    attempts.clear();
    expect<std::runtime_error>([&] {
        choose_link(Link::automatic, [&](Link mode) -> ProbeResult {
            attempts.push_back(mode);
            throw std::runtime_error("allocation failed");
        });
    }, "allocation failed");
    require(attempts == std::vector{Link::p2p}, "fatal error retried");
}

void deadlines() {
    int polls = 0;
    wait_until_ready([&] { return ++polls == 3; }, [] { return false; }, "normal");
    require(polls == 3, "early completion");
    polls = 0;
    int attempts = 0;
    expect<PendingWork>([&] {
        choose_link(Link::automatic, [&](Link) -> ProbeResult {
            ++attempts;
            wait_until_ready([] { return false; }, [&] { return ++polls == 3; }, "HIP 1");
            return {};
        });
    }, "HIP 1 timed out");
    require(attempts == 1 && polls == 3, "timeout must terminate without fallback");
}

} // namespace

int main() {
    try {
        devices();
        selection();
        deadlines();
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
