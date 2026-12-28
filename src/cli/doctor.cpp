#include "cli/command.hpp"
#include "cli/options.hpp"
#include "minfer.hpp"

#include <charconv>
#include <cstdlib>
#include <format>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>

namespace minfer::cli {
namespace {

constexpr auto usage =
    "minfer doctor [--link auto|p2p|host] [--rounds N] [--timeout-ms N]\n"
    "  Select two MI50s (gfx906, 60 CU, wave64) with HIP_VISIBLE_DEVICES before startup.\n"
    "  Defaults: auto, 128 verified exchanges, 10000 ms per stream drain.\n";

unsigned parse_number(std::string_view value) {
    unsigned n = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("invalid integer: " + std::string(value));
    return n;
}

minfer::ProbeOptions parse(int argc, char **argv) {
    minfer::ProbeOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        const std::string_view value = option_value(i, argc, argv, key);
        if (key == "--link") {
            if (value == "auto")
                options.link = minfer::Link::automatic;
            else if (value == "p2p")
                options.link = minfer::Link::p2p;
            else if (value == "host")
                options.link = minfer::Link::host;
            else
                throw std::invalid_argument("unknown link: " + std::string(value));
        } else if (key == "--rounds") {
            options.rounds = parse_number(value);
        } else if (key == "--timeout-ms") {
            options.timeout = std::chrono::milliseconds(parse_number(value));
        } else {
            throw std::invalid_argument("unknown option: " + std::string(key));
        }
    }
    return options;
}

bool colors_enabled() {
    if (const char *setting = std::getenv("MINFER_LOG_COLOR")) {
        const std::string_view value = setting;
        if (value == "0" || value == "off" || value == "false")
            return false;
        if (value == "1" || value == "on" || value == "true")
            return true;
    }
    if (const char *no_color = std::getenv("NO_COLOR"); no_color && *no_color)
        return false;
    return ::isatty(STDOUT_FILENO) != 0;
}

void status(std::string_view tag, std::string_view color, std::string_view message) {
    if (colors_enabled())
        std::cout << color << '[' << tag << "]\033[0m " << message << '\n';
    else
        std::cout << '[' << tag << "] " << message << '\n';
}

void ok(std::string_view message) {
    status("OK", "\033[32m", message);
}

void warn(std::string_view message) {
    status("WARN", "\033[38;5;208m", message);
}

void report(const minfer::ProbeResult &result, unsigned rounds, bool host_selected) {
    ok(std::format("HIP runtime {}", result.hip_version));
    for (int id : {0, 1}) {
        const auto &d = result.devices[id];
        ok(std::format("GPU {}: {} ({}, {} CU, wave {}), PCI {}, VRAM free {}/{} MiB", id, d.name,
                       d.arch, d.compute_units, d.wave_size, d.pci, d.free_bytes >> 20,
                       d.total_bytes >> 20));
    }
    ok("TP2 devices: 2 distinct GPUs");

    bool warned = false;
    if (!result.fallback_reason.empty()) {
        warn("P2P failed: " + result.fallback_reason +
             std::string("; falling back to host memory link"));
        warned = true;
    } else if (result.link == minfer::Link::host) {
        warn(host_selected ? "P2P skipped: --link host selected"
                           : "using host memory link, performance may be lower");
        warned = true;
    } else {
        ok("P2P link verified");
    }

    const char *mode = result.link == minfer::Link::p2p ? "p2p" : "host";
    ok(std::format("TP2 link={} bytes/direction={} verified rounds={}", mode,
                   result.message_bytes, rounds));
    for (int id : {0, 1})
        ok(std::format("HIP {} -> {}: {:.3f} GB/s", id, 1 - id, result.gb_per_second[id]));
    ok(std::format("system flag RTT: {:.3f} us", result.round_trip_us));
    if (warned)
        warn(std::format("doctor check passed with warnings (link={})", mode));
    else
        ok(std::format("doctor check passed (link={})", mode));
}

} // namespace

int doctor(int argc, char **argv) {
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << usage;
        return 0;
    }
    const auto options = parse(argc, argv);
    report(minfer::preflight(options), options.rounds, options.link == minfer::Link::host);
    return 0;
}

} // namespace minfer::cli
