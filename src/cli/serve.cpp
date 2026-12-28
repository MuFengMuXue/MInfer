#include "cli/command.hpp"
#include "cli/load.hpp"
#include "cli/log.hpp"
#include "cli/options.hpp"
#include "server/server.hpp"
#include "minfer.hpp"

#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace minfer::cli {

int serve(int argc, char **argv) {
    constexpr auto usage =
        "minfer serve --model MODEL.gguf [--ple TABLE.gguf]\n"
        "  [--host 127.0.0.1] [--port 8080]\n"
        "  [--context N] [--batch N] [--parallel N] [--host-link]\n"
        "  [--alias NAME] [--prefix-slots N [--prefix-messages]]\n";
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << usage;
        return 0;
    }

    std::string path, host = "127.0.0.1", alias;
    bool host_set = false, parallel_set = false;
    int port = 8080;
    minfer::PlanOptions plan;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--host-link") {
            plan.host_link = true;
            continue;
        }
        if (key == "--prefix-messages") {
            plan.prefix_messages = true;
            continue;
        }
        const auto value = option_value(i, argc, argv, key);
        if (key == "--model") {
            if (!path.empty())
                throw std::invalid_argument("unknown or repeated option --model");
            path = value;
        } else if (key == "--host") {
            if (host_set)
                throw std::invalid_argument("unknown or repeated option --host");
            host = value;
            host_set = true;
        } else if (key == "--port") {
            const auto n = integer(value);
            if (!n || n > 65535)
                throw std::invalid_argument("--port must be in 1..65535");
            port = int(n);
        } else if (key == "--alias") {
            if (!alias.empty())
                throw std::invalid_argument("unknown or repeated option --alias");
            alias = value;
        } else if (key == "--prefix-slots") {
            const auto n = integer(value);
            if (n > std::numeric_limits<unsigned>::max())
                throw std::invalid_argument("too many prefix slots");
            plan.prefix_slots = unsigned(n);
        } else if (key == "--parallel") {
            if (parallel_set)
                throw std::invalid_argument("unknown or repeated option --parallel");
            const auto n = integer(value);
            if (n < 1 || n > 4)
                throw std::invalid_argument("--parallel must be in 1..4");
            plan.parallel = unsigned(n);
            parallel_set = true;
        } else if (!parse_plan_value(key, value, plan)) {
            throw std::invalid_argument("unknown option " + std::string(key));
        }
    }
    if (path.empty())
        throw std::invalid_argument("missing --model");
    if (alias.empty()) {
        alias = std::filesystem::path(path).stem().string();
        if (alias.empty())
            alias = "minfer";
    }

    auto model = load_model(path, plan);

    minfer::server::Options options;
    options.host = host;
    options.port = port;
    options.alias = alias;
    options.context = plan.context;
    options.batch = plan.batch;
    options.parallel = plan.parallel;
    options.prefix_slots = plan.prefix_slots;
    options.prefix_messages = plan.prefix_messages;
    return minfer::server::run(*model, options);
}

} // namespace minfer::cli
