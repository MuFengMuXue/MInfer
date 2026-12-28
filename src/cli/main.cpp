#include "cli/command.hpp"
#include "cli/log.hpp"
#include "minfer.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

constexpr auto usage =
    "usage: minfer <command> [options]\n"
    "Commands:\n"
    "  chat       Run one chat completion turn\n"
    "  serve      OpenAI-compatible chat server\n"
    "  ppl        Score perplexity on a corpus\n"
    "  bench      Benchmark prefill and decode\n"
    "  plan       Inspect model weights, budget or tokenization\n"
    "  doctor     Probe the two-card link\n";

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << usage;
        return 2;
    }
    const std::string_view command = argv[1];
    if (command == "--help" || command == "-h") {
        std::cout << usage;
        return 0;
    }
    try {
        if (command == "chat")
            return minfer::cli::chat(argc - 1, argv + 1);
        if (command == "serve")
            return minfer::cli::serve(argc - 1, argv + 1);
        if (command == "ppl")
            return minfer::cli::ppl(argc - 1, argv + 1);
        if (command == "bench")
            return minfer::cli::bench(argc - 1, argv + 1);
        if (command == "plan")
            return minfer::cli::plan(argc - 1, argv + 1);
        if (command == "doctor")
            return minfer::cli::doctor(argc - 1, argv + 1);
        minfer::cli::log_error("unknown command: {}", command);
        std::cerr << usage;
        return 2;
    } catch (const minfer::PendingWork &error) {
        minfer::cli::log_error("{}", error.what());
        std::_Exit(3);
    } catch (const std::invalid_argument &error) {
        minfer::cli::log_error("{}", error.what());
        return 2;
    } catch (const std::exception &error) {
        minfer::cli::log_error("{}", error.what());
        return 1;
    }
}
