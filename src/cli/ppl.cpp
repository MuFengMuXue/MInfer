#include "cli/command.hpp"
#include "cli/options.hpp"
#include "minfer.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace minfer::cli {

int ppl(int argc, char **argv) {
    constexpr auto usage =
        "minfer ppl --model MODEL.gguf [--ple TABLE.gguf] (--file PATH | --text TEXT)\n"
        "  [--tokens N] [--context N] [--batch N] [--host-link] [--verify]\n";
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << usage;
        return 0;
    }

    std::string path, text;
    minfer::PlanOptions options;
    unsigned limit = 0;
    bool verify = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--host-link") {
            options.host_link = true;
            continue;
        }
        if (key == "--verify") {
            verify = true;
            continue;
        }
        const auto value = option_value(i, argc, argv, key);
        if (key == "--model") {
            if (!path.empty())
                throw std::invalid_argument("unknown or repeated option --model");
            path = value;
        } else if (key == "--file" || key == "--text") {
            if (!text.empty())
                throw std::invalid_argument("unknown or repeated option " + std::string(key));
            text = key == "--file" ? read_text(value) : std::string(value);
        } else if (key == "--tokens") {
            limit = positive_number(value);
        } else if (!parse_plan_value(key, value, options)) {
            throw std::invalid_argument("unknown option " + std::string(key));
        }
    }
    if (path.empty())
        throw std::invalid_argument("missing --model");
    if (text.empty())
        throw std::invalid_argument("expected --file PATH or --text TEXT");

    auto tokens = minfer::tokenize(path, text);
    if (limit > tokens.size())
        throw std::invalid_argument("input shorter than --tokens");
    if (limit)
        tokens.resize(limit);
    if (tokens.size() < 2 || options.context < 2)
        throw std::invalid_argument("need at least two tokens and context >= 2");

    minfer::Model model(path, options);
    std::cout << std::setprecision(12) << "link=" << (model.link() == minfer::Link::host ? "host" : "p2p")
              << " context=" << options.context << " batch=" << options.batch
              << " tokens=" << tokens.size() << std::endl;
    const auto result = model.perplexity(tokens, verify);
    std::cout << "scored=" << result.scored << " mean_nll=" << result.nll / result.scored
              << " ppl=" << result.value();
    if (verify)
        std::cout << " max_logprob_error=" << result.max_logprob_error;
    std::cout << '\n';
    return 0;
}

} // namespace minfer::cli
