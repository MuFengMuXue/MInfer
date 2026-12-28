#include "cli/command.hpp"
#include "cli/options.hpp"
#include "minfer.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace minfer::cli {
namespace {

void print_tokens(const std::vector<uint32_t> &ids) {
    for (std::size_t i = 0; i < ids.size(); ++i)
        std::cout << (i ? " " : "") << ids[i];
    std::cout << '\n';
}

} // namespace

int plan(int argc, char **argv) {
    constexpr auto usage =
        "minfer plan --model MODEL_OR_FIRST.gguf [--ple TABLE.gguf]|--quartz-reference\n"
        "  [--manifest|--check-load] [--context N] [--batch N] [--parallel N] [--prefix-slots N]\n"
        "  [--layout auto|compact|padded] [--host-link] [--gpu0-bytes N] [--gpu1-bytes N] [--host-bytes N]\n"
        "minfer plan --model MODEL_OR_FIRST.gguf --text TEXT\n"
        "minfer plan --model MODEL_OR_FIRST.gguf --chat USER [ASSISTANT USER ...]\n"
        "Manifest goes to stdout, budget in bytes to stderr. Only --check-load requires GPUs.\n";
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << usage;
        return 0;
    }

    std::string path, text;
    std::vector<std::string> chat_messages;
    minfer::PlanOptions options;
    bool reference = false, load = false, manifest = false;
    bool text_mode = false, chat_mode = false, extra = false, parallel_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--quartz-reference") {
            reference = true;
            continue;
        }
        if (key == "--manifest") {
            manifest = true;
            extra = true;
            continue;
        }
        if (key == "--check-load") {
            load = true;
            extra = true;
            continue;
        }
        if (key == "--host-link") {
            options.host_link = true;
            extra = true;
            continue;
        }
        if (key == "--chat") {
            chat_mode = true;
            for (++i; i < argc; ++i)
                chat_messages.emplace_back(argv[i]);
            if (chat_messages.empty())
                throw std::invalid_argument("missing value for --chat");
            break;
        }
        const auto value = option_value(i, argc, argv, key);
        if (key == "--model") {
            if (!path.empty())
                throw std::invalid_argument("unknown or repeated option --model");
            path = value;
        } else if (key == "--text") {
            if (text_mode)
                throw std::invalid_argument("unknown or repeated option --text");
            text = value;
            text_mode = true;
        } else if (key == "--ple") {
            if (!options.ple.empty())
                throw std::invalid_argument("unknown or repeated option --ple");
            options.ple = value;
            extra = true;
        } else if (key == "--layout") {
            if (value == "auto")
                options.row_policy = minfer::RowPolicy::automatic;
            else if (value == "compact")
                options.row_policy = minfer::RowPolicy::compact;
            else if (value == "padded")
                options.row_policy = minfer::RowPolicy::padded;
            else
                throw std::invalid_argument("unknown row layout");
            extra = true;
        } else if (key == "--context" || key == "--batch") {
            parse_plan_value(key, value, options);
            extra = true;
        } else if (key == "--prefix-slots") {
            const auto n = integer(value);
            if (n > std::numeric_limits<uint32_t>::max())
                throw std::invalid_argument("too many prefix slots");
            options.prefix_slots = unsigned(n);
            extra = true;
        } else if (key == "--parallel") {
            if (parallel_set)
                throw std::invalid_argument("unknown or repeated option --parallel");
            const auto n = integer(value);
            if (n < 1 || n > 4)
                throw std::invalid_argument("--parallel must be in 1..4");
            options.parallel = unsigned(n);
            parallel_set = true;
            extra = true;
        } else if (key == "--gpu0-bytes") {
            options.available[0] = integer(value);
            extra = true;
        } else if (key == "--gpu1-bytes") {
            options.available[1] = integer(value);
            extra = true;
        } else if (key == "--host-bytes") {
            options.host_available = integer(value);
            extra = true;
        } else {
            throw std::invalid_argument("unknown option " + std::string(key));
        }
    }

    if (text_mode && chat_mode)
        throw std::invalid_argument("expected --file or --text without --chat");
    if (text_mode || chat_mode) {
        if (extra || reference)
            throw std::invalid_argument("tokenization mode cannot be combined with plan options");
        if (path.empty())
            throw std::invalid_argument("missing --model");
        if (text_mode) {
            print_tokens(minfer::tokenize(path, text));
            return 0;
        }
        if (chat_messages.size() % 2 == 0)
            throw std::invalid_argument("expected final user message");
        std::vector<minfer::Message> messages;
        for (std::size_t i = 0; i < chat_messages.size(); ++i)
            messages.push_back({i % 2 ? "assistant" : "user", chat_messages[i], {}});
        print_tokens(minfer::tokenize_chat(path, messages));
        return 0;
    }

    if (reference && !path.empty())
        throw std::invalid_argument("--quartz-reference excludes --model");
    if (!reference && path.empty())
        throw std::invalid_argument("missing --model");
    if (reference && !options.ple.empty())
        throw std::invalid_argument("--ple needs one table path and a real first shard");
    if (load && (manifest || reference))
        throw std::invalid_argument("--check-load needs real shards and excludes --manifest");

    std::ostream *out = manifest ? &std::cout : nullptr;
    minfer::Budget budget;
    if (load) {
        budget = minfer::check_load(path, options);
        std::cerr << "TP2 upload complete, weights released\n";
    } else if (reference) {
        budget = minfer::plan_quartz_reference(options, out);
        std::cerr << "Quartz Q8_0 reference schema only, no weights read\n";
    } else {
        budget = minfer::plan_model(path, options, out);
    }
    for (unsigned i : {0u, 1u})
        std::cerr << "HIP " << i << " weights=" << budget.weights[i] << " padding=" << budget.padding[i]
                  << " state=" << budget.state << " kv=" << budget.kv << " index=" << budget.index
                  << " workspace=" << budget.workspace << " estimated_peak=" << budget.peak[i] << '\n';
    if (budget.prefix_pinned)
        std::cerr << "prefix_pinned_bytes=" << budget.prefix_pinned << '\n';
    std::cerr << "host embeddings=" << budget.embeddings << " upload_per_rank=" << budget.upload
              << " pinned_peak=" << budget.pinned << '\n';
    return 0;
}

} // namespace minfer::cli
