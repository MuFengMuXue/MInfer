#include "cli/command.hpp"
#include "cli/options.hpp"
#include "minfer.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace minfer::cli {
namespace {

double median(std::vector<double> &samples) {
    std::ranges::sort(samples);
    return (samples[samples.size() / 2] + samples[(samples.size() - 1) / 2]) / 2;
}

std::vector<uint32_t> synthetic_tokens(std::size_t count, std::size_t vocab) {
    if (!vocab)
        throw std::runtime_error("model has an empty vocabulary");
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    std::vector<uint32_t> tokens(count);
    for (auto &token : tokens) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        token = uint32_t((state * 0x2545F4914F6CDD1DULL) % vocab);
    }
    return tokens;
}

void benchmark(minfer::Model &model, std::span<const uint32_t> tokens, unsigned predict,
               unsigned warmup, unsigned repeat, bool prefix_slots) {
    std::vector<double> first, prefill, decode;
    std::vector<uint32_t> expected;
    const char *rate = prefix_slots ? " effective_prefill_tps=" : " prefill_tps=";
    std::cout << "warmup=" << warmup << " repeat=" << repeat << '\n';
    for (uint64_t i = 0; i < uint64_t(warmup) + repeat; ++i) {
        auto result = model.benchmark(tokens, predict);
        if (i == 0) {
            expected = result.generated;
            std::cout << "gpu0_bytes=" << result.device_bytes[0] << " gpu1_bytes=" << result.device_bytes[1]
                      << " pinned_bytes=" << result.pinned_bytes << "\ngreedy=";
            for (auto id : expected)
                std::cout << ' ' << id;
            std::cout << std::endl;
        } else if (result.generated != expected) {
            throw std::runtime_error("greedy output changed between runs");
        }
        if (prefix_slots)
            std::cout << "prefix_common=" << result.prefix.common
                      << " reused=" << result.prefix.reused
                      << " recomputed=" << result.prefix.recomputed
                      << " prefix_pinned_bytes=" << result.prefix.pinned_bytes
                      << " ttft_ms=" << result.first_ms << std::endl;
        if (i < warmup)
            continue;
        first.push_back(result.first_ms);
        prefill.push_back(result.prefill_tps);
        decode.push_back(result.decode_tps);
        std::cout << "run=" << first.size() << " ttft_ms=" << first.back()
                  << rate << prefill.back() << " decode_tps=" << decode.back() << std::endl;
    }
    std::cout << "median ttft_ms=" << median(first) << rate << median(prefill)
              << " decode_tps=" << median(decode) << '\n';
}

} // namespace

int bench(int argc, char **argv) {
    constexpr auto usage =
        "minfer bench --model MODEL.gguf [--ple TABLE.gguf] [--file PATH | --text TEXT]\n"
        "  [--tokens N] [--predict N] [--context N] [--batch N] [--host-link]\n"
        "  [--warmup N] [--repeat N] [--prefix-slots N [--prefix-messages]]\n"
        "Without --file or --text, --tokens defaults to 512 synthetic prompt tokens.\n"
        "--predict is the total number of generated tokens (default 16; decode counts N-1 steps).\n";
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << usage;
        return 0;
    }

    std::string path, text;
    minfer::PlanOptions options;
    unsigned limit = 0;
    bool has_limit = false;
    unsigned generated_tokens = 16;
    unsigned warmup = 1, repeat = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--host-link") {
            options.host_link = true;
            continue;
        }
        if (key == "--prefix-messages") {
            options.prefix_messages = true;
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
            has_limit = true;
        } else if (key == "--predict") {
            generated_tokens = positive_number(value);
            if (generated_tokens < 2)
                throw std::invalid_argument("--predict must be at least 2");
        } else if (key == "--warmup") {
            warmup = value == "0" ? 0 : positive_number(value);
        } else if (key == "--repeat") {
            repeat = positive_number(value);
        } else if (key == "--prefix-slots") {
            options.prefix_slots = positive_number(value);
        } else if (!parse_plan_value(key, value, options)) {
            throw std::invalid_argument("unknown option " + std::string(key));
        }
    }
    if (path.empty())
        throw std::invalid_argument("missing --model");

    const bool synthetic = text.empty();
    if (synthetic && !has_limit)
        limit = 512;
    std::vector<uint32_t> tokens;
    if (!synthetic) {
        tokens = minfer::tokenize(path, text);
        if (limit > tokens.size())
            throw std::invalid_argument("input shorter than --tokens");
        if (has_limit)
            tokens.resize(limit);
    }
    const std::size_t token_count = synthetic ? limit : tokens.size();
    if (token_count + generated_tokens - 1 > options.context)
        throw std::invalid_argument("not enough context for prompt and decode");

    minfer::Model model(path, options);
    if (synthetic)
        tokens = synthetic_tokens(token_count, model.vocab_size());
    std::cout << std::setprecision(12) << "link=" << (model.link() == minfer::Link::host ? "host" : "p2p")
              << " context=" << options.context << " batch=" << options.batch
              << " tokens=" << tokens.size() << std::endl;
    benchmark(model, tokens, generated_tokens, warmup, repeat, options.prefix_slots != 0);
    return 0;
}

} // namespace minfer::cli
