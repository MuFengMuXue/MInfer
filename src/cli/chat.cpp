#include "cli/command.hpp"
#include "cli/load.hpp"
#include "cli/log.hpp"
#include "cli/options.hpp"
#include "minfer.hpp"
#include "models/muse_glimmer/reply.hpp"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <optional>
#include <termios.h>
#include <unistd.h>
#include <vector>

namespace minfer::cli {
namespace {

constexpr std::string_view effort = "off";

bool blank(std::string_view line) {
    return std::all_of(line.begin(), line.end(), [](unsigned char c) { return std::isspace(c); });
}

void print_turn_stats(const minfer::Generation &result) {
    const double hit = result.prompt_tokens
                           ? 100.0 * double(result.prefix.reused) / double(result.prompt_tokens)
                           : 0.0;
    const double prefill_tps = result.prefill_ms > 0
                                   ? result.prefix.recomputed * 1000.0 / result.prefill_ms
                                   : 0.0;
    const double decode_tps = result.generated_tokens > 1 ? result.decode_tps : 0.0;
    std::fprintf(stderr, "prefill %.1f tok/s | decode %.1f tok/s | cache hit %.1f%%\n",
                 prefill_tps, decode_tps, hit);
    std::fflush(stderr);
}

// Terminal line input with whole-codepoint deletion. The kernel's canonical
// editor erases one cell, which leaves half of a double-width CJK character.
volatile std::sig_atomic_t shutdown_requested = 0;

void handle_shutdown(int) {
    shutdown_requested = 1;
}

class LineInput {
    termios saved_{};
    bool raw_{};
    bool interrupted_{};

    static void redraw(std::string_view line) {
        std::fprintf(stderr, "\r\033[2K> %.*s", int(line.size()), line.data());
        std::fflush(stderr);
    }

    static void erase_codepoint(std::string &line) {
        while (!line.empty()) {
            const unsigned char byte = line.back();
            line.pop_back();
            if ((byte & 0xc0) != 0x80)
                break;
        }
    }

public:
    LineInput() {
        if (!::isatty(STDIN_FILENO) || ::tcgetattr(STDIN_FILENO, &saved_) != 0)
            return;
        termios raw = saved_;
        raw.c_lflag &= ~(ICANON | ECHO);
        raw.c_cc[VMIN] = 1;
        raw.c_cc[VTIME] = 0;
        raw_ = ::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
    }

    ~LineInput() {
        if (raw_)
            ::tcsetattr(STDIN_FILENO, TCSANOW, &saved_);
    }

    bool interrupted() const { return interrupted_; }

    std::optional<std::string> read() {
        if (!raw_) {
            std::fprintf(stderr, "> ");
            std::fflush(stderr);
            std::string line;
            if (!std::getline(std::cin, line))
                return std::nullopt;
            return line;
        }
        std::string line;
        std::fprintf(stderr, "> ");
        std::fflush(stderr);
        enum class Escape { none, esc, sequence };
        Escape escape = Escape::none;
        for (;;) {
            if (shutdown_requested) {
                interrupted_ = true;
                return std::nullopt;
            }
            char byte{};
            const auto got = ::read(STDIN_FILENO, &byte, 1);
            if (got < 0) {
                if (errno == EINTR && shutdown_requested) {
                    interrupted_ = true;
                    return std::nullopt;
                }
                continue;
            }
            if (!got)
                return std::nullopt;
            const unsigned char c = static_cast<unsigned char>(byte);
            if (c == 27) {
                escape = Escape::esc;
                continue;
            }
            // Ignore CSI and SS3 keys through their final byte, including modifiers.
            if (escape == Escape::esc && (c == '[' || c == 'O')) {
                escape = Escape::sequence;
                continue;
            }
            if (escape == Escape::sequence && c >= 0x20 && c <= 0x7e) {
                if (c >= 0x40)
                    escape = Escape::none;
                continue;
            }
            escape = Escape::none;
            if (c == '\r' || c == '\n') {
                std::fputc('\n', stderr);
                std::fflush(stderr);
                return line;
            }
            if (c == 127 || c == 8) {
                erase_codepoint(line);
                redraw(line);
                continue;
            }
            if (c < 32)
                continue;
            line.push_back(byte);
            std::fputc(byte, stderr);
            std::fflush(stderr);
        }
    }
};

class Conversation {
    minfer::Model &model_;
    size_t context_;
    std::vector<uint32_t> committed_;

public:
    Conversation(minfer::Model &model, size_t context)
        : model_(model), context_(context),
          committed_(model.tokenize_chat_prefix(effort)) {}

    void reset() {
        model_.clear_prefix_cache();
        committed_ = model_.tokenize_chat_prefix(effort);
    }

    enum class Outcome { ok, shutdown };

    Outcome run(std::string_view text) {
        std::vector<uint32_t> prompt = committed_;
        const auto user = model_.tokenize_chat_user(text, effort);
        prompt.insert(prompt.end(), user.begin(), user.end());
        if (prompt.size() > context_) {
            const size_t over = prompt.size() - context_;
            std::fprintf(stderr,
                         "chat: message does not fit: %zu tokens (%zu over --context %zu); "
                         "use /reset to start a new conversation\n",
                         prompt.size(), over, context_);
            return Outcome::ok;
        }
        const size_t maximum = context_ - prompt.size() + 1;
        const unsigned limit = unsigned(maximum);
        std::vector<uint32_t> generated;
        const auto end = model_.special_token("<|im_end|>");
        auto reply = model::muse_glimmer::reply_for(model_, true);
        minfer::GenerateCallbacks callbacks;
        callbacks.token = [&](uint32_t token, std::string_view piece) {
            if (shutdown_requested || (end && token == *end))
                return false;
            if (!reply.visible(token, piece))
                return true;
            generated.push_back(token);
            std::cout << piece;
            return true;
        };
        callbacks.progress = [](const minfer::GenerationProgress &) { return !shutdown_requested; };
        minfer::Generation result;
        try {
            result = model_.generate(prompt, limit, callbacks);
        } catch (const std::exception &error) {
            std::cout << std::flush;
            std::fprintf(stderr, "chat: generation failed: %s\n", error.what());
            return Outcome::ok;
        }
        std::cout << '\n' << std::flush;
        if (shutdown_requested)
            return Outcome::shutdown;
        if (result.finish == minfer::Generation::Finish::length)
            std::fprintf(stderr, "chat: response reached the generation limit; continuing a new "
                                 "turn closes it\n");
        const auto history = model_.tokenize_chat_user(text, effort, true);
        committed_.insert(committed_.end(), history.begin(), history.end());
        committed_.insert(committed_.end(), generated.begin(), generated.end());
        const auto close = model_.tokenize_chat_end();
        committed_.insert(committed_.end(), close.begin(), close.end());
        print_turn_stats(result);
        return Outcome::ok;
    }
};

} // namespace

int chat(int argc, char **argv) {
    constexpr auto usage =
        "minfer chat --model MODEL.gguf [--ple TABLE.gguf] [--chat MESSAGE]\n"
        "  [--context N] [--batch N]\n"
        "  [--prefix-slots N (default 4)] [--host-link]\n"
        "Type one message per line; /reset clears the conversation, /exit or /quit leaves.\n";
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << usage;
        return 0;
    }

    std::string path, message;
    bool message_set = false;
    minfer::PlanOptions options;
    options.prefix_slots = 4;
    options.prefix_messages = true;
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
        } else if (key == "--chat") {
            if (message_set)
                throw std::invalid_argument("unknown or repeated option --chat");
            message = value;
            message_set = true;
        } else if (key == "--prefix-slots") {
            const auto n = integer(value);
            if (n > std::numeric_limits<unsigned>::max())
                throw std::invalid_argument("too many prefix slots");
            options.prefix_slots = unsigned(n);
        } else if (!parse_plan_value(key, value, options)) {
            throw std::invalid_argument("unknown option " + std::string(key));
        }
    }
    if (path.empty())
        throw std::invalid_argument("missing --model");
    if (message_set && message.empty())
        throw std::invalid_argument("--chat requires a non-empty message");

    auto instance = load_model(path, options);
    std::cerr << "TP2 " << (instance->link() == minfer::Link::host ? "host" : "P2P")
              << ", context=" << options.context << '\n';
    struct sigaction action {};
    action.sa_handler = handle_shutdown;
    ::sigemptyset(&action.sa_mask);
    ::sigaction(SIGINT, &action, nullptr);
    ::sigaction(SIGTERM, &action, nullptr);
    shutdown_requested = 0;

    Conversation conversation(*instance, options.context);

    if (message_set && conversation.run(message) == Conversation::Outcome::shutdown) {
        log_info("shutting down");
        return 0;
    }

    const bool interactive = ::isatty(STDIN_FILENO);
    for (;;) {
        std::string line;
        if (interactive) {
            bool stop = false, stop_input = false;
            {
                LineInput input;
                auto entered = input.read();
                stop = input.interrupted();
                stop_input = !entered;
                if (entered)
                    line = std::move(*entered);
            }
            if (stop) {
                std::fputc('\n', stderr);
                log_info("shutting down");
                return 0;
            }
            if (stop_input)
                break;
        } else {
            if (!std::getline(std::cin, line))
                break;
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
        }
        if (line == "/exit" || line == "/quit")
            break;
        if (line == "/reset") {
            conversation.reset();
            std::fprintf(stderr, "chat: conversation cleared\n");
            continue;
        }
        if (blank(line))
            continue;
        if (conversation.run(line) == Conversation::Outcome::shutdown) {
            log_info("shutting down");
            return 0;
        }
    }
    return 0;
}

} // namespace minfer::cli
