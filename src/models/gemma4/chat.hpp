#pragma once

#include "models/gemma4/config.hpp"
#include <stdexcept>

namespace minfer::model::gemma4 {
namespace {
std::string_view trim(std::string_view text) {
    constexpr auto spaces = " \t\n\r\v\f";
    const auto first = text.find_first_not_of(spaces);
    return first == text.npos ? std::string_view{}
                              : text.substr(first, text.find_last_not_of(spaces) - first + 1);
}

void end(ChatWriter &out) {
    out.control("<turn|>");
    out.text("\n");
}

bool thinking(std::string_view effort) {
    if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh")
        throw std::invalid_argument("unknown reasoning effort");
    return effort != "off";
}

void begin(ChatWriter &out, std::string_view effort, const Message *system) {
    out.control("<bos>");
    if (!thinking(effort) && !system)
        return;
    out.control("<|turn>");
    out.text("system\n");
    if (thinking(effort)) {
        out.control("<|think|>");
        out.text("\n");
    }
    if (system)
        out.text(trim(system->text));
    end(out);
}

void user(ChatWriter &out, std::string_view text, std::string_view effort, bool history) {
    out.control("<|turn>");
    out.text("user\n");
    out.text(trim(text));
    end(out);
    out.control("<|turn>");
    out.text("model\n");
    if (!thinking(effort) && !history) {
        out.control("<|channel>");
        out.text("thought\n");
        out.control("<channel|>");
    }
}

void conversation(ChatWriter &out, std::span<const Message> messages,
                  std::string_view effort, std::string_view tools) {
    if (!tools.empty())
        throw std::invalid_argument("Gemma 4 tools are not supported");
    for (const auto &message : messages)
        if (!message.calls.empty())
            throw std::invalid_argument("Gemma 4 tool calls are not supported");
    const bool system = !messages.empty() &&
        (messages.front().role == "system" || messages.front().role == "developer");
    begin(out, effort, system ? &messages.front() : nullptr);
    if (system)
        messages = messages.subspan(1);
    if (messages.size() % 2 == 0)
        throw std::invalid_argument("Gemma 4 requires a final user turn");
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto &message = messages[i];
        if (message.role != (i % 2 ? "assistant" : "user"))
            throw std::invalid_argument("Gemma 4 expects alternating user and assistant turns");
        if (i % 2 == 0) {
            user(out, message.text, effort, i + 1 < messages.size());
            continue;
        }
        // Previous thought channels are not part of the assistant response.
        std::string_view rest = message.text;
        std::string answer;
        while (!rest.empty()) {
            const auto close = rest.find("<channel|>");
            const auto part = rest.substr(0, close);
            answer += part.substr(0, part.find("<|channel>"));
            if (close == rest.npos)
                break;
            rest.remove_prefix(close + std::string_view("<channel|>").size());
        }
        out.text(trim(answer));
        end(out);
    }
}
} // namespace

constinit const ChatTemplate chat{
    [](ChatWriter &out, std::string_view effort) { begin(out, effort, nullptr); },
    user, end, conversation};
} // namespace minfer::model::gemma4
