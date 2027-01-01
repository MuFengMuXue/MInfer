#pragma once

#include "models/muse_glimmer/config.hpp"
#include <ctime>

namespace minfer::model::muse_glimmer {
namespace {
void end(ChatWriter &out) {
    out.control("<|eot|>");
}

void begin(ChatWriter &out, std::string_view effort, std::string_view system = {}) {
    unsigned strength;
    if (effort == "off" || effort == "low")
        strength = 8;
    else if (effort == "medium")
        strength = 32;
    else if (effort == "high")
        strength = 256;
    else if (effort == "xhigh")
        strength = 512;
    else
        throw std::invalid_argument("unknown reasoning effort");

    const auto now = std::time(nullptr);
    std::tm local{};
    char date[11];
    if (!localtime_r(&now, &local) || !std::strftime(date, sizeof(date), "%Y-%m-%d", &local))
        throw std::runtime_error("cannot format current date");
    out.control("<|begin_of_text|>");
    out.control("<|start|>");
    out.text("system");
    out.control("<|message|>");
    std::string prompt = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                         "Knowledge cutoff: 2026-02-28.\n\nCurrent date: ";
    prompt += date;
    prompt += ".\n\n";
    if (!system.empty())
        prompt += std::string(system) + "\n\n";
    prompt += "Reasoning strength: " + std::to_string(strength) + R"(.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".)";
    out.text(prompt);
    end(out);
}

void user(ChatWriter &out, std::string_view text, std::string_view effort, bool history) {
    out.control("<|start|>");
    out.text("user");
    out.control("<|message|>");
    out.text(text);
    end(out);
    out.control("<|start|>");
    if (history || effort == "off") {
        out.text("assistant to=user");
        out.control("<|message|>");
    } else {
        out.text("assistant");
    }
}

void conversation(ChatWriter &out, std::span<const Message> messages, std::string_view effort,
                  std::string_view tools) {
    if (!tools.empty())
        throw std::invalid_argument("Glimmer tools are not supported");
    for (const auto &msg : messages)
        if (!msg.calls.empty())
            throw std::invalid_argument("Glimmer tool calls are not supported");
    std::string_view system;
    if (!messages.empty() && (messages.front().role == "system" || messages.front().role == "developer")) {
        system = messages.front().text;
        messages = messages.subspan(1);
    }
    if (messages.size() % 2 == 0)
        throw std::invalid_argument("Glimmer requires a final user turn");
    begin(out, effort, system);
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role != (i % 2 ? "assistant" : "user"))
            throw std::invalid_argument("Glimmer requires alternating user and assistant turns");
        if (i % 2) {
            out.text(messages[i].text);
            end(out);
        } else {
            user(out, messages[i].text, effort, i + 1 < messages.size());
        }
    }
}
} // namespace

constinit const ChatTemplate chat{
    [](ChatWriter &out, std::string_view effort) { begin(out, effort); }, user, end, conversation};
} // namespace minfer::model::muse_glimmer
