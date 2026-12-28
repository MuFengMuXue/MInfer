#pragma once

#include "tokenizer/chat.hpp"
#include <stdexcept>

namespace minfer::model::chatml {
inline void check_effort(std::string_view effort) {
    if (effort != "high" && effort != "low" && effort != "xhigh" && effort != "off")
        throw std::invalid_argument("unknown reasoning effort");
}

inline void start(ChatWriter &out, std::string_view role) {
    out.control("<|im_start|>");
    out.text(std::string(role) + "\n");
}

inline void finish(ChatWriter &out) {
    out.control("<|im_end|>");
    out.text("\n");
}

// Full prompts and incremental turns share the same message boundaries.
template<class Format>
struct ChatML {
    static void prefix(ChatWriter &out, std::string_view effort) {
        check_effort(effort);
        Format::prefix(out, effort);
    }

    static void user(ChatWriter &out, std::string_view text, std::string_view effort, bool history) {
        check_effort(effort);
        start(out, "user");
        out.text(Format::content(text));
        finish(out);
        start(out, "assistant");
        Format::assistant(out, effort, history);
    }

    static void conversation(ChatWriter &out, std::span<const Message> messages,
                             std::string_view effort, std::string_view tools) {
        check_effort(effort);
        const size_t reasoning_from = Format::reasoning_from(messages);
        size_t first = 0;
        if (tools.empty())
            prefix(out, effort);
        else
            first = Format::tools_prefix(out, effort, tools, messages);
        for (size_t i = first; i < messages.size(); ++i) {
            const auto &msg = messages[i];
            const auto role = msg.role == "developer" ? "system" : msg.role;
            if (role == "tool") {
                const auto begin = i;
                while (i + 1 < messages.size() && messages[i + 1].role == "tool")
                    ++i;
                Format::results(out, messages.subspan(begin, i - begin + 1));
                continue;
            }
            if (role != "system" && role != "user" && role != "assistant")
                throw std::invalid_argument("unsupported text role " + role);
            Format::check_role(role, i);
            start(out, role);
            if (role == "assistant" && i >= reasoning_from)
                Format::reasoning(out, msg.reasoning);
            auto content = Format::content(msg.text);
            out.text(content);
            bool first_call = true;
            for (const auto &call : msg.calls) {
                out.text(Format::separator(first_call, !content.empty()));
                first_call = false;
                out.control("<tool_call>");
                std::string body = "\n<function=" + call.name + ">\n";
                for (const auto &param : call.parameters)
                    body += "<parameter=" + param.name + ">\n" + Format::parameter(param) + "\n</parameter>\n";
                out.text(body + "</function>\n");
                out.control("</tool_call>");
            }
            finish(out);
        }
        start(out, "assistant");
        Format::assistant(out, effort, false);
    }

    static constexpr ChatTemplate format{prefix, user, finish, conversation};
};
} // namespace minfer::model::chatml
