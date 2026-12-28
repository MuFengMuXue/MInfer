#pragma once

#include "models/chatml.hpp"

namespace minfer::model::q35 {
struct Chat {
    static size_t tools_prefix(ChatWriter &out, std::string_view,
                               std::string_view tools, std::span<const Message> messages) {
        chatml::start(out, "system");
        out.text(R"(# Tools

You have access to the following functions:

<tools>
)");
        out.text(tools);
        out.text(R"(
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

)");
        out.control("<tool_call>");
        out.text(R"(
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
)");
        out.control("</tool_call>");
        out.text(R"(

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within )");
        out.control("<tool_call>");
        out.control("</tool_call>");
        out.text(R"( XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>)");
        const bool system = !messages.empty() &&
            (messages.front().role == "system" || messages.front().role == "developer");
        if (system && !content(messages.front().text).empty())
            out.text("\n\n" + std::string(content(messages.front().text)));
        chatml::finish(out);
        return system ? 1 : 0;
    }

    static std::string parameter(const ToolCall::Parameter &p) {
        // The template applies Jinja's string filter to scalar arguments.
        if (p.json_scalar) {
            if (p.value == "true") return "True";
            if (p.value == "false") return "False";
            if (p.value == "null") return "None";
        }
        return p.value;
    }

    static std::string_view separator(bool first, bool text) {
        return first ? (text ? "\n\n" : "") : "\n";
    }

    static void results(ChatWriter &out, std::span<const Message> messages) {
        chatml::start(out, "user");
        bool first = true;
        for (const auto &msg : messages) {
            if (!first)
                out.text("\n");
            first = false;
            out.control("<tool_response>");
            out.text("\n" + std::string(content(msg.text)) + "\n");
            out.control("</tool_response>");
        }
        chatml::finish(out);
    }

    static void prefix(ChatWriter &, std::string_view) {}

    static std::string_view content(std::string_view text) {
        constexpr auto spaces = " \t\n\r\v\f";
        const auto start = text.find_first_not_of(spaces);
        return start == text.npos ? std::string_view{}
                                  : text.substr(start, text.find_last_not_of(spaces) - start + 1);
    }

    static void check_role(std::string_view role, size_t index) {
        if (role == "system" && index != 0)
            throw std::invalid_argument("Qwen3.5 system message must be first");
    }

    static size_t reasoning_from(std::span<const Message> messages) {
        for (size_t i = messages.size(); i; --i)
            if (messages[i - 1].role == "user")
                return i;
        throw std::invalid_argument("Qwen3.5 chat requires a user message");
    }

    static void reasoning(ChatWriter &out, std::string_view text) {
        out.control("<think>");
        out.text("\n" + std::string(content(text)) + "\n");
        out.control("</think>");
        out.text("\n\n");
    }

    static void assistant(ChatWriter &out, std::string_view effort, bool history) {
        if (history)
            return;
        if (effort == "off") {
            reasoning(out, {});
            return;
        }
        out.control("<think>");
        out.text("\n");
    }
};
inline constexpr auto chat = chatml::ChatML<Chat>::format;
} // namespace minfer::model::q35
