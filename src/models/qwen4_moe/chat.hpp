#pragma once

#include "models/chatml.hpp"

namespace minfer::model::q4 {
struct Chat {
    static size_t tools_prefix(ChatWriter &out, std::string_view effort,
                               std::string_view tools, std::span<const Message>) {
        chatml::start(out, "system");
        out.text("Reasoning effort is set to " + std::string(effort) + ".\n\n");
        out.text(R"(# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
)");
        out.text(tools);
        out.text(R"(
</tools>

If you choose to call a function, use exactly this format:
)");
        out.control("<tool_call>");
        out.text(R"(
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
)");
        out.control("</tool_call>");
        chatml::finish(out);
        return 0;
    }

    static const std::string &parameter(const ToolCall::Parameter &p) { return p.value; }

    static std::string_view separator(bool, bool) { return {}; }

    static void results(ChatWriter &out, std::span<const Message> messages) {
        for (const auto &msg : messages) {
            chatml::start(out, "tool");
            out.text(msg.text + "\n");
            chatml::finish(out);
        }
    }

    static void prefix(ChatWriter &out, std::string_view effort) {
        out.control("<|im_start|>");
        out.text("system\nReasoning effort is set to " + std::string(effort) + ".");
        chatml::finish(out);
    }

    static std::string_view content(std::string_view text) { return text; }
    static void check_role(std::string_view, size_t) {}
    static size_t reasoning_from(std::span<const Message>) { return 0; }

    static void reasoning(ChatWriter &out, std::string_view text) {
        out.control("<think>");
        out.text(text);
        out.control("</think>");
    }

    static void assistant(ChatWriter &out, std::string_view effort, bool) {
        out.control("<think>");
        if (effort == "off")
            out.control("</think>");
    }
};
inline constexpr auto chat = chatml::ChatML<Chat>::format;
} // namespace minfer::model::q4
