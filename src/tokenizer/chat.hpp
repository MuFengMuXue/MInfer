#pragma once

#include "minfer.hpp"

namespace minfer::model {
class Tokenizer;
struct Metadata;

// Only template markers may resolve to special tokens. Message text always
// goes through ordinary BPE, even when it contains a literal marker.
struct ChatWriter {
    const Tokenizer &tokenizer;
    std::vector<uint32_t> tokens;
    void text(std::string_view value);
    void control(std::string_view marker);
};

struct ChatTemplate {
    void (*prefix)(ChatWriter &, std::string_view effort);
    void (*user)(ChatWriter &, std::string_view text, std::string_view effort, bool history);
    void (*end)(ChatWriter &);
    void (*conversation)(ChatWriter &, std::span<const Message>, std::string_view effort, std::string_view tools);
};

const ChatTemplate &chat_template(const Metadata &meta);
} // namespace minfer::model
