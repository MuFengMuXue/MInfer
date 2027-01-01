#pragma once

#include "weights/gguf.hpp"
#include "minfer.hpp"
#include <unordered_map>

namespace minfer::model {

struct ChatTemplate;
class Tokenizer {
    friend struct ChatWriter;
    std::unordered_map<std::string, uint32_t> ids, merges, special;
    std::array<std::string, 256> bytes;
    std::vector<std::string> pieces;
    std::vector<uint8_t> reserved;
    const ChatTemplate *format;
    bool metaspace = false, inkling = false;
    std::optional<uint32_t> bos;
    std::array<uint32_t, 256> fallback{};

    void append(std::vector<uint32_t> &out, std::string_view text) const;
    void encode_piece(std::vector<uint32_t> &out, std::string_view text) const;

public:
    bool is_special(uint32_t id) const { return reserved.at(id); }
    const std::string &piece(uint32_t id) const { return pieces.at(id); }
    std::optional<uint32_t> special_id(std::string_view name) const;
    explicit Tokenizer(const Metadata &m);
    std::vector<uint32_t> encode(std::string_view text, bool allow_special = false) const;
    std::vector<uint32_t> chat(std::span<const Message> messages, std::string effort = "high", std::string_view tools = {}) const;
    std::vector<uint32_t> chat_prefix(std::string_view effort = "high") const;
    std::vector<uint32_t> chat_user(std::string_view text, std::string_view effort = "high",
                                    bool history = false) const;
    std::vector<uint32_t> chat_end() const;
};

} // namespace minfer::model
