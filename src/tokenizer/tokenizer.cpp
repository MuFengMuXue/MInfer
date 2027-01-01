#include "tokenizer/tokenizer.hpp"
#include "tokenizer/chat.hpp"

#include <algorithm>
#include <queue>
#ifdef MINFER_PCRE2
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <memory>
#endif

namespace minfer::model {
namespace {
enum Category { other, letter, mark, number, whitespace };
constexpr uint32_t boundaries[] = {
#include "tokenizer/unicode.inc"
};

struct Rune {
    size_t start;
    uint32_t code;
    Category kind;
    bool word() const {
        return kind == letter || kind == mark;
    }
    bool newline() const {
        return code == '\r' || code == '\n';
    }
};

std::vector<Rune> decode(std::string_view text) {
    std::vector<Rune> result;
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        uint32_t c = uint8_t(text[i++]);
        if (c >= 128) {
            if (c < 194 || c > 244)
                throw std::invalid_argument("invalid UTF-8 lead byte");
            const unsigned extra = c < 224 ? 1 : (c < 240 ? 2 : 3);
            c &= 0x3f >> extra;
            for (unsigned j = 0; j < extra; ++j) {
                if (i == text.size() || (text[i] & 0xc0) != 0x80)
                    throw std::invalid_argument("invalid UTF-8 sequence");
                c = (c << 6) | (text[i++] & 63);
            }
            if ((extra == 2 && c < 2048) || (extra == 3 && c < 65536) || (c >= 0xd800 && c <= 0xdfff) ||
                c > 0x10ffff)
                throw std::invalid_argument("invalid Unicode scalar");
        }
        const auto it = std::ranges::upper_bound(boundaries, (c << 3) | 7);
        result.push_back({start, c, Category(it[-1] & 7)});
    }
    return result;
}

// Qwen4 and Qwen35 use the same pre-tokenization pattern.
size_t next_piece(std::string_view text, const std::vector<Rune> &r, size_t i) {
    const size_t n = r.size();
    if (r[i].code == '\'') {
        const auto tail = text.substr(r[i].start + 1);
        for (std::string_view suffix : {"s", "t", "re", "ve", "m", "ll", "d"}) {
            if (tail.size() >= suffix.size() && std::equal(suffix.begin(), suffix.end(), tail.begin(),
                                                           [](char a, char b) { return a == (b | 32); }))
                return i + 1 + suffix.size();
        }
    }
    if (r[i].word() || (!r[i].newline() && r[i].kind != number && i + 1 < n && r[i + 1].word())) {
        ++i;
        while (i < n && r[i].word())
            ++i;
        return i;
    }
    if (r[i].kind == number)
        return i + 1;
    if (r[i].kind == other || (r[i].code == ' ' && i + 1 < n && r[i + 1].kind == other)) {
        ++i;
        while (i < n && r[i].kind == other)
            ++i;
        while (i < n && r[i].newline())
            ++i;
        return i;
    }
    size_t end = i, newline = 0;
    while (end < n && r[end].kind == whitespace) {
        if (r[end].newline())
            newline = end + 1;
        ++end;
    }
    if (newline)
        return newline;
    return end < n && end > i + 1 ? end - 1 : end;
}
} // namespace

Tokenizer::Tokenizer(const Metadata &m) : format(&chat_template(m)) {
    const auto pre = m.strings.find("tokenizer.ggml.pre");
    const auto model = m.strings.find("tokenizer.ggml.model");
    metaspace = model != m.strings.end() && model->second == "gemma4";
    inkling = pre != m.strings.end() && pre->second == "inkling2";
    if ((!metaspace && !inkling && (pre == m.strings.end() || (pre->second != "qwen35" && pre->second != "qwen4"))) ||
        m.tokens.empty() || m.merges.empty() || !m.arrays.contains("tokenizer.ggml.token_type"))
        throw std::runtime_error("missing or unsupported BPE vocabulary");
    const auto &types = m.arrays.at("tokenizer.ggml.token_type");
    if (types.size() != m.tokens.size() || m.number("tokenizer.ggml.eos_token_id") >= types.size())
        throw std::runtime_error("invalid tokenizer metadata");
    for (size_t i = 0; i < m.tokens.size(); ++i) {
        const auto &token = m.tokens[i];
        if (types[i] == 3 || types[i] == 4) {
            if (token.empty())
                throw std::runtime_error("empty special token");
            special.emplace(token, i);
        } else if (types[i] == 1) {
            ids.emplace(token, i);
        }
    }
    for (size_t i = 0; i < m.merges.size(); ++i)
        merges.emplace(m.merges[i], i);
    reserved.reserve(types.size());
    for (auto type : types)
        reserved.push_back(type != 1 && !(metaspace && type == 6));
    pieces = m.tokens;
    if (metaspace || inkling) {
        if (m.number("tokenizer.ggml.add_bos_token")) {
            const auto id = m.number("tokenizer.ggml.bos_token_id");
            if (id >= types.size() || types[id] != 3)
                throw std::runtime_error("invalid BOS token");
            bos = uint32_t(id);
        }
    }
    if (metaspace) {
        constexpr auto hex = "0123456789ABCDEF";
        for (unsigned i = 0; i < 256; ++i)
            bytes[i] = {'<', '0', 'x', hex[i / 16], hex[i % 16], '>'};
        std::array<bool, 256> seen{};
        for (size_t i = 0; i < pieces.size(); ++i) {
            auto &piece = pieces[i];
            if (types[i] == 6) {
                const auto it = std::ranges::find(bytes, piece);
                if (it == bytes.end() || seen[it - bytes.begin()])
                    throw std::runtime_error("invalid byte fallback");
                const auto b = it - bytes.begin();
                seen[b] = true;
                fallback[b] = i;
                piece.assign(1, char(b));
            } else if (types[i] == 1) {
                for (size_t j = 0; (j = piece.find("▁", j)) != piece.npos; ++j)
                    piece.replace(j, 3, 1, ' ');
            }
        }
        if (std::ranges::find(seen, false) != seen.end())
            throw std::runtime_error("incomplete byte fallback");
        return;
    }
    std::array<char, 512> reverse{};
    unsigned next = 256;
    for (unsigned b = 0; b < 256; ++b) {
        unsigned c = b;
        if (b < 33 || (b > 126 && b < 161) || b == 173)
            c = next++;
        reverse[c] = char(b);
        if (c < 128)
            bytes[b] = char(c);
        else
            bytes[b] = {char(192 | (c >> 6)), char(128 | (c & 63))};
        if (!ids.contains(bytes[b]))
            throw std::runtime_error("missing byte token " + std::to_string(b));
    }
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (types[i] != 1)
            continue;
        std::string raw;
        for (auto rune : decode(pieces[i])) {
            if (rune.code >= reverse.size())
                throw std::runtime_error("invalid byte vocabulary");
            raw += reverse[rune.code];
        }
        pieces[i] = std::move(raw);
    }
}

std::optional<uint32_t> Tokenizer::special_id(std::string_view name) const {
    const auto it = special.find(std::string(name));
    if (it == special.end())
        return std::nullopt;
    return it->second;
}

void Tokenizer::encode_piece(std::vector<uint32_t> &out, std::string_view text) const {
    struct Part {
        std::string value;
        size_t prev, next;
    };
    struct Pair {
        uint32_t priority;
        size_t left, right, size;
        auto operator<=>(const Pair &) const = default;
    };
    std::vector<Part> parts;
    parts.reserve(text.size());
    if (metaspace) {
        // BPE starts with Unicode scalars. Use bytes only for unknown final pieces.
        for (size_t i = 0; i < text.size();) {
            const auto first = i++;
            while (i < text.size() && (uint8_t(text[i]) & 0xc0) == 0x80)
                ++i;
            const size_t index = parts.size();
            parts.push_back({text[first] == ' ' ? "▁" : std::string(text.substr(first, i - first)),
                             index ? index - 1 : text.size(), index + 1});
        }
    } else {
        for (size_t i = 0; i < text.size(); ++i)
            parts.push_back({bytes[uint8_t(text[i])], i ? i - 1 : text.size(), i + 1});
    }
    if (inkling) {
        std::string whole;
        for (const auto &part : parts)
            whole += part.value;
        if (auto it = ids.find(whole); it != ids.end()) {
            out.push_back(it->second);
            return;
        }
    }
    std::priority_queue<Pair, std::vector<Pair>, std::greater<>> pending;
    auto queue = [&](size_t left) {
        if (left >= parts.size() || parts[left].next >= parts.size())
            return;
        const size_t right = parts[left].next;
        const auto &a = parts[left].value;
        const auto &b = parts[right].value;
        auto it = merges.find(a + " " + b);
        if (it != merges.end())
            pending.push({it->second, left, right, a.size() + b.size()});
    };
    for (size_t i = 0; i < parts.size(); ++i)
        queue(i);
    while (!pending.empty()) {
        auto pair = pending.top();
        pending.pop();
        auto &a = parts[pair.left];
        auto &b = parts[pair.right];
        if (a.value.empty() || b.value.empty() || a.next != pair.right ||
            a.value.size() + b.value.size() != pair.size)
            continue;
        a.value += b.value;
        b.value.clear();
        a.next = b.next;
        if (a.next < parts.size())
            parts[a.next].prev = pair.left;
        queue(a.prev);
        queue(pair.left);
    }
    for (auto &p : parts) {
        if (p.value.empty())
            continue;
        if (const auto it = ids.find(p.value); it != ids.end())
            out.push_back(it->second);
        else if (metaspace)
            for (unsigned char byte : p.value)
                out.push_back(fallback[byte]);
        else
            throw std::runtime_error("missing merged token");
    }
}

void Tokenizer::append(std::vector<uint32_t> &out, std::string_view text) const {
    if (inkling) {
#ifdef MINFER_PCRE2
        static const auto pattern = [] {
            constexpr auto words =
                R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
                R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
                R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
            int error;
            PCRE2_SIZE offset;
            auto *code = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(words), PCRE2_ZERO_TERMINATED,
                                       PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr);
            if (!code)
                throw std::runtime_error("invalid inkling2 pre-tokenizer");
            return std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)>(code, pcre2_code_free);
        }();
        std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
            pcre2_match_data_create_from_pattern(pattern.get(), nullptr), pcre2_match_data_free);
        if (!match)
            throw std::bad_alloc();
        for (size_t pos = 0; pos < text.size();) {
            // Validate UTF-8 once. Each subsequent match starts on a scalar boundary.
            if (pcre2_match(pattern.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(), pos,
                            PCRE2_ANCHORED | (pos ? PCRE2_NO_UTF_CHECK : 0), match.get(), nullptr) < 1)
                throw std::invalid_argument("inkling2 pre-tokenization failed");
            const auto end = pcre2_get_ovector_pointer(match.get())[1];
            encode_piece(out, text.substr(pos, end - pos));
            pos = end;
        }
        return;
#else
        throw std::runtime_error("inkling2 requires a build with PCRE2");
#endif
    }
    auto runes = decode(text);
    if (metaspace) {
        while (!text.empty()) {
            const bool newline = text.front() == '\n';
            const auto n = newline ? text.find_first_not_of('\n') : text.find('\n');
            const auto part = text.substr(0, n);
            if (newline && ids.contains(std::string(part)))
                out.push_back(ids.at(std::string(part)));
            else
                encode_piece(out, part);
            text.remove_prefix(part.size());
        }
        return;
    }
    for (size_t i = 0; i < runes.size();) {
        auto j = next_piece(text, runes, i);
        const auto end = j < runes.size() ? runes[j].start : text.size();
        encode_piece(out, text.substr(runes[i].start, end - runes[i].start));
        i = j;
    }
}

std::vector<uint32_t> Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<uint32_t> out;
    if (bos && !(allow_special && text.starts_with(pieces[*bos])))
        out.push_back(*bos);
    while (allow_special && !text.empty()) {
        size_t start = text.npos, size = 0;
        uint32_t id = 0;
        for (const auto &[s, value] : special) {
            auto pos = text.find(s);
            if (pos < start || (pos == start && s.size() > size)) {
                start = pos;
                size = s.size();
                id = value;
            }
        }
        if (start == text.npos)
            break;
        append(out, text.substr(0, start));
        out.push_back(id);
        text.remove_prefix(start + size);
    }
    append(out, text);
    return out;
}

void ChatWriter::text(std::string_view value) {
    tokenizer.append(tokens, value);
}

void ChatWriter::control(std::string_view marker) {
    if (auto id = tokenizer.special_id(marker)) {
        tokens.push_back(*id);
        return;
    }
    // Some vocabularies encode template markers as ordinary pieces.
    const auto before = tokens.size();
    text(marker);
    if (tokens.size() == before)
        throw std::runtime_error("missing chat token " + std::string(marker));
}

std::vector<uint32_t> Tokenizer::chat_prefix(std::string_view effort) const {
    ChatWriter out{*this, {}};
    format->prefix(out, effort);
    return std::move(out.tokens);
}

std::vector<uint32_t> Tokenizer::chat_user(std::string_view text, std::string_view effort,
                                          bool history) const {
    ChatWriter out{*this, {}};
    format->user(out, text, effort, history);
    return std::move(out.tokens);
}

std::vector<uint32_t> Tokenizer::chat_end() const {
    ChatWriter out{*this, {}};
    format->end(out);
    return std::move(out.tokens);
}

std::vector<uint32_t> Tokenizer::chat(std::span<const Message> messages, std::string effort, std::string_view tools) const {
    ChatWriter out{*this, {}};
    format->conversation(out, messages, effort, tools);
    return std::move(out.tokens);
}
} // namespace minfer::model

namespace minfer {

std::vector<uint32_t> tokenize(const std::filesystem::path &file, std::string_view text,
                               bool allow_special) {
    model::Tokenizer tokenizer(model::parse_gguf(file, 0, true).meta);
    return tokenizer.encode(text, allow_special);
}

std::vector<uint32_t> tokenize_chat(const std::filesystem::path &file, std::span<const Message> messages,
                                    std::string effort) {
    model::Tokenizer tokenizer(model::parse_gguf(file, 0, true).meta);
    return tokenizer.chat(messages, std::move(effort));
}

} // namespace minfer
