#pragma once

#include "minfer.hpp"
#include "server/grammar.hpp"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <map>
#include <set>

namespace minfer::server::tools {
using json = nlohmann::json;

inline void require(bool ok, const char *message) {
    if (!ok)
        throw std::invalid_argument(message);
}

inline bool name_ok(std::string_view name) {
    return !name.empty() && name.find_first_of("<>\r\n\0", 0, 5) == name.npos;
}

inline std::string field(const json &obj, const char *key) {
    require(obj.contains(key) && obj.at(key).is_string() &&
                !obj.at(key).get_ref<const std::string &>().empty(),
            "missing or invalid tool field");
    return obj.at(key).get<std::string>();
}

inline const json &function(const json &item) {
    require(field(item, "type") == "function" && item.contains("function") &&
                item.at("function").is_object(),
            "expected a function tool");
    const auto &fn = item.at("function");
    const auto name = field(fn, "name");
    require(name.size() <= 64 &&
                name.find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == name.npos,
            "invalid function name");
    return fn;
}

// Resolve a complete run of tool results before rendering either model's template.
inline void history(const json &items, std::vector<Message> &messages) {
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto &item = items[i];
        auto &msg = messages[i];
        require(msg.role != "tool", "unmatched tool result");
        if (!item.contains("tool_calls") || item["tool_calls"].is_null())
            continue;
        const auto &calls = item["tool_calls"];
        require(msg.role == "assistant" && calls.is_array(), "invalid assistant tool_calls");
        std::map<std::string, size_t> positions;
        for (const auto &entry : calls) {
            const auto &fn = function(entry);
            require(positions.emplace(field(entry, "id"), msg.calls.size()).second,
                    "duplicate tool call id");
            ToolCall call{field(fn, "name"), {}};
            require(fn.contains("arguments"), "missing function arguments");
            auto args = fn["arguments"];
            if (args.is_string())
                args = json::parse(args.get_ref<const std::string &>(), nullptr, false);
            require(args.is_object(), "function arguments must encode an object");
            for (const auto &[key, val] : args.items()) {
                require(name_ok(key), "invalid parameter name");
                call.parameters.push_back({key, val.is_string() ? val.get<std::string>() : val.dump(),
                                           val.is_boolean() || val.is_null()});
            }
            msg.calls.push_back(std::move(call));
        }
        std::vector<Message> ordered(calls.size());
        const size_t first = i + 1;
        for (size_t j = 0; j < calls.size(); ++j) {
            ++i;
            require(i < messages.size() && messages[i].role == "tool", "missing tool result");
            const auto it = positions.find(field(items[i], "tool_call_id"));
            require(it != positions.end(), "unknown or duplicate tool_call_id");
            ordered[it->second] = std::move(messages[i]);
            positions.erase(it);
        }
        std::move(ordered.begin(), ordered.end(), messages.begin() + first);
    }
}

inline bool type_matches(const json &value, const json &type) {
    if (type.is_array())
        return std::ranges::any_of(type, [&](const auto &t) { return type_matches(value, t); });
    return (type == "string" && value.is_string()) || (type == "number" && value.is_number()) ||
           (type == "integer" && value.is_number_integer()) || (type == "boolean" && value.is_boolean()) ||
           (type == "object" && value.is_object()) || (type == "array" && value.is_array()) ||
           (type == "null" && value.is_null());
}

inline void check_schema(const json &schema, unsigned depth = 0) {
    require(depth <= 64 && schema.is_object(), "invalid or excessively nested parameter schema");
    if (schema.contains("properties")) {
        require(schema["properties"].is_object(), "properties must be an object");
        for (const auto &[key, sub] : schema["properties"].items()) {
            require(name_ok(key), "invalid parameter name");
            check_schema(sub, depth + 1);
        }
    }
    if (schema.contains("items"))
        check_schema(schema["items"], depth + 1);
    if (schema.contains("required")) {
        require(schema["required"].is_array(), "required must be an array");
        for (const auto &key : schema["required"])
            require(key.is_string(), "required must contain parameter names");
    }
    if (schema.contains("enum")) {
        require(schema["enum"].is_array() && !schema["enum"].empty(), "expected nonempty enum");
    }
    if (!schema.contains("type"))
        return;
    auto known = [](const json &t) {
        return t == "string" || t == "number" || t == "integer" || t == "boolean" || t == "object" ||
               t == "array" || t == "null";
    };
    const auto &type = schema["type"];
    require(known(type) || (type.is_array() && !type.empty() && std::ranges::all_of(type, known)),
            "invalid parameter type");
    if (schema.contains("enum"))
        for (const auto &v : schema["enum"])
            require(type_matches(v, type), "enum value does not match parameter type");
}

inline bool valid(const json &value, const json &schema) {
    if (!schema.is_object() || (schema.contains("type") && !type_matches(value, schema["type"])))
        return false;
    if (schema.contains("enum") &&
        (!schema["enum"].is_array() || std::ranges::find(schema["enum"], value) == schema["enum"].end()))
        return false;
    if (value.is_array() && schema.contains("items"))
        for (const auto &v : value)
            if (!valid(v, schema["items"]))
                return false;
    if (!value.is_object())
        return true;
    if (schema.contains("required")) {
        if (!schema["required"].is_array())
            return false;
        for (const auto &key : schema["required"])
            if (!key.is_string() || !value.contains(key.get_ref<const std::string &>()))
                return false;
    }
    for (const auto &[key, v] : value.items()) {
        if (schema.contains("properties") && schema["properties"].contains(key)) {
            if (!valid(v, schema["properties"][key]))
                return false;
        } else if (schema.contains("additionalProperties") && schema["additionalProperties"] == false)
            return false;
    }
    return true;
}

inline void skip_space(std::string_view &s) {
    s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \t\n\r")));
}

inline bool consume(std::string_view &s, std::string_view tag) {
    if (!s.starts_with(tag))
        return false;
    s.remove_prefix(tag.size());
    return true;
}

inline std::string read_name(std::string_view &s) {
    const auto end = s.find('>');
    if (end == s.npos || !name_ok(s.substr(0, end)))
        return {};
    std::string name(s.substr(0, end));
    s.remove_prefix(end + 1);
    return name;
}

struct Turn final : DecodeConstraint {
    Grammar grammar;
    bool constrained{}, mandatory{}, thinking{};
    uint32_t think_end{};
    std::map<std::string, json> schemas;
    bool parallel = true;
    uint32_t open{}, close{};
    std::string tail;
    std::vector<std::pair<size_t, uint32_t>> markers;
    json calls = json::array();
    unsigned ticks{};

    std::string configure(const json &body) {
        const auto choice = body.find("tool_choice");
        std::string named;
        std::set<std::string> strict, seen;
        if (choice != body.end() && !choice->is_null()) {
            if (choice->is_object())
                named = field(function(*choice), "name");
            else
                require(*choice == "auto" || *choice == "none" || *choice == "required",
                        "unsupported tool_choice");
            mandatory = !named.empty() || *choice == "required";
        }
        if (body.contains("parallel_tool_calls") && !body["parallel_tool_calls"].is_null()) {
            require(body["parallel_tool_calls"].is_boolean(), "parallel_tool_calls must be boolean");
            parallel = body["parallel_tool_calls"].get<bool>();
        }
        std::string signatures;
        if (!body.contains("tools") || body["tools"].is_null()) {
            require(!mandatory, "tool_choice requires tools");
            return signatures;
        }
        require(body["tools"].is_array(), "tools must be an array");
        for (const auto &item : body["tools"]) {
            const auto &fn = function(item);
            const auto name = field(fn, "name");
            require(seen.insert(name).second, "duplicate function");
            require(!fn.contains("strict") || fn["strict"].is_null() || fn["strict"].is_boolean(),
                    "strict must be boolean");
            auto schema = fn.value("parameters", json::object());
            check_schema(schema);
            require(!schema.contains("type") || schema["type"] == "object", "expected object parameters");
            require(!fn.contains("description") || fn["description"].is_string(),
                    "invalid function description");
            if (!named.empty() && name != named)
                continue;
            if (fn.contains("strict") && fn["strict"] == true)
                strict.insert(name);
            schemas.emplace(name, std::move(schema));
            if (!signatures.empty())
                signatures += '\n';
            signatures += item.dump();
        }
        require(!mandatory || !schemas.empty(), "tool_choice requires a declared function");
        if (choice != body.end() && *choice == "none") {
            schemas.clear();
            signatures.clear();
        } else if (mandatory || !strict.empty()) {
            grammar.compile(schemas, strict);
            constrained = true;
        }
        return signatures;
    }

    uint32_t adjust(uint32_t token, bool eos) const override {
        if (mandatory && markers.empty())
            return thinking ? (eos ? think_end : token) : open;
        if (active_body() && grammar.complete())
            return close;
        return token;
    }

    bool active_body() const { return constrained && markers.size() % 2; }

    bool active() const override {
        return constrained && !markers.empty() && !(active_body() && grammar.complete());
    }

    bool allows(uint32_t id, std::string_view piece, bool special, bool eos) const override {
        if (!active_body())
            return eos || (parallel && id == open);
        return !special && !eos && grammar.accepts(piece);
    }

    // Only actual special tokens delimit calls. Keep the entire candidate suffix
    // private until the engine reports a natural stop and all calls validate.
    bool hold(uint32_t token, std::string_view piece) {
        if (schemas.empty())
            return false;
        if (markers.empty() && (token != open || ticks % 2)) {
            ticks += std::count(piece.begin(), piece.end(), char(96));
            return false;
        }
        if (constrained) {
            if (token == open)
                grammar.reset();
            else if (token != close)
                grammar.consume(piece);
        }
        if (token == open || token == close)
            markers.emplace_back(tail.size(), token);
        tail.append(piece);
        return true;
    }

    json parse_call(std::string_view s) const {
        skip_space(s);
        if (!consume(s, "<function="))
            return nullptr;
        auto name = read_name(s);
        auto it = schemas.find(name);
        if (it == schemas.end())
            return nullptr;
        const auto &schema = it->second;
        json args = json::object();
        skip_space(s);
        while (consume(s, "<parameter=")) {
            auto key = read_name(s);
            // Constrained JSON strings can contain a literal end tag but
            // never a raw newline. The grammar puts the delimiter on its own line.
            auto end = s.find(constrained ? "\n</parameter>" : "</parameter>");
            if (constrained && end != s.npos)
                ++end;
            if (key.empty() || args.contains(key) || end == s.npos)
                return nullptr;
            auto raw = s.substr(0, end);
            s.remove_prefix(end + sizeof("</parameter>") - 1);
            skip_space(s);
            if (raw.starts_with('\n'))
                raw.remove_prefix(1);
            if (raw.ends_with('\n'))
                raw.remove_suffix(1);
            const bool known = schema.contains("properties") && schema["properties"].contains(key);
            static const json empty = json::object();
            const auto &prop = known ? schema["properties"][key] : empty;
            json value = std::string(raw);
            if (raw == "null" && prop.contains("type") && valid(nullptr, prop)) {
                value = nullptr;
            } else if (!prop.contains("type") || !type_matches(value, prop["type"])) {
                auto parsed = json::parse(raw, nullptr, false);
                if (!parsed.is_discarded())
                    value = std::move(parsed);
                else if (prop.contains("type") && prop["type"] == "boolean" &&
                         (raw == "True" || raw == "False"))
                    value = raw == "True";
                else if (raw == "None" && prop.contains("type") && type_matches(nullptr, prop["type"]))
                    value = nullptr;
            }
            args[key] = std::move(value);
        }
        if (!consume(s, "</function>"))
            return nullptr;
        skip_space(s);
        if (!s.empty() || !valid(args, schema))
            return nullptr;
        // A raw string parameter may end on a malformed UTF-8 sequence.
        try {
            return {{"name", name}, {"arguments", args.dump()}};
        } catch (const json::type_error &) {
            return nullptr;
        }
    }

    bool finish(int request_id) {
        if (markers.empty() || markers.size() % 2 || (!parallel && markers.size() > 2))
            return false;
        json group = json::array();
        const std::string_view text(tail);
        for (size_t i = 0; i < markers.size(); i += 2) {
            auto [begin, a] = markers[i];
            auto [end, b] = markers[i + 1];
            if (a != open || b != close)
                return false;
            auto body = text.substr(begin, end - begin);
            auto rest =
                text.substr(end, (i + 2 < markers.size() ? markers[i + 2].first : text.size()) - end);
            if (!consume(body, "<tool_call>") || !consume(rest, "</tool_call>"))
                return false;
            skip_space(rest);
            if (!rest.empty())
                return false;
            auto fn = parse_call(body);
            if (fn.is_null())
                return false;
            auto id = "call_" + std::to_string(request_id) + "_" + std::to_string(i / 2);
            group.push_back({{"id", id}, {"type", "function"}, {"function", std::move(fn)}});
        }
        calls = std::move(group);
        return true;
    }
};
} // namespace minfer::server::tools
