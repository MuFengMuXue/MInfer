#pragma once

#include "nlohmann/json.hpp"
#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace minfer::server::tools {

// A byte NFA for the body between two actual tool-call tokens. A BPE
// piece may cross several literals or end partway through a UTF-8 scalar.
class Grammar {
    using Json = nlohmann::json;
    struct Edge {
        unsigned lo, hi, to; // 256 denotes an epsilon transition
    };
    std::vector<std::vector<Edge>> graph;
    std::vector<unsigned> current;
    unsigned end{};
    std::array<bool, 256> first{};

    // Most syntax positions admit only one leading byte. Reject the rest
    // of the vocabulary without allocating any temporary NFA states.
    void update_first() {
        first.fill(false);
        for (auto id : current)
            for (auto e : graph[id])
                for (unsigned i = e.lo; i <= e.hi && i < 256; ++i)
                    first[i] = true;
    }

    static void check(bool condition, const char *why) {
        if (!condition)
            throw std::invalid_argument(why);
    }
    unsigned node() {
        check(graph.size() < 65536, "tool grammar is too large");
        graph.emplace_back();
        return graph.size() - 1;
    }
    void edge(unsigned a, unsigned b, unsigned lo = 256, unsigned hi = 256) {
        graph[a].push_back({lo, hi, b});
    }
    unsigned literal(unsigned a, std::string_view s) {
        for (unsigned char c : s) {
            auto b = node();
            edge(a, b, c, c);
            a = b;
        }
        return a;
    }
    unsigned range(unsigned a, unsigned lo, unsigned hi) {
        auto b = node();
        edge(a, b, lo, hi);
        return b;
    }
    unsigned spaces(unsigned a) {
        auto b = node();
        edge(a, b);
        edge(b, b, ' ', ' ');
        return b;
    }
    void utf8(unsigned a) {
        auto one = node(), two = node(), three = node();
        edge(one, a, 128, 191);
        edge(two, one, 128, 191);
        edge(three, two, 128, 191);
        edge(a, one, 194, 223);
        edge(range(a, 224, 224), one, 160, 191);
        edge(a, two, 225, 236);
        edge(range(a, 237, 237), one, 128, 159);
        edge(a, two, 238, 239);
        edge(range(a, 240, 240), two, 144, 191);
        edge(a, three, 241, 243);
        edge(range(a, 244, 244), two, 128, 143);
    }
    void string(unsigned a, unsigned b, bool raw) {
        auto loop = node();
        edge(raw ? a : literal(a, "\""), loop);
        utf8(loop);
        if (raw) {
            // A raw string may contain code, including '<'. Only the
            // complete closing tag must not be swallowed by the value.
            constexpr std::string_view tag = "</parameter>";
            const auto lt = node();
            auto state = loop;
            for (size_t i = 0; i < tag.size(); ++i) {
                if (i)
                    utf8(state);
                edge(state, b);
                edge(state, lt, '<', '<');
                edge(state, loop, 9, 10);
                edge(state, loop, 13, 13);
                for (auto [lo, hi] : {std::pair{32, 59}, std::pair{61, 126}}) {
                    if (tag[i] < lo || tag[i] > hi)
                        edge(state, loop, lo, hi);
                    else {
                        if (lo < tag[i])
                            edge(state, loop, lo, tag[i] - 1);
                        if (tag[i] < hi)
                            edge(state, loop, tag[i] + 1, hi);
                    }
                }
                if (i == 0)
                    state = lt;
                else if (i + 1 < tag.size())
                    state = range(state, tag[i], tag[i]);
            }
        } else {
            edge(loop, loop, 32, 33);
            edge(loop, loop, 35, 91);
            edge(loop, loop, 93, 126);
            auto esc = literal(loop, "\\");
            for (char c : std::string_view("\"\\/bfnrt"))
                edge(esc, loop, c, c);
            edge(loop, b, '"', '"');
        }
    }
    void number(unsigned a, unsigned b, bool integer) {
        auto start = literal(a, "-");
        edge(a, start);
        auto digits = range(start, '1', '9');
        auto whole = literal(start, "0");
        // Stay within exact int64 and finite double bounds.
        for (unsigned i = 1; i <= 18; ++i) {
            edge(digits, whole);
            if (i < 18)
                digits = range(digits, '0', '9');
        }
        edge(whole, b);
        if (!integer) {
            auto frac = range(literal(whole, "."), '0', '9');
            edge(frac, frac, '0', '9');
            edge(frac, b);
        }
    }

    void object(unsigned a, unsigned b, const Json &schema, bool xml, bool strict) {
        if (strict)
            check(schema.contains("additionalProperties") && schema["additionalProperties"] == false,
                  "strict objects require additionalProperties:false");
        static const Json empty = Json::object();
        const auto &props = schema.contains("properties") ? schema["properties"] : empty;
        std::set<std::string> required;
        if (schema.contains("required"))
            for (const auto &k : schema["required"]) {
                auto key = k.get<std::string>();
                check(props.contains(key) && required.insert(key).second, "invalid required property");
            }
        check(!strict || required.size() == props.size(), "strict objects must require every property");

        // Canonical property order. Track empty vs nonempty for optional JSON commas.
        unsigned none = xml ? a : literal(a, "{");
        unsigned some = node();
        for (const auto &[name, prop] : props.items()) {
            auto key = xml ? "<parameter=" + name + ">\n" : Json(name).dump() + ":";
            auto before = node();
            edge(none, before);
            edge(xml ? some : spaces(literal(some, ",")), before);
            auto start = literal(before, key);
            auto after = node();
            value(xml ? start : spaces(start), after, prop, xml, strict);
            auto next = xml ? literal(after, "\n</parameter>\n") : after;
            if (required.contains(name))
                none = node();
            else
                edge(some, next);
            some = next;
        }
        auto last = node();
        edge(none, last);
        edge(some, last);
        edge(xml ? last : literal(last, "}"), b);
    }

    void value(unsigned a, unsigned b, const Json &s, bool raw, bool strict) {
        if (strict) {
            if (s.contains("properties") || s.contains("required") || s.contains("additionalProperties"))
                check(s.contains("type") && (s["type"] == "object" || s["type"].is_array()),
                      "object keywords require object type");
            static const std::set<std::string> keys{"type",     "description", "title",
                                                    "enum",     "properties",  "additionalProperties",
                                                    "required", "items"};
            for (const auto &[key, _] : s.items())
                check(keys.contains(key), "unsupported strict schema keyword");
            check(s.contains("type"), "strict parameters require a type");
        }
        const auto type = s.value("type", Json("string"));
        if (type.is_array())
            check(type.size() == 2 && type[0] != type[1] && (type[0] == "null" || type[1] == "null"),
                  "only nullable type unions are supported");
        if (s.contains("enum")) {
            check(!s["enum"].empty(), "empty enum");
            for (const auto &v : s["enum"]) {
                check(v.is_primitive(), "only scalar enum values are supported");
                auto text = raw && v.is_string() ? v.get<std::string>() : v.dump();
                check(text.find("</parameter>") == text.npos, "ambiguous enum value");
                edge(literal(a, text), b);
            }
            return;
        }
        if (type.is_array()) {
            auto single = s;
            single["type"] = type[type[0] == "null" ? 1 : 0];
            value(a, b, single, raw, strict);
            edge(literal(a, "null"), b);
        } else if (type == "object") {
            object(a, b, s, false, strict);
        } else if (type == "array") {
            check(s.contains("items"), "constrained arrays require items");
            auto start = literal(a, "[");
            auto item = node(), after = node();
            edge(start, item);
            edge(start, b, ']', ']');
            value(item, after, s["items"], false, strict);
            edge(spaces(literal(after, ",")), item);
            edge(after, b, ']', ']');
        } else if (type == "boolean") {
            edge(literal(a, "true"), b);
            edge(literal(a, "false"), b);
        } else if (type == "null") {
            edge(literal(a, "null"), b);
        } else if (type == "integer" || type == "number") {
            number(a, b, type == "integer");
        } else {
            string(a, b, raw);
        }
    }

    void add(std::vector<unsigned> &states, unsigned id) const {
        if (std::ranges::find(states, id) != states.end())
            return;
        states.push_back(id);
        for (auto e : graph[id])
            if (e.lo == 256)
                add(states, e.to);
    }
    bool advance(std::vector<unsigned> &states, std::string_view piece) const {
        std::vector<unsigned> next;
        for (unsigned char ch : piece) {
            next.clear();
            for (auto id : states)
                for (auto e : graph[id])
                    if (e.lo <= ch && ch <= e.hi)
                        add(next, e.to);
            if (next.empty())
                return false;
            states.swap(next);
        }
        return !piece.empty();
    }

  public:
    void compile(const std::map<std::string, Json> &schemas, const std::set<std::string> &strict) {
        auto prefix = literal(node(), "\n<function=");
        auto suffix = node();
        for (const auto &[name, schema] : schemas) {
            if (strict.contains(name)) {
                check(schema.contains("type") && schema["type"] == "object",
                      "strict requires object parameters");
                for (const auto &[k, _] : schema.items())
                    check(k == "type" || k == "description" || k == "title" || k == "properties" ||
                              k == "required" || k == "additionalProperties",
                          "unsupported strict object keyword");
            }
            object(literal(prefix, name + ">\n"), suffix, schema, true, strict.contains(name));
        }
        end = literal(suffix, "</function>\n");
    }
    void reset() {
        current = {0};
        update_first();
    }
    bool complete() const { return std::ranges::find(current, end) != current.end(); }
    bool accepts(std::string_view piece) const {
        if (piece.empty() || !first[static_cast<unsigned char>(piece.front())])
            return false;
        auto states = current;
        return advance(states, piece);
    }
    void consume(std::string_view piece) {
        if (!advance(current, piece))
            throw std::logic_error("invalid constrained token");
        update_first();
    }
};
} // namespace minfer::server::tools
