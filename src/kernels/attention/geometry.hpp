#pragma once

namespace minfer::attention {

enum class QueryLayout {
    plain,         // [token][query head][width]
    sigmoid_gate,  // [token][query head][query, gate][width]
};

// Per rank. A zero window keeps the full causal prefix. A nonzero window
// counts the query itself. Blocked layouts are preferences for tiled Flash.
struct Geometry {
    unsigned queries{}, kv_heads{}, width{}, window{};
    bool block_key{}, block_value{};

    constexpr bool valid() const {
        return queries && queries <= 65535 && kv_heads && queries % kv_heads == 0 &&
               width && width <= 512 && width % 32 == 0;
    }
    constexpr bool supports_blocks(unsigned capacity) const {
        return valid() && (!window || window >= capacity) && width == 256 &&
               capacity >= 512 && (queries / kv_heads) % 4 == 0;
    }
    bool operator==(const Geometry &) const = default;
};
} // namespace minfer::attention
