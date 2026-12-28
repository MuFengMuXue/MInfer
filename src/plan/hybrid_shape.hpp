#pragma once

#include "cache/layout.hpp"
#include "kernels/gdn/types.hpp"
#include "plan/architecture.hpp"

namespace minfer::attention { struct Options; }
namespace minfer::model {
struct HybridConfig;
inline constexpr unsigned score_tile = 64;

// Global checkpoint dimensions. Derive per-rank shapes in one place, including
// the GDN head grouping used by both the row slices and the recurrent state.
struct HybridShape {
    unsigned hidden, vocab, layers, streams;
    unsigned q_heads, kv_heads, head, rotary;
    unsigned key_heads, value_heads, interval;
    attention::QueryLayout query_layout;
    gdn::OutputGate gdn_gate;
    static constexpr unsigned state = gdn::Shape::width, taps = 4;

    constexpr unsigned keys() const { return key_heads * state; }
    constexpr unsigned values() const { return value_heads * state; }
    constexpr unsigned conv() const { return 2 * keys() + values(); }
    constexpr unsigned replicas() const { return key_heads ? value_heads / key_heads : 0; }
    constexpr unsigned shard_width() const { return vocab / 2; }
    constexpr unsigned query_rows() const {
        return q_heads * head * (query_layout == attention::QueryLayout::sigmoid_gate ? 2 : 1);
    }
    constexpr attention::Geometry local_heads() const {
        return {q_heads / 2, kv_heads / 2, head, 0, true, true};
    }
    constexpr bool full(unsigned i) const { return (i + 1) % interval == 0; }
    constexpr bool valid() const {
        const bool gdn = key_heads || value_heads;
        return hidden && vocab && layers && streams && interval &&
               (!gdn || (key_heads && value_heads && !(key_heads % 2 || value_heads % key_heads))) &&
               !(q_heads % 2 || kv_heads % 2 || vocab % 2) && local_heads().valid();
    }
    void reserve_gdn(SessionLayout &layout, LayerStorage &slot) const;
    attention::Options attention_options(const Metadata &meta, std::string_view arch) const;
};

} // namespace minfer::model
