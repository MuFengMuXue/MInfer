#pragma once

#include "plan/hybrid.hpp"

namespace minfer::model {
inline Slice halves(Placement axis, unsigned width, unsigned groups = 1) {
    if (!width || width % 2 || !groups || groups > UINT32_MAX / width)
        throw std::invalid_argument("invalid TP2 group dimensions");
    Slice slice{axis, {}};
    for (unsigned rank : {0u, 1u})
        for (unsigned group = 0; group < groups; ++group)
            slice.ranges[rank].push_back({group * width + rank * (width / 2), width / 2});
    return slice;
}

inline void dense_weights(const HybridShape &s, unsigned intermediate, auto add) {
    for (std::string op : {"ffn_gate.weight", "ffn_up.weight"})
        add(op, {s.hidden, intermediate}, Type::q8, halves(Placement::rows, intermediate));
    add("ffn_down.weight", {intermediate, s.hidden}, Type::q8, halves(Placement::columns, intermediate));
}

inline void gqa_weights(const HybridShape &s, auto add) {
    using enum Placement;
    const unsigned q = s.q_heads * s.head, kv = s.kv_heads * s.head;
    add("attn_q.weight", {s.hidden, s.query_rows()}, Type::q8, halves(rows, s.query_rows()));
    for (std::string op : {"attn_k.weight", "attn_v.weight"})
        add(op, {s.hidden, kv}, Type::q8, halves(rows, kv));
    add("attn_output.weight", {q, s.hidden}, Type::q8, halves(columns, q));
    add("attn_q_norm.weight", {s.head}, Type::f32);
    add("attn_k_norm.weight", {s.head}, Type::f32);
}

enum class GdnProjections { combined, separate };

inline void gdn_weights(const HybridShape &s, GdnProjections layout, auto add) {
    using enum Placement;
    using enum Type;
    // V head h uses K head h % key_heads. Each replica must follow the
    // same split across Q/K/V/Z, beta, alpha, convolution and output.
    const auto r = s.replicas();
    const auto qkv = halves(rows, s.keys(), 2 + r);
    if (layout == GdnProjections::combined) {
        add("attn_qkv_gate.weight", {s.hidden, s.conv() + s.values()}, q8, halves(rows, s.keys(), 2 + 2 * r));
    } else {
        add("attn_qkv.weight", {s.hidden, s.conv()}, q8, qkv);
        add("attn_gate.weight", {s.hidden, s.values()}, q8, halves(rows, s.keys(), r));
    }
    add("ssm_conv1d.weight", {s.taps, s.conv()}, f32, qkv);
    if (layout == GdnProjections::combined)
        add("ssm_beta_alpha.weight", {s.hidden, 2 * s.value_heads}, q8, halves(rows, s.key_heads, 2 * r));
    else
        for (std::string op : {"ssm_beta.weight", "ssm_alpha.weight"})
            add(op, {s.hidden, s.value_heads}, q8, halves(rows, s.key_heads, r));
    add("ssm_dt.bias", {s.value_heads}, f32, halves(columns, s.key_heads, r));
    add("ssm_a", {s.value_heads}, f32, halves(columns, s.key_heads, r));
    add("ssm_norm.weight", {s.state}, f32);
    add("ssm_out.weight", {s.values(), s.hidden}, q8, halves(columns, s.keys(), r));
}
} // namespace minfer::model
