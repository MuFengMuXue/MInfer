#pragma once

#include "plan/hybrid_shape.hpp"
#include "plan/execution.hpp"
#include "cache/layout.hpp"
#include "models/blocks/ple/ngram.hpp"

namespace minfer::model { std::vector<Weight> qwen4(); }
namespace minfer::attention { struct Options; }
namespace minfer::qsa { struct Index; }

namespace minfer::model::q4 {

extern const Architecture architecture;

inline constexpr unsigned hidden = 2048, streams = 4, residual = streams * hidden;
inline constexpr unsigned layers = 40, mtp = layers, ple = 1, vocab = 248320;
inline constexpr unsigned experts = 256, ff = 512, top_k = 8;
inline constexpr unsigned q_heads = 16, kv_heads = 2, head = 256;
inline constexpr unsigned key_heads = 16, value_heads = 32, state = HybridShape::state;
inline constexpr unsigned keys = key_heads * state, values = value_heads * state;
inline constexpr unsigned conv = 2 * keys + values;
inline constexpr unsigned index_dim = 128, index_heads = 4, index_top_k = 2048;
inline constexpr unsigned pool_size = 4, rotary_width = 64;
inline constexpr unsigned mixer_rank = 256, ngram = 3, heads_per_order = 8, ple_taps = 4;
inline constexpr unsigned ple_heads = heads_per_order * (ngram - 1);
inline constexpr unsigned ple_width = 128, ple_rows = 160003584;

inline constexpr HybridShape shape{hidden, vocab, layers, streams, q_heads, kv_heads, head,
                                   rotary_width, key_heads, value_heads, 4,
                                   attention::QueryLayout::sigmoid_gate, gdn::OutputGate::sigmoid};
static_assert(shape.valid());
HybridConfig configure_mtp(const Metadata &meta, unsigned capacity, unsigned batch);
HybridConfig configure(const Metadata &meta, unsigned capacity, unsigned batch);
static_assert(ple_width * ple_heads == hidden);
const ExecutionPlan &execution_plan();
SessionLayout session_layout(unsigned capacity, const ExecutionPlan &plan, unsigned batch);
attention::Options local_attention(const Metadata &meta);
qsa::Index indexer(const Metadata &meta);
minfer::ple::Hash ple_hash(const Metadata &meta);

using model::Attention;
using model::FeedForward;

constexpr LayerSpec layer(unsigned i) {
    const bool sparse = i == mtp || shape.full(i);
    constexpr auto heads = shape.local_heads();
    return {sparse ? Attention::qsa : Attention::gdn, FeedForward::moe, ff, Residual::gated,
            i == ple, sparse ? heads : attention::Geometry{}, top_k};
}

} // namespace minfer::model::q4
