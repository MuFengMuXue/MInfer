#pragma once

#include "plan/hybrid.hpp"
#include "models/blocks/qsa/qsa.hpp"
#include "engine/session.hpp"
#include "weights/upload.hpp"
#include "plan/execution.hpp"
#include "comm/pair.hpp"
#include "engine/generation.hpp"
#include <memory>
#include <vector>

namespace minfer::model { struct Metadata; }

namespace minfer::engine {

// The caller keeps resident weights and plan alive across runs. A run owns its session,
// exchange slots and per-rank scratch. Each append returns the final row of logits.
class HybridRunner {
    friend class Qwen4Mtp;
    struct Card;
    const model::HybridShape &shape;
    const model::ExecutionPlan &plan;
    unsigned shard_width, experts, top_k;
    size_t fused_moe_step;
    ple::Hash hash;
    float embedding_scale;
    unsigned batch;
    unsigned rows_;
    unsigned batch_rows_{};
    unsigned parallel_;
    Streams streams_;
    std::vector<std::unique_ptr<Session>> sessions_;
    core::Pair pair;
    std::unique_ptr<core::Pair> verify_exchange;
    std::array<std::unique_ptr<Card>, 2> cards;
    bool peer_bf16;
    enum class DensePeer { off, fp32, bf16 };
    DensePeer dense_peer = DensePeer::bf16;
    bool sharded_greedy;
    bool dense_send_overlap;
    bool decode_graph;
    unsigned capacity_;
    std::vector<float> logits;
    enum class Output { logits, greedy, draft, draft_fill };
    void run_rows(std::span<const unsigned> slots, std::span<const unsigned> positions,
                  std::span<const uint32_t> inputs,
                  std::span<const std::vector<uint32_t>> ple_rows, bool causal,
                  int capture_rank = -1, qsa::Selection selection = qsa::Selection::inactive);
    bool replay_verify(std::span<const unsigned> positions, std::span<const uint32_t> inputs,
                       std::span<const std::vector<uint32_t>> ple_rows);
    void parallel_ffn(size_t si, unsigned n, bool decode_step, bool allow_overlap);
    void score_rows(std::span<const uint32_t> targets, Perplexity &result, bool verify);
    void evaluate(std::span<const uint32_t> tokens, Perplexity *result,
                  std::span<const uint32_t> targets, bool verify,
                  Output output = Output::logits, uint32_t *greedy_token = nullptr,
                  unsigned batch_offset = 0, unsigned slot = 0);
    bool build_decode_graph(Card &card, int rank, qsa::Selection selection, unsigned slot, bool draft);
    void invalidate_graphs();

public:
    HybridRunner(const model::ResidentWeights &weights, model::HybridConfig config,
                 unsigned capacity, unsigned batch_size, unsigned decode_hint = 0,
                 unsigned parallel = 1);
    ~HybridRunner();
    size_t device_bytes() const;
    Session &session(unsigned slot = 0) { return *sessions_.at(slot); }
    Session &prefix_session(unsigned slot = 0) { return *sessions_.at(slot); }
    unsigned parallel() const { return parallel_; }
    unsigned rows() const { return rows_; }
    bool can_split_prefill(size_t prefix, size_t total) const;
    // Reselect on the just-computed vocabulary rows without advancing KV.
    uint32_t reselect(std::span<const uint32_t> allowed, unsigned slot = 0);
    void score(std::span<const uint32_t> tokens, std::span<const uint32_t> targets,
               Perplexity &result, bool verify);
    std::span<const float> append(std::span<const uint32_t> tokens, unsigned batch_offset = 0,
                                  unsigned slot = 0);
    // Greedy decode returns only the selected token; full logits remain
    // available through append(). The selection matches the CPU path exactly.
    uint32_t append_greedy(std::span<const uint32_t> tokens, unsigned batch_offset = 0,
                           unsigned slot = 0);
    static constexpr unsigned max_verify = 8;
    // Fixed width per runner. Return accepted drafts followed by the target prediction.
    // Limit the committed prefix when padding the batch after a draft EOS.
    std::vector<uint32_t> verify_tokens(std::span<const uint32_t> tokens,
                                        unsigned limit = max_verify);
    // Multi-sequence Decode: one trunk traversal, one FP32 TP2 reduction per
    // branch, per-row history updates and B independent vocabulary candidates.
    std::vector<uint32_t> decode_batch(std::span<const DecodeRow> rows);
    uint32_t reselect_row(unsigned row, std::span<const uint32_t> allowed);
    bool batch_ready() const { return batch_rows_ > 0; }
};

} // namespace minfer::engine
