#include "engine/hybrid/card.hpp"
#include "kernels/gemm/verify.hpp"
#include <algorithm>
#include <cmath>

namespace minfer::engine {
using namespace hybrid_detail;

namespace {
// Called under the runner's DeviceGuard. Drain every rank before reporting
// the first failure. A successful retry proves quiescence, not valid output.
void drain_batch(const Streams &streams, std::array<hipStream_t, 2> aux = {}) {
    hipError_t error = hipSuccess;
    int failed = -1;
    bool pending = false;
    auto drain = [&](int rank, hipStream_t stream) {
        auto sync = [&] {
            const auto selected = hipSetDevice(rank);
            return selected == hipSuccess ? hipStreamSynchronize(stream) : selected;
        };
        const auto status = sync();
        if (status == hipSuccess)
            return;
        if (error == hipSuccess) {
            error = status;
            failed = rank;
        }
        if (sync() != hipSuccess)
            pending = true;
    };
    for (int r : {0, 1})
        drain(r, streams.get(r));
    for (int r : {0, 1})
        if (aux[r])
            drain(r, aux[r]);
    if (pending)
        throw PendingWork("HIP TP2 batch drain incomplete, first failure on rank " +
                          std::to_string(failed) + ": " + hipGetErrorString(error));
    check(error, failed, "drain batch streams");
}

unsigned scan_lanes() {
    const char *env = std::getenv("MINFER_GDN_LPC");
    if (!env)
        return 8;
    for (unsigned n : {1u, 4u, 8u, 16u})
        if (std::to_string(n) == env)
            return n;
    throw std::invalid_argument("MINFER_GDN_LPC must be 1, 4, 8 or 16");
}

bool wide_tile(const char *name) {
    const char *env = std::getenv(name);
    if (!env || std::string_view(env) == "8")
        return true;
    if (std::string_view(env) == "4")
        return false;
    throw std::invalid_argument(std::string(name) + " must be 4 or 8");
}

struct LongTiles {
    bool gate_up;
    bool down;
};

LongTiles parse_long_tiles() {
    const char *env = std::getenv("MINFER_MOE_TILE16");
    if (!env || std::string_view(env) == "1")
        return {true, true};
    if (std::string_view(env) == "0")
        return {false, false};
    if (std::string_view(env) == "down")
        return {false, true};
    throw std::invalid_argument("MINFER_MOE_TILE16 must be 0, 1 or down");
}

model::SessionLayout session_storage(model::SessionLayout layout) {
    const bool tiled = enabled("MINFER_QSA_FLASH", true);
    const bool key = enabled("MINFER_QSA_K_BLOCK", true);
    const bool value = enabled("MINFER_QSA_V_BLOCK", true);
    for (auto &slot : layout.layers) {
        slot.heads.block_key &= tiled && key;
        slot.heads.block_value &= tiled && value;
    }
    return layout;
}

unsigned checked_batch(unsigned capacity, unsigned batch) {
    if (!batch || batch > 4096)
        throw std::invalid_argument("batch must be in 1..4096");
    return std::min(batch, capacity);
}

std::vector<std::unique_ptr<Session>> make_sessions(const model::SessionLayout &layout,
                                                    unsigned parallel, Streams &streams) {
    if (parallel < 1 || parallel > 4)
        throw std::invalid_argument("parallel must be in 1..4");
    std::vector<std::unique_ptr<Session>> result;
    result.reserve(parallel);
    for (unsigned i = 0; i < parallel; ++i)
        result.push_back(std::make_unique<Session>(layout, streams));
    return result;
}
} // namespace

HybridRunner::HybridRunner(const model::ResidentWeights &weights, model::HybridConfig config,
                           unsigned capacity, unsigned batch_size, unsigned decode_hint,
                           unsigned parallel)
    : shape(config.shape), plan(config.plan), shard_width(shape.shard_width()),
      experts(config.experts), top_k(config.top_k), fused_moe_step(config.fused_moe_step),
      hash(std::move(config.hash)), embedding_scale(config.embedding_scale),
      batch(checked_batch(capacity, batch_size)),
      rows_(std::max(batch, parallel)), parallel_(parallel), streams_(),
      sessions_(make_sessions(session_storage(std::move(config.storage)), parallel, streams_)),
      pair(weights.link, rows_ * shape.hidden, streams_.array(),
           core::decode_enabled() ? shape.hidden : 0),
      peer_bf16(enabled("MINFER_PEER_BF16", true) && pair.peer_inbox(0)),
      sharded_greedy(enabled("MINFER_SHARDED_GREEDY", true)),
      dense_send_overlap(enabled("MINFER_DENSE_SEND_OVERLAP", true)), decode_graph(false),
      capacity_(capacity), logits(shape.vocab) {
    core::DeviceGuard guard;
    const char *graph_env = std::getenv("MINFER_DECODE_GRAPH");
    bool graph_enabled = true;
    if (graph_env) {
        if (std::string_view(graph_env) == "0")
            graph_enabled = false;
        else if (std::string_view(graph_env) != "1")
            throw std::invalid_argument("MINFER_DECODE_GRAPH must be 0 or 1");
    }
    // Short benchmark/generate sessions use the ordinary submission path unless
    // explicitly overridden; graph build cost is amortized only over more steps.
    decode_graph = graph_enabled && core::decode_enabled() &&
                   (graph_env || decode_hint == 0 || decode_hint >= 64);
    const char *repack = std::getenv("MINFER_REPACK_GEMM");
    if (repack && std::string_view(repack) == "0")
        peer_bf16 = false;
    if (const char *mode = std::getenv("MINFER_DENSE_DOWN_PEER")) {
        const std::string_view value(mode);
        if (value == "0")
            dense_peer = DensePeer::off;
        else if (value == "1")
            dense_peer = DensePeer::fp32;
        else if (value != "bf16")
            throw std::invalid_argument("MINFER_DENSE_DOWN_PEER must be 0, 1 or bf16");
    }
    const unsigned lpc = scan_lanes();
    const bool prepare = enabled("MINFER_GDN_PREPARE");
    if (prepare && lpc != 1)
        throw std::invalid_argument("MINFER_GDN_PREPARE=1 requires MINFER_GDN_LPC=1");
    const bool tiled_flash = enabled("MINFER_QSA_FLASH", true);
    const bool pair_heads = enabled("MINFER_QSA_HEAD_PAIR", true);
    const bool tile_conv = enabled("MINFER_GDN_CONV_TILE", true);
    const bool colthread = enabled("MINFER_GDN_CT", lpc == 8);
    if (colthread && lpc != 8)
        throw std::invalid_argument("MINFER_GDN_CT=1 requires MINFER_GDN_LPC=8");
    const bool dual = enabled("MINFER_GDN_DUAL");
    if (dual && lpc != 1)
        throw std::invalid_argument("MINFER_GDN_DUAL=1 requires MINFER_GDN_LPC=1");
    // Preserve both explicit settings from before ordered tiling was available.
    auto decode_update = gdn::DecodeUpdate::ordered;
    if (std::getenv("MINFER_GDN_DECODE_TILED"))
        decode_update = enabled("MINFER_GDN_DECODE_TILED") ? gdn::DecodeUpdate::tiled
                                                        : gdn::DecodeUpdate::lpc1;
    const bool fuse_norm = enabled("MINFER_RESIDUAL_NORM_QUANT");
    const bool wide_gate_up = wide_tile("MINFER_MOE_GATE_UP_TILE");
    const bool wide_down = wide_tile("MINFER_MOE_DOWN_TILE");
    const auto long_experts = parse_long_tiles();
    const bool shared_repack = enabled("MINFER_REPACK_SHARED", true);
    const char *reduce = std::getenv("MINFER_MOE_REDUCE");
    const bool shared_stream = experts && enabled("MINFER_MOE_AUX", true) && pair.peer_inbox(0) &&
        rows_ * top_k >= experts * quant::repack_min_routes && shared_repack &&
        (!reduce || std::string_view(reduce) == "1");
    for (int r : {0, 1}) {
        check(hipSetDevice(r), r, "select execution device");
        cards[r] = std::make_unique<Card>(r, streams_.get(r), weights, config);
        cards[r]->gdn_scan = {.lanes_per_column = lpc, .prepare_prefill = prepare,
                              .dual_prefill = dual, .tile_conv = tile_conv,
                              .colthread = colthread, .decode = decode_update};
        cards[r]->index.lds_projection = enabled("MINFER_QSA_INDEX_LDS", true);
        cards[r]->index.tiled_scores = enabled("MINFER_QSA_SCORE_TILE", true);
        cards[r]->index.packed_keys = enabled("MINFER_QSA_INDEX_PACKED", true);
        cards[r]->attention.skip_masked_values = enabled("MINFER_QSA_SKIP_V", true);
        cards[r]->attention.pair_prefill = pair_heads;
        cards[r]->attention.tiled_flash = tiled_flash;
        cards[r]->attention.stage_decode_qk = enabled("MINFER_QSA_FLASH_STAGE_QK", true);
        cards[r]->attention.prefetch_decode_v = enabled("MINFER_QSA_FLASH_PREFETCH_V", true);
        cards[r]->attention.prefetch_sparse_v = enabled("MINFER_QSA_PREFILL_PREFETCH_V", true);
        cards[r]->attention.compact_decode_tiles = enabled("MINFER_QSA_FLASH_COMPACT", true);
        cards[r]->attention.compact_prefill_tiles = enabled("MINFER_QSA_PREFILL_COMPACT", true);
        cards[r]->attention.dense_flash = enabled("MINFER_GQA_FLASH_DENSE", true) &&
                                          !std::getenv("MINFER_QSA_FLASH_PARTS");
        cards[r]->attention.paired_decode = enabled("MINFER_ATTN_DECODE_PAIR");
        if (const char *parts = std::getenv("MINFER_QSA_FLASH_PARTS")) {
            char *end = nullptr;
            const unsigned value = unsigned(std::strtoul(parts, &end, 10));
            if (!end || *end || (value != 0 && value != 8 && value != 16 && value != 32 && value != 64))
                throw std::invalid_argument("MINFER_QSA_FLASH_PARTS must be 0, 8, 16, 32 or 64");
            cards[r]->attention.split_parts = value;
        }
        cards[r]->moe_tiles = {wide_gate_up, wide_down, long_experts.gate_up,
                               long_experts.down};
        cards[r]->bind_plan(plan);
        cards[r]->allocate(rows_, capacity, fuse_norm, unsigned(hash.heads.size()));
        if (shared_stream)
            cards[r]->create_shared_stream();
    }
    if (enabled("MINFER_DECODE_FUSED_MOE_BRANCH", false) && core::decode_enabled() &&
        pair.p2p() && fused_moe_step < plan.steps().size() - 1) {
        const auto steps = plan.steps();
        const auto &step = steps[fused_moe_step];
        const auto &spec = step.spec;
        bool ok = spec.ffn == model::FeedForward::moe &&
                  spec.residual == model::Residual::gated && !spec.ple &&
                  spec.attention == model::Attention::gdn && steps[fused_moe_step + 1].spec.ple == false &&
                  defer_decode_branch(spec, true, fused_moe_step, steps) && spec.top_k > 0;
        if (ok) {
            for (int r : {0, 1}) {
                const auto &bs = cards[r]->bound.at(fused_moe_step);
                ok = ok && moe::fused_decode_branch_weights_supported(
                               bs.ffn_mixer, bs.moe, cards[r]->path.shape(), 1, spec.top_k) &&
                     moe::fused_decode_branch_device_supported(r);
            }
        }
        if (ok) {
            ok = cards[0]->allocate_fused(fused_moe_step) && cards[1]->allocate_fused(fused_moe_step);
            if (!ok) {
                cards[0]->release_fused();
                cards[1]->release_fused();
            }
        }
        if (ok) {
            cards[0]->fused_ready = true;
            cards[1]->fused_ready = true;
        }
    }
    guard.restore();
}

// A branch must see its own full TP2 sum before the nonlinear post-norm.
void HybridRunner::parallel_ffn(size_t si, unsigned n, bool decode_step, bool allow_overlap) {
    const unsigned words = n * shape.hidden;
    const bool overlap = allow_overlap && n > 1 && !decode_step && dense_send_overlap &&
                         pair.overlap_available();
    if (!overlap) {
        for (bool routed : {false, true}) {
            float *partial[] = {pair.partial(0), pair.partial(1)};
            for (int r : {0, 1}) {
                check(hipSetDevice(r), r, "select parallel FFN device");
                cards[r]->project_branch(cards[r]->bound[si], n, routed, partial[r]);
            }
            pair.reduce(words, decode_step, {}, n > 1, false, true);
            for (int r : {0, 1}) {
                check(hipSetDevice(r), r, "select branch normalization device");
                cards[r]->finish_branch(cards[r]->bound[si], n, routed, partial[r]);
            }
        }
        return;
    }
    // Dense writes slot A. Start its send on the per-rank comm stream, advance
    // to slot B and project the routed branch on the main stream, then join the
    // dense send before summing slot A. Routed reduce consumes B and restores
    // the original pair slot state.
    float *dense[] = {pair.partial(0), pair.partial(1)};
    for (int r : {0, 1}) {
        check(hipSetDevice(r), r, "select dense branch device");
        cards[r]->project_branch(cards[r]->bound[si], n, false, dense[r]);
    }
    pair.begin_overlap_send(words);
    try {
        float *routed[] = {pair.partial(0), pair.partial(1)};
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select routed branch device");
            cards[r]->project_branch(cards[r]->bound[si], n, true, routed[r]);
        }
        pair.finish_overlap_reduce();
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select dense normalization device");
            cards[r]->finish_branch(cards[r]->bound[si], n, false, dense[r]);
        }
        pair.reduce(words, decode_step, {}, true, false, true);
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select routed normalization device");
            cards[r]->finish_branch(cards[r]->bound[si], n, true, routed[r]);
        }
    } catch (...) {
        pair.abort_overlap();
        throw;
    }
}

HybridRunner::~HybridRunner() {
    // Drain main and auxiliary streams before cards/pair/session teardown.
    int saved = -1;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    for (int r : {0, 1}) {
        if (hipSetDevice(r) != hipSuccess)
            continue;
        if (cards[r]) {
            if (cards[r] && cards[r]->stream)
                (void)hipStreamSynchronize(cards[r]->stream);
            if (cards[r] && cards[r]->aux.stream)
                (void)hipStreamSynchronize(cards[r]->aux.stream);
        }
        (void)hipStreamSynchronize(streams_.get(unsigned(r)));
    }
    if (captured)
        (void)hipSetDevice(saved);
}

size_t HybridRunner::device_bytes() const {
    return sessions_.size() * sessions_.front()->device_bytes() + pair.device_bytes() +
           (verify_exchange ? verify_exchange->device_bytes() : 0) +
           cards[0]->allocated;
}

bool HybridRunner::can_split_prefill(size_t prefix, size_t total) const {
    // Keep both parts on BF16 peer writes and grouped activation quantization.
    // The prefix must already have used the original routed expert layout.
    if (!peer_bf16 || std::getenv("MINFER_REPACK_GEMM") || prefix < 32 || prefix >= total)
        return false;
    if (!experts || total * top_k < experts * quant::repack_min_routes)
        return total - prefix >= 32;
    // A repacked suffix needs a scatter table (more routes than experts).
    return prefix * top_k >= experts * quant::repack_min_routes && total - prefix >= 64;
}

std::span<const float> HybridRunner::append(std::span<const uint32_t> tokens, unsigned batch_offset,
                                            unsigned slot) {
    evaluate(tokens, nullptr, {}, false, Output::logits, nullptr, batch_offset, slot);
    return logits;
}

uint32_t HybridRunner::append_greedy(std::span<const uint32_t> tokens, unsigned batch_offset,
                                     unsigned slot) {
    uint32_t token{};
    evaluate(tokens, nullptr, {}, false, sharded_greedy ? Output::greedy : Output::logits,
             &token, batch_offset, slot);
    return token;
}


std::vector<uint32_t> HybridRunner::verify_tokens(std::span<const uint32_t> tokens, unsigned limit) {
    if (!limit || parallel_ != 1 || tokens.size() < 2 || tokens.size() > max_verify ||
        tokens.size() > batch || hash.heads.empty())
        throw std::invalid_argument("verification requires single-sequence Qwen4 and 2..8 rows within batch");
    const unsigned B = tokens.size();
    core::DeviceGuard guard;
    pair.check_decode();
    pair.reset_slots();
    auto &sess = session();
    const unsigned pos = sess.position();
    const auto ids = hash.rows(sess.recent(), tokens);
    std::vector<std::vector<uint32_t>> ple_rows;
    std::vector<unsigned> positions(B);
    std::vector<uint32_t> picks(B);
    for (unsigned i = 0; i < B; ++i) {
        const auto start = ids.begin() + i * hash.heads.size();
        ple_rows.emplace_back(start, start + hash.heads.size());
        positions[i] = pos + i;
    }
    sess.prepare_verify(B);
    // Keep the mailbox stride independent of single-token graph replay.
    if (!verify_exchange && pair.p2p() && core::decode_enabled() &&
        enabled("MINFER_MTP_MAILBOX", true)) {
        const unsigned words = B * shape.hidden;
        verify_exchange = std::make_unique<core::Pair>(Link::p2p, words, streams_.array(), words);
    }
    if (verify_exchange)
        verify_exchange->check_decode();
    sess.append(tokens);
    try {
        run_rows(std::vector<unsigned>(B), positions, tokens, ple_rows, true);
        for (unsigned i = 0; i < B; ++i) {
            const auto a = cards[0]->candidate_host[i];
            const auto b = cards[1]->candidate_host[i];
            if (a.nonfinite || b.nonfinite)
                throw std::runtime_error("nonfinite verification logits");
            picks[i] = greedy_choice(a, b);
        }
        unsigned keep = 1;
        while (keep < B && keep < limit && tokens[keep] == picks[keep - 1])
            ++keep;
        if (keep == B)
            sess.commit_prepared();
        else
            sess.commit_prefix(tokens.first(keep));
        picks.resize(keep);
    } catch (...) {
        pair.reset_slots();
        if (sess.phase == Session::Phase::pending)
            sess.restore();
        throw;
    }
    pair.reset_slots();
    guard.restore();
    return picks;
}

std::vector<uint32_t> HybridRunner::decode_batch(std::span<const DecodeRow> rows) {
    const unsigned B = unsigned(rows.size());
    if (B < 2 || B > parallel_ || B > rows_ || B > 4)
        throw std::invalid_argument("invalid batch decode width");
    std::array<bool, 4> seen{};
    std::vector<unsigned> slots(B), positions(B), inputs(B);
    for (unsigned i = 0; i < B; ++i) {
        const auto &row = rows[i];
        if (row.h.slot >= parallel_ || seen[row.h.slot] ||
            row.input >= shape.vocab || row.position >= capacity_ + 1 ||
            !sessions_[row.h.slot]->available() ||
            row.position != sessions_[row.h.slot]->position())
            throw std::invalid_argument("invalid batch decode row");
        seen[row.h.slot] = true;
        slots[i] = row.h.slot;
        positions[i] = row.position;
        inputs[i] = row.input;
    }
    batch_rows_ = 0;
    core::DeviceGuard guard;
    pair.check_decode();
    pair.reset_slots();
    std::vector<std::vector<uint32_t>> ple_rows(B);
    for (unsigned i = 0; i < B; ++i)
        if (!hash.heads.empty()) {
            const uint32_t token = inputs[i];
            ple_rows[i] = hash.rows(sessions_[slots[i]]->recent(),
                                    std::span<const uint32_t>(&token, 1));
        }
    unsigned started = 0;
    try {
        for (; started < B; ++started)
            sessions_[slots[started]]->append(std::span<const uint32_t>(&inputs[started], 1));
    } catch (...) {
        for (unsigned j = started; j-- > 0;) {
            try {
                sessions_[slots[j]]->restore();
            } catch (...) {
            }
        }
        throw;
    }
    try {
        run_rows(slots, positions, inputs, ple_rows, false);
        for (unsigned i = 0; i < B; ++i)
            sessions_[slots[i]]->commit_prepared();
        pair.reset_slots();
        batch_rows_ = B;
    } catch (...) {
        pair.reset_slots();
        throw;
    }
    std::vector<uint32_t> tokens(B, UINT32_MAX);
    for (unsigned i = 0; i < B; ++i) {
        const auto a = cards[0]->candidate_host[i];
        const auto b = cards[1]->candidate_host[i];
        if (!a.nonfinite && !b.nonfinite)
            tokens[i] = greedy_choice(a, b);
    }
    return tokens;
}

void HybridRunner::run_rows(std::span<const unsigned> slots, std::span<const unsigned> positions,
                            std::span<const uint32_t> inputs,
                            std::span<const std::vector<uint32_t>> ple_rows, bool causal,
                            int capture_rank, qsa::Selection selection) {
    const bool capturing = capture_rank >= 0;
    const int first = capturing ? capture_rank : 0;
    const int end = capturing ? capture_rank + 1 : 2;
    const unsigned B = inputs.size();
    const bool mailbox = causal && verify_exchange != nullptr;
    auto &exchange = mailbox ? *verify_exchange : pair;
    if (mailbox && !capturing && decode_graph && enabled("MINFER_MTP_GRAPH", true) &&
        replay_verify(positions, inputs, ple_rows))
        return;
    const bool paired_hc = causal && enabled("MINFER_MTP_HC", true);
    const bool fuse_exchange = capturing && mailbox && paired_hc && shape.hidden == 2048 &&
        fuse_tp_norm(exchange, cards[first]->path.shape(), plan.steps());
    const bool verify_gdn = causal && enabled("MINFER_MTP_GDN", true);
    const bool verify_moe = causal && enabled("MINFER_MTP_MOE", true);
    const bool shared_q8 = causal && enabled("MINFER_MTP_GEMV", true);
    const bool batch_qsa = shared_q8 && enabled("MINFER_MTP_QSA", true) &&
        enabled("MINFER_ATTN_OUTPUT_QUANT", true) && enabled("MINFER_ATTN_DECODE_OUTPUT_QUANT", true);
    std::array<const float *, 2> pending_block{};
    const auto steps = plan.steps();
    for (int r = first; r < end; ++r) {
        check(hipSetDevice(r), r, "select batch embedding device");
        auto &card = *cards[r];
        if (capturing)
            card.path.embed_device(card.token_table, card.token_dev, B);
        else
            card.path.embed(card.scratch, card.token_table, inputs);
        card.scale_embedding(B, embedding_scale);
    }
    for (size_t si = 0; si < steps.size(); ++si) {
        const auto &step = steps[si];
        const auto &spec = step.spec;
        for (bool ffn : {false, true}) {
            if (ffn && spec.parallel_ffn) {
                parallel_ffn(si, B, false, false);
                continue;
            }
            if (!ffn && spec.ple && capturing && causal && enabled("MINFER_MTP_PLE", true)) {
                check(hipSetDevice(first), first, "select verification PLE device");
                auto &card = *cards[first];
                const auto state = session().layer(first, step.state_id);
                const auto snapshots = session().reserve_ple_snapshots(first, step.state_id, B);
                card.apply_ple_device(card.bound.at(si), state.ple, card.position_dev, 0, B, snapshots);
            } else if (!ffn && spec.ple) {
                for (unsigned i = 0; i < B; ++i) {
                    for (int r = first; r < end; ++r) {
                        check(hipSetDevice(r), r, "select batch PLE device");
                        auto &card = *cards[r];
                        const auto state = sessions_[slots[i]]->layer(r, step.state_id);
                        if (capturing)
                            card.apply_ple_device(card.bound.at(si), state.ple, card.position_dev + i, i);
                        else
                            card.apply_ple_row(card.bound.at(si), state.ple, positions[i], ple_rows[i], i);
                        if (causal && i + 1 < B)
                            session().capture_row(r, step.state_id, true, i);
                    }
                }
            }
            for (int r = first; r < end; ++r) {
                check(hipSetDevice(r), r, "select batch residual device");
                auto &card = *cards[r];
                const auto &bound = card.bound.at(si);
                card.path.prepare_rows(card.scratch,
                                       ffn ? bound.ffn_mixer : bound.attn_mixer, B,
                                       pending_block[r], true, paired_hc,
                                       fuse_exchange && pending_block[r] ? &exchange : nullptr);
            }
            const std::array<float *, 2> out_ptr = {exchange.partial(0), exchange.partial(1)};
            for (int r = first; r < end; ++r) {
                check(hipSetDevice(r), r, "select batch block device");
                auto &card = *cards[r];
                const auto &bound = card.bound.at(si);
                if (verify_moe && ffn && spec.ffn == model::FeedForward::moe && spec.top_k == 8 &&
                    card.path.ready_layout_row(0) == ActivationLayout::token_major) {
                    auto tmp = card.scratch;
                    moe::VerifyWorkspace work{
                        tmp.take(B * 256), tmp.take(B), tmp.take(B * 8), tmp.take<unsigned>(B * 8),
                        tmp.take<unsigned long long>(B * 8), tmp.take(B * 2048), tmp.take(B * 256),
                        tmp.activations(B * 2048), tmp.activations(B * 256)};
                    const auto status = moe::verify(bound.moe, work, card.path.input(),
                                                    card.path.ready_row(0), out_ptr[r], B, card.stream);
                    if (status != hipErrorNotSupported) {
                        check(status, r, "verification MoE");
                        continue;
                    }
                }
                if (batch_qsa && !ffn && spec.attention == model::Attention::qsa &&
                    card.path.ready_layout_row(0) == ActivationLayout::token_major) {
                    const auto state = session().layer(r, step.state_id);
                    auto options = bound.options(card.attention);
                    options.dense_flash = false;
                    if (verify_qsa({r, card.stream, B}, card.scratch, options, shape.query_layout,
                                   bound.gqa, state.kv, {card.index, state.index, bound.index},
                                   positions.front(), card.path.input(), card.path.ready_row(0),
                                   out_ptr[r], capturing ? card.position_dev : nullptr, selection))
                        continue;
                }
                GdnVerify projected;
                const Linear single{r, card.stream, 1};
                if (shared_q8 && !ffn && spec.attention == model::Attention::gdn &&
                    projected.project(single, card.scratch, bound.gdn, card.path.ready_row(0), B)) {
                    const gdn::Shape local{shape.key_heads / 2, shape.value_heads / 2,
                                           card.path.shape().epsilon, shape.gdn_gate};
                    const auto state = session().layer(r, step.state_id).gdn;
                    if (verify_gdn && card.gdn_scan.decode == gdn::DecodeUpdate::ordered &&
                        local.keys == 8 && local.values == 16 &&
                        gdn::decode_projection_supported(local, *bound.gdn.output, 1)) {
                        const auto snapshots = session().reserve_gdn_snapshots(r, step.state_id, B);
                        projected.finish_batch(single, local, bound.gdn, state, snapshots, out_ptr[r]);
                        continue;
                    }
                    for (unsigned i = 0; i < B; ++i) {
                        projected.finish(i, single, local, bound.gdn, state, card.gdn_scan,
                                         out_ptr[r] + i * shape.hidden);
                        if (i + 1 < B)
                            session().capture_row(r, step.state_id, false, i);
                    }
                    continue;
                }
                for (unsigned i = 0; i < B; ++i) {
                    const auto state = sessions_[slots[i]]->layer(r, step.state_id);
                    const float *input =
                        card.path.input() + size_t(i) * shape.hidden;
                    const auto ready = card.path.ready_row(i);
                    const auto ready_layout = card.path.ready_layout_row(i);
                    float *out = out_ptr[r] + size_t(i) * shape.hidden;
                    bool published = false;
                    if (ffn)
                        published = card.feed_forward_row(bound, input, ready, ready_layout,
                                                          out);
                    else if (spec.attention == model::Attention::gdn) {
                        published = card.recurrent_row(bound, state.gdn, input, ready, out);
                        if (causal && i + 1 < B)
                            session().capture_row(r, step.state_id, false, i);
                    } else
                        published = card.attend_row(bound, state, positions[i], input, ready,
                                                    out, capturing ? card.position_dev + i : nullptr,
                                                    selection);
                    if (published)
                        throw std::runtime_error("unexpected peer publication in batch decode");
                }
            }
            const bool defer_now = spec.residual == model::Residual::gated &&
                                   defer_decode_branch(spec, ffn, si, steps);
            if (!capturing)
                exchange.reduce(B * shape.hidden, mailbox, {}, !mailbox);
            else if (!fuse_exchange || !defer_now)
                exchange.submit_decode(capture_rank, B * shape.hidden);
            if (defer_now) {
                pending_block = {out_ptr[0], out_ptr[1]};
            } else {
                pending_block = {};
                for (int r = first; r < end; ++r) {
                    check(hipSetDevice(r), r, "select batch update device");
                    cards[r]->update_branch(cards[r]->bound[si], ffn, out_ptr[r], B, nullptr);
                }
            }
        }
    }
    for (int r = first; r < end; ++r) {
        check(hipSetDevice(r), r, "select batch output device");
        auto &card = *cards[r];
        if (shared_q8 && !plan.final_logit_cap() && quant::verify_q8_supported(card.output_weight)) {
            auto tmp = card.scratch;
            const auto a = tmp.activations(B * shape.hidden);
            const bool mixed = paired_hc && card.path.finish_verify(tmp, card.final_mixer, B, a);
            for (unsigned i = 0; !mixed && i < B; ++i) {
                const auto *input = card.path.finish(tmp, card.final_mixer, i, 1);
                const quant::Activations row{a.values + i * shape.hidden,
                                             a.scales + i * (shape.hidden / 32)};
                check(quant::quantize(input, row, 1, shape.hidden, card.stream),
                      r, "verification head quantization");
            }
            check(quant::verify_q8(card.output_weight, a, B, card.scores, card.stream),
                  r, "verification vocabulary projection");
            card.greedy_rows(B);
        } else if (causal) {
            for (unsigned i = 0; i < B; ++i) {
                card.output(i, 1, plan.final_logit_cap());
                check(vocab_candidate(card.scores, shard_width, unsigned(r) * shard_width,
                                      card.candidate + i, card.candidate_partials, card.stream),
                      r, "verification candidate");
            }
            card.read_greedy_rows(B);
        } else {
            card.output(0, B, plan.final_logit_cap());
            card.greedy_rows(B);
        }
    }
    if (capturing)
        return;
    drain_batch(streams_, {cards[0]->aux.stream, cards[1]->aux.stream});
    exchange.check_decode();
}

uint32_t HybridRunner::reselect_row(unsigned row, std::span<const uint32_t> allowed) {
    if (!batch_rows_ || row >= batch_rows_ ||
        allowed.size() != (shape.vocab + 31) / 32)
        throw std::logic_error("invalid batch reselect row");
    core::DeviceGuard guard;
    for (int r : {0, 1}) {
        check(hipSetDevice(r), r, "select batch constrained device");
        auto &card = *cards[r];
        auto scratch = card.scratch;
        auto *mask = scratch.take<uint32_t>(allowed.size());
        check(hipMemcpyAsync(mask, allowed.data(), allowed.size_bytes(), hipMemcpyHostToDevice,
                             card.stream),
              r, "upload batch vocabulary mask");
        check(vocab_candidate(card.scores + size_t(row) * shard_width, shard_width,
                              unsigned(r) * shard_width, card.candidate + row,
                              card.candidate_partials, card.stream, mask),
              r, "masked batch candidate");
        check(hipMemcpyAsync(card.candidate_host + row, card.candidate + row,
                             sizeof(GreedyCandidate), hipMemcpyDeviceToHost, card.stream),
              r, "read masked batch candidate");
    }
    drain_batch(streams_);
    const auto a = cards[0]->candidate_host[row], b = cards[1]->candidate_host[row];
    if (a.nonfinite || b.nonfinite)
        throw std::runtime_error("nonfinite constrained logits");
    const auto best = greedy_choice(a, b);
    if (best == UINT32_MAX || !(allowed[best / 32] & (1u << (best % 32))))
        throw std::runtime_error("no token satisfies the decoding constraint");
    return best;
}

uint32_t HybridRunner::reselect(std::span<const uint32_t> allowed, unsigned slot) {
    (void)slot;
    if (allowed.size() != (shape.vocab + 31) / 32)
        throw std::invalid_argument("invalid vocabulary mask");
    uint32_t best = UINT32_MAX;
    if (!sharded_greedy) {
        for (uint32_t i = 0; i < logits.size(); ++i)
            if ((allowed[i / 32] & (1u << (i % 32))) &&
                (best == UINT32_MAX || logits[i] > logits[best]))
                best = i;
    } else {
        core::DeviceGuard guard;
        // The previous projection is complete, including graph replay. Reuse
        // the transient layer scratch after scores, outside the captured graph.
        for (int r : {0, 1}) {
            auto &card = *cards[r];
            check(hipSetDevice(r), r, "select constrained decode device");
            auto scratch = card.scratch;
            auto *mask = scratch.take<uint32_t>(allowed.size());
            check(hipMemcpyAsync(mask, allowed.data(), allowed.size_bytes(),
                                 hipMemcpyHostToDevice, card.stream), r, "upload vocabulary mask");
            check(vocab_candidate(card.scores, shard_width, r * shard_width, card.candidate,
                                  card.candidate_partials, card.stream, mask), r, "masked candidate");
            card.read_greedy();
            check(hipStreamSynchronize(card.stream), r, "read constrained token");
        }
        const auto a = *cards[0]->candidate_host, b = *cards[1]->candidate_host;
        if (a.nonfinite || b.nonfinite)
            throw std::runtime_error("nonfinite constrained logits");
        best = greedy_choice(a, b);
        guard.restore();
    }
    if (best == UINT32_MAX)
        throw std::runtime_error("no token satisfies the decoding constraint");
    return best;
}

void HybridRunner::score(std::span<const uint32_t> tokens, std::span<const uint32_t> targets,
                  Perplexity &result, bool verify) {
    if (tokens.size() != targets.size() ||
        std::ranges::any_of(targets, [this](auto id) { return id >= shape.vocab; }))
        throw std::invalid_argument("invalid scoring targets");
    evaluate(tokens, &result, targets, verify);
}

void HybridRunner::Card::greedy_output(unsigned row, float cap, bool draft) {
    shortlist_greedy = false;
    if (!draft || !enabled("MINFER_MTP_Q8_HEAD", true) || cap ||
        !quant::verify_q8_supported(output_weight)) {
        output(row, 1, cap);
        return;
    }
    const auto *input = path.finish(scratch, final_mixer, row, 1);
    auto tmp = scratch;
    const auto x = tmp.activations(shape.hidden);
    if (draft_table) {
        auto *workspace = tmp.take<unsigned>(quant::draft_shortlist_workspace_words(output_weight));
        check(quant::draft_shortlist_candidate(output_weight, draft_table, input, x,
                                               unsigned(rank) * shard_width, candidate,
                                               workspace, stream),
              rank, "draft shortlist");
        shortlist_greedy = true;
        return;
    }
    check(quant::quantize(input, x, 1, shape.hidden, stream), rank, "draft head quantization");
    const quant::MatmulTarget head{&output_weight, scores};
    check(quant::matmul_shared(x, &head, 1, stream), rank, "draft head");
}

void HybridRunner::evaluate(std::span<const uint32_t> tokens, Perplexity *result,
                     std::span<const uint32_t> targets, bool verify, Output output,
                     uint32_t *greedy_token, unsigned batch_offset, unsigned slot) {
    if (batch_offset > batch || tokens.size() > batch - batch_offset)
        throw std::invalid_argument("input exceeds execution batch");
    if (slot >= sessions_.size())
        throw std::invalid_argument("slot outside parallel execution");
    batch_rows_ = 0;
    core::DeviceGuard guard;
    auto &sess = *sessions_[slot];
    const auto pos = sess.position();
    const unsigned n = tokens.size();
    std::vector<uint32_t> rows;
    if (!hash.heads.empty())
        rows = hash.rows(sess.recent(), tokens);
    pair.check_decode();
    pair.reset_slots();
    const bool fill = output == Output::draft_fill;
    const bool draft = output == Output::draft || fill;
    const bool greedy_output = !result && (output == Output::greedy || output == Output::draft);
    const bool graph_eligible = greedy_output && sharded_greedy && decode_graph && n == 1 && pos != 0 &&
        (!draft || (pair.p2p() && enabled("MINFER_MTP_DRAFT_GRAPH", true)));
    sess.append(tokens);
    try {
        bool graph_ran = false;
        if (graph_eligible) {
            bool graph_values = true;
            const uint32_t token = tokens[0];
            for (int r : {0, 1}) {
                const auto &card = *cards[r];
                if (token >= card.token_table.layout.rows)
                    graph_values = false;
                if (card.ple_used) {
                    if (rows.size() != card.ple_rows_capacity)
                        graph_values = false;
                    else
                        for (auto row : rows)
                            if (row >= card.ple_table_rows) {
                                graph_values = false;
                                break;
                            }
                }
            }
            const auto selection = cards[0]->index.group ? qsa::decode_selection(cards[0]->index, pos)
                                                          : qsa::Selection::inactive;
            const auto variant = size_t(selection);
            if (graph_values) {
                auto &g0 = cards[0]->graphs[slot][variant];
                auto &g1 = cards[1]->graphs[slot][variant];
                bool graphs_ready = g0.ready && g1.ready;
                if (!graphs_ready && !g0.attempted && !g1.attempted &&
                    !cards[0]->graph_broken && !cards[1]->graph_broken) {
                    // Drain the history copy so capture begins on idle streams.
                    for (int r : {0, 1}) {
                        check(hipSetDevice(r), r, "select graph device");
                        check(hipStreamSynchronize(cards[r]->stream), r,
                              "drain before graph capture");
                    }
                    bool built = build_decode_graph(*cards[0], 0, selection, slot, draft);
                    if (built)
                        built = build_decode_graph(*cards[1], 1, selection, slot, draft);
                    if (built) {
                        graphs_ready = true;
                    } else {
                        invalidate_graphs();
                        cards[0]->graph_broken = true;
                        cards[1]->graph_broken = true;
                    }
                }
                if (graphs_ready) {
                    for (int r : {0, 1}) {
                        check(hipSetDevice(r), r, "select parameter device");
                        auto &card = *cards[r];
                        *card.token_host = token;
                        *card.position_host = pos;
                        if (card.ple_used)
                            std::copy(rows.begin(), rows.end(), card.ple_rows_host);
                        check(hipMemcpyAsync(card.token_dev, card.token_host, sizeof(uint32_t),
                                             hipMemcpyHostToDevice, card.stream),
                              r, "upload token parameter");
                        check(hipMemcpyAsync(card.position_dev, card.position_host, sizeof(unsigned),
                                             hipMemcpyHostToDevice, card.stream),
                              r, "upload position parameter");
                        if (card.ple_used)
                            check(hipMemcpyAsync(card.ple_rows_dev, card.ple_rows_host,
                                                 card.ple_rows_capacity * sizeof(uint32_t),
                                                 hipMemcpyHostToDevice, card.stream),
                                  r, "upload PLE rows");
                    }
                    bool launched_any = false;
                    int failed_rank = -1;
                    for (int r : {0, 1}) {
                        check(hipSetDevice(r), r, "select graph launch device");
                        const auto status =
                            hipGraphLaunch(cards[r]->graphs[slot][variant].exec, cards[r]->stream);
                        if (status != hipSuccess) {
                            (void)hipGetLastError();
                            failed_rank = r;
                            break;
                        }
                        launched_any = true;
                    }
                    if (failed_rank >= 0) {
                        if (!launched_any) {
                            // No GPU work was submitted; safe to rebuild ordinary.
                            invalidate_graphs();
                            cards[0]->graph_broken = true;
                            cards[1]->graph_broken = true;
                        } else {
                            // A partially submitted graph can leave a mailbox waiter
                            // behind; drain both cards and discard the session state.
                            for (int r : {0, 1}) {
                                check(hipSetDevice(r), r, "drain partial graph launch");
                                (void)hipStreamSynchronize(cards[r]->stream);
                            }
                            pair.check_decode();
                            throw std::runtime_error("decode graph launch failed on rank " +
                                                     std::to_string(failed_rank));
                        }
                    } else {
                        for (int r : {0, 1}) {
                            check(hipSetDevice(r), r, "select candidate device");
                            cards[r]->read_greedy();
                        }
                        graph_ran = true;
                    }
                }
            }
        }
        if (!graph_ran) {
            for (int r = 0; !fill && r < 2; ++r) {
                check(hipSetDevice(r), r, "select embedding device");
                auto &card = *cards[r];
                if (draft)
                    card.draft_input(tokens, card.path.values(), false);
                else {
                    card.path.embed(card.scratch, card.token_table, tokens);
                    card.scale_embedding(n, embedding_scale);
                }
            }
            std::array<const float *, 2> pending_block{};
            std::array<const uint16_t *, 2> pending_peer{};
            const auto steps = plan.steps();
            for (size_t si = 0; si < steps.size(); ++si) {
                const auto &step = steps[si];
                const auto &spec = step.spec;
                for (bool ffn : {false, true}) {
                    if (ffn && spec.parallel_ffn) {
                        parallel_ffn(si, n, n == 1 && pos != 0 && !result, true);
                        continue;
                    }
                    float *partial[] = {pair.partial(0), pair.partial(1)};
                    std::array<bool, 2> published{};
                    const bool fused = n == 1 && pos != 0 && !result && ffn && si == fused_moe_step &&
                        cards[0]->fused_ready && cards[1]->fused_ready &&
                        defer_decode_branch(spec, ffn, si, steps) &&
                        pending_block[0] == partial[0] && pending_block[1] == partial[1] &&
                        pending_peer[0] == nullptr && pending_peer[1] == nullptr;
                    if (fused) {
                        int failed_rank = -1;
                        for (int r : {0, 1}) {
                            check(hipSetDevice(r), r, "select fused decode device");
                            auto &card = *cards[r];
                            card.prepare_fused(pair);
                            const auto status = moe::launch_fused_decode_branch(
                                card.bound.at(si).ffn_mixer, card.bound.at(si).moe,
                                card.path.shape(), 1, spec.top_k, card.fused, unsigned(r),
                                card.stream);
                            if (status != hipSuccess) {
                                (void)hipGetLastError();
                                failed_rank = r;
                                break;
                            }
                        }
                        if (failed_rank >= 0) {
                            for (int r : {0, 1}) {
                                check(hipSetDevice(r), r, "drain fused decode device");
                                (void)hipStreamSynchronize(cards[r]->stream);
                            }
                            pair.check_decode();
                            throw std::runtime_error(
                                "fused MoE decode branch launch failed on rank " +
                                std::to_string(failed_rank));
                        }
                        pending_block = {partial[0], partial[1]};
                        pending_peer = {};
                        continue;
                    }
                    // Decide once for both ranks. A one-sided fallback must never
                    // reinterpret a buffer of FP32 partials as packed BF16.
                    const bool dense = ffn && spec.ffn == model::FeedForward::dense;
                    const bool publish = !fill && n > 1 && (!dense || dense_peer != DensePeer::off);
                    bool bf16 = !fill && !spec.parallel_ffn && !spec.post_norm_epsilon && peer_bf16 && n >= 32 &&
                                (!dense || dense_peer == DensePeer::bf16);
                    if (bf16 && dense)
                        for (const auto &card : cards)
                            bf16 = bf16 && dense_repacked(card->bound.at(si).dense, n);
                    if (bf16 && !ffn) {
                        for (int r : {0, 1}) {
                            const auto &bs = cards[r]->bound.at(si);
                            const auto &binding = spec.attention == model::Attention::gdn
                                ? *bs.gdn.output : *bs.gqa.output;
                            bf16 = bf16 && quant::repacked_supported(binding, n);
                        }
                    }
                    for (int r : {0, 1}) {
                        check(hipSetDevice(r), r, "select block device");
                        auto &card = *cards[r];
                        const auto &bs = card.bound.at(si);
                        const auto state = sess.layer(r, step.state_id);
                        const bool kv_only = fill && spec.attention == model::Attention::qsa &&
                                             enabled("MINFER_MTP_KV_ONLY", true);
                        const bool batch_fill = kv_only && n >= 2 && n <= max_verify &&
                                                enabled("MINFER_MTP_HC", true);
                        if (batch_fill)
                            card.path.prepare_rows(card.scratch, bs.attn_mixer, n, nullptr, true, true);
                        else
                            card.prepare_block(bs, ffn, n, pending_block[r], pending_peer[r], [&] {
                                card.apply_ple(bs, state.ple, pos, rows);
                            });
                        if (kv_only) {
                            const auto ready = batch_fill ? card.path.ready_row(0) : card.path.ready_input();
                            fill_qsa({r, card.stream, n}, card.scratch, bs.options(card.attention),
                                     bs.gqa, state.kv, {card.index, state.index, bs.index}, pos,
                                     card.path.input(), ready);
                            continue;
                        }
                        auto *peer = publish ? pair.peer_inbox(r) : nullptr;
                        if (ffn)
                            published[r] = card.feed_forward(bs, n, partial[r], peer, bf16, batch_offset);
                        else if (spec.attention == model::Attention::gdn)
                            published[r] =
                                card.recurrent(bs, state.gdn, n, partial[r], peer, bf16);
                        else
                            published[r] = card.attend(bs, state, pos, n, partial[r], peer, bf16);
                    }
                    // In the single-block draft, QSA has already written all persistent
                    // state. No other layer consumes the reduced attention or MoE output.
                    if (fill)
                        break;
                    static const bool defer_enabled = enabled("MINFER_DEFER_MERGE", true);
                    const bool defer_merge = defer_enabled && n > 1 &&
                        (spec.residual == model::Residual::gated ||
                         spec.residual == model::Residual::add) &&
                        bf16 && published[0] && published[1];
                    std::array<const uint16_t *, 2> branch_peer{};
                    if (defer_merge) {
                        for (int r : {0, 1})
                            branch_peer[r] =
                                reinterpret_cast<const uint16_t *>(pair.peer_inbox(1 - r));
                    }
                    pair.reduce(n * shape.hidden, n == 1 && pos != 0 && !result, published, n > 1,
                                bf16, !defer_merge);
                    bool defer_now = step.defer_update(ffn, n);
                    if (!defer_now && n == 1)
                        defer_now = defer_decode_branch(spec, ffn, si, steps);
                    if (defer_now) {
                        pending_block = {partial[0], partial[1]};
                        pending_peer = {branch_peer[0], branch_peer[1]};
                    } else {
                        pending_block = {};
                        pending_peer = {};
                        for (int r : {0, 1}) {
                            check(hipSetDevice(r), r, "select residual device");
                            auto &card = *cards[r];
                            card.update_branch(card.bound[si], ffn, partial[r], n, branch_peer[r]);
                        }
                    }
                }
            }
            if (result) {
                score_rows(targets, *result, verify);
            } else if (output == Output::draft_fill) {
                // Populate draft KV and index without evaluating the vocabulary.
            } else if (greedy_output) {
                for (int r : {0, 1}) {
                    check(hipSetDevice(r), r, "select output device");
                    auto &card = *cards[r];
                    card.greedy_output(n - 1, plan.final_logit_cap(), draft);
                    card.greedy_candidate();
                }
            } else {
                for (int r : {0, 1}) {
                    check(hipSetDevice(r), r, "select output device");
                    cards[r]->output(n - 1, 1, plan.final_logit_cap());
                    cards[r]->read(logits.data() + r * shard_width, 1);
                }
            }
        }
    } catch (...) {
        sess.restore();
        pair.reset_slots();
        throw;
    }
    sess.commit();
    pair.reset_slots();
    try {
        pair.check_decode();
        // The caller advances its prefix keys only after a successful return.
        // Keep both greedy paths inside the same rollback boundary.
        if (greedy_output) {
            const auto a = cards[0]->candidate_host[0];
            const auto b = cards[1]->candidate_host[0];
            if (a.nonfinite || b.nonfinite)
                throw std::runtime_error("empty or nonfinite logits");
            *greedy_token = greedy_choice(a, b);
        } else if (greedy_token) {
            if (logits.empty() ||
                !std::ranges::all_of(logits, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("empty or nonfinite logits");
            *greedy_token = uint32_t(std::ranges::max_element(logits) - logits.begin());
        }
    } catch (...) {
        sess.restore();
        pair.reset_slots();
        throw;
    }
    guard.restore();
}

void HybridRunner::score_rows(std::span<const uint32_t> targets, Perplexity &result, bool verify) {
    std::array<std::array<LogPartition, score_tile>, 2> parts;
    std::vector<float> full;
    if (verify)
        full.resize(std::min<size_t>(targets.size(), score_tile) * shape.vocab);

    for (unsigned start = 0; start < targets.size(); start += score_tile) {
        const unsigned count = std::min<size_t>(score_tile, targets.size() - start);
        for (int r : {0, 1}) {
            check(hipSetDevice(r), r, "select scoring device");
            cards[r]->output(start, count, plan.final_logit_cap());
        }
        for (int r : {0, 1}) {
            auto &card = *cards[r];
            check(hipSetDevice(r), r, "select partition device");
            card.partition(targets.subspan(start, count), parts[r].data());
            if (verify)
                card.read(full.data() + r * count * shard_width, count);
            check(hipStreamSynchronize(card.stream), r, "finish scoring tile");
        }
        for (unsigned i = 0; i < count; ++i) {
            const auto &a = parts[0][i], &b = parts[1][i];
            const double peak = std::max(a.peak, b.peak);
            const double sum = a.sum * std::exp(a.peak - peak) + b.sum * std::exp(b.peak - peak);
            const unsigned target = targets[start + i];
            const double logprob = (target < shard_width ? a.target : b.target) - peak - std::log(sum);
            if (!std::isfinite(logprob))
                throw std::runtime_error("nonfinite target log probability");
            if (verify) {
                for (unsigned r : {0u, 1u})
                    std::copy_n(full.data() + (r * count + i) * shard_width, shard_width,
                                logits.data() + r * shard_width);
                const double maximum = *std::ranges::max_element(logits);
                double total = 0;
                for (float value : logits)
                    total += std::exp(value - maximum);
                const double ref = logits[target] - maximum - std::log(total);
                const double error = std::abs(ref - logprob);
                if (!std::isfinite(error) || error > 1e-8)
                    throw std::runtime_error("log probability mismatch at target " +
                                             std::to_string(result.scored + 1));
                result.max_logprob_error = std::max(result.max_logprob_error, error);
            }
            result.nll -= logprob;
            ++result.scored;
        }
    }
}

} // namespace minfer::engine
