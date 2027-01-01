#include "engine/hybrid/card.hpp"
#include <algorithm>

namespace minfer::engine {
using namespace hybrid_detail;

HybridRunner::Card::Card(int r, hipStream_t s, const model::ResidentWeights &weights,
                  const model::HybridConfig &config)
    : shape(config.shape), shard_width(shape.shard_width()), scratch_per_token(config.scratch_per_token),
      ffn_norm(config.ffn_norm), normalize_embedding(config.normalize_embedding),
      logit_scale(config.logit_scale), rank(r), stream(s), root{weights.tensors[r], {}},
      attention(config.attention), index(config.index),
      path(r, s, config.plan.residual(), {shape.hidden, shape.streams, attention.rotation.epsilon}) {
    blocks.reserve(shape.layers);
    for (unsigned id = 0; id < shape.layers; ++id)
        blocks.push_back({root.weights, "blk." + std::to_string(id) + "."});
}

HybridRunner::Card::~Card() {
    if (!storage)
        return;
    int saved;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    if (hipSetDevice(rank) == hipSuccess) {
        if (aux.done)
            (void)hipEventDestroy(aux.done);
        if (aux.ready)
            (void)hipEventDestroy(aux.ready);
        if (aux.stream)
            (void)hipStreamDestroy(aux.stream);
        for (auto &per_slot : graphs)
            for (auto &g : per_slot) {
                if (g.exec)
                    (void)hipGraphExecDestroy(g.exec);
                if (g.graph)
                    (void)hipGraphDestroy(g.graph);
            }
        if (candidate_host)
            (void)hipHostFree(candidate_host);
        if (token_host)
            (void)hipHostFree(token_host);
        if (position_host)
            (void)hipHostFree(position_host);
        if (ple_rows_host)
            (void)hipHostFree(ple_rows_host);
        if (scalar_workspace)
            (void)hipFree(scalar_workspace);
        if (draft_table)
            (void)hipFree(draft_table);
        (void)hipFree(storage);
        if (moe_decode_counts)
            (void)hipFree(moe_decode_counts);
        if (fused_storage)
            (void)hipFree(fused_storage);
    }
    if (captured)
        (void)hipSetDevice(saved);
}

void HybridRunner::Card::allocate(unsigned tokens, unsigned capacity, bool fuse_norm, unsigned ple_rows_max) {
    // Index scores and masks are needed only for sparse attention.
    const size_t pools = index.group ? capacity / index.group : 0;
    const size_t selection = pools && pools > index.top_tokens / index.group
        ? pools * (tokens + sizeof(float) * qsa::score_rows(tokens, pools))
        : 0;
    const size_t rows = std::min<size_t>(tokens, score_tile);
    const size_t split = attention.split_parts ? size_t(shape.q_heads / 2) * attention.split_parts *
                                                     (shape.head + 2) * sizeof(float)
                                               : 0;
    const size_t workspace =
        tokens * scratch_per_token + selection + rows * shard_width * sizeof(float) + split;
    const size_t candidate_offset = (workspace + 15) & ~size_t(15);
    const size_t candidate_bytes =
        (sizeof(GreedyCandidate) * max_verify + 15) & ~size_t(15);
    const size_t partial_offset = candidate_offset + candidate_bytes;
    const size_t partial_bytes = (sizeof(GreedyCandidate) * vocab_candidate_partials + 15) & ~size_t(15);
    const size_t token_offset = (partial_offset + partial_bytes + 15) & ~size_t(15);
    const size_t position_offset = (token_offset + max_verify * sizeof(uint32_t) + 15) & ~size_t(15);
    const size_t ple_offset = (position_offset + max_verify * sizeof(unsigned) + 15) & ~size_t(15);
    const size_t ple_bytes = (max_verify * size_t(ple_rows_max) * sizeof(uint32_t) + 15) & ~size_t(15);
    allocated = ple_offset + ple_bytes;
    check(hipMalloc(&storage, allocated), rank, "allocate model scratch");
    scratch = {storage, workspace};
    path.allocate(scratch, tokens, fuse_norm, tokens >= 256 && enabled("MINFER_HC_UP_MIXED", true));
    scores = scratch.take(rows * shard_width);
    size_t scalar_bytes = 0;
    const auto consider = [&](const quant::Binding *w) {
        if (w)
            scalar_bytes = std::max(scalar_bytes, quant::scalar_ffn_workspace(*w, tokens));
    };
    for (const auto &step : bound) {
        if (step.spec.ffn == model::FeedForward::dense) {
            consider(&step.dense.gate);
            consider(&step.dense.up);
            consider(&step.dense.down);
        }
        if (step.spec.attention == model::Attention::gdn) {
            consider(step.gdn.qkv_gate);
            consider(step.gdn.output);
        } else {
            consider(step.gqa.query);
            consider(step.gqa.gate);
            consider(step.gqa.key);
            consider(step.gqa.value);
            consider(step.gqa.output);
        }
    }
    if (scalar_bytes) {
        check(hipMalloc(&scalar_workspace, scalar_bytes), rank, "allocate scalar GEMM workspace");
        scalar_workspace_bytes = scalar_bytes;
        allocated += scalar_bytes;
    }
    candidate = reinterpret_cast<GreedyCandidate *>(storage + candidate_offset);
    candidate_partials = reinterpret_cast<GreedyCandidate *>(storage + partial_offset);
    token_dev = reinterpret_cast<uint32_t *>(storage + token_offset);
    position_dev = reinterpret_cast<unsigned *>(storage + position_offset);
    ple_rows_capacity = ple_rows_max;
    ple_rows_dev = ple_rows_max ? reinterpret_cast<uint32_t *>(storage + ple_offset) : nullptr;
    check(hipHostMalloc(&candidate_host, sizeof(GreedyCandidate) * max_verify,
                        hipHostMallocPortable), rank, "allocate greedy candidate");
    check(hipHostMalloc(&token_host, max_verify * sizeof(uint32_t), hipHostMallocPortable), rank,
          "allocate token parameter");
    check(hipHostMalloc(&position_host, max_verify * sizeof(unsigned), hipHostMallocPortable), rank,
          "allocate position parameter");
    if (ple_rows_max)
        check(hipHostMalloc(&ple_rows_host, max_verify * size_t(ple_rows_max) * sizeof(uint32_t),
                            hipHostMallocPortable),
              rank, "allocate PLE row parameter");
    // Select once per session, before Graph capture. A null buffer selects
    // the original two-kernel path without extra allocation or initialization.
    if (!enabled("MINFER_MOE_GATE_UP_QUANT"))
        return;
    size_t count_groups = 0;
    for (const auto &step : bound) {
        if (step.spec.ffn != model::FeedForward::moe || !step.spec.top_k)
            continue;
        const auto experts = step.moe.router.layout.rows;
        if (!experts || step.moe.routed.gate.layout.rows % experts)
            continue;
        const auto rrows = step.moe.routed.gate.layout.rows / experts;
        const auto srows = step.moe.shared.gate.payload ? step.moe.shared.gate.layout.rows : 0;
        const auto groups = size_t(step.spec.top_k) * ((rrows + 31) / 32) +
                            (srows + 31) / 32;
        count_groups = std::max(count_groups, groups);
    }
    moe_decode_count_capacity = count_groups;
    if (count_groups) {
        check(hipMalloc(&moe_decode_counts, count_groups * sizeof(unsigned)), rank,
              "allocate MoE decode counters");
        allocated += count_groups * sizeof(unsigned);
        check(hipMemsetAsync(moe_decode_counts, 0, count_groups * sizeof(unsigned), stream), rank,
              "clear MoE decode counters");
    }
}

bool HybridRunner::Card::allocate_fused(size_t step) {
    core::DeviceGuard guard;
    check(hipSetDevice(rank), rank, "select fused workspace device");
    release_fused();
    if (bound.size() <= step)
        return false;
    const auto &bs = bound.at(step);
    const auto &shape = path.shape();
    const auto &moe = bs.moe;
    const auto &layout = moe.router.layout;
    const unsigned hidden = unsigned(layout.k);
    const unsigned experts = unsigned(layout.rows);
    const unsigned top_k = bs.spec.top_k;
    const unsigned low_width = unsigned(bs.ffn_mixer.up.layout.k);
    const unsigned expert_rows = unsigned(moe.routed.down.layout.k);
    const unsigned shared_rows = unsigned(moe.shared.down.layout.k);
    const unsigned channels = shape.channels();
    if (!channels || !hidden || !experts || !top_k || !low_width || !expert_rows || !shared_rows ||
        channels % 32 || hidden % 32 || low_width % 32 || expert_rows % 32 || shared_rows % 32 ||
        top_k > experts)
        return false;
    size_t offset = 0;
    auto take = [&](uint64_t bytes) -> size_t {
        const size_t aligned = (offset + 15u) & ~size_t(15u);
        if (bytes > SIZE_MAX - aligned)
            throw std::overflow_error("fused decode workspace overflow");
        offset = aligned + size_t(bytes);
        return aligned;
    };
    try {
        const size_t norm = take(uint64_t(channels) * sizeof(float));
        const size_t norm_v = take(channels);
        const size_t norm_s = take(uint64_t(channels / 32) * sizeof(float));
        const size_t projected = take(uint64_t(low_width + shape.count) * sizeof(float));
        const size_t low = take(uint64_t(low_width) * sizeof(float));
        const size_t low_v = take(low_width);
        const size_t low_s = take(uint64_t(low_width / 32) * sizeof(float));
        const size_t gate = take(uint64_t(channels) * sizeof(float));
        const size_t input_v = take(hidden);
        const size_t input_s = take(uint64_t(hidden / 32) * sizeof(float));
        const size_t logits = take(uint64_t(experts) * sizeof(float));
        const size_t shared_logit = take(sizeof(float));
        const size_t ids = take(uint64_t(top_k) * sizeof(unsigned));
        const size_t order = take(uint64_t(top_k) * sizeof(unsigned));
        const size_t probability = take(uint64_t(top_k) * sizeof(float));
        const size_t routed_count = uint64_t(top_k) * expert_rows;
        const size_t routed_v = take(routed_count);
        const size_t routed_s = take((routed_count / 32) * sizeof(float));
        const size_t shared_v = take(shared_rows);
        const size_t shared_s = take(uint64_t(shared_rows / 32) * sizeof(float));
        const size_t routed_partial = take(uint64_t(top_k) * hidden * sizeof(float));
        const size_t shared_partial = take(uint64_t(hidden) * sizeof(float));
        if (offset > (64u << 20))
            return false;
        check(hipMalloc(&fused_storage, offset), rank, "allocate fused decode workspace");
        fused_bytes = offset;
        allocated += fused_bytes;
        auto *base = reinterpret_cast<char *>(fused_storage);
        fused.normalized = reinterpret_cast<float *>(base + norm);
        fused.norm_x = {reinterpret_cast<int8_t *>(base + norm_v),
                        reinterpret_cast<float *>(base + norm_s)};
        fused.projected = reinterpret_cast<float *>(base + projected);
        fused.low = reinterpret_cast<float *>(base + low);
        fused.low_x = {reinterpret_cast<int8_t *>(base + low_v),
                       reinterpret_cast<float *>(base + low_s)};
        fused.gate = reinterpret_cast<float *>(base + gate);
        fused.input_x = {reinterpret_cast<int8_t *>(base + input_v),
                         reinterpret_cast<float *>(base + input_s)};
        fused.logits = reinterpret_cast<float *>(base + logits);
        fused.shared_logit = reinterpret_cast<float *>(base + shared_logit);
        fused.ids = reinterpret_cast<unsigned *>(base + ids);
        fused.order = reinterpret_cast<unsigned *>(base + order);
        fused.probability = reinterpret_cast<float *>(base + probability);
        fused.routed_hidden = {reinterpret_cast<int8_t *>(base + routed_v),
                               reinterpret_cast<float *>(base + routed_s)};
        fused.shared_hidden = {reinterpret_cast<int8_t *>(base + shared_v),
                               reinterpret_cast<float *>(base + shared_s)};
        fused.routed_partial = reinterpret_cast<float *>(base + routed_partial);
        fused.shared_partial = reinterpret_cast<float *>(base + shared_partial);
        return true;
    } catch (const std::exception &) {
        release_fused();
        return false;
    }
}

void HybridRunner::Card::release_fused() {
    if (!fused_storage)
        return;
    if (hipSetDevice(rank) == hipSuccess)
        (void)hipFree(fused_storage);
    if (allocated >= fused_bytes)
        allocated -= fused_bytes;
    fused_storage = nullptr;
    fused_bytes = 0;
    fused_ready = false;
}

void HybridRunner::Card::prepare_fused(const core::Pair &pair) {
    fused.residual = path.values();
    fused.injection = path.injection_buffer();
    fused.mixed = path.input_buffer();
    fused.partial = pair.partial(unsigned(rank));
    const auto port = pair.decode_port(unsigned(rank));
    fused.local = port.local;
    fused.remote = port.remote;
    fused.failure = port.mapped_failure;
    fused.rank = unsigned(rank);
}

void HybridRunner::Card::create_shared_stream() {
    check(hipStreamCreateWithFlags(&aux.stream, hipStreamNonBlocking), rank, "MoE shared stream");
    check(hipEventCreateWithFlags(&aux.ready, hipEventDisableTiming), rank, "MoE input ready");
    check(hipEventCreateWithFlags(&aux.done, hipEventDisableTiming), rank, "MoE shared done");
}

} // namespace minfer::engine
