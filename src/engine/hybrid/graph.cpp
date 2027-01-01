#include "engine/hybrid/card.hpp"
#include <chrono>
#include <cstdio>

namespace minfer::engine {
using namespace hybrid_detail;

namespace {
bool capture_graph(auto &card, auto &slot, int rank, qsa::Selection selection, auto record) {
    if (slot.attempted)
        return slot.ready;
    const auto t0 = std::chrono::steady_clock::now();
    check(hipSetDevice(rank), rank, "select graph device");
    if (hipStreamBeginCapture(card.stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        slot.attempted = true;
        return false;
    }
    try {
        record();
    } catch (...) {
        hipGraph_t tmp{};
        hipStreamCaptureStatus status{};
        if (hipStreamIsCapturing(card.stream, &status) == hipSuccess &&
            status != hipStreamCaptureStatusNone) {
            if (hipStreamEndCapture(card.stream, &tmp) == hipSuccess && tmp)
                (void)hipGraphDestroy(tmp);
        }
        slot.attempted = true;
        slot.ready = false;
        return false;
    }
    hipGraph_t graph{};
    auto status = hipStreamEndCapture(card.stream, &graph);
    if (status != hipSuccess) {
        slot.attempted = true;
        return false;
    }
    hipGraphExec_t exec{};
    status = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (status != hipSuccess) {
        (void)hipGraphDestroy(graph);
        slot.attempted = true;
        return false;
    }
    slot.build_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
    hipGraphNode_t nodes[4096];
    size_t count = 4096;
    const unsigned node_count = hipGraphGetNodes(graph, nodes, &count) == hipSuccess
        ? unsigned(count) : 0;
    if (std::getenv("MINFER_DECODE_GRAPH_DEBUG")) {
        hipGraphNode_t from[4096], to[4096];
        size_t edges = 4096;
        hipError_t est = hipGraphGetEdges(graph, from, to, &edges);
        unsigned kernels = 0, memcpys = 0, others = 0;
        for (size_t i = 0; i < count && i < 4096; ++i) {
            hipGraphNodeType type{};
            if (hipGraphNodeGetType(nodes[i], &type) == hipSuccess) {
                if (type == hipGraphNodeTypeKernel) ++kernels;
                else if (type == hipGraphNodeTypeMemcpy) ++memcpys;
                else ++others;
            }
        }
        fprintf(stderr, "GRAPH rank=%d selection=%d nodes=%u kernels=%u memcpys=%u others=%u "
                        "edges=%zd esterr=%d build_ms=%.3f\n",
                rank, int(selection), node_count, kernels, memcpys, others,
                est == hipSuccess ? ssize_t(edges) : -1, int(est), slot.build_ms);
    }
    slot.graph = graph;
    slot.exec = exec;
    slot.attempted = true;
    slot.ready = true;
    slot.nodes = node_count;
    return true;
}

} // namespace

bool HybridRunner::build_decode_graph(Card &card, int rank, qsa::Selection selection,
                                      unsigned physical_slot, bool draft) {
    auto &slot = card.graphs.at(physical_slot)[size_t(selection)];
    return capture_graph(card, slot, rank, selection, [&] {
        if (draft)
            card.draft_input({}, card.path.values(), false);
        else {
            card.path.embed_device(card.token_table, card.token_dev, 1);
            card.scale_embedding(1, embedding_scale);
        }
        const auto steps = plan.steps();
        const bool fuse_exchange = !draft && !card.fused_ready && shape.hidden == 2048 &&
            fuse_tp_norm(pair, card.path.shape(), steps);
        const float *pending_block = nullptr;
        const uint16_t *pending_peer = nullptr;
        for (size_t si = 0; si < steps.size(); ++si) {
            const auto &step = steps[si];
            const auto &bs = card.bound.at(si);
            const auto state = session(physical_slot).layer(rank, step.state_id);
            for (bool ffn : {false, true}) {
                if (ffn && step.spec.parallel_ffn) {
                    for (bool routed : {false, true}) {
                        auto *partial = pair.partial(rank);
                        card.project_branch(bs, 1, routed, partial);
                        pair.submit_decode(rank, shape.hidden);
                        card.finish_branch(bs, 1, routed, partial);
                    }
                    continue;
                }
                const bool fused = card.fused_ready && cards[1 - rank]->fused_ready && ffn &&
                    si == fused_moe_step && defer_decode_branch(step.spec, ffn, si, steps) &&
                    pending_block == pair.partial(rank) && pending_peer == nullptr;
                if (fused) {
                    check(hipSetDevice(rank), rank, "select fused graph device");
                    card.prepare_fused(pair);
                    check(moe::launch_fused_decode_branch(
                              bs.ffn_mixer, bs.moe, card.path.shape(), 1, step.spec.top_k,
                              card.fused, unsigned(rank), card.stream),
                          rank, "fused MoE decode branch");
                    pending_block = pair.partial(rank);
                    pending_peer = nullptr;
                    continue;
                }
                check(hipSetDevice(rank), rank, "select graph block device");
                card.prepare_block(bs, ffn, 1, pending_block, pending_peer, [&] {
                    card.apply_ple_device(bs, state.ple, card.position_dev);
                }, fuse_exchange && pending_block ? &pair : nullptr);
                bool published = false;
                if (ffn) {
                    published = card.feed_forward(bs, 1, pair.partial(rank), nullptr, false);
                } else {
                    if (step.spec.attention == model::Attention::gdn)
                        published = card.recurrent(bs, state.gdn, 1, pair.partial(rank), nullptr,
                                                   false);
                    else
                        published = card.attend(bs, state, 0, 1, pair.partial(rank), nullptr,
                                                false, card.position_dev, selection);
                }
                if (published)
                    throw std::runtime_error("unexpected peer publication in decode graph");
                const bool defer = defer_decode_branch(step.spec, ffn, si, steps);
                if (!fuse_exchange || !defer)
                    pair.submit_decode(rank, shape.hidden);
                if (defer) {
                    pending_block = pair.partial(rank);
                    pending_peer = nullptr;
                } else {
                    pending_block = nullptr;
                    pending_peer = nullptr;
                    card.update_branch(bs, ffn, pair.partial(rank), 1, nullptr);
                }
            }
        }
        check(hipSetDevice(rank), rank, "select graph output device");
        card.greedy_output(0, plan.final_logit_cap(), draft);
        card.greedy_launch();
    });
}

bool HybridRunner::replay_verify(std::span<const unsigned> positions, std::span<const uint32_t> inputs,
                                 std::span<const std::vector<uint32_t>> ple_rows) {
    const auto index = cards[0]->index;
    const auto selection = qsa::decode_selection(index, positions[0]);
    // A batch crossing a QSA dispatch threshold uses ordinary submission.
    if (selection != qsa::decode_selection(index, positions.back()))
        return false;
    const auto variant = size_t(selection);
    auto &sess = session();
    for (int r : {0, 1}) {
        auto &card = *cards[r];
        auto &slot = card.graphs.back()[variant];
        if (card.graph_broken || (slot.attempted && !slot.ready))
            return false;
        if (!slot.ready) {
            const bool ok = capture_graph(card, slot, r, selection, [&] {
                run_rows(std::vector<unsigned>(inputs.size()), positions, inputs, ple_rows, true, r, selection);
                slot.captured_history = sess.cards[r].captured;
            });
            // Recording enqueues no writes. Reset accounting before fallback or launch.
            sess.cards[r].captured = 0;
            if (!ok)
                return false;
        }
    }
    for (int r : {0, 1}) {
        auto &card = *cards[r];
        check(hipSetDevice(r), r, "select verify parameters");
        for (unsigned i = 0; i < inputs.size(); ++i) {
            if (ple_rows[i].size() != card.ple_rows_capacity)
                throw std::logic_error("invalid verification PLE rows");
            card.token_host[i] = inputs[i];
            card.position_host[i] = positions[i];
            std::copy(ple_rows[i].begin(), ple_rows[i].end(),
                      card.ple_rows_host + i * card.ple_rows_capacity);
        }
        auto upload = [&](auto *dev, auto *host, size_t count) {
            check(hipMemcpyAsync(dev, host, count * sizeof(*host), hipMemcpyHostToDevice,
                                 card.stream), r, "upload verify parameters");
        };
        upload(card.token_dev, card.token_host, inputs.size());
        upload(card.position_dev, card.position_host, inputs.size());
        upload(card.ple_rows_dev, card.ple_rows_host, inputs.size() * card.ple_rows_capacity);
    }
    for (int r : {0, 1}) {
        auto &card = *cards[r];
        auto &slot = card.graphs.back()[variant];
        check(hipSetDevice(r), r, "select verify graph");
        check(hipGraphLaunch(slot.exec, card.stream), r, "verify graph launch");
    }
    for (int r : {0, 1}) {
        check(hipSetDevice(r), r, "select verify drain");
        check(hipStreamSynchronize(cards[r]->stream), r, "drain verify graph");
        sess.cards[r].captured = cards[r]->graphs.back()[variant].captured_history;
    }
    verify_exchange->check_decode();
    return true;
}

void HybridRunner::invalidate_graphs() {
    core::DeviceGuard guard;
    for (int r : {0, 1}) {
        check(hipSetDevice(r), r, "select graph device");
        auto &card = *cards[r];
        for (auto &per_slot : card.graphs)
            for (auto &g : per_slot) {
                if (g.exec) {
                    (void)hipGraphExecDestroy(g.exec);
                    g.exec = nullptr;
                }
                if (g.graph) {
                    (void)hipGraphDestroy(g.graph);
                    g.graph = nullptr;
                }
                g.attempted = false;
                g.ready = false;
                g.nodes = 0;
                g.build_ms = 0;
            }
        card.graph_broken = false;
    }
    guard.restore();
}

} // namespace minfer::engine
