#include "models/blocks/moe/moe.hpp"
#include "kernels/moe/routing.hip.hpp"
#include "kernels/moe/verify.hip.hpp"
#include "kernels/moe/grouping.hip.hpp"
#include "kernels/moe/combine.hip.hpp"
#include "kernels/gemm/projection_lds.hip.hpp"
#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace minfer::moe {
namespace {
enum class RouterMode { standard, prefill, decode, both, lds, invalid };

RouterMode router_mode() {
    const char *env = std::getenv("MINFER_MOE_ROUTER");
    const std::string_view mode = env ? env : "lds";
    if (mode == "standard")
        return RouterMode::standard;
    if (mode == "prefill")
        return RouterMode::prefill;
    if (mode == "decode")
        return RouterMode::decode;
    if (mode == "both")
        return RouterMode::both;
    if (mode == "lds")
        return RouterMode::lds;
    return RouterMode::invalid;
}

bool decode_select_shared_env() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_SELECT_SHARED");
        if (e && std::string_view(e) != "1")
            return false;
        const auto on = [](const char *name) {
            const char *v = std::getenv(name);
            return !v || std::string_view(v) != "0";
        };
        return on("MINFER_MOE_DECODE_SORT") && on("MINFER_MOE_DECODE_GATE_UP") &&
               on("MINFER_MOE_DECODE_DOWN") && on("MINFER_MOE_DECODE_SHEXP") &&
               on("MINFER_MOE_DECODE_SHEXP_HELPERS") && on("MINFER_MOE_DECODE_SHARED_DOWN") &&
               on("MINFER_MOE_SELECT_FAST") && on("MINFER_MOE_SELECT_QUANT_FUSED") &&
               on("MINFER_RESIDUAL_DECODE_UP_MIXED") && on("MINFER_RESIDUAL_ACT_QUANT");
    }();
    return enabled;
}

bool shared_down_supported(const Weights &w, Workspace tmp, unsigned width, unsigned tokens) {
    if (tokens != 1 || !w.shared.gate.payload || !w.shared.up.payload || !w.shared.down.payload)
        return false;
    const auto &gate = w.shared.gate.layout;
    const auto &up = w.shared.up.layout;
    const auto &l = w.shared.down.layout;
    if (gate.type != quant::Type::q8 || up.type != quant::Type::q8 ||
        l.type != quant::Type::q8)
        return false;
    if (!l.k || l.k % 32 || l.rows != width || gate.rows != l.k || up.rows != l.k ||
        gate.k != width || up.k != width || l.rows > INT32_MAX || l.k > UINT32_MAX)
        return false;
    if (!w.shared.down.payload || !w.shared.down.scales || l.scale != quant::Scale::fp16 ||
        l.scale_stride != l.k / 16 || l.payload_bytes != l.k ||
        l.payload_stride < l.payload_bytes || l.payload_stride % 16 != 0 ||
        reinterpret_cast<uintptr_t>(w.shared.down.payload) % alignof(quant::Int8Block) != 0 ||
        reinterpret_cast<uintptr_t>(w.shared.down.scales) % alignof(uint16_t) != 0)
        return false;
    return tmp.ffn.hidden.values && tmp.ffn.hidden.scales &&
           reinterpret_cast<uintptr_t>(tmp.ffn.hidden.values) % alignof(quant::Int8Block) == 0 &&
           reinterpret_cast<uintptr_t>(tmp.ffn.hidden.scales) % alignof(float) == 0;
}
} // namespace

bool decode_select_shared_supported(const Weights &w, unsigned tokens, unsigned top_k,
                                    unsigned width) {
    if (!decode_select_shared_env() || tokens != 1 || top_k != 8 || width != 2048)
        return false;
    const auto &router = w.router.layout;
    if (router.rows != 256 || router.k != width)
        return false;
    if (!(w.routing == Routing{} && !w.logit_bias && !w.expert_scale) ||
        !w.shared.policy.valid() || !w.shared.gate.payload || !w.shared.up.payload ||
        !w.shared.down.payload)
        return false;
    const auto &g = w.shared.gate.layout, &u = w.shared.up.layout, &d = w.shared.down.layout;
    if (g.type != quant::Type::q8 || u.type != quant::Type::q8 || d.type != quant::Type::q8)
        return false;
    if (g.k != width || u.k != width || g.rows != 256 || u.rows != 256 || d.k != 256 ||
        d.rows != width)
        return false;
    return quant::dense_supported(w.shared.gate, tokens) &&
           quant::dense_supported(w.shared.up, tokens) &&
           quant::dense_supported(w.shared.down, tokens);
}

hipError_t verify(const Weights &w, VerifyWorkspace tmp, const float *input,
                  quant::Activations ready, float *output, unsigned tokens, hipStream_t stream) {
    const auto &r = w.routed;
    const auto &s = w.shared;
    const quant::Routing routes{tmp.ids, nullptr, 256, 8, 8};
    const char *dpp = std::getenv("MINFER_MOE_GATE_UP_DPP");
    if (tokens < 2 || tokens > 8 || !ready.values || !ready.scales || w.router_input ||
        (dpp && std::string_view(dpp) == "0") || !decode_select_shared_supported(w, 1, 8, 2048) ||
        !w.shared_gate.payload || w.shared_gate.layout.rows != 1 || w.shared_gate.layout.k != 2048 ||
        r.policy != ffn::Policy{} || s.policy != ffn::Policy{} ||
        r.gate.layout.type != quant::Type::iq4 || r.gate.layout.rows != 256 * 256 ||
        !quant::grouped_swiglu_decode_fp32_supported(r.gate, r.up, ready, tmp.routed, routes) ||
        r.down.layout.type != quant::Type::iq4 || r.down.layout.k != 256 ||
        r.down.layout.rows != 256 * 2048 || !quant::dense_supported(r.down, 1))
        return hipErrorNotSupported;
    const auto valid_router = [](const quant::Binding &b) {
        return b.payload && b.layout.type == quant::Type::f32 && b.layout.payload_stride >= 2048 * 4 &&
               b.layout.payload_stride % 4 == 0 && reinterpret_cast<uintptr_t>(b.payload) % 4 == 0;
    };
    if (!valid_router(w.router) || !valid_router(w.shared_gate))
        return hipErrorNotSupported;
    auto launch = [&]<unsigned Tile>() {
        verify_router_shared<Tile><<<dim3(513, (tokens + Tile - 1) / Tile), 64, 0, stream>>>(
            w.router, w.shared_gate, s.gate, s.up, input, ready, tmp.logits, tmp.shared_logits,
            tmp.shared, tokens);
    };
    if (tokens == 2)
        launch.template operator()<2>();
    // Five and six tokens fit in one wave per row without the register
    // pressure of a full eight-token tile. Avoid rereading the router.
    else if (tokens == 5)
        launch.template operator()<5>();
    else if (tokens == 6)
        launch.template operator()<6>();
    else
        launch.template operator()<4>();
    auto status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    verify_routes<<<1, tokens * 64, 0, stream>>>(tmp.logits, tmp.ids, tmp.probability, tmp.masks);
    if ((status = hipGetLastError()) != hipSuccess)
        return status;
    verify_gate_up<<<dim3(64, tokens * 8), 256, 0, stream>>>(
        r.gate, r.up, ready, tmp.ids, tmp.masks, tmp.routed);
    if ((status = hipGetLastError()) != hipSuccess)
        return status;
    status = quant::quantize_pair(tmp.routed, tmp.routed_hidden, tokens * 64,
                                  tmp.shared, tmp.shared_hidden, tokens * 8, stream);
    if (status != hipSuccess)
        return status;
    decode_down_combine<true><<<dim3(256, tokens), 576, 0, stream>>>(
        r.down, s.down, tmp.routed_hidden, tmp.shared_hidden, tmp.ids, tmp.probability,
        tmp.shared_logits, 2048, output, nullptr, false);
    return hipGetLastError();
}

hipError_t apply(const Weights &w, Workspace tmp, const float *input, float *output,
                 unsigned tokens, unsigned top_k, hipStream_t stream, float *peer, bool peer_bf16) {
    const auto &router = w.router.layout;
    auto *wide = tmp.wide_tiles ? tmp.wide_tiles : tmp.wide_down_tiles;
    const bool shared = w.shared.gate.payload != nullptr;
    if (!w.routing.valid() || !w.routed.policy.valid() || (shared && !w.shared.policy.valid()) ||
        !tokens || tokens > 4096 || !top_k || top_k > router.rows || router.rows > max_experts ||
        tokens * top_k > 65535 || !router.k || router.k > INT32_MAX || router.k % 32 ||
        (peer_bf16 && !peer) || !input || !output || !tmp.logits || !tmp.ids || !tmp.order || !tmp.probability ||
        !tmp.partial || (tmp.input_ready && (!tmp.ready_input.values || !tmp.ready_input.scales)) ||
        (wide && (!tmp.tiles || tmp.tiles == wide)) ||
        (tmp.wide_down_tiles && tmp.wide_down_tiles != wide) ||
        (tmp.long_tiles && (!wide || tmp.long_tiles == wide || tmp.long_tiles == tmp.tiles)) ||
        w.routed.gate.layout.k != router.k ||
        shared != bool(w.shared.up.payload) || shared != bool(w.shared.down.payload) ||
        (shared && w.shared.gate.layout.k != router.k) ||
        (w.shared_gate.payload && (!shared || !tmp.shared_logits ||
         w.shared_gate.layout.rows != 1 || w.shared_gate.layout.k != router.k)))
        return hipErrorInvalidValue;

    const unsigned width = router.k, experts = router.rows, slots = tokens * top_k;
    static const auto mode = router_mode();
    if (mode == RouterMode::invalid)
        return hipErrorInvalidValue;
    const bool blocked = mode == RouterMode::both ||
                         mode == (tokens == 1 ? RouterMode::decode : RouterMode::prefill);
    const bool gate_present = w.shared_gate.payload != nullptr;
    static const bool router_gate_enabled = [] {
        const char *e = std::getenv("MINFER_MOE_ROUTER_GATE_FUSED");
        return !e || std::string_view(e) != "0";
    }();
    const auto *router_input = w.router_input ? w.router_input : input;
    bool fused_router = false;
    hipError_t status = hipSuccess;
    if (!w.router_input && router_gate_enabled && !blocked && tokens == 1 && width == 2048) {
        const F32ProjectionTarget targets[2] = {
            {&w.router, tmp.logits},
            {&w.shared_gate, gate_present ? tmp.shared_logits : nullptr},
        };
        status = project_shared_f32(input, width, targets, gate_present ? 2 : 1, stream);
        if (status == hipSuccess)
            fused_router = true;
        else if (status != hipErrorNotSupported)
            return status;
    }
    if (!fused_router) {
        status = mode == RouterMode::lds && tokens >= 256 && width == 2048 && experts == 256
            ? project_lds<2048, 256>(w.router, router_input, tmp.logits, tokens, stream)
            : project(w.router, router_input, tmp.logits, tokens, stream,
                      blocked ? Projection::blocked : Projection::standard);
    }
    if (status != hipSuccess)
        return status;
    // Select the arithmetic from the original batch. Tile counts and all
    // memory accesses below use only the rows actually being evaluated.
    const bool repacked_gate =
        (tokens + tmp.batch_offset) * top_k >= experts * quant::repack_min_routes &&
        w.routed.policy == ffn::Policy{} && tmp.offsets && tmp.repacked_tiles &&
        quant::repacked_moe_gate_supported(w.routed.gate, w.routed.up, experts, tokens, slots,
                                           top_k, tmp.repacked_tiles, tmp.repacked_input,
                                           tmp.ffn.hidden);
    // Share one grouped activation plane between the routed and shared experts.
    const char *option = shared && tokens >= 32 ? std::getenv("MINFER_REPACK_SHARED") : nullptr;
    const bool shared_repack = !option || std::string_view(option) == "1";
    const bool repacked_shared = shared && shared_repack &&
        tmp.repacked_input.values && tmp.repacked_input.scales &&
        w.shared.gate.layout.type == quant::Type::q8 &&
        w.shared.up.layout.type == quant::Type::q8 && w.shared.down.layout.type == quant::Type::q8 &&
        quant::repacked_supported(w.shared.gate, tokens) &&
        quant::repacked_supported(w.shared.up, tokens) &&
        quant::repacked_supported(w.shared.down, tokens);
    const bool eligible_reduce = shared && peer && tokens >= 256 &&
        (repacked_gate || repacked_shared) && width == reduce_width && top_k == reduce_k &&
        (reinterpret_cast<uintptr_t>(tmp.partial) | reinterpret_cast<uintptr_t>(output) |
         reinterpret_cast<uintptr_t>(peer)) % alignof(float4) == 0;
    const char *option_reduce = eligible_reduce ? std::getenv("MINFER_MOE_REDUCE") : nullptr;
    const bool fused_reduce = eligible_reduce &&
        (!option_reduce || std::string_view(option_reduce) == "1");
    // Repacked routed Gate/Up writes only hidden. Its unused FP32 buffers
    // can hold the shared Gate/Up, but the two hidden planes must not alias.
    const auto &aux = tmp.aux;
    const bool overlap = fused_reduce && repacked_gate && repacked_shared &&
        aux.stream && aux.stream != stream && aux.ready && aux.done &&
        aux.hidden.values && aux.hidden.scales && w.shared.down.layout.k <= w.routed.down.layout.k;
    // On an early return the caller may recycle scratch or destroy the TP2
    // output before the main stream has joined the shared stream.
    struct Pending {
        hipStream_t stream{};
        ~Pending() {
            if (stream)
                (void)hipStreamSynchronize(stream);
        }
    } pending;
    if (overlap) {
        if (!tmp.repacked_ready) {
            status = quant::quantize_repacked(input, tmp.repacked_input, tokens, width, stream);
            if (status != hipSuccess)
                return status;
        }
        status = hipEventRecord(aux.ready, stream);
        if (status != hipSuccess)
            return status;
        status = hipStreamWaitEvent(aux.stream, aux.ready, 0);
        if (status != hipSuccess)
            return status;
        pending.stream = aux.stream;
        const ffn::Workspace workspace{tmp.ffn.gate, tmp.ffn.up, aux.hidden};
        status = ffn::apply(w.shared, workspace, tmp.repacked_input, output, tokens,
                            aux.stream, nullptr, nullptr, ffn::Layout::repacked);
        if (status != hipSuccess)
            return status;
        status = hipEventRecord(aux.done, aux.stream);
        if (status != hipSuccess)
            return status;
    }
    static const bool skip_decode_sort = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_SORT");
        return !e || std::string_view(e) != "0";
    }();
    const bool direct_order = tokens == 1 && skip_decode_sort && !tmp.tiles && !wide &&
        !tmp.long_tiles && !tmp.offsets;
    static const bool shared_down_enabled = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_SHARED_DOWN");
        return !e || std::string_view(e) != "0";
    }();
    const bool select_shared = direct_order && tmp.input_ready &&
        decode_select_shared_supported(w, tokens, top_k, width) &&
        !repacked_gate && !repacked_shared && !overlap && !fused_reduce &&
        shared_down_enabled && shared_down_supported(w, tmp, width, tokens) &&
        tmp.ready_input.values && tmp.ready_input.scales &&
        reinterpret_cast<uintptr_t>(tmp.ready_input.values) % alignof(quant::Int8Block) == 0 &&
        reinterpret_cast<uintptr_t>(tmp.ready_input.scales) % alignof(float) == 0 &&
        tmp.shared_hidden.values && tmp.shared_hidden.scales &&
        reinterpret_cast<uintptr_t>(tmp.shared_hidden.values) % alignof(quant::Int8Block) == 0 &&
        reinterpret_cast<uintptr_t>(tmp.shared_hidden.scales) % alignof(float) == 0;
    const quant::Routing gate_routes{tmp.ids, tmp.order, experts, slots, top_k, tmp.tiles,
                                     tmp.wide_tiles, tmp.long_gate_up ? tmp.long_tiles : nullptr};
    const quant::Routing down_routes{tmp.ids, tmp.order, experts, slots, top_k, tmp.tiles,
                                     tmp.wide_tiles, tmp.long_down ? tmp.long_tiles : nullptr};
    static const bool fuse_down = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_DOWN_COMBINE");
        return (!e || std::string_view(e) == "1") && !std::getenv("MINFER_MOE_DOWN_R4");
    }();
    static const int decoupled_mode = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_DECOUPLED");
        if (!e || std::string_view(e) == "1")
            return 1;
        if (std::string_view(e) == "0")
            return 0;
        return -1;
    }();
    if (decoupled_mode < 0)
        return hipErrorInvalidValue;
    const auto &down = w.routed.down;
    const bool down_combine_ok = select_shared && fuse_down &&
        down.layout.type == quant::Type::iq4 && down.layout.k == 256 &&
        down.layout.rows == size_t(width) * experts && quant::dense_supported(down, tokens);
    const bool decouple = down_combine_ok && decoupled_mode != 0 && tmp.ffn.gate &&
        tmp.ffn.up && tmp.ffn.hidden.values && tmp.ffn.hidden.scales &&
        w.shared.gate.layout.rows == 256 && w.shared.up.layout.rows == 256 &&
        w.shared.down.layout.k == 256 &&
        size_t(experts) * down.layout.k == w.routed.gate.layout.rows &&
        quant::grouped_swiglu_decode_fp32_supported(w.routed.gate, w.routed.up, tmp.ready_input,
                                                    tmp.ffn.gate, gate_routes);
    static const bool fast_select = [] {
        const char *e = std::getenv("MINFER_MOE_SELECT_FAST");
        return !e || std::string_view(e) != "0";
    }();
    static const bool fuse_select_quant = [] {
        const char *e = std::getenv("MINFER_MOE_SELECT_QUANT_FUSED");
        return !e || std::string_view(e) != "0";
    }();
    const bool standard_route = w.routing == Routing{} && !w.logit_bias && !w.expert_scale;
    const bool fast_select_ready = fast_select && standard_route && experts == 256 && top_k == 8;
    const bool fuse_select = fuse_select_quant && fast_select_ready && tokens == 1 &&
        direct_order && !repacked_gate && !overlap && width % 32 == 0;
    bool shared_gate_done = fused_router;
    if (select_shared && !decouple) {
        const auto &sg = w.shared.gate;
        const auto &su = w.shared.up;
        const unsigned rows = unsigned(sg.layout.rows);
        const unsigned shared_blocks = (rows + 31u) / 32u;
        const bool gelu = w.shared.policy.activation == ffn::Activation::gelu_tanh;
        decode_select_shared_kernel<quant::Type::q8><<<shared_blocks + 1, 512, 0, stream>>>(
            sg.payload, size_t(sg.layout.payload_stride),
            reinterpret_cast<const uint16_t *>(sg.scales),
            su.payload, size_t(su.layout.payload_stride),
            reinterpret_cast<const uint16_t *>(su.scales), tmp.ready_input, tmp.shared_hidden,
            rows, gelu, w.shared.policy.gate_cap, w.shared.policy.up_cap, tmp.logits, tmp.ids,
            tmp.probability, tmp.order);
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
    } else if (!select_shared && !fuse_select) {
        if (standard_route) {
            if (fast_select_ready) {
                const auto &gate = w.shared_gate.layout;
                const bool fuse_gate = router_gate_enabled && !shared_gate_done &&
                    gate_present && gate.type == quant::Type::f32 && gate.rows == 1 &&
                    gate.k == width &&
                    gate.payload_stride == gate.k * sizeof(float) &&
                    reinterpret_cast<uintptr_t>(w.shared_gate.payload) % alignof(float) == 0 &&
                    reinterpret_cast<uintptr_t>(input) % alignof(float) == 0 &&
                    reinterpret_cast<uintptr_t>(tmp.shared_logits) % alignof(float) == 0;
                if (fuse_gate) {
                    select_routes_top8_gate<<<tokens, 64, 0, stream>>>(
                        tmp.logits, tmp.ids, tmp.probability,
                        direct_order ? tmp.order : nullptr, input,
                        reinterpret_cast<const float *>(w.shared_gate.payload),
                        tmp.shared_logits, width);
                    shared_gate_done = true;
                } else {
                    select_routes_top8<<<tokens, 64, 0, stream>>>(
                        tmp.logits, tmp.ids, tmp.probability,
                        direct_order ? tmp.order : nullptr);
                }
            } else {
                select_routes<true><<<tokens, 64, 0, stream>>>(
                    tmp.logits, experts, top_k, tmp.ids, tmp.probability, {}, nullptr, nullptr,
                    direct_order ? tmp.order : nullptr);
            }
        } else if (fast_select && experts == 128 && top_k == 8 && w.routing == Routing{} &&
                   !w.logit_bias && w.expert_scale) {
            select_routes_top8_scaled<<<tokens, 64, 0, stream>>>(
                tmp.logits, tmp.ids, tmp.probability, w.expert_scale, direct_order ? tmp.order : nullptr);
        } else {
            select_routes<false><<<tokens, 64, 0, stream>>>(
                tmp.logits, experts, top_k, tmp.ids, tmp.probability, w.routing, w.logit_bias,
                w.expert_scale, direct_order ? tmp.order : nullptr);
        }
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
    }
    const unsigned threads = (experts + wave - 1) / wave * wave;
    if (!direct_order) {
        if (tmp.long_tiles)
            group_slots<true, true><<<1, threads, 0, stream>>>(
                tmp.ids, tmp.order, slots, tmp.tiles, experts, tmp.offsets, wide, tmp.long_tiles);
        else if (wide)
            group_slots<true><<<1, threads, 0, stream>>>(tmp.ids, tmp.order, slots, tmp.tiles,
                                                         experts, tmp.offsets, wide);
        else
            group_slots<false><<<1, threads, 0, stream>>>(tmp.ids, tmp.order, slots, tmp.tiles,
                                                          experts, tmp.offsets, nullptr);
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
        if (tmp.offsets) {
            scatter_slots<<<experts, wave, 0, stream>>>(tmp.ids, tmp.order, slots, tmp.offsets);
            status = hipGetLastError();
            if (status != hipSuccess)
                return status;
        }
    }
    const char *tail = repacked_gate ? std::getenv("MINFER_MOE_TAIL8") : nullptr;
    const bool split_tail = !tail || std::string_view(tail) == "1";
    static const bool repack_down = [] {
        const char *env = std::getenv("MINFER_MOE_DOWN_REPACK");
        return !env || std::string_view(env) != "0";
    }();
    // Decide before building tiles: a generic Down cannot consume sorted hidden rows.
    const bool sorted = repacked_gate && repack_down && split_tail && experts == 256 &&
        slots <= quant::ExpertTile::slot_mask && quant::repacked_tile_columns(slots, experts) == 64 &&
        w.routed.gate.layout.type == quant::Type::iq4 && w.routed.gate.layout.k == 2048 &&
        w.routed.gate.layout.rows == size_t(experts) * 256 &&
        down.layout.type == quant::Type::iq4 && down.layout.k == 256 &&
        down.layout.rows == size_t(experts) * 2048 && tmp.partial &&
        reinterpret_cast<uintptr_t>(tmp.partial) % alignof(float4) == 0 &&
        quant::down_repacked_supported(down, experts, slots, tmp.ffn.hidden);
    if (repacked_gate) {
        build_repacked_tiles<<<1, threads, 0, stream>>>(
            tmp.offsets, experts, slots, tmp.repacked_tiles, sorted);
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
    }
    if (!overlap && (repacked_gate || repacked_shared) && !tmp.repacked_ready) {
        status = quant::quantize_repacked(input, tmp.repacked_input, tokens, width, stream);
        if (status != hipSuccess)
            return status;
    }
    if (w.shared_gate.payload && !shared_gate_done) {
        status = project(w.shared_gate, input, tmp.shared_logits, tokens, stream);
        if (status != hipSuccess)
            return status;
    }
    if (!select_shared && (!repacked_gate || (shared && !repacked_shared))) {
        if (fuse_select) {
            const unsigned blocks = width / 32;
            const unsigned qblocks = (blocks + 3) / 4;
            quantize_input_select_top8<<<qblocks + 1, 128, 0, stream>>>(
                input, tmp.input, blocks, tmp.logits, tmp.ids, tmp.probability,
                direct_order ? tmp.order : nullptr);
            status = hipGetLastError();
        } else {
            status = quant::quantize(input, tmp.input, tokens, width, stream);
        }
        if (status != hipSuccess)
            return status;
    }
    const quant::Activations routed_input = select_shared ? tmp.ready_input : tmp.input;
    // select_shared guarantees top-8 direct order, a separate Q8 shared hidden
    // plane and a validated shared Down. Respect explicit grouped Down overrides.
    if (decouple) {
        const auto &sg = w.shared.gate;
        const auto &su = w.shared.up;
        const auto &rg = w.routed.gate;
        const auto &ru = w.routed.up;
        const unsigned srows = unsigned(sg.layout.rows);
        const unsigned rrows = unsigned(rg.layout.rows / experts);
        const bool shared_gelu = w.shared.policy.activation == ffn::Activation::gelu_tanh;
        const bool routed_gelu = w.routed.policy.activation == ffn::Activation::gelu_tanh;
        const unsigned routed_blocks = (rrows / 8u) * slots;
        const unsigned shared_blocks = (srows + 7u) / 8u;
        const unsigned routed_groups = (rrows / 32u) * slots;
        const unsigned shared_groups = (srows + 31u) / 32u;
        const bool fused_quant = rrows % 32u == 0 && srows % 32u == 0 &&
            tmp.decode_counts &&
            size_t(routed_groups) + shared_groups <= tmp.decode_count_capacity;
        const dim3 pair_grid(routed_blocks + shared_blocks);
        const auto launch_pair = [&]<quant::Type T, bool Dpp>() {
            if (fused_quant) {
                decode_gate_up_pair_quant_kernel<T, Dpp><<<pair_grid, 512, 0, stream>>>(
                    rg.payload, size_t(rg.layout.payload_stride),
                    reinterpret_cast<const uint16_t *>(rg.scales), ru.payload,
                    size_t(ru.layout.payload_stride),
                    reinterpret_cast<const uint16_t *>(ru.scales), tmp.ready_input,
                    tmp.ffn.gate, tmp.ffn.hidden, rrows, experts, slots, gate_routes.repeat,
                    routed_gelu, w.routed.policy.gate_cap, w.routed.policy.up_cap, sg.payload,
                    size_t(sg.layout.payload_stride),
                    reinterpret_cast<const uint16_t *>(sg.scales), su.payload,
                    size_t(su.layout.payload_stride),
                    reinterpret_cast<const uint16_t *>(su.scales), tmp.ffn.up, tmp.shared_hidden,
                    srows, shared_gelu, w.shared.policy.gate_cap, w.shared.policy.up_cap,
                    tmp.logits, tmp.ids, tmp.probability, tmp.order, tmp.decode_counts);
            } else {
                decode_gate_up_pair_fp32_kernel<T, Dpp><<<pair_grid, 512, 0, stream>>>(
                    rg.payload, size_t(rg.layout.payload_stride),
                    reinterpret_cast<const uint16_t *>(rg.scales), ru.payload,
                    size_t(ru.layout.payload_stride),
                    reinterpret_cast<const uint16_t *>(ru.scales), tmp.ready_input, tmp.ffn.gate,
                    rrows, experts, slots, gate_routes.repeat, routed_gelu, w.routed.policy.gate_cap,
                    w.routed.policy.up_cap, sg.payload, size_t(sg.layout.payload_stride),
                    reinterpret_cast<const uint16_t *>(sg.scales), su.payload,
                    size_t(su.layout.payload_stride),
                    reinterpret_cast<const uint16_t *>(su.scales), tmp.ffn.up, srows, shared_gelu,
                    w.shared.policy.gate_cap, w.shared.policy.up_cap, tmp.logits, tmp.ids,
                    tmp.probability, tmp.order);
            }
            return hipGetLastError();
        };
        if (rg.layout.type == quant::Type::iq4) {
            const char *e = std::getenv("MINFER_MOE_GATE_UP_DPP");
            status = (!e || std::string_view(e) != "0")
                         ? launch_pair.template operator()<quant::Type::iq4, true>()
                         : launch_pair.template operator()<quant::Type::iq4, false>();
        } else {
            status = launch_pair.template operator()<quant::Type::q8, false>();
        }
        if (status != hipSuccess)
            return status;
        if (!fused_quant) {
            status = quant::quantize_pair(tmp.ffn.gate, tmp.ffn.hidden, rrows * slots / 32u,
                                          tmp.ffn.up, tmp.shared_hidden, srows / 32u, stream);
            if (status != hipSuccess)
                return status;
        }
        decode_down_combine<<<width / 8, 576, 0, stream>>>(
            down, w.shared.down, tmp.ffn.hidden, tmp.shared_hidden, tmp.ids, tmp.probability,
            gate_present ? tmp.shared_logits : nullptr, width, output, peer, peer_bf16);
        return hipGetLastError();
    }
    if (down_combine_ok) {
        status = ffn::apply_hidden(w.routed, tmp.ffn, routed_input, tokens, stream, &gate_routes);
        if (status != hipSuccess)
            return status;
        decode_down_combine<<<width / 8, 576, 0, stream>>>(
            down, w.shared.down, tmp.ffn.hidden, tmp.shared_hidden, tmp.ids, tmp.probability,
            gate_present ? tmp.shared_logits : nullptr, width, output, peer, peer_bf16);
        return hipGetLastError();
    }
    if (repacked_gate) {
        status = quant::grouped_swiglu_repacked(w.routed.gate, w.routed.up, tmp.repacked_input,
                                                tmp.ffn.hidden, tmp.ids, tmp.order, experts, slots,
                                                top_k, tmp.repacked_tiles, tokens, stream, split_tail, sorted);
        if (status != hipSuccess)
            return status;
        auto project_down = [&](quant::DownSlice slice) {
            return quant::grouped_matmul_repacked(down, tmp.ffn.hidden, tmp.partial,
                                                  tmp.ids, tmp.order, experts, slots,
                                                  tmp.repacked_tiles, stream, split_tail, slice, sorted);
        };
        const bool publish_slices = repack_down && overlap && peer_bf16 &&
            down.layout.type == quant::Type::iq4 && down.layout.k == 256 &&
            down.layout.rows == size_t(width) * experts &&
            quant::repacked_tile_columns(slots, experts) == 64;
        // Publish 768 + 768 + 512 columns on the sorted TP2 path. The
        // shorter last transfer leaves less peer traffic after Down finishes.
        const unsigned step = sorted ? 768 : reduce_width / 2;
        if (repack_down)
            status = project_down({0, publish_slices ? step : 0});
        if (publish_slices && status == hipSuccess) {
            // Join shared Down before reusing its events. All 16/32-slot
            // tails have already been computed across the entire width.
            if ((status = hipStreamWaitEvent(stream, aux.done, 0)) != hipSuccess)
                return status;
            const float *gate = gate_present ? tmp.shared_logits : nullptr;
            constexpr unsigned groups = 60; // Leave room for Down on the main stream.
            for (unsigned first = 0; first < reduce_width; first += step) {
                const unsigned count = std::min(step, reduce_width - first);
                if (first && (status = project_down({first, count})) != hipSuccess)
                    return status;
                const bool last = first + count == reduce_width;
                if (!last) {
                    if ((status = hipEventRecord(aux.ready, stream)) != hipSuccess ||
                        (status = hipStreamWaitEvent(aux.stream, aux.ready, 0)) != hipSuccess)
                        return status;
                }
                // peer is typed as float*, but holds two BF16 values per word.
                reduce_shared_slice<<<last ? tokens : groups, count / 4, 0,
                                      last ? stream : aux.stream>>>(
                    tmp.partial + first, tmp.probability, gate, output + first,
                    peer + first / 2, tokens);
                if ((status = hipGetLastError()) != hipSuccess)
                    return status;
                if (!last && (status = hipEventRecord(aux.done, aux.stream)) != hipSuccess)
                    return status;
            }
            // Pair records the system-visible send on the main stream only.
            if ((status = hipStreamWaitEvent(stream, aux.done, 0)) != hipSuccess)
                return status;
            pending.stream = nullptr;
            return hipSuccess;
        }
        if (!repack_down || (!sorted && status == hipErrorNotSupported))
            status = ffn::apply_down(w.routed, tmp.ffn, tmp.partial, tokens, stream, &down_routes,
                                     tmp.wide_down_tiles);
    } else {
        status = ffn::apply_hidden(w.routed, tmp.ffn, routed_input, tokens, stream, &gate_routes);
        if (status == hipSuccess)
            status = ffn::apply_down(w.routed, tmp.ffn, tmp.partial, tokens, stream, &down_routes,
                                     tmp.wide_down_tiles);
    }
    if (status != hipSuccess)
        return status;
    if (shared_down_enabled && !fused_reduce && !repacked_shared &&
        shared_down_supported(w, tmp, width, tokens)) {
        if (!select_shared) {
            status = ffn::apply_hidden(w.shared, tmp.ffn, routed_input, tokens, stream);
            if (status != hipSuccess)
                return status;
        }
        const quant::Activations hidden = select_shared ? tmp.shared_hidden : tmp.ffn.hidden;
        const float *gate = w.shared_gate.payload ? tmp.shared_logits : nullptr;
        const dim3 fused_grid((width + 15) / 16, 1);
        shared_down_combine<<<fused_grid, 128, 0, stream>>>(
            w.shared.down, hidden, tmp.partial, tmp.probability, gate, width, top_k,
            output, peer, peer_bf16);
        return hipGetLastError();
    }
    const dim3 grid((width + 255) / 256, tokens);
    if (!fused_reduce) {
        combine<<<grid, 256, 0, stream>>>(tmp.partial, tmp.probability, output, width, top_k,
                                         shared ? nullptr : peer, !shared && peer_bf16);
        status = hipGetLastError();
        if (status != hipSuccess || !shared)
            return status;
    }
    // In the fused path tmp.partial must keep all routed slots until the reduction.
    if (overlap) {
        status = hipStreamWaitEvent(stream, aux.done, 0);
        if (status == hipSuccess)
            pending.stream = nullptr;
    } else {
        status = ffn::apply(w.shared, tmp.ffn,
                            repacked_shared ? tmp.repacked_input : routed_input,
                            fused_reduce ? output : tmp.partial, tokens, stream, nullptr, nullptr,
                            repacked_shared ? ffn::Layout::repacked : ffn::Layout::token_major);
    }
    if (status != hipSuccess)
        return status;
    const float *gate = w.shared_gate.payload ? tmp.shared_logits : nullptr;
    if (fused_reduce) {
        if (peer_bf16)
            reduce_shared<true><<<tokens, reduce_width / reduce_columns<true>, 0, stream>>>(
                tmp.partial, tmp.probability, gate, output, peer);
        else
            reduce_shared<false><<<tokens, reduce_width / reduce_columns<false>, 0, stream>>>(
                tmp.partial, tmp.probability, gate, output, peer);
    } else {
        add_shared<<<grid, 256, 0, stream>>>(tmp.partial, gate, output, width, peer, peer_bf16);
    }
    return hipGetLastError();
}
} // namespace minfer::moe
