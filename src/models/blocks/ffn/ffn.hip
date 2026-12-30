#include "models/blocks/ffn/ffn.hpp"
#include "kernels/ffn/activation.hip.hpp"
#include <cstdlib>
#include <string_view>

namespace minfer::ffn {
namespace {
int binary_option(const char *key) {
    const char *env = std::getenv(key);
    if (!env || std::string_view(env) == "1")
        return 1;
    return std::string_view(env) == "0" ? 0 : -1;
}

hipError_t make_hidden(const Weights &w, Workspace tmp, quant::Activations input, unsigned tokens,
                       unsigned slots, unsigned width, hipStream_t stream, const quant::Routing *routes,
                       Layout layout, std::span<char> workspace) {
    static const bool dense_fused = [] {
        const char *e = std::getenv("MINFER_DENSE_GATE_UP_FUSED");
        return !e || std::string_view(e) != "0";
    }();
    if (dense_fused && w.policy == Policy{} && !routes && layout == Layout::repacked) {
        const auto status = quant::dense_swiglu_repacked(w.gate, w.up, input, tmp.hidden,
                                                          tokens, stream, tmp.gate, tmp.up, workspace);
        if (status != hipErrorNotSupported)
            return status;
    }
    if (w.policy == Policy{Activation::gelu_tanh} && routes && routes->wide_tiles &&
        slots / routes->experts >= quant::ExpertTile::wide_columns) {
        static const int fused = binary_option("MINFER_MOE_FUSED");
        if (fused < 0)
            return hipErrorInvalidValue;
        if (fused) {
            const auto status = quant::grouped_geglu(w.gate, w.up, input, tmp.hidden, *routes, stream);
            if (status != hipErrorNotSupported)
                return status;
        }
    }
    if (w.policy == Policy{} && routes && routes->tiles) {
        static const int fused = binary_option("MINFER_MOE_FUSED");
        static const int paired = binary_option("MINFER_MOE_GATE_UP_PAIR");
        if (fused < 0 || paired < 0)
            return hipErrorInvalidValue;
        if (fused) {
            const auto status = quant::grouped_swiglu(w.gate, w.up, input, tmp.hidden, *routes,
                                                       stream, paired != 0);
            if (status != hipErrorNotSupported)
                return status;
        }
    }
    static const bool decode_gate_up_enabled = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_GATE_UP");
        return !e || std::string_view(e) != "0";
    }();
    if (decode_gate_up_enabled && layout == Layout::token_major && tokens == 1) {
        const bool gelu = w.policy.activation == Activation::gelu_tanh;
        hipError_t status = hipErrorNotSupported;
        if (routes && routes->ids && routes->repeat == routes->slots && routes->slots)
            status = quant::grouped_swiglu_decode(w.gate, w.up, input, tmp.hidden, *routes, gelu,
                                                  w.policy.gate_cap, w.policy.up_cap, stream);
        else if (!routes && slots == 1)
            status = quant::dense_swiglu_decode(w.gate, w.up, input, tmp.hidden, gelu,
                                                w.policy.gate_cap, w.policy.up_cap, stream);
        if (status != hipErrorNotSupported)
            return status;
    }
    auto expand = [&](const quant::Binding &matrix, float *dst) {
        if (layout == Layout::repacked)
            return quant::matmul_repacked(matrix, input, dst, tokens, stream);
        return routes ? quant::grouped_matmul(matrix, input, dst, *routes, stream)
                      : quant::matmul(matrix, input, dst, tokens, stream);
    };
    auto status = expand(w.gate, tmp.gate);
    if (status != hipSuccess)
        return status;
    status = expand(w.up, tmp.up);
    if (status != hipSuccess)
        return status;

    const unsigned count = slots * width;
    const unsigned blocks = (count - 1) / 256 + 1;
    if (w.policy == Policy{})
        swiglu<<<blocks, 256, 0, stream>>>(tmp.gate, tmp.up, count);
    else
        gated<<<blocks, 256, 0, stream>>>(tmp.gate, tmp.up, count, w.policy);
    status = hipGetLastError();
    if (status != hipSuccess)
        return status;
    if (layout == Layout::repacked)
        return quant::quantize_repacked(tmp.gate, tmp.hidden, slots, width, stream);
    return quant::quantize(tmp.gate, tmp.hidden, slots, width, stream);
}
} // namespace

hipError_t apply_down(const Weights &w, Workspace tmp, float *output, unsigned tokens,
                      hipStream_t stream, const quant::Routing *routes,
                      const quant::ExpertTile *wide_down_tiles) {
    const auto &down = w.down.layout;
    const unsigned experts = routes ? routes->experts : 1;
    const unsigned slots = routes ? routes->slots : tokens;
    if (!tokens || !slots || !experts || !output ||
        (routes && size_t(tokens) * routes->repeat != slots) ||
        !down.k || down.k % 32 || down.k > UINT32_MAX / slots ||
        down.rows != w.down.layout.rows)
        return hipErrorInvalidValue;
    static const int down_r4 = binary_option("MINFER_MOE_DOWN_R4");
    if (routes && down_r4 < 0)
        return hipErrorInvalidValue;
    if (!routes)
        return quant::matmul(w.down, tmp.hidden, output, tokens, stream);
    auto grouped = *routes;
    grouped.repeat = 1;
    grouped.wide_tiles = wide_down_tiles;
    return quant::grouped_matmul(w.down, tmp.hidden, output, grouped, stream, down_r4 != 0);
}

hipError_t apply_hidden(const Weights &w, Workspace tmp, quant::Activations input,
                        unsigned tokens, hipStream_t stream, const quant::Routing *routes,
                        Layout layout, std::span<char> workspace) {
    const auto &gate = w.gate.layout;
    const auto &down = w.down.layout;
    const unsigned experts = routes ? routes->experts : 1;
    const unsigned slots = routes ? routes->slots : tokens;
    if (!w.policy.valid() || (routes && layout == Layout::repacked) ||
        !tokens || !slots || !experts || !tmp.gate || !tmp.up ||
        (routes && size_t(tokens) * routes->repeat != slots) ||
        !down.k || down.k % 32 || down.k > UINT32_MAX / slots ||
        gate.rows != down.k * experts || gate.k != w.up.layout.k || gate.rows != w.up.layout.rows ||
        gate.k > UINT32_MAX || down.rows != gate.k * experts)
        return hipErrorInvalidValue;
    return make_hidden(w, tmp, input, tokens, slots, down.k, stream, routes, layout, workspace);
}

hipError_t apply(const Weights &w, Workspace tmp, quant::Activations input, float *output,
                 unsigned tokens, hipStream_t stream, const quant::Routing *routes,
                 const quant::ExpertTile *wide_down_tiles, Layout layout, std::span<char> workspace) {
    const auto &gate = w.gate.layout;
    const auto &down = w.down.layout;
    const unsigned experts = routes ? routes->experts : 1;
    const unsigned slots = routes ? routes->slots : tokens;
    if (!w.policy.valid() || (routes && layout == Layout::repacked) ||
        !tokens || !slots || !experts || !tmp.gate || !tmp.up || !output ||
        (routes && size_t(tokens) * routes->repeat != slots) ||
        !down.k || down.k % 32 || down.k > UINT32_MAX / slots ||
        gate.rows != down.k * experts || gate.k != w.up.layout.k || gate.rows != w.up.layout.rows ||
        gate.k > UINT32_MAX || down.rows != gate.k * experts)
        return hipErrorInvalidValue;
    static const int down_r4 = binary_option("MINFER_MOE_DOWN_R4");
    if (routes && down_r4 < 0)
        return hipErrorInvalidValue;
    auto status = make_hidden(w, tmp, input, tokens, slots, down.k, stream, routes, layout, workspace);
    if (status != hipSuccess)
        return status;
    if (layout == Layout::repacked)
        return quant::matmul_repacked(w.down, tmp.hidden, output, tokens, stream, nullptr, false,
                                      workspace);
    return apply_down(w, tmp, output, tokens, stream, routes, wide_down_tiles);
}
} // namespace minfer::ffn
