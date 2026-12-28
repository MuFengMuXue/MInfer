#include "models/blocks/residual/residual.hpp"
#include "kernels/residual/inject_norm.hip.hpp"
#include <cstdlib>
#include <string_view>

namespace minfer::residual {
bool inject_rms_norm_grouped_supported(Groups s, unsigned tokens) {
    return s.valid(tokens) && s.width == 2048 && s.count == 4;
}

hipError_t inject_rms_norm_grouped(Groups s, unsigned tokens, const float *injection,
                                   const float *block, float *residual, const float *weight,
                                   float *output, quant::Activations x, hipStream_t stream,
                                   const uint16_t *peer, float *inv_out) {
    if (!inject_rms_norm_grouped_supported(s, tokens) || !injection || !block || !residual ||
        !weight || !(output || inv_out) || !x.values || !x.scales)
        return hipErrorInvalidValue;
    const char *variant = std::getenv("MINFER_INJECT_NORM");
    const std::string_view mode = variant ? std::string_view(variant) : std::string_view();
    const bool legacy = mode == "0" || mode == "legacy";
    const bool optimized = mode.empty() || mode == "1" || mode == "optimized" || mode == "transpose2";
    if (!legacy && !optimized)
        return hipErrorInvalidValue;
    const char *split_env = std::getenv("MINFER_INJECT_NORM_SPLIT");
    const bool split = optimized && tokens == 1 && !peer &&
        reinterpret_cast<uintptr_t>(block) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(weight) % 16 == 0 &&
        !(split_env && std::string_view(split_env) == "0");
    const bool packed = reinterpret_cast<uintptr_t>(x.values) % alignof(uint32_t) == 0;
    if (split && packed && output && reinterpret_cast<uintptr_t>(residual) % alignof(float4) == 0 &&
        reinterpret_cast<uintptr_t>(output) % alignof(float4) == 0) {
        const char *multi = std::getenv("MINFER_INJECT_NORM_MULTIWAVE");
        if (!multi || std::string_view(multi) != "0") {
            inject_normalize_decode<<<s.count, 512, 0, stream>>>(
                s, injection, block, residual, weight, output, x, inv_out);
            return hipGetLastError();
        }
    }
    auto launch = [&]<bool WriteNorm>() {
        if (legacy || !packed) {
            inject_normalize_grouped<2048, WriteNorm><<<tokens, 256, 0, stream>>>(
                s, tokens, injection, block, residual, weight, output, x, peer, inv_out);
        } else if (split) {
            inject_normalize_grouped_split<2048, WriteNorm><<<tokens * s.count, 64, 0, stream>>>(
                s, tokens, injection, block, residual, weight, output, x, inv_out);
        } else {
            const bool vec = reinterpret_cast<uintptr_t>(block) % 16 == 0 &&
                             (!peer || reinterpret_cast<uintptr_t>(peer) % 8 == 0);
            if (vec)
                inject_normalize_grouped_optimized<2048, WriteNorm, true><<<tokens, 256, 0, stream>>>(
                    s, tokens, injection, block, residual, weight, output, x, peer, inv_out);
            else
                inject_normalize_grouped_optimized<2048, WriteNorm, false><<<tokens, 256, 0, stream>>>(
                    s, tokens, injection, block, residual, weight, output, x, peer, inv_out);
        }
    };
    if (output)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    return hipGetLastError();
}
} // namespace minfer::residual
