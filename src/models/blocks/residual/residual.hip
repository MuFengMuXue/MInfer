#include "models/blocks/residual/residual.hpp"
#include "kernels/residual/verify.hip.hpp"
#include "kernels/residual/inject_norm.hip.hpp"
#include <cstdlib>
#include <string_view>

namespace minfer::residual {
bool decode_up_mixed_supported(Groups s, const quant::Binding &up) {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_RESIDUAL_DECODE_UP_MIXED");
        if (e && std::string_view(e) == "0")
            return false;
        const char *a = std::getenv("MINFER_RESIDUAL_ACT_QUANT");
        return !a || std::string_view(a) != "0";
    }();
    if (!enabled || s.count != 4 || s.width != 2048 || up.layout.k != 256 ||
        up.layout.rows != s.channels())
        return false;
    const auto &l = up.layout;
    if (l.type != quant::Type::q8 && l.type != quant::Type::iq4)
        return false;
    const size_t bytes = l.type == quant::Type::iq4 ? 128 : 256;
    return up.payload && up.scales && l.scale == quant::Scale::fp16 &&
           l.scale_stride == l.k / 16 && l.payload_bytes == bytes &&
           l.payload_stride >= bytes && l.payload_stride % 16 == 0 &&
           reinterpret_cast<uintptr_t>(up.payload) % alignof(quant::Int8Block) == 0 &&
           reinterpret_cast<uintptr_t>(up.scales) % alignof(uint16_t) == 0;
}

bool up_mixed_supported(Groups s, const quant::Binding &up, unsigned tokens) {
    return s.count == 4 && s.width == 2048 && tokens >= 256 && tokens % 64 == 0 &&
           up.layout.k == 256 && up.layout.rows == s.channels() &&
           quant::repacked_supported(up, tokens) && up.payload && up.scales &&
           reinterpret_cast<uintptr_t>(up.payload) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(up.scales) % 2 == 0;
}

// First, post-PLE and final mixers have no pending branch to inject.
static hipError_t normalize_decode(Groups s, unsigned tokens, float *state, const float *weight,
                                   Workspace tmp, hipStream_t stream, bool fuse_norm) {
    if (s.count == 4 && s.width == 2048 && s.valid(tokens) && state && weight && tmp.normalized &&
        tmp.x.values && tmp.x.scales && !(reinterpret_cast<uintptr_t>(state) % 16) &&
        !(reinterpret_cast<uintptr_t>(weight) % 16) && !(reinterpret_cast<uintptr_t>(tmp.normalized) % 16) &&
        !(reinterpret_cast<uintptr_t>(tmp.x.values) % 4)) {
        inject_normalize_decode<false><<<dim3(s.count, tokens), 512, 0, stream>>>(
            s, nullptr, nullptr, state, weight, tmp.normalized, tmp.x, nullptr);
        return hipGetLastError();
    }
    return rms_norm_quantize(s, tokens, state, weight, tmp.normalized, tmp.x, stream, fuse_norm);
}

hipError_t mix_verify(Groups s, unsigned tokens, Weights w, float *state, Workspace tmp, float *mixed,
                      float *injection, const float *previous, hipStream_t stream, bool fuse_norm) {
    using quant::Type;
    if (!decode_up_mixed_supported(s, w.up) || w.down.layout.k != 8192 ||
        w.down.layout.rows != (injection ? 260 : 256) || !quant::dense_supported(w.down, 1))
        return hipErrorNotSupported;
    if (tokens < 2 || tokens > 8 || (previous && !injection))
        return hipErrorInvalidValue;
    if (!tmp.normalized_ready && !previous) {
        const auto status = normalize_decode(s, tokens, state, w.norm, tmp, stream, fuse_norm);
        if (status != hipSuccess)
            return status;
    } else if (!tmp.normalized_ready && !std::getenv("MINFER_INJECT_NORM") &&
        !std::getenv("MINFER_INJECT_NORM_SPLIT") && !std::getenv("MINFER_INJECT_NORM_MULTIWAVE") &&
        !(reinterpret_cast<uintptr_t>(previous) % 16) && !(reinterpret_cast<uintptr_t>(w.norm) % 16)) {
        inject_normalize_decode<<<dim3(s.count, tokens), 512, 0, stream>>>(
            s, injection, previous, state, w.norm, tmp.normalized, tmp.x, nullptr);
        if (auto status = hipGetLastError(); status != hipSuccess)
            return status;
    } else if (!tmp.normalized_ready) {
        for (unsigned t = 0; t < tokens; ++t) {
            const quant::Activations x{tmp.x.values + t * 8192, tmp.x.scales + t * 256};
            auto *r = state + t * 8192;
            auto *norm = tmp.normalized + t * 8192;
            const auto status = inject_rms_norm_grouped(s, 1, injection + t * 4, previous + t * 2048,
                                                        r, w.norm, norm, x, stream);
            if (status != hipSuccess)
                return status;
        }
    }
    auto launch = [&]<unsigned N>() -> hipError_t {
        auto down = [&]<Type T>() {
            verify_down<T, N><<<unsigned(w.down.layout.rows), 256, 0, stream>>>(
                w.down.payload, w.down.layout.payload_stride,
                reinterpret_cast<const uint16_t *>(w.down.scales), tmp.x, tmp.projected);
        };
        if (w.down.layout.type == Type::q8)
            down.template operator()<Type::q8>();
        else
            down.template operator()<Type::iq4>();
        if (auto status = hipGetLastError(); status != hipSuccess)
            return status;
        auto up = [&]<Type T>() {
            verify_up<T, N><<<64, 1024, 0, stream>>>(
                s, w.up.payload, w.up.layout.payload_stride,
                reinterpret_cast<const uint16_t *>(w.up.scales), tmp.projected, tmp.normalized,
                mixed, tmp.next_input, injection);
        };
        if (w.up.layout.type == Type::q8)
            up.template operator()<Type::q8>();
        else
            up.template operator()<Type::iq4>();
        return hipGetLastError();
    };
    switch (tokens) {
    case 2: return launch.template operator()<2>();
    case 3: return launch.template operator()<3>();
    case 4: return launch.template operator()<4>();
    case 5: return launch.template operator()<5>();
    case 6: return launch.template operator()<6>();
    case 7: return launch.template operator()<7>();
    case 8: return launch.template operator()<8>();
    default: return hipErrorInvalidValue;
    }
}

hipError_t mix(Groups s, unsigned tokens, Weights w, float *residual, Workspace tmp, float *mixed,
               float *injection, hipStream_t stream, bool fuse_norm,
               const float *previous_injection, const float *previous_block,
               const uint16_t *previous_peer) {
    const auto rows = w.down.layout.rows, low = w.up.layout.k;
    const auto dst = tmp.grouped_mixed;
    const bool fuse_up = dst.values != nullptr;
    if (fuse_up != bool(dst.scales) || (fuse_up && !up_mixed_supported(s, w.up, tokens)))
        return hipErrorInvalidValue;
    const bool decode_up = tmp.decode_up;
    if (decode_up && (tokens != 1 || fuse_up || !decode_up_mixed_supported(s, w.up) ||
                      !tmp.x.values || !tmp.x.scales || !tmp.normalized ||
                      bool(tmp.next_input.values) != bool(tmp.next_input.scales)))
        return hipErrorInvalidValue;
    if (!s.valid(tokens) || s.channels() % 32 || !mixed || !tmp.low || (!fuse_up && !tmp.gate) || !tmp.projected ||
        !low || low % 32 || low > INT32_MAX / tokens || rows > INT32_MAX / tokens ||
        w.down.layout.k != s.channels() || w.up.layout.rows != s.channels() ||
        rows != low + (injection ? s.count : 0) ||
        ((previous_injection == nullptr) != (previous_block == nullptr)) ||
        (previous_peer && !previous_block))
        return hipErrorInvalidValue;
    const bool repacked = quant::repacked_supported(w.down, tokens);
    static const bool decode_fuse_enabled = [] {
        const char *e = std::getenv("MINFER_RESIDUAL_DECODE_FUSED");
        return !e || std::string_view(e) != "0";
    }();
    static const bool grouped_norm = [] {
        const char *e = std::getenv("MINFER_RESIDUAL_GROUPED_NORM");
        return !e || std::string_view(e) != "0";
    }();
    const bool grouped = repacked && grouped_norm && rms_norm_grouped_supported(s, tokens);
    const bool decode_fuse = decode_fuse_enabled && previous_block && !repacked && tokens == 1 &&
        !previous_peer && inject_rms_norm_grouped_supported(s, tokens) && tmp.normalized &&
        tmp.x.values && tmp.x.scales;
    const bool fuse_inject = previous_block && grouped && inject_rms_norm_grouped_supported(s, tokens);
    if (previous_block && !fuse_inject && !decode_fuse) {
        const auto status = combine(s, tokens, previous_injection, previous_block, residual, stream,
                                    previous_peer);
        if (status != hipSuccess)
            return status;
    }

    static const bool fuse_down_enabled = [] {
        const char *e = std::getenv("MINFER_RESIDUAL_DOWN_FUSED");
        return !e || std::string_view(e) != "0";
    }();
    static const bool recompute_norm_enabled = [] {
        const char *e = std::getenv("MINFER_RESIDUAL_RECOMPUTE_NORM");
        return !e || std::string_view(e) != "0";
    }();
    const bool recompute_norm = recompute_norm_enabled && fuse_up && grouped && tmp.inv;
    hipError_t status;
    bool fused_down = false;
    if (repacked) {
        if (fuse_inject)
            status = inject_rms_norm_grouped(
                s, tokens, previous_injection, previous_block, residual, w.norm,
                recompute_norm ? nullptr : tmp.normalized, tmp.x, stream, previous_peer,
                recompute_norm ? tmp.inv : nullptr);
        else if (grouped)
            status = rms_norm_grouped(s, tokens, residual, w.norm,
                                      recompute_norm ? nullptr : tmp.normalized, tmp.x, stream,
                                      recompute_norm ? tmp.inv : nullptr);
        else
            status = rms_norm(s, tokens, residual, w.norm, tmp.normalized, stream);
        if (status != hipSuccess)
            return status;
        if (fuse_down_enabled && fuse_up && injection && grouped && tmp.low_x.values &&
            tmp.low_x.scales) {
            const auto mixed_status = quant::matmul_repacked_mixer(
                w.down, tmp.x, tmp.low_x, injection, low, s.count, tokens, stream);
            if (mixed_status == hipSuccess)
                fused_down = true;
            else if (mixed_status != hipErrorNotSupported)
                return mixed_status;
        }
        if (!fused_down) {
            if (grouped)
                status = quant::matmul_repacked(w.down, tmp.x, tmp.projected, tokens, stream);
            if (!grouped || status == hipErrorNotSupported)
                status = quant::project_repacked(w.down, tmp.normalized, tmp.x, tmp.projected, tokens, stream);
            if (status == hipErrorNotSupported) {
                status = quant::quantize(tmp.normalized, tmp.x, tokens, w.down.layout.k, stream);
                if (status == hipSuccess)
                    status = quant::matmul(w.down, tmp.x, tmp.projected, tokens, stream);
            }
        } else {
            status = hipSuccess;
        }
    } else {
        if (tmp.normalized_ready)
            status = hipSuccess;
        else if (decode_fuse)
            status = inject_rms_norm_grouped(s, tokens, previous_injection, previous_block, residual,
                                             w.norm, tmp.normalized, tmp.x, stream, nullptr,
                                             nullptr);
        else if (tokens == 1)
            status = normalize_decode(s, tokens, residual, w.norm, tmp, stream, fuse_norm);
        else
            status = rms_norm_quantize(s, tokens, residual, w.norm, tmp.normalized, tmp.x, stream,
                                       fuse_norm);
        if (status == hipSuccess)
            status = quant::matmul(w.down, tmp.x, tmp.projected, tokens, stream);
    }
    if (status != hipSuccess)
        return status;
    static const bool activate_in_up = [] {
        const char *e = std::getenv("MINFER_RESIDUAL_DECODE_ACT_UP");
        return !e || std::string_view(e) != "0";
    }();
    const bool local_low = decode_up && activate_in_up;
    bool low_quantized = false;
    if (!fused_down && !local_low) {
        static const bool fuse_activate_quantize = [] {
            const char *e = std::getenv("MINFER_RESIDUAL_ACT_QUANT");
            return !e || std::string_view(e) != "0";
        }();
        const bool fuse_act = fuse_activate_quantize && !fuse_up &&
            !quant::repacked_supported(w.up, tokens) && tmp.x.values && tmp.x.scales &&
            reinterpret_cast<uintptr_t>(tmp.x.values) % alignof(quant::Int8Block) == 0 &&
            reinterpret_cast<uintptr_t>(tmp.x.scales) % alignof(float) == 0;
        if (fuse_act) {
            activate_quantize<<<tokens, 128, 0, stream>>>(tmp.projected, low, rows, s.count,
                                                           tmp.low, injection, tmp.x);
            low_quantized = true;
        } else {
            activate<<<tokens, 128, 0, stream>>>(tmp.projected, low, rows, s.count, tmp.low,
                                                 injection);
        }
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
    }
    if (decode_up) {
        if (!local_low && !low_quantized)
            return hipErrorInvalidValue;
        static const bool pair_enabled = [] {
            const char *e = std::getenv("MINFER_RESIDUAL_DECODE_UP_PAIR");
            return !e || std::string_view(e) != "0";
        }();
        const auto launch = [&]<quant::Type T, bool Activate, bool Quantize>() {
            if (pair_enabled && s.width % 64 == 0)
                decode_up_mixed_pair_kernel<T, Activate, Quantize>
                    <<<s.width / 64, 1024, 0, stream>>>(
                        s, w.up.payload, w.up.layout.payload_stride,
                        reinterpret_cast<const uint16_t *>(w.up.scales), tmp.x.values, tmp.x.scales,
                        tmp.normalized, mixed, tmp.next_input, tmp.projected, injection);
            else
                decode_up_mixed_kernel<T, Activate, Quantize><<<s.width / 32, 512, 0, stream>>>(
                    s, w.up.payload, w.up.layout.payload_stride,
                    reinterpret_cast<const uint16_t *>(w.up.scales), tmp.x.values, tmp.x.scales,
                    tmp.normalized, mixed, tmp.next_input, tmp.projected, injection);
        };
        const auto dispatch = [&]<quant::Type T, bool Activate>() {
            if (tmp.next_input.values)
                launch.template operator()<T, Activate, true>();
            else
                launch.template operator()<T, Activate, false>();
        };
        const auto select = [&]<quant::Type T>() {
            if (local_low)
                dispatch.template operator()<T, true>();
            else
                dispatch.template operator()<T, false>();
        };
        if (w.up.layout.type == quant::Type::q8)
            select.template operator()<quant::Type::q8>();
        else
            select.template operator()<quant::Type::iq4>();
        return hipGetLastError();
    }
    if (fuse_up) {
        if (!fused_down) {
            status = quant::quantize_repacked(tmp.low, tmp.x, tokens, low, stream);
            if (status != hipSuccess)
                return status;
        }
        const auto up_x = fused_down ? tmp.low_x : tmp.x;
        const auto launch = [&]<quant::Type T>() {
            if (recompute_norm) {
                up_mixed<T, true><<<dim3(s.width / 32, tokens / 64), 256, 0, stream>>>(
                    w.up.payload, w.up.layout.payload_stride,
                    reinterpret_cast<const uint16_t *>(w.up.scales), up_x, residual, mixed, dst,
                    tokens, tmp.inv, w.norm);
            } else {
                up_mixed<T, false><<<dim3(s.width / 32, tokens / 64), 256, 0, stream>>>(
                    w.up.payload, w.up.layout.payload_stride,
                    reinterpret_cast<const uint16_t *>(w.up.scales), up_x, tmp.normalized, mixed,
                    dst, tokens);
            }
        };
        if (w.up.layout.type == quant::Type::q8)
            launch.template operator()<quant::Type::q8>();
        else
            launch.template operator()<quant::Type::iq4>();
        return hipGetLastError();
    }
    status = quant::project_repacked(w.up, tmp.low, tmp.x, tmp.gate, tokens, stream);
    if (status == hipErrorNotSupported) {
        status = low_quantized ? hipSuccess
                               : quant::quantize(tmp.low, tmp.x, tokens, low, stream);
        if (status == hipSuccess)
            status = quant::matmul(w.up, tmp.x, tmp.gate, tokens, stream);
    }
    if (status != hipSuccess)
        return status;
    collapse<<<dim3((s.width + 127) / 128, tokens), 128, 0, stream>>>(s, tmp.normalized, tmp.gate,
                                                                      mixed);
    return hipGetLastError();
}

hipError_t combine(Groups s, unsigned tokens, const float *injection, const float *block,
                   float *residual, hipStream_t stream, const uint16_t *peer) {
    if (!s.valid(tokens) || !injection || !block || !residual)
        return hipErrorInvalidValue;
    inject<<<dim3((s.width + 127) / 128, tokens), 128, 0, stream>>>(s, injection, block, residual,
                                                                    peer);
    return hipGetLastError();
}
} // namespace minfer::residual
