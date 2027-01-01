#include "kernels/gemm/matmul.hpp"
#include "kernels/quant/activation.hip.hpp"
#include "kernels/gemm/gemv.hip.hpp"
#include "kernels/moe/grouped.hip.hpp"
#include "kernels/gemm/gemm.hip.hpp"
#include "kernels/moe/gate_up.hip.hpp"
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <stdexcept>

namespace minfer::quant {
namespace {
__global__ void quantize_blocks(const float *input, Activations x, unsigned blocks) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i / 32 < blocks)
        quantize_value(input[i], x, i);
}

__global__ void quantize_pair_blocks(const float *__restrict__ a, Activations xa,
                                     unsigned ablocks, const float *__restrict__ b,
                                     Activations xb, unsigned bblocks) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    const unsigned group = unsigned(i / 32);
    if (group >= ablocks + bblocks)
        return;
    if (group < ablocks)
        quantize_value(a[i], xa, i);
    else {
        const size_t j = i - size_t(ablocks) * 32;
        quantize_value(b[j], xb, j);
    }
}

// With 9..16 blocks the first two wave64 reductions add only zeros.
// Keep one block per lane and the same 8/4/2/1 reduction tree.
constexpr unsigned short_width = 16;
bool short_down(const Matrix &w, const Routing &g) {
    return g.repeat == 1 && w.blocks > group && w.blocks <= short_width;
}
// IQ4_NL Gate/Up with 65..96 blocks (Gemma 4 K=2816 has 88 blocks): Width=8
// uses all lanes and removes the 40 idle lanes of the second 64-lane pass.
// This changes the FP32 reduction order (route3); MINFER_MOE_GATE_UP_WIDTH=64
// restores the original path.
unsigned iq4_gate_up_width() {
    static const unsigned width = [] {
        const char *e = std::getenv("MINFER_MOE_GATE_UP_WIDTH");
        if (!e)
            return 8u;
        const std::string_view value(e);
        if (value == "8") return 8u;
        if (value == "16") return 16u;
        if (value == "32") return 32u;
        if (value == "64" || value == "0") return 0u;
        throw std::invalid_argument("MINFER_MOE_GATE_UP_WIDTH must be 8, 16, 32 or 64");
    }();
    return width;
}

template <Type T, unsigned Columns>
hipError_t launch_grouped(Matrix w, Activations x, float *output, Routing g, hipStream_t stream) {
    const unsigned tiles = tile_capacity<Columns>(g.slots, g.experts);
    if constexpr (T == Type::iq4) {
        if (short_down(w, g)) {
            if (w.blocks == paired_down_blocks) {
                if constexpr (Columns == ExpertTile::wide_columns) {
                    if (w.rows % (2 * groups) == 0) {
                        const dim3 grid(w.rows / (2 * groups), tiles);
                        grouped_gemm<T, group, Columns, true, 2><<<grid, threads, 0, stream>>>(w, x, output, g);
                        return hipGetLastError();
                    }
                }
                const dim3 grid((w.rows + groups - 1) / groups, tiles);
                grouped_gemm<T, group, Columns, true><<<grid, threads, 0, stream>>>(w, x, output, g);
                return hipGetLastError();
            }
            constexpr unsigned rows = threads / short_width;
            const dim3 grid((w.rows + rows - 1) / rows, tiles);
            grouped_gemm<T, short_width, Columns><<<grid, threads, 0, stream>>>(w, x, output, g);
            return hipGetLastError();
        }
        if (g.repeat > 1 && w.blocks > 64 && w.blocks <= 96) {
            const auto run = [&]<unsigned W>() -> hipError_t {
                constexpr unsigned rows = threads / W;
                if constexpr (W == 8 && Columns == ExpertTile::wide_columns) {
                    // Share each routed activation across two complete IQ4 rows.
                    if (w.blocks == 88 && w.rows % (2 * rows) == 0) {
                        const dim3 grid(w.rows / (2 * rows), tiles);
                        grouped_gemm<T, W, Columns, false, 2><<<grid, threads, 0, stream>>>(w, x, output, g);
                        return hipGetLastError();
                    }
                }
                const dim3 grid((w.rows + rows - 1) / rows, tiles);
                grouped_gemm<T, W, Columns><<<grid, threads, 0, stream>>>(w, x, output, g);
                return hipGetLastError();
            };
            switch (iq4_gate_up_width()) {
            case 8: return run.template operator()<8>();
            case 16: return run.template operator()<16>();
            case 32: return run.template operator()<32>();
            default: break;
            }
        }
    }
    // For short K the first three wave64 reductions only add zeros.
    // Longer K retains the original 64-lane accumulation order.
    if (w.blocks <= group) {
        const dim3 grid((w.rows + groups - 1) / groups, tiles);
        grouped_gemm<T, group, Columns><<<grid, threads, 0, stream>>>(w, x, output, g);
    } else {
        const dim3 grid((w.rows + 1) / 2, tiles);
        grouped_gemm<T, 64, Columns><<<grid, threads, 0, stream>>>(w, x, output, g);
    }
    return hipGetLastError();
}

enum class WideMode { base, short_k, invalid };

WideMode wide_mode() {
    const char *env = std::getenv("MINFER_PREFILL_GEMM");
    if (!env || !std::strcmp(env, "short"))
        return WideMode::short_k;
    if (!std::strcmp(env, "base"))
        return WideMode::base;
    return WideMode::invalid;
}

bool iq4_pairs_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_IQ4_GEMV_PAIRS");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

bool q8_halves_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_Q8_GEMV_HALVES");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

bool iq4_pairs_stage_enabled() {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_IQ4_GEMV_STAGE");
        return !e || std::string_view(e) != "0";
    }();
    return enabled;
}

template <Type T>
hipError_t launch(Matrix w, Activations x, float *output, unsigned tokens, hipStream_t stream,
                  unsigned columns, float *peer) {
    if (tokens == 1) {
        if constexpr (T == Type::iq4) {
            if (w.blocks == 128 && w.rows >= 65536 && iq4_pairs_enabled()) {
                const SharedMatmulTarget target{w.payload, w.scales, w.stride, output, w.rows};
                gemv_iq4_pairs<128, false, true><<<(w.rows + 15) / 16, 256, 0, stream>>>(
                    x, target, {}, {}, {});
                return hipGetLastError();
            }
            if (w.rows >= 4096 && w.rows <= 16384 && iq4_pairs_enabled() &&
                (w.blocks == 64 || w.blocks == 96 || w.blocks == 128 || w.blocks == 160 ||
                 w.blocks == 192 || w.blocks == 272)) {
                const SharedMatmulTarget target{w.payload, w.scales, w.stride, output, w.rows};
                const unsigned grid = (w.rows + 7) / 8;
                const bool stage = iq4_pairs_stage_enabled();
                auto run = [&]<unsigned Blocks>() {
                    if constexpr (Blocks == 96 || Blocks == 160 || Blocks == 272) {
                        if (stage) {
                            gemv_iq4_pairs<Blocks, false, true>
                                <<<(w.rows + 15) / 16, 256, 0, stream>>>(x, target, {}, {}, {});
                            return;
                        }
                    }
                    gemv_iq4_pairs<Blocks><<<grid, threads, 0, stream>>>(x, target, {}, {}, {});
                };
                switch (w.blocks) {
                case 64: run.template operator()<64>(); break;
                case 96: run.template operator()<96>(); break;
                case 128: run.template operator()<128>(); break;
                case 160: run.template operator()<160>(); break;
                case 192: run.template operator()<192>(); break;
                default: run.template operator()<272>(); break;
                }
                return hipGetLastError();
            }
        }
        if constexpr (T == Type::q8) {
            const bool projection = w.rows >= 4096 && w.rows <= 8192 &&
                                    (w.blocks == 64 || w.blocks == 128 || w.blocks == 192);
            const bool vocab = w.rows >= 65536 &&
                               (w.blocks == 128 || w.blocks == 160);
            if ((projection || vocab) && q8_halves_enabled()) {
                const SharedMatmulTarget target{w.payload, w.scales, w.stride, output, w.rows};
                const unsigned grid = (w.rows - 1) / 16 + 1;
                if (w.blocks == 64)
                    gemv_q8_halves<64><<<grid, 256, 0, stream>>>(x, target);
                else if (w.blocks == 128)
                    gemv_q8_halves<128><<<grid, 256, 0, stream>>>(x, target);
                else if (w.blocks == 160)
                    gemv_q8_halves<160><<<grid, 256, 0, stream>>>(x, target);
                else
                    gemv_q8_halves<192><<<grid, 256, 0, stream>>>(x, target);
                return hipGetLastError();
            }
        }
        static const bool wave_enabled = [] {
            const char *e = std::getenv("MINFER_DECODE_GEMV_WAVE");
            return !e || std::string_view(e) != "0";
        }();
        static const bool rows_enabled = [] {
            const char *e = std::getenv("MINFER_DECODE_GEMV_ROWS");
            return !e || std::string_view(e) != "0";
        }();
        if (wave_enabled && rows_enabled && w.blocks == 256 && w.rows && w.rows <= 1024) {
            if (w.rows == 256 || w.rows == 260) {
                const char *e = std::getenv("MINFER_DECODE_HC_PAIRS");
                if (!e || std::string_view(e) != "0") {
                    gemv_wave_pairs<T><<<w.rows, 256, 0, stream>>>(w, x, output);
                    return hipGetLastError();
                }
            }
            constexpr unsigned rows_per_block = T == Type::iq4 ? 1u : 4u;
            const dim3 grid((w.rows + rows_per_block - 1) / rows_per_block);
            gemv_wave_rows<T, rows_per_block><<<grid, 256, 0, stream>>>(w, x, output);
        } else if (wave_enabled && w.blocks == 256 && w.rows && w.rows <= 1024) {
            gemv_wave<T><<<w.rows, 64, 0, stream>>>(w, x, output);
        } else {
            gemv<T><<<(w.rows + groups - 1) / groups, threads, 0, stream>>>(w, x, output);
        }
    } else if (columns == wide_columns) {
        static const auto mode = wide_mode();
        if (mode == WideMode::invalid)
            return hipErrorInvalidValue;
        const bool short_k = w.blocks == group && mode == WideMode::short_k;
        const dim3 grid((w.rows + wide_columns - 1) / wide_columns,
                        (tokens + wide_columns - 1) / wide_columns);
        if constexpr (T == Type::q8) {
            if (peer)
                wide_q8<true><<<grid, wide_threads, 0, stream>>>(w, x, output, tokens, peer);
            else if (short_k)
                wide_q8<false, true><<<grid, wide_threads, 0, stream>>>(w, x, output, tokens, nullptr);
            else
                wide_q8<false><<<grid, wide_threads, 0, stream>>>(w, x, output, tokens, nullptr);
        } else if constexpr (T == Type::iq4) {
            if (peer)
                wide_iq4<true><<<grid, wide_threads, 0, stream>>>(w, x, output, tokens, peer);
            else if (short_k)
                wide_iq4<false, true><<<grid, wide_threads, 0, stream>>>(w, x, output, tokens, nullptr);
            else
                wide_iq4<false><<<grid, wide_threads, 0, stream>>>(w, x, output, tokens, nullptr);
        } else
            return hipErrorInvalidValue;
    } else {
        const dim3 grid((w.rows + groups * tile_rows - 1) / (groups * tile_rows),
                        (tokens + columns - 1) / columns);
        if (columns == 4)
            gemm<T, 4><<<grid, threads, 0, stream>>>(w, x, output, tokens);
        else
            gemm<T, 2><<<grid, threads, 0, stream>>>(w, x, output, tokens);
    }
    return hipGetLastError();
}
} // namespace

hipError_t quantize(const float *input, Activations x, unsigned tokens, unsigned k, hipStream_t stream) {
    const auto blocks = size_t(tokens) * (k / 32);
    if (!input || !x.values || !x.scales || !blocks || k % 32 || blocks > UINT32_MAX)
        return hipErrorInvalidValue;
    quantize_blocks<<<(blocks + 3) / 4, threads, 0, stream>>>(input, x, blocks);
    return hipGetLastError();
}

namespace {
bool bind_matrix(const Binding &weights, Matrix &w) {
    const auto &l = weights.layout;
    if (!weights.payload || !weights.scales || !l.k || l.k % 32 || l.k > UINT32_MAX ||
        !l.rows || l.rows > INT32_MAX)
        return false;
    if (l.scale != Scale::fp16 || l.scale_stride != l.k / 16 || l.payload_stride < l.payload_bytes ||
        l.payload_stride % 16 || l.payload_bytes != (l.type == Type::iq4 ? l.k / 2 : l.k) ||
        reinterpret_cast<uintptr_t>(weights.payload) % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(weights.scales) % alignof(uint16_t))
        return false;
    w = {weights.payload, reinterpret_cast<const uint16_t *>(weights.scales), unsigned(l.rows),
         unsigned(l.k / 32), l.payload_stride};
    return true;
}

template <class Launch>
hipError_t dispatch(const Binding &weights, Activations x, float *output, Launch run) {
    Matrix w;
    if (!x.values || !x.scales || !output || reinterpret_cast<uintptr_t>(x.values) % alignof(Int8Block) ||
        !bind_matrix(weights, w))
        return hipErrorInvalidValue;
    switch (weights.layout.type) {
    case Type::iq4:
        return run.template operator()<Type::iq4>(w);
    case Type::q8:
        return run.template operator()<Type::q8>(w);
    default:
        return hipErrorInvalidValue;
    }
}

// Environment overrides only affect automatic multi-token dispatch. Each
// type is configured once, independently of explicit microbenchmark choices.
enum class TileMode { automatic, narrow, wide, invalid };

TileMode tile_mode(const char *name) {
    const char *value = std::getenv(name);
    if (!value)
        return TileMode::automatic;
    if (std::strcmp(value, "0") == 0)
        return TileMode::narrow;
    if (std::strcmp(value, "32") == 0)
        return TileMode::wide;
    return TileMode::invalid;
}

unsigned automatic_columns(const QuantLayout &layout, unsigned tokens) {
    if (tokens >= wide_columns) {
        static const auto q8 = tile_mode("MINFER_Q8_TILE");
        static const auto iq4 = tile_mode("MINFER_IQ4_TILE");
        const auto mode = layout.type == Type::q8 ? q8 : iq4;
        if (mode == TileMode::invalid)
            return UINT32_MAX;
        if (mode == TileMode::wide)
            return wide_columns;
        if (mode == TileMode::narrow)
            return narrow_columns(layout, tokens);
    }
    return gemm_columns(layout, tokens);
}
} // namespace

bool dense_supported(const Binding &weights, unsigned tokens) {
    if (!tokens || tokens > 4096)
        return false;
    Matrix w;
    if (!bind_matrix(weights, w))
        return false;
    const auto type = weights.layout.type;
    return type == Type::iq4 || type == Type::q8;
}

hipError_t matmul(const Binding &weights, Activations x, float *output, unsigned tokens,
                  hipStream_t stream, unsigned tile_columns, float *peer) {
    if (!tile_columns)
        tile_columns = automatic_columns(weights.layout, tokens);
    if (!tokens || tokens > 4096 ||
        (tile_columns != 2 && tile_columns != 4 && tile_columns != wide_columns))
        return hipErrorInvalidValue;
    if (peer && (tokens < wide_columns || tile_columns != wide_columns || weights.layout.rows % 4 ||
                 reinterpret_cast<uintptr_t>(output) % 16 || reinterpret_cast<uintptr_t>(peer) % 16))
        return hipErrorNotSupported;
    return dispatch(weights, x, output, [&]<Type T>(Matrix w) {
        return launch<T>(w, x, output, tokens, stream, tile_columns, peer);
    });
}

hipError_t matmul_shared(Activations x, const MatmulTarget *targets, unsigned count,
                         hipStream_t stream) {
    if (!x.values || !x.scales || !targets || !count || count > matmul_shared_max_targets)
        return hipErrorInvalidValue;
    if (reinterpret_cast<uintptr_t>(x.values) % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(x.scales) % alignof(float))
        return hipErrorNotSupported;
    Matrix m[matmul_shared_max_targets]{};
    SharedMatmulTarget desc[matmul_shared_max_targets]{};
    Type type{};
    unsigned blocks = 0;
    bool whole_groups = true;
    uint64_t total = 0;
    for (unsigned i = 0; i < count; ++i) {
        if (!targets[i].weight || !targets[i].output)
            return hipErrorInvalidValue;
        const Binding &w = *targets[i].weight;
        if (!bind_matrix(w, m[i]))
            return hipErrorNotSupported;
        if (w.layout.type != Type::q8 && w.layout.type != Type::iq4)
            return hipErrorNotSupported;
        if (i == 0) {
            type = w.layout.type;
            blocks = m[i].blocks;
        } else if (w.layout.type != type || m[i].blocks != blocks) {
            return hipErrorNotSupported;
        }
        if (blocks == 256 && m[i].rows <= 1024)
            return hipErrorNotSupported;
        // A four-row group must never straddle two output buffers.
        whole_groups = whole_groups && m[i].rows % shared_pair_rows == 0;
        total += m[i].rows;
        if (total > UINT32_MAX)
            return hipErrorNotSupported;
        desc[i] = {m[i].payload, m[i].scales, m[i].stride, targets[i].output, m[i].rows};
    }
    if (!blocks)
        return hipErrorNotSupported;
    if (type == Type::iq4 && blocks == 128 && total >= 4096 && total <= 8192 &&
        iq4_pairs_enabled()) {
        gemv_iq4_pairs<128, true><<<unsigned((total + 7) / 8), threads, 0, stream>>>(
            x, desc[0], desc[1], desc[2], desc[3]);
        return hipGetLastError();
    }
    if (type == Type::q8 && blocks == 128 && total >= 4096 && total <= 8192 &&
        q8_halves_enabled()) {
        gemv_q8_halves<128, true><<<unsigned((total + 15) / 16), 256, 0, stream>>>(
            x, desc[0], desc[1], desc[2], desc[3]);
        return hipGetLastError();
    }
    static const bool helper_enabled = [] {
        const char *e = std::getenv("MINFER_SHARED_QUANT_HELPER");
        return !e || std::string_view(e) != "0";
    }();
    const bool helper = helper_enabled && blocks == 64;
    if (helper && type == Type::q8 && whole_groups) {
        const char *e = std::getenv("MINFER_SHARED_QUANT_PAIRS");
        if (!e || std::string_view(e) != "0") {
            shared_matmul_pairs_q8<<<unsigned(total / shared_pair_rows), 128, 0, stream>>>(
                reinterpret_cast<const char *>(x.values), x.scales, desc[0], desc[1], desc[2],
                desc[3]);
            return hipGetLastError();
        }
    }
    const unsigned grid = helper ? unsigned((total + 7) / 8) : unsigned((total + 15) / 16);
    const auto launch = [&]<Type T>() {
        if (helper)
            shared_matmul_helper_kernel<T, 8><<<grid, 512, 0, stream>>>(
                reinterpret_cast<const char *>(x.values), x.scales, desc[0], desc[1], desc[2],
                desc[3], blocks);
        else
            shared_matmul_kernel<T><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const char *>(x.values), x.scales, desc[0], desc[1], desc[2],
                desc[3], blocks);
        return hipGetLastError();
    };
    if (type == Type::q8)
        return launch.template operator()<Type::q8>();
    return launch.template operator()<Type::iq4>();
}

hipError_t grouped_geglu(const Binding &gate, const Binding &up, Activations input,
                         Activations hidden, Routing g, hipStream_t stream) {
    if (!g.wide_tiles || g.repeat <= 1 || gate.layout.type != Type::iq4 ||
        up.layout.type != Type::iq4 || gate.layout.k != geglu_blocks * 32 ||
        iq4_gate_up_width() != group)
        return hipErrorNotSupported;
    if (!g.ids || !g.order || !g.experts || !g.slots || g.slots > 65535 ||
        g.slots % g.repeat || !hidden.values || !hidden.scales ||
        gate.layout.rows % g.experts || gate.layout.rows != up.layout.rows ||
        gate.layout.k != up.layout.k)
        return hipErrorInvalidValue;
    Matrix a, b;
    if (!bind_matrix(gate, a) || !bind_matrix(up, b) || !input.values || !input.scales ||
        reinterpret_cast<uintptr_t>(input.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    a.rows /= g.experts;
    b.rows /= g.experts;
    if (a.rows % 32)
        return hipErrorNotSupported;
    const dim3 grid(a.rows / 32, tile_capacity<ExpertTile::wide_columns>(g.slots, g.experts));
    fused_geglu<<<grid, 256, 0, stream>>>(a, b, input, hidden, g);
    return hipGetLastError();
}

hipError_t grouped_swiglu(const Binding &gate, const Binding &up, Activations input,
                          Activations hidden, Routing g, hipStream_t stream, bool paired) {
    if (!g.ids || !g.order || !g.tiles || !g.experts || !g.slots || g.slots > 65535 ||
        !g.repeat || g.slots % g.repeat || !hidden.values || !hidden.scales ||
        gate.layout.rows % g.experts || gate.layout.rows != up.layout.rows ||
        gate.layout.k != up.layout.k)
        return hipErrorInvalidValue;
    if (gate.layout.k != expert_blocks * 32 || gate.layout.type != up.layout.type ||
        (gate.layout.rows / g.experts) % 32)
        return hipErrorNotSupported;
    Matrix b;
    if (!bind_matrix(up, b))
        return hipErrorInvalidValue;
    b.rows /= g.experts;
    return dispatch(gate, input, hidden.scales, [&]<Type T>(Matrix a) {
        a.rows /= g.experts;
        if (g.wide_tiles) {
            constexpr unsigned cols = ExpertTile::wide_columns;
            const dim3 grid(a.rows / 32, tile_capacity<cols>(g.slots, g.experts));
            if constexpr (T == Type::iq4) {
                if (paired) {
                    if (g.long_tiles) {
                        constexpr unsigned span = ExpertTile::long_columns;
                        const dim3 large(a.rows / 32, tile_capacity<span>(g.slots, g.experts));
                        fused_expert<T, span, 2><<<large, expert_threads<span>, 0, stream>>>(
                            a, b, input, hidden, g);
                    } else {
                        fused_expert<T, cols, 2><<<grid, expert_threads<cols>, 0, stream>>>(
                            a, b, input, hidden, g);
                    }
                    return hipGetLastError();
                }
            }
            fused_expert<T, cols><<<grid, expert_threads<cols>, 0, stream>>>(a, b, input, hidden, g);
        } else {
            const dim3 grid(a.rows / 32, tile_capacity(g.slots, g.experts));
            fused_expert<T, ExpertTile::columns><<<grid, expert_threads<ExpertTile::columns>, 0, stream>>>(
                a, b, input, hidden, g);
        }
        return hipGetLastError();
    });
}

hipError_t grouped_swiglu_decode(const Binding &gate, const Binding &up, Activations input,
                                 Activations hidden, const Routing &g, bool gelu_tanh,
                                 float gate_cap, float up_cap, hipStream_t stream) {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_GATE_UP");
        return !e || std::string_view(e) != "0";
    }();
    if (!enabled)
        return hipErrorNotSupported;
    if (!g.ids || !g.experts || !g.slots || g.repeat != g.slots || g.tiles || g.wide_tiles)
        return hipErrorNotSupported;
    Matrix a, b;
    if (!bind_matrix(gate, a) || !bind_matrix(up, b))
        return hipErrorInvalidValue;
    if (a.rows != b.rows || a.blocks != b.blocks || a.blocks != 64 || a.rows % g.experts ||
        gate.layout.type != up.layout.type || gate.layout.rows != up.layout.rows ||
        reinterpret_cast<uintptr_t>(input.values) % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(input.scales) % alignof(float) ||
        reinterpret_cast<uintptr_t>(hidden.scales) % alignof(float))
        return hipErrorNotSupported;
    const unsigned rows = unsigned(a.rows / g.experts);
    if (!rows || rows % 32)
        return hipErrorNotSupported;
    const unsigned blocks = 64;
    const dim3 grid(rows / 32, g.slots);
    if (gate.layout.type == Type::iq4)
        decode_gate_up<Type::iq4><<<grid, 1024, 0, stream>>>(
            a, b, input, hidden, g.ids, g.experts, g.slots, rows, g.repeat, gelu_tanh, gate_cap,
            up_cap);
    else if (gate.layout.type == Type::q8)
        decode_gate_up<Type::q8><<<grid, 1024, 0, stream>>>(
            a, b, input, hidden, g.ids, g.experts, g.slots, rows, g.repeat, gelu_tanh, gate_cap,
            up_cap);
    else
        return hipErrorNotSupported;
    (void)blocks;
    return hipGetLastError();
}

bool grouped_swiglu_decode_fp32_supported(const Binding &gate, const Binding &up,
                                          Activations input, const float *output,
                                          const Routing &g) {
    if (!output || !g.ids || !g.experts || !g.slots || g.repeat != g.slots || g.tiles ||
        g.wide_tiles)
        return false;
    if (gate.layout.k != up.layout.k || gate.layout.rows != up.layout.rows ||
        gate.layout.type != up.layout.type)
        return false;
    if (gate.layout.type != Type::iq4 && gate.layout.type != Type::q8)
        return false;
    Matrix a, b;
    if (!bind_matrix(gate, a) || !bind_matrix(up, b))
        return false;
    if (a.rows != b.rows || a.blocks != b.blocks || a.blocks != 64 || a.rows % g.experts ||
        reinterpret_cast<uintptr_t>(input.values) % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(input.scales) % alignof(float))
        return false;
    const unsigned rows = unsigned(a.rows / g.experts);
    return rows && rows % 32 == 0;
}

hipError_t quantize_pair(const float *a, Activations xa, unsigned ablocks, const float *b,
                         Activations xb, unsigned bblocks, hipStream_t stream) {
    if (!a || !b || !xa.values || !xa.scales || !xb.values || !xb.scales || !ablocks ||
        !bblocks || ablocks > UINT32_MAX - bblocks)
        return hipErrorInvalidValue;
    const unsigned blocks = ablocks + bblocks;
    quantize_pair_blocks<<<(blocks + 3) / 4, threads, 0, stream>>>(a, xa, ablocks, b, xb,
                                                                   bblocks);
    return hipGetLastError();
}

hipError_t dense_swiglu_decode(const Binding &gate, const Binding &up, Activations input,
                               Activations hidden, bool gelu_tanh, float gate_cap, float up_cap,
                               hipStream_t stream) {
    static const bool enabled = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_SHEXP");
        return !e || std::string_view(e) != "0";
    }();
    if (!enabled)
        return hipErrorNotSupported;
    Matrix a, b;
    if (!bind_matrix(gate, a) || !bind_matrix(up, b))
        return hipErrorInvalidValue;
    if (a.rows != b.rows || a.blocks != b.blocks || a.rows % 32 ||
        gate.layout.type != up.layout.type || gate.layout.rows != up.layout.rows ||
        reinterpret_cast<uintptr_t>(input.values) % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(input.scales) % alignof(float) ||
        reinterpret_cast<uintptr_t>(hidden.scales) % alignof(float))
        return hipErrorNotSupported;
    const unsigned rows = unsigned(a.rows);
    const dim3 grid(rows / 32, 1);
    if (a.blocks == 128 && gate.layout.type == Type::iq4 && !gelu_tanh &&
        !gate_cap && !up_cap && iq4_pairs_enabled()) {
        decode_gate_up_iq4_128<<<grid, 512, 0, stream>>>(a, b, input, hidden);
        return hipGetLastError();
    }
    if (a.blocks != 64)
        return hipErrorNotSupported;
    const char *helpers_env = std::getenv("MINFER_MOE_DECODE_SHEXP_HELPERS");
    const bool helpers = !helpers_env || std::string_view(helpers_env) != "0";
    if (helpers) {
        if (gate.layout.type == Type::iq4)
            decode_gate_up_dense_helpers<Type::iq4><<<grid, 512, 0, stream>>>(
                a, b, input, hidden, rows, gelu_tanh, gate_cap, up_cap);
        else if (gate.layout.type == Type::q8)
            decode_gate_up_dense_helpers<Type::q8><<<grid, 512, 0, stream>>>(
                a, b, input, hidden, rows, gelu_tanh, gate_cap, up_cap);
        else
            return hipErrorNotSupported;
    } else if (gate.layout.type == Type::iq4)
        decode_gate_up_dense<Type::iq4><<<grid, 256, 0, stream>>>(
            a, b, input, hidden, rows, gelu_tanh, gate_cap, up_cap);
    else if (gate.layout.type == Type::q8)
        decode_gate_up_dense<Type::q8><<<grid, 256, 0, stream>>>(
            a, b, input, hidden, rows, gelu_tanh, gate_cap, up_cap);
    else
        return hipErrorNotSupported;
    return hipGetLastError();
}

hipError_t grouped_matmul(const Binding &weights, Activations x, float *output, Routing g,
                          hipStream_t stream, bool vector_down) {
    if (!g.ids || !g.order || !g.experts || weights.layout.rows % g.experts || !g.slots ||
        g.slots > 65535 || !g.repeat || g.slots % g.repeat)
        return hipErrorInvalidValue;
    static const bool decode_down_enabled = [] {
        const char *e = std::getenv("MINFER_MOE_DECODE_DOWN");
        return !e || std::string_view(e) != "0";
    }();
    return dispatch(weights, x, output, [&]<Type T>(Matrix w) {
        w.rows /= g.experts;
        if (decode_down_enabled && !g.wide_tiles && !g.tiles && w.blocks == group &&
            g.repeat == 1) {
            const dim3 grid((w.rows + groups - 1) / groups, g.slots);
            decode_down<T><<<grid, threads, 0, stream>>>(w, x, output, g);
            return hipGetLastError();
        }
        if (g.wide_tiles) {
            if (size_t(g.slots / g.repeat) * w.blocks > UINT32_MAX)
                return hipErrorInvalidValue;
            if constexpr (T == Type::iq4) {
                if (vector_down && g.repeat == 1 && w.blocks == group && w.rows % down_tile_rows == 0 &&
                    reinterpret_cast<uintptr_t>(output) % alignof(float4) == 0) {
                    auto run = [&]<unsigned Columns>() {
                        const dim3 grid(w.rows / down_tile_rows, tile_capacity<Columns>(g.slots, g.experts));
                        down_r4<T, Columns><<<grid, threads, 0, stream>>>(w, x, output, g);
                        return hipGetLastError();
                    };
                    if (g.long_tiles)
                        return run.template operator()<ExpertTile::long_columns>();
                    return run.template operator()<ExpertTile::wide_columns>();
                }
            }
            return launch_grouped<T, ExpertTile::wide_columns>(w, x, output, g, stream);
        }
        if (g.tiles)
            return launch_grouped<T, ExpertTile::columns>(w, x, output, g, stream);
        if constexpr (T == Type::iq4) {
            if (decode_down_enabled && short_down(w, g)) {
                constexpr unsigned rows = threads / short_width;
                const dim3 grid((w.rows + rows - 1) / rows, g.slots);
                grouped<T, short_width><<<grid, threads, 0, stream>>>(w, x, output, g);
                return hipGetLastError();
            }
        }
        const dim3 grid((w.rows + 1) / 2, g.slots);
        grouped<T><<<grid, threads, 0, stream>>>(w, x, output, g);
        return hipGetLastError();
    });
}
} // namespace minfer::quant
