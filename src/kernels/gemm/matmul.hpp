#pragma once

#include "kernels/quant/layout.hpp"
#include <hip/hip_runtime_api.h>

namespace minfer::quant {

// Caller owns both device planes, indexed by [token][K] and [token][K / 32].
struct Activations {
    int8_t *values;
    float *scales;
};

hipError_t quantize(const float *input, Activations x, unsigned tokens, unsigned k, hipStream_t stream);

// Quantize and project in one matched layout. Scratch contents are private
// to the call, unlike the reusable token-major output of quantize().
hipError_t project_quantized(const Binding &weights, const float *input, Activations scratch,
                             float *output, unsigned tokens, hipStream_t stream,
                             float *peer = nullptr, bool peer_bf16 = false);

// Experimental repacked/grouped-activation projection (Q8_0/IQ4_NL).
// Returns hipErrorNotSupported when disabled or not applicable.
bool repacked_supported(const Binding &weights, unsigned tokens);
hipError_t project_repacked(const Binding &weights, const float *input, Activations scratch,
                            float *output, unsigned tokens, hipStream_t stream,
                            float *peer = nullptr, bool peer_bf16 = false);

// Consume the grouped output of quantize_repacked without another quantization.
// Optional device workspace must be disjoint from all operands until stream completion.
hipError_t matmul_repacked(const Binding &weights, Activations x, float *output, unsigned tokens,
                           hipStream_t stream, float *peer = nullptr, bool peer_bf16 = false,
                           std::span<char> workspace = {});
// Bytes for one transposed int8 weight matrix, shared across dense FFN launches.
// Pass batch capacity at allocation and the actual token count at dispatch.
size_t scalar_ffn_workspace(const Binding &weights, unsigned max_tokens);
// Residual Down projection with fused SiLU + grouped quantization epilogue.
hipError_t matmul_repacked_mixer(const Binding &weights, Activations x, Activations low_out,
                                 float *injection, unsigned low_width, unsigned groups,
                                 unsigned tokens, hipStream_t stream);

// Token-major dense matmul availability for the current dispatch.
bool dense_supported(const Binding &weights, unsigned tokens);
// True when project_quantized without peer is exactly quantize() + matmul().
bool token_major_projection_supported(const Binding &weights, unsigned tokens);

// gfx906 measurements use local matrix dimensions, after TP2 slicing.
constexpr unsigned narrow_columns(const QuantLayout &l, unsigned tokens) {
    if (tokens <= 2)
        return 2;
    const bool padded_q8 = l.type == Type::q8 && l.payload_stride > l.payload_bytes;
    if (l.rows == 256 && l.k == 2048) {
        const unsigned limit = padded_q8 ? 512 : 128;
        return tokens <= limit ? 2 : 4;
    }
    if (l.rows == 2048 && l.k == 256) {
        const unsigned limit = l.type == Type::iq4 ? 64 : 16;
        return tokens <= limit ? 2 : 4;
    }
    if (l.rows == 8192 && l.k == 256 && padded_q8 && tokens <= 8)
        return 2;
    if (l.rows == 2048 && l.k == 2048 && l.type == Type::iq4 && tokens <= 16)
        return 2;
    return 4;
}

constexpr unsigned wide_columns = 32;

constexpr unsigned gemm_columns(const QuantLayout &l, unsigned tokens) {
    if (tokens >= wide_columns && (l.type == Type::q8 || l.type == Type::iq4)) {
        // Only one useful token in the second tile for this measured regression.
        if (l.type == Type::q8 && l.rows == 2048 && l.k == 256 &&
            l.payload_stride > l.payload_bytes && tokens == 33)
            return 4;
        return wide_columns;
    }
    return narrow_columns(l, tokens);
}

// FP32 output is contiguous [token][row]. One token selects GEMV.
// Zero selects automatic dispatch. Explicit 2/4 select the original kernels,
// 32 selects the wide kernel for Q8 or IQ4_NL.
// A non-null peer requests a second write-only FP32 destination. Unsupported
// tiles return hipErrorNotSupported before launch so the caller can send later.
hipError_t matmul(const Binding &weights, Activations x, float *output, unsigned tokens,
                  hipStream_t stream, unsigned tile_columns = 0, float *peer = nullptr);

struct MatmulTarget {
    const Binding *weight;
    float *output;
};
inline constexpr unsigned matmul_shared_max_targets = 4;

// One-token GEMV over several matrices sharing one token-major quantized
// activation. All targets must use the same supported quantization type and K
// layout; returns hipErrorNotSupported otherwise so callers can fall back to
// separate matmul calls. Each row keeps the original Width=8 chain order and
// reduce<8> tree.
hipError_t matmul_shared(Activations x, const MatmulTarget *targets, unsigned count,
                         hipStream_t stream);

// A tile spans consecutive entries of order belonging to the same expert.
struct ExpertTile {
    static constexpr unsigned columns = 4;
    static constexpr unsigned wide_columns = 8;
    static constexpr unsigned long_columns = 16;
    unsigned first, count; // count == 0 for padding

    // Only the sorted IQ4 path packs the expert into the high byte of first.
    static constexpr unsigned expert_shift = 24;
    static constexpr unsigned slot_mask = (1u << expert_shift) - 1;
};

// Each active expert needs one slot for its first tile and at least
// columns more slots per additional tile. No device count readback needed.
template <unsigned Columns = ExpertTile::columns>
__host__ __device__ constexpr unsigned tile_capacity(unsigned slots, unsigned experts) {
    return slots <= experts ? slots : experts + (slots - experts) / Columns;
}

// Adaptive repacked MoE tile width (Quartz selection) and table layout:
// A holds full tiles and remainders wider than half, B the next half-width
// remainders, C the 16-wide remainders of the 64-wide case. Each of B/C has
// at most one tile per expert.
__host__ __device__ constexpr unsigned repacked_tile_columns(unsigned slots, unsigned experts) {
    if (!experts)
        return 16;
    const unsigned per = slots / experts;
    return per < 12 ? 16 : per < 48 ? 32 : 64;
}

__host__ __device__ constexpr unsigned repacked_tile_a_capacity(unsigned slots, unsigned experts,
                                                                 unsigned columns) {
    (void) experts;
    return columns == 64 ? slots / 33 + 1 : columns == 32 ? slots / 17 + 1 : slots / 9 + 1;
}

__host__ __device__ constexpr unsigned repacked_tile_capacity(unsigned slots, unsigned experts) {
    const unsigned columns = repacked_tile_columns(slots, experts);
    return repacked_tile_a_capacity(slots, experts, columns) + 2 * experts;
}

hipError_t quantize_repacked(const float *input, Activations x, unsigned tokens, unsigned k,
                             hipStream_t stream);
// Fused dense/shared Gate/Up + SwiGLU + grouped activation quantization.
// Requires default SwiGLU policy and the repacked Q8_0/IQ4_NL layout.
hipError_t dense_swiglu_repacked(const Binding &gate, const Binding &up, Activations input,
                                 Activations hidden, unsigned tokens, hipStream_t stream,
                                 float *gate_out = nullptr, float *up_out = nullptr,
                                 std::span<char> workspace = {});
inline constexpr unsigned repack_min_routes = 32;
bool repacked_moe_gate_supported(const Binding &gate, const Binding &up, unsigned experts,
                                 unsigned tokens, unsigned slots, unsigned repeat,
                                 const ExpertTile *tiles, Activations input, Activations hidden);
// Both stages must agree on sorted: packed tiles and expert-ordered hidden rows.
hipError_t grouped_swiglu_repacked(const Binding &gate, const Binding &up, Activations input,
                                   Activations hidden, const unsigned *ids, const unsigned *order,
                                   unsigned experts, unsigned slots, unsigned repeat,
                                   const ExpertTile *tiles, unsigned tokens, hipStream_t stream,
                                   bool split_tail, bool sorted = false);
bool down_repacked_supported(const Binding &down, unsigned experts, unsigned slots,
                             Activations hidden);
// Slice only the 64-slot main tiles, in 128-row units. The first slice
// also computes all tail tiles. An empty slice selects the full projection.
struct DownSlice {
    unsigned first = 0, rows = 0;
};
hipError_t grouped_matmul_repacked(const Binding &down, Activations hidden, float *output,
                                   const unsigned *ids, const unsigned *order, unsigned experts,
                                   unsigned slots, const ExpertTile *tiles, hipStream_t stream,
                                   bool split_tail = false, DownSlice slice = {},
                                   bool sorted = false);

// Expert matrices are stacked by row. order permutes token-major slots by expert.
// Each input row serves repeat consecutive slots. Results retain their original slots.
struct Routing {
    const unsigned *ids, *order;
    unsigned experts, slots, repeat;
    const ExpertTile *tiles = nullptr; // optional [tile_capacity(slots, experts)]
    const ExpertTile *wide_tiles = nullptr; // optional 8-slot table, takes precedence
    const ExpertTile *long_tiles = nullptr; // optional 16-slot table for paired IQ4 and Down R4
};

hipError_t grouped_matmul(const Binding &weights, Activations x, float *output, Routing groups,
                          hipStream_t stream, bool down_r4 = false);

// Fused token-major IQ4 GELU-tanh Gate/Up with 32-value quantization.
hipError_t grouped_geglu(const Binding &gate, const Binding &up, Activations input,
                         Activations hidden, Routing groups, hipStream_t stream);

// Writes quantized SiLU(gate) * up directly in the original routed slot order.
// Unsupported shapes and formats return hipErrorNotSupported before launch.
hipError_t grouped_swiglu(const Binding &gate, const Binding &up, Activations input,
                          Activations hidden, Routing groups, hipStream_t stream, bool paired = false);

// Single-row decode MoE: direct top-k ids, paired Gate/Up read with one shared
// activation block per lane, fused activation policy and 32-value quantization.
// Requires gate/up K=2048 (64 blocks), expert rows multiple of 32, repeat==slots,
// and no grouped tiles. Returns hipErrorNotSupported otherwise.
hipError_t grouped_swiglu_decode(const Binding &gate, const Binding &up, Activations input,
                                 Activations hidden, const Routing &groups, bool gelu_tanh,
                                 float gate_cap, float up_cap, hipStream_t stream);
// Routing layout check for the FP32-output decode Gate/Up path.
bool grouped_swiglu_decode_fp32_supported(const Binding &gate, const Binding &up,
                                          Activations input, const float *output,
                                          const Routing &groups);
// Quantize consecutive 32-value blocks of two FP32 buffers in one launch.
hipError_t quantize_pair(const float *a, Activations xa, unsigned ablocks, const float *b,
                         Activations xb, unsigned bblocks, hipStream_t stream);

// Dense/shared expert decode equivalent of grouped_swiglu_decode for one token.
hipError_t dense_swiglu_decode(const Binding &gate, const Binding &up, Activations input,
                               Activations hidden, bool gelu_tanh, float gate_cap, float up_cap,
                               hipStream_t stream);

} // namespace minfer::quant
