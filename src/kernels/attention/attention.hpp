#pragma once
#include "kernels/attention/geometry.hpp"
#include "kernels/gemm/matmul.hpp"
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace minfer::attention {
enum class QkNorm { rms, none };

struct Rotation {
    unsigned dimensions;
    float base, epsilon;
    const float *factors = nullptr; // Optional device divisors, one per rotary pair.
    bool interleaved = false;
    bool valid(unsigned width, QkNorm norm = QkNorm::rms) const;
};

hipError_t apply_gate(float *values, const float *gate, unsigned count, hipStream_t stream);

struct Options {
    Rotation rotation;
    bool pair_prefill = false;
    bool tiled_flash = false;
    bool skip_masked_values = false;
    // Opt-in single-token Flash key-sequence parts: 8 preserves the original
    // eight wave sequences bit-for-bit; >8 changes the online Softmax order.
    unsigned split_parts = 0;
    // Compute independent QK tiles in parallel within each of the original eight parts.
    bool stage_decode_qk = false;
    bool prefetch_decode_v = false;
    // Prefetch the next visible V group on regular sparse prefill tiles.
    bool prefetch_sparse_v = false;
    bool compact_decode_tiles = false;
    // Opt-in: paired GQA heads with 32 indexed or 64 dense partitions.
    // Both can change the floating-point reduction order.
    bool paired_decode = false;
    // Scan 64 sparse tiles per wave before replaying the nonempty ones.
    bool compact_prefill_tiles = false;
    // Model choice, independent of gating and of any sparse indexer's norms.
    QkNorm qk_norm = QkNorm::rms;
    // Unmasked blocked GQA only. Preserve the eight original wave sequences.
    bool dense_flash = false;
    bool normalize_value = false;
    bool unit_score = false; // No 1/sqrt(head width) multiplier.

    bool valid_norms(const float *query, const float *key) const {
        return qk_norm == QkNorm::rms ? query && key : qk_norm == QkNorm::none && !query && !key;
    }
};

// Per rank, token-major. Each 32 values use 32 signed bytes and one FP16 scale.
struct Q8 {
    int8_t *data;
    uint16_t *scales;
};
struct Cache {
    unsigned capacity; // Logical context, including evicted positions.
    unsigned rows;     // Physical positions per KV head.
    Geometry heads;
    // With block_key, only K uses [kv_head][block32][position].
    // With block_value, V uses [position/4][head][channel/4][position%4][4]
    // and scales use [position/4][head][block32][position%4].
    Q8 key, value;
};

// Null flags select all causal positions. Otherwise one byte per complete group,
// with stride entries per query token. The incomplete tail is always visible.
struct Mask {
    const uint8_t *flags{};
    unsigned group{}, stride{};
    // Optional ordered IDs of the selected complete four-position groups.
    const unsigned *ids{};
    unsigned selected{};
};

struct Input {
    const float *query;
    const float *key, *value;
    // Both are required for RMSNorm and both must be null for QkNorm::none.
    const float *query_norm, *key_norm;
};

// Whether the tiled four-head kernel can write grouped [K/128][token][128] output.
bool quantized_output_supported(const Options &options, const Cache &cache, unsigned tokens);

// Floats needed by the single-token wave-segmented Flash path; zero when unused.
size_t split_flash_workspace(const Options &options, const Cache &cache, unsigned tokens);

// query is scratch for tokens * queries * width values. Only sigmoid_gate applies output gating.
// Optional output_quant replaces the FP32 output tensor when supported.
// cache_only writes K/V without reading a query or producing attention output.
hipError_t append(Options options, Cache cache, Mask mask, unsigned position, unsigned tokens,
                  QueryLayout layout, Input input, Q8 query, float *output, hipStream_t stream,
                  quant::Activations output_quant = {},
                  const unsigned *position_device = nullptr,
                  float *split_workspace = nullptr, bool cache_only = false);
} // namespace minfer::attention
