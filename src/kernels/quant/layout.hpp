#pragma once

#include "minfer.hpp"
#include <span>

namespace minfer::quant {

enum class Type : uint32_t { f32 = 0, f16 = 1, q4_1 = 3, q8 = 8, iq4 = 20, iq4_xs = 23, bf16 = 30 };
enum class Scale : uint8_t { none, fp16, fp16_min, fp16_sub6 };
enum class Codebook : uint8_t { none, iq4nl };

// GGUF stores the scale record first. IQ4_XS keeps d, scales_h and scales_l
// together as one 8-byte record per 256 values. No scale rounding during import.
struct Format {
    const char *name;
    unsigned block, bytes, metadata;
    Scale scale;
    Codebook lut;
};

Format format(Type type);

struct QuantLayout {
    Type type;
    Scale scale;
    Codebook lut;
    uint64_t k, rows;
    uint64_t payload_bytes, payload_stride, scale_stride;
    uint64_t scale_offset, allocation_bytes;
    uint64_t row_bytes() const {
        return payload_stride + scale_stride;
    }
};

QuantLayout layout(Type type, uint64_t k, uint64_t rows, RowPolicy policy);

struct Binding {
    QuantLayout layout{};
    char *payload{};
    char *scales{};
};

struct Planes {
    std::span<char> payload, scales;
};

// Appends complete GGUF blocks to a local row. Only the row tail is padded.
void repack(const Format &fmt, std::span<const char> blocks, Planes &dst);
void finish_row(const QuantLayout &layout, Planes &dst);

} // namespace minfer::quant
