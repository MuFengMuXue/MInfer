#pragma once

#include "kernels/quant/layout.hpp"
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace minfer::model {

using quant::Type;
using quant::format;
enum class Placement { replicated, host, rows, columns };

struct Range {
    uint32_t start, count;
    bool operator==(const Range &) const = default;
};

// Row ranges are listed in destination order. Column ranges stay source-ordered.
// Rows flatten dimensions 1..N in GGML order. Columns always count elements,
// including for quantized weights. Convert to whole storage blocks at I/O.
struct Slice {
    Placement placement = Placement::replicated;
    std::array<std::vector<Range>, 2> ranges;
};

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;
    Type type;
    uint32_t shard{};
    uint64_t offset{};
    uint64_t rows() const;
    uint64_t bytes() const;
};

struct Weight {
    Tensor source;
    Slice split;
    uint64_t local_bytes(unsigned rank) const;
    quant::QuantLayout local_layout(unsigned rank, RowPolicy policy) const;
};

void validate_slice(const Weight &weight);

} // namespace minfer::model
