#pragma once

#include "weights/tensor.hpp"
#include <string_view>

namespace minfer::model {
struct Metadata;

// Two local row shards share one resident projection, in the specified order.
struct RowStack {
    std::string name, first, second;
};

// A named range of local rows sharing the source payload and scale planes.
struct RowView {
    std::string name, source;
    uint64_t first, count;
};

// Per-rank runtime storage, excluding TP2 exchange and upload staging.
struct RuntimeMemory {
    uint64_t state, kv, index, workspace;
    uint64_t checkpoint{}; // Per-rank bytes saved per slot: history plus copied ring planes.
    // Persistent per-slot portion of index; the remainder is shared temporary space.
    uint64_t index_persistent{};
};

// Selected once from the first shard. The GGUF reader owns the file format,
// while the model owns metadata constraints, local slices and tensor types.
struct Architecture {
    std::string_view name, ple_tensor;
    unsigned hidden;
    void (*validate)(const Metadata &);
    std::vector<Weight> (*schema)();
    void (*validate_type)(const Tensor &expected, const Tensor &actual);
    RuntimeMemory (*memory)(unsigned context, unsigned batch, unsigned rows);
    std::string_view message_start{};
    std::vector<RowStack> (*row_stacks)(){};
    std::vector<RowView> (*row_views)(unsigned rank){};
    uint32_t additional_eos = UINT32_MAX;
    // Validate these checkpoint tensors without budgeting or uploading them.
    std::vector<Weight> (*unused_weights)(const Metadata &){};
};

const Architecture &architecture(const Metadata &meta);
const Architecture &quartz_reference_architecture();
} // namespace minfer::model
