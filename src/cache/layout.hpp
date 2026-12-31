#pragma once

#include "plan/execution.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace minfer::model {

// Per-rank byte offsets. Mutable history, full or windowed KV and index data
// occupy separate regions so that only mutable history needs a backup.
struct LayerStorage {
    size_t convolution{}, recurrence{}, ple_ring{};
    size_t gdn_bytes{}, ple_bytes{};
    unsigned taps{}, dilation{};
    bool recurrent{};
    size_t key{}, value{}, key_scales{}, value_scales{};
    attention::Geometry heads{};
    unsigned kv_rows{};
    size_t raw{}, pooled{};
    unsigned group{};
};

struct SessionLayout {
    unsigned capacity{}, recent_tokens{}, vocab{};
    unsigned max_append{};
    size_t history_bytes{}, kv_bytes{}, index_bytes{};
    std::vector<LayerStorage> layers; // Indexed by state_id, independent of physical weights.
    void allocate_kv(const ExecutionPlan &plan, unsigned batch);
};

// Host checkpoint offsets for one rank. Rings only include layers whose
// physical KV wraps before the full logical capacity.
struct RingSnapshot {
    unsigned state_id{};
    size_t key{}, value{}, key_scales{}, value_scales{};
};

struct CheckpointLayout {
    size_t rank_bytes{};
    std::vector<RingSnapshot> rings;
};

CheckpointLayout plan_checkpoint(const SessionLayout &layout);

struct RingCopy {
    unsigned state_id{};
    size_t host_offset{}, device_offset{}, bytes{};
};

// Enumerate the same ordered copy ranges for the host snapshot and the device
// ring. History is handled separately by the caller. Each plane is copied as
// up to two contiguous segments, with host rows ordered oldest to newest.
template <class Visit>
void for_each_ring_copy(const SessionLayout &layout, const CheckpointLayout &checkpoint,
                        size_t position, Visit &&visit) {
    if (position > layout.capacity)
        throw std::out_of_range("checkpoint position outside capacity");
    if (layout.history_bytes > SIZE_MAX / 2)
        throw std::overflow_error("checkpoint device offset overflow");
    for (const auto &ring : checkpoint.rings) {
        if (ring.state_id >= layout.layers.size())
            throw std::invalid_argument("ring snapshot outside session layout");
        const auto &layer = layout.layers[ring.state_id];
        const auto &heads = layer.heads;
        if (!layer.kv_rows || heads.window <= 1)
            continue;
        const size_t rows = layer.kv_rows;
        const size_t keep = std::min(position, size_t(heads.window - 1));
        if (!keep)
            continue;
        const size_t first = (position - keep) % rows;
        const size_t head = std::min(keep, rows - first);
        const size_t tail = keep - head;
        const size_t elements = size_t(heads.kv_heads) * heads.width;
        const size_t scale_row = elements / 32 * sizeof(uint16_t);
        const std::array<size_t, 4> row_bytes{elements, elements, scale_row, scale_row};
        const std::array<size_t, 4> host_planes{
            ring.key, ring.value, ring.key_scales, ring.value_scales};
        const std::array<size_t, 4> device_planes{
            layer.key, layer.value, layer.key_scales, layer.value_scales};
        for (size_t plane = 0; plane < row_bytes.size(); ++plane) {
            const size_t stride = row_bytes[plane];
            const size_t host = host_planes[plane];
            const size_t device = size_t(2) * layout.history_bytes + device_planes[plane];
            auto emit = [&](size_t host_row, size_t device_row, size_t count) {
                if (!count)
                    return;
                visit(RingCopy{ring.state_id, host + host_row * stride,
                               device + device_row * stride, count * stride});
            };
            emit(0, first, head);
            if (tail)
                emit(head, 0, tail);
        }
    }
}

} // namespace minfer::model
