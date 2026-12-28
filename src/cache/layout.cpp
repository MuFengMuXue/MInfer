#include "cache/layout.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace minfer::model {
namespace {
size_t checked_add(size_t a, size_t b, const char *reason) {
    if (a > SIZE_MAX - b)
        throw std::overflow_error(reason);
    return a + b;
}

size_t checked_mul(size_t a, size_t b, const char *reason) {
    if (a && b > SIZE_MAX / a)
        throw std::overflow_error(reason);
    return a * b;
}

size_t align16(size_t value) {
    return checked_add(value, 15, "checkpoint layout overflow") & ~size_t(15);
}

void validate_kv_planes(const SessionLayout &layout, const LayerStorage &slot) {
    const auto &h = slot.heads;
    if (!h.valid())
        throw std::invalid_argument("invalid checkpoint KV geometry");
    if (!slot.kv_rows || slot.kv_rows > layout.capacity)
        throw std::invalid_argument("invalid checkpoint KV rows");
    const size_t elements = checked_mul(size_t(h.kv_heads), size_t(h.width),
                                        "checkpoint plane overflow");
    if (elements % 32)
        throw std::invalid_argument("unsupported checkpoint KV block");
    const size_t data_row = elements;
    const size_t scale_row = checked_mul(elements / 32, sizeof(uint16_t),
                                         "checkpoint scale plane overflow");
    const std::array<std::pair<size_t, size_t>, 4> planes{{
        {slot.key, data_row},
        {slot.value, data_row},
        {slot.key_scales, scale_row},
        {slot.value_scales, scale_row},
    }};
    std::array<std::pair<size_t, size_t>, 4> spans{};
    for (size_t i = 0; i < planes.size(); ++i) {
        const auto [offset, row] = planes[i];
        const size_t bytes = checked_mul(size_t(slot.kv_rows), row, "checkpoint plane overflow");
        const size_t end = checked_add(offset, bytes, "checkpoint plane overflow");
        if (end > layout.kv_bytes)
            throw std::invalid_argument("checkpoint plane exceeds KV storage");
        spans[i] = {offset, end};
    }
    std::ranges::sort(spans);
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i - 1].second)
            throw std::invalid_argument("overlapping checkpoint KV planes");
}
} // namespace

CheckpointLayout plan_checkpoint(const SessionLayout &layout) {
    const size_t history_bytes = checked_mul(layout.history_bytes, 2, "session history overflow");
    if (layout.kv_bytes > SIZE_MAX - history_bytes)
        throw std::overflow_error("session device storage overflow");
    if (layout.index_bytes > SIZE_MAX - history_bytes - layout.kv_bytes)
        throw std::overflow_error("session device storage overflow");
    CheckpointLayout result;
    size_t cursor = layout.history_bytes;
    auto reserve = [&](size_t bytes) {
        cursor = align16(cursor);
        const size_t offset = cursor;
        cursor = checked_add(cursor, bytes, "checkpoint layout overflow");
        return offset;
    };
    for (size_t id = 0; id < layout.layers.size(); ++id) {
        const auto &slot = layout.layers[id];
        if (!slot.kv_rows)
            continue;
        if (!layout.capacity || !layout.max_append)
            throw std::invalid_argument("invalid checkpoint session capacity");
        validate_kv_planes(layout, slot);
        const auto &h = slot.heads;
        if (h.window && (slot.group || slot.raw || slot.pooled))
            throw std::invalid_argument("windowed QSA layer cannot use prefix checkpoints");
        size_t expected = layout.capacity;
        if (h.window && h.window < layout.capacity) {
            const size_t needed = checked_add(size_t(h.window - 1), size_t(layout.max_append),
                                              "ring capacity overflow");
            expected = std::min<size_t>(layout.capacity, needed);
        }
        if (slot.kv_rows != expected)
            throw std::invalid_argument("invalid ring rows");
        if (slot.kv_rows == layout.capacity)
            continue;
        if (!h.window)
            throw std::invalid_argument("invalid ring layout");
        if (h.block_key || h.block_value)
            throw std::invalid_argument("blocked ring planes are unsupported");
        if (h.window == 1)
            continue;
        const size_t needed = checked_add(size_t(h.window - 1), size_t(layout.max_append),
                                          "ring capacity overflow");
        if (slot.kv_rows < needed)
            throw std::invalid_argument("ring rows below window capacity");
        const size_t elements = size_t(h.kv_heads) * h.width;
        const size_t data_row = elements;
        const size_t scale_row = elements / 32 * sizeof(uint16_t);
        const size_t rows = size_t(h.window - 1);
        RingSnapshot ring;
        ring.state_id = unsigned(id);
        ring.key = reserve(checked_mul(rows, data_row, "ring snapshot overflow"));
        ring.value = reserve(checked_mul(rows, data_row, "ring snapshot overflow"));
        ring.key_scales = reserve(checked_mul(rows, scale_row, "ring snapshot overflow"));
        ring.value_scales = reserve(checked_mul(rows, scale_row, "ring snapshot overflow"));
        result.rings.push_back(ring);
    }
    result.rank_bytes = result.rings.empty() ? layout.history_bytes : align16(cursor);
    if (result.rank_bytes > SIZE_MAX / 2)
        throw std::overflow_error("checkpoint size overflow");
    return result;
}

void SessionLayout::allocate_kv(const ExecutionPlan &plan, unsigned batch) {
    if (!capacity || capacity > INT32_MAX || !batch || batch > 4096 || !layers.empty())
        throw std::invalid_argument("invalid KV allocation");
    max_append = std::min(capacity, batch);
    layers.resize(plan.steps().size());
    auto reserve = [&](size_t bytes) {
        // A short odd-width scale plane must not misalign the next layer.
        const size_t padded = (bytes + 15) & ~size_t(15);
        if (kv_bytes > SIZE_MAX - padded)
            throw std::overflow_error("KV allocation overflow");
        const size_t offset = kv_bytes;
        kv_bytes += padded;
        return offset;
    };
    for (const auto &step : plan.steps()) {
        if (!(step.spec.read_write() & kv))
            continue;
        auto &slot = layers.at(step.state_id);
        const auto &h = step.spec.heads;
        slot.heads = h;
        // Resolve the physical format once, before either rank writes KV.
        slot.heads.block_key &= h.supports_blocks(capacity);
        slot.heads.block_value &= h.supports_blocks(capacity) && capacity % 4 == 0;
        // prepare writes the complete append before the first query. Retain
        // the preceding W-1 rows, including across a rollback and retry.
        slot.kv_rows = h.window && h.window < capacity
            ? std::min(capacity, h.window - 1 + max_append) : capacity;
        const size_t elements = size_t(slot.kv_rows) * h.kv_heads * h.width;
        slot.key = reserve(elements);
        slot.value = reserve(elements);
        slot.key_scales = reserve(elements / 32 * sizeof(uint16_t));
        slot.value_scales = reserve(elements / 32 * sizeof(uint16_t));
    }
}
} // namespace minfer::model
