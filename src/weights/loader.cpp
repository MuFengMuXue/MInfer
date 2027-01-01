#include "weights/gguf.hpp"
#include "comm/pair.hpp"
#include "kernels/gemm/matmul.hpp"
#include "weights/loader.hpp"

#include <algorithm>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace minfer::model {

static uint64_t product(uint64_t a, uint64_t b) {
    if (!a || !b || a > UINT64_MAX / b)
        throw std::runtime_error("invalid or overflowing tensor size");
    return a * b;
}

uint64_t Tensor::rows() const {
    uint64_t n = 1;
    for (size_t i = 1; i < shape.size(); ++i)
        n = product(n, shape[i]);
    return n;
}

uint64_t Tensor::bytes() const {
    const auto f = format(type);
    if (shape.empty() || shape[0] % f.block)
        throw std::runtime_error(name + " invalid block width");
    return product(product(shape[0] / f.block, f.bytes), rows());
}

uint64_t Weight::local_bytes(unsigned rank) const {
    if (rank >= 2)
        throw std::out_of_range("TP2 rank");
    if (split.placement == Placement::host)
        return 0;
    if (split.placement == Placement::replicated)
        return source.bytes();
    const uint64_t extent = split.placement == Placement::rows ? source.rows() : source.shape.at(0);
    uint64_t local = 0;
    for (auto r : split.ranges[rank])
        local += r.count;
    const auto unit = split.placement == Placement::columns ? format(source.type).block : 1;
    return product(source.bytes() / (extent / unit), local / unit);
}

quant::QuantLayout Weight::local_layout(unsigned rank, RowPolicy policy) const {
    const auto placement = split.placement;
    const auto k = source.shape.at(0) / (placement == Placement::columns ? 2 : 1);
    const auto rows = source.rows() / (placement == Placement::rows ? 2 : 1);
    if (rank >= 2)
        throw std::out_of_range("TP2 rank");
    // Shared host tables are accessed by row, never staged as device GEMM tiles.
    return quant::layout(source.type, k, rows, placement == Placement::host ? RowPolicy::compact : policy);
}

void validate_slice(const Weight &weight) {
    const auto &[t, split] = weight;
    const auto bytes = t.bytes();
    const bool rows = split.placement == Placement::rows;
    const bool cols = split.placement == Placement::columns;
    const auto block = cols ? format(t.type).block : 1;
    std::vector<Range> all;
    for (const auto &ranges : split.ranges) {
        uint64_t end = 0;
        for (auto r : ranges) {
            if (!r.count || (!rows && r.start < end) || r.start % block || r.count % block)
                throw std::runtime_error(t.name + " invalid slice order or alignment");
            end = uint64_t(r.start) + r.count;
            all.push_back(r);
        }
    }
    std::ranges::sort(all, {}, &Range::start);
    uint64_t next = 0;
    for (auto r : all) {
        if (r.start != next)
            throw std::runtime_error(t.name + " slice overlap or gap");
        next += r.count;
    }
    const uint64_t extent = rows ? t.rows() : (cols ? t.shape[0] : 0);
    if (next != extent ||
        (extent && (weight.local_bytes(0) != bytes / 2 || weight.local_bytes(1) != bytes / 2)))
        throw std::runtime_error(t.name + " incomplete or unbalanced TP2 mapping");
}

Budget budget(const Architecture &arch, std::span<const Weight> weights, const PlanOptions &o) {
    if (o.context < 1 || o.context > 1048576 || o.batch < 1 || o.batch > 4096)
        throw std::invalid_argument("context 1..1048576, batch 1..4096 required");
    if (o.parallel < 1 || o.parallel > 4)
        throw std::invalid_argument("parallel must be in 1..4");
    const uint64_t logical = std::min<uint64_t>(o.context, o.batch);
    const uint64_t rows = std::max<uint64_t>(logical, o.parallel);
    Budget b;
    size_t scalar_bytes = 0;
    for (const auto &w : weights) {
        validate_slice(w);
        if (w.split.placement == Placement::host) {
            b.embeddings += w.local_layout(0, o.row_policy).allocation_bytes;
            continue;
        }
        for (unsigned rank : {0u, 1u}) {
            const auto layout = w.local_layout(rank, o.row_policy);
            const auto bytes = layout.allocation_bytes;
            // Card::allocate reuses one transposed FFN matrix across all layers.
            const auto &name = w.source.name;
            if (name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight") ||
                name.ends_with(".ffn_down.weight"))
                scalar_bytes = std::max(scalar_bytes, quant::scalar_ffn_workspace({layout}, unsigned(rows)));
            b.weights[rank] += bytes;
            b.padding[rank] += bytes - w.local_bytes(rank);
        }
    }
    const auto memory = arch.memory(unsigned(o.context), unsigned(o.batch), unsigned(rows));
    const auto exchange = rows * arch.hidden * sizeof(float);
    // Session state is per physical slot; execution scratch/exchange is shared.
    b.state = memory.state * o.parallel;
    b.kv = memory.kv * o.parallel;
    b.index = memory.index_persistent * o.parallel +
              (memory.index - memory.index_persistent);
    const unsigned slots = core::prefill_exchange() == core::PrefillExchange::sync ? 1 : 2;
    b.workspace = memory.workspace + scalar_bytes + 2 * slots * exchange;
    b.upload = 8ULL << 20;
    uint64_t pinned_run = o.host_link ? 2 * slots * exchange : 0;
    if (core::decode_enabled()) {
        pinned_run += 2 * sizeof(unsigned);
        if (o.host_link)
            pinned_run += 2 * core::decode_bytes(arch.hidden);
        else
            b.workspace += core::decode_bytes(arch.hidden);
    }
    if (o.prefix_messages && (!o.prefix_slots || arch.message_start.empty()))
        throw std::invalid_argument("message checkpoints need prefix slots and a model message marker");
    if (o.prefix_slots) {
        if (!memory.checkpoint || o.prefix_slots > o.context)
            throw std::invalid_argument("prefix slots require checkpoint support and at most context slots");
        if (memory.checkpoint > (UINT64_MAX - b.embeddings - pinned_run) / 2 /
                                     o.prefix_slots / o.parallel)
            throw std::overflow_error("prefix cache size overflow");
        b.prefix_pinned = 2 * uint64_t(memory.checkpoint) * o.prefix_slots * o.parallel;
    }
    b.pinned = b.embeddings + std::max<uint64_t>(2 * b.upload, pinned_run + b.prefix_pinned);
    for (unsigned rank : {0u, 1u}) {
        b.peak[rank] = b.weights[rank] + b.state + b.kv + b.index + b.workspace;
        if (b.peak[rank] > o.available[rank])
            throw std::runtime_error("HIP " + std::to_string(rank) + " short by " +
                                     std::to_string(b.peak[rank] - o.available[rank]) +
                                     " bytes (parallel=" + std::to_string(o.parallel) +
                                     " context=" + std::to_string(o.context) + ")");
    }
    if (b.pinned > o.host_available)
        throw std::runtime_error("pinned host short by " + std::to_string(b.pinned - o.host_available) +
                                 " bytes (parallel=" + std::to_string(o.parallel) +
                                 " context=" + std::to_string(o.context) + ")");
    return b;
}

void read_rows(std::istream &file, const Weight &w, unsigned rank, uint64_t first, uint64_t count,
               std::span<char> payload, std::span<char> scales, RowPolicy policy) {
    validate_slice(w);
    const auto &[t, split] = w;
    const auto &ranges = split.ranges.at(rank);
    const bool row_split = split.placement == Placement::rows;
    const bool col_split = split.placement == Placement::columns;
    const auto f = format(t.type);
    const auto layout = w.local_layout(rank, policy);
    const auto n = layout.rows;
    const auto stride = t.bytes() / t.rows();
    if (first > n || count > n - first || (split.placement == Placement::host && rank != 0) ||
        payload.size() != count * layout.payload_stride || scales.size() != count * layout.scale_stride)
        throw std::invalid_argument(t.name + " invalid local rows or destination planes");

    quant::Planes dst{payload, scales};
    std::vector<char> row(stride);
    auto copy = [&](uint64_t start, uint64_t length) {
        const auto offset = start / f.block * f.bytes;
        quant::repack(f, {row.data() + offset, length / f.block * f.bytes}, dst);
    };
    auto read = [&](uint64_t start, uint64_t size) {
        if (first >= size) {
            first -= size;
            return;
        }
        if (!count)
            return;
        const auto take = std::min(count, size - first);
        file.seekg(t.offset + (start + first) * stride);
        for (uint64_t j = 0; j < take; ++j) {
            if (!file.read(row.data(), stride))
                throw std::runtime_error(t.name + " truncated tensor data");
            if (col_split) {
                for (auto r : ranges)
                    copy(r.start, r.count);
            } else {
                copy(0, t.shape[0]);
            }
            quant::finish_row(layout, dst);
        }
        first = 0;
        count -= take;
    };
    if (row_split) {
        for (auto r : ranges)
            read(r.start, r.count);
    } else {
        read(0, n);
    }
    if (!dst.payload.empty() || !dst.scales.empty())
        throw std::logic_error(t.name + " incomplete repack");
}

} // namespace minfer::model

namespace minfer {
namespace {

Budget describe(const model::Architecture &arch, std::span<const model::Weight> weights,
                const PlanOptions &options, std::ostream *out, bool reference) {
    const auto result = model::budget(arch, weights, options);
    if (!out)
        return result;
    *out << "shard\tname\tshape\ttype\tabsolute_offset\tbytes\tplacement\tGPU0_bytes\tGPU1_bytes"
            "\tGPU0_start:count\tGPU1_start:count\tlocal_K\tpayload_stride\tscale_stride\tscale_offset\n";
    constexpr const char *names[] = {"replicated", "host", "rows", "columns"};
    for (const auto &w : weights) {
        const auto &t = w.source;
        const auto layout = w.local_layout(0, options.row_policy);
        const auto device_bytes = w.split.placement == model::Placement::host ? 0 : layout.allocation_bytes;
        *out << (reference ? "-" : std::to_string(t.shard + 1)) << '\t' << t.name << '\t';
        for (size_t j = 0; j < t.shape.size(); ++j) {
            if (j)
                *out << 'x';
            *out << t.shape[j];
        }
        *out << '\t' << model::format(t.type).name << '\t'
             << (reference ? "-" : std::to_string(t.offset)) << '\t' << t.bytes() << '\t'
             << names[int(w.split.placement)] << '\t' << device_bytes << '\t' << device_bytes;
        for (const auto &ranges : w.split.ranges) {
            *out << '\t';
            for (size_t i = 0; i < ranges.size(); ++i) {
                if (i)
                    *out << ',';
                *out << ranges[i].start << ':' << ranges[i].count;
            }
        }
        *out << '\t' << layout.k << '\t' << layout.payload_stride << '\t' << layout.scale_stride
             << '\t' << layout.scale_offset << '\n';
    }
    if (!*out)
        throw std::runtime_error("cannot write manifest");
    return result;
}

} // namespace

Budget plan_model(const std::filesystem::path &first, const PlanOptions &options,
                  std::ostream *manifest) {
    auto offline = options;
    for (auto &limit : offline.available) {
        if (limit == UINT64_MAX)
            limit = 16ULL << 30;
    }
    const auto plan = model::open_model(first, options.ple);
    return describe(plan.arch, plan.weights, offline, manifest, false);
}

Budget plan_quartz_reference(const PlanOptions &options, std::ostream *manifest) {
    const auto &arch = model::quartz_reference_architecture();
    return describe(arch, arch.schema(), options, manifest, true);
}

} // namespace minfer
