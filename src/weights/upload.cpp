#include "weights/upload.hpp"
#include "weights/gguf.hpp"
#include "runtime/device.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <string_view>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

namespace minfer::model {
using core::check;

ResidentWeights::~ResidentWeights() {
    int saved = -1;
    const bool captured = hipGetDevice(&saved) == hipSuccess;
    for (int rank : {0, 1}) {
        if (vram[rank] && hipSetDevice(rank) == hipSuccess)
            (void)hipFree(vram[rank]);
    }
    if (embeddings)
        (void)hipHostFree(embeddings);
    if (captured)
        (void)hipSetDevice(saved);
}

namespace {
struct Staging {
    char *ptr{};
    ~Staging() {
        if (ptr)
            (void)hipHostFree(ptr);
    }
};

struct InputFile {
    int fd = -1;
    explicit InputFile(const std::filesystem::path &path) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error(path.string() + ": cannot open shard");
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    InputFile(const InputFile &) = delete;
    InputFile &operator=(const InputFile &) = delete;
    InputFile(InputFile &&other) noexcept : fd(other.fd) { other.fd = -1; }
    ~InputFile() {
        if (fd >= 0)
            (void)::close(fd);
    }
};

uint64_t host_limit() {
    std::ifstream info("/proc/meminfo");
    std::string line;
    while (std::getline(info, line)) {
        if (line.starts_with("MemAvailable:"))
            return std::stoull(line.substr(13)) * 1024 * 9 / 10;
    }
    throw std::runtime_error("cannot determine available host memory");
}

void pread_all(int fd, char *dst, size_t bytes, uint64_t offset) {
    while (bytes) {
        const ssize_t got = ::pread(fd, dst, bytes, off_t(offset));
        if (got <= 0)
            throw std::runtime_error("truncated shard during upload");
        dst += got;
        offset += size_t(got);
        bytes -= size_t(got);
    }
}

void drop_cache(int fd, uint64_t offset, uint64_t bytes) {
    constexpr uint64_t page = 4096;
    const uint64_t lo = (offset + page - 1) & ~(page - 1);
    const uint64_t hi = (offset + bytes) & ~(page - 1);
    if (hi > lo)
        (void)::posix_fadvise(fd, off_t(lo), off_t(hi - lo), POSIX_FADV_DONTNEED);
}

constexpr uint64_t raw_bytes = 16ULL << 20;

// Warm reclaimable file pages while HIP pins the shared tables, then keep
// a short lead over each consumer. pread remains the only source of data.
class ReadAhead {
    struct Span {
        int fd;
        uint64_t offset, bytes;
    };
    std::vector<Span> ranges;
    std::mutex mutex;
    std::condition_variable_any ready;
    const uint64_t window;
    uint64_t limit, consumed{};
    std::jthread worker; // Destroy first so cancellation and join precede state teardown.

    void run(std::stop_token stop) {
        uint64_t issued = 0;
        for (auto [fd, offset, bytes] : ranges) {
            while (bytes) {
                std::unique_lock lock(mutex);
                ready.wait(lock, stop, [&] { return issued < limit; });
                if (stop.stop_requested())
                    return;
                // A fast reader may already have evicted earlier chunks.
                const auto count = std::min({bytes, limit - issued, uint64_t(2) << 20});
                const auto skip = issued < consumed ? std::min(count, consumed - issued) : 0;
                lock.unlock();
                // Linux caps each WILLNEED request at the file readahead window.
                constexpr uint64_t step = 128 << 10;
                for (uint64_t i = skip; i < count; i += step) {
                    if (::posix_fadvise(fd, off_t(offset + i), off_t(std::min(step, count - i)),
                                        POSIX_FADV_WILLNEED))
                        return;
                }
                issued += count;
                bytes -= count;
                offset += count;
            }
        }
    }

public:
    ReadAhead(const ModelPlan &plan, const std::vector<int> &fds, bool host, uint64_t initial)
        : window(std::min(initial, raw_bytes)), limit(initial) {
        const char *e = std::getenv("MINFER_LOAD_READAHEAD");
        if (!initial || (e && std::string_view(e) == "0"))
            return;
        for (const auto &w : plan.weights) {
            if ((w.split.placement == Placement::host) == host)
                ranges.push_back({fds.at(w.source.shard), w.source.offset, w.source.bytes()});
        }
        if (ranges.empty())
            return;
        try {
            worker = std::jthread([this](std::stop_token stop) { run(stop); });
        } catch (const std::system_error &) {
            // Preloading is optional when the process cannot start another thread.
        }
    }

    void advance(uint64_t bytes) {
        if (!worker.joinable())
            return;
        {
            std::lock_guard lock(mutex);
            consumed += bytes;
            limit = consumed + window;
        }
        ready.notify_one();
    }
};

struct Piece {
    uint64_t src_offset; // bytes within a source row
    uint64_t count;      // blocks for quantized types, bytes for floating types
};

struct Segment {
    uint64_t local_start;
    uint64_t source_start;
    uint64_t count;
};

struct RankPlan {
    size_t source_stride{};
    std::vector<Piece> pieces;
    std::vector<Segment> segments;
};

struct MergeSegment {
    uint64_t source_start;
    uint64_t count;
    uint64_t local_start;
    unsigned rank;
};

struct TensorJob {
    const Weight *weight;
    quant::QuantLayout layouts[2]{};
    RankPlan ranks[2];
    std::vector<MergeSegment> merged;
    uint64_t host_offset{};
    bool ple{};
};

struct UploadProgress {
    const std::function<void(const LoadProgress &)> &callback;
    std::string model_path, ple_path;
    uint64_t model_total{}, ple_total{};
    std::atomic<uint64_t> model_done{0}, ple_done{0};
    std::mutex mutex;
    std::chrono::steady_clock::time_point last{};
    bool started{};

    UploadProgress(const ModelPlan &plan, const std::function<void(const LoadProgress &)> &callback)
        : callback(callback) {
        if (!plan.files.empty())
            model_path = plan.files.front().string();
        const std::string_view ple_name = plan.arch.ple_tensor;
        for (const auto &weight : plan.weights) {
            const bool ple = !ple_name.empty() && weight.source.name == ple_name;
            const uint64_t bytes = weight.source.bytes();
            if (ple) {
                ple_total += bytes;
                if (ple_path.empty() && weight.source.shard < plan.files.size())
                    ple_path = plan.files[weight.source.shard].string();
            } else {
                model_total += bytes;
            }
        }
    }

    void emit() {
        if (!callback)
            return;
        callback(LoadProgress{model_path, ple_path, model_done.load(std::memory_order_relaxed),
                              model_total, ple_done.load(std::memory_order_relaxed), ple_total});
    }

    void initial() {
        if (!callback)
            return;
        std::lock_guard lock(mutex);
        started = true;
        last = std::chrono::steady_clock::now();
        emit();
    }

    void add(bool ple, uint64_t bytes) {
        auto &done = ple ? ple_done : model_done;
        done.fetch_add(bytes, std::memory_order_relaxed);
        if (!callback)
            return;
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard lock(mutex);
        const bool finished = model_done.load(std::memory_order_relaxed) >= model_total &&
                              ple_done.load(std::memory_order_relaxed) >= ple_total;
        if (!finished && now - last < std::chrono::milliseconds(50))
            return;
        last = now;
        emit();
    }

    void finish() {
        if (!callback)
            return;
        std::lock_guard lock(mutex);
        model_done.store(model_total, std::memory_order_relaxed);
        ple_done.store(ple_total, std::memory_order_relaxed);
        last = std::chrono::steady_clock::now();
        emit();
    }
};

RankPlan make_rank_plan(const Weight &w, unsigned rank, RowPolicy policy, bool floating) {
    const auto &t = w.source;
    const auto &f = quant::format(t.type);
    const auto &ranges = w.split.ranges.at(rank);
    RankPlan plan{};
    plan.source_stride = size_t(t.bytes() / t.rows());
    if (w.split.placement == Placement::columns) {
        for (const auto &r : ranges) {
            if (floating)
                plan.pieces.push_back({uint64_t(r.start) * f.bytes,
                                       uint64_t(r.count) * f.bytes});
            else
                plan.pieces.push_back({uint64_t(r.start / f.block) * f.bytes,
                                       uint64_t(r.count / f.block)});
        }
    } else if (floating) {
        plan.pieces.push_back({0, t.shape.at(0) * f.bytes});
    } else {
        plan.pieces.push_back({0, t.shape.at(0) / f.block});
    }
    if (w.split.placement == Placement::rows) {
        uint64_t local = 0;
        for (const auto &r : ranges) {
            plan.segments.push_back({local, r.start, r.count});
            local += r.count;
        }
    } else {
        plan.segments.push_back({0, 0, w.local_layout(rank, policy).rows});
    }
    return plan;
}

template <unsigned Payload, unsigned Metadata>
void split_rows(const RankPlan &plan, const char *src, uint64_t rows, const quant::QuantLayout &layout,
                char *dst_payload, char *dst_scales) {
    constexpr size_t block_bytes = Payload + Metadata;
    for (uint64_t row = 0; row < rows; ++row) {
        const char *srow = src + row * plan.source_stride;
        char *p = dst_payload;
        char *s = dst_scales;
        for (const Piece &piece : plan.pieces) {
            const char *b = srow + piece.src_offset;
            const uint64_t n = piece.count;
            for (uint64_t i = 0; i < n; ++i) {
                std::memcpy(s, b, Metadata);
                std::memcpy(p, b + Metadata, Payload);
                s += Metadata;
                p += Payload;
                b += block_bytes;
            }
        }
        if (layout.payload_stride > layout.payload_bytes)
            std::memset(p, 0, layout.payload_stride - layout.payload_bytes);
        dst_payload += layout.payload_stride;
        dst_scales += layout.scale_stride;
    }
}

void copy_float_rows(const RankPlan &plan, const char *src, uint64_t rows,
                     const quant::QuantLayout &layout, char *dst_payload) {
    for (uint64_t row = 0; row < rows; ++row) {
        const char *srow = src + row * plan.source_stride;
        char *p = dst_payload;
        for (const Piece &piece : plan.pieces) {
            std::memcpy(p, srow + piece.src_offset, piece.count);
            p += piece.count;
        }
        if (layout.payload_stride > layout.payload_bytes)
            std::memset(p, 0, layout.payload_stride - layout.payload_bytes);
        dst_payload += layout.payload_stride;
    }
}

void repack_rows(const RankPlan &plan, const Weight &w, const char *src, uint64_t rows,
                 const quant::QuantLayout &layout, char *dst_payload, char *dst_scales) {
    const auto &f = quant::format(w.source.type);
    if (f.metadata == 0)
        copy_float_rows(plan, src, rows, layout, dst_payload);
    else if (w.source.type == Type::q8)
        split_rows<32, 2>(plan, src, rows, layout, dst_payload, dst_scales);
    else if (w.source.type == Type::iq4)
        split_rows<16, 2>(plan, src, rows, layout, dst_payload, dst_scales);
    else
        throw std::runtime_error(w.source.name + " unsupported upload type " + f.name);
}

void upload_host(ReadAhead &ahead, const std::vector<int> &fds,
                 const std::vector<TensorJob> &jobs, char *embeddings,
                 UploadProgress &progress) {
    std::vector<char> raw;
    for (const auto &job : jobs) {
        const auto &w = *job.weight;
        if (w.split.placement != Placement::host)
            continue;
        const auto &t = w.source;
        const auto &layout = job.layouts[0];
        const uint64_t rows = layout.rows;
        const size_t stride = job.ranks[0].source_stride;
        const uint64_t chunk = std::max<uint64_t>(1, raw_bytes / stride);
        raw.resize(size_t(std::min(rows, chunk)) * stride);
        char *dst = embeddings + job.host_offset;
        const int fd = fds.at(t.shard);
        for (uint64_t start = 0; start < rows; start += chunk) {
            const uint64_t n = std::min(chunk, rows - start);
            const uint64_t bytes = n * stride;
            pread_all(fd, raw.data(), size_t(bytes), t.offset + start * stride);
            ahead.advance(bytes);
            progress.add(job.ple, bytes);
            char *scales = layout.scale_stride
                               ? dst + layout.scale_offset + start * layout.scale_stride
                               : nullptr;
            repack_rows(job.ranks[0], w, raw.data(), n, layout,
                        dst + start * layout.payload_stride, scales);
            drop_cache(fd, t.offset + start * stride, bytes);
        }
    }
}

void upload_gpu(ReadAhead &ahead, const std::vector<int> &fds,
                const std::vector<TensorJob> &jobs, std::array<Staging, 2> &stage,
                ResidentWeights &model, uint64_t upload_bytes, UploadProgress &progress) {
    std::vector<char> raw;
    for (const auto &job : jobs) {
        const auto &w = *job.weight;
        const auto &t = w.source;
        if (w.split.placement == Placement::host)
            continue;
        const int fd = fds.at(t.shard);
        const uint64_t source_rows = t.rows();
        const size_t stride = job.ranks[0].source_stride;
        // Per-rank staging state. Fixed payload/scale offsets inside each buffer.
        uint64_t cap_rows[2]{}, fill[2]{}, pending[2]{}, written[2]{};
        char *stage_scales[2]{};
        for (int rank : {0, 1}) {
            const auto &layout = job.layouts[rank];
            cap_rows[rank] = upload_bytes / layout.row_bytes();
            if (!cap_rows[rank])
                throw std::runtime_error(t.name + " row exceeds upload buffer");
            cap_rows[rank] = std::min(cap_rows[rank], layout.rows);
            stage_scales[rank] = stage[rank].ptr + cap_rows[rank] * layout.payload_stride;
        }
        auto flush = [&](int rank) {
            if (!fill[rank])
                return;
            const auto &layout = job.layouts[rank];
            const auto &binding = model.tensors[rank][t.name];
            const uint64_t n = fill[rank];
            check(hipSetDevice(rank), rank, "select weight destination");
            check(hipMemcpy(binding.payload + pending[rank] * layout.payload_stride,
                            stage[rank].ptr, n * layout.payload_stride,
                            hipMemcpyHostToDevice),
                  rank, t.name.c_str());
            if (layout.scale_stride)
                check(hipMemcpy(binding.scales + pending[rank] * layout.scale_stride,
                                stage_scales[rank], n * layout.scale_stride,
                                hipMemcpyHostToDevice),
                      rank, t.name.c_str());
            pending[rank] += n;
            written[rank] += n;
            fill[rank] = 0;
        };
        auto append = [&](const MergeSegment &seg, const char *src, uint64_t rows) {
            const int rank = int(seg.rank);
            const auto &layout = job.layouts[rank];
            uint64_t local = seg.local_start;
            const char *s = src;
            while (rows) {
                // A deinterleaved row slice may jump to a different destination plane.
                if (pending[rank] + fill[rank] != local) {
                    flush(rank);
                    pending[rank] = local;
                }
                const uint64_t room = cap_rows[rank] - fill[rank];
                const uint64_t take = std::min(rows, room);
                repack_rows(job.ranks[rank], w, s, take, layout,
                            stage[rank].ptr + fill[rank] * layout.payload_stride,
                            stage_scales[rank] + fill[rank] * layout.scale_stride);
                fill[rank] += take;
                local += take;
                s += take * stride;
                rows -= take;
                if (fill[rank] == cap_rows[rank])
                    flush(rank);
            }
        };

        const uint64_t raw_rows = std::max<uint64_t>(1, raw_bytes / stride);
        raw.resize(size_t(std::min(source_rows, raw_rows)) * stride);
        uint64_t sr = 0;
        while (sr < source_rows) {
            const uint64_t nread = std::min(raw_rows, source_rows - sr);
            const uint64_t bytes = nread * stride;
            pread_all(fd, raw.data(), size_t(bytes), t.offset + sr * stride);
            ahead.advance(bytes);
            progress.add(job.ple, bytes);
            const uint64_t end = sr + nread;
            for (const auto &seg : job.merged) {
                if (seg.source_start >= end)
                    break;
                const uint64_t seg_end = seg.source_start + seg.count;
                if (seg_end <= sr)
                    continue;
                const uint64_t lo = std::max(sr, seg.source_start);
                const uint64_t hi = std::min(end, seg_end);
                if (lo < hi) {
                    MergeSegment part = seg;
                    part.local_start = seg.local_start + (lo - seg.source_start);
                    append(part, raw.data() + (lo - sr) * stride, hi - lo);
                }
            }
            drop_cache(fd, t.offset + sr * stride, bytes);
            sr = end;
        }
        for (int rank : {0, 1}) {
            flush(rank);
            if (written[rank] != job.layouts[rank].rows)
                throw std::logic_error(t.name + " incomplete weight upload");
        }
    }
}

// Pre-bind the destination planes. The normal file-order reader then writes
// both source tensors straight into their final rows, even across shards.
void bind_stacks(const ModelPlan &plan, ResidentWeights &model, const Budget &budget,
                 RowPolicy policy, uint64_t (&used)[2]) {
    if (plan.stacks.empty())
        return;
    std::map<std::string, const Weight *> sources;
    for (const auto &w : plan.weights)
        sources.emplace(w.source.name, &w);
    for (const auto &stack : plan.stacks) {
        if (sources.contains(stack.name))
            throw std::logic_error("duplicate resident weight " + stack.name);
        for (unsigned rank : {0u, 1u}) {
            const auto a = sources.at(stack.first)->local_layout(rank, policy);
            const auto b = sources.at(stack.second)->local_layout(rank, policy);
            const auto joined = quant::layout(a.type, a.k, a.rows + b.rows, policy);
            const auto bytes = a.allocation_bytes + b.allocation_bytes;
            if (joined.payload_stride != a.payload_stride || joined.payload_stride != b.payload_stride ||
                joined.allocation_bytes > bytes || bytes > budget.weights[rank] - used[rank])
                throw std::logic_error("incompatible resident layout " + stack.name);
            auto *base = model.vram[rank] + used[rank];
            auto *scales = joined.scale_stride ? base + joined.scale_offset : nullptr;
            auto &tensors = model.tensors[rank];
            tensors.emplace(stack.name, Binding{joined, base, scales});
            tensors.emplace(stack.first, Binding{a, base, scales});
            tensors.emplace(stack.second, Binding{b, base + a.rows * a.payload_stride,
                            scales ? scales + a.rows * a.scale_stride : nullptr});
            used[rank] += bytes;
        }
    }
}

void upload(const ModelPlan &plan, const Budget &b, ResidentWeights &model, RowPolicy policy,
            uint64_t headroom, const std::function<void(const LoadProgress &)> &progress_callback) {
    UploadProgress progress(plan, progress_callback);
    progress.initial();
    std::vector<InputFile> files;
    files.reserve(plan.files.size());
    for (const auto &path : plan.files)
        files.emplace_back(path);
    std::vector<int> fds;
    fds.reserve(files.size());
    for (const auto &f : files)
        fds.push_back(f.fd);

    // Split spare host memory between the two independent file readers.
    const auto lead = std::min<uint64_t>(headroom / 2, 2ULL << 30);
    ReadAhead host_ahead(plan, fds, true, lead);
    ReadAhead gpu_ahead(plan, fds, false, lead);

    core::DeviceGuard guard;
    std::array<Staging, 2> stage{};
    char *mapped[2]{};
    check(hipSetDevice(0), 0, "select embedding owner");
    if (b.embeddings)
        check(hipHostMalloc(&model.embeddings, b.embeddings,
                            hipHostMallocPortable | hipHostMallocMapped),
              0, "pin shared embedding tables");
    for (int rank : {0, 1}) {
        check(hipSetDevice(rank), rank, "select upload target");
        if (b.embeddings)
            check(hipHostGetDevicePointer(reinterpret_cast<void **>(&mapped[rank]),
                                          model.embeddings, 0),
                  rank, "map shared tables");
        check(hipMalloc(&model.vram[rank], b.weights[rank]), rank,
              "allocate weight arena");
        check(hipHostMalloc(&stage[rank].ptr, b.upload), rank, "pin upload buffer");
    }

    uint64_t used[2]{}, host = 0;
    bind_stacks(plan, model, b, policy, used);
    std::vector<TensorJob> jobs;
    jobs.reserve(plan.weights.size());
    for (const auto &w : plan.weights) {
        const auto &t = w.source;
        const auto &f = quant::format(t.type);
        const bool floating = f.metadata == 0;
        const bool shared = w.split.placement == Placement::host;
        TensorJob job{};
        job.weight = &w;
        job.ple = !plan.arch.ple_tensor.empty() && t.name == plan.arch.ple_tensor;
        if (shared) {
            job.layouts[0] = w.local_layout(0, policy);
            job.layouts[1] = job.layouts[0];
            job.host_offset = host;
            for (int rank : {0, 1}) {
                const auto &layout = job.layouts[0];
                auto &binding = model.tensors[rank][t.name];
                binding.layout = layout;
                binding.payload = mapped[rank] + host;
                binding.scales = layout.scale_stride ? binding.payload + layout.scale_offset
                                                     : nullptr;
            }
            job.ranks[0] = make_rank_plan(w, 0, policy, floating);
            host += job.layouts[0].allocation_bytes;
        } else {
            for (int rank : {0, 1}) {
                const auto &layout = w.local_layout(rank, policy);
                job.layouts[rank] = layout;
                auto &binding = model.tensors[rank][t.name];
                if (!binding.payload) {
                    char *base = model.vram[rank] + used[rank];
                    binding = {layout, base, layout.scale_stride ? base + layout.scale_offset : nullptr};
                    used[rank] += layout.allocation_bytes;
                }
                job.ranks[rank] = make_rank_plan(w, rank, policy, floating);
            }
            if (w.split.placement == Placement::rows) {
                for (int rank : {0, 1}) {
                    for (const auto &seg : job.ranks[rank].segments)
                        job.merged.push_back(
                            {seg.source_start, seg.count, seg.local_start, unsigned(rank)});
                }
                std::sort(job.merged.begin(), job.merged.end(),
                          [](const MergeSegment &a, const MergeSegment &b) {
                              if (a.source_start != b.source_start)
                                  return a.source_start < b.source_start;
                              return a.rank < b.rank;
                          });
                uint64_t next = 0;
                for (const auto &seg : job.merged) {
                    if (seg.source_start != next)
                        throw std::logic_error(t.name + " row source gap");
                    next += seg.count;
                }
                if (next != t.rows())
                    throw std::logic_error(t.name + " row source coverage");
            } else {
                if (job.layouts[0].rows != t.rows() || job.layouts[1].rows != t.rows())
                    throw std::logic_error(t.name + " column row count mismatch");
                job.merged.push_back({0, t.rows(), 0, 0});
                job.merged.push_back({0, t.rows(), 0, 1});
            }
        }
        jobs.push_back(std::move(job));
    }
    if (host != b.embeddings || used[0] != b.weights[0] || used[1] != b.weights[1])
        throw std::logic_error("weight placement does not match budget");

    std::exception_ptr host_error, gpu_error;
    std::thread host_thread([&] {
        try {
            upload_host(host_ahead, fds, jobs, model.embeddings, progress);
        } catch (...) {
            host_error = std::current_exception();
        }
    });
    try {
        upload_gpu(gpu_ahead, fds, jobs, stage, model, b.upload, progress);
    } catch (...) {
        gpu_error = std::current_exception();
    }
    host_thread.join();
    if (host_error)
        std::rethrow_exception(host_error);
    if (gpu_error)
        std::rethrow_exception(gpu_error);
    for (const auto &stack : plan.stacks)
        for (auto &tensors : model.tensors) {
            tensors.erase(stack.first);
            tensors.erase(stack.second);
        }
    if (plan.arch.row_views) {
        for (unsigned rank : {0u, 1u}) {
            auto &tensors = model.tensors[rank];
            for (const auto &v : plan.arch.row_views(rank)) {
                const auto &src = tensors.at(v.source);
                const auto &l = src.layout;
                if (v.first > l.rows || !v.count || v.count > l.rows - v.first)
                    throw std::logic_error(v.name + " invalid local row view");
                auto layout = quant::layout(l.type, l.k, v.count, policy);
                if (layout.payload_stride != l.payload_stride)
                    throw std::logic_error(v.name + " incompatible row stride");
                Binding view{layout, src.payload + v.first * l.payload_stride,
                             src.scales ? src.scales + v.first * l.scale_stride : nullptr};
                if (!tensors.emplace(v.name, view).second)
                    throw std::logic_error(v.name + " duplicate local row view");
            }
        }
    }
    progress.finish();
    guard.restore();
}
} // namespace
} // namespace minfer::model

namespace minfer {
Budget model::load(const ModelPlan &plan, PlanOptions options, ResidentWeights &resident,
                   const std::function<void(const LoadProgress &)> &progress) {
    if (resident.embeddings || resident.vram[0] || resident.vram[1])
        throw std::logic_error("weights already resident");
    auto link = preflight({.link = options.host_link ? Link::host : Link::automatic});
    options.host_link = link.link == Link::host;
    for (int i : {0, 1})
        options.available[i] = std::min(options.available[i], link.devices[i].free_bytes);
    options.host_available = std::min(options.host_available, model::host_limit());
    const auto b = model::budget(plan.arch, plan.weights, options);
    resident.link = link.link;
    model::upload(plan, b, resident, options.row_policy, options.host_available - b.pinned, progress);
    return b;
}

Budget check_load(const std::filesystem::path &first, PlanOptions options) {
    model::ResidentWeights resident;
    return model::load(model::open_model(first, options.ple), options, resident);
}
} // namespace minfer
