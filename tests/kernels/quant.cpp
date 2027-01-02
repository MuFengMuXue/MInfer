#include "runtime/device.hpp"
#include "comm/pair.hpp"
#include "engine/session.hpp"
#include "models/blocks/qsa/qsa_block.hpp"
#include <tuple>
#include "models/blocks/common/scratch.hpp"
#include "models/blocks/residual/residual.hpp"
#include "kernels/gemm/matmul.hpp"
#include "kernels/gemm/projection.hpp"
#include "kernels/gemm/verify.hpp"
#include "kernels/sampling/sampling.hpp"
#include "kernels/gemm/tile.hip.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace {
using namespace minfer;
using namespace minfer::quant;

// Inputs have exactly representable block scales. Include zero blocks and
// non-integer values to exercise activation quantization and rounding.
struct Sample {
    QuantLayout l;
    unsigned tokens;
    std::vector<char> raw, packed;
    std::vector<float> x, scales;
    std::vector<int8_t> bytes;

    Sample(Type type, unsigned rows, unsigned k, unsigned n, RowPolicy policy)
        : l(layout(type, k, rows, policy)), tokens(n), raw(rows * k / 32 * format(type).bytes),
          packed(l.allocation_bytes), x(n * k), scales(n * k / 32), bytes(n * k) {
        const auto f = format(type);
        Planes dst{{packed.data(), l.scale_offset},
                   {packed.data() + l.scale_offset, rows * l.scale_stride}};
        unsigned seed = 17;
        for (unsigned r = 0; r < rows; ++r) {
            const auto width = k / 32 * f.bytes;
            char *row = raw.data() + r * width;
            for (unsigned b = 0; b < k / 32; ++b) {
                char *block = row + b * f.bytes;
                const uint16_t d = (r + b) % 3 == 0 ? 0xb800 : 0x3400;
                std::memcpy(block, &d, 2);
                for (unsigned j = 2; j < f.bytes; ++j) {
                    seed = 1664525 * seed + 1013904223;
                    block[j] = char(seed >> 24);
                }
            }
            repack(f, {row, width}, dst);
            finish_row(l, dst);
        }
        for (unsigned i = 0; i < n * k; ++i) {
            const auto b = i / 32;
            scales[b] = b % 13 == 1 ? 0.0f : (b % 2 ? 0.5f : 1.0f);
            const float value = i % 32 == 0 ? -127.0f : int((i * 19) % 29) - 14.25f;
            x[i] = value * scales[b];
            bytes[i] = scales[b] == 0 ? 0 : int8_t(std::round(value));
        }
    }

    // Direct interpretation of the original GGUF row, independent of the tile and dot code.
    float reference(unsigned row, unsigned col) const {
        constexpr int lut[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const auto f = format(l.type);
        double sum = 0;
        for (unsigned b = 0; b < l.k / 32; ++b) {
            const auto *p = raw.data() + (row * l.k / 32 + b) * f.bytes;
            const auto scale = uint8_t(p[1]) == 0xb8 ? -0.5 : 0.25;
            const auto index = col * l.k / 32 + b;
            int dot = 0;
            for (unsigned j = 0; j < 32; ++j) {
                const int w = l.type == Type::q8 ? int8_t(p[2 + j])
                                                 : lut[(uint8_t(p[2 + j % 16]) >> (4 * (j / 16))) & 15];
                dot += w * bytes[index * 32 + j];
            }
            sum += scale * scales[index] * dot;
        }
        return float(sum);
    }

    void verify(const std::vector<float> &output) const {
        // Bound reference cost on long benchmark shapes, always check the final element.
        const size_t step = std::max<size_t>(1, output.size() / 4096);
        for (size_t i = 0; i < output.size(); i += step)
            if (output[i] != reference(i % l.rows, i / l.rows))
                throw std::runtime_error("matrix mismatch at element " + std::to_string(i));
        if (output.back() != reference(l.rows - 1, tokens - 1))
            throw std::runtime_error("last element mismatch");
    }
};

template <Type T, unsigned Columns> void check_tile() {
    using Tile = RowTile<T>;
    const Sample sample(T, 128, 544, Columns, RowPolicy::automatic);
    const auto &l = sample.l;
    std::vector<float> result(128 * Columns);
    // Exercise the same register rotation and producer/consumer mapping on the host.
    for (unsigned tid = 0; tid < threads; ++tid) {
        float acc[tile_rows][Columns]{};
        for (unsigned base = 0; base < l.k / 32; base += group) {
            const auto b = base + tid % group;
            for (unsigned start = 0; start < tile_rows; start += Tile::stage) {
                for (unsigned j = 0; j < Tile::stage && b < l.k / 32; ++j) {
                    const unsigned slot = Tile::slot(tid, j);
                    const auto row = Tile::loader_row(slot, start);
                    if (slot >= threads * Tile::stage || slot % group != tid % group ||
                        row != tid / group * tile_rows + start + j)
                        throw std::runtime_error("tile ownership mismatch");
                    typename Tile::Packed p;
                    uint16_t scale;
                    const auto *ptr = sample.packed.data();
                    std::memcpy(&p, ptr + row * l.payload_stride + b * sizeof(p), sizeof(p));
                    std::memcpy(&scale, ptr + l.scale_offset + row * l.scale_stride + 2 * b, 2);
                    auto w = QuantTraits<T>::unpack(p);
                    for (unsigned c = 0; c < Columns; ++c) {
                        const auto i = c * l.k / 32 + b;
                        Int8Block x;
                        std::memcpy(&x, sample.bytes.data() + i * 32, 32);
                        acc[j][c] += dot32(w, x) * fp16(scale) * sample.scales[i];
                    }
                }
                Tile::rotate(acc);
            }
        }
        for (unsigned r = 0; r < tile_rows; ++r)
            for (unsigned c = 0; c < Columns; ++c)
                result[c * l.rows + tid / group * tile_rows + r] += acc[r][c];
    }
    sample.verify(result);
}

void check_dispatch() {
    const auto enabled = [](const char *name) {
        const char *value = std::getenv(name);
        return !value || std::string_view(value) != "0";
    };
    constexpr size_t bytes = 6144u * 4096 * 34 / 32;
    const size_t iq4_bytes = enabled("MINFER_IQ4_FFN_SCALAR") ? bytes : 0;
    const size_t q8_bytes = enabled("MINFER_Q8_FFN_SCALAR") ? bytes : 0;
    for (unsigned k : {4096u, 6144u}) {
        const unsigned rows = k == 4096 ? 6144 : 4096;
        const Binding iq4{layout(Type::iq4, k, rows, RowPolicy::automatic)};
        const Binding q8{layout(Type::q8, k, rows, RowPolicy::automatic)};
        if (scalar_ffn_workspace(iq4, 511) || scalar_ffn_workspace(iq4, 512) != iq4_bytes ||
            scalar_ffn_workspace(q8, 32) != q8_bytes ||
            scalar_ffn_workspace({layout(Type::iq4, k, 2048, RowPolicy::automatic)}, 4096))
            throw std::runtime_error("scalar FFN workspace mismatch");
    }
    constexpr size_t large_bytes = size_t{8704} * 5120 * 34 / 32;
    const auto check_27b = [&](Type type, unsigned rows, unsigned k) {
        const Binding w{layout(type, k, rows, RowPolicy::automatic)};
        const bool active = type == Type::iq4 ? iq4_bytes != 0 : q8_bytes != 0;
        const size_t expected = active ? size_t(rows) * k * 34 / 32 : 0;
        if (scalar_ffn_workspace(w, 511) || scalar_ffn_workspace(w, 512) != expected ||
            scalar_ffn_workspace({layout(type, k, rows - 256, RowPolicy::automatic)}, 4096))
            throw std::runtime_error("27B scalar workspace mismatch");
    };
    for (auto type : {Type::iq4, Type::q8}) {
        check_27b(type, 8704, 5120);
        check_27b(type, 5120, 8704);
    }
    for (auto [rows, k] : {std::pair{8192u, 5120u}, std::pair{6144u, 5120u},
                           std::pair{512u, 5120u}, std::pair{5120u, 3072u}})
        check_27b(Type::iq4, rows, k);
    auto expect = [](Type type, unsigned rows, unsigned k, unsigned stride, unsigned limit) {
        const auto l = layout(type, k, rows, RowPolicy::automatic);
        if (l.payload_stride != stride || narrow_columns(l, limit) != 2 ||
            narrow_columns(l, limit + 1) != 4)
            throw std::runtime_error("automatic layout or tile mismatch");
    };
    expect(Type::iq4, 256, 2048, 1040, 128);
    expect(Type::q8, 256, 2048, 2064, 512);
    expect(Type::iq4, 2048, 256, 128, 64);
    expect(Type::q8, 2048, 256, 272, 16);
    expect(Type::iq4, 2048, 2048, 1040, 16);
    expect(Type::q8, 2048, 2048, 2064, 2);
    expect(Type::q8, 8192, 256, 272, 8);
    expect(Type::iq4, 131, 2080, 1040, 2);
    const auto compact = layout(Type::q8, 2048, 256, RowPolicy::compact);
    if (narrow_columns(compact, 512) != 4)
        throw std::runtime_error("compact Q8 tile mismatch");
    const auto down = layout(Type::q8, 256, 2048, RowPolicy::automatic);
    const auto compact_down = layout(Type::q8, 256, 2048, RowPolicy::compact);
    if (gemm_columns(down, 31) != 4 || gemm_columns(down, 32) != 32 ||
        gemm_columns(down, 33) != 4 || gemm_columns(down, 34) != 32 ||
        gemm_columns(compact_down, 33) != 32 || gemm_columns(compact, 256) != 32)
        throw std::runtime_error("wide Q8 tile dispatch mismatch");
    const auto iq4_down = layout(Type::iq4, 256, 2048, RowPolicy::padded);
    const auto iq4_mixer = layout(Type::iq4, 8192, 260, RowPolicy::automatic);
    if (gemm_columns(iq4_down, 31) != 2 || gemm_columns(iq4_down, 32) != 32 ||
        gemm_columns(iq4_down, 33) != 32 || narrow_columns(iq4_down, 33) != 2 ||
        gemm_columns(iq4_mixer, 31) != 4 || gemm_columns(iq4_mixer, 256) != 32)
        throw std::runtime_error("wide IQ4 tile dispatch mismatch");
}

void check(hipError_t status) {
    core::check(status, -1, "quant kernel test");
}

template <class T> struct Buffer {
    T *ptr{};
    explicit Buffer(size_t n) {
        check(hipMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)));
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() {
        (void)hipFree(ptr);
    }

    void upload(const std::vector<T> &src) {
        check(hipMemcpy(ptr, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read(size_t count) {
        std::vector<T> dst(count);
        check(hipMemcpy(dst.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        return dst;
    }
};

void check_gdn_dot2(unsigned n) {
    constexpr unsigned width = 5120, rows = 48;
    const auto l = layout(Type::f16, width, rows, RowPolicy::automatic);
    std::vector<_Float16> weights(rows * width);
    std::vector<float> x(n * width);
    unsigned seed = 7;
    auto sample = [&] {
        seed = 1664525 * seed + 1013904223;
        return float(int(seed >> 16) - 32768) / 32768.f;
    };
    for (auto &w : weights)
        w = _Float16(sample());
    for (auto &v : x)
        v = sample();
    Buffer<_Float16> w(weights.size());
    Buffer<float> input(x.size()), out(n * rows);
    w.upload(weights);
    input.upload(x);
    check(project({l, reinterpret_cast<char *>(w.ptr), nullptr}, input.ptr, out.ptr, n, nullptr));
    const auto y = out.read(n * rows);
    const auto *flag = std::getenv("MINFER_GDN_FP16_DOT2");
    const bool dot = !flag || std::string_view(flag) != "0";
    double max_error = 0;
    for (unsigned i = 0; i < y.size(); ++i) {
        double sum = 0;
        for (unsigned k = 0; k < width; ++k) {
            const float v = x[i / rows * width + k];
            sum += double(weights[i % rows * width + k]) * (dot ? float(_Float16(v)) : v);
        }
        if (!std::isfinite(y[i]) || std::abs(y[i] - sum) > 1e-4)
            throw std::runtime_error("GDN beta/alpha projection differs from CPU reference");
        max_error = std::max(max_error, std::abs(y[i] - sum));
    }
    std::cout << "GDN tokens=" << n << " max_abs_error=" << max_error << "\n";
}

// Compare local and peer outputs byte-for-byte against the regular IQ4_NL kernel.
enum class PeerOutput { none, bf16, fp32 };

void check_iq4_scalar_prefill(unsigned rows, unsigned k, unsigned tokens, PeerOutput mode) {
    Sample s(Type::iq4, rows, k, tokens, RowPolicy::automatic);
    const size_t cells = size_t(tokens) * rows;
    const size_t bytes = size_t(rows) * k * 34 / 32;
    Buffer<char> data(s.packed.size()), scratch(bytes);
    Buffer<float> input(s.x.size()), scales(s.scales.size()), output(cells);
    Buffer<int8_t> values(s.x.size());
    const bool peer = mode != PeerOutput::none;
    const bool bf16 = mode == PeerOutput::bf16;
    const size_t peer_bytes = cells * (bf16 ? sizeof(uint16_t) : sizeof(float));
    Buffer<char> peer_out(peer ? peer_bytes : 1);
    data.upload(s.packed);
    input.upload(s.x);
    const Binding w{s.l, data.ptr, data.ptr + s.l.scale_offset};
    const Activations x{values.ptr, scales.ptr};
    check(quantize_repacked(input.ptr, x, tokens, k, nullptr));
    std::vector<float> reference;
    std::vector<char> reference_peer;
    auto project = [&](size_t capacity, std::vector<float> &out, std::vector<char> &pb) {
        check(hipMemset(output.ptr, 0xff, cells * sizeof(float)));
        if (peer)
            check(hipMemset(peer_out.ptr, 0xff, peer_bytes));
        check(matmul_repacked(
            w, x, output.ptr, tokens, nullptr,
            peer ? reinterpret_cast<float *>(peer_out.ptr) : nullptr, bf16,
            {scratch.ptr, capacity}));
        out = output.read(cells);
        if (peer)
            pb = peer_out.read(peer_bytes);
    };
    project(0, reference, reference_peer);
    s.verify(reference);
    std::vector<float> actual;
    std::vector<char> actual_peer;
    project(bytes, actual, actual_peer);
    if (std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)))
        throw std::runtime_error("IQ4 scalar projection mismatch for " + std::to_string(rows) +
                                 "x" + std::to_string(k) + " tokens=" + std::to_string(tokens));
    if (peer && actual_peer != reference_peer)
        throw std::runtime_error("IQ4 scalar peer mismatch for " + std::to_string(rows) + "x" +
                                 std::to_string(k));
}

void check_iq4_prefill() {
    using enum PeerOutput;
    for (auto [rows, k, mode] : {std::tuple{8704u, 5120u, none},
                                 std::tuple{5120u, 8704u, bf16},
                                 std::tuple{8192u, 5120u, none},
                                 std::tuple{6144u, 5120u, none},
                                 std::tuple{512u, 5120u, none},
                                 std::tuple{5120u, 3072u, bf16},
                                 std::tuple{9984u, 6656u, none},
                                 std::tuple{6656u, 9984u, fp32},
                                 std::tuple{2048u, 6656u, none},
                                 std::tuple{6656u, 2048u, fp32}})
        check_iq4_scalar_prefill(rows, k, 512, mode);
}

// Compare complete projections against the regular LDS kernel, including
// the last K stripe where the scalar path must stop prefetching.
void check_q8_prefill(unsigned rows, unsigned tokens) {
    constexpr unsigned k = 2048;
    const Sample s(Type::q8, rows, k, tokens, RowPolicy::automatic);
    const size_t bytes = rows * k / 32 * format(Type::q8).bytes;
    Buffer<char> data(s.packed.size()), scratch(bytes);
    Buffer<float> input(s.x.size()), scales(s.scales.size()), output(tokens * rows);
    Buffer<int8_t> values(s.x.size());
    data.upload(s.packed);
    input.upload(s.x);
    const Binding w{s.l, data.ptr, data.ptr + s.l.scale_offset};
    const Activations x{values.ptr, scales.ptr};
    check(quantize_repacked(input.ptr, x, tokens, k, nullptr));
    auto project = [&](size_t capacity) {
        check(hipMemset(output.ptr, 0xff, tokens * rows * sizeof(float)));
        check(matmul_repacked(w, x, output.ptr, tokens, nullptr, nullptr, false,
                              {scratch.ptr, capacity}));
        return output.read(tokens * rows);
    };
    const auto reference = project(0);
    s.verify(reference);
    const auto actual = project(bytes);
    if (std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)))
        throw std::runtime_error("Q8 prefill mismatch for " + std::to_string(rows) +
                                 " rows and " + std::to_string(tokens) + " tokens");
}

constexpr unsigned rounds = 9;
constexpr unsigned launches = 50;

struct Trial {
    Binding weights;
    unsigned columns;
    std::array<float, rounds> us{};
};

void bench(int device, Type type, unsigned rows, unsigned k, unsigned tokens) {
    const Sample s(type, rows, k, tokens, RowPolicy::compact);
    const Sample padded(type, rows, k, tokens, RowPolicy::padded);
    const auto needed = s.packed.size() + padded.packed.size() +
                        s.x.size() * (sizeof(float) + sizeof(int8_t)) +
                        (s.scales.size() + tokens * rows) * sizeof(float);
    size_t free_bytes, total_bytes;
    check(hipMemGetInfo(&free_bytes, &total_bytes));
    if (free_bytes < needed)
        throw std::runtime_error("HIP " + std::to_string(device) + " benchmark short by " +
                                 std::to_string(needed - free_bytes) + " bytes");
    Buffer<char> data(s.packed.size()), extra(padded.packed.size());
    Buffer<float> input(s.x.size()), scales(s.scales.size()), output(tokens * rows);
    Buffer<int8_t> values(s.x.size());
    data.upload(s.packed);
    extra.upload(padded.packed);
    input.upload(s.x);
    const Activations x{values.ptr, scales.ptr};
    check(quantize(input.ptr, x, tokens, k, nullptr));
    if (values.read(s.bytes.size()) != s.bytes || scales.read(s.scales.size()) != s.scales)
        throw std::runtime_error("activation quantization mismatch");

    const Binding compact{s.l, data.ptr, data.ptr + s.l.scale_offset};
    const Binding aligned{padded.l, extra.ptr, extra.ptr + padded.l.scale_offset};
    std::vector<Trial> trials;
    for (unsigned columns : {2u, 4u}) {
        trials.push_back({compact, columns});
        if (s.l.payload_stride != padded.l.payload_stride)
            trials.push_back({aligned, columns});
        if (tokens == 1)
            break;
    }
    auto run = [&](const Trial &trial) {
        check(matmul(trial.weights, x, output.ptr, tokens, nullptr, trial.columns));
    };
    for (const auto &trial : trials) {
        check(hipMemset(output.ptr, 0xff, tokens * rows * sizeof(float)));
        run(trial);
        s.verify(output.read(tokens * rows));
    }

    const auto automatic = layout(type, k, rows, RowPolicy::automatic);
    const auto &selected = automatic.payload_stride == s.l.payload_stride ? compact : aligned;
    check(hipMemset(output.ptr, 0xff, tokens * rows * sizeof(float)));
    check(matmul(selected, x, output.ptr, tokens, nullptr));
    s.verify(output.read(tokens * rows));

    // CPU reference checks leave the GPU idle, especially on large shapes.
    using Clock = std::chrono::steady_clock;
    const auto warm_until = Clock::now() + std::chrono::milliseconds(20);
    do {
        for (const auto &trial : trials)
            for (unsigned i = 0; i < 8; ++i)
                run(trial);
        check(hipStreamSynchronize(nullptr));
    } while (Clock::now() < warm_until);

    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (unsigned r = 0; r < rounds; ++r) {
        // Rotate first position and reverse each second pass through the orders.
        for (unsigned j = 0; j < trials.size(); ++j) {
            const auto index = (r + j) % trials.size();
            auto &trial = trials[(r / trials.size()) % 2 ? trials.size() - 1 - index : index];
            for (unsigned i = 0; i < 5; ++i)
                run(trial);
            check(hipEventRecord(start, nullptr));
            for (unsigned i = 0; i < launches; ++i)
                run(trial);
            check(hipEventRecord(stop, nullptr));
            check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms, start, stop));
            trial.us[r] = ms * 1000 / launches;
        }
    }
    check(hipEventDestroy(stop));
    check(hipEventDestroy(start));
    for (const auto &trial : trials) {
        auto sorted = trial.us;
        std::ranges::sort(sorted);
        const float median = sorted[rounds / 2];
        std::cout << "GPU=" << device << " " << format(type).name << " M=" << rows << " K=" << k
                  << " N=" << tokens << " stride=" << trial.weights.layout.payload_stride
                  << " columns=" << (tokens == 1 ? 1 : trial.columns) << " median_us=" << median
                  << " TOPS=" << 2.0 * rows * k * tokens / (median * 1e6) << " samples_us=";
        for (unsigned i = 0; i < rounds; ++i)
            std::cout << (i ? "," : "") << trial.us[i];
        std::cout << '\n';
    }
}

// Compare intermediate FP32 values too: small differences in the HC collapse
// can survive even when both quantized next inputs happen to be identical.
void check_verify_hc(Type type, unsigned tokens, bool inject, bool final = false) {
    const size_t rows = final ? 256 : 260;
    Sample down(type, rows, 8192, 2, RowPolicy::automatic);
    Sample up(type, 8192, 256, 2, RowPolicy::automatic);
    // Divide the sample's FP16 scales by 32 to keep the sigmoid away from saturation.
    for (auto *sample : {&down, &up})
        for (size_t i = sample->l.scale_offset + 1; i < sample->packed.size(); i += 2)
            sample->packed[i] = char(uint8_t(sample->packed[i]) - 40);
    Buffer<char> d(down.packed.size()), u(up.packed.size()), scratch(2 << 20);
    d.upload(down.packed);
    u.upload(up.packed);
    std::vector<float> x(tokens * 8192);
    unsigned seed = 1337;
    for (auto &v : x) {
        seed = seed * 1664525u + 1013904223u;
        v = (int(seed >> 16) - 32768) * 0.000011f;
    }
    Buffer<float> state(x.size()), norm(x.size());
    state.upload(x);
    norm.upload(x);
    const residual::Weights w{norm.ptr, {down.l, d.ptr, d.ptr + down.l.scale_offset},
                              {up.l, u.ptr, u.ptr + up.l.scale_offset}};
    engine::Scratch tmp{scratch.ptr, 2 << 20};
    const Groups g{2048, 4, 1e-6f};
    Buffer<float> previous(x.size());
    previous.upload(x);
    auto run = [&](unsigned n, unsigned row) {
        auto *r = state.ptr + row * 8192;
        const float *block = inject ? previous.ptr + row * 2048 : nullptr;
        auto *mixed = tmp.take(n * 2048);
        auto *inj = final ? nullptr : tmp.take(n * 4);
        residual::Workspace work{tmp.activations(n * 8192), tmp.take(n * 8192), tmp.take(n * rows),
                                 tmp.take(n * 256), tmp.take(n * 8192)};
        work.decode_up = true;
        work.next_input = tmp.activations(n * 2048);
        if (inject)
            check(hipMemcpy(inj, x.data() + row * 4, n * 4 * sizeof(float), hipMemcpyHostToDevice));
        if (n == 1)
            check(residual::mix(g, n, w, r, work, mixed, inj, nullptr, false, inject ? inj : nullptr, block));
        else
            check(residual::mix_verify(g, n, w, r, work, mixed, inj, block, nullptr, false));
        return std::array<const void *, 6>{work.normalized, work.projected, mixed, inj,
                                            work.next_input.scales, work.next_input.values};
    };
    std::vector<std::array<const void *, 6>> reference;
    for (unsigned t = 0; t < tokens; ++t)
        reference.push_back(run(1, t));
    const auto expected_state = state.read(x.size());
    state.upload(x);
    const auto batch = run(tokens, 0);
    if (state.read(x.size()) != expected_state)
        throw std::runtime_error("HC residual mismatch");
    const size_t bytes[] = {8192 * 4, rows * 4, 2048 * 4, 4 * 4, 64 * 4, 2048};
    for (unsigned i = 0; i < batch.size(); ++i) {
        if (!batch[i])
            continue;
        const auto n = bytes[i];
        std::vector<char> expected(n * tokens), actual(n * tokens);
        for (unsigned t = 0; t < tokens; ++t)
            check(hipMemcpy(expected.data() + t * n, reference[t][i], n, hipMemcpyDeviceToHost));
        check(hipMemcpy(actual.data(), batch[i], n * tokens, hipMemcpyDeviceToHost));
        if (actual != expected)
            throw std::runtime_error("HC mismatch at plane " + std::to_string(i) +
                                     " tokens=" + std::to_string(tokens));
    }
}

void check_batch_candidates() {
    constexpr unsigned rows = 8, first = 124160;
    for (unsigned width : {513u, first}) {
        std::vector<float> logits(rows * width, -1.f);
        for (unsigned t = 0; t < rows; ++t) {
            auto *row = logits.data() + t * width;
            row[width - 1] = row[17 * t] = float(t);
        }
        logits[3 * width + 5] = NAN;
        Buffer<float> input(logits.size());
        input.upload(logits);
        Buffer<GreedyCandidate> output(rows), partial(rows * vocab_candidate_partials);
        check(vocab_candidate(input.ptr, width, first, output.ptr, partial.ptr, nullptr, nullptr, rows));
        const auto result = output.read(rows);
        for (unsigned t = 0; t < rows; ++t)
            if (result[t].index != first + 17 * t || result[t].value != float(t) ||
                result[t].nonfinite != unsigned(t == 3))
                throw std::runtime_error("batched greedy row mismatch");
    }
}

void check_draft_eh(Type type) {
    constexpr unsigned width = 2048;
    Sample s(type, width, 2 * width, 20, RowPolicy::automatic);
    Buffer<char> weights(s.packed.size());
    weights.upload(s.packed);
    const Binding w{s.l, weights.ptr, weights.ptr + s.l.scale_offset};
    Buffer<float> input(s.x.size()), joined(28 * 2 * width), output(28 * width);
    Buffer<int8_t> values(28 * 2 * width);
    Buffer<float> scales(28 * 2 * width / 32);
    const Activations x{values.ptr, scales.ptr};
    input.upload(s.x);
    Buffer<float> affine(5 * width);
    std::vector<float> gamma(5 * width);
    for (unsigned i = 0; i < gamma.size(); ++i)
        gamma[i] = 0.5f + (i % 103) * 0.01f;
    affine.upload(gamma);
    for (unsigned n = 1; n <= 7; ++n) {
        std::vector<float> pairs(n * 8 * width);
        for (unsigned r = 0; r < 4 * n; ++r) {
            auto *dst = pairs.data() + r * 2 * width;
            std::copy_n(s.x.data() + r / 4 * width, width, dst);
            std::copy_n(s.x.data() + (n + r) * width, width, dst + width);
        }
        joined.upload(pairs);
        check(project_quantized(w, joined.ptr, x, output.ptr, n * 4, nullptr));
        const auto expected = output.read(n * 4 * width);
        check(hipMemset(output.ptr, 0xff, expected.size() * sizeof(float)));
        check(draft_eh(w, input.ptr, x, n, output.ptr, nullptr));
        const auto actual = output.read(expected.size());
        if (std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)))
            throw std::runtime_error("draft EH mismatch for tokens=" + std::to_string(n));

        constexpr float eps = 1e-6f;
        auto *residual = input.ptr + n * width;
        check(rms_norm({width, 1, eps}, n, input.ptr, affine.ptr, joined.ptr, nullptr));
        check(rms_norm({4 * width, 1, eps}, n, residual, affine.ptr + width,
                       joined.ptr + n * width, nullptr));
        check(draft_eh(w, joined.ptr, x, n, output.ptr, nullptr));
        const auto reference = output.read(expected.size());
        const auto q = values.read(n * 5 * width);
        const auto d = scales.read(n * 5 * width / 32);
        check(hipMemset(output.ptr, 0xff, expected.size() * sizeof(float)));
        check(hipMemset(x.values, 0xff, q.size()));
        check(hipMemset(x.scales, 0xff, d.size() * sizeof(float)));
        check(draft_eh_norm(w, input.ptr, residual, affine.ptr, affine.ptr + width, eps,
                            x, n, output.ptr, nullptr));
        if (q != values.read(q.size()) ||
            std::memcmp(d.data(), scales.read(d.size()).data(), d.size() * sizeof(float)) ||
            std::memcmp(reference.data(), output.read(reference.size()).data(),
                        reference.size() * sizeof(float)))
            throw std::runtime_error("draft EH normalization mismatch for tokens=" + std::to_string(n));
    }
}

// Compare the short-context vectorized value loads with the one-row path.
// Cross wave boundaries and the sixteen-position unroll with a partial tail.
// Alternate standalone and fused transfers on the same mailbox across
// sequence wrap. No stream drain between rounds, as in a captured graph.
void check_tp_norm(unsigned tokens) {
    constexpr Groups shape{2048, 4, 1e-6f};
    const unsigned words = tokens * shape.width, full = words * 4;
    constexpr unsigned start = UINT32_MAX - 4, rounds = 8;
    engine::Streams streams;
    core::Pair pair(Link::p2p, words, streams.array(), words);
    struct Data {
        Buffer<float> input, state, norm, weight, injection, scales;
        Buffer<int8_t> values;
        Data(unsigned n, unsigned words)
            : input(words * rounds), state(2 * n), norm(2 * n), weight(8192),
              injection(n / 2048), scales(2 * n / 32), values(2 * n) {}
    };
    std::unique_ptr<Data> card[2];
    auto samples = [](unsigned n, unsigned seed) {
        std::vector<float> v(n);
        for (auto &x : v) {
            seed = seed * 1664525u + 1013904223u;
            x = (int(seed >> 16) - 32768) * 0.00003f;
        }
        return v;
    };
    for (unsigned r : {0u, 1u}) {
        check(hipSetDevice(r));
        auto &d = card[r] = std::make_unique<Data>(full, words);
        d->input.upload(samples(words * rounds, 17 + r));
        d->weight.upload(samples(8192, 18));
        d->injection.upload(samples(tokens * 4, 19));
        d->state.upload(std::vector<float>(2 * full));
        core::DecodeHeader header{};
        header.sequence = start;
        std::fill_n(header.extra_sequence, 7, header.sequence);
        for (auto &row : header.reader_sequence)
            std::fill(std::begin(row), std::end(row), header.sequence);
        check(hipMemcpy(pair.decode_port(r).local, &header, sizeof(header), hipMemcpyHostToDevice));
    }
    for (unsigned j = 0; j < rounds; ++j) {
        for (unsigned r : {0u, 1u}) {
            check(hipSetDevice(r));
            auto &d = *card[r];
            const auto stream = streams.get(r);
            auto *partial = pair.partial(r);
            auto load_partial = [&] {
                check(hipMemcpyAsync(partial, d.input.ptr + j * words, words * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream));
            };
            load_partial();
            const core::DecodeNorm norm{d.injection.ptr, d.weight.ptr, d.state.ptr, d.norm.ptr,
                                        d.values.ptr, d.scales.ptr, shape.epsilon};
            // Reverse the order every other round so consecutive fused calls
            // must advance their own sequences, including across wrap.
            if (j % 2 == 0)
                check(core::decode_sum_norm(r, pair.decode_port(r), partial, tokens, norm, stream));
            pair.submit_decode(r, words);
            for (unsigned t = 0; t < tokens; ++t) {
                const unsigned i = full + t * shape.channels();
                check(residual::inject_rms_norm_grouped(
                    shape, 1, d.injection.ptr + 4 * t, partial + t * shape.width, d.state.ptr + i,
                    d.weight.ptr, d.norm.ptr + i, {d.values.ptr + i, d.scales.ptr + i / 32}, stream));
            }
            if (j % 2) {
                load_partial();
                check(core::decode_sum_norm(r, pair.decode_port(r), partial, tokens, norm, stream));
            }
        }
    }
    streams.synchronize();
    pair.check_decode();
    auto compare = [](auto &buffer, unsigned n) {
        const auto v = buffer.read(2 * n);
        if (std::memcmp(v.data(), v.data() + n, n * sizeof(v[0])))
            throw std::runtime_error("TP2 fused normalization mismatch");
    };
    for (unsigned r : {0u, 1u}) {
        check(hipSetDevice(r));
        core::DecodeHeader header{};
        check(hipMemcpy(&header, pair.decode_port(r).local, sizeof(header), hipMemcpyDeviceToHost));
        for (unsigned t = 0; t < tokens; ++t) {
            const unsigned seq = t ? header.extra_sequence[t - 1] : header.sequence;
            if (seq != start + 2 * rounds)
                throw std::runtime_error("TP2 sequence mismatch after wrap");
            for (auto reader : header.reader_sequence[t])
                if (reader != seq)
                    throw std::runtime_error("TP2 reader sequence mismatch");
        }
        compare(card[r]->state, full);
        compare(card[r]->norm, full);
        compare(card[r]->values, full);
        compare(card[r]->scales, full / 32);
        card[r].reset();
    }
}

void check_short_flash() {
    constexpr unsigned capacity = 511, dim = 256, heads = 8, width = heads * dim;
    const attention::Options options{{64, 1000000.f, 1e-6f}};
    Buffer<float> norm(dim), q(2 * capacity * width), kv(2 * capacity * dim);
    norm.upload(std::vector<float>(dim, 1.f));
    unsigned seed = 37;
    auto init = [&](auto &buf, unsigned size) {
        std::vector<float> values(size);
        for (auto &v : values) {
            seed = seed * 1664525u + 1013904223u;
            v = (int(seed >> 16) - 32768) * 0.00003f;
        }
        buf.upload(values);
    };
    init(q, 2 * capacity * width);
    init(kv, 2 * capacity * dim);
    Buffer<int8_t> data(2 * capacity * dim), queries(8 * width);
    Buffer<uint16_t> scales(2 * capacity * dim / 32), qs(8 * width / 32);
    const attention::Cache cache{capacity, capacity, {heads, 1, dim},
        {data.ptr, scales.ptr}, {data.ptr + capacity * dim, scales.ptr + capacity * dim / 32}};
    Buffer<float> output(8 * width);
    Buffer<unsigned> positions(capacity);
    std::vector<unsigned> ids(capacity);
    for (unsigned i = 0; i < capacity; ++i)
        ids[i] = i;
    positions.upload(ids);
    Buffer<int8_t> ref_values(8 * width), fused_values(8 * width);
    Buffer<float> ref_scales(8 * width / 32), fused_scales(8 * width / 32);
    auto append = [&](unsigned pos, unsigned n, float *dst, bool dynamic = false, Activations x = {}) {
        attention::Input input{q.ptr + 2 * pos * width, kv.ptr + pos * dim,
                               kv.ptr + (capacity + pos) * dim, norm.ptr, norm.ptr};
        check(attention::append(options, cache, {}, dynamic ? 0 : pos, n,
                                attention::QueryLayout::sigmoid_gate, input, {queries.ptr, qs.ptr},
                                dst, nullptr, x, dynamic ? positions.ptr + pos : nullptr));
    };
    for (unsigned pos = 0; pos < capacity;) {
        const unsigned n = std::min(8u, capacity - pos);
        for (unsigned t = 0; t < n; ++t)
            append(pos + t, 1, output.ptr + t * width);
        const auto expected = output.read(n * width);
        check(hipMemset(output.ptr, 0xff, n * width * sizeof(float)));
        append(pos, n, output.ptr);
        const auto actual = output.read(n * width);
        if (std::memcmp(expected.data(), actual.data(), n * width * sizeof(float)))
            throw std::runtime_error("short Flash differs at position " + std::to_string(pos));
        check(hipMemset(output.ptr, 0xff, n * width * sizeof(float)));
        for (unsigned t = 0; t < n; ++t)
            append(pos + t, 1, output.ptr + t * width, true);
        const auto decoded = output.read(n * width);
        if (std::memcmp(expected.data(), decoded.data(), n * width * sizeof(float)))
            throw std::runtime_error("device-position Flash differs at position " + std::to_string(pos));
        check(quantize(output.ptr, {ref_values.ptr, ref_scales.ptr}, n, width, nullptr));
        auto compare = [&](unsigned rows, bool dynamic) {
            check(hipMemset(fused_values.ptr, 0xff, rows * width));
            check(hipMemset(fused_scales.ptr, 0xff, rows * width / 32 * sizeof(float)));
            append(pos, rows, output.ptr, dynamic, {fused_values.ptr, fused_scales.ptr});
            if (ref_values.read(rows * width) != fused_values.read(rows * width) ||
                ref_scales.read(rows * width / 32) != fused_scales.read(rows * width / 32))
                throw std::runtime_error("short Flash quantization differs at " + std::to_string(pos));
        };
        compare(1, false);
        compare(1, true);
        compare(n, true);
        pos += n;
    }
}

void check_draft_kv() {
    constexpr unsigned capacity = 2304, width = 2048, kv = 256, size = capacity * kv;
    Sample projection(Type::q8, 4096, width, 7, RowPolicy::automatic);
    Buffer<char> weights(projection.packed.size()), scratch(4 << 20);
    weights.upload(projection.packed);
    auto matrix = [&](unsigned rows) {
        return Binding{layout(Type::q8, width, rows, RowPolicy::automatic), weights.ptr,
                       weights.ptr + projection.l.scale_offset};
    };
    const auto query = matrix(4096), key = matrix(kv), out = matrix(width);
    auto value = key;
    value.payload += kv * key.layout.payload_stride;
    value.scales += kv * key.layout.scale_stride;
    Buffer<float> norm(kv), input(7 * width), output(7 * width), index_data(512 * width);
    norm.upload(std::vector<float>(kv, 1.f));
    input.upload(projection.x);
    Buffer<int8_t> x(7 * width);
    Buffer<float> factors(7 * width / 32);
    const Activations ready{x.ptr, factors.ptr};
    check(quantize(input.ptr, ready, 7, width, nullptr));
    std::vector<float> fp(512 * width);
    for (unsigned i = 0; i < fp.size(); ++i)
        fp[i] = (int((i * 73u) % 101) - 50) * 0.0001f;
    index_data.upload(fp);
    auto index_matrix = [&](unsigned rows) {
        return Binding{layout(Type::f32, width, rows, RowPolicy::automatic),
                       reinterpret_cast<char *>(index_data.ptr), nullptr};
    };
    const engine::GqaWeights gqa{&query, &key, &value, &out, norm.ptr, norm.ptr};
    const qsa::Weights index{index_matrix(512), index_matrix(128), norm.ptr, norm.ptr};
    const attention::Options opts{{64, 1000000.f, 1e-6f}};
    constexpr unsigned history = capacity * 128 + capacity / 4 * 128;
    Buffer<int8_t> data(2 * size);
    Buffer<uint16_t> scales(2 * size / 32), keys(history);
    for (bool blocked : {false, true}) {
        attention::Cache cache{capacity, capacity, {8, 1, kv, 0, blocked, blocked},
                               {data.ptr, scales.ptr}, {data.ptr + size, scales.ptr + size / 32}};
        engine::QsaIndex qsa{{4, 128, 4, 2048, opts.rotation, true, false, blocked},
                             {keys.ptr, keys.ptr + capacity * 128}, index};
        auto run = [&](bool fill) {
            check(hipMemset(data.ptr, 0, 2 * size));
            check(hipMemset(scales.ptr, 0, 2 * size / 32 * sizeof(uint16_t)));
            check(hipMemset(keys.ptr, 0, history * sizeof(uint16_t)));
            unsigned pos = 2047;
            for (unsigned n : {7u, 1u, 1u, 3u}) {
                const engine::Linear batch{0, nullptr, n};
                const engine::Scratch tmp{scratch.ptr, 4 << 20};
                if (fill)
                    engine::fill_qsa(batch, tmp, opts, gqa, cache, qsa, pos, input.ptr, ready);
                else
                    engine::run_qsa(batch, tmp, opts, attention::QueryLayout::sigmoid_gate,
                                    gqa, cache, qsa, pos, input.ptr, {}, output.ptr, nullptr, false);
                pos += n;
            }
            return std::tuple{data.read(2 * size), scales.read(2 * size / 32), keys.read(history)};
        };
        const auto reference = run(false);
        if (run(true) != reference)
            throw std::runtime_error("draft KV or QSA index differs from full attention");
    }
}

void check_verify_shared(Type type) {
    constexpr unsigned k = 2048, rows = 6144;
    Sample s(type, rows, k, 8, RowPolicy::automatic);
    for (size_t i = 0; i < s.scales.size(); ++i)
        s.scales[i] *= 0.0031f * (1 + i % 17);
    Buffer<char> data(s.packed.size());
    Buffer<float> scales(s.scales.size()), output(8 * rows);
    Buffer<int8_t> values(s.bytes.size());
    data.upload(s.packed);
    scales.upload(s.scales);
    values.upload(s.bytes);
    const Activations x{values.ptr, scales.ptr};
    auto slice = [&](unsigned start, unsigned count) {
        auto l = s.l;
        l.rows = count;
        return Binding{l, data.ptr + start * l.payload_stride,
                       data.ptr + l.scale_offset + start * l.scale_stride};
    };
    const auto a = slice(0, 4096), b = slice(4096, 2048);
    const auto c = slice(4096, 1536), d = slice(5632, 512);
    for (unsigned n = 2; n <= 8; ++n) {
        auto compare = [&](std::initializer_list<MatmulTarget> targets) {
            for (auto [w, dst] : targets)
                for (unsigned i = 0; i < n; ++i)
                    check(matmul(*w, {x.values + i * k, x.scales + i * (k / 32)},
                                 dst + i * w->layout.rows, 1, nullptr));
            const auto expected = output.read(n * rows);
            check(hipMemset(output.ptr, 0xff, n * rows * sizeof(float)));
            check(verify_shared(targets, x, n, nullptr));
            const auto actual = output.read(n * rows);
            if (std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)))
                throw std::runtime_error("shared verification projections differ from single-row GEMV");
        };
        compare({{&a, output.ptr}, {&b, output.ptr + 4096 * n}});
        if (type == Type::q8)
            compare({{&a, output.ptr}, {&c, output.ptr + 4096 * n}, {&d, output.ptr + 5632 * n}});
    }
}

void check_verify_q8(unsigned rows) {
    constexpr unsigned k = 2048;
    Sample s(Type::q8, rows, k, 8, RowPolicy::automatic);
    // Non-binary scales expose changes to the single-token FMA order.
    for (size_t i = 0; i < s.scales.size(); ++i)
        s.scales[i] *= 0.0031f * (1 + i % 17);
    Buffer<char> data(s.packed.size());
    Buffer<float> scales(s.scales.size()), output(8 * rows);
    Buffer<int8_t> values(s.bytes.size());
    data.upload(s.packed);
    scales.upload(s.scales);
    values.upload(s.bytes);
    const Binding w{s.l, data.ptr, data.ptr + s.l.scale_offset};
    const Activations a{values.ptr, scales.ptr}, b{values.ptr + k, scales.ptr + k / 32};
    auto run = [&](bool pair) {
        if (pair)
            check(verify_q8(w, a, 2, output.ptr, nullptr));
        else {
            check(matmul(w, a, output.ptr, 1, nullptr));
            check(matmul(w, b, output.ptr + rows, 1, nullptr));
        }
    };
    run(false);
    const auto ref = output.read(2 * rows);
    check(hipMemset(output.ptr, 0xff, 2 * rows * sizeof(float)));
    run(true);
    const auto got = output.read(2 * rows);
    if (std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)))
        throw std::runtime_error("paired Q8 differs from single-row GEMV");
    for (unsigned n = 3; n <= 8; ++n) {
        for (unsigned i = 0; i < n; ++i)
            check(matmul(w, {a.values + i * k, a.scales + i * (k / 32)},
                         output.ptr + i * rows, 1, nullptr));
        const auto expected = output.read(n * rows);
        check(hipMemset(output.ptr, 0xff, n * rows * sizeof(float)));
        check(verify_q8(w, a, n, output.ptr, nullptr));
        const auto actual = output.read(n * rows);
        if (std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)))
            throw std::runtime_error("multi-row Q8 differs from single-row GEMV");
    }
    if (rows == 124160) {
        const MatmulTarget head{&w, output.ptr};
        check(hipMemset(output.ptr, 0xff, rows * sizeof(float)));
        check(matmul_shared(a, &head, 1, nullptr));
        const auto draft = output.read(rows);
        if (std::memcmp(draft.data(), ref.data(), rows * sizeof(float)))
            throw std::runtime_error("draft Q8 head differs from single-row GEMV");
        Buffer<unsigned> table(draft_table_words(w)), workspace(256 + rows / 32);
        check(build_draft_table(w, table.ptr, nullptr));
        check(draft_shortlist(w, table.ptr, a, output.ptr, workspace.ptr, nullptr));
        const auto screened = output.read(rows);
        for (unsigned group = 0; group < rows / 32; ++group) {
            unsigned kept = 0;
            for (unsigned row = group; row < rows; row += rows / 32) {
                if (screened[row] == -FLT_MAX)
                    continue;
                if (std::memcmp(&screened[row], &draft[row], sizeof(float)))
                    throw std::runtime_error("shortlist Q8 score mismatch");
                ++kept;
            }
            if (kept != 1)
                throw std::runtime_error("shortlist group size mismatch");
        }
        // Independently score interleaved rows from the original Q8_0 blocks,
        // including negative block scales and the upper half of each wave.
        for (unsigned group = 0; group < 16; ++group) {
            float best = -FLT_MAX;
            unsigned winner = group;
            for (unsigned row = group; row < rows; row += rows / 32) {
                float score = 0, norm = 0;
                for (unsigned b = 0; b < k / 32; ++b) {
                    const auto *raw = s.raw.data() + (row * (k / 32) + b) * 34;
                    const float scale = uint8_t(raw[1]) == 0xb8 ? -0.5f : 0.25f;
                    int dot = 0;
                    for (unsigned j = 0; j < 32; ++j) {
                        const float weight = int8_t(raw[2 + j]) * scale;
                        const int v = int(std::round(s.bytes[b * 32 + j] * (7.f / 127.f)));
                        dot += weight < 0 ? -v : v;
                        norm += std::abs(weight);
                    }
                    score = std::fma(float(dot), s.scales[b], score);
                }
                if (score * norm > best) {
                    best = score * norm;
                    winner = row;
                }
            }
            if (screened[winner] == -FLT_MAX)
                throw std::runtime_error("shortlist sign score mismatch");
        }
        // A zero vector ties every row. Each group must keep its lowest ID.
        check(hipMemset(values.ptr, 0, k));
        check(draft_shortlist(w, table.ptr, a, output.ptr, workspace.ptr, nullptr));
        const auto tied = output.read(rows);
        for (unsigned row = 0; row < rows; ++row)
            if (tied[row] != (row < rows / 32 ? 0.f : -FLT_MAX))
                throw std::runtime_error("shortlist tie mismatch");
        values.upload(s.bytes);

        // The compact candidate path must quantize exactly like quantize()
        // and reduce the same shortlisted exact scores without a full array.
        std::vector<float> raw(s.x.begin(), s.x.begin() + k);
        Buffer<float> input(k);
        input.upload(raw);
        Buffer<int8_t> qvalues(k), ref_values(k);
        Buffer<float> qscales(k / 32), ref_scales(k / 32);
        const Activations quantized{qvalues.ptr, qscales.ptr};
        const Activations reference{ref_values.ptr, ref_scales.ptr};
        constexpr unsigned first = 1024;
        Buffer<GreedyCandidate> candidate(1);
        Buffer<unsigned> compact_workspace(draft_shortlist_workspace_words(w));
        check(draft_shortlist_candidate(w, table.ptr, input.ptr, quantized, first,
                                        candidate.ptr, compact_workspace.ptr, nullptr));
        check(quantize(input.ptr, reference, 1, k, nullptr));
        if (qvalues.read(k) != ref_values.read(k) ||
            std::memcmp(qscales.read(k / 32).data(), ref_scales.read(k / 32).data(),
                        (k / 32) * sizeof(float)))
            throw std::runtime_error("compact shortlist quantization mismatch");
        check(draft_shortlist(w, table.ptr, reference, output.ptr, workspace.ptr, nullptr));
        const auto exact = output.read(rows);
        float best = -INFINITY;
        unsigned best_row = UINT32_MAX;
        bool bad = false;
        for (unsigned row = 0; row < rows; ++row) {
            const float score = exact[row];
            bad |= !std::isfinite(score);
            if (score > best || (score == best && row < best_row)) {
                best = score;
                best_row = row;
            }
        }
        const auto got = candidate.read(1)[0];
        if (got.nonfinite != unsigned(bad) || got.index != first + best_row ||
            std::memcmp(&got.value, &best, sizeof(float)))
            throw std::runtime_error("compact shortlist candidate mismatch");
        // All-zero input ties at every level: lowest token in the shard wins.
        std::vector<float> zeros(k, 0.f);
        input.upload(zeros);
        check(draft_shortlist_candidate(w, table.ptr, input.ptr, quantized, 777,
                                        candidate.ptr, compact_workspace.ptr, nullptr));
        const auto zero = candidate.read(1)[0];
        if (zero.index != 777 || zero.value != 0.f || zero.nonfinite)
            throw std::runtime_error("compact shortlist zero tie mismatch");
    }
    std::array<std::array<double, rounds>, 2> us{};
    for (unsigned r = 0; r < rounds; ++r) {
        for (unsigned j : {0u, 1u}) {
            const unsigned mode = j ^ (r & 1);
            for (unsigned i = 0; i < 5; ++i)
                run(mode);
            check(hipStreamSynchronize(nullptr));
            const auto start = std::chrono::steady_clock::now();
            for (unsigned i = 0; i < launches; ++i)
                run(mode);
            check(hipStreamSynchronize(nullptr));
            us[mode][r] = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count() / launches;
        }
    }
    for (auto &samples : us)
        std::ranges::sort(samples);
    std::cout << "Q8 rows=" << rows << " serial_us=" << us[0][rounds / 2]
              << " paired_us=" << us[1][rounds / 2] << '\n';
}
} // namespace

int main(int argc, char **argv) {
    try {
        check_dispatch();
        check_tile<Type::iq4, 2>();
        check_tile<Type::iq4, 4>();
        check_tile<Type::q8, 2>();
        check_tile<Type::q8, 4>();
        if (argc == 1)
            return 0;
        if (argc == 2 && std::string_view(argv[1]) == "--verify-gdn-dot2") {
            for (unsigned n : {1u, 31u, 32u, 65u})
                check_gdn_dot2(n);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-tp-norm") {
            for (unsigned n : {1u, 2u, 5u, 8u})
                check_tp_norm(n);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-hc") {
            for (auto type : {Type::q8, Type::iq4})
                for (unsigned n = 2; n <= 8; ++n) {
                    for (bool inject : {false, true})
                        check_verify_hc(type, n, inject);
                    check_verify_hc(type, n, false, true);
                }
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-flash") {
            check_short_flash();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-draft") {
            check_verify_shared(Type::iq4);
            check_verify_shared(Type::q8);
            check_batch_candidates();
            check_draft_kv();
            check_draft_eh(Type::iq4);
            check_draft_eh(Type::q8);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-q8") {
            for (unsigned rows : {32u, 6144u, 124160u})
                check_verify_q8(rows);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-scalar") {
            core::inspect_devices(0);
            check(hipSetDevice(0));
            check_iq4_prefill();
            return 0;
        }
        if (argc != 2 || std::string_view(argv[1]) != "--mi50")
            throw std::invalid_argument("expected --mi50, --verify-q8, --verify-scalar or --verify-hc");
        core::inspect_devices(0);
        for (int id : {0, 1}) {
            check(hipSetDevice(id));
            for (unsigned rows : {4096u, 6144u})
                for (unsigned tokens : {2048u, 4096u})
                    check_q8_prefill(rows, tokens);
            check_iq4_prefill();
            for (auto type : {Type::iq4, Type::q8}) {
                for (unsigned n : {1u, 2u, 5u})
                    bench(id, type, 131, 2080, n);
                for (unsigned n : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u}) {
                    bench(id, type, 256, 2048, n);
                    bench(id, type, 2048, 256, n);
                    bench(id, type, 2048, 2048, n);
                    if (type == Type::q8)
                        bench(id, type, 8192, 256, n);
                }
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
