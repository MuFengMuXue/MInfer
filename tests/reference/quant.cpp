#include "kernels/quant/dot.hip.hpp"
#include "weights/gguf.hpp"
#include "weights/loader.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {
using namespace minfer;
using namespace minfer::model;
using namespace minfer::quant;

void require(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}

// Independent scalar GGML interpretation, without permute or device LUT words.
constexpr int8_t codebook[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

template <Type T> void check_block(const char *original, const char *payload, const char *scale) {
    using Traits = QuantTraits<T>;
    typename Traits::Packed raw;
    std::memcpy(&raw, payload, sizeof(raw));
    const auto decoded = Traits::unpack(raw);
    const auto *values = reinterpret_cast<const uint8_t *>(original + 2);
    if (std::memcmp(original, scale, 2) || std::memcmp(values, payload, sizeof(raw)))
        throw std::runtime_error("scale or payload mismatch");

    std::array<int8_t, 32> x;
    int expected = 0;
    for (unsigned k = 0; k < 32; ++k) {
        int8_t ref;
        if constexpr (T == Type::iq4)
            ref = codebook[(values[k % 16] >> ((k / 16) * 4)) & 15];
        else
            ref = int8_t(values[k]);
        const auto actual = int8_t(decoded.words[k / 4] >> (8 * (k % 4)));
        if (actual != ref)
            throw std::runtime_error("unpacked value mismatch");
        x[k] = int8_t(k * 37 + 128);
        expected += ref * x[k];
    }
    const int dot = dot32(decoded, std::bit_cast<Int8Block>(x));
    uint16_t d;
    std::memcpy(&d, scale, sizeof(d));
    if (dot != expected || fp16(d) * dot != float(std::bit_cast<_Float16>(d)) * expected)
        throw std::runtime_error("dot product mismatch");
}

void layouts() {
    for (auto type : {Type::q8, Type::iq4}) {
        const unsigned k = type == Type::q8 ? 128 : 256;
        auto compact = layout(type, k, 3, RowPolicy::compact);
        auto padded = layout(type, k, 3, RowPolicy::padded);
        require(compact.payload_stride == 128 && padded.payload_stride == 144, "128 byte bump");
        require(padded.scale_stride == k / 16 && padded.scale_offset == 432, "scale plane");
        require(padded.allocation_bytes % 16 == 0, "tensor alignment");
        require(layout(type, k, 3, RowPolicy::automatic).payload_stride == 128, "short rows");
        require(layout(type, k * 4, 3, RowPolicy::automatic).payload_stride == 528, "wide rows");
        require(layout(type, k + 32, 1, RowPolicy::padded).payload_stride ==
                    128 + format(type).bytes - 2,
                "unaliasable stride");
    }
    for (auto type : {Type::iq4_xs, Type::q4_1, Type::f16, Type::bf16, Type::f32}) {
        const auto f = format(type);
        auto l = layout(type, 256, 1, RowPolicy::compact);
        std::vector<char> src(256 / f.block * f.bytes), p(l.payload_stride), d(l.scale_stride);
        for (unsigned i = 0; i < src.size(); ++i)
            src[i] = char(i * 31);
        Planes target{p, d};
        repack(f, src, target);
        require(target.payload.empty() && target.scales.empty(), "record size");
        if (type == Type::iq4_xs)
            require(l.row_bytes() == 136 && l.scale_stride == 8 && l.scale == Scale::fp16_sub6 &&
                        l.lut == Codebook::iq4nl,
                    "IQ4_XS hierarchy");
        if (type == Type::q4_1)
            require(l.scale_stride == 32 && l.scale == Scale::fp16_min, "affine slot");
        for (size_t i = 0; i < 256 / f.block; ++i) {
            const char *record = src.data() + i * f.bytes;
            if (f.metadata)
                require(std::memcmp(record, d.data() + i * f.metadata, f.metadata) == 0,
                        "raw scale record");
            const unsigned n = f.bytes - f.metadata;
            require(std::memcmp(record + f.metadata, p.data() + i * n, n) == 0, "raw payload");
        }
    }
    std::array<char, 34> block{};
    std::array<char, 32> payload{};
    std::array<char, 2> scales{};
    for (unsigned n : {33u, 34u}) {
        Planes dst{std::span(payload).first(n == 33 ? 32 : 31), scales};
        try {
            repack(format(Type::q8), std::span(block).first(n), dst);
            throw std::runtime_error("short block or plane accepted");
        } catch (const std::invalid_argument &) {
        }
    }
    bool rejected = false;
    try {
        layout(Type::iq4, 2048, UINT64_MAX, RowPolicy::padded);
    } catch (const std::overflow_error &) {
        rejected = true;
    }
    require(rejected, "overflow accepted");
}

void slices() {
    // Cross the gap between two K ranges and between two row ranges in one chunk.
    for (auto type : {Type::iq4, Type::q8}) {
        const auto f = format(type);
        std::string raw(16 * 32 * f.bytes, 0);
        for (unsigned block = 0; block < 16 * 32; ++block) {
            auto *p = raw.data() + block * f.bytes;
            p[0] = char(block);
            p[1] = char(0x38 + block / 256);
            for (unsigned j = 2; j < f.bytes; ++j)
                p[j] = char(block + j * 17);
        }
        std::istringstream file(raw);
        for (auto axis : {Placement::rows, Placement::columns}) {
            Weight w{{"test", {1024, 16}, type}, {}};
            w.split.placement = axis;
            unsigned group = axis == Placement::rows ? 4 : 256;
            for (unsigned r : {0u, 1u})
                w.split.ranges[r] = {{r * group, group}, {(r + 2) * group, group}};
            for (unsigned r : {0u, 1u}) {
                const auto l = w.local_layout(r, RowPolicy::padded);
                std::vector<char> p(l.payload_stride * 3, -1), d(l.scale_stride * 3);
                read_rows(file, w, r, 3, 3, p, d, RowPolicy::padded);
                for (unsigned i = 0; i < 3; ++i) {
                    const auto src_row =
                        axis == Placement::columns ? 3 + i : 3 + i + (r + (3 + i) / 4) * 4;
                    for (unsigned j = 0; j < l.k / 32; ++j) {
                        const auto k = axis == Placement::rows ? j : j + (r + j / 8) * 8;
                        const char *original = raw.data() + (src_row * 32 + k) * f.bytes;
                        const char *payload = p.data() + i * l.payload_stride + j * (f.bytes - 2);
                        const char *scale = d.data() + i * l.scale_stride + 2 * j;
                        if (type == Type::iq4)
                            check_block<Type::iq4>(original, payload, scale);
                        else
                            check_block<Type::q8>(original, payload, scale);
                    }
                    for (auto j = l.payload_bytes; j < l.payload_stride; ++j)
                        require(p[i * l.payload_stride + j] == 0, "nonzero padding");
                }
            }
        }
    }
}

void real_weights(const char *path, bool full) {
    auto shard = parse_gguf(path, 0);
    std::ifstream input(path, std::ios::binary), reference(path, std::ios::binary);
    size_t iq4 = 0, q8 = 0, blocks = 0;
    uint64_t verified = 0;
    std::chrono::duration<double> elapsed{};
    for (const auto &t : shard.tensors) {
        if (t.type != Type::iq4 && t.type != Type::q8)
            continue;
        if (t.type == Type::iq4)
            ++iq4;
        else
            ++q8;
        const auto f = format(t.type);
        const Weight w{t, {}};
        const auto l = w.local_layout(0, RowPolicy::automatic);
        const auto row = t.bytes() / t.rows();
        const uint64_t chunk = std::max<uint64_t>(1, (4 << 20) / row);
        auto check = [&](uint64_t start, uint64_t count) {
            std::vector<char> p(count * l.payload_stride, -1), d(count * l.scale_stride),
                raw(count * row);
            reference.seekg(t.offset + start * row);
            require(bool(reference.read(raw.data(), raw.size())), t.name + " short reference read");
            const auto begin = std::chrono::steady_clock::now();
            read_rows(input, w, 0, start, count, p, d);
            elapsed += std::chrono::steady_clock::now() - begin;
            for (size_t i = 0; i < count; ++i) {
                for (size_t j = 0; j < l.k / 32; ++j) {
                    const auto *src = raw.data() + i * row + j * f.bytes;
                    const auto *v = p.data() + i * l.payload_stride + j * (f.bytes - 2);
                    const auto *s = d.data() + i * l.scale_stride + j * 2;
                    if (t.type == Type::iq4)
                        check_block<Type::iq4>(src, v, s);
                    else
                        check_block<Type::q8>(src, v, s);
                    ++blocks;
                }
            }
            verified += raw.size();
        };
        if (full) {
            for (uint64_t i = 0; i < l.rows; i += chunk)
                check(i, std::min(chunk, l.rows - i));
        } else {
            check(0, 1);
            if (l.rows > 2)
                check(l.rows / 2, 1);
            if (l.rows > 1)
                check(l.rows - 1, 1);
        }
    }
    require(iq4 && q8, "mixed IQ4_NL/Q8_0 sample required");
    std::cout << "IQ4_NL=" << iq4 << " Q8_0=" << q8 << " blocks=" << blocks << " bytes=" << verified
              << " read+repack_s=" << elapsed.count() << "\n";
}
} // namespace

int main(int argc, char **argv) {
    try {
        layouts();
        slices();
        if (argc >= 2)
            real_weights(argv[1], argc == 3 && std::string_view(argv[2]) == "--full");
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
