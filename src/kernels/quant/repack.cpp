#include "kernels/quant/layout.hpp"
#include <cstring>

namespace minfer::quant {

Format format(Type type) {
    switch (type) {
    case Type::f32:
        return {"F32", 1, 4, 0, Scale::none, Codebook::none};
    case Type::f16:
        return {"F16", 1, 2, 0, Scale::none, Codebook::none};
    case Type::bf16:
        return {"BF16", 1, 2, 0, Scale::none, Codebook::none};
    case Type::q8:
        return {"Q8_0", 32, 34, 2, Scale::fp16, Codebook::none};
    case Type::iq4:
        return {"IQ4_NL", 32, 18, 2, Scale::fp16, Codebook::iq4nl};
    case Type::q4_1:
        return {"Q4_1", 32, 20, 4, Scale::fp16_min, Codebook::none};
    case Type::iq4_xs:
        return {"IQ4_XS", 256, 136, 8, Scale::fp16_sub6, Codebook::iq4nl};
    }
    throw std::runtime_error("unsupported GGML type " + std::to_string(uint32_t(type)));
}

QuantLayout layout(Type type, uint64_t k, uint64_t rows, RowPolicy policy) {
    const auto f = format(type);
    if (!k || !rows || k % f.block)
        throw std::invalid_argument("invalid local quantization dimensions");
    const auto blocks = k / f.block;
    if (blocks > (UINT64_MAX - 16) / f.bytes)
        throw std::overflow_error("weight row too large");
    const auto payload = blocks * (f.bytes - f.metadata);
    const auto metadata = blocks * f.metadata;
    // Expert banks flatten several 2048-row matrices into one allocation.
    const bool short_q8 = type == Type::q8 && k == 256 && rows % 2048 == 0;
    const bool pad = policy == RowPolicy::padded ||
                     (policy == RowPolicy::automatic && (payload >= 512 || short_q8));
    const auto stride = payload + (pad && f.metadata && payload % 128 == 0 ? 16 : 0);
    if (rows > (UINT64_MAX - 15) / (stride + metadata))
        throw std::overflow_error("weight allocation too large");
    // The next tensor must start on a uint4 boundary even for odd row counts.
    const auto total = rows * (stride + metadata);
    return {type,          f.scale,
            f.lut,         k,
            rows,          payload,
            stride,        metadata,
            rows * stride, (total + 15) & ~uint64_t(15)};
}

namespace {
template <unsigned Payload, unsigned Metadata>
void split(const Format &f, const char *src, size_t count, Planes &dst) {
    if (f.metadata != Metadata || f.bytes != Payload + Metadata)
        throw std::invalid_argument("inconsistent quantization record");
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(dst.scales.data() + i * Metadata, src, Metadata);
        std::memcpy(dst.payload.data() + i * Payload, src + Metadata, Payload);
        src += Metadata + Payload;
    }
}
} // namespace

void repack(const Format &f, std::span<const char> blocks, Planes &dst) {
    if (!f.bytes || f.metadata >= f.bytes)
        throw std::invalid_argument("invalid quantization record");
    if (blocks.empty())
        return;
    const auto n = blocks.size() / f.bytes;
    const auto values = n * (f.bytes - f.metadata);
    const auto scales = n * f.metadata;
    if (blocks.size() % f.bytes || values > dst.payload.size() || scales > dst.scales.size())
        throw std::invalid_argument("invalid packed block or plane size");

    switch (f.scale) {
    case Scale::none:
        if (f.metadata)
            throw std::invalid_argument("unexpected floating point metadata");
        std::memcpy(dst.payload.data(), blocks.data(), values);
        break;
    case Scale::fp16:
        if (f.lut == Codebook::iq4nl)
            split<16, 2>(f, blocks.data(), n, dst);
        else
            split<32, 2>(f, blocks.data(), n, dst);
        break;
    case Scale::fp16_min:
        split<16, 4>(f, blocks.data(), n, dst);
        break;
    case Scale::fp16_sub6:
        split<128, 8>(f, blocks.data(), n, dst);
        break;
    }
    dst.payload = dst.payload.subspan(values);
    dst.scales = dst.scales.subspan(scales);
}

void finish_row(const QuantLayout &layout, Planes &dst) {
    const auto padding = layout.payload_stride - layout.payload_bytes;
    if (padding) {
        if (padding > dst.payload.size())
            throw std::invalid_argument("missing row padding");
        std::memset(dst.payload.data(), 0, padding);
        dst.payload = dst.payload.subspan(padding);
    }
}
} // namespace minfer::quant
