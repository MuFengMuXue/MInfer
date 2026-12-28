#pragma once

#include "kernels/quant/layout.hpp"

#if defined(__HIPCC__)
#define MINFER_HD __host__ __device__ __forceinline__
#else
#define MINFER_HD inline
#endif

namespace minfer::quant {

struct alignas(16) Int8Block {
    uint32_t words[8];
};
struct alignas(16) Nibbles {
    uint32_t words[4];
};

// The host branch emulates the byte selectors used by the gfx906 instruction.
MINFER_HD uint32_t permute(uint32_t hi, uint32_t lo, uint32_t indices) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, indices);
#else
    const auto table = uint64_t(hi) << 32 | lo;
    uint32_t out = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        const unsigned index = (indices >> shift) & 7;
        out |= uint32_t((table >> (8 * index)) & 255) << shift;
    }
    return out;
#endif
}

MINFER_HD uint32_t iq4_lookup(uint32_t indices) {
    // Four signed bytes per word, in GGML codebook order, least significant byte first.
    constexpr uint32_t lut[] = {0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u};
    const auto select = indices & 0x07070707u;
    const auto low = permute(lut[1], lut[0], select);
    const auto high = permute(lut[3], lut[2], select);
    return permute(high, low, 0x03020100u | ((indices & 0x08080808u) >> 1));
}

template <Type T> struct QuantTraits;

template <> struct QuantTraits<Type::q8> {
    using Packed = Int8Block;
    MINFER_HD static Int8Block unpack(Packed raw) {
        return raw;
    }
};

template <> struct QuantTraits<Type::iq4> {
    using Packed = Nibbles;
    MINFER_HD static Int8Block unpack(Packed raw) {
        Int8Block result;
        // The low nibbles encode K[0..15], the high ones K[16..31].
        for (unsigned i = 0; i < 4; ++i) {
            result.words[i] = iq4_lookup(raw.words[i]);
            result.words[i + 4] = iq4_lookup(raw.words[i] >> 4);
        }
        return result;
    }
};

MINFER_HD float fp16(uint16_t bits) {
    return float(__builtin_bit_cast(_Float16, bits));
}

} // namespace minfer::quant
#undef MINFER_HD
