#pragma once

#include <hip/hip_runtime.h>
#include "kernels/gemm/matmul.hpp"
#include "kernels/gemm/tile.hip.hpp"

namespace minfer::quant {
namespace {
struct Matrix {
    const char *payload;
    const uint16_t *scales;
    unsigned rows, blocks;
    size_t stride;

    template <class Packed> __device__ Packed load(unsigned row, unsigned block) const {
        return reinterpret_cast<const Packed *>(payload + row * stride)[block];
    }
};

template <int Width> __device__ float reduce(float sum) {
#pragma unroll
    for (int offset = Width / 2; offset; offset /= 2)
        sum += __shfl_down(sum, offset, Width);
    return sum;
}

template <Type T, unsigned Width> __device__ void multiply_vector(Matrix w, Activations x, float *output) {
    using Traits = QuantTraits<T>;
    const unsigned row = blockIdx.x * (threads / Width) + threadIdx.x / Width;
    const unsigned lane = threadIdx.x % Width;
    if (row >= w.rows)
        return;
    float sum = 0;
    for (unsigned b = lane; b < w.blocks; b += Width) {
        const auto packed = w.load<typename Traits::Packed>(row, b);
        const auto values = Traits::unpack(packed);
        const float scale = fp16(w.scales[size_t(row) * w.blocks + b]) * x.scales[b];
        sum += dot32(values, reinterpret_cast<const Int8Block *>(x.values)[b]) * scale;
    }
    sum = reduce<Width>(sum);
    if (lane == 0)
        output[row] = sum;
}

// Each lane loads a packed 32-value block. Transpose the words in LDS so
// consecutive lanes can read different blocks without a 32-byte bank stride.
template <unsigned Chunk = 1, unsigned Entries = wide_columns * group> struct WidePanel {
    static constexpr unsigned entries = Entries;
    static constexpr unsigned words_per_block = sizeof(Int8Block) / sizeof(uint32_t);
    static_assert(words_per_block % Chunk == 0);
    alignas(16) uint32_t words[words_per_block / Chunk][entries][Chunk];
    float scales[entries];

    __device__ void put(unsigned index, const Int8Block &block, float scale) {
#pragma unroll
        for (unsigned i = 0; i < words_per_block; ++i)
            words[i / Chunk][index][i % Chunk] = block.words[i];
        scales[index] = scale;
    }

    __device__ Int8Block get(unsigned index) const {
        Int8Block block;
#pragma unroll
        for (unsigned i = 0; i < words_per_block; ++i)
            block.words[i] = words[i / Chunk][index][i % Chunk];
        return block;
    }
};
} // namespace
} // namespace minfer::quant
