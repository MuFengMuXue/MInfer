#include "kernels/embedding/embedding.hpp"
#include "kernels/quant/traits.hip.hpp"
#include <hip/hip_runtime.h>

namespace minfer::quant {
namespace {
template <Type T>
__global__ void gather(const char *payload, size_t stride, const uint16_t *scales, const uint32_t *rows,
                       unsigned blocks, unsigned total, float *out) {
    using Traits = QuantTraits<T>;
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const size_t row = rows[index / blocks];
    const unsigned b = index % blocks;
    const auto *data = reinterpret_cast<const typename Traits::Packed *>(payload + row * stride);
    const auto values = Traits::unpack(data[b]);
    const float scale = fp16(scales[row * blocks + b]);
    for (unsigned j = 0; j < 32; ++j)
        out[index * 32 + j] = int8_t(values.words[j / 4] >> (8 * (j % 4))) * scale;
}

} // namespace

static bool embedding_table_valid(const Binding &table) {
    const auto &l = table.layout;
    return l.k && !(l.k % 32) && table.payload && table.scales && l.scale == Scale::fp16 &&
           reinterpret_cast<uintptr_t>(table.payload) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(table.scales) % 2 == 0 && l.scale_stride == l.k / 16 &&
           !(l.payload_stride % 16) && (l.type == Type::iq4 || l.type == Type::q8) &&
           l.payload_stride >= (l.type == Type::iq4 ? l.k / 2 : l.k);
}

static hipError_t launch_embedding(const Binding &table, const uint32_t *indices, unsigned rows,
                                   float *output, hipStream_t stream) {
    const auto &l = table.layout;
    const auto *scales = reinterpret_cast<const uint16_t *>(table.scales);
    const unsigned blocks = l.k / 32;
    const unsigned total = rows * blocks;
    const unsigned grid = (total + 63) / 64;
    if (l.type == Type::iq4)
        gather<Type::iq4><<<grid, 64, 0, stream>>>(table.payload, l.payload_stride, scales, indices,
                                                   blocks, total, output);
    else
        gather<Type::q8><<<grid, 64, 0, stream>>>(table.payload, l.payload_stride, scales, indices,
                                                  blocks, total, output);
    return hipGetLastError();
}

hipError_t embedding_device(const Binding &table, const uint32_t *indices, unsigned rows,
                            float *output, hipStream_t stream) {
    if (!embedding_table_valid(table) || !rows || rows > UINT32_MAX / table.layout.k || !indices ||
        !output)
        return hipErrorInvalidValue;
    return launch_embedding(table, indices, rows, output, stream);
}

hipError_t embedding(const Binding &table, std::span<const uint32_t> rows, uint32_t *indices,
                     float *output, hipStream_t stream) {
    const auto &l = table.layout;
    if (!embedding_table_valid(table) || rows.empty() || rows.size() > UINT32_MAX / l.k || !indices ||
        !output)
        return hipErrorInvalidValue;
    for (auto row : rows)
        if (row >= l.rows)
            return hipErrorInvalidValue;
    auto status = hipMemcpyAsync(indices, rows.data(), rows.size_bytes(), hipMemcpyHostToDevice, stream);
    if (status != hipSuccess)
        return status;
    return launch_embedding(table, indices, unsigned(rows.size()), output, stream);
}
} // namespace minfer::quant
