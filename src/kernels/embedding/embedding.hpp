#pragma once
#include "kernels/quant/layout.hpp"
#include <hip/hip_runtime_api.h>

namespace minfer::quant {
// Copy host row IDs into caller-owned device scratch and decode to [row][k].
// Host and device storage must remain valid until the stream completes.
hipError_t embedding(const Binding &table, std::span<const uint32_t> rows, uint32_t *indices,
                     float *output, hipStream_t stream);

// Same decode as embedding(), reading already-uploaded row IDs from device
// memory. The caller validates row bounds before upload (graph capture).
hipError_t embedding_device(const Binding &table, const uint32_t *indices, unsigned rows,
                            float *output, hipStream_t stream);
} // namespace minfer::quant
