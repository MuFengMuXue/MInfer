#include "models/blocks/ple/ple.hpp"
#include "kernels/ple/causal.hip.hpp"
#include "kernels/embedding/embedding.hpp"
#include "kernels/gemm/verify.hpp"

namespace minfer::ple {
namespace {
using namespace quant;

hipError_t project(Groups s, Weights w, Workspace tmp, unsigned tokens, bool verify, hipStream_t stream) {
    if ((tokens == 1 || verify) && s.width == 2048 && tokens <= 8 &&
        w.key.layout.type == w.value.layout.type && dense_supported(w.key, tokens) &&
        dense_supported(w.value, tokens)) {
        auto status = quantize(tmp.embedding, tmp.x, tokens, s.width, stream);
        if (status != hipSuccess)
            return status;
        if (tokens == 1) {
            const MatmulTarget targets[]{{&w.key, tmp.key}, {&w.value, tmp.value}};
            return matmul_shared(tmp.x, targets, 2, stream);
        }
        return verify_shared({{&w.key, tmp.key}, {&w.value, tmp.value}}, tmp.x, tokens, stream);
    }
    auto status = project_repacked(w.key, tmp.embedding, tmp.x, tmp.key, tokens, stream);
    if (status == hipErrorNotSupported) {
        status = quantize(tmp.embedding, tmp.x, tokens, s.width, stream);
        if (status == hipSuccess)
            status = matmul(w.key, tmp.x, tmp.key, tokens, stream);
    }
    if (status != hipSuccess)
        return status;
    status = project_repacked(w.value, tmp.embedding, tmp.x, tmp.value, tokens, stream);
    if (status == hipErrorNotSupported) {
        status = quantize(tmp.embedding, tmp.x, tokens, s.width, stream);
        if (status == hipSuccess)
            status = matmul(w.value, tmp.x, tmp.value, tokens, stream);
    }
    return status;
}

hipError_t finish(Groups s, Weights w, History h, Workspace tmp, unsigned tokens, unsigned position,
                  const unsigned *position_device, float *residual, hipStream_t stream,
                  Snapshots snapshots = {}) {
    auto status = project(s, w, tmp, tokens, snapshots.ring != nullptr, stream);
    if (status != hipSuccess)
        return status;
    if (s.width == 2048 && (tokens == 1 || snapshots.ring)) {
        normalized_gate<<<tokens * s.count, 64, 0, stream>>>(
            s, tmp.key, residual, tmp.value, w.key_norm, w.query_norm, w.conv_norm,
            tmp.gate, tmp.gated, tmp.normalized);
        if (auto error = hipGetLastError(); error != hipSuccess)
            return error;
    } else {
        status = rms_norm(s, tokens, tmp.key, w.key_norm, tmp.normalized_key, stream);
        if (status != hipSuccess)
            return status;
        status = rms_norm(s, tokens, residual, w.query_norm, tmp.query, stream);
        if (status != hipSuccess)
            return status;
        gate_value<<<tokens * s.count, 64, 0, stream>>>(s, tmp.normalized_key, tmp.query, tmp.value,
                                                        tmp.gate, tmp.gated);
        status = hipGetLastError();
        if (status != hipSuccess)
            return status;
        status = rms_norm(s, tokens, tmp.gated, w.conv_norm, tmp.normalized, stream);
        if (status != hipSuccess)
            return status;
    }
    if (snapshots.ring && tokens > 1) {
        const size_t length = (h.taps - 1) * h.dilation;
        const size_t elements = length * s.channels();
        if (!position_device || snapshots.stride < elements)
            return hipErrorInvalidValue;
        const dim3 grid((elements + 255) / 256, tokens - 1);
        snapshot_ring<<<grid, 256, 0, stream>>>(s.channels(), length, position_device, h.ring,
                                               tmp.normalized, snapshots);
        if (auto error = hipGetLastError(); error != hipSuccess)
            return error;
    }
    causal<<<(s.channels() + 127) / 128, 128, 0, stream>>>(
        s.channels(), tokens, position, position_device, h, w.filter, w.filter_type, tmp.normalized,
        tmp.gated, tmp.convolved, residual);
    return hipGetLastError();
}
} // namespace

hipError_t apply(Groups s, Weights w, History h, Workspace tmp, std::span<const uint32_t> rows,
                 unsigned position, float *residual, hipStream_t stream) {
    const auto &table = w.table.layout;
    if (w.filter_type != Type::f32 && w.filter_type != Type::bf16 && w.filter_type != Type::f16)
        return hipErrorInvalidValue;
    if (!table.k || s.width % table.k || rows.empty() || rows.size() > INT32_MAX)
        return hipErrorInvalidValue;
    const unsigned heads = s.width / table.k;
    if (!heads || rows.size() % heads)
        return hipErrorInvalidValue;
    const unsigned tokens = rows.size() / heads;
    if (!s.valid(tokens) || position > UINT32_MAX - tokens || h.taps < 2 || !h.dilation ||
        h.dilation > UINT32_MAX / (h.taps - 1) || !h.ring || !w.filter || !residual || !tmp.key ||
        !tmp.value || !tmp.normalized_key || !tmp.query || !tmp.normalized || !w.key_norm ||
        !w.query_norm || !w.conv_norm || !tmp.gate || !tmp.gated || !tmp.convolved ||
        w.key.layout.k != s.width || w.value.layout.k != s.width || w.key.layout.rows != s.channels() ||
        w.value.layout.rows != s.width)
        return hipErrorInvalidValue;
    auto status = quant::embedding(w.table, rows, tmp.indices, tmp.embedding, stream);
    if (status != hipSuccess)
        return status;
    return finish(s, w, h, tmp, tokens, position, nullptr, residual, stream);
}

hipError_t apply_device(Groups s, Weights w, History h, Workspace tmp, const uint32_t *rows,
                        unsigned row_count, const unsigned *position, float *residual,
                        hipStream_t stream, Snapshots snapshots) {
    const auto &table = w.table.layout;
    if (w.filter_type != Type::f32 && w.filter_type != Type::bf16 && w.filter_type != Type::f16)
        return hipErrorInvalidValue;
    if (!table.k || s.width % table.k || !row_count || row_count > INT32_MAX || !rows || !position)
        return hipErrorInvalidValue;
    const unsigned heads = s.width / table.k;
    if (!heads || row_count % heads)
        return hipErrorInvalidValue;
    const unsigned tokens = row_count / heads;
    if (!s.valid(tokens) || h.taps < 2 || !h.dilation || h.dilation > UINT32_MAX / (h.taps - 1) ||
        !h.ring || !w.filter || !residual || !tmp.key || !tmp.value || !tmp.normalized_key ||
        !tmp.query || !tmp.normalized || !w.key_norm || !w.query_norm || !w.conv_norm || !tmp.gate ||
        !tmp.gated || !tmp.convolved || w.key.layout.k != s.width || w.value.layout.k != s.width ||
        w.key.layout.rows != s.channels() || w.value.layout.rows != s.width)
        return hipErrorInvalidValue;
    auto status = quant::embedding_device(w.table, rows, row_count, tmp.embedding, stream);
    if (status != hipSuccess)
        return status;
    return finish(s, w, h, tmp, tokens, 0, position, residual, stream, snapshots);
}
} // namespace minfer::ple
