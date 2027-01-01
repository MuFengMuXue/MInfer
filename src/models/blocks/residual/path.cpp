#include "models/blocks/residual/path.hpp"
#include "runtime/device.hpp"
#include "comm/pair.hpp"
#include "kernels/embedding/embedding.hpp"
#include "kernels/sampling/sampling.hpp"
#include <algorithm>

namespace minfer::engine {
using core::check;
using model::Residual;

ResidualPath::ResidualPath(int rank, hipStream_t stream, Residual kind, Groups groups)
    : rank(rank), stream(stream), kind_(kind), groups(groups) {
    if ((kind_ == Residual::add && groups.count != 1) || !groups.valid(1))
        throw std::invalid_argument("invalid residual shape");
}

void ResidualPath::allocate(Scratch &scratch, unsigned tokens, bool fuse, bool grouped_input) {
    if (!groups.valid(tokens))
        throw std::invalid_argument("invalid residual capacity");
    capacity = tokens;
    state = scratch.take(tokens * groups.channels());
    input_ = scratch.take(tokens * groups.width);
    if (kind_ == Residual::gated) {
        fuse_norm = fuse;
        injection = scratch.take(tokens * groups.count);
        if (grouped_input)
            grouped = scratch.activations(tokens * groups.width);
        decode_buf = grouped.values ? grouped : scratch.activations(tokens * groups.width);
    }
}

void ResidualPath::embed(Scratch tmp, const quant::Binding &table, std::span<const uint32_t> tokens) {
    if (tokens.size() > capacity || table.layout.k != groups.width)
        throw std::invalid_argument("invalid residual embedding dimensions");
    float *dst = kind_ == Residual::add ? state : input_;
    check(quant::embedding(table, tokens, tmp.take<uint32_t>(tokens.size()), dst, stream),
          rank, "token embedding");
    if (kind_ == Residual::add)
        return;
    const size_t row = groups.width * sizeof(float);
    for (unsigned g = 0; g < groups.count; ++g)
        check(hipMemcpy2DAsync(state + g * groups.width, row * groups.count, dst, row, row,
                               tokens.size(), hipMemcpyDeviceToDevice, stream),
              rank, "initialize residual streams");
}

void ResidualPath::embed_device(const quant::Binding &table, const uint32_t *tokens,
                                unsigned count) {
    if (!tokens || !count || count > capacity || table.layout.k != groups.width)
        throw std::invalid_argument("invalid residual embedding dimensions");
    float *dst = kind_ == Residual::add ? state : input_;
    check(quant::embedding_device(table, tokens, count, dst, stream), rank, "token embedding");
    if (kind_ == Residual::add)
        return;
    const size_t bytes = groups.width * sizeof(float);
    for (unsigned g = 0; g < groups.count; ++g) {
        if (count == 1)
            check(hipMemcpyAsync(state + g * groups.width, dst, bytes, hipMemcpyDeviceToDevice,
                                 stream), rank, "initialize residual streams");
        else
            check(hipMemcpy2DAsync(state + g * groups.width, bytes * groups.count, dst, bytes, bytes,
                                   count, hipMemcpyDeviceToDevice, stream),
                  rank, "initialize residual streams");
    }
}

static bool exchange_norm(core::Pair &pair, int rank, Groups s, unsigned tokens,
                          const float *injection, const float *weight, float *state,
                          residual::Workspace work, hipStream_t stream) {
    if (s.width == 2048 && s.count == 4) {
        const core::DecodeNorm norm{injection, weight, state, work.normalized,
                                    work.x.values, work.x.scales, s.epsilon};
        auto status = core::decode_sum_norm(rank, pair.decode_port(rank), pair.partial(rank),
                                            tokens, norm, stream);
        if (status != hipErrorNotSupported) {
            check(status, rank, "decode exchange and normalization");
            return true;
        }
    }
    pair.submit_decode(rank, tokens * s.width);
    return false;
}

void ResidualPath::normalize(Scratch tmp, residual::Weights w, unsigned start, unsigned n,
                             bool final, const float *previous, const uint16_t *previous_peer,
                             bool quantize_next, core::Pair *exchange) {
    if (!n || start > capacity || n > capacity - start || !w.norm)
        throw std::invalid_argument("invalid residual normalization");
    auto *rows = state + start * groups.channels();
    ready = {};
    ready_layout_ = ActivationLayout::none;
    if (kind_ == Residual::add) {
        if (previous)
            throw std::invalid_argument("additive residual update cannot be deferred");
        check(rms_norm(groups, n, rows, w.norm, input_, stream), rank, "residual RMSNorm");
        return;
    }

    const size_t full = n * groups.channels();
    const auto low = w.up.layout.k;
    if (!low || low > INT32_MAX / n || w.down.layout.rows != low + (final ? 0 : groups.count))
        throw std::invalid_argument("invalid residual projection dimensions");
    quant::Activations low_x{};
    const bool prefill_up = !final && grouped.values && residual::up_mixed_supported(groups, w.up, n);
    if (prefill_up) {
        ready = grouped;
        ready_layout_ = ActivationLayout::repacked;
        low_x = tmp.activations(size_t(n) * low);
    }
    const bool decode_up = !prefill_up && n == 1 &&
        residual::decode_up_mixed_supported(groups, w.up);
    quant::Activations next_input{};
    if (decode_up && !final && quantize_next && decode_buf.values && decode_buf.scales)
        next_input = decode_buf;
    float *inv = nullptr;
    if (!final && groups.count)
        inv = tmp.take(size_t(n) * groups.count);
    residual::Workspace work{tmp.activations(std::max(full, n * low)), tmp.take(full),
                             tmp.take(n * w.down.layout.rows), tmp.take(n * low),
                             ready.values ? nullptr : tmp.take(full), ready, low_x, inv,
                             decode_up, next_input};
    if (exchange && exchange_norm(*exchange, rank, groups, n, injection, w.norm, rows, work, stream)) {
        previous = nullptr;
        work.normalized_ready = true;
    }
    check(residual::mix(groups, n, w, rows, work, input_, final ? nullptr : injection,
                        stream, fuse_norm, previous ? injection : nullptr, previous, previous_peer),
          rank, "residual mix");
    if (next_input.values && next_input.scales) {
        ready = next_input;
        ready_layout_ = ActivationLayout::token_major;
    }
}

void ResidualPath::prepare(Scratch tmp, residual::Weights weights, unsigned n, const float *previous,
                           const uint16_t *previous_peer, bool quantize_next, core::Pair *exchange) {
    normalize(tmp, weights, 0, n, false, previous, previous_peer, quantize_next, exchange);
}

void ResidualPath::prepare_rows(Scratch tmp, residual::Weights weights, unsigned n,
                                const float *previous, bool quantize_next, bool verify, core::Pair *exchange) {
    if (!n || n > batch_ready_.size() || n > capacity || !weights.norm)
        throw std::invalid_argument("invalid batch residual normalization");
    batch_ready_.fill({});
    batch_ready_layout_.fill(ActivationLayout::none);
    if (kind_ == Residual::add) {
        if (previous)
            throw std::invalid_argument("additive residual update cannot be deferred");
        check(rms_norm(groups, n, state, weights.norm, input_, stream), rank,
              "residual RMSNorm");
        return;
    }
    const size_t low = weights.up.layout.k;
    const size_t full = groups.channels();
    const bool decode_up = decode_buf.values && decode_buf.scales &&
                           residual::decode_up_mixed_supported(groups, weights.up);
    if (verify && n >= 2 && decode_up && quantize_next && weights.down.layout.k == 8192 &&
        weights.down.layout.rows == 260 && quant::dense_supported(weights.down, 1)) {
        auto work = tmp;
        residual::Workspace batch{work.activations(n * full), work.take(n * full),
                                  work.take(n * weights.down.layout.rows), nullptr, nullptr};
        batch.next_input = decode_buf;
        if (exchange)
            batch.normalized_ready = exchange_norm(*exchange, rank, groups, n, injection, weights.norm,
                                                    state, batch, stream);
        check(residual::mix_verify(groups, n, weights, state, batch, input_, injection,
                                   previous, stream, fuse_norm), rank, "verification HC mixer");
        for (unsigned i = 0; i < n; ++i) {
            batch_ready_[i] = {decode_buf.values + i * groups.width,
                               decode_buf.scales + i * (groups.width / 32)};
            batch_ready_layout_[i] = ActivationLayout::token_major;
        }
        return;
    }
    if (exchange)
        exchange->submit_decode(rank, n * groups.width);
    for (unsigned row = 0; row < n; ++row) {
        float *rows = state + size_t(row) * groups.channels();
        float *mixed = input_ + size_t(row) * groups.width;
        float *injection_row = injection + size_t(row) * groups.count;
        const float *previous_block = previous ? previous + size_t(row) * groups.width : nullptr;
        const float *previous_injection = previous ? injection_row : nullptr;
        quant::Activations next_input{};
        if (decode_up && quantize_next)
            next_input = {decode_buf.values + size_t(row) * groups.width,
                          decode_buf.scales + size_t(row) * (groups.width / 32)};
        float *inv = tmp.take(groups.count);
        residual::Workspace work{tmp.activations(std::max(full, low)), tmp.take(full),
                                 tmp.take(weights.down.layout.rows), tmp.take(low),
                                 tmp.take(full), {}, {}, inv, decode_up, next_input};
        check(residual::mix(groups, 1, weights, rows, work, mixed, injection_row, stream,
                            fuse_norm, previous_injection, previous_block, nullptr),
              rank, "residual mix");
        if (next_input.values && next_input.scales) {
            batch_ready_[row] = next_input;
            batch_ready_layout_[row] = ActivationLayout::token_major;
        }
    }
}

void ResidualPath::update(const float *block, unsigned n, const uint16_t *peer) {
    if (!n || n > capacity)
        throw std::invalid_argument("invalid residual update size");
    const auto status = kind_ == Residual::add
        ? (peer ? add_tp2_bf16_f32(state, block, peer, n * groups.width, stream)
                : add_f32(state, block, state, n * groups.width, stream))
        : residual::combine(groups, n, injection, block, state, stream, peer);
    check(status, rank, "residual update");
}

bool ResidualPath::finish_verify(Scratch tmp, residual::Weights weights, unsigned n,
                                 quant::Activations output) {
    if (kind_ != Residual::gated || n < 2 || n > batch_ready_.size() || n > capacity ||
        !weights.norm || weights.down.layout.rows != 256)
        return false;
    const auto full = n * groups.channels();
    residual::Workspace work{tmp.activations(full), tmp.take(full), tmp.take(n * 256),
                             nullptr, nullptr};
    work.next_input = output;
    const auto status = residual::mix_verify(groups, n, weights, state, work, input_, nullptr,
                                              nullptr, stream, fuse_norm);
    if (status == hipErrorNotSupported)
        return false;
    check(status, rank, "verification output mixer");
    return true;
}

const float *ResidualPath::finish(Scratch tmp, residual::Weights weights, unsigned start, unsigned n) {
    normalize(tmp, weights, start, n, true, nullptr, nullptr, false);
    return input_;
}
} // namespace minfer::engine
