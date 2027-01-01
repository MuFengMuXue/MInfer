#include "engine/hybrid/qwen4_mtp.hpp"
#include "engine/hybrid/card.hpp"
#include "kernels/embedding/embedding.hpp"
#include "models/qwen4_moe/config.hpp"
#include "kernels/gemm/verify.hpp"
#include <hip/hip_runtime.h>

namespace minfer::engine {
namespace {
using namespace model::q4;

// One block per HC stream. The projection is shared by all four streams.
__global__ void concatenate(const float *e, const float *h, float *eh) {
    const unsigned row = blockIdx.x;
    for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x) {
        eh[row * 2 * hidden + i] = e[row / streams * hidden + i];
        eh[row * 2 * hidden + hidden + i] = h[row * hidden + i];
    }
}
} // namespace

Qwen4Mtp::Qwen4Mtp(HybridRunner &target, const model::ResidentWeights &weights,
                   const model::Metadata &meta)
    : target(target), draft(weights, model::q4::configure_mtp(meta, target.capacity_, target.batch),
                            target.capacity_, target.batch) {
    if (&target.plan != &model::q4::execution_plan() || target.parallel() != 1)
        throw std::invalid_argument("MTP requires one Qwen4 sequence");
    core::DeviceGuard guard;
    for (auto &card : draft.cards) {
        const auto words = quant::draft_table_words(card->output_weight);
        if (words && hybrid_detail::enabled("MINFER_MTP_SHORTLIST", true) &&
            hybrid_detail::enabled("MINFER_MTP_Q8_HEAD", true)) {
            core::check(hipSetDevice(card->rank), card->rank, "select draft head device");
            unsigned *table = nullptr;
            const auto status = hipMalloc(&table, words * sizeof(unsigned));
            if (status == hipErrorOutOfMemory) {
                (void)hipGetLastError(); // Fall back to the full draft vocabulary.
            } else {
                core::check(status, card->rank, "allocate draft sign table");
                card->draft_table = table;
                core::check(quant::build_draft_table(card->output_weight, table, card->stream),
                            card->rank, "build draft sign table");
            }
        }
        const auto &b = card->blocks.at(model::q4::mtp);
        card->final_mixer = {b.fp("nextn.hc_head_norm"), b("nextn.hc_head_down"),
                             b("nextn.hc_head_up")};
    }
    guard.restore();
}

void Qwen4Mtp::fill(std::span<const uint32_t> prompt) {
    if (draft.session().position() || target.session().position() != prompt.size())
        throw std::invalid_argument("MTP fill requires a single fresh prompt batch");
    run(prompt, 0, true, false);
}

uint32_t Qwen4Mtp::propose(uint32_t token, unsigned row) {
    if (!target.session().position() || target.session().position() != draft.session().position())
        throw std::invalid_argument("MTP timelines out of sync");
    return run({&token, 1}, row, false, true);
}

uint32_t Qwen4Mtp::extend(uint32_t token) {
    if (draft.session().position() <= target.session().position())
        throw std::invalid_argument("expected a pending proposal");
    return run({&token, 1}, 0, false, true, true);
}

void Qwen4Mtp::catch_up(std::span<const uint32_t> accepted) {
    const unsigned pos = target.session().position();
    if (accepted.size() >= pos)
        throw std::invalid_argument("invalid accepted prefix");
    // Recursive drafts used predicted hidden states. Replace them with target residuals.
    draft.session().rewind_positional(pos - accepted.size());
    if (!accepted.empty())
        run(accepted, 0, false, false);
}

void HybridRunner::Card::draft_input(std::span<const uint32_t> tokens, const float *source,
                                     bool prefill) {
    using core::check;
    constexpr unsigned channels = model::q4::residual;
    const unsigned n = tokens.empty() ? 1 : tokens.size();
    auto tmp = scratch;
    const auto &b = blocks.at(mtp);
    const auto eps = attention.rotation.epsilon;
    const auto status = tokens.empty()
        ? quant::embedding_device(token_table, token_dev, 1, path.input_buffer(), stream)
        : quant::embedding(token_table, tokens, tmp.take<uint32_t>(n), path.input_buffer(), stream);
    check(status, rank, "draft embedding");
    const auto &projection = b("nextn.eh_proj");
    const bool shared_eh = n <= 7 && hybrid_detail::enabled("MINFER_MTP_SHARED_EH", true);
    if (shared_eh && !prefill) {
        auto work = tmp;
        const auto result = quant::draft_eh_norm(
            projection, path.input(), source, b.fp("nextn.enorm"), b.fp("nextn.hnorm"), eps,
            work.activations(n * (hidden + channels)), n, path.values(), stream);
        if (result != hipErrorNotSupported) {
            check(result, rank, "draft normalized EH projection");
            return;
        }
    }
    auto *e = tmp.take(n * (hidden + channels));
    auto *h = e + n * hidden;
    check(rms_norm({hidden, 1, eps}, n, path.input(), b.fp("nextn.enorm"), e, stream),
          rank, "draft embedding norm");
    // Prompt position zero has no predecessor. Subsequent pairs are (H[p-1], x[p]).
    if (prefill)
        check(hipMemsetAsync(h, 0, channels * sizeof(float), stream), rank, "draft initial hidden");
    if (n > unsigned(prefill))
        check(rms_norm({channels, 1, eps}, n - unsigned(prefill), source, b.fp("nextn.hnorm"),
                       h + unsigned(prefill) * channels, stream), rank, "draft hidden norm");
    if (shared_eh && prefill) {
        auto work = tmp;
        const auto result = quant::draft_eh(projection, e, work.activations(n * (hidden + channels)),
                                            n, path.values(), stream);
        if (result != hipErrorNotSupported) {
            check(result, rank, "draft shared EH projection");
            return;
        }
    }
    auto *eh = tmp.take(2 * n * channels);
    concatenate<<<n * streams, 256, 0, stream>>>(e, h, eh);
    check(hipGetLastError(), rank, "draft concatenate");
    Linear{rank, stream, n * streams}.apply(projection, eh, path.values(),
                                          tmp.activations(2 * n * channels));
}

uint32_t Qwen4Mtp::run(std::span<const uint32_t> tokens, unsigned row, bool prefill,
                       bool score, bool recursive) {
    using namespace model::q4;
    using core::check;
    constexpr unsigned channels = model::q4::residual;
    if (tokens.empty() || tokens.size() > draft.batch || tokens.size() > 4096 / streams ||
        row >= target.batch || tokens.size() > draft.capacity_ - draft.session().position())
        throw std::invalid_argument("invalid MTP input");
    core::DeviceGuard guard;
    for (int r = 0; !recursive && r < 2; ++r) {
        check(hipSetDevice(r), r, "select draft device");
        auto &c = *draft.cards[r];
        if (!score)
            c.draft_input(tokens, target.cards[r]->path.values() + row * channels, prefill);
        else {
            // The graph always reads its input from the draft residual. Recursive
            // proposals already have it there after the preceding decode.
            check(hipMemcpyAsync(c.path.values(), target.cards[r]->path.values() + row * channels,
                                 channels * sizeof(float), hipMemcpyDeviceToDevice, c.stream),
                  r, "stage draft residual");
        }
    }
    uint32_t pick = 0;
    draft.evaluate(tokens, nullptr, {}, false,
                   score ? HybridRunner::Output::draft : HybridRunner::Output::draft_fill,
                   score ? &pick : nullptr);
    guard.restore();
    return pick;
}
} // namespace minfer::engine
