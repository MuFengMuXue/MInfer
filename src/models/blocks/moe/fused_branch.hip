#include "models/blocks/moe/fused_branch.hpp"
#include "kernels/moe/fused_branch.hip.hpp"
#include <algorithm>
#include <limits>

namespace minfer::moe {
namespace {
bool to_matrix(const quant::Binding &b, quant::Type type, MatrixDesc &out) {
    const auto &l = b.layout;
    if (!b.payload || !b.scales || l.type != type || l.scale != quant::Scale::fp16 ||
        !l.k || l.k % 32 || l.k > UINT32_MAX || !l.rows || l.rows > UINT32_MAX ||
        l.scale_stride != l.k / 16 || l.payload_stride < l.payload_bytes ||
        l.payload_stride % 16 || l.payload_stride > UINT32_MAX ||
        reinterpret_cast<uintptr_t>(b.payload) % alignof(quant::Int8Block) ||
        reinterpret_cast<uintptr_t>(b.scales) % alignof(uint16_t))
        return false;
    const uint64_t payload = type == quant::Type::iq4 ? l.k / 2 : l.k;
    if (l.payload_bytes != payload)
        return false;
    out = {b.payload, reinterpret_cast<const uint16_t *>(b.scales), unsigned(l.rows),
           unsigned(l.k / 32), unsigned(l.payload_stride)};
    return true;
}

bool to_float_matrix(const quant::Binding &b, FloatMatrixDesc &out) {
    const auto &l = b.layout;
    if (!b.payload || l.type != quant::Type::f32 || !l.k || !l.rows || l.k > UINT32_MAX ||
        l.rows > UINT32_MAX || l.payload_stride < l.k * sizeof(float) ||
        l.payload_stride % sizeof(float) ||
        reinterpret_cast<uintptr_t>(b.payload) % alignof(float))
        return false;
    out = {b.payload, unsigned(l.rows), unsigned(l.k), size_t(l.payload_stride)};
    return true;
}

bool fill_params(const residual::Weights &mixer, const Weights &moe, Groups shape, unsigned tokens,
                 unsigned top_k, FusedParams &p) {
    if (!mixer.norm || tokens != 1 || !shape.valid(1) || shape.width != 2048 || shape.count != 4)
        return false;
    FloatMatrixDesc router{}, shared_gate{};
    if (!to_matrix(mixer.down, mix_down_type, p.mix_down) ||
        !to_matrix(mixer.up, mix_up_type, p.mix_up) ||
        !to_float_matrix(moe.router, router) ||
        !to_float_matrix(moe.shared_gate, shared_gate) ||
        !to_matrix(moe.routed.gate, expert_type, p.routed_gate) ||
        !to_matrix(moe.routed.up, expert_type, p.routed_up) ||
        !to_matrix(moe.routed.down, expert_type, p.routed_down) ||
        !to_matrix(moe.shared.gate, shared_type, p.shared_gate_w) ||
        !to_matrix(moe.shared.up, shared_type, p.shared_up_w) ||
        !to_matrix(moe.shared.down, shared_type, p.shared_down_w))
        return false;
    if (!moe.routed.policy.valid() || !moe.shared.policy.valid() ||
        moe.routing != Routing{} || moe.logit_bias || moe.expert_scale || !moe.shared_gate.payload)
        return false;
    const unsigned hidden = router.k, experts = router.rows;
    if (hidden != shape.width || experts > max_experts || !experts || !top_k || top_k > experts)
        return false;
    if (router.k != shared_gate.k || shared_gate.rows != 1)
        return false;
    if (p.mix_down.blocks != 256 || p.mix_down.rows > fused_blocks * 8u ||
        p.mix_down.blocks * 32u != shape.channels())
        return false;
    const unsigned low_width = p.mix_up.blocks * 32u;
    if (!low_width || low_width % 32 || p.mix_up.rows != shape.channels() ||
        p.mix_up.blocks != low_width / 32 || p.mix_down.rows != low_width + shape.count)
        return false;
    const unsigned expert_rows = p.routed_down.blocks * 32u;
    const unsigned shared_rows = p.shared_down_w.blocks * 32u;
    if (!expert_rows || expert_rows % 32 || !shared_rows || shared_rows % 32)
        return false;
    if (p.routed_gate.rows != experts * expert_rows || p.routed_up.rows != experts * expert_rows ||
        p.routed_gate.blocks != 64 || p.routed_up.blocks != 64 ||
        p.routed_down.rows != experts * hidden || p.routed_down.blocks * 32u != expert_rows ||
        p.shared_gate_w.rows != shared_rows || p.shared_up_w.rows != shared_rows ||
        p.shared_gate_w.blocks != 64 || p.shared_up_w.blocks != 64 ||
        p.shared_down_w.rows != hidden || p.shared_down_w.blocks * 32u != shared_rows)
        return false;
    p.width = shape.width;
    p.groups = shape.count;
    p.channels = shape.channels();
    p.low_width = low_width;
    p.hidden = hidden;
    p.experts = experts;
    p.top_k = top_k;
    p.expert_rows = expert_rows;
    p.shared_rows = shared_rows;
    p.epsilon = shape.epsilon;
    p.norm = mixer.norm;
    p.router = router;
    p.shared_gate = shared_gate;
    p.routed_policy = moe.routed.policy;
    p.shared_policy = moe.shared.policy;
    p.routed_gelu = moe.routed.policy.activation == ffn::Activation::gelu_tanh;
    p.shared_gelu = moe.shared.policy.activation == ffn::Activation::gelu_tanh;
    p.routed_gate_cap = moe.routed.policy.gate_cap;
    p.routed_up_cap = moe.routed.policy.up_cap;
    p.shared_gate_cap = moe.shared.policy.gate_cap;
    p.shared_up_cap = moe.shared.policy.up_cap;
    return true;
}

const void *kernel_ptr() {
    return reinterpret_cast<const void *>(
        &fused_decode_branch_kernel);
}
} // namespace

bool fused_decode_branch_weights_supported(const residual::Weights &mixer, const Weights &moe,
                                           Groups shape, unsigned tokens, unsigned top_k) {
    FusedParams p{};
    return fill_params(mixer, moe, shape, tokens, top_k, p);
}

bool fused_decode_branch_device_supported(int rank) {
    int saved = -1;
    if (hipGetDevice(&saved) != hipSuccess)
        return false;
    bool ok = false;
    if (hipSetDevice(rank) == hipSuccess) {
        hipDeviceProp_t prop{};
        int coop = 0, active = 0;
        hipFuncAttributes attr{};
        if (hipGetDeviceProperties(&prop, rank) == hipSuccess &&
            hipDeviceGetAttribute(&coop, hipDeviceAttributeCooperativeLaunch, rank) == hipSuccess &&
            hipFuncGetAttributes(&attr, kernel_ptr()) == hipSuccess &&
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel_ptr(), fused_threads, 0) ==
                hipSuccess) {
            const uint64_t capacity = uint64_t(active > 0 ? active : 0) * prop.multiProcessorCount;
            ok = prop.warpSize == 64 && coop == 1 && active > 0 && capacity >= fused_blocks &&
                 attr.numRegs > 0 && attr.numRegs <= 128 && attr.localSizeBytes == 0 &&
                 attr.sharedSizeBytes <= 65536;
        }
    }
    (void)hipSetDevice(saved);
    return ok;
}

hipError_t launch_fused_decode_branch(const residual::Weights &mixer, const Weights &moe,
                                      Groups shape, unsigned tokens, unsigned top_k,
                                      const FusedDecodeBuffers &b, unsigned rank,
                                      hipStream_t stream) {
    FusedParams p{};
    if (!fill_params(mixer, moe, shape, tokens, top_k, p))
        return hipErrorInvalidValue;
    if (!b.residual || !b.injection || !b.mixed || !b.partial || !b.local || !b.remote ||
        !b.failure || !b.normalized || !b.norm_x.values || !b.norm_x.scales || !b.projected ||
        !b.low || !b.low_x.values || !b.low_x.scales || !b.gate || !b.input_x.values ||
        !b.input_x.scales || !b.logits || !b.shared_logit || !b.ids || !b.order ||
        !b.probability || !b.routed_hidden.values || !b.routed_hidden.scales ||
        !b.shared_hidden.values || !b.shared_hidden.scales || !b.routed_partial ||
        !b.shared_partial)
        return hipErrorInvalidValue;
    p.rank = rank;
    p.residual = b.residual;
    p.injection = b.injection;
    p.mixed = b.mixed;
    p.partial = b.partial;
    p.local = b.local;
    p.remote = b.remote;
    p.failure = b.failure;
    p.normalized = b.normalized;
    p.norm_x = b.norm_x;
    p.projected = b.projected;
    p.low = b.low;
    p.low_x = b.low_x;
    p.gate = b.gate;
    p.input_x = b.input_x;
    p.logits = b.logits;
    p.shared_logit = b.shared_logit;
    p.ids = b.ids;
    p.order = b.order;
    p.probability = b.probability;
    p.routed_hidden = b.routed_hidden;
    p.shared_hidden = b.shared_hidden;
    p.routed_partial = b.routed_partial;
    p.shared_partial = b.shared_partial;
    void *args[] = {&p};
    return hipLaunchCooperativeKernel(kernel_ptr(), dim3(fused_blocks), dim3(fused_threads), args,
                                      0, stream);
}
} // namespace minfer::moe
