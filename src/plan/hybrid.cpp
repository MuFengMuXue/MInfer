#include "plan/hybrid.hpp"
#include "weights/gguf.hpp"

namespace minfer::model {
void HybridShape::reserve_gdn(SessionLayout &layout, LayerStorage &slot) const {
    slot.recurrent = true;
    slot.convolution = layout.history_bytes;
    layout.history_bytes += size_t(taps - 1) * conv() / 2 * sizeof(float);
    slot.recurrence = layout.history_bytes;
    layout.history_bytes += size_t(value_heads / 2) * state * state * sizeof(float);
    slot.gdn_bytes = layout.history_bytes - slot.convolution;
}

attention::Options HybridShape::attention_options(const Metadata &meta, std::string_view arch) const {
    auto parameter = [&](const char *key) {
        auto name = std::string(arch) + "." + key;
        auto it = meta.reals.find(name);
        if (it == meta.reals.end())
            throw std::runtime_error("missing " + name);
        return float(it->second);
    };
    attention::Rotation rotation{rotary, parameter("rope.freq_base"),
                                 parameter("attention.layer_norm_rms_epsilon")};
    if (!rotation.valid(head))
        throw std::runtime_error("invalid RoPE or RMSNorm parameters for " + std::string(arch));
    return {rotation};
}
} // namespace minfer::model
