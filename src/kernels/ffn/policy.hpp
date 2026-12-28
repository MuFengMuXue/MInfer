#pragma once
#include <cmath>

namespace minfer::ffn {
enum class Activation { silu, gelu_tanh };

struct Policy {
    Activation activation = Activation::silu;
    float gate_cap = 0, up_cap = 0;

    bool valid() const {
        return (activation == Activation::silu || activation == Activation::gelu_tanh) &&
               std::isfinite(gate_cap) && gate_cap >= 0 && std::isfinite(up_cap) && up_cap >= 0;
    }
    bool operator==(const Policy &) const = default;
};
} // namespace minfer::ffn
