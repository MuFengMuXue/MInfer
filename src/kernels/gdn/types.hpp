#pragma once

namespace minfer::gdn {
enum class OutputGate { sigmoid, silu };

// Local heads. Q and K each have keys heads, V and Z each have values heads.
struct Shape {
    unsigned keys, values;
    float epsilon;
    OutputGate gate = OutputGate::sigmoid;
    static constexpr unsigned width = 128;
    unsigned channels() const { return (2 * keys + values) * width; }
};

struct State {
    float *history; // [3][channel]
    float *matrix;  // [value head][key component][value component]
};

struct Weights {
    const float *conv; // [channel][4], oldest first
    const float *bias, *a, *norm;
};
} // namespace minfer::gdn
