#pragma once

namespace minfer::ple {
struct History {
    unsigned taps, dilation;
    float *ring; // [(taps - 1) * dilation][channel]
};
} // namespace minfer::ple
