#pragma once

#include <cstddef>

namespace minfer::ple {
struct Snapshots {
    float *ring{};
    size_t stride{}; // floats between consecutive prefixes
};

struct History {
    unsigned taps, dilation;
    float *ring; // [(taps - 1) * dilation][channel]
};
} // namespace minfer::ple
