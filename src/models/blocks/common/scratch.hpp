#pragma once

#include "kernels/gemm/matmul.hpp"
#include <stdexcept>
#include <cstdint>

namespace minfer::engine {

// Layout of a residual-produced ready activation plane passed to a branch.
enum class ActivationLayout : uint8_t { none, repacked, token_major };

// A copy of this cursor is valid for one block. Subsequent blocks on the
// same stream reuse the same storage after their inputs have been consumed.
struct Scratch {
    char *next;
    size_t left;

    template<class T = float> T *take(size_t count) {
        if (count > (SIZE_MAX - 15) / sizeof(T))
            throw std::overflow_error("scratch size overflow");
        const size_t bytes = (count * sizeof(T) + 15) & ~size_t(15);
        if (bytes > left)
            throw std::runtime_error("device scratch exhausted");
        auto *ptr = reinterpret_cast<T *>(next);
        next += bytes;
        left -= bytes;
        return ptr;
    }

    quant::Activations activations(size_t count) {
        return {take<int8_t>(count), take(count / 32)};
    }
};

} // namespace minfer::engine
