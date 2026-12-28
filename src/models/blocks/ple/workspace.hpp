#pragma once

#include "models/blocks/common/scratch.hpp"
#include "models/blocks/ple/ple.hpp"

namespace minfer::ple {
inline Workspace workspace(engine::Scratch tmp, Groups groups, size_t tokens, size_t rows) {
    const auto narrow = tokens * groups.width, full = tokens * groups.channels();
    return {tmp.activations(narrow), tmp.take<uint32_t>(rows),
            tmp.take(narrow),        tmp.take(full),
            tmp.take(narrow),        tmp.take(full),
            tmp.take(full),          tmp.take(tokens * groups.count),
            tmp.take(full),          tmp.take(full),
            tmp.take(full)};
}
} // namespace minfer::ple
