#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace minfer::ple {

struct Head {
    uint32_t offset, size;
};

// Heads are grouped by n-gram order, starting at bigrams.
struct Hash {
    uint32_t eos;
    std::vector<uint64_t> multipliers;
    std::vector<Head> heads;

    void validate(uint64_t table_rows) const;
    // prior is chronological. Only the last (order - 1) tokens are consulted.
    std::vector<uint32_t> rows(std::span<const uint32_t> prior, std::span<const uint32_t> tokens) const;
};

} // namespace minfer::ple
