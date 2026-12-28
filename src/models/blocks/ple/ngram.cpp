#include "models/blocks/ple/ngram.hpp"
#include <stdexcept>

namespace minfer::ple {
void Hash::validate(uint64_t table_rows) const {
    if (multipliers.size() < 2 || heads.empty() || heads.size() % (multipliers.size() - 1))
        throw std::runtime_error("invalid PLE head groups");
    for (auto h : heads)
        if (!h.size || uint64_t(h.offset) + h.size > table_rows)
            throw std::runtime_error("invalid PLE head range");
}

std::vector<uint32_t> Hash::rows(std::span<const uint32_t> prior,
                                 std::span<const uint32_t> tokens) const {
    validate(uint64_t(UINT32_MAX) + 1);
    const size_t group = heads.size() / (multipliers.size() - 1);
    std::vector<uint32_t> result;
    result.reserve(tokens.size() * heads.size());
    for (size_t t = 0; t < tokens.size(); ++t) {
        uint64_t mixed = tokens[t] * multipliers.front();
        bool cut = false;
        for (size_t back = 1; back < multipliers.size(); ++back) {
            uint32_t previous = eos;
            if (!cut) {
                if (back <= t)
                    previous = tokens[t - back];
                else if (back - t <= prior.size())
                    previous = prior[prior.size() - (back - t)];
            }
            cut = previous == eos;
            mixed ^= previous * multipliers[back];
            for (size_t j = 0; j < group; ++j) {
                auto h = heads[(back - 1) * group + j];
                result.push_back(h.offset + mixed % h.size);
            }
        }
    }
    return result;
}
} // namespace minfer::ple
