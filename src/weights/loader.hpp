#pragma once

#include "plan/architecture.hpp"
#include "minfer.hpp"
#include <iosfwd>

namespace minfer::model {

Budget budget(const Architecture &arch, std::span<const Weight> weights, const PlanOptions &options);

// Read at most a chunk of local rows, directly into the two destination planes.
void read_rows(std::istream &file, const Weight &weight, unsigned rank, uint64_t first, uint64_t count,
               std::span<char> payload, std::span<char> scales, RowPolicy policy = RowPolicy::automatic);

} // namespace minfer::model
