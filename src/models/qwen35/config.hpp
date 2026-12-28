#pragma once

#include "plan/hybrid.hpp"

namespace minfer::model::q35 {
extern const Architecture architecture;
HybridConfig configure(const Metadata &meta, unsigned capacity, unsigned batch);
} // namespace minfer::model::q35
