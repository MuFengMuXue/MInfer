#pragma once

#include "plan/hybrid.hpp"

namespace minfer::model::q35 {
extern const Architecture architecture, architecture_27b;
HybridConfig configure_27b(const Metadata &meta, unsigned capacity, unsigned batch);
HybridConfig configure(const Metadata &meta, unsigned capacity, unsigned batch);
} // namespace minfer::model::q35
