#pragma once

#include "plan/hybrid.hpp"
#include "tokenizer/chat.hpp"

namespace minfer::model::gemma4 {
extern const Architecture architecture;
HybridConfig configure(const Metadata &, unsigned context, unsigned batch);
extern const ChatTemplate chat;
} // namespace minfer::model::gemma4
