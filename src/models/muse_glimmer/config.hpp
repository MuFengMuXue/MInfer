#pragma once

#include "plan/hybrid.hpp"
#include "tokenizer/chat.hpp"

namespace minfer::model::muse_glimmer {
extern const Architecture architecture;
HybridConfig configure(const Metadata &, unsigned context, unsigned batch);
extern const ChatTemplate chat;
} // namespace minfer::model::muse_glimmer
