#include "plan/hybrid.hpp"
#include "models/gemma4/config.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/qwen35/chat.hpp"
#include "models/qwen4_moe/chat.hpp"
#include "models/qwen35/config.hpp"
#include "models/qwen4_moe/config.hpp"
#include "weights/gguf.hpp"

namespace minfer::model {
namespace {
struct Definition {
    const Architecture &arch;
    const ChatTemplate &chat;
    HybridConfig (*configure)(const Metadata &, unsigned, unsigned);
};

constexpr Definition models[] = {
    {muse_glimmer::architecture, muse_glimmer::chat, muse_glimmer::configure},
    {gemma4::architecture, gemma4::chat, gemma4::configure},
    {q4::architecture, q4::chat, q4::configure},
    {q35::architecture, q35::chat, q35::configure},
    {q35::architecture_27b, q35::chat, q35::configure_27b},
};

const Definition *find_definition(std::string_view name) {
    for (const auto &model : models)
        if (name == model.arch.name)
            return &model;
    return nullptr;
}
} // namespace

const ChatTemplate &chat_template(const Metadata &meta) {
    const auto it = meta.strings.find("general.architecture");
    if (it != meta.strings.end())
        if (const auto *model = find_definition(it->second))
            return model->chat;
    // Standalone vocabulary fixtures historically use the Qwen4 template.
    return q4::chat;
}

const Architecture &architecture(const Metadata &meta) {
    const auto it = meta.strings.find("general.architecture");
    if (it == meta.strings.end() || it->second.empty())
        throw std::runtime_error("missing general.architecture");
    if (it->second == "qwen35" && meta.number("qwen35.embedding_length") == q35::architecture_27b.hidden)
        return q35::architecture_27b;
    if (const auto *model = find_definition(it->second))
        return model->arch;
    throw std::runtime_error("unsupported GGUF architecture: " + it->second);
}

HybridConfig configure_hybrid(const Architecture &arch, const Metadata &meta, unsigned context,
                              unsigned batch) {
    for (const auto &model : models)
        if (&arch == &model.arch && model.configure)
            return model.configure(meta, context, batch);
    throw std::logic_error("no executor for " + std::string(arch.name));
}

const Architecture &quartz_reference_architecture() {
    return q4::architecture;
}
} // namespace minfer::model
