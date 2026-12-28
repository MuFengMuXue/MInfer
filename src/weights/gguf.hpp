#pragma once

#include "plan/architecture.hpp"
#include <map>

namespace minfer::model {

struct Metadata {
    std::map<std::string, std::string> strings;
    std::map<std::string, uint64_t> numbers;
    std::map<std::string, double> reals;
    std::map<std::string, std::vector<uint64_t>> arrays;
    std::vector<std::string> tokens, merges;
    uint64_t number(const std::string &key) const;
};

struct Shard {
    Metadata meta;
    std::vector<Tensor> tensors;
};

Shard parse_gguf(const std::filesystem::path &path, unsigned shard, bool vocab_only = false);

struct ModelPlan {
    const Architecture &arch;
    Metadata meta;
    std::vector<std::filesystem::path> files;
    std::vector<Weight> weights;
    std::vector<RowStack> stacks{};
};

ModelPlan open_model(const std::filesystem::path &first, const std::filesystem::path &ple = {});

} // namespace minfer::model
