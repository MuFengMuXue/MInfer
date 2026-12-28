#pragma once

#include "weights/loader.hpp"
#include <map>

namespace minfer::model {

struct ModelPlan;
using quant::Binding;

struct ResidentWeights {
    std::array<std::map<std::string, Binding>, 2> tensors;
    std::array<char *, 2> vram{};
    char *embeddings{};
    Link link{};

    ResidentWeights() = default;
    ResidentWeights(const ResidentWeights &) = delete;
    ResidentWeights &operator=(const ResidentWeights &) = delete;
    ~ResidentWeights();
};

Budget load(const ModelPlan &plan, PlanOptions options, ResidentWeights &resident,
            const std::function<void(const LoadProgress &)> &progress = {});

} // namespace minfer::model
