#pragma once

#include "minfer.hpp"

#include <filesystem>
#include <memory>

namespace minfer::cli {

// Loads the model with the interactive progress display shared by serve and chat.
std::unique_ptr<minfer::Model> load_model(const std::filesystem::path &path,
                                        const minfer::PlanOptions &plan);

} // namespace minfer::cli
