#pragma once

#include "minfer.hpp"
#include <cstdint>
#include <string>
#include <string_view>

namespace minfer::cli {

unsigned positive_number(std::string_view text);
uint64_t integer(std::string_view text);
std::string_view option_value(int &index, int argc, char **argv, std::string_view key);
std::string read_text(std::string_view path);

// Handles the value options shared by chat, ppl and bench.
bool parse_plan_value(std::string_view key, std::string_view value, minfer::PlanOptions &options);

} // namespace minfer::cli
