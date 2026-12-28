#include "cli/options.hpp"

#include <charconv>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace minfer::cli {

unsigned positive_number(std::string_view text) {
    unsigned value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !value)
        throw std::invalid_argument("expected a positive integer");
    return value;
}

uint64_t integer(std::string_view text) {
    uint64_t value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("invalid integer: " + std::string(text));
    return value;
}

std::string_view option_value(int &index, int argc, char **argv, std::string_view key) {
    if (++index == argc || !*argv[index])
        throw std::invalid_argument("missing value for " + std::string(key));
    return argv[index];
}

std::string read_text(std::string_view path) {
    std::ifstream file(std::string(path), std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open " + std::string(path));
    std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (text.empty())
        throw std::invalid_argument("empty input file");
    return text;
}

bool parse_plan_value(std::string_view key, std::string_view value, minfer::PlanOptions &options) {
    if (key == "--ple") {
        if (!options.ple.empty())
            throw std::invalid_argument("unknown or repeated option " + std::string(key));
        options.ple = value;
        return true;
    }
    if (key == "--context") {
        options.context = positive_number(value);
        return true;
    }
    if (key == "--batch") {
        options.batch = positive_number(value);
        return true;
    }
    return false;
}

} // namespace minfer::cli
