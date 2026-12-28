#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <span>
#include <sstream>
#include <string_view>
#include <type_traits>

namespace reference {

struct Tolerance {
    double absolute, relative;
};

struct Trace {
    std::filesystem::path directory;
    unsigned layer, rank, token;
    bool strict = false;

    template <class T>
    void check(std::string_view op, std::span<const T> actual, std::span<const T> expected,
               Tolerance tolerance = {}) const {
        const auto key = "blk." + std::to_string(layer) + ".token." + std::to_string(token) + ".rank." +
                         std::to_string(rank) + "." + std::string(op);
        if (actual.size() != expected.size())
            throw std::runtime_error(key + " size mismatch");
        if (!directory.empty()) {
            std::ofstream file;
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.open(directory / (key + (sizeof(T) == 4 ? ".f32" : ".i8")), std::ios::binary);
            file.write(reinterpret_cast<const char *>(actual.data()), actual.size_bytes());
            file.close();
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            double a = actual[i], e = expected[i];
            bool equal = a == e;
            if constexpr (std::is_same_v<T, float>) {
                const bool bits =
                    std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]);
                const double bound = tolerance.absolute + tolerance.relative * std::abs(e);
                equal =
                    std::isfinite(a) && std::isfinite(e) && (strict ? bits : std::abs(a - e) <= bound);
            }
            if (!equal) {
                std::ostringstream error;
                error << std::setprecision(10) << key << " element=" << i << " expected=" << e
                      << " actual=" << a << " abs_error=" << std::abs(a - e);
                throw std::runtime_error(error.str());
            }
        }
    }
};
} // namespace reference
