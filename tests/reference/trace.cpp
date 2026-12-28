#include "trace.hpp"
#include <array>
#include <iostream>
#include <limits>

int main() {
    try {
        reference::Trace trace{{}, 4, 1, 3};
        const std::array<float, 3> expected{0, 10, 20};
        auto actual = expected;
        auto fail = [&](unsigned index) {
            try {
                trace.check<float>("core", actual, expected, {0.001, 0.001});
            } catch (const std::runtime_error &e) {
                const std::string key = "blk.4.token.3.rank.1.core element=" + std::to_string(index);
                if (std::string_view(e.what()).starts_with(key))
                    return;
                throw;
            }
            throw std::logic_error("missed trace mismatch");
        };
        actual = {0.0009f, 10.01f, 20};
        trace.check<float>("core", actual, expected, {0.001, 0.001});
        actual = {0, 10.02f, 21};
        fail(1);
        actual[0] = std::numeric_limits<float>::quiet_NaN();
        fail(0);
        actual[0] = std::numeric_limits<float>::infinity();
        fail(0);
        actual = expected;
        actual[0] = -0.f;
        trace.strict = true;
        fail(0);
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
