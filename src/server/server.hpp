#pragma once

#include <cstdint>
#include <string>

namespace minfer {
class Model;
}

namespace minfer::server {

struct Options {
    std::string host{"127.0.0.1"};
    int port{8080};
    std::string alias{"minfer"};
    uint64_t context{4096};
    uint64_t batch{2048};
    unsigned parallel{1};
    unsigned prefix_slots{0};
    bool prefix_messages{false};
};

int run(minfer::Model &model, const Options &options);

} // namespace minfer::server
