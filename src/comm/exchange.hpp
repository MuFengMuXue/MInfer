#pragma once

#include "minfer.hpp"
#include <hip/hip_runtime_api.h>

namespace minfer::core {

// Each rank owns its stream, events and buffers. Staging is pinned and only
// required for host mode. The inbox is uncached VRAM for P2P.
struct ExchangePort {
    hipStream_t stream{};
    hipEvent_t sent{}, arrived{};
    unsigned* source{};
    unsigned* inbox{};
    unsigned* staging{};
};

// Both calls restore the caller's device. Select the consumer device explicitly.
// Submit both sends before either receive. Consumers run on the destination
// stream after receive. Drain both consumers before reusing this pair of slots.
void send_buffer(Link mode, int sender, const ExchangePort& from, const ExchangePort& to,
                 unsigned words);
void receive_buffer(Link mode, int receiver, const ExchangePort& from, const ExchangePort& to,
                    unsigned words);

} // namespace minfer::core
