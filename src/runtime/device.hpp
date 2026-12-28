#pragma once

#include "minfer.hpp"
#include <hip/hip_runtime_api.h>

namespace minfer::core {

void check(hipError_t status, int id, const char* operation);
// HIP's current device belongs to the calling thread. Report restore failures
// on success and preserve the original exception during unwinding.
class DeviceGuard {
    int saved = -1;

public:
    DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    ~DeviceGuard();
    void restore();
};

std::array<DeviceInfo, 2> inspect_devices(std::size_t minimum_free);

} // namespace minfer::core
