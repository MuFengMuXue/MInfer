#include "runtime/device.hpp"
#include "runtime/policy.hpp"

namespace minfer::core {

void check(hipError_t status, int id, const char* operation) {
    if (status == hipSuccess)
        return;
    std::string prefix = id < 0 ? "HIP " : "HIP " + std::to_string(id) + " ";
    throw std::runtime_error(prefix + operation + ": " + hipGetErrorString(status));
}

DeviceGuard::DeviceGuard() {
    check(hipGetDevice(&saved), -1, "save current device");
}

DeviceGuard::~DeviceGuard() {
    if (saved >= 0)
        (void)hipSetDevice(saved);
}

void DeviceGuard::restore() {
    if (saved >= 0) {
        check(hipSetDevice(saved), saved, "restore current device");
        saved = -1;
    }
}

std::array<DeviceInfo, 2> inspect_devices(std::size_t minimum_free) {
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if (status != hipErrorNoDevice)
        check(status, -1, "hipGetDeviceCount");
    check_count(count);

    DeviceGuard guard;
    std::array<DeviceInfo, 2> devices;
    for (int id : {0, 1}) {
        hipDeviceProp_t props{};
        check(hipGetDeviceProperties(&props, id), id, "properties");
        check(hipSetDevice(id), id, "select device");
        char pci[32]{};
        check(hipDeviceGetPCIBusId(pci, sizeof(pci), id), id, "PCI address");
        std::size_t free = 0, total = 0;
        check(hipMemGetInfo(&free, &total), id, "VRAM query");
        devices[id] = {props.name, props.gcnArchName, pci, props.multiProcessorCount,
                       props.warpSize, total, free};
        validate_device(id, devices[id], minimum_free);
    }
    if (devices[0].pci == devices[1].pci)
        throw std::runtime_error("HIP 0 and HIP 1 refer to the same PCI device " + devices[0].pci);
    guard.restore();
    return devices;
}

} // namespace minfer::core
