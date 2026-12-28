#pragma once

#include <hip/hip_runtime.h>

namespace minfer::attention {
namespace {
// One block, 16 wave64s, each owning a contiguous slice. Prefix counts
// place groups in chronological order independently of wave scheduling.
__global__ __launch_bounds__(1024, 1) void pack_groups(const uint8_t *flags, unsigned *ids,
                                                       unsigned position, const unsigned *device) {
    const unsigned groups = ((device ? *device : position) + 1) / 4;
    const unsigned chunk = (groups + 15) / 16;
    const unsigned wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const unsigned start = wave * chunk, end = min(groups, start + chunk);
    unsigned count = 0;
    for (unsigned p = start + lane; p < end; p += 64)
        count += flags[p] != 0;
    for (unsigned d = 32; d; d /= 2)
        count += __shfl_xor(count, d, 64);
    __shared__ unsigned counts[16];
    if (!lane)
        counts[wave] = count;
    __syncthreads();
    unsigned offset = 0;
    for (unsigned w = 0; w < wave; ++w)
        offset += counts[w];
    for (unsigned base = start; base < end; base += 64) {
        const unsigned p = base + lane;
        const bool live = p < end && flags[p];
        const auto bits = __ballot(live);
        if (live)
            ids[offset + __popcll(bits & ((1ULL << lane) - 1))] = p;
        offset += __popcll(bits);
    }
}
} // namespace
} // namespace minfer::attention
