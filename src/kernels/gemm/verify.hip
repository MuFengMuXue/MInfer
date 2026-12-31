#include "kernels/gemm/verify.hpp"
#include "kernels/gemm/matrix.hip.hpp"

namespace minfer::quant {
namespace {
// One wave processes two weight rows. Both token dots use the same packed
// weight and scale. Replay the single-token eight FMA chains in the first wave.
__global__ __launch_bounds__(128) void verify_q8_kernel(Matrix w, Activations a,
                                                         Activations b, float *out) {
    constexpr unsigned blocks = 64;
    __shared__ float2 terms[2][4][blocks + 8];
    const unsigned tid = threadIdx.x, lane = tid % 64;
    const auto x = reinterpret_cast<const Int8Block *>(a.values)[lane];
    const auto y = reinterpret_cast<const Int8Block *>(b.values)[lane];
    const float xs = a.scales[lane], ys = b.scales[lane];
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned r = tid / 64 + i * 2;
        const unsigned row = blockIdx.x * 4 + r;
        const auto weight = w.load<Int8Block>(row, lane);
        const float scale = fp16(w.scales[size_t(row) * blocks + lane]);
        terms[0][r][lane] = make_float2(float(dot32(weight, x)), scale * xs);
        terms[1][r][lane] = make_float2(float(dot32(weight, y)), scale * ys);
    }
    __syncthreads();
    if (tid < 64) {
        const unsigned token = tid / 32, r = tid / 8 % 4, chain = tid % 8;
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float2 term = terms[token][r][chain + i * 8];
            sum = __fmaf_rn(term.x, term.y, sum);
        }
        sum = reduce<8>(sum);
        if (!chain)
            out[size_t(token) * w.rows + blockIdx.x * 4 + r] = sum;
    }
}
} // namespace

bool verify_q8_supported(const Binding &w) {
    return w.layout.type == Type::q8 && w.layout.k == 2048 && w.layout.rows % 4 == 0 &&
           dense_supported(w, 1);
}

hipError_t verify_q8(const Binding &w, Activations a, Activations b, float *out,
                     hipStream_t stream) {
    if (!verify_q8_supported(w) || !a.values || !a.scales || !b.values || !b.scales || !out ||
        reinterpret_cast<uintptr_t>(a.values) % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(b.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    Matrix m{w.payload, reinterpret_cast<const uint16_t *>(w.scales), unsigned(w.layout.rows),
             64, w.layout.payload_stride};
    verify_q8_kernel<<<m.rows / 4, 128, 0, stream>>>(m, a, b, out);
    return hipGetLastError();
}
} // namespace minfer::quant
