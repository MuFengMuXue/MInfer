#include "kernels/gemm/verify.hpp"
#include "kernels/gemm/matrix.hip.hpp"

namespace minfer::quant {
namespace {
// Share each weight load across all tokens. Preserve the eight single-token
// FMA chains and their reduction order for every output.
template<unsigned Tokens>
__global__ __launch_bounds__(128) void verify_q8_kernel(Matrix w, Activations a, float *out) {
    constexpr unsigned blocks = 64;
    __shared__ float2 terms[Tokens][4][blocks + 8];
    const unsigned tid = threadIdx.x, lane = tid % 64;
    Int8Block weights[2];
    float scales[2];
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned row = blockIdx.x * 4 + tid / 64 + i * 2;
        weights[i] = w.load<Int8Block>(row, lane);
        scales[i] = fp16(w.scales[size_t(row) * blocks + lane]);
    }
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
        const unsigned idx = t * blocks + lane;
        const auto x = reinterpret_cast<const Int8Block *>(a.values)[idx];
        const float xs = a.scales[idx];
#pragma unroll
        for (unsigned i = 0; i < 2; ++i)
            terms[t][tid / 64 + i * 2][lane] = make_float2(float(dot32(weights[i], x)), scales[i] * xs);
    }
    __syncthreads();
    for (unsigned j = tid; j < Tokens * 32; j += 128) {
        const unsigned token = j / 32, r = j / 8 % 4, chain = j % 8;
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

hipError_t verify_q8(const Binding &w, Activations a, unsigned tokens, float *out,
                     hipStream_t stream) {
    if (!verify_q8_supported(w) || !a.values || !a.scales || !out ||
        reinterpret_cast<uintptr_t>(a.values) % alignof(Int8Block))
        return hipErrorInvalidValue;
    Matrix m{w.payload, reinterpret_cast<const uint16_t *>(w.scales), unsigned(w.layout.rows),
             64, w.layout.payload_stride};
    switch (tokens) {
    case 2: verify_q8_kernel<2><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 3: verify_q8_kernel<3><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 4: verify_q8_kernel<4><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 5: verify_q8_kernel<5><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 6: verify_q8_kernel<6><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 7: verify_q8_kernel<7><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    case 8: verify_q8_kernel<8><<<m.rows / 4, 128, 0, stream>>>(m, a, out); break;
    default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
} // namespace minfer::quant
