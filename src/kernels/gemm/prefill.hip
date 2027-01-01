#include "kernels/quant/activation.hip.hpp"
#include "kernels/quant/dot.hip.hpp"
#include "kernels/gemm/repacked.hip.hpp"
#include "kernels/gemm/scalar_q8.hip.hpp"
#include "kernels/common/reduction.hip.hpp"
#include <cstdlib>
#include <string_view>

namespace minfer::quant {
namespace {
constexpr unsigned rows = 64, columns = 64, workers = 256;

// One workgroup quantizes one 128-value stripe for several adjacent tokens.
// Store four consecutive 32-value blocks in [stripe][token] order without a
// transpose. Consecutive 128-thread groups keep each half-wave aligned to one
// 32-value quantization block while making the grouped stores contiguous.
template <unsigned TokensPerBlock>
__global__ __launch_bounds__(128 * TokensPerBlock)
void quantize_stripes(const float *input, Activations x, unsigned tokens, unsigned k) {
    const unsigned local = threadIdx.x & 127;
    const unsigned token = blockIdx.y * TokensPerBlock + threadIdx.x / 128;
    if (token >= tokens)
        return;
    const size_t src = size_t(token) * k + blockIdx.x * 128 + local;
    const size_t dst = (size_t(blockIdx.x) * tokens + token) * 128 + local;
    quantize_value(input[src], x, dst);
}

void launch_quantize_stripes(const float *input, Activations x, unsigned tokens, unsigned k,
                             hipStream_t stream) {
    constexpr unsigned tokens_per_block = 4;
    quantize_stripes<tokens_per_block>
        <<<dim3(k / 128, (tokens + tokens_per_block - 1) / tokens_per_block),
           128 * tokens_per_block, 0, stream>>>(input, x, tokens, k);
}

struct Stripe {
    Int8Block blocks[4];
    float scales[4];
};

struct Panel {
    Int8Block weights[rows][4];
    uint16_t scales[4][rows];
    Stripe inputs[columns];
};
static_assert(sizeof(Panel) <= 32768);

// Each thread owns all K blocks of its outputs. This changes the FP32
// summation order relative to the eight-lane GEMV and wide GEMM.
template <bool Striped, bool Mirror = false, bool PeerBf16 = false>
__global__ __launch_bounds__(workers, 2)
void independent_q8(const char *weights, size_t stride, const uint16_t *scales,
                    Activations x, float *out, unsigned blocks, float *peer = nullptr) {
    constexpr unsigned R = 8, C = 2, span = columns / C;
    __shared__ union {
        Panel data;
        float result[columns][rows + 4];
    } tile;
    const unsigned tid = threadIdx.x, sub = tid % 4, loader = tid / 4;
    const unsigned row = blockIdx.x * rows, col = blockIdx.y * columns;
    const unsigned first = tid / span * R, token = tid % span;
    const auto *w = reinterpret_cast<const Int8Block *>(weights + (row + loader) * stride);
    const auto *a = reinterpret_cast<const Int8Block *>(x.values);
    // Keep the next two 32-byte loads in vector registers across the K loop.
    using Packed = uint32_t __attribute__((ext_vector_type(8)));
    Packed next_w, next_x;
    uint16_t next_scale;
    float factor;
    auto load = [&](unsigned base) {
        next_w = __builtin_bit_cast(Packed, w[base + sub]);
        next_scale = scales[size_t(row + loader) * blocks + base + sub];
        const unsigned t = col + loader;
        const size_t i = Striped ? size_t(base) * gridDim.y * columns + t * 4 + sub
                                 : size_t(t) * blocks + base + sub;
        next_x = __builtin_bit_cast(Packed, a[i]);
        factor = x.scales[i];
    };
    float sums[R][C]{};
    load(0);
    for (unsigned base = 0; base < blocks; base += 4) {
        tile.data.weights[loader][sub] = __builtin_bit_cast(Int8Block, next_w);
        tile.data.scales[sub][loader] = next_scale;
        tile.data.inputs[loader].blocks[sub] = __builtin_bit_cast(Int8Block, next_x);
        tile.data.inputs[loader].scales[sub] = factor;
        __syncthreads();
        if (base + 4 < blocks)
            load(base + 4);
#pragma nounroll
        for (unsigned k = 0; k < 4; ++k) {
            Int8Block values[C];
            float dx[C];
#pragma unroll
            for (unsigned j = 0; j < C; ++j) {
                const auto &src = tile.data.inputs[token + j * span];
                values[j] = src.blocks[k];
                dx[j] = src.scales[k];
            }
#pragma unroll
            for (unsigned i = 0; i < R; ++i) {
                const auto packed = tile.data.weights[first + i][k];
                const float scale = fp16(tile.data.scales[k][first + i]);
#pragma unroll
                for (unsigned j = 0; j < C; ++j)
                    sums[i][j] += dot32(packed, values[j]) * (scale * dx[j]);
            }
        }
        __syncthreads();
    }
    // Transpose the thread-private results in the now unused input panel.
#pragma unroll
    for (unsigned j = 0; j < C; ++j) {
#pragma unroll
        for (unsigned i = 0; i < R; ++i)
            tile.result[token + j * span][first + i] = sums[i][j];
    }
    __syncthreads();
#pragma unroll
    for (unsigned offset = 0; offset < columns; offset += workers / rows) {
        const unsigned t = tid / rows + offset, r = tid % rows;
        const size_t i = size_t(col + t) * gridDim.x * rows + row + r;
        const float value = tile.result[t][r];
        out[i] = value;
        if constexpr (Mirror) {
            if constexpr (PeerBf16)
                reinterpret_cast<uint16_t *>(peer)[i] = pack_bf16(value);
            else
                peer[i] = value;
        }
    }
}

// Four adjacent lanes own the eight independent K streams of wide_q8.
// Lane j holds j and j+4 separately until the first level of the 4/2/1 tree.
constexpr unsigned paired_workers = 512, paired_cols = 32;
constexpr unsigned weight_entries = rows * 4, panel_entries = weight_entries + paired_cols * 4;
struct PairedPanel {
    uint4 lo[panel_entries], hi[panel_entries];
    float scale[panel_entries];

    __device__ Int8Block get(unsigned i) const {
        return __builtin_bit_cast(Int8Block, (Parts{lo[i], hi[i]}));
    }
    struct Parts { uint4 lo, hi; };
};

__global__ __launch_bounds__(paired_workers, 2)
void paired_q8(const char *weights, size_t stride, const uint16_t *scales,
               Activations x, float *out, unsigned blocks) {
    constexpr unsigned R = 4, C = 4;
    static_assert(rows == 64 && paired_cols == 32 && paired_workers == rows * paired_cols * 4 / (R * C));
    __shared__ union {
        PairedPanel data[2];
        float result[paired_cols][rows + 4];
    } tile;
    const unsigned tid = threadIdx.x, lane = tid % 4, loader = tid % weight_entries;
    // Visit up to four token tiles of one weight panel consecutively.
    const unsigned start = blockIdx.y / 4 * 4;
    const unsigned span = min(4u, gridDim.y - start);
    const unsigned index = (blockIdx.y - start) * gridDim.x + blockIdx.x;
    const unsigned row = index / span * rows, col = (start + index % span) * paired_cols;
    const unsigned first = tid / 32 * R, token = tid % 32 / 4;
    const unsigned wr = row + loader / 4;
    const auto *w = reinterpret_cast<const Int8Block *>(weights + wr * stride);
    const auto *a = reinterpret_cast<const Int8Block *>(x.values);
    // Four waves fetch weights, two fetch activations. All eight compute.
    using Packed = uint32_t __attribute__((ext_vector_type(8)));
    Packed next{};
    float scale{};
    auto load = [&](unsigned base) {
        if (tid < weight_entries) {
            next = __builtin_bit_cast(Packed, w[base + lane]);
            scale = fp16(scales[size_t(wr) * blocks + base + lane]);
        } else if (tid < panel_entries) {
            const size_t i = size_t(base) * gridDim.y * paired_cols + col * 4 + loader;
            next = __builtin_bit_cast(Packed, a[i]);
            scale = x.scales[i];
        }
    };
    float sums[2][R][C]{};
    load(0);
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += 4) {
        // The previous barrier released the other panel for reuse.
        auto &panel = tile.data[(base / 4) % 2];
        if (tid < panel_entries) {
            const auto parts = __builtin_bit_cast(PairedPanel::Parts, next);
            panel.lo[tid] = parts.lo;
            panel.hi[tid] = parts.hi;
            panel.scale[tid] = scale;
        }
        __syncthreads();
        const unsigned ahead = base + 4;
        if (ahead < blocks)
            load(ahead);
#pragma unroll
        for (unsigned j = 0; j < C; j += 2) {
            const unsigned u = weight_entries + (token + j * 8) * 4 + lane;
            const auto x0 = panel.get(u), x1 = panel.get(u + 32);
            const float d0 = panel.scale[u], d1 = panel.scale[u + 32];
#pragma unroll
            for (unsigned i = 0; i < R; ++i) {
                const unsigned v = (first + i) * 4 + lane;
                const auto b = panel.get(v);
                const float d = panel.scale[v];
                sums[0][i][j] += dot32(b, x0) * (d * d0);
                sums[0][i][j + 1] += dot32(b, x1) * (d * d1);
            }
        }
        // Alternate accumulators without indexing a register array at runtime.
#pragma unroll
        for (unsigned i = 0; i < R; ++i) {
#pragma unroll
            for (unsigned j = 0; j < C; ++j) {
                float v = sums[0][i][j];
                sums[0][i][j] = sums[1][i][j];
                sums[1][i][j] = v;
            }
        }
    }
    // K is divisible by 256. After an even number of swaps the low half is first.
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < C; ++j) {
#pragma unroll
        for (unsigned i = 0; i < R; ++i) {
            float v = sums[0][i][j] + sums[1][i][j];
            v += dpp_source<0x4e>(v);
            v += dpp_source<0xb1>(v);
            if (!lane)
                tile.result[token + j * 8][first + i] = v;
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned offset = 0; offset < paired_cols; offset += paired_workers / rows) {
        const unsigned t = tid / rows + offset, r = tid % rows;
        out[size_t(col + t) * gridDim.x * rows + row + r] = tile.result[t][r];
    }
}

enum class Schedule { standard, row, stripe, paired, invalid };

Schedule schedule() {
    const char *env = std::getenv("MINFER_Q8_PREFILL");
    const std::string_view mode = env ? env : "stripe";
    if (mode == "standard")
        return Schedule::standard;
    if (mode == "row")
        return Schedule::row;
    if (mode == "stripe")
        return Schedule::stripe;
    if (mode == "paired")
        return Schedule::paired;
    return Schedule::invalid;
}

bool repacked_enabled(Type type) {
    const char *env = std::getenv("MINFER_REPACK_GEMM");
    if (!env)
        return type == Type::q8 || type == Type::iq4;
    const std::string_view mode(env);
    if (mode == "0")
        return false;
    if (mode == "iq4")
        return type == Type::iq4;
    if (mode == "q8")
        return type == Type::q8;
    return type == Type::q8 || type == Type::iq4;
}

template <Type T, int CW, int TN, int NRL, bool Mirror, bool PeerBf16, int Rows = 64>
void launch_repacked(const Binding &w, const Activations &x, float *out, float *peer,
                     unsigned tokens, hipStream_t stream) {
    const auto &l = w.layout;
    const repacked::WRow row{w.payload, reinterpret_cast<const uint16_t *>(w.scales),
                             unsigned(l.rows), unsigned(l.k / 32), size_t(l.payload_stride)};
    const unsigned rows = (unsigned(l.rows) + Rows - 1) / Rows;
    const unsigned cols = (tokens + CW * TN - 1) / (CW * TN);
    repacked::dense_gemm<T, CW, TN, NRL, Mirror, PeerBf16, false, repacked::WRow, Rows>
        <<<dim3(rows, cols), dim3(CW, NRL), 0, stream>>>(
        row, x.values, x.scales, out, peer, tokens, {}, nullptr, 0, 0);
}

// Each workgroup covers 256 rows. The 27B matrices require smaller
// cache slices so that both 8704 and 5120 rows are covered exactly.
// IQ4_NL GDN/GQA projections reuse the same prefill path and scratch space.
unsigned scalar_ffn_row_blocks(const QuantLayout &l, unsigned max_tokens) {
    if ((l.rows == 6144 && l.k == 4096) || (l.rows == 4096 && l.k == 6144))
        return repacked::local_q8_row_blocks;
    if (max_tokens >= 512 &&
        ((l.rows == 8704 && l.k == 5120) || (l.rows == 5120 && l.k == 8704) ||
         (l.rows == 8192 && l.k == 5120) || (l.rows == 6144 && l.k == 5120) ||
         (l.rows == 512 && l.k == 5120) || (l.rows == 5120 && l.k == 3072)))
        return 2;
    if (max_tokens >= 512) {
        // Muse-Glimmer 1.5 30B dense projections. 9984 = 39 * 256 so two
        // row groups do not divide; three groups fit exactly.
        if (l.rows == 9984 && l.k == 6656)
            return 3;
        if (((l.rows == 2048 && l.k == 6656) || (l.rows == 6656 && l.k == 9984) ||
             (l.rows == 6656 && l.k == 2048)))
            return 2;
    }
    return 0;
}

bool scalar_ffn_shape(const Binding &w, unsigned max_tokens) {
    static const bool q8 = [] {
        const char *e = std::getenv("MINFER_Q8_FFN_SCALAR");
        return !e || std::string_view(e) != "0";
    }();
    static const bool iq4 = [] {
        const char *e = std::getenv("MINFER_IQ4_FFN_SCALAR");
        return !e || std::string_view(e) != "0";
    }();
    const auto &l = w.layout;
    // IQ4_NL has to amortize both the codebook expansion and the transpose.
    if (l.type == Type::iq4) {
        if (!iq4 || max_tokens < 512 || l.lut != Codebook::iq4nl || l.payload_bytes != l.k / 2)
            return false;
    } else if (l.type != Type::q8 || !q8 || l.payload_bytes != l.k) {
        return false;
    }
    return scalar_ffn_row_blocks(l, max_tokens) && l.scale == Scale::fp16 &&
           l.scale_stride == l.k / 16 && l.payload_stride >= l.payload_bytes &&
           l.payload_stride % 16 == 0;
}

hipError_t launch_scalar_ffn(const Binding &w, Activations x, float *out, unsigned tokens,
                            hipStream_t stream, std::span<char> workspace,
                            uint16_t *peer = nullptr, float *peer_f32 = nullptr) {
    const auto &l = w.layout;
    const unsigned rows = unsigned(l.rows), blocks = unsigned(l.k / 32);
    if ((peer && peer_f32) ||
        !workspace.data() || workspace.size() < size_t(rows) * l.k * 34 / 32 ||
        reinterpret_cast<uintptr_t>(workspace.data()) % 16 ||
        reinterpret_cast<uintptr_t>(x.values) % 64 ||
        reinterpret_cast<uintptr_t>(x.scales) % 8 || !tokens || tokens > 4096 || tokens % 32)
        return hipErrorInvalidValue;
    char *payload = workspace.data();
    auto *scales = reinterpret_cast<uint16_t *>(payload + size_t(rows) * l.k);
    const repacked::WRow src{w.payload, reinterpret_cast<const uint16_t *>(w.scales),
                             rows, blocks, size_t(l.payload_stride)};
    if (l.type == Type::iq4)
        repacked::transpose_q8<Type::iq4><<<dim3((blocks + 15) / 16, rows / 16), dim3(16, 16), 0, stream>>>(
            src, reinterpret_cast<uint4 *>(payload), scales);
    else
        repacked::transpose_q8<Type::q8><<<dim3(blocks / 8, rows / 16), dim3(16, 16), 0, stream>>>(
            src, reinterpret_cast<uint4 *>(payload), scales);
    if (const auto error = hipGetLastError(); error != hipSuccess)
        return error;
    const repacked::WRow packed{payload, scales, rows, blocks, 0};
    const unsigned row_blocks = scalar_ffn_row_blocks(l, tokens);
    const dim3 grid(row_blocks, tokens / 32, rows / (256 * row_blocks));
    if (peer_f32)
        repacked::dense_q8_scalar_peer_f32<true><<<grid, 256, 0, stream>>>(
            packed, x.values, x.scales, out, tokens, peer_f32);
    else if (peer)
        repacked::dense_q8_scalar_peer<true><<<grid, 256, 0, stream>>>(
            packed, x.values, x.scales, out, tokens, peer);
    else
        repacked::dense_q8_scalar<true><<<grid, 256, 0, stream>>>(
            packed, x.values, x.scales, out, tokens);
    return hipGetLastError();
}

template <unsigned TokensPerBlock>
__global__ __launch_bounds__(128 * TokensPerBlock)
void swiglu_quantize_repacked(const float *gate, const float *up, Activations hidden,
                              unsigned tokens, unsigned rows) {
    const unsigned group = blockIdx.x, lane = threadIdx.x & 127;
    const unsigned token = blockIdx.y * TokensPerBlock + threadIdx.x / 128;
    if (token >= tokens)
        return;
    const unsigned row = group * 128 + lane;
    const float value = swiglu_value(gate[size_t(token) * rows + row],
                                     up[size_t(token) * rows + row]);
    const size_t i = (size_t(group) * tokens + token) * 128 + lane;
    quantize_value(value, hidden, i);
}
} // namespace

size_t scalar_ffn_workspace(const Binding &w, unsigned max_tokens) {
    if (!scalar_ffn_shape(w, max_tokens))
        return 0;
    return size_t(w.layout.rows) * w.layout.k * 34 / 32;
}

bool repacked_supported(const Binding &w, unsigned tokens) {
    const auto &l = w.layout;
    if (!tokens || tokens > 4096 || !l.k || l.k > UINT32_MAX || !l.rows || l.rows > INT32_MAX)
        return false;
    if (!repacked_enabled(l.type))
        return false;
    const size_t payload = l.type == Type::q8 ? l.k : l.k / 2;
    return tokens >= 32 && l.k % 128 == 0 && l.rows % 4 == 0 && l.scale == Scale::fp16 &&
           l.scale_stride == l.k / 16 && l.payload_bytes == payload &&
           l.payload_stride >= l.payload_bytes && l.payload_stride % 16 == 0;
}

// Input and output checks are shared by both the paired and reuse paths.
static hipError_t check_repacked(const Binding &w, Activations tmp, float *out,
                                 unsigned tokens, float *peer, bool peer_bf16) {
    const auto &l = w.layout;
    if (!tokens || tokens > 4096 || !l.k || l.k > UINT32_MAX || !l.rows || l.rows > INT32_MAX)
        return hipErrorInvalidValue;
    if ((peer_bf16 && !peer) || !repacked_supported(w, tokens))
        return hipErrorNotSupported;
    if (!tmp.values || !tmp.scales || !out || !w.payload || !w.scales ||
        reinterpret_cast<uintptr_t>(tmp.values) % alignof(uint4) != 0 ||
        reinterpret_cast<uintptr_t>(tmp.scales) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(w.payload) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(w.scales) % 2 != 0 ||
        reinterpret_cast<uintptr_t>(out) % 16 != 0 ||
        (peer && reinterpret_cast<uintptr_t>(peer) % 16 != 0))
        return hipErrorInvalidValue;
    return hipSuccess;
}

static bool peer_stripe_enabled() {
    const char *stripe = std::getenv("MINFER_Q8_PEER_STRIPE");
    return stripe && std::string_view(stripe) == "1";
}

static hipError_t dispatch_repacked(const Binding &w, Activations tmp, float *out,
                                    unsigned tokens, hipStream_t stream, float *peer, bool peer_bf16) {
    const auto &l = w.layout;
    if (peer && l.type == Type::q8 && tokens >= 128 && tokens % columns == 0 &&
        l.rows >= rows && l.rows % rows == 0) {
        if (peer_stripe_enabled()) {
            const dim3 grid(l.rows / rows, tokens / columns);
            const auto *scales = reinterpret_cast<const uint16_t *>(w.scales);
            if (peer_bf16)
                independent_q8<true, true, true><<<grid, workers, 0, stream>>>(
                    w.payload, l.payload_stride, scales, tmp, out, l.k / 32, peer);
            else
                independent_q8<true, true><<<grid, workers, 0, stream>>>(
                    w.payload, l.payload_stride, scales, tmp, out, l.k / 32, peer);
            return hipGetLastError();
        }
    }
    const unsigned row_tiles = (unsigned(l.rows) + 63) / 64;
    const bool starved = tokens < 128 || (tokens <= 512 && row_tiles <= 32);
    auto launch = [&]<Type T>() {
        auto select = [&]<bool Mirror, bool Bf16>() {
            if (starved) {
                launch_repacked<T, 32, 1, 8, Mirror, Bf16>(w, tmp, out, peer, tokens, stream);
                return;
            }
            if constexpr (T == Type::q8) {
                // Short grids can leave a partially filled final 60-CU wave.
                // A 48-row tile has lower per-block cost; use it only when the
                // wave count does not increase.
                static const int forced_rows = [] {
                    const char *e = std::getenv("MINFER_Q8_PREFILL_ROWS");
                    if (!e)
                        return 0;
                    if (std::string_view(e) == "48")
                        return 48;
                    if (std::string_view(e) == "64")
                        return 64;
                    throw std::invalid_argument("MINFER_Q8_PREFILL_ROWS must be 48 or 64");
                }();
                // A 96-token tile keeps the fused BF16 peer write and needs
                // no transpose workspace. Respect explicit row overrides.
                if constexpr (Mirror && Bf16) {
                    if (!forced_rows && l.k == 2048 && l.rows == 2048 &&
                        (tokens == 2048 || tokens == 4096)) {
                        launch_repacked<T, 32, 3, 8, true, true>(w, tmp, out, peer, tokens, stream);
                        return;
                    }
                }
                constexpr unsigned cus = 60;
                const uint64_t cols = (tokens + 127) / 128;
                const uint64_t waves64 =
                    ((uint64_t(l.rows) + 63) / 64 * cols + cus - 1) / cus;
                const uint64_t waves48 =
                    ((uint64_t(l.rows) + 47) / 48 * cols + cus - 1) / cus;
                if (forced_rows == 48 || (forced_rows != 64 && waves48 <= waves64)) {
                    launch_repacked<T, 64, 2, 4, Mirror, Bf16, 48>(w, tmp, out, peer, tokens,
                                                                      stream);
                    return;
                }
            }
            launch_repacked<T, 64, 2, 4, Mirror, Bf16>(w, tmp, out, peer, tokens, stream);
        };
        if (!peer)
            select.template operator()<false, false>();
        else if (peer_bf16)
            select.template operator()<true, true>();
        else
            select.template operator()<true, false>();
        return hipGetLastError();
    };
    if (l.type == Type::q8)
        return launch.template operator()<Type::q8>();
    return launch.template operator()<Type::iq4>();
}

hipError_t project_repacked(const Binding &w, const float *input, Activations tmp,
                            float *out, unsigned tokens, hipStream_t stream, float *peer,
                            bool peer_bf16) {
    if (!input)
        return hipErrorInvalidValue;
    auto status = check_repacked(w, tmp, out, tokens, peer, peer_bf16);
    if (status != hipSuccess)
        return status;
    status = quantize_repacked(input, tmp, tokens, w.layout.k, stream);
    if (status != hipSuccess)
        return status;
    return dispatch_repacked(w, tmp, out, tokens, stream, peer, peer_bf16);
}

hipError_t matmul_repacked(const Binding &w, Activations x, float *out, unsigned tokens,
                           hipStream_t stream, float *peer, bool peer_bf16,
                           std::span<char> workspace) {
    const auto status = check_repacked(w, x, out, tokens, peer, peer_bf16);
    if (status != hipSuccess)
        return status;

    // On gfx906 only large, full tiles amortize the temporary weight transpose.
    // Restrict the path to measured local and BF16 peer shapes.
    const auto &l = w.layout;
    const auto scalar_bytes = scalar_ffn_workspace(w, tokens);
    if (scalar_bytes && tokens >= 32 && tokens <= 4096 &&
        tokens % 32 == 0 && workspace.size() >= scalar_bytes &&
        reinterpret_cast<uintptr_t>(workspace.data()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(x.values) % 64 == 0 &&
        reinterpret_cast<uintptr_t>(x.scales) % 8 == 0) {
        return launch_scalar_ffn(w, x, out, tokens, stream, workspace,
                                (peer && peer_bf16) ? reinterpret_cast<uint16_t *>(peer) : nullptr,
                                (peer && !peer_bf16) ? peer : nullptr);
    }
    const bool local = !peer && (l.rows == 4096 || l.rows == 6144);
    const bool mirror = peer && peer_bf16 && l.rows == 2048;
    if ((local || mirror) && l.type == Type::q8 && (tokens == 2048 || tokens == 4096) &&
        l.k == 2048 && workspace.size() >= l.rows * l.k * 34 / 32 &&
        reinterpret_cast<uintptr_t>(workspace.data()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(x.values) % 64 == 0 &&
        reinterpret_cast<uintptr_t>(x.scales) % 8 == 0 && !std::getenv("MINFER_Q8_PREFILL_ROWS")) {
        // Disabling the schedule restores the previous dispatch for both sizes.
        const char *env = std::getenv("MINFER_Q8_PREFILL_ASM");
        const bool scheduled = !env || std::string_view(env) != "0";
        if ((!scheduled && (mirror || tokens == 2048)) || (mirror && peer_stripe_enabled()))
            return dispatch_repacked(w, x, out, tokens, stream, peer, peer_bf16);
        const unsigned rows = l.rows, blocks = l.k / 32;
        auto *payload = workspace.data();
        auto *scales = reinterpret_cast<uint16_t *>(payload + l.rows * l.k);
        const repacked::WRow src{w.payload, reinterpret_cast<const uint16_t *>(w.scales),
                                  rows, blocks, size_t(l.payload_stride)};
        repacked::transpose_q8<Type::q8><<<dim3(blocks / 8, rows / 16), dim3(16, 16), 0, stream>>>(
            src, reinterpret_cast<uint4 *>(payload), scales);
        if (const auto error = hipGetLastError(); error != hipSuccess)
            return error;
        const repacked::WRow packed{payload, scales, rows, blocks, 0};
        if (mirror) {
            repacked::dense_q8_scalar<true, true><<<dim3(16, tokens / 32), 128, 0, stream>>>(
                packed, x.values, x.scales, out, tokens, reinterpret_cast<uint16_t *>(peer));
            return hipGetLastError();
        }
        const dim3 grid(repacked::local_q8_row_blocks, tokens / 32, rows / 2048);
        if (scheduled && rows == 6144 && tokens == 4096)
            repacked::dense_q8_scalar<true, false, true><<<grid, 256, 0, stream>>>(
                packed, x.values, x.scales, out, tokens);
        else if (scheduled)
            repacked::dense_q8_scalar<true><<<grid, 256, 0, stream>>>(
                packed, x.values, x.scales, out, tokens);
        else
            repacked::dense_q8_scalar<false><<<grid, 256, 0, stream>>>(
                packed, x.values, x.scales, out, tokens);
        return hipGetLastError();
    }
    return dispatch_repacked(w, x, out, tokens, stream, peer, peer_bf16);
}

hipError_t matmul_repacked_mixer(const Binding &w, Activations x, Activations low_out,
                                 float *injection, unsigned low_width, unsigned groups,
                                 unsigned tokens, hipStream_t stream) {
    const auto &l = w.layout;
    if (!repacked_supported(w, tokens) || (l.type != Type::q8 && l.type != Type::iq4))
        return hipErrorNotSupported;
    if (!x.values || !x.scales || !low_out.values || !low_out.scales || !injection)
        return hipErrorInvalidValue;
    if (!low_width || low_width % 128 || l.rows != low_width + groups || !groups || groups > 64)
        return hipErrorNotSupported;
    if (reinterpret_cast<uintptr_t>(x.values) % alignof(uint4) != 0 ||
        reinterpret_cast<uintptr_t>(x.scales) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(low_out.values) % alignof(uint4) != 0 ||
        reinterpret_cast<uintptr_t>(low_out.scales) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(injection) % alignof(float) != 0 ||
        reinterpret_cast<uintptr_t>(w.payload) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(w.scales) % 2 != 0)
        return hipErrorInvalidValue;
    const repacked::WRow row{w.payload, reinterpret_cast<const uint16_t *>(w.scales),
                             unsigned(l.rows), unsigned(l.k / 32), size_t(l.payload_stride)};
    const unsigned row_tiles = (unsigned(l.rows) + 63) / 64;
    // A narrow mixer can leave most CUs idle even above 512 tokens.
    // Switch to 32-token tiles while the 128-token grid is still small.
    const bool starved = tokens < 128 || (tokens <= 512 && row_tiles <= 32) ||
                         (tokens <= 1024 && row_tiles <= 5);
    // On 60 CUs the five row tiles fit twelve token tiles per round.
    // Shorten the K=8192 workgroups only if the grid needs no extra round.
    constexpr unsigned cus = 60;
    const auto rounds = [&](unsigned cols) { return (cols * row_tiles + cus - 1) / cus; };
    const unsigned cols96 = (tokens + 95) / 96;
    const unsigned cols128 = (tokens + 127) / 128;
    const bool use96 = l.k == 8192 && low_width == 256 && groups == 4 &&
                       rounds(cols96) == rounds(cols128);
    auto launch = [&]<Type T>() {
        if (starved) {
            const unsigned cols = (tokens + 31) / 32;
            repacked::dense_gemm<T, 32, 1, 8, false, false, true><<<dim3(row_tiles, cols), dim3(32, 8), 0, stream>>>(
                row, x.values, x.scales, nullptr, nullptr, tokens, low_out, injection, low_width,
                groups);
        } else if (use96) {
            repacked::dense_gemm<T, 32, 3, 8, false, false, true>
                <<<dim3(row_tiles, cols96), dim3(32, 8), 0, stream>>>(
                    row, x.values, x.scales, nullptr, nullptr, tokens, low_out, injection, low_width,
                    groups);
        } else {
            repacked::dense_gemm<T, 64, 2, 4, false, false, true><<<dim3(row_tiles, cols128), dim3(64, 4), 0, stream>>>(
                row, x.values, x.scales, nullptr, nullptr, tokens, low_out, injection, low_width,
                groups);
        }
        return hipGetLastError();
    };
    if (l.type == Type::q8)
        return launch.template operator()<Type::q8>();
    return launch.template operator()<Type::iq4>();
}

bool token_major_projection_supported(const Binding &w, unsigned tokens) {
    return tokens && tokens < 128 && !repacked_supported(w, tokens) && dense_supported(w, tokens);
}

hipError_t project_quantized(const Binding &w, const float *input, Activations tmp,
                             float *out, unsigned tokens, hipStream_t stream, float *peer,
                             bool peer_bf16) {
    const auto &l = w.layout;
    if (!tokens || tokens > 4096 || !l.k || l.k > UINT32_MAX || !l.rows || l.rows > INT32_MAX)
        return hipErrorInvalidValue;
    if (auto status = project_repacked(w, input, tmp, out, tokens, stream, peer, peer_bf16);
        status != hipErrorNotSupported)
        return status;
    if (peer)
        return hipErrorNotSupported;

    // Keep the stripe format private to this producer/consumer pair. No
    // fallback may consume striped scratch as ordinary row-major activations.
    Schedule mode = Schedule::standard;
    if (l.type == Type::q8 && tokens >= 128 && tokens % paired_cols == 0 &&
        l.rows >= 2048 && l.rows % rows == 0 && l.k >= 2048 && l.k % 128 == 0) {
        static const auto selected = schedule();
        if (selected == Schedule::invalid)
            return hipErrorInvalidValue;
        const bool aligned = selected == Schedule::paired ? l.k % 256 == 0 : tokens % columns == 0;
        if (aligned && !std::getenv("MINFER_Q8_TILE"))
            mode = selected;
    }
    if (mode == Schedule::standard) {
        const auto status = quantize(input, tmp, tokens, l.k, stream);
        return status == hipSuccess ? matmul(w, tmp, out, tokens, stream) : status;
    }
    if (!input || !tmp.values || !tmp.scales || !out || !w.payload || !w.scales ||
        l.scale != Scale::fp16 || l.scale_stride != l.k / 16 || l.payload_bytes != l.k ||
        l.payload_stride < l.k || l.payload_stride % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(tmp.values) % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(w.payload) % alignof(Int8Block) ||
        reinterpret_cast<uintptr_t>(w.scales) % alignof(uint16_t))
        return hipErrorInvalidValue;

    const dim3 grid(l.rows / rows, tokens / columns);
    const auto *scales = reinterpret_cast<const uint16_t *>(w.scales);
    if (mode == Schedule::stripe || mode == Schedule::paired) {
        launch_quantize_stripes(input, tmp, tokens, l.k, stream);
        if (auto status = hipGetLastError(); status != hipSuccess)
            return status;
        if (mode == Schedule::paired) {
            paired_q8<<<dim3(l.rows / rows, tokens / paired_cols), paired_workers, 0, stream>>>(
                w.payload, l.payload_stride, scales, tmp, out, l.k / 32);
            return hipGetLastError();
        }
        independent_q8<true><<<grid, workers, 0, stream>>>(
            w.payload, l.payload_stride, scales, tmp, out, l.k / 32);
    } else {
        if (auto status = quantize(input, tmp, tokens, l.k, stream); status != hipSuccess)
            return status;
        independent_q8<false><<<grid, workers, 0, stream>>>(
            w.payload, l.payload_stride, scales, tmp, out, l.k / 32);
    }
    return hipGetLastError();
}

hipError_t quantize_repacked(const float *input, Activations x, unsigned tokens, unsigned k,
                             hipStream_t stream) {
    if (!input || !x.values || !x.scales || !tokens || tokens > 4096 || !k || k % 128 ||
        k > UINT32_MAX)
        return hipErrorInvalidValue;
    launch_quantize_stripes(input, x, tokens, k, stream);
    return hipGetLastError();
}

hipError_t dense_swiglu_repacked(const Binding &gate, const Binding &up, Activations input,
                                 Activations hidden, unsigned tokens, hipStream_t stream,
                                 float *gate_out, float *up_out, std::span<char> workspace) {
    const auto &a = gate.layout, &b = up.layout;
    if (!repacked_supported(gate, tokens) || !repacked_supported(up, tokens))
        return hipErrorNotSupported;
    if (a.type != b.type || (a.type != Type::q8 && a.type != Type::iq4) ||
        a.rows != b.rows || a.k != b.k || !a.rows || a.rows % 128 != 0 ||
        !gate.payload || !up.payload || !gate.scales || !up.scales ||
        !input.values || !input.scales || !hidden.values || !hidden.scales ||
        reinterpret_cast<uintptr_t>(gate.payload) % 16 ||
        reinterpret_cast<uintptr_t>(up.payload) % 16 ||
        reinterpret_cast<uintptr_t>(gate.scales) % alignof(uint16_t) ||
        reinterpret_cast<uintptr_t>(up.scales) % alignof(uint16_t) ||
        reinterpret_cast<uintptr_t>(input.values) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(input.scales) % alignof(float) ||
        reinterpret_cast<uintptr_t>(hidden.values) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(hidden.scales) % alignof(float))
        return hipErrorNotSupported;
    const auto scalar_bytes = scalar_ffn_workspace(gate, tokens);
    if (gate_out && up_out && scalar_bytes && scalar_bytes == scalar_ffn_workspace(up, tokens) &&
        a.rows > a.k && tokens >= 32 && tokens <= 4096 && tokens % 32 == 0 &&
        workspace.size() >= scalar_bytes &&
        reinterpret_cast<uintptr_t>(workspace.data()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(input.values) % 64 == 0 &&
        reinterpret_cast<uintptr_t>(input.scales) % 8 == 0 &&
        reinterpret_cast<uintptr_t>(gate_out) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(up_out) % 16 == 0) {
        auto status = launch_scalar_ffn(gate, input, gate_out, tokens, stream, workspace);
        if (status != hipSuccess)
            return status;
        status = launch_scalar_ffn(up, input, up_out, tokens, stream, workspace);
        if (status != hipSuccess)
            return status;
        constexpr unsigned tokens_per_block = 4;
        swiglu_quantize_repacked<tokens_per_block>
            <<<dim3(unsigned(a.rows) / 128, (tokens + tokens_per_block - 1) / tokens_per_block),
               128 * tokens_per_block, 0, stream>>>(
                gate_out, up_out, hidden, tokens, unsigned(a.rows));
        return hipGetLastError();
    }
    const repacked::WRow gw{gate.payload, reinterpret_cast<const uint16_t *>(gate.scales),
                            unsigned(a.rows), unsigned(a.k / 32), size_t(a.payload_stride)};
    const repacked::WRow uw{up.payload, reinterpret_cast<const uint16_t *>(up.scales),
                            unsigned(b.rows), unsigned(b.k / 32), size_t(b.payload_stride)};
    // Preserve weight reuse on full tiles. A short suffix costs less as
    // one or two 32-token tiles than padding it to another 128-token tile.
    const unsigned rows = unsigned(a.rows) / 32;
    const unsigned tail = tokens % 128;
    const unsigned wide = rows * ((tokens + 127) / 128) < 60 ? 0 :
                          tail <= 64 ? tokens - tail : tokens;
    auto launch = [&]<Type T>() {
        using Panel = repacked::GateUpPanel;
        if (wide) {
            repacked::dense_gemm<T, 64, 2, 4, false, false, false, Panel>
                <<<dim3(rows, (wide + 127) / 128), dim3(64, 4), 0, stream>>>(
                    Panel{gw, uw, 0}, input.values, input.scales, nullptr, nullptr, tokens,
                    hidden, nullptr, 0, 0);
            const auto status = hipGetLastError();
            if (status != hipSuccess)
                return status;
        }
        if (wide == tokens)
            return hipSuccess;
        repacked::dense_gemm<T, 32, 1, 8, false, false, false, Panel>
            <<<dim3(rows, (tokens - wide + 31) / 32), dim3(32, 8), 0, stream>>>(
                Panel{gw, uw, wide}, input.values, input.scales, nullptr, nullptr, tokens,
                hidden, nullptr, 0, 0);
        return hipGetLastError();
    };
    if (a.type == Type::q8)
        return launch.template operator()<Type::q8>();
    return launch.template operator()<Type::iq4>();
}

bool repacked_moe_gate_supported(const Binding &gate, const Binding &up, unsigned experts,
                                 unsigned tokens, unsigned slots, unsigned repeat,
                                 const ExpertTile *tiles, Activations input, Activations hidden) {
    const auto &a = gate.layout, &b = up.layout;
    if (!repacked_enabled(a.type) || a.type != b.type ||
        (a.type != Type::q8 && a.type != Type::iq4))
        return false;
    if (!experts || !tokens || !slots || !repeat || tokens > 4096 || slots % repeat ||
        slots <= experts ||
        a.k != b.k || a.rows != b.rows || !a.rows || a.rows % experts || a.rows % 64 ||
        a.k % 128 || a.scale != Scale::fp16 || a.scale_stride != a.k / 16 ||
        b.scale != Scale::fp16 || b.scale_stride != b.k / 16 ||
        a.payload_bytes != (a.type == Type::q8 ? a.k : a.k / 2) ||
        b.payload_bytes != a.payload_bytes || a.payload_stride < a.payload_bytes ||
        b.payload_stride < b.payload_bytes || a.payload_stride % 16 || b.payload_stride % 16 ||
        !tiles || !gate.payload || !gate.scales || !up.payload || !up.scales ||
        !input.values || !input.scales || !hidden.values || !hidden.scales ||
        reinterpret_cast<uintptr_t>(gate.payload) % 16 ||
        reinterpret_cast<uintptr_t>(up.payload) % 16 ||
        reinterpret_cast<uintptr_t>(gate.scales) % 2 ||
        reinterpret_cast<uintptr_t>(up.scales) % 2 ||
        size_t(a.rows) * a.payload_stride > UINT32_MAX ||
        size_t(b.rows) * b.payload_stride > UINT32_MAX ||
        size_t(a.rows) * (a.k / 32) > UINT32_MAX ||
        size_t(tokens) * a.k > UINT32_MAX ||
        reinterpret_cast<uintptr_t>(input.values) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(input.scales) % alignof(float) ||
        reinterpret_cast<uintptr_t>(hidden.values) % alignof(float))
        return false;
    const unsigned expert_rows = unsigned(a.rows / experts);
    return expert_rows >= 64 && expert_rows % 64 == 0;
}

hipError_t grouped_swiglu_repacked(const Binding &gate, const Binding &up, Activations input,
                                   Activations hidden, const unsigned *ids, const unsigned *order,
                                   unsigned experts, unsigned slots, unsigned repeat,
                                   const ExpertTile *tiles, unsigned tokens, hipStream_t stream,
                                   bool split_tail, bool sorted) {
    if (!ids || !order || !repacked_moe_gate_supported(gate, up, experts, tokens, slots, repeat,
                                                       tiles, input, hidden))
        return hipErrorNotSupported;
    const auto &a = gate.layout;
    const unsigned expert_rows = unsigned(a.rows / experts);
    const repacked::WRow gw{gate.payload, reinterpret_cast<const uint16_t *>(gate.scales),
                            unsigned(a.rows), unsigned(a.k / 32), size_t(a.payload_stride)};
    const auto &bl = up.layout;
    const repacked::WRow uw{up.payload, reinterpret_cast<const uint16_t *>(up.scales),
                            unsigned(bl.rows), unsigned(bl.k / 32), size_t(bl.payload_stride)};
    const unsigned rows = expert_rows / 64;
    const unsigned columns = repacked_tile_columns(slots, experts);
    if (sorted && (a.type != Type::iq4 || columns != 64 || !split_tail ||
                   experts > 256 || slots > ExpertTile::slot_mask))
        return hipErrorInvalidValue;
    const unsigned cap_a = repacked_tile_a_capacity(slots, experts, columns);
    const ExpertTile *table_a = tiles;
    const ExpertTile *table_b = tiles + cap_a;
    const ExpertTile *table_c = tiles + cap_a + experts;
    auto launch = [&]<Type T, bool Sorted = false, bool Tp2 = false>() {
        const unsigned small_rows = expert_rows / 32;
        if (columns == 64) {
            repacked::moe_gate_up128<T, Sorted, Tp2><<<dim3(rows, cap_a), 256, 0, stream>>>(
                gw, uw, input.values, input.scales, ids, order, table_a, hidden, repeat,
                expert_rows, tokens);
            repacked::moe_gate_up64<T, 32, 2, false, Sorted><<<dim3(small_rows, experts), 256, 0, stream>>>(
                gw, uw, input.values, input.scales, ids, order, table_b, hidden, repeat,
                expert_rows, tokens);
            if (T == Type::iq4 && split_tail) {
                repacked::moe_gate_up64<T, 16, 3, true, Sorted><<<dim3(small_rows, experts), 256, 0, stream>>>(
                    gw, uw, input.values, input.scales, ids, order, table_c, hidden, repeat,
                    expert_rows, tokens);
            } else {
                repacked::moe_gate_up64<T, 16, 3><<<dim3(small_rows, experts), 256, 0, stream>>>(
                    gw, uw, input.values, input.scales, ids, order, table_c, hidden, repeat,
                    expert_rows, tokens);
            }
        } else if (columns == 32) {
            repacked::moe_gate_up64<T, 32, 2><<<dim3(small_rows, cap_a), 256, 0, stream>>>(
                gw, uw, input.values, input.scales, ids, order, table_a, hidden, repeat,
                expert_rows, tokens);
            repacked::moe_gate_up64<T, 16, 3><<<dim3(small_rows, experts), 256, 0, stream>>>(
                gw, uw, input.values, input.scales, ids, order, table_b, hidden, repeat,
                expert_rows, tokens);
        } else {
            repacked::moe_gate_up64<T, 16, 3><<<dim3(small_rows, cap_a), 256, 0, stream>>>(
                gw, uw, input.values, input.scales, ids, order, table_a, hidden, repeat,
                expert_rows, tokens);
            repacked::moe_gate_up64<T, 16, 3><<<dim3(small_rows, experts), 256, 0, stream>>>(
                gw, uw, input.values, input.scales, ids, order, table_b, hidden, repeat,
                expert_rows, tokens);
        }
        return hipGetLastError();
    };
    if (a.type == Type::q8)
        return launch.template operator()<Type::q8>();
    if (sorted && experts == 256 && expert_rows == 256 && a.k == 2048 && repeat == 8)
        return launch.template operator()<Type::iq4, true, true>();
    if (sorted)
        return launch.template operator()<Type::iq4, true>();
    return launch.template operator()<Type::iq4>();
}
bool down_repacked_supported(const Binding &down, unsigned experts, unsigned slots,
                             Activations hidden) {
    const auto &l = down.layout;
    if (!repacked_enabled(l.type) || (l.type != Type::q8 && l.type != Type::iq4))
        return false;
    if (!experts || !slots || !l.rows || l.rows % experts || l.rows > UINT32_MAX ||
        l.k % 128 || l.k > UINT32_MAX || (l.rows / experts) % 128 ||
        l.rows / experts > UINT32_MAX)
        return false;
    if (l.scale != Scale::fp16 || l.scale_stride != l.k / 16 ||
        l.payload_bytes != (l.type == Type::q8 ? l.k : l.k / 2) ||
        l.payload_stride < l.payload_bytes || l.payload_stride % 16 ||
        !down.payload || !down.scales || !hidden.values || !hidden.scales ||
        reinterpret_cast<uintptr_t>(down.payload) % 16 ||
        reinterpret_cast<uintptr_t>(down.scales) % 2 ||
        reinterpret_cast<uintptr_t>(hidden.values) % 16 ||
        reinterpret_cast<uintptr_t>(hidden.scales) % alignof(float) ||
        size_t(l.rows) * l.payload_stride > UINT32_MAX ||
        size_t(l.rows) * (l.k / 32) > UINT32_MAX ||
        size_t(slots) * l.k > UINT32_MAX)
        return false;
    return true;
}

hipError_t grouped_matmul_repacked(const Binding &down, Activations hidden, float *output,
                                   const unsigned *ids, const unsigned *order, unsigned experts,
                                   unsigned slots, const ExpertTile *tiles, hipStream_t stream,
                                   bool split_tail, DownSlice slice, bool sorted) {
    if (!ids || !order || !tiles || !output ||
        reinterpret_cast<uintptr_t>(output) % alignof(float4) ||
        !down_repacked_supported(down, experts, slots, hidden))
        return hipErrorNotSupported;
    const auto &l = down.layout;
    const unsigned expert_rows = unsigned(l.rows / experts);
    repacked::WRow wrow{down.payload, reinterpret_cast<const uint16_t *>(down.scales),
                        unsigned(l.rows), unsigned(l.k / 32), size_t(l.payload_stride)};
    const unsigned columns = repacked_tile_columns(slots, experts);
    const unsigned rows = slice.rows ? slice.rows : expert_rows;
    if (slice.first || slice.rows) {
        if (columns != 64 || slice.first % 128 || rows % 128 ||
            rows > expert_rows || slice.first > expert_rows - rows)
            return hipErrorNotSupported;
        // Shift the column origin, keeping the full expert and slot strides.
        wrow.payload += slice.first * wrow.stride;
        wrow.scales += size_t(slice.first) * wrow.blocks;
        output += slice.first;
    }
    if (sorted && (l.type != Type::iq4 || columns != 64 || !split_tail ||
                   experts > 256 || slots > ExpertTile::slot_mask))
        return hipErrorInvalidValue;
    const unsigned cap_a = repacked_tile_a_capacity(slots, experts, columns);
    const ExpertTile *table_a = tiles;
    const ExpertTile *table_b = tiles + cap_a;
    const ExpertTile *table_c = tiles + cap_a + experts;
    auto launch = [&]<Type T, bool Sorted = false, bool Tp2 = false>() {
        if (columns == 64) {
            repacked::moe_down128<T, Sorted, Tp2><<<dim3(rows / 128, cap_a), 256, 0, stream>>>(
                wrow, hidden.values, hidden.scales, ids, order, table_a, output, expert_rows);
            if (slice.first != 0)
                return hipGetLastError();
            repacked::moe_down64<T, 32, 2, false, Sorted, Tp2><<<dim3(expert_rows / 64, experts), 256, 0, stream>>>(
                wrow, hidden.values, hidden.scales, ids, order, table_b, output, expert_rows);
            if (T == Type::iq4 && split_tail) {
                repacked::moe_down64<T, 16, 3, true, Sorted, Tp2><<<dim3(expert_rows / 64, experts), 256, 0, stream>>>(
                    wrow, hidden.values, hidden.scales, ids, order, table_c, output, expert_rows);
            } else {
                repacked::moe_down64<T, 16, 3><<<dim3(expert_rows / 64, experts), 256, 0, stream>>>(
                    wrow, hidden.values, hidden.scales, ids, order, table_c, output, expert_rows);
            }
        } else if (columns == 32) {
            repacked::moe_down64<T, 32, 2><<<dim3(expert_rows / 64, cap_a), 256, 0, stream>>>(
                wrow, hidden.values, hidden.scales, ids, order, table_a, output, expert_rows);
            repacked::moe_down64<T, 16, 3><<<dim3(expert_rows / 64, experts), 256, 0, stream>>>(
                wrow, hidden.values, hidden.scales, ids, order, table_b, output, expert_rows);
        } else {
            repacked::moe_down64<T, 16, 3><<<dim3(expert_rows / 64, cap_a), 256, 0, stream>>>(
                wrow, hidden.values, hidden.scales, ids, order, table_a, output, expert_rows);
            repacked::moe_down64<T, 16, 3><<<dim3(expert_rows / 64, experts), 256, 0, stream>>>(
                wrow, hidden.values, hidden.scales, ids, order, table_b, output, expert_rows);
        }
        return hipGetLastError();
    };
    if (l.type == Type::q8)
        return launch.template operator()<Type::q8>();
    if (sorted && experts == 256 && expert_rows == 2048 && l.k == 256)
        return launch.template operator()<Type::iq4, true, true>();
    if (sorted)
        return launch.template operator()<Type::iq4, true>();
    return launch.template operator()<Type::iq4>();
}

} // namespace minfer::quant
