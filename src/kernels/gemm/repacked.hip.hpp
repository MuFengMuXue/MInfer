#pragma once
// Experimental dense Q8_0/IQ4_NL GEMM using the llama.cpp-minfer20 repacked
// activation-group layout and 64-row / BN-token thread tiling. The weight
// layout is the two-plane layout already produced by model::upload; the new
// part is grouped activations [K/128][token][128] (values) with
// [K/128][token][4] FP32 scales and the LDS/thread mapping.
#include "kernels/common/bf16.hip.hpp"
#include "kernels/quant/dot.hip.hpp"
#include "kernels/quant/activation.hip.hpp"
#include "kernels/common/swiglu.hip.hpp"
#include <type_traits>

namespace minfer::quant {
namespace repacked {

template <int CW>
__device__ __forceinline__ int swizzle(int lr) {
    if constexpr (CW == 64) {
        const int n = lr >> 6;
        int tx = lr & 63;
        tx ^= (tx >> 5) << 4;
        return (n << 6) | tx;
    } else if constexpr (CW == 32) {
        const int n = lr >> 5;
        int tx = lr & 31;
        tx ^= (tx >> 4) << 3;
        return (n << 5) | tx;
    } else {
        return lr;
    }
}

struct XRow {
    uint4 q[4][2];
    uint4 pad;
};

struct WRow {
    const char *payload;
    const uint16_t *scales;
    unsigned rows, blocks;
    size_t stride;
};

template <Type T>
__device__ __forceinline__ void load_weight(const WRow &w, unsigned row, unsigned sb,
                                             uint4 &lo, uint4 &hi, uint16_t &d) {
    d = 0;
    lo = make_uint4(0, 0, 0, 0);
    hi = lo;
    if (row >= w.rows || sb >= w.blocks)
        return;
    const auto *rowp = reinterpret_cast<const char *>(w.payload) + size_t(row) * w.stride;
    if constexpr (T == Type::q8) {
        const auto *q = reinterpret_cast<const uint4 *>(rowp);
        lo = q[2 * sb];
        hi = q[2 * sb + 1];
    } else {
        const auto raw = *reinterpret_cast<const uint4 *>(rowp + size_t(sb) * 16);
        auto packed = __builtin_bit_cast(Nibbles, raw);
        const auto values = QuantTraits<Type::iq4>::unpack(packed);
        lo = make_uint4(values.words[0], values.words[1], values.words[2], values.words[3]);
        hi = make_uint4(values.words[4], values.words[5], values.words[6], values.words[7]);
    }
    d = w.scales[size_t(row) * w.blocks + sb];
}

__device__ __forceinline__ void load_activation(const int8_t *values, const float *scales,
                                                 unsigned n_tokens, unsigned group, unsigned token,
                                                 unsigned lk, uint4 &q0, uint4 &q1, float &d) {
    q0 = make_uint4(0, 0, 0, 0);
    q1 = q0;
    d = 0.f;
    if (token >= n_tokens)
        return;
    const size_t block = (size_t(group) * n_tokens + token) * 4 + lk;
    const auto *qv = reinterpret_cast<const uint4 *>(values) + block * 2;
    q0 = qv[0];
    q1 = qv[1];
    d = scales[block];
}

// Use one 64-row panel for two matching 32-row SwiGLU projections.
// first_token offsets a narrow tail without changing the activation strides.
struct GateUpPanel {
    WRow gate, up;
    unsigned first_token;
};

template <Type T, int CW, int TN, int NRL, bool Mirror = false, bool PeerBf16 = false,
          bool Mixer = false, class Panel = WRow, int Rows = 64>
__global__ __launch_bounds__(CW * NRL, 2)
void dense_gemm(Panel panel, const int8_t *xvals, const float *xscales, float *out, float *peer,
                unsigned tokens, Activations low_out, float *injection, unsigned low_width,
                unsigned groups) {
    constexpr int BK = 4;
    constexpr int BN = CW * TN;
    constexpr int NROW = Rows / NRL;
    constexpr int NTHREADS = CW * NRL;
    constexpr int W_ELM = Rows * BK;
    constexpr int ScaleRows = (Rows + 7) / 8 * 8;
    constexpr int OutRows = Rows <= 16 ? 16 : Rows <= 32 ? 32 : 64;
    constexpr int X_ELM = BN * BK;
    constexpr int X_EPT = (X_ELM + NTHREADS - 1) / NTHREADS;
    constexpr bool fused = std::is_same_v<Panel, GateUpPanel>;
    static_assert(Rows > 0 && Rows <= 64 && Rows % NRL == 0 && Rows % 4 == 0);
    static_assert(Rows * BK <= NTHREADS);
    static_assert(!fused || (!Mixer && !Mirror && Rows == 64));

    union Smem {
        struct {
            uint4 wlo[Rows][BK];
            uint4 whi[Rows][BK];
            uint16_t wd[BK][ScaleRows];
            XRow xq[BN];
            float xd[BN][BK + 1];
        } g;
        float out[BN][OutRows];
    };
    __shared__ Smem sm;

    const unsigned tid = threadIdx.y * CW + threadIdx.x;
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned wlr = tid / BK;
    const WRow w = [&] {
        if constexpr (fused)
            return wlr < 32 ? panel.gate : panel.up;
        else
            return panel;
    }();
    // Adjacent blocks share a weight panel across up to 512 activation
    // columns (four 128-token tiles or eight 64-token tiles).
    constexpr bool grouped = T == Type::q8 && BN >= 64;
    constexpr unsigned group = BN == 64 ? 8 : 4;
    unsigned row0 = blockIdx.x * Rows, tok0 = blockIdx.y * BN;
    if constexpr (grouped) {
        const unsigned start = blockIdx.y / group * group;
        const unsigned span = min(group, gridDim.y - start);
        const unsigned index = (blockIdx.y - start) * gridDim.x + blockIdx.x;
        row0 = index / span * Rows;
        tok0 = (start + index % span) * BN;
    }
    if constexpr (fused) {
        row0 /= 2;
        tok0 += panel.first_token;
    }
    const unsigned n_groups = w.blocks / BK;

    float acc[NROW][TN]{};

    uint4 pwlo{}, pwhi{};
    uint16_t pwd{};
    uint4 pxq0[X_EPT]{}, pxq1[X_EPT]{};
    float pxd[X_EPT]{};
    const unsigned wlk = tid % BK;
    const unsigned wrow = row0 + (fused ? wlr % 32 : wlr);
    const bool wvalid = wrow < w.rows && tid < W_ELM;
    const char *wrowp = reinterpret_cast<const char *>(w.payload) + size_t(wrow) * w.stride;
    const uint16_t *wsrow = w.scales + size_t(wrow) * w.blocks;

    unsigned xlr[X_EPT]{}, xlk[X_EPT]{};
    size_t xbase[X_EPT]{};
    bool xvalid[X_EPT]{};
#pragma unroll
    for (int i = 0; i < X_EPT; ++i) {
        const unsigned e = tid + i * NTHREADS;
        xlr[i] = e / BK;
        xlk[i] = e % BK;
        const unsigned token = tok0 + xlr[i];
        xvalid[i] = e < X_ELM && token < tokens;
        xbase[i] = size_t(token) * BK + xlk[i];
    }
    const size_t xstep = size_t(tokens) * BK;

    auto prefetch = [&](const unsigned g) {
        if constexpr (W_ELM == NTHREADS) {
            const unsigned sb = g * BK + wlk;
            if (wvalid && sb < w.blocks) {
                if constexpr (T == Type::q8) {
                    const auto *q = reinterpret_cast<const uint4 *>(wrowp);
                    pwlo = q[2 * sb];
                    pwhi = q[2 * sb + 1];
                } else {
                    pwlo = *reinterpret_cast<const uint4 *>(wrowp + size_t(sb) * 16);
                }
                pwd = wsrow[sb];
            } else {
                pwlo = make_uint4(0, 0, 0, 0);
                pwhi = pwlo;
                pwd = 0;
            }
        } else if (tid < W_ELM) {
            load_weight<T>(w, wrow, g * BK + wlk, pwlo, pwhi, pwd);
        }
#pragma unroll
        for (int i = 0; i < X_EPT; ++i) {
            const unsigned e = tid + i * NTHREADS;
            if constexpr (X_ELM >= NTHREADS) {
                if constexpr (X_EPT * NTHREADS > X_ELM) {
                    if (e >= X_ELM)
                        continue;
                }
            } else if (e >= X_ELM) {
                continue;
            }
            const size_t block = xbase[i] + size_t(g) * xstep;
            if (xvalid[i]) {
                const auto *qv = reinterpret_cast<const uint4 *>(xvals) + block * 2;
                pxq0[i] = qv[0];
                pxq1[i] = qv[1];
                pxd[i] = xscales[block];
            } else {
                pxq0[i] = make_uint4(0, 0, 0, 0);
                pxq1[i] = pxq0[i];
                pxd[i] = 0.f;
            }
        }
    };
    auto store = [&]() {
        if constexpr (W_ELM == NTHREADS) {
            if constexpr (T == Type::iq4) {
                // Keep only the packed 16 bytes live across the preceding K step.
                const auto values = QuantTraits<T>::unpack(__builtin_bit_cast(Nibbles, pwlo));
                sm.g.wlo[wlr][wlk] = make_uint4(values.words[0], values.words[1],
                                                values.words[2], values.words[3]);
                sm.g.whi[wlr][wlk] = make_uint4(values.words[4], values.words[5],
                                                values.words[6], values.words[7]);
            } else {
                sm.g.wlo[wlr][wlk] = pwlo;
                sm.g.whi[wlr][wlk] = pwhi;
            }
            sm.g.wd[wlk][wlr] = pwd;
        } else if (tid < W_ELM) {
            sm.g.wlo[wlr][wlk] = pwlo;
            sm.g.whi[wlr][wlk] = pwhi;
            sm.g.wd[wlk][wlr] = pwd;
        }
#pragma unroll
        for (int i = 0; i < X_EPT; ++i) {
            const unsigned e = tid + i * NTHREADS;
            if constexpr (X_ELM >= NTHREADS) {
                if constexpr (X_EPT * NTHREADS > X_ELM) {
                    if (e >= X_ELM)
                        continue;
                }
            } else if (e >= X_ELM) {
                continue;
            }
            const int sx = swizzle<CW>(xlr[i]);
            sm.g.xq[sx].q[xlk[i]][0] = pxq0[i];
            sm.g.xq[sx].q[xlk[i]][1] = pxq1[i];
            sm.g.xd[sx][xlk[i]] = pxd[i];
        }
    };

    prefetch(0);
    for (unsigned g = 0; g < n_groups; ++g) {
        store();
        __syncthreads();
        if (g + 1 < n_groups)
            prefetch(g + 1);
        const int sxc0 = swizzle<CW>(tx);
#pragma unroll 1
        for (int kk = 0; kk < BK; ++kk) {
            int xq32[TN][8];
            float dx[TN];
#pragma unroll
            for (int n = 0; n < TN; ++n) {
                const int xcol = sxc0 + n * CW;
                const uint4 q0 = sm.g.xq[xcol].q[kk][0];
                const uint4 q1 = sm.g.xq[xcol].q[kk][1];
                dx[n] = sm.g.xd[xcol][kk];
                xq32[n][0] = int(q0.x); xq32[n][1] = int(q0.y);
                xq32[n][2] = int(q0.z); xq32[n][3] = int(q0.w);
                xq32[n][4] = int(q1.x); xq32[n][5] = int(q1.y);
                xq32[n][6] = int(q1.z); xq32[n][7] = int(q1.w);
            }
            const int rb = ty * NROW;
            uint4 wlo = sm.g.wlo[rb][kk], whi = sm.g.whi[rb][kk];
            const auto *dp = reinterpret_cast<const uint4 *>(&sm.g.wd[kk][rb]);
#pragma unroll
            for (int g = 0; g < NROW; g += 8) {
                const uint4 dh4 = dp[g / 8];
                const auto *scales = reinterpret_cast<const uint16_t *>(&dh4);
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int r = g + rr;
                    if (r >= NROW)
                        break;
                    const uint4 lo = wlo, hi = whi;
                    if (r + 1 < NROW) {
                        wlo = sm.g.wlo[rb + r + 1][kk];
                        whi = sm.g.whi[rb + r + 1][kk];
                    }
                    const float d = fp16(scales[rr]);
#pragma unroll
                    for (int n = 0; n < TN; ++n) {
                        int isum = 0;
                        isum = __builtin_amdgcn_sdot4(int(lo.x), xq32[n][0], isum, false);
                        isum = __builtin_amdgcn_sdot4(int(hi.x), xq32[n][4], isum, false);
                        isum = __builtin_amdgcn_sdot4(int(lo.y), xq32[n][1], isum, false);
                        isum = __builtin_amdgcn_sdot4(int(hi.y), xq32[n][5], isum, false);
                        isum = __builtin_amdgcn_sdot4(int(lo.z), xq32[n][2], isum, false);
                        isum = __builtin_amdgcn_sdot4(int(hi.z), xq32[n][6], isum, false);
                        isum = __builtin_amdgcn_sdot4(int(lo.w), xq32[n][3], isum, false);
                        isum = __builtin_amdgcn_sdot4(int(hi.w), xq32[n][7], isum, false);
                        acc[r][n] += (float) isum * (d * dx[n]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Store the 64xBN tile to LDS, then write contiguous float4 chunks for
    // each token so both local and peer stores are coalesced. Rotate
    // float4 groups across banks without changing order within a vector.
    auto bank = [](unsigned token, unsigned row) {
        if constexpr (grouped || fused)
            return row ^ ((token % (OutRows / 4)) * 4);
        else
            return row;
    };
#pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int tok = tx + n * CW;
#pragma unroll
        for (int r = 0; r < NROW; ++r)
            sm.out[tok][bank(tok, ty * NROW + r)] = acc[r][n];
    }
    __syncthreads();
    if constexpr (fused) {
        // Each half-wave owns one complete quantization group.
        for (unsigned i = tid; i < BN * 32; i += NTHREADS) {
            const unsigned lt = i / 32, lane = i % 32;
            const unsigned tok = tok0 + lt;
            if (tok >= tokens)
                continue;
            const float gate = sm.out[lt][bank(lt, lane)];
            const float up = sm.out[lt][bank(lt, lane + 32)];
            const size_t idx = (size_t(row0 / 128) * tokens + tok) * 128 + row0 % 128 + lane;
            quantize_value(swiglu_value(gate, up), low_out, idx);
        }
        return;
    }
    if constexpr (Mixer) {
        if (row0 >= low_width) {
            const unsigned jbase = row0 - low_width;
            const unsigned inj_rows = min(64u, w.rows - row0);
            for (unsigned idx = tid; idx < BN * inj_rows; idx += NTHREADS) {
                const unsigned lt = idx / inj_rows, j = idx % inj_rows;
                const unsigned tok = tok0 + lt;
                if (tok >= tokens)
                    continue;
                const unsigned first = bank(lt, j);
                injection[size_t(tok) * groups + jbase + j] = sm.out[lt][first] / groups;
            }
        } else {
            const unsigned q = row0 / 128;
            const unsigned subbase = (row0 % 128) / 32;
            constexpr int LPG = (BN * 2 < NTHREADS) ? NTHREADS / (BN * 2) : 1;
            constexpr int VPT = 32 / LPG;
            static_assert(LPG == 1 || LPG == 4, "unexpected mixer quantization split");
            for (unsigned idx = tid; idx < BN * 2 * LPG; idx += NTHREADS) {
                const unsigned grp = idx / LPG, lane = idx % LPG;
                const unsigned lt = grp >> 1, half = grp & 1;
                const unsigned tok = tok0 + lt;
                if (tok >= tokens)
                    continue;
                float vals[VPT];
                float peak = 0.f;
#pragma unroll
                for (unsigned r = 0; r < VPT; ++r) {
                    const unsigned first = bank(lt, half * 32 + lane * VPT + r);
                    const float x = sm.out[lt][first] / groups;
                    const float y = x * (1.f / (1.f + expf(-x)));
                    vals[r] = y;
                    peak = fmaxf(peak, fabsf(y));
                }
                if constexpr (LPG == 4) {
                    peak = fmaxf(peak, __shfl_xor(peak, 1));
                    peak = fmaxf(peak, __shfl_xor(peak, 2));
                }
                const float scale = peak / 127.0f;
                const unsigned block = (q * tokens + tok) * 4 + subbase + half;
                if (lane == 0)
                    low_out.scales[block] = scale;
                int8_t *dst = low_out.values + size_t(block) * 32 + lane * VPT;
                if (scale == 0) {
#pragma unroll
                    for (unsigned c = 0; c < VPT / 4; ++c)
                        reinterpret_cast<uint32_t *>(dst)[c] = 0;
                } else {
#pragma unroll
                    for (unsigned c = 0; c < VPT / 4; ++c) {
                        uint32_t word = 0;
#pragma unroll
                        for (unsigned r = 0; r < 4; ++r) {
                            const int8_t qv = int8_t(roundf(vals[c * 4 + r] / scale));
                            word |= uint32_t(uint8_t(qv)) << (8 * r);
                        }
                        reinterpret_cast<uint32_t *>(dst)[c] = word;
                    }
                }
            }
        }
        return;
    }
    constexpr unsigned NVEC = BN * (Rows / 4);
    for (unsigned idx = tid; idx < NVEC; idx += NTHREADS) {
        const unsigned lt = idx / (Rows / 4), rg = idx % (Rows / 4);
        const unsigned tok = tok0 + lt;
        const unsigned r = row0 + rg * 4;
        if (tok >= tokens || r >= w.rows)
            continue;
        const unsigned first = bank(lt, rg * 4);
        const float4 v = make_float4(sm.out[lt][first], sm.out[lt][first + 1],
                                     sm.out[lt][first + 2], sm.out[lt][first + 3]);
        *reinterpret_cast<float4 *>(out + size_t(tok) * w.rows + r) = v;
        if constexpr (Mirror) {
            if (peer) {
                if constexpr (PeerBf16) {
                    const uint2 h = make_uint2(
                        unsigned(pack_bf16(v.x)) | (unsigned(pack_bf16(v.y)) << 16),
                        unsigned(pack_bf16(v.z)) | (unsigned(pack_bf16(v.w)) << 16));
                    *reinterpret_cast<uint2 *>(reinterpret_cast<unsigned short *>(peer) +
                                               size_t(tok) * w.rows + r) = h;
                } else {
                    *reinterpret_cast<float4 *>(peer + size_t(tok) * w.rows + r) = v;
                }
            }
        }
    }
}

// Fused MoE Gate/Up kernel: one block owns 64 output dimensions (gate+up)
// and BN=64 routed slots. Threads are 32 columns x 16 row-groups (4 rows per
// thread, two columns per thread). Weights are IQ4_NL/Q8_0 two-plane rows;
// activations are the grouped [K/128][token][128] layout.
template <Type T, int CW = 32, int TN = 2, int NRL = 8, int MinBlocks = 2>
__global__ __launch_bounds__(CW * NRL, MinBlocks)
void moe_gate_up(WRow gate, WRow up, const int8_t *xvals, const float *xscales,
                 const unsigned *ids, const unsigned *order, const ExpertTile *tiles,
                 Activations hidden, unsigned repeat, unsigned expert_rows,
                 unsigned n_tokens) {
    constexpr int BK = 4;
    constexpr int BN = CW * TN;
    constexpr int NROW = 64 / NRL;
    constexpr int NTHREADS = CW * NRL;
    constexpr int W_ELM = 64 * BK;
    constexpr int X_ELM = BN * BK;
    static_assert(NTHREADS >= W_ELM && NTHREADS >= X_ELM, "unexpected MoE block geometry");

    union Smem {
        struct {
            uint4 wlo[64][BK], whi[64][BK], ulo[64][BK], uhi[64][BK];
            uint16_t wd[BK][64], ud[BK][64];
            XRow xq[BN];
            float xd[BN][BK + 1];
            unsigned tok[BN];
        } g;
        float out[BN][64];
    };
    __shared__ Smem sm;

    const auto tile = tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned tid = threadIdx.y * CW + threadIdx.x;
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned row0 = blockIdx.x * 64;
    if (row0 >= expert_rows)
        return;
    const unsigned expert = ids[order[tile.first]];
    const unsigned n_groups = gate.blocks / BK;

    if (tid < BN) {
        sm.g.tok[tid] = tid < tile.count ? order[tile.first + tid] / repeat : UINT32_MAX;
    }
    __syncthreads();

    const unsigned wlr = tid / BK, wlk = tid % BK;
    const unsigned local_row = row0 + wlr;
    const unsigned wrow = expert * expert_rows + local_row;
    const bool wvalid = local_row < expert_rows && wrow < gate.rows;
    const char *gp = reinterpret_cast<const char *>(gate.payload) + size_t(wrow) * gate.stride;
    const char *up_ptr = reinterpret_cast<const char *>(up.payload) + size_t(wrow) * up.stride;
    const uint16_t *gs = gate.scales + size_t(wrow) * gate.blocks;
    const uint16_t *us = up.scales + size_t(wrow) * up.blocks;

    const unsigned col = tid / BK, lk = tid % BK;
    const unsigned token = tid < X_ELM ? sm.g.tok[col] : UINT32_MAX;
    const bool xvalid = tid < X_ELM && col < tile.count && token != UINT32_MAX;
    const size_t xbase = size_t(token) * BK + lk;
    const size_t xstep = size_t(n_tokens) * BK;

    float acc[NROW][TN]{};
    float accg[NROW][TN]{};

    uint4 pw_lo{}, pw_hi{}, pu_lo{}, pu_hi{};
    uint16_t pw_d{}, pu_d{};
    uint4 pxq0{}, pxq1{};
    float pxd{};

    auto prefetch = [&](const unsigned g) {
        const unsigned sb = g * BK + wlk;
        if (tid < W_ELM && wvalid && sb < gate.blocks) {
            if constexpr (T == Type::q8) {
                const auto *q = reinterpret_cast<const uint4 *>(gp);
                const auto *uq = reinterpret_cast<const uint4 *>(up_ptr);
                pw_lo = q[2 * sb]; pw_hi = q[2 * sb + 1];
                pu_lo = uq[2 * sb]; pu_hi = uq[2 * sb + 1];
            } else {
                const auto raw = *reinterpret_cast<const uint4 *>(gp + size_t(sb) * 16);
                const auto rup = *reinterpret_cast<const uint4 *>(up_ptr + size_t(sb) * 16);
                const auto v = QuantTraits<Type::iq4>::unpack(__builtin_bit_cast(Nibbles, raw));
                const auto u = QuantTraits<Type::iq4>::unpack(__builtin_bit_cast(Nibbles, rup));
                pw_lo = make_uint4(v.words[0], v.words[1], v.words[2], v.words[3]);
                pw_hi = make_uint4(v.words[4], v.words[5], v.words[6], v.words[7]);
                pu_lo = make_uint4(u.words[0], u.words[1], u.words[2], u.words[3]);
                pu_hi = make_uint4(u.words[4], u.words[5], u.words[6], u.words[7]);
            }
            pw_d = gs[sb];
            pu_d = us[sb];
        } else {
            pw_lo = make_uint4(0, 0, 0, 0); pw_hi = pw_lo;
            pu_lo = pw_lo; pu_hi = pw_lo;
            pw_d = 0; pu_d = 0;
        }
        const size_t block = xbase + size_t(g) * xstep;
        if (xvalid) {
            const auto *qv = reinterpret_cast<const uint4 *>(xvals) + block * 2;
            pxq0 = qv[0];
            pxq1 = qv[1];
            pxd = xscales[block];
        } else {
            pxq0 = make_uint4(0, 0, 0, 0);
            pxq1 = pxq0;
            pxd = 0.f;
        }
    };
    auto store = [&]() {
        if (tid < W_ELM) {
            sm.g.wlo[wlr][wlk] = pw_lo;
            sm.g.whi[wlr][wlk] = pw_hi;
            sm.g.ulo[wlr][wlk] = pu_lo;
            sm.g.uhi[wlr][wlk] = pu_hi;
            sm.g.wd[wlk][wlr] = pw_d;
            sm.g.ud[wlk][wlr] = pu_d;
        }
        if (tid < X_ELM) {
            const int sx = swizzle<CW>(col);
            sm.g.xq[sx].q[lk][0] = pxq0;
            sm.g.xq[sx].q[lk][1] = pxq1;
            sm.g.xd[sx][lk] = pxd;
        }
    };

    prefetch(0);
    for (unsigned g = 0; g < n_groups; ++g) {
        store();
        __syncthreads();
        if (g + 1 < n_groups)
            prefetch(g + 1);
        const int sxc0 = swizzle<CW>(tx);
#pragma unroll 1
        for (int kk = 0; kk < BK; ++kk) {
            int xq32[TN][8];
            float dx[TN];
#pragma unroll
            for (int n = 0; n < TN; ++n) {
                const int xcol = sxc0 + n * CW;
                const uint4 q0 = sm.g.xq[xcol].q[kk][0];
                const uint4 q1 = sm.g.xq[xcol].q[kk][1];
                dx[n] = sm.g.xd[xcol][kk];
                xq32[n][0] = int(q0.x); xq32[n][1] = int(q0.y);
                xq32[n][2] = int(q0.z); xq32[n][3] = int(q0.w);
                xq32[n][4] = int(q1.x); xq32[n][5] = int(q1.y);
                xq32[n][6] = int(q1.z); xq32[n][7] = int(q1.w);
            }
            const int rb = ty * NROW;
            // The 512-thread tile owns four rows per thread. An eight-scale
            // vector load would be misaligned for odd groups and cross the last row.
            uint4 gwlo = sm.g.wlo[rb][kk], gwhi = sm.g.whi[rb][kk];
            uint4 uwlo = sm.g.ulo[rb][kk], uwhi = sm.g.uhi[rb][kk];
#pragma unroll
            for (int r = 0; r < NROW; ++r) {
                const uint4 glo = gwlo, ghi = gwhi, ulo = uwlo, uhi = uwhi;
                if (r + 1 < NROW) {
                    gwlo = sm.g.wlo[rb + r + 1][kk]; gwhi = sm.g.whi[rb + r + 1][kk];
                    uwlo = sm.g.ulo[rb + r + 1][kk]; uwhi = sm.g.uhi[rb + r + 1][kk];
                }
                const float dg = fp16(sm.g.wd[kk][rb + r]), du = fp16(sm.g.ud[kk][rb + r]);
#pragma unroll
                for (int n = 0; n < TN; ++n) {
                    int ig = 0, iu = 0;
                    ig = __builtin_amdgcn_sdot4(int(glo.x), xq32[n][0], ig, false);
                    iu = __builtin_amdgcn_sdot4(int(ulo.x), xq32[n][0], iu, false);
                    ig = __builtin_amdgcn_sdot4(int(ghi.x), xq32[n][4], ig, false);
                    iu = __builtin_amdgcn_sdot4(int(uhi.x), xq32[n][4], iu, false);
                    ig = __builtin_amdgcn_sdot4(int(glo.y), xq32[n][1], ig, false);
                    iu = __builtin_amdgcn_sdot4(int(ulo.y), xq32[n][1], iu, false);
                    ig = __builtin_amdgcn_sdot4(int(ghi.y), xq32[n][5], ig, false);
                    iu = __builtin_amdgcn_sdot4(int(uhi.y), xq32[n][5], iu, false);
                    ig = __builtin_amdgcn_sdot4(int(glo.z), xq32[n][2], ig, false);
                    iu = __builtin_amdgcn_sdot4(int(ulo.z), xq32[n][2], iu, false);
                    ig = __builtin_amdgcn_sdot4(int(ghi.z), xq32[n][6], ig, false);
                    iu = __builtin_amdgcn_sdot4(int(uhi.z), xq32[n][6], iu, false);
                    ig = __builtin_amdgcn_sdot4(int(glo.w), xq32[n][3], ig, false);
                    iu = __builtin_amdgcn_sdot4(int(ulo.w), xq32[n][3], iu, false);
                    ig = __builtin_amdgcn_sdot4(int(ghi.w), xq32[n][7], ig, false);
                    iu = __builtin_amdgcn_sdot4(int(uhi.w), xq32[n][7], iu, false);
                    acc[r][n] += (float) ig * (dg * dx[n]);
                    accg[r][n] += (float) iu * (du * dx[n]);
                }
            }
        }
        __syncthreads();
    }

    // SwiGLU values into LDS, then quantize per 32-dim block and slot.
#pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int c = tx + n * CW;
#pragma unroll
        for (int r = 0; r < NROW; ++r)
            sm.out[c][ty * NROW + r] = swiglu_value(acc[r][n], accg[r][n]);
    }
    __syncthreads();
    constexpr unsigned NGRP = BN * 2;
    constexpr unsigned HALFW = NTHREADS / 32;
    for (unsigned base = 0; base < NGRP; base += HALFW) {
        const unsigned gi = base + tid / 32;
        if (gi >= NGRP)
            continue;
        const unsigned c = gi / 2, half = gi & 1;
        if (c >= tile.count)
            continue;
        const unsigned lane = tid % 32;
        const unsigned orig = order[tile.first + c];
        const size_t idx = size_t(orig) * expert_rows + row0 + half * 32 + lane;
        quantize_value(sm.out[c][half * 32 + lane], hidden, idx);
    }
}


template <bool Sorted>
__device__ __forceinline__ unsigned resolve_expert(ExpertTile &tile, const unsigned *ids,
                                                   const unsigned *order) {
    if constexpr (Sorted) {
        const unsigned expert = tile.first >> ExpertTile::expert_shift;
        tile.first &= ExpertTile::slot_mask;
        return expert;
    }
    return ids[order[tile.first]];
}

// Both 128-row kernels keep 32 accumulators per thread. The sorted path
// interleaves eight rows spaced 16 apart across four slots, with transposed
// activation scales in LDS. The original path owns 16 adjacent rows x 2.
// The panel holds 64 gate rows followed by 64 up rows. The epilogue pairs
// them through LDS and writes quantized SwiGLU in the order used by Down.
template <Type T, bool Sorted = false, bool Tp2 = false>
__global__ __launch_bounds__(256, 2)
void moe_gate_up128(WRow gate, WRow up, const int8_t * __restrict__ xvals,
                    const float * __restrict__ xscales, const unsigned * __restrict__ ids,
                    const unsigned * __restrict__ order, const ExpertTile *tiles,
                    Activations hidden, unsigned repeat, unsigned expert_rows,
                    unsigned n_tokens) {
    if constexpr (Tp2) {
        static_assert(Sorted && T == Type::iq4);
        expert_rows = 256;
        repeat = 8;
        gate.blocks = 2048 / 32;
        gate.rows = 256 * expert_rows;
    }
    constexpr int BK = 4;
    constexpr int BN = 64;
    constexpr int NT = Sorted ? 16 : 32;
    constexpr int RR = Sorted ? 8 : 16;
    constexpr int NH = BN / NT;
    constexpr int row_step = Sorted ? 16 : 1;
    constexpr int shift = Sorted ? 1 : 4;
    union Smem {
        struct {
            uint4 wlo[128][BK], whi[128][BK];
            // Convert each scale once when staging the sorted TP2 tile.
            // Other tiles keep their existing 16-bit LDS footprint.
            std::conditional_t<Tp2, float, _Float16> wd[BK][128];
            XRow x[BN];
            float xd[Sorted ? BK : BN][Sorted ? BN : BK];
        } g;
        struct {
            float a[32][BN + 1];
            float u[BN * 32];
        } f;
    };
    __shared__ Smem sm;
    __shared__ unsigned origs[BN];
    auto tile = tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned tid = threadIdx.x;
    const unsigned tx = Sorted ? tid >> 4 : tid & 31;
    const unsigned ty = Sorted ? tid & 15 : tid >> 5;
    const unsigned row0 = blockIdx.x * 64;
    if (row0 >= expert_rows)
        return;
    const unsigned expert = resolve_expert<Sorted>(tile, ids, order);
    const unsigned n_groups = gate.blocks / BK;

    if (!Sorted && tid < BN) {
        const unsigned s = min(tid, tile.count - 1);
        origs[tid] = order[tile.first + s];
    }
    const unsigned lr = tid / BK, lk = tid % BK;
    const unsigned local_row = row0 + lr;
    const unsigned wrow = expert * expert_rows + local_row;
    const bool wvalid = local_row < expert_rows && wrow < gate.rows;
    const char *gbase = reinterpret_cast<const char *>(gate.payload);
    const char *ubase = reinterpret_cast<const char *>(up.payload);
    const uint32_t goff = uint32_t(size_t(wrow) * gate.stride);
    const uint32_t uoff = uint32_t(size_t(wrow) * up.stride);
    const uint32_t soff = uint32_t(size_t(wrow) * gate.blocks);

    const unsigned xslot = lr, xlk = lk;
    const bool xok = xslot < tile.count;
    const unsigned xtoken = order[tile.first + min(xslot, tile.count - 1)] / repeat;
    const uint32_t xbase = xtoken * BK + xlk;
    const uint32_t xstep = n_tokens * BK;

    uint4 pg_lo{}, pg_hi{}, pu_lo{}, pu_hi{};
    uint16_t pg_d{}, pu_d{};
    uint4 px0{}, px1{};
    float pxd{};

    auto load_x = [&](unsigned g) {
        if (xok) {
            const uint32_t block = xbase + g * xstep;
            const auto *qv = reinterpret_cast<const uint4 *>(xvals) + block * 2;
            px0 = qv[0]; px1 = qv[1];
            pxd = xscales[block];
        } else {
            px0 = make_uint4(0, 0, 0, 0); px1 = px0; pxd = 0.f;
        }
    };
    auto prefetch = [&](const unsigned g) {
        const unsigned sb = g * BK + lk;
        if (wvalid && sb < gate.blocks) {
            const uint32_t off = sb * (T == Type::q8 ? 32u : 16u);
            if constexpr (T == Type::q8) {
                const auto *gq = reinterpret_cast<const uint4 *>(gbase + goff + off);
                const auto *uq = reinterpret_cast<const uint4 *>(ubase + uoff + off);
                pg_lo = gq[0]; pg_hi = gq[1];
                pu_lo = uq[0]; pu_hi = uq[1];
            } else {
                pg_lo = *reinterpret_cast<const uint4 *>(gbase + goff + off);
                pu_lo = *reinterpret_cast<const uint4 *>(ubase + uoff + off);
            }
            pg_d = gate.scales[soff + sb];
            pu_d = up.scales[soff + sb];
        } else {
            pg_lo = make_uint4(0, 0, 0, 0); pg_hi = pg_lo;
            pu_lo = pg_lo; pu_hi = pg_lo;
            pg_d = 0; pu_d = 0;
        }
        if constexpr (!Sorted)
            load_x(g);
    };
    auto store = [&](unsigned g) {
        // The 8x4 tile needs the activation registers for the dot loop.
        if constexpr (Sorted)
            load_x(g);
        const unsigned ksg = lk ^ ((lr >> shift) & 3u);
        const unsigned ksu = lk ^ (((lr + 64) >> shift) & 3u);
        if constexpr (T == Type::q8) {
            sm.g.wlo[lr][ksg] = pg_lo; sm.g.whi[lr][ksg] = pg_hi;
            sm.g.wlo[lr + 64][ksu] = pu_lo; sm.g.whi[lr + 64][ksu] = pu_hi;
        } else {
            const auto gv = QuantTraits<Type::iq4>::unpack(__builtin_bit_cast(Nibbles, pg_lo));
            const auto uv = QuantTraits<Type::iq4>::unpack(__builtin_bit_cast(Nibbles, pu_lo));
            sm.g.wlo[lr][ksg] = make_uint4(gv.words[0], gv.words[1], gv.words[2], gv.words[3]);
            sm.g.whi[lr][ksg] = make_uint4(gv.words[4], gv.words[5], gv.words[6], gv.words[7]);
            sm.g.wlo[lr + 64][ksu] = make_uint4(uv.words[0], uv.words[1], uv.words[2], uv.words[3]);
            sm.g.whi[lr + 64][ksu] = make_uint4(uv.words[4], uv.words[5], uv.words[6], uv.words[7]);
        }
        sm.g.wd[lk][lr] = __builtin_bit_cast(_Float16, pg_d);
        sm.g.wd[lk][lr + 64] = __builtin_bit_cast(_Float16, pu_d);
        sm.g.x[xslot].q[xlk][0] = px0;
        sm.g.x[xslot].q[xlk][1] = px1;
        sm.g.xd[Sorted ? xlk : xslot][Sorted ? xslot : xlk] = pxd;
    };

    float acc[RR][NH]{};
    prefetch(0);
    for (unsigned g = 0; g < n_groups; ++g) {
        store(g);
        __syncthreads();
        if (g + 1 < n_groups)
            prefetch(g + 1);
        const int rb = Sorted ? ty : ty * RR;
#pragma unroll 1
        for (int kk = 0; kk < BK; ++kk) {
            int xq[NH][8];
            float dx[NH];
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                const int col = tx + NT * n;
                const uint4 q0 = sm.g.x[col].q[kk][0];
                const uint4 q1 = sm.g.x[col].q[kk][1];
                xq[n][0] = int(q0.x); xq[n][1] = int(q0.y);
                xq[n][2] = int(q0.z); xq[n][3] = int(q0.w);
                xq[n][4] = int(q1.x); xq[n][5] = int(q1.y);
                xq[n][6] = int(q1.z); xq[n][7] = int(q1.w);
                dx[n] = sm.g.xd[Sorted ? kk : col][Sorted ? col : kk];
            }
            const int kw = kk ^ ((rb >> shift) & 3);
            uint4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
#pragma unroll
            for (int r = 0; r < RR; ++r) {
                const uint4 lo = wlo, hi = whi;
                if (r + 1 < RR) {
                    wlo = sm.g.wlo[rb + (r + 1) * row_step][kw];
                    whi = sm.g.whi[rb + (r + 1) * row_step][kw];
                }
                const float d = sm.g.wd[kk][rb + r * row_step];
#pragma unroll
                for (int n = 0; n < NH; ++n) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(int(lo.x), xq[n][0], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.x), xq[n][4], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.y), xq[n][1], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.y), xq[n][5], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.z), xq[n][2], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.z), xq[n][6], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.w), xq[n][3], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.w), xq[n][7], isum, false);
                    acc[r][n] += (float) isum * (d * dx[n]);
                }
            }
        }
        if (!Tp2 || g + 1 < n_groups)
            __syncthreads();
    }
    if constexpr (Tp2) {
        // Each 16-lane row owns a slot, so no LDS transpose is needed.
#pragma unroll
        for (int n = 0; n < NH; ++n) {
            // Derive both slot and lane from tid after K. Keeping tx live
            // alongside ty across the loop spills one VGPR on gfx906.
            const unsigned slot = (tid + n * NT * 16) / 16;
            if (slot >= tile.count)
                continue;
            // Two values per lane complete one 32-value quantization block.
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float a = swiglu_value(acc[2*p][n], acc[4+2*p][n]);
                const float b = swiglu_value(acc[2*p+1][n], acc[5+2*p][n]);
                float peak = fmaxf(fabsf(a), fabsf(b));
                peak = fmaxf(peak, quant_peak_dpp<0x128>(peak));
                peak = fmaxf(peak, quant_peak_dpp<0x124>(peak));
                peak = fmaxf(peak, quant_peak_dpp<0x122>(peak));
                peak = fmaxf(peak, quant_peak_dpp<0x121>(peak));
                const float scale = peak / 127.0f;
                const unsigned i = (tile.first + slot) * expert_rows + row0 + p * 32 + ty;
                if (ty == 0)
                    hidden.scales[i / 32] = scale;
                hidden.values[i] = scale == 0 ? 0 : int8_t(roundf(a / scale));
                hidden.values[i + 16] = scale == 0 ? 0 : int8_t(roundf(b / scale));
            }
        }
        return;
    }
    const unsigned rowgrp = ty & 3;
    const bool is_gate = ty < 4;
    const unsigned pass = rowgrp >> 1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if constexpr (Sorted) {
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                const unsigned slot = tx + n * NT;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned col = ty + 16 * r;
                    sm.f.a[col][slot] = acc[2 * p + r][n];
                    sm.f.u[slot * 32 + (col ^ (slot & 31))] = acc[4 + 2 * p + r][n];
                }
            }
        } else if (pass == unsigned(p)) {
            if (is_gate) {
                const int grb = (rowgrp & 1) * 16;
#pragma unroll
                for (int n = 0; n < NH; ++n) {
                    const int slot = tx + NT * n;
#pragma unroll
                    for (int r = 0; r < RR; ++r)
                        sm.f.a[grb + r][slot] = acc[r][n];
                }
            } else {
                const int urb = (rowgrp & 1) * 16;
#pragma unroll
                for (int n = 0; n < NH; ++n) {
                    const int slot = tx + NT * n;
#pragma unroll
                    for (int r = 0; r < RR; ++r)
                        sm.f.u[slot * 32 + ((urb + r) ^ (slot & 31))] = acc[r][n];
                }
            }
        }
        __syncthreads();
        const unsigned j0 = row0 + p * 32;
        for (unsigned i = tid; i < BN * 32; i += 256) {
            const unsigned slot = i >> 5, jj = i & 31;
            const float gv = sm.f.a[jj][slot];
            const float uv = sm.f.u[slot * 32 + (jj ^ (slot & 31))];
            const float x = swiglu_value(gv, uv);
            if (slot < tile.count) {
                const size_t idx = size_t(Sorted ? tile.first + slot : origs[slot]) * expert_rows + j0 + jj;
                quantize_value(x, hidden, idx);
            }
        }
        if (p == 0)
            __syncthreads();
    }
}



// A 16-slot tail can assign four slots to each wave. Inactive waves
// still stage weights and activations and participate in every barrier.
template <bool Split> struct TailMapping {
    unsigned slot, row;
    bool active;

    __device__ TailMapping(unsigned tid, unsigned count)
        : slot(Split ? (tid / 64) * 4 + tid % 4 : tid % 16),
          row(Split ? (tid / 4) % 16 : tid / 16),
          active(!Split || (tid / 64) * 4 < count) {}
};

// Quartz-style 32-output-row fused Gate/Up body for BN=32/16. One block owns
// 32 gate rows and the matching 32 up rows (stored as rows 0..31 and 32..63
// of one LDS weight panel) for a tile of BN slots.
template <Type T, int BN, int MinBlocks, bool Split = false, bool Sorted = false>
__global__ __launch_bounds__(256, MinBlocks)
void moe_gate_up64(WRow gate, WRow up, const int8_t * __restrict__ xvals,
                   const float * __restrict__ xscales, const unsigned * __restrict__ ids,
                   const unsigned * __restrict__ order, const ExpertTile *tiles,
                   Activations hidden, unsigned repeat, unsigned expert_rows,
                   unsigned n_tokens) {
    static_assert(BN == 16 || BN == 32, "bad MoE gate/up width");
    constexpr int BK = 4;
    constexpr int NT = 16;
    constexpr int RG = 16;
    constexpr int RR = 64 / RG;
    constexpr int NH = BN / NT;
    union Smem {
        struct {
            uint4 wlo[64][BK], whi[64][BK];
            uint16_t wd[BK][64];
            XRow x[BN];
            float xd[BN][BK];
        } g;
        struct {
            float a[32][BN + 1];
            float u[BN * 32];
        } f;
    };
    __shared__ Smem sm;
    __shared__ unsigned origs[BN];
    auto tile = tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned tid = threadIdx.x;
    static_assert(!Split || BN == 16);
    const TailMapping<Split> map(tid, tile.count);
    const unsigned tx = map.slot, ty = map.row;
    constexpr int unroll_steps = Split ? 2 : 1;
    const unsigned row0 = blockIdx.x * 32;
    if (row0 >= expert_rows)
        return;
    const unsigned expert = resolve_expert<Sorted>(tile, ids, order);
    const unsigned n_groups = gate.blocks / BK;
    if (!Sorted && tid < BN)
        origs[tid] = order[tile.first + min(tid, tile.count - 1)];

    const unsigned lr = tid / BK, lk = tid % BK;
    const bool is_up = lr >= 32;
    const WRow &wm = is_up ? up : gate;
    const unsigned lrow = row0 + (lr & 31);
    const unsigned wrow = expert * expert_rows + lrow;
    const bool wvalid = lrow < expert_rows && wrow < wm.rows;
    const char *wp = reinterpret_cast<const char *>(wm.payload) + size_t(wrow) * wm.stride;
    const uint16_t *ws = wm.scales + size_t(wrow) * wm.blocks;

    const bool xloader = tid < BN * BK;
    const unsigned xslot = tid / BK, xlk = tid % BK;
    const bool xok = xloader && xslot < tile.count;
    const unsigned xtoken = xloader ? order[tile.first + min(xslot, tile.count - 1)] / repeat : 0;
    const size_t xbase = size_t(xtoken) * BK + xlk;
    const size_t xstep = size_t(n_tokens) * BK;

    uint4 p_lo{}, p_hi{};
    uint16_t p_wd{};
    uint4 px0{}, px1{};
    float pxd{};

    auto prefetch = [&](const unsigned g) {
        const unsigned sb = g * BK + lk;
        if (wvalid && sb < wm.blocks) {
            const size_t off = size_t(sb) * (T == Type::q8 ? 32 : 16);
            if constexpr (T == Type::q8) {
                const auto *q = reinterpret_cast<const uint4 *>(wp + off);
                p_lo = q[0]; p_hi = q[1];
            } else {
                p_lo = *reinterpret_cast<const uint4 *>(wp + off);
            }
            p_wd = ws[sb];
        } else {
            p_lo = make_uint4(0, 0, 0, 0); p_hi = p_lo; p_wd = 0;
        }
        if (xok) {
            const size_t block = xbase + size_t(g) * xstep;
            const auto *qv = reinterpret_cast<const uint4 *>(xvals) + block * 2;
            px0 = qv[0]; px1 = qv[1];
            pxd = xscales[block];
        } else {
            px0 = make_uint4(0, 0, 0, 0); px1 = px0; pxd = 0.f;
        }
    };
    auto store = [&]() {
        const unsigned ks = lk ^ ((lr / RR) & 3u);
        if constexpr (T == Type::q8) {
            sm.g.wlo[lr][ks] = p_lo; sm.g.whi[lr][ks] = p_hi;
        } else {
            const auto v = QuantTraits<Type::iq4>::unpack(__builtin_bit_cast(Nibbles, p_lo));
            sm.g.wlo[lr][ks] = make_uint4(v.words[0], v.words[1], v.words[2], v.words[3]);
            sm.g.whi[lr][ks] = make_uint4(v.words[4], v.words[5], v.words[6], v.words[7]);
        }
        sm.g.wd[lk][lr] = p_wd;
        if (xloader) {
            sm.g.x[xslot].q[xlk][0] = px0;
            sm.g.x[xslot].q[xlk][1] = px1;
            sm.g.xd[xslot][xlk] = pxd;
        }
    };

    float acc[RR][NH]{};
    prefetch(0);
    for (unsigned g = 0; g < n_groups; ++g) {
        store();
        __syncthreads();
        if (g + 1 < n_groups)
            prefetch(g + 1);
        const int rb = ty * RR;
        const int steps = map.active ? BK : 0;
#pragma unroll unroll_steps
        for (int kk = 0; kk < steps; ++kk) {
            int xq[NH][8];
            float dx[NH];
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                const int col = tx + NT * n;
                const uint4 q0 = sm.g.x[col].q[kk][0];
                const uint4 q1 = sm.g.x[col].q[kk][1];
                xq[n][0] = int(q0.x); xq[n][1] = int(q0.y);
                xq[n][2] = int(q0.z); xq[n][3] = int(q0.w);
                xq[n][4] = int(q1.x); xq[n][5] = int(q1.y);
                xq[n][6] = int(q1.z); xq[n][7] = int(q1.w);
                dx[n] = sm.g.xd[col][kk];
            }
            const int kw = kk ^ (ty & 3);
            uint4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
#pragma unroll
            for (int r = 0; r < RR; ++r) {
                const uint4 lo = wlo, hi = whi;
                if (r + 1 < RR) {
                    wlo = sm.g.wlo[rb + r + 1][kw];
                    whi = sm.g.whi[rb + r + 1][kw];
                }
                const float d = fp16(sm.g.wd[kk][rb + r]);
#pragma unroll
                for (int n = 0; n < NH; ++n) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(int(lo.x), xq[n][0], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.x), xq[n][4], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.y), xq[n][1], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.y), xq[n][5], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.z), xq[n][2], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.z), xq[n][6], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.w), xq[n][3], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.w), xq[n][7], isum, false);
                    acc[r][n] += (float) isum * (d * dx[n]);
                }
            }
        }
        __syncthreads();
    }
    const int rb = ty * RR;
#pragma unroll
    for (int n = 0; n < NH; ++n) {
        const int slot = tx + NT * n;
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            if (rb < 32)
                sm.f.a[rb + r][slot] = acc[r][n];
            else
                sm.f.u[slot * 32 + ((rb - 32 + r) ^ (slot & 31))] = acc[r][n];
        }
    }
    __syncthreads();
    for (unsigned i = tid; i < BN * 32; i += 256) {
        const unsigned slot = i >> 5, jj = i & 31;
        const float gv = sm.f.a[jj][slot];
        const float uv = sm.f.u[slot * 32 + (jj ^ (slot & 31))];
        const float x = swiglu_value(gv, uv);
        if (slot < tile.count) {
            const size_t idx = size_t(Sorted ? tile.first + slot : origs[slot]) * expert_rows + row0 + jj;
            quantize_value(x, hidden, idx);
        }
    }
}

// In the sorted TP2 mapping, a 16-lane row owns one slot. Scatter
// directly to token-major order for both full tiles and tails.
template <int NT, int RR, int NH>
__device__ __forceinline__ void scatter_down(float *out, const unsigned *order, ExpertTile tile,
                                              unsigned expert_rows, unsigned row0,
                                              unsigned tx, unsigned ty, const float (&acc)[RR][NH]) {
#pragma unroll
    for (int n = 0; n < NH; ++n) {
        const unsigned slot = tx + n * NT;
        if (slot >= tile.count)
            continue;
        const size_t orig = order[tile.first + slot];
#pragma unroll
        for (int r = 0; r < RR; ++r)
            out[orig * expert_rows + row0 + ty + r * 16] = acc[r][n];
    }
}

// Adaptive repacked MoE Down kernels. One block owns a tile of one expert:
// BN=64 uses a 128x64 block. The 32/16-slot tails use 64xBN blocks.
// Sorted hidden rows are contiguous within a tile. All paths scatter
// the final projection to the original Top-K slots before reduction.
template <Type T, int BN, int MinBlocks, bool Split = false, bool Sorted = false, bool Tp2 = false>
__global__ __launch_bounds__(256, MinBlocks)
void moe_down64(WRow w, const int8_t * __restrict__ xvals,
                const float * __restrict__ xscales, const unsigned * __restrict__ ids,
                const unsigned * __restrict__ order, const ExpertTile *tiles,
                float * __restrict__ out, unsigned expert_rows) {
    static_assert(BN == 16 || BN == 32, "bad MoE down width");
    if constexpr (Tp2) {
        static_assert(Sorted && T == Type::iq4);
        if constexpr (Split) {
            expert_rows = 2048;
            w.blocks = 256 / 32;
            w.rows = 256 * expert_rows;
        }
    }
    constexpr int BK = 4;
    constexpr int NT = 16;
    constexpr int RG = 16;
    constexpr int RR = 64 / RG;
    constexpr int NH = BN / NT;
    union Smem {
        struct {
            uint4 wlo[64][BK], whi[64][BK];
            // Convert once for the 32-slot TP2 tail. Split waves use less
            // of each panel, so keep the smaller FP16 array there.
            std::conditional_t<Tp2 && !Split, float, _Float16> wd[BK][64];
            XRow x[BN];
            float xd[BN][BK];
        } g;
        float e[BN][68];
    };
    __shared__ Smem sm;
    auto tile = tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned tid = threadIdx.x;
    static_assert(!Split || BN == 16);
    const TailMapping<Split> map(tid, tile.count);
    // Keep four slots per wave on split tails, but group the lanes of
    // each slot together so they can scatter consecutive rows directly.
    const unsigned tx = Tp2 ? tid >> 4 : map.slot;
    const unsigned ty = Tp2 ? tid & 15 : map.row;
    constexpr int row_step = Tp2 ? 16 : 1;
    constexpr int shift = Tp2 ? 1 : 2;
    constexpr int unroll_steps = Split && !Tp2 ? 2 : 1;
    const unsigned row0 = blockIdx.x * 64;
    if (row0 >= expert_rows)
        return;
    const unsigned expert = resolve_expert<Sorted>(tile, ids, order);
    const unsigned n_groups = w.blocks / BK;
    const unsigned dim = w.blocks * 32;

    const unsigned lr = tid / BK, lk = tid % BK;
    const unsigned local_row = row0 + lr;
    const unsigned wrow = expert * expert_rows + local_row;
    const bool wvalid = local_row < expert_rows && wrow < w.rows;
    const char *wp = reinterpret_cast<const char *>(w.payload) + size_t(wrow) * w.stride;
    const uint16_t *ws = w.scales + size_t(wrow) * w.blocks;

    const bool xloader = tid < BN * BK;
    const unsigned xslot = tid / BK, xlk = tid % BK;
    const unsigned xsorted = xloader ? min(xslot, tile.count - 1) : 0;
    const unsigned xorig = Sorted ? tile.first + xsorted : (xloader ? order[tile.first + xsorted] : 0);

    uint4 p_wlo{}, p_whi{};
    uint16_t p_wd{};
    uint4 p_x0{}, p_x1{};
    float p_xd{};

    auto prefetch = [&](const unsigned g) {
        const unsigned sb = g * BK + lk;
        if (wvalid && sb < w.blocks) {
            const char *rp = wp + size_t(sb) * (T == Type::q8 ? 32 : 16);
            if constexpr (T == Type::q8) {
                const auto *q = reinterpret_cast<const uint4 *>(rp);
                p_wlo = q[0]; p_whi = q[1];
            } else {
                p_wlo = *reinterpret_cast<const uint4 *>(rp);
            }
            p_wd = ws[sb];
        } else {
            p_wlo = make_uint4(0, 0, 0, 0); p_whi = p_wlo; p_wd = 0;
        }
        if (xloader) {
            const size_t base = size_t(xorig) * dim + size_t(g) * 128 + xlk * 32;
            const auto *qv = reinterpret_cast<const uint4 *>(xvals + base);
            p_x0 = qv[0]; p_x1 = qv[1];
            p_xd = xscales[size_t(xorig) * w.blocks + g * BK + xlk];
        } else {
            p_x0 = make_uint4(0, 0, 0, 0); p_x1 = p_x0; p_xd = 0.f;
        }
    };
    auto store = [&]() {
        const unsigned ks = lk ^ ((lr >> shift) & 3u);
        if constexpr (T == Type::q8) {
            sm.g.wlo[lr][ks] = p_wlo;
            sm.g.whi[lr][ks] = p_whi;
        } else {
            const auto v = QuantTraits<Type::iq4>::unpack(__builtin_bit_cast(Nibbles, p_wlo));
            sm.g.wlo[lr][ks] = make_uint4(v.words[0], v.words[1], v.words[2], v.words[3]);
            sm.g.whi[lr][ks] = make_uint4(v.words[4], v.words[5], v.words[6], v.words[7]);
        }
        sm.g.wd[lk][lr] = __builtin_bit_cast(_Float16, p_wd);
        if (xloader) {
            sm.g.x[xslot].q[xlk][0] = p_x0;
            sm.g.x[xslot].q[xlk][1] = p_x1;
            sm.g.xd[xslot][xlk] = p_xd;
        }
    };

    float acc[RR][NH]{};
    prefetch(0);
    for (unsigned g = 0; g < n_groups; ++g) {
        store();
        __syncthreads();
        if (g + 1 < n_groups)
            prefetch(g + 1);
        const int rb = Tp2 ? ty : ty * RR;
        const int steps = map.active ? BK : 0;
#pragma unroll unroll_steps
        for (int kk = 0; kk < steps; ++kk) {
            int xq[NH][8];
            float dx[NH];
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                const int col = tx + NT * n;
                const uint4 q0 = sm.g.x[col].q[kk][0];
                const uint4 q1 = sm.g.x[col].q[kk][1];
                xq[n][0] = int(q0.x); xq[n][1] = int(q0.y);
                xq[n][2] = int(q0.z); xq[n][3] = int(q0.w);
                xq[n][4] = int(q1.x); xq[n][5] = int(q1.y);
                xq[n][6] = int(q1.z); xq[n][7] = int(q1.w);
                dx[n] = sm.g.xd[col][kk];
            }
            const int kw = kk ^ ((rb >> shift) & 3);
            uint4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
#pragma unroll
            for (int r = 0; r < RR; ++r) {
                const uint4 lo = wlo, hi = whi;
                if (r + 1 < RR) {
                    wlo = sm.g.wlo[rb + (r + 1) * row_step][kw];
                    whi = sm.g.whi[rb + (r + 1) * row_step][kw];
                }
                const float d = sm.g.wd[kk][rb + r * row_step];
#pragma unroll
                for (int n = 0; n < NH; ++n) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(int(lo.x), xq[n][0], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.x), xq[n][4], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.y), xq[n][1], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.y), xq[n][5], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.z), xq[n][2], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.z), xq[n][6], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.w), xq[n][3], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.w), xq[n][7], isum, false);
                    acc[r][n] += (float) isum * (d * dx[n]);
                }
            }
        }
        if (!Tp2 || g + 1 < n_groups)
            __syncthreads();
    }
    if constexpr (Tp2) {
        scatter_down<NT>(out, order, tile, expert_rows, row0, tx, ty, acc);
        return;
    }
#pragma unroll
    for (int n = 0; n < NH; ++n) {
        const int slot = tx + NT * n;
#pragma unroll
        for (int r = 0; r < RR; ++r)
            sm.e[slot][ty * RR + r] = acc[r][n];
    }
    __syncthreads();
    const unsigned n4 = tile.count * 16;
    for (unsigned i = tid; i < n4; i += 256) {
        const unsigned slot = i >> 4, c4 = (i & 15) << 2;
        if (row0 + c4 < expert_rows) {
            const unsigned orig = order[tile.first + slot];
            *reinterpret_cast<float4 *>(out + size_t(orig) * expert_rows + row0 + c4) =
                *reinterpret_cast<const float4 *>(&sm.e[slot][c4]);
        }
    }
}

template <Type T, bool Sorted = false, bool Tp2 = false>
__global__ __launch_bounds__(256, 2)
void moe_down128(WRow w, const int8_t * __restrict__ xvals,
                 const float * __restrict__ xscales, const unsigned * __restrict__ ids,
                 const unsigned * __restrict__ order, const ExpertTile *tiles,
                 float * __restrict__ out, unsigned expert_rows) {
    if constexpr (Tp2) {
        static_assert(Sorted && T == Type::iq4);
        expert_rows = 2048;
        w.blocks = 256 / 32;
        w.rows = 256 * expert_rows;
    }
    constexpr int BK = 4;
    constexpr int BN = 64;
    constexpr int NT = Sorted ? 16 : 32;
    constexpr int RR = Sorted ? 8 : 16;
    constexpr int NH = BN / NT;
    constexpr int row_step = Sorted ? 16 : 1;
    constexpr int shift = Sorted ? 1 : 4;
    union Smem {
        struct {
            uint4 wlo[128][BK], whi[128][BK];
            uint16_t wd[BK][128];
            XRow x[BN];
            float xd[Sorted ? BK : BN][Sorted ? BN : BK];
        } g;
        float e[BN][68];
    };
    __shared__ Smem sm;
    auto tile = tiles[blockIdx.y];
    if (!tile.count)
        return;
    const unsigned tid = threadIdx.x;
    const unsigned tx = Sorted ? tid >> 4 : tid & 31;
    const unsigned ty = Sorted ? tid & 15 : tid >> 5;
    const unsigned row0 = blockIdx.x * 128;
    if (row0 >= expert_rows)
        return;
    const unsigned expert = resolve_expert<Sorted>(tile, ids, order);
    const unsigned n_groups = w.blocks / BK;
    const unsigned dim = w.blocks * 32;

    const unsigned lr0 = tid / BK, lk = tid % BK;
    const unsigned local0 = row0 + lr0, local1 = local0 + 64;
    const unsigned wrow0 = expert * expert_rows + local0;
    const unsigned wrow1 = expert * expert_rows + local1;
    const bool wv0 = local0 < expert_rows && wrow0 < w.rows;
    const bool wv1 = local1 < expert_rows && wrow1 < w.rows;
    const char *wbase = reinterpret_cast<const char *>(w.payload);
    const uint32_t woff0 = uint32_t(size_t(wrow0) * w.stride);
    const uint32_t soff0 = uint32_t(size_t(wrow0) * w.blocks);
    const uint32_t wstep = 64u * uint32_t(w.stride);
    const uint32_t sstep = 64u * w.blocks;

    const unsigned xslot = tid / BK, xlk = tid % BK;
    const unsigned xsorted = min(xslot, tile.count - 1);
    const unsigned xorig = Sorted ? tile.first + xsorted : order[tile.first + xsorted];
    const uint32_t xbase = xorig * dim + xlk * 32;
    const uint32_t xscale_base = xorig * w.blocks + xlk;

    uint4 p0_lo{}, p0_hi{}, p1_lo{}, p1_hi{};
    uint16_t p0_d{}, p1_d{};
    // Keep the prefetch in VGPRs. HIP uint4 can introduce a 4 KiB LDS
    // temporary and a vmcnt wait before the first dot on gfx906.
    using Native4 = unsigned __attribute__((ext_vector_type(4)));
    using Prefetch4 = std::conditional_t<Sorted, Native4, uint4>;
    Prefetch4 p_x0{};
    float p_xd{};

    auto prefetch = [&](const unsigned g) {
        const unsigned sb = g * BK + lk;
        if (sb < w.blocks) {
            const int stride = T == Type::q8 ? 32 : 16;
            if (wv0) {
                const char *rp = wbase + woff0 + sb * stride;
                if constexpr (T == Type::q8) {
                    const auto *q = reinterpret_cast<const uint4 *>(rp);
                    p0_lo = q[0]; p0_hi = q[1];
                } else {
                    p0_lo = *reinterpret_cast<const uint4 *>(rp);
                }
                p0_d = w.scales[soff0 + sb];
            } else { p0_lo = make_uint4(0,0,0,0); p0_hi = p0_lo; p0_d = 0; }
            if (wv1) {
                const char *rp = wbase + woff0 + wstep + sb * stride;
                if constexpr (T == Type::q8) {
                    const auto *q = reinterpret_cast<const uint4 *>(rp);
                    p1_lo = q[0]; p1_hi = q[1];
                } else {
                    p1_lo = *reinterpret_cast<const uint4 *>(rp);
                }
                p1_d = w.scales[soff0 + sstep + sb];
            } else { p1_lo = make_uint4(0,0,0,0); p1_hi = p1_lo; p1_d = 0; }
        } else {
            p0_lo = make_uint4(0,0,0,0); p0_hi = p0_lo; p0_d = 0;
            p1_lo = p0_lo; p1_hi = p0_lo; p1_d = 0;
        }
        const uint32_t base = xbase + g * 128u;
        p_x0 = *reinterpret_cast<const Prefetch4 *>(xvals + base);
        p_xd = xscales[xscale_base + g * BK];
    };
    auto store = [&](const unsigned g) {
        const unsigned ks0 = lk ^ ((lr0 >> shift) & 3u);
        const unsigned ks1 = lk ^ (((lr0 + 64) >> shift) & 3u);
        if constexpr (T == Type::q8) {
            sm.g.wlo[lr0][ks0] = p0_lo; sm.g.whi[lr0][ks0] = p0_hi;
            sm.g.wlo[lr0 + 64][ks1] = p1_lo; sm.g.whi[lr0 + 64][ks1] = p1_hi;
        } else {
            const auto v0 = QuantTraits<Type::iq4>::unpack(__builtin_bit_cast(Nibbles, p0_lo));
            const auto v1 = QuantTraits<Type::iq4>::unpack(__builtin_bit_cast(Nibbles, p1_lo));
            sm.g.wlo[lr0][ks0] = make_uint4(v0.words[0], v0.words[1], v0.words[2], v0.words[3]);
            sm.g.whi[lr0][ks0] = make_uint4(v0.words[4], v0.words[5], v0.words[6], v0.words[7]);
            sm.g.wlo[lr0 + 64][ks1] = make_uint4(v1.words[0], v1.words[1], v1.words[2], v1.words[3]);
            sm.g.whi[lr0 + 64][ks1] = make_uint4(v1.words[4], v1.words[5], v1.words[6], v1.words[7]);
        }
        sm.g.wd[lk][lr0] = p0_d;
        sm.g.wd[lk][lr0 + 64] = p1_d;
        sm.g.x[xslot].q[xlk][0] = __builtin_bit_cast(uint4, p_x0);
        sm.g.x[xslot].q[xlk][1] =
            *reinterpret_cast<const uint4 *>(xvals + xbase + g * 128u + 16);
        sm.g.xd[Sorted ? xlk : xslot][Sorted ? xslot : xlk] = p_xd;
    };

    float acc[RR][NH]{};
    prefetch(0);
    for (unsigned g = 0; g < n_groups; ++g) {
        store(g);
        __syncthreads();
        if (g + 1 < n_groups)
            prefetch(g + 1);
        const int rb = Sorted ? ty : ty * RR;
#pragma unroll 1
        for (int kk = 0; kk < BK; ++kk) {
            int xq[NH][8];
            float dx[NH];
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                const int col = tx + NT * n;
                const uint4 q0 = sm.g.x[col].q[kk][0];
                const uint4 q1 = sm.g.x[col].q[kk][1];
                xq[n][0] = int(q0.x); xq[n][1] = int(q0.y);
                xq[n][2] = int(q0.z); xq[n][3] = int(q0.w);
                xq[n][4] = int(q1.x); xq[n][5] = int(q1.y);
                xq[n][6] = int(q1.z); xq[n][7] = int(q1.w);
                dx[n] = sm.g.xd[Sorted ? kk : col][Sorted ? col : kk];
            }
            const int kw = kk ^ ((rb >> shift) & 3);
            uint4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
#pragma unroll
            for (int r = 0; r < RR; ++r) {
                const uint4 lo = wlo, hi = whi;
                if (r + 1 < RR) {
                    wlo = sm.g.wlo[rb + (r + 1) * row_step][kw];
                    whi = sm.g.whi[rb + (r + 1) * row_step][kw];
                }
                const float d = fp16(sm.g.wd[kk][rb + r * row_step]);
#pragma unroll
                for (int n = 0; n < NH; ++n) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(int(lo.x), xq[n][0], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.x), xq[n][4], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.y), xq[n][1], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.y), xq[n][5], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.z), xq[n][2], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.z), xq[n][6], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(lo.w), xq[n][3], isum, false);
                    isum = __builtin_amdgcn_sdot4(int(hi.w), xq[n][7], isum, false);
                    acc[r][n] += (float) isum * (d * dx[n]);
                }
            }
        }
        if (!Tp2 || g + 1 < n_groups)
            __syncthreads();
    }
    if constexpr (Tp2) {
        scatter_down<NT>(out, order, tile, expert_rows, row0, tx, ty, acc);
        return;
    }
    const unsigned n4 = tile.count * 16;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if constexpr (Sorted) {
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                const unsigned slot = tx + n * NT;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    sm.e[slot][ty + 16 * r] = acc[4 * p + r][n];
            }
        } else if ((ty >> 2) == unsigned(p)) {
            const int crb = (ty & 3) * RR;
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                const int slot = tx + NT * n;
#pragma unroll
                for (int r = 0; r < RR; ++r)
                    sm.e[slot][crb + r] = acc[r][n];
            }
        }
        __syncthreads();
        const unsigned cbase = row0 + p * 64;
        for (unsigned i = tid; i < n4; i += 256) {
            const unsigned slot = i >> 4, c4 = (i & 15) << 2;
            if (cbase + c4 < expert_rows) {
                const unsigned orig = order[tile.first + slot];
                *reinterpret_cast<float4 *>(out + size_t(orig) * expert_rows + cbase + c4) =
                    *reinterpret_cast<const float4 *>(&sm.e[slot][c4]);
            }
        }
        if (p == 0)
            __syncthreads();
    }
}


} // namespace repacked
} // namespace minfer::quant
