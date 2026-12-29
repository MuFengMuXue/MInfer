#pragma once

// Schedule adapted from Bram Mittendorff's Q8 GEMM generator.
// https://github.com/G0ldd1/ruby-gfx906/blob/7a5f808/src/kernels/mmq_sg_asm.py
// Copyright (c) 2026 G0ldd1, MIT. See third_party/ruby-gfx906/LICENSE.
#include "kernels/gemm/repacked.hip.hpp"

namespace minfer::quant::repacked {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && defined(__OPTIMIZE__)
// A wave owns 64 rows x 32 tokens. Each iteration consumes one K=128
// activation stripe in two halves. transpose_q8 puts all FP16 scales
// immediately after the payload, with both planes grouped by 64 rows.
__device__ __forceinline__ void q8_gfx906(const WRow &w, const int8_t *x, const float *xs,
                                         unsigned row, unsigned token, unsigned tokens,
                                         float (&acc)[32]) {
    const unsigned lane = row % 64;
    const unsigned group = row - lane;
    const unsigned k = w.blocks * 32;
    const unsigned weight = group * k + lane * 16;
    const unsigned scale = w.rows * k + (group * w.blocks + lane) * sizeof(uint16_t);
    using Resource = unsigned __attribute__((ext_vector_type(4)));
    const auto base = reinterpret_cast<uintptr_t>(w.payload);
    const Resource buffer = {unsigned(base), unsigned(base >> 32), w.rows * w.blocks * 34, 0x20000};
    const auto *values = x + token * 128;
    const auto *scales = xs + token * 4;
    unsigned remaining = w.blocks / 4;
    unsigned offset = 0, qbase = 0, dbase = 0, q, d, ds;

    // mi_weights alternates v12..29 and v30..47. A half stripe advances
    // 4096 bytes in the payload and 256 in the scales (offset >> 4).
    // mi_pair alternates s36..71 and s0..31 + s72..75. Only one pair is
    // outstanding at each lgkmcnt wait. Leave s32..35 to the compiler.
    // mi_half primes the next weights and the next half's first pair
    // unless this is the final half. v9 brings activation lines into L2.
    // v48..51 hold dot/scale temporaries and v52..83 the 32 accumulators.
    // Each dot is an exact int32 sum followed by one scaled FMA, in K order.
    asm volatile(R"(
        .macro mi_weights r
            .irp j,0,4,8,12
                buffer_load_dwordx4 v[\r+\j:\r+\j+3], %[weight], %[buffer], %[offset] offen offset:256*\j
            .endr
            s_lshr_b32 %[ds], %[offset], 4
            buffer_load_ushort v[\r+16], %[scale], %[buffer], %[ds] offen
            buffer_load_ushort v[\r+17], %[scale], %[buffer], %[ds] offen offset:128
        .endm

        .macro mi_pair a, b
            .irp j,0,1
                s_load_dwordx16 s[\a+16*\j:\a+16*\j+15], %[values], %[q]
                s_load_dwordx2 s[\b+2*\j:\b+2*\j+1], %[scales], %[d]
                s_add_u32 %[q], %[q], 128
                s_add_u32 %[d], %[d], 16
            .endr
        .endm

        .macro mi_dot r, a, b, t
            v_dot4_i32_i8 v48, v[\r], s[\a], 0
            .irp j,1,2,3,4,5,6,7
                v_dot4_i32_i8 v48, v[\r+\j], s[\a+\j], v48
            .endr
            v_dot4_i32_i8 v49, v[\r+8], s[\a+8], 0
            .irp j,9,10,11,12,13,14,15
                v_dot4_i32_i8 v49, v[\r+\j], s[\a+\j], v49
            .endr
            v_cvt_f32_i32 v48, v48
            v_mul_f32 v50, s[\b], v[\r+16]
            v_fmac_f32 v[52+\t], v50, v48
            v_cvt_f32_i32 v49, v49
            v_mul_f32 v51, s[\b+1], v[\r+17]
            v_fmac_f32 v[52+\t], v51, v49
        .endm

        .macro mi_half r, next, second
            s_waitcnt vmcnt(0)
            v_cvt_f32_f16 v[\r+16], v[\r+16]
            v_cvt_f32_f16 v[\r+17], v[\r+17]
            .if \second
                s_cmp_eq_u32 %[remaining], 1
                s_cbranch_scc1 2f
                s_add_u32 %[qbase], %[qbase], %[qstep]
                s_add_u32 %[dbase], %[dbase], %[dstep]
            .else
                s_add_u32 %[qbase], %[qbase], 64
                s_add_u32 %[dbase], %[dbase], 8
            .endif
            s_add_u32 %[offset], %[offset], 4096
            mi_weights \next
            v_add_u32 v9, %[qbase], %[line]
            global_load_dword v9, v9, %[values]
        2:
            .irp t,0,4,8,12,16,20,24,28
                s_waitcnt lgkmcnt(0)
                mi_pair 0, 72
                mi_dot \r, 36, 68, \t
                mi_dot \r, 52, 70, \t+1
                s_waitcnt lgkmcnt(0)
                .if \t == 28
                    .if \second
                        s_cmp_eq_u32 %[remaining], 1
                        s_cbranch_scc1 3f
                    .endif
                    s_mov_b32 %[q], %[qbase]
                    s_mov_b32 %[d], %[dbase]
                .endif
                mi_pair 36, 68
            3:
                mi_dot \r, 0, 72, \t+2
                mi_dot \r, 16, 74, \t+3
            .endr
        .endm

        s_waitcnt vmcnt(0) lgkmcnt(0)
        mi_weights 12
        s_mov_b32 %[q], 0
        s_mov_b32 %[d], 0
        mi_pair 36, 68
    1:
        mi_half 12, 30, 0
        mi_half 30, 12, 1
        s_sub_u32 %[remaining], %[remaining], 1
        s_cmp_lg_u32 %[remaining], 0
        s_cbranch_scc1 1b

        .purgem mi_weights
        .purgem mi_pair
        .purgem mi_dot
        .purgem mi_half
    )"
        : "+{v52}"(acc[0]), "+{v53}"(acc[1]), "+{v54}"(acc[2]), "+{v55}"(acc[3]),
          "+{v56}"(acc[4]), "+{v57}"(acc[5]), "+{v58}"(acc[6]), "+{v59}"(acc[7]),
          "+{v60}"(acc[8]), "+{v61}"(acc[9]), "+{v62}"(acc[10]), "+{v63}"(acc[11]),
          "+{v64}"(acc[12]), "+{v65}"(acc[13]), "+{v66}"(acc[14]), "+{v67}"(acc[15]),
          "+{v68}"(acc[16]), "+{v69}"(acc[17]), "+{v70}"(acc[18]), "+{v71}"(acc[19]),
          "+{v72}"(acc[20]), "+{v73}"(acc[21]), "+{v74}"(acc[22]), "+{v75}"(acc[23]),
          "+{v76}"(acc[24]), "+{v77}"(acc[25]), "+{v78}"(acc[26]), "+{v79}"(acc[27]),
          "+{v80}"(acc[28]), "+{v81}"(acc[29]), "+{v82}"(acc[30]), "+{v83}"(acc[31]),
          [offset] "+&s"(offset), [remaining] "+&s"(remaining), [ds] "=&s"(ds),
          [qbase] "+&s"(qbase), [dbase] "+&s"(dbase), [q] "=&s"(q), [d] "=&s"(d)
        : [buffer] "s"(buffer), [weight] "v"(weight), [scale] "v"(scale),
          [values] "s"(values), [scales] "s"(scales), [line] "v"((lane % 32) * 128),
          [qstep] "s"(tokens * 128 - 64), [dstep] "s"(tokens * 16 - 8)
        : "v9", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
          "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39",
          "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51",
          "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
          "s10", "s11", "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19",
          "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31",
          "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45",
          "s46", "s47", "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55",
          "s56", "s57", "s58", "s59", "s60", "s61", "s62", "s63", "s64", "s65",
          "s66", "s67", "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75", "scc", "memory");
}
#endif
} // namespace minfer::quant::repacked
