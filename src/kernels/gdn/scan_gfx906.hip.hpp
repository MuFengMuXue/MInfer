#pragma once

#include "kernels/gdn/common.hip.hpp"

namespace minfer::gdn {
namespace {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && defined(__OPTIMIZE__)
// Full chunks only: 8 key heads, 16 columns per block, and compile-time
// Values (16 for Qwen4 TP2, 24 for Qwen3.8-27B TP2). Input and output bases
// stay in SGPRs. The largest byte offset is bounded by the host dispatch.
// v32:39 hold K, v40:47 Q, v48:50 beta/decay/V, v51:54 prediction,
// v55:58 the previous output, and v60:70 the next chunk's global loads.
// Match HIP: round state * decay, then fuse k * delta with that product.
// The two decay multiplies between DPPs also satisfy the DPP RAW delay.
// SerialFma changes only the two lane-local dot products. Select the
// instruction sequence at assembly time, outside runtime control flow.
template <bool SerialFma, unsigned Values>
__device__ __forceinline__ void scan_chunks_gfx906(
    float (&state)[8], unsigned base, const float *qk, const float *conv,
    const float *gates, float *core, unsigned tokens, float scale) {
    constexpr unsigned channels = (16 + Values) * 128;
    constexpr unsigned gate_step = 8 * 2 * Values * 4;
    constexpr unsigned value_step = 8 * channels * 4;
    constexpr unsigned output_step = 8 * Values * 128 * 4;
    const unsigned tid = threadIdx.x, lane = tid % 16, col = tid / 16;
    const unsigned block_col = blockIdx.x * 16, h = block_col / 128;
    const unsigned key = (h % 8) * 128;
    // LDS has K, Q, V, beta and decay in two alternating 8768-byte tiles.
    unsigned kr = base + lane * 16, vr = base + 8192 + col * 4, gr = base + 8704;
    unsigned kw = base + tid * 16, vw = base + tid * 4;
    unsigned qi = (tid / 32 * 2048 + tid % 32 * 4) * 4;
    unsigned vi = (col * channels + lane) * 4;
    unsigned gi = tid * (2 * Values * 4), oi = (lane * (Values * 128) + col) * 4;
    unsigned reps = tokens / 8, step = 8768;
    const uint64_t vm = __ballot(tid < 128), gm = __ballot(tid < 8);
    // Store output 0 in every lane, then replace just lane i of each
    // 16-lane group with output i. Only the first eight lanes write back.
    constexpr uint64_t first = 0x0001000100010001ull;
    uint64_t ex;
    float result;
    asm volatile(R"(
        s_mov_b64 %[ex], exec
        global_load_dwordx4 v[60:63], %[qi], %[Q]
        global_load_dwordx4 v[64:67], %[qi], %[K]
        s_mov_b64 exec, %[vm]
        global_load_dword v68, %[vi], %[V]
        s_mov_b64 exec, %[gm]
        global_load_dword v69, %[gi], %[G]
        global_load_dword v70, %[gi], %[Gd]
        s_mov_b64 exec, %[ex]
1:
        // Publish the prefetched tile. The barrier also retires earlier LDS reads.
        s_waitcnt vmcnt(0)
        ds_write_b128 %[kw], v[60:63] offset:4096
        ds_write_b128 %[kw], v[64:67]
        s_mov_b64 exec, %[vm]
        ds_write_b32 %[vw], v68 offset:8192
        s_mov_b64 exec, %[gm]
        ds_write_b32 %[vw], v69 offset:8704
        ds_write_b32 %[vw], v70 offset:8736
        s_mov_b64 exec, %[ex]
        s_waitcnt lgkmcnt(0)
        s_barrier
        s_sub_u32 %[reps], %[reps], 1
        s_cmp_eq_u32 %[reps], 0
        s_cbranch_scc1 2f
        v_add_u32 %[qi], 0x10000, %[qi]
        v_add_u32 %[vi], %[value_step], %[vi]
        v_add_u32 %[gi], %[gate_step], %[gi]
        global_load_dwordx4 v[60:63], %[qi], %[Q]
        global_load_dwordx4 v[64:67], %[qi], %[K]
        s_mov_b64 exec, %[vm]
        global_load_dword v68, %[vi], %[V]
        s_mov_b64 exec, %[gm]
        global_load_dword v69, %[gi], %[G]
        global_load_dword v70, %[gi], %[Gd]
        s_mov_b64 exec, %[ex]
2:
        // Consume the current tile while the next global reads are in flight.
        ds_read_b128 v[32:35], %[k] offset:0
        ds_read_b128 v[36:39], %[k] offset:256
        ds_read2_b32 v[48:49], %[g] offset0:0 offset1:8
        ds_read_b32 v50, %[v] offset:0
        .irp step, 0,1,2,3,4,5,6,7
        s_waitcnt lgkmcnt(0)
        v_mul_f32 v51, %[s0], v32
        .if %[serial]
        v_fmac_f32 v51, %[s1], v33
        v_fmac_f32 v51, %[s2], v34
        v_fmac_f32 v51, %[s3], v35
        v_fmac_f32 v51, %[s4], v36
        v_fmac_f32 v51, %[s5], v37
        v_fmac_f32 v51, %[s6], v38
        v_fmac_f32 v51, %[s7], v39
        .else
        v_mul_f32 v52, %[s1], v33
        v_mul_f32 v53, %[s2], v34
        v_mul_f32 v54, %[s3], v35
        v_fmac_f32 v51, %[s4], v36
        v_fmac_f32 v52, %[s5], v37
        v_fmac_f32 v53, %[s6], v38
        v_fmac_f32 v54, %[s7], v39
        .endif
        ds_read_b128 v[40:43], %[k] offset:(4096 + 512 * \step)
        ds_read_b128 v[44:47], %[k] offset:(4352 + 512 * \step)
        .if !%[serial]
        v_add_f32 v51, v51, v52
        v_add_f32 v53, v53, v54
        v_add_f32 v51, v51, v53
        .endif
        v_mul_f32 %[s0], v49, %[s0]
        v_mul_f32 %[s1], v49, %[s1]
        v_add_f32_dpp v51, v51, v51 quad_perm:[1,0,3,2]
        .if \step
        v_add_f32_dpp v55, v55, v55 quad_perm:[1,0,3,2]
        .endif
        v_mul_f32 %[s2], v49, %[s2]
        v_mul_f32 %[s3], v49, %[s3]
        v_add_f32_dpp v51, v51, v51 quad_perm:[2,3,0,1]
        .if \step
        v_add_f32_dpp v55, v55, v55 quad_perm:[2,3,0,1]
        .endif
        v_mul_f32 %[s4], v49, %[s4]
        v_mul_f32 %[s5], v49, %[s5]
        v_add_f32_dpp v51, v51, v51 row_half_mirror
        .if \step
        v_add_f32_dpp v55, v55, v55 row_half_mirror
        .endif
        v_mul_f32 %[s6], v49, %[s6]
        v_mul_f32 %[s7], v49, %[s7]
        v_add_f32_dpp v51, v51, v51 row_mirror
        .if \step
        v_add_f32_dpp v55, v55, v55 row_mirror
        .endif
        v_fma_f32 v51, -v49, v51, v50
        v_mul_f32 v51, v51, v48
        .if \step == 1
        v_mov_b32 %[out], v55
        .elseif \step == 2
        v_cndmask_b32 %[out], %[out], v55, %[m1]
        .elseif \step == 3
        v_cndmask_b32 %[out], %[out], v55, %[m2]
        .elseif \step == 4
        v_cndmask_b32 %[out], %[out], v55, %[m3]
        .elseif \step == 5
        v_cndmask_b32 %[out], %[out], v55, %[m4]
        .elseif \step == 6
        v_cndmask_b32 %[out], %[out], v55, %[m5]
        .elseif \step == 7
        v_cndmask_b32 %[out], %[out], v55, %[m6]
        .endif
        v_fmac_f32 %[s0], v32, v51
        v_fmac_f32 %[s1], v33, v51
        v_fmac_f32 %[s2], v34, v51
        v_fmac_f32 %[s3], v35, v51
        v_fmac_f32 %[s4], v36, v51
        v_fmac_f32 %[s5], v37, v51
        v_fmac_f32 %[s6], v38, v51
        v_fmac_f32 %[s7], v39, v51
        // The last four outstanding reads belong to the next step.
        .if \step < 7
        ds_read_b128 v[32:35], %[k] offset:(512 * (\step + 1))
        ds_read_b128 v[36:39], %[k] offset:(256 + 512 * (\step + 1))
        ds_read2_b32 v[48:49], %[g] offset0:(\step + 1) offset1:(\step + 9)
        ds_read_b32 v50, %[v] offset:(64 * (\step + 1))
        s_waitcnt lgkmcnt(4)
        .else
        s_waitcnt lgkmcnt(0)
        .endif
        v_mul_f32 v55, %[s0], v40
        .if %[serial]
        v_fmac_f32 v55, %[s1], v41
        v_fmac_f32 v55, %[s2], v42
        v_fmac_f32 v55, %[s3], v43
        v_fmac_f32 v55, %[s4], v44
        v_fmac_f32 v55, %[s5], v45
        v_fmac_f32 v55, %[s6], v46
        v_fmac_f32 v55, %[s7], v47
        .else
        v_mul_f32 v56, %[s1], v41
        v_mul_f32 v57, %[s2], v42
        v_mul_f32 v58, %[s3], v43
        v_fmac_f32 v55, %[s4], v44
        v_fmac_f32 v56, %[s5], v45
        v_fmac_f32 v57, %[s6], v46
        v_fmac_f32 v58, %[s7], v47
        v_add_f32 v55, v55, v56
        v_add_f32 v57, v57, v58
        v_add_f32 v55, v55, v57
        .endif
        .endr
        s_nop 1
        v_add_f32_dpp v55, v55, v55 quad_perm:[1,0,3,2]
        s_nop 1
        v_add_f32_dpp v55, v55, v55 quad_perm:[2,3,0,1]
        s_nop 1
        v_add_f32_dpp v55, v55, v55 row_half_mirror
        s_nop 1
        v_add_f32_dpp v55, v55, v55 row_mirror
        v_cndmask_b32 %[out], %[out], v55, %[m7]
        v_mul_f32 %[out], %[scale], %[out]
        s_and_b64 exec, %[ex], %[lanes]
        global_store_dword %[oi], %[out], %[O]
        s_mov_b64 exec, %[ex]
        v_add_u32 %[oi], %[output_step], %[oi]
        v_add_u32 %[kw], %[step], %[kw]
        v_add_u32 %[vw], %[step], %[vw]
        v_add_u32 %[k], %[step], %[k]
        v_add_u32 %[v], %[step], %[v]
        v_add_u32 %[g], %[step], %[g]
        s_sub_u32 %[step], 0, %[step]
        s_cmp_lg_u32 %[reps], 0
        s_cbranch_scc1 1b
        s_waitcnt vmcnt(0)
)"
        : [reps] "+&s"(reps), [step] "+&s"(step), [ex] "=&s"(ex),
          [k] "+&v"(kr), [g] "+&v"(gr), [v] "+&v"(vr), [kw] "+&v"(kw), [vw] "+&v"(vw),
          [qi] "+&v"(qi), [vi] "+&v"(vi), [gi] "+&v"(gi), [oi] "+&v"(oi),
          [out] "=&v"(result),
          [s0] "+&v"(state[0]), [s1] "+&v"(state[1]), [s2] "+&v"(state[2]), [s3] "+&v"(state[3]),
          [s4] "+&v"(state[4]), [s5] "+&v"(state[5]), [s6] "+&v"(state[6]), [s7] "+&v"(state[7])
        : [serial] "i"(int(SerialFma)),
          [gate_step] "i"(int(gate_step)), [value_step] "i"(int(value_step)),
          [output_step] "i"(int(output_step)),
          [Q] "s"(qk + key), [K] "s"(qk + key + 1024), [V] "s"(conv + 2048 + block_col),
          [G] "s"(gates + h), [Gd] "s"(gates + h + Values), [O] "s"(core + block_col),
          [vm] "s"(vm), [gm] "s"(gm), [scale] "s"(scale),
          [lanes] "s"(0x00ff00ff00ff00ffull),
          [m1] "s"(first << 1),
          [m2] "s"(first << 2),
          [m3] "s"(first << 3),
          [m4] "s"(first << 4),
          [m5] "s"(first << 5),
          [m6] "s"(first << 6),
          [m7] "s"(first << 7)
        : "memory", "vcc", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39",
          "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49",
          "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "scc",
          "v60", "v61", "v62", "v63", "v64", "v65", "v66", "v67", "v68", "v69", "v70");
}
#endif
} // namespace
} // namespace minfer::gdn
