#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "rawmetal_math.h"
#include "rawmetal_abi.h"
using namespace metal;

// ============================================================================
// 8. Single-Copy ANE 4-bit (model.hwx: hf4 & universal M1-M5 lut4) MLP Kernels
//    Reads Apple Neural Engine's compiled 4-bit model.hwx pages directly via
//    zero-copy mmap: 4.0 bpw, zero per-group scales/biases.
//    Unified <bool IS_LUT4> templates instantiate both hf4 (uniform 4-bit +
//    per-channel scale/offset) and lut4 (non-uniform 16-entry FP16 LUT read
//    directly from chunk header bytes [0..31] into a 1 KB TG byte-pair table).
//    Section 8a: G=8 layout (256 rows/slot across 16 chunks)
//    Section 8b: G=32 + G_tail layout (512 rows/slot across 16 chunks)
// ============================================================================

// Optional PSO specialization constants (default/undefined falls back transparently to AneShareParams)
constant uint FC_ANE_HID   [[function_constant(0)]];
constant uint FC_ANE_INTER [[function_constant(1)]];
constant uint FC_ANE_SUB   [[function_constant(2)]];
constant uint FC_ANE_DK    [[function_constant(3)]];
constant uint FC_ANE_NSB   [[function_constant(4)]];
constant uint FC_ANE_HDR   [[function_constant(5)]];
constant bool FC_ANE_IS_LUT [[function_constant(6)]]; // false=hf4 uniform, true=lut4 16-entry LUT
constant bool FC_ANE_IS_G32 [[function_constant(7)]]; // false=G=8 (256 rows/slot), true=G=32 (512 rows/slot)

inline half2 ane_dq4_f16_xored(uint w_xored, uint sh) {
    uint u = w_xored >> sh;
    return as_type<half2>(ushort2(u & 0xFu, (u >> 4) & 0xFu) | ushort2(0x6400u));
}

template<uint TG_THREADS>
inline void ane_load_lut2(
    const device uint* chunk0,
    threadgroup half2* s_lut2,
    uint tid
) {
    const device half* lv = (const device half*)chunk0;
    if (TG_THREADS >= 256u) {
        s_lut2[tid] = half2(lv[tid & 15u], lv[tid >> 4]);
    } else {
        s_lut2[tid]        = half2(lv[tid & 15u], lv[tid >> 4]);
        s_lut2[tid + 128u] = half2(lv[(tid + 128u) & 15u], lv[(tid + 128u) >> 4]);
    }
}

// Prefills a 1 KiB byte-pair LUT for hf4: byte b -> half2((b & 15) ^ 8, (b >> 4) ^ 8) (exact integers 0..15).
// Replaces 16 shift+mask+i2f ops per uint word with 4 TG lookups (identical ALU path to lut4 -> 466-495 GB/s!).
inline void ane_prefill_hf4_lut2(threadgroup half2* s_lut2, uint tid) {
    uint b0 = tid;
    uint b1 = tid + 128u;
    s_lut2[b0] = half2(half((b0 & 15u) ^ 8u), half((b0 >> 4) ^ 8u));
    s_lut2[b1] = half2(half((b1 & 15u) ^ 8u), half((b1 >> 4) ^ 8u));
}

template<bool IS_LUT4>
inline void ane_qmv_acc8_f1(
    uint w_raw, float xv,
    const threadgroup half2* s_lut2,
    thread float* acc
) {
    if (IS_LUT4) {
        #pragma clang loop unroll(full)
        for (uint cp = 0u; cp < 4u; ++cp) {
            half2 ww = s_lut2[(w_raw >> (8u * cp)) & 0xFFu];
            acc[2u * cp + 0u] = fma(float(ww.x), xv, acc[2u * cp + 0u]);
            acc[2u * cp + 1u] = fma(float(ww.y), xv, acc[2u * cp + 1u]);
        }
    } else {
        uint wx = w_raw ^ 0x88888888u;
        #pragma clang loop unroll(full)
        for (uint cp = 0u; cp < 4u; ++cp) {
            uint u = wx >> (8u * cp);
            half2 ww = half2(ushort2(u & 0xFu, (u >> 4) & 0xFu));
            acc[2u * cp + 0u] = fma(float(ww.x), xv, acc[2u * cp + 0u]);
            acc[2u * cp + 1u] = fma(float(ww.y), xv, acc[2u * cp + 1u]);
        }
    }
}

template<bool IS_LUT4>
inline void ane_store_b8_noscale(
    uint w_raw,
    const threadgroup half2* s_lut2,
    const thread half2 zp[4],
    threadgroup half2* dst
) {
    if (IS_LUT4) {
        dst[0] = s_lut2[(w_raw >>  0u) & 0xFFu];
        dst[1] = s_lut2[(w_raw >>  8u) & 0xFFu];
        dst[2] = s_lut2[(w_raw >> 16u) & 0xFFu];
        dst[3] = s_lut2[(w_raw >> 24u) & 0xFFu];
    } else {
        // Direct ushort2->half2 avoids MTLMathModeRelaxed reassociating (q+1024)-1024-zp -> (q+1024)-(1024+zp)!
        uint wx = w_raw ^ 0x88888888u;
        dst[0] = half2(ushort2((wx >>  0u) & 0xFu, (wx >>  4u) & 0xFu)) - zp[0];
        dst[1] = half2(ushort2((wx >>  8u) & 0xFu, (wx >> 12u) & 0xFu)) - zp[1];
        dst[2] = half2(ushort2((wx >> 16u) & 0xFu, (wx >> 20u) & 0xFu)) - zp[2];
        dst[3] = half2(ushort2((wx >> 24u) & 0xFu, (wx >> 28u) & 0xFu)) - zp[3];
    }
}

template<bool IS_LUT4>
inline void ane_store_b8(
    uint w_raw,
    const threadgroup half2* s_lut2,
    const thread half2 sc[4],
    const thread half2 bi[4],
    threadgroup half2* dst
) {
    if (IS_LUT4) {
        dst[0] = s_lut2[(w_raw >>  0u) & 0xFFu] * sc[0];
        dst[1] = s_lut2[(w_raw >>  8u) & 0xFFu] * sc[1];
        dst[2] = s_lut2[(w_raw >> 16u) & 0xFFu] * sc[2];
        dst[3] = s_lut2[(w_raw >> 24u) & 0xFFu] * sc[3];
    } else {
        uint wx = w_raw ^ 0x88888888u;
        dst[0] = fma(ane_dq4_f16_xored(wx,  0u) - half2(1024.0h), sc[0], bi[0]);
        dst[1] = fma(ane_dq4_f16_xored(wx,  8u) - half2(1024.0h), sc[1], bi[1]);
        dst[2] = fma(ane_dq4_f16_xored(wx, 16u) - half2(1024.0h), sc[2], bi[2]);
        dst[3] = fma(ane_dq4_f16_xored(wx, 24u) - half2(1024.0h), sc[3], bi[3]);
    }
}

// ============================================================================
// 8a. Single-Copy ANE 4-bit G=8 MLP Kernels (hf4 & lut4)
// ============================================================================

template<uint BM_TILES, bool IS_LUT4>
inline void ane_mma4_bm(
    uint2 w_lo, uint2 w_hi, uint sh,
    const threadgroup half2* s_lut2,
    const thread simdgroup_half8x8 Af[BM_TILES][4],
    thread simdgroup_float8x8* C,
    uint c_stride
) {
    uint w[4] = {w_lo.x, w_lo.y, w_hi.x, w_hi.y};
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        simdgroup_half8x8 B;
        half2 h = IS_LUT4 ? s_lut2[(w[q] >> sh) & 0xFFu] : ane_dq4_f16_xored(w[q], sh);
        B.thread_elements()[0] = h.x;
        B.thread_elements()[1] = h.y;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            simdgroup_multiply_accumulate(C[r * c_stride], Af[r][q], B, C[r * c_stride]);
        }
    }
}

// Register-direct single-pass AMX SwiGLU (BM=8/16/24, G=8, 0 sB SRAM; lut4 aliases s_lut2 in red_g!)
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_swiglu_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup float*          red_g,
    threadgroup float*          red_u,
    threadgroup float*          red_sx,
    uint2 tgid,
    uint  lane,
    uint  sg
) {
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS       = SUB >> 3;
    const uint tgs_sb    = SUB >> 4;
    const uint total_tgs = NSB * tgs_sb;

    const uint m0 = tgid.y * BM;
    if (tgid.x >= total_tgs || m0 >= p.M) return;

    const uint sb    = tgid.x / tgs_sb;
    const uint rem   = tgid.x - sb * tgs_sb;
    const uint slot0 = (rem >> 4) * 2u;
    const uint ch    = rem & 15u;
    const uint G0    = sb * NGS + slot0 * 16u + ch;
    const uint G1    = G0 + 16u;

    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    const device uint* ch_g = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g];
    const device uint* ch_u = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u];

    const uint tid = sg * 32u + lane;
    threadgroup half2* s_lut2_g = IS_LUT4 ? (threadgroup half2*)red_g : nullptr;
    threadgroup half2* s_lut2_u = IS_LUT4 ? (s_lut2_g + 256u) : nullptr;
    if (IS_LUT4) {
        ane_load_lut2<TG_THREADS>(ch_g, s_lut2_g, tid);
        ane_load_lut2<TG_THREADS>(ch_u, s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh  = 4u * fn;

    const device uint* pg0 = ch_g + 16u + (ulong)slot0 * gw_g + hdr_g + 4u * fm;
    const device uint* pg1 = pg0 + gw_g;
    const device uint* pu0 = ch_u + 16u + (ulong)slot0 * gw_u + hdr_u + 4u * fm;
    const device uint* pu1 = pu0 + gw_u;
    const bool even_u4_g = (hdr_g & 2u) == 0u;
    const bool even_u4_u = (hdr_u & 2u) == 0u;

    bool mok[BM_TILES];
    const device half* xr[BM_TILES];
    float sx[BM_TILES];
    simdgroup_float8x8 Cg[BM_TILES][2];
    simdgroup_float8x8 Cu[BM_TILES][2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint gm = m0 + r * 8u + fm;
        mok[r] = gm < p.M;
        xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * HID;
        sx[r]  = 0.0f;
        Cg[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cg[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint ko = sg * 32u; ko < HID; ko += KS * 32u) {
        simdgroup_half8x8 Af[BM_TILES][4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
            half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
            if (!IS_LUT4) {
                sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
            }
            Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
            Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
            Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
            Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
        }

        uint4 w0 = even_u4_g ? *(const device uint4*)(pg0 + ko)
                             : uint4(*(const device uint2*)(pg0 + ko), *(const device uint2*)(pg0 + ko + 2u));
        uint4 w1 = *(const device uint4*)(pg1 + ko);
        if (!IS_LUT4) { w0 ^= uint4(0x88888888u); w1 ^= uint4(0x88888888u); }
        ane_mma4_bm<BM_TILES, IS_LUT4>(w0.xy, w0.zw, sh, s_lut2_g, Af, &Cg[0][0], 2u);

        uint4 w2 = even_u4_u ? *(const device uint4*)(pu0 + ko)
                             : uint4(*(const device uint2*)(pu0 + ko), *(const device uint2*)(pu0 + ko + 2u));
        ane_mma4_bm<BM_TILES, IS_LUT4>(w1.xy, w1.zw, sh, s_lut2_g, Af, &Cg[0][1], 2u);

        uint4 w3 = *(const device uint4*)(pu1 + ko);
        if (!IS_LUT4) { w2 ^= uint4(0x88888888u); w3 ^= uint4(0x88888888u); }
        ane_mma4_bm<BM_TILES, IS_LUT4>(w2.xy, w2.zw, sh, s_lut2_u, Af, &Cu[0][0], 2u);
        ane_mma4_bm<BM_TILES, IS_LUT4>(w3.xy, w3.zw, sh, s_lut2_u, Af, &Cu[0][1], 2u);
    }

    if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint row = r * 8u + fm;
        if (!IS_LUT4) {
            sx[r] += simd_shuffle_xor(sx[r], 1);
            sx[r] += simd_shuffle_xor(sx[r], 8);
            if (fn == 0u) red_sx[sg * BM + row] = sx[r];
        }
        uint base0 = (sg * 2u + 0u) * (BM * 8u) + row * 8u + fn;
        uint base1 = (sg * 2u + 1u) * (BM * 8u) + row * 8u + fn;
        red_g[base0]      = Cg[r][0].thread_elements()[0];
        red_g[base0 + 1u] = Cg[r][0].thread_elements()[1];
        red_g[base1]      = Cg[r][1].thread_elements()[0];
        red_g[base1 + 1u] = Cg[r][1].thread_elements()[1];
        red_u[base0]      = Cu[r][0].thread_elements()[0];
        red_u[base0 + 1u] = Cu[r][0].thread_elements()[1];
        red_u[base1]      = Cu[r][1].thread_elements()[0];
        red_u[base1 + 1u] = Cu[r][1].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 2u * BM * 8u; e += TG_THREADS) {
        uint t  = (e >= BM * 8u) ? 1u : 0u;
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M) {
            float g = 0.0f, u = 0.0f, sx_tot = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) {
                g += red_g[(k * 2u + t) * (BM * 8u) + rc];
                u += red_u[(k * 2u + t) * (BM * 8u) + rc];
                if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
            }
            uint oc = ((t == 0u) ? G0 : G1) * 8u + c;
            float gv, uv;
            if (IS_LUT4) {
                gv = g * SO[oc].x;
                uv = u * SO[INTER + oc].x;
            } else {
                float2 so_g = SO[oc];
                float2 so_u = SO[INTER + oc];
                gv = (g - so_g.y * sx_tot) * so_g.x;
                uv = (u - so_u.y * sx_tot) * so_u.x;
            }
            Y[(ulong)gm_out * INTER + oc] = clamp_f16(silu_f32(gv) * uv);
        }
    }
}

// Register-direct single-pass AMX Split-K down_proj (BM=8/16/24, KS=4, G=8; supports sk=n_tg.z <= 2*NSB!)
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_down_sk_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup float*          red,
    threadgroup float*          red_sx,
    uint3 tgid,
    uint3 n_tg,
    uint  lane,
    uint  sg
) {
    constexpr uint TN = 4u;
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint total_tgx    = ((slots_per_ch + 3u) >> 2) * 16u;

    const uint m0 = tgid.y * BM;
    const uint sk = min(max(1u, n_tg.z), n_q);
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;
    if (tgid.x >= total_tgx || m0 >= p.M || tgid.z >= sk || q_start >= q_end) return;

    const uint slot0 = (tgid.x >> 4) * TN;
    const uint ch    = tgid.x & 15u;
    const uint tid   = sg * 32u + lane;
    const uint qid   = lane >> 2;
    const uint fm    = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh    = 4u * fn;

    const uint s0 = min(slot0 + 0u, slots_per_ch - 1u);
    const uint s1 = min(slot0 + 1u, slots_per_ch - 1u);
    const uint s2 = min(slot0 + 2u, slots_per_ch - 1u);
    const uint s3 = min(slot0 + 3u, slots_per_ch - 1u);

    constexpr uint N_OUT = (TN * BM * 8u + TG_THREADS - 1u) / TG_THREADS;
    float out_acc[N_OUT];
    #pragma clang loop unroll(full)
    for (uint oi = 0u; oi < N_OUT; ++oi) out_acc[oi] = 0.0f;

    threadgroup half2* s_lut2 = IS_LUT4 ? (threadgroup half2*)red : nullptr;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;

        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<TG_THREADS>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* pw_base = chunk_base + 16u + hdr + 4u * fm;
        const device uint* pw0 = pw_base + (ulong)s0 * gw;
        const device uint* pw1 = pw_base + (ulong)s1 * gw;
        const device uint* pw2 = pw_base + (ulong)s2 * gw;
        const device uint* pw3 = pw_base + (ulong)s3 * gw;
        const bool even_u4 = (hdr & 2u) == 0u;
        const bool ok_u4_1 = even_u4 || ((s1 & 1u) == 1u);
        const bool ok_u4_2 = even_u4 || ((s2 & 1u) == 1u);
        const bool ok_u4_3 = even_u4 || ((s3 & 1u) == 1u);

        bool mok[BM_TILES];
        const device half* xr[BM_TILES];
        float sx[BM_TILES];
        simdgroup_float8x8 C[BM_TILES][TN];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint gm = m0 + r * 8u + fm;
            mok[r] = gm < p.M;
            xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * INTER + (ulong)q * DK;
            sx[r]  = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) C[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint ko = sg * 32u; ko < DK; ko += KS * 32u) {
            simdgroup_half8x8 Af[BM_TILES][4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_TILES; ++r) {
                half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
                half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
                if (!IS_LUT4) {
                    sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                           + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
                }
                Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
                Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
                Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
                Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
            }

            const device uint* p0 = pw0 + ko;
            const device uint* p1 = pw1 + ko;
            const device uint* p2 = pw2 + ko;
            const device uint* p3 = pw3 + ko;

            uint4 w0 = even_u4 ? *(const device uint4*)(p0)
                               : uint4(*(const device uint2*)(p0), *(const device uint2*)(p0 + 2u));
            uint4 w1 = ok_u4_1 ? *(const device uint4*)(p1)
                               : uint4(*(const device uint2*)(p1), *(const device uint2*)(p1 + 2u));
            if (!IS_LUT4) { w0 ^= uint4(0x88888888u); w1 ^= uint4(0x88888888u); }
            ane_mma4_bm<BM_TILES, IS_LUT4>(w0.xy, w0.zw, sh, s_lut2, Af, &C[0][0], TN);

            uint4 w2 = ok_u4_2 ? *(const device uint4*)(p2)
                               : uint4(*(const device uint2*)(p2), *(const device uint2*)(p2 + 2u));
            ane_mma4_bm<BM_TILES, IS_LUT4>(w1.xy, w1.zw, sh, s_lut2, Af, &C[0][1], TN);

            uint4 w3 = ok_u4_3 ? *(const device uint4*)(p3)
                               : uint4(*(const device uint2*)(p3), *(const device uint2*)(p3 + 2u));
            if (!IS_LUT4) { w2 ^= uint4(0x88888888u); w3 ^= uint4(0x88888888u); }
            ane_mma4_bm<BM_TILES, IS_LUT4>(w2.xy, w2.zw, sh, s_lut2, Af, &C[0][2], TN);
            ane_mma4_bm<BM_TILES, IS_LUT4>(w3.xy, w3.zw, sh, s_lut2, Af, &C[0][3], TN);
        }

        if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint so_down_base = 2u * INTER + q * HID;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint row = r * 8u + fm;
            if (!IS_LUT4) {
                sx[r] += simd_shuffle_xor(sx[r], 1);
                sx[r] += simd_shuffle_xor(sx[r], 8);
                if (fn == 0u) red_sx[sg * BM + row] = sx[r];
            }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
                red[base]      = C[r][t].thread_elements()[0];
                red[base + 1u] = C[r][t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint oi = 0u;
        for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
            uint t  = e / (BM * 8u);
            uint rc = e - t * (BM * 8u);
            uint m  = rc >> 3;
            uint c  = rc & 7u;
            uint gm_out = m0 + m;
            if (gm_out < p.M && (slot0 + t) < slots_per_ch) {
                float sx_tot = 0.0f;
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < KS; ++k) {
                    if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
                    acc += red[(k * TN + t) * (BM * 8u) + rc];
                }
                uint o = ((slot0 + t) * 16u + ch) * 8u + c;
                float out_v;
                if (IS_LUT4) {
                    out_v = acc * SO[so_down_base + o].x;
                } else {
                    float2 sd = SO[so_down_base + o];
                    out_v = (acc - sd.y * sx_tot) * sd.x;
                }
                out_acc[oi] += out_v;
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong sk_stride = (ulong)p.M * HID;
    uint oi = 0u;
    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M && (slot0 + t) < slots_per_ch) {
            uint o = ((slot0 + t) * 16u + ch) * 8u + c;
            partY[(ulong)tgid.z * sk_stride + (ulong)gm_out * HID + o] = out_acc[oi];
        }
    }
}

// Dedicated M=1 QMV gate+up+SiLU (G=8, hf4 & lut4) -> half Y[INTER]
template<bool IS_LUT4>
inline void ane_swiglu_m1_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint tgid,
    uint lane,
    uint sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint total_g      = NSB * NGS;
    if (tgid * 4u >= total_g) return;

    const uint sb_tg = (tgid * 4u) / NGS;
    const uint li_g  = sb_tg * 4u + 0u;
    const uint li_u  = sb_tg * 4u + 1u;
    if (IS_LUT4) {
        const uint tid = sg * 32u + lane;
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gidx = tgid * 4u + sg;
    if (gidx >= total_g) return;

    const uint rem   = gidx - sb_tg * NGS;
    const uint ch    = rem / slots_per_ch;
    const uint slot  = rem - ch * slots_per_ch;
    const uint G0    = sb_tg * NGS + slot * 16u + ch;

    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    const device uint* pg = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g]
                            + 16u + (ulong)slot * gw_g + hdr_g;
    const device uint* pu = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u]
                            + 16u + (ulong)slot * gw_u + hdr_u;

    float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;

    for (uint k = lane * 4u; k < HID; k += 128u) {
        half4 xv = *(const device half4*)(X + k);
        float4 xf = float4(xv);
        if (!IS_LUT4) sx += (xf.x + xf.y) + (xf.z + xf.w);
        uint2 g0 = *(const device uint2*)(pg + k);
        uint2 g1 = *(const device uint2*)(pg + k + 2u);
        uint2 u0 = *(const device uint2*)(pu + k);
        uint2 u1 = *(const device uint2*)(pu + k + 2u);
        uint gw4[4] = {g0.x, g0.y, g1.x, g1.y};
        uint uw4[4] = {u0.x, u0.y, u1.x, u1.y};
        float x4[4] = {xf.x, xf.y, xf.z, xf.w};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            ane_qmv_acc8_f1<IS_LUT4>(gw4[j], x4[j], s_lut2_g, ag);
            ane_qmv_acc8_f1<IS_LUT4>(uw4[j], x4[j], s_lut2_u, au);
        }
    }

    if (!IS_LUT4) sx = simd_sum(sx);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
        float g = simd_sum(ag[c]);
        float u = simd_sum(au[c]);
        if (lane == 0u) {
            uint oc = G0 * 8u + c;
            float gv, uv;
            if (IS_LUT4) {
                gv = g * SO[oc].x;
                uv = u * SO[INTER + oc].x;
            } else {
                float2 sg0 = SO[oc];
                float2 su0 = SO[INTER + oc];
                gv = (g - (sg0.y - 1024.0f) * sx) * sg0.x;
                uv = (u - (su0.y - 1024.0f) * sx) * su0.x;
            }
            Y[oc] = clamp_f16(silu_f32(gv) * uv);
        }
    }
}

// Dedicated M=1 QMV Split-K down_proj (G=8, hf4 & lut4; supports sk=n_tg.z <= 2*NSB!) -> partY[sk, HID]
template<bool IS_LUT4>
inline void ane_down_m1_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 3u) >> 2;
    if (tgid.x >= 16u * tg_per_ch || tgid.z >= n_q) return;

    const uint ch   = tgid.x / tg_per_ch;
    const uint slot = (tgid.x - ch * tg_per_ch) * 4u + sg;
    const bool slot_ok = (slot < slots_per_ch);
    const uint go   = slot * 16u + ch;
    const uint q    = tgid.z;
    const uint sb   = q >> 1;
    const uint li   = sb * 4u + 2u + (q & 1u);
    const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];

    if (IS_LUT4) {
        ane_load_lut2<128u>(chunk_base, s_lut2, sg * 32u + lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!slot_ok) return;

    const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint gw  = hdr + DK;
    const device uint* pw = chunk_base + 16u + (ulong)slot * gw + hdr;
    const device half* xr = X + (ulong)q * DK;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;

    for (uint k = lane * 4u; k < DK; k += 128u) {
        half4 xv = *(const device half4*)(xr + k);
        float4 xf = float4(xv);
        if (!IS_LUT4) sx += (xf.x + xf.y) + (xf.z + xf.w);
        uint2 u0 = *(const device uint2*)(pw + k);
        uint2 u1 = *(const device uint2*)(pw + k + 2u);
        uint w4[4] = {u0.x, u0.y, u1.x, u1.y};
        float x4[4] = {xf.x, xf.y, xf.z, xf.w};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            ane_qmv_acc8_f1<IS_LUT4>(w4[j], x4[j], s_lut2, acc);
        }
    }

    if (!IS_LUT4) sx = simd_sum(sx);
    const uint so_down_base = 2u * INTER + q * HID;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
        float v = simd_sum(acc[c]);
        if (lane == 0u) {
            uint o = go * 8u + c;
            float out_v;
            if (IS_LUT4) {
                out_v = v * SO[so_down_base + o].x;
            } else {
                float2 sd = SO[so_down_base + o];
                out_v = (v - (sd.y - 1024.0f) * sx) * sd.x;
            }
            partY[(ulong)q * HID + o] = out_v;
        }
    }
}

// BM=64, BN=64, BK=32 Tiled Prefill gate & up (G=8, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_tiled_gateup_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               gate_out,
    device float*               up_out,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint tiles_sb     = (NGS + 7u) >> 3;
    const uint total_tiles  = NSB * tiles_sb;
    const uint m0           = tgid.y * 64u;
    if (tgid.x >= total_tiles || m0 >= p.M || tgid.z >= 2u) return;

    const uint sb      = tgid.x / tiles_sb;
    const uint tile    = tgid.x - sb * tiles_sb;
    const uint li      = sb * 4u + tgid.z;
    const uint hdr     = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint gw      = hdr + HID;
    const uint so_base = tgid.z * INTER;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_slot  = tid >> 4;
    const uint w_k     = (tid & 15u) * 2u;
    const uint flat    = tile * 8u + w_slot;
    const bool flat_ok = flat < NGS;
    const uint flat_c  = flat_ok ? flat : 0u;
    const uint ch      = flat_c / slots_per_ch;
    const uint slot    = flat_c - ch * slots_per_ch;
    const uint G_s     = sb * NGS + slot * 16u + ch;
    const device uint* w_ptr = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                               + 16u + (ulong)slot * gw + hdr + w_k;

    half2 sc2[4], bi2[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 s0 = SO[so_base + G_s * 8u + 2u * c + 0u];
        float2 s1 = SO[so_base + G_s * 8u + 2u * c + 1u];
        sc2[c] = flat_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
        bi2[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x))
            : half2(0.0h);
    }

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + c_a);
            da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
        }

        uint2 u2 = flat_ok ? *(const device uint2*)(w_ptr + k0) : uint2(0u);
        uint ws[2] = {u2.x, u2.y};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            ane_store_b8<IS_LUT4>(ws[j], s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + j][w_slot * 8u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Y = (tgid.z == 0u) ? gate_out : up_out;
    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    uint G_out[4];
    bool G_ok[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint fo = tile * 8u + (sg_n >> 3) + j;
        G_ok[j] = fo < NGS;
        uint foc = G_ok[j] ? fo : 0u;
        uint co = foc / slots_per_ch;
        uint so = foc - co * slots_per_ch;
        G_out[j] = sb * NGS + so * 16u + co;
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if (G_ok[j]) {
                    *(device float2*)(yr + G_out[j] * 8u + fn) =
                        float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// BM=64, BN=64, BK=32 Single-Pass Tiled Prefill down_proj (+ residual add, G=8, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_tiled_down_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 7u) >> 3;
    const uint m0           = tgid.y * 64u;
    if (tgid.x >= 16u * tg_per_ch || m0 >= p.M) return;

    const uint ch    = tgid.x / tg_per_ch;
    const uint slot0 = (tgid.x - ch * tg_per_ch) * 8u;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_slot  = tid >> 4;
    const uint w_k     = (tid & 15u) * 2u;
    const uint slot    = slot0 + w_slot;
    const bool slot_ok = slot < slots_per_ch;
    const uint slot_c  = slot_ok ? slot : 0u;
    const uint go_s    = slot_c * 16u + ch;

    for (uint q = 0u; q < n_q; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;
        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* w_ptr = chunk_base + 16u + (ulong)slot_c * gw + hdr + w_k;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID;

        half2 sc2[4], bi2[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 s0 = SO[so_down_base + go_s * 8u + 2u * c + 0u];
            float2 s1 = SO[so_down_base + go_s * 8u + 2u * c + 1u];
            sc2[c] = slot_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
            bi2[c] = (!IS_LUT4 && slot_ok)
                ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x))
                : half2(0.0h);
        }

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k0 + c_a);
                da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
            }

            uint2 u2 = slot_ok ? *(const device uint2*)(w_ptr + k0) : uint2(0u);
            uint ws[2] = {u2.x, u2.y};
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                ane_store_b8<IS_LUT4>(ws[j], s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + j][w_slot * 8u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * HID;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint sl_out = slot0 + (sg_n >> 3) + j;
                if (sl_out < slots_per_ch) {
                    uint go = sl_out * 16u + ch;
                    device float2* yp = (device float2*)(yr + go * 8u + fn);
                    *yp = *yp + float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// Double-buffered BM=32, BN=32, BK=32 Fused SwiGLU (G=8, hf4 & lut4) -> half Y[M, INTER]
template<bool IS_LUT4>
inline void ane_swiglu_tiled32_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][36],
    threadgroup half            (*sBg)[32][36],
    threadgroup half            (*sBu)[32][36],
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint tiles_sb     = (NGS + 3u) >> 2;
    const uint total_tiles  = NSB * tiles_sb;
    const uint m0           = tgid.y * 32u;
    if (tgid.x >= total_tiles || m0 >= p.M || HID == 0u) return;

    const uint sb    = tgid.x / tiles_sb;
    const uint tile  = tgid.x - sb * tiles_sb;
    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;

    const uint w_slot  = tid >> 5;
    const uint w_k     = tid & 31u;
    const uint flat    = tile * 4u + w_slot;
    const bool flat_ok = flat < NGS;
    const uint flat_c  = flat_ok ? flat : 0u;
    const uint ch      = flat_c / slots_per_ch;
    const uint slot    = flat_c - ch * slots_per_ch;
    const uint G_s     = sb * NGS + slot * 16u + ch;

    const device uint* wg_ptr = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g]
                                + 16u + (ulong)slot * gw_g + hdr_g + w_k;
    const device uint* wu_ptr = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u]
                                + 16u + (ulong)slot * gw_u + hdr_u + w_k;

    half2 sc_g[4], bi_g[4], sc_u[4], bi_u[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 sog0 = SO[G_s * 8u + 2u * c + 0u];
        float2 sog1 = SO[G_s * 8u + 2u * c + 1u];
        float2 sou0 = SO[INTER + G_s * 8u + 2u * c + 0u];
        float2 sou1 = SO[INTER + G_s * 8u + 2u * c + 1u];
        sc_g[c] = flat_ok ? half2(half(sog0.x), half(sog1.x)) : half2(0.0h);
        bi_g[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(sog0.y - 1024.0f) * sog0.x), half(-(sog1.y - 1024.0f) * sog1.x)) : half2(0.0h);
        sc_u[c] = flat_ok ? half2(half(sou0.x), half(sou1.x)) : half2(0.0h);
        bi_u[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(sou0.y - 1024.0f) * sou0.x), half(-(sou1.y - 1024.0f) * sou1.x)) : half2(0.0h);
    }

    // Prologue: load k0=0 into buf 0
    {
        threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + c_a);
            da[0] = xp[0]; da[1] = xp[1];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h);
        }
        uint wg = flat_ok ? wg_ptr[0] : 0u;
        uint wu = flat_ok ? wu_ptr[0] : 0u;
        ane_store_b8<IS_LUT4>(wg, s_lut2_g, sc_g, bi_g, (threadgroup half2*)(&sBg[0][w_k][w_slot * 8u]));
        ane_store_b8<IS_LUT4>(wu, s_lut2_u, sc_u, bi_u, (threadgroup half2*)(&sBu[0][w_k][w_slot * 8u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        const uint cur = (k0 >> 5) & 1u;
        const uint nxt = cur ^ 1u;
        const uint k_nxt = k0 + 32u;
        const bool has_nxt = k_nxt < HID;

        half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
        uint nwg = 0u, nwu = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                nx0 = xp[0]; nx1 = xp[1];
            }
            if (flat_ok) {
                nwg = wg_ptr[k_nxt];
                nwu = wu_ptr[k_nxt];
            }
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], bg[2], bu[2];
            simdgroup_load(a[0],  &sA[cur][sg_m][kk], 36);
            simdgroup_load(a[1],  &sA[cur][sg_m + 8u][kk], 36);
            simdgroup_load(bg[0], &sBg[cur][kk][sg_n], 36);
            simdgroup_load(bg[1], &sBg[cur][kk][sg_n + 8u], 36);
            simdgroup_load(bu[0], &sBu[cur][kk][sg_n], 36);
            simdgroup_load(bu[1], &sBu[cur][kk][sg_n + 8u], 36);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
                simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu[j], acc_u[i][j]);
            }
        }

        if (has_nxt) {
            threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
            da[0] = nx0; da[1] = nx1;
            ane_store_b8<IS_LUT4>(nwg, s_lut2_g, sc_g, bi_g, (threadgroup half2*)(&sBg[nxt][w_k][w_slot * 8u]));
            ane_store_b8<IS_LUT4>(nwu, s_lut2_u, sc_u, bi_u, (threadgroup half2*)(&sBu[nxt][w_k][w_slot * 8u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    uint G_out[2];
    bool G_ok[2];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        uint fo = tile * 4u + (sg_n >> 3) + j;
        G_ok[j] = fo < NGS;
        uint foc = G_ok[j] ? fo : 0u;
        uint co = foc / slots_per_ch;
        uint so = foc - co * slots_per_ch;
        G_out[j] = sb * NGS + so * 16u + co;
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device half* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                if (G_ok[j]) {
                    float g0 = acc_g[i][j].thread_elements()[0], g1 = acc_g[i][j].thread_elements()[1];
                    float u0 = acc_u[i][j].thread_elements()[0], u1 = acc_u[i][j].thread_elements()[1];
                    *(device half2*)(yr + G_out[j] * 8u + fn) = clamp_f16x2(float2(silu_f32(g0) * u0, silu_f32(g1) * u1));
                }
            }
        }
    }
}

// Double-buffered Split-K BM=32, BN=32, BK=32 down_proj (G=8, hf4 & lut4) -> partY[sk, M, HID]
template<bool IS_LUT4>
inline void ane_down_tiled32_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][36],
    threadgroup half            (*sB)[32][36],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint3 n_tg,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 3u) >> 2;
    const uint m0           = tgid.y * 32u;
    if (tgid.x >= 16u * tg_per_ch || m0 >= p.M || DK == 0u) return;

    const uint ch       = tgid.x / tg_per_ch;
    const uint slot0    = (tgid.x - ch * tg_per_ch) * 4u;
    const uint sk       = min(max(1u, n_tg.z), n_q);
    if (tgid.z >= sk) return;
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;

    const uint w_slot  = tid >> 5;
    const uint w_k     = tid & 31u;
    const uint slot    = slot0 + w_slot;
    const bool slot_ok = slot < slots_per_ch;
    const uint slot_c  = slot_ok ? slot : 0u;
    const uint go_s    = slot_c * 16u + ch;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;
        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* w_ptr = chunk_base + 16u + (ulong)slot_c * gw + hdr + w_k;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID;

        half2 sc8[4], bi8[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 sd0 = SO[so_down_base + go_s * 8u + 2u * c + 0u];
            float2 sd1 = SO[so_down_base + go_s * 8u + 2u * c + 1u];
            sc8[c] = slot_ok ? half2(half(sd0.x), half(sd1.x)) : half2(0.0h);
            bi8[c] = (!IS_LUT4 && slot_ok)
                ? half2(half(-(sd0.y - 1024.0f) * sd0.x), half(-(sd1.y - 1024.0f) * sd1.x)) : half2(0.0h);
        }

        // Prologue for this q: load k0=0 into buf 0
        {
            threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + c_a);
                da[0] = xp[0]; da[1] = xp[1];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h);
            }
            uint w = slot_ok ? w_ptr[0] : 0u;
            ane_store_b8<IS_LUT4>(w, s_lut2, sc8, bi8, (threadgroup half2*)(&sB[0][w_k][w_slot * 8u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            const uint cur = (k0 >> 5) & 1u;
            const uint nxt = cur ^ 1u;
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < DK;

            half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
            uint nw = 0u;
            if (has_nxt) {
                if (gm_ok) {
                    const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                    nx0 = xp[0]; nx1 = xp[1];
                }
                if (slot_ok) nw = w_ptr[k_nxt];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[2], b[2];
                simdgroup_load(a[0], &sA[cur][sg_m][kk], 36);
                simdgroup_load(a[1], &sA[cur][sg_m + 8u][kk], 36);
                simdgroup_load(b[0], &sB[cur][kk][sg_n], 36);
                simdgroup_load(b[1], &sB[cur][kk][sg_n + 8u], 36);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }

            if (has_nxt) {
                threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
                da[0] = nx0; da[1] = nx1;
                ane_store_b8<IS_LUT4>(nw, s_lut2, sc8, bi8, (threadgroup half2*)(&sB[nxt][w_k][w_slot * 8u]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const ulong sk_off = (ulong)tgid.z * ((ulong)p.M * HID);

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = partY + sk_off + (ulong)gm * HID;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                uint sl_out = slot0 + (sg_n >> 3) + j;
                if (sl_out < slots_per_ch) {
                    uint go = sl_out * 16u + ch;
                    *(device float2*)(yr + go * 8u + fn) =
                        float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// ============================================================================
// 8b. Single-Copy ANE 4-bit G=32 (G_tail=16) MLP Kernels (hf4 & universal lut4)
//     Matches ANECompilerService S=32 output-channel tiling verbatim:
//       - Full slots (o < (O/512)*512): G=32 rows/chunk, 512 rows/slot across 16 NEs,
//         hdr_w in {24 (96B asym), 16 (64B sym/lut4), 0} + 4*K words (16B-aligned uint4/k)
//       - Tail slot  (rem = O%512 > 0): G_tail = rem/16 (e.g. 16 for O=4352),
//         tail_hdr_w = (hdr_w * G_tail)/32 + (G_tail/8)*K words
//     Drop-in ABI with G=8 kernels (same AneShareParams, FC_ANE_* 0..5, grids, TGs).
// ============================================================================

inline const device uint* ane_g32_locate_group8(
    const device uint*       W,
    constant AneShareParams& p,
    uint                     li,
    uint                     O,
    uint                     K,
    uint                     hdr_w,
    uint                     g8,
    thread uint&             out_k_stride
) {
    const uint full_slots = O >> 9;          // O / 512
    const uint full_g8    = full_slots << 6; // full_slots * 64
    const uint gw32       = hdr_w + 4u * K;
    if (g8 < full_g8) {
        const uint slot = g8 >> 6;
        const uint ch   = (g8 >> 2) & 15u;
        const uint sub  = g8 & 3u;
        out_k_stride = 4u;
        return W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                 + 16u + (ulong)slot * gw32 + hdr_w + sub;
    }
    const uint tail_g     = (O & 511u) >> 4; // 16 for SUB=4352 (supports 8, 16, 24)
    const uint tg_w       = tail_g >> 3;     // words per k in tail (2 for tail_g=16)
    const uint tail_hdr_w = (hdr_w * tail_g) >> 5;
    const uint t_rem      = g8 - full_g8;
    const uint ch         = t_rem / tg_w;
    const uint sub        = t_rem - ch * tg_w;
    out_k_stride = tg_w;
    return W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
             + 16u + (ulong)full_slots * gw32 + tail_hdr_w + sub;
}

template<uint BM_TILES, bool IS_LUT4>
inline void ane_g32_mma_u2_bm(
    uint2 w, uint sh,
    const threadgroup half2* s_lut2,
    const thread simdgroup_half8x8 Af[BM_TILES][4],
    uint qi,
    thread simdgroup_float8x8* C,
    uint c_stride
) {
    simdgroup_half8x8 B0, B1;
    half2 h0 = IS_LUT4 ? s_lut2[(w.x >> sh) & 0xFFu] : ane_dq4_f16_xored(w.x, sh);
    half2 h1 = IS_LUT4 ? s_lut2[(w.y >> sh) & 0xFFu] : ane_dq4_f16_xored(w.y, sh);
    B0.thread_elements()[0] = h0.x; B0.thread_elements()[1] = h0.y;
    B1.thread_elements()[0] = h1.x; B1.thread_elements()[1] = h1.y;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        simdgroup_multiply_accumulate(C[r * c_stride + 0u], Af[r][qi], B0, C[r * c_stride + 0u]);
        simdgroup_multiply_accumulate(C[r * c_stride + 1u], Af[r][qi], B1, C[r * c_stride + 1u]);
    }
}

template<uint BM_TILES, bool IS_LUT4>
inline void ane_g32_mma_u4_bm(
    uint4 w, uint sh,
    const threadgroup half2* s_lut2,
    const thread simdgroup_half8x8 Af[BM_TILES][4],
    uint qi,
    thread simdgroup_float8x8* C,
    uint c_stride
) {
    simdgroup_half8x8 B0, B1, B2, B3;
    half2 h0 = IS_LUT4 ? s_lut2[(w.x >> sh) & 0xFFu] : ane_dq4_f16_xored(w.x, sh);
    half2 h1 = IS_LUT4 ? s_lut2[(w.y >> sh) & 0xFFu] : ane_dq4_f16_xored(w.y, sh);
    half2 h2 = IS_LUT4 ? s_lut2[(w.z >> sh) & 0xFFu] : ane_dq4_f16_xored(w.z, sh);
    half2 h3 = IS_LUT4 ? s_lut2[(w.w >> sh) & 0xFFu] : ane_dq4_f16_xored(w.w, sh);
    B0.thread_elements()[0] = h0.x; B0.thread_elements()[1] = h0.y;
    B1.thread_elements()[0] = h1.x; B1.thread_elements()[1] = h1.y;
    B2.thread_elements()[0] = h2.x; B2.thread_elements()[1] = h2.y;
    B3.thread_elements()[0] = h3.x; B3.thread_elements()[1] = h3.y;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        simdgroup_multiply_accumulate(C[r * c_stride + 0u], Af[r][qi], B0, C[r * c_stride + 0u]);
        simdgroup_multiply_accumulate(C[r * c_stride + 1u], Af[r][qi], B1, C[r * c_stride + 1u]);
        simdgroup_multiply_accumulate(C[r * c_stride + 2u], Af[r][qi], B2, C[r * c_stride + 2u]);
        simdgroup_multiply_accumulate(C[r * c_stride + 3u], Af[r][qi], B3, C[r * c_stride + 3u]);
    }
}

// Dedicated M=1 QMV gate+up+SiLU (G=32 + G_tail=16, hf4 & lut4) -> half Y[INTER]
// Full 16B coalesced uint4 pw4[k] burst (k += 64, 1024 B/iter!) + 1 KiB prefilled byte-pair LUT for hf4
// (identical 4-lookup ALU path to lut4 -> 466-470 GB/s on M4 Max, 4.30x faster than Wave-0 hf4!).
template<bool IS_LUT4>
inline void ane_g32_swiglu_m1_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup float           (*s_gu)[2][32],
    threadgroup float*          s_sx,
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint tgid,
    uint lane,
    uint sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint tiles_sb = SUB >> 5;
    if (tgid >= NSB * tiles_sb) return;

    const uint sb     = tgid / tiles_sb;
    const uint tile32 = tgid - sb * tiles_sb;
    const uint oc0    = sb * SUB + tile32 * 32u;
    const uint tid    = sg * 32u + lane;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[sb * 4u + 0u], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[sb * 4u + 1u], s_lut2_u, tid);
    } else {
        ane_prefill_hf4_lut2(s_lut2_g, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint is_up = sg >> 1;           // 0 = gate (sg 0,1), 1 = up (sg 2,3)
    const uint k_sg  = sg & 1u;
    const uint k_tid = k_sg * 32u + lane; // 0..63
    const uint li    = sb * 4u + is_up;
    const uint hdr   = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint full_slots = SUB >> 9;
    const uint full_t32   = full_slots << 4;
    const uint gw32       = hdr + 4u * HID;
    const threadgroup half2* s_lut2 = IS_LUT4 ? ((is_up == 0u) ? s_lut2_g : s_lut2_u) : s_lut2_g;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 32u; ++c) acc[c] = 0.0f;
    float sx = 0.0f;

    if (tile32 < full_t32) {
        const uint slot = tile32 >> 4;
        const uint ch   = tile32 & 15u;
        const device uint4* pw4 = (const device uint4*)(W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                                                        + 16u + (ulong)slot * gw32 + hdr);
        for (uint k = k_tid; k < HID; k += 64u) {
            float xv = float(X[k]);
            if (!IS_LUT4) sx += xv;
            uint4 w = pw4[k];
            ane_qmv_acc8_f1<true>(w.x, xv, s_lut2, &acc[0]);
            ane_qmv_acc8_f1<true>(w.y, xv, s_lut2, &acc[8]);
            ane_qmv_acc8_f1<true>(w.z, xv, s_lut2, &acc[16]);
            ane_qmv_acc8_f1<true>(w.w, xv, s_lut2, &acc[24]);
        }
    } else {
        const uint tail_g     = (SUB & 511u) >> 4;
        const uint tail_hdr_w = (hdr * tail_g) >> 5;
        if (tail_g == 16u) {
            const uint ch0 = (tile32 - full_t32) * 2u;
            const ulong off_t = (ulong)p.lin_base_w[li] + 16u + (ulong)full_slots * gw32 + tail_hdr_w;
            const device uint2* pw0 = (const device uint2*)(W + off_t + (ulong)ch0 * p.lin_chunk_w[li]);
            const device uint2* pw1 = (const device uint2*)(W + off_t + (ulong)(ch0 + 1u) * p.lin_chunk_w[li]);
            for (uint k = k_tid; k < HID; k += 64u) {
                float xv = float(X[k]);
                if (!IS_LUT4) sx += xv;
                uint2 a = pw0[k];
                uint2 b = pw1[k];
                ane_qmv_acc8_f1<true>(a.x, xv, s_lut2, &acc[0]);
                ane_qmv_acc8_f1<true>(a.y, xv, s_lut2, &acc[8]);
                ane_qmv_acc8_f1<true>(b.x, xv, s_lut2, &acc[16]);
                ane_qmv_acc8_f1<true>(b.y, xv, s_lut2, &acc[24]);
            }
        } else {
            uint st0, st1, st2, st3;
            const device uint* p0 = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, tile32 * 4u + 0u, st0);
            const device uint* p1 = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, tile32 * 4u + 1u, st1);
            const device uint* p2 = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, tile32 * 4u + 2u, st2);
            const device uint* p3 = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, tile32 * 4u + 3u, st3);
            for (uint k = k_tid; k < HID; k += 64u) {
                float xv = float(X[k]);
                if (!IS_LUT4) sx += xv;
                ane_qmv_acc8_f1<true>(p0[k * st0], xv, s_lut2, &acc[0]);
                ane_qmv_acc8_f1<true>(p1[k * st1], xv, s_lut2, &acc[8]);
                ane_qmv_acc8_f1<true>(p2[k * st2], xv, s_lut2, &acc[16]);
                ane_qmv_acc8_f1<true>(p3[k * st3], xv, s_lut2, &acc[24]);
            }
        }
    }

    if (!IS_LUT4) {
        sx = simd_sum(sx);
        if (is_up == 0u && lane == 0u) s_sx[k_sg] = sx;
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 32u; ++c) {
        float v = simd_sum(acc[c]);
        if (lane == 0u) s_gu[is_up][k_sg][c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g = s_gu[0][0][lane] + s_gu[0][1][lane];
        float u = s_gu[1][0][lane] + s_gu[1][1][lane];
        uint oc = oc0 + lane;
        float gv, uv;
        if (IS_LUT4) {
            gv = g * SO[oc].x;
            uv = u * SO[INTER + oc].x;
        } else {
            float sx_tot = s_sx[0] + s_sx[1];
            float2 sg0 = SO[oc];
            float2 su0 = SO[INTER + oc];
            gv = (g - (sg0.y - 1024.0f) * sx_tot) * sg0.x;
            uv = (u - (su0.y - 1024.0f) * sx_tot) * su0.x;
        }
        Y[oc] = clamp_f16(silu_f32(gv) * uv);
    }
}

// Dedicated M=1 QMV Split-K down_proj (G=32 + G_tail=16, hf4 & lut4) -> partY[sk, HID]
// Full 16B coalesced uint4 pw4[k] burst (k += 128 -> only 17 iters on DK=2176, 495+ GB/s!)
// Zero-loop fast path when sk == 2*NSB (M=1 default) + general sk < 2*NSB fallback!
template<bool IS_LUT4>
inline void ane_g32_down_m1_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup float           (*s_red)[32],
    threadgroup float*          s_sx,
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint3 n_tg,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q      = NSB * 2u;
    const uint tile32   = tgid.x;
    const uint n_tile32 = HID >> 5;
    const uint sk       = min(max(1u, n_tg.z), n_q);
    if (tile32 >= n_tile32 || tgid.z >= sk) return;

    const uint tid        = sg * 32u + lane;
    const uint full_slots = HID >> 9;
    const uint full_t32   = full_slots << 4;
    const uint tail_g     = (HID & 511u) >> 4;

    if (sk == n_q) {
        // Fast path (default M=1 dispatch): 1 q per TG -> zero outer loop, minimal VGPR pressure!
        const uint q   = tgid.z;
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw32 = hdr + 4u * DK;
        const device half* xr = X + (ulong)q * DK;

        if (IS_LUT4) {
            ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float acc[32];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 32u; ++c) acc[c] = 0.0f;
        float sx = 0.0f;

        if (tile32 < full_t32) {
            const uint slot = tile32 >> 4;
            const uint ch   = tile32 & 15u;
            const device uint4* pw4 = (const device uint4*)(W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                                                            + 16u + (ulong)slot * gw32 + hdr);
            for (uint k = tid; k < DK; k += 128u) {
                float xv = float(xr[k]);
                if (!IS_LUT4) sx += xv;
                uint4 w = pw4[k];
                ane_qmv_acc8_f1<IS_LUT4>(w.x, xv, s_lut2, &acc[0]);
                ane_qmv_acc8_f1<IS_LUT4>(w.y, xv, s_lut2, &acc[8]);
                ane_qmv_acc8_f1<IS_LUT4>(w.z, xv, s_lut2, &acc[16]);
                ane_qmv_acc8_f1<IS_LUT4>(w.w, xv, s_lut2, &acc[24]);
            }
        } else if (tail_g == 16u) {
            const uint ch0 = (tile32 - full_t32) * 2u;
            const uint tail_hdr_w = (hdr * tail_g) >> 5;
            const ulong off_t = (ulong)p.lin_base_w[li] + 16u + (ulong)full_slots * gw32 + tail_hdr_w;
            const device uint2* pw0 = (const device uint2*)(W + off_t + (ulong)ch0 * p.lin_chunk_w[li]);
            const device uint2* pw1 = (const device uint2*)(W + off_t + (ulong)(ch0 + 1u) * p.lin_chunk_w[li]);
            for (uint k = tid; k < DK; k += 128u) {
                float xv = float(xr[k]);
                if (!IS_LUT4) sx += xv;
                uint2 a = pw0[k];
                uint2 b = pw1[k];
                ane_qmv_acc8_f1<IS_LUT4>(a.x, xv, s_lut2, &acc[0]);
                ane_qmv_acc8_f1<IS_LUT4>(a.y, xv, s_lut2, &acc[8]);
                ane_qmv_acc8_f1<IS_LUT4>(b.x, xv, s_lut2, &acc[16]);
                ane_qmv_acc8_f1<IS_LUT4>(b.y, xv, s_lut2, &acc[24]);
            }
        } else {
            uint st0, st1, st2, st3;
            const device uint* p0 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 0u, st0);
            const device uint* p1 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 1u, st1);
            const device uint* p2 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 2u, st2);
            const device uint* p3 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 3u, st3);
            for (uint k = tid; k < DK; k += 128u) {
                float xv = float(xr[k]);
                if (!IS_LUT4) sx += xv;
                ane_qmv_acc8_f1<IS_LUT4>(p0[k * st0], xv, s_lut2, &acc[0]);
                ane_qmv_acc8_f1<IS_LUT4>(p1[k * st1], xv, s_lut2, &acc[8]);
                ane_qmv_acc8_f1<IS_LUT4>(p2[k * st2], xv, s_lut2, &acc[16]);
                ane_qmv_acc8_f1<IS_LUT4>(p3[k * st3], xv, s_lut2, &acc[24]);
            }
        }

        if (!IS_LUT4) {
            sx = simd_sum(sx);
            if (lane == 0u) s_sx[sg] = sx;
        }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 32u; ++c) {
            float v = simd_sum(acc[c]);
            if (lane == 0u) s_red[sg][c] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float v = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            uint o = tile32 * 32u + lane;
            float out_v;
            if (IS_LUT4) {
                out_v = v * SO[2u * INTER + q * HID + o].x;
            } else {
                float sx_tot = (s_sx[0] + s_sx[1]) + (s_sx[2] + s_sx[3]);
                float2 sd = SO[2u * INTER + q * HID + o];
                out_v = (v - (sd.y - 1024.0f) * sx_tot) * sd.x;
            }
            partY[(ulong)q * HID + o] = out_v;
        }
        return;
    }

    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;
    if (q_start >= q_end) return;
    float out_acc = 0.0f;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw32 = hdr + 4u * DK;
        const device half* xr = X + (ulong)q * DK;

        if (IS_LUT4) {
            ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float acc[32];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 32u; ++c) acc[c] = 0.0f;
        float sx = 0.0f;

        if (tile32 < full_t32) {
            const uint slot = tile32 >> 4;
            const uint ch   = tile32 & 15u;
            const device uint4* pw4 = (const device uint4*)(W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                                                            + 16u + (ulong)slot * gw32 + hdr);
            for (uint k = tid; k < DK; k += 128u) {
                float xv = float(xr[k]);
                if (!IS_LUT4) sx += xv;
                uint4 w = pw4[k];
                ane_qmv_acc8_f1<IS_LUT4>(w.x, xv, s_lut2, &acc[0]);
                ane_qmv_acc8_f1<IS_LUT4>(w.y, xv, s_lut2, &acc[8]);
                ane_qmv_acc8_f1<IS_LUT4>(w.z, xv, s_lut2, &acc[16]);
                ane_qmv_acc8_f1<IS_LUT4>(w.w, xv, s_lut2, &acc[24]);
            }
        } else if (tail_g == 16u) {
            const uint ch0 = (tile32 - full_t32) * 2u;
            const uint tail_hdr_w = (hdr * tail_g) >> 5;
            const ulong off_t = (ulong)p.lin_base_w[li] + 16u + (ulong)full_slots * gw32 + tail_hdr_w;
            const device uint2* pw0 = (const device uint2*)(W + off_t + (ulong)ch0 * p.lin_chunk_w[li]);
            const device uint2* pw1 = (const device uint2*)(W + off_t + (ulong)(ch0 + 1u) * p.lin_chunk_w[li]);
            for (uint k = tid; k < DK; k += 128u) {
                float xv = float(xr[k]);
                if (!IS_LUT4) sx += xv;
                uint2 a = pw0[k];
                uint2 b = pw1[k];
                ane_qmv_acc8_f1<IS_LUT4>(a.x, xv, s_lut2, &acc[0]);
                ane_qmv_acc8_f1<IS_LUT4>(a.y, xv, s_lut2, &acc[8]);
                ane_qmv_acc8_f1<IS_LUT4>(b.x, xv, s_lut2, &acc[16]);
                ane_qmv_acc8_f1<IS_LUT4>(b.y, xv, s_lut2, &acc[24]);
            }
        } else {
            uint st0, st1, st2, st3;
            const device uint* p0 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 0u, st0);
            const device uint* p1 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 1u, st1);
            const device uint* p2 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 2u, st2);
            const device uint* p3 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 3u, st3);
            for (uint k = tid; k < DK; k += 128u) {
                float xv = float(xr[k]);
                if (!IS_LUT4) sx += xv;
                ane_qmv_acc8_f1<IS_LUT4>(p0[k * st0], xv, s_lut2, &acc[0]);
                ane_qmv_acc8_f1<IS_LUT4>(p1[k * st1], xv, s_lut2, &acc[8]);
                ane_qmv_acc8_f1<IS_LUT4>(p2[k * st2], xv, s_lut2, &acc[16]);
                ane_qmv_acc8_f1<IS_LUT4>(p3[k * st3], xv, s_lut2, &acc[24]);
            }
        }

        if (!IS_LUT4) {
            sx = simd_sum(sx);
            if (lane == 0u) s_sx[sg] = sx;
        }
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 32u; ++c) {
            float v = simd_sum(acc[c]);
            if (lane == 0u) s_red[sg][c] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float v = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
            uint o = tile32 * 32u + lane;
            if (IS_LUT4) {
                out_acc += v * SO[2u * INTER + q * HID + o].x;
            } else {
                float sx_tot = (s_sx[0] + s_sx[1]) + (s_sx[2] + s_sx[3]);
                float2 sd = SO[2u * INTER + q * HID + o];
                out_acc += (v - (sd.y - 1024.0f) * sx_tot) * sd.x;
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        partY[(ulong)tgid.z * HID + (tile32 * 32u + lane)] = out_acc;
    }
}

// Register-Direct AMX SwiGLU (BM=8/16/24, TN=4 = 32 rows/TG, full 16B uint4/k, G=32 + G_tail=16!)
// Two-phase reused red + s_gsum keeps SRAM < 16 KiB across all BM=8/16/24 while halving TG count & X reads!
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_g32_swiglu_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup float*          red,
    threadgroup float*          s_gsum,
    threadgroup float*          red_sx,
    uint2 tgid,
    uint  lane,
    uint  sg
) {
    constexpr uint TN = 4u;
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint tiles_sb  = SUB >> 5;
    const uint total_tgs = NSB * tiles_sb;
    const uint m0        = tgid.y * BM;
    if (tgid.x >= total_tgs || m0 >= p.M) return;

    const uint sb     = tgid.x / tiles_sb;
    const uint tile32 = tgid.x - sb * tiles_sb;
    const uint oc0    = sb * SUB + tile32 * 32u;

    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];

    const uint tid = sg * 32u + lane;
    threadgroup half2* s_lut2_g = IS_LUT4 ? (threadgroup half2*)red : nullptr;
    threadgroup half2* s_lut2_u = IS_LUT4 ? (s_lut2_g + 256u) : nullptr;
    if (IS_LUT4) {
        ane_load_lut2<TG_THREADS>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<TG_THREADS>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh  = 4u * fn;

    const uint full_slots = SUB >> 9;
    const uint full_t32   = full_slots << 4;
    const uint gw32_g     = hdr_g + 4u * HID;
    const uint gw32_u     = hdr_u + 4u * HID;
    const bool is_full32  = (tile32 < full_t32);
    const uint tail_g     = (SUB & 511u) >> 4;
    const bool is_tail16  = (!is_full32 && tail_g == 16u);

    const device uint4* pg4 = nullptr;
    const device uint4* pu4 = nullptr;
    const device uint2* pg_t0 = nullptr; const device uint2* pg_t1 = nullptr;
    const device uint2* pu_t0 = nullptr; const device uint2* pu_t1 = nullptr;
    const device uint*  pg0 = nullptr; const device uint* pg1 = nullptr;
    const device uint*  pg2 = nullptr; const device uint* pg3 = nullptr;
    const device uint*  pu0 = nullptr; const device uint* pu1 = nullptr;
    const device uint*  pu2 = nullptr; const device uint* pu3 = nullptr;
    uint sg0 = 4u, sg1 = 4u, sg2 = 4u, sg3 = 4u;
    uint su0 = 4u, su1 = 4u, su2 = 4u, su3 = 4u;

    if (is_full32) {
        const uint slot = tile32 >> 4;
        const uint ch   = tile32 & 15u;
        pg4 = (const device uint4*)(W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g]
                                    + 16u + (ulong)slot * gw32_g + hdr_g) + 4u * fm;
        pu4 = (const device uint4*)(W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u]
                                    + 16u + (ulong)slot * gw32_u + hdr_u) + 4u * fm;
    } else if (is_tail16) {
        const uint ch0 = (tile32 - full_t32) * 2u;
        const uint tail_hdr_g = (hdr_g * tail_g) >> 5;
        const uint tail_hdr_u = (hdr_u * tail_g) >> 5;
        const ulong off_g = (ulong)p.lin_base_w[li_g] + 16u + (ulong)full_slots * gw32_g + tail_hdr_g;
        const ulong off_u = (ulong)p.lin_base_w[li_u] + 16u + (ulong)full_slots * gw32_u + tail_hdr_u;
        pg_t0 = (const device uint2*)(W + off_g + (ulong)ch0 * p.lin_chunk_w[li_g]) + 4u * fm;
        pg_t1 = (const device uint2*)(W + off_g + (ulong)(ch0 + 1u) * p.lin_chunk_w[li_g]) + 4u * fm;
        pu_t0 = (const device uint2*)(W + off_u + (ulong)ch0 * p.lin_chunk_w[li_u]) + 4u * fm;
        pu_t1 = (const device uint2*)(W + off_u + (ulong)(ch0 + 1u) * p.lin_chunk_w[li_u]) + 4u * fm;
    } else {
        const uint g8_0 = tile32 * 4u;
        pg0 = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_0 + 0u, sg0);
        pg1 = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_0 + 1u, sg1);
        pg2 = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_0 + 2u, sg2);
        pg3 = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_0 + 3u, sg3);
        pu0 = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_0 + 0u, su0);
        pu1 = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_0 + 1u, su1);
        pu2 = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_0 + 2u, su2);
        pu3 = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_0 + 3u, su3);
    }

    bool mok[BM_TILES];
    const device half* xr[BM_TILES];
    float sx[BM_TILES];
    simdgroup_float8x8 Cg[BM_TILES][TN];
    simdgroup_float8x8 Cu[BM_TILES][TN];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint gm = m0 + r * 8u + fm;
        mok[r] = gm < p.M;
        xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * HID;
        sx[r]  = 0.0f;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            Cg[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint ko = sg * 32u; ko < HID; ko += KS * 32u) {
        simdgroup_half8x8 Af[BM_TILES][4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
            half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
            if (!IS_LUT4) {
                sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
            }
            Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
            Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
            Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
            Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
        }

        if (is_full32) {
            const device uint4* pgk = pg4 + ko;
            const device uint4* puk = pu4 + ko;
            uint4 wg0 = pgk[0], wg1 = pgk[1], wg2 = pgk[2], wg3 = pgk[3];
            uint4 wu0 = puk[0], wu1 = puk[1];
            if (!IS_LUT4) {
                wg0 ^= uint4(0x88888888u); wg1 ^= uint4(0x88888888u);
                wg2 ^= uint4(0x88888888u); wg3 ^= uint4(0x88888888u);
                wu0 ^= uint4(0x88888888u); wu1 ^= uint4(0x88888888u);
            }
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg0, sh, s_lut2_g, Af, 0u, &Cg[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg1, sh, s_lut2_g, Af, 1u, &Cg[0][0], TN);
            uint4 wu2 = puk[2], wu3 = puk[3];
            if (!IS_LUT4) { wu2 ^= uint4(0x88888888u); wu3 ^= uint4(0x88888888u); }
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg2, sh, s_lut2_g, Af, 2u, &Cg[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg3, sh, s_lut2_g, Af, 3u, &Cg[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu0, sh, s_lut2_u, Af, 0u, &Cu[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu1, sh, s_lut2_u, Af, 1u, &Cu[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu2, sh, s_lut2_u, Af, 2u, &Cu[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu3, sh, s_lut2_u, Af, 3u, &Cu[0][0], TN);
        } else if (is_tail16) {
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < 4u; ++qi) {
                uint2 ga = pg_t0[ko + qi], gb = pg_t1[ko + qi];
                uint2 ua = pu_t0[ko + qi], ub = pu_t1[ko + qi];
                uint4 wg = uint4(ga.x, ga.y, gb.x, gb.y);
                uint4 wu = uint4(ua.x, ua.y, ub.x, ub.y);
                if (!IS_LUT4) { wg ^= uint4(0x88888888u); wu ^= uint4(0x88888888u); }
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg, sh, s_lut2_g, Af, qi, &Cg[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu, sh, s_lut2_u, Af, qi, &Cu[0][0], TN);
            }
        } else {
            const uint k_base = ko + 4u * fm;
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < 4u; ++qi) {
                uint k = k_base + qi;
                uint4 wg = uint4(pg0[k * sg0], pg1[k * sg1], pg2[k * sg2], pg3[k * sg3]);
                uint4 wu = uint4(pu0[k * su0], pu1[k * su1], pu2[k * su2], pu3[k * su3]);
                if (!IS_LUT4) { wg ^= uint4(0x88888888u); wu ^= uint4(0x88888888u); }
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg, sh, s_lut2_g, Af, qi, &Cg[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu, sh, s_lut2_u, Af, qi, &Cu[0][0], TN);
            }
        }
    }

    if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
    // Phase 1: Reduce Gate partials through shared red -> s_gsum
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint row = r * 8u + fm;
        if (!IS_LUT4) {
            sx[r] += simd_shuffle_xor(sx[r], 1);
            sx[r] += simd_shuffle_xor(sx[r], 8);
            if (fn == 0u) red_sx[sg * BM + row] = sx[r];
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
            red[base]      = Cg[r][t].thread_elements()[0];
            red[base + 1u] = Cg[r][t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        float g = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) g += red[(k * TN + t) * (BM * 8u) + rc];
        s_gsum[e] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Reduce Up partials through reused red, combine with s_gsum, write Y
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint row = r * 8u + fm;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
            red[base]      = Cu[r][t].thread_elements()[0];
            red[base + 1u] = Cu[r][t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M) {
            float g = s_gsum[e];
            float u = 0.0f, sx_tot = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) {
                u += red[(k * TN + t) * (BM * 8u) + rc];
                if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
            }
            uint oc = oc0 + t * 8u + c;
            float gv, uv;
            if (IS_LUT4) {
                gv = g * SO[oc].x;
                uv = u * SO[INTER + oc].x;
            } else {
                float2 so_g = SO[oc];
                float2 so_u = SO[INTER + oc];
                gv = (g - so_g.y * sx_tot) * so_g.x;
                uv = (u - so_u.y * sx_tot) * so_u.x;
            }
            Y[(ulong)gm_out * INTER + oc] = clamp_f16(silu_f32(gv) * uv);
        }
    }
}

// Register-Direct AMX Split-K down_proj (BM=8/16/24, G=32, 16B uint4/k; supports sk=n_tg.z <= 2*NSB!)
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_g32_down_sk_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup float*          red,
    threadgroup float*          red_sx,
    uint3 tgid,
    uint3 n_tg,
    uint  lane,
    uint  sg
) {
    constexpr uint TN = 4u;
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q      = NSB * 2u;
    const uint n_tile32 = HID >> 5;
    const uint tile32   = tgid.x;
    const uint m0       = tgid.y * BM;
    const uint sk       = min(max(1u, n_tg.z), n_q);
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;
    if (tile32 >= n_tile32 || m0 >= p.M || tgid.z >= sk || q_start >= q_end) return;

    const uint full_slots = HID >> 9;
    const uint full_t32   = full_slots << 4;
    const bool is_full32  = (tile32 < full_t32);
    const uint tid        = sg * 32u + lane;
    const uint qid        = lane >> 2;
    const uint fm         = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn         = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh         = 4u * fn;

    constexpr uint N_OUT = (TN * BM * 8u + TG_THREADS - 1u) / TG_THREADS;
    float out_acc[N_OUT];
    #pragma clang loop unroll(full)
    for (uint oi = 0u; oi < N_OUT; ++oi) out_acc[oi] = 0.0f;

    threadgroup half2* s_lut2 = IS_LUT4 ? (threadgroup half2*)red : nullptr;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw32 = hdr + 4u * DK;

        if (IS_LUT4) {
            ane_load_lut2<TG_THREADS>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint4* pw4 = nullptr;
        const device uint*  p0 = nullptr; const device uint* p1 = nullptr;
        const device uint*  p2 = nullptr; const device uint* p3 = nullptr;
        uint st0 = 4u, st1 = 4u, st2 = 4u, st3 = 4u;
        if (is_full32) {
            const uint slot = tile32 >> 4;
            const uint ch   = tile32 & 15u;
            pw4 = (const device uint4*)(W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                                        + 16u + (ulong)slot * gw32 + hdr) + 4u * fm;
        } else {
            p0 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 0u, st0);
            p1 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 1u, st1);
            p2 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 2u, st2);
            p3 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 3u, st3);
        }

        bool mok[BM_TILES];
        const device half* xr[BM_TILES];
        float sx[BM_TILES];
        simdgroup_float8x8 C[BM_TILES][TN];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint gm = m0 + r * 8u + fm;
            mok[r] = gm < p.M;
            xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * INTER + (ulong)q * DK;
            sx[r]  = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) C[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint ko = sg * 32u; ko < DK; ko += KS * 32u) {
            simdgroup_half8x8 Af[BM_TILES][4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_TILES; ++r) {
                half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
                half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
                if (!IS_LUT4) {
                    sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                           + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
                }
                Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
                Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
                Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
                Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
            }

            if (is_full32) {
                const device uint4* pk = pw4 + ko;
                uint4 wq0 = pk[0];
                uint4 wq1 = pk[1];
                uint4 wq2 = pk[2];
                uint4 wq3 = pk[3];
                if (!IS_LUT4) {
                    wq0 ^= uint4(0x88888888u); wq1 ^= uint4(0x88888888u);
                    wq2 ^= uint4(0x88888888u); wq3 ^= uint4(0x88888888u);
                }
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq0, sh, s_lut2, Af, 0u, &C[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq1, sh, s_lut2, Af, 1u, &C[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq2, sh, s_lut2, Af, 2u, &C[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq3, sh, s_lut2, Af, 3u, &C[0][0], TN);
            } else {
                const uint k_base = ko + 4u * fm;
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < 4u; ++qi) {
                    uint k = k_base + qi;
                    uint4 wq = uint4(p0[k * st0], p1[k * st1], p2[k * st2], p3[k * st3]);
                    if (!IS_LUT4) wq ^= uint4(0x88888888u);
                    ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq, sh, s_lut2, Af, qi, &C[0][0], TN);
                }
            }
        }

        if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint so_down_base = 2u * INTER + q * HID;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint row = r * 8u + fm;
            if (!IS_LUT4) {
                sx[r] += simd_shuffle_xor(sx[r], 1);
                sx[r] += simd_shuffle_xor(sx[r], 8);
                if (fn == 0u) red_sx[sg * BM + row] = sx[r];
            }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
                red[base]      = C[r][t].thread_elements()[0];
                red[base + 1u] = C[r][t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint oi = 0u;
        for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
            uint t  = e / (BM * 8u);
            uint rc = e - t * (BM * 8u);
            uint m  = rc >> 3;
            uint c  = rc & 7u;
            uint gm_out = m0 + m;
            if (gm_out < p.M) {
                float sx_tot = 0.0f;
                float acc    = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < KS; ++k) {
                    if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
                    acc += red[(k * TN + t) * (BM * 8u) + rc];
                }
                uint o = tile32 * 32u + t * 8u + c;
                float out_v;
                if (IS_LUT4) {
                    out_v = acc * SO[so_down_base + o].x;
                } else {
                    float2 sd = SO[so_down_base + o];
                    out_v = (acc - sd.y * sx_tot) * sd.x;
                }
                out_acc[oi] += out_v;
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong sk_stride = (ulong)p.M * HID;
    uint oi = 0u;
    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M) {
            uint o = tile32 * 32u + t * 8u + c;
            partY[(ulong)tgid.z * sk_stride + (ulong)gm_out * HID + o] = out_acc[oi];
        }
    }
}

// Double-Buffered BM=32, BN=32, BK=32 Fused SwiGLU (G=32 + G_tail=16, hf4 & lut4)
// Compact STR=32 SRAM (12,288 B hf4 / 14,336 B lut4 <= 16 KiB -> 2 TGs/core!), GROUP_M=8 L2 swizzle,
// and deferred FP32 SO[oc].x epilogue scaling (eliminates FP16 scale underflow & saves 8 half2 FMULs/tile!).
template<bool IS_LUT4>
inline void ane_g32_swiglu_tiled32_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][32],
    threadgroup half            (*sBg)[32][32],
    threadgroup half            (*sBu)[32][32],
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint2 tgid,
    uint2 n_tg,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS      = SUB >> 3;
    const uint tiles_sb = (NGS + 3u) >> 2;

    // GROUP_M = 8 L2 tile swizzling for M >= 256 (keeps weight tiles hot in SLC/L2 across 8 M-blocks)
    uint swz_x = tgid.x;
    uint swz_y = tgid.y;
    if (n_tg.y >= 8u && n_tg.x >= 8u) {
        const uint lin = tgid.y * n_tg.x + tgid.x;
        const uint blocks_per_grp = 8u * n_tg.x;
        const uint grp_id = lin / blocks_per_grp;
        const uint first_m = grp_id * 8u;
        const uint cur_grp_m = min(8u, n_tg.y - first_m);
        const uint rem = lin - grp_id * blocks_per_grp;
        swz_y = first_m + (rem % cur_grp_m);
        swz_x = rem / cur_grp_m;
    }

    const uint m0 = swz_y * 32u;
    if (swz_x >= NSB * tiles_sb || m0 >= p.M || HID == 0u) return;

    const uint sb    = swz_x / tiles_sb;
    const uint tile  = swz_x - sb * tiles_sb;
    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;

    const uint w_k     = tid >> 2;
    const uint w_sub   = tid & 3u;
    const uint g8      = tile * 4u + w_sub;
    const bool g8_ok   = g8 < NGS;
    const uint g8_c    = g8_ok ? g8 : 0u;
    const uint oc_base = sb * SUB + g8_c * 8u;

    uint st_g, st_u;
    const device uint* wg_ptr = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_c, st_g) + w_k * st_g;
    const device uint* wu_ptr = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_c, st_u) + w_k * st_u;

    half2 zp_g[4], zp_u[4];
    if (!IS_LUT4) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 sog0 = SO[oc_base + 2u * c + 0u];
            float2 sog1 = SO[oc_base + 2u * c + 1u];
            float2 sou0 = SO[INTER + oc_base + 2u * c + 0u];
            float2 sou1 = SO[INTER + oc_base + 2u * c + 1u];
            zp_g[c] = half2(half(sog0.y - 1024.0f), half(sog1.y - 1024.0f));
            zp_u[c] = half2(half(sou0.y - 1024.0f), half(sou1.y - 1024.0f));
        }
    }

    // Prologue: load k0=0 into buf 0
    {
        threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + c_a);
            da[0] = xp[0]; da[1] = xp[1];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h);
        }
        threadgroup half2* dbg = (threadgroup half2*)(&sBg[0][w_k][w_sub * 8u]);
        threadgroup half2* dbu = (threadgroup half2*)(&sBu[0][w_k][w_sub * 8u]);
        if (g8_ok) {
            ane_store_b8_noscale<IS_LUT4>(wg_ptr[0], s_lut2_g, zp_g, dbg);
            ane_store_b8_noscale<IS_LUT4>(wu_ptr[0], s_lut2_u, zp_u, dbu);
        } else {
            dbg[0] = half2(0.0h); dbg[1] = half2(0.0h); dbg[2] = half2(0.0h); dbg[3] = half2(0.0h);
            dbu[0] = half2(0.0h); dbu[1] = half2(0.0h); dbu[2] = half2(0.0h); dbu[3] = half2(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        const uint cur = (k0 >> 5) & 1u;
        const uint nxt = cur ^ 1u;
        const uint k_nxt = k0 + 32u;
        const bool has_nxt = k_nxt < HID;

        half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
        uint nwg = 0u, nwu = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                nx0 = xp[0]; nx1 = xp[1];
            }
            if (g8_ok) {
                nwg = wg_ptr[k_nxt * st_g];
                nwu = wu_ptr[k_nxt * st_u];
            }
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], bg[2], bu[2];
            simdgroup_load(a[0],  &sA[cur][sg_m][kk], 32);
            simdgroup_load(a[1],  &sA[cur][sg_m + 8u][kk], 32);
            simdgroup_load(bg[0], &sBg[cur][kk][sg_n], 32);
            simdgroup_load(bg[1], &sBg[cur][kk][sg_n + 8u], 32);
            simdgroup_load(bu[0], &sBu[cur][kk][sg_n], 32);
            simdgroup_load(bu[1], &sBu[cur][kk][sg_n + 8u], 32);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
                simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu[j], acc_u[i][j]);
            }
        }

        if (has_nxt) {
            threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
            da[0] = nx0; da[1] = nx1;
            threadgroup half2* dbg = (threadgroup half2*)(&sBg[nxt][w_k][w_sub * 8u]);
            threadgroup half2* dbu = (threadgroup half2*)(&sBu[nxt][w_k][w_sub * 8u]);
            if (g8_ok) {
                ane_store_b8_noscale<IS_LUT4>(nwg, s_lut2_g, zp_g, dbg);
                ane_store_b8_noscale<IS_LUT4>(nwu, s_lut2_u, zp_u, dbu);
            } else {
                dbg[0] = half2(0.0h); dbg[1] = half2(0.0h); dbg[2] = half2(0.0h); dbg[3] = half2(0.0h);
                dbu[0] = half2(0.0h); dbu[1] = half2(0.0h); dbu[2] = half2(0.0h); dbu[3] = half2(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        uint go = tile * 4u + (sg_n >> 3) + j;
        if (go < NGS) {
            uint oc = sb * SUB + go * 8u + fn;
            float sg0 = SO[oc + 0u].x,         sg1 = SO[oc + 1u].x;
            float su0 = SO[INTER + oc + 0u].x, su1 = SO[INTER + oc + 1u].x;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                uint gm = m0 + sg_m + 8u * i + fm;
                if (gm < p.M) {
                    float g0 = acc_g[i][j].thread_elements()[0] * sg0;
                    float g1 = acc_g[i][j].thread_elements()[1] * sg1;
                    float u0 = acc_u[i][j].thread_elements()[0] * su0;
                    float u1 = acc_u[i][j].thread_elements()[1] * su1;
                    *(device half2*)(Y + (ulong)gm * INTER + oc) =
                        clamp_f16x2(float2(silu_f32(g0) * u0, silu_f32(g1) * u1));
                }
            }
        }
    }
}

// Double-Buffered Split-K BM=32, BN=32, BK=32 down_proj (G=32, hf4 & lut4) -> partY[sk, M, HID]
// Compact STR=32 SRAM (8,192 B hf4 / 9,216 B lut4) + deferred FP32 SO.x scaling per q!
template<bool IS_LUT4>
inline void ane_g32_down_tiled32_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][32],
    threadgroup half            (*sB)[32][32],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint3 n_tg,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q      = NSB * 2u;
    const uint n_tile32 = HID >> 5;
    const uint tile32   = tgid.x;
    const uint m0       = tgid.y * 32u;
    if (tile32 >= n_tile32 || m0 >= p.M || DK == 0u) return;

    const uint sk       = min(max(1u, n_tg.z), n_q);
    if (tgid.z >= sk) return;
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;

    const uint w_k   = tid >> 2;
    const uint w_sub = tid & 3u;
    const uint g8    = tile32 * 4u + w_sub;
    const uint qid   = lane >> 2;
    const uint fm    = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (lane & 1u) * 2u;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint st_w;
        const device uint* w_ptr = ane_g32_locate_group8(W, p, li, HID, DK, hdr, g8, st_w) + w_k * st_w;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID + g8 * 8u;

        half2 zp8[4];
        if (!IS_LUT4) {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                float2 sd0 = SO[so_down_base + 2u * c + 0u];
                float2 sd1 = SO[so_down_base + 2u * c + 1u];
                zp8[c] = half2(half(sd0.y - 1024.0f), half(sd1.y - 1024.0f));
            }
        }

        simdgroup_float8x8 acc_q[2][2];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) acc_q[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // Prologue for q: k0=0 into buf 0
        {
            threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + c_a);
                da[0] = xp[0]; da[1] = xp[1];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h);
            }
            ane_store_b8_noscale<IS_LUT4>(w_ptr[0], s_lut2, zp8, (threadgroup half2*)(&sB[0][w_k][w_sub * 8u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            const uint cur = (k0 >> 5) & 1u;
            const uint nxt = cur ^ 1u;
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < DK;

            half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
            uint nw = 0u;
            if (has_nxt) {
                if (gm_ok) {
                    const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                    nx0 = xp[0]; nx1 = xp[1];
                }
                nw = w_ptr[k_nxt * st_w];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[2], b[2];
                simdgroup_load(a[0], &sA[cur][sg_m][kk], 32);
                simdgroup_load(a[1], &sA[cur][sg_m + 8u][kk], 32);
                simdgroup_load(b[0], &sB[cur][kk][sg_n], 32);
                simdgroup_load(b[1], &sB[cur][kk][sg_n + 8u], 32);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc_q[i][j], a[i], b[j], acc_q[i][j]);
            }

            if (has_nxt) {
                threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
                da[0] = nx0; da[1] = nx1;
                ane_store_b8_noscale<IS_LUT4>(nw, s_lut2, zp8, (threadgroup half2*)(&sB[nxt][w_k][w_sub * 8u]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const uint so_q_base = 2u * INTER + q * HID + tile32 * 32u + sg_n;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            const float s0 = SO[so_q_base + 8u * j + fn + 0u].x;
            const float s1 = SO[so_q_base + 8u * j + fn + 1u].x;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                acc[i][j].thread_elements()[0] = fma(acc_q[i][j].thread_elements()[0], s0, acc[i][j].thread_elements()[0]);
                acc[i][j].thread_elements()[1] = fma(acc_q[i][j].thread_elements()[1], s1, acc[i][j].thread_elements()[1]);
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong sk_off = (ulong)tgid.z * ((ulong)p.M * HID);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = partY + sk_off + (ulong)gm * HID + tile32 * 32u + sg_n;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                *(device float2*)(yr + 8u * j + fn) =
                    float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            }
        }
    }
}

// BM=64, BN=64, BK=32 Tiled Prefill gate & up (G=32 + G_tail=16, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_g32_tiled_gateup_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               gate_out,
    device float*               up_out,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS      = SUB >> 3;
    const uint tiles_sb = (NGS + 7u) >> 3;
    const uint m0       = tgid.y * 64u;
    if (tgid.x >= NSB * tiles_sb || m0 >= p.M || tgid.z >= 2u) return;

    const uint sb      = tgid.x / tiles_sb;
    const uint tile    = tgid.x - sb * tiles_sb;
    const uint li      = sb * 4u + tgid.z;
    const uint hdr     = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint so_base = tgid.z * INTER;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_k    = tid >> 3;
    const uint w_sub8 = tid & 7u;
    const uint g8     = tile * 8u + w_sub8;
    const bool g8_ok  = g8 < NGS;
    const uint g8_c   = g8_ok ? g8 : 0u;
    const uint oc_b   = sb * SUB + g8_c * 8u;

    uint st_w;
    const device uint* w_ptr = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, g8_c, st_w) + w_k * st_w;

    half2 sc2[4], bi2[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 s0 = SO[so_base + oc_b + 2u * c + 0u];
        float2 s1 = SO[so_base + oc_b + 2u * c + 1u];
        sc2[c] = g8_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
        bi2[c] = (!IS_LUT4 && g8_ok)
            ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x)) : half2(0.0h);
    }

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + c_a);
            da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
        }

        uint w0 = g8_ok ? w_ptr[k0 * st_w]         : 0u;
        uint w1 = g8_ok ? w_ptr[(k0 + 16u) * st_w] : 0u;
        ane_store_b8<IS_LUT4>(w0, s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k][w_sub8 * 8u]));
        ane_store_b8<IS_LUT4>(w1, s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + 16u][w_sub8 * 8u]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Y = (tgid.z == 0u) ? gate_out : up_out;
    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint go = tile * 8u + (sg_n >> 3) + j;
                if (go < NGS) {
                    *(device float2*)(yr + sb * SUB + go * 8u + fn) =
                        float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// BM=64, BN=64, BK=32 Single-Pass Tiled Prefill down_proj (+ residual add, G=32, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_g32_tiled_down_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q    = NSB * 2u;
    const uint n_g8   = HID >> 3;
    const uint n_tg64 = (n_g8 + 7u) >> 3;
    const uint m0     = tgid.y * 64u;
    if (tgid.x >= n_tg64 || m0 >= p.M) return;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_k    = tid >> 3;
    const uint w_sub8 = tid & 7u;
    const uint g8     = tgid.x * 8u + w_sub8;
    const bool g8_ok  = g8 < n_g8;
    const uint g8_c   = g8_ok ? g8 : 0u;

    for (uint q = 0u; q < n_q; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint st_w;
        const device uint* w_ptr = ane_g32_locate_group8(W, p, li, HID, DK, hdr, g8_c, st_w) + w_k * st_w;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID + g8_c * 8u;

        half2 sc2[4], bi2[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 s0 = SO[so_down_base + 2u * c + 0u];
            float2 s1 = SO[so_down_base + 2u * c + 1u];
            sc2[c] = g8_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
            bi2[c] = (!IS_LUT4 && g8_ok)
                ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x)) : half2(0.0h);
        }

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k0 + c_a);
                da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
            }

            uint w0 = g8_ok ? w_ptr[k0 * st_w]         : 0u;
            uint w1 = g8_ok ? w_ptr[(k0 + 16u) * st_w] : 0u;
            ane_store_b8<IS_LUT4>(w0, s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k][w_sub8 * 8u]));
            ane_store_b8<IS_LUT4>(w1, s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + 16u][w_sub8 * 8u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * HID;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint go = tgid.x * 8u + (sg_n >> 3) + j;
                if (go < n_g8) {
                    device float2* yp = (device float2*)(yr + go * 8u + fn);
                    *yp = *yp + float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}


// ============================================================================
// Unified ANE-Share MLP Entrypoints (12 kernels replacing 48 hf4/lut4 x G8/G32)
// Specialized at PSO creation via FC_ANE_IS_LUT (6) and FC_ANE_IS_G32 (7).
// Threadgroup arrays live inside dead-stripped FC branches -> 0 B extra SRAM!
// ============================================================================

kernel void ane_mlp_swiglu_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[8u * 4u * 64u];
            threadgroup float s_gsum[4u * 64u];
            ane_g32_swiglu_bm_impl<8u, 1u, true>(W, SO, X, Y, p, red, s_gsum, nullptr, tgid, lane, sg);
        } else {
            threadgroup float red[8u * 4u * 64u];
            threadgroup float s_gsum[4u * 64u];
            threadgroup float red_sx[8u * 8u];
            ane_g32_swiglu_bm_impl<8u, 1u, false>(W, SO, X, Y, p, red, s_gsum, red_sx, tgid, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup float red_g[8u * 2u * 64u];
            threadgroup float red_u[8u * 2u * 64u];
            ane_swiglu_bm_impl<8u, 1u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
        } else {
            threadgroup float red_g[8u * 2u * 64u];
            threadgroup float red_u[8u * 2u * 64u];
            threadgroup float red_sx[8u * 8u];
            ane_swiglu_bm_impl<8u, 1u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
        }
    }
}

kernel void ane_mlp_down_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[4u * 4u * 64u];
            ane_g32_down_sk_bm_impl<4u, 1u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
        } else {
            threadgroup float red[4u * 4u * 64u];
            threadgroup float red_sx[4u * 8u];
            ane_g32_down_sk_bm_impl<4u, 1u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[4u * 4u * 64u];
            ane_down_sk_bm_impl<4u, 1u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
        } else {
            threadgroup float red[4u * 4u * 64u];
            threadgroup float red_sx[4u * 8u];
            ane_down_sk_bm_impl<4u, 1u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
        }
    }
}

kernel void ane_mlp_swiglu_m16_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[4u * 4u * 128u];
            threadgroup float s_gsum[4u * 128u];
            ane_g32_swiglu_bm_impl<4u, 2u, true>(W, SO, X, Y, p, red, s_gsum, nullptr, tgid, lane, sg);
        } else {
            threadgroup float red[4u * 4u * 128u];
            threadgroup float s_gsum[4u * 128u];
            threadgroup float red_sx[4u * 16u];
            ane_g32_swiglu_bm_impl<4u, 2u, false>(W, SO, X, Y, p, red, s_gsum, red_sx, tgid, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup float red_g[4u * 2u * 128u];
            threadgroup float red_u[4u * 2u * 128u];
            ane_swiglu_bm_impl<4u, 2u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
        } else {
            threadgroup float red_g[4u * 2u * 128u];
            threadgroup float red_u[4u * 2u * 128u];
            threadgroup float red_sx[4u * 16u];
            ane_swiglu_bm_impl<4u, 2u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
        }
    }
}

kernel void ane_mlp_swiglu_m24_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[4u * 4u * 192u];
            threadgroup float s_gsum[4u * 192u];
            ane_g32_swiglu_bm_impl<4u, 3u, true>(W, SO, X, Y, p, red, s_gsum, nullptr, tgid, lane, sg);
        } else {
            threadgroup float red[4u * 4u * 192u];
            threadgroup float s_gsum[4u * 192u];
            threadgroup float red_sx[4u * 24u];
            ane_g32_swiglu_bm_impl<4u, 3u, false>(W, SO, X, Y, p, red, s_gsum, red_sx, tgid, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup float red_g[4u * 2u * 192u];
            threadgroup float red_u[4u * 2u * 192u];
            ane_swiglu_bm_impl<4u, 3u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
        } else {
            threadgroup float red_g[4u * 2u * 192u];
            threadgroup float red_u[4u * 2u * 192u];
            threadgroup float red_sx[4u * 24u];
            ane_swiglu_bm_impl<4u, 3u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
        }
    }
}

kernel void ane_mlp_down_m16_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[4u * 4u * 128u];
            ane_g32_down_sk_bm_impl<4u, 2u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
        } else {
            threadgroup float red[4u * 4u * 128u];
            threadgroup float red_sx[4u * 16u];
            ane_g32_down_sk_bm_impl<4u, 2u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[4u * 4u * 128u];
            ane_down_sk_bm_impl<4u, 2u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
        } else {
            threadgroup float red[4u * 4u * 128u];
            threadgroup float red_sx[4u * 16u];
            ane_down_sk_bm_impl<4u, 2u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
        }
    }
}

kernel void ane_mlp_down_m24_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[4u * 4u * 192u];
            ane_g32_down_sk_bm_impl<4u, 3u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
        } else {
            threadgroup float red[4u * 4u * 192u];
            threadgroup float red_sx[4u * 24u];
            ane_g32_down_sk_bm_impl<4u, 3u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup float red[4u * 4u * 192u];
            ane_down_sk_bm_impl<4u, 3u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
        } else {
            threadgroup float red[4u * 4u * 192u];
            threadgroup float red_sx[4u * 24u];
            ane_down_sk_bm_impl<4u, 3u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
        }
    }
}

kernel void ane_mlp_swiglu_m1(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup float s_gu[2][2][32];
            threadgroup half2 s_lut2_g[256];
            threadgroup half2 s_lut2_u[256];
            ane_g32_swiglu_m1_impl<true>(W, SO, X, Y, p, s_gu, nullptr, s_lut2_g, s_lut2_u, tgid, lane, sg);
        } else {
            threadgroup float s_gu[2][2][32];
            threadgroup float s_sx[2];
            threadgroup half2 s_lut2[256];
            ane_g32_swiglu_m1_impl<false>(W, SO, X, Y, p, s_gu, s_sx, s_lut2, nullptr, tgid, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup half2 s_lut2_g[256];
            threadgroup half2 s_lut2_u[256];
            ane_swiglu_m1_impl<true>(W, SO, X, Y, p, s_lut2_g, s_lut2_u, tgid, lane, sg);
        } else {
            ane_swiglu_m1_impl<false>(W, SO, X, Y, p, nullptr, nullptr, tgid, lane, sg);
        }
    }
}

kernel void ane_mlp_down_m1_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup float s_red[4][32];
            threadgroup half2 s_lut2[256];
            ane_g32_down_m1_sk_impl<true>(W, SO, X, partY, p, s_red, nullptr, s_lut2, tgid, n_tg, lane, sg);
        } else {
            threadgroup float s_red[4][32];
            threadgroup float s_sx[4];
            ane_g32_down_m1_sk_impl<false>(W, SO, X, partY, p, s_red, s_sx, nullptr, tgid, n_tg, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup half2 s_lut2[256];
            ane_down_m1_sk_impl<true>(W, SO, X, partY, p, s_lut2, tgid, lane, sg);
        } else {
            ane_down_m1_sk_impl<false>(W, SO, X, partY, p, nullptr, tgid, lane, sg);
        }
    }
}

kernel void ane_mlp_tiled_gateup(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* gate_out [[buffer(3)]], device float* up_out [[buffer(4)]],
    constant AneShareParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup half sA[64][36];
            threadgroup half sB[32][68];
            threadgroup half2 s_lut2[256];
            ane_g32_tiled_gateup_impl<true>(W, SO, X, gate_out, up_out, p, sA, sB, s_lut2, tgid, tid, lane, sg);
        } else {
            threadgroup half sA[64][36];
            threadgroup half sB[32][68];
            ane_g32_tiled_gateup_impl<false>(W, SO, X, gate_out, up_out, p, sA, sB, nullptr, tgid, tid, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup half sA[64][36];
            threadgroup half sB[32][68];
            threadgroup half2 s_lut2[256];
            ane_tiled_gateup_impl<true>(W, SO, X, gate_out, up_out, p, sA, sB, s_lut2, tgid, tid, lane, sg);
        } else {
            threadgroup half sA[64][36];
            threadgroup half sB[32][68];
            ane_tiled_gateup_impl<false>(W, SO, X, gate_out, up_out, p, sA, sB, nullptr, tgid, tid, lane, sg);
        }
    }
}

kernel void ane_mlp_tiled_down(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup half sA[64][36];
            threadgroup half sB[32][68];
            threadgroup half2 s_lut2[256];
            ane_g32_tiled_down_impl<true>(W, SO, X, Y, p, sA, sB, s_lut2, tgid, tid, lane, sg);
        } else {
            threadgroup half sA[64][36];
            threadgroup half sB[32][68];
            ane_g32_tiled_down_impl<false>(W, SO, X, Y, p, sA, sB, nullptr, tgid, tid, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup half sA[64][36];
            threadgroup half sB[32][68];
            threadgroup half2 s_lut2[256];
            ane_tiled_down_impl<true>(W, SO, X, Y, p, sA, sB, s_lut2, tgid, tid, lane, sg);
        } else {
            threadgroup half sA[64][36];
            threadgroup half sB[32][68];
            ane_tiled_down_impl<false>(W, SO, X, Y, p, sA, sB, nullptr, tgid, tid, lane, sg);
        }
    }
}

kernel void ane_mlp_swiglu_tiled32(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup half sA[2][32][32];
            threadgroup half sBg[2][32][32];
            threadgroup half sBu[2][32][32];
            threadgroup half2 s_lut2_g[256];
            threadgroup half2 s_lut2_u[256];
            ane_g32_swiglu_tiled32_impl<true>(W, SO, X, Y, p, sA, sBg, sBu, s_lut2_g, s_lut2_u, tgid, n_tg, tid, lane, sg);
        } else {
            threadgroup half sA[2][32][32];
            threadgroup half sBg[2][32][32];
            threadgroup half sBu[2][32][32];
            ane_g32_swiglu_tiled32_impl<false>(W, SO, X, Y, p, sA, sBg, sBu, nullptr, nullptr, tgid, n_tg, tid, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup half sA[2][32][36];
            threadgroup half sBg[2][32][36];
            threadgroup half sBu[2][32][36];
            threadgroup half2 s_lut2_g[256];
            threadgroup half2 s_lut2_u[256];
            ane_swiglu_tiled32_impl<true>(W, SO, X, Y, p, sA, sBg, sBu, s_lut2_g, s_lut2_u, tgid, tid, lane, sg);
        } else {
            threadgroup half sA[2][32][36];
            threadgroup half sBg[2][32][36];
            threadgroup half sBu[2][32][36];
            ane_swiglu_tiled32_impl<false>(W, SO, X, Y, p, sA, sBg, sBu, nullptr, nullptr, tgid, tid, lane, sg);
        }
    }
}

kernel void ane_mlp_down_tiled32_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (FC_ANE_IS_G32) {
        if (FC_ANE_IS_LUT) {
            threadgroup half sA[2][32][32];
            threadgroup half sB[2][32][32];
            threadgroup half2 s_lut2[256];
            ane_g32_down_tiled32_sk_impl<true>(W, SO, X, partY, p, sA, sB, s_lut2, tgid, n_tg, tid, lane, sg);
        } else {
            threadgroup half sA[2][32][32];
            threadgroup half sB[2][32][32];
            ane_g32_down_tiled32_sk_impl<false>(W, SO, X, partY, p, sA, sB, nullptr, tgid, n_tg, tid, lane, sg);
        }
    } else {
        if (FC_ANE_IS_LUT) {
            threadgroup half sA[2][32][36];
            threadgroup half sB[2][32][36];
            threadgroup half2 s_lut2[256];
            ane_down_tiled32_sk_impl<true>(W, SO, X, partY, p, sA, sB, s_lut2, tgid, n_tg, tid, lane, sg);
        } else {
            threadgroup half sA[2][32][36];
            threadgroup half sB[2][32][36];
            ane_down_tiled32_sk_impl<false>(W, SO, X, partY, p, sA, sB, nullptr, tgid, n_tg, tid, lane, sg);
        }
    }
}
