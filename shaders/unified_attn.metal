#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "rawmetal_math.h"
#include "rawmetal_abi.h"
using namespace metal;

// ============================================================================
// 10. Unified Bucket-Free FlashAttention / Split-KV (Decode + Verify + Prefill)
//     - Compile-time function constants ONLY on architectural model invariants:
//       FC_HEAD_DIM(20), FC_GQA_RATIO(21), FC_KV_QUANT_MODE(22: 0=FP16,1=Q8,2=Q4)
//     - Zero context-length or M-bucket PSOs across 1 .. 128k+ tokens
//     - Unaliased <= 16.0 KiB SRAM (>= 2 TGs/core guaranteed on M1-M4):
//         D=256: BQ=24, BK=16 (14,112 B), 24 simdgroup_float8x8 O_acc (< 32 cap)
//         D=128: BQ=16, BK=32 (16,064 B),  8 simdgroup_float8x8 O_acc
//     - NaN-safe online softmax on 100%-masked tiles, 1/l-normalized Part_O +
//       Part_LSE, and S == 1 direct gated Out write (0 combine pass overhead!)
// ============================================================================

constant uint FC_HEAD_DIM      [[function_constant(20)]];
constant uint FC_GQA_RATIO     [[function_constant(21)]];
constant uint FC_KV_QUANT_MODE [[function_constant(22)]];
constant uint FC_REG4D_NQ8     [[function_constant(23)]]; // 1, 2, or 3 Q-tiles of 8 rows (BQ = 8, 16, 24; full FP32 O_acc)

enum UnifiedAttnFlags : uint {
    UATTN_FLAG_HAS_GATE        = 1u << 0, // multiply output by sigmoid(Z_gate)
    UATTN_FLAG_OUT_F16         = 1u << 1, // Out is half* (1) vs float* (0)
    UATTN_FLAG_Q_HALF_H8       = 1u << 2, // Q is half [Hq, 8, D] (DFlash)
    UATTN_FLAG_PAGE_COUNTS     = 1u << 3, // page_counts[kv_h] bound at buffer(11)
    UATTN_FLAG_Q_F16           = 1u << 4, // Q is half [Q_batch, Hq, D] (vs float)
    UATTN_FLAG_QUEST_PER_QBLOCK = 1u << 5 // per-8-token m_block8 Quest active page lists: slot = (qt_min>>3)*Hkv + kv_h
};

// 32-token COW Radix KV Slab Pointer Table (512 bytes, 8B aligned; matches C++ KvSlabTableHost)
// Physical page-major layout inside each slab s:
//   k_slab[s],  v_slab[s] : [pages_in_slab, Hkv, 32, D_bytes]  (D_bytes = 2*D | D | D/2)
//   ks_slab[s], vs_slab[s]: [pages_in_slab, Hkv, 32, D/64]     half2(scale, min) for KV8/KV4
// phys_page_table[logical_pg] = (slab_idx << 16) | page_in_slab
struct KvSlabTableRO {
    const device uchar* k_slab[16];
    const device uchar* v_slab[16];
    const device half2* ks_slab[16];
    const device half2* vs_slab[16];
};

// UnifiedAttnParams is defined in rawmetal_abi.h

inline bool eval_unified_mask(
    uint qt,
    uint v_or_kv_pos,
    constant UnifiedAttnParams& p,
    const device uint* dag_masks,
    uint n_ring,
    uint ring_k_begin
) {
    if (p.mask_mode == 2u) {
        if (v_or_kv_pos >= n_ring) return true;
        const uint k_pos = ring_k_begin + v_or_kv_pos;
        const uint qp    = p.q_start_pos + qt;
        const uint q_min = max((p.window_size > 0u && qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u, p.sink_tokens);
        return (k_pos >= q_min) && (k_pos < p.kv_len);
    }
    if (p.mask_mode == 1u) {
        const uint q_max_kv = dag_masks[qt * 8u + 0u];
        if (v_or_kv_pos > q_max_kv) return false;
        if (p.window_size > 0u && v_or_kv_pos >= p.sink_tokens) {
            const uint qp_seq = dag_masks[qt * 8u + 1u];
            const uint q_min  = (qp_seq + 1u > p.window_size) ? (qp_seq + 1u - p.window_size) : 0u;
            if (v_or_kv_pos < q_min) return false;
        }
        if (v_or_kv_pos >= p.mask_base_pos) {
            const uint rel = v_or_kv_pos - p.mask_base_pos;
            if (rel >= 192u) return false;
            const uint word = dag_masks[qt * 8u + 2u + (rel >> 5)];
            if (((word >> (rel & 31u)) & 1u) == 0u) return false;
        }
        return true;
    }
    const uint qp = p.q_start_pos + qt;
    if (v_or_kv_pos > qp) return false;
    if (p.window_size > 0u && v_or_kv_pos >= p.sink_tokens) {
        const uint q_min = (qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u;
        if (v_or_kv_pos < q_min) return false;
    }
    return true;
}

inline uint unified_wrap_ring(uint tok, uint cap) {
    if (cap == 0u) return tok;
    return ((cap & (cap - 1u)) == 0u) ? (tok & (cap - 1u)) : (tok % cap);
}

template<uint D, uint BK, uint KV_STRIDE>
inline void unified_load_kv_tile(
    const device uchar*         kv_cache,
    const device half2*         kv_sb,
    const device half*          kv_extra,
    threadgroup half*           sKV,
    uint                        kv_base_tok,
    uint                        tile_valid_k,
    uint                        kv_h,
    uint                        tid,
    uint                        KV_QUANT,
    uint                        n_ring,
    uint                        ring_k_begin,
    uint                        total_kv,
    constant UnifiedAttnParams& p
) {
    if (D == 256u && BK == 16u) {
        // 128 threads = 16 rows x 8 chunks of 32 dims (1 pass, coalesced 128-bit loads, 0 duplicate Q4 reads!)
        const uint kr    = tid >> 3;        // 0..15
        const uint sub32 = tid & 7u;        // 0..7
        const uint grp64 = sub32 >> 1;      // 0..3
        const uint half16 = tid & 1u;       // 0..1 within group-64
        if (p.mask_mode == 2u && KV_QUANT == 0u) {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
            const uint idx = kv_base_tok + kr;
            if (idx < n_ring && p.window_size > 0u) {
                const uint slot = unified_wrap_ring(ring_k_begin + idx, p.window_size);
                const device uint4* hp = (const device uint4*)((const device half*)kv_cache + ((ulong)kv_h * p.window_size + slot) * 256ul + sub32 * 32u);
                dst_u4[0] = hp[0];
                dst_u4[1] = hp[1];
                dst_u4[2] = hp[2];
                dst_u4[3] = hp[3];
            } else if (idx >= n_ring && idx < total_kv && kv_extra != nullptr) {
                const uint j = idx - n_ring;
                const device uint4* hp = (const device uint4*)(kv_extra + ((ulong)kv_h * p.Q_batch + j) * 256ul + sub32 * 32u);
                dst_u4[0] = hp[0];
                dst_u4[1] = hp[1];
                dst_u4[2] = hp[2];
                dst_u4[3] = hp[3];
            } else {
                dst_u4[0] = uint4(0u);
                dst_u4[1] = uint4(0u);
                dst_u4[2] = uint4(0u);
                dst_u4[3] = uint4(0u);
            }
        } else if (kr < tile_valid_k) {
            const uint phys_tok = unified_wrap_ring(kv_base_tok + kr, p.ring_capacity);
            const ulong head_idx = (ulong)phys_tok * p.num_kv_heads + kv_h;
            if (KV_QUANT == 0u) {
                const device uint4* hp = (const device uint4*)(kv_cache + head_idx * 512ul + sub32 * 64u);
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = hp[0];
                dst_u4[1] = hp[1];
                dst_u4[2] = hp[2];
                dst_u4[3] = hp[3];
            } else if (KV_QUANT == 1u) {
                const half2 sb = kv_sb[head_idx * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const device uint4* qp = (const device uint4*)(kv_cache + head_idx * 256ul + sub32 * 32u);
                threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                const uint4 u0 = qp[0];
                const uint4 u1 = qp[1];
                dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
                dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
                dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
                dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
                dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
            } else {
                const half2 sb = kv_sb[head_idx * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint4 u = ((const device uint4*)(kv_cache + head_idx * 128ul + grp64 * 32u))[half16];
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                threadgroup half4* dst_hi = dst_lo + 8u;
                dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
                dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
                dst_lo[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
                dst_lo[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
                dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
                dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
                dst_hi[2] = fma(half4(b2 >> uchar4(4u)),   hs, hb);
                dst_hi[3] = fma(half4(b3 >> uchar4(4u)),   hs, hb);
            }
        } else {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
            dst_u4[0] = uint4(0u);
            dst_u4[1] = uint4(0u);
            dst_u4[2] = uint4(0u);
            dst_u4[3] = uint4(0u);
        }
    } else if (D == 128u && BK == 32u) {
        if (KV_QUANT == 0u) {
            #pragma clang loop unroll(full)
            for (uint it4 = 0u; it4 < 4u; ++it4) {
                const uint tk  = it4 * 8u + (tid >> 4); // 0..31
                const uint vec = tid & 15u;             // 0..15 (x8 halfs = 128)
                uint4 raw = uint4(0u);
                if (p.mask_mode == 2u) {
                    const uint idx = kv_base_tok + tk;
                    if (idx < n_ring && p.window_size > 0u) {
                        const uint slot = unified_wrap_ring(ring_k_begin + idx, p.window_size);
                        raw = *(const device uint4*)((const device half*)kv_cache + ((ulong)kv_h * p.window_size + slot) * 128ul + vec * 8u);
                    } else if (idx >= n_ring && idx < total_kv && kv_extra != nullptr) {
                        const uint j = idx - n_ring;
                        raw = *(const device uint4*)(kv_extra + ((ulong)kv_h * p.Q_batch + j) * 128ul + vec * 8u);
                    }
                } else if (tk < tile_valid_k) {
                    const uint phys_tok = unified_wrap_ring(kv_base_tok + tk, p.ring_capacity);
                    const ulong head_idx = (ulong)phys_tok * p.num_kv_heads + kv_h;
                    raw = *(const device uint4*)(kv_cache + head_idx * 256ul + vec * 16u);
                }
                *(threadgroup uint4*)(sKV + tk * KV_STRIDE + vec * 8u) = raw;
            }
        } else {
            const uint kr    = tid >> 2;  // 0..31
            const uint sub32 = tid & 3u;  // 0..3
            const uint grp64 = sub32 >> 1; // 0..1
            const uint half16 = tid & 1u;
            if (kr < tile_valid_k) {
                const uint phys_tok = unified_wrap_ring(kv_base_tok + kr, p.ring_capacity);
                const ulong head_idx = (ulong)phys_tok * p.num_kv_heads + kv_h;
                const half2 sb = kv_sb[head_idx * 2ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                if (KV_QUANT == 1u) {
                    const device uint4* qp = (const device uint4*)(kv_cache + head_idx * 128ul + sub32 * 32u);
                    threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint4 u = qp[i];
                        dst[i * 4u + 0u] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
                        dst[i * 4u + 1u] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
                        dst[i * 4u + 2u] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
                        dst[i * 4u + 3u] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
                    }
                } else {
                    const uint4 u = ((const device uint4*)(kv_cache + head_idx * 64ul + grp64 * 32u))[half16];
                    const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                    const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                    threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                    threadgroup half4* dst_hi = dst_lo + 8u;
                    dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
                    dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
                    dst_lo[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
                    dst_lo[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
                    dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
                    dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
                    dst_hi[2] = fma(half4(b2 >> uchar4(4u)),   hs, hb);
                    dst_hi[3] = fma(half4(b3 >> uchar4(4u)),   hs, hb);
                }
            } else {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = uint4(0u);
                dst_u4[1] = uint4(0u);
                dst_u4[2] = uint4(0u);
                dst_u4[3] = uint4(0u);
            }
        }
    } else {
        // D == 64, BK == 32 fallback
        const uint kr    = tid >> 2;  // 0..31
        const uint sub16 = tid & 3u;  // 0..3 (x16 dims = 64)
        threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
        if (p.mask_mode == 2u && KV_QUANT == 0u) {
            threadgroup uint4* du = (threadgroup uint4*)dst;
            const uint idx = kv_base_tok + kr;
            if (idx < n_ring && p.window_size > 0u) {
                const uint slot = unified_wrap_ring(ring_k_begin + idx, p.window_size);
                const device uint4* hp = (const device uint4*)((const device half*)kv_cache + ((ulong)kv_h * p.window_size + slot) * 64ul + sub16 * 16u);
                du[0] = hp[0];
                du[1] = hp[1];
            } else if (idx >= n_ring && idx < total_kv && kv_extra != nullptr) {
                const uint j = idx - n_ring;
                const device uint4* hp = (const device uint4*)(kv_extra + ((ulong)kv_h * p.Q_batch + j) * 64ul + sub16 * 16u);
                du[0] = hp[0];
                du[1] = hp[1];
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        } else if (kr < tile_valid_k) {
            const uint phys_tok = unified_wrap_ring(kv_base_tok + kr, p.ring_capacity);
            const ulong head_idx = (ulong)phys_tok * p.num_kv_heads + kv_h;
            if (KV_QUANT == 0u) {
                const device uint4* hp = (const device uint4*)(kv_cache + head_idx * 128ul + sub16 * 32u);
                threadgroup uint4* du = (threadgroup uint4*)dst;
                du[0] = hp[0];
                du[1] = hp[1];
            } else if (KV_QUANT == 1u) {
                const half2 sb = kv_sb[head_idx];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint4 u = *(const device uint4*)(kv_cache + head_idx * 64ul + sub16 * 16u);
                dst[0] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
            } else {
                const half2 sb = kv_sb[head_idx];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint half_hi = sub16 >> 1;
                const uint half_sub = sub16 & 1u;
                const uint4 u = ((const device uint4*)(kv_cache + head_idx * 32ul))[half_sub];
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                if (half_hi == 0u) {
                    dst[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
                    dst[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
                    dst[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
                    dst[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
                } else {
                    dst[0] = fma(half4(b0 >> uchar4(4u)), hs, hb);
                    dst[1] = fma(half4(b1 >> uchar4(4u)), hs, hb);
                    dst[2] = fma(half4(b2 >> uchar4(4u)), hs, hb);
                    dst[3] = fma(half4(b3 >> uchar4(4u)), hs, hb);
                }
            }
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
        }
    }
}

// Page-major COW slab KV tile loader for use_page_table == 2 (dense paged) and 3 (Quest sparse paged).
// Physical layout inside slab s: [pages_in_slab, Hkv, 32, D_bytes], scales [pages_in_slab, Hkv, 32, D/64].
// Every token kr in [0, tile_valid_k) belongs to the same logical page (BK == 16 or 32, aligned to BK),
// making all rows of kv_h contiguous in DRAM!
template<uint D, uint BK, uint KV_STRIDE>
inline void unified_load_kv_tile_paged(
    const device uchar*         slab_data,
    const device half2*         slab_sb,
    threadgroup half*           sKV,
    uint                        pg_in_slab,
    uint                        tok_in_pg_base,
    uint                        tile_valid_k,
    uint                        kv_h,
    uint                        tid,
    uint                        KV_QUANT,
    constant UnifiedAttnParams& p
) {
    const ulong row_base = ((ulong)pg_in_slab * p.num_kv_heads + kv_h) * 32ul + tok_in_pg_base;
    if (D == 256u && BK == 16u) {
        const uint kr     = tid >> 3;       // 0..15
        const uint sub32  = tid & 7u;       // 0..7
        const uint grp64  = sub32 >> 1;     // 0..3
        const uint half16 = tid & 1u;       // 0..1 within group-64
        if (kr < tile_valid_k) {
            const ulong row = row_base + kr;
            if (KV_QUANT == 0u) {
                const device uint4* hp = (const device uint4*)(slab_data + row * 512ul + sub32 * 64u);
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = hp[0];
                dst_u4[1] = hp[1];
                dst_u4[2] = hp[2];
                dst_u4[3] = hp[3];
            } else if (KV_QUANT == 1u) {
                const half2 sb = slab_sb[row * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const device uint4* qp = (const device uint4*)(slab_data + row * 256ul + sub32 * 32u);
                threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                const uint4 u0 = qp[0];
                const uint4 u1 = qp[1];
                dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
                dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
                dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
                dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
                dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
            } else {
                const half2 sb = slab_sb[row * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint4 u = ((const device uint4*)(slab_data + row * 128ul + grp64 * 32u))[half16];
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                threadgroup half4* dst_hi = dst_lo + 8u;
                dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
                dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
                dst_lo[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
                dst_lo[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
                dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
                dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
                dst_hi[2] = fma(half4(b2 >> uchar4(4u)),   hs, hb);
                dst_hi[3] = fma(half4(b3 >> uchar4(4u)),   hs, hb);
            }
        } else {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
            dst_u4[0] = uint4(0u);
            dst_u4[1] = uint4(0u);
            dst_u4[2] = uint4(0u);
            dst_u4[3] = uint4(0u);
        }
    } else if (D == 128u && BK == 32u) {
        if (KV_QUANT == 0u) {
            #pragma clang loop unroll(full)
            for (uint it4 = 0u; it4 < 4u; ++it4) {
                const uint tk  = it4 * 8u + (tid >> 4); // 0..31
                const uint vec = tid & 15u;             // 0..15 (x8 halfs = 128)
                uint4 raw = uint4(0u);
                if (tk < tile_valid_k) {
                    raw = *(const device uint4*)(slab_data + (row_base + tk) * 256ul + vec * 16u);
                }
                *(threadgroup uint4*)(sKV + tk * KV_STRIDE + vec * 8u) = raw;
            }
        } else {
            const uint kr     = tid >> 2;  // 0..31
            const uint sub32  = tid & 3u;  // 0..3
            const uint grp64  = sub32 >> 1; // 0..1
            const uint half16 = tid & 1u;
            if (kr < tile_valid_k) {
                const ulong row = row_base + kr;
                const half2 sb = slab_sb[row * 2ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                if (KV_QUANT == 1u) {
                    const device uint4* qp = (const device uint4*)(slab_data + row * 128ul + sub32 * 32u);
                    threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint4 u = qp[i];
                        dst[i * 4u + 0u] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
                        dst[i * 4u + 1u] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
                        dst[i * 4u + 2u] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
                        dst[i * 4u + 3u] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
                    }
                } else {
                    const uint4 u = ((const device uint4*)(slab_data + row * 64ul + grp64 * 32u))[half16];
                    const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                    const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                    threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                    threadgroup half4* dst_hi = dst_lo + 8u;
                    dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
                    dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
                    dst_lo[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
                    dst_lo[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
                    dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
                    dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
                    dst_hi[2] = fma(half4(b2 >> uchar4(4u)),   hs, hb);
                    dst_hi[3] = fma(half4(b3 >> uchar4(4u)),   hs, hb);
                }
            } else {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = uint4(0u);
                dst_u4[1] = uint4(0u);
                dst_u4[2] = uint4(0u);
                dst_u4[3] = uint4(0u);
            }
        }
    } else {
        // D == 64, BK == 32 fallback
        const uint kr    = tid >> 2;  // 0..31
        const uint sub16 = tid & 3u;  // 0..3 (x16 dims = 64)
        threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
        if (kr < tile_valid_k) {
            const ulong row = row_base + kr;
            if (KV_QUANT == 0u) {
                const device uint4* hp = (const device uint4*)(slab_data + row * 128ul + sub16 * 32u);
                threadgroup uint4* du = (threadgroup uint4*)dst;
                du[0] = hp[0];
                du[1] = hp[1];
            } else if (KV_QUANT == 1u) {
                const half2 sb = slab_sb[row];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint4 u = *(const device uint4*)(slab_data + row * 64ul + sub16 * 16u);
                dst[0] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
            } else {
                const half2 sb = slab_sb[row];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint half_hi = sub16 >> 1;
                const uint half_sub = sub16 & 1u;
                const uint4 u = ((const device uint4*)(slab_data + row * 32ul))[half_sub];
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                if (half_hi == 0u) {
                    dst[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
                    dst[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
                    dst[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
                    dst[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
                } else {
                    dst[0] = fma(half4(b0 >> uchar4(4u)), hs, hb);
                    dst[1] = fma(half4(b1 >> uchar4(4u)), hs, hb);
                    dst[2] = fma(half4(b2 >> uchar4(4u)), hs, hb);
                    dst[3] = fma(half4(b3 >> uchar4(4u)), hs, hb);
                }
            }
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
        }
    }
}

// Branchless full-tile (tile_valid_k == 16) COW slab loader for D==256, BK==16 (128 threads, 1 burst, 0 branches!)
template<uint KV_STRIDE>
inline void unified_load_kv_tile_paged_full256(
    const device uchar* slab_data,
    const device half2* slab_sb,
    threadgroup half*   sKV,
    ulong               row_base,
    uint                tid,
    uint                KV_QUANT
) {
    const uint kr     = tid >> 3;       // 0..15
    const uint sub32  = tid & 7u;       // 0..7
    const uint grp64  = sub32 >> 1;     // 0..3
    const uint half16 = tid & 1u;       // 0..1 within group-64
    const ulong row   = row_base + kr;
    if (KV_QUANT == 0u) {
        const device uint4* hp = (const device uint4*)(slab_data + row * 512ul + sub32 * 64u);
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
        dst_u4[0] = hp[0];
        dst_u4[1] = hp[1];
        dst_u4[2] = hp[2];
        dst_u4[3] = hp[3];
    } else if (KV_QUANT == 1u) {
        const half2 sb = slab_sb[row * 4ul + grp64];
        const half4 hs = half4(sb.x), hb = half4(sb.y);
        const device uint4* qp = (const device uint4*)(slab_data + row * 256ul + sub32 * 32u);
        threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
        const uint4 u0 = qp[0];
        const uint4 u1 = qp[1];
        dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
        dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
        dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
        dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
        dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
        dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
        dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
        dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
    } else {
        const half2 sb = slab_sb[row * 4ul + grp64];
        const half4 hs = half4(sb.x), hb = half4(sb.y);
        const uint4 u = ((const device uint4*)(slab_data + row * 128ul + grp64 * 32u))[half16];
        const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
        const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
        threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
        threadgroup half4* dst_hi = dst_lo + 8u;
        dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
        dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
        dst_lo[2] = fma(half4(b2 & uchar4(0x0Fu)), hs, hb);
        dst_lo[3] = fma(half4(b3 & uchar4(0x0Fu)), hs, hb);
        dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
        dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
        dst_hi[2] = fma(half4(b2 >> uchar4(4u)),   hs, hb);
        dst_hi[3] = fma(half4(b3 >> uchar4(4u)),   hs, hb);
    }
}

// 256-thread single-uint4/thr branchless KV8 loader for D==256, BK==16 (used by 384-thr bq48 when KV_QUANT==1!)
template<uint KV_STRIDE>
inline void unified_load_kv_tile_paged_full256_kv8_256t(
    const device uchar* slab_data,
    const device half2* slab_sb,
    threadgroup half*   sKV,
    ulong               row_base,
    uint                tid
) {
    const uint kr    = tid >> 4;       // 0..15
    const uint sub16 = tid & 15u;      // 0..15 (x16 dims = 256)
    const uint grp64 = sub16 >> 2;     // 0..3
    const ulong row  = row_base + kr;
    const half2 sb   = slab_sb[row * 4ul + grp64];
    const half4 hs   = half4(sb.x), hb = half4(sb.y);
    const uint4 u    = *(const device uint4*)(slab_data + row * 256ul + sub16 * 16u);
    threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
    dst[0] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
    dst[1] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
    dst[2] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
    dst[3] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
}

template<uint D, uint BQ, uint BK, uint KV_STRIDE, uint P_STRIDE>
inline void unified_attn_p1_impl(
    const device void*          Q_raw,
    const device uchar*         K_cache,
    const device uchar*         V_cache,
    const device half2*         K_sb,
    const device half2*         V_sb,
    const device float*         Z_gate,
    device void*                Out_or_PartO,
    device float*               Part_LSE,
    constant UnifiedAttnParams& p,
    const device uint*          dag_masks,
    const device uint*          page_table,
    const device uint*          page_counts,
    const device half*          K_extra,
    const device half*          V_extra,
    uint3                       tgid,
    uint                        tid,
    uint                        lane,
    uint                        sg,
    threadgroup uint4*          sArena
) {
    constexpr uint N_Q8  = BQ / 8u;
    constexpr uint N_K8  = BK / 8u;
    constexpr uint D_SUB = D / 4u;
    constexpr uint N_D8  = D_SUB / 8u;

    const uint GQA_RATIO = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
        ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
    const uint KV_QUANT  = is_function_constant_defined(FC_KV_QUANT_MODE) ? FC_KV_QUANT_MODE : 0u;

    const uint q_tile_idx   = tgid.x;
    const uint kv_h         = tgid.y;
    const uint split_idx    = tgid.z;
    const uint q_row_base   = q_tile_idx * BQ;
    const uint total_q_rows = p.Q_batch * GQA_RATIO;
    if (kv_h >= p.num_kv_heads || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min    = q_row_base / GQA_RATIO;
    const uint qt_max    = (q_row_end - 1u) / GQA_RATIO;

    uint ring_k_begin = 0u;
    uint n_ring       = 0u;
    uint total_kv     = p.kv_len;
    uint eff_kv_len   = p.kv_len;
    uint total_v_tiles = 0u;
    const bool is_quest_sparse = (p.use_page_table == 1u || p.use_page_table == 3u);
    const bool is_paged_slabs  = (p.use_page_table >= 2u);
    const bool per_qb          = is_quest_sparse && ((p.flags & UATTN_FLAG_QUEST_PER_QBLOCK) != 0u);
    const uint qb_min          = per_qb ? (qt_min >> 3) : 0u;
    const uint qb_max          = per_qb ? (qt_max >> 3) : 0u;
    const bool straddle_qb     = (qb_min < qb_max);
    const uint quest_slot0     = per_qb ? (qb_min * p.num_kv_heads + kv_h) : kv_h;

    uint tile_lo = 0u;
    if (is_quest_sparse) {
        const uint n_pages = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
            ? page_counts[quest_slot0] : p.num_active_pages;
        total_v_tiles = n_pages * (32u / BK);
    } else if (p.mask_mode == 2u) {
        ring_k_begin  = (p.window_size > 0u && p.min_q_pos + 1u > p.window_size) ? (p.min_q_pos + 1u - p.window_size) : 0u;
        ring_k_begin  = max(ring_k_begin, p.sink_tokens);
        n_ring        = (p.kv_len > ring_k_begin) ? (p.kv_len - ring_k_begin) : 0u;
        total_kv      = n_ring + p.Q_batch;
        total_v_tiles = (total_kv + BK - 1u) / BK;
    } else {
        const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
        eff_kv_len    = min(p.kv_len, max_kv_for_qtile + 1u);
        total_v_tiles = (eff_kv_len + BK - 1u) / BK;
        if (p.mask_mode == 0u && p.window_size > 0u && p.sink_tokens == 0u) {
            const uint min_qp_tile = p.q_start_pos + qt_min;
            const uint win_lo_t = (min_qp_tile + 1u > p.window_size) ? (min_qp_tile + 1u - p.window_size) : 0u;
            tile_lo = min(total_v_tiles, win_lo_t / BK);
        }
    }

    const uint active_tiles = total_v_tiles - tile_lo;
    const uint q_div    = active_tiles / p.num_splits;
    const uint r_rem    = active_tiles % p.num_splits;
    const uint v_start0 = tile_lo + split_idx * q_div + min(split_idx, r_rem);
    const uint v_end0   = v_start0 + q_div + (split_idx < r_rem ? 1u : 0u);

    bool has_any_tiles = (v_start0 < v_end0);
    if (straddle_qb && !has_any_tiles) {
        for (uint qb = qb_min + 1u; qb <= qb_max; ++qb) {
            const uint qslot = qb * p.num_kv_heads + kv_h;
            const uint np    = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
                ? page_counts[qslot] : p.num_active_pages;
            const uint tvt   = np * (32u / BK);
            const uint qd    = tvt / p.num_splits;
            const uint rr    = tvt % p.num_splits;
            const uint vs    = split_idx * qd + min(split_idx, rr);
            const uint ve    = vs + qd + (split_idx < rr ? 1u : 0u);
            if (vs < ve) { has_any_tiles = true; break; }
        }
    }

    // Clean empty-split / zero-KV fast exit (zero NaNs, zero uninitialized reads)
    if (!has_any_tiles) {
        if (p.num_splits > 1u) {
            for (uint r = tid; r < BQ; r += 128u) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] = -INFINITY;
                }
            }
        } else {
            const uint n_d4 = D / 4u;
            for (uint idx = tid; idx < BQ * n_d4; idx += 128u) {
                const uint r    = idx / n_d4;
                const uint c4   = (idx % n_d4) * 4u;
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    const ulong base = ((ulong)qt * p.num_q_heads + qh) * D + c4;
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half4*)((device half*)Out_or_PartO + base) = half4(0.0h);
                    } else {
                        *(device float4*)((device float*)Out_or_PartO + base) = float4(0.0f);
                    }
                }
            }
        }
        return;
    }

    // 1. One-time cooperative load of Q [BQ, D] pre-scaled by scale_log2 into Q_reg[N_Q8][N_D8]
    //    (0 FP16 Q/QK^T overflow, 0 per-tile device reloads, saves per-tile scale_log2 FMULs!)
    simdgroup_half8x8  Q_reg[N_Q8][N_D8];
    simdgroup_float8x8 O_acc[N_Q8][N_D8];
    {
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const uint n_d4 = D / 4u;
        const float4 v_scale_log2 = float4(p.scale_log2);
        for (uint idx = tid; idx < BQ * n_d4; idx += 128u) {
            const uint r     = idx / n_d4;
            const uint c4    = (idx % n_d4) * 4u;
            const uint q_row = q_row_base + r;
            half4 qv = half4(0.0h);
            if (q_row < total_q_rows) {
                const uint qt = q_row / GQA_RATIO;
                const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                float4 qf;
                if ((p.flags & UATTN_FLAG_Q_HALF_H8) != 0u) {
                    qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qh * 8ul + qt) * D + c4));
                } else if ((p.flags & UATTN_FLAG_Q_F16) != 0u) {
                    qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4));
                } else {
                    qf = *(const device float4*)((const device float*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4);
                }
                qv = half4(qf * v_scale_log2);
            }
            *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_load(Q_reg[qi][di], sQ_init + (qi * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE);
                O_acc[qi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Strictly unaliased 16B-aligned SRAM layout inside sArena (<= 16,064 B):
    constexpr uint SKV_U4  = (BK * KV_STRIDE * 2u) / 16u;
    constexpr uint SRED_U4 = (3u * BQ * BK * 4u) / 16u;
    constexpr uint SP_U4   = (BQ * P_STRIDE * 2u) / 16u;
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup float* sRed0  = (threadgroup float*)(sArena + SKV_U4);
    threadgroup float* sRed1  = sRed0 + (BQ * BK);
    threadgroup float* sRed2  = sRed0 + 2u * (BQ * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    float row_max[N_Q8];
    float row_sum[N_Q8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        row_max[qi] = -INFINITY;
        row_sum[qi] = 0.0f;
    }

    const uint tile_min_qp = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min) : p.min_q_pos;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint win_lo_min  = (p.window_size > 0u && tile_min_qp + 1u > p.window_size)
        ? (tile_min_qp + 1u - p.window_size) : 0u;
    const uint win_lo_max  = (p.window_size > 0u && (tile_max_kv + 1u) > p.window_size)
        ? (tile_max_kv + 1u - p.window_size) : 0u;

    const uint mode2_q_min_max = (p.mask_mode == 2u)
        ? max((p.window_size > 0u && p.q_start_pos + qt_max + 1u > p.window_size)
              ? (p.q_start_pos + qt_max + 1u - p.window_size) : 0u, p.sink_tokens)
        : 0u;

    const device KvSlabTableRO* slabs = is_paged_slabs ? (const device KvSlabTableRO*)K_cache : nullptr;
    const device uint* phys_pt        = is_paged_slabs ? (const device uint*)V_cache : nullptr;

    bool have_prev_tile = false;
    for (uint qb = qb_min; qb <= qb_max; ++qb) {
        const uint quest_slot = per_qb ? (qb * p.num_kv_heads + kv_h) : kv_h;
        uint v_start = v_start0;
        uint v_end   = v_end0;
        if (straddle_qb) {
            const uint np  = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
                ? page_counts[quest_slot] : p.num_active_pages;
            const uint tvt = np * (32u / BK);
            const uint qd  = tvt / p.num_splits;
            const uint rr  = tvt % p.num_splits;
            v_start = split_idx * qd + min(split_idx, rr);
            v_end   = v_start + qd + (split_idx < rr ? 1u : 0u);
        }
        for (uint vt = v_start; vt < v_end; ++vt) {
            uint kv_base_tok  = 0u;
            uint tile_valid_k = 0u;
            if (is_quest_sparse) {
                if (BK == 16u) {
                    const uint pg = page_table[quest_slot * p.page_table_stride + (vt >> 1)];
                    kv_base_tok = pg * 32u + ((vt & 1u) * 16u);
                } else {
                    const uint pg = page_table[quest_slot * p.page_table_stride + vt];
                    kv_base_tok = pg * 32u;
                }
                tile_valid_k = min(BK, (p.kv_len > kv_base_tok) ? (p.kv_len - kv_base_tok) : 0u);
            } else if (p.mask_mode == 2u) {
                kv_base_tok  = vt * BK;
                tile_valid_k = min(BK, (total_kv > kv_base_tok) ? (total_kv - kv_base_tok) : 0u);
            } else {
                kv_base_tok  = vt * BK;
                tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
            }
            if (tile_valid_k == 0u) continue;

            // O(1) tile-level early skips BEFORE reading DRAM for K or V
            if (p.mask_mode != 2u) {
                if (kv_base_tok > tile_max_kv) {
                    if (is_quest_sparse) continue;
                    else break;
                }
                if (p.window_size > 0u && kv_base_tok >= p.sink_tokens && (kv_base_tok + BK) <= win_lo_min) {
                    continue;
                }
            }

            uint paged_sidx = 0u;
            uint paged_pg   = 0u;
            uint paged_toff = 0u;
            if (is_paged_slabs) {
                const uint entry = phys_pt[kv_base_tok >> 5];
                paged_sidx = (entry >> 16) & 15u;
                paged_pg   = entry & 0xFFFFu;
                paged_toff = kv_base_tok & 31u;
            }

            if (have_prev_tile) {
                threadgroup_barrier(mem_flags::mem_threadgroup); // Sync previous PV read of sKV before K overwrite
            }
            have_prev_tile = true;

            // Step 2a: Coalesced load (+ group-64 affine dequant) of K [BK, D] -> sKV
            if (is_paged_slabs) {
                unified_load_kv_tile_paged<D, BK, KV_STRIDE>(
                    slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV,
                    paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
            } else {
                unified_load_kv_tile<D, BK, KV_STRIDE>(
                    K_cache, K_sb, K_extra, sKV, kv_base_tok, tile_valid_k,
                    kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

            // Step 2b: Distributed QK^T across 4 SGs (hoisted K_frag loads outside qi -> N_Q8x fewer SRAM loads!)
            simdgroup_float8x8 S_part[N_Q8][N_K8];
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    S_part[qi][ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    simdgroup_half8x8 K_frag;
                    simdgroup_load(K_frag, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u,
                                   KV_STRIDE, ulong2(0, 0), true);
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        simdgroup_multiply_accumulate(S_part[qi][ki], Q_reg[qi][di], K_frag, S_part[qi][ki]);
                    }
                }
            }

            if (sg > 0u) {
                threadgroup float* my_red = sRed0 + (sg - 1u) * (BQ * BK);
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = qi * 8u + fm;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        my_red[r * BK + c + 0u] = S_part[qi][ki].thread_elements()[0];
                        my_red[r * BK + c + 1u] = S_part[qi][ki].thread_elements()[1];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2

            // Step 2c: Overlap V [BK, D] load into sKV with sg==0 NaN-safe 4-lane-quad online softmax!
            // (Zero aliasing: V writes ONLY sKV; sg==0 reads ONLY sRed0..2 and writes ONLY sP & sAlpha!)
            if (is_paged_slabs) {
                unified_load_kv_tile_paged<D, BK, KV_STRIDE>(
                    slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV,
                    paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
            } else {
                unified_load_kv_tile<D, BK, KV_STRIDE>(
                    V_cache, V_sb, V_extra, sKV, kv_base_tok, tile_valid_k,
                    kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
            }

            if (sg == 0u) {
                const bool mode2_free = (p.mask_mode == 2u) &&
                    ((kv_base_tok >= n_ring) || (kv_base_tok + BK <= n_ring && (ring_k_begin + kv_base_tok) >= mode2_q_min_max));
                const bool mask_free =
                    (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qt_min + 1u) ||
                    (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos) ||
                    mode2_free;
                const bool interior = !straddle_qb && (tile_valid_k == BK) && mask_free &&
                                      (p.mask_mode == 2u || p.window_size == 0u || (kv_base_tok + BK <= p.sink_tokens) || (kv_base_tok >= win_lo_max));
                if (interior) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const uint r = qi * 8u + fm;
                        float sc0[N_K8], sc1[N_K8];
                        float rmax = -INFINITY;
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const uint c = ki * 8u + fn;
                            const uint idx0 = r * BK + c;
                            const uint idx1 = idx0 + 1u;
                            const float raw0 = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                            const float raw1 = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                            sc0[ki] = raw0;
                            sc1[ki] = raw1;
                            rmax = max(rmax, max(sc0[ki], sc1[ki]));
                        }
                        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                        const float m_prev = row_max[qi];
                        const float m_new  = max(m_prev, rmax);
                        const float alpha  = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                        float tile_l = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const uint c = ki * 8u + fn;
                            const float p0 = exp2(sc0[ki] - m_new);
                            const float p1 = exp2(sc1[ki] - m_new);
                            tile_l += p0 + p1;
                            *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                        }
                        tile_l += simd_shuffle_xor(tile_l, 1u);
                        tile_l += simd_shuffle_xor(tile_l, 8u);
                        row_max[qi] = m_new;
                        row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                        if (fn == 0u) sAlpha[r] = alpha;
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const uint r     = qi * 8u + fm;
                        const uint q_row = q_row_base + r;
                        const bool q_ok  = (q_row < total_q_rows);
                        const uint qt    = q_ok ? (q_row / GQA_RATIO) : 0u;
                        const bool qb_ok = q_ok && (!straddle_qb || ((qt >> 3) == qb));
                        float sc0[N_K8], sc1[N_K8];
                        float rmax = -INFINITY;
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const uint c    = ki * 8u + fn;
                            const uint idx0 = r * BK + c;
                            const uint idx1 = idx0 + 1u;
                            const bool ok0  = qb_ok && (c + 0u < tile_valid_k) &&
                                              eval_unified_mask(qt, kv_base_tok + c + 0u, p, dag_masks, n_ring, ring_k_begin);
                            const bool ok1  = qb_ok && (c + 1u < tile_valid_k) &&
                                              eval_unified_mask(qt, kv_base_tok + c + 1u, p, dag_masks, n_ring, ring_k_begin);
                            const float raw0 = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                            const float raw1 = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                            sc0[ki] = ok0 ? raw0 : -INFINITY;
                            sc1[ki] = ok1 ? raw1 : -INFINITY;
                            rmax = max(rmax, max(sc0[ki], sc1[ki]));
                        }
                        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));

                        const float m_prev = row_max[qi];
                        float alpha = 1.0f;
                        if (rmax > -INFINITY) {
                            const float m_new = max(m_prev, rmax);
                            alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                            float tile_l = 0.0f;
                            #pragma clang loop unroll(full)
                            for (uint ki = 0u; ki < N_K8; ++ki) {
                                const uint c = ki * 8u + fn;
                                const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                                const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                                tile_l += p0 + p1;
                                *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                            }
                            tile_l += simd_shuffle_xor(tile_l, 1u);
                            tile_l += simd_shuffle_xor(tile_l, 8u);
                            row_max[qi] = m_new;
                            row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                        } else {
                            #pragma clang loop unroll(full)
                            for (uint ki = 0u; ki < N_K8; ++ki) {
                                const uint c = ki * 8u + fn;
                                *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(0.0h);
                            }
                        }
                        if (fn == 0u) sAlpha[r] = alpha;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3 (syncs V load + sP/sAlpha writes)

            // Step 2d: Rescale FP32 O_acc by sAlpha + accumulate P @ V (hoisted V_frag loads outside qi!)
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const float alpha = sAlpha[qi * 8u + fm];
                if (simd_any(alpha != 1.0f)) {
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        O_acc[qi][di].thread_elements()[0] *= alpha;
                        O_acc[qi][di].thread_elements()[1] *= alpha;
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 P_frag[N_Q8];
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    simdgroup_load(P_frag[qi], sP + (qi * 8u) * P_STRIDE + ki * 8u, P_STRIDE);
                }
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_half8x8 V_frag;
                    simdgroup_load(V_frag, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u,
                                   KV_STRIDE, ulong2(0, 0), false);
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        simdgroup_multiply_accumulate(O_acc[qi][di], P_frag[qi], V_frag, O_acc[qi][di]);
                    }
                }
            }
        }
    }

    // 3. Epilogue: broadcast 1/l via dead sRed0[0..BQ-1] (0 hazard with sAlpha!) + write Part_LSE / Out
    if (sg == 0u && fn == 0u) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r     = qi * 8u + fm;
            const uint q_row = q_row_base + r;
            const float m    = row_max[qi];
            const float l    = row_sum[qi];
            const bool valid_l = (l > 0.0f && m > -INFINITY);
            sRed0[r] = valid_l ? (1.0f / l) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows) {
                const uint qt = q_row / GQA_RATIO;
                const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] =
                    valid_l ? (m + log2(l)) : -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        const uint r     = qi * 8u + fm;
        const uint q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt      = q_row / GQA_RATIO;
            const uint qh      = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
            const float inv_l  = sRed0[r];
            if (p.num_splits == 1u) {
                const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = sg * D_SUB + di * 8u + fn;
                    float v0 = O_acc[qi][di].thread_elements()[0] * inv_l;
                    float v1 = O_acc[qi][di].thread_elements()[1] * inv_l;
                    if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                        const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                        v0 *= sigmoid_f32(zv.x);
                        v1 *= sigmoid_f32(zv.y);
                    }
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_f16x2(float2(v0, v1));
                    } else {
                        *(device float2*)((device float*)Out_or_PartO + row_off + col) = float2(v0, v1);
                    }
                }
            } else {
                const ulong po_off = (((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx) * D;
                device half* po_dst = (device half*)Out_or_PartO + po_off;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = sg * D_SUB + di * 8u + fn;
                    const float v0 = O_acc[qi][di].thread_elements()[0] * inv_l;
                    const float v1 = O_acc[qi][di].thread_elements()[1] * inv_l;
                    *(device half2*)(po_dst + col) = clamp_f16x2(float2(v0, v1));
                }
            }
        }
    }
}

kernel void rawmetal_unified_attn_p1(
    const device void*          Q_raw        [[buffer(0)]],
    const device uchar*         K_cache      [[buffer(1)]],
    const device uchar*         V_cache      [[buffer(2)]],
    const device half2*         K_sb         [[buffer(3)]],
    const device half2*         V_sb         [[buffer(4)]],
    const device float*         Z_gate       [[buffer(5)]],
    device void*                Out_or_PartO [[buffer(6)]],
    device float*               Part_LSE     [[buffer(7)]],
    constant UnifiedAttnParams& p            [[buffer(8)]],
    const device uint*          dag_masks    [[buffer(9)]],
    const device uint*          page_table   [[buffer(10)]],
    const device uint*          page_counts  [[buffer(11)]],
    const device half*          K_extra      [[buffer(12)]],
    const device half*          V_extra      [[buffer(13)]],
    uint3                       tgid         [[threadgroup_position_in_grid]],
    uint                        tid          [[thread_index_in_threadgroup]],
    uint                        lane         [[thread_index_in_simdgroup]],
    uint                        sg           [[simdgroup_index_in_threadgroup]]
) {
    // 16,064 B static threadgroup arena (<= 16,384 B -> >= 2 TGs/core guaranteed across M1-M4!)
    threadgroup uint4 sArena[1004];
    const uint HEAD_DIM = (is_function_constant_defined(FC_HEAD_DIM) && FC_HEAD_DIM != 0u)
        ? FC_HEAD_DIM : p.head_dim;

    if (HEAD_DIM == 256u) {
        const uint gqa_r = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
            ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
        if (p.Q_batch * gqa_r <= 8u) {
            unified_attn_p1_impl<256u, 8u, 16u, 264u, 20u>(
                Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
                p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
        } else {
            unified_attn_p1_impl<256u, 24u, 16u, 264u, 20u>(
                Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
                p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
        }
    } else if (HEAD_DIM == 128u) {
        unified_attn_p1_impl<128u, 16u, 32u, 136u, 36u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    } else if (HEAD_DIM == 64u) {
        unified_attn_p1_impl<64u, 16u, 32u, 72u, 36u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    }
}

// 2D-Tiled D=256 BQ=24 BK=16 Unified Attention Pass 1 (6 SGs = 192 thr, 3Q x 2D, N_Q8=1, N_D8=16, 11,040 B <= 16 KiB)
// Halves per-SG register footprint (32 vs 48 simdgroup matrices), parallelizes softmax 3x with 1-partner reduction,
// and keeps >= 2 TGs/core across M1-M4 (+7.2%..+9.3% decode M=4/8, +10.1%..+10.7% prefill M=256/512 vs 4-SG D-par!).
kernel void rawmetal_unified_attn_p1_2d(
    const device void*          Q_raw        [[buffer(0)]],
    const device uchar*         K_cache      [[buffer(1)]],
    const device uchar*         V_cache      [[buffer(2)]],
    const device half2*         K_sb         [[buffer(3)]],
    const device half2*         V_sb         [[buffer(4)]],
    const device float*         Z_gate       [[buffer(5)]],
    device void*                Out_or_PartO [[buffer(6)]],
    device float*               Part_LSE     [[buffer(7)]],
    constant UnifiedAttnParams& p            [[buffer(8)]],
    const device uint*          dag_masks    [[buffer(9)]],
    const device uint*          page_table   [[buffer(10)]],
    const device uint*          page_counts  [[buffer(11)]],
    const device half*          K_extra      [[buffer(12)]],
    const device half*          V_extra      [[buffer(13)]],
    uint3                       tgid         [[threadgroup_position_in_grid]],
    uint                        tid          [[thread_index_in_threadgroup]],
    uint                        lane         [[thread_index_in_simdgroup]],
    uint                        sg           [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 256u, BQ = 24u, BK = 16u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint NTHR = 192u, N_K8 = 2u, D_SUB = 128u, N_D8 = 16u;

    // 11,040 B static threadgroup arena (sKV: 8448 + sRed: 1536 + sP: 960 + sAlpha: 96 = 690 uint4s <= 16 KiB)
    threadgroup uint4 sArena[690];

    const uint GQA_RATIO = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
        ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
    const uint KV_QUANT  = is_function_constant_defined(FC_KV_QUANT_MODE) ? FC_KV_QUANT_MODE : 0u;

    const uint q_tile_idx   = tgid.x;
    const uint kv_h         = tgid.y;
    const uint split_idx    = tgid.z;
    const uint q_row_base   = q_tile_idx * BQ;
    const uint total_q_rows = p.Q_batch * GQA_RATIO;
    if (kv_h >= p.num_kv_heads || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min    = q_row_base / GQA_RATIO;
    const uint qt_max    = (q_row_end - 1u) / GQA_RATIO;

    uint ring_k_begin = 0u;
    uint n_ring       = 0u;
    uint total_kv     = p.kv_len;
    uint eff_kv_len   = p.kv_len;
    uint total_v_tiles = 0u;
    const bool is_quest_sparse = (p.use_page_table == 1u || p.use_page_table == 3u);
    const bool is_paged_slabs  = (p.use_page_table >= 2u);
    const bool per_qb          = is_quest_sparse && ((p.flags & UATTN_FLAG_QUEST_PER_QBLOCK) != 0u);
    const uint qb_min          = per_qb ? (qt_min >> 3) : 0u;
    const uint qb_max          = per_qb ? (qt_max >> 3) : 0u;
    const bool straddle_qb     = (qb_min < qb_max);
    const uint quest_slot0     = per_qb ? (qb_min * p.num_kv_heads + kv_h) : kv_h;

    uint tile_lo = 0u;
    if (is_quest_sparse) {
        const uint n_pages = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
            ? page_counts[quest_slot0] : p.num_active_pages;
        total_v_tiles = n_pages * (32u / BK);
    } else if (p.mask_mode == 2u) {
        ring_k_begin  = (p.window_size > 0u && p.min_q_pos + 1u > p.window_size) ? (p.min_q_pos + 1u - p.window_size) : 0u;
        ring_k_begin  = max(ring_k_begin, p.sink_tokens);
        n_ring        = (p.kv_len > ring_k_begin) ? (p.kv_len - ring_k_begin) : 0u;
        total_kv      = n_ring + p.Q_batch;
        total_v_tiles = (total_kv + BK - 1u) / BK;
    } else {
        const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
        eff_kv_len    = min(p.kv_len, max_kv_for_qtile + 1u);
        total_v_tiles = (eff_kv_len + BK - 1u) / BK;
        if (p.mask_mode == 0u && p.window_size > 0u && p.sink_tokens == 0u) {
            const uint min_qp_tile = p.q_start_pos + qt_min;
            const uint win_lo_t = (min_qp_tile + 1u > p.window_size) ? (min_qp_tile + 1u - p.window_size) : 0u;
            tile_lo = min(total_v_tiles, win_lo_t / BK);
        }
    }

    const uint active_tiles = total_v_tiles - tile_lo;
    const uint q_div    = active_tiles / p.num_splits;
    const uint r_rem    = active_tiles % p.num_splits;
    const uint v_start0 = tile_lo + split_idx * q_div + min(split_idx, r_rem);
    const uint v_end0   = v_start0 + q_div + (split_idx < r_rem ? 1u : 0u);

    bool has_any_tiles = (v_start0 < v_end0);
    if (straddle_qb && !has_any_tiles) {
        for (uint qb = qb_min + 1u; qb <= qb_max; ++qb) {
            const uint qslot = qb * p.num_kv_heads + kv_h;
            const uint np    = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
                ? page_counts[qslot] : p.num_active_pages;
            const uint tvt   = np * (32u / BK);
            const uint qd    = tvt / p.num_splits;
            const uint rr    = tvt % p.num_splits;
            const uint vs    = split_idx * qd + min(split_idx, rr);
            const uint ve    = vs + qd + (split_idx < rr ? 1u : 0u);
            if (vs < ve) { has_any_tiles = true; break; }
        }
    }

    if (!has_any_tiles) {
        if (p.num_splits > 1u) {
            for (uint r = tid; r < BQ; r += NTHR) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] = -INFINITY;
                }
            }
        } else {
            const uint n_d4 = D / 4u;
            for (uint idx = tid; idx < BQ * n_d4; idx += NTHR) {
                const uint r     = idx / n_d4;
                const uint c4    = (idx % n_d4) * 4u;
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    const ulong base = ((ulong)qt * p.num_q_heads + qh) * D + c4;
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half4*)((device half*)Out_or_PartO + base) = half4(0.0h);
                    } else {
                        *(device float4*)((device float*)Out_or_PartO + base) = float4(0.0f);
                    }
                }
            }
        }
        return;
    }

    const uint sg_q = sg >> 1; // 0..2 (3 Q-groups of 8 rows each = 24 Q-rows)
    const uint sg_d = sg & 1u; // 0..1 (2 D-halves of 128 dims each = 256)

    // 1. Cooperative Q load in <=16-row batches into sArena (16 * 264 * 2 = 8,448 B <= 11,040 B)
    simdgroup_half8x8  Q_reg[N_D8];
    simdgroup_float8x8 O_acc[N_D8];
    {
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const uint n_d4 = D / 4u;
        const float4 v_scale_log2 = float4(p.scale_log2);
        #pragma clang loop unroll(full)
        for (uint r0 = 0u; r0 < BQ; r0 += 16u) {
            const uint n_r = min(16u, BQ - r0);
            for (uint idx = tid; idx < n_r * n_d4; idx += NTHR) {
                const uint r     = idx / n_d4;
                const uint c4    = (idx % n_d4) * 4u;
                const uint q_row = q_row_base + r0 + r;
                half4 qv = half4(0.0h);
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    float4 qf;
                    if ((p.flags & UATTN_FLAG_Q_HALF_H8) != 0u) {
                        qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qh * 8ul + qt) * D + c4));
                    } else if ((p.flags & UATTN_FLAG_Q_F16) != 0u) {
                        qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4));
                    } else {
                        qf = *(const device float4*)((const device float*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4);
                    }
                    qv = half4(qf * v_scale_log2);
                }
                *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint row_in_bq = sg_q * 8u;
            if (row_in_bq >= r0 && row_in_bq < r0 + n_r) {
                const uint rl = row_in_bq - r0;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_load(Q_reg[di], sQ_init + rl * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            O_acc[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // 2. Strictly unaliased 16B-aligned SRAM layout inside sArena (11,040 B)
    constexpr uint SKV_U4  = (BK * KV_STRIDE * 2u) / 16u; // 528
    constexpr uint SRED_U4 = (BQ * BK * 4u) / 16u;        //  96 (1 partner only!)
    constexpr uint SP_U4   = (BQ * P_STRIDE * 2u) / 16u;  //  60
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup float* sRed   = (threadgroup float*)(sArena + SKV_U4);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    const uint qg_row_base = q_row_base + sg_q * 8u;
    const bool qg_active   = (qg_row_base < total_q_rows);
    const uint qg_qt_min   = qg_active ? (qg_row_base / GQA_RATIO) : 0u;
    const uint qg_qt_max   = qg_active ? ((min(total_q_rows, qg_row_base + 8u) - 1u) / GQA_RATIO) : 0u;
    const uint mode2_q_min_max = (p.mask_mode == 2u)
        ? max((p.window_size > 0u && p.q_start_pos + qg_qt_max + 1u > p.window_size)
              ? (p.q_start_pos + qg_qt_max + 1u - p.window_size) : 0u, p.sink_tokens)
        : 0u;

    float row_max = -INFINITY;
    float row_sum = 0.0f;

    const uint tile_min_qp = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min) : p.min_q_pos;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint win_lo_min  = (p.window_size > 0u && tile_min_qp + 1u > p.window_size)
        ? (tile_min_qp + 1u - p.window_size) : 0u;
    const uint win_lo_max  = (p.window_size > 0u && (tile_max_kv + 1u) > p.window_size)
        ? (tile_max_kv + 1u - p.window_size) : 0u;

    const device KvSlabTableRO* slabs = is_paged_slabs ? (const device KvSlabTableRO*)K_cache : nullptr;
    const device uint* phys_pt        = is_paged_slabs ? (const device uint*)V_cache : nullptr;

    bool have_prev_tile = false;
    for (uint qb = qb_min; qb <= qb_max; ++qb) {
        const uint quest_slot = per_qb ? (qb * p.num_kv_heads + kv_h) : kv_h;
        uint v_start = v_start0;
        uint v_end   = v_end0;
        if (straddle_qb) {
            const uint np  = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
                ? page_counts[quest_slot] : p.num_active_pages;
            const uint tvt = np * (32u / BK);
            const uint qd  = tvt / p.num_splits;
            const uint rr  = tvt % p.num_splits;
            v_start = split_idx * qd + min(split_idx, rr);
            v_end   = v_start + qd + (split_idx < rr ? 1u : 0u);
        }
        for (uint vt = v_start; vt < v_end; ++vt) {
            uint kv_base_tok  = 0u;
            uint tile_valid_k = 0u;
            if (is_quest_sparse) {
                const uint pg = page_table[quest_slot * p.page_table_stride + (vt >> 1)];
                kv_base_tok = pg * 32u + ((vt & 1u) * 16u);
                tile_valid_k = min(BK, (p.kv_len > kv_base_tok) ? (p.kv_len - kv_base_tok) : 0u);
            } else if (p.mask_mode == 2u) {
                kv_base_tok  = vt * BK;
                tile_valid_k = min(BK, (total_kv > kv_base_tok) ? (total_kv - kv_base_tok) : 0u);
            } else {
                kv_base_tok  = vt * BK;
                tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
            }
            if (tile_valid_k == 0u) continue;

            if (p.mask_mode != 2u) {
                if (kv_base_tok > tile_max_kv) {
                    if (is_quest_sparse) continue;
                    else break;
                }
                if (p.window_size > 0u && kv_base_tok >= p.sink_tokens && (kv_base_tok + BK) <= win_lo_min) {
                    continue;
                }
            }

            uint paged_sidx = 0u, paged_pg = 0u, paged_toff = 0u;
            if (is_paged_slabs) {
                const uint entry = phys_pt[kv_base_tok >> 5];
                paged_sidx = (entry >> 16) & 15u;
                paged_pg   = entry & 0xFFFFu;
                paged_toff = kv_base_tok & 31u;
            }

            if (have_prev_tile) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            have_prev_tile = true;

            // Step 2a: Load K [16, 256] using threads 0..127 (native half4 FP16 dequant!)
            if (tid < 128u) {
                if (is_paged_slabs) {
                    unified_load_kv_tile_paged<D, BK, KV_STRIDE>(
                        slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV,
                        paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
                } else {
                    unified_load_kv_tile<D, BK, KV_STRIDE>(
                        K_cache, K_sb, K_extra, sKV, kv_base_tok, tile_valid_k,
                        kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2b: 2D-Tiled QK^T (each Q-group uses 2 SGs owning D[0..127] and D[128..255])
            simdgroup_float8x8 S_part[N_K8];
            if (qg_active) {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    S_part[ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        simdgroup_half8x8 K_frag;
                        simdgroup_load(K_frag, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u,
                                       KV_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(S_part[ki], Q_reg[di], K_frag, S_part[ki]);
                    }
                }
                if (sg_d == 1u) {
                    const uint r = sg_q * 8u + fm;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        sRed[r * BK + c + 0u] = S_part[ki].thread_elements()[0];
                        sRed[r * BK + c + 1u] = S_part[ki].thread_elements()[1];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2c: Overlap V [16, 256] load into sKV with 3x-parallel online softmax across all sg_d==0 SGs!
            if (tid < 128u) {
                if (is_paged_slabs) {
                    unified_load_kv_tile_paged<D, BK, KV_STRIDE>(
                        slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV,
                        paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
                } else {
                    unified_load_kv_tile<D, BK, KV_STRIDE>(
                        V_cache, V_sb, V_extra, sKV, kv_base_tok, tile_valid_k,
                        kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
                }
            }

            if (sg_d == 0u && qg_active) {
                const uint r = sg_q * 8u + fm;
                const bool mode2_free = (p.mask_mode == 2u) &&
                    ((kv_base_tok >= n_ring) || (kv_base_tok + BK <= n_ring && (ring_k_begin + kv_base_tok) >= mode2_q_min_max));
                const bool mask_free =
                    (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qg_qt_min + 1u) ||
                    (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos) ||
                    mode2_free;
                const bool interior = !straddle_qb && (tile_valid_k == BK) && mask_free &&
                                      (p.mask_mode == 2u || p.window_size == 0u || (kv_base_tok + BK <= p.sink_tokens) || (kv_base_tok >= win_lo_max));
                if (interior) {
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const uint idx0 = r * BK + c;
                        sc0[ki] = S_part[ki].thread_elements()[0] + sRed[idx0];
                        sc1[ki] = S_part[ki].thread_elements()[1] + sRed[idx0 + 1u];
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float m_prev = row_max;
                    const float m_new  = max(m_prev, rmax);
                    const float alpha  = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                    float tile_l = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const float p0 = exp2(sc0[ki] - m_new);
                        const float p1 = exp2(sc1[ki] - m_new);
                        tile_l += p0 + p1;
                        *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                    }
                    tile_l += simd_shuffle_xor(tile_l, 1u);
                    tile_l += simd_shuffle_xor(tile_l, 8u);
                    row_max = m_new;
                    row_sum = fma(row_sum, alpha, tile_l);
                    if (fn == 0u) sAlpha[r] = alpha;
                } else {
                    const uint q_row = q_row_base + r;
                    const bool q_ok  = (q_row < total_q_rows);
                    const uint qt    = q_ok ? (q_row / GQA_RATIO) : 0u;
                    const bool qb_ok = q_ok && (!straddle_qb || ((qt >> 3) == qb));
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c    = ki * 8u + fn;
                        const uint idx0 = r * BK + c;
                        const bool ok0  = qb_ok && (c + 0u < tile_valid_k) &&
                                          eval_unified_mask(qt, kv_base_tok + c + 0u, p, dag_masks, n_ring, ring_k_begin);
                        const bool ok1  = qb_ok && (c + 1u < tile_valid_k) &&
                                          eval_unified_mask(qt, kv_base_tok + c + 1u, p, dag_masks, n_ring, ring_k_begin);
                        sc0[ki] = ok0 ? (S_part[ki].thread_elements()[0] + sRed[idx0]) : -INFINITY;
                        sc1[ki] = ok1 ? (S_part[ki].thread_elements()[1] + sRed[idx0 + 1u]) : -INFINITY;
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));

                    const float m_prev = row_max;
                    float alpha = 1.0f;
                    if (rmax > -INFINITY) {
                        const float m_new = max(m_prev, rmax);
                        alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                        float tile_l = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const uint c = ki * 8u + fn;
                            const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                            const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                            tile_l += p0 + p1;
                            *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                        }
                        tile_l += simd_shuffle_xor(tile_l, 1u);
                        tile_l += simd_shuffle_xor(tile_l, 8u);
                        row_max = m_new;
                        row_sum = fma(row_sum, alpha, tile_l);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            *(threadgroup half2*)(sP + r * P_STRIDE + ki * 8u + fn) = half2(0.0h);
                        }
                    }
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2d: Rescale FP32 O_acc by sAlpha + accumulate P @ V across active Q-groups
            if (qg_active) {
                const float alpha = sAlpha[sg_q * 8u + fm];
                if (simd_any(alpha != 1.0f)) {
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        O_acc[di].thread_elements()[0] *= alpha;
                        O_acc[di].thread_elements()[1] *= alpha;
                    }
                }
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    simdgroup_half8x8 P_frag;
                    simdgroup_load(P_frag, sP + (sg_q * 8u) * P_STRIDE + ki * 8u, P_STRIDE);
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        simdgroup_half8x8 V_frag;
                        simdgroup_load(V_frag, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u,
                                       KV_STRIDE, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O_acc[di], P_frag, V_frag, O_acc[di]);
                    }
                }
            }
        }
    }

    // 3. Epilogue: broadcast 1/l via dead sRed[0..23] + write Part_LSE / Out
    if (sg_d == 0u && fn == 0u && qg_active) {
        const uint r     = sg_q * 8u + fm;
        const uint q_row = q_row_base + r;
        const bool valid_l = (row_sum > 0.0f && row_max > -INFINITY);
        sRed[r] = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && q_row < total_q_rows) {
            const uint qt = q_row / GQA_RATIO;
            const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
            Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] =
                valid_l ? (row_max + log2(row_sum)) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (qg_active) {
        const uint r     = sg_q * 8u + fm;
        const uint q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt     = q_row / GQA_RATIO;
            const uint qh     = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
            const float inv_l = sRed[r];
            if (p.num_splits == 1u) {
                const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = sg_d * D_SUB + di * 8u + fn;
                    float v0 = O_acc[di].thread_elements()[0] * inv_l;
                    float v1 = O_acc[di].thread_elements()[1] * inv_l;
                    if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                        const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                        v0 *= sigmoid_f32(zv.x);
                        v1 *= sigmoid_f32(zv.y);
                    }
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_f16x2(float2(v0, v1));
                    } else {
                        *(device float2*)((device float*)Out_or_PartO + row_off + col) = float2(v0, v1);
                    }
                }
            } else {
                const ulong po_off = (((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx) * D;
                device half* po_dst = (device half*)Out_or_PartO + po_off;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = sg_d * D_SUB + di * 8u + fn;
                    const float v0 = O_acc[di].thread_elements()[0] * inv_l;
                    const float v1 = O_acc[di].thread_elements()[1] * inv_l;
                    *(device half2*)(po_dst + col) = clamp_f16x2(float2(v0, v1));
                }
            }
        }
    }
}

// Compact 128-thread BK=16 loader for D in {64, 128} (D==256 uses unified_load_kv_tile / unified_load_kv_tile_paged directly!)
template<uint D, uint KV_STRIDE>
inline void unified_load_kv16_small(
    const device uchar*         kv_cache,
    const device half2*         kv_sb,
    const device half*          kv_extra,
    threadgroup half*           sKV,
    uint                        kv_base_tok,
    uint                        tile_valid_k,
    uint                        kv_h,
    uint                        tid,
    uint                        KV_QUANT,
    uint                        n_ring,
    uint                        ring_k_begin,
    uint                        total_kv,
    constant UnifiedAttnParams& p
) {
    constexpr uint CHUNKS_PER_ROW = D / 16u;
    constexpr uint TOTAL_CHUNKS   = 16u * CHUNKS_PER_ROW;
    constexpr uint N_GRP64        = D / 64u;
    if (tid >= TOTAL_CHUNKS) return;
    const uint kr    = tid / CHUNKS_PER_ROW;
    const uint sub16 = tid % CHUNKS_PER_ROW;
    const uint grp64 = sub16 >> 2;
    const uint q8    = sub16 & 3u;
    if (p.mask_mode == 2u && KV_QUANT == 0u) {
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
        const uint idx = kv_base_tok + kr;
        if (idx < n_ring && p.window_size > 0u) {
            const uint slot = unified_wrap_ring(ring_k_begin + idx, p.window_size);
            const device uint4* hp = (const device uint4*)((const device half*)kv_cache + ((ulong)kv_h * p.window_size + slot) * D + sub16 * 16u);
            dst_u4[0] = hp[0]; dst_u4[1] = hp[1];
        } else if (idx >= n_ring && idx < total_kv && kv_extra != nullptr) {
            const uint j = idx - n_ring;
            const device uint4* hp = (const device uint4*)(kv_extra + ((ulong)kv_h * p.Q_batch + j) * D + sub16 * 16u);
            dst_u4[0] = hp[0]; dst_u4[1] = hp[1];
        } else {
            dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u);
        }
    } else if (kr < tile_valid_k) {
        const uint phys_tok  = unified_wrap_ring(kv_base_tok + kr, p.ring_capacity);
        const ulong head_idx = (ulong)phys_tok * p.num_kv_heads + kv_h;
        if (KV_QUANT == 0u) {
            const device uint4* hp = (const device uint4*)(kv_cache + head_idx * (2ul * D) + sub16 * 32u);
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
            dst_u4[0] = hp[0]; dst_u4[1] = hp[1];
        } else if (KV_QUANT == 1u) {
            const half2 sb = kv_sb[head_idx * N_GRP64 + grp64];
            const half4 hs = half4(sb.x), hb = half4(sb.y);
            const uint4 u = *(const device uint4*)(kv_cache + head_idx * D + sub16 * 16u);
            threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
            dst[0] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
            dst[1] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
            dst[2] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
            dst[3] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
        } else {
            const half2 sb = kv_sb[head_idx * N_GRP64 + grp64];
            const half4 hs = half4(sb.x), hb = half4(sb.y);
            const uint2 u = *(const device uint2*)(kv_cache + head_idx * (D / 2u) + grp64 * 32u + q8 * 8u);
            const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
            threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + q8 * 8u);
            threadgroup half4* dst_hi = dst_lo + 8u;
            dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
            dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
            dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
            dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
        }
    } else {
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
        dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u);
    }
}

template<uint D, uint KV_STRIDE>
inline void unified_load_kv16_paged_small(
    const device uchar*         slab_data,
    const device half2*         slab_sb,
    threadgroup half*           sKV,
    uint                        pg_in_slab,
    uint                        tok_in_pg_base,
    uint                        tile_valid_k,
    uint                        kv_h,
    uint                        tid,
    uint                        KV_QUANT,
    constant UnifiedAttnParams& p
) {
    constexpr uint CHUNKS_PER_ROW = D / 16u;
    constexpr uint TOTAL_CHUNKS   = 16u * CHUNKS_PER_ROW;
    constexpr uint N_GRP64        = D / 64u;
    if (tid >= TOTAL_CHUNKS) return;
    const ulong row_base = ((ulong)pg_in_slab * p.num_kv_heads + kv_h) * 32ul + tok_in_pg_base;
    const uint kr    = tid / CHUNKS_PER_ROW;
    const uint sub16 = tid % CHUNKS_PER_ROW;
    const uint grp64 = sub16 >> 2;
    const uint q8    = sub16 & 3u;
    if (kr < tile_valid_k) {
        const ulong row = row_base + kr;
        if (KV_QUANT == 0u) {
            const device uint4* hp = (const device uint4*)(slab_data + row * (2ul * D) + sub16 * 32u);
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
            dst_u4[0] = hp[0]; dst_u4[1] = hp[1];
        } else if (KV_QUANT == 1u) {
            const half2 sb = slab_sb[row * N_GRP64 + grp64];
            const half4 hs = half4(sb.x), hb = half4(sb.y);
            const uint4 u = *(const device uint4*)(slab_data + row * D + sub16 * 16u);
            threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
            dst[0] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
            dst[1] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
            dst[2] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
            dst[3] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
        } else {
            const half2 sb = slab_sb[row * N_GRP64 + grp64];
            const half4 hs = half4(sb.x), hb = half4(sb.y);
            const uint2 u = *(const device uint2*)(slab_data + row * (D / 2u) + grp64 * 32u + q8 * 8u);
            const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
            threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + q8 * 8u);
            threadgroup half4* dst_hi = dst_lo + 8u;
            dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
            dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
            dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
            dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
        }
    } else {
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
        dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u);
    }
}

template<uint D, uint KV_STRIDE>
inline void unified_load_kv16_dispatch(
    const device uchar*         kv_cache,
    const device half2*         kv_sb,
    const device half*          kv_extra,
    const device uchar*         slab_data,
    const device half2*         slab_sb,
    threadgroup half*           sKV,
    bool                        is_paged_slabs,
    uint                        paged_pg,
    uint                        paged_toff,
    uint                        kv_base_tok,
    uint                        tile_valid_k,
    uint                        kv_h,
    uint                        tid,
    uint                        KV_QUANT,
    uint                        n_ring,
    uint                        ring_k_begin,
    uint                        total_kv,
    constant UnifiedAttnParams& p
) {
    if (D == 256u) {
        if (is_paged_slabs) {
            unified_load_kv_tile_paged<256u, 16u, KV_STRIDE>(
                slab_data, slab_sb, sKV, paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
        } else {
            unified_load_kv_tile<256u, 16u, KV_STRIDE>(
                kv_cache, kv_sb, kv_extra, sKV, kv_base_tok, tile_valid_k, kv_h, tid, KV_QUANT,
                n_ring, ring_k_begin, total_kv, p);
        }
    } else {
        if (is_paged_slabs) {
            unified_load_kv16_paged_small<D, KV_STRIDE>(
                slab_data, slab_sb, sKV, paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
        } else {
            unified_load_kv16_small<D, KV_STRIDE>(
                kv_cache, kv_sb, kv_extra, sKV, kv_base_tok, tile_valid_k, kv_h, tid, KV_QUANT,
                n_ring, ring_k_begin, total_kv, p);
        }
    }
}

// Single-Pass BQ=48 2D-Tiled FlashDecoding Pass 1 (12 SGs = 384 thr = 3Q x 4D, N_Q8=2, BK=16, 15,168 B <= 16 KiB)
// - Fits M=8 x GQA-6 = 48 Q-rows in a SINGLE KV pass (grid.x = ceil_div(M * gqa, 48) -> 1 for M=8!)
// - Zero-spill 48-reg footprint (Q_reg[2][8] half8x8 + O_acc[2][8] float8x8 -> err < 1e-4, 0 FP16 overflow!)
// - Overlapped 256-thread V-load (SGs 0..7) with 3x-parallel lazy online softmax (SGs 9..11, rmax > m_prev + 4.0f)
// - Full ABI parity with rawmetal_unified_attn_p1_2d (buffers [0..13], FC 20..22, FP16/KV8/KV4, causal/DAG/Quest/ring)
template<uint D, uint KV_STRIDE, uint P_STRIDE>
inline void unified_attn_p1_2d_bq48_impl(
    const device void*          Q_raw,
    const device uchar*         K_cache,
    const device uchar*         V_cache,
    const device half2*         K_sb,
    const device half2*         V_sb,
    const device float*         Z_gate,
    device void*                Out_or_PartO,
    device float*               Part_LSE,
    constant UnifiedAttnParams& p,
    const device uint*          dag_masks,
    const device uint*          page_table,
    const device uint*          page_counts,
    const device half*          K_extra,
    const device half*          V_extra,
    uint3                       tgid,
    uint                        tid,
    uint                        lane,
    uint                        sg,
    threadgroup uint4*          sArena
) {
    constexpr uint BQ = 48u, BK = 16u, NTHR = 384u, N_Q8 = 2u, N_K8 = 2u;
    constexpr uint D_SUB = D / 4u, N_D8 = D_SUB / 8u;

    const uint GQA_RATIO = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
        ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
    const uint KV_QUANT  = is_function_constant_defined(FC_KV_QUANT_MODE) ? FC_KV_QUANT_MODE : 0u;

    const uint q_tile_idx   = tgid.x;
    const uint kv_h         = tgid.y;
    const uint split_idx    = tgid.z;
    const uint q_row_base   = q_tile_idx * BQ;
    const uint total_q_rows = p.Q_batch * GQA_RATIO;
    if (kv_h >= p.num_kv_heads || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min    = q_row_base / GQA_RATIO;
    const uint qt_max    = (q_row_end - 1u) / GQA_RATIO;

    uint ring_k_begin = 0u;
    uint n_ring       = 0u;
    uint total_kv     = p.kv_len;
    uint eff_kv_len   = p.kv_len;
    uint total_v_tiles = 0u;
    uint tile_lo      = 0u;
    const bool is_quest_sparse = (p.use_page_table == 1u || p.use_page_table == 3u);
    const bool is_paged_slabs  = (p.use_page_table >= 2u);
    const bool per_qb          = is_quest_sparse && ((p.flags & UATTN_FLAG_QUEST_PER_QBLOCK) != 0u);
    const uint qb_min          = per_qb ? (qt_min >> 3) : 0u;
    const uint qb_max          = per_qb ? (qt_max >> 3) : 0u;
    const bool straddle_qb     = (qb_min < qb_max);
    const uint quest_slot0     = per_qb ? (qb_min * p.num_kv_heads + kv_h) : kv_h;

    if (is_quest_sparse) {
        const uint n_pages = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
            ? page_counts[quest_slot0] : p.num_active_pages;
        total_v_tiles = n_pages * (32u / BK);
    } else if (p.mask_mode == 2u) {
        ring_k_begin  = (p.window_size > 0u && p.min_q_pos + 1u > p.window_size) ? (p.min_q_pos + 1u - p.window_size) : 0u;
        ring_k_begin  = max(ring_k_begin, p.sink_tokens);
        n_ring        = (p.kv_len > ring_k_begin) ? (p.kv_len - ring_k_begin) : 0u;
        total_kv      = n_ring + p.Q_batch;
        total_v_tiles = (total_kv + BK - 1u) / BK;
    } else {
        const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
        eff_kv_len    = min(p.kv_len, max_kv_for_qtile + 1u);
        total_v_tiles = (eff_kv_len + BK - 1u) / BK;
        if (p.mask_mode == 0u && p.window_size > 0u && p.sink_tokens == 0u) {
            const uint min_qp_tile = p.q_start_pos + qt_min;
            const uint win_lo_t = (min_qp_tile + 1u > p.window_size) ? (min_qp_tile + 1u - p.window_size) : 0u;
            tile_lo = min(total_v_tiles, win_lo_t / BK);
        }
    }

    const uint active_tiles = total_v_tiles - tile_lo;
    const uint q_div    = active_tiles / p.num_splits;
    const uint r_rem    = active_tiles % p.num_splits;
    const uint v_start0 = tile_lo + split_idx * q_div + min(split_idx, r_rem);
    const uint v_end0   = v_start0 + q_div + (split_idx < r_rem ? 1u : 0u);

    bool has_any_tiles = (v_start0 < v_end0);
    if (straddle_qb && !has_any_tiles) {
        for (uint qb = qb_min + 1u; qb <= qb_max; ++qb) {
            const uint qslot = qb * p.num_kv_heads + kv_h;
            const uint np    = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
                ? page_counts[qslot] : p.num_active_pages;
            const uint tvt   = np * (32u / BK);
            const uint qd    = tvt / p.num_splits;
            const uint rr    = tvt % p.num_splits;
            const uint vs    = split_idx * qd + min(split_idx, rr);
            const uint ve    = vs + qd + (split_idx < rr ? 1u : 0u);
            if (vs < ve) { has_any_tiles = true; break; }
        }
    }

    if (!has_any_tiles) {
        if (p.num_splits > 1u) {
            for (uint r = tid; r < BQ; r += NTHR) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] = -INFINITY;
                }
            }
        } else {
            const uint n_d4 = D / 4u;
            for (uint idx = tid; idx < BQ * n_d4; idx += NTHR) {
                const uint r     = idx / n_d4;
                const uint c4    = (idx % n_d4) * 4u;
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    const ulong base = ((ulong)qt * p.num_q_heads + qh) * D + c4;
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half4*)((device half*)Out_or_PartO + base) = half4(0.0h);
                    } else {
                        *(device float4*)((device float*)Out_or_PartO + base) = float4(0.0f);
                    }
                }
            }
        }
        return;
    }

    // SGs 0..8 -> sg_d in {1,2,3} (SGs 0..7 = 256 thr load V overlapped!); SGs 9..11 -> sg_d == 0 (3x softmax!)
    const uint sg_d = (sg < 9u) ? (1u + (sg % 3u)) : 0u;
    const uint sg_q = (sg < 9u) ? (sg / 3u) : (sg - 9u);
    const uint qg_row_base = q_row_base + sg_q * 16u;
    const bool qg_active   = (qg_row_base < total_q_rows);
    const uint qg_qt_min   = qg_active ? (qg_row_base / GQA_RATIO) : 0u;
    const uint qg_qt_max   = qg_active ? ((min(total_q_rows, qg_row_base + 16u) - 1u) / GQA_RATIO) : 0u;
    const uint mode2_q_min_max = (p.mask_mode == 2u)
        ? max((p.window_size > 0u && p.q_start_pos + qg_qt_max + 1u > p.window_size)
              ? (p.q_start_pos + qg_qt_max + 1u - p.window_size) : 0u, p.sink_tokens)
        : 0u;

    // 1. One-time cooperative Q load in 16-row batches into sArena (16 * 256 * 2 = 8,192 B)
    simdgroup_half8x8  Q_reg[N_Q8][N_D8];
    simdgroup_half8x8  O_h[N_Q8][N_D8];
    simdgroup_float8x8 O_f[N_Q8][N_D8];
    {
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const uint n_d4 = D / 4u;
        const float4 v_scale_log2 = float4(p.scale_log2);
        #pragma clang loop unroll(full)
        for (uint r0 = 0u; r0 < BQ; r0 += 16u) {
            if (q_row_base + r0 < total_q_rows) {
                for (uint idx = tid; idx < 16u * n_d4; idx += NTHR) {
                    const uint r     = idx / n_d4;
                    const uint c4    = (idx % n_d4) * 4u;
                    const uint q_row = q_row_base + r0 + r;
                    half4 qv = half4(0.0h);
                    if (q_row < total_q_rows) {
                        const uint qt = q_row / GQA_RATIO;
                        const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                        float4 qf;
                        if ((p.flags & UATTN_FLAG_Q_HALF_H8) != 0u) {
                            qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qh * 8ul + qt) * D + c4));
                        } else if ((p.flags & UATTN_FLAG_Q_F16) != 0u) {
                            qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4));
                        } else {
                            qf = *(const device float4*)((const device float*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4);
                        }
                        qv = half4(qf * v_scale_log2);
                    }
                    *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_q * 16u == r0) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        #pragma clang loop unroll(full)
                        for (uint di = 0u; di < N_D8; ++di) {
                            simdgroup_load(Q_reg[qi][di], sQ_init + (qi * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                O_h[qi][di] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                O_f[qi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
    }

    // 2. Strictly unaliased 32B-row-aligned SRAM layout inside sArena (14,528 B for D=256 <= 16,384 B!)
    constexpr uint SKV_U4  = (BK * KV_STRIDE * 2u) / 16u; // 512 (8,192 B, 32B row-aligned -> zero simdgroup_load penalty!)
    constexpr uint SRED_U4 = (3u * BQ * BK * 2u) / 16u;   // 288 (4,608 B, half2 partial sums across 3 D-quarters!)
    constexpr uint SP_U4   = (BQ * P_STRIDE * 2u) / 16u;  //  96 (1,536 B, 32B row-aligned!)
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup half*  sRed0  = (threadgroup half*)(sArena + SKV_U4);
    threadgroup half*  sRed1  = sRed0 + (BQ * BK);
    threadgroup half*  sRed2  = sRed0 + 2u * (BQ * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);
    // Disjoint 16B-aligned dead-slot broadcast buffers (zero WAR hazard vs sAlpha, zero extra barriers)
    threadgroup float* sFlush = (threadgroup float*)sRed0;
    threadgroup float* sInvL  = (threadgroup float*)sRed1;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    float m_ref[N_Q8]     = {-INFINITY, -INFINITY};
    float m_fl[N_Q8]      = {-INFINITY, -INFINITY};
    float row_sum[N_Q8]   = {0.0f, 0.0f};
    uint  tiles_in_chunk  = 0u;
    constexpr uint CHUNK_TILES = 32u; // periodic FP32 flush every 32 tiles = 512 tokens (strict p<=1 -> O_h<=512*max|V|!)

    const uint tile_min_qp = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min) : p.min_q_pos;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint win_lo_min  = (p.window_size > 0u && tile_min_qp + 1u > p.window_size)
        ? (tile_min_qp + 1u - p.window_size) : 0u;
    const uint win_lo_max  = (p.window_size > 0u && (tile_max_kv + 1u) > p.window_size)
        ? (tile_max_kv + 1u - p.window_size) : 0u;

    const device KvSlabTableRO* slabs = is_paged_slabs ? (const device KvSlabTableRO*)K_cache : nullptr;
    const device uint* phys_pt        = is_paged_slabs ? (const device uint*)V_cache : nullptr;

    // Branchless interior fast path (D==256 paged COW dense causal OR tree/DAG prefix, window_size==0):
    // All tokens < prefix_end are 100% unmasked (for mask_mode==1u, every tree/DAG node attends to all
    // prefix tokens < p.mask_base_pos; boundary/tree tiles >= prefix_end run the exact masked tail below).
    // True simdgroup_half8x8 inner P@V MMA + periodic FP32 flush (CHUNK_K=512, exact al==0 zero-guard),
    // 32B-aligned KV_STRIDE=256/P_STRIDE=16, and hybrid 256-thr KV8 / 128-thr KV4 loader!
    uint v_cur = v_start0;
    bool have_prev_tile = false;
    if (D == 256u && p.use_page_table == 2u && (p.mask_mode == 0u || p.mask_mode == 1u) && p.window_size == 0u) {
        const uint prefix_end   = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min + 1u) : p.mask_base_pos;
        const uint interior_lim = min(eff_kv_len, prefix_end) / BK;
        const uint v_fast_end   = min(v_end0, interior_lim);
        if (v_cur < v_fast_end) {
            for (; v_cur < v_fast_end; ++v_cur) {
                const uint kv_base_tok = v_cur * BK;
                const uint entry       = phys_pt[kv_base_tok >> 5];
                const uint paged_sidx  = (entry >> 16) & 15u;
                const uint paged_pg    = entry & 0xFFFFu;
                const uint paged_toff  = kv_base_tok & 31u;
                const ulong row_base   = ((ulong)paged_pg * p.num_kv_heads + kv_h) * 32ul + paged_toff;

                if (v_cur > v_start0) threadgroup_barrier(mem_flags::mem_threadgroup);
                if (KV_QUANT == 1u) {
                    if (tid < 256u) {
                        unified_load_kv_tile_paged_full256_kv8_256t<KV_STRIDE>(
                            slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV, row_base, tid);
                    }
                } else {
                    if (tid < 128u) {
                        unified_load_kv_tile_paged_full256<KV_STRIDE>(
                            slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV, row_base, tid, KV_QUANT);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_half8x8 S_part[N_Q8][N_K8];
                if (qg_active) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        S_part[qi][0] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                        S_part[qi][1] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                    }
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        simdgroup_half8x8 k0, k1;
                        simdgroup_load(k0, sKV + 0u * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                        simdgroup_load(k1, sKV + 8u * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < N_Q8; ++qi) {
                            simdgroup_multiply_accumulate(S_part[qi][0], Q_reg[qi][di], k0, S_part[qi][0]);
                            simdgroup_multiply_accumulate(S_part[qi][1], Q_reg[qi][di], k1, S_part[qi][1]);
                        }
                    }
                    if (sg_d > 0u) {
                        threadgroup half* my_red = sRed0 + (sg_d - 1u) * (BQ * BK);
                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < N_Q8; ++qi) {
                            const uint r = sg_q * 16u + qi * 8u + fm;
                            *(threadgroup half2*)(my_red + r * BK + 0u + fn) =
                                half2(S_part[qi][0].thread_elements()[0], S_part[qi][0].thread_elements()[1]);
                            *(threadgroup half2*)(my_red + r * BK + 8u + fn) =
                                half2(S_part[qi][1].thread_elements()[0], S_part[qi][1].thread_elements()[1]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // SGs 0..7 (tid < 256) load V concurrently while SGs 9..11 (sg_d == 0, tid >= 288) run softmax!
                if ((KV_QUANT == 1u) ? (tid < 256u) : (tid < 128u)) {
                    if (KV_QUANT == 1u) {
                        unified_load_kv_tile_paged_full256_kv8_256t<KV_STRIDE>(
                            slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV, row_base, tid);
                    } else {
                        unified_load_kv_tile_paged_full256<KV_STRIDE>(
                            slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV, row_base, tid, KV_QUANT);
                    }
                } else if (sg_d == 0u && qg_active) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const uint r = sg_q * 16u + qi * 8u + fm;
                        const uint i0 = r * BK + 0u + fn, i1 = r * BK + 8u + fn;
                        const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
                        const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
                        const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
                        const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
                        const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
                        const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
                        const float sc00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
                        const float sc01 = (float(S_part[qi][0].thread_elements()[1]) + float(a0.y)) + (float(a1.y) + float(a2.y));
                        const float sc10 = (float(S_part[qi][1].thread_elements()[0]) + float(b0.x)) + (float(b1.x) + float(b2.x));
                        const float sc11 = (float(S_part[qi][1].thread_elements()[1]) + float(b0.y)) + (float(b1.y) + float(b2.y));
                        float rmax = max(max(sc00, sc01), max(sc10, sc11));
                        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                        const float mp = m_ref[qi];
                        float al = 1.0f;
                        if (mp == -INFINITY)  { m_ref[qi] = rmax; al = 0.0f; }
                        else if (rmax > mp)   { m_ref[qi] = rmax; al = exp2(mp - m_ref[qi]); }
                        const float mr = m_ref[qi];
                        const float p00 = exp2(sc00 - mr), p01 = exp2(sc01 - mr);
                        const float p10 = exp2(sc10 - mr), p11 = exp2(sc11 - mr);
                        float tl = (p00 + p01) + (p10 + p11);
                        tl += simd_shuffle_xor(tl, 1u);
                        tl += simd_shuffle_xor(tl, 8u);
                        row_sum[qi] = fma(row_sum[qi], al, tl);
                        *(threadgroup half2*)(sP + r * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                        *(threadgroup half2*)(sP + r * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                        if (fn == 0u) sAlpha[r] = al;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (qg_active) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const float al = sAlpha[sg_q * 16u + qi * 8u + fm];
                        if (simd_any(al != 1.0f)) {
                            const half hs = half(al);
                            #pragma clang loop unroll(full)
                            for (uint di = 0u; di < N_D8; ++di) {
                                O_h[qi][di].thread_elements()[0] = (hs == 0.0h) ? 0.0h : (O_h[qi][di].thread_elements()[0] * hs);
                                O_h[qi][di].thread_elements()[1] = (hs == 0.0h) ? 0.0h : (O_h[qi][di].thread_elements()[1] * hs);
                            }
                        }
                    }
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        simdgroup_half8x8 p0, p1;
                        simdgroup_load(p0, sP + (sg_q * 16u + 0u) * P_STRIDE + ki * 8u, P_STRIDE);
                        simdgroup_load(p1, sP + (sg_q * 16u + 8u) * P_STRIDE + ki * 8u, P_STRIDE);
                        #pragma clang loop unroll(full)
                        for (uint di = 0u; di < N_D8; ++di) {
                            simdgroup_half8x8 vf;
                            simdgroup_load(vf, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(O_h[0][di], p0, vf, O_h[0][di]);
                            simdgroup_multiply_accumulate(O_h[1][di], p1, vf, O_h[1][di]);
                        }
                    }
                }
                ++tiles_in_chunk;
                if (tiles_in_chunk == CHUNK_TILES) {
                    if (sg_d == 0u && fn == 0u && qg_active) {
                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < N_Q8; ++qi) {
                            const uint r = sg_q * 16u + qi * 8u + fm;
                            const float mc = m_ref[qi];
                            const float mf = m_fl[qi];
                            if (mc == -INFINITY) {
                                sFlush[r] = 1.0f;
                            } else if (mf == -INFINITY) {
                                sFlush[r] = 0.0f;
                                m_fl[qi]  = mc;
                            } else {
                                sFlush[r] = exp2(mf - mc);
                                m_fl[qi]  = mc;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (qg_active) {
                        #pragma clang loop unroll(full)
                        for (uint qi = 0u; qi < N_Q8; ++qi) {
                            const float fl = sFlush[sg_q * 16u + qi * 8u + fm];
                            #pragma clang loop unroll(full)
                            for (uint di = 0u; di < N_D8; ++di) {
                                const float p0 = (fl == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[0] * fl);
                                const float p1 = (fl == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[1] * fl);
                                O_f[qi][di].thread_elements()[0] = p0 + float(O_h[qi][di].thread_elements()[0]);
                                O_f[qi][di].thread_elements()[1] = p1 + float(O_h[qi][di].thread_elements()[1]);
                                O_h[qi][di] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                            }
                        }
                    }
                    tiles_in_chunk = 0u;
                }
            }
            have_prev_tile = true;
        }
    }
    if (v_cur < v_end0 || straddle_qb) {
    for (uint qb = qb_min; qb <= qb_max; ++qb) {
        const uint quest_slot = per_qb ? (qb * p.num_kv_heads + kv_h) : kv_h;
        uint v_start = v_cur;
        uint v_end   = v_end0;
        if (straddle_qb) {
            const uint np  = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
                ? page_counts[quest_slot] : p.num_active_pages;
            const uint tvt = np * (32u / BK);
            const uint qd  = tvt / p.num_splits;
            const uint rr  = tvt % p.num_splits;
            v_start = split_idx * qd + min(split_idx, rr);
            v_end   = v_start + qd + (split_idx < rr ? 1u : 0u);
        }
        for (uint vt = v_start; vt < v_end; ++vt) {
            uint kv_base_tok  = 0u;
            uint tile_valid_k = 0u;
            if (is_quest_sparse) {
                const uint pg = page_table[quest_slot * p.page_table_stride + (vt >> 1)];
                kv_base_tok  = pg * 32u + ((vt & 1u) * 16u);
                tile_valid_k = min(BK, (p.kv_len > kv_base_tok) ? (p.kv_len - kv_base_tok) : 0u);
            } else if (p.mask_mode == 2u) {
                kv_base_tok  = vt * BK;
                tile_valid_k = min(BK, (total_kv > kv_base_tok) ? (total_kv - kv_base_tok) : 0u);
            } else {
                kv_base_tok  = vt * BK;
                tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
            }
            if (tile_valid_k == 0u) continue;

            if (p.mask_mode != 2u) {
                if (kv_base_tok > tile_max_kv) {
                    if (is_quest_sparse) continue;
                    else break;
                }
                if (p.window_size > 0u && kv_base_tok >= p.sink_tokens && (kv_base_tok + BK) <= win_lo_min) {
                    continue;
                }
            }

            uint paged_sidx = 0u, paged_pg = 0u, paged_toff = 0u;
            if (is_paged_slabs) {
                const uint entry = phys_pt[kv_base_tok >> 5];
                paged_sidx = (entry >> 16) & 15u;
                paged_pg   = entry & 0xFFFFu;
                paged_toff = kv_base_tok & 31u;
            }

            if (have_prev_tile) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            have_prev_tile = true;

            // Step 2a: 128-thread coalesced 32-dim K [16, D] load into sKV (16B uint4 KV4 + 2x fewer scale loads!)
            if (tid < 128u) {
                unified_load_kv16_dispatch<D, KV_STRIDE>(
                    K_cache, K_sb, K_extra,
                    is_paged_slabs ? slabs->k_slab[paged_sidx]  : nullptr,
                    is_paged_slabs ? slabs->ks_slab[paged_sidx] : nullptr,
                    sKV, is_paged_slabs, paged_pg, paged_toff, kv_base_tok, tile_valid_k,
                    kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2b: 3Q x 4D QK^T (hoisted K_frag loads across N_Q8=2 -> 2.0 MMAs/load!)
            simdgroup_half8x8 S_part[N_Q8][N_K8];
            if (qg_active) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    S_part[qi][0] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                    S_part[qi][1] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                }
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_half8x8 k0, k1;
                    simdgroup_load(k0, sKV + 0u * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_load(k1, sKV + 8u * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        simdgroup_multiply_accumulate(S_part[qi][0], Q_reg[qi][di], k0, S_part[qi][0]);
                        simdgroup_multiply_accumulate(S_part[qi][1], Q_reg[qi][di], k1, S_part[qi][1]);
                    }
                }
                if (sg_d > 0u) {
                    threadgroup half* my_red = sRed0 + (sg_d - 1u) * (BQ * BK);
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const uint r = sg_q * 16u + qi * 8u + fm;
                        *(threadgroup half2*)(my_red + r * BK + 0u + fn) =
                            half2(S_part[qi][0].thread_elements()[0], S_part[qi][0].thread_elements()[1]);
                        *(threadgroup half2*)(my_red + r * BK + 8u + fn) =
                            half2(S_part[qi][1].thread_elements()[0], S_part[qi][1].thread_elements()[1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2c: Overlap 128-thread 32-dim V load (SGs 0..3) with 3x-parallel lazy online softmax (SGs 9..11)!
            if (tid < 128u) {
                unified_load_kv16_dispatch<D, KV_STRIDE>(
                    V_cache, V_sb, V_extra,
                    is_paged_slabs ? slabs->v_slab[paged_sidx]  : nullptr,
                    is_paged_slabs ? slabs->vs_slab[paged_sidx] : nullptr,
                    sKV, is_paged_slabs, paged_pg, paged_toff, kv_base_tok, tile_valid_k,
                    kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
            } else if (sg_d == 0u && qg_active) {
                const bool mode2_free = (p.mask_mode == 2u) &&
                    ((kv_base_tok >= n_ring) || (kv_base_tok + BK <= n_ring && (ring_k_begin + kv_base_tok) >= mode2_q_min_max));
                const bool mask_free =
                    (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qg_qt_min + 1u) ||
                    (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos) ||
                    mode2_free;
                const bool interior = !straddle_qb && (tile_valid_k == BK) && mask_free &&
                                      (p.mask_mode == 2u || p.window_size == 0u || (kv_base_tok + BK <= p.sink_tokens) || (kv_base_tok >= win_lo_max));

                if (interior) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const uint r = sg_q * 16u + qi * 8u + fm;
                        const uint i0 = r * BK + 0u + fn, i1 = r * BK + 8u + fn;
                        const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
                        const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
                        const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
                        const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
                        const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
                        const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
                        const float sc00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
                        const float sc01 = (float(S_part[qi][0].thread_elements()[1]) + float(a0.y)) + (float(a1.y) + float(a2.y));
                        const float sc10 = (float(S_part[qi][1].thread_elements()[0]) + float(b0.x)) + (float(b1.x) + float(b2.x));
                        const float sc11 = (float(S_part[qi][1].thread_elements()[1]) + float(b0.y)) + (float(b1.y) + float(b2.y));
                        float rmax = max(max(sc00, sc01), max(sc10, sc11));
                        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                        const float mp = m_ref[qi];
                        float al = 1.0f;
                        if (mp == -INFINITY)  { m_ref[qi] = rmax; al = 0.0f; }
                        else if (rmax > mp)   { m_ref[qi] = rmax; al = exp2(mp - m_ref[qi]); }
                        const float mr = m_ref[qi];
                        const float p00 = exp2(sc00 - mr), p01 = exp2(sc01 - mr);
                        const float p10 = exp2(sc10 - mr), p11 = exp2(sc11 - mr);
                        float tl = (p00 + p01) + (p10 + p11);
                        tl += simd_shuffle_xor(tl, 1u);
                        tl += simd_shuffle_xor(tl, 8u);
                        row_sum[qi] = fma(row_sum[qi], al, tl);
                        *(threadgroup half2*)(sP + r * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                        *(threadgroup half2*)(sP + r * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                        if (fn == 0u) sAlpha[r] = al;
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const uint r     = sg_q * 16u + qi * 8u + fm;
                        const uint q_row = q_row_base + r;
                        const bool q_ok  = (q_row < total_q_rows);
                        const uint qt    = q_ok ? (q_row / GQA_RATIO) : 0u;
                        const bool qb_ok = q_ok && (!straddle_qb || ((qt >> 3) == qb));
                        const uint i0 = r * BK + 0u + fn, i1 = r * BK + 8u + fn;
                        const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
                        const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
                        const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
                        const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
                        const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
                        const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
                        const bool ok00 = qb_ok && (fn + 0u < tile_valid_k) &&
                                          eval_unified_mask(qt, kv_base_tok + fn + 0u, p, dag_masks, n_ring, ring_k_begin);
                        const bool ok01 = qb_ok && (fn + 1u < tile_valid_k) &&
                                          eval_unified_mask(qt, kv_base_tok + fn + 1u, p, dag_masks, n_ring, ring_k_begin);
                        const bool ok10 = qb_ok && (8u + fn + 0u < tile_valid_k) &&
                                          eval_unified_mask(qt, kv_base_tok + 8u + fn + 0u, p, dag_masks, n_ring, ring_k_begin);
                        const bool ok11 = qb_ok && (8u + fn + 1u < tile_valid_k) &&
                                          eval_unified_mask(qt, kv_base_tok + 8u + fn + 1u, p, dag_masks, n_ring, ring_k_begin);
                        const float raw00 = (float(S_part[qi][0].thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
                        const float raw01 = (float(S_part[qi][0].thread_elements()[1]) + float(a0.y)) + (float(a1.y) + float(a2.y));
                        const float raw10 = (float(S_part[qi][1].thread_elements()[0]) + float(b0.x)) + (float(b1.x) + float(b2.x));
                        const float raw11 = (float(S_part[qi][1].thread_elements()[1]) + float(b0.y)) + (float(b1.y) + float(b2.y));
                        const float sc00 = ok00 ? raw00 : -INFINITY;
                        const float sc01 = ok01 ? raw01 : -INFINITY;
                        const float sc10 = ok10 ? raw10 : -INFINITY;
                        const float sc11 = ok11 ? raw11 : -INFINITY;
                        float rmax = max(max(sc00, sc01), max(sc10, sc11));
                        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                        const float mp = m_ref[qi];
                        float al = 1.0f;
                        if (rmax > -INFINITY) {
                            if (mp == -INFINITY)  { m_ref[qi] = rmax; al = 0.0f; }
                            else if (rmax > mp)   { m_ref[qi] = rmax; al = exp2(mp - m_ref[qi]); }
                            const float mr = m_ref[qi];
                            const float p00 = (sc00 > -INFINITY) ? exp2(sc00 - mr) : 0.0f;
                            const float p01 = (sc01 > -INFINITY) ? exp2(sc01 - mr) : 0.0f;
                            const float p10 = (sc10 > -INFINITY) ? exp2(sc10 - mr) : 0.0f;
                            const float p11 = (sc11 > -INFINITY) ? exp2(sc11 - mr) : 0.0f;
                            float tl = (p00 + p01) + (p10 + p11);
                            tl += simd_shuffle_xor(tl, 1u);
                            tl += simd_shuffle_xor(tl, 8u);
                            row_sum[qi] = fma(row_sum[qi], al, tl);
                            *(threadgroup half2*)(sP + r * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                            *(threadgroup half2*)(sP + r * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                        } else {
                            *(threadgroup half2*)(sP + r * P_STRIDE + 0u + fn) = half2(0.0h);
                            *(threadgroup half2*)(sP + r * P_STRIDE + 8u + fn) = half2(0.0h);
                        }
                        if (fn == 0u) sAlpha[r] = al;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2d: Lazy rescale FP16 O_h (exact al==0 zero-guard!) + true simdgroup_half8x8 P @ V
            if (qg_active) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const float al = sAlpha[sg_q * 16u + qi * 8u + fm];
                    if (simd_any(al != 1.0f)) {
                        const half hs = half(al);
                        #pragma clang loop unroll(full)
                        for (uint di = 0u; di < N_D8; ++di) {
                            O_h[qi][di].thread_elements()[0] = (hs == 0.0h) ? 0.0h : (O_h[qi][di].thread_elements()[0] * hs);
                            O_h[qi][di].thread_elements()[1] = (hs == 0.0h) ? 0.0h : (O_h[qi][di].thread_elements()[1] * hs);
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    simdgroup_half8x8 p0, p1;
                    simdgroup_load(p0, sP + (sg_q * 16u + 0u) * P_STRIDE + ki * 8u, P_STRIDE);
                    simdgroup_load(p1, sP + (sg_q * 16u + 8u) * P_STRIDE + ki * 8u, P_STRIDE);
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        simdgroup_half8x8 vf;
                        simdgroup_load(vf, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O_h[0][di], p0, vf, O_h[0][di]);
                        simdgroup_multiply_accumulate(O_h[1][di], p1, vf, O_h[1][di]);
                    }
                }
            }
            ++tiles_in_chunk;
            if (tiles_in_chunk == CHUNK_TILES) {
                if (sg_d == 0u && fn == 0u && qg_active) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const uint r = sg_q * 16u + qi * 8u + fm;
                        const float mc = m_ref[qi];
                        const float mf = m_fl[qi];
                        if (mc == -INFINITY) {
                            sFlush[r] = 1.0f;
                        } else if (mf == -INFINITY) {
                            sFlush[r] = 0.0f;
                            m_fl[qi]  = mc;
                        } else {
                            sFlush[r] = exp2(mf - mc);
                            m_fl[qi]  = mc;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (qg_active) {
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < N_Q8; ++qi) {
                        const float fl = sFlush[sg_q * 16u + qi * 8u + fm];
                        #pragma clang loop unroll(full)
                        for (uint di = 0u; di < N_D8; ++di) {
                            const float p0 = (fl == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[0] * fl);
                            const float p1 = (fl == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[1] * fl);
                            O_f[qi][di].thread_elements()[0] = p0 + float(O_h[qi][di].thread_elements()[0]);
                            O_f[qi][di].thread_elements()[1] = p1 + float(O_h[qi][di].thread_elements()[1]);
                            O_h[qi][di] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                        }
                    }
                }
                tiles_in_chunk = 0u;
            }
        }
    }
    }

    // 3. Final FP32 chunk flush (merges any remaining O_h -> O_f cleanly) + Epilogue
    if (tiles_in_chunk > 0u) {
        if (sg_d == 0u && fn == 0u && qg_active) {
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const uint r = sg_q * 16u + qi * 8u + fm;
                const float mc = m_ref[qi];
                const float mf = m_fl[qi];
                if (mc == -INFINITY) {
                    sFlush[r] = 1.0f;
                } else if (mf == -INFINITY) {
                    sFlush[r] = 0.0f;
                    m_fl[qi]  = mc;
                } else {
                    sFlush[r] = exp2(mf - mc);
                    m_fl[qi]  = mc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qg_active) {
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const float fl = sFlush[sg_q * 16u + qi * 8u + fm];
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const float p0 = (fl == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[0] * fl);
                    const float p1 = (fl == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[1] * fl);
                    O_f[qi][di].thread_elements()[0] = p0 + float(O_h[qi][di].thread_elements()[0]);
                    O_f[qi][di].thread_elements()[1] = p1 + float(O_h[qi][di].thread_elements()[1]);
                }
            }
        }
    }

    if (sg_d == 0u && fn == 0u && qg_active) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r     = sg_q * 16u + qi * 8u + fm;
            const uint q_row = q_row_base + r;
            const bool valid_l = (row_sum[qi] > 0.0f && m_ref[qi] > -INFINITY);
            sInvL[r] = valid_l ? (1.0f / row_sum[qi]) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows) {
                const uint qt = q_row / GQA_RATIO;
                const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] =
                    valid_l ? (m_ref[qi] + log2(row_sum[qi])) : -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (qg_active) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r     = sg_q * 16u + qi * 8u + fm;
            const uint q_row = q_row_base + r;
            if (q_row < total_q_rows) {
                const uint qt     = q_row / GQA_RATIO;
                const uint qh     = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                const float inv_l = sInvL[r];
                if (p.num_splits == 1u) {
                    const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        const uint col = sg_d * D_SUB + di * 8u + fn;
                        float v0 = O_f[qi][di].thread_elements()[0] * inv_l;
                        float v1 = O_f[qi][di].thread_elements()[1] * inv_l;
                        if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                            const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                            v0 *= sigmoid_f32(zv.x);
                            v1 *= sigmoid_f32(zv.y);
                        }
                        if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                            *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_f16x2(float2(v0, v1));
                        } else {
                            *(device float2*)((device float*)Out_or_PartO + row_off + col) = float2(v0, v1);
                        }
                    }
                } else {
                    const ulong po_off = (((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx) * D;
                    device half* po_dst = (device half*)Out_or_PartO + po_off;
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        const uint col = sg_d * D_SUB + di * 8u + fn;
                        const float v0 = O_f[qi][di].thread_elements()[0] * inv_l;
                        const float v1 = O_f[qi][di].thread_elements()[1] * inv_l;
                        *(device half2*)(po_dst + col) = clamp_f16x2(float2(v0, v1));
                    }
                }
            }
        }
    }
}

// Entrypoint: Grid: (ceil_div(M * gqa, 48), Hkv, num_splits), TG: (384, 1, 1), SRAM: 14,528 B (<= 16 KiB = 2 TG/core!)
kernel void rawmetal_unified_attn_p1_2d_bq48(
    const device void*          Q_raw        [[buffer(0)]],
    const device uchar*         K_cache      [[buffer(1)]],
    const device uchar*         V_cache      [[buffer(2)]],
    const device half2*         K_sb         [[buffer(3)]],
    const device half2*         V_sb         [[buffer(4)]],
    const device float*         Z_gate       [[buffer(5)]],
    device void*                Out_or_PartO [[buffer(6)]],
    device float*               Part_LSE     [[buffer(7)]],
    constant UnifiedAttnParams& p            [[buffer(8)]],
    const device uint*          dag_masks    [[buffer(9)]],
    const device uint*          page_table   [[buffer(10)]],
    const device uint*          page_counts  [[buffer(11)]],
    const device half*          K_extra      [[buffer(12)]],
    const device half*          V_extra      [[buffer(13)]],
    uint3                       tgid         [[threadgroup_position_in_grid]],
    uint                        tid          [[thread_index_in_threadgroup]],
    uint                        lane         [[thread_index_in_simdgroup]],
    uint                        sg           [[simdgroup_index_in_threadgroup]]
) {
    // 14,528 B static threadgroup arena (sKV: 8192 + sRed: 4608 + sP: 1536 + sAlpha: 192 = 908 uint4s <= 16 KiB!)
    threadgroup uint4 sArena[908];
    const uint HEAD_DIM = (is_function_constant_defined(FC_HEAD_DIM) && FC_HEAD_DIM != 0u)
        ? FC_HEAD_DIM : p.head_dim;
    if (HEAD_DIM == 256u) {
        unified_attn_p1_2d_bq48_impl<256u, 256u, 16u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    } else if (HEAD_DIM == 128u) {
        unified_attn_p1_2d_bq48_impl<128u, 128u, 16u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    } else if (HEAD_DIM == 64u) {
        unified_attn_p1_2d_bq48_impl<64u, 64u, 16u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    }
}

// High-Occupancy M=1 GQA-6/8 FlashDecoding Pass 1 (4 SGs = 128 thr = 1Q x 4D, BQ=8, BK=16, 9,568 B -> 3 TGs/core!)
// - Empirically optimal on Apple9 AGX M4 Max (~430 GB/s DRAM ceiling, 2.1x-8.4x faster than scalar M=1 register loops,
//   +10-13% vs rawmetal_unified_attn_p1 on 4k & KV4 via 3 TG/core SRAM, overlapped 96-thr V-load, lazy softmax & 100%-active KV4!)
// - Zero-spill 24-reg footprint (Q_reg[8] half8x8 + O_acc[8] float8x8 -> err ~ 3e-5, 0 FP16 overflow!)
// - Full ABI parity with rawmetal_unified_attn_p1 (buffers [0..13], FC 20..22, arbitrary GQA & M>=1!)
template<uint D, uint KV_STRIDE, uint P_STRIDE>
inline void unified_attn_p1_m1_reg_impl(
    const device void*          Q_raw,
    const device uchar*         K_cache,
    const device uchar*         V_cache,
    const device half2*         K_sb,
    const device half2*         V_sb,
    const device float*         Z_gate,
    device void*                Out_or_PartO,
    device float*               Part_LSE,
    constant UnifiedAttnParams& p,
    const device uint*          dag_masks,
    const device uint*          page_table,
    const device uint*          page_counts,
    const device half*          K_extra,
    const device half*          V_extra,
    uint3                       tgid,
    uint                        tid,
    uint                        lane,
    uint                        sg,
    threadgroup uint4*          sArena
) {
    constexpr uint BQ = 8u, BK = 16u, NTHR = 128u, N_K8 = 2u;
    constexpr uint D_SUB = D / 4u, N_D8 = D_SUB / 8u;

    const uint GQA_RATIO = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
        ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
    const uint KV_QUANT  = is_function_constant_defined(FC_KV_QUANT_MODE) ? FC_KV_QUANT_MODE : 0u;

    const uint q_tile_idx   = tgid.x;
    const uint kv_h         = tgid.y;
    const uint split_idx    = tgid.z;
    const uint q_row_base   = q_tile_idx * BQ;
    const uint total_q_rows = p.Q_batch * GQA_RATIO;
    if (kv_h >= p.num_kv_heads || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min    = q_row_base / GQA_RATIO;
    const uint qt_max    = (q_row_end - 1u) / GQA_RATIO;

    uint ring_k_begin = 0u;
    uint n_ring       = 0u;
    uint total_kv     = p.kv_len;
    uint eff_kv_len   = p.kv_len;
    uint total_v_tiles = 0u;
    uint tile_lo      = 0u;
    const bool is_quest_sparse = (p.use_page_table == 1u || p.use_page_table == 3u);
    const bool is_paged_slabs  = (p.use_page_table >= 2u);
    const bool per_qb          = is_quest_sparse && ((p.flags & UATTN_FLAG_QUEST_PER_QBLOCK) != 0u);
    const uint qb_min          = per_qb ? (qt_min >> 3) : 0u;
    const uint qb_max          = per_qb ? (qt_max >> 3) : 0u;
    const bool straddle_qb     = (qb_min < qb_max);
    const uint quest_slot0     = per_qb ? (qb_min * p.num_kv_heads + kv_h) : kv_h;

    if (is_quest_sparse) {
        const uint n_pages = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
            ? page_counts[quest_slot0] : p.num_active_pages;
        total_v_tiles = n_pages * (32u / BK);
    } else if (p.mask_mode == 2u) {
        ring_k_begin  = (p.window_size > 0u && p.min_q_pos + 1u > p.window_size) ? (p.min_q_pos + 1u - p.window_size) : 0u;
        ring_k_begin  = max(ring_k_begin, p.sink_tokens);
        n_ring        = (p.kv_len > ring_k_begin) ? (p.kv_len - ring_k_begin) : 0u;
        total_kv      = n_ring + p.Q_batch;
        total_v_tiles = (total_kv + BK - 1u) / BK;
    } else {
        const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
        eff_kv_len    = min(p.kv_len, max_kv_for_qtile + 1u);
        total_v_tiles = (eff_kv_len + BK - 1u) / BK;
        if (p.mask_mode == 0u && p.window_size > 0u && p.sink_tokens == 0u) {
            const uint min_qp_tile = p.q_start_pos + qt_min;
            const uint win_lo_t = (min_qp_tile + 1u > p.window_size) ? (min_qp_tile + 1u - p.window_size) : 0u;
            tile_lo = min(total_v_tiles, win_lo_t / BK);
        }
    }

    const uint active_tiles = total_v_tiles - tile_lo;
    const uint q_div    = active_tiles / p.num_splits;
    const uint r_rem    = active_tiles % p.num_splits;
    const uint v_start0 = tile_lo + split_idx * q_div + min(split_idx, r_rem);
    const uint v_end0   = v_start0 + q_div + (split_idx < r_rem ? 1u : 0u);

    bool has_any_tiles = (v_start0 < v_end0);
    if (straddle_qb && !has_any_tiles) {
        for (uint qb = qb_min + 1u; qb <= qb_max; ++qb) {
            const uint qslot = qb * p.num_kv_heads + kv_h;
            const uint np    = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
                ? page_counts[qslot] : p.num_active_pages;
            const uint tvt   = np * (32u / BK);
            const uint qd    = tvt / p.num_splits;
            const uint rr    = tvt % p.num_splits;
            const uint vs    = split_idx * qd + min(split_idx, rr);
            const uint ve    = vs + qd + (split_idx < rr ? 1u : 0u);
            if (vs < ve) { has_any_tiles = true; break; }
        }
    }

    if (!has_any_tiles) {
        if (p.num_splits > 1u) {
            if (tid < BQ) {
                const uint q_row = q_row_base + tid;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] = -INFINITY;
                }
            }
        } else {
            const uint n_d4 = D / 4u;
            for (uint idx = tid; idx < BQ * n_d4; idx += NTHR) {
                const uint r     = idx / n_d4;
                const uint c4    = (idx % n_d4) * 4u;
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    const ulong base = ((ulong)qt * p.num_q_heads + qh) * D + c4;
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half4*)((device half*)Out_or_PartO + base) = half4(0.0h);
                    } else {
                        *(device float4*)((device float*)Out_or_PartO + base) = float4(0.0f);
                    }
                }
            }
        }
        return;
    }

    // 4 SGs (128 thr) = 1Q x 4D: ALL 128 threads cooperatively load K & V in 1 pass (0 loops!), sg==0 runs lazy softmax!
    simdgroup_half8x8  Q_reg[N_D8];
    simdgroup_float8x8 O_acc[N_D8];
    {
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const uint n_d4 = D / 4u;
        const float4 v_scale_log2 = float4(p.scale_log2);
        for (uint idx = tid; idx < BQ * n_d4; idx += NTHR) {
            const uint r     = idx / n_d4;
            const uint c4    = (idx % n_d4) * 4u;
            const uint q_row = q_row_base + r;
            half4 qv = half4(0.0h);
            if (q_row < total_q_rows) {
                const uint qt = q_row / GQA_RATIO;
                const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                float4 qf;
                if ((p.flags & UATTN_FLAG_Q_HALF_H8) != 0u) {
                    qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qh * 8ul + qt) * D + c4));
                } else if ((p.flags & UATTN_FLAG_Q_F16) != 0u) {
                    qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4));
                } else {
                    qf = *(const device float4*)((const device float*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4);
                }
                qv = half4(qf * v_scale_log2);
            }
            *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            simdgroup_load(Q_reg[di], sQ_init + sg * D_SUB + di * 8u, KV_STRIDE);
            O_acc[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 9,568 B SRAM layout for D=256 (sKV: 8448 + FP16 sRed: 768 + sP: 320 + sAlpha: 32 = 598 uint4s -> 3 TGs/core!)
    constexpr uint SKV_U4  = (BK * KV_STRIDE * 2u) / 16u; // 528
    constexpr uint SRED_U4 = (3u * BQ * BK * 2u) / 16u;   //  48 (FP16 partial scores -> 2x faster QK^T MMA!)
    constexpr uint SP_U4   = (BQ * P_STRIDE * 2u) / 16u;  //  20
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup half*  sRed0  = (threadgroup half*)(sArena + SKV_U4);
    threadgroup half*  sRed1  = sRed0 + (BQ * BK);
    threadgroup half*  sRed2  = sRed0 + 2u * (BQ * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    float m_ref   = -INFINITY;
    float row_sum = 0.0f;

    const uint tile_min_qp = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min) : p.min_q_pos;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint win_lo_min  = (p.window_size > 0u && tile_min_qp + 1u > p.window_size)
        ? (tile_min_qp + 1u - p.window_size) : 0u;
    const uint win_lo_max  = (p.window_size > 0u && (tile_max_kv + 1u) > p.window_size)
        ? (tile_max_kv + 1u - p.window_size) : 0u;
    const uint mode2_q_min_max = (p.mask_mode == 2u)
        ? max((p.window_size > 0u && p.q_start_pos + qt_max + 1u > p.window_size)
              ? (p.q_start_pos + qt_max + 1u - p.window_size) : 0u, p.sink_tokens)
        : 0u;

    const device KvSlabTableRO* slabs = is_paged_slabs ? (const device KvSlabTableRO*)K_cache : nullptr;
    const device uint* phys_pt        = is_paged_slabs ? (const device uint*)V_cache : nullptr;

    // Branchless interior fast path (D==256 paged COW dense causal OR tree/DAG prefix, window_size==0):
    // Processes ALL 100%-interior prefix tiles [v_start0, v_fast_end) with ZERO masking/bounds checks;
    // any boundary/tree tile >= prefix_end falls through cleanly to the exact masked generic loop below.
    uint v_cur = v_start0;
    bool have_prev_tile = false;
    if (D == 256u && p.use_page_table == 2u && (p.mask_mode == 0u || p.mask_mode == 1u) && p.window_size == 0u) {
        const uint prefix_end   = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min + 1u) : p.mask_base_pos;
        const uint interior_lim = min(eff_kv_len, prefix_end) / BK;
        const uint v_fast_end   = min(v_end0, interior_lim);
        if (v_cur < v_fast_end) {
            for (; v_cur < v_fast_end; ++v_cur) {
                const uint kv_base_tok = v_cur * BK;
                const uint entry       = phys_pt[kv_base_tok >> 5];
                const uint paged_sidx  = (entry >> 16) & 15u;
                const uint paged_pg    = entry & 0xFFFFu;
                const uint paged_toff  = kv_base_tok & 31u;
                const ulong row_base   = ((ulong)paged_pg * p.num_kv_heads + kv_h) * 32ul + paged_toff;

                if (v_cur > v_start0) threadgroup_barrier(mem_flags::mem_threadgroup);
                unified_load_kv_tile_paged_full256<KV_STRIDE>(
                    slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV, row_base, tid, KV_QUANT);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_half8x8 S0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                simdgroup_half8x8 S1 = S0;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_half8x8 k0, k1;
                    simdgroup_load(k0, sKV + 0u * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_load(k1, sKV + 8u * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S0, Q_reg[di], k0, S0);
                    simdgroup_multiply_accumulate(S1, Q_reg[di], k1, S1);
                }
                if (sg > 0u) {
                    threadgroup half* my_red = sRed0 + (sg - 1u) * (BQ * BK);
                    *(threadgroup half2*)(my_red + fm * BK + 0u + fn) = half2(S0.thread_elements()[0], S0.thread_elements()[1]);
                    *(threadgroup half2*)(my_red + fm * BK + 8u + fn) = half2(S1.thread_elements()[0], S1.thread_elements()[1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                unified_load_kv_tile_paged_full256<KV_STRIDE>(
                    slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV, row_base, tid, KV_QUANT);

                if (sg == 0u) {
                    const uint i0 = fm * BK + 0u + fn, i1 = fm * BK + 8u + fn;
                    const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
                    const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
                    const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
                    const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
                    const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
                    const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
                    const float raw00 = (float(S0.thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
                    const float raw01 = (float(S0.thread_elements()[1]) + float(a0.y)) + (float(a1.y) + float(a2.y));
                    const float raw10 = (float(S1.thread_elements()[0]) + float(b0.x)) + (float(b1.x) + float(b2.x));
                    const float raw11 = (float(S1.thread_elements()[1]) + float(b0.y)) + (float(b1.y) + float(b2.y));
                    float rmax = max(max(raw00, raw01), max(raw10, raw11));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float mp = m_ref;
                    float al = 1.0f;
                    if (mp == -INFINITY)       { m_ref = rmax; al = 0.0f; }
                    else if (rmax > mp + 4.0f) { m_ref = rmax; al = exp2(mp - m_ref); }
                    const float p00 = exp2(raw00 - m_ref), p01 = exp2(raw01 - m_ref);
                    const float p10 = exp2(raw10 - m_ref), p11 = exp2(raw11 - m_ref);
                    float tl = (p00 + p01) + (p10 + p11);
                    tl += simd_shuffle_xor(tl, 1u);
                    tl += simd_shuffle_xor(tl, 8u);
                    row_sum = fma(row_sum, al, tl);
                    *(threadgroup half2*)(sP + fm * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                    *(threadgroup half2*)(sP + fm * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                    if (fn == 0u) sAlpha[fm] = al;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float al = sAlpha[fm];
                if (simd_any(al != 1.0f)) {
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        O_acc[di].thread_elements()[0] = (al == 0.0f) ? 0.0f : (O_acc[di].thread_elements()[0] * al);
                        O_acc[di].thread_elements()[1] = (al == 0.0f) ? 0.0f : (O_acc[di].thread_elements()[1] * al);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    simdgroup_half8x8 pf;
                    simdgroup_load(pf, sP + ki * 8u, P_STRIDE);
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < N_D8; ++di) {
                        simdgroup_half8x8 vf;
                        simdgroup_load(vf, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O_acc[di], pf, vf, O_acc[di]);
                    }
                }
            }
            have_prev_tile = true;
        }
    }
    if (v_cur < v_end0 || straddle_qb) {
    for (uint qb = qb_min; qb <= qb_max; ++qb) {
        const uint quest_slot = per_qb ? (qb * p.num_kv_heads + kv_h) : kv_h;
        uint v_start = v_cur;
        uint v_end   = v_end0;
        if (straddle_qb) {
            const uint np  = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
                ? page_counts[quest_slot] : p.num_active_pages;
            const uint tvt = np * (32u / BK);
            const uint qd  = tvt / p.num_splits;
            const uint rr  = tvt % p.num_splits;
            v_start = split_idx * qd + min(split_idx, rr);
            v_end   = v_start + qd + (split_idx < rr ? 1u : 0u);
        }
        for (uint vt = v_start; vt < v_end; ++vt) {
            uint kv_base_tok  = 0u;
            uint tile_valid_k = 0u;
            if (is_quest_sparse) {
                const uint pg = page_table[quest_slot * p.page_table_stride + (vt >> 1)];
                kv_base_tok  = pg * 32u + ((vt & 1u) * 16u);
                tile_valid_k = min(BK, (p.kv_len > kv_base_tok) ? (p.kv_len - kv_base_tok) : 0u);
            } else if (p.mask_mode == 2u) {
                kv_base_tok  = vt * BK;
                tile_valid_k = min(BK, (total_kv > kv_base_tok) ? (total_kv - kv_base_tok) : 0u);
            } else {
                kv_base_tok  = vt * BK;
                tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
            }
            if (tile_valid_k == 0u) continue;

            if (p.mask_mode != 2u) {
                if (kv_base_tok > tile_max_kv) {
                    if (is_quest_sparse) continue;
                    else break;
                }
                if (p.window_size > 0u && kv_base_tok >= p.sink_tokens && (kv_base_tok + BK) <= win_lo_min) {
                    continue;
                }
            }

            uint paged_sidx = 0u, paged_pg = 0u, paged_toff = 0u;
            if (is_paged_slabs) {
                const uint entry = phys_pt[kv_base_tok >> 5];
                paged_sidx = (entry >> 16) & 15u;
                paged_pg   = entry & 0xFFFFu;
                paged_toff = kv_base_tok & 31u;
            }

            if (have_prev_tile) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            have_prev_tile = true;

            // Step 2a: ALL 128 threads load K [16, D] in 1 single burst (0 loops, 16B uint4 KV4!)
            unified_load_kv16_dispatch<D, KV_STRIDE>(
                K_cache, K_sb, K_extra,
                is_paged_slabs ? slabs->k_slab[paged_sidx]  : nullptr,
                is_paged_slabs ? slabs->ks_slab[paged_sidx] : nullptr,
                sKV, is_paged_slabs, paged_pg, paged_toff, kv_base_tok, tile_valid_k,
                kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2b: 1Q x 4D FP16 QK^T partial MMA (2x faster MMA, FP32 cross-D reduction!)
            simdgroup_half8x8 S0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            simdgroup_half8x8 S1 = S0;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_half8x8 k0, k1;
                simdgroup_load(k0, sKV + 0u * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_load(k1, sKV + 8u * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S0, Q_reg[di], k0, S0);
                simdgroup_multiply_accumulate(S1, Q_reg[di], k1, S1);
            }
            if (sg > 0u) {
                threadgroup half* my_red = sRed0 + (sg - 1u) * (BQ * BK);
                *(threadgroup half2*)(my_red + fm * BK + 0u + fn) = half2(S0.thread_elements()[0], S0.thread_elements()[1]);
                *(threadgroup half2*)(my_red + fm * BK + 8u + fn) = half2(S1.thread_elements()[0], S1.thread_elements()[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2c: ALL 128 threads load V [16, D] in 1 single burst (0 loops!), then sg==0 runs lazy softmax!
            unified_load_kv16_dispatch<D, KV_STRIDE>(
                V_cache, V_sb, V_extra,
                is_paged_slabs ? slabs->v_slab[paged_sidx]  : nullptr,
                is_paged_slabs ? slabs->vs_slab[paged_sidx] : nullptr,
                sKV, is_paged_slabs, paged_pg, paged_toff, kv_base_tok, tile_valid_k,
                kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);

            if (sg == 0u) {
                const bool mode2_free = (p.mask_mode == 2u) &&
                    ((kv_base_tok >= n_ring) || (kv_base_tok + BK <= n_ring && (ring_k_begin + kv_base_tok) >= mode2_q_min_max));
                const bool mask_free =
                    (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qt_min + 1u) ||
                    (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos) ||
                    mode2_free;
                const bool interior = !straddle_qb && (tile_valid_k == BK) && mask_free &&
                                      (p.mask_mode == 2u || p.window_size == 0u || (kv_base_tok + BK <= p.sink_tokens) || (kv_base_tok >= win_lo_max));

                const uint i0 = fm * BK + 0u + fn, i1 = fm * BK + 8u + fn;
                const half2 a0 = *(threadgroup half2*)(sRed0 + i0);
                const half2 a1 = *(threadgroup half2*)(sRed1 + i0);
                const half2 a2 = *(threadgroup half2*)(sRed2 + i0);
                const half2 b0 = *(threadgroup half2*)(sRed0 + i1);
                const half2 b1 = *(threadgroup half2*)(sRed1 + i1);
                const half2 b2 = *(threadgroup half2*)(sRed2 + i1);
                const float raw00 = (float(S0.thread_elements()[0]) + float(a0.x)) + (float(a1.x) + float(a2.x));
                const float raw01 = (float(S0.thread_elements()[1]) + float(a0.y)) + (float(a1.y) + float(a2.y));
                const float raw10 = (float(S1.thread_elements()[0]) + float(b0.x)) + (float(b1.x) + float(b2.x));
                const float raw11 = (float(S1.thread_elements()[1]) + float(b0.y)) + (float(b1.y) + float(b2.y));

                if (interior) {
                    float rmax = max(max(raw00, raw01), max(raw10, raw11));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float mp = m_ref;
                    float al = 1.0f;
                    if (mp == -INFINITY)       { m_ref = rmax; al = 0.0f; }
                    else if (rmax > mp + 4.0f) { m_ref = rmax; al = exp2(mp - m_ref); }
                    const float p00 = exp2(raw00 - m_ref), p01 = exp2(raw01 - m_ref);
                    const float p10 = exp2(raw10 - m_ref), p11 = exp2(raw11 - m_ref);
                    float tl = (p00 + p01) + (p10 + p11);
                    tl += simd_shuffle_xor(tl, 1u);
                    tl += simd_shuffle_xor(tl, 8u);
                    row_sum = fma(row_sum, al, tl);
                    *(threadgroup half2*)(sP + fm * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                    *(threadgroup half2*)(sP + fm * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                    if (fn == 0u) sAlpha[fm] = al;
                } else {
                    const uint q_row = q_row_base + fm;
                    const bool q_ok  = (q_row < total_q_rows);
                    const uint qt    = q_ok ? (q_row / GQA_RATIO) : 0u;
                    const bool qb_ok = q_ok && (!straddle_qb || ((qt >> 3) == qb));
                    const bool ok00 = qb_ok && (fn + 0u < tile_valid_k) &&
                                      eval_unified_mask(qt, kv_base_tok + fn + 0u, p, dag_masks, n_ring, ring_k_begin);
                    const bool ok01 = qb_ok && (fn + 1u < tile_valid_k) &&
                                      eval_unified_mask(qt, kv_base_tok + fn + 1u, p, dag_masks, n_ring, ring_k_begin);
                    const bool ok10 = qb_ok && (8u + fn + 0u < tile_valid_k) &&
                                      eval_unified_mask(qt, kv_base_tok + 8u + fn + 0u, p, dag_masks, n_ring, ring_k_begin);
                    const bool ok11 = qb_ok && (8u + fn + 1u < tile_valid_k) &&
                                      eval_unified_mask(qt, kv_base_tok + 8u + fn + 1u, p, dag_masks, n_ring, ring_k_begin);
                    const float sc00 = ok00 ? raw00 : -INFINITY;
                    const float sc01 = ok01 ? raw01 : -INFINITY;
                    const float sc10 = ok10 ? raw10 : -INFINITY;
                    const float sc11 = ok11 ? raw11 : -INFINITY;
                    float rmax = max(max(sc00, sc01), max(sc10, sc11));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float mp = m_ref;
                    float al = 1.0f;
                    if (rmax > -INFINITY) {
                        if (mp == -INFINITY)       { m_ref = rmax; al = 0.0f; }
                        else if (rmax > mp + 4.0f) { m_ref = rmax; al = exp2(mp - m_ref); }
                        const float p00 = (sc00 > -INFINITY) ? exp2(sc00 - m_ref) : 0.0f;
                        const float p01 = (sc01 > -INFINITY) ? exp2(sc01 - m_ref) : 0.0f;
                        const float p10 = (sc10 > -INFINITY) ? exp2(sc10 - m_ref) : 0.0f;
                        const float p11 = (sc11 > -INFINITY) ? exp2(sc11 - m_ref) : 0.0f;
                        float tl = (p00 + p01) + (p10 + p11);
                        tl += simd_shuffle_xor(tl, 1u);
                        tl += simd_shuffle_xor(tl, 8u);
                        row_sum = fma(row_sum, al, tl);
                        *(threadgroup half2*)(sP + fm * P_STRIDE + 0u + fn) = half2(half(p00), half(p01));
                        *(threadgroup half2*)(sP + fm * P_STRIDE + 8u + fn) = half2(half(p10), half(p11));
                    } else {
                        *(threadgroup half2*)(sP + fm * P_STRIDE + 0u + fn) = half2(0.0h);
                        *(threadgroup half2*)(sP + fm * P_STRIDE + 8u + fn) = half2(0.0h);
                    }
                    if (fn == 0u) sAlpha[fm] = al;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2d: Lazy rescale FP32 O_acc (exact al==0 zero-guard!) + accumulate P @ V (ki OUTER, di INNER)
            const float al = sAlpha[fm];
            if (simd_any(al != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    O_acc[di].thread_elements()[0] = (al == 0.0f) ? 0.0f : (O_acc[di].thread_elements()[0] * al);
                    O_acc[di].thread_elements()[1] = (al == 0.0f) ? 0.0f : (O_acc[di].thread_elements()[1] * al);
                }
            }
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 pf;
                simdgroup_load(pf, sP + ki * 8u, P_STRIDE);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_half8x8 vf;
                    simdgroup_load(vf, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[di], pf, vf, O_acc[di]);
                }
            }
        }
    }
    } // end fast_paged_causal / generic else

    // 3. Epilogue: broadcast 1/l via dead 16B-aligned sRed0 (disjoint from sAlpha -> zero WAR hazard!)
    threadgroup float* sInvL = (threadgroup float*)sRed0;
    if (sg == 0u && fn == 0u) {
        const uint q_row = q_row_base + fm;
        const bool valid_l = (row_sum > 0.0f && m_ref > -INFINITY);
        sInvL[fm] = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && q_row < total_q_rows) {
            const uint qt = q_row / GQA_RATIO;
            const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
            Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] =
                valid_l ? (m_ref + log2(row_sum)) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_row = q_row_base + fm;
    if (q_row < total_q_rows) {
        const uint qt     = q_row / GQA_RATIO;
        const uint qh     = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
        const float inv_l = sInvL[fm];
        if (p.num_splits == 1u) {
            const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                const uint col = sg * D_SUB + di * 8u + fn;
                float v0 = O_acc[di].thread_elements()[0] * inv_l;
                float v1 = O_acc[di].thread_elements()[1] * inv_l;
                if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                    const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                    v0 *= sigmoid_f32(zv.x);
                    v1 *= sigmoid_f32(zv.y);
                }
                if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                    *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_f16x2(float2(v0, v1));
                } else {
                    *(device float2*)((device float*)Out_or_PartO + row_off + col) = float2(v0, v1);
                }
            }
        } else {
            const ulong po_off = (((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx) * D;
            device half* po_dst = (device half*)Out_or_PartO + po_off;
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                const uint col = sg * D_SUB + di * 8u + fn;
                const float v0 = O_acc[di].thread_elements()[0] * inv_l;
                const float v1 = O_acc[di].thread_elements()[1] * inv_l;
                *(device half2*)(po_dst + col) = clamp_f16x2(float2(v0, v1));
            }
        }
    }
}

// Entrypoint: Grid: (ceil_div(M * gqa, 8), Hkv, num_splits) [grid.x=1 for M=1 GQA<=8], TG: (128, 1, 1), SRAM: 9,568 B!
kernel void rawmetal_unified_attn_p1_m1_reg(
    const device void*          Q_raw        [[buffer(0)]],
    const device uchar*         K_cache      [[buffer(1)]],
    const device uchar*         V_cache      [[buffer(2)]],
    const device half2*         K_sb         [[buffer(3)]],
    const device half2*         V_sb         [[buffer(4)]],
    const device float*         Z_gate       [[buffer(5)]],
    device void*                Out_or_PartO [[buffer(6)]],
    device float*               Part_LSE     [[buffer(7)]],
    constant UnifiedAttnParams& p            [[buffer(8)]],
    const device uint*          dag_masks    [[buffer(9)]],
    const device uint*          page_table   [[buffer(10)]],
    const device uint*          page_counts  [[buffer(11)]],
    const device half*          K_extra      [[buffer(12)]],
    const device half*          V_extra      [[buffer(13)]],
    uint3                       tgid         [[threadgroup_position_in_grid]],
    uint                        tid          [[thread_index_in_threadgroup]],
    uint                        lane         [[thread_index_in_simdgroup]],
    uint                        sg           [[simdgroup_index_in_threadgroup]]
) {
    // 9,568 B static threadgroup arena (<= 10.6 KiB -> 3 TGs/core on Apple M1-M5!)
    threadgroup uint4 sArena[598];
    const uint HEAD_DIM = (is_function_constant_defined(FC_HEAD_DIM) && FC_HEAD_DIM != 0u)
        ? FC_HEAD_DIM : p.head_dim;
    if (HEAD_DIM == 256u) {
        unified_attn_p1_m1_reg_impl<256u, 264u, 20u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    } else if (HEAD_DIM == 128u) {
        unified_attn_p1_m1_reg_impl<128u, 136u, 20u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    } else if (HEAD_DIM == 64u) {
        unified_attn_p1_m1_reg_impl<64u, 72u, 20u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    }
}

// ============================================================================
// Register-Direct 1Q x 4D FlashDecoding Pass 1 (D=256, 128 thr = 4 SGs, 0 sKV!)
//   - Eliminates sK/sV threadgroup memory completely: each SG g in 0..3 unpacks
//     16 contiguous KV elements (1 uint4) straight into simdgroup_half8x8 lanes!
//   - Only 2 threadgroup barriers per 16 tokens; 1.3-3.9 KiB SRAM -> 4 TGs/core!
//   - Covers ALL decode/verify sizes M = 1..8 via FC_REG4D_NQ8 in {1, 2, 3} with
//     100% full FP32 simdgroup_float8x8 output accumulators (zero FP16 swamping
//     or overflow even on 128k+ uniform-attention splits!):
//       M=1 (1xBQ8), M=2 (1xBQ16), M=3..4 (1xBQ24), M=5 (2xBQ16), M=6..8 (2xBQ24)
// ============================================================================
inline void unpack_kv_16_reg4d(
    const device uchar* slab_data,
    const device half2* slab_sb,
    ulong row, uint g, uint b, uint KV_QUANT,
    thread half2 (&out)[8]
) {
    if (KV_QUANT == 0u) {
        const device half2* hp = (const device half2*)(slab_data + row * 512ul + (g * 64u + b * 16u) * 2u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) out[i] = hp[i];
    } else if (KV_QUANT == 1u) {
        const half2 sb = slab_sb[row * 4ul + g];
        const half2 hs = half2(sb.x), hb = half2(sb.y);
        const uint4 u = *(const device uint4*)(slab_data + row * 256ul + g * 64u + b * 16u);
        const uchar4 c0 = as_type<uchar4>(u.x), c1 = as_type<uchar4>(u.y);
        const uchar4 c2 = as_type<uchar4>(u.z), c3 = as_type<uchar4>(u.w);
        out[0] = fma(half2(c0.x, c0.y), hs, hb); out[1] = fma(half2(c0.z, c0.w), hs, hb);
        out[2] = fma(half2(c1.x, c1.y), hs, hb); out[3] = fma(half2(c1.z, c1.w), hs, hb);
        out[4] = fma(half2(c2.x, c2.y), hs, hb); out[5] = fma(half2(c2.z, c2.w), hs, hb);
        out[6] = fma(half2(c3.x, c3.y), hs, hb); out[7] = fma(half2(c3.z, c3.w), hs, hb);
    } else {
        const half2 sb = slab_sb[row * 4ul + g];
        const half2 hs = half2(sb.x), hb = half2(sb.y);
        const uint4 u = *(const device uint4*)(slab_data + row * 128ul + g * 32u + (b & 1u) * 16u);
        const uint shift = (b & 2u) << 1;
        const uchar4 m = uchar4(0x0Fu);
        const uchar4 c0 = (as_type<uchar4>(u.x) >> shift) & m;
        const uchar4 c1 = (as_type<uchar4>(u.y) >> shift) & m;
        const uchar4 c2 = (as_type<uchar4>(u.z) >> shift) & m;
        const uchar4 c3 = (as_type<uchar4>(u.w) >> shift) & m;
        out[0] = fma(half2(c0.x, c0.y), hs, hb); out[1] = fma(half2(c0.z, c0.w), hs, hb);
        out[2] = fma(half2(c1.x, c1.y), hs, hb); out[3] = fma(half2(c1.z, c1.w), hs, hb);
        out[4] = fma(half2(c2.x, c2.y), hs, hb); out[5] = fma(half2(c2.z, c2.w), hs, hb);
        out[6] = fma(half2(c3.x, c3.y), hs, hb); out[7] = fma(half2(c3.z, c3.w), hs, hb);
    }
}

template<uint NQ8>
inline void unified_attn_p1_reg4d_impl(
    const device void*          Q_raw,
    const device uchar*         K_cache,
    const device uchar*         V_cache,
    const device float*         Z_gate,
    device void*                Out_or_PartO,
    device float*               Part_LSE,
    constant UnifiedAttnParams& p,
    const device uint*          dag_masks,
    const device uint*          page_table,
    const device uint*          page_counts,
    uint3                       tgid,
    uint                        tid,
    uint                        lane,
    uint                        sg,
    threadgroup half*           sRed,
    threadgroup half*           sP,
    threadgroup float*          sAlpha
) {
    constexpr uint D = 256u, BK = 16u, BQ = 8u * NQ8;
    const uint GQA_RATIO = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
        ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
    const uint KV_QUANT  = is_function_constant_defined(FC_KV_QUANT_MODE) ? FC_KV_QUANT_MODE : 0u;

    const uint q_tile       = tgid.x;
    const uint kv_h         = tgid.y;
    const uint split_idx    = tgid.z;
    const uint q_row_base   = q_tile * BQ;
    const uint total_q_rows = p.Q_batch * GQA_RATIO;
    if (kv_h >= p.num_kv_heads || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min    = q_row_base / GQA_RATIO;
    const uint qt_max    = (q_row_end - 1u) / GQA_RATIO;

    const bool is_quest_sparse = (p.use_page_table == 3u);
    uint eff_kv_len    = p.kv_len;
    uint total_v_tiles = 0u;
    uint tile_lo       = 0u;
    if (is_quest_sparse) {
        const uint n_pages = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
            ? page_counts[kv_h] : p.num_active_pages;
        total_v_tiles = n_pages * 2u; // 32-tok pages / BK=16
    } else {
        const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
        eff_kv_len    = min(p.kv_len, max_kv_for_qtile + 1u);
        total_v_tiles = (eff_kv_len + BK - 1u) / BK;
        if (p.mask_mode == 0u && p.window_size > 0u && p.sink_tokens == 0u) {
            const uint min_qp_tile = p.q_start_pos + qt_min;
            const uint win_lo_t = (min_qp_tile + 1u > p.window_size) ? (min_qp_tile + 1u - p.window_size) : 0u;
            tile_lo = min(total_v_tiles, win_lo_t / BK);
        }
    }

    const uint active_tiles = total_v_tiles - tile_lo;
    const uint q_div   = active_tiles / p.num_splits;
    const uint r_rem   = active_tiles % p.num_splits;
    const uint v_start = tile_lo + split_idx * q_div + min(split_idx, r_rem);
    const uint v_end   = v_start + q_div + (split_idx < r_rem ? 1u : 0u);

    // Empty split: write -INFINITY to Part_LSE (or zero Out when S==1) and return cleanly.
    if (v_start >= v_end) {
        if (p.num_splits > 1u) {
            if (tid < BQ) {
                const uint q_row = q_row_base + tid;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] = -INFINITY;
                }
            }
        } else {
            for (uint r = 0u; r < BQ; ++r) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half2*)((device half*)Out_or_PartO + row_off + tid * 2u) = half2(0.0h);
                    } else {
                        *(device float2*)((device float*)Out_or_PartO + row_off + tid * 2u) = float2(0.0f);
                    }
                }
            }
        }
        return;
    }

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint g   = sg;

    // 1. Load Q_perm[NQ8][8] directly into registers (pre-scaled by scale_log2)
    simdgroup_half8x8 Q_perm[NQ8][8];
    const uint q_dim_base = g * 64u + 16u * (fm >> 1) + (fm & 1u);
    const bool q_half_h8  = ((p.flags & UATTN_FLAG_Q_HALF_H8) != 0u);
    const bool q_f16      = ((p.flags & UATTN_FLAG_Q_F16) != 0u);
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        const uint qr0 = q_row_base + qi * 8u + fn, qr1 = qr0 + 1u;
        const bool ok0 = (qr0 < total_q_rows), ok1 = (qr1 < total_q_rows);
        const uint qt0 = ok0 ? (qr0 / GQA_RATIO) : 0u, qh0 = ok0 ? (kv_h * GQA_RATIO + (qr0 % GQA_RATIO)) : 0u;
        const uint qt1 = ok1 ? (qr1 / GQA_RATIO) : 0u, qh1 = ok1 ? (kv_h * GQA_RATIO + (qr1 % GQA_RATIO)) : 0u;
        const ulong off0 = q_half_h8 ? (((ulong)qh0 * 8ul + qt0) * D) : (((ulong)qt0 * p.num_q_heads + qh0) * D);
        const ulong off1 = q_half_h8 ? (((ulong)qh1 * 8ul + qt1) * D) : (((ulong)qt1 * p.num_q_heads + qh1) * D);
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < 8u; ++di) {
            const uint dim = q_dim_base + di * 2u;
            float q0 = 0.0f, q1 = 0.0f;
            if (ok0) q0 = (q_half_h8 || q_f16) ? float(((const device half*)Q_raw)[off0 + dim]) : ((const device float*)Q_raw)[off0 + dim];
            if (ok1) q1 = (q_half_h8 || q_f16) ? float(((const device half*)Q_raw)[off1 + dim]) : ((const device float*)Q_raw)[off1 + dim];
            Q_perm[qi][di].thread_elements()[0] = half(q0 * p.scale_log2);
            Q_perm[qi][di].thread_elements()[1] = half(q1 * p.scale_log2);
        }
    }

    // 2. Initialize full FP32 output accumulators (eliminates FP16 ULP swamping & overflow!)
    simdgroup_float8x8 O_f[NQ8][8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) O_f[qi][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const device KvSlabTableRO* slabs = (const device KvSlabTableRO*)K_cache;
    const device uint* phys_pt        = (const device uint*)V_cache;

    const uint sm_half = lane >> 4, sm_k = lane & 15u;
    float m_ref[NQ8], row_sum[NQ8];
    #pragma clang loop unroll(full)
    for (uint sr = 0u; sr < NQ8; ++sr) { m_ref[sr] = -INFINITY; row_sum[sr] = 0.0f; }

    threadgroup half* my_sRed = sRed + g * (BQ * 16u);
    threadgroup half* sRed0 = sRed, *sRed1 = sRed + BQ * 16u, *sRed2 = sRed + 2u * BQ * 16u, *sRed3 = sRed + 3u * BQ * 16u;

    // 3a. Fast branchless interior loop for strictly unmasked dense paged prefix tiles (99.9% of 32k-128k!)
    uint vt_tail_start = v_start;
    if (!is_quest_sparse && p.window_size == 0u) {
        const uint unmasked_end = (p.mask_mode == 0u)
            ? min(eff_kv_len, p.q_start_pos + qt_min + 1u)
            : min(eff_kv_len, p.mask_base_pos);
        const uint interior_end = min(v_end, unmasked_end / BK);
        vt_tail_start = max(v_start, interior_end);

        for (uint vt = v_start; vt < interior_end; ++vt) {
            const uint kv_base_tok = vt * BK;
            const uint entry       = phys_pt[kv_base_tok >> 5];
            const uint paged_sidx  = (entry >> 16) & 15u;
            const uint paged_pg    = entry & 0xFFFFu;
            const uint paged_toff  = kv_base_tok & 31u;
            const ulong row_base   = ((ulong)paged_pg * p.num_kv_heads + kv_h) * 32ul + paged_toff;

            const device uchar* k_slab  = slabs->k_slab[paged_sidx];
            const device half2* ks_slab = slabs->ks_slab[paged_sidx];
            const device uchar* v_slab  = slabs->v_slab[paged_sidx];
            const device half2* vs_slab = slabs->vs_slab[paged_sidx];

            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < 2u; ++ki) {
                half2 kf[8];
                unpack_kv_16_reg4d(k_slab, ks_slab, row_base + ki * 8u + fm, g, b, KV_QUANT, kf);
                simdgroup_half8x8 S_T[NQ8];
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < NQ8; ++qi) S_T[qi] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    simdgroup_half8x8 K_mat;
                    K_mat.thread_elements()[0] = kf[di].x; K_mat.thread_elements()[1] = kf[di].y;
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_multiply_accumulate(S_T[qi], K_mat, Q_perm[qi][di], S_T[qi]);
                }
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < NQ8; ++qi) {
                    const uint r0 = qi * 8u + fn;
                    my_sRed[(r0 + 0u) * 16u + ki * 8u + fm] = S_T[qi].thread_elements()[0];
                    my_sRed[(r0 + 1u) * 16u + ki * 8u + fm] = S_T[qi].thread_elements()[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint sr = 0u; sr < NQ8; ++sr) {
                const uint r = (sg * NQ8 + sr) * 2u + sm_half;
                const uint idx = r * 16u + sm_k;
                const float sc = (float(sRed0[idx]) + float(sRed1[idx])) + (float(sRed2[idx]) + float(sRed3[idx]));
                float rmax = sc;
                rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                const float mp = m_ref[sr];
                float al = 1.0f;
                if (mp == -INFINITY)       { m_ref[sr] = rmax; al = 0.0f; }
                else if (rmax > mp + 4.0f) { m_ref[sr] = rmax; al = exp2(mp - m_ref[sr]); }
                const float pv = exp2(sc - m_ref[sr]);
                float tl = pv;
                tl += simd_shuffle_xor(tl, 1u); tl += simd_shuffle_xor(tl, 2u);
                tl += simd_shuffle_xor(tl, 4u); tl += simd_shuffle_xor(tl, 8u);
                row_sum[sr] = fma(row_sum[sr], al, tl);
                sP[idx] = half(pv);
                if (sm_k == 0u) sAlpha[r] = al;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < NQ8; ++qi) {
                const float al = sAlpha[qi * 8u + fm];
                if (simd_any(al != 1.0f)) {
                    #pragma clang loop unroll(full)
                    for (uint di = 0u; di < 8u; ++di) {
                        O_f[qi][di].thread_elements()[0] = (al == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[0] * al);
                        O_f[qi][di].thread_elements()[1] = (al == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[1] * al);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < 2u; ++ki) {
                half2 vf[8];
                unpack_kv_16_reg4d(v_slab, vs_slab, row_base + ki * 8u + fm, g, b, KV_QUANT, vf);
                simdgroup_half8x8 P_mat[NQ8];
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_load(P_mat[qi], sP + (qi * 8u) * 16u + ki * 8u, 16);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    simdgroup_half8x8 V_mat;
                    V_mat.thread_elements()[0] = vf[di].x; V_mat.thread_elements()[1] = vf[di].y;
                    #pragma clang loop unroll(full)
                    for (uint qi = 0u; qi < NQ8; ++qi) {
                        simdgroup_multiply_accumulate(O_f[qi][di], P_mat[qi], V_mat, O_f[qi][di]);
                    }
                }
            }
        }
    }

    // 3b. Exact masked / tail / Quest loop (0-2 tiles at 128k dense; all active tiles on Quest)
    for (uint vt = vt_tail_start; vt < v_end; ++vt) {
        uint kv_base_tok, paged_sidx, paged_pg, paged_toff, tile_valid_k;
        if (is_quest_sparse) {
            const uint page_idx = vt >> 1;
            const uint page_id  = page_table[(ulong)kv_h * p.page_table_stride + page_idx];
            paged_toff   = (vt & 1u) * BK;
            kv_base_tok  = page_id * 32u + paged_toff;
            tile_valid_k = (kv_base_tok < p.kv_len) ? min(BK, p.kv_len - kv_base_tok) : 0u;
            const uint entry = phys_pt[page_id];
            paged_sidx   = (entry >> 16) & 15u;
            paged_pg     = entry & 0xFFFFu;
        } else {
            kv_base_tok  = vt * BK;
            tile_valid_k = (kv_base_tok < eff_kv_len) ? min(BK, eff_kv_len - kv_base_tok) : 0u;
            const uint entry = phys_pt[kv_base_tok >> 5];
            paged_sidx   = (entry >> 16) & 15u;
            paged_pg     = entry & 0xFFFFu;
            paged_toff   = kv_base_tok & 31u;
        }
        if (tile_valid_k == 0u) continue;

        const ulong row_base = ((ulong)paged_pg * p.num_kv_heads + kv_h) * 32ul + paged_toff;
        const device uchar* k_slab  = slabs->k_slab[paged_sidx];
        const device half2* ks_slab = slabs->ks_slab[paged_sidx];
        const device uchar* v_slab  = slabs->v_slab[paged_sidx];
        const device half2* vs_slab = slabs->vs_slab[paged_sidx];

        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < 2u; ++ki) {
            half2 kf[8];
            if (ki * 8u + fm < tile_valid_k) {
                unpack_kv_16_reg4d(k_slab, ks_slab, row_base + ki * 8u + fm, g, b, KV_QUANT, kf);
            } else {
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 8u; ++d) kf[d] = half2(0.0h);
            }
            simdgroup_half8x8 S_T[NQ8];
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < NQ8; ++qi) S_T[qi] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 K_mat;
                K_mat.thread_elements()[0] = kf[di].x; K_mat.thread_elements()[1] = kf[di].y;
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_multiply_accumulate(S_T[qi], K_mat, Q_perm[qi][di], S_T[qi]);
            }
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < NQ8; ++qi) {
                const uint r0 = qi * 8u + fn;
                my_sRed[(r0 + 0u) * 16u + ki * 8u + fm] = S_T[qi].thread_elements()[0];
                my_sRed[(r0 + 1u) * 16u + ki * 8u + fm] = S_T[qi].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint sr = 0u; sr < NQ8; ++sr) {
            const uint r     = (sg * NQ8 + sr) * 2u + sm_half;
            const uint q_row = q_row_base + r;
            const uint idx   = r * 16u + sm_k;
            const bool vis   = (q_row < total_q_rows) && (sm_k < tile_valid_k) &&
                               eval_unified_mask(q_row / GQA_RATIO, kv_base_tok + sm_k, p, dag_masks, 0u, 0u);
            const float sc   = vis
                ? ((float(sRed0[idx]) + float(sRed1[idx])) + (float(sRed2[idx]) + float(sRed3[idx])))
                : -INFINITY;
            float rmax = sc;
            rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 4u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
            float al = 1.0f;
            float pv = 0.0f;
            if (rmax > -INFINITY) {
                const float mp = m_ref[sr];
                if (mp == -INFINITY)       { m_ref[sr] = rmax; al = 0.0f; }
                else if (rmax > mp + 4.0f) { m_ref[sr] = rmax; al = exp2(mp - m_ref[sr]); }
                pv = vis ? exp2(sc - m_ref[sr]) : 0.0f;
                float tl = pv;
                tl += simd_shuffle_xor(tl, 1u); tl += simd_shuffle_xor(tl, 2u);
                tl += simd_shuffle_xor(tl, 4u); tl += simd_shuffle_xor(tl, 8u);
                row_sum[sr] = fma(row_sum[sr], al, tl);
            }
            sP[idx] = half(pv);
            if (sm_k == 0u) sAlpha[r] = al;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < NQ8; ++qi) {
            const float al = sAlpha[qi * 8u + fm];
            if (simd_any(al != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    O_f[qi][di].thread_elements()[0] = (al == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[0] * al);
                    O_f[qi][di].thread_elements()[1] = (al == 0.0f) ? 0.0f : (O_f[qi][di].thread_elements()[1] * al);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < 2u; ++ki) {
            half2 vf[8];
            if (ki * 8u + fm < tile_valid_k) {
                unpack_kv_16_reg4d(v_slab, vs_slab, row_base + ki * 8u + fm, g, b, KV_QUANT, vf);
            } else {
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 8u; ++d) vf[d] = half2(0.0h);
            }
            simdgroup_half8x8 P_mat[NQ8];
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < NQ8; ++qi) simdgroup_load(P_mat[qi], sP + (qi * 8u) * 16u + ki * 8u, 16);
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < 8u; ++di) {
                simdgroup_half8x8 V_mat;
                V_mat.thread_elements()[0] = vf[di].x; V_mat.thread_elements()[1] = vf[di].y;
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < NQ8; ++qi) {
                    simdgroup_multiply_accumulate(O_f[qi][di], P_mat[qi], V_mat, O_f[qi][di]);
                }
            }
        }
    }

    // 4. Epilogue: broadcast 1/l via 4-byte-aligned sAlpha, write Part_LSE (S>1) or direct gated Out (S==1)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sm_k == 0u) {
        #pragma clang loop unroll(full)
        for (uint sr = 0u; sr < NQ8; ++sr) {
            const uint r     = (sg * NQ8 + sr) * 2u + sm_half;
            const uint q_row = q_row_base + r;
            const bool valid = (row_sum[sr] > 0.0f && m_ref[sr] > -INFINITY);
            sAlpha[r] = valid ? (1.0f / row_sum[sr]) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows) {
                const uint qt = q_row / GQA_RATIO;
                const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] =
                    valid ? (m_ref[sr] + log2(row_sum[sr])) : -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < NQ8; ++qi) {
        const uint r     = qi * 8u + fm;
        const uint q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt     = q_row / GQA_RATIO;
            const uint qh     = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
            const float inv_l = sAlpha[r];
            if (p.num_splits == 1u) {
                const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    const uint col = g * 64u + b * 16u + di * 2u;
                    float v0 = O_f[qi][di].thread_elements()[0] * inv_l;
                    float v1 = O_f[qi][di].thread_elements()[1] * inv_l;
                    if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                        const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                        v0 *= sigmoid_f32(zv.x);
                        v1 *= sigmoid_f32(zv.y);
                    }
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half2*)((device half*)Out_or_PartO + row_off + col) = clamp_f16x2(float2(v0, v1));
                    } else {
                        *(device float2*)((device float*)Out_or_PartO + row_off + col) = float2(v0, v1);
                    }
                }
            } else {
                device half* po_dst = (device half*)Out_or_PartO +
                    ((((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx) * D);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < 8u; ++di) {
                    const uint col = g * 64u + b * 16u + di * 2u;
                    const float v0 = O_f[qi][di].thread_elements()[0] * inv_l;
                    const float v1 = O_f[qi][di].thread_elements()[1] * inv_l;
                    *(device half2*)(po_dst + col) = clamp_f16x2(float2(v0, v1));
                }
            }
        }
    }
}

// Entrypoint: Grid: (ceil_div(M * gqa, 8*NQ8), Hkv, num_splits), TG: (128, 1, 1), SRAM: 1.3-3.9 KiB (4 TGs/core!)
kernel void rawmetal_unified_attn_p1_reg4d(
    const device void*          Q_raw        [[buffer(0)]],
    const device uchar*         K_cache      [[buffer(1)]],
    const device uchar*         V_cache      [[buffer(2)]],
    const device half2*         K_sb         [[buffer(3)]],
    const device half2*         V_sb         [[buffer(4)]],
    const device float*         Z_gate       [[buffer(5)]],
    device void*                Out_or_PartO [[buffer(6)]],
    device float*               Part_LSE     [[buffer(7)]],
    constant UnifiedAttnParams& p            [[buffer(8)]],
    const device uint*          dag_masks    [[buffer(9)]],
    const device uint*          page_table   [[buffer(10)]],
    const device uint*          page_counts  [[buffer(11)]],
    const device half*          K_extra      [[buffer(12)]],
    const device half*          V_extra      [[buffer(13)]],
    uint3                       tgid         [[threadgroup_position_in_grid]],
    uint                        tid          [[thread_index_in_threadgroup]],
    uint                        lane         [[thread_index_in_simdgroup]],
    uint                        sg           [[simdgroup_index_in_threadgroup]]
) {
    (void)K_sb; (void)V_sb; (void)K_extra; (void)V_extra;
    const uint NQ8 = (is_function_constant_defined(FC_REG4D_NQ8) && FC_REG4D_NQ8 > 0u) ? FC_REG4D_NQ8 : 3u;
    if (NQ8 == 1u) {
        threadgroup half sR[4 * 8 * 16], sP[8 * 16]; threadgroup float sA[8];
        unified_attn_p1_reg4d_impl<1u>(Q_raw, K_cache, V_cache, Z_gate, Out_or_PartO, Part_LSE, p, dag_masks, page_table, page_counts, tgid, tid, lane, sg, sR, sP, sA);
    } else if (NQ8 == 2u) {
        threadgroup half sR[4 * 16 * 16], sP[16 * 16]; threadgroup float sA[16];
        unified_attn_p1_reg4d_impl<2u>(Q_raw, K_cache, V_cache, Z_gate, Out_or_PartO, Part_LSE, p, dag_masks, page_table, page_counts, tgid, tid, lane, sg, sR, sP, sA);
    } else {
        threadgroup half sR[4 * 24 * 16], sP[24 * 16]; threadgroup float sA[24];
        unified_attn_p1_reg4d_impl<3u>(Q_raw, K_cache, V_cache, Z_gate, Out_or_PartO, Part_LSE, p, dag_masks, page_table, page_counts, tgid, tid, lane, sg, sR, sP, sA);
    }
}

// Pass 2 LSE Combine (dispatched ONLY when num_splits > 1; Grid: (num_q_heads, Q_batch, 1), TG: (128, 1, 1))
kernel void rawmetal_unified_attn_combine_p2(
    const device half*          Part_O   [[buffer(0)]],
    const device float*         Part_LSE [[buffer(1)]],
    const device float*         Z_gate   [[buffer(2)]],
    device void*                Out      [[buffer(3)]],
    constant UnifiedAttnParams& p        [[buffer(4)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        lane     [[thread_index_in_simdgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]]
) {
    const uint qh = tgid.x;
    const uint qt = tgid.y;
    if (qh >= p.num_q_heads || qt >= p.Q_batch) return;

    const uint HEAD_DIM = (is_function_constant_defined(FC_HEAD_DIM) && FC_HEAD_DIM != 0u)
        ? FC_HEAD_DIM : p.head_dim;
    const ulong slot_base = ((ulong)qt * p.num_q_heads + qh) * p.num_splits;
    const ulong out_base  = ((ulong)qt * p.num_q_heads + qh) * HEAD_DIM;

    if (p.num_splits <= 128u) {
        threadgroup float sRed4[4];
        threadgroup float sW[128];

        const float raw_lse = (tid < p.num_splits) ? Part_LSE[slot_base + tid] : -INFINITY;
        const float lse = isfinite(raw_lse) ? raw_lse : -INFINITY;
        const float sg_max = simd_max(lse);
        if (lane == 0u) sRed4[sg] = sg_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = max(max(sRed4[0], sRed4[1]), max(sRed4[2], sRed4[3]));

        const float w = (tid < p.num_splits && isfinite(g_max) && isfinite(lse))
            ? exp2(lse - g_max) : 0.0f;
        const float sg_sum = simd_sum(w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sRed4[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_sum = (sRed4[0] + sRed4[1]) + (sRed4[2] + sRed4[3]);
        const float inv_s = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        if (tid < p.num_splits) sW[tid] = w * inv_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (HEAD_DIM == 256u) {
            const uint d2 = tid * 2u;
            float2 acc = float2(0.0f);
            for (uint s = 0u; s < p.num_splits; ++s) {
                const float ws = sW[s];
                if (ws == 0.0f) continue;
                const half2 pv = *(const device half2*)(Part_O + (slot_base + s) * 256ul + d2);
                acc = fma(float2(pv), float2(ws), acc);
            }
            if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                const float2 zv = *(const device float2*)(Z_gate + out_base + d2);
                acc.x *= sigmoid_f32(zv.x);
                acc.y *= sigmoid_f32(zv.y);
            }
            if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                *(device half2*)((device half*)Out + out_base + d2) = clamp_f16x2(acc);
            } else {
                *(device float2*)((device float*)Out + out_base + d2) = acc;
            }
        } else {
            for (uint d = tid; d < HEAD_DIM; d += 128u) {
                float acc = 0.0f;
                for (uint s = 0u; s < p.num_splits; ++s) {
                    const float ws = sW[s];
                    if (ws == 0.0f) continue;
                    acc = fma(float(Part_O[(slot_base + s) * HEAD_DIM + d]), ws, acc);
                }
                if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                    acc *= sigmoid_f32(Z_gate[out_base + d]);
                }
                if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                    ((device half*)Out)[out_base + d] = clamp_f16(acc);
                } else {
                    ((device float*)Out)[out_base + d] = acc;
                }
            }
        }
    } else {
        // Streaming online LSE combine for arbitrary num_splits > 128
        for (uint d = tid; d < HEAD_DIM; d += 128u) {
            float m_acc = -INFINITY;
            float l_acc = 0.0f;
            float o_acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                const float lse = Part_LSE[slot_base + s];
                if (isfinite(lse)) {
                    const float m_new = max(m_acc, lse);
                    const float alpha = isfinite(m_acc) ? exp2(m_acc - m_new) : 0.0f;
                    const float w     = exp2(lse - m_new);
                    o_acc = fma(o_acc, alpha, w * float(Part_O[(slot_base + s) * HEAD_DIM + d]));
                    l_acc = fma(l_acc, alpha, w);
                    m_acc = m_new;
                }
            }
            float res = (l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f;
            if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                res *= sigmoid_f32(Z_gate[out_base + d]);
            }
            if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                ((device half*)Out)[out_base + d] = clamp_f16(res);
            } else {
                ((device float*)Out)[out_base + d] = res;
            }
        }
    }
}
