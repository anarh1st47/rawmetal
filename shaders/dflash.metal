#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "rawmetal_math.h"
using namespace metal;

constant bool FC_DF_APPLE7 [[function_constant(8)]]; // true on Apple7 (M1): KS=4 (128 thr) streaming-t AMX

inline bool df_is_apple7() {
    return is_function_constant_defined(FC_DF_APPLE7) && FC_DF_APPLE7;
}

// ============================================================================
// DFlash 2 Metal 3.0 Kernels (incoai/Qwen3.8-27B-DFlash2 & z-lab/dflash)
//   - Standard Qwen3 RMSNorm (NO +1.0! FP16 norm weights)
//   - GroupedDynamicCausalConv (group_size=16, kernel_size=2, prepare + finish)
//   - Context KV ring commit (k_norm + full-dim D=128 RoPE -> [Hkv, window, D])
//   - Draft QKV prep (q_norm/k_norm + full-dim D=128 RoPE, 8-row padded Q)
//   - Unified bidirectional sliding-window GQA-4 AMX attention (common.metal)
//   - Exact 2-pass Top-16 over FP32 lm_head logits (ABI-exact mi::LogitCand)
//   - Target hidden capture (FP32 -> FP16 [cap_M, num_targets * D])
//   - CandidateSelector hidden projection ([M, D] x [R, D]^T -> FP16 [M, R])
// ============================================================================

struct DFlashNormParams {
    uint  M;
    uint  D;
    float eps;
};

struct DFlashConvParams {
    uint M;          // block_size (8)
    uint D;          // hidden_size (5120)
    uint group_size; // conv_group_size (16)
    uint stage;      // 0 = prepare, 1 = finish
};

struct DFlashConvNormParams {
    uint  M;              // block_size (8)
    uint  D;              // hidden_size (5120)
    uint  group_size;     // conv_group_size (16)
    uint  stage;          // 1 = finish
    uint  norm_row_start; // 0 for layer internal norms (all M rows), 1 for final norm (P = M-1 rows)
    float eps;            // rms_eps (1e-6f)
};

struct DFlashSkNormParams {
    uint  M;
    uint  D;
    uint  sk;
    float eps;
};

struct DFlashSkConvNormParams {
    uint  M;              // block_size (8)
    uint  D;              // hidden_size (5120)
    uint  group_size;     // conv_group_size (16)
    uint  stage;          // 1 = finish
    uint  norm_row_start; // 0 for layer internal norms, 1 for final norm (P = M-1 rows)
    uint  sk;             // Split-K factor (2 or 8)
    float eps;            // rms_eps (1e-6f)
};

struct DFlashKvWriteParams {
    uint  M;           // rows to commit (prefill <=512, decode <=8)
    uint  Hkv;         // 8
    uint  D;           // 128
    uint  pos_start;   // sequence position of row 0
    uint  window;      // sliding_window (2048)
    float rope_theta;  // 10000000.0f
    float eps;         // 1e-6f
    int   rope_offset; // multimodal M-RoPE rope_delta_ (decouples ring slot from RoPE angle!)
};

struct DFlashQkvPrepParams {
    uint  M;           // block_size (<= 8)
    uint  Hq;          // 32
    uint  Hkv;         // 8
    uint  D;           // 128
    uint  pos_start;   // sequence position of anchor (row 0)
    float rope_theta;  // 10000000.0f
    float eps;         // 1e-6f
    int   rope_offset; // multimodal M-RoPE rope_delta_
};

struct DFlashTopKParams {
    uint M;          // proposal rows (7)
    uint V;          // vocab_size (248320)
    uint K;          // selector_top_k (16, max 32)
    uint num_chunks; // ceil_div(V, 2048) = 122
};

struct DFlashCaptureParams {
    uint M;           // rows to copy
    uint D;           // hidden_size (5120)
    uint num_targets; // 5
    uint slot_idx;    // 0..4
    uint src_row_off; // starting row offset in src (buf_hidden_)
    uint dst_row_off; // starting row offset in dst (buf_df_capture_)
};

struct DFlashHiddenProjParams {
    uint M; // proposal rows (7)
    uint R; // selector_rank (256)
    uint D; // hidden_size (5120)
};

// ABI-identical to mi::LogitCand in src/sampler.hpp
struct DFlashLogitCand {
    float val;
    uint  id;
};

// ABI-identical to mi::DraftDist in src/sampler.hpp (2080 bytes)
struct DFlashDraftDist {
    uint            count;
    uint            sampled_id;
    float           sampled_q;
    float           q_top1;
    uint            alt_id[3];
    uint            alt_count;
    DFlashLogitCand cands[256];
};

struct DFlashLmHeadQ4Params {
    uint M;           // proposal rows P (1..8, typically 7)
    uint N;           // V_eff (number of vocab rows to score, e.g. 32768..248320)
    uint K_in;        // hidden_size (5120, multiple of 64)
    uint use_row_map; // 0 = contiguous [0..N-1], 1 = row_map[0..N-1]
    uint vocab_size;  // full vocab_size clamp for OOB safety
    uint _pad;
};

struct DFlashTopKIndexedParams {
    uint M;           // proposal rows (7)
    uint V;           // V_eff (number of columns in logits[M, V])
    uint K;           // selector_top_k (16, max 32)
    uint num_chunks;  // ceil_div(V, 2048)
    uint use_row_map; // 0 = local index is token ID, 1 = remap via row_map[idx]
    uint vocab_size;  // full vocab_size clamp for OOB safety
};

struct DFlashLmHeadTopKParams {
    uint M;           // proposal rows P (1..8, typically 7)
    uint N;           // V_eff (number of vocab rows to score, e.g. 32768..248320)
    uint K_in;        // hidden_size (5120, multiple of 64)
    uint top_k;       // selector_top_k (16 or 32, max 32)
    uint num_tgs;     // active grid.x (unlimited via streaming topk16_p2!)
    uint use_row_map; // 0 = contiguous [0..N-1], 1 = row_map[0..N-1]
    uint vocab_size;  // full vocab_size clamp for OOB safety
    uint _pad;
};

struct DFlashKernelProjConvParams {
    uint M;          // block_size (1..8)
    uint D;          // hidden_size (5120, multiple of 64)
    uint group_size; // conv_group_size (16)
    uint G;          // D / group_size (320)
    uint aligned_q4; // bit 0: W 8B-aligned, S/B 2B-aligned
    uint _pad;
};

struct DFlashQkvFusedParams {
    uint M;            // 1..8
    uint K_in;         // hidden_size (5120, multiple of 64)
    uint N_q;          // 0 if KV-only, else Hq*D (4096)
    uint N_k;          // Hkv*D (1024)
    uint N_v;          // Hkv*D (1024)
    uint tiles_q;      // ceil_div(N_q, 32)
    uint tiles_k;      // ceil_div(N_k, 32)
    uint tiles_v;      // ceil_div(N_v, 32)
    uint aligned_mask; // bit 0: Q aligned, bit 1: K aligned, bit 2: V aligned
    uint _pad;
};

struct DFlashOProjConvParams {
    uint M;          // block_size (1..8)
    uint D;          // hidden_size (5120)
    uint K_in;       // o_proj in_dim = Hq * head_dim (4096, multiple of 64)
    uint group_size; // conv_group_size (16)
    uint stage;      // 1 (finish)
    uint num_tiles;  // ceil_div(D, 32) (160)
    uint aligned_q4; // bit 0: W 8B-aligned, S/B 2B-aligned
    uint _pad;
};

struct DFlashSkConvAddParams {
    uint M;          // block_size (1..8)
    uint D;          // hidden_size (5120)
    uint group_size; // conv_group_size (16)
    uint stage;      // 1 (finish)
    uint sk;         // Split-K factor (>= 1)
    uint num_tiles;  // ceil_div(D, 32) (160)
};

struct DFlashSkSqParams {
    uint M;          // rows (>= 1)
    uint D;          // hidden_size (5120)
    uint sk;         // Split-K factor (>= 1)
    uint num_tiles;  // ceil_div(D, 32) (160)
};

struct DFlashRmsNormApplyParams {
    uint  M;              // total rows in H / part_sq
    uint  D;              // hidden_size (5120)
    uint  num_tiles;      // ceil_div(D, 32) (160)
    uint  norm_row_start; // 0 for layer internal norms, 1 for final norm (P = M-1 rows)
    float eps;            // rms_eps (1e-6f)
    uint  _pad;
};

struct DFlashShortlistTopKParams {
    uint M;           // proposal rows P (1..8)
    uint stride;      // row stride in logits/cand_ids (e.g. 256, max 2048)
    uint K;           // selector_top_k (16, max 32)
    uint vocab_size;  // full vocab_size clamp for OOB safety
    uint has_cand_cnt; // 1 = clamp row count via cand_cnt[row], 0 = use full stride
    uint _pad;
};

struct DFlashSelectorParams {
    uint  P;                // proposal positions = block_size - 1 (7, max 32)
    uint  K;                // selector_top_k (16, max 256)
    uint  R;                // selector_rank (256)
    uint  V;                // vocab_size (248320)
    int   anchor_token;     // anchor token ID
    uint  flags;            // bit 0: sampled; bit 1: write_anchor_at_0; bit 2: write_draft_dists; bit 3: has_seen_mask; bit 4: has_fixed_mask
    float temperature;      // sampling temperature (<= 0 -> greedy)
    uint  top_k;            // sampling top_k (0 = disabled)
    float top_p;            // sampling top_p (1.0 = disabled)
    float repeat_penalty;   // <=0 or non-finite -> 1.0f
    float presence_penalty; // non-finite -> 0.0f
    uint  seen_mask_len;    // length of seen_mask buffer in bytes
    uint  seed_lo;          // low 32 bits of uint64_t seed
    uint  seed_hi;          // high 32 bits of uint64_t seed
    uint  fixed_mask;       // bitmask of clamped block positions b in [0..B-1]: bit (pos+1) clamps proposal pos
    uint  _pad_fixed;       // 4B pad
    int   fixed_tokens[32]; // clamped token IDs indexed by block position b = pos + 1 in [0..31]
};

struct DFlashInpaintIdsParams {
    uint B;                 // block_size (8, max 32)
    uint D;                 // hidden_size (5120; ignored by dflash_prepare_inpaint_ids)
    uint V;                 // vocab_size clamp
    int  anchor_token;      // block position 0 token ID
    int  mask_token_id;     // MASK token ID for unfixed positions
    uint fixed_mask;        // bit b in [0..B-1]: bit 0 always anchor; bit b>=1 clamps pos b to fixed_tokens[b]
    uint write_ids;         // 1 = also write resolved token IDs to out_ids[0..B-1]
    uint _pad0;
    int  fixed_tokens[32];  // clamped token IDs indexed by block position b in [0..31]
};

// Fast-math-immune IEEE-754 float classifiers + unaligned-safe safetensors loaders
inline bool df_is_finite_bits(float x) {
    return is_finite_f32(x);
}

inline bool df_is_nan_bits(float x) {
    return is_nan_f32(x);
}

inline float df_bf16_to_f32(ushort bits) {
    return bf16_to_f32(bits);
}

inline uint df_q4_load_u32(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    return as_type<uint>(uchar4(*(const device packed_uchar4*)p));
}

inline uint2 df_q4_load_u32x2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    return uint2(w0, w1);
}

inline ushort df_q4_load_u16(const device uchar* base, ulong elem_idx) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (elem_idx << 1))));
}

inline ushort2 df_load_bf16x2(const device uchar* base, ulong elem_idx) {
    const device uchar* p = base + (elem_idx << 1);
    return as_type<ushort2>(uchar4(*(const device packed_uchar4*)p));
}

inline float df_splitmix64_next_f32(thread ulong& state) {
    state += 0x9E3779B97F4A7C15ul;
    ulong z = state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31u);
    return float(uint(z >> 40u)) * (1.0f / 16777216.0f);
}

// Strict total order on candidates: valid > invalid (id != 0xFFFFFFFFu), higher val > lower val, smaller id > larger id.
// Fast-math safe: never relies on -INFINITY comparisons; uses id != 0xFFFFFFFFu as validity bit.
inline bool df_cand_better(float av, uint aid, float bv, uint bid) {
    const bool a_ok = (aid != 0xFFFFFFFFu);
    const bool b_ok = (bid != 0xFFFFFFFFu);
    if (a_ok != b_ok) return a_ok;
    if (!a_ok) return false;
    return (av > bv) || (av == bv && aid < bid);
}

inline void df_bitonic_cas(thread float& v, thread uint& id, uint lane, uint stride, bool want_best_at_low) {
    const float pv  = simd_shuffle_xor(v,  ushort(stride));
    const uint  pid = simd_shuffle_xor(id, ushort(stride));
    const bool is_low        = ((lane & stride) == 0u);
    const bool i_want_better = (is_low == want_best_at_low);
    const bool take_partner  = i_want_better ? df_cand_better(pv, pid, v, id)
                                             : df_cand_better(v, id, pv, pid);
    if (take_partner) {
        v  = pv;
        id = pid;
    }
}

// 10-stage branch-free warp bitonic sort for lanes 0..15 descending (when K <= 16 and lanes 16..31 are invalid).
inline void df_warp_bitonic_sort16_desc(thread float& v, thread uint& id, uint lane) {
    df_bitonic_cas(v, id, lane, 1u, (lane & 2u) == 0u);

    const bool dir4 = ((lane & 4u) == 0u);
    df_bitonic_cas(v, id, lane, 2u, dir4);
    df_bitonic_cas(v, id, lane, 1u, dir4);

    const bool dir8 = ((lane & 8u) == 0u);
    df_bitonic_cas(v, id, lane, 4u, dir8);
    df_bitonic_cas(v, id, lane, 2u, dir8);
    df_bitonic_cas(v, id, lane, 1u, dir8);

    const bool dir16 = ((lane & 16u) == 0u);
    df_bitonic_cas(v, id, lane, 8u, dir16);
    df_bitonic_cas(v, id, lane, 4u, dir16);
    df_bitonic_cas(v, id, lane, 2u, dir16);
    df_bitonic_cas(v, id, lane, 1u, dir16);
}

// 15-stage branch-free warp bitonic sort across all 32 lanes (descending or ascending).
inline void df_warp_bitonic_sort32(thread float& v, thread uint& id, uint lane, bool descending) {
    df_bitonic_cas(v, id, lane, 1u, descending ? ((lane & 2u) == 0u) : ((lane & 2u) != 0u));

    const bool dir4 = descending ? ((lane & 4u) == 0u) : ((lane & 4u) != 0u);
    df_bitonic_cas(v, id, lane, 2u, dir4);
    df_bitonic_cas(v, id, lane, 1u, dir4);

    const bool dir8 = descending ? ((lane & 8u) == 0u) : ((lane & 8u) != 0u);
    df_bitonic_cas(v, id, lane, 4u, dir8);
    df_bitonic_cas(v, id, lane, 2u, dir8);
    df_bitonic_cas(v, id, lane, 1u, dir8);

    const bool dir16 = descending ? ((lane & 16u) == 0u) : ((lane & 16u) != 0u);
    df_bitonic_cas(v, id, lane, 8u, dir16);
    df_bitonic_cas(v, id, lane, 4u, dir16);
    df_bitonic_cas(v, id, lane, 2u, dir16);
    df_bitonic_cas(v, id, lane, 1u, dir16);

    df_bitonic_cas(v, id, lane, 16u, descending);
    df_bitonic_cas(v, id, lane, 8u,  descending);
    df_bitonic_cas(v, id, lane, 4u,  descending);
    df_bitonic_cas(v, id, lane, 2u,  descending);
    df_bitonic_cas(v, id, lane, 1u,  descending);
}

// 5-stage descending bitonic merge of a 32-lane bitonic sequence.
inline void df_warp_bitonic_merge32_desc(thread float& v, thread uint& id, uint lane) {
    df_bitonic_cas(v, id, lane, 16u, true);
    df_bitonic_cas(v, id, lane, 8u,  true);
    df_bitonic_cas(v, id, lane, 4u,  true);
    df_bitonic_cas(v, id, lane, 2u,  true);
    df_bitonic_cas(v, id, lane, 1u,  true);
}

// ============================================================================
// 1. Standard Qwen3 RMSNorm (NO +1.0): float [M, D] * half [D] -> half [M, D]
//    Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_rmsnorm_f16(
    const device float*        X [[buffer(0)]],
    const device half*         W [[buffer(1)]],
    device half*               Y [[buffer(2)]],
    constant DFlashNormParams& p [[buffer(3)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;

    const device float* xr = X + (ulong)row * p.D;
    device half*        yr = Y + (ulong)row * p.D;

    // Fast register-cached path (D=5120 -> 5 float4s/thread, up to D=8192): eliminates 2nd DRAM read of X!
    if ((p.D & 3u) == 0u && p.D <= 8192u && tg_size == 256u) {
        const uint d4 = p.D >> 2;
        const device float4* xr4 = (const device float4*)xr;
        float4 xv[8];
        float sq = 0.0f;
        uint n_it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            const float4 v = xr4[i];
            xv[n_it] = v;
            sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
            ++n_it;
        }

        sq = simd_sum(sq);
        threadgroup float smem[32];
        const uint sg   = tid >> 5;
        const uint lane = tid & 31u;
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float tot = (lane < 8u) ? smem[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = smem[0];

        const device half4* w4  = (const device half4*)W;
        device half4*       yr4 = (device half4*)yr;
        uint it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            yr4[i] = half4(xv[it] * inv_rms * float4(w4[i]));
            ++it;
        }
        return;
    }

    float sq = 0.0f;
    if ((p.D & 3u) == 0u) {
        const uint d4 = p.D >> 2;
        const device float4* xr4 = (const device float4*)xr;
        for (uint i = tid; i < d4; i += tg_size) {
            float4 v = xr4[i];
            sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        }
    } else {
        for (uint i = tid; i < p.D; i += tg_size) {
            float v = xr[i];
            sq = fma(v, v, sq);
        }
    }

    sq = simd_sum(sq);
    threadgroup float smem[32];
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const uint nsg  = tg_size >> 5;
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float tot = (lane < nsg) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = smem[0];

    if ((p.D & 3u) == 0u) {
        const uint d4 = p.D >> 2;
        const device float4* xr4 = (const device float4*)xr;
        const device half4*  w4  = (const device half4*)W;
        device half4*        yr4 = (device half4*)yr;
        for (uint i = tid; i < d4; i += tg_size) {
            float4 v = xr4[i] * inv_rms * float4(w4[i]);
            yr4[i] = half4(v);
        }
    } else {
        for (uint i = tid; i < p.D; i += tg_size) {
            yr[i] = half(xr[i] * inv_rms * float(W[i]));
        }
    }
}

// ============================================================================
// 1b. Fused Split-K Reduce + Standard Qwen3 RMSNorm (NO +1.0):
//     partY: float [sk, M, D] -> Y: half [M, D]
//     Eliminates mma_qmm8_sk_reduce + barrier + buf_qkv_ round-trip on DFlash fc!
//     Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_sk_reduce_rmsnorm_f16(
    const device float*          partY  [[buffer(0)]],
    const device half*           W      [[buffer(1)]],
    device half*                 Y      [[buffer(2)]],
    constant DFlashSkNormParams& p      [[buffer(3)]],
    uint row                            [[threadgroup_position_in_grid]],
    uint tid                            [[thread_position_in_threadgroup]],
    uint tg_size                        [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;

    const ulong total = (ulong)p.M * p.D;
    const ulong row_off = (ulong)row * p.D;

    if ((p.D & 3u) == 0u && p.D <= 8192u && tg_size == 256u) {
        const uint d4 = p.D >> 2;
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const device float4* p4 = (const device float4*)partY;

        float4 xv[8];
        float sq = 0.0f;
        uint n_it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            float4 s = float4(0.0f);
            for (uint k = 0u; k < p.sk; ++k) {
                s += p4[(ulong)k * total4 + row_off4 + i];
            }
            xv[n_it] = s;
            sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
            ++n_it;
        }

        sq = simd_sum(sq);
        threadgroup float smem[32];
        const uint sg   = tid >> 5;
        const uint lane = tid & 31u;
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = (lane < 8u) ? smem[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = smem[0];

        const device half4* w4  = (const device half4*)W;
        device half4*       yr4 = (device half4*)(Y + row_off);
        uint it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            yr4[i] = half4(xv[it] * inv_rms * float4(w4[i]));
            ++it;
        }
        return;
    }

    float sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float s = 0.0f;
        for (uint k = 0u; k < p.sk; ++k) s += partY[(ulong)k * total + row_off + i];
        sq = fma(s, s, sq);
    }
    sq = simd_sum(sq);
    threadgroup float smem[32];
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const uint nsg  = tg_size >> 5;
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < nsg) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = smem[0];

    device half* yr = Y + row_off;
    for (uint i = tid; i < p.D; i += tg_size) {
        float s = 0.0f;
        for (uint k = 0u; k < p.sk; ++k) s += partY[(ulong)k * total + row_off + i];
        yr[i] = half(s * inv_rms * float(W[i]));
    }
}

// ============================================================================
// 2. GroupedDynamicCausalConv (group_size=16, kernel_size=2)
//    base_k: half  [2_stages, 2_taps, D]
//    dyn:    float [M, 2_stages, 2_taps, D / group_size]
//    Stage 0 (prepare):    y[r,c]  = x[r,c]*k0 + (r>0 ? x[r-1,c]*k1 : 0)  (half -> half)
//    Stage 1 (finish+add): h[r,c] += x[r,c]*k0 + (r>0 ? x[r-1,c]*k1 : 0)  (float -> float+=)
//    DispatchThreads: (D/4, M, 1) when D%4==0 && gs%4==0 (or (D, M, 1) scalar), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_conv_prepare_f16(
    const device half*         x      [[buffer(0)]],
    const device float*        dyn    [[buffer(1)]],
    const device half*         base_k [[buffer(2)]],
    device half*               y      [[buffer(3)]],
    constant DFlashConvParams& p      [[buffer(4)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    const uint r = gid.y;
    if (r >= p.M) return;

    const uint G = p.D / p.group_size;
    const ulong dyn_base = ((ulong)r * 4ul + (ulong)p.stage * 2ul) * G;
    const ulong bk_base  = (ulong)p.stage * 2ul * p.D;

    if ((p.D & 3u) == 0u && (p.group_size & 3u) == 0u) {
        const uint c4 = gid.x;
        const uint d4 = p.D >> 2;
        if (c4 >= d4) return;
        const uint g = c4 / (p.group_size >> 2);
        const float d0 = dyn[dyn_base + g];
        const float d1 = dyn[dyn_base + G + g];
        const float4 k0 = float4(((const device half4*)(base_k + bk_base))[c4]) + d0;
        const float4 k1 = float4(((const device half4*)(base_k + bk_base + p.D))[c4]) + d1;
        const float4 cur  = float4(((const device half4*)(x + (ulong)r * p.D))[c4]);
        const float4 prev = (r > 0u) ? float4(((const device half4*)(x + (ulong)(r - 1u) * p.D))[c4]) : float4(0.0f);
        ((device half4*)(y + (ulong)r * p.D))[c4] = half4(fma(cur, k0, prev * k1));
        return;
    }

    const uint c = gid.x;
    if (c >= p.D) return;
    const uint g = c / p.group_size;
    const float k0 = float(base_k[bk_base + c])       + dyn[dyn_base + g];
    const float k1 = float(base_k[bk_base + p.D + c]) + dyn[dyn_base + G + g];

    const float cur  = float(x[(ulong)r * p.D + c]);
    const float prev = (r > 0u) ? float(x[(ulong)(r - 1u) * p.D + c]) : 0.0f;
    y[(ulong)r * p.D + c] = half(fma(cur, k0, prev * k1));
}

// ============================================================================
// 2b. Fused GroupedDynamicCausalConv Finish+ResidualAdd + Standard Qwen3 RMSNorm
//     Eliminates 10 kernel launches, 10 barriers, and 10 full FP32 h re-reads/round!
//     Updates h[r, :] in-place for all r in [0..M-1], and for r >= norm_row_start
//     writes RMSNorm(h[r, :]) * norm_w -> y[r - norm_row_start, :] (FP16).
//     Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_conv_finish_add_rmsnorm_f16(
    const device float*            x      [[buffer(0)]], // [M, D]
    const device float*            dyn    [[buffer(1)]], // [M, 2_stages, 2_taps, D / group_size]
    const device half*             base_k [[buffer(2)]], // [2_stages, 2_taps, D]
    device float*                  h      [[buffer(3)]], // [M, D] in-place residual +=
    const device half*             norm_w [[buffer(4)]], // [D] FP16 (NO +1.0!)
    device half*                   y      [[buffer(5)]], // [M - norm_row_start, D] FP16
    constant DFlashConvNormParams& p      [[buffer(6)]],
    uint row                              [[threadgroup_position_in_grid]],
    uint tid                              [[thread_position_in_threadgroup]],
    uint tg_size                          [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;

    const uint G = p.D / p.group_size;
    const ulong dyn_base = ((ulong)row * 4ul + (ulong)p.stage * 2ul) * G;
    const ulong bk_base  = (ulong)p.stage * 2ul * p.D;
    const device float* xr = x + (ulong)row * p.D;
    const device float* xp = (row > 0u) ? (x + (ulong)(row - 1u) * p.D) : nullptr;
    device float*       hr = h + (ulong)row * p.D;

    const bool do_norm = (row >= p.norm_row_start);

    // Fast vectorized register-cached path (covers D=5120 -> 5 float4s/thread, up to D=8192)
    if ((p.D & 3u) == 0u && (p.group_size & 3u) == 0u && p.D <= 8192u && tg_size == 256u) {
        const uint d4 = p.D >> 2;
        const uint gs4 = p.group_size >> 2;
        const device float4* xr4  = (const device float4*)xr;
        const device float4* xp4  = (const device float4*)xp;
        const device half4*  bk04 = (const device half4*)(base_k + bk_base);
        const device half4*  bk14 = (const device half4*)(base_k + bk_base + p.D);
        device float4*       hr4  = (device float4*)hr;

        float4 hv[8];
        float sq = 0.0f;
        uint n_it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            const uint g = i / gs4;
            const float d0 = dyn[dyn_base + g];
            const float d1 = dyn[dyn_base + G + g];
            const float4 k0 = float4(bk04[i]) + d0;
            const float4 k1 = float4(bk14[i]) + d1;
            const float4 cur  = xr4[i];
            const float4 prev = (row > 0u) ? xp4[i] : float4(0.0f);
            const float4 hnew = hr4[i] + fma(cur, k0, prev * k1);
            hr4[i] = hnew;
            if (do_norm) {
                hv[n_it] = hnew;
                sq = fma(hnew.x, hnew.x, fma(hnew.y, hnew.y, fma(hnew.z, hnew.z, fma(hnew.w, hnew.w, sq))));
            }
            ++n_it;
        }
        if (!do_norm) return;

        sq = simd_sum(sq);
        threadgroup float smem[32];
        const uint sg   = tid >> 5;
        const uint lane = tid & 31u;
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = (lane < 8u) ? smem[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = smem[0];

        const device half4* w4  = (const device half4*)norm_w;
        device half4*       yr4 = (device half4*)(y + (ulong)(row - p.norm_row_start) * p.D);
        uint it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            yr4[i] = half4(hv[it] * inv_rms * float4(w4[i]));
            ++it;
        }
        return;
    }

    // General fallback for arbitrary D / group_size / tg_size
    float sq = 0.0f;
    for (uint c = tid; c < p.D; c += tg_size) {
        const uint g = c / p.group_size;
        const float k0 = float(base_k[bk_base + c])       + dyn[dyn_base + g];
        const float k1 = float(base_k[bk_base + p.D + c]) + dyn[dyn_base + G + g];
        const float cur  = xr[c];
        const float prev = (row > 0u) ? xp[c] : 0.0f;
        const float hnew = hr[c] + fma(cur, k0, prev * k1);
        hr[c] = hnew;
        if (do_norm) sq = fma(hnew, hnew, sq);
    }
    if (!do_norm) return;

    sq = simd_sum(sq);
    threadgroup float smem[32];
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const uint nsg  = tg_size >> 5;
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < nsg) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = smem[0];

    device half* yr = y + (ulong)(row - p.norm_row_start) * p.D;
    for (uint c = tid; c < p.D; c += tg_size) {
        yr[c] = half(hr[c] * inv_rms * float(norm_w[c]));
    }
}

// ============================================================================
// 2c. Fused Split-K Reduce + GroupedDynamicCausalConv Finish+ResidualAdd + Qwen3 RMSNorm
//     Reads L2-resident Split-K partials [sk, M, D] directly -> eliminates 5 mma_sk_reduce
//     dispatches, 5 full barriers, and 5 buf_df_o_ FP32 DRAM R+W round-trips/round!
//     Grid: (M, 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_sk_reduce_conv_fin_norm_f16(
    const device float*              partY  [[buffer(0)]], // [sk, M, D]
    const device float*              dyn    [[buffer(1)]], // [M, 2_stages, 2_taps, D / group_size]
    const device half*               base_k [[buffer(2)]], // [2_stages, 2_taps, D]
    device float*                    h      [[buffer(3)]], // [M, D] in-place residual +=
    const device half*               norm_w [[buffer(4)]], // [D] FP16 (NO +1.0!)
    device half*                     y      [[buffer(5)]], // [M - norm_row_start, D] FP16
    constant DFlashSkConvNormParams& p      [[buffer(6)]],
    uint row                                [[threadgroup_position_in_grid]],
    uint tid                                [[thread_position_in_threadgroup]],
    uint tg_size                            [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;

    const uint G = p.D / p.group_size;
    const ulong dyn_base = ((ulong)row * 4ul + (ulong)p.stage * 2ul) * G;
    const ulong bk_base  = (ulong)p.stage * 2ul * p.D;
    const ulong total = (ulong)p.M * p.D;
    const ulong row_off = (ulong)row * p.D;
    const ulong prev_off = (row > 0u) ? ((ulong)(row - 1u) * p.D) : 0ul;
    device float* hr = h + row_off;

    const bool do_norm = (row >= p.norm_row_start);

    if ((p.D & 3u) == 0u && (p.group_size & 3u) == 0u && p.D <= 8192u && tg_size == 256u) {
        const uint d4 = p.D >> 2;
        const uint gs4 = p.group_size >> 2;
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const ulong prev_off4 = prev_off >> 2;
        const device float4* p4   = (const device float4*)partY;
        const device half4*  bk04 = (const device half4*)(base_k + bk_base);
        const device half4*  bk14 = (const device half4*)(base_k + bk_base + p.D);
        device float4*       hr4  = (device float4*)hr;

        float4 hv[8];
        float sq = 0.0f;
        uint n_it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            const uint g = i / gs4;
            const float d0 = dyn[dyn_base + g];
            const float d1 = dyn[dyn_base + G + g];
            const float4 k0 = float4(bk04[i]) + d0;
            const float4 k1 = float4(bk14[i]) + d1;
            float4 cur  = float4(0.0f);
            float4 prev = float4(0.0f);
            for (uint k = 0u; k < p.sk; ++k) {
                const ulong kbase = (ulong)k * total4;
                cur += p4[kbase + row_off4 + i];
                if (row > 0u) prev += p4[kbase + prev_off4 + i];
            }
            const float4 hnew = hr4[i] + fma(cur, k0, prev * k1);
            hr4[i] = hnew;
            if (do_norm) {
                hv[n_it] = hnew;
                sq = fma(hnew.x, hnew.x, fma(hnew.y, hnew.y, fma(hnew.z, hnew.z, fma(hnew.w, hnew.w, sq))));
            }
            ++n_it;
        }
        if (!do_norm) return;

        sq = simd_sum(sq);
        threadgroup float smem[32];
        const uint sg   = tid >> 5;
        const uint lane = tid & 31u;
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = (lane < 8u) ? smem[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = smem[0];

        const device half4* w4  = (const device half4*)norm_w;
        device half4*       yr4 = (device half4*)(y + (ulong)(row - p.norm_row_start) * p.D);
        uint it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            yr4[i] = half4(hv[it] * inv_rms * float4(w4[i]));
            ++it;
        }
        return;
    }

    float sq = 0.0f;
    for (uint c = tid; c < p.D; c += tg_size) {
        const uint g = c / p.group_size;
        const float k0 = float(base_k[bk_base + c])       + dyn[dyn_base + g];
        const float k1 = float(base_k[bk_base + p.D + c]) + dyn[dyn_base + G + g];
        float cur = 0.0f, prev = 0.0f;
        for (uint k = 0u; k < p.sk; ++k) {
            const ulong kbase = (ulong)k * total;
            cur += partY[kbase + row_off + c];
            if (row > 0u) prev += partY[kbase + prev_off + c];
        }
        const float hnew = hr[c] + fma(cur, k0, prev * k1);
        hr[c] = hnew;
        if (do_norm) sq = fma(hnew, hnew, sq);
    }
    if (!do_norm) return;

    sq = simd_sum(sq);
    threadgroup float smem[32];
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const uint nsg  = tg_size >> 5;
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < nsg) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = smem[0];

    device half* yr = y + (ulong)(row - p.norm_row_start) * p.D;
    for (uint c = tid; c < p.D; c += tg_size) {
        yr[c] = half(hr[c] * inv_rms * float(norm_w[c]));
    }
}

// ============================================================================
// Helper: Standard Qwen3 Head RMSNorm (NO +1.0) + Full-Dim Rotate-Half RoPE
//         1 simdgroup (32 lanes) per (head, row), specialized for D=128
// ============================================================================
inline void dflash_norm_rope_128(
    const device float* src,
    const device half*  norm_w,
    device half*        dst,
    int   rope_pos,
    float neg_log2_theta,
    float eps,
    uint  lane
) {
    float v0 = src[0u  + lane];
    float v1 = src[32u + lane];
    float v2 = src[64u + lane];
    float v3 = src[96u + lane];

    float sq = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
    float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);

    v0 *= inv_rms * float(norm_w[0u  + lane]);
    v1 *= inv_rms * float(norm_w[32u + lane]);
    v2 *= inv_rms * float(norm_w[64u + lane]);
    v3 *= inv_rms * float(norm_w[96u + lane]);

    // Full-dim rotate-half RoPE (D=128, half_d=64):
    //   Pair 0 (i = lane     in 0..31):  (v0, v2) = (x[i], x[i + 64])
    //   Pair 1 (i = 32+lane  in 32..63): (v1, v3) = (x[i], x[i + 64])
    const float fpos  = float(rope_pos);
    const float freq0 = exp2(neg_log2_theta * (float(2u * lane) * (1.0f / 128.0f)));
    const float ang0  = fpos * freq0;
    float c0;
    const float s0 = sincos(ang0, c0);
    const float r0 = fma(v0, c0, -v2 * s0);
    const float r2 = fma(v2, c0,  v0 * s0);

    const float freq1 = exp2(neg_log2_theta * (float(2u * (32u + lane)) * (1.0f / 128.0f)));
    const float ang1  = fpos * freq1;
    float c1;
    const float s1 = sincos(ang1, c1);
    const float r1 = fma(v1, c1, -v3 * s1);
    const float r3 = fma(v3, c1,  v1 * s1);

    dst[0u  + lane] = half(r0);
    dst[32u + lane] = half(r1);
    dst[64u + lane] = half(r2);
    dst[96u + lane] = half(r3);
}

// ============================================================================
// 3. Context KV Ring Commit:
//    k_proj, v_proj: float [M, Hkv, D]
//    k_norm:         half  [D]
//    k_ring, v_ring: half  [Hkv, window, D]  (contiguous per KV head!)
//    Grid: (Hkv, M, 1), TG: (32, 1, 1)
// ============================================================================
kernel void dflash_context_kv_write(
    const device float*           k_proj [[buffer(0)]],
    const device float*           v_proj [[buffer(1)]],
    const device half*            k_norm [[buffer(2)]],
    device half*                  k_ring [[buffer(3)]],
    device half*                  v_ring [[buffer(4)]],
    constant DFlashKvWriteParams& p      [[buffer(5)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint  lane                           [[thread_index_in_simdgroup]]
) {
    const uint hkv = tgid.x;
    const uint r   = tgid.y;
    if (hkv >= p.Hkv || r >= p.M) return;

    const uint pos     = p.pos_start + r;
    const uint slot    = ((p.window & (p.window - 1u)) == 0u) ? (pos & (p.window - 1u)) : (pos % p.window);
    const int rope_pos = int(pos) + p.rope_offset;

    const ulong src_off = ((ulong)r * p.Hkv + hkv) * p.D;
    const ulong dst_off = ((ulong)hkv * p.window + slot) * p.D;

    const device float* ksrc = k_proj + src_off;
    const device float* vsrc = v_proj + src_off;
    device half*        kdst = k_ring + dst_off;
    device half*        vdst = v_ring + dst_off;

    const float neg_log2_theta = -log2(p.rope_theta);
    if (p.D == 128u) {
        dflash_norm_rope_128(ksrc, k_norm, kdst, rope_pos, neg_log2_theta, p.eps, lane);
        vdst[0u  + lane] = half(vsrc[0u  + lane]);
        vdst[32u + lane] = half(vsrc[32u + lane]);
        vdst[64u + lane] = half(vsrc[64u + lane]);
        vdst[96u + lane] = half(vsrc[96u + lane]);
    } else {
        float sq = 0.0f;
        for (uint i = lane; i < p.D; i += 32u) {
            float x = ksrc[i];
            sq = fma(x, x, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
        const uint half_d = p.D >> 1;
        const float inv_d = 2.0f / float(p.D);
        for (uint i = lane; i < half_d; i += 32u) {
            float x0 = ksrc[i]          * inv_rms * float(k_norm[i]);
            float x1 = ksrc[i + half_d] * inv_rms * float(k_norm[i + half_d]);
            float freq = exp2(neg_log2_theta * (float(i) * inv_d));
            float ang  = float(rope_pos) * freq;
            float c;
            const float s = sincos(ang, c);
            kdst[i]          = half(fma(x0, c, -x1 * s));
            kdst[i + half_d] = half(fma(x1, c,  x0 * s));
            vdst[i]          = half(vsrc[i]);
            vdst[i + half_d] = half(vsrc[i + half_d]);
        }
    }
}

// ============================================================================
// 4. Draft Block QKV Prep (M <= 8):
//    q_proj:  float [M, Hq, D]    -> q_out:   half [Hq, 8, D]  (rows M..7 zero-padded!)
//    k_proj:  float [M, Hkv, D]   -> k_noise: half [Hkv, M, D]
//    v_proj:  float [M, Hkv, D]   -> v_noise: half [Hkv, M, D]
//    Grid: (Hq + Hkv, 8, 1), TG: (32, 1, 1)
// ============================================================================
kernel void dflash_qkv_prep(
    const device float*           q_proj  [[buffer(0)]],
    const device float*           k_proj  [[buffer(1)]],
    const device float*           v_proj  [[buffer(2)]],
    const device half*            q_norm  [[buffer(3)]],
    const device half*            k_norm  [[buffer(4)]],
    device half*                  q_out   [[buffer(5)]],
    device half*                  k_noise [[buffer(6)]],
    device half*                  v_noise [[buffer(7)]],
    constant DFlashQkvPrepParams& p       [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    const uint r = tgid.y;
    const float neg_log2_theta = -log2(p.rope_theta);
    if (tgid.x < p.Hq) {
        const uint h = tgid.x;
        if (r >= 8u) return;
        device half* qdst = q_out + ((ulong)h * 8ul + r) * p.D;
        if (r >= p.M) {
            for (uint i = lane; i < p.D; i += 32u) qdst[i] = 0.0h;
            return;
        }
        const device float* qsrc = q_proj + ((ulong)r * p.Hq + h) * p.D;
        const int rope_pos = int(p.pos_start + r) + p.rope_offset;
        if (p.D == 128u) {
            dflash_norm_rope_128(qsrc, q_norm, qdst, rope_pos, neg_log2_theta, p.eps, lane);
        } else {
            float sq = 0.0f;
            for (uint i = lane; i < p.D; i += 32u) { float x = qsrc[i]; sq = fma(x, x, sq); }
            float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
            const uint half_d = p.D >> 1;
            const float inv_d = 2.0f / float(p.D);
            for (uint i = lane; i < half_d; i += 32u) {
                float x0 = qsrc[i]          * inv_rms * float(q_norm[i]);
                float x1 = qsrc[i + half_d] * inv_rms * float(q_norm[i + half_d]);
                float freq = exp2(neg_log2_theta * (float(i) * inv_d));
                float ang  = float(rope_pos) * freq;
                float c;
            const float s = sincos(ang, c);
                qdst[i]          = half(fma(x0, c, -x1 * s));
                qdst[i + half_d] = half(fma(x1, c,  x0 * s));
            }
        }
    } else {
        const uint hkv = tgid.x - p.Hq;
        if (hkv >= p.Hkv || r >= p.M) return;
        const ulong src_off = ((ulong)r * p.Hkv + hkv) * p.D;
        const ulong dst_off = ((ulong)hkv * p.M + r) * p.D;
        const device float* ksrc = k_proj + src_off;
        const device float* vsrc = v_proj + src_off;
        device half*        kdst = k_noise + dst_off;
        device half*        vdst = v_noise + dst_off;
        const int rope_pos = int(p.pos_start + r) + p.rope_offset;
        if (p.D == 128u) {
            dflash_norm_rope_128(ksrc, k_norm, kdst, rope_pos, neg_log2_theta, p.eps, lane);
            vdst[0u  + lane] = half(vsrc[0u  + lane]);
            vdst[32u + lane] = half(vsrc[32u + lane]);
            vdst[64u + lane] = half(vsrc[64u + lane]);
            vdst[96u + lane] = half(vsrc[96u + lane]);
        } else {
            float sq = 0.0f;
            for (uint i = lane; i < p.D; i += 32u) { float x = ksrc[i]; sq = fma(x, x, sq); }
            float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
            const uint half_d = p.D >> 1;
            const float inv_d = 2.0f / float(p.D);
            for (uint i = lane; i < half_d; i += 32u) {
                float x0 = ksrc[i]          * inv_rms * float(k_norm[i]);
                float x1 = ksrc[i + half_d] * inv_rms * float(k_norm[i + half_d]);
                float freq = exp2(neg_log2_theta * (float(i) * inv_d));
                float ang  = float(rope_pos) * freq;
                float c;
            const float s = sincos(ang, c);
                kdst[i]          = half(fma(x0, c, -x1 * s));
                kdst[i + half_d] = half(fma(x1, c,  x0 * s));
                vdst[i]          = half(vsrc[i]);
                vdst[i + half_d] = half(vsrc[i + half_d]);
            }
        }
    }
}

// ============================================================================
// 5. Exact 2-Pass Top-K (K <= 32, typically 16) over FP32 lm_head Logits [M, V]
//    Deterministic tie-breaking by smallest token ID.
//    1-barrier per-SG reduction + packed_float4 coalesced loads (32 barriers -> 1).
//    Pass 1 (dflash_lmhead_topk16_p1):
//      num_chunks = ceil_div(V, 2048) (= 122 for V=248077/248320)
//      Grid: (num_chunks, M, 1), TG: (256, 1, 1)
//    Pass 2 (dflash_lmhead_topk16_p2):
//      Grid: (1, M, 1), TG: (256, 1, 1) -> outputs flat [M * K] DFlashLogitCand
// ============================================================================
kernel void dflash_lmhead_topk16_p2(
    const device DFlashLogitCand* part_cands [[buffer(0)]],
    device DFlashLogitCand*       out_cands  [[buffer(1)]],
    constant DFlashTopKParams&    p          [[buffer(2)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint  tid                                [[thread_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.y;
    if (row >= p.M || p.K == 0u || p.K > 32u) return;

    const uint total = p.num_chunks * p.K; // supports arbitrary total (<=4096 register path, >4096 streaming bitonic path!)
    const device DFlashLogitCand* src = part_cands + (ulong)row * total;

    threadgroup float sm_v[8][32];
    threadgroup uint  sm_id[8][32];

    if (total <= 4096u) {
        float vals[16];
        uint  ids[16];
        float my_v    = -FLT_MAX;
        uint  my_slot = 0u;
        uint  my_id   = 0xFFFFFFFFu;

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            const uint pos = i * 256u + tid;
            float v  = -FLT_MAX;
            uint  id = 0xFFFFFFFFu;
            if (pos < total) {
                DFlashLogitCand c = src[pos];
                if (df_is_finite_bits(c.val) && c.id != 0xFFFFFFFFu) {
                    v  = c.val;
                    id = c.id;
                }
            }
            vals[i] = v;
            ids[i]  = id;
            if (id != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || v > my_v || (v == my_v && id < my_id))) {
                my_v    = v;
                my_slot = i;
                my_id   = id;
            }
        }

        for (uint k = 0u; k < p.K; ++k) {
            const bool  my_ok   = (my_id != 0xFFFFFFFFu);
            const bool  any_ok  = simd_any(my_ok);
            const float sg_v    = any_ok ? simd_max(my_ok ? my_v : -FLT_MAX) : -INFINITY;
            const uint  sg_id   = any_ok ? simd_min((my_ok && my_v == sg_v) ? my_id : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            const uint  sg_lane = any_ok ? simd_min((my_ok && my_v == sg_v && my_id == sg_id) ? lane : 32u) : 32u;
            if (lane == 0u) {
                sm_v[sg][k]  = sg_v;
                sm_id[sg][k] = sg_id;
            }
            if (lane == sg_lane && sg_id != 0xFFFFFFFFu) {
                vals[my_slot] = -FLT_MAX;
                ids[my_slot]  = 0xFFFFFFFFu;
                my_v    = -FLT_MAX;
                my_slot = 0u;
                my_id   = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 16u; ++i) {
                    const float v  = vals[i];
                    const uint  id = ids[i];
                    if (id != 0xFFFFFFFFu && (my_id == 0xFFFFFFFFu || v > my_v || (v == my_v && id < my_id))) {
                        my_v    = v;
                        my_slot = i;
                        my_id   = id;
                    }
                }
            }
        }
    } else {
        // Streaming exact Top-K for arbitrary total > 4096 (e.g. wide Ultra GPUs / K_sel=32):
        // Each SG maintains its running sorted descending Top-32 in 1 register/lane with 0 extra SRAM!
        float run_v  = -FLT_MAX;
        uint  run_id = 0xFFFFFFFFu;
        for (uint base = sg * 32u; base < total; base += 256u) {
            const uint pos = base + lane;
            float new_v  = -FLT_MAX;
            uint  new_id = 0xFFFFFFFFu;
            if (pos < total) {
                DFlashLogitCand c = src[pos];
                if (df_is_finite_bits(c.val) && c.id != 0xFFFFFFFFu) {
                    new_v  = c.val;
                    new_id = c.id;
                }
            }
            const bool  new_ok   = (new_id != 0xFFFFFFFFu);
            const bool  any_new  = simd_any(new_ok);
            const uint  tail_id  = simd_broadcast(run_id, ushort(p.K - 1u));
            const float tail_v   = simd_broadcast(run_v,  ushort(p.K - 1u));
            const bool  top_full = (tail_id != 0xFFFFFFFFu);
            const float cmax     = any_new ? simd_max(new_ok ? new_v : -FLT_MAX) : -FLT_MAX;
            if (any_new && (!top_full || cmax >= tail_v)) {
                df_warp_bitonic_sort32(new_v, new_id, lane, /*descending=*/false);
                if (df_cand_better(new_v, new_id, run_v, run_id)) {
                    run_v  = new_v;
                    run_id = new_id;
                }
                df_warp_bitonic_merge32_desc(run_v, run_id, lane);
            }
        }
        if (lane < p.K) {
            sm_v[sg][lane]  = (run_id != 0xFFFFFFFFu) ? run_v : -INFINITY;
            sm_id[sg][lane] = run_id;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint total_c = 8u * p.K;
        float mv_a[8];
        uint  mi_a[8];
        float b_v = -FLT_MAX;
        uint  b_s = 0u;
        uint  b_i = 0xFFFFFFFFu;

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint pos = i * 32u + lane;
            float v  = -FLT_MAX;
            uint  id = 0xFFFFFFFFu;
            if (pos < total_c) {
                const uint s_idx = pos / p.K;
                const uint k_idx = pos - s_idx * p.K;
                const float sv = sm_v[s_idx][k_idx];
                const uint  si = sm_id[s_idx][k_idx];
                if (si != 0xFFFFFFFFu && df_is_finite_bits(sv)) {
                    v  = sv;
                    id = si;
                }
            }
            mv_a[i] = v;
            mi_a[i] = id;
            if (id != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || v > b_v || (v == b_v && id < b_i))) {
                b_v = v;
                b_s = i;
                b_i = id;
            }
        }

        device DFlashLogitCand* dst = out_cands + (ulong)row * p.K;
        for (uint k = 0u; k < p.K; ++k) {
            const bool  b_ok   = (b_i != 0xFFFFFFFFu);
            const bool  any_ok = simd_any(b_ok);
            const float wv     = any_ok ? simd_max(b_ok ? b_v : -FLT_MAX) : -INFINITY;
            const uint  wid    = any_ok ? simd_min((b_ok && b_v == wv) ? b_i : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            const uint  wlane  = any_ok ? simd_min((b_ok && b_v == wv && b_i == wid) ? lane : 32u) : 32u;
            if (lane == 0u) {
                dst[k] = DFlashLogitCand{ wv, wid };
            }
            if (lane == wlane && wid != 0xFFFFFFFFu) {
                mv_a[b_s] = -FLT_MAX;
                mi_a[b_s] = 0xFFFFFFFFu;
                b_v = -FLT_MAX;
                b_s = 0u;
                b_i = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const float v  = mv_a[i];
                    const uint  id = mi_a[i];
                    if (id != 0xFFFFFFFFu && (b_i == 0xFFFFFFFFu || v > b_v || (v == b_v && id < b_i))) {
                        b_v = v;
                        b_s = i;
                        b_i = id;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 7. Target Hidden State Capture:
//    Copies M rows of buf_hidden_ (float [src_M, D]) starting at src_row_off
//    into slot_idx of buf_df_capture_ (half [cap_M, num_targets * D]) at dst_row_off.
//    DispatchThreads: (D / 4, M, 1) when D%4==0 (or (D, M, 1) via scalar fallback), TG: (256, 1, 1)
//    Note: uses gid.x in [0 .. D/4 - 1] (1280 for D=5120) for 128-bit float4 -> half4 copy!
// ============================================================================
kernel void dflash_capture_hidden(
    const device float*           src [[buffer(0)]],
    device half*                  dst [[buffer(1)]],
    constant DFlashCaptureParams& p   [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    const uint c4 = gid.x;
    const uint r  = gid.y;
    const uint c  = c4 << 2;
    if (c >= p.D || r >= p.M) return;

    const ulong src_off = (ulong)(p.src_row_off + r) * p.D + c;
    const ulong dst_off = (ulong)(p.dst_row_off + r) * ((ulong)p.num_targets * p.D)
                        + (ulong)p.slot_idx * p.D + c;

    if (((p.D & 3u) == 0u) && (c + 4u <= p.D)) {
        const float4 raw = *(const device float4*)(src + src_off);
        const float4 clamped = clamp(raw, -65504.0f, 65504.0f);
        const float4 v = select(clamped, float4(0.0f),
                                bool4(df_is_nan_bits(raw.x), df_is_nan_bits(raw.y),
                                      df_is_nan_bits(raw.z), df_is_nan_bits(raw.w)));
        *(device half4*)(dst + dst_off) = half4(v);
    } else {
        for (uint i = 0u; i < 4u && c + i < p.D; ++i) {
            const float raw = src[src_off + i];
            const float v = df_is_nan_bits(raw) ? 0.0f : clamp(raw, -65504.0f, 65504.0f);
            dst[dst_off + i] = half(v);
        }
    }
}

// ============================================================================
// 8. CandidateSelector Hidden Projection:
//    Y[M, R] = X[M, D] @ W[R, D]^T  (half x half -> FP32 accum -> half)
//    Reads W[R, D] ONCE across up to 8 rows of X in registers (~8 us total!).
//    Grid: (ceil_div(R, 4), ceil_div(M, 8), 1), TG: (128, 1, 1)  (4 SGs = 4 output rows/TG)
// ============================================================================
kernel void dflash_hidden_proj_f16(
    const device half*               X [[buffer(0)]], // [M, D]
    const device half*               W [[buffer(1)]], // [R, D]
    device half*                     Y [[buffer(2)]], // [M, R]
    constant DFlashHiddenProjParams& p [[buffer(3)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sg                           [[simdgroup_index_in_threadgroup]]
) {
    const uint r_out = tgid.x * 4u + sg;
    const uint m0    = tgid.y * 8u;
    if (r_out >= p.R || m0 >= p.M) return;

    const uint tm = min(8u, p.M - m0);
    const device half* wr = W + (ulong)r_out * p.D;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    if ((p.D & 7u) == 0u) {
        const uint d8 = p.D >> 3;
        for (uint i = lane; i < d8; i += 32u) {
            const uint k = i << 3;
            const half4 w0 = *(const device half4*)(wr + k);
            const half4 w1 = *(const device half4*)(wr + k + 4u);
            const float4 fw0 = float4(w0);
            const float4 fw1 = float4(w1);
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 8u; ++m) {
                if (m < tm) {
                    const device half* xr = X + (ulong)(m0 + m) * p.D + k;
                    const float4 fx0 = float4(*(const device half4*)(xr));
                    const float4 fx1 = float4(*(const device half4*)(xr + 4u));
                    acc[m] = fma(fw0.x, fx0.x, fma(fw0.y, fx0.y, fma(fw0.z, fx0.z, fma(fw0.w, fx0.w, acc[m]))));
                    acc[m] = fma(fw1.x, fx1.x, fma(fw1.y, fx1.y, fma(fw1.z, fx1.z, fma(fw1.w, fx1.w, acc[m]))));
                }
            }
        }
    } else {
        for (uint k = lane; k < p.D; k += 32u) {
            const float fw = float(wr[k]);
            for (uint m = 0u; m < tm; ++m) {
                acc[m] = fma(fw, float(X[(ulong)(m0 + m) * p.D + k]), acc[m]);
            }
        }
    }

    for (uint m = 0u; m < tm; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u) {
            Y[(ulong)(m0 + m) * p.R + r_out] = half(sum);
        }
    }
}

// ============================================================================
// 9a. Zero-Spill Bounded-V_eff / Compact row_map Q4_AFFINE_G64 lm_head (M <= 8)
//     Launches ceil_div(V_eff, 32) TGs -> full 385-400 GB/s M4 Max DRAM BW across
//     all V_eff tiers (32k: ~0.29 ms total w/ topk16 -> saves ~1.53 ms/round;
//     248k: 1.82 ms = 0 regression vs baseline!).
//     Supports contiguous [0..V_eff-1] AND dynamic row_map[0..V_eff-1] w/ OOB clamp.
//     Grid: (ceil_div(N, 32), 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_lmhead_q4_f16x(
    const device uchar*             W       [[buffer(0)]],
    const device uchar*             S       [[buffer(1)]],
    const device uchar*             B       [[buffer(2)]],
    const device half*              X       [[buffer(3)]], // [M, K_in]
    const device uint*              row_map [[buffer(4)]], // optional [N] when use_row_map != 0
    device float*                   Y       [[buffer(5)]], // [M, N]
    constant DFlashLmHeadQ4Params&  p       [[buffer(6)]],
    uint  tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sg                                [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;

    const uint n0 = tgid * (8u * TN);
    if (n0 >= p.N || p.M == 0u || p.M > 8u) return;

    const uint K_in = p.K_in;
    const uint KW   = K_in >> 3;
    const uint KG   = K_in >> 6;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        const uint gn_loc = n0 + 8u * t + fm;
        const uint rn = (gn_loc < p.N) ? ((p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc) : 0u;
        orig_n[t] = (gn_loc < p.N && rn < p.vocab_size) ? rn : 0u;
    }

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K_in;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K_in;

    const bool aligned_q4 = ((p._pad & 1u) != 0u);
    const device uint2*  W_u2  = (const device uint2*)W;
    const device ushort* S_u16 = (const device ushort*)S;
    const device ushort* B_u16 = (const device ushort*)B;
    const uint KW2 = KW >> 1;

    for (uint g = sg; g < KG; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        if (aligned_q4) {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint n = orig_n[t];
                wqs[t] = W_u2[(ulong)n * KW2 + 4u * g + b];
                scs[t] = df_bf16_to_f32(S_u16[(ulong)n * KG + g]);
                bis[t] = df_bf16_to_f32(B_u16[(ulong)n * KG + g]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                const uint n = orig_n[t];
                wqs[t] = df_q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
                scs[t] = df_bf16_to_f32(df_q4_load_u16(S, (ulong)n * KG + g));
                bis[t] = df_bf16_to_f32(df_q4_load_u16(B, (ulong)n * KG + g));
            }
        }

        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            const uint2 wq = wqs[t];
            const float sc = scs[t];
            const float bi = bis[t] - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }

    threadgroup float red[KS][TN][64];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm * 8u + fn]      = ct[t][0];
        red[sg][t][fm * 8u + fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e  = lane + 32u * sg;
    const uint t  = e >> 6;
    const uint r  = (e >> 3) & 7u;
    const uint m  = e & 7u;
    const uint gn = n0 + 8u * t + r;
    if (m < p.M && gn < p.N) {
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) acc += red[k][t][r * 8u + m];
        if (p.use_row_map != 0u && row_map[gn] >= p.vocab_size) {
            acc = -INFINITY;
        }
        Y[(ulong)m * p.N + gn] = acc;
    }
}

// ============================================================================
// 9b. Pass-1 Top-K over Bounded [M, V_eff] Logits with Optional row_map Remap
//     Grid: (ceil_div(V_eff, 2048), M, 1), TG: (256, 1, 1) -> feeds topk16_p2!
// ============================================================================
kernel void dflash_lmhead_topk16_p1_indexed(
    const device float*              logits     [[buffer(0)]],
    const device uint*               row_map    [[buffer(1)]], // optional [V] when use_row_map != 0
    device DFlashLogitCand*          part_cands [[buffer(2)]],
    constant DFlashTopKIndexedParams& p         [[buffer(3)]],
    uint2 tgid                                  [[threadgroup_position_in_grid]],
    uint  lane                                  [[thread_index_in_simdgroup]],
    uint  sg                                    [[simdgroup_index_in_threadgroup]]
) {
    const uint chunk = tgid.x;
    const uint row   = tgid.y;
    if (chunk >= p.num_chunks || row >= p.M || p.K == 0u || p.K > 32u) return;

    const device float* lrow = logits + (ulong)row * p.V;
    const uint sg_base = chunk * 2048u + sg * 256u;

    float vals[8];
    uint  ids[8];
    float my_v    = -INFINITY;
    uint  my_slot = 0u;
    uint  my_id   = 0xFFFFFFFFu;

    const uint idx0 = sg_base + lane * 4u;
    const uint idx1 = sg_base + 128u + lane * 4u;
    float4 f0 = float4(-INFINITY);
    float4 f1 = float4(-INFINITY);
    if (idx0 + 4u <= p.V) {
        f0 = float4(*(const device packed_float4*)(lrow + idx0));
    } else {
        for (uint j = 0u; j < 4u; ++j) if (idx0 + j < p.V) f0[j] = lrow[idx0 + j];
    }
    if (idx1 + 4u <= p.V) {
        f1 = float4(*(const device packed_float4*)(lrow + idx1));
    } else {
        for (uint j = 0u; j < 4u; ++j) if (idx1 + j < p.V) f1[j] = lrow[idx1 + j];
    }

    const float raw_v[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
    const uint  raw_i[8] = { idx0, idx0 + 1u, idx0 + 2u, idx0 + 3u, idx1, idx1 + 1u, idx1 + 2u, idx1 + 3u };

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint loc = raw_i[i];
        float v  = -INFINITY;
        uint  id = 0xFFFFFFFFu;
        if (loc < p.V && df_is_finite_bits(raw_v[i])) {
            const uint rid = (p.use_row_map != 0u) ? row_map[loc] : loc;
            if (rid < p.vocab_size) {
                v  = raw_v[i];
                id = rid;
            }
        }
        vals[i] = v;
        ids[i]  = id;
        if (v > my_v || (v == my_v && id < my_id && id != 0xFFFFFFFFu)) {
            my_v    = v;
            my_slot = i;
            my_id   = id;
        }
    }

    threadgroup float sm_v[8][32];
    threadgroup uint  sm_id[8][32];

    for (uint k = 0u; k < p.K; ++k) {
        const float sg_v    = simd_max(my_v);
        const uint  sg_id   = simd_min((my_v == sg_v) ? my_id : 0xFFFFFFFFu);
        const uint  sg_lane = simd_min((my_v == sg_v && my_id == sg_id) ? lane : 32u);
        if (lane == 0u) {
            sm_v[sg][k]  = sg_v;
            sm_id[sg][k] = sg_id;
        }
        if (lane == sg_lane && sg_id != 0xFFFFFFFFu) {
            vals[my_slot] = -INFINITY;
            ids[my_slot]  = 0xFFFFFFFFu;
            my_v    = -INFINITY;
            my_slot = 0u;
            my_id   = 0xFFFFFFFFu;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const float v  = vals[i];
                const uint  id = ids[i];
                if (v > my_v || (v == my_v && id < my_id && id != 0xFFFFFFFFu)) {
                    my_v    = v;
                    my_slot = i;
                    my_id   = id;
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint total_c = 8u * p.K;
        float mv_a[8];
        uint  mi_a[8];
        float b_v = -INFINITY;
        uint  b_s = 0u;
        uint  b_i = 0xFFFFFFFFu;

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint pos = i * 32u + lane;
            float v  = -INFINITY;
            uint  id = 0xFFFFFFFFu;
            if (pos < total_c) {
                const uint s_idx = pos / p.K;
                const uint k_idx = pos - s_idx * p.K;
                v  = sm_v[s_idx][k_idx];
                id = sm_id[s_idx][k_idx];
            }
            mv_a[i] = v;
            mi_a[i] = id;
            if (v > b_v || (v == b_v && id < b_i && id != 0xFFFFFFFFu)) {
                b_v = v;
                b_s = i;
                b_i = id;
            }
        }

        const ulong out_base = ((ulong)row * p.num_chunks + chunk) * p.K;
        for (uint k = 0u; k < p.K; ++k) {
            const float wv    = simd_max(b_v);
            const uint  wid   = simd_min((b_v == wv) ? b_i : 0xFFFFFFFFu);
            const uint  wlane = simd_min((b_v == wv && b_i == wid) ? lane : 32u);
            if (lane == 0u) {
                part_cands[out_base + k] = DFlashLogitCand{ wv, wid };
            }
            if (lane == wlane && wid != 0xFFFFFFFFu) {
                mv_a[b_s] = -INFINITY;
                mi_a[b_s] = 0xFFFFFFFFu;
                b_v = -INFINITY;
                b_s = 0u;
                b_i = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const float v  = mv_a[i];
                    const uint  id = mi_a[i];
                    if (v > b_v || (v == b_v && id < b_i && id != 0xFFFFFFFFu)) {
                        b_v = v;
                        b_s = i;
                        b_i = id;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 9c. Zero-Scratch Fused Bounded-V_eff / Compact row_map Q4_AFFINE_G64 lm_head + Exact Top-K
//     (For callers without a logits scratch buffer; spills running Top-K to TG SRAM
//      so inner AMX GEMM keeps zero register spill: 10 KiB SRAM <= 16 KiB -> 2 TGs/core!)
//     Grid: (num_tgs, 1, 1), TG: (256, 1, 1)
// ============================================================================
template<uint KS, bool STREAM_T>
inline void dflash_lmhead_q4_topk16_p1_impl(
    const device uchar*               W,
    const device uchar*               S,
    const device uchar*               B,
    const device half*                X,
    const device uint*                row_map,
    device DFlashLogitCand*           part_cands,
    constant DFlashLmHeadTopKParams&  p,
    uint  tgid,
    uint  lane,
    uint  sg,
    threadgroup float (&red)[KS][4][8][9],
    threadgroup float (&tg_tv)[8][32],
    threadgroup uint  (&tg_ti)[8][32]
) {
    constexpr uint TN = 4u; // 32 vocab rows per tile

    if (tgid >= p.num_tgs || p.M == 0u || p.M > 8u || p.top_k == 0u || p.top_k > 32u) return;

    const uint total_tiles = (p.N + 31u) >> 5;
    const uint G_act = min(p.num_tgs, total_tiles);
    if (tgid >= G_act) {
        for (uint m = sg; m < p.M; m += KS) {
            if (lane < p.top_k) {
                part_cands[((ulong)m * p.num_tgs + tgid) * p.top_k + lane] = DFlashLogitCand{ -INFINITY, 0xFFFFFFFFu };
            }
        }
        return;
    }

    const uint q_t = total_tiles / G_act;
    const uint r_t = total_tiles - q_t * G_act;
    const uint t0  = tgid * q_t + min(tgid, r_t);
    const uint t1  = t0 + q_t + ((tgid < r_t) ? 1u : 0u);

    const uint K_in = p.K_in;
    const uint KW   = K_in >> 3;
    const uint KG   = K_in >> 6;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K_in;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K_in;

    for (uint m = sg; m < 8u; m += KS) {
        tg_tv[m][lane] = -FLT_MAX;
        tg_ti[m][lane] = 0xFFFFFFFFu;
    }

    for (uint tile = t0; tile < t1; ++tile) {
        const uint n0 = tile * 32u;

        uint orig_n[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint gn_loc = n0 + 8u * t + fm;
            uint rn = (gn_loc < p.N) ? ((p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc) : 0u;
            orig_n[t] = (gn_loc < p.N && rn < p.vocab_size) ? rn : 0u;
        }

        float ct[TN][2];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

        const bool aligned_q4 = ((p._pad & 1u) != 0u);
        const device uint2*  W_u2  = (const device uint2*)W;
        const device ushort* S_u16 = (const device ushort*)S;
        const device ushort* B_u16 = (const device ushort*)B;
        const uint KW2 = KW >> 1;

        for (uint g = sg; g < KG; g += KS) {
            uint2 wqs[TN];
            float scs[TN], bis[TN];
            if (!STREAM_T) {
                if (aligned_q4) {
                    #pragma clang loop unroll(full)
                    for (uint t = 0u; t < TN; ++t) {
                        uint n = orig_n[t];
                        wqs[t] = W_u2[(ulong)n * KW2 + 4u * g + b];
                        scs[t] = df_bf16_to_f32(S_u16[(ulong)n * KG + g]);
                        bis[t] = df_bf16_to_f32(B_u16[(ulong)n * KG + g]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint t = 0u; t < TN; ++t) {
                        uint n = orig_n[t];
                        wqs[t] = df_q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
                        scs[t] = df_bf16_to_f32(df_q4_load_u16(S, (ulong)n * KG + g));
                        bis[t] = df_bf16_to_f32(df_q4_load_u16(B, (ulong)n * KG + g));
                    }
                }
            }

            uint kx = 64u * g + 16u * sb + 4u * se;
            half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
            half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
            half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
            half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

            float4 fa = float4(a0) + float4(a1);
            float4 fc = float4(c0) + float4(c1);
            float s0 = (fa.x + fa.y) + (fa.z + fa.w);
            float s1 = (fc.x + fc.y) + (fc.z + fc.w);
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

            simdgroup_half8x8 Bm[8];
            Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
            Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
            Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
            Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
            Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
            Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
            Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
            Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                uint2 wq;
                float sc, bi;
                if (STREAM_T) {
                    uint n = orig_n[t];
                    if (aligned_q4) {
                        wq = W_u2[(ulong)n * KW2 + 4u * g + b];
                        sc = df_bf16_to_f32(S_u16[(ulong)n * KG + g]);
                        bi = df_bf16_to_f32(B_u16[(ulong)n * KG + g]) - 1024.0f * sc;
                    } else {
                        wq = df_q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
                        sc = df_bf16_to_f32(df_q4_load_u16(S, (ulong)n * KG + g));
                        bi = df_bf16_to_f32(df_q4_load_u16(B, (ulong)n * KG + g)) - 1024.0f * sc;
                    }
                } else {
                    wq = wqs[t];
                    sc = scs[t];
                    bi = bis[t] - 1024.0f * sc;
                }
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0u; tt < 4u; ++tt) {
                        simdgroup_half8x8 A;
                        half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = h.x;
                        A.thread_elements()[1] = h.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
                ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
            }
        }

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            red[sg][t][fm][fn]      = ct[t][0];
            red[sg][t][fm][fn + 1u] = ct[t][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint m = sg; m < p.M; m += KS) {
            const uint t_col  = lane >> 3;
            const uint r_col  = lane & 7u;
            const uint gn_loc = n0 + lane;
            float new_v  = -FLT_MAX;
            uint  new_id = 0xFFFFFFFFu;
            if (gn_loc < p.N) {
                uint real_id = (p.use_row_map != 0u) ? row_map[gn_loc] : gn_loc;
                if (real_id < p.vocab_size) {
                    float acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint k = 0u; k < KS; ++k) acc += red[k][t_col][r_col][m];
                    if (df_is_finite_bits(acc)) {
                        new_v  = acc;
                        new_id = real_id;
                    }
                }
            }

            const bool  new_ok    = (new_id != 0xFFFFFFFFu);
            const bool  any_valid = simd_any(new_ok);
            const bool  top_full  = (tg_ti[m][p.top_k - 1u] != 0xFFFFFFFFu);
            const float thresh    = tg_tv[m][p.top_k - 1u];
            const float chunk_max = any_valid ? simd_max(new_ok ? new_v : -FLT_MAX) : -FLT_MAX;
            if (any_valid && (!top_full || chunk_max >= thresh)) {
                float cur_v  = tg_tv[m][lane];
                uint  cur_id = tg_ti[m][lane];
                df_warp_bitonic_sort32(new_v, new_id, lane, /*descending=*/false);
                if (df_cand_better(new_v, new_id, cur_v, cur_id)) {
                    cur_v  = new_v;
                    cur_id = new_id;
                }
                df_warp_bitonic_merge32_desc(cur_v, cur_id, lane);
                tg_tv[m][lane] = cur_v;
                tg_ti[m][lane] = cur_id;
            }
        }

        if (tile + 1u < t1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint m = sg; m < p.M; m += KS) {
        if (lane < p.top_k) {
            const uint  oid = tg_ti[m][lane];
            const float ov  = (oid != 0xFFFFFFFFu) ? tg_tv[m][lane] : -INFINITY;
            part_cands[((ulong)m * p.num_tgs + tgid) * p.top_k + lane] = DFlashLogitCand{ ov, oid };
        }
    }
}

kernel void dflash_lmhead_q4_topk16_p1(
    const device uchar*               W          [[buffer(0)]],
    const device uchar*               S          [[buffer(1)]],
    const device uchar*               B          [[buffer(2)]],
    const device half*                X          [[buffer(3)]], // [M, K_in]
    const device uint*                row_map    [[buffer(4)]], // optional [N] when use_row_map != 0
    device DFlashLogitCand*           part_cands [[buffer(5)]], // [M, num_tgs, top_k]
    constant DFlashLmHeadTopKParams&  p          [[buffer(6)]],
    uint  tgid                                   [[threadgroup_position_in_grid]],
    uint  lane                                   [[thread_index_in_simdgroup]],
    uint  sg                                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_tv[8][32];
    threadgroup uint  tg_ti[8][32];
    threadgroup float red[8][4][8][9];
    if (df_is_apple7()) {
        dflash_lmhead_q4_topk16_p1_impl<8u, true>(W, S, B, X, row_map, part_cands, p, tgid, lane, sg, red, tg_tv, tg_ti);
    } else {
        dflash_lmhead_q4_topk16_p1_impl<8u, false>(W, S, B, X, row_map, part_cands, p, tgid, lane, sg, red, tg_tv, tg_ti);
    }
}

// ============================================================================
// 10. 1-Pass Exact Top-K over Per-Row Rescored Shortlist (e.g. BitScreen [P, 256])
//     Converts [M, stride] FP32 logits + uint32 cand_ids + optional cand_cnt[M]
//     directly into sorted [M, K] DFlashLogitCand with smallest-ID tie-breaking.
//     Grid: (1, M, 1), TG: (256, 1, 1)  (supports stride <= 2048, K <= 32)
// ============================================================================
kernel void dflash_lmhead_shortlist_topk16(
    const device float*                 logits    [[buffer(0)]], // [M, stride]
    const device uint*                  cand_ids  [[buffer(1)]], // [M, stride]
    const device uint*                  cand_cnt  [[buffer(2)]], // optional [M] when has_cand_cnt != 0
    device DFlashLogitCand*             out_cands [[buffer(3)]], // [M, K]
    constant DFlashShortlistTopKParams& p         [[buffer(4)]],
    uint2 tgid                                    [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]],
    uint  lane                                    [[thread_index_in_simdgroup]],
    uint  sg                                      [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.y;
    if (row >= p.M || p.K == 0u || p.K > 32u) return;

    const uint row_lim = min(p.stride, 2048u);
    const uint cnt = (p.has_cand_cnt != 0u) ? min(cand_cnt[row], row_lim) : row_lim;
    const device float* lrow = logits   + (ulong)row * p.stride;
    const device uint*  irow = cand_ids + (ulong)row * p.stride;

    float vals[8];
    uint  ids[8];
    float my_v    = -INFINITY;
    uint  my_slot = 0u;
    uint  my_id   = 0xFFFFFFFFu;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint pos = i * 256u + tid;
        float v  = -INFINITY;
        uint  id = 0xFFFFFFFFu;
        if (pos < cnt) {
            const uint  rid = irow[pos];
            const float lv  = lrow[pos];
            if (rid < p.vocab_size && df_is_finite_bits(lv)) {
                v  = lv;
                id = rid;
            }
        }
        vals[i] = v;
        ids[i]  = id;
        if (v > my_v || (v == my_v && id < my_id && id != 0xFFFFFFFFu)) {
            my_v    = v;
            my_slot = i;
            my_id   = id;
        }
    }

    threadgroup float sm_v[8][32];
    threadgroup uint  sm_id[8][32];

    for (uint k = 0u; k < p.K; ++k) {
        const float sg_v    = simd_max(my_v);
        const uint  sg_id   = simd_min((my_v == sg_v) ? my_id : 0xFFFFFFFFu);
        const uint  sg_lane = simd_min((my_v == sg_v && my_id == sg_id) ? lane : 32u);
        if (lane == 0u) {
            sm_v[sg][k]  = sg_v;
            sm_id[sg][k] = sg_id;
        }
        if (lane == sg_lane && sg_id != 0xFFFFFFFFu) {
            vals[my_slot] = -INFINITY;
            ids[my_slot]  = 0xFFFFFFFFu;
            my_v    = -INFINITY;
            my_slot = 0u;
            my_id   = 0xFFFFFFFFu;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const float v  = vals[i];
                const uint  id = ids[i];
                if (v > my_v || (v == my_v && id < my_id && id != 0xFFFFFFFFu)) {
                    my_v    = v;
                    my_slot = i;
                    my_id   = id;
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint total_c = 8u * p.K;
        float mv_a[8];
        uint  mi_a[8];
        float b_v = -INFINITY;
        uint  b_s = 0u;
        uint  b_i = 0xFFFFFFFFu;

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint pos = i * 32u + lane;
            float v  = -INFINITY;
            uint  id = 0xFFFFFFFFu;
            if (pos < total_c) {
                const uint s_idx = pos / p.K;
                const uint k_idx = pos - s_idx * p.K;
                v  = sm_v[s_idx][k_idx];
                id = sm_id[s_idx][k_idx];
            }
            mv_a[i] = v;
            mi_a[i] = id;
            if (v > b_v || (v == b_v && id < b_i && id != 0xFFFFFFFFu)) {
                b_v = v;
                b_s = i;
                b_i = id;
            }
        }

        device DFlashLogitCand* dst = out_cands + (ulong)row * p.K;
        for (uint k = 0u; k < p.K; ++k) {
            const float wv    = simd_max(b_v);
            const uint  wid   = simd_min((b_v == wv) ? b_i : 0xFFFFFFFFu);
            const uint  wlane = simd_min((b_v == wv && b_i == wid) ? lane : 32u);
            if (lane == 0u) {
                dst[k] = DFlashLogitCand{ wv, wid };
            }
            if (lane == wlane && wid != 0xFFFFFFFFu) {
                mv_a[b_s] = -INFINITY;
                mi_a[b_s] = 0xFFFFFFFFu;
                b_v = -INFINITY;
                b_s = 0u;
                b_i = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const float v  = mv_a[i];
                    const uint  id = mi_a[i];
                    if (v > b_v || (v == b_v && id < b_i && id != 0xFFFFFFFFu)) {
                        b_v = v;
                        b_s = i;
                        b_i = id;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 11. 1-CB GPU-Resident DFlash 2 CandidateSelector (Greedy & Sampled!)
//     Executes all P=7 autoregressive codebook steps inside a single Metal CB:
//       - 1 simdgroup per candidate (TG=512 = 16 SGs -> all K=16 candidates in parallel!)
//       - Coalesced 1-byte-aligned packed_uchar4 BF16 codebook reads (zero-copy MAP_SHARED)
//       - Exact parity with CPU run_candidate_selector: repeat/presence penalties, seen_mask,
//         NaN/Inf/sentinel clamping, deterministic smallest-ID tie-breaking, top_k/top_p/0.85xT
//         sampling via bit-exact SplitMix64, and ABI-exact DFlashDraftDist output!
//     Grid: (1, 1, 1), TG: (512, 1, 1) (adapts dynamically to any multiple-of-32 tg_size)
// ============================================================================
kernel void dflash_candidate_select(
    const device uchar*           pred_cb         [[buffer(0)]], // BF16 [V, R]
    const device uchar*           succ_cb         [[buffer(1)]], // BF16 [V, R]
    const device DFlashLogitCand* topk_cands      [[buffer(2)]], // [P, K]
    const device half*            sel_h           [[buffer(3)]], // [P, R]
    const device uchar*           seen_mask       [[buffer(4)]], // optional [seen_mask_len]
    device int*                   out_token_ids   [[buffer(5)]], // [P] or [P+1] if flags & 2
    device DFlashDraftDist*       out_draft_dists [[buffer(6)]], // optional [P] if flags & 4
    constant DFlashSelectorParams& p              [[buffer(7)]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]],
    uint sg                                       [[simdgroup_index_in_threadgroup]],
    uint tg_size                                  [[threads_per_threadgroup]]
) {
    const uint P_clamped = min(p.P, 32u);
    const uint K_clamped = min(p.K, 256u);
    if (P_clamped == 0u || K_clamped == 0u || p.R == 0u || p.V == 0u) return;

    const bool sampled           = ((p.flags & 1u) != 0u) && df_is_finite_bits(p.temperature) && (p.temperature > 0.0f);
    const bool write_anchor_at_0 = ((p.flags & 2u) != 0u);
    const bool write_draft_dists = ((p.flags & 4u) != 0u);
    const bool has_seen_mask     = ((p.flags & 8u) != 0u);
    const bool has_fixed_mask    = ((p.flags & 16u) != 0u);

    const float rp = (df_is_finite_bits(p.repeat_penalty) && p.repeat_penalty > 0.0f) ? p.repeat_penalty : 1.0f;
    const float pp = df_is_finite_bits(p.presence_penalty) ? p.presence_penalty : 0.0f;
    const bool  has_pen = (pp != 0.0f || rp != 1.0f);

    const uint nsg = max(1u, tg_size >> 5);

    // 8.13 KiB total TG SRAM (0 thread-local spill arrays, 0 bank conflicts on s_v_e/s_v_o!)
    threadgroup float s_v_e[512];
    threadgroup float s_v_o[512];
    threadgroup float s_scores[256];
    threadgroup uint  s_ids[256];
    threadgroup uint  s_order[256];
    threadgroup float s_probs[256];
    threadgroup uint  s_chosen[32];
    threadgroup int   s_pred;

    ulong rng_state = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32);

    if (tid == 0u) {
        s_pred = p.anchor_token;
        if (write_anchor_at_0) {
            out_token_ids[0] = p.anchor_token;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < P_clamped; ++pos) {
        // Bidirectional Inpainting: clamped positions pass fixed_tokens[pos+1] through unchanged
        // with exact q=1.0 point-mass DraftDist and update s_pred/s_chosen for downstream positions!
        const bool is_fixed = has_fixed_mask && (pos < 31u) && (((p.fixed_mask >> (pos + 1u)) & 1u) != 0u);
        if (is_fixed) {
            if (tid == 0u) {
                const int raw_ft = p.fixed_tokens[pos + 1u];
                const uint clamped_id = (raw_ft >= 0 && uint(raw_ft) < p.V) ? uint(raw_ft) : 0u;
                const uint dst_idx = write_anchor_at_0 ? (1u + pos) : pos;
                s_pred        = int(clamped_id);
                s_chosen[pos] = clamped_id;
                out_token_ids[dst_idx] = int(clamped_id);
                if (write_draft_dists) {
                    device DFlashDraftDist& dd = out_draft_dists[pos];
                    dd.count      = 1u;
                    dd.sampled_id = clamped_id;
                    dd.sampled_q  = 1.0f;
                    dd.q_top1     = 1.0f;
                    dd.alt_id[0]  = 0u;
                    dd.alt_id[1]  = 0u;
                    dd.alt_id[2]  = 0u;
                    dd.alt_count  = 0u;
                    dd.cands[0]   = DFlashLogitCand{ 1.0f, clamped_id };
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        const int  pred = s_pred;
        const uint pred_u = (pred >= 0 && uint(pred) < p.V) ? uint(pred) : 0u;
        const ulong pred_row_elem = (ulong)pred_u * p.R;
        const ulong sh_row_off    = (ulong)pos * p.R;

        // 1. Precompute v[r] = pred_cb[pred, r] * sel_h[pos, r] into conflict-free even/odd TG SRAM (R <= 1024)
        if (p.R <= 1024u) {
            const uint r_half = p.R >> 1;
            for (uint r2 = tid; r2 < r_half; r2 += tg_size) {
                const uint r = r2 << 1;
                const ushort2 pb = df_load_bf16x2(pred_cb, pred_row_elem + r);
                s_v_e[r2] = df_bf16_to_f32(pb.x) * float(sel_h[sh_row_off + r]);
                s_v_o[r2] = df_bf16_to_f32(pb.y) * float(sel_h[sh_row_off + r + 1u]);
            }
            if ((p.R & 1u) != 0u && tid == 0u) {
                const uint r = p.R - 1u;
                s_v_e[r_half] = df_bf16_to_f32(df_q4_load_u16(pred_cb, pred_row_elem + r))
                              * float(sel_h[sh_row_off + r]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Score all K candidates in parallel (1 simdgroup per candidate, 0 bank conflicts on s_v_e/s_v_o!)
        const device DFlashLogitCand* row_cands = topk_cands + (ulong)pos * p.K;
        for (uint k = sg; k < K_clamped; k += nsg) {
            const DFlashLogitCand cand = row_cands[k];
            const uint raw_id = cand.id;
            if (raw_id >= p.V || !df_is_finite_bits(cand.val)) {
                if (lane == 0u) {
                    s_scores[k] = -INFINITY;
                    s_ids[k]    = 0xFFFFFFFFu;
                }
                continue;
            }

            const ulong succ_row_elem = (ulong)raw_id * p.R;
            float acc = 0.0f;
            if (p.R <= 1024u) {
                const uint r_half = p.R >> 1;
                for (uint r2 = lane; r2 < r_half; r2 += 32u) {
                    const ushort2 sb = df_load_bf16x2(succ_cb, succ_row_elem + (r2 << 1));
                    acc = fma(s_v_e[r2], df_bf16_to_f32(sb.x),
                          fma(s_v_o[r2], df_bf16_to_f32(sb.y), acc));
                }
                if ((p.R & 1u) != 0u && lane == 0u) {
                    const uint r = p.R - 1u;
                    acc = fma(s_v_e[r_half], df_bf16_to_f32(df_q4_load_u16(succ_cb, succ_row_elem + r)), acc);
                }
            } else {
                for (uint r = lane; r < p.R; r += 32u) {
                    const float vr = df_bf16_to_f32(df_q4_load_u16(pred_cb, pred_row_elem + r))
                                   * float(sel_h[sh_row_off + r]);
                    acc = fma(vr, df_bf16_to_f32(df_q4_load_u16(succ_cb, succ_row_elem + r)), acc);
                }
            }

            const float dot = simd_sum(acc);
            if (lane == 0u) {
                float sc = cand.val + dot;
                if (has_pen) {
                    bool is_seen = (has_seen_mask && raw_id < p.seen_mask_len && seen_mask[raw_id] != 0u) ||
                                   (p.anchor_token >= 0 && raw_id == uint(p.anchor_token));
                    for (uint prev = 0u; !is_seen && prev < pos; ++prev) {
                        if (raw_id == s_chosen[prev]) {
                            is_seen = true;
                        }
                    }
                    if (is_seen) {
                        if (pp != 0.0f) sc -= pp;
                        if (rp != 1.0f) sc = (sc > 0.0f) ? (sc / rp) : (sc * rp);
                    }
                }
                s_scores[k] = sc;
                s_ids[k]    = raw_id;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. NaN/Inf/sentinel-safe greedy or top_k/top_p/0.85xT sampled selection + DraftDist
        //    Fast warp-parallel path in SG 0 for K <= 32 (parallel exp, softmax, prefix-sum top_p,
        //    and coalesced DraftDist.cands[lane] writes -> ~3x faster sampled selector!).
        if (K_clamped <= 32u) {
            if (sg == 0u) {
                const uint dst_idx = write_anchor_at_0 ? (1u + pos) : pos;
                const bool ok_lane = (lane < K_clamped) && (s_ids[lane] < p.V) && df_is_finite_bits(s_scores[lane]);
                float my_v  = ok_lane ? s_scores[lane] : -INFINITY;
                uint  my_id = ok_lane ? s_ids[lane]    : 0xFFFFFFFFu;
                const uint n_valid = simd_sum(uint(ok_lane));

                if (n_valid == 0u) {
                    if (lane == 0u) {
                        s_pred        = 0;
                        s_chosen[pos] = 0u;
                        out_token_ids[dst_idx] = 0;
                        if (write_draft_dists) {
                            device DFlashDraftDist& dd = out_draft_dists[pos];
                            dd.count      = 1u;
                            dd.sampled_id = 0u;
                            dd.sampled_q  = 1.0f;
                            dd.q_top1     = 1.0f;
                            dd.alt_id[0]  = 0u;
                            dd.alt_id[1]  = 0u;
                            dd.alt_id[2]  = 0u;
                            dd.alt_count  = 0u;
                            dd.cands[0]   = DFlashLogitCand{ 1.0f, 0u };
                        }
                    }
                } else if (!sampled) {
                    const float wv  = simd_max(ok_lane ? my_v : -FLT_MAX);
                    const uint  wid = simd_min((ok_lane && my_v == wv) ? my_id : 0xFFFFFFFFu);
                    if (lane == 0u) {
                        s_pred        = int(wid);
                        s_chosen[pos] = wid;
                        out_token_ids[dst_idx] = int(wid);
                        if (write_draft_dists) {
                            device DFlashDraftDist& dd = out_draft_dists[pos];
                            dd.count      = 1u;
                            dd.sampled_id = wid;
                            dd.sampled_q  = 1.0f;
                            dd.q_top1     = 1.0f;
                            dd.alt_id[0]  = 0u;
                            dd.alt_id[1]  = 0u;
                            dd.alt_id[2]  = 0u;
                            dd.alt_count  = 0u;
                            dd.cands[0]   = DFlashLogitCand{ 1.0f, wid };
                        }
                    }
                } else {
                    uint keep = (p.top_k > 0u && p.top_k < n_valid) ? p.top_k : n_valid;
                    float sorted_v  = ok_lane ? my_v  : -FLT_MAX;
                    uint  sorted_id = ok_lane ? my_id : 0xFFFFFFFFu;
                    if (K_clamped <= 16u) {
                        df_warp_bitonic_sort16_desc(sorted_v, sorted_id, lane);
                    } else {
                        df_warp_bitonic_sort32(sorted_v, sorted_id, lane, /*descending=*/true);
                    }

                    const float eff_temp = max(p.temperature * 0.85f, 1e-4f);
                    const float inv_t    = 1.0f / eff_temp;
                    const float top_s    = simd_broadcast(sorted_v, 0u);
                    float w = (lane < keep) ? exp((sorted_v - top_s) * inv_t) : 0.0f;
                    if (!df_is_finite_bits(w)) w = 0.0f;
                    const float sum_q = simd_sum(w);

                    float prob = 0.0f;
                    if (!(sum_q > 0.0f) || !df_is_finite_bits(sum_q)) {
                        prob = (lane == 0u) ? 1.0f : 0.0f;
                        keep = 1u;
                    } else {
                        prob = (lane < keep) ? (w * (1.0f / sum_q)) : 0.0f;
                        if (p.top_p >= 0.0f && p.top_p < 1.0f && keep > 1u) {
                            const float cum   = simd_prefix_inclusive_sum(prob);
                            const uint hit_p  = simd_min((lane < keep && cum >= p.top_p) ? (lane + 1u) : keep);
                            keep = max(1u, hit_p);
                            if (lane >= keep) prob = 0.0f;
                            const float renorm = simd_sum(prob);
                            if (!(renorm > 0.0f) || !df_is_finite_bits(renorm)) {
                                prob = (lane == 0u) ? 1.0f : 0.0f;
                                keep = 1u;
                            } else {
                                prob = (lane < keep) ? (prob * (1.0f / renorm)) : 0.0f;
                            }
                        }
                    }

                    float u = (lane == 0u) ? df_splitmix64_next_f32(rng_state) : 0.0f;
                    u = simd_broadcast(u, 0u);
                    const float acc_p    = simd_prefix_inclusive_sum(prob);
                    const uint  last_pos = simd_max((lane < keep && prob > 0.0f) ? lane : 0u);
                    const uint  hit_i    = simd_min((lane < keep && prob > 0.0f && u <= acc_p) ? lane : 32u);
                    const uint  chosen_i = (hit_i < keep) ? hit_i : last_pos;
                    const uint  chosen_id = simd_broadcast(sorted_id, ushort(chosen_i));
                    const float chosen_q  = simd_broadcast(prob,      ushort(chosen_i));
                    const float q_top1    = simd_broadcast(prob,      0u);

                    if (lane == 0u) {
                        s_pred        = int(chosen_id);
                        s_chosen[pos] = chosen_id;
                        out_token_ids[dst_idx] = int(chosen_id);
                    }
                    if (write_draft_dists) {
                        device DFlashDraftDist& dd = out_draft_dists[pos];
                        if (lane < keep) {
                            dd.cands[lane] = DFlashLogitCand{ prob, sorted_id };
                        }
                        if (lane == 0u) {
                            dd.count      = keep;
                            dd.sampled_id = chosen_id;
                            dd.sampled_q  = chosen_q;
                            dd.q_top1     = q_top1;
                            dd.alt_id[0]  = 0u;
                            dd.alt_id[1]  = 0u;
                            dd.alt_id[2]  = 0u;
                            dd.alt_count  = 0u;
                        }
                    }
                }
            }
        } else if (tid == 0u) {
            const uint dst_idx = write_anchor_at_0 ? (1u + pos) : pos;
            uint  n_valid = 0u;
            int   best    = -1;
            float max_s   = -INFINITY;
            for (uint k = 0u; k < K_clamped; ++k) {
                const uint cid = s_ids[k];
                if (cid >= p.V) continue;
                const float sc = s_scores[k];
                if (!df_is_finite_bits(sc)) continue;
                s_order[n_valid++] = k;
                if (best < 0 || sc > max_s || (sc == max_s && cid < s_ids[best])) {
                    max_s = sc;
                    best  = int(k);
                }
            }

            if (n_valid == 0u) {
                s_pred        = 0;
                s_chosen[pos] = 0u;
                out_token_ids[dst_idx] = 0;
                if (write_draft_dists) {
                    device DFlashDraftDist& dd = out_draft_dists[pos];
                    dd.count      = 1u;
                    dd.sampled_id = 0u;
                    dd.sampled_q  = 1.0f;
                    dd.q_top1     = 1.0f;
                    dd.alt_id[0]  = 0u;
                    dd.alt_id[1]  = 0u;
                    dd.alt_id[2]  = 0u;
                    dd.alt_count  = 0u;
                    dd.cands[0]   = DFlashLogitCand{ 1.0f, 0u };
                }
            } else if (!sampled) {
                const uint chosen_id = s_ids[best];
                s_pred        = int(chosen_id);
                s_chosen[pos] = chosen_id;
                out_token_ids[dst_idx] = int(chosen_id);
                if (write_draft_dists) {
                    device DFlashDraftDist& dd = out_draft_dists[pos];
                    dd.count      = 1u;
                    dd.sampled_id = chosen_id;
                    dd.sampled_q  = 1.0f;
                    dd.q_top1     = 1.0f;
                    dd.alt_id[0]  = 0u;
                    dd.alt_id[1]  = 0u;
                    dd.alt_id[2]  = 0u;
                    dd.alt_count  = 0u;
                    dd.cands[0]   = DFlashLogitCand{ 1.0f, chosen_id };
                }
            } else {
                // Insertion sort s_order[0..n_valid-1] descending by (score, -id)
                for (uint i = 1u; i < n_valid; ++i) {
                    const uint key_k  = s_order[i];
                    const float key_s = s_scores[key_k];
                    const uint key_id = s_ids[key_k];
                    uint j = i;
                    while (j > 0u) {
                        const uint prev_k = s_order[j - 1u];
                        const float ps = s_scores[prev_k];
                        const bool key_before = (key_s > ps) || (key_s == ps && key_id < s_ids[prev_k]);
                        if (!key_before) break;
                        s_order[j] = prev_k;
                        --j;
                    }
                    s_order[j] = key_k;
                }

                uint keep = (p.top_k > 0u && p.top_k < n_valid) ? p.top_k : n_valid;
                const float eff_temp = max(p.temperature * 0.85f, 1e-4f);
                const float inv_t    = 1.0f / eff_temp;
                const float top_s    = s_scores[s_order[0]];
                float sum_q = 0.0f;
                for (uint i = 0u; i < keep; ++i) {
                    float w = exp((s_scores[s_order[i]] - top_s) * inv_t);
                    if (!df_is_finite_bits(w)) w = 0.0f;
                    s_probs[i] = w;
                    sum_q += w;
                }
                if (!(sum_q > 0.0f) || !df_is_finite_bits(sum_q)) {
                    s_probs[0] = 1.0f;
                    keep = 1u;
                } else {
                    const float inv_sum = 1.0f / sum_q;
                    for (uint i = 0u; i < keep; ++i) s_probs[i] *= inv_sum;

                    if (p.top_p > 0.0f && p.top_p < 1.0f && keep > 1u) {
                        float cum = 0.0f;
                        uint keep_p = keep;
                        for (uint i = 0u; i < keep; ++i) {
                            cum += s_probs[i];
                            if (cum >= p.top_p) {
                                keep_p = i + 1u;
                                break;
                            }
                        }
                        keep = max(1u, keep_p);
                        float renorm = 0.0f;
                        for (uint i = 0u; i < keep; ++i) renorm += s_probs[i];
                        if (!(renorm > 0.0f) || !df_is_finite_bits(renorm)) {
                            s_probs[0] = 1.0f;
                            keep = 1u;
                        } else {
                            const float inv_r = 1.0f / renorm;
                            for (uint i = 0u; i < keep; ++i) s_probs[i] *= inv_r;
                        }
                    }
                }

                const float u = df_splitmix64_next_f32(rng_state);
                float acc_p = 0.0f;
                uint last_pos = 0u;
                uint chosen_i = keep;
                for (uint i = 0u; i < keep; ++i) {
                    if (s_probs[i] > 0.0f) last_pos = i;
                    acc_p += s_probs[i];
                    if (u <= acc_p && s_probs[i] > 0.0f) {
                        chosen_i = i;
                        break;
                    }
                }
                if (chosen_i >= keep) chosen_i = last_pos;

                const uint chosen_id = s_ids[s_order[chosen_i]];
                s_pred        = int(chosen_id);
                s_chosen[pos] = chosen_id;
                out_token_ids[dst_idx] = int(chosen_id);

                if (write_draft_dists) {
                    device DFlashDraftDist& dd = out_draft_dists[pos];
                    dd.count      = keep;
                    dd.sampled_id = chosen_id;
                    dd.sampled_q  = s_probs[chosen_i];
                    dd.q_top1     = s_probs[0];
                    dd.alt_id[0]  = 0u;
                    dd.alt_id[1]  = 0u;
                    dd.alt_id[2]  = 0u;
                    dd.alt_count  = 0u;
                    for (uint i = 0u; i < keep; ++i) {
                        dd.cands[i] = DFlashLogitCand{ s_probs[i], s_ids[s_order[i]] };
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 12. 1-CB DFlash-2 Bidirectional Inpainting Q4 Embed
//     Clamps positions b in [0..B-1] where ((fixed_mask >> b) & 1u) != 0u to
//     fixed_tokens[b] (position 0 is always anchor_token; unfixed positions use
//     mask_token_id) -> feeds 5L bidirectional DFlash layers -> dflash_candidate_select!
// ============================================================================
// Fused 1-CB Q4_AFFINE_G64 Inpainting Embed: resolves [anchor, MASK x k, suffix_B[0..r-1]]
// and embeds directly into FP32 out_h [B, D] (bit-exact with embed_q4_g64_f32!) + optional out_ids.
// DispatchThreads: (D, B, 1), TG: (256, 1, 1)
kernel void dflash_embed_inpaint_q4(
    const device uchar*               W       [[buffer(0)]],
    const device uchar*               S       [[buffer(1)]],
    const device uchar*               B_bias  [[buffer(2)]],
    device float*                     out_h   [[buffer(3)]],
    device int*                       out_ids [[buffer(4)]],
    constant DFlashInpaintIdsParams&  p       [[buffer(5)]],
    uint2 gid                                 [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.D || row >= p.B || row >= 32u) return;

    int raw = (row == 0u) ? p.anchor_token
            : ((((p.fixed_mask >> row) & 1u) != 0u) ? p.fixed_tokens[row] : p.mask_token_id);
    const uint tok = (raw >= 0 && uint(raw) < p.V) ? uint(raw) : 0u;
    if (col == 0u && p.write_ids != 0u) {
        out_ids[row] = int(tok);
    }

    const uint KW        = p.D >> 3;
    const uint KG        = p.D >> 6;
    const uint w_idx     = col >> 3;
    const uint nib_shift = (col & 7u) * 4u;
    const uint g_idx     = col >> 6;

    const uint  word = df_q4_load_u32(W, (ulong)tok * KW + w_idx);
    const float q    = float((word >> nib_shift) & 15u);
    const float sc   = df_bf16_to_f32(df_q4_load_u16(S,      (ulong)tok * KG + g_idx));
    const float bi   = df_bf16_to_f32(df_q4_load_u16(B_bias, (ulong)tok * KG + g_idx));
    out_h[(ulong)row * p.D + col] = fma(q, sc, bi);
}

// ============================================================================
// 13. Fused kernel_projection (Q4_AFFINE_G64 [4*G, D]) + Stage-0 conv_prepare
//     Each TG owns 2 conv groups (8 rows: 4 stage/tap x 2 groups -> TN=1, KS=8, 2.4 KiB SRAM).
//     Grid: (ceil_div(G, 2), 1, 1) = 160 TGs (4x occupancy vs old 40-TG QMM!), TG: (256, 1, 1)
//     Eliminates 10 dispatches + 10 full barriers per DFlash draft round!
// ============================================================================
kernel void dflash_kernel_proj_conv_prep_f16(
    const device uchar*                  W       [[buffer(0)]],
    const device uchar*                  S       [[buffer(1)]],
    const device uchar*                  B       [[buffer(2)]],
    const device half*                   base_k  [[buffer(3)]], // [2, 2, D]
    const device half*                   X       [[buffer(4)]], // [M, D]
    device float*                        dyn_out [[buffer(5)]], // [M, 4*G]
    device half*                         Y       [[buffer(6)]], // [M, D]
    constant DFlashKernelProjConvParams& p       [[buffer(7)]],
    uint  tgid                                   [[threadgroup_position_in_grid]],
    uint  tid                                    [[thread_index_in_threadgroup]],
    uint  lane                                   [[thread_index_in_simdgroup]],
    uint  sg                                     [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint KS = 8u;

    const uint g0 = tgid * 2u;
    if (g0 >= p.G || p.M == 0u || p.M > 8u) return;

    const uint D  = p.D;
    const uint KW = D >> 3;
    const uint KG = D >> 6;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u); // 0..7 -> (grp_loc in 0..1, st_tap in 0..3)
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    const uint fm_grp = g0 + (fm >> 2);
    const uint fm_st  = fm & 3u;
    const uint orig_n = (fm_grp < p.G) ? (fm_st * p.G + fm_grp) : 0u;

    float ct0 = 0.0f;
    float ct1 = 0.0f;

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * D;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * D;

    const bool aligned_q4 = ((p.aligned_q4 & 1u) != 0u);
    const device uint2*  W_u2  = (const device uint2*)W;
    const device ushort* S_u16 = (const device ushort*)S;
    const device ushort* B_u16 = (const device ushort*)B;
    const uint KW2 = KW >> 1;

    for (uint g = sg; g < KG; g += KS) {
        uint2 wq;
        float sc, bi_raw;
        if (aligned_q4) {
            wq     = W_u2[(ulong)orig_n * KW2 + 4u * g + b];
            sc     = df_bf16_to_f32(S_u16[(ulong)orig_n * KG + g]);
            bi_raw = df_bf16_to_f32(B_u16[(ulong)orig_n * KG + g]);
        } else {
            wq     = df_q4_load_u32x2(W, (ulong)orig_n * KW + 8u * g + 2u * b);
            sc     = df_bf16_to_f32(df_q4_load_u16(S, (ulong)orig_n * KG + g));
            bi_raw = df_bf16_to_f32(df_q4_load_u16(B, (ulong)orig_n * KG + g));
        }

        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        const float bi = bi_raw - 1024.0f * sc;
        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            const uint wv = (i == 0u) ? wq.x : wq.y;
            #pragma clang loop unroll(full)
            for (uint tt = 0u; tt < 4u; ++tt) {
                simdgroup_half8x8 A;
                half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                A.thread_elements()[0] = h.x;
                A.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
            }
        }
        ct0 = fma(sc, C.thread_elements()[0], fma(bi, s0, ct0));
        ct1 = fma(sc, C.thread_elements()[1], fma(bi, s1, ct1));
    }

    threadgroup float red[KS][8][9];
    threadgroup float s_dyn[2][2][8]; // [grp_loc][tap][m] for stage 0
    red[sg][fm][fn]      = ct0;
    red[sg][fm][fn + 1u] = ct1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint row_slot = tid >> 3;      // 0..7
        const uint m        = tid & 7u;      // 0..7
        const uint grp_loc  = row_slot >> 2; // 0..1
        const uint st_tap   = row_slot & 3u; // 0..3
        const uint grp      = g0 + grp_loc;
        if (m < p.M && grp < p.G) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) acc += red[k][row_slot][m];
            dyn_out[(ulong)m * (4ul * p.G) + (ulong)st_tap * p.G + grp] = acc;
            if (st_tap < 2u) {
                s_dyn[grp_loc][st_tap][m] = acc;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_start = g0 * p.group_size;
    const uint c_end   = min(D, (g0 + 2u) * p.group_size);
    if (p.group_size == 16u && c_start + 32u <= D) {
        const uint m = sg;
        if (m < p.M) {
            const uint grp_loc = lane >> 4;
            const uint c       = c_start + lane;
            const float k0     = float(base_k[c])     + s_dyn[grp_loc][0][m];
            const float k1     = float(base_k[D + c]) + s_dyn[grp_loc][1][m];
            const float cur    = float(X[(ulong)m * D + c]);
            const float prev   = (m > 0u) ? float(X[(ulong)(m - 1u) * D + c]) : 0.0f;
            Y[(ulong)m * D + c] = half(fma(cur, k0, prev * k1));
        }
    } else {
        const uint n_ch = c_end - c_start;
        const uint total_el = p.M * n_ch;
        for (uint idx = tid; idx < total_el; idx += 256u) {
            const uint m       = idx / n_ch;
            const uint c       = c_start + (idx - m * n_ch);
            const uint grp_loc = (c / p.group_size) - g0;
            const float k0     = float(base_k[c])     + s_dyn[grp_loc][0][m];
            const float k1     = float(base_k[D + c]) + s_dyn[grp_loc][1][m];
            const float cur    = float(X[(ulong)m * D + c]);
            const float prev   = (m > 0u) ? float(X[(ulong)(m - 1u) * D + c]) : 0.0f;
            Y[(ulong)m * D + c] = half(fma(cur, k0, prev * k1));
        }
    }
}

// ============================================================================
// 14. Unified 1-Grid Fused Q4_AFFINE_G64 Q+K+V (or KV-only when N_q == 0) GEMM
//     Shares single X [M, K_in] across Q, K, V in one dispatch -> eliminates 10
//     QMM dispatches/round & 32-TG K/V tail waves! (9.0 KiB SRAM -> 2 TGs/core)
//     Grid: (tiles_q + tiles_k + tiles_v, 1, 1), TG: (256, 1, 1)
// ============================================================================
template<uint KS, bool STREAM_T>
inline void dflash_qkv_fused_q4_f16x_impl(
    const device uchar*          Wq, const device uchar* Sq, const device uchar* Bq,
    const device uchar*          Wk, const device uchar* Sk, const device uchar* Bk,
    const device uchar*          Wv, const device uchar* Sv, const device uchar* Bv,
    const device half*           X,
    device float*                Yq, device float* Yk, device float* Yv,
    constant DFlashQkvFusedParams& p,
    uint  tgid, uint lane, uint sg,
    threadgroup float (&red)[KS][4][8][9]
) {
    constexpr uint TN = 4u;

    if (p.M == 0u || p.M > 8u) return;

    const device uchar* W;
    const device uchar* S;
    const device uchar* B;
    device float*       Y;
    uint n0;
    uint N_cur;
    bool aligned_q4;

    if (tgid < p.tiles_q) {
        W = Wq; S = Sq; B = Bq; Y = Yq;
        n0 = tgid * 32u;
        N_cur = p.N_q;
        aligned_q4 = ((p.aligned_mask & 1u) != 0u);
    } else if (tgid < p.tiles_q + p.tiles_k) {
        W = Wk; S = Sk; B = Bk; Y = Yk;
        n0 = (tgid - p.tiles_q) * 32u;
        N_cur = p.N_k;
        aligned_q4 = ((p.aligned_mask & 2u) != 0u);
    } else {
        const uint tv = tgid - p.tiles_q - p.tiles_k;
        if (tv >= p.tiles_v) return;
        W = Wv; S = Sv; B = Bv; Y = Yv;
        n0 = tv * 32u;
        N_cur = p.N_v;
        aligned_q4 = ((p.aligned_mask & 4u) != 0u);
    }
    if (n0 >= N_cur) return;

    const uint K_in = p.K_in;
    const uint KW   = K_in >> 3;
    const uint KG   = K_in >> 6;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        const uint gn = n0 + 8u * t + fm;
        orig_n[t] = (gn < N_cur) ? gn : 0u;
    }

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K_in;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K_in;

    const device uint2*  W_u2  = (const device uint2*)W;
    const device ushort* S_u16 = (const device ushort*)S;
    const device ushort* B_u16 = (const device ushort*)B;
    const uint KW2 = KW >> 1;

    for (uint g = sg; g < KG; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        if (!STREAM_T) {
            if (aligned_q4) {
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < TN; ++t) {
                    const uint n = orig_n[t];
                    wqs[t] = W_u2[(ulong)n * KW2 + 4u * g + b];
                    scs[t] = df_bf16_to_f32(S_u16[(ulong)n * KG + g]);
                    bis[t] = df_bf16_to_f32(B_u16[(ulong)n * KG + g]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < TN; ++t) {
                    const uint n = orig_n[t];
                    wqs[t] = df_q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
                    scs[t] = df_bf16_to_f32(df_q4_load_u16(S, (ulong)n * KG + g));
                    bis[t] = df_bf16_to_f32(df_q4_load_u16(B, (ulong)n * KG + g));
                }
            }
        }

        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float4 fa = float4(a0) + float4(a1);
        float4 fc = float4(c0) + float4(c1);
        float s0 = (fa.x + fa.y) + (fa.z + fa.w);
        float s1 = (fc.x + fc.y) + (fc.z + fc.w);
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint2 wq;
            float sc, bi;
            if (STREAM_T) {
                const uint n = orig_n[t];
                if (aligned_q4) {
                    wq = W_u2[(ulong)n * KW2 + 4u * g + b];
                    sc = df_bf16_to_f32(S_u16[(ulong)n * KG + g]);
                    bi = df_bf16_to_f32(B_u16[(ulong)n * KG + g]) - 1024.0f * sc;
                } else {
                    wq = df_q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
                    sc = df_bf16_to_f32(df_q4_load_u16(S, (ulong)n * KG + g));
                    bi = df_bf16_to_f32(df_q4_load_u16(B, (ulong)n * KG + g)) - 1024.0f * sc;
                }
            } else {
                wq = wqs[t];
                sc = scs[t];
                bi = bis[t] - 1024.0f * sc;
            }
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm][fn]      = ct[t][0];
        red[sg][t][fm][fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = sg; m < p.M; m += KS) {
        const uint gn = n0 + lane;
        if (gn < N_cur) {
            const uint t_col = lane >> 3;
            const uint r_col = lane & 7u;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) acc += red[k][t_col][r_col][m];
            Y[(ulong)m * N_cur + gn] = acc;
        }
    }
}

kernel void dflash_qkv_fused_q4_f16x(
    const device uchar*          Wq [[buffer(0)]],
    const device uchar*          Sq [[buffer(1)]],
    const device uchar*          Bq [[buffer(2)]],
    const device uchar*          Wk [[buffer(3)]],
    const device uchar*          Sk [[buffer(4)]],
    const device uchar*          Bk [[buffer(5)]],
    const device uchar*          Wv [[buffer(6)]],
    const device uchar*          Sv [[buffer(7)]],
    const device uchar*          Bv [[buffer(8)]],
    const device half*           X  [[buffer(9)]],  // [M, K_in]
    device float*                Yq [[buffer(10)]], // [M, N_q]
    device float*                Yk [[buffer(11)]], // [M, N_k]
    device float*                Yv [[buffer(12)]], // [M, N_v]
    constant DFlashQkvFusedParams& p [[buffer(13)]],
    uint  tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[8][4][8][9];
    if (df_is_apple7()) {
        dflash_qkv_fused_q4_f16x_impl<8u, true>(Wq, Sq, Bq, Wk, Sk, Bk, Wv, Sv, Bv, X, Yq, Yk, Yv, p, tgid, lane, sg, red);
    } else {
        dflash_qkv_fused_q4_f16x_impl<8u, false>(Wq, Sq, Bq, Wk, Sk, Bk, Wv, Sv, Bv, X, Yq, Yk, Yv, p, tgid, lane, sg, red);
    }
}

// ============================================================================
// 15. Fused o_proj (Q4_AFFINE_G64) + Stage-1 conv_finish + Residual Add + part_sq
//     Eliminates buf_df_o_ DRAM round-trip completely! Feeds dflash_rmsnorm_apply_f16.
//     Total TG SRAM: 9,216 + 1,056 = 10,272 B (10.03 KiB <= 16 KiB -> 2 TGs/core!)
//     Grid: (ceil_div(D, 32), 1, 1) = 160 TGs, TG: (256, 1, 1) [Apple7: (128, 1, 1)]
// ============================================================================
template<uint KS, bool STREAM_T>
inline void dflash_o_proj_conv_fin_add_f16x_impl(
    const device uchar*             W,
    const device uchar*             S,
    const device uchar*             B,
    const device half*              X,
    const device float*             dyn,
    const device half*              base_k,
    device float*                   h,
    device float*                   part_sq,
    constant DFlashOProjConvParams& p,
    uint  tgid, uint lane, uint sg,
    threadgroup float (&red)[KS][4][8][9],
    threadgroup float (&s_o)[8][33]
) {
    constexpr uint TN = 4u;

    const uint n0 = tgid * 32u;
    if (n0 >= p.D || p.M == 0u || p.M > 8u) return;

    const uint K_in = p.K_in;
    const uint KW   = K_in >> 3;
    const uint KG   = K_in >> 6;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        const uint gn = n0 + 8u * t + fm;
        orig_n[t] = (gn < p.D) ? gn : 0u;
    }

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K_in;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K_in;

    const bool aligned_q4 = ((p.aligned_q4 & 1u) != 0u);
    const device uint2*  W_u2  = (const device uint2*)W;
    const device ushort* S_u16 = (const device ushort*)S;
    const device ushort* B_u16 = (const device ushort*)B;
    const uint KW2 = KW >> 1;

    for (uint g = sg; g < KG; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        if (!STREAM_T) {
            if (aligned_q4) {
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < TN; ++t) {
                    const uint n = orig_n[t];
                    wqs[t] = W_u2[(ulong)n * KW2 + 4u * g + b];
                    scs[t] = df_bf16_to_f32(S_u16[(ulong)n * KG + g]);
                    bis[t] = df_bf16_to_f32(B_u16[(ulong)n * KG + g]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < TN; ++t) {
                    const uint n = orig_n[t];
                    wqs[t] = df_q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
                    scs[t] = df_bf16_to_f32(df_q4_load_u16(S, (ulong)n * KG + g));
                    bis[t] = df_bf16_to_f32(df_q4_load_u16(B, (ulong)n * KG + g));
                }
            }
        }

        const uint kx = 64u * g + 16u * sb + 4u * se;
        const half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        const half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        const half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        const half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float4 fa = float4(a0) + float4(a1);
        float4 fc = float4(c0) + float4(c1);
        float s0 = (fa.x + fa.y) + (fa.z + fa.w);
        float s1 = (fc.x + fc.y) + (fc.z + fc.w);
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint2 wq;
            float sc, bi;
            if (STREAM_T) {
                const uint n = orig_n[t];
                if (aligned_q4) {
                    wq = W_u2[(ulong)n * KW2 + 4u * g + b];
                    sc = df_bf16_to_f32(S_u16[(ulong)n * KG + g]);
                    bi = df_bf16_to_f32(B_u16[(ulong)n * KG + g]) - 1024.0f * sc;
                } else {
                    wq = df_q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
                    sc = df_bf16_to_f32(df_q4_load_u16(S, (ulong)n * KG + g));
                    bi = df_bf16_to_f32(df_q4_load_u16(B, (ulong)n * KG + g)) - 1024.0f * sc;
                }
            } else {
                wq = wqs[t];
                sc = scs[t];
                bi = bis[t] - 1024.0f * sc;
            }
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                const uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    half2 h_q = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h_q.x;
                    A.thread_elements()[1] = h_q.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < TN; ++t) {
        red[sg][t][fm][fn]      = ct[t][0];
        red[sg][t][fm][fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = n0 + lane;
    for (uint m = sg; m < p.M; m += KS) {
        float o_val = 0.0f;
        if (c < p.D) {
            const uint t_col = lane >> 3;
            const uint r_col = lane & 7u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) o_val += red[k][t_col][r_col][m];
        }
        s_o[m][lane] = o_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = sg; m < p.M; m += KS) {
        float sq_lane = 0.0f;
        if (c < p.D) {
            const uint G = p.D / p.group_size;
            const uint g = c / p.group_size;
            const ulong dyn_base = ((ulong)m * 4ul + (ulong)p.stage * 2ul) * G;
            const ulong bk_base  = (ulong)p.stage * 2ul * p.D;
            const float k0   = float(base_k[bk_base + c])       + dyn[dyn_base + g];
            const float k1   = float(base_k[bk_base + p.D + c]) + dyn[dyn_base + G + g];
            const float cur  = s_o[m][lane];
            const float prev = (m > 0u) ? s_o[m - 1u][lane] : 0.0f;
            const ulong hoff = (ulong)m * p.D + c;
            const float hnew = h[hoff] + fma(cur, k0, prev * k1);
            h[hoff] = hnew;
            sq_lane = hnew * hnew;
        }
        const float tile_sq = simd_sum(sq_lane);
        if (lane == 0u) {
            part_sq[(ulong)m * p.num_tiles + tgid] = tile_sq;
        }
    }
}

kernel void dflash_o_proj_conv_fin_add_f16x(
    const device uchar*             W       [[buffer(0)]],
    const device uchar*             S       [[buffer(1)]],
    const device uchar*             B       [[buffer(2)]],
    const device half*              X       [[buffer(3)]], // attn_out [M, K_in]
    const device float*             dyn     [[buffer(4)]], // [M, 4*G]
    const device half*              base_k  [[buffer(5)]], // [2, 2, D]
    device float*                   h       [[buffer(6)]], // [M, D] in-place residual +=
    device float*                   part_sq [[buffer(7)]], // [M, num_tiles]
    constant DFlashOProjConvParams& p       [[buffer(8)]],
    uint  tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sg                                [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_o[8][33];
    threadgroup float red[8][4][8][9];
    if (df_is_apple7()) {
        dflash_o_proj_conv_fin_add_f16x_impl<8u, true>(W, S, B, X, dyn, base_k, h, part_sq, p, tgid, lane, sg, red, s_o);
    } else {
        dflash_o_proj_conv_fin_add_f16x_impl<8u, false>(W, S, B, X, dyn, base_k, h, part_sq, p, tgid, lane, sg, red, s_o);
    }
}

// ============================================================================
// 16. High-Occupancy (160-TG) Split-K Reduce (1x partY read!) + Conv Finish + Residual Add
//     Eliminates 8-TG core starvation AND cuts partY reads 2x vs dflash_sk_reduce_conv_fin_norm_f16!
//     Feeds dflash_rmsnorm_apply_f16. Grid: (ceil_div(D, 32), 1, 1), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_sk_reduce_conv_fin_add_p1(
    const device float*             partY   [[buffer(0)]], // [sk, M, D]
    const device float*             dyn     [[buffer(1)]], // [M, 4*G]
    const device half*              base_k  [[buffer(2)]], // [2, 2, D]
    device float*                   h       [[buffer(3)]], // [M, D] in-place residual +=
    device float*                   part_sq [[buffer(4)]], // [M, num_tiles]
    constant DFlashSkConvAddParams& p       [[buffer(5)]],
    uint  tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tgid * 32u;
    if (n0 >= p.D || p.M == 0u || p.M > 8u || p.sk == 0u) return;

    threadgroup float s_o[8][33];
    const ulong total = (ulong)p.M * p.D;
    const uint  c     = n0 + lane;

    if (sg < p.M) {
        float cur = 0.0f;
        if (c < p.D) {
            const ulong row_c = (ulong)sg * p.D + c;
            for (uint k = 0u; k < p.sk; ++k) {
                cur += partY[(ulong)k * total + row_c];
            }
        }
        s_o[sg][lane] = cur;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < p.M) {
        float sq_lane = 0.0f;
        if (c < p.D) {
            const uint G = p.D / p.group_size;
            const uint g = c / p.group_size;
            const ulong dyn_base = ((ulong)sg * 4ul + (ulong)p.stage * 2ul) * G;
            const ulong bk_base  = (ulong)p.stage * 2ul * p.D;
            const float k0   = float(base_k[bk_base + c])       + dyn[dyn_base + g];
            const float k1   = float(base_k[bk_base + p.D + c]) + dyn[dyn_base + G + g];
            const float cur  = s_o[sg][lane];
            const float prev = (sg > 0u) ? s_o[sg - 1u][lane] : 0.0f;
            const ulong hoff = (ulong)sg * p.D + c;
            const float hnew = h[hoff] + fma(cur, k0, prev * k1);
            h[hoff] = hnew;
            sq_lane = hnew * hnew;
        }
        const float tile_sq = simd_sum(sq_lane);
        if (lane == 0u) {
            part_sq[(ulong)sg * p.num_tiles + tgid] = tile_sq;
        }
    }
}

// ============================================================================
// 17. High-Occupancy (160-TG even at M=1!) Split-K Reduce + part_sq for fc Context Commit
//     Replaces 1..8-TG dflash_sk_reduce_rmsnorm_f16; feeds dflash_rmsnorm_apply_f16!
//     Grid: (ceil_div(D, 32), ceil_div(M, 8), 1), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_sk_reduce_sq_p1(
    const device float*        partY   [[buffer(0)]], // [sk, M, D]
    device float*              tmp_h   [[buffer(1)]], // [M, D]
    device float*              part_sq [[buffer(2)]], // [M, num_tiles]
    constant DFlashSkSqParams& p       [[buffer(3)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sg                           [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y * 8u + sg;
    if (m >= p.M || tgid.x >= p.num_tiles || p.sk == 0u) return;

    const ulong total = (ulong)p.M * p.D;
    const uint  c     = tgid.x * 32u + lane;
    float sq_lane = 0.0f;
    if (c < p.D) {
        const ulong row_c = (ulong)m * p.D + c;
        float acc = 0.0f;
        for (uint k = 0u; k < p.sk; ++k) {
            acc += partY[(ulong)k * total + row_c];
        }
        tmp_h[row_c] = acc;
        sq_lane = acc * acc;
    }
    const float tile_sq = simd_sum(sq_lane);
    if (lane == 0u) {
        part_sq[(ulong)m * p.num_tiles + tgid.x] = tile_sq;
    }
}

// ============================================================================
// 18. High-Occupancy Parallel Standard Qwen3 RMSNorm Apply (NO +1.0!)
//     Consumes L2-hot part_sq [M, num_tiles] from Kernels 15/16/17 -> 140..160 TGs (20x occupancy!).
//     Grid: (ceil_div(D, 256), M - norm_row_start, 1), TG: (256, 1, 1)
// ============================================================================
kernel void dflash_rmsnorm_apply_f16(
    const device float*              H       [[buffer(0)]], // [M, D]
    const device float*              part_sq [[buffer(1)]], // [M, num_tiles]
    const device half*               W       [[buffer(2)]], // [D] FP16 (NO +1.0!)
    device half*                     Y       [[buffer(3)]], // [M - norm_row_start, D] FP16
    constant DFlashRmsNormApplyParams& p     [[buffer(4)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint  tid                                [[thread_index_in_threadgroup]],
    uint2 tg_size                            [[threads_per_threadgroup]]
) {
    const uint dst_row = tgid.y;
    const uint src_row = p.norm_row_start + dst_row;
    if (src_row >= p.M) return;

    const uint tgs = tg_size.x;
    const device float* psq = part_sq + (ulong)src_row * p.num_tiles;
    float sq = 0.0f;
    for (uint i = tid; i < p.num_tiles; i += tgs) {
        sq += psq[i];
    }

    sq = simd_sum(sq);
    threadgroup float smem[32];
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const uint nsg  = tgs >> 5;
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float tot = (lane < nsg) ? smem[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = smem[0];

    const uint c = tgid.x * tgs + tid;
    if (c < p.D) {
        Y[(ulong)dst_row * p.D + c] = half(H[(ulong)src_row * p.D + c] * inv_rms * float(W[c]));
    }
}
