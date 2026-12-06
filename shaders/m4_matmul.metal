#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "rawmetal_math.h"
#include "rawmetal_abi.h"
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Metal 4.0 (MTLLanguageVersion4_0) Q4_AFFINE_G64 Tiled Prefill GEMM Kernels
// Powered by mpp::tensor_ops::matmul2d (Apple10 / M5 GPU Neural Accelerators,
// with automatic Apple9 / M4 Metal 4 compatibility).
//
// Drop-in ABI equivalents of shaders/common.metal:
//   - qmm_q4_g64_tiled_f16x_m4            (replaces qmm_q4_g64_tiled_f16x)
//   - qmm_q4_g64_swiglu_f16x_m4           (replaces qmm_q4_g64_swiglu_f16x)
//   - qmm_q4_g64_tiled_lmhead_max_f16x_m4 (replaces qmm_q4_g64_tiled_lmhead_max_f16x)
//
// Identical buffer bindings, dispatch grids, TG size (128 = 4 simdgroups),
// QmmParams / ArgmaxOut structs, FC_Q4_ALIGNED16(30) specialization constant,
// and exact C-01 dequantization (never folds -1024.0h * sc_h in FP16).
// ============================================================================

constant bool FC_Q4_ALIGNED16 [[function_constant(30)]];

inline ushort q4_load_u16(const device uchar* base, ulong elem_idx) {
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return ((const device ushort*)base)[elem_idx];
    }
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (elem_idx << 1))));
}

inline uint q4_load_u32(const device uchar* base, ulong word_idx) {
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint*)(base + (word_idx << 2));
    }
    return as_type<uint>(uchar4(*(const device packed_uchar4*)(base + (word_idx << 2))));
}

inline uint2 q4_load_u32x2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint2*)p;
    }
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    return uint2(w0, w1);
}

inline uint4 q4_load_u32x4(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    if (is_function_constant_defined(FC_Q4_ALIGNED16) && FC_Q4_ALIGNED16) {
        return *(const device uint4*)p;
    }
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    uint w2 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8)));
    uint w3 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12)));
    return uint4(w0, w1, w2, w3);
}

inline uint4 q4_load_u32x4_tail(const device uchar* base, ulong w_row, uint wi, uint KW) {
    return uint4(
        (wi + 0u < KW) ? q4_load_u32(base, w_row + wi + 0u) : 0u,
        (wi + 1u < KW) ? q4_load_u32(base, w_row + wi + 1u) : 0u,
        (wi + 2u < KW) ? q4_load_u32(base, w_row + wi + 2u) : 0u,
        (wi + 3u < KW) ? q4_load_u32(base, w_row + wi + 3u) : 0u);
}

// Helper: load 32 contiguous FP16 activations for one thread into threadgroup half4[8]
inline void m4_load_x32(
    const device half* x_base,
    threadgroup half4* sa_dst,
    uint               k_a,
    uint               K,
    bool               gm_ok
) {
    if (gm_ok && k_a + 32u <= K && (K & 3u) == 0u) {
        const device half4* xp = (const device half4*)(x_base + k_a);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sa_dst[i] = xp[i];
    } else if (gm_ok && k_a < K) {
        const device half* xp = x_base + k_a;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint b0 = k_a + i * 4u;
            sa_dst[i] = half4(
                (b0 + 0u < K) ? xp[i * 4u + 0u] : half(0.0h),
                (b0 + 1u < K) ? xp[i * 4u + 1u] : half(0.0h),
                (b0 + 2u < K) ? xp[i * 4u + 2u] : half(0.0h),
                (b0 + 3u < K) ? xp[i * 4u + 3u] : half(0.0h));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sa_dst[i] = half4(0.0h);
    }
}

// Helper: load & C-01-dequantize 32 Q4 nibbles (1 uint4 = 1/2 group-64) into threadgroup half4[8]
inline void m4_dequant_w32(
    const device uchar* W,
    const device uchar* S,
    const device uchar* B,
    threadgroup half4*  sb_dst,
    ulong               w_row,
    ulong               s_row,
    uint                k0,
    uint                h_idx,
    uint                KW,
    uint                K,
    bool                gn_ok
) {
    const uint k_b = k0 + h_idx * 32u;
    if (gn_ok && k_b < K) {
        const uint g  = k0 >> 6;
        const uint wi = (k0 >> 3) + h_idx * 4u;
        const half2 sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row + g))));
        const half2 bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row + g))));
        const uint4 uq = (k_b + 32u <= K)
            ? q4_load_u32x4(W, w_row + wi)
            : q4_load_u32x4_tail(W, w_row, wi, KW);
        const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            const uint u = ws[w];
            // Exact C-01 dequant: subtract 1024.0h BEFORE multiplying by sc_h!
            const half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            half4 v0 = half4(h0.x, h1.x, h2.x, h3.x);
            half4 v1 = half4(h0.y, h1.y, h2.y, h3.y);
            if (k_b + w * 8u + 8u > K) {
                const uint kb = k_b + w * 8u;
                v0 = half4((kb + 0u < K) ? v0.x : half(0.0h), (kb + 1u < K) ? v0.y : half(0.0h),
                           (kb + 2u < K) ? v0.z : half(0.0h), (kb + 3u < K) ? v0.w : half(0.0h));
                v1 = half4((kb + 4u < K) ? v1.x : half(0.0h), (kb + 5u < K) ? v1.y : half(0.0h),
                           (kb + 6u < K) ? v1.z : half(0.0h), (kb + 7u < K) ? v1.w : half(0.0h));
            }
            sb_dst[w * 2u + 0u] = v0;
            sb_dst[w * 2u + 1u] = v1;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) sb_dst[i] = half4(0.0h);
    }
}

// ============================================================================
// 1. qmm_q4_g64_tiled_f16x_m4 (BM=64, BN=64, BK=64, 16,384 B exact, 4 SGs)
//    Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_f16x_m4(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
) {
    // Column-blocked L2 tile swizzling (GROUP_M=8)
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint m0 = m_tile * 64u;
    const uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 16,384 bytes exact (8,192 + 8,192) -> fits 2 TGs/core on 32 KiB TG SRAM
    threadgroup half sA[64][64];
    threadgroup half sB[64][64];

    const uint r_loc = tid >> 1;    // 0..63
    const uint h_idx = tid & 1u;    // 0..1 (2 threads/row x 32 elems = 64)
    const uint c_blk = h_idx * 32u; // 0 or 32

    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(&sA[0][0], extents<int32_t, 64, 64>());
    tB_t tB(&sB[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, p.K, gm_ok);
        m4_dequant_w32(W, S, B, sb_dst, w_row, s_row, k0, h_idx, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                const ulong off = (ulong)gm * p.N + gn;
                const float v = cT[i];
                Y[off] = p.add_residual ? (Y[off] + v) : v;
            }
        }
    }
}

// ============================================================================
// 2. qmm_q4_g64_swiglu_f16x_m4 (BM=64, BN=32, BK=64, 16,384 B exact, 4 SGs)
//    Grid: (ceil_div(N, 32), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_swiglu_f16x_m4(
    const device uchar*  Wg    [[buffer(0)]],
    const device uchar*  Sg    [[buffer(1)]],
    const device uchar*  Bg    [[buffer(2)]],
    const device uchar*  Wu    [[buffer(3)]],
    const device uchar*  Su    [[buffer(4)]],
    const device uchar*  Bu    [[buffer(5)]],
    const device half*   X     [[buffer(6)]],
    device half*         Y     [[buffer(7)]],
    constant QmmParams&  p     [[buffer(8)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint m0 = m_tile * 64u;
    const uint n0 = n_tile * 32u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 16,384 bytes exact (8,192 + 4,096 + 4,096) -> fits 2 TGs/core on 32 KiB TG SRAM
    threadgroup half sA[64][64];
    threadgroup half sBg[32][64];
    threadgroup half sBu[32][64];

    const uint ar    = tid >> 1;      // 0..63
    const uint ah    = tid & 1u;      // 0..1
    const uint ac    = ah * 32u;      // 0 or 32
    const uint gm_ld = m0 + ar;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    const bool is_u  = (tid >= 64u);
    const uint btid  = tid & 63u;
    const uint br    = btid >> 1;     // 0..31
    const uint bh    = btid & 1u;     // 0..1
    const uint bc    = bh * 32u;      // 0 or 32
    const uint gn_ld = n0 + br;
    const bool gn_ok = gn_ld < p.N;
    const device uchar* Wp = is_u ? Wu : Wg;
    const device uchar* Sp = is_u ? Su : Sg;
    const device uchar* Bp = is_u ? Bu : Bg;
    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
    threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[br][bc] : &sBg[br][bc]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    tA_t tA(&sA[0][0],   extents<int32_t, 64, 64>());
    tB_t tBg(&sBg[0][0], extents<int32_t, 64, 32>());
    tB_t tBu(&sBu[0][0], extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            agT[i] = 0.0f;
            auT[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + ac, p.K, gm_ok);
        m4_dequant_w32(Wp, Sp, Bp, sb_dst, w_row, s_row, k0, bh, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tBg, agT);
        op.run(tA, tBu, auT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            auto idx = agT.get_multidimensional_index(i);
            const uint gn = n0 + uint(idx[0]);
            const uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                Y[(ulong)gm * p.N + gn] = clamp_f16(silu_f32(agT[i]) * auT[i]);
            }
        }
    }
}

// ============================================================================
// 3. qmm_q4_g64_tiled_lmhead_max_f16x_m4 (BM=64, BN=64, BK=64, 16,384 B exact)
//    Single-pass fused Q4 LM-head + per-64-column row argmax (0 extra SRAM!)
//    Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_lmhead_max_f16x_m4(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device ArgmaxOut*    parts [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    const uint linear_id       = tgid.y * n_tg.x + tgid.x;
    const uint tiles_per_strip = n_tg.x * GROUP_M;
    const uint strip_id        = linear_id / tiles_per_strip;
    const uint first_m         = strip_id * GROUP_M;
    const uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    const uint rem             = linear_id - strip_id * tiles_per_strip;
    const uint n_tile          = rem / cur_gm;
    const uint m_tile          = first_m + (rem - n_tile * cur_gm);

    const uint m0 = m_tile * 64u;
    const uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    const uint KW = (p.K + 7u) >> 3;
    const uint KG = (p.K + 63u) >> 6;

    // 16,384 bytes exact: sA[64][64] + sB[64][64] during GEMM, aliased to sOut[64][64] FP32 in epilogue!
    threadgroup uint4 sMem[1024];
    threadgroup half* sA = (threadgroup half*)sMem;
    threadgroup half* sB = sA + 64u * 64u;

    const uint r_loc = tid >> 1;    // 0..63
    const uint h_idx = tid & 1u;    // 0..1
    const uint c_blk = h_idx * 32u; // 0 or 32

    const uint gm_ld = m0 + r_loc;
    const uint gn_ld = n0 + r_loc;
    const bool gm_ok = gm_ld < p.M;
    const bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    threadgroup half4* sa_dst = (threadgroup half4*)(sA + r_loc * 64u + c_blk);
    threadgroup half4* sb_dst = (threadgroup half4*)(sB + r_loc * 64u + c_blk);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(sA, extents<int32_t, 64, 64>());
    tB_t tB(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        m4_load_x32(x_base, sa_dst, k0 + c_blk, p.K, gm_ok);
        m4_dequant_w32(W, S, B, sb_dst, w_row, s_row, k0, h_idx, KW, p.K, gn_ok);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cT);
    }

    // Store FP32 tile into dead sMem (layout-independent across Apple9 & Apple10!) and reduce 2 lanes/row.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    using tO_t = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>;
    tO_t tO((threadgroup float*)sMem, extents<int32_t, 64, 64>());
    cT.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sOut = (threadgroup float*)sMem;
    const uint gm = m0 + r_loc;
    float bv = -INFINITY;
    uint  bi = 0u;
    if (gm < p.M) {
        const uint col_base = h_idx * 32u;
        threadgroup float* row_ptr = sOut + r_loc * 64u + col_base;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 32u; ++c) {
            const uint gn = n0 + col_base + c;
            if (gn < p.N) {
                const float v = row_ptr[c];
                if (is_finite_f32(v) && (v > bv || (v == bv && gn < bi))) {
                    bv = v;
                    bi = gn;
                }
            }
        }
    }
    // Adjacent lanes (2*r_loc, 2*r_loc+1) are always in the same simdgroup -> 1 warp shuffle, 0 extra barriers!
    const float ov = simd_shuffle_xor(bv, 1);
    const uint  oi = simd_shuffle_xor(bi, 1);
    if (is_finite_f32(ov) && (ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
    }
    if (h_idx == 0u && gm < p.M) {
        parts[(ulong)gm * n_tg.x + n_tile] = ArgmaxOut{bi, bv};
    }
}

// ============================================================================
// 4. Apple7-9 Metal 4.0 Two-Pass Q4_AFFINE_G64 -> FP16 + SLC-Swizzled MPP GEMM
//    Reaches 8.5-9.2 TFLOPS on M1 Max (vs 6.3-6.5 TFLOPS fused Q4) when Wh fits SLC!
// ============================================================================
struct Q4DeqMppParams {
    uint N;
    uint K;
};

struct QmmMppArgs {
    int M;
    int N;
    int K;
    int swap_xy;
};

kernel void qmm_q4_g64_to_f16(
    const device uchar*     W [[buffer(0)]],
    const device uchar*     S [[buffer(1)]],
    const device uchar*     B [[buffer(2)]],
    device half*            H [[buffer(3)]],
    constant Q4DeqMppParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col16 = gid.x; // 0 .. K/16 - 1
    const uint row   = gid.y; // 0 .. N - 1
    const uint K16   = p.K >> 4;
    if (row >= p.N || col16 >= K16) return;
    const uint g  = col16 >> 2;
    const uint KG = p.K >> 6;
    const half2 sc = half2(half(bf16_to_f32(q4_load_u16(S, (ulong)row * KG + g))));
    const half2 bi = half2(half(bf16_to_f32(q4_load_u16(B, (ulong)row * KG + g))));
    const ulong wi = ((ulong)row * K16 + col16) * 2ul;
    const uint2 uq = q4_load_u32x2(W, wi);
    const uint uq0 = uq.x;
    const uint uq1 = uq.y;
    device half4* dst = (device half4*)(H + (ulong)row * p.K + col16 * 16u);
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 2u; ++w) {
        const uint u = (w == 0u) ? uq0 : uq1;
        half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
        half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
        half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
        half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
        dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
        dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
    }
}

kernel void qmm_mpp_f16_64_64_4(
    device half*          A [[buffer(0)]],
    device half*          B [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant QmmMppArgs&  a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const int bx = a.swap_xy ? int(tg.y) : int(tg.x);
    const int by = a.swap_xy ? int(tg.x) : int(tg.y);
    tensor<device half, dextents<int32_t, 2>, tensor_inline>  tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline>  tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, by * 64);
    auto mB = tB.slice(0, bx * 64);
    auto mY = tY.slice(bx * 64, by * 64);
    op.run(mA, mB, mY);
}

kernel void qmm_mpp_f16_64_64_4_acc(
    device half*          A [[buffer(0)]],
    device half*          B [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant QmmMppArgs&  a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const int bx = a.swap_xy ? int(tg.y) : int(tg.x);
    const int by = a.swap_xy ? int(tg.x) : int(tg.y);
    tensor<device half, dextents<int32_t, 2>, tensor_inline>  tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline>  tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, by * 64);
    auto mB = tB.slice(0, bx * 64);
    auto mY = tY.slice(bx * 64, by * 64);
    op.run(mA, mB, mY);
}

// Apple10 / M5 Max NAX 128x64x4 device-tensor MPP GEMM (~64-65 TFLOPS with 4-N-tile grouped SLC swizzle!)
static inline int2 qmm_mpp_128_64_tile(constant QmmMppArgs& a, uint3 tg) {
    if (a.swap_xy == 2) {
        const int gx = (a.N + 63) >> 6;
        const int gy = (a.M + 127) >> 7;
        const int lid = int(tg.y) * gx + int(tg.x);
        constexpr int gN = 4;
        const int strip = lid / (gy * gN);
        const int rem   = lid - strip * (gy * gN);
        const int b0    = strip * gN;
        const int curN  = min(gN, gx - b0);
        const int by    = rem / curN;
        const int bx    = b0 + (rem - by * curN);
        return int2(bx, by);
    }
    return (a.swap_xy == 1) ? int2(int(tg.y), int(tg.x)) : int2(int(tg.x), int(tg.y));
}

kernel void qmm_mpp_f16_128_64_4(
    device half*          A [[buffer(0)]],
    device half*          B [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant QmmMppArgs&  a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const int2 bxy = qmm_mpp_128_64_tile(a, tg);
    const int bx = bxy.x, by = bxy.y;
    tensor<device half, dextents<int32_t, 2>, tensor_inline>  tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline>  tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(
        128, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, by * 128);
    auto mB = tB.slice(0, bx * 64);
    auto mY = tY.slice(bx * 64, by * 128);
    op.run(mA, mB, mY);
}

kernel void qmm_mpp_f16_128_64_4_acc(
    device half*          A [[buffer(0)]],
    device half*          B [[buffer(1)]],
    device float*         Y [[buffer(2)]],
    constant QmmMppArgs&  a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const int2 bxy = qmm_mpp_128_64_tile(a, tg);
    const int bx = bxy.x, by = bxy.y;
    tensor<device half, dextents<int32_t, 2>, tensor_inline>  tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline>  tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(
        128, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, by * 128);
    auto mB = tB.slice(0, bx * 64);
    auto mY = tY.slice(bx * 64, by * 128);
    op.run(mA, mB, mY);
}

kernel void qmm_mpp_f16_128_64_4_out16(
    device half*          A [[buffer(0)]],
    device half*          B [[buffer(1)]],
    device half*          Y [[buffer(2)]],
    constant QmmMppArgs&  a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const int2 bxy = qmm_mpp_128_64_tile(a, tg);
    const int bx = bxy.x, by = bxy.y;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(
        128, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, by * 128);
    auto mB = tB.slice(0, bx * 64);
    auto mY = tY.slice(bx * 64, by * 128);
    op.run(mA, mB, mY);
}

kernel void qmm_silu_mul_f16_inplace(
    device half*         g [[buffer(0)]],
    device const half*   u [[buffer(1)]],
    constant uint&       n [[buffer(2)]],
    uint gid               [[thread_position_in_grid]]
) {
    const uint i4 = gid * 4u;
    if (i4 + 4u <= n) {
        float4 gv = float4(*(device const half4*)(g + i4));
        float4 uv = float4(*(device const half4*)(u + i4));
        float4 sv = (gv / (1.0f + exp(-gv))) * uv;
        *(device half4*)(g + i4) = half4(clamp(sv, -65500.0f, 65500.0f));
    } else if (i4 < n) {
        for (uint i = i4; i < n; ++i) {
            float gv = float(g[i]);
            float uv = float(u[i]);
            g[i] = half(clamp((gv / (1.0f + exp(-gv))) * uv, -65500.0f, 65500.0f));
        }
    }
}
