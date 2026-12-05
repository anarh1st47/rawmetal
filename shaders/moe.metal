#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "rawmetal_abi.h"
#include "rawmetal_math.h"

using namespace metal;

// ============================================================================
// Apple7-optimized Sparse MoE Metal Kernels (Resident 3D & Paged Arena unified)
// Supports Qwen3.5/3.6/3.8-MoE (E <= 512, K_top <= 16, K % 64 == 0).
// ============================================================================

inline float moe_bf16_to_f32(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline float moe_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float moe_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Zero-cast 8-nibble Q4_AFFINE_G64 unpack into FP16 using exact FP16 bias 1024.0h (0x6400)
static inline void moe_q4_unpack8(uint u, half2 sc, half2 bi, thread half4& v0, thread half4& v1) {
    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    v0 = half4(h0.x, h1.x, h2.x, h3.x);
    v1 = half4(h0.y, h1.y, h2.y, h3.y);
}

// Fast 16-nibble dot product using FP16 vector FMA (2x ALU throughput on Apple7)
inline float moe_q4_dot16_fast(uint2 w2, float sc, float bi, half4 x0, half4 x1, half4 x2, half4 x3) {
    uint u0 = w2.x;
    uint u1 = w2.y;
    half4 q0 = half4(half(u0 & 0xFu), half((u0 >> 4) & 0xFu), half((u0 >> 8) & 0xFu), half((u0 >> 12) & 0xFu));
    half4 q1 = half4(half((u0 >> 16) & 0xFu), half((u0 >> 20) & 0xFu), half((u0 >> 24) & 0xFu), half((u0 >> 28) & 0xFu));
    half4 q2 = half4(half(u1 & 0xFu), half((u1 >> 4) & 0xFu), half((u1 >> 8) & 0xFu), half((u1 >> 12) & 0xFu));
    half4 q3 = half4(half((u1 >> 16) & 0xFu), half((u1 >> 20) & 0xFu), half((u1 >> 24) & 0xFu), half((u1 >> 28) & 0xFu));
    half4 prod = fma(q0, x0, fma(q1, x1, fma(q2, x2, q3 * x3)));
    half4 sumx = (x0 + x1) + (x2 + x3);
    float dq = (float(prod.x) + float(prod.y)) + (float(prod.z) + float(prod.w));
    float sx = (float(sumx.x) + float(sumx.y)) + (float(sumx.z) + float(sumx.w));
    return fma(sc, dq, bi * sx);
}

// 8-byte alignment safe 128-bit weight loader (works on both 8B HF safetensors and 64B GGUF/arena)
inline uint4 moe_load_u4_safe(const device uint* p) {
    uint2 lo = *(const device uint2*)(p);
    uint2 hi = *(const device uint2*)(p + 2u);
    return uint4(lo.x, lo.y, hi.x, hi.y);
}

// 128-bit (32-nibble = half a 64-group) dot product for high-BW Apple7 M=1..8 SwiGLU
inline float moe_q4_dot32_fast(uint4 w4, float sc, float bi,
                               half4 x0, half4 x1, half4 x2, half4 x3,
                               half4 x4, half4 x5, half4 x6, half4 x7) {
    uint u0 = w4.x, u1 = w4.y, u2 = w4.z, u3 = w4.w;
    half4 p0 = fma(half4(half(u0 & 0xFu), half((u0 >> 4) & 0xFu), half((u0 >> 8) & 0xFu), half((u0 >> 12) & 0xFu)), x0,
               fma(half4(half((u0 >> 16) & 0xFu), half((u0 >> 20) & 0xFu), half((u0 >> 24) & 0xFu), half((u0 >> 28) & 0xFu)), x1,
               fma(half4(half(u1 & 0xFu), half((u1 >> 4) & 0xFu), half((u1 >> 8) & 0xFu), half((u1 >> 12) & 0xFu)), x2,
                   half4(half((u1 >> 16) & 0xFu), half((u1 >> 20) & 0xFu), half((u1 >> 24) & 0xFu), half((u1 >> 28) & 0xFu)) * x3)));
    half4 p1 = fma(half4(half(u2 & 0xFu), half((u2 >> 4) & 0xFu), half((u2 >> 8) & 0xFu), half((u2 >> 12) & 0xFu)), x4,
               fma(half4(half((u2 >> 16) & 0xFu), half((u2 >> 20) & 0xFu), half((u2 >> 24) & 0xFu), half((u2 >> 28) & 0xFu)), x5,
               fma(half4(half(u3 & 0xFu), half((u3 >> 4) & 0xFu), half((u3 >> 8) & 0xFu), half((u3 >> 12) & 0xFu)), x6,
                   half4(half((u3 >> 16) & 0xFu), half((u3 >> 20) & 0xFu), half((u3 >> 24) & 0xFu), half((u3 >> 28) & 0xFu)) * x7)));
    half4 sx = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
    float dq = ((float(p0.x) + float(p0.y)) + (float(p0.z) + float(p0.w))) +
               ((float(p1.x) + float(p1.y)) + (float(p1.z) + float(p1.w)));
    float sv = (float(sx.x) + float(sx.y)) + (float(sx.z) + float(sx.w));
    return fma(sc, dq, bi * sv);
}

// ----------------------------------------------------------------------------
// 1a. Full-GPU Parallel Router GEMV + Shared-Expert Gate
// Fans out across all 32+ GPU cores: ceil_div(E, 8) + 1 TGs per token!
// Grid: (ceil_div(E, 8) + 1, M, 1), Threads: (32, 4, 1) [4 SGs, 2 experts/SG = 8 experts/TG]
// ----------------------------------------------------------------------------
kernel void moe_router_gemv_f16(
    const device half*   X              [[buffer(0)]], // [M, H]
    const device ushort* router_w       [[buffer(1)]], // [E, H] (F16 or BF16 raw bits)
    const device ushort* sh_gate_w      [[buffer(2)]], // [H]
    device float*        router_logits  [[buffer(3)]], // [M, E]
    device float*        sh_gate_out    [[buffer(4)]], // [M]
    constant MoeRouterParams& p         [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    if (m >= p.M) return;
    const uint H = p.H;
    const uint E = p.E;
    const uint n_exp_tgs = (E + 7u) >> 3;
    const device half* xm = X + (ulong)m * H;

    // Last TG along X computes shared expert sigmoid gate concurrently
    if (tgid.x == n_exp_tgs) {
        if (sg != 0u) return;
        if (p.has_shared_gate == 0u) {
            if (lane == 0u) sh_gate_out[m] = 1.0f;
            return;
        }
        float acc = 0.0f;
        if (p.router_is_bf16 != 0u) {
            for (uint j = lane * 4u; j < H; j += 128u) {
                float4 xv = float4(*(const device half4*)(xm + j));
                ushort4 wu = *(const device ushort4*)(sh_gate_w + j);
                float4 wv = float4(moe_bf16_to_f32(wu.x), moe_bf16_to_f32(wu.y),
                                   moe_bf16_to_f32(wu.z), moe_bf16_to_f32(wu.w));
                acc += dot(xv, wv);
            }
        } else {
            const device half* sgw = (const device half*)sh_gate_w;
            for (uint j = lane * 4u; j < H; j += 128u) {
                float4 xv = float4(*(const device half4*)(xm + j));
                float4 wv = float4(*(const device half4*)(sgw + j));
                acc += dot(xv, wv);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) sh_gate_out[m] = moe_sigmoid(acc);
        return;
    }

    const uint e0 = tgid.x * 8u + sg * 2u;
    if (e0 >= E) return;
    const uint e1 = e0 + 1u;
    const bool has_e1 = (e1 < E);

    float a0 = 0.0f, a1 = 0.0f;
    if (p.router_is_bf16 != 0u) {
        const device ushort* w0 = router_w + (ulong)e0 * H;
        const device ushort* w1 = has_e1 ? (w0 + H) : w0;
        for (uint j = lane * 4u; j < H; j += 128u) {
            float4 xv = float4(*(const device half4*)(xm + j));
            ushort4 u0 = *(const device ushort4*)(w0 + j);
            a0 += dot(xv, float4(moe_bf16_to_f32(u0.x), moe_bf16_to_f32(u0.y),
                                 moe_bf16_to_f32(u0.z), moe_bf16_to_f32(u0.w)));
            if (has_e1) {
                ushort4 u1 = *(const device ushort4*)(w1 + j);
                a1 += dot(xv, float4(moe_bf16_to_f32(u1.x), moe_bf16_to_f32(u1.y),
                                     moe_bf16_to_f32(u1.z), moe_bf16_to_f32(u1.w)));
            }
        }
    } else {
        const device half* rw = (const device half*)router_w;
        const device half* w0 = rw + (ulong)e0 * H;
        const device half* w1 = has_e1 ? (w0 + H) : w0;
        for (uint j = lane * 8u; j < H; j += 256u) {
            half4 x_lo = *(const device half4*)(xm + j);
            half4 x_hi = *(const device half4*)(xm + j + 4u);
            half4 w0_lo = *(const device half4*)(w0 + j);
            half4 w0_hi = *(const device half4*)(w0 + j + 4u);
            a0 += dot(float4(x_lo), float4(w0_lo)) + dot(float4(x_hi), float4(w0_hi));
            if (has_e1) {
                half4 w1_lo = *(const device half4*)(w1 + j);
                half4 w1_hi = *(const device half4*)(w1 + j + 4u);
                a1 += dot(float4(x_lo), float4(w1_lo)) + dot(float4(x_hi), float4(w1_hi));
            }
        }
    }

    a0 = simd_sum(a0);
    if (has_e1) a1 = simd_sum(a1);
    if (lane == 0u) {
        device float* out = router_logits + (ulong)m * E;
        out[e0] = a0;
        if (has_e1) out[e1] = a1;
    }
}

// ----------------------------------------------------------------------------
// 1a-prefill. Tiled SG Router GEMM + Shared-Expert Sigmoid Gate (M >= 16, H % 32 == 0)
// BM=32, BN=32, BK=32, 4 SGs (128 thr), 4,608 B <= 8 KB (4 TGs/core!) -> 4.6x faster than GEMV!
// Grid: (ceil_div(E, 32) + 1, ceil_div(M, 32), 1), Threads: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_router_gemm_f16(
    const device half*   X              [[buffer(0)]], // [M, H]
    const device ushort* router_w       [[buffer(1)]], // [E, H] (F16 or BF16 raw bits)
    const device ushort* sh_gate_w      [[buffer(2)]], // [H]
    device float*        router_logits  [[buffer(3)]], // [M, E]
    device float*        sh_gate_out    [[buffer(4)]], // [M]
    constant MoeRouterParams& p         [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint n_exp_tgs = (p.E + 31u) >> 5;
    const uint m0 = tgid.y * 32u;
    if (m0 >= p.M) return;

    // Last X tile computes shared expert sigmoid gate for tokens m0..min(m0+32, M)-1 concurrently
    if (tgid.x == n_exp_tgs) {
        for (uint dm = sg; dm < 32u; dm += 4u) {
            const uint m = m0 + dm;
            if (m >= p.M) break;
            if (p.has_shared_gate == 0u) {
                if (lane == 0u) sh_gate_out[m] = 1.0f;
                continue;
            }
            const device half* xm = X + (ulong)m * p.H;
            float acc = 0.0f;
            if (p.router_is_bf16 != 0u) {
                for (uint j = lane * 4u; j < p.H; j += 128u) {
                    float4 xv = float4(*(const device half4*)(xm + j));
                    ushort4 wu = *(const device ushort4*)(sh_gate_w + j);
                    acc += dot(xv, float4(moe_bf16_to_f32(wu.x), moe_bf16_to_f32(wu.y),
                                          moe_bf16_to_f32(wu.z), moe_bf16_to_f32(wu.w)));
                }
            } else {
                const device half* sgw = (const device half*)sh_gate_w;
                for (uint j = lane * 4u; j < p.H; j += 128u) {
                    acc += dot(float4(*(const device half4*)(xm + j)),
                               float4(*(const device half4*)(sgw + j)));
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) sh_gate_out[m] = moe_sigmoid(acc);
        }
        return;
    }

    const uint e0 = tgid.x * 32u;
    if (e0 >= p.E) return;

    constexpr uint STR = 36u;
    threadgroup half sX[32][STR];
    threadgroup union {
        half  w[32][STR];
        float c[4][64];
    } sh; // 4,608 B <= 8 KB -> 4 TGs/core

    const uint r_loc = tid >> 2;
    const uint q_loc = tid & 3u;
    const uint gm = m0 + r_loc;
    const uint ge = e0 + r_loc;
    const bool gm_ok = (gm < p.M);
    const bool ge_ok = (ge < p.E);
    const device half*   xp = X        + (ulong)(gm_ok ? gm : 0u) * p.H + q_loc * 8u;
    const device ushort* wp = router_w + (ulong)(ge_ok ? ge : 0u) * p.H + q_loc * 8u;
    threadgroup half4* dx = (threadgroup half4*)(&sX[r_loc][q_loc * 8u]);
    threadgroup half4* dw = (threadgroup half4*)(&sh.w[r_loc][q_loc * 8u]);
    threadgroup const half* wsg = &sh.w[sg * 8u][0];

    simdgroup_float8x8 c0(0.0f), c1(0.0f), c2(0.0f), c3(0.0f);
    for (uint k0 = 0u; k0 < p.H; k0 += 32u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint4 vx = gm_ok ? *(const device uint4*)(xp + k0) : uint4(0u);
        dx[0] = as_type<half4>(vx.xy);
        dx[1] = as_type<half4>(vx.zw);
        if (ge_ok) {
            const uint4 vw = *(const device uint4*)(wp + k0);
            if (p.router_is_bf16 != 0u) {
                ushort4 w0 = as_type<ushort4>(vw.xy);
                ushort4 w1 = as_type<ushort4>(vw.zw);
                dw[0] = half4(half(moe_bf16_to_f32(w0.x)), half(moe_bf16_to_f32(w0.y)),
                              half(moe_bf16_to_f32(w0.z)), half(moe_bf16_to_f32(w0.w)));
                dw[1] = half4(half(moe_bf16_to_f32(w1.x)), half(moe_bf16_to_f32(w1.y)),
                              half(moe_bf16_to_f32(w1.z)), half(moe_bf16_to_f32(w1.w)));
            } else {
                dw[0] = as_type<half4>(vw.xy);
                dw[1] = as_type<half4>(vw.zw);
            }
        } else {
            dw[0] = half4(0.0h);
            dw[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 B, A;
            simdgroup_load(B, wsg + kk, STR, ulong2(0, 0), true);
            simdgroup_load(A, &sX[0][kk],  STR); simdgroup_multiply_accumulate(c0, A, B, c0);
            simdgroup_load(A, &sX[8][kk],  STR); simdgroup_multiply_accumulate(c1, A, B, c1);
            simdgroup_load(A, &sX[16][kk], STR); simdgroup_multiply_accumulate(c2, A, B, c2);
            simdgroup_load(A, &sX[24][kk], STR); simdgroup_multiply_accumulate(c3, A, B, c3);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = e0 + sg * 8u;
#define MOE_RTR_FLUSH(MAT, mb) do { \
    if (m0 + (mb) < p.M && rn < p.E) { \
        simdgroup_store(MAT, &sh.c[sg][0], 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = lane; i < 64u; i += 32u) { \
            const uint r = i >> 3, c = i & 7u; \
            const uint om = m0 + (mb) + r, oe = rn + c; \
            if (om < p.M && oe < p.E) router_logits[(ulong)om * p.E + oe] = sh.c[sg][i]; \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } \
} while (0)
    MOE_RTR_FLUSH(c0, 0u);
    MOE_RTR_FLUSH(c1, 8u);
    MOE_RTR_FLUSH(c2, 16u);
    MOE_RTR_FLUSH(c3, 24u);
#undef MOE_RTR_FLUSH
}

// ----------------------------------------------------------------------------
// 1b. Zero-Barrier Register-Resident Top-K + Renormalized Softmax
// Grid: (M, 1, 1), Threads: (32, 1, 1) [1 simdgroup per token, E <= 512]
// ----------------------------------------------------------------------------
kernel void moe_router_topk_only_f16(
    const device float* router_logits [[buffer(0)]], // [M, E]
    device uint*        topk_idx_out  [[buffer(1)]], // [M, K_top]
    device float*       topk_w_out    [[buffer(2)]], // [M, K_top]
    constant MoeRouterParams& p       [[buffer(3)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    const uint m = tgid;
    if (m >= p.M) return;
    const uint E = min(p.E, 512u);
    const uint K_top = min(p.K_top, 16u);
    const device float* lg = router_logits + (ulong)m * p.E;

    // Load up to 16 logits per lane into registers (zero shared memory, zero barriers!)
    float vals[16];
    float lmax = -INFINITY;
    const uint n_per_lane = (E + 31u) >> 5;
    for (uint s = 0u; s < n_per_lane; ++s) {
        uint e = s * 32u + lane;
        float v = (e < E) ? lg[e] : -INFINITY;
        vals[s] = v;
        lmax = max(lmax, v);
    }
    float gmax = simd_max(lmax);

    float sum_all_exp = 0.0f;
    if (p.norm_topk == 0u) {
        for (uint s = 0u; s < n_per_lane; ++s) {
            uint e = s * 32u + lane;
            if (e < E) sum_all_exp += exp(vals[s] - gmax);
        }
        sum_all_exp = simd_sum(sum_all_exp);
    }

    uint  picked_idx[16];
    float picked_val[16];
    for (uint k = 0u; k < K_top; ++k) {
        float best_v = -INFINITY;
        uint  best_e = E;
        uint  best_s = 0u;
        for (uint s = 0u; s < n_per_lane; ++s) {
            uint e = s * 32u + lane;
            float v = vals[s];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
                best_s = s;
            }
        }
        float wmax = simd_max(best_v);
        uint cand_e = (best_v == wmax) ? best_e : 0xFFFFFFFFu;
        uint win_e = simd_min(cand_e);
        if (best_e == win_e) vals[best_s] = -INFINITY;
        if (lane == 0u) {
            picked_idx[k] = (win_e < E) ? win_e : 0u;
            picked_val[k] = wmax;
        }
    }

    if (lane == 0u) {
        float denom = 0.0f;
        float exps[16];
        const float ref_max = (K_top > 0u) ? picked_val[0] : gmax;
        for (uint k = 0u; k < K_top; ++k) {
            exps[k] = exp(picked_val[k] - ((p.norm_topk != 0u) ? ref_max : gmax));
            denom += exps[k];
        }
        const float inv_d = (p.norm_topk != 0u)
            ? ((denom > 0.0f) ? (1.0f / denom) : (1.0f / float(max(1u, K_top))))
            : ((sum_all_exp > 0.0f) ? (1.0f / sum_all_exp) : 0.0f);
        device uint*  oidx = topk_idx_out + (ulong)m * K_top;
        device float* ow   = topk_w_out   + (ulong)m * K_top;
        for (uint k = 0u; k < K_top; ++k) {
            oidx[k] = picked_idx[k];
            ow[k]   = exps[k] * inv_d;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Decode (M = 1..8): 128-bit uint4 Fused Indexed Routed-Expert Gate+Up+SwiGLU
// Grid: (ceil_div(I_exp, 8), K_top, M), Threads: (32, 4, 1) [4 SGs, 2 rows/SG = 8 rows/TG]
// 32 lanes * 32 weights/lane (uint4) = 1024 elements/iter -> only 2 iters for H=2048!
// ----------------------------------------------------------------------------
kernel void moe_qmv_q4_g64_swiglu_f16(
    const device uint*   gate_w     [[buffer(0)]],
    const device ushort* gate_s     [[buffer(1)]],
    const device ushort* gate_b     [[buffer(2)]],
    const device uint*   up_w       [[buffer(3)]],
    const device ushort* up_s       [[buffer(4)]],
    const device ushort* up_b       [[buffer(5)]],
    const device half*   X          [[buffer(6)]], // [M, H]
    const device uint*   exec_idx   [[buffer(7)]], // [M, K_top] physical slot
    device half*         Y          [[buffer(8)]], // [M, K_top, I_exp]
    constant MoeExecParams& p       [[buffer(9)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.z;
    const uint k_idx = tgid.y;
    const uint r0 = tgid.x * 8u + sg * 2u;
    if (m >= p.M || k_idx >= p.K_top || r0 >= p.N) return;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < p.N);

    const uint slot = exec_idx[(ulong)m * p.K_top + k_idx];
    const uint K = p.K;
    const uint K8 = K >> 3;
    const uint K64 = K >> 6;
    const ulong w_base  = (ulong)slot * p.w_slot_u32;
    const ulong sb_base = (ulong)slot * p.sb_slot_u16;

    const device uint*   gw0 = gate_w + w_base  + (ulong)r0 * K8;
    const device ushort* gs0 = gate_s + sb_base + (ulong)r0 * K64;
    const device ushort* gb0 = gate_b + sb_base + (ulong)r0 * K64;
    const device uint*   uw0 = up_w   + w_base  + (ulong)r0 * K8;
    const device ushort* us0 = up_s   + sb_base + (ulong)r0 * K64;
    const device ushort* ub0 = up_b   + sb_base + (ulong)r0 * K64;

    const device uint*   gw1 = has_r1 ? (gw0 + K8)  : gw0;
    const device ushort* gs1 = has_r1 ? (gs0 + K64) : gs0;
    const device ushort* gb1 = has_r1 ? (gb0 + K64) : gb0;
    const device uint*   uw1 = has_r1 ? (uw0 + K8)  : uw0;
    const device ushort* us1 = has_r1 ? (us0 + K64) : us0;
    const device ushort* ub1 = has_r1 ? (ub0 + K64) : ub0;

    const device half* xm = X + (ulong)m * K;

    const uint g_off = lane >> 1;  // 0..15 groups per 1024-elem chunk
    const uint half_g = lane & 1u; // 0 or 1 (32 elements per lane = uint4!)
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

    for (uint k0 = 0u; k0 < K; k0 += 1024u) {
        const uint k_el = k0 + g_off * 64u + half_g * 32u;
        if (k_el < K) {
            const uint g_idx = (k0 >> 6) + g_off;
            const uint w_off = k_el >> 3;
            const device half* xp = xm + k_el;
            half4 x0 = *(const device half4*)(xp + 0u);
            half4 x1 = *(const device half4*)(xp + 4u);
            half4 x2 = *(const device half4*)(xp + 8u);
            half4 x3 = *(const device half4*)(xp + 12u);
            half4 x4 = *(const device half4*)(xp + 16u);
            half4 x5 = *(const device half4*)(xp + 20u);
            half4 x6 = *(const device half4*)(xp + 24u);
            half4 x7 = *(const device half4*)(xp + 28u);

            ag0 += moe_q4_dot32_fast(moe_load_u4_safe(gw0 + w_off), moe_bf16_to_f32(gs0[g_idx]), moe_bf16_to_f32(gb0[g_idx]),
                                     x0, x1, x2, x3, x4, x5, x6, x7);
            au0 += moe_q4_dot32_fast(moe_load_u4_safe(uw0 + w_off), moe_bf16_to_f32(us0[g_idx]), moe_bf16_to_f32(ub0[g_idx]),
                                     x0, x1, x2, x3, x4, x5, x6, x7);
            if (has_r1) {
                ag1 += moe_q4_dot32_fast(moe_load_u4_safe(gw1 + w_off), moe_bf16_to_f32(gs1[g_idx]), moe_bf16_to_f32(gb1[g_idx]),
                                         x0, x1, x2, x3, x4, x5, x6, x7);
                au1 += moe_q4_dot32_fast(moe_load_u4_safe(uw1 + w_off), moe_bf16_to_f32(us1[g_idx]), moe_bf16_to_f32(ub1[g_idx]),
                                         x0, x1, x2, x3, x4, x5, x6, x7);
            }
        }
    }

    ag0 = simd_sum(ag0);
    au0 = simd_sum(au0);
    if (has_r1) {
        ag1 = simd_sum(ag1);
        au1 = simd_sum(au1);
    }

    if (lane == 0u) {
        device half* out = Y + ((ulong)m * p.K_top + k_idx) * p.N;
        out[r0] = half(moe_silu(ag0) * au0);
        if (has_r1) out[r1] = half(moe_silu(ag1) * au1);
    }
}

// ----------------------------------------------------------------------------
// 3. Decode (M = 1..8): Fused Weighted Routed Down-Proj + Shared Down-Proj + Residual Add!
// Uses fast FP16 dot16, 100% 32-lane utilization on K=512 (zero idle lanes), zero atomics!
// Grid: (ceil_div(H, 8), M, 1), Threads: (32, 4, 1)
// ----------------------------------------------------------------------------
kernel void moe_qmv_q4_g64_down_acc_f16(
    const device uint*   down_w     [[buffer(0)]],
    const device ushort* down_s     [[buffer(1)]],
    const device ushort* down_b     [[buffer(2)]],
    const device half*   inter_in   [[buffer(3)]], // [M, K_top, I_exp]
    const device uint*   exec_idx   [[buffer(4)]], // [M, K_top]
    const device float*  topk_w     [[buffer(5)]], // [M, K_top]
    const device uint*   sh_down_w  [[buffer(6)]], // [H, I_sh/8]
    const device ushort* sh_down_s  [[buffer(7)]], // [H, I_sh/64]
    const device ushort* sh_down_b  [[buffer(8)]], // [H, I_sh/64]
    const device half*   sh_inter   [[buffer(9)]], // [M, I_sh]
    const device float*  sh_gate    [[buffer(10)]],// [M]
    device float*        hidden_io  [[buffer(11)]],// [M, H] residual add in-place
    constant MoeExecParams& p       [[buffer(12)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  lane                      [[thread_index_in_simdgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    const uint r0 = tgid.x * 8u + sg * 2u;
    if (m >= p.M || r0 >= p.N) return;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < p.N);

    const uint K = p.K; // I_exp
    const uint K8 = K >> 3;
    const uint K64 = K >> 6;
    const uint g_off = lane >> 2;
    const uint sub   = lane & 3u;

    float tot0 = 0.0f;
    float tot1 = 0.0f;

    const ulong mk_base = (ulong)m * p.K_top;
    for (uint k_idx = 0u; k_idx < p.K_top; ++k_idx) {
        const uint  slot = exec_idx[mk_base + k_idx];
        const float wt   = topk_w[mk_base + k_idx];
        const ulong w_base  = (ulong)slot * p.w_slot_u32  + (ulong)r0 * K8;
        const ulong sb_base = (ulong)slot * p.sb_slot_u16 + (ulong)r0 * K64;

        const device uint*   dw0 = down_w + w_base;
        const device ushort* ds0 = down_s + sb_base;
        const device ushort* db0 = down_b + sb_base;
        const device uint*   dw1 = has_r1 ? (dw0 + K8)  : dw0;
        const device ushort* ds1 = has_r1 ? (ds0 + K64) : ds0;
        const device ushort* db1 = has_r1 ? (db0 + K64) : db0;
        const device half*   xm  = inter_in + (mk_base + k_idx) * K;

        float a0 = 0.0f, a1 = 0.0f;
        for (uint k0 = 0u; k0 < K; k0 += 512u) {
            const uint k_el = k0 + g_off * 64u + sub * 16u;
            if (k_el < K) {
                const uint g_idx = (k0 >> 6) + g_off;
                const uint w_off = k_el >> 3;
                const device half* xp = xm + k_el;
                half4 x0 = *(const device half4*)(xp + 0u);
                half4 x1 = *(const device half4*)(xp + 4u);
                half4 x2 = *(const device half4*)(xp + 8u);
                half4 x3 = *(const device half4*)(xp + 12u);

                a0 += moe_q4_dot16_fast(*(const device uint2*)(dw0 + w_off), moe_bf16_to_f32(ds0[g_idx]), moe_bf16_to_f32(db0[g_idx]), x0, x1, x2, x3);
                if (has_r1) {
                    a1 += moe_q4_dot16_fast(*(const device uint2*)(dw1 + w_off), moe_bf16_to_f32(ds1[g_idx]), moe_bf16_to_f32(db1[g_idx]), x0, x1, x2, x3);
                }
            }
        }
        tot0 = fma(wt, a0, tot0);
        if (has_r1) tot1 = fma(wt, a1, tot1);
    }

    if (p.has_shared != 0u && p.I_sh > 0u) {
        const uint Ks = p.I_sh;
        const uint Ks8 = Ks >> 3;
        const uint Ks64 = Ks >> 6;
        const float sg_w = sh_gate[m];
        const device uint*   sw0 = sh_down_w + (ulong)r0 * Ks8;
        const device ushort* ss0 = sh_down_s + (ulong)r0 * Ks64;
        const device ushort* sb0 = sh_down_b + (ulong)r0 * Ks64;
        const device uint*   sw1 = has_r1 ? (sw0 + Ks8)  : sw0;
        const device ushort* ss1 = has_r1 ? (ss0 + Ks64) : ss0;
        const device ushort* sb1 = has_r1 ? (sb0 + Ks64) : sb0;
        const device half*   xs  = sh_inter + (ulong)m * Ks;

        float s0 = 0.0f, s1 = 0.0f;
        for (uint k0 = 0u; k0 < Ks; k0 += 512u) {
            const uint k_el = k0 + g_off * 64u + sub * 16u;
            if (k_el < Ks) {
                const uint g_idx = (k0 >> 6) + g_off;
                const uint w_off = k_el >> 3;
                const device half* xp = xs + k_el;
                half4 x0 = *(const device half4*)(xp + 0u);
                half4 x1 = *(const device half4*)(xp + 4u);
                half4 x2 = *(const device half4*)(xp + 8u);
                half4 x3 = *(const device half4*)(xp + 12u);

                s0 += moe_q4_dot16_fast(*(const device uint2*)(sw0 + w_off), moe_bf16_to_f32(ss0[g_idx]), moe_bf16_to_f32(sb0[g_idx]), x0, x1, x2, x3);
                if (has_r1) {
                    s1 += moe_q4_dot16_fast(*(const device uint2*)(sw1 + w_off), moe_bf16_to_f32(ss1[g_idx]), moe_bf16_to_f32(sb1[g_idx]), x0, x1, x2, x3);
                }
            }
        }
        tot0 = fma(sg_w, s0, tot0);
        if (has_r1) tot1 = fma(sg_w, s1, tot1);
    }

    tot0 = simd_sum(tot0);
    if (has_r1) tot1 = simd_sum(tot1);

    if (lane == 0u) {
        device float* hm = hidden_io + (ulong)m * p.N;
        hm[r0] += tot0;
        if (has_r1) hm[r1] += tot1;
    }
}

// ----------------------------------------------------------------------------
// 4. Prefill (M >= 9): GPU Token-by-Expert Grouping + Straggler-Free 32-Tok Tile Worklist
// Emits flat tile_meta[] = uint2(expert, t0) AND MTLDispatchThreadgroupsIndirectArguments!
// Grid: (1, 1, 1), Threads: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_group_tokens_gpu(
    const device uint*  topk_idx      [[buffer(0)]], // [M * K_top]
    const device float* topk_w        [[buffer(1)]], // [M * K_top]
    device uint*        exp_offsets   [[buffer(2)]], // [E + 1]
    device uint*        sorted_tok    [[buffer(3)]], // [M * K_top]
    device float*       sorted_w      [[buffer(4)]], // [M * K_top]
    device uint*        inv_perm      [[buffer(5)]], // [M * K_top]
    device uint2*       tile_meta     [[buffer(6)]], // [E + (M*K_top)/32] -> (expert, t0)
    device uint*        indirect_args [[buffer(7)]], // [6]: {swiglu_gx, gy, 1, down_gx, gy, 1}
    constant MoeExecParams& p         [[buffer(8)]], // N=H, K=I_exp
    uint tid                          [[thread_index_in_threadgroup]]
) {
    const uint E = min(p.E, 512u);
    const uint total = p.M * p.K_top;

    threadgroup atomic_uint counts[512];
    for (uint e = tid; e < E; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        uint e = topk_idx[i];
        if (e < E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint num_tiles = 0u;
        for (uint e = 0u; e < E; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            exp_offsets[e] = acc;
            atomic_store_explicit(&counts[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 32u) {
                tile_meta[num_tiles++] = uint2(e, acc + off);
            }
            acc += c;
        }
        exp_offsets[E] = acc;
        // Indirect dispatch structs: [0..2] for SwiGLU (N=I_exp=p.K), [3..5] for Down (N=H=p.N)
        indirect_args[0] = (p.K + 31u) >> 5;
        indirect_args[1] = num_tiles;
        indirect_args[2] = 1u;
        indirect_args[3] = (p.N + 31u) >> 5;
        indirect_args[4] = num_tiles;
        indirect_args[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        uint e = topk_idx[i];
        if (e < E) {
            uint dst = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            sorted_tok[dst] = i / p.K_top;
            sorted_w[dst]   = topk_w[i];
            inv_perm[i]     = dst;
        } else {
            inv_perm[i] = 0u;
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Prefill (M >= 9): Straggler-Free BM=32, BN=32, BK=64 Pipelined AMX Grouped SwiGLU!
// Indirect Grid: (ceil_div(I_exp, 32), num_tiles, 1), Threads: (128, 1, 1)
// 1-group/step BK=64 + 0x6400 zero-cast unpack + MMA-overlapped prefetch + 3-tier outer-branched!
// ----------------------------------------------------------------------------
kernel void moe_grouped_q4_swiglu_f16(
    const device uint*   gate_w         [[buffer(0)]],
    const device ushort* gate_s         [[buffer(1)]],
    const device ushort* gate_b         [[buffer(2)]],
    const device uint*   up_w           [[buffer(3)]],
    const device ushort* up_s           [[buffer(4)]],
    const device ushort* up_b           [[buffer(5)]],
    const device half*   X              [[buffer(6)]], // [M, H]
    const device uint*   exp_offsets    [[buffer(7)]], // [E + 1]
    const device uint*   sorted_tok     [[buffer(8)]], // [M * K_top]
    const device uint*   expert_to_slot [[buffer(9)]], // [E] physical slot (0xFFFFFFFF = skip wave)
    device half*         Y_sorted       [[buffer(10)]],// [M * K_top, I_exp]
    const device uint2*  tile_meta      [[buffer(11)]],// [num_tiles] -> (e, t0)
    constant MoeExecParams& p           [[buffer(12)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row0 = tgid.x * 32u;
    if (row0 >= p.N || p.K == 0u) return;

    const uint2 tm  = tile_meta[tgid.y];
    const uint  e   = tm.x;
    const uint  t0  = tm.y;
    if (e >= p.E) return;

    const uint slot = expert_to_slot[e];
    if (slot == 0xFFFFFFFFu) return;

    const uint end = exp_offsets[e + 1u];
    if (t0 >= end) return;
    const uint cnt = min(32u, end - t0);

    const uint K   = p.K;
    const uint K8  = K >> 3;
    const uint K64 = K >> 6;
    const ulong w_base  = (ulong)slot * p.w_slot_u32;
    const ulong sb_base = (ulong)slot * p.sb_slot_u16;

    // 12,288 B <= 16 KB (2 TGs/core): union epilogue staging with weight tiles!
    threadgroup half sX[32][64];
    threadgroup union {
        struct { half g[32][64]; half u[32][64]; } w;
        struct { float g[4][64]; float u[4][64]; } c;
    } sh;

    // 128 threads -> 32 rows x 4 threads/row (uint2 = 16 weights/thr -> 64 weights = 1 G64 group/step!)
    const uint wr_loc = tid >> 2;
    const uint ww_loc = tid & 3u;
    const uint wr_glb = row0 + wr_loc;
    const bool wr_ok  = (wr_glb < p.N);
    const ulong row_w_base  = w_base  + (ulong)min(wr_glb, p.N - 1u) * K8;
    const ulong row_sb_base = sb_base + (ulong)min(wr_glb, p.N - 1u) * K64;

    const uint xr = tid >> 2;
    const uint xq = tid & 3u;
    const bool xm_ok = (xr < cnt);
    const ulong x_row_off = xm_ok ? ((ulong)sorted_tok[t0 + xr] * K + xq * 16u) : 0ul;

    threadgroup half4* dwg = (threadgroup half4*)(&sh.w.g[wr_loc][ww_loc * 16u]);
    threadgroup half4* dwu = (threadgroup half4*)(&sh.w.u[wr_loc][ww_loc * 16u]);
    threadgroup half4* dx  = (threadgroup half4*)(&sX[xr][xq * 16u]);
    threadgroup const half* wg = &sh.w.g[sg * 8u][0];
    threadgroup const half* wu = &sh.w.u[sg * 8u][0];

    simdgroup_float8x8 g0(0.0f), g1(0.0f), g2(0.0f), g3(0.0f);
    simdgroup_float8x8 u0(0.0f), u1(0.0f), u2(0.0f), u3(0.0f);

    // Prologue: load k0 = 0..63
    {
        half4 g0a(0.0h), g0b(0.0h), g1a(0.0h), g1b(0.0h);
        half4 u0a(0.0h), u0b(0.0h), u1a(0.0h), u1b(0.0h);
        if (wr_ok) {
            const half2 sgh = half2(half(moe_bf16_to_f32(gate_s[row_sb_base])));
            const half2 bgh = half2(half(moe_bf16_to_f32(gate_b[row_sb_base])));
            const half2 suh = half2(half(moe_bf16_to_f32(up_s[row_sb_base])));
            const half2 buh = half2(half(moe_bf16_to_f32(up_b[row_sb_base])));
            const uint2 gq = *(const device uint2*)(gate_w + row_w_base + ww_loc * 2u);
            const uint2 uq = *(const device uint2*)(up_w   + row_w_base + ww_loc * 2u);
            moe_q4_unpack8(gq.x, sgh, bgh, g0a, g0b);
            moe_q4_unpack8(gq.y, sgh, bgh, g1a, g1b);
            moe_q4_unpack8(uq.x, suh, buh, u0a, u0b);
            moe_q4_unpack8(uq.y, suh, buh, u1a, u1b);
        }
        dwg[0] = g0a; dwg[1] = g0b; dwg[2] = g1a; dwg[3] = g1b;
        dwu[0] = u0a; dwu[1] = u0b; dwu[2] = u1a; dwu[3] = u1b;
        if (xm_ok) {
            const device uint4* xp = (const device uint4*)(X + x_row_off);
            const uint4 a = xp[0], b = xp[1];
            dx[0] = as_type<half4>(a.xy); dx[1] = as_type<half4>(a.zw);
            dx[2] = as_type<half4>(b.xy); dx[3] = as_type<half4>(b.zw);
        } else {
            dx[0] = half4(0.0h); dx[1] = half4(0.0h); dx[2] = half4(0.0h); dx[3] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#define MOE_SW64_LOOP(X_COND, ...) \
    for (uint k0 = 0u; k0 < K; k0 += 64u) { \
        const uint kn = k0 + 64u; \
        uint2 ngq(0u), nuq(0u); \
        ushort gs = 0u, gb = 0u, us = 0u, ub = 0u; \
        uint4 nx0(0u), nx1(0u); \
        if (kn < K) { \
            if (wr_ok) { \
                const uint gn = kn >> 6; \
                gs = gate_s[row_sb_base + gn]; gb = gate_b[row_sb_base + gn]; \
                us = up_s[row_sb_base + gn];   ub = up_b[row_sb_base + gn]; \
                ngq = *(const device uint2*)(gate_w + row_w_base + (kn >> 3) + ww_loc * 2u); \
                nuq = *(const device uint2*)(up_w   + row_w_base + (kn >> 3) + ww_loc * 2u); \
            } \
            if (xm_ok && (X_COND)) { \
                const device uint4* xp = (const device uint4*)(X + x_row_off + kn); \
                nx0 = xp[0]; nx1 = xp[1]; \
            } \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint kk = 0u; kk < 64u; kk += 8u) { \
            simdgroup_half8x8 Bg, Bu, A; \
            simdgroup_load(Bg, wg + kk, 64u, ulong2(0, 0), true); \
            simdgroup_load(Bu, wu + kk, 64u, ulong2(0, 0), true); \
            __VA_ARGS__ \
        } \
        if (kn < K) { \
            half4 g0a(0.0h), g0b(0.0h), g1a(0.0h), g1b(0.0h); \
            half4 u0a(0.0h), u0b(0.0h), u1a(0.0h), u1b(0.0h); \
            if (wr_ok) { \
                const half2 sgh = half2(half(moe_bf16_to_f32(gs))); \
                const half2 bgh = half2(half(moe_bf16_to_f32(gb))); \
                const half2 suh = half2(half(moe_bf16_to_f32(us))); \
                const half2 buh = half2(half(moe_bf16_to_f32(ub))); \
                moe_q4_unpack8(ngq.x, sgh, bgh, g0a, g0b); \
                moe_q4_unpack8(ngq.y, sgh, bgh, g1a, g1b); \
                moe_q4_unpack8(nuq.x, suh, buh, u0a, u0b); \
                moe_q4_unpack8(nuq.y, suh, buh, u1a, u1b); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            dwg[0] = g0a; dwg[1] = g0b; dwg[2] = g1a; dwg[3] = g1b; \
            dwu[0] = u0a; dwu[1] = u0b; dwu[2] = u1a; dwu[3] = u1b; \
            if (X_COND) { \
                dx[0] = as_type<half4>(nx0.xy); dx[1] = as_type<half4>(nx0.zw); \
                dx[2] = as_type<half4>(nx1.xy); dx[3] = as_type<half4>(nx1.zw); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    }

    if (cnt <= 8u) {
        MOE_SW64_LOOP(xr < 8u,
            simdgroup_load(A, &sX[0][kk], 64u);
            simdgroup_multiply_accumulate(g0, A, Bg, g0); simdgroup_multiply_accumulate(u0, A, Bu, u0);)
    } else if (cnt <= 16u) {
        MOE_SW64_LOOP(xr < 16u,
            simdgroup_load(A, &sX[0][kk], 64u);
            simdgroup_multiply_accumulate(g0, A, Bg, g0); simdgroup_multiply_accumulate(u0, A, Bu, u0);
            simdgroup_load(A, &sX[8][kk], 64u);
            simdgroup_multiply_accumulate(g1, A, Bg, g1); simdgroup_multiply_accumulate(u1, A, Bu, u1);)
    } else {
        MOE_SW64_LOOP(true,
            simdgroup_load(A, &sX[0][kk], 64u);
            simdgroup_multiply_accumulate(g0, A, Bg, g0); simdgroup_multiply_accumulate(u0, A, Bu, u0);
            simdgroup_load(A, &sX[8][kk], 64u);
            simdgroup_multiply_accumulate(g1, A, Bg, g1); simdgroup_multiply_accumulate(u1, A, Bu, u1);
            simdgroup_load(A, &sX[16][kk], 64u);
            simdgroup_multiply_accumulate(g2, A, Bg, g2); simdgroup_multiply_accumulate(u2, A, Bu, u2);
            simdgroup_load(A, &sX[24][kk], 64u);
            simdgroup_multiply_accumulate(g3, A, Bg, g3); simdgroup_multiply_accumulate(u3, A, Bu, u3);)
    }
#undef MOE_SW64_LOOP

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = row0 + sg * 8u;
#define MOE_SW_FLUSH(gM, uM, mb) do { \
    if ((mb) < cnt && rn < p.N) { \
        simdgroup_store(gM, &sh.c.g[sg][0], 8u); \
        simdgroup_store(uM, &sh.c.u[sg][0], 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (rn + 8u <= p.N && (p.N & 3u) == 0u) { \
            if (lane < 16u) { \
                const uint r = lane >> 1, c = (lane & 1u) * 4u, lt = (mb) + r; \
                if (lt < cnt) { \
                    const float4 gv = *(threadgroup const float4*)(&sh.c.g[sg][r * 8u + c]); \
                    const float4 uv = *(threadgroup const float4*)(&sh.c.u[sg][r * 8u + c]); \
                    *(device half4*)(Y_sorted + (ulong)(t0 + lt) * p.N + rn + c) = \
                        half4(moe_silu(gv.x) * uv.x, moe_silu(gv.y) * uv.y, \
                              moe_silu(gv.z) * uv.z, moe_silu(gv.w) * uv.w); \
                } \
            } \
        } else { \
            for (uint idx = lane; idx < 64u; idx += 32u) { \
                const uint r = idx >> 3, c = idx & 7u, lt = (mb) + r, oc = rn + c; \
                if (lt < cnt && oc < p.N) { \
                    Y_sorted[(ulong)(t0 + lt) * p.N + oc] = half(moe_silu(sh.c.g[sg][idx]) * sh.c.u[sg][idx]); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } \
} while (0)
    MOE_SW_FLUSH(g0, u0, 0u);
    MOE_SW_FLUSH(g1, u1, 8u);
    MOE_SW_FLUSH(g2, u2, 16u);
    MOE_SW_FLUSH(g3, u3, 24u);
#undef MOE_SW_FLUSH
}

// ----------------------------------------------------------------------------
// 6. Prefill (M >= 9): Straggler-Free BM=32, BN=32, BK=64 Pipelined AMX Grouped Down * sorted_w!
// Indirect Grid: (ceil_div(H, 32), num_tiles, 1), Threads: (128, 1, 1)
// 8,192 B exact (4 TGs/core, maxThr=1024) + 0x6400 unpack + MMA-overlapped prefetch + 3-tier!
// ----------------------------------------------------------------------------
kernel void moe_grouped_q4_down_f16(
    const device uint*   down_w         [[buffer(0)]],
    const device ushort* down_s         [[buffer(1)]],
    const device ushort* down_b         [[buffer(2)]],
    const device half*   X_sorted       [[buffer(3)]], // [M * K_top, I_exp]
    const device uint*   exp_offsets    [[buffer(4)]], // [E + 1]
    const device float*  sorted_w       [[buffer(5)]], // [M * K_top]
    const device uint*   expert_to_slot [[buffer(6)]], // [E] physical slot (0xFFFFFFFF = skip wave)
    device half*         Y_sorted       [[buffer(7)]], // [M * K_top, H]
    const device uint2*  tile_meta      [[buffer(8)]], // [num_tiles] -> (e, t0)
    constant MoeExecParams& p           [[buffer(9)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row0 = tgid.x * 32u;
    if (row0 >= p.N || p.K == 0u) return;

    const uint2 tm = tile_meta[tgid.y];
    const uint  e  = tm.x;
    const uint  t0 = tm.y;
    if (e >= p.E) return;

    const uint slot = expert_to_slot[e];
    if (slot == 0xFFFFFFFFu) return;

    const uint end = exp_offsets[e + 1u];
    if (t0 >= end) return;
    const uint cnt = min(32u, end - t0);

    const uint K   = p.K;
    const uint K8  = K >> 3;
    const uint K64 = K >> 6;
    const ulong w_base  = (ulong)slot * p.w_slot_u32;
    const ulong sb_base = (ulong)slot * p.sb_slot_u16;

    // 8,192 B exact -> 4 TGs/core!
    threadgroup half sX[32][64];
    threadgroup union {
        half  w[32][64];
        float c[4][64];
    } sh;

    const uint wr_loc = tid >> 2;
    const uint ww_loc = tid & 3u;
    const uint wr_glb = row0 + wr_loc;
    const bool wr_ok  = (wr_glb < p.N);
    const ulong row_w_base  = w_base  + (ulong)min(wr_glb, p.N - 1u) * K8;
    const ulong row_sb_base = sb_base + (ulong)min(wr_glb, p.N - 1u) * K64;

    const uint xr = tid >> 2;
    const uint xq = tid & 3u;
    const bool xm_ok = (xr < cnt);
    const ulong x_row_off = xm_ok ? ((ulong)(t0 + xr) * K + xq * 16u) : 0ul;

    threadgroup half4* dw = (threadgroup half4*)(&sh.w[wr_loc][ww_loc * 16u]);
    threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xq * 16u]);
    threadgroup const half* wp = &sh.w[sg * 8u][0];

    simdgroup_float8x8 c0(0.0f), c1(0.0f), c2(0.0f), c3(0.0f);

    // Prologue: load k0 = 0..63
    {
        half4 w0(0.0h), w1(0.0h), w2(0.0h), w3(0.0h);
        if (wr_ok) {
            const half2 sc = half2(half(moe_bf16_to_f32(down_s[row_sb_base])));
            const half2 bi = half2(half(moe_bf16_to_f32(down_b[row_sb_base])));
            const uint2 uq = *(const device uint2*)(down_w + row_w_base + ww_loc * 2u);
            moe_q4_unpack8(uq.x, sc, bi, w0, w1);
            moe_q4_unpack8(uq.y, sc, bi, w2, w3);
        }
        dw[0] = w0; dw[1] = w1; dw[2] = w2; dw[3] = w3;
        if (xm_ok) {
            const device uint4* xp = (const device uint4*)(X_sorted + x_row_off);
            const uint4 a = xp[0], b = xp[1];
            dx[0] = as_type<half4>(a.xy); dx[1] = as_type<half4>(a.zw);
            dx[2] = as_type<half4>(b.xy); dx[3] = as_type<half4>(b.zw);
        } else {
            dx[0] = half4(0.0h); dx[1] = half4(0.0h); dx[2] = half4(0.0h); dx[3] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#define MOE_DN64_LOOP(X_COND, ...) \
    for (uint k0 = 0u; k0 < K; k0 += 64u) { \
        const uint kn = k0 + 64u; \
        uint2 n_uq(0u); \
        ushort ns = 0u, nb = 0u; \
        uint4 nx0(0u), nx1(0u); \
        if (kn < K) { \
            if (wr_ok) { \
                const uint gn = kn >> 6; \
                ns = down_s[row_sb_base + gn]; nb = down_b[row_sb_base + gn]; \
                n_uq = *(const device uint2*)(down_w + row_w_base + (kn >> 3) + ww_loc * 2u); \
            } \
            if (xm_ok && (X_COND)) { \
                const device uint4* xp = (const device uint4*)(X_sorted + x_row_off + kn); \
                nx0 = xp[0]; nx1 = xp[1]; \
            } \
        } \
        _Pragma("clang loop unroll(full)") \
        for (uint kk = 0u; kk < 64u; kk += 8u) { \
            simdgroup_half8x8 B, A; \
            simdgroup_load(B, wp + kk, 64u, ulong2(0, 0), true); \
            __VA_ARGS__ \
        } \
        if (kn < K) { \
            half4 w0(0.0h), w1(0.0h), w2(0.0h), w3(0.0h); \
            if (wr_ok) { \
                const half2 sc = half2(half(moe_bf16_to_f32(ns))); \
                const half2 bi = half2(half(moe_bf16_to_f32(nb))); \
                moe_q4_unpack8(n_uq.x, sc, bi, w0, w1); \
                moe_q4_unpack8(n_uq.y, sc, bi, w2, w3); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            dw[0] = w0; dw[1] = w1; dw[2] = w2; dw[3] = w3; \
            if (X_COND) { \
                dx[0] = as_type<half4>(nx0.xy); dx[1] = as_type<half4>(nx0.zw); \
                dx[2] = as_type<half4>(nx1.xy); dx[3] = as_type<half4>(nx1.zw); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    }

    if (cnt <= 8u) {
        MOE_DN64_LOOP(xr < 8u,
            simdgroup_load(A, &sX[0][kk], 64u); simdgroup_multiply_accumulate(c0, A, B, c0);)
    } else if (cnt <= 16u) {
        MOE_DN64_LOOP(xr < 16u,
            simdgroup_load(A, &sX[0][kk], 64u); simdgroup_multiply_accumulate(c0, A, B, c0);
            simdgroup_load(A, &sX[8][kk], 64u); simdgroup_multiply_accumulate(c1, A, B, c1);)
    } else {
        MOE_DN64_LOOP(true,
            simdgroup_load(A, &sX[0][kk],  64u); simdgroup_multiply_accumulate(c0, A, B, c0);
            simdgroup_load(A, &sX[8][kk],  64u); simdgroup_multiply_accumulate(c1, A, B, c1);
            simdgroup_load(A, &sX[16][kk], 64u); simdgroup_multiply_accumulate(c2, A, B, c2);
            simdgroup_load(A, &sX[24][kk], 64u); simdgroup_multiply_accumulate(c3, A, B, c3);)
    }
#undef MOE_DN64_LOOP

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rn = row0 + sg * 8u;
#define MOE_DN_FLUSH(MAT, mb) do { \
    if ((mb) < cnt && rn < p.N) { \
        simdgroup_store(MAT, &sh.c[sg][0], 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (rn + 8u <= p.N && (p.N & 3u) == 0u) { \
            if (lane < 16u) { \
                const uint r = lane >> 1, c = (lane & 1u) * 4u, lt = (mb) + r; \
                if (lt < cnt) { \
                    *(device half4*)(Y_sorted + (ulong)(t0 + lt) * p.N + rn + c) = \
                        half4(*(threadgroup const float4*)(&sh.c[sg][r * 8u + c]) * sorted_w[t0 + lt]); \
                } \
            } \
        } else { \
            for (uint idx = lane; idx < 64u; idx += 32u) { \
                const uint r = idx >> 3, c = idx & 7u, lt = (mb) + r, oc = rn + c; \
                if (lt < cnt && oc < p.N) { \
                    Y_sorted[(ulong)(t0 + lt) * p.N + oc] = half(sh.c[sg][idx] * sorted_w[t0 + lt]); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } \
} while (0)
    MOE_DN_FLUSH(c0, 0u);
    MOE_DN_FLUSH(c1, 8u);
    MOE_DN_FLUSH(c2, 16u);
    MOE_DN_FLUSH(c3, 24u);
#undef MOE_DN_FLUSH
}

// ----------------------------------------------------------------------------
// 7. Prefill (M >= 9): Deterministic Gather-Add of Routed Outputs + Shared Expert + Residual!
// Grid: (ceil_div(H, 256), M, 1), Threads: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_scatter_add_sorted_f16(
    const device half*  Y_sorted    [[buffer(0)]], // [M * K_top, H]
    const device uint*  inv_perm    [[buffer(1)]], // [M * K_top]
    const device float* sh_out      [[buffer(2)]], // [M, H]
    const device float* sh_gate     [[buffer(3)]], // [M]
    device float*       hidden_io   [[buffer(4)]], // [M, H]
    constant MoeExecParams& p       [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    const uint col = tgid.x * 256u + tid;
    if (m >= p.M || col >= p.N) return;

    float sum = 0.0f;
    const ulong mk_base = (ulong)m * p.K_top;
    for (uint k = 0u; k < p.K_top; ++k) {
        const uint pos = inv_perm[mk_base + k];
        sum += float(Y_sorted[(ulong)pos * p.N + col]);
    }
    if (p.has_shared != 0u) {
        sum = fma(sh_gate[m], sh_out[(ulong)m * p.N + col], sum);
    }
    hidden_io[(ulong)m * p.N + col] += sum;
}
