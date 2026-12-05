// shaders/gemma4.metal - Apple7-optimized Metal compute kernels for Gemma 4 (Dense & MoE).
//
// Supports full Gemma 4 family (26B-A4B MoE, 31B Dense, E2B/E4B/12B with optional PLE & KV sharing):
//   - Super-fused post-norm + residual + layer_output_scale + next-layer RMSNorm (4-in-1 MoE, 2-in-1 Dense)
//   - Fused Q/K RMSNorm + NEOX/Proportional RoPE + unit V RMSNorm + SWA ring-buffer / Full Q8_0|FP16 KV write
//   - GQA-grouped Split-KV FlashDecoding (hd=256 SWA & hd=512 Full, scale=1.0, 2x/8x KV reuse across Q heads)
//   - Tiled SWA/Causal FlashAttention prefill (skips out-of-window tiles on SWA layers)
//   - Fused GEGLU & fused gate+up+GEGLU GEMV (single input read for 31B Dense FFN & 26B-A4B Shared MLP)
//   - Fused Gemma 4 MoE router (softmax + top-k renorm + per-expert down_exps.scale + indirect plan)
//   - Coalesced Q8_0 / Q4_K / Q5_K / Q6_K / Q4_0 / BF16 / F32 MoE GU (fused gate_up_exps + GEGLU) & Down
//   - Optional logit softcapping (30 * tanh(x / 30)) + 128-TG parallel GPU argmax
//   - Optional Per-Layer Embeddings (PLE) for E2B/E4B/12B variants

#include <metal_stdlib>
using namespace metal;

#include "flashnext_grids.h"

#define G4_F32    0
#define G4_F16    1
#define G4_Q4_0   2
#define G4_Q5_0   6
#define G4_Q5_1   7
#define G4_Q8_0   8
#define G4_Q4_K  12
#define G4_Q5_K  13
#define G4_Q6_K  14
#define G4_IQ4_NL 20
#define G4_IQ4_XS 23
#define G4_BF16  30

static inline float g4_rd_f16(device const uchar* p) {
    return float(*(device const half*)p);
}

static inline uint g4_rd_u32_u16(device const uchar* p) {
    device const ushort* s = (device const ushort*)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}

static inline float g4_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

static inline float g4_gelu_tanh(float x) {
    // Exact ggml_gelu tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float kS = 0.7978845608028654f; // sqrt(2 / pi)
    constexpr float kC = 0.044715f;
    float inner = kS * x * fma(kC * x, x, 1.0f);
    // Clamp to avoid tanh(inf) -> NaN on extreme magnitudes
    inner = clamp(inner, -15.0f, 15.0f);
    return 0.5f * x * (1.0f + precise::tanh(inner));
}

template <int LPR>
static inline float g4_lane_sum(float v) {
    if (LPR == 32) return simd_sum(v);
    for (ushort o = LPR / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, o);
    return v;
}

// =================================================================================================
// 1. RMSNorm & Super-Fused Post-Norm / Residual / Scale / Next-Norm Kernels
// =================================================================================================
struct G4RmsArgs {
    uint n_embd;
    uint n_tok;
    float eps;
    float scale;      // extra multiplicative scale (e.g. 1.0f or 1/sqrt(n_embd) for MoE router)
    uint has_weight;  // 1 if weight buffer is applied, 0 for unit RMSNorm
    uint has_out_scale;
    uint has_next_norm;
    uint topk;        // used by g4_moe_combine_post_ffn
};

static inline float g4_tg_rms_inv(float ss, uint n_embd, float eps,
                                  ushort sg, ushort lane, threadgroup float* sm) {
    // sm must have 9 floats: sm[0..7] hold per-SG sums, sm[8] holds broadcast result (eliminates back-to-back WAR race!)
    float s = simd_sum(ss);
    if (lane == 0) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) sm[8] = rsqrt(t / float(n_embd) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[8];
}

// Standalone RMSNorm (256 threads/TG, grid=(n_tok, 1, 1))
kernel void g4_rmsnorm(device const float* x      [[buffer(0)]],
                       device const float* w      [[buffer(1)]],
                       device float* y            [[buffer(2)]],
                       constant G4RmsArgs& a      [[buffer(3)]],
                       uint tg                    [[threadgroup_position_in_grid]],
                       ushort sg                  [[simdgroup_index_in_threadgroup]],
                       ushort lane                [[thread_index_in_simdgroup]],
                       ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_tok) return;
    const uint H = a.n_embd;
    device const float* xt = x + ulong(t) * H;
    device float* yt = y + ulong(t) * H;

    threadgroup float sm[9];
    float ss = 0.0f;
    const uint H4 = H >> 2;
    device const float4* x4 = (device const float4*)xt;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = x4[i];
        ss += dot(v, v);
    }
    for (uint i = (H4 << 2) + tid; i < H; i += 256u) {
        float v = xt[i];
        ss = fma(v, v, ss);
    }
    const float inv = g4_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
    device float4* y4 = (device float4*)yt;
    if (a.has_weight) {
        device const float4* w4 = (device const float4*)w;
        for (uint i = tid; i < H4; i += 256u) y4[i] = x4[i] * inv * w4[i];
        for (uint i = (H4 << 2) + tid; i < H; i += 256u) yt[i] = xt[i] * inv * w[i];
    } else {
        for (uint i = tid; i < H4; i += 256u) y4[i] = x4[i] * inv;
        for (uint i = (H4 << 2) + tid; i < H; i += 256u) yt[i] = xt[i] * inv;
    }
}

// Super-fused Post-Attention for Dense layers:
//   attn_out = x + rms_norm(attn_y, post_attn_w)
//   h_ffn    = rms_norm(attn_out, ffn_norm_w)
kernel void g4_post_attn_dense(device const float* x           [[buffer(0)]],
                               device const float* attn_y      [[buffer(1)]],
                               device const float* post_attn_w [[buffer(2)]],
                               device const float* ffn_norm_w  [[buffer(3)]],
                               device float* attn_out          [[buffer(4)]],
                               device float* h_ffn             [[buffer(5)]],
                               constant G4RmsArgs& a           [[buffer(6)]],
                               uint tg                         [[threadgroup_position_in_grid]],
                               ushort sg                       [[simdgroup_index_in_threadgroup]],
                               ushort lane                     [[thread_index_in_simdgroup]],
                               ushort tid                      [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_tok) return;
    const uint H = a.n_embd;
    const uint H4 = H >> 2;
    const ulong off = ulong(t) * H;
    device const float4* x4   = (device const float4*)(x + off);
    device const float4* ay4  = (device const float4*)(attn_y + off);
    device const float4* paw4 = (device const float4*)post_attn_w;
    device const float4* fnw4 = (device const float4*)ffn_norm_w;
    device float4* ao4        = (device float4*)(attn_out + off);
    device float4* hf4        = (device float4*)(h_ffn + off);

    threadgroup float sm[9];
    float ss1 = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = ay4[i];
        ss1 += dot(v, v);
    }
    const float inv1 = g4_tg_rms_inv(ss1, H, a.eps, sg, lane, sm);

    float ss2 = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 aov = x4[i] + ay4[i] * inv1 * paw4[i];
        ao4[i] = aov;
        ss2 += dot(aov, aov);
    }
    const float inv2 = g4_tg_rms_inv(ss2, H, a.eps, sg, lane, sm);
    for (uint i = tid; i < H4; i += 256u) {
        hf4[i] = ao4[i] * inv2 * fnw4[i];
    }
}

// Super-fused Post-Attention for MoE layers (4 outputs in 1 dispatch!):
//   attn_out = x + rms_norm(attn_y, post_attn_w)
//   h_mlp    = rms_norm(attn_out, ffn_norm_w)
//   h_moe    = rms_norm(attn_out, pre_ffw_norm_2_w)
//   r_in     = rms_norm_no_w(attn_out) * inv_sqrt_H * router_scale_w
kernel void g4_post_attn_moe(device const float* x            [[buffer(0)]],
                             device const float* attn_y       [[buffer(1)]],
                             device const float* post_attn_w  [[buffer(2)]],
                             device const float* ffn_norm_w   [[buffer(3)]],
                             device const float* pre_ffw_n2_w [[buffer(4)]],
                             device const float* router_sc_w  [[buffer(5)]],
                             device float* attn_out           [[buffer(6)]],
                             device float* h_mlp              [[buffer(7)]],
                             device float* h_moe              [[buffer(8)]],
                             device float* r_in               [[buffer(9)]],
                             constant G4RmsArgs& a            [[buffer(10)]],
                             uint tg                          [[threadgroup_position_in_grid]],
                             ushort sg                        [[simdgroup_index_in_threadgroup]],
                             ushort lane                      [[thread_index_in_simdgroup]],
                             ushort tid                       [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_tok) return;
    const uint H = a.n_embd;
    const uint H4 = H >> 2;
    const ulong off = ulong(t) * H;
    device const float4* x4   = (device const float4*)(x + off);
    device const float4* ay4  = (device const float4*)(attn_y + off);
    device const float4* paw4 = (device const float4*)post_attn_w;
    device const float4* fn1  = (device const float4*)ffn_norm_w;
    device const float4* fn2  = (device const float4*)pre_ffw_n2_w;
    device const float4* rsc  = (device const float4*)router_sc_w;
    device float4* ao4        = (device float4*)(attn_out + off);
    device float4* hm4        = (device float4*)(h_mlp + off);
    device float4* he4        = (device float4*)(h_moe + off);
    device float4* ri4        = (device float4*)(r_in + off);

    threadgroup float sm[9];
    float ss1 = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = ay4[i];
        ss1 += dot(v, v);
    }
    const float inv1 = g4_tg_rms_inv(ss1, H, a.eps, sg, lane, sm);

    float ss2 = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 aov = x4[i] + ay4[i] * inv1 * paw4[i];
        ao4[i] = aov;
        ss2 += dot(aov, aov);
    }
    const float inv2 = g4_tg_rms_inv(ss2, H, a.eps, sg, lane, sm);
    const float r_inv = inv2 * a.scale; // inv_rms * (1 / sqrt(H))
    for (uint i = tid; i < H4; i += 256u) {
        float4 aov = ao4[i];
        hm4[i] = aov * inv2 * fn1[i];
        he4[i] = aov * inv2 * fn2[i];
        ri4[i] = aov * r_inv * rsc[i];
    }
}

// Super-fused Post-FFN for Dense layers:
//   x = (attn_out + rms_norm(ffn_y, post_ffw_w)) * out_scale
//   if (has_next_norm) h_next = rms_norm(x, next_norm_w)
kernel void g4_post_ffn_dense(device const float* attn_out    [[buffer(0)]],
                              device const float* ffn_y       [[buffer(1)]],
                              device const float* post_ffw_w  [[buffer(2)]],
                              device const float* out_scale_p [[buffer(3)]],
                              device const float* next_norm_w [[buffer(4)]],
                              device float* x_out             [[buffer(5)]],
                              device float* h_next            [[buffer(6)]],
                              constant G4RmsArgs& a           [[buffer(7)]],
                              uint tg                         [[threadgroup_position_in_grid]],
                              ushort sg                       [[simdgroup_index_in_threadgroup]],
                              ushort lane                     [[thread_index_in_simdgroup]],
                              ushort tid                      [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_tok) return;
    const uint H = a.n_embd;
    const uint H4 = H >> 2;
    const ulong off = ulong(t) * H;
    device const float4* ao4 = (device const float4*)(attn_out + off);
    device const float4* fy4 = (device const float4*)(ffn_y + off);
    device const float4* pw4 = (device const float4*)post_ffw_w;
    device float4* xo4       = (device float4*)(x_out + off);

    threadgroup float sm[9];
    float ss1 = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = fy4[i];
        ss1 += dot(v, v);
    }
    const float inv1 = g4_tg_rms_inv(ss1, H, a.eps, sg, lane, sm);
    const float ls = a.has_out_scale ? out_scale_p[0] : 1.0f;

    float ss2 = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 xv = (ao4[i] + fy4[i] * inv1 * pw4[i]) * ls;
        xo4[i] = xv;
        if (a.has_next_norm) ss2 += dot(xv, xv);
    }
    if (a.has_next_norm) {
        const float inv2 = g4_tg_rms_inv(ss2, H, a.eps, sg, lane, sm);
        device const float4* nw4 = (device const float4*)next_norm_w;
        device float4* hn4       = (device float4*)(h_next + off);
        for (uint i = tid; i < H4; i += 256u) {
            hn4[i] = xo4[i] * inv2 * nw4[i];
        }
    }
}

// Super-fused MoE combine + Post-FFN (all 3 post-norms + combine + residual + layer_scale + next attn_norm in 1 pass!):
//   y_moe = sum_{k=0..topk-1} w[t,k] * moe_ye[t,k]   (when topk > 0; if topk == 0, reads pre-combined y_moe at moe_ye)
//   c     = rms_norm(y_mlp, post_ffw_n1) + rms_norm(y_moe, post_ffw_n2)
//   x     = (attn_out + rms_norm(c, post_ffw_norm)) * out_scale
//   if (has_next_norm) h_next = rms_norm(x, next_norm_w)
kernel void g4_post_ffn_moe(device const float* attn_out     [[buffer(0)]],
                            device const float* y_mlp        [[buffer(1)]],
                            device const float* moe_ye       [[buffer(2)]],
                            device const float* rt_wts       [[buffer(3)]],
                            device const float* post_ffw_n1  [[buffer(4)]],
                            device const float* post_ffw_n2  [[buffer(5)]],
                            device const float* post_ffw_w   [[buffer(6)]],
                            device const float* out_scale_p  [[buffer(7)]],
                            device const float* next_norm_w  [[buffer(8)]],
                            device float* x_out              [[buffer(9)]],
                            device float* h_next             [[buffer(10)]],
                            constant G4RmsArgs& a            [[buffer(11)]],
                            uint tg                          [[threadgroup_position_in_grid]],
                            ushort sg                        [[simdgroup_index_in_threadgroup]],
                            ushort lane                      [[thread_index_in_simdgroup]],
                            ushort tid                       [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_tok) return;
    const uint H = a.n_embd;
    const uint H4 = H >> 2;
    const ulong off = ulong(t) * H;
    device const float4* ao4  = (device const float4*)(attn_out + off);
    device const float4* ym4  = (device const float4*)(y_mlp + off);
    device const float4* pn1  = (device const float4*)post_ffw_n1;
    device const float4* pn2  = (device const float4*)post_ffw_n2;
    device const float4* pw   = (device const float4*)post_ffw_w;
    device float4* xo4        = (device float4*)(x_out + off);

    threadgroup float sm[9];
    const uint K = a.topk;
    device const float* wt = rt_wts + ulong(t) * max(K, 1u);
    const float ls = a.has_out_scale ? out_scale_p[0] : 1.0f;

    if (H4 <= 1024u) {
        // Fast register-resident path (covers H <= 4096, e.g. 26B-A4B H=2816: max 3 float4s/thread -> 0 temp global R/W!)
        float4 vm_r[4], ve_r[4];
        float ss_mlp = 0.0f, ss_moe = 0.0f;
        uint n_it = 0u;
        for (uint i = tid; i < H4; i += 256u, ++n_it) {
            float4 vm = ym4[i];
            vm_r[n_it] = vm;
            ss_mlp += dot(vm, vm);
            float4 ve = float4(0.0f);
            if (K > 0u) {
                for (uint k = 0u; k < K; ++k) {
                    device const float4* ek = (device const float4*)(moe_ye + (ulong(t) * K + k) * H);
                    ve = fma(float4(wt[k]), ek[i], ve);
                }
            } else {
                ve = ((device const float4*)(moe_ye + off))[i];
            }
            ve_r[n_it] = ve;
            ss_moe += dot(ve, ve);
        }
        const float inv_mlp = g4_tg_rms_inv(ss_mlp, H, a.eps, sg, lane, sm);
        const float inv_moe = g4_tg_rms_inv(ss_moe, H, a.eps, sg, lane, sm);

        float ss_c = 0.0f;
        for (uint j = 0u, i = tid; j < n_it; ++j, i += 256u) {
            float4 cv = vm_r[j] * inv_mlp * pn1[i] + ve_r[j] * inv_moe * pn2[i];
            ve_r[j] = cv;
            ss_c += dot(cv, cv);
        }
        const float inv_c = g4_tg_rms_inv(ss_c, H, a.eps, sg, lane, sm);

        float ss_x = 0.0f;
        for (uint j = 0u, i = tid; j < n_it; ++j, i += 256u) {
            float4 xv = (ao4[i] + ve_r[j] * inv_c * pw[i]) * ls;
            xo4[i] = xv;
            ve_r[j] = xv;
            if (a.has_next_norm) ss_x += dot(xv, xv);
        }
        if (a.has_next_norm) {
            const float inv_x = g4_tg_rms_inv(ss_x, H, a.eps, sg, lane, sm);
            device const float4* nw4 = (device const float4*)next_norm_w;
            device float4* hn4       = (device float4*)(h_next + off);
            for (uint j = 0u, i = tid; j < n_it; ++j, i += 256u) {
                hn4[i] = ve_r[j] * inv_x * nw4[i];
            }
        }
        return;
    }

    // Generic path for H > 4096
    float ss_mlp = 0.0f;
    float ss_moe = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 vm = ym4[i];
        ss_mlp += dot(vm, vm);
        float4 ve = float4(0.0f);
        if (K > 0u) {
            for (uint k = 0u; k < K; ++k) {
                device const float4* ek = (device const float4*)(moe_ye + (ulong(t) * K + k) * H);
                ve = fma(float4(wt[k]), ek[i], ve);
            }
        } else {
            ve = ((device const float4*)(moe_ye + off))[i];
        }
        xo4[i] = ve;
        ss_moe += dot(ve, ve);
    }
    const float inv_mlp = g4_tg_rms_inv(ss_mlp, H, a.eps, sg, lane, sm);
    const float inv_moe = g4_tg_rms_inv(ss_moe, H, a.eps, sg, lane, sm);

    // Pass 2: combine c = rms_norm(y_mlp, pn1) + rms_norm(y_moe, pn2), write c into xo4, get ss_c
    float ss_c = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 cv = ym4[i] * inv_mlp * pn1[i] + xo4[i] * inv_moe * pn2[i];
        xo4[i] = cv;
        ss_c += dot(cv, cv);
    }
    const float inv_c = g4_tg_rms_inv(ss_c, H, a.eps, sg, lane, sm);

    // Pass 3: x = (attn_out + rms_norm(c, pw)) * ls
    float ss_x = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 xv = (ao4[i] + xo4[i] * inv_c * pw[i]) * ls;
        xo4[i] = xv;
        if (a.has_next_norm) ss_x += dot(xv, xv);
    }
    if (a.has_next_norm) {
        const float inv_x = g4_tg_rms_inv(ss_x, H, a.eps, sg, lane, sm);
        device const float4* nw4 = (device const float4*)next_norm_w;
        device float4* hn4       = (device float4*)(h_next + off);
        for (uint i = tid; i < H4; i += 256u) {
            hn4[i] = xo4[i] * inv_x * nw4[i];
        }
    }
}

// =================================================================================================
// 2. Fused Q/K/V Prep + NEOX/Proportional RoPE + Q8_0 / FP16 KV Cache Write
// =================================================================================================
struct G4QkvArgs {
    uint pos0;
    uint n_tok;
    uint n_head;
    uint n_head_kv;
    uint head_dim;      // 256 (SWA) or 512 (Full)
    uint n_rot;         // 256 (SWA) or 512 (Full)
    uint kv_cap;        // SWA ring capacity (sliding_window + 16) or max_seq_len (Full)
    uint is_swa;        // 1 -> ring slot = pos % kv_cap, 0 -> linear slot = pos
    uint write_kv;      // 1 -> write K & V into KV cache, 0 -> KV-shared layer (Q only)
    uint has_v;         // 1 -> read V from v_in, 0 -> alternative attention (read raw K from k_in!)
    uint kv_bits;       // 8 (Q8_0: 32 int8 + 1 half scale per 32 elems) or 16 (FP16)
    float eps;
    uint q_layout_pf;   // 0 -> [n_tok, n_head, hd] FP32 (decode); 1 -> [n_head, q_stride_pf, hd] FP16 (prefill MMA)
    uint q_stride_pf;   // M_pad (multiple of 64) when q_layout_pf == 1
    uint pad0;
    uint pad1;
};

// Grid: (n_head + (write_kv ? 2*n_head_kv : 0), q_layout_pf ? q_stride_pf : n_tok, 1), Threads: (256, 1, 1)
// Supports both head_dim=256 (1 elem/thread) and head_dim=512 (2 elems/thread, pairs at (j, j+n_rot/2)!)
kernel void g4_qkv_prep_kv(device const float* q_in      [[buffer(0)]],
                           device const float* k_in      [[buffer(1)]],
                           device const float* v_in      [[buffer(2)]],
                           device const float* q_norm_w  [[buffer(3)]],
                           device const float* k_norm_w  [[buffer(4)]],
                           device const float* inv_freq  [[buffer(5)]], // [n_rot/2] precomputed 1/(base^(2j/n_rot) * factor[j]) (0.0 if factor>=1e20)
                           device float* q_out           [[buffer(6)]],
                           device uchar* kv_k            [[buffer(7)]], // [kv_cap, n_head_kv, head_dim] FP16 or Q8_0 (char + half scale in kv_ksc)
                           device uchar* kv_v            [[buffer(8)]],
                           device half* kv_ksc           [[buffer(9)]], // [kv_cap, n_head_kv, head_dim/32] (for kv_bits==8)
                           device half* kv_vsc           [[buffer(10)]],
                           constant G4QkvArgs& a         [[buffer(11)]],
                           uint2 tg                      [[threadgroup_position_in_grid]],
                           ushort sg                     [[simdgroup_index_in_threadgroup]],
                           ushort lane                   [[thread_index_in_simdgroup]],
                           ushort tid                    [[thread_index_in_threadgroup]]) {
    const uint hid = tg.x;
    const uint t = tg.y;
    const uint hd = a.head_dim;
    const bool is_q = (hid < a.n_head);
    if (t >= a.n_tok) {
        // Zero-pad tail rows [n_tok, M_pad) for prefill MMA safe unguarded simdgroup_load!
        if (a.q_layout_pf && is_q && t < a.q_stride_pf) {
            device half* dst = ((device half*)q_out) + (ulong(hid) * a.q_stride_pf + t) * hd;
            for (uint i = tid; i < hd; i += 256u) dst[i] = 0.0h;
        }
        return;
    }
    const uint half_rot = a.n_rot >> 1;
    const uint pos = a.pos0 + t;
    const uint slot = a.is_swa ? (pos % a.kv_cap) : pos;

    threadgroup float sm[9];
    threadgroup float buf[512]; // holds full head (256 or 512) for clean NEOX pair rotation & Q8_0 block quantization

    const bool is_k = (!is_q && hid < a.n_head + a.n_head_kv);
    const uint kh = is_q ? hid : (is_k ? (hid - a.n_head) : (hid - a.n_head - a.n_head_kv));

    device const float* src = is_q
        ? (q_in + (ulong(t) * a.n_head + kh) * hd)
        : ((is_k || !a.has_v)
            ? (k_in + (ulong(t) * a.n_head_kv + kh) * hd)
            : (v_in + (ulong(t) * a.n_head_kv + kh) * hd));

    // Step 1: Load head into TG memory & compute RMS
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = src[i];
        buf[i] = v;
        ss = fma(v, v, ss);
    }
    const float inv = g4_tg_rms_inv(ss, hd, a.eps, sg, lane, sm);

    // Step 2: Apply RMSNorm weight (Q & K have weights; V has unit RMSNorm with NO weight!)
    if (is_q) {
        for (uint i = tid; i < hd; i += 256u) buf[i] = buf[i] * inv * q_norm_w[i];
    } else if (is_k) {
        for (uint i = tid; i < hd; i += 256u) buf[i] = buf[i] * inv * k_norm_w[i];
    } else {
        for (uint i = tid; i < hd; i += 256u) buf[i] = buf[i] * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Apply NEOX / Proportional RoPE to Q and K (NOT V!)
    if (is_q || is_k) {
        if (tid < half_rot) {
            const float fr = inv_freq[tid];
            if (fr != 0.0f) {
                const float ang = float(pos) * fr;
                float s, c;
                s = sincos(ang, c);
                const float x0 = buf[tid];
                const float x1 = buf[tid + half_rot];
                buf[tid]            = x0 * c - x1 * s;
                buf[tid + half_rot] = x0 * s + x1 * c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 4: Write output (Q -> FP32 [t, qh, hd] or FP16 [qh, t, hd]; K/V -> FP16 or Q8_0 KV cache)
    if (is_q) {
        if (a.q_layout_pf) {
            device half* dst = ((device half*)q_out) + (ulong(kh) * a.q_stride_pf + t) * hd;
            for (uint i = tid; i < hd; i += 256u) dst[i] = half(clamp(buf[i], -65500.0f, 65500.0f));
        } else {
            device float* dst = q_out + (ulong(t) * a.n_head + kh) * hd;
            for (uint i = tid; i < hd; i += 256u) dst[i] = buf[i];
        }
        return;
    }

    const ulong kv_head_idx = ulong(slot) * a.n_head_kv + kh;
    if (a.kv_bits == 16u) {
        device half* dst = (device half*)(is_k ? kv_k : kv_v) + kv_head_idx * hd;
        for (uint i = tid; i < hd; i += 256u) dst[i] = half(buf[i]);
    } else {
        // Q8_0 blockwise (32 elements per block = 1 simdgroup!)
        // For hd=256: 8 blocks -> 1 block per SG (8 SGs = 256 threads).
        // For hd=512: 16 blocks -> 2 blocks per SG!
        device char* qdst = (device char*)(is_k ? kv_k : kv_v) + kv_head_idx * hd;
        device half* sdst = (is_k ? kv_ksc : kv_vsc) + kv_head_idx * (hd >> 5);
        const uint n_blk = hd >> 5;
        for (uint b = sg; b < n_blk; b += 8u) {
            const float v = buf[b * 32u + lane];
            const float amax = simd_max(fabs(v));
            const float d = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qdst[b * 32u + lane] = char(clamp(rint(v * id), -127.0f, 127.0f));
            if (lane == 0) sdst[b] = half(d);
        }
    }
}

// =================================================================================================
// 3. GQA-Grouped Split-KV FlashDecoding (hd=256 SWA & hd=512 Full, scale=1.0f) + Tiled Prefill
// =================================================================================================
struct G4AttnArgs {
    uint pos0;
    uint n_tok;
    uint n_head;
    uint n_head_kv;
    uint head_dim;      // 256 or 512
    uint kv_cap;        // SWA ring capacity or max_seq_len
    uint is_swa;
    uint sliding_window;
    uint kv_bits;       // 8 or 16
    uint n_parts;       // Split-KV partitions (1..32)
    uint part_size;     // KV positions per partition
    uint q_stride_pf;   // M_pad (multiple of 64) for prefill MMA
};

// Zero-Barrier 4-SG Strided Vectorized FlashDecoding (M = 1..8, hd = 256 or 512, scale = 1.0f):
//   Grid: (n_parts, n_head, n_tok), Threads: (128, 1, 1) = 4 SGs
//   Each SG strides kp += 4 with 100% coalesced 128-byte char4/half4 loads and ZERO TG barriers inside the KV loop!
//   Single 4-SG merge after the loop via 8 KB sm_o[4][512]. Writes directly to attn_y when n_parts == 1!
kernel void g4_attn_decode_part(device const float* q_buf   [[buffer(0)]],
                                device const uchar* kv_k    [[buffer(1)]],
                                device const uchar* kv_v    [[buffer(2)]],
                                device const half* kv_ksc   [[buffer(3)]],
                                device const half* kv_vsc   [[buffer(4)]],
                                device float* part_o        [[buffer(5)]], // [n_tok, n_head, n_parts, head_dim]
                                device float* part_ml       [[buffer(6)]], // [n_tok, n_head, n_parts, 2] (m, l)
                                device float* attn_y        [[buffer(7)]], // [n_tok, n_head, head_dim] (used when n_parts==1)
                                constant G4AttnArgs& a      [[buffer(8)]],
                                uint3 tg                    [[threadgroup_position_in_grid]],
                                ushort sg                   [[simdgroup_index_in_threadgroup]],
                                ushort lane                 [[thread_index_in_simdgroup]],
                                ushort tid                  [[thread_index_in_threadgroup]]) {
    const uint part = tg.x;
    const uint qh   = tg.y;
    const uint t    = tg.z;
    if (part >= a.n_parts || qh >= a.n_head || t >= a.n_tok) return;

    const uint hd = a.head_dim; // 256 or 512
    const bool hd512 = (hd == 512u);
    const uint gqa = a.n_head / a.n_head_kv;
    const uint kh  = qh / gqa;
    const uint q_pos = a.pos0 + t;

    const uint win_lo = (a.is_swa && q_pos >= a.sliding_window) ? (q_pos + 1u - a.sliding_window) : 0u;
    const uint win_hi = q_pos + 1u;
    const uint kv_lo = win_lo + part * a.part_size;
    const uint kv_hi = min(win_hi, kv_lo + a.part_size);

    // Load Q into float4 registers aligned to Q8_0 32-elem blocks:
    //   lane 0..31 -> float4 indices {lane, lane+32 [, lane+64, lane+96]} -> 100% coalesced 128B cache-line loads!
    device const float4* qp4 = (device const float4*)(q_buf + (ulong(t) * a.n_head + qh) * hd);
    const float4 q0 = qp4[lane];
    const float4 q1 = qp4[lane + 32u];
    const float4 q2 = hd512 ? qp4[lane + 64u] : float4(0.0f);
    const float4 q3 = hd512 ? qp4[lane + 96u] : float4(0.0f);

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const uint nb = hd >> 5;
    const uint b0 = lane >> 3;       // 0..3
    const uint b1 = b0 + 4u;         // 4..7
    const uint b2 = b0 + 8u;         // 8..11
    const uint b3 = b0 + 12u;        // 12..15

    for (uint kp = kv_lo + uint(sg); kp < kv_hi; kp += 4u) {
        const uint slot = a.is_swa ? (kp % a.kv_cap) : kp;
        const ulong kh_idx = ulong(slot) * a.n_head_kv + kh;
        float d;
        float4 v0, v1, v2 = float4(0.0f), v3 = float4(0.0f);
        if (a.kv_bits == 16u) {
            device const half4* k4 = (device const half4*)kv_k + kh_idx * (hd >> 2);
            device const half4* v4 = (device const half4*)kv_v + kh_idx * (hd >> 2);
            d = dot(q0, float4(k4[lane])) + dot(q1, float4(k4[lane + 32u]));
            if (hd512) d += dot(q2, float4(k4[lane + 64u])) + dot(q3, float4(k4[lane + 96u]));
            v0 = float4(v4[lane]);
            v1 = float4(v4[lane + 32u]);
            if (hd512) {
                v2 = float4(v4[lane + 64u]);
                v3 = float4(v4[lane + 96u]);
            }
        } else {
            device const char4* k4 = (device const char4*)kv_k + kh_idx * (hd >> 2);
            device const char4* v4 = (device const char4*)kv_v + kh_idx * (hd >> 2);
            device const half* ks = kv_ksc + kh_idx * nb;
            device const half* vs = kv_vsc + kh_idx * nb;
            d = dot(q0, float4(k4[lane])) * float(ks[b0])
              + dot(q1, float4(k4[lane + 32u])) * float(ks[b1]);
            if (hd512) {
                d += dot(q2, float4(k4[lane + 64u])) * float(ks[b2])
                   + dot(q3, float4(k4[lane + 96u])) * float(ks[b3]);
            }
            v0 = float4(v4[lane]) * float(vs[b0]);
            v1 = float4(v4[lane + 32u]) * float(vs[b1]);
            if (hd512) {
                v2 = float4(v4[lane + 64u]) * float(vs[b2]);
                v3 = float4(v4[lane + 96u]) * float(vs[b3]);
            }
        }
        const float score = simd_sum(d); // scale = 1.0f, ZERO TG barrier!
        const float m_new = max(m_max, score);
        const float alpha = (m_max > -1e30f) ? exp(m_max - m_new) : 0.0f;
        const float pw = exp(score - m_new);
        l_sum = fma(l_sum, alpha, pw);
        o0 = fma(o0, alpha, pw * v0);
        o1 = fma(o1, alpha, pw * v1);
        if (hd512) {
            o2 = fma(o2, alpha, pw * v2);
            o3 = fma(o3, alpha, pw * v3);
        }
        m_max = m_new;
    }

    // Single 4-SG merge after the loop (8 KB TGSRAM)
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_o[4][128];
    if (lane == 0) { sm_m[sg] = m_max; sm_l[sg] = l_sum; }
    sm_o[sg][lane]       = o0;
    sm_o[sg][lane + 32u] = o1;
    if (hd512) {
        sm_o[sg][lane + 64u] = o2;
        sm_o[sg][lane + 96u] = o3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_f4 = hd >> 2; // 64 or 128
    if (tid < n_f4) {
        float m_tot = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float l_tot = 0.0f;
        float4 of = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (sm_l[s] > 0.0f) {
                const float w = exp(sm_m[s] - m_tot);
                l_tot = fma(w, sm_l[s], l_tot);
                of = fma(float4(w), sm_o[s][tid], of);
            }
        }
        if (a.n_parts == 1u) {
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            device float4* dst = (device float4*)(attn_y + (ulong(t) * a.n_head + qh) * hd);
            dst[tid] = of * inv_l;
        } else {
            const ulong base = ((ulong(t) * a.n_head + qh) * a.n_parts + part);
            device float4* po = (device float4*)(part_o + base * hd);
            po[tid] = of;
            if (tid == 0) {
                part_ml[base * 2ul]     = m_tot;
                part_ml[base * 2ul + 1] = l_tot;
            }
        }
    }
}

// Merge Split-KV partitions: Grid (n_head, n_tok, 1), Threads (128, 1, 1)
kernel void g4_attn_decode_merge(device const float* part_o  [[buffer(0)]],
                                 device const float* part_ml [[buffer(1)]],
                                 device float* attn_y        [[buffer(2)]],
                                 constant G4AttnArgs& a      [[buffer(3)]],
                                 uint2 tg                    [[threadgroup_position_in_grid]],
                                 ushort tid                  [[thread_index_in_threadgroup]]) {
    const uint qh = tg.x;
    const uint t  = tg.y;
    const uint hd = a.head_dim;
    const uint n_f4 = hd >> 2; // 64 or 128
    if (qh >= a.n_head || t >= a.n_tok || tid >= n_f4) return;
    const ulong hbase = (ulong(t) * a.n_head + qh) * a.n_parts;

    float m_tot = -INFINITY;
    for (uint p = 0u; p < a.n_parts; ++p) {
        m_tot = max(m_tot, part_ml[(hbase + p) * 2ul]);
    }
    float l_tot = 0.0f;
    float4 o = float4(0.0f);
    for (uint p = 0u; p < a.n_parts; ++p) {
        const float mp = part_ml[(hbase + p) * 2ul];
        const float lp = part_ml[(hbase + p) * 2ul + 1];
        if (lp <= 0.0f) continue;
        const float w = exp(mp - m_tot);
        l_tot = fma(w, lp, l_tot);
        device const float4* po = (device const float4*)(part_o + (hbase + p) * hd);
        o = fma(float4(w), po[tid], o);
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    device float4* dst = (device float4*)(attn_y + (ulong(t) * a.n_head + qh) * hd);
    dst[tid] = o * inv_l;
}

// =================================================================================================
// Apple7 Hardware simdgroup_half8x8 -> FP32 MMA FlashAttention Prefill (SWA hd=256 & Full hd=512)
// =================================================================================================
// Helper: load 32 contiguous elements (1 Q8_0 block) of K or V into TGSRAM tile
static inline void g4_ld_kv_blk32(threadgroup half* dst_ptr,
                                  device const uchar* kv_buf,
                                  device const half* kv_sc,
                                  uint kp, uint valid_row, uint ch, uint hd, uint kv_cap,
                                  uint is_swa, uint n_head_kv, uint kh, uint kv_bits) {
    threadgroup half4* dst = (threadgroup half4*)dst_ptr;
    if (valid_row) {
        const uint slot = is_swa ? (kp % kv_cap) : kp;
        const ulong kh_idx = ulong(slot) * n_head_kv + kh;
        if (kv_bits == 16u) {
            device const uint4* hp = (device const uint4*)(kv_buf + (kh_idx * hd + ch * 32u) * 2ul);
            threadgroup uint4* du4 = (threadgroup uint4*)dst_ptr;
            du4[0] = hp[0]; du4[1] = hp[1]; du4[2] = hp[2]; du4[3] = hp[3];
        } else {
            const half4 hs = half4(kv_sc[kh_idx * (hd >> 5) + ch]);
            device const uint4* qp = (device const uint4*)(kv_buf + kh_idx * hd + ch * 32u);
            const uint4 u0 = qp[0], u1 = qp[1];
            dst[0] = half4(as_type<char4>(u0.x)) * hs;
            dst[1] = half4(as_type<char4>(u0.y)) * hs;
            dst[2] = half4(as_type<char4>(u0.z)) * hs;
            dst[3] = half4(as_type<char4>(u0.w)) * hs;
            dst[4] = half4(as_type<char4>(u1.x)) * hs;
            dst[5] = half4(as_type<char4>(u1.y)) * hs;
            dst[6] = half4(as_type<char4>(u1.z)) * hs;
            dst[7] = half4(as_type<char4>(u1.w)) * hs;
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) dst[i] = half4(0.0h);
    }
}

// SWA / hd=256 Hardware MMA FlashAttention Prefill (ZERO-SPILL 32-reg FP32 O!):
//   BQ = 32, BK = 32, 256 threads = 8 SGs, 23.5 KB TGSRAM:
//   - QK^T: sg_q = sg>>1 (4 Q-blocks x 8 rows), sg_k = sg&1 (2 K-halves x 16 cols -> s0, s1)
//   - PV:   qh = sg>>2 (2 Q-halves x 16 rows), dq = sg&3 (4 D-quarters x 64 dims -> O0[8], O1[8] = ONLY 32 FP32 regs!)
//   Grid: ((n_tok + 31) / 32, n_head, 1), Threads: (256, 1, 1)
kernel void g4_attn_prefill_mma256(device const half* q_h    [[buffer(0)]], // [n_head, q_stride_pf, 256]
                                   device const uchar* kv_k  [[buffer(1)]],
                                   device const uchar* kv_v  [[buffer(2)]],
                                   device const half* kv_ksc [[buffer(3)]],
                                   device const half* kv_vsc [[buffer(4)]],
                                   device float* attn_y      [[buffer(5)]], // [n_tok, n_head, 256]
                                   constant G4AttnArgs& a    [[buffer(6)]],
                                   uint2 tg                  [[threadgroup_position_in_grid]],
                                   ushort sg                 [[simdgroup_index_in_threadgroup]],
                                   ushort lane               [[thread_index_in_simdgroup]],
                                   ushort tid                [[thread_index_in_threadgroup]]) {
    const uint t0 = tg.x * 32u;
    const uint qh = tg.y;
    if (qh >= a.n_head || t0 >= a.n_tok) return;

    constexpr uint STR = 264u;
    constexpr float kLog2E = 1.4426950408889634f;
    threadgroup half  sKV[32][STR]; // 16.5 KB
    threadgroup float sS[32][36];   //  4.5 KB
    threadgroup half  sP[32][36];   //  2.25 KB
    threadgroup float sA[32];       //  128 B
    threadgroup float sL[32];       //  128 B

    const uint gqa  = a.n_head / a.n_head_kv;
    const uint kh   = qh / gqa;
    const uint sg_q = uint(sg) >> 1; // 0..3 -> 8 Q-rows for QK^T & softmax
    const uint sg_k = uint(sg) & 1u; // 0..1 -> 16 K-cols for QK^T
    const uint pv_q = uint(sg) >> 2; // 0..1 -> 16 Q-rows (2 blocks of 8) for PV
    const uint pv_d = uint(sg) & 3u; // 0..3 -> 64 D-dims (8 tiles of 8) for PV
    const uint qid  = uint(lane) >> 2;
    const uint fm   = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn   = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    const uint my_r  = sg_q * 8u + fm;
    const uint my_t0 = t0 + sg_q * 8u;
    const uint my_t  = my_t0 + fm;
    const bool valid_q = (my_t < a.n_tok);
    const uint q_pos = a.pos0 + my_t;
    const uint my_win_lo = (a.is_swa && q_pos >= a.sliding_window) ? (q_pos + 1u - a.sliding_window) : 0u;

    const uint t_last = min(t0 + 31u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + t0;
    const uint q_pos_max = a.pos0 + t_last;
    const uint kv_lo = (a.is_swa && q_pos_min >= a.sliding_window) ? (q_pos_min + 1u - a.sliding_window) : 0u;
    const uint kv_hi = q_pos_max + 1u;
    const uint win_lo_max = (a.is_swa && q_pos_max >= a.sliding_window) ? (q_pos_max + 1u - a.sliding_window) : 0u;

    device const half* qp = q_h + (ulong(qh) * a.q_stride_pf + my_t0) * 256ul;

    // ONLY 16 FP32 simdgroup matrices = 32 FP32 regs/thread -> ZERO register spill!
    simdgroup_float8x8 O0[8], O1[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        O0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        O1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_r = -INFINITY;
    float l_r = 0.0f;
    if (tid < 32u) sL[tid] = 0.0f;

    const uint kr = uint(tid) >> 3; // 0..31
    const uint ch = uint(tid) & 7u; // 0..7 (32 elems)

    for (uint kb = kv_lo; kb < kv_hi; kb += 32u) {
        const uint tile_k = min(32u, kv_hi - kb);
        // Phase 1: Load K tile into sKV[32][264]
        g4_ld_kv_blk32(&sKV[kr][ch * 32u], kv_k, kv_ksc, kb + kr, (kr < tile_k), ch, 256u,
                       a.kv_cap, a.is_swa, a.n_head_kv, kh, a.kv_bits);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: 1x2 QK^T -> FP32 simdgroup_float8x8 (ALL 8 SGs busy!)
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = s0;
        const uint k_off = sg_k * 16u;
        #pragma unroll
        for (uint kk = 0u; kk < 256u; kk += 8u) {
            simdgroup_half8x8 qa, k0, k1;
            simdgroup_load(qa, qp + kk, 256u);
            simdgroup_load(k0, &sKV[k_off + 0u][kk], STR, ulong2(0, 0), true);
            simdgroup_load(k1, &sKV[k_off + 8u][kk], STR, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qa, k0, s0);
            simdgroup_multiply_accumulate(s1, qa, k1, s1);
        }
        *(threadgroup float2*)(&sS[my_r][k_off + 0u + fn]) = float2(s0.thread_elements()[0], s0.thread_elements()[1]);
        *(threadgroup float2*)(&sS[my_r][k_off + 8u + fn]) = float2(s1.thread_elements()[0], s1.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Load V into sKV CONCURRENT with 4-lane softmax on sS (sg_k == 0 handles all 32 rows)
        g4_ld_kv_blk32(&sKV[kr][ch * 32u], kv_v, kv_vsc, kb + kr, (kr < tile_k), ch, 256u,
                       a.kv_cap, a.is_swa, a.n_head_kv, kh, a.kv_bits);

        if (sg_k == 0u) {
            const bool interior = (kb + 32u <= q_pos_min) && (!a.is_swa || kb >= win_lo_max);
            float2 sv0 = *(threadgroup float2*)(&sS[my_r][0u  + fn]);
            float2 sv1 = *(threadgroup float2*)(&sS[my_r][8u  + fn]);
            float2 sv2 = *(threadgroup float2*)(&sS[my_r][16u + fn]);
            float2 sv3 = *(threadgroup float2*)(&sS[my_r][24u + fn]);
            float v0 = sv0.x * kLog2E, v1 = sv0.y * kLog2E;
            float v2 = sv1.x * kLog2E, v3 = sv1.y * kLog2E;
            float v4 = sv2.x * kLog2E, v5 = sv2.y * kLog2E;
            float v6 = sv3.x * kLog2E, v7 = sv3.y * kLog2E;
            bool ok0 = true, ok1 = true, ok2 = true, ok3 = true;
            bool ok4 = true, ok5 = true, ok6 = true, ok7 = true;
            if (!interior) {
                const uint c0 = 0u  + fn, c1 = 1u  + fn, c2 = 8u  + fn, c3 = 9u  + fn;
                const uint c4 = 16u + fn, c5 = 17u + fn, c6 = 24u + fn, c7 = 25u + fn;
                ok0 = valid_q && (c0 < tile_k) && (kb + c0 <= q_pos) && (kb + c0 >= my_win_lo);
                ok1 = valid_q && (c1 < tile_k) && (kb + c1 <= q_pos) && (kb + c1 >= my_win_lo);
                ok2 = valid_q && (c2 < tile_k) && (kb + c2 <= q_pos) && (kb + c2 >= my_win_lo);
                ok3 = valid_q && (c3 < tile_k) && (kb + c3 <= q_pos) && (kb + c3 >= my_win_lo);
                ok4 = valid_q && (c4 < tile_k) && (kb + c4 <= q_pos) && (kb + c4 >= my_win_lo);
                ok5 = valid_q && (c5 < tile_k) && (kb + c5 <= q_pos) && (kb + c5 >= my_win_lo);
                ok6 = valid_q && (c6 < tile_k) && (kb + c6 <= q_pos) && (kb + c6 >= my_win_lo);
                ok7 = valid_q && (c7 < tile_k) && (kb + c7 <= q_pos) && (kb + c7 >= my_win_lo);
                if (!ok0) v0 = -INFINITY; if (!ok1) v1 = -INFINITY;
                if (!ok2) v2 = -INFINITY; if (!ok3) v3 = -INFINITY;
                if (!ok4) v4 = -INFINITY; if (!ok5) v5 = -INFINITY;
                if (!ok6) v6 = -INFINITY; if (!ok7) v7 = -INFINITY;
            }
            float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
            lm = max(lm, simd_shuffle_xor(lm, 1u));
            lm = max(lm, simd_shuffle_xor(lm, 8u));
            const float mo = m_r, mn = max(mo, lm);
            const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
            const bool fm_ok = (mn != -INFINITY);
            const float p0 = (ok0 && fm_ok) ? exp2(v0 - mn) : 0.0f, p1 = (ok1 && fm_ok) ? exp2(v1 - mn) : 0.0f;
            const float p2 = (ok2 && fm_ok) ? exp2(v2 - mn) : 0.0f, p3 = (ok3 && fm_ok) ? exp2(v3 - mn) : 0.0f;
            const float p4 = (ok4 && fm_ok) ? exp2(v4 - mn) : 0.0f, p5 = (ok5 && fm_ok) ? exp2(v5 - mn) : 0.0f;
            const float p6 = (ok6 && fm_ok) ? exp2(v6 - mn) : 0.0f, p7 = (ok7 && fm_ok) ? exp2(v7 - mn) : 0.0f;
            float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
            ls += simd_shuffle_xor(ls, 1u);
            ls += simd_shuffle_xor(ls, 8u);
            l_r = fma(l_r, al, ls);
            m_r = mn;
            *(threadgroup half2*)(&sP[my_r][0u  + fn]) = half2(p0, p1);
            *(threadgroup half2*)(&sP[my_r][8u  + fn]) = half2(p2, p3);
            *(threadgroup half2*)(&sP[my_r][16u + fn]) = half2(p4, p5);
            *(threadgroup half2*)(&sP[my_r][24u + fn]) = half2(p6, p7);
            if (fn == 0u) { sA[my_r] = al; sL[my_r] = l_r; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4: FP32 rescale O0/O1 + 2x8 PV MMA (2x less sKV traffic, ZERO spill!)
        const uint rb = pv_q * 16u;
        const float a0 = sA[rb + 0u + fm];
        const float a1 = sA[rb + 8u + fm];
        if (simd_any((a0 != 1.0f) || (a1 != 1.0f))) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                O0[j].thread_elements()[0] = (a0 == 0.0f) ? 0.0f : (O0[j].thread_elements()[0] * a0);
                O0[j].thread_elements()[1] = (a0 == 0.0f) ? 0.0f : (O0[j].thread_elements()[1] * a0);
                O1[j].thread_elements()[0] = (a1 == 0.0f) ? 0.0f : (O1[j].thread_elements()[0] * a1);
                O1[j].thread_elements()[1] = (a1 == 0.0f) ? 0.0f : (O1[j].thread_elements()[1] * a1);
            }
        }
        const uint d_off = pv_d * 64u;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 p0, p1;
            simdgroup_load(p0, &sP[rb + 0u][kk], 36u);
            simdgroup_load(p1, &sP[rb + 8u][kk], 36u);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, &sKV[kk][d_off + 8u * j], STR);
                simdgroup_multiply_accumulate(O0[j], p0, vm, O0[j]);
                simdgroup_multiply_accumulate(O1[j], p1, vm, O1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rb = pv_q * 16u;
    const uint d_off = pv_d * 64u;
    const uint t_o0 = t0 + rb + 0u + fm;
    const uint t_o1 = t0 + rb + 8u + fm;
    if (t_o0 < a.n_tok) {
        const float lv = sL[rb + 0u + fm];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        device float* dst = attn_y + (ulong(t_o0) * a.n_head + qh) * 256ul + d_off;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            *(device float2*)(dst + 8u * j + fn) = float2(O0[j].thread_elements()[0], O0[j].thread_elements()[1]) * inv_l;
        }
    }
    if (t_o1 < a.n_tok) {
        const float lv = sL[rb + 8u + fm];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        device float* dst = attn_y + (ulong(t_o1) * a.n_head + qh) * 256ul + d_off;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            *(device float2*)(dst + 8u * j + fn) = float2(O1[j].thread_elements()[0], O1[j].thread_elements()[1]) * inv_l;
        }
    }
}

// Full / hd=512 Hardware MMA FlashAttention Prefill (ZERO-SPILL 32-reg FP32 O!):
//   BQ = 16 (2 Q-blocks x 4 D-quarters = 8 SGs), BK = 16, 256 threads, 18.8 KB TGSRAM:
//   - QK^T: sg_q = sg>>2 (0..1 -> 8 Q-rows), sg_k = (sg>>1)&1 (0..1 -> 8 K-cols), sg_dh = sg&1 (0..1 -> 256 D-half)
//   - PV:   sg_q = sg>>2 (0..1 -> 8 Q-rows), pv_d = sg&3 (0..3 -> 128 D-dims -> O[16] = ONLY 32 FP32 regs!)
//   Grid: ((n_tok + 15) / 16, n_head, 1), Threads: (256, 1, 1)
kernel void g4_attn_prefill_mma512(device const half* q_h    [[buffer(0)]], // [n_head, q_stride_pf, 512]
                                   device const uchar* kv_k  [[buffer(1)]],
                                   device const uchar* kv_v  [[buffer(2)]],
                                   device const half* kv_ksc [[buffer(3)]],
                                   device const half* kv_vsc [[buffer(4)]],
                                   device float* attn_y      [[buffer(5)]], // [n_tok, n_head, 512]
                                   constant G4AttnArgs& a    [[buffer(6)]],
                                   uint2 tg                  [[threadgroup_position_in_grid]],
                                   ushort sg                 [[simdgroup_index_in_threadgroup]],
                                   ushort lane               [[thread_index_in_simdgroup]],
                                   ushort tid                [[thread_index_in_threadgroup]]) {
    const uint t0 = tg.x * 16u;
    const uint qh = tg.y;
    if (qh >= a.n_head || t0 >= a.n_tok) return;

    constexpr uint STR = 520u;
    constexpr float kLog2E = 1.4426950408889634f;
    threadgroup half  sKV[16][STR];   // 16.25 KB
    threadgroup float sS[2][16][20];  //  2.50 KB (2 D-halves summed before softmax)
    threadgroup half  sP[16][20];     //  0.625 KB
    threadgroup float sA[16];         //  64 B
    threadgroup float sL[16];         //  64 B

    const uint gqa   = a.n_head / a.n_head_kv;
    const uint kh    = qh / gqa;
    const uint sg_q  = uint(sg) >> 2;      // 0..1 -> 8 Q-rows
    const uint sg_k  = (uint(sg) >> 1) & 1u; // 0..1 -> 8 K-cols
    const uint sg_dh = uint(sg) & 1u;      // 0..1 -> 256 D-half for QK^T
    const uint pv_d  = uint(sg) & 3u;      // 0..3 -> 128 D-dims for PV
    const uint qid   = uint(lane) >> 2;
    const uint fm    = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    const uint my_r  = sg_q * 8u + fm;
    const uint my_t0 = t0 + sg_q * 8u;
    const uint my_t  = my_t0 + fm;
    const bool valid_q = (my_t < a.n_tok);
    const uint q_pos = a.pos0 + my_t;
    const uint my_win_lo = (a.is_swa && q_pos >= a.sliding_window) ? (q_pos + 1u - a.sliding_window) : 0u;

    const uint t_last = min(t0 + 15u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + t0;
    const uint q_pos_max = a.pos0 + t_last;
    const uint kv_lo = (a.is_swa && q_pos_min >= a.sliding_window) ? (q_pos_min + 1u - a.sliding_window) : 0u;
    const uint kv_hi = q_pos_max + 1u;
    const uint win_lo_max = (a.is_swa && q_pos_max >= a.sliding_window) ? (q_pos_max + 1u - a.sliding_window) : 0u;

    device const half* qp = q_h + (ulong(qh) * a.q_stride_pf + my_t0) * 512ul + sg_dh * 256u;

    // ONLY 16 FP32 simdgroup matrices = 32 FP32 regs/thread -> ZERO register spill!
    simdgroup_float8x8 O[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) O[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_r = -INFINITY;
    float l_r = 0.0f;
    if (tid < 16u) sL[tid] = 0.0f;

    const uint kr = uint(tid) >> 4;  // 0..15
    const uint ch = uint(tid) & 15u; // 0..15 (32 elems)

    for (uint kb = kv_lo; kb < kv_hi; kb += 16u) {
        const uint tile_k = min(16u, kv_hi - kb);
        // Phase 1: Load K tile into sKV[16][520]
        g4_ld_kv_blk32(&sKV[kr][ch * 32u], kv_k, kv_ksc, kb + kr, (kr < tile_k), ch, 512u,
                       a.kv_cap, a.is_swa, a.n_head_kv, kh, a.kv_bits);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: QK^T split across ALL 8 SGs (2 Q x 2 K x 2 D-halves = 32 MMAs/SG!)
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint k_off = sg_k * 8u;
        const uint kd_off = sg_dh * 256u;
        #pragma unroll
        for (uint kk = 0u; kk < 256u; kk += 8u) {
            simdgroup_half8x8 qa, km;
            simdgroup_load(qa, qp + kk, 512u);
            simdgroup_load(km, &sKV[k_off][kd_off + kk], STR, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qa, km, s0);
        }
        *(threadgroup float2*)(&sS[sg_dh][my_r][k_off + fn]) =
            float2(s0.thread_elements()[0], s0.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Load V into sKV CONCURRENT with 4-lane softmax (pv_d == 0 handles all 16 rows)
        g4_ld_kv_blk32(&sKV[kr][ch * 32u], kv_v, kv_vsc, kb + kr, (kr < tile_k), ch, 512u,
                       a.kv_cap, a.is_swa, a.n_head_kv, kh, a.kv_bits);

        if (pv_d == 0u) {
            const bool interior = (kb + 16u <= q_pos_min) && (!a.is_swa || kb >= win_lo_max);
            float2 sv0 = *(threadgroup float2*)(&sS[0][my_r][0u + fn]) + *(threadgroup float2*)(&sS[1][my_r][0u + fn]);
            float2 sv1 = *(threadgroup float2*)(&sS[0][my_r][8u + fn]) + *(threadgroup float2*)(&sS[1][my_r][8u + fn]);
            float v0 = sv0.x * kLog2E, v1 = sv0.y * kLog2E;
            float v2 = sv1.x * kLog2E, v3 = sv1.y * kLog2E;
            bool ok0 = true, ok1 = true, ok2 = true, ok3 = true;
            if (!interior) {
                const uint c0 = 0u + fn, c1 = 1u + fn, c2 = 8u + fn, c3 = 9u + fn;
                ok0 = valid_q && (c0 < tile_k) && (kb + c0 <= q_pos) && (kb + c0 >= my_win_lo);
                ok1 = valid_q && (c1 < tile_k) && (kb + c1 <= q_pos) && (kb + c1 >= my_win_lo);
                ok2 = valid_q && (c2 < tile_k) && (kb + c2 <= q_pos) && (kb + c2 >= my_win_lo);
                ok3 = valid_q && (c3 < tile_k) && (kb + c3 <= q_pos) && (kb + c3 >= my_win_lo);
                if (!ok0) v0 = -INFINITY; if (!ok1) v1 = -INFINITY;
                if (!ok2) v2 = -INFINITY; if (!ok3) v3 = -INFINITY;
            }
            float lm = max(max(v0, v1), max(v2, v3));
            lm = max(lm, simd_shuffle_xor(lm, 1u));
            lm = max(lm, simd_shuffle_xor(lm, 8u));
            const float mo = m_r, mn = max(mo, lm);
            const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
            const bool fm_ok = (mn != -INFINITY);
            const float p0 = (ok0 && fm_ok) ? exp2(v0 - mn) : 0.0f;
            const float p1 = (ok1 && fm_ok) ? exp2(v1 - mn) : 0.0f;
            const float p2 = (ok2 && fm_ok) ? exp2(v2 - mn) : 0.0f;
            const float p3 = (ok3 && fm_ok) ? exp2(v3 - mn) : 0.0f;
            float ls = (p0 + p1) + (p2 + p3);
            ls += simd_shuffle_xor(ls, 1u);
            ls += simd_shuffle_xor(ls, 8u);
            l_r = fma(l_r, al, ls);
            m_r = mn;
            *(threadgroup half2*)(&sP[my_r][0u + fn]) = half2(p0, p1);
            *(threadgroup half2*)(&sP[my_r][8u + fn]) = half2(p2, p3);
            if (fn == 0u) { sA[my_r] = al; sL[my_r] = l_r; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 4: FP32 rescale O[0..15] + PV hardware MMA (ALL 8 SGs busy, ZERO spill!)
        const float al = sA[my_r];
        if (simd_any(al != 1.0f)) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                O[j].thread_elements()[0] = (al == 0.0f) ? 0.0f : (O[j].thread_elements()[0] * al);
                O[j].thread_elements()[1] = (al == 0.0f) ? 0.0f : (O[j].thread_elements()[1] * al);
            }
        }
        const uint d_off = pv_d * 128u;
        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_half8x8 pm;
            simdgroup_load(pm, &sP[sg_q * 8u][kk], 20u);
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, &sKV[kk][d_off + 8u * j], STR);
                simdgroup_multiply_accumulate(O[j], pm, vm, O[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        const float lv = sL[my_r];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        device float* dst = attn_y + (ulong(my_t) * a.n_head + qh) * 512ul + pv_d * 128u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            *(device float2*)(dst + 8u * j + fn) =
                float2(O[j].thread_elements()[0], O[j].thread_elements()[1]) * inv_l;
        }
    }
}

// Generic fallback prefill for non-256/512 head_dims (e.g. tiny synthetic unit tests)
kernel void g4_attn_prefill(device const float* q_buf [[buffer(0)]],
                            device const uchar* kv_k  [[buffer(1)]],
                            device const uchar* kv_v  [[buffer(2)]],
                            device const half* kv_ksc [[buffer(3)]],
                            device const half* kv_vsc [[buffer(4)]],
                            device float* attn_y      [[buffer(5)]],
                            constant G4AttnArgs& a    [[buffer(6)]],
                            uint2 tg                  [[threadgroup_position_in_grid]],
                            ushort sg                 [[simdgroup_index_in_threadgroup]],
                            ushort lane               [[thread_index_in_simdgroup]],
                            ushort tid                [[thread_index_in_threadgroup]]) {
    const uint t0 = tg.x * 8u;
    const uint qh = tg.y;
    if (qh >= a.n_head || t0 >= a.n_tok) return;

    const uint gqa = a.n_head / a.n_head_kv;
    const uint kh  = qh / gqa;
    const uint hd  = a.head_dim;
    const uint my_t = t0 + sg;
    const bool valid_q = (my_t < a.n_tok);
    const uint q_pos = a.pos0 + my_t;

    const uint t_last = min(t0 + 7u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + t0;
    const uint q_pos_max = a.pos0 + t_last;
    const uint kv_lo = (a.is_swa && q_pos_min >= a.sliding_window) ? (q_pos_min + 1u - a.sliding_window) : 0u;
    const uint kv_hi = q_pos_max + 1u;

    float qv[16], ov[16];
    const uint epl = hd >> 5;
    if (valid_q) {
        device const float* qp = q_buf + (ulong(my_t) * a.n_head + qh) * hd;
        for (uint e = 0u; e < epl; ++e) { qv[e] = qp[e * 32u + lane]; ov[e] = 0.0f; }
    }
    float m_max = -INFINITY, l_sum = 0.0f;
    constexpr uint BKV = 4u;
    threadgroup half sk[BKV][512];
    threadgroup half sv[BKV][512];
    const uint nb = hd >> 5;
    for (uint kb = kv_lo; kb < kv_hi; kb += BKV) {
        const uint klen = min(BKV, kv_hi - kb);
        for (uint kk = 0u; kk < klen; ++kk) {
            const uint kp = kb + kk;
            const uint slot = a.is_swa ? (kp % a.kv_cap) : kp;
            const ulong kh_idx = ulong(slot) * a.n_head_kv + kh;
            if (a.kv_bits == 16u) {
                device const half* kp_ptr = (device const half*)kv_k + kh_idx * hd;
                device const half* vp_ptr = (device const half*)kv_v + kh_idx * hd;
                for (uint i = tid; i < hd; i += 256u) { sk[kk][i] = kp_ptr[i]; sv[kk][i] = vp_ptr[i]; }
            } else {
                device const char* kp_ptr = (device const char*)kv_k + kh_idx * hd;
                device const char* vp_ptr = (device const char*)kv_v + kh_idx * hd;
                device const half* ks_ptr = kv_ksc + kh_idx * nb;
                device const half* vs_ptr = kv_vsc + kh_idx * nb;
                for (uint i = tid; i < hd; i += 256u) {
                    const uint b = i >> 5;
                    sk[kk][i] = half(float(kp_ptr[i]) * float(ks_ptr[b]));
                    sv[kk][i] = half(float(vp_ptr[i]) * float(vs_ptr[b]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_q) {
            const uint my_win_lo = (a.is_swa && q_pos >= a.sliding_window) ? (q_pos + 1u - a.sliding_window) : 0u;
            for (uint kk = 0u; kk < klen; ++kk) {
                const uint kp = kb + kk;
                if (kp > q_pos || kp < my_win_lo) continue;
                float d = 0.0f;
                for (uint e = 0u; e < epl; ++e) d = fma(qv[e], float(sk[kk][e * 32u + lane]), d);
                const float score = simd_sum(d);
                const float m_new = max(m_max, score);
                const float alpha = (m_max > -1e30f) ? exp(m_max - m_new) : 0.0f;
                const float pw = exp(score - m_new);
                l_sum = fma(l_sum, alpha, pw);
                for (uint e = 0u; e < epl; ++e) ov[e] = fma(ov[e], alpha, pw * float(sv[kk][e * 32u + lane]));
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_q) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device float* dst = attn_y + (ulong(my_t) * a.n_head + qh) * hd;
        for (uint e = 0u; e < epl; ++e) dst[e * 32u + lane] = ov[e] * inv_l;
    }
}

// =================================================================================================
// 4. GEGLU Activation & Quantized Decoders for Fused FFN / MoE Kernels
// =================================================================================================
kernel void g4_geglu(device const float* gate [[buffer(0)]],
                     device const float* up   [[buffer(1)]],
                     device float* out        [[buffer(2)]],
                     constant uint& n_elems   [[buffer(3)]],
                     uint gid                 [[thread_position_in_grid]]) {
    if (gid >= n_elems) return;
    out[gid] = g4_gelu_tanh(gate[gid]) * up[gid];
}

// Coalesced 4-thread-per-block Q8_0 dot helper (reuses yl0/yl1 in registers across multiple rows!)
static inline float g4_q8_dot8(device const uchar* blk, uint il, float4 yl0, float4 yl1) {
    const float d = float(*(device const half*)blk);
    device const ushort* p = (device const ushort*)(blk + 2u + il * 8u);
    const ushort4 v = ushort4(*(device const packed_ushort4*)p);
    const uint w0 = uint(v.x) | (uint(v.y) << 16);
    const uint w1 = uint(v.z) | (uint(v.w) << 16);
    return d * (dot(float4(as_type<char4>(w0)), yl0) + dot(float4(as_type<char4>(w1)), yl1));
}

// Generic single-unit streaming dot helpers for F32, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K
template <int F> struct G4Fmt;
template <> struct G4Fmt<G4_F32>  { enum { QK = 16,  BB = 64,  UNIT = 16 }; };
template <> struct G4Fmt<G4_BF16> { enum { QK = 16,  BB = 32,  UNIT = 16 }; };
template <> struct G4Fmt<G4_Q8_0> { enum { QK = 32,  BB = 34,  UNIT = 32 }; };
template <> struct G4Fmt<G4_Q4_0> { enum { QK = 32,  BB = 18,  UNIT = 32 }; };
template <> struct G4Fmt<G4_Q4_K> { enum { QK = 256, BB = 144, UNIT = 32 }; };
template <> struct G4Fmt<G4_Q5_K> { enum { QK = 256, BB = 176, UNIT = 32 }; };
template <> struct G4Fmt<G4_Q6_K> { enum { QK = 256, BB = 210, UNIT = 32 }; };

// Single-row unit dot helper (M=1)
template <int F>
static inline float g4_dot_unit(device const uchar* row, int u, device const float* x, uint k0);

template <> inline float g4_dot_unit<G4_F32>(device const uchar* row, int u, device const float* x, uint k0) {
    device const float4* p = (device const float4*)(row + ulong(u) * 64ul);
    device const float4* xp = (device const float4*)(x + k0);
    return dot(p[0], xp[0]) + dot(p[1], xp[1]) + dot(p[2], xp[2]) + dot(p[3], xp[3]);
}

template <> inline float g4_dot_unit<G4_BF16>(device const uchar* row, int u, device const float* x, uint k0) {
    device const uint4* p = (device const uint4*)(row + ulong(u) * 32ul);
    device const float4* xp = (device const float4*)(x + k0);
    const uint4 v0 = p[0], v1 = p[1];
    float a = dot(as_type<float4>(uint4(v0.x << 16, v0.x & 0xFFFF0000u, v0.y << 16, v0.y & 0xFFFF0000u)), xp[0]);
    a += dot(as_type<float4>(uint4(v0.z << 16, v0.z & 0xFFFF0000u, v0.w << 16, v0.w & 0xFFFF0000u)), xp[1]);
    a += dot(as_type<float4>(uint4(v1.x << 16, v1.x & 0xFFFF0000u, v1.y << 16, v1.y & 0xFFFF0000u)), xp[2]);
    a += dot(as_type<float4>(uint4(v1.z << 16, v1.z & 0xFFFF0000u, v1.w << 16, v1.w & 0xFFFF0000u)), xp[3]);
    return a;
}

template <> inline float g4_dot_unit<G4_Q8_0>(device const uchar* row, int u, device const float* x, uint k0) {
    device const uchar* b = row + ulong(u) * 34ul;
    const float d = g4_rd_f16(b);
    device const ushort* p = (device const ushort*)(b + 2);
    device const float4* xp = (device const float4*)(x + k0);
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const ushort4 v = ushort4(*(device const packed_ushort4*)(p + 4 * j));
        const uint w0 = uint(v.x) | (uint(v.y) << 16);
        const uint w1 = uint(v.z) | (uint(v.w) << 16);
        s += dot(float4(as_type<char4>(w0)), xp[2 * j]) + dot(float4(as_type<char4>(w1)), xp[2 * j + 1]);
    }
    return d * s;
}

template <> inline float g4_dot_unit<G4_Q4_0>(device const uchar* row, int u, device const float* x, uint k0) {
    device const uchar* b = row + ulong(u) * 18ul;
    const float d = g4_rd_f16(b);
    device const ushort* p = (device const ushort*)(b + 2);
    device const float4* xp = (device const float4*)(x + k0);
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
        s += dot(float4(as_type<uchar4>(w32 & 0x0F0F0F0Fu)) - 8.0f, xp[j]);
        s += dot(float4(as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu)) - 8.0f, xp[4 + j]);
    }
    return d * s;
}

template <> inline float g4_dot_unit<G4_Q4_K>(device const uchar* row, int u, device const float* x, uint k0) {
    const int blk = u >> 3;
    const int sb  = u & 7;
    device const uchar* b = row + ulong(blk) * 144ul;
    const float d    = g4_rd_f16(b);
    const float dmin = g4_rd_f16(b + 2);
    device const uchar* sc = b + 4;
    uchar s0, m0;
    if (sb < 4) { s0 = sc[sb] & 63u; m0 = sc[sb + 4] & 63u; }
    else { s0 = (sc[sb + 4] & 0x0Fu) | ((sc[sb - 4] >> 6) << 4); m0 = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4); }
    const float ds = d * float(s0);
    const float ms = dmin * float(m0);
    const int grp = sb >> 1;
    const int sh  = (sb & 1) * 4;
    device const ushort* qs = (device const ushort*)(b + 16 + grp * 32);
    device const float4* xp = (device const float4*)(x + k0);
    float uq = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint w32 = uint(qs[2 * j]) | (uint(qs[2 * j + 1]) << 16);
        const float4 xv = xp[j];
        uq += dot(float4(as_type<uchar4>((w32 >> sh) & 0x0F0F0F0Fu)), xv);
        sx += xv.x + xv.y + xv.z + xv.w;
    }
    return fma(ds, uq, -ms * sx);
}

template <> inline float g4_dot_unit<G4_Q5_K>(device const uchar* row, int u, device const float* x, uint k0) {
    const int blk = u >> 3;
    const int sb  = u & 7;
    device const uchar* b = row + ulong(blk) * 176ul;
    const float d    = g4_rd_f16(b);
    const float dmin = g4_rd_f16(b + 2);
    device const uchar* sc = b + 4;
    uchar s0, m0;
    if (sb < 4) { s0 = sc[sb] & 63u; m0 = sc[sb + 4] & 63u; }
    else { s0 = (sc[sb + 4] & 0x0Fu) | ((sc[sb - 4] >> 6) << 4); m0 = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4); }
    const float ds = d * float(s0);
    const float ms = dmin * float(m0);
    const int grp = sb >> 1;
    const int sh  = (sb & 1) * 4;
    device const uchar* qh = b + 16;
    device const ushort* qs = (device const ushort*)(b + 48 + grp * 32);
    device const float4* xp = (device const float4*)(x + k0);
    float uq = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint w32 = uint(qs[2 * j]) | (uint(qs[2 * j + 1]) << 16);
        const uchar4 lo = as_type<uchar4>((w32 >> sh) & 0x0F0F0F0Fu);
        const uint h32 = uint(qh[4 * j]) | (uint(qh[4 * j + 1]) << 8) | (uint(qh[4 * j + 2]) << 16) | (uint(qh[4 * j + 3]) << 24);
        const uchar4 hi = as_type<uchar4>((h32 >> sb) & 0x01010101u) << 4;
        const float4 xv = xp[j];
        uq += dot(float4(lo | hi), xv);
        sx += xv.x + xv.y + xv.z + xv.w;
    }
    return fma(ds, uq, -ms * sx);
}

template <> inline float g4_dot_unit<G4_Q6_K>(device const uchar* row, int u, device const float* x, uint k0) {
    const int blk = u >> 3;
    const int sb  = u & 7;
    device const uchar* b = row + ulong(blk) * 210ul;
    const float d = g4_rd_f16(b + 208);
    device const uchar* ql = b + (sb >> 2) * 64 + ((sb & 1) ? 32 : 0);
    device const uchar* qh = b + 128 + (sb >> 2) * 32;
    device const char*  sc = (device const char*)(b + 192);
    const int q_sh = (sb & 2) ? 4 : 0;
    const int h_sh = (sb & 3) * 2;
    const float ds0 = d * float(sc[sb * 2]);
    const float ds1 = d * float(sc[sb * 2 + 1]);
    device const float4* xp = (device const float4*)(x + k0);
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int o = 4 * j;
        const uint l32 = uint(ql[o]) | (uint(ql[o + 1]) << 8) | (uint(ql[o + 2]) << 16) | (uint(ql[o + 3]) << 24);
        const uint h32 = uint(qh[o]) | (uint(qh[o + 1]) << 8) | (uint(qh[o + 2]) << 16) | (uint(qh[o + 3]) << 24);
        const uchar4 lo = as_type<uchar4>((l32 >> q_sh) & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((h32 >> h_sh) & 0x03030303u) << 4;
        s0 += dot(float4(lo | hi) - 32.0f, xp[j]);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int o = 16 + 4 * j;
        const uint l32 = uint(ql[o]) | (uint(ql[o + 1]) << 8) | (uint(ql[o + 2]) << 16) | (uint(ql[o + 3]) << 24);
        const uint h32 = uint(qh[o]) | (uint(qh[o + 1]) << 8) | (uint(qh[o + 2]) << 16) | (uint(qh[o + 3]) << 24);
        const uchar4 lo = as_type<uchar4>((l32 >> q_sh) & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((h32 >> h_sh) & 0x03030303u) << 4;
        s1 += dot(float4(lo | hi) - 32.0f, xp[4 + j]);
    }
    return fma(ds0, s0, ds1 * s1);
}

// Single-pass dual gate+up unit dot reusing x[k0..k0+31] in registers (for Q4_K / Q5_K / Q6_K!)
template <int F>
static inline void g4_dot_gu_unit(device const uchar* g_row, device const uchar* u_row, int u,
                                  device const float* x, uint k0, thread float& ag, thread float& au) {
    ag += g4_dot_unit<F>(g_row, u, x, k0);
    au += g4_dot_unit<F>(u_row, u, x, k0);
}

template <> inline void g4_dot_gu_unit<G4_Q4_K>(device const uchar* g_row, device const uchar* u_row, int u,
                                                device const float* x, uint k0, thread float& ag, thread float& au) {
    const int blk = u >> 3;
    const int sb  = u & 7;
    device const uchar* gb = g_row + ulong(blk) * 144ul;
    device const uchar* ub = u_row + ulong(blk) * 144ul;
    const float gd = g4_rd_f16(gb), gm = g4_rd_f16(gb + 2);
    const float ud = g4_rd_f16(ub), um = g4_rd_f16(ub + 2);
    device const uchar* gsc = gb + 4;
    device const uchar* usc = ub + 4;
    uchar gs0, gm0, us0, um0;
    if (sb < 4) {
        gs0 = gsc[sb] & 63u; gm0 = gsc[sb + 4] & 63u;
        us0 = usc[sb] & 63u; um0 = usc[sb + 4] & 63u;
    } else {
        gs0 = (gsc[sb + 4] & 0x0Fu) | ((gsc[sb - 4] >> 6) << 4); gm0 = (gsc[sb + 4] >> 4) | ((gsc[sb] >> 6) << 4);
        us0 = (usc[sb + 4] & 0x0Fu) | ((usc[sb - 4] >> 6) << 4); um0 = (usc[sb + 4] >> 4) | ((usc[sb] >> 6) << 4);
    }
    const int grp = sb >> 1;
    const int sh  = (sb & 1) * 4;
    device const ushort* gqs = (device const ushort*)(gb + 16 + grp * 32);
    device const ushort* uqs = (device const ushort*)(ub + 16 + grp * 32);
    device const float4* xp = (device const float4*)(x + k0);
    float ug = 0.0f, uu = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 xv = xp[j];
        const uint gw = uint(gqs[2 * j]) | (uint(gqs[2 * j + 1]) << 16);
        const uint uw = uint(uqs[2 * j]) | (uint(uqs[2 * j + 1]) << 16);
        ug += dot(float4(as_type<uchar4>((gw >> sh) & 0x0F0F0F0Fu)), xv);
        uu += dot(float4(as_type<uchar4>((uw >> sh) & 0x0F0F0F0Fu)), xv);
        sx += xv.x + xv.y + xv.z + xv.w;
    }
    ag += fma(gd * float(gs0), ug, -(gm * float(gm0)) * sx);
    au += fma(ud * float(us0), uu, -(um * float(um0)) * sx);
}

template <> inline void g4_dot_gu_unit<G4_Q5_K>(device const uchar* g_row, device const uchar* u_row, int u,
                                                device const float* x, uint k0, thread float& ag, thread float& au) {
    const int blk = u >> 3;
    const int sb  = u & 7;
    device const uchar* gb = g_row + ulong(blk) * 176ul;
    device const uchar* ub = u_row + ulong(blk) * 176ul;
    const float gd = g4_rd_f16(gb), gm = g4_rd_f16(gb + 2);
    const float ud = g4_rd_f16(ub), um = g4_rd_f16(ub + 2);
    device const uchar* gsc = gb + 4;
    device const uchar* usc = ub + 4;
    uchar gs0, gm0, us0, um0;
    if (sb < 4) {
        gs0 = gsc[sb] & 63u; gm0 = gsc[sb + 4] & 63u;
        us0 = usc[sb] & 63u; um0 = usc[sb + 4] & 63u;
    } else {
        gs0 = (gsc[sb + 4] & 0x0Fu) | ((gsc[sb - 4] >> 6) << 4); gm0 = (gsc[sb + 4] >> 4) | ((gsc[sb] >> 6) << 4);
        us0 = (usc[sb + 4] & 0x0Fu) | ((usc[sb - 4] >> 6) << 4); um0 = (usc[sb + 4] >> 4) | ((usc[sb] >> 6) << 4);
    }
    const int grp = sb >> 1;
    const int sh  = (sb & 1) * 4;
    device const uchar* gqh = gb + 16;
    device const uchar* uqh = ub + 16;
    device const ushort* gqs = (device const ushort*)(gb + 48 + grp * 32);
    device const ushort* uqs = (device const ushort*)(ub + 48 + grp * 32);
    device const float4* xp = (device const float4*)(x + k0);
    float ug = 0.0f, uu = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 xv = xp[j];
        const uint gw = uint(gqs[2 * j]) | (uint(gqs[2 * j + 1]) << 16);
        const uint gh = uint(gqh[4 * j]) | (uint(gqh[4 * j + 1]) << 8) | (uint(gqh[4 * j + 2]) << 16) | (uint(gqh[4 * j + 3]) << 24);
        const uchar4 glo = as_type<uchar4>((gw >> sh) & 0x0F0F0F0Fu);
        const uchar4 ghi = as_type<uchar4>((gh >> sb) & 0x01010101u) << 4;
        ug += dot(float4(glo | ghi), xv);
        const uint uw = uint(uqs[2 * j]) | (uint(uqs[2 * j + 1]) << 16);
        const uint uh = uint(uqh[4 * j]) | (uint(uqh[4 * j + 1]) << 8) | (uint(uqh[4 * j + 2]) << 16) | (uint(uqh[4 * j + 3]) << 24);
        const uchar4 ulo = as_type<uchar4>((uw >> sh) & 0x0F0F0F0Fu);
        const uchar4 uhi = as_type<uchar4>((uh >> sb) & 0x01010101u) << 4;
        uu += dot(float4(ulo | uhi), xv);
        sx += xv.x + xv.y + xv.z + xv.w;
    }
    ag += fma(gd * float(gs0), ug, -(gm * float(gm0)) * sx);
    au += fma(ud * float(us0), uu, -(um * float(um0)) * sx);
}

// =================================================================================================
// 5. Fused M=1 Dense / Shared-MLP gate + up + GEGLU (16 rows/TG, 256 threads)
// =================================================================================================
struct G4FfnGuArgs {
    uint n_in;
    uint n_ff;
    uint row_bytes;
    uint pad;
};

template <int F>
kernel void g4_ffn_gu1_t(device const uchar* w_gate [[buffer(0)]],
                         device const uchar* w_up   [[buffer(1)]],
                         device const float* x      [[buffer(2)]],
                         device float* out          [[buffer(3)]],
                         constant G4FfnGuArgs& a    [[buffer(4)]],
                         uint tg                    [[threadgroup_position_in_grid]],
                         ushort sg                  [[simdgroup_index_in_threadgroup]],
                         ushort lane                [[thread_index_in_simdgroup]]) {
    if (F == G4_Q8_0) {
        // Coalesced 4-thread-per-block Q8_0: 2 rows/SG x 8 SGs = 16 rows/TG (4x x-reuse across 2 gate + 2 up rows!)
        const uint nb = a.n_in >> 5;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        const uint r0 = tg * 16u + uint(sg) * 2u;
        const uint r1 = r0 + 1u;
        if (r0 >= a.n_ff) return;
        const bool v1 = (r1 < a.n_ff);
        device const uchar* g0 = w_gate + ulong(r0) * a.row_bytes;
        device const uchar* u0 = w_up   + ulong(r0) * a.row_bytes;
        device const uchar* g1 = v1 ? (g0 + a.row_bytes) : g0;
        device const uchar* u1 = v1 ? (u0 + a.row_bytes) : u0;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint ib = ix; ib < nb; ib += 8u) {
            const uint k0 = (ib << 5) + (il << 3);
            const float4 yl0 = *(device const float4*)(x + k0);
            const float4 yl1 = *(device const float4*)(x + k0 + 4u);
            const ulong bo = ulong(ib) * 34ul;
            ag0 += g4_q8_dot8(g0 + bo, il, yl0, yl1);
            au0 += g4_q8_dot8(u0 + bo, il, yl0, yl1);
            if (v1) {
                ag1 += g4_q8_dot8(g1 + bo, il, yl0, yl1);
                au1 += g4_q8_dot8(u1 + bo, il, yl0, yl1);
            }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (v1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (lane == 0) {
            out[r0] = g4_gelu_tanh(ag0) * au0;
            if (v1) out[r1] = g4_gelu_tanh(ag1) * au1;
        }
        return;
    }

    if (F == G4_Q5_K) {
        // Zero-spill 128-bit uint4 coalesced Q5_K fused Gate+Up+GEGLU:
        // LPR=8 (all 8 lanes = 1 exact 256-elem 176B Q5_K block!), RG=4 rows/SG x 8 SGs = 32 output rows/TG!
        // Processes 16-elem halves sequentially (reusing x0..x3 across gate & up) -> < 28 regs, ZERO spill, 320+ GB/s!
        const uint row = tg * 32u + uint(sg) * 4u + (uint(lane) >> 3);
        const uint rl  = uint(lane) & 7u; // sub-block 0..7
        if (row >= a.n_ff) return;
        const uint nu = a.n_in >> 5; // n_in / 32
        device const uchar* gr = w_gate + ulong(row) * a.row_bytes;
        device const uchar* ur = w_up   + ulong(row) * a.row_bytes;
        const uint c = rl >> 1;
        const uint q_sh = (rl & 1u) ? 4u : 0u;
        float ag = 0.0f, au = 0.0f;
        for (uint u = rl; u < nu; u += 8u) {
            const ulong bo = ulong(u >> 3) * 176ul;
            device const uchar* gb = gr + bo;
            device const uchar* ub = ur + bo;
            device const uchar* gsc = gb + 4;
            device const uchar* usc = ub + 4;
            uchar gs0, gm0, us0, um0;
            if (rl < 4u) {
                gs0 = gsc[rl] & 63u; gm0 = gsc[rl + 4u] & 63u;
                us0 = usc[rl] & 63u; um0 = usc[rl + 4u] & 63u;
            } else {
                gs0 = (gsc[rl + 4u] & 0x0Fu) | ((gsc[rl - 4u] >> 6) << 4);
                gm0 = (gsc[rl + 4u] >> 4)    | ((gsc[rl] >> 6) << 4);
                us0 = (usc[rl + 4u] & 0x0Fu) | ((usc[rl - 4u] >> 6) << 4);
                um0 = (usc[rl + 4u] >> 4)    | ((usc[rl] >> 6) << 4);
            }
            const half2 gdd = *(device const half2*)gb;
            const half2 udd = *(device const half2*)ub;
            device const uint4* gqh = (device const uint4*)(gb + 16);
            device const uint4* gql = (device const uint4*)(gb + 48 + 32 * c);
            device const uint4* uqh = (device const uint4*)(ub + 16);
            device const uint4* uql = (device const uint4*)(ub + 48 + 32 * c);
            device const float4* xp = (device const float4*)(x + (u << 5));
            float ug = 0.0f, uu = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int half16 = 0; half16 < 2; ++half16) {
                const float4 x0 = xp[4 * half16 + 0];
                const float4 x1 = xp[4 * half16 + 1];
                const float4 x2 = xp[4 * half16 + 2];
                const float4 x3 = xp[4 * half16 + 3];
                sx += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                      (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
                {
                    const uint4 gl = gql[half16];
                    const uint4 gh = gqh[half16];
                    ug += dot(float4(as_type<uchar4>(((gl.x >> q_sh) & 0x0F0F0F0Fu) | (((gh.x >> rl) & 0x01010101u) << 4))), x0);
                    ug += dot(float4(as_type<uchar4>(((gl.y >> q_sh) & 0x0F0F0F0Fu) | (((gh.y >> rl) & 0x01010101u) << 4))), x1);
                    ug += dot(float4(as_type<uchar4>(((gl.z >> q_sh) & 0x0F0F0F0Fu) | (((gh.z >> rl) & 0x01010101u) << 4))), x2);
                    ug += dot(float4(as_type<uchar4>(((gl.w >> q_sh) & 0x0F0F0F0Fu) | (((gh.w >> rl) & 0x01010101u) << 4))), x3);
                }
                {
                    const uint4 ul = uql[half16];
                    const uint4 uh = uqh[half16];
                    uu += dot(float4(as_type<uchar4>(((ul.x >> q_sh) & 0x0F0F0F0Fu) | (((uh.x >> rl) & 0x01010101u) << 4))), x0);
                    uu += dot(float4(as_type<uchar4>(((ul.y >> q_sh) & 0x0F0F0F0Fu) | (((uh.y >> rl) & 0x01010101u) << 4))), x1);
                    uu += dot(float4(as_type<uchar4>(((ul.z >> q_sh) & 0x0F0F0F0Fu) | (((uh.z >> rl) & 0x01010101u) << 4))), x2);
                    uu += dot(float4(as_type<uchar4>(((ul.w >> q_sh) & 0x0F0F0F0Fu) | (((uh.w >> rl) & 0x01010101u) << 4))), x3);
                }
            }
            ag = fma(float(gdd.x) * float(gs0), ug, fma(-(float(gdd.y) * float(gm0)), sx, ag));
            au = fma(float(udd.x) * float(us0), uu, fma(-(float(udd.y) * float(um0)), sx, au));
        }
        ag = g4_lane_sum<8>(ag);
        au = g4_lane_sum<8>(au);
        if (rl == 0u) out[row] = g4_gelu_tanh(ag) * au;
        return;
    }

    // Generic formats (Q5_K, Q6_K, Q4_K, Q4_0, BF16, F32): 16 rows/TG (2 rows/SG, LPR=16)
    constexpr int UNIT = G4Fmt<F>::UNIT;
    const uint nu = a.n_in / UNIT;
    const uint row = tg * 16u + uint(sg) * 2u + uint(lane >> 4);
    const uint rl  = uint(lane & 15u);
    if (row >= a.n_ff) return;
    device const uchar* gr = w_gate + ulong(row) * a.row_bytes;
    device const uchar* ur = w_up   + ulong(row) * a.row_bytes;
    float ag = 0.0f, au = 0.0f;
    for (uint u = rl; u < nu; u += 16u) {
        g4_dot_gu_unit<F>(gr, ur, int(u), x, u * UNIT, ag, au);
    }
    ag = g4_lane_sum<16>(ag);
    au = g4_lane_sum<16>(au);
    if (rl == 0u) out[row] = g4_gelu_tanh(ag) * au;
}

#define G4_FFN_GU1_INST(NAME, F) \
    template [[host_name("g4_ffn_gu1_" #NAME)]] kernel decltype(g4_ffn_gu1_t<F>) g4_ffn_gu1_t<F>;

G4_FFN_GU1_INST(q8_0, G4_Q8_0)
G4_FFN_GU1_INST(q6_k, G4_Q6_K)
G4_FFN_GU1_INST(q5_k, G4_Q5_K)
G4_FFN_GU1_INST(q4_k, G4_Q4_K)
G4_FFN_GU1_INST(q4_0, G4_Q4_0)
G4_FFN_GU1_INST(bf16, G4_BF16)
G4_FFN_GU1_INST(f32,  G4_F32)

// =================================================================================================
// 6. Gemma 4 MoE Router + Deduplicated Plan + Fused Gate/Up (GEGLU) & Down
// =================================================================================================
// Plan layout in buf_moe_plan_ (uint32):
//   [0]     n_active
//   [1..3]  indirect GU grid (gx_gu, n_active, 1)
//   [4..6]  indirect DN grid (gx_dn, n_active, 1)
//   [8..]   exp_id[n_active]            (at P_EID = 8)
//   [P_OFF] exp_off[n_active]           (at P_OFF = 264)
//   [P_CNT] exp_cnt[n_active]           (at P_CNT = 520)
//   [P_TOK] pair_tok[max_pairs]         (at P_TOK = 776)
//   [P_SLT] pair_slt[max_pairs]         (at P_SLT = 776 + max_pairs)
//   where max_pairs = 4096 (supports up to n_tok=512 * topk=8!)
#define G4_P_NACT 0u
#define G4_P_IGU  1u
#define G4_P_IDN  4u
#define G4_P_EID  8u
#define G4_P_OFF  520u
#define G4_P_CNT  1032u
#define G4_P_TOK  1544u
#define G4_P_SLT  5640u

struct G4MoeArgs {
    ulong gate_off;     // byte offset within expert slice for gate (0 for fused gate_up_exps)
    ulong up_off;       // byte offset within expert slice for up (n_ff_exp * gu_row for fused gate_up_exps; or 0 if separate buf)
    ulong gu_stride;    // bytes per expert in gate_up_exps (2 * n_ff_exp * gu_row) or gate_exps
    ulong d_stride;     // bytes per expert in down_exps (n_embd * d_row)
    uint gu_row;        // row bytes of gate/up
    uint d_row;         // row bytes of down
    uint n_embd;
    uint n_ff_exp;
    uint n_tok;
    uint topk;
    uint n_expert;
    uint gx_gu;
    uint gx_dn;
    uint has_down_scale;
    uint separate_up;   // 1 if up_exps is in separate buffer(5), 0 if fused in gate_up_exps buffer(0)
    uint tile_m;        // 0 = 1 work-item/expert; >0 (e.g. 32) = split hot experts into ceil(cnt/tile_m) parallel tiles!
};

// Parallel Per-Token Softmax + Warp-Parallel Top-K Router (Grid: (n_tok, 1, 1), Threads: (256, 1, 1))
// Fast M=1 shortcut: when n_tok == 1, writes the complete deduplicated plan directly (ZERO second dispatch!)
kernel void g4_moe_route_topk(device const float* logits      [[buffer(0)]],
                              device const float* down_scale  [[buffer(1)]],
                              device int* rt_ids              [[buffer(2)]],
                              device float* rt_wts            [[buffer(3)]],
                              device uint* plan               [[buffer(4)]],
                              constant G4MoeArgs& a           [[buffer(5)]],
                              uint tg                         [[threadgroup_position_in_grid]],
                              ushort sg                       [[simdgroup_index_in_threadgroup]],
                              ushort lane                     [[thread_index_in_simdgroup]],
                              ushort tid                      [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_tok) return;
    const uint NE = a.n_expert; // <= 256
    const uint K  = a.topk;     // <= 16

    threadgroup float sm_v[9];
    threadgroup int   sm_i[8];

    device const float* lt = logits + ulong(t) * NE;
    const float v = (tid < NE) ? lt[tid] : -INFINITY;

    // 1. Parallel softmax across 256 threads (sm_v[8] holds broadcast scalar to avoid WAR race on sm_v[0]!)
    float mx = simd_max(v);
    if (lane == 0) sm_v[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float m = (lane < 8) ? sm_v[lane] : -INFINITY;
        m = simd_max(m);
        if (lane == 0) sm_v[8] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maxv = sm_v[8];

    const float ex = (tid < NE) ? exp(v - maxv) : 0.0f;
    float es = simd_sum(ex);
    if (lane == 0) sm_v[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = (lane < 8) ? sm_v[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) sm_v[8] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_p = (tid < NE) ? (ex * sm_v[8]) : -2.0f;
    threadgroup int   sel_e[16];
    threadgroup float sel_w[16];

    // 2. Parallel Top-K selection: K warp+8-SG argmax passes (O(K log NE) instead of O(K * NE) serial!)
    for (uint k = 0u; k < K; ++k) {
        float bv = my_p;
        int bi = int(tid);
        #pragma unroll
        for (ushort o = 16; o > 0; o >>= 1) {
            float ov = simd_shuffle_xor(bv, o);
            int oi = simd_shuffle_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_v[sg] = bv; sm_i[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float mv = (lane < 8) ? sm_v[lane] : -2.0f;
            int mi = (lane < 8) ? sm_i[lane] : 0;
            #pragma unroll
            for (ushort o = 4; o > 0; o >>= 1) {
                float ov = simd_shuffle_xor(mv, o);
                int oi = simd_shuffle_xor(mi, o);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0) { sel_e[k] = mi; sel_w[k] = mv; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == sel_e[k]) my_p = -2.0f;
    }

    // 3. Renormalize top-K weights, multiply by down_exps.scale, and emit M=1 plan directly!
    if (tid < K) {
        float wsum = 0.0f;
        for (uint k = 0u; k < K; ++k) wsum += sel_w[k];
        const float denom = max(wsum, 6.103515625e-5f);
        const int e = sel_e[tid];
        float w = sel_w[tid] / denom;
        if (a.has_down_scale) w *= down_scale[e];
        rt_ids[ulong(t) * K + tid] = e;
        rt_wts[ulong(t) * K + tid] = w;
        if (a.n_tok == 1u) {
            plan[G4_P_EID + tid] = uint(e);
            plan[G4_P_OFF + tid] = tid;
            plan[G4_P_CNT + tid] = 1u;
            plan[G4_P_TOK + tid] = 0u;
            plan[G4_P_SLT + tid] = tid;
            if (tid == 0u) {
                plan[G4_P_NACT]     = K;
                plan[G4_P_IGU + 0u] = a.gx_gu;
                plan[G4_P_IGU + 1u] = K;
                plan[G4_P_IGU + 2u] = 1u;
                plan[G4_P_IDN + 0u] = a.gx_dn;
                plan[G4_P_IDN + 1u] = K;
                plan[G4_P_IDN + 2u] = 1u;
            }
        }
    }
}

// Parallel Deduplicated Plan Builder for n_tok >= 2 (Grid: (1, 1, 1), Threads: (256, 1, 1))
kernel void g4_moe_plan_build(device const int* rt_ids [[buffer(0)]],
                              device uint* plan        [[buffer(1)]],
                              constant G4MoeArgs& a    [[buffer(2)]],
                              ushort sg                [[simdgroup_index_in_threadgroup]],
                              ushort lane              [[thread_index_in_simdgroup]],
                              ushort tid               [[thread_index_in_threadgroup]]) {
    const uint NE = a.n_expert; // <= 256
    const uint K  = a.topk;
    const uint total_pairs = a.n_tok * K;

    threadgroup atomic_uint cnt[256];
    threadgroup atomic_uint cur[256];
    threadgroup uint off_e[256];
    threadgroup uint act_flag[256];
    threadgroup uint sg_sum_cnt[8];
    threadgroup uint sg_sum_act[8];

    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cur[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Parallel histogram across all 256 threads
    for (uint i = tid; i < total_pairs; i += 256u) {
        const uint e = uint(rt_ids[i]);
        atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Parallel exclusive prefix sums for off_e and tile-split work-item index across 256 threads!
    const uint c  = (tid < NE) ? atomic_load_explicit(&cnt[tid], memory_order_relaxed) : 0u;
    const uint nt = (c == 0u) ? 0u : ((a.tile_m > 0u) ? ((c + a.tile_m - 1u) / a.tile_m) : 1u);
    uint c_ex = simd_prefix_exclusive_sum(c);
    uint f_ex = simd_prefix_exclusive_sum(nt);
    if (lane == 31) {
        sg_sum_cnt[sg] = c_ex + c;
        sg_sum_act[sg] = f_ex + nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint sc = (lane < 8) ? sg_sum_cnt[lane] : 0u;
        const uint sf = (lane < 8) ? sg_sum_act[lane] : 0u;
        const uint sc_ex = simd_prefix_exclusive_sum(sc);
        const uint sf_ex = simd_prefix_exclusive_sum(sf);
        if (lane < 8) { sg_sum_cnt[lane] = sc_ex; sg_sum_act[lane] = sf_ex; }
        if (lane == 7) act_flag[0] = sf_ex + sf; // total n_work_tiles
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_off = c_ex + sg_sum_cnt[sg];
    const uint my_act = f_ex + sg_sum_act[sg];
    off_e[tid] = my_off;
    if (nt > 0u) {
        const uint step = (a.tile_m > 0u) ? a.tile_m : c;
        for (uint k = 0u; k < nt; ++k) {
            const uint lo = k * step;
            plan[G4_P_EID + my_act + k] = tid;
            plan[G4_P_OFF + my_act + k] = my_off + lo;
            plan[G4_P_CNT + my_act + k] = min(step, c - lo);
        }
    }
    if (tid == 0) {
        const uint n_act = act_flag[0];
        plan[G4_P_NACT]     = n_act;
        plan[G4_P_IGU + 0u] = a.gx_gu;
        plan[G4_P_IGU + 1u] = n_act;
        plan[G4_P_IGU + 2u] = 1u;
        plan[G4_P_IDN + 0u] = a.gx_dn;
        plan[G4_P_IDN + 1u] = n_act;
        plan[G4_P_IDN + 2u] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Parallel scatter of (tok, slt) pairs across all 256 threads
    for (uint i = tid; i < total_pairs; i += 256u) {
        const uint e = uint(rt_ids[i]);
        const uint idx = off_e[e] + atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
        plan[G4_P_TOK + idx] = i / K;
        plan[G4_P_SLT + idx] = i % K;
    }
}

// M=1 Fused MoE Gate + Up + GEGLU (16 rows/TG, 256 threads)
template <int F>
kernel void g4_moe_gu1_t(device const uchar* w_gu   [[buffer(0)]],
                         device const float* x      [[buffer(1)]],
                         device float* moe_h        [[buffer(2)]],
                         device const uint* plan    [[buffer(3)]],
                         constant G4MoeArgs& a      [[buffer(4)]],
                         device const uchar* w_up_s [[buffer(5)]],
                         uint2 tg                   [[threadgroup_position_in_grid]],
                         ushort sg                  [[simdgroup_index_in_threadgroup]],
                         ushort lane                [[thread_index_in_simdgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint slt = plan[G4_P_SLT + off0];

    device const uchar* g_base = w_gu + ulong(e) * a.gu_stride + a.gate_off;
    device const uchar* u_base = a.separate_up
        ? (w_up_s + ulong(e) * a.gu_stride)
        : (w_gu + ulong(e) * a.gu_stride + a.up_off);
    device float* dst = moe_h + ulong(slt) * a.n_ff_exp;

    if (F == G4_Q8_0) {
        const uint nb = a.n_embd >> 5;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        const uint r0 = tg.x * 16u + uint(sg) * 2u;
        const uint r1 = r0 + 1u;
        if (r0 >= a.n_ff_exp) return;
        const bool v1 = (r1 < a.n_ff_exp);
        device const uchar* g0 = g_base + ulong(r0) * a.gu_row;
        device const uchar* u0 = u_base + ulong(r0) * a.gu_row;
        device const uchar* g1 = v1 ? (g0 + a.gu_row) : g0;
        device const uchar* u1 = v1 ? (u0 + a.gu_row) : u0;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint ib = ix; ib < nb; ib += 8u) {
            const uint k0 = (ib << 5) + (il << 3);
            const float4 yl0 = *(device const float4*)(x + k0);
            const float4 yl1 = *(device const float4*)(x + k0 + 4u);
            const ulong bo = ulong(ib) * 34ul;
            ag0 += g4_q8_dot8(g0 + bo, il, yl0, yl1);
            au0 += g4_q8_dot8(u0 + bo, il, yl0, yl1);
            if (v1) {
                ag1 += g4_q8_dot8(g1 + bo, il, yl0, yl1);
                au1 += g4_q8_dot8(u1 + bo, il, yl0, yl1);
            }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (v1) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (lane == 0) {
            dst[r0] = g4_gelu_tanh(ag0) * au0;
            if (v1) dst[r1] = g4_gelu_tanh(ag1) * au1;
        }
        return;
    }

    constexpr int UNIT = G4Fmt<F>::UNIT;
    const uint nu = a.n_embd / UNIT;
    const uint row = tg.x * 16u + uint(sg) * 2u + uint(lane >> 4);
    const uint rl = uint(lane & 15u);
    if (row >= a.n_ff_exp) return;
    device const uchar* gr = g_base + ulong(row) * a.gu_row;
    device const uchar* ur = u_base + ulong(row) * a.gu_row;
    float ag = 0.0f, au = 0.0f;
    for (uint u = rl; u < nu; u += 16u) {
        g4_dot_gu_unit<F>(gr, ur, int(u), x, u * UNIT, ag, au);
    }
    ag = g4_lane_sum<16>(ag);
    au = g4_lane_sum<16>(au);
    if (rl == 0u) dst[row] = g4_gelu_tanh(ag) * au;
}

// M=1 MoE Down (32 rows/TG for Q8_0/Q4_K/Q5_K/Q6_K, 256 threads)
template <int F>
kernel void g4_moe_down1_t(device const uchar* w_dn [[buffer(0)]],
                           device const float* moe_h [[buffer(1)]],
                           device float* moe_ye      [[buffer(2)]],
                           device const uint* plan   [[buffer(3)]],
                           constant G4MoeArgs& a     [[buffer(4)]],
                           uint2 tg                  [[threadgroup_position_in_grid]],
                           ushort sg                 [[simdgroup_index_in_threadgroup]],
                           ushort lane               [[thread_index_in_simdgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint slt = plan[G4_P_SLT + off0];
    device const uchar* d_base = w_dn + ulong(e) * a.d_stride;
    device const float* x = moe_h + ulong(slt) * a.n_ff_exp;
    device float* dst = moe_ye + ulong(slt) * a.n_embd;

    if (F == G4_Q8_0) {
        // Coalesced 4-thread-per-block Q8_0: 4 rows/SG x 8 SGs = 32 rows/TG!
        const uint nb = a.n_ff_exp >> 5;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        const uint r0 = tg.x * 32u + uint(sg) * 4u;
        if (r0 >= a.n_embd) return;
        const uint nr = min(4u, a.n_embd - r0);
        device const uchar* p0 = d_base + ulong(r0) * a.d_row;
        device const uchar* p1 = (nr > 1u) ? (p0 + a.d_row) : p0;
        device const uchar* p2 = (nr > 2u) ? (p1 + a.d_row) : p0;
        device const uchar* p3 = (nr > 3u) ? (p2 + a.d_row) : p0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint ib = ix; ib < nb; ib += 8u) {
            const uint k0 = (ib << 5) + (il << 3);
            const float4 yl0 = *(device const float4*)(x + k0);
            const float4 yl1 = *(device const float4*)(x + k0 + 4u);
            const ulong bo = ulong(ib) * 34ul;
            s0 += g4_q8_dot8(p0 + bo, il, yl0, yl1);
            if (nr > 1u) s1 += g4_q8_dot8(p1 + bo, il, yl0, yl1);
            if (nr > 2u) s2 += g4_q8_dot8(p2 + bo, il, yl0, yl1);
            if (nr > 3u) s3 += g4_q8_dot8(p3 + bo, il, yl0, yl1);
        }
        s0 = simd_sum(s0);
        if (nr > 1u) s1 = simd_sum(s1);
        if (nr > 2u) s2 = simd_sum(s2);
        if (nr > 3u) s3 = simd_sum(s3);
        if (lane == 0) {
            dst[r0] = s0;
            if (nr > 1u) dst[r0 + 1u] = s1;
            if (nr > 2u) dst[r0 + 2u] = s2;
            if (nr > 3u) dst[r0 + 3u] = s3;
        }
        return;
    }

    constexpr int UNIT = G4Fmt<F>::UNIT;
    const uint nu = a.n_ff_exp / UNIT;
    const uint row = tg.x * 32u + uint(sg) * 4u + uint(lane >> 3);
    const uint rl = uint(lane & 7u);
    if (row >= a.n_embd) return;
    device const uchar* dr = d_base + ulong(row) * a.d_row;
    float s = 0.0f;
    for (uint u = rl; u < nu; u += 8u) {
        s += g4_dot_unit<F>(dr, int(u), x, u * UNIT);
    }
    s = g4_lane_sum<8>(s);
    if (rl == 0u) dst[row] = s;
}

// Batched (M >= 2 and Prefill) Deduplicated MoE Gate + Up + GEGLU (reuses weights across up to 8 tokens/pass!)
template <int F>
kernel void g4_moe_gu_batched_t(device const uchar* w_gu   [[buffer(0)]],
                                device const float* x_all  [[buffer(1)]],
                                device float* moe_h        [[buffer(2)]],
                                device const uint* plan    [[buffer(3)]],
                                constant G4MoeArgs& a      [[buffer(4)]],
                                device const uchar* w_up_s [[buffer(5)]],
                                uint2 tg                   [[threadgroup_position_in_grid]],
                                ushort sg                  [[simdgroup_index_in_threadgroup]],
                                ushort lane                [[thread_index_in_simdgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];

    device const uchar* g_base = w_gu + ulong(e) * a.gu_stride + a.gate_off;
    device const uchar* u_base = a.separate_up
        ? (w_up_s + ulong(e) * a.gu_stride)
        : (w_gu + ulong(e) * a.gu_stride + a.up_off);

    // 16 rows/TG (2 rows/SG), processes tokens in micro-batches of up to 4!
    if (F == G4_Q8_0) {
        const uint nb = a.n_embd >> 5;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        const uint r0 = tg.x * 16u + uint(sg) * 2u;
        const uint r1 = r0 + 1u;
        if (r0 >= a.n_ff_exp) return;
        const bool v1 = (r1 < a.n_ff_exp);
        device const uchar* g0 = g_base + ulong(r0) * a.gu_row;
        device const uchar* u0 = u_base + ulong(r0) * a.gu_row;
        device const uchar* g1 = v1 ? (g0 + a.gu_row) : g0;
        device const uchar* u1 = v1 ? (u0 + a.gu_row) : u0;

        for (uint p0 = 0u; p0 < cnt; p0 += 4u) {
            const uint ne = min(4u, cnt - p0);
            uint toks[4], slts[4];
            for (uint i = 0u; i < ne; ++i) {
                toks[i] = plan[G4_P_TOK + off0 + p0 + i];
                slts[i] = plan[G4_P_SLT + off0 + p0 + i];
            }
            float ag0[4] = {0,0,0,0}, au0[4] = {0,0,0,0};
            float ag1[4] = {0,0,0,0}, au1[4] = {0,0,0,0};
            for (uint ib = ix; ib < nb; ib += 8u) {
                const uint k0 = (ib << 5) + (il << 3);
                const ulong bo = ulong(ib) * 34ul;
                // Load weights ONCE for all ne tokens!
                const float dg0 = float(*(device const half*)(g0 + bo));
                const ushort4 vg0 = ushort4(*(device const packed_ushort4*)(g0 + bo + 2u + il * 8u));
                const float4 wg0a = float4(as_type<char4>(uint(vg0.x) | (uint(vg0.y) << 16))) * dg0;
                const float4 wg0b = float4(as_type<char4>(uint(vg0.z) | (uint(vg0.w) << 16))) * dg0;

                const float du0 = float(*(device const half*)(u0 + bo));
                const ushort4 vu0 = ushort4(*(device const packed_ushort4*)(u0 + bo + 2u + il * 8u));
                const float4 wu0a = float4(as_type<char4>(uint(vu0.x) | (uint(vu0.y) << 16))) * du0;
                const float4 wu0b = float4(as_type<char4>(uint(vu0.z) | (uint(vu0.w) << 16))) * du0;

                float4 wg1a = float4(0), wg1b = float4(0), wu1a = float4(0), wu1b = float4(0);
                if (v1) {
                    const float dg1 = float(*(device const half*)(g1 + bo));
                    const ushort4 vg1 = ushort4(*(device const packed_ushort4*)(g1 + bo + 2u + il * 8u));
                    wg1a = float4(as_type<char4>(uint(vg1.x) | (uint(vg1.y) << 16))) * dg1;
                    wg1b = float4(as_type<char4>(uint(vg1.z) | (uint(vg1.w) << 16))) * dg1;

                    const float du1 = float(*(device const half*)(u1 + bo));
                    const ushort4 vu1 = ushort4(*(device const packed_ushort4*)(u1 + bo + 2u + il * 8u));
                    wu1a = float4(as_type<char4>(uint(vu1.x) | (uint(vu1.y) << 16))) * du1;
                    wu1b = float4(as_type<char4>(uint(vu1.z) | (uint(vu1.w) << 16))) * du1;
                }
                for (uint i = 0u; i < ne; ++i) {
                    device const float* xt = x_all + ulong(toks[i]) * a.n_embd + k0;
                    const float4 x0 = *(device const float4*)xt;
                    const float4 x1 = *(device const float4*)(xt + 4u);
                    ag0[i] += dot(wg0a, x0) + dot(wg0b, x1);
                    au0[i] += dot(wu0a, x0) + dot(wu0b, x1);
                    if (v1) {
                        ag1[i] += dot(wg1a, x0) + dot(wg1b, x1);
                        au1[i] += dot(wu1a, x0) + dot(wu1b, x1);
                    }
                }
            }
            for (uint i = 0u; i < ne; ++i) {
                float sg0 = simd_sum(ag0[i]), su0 = simd_sum(au0[i]);
                float sg1 = v1 ? simd_sum(ag1[i]) : 0.0f;
                float su1 = v1 ? simd_sum(au1[i]) : 0.0f;
                if (lane == 0) {
                    device float* dst = moe_h + (ulong(toks[i]) * a.topk + slts[i]) * a.n_ff_exp;
                    dst[r0] = g4_gelu_tanh(sg0) * su0;
                    if (v1) dst[r1] = g4_gelu_tanh(sg1) * su1;
                }
            }
        }
        return;
    }

    constexpr int UNIT = G4Fmt<F>::UNIT;
    const uint nu = a.n_embd / UNIT;
    const uint row = tg.x * 16u + uint(sg) * 2u + uint(lane >> 4);
    const uint rl = uint(lane & 15u);
    if (row >= a.n_ff_exp) return;
    device const uchar* gr = g_base + ulong(row) * a.gu_row;
    device const uchar* ur = u_base + ulong(row) * a.gu_row;
    for (uint i = 0u; i < cnt; ++i) {
        const uint tok = plan[G4_P_TOK + off0 + i];
        const uint slt = plan[G4_P_SLT + off0 + i];
        device const float* xt = x_all + ulong(tok) * a.n_embd;
        float ag = 0.0f, au = 0.0f;
        for (uint u = rl; u < nu; u += 16u) {
            g4_dot_gu_unit<F>(gr, ur, int(u), xt, u * UNIT, ag, au);
        }
        ag = g4_lane_sum<16>(ag);
        au = g4_lane_sum<16>(au);
        if (rl == 0u) moe_h[(ulong(tok) * a.topk + slt) * a.n_ff_exp + row] = g4_gelu_tanh(ag) * au;
    }
}

// Batched (M >= 2 and Prefill) Deduplicated MoE Down
template <int F>
kernel void g4_moe_down_batched_t(device const uchar* w_dn  [[buffer(0)]],
                                  device const float* moe_h [[buffer(1)]],
                                  device float* moe_ye      [[buffer(2)]],
                                  device const uint* plan   [[buffer(3)]],
                                  constant G4MoeArgs& a     [[buffer(4)]],
                                  uint2 tg                  [[threadgroup_position_in_grid]],
                                  ushort sg                 [[simdgroup_index_in_threadgroup]],
                                  ushort lane               [[thread_index_in_simdgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    device const uchar* d_base = w_dn + ulong(e) * a.d_stride;

    if (F == G4_Q8_0) {
        const uint nb = a.n_ff_exp >> 5;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        const uint r0 = tg.x * 32u + uint(sg) * 4u;
        if (r0 >= a.n_embd) return;
        const uint nr = min(4u, a.n_embd - r0);
        device const uchar* p0 = d_base + ulong(r0) * a.d_row;
        device const uchar* p1 = (nr > 1u) ? (p0 + a.d_row) : p0;
        device const uchar* p2 = (nr > 2u) ? (p1 + a.d_row) : p0;
        device const uchar* p3 = (nr > 3u) ? (p2 + a.d_row) : p0;

        for (uint p_i = 0u; p_i < cnt; p_i += 4u) {
            const uint ne = min(4u, cnt - p_i);
            uint toks[4], slts[4];
            for (uint i = 0u; i < ne; ++i) {
                toks[i] = plan[G4_P_TOK + off0 + p_i + i];
                slts[i] = plan[G4_P_SLT + off0 + p_i + i];
            }
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0}, s2[4] = {0,0,0,0}, s3[4] = {0,0,0,0};
            for (uint ib = ix; ib < nb; ib += 8u) {
                const uint k0 = (ib << 5) + (il << 3);
                const ulong bo = ulong(ib) * 34ul;
                const float d0 = float(*(device const half*)(p0 + bo));
                const ushort4 v0 = ushort4(*(device const packed_ushort4*)(p0 + bo + 2u + il * 8u));
                const float4 w0a = float4(as_type<char4>(uint(v0.x) | (uint(v0.y) << 16))) * d0;
                const float4 w0b = float4(as_type<char4>(uint(v0.z) | (uint(v0.w) << 16))) * d0;
                float4 w1a = float4(0), w1b = float4(0), w2a = float4(0), w2b = float4(0), w3a = float4(0), w3b = float4(0);
                if (nr > 1u) {
                    const float d1 = float(*(device const half*)(p1 + bo));
                    const ushort4 v1 = ushort4(*(device const packed_ushort4*)(p1 + bo + 2u + il * 8u));
                    w1a = float4(as_type<char4>(uint(v1.x) | (uint(v1.y) << 16))) * d1;
                    w1b = float4(as_type<char4>(uint(v1.z) | (uint(v1.w) << 16))) * d1;
                }
                if (nr > 2u) {
                    const float d2 = float(*(device const half*)(p2 + bo));
                    const ushort4 v2 = ushort4(*(device const packed_ushort4*)(p2 + bo + 2u + il * 8u));
                    w2a = float4(as_type<char4>(uint(v2.x) | (uint(v2.y) << 16))) * d2;
                    w2b = float4(as_type<char4>(uint(v2.z) | (uint(v2.w) << 16))) * d2;
                }
                if (nr > 3u) {
                    const float d3 = float(*(device const half*)(p3 + bo));
                    const ushort4 v3 = ushort4(*(device const packed_ushort4*)(p3 + bo + 2u + il * 8u));
                    w3a = float4(as_type<char4>(uint(v3.x) | (uint(v3.y) << 16))) * d3;
                    w3b = float4(as_type<char4>(uint(v3.z) | (uint(v3.w) << 16))) * d3;
                }
                for (uint i = 0u; i < ne; ++i) {
                    device const float* xt = moe_h + (ulong(toks[i]) * a.topk + slts[i]) * a.n_ff_exp + k0;
                    const float4 x0 = *(device const float4*)xt;
                    const float4 x1 = *(device const float4*)(xt + 4u);
                    s0[i] += dot(w0a, x0) + dot(w0b, x1);
                    if (nr > 1u) s1[i] += dot(w1a, x0) + dot(w1b, x1);
                    if (nr > 2u) s2[i] += dot(w2a, x0) + dot(w2b, x1);
                    if (nr > 3u) s3[i] += dot(w3a, x0) + dot(w3b, x1);
                }
            }
            for (uint i = 0u; i < ne; ++i) {
                float o0 = simd_sum(s0[i]);
                float o1 = (nr > 1u) ? simd_sum(s1[i]) : 0.0f;
                float o2 = (nr > 2u) ? simd_sum(s2[i]) : 0.0f;
                float o3 = (nr > 3u) ? simd_sum(s3[i]) : 0.0f;
                if (lane == 0) {
                    device float* dst = moe_ye + (ulong(toks[i]) * a.topk + slts[i]) * a.n_embd;
                    dst[r0] = o0;
                    if (nr > 1u) dst[r0 + 1u] = o1;
                    if (nr > 2u) dst[r0 + 2u] = o2;
                    if (nr > 3u) dst[r0 + 3u] = o3;
                }
            }
        }
        return;
    }

    constexpr int UNIT = G4Fmt<F>::UNIT;
    const uint nu = a.n_ff_exp / UNIT;
    const uint row = tg.x * 32u + uint(sg) * 4u + uint(lane >> 3);
    const uint rl = uint(lane & 7u);
    if (row >= a.n_embd) return;
    device const uchar* dr = d_base + ulong(row) * a.d_row;
    for (uint i = 0u; i < cnt; ++i) {
        const uint tok = plan[G4_P_TOK + off0 + i];
        const uint slt = plan[G4_P_SLT + off0 + i];
        device const float* xt = moe_h + (ulong(tok) * a.topk + slt) * a.n_ff_exp;
        float s = 0.0f;
        for (uint u = rl; u < nu; u += 8u) {
            s += g4_dot_unit<F>(dr, int(u), xt, u * UNIT);
        }
        s = g4_lane_sum<8>(s);
        if (rl == 0u) moe_ye[(ulong(tok) * a.topk + slt) * a.n_embd + row] = s;
    }
}

#define G4_MOE_INST(NAME, F) \
    template [[host_name("g4_moe_gu1_" #NAME)]]  kernel decltype(g4_moe_gu1_t<F>)        g4_moe_gu1_t<F>; \
    template [[host_name("g4_moe_dn1_" #NAME)]]  kernel decltype(g4_moe_down1_t<F>)      g4_moe_down1_t<F>; \
    template [[host_name("g4_moe_gu_" #NAME)]]   kernel decltype(g4_moe_gu_batched_t<F>) g4_moe_gu_batched_t<F>; \
    template [[host_name("g4_moe_dn_" #NAME)]]   kernel decltype(g4_moe_down_batched_t<F>) g4_moe_down_batched_t<F>;

G4_MOE_INST(q8_0, G4_Q8_0)
G4_MOE_INST(q6_k, G4_Q6_K)
G4_MOE_INST(q5_k, G4_Q5_K)
G4_MOE_INST(q4_k, G4_Q4_K)
G4_MOE_INST(q4_0, G4_Q4_0)
G4_MOE_INST(bf16, G4_BF16)
G4_MOE_INST(f32,  G4_F32)

// Hardware simdgroup_half8x8 -> FP32 MMA MoE Prefill for Q8_0 (BM=64, BK=32, 10.2 KB TGSRAM, 256 threads = 8 SGs):
//   99% of experts fit in ONE DRAM pass at pp512 (cnt <= 64), 4x weight reuse per MMA, interleaved sg_c!
static inline void g4_dq_q8_half8(device const uchar* blk, uint qtr, threadgroup half* dst) {
    const half d = *(device const half*)blk;
    device const ushort* p = (device const ushort*)(blk + 2u + qtr * 8u);
    const ushort4 v = ushort4(*(device const packed_ushort4*)p);
    threadgroup half4* d4 = (threadgroup half4*)dst;
    d4[0] = half4(as_type<char4>(uint(v.x) | (uint(v.y) << 16))) * d;
    d4[1] = half4(as_type<char4>(uint(v.z) | (uint(v.w) << 16))) * d;
}

kernel void g4_moe_gu_mma_q8_0(device const uchar* w_gu   [[buffer(0)]],
                               device const float* x_all  [[buffer(1)]],
                               device float* moe_h        [[buffer(2)]],
                               device const uint* plan    [[buffer(3)]],
                               constant G4MoeArgs& a      [[buffer(4)]],
                               device const uchar* w_up_s [[buffer(5)]],
                               uint2 tg                   [[threadgroup_position_in_grid]],
                               ushort sg                  [[simdgroup_index_in_threadgroup]],
                               ushort lane                [[thread_index_in_simdgroup]],
                               ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row_base = tg.x * 32u;
    if (row_base >= a.n_ff_exp) return;

    device const uchar* g_base = w_gu + ulong(e) * a.gu_stride + a.gate_off;
    device const uchar* u_base = a.separate_up
        ? (w_up_s + ulong(e) * a.gu_stride)
        : (w_gu + ulong(e) * a.gu_stride + a.up_off);

    constexpr uint K_STRIDE = 40u;
    threadgroup union {
        struct { half g[32u * K_STRIDE]; half u[32u * K_STRIDE]; } ws;
        struct { float g[8][64];         float u[8][64]; } cs;
    } sh;
    threadgroup half xs[64u * K_STRIDE];

    const uint sg_r = uint(sg) >> 1; // 0..3 -> 32 rows (8/SG)
    const uint sg_c = uint(sg) & 1u; // 0..1 -> interleaved 8-tok blocks {0..7,16..23,32..39,48..55} vs {8..15,...}
    const uint n_f4 = a.n_embd >> 2;

    for (uint k_tok = 0u; k_tok < cnt; k_tok += 64u) {
        const uint rem = min(64u, cnt - k_tok);
        const uint my_jb = (rem > sg_c * 8u) ? ((rem - sg_c * 8u + 15u) >> 4) : 0u;
        simdgroup_float8x8 Cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Cg1 = Cg0, Cg2 = Cg0, Cg3 = Cg0;
        simdgroup_float8x8 Cu0 = Cg0, Cu1 = Cg0, Cu2 = Cg0, Cu3 = Cg0;

        for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
            // 1. Load xs[64][32] (512 float4s -> 2 coalesced loads per thread!)
            #pragma unroll
            for (uint st = 0u; st < 2u; ++st) {
                const uint idx = st * 256u + uint(tid);
                const uint cc  = idx >> 3;  // 0..63
                const uint j4  = idx & 7u;  // 0..7
                const uint kf4 = (k0 >> 2) + j4;
                half4 v = half4(0.0h);
                if (cc < rem && kf4 < n_f4) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + cc];
                    v = half4(clamp(*(device const float4*)(x_all + ulong(tok) * a.n_embd + kf4 * 4u), -65500.0f, 65500.0f));
                }
                *(threadgroup half4*)(xs + cc * K_STRIDE + j4 * 4u) = v;
            }
            // 2. Dequantize gate[32][32] (tid 0..127) & up[32][32] (tid 128..255) — 4 threads/Q8_0 block!
            {
                const bool is_up = (tid >= 128u);
                const uint t   = is_up ? (uint(tid) - 128u) : uint(tid);
                const uint wr  = t >> 2;  // 0..31 row
                const uint qtr = t & 3u;  // 0..3 -> 8 elems
                const uint gr  = min(row_base + wr, a.n_ff_exp - 1u);
                device const uchar* rp = (is_up ? u_base : g_base) + ulong(gr) * a.gu_row;
                const uint ib = k0 >> 5;
                threadgroup half* dst = (is_up ? sh.ws.u : sh.ws.g) + wr * K_STRIDE + qtr * 8u;
                g4_dq_q8_half8(rp + ulong(ib) * 34ul, qtr, dst);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (my_jb > 0u) {
                threadgroup const half* wg  = sh.ws.g + sg_r * 8u * K_STRIDE;
                threadgroup const half* wu  = sh.ws.u + sg_r * 8u * K_STRIDE;
                threadgroup const half* xb0 = xs + (0u  + sg_c * 8u) * K_STRIDE;
                threadgroup const half* xb1 = xs + (16u + sg_c * 8u) * K_STRIDE;
                threadgroup const half* xb2 = xs + (32u + sg_c * 8u) * K_STRIDE;
                threadgroup const half* xb3 = xs + (48u + sg_c * 8u) * K_STRIDE;
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 Ag, Au, B;
                    simdgroup_load(Ag, wg + kk, K_STRIDE);
                    simdgroup_load(Au, wu + kk, K_STRIDE);
                    simdgroup_load(B, xb0 + kk, K_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(Cg0, Ag, B, Cg0);
                    simdgroup_multiply_accumulate(Cu0, Au, B, Cu0);
                    if (my_jb >= 2u) {
                        simdgroup_load(B, xb1 + kk, K_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(Cg1, Ag, B, Cg1);
                        simdgroup_multiply_accumulate(Cu1, Au, B, Cu1);
                    }
                    if (my_jb >= 3u) {
                        simdgroup_load(B, xb2 + kk, K_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(Cg2, Ag, B, Cg2);
                        simdgroup_multiply_accumulate(Cu2, Au, B, Cu2);
                    }
                    if (my_jb >= 4u) {
                        simdgroup_load(B, xb3 + kk, K_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(Cg3, Ag, B, Cg3);
                        simdgroup_multiply_accumulate(Cu3, Au, B, Cu3);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint jb = 0u; jb < my_jb; ++jb) {
            if (jb == 0u)      { simdgroup_store(Cg0, &sh.cs.g[sg][0], 8u); simdgroup_store(Cu0, &sh.cs.u[sg][0], 8u); }
            else if (jb == 1u) { simdgroup_store(Cg1, &sh.cs.g[sg][0], 8u); simdgroup_store(Cu1, &sh.cs.u[sg][0], 8u); }
            else if (jb == 2u) { simdgroup_store(Cg2, &sh.cs.g[sg][0], 8u); simdgroup_store(Cu2, &sh.cs.u[sg][0], 8u); }
            else               { simdgroup_store(Cg3, &sh.cs.g[sg][0], 8u); simdgroup_store(Cu3, &sh.cs.u[sg][0], 8u); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint lt_base = jb * 16u + sg_c * 8u;
            for (uint i = uint(lane); i < 64u; i += 32u) {
                const uint r  = i >> 3;
                const uint c  = i & 7u;
                const uint gr = row_base + sg_r * 8u + r;
                const uint lt = lt_base + c;
                if (lt < rem && gr < a.n_ff_exp) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + lt];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + lt];
                    moe_h[(ulong(tok) * a.topk + slt) * a.n_ff_exp + gr] =
                        g4_gelu_tanh(sh.cs.g[sg][i]) * sh.cs.u[sg][i];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Hardware simdgroup_half8x8 -> FP32 MMA MoE Prefill Down for Q8_0 (BN=64, BM=64, BK=32, 10.2 KB TGSRAM, 256 threads)
kernel void g4_moe_dn_mma_q8_0(device const uchar* w_dn  [[buffer(0)]],
                               device const float* moe_h [[buffer(1)]],
                               device float* moe_ye      [[buffer(2)]],
                               device const uint* plan   [[buffer(3)]],
                               constant G4MoeArgs& a     [[buffer(4)]],
                               uint2 tg                  [[threadgroup_position_in_grid]],
                               ushort sg                 [[simdgroup_index_in_threadgroup]],
                               ushort lane               [[thread_index_in_simdgroup]],
                               ushort tid                [[thread_index_in_threadgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row_base = tg.x * 64u;
    if (row_base >= a.n_embd) return;

    device const uchar* d_base = w_dn + ulong(e) * a.d_stride;

    constexpr uint K_STRIDE = 40u;
    threadgroup union {
        half  ws[64u * K_STRIDE];
        float cs[8][64];
    } sh;
    threadgroup half xs[64u * K_STRIDE];

    const uint sg_r = uint(sg) >> 1; // 0..3 -> 64 rows (16/SG = 2 blocks of 8)
    const uint sg_c = uint(sg) & 1u; // 0..1 -> interleaved 8-tok blocks
    const uint n_f4 = a.n_ff_exp >> 2;

    for (uint k_tok = 0u; k_tok < cnt; k_tok += 64u) {
        const uint rem = min(64u, cnt - k_tok);
        const uint my_jb = (rem > sg_c * 8u) ? ((rem - sg_c * 8u + 15u) >> 4) : 0u;
        simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C01 = C00, C02 = C00, C03 = C00;
        simdgroup_float8x8 C10 = C00, C11 = C00, C12 = C00, C13 = C00;

        for (uint k0 = 0u; k0 < a.n_ff_exp; k0 += 32u) {
            // 1. Load xs[64][32] (512 float4s -> 2 coalesced loads per thread!)
            #pragma unroll
            for (uint st = 0u; st < 2u; ++st) {
                const uint idx = st * 256u + uint(tid);
                const uint cc  = idx >> 3;
                const uint j4  = idx & 7u;
                const uint kf4 = (k0 >> 2) + j4;
                half4 v = half4(0.0h);
                if (cc < rem && kf4 < n_f4) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + cc];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + cc];
                    v = half4(clamp(*(device const float4*)(moe_h + (ulong(tok) * a.topk + slt) * a.n_ff_exp + kf4 * 4u), -65500.0f, 65500.0f));
                }
                *(threadgroup half4*)(xs + cc * K_STRIDE + j4 * 4u) = v;
            }
            // 2. Dequantize down[64][32] across ALL 256 threads (4 threads/Q8_0 block!)
            {
                const uint wr  = uint(tid) >> 2; // 0..63 row
                const uint qtr = uint(tid) & 3u; // 0..3 -> 8 elems
                const uint gr  = min(row_base + wr, a.n_embd - 1u);
                device const uchar* rp = d_base + ulong(gr) * a.d_row;
                const uint ib = k0 >> 5;
                g4_dq_q8_half8(rp + ulong(ib) * 34ul, qtr, sh.ws + wr * K_STRIDE + qtr * 8u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (my_jb > 0u) {
                threadgroup const half* w0  = sh.ws + (sg_r * 16u)      * K_STRIDE;
                threadgroup const half* w1  = sh.ws + (sg_r * 16u + 8u) * K_STRIDE;
                threadgroup const half* xb0 = xs + (0u  + sg_c * 8u) * K_STRIDE;
                threadgroup const half* xb1 = xs + (16u + sg_c * 8u) * K_STRIDE;
                threadgroup const half* xb2 = xs + (32u + sg_c * 8u) * K_STRIDE;
                threadgroup const half* xb3 = xs + (48u + sg_c * 8u) * K_STRIDE;
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 A0, A1, B;
                    simdgroup_load(A0, w0 + kk, K_STRIDE);
                    simdgroup_load(A1, w1 + kk, K_STRIDE);
                    simdgroup_load(B, xb0 + kk, K_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C00, A0, B, C00);
                    simdgroup_multiply_accumulate(C10, A1, B, C10);
                    if (my_jb >= 2u) {
                        simdgroup_load(B, xb1 + kk, K_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(C01, A0, B, C01);
                        simdgroup_multiply_accumulate(C11, A1, B, C11);
                    }
                    if (my_jb >= 3u) {
                        simdgroup_load(B, xb2 + kk, K_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(C02, A0, B, C02);
                        simdgroup_multiply_accumulate(C12, A1, B, C12);
                    }
                    if (my_jb >= 4u) {
                        simdgroup_load(B, xb3 + kk, K_STRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(C03, A0, B, C03);
                        simdgroup_multiply_accumulate(C13, A1, B, C13);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint jb = 0u; jb < my_jb; ++jb) {
            const uint lt_base = jb * 16u + sg_c * 8u;
            #pragma unroll
            for (uint ir = 0u; ir < 2u; ++ir) {
                if (ir == 0u) {
                    if (jb == 0u)      simdgroup_store(C00, &sh.cs[sg][0], 8u);
                    else if (jb == 1u) simdgroup_store(C01, &sh.cs[sg][0], 8u);
                    else if (jb == 2u) simdgroup_store(C02, &sh.cs[sg][0], 8u);
                    else               simdgroup_store(C03, &sh.cs[sg][0], 8u);
                } else {
                    if (jb == 0u)      simdgroup_store(C10, &sh.cs[sg][0], 8u);
                    else if (jb == 1u) simdgroup_store(C11, &sh.cs[sg][0], 8u);
                    else if (jb == 2u) simdgroup_store(C12, &sh.cs[sg][0], 8u);
                    else               simdgroup_store(C13, &sh.cs[sg][0], 8u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = uint(lane); i < 64u; i += 32u) {
                    const uint r  = i >> 3;
                    const uint c  = i & 7u;
                    const uint gr = row_base + sg_r * 16u + ir * 8u + r;
                    const uint lt = lt_base + c;
                    if (lt < rem && gr < a.n_embd) {
                        const uint tok = plan[G4_P_TOK + off0 + k_tok + lt];
                        const uint slt = plan[G4_P_SLT + off0 + k_tok + lt];
                        moe_ye[(ulong(tok) * a.topk + slt) * a.n_embd + gr] = sh.cs[sg][i];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =================================================================================================
// 7. Logit Softcapping + 128-TG Parallel Argmax (M = 1..8)
// =================================================================================================
struct G4LogitArgs {
    uint vocab_size;
    uint n_tok;
    uint n_parts;
    float softcap; // 30.0f (or 0.0f to skip)
};

kernel void g4_softcap(device float* logits        [[buffer(0)]],
                       constant G4LogitArgs& a     [[buffer(1)]],
                       uint gid                    [[thread_position_in_grid]]) {
    const uint tot = a.vocab_size * a.n_tok;
    if (gid >= tot || a.softcap <= 0.0f) return;
    const float inv_c = 1.0f / a.softcap;
    logits[gid] = a.softcap * precise::tanh(logits[gid] * inv_c);
}

// Grid: (128, n_tok, 1), Threads: (256, 1, 1)
kernel void g4_argmax_part(device const float* logits [[buffer(0)]],
                           device float* part_v       [[buffer(1)]],
                           device int* part_i         [[buffer(2)]],
                           constant G4LogitArgs& a    [[buffer(3)]],
                           uint2 tg                   [[threadgroup_position_in_grid]],
                           ushort sg                  [[simdgroup_index_in_threadgroup]],
                           ushort lane                [[thread_index_in_simdgroup]],
                           ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint p = tg.x;
    const uint t = tg.y;
    if (t >= a.n_tok) return;
    const uint V = a.vocab_size;
    device const float* lt = logits + ulong(t) * V;
    const uint stride = a.n_parts * 256u;
    float bv = -INFINITY;
    int bi = 0;
    for (uint i = p * 256u + tid; i < V; i += stride) {
        float v = lt[i];
        if (v > bv) { bv = v; bi = int(i); }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_xor(bv, o);
        int oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (lane < 8) ? sv[lane] : -INFINITY;
        int ix = (lane < 8) ? si[lane] : 0;
        for (ushort o = 4; o > 0; o >>= 1) {
            float ov = simd_shuffle_xor(v, o);
            int oi = simd_shuffle_xor(ix, o);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) {
            part_v[ulong(t) * a.n_parts + p] = v;
            part_i[ulong(t) * a.n_parts + p] = ix;
        }
    }
}

// Grid: (1, n_tok, 1), Threads: (256, 1, 1)
kernel void g4_argmax_final(device const float* part_v [[buffer(0)]],
                            device const int* part_i   [[buffer(1)]],
                            device int* out_idx        [[buffer(2)]],
                            constant G4LogitArgs& a    [[buffer(3)]],
                            uint2 tg                   [[threadgroup_position_in_grid]],
                            ushort sg                  [[simdgroup_index_in_threadgroup]],
                            ushort lane                [[thread_index_in_simdgroup]],
                            ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint t = tg.y;
    if (t >= a.n_tok) return;
    float bv = (tid < a.n_parts) ? part_v[ulong(t) * a.n_parts + tid] : -INFINITY;
    int bi = (tid < a.n_parts) ? part_i[ulong(t) * a.n_parts + tid] : 0;
    threadgroup float sv[8];
    threadgroup int si[8];
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_xor(bv, o);
        int oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (lane < 8) ? sv[lane] : -INFINITY;
        int ix = (lane < 8) ? si[lane] : 0;
        for (ushort o = 4; o > 0; o >>= 1) {
            float ov = simd_shuffle_xor(v, o);
            int oi = simd_shuffle_xor(ix, o);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) out_idx[t] = ix;
    }
}

// =================================================================================================
// 8. Optional Per-Layer Embeddings (PLE) for Gemma 4 E2B / E4B / 12B
// =================================================================================================
struct G4PleArgs {
    uint ple_dim;
    uint n_layers;
    uint n_tok;
    uint layer_idx;
    float eps;
    float proj_scale; // 1 / sqrt(n_embd)
    float inp_scale;  // 1 / sqrt(2)
    uint pad;
};

// Combines per_layer_model_proj output [n_tok, n_layers, ple_dim] with tok_ple_embd [n_tok, n_layers, ple_dim]:
//   proj_normed = rms_norm(proj, eps / proj_scale^2) * (proj_norm_w * inp_scale)
//   out = proj_normed + tok_ple_embd * (sqrt(ple_dim) * inp_scale)
kernel void g4_ple_combine(device const float* proj_in      [[buffer(0)]],
                           device const float* tok_ple_in   [[buffer(1)]],
                           device const float* proj_norm_w  [[buffer(2)]],
                           device float* ple_out            [[buffer(3)]],
                           constant G4PleArgs& a            [[buffer(4)]],
                           uint2 tg                         [[threadgroup_position_in_grid]],
                           ushort sg                        [[simdgroup_index_in_threadgroup]],
                           ushort lane                      [[thread_index_in_simdgroup]],
                           ushort tid                       [[thread_index_in_threadgroup]]) {
    const uint il = tg.x;
    const uint t  = tg.y;
    if (il >= a.n_layers || t >= a.n_tok) return;
    const uint D = a.ple_dim;
    const ulong off = (ulong(t) * a.n_layers + il) * D;
    device const float* pr = proj_in + off;
    device const float* tk = tok_ple_in + off;
    device float* dst = ple_out + off;

    threadgroup float sm[9];
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = pr[i];
        ss = fma(v, v, ss);
    }
    const float proj_eps = a.eps / (a.proj_scale * a.proj_scale);
    const float inv = g4_tg_rms_inv(ss, D, proj_eps, sg, lane, sm) * a.inp_scale;
    const float tok_sc = sqrt(float(D)) * a.inp_scale;
    for (uint i = tid; i < D; i += 256u) {
        dst[i] = pr[i] * inv * proj_norm_w[i] + tk[i] * tok_sc;
    }
}

// Elementwise gelu(gate) * ple_this_layer
kernel void g4_ple_gate_mul(device const float* gate_in [[buffer(0)]],
                            device const float* ple_all [[buffer(1)]],
                            device float* out           [[buffer(2)]],
                            constant G4PleArgs& a       [[buffer(3)]],
                            uint2 gid                   [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= a.ple_dim || t >= a.n_tok) return;
    const float g = gate_in[ulong(t) * a.ple_dim + d];
    const float p = ple_all[(ulong(t) * a.n_layers + a.layer_idx) * a.ple_dim + d];
    out[ulong(t) * a.ple_dim + d] = g4_gelu_tanh(g) * p;
}
