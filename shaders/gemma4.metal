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

static inline float g4_gate_act(float x, uint is_silu) {
    return is_silu ? (x / (1.0f + exp(-x))) : g4_gelu_tanh(x);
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

// Standalone RMSNorm (256 threads/TG, grid=(n_tok, 1, 1); has_next_norm bit 1 => FP16 output)
kernel void g4_rmsnorm(device const float* x      [[buffer(0)]],
                       device const float* w      [[buffer(1)]],
                       device uchar* y_raw        [[buffer(2)]],
                       constant G4RmsArgs& a      [[buffer(3)]],
                       uint tg                    [[threadgroup_position_in_grid]],
                       ushort sg                  [[simdgroup_index_in_threadgroup]],
                       ushort lane                [[thread_index_in_simdgroup]],
                       ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_tok) return;
    const uint H = a.n_embd;
    const ulong off = ulong(t) * H;
    device const float* xt = x + off;
    const bool out_f16 = ((a.has_next_norm & 2u) != 0u);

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
    if (out_f16) {
        device half* yt = ((device half*)y_raw) + off;
        device half4* y4 = (device half4*)yt;
        if (a.has_weight) {
            device const float4* w4 = (device const float4*)w;
            for (uint i = tid; i < H4; i += 256u) y4[i] = half4(clamp(x4[i] * inv * w4[i], -65500.0f, 65500.0f));
            for (uint i = (H4 << 2) + tid; i < H; i += 256u) yt[i] = half(clamp(xt[i] * inv * w[i], -65500.0f, 65500.0f));
        } else {
            for (uint i = tid; i < H4; i += 256u) y4[i] = half4(clamp(x4[i] * inv, -65500.0f, 65500.0f));
            for (uint i = (H4 << 2) + tid; i < H; i += 256u) yt[i] = half(clamp(xt[i] * inv, -65500.0f, 65500.0f));
        }
    } else {
        device float* yt = ((device float*)y_raw) + off;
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
}

// Super-fused Post-Attention for Dense layers (has_next_norm bit 1 => FP16 h_ffn):
//   attn_out = x + rms_norm(attn_y, post_attn_w)
//   h_ffn    = rms_norm(attn_out, ffn_norm_w)
kernel void g4_post_attn_dense(device const float* x           [[buffer(0)]],
                               device const float* attn_y      [[buffer(1)]],
                               device const float* post_attn_w [[buffer(2)]],
                               device const float* ffn_norm_w  [[buffer(3)]],
                               device float* attn_out          [[buffer(4)]],
                               device uchar* h_ffn_raw         [[buffer(5)]],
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
    const bool out_f16        = ((a.has_next_norm & 2u) != 0u);
    device float4* hf4        = (device float4*)(((device float*)h_ffn_raw) + off);
    device half4*  hfh4       = (device half4*)(((device half*)h_ffn_raw) + off);

    threadgroup float sm[9];
    if (H4 <= 1024u) {
        float4 ay_r[4];
        float ss1 = 0.0f;
        uint n_it = 0u;
        for (uint i = tid; i < H4; i += 256u, ++n_it) {
            float4 v = ay4[i];
            ay_r[n_it] = v;
            ss1 += dot(v, v);
        }
        const float inv1 = g4_tg_rms_inv(ss1, H, a.eps, sg, lane, sm);
        float ss2 = 0.0f;
        for (uint j = 0u, i = tid; j < n_it; ++j, i += 256u) {
            float4 aov = x4[i] + ay_r[j] * inv1 * paw4[i];
            ao4[i] = aov;
            ay_r[j] = aov;
            ss2 += dot(aov, aov);
        }
        const float inv2 = g4_tg_rms_inv(ss2, H, a.eps, sg, lane, sm);
        for (uint j = 0u, i = tid; j < n_it; ++j, i += 256u) {
            float4 hv = ay_r[j] * inv2 * fnw4[i];
            if (out_f16) hfh4[i] = half4(clamp(hv, -65500.0f, 65500.0f));
            else         hf4[i]  = hv;
        }
        return;
    }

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
        float4 hv = ao4[i] * inv2 * fnw4[i];
        if (out_f16) hfh4[i] = half4(clamp(hv, -65500.0f, 65500.0f));
        else         hf4[i]  = hv;
    }
}

// Super-fused Post-Attention for MoE layers (4 outputs in 1 dispatch; has_next_norm bit 1 => FP16 h_mlp/h_moe/r_in!):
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
                             device uchar* h_mlp_raw          [[buffer(7)]],
                             device uchar* h_moe_raw          [[buffer(8)]],
                             device uchar* r_in_raw           [[buffer(9)]],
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
    const bool h_f16          = ((a.has_next_norm & 2u) != 0u);
    const bool hm_f16         = ((a.has_next_norm & 4u) != 0u);
    const bool ri_f16         = ((a.has_next_norm & 8u) != 0u);
    device float4* hm4        = (device float4*)(((device float*)h_mlp_raw) + off);
    device float4* he4        = (device float4*)(((device float*)h_moe_raw) + off);
    device float4* ri4        = (device float4*)(((device float*)r_in_raw) + off);
    device half4*  hmh4       = (device half4*)(((device half*)h_mlp_raw) + off);
    device half4*  heh4       = (device half4*)(((device half*)h_moe_raw) + off);
    device half4*  rih4       = (device half4*)(((device half*)r_in_raw) + off);

    threadgroup float sm[9];
    if (H4 <= 1024u) {
        // Register-resident path (H <= 4096): eliminates ay4 re-read and ao4 re-read!
        float4 rbuf[4];
        float ss1 = 0.0f;
        uint n_it = 0u;
        for (uint i = tid; i < H4; i += 256u, ++n_it) {
            float4 v = ay4[i];
            rbuf[n_it] = v;
            ss1 += dot(v, v);
        }
        const float inv1 = g4_tg_rms_inv(ss1, H, a.eps, sg, lane, sm);

        float ss2 = 0.0f;
        for (uint j = 0u, i = tid; j < n_it; ++j, i += 256u) {
            float4 aov = x4[i] + rbuf[j] * inv1 * paw4[i];
            ao4[i] = aov;
            rbuf[j] = aov;
            ss2 += dot(aov, aov);
        }
        const float inv2 = g4_tg_rms_inv(ss2, H, a.eps, sg, lane, sm);
        const float r_inv = inv2 * a.scale;
        for (uint j = 0u, i = tid; j < n_it; ++j, i += 256u) {
            float4 aov = rbuf[j];
            float4 v1 = aov * inv2  * fn1[i];
            float4 v2 = aov * inv2  * fn2[i];
            float4 v3 = aov * r_inv * rsc[i];
            if (h_f16)  hmh4[i] = half4(clamp(v1, -65500.0f, 65500.0f)); else hm4[i] = v1;
            if (hm_f16) heh4[i] = half4(clamp(v2, -65500.0f, 65500.0f)); else he4[i] = v2;
            if (ri_f16) rih4[i] = half4(clamp(v3, -65500.0f, 65500.0f)); else ri4[i] = v3;
        }
        return;
    }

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
        float4 v1 = aov * inv2  * fn1[i];
        float4 v2 = aov * inv2  * fn2[i];
        float4 v3 = aov * r_inv * rsc[i];
        if (h_f16)  hmh4[i] = half4(clamp(v1, -65500.0f, 65500.0f)); else hm4[i] = v1;
        if (hm_f16) heh4[i] = half4(clamp(v2, -65500.0f, 65500.0f)); else he4[i] = v2;
        if (ri_f16) rih4[i] = half4(clamp(v3, -65500.0f, 65500.0f)); else ri4[i] = v3;
    }
}

// Super-fused Post-FFN for Dense layers (has_next_norm bit 0 => compute h_next, bit 1 => FP16 h_next):
//   x = (attn_out + rms_norm(ffn_y, post_ffw_w)) * out_scale
//   if (has_next_norm & 1) h_next = rms_norm(x, next_norm_w)
kernel void g4_post_ffn_dense(device const float* attn_out    [[buffer(0)]],
                              device const float* ffn_y       [[buffer(1)]],
                              device const float* post_ffw_w  [[buffer(2)]],
                              device const float* out_scale_p [[buffer(3)]],
                              device const float* next_norm_w [[buffer(4)]],
                              device float* x_out             [[buffer(5)]],
                              device uchar* h_next_raw        [[buffer(6)]],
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
    const bool do_next       = ((a.has_next_norm & 1u) != 0u);
    const bool out_f16       = ((a.has_next_norm & 2u) != 0u);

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
        if (do_next) ss2 += dot(xv, xv);
    }
    if (do_next) {
        const float inv2 = g4_tg_rms_inv(ss2, H, a.eps, sg, lane, sm);
        device const float4* nw4 = (device const float4*)next_norm_w;
        if (out_f16) {
            device half4* hn4 = (device half4*)(((device half*)h_next_raw) + off);
            for (uint i = tid; i < H4; i += 256u) hn4[i] = half4(clamp(xo4[i] * inv2 * nw4[i], -65500.0f, 65500.0f));
        } else {
            device float4* hn4 = (device float4*)(((device float*)h_next_raw) + off);
            for (uint i = tid; i < H4; i += 256u) hn4[i] = xo4[i] * inv2 * nw4[i];
        }
    }
}

// Super-fused MoE combine + Post-FFN (all 3 post-norms + combine + residual + layer_scale + next attn_norm in 1 pass!):
//   has_next_norm flags: bit 0 => compute h_next, bit 1 => FP16 h_next, bit 2 => FP16 moe_ye input!
//   y_moe = sum_{k=0..topk-1} w[t,k] * moe_ye[t,k]   (when topk > 0; if topk == 0, reads pre-combined y_moe at moe_ye)
//   c     = rms_norm(y_mlp, post_ffw_n1) + rms_norm(y_moe, post_ffw_n2)
//   x     = (attn_out + rms_norm(c, post_ffw_norm)) * out_scale
//   if (has_next_norm & 1) h_next = rms_norm(x, next_norm_w)
kernel void g4_post_ffn_moe(device const float* attn_out     [[buffer(0)]],
                            device const float* y_mlp        [[buffer(1)]],
                            device const uchar* moe_ye_raw   [[buffer(2)]],
                            device const float* rt_wts       [[buffer(3)]],
                            device const float* post_ffw_n1  [[buffer(4)]],
                            device const float* post_ffw_n2  [[buffer(5)]],
                            device const float* post_ffw_w   [[buffer(6)]],
                            device const float* out_scale_p  [[buffer(7)]],
                            device const float* next_norm_w  [[buffer(8)]],
                            device float* x_out              [[buffer(9)]],
                            device uchar* h_next_raw         [[buffer(10)]],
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
    const bool do_next        = ((a.has_next_norm & 1u) != 0u);
    const bool out_f16        = ((a.has_next_norm & 2u) != 0u);
    const bool ye_bf16        = ((a.has_next_norm & 4u) != 0u);
    device const float*  moe_yef = (device const float*)moe_ye_raw;
    device const ushort* moe_yeb = (device const ushort*)moe_ye_raw;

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
                if (ye_bf16) {
                    for (uint k = 0u; k < K; ++k) {
                        device const ushort4* ek = (device const ushort4*)(moe_yeb + (ulong(t) * K + k) * H);
                        ushort4 b = ek[i];
                        float4 ev = float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                                           as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
                        ve = fma(float4(wt[k]), ev, ve);
                    }
                } else {
                    for (uint k = 0u; k < K; ++k) {
                        device const float4* ek = (device const float4*)(moe_yef + (ulong(t) * K + k) * H);
                        ve = fma(float4(wt[k]), ek[i], ve);
                    }
                }
            } else {
                if (ye_bf16) {
                    ushort4 b = ((device const ushort4*)(moe_yeb + off))[i];
                    ve = float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                                as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
                } else {
                    ve = ((device const float4*)(moe_yef + off))[i];
                }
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
            if (do_next) ss_x += dot(xv, xv);
        }
        if (do_next) {
            const float inv_x = g4_tg_rms_inv(ss_x, H, a.eps, sg, lane, sm);
            device const float4* nw4 = (device const float4*)next_norm_w;
            device half4*  hnh4      = (device half4*)(((device half*)h_next_raw) + off);
            device float4* hnf4      = (device float4*)(((device float*)h_next_raw) + off);
            for (uint j = 0u, i = tid; j < n_it; ++j, i += 256u) {
                float4 hv = ve_r[j] * inv_x * nw4[i];
                if (out_f16) hnh4[i] = half4(clamp(hv, -65500.0f, 65500.0f));
                else         hnf4[i] = hv;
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
            if (ye_bf16) {
                for (uint k = 0u; k < K; ++k) {
                    device const ushort4* ek = (device const ushort4*)(moe_yeb + (ulong(t) * K + k) * H);
                    ushort4 b = ek[i];
                    float4 ev = float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                                       as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
                    ve = fma(float4(wt[k]), ev, ve);
                }
            } else {
                for (uint k = 0u; k < K; ++k) {
                    device const float4* ek = (device const float4*)(moe_yef + (ulong(t) * K + k) * H);
                    ve = fma(float4(wt[k]), ek[i], ve);
                }
            }
        } else {
            if (ye_bf16) {
                ushort4 b = ((device const ushort4*)(moe_yeb + off))[i];
                ve = float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                            as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
            } else {
                ve = ((device const float4*)(moe_yef + off))[i];
            }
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
        if (do_next) ss_x += dot(xv, xv);
    }
    if (do_next) {
        const float inv_x = g4_tg_rms_inv(ss_x, H, a.eps, sg, lane, sm);
        device const float4* nw4 = (device const float4*)next_norm_w;
        if (out_f16) {
            device half4* hn4 = (device half4*)(((device half*)h_next_raw) + off);
            for (uint i = tid; i < H4; i += 256u) hn4[i] = half4(clamp(xo4[i] * inv_x * nw4[i], -65500.0f, 65500.0f));
        } else {
            device float4* hn4 = (device float4*)(((device float*)h_next_raw) + off);
            for (uint i = tid; i < H4; i += 256u) hn4[i] = xo4[i] * inv_x * nw4[i];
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

// SWA / hd=256 Hardware MMA FlashAttention Prefill (sQ-cached, 2 TGs/core, 16-reg FP32 O, causal reverse-tile):
//   BQ = 8, BK = 16, 128 threads = 4 SGs, 14.3 KB TGSRAM -> 2 TGs/core, 1.63x faster!
//   Grid: ((n_tok + 7) / 8, n_head, 1), Threads: (128, 1, 1)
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
    const uint n_tiles = (a.n_tok + 7u) >> 3;
    if (tg.x >= n_tiles || tg.y >= a.n_head) return;
    const uint t0 = (n_tiles - 1u - tg.x) * 8u;
    const uint qh = tg.y;

    constexpr uint STR = 264u;
    constexpr float kLog2E = 1.4426950408889634f;
    threadgroup half  sQ[8][STR];    //  4.22 KB (Q loaded ONCE!)
    threadgroup half  sKV[16][STR];  //  8.45 KB
    threadgroup float sS[2][8][20];  //  1.28 KB
    threadgroup half  sP[8][20];     //  0.32 KB
    threadgroup float sA[8];         //  32 B
    threadgroup float sL[8];         //  32 B -> Total 14.3 KB <= 16 KB -> 2 TGs/core!

    const uint gqa = a.n_head / a.n_head_kv;
    const uint kh  = qh / gqa;
    {
        const uint qr = uint(tid) >> 4;  // 0..7
        const uint qc = uint(tid) & 15u; // 0..15 (16 halfs = 2 uint4s/thr)
        device const uint4* qp = (device const uint4*)(q_h + (ulong(qh) * a.q_stride_pf + t0 + qr) * 256ul + qc * 16u);
        threadgroup uint4* dq = (threadgroup uint4*)(&sQ[qr][qc * 16u]);
        dq[0] = qp[0];
        dq[1] = qp[1];
    }

    const uint sg_k  = uint(sg) >> 1; // 0..1 -> 8 K-cols
    const uint sg_dh = uint(sg) & 1u; // 0..1 -> 128 D-half
    const uint qid   = uint(lane) >> 2;
    const uint fm    = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    const uint my_t  = t0 + fm;
    const bool valid_q = (my_t < a.n_tok);
    const uint q_pos = a.pos0 + my_t;
    const uint q_hi  = (a.part_size != 0u) ? (a.pos0 + a.n_tok - 1u) : q_pos;
    const uint my_win_lo = (a.is_swa && q_pos >= a.sliding_window) ? (q_pos + 1u - a.sliding_window) : 0u;

    const uint t_last = min(t0 + 7u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + t0;
    const uint q_pos_max = a.pos0 + t_last;
    const uint kv_lo = (a.is_swa && q_pos_min >= a.sliding_window) ? (q_pos_min + 1u - a.sliding_window) : 0u;
    const uint kv_hi = (a.part_size != 0u) ? (a.pos0 + a.n_tok) : (q_pos_max + 1u);
    const uint win_lo_max = (a.is_swa && q_pos_max >= a.sliding_window) ? (q_pos_max + 1u - a.sliding_window) : 0u;

    // ONLY 8 FP32 simdgroup matrices = 16 FP32 regs/thread -> zero spill!
    simdgroup_float8x8 O0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 O1 = O0, O2 = O0, O3 = O0, O4 = O0, O5 = O0, O6 = O0, O7 = O0;
    float m_r = -INFINITY;
    float l_r = 0.0f;
    if (tid < 8u) sL[tid] = 0.0f;

    const uint kr = uint(tid) >> 3; // 0..15
    const uint ch = uint(tid) & 7u; // 0..7 (32 elems)
    const uint d_off = uint(sg) * 64u;

    for (uint kb = kv_lo; kb < kv_hi; kb += 16u) {
        const uint tile_k = min(16u, kv_hi - kb);
        g4_ld_kv_blk32(&sKV[kr][ch * 32u], kv_k, kv_ksc, kb + kr, (kr < tile_k), ch, 256u,
                       a.kv_cap, a.is_swa, a.n_head_kv, kh, a.kv_bits);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint k_off  = sg_k * 8u;
        const uint kd_off = sg_dh * 128u;
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 qa, km;
            simdgroup_load(qa, &sQ[0][kd_off + kk], STR);
            simdgroup_load(km, &sKV[k_off][kd_off + kk], STR, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qa, km, s0);
        }
        *(threadgroup float2*)(&sS[sg_dh][fm][k_off + fn]) =
            float2(s0.thread_elements()[0], s0.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        g4_ld_kv_blk32(&sKV[kr][ch * 32u], kv_v, kv_vsc, kb + kr, (kr < tile_k), ch, 256u,
                       a.kv_cap, a.is_swa, a.n_head_kv, kh, a.kv_bits);

        if (sg == 0u) {
            const bool interior = (a.part_size == 0u) && (kb + 16u <= q_pos_min) && (!a.is_swa || kb >= win_lo_max);
            float2 sv0 = *(threadgroup float2*)(&sS[0][fm][0u + fn]) + *(threadgroup float2*)(&sS[1][fm][0u + fn]);
            float2 sv1 = *(threadgroup float2*)(&sS[0][fm][8u + fn]) + *(threadgroup float2*)(&sS[1][fm][8u + fn]);
            float v0 = sv0.x * kLog2E, v1 = sv0.y * kLog2E;
            float v2 = sv1.x * kLog2E, v3 = sv1.y * kLog2E;
            bool ok0 = true, ok1 = true, ok2 = true, ok3 = true;
            if (!interior) {
                const uint c0 = 0u + fn, c1 = 1u + fn, c2 = 8u + fn, c3 = 9u + fn;
                ok0 = valid_q && (c0 < tile_k) && (kb + c0 <= q_hi) && (kb + c0 >= my_win_lo);
                ok1 = valid_q && (c1 < tile_k) && (kb + c1 <= q_hi) && (kb + c1 >= my_win_lo);
                ok2 = valid_q && (c2 < tile_k) && (kb + c2 <= q_hi) && (kb + c2 >= my_win_lo);
                ok3 = valid_q && (c3 < tile_k) && (kb + c3 <= q_hi) && (kb + c3 >= my_win_lo);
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
            *(threadgroup half2*)(&sP[fm][0u + fn]) = half2(p0, p1);
            *(threadgroup half2*)(&sP[fm][8u + fn]) = half2(p2, p3);
            if (fn == 0u) { sA[fm] = al; sL[fm] = l_r; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float al = sA[fm];
        if (simd_any(al != 1.0f)) {
#define G4_ATTN_SC(O) \
    O.thread_elements()[0] = (al == 0.0f) ? 0.0f : (O.thread_elements()[0] * al); \
    O.thread_elements()[1] = (al == 0.0f) ? 0.0f : (O.thread_elements()[1] * al);
            G4_ATTN_SC(O0); G4_ATTN_SC(O1); G4_ATTN_SC(O2); G4_ATTN_SC(O3);
            G4_ATTN_SC(O4); G4_ATTN_SC(O5); G4_ATTN_SC(O6); G4_ATTN_SC(O7);
#undef G4_ATTN_SC
        }
        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_half8x8 pm, vm;
            simdgroup_load(pm, &sP[0][kk], 20u);
            simdgroup_load(vm, &sKV[kk][d_off +  0u], STR); simdgroup_multiply_accumulate(O0, pm, vm, O0);
            simdgroup_load(vm, &sKV[kk][d_off +  8u], STR); simdgroup_multiply_accumulate(O1, pm, vm, O1);
            simdgroup_load(vm, &sKV[kk][d_off + 16u], STR); simdgroup_multiply_accumulate(O2, pm, vm, O2);
            simdgroup_load(vm, &sKV[kk][d_off + 24u], STR); simdgroup_multiply_accumulate(O3, pm, vm, O3);
            simdgroup_load(vm, &sKV[kk][d_off + 32u], STR); simdgroup_multiply_accumulate(O4, pm, vm, O4);
            simdgroup_load(vm, &sKV[kk][d_off + 40u], STR); simdgroup_multiply_accumulate(O5, pm, vm, O5);
            simdgroup_load(vm, &sKV[kk][d_off + 48u], STR); simdgroup_multiply_accumulate(O6, pm, vm, O6);
            simdgroup_load(vm, &sKV[kk][d_off + 56u], STR); simdgroup_multiply_accumulate(O7, pm, vm, O7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        const float lv = sL[fm];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        device float* dst = attn_y + (ulong(my_t) * a.n_head + qh) * 256ul + d_off;
#define G4_ATTN_ST(idx, O) \
    *(device float2*)(dst + 8u * (idx) + fn) = float2(O.thread_elements()[0], O.thread_elements()[1]) * inv_l;
        G4_ATTN_ST(0, O0); G4_ATTN_ST(1, O1); G4_ATTN_ST(2, O2); G4_ATTN_ST(3, O3);
        G4_ATTN_ST(4, O4); G4_ATTN_ST(5, O5); G4_ATTN_ST(6, O6); G4_ATTN_ST(7, O7);
#undef G4_ATTN_ST
    }
}

// Full / hd=512 Hardware MMA FlashAttention Prefill (sQ-cached, 1x2 QK^T, 16-reg FP32 O, causal reverse-tile):
//   BQ = 8, BK = 16, 256 threads = 8 SGs (d_off = sg*64 -> ONLY 8 O matrices = 16 regs!), 1.98x faster!
//   Grid: ((n_tok + 7) / 8, n_head, 1), Threads: (256, 1, 1)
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
    const uint n_tiles = (a.n_tok + 7u) >> 3;
    if (tg.x >= n_tiles || tg.y >= a.n_head) return;
    const uint t0 = (n_tiles - 1u - tg.x) * 8u;
    const uint qh = tg.y;

    constexpr uint STR = 520u;
    constexpr float kLog2E = 1.4426950408889634f;
    threadgroup half  sQ[8][STR];    //  8.32 KB (Q loaded ONCE!)
    threadgroup half  sKV[16][STR];  // 16.64 KB
    threadgroup float sS[8][8][20];  //  5.12 KB
    threadgroup half  sP[8][20];     //  0.32 KB
    threadgroup float sA[8];         //  32 B
    threadgroup float sL[8];         //  32 B -> Total 30.46 KB

    const uint gqa = a.n_head / a.n_head_kv;
    const uint kh  = qh / gqa;
    {
        const uint qr = uint(tid) >> 5;  // 0..7
        const uint qc = uint(tid) & 31u; // 0..31 (16 halfs = 2 uint4s/thr)
        device const uint4* qp = (device const uint4*)(q_h + (ulong(qh) * a.q_stride_pf + t0 + qr) * 512ul + qc * 16u);
        threadgroup uint4* dq = (threadgroup uint4*)(&sQ[qr][qc * 16u]);
        dq[0] = qp[0];
        dq[1] = qp[1];
    }

    const uint d_off = uint(sg) * 64u;
    const uint qid   = uint(lane) >> 2;
    const uint fm    = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    const uint my_t  = t0 + fm;
    const bool valid_q = (my_t < a.n_tok);
    const uint q_pos = a.pos0 + my_t;
    const uint q_hi  = (a.part_size != 0u) ? (a.pos0 + a.n_tok - 1u) : q_pos;
    const uint my_win_lo = (a.is_swa && q_pos >= a.sliding_window) ? (q_pos + 1u - a.sliding_window) : 0u;

    const uint t_last = min(t0 + 7u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + t0;
    const uint q_pos_max = a.pos0 + t_last;
    const uint kv_lo = (a.is_swa && q_pos_min >= a.sliding_window) ? (q_pos_min + 1u - a.sliding_window) : 0u;
    const uint kv_hi = (a.part_size != 0u) ? (a.pos0 + a.n_tok) : (q_pos_max + 1u);
    const uint win_lo_max = (a.is_swa && q_pos_max >= a.sliding_window) ? (q_pos_max + 1u - a.sliding_window) : 0u;

    simdgroup_float8x8 O0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 O1 = O0, O2 = O0, O3 = O0, O4 = O0, O5 = O0, O6 = O0, O7 = O0;
    float m_r = -INFINITY;
    float l_r = 0.0f;
    if (tid < 8u) sL[tid] = 0.0f;

    const uint kr = uint(tid) >> 4;  // 0..15
    const uint ch = uint(tid) & 15u; // 0..15 (32 elems)

    for (uint kb = kv_lo; kb < kv_hi; kb += 16u) {
        const uint tile_k = min(16u, kv_hi - kb);
        g4_ld_kv_blk32(&sKV[kr][ch * 32u], kv_k, kv_ksc, kb + kr, (kr < tile_k), ch, 512u,
                       a.kv_cap, a.is_swa, a.n_head_kv, kh, a.kv_bits);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = s0;
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 qa, k0, k1;
            simdgroup_load(qa, &sQ[0][d_off + kk], STR);
            simdgroup_load(k0, &sKV[0][d_off + kk], STR, ulong2(0, 0), true);
            simdgroup_load(k1, &sKV[8][d_off + kk], STR, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qa, k0, s0);
            simdgroup_multiply_accumulate(s1, qa, k1, s1);
        }
        *(threadgroup float2*)(&sS[sg][fm][0u + fn]) = float2(s0.thread_elements()[0], s0.thread_elements()[1]);
        *(threadgroup float2*)(&sS[sg][fm][8u + fn]) = float2(s1.thread_elements()[0], s1.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        g4_ld_kv_blk32(&sKV[kr][ch * 32u], kv_v, kv_vsc, kb + kr, (kr < tile_k), ch, 512u,
                       a.kv_cap, a.is_swa, a.n_head_kv, kh, a.kv_bits);

        if (sg == 0u) {
            const bool interior = (a.part_size == 0u) && (kb + 16u <= q_pos_min) && (!a.is_swa || kb >= win_lo_max);
            float2 sv0 = float2(0.0f), sv1 = float2(0.0f);
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                sv0 += *(threadgroup float2*)(&sS[s][fm][0u + fn]);
                sv1 += *(threadgroup float2*)(&sS[s][fm][8u + fn]);
            }
            float v0 = sv0.x * kLog2E, v1 = sv0.y * kLog2E;
            float v2 = sv1.x * kLog2E, v3 = sv1.y * kLog2E;
            bool ok0 = true, ok1 = true, ok2 = true, ok3 = true;
            if (!interior) {
                const uint c0 = 0u + fn, c1 = 1u + fn, c2 = 8u + fn, c3 = 9u + fn;
                ok0 = valid_q && (c0 < tile_k) && (kb + c0 <= q_hi) && (kb + c0 >= my_win_lo);
                ok1 = valid_q && (c1 < tile_k) && (kb + c1 <= q_hi) && (kb + c1 >= my_win_lo);
                ok2 = valid_q && (c2 < tile_k) && (kb + c2 <= q_hi) && (kb + c2 >= my_win_lo);
                ok3 = valid_q && (c3 < tile_k) && (kb + c3 <= q_hi) && (kb + c3 >= my_win_lo);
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
            *(threadgroup half2*)(&sP[fm][0u + fn]) = half2(p0, p1);
            *(threadgroup half2*)(&sP[fm][8u + fn]) = half2(p2, p3);
            if (fn == 0u) { sA[fm] = al; sL[fm] = l_r; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float al = sA[fm];
        if (simd_any(al != 1.0f)) {
#define G4_ATTN_SC(O) \
    O.thread_elements()[0] = (al == 0.0f) ? 0.0f : (O.thread_elements()[0] * al); \
    O.thread_elements()[1] = (al == 0.0f) ? 0.0f : (O.thread_elements()[1] * al);
            G4_ATTN_SC(O0); G4_ATTN_SC(O1); G4_ATTN_SC(O2); G4_ATTN_SC(O3);
            G4_ATTN_SC(O4); G4_ATTN_SC(O5); G4_ATTN_SC(O6); G4_ATTN_SC(O7);
#undef G4_ATTN_SC
        }
        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_half8x8 pm, vm;
            simdgroup_load(pm, &sP[0][kk], 20u);
            simdgroup_load(vm, &sKV[kk][d_off +  0u], STR); simdgroup_multiply_accumulate(O0, pm, vm, O0);
            simdgroup_load(vm, &sKV[kk][d_off +  8u], STR); simdgroup_multiply_accumulate(O1, pm, vm, O1);
            simdgroup_load(vm, &sKV[kk][d_off + 16u], STR); simdgroup_multiply_accumulate(O2, pm, vm, O2);
            simdgroup_load(vm, &sKV[kk][d_off + 24u], STR); simdgroup_multiply_accumulate(O3, pm, vm, O3);
            simdgroup_load(vm, &sKV[kk][d_off + 32u], STR); simdgroup_multiply_accumulate(O4, pm, vm, O4);
            simdgroup_load(vm, &sKV[kk][d_off + 40u], STR); simdgroup_multiply_accumulate(O5, pm, vm, O5);
            simdgroup_load(vm, &sKV[kk][d_off + 48u], STR); simdgroup_multiply_accumulate(O6, pm, vm, O6);
            simdgroup_load(vm, &sKV[kk][d_off + 56u], STR); simdgroup_multiply_accumulate(O7, pm, vm, O7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        const float lv = sL[fm];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        device float* dst = attn_y + (ulong(my_t) * a.n_head + qh) * 512ul + d_off;
#define G4_ATTN_ST(idx, O) \
    *(device float2*)(dst + 8u * (idx) + fn) = float2(O.thread_elements()[0], O.thread_elements()[1]) * inv_l;
        G4_ATTN_ST(0, O0); G4_ATTN_ST(1, O1); G4_ATTN_ST(2, O2); G4_ATTN_ST(3, O3);
        G4_ATTN_ST(4, O4); G4_ATTN_ST(5, O5); G4_ATTN_ST(6, O6); G4_ATTN_ST(7, O7);
#undef G4_ATTN_ST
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
    const uint q_hi  = (a.part_size != 0u) ? (a.pos0 + a.n_tok - 1u) : q_pos;

    const uint t_last = min(t0 + 7u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + t0;
    const uint q_pos_max = a.pos0 + t_last;
    const uint kv_lo = (a.is_swa && q_pos_min >= a.sliding_window) ? (q_pos_min + 1u - a.sliding_window) : 0u;
    const uint kv_hi = (a.part_size != 0u) ? (a.pos0 + a.n_tok) : (q_pos_max + 1u);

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
                if (kp > q_hi || kp < my_win_lo) continue;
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

kernel void g4_geglu_f16(device const half* gate [[buffer(0)]],
                         device const half* up   [[buffer(1)]],
                         device half* out        [[buffer(2)]],
                         constant uint& n_elems  [[buffer(3)]],
                         uint gid                [[thread_position_in_grid]]) {
    if (gid >= n_elems) return;
    const float v = g4_gelu_tanh(float(gate[gid])) * float(up[gid]);
    out[gid] = half(clamp(v, -65500.0f, 65500.0f));
}

kernel void g4_swiglu(device const float* gate [[buffer(0)]],
                      device const float* up   [[buffer(1)]],
                      device float* out        [[buffer(2)]],
                      constant uint& n_elems   [[buffer(3)]],
                      uint gid                 [[thread_position_in_grid]]) {
    if (gid >= n_elems) return;
    const float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void g4_add_inplace(device float* dst        [[buffer(0)]],
                           device const float* src  [[buffer(1)]],
                           constant uint& n_elems   [[buffer(2)]],
                           uint gid                 [[thread_position_in_grid]]) {
    if (gid >= n_elems) return;
    dst[gid] += src[gid];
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

// Generic single-unit streaming dot helpers for F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K
template <int F> struct G4Fmt;
template <> struct G4Fmt<G4_F32>  { enum { QK = 16,  BB = 64,  UNIT = 16 }; };
template <> struct G4Fmt<G4_F16>  { enum { QK = 16,  BB = 32,  UNIT = 16 }; };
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
    device const packed_float4* p = (device const packed_float4*)(row + ulong(u) * 64ul);
    device const float4* xp = (device const float4*)(x + k0);
    return dot(float4(p[0]), xp[0]) + dot(float4(p[1]), xp[1]) + dot(float4(p[2]), xp[2]) + dot(float4(p[3]), xp[3]);
}

template <> inline float g4_dot_unit<G4_F16>(device const uchar* row, int u, device const float* x, uint k0) {
    device const packed_half4* p = (device const packed_half4*)(row + ulong(u) * 32ul);
    device const float4* xp = (device const float4*)(x + k0);
    return dot(float4(half4(p[0])), xp[0]) + dot(float4(half4(p[1])), xp[1]) +
           dot(float4(half4(p[2])), xp[2]) + dot(float4(half4(p[3])), xp[3]);
}

template <> inline float g4_dot_unit<G4_BF16>(device const uchar* row, int u, device const float* x, uint k0) {
    device const packed_ushort4* p = (device const packed_ushort4*)(row + ulong(u) * 32ul);
    device const float4* xp = (device const float4*)(x + k0);
    float a = dot(as_type<float4>(uint4(ushort4(p[0])) << 16), xp[0]);
    a += dot(as_type<float4>(uint4(ushort4(p[1])) << 16), xp[1]);
    a += dot(as_type<float4>(uint4(ushort4(p[2])) << 16), xp[2]);
    a += dot(as_type<float4>(uint4(ushort4(p[3])) << 16), xp[3]);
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
    device const ushort* ql = (device const ushort*)(b + (sb >> 2) * 64 + ((sb & 1) ? 32 : 0));
    device const ushort* qh = (device const ushort*)(b + 128 + (sb >> 2) * 32);
    device const char*   sc = (device const char*)(b + 192);
    const uint q_sh = (sb & 2) ? 4u : 0u;
    const uint h_sh = uint((sb & 3) * 2);
    const float ds0 = d * float(sc[sb * 2]);
    const float ds1 = d * float(sc[sb * 2 + 1]);
    device const float4* xp = (device const float4*)(x + k0);
    float acc = 0.0f;
    #pragma unroll
    for (int half16 = 0; half16 < 2; ++half16) {
        const ushort4 l0 = ushort4(*(device const packed_ushort4*)(ql + 8 * half16));
        const ushort4 l1 = ushort4(*(device const packed_ushort4*)(ql + 8 * half16 + 4));
        const ushort4 h0 = ushort4(*(device const packed_ushort4*)(qh + 8 * half16));
        const ushort4 h1 = ushort4(*(device const packed_ushort4*)(qh + 8 * half16 + 4));
        const uint lv[4] = {
            uint(l0.x) | (uint(l0.y) << 16), uint(l0.z) | (uint(l0.w) << 16),
            uint(l1.x) | (uint(l1.y) << 16), uint(l1.z) | (uint(l1.w) << 16)
        };
        const uint hv[4] = {
            uint(h0.x) | (uint(h0.y) << 16), uint(h0.z) | (uint(h0.w) << 16),
            uint(h1.x) | (uint(h1.y) << 16), uint(h1.z) | (uint(h1.w) << 16)
        };
        float uq = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = xp[4 * half16 + j];
            const uint qlo = (lv[j] >> q_sh) & 0x0F0F0F0Fu;
            const uint qhi = ((hv[j] >> h_sh) & 0x03030303u) << 4;
            uq += dot(float4(as_type<uchar4>(qlo | qhi)), xv);
            sx += (xv.x + xv.y) + (xv.z + xv.w);
        }
        acc = fma((half16 == 0) ? ds0 : ds1, fma(-32.0f, sx, uq), acc);
    }
    return acc;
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
    uint flags; // bit 0: 0 = GeGLU-tanh, 1 = SiLU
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
            const uint is_silu = a.flags & 1u;
            out[r0] = g4_gate_act(ag0, is_silu) * au0;
            if (v1) out[r1] = g4_gate_act(ag1, is_silu) * au1;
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
        if (rl == 0u) out[row] = g4_gate_act(ag, a.flags & 1u) * au;
        return;
    }

    // Generic formats (Q5_K, Q6_K, Q4_K, Q4_0, BF16, F16, F32): 16 rows/TG (2 rows/SG, LPR=16)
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
    if (rl == 0u) out[row] = g4_gate_act(ag, a.flags & 1u) * au;
}

#define G4_FFN_GU1_INST(NAME, F) \
    template [[host_name("g4_ffn_gu1_" #NAME)]] kernel decltype(g4_ffn_gu1_t<F>) g4_ffn_gu1_t<F>;

G4_FFN_GU1_INST(q8_0, G4_Q8_0)
G4_FFN_GU1_INST(q6_k, G4_Q6_K)
G4_FFN_GU1_INST(q5_k, G4_Q5_K)
G4_FFN_GU1_INST(q4_k, G4_Q4_K)
G4_FFN_GU1_INST(q4_0, G4_Q4_0)
G4_FFN_GU1_INST(bf16, G4_BF16)
G4_FFN_GU1_INST(f16,  G4_F16)
G4_FFN_GU1_INST(f32,  G4_F32)

// =================================================================================================
// 6. Gemma 4 MoE Router + Deduplicated Plan + Fused Gate/Up (GEGLU) & Down
// =================================================================================================
// Plan layout in buf_moe_plan_ (uint32):
//   [0]     n_active
//   [1..3]  indirect GU grid (gx_gu, n_active, 1)
//   [4..6]  indirect DN grid (gx_dn, n_active, 1)
//   [8..]   exp_id[n_active]            (at P_EID = 8, up to 8192 work items)
//   [P_OFF] exp_off[n_active]           (at P_OFF = 8200)
//   [P_CNT] exp_cnt[n_active]           (at P_CNT = 16392)
//   [P_TOK] pair_tok[max_pairs]         (at P_TOK = 24584)
//   [P_SLT] pair_slt[max_pairs]         (at P_SLT = 57352)
//   where max_pairs = 32768 (supports up to n_tok=4096 * topk=8 or n_tok=2048 * topk=16!)
#define G4_P_NACT 0u
#define G4_P_IGU  1u
#define G4_P_IDN  4u
#define G4_P_EID  8u
#define G4_P_OFF  8200u
#define G4_P_CNT  16392u
#define G4_P_TOK  24584u
#define G4_P_SLT  57352u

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
    const uint NE = a.n_expert; // <= 512
    const uint K  = a.topk;     // <= 16

    threadgroup float sm_v[9];
    threadgroup int   sm_i[8];

    device const float* lt = logits + ulong(t) * NE;
    const float v0 = (tid < NE) ? lt[tid] : -INFINITY;
    const float v1 = (uint(tid) + 256u < NE) ? lt[uint(tid) + 256u] : -INFINITY;

    // 1. Parallel softmax across 256 threads (supports up to 512 experts, 2 elems/thread!)
    float mx = simd_max(max(v0, v1));
    if (lane == 0) sm_v[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float m = (lane < 8) ? sm_v[lane] : -INFINITY;
        m = simd_max(m);
        if (lane == 0) sm_v[8] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float maxv = sm_v[8];

    const float ex0 = (tid < NE) ? exp(v0 - maxv) : 0.0f;
    const float ex1 = (uint(tid) + 256u < NE) ? exp(v1 - maxv) : 0.0f;
    float es = simd_sum(ex0 + ex1);
    if (lane == 0) sm_v[sg] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = (lane < 8) ? sm_v[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) sm_v[8] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p0 = (tid < NE) ? (ex0 * sm_v[8]) : -2.0f;
    float p1 = (uint(tid) + 256u < NE) ? (ex1 * sm_v[8]) : -2.0f;
    threadgroup int   sel_e[16];
    threadgroup float sel_w[16];

    // 2. Parallel Top-K selection: K warp+8-SG argmax passes (supports up to 512 experts!)
    for (uint k = 0u; k < K; ++k) {
        float bv = p0;
        int bi = int(tid);
        if (p1 > bv) { bv = p1; bi = int(tid) + 256; }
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
        if (int(tid) == sel_e[k]) p0 = -2.0f;
        if (int(tid) + 256 == sel_e[k]) p1 = -2.0f;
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

// Parallel Deduplicated Plan Builder for n_tok >= 2 (Grid: (1, 1, 1), Threads: (256, 1, 1), supports NE <= 512)
kernel void g4_moe_plan_build(device const int* rt_ids [[buffer(0)]],
                              device uint* plan        [[buffer(1)]],
                              constant G4MoeArgs& a    [[buffer(2)]],
                              ushort sg                [[simdgroup_index_in_threadgroup]],
                              ushort lane              [[thread_index_in_simdgroup]],
                              ushort tid               [[thread_index_in_threadgroup]]) {
    const uint NE = a.n_expert; // <= 512
    const uint K  = a.topk;
    const uint total_pairs = a.n_tok * K;

    threadgroup atomic_uint cnt[512];
    threadgroup atomic_uint cur[512];
    threadgroup uint off_e[512];
    threadgroup uint act_tot[2];
    threadgroup uint off_tot[2];
    threadgroup uint sg_sum_cnt[8];
    threadgroup uint sg_sum_act[8];

    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cur[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cnt[uint(tid) + 256u], 0u, memory_order_relaxed);
    atomic_store_explicit(&cur[uint(tid) + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Parallel histogram across all 256 threads
    for (uint i = tid; i < total_pairs; i += 256u) {
        const uint e = uint(rt_ids[i]);
        atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Parallel exclusive prefix sums for off_e and tile-split work-item index (1 or 2 halves for NE <= 512)
    const uint tm = a.tile_m & 0xFFFFu;
    const uint n_halves = (NE > 256u) ? 2u : 1u;
    if (tid == 0) { act_tot[0] = 0u; off_tot[0] = 0u; act_tot[1] = 0u; off_tot[1] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint half_i = 0u; half_i < n_halves; ++half_i) {
        const uint e = half_i * 256u + uint(tid);
        const uint c  = (e < NE) ? atomic_load_explicit(&cnt[e], memory_order_relaxed) : 0u;
        const uint nt = (c == 0u) ? 0u : ((tm > 0u) ? ((c + tm - 1u) / tm) : 1u);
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
            if (lane == 7) {
                off_tot[half_i] = sc_ex + sc;
                act_tot[half_i] = sf_ex + sf;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint base_off = (half_i > 0u) ? off_tot[0] : 0u;
        const uint base_act = (half_i > 0u) ? act_tot[0] : 0u;
        const uint my_off = base_off + c_ex + sg_sum_cnt[sg];
        const uint my_act = base_act + f_ex + sg_sum_act[sg];
        off_e[e] = my_off;
        if (nt > 0u) {
            const uint step = (tm > 0u) ? tm : c;
            for (uint k = 0u; k < nt; ++k) {
                const uint lo = k * step;
                plan[G4_P_EID + my_act + k] = e;
                plan[G4_P_OFF + my_act + k] = my_off + lo;
                plan[G4_P_CNT + my_act + k] = min(step, c - lo);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        const uint n_act = act_tot[0] + act_tot[1];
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

// Combine routed MoE expert outputs (weighted by rt_wts) + sigmoid(sh_sg) * sh_y -> bo
kernel void g4_moe_combine_shexp(device const float* moe_ye [[buffer(0)]],
                                 device const float* rt_wts [[buffer(1)]],
                                 device const float* sh_y   [[buffer(2)]],
                                 device const float* sh_sg  [[buffer(3)]],
                                 device float* bo           [[buffer(4)]],
                                 constant G4MoeArgs& a      [[buffer(5)]],
                                 uint gid                   [[thread_position_in_grid]]) {
    const uint total = a.n_tok * a.n_embd;
    if (gid >= total) return;
    const uint t = gid / a.n_embd;
    const uint k = gid - t * a.n_embd;
    float s = 0.0f;
    const uint base = t * a.topk;
    for (uint j = 0u; j < a.topk; ++j) {
        s = fma(rt_wts[base + j], moe_ye[ulong(base + j) * a.n_embd + k], s);
    }
    const float gs = 1.0f / (1.0f + exp(-sh_sg[t]));
    bo[gid] = fma(gs, sh_y[gid], s);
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
            const uint is_silu = (a.tile_m >> 16) & 1u;
            dst[r0] = g4_gate_act(ag0, is_silu) * au0;
            if (v1) dst[r1] = g4_gate_act(ag1, is_silu) * au1;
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
    if (rl == 0u) dst[row] = g4_gate_act(ag, (a.tile_m >> 16) & 1u) * au;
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
                    const uint is_silu = (a.tile_m >> 16) & 1u;
                    device float* dst = moe_h + (ulong(toks[i]) * a.topk + slts[i]) * a.n_ff_exp;
                    dst[r0] = g4_gate_act(sg0, is_silu) * su0;
                    if (v1) dst[r1] = g4_gate_act(sg1, is_silu) * su1;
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
        if (rl == 0u) moe_h[(ulong(tok) * a.topk + slt) * a.n_ff_exp + row] = g4_gate_act(ag, (a.tile_m >> 16) & 1u) * au;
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
G4_MOE_INST(f16,  G4_F16)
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

// =================================================================================================
// 9. Apple7 Hardware simdgroup_half8x8 Fused On-The-Fly Prefill GEMM & Grouped MoE Prefill
//    - STR = 40 padded TGSRAM (ZERO 16-way bank conflicts!)
//    - Register-overlapped W dequant + X load (single barrier per read/write phase)
//    - 100% pure Metal 3.2 (zero Metal 4 MPP manual-loop overhead -> 1.5x-4.0x faster!)
// =================================================================================================
static inline void g4_scale_min_k4(int j, device const uchar* sc, thread uint& d, thread uint& m) {
    if (j < 4) {
        d = uint(sc[j] & 63u);
        m = uint(sc[j + 4] & 63u);
    } else {
        d = uint((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        m = uint((sc[j + 4] >> 4)    | ((sc[j] >> 6) << 4));
    }
}

template <int F> struct G4Dec16;

template <> struct G4Dec16<G4_F32> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4]) {
        device const packed_float4* p = (device const packed_float4*)(row + ulong(u16) * 64ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = half4(float4(p[j]));
    }
};

template <> struct G4Dec16<G4_F16> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4]) {
        device const packed_half4* p = (device const packed_half4*)(row + ulong(u16) * 32ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = half4(p[j]);
    }
};

template <> struct G4Dec16<G4_BF16> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4]) {
        device const packed_ushort4* p = (device const packed_ushort4*)(row + ulong(u16) * 32ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = half4(as_type<float4>(uint4(ushort4(p[j])) << 16));
    }
};

template <> struct G4Dec16<G4_Q8_0> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4]) {
        device const uchar* b = row + ulong(u16 >> 1) * 34ul;
        const half d = *(device const half*)b;
        device const ushort* p = (device const ushort*)(b + 2u + 16u * (u16 & 1u));
        const ushort4 v0 = ushort4(*(device const packed_ushort4*)p);
        const ushort4 v1 = ushort4(*(device const packed_ushort4*)(p + 4u));
        out[0] = half4(as_type<char4>(uint(v0.x) | (uint(v0.y) << 16))) * d;
        out[1] = half4(as_type<char4>(uint(v0.z) | (uint(v0.w) << 16))) * d;
        out[2] = half4(as_type<char4>(uint(v1.x) | (uint(v1.y) << 16))) * d;
        out[3] = half4(as_type<char4>(uint(v1.z) | (uint(v1.w) << 16))) * d;
    }
};

template <> struct G4Dec16<G4_Q4_0> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4]) {
        device const uchar* b = row + ulong(u16 >> 1) * 18ul;
        const half d = *(device const half*)b;
        const uint sh = (u16 & 1u) ? 4u : 0u;
        device const ushort* p = (device const ushort*)(b + 2u);
        const ushort4 v0 = ushort4(*(device const packed_ushort4*)p);
        const ushort4 v1 = ushort4(*(device const packed_ushort4*)(p + 4u));
        const uint ws[4] = {
            uint(v0.x) | (uint(v0.y) << 16), uint(v0.z) | (uint(v0.w) << 16),
            uint(v1.x) | (uint(v1.y) << 16), uint(v1.z) | (uint(v1.w) << 16)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = (half4(as_type<uchar4>((ws[j] >> sh) & 0x0F0F0F0Fu)) - 8.0h) * d;
        }
    }
};

template <> struct G4Dec16<G4_Q4_K> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4]) {
        device const uchar* b = row + ulong(u16 >> 4) * 144ul;
        const uint ui = (u16 >> 1) & 7u;
        const uint half16 = u16 & 1u;
        const uint c = ui >> 1, hi = ui & 1u;
        uint su, mu;
        g4_scale_min_k4(int(ui), b + 4, su, mu);
        const half ds = half(g4_rd_f16(b) * float(su));
        const half ms = half(-g4_rd_f16(b + 2) * float(mu));
        const uint4 q = *(device const uint4*)(b + 16u + 32u * c + 16u * half16);
        const uint qv[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uchar4 qb = as_type<uchar4>(hi ? ((qv[j] >> 4) & 0x0F0F0F0Fu) : (qv[j] & 0x0F0F0F0Fu));
            out[j] = fma(half4(qb), ds, ms);
        }
    }
};

template <> struct G4Dec16<G4_Q5_K> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4]) {
        device const uchar* b = row + ulong(u16 >> 4) * 176ul;
        const uint ui = (u16 >> 1) & 7u;
        const uint half16 = u16 & 1u;
        const uint c = ui >> 1, hi = ui & 1u;
        uint su, mu;
        g4_scale_min_k4(int(ui), b + 4, su, mu);
        const half ds = half(g4_rd_f16(b) * float(su));
        const half ms = half(-g4_rd_f16(b + 2) * float(mu));
        const uint4 hq = *(device const uint4*)(b + 16u + 16u * half16);
        const uint4 lq = *(device const uint4*)(b + 48u + 32u * c + 16u * half16);
        const uint lv[4] = {lq.x, lq.y, lq.z, lq.w};
        const uint hv[4] = {hq.x, hq.y, hq.z, hq.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint qlo = hi ? ((lv[j] >> 4) & 0x0F0F0F0Fu) : (lv[j] & 0x0F0F0F0Fu);
            const uint qhi = ((hv[j] >> ui) & 0x01010101u) << 4;
            out[j] = fma(half4(as_type<uchar4>(qlo | qhi)), ds, ms);
        }
    }
};

template <> struct G4Dec16<G4_Q6_K> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4]) {
        device const uchar* b = row + ulong(u16 >> 4) * 210ul;
        const uint ui = (u16 >> 1) & 7u;
        const uint half16 = u16 & 1u;
        const uint h = ui >> 2, qid = ui & 3u;
        device const ushort* ql = (device const ushort*)(b + 64u * h + ((qid & 1u) ? 32u : 0u) + 16u * half16);
        device const ushort* qh = (device const ushort*)(b + 128u + 32u * h + 16u * half16);
        device const char*   sc = (device const char*)(b + 192u + 8u * h);
        const half ds = half(g4_rd_f16(b + 208) * float(sc[2u * qid + half16]));
        const uint ql_shr = (qid >= 2u) ? 4u : 0u;
        const uint qh_shr = 2u * qid;
        const ushort4 l0 = ushort4(*(device const packed_ushort4*)ql);
        const ushort4 l1 = ushort4(*(device const packed_ushort4*)(ql + 4u));
        const ushort4 h0 = ushort4(*(device const packed_ushort4*)qh);
        const ushort4 h1 = ushort4(*(device const packed_ushort4*)(qh + 4u));
        const uint lv[4] = {
            uint(l0.x) | (uint(l0.y) << 16), uint(l0.z) | (uint(l0.w) << 16),
            uint(l1.x) | (uint(l1.y) << 16), uint(l1.z) | (uint(l1.w) << 16)
        };
        const uint hv[4] = {
            uint(h0.x) | (uint(h0.y) << 16), uint(h0.z) | (uint(h0.w) << 16),
            uint(h1.x) | (uint(h1.y) << 16), uint(h1.z) | (uint(h1.w) << 16)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint qlo = (lv[j] >> ql_shr) & 0x0F0F0F0Fu;
            const uint qhi = ((hv[j] >> qh_shr) & 0x03030303u) << 4;
            out[j] = (half4(as_type<uchar4>(qlo | qhi)) - 32.0h) * ds;
        }
    }
};

// -------------------------------------------------------------------------------------------------
// 9A. Fused On-The-Fly Dense Prefill GEMM (ntok <= 64, ZERO intermediate FP16 Wh RAM traffic!)
//     - 2SG variant (BN=32, 64 thr): 0 idle threads, 2x grid concurrency on N <= 4096 (4x faster than MPP!)
//     - 4SG variant (BN=64, 128 thr): 0 idle threads, 2x X reuse on wide N > 4096 (1.55x faster than MPP!)
// -------------------------------------------------------------------------------------------------
struct G4SgGemmArgs {
    uint M;
    uint N;
    uint K;
    uint row_bytes;
};

template <int F, int BM>
kernel void g4_sg_gemm_2sg_t(device const uchar* W      [[buffer(0)]],
                             device const half* X       [[buffer(1)]],
                             device float* Y            [[buffer(2)]],
                             constant G4SgGemmArgs& a   [[buffer(3)]],
                             uint2 tg                   [[threadgroup_position_in_grid]],
                             ushort sg                  [[simdgroup_index_in_threadgroup]],
                             ushort lane                [[thread_index_in_simdgroup]],
                             ushort tid                 [[thread_index_in_threadgroup]]) {
    constexpr uint STR = 40u;
    constexpr uint NM  = uint(BM) >> 3;  // 4, 6, or 8 tiles of 8
    constexpr uint NL  = uint(BM) >> 4;  // 2, 3, or 4 uint4 loads/thread

    const uint n0 = tg.x * 32u;
    const uint m0 = tg.y * uint(BM);
    if (n0 >= a.N || m0 >= a.M) return;

    threadgroup half sX[BM][STR];
    threadgroup union {
        half  w[32][STR];
        float out[2][64];
    } sh;

    // 64 threads = 32 weight rows x 2 halves (16 elems/thr, 0 idle threads!)
    const uint wr = uint(tid) >> 1;
    const uint wh = uint(tid) & 1u;
    const uint gn = min(n0 + wr, a.N - 1u);
    device const uchar* wp = W + ulong(gn) * a.row_bytes;
    threadgroup half4* dst_w = (threadgroup half4*)(&sh.w[wr][wh * 16u]);

    // 64 threads = 16 rows x 4 quarters (8 halfs = 1 uint4/iter) x NL iters
    const uint xr0 = uint(tid) >> 2;
    const uint xh  = uint(tid) & 3u;
    bool xm_ok[NL];
    ulong x_off[NL];
    #pragma unroll
    for (uint r = 0u; r < NL; ++r) {
        const uint gm = m0 + r * 16u + xr0;
        xm_ok[r] = (gm < a.M);
        x_off[r] = xm_ok[r] ? (ulong(gm) * a.K + xh * 8u) : 0ul;
    }

    simdgroup_float8x8 C[NM][2];
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) {
        C[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup const half* w0 = &sh.w[uint(sg) * 16u][0];
    threadgroup const half* w1 = &sh.w[uint(sg) * 16u + 8u][0];

    for (uint k0 = 0u; k0 < a.K; k0 += 32u) {
        half4 wd[4];
        G4Dec16<F>::decode(wp, (k0 >> 4) + wh, wd);
        uint4 vx[NL];
        #pragma unroll
        for (uint r = 0u; r < NL; ++r) {
            vx[r] = xm_ok[r] ? *(device const uint4*)(X + x_off[r] + k0) : uint4(0u);
        }

        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
        #pragma unroll
        for (uint r = 0u; r < NL; ++r) {
            *(threadgroup uint4*)(&sX[r * 16u + xr0][xh * 8u]) = vx[r];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 B0, B1, A;
            simdgroup_load(B0, w0 + kk, STR, ulong2(0, 0), true);
            simdgroup_load(B1, w1 + kk, STR, ulong2(0, 0), true);
            #pragma unroll
            for (uint m = 0u; m < NM; ++m) {
                simdgroup_load(A, &sX[m * 8u][kk], STR);
                simdgroup_multiply_accumulate(C[m][0], A, B0, C[m][0]);
                simdgroup_multiply_accumulate(C[m][1], A, B1, C[m][1]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) {
        const uint rm = m0 + m * 8u;
        if (rm >= a.M) break;
        #pragma unroll
        for (uint n = 0u; n < 2u; ++n) {
            const uint rn = n0 + uint(sg) * 16u + n * 8u;
            if (rn >= a.N) continue;
            if (rm + 8u <= a.M && rn + 8u <= a.N) {
                simdgroup_store(C[m][n], Y + ulong(rm) * a.N + rn, a.N);
            } else {
                simdgroup_store(C[m][n], &sh.out[sg][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = uint(lane); i < 64u; i += 32u) {
                    const uint r = i >> 3;
                    const uint c = i & 7u;
                    if (rm + r < a.M && rn + c < a.N) {
                        Y[ulong(rm + r) * a.N + rn + c] = sh.out[sg][i];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template <int F, int BM>
kernel void g4_sg_gemm_4sg_t(device const uchar* W      [[buffer(0)]],
                             device const half* X       [[buffer(1)]],
                             device float* Y            [[buffer(2)]],
                             constant G4SgGemmArgs& a   [[buffer(3)]],
                             uint2 tg                   [[threadgroup_position_in_grid]],
                             ushort sg                  [[simdgroup_index_in_threadgroup]],
                             ushort lane                [[thread_index_in_simdgroup]],
                             ushort tid                 [[thread_index_in_threadgroup]]) {
    constexpr uint STR = 40u;
    constexpr uint NM  = uint(BM) >> 3; // 4, 6, or 8 tiles of 8

    const uint n0 = tg.x * 64u;
    const uint m0 = tg.y * uint(BM);
    if (n0 >= a.N || m0 >= a.M) return;

    threadgroup half sX[BM][STR];
    threadgroup union {
        half  w[64][STR];
        float out[4][64];
    } sh;

    // 128 threads = 64 weight rows x 2 halves (16 elems/thr, 0 idle threads!)
    const uint wr = uint(tid) >> 1;
    const uint wh = uint(tid) & 1u;
    const uint gn = min(n0 + wr, a.N - 1u);
    device const uchar* wp = W + ulong(gn) * a.row_bytes;
    threadgroup half4* dst_w = (threadgroup half4*)(&sh.w[wr][wh * 16u]);

    // Activation loader:
    //   BM=64: 64 rows x 2 halves (2 x uint4/thr)
    //   BM=48: 32 rows (all 128 thr) + 16 rows (tid<64)
    //   BM=32: 32 rows x 4 quarters (1 x uint4/thr)
    const uint xr  = (BM == 64) ? (uint(tid) >> 1) : (uint(tid) >> 2);
    const uint xh  = (BM == 64) ? (uint(tid) & 1u) : (uint(tid) & 3u);
    const uint gm0 = m0 + xr;
    const bool xm0_ok = (gm0 < a.M);
    const ulong x0_off = xm0_ok ? (ulong(gm0) * a.K + ((BM == 64) ? (xh * 16u) : (xh * 8u))) : 0ul;
    const uint gm1 = m0 + 32u + xr;
    const bool xm1_ok = (BM == 48) && (tid < 64u) && (gm1 < a.M);
    const ulong x1_off = xm1_ok ? (ulong(gm1) * a.K + xh * 8u) : 0ul;

    simdgroup_float8x8 C[NM][2];
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) {
        C[m][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C[m][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup const half* w0 = &sh.w[uint(sg) * 16u][0];
    threadgroup const half* w1 = &sh.w[uint(sg) * 16u + 8u][0];

    for (uint k0 = 0u; k0 < a.K; k0 += 32u) {
        half4 wd[4];
        G4Dec16<F>::decode(wp, (k0 >> 4) + wh, wd);
        uint4 vx0 = uint4(0u), vx1 = uint4(0u);
        if (BM == 64) {
            if (xm0_ok) {
                device const uint4* xp = (device const uint4*)(X + x0_off + k0);
                vx0 = xp[0];
                vx1 = xp[1];
            }
        } else {
            if (xm0_ok) vx0 = *(device const uint4*)(X + x0_off + k0);
            if (BM == 48 && xm1_ok) vx1 = *(device const uint4*)(X + x1_off + k0);
        }

        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
        if (BM == 64) {
            threadgroup uint4* dx = (threadgroup uint4*)(&sX[xr][xh * 16u]);
            dx[0] = vx0;
            dx[1] = vx1;
        } else {
            *(threadgroup uint4*)(&sX[xr][xh * 8u]) = vx0;
            if (BM == 48 && tid < 64u) {
                *(threadgroup uint4*)(&sX[32u + xr][xh * 8u]) = vx1;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 B0, B1, A;
            simdgroup_load(B0, w0 + kk, STR, ulong2(0, 0), true);
            simdgroup_load(B1, w1 + kk, STR, ulong2(0, 0), true);
            #pragma unroll
            for (uint m = 0u; m < NM; ++m) {
                simdgroup_load(A, &sX[m * 8u][kk], STR);
                simdgroup_multiply_accumulate(C[m][0], A, B0, C[m][0]);
                simdgroup_multiply_accumulate(C[m][1], A, B1, C[m][1]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint m = 0u; m < NM; ++m) {
        const uint rm = m0 + m * 8u;
        if (rm >= a.M) break;
        #pragma unroll
        for (uint n = 0u; n < 2u; ++n) {
            const uint rn = n0 + uint(sg) * 16u + n * 8u;
            if (rn >= a.N) continue;
            if (rm + 8u <= a.M && rn + 8u <= a.N) {
                simdgroup_store(C[m][n], Y + ulong(rm) * a.N + rn, a.N);
            } else {
                simdgroup_store(C[m][n], &sh.out[sg][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = uint(lane); i < 64u; i += 32u) {
                    const uint r = i >> 3;
                    const uint c = i & 7u;
                    if (rm + r < a.M && rn + c < a.N) {
                        Y[ulong(rm + r) * a.N + rn + c] = sh.out[sg][i];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

#define G4_SG_GEMM_INST(NAME, F) \
    template [[host_name("g4_sg_gemm32_2sg_" #NAME)]] kernel decltype(g4_sg_gemm_2sg_t<F, 32>) g4_sg_gemm_2sg_t<F, 32>; \
    template [[host_name("g4_sg_gemm48_2sg_" #NAME)]] kernel decltype(g4_sg_gemm_2sg_t<F, 48>) g4_sg_gemm_2sg_t<F, 48>; \
    template [[host_name("g4_sg_gemm64_2sg_" #NAME)]] kernel decltype(g4_sg_gemm_2sg_t<F, 64>) g4_sg_gemm_2sg_t<F, 64>; \
    template [[host_name("g4_sg_gemm32_4sg_" #NAME)]] kernel decltype(g4_sg_gemm_4sg_t<F, 32>) g4_sg_gemm_4sg_t<F, 32>; \
    template [[host_name("g4_sg_gemm48_4sg_" #NAME)]] kernel decltype(g4_sg_gemm_4sg_t<F, 48>) g4_sg_gemm_4sg_t<F, 48>; \
    template [[host_name("g4_sg_gemm64_4sg_" #NAME)]] kernel decltype(g4_sg_gemm_4sg_t<F, 64>) g4_sg_gemm_4sg_t<F, 64>;

G4_SG_GEMM_INST(q8_0, G4_Q8_0)
G4_SG_GEMM_INST(q6_k, G4_Q6_K)
G4_SG_GEMM_INST(q5_k, G4_Q5_K)
G4_SG_GEMM_INST(q4_k, G4_Q4_K)
G4_SG_GEMM_INST(q4_0, G4_Q4_0)
G4_SG_GEMM_INST(bf16, G4_BF16)
G4_SG_GEMM_INST(f16,  G4_F16)
G4_SG_GEMM_INST(f32,  G4_F32)

// -------------------------------------------------------------------------------------------------
// 9B. Apple7 Hardware simdgroup_half8x8 Grouped MoE Prefill (GU+GEGLU->FP16 & FP16->Down)
//     - BM = 48, 128 thr (4 SGs), STR = 36 + packed ushort s_ts[48] -> 8,160 B <= 8 KB = 4 TGs/core!
//     - 4-tier outer-branched (<=8, <=16, <=32, <=48) with ZERO branches inside k0/kk loops!
//     - Cuts split-expert DRAM weight re-reads by ~25% vs tile_m=32; direct FP16 moe_h handoff!
//     - Requires tile_m = 48 (guarantees 1 <= cnt <= 48 per work item, PF_CHUNK <= 4096, topk <= 16)
// -------------------------------------------------------------------------------------------------
template <int F>
kernel void g4_sg_moe_gu_pf_t(device const uchar* w_gu   [[buffer(0)]],
                              device const half* xh      [[buffer(1)]],
                              device half* moe_h         [[buffer(2)]],
                              device const uint* plan    [[buffer(3)]],
                              constant G4MoeArgs& a      [[buffer(4)]],
                              device const uchar* w_up_s [[buffer(5)]],
                              uint2 tg                   [[threadgroup_position_in_grid]],
                              ushort sg                  [[simdgroup_index_in_threadgroup]],
                              ushort lane                [[thread_index_in_simdgroup]],
                              ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row_base = tg.x * 32u;
    if (row_base >= a.n_ff_exp) return;

    device const uchar* g_base = w_gu + ulong(e) * a.gu_stride + a.gate_off;
    device const uchar* u_base = a.separate_up
        ? (w_up_s + ulong(e) * a.gu_stride)
        : (w_gu + ulong(e) * a.gu_stride + a.up_off);

    constexpr uint STR = 36u;
    threadgroup half sX[48][STR];
    threadgroup union {
        struct { half g[32][STR]; half u[32][STR]; } w;
        struct { float g[4][64];  float u[4][64];  } c;
    } sh;
    threadgroup ushort s_ts[48]; // (tok << 4) | slt -> 96 B; total TGSRAM = 8,160 B (4 TGs/core!)

    const bool is_up = (tid >= 64u);
    const uint wt_id = is_up ? (uint(tid) - 64u) : uint(tid);
    const uint r_loc = wt_id >> 1;
    const uint h_idx = wt_id & 1u;
    const uint gr = min(row_base + r_loc, a.n_ff_exp - 1u);
    device const uchar* wp = (is_up ? u_base : g_base) + ulong(gr) * a.gu_row;
    threadgroup half4* dst_w = (threadgroup half4*)(is_up ? &sh.w.u[r_loc][h_idx * 16u] : &sh.w.g[r_loc][h_idx * 16u]);

    const uint xr   = uint(tid) >> 2;
    const uint xh_q = uint(tid) & 3u;
    const uint rem  = min(48u, cnt);
    if (tid < rem) {
        s_ts[tid] = ushort((plan[G4_P_TOK + off0 + tid] << 4) | plan[G4_P_SLT + off0 + tid]);
    }
    const bool xm0_ok = (xr < rem);
    const bool xm1_ok = (tid < 64u) && (32u + xr < rem);
    const ulong x0_off = xm0_ok ? (ulong(plan[G4_P_TOK + off0 + xr]) * a.n_embd + xh_q * 8u) : 0ul;
    const ulong x1_off = xm1_ok ? (ulong(plan[G4_P_TOK + off0 + 32u + xr]) * a.n_embd + xh_q * 8u) : 0ul;

    threadgroup const half* wg = &sh.w.g[uint(sg) * 8u][0];
    threadgroup const half* wu = &sh.w.u[uint(sg) * 8u][0];
    const uint rn = row_base + uint(sg) * 8u;

    simdgroup_float8x8 Cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cg1 = Cg0, Cg2 = Cg0, Cg3 = Cg0, Cg4 = Cg0, Cg5 = Cg0;
    simdgroup_float8x8 Cu0 = Cg0, Cu1 = Cg0, Cu2 = Cg0, Cu3 = Cg0, Cu4 = Cg0, Cu5 = Cg0;

    if (rem <= 8u) {
        for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
            half4 wd[4];
            G4Dec16<F>::decode(wp, (k0 >> 4) + h_idx, wd);
            const uint4 vx0 = xm0_ok ? *(device const uint4*)(xh + x0_off + k0) : uint4(0u);
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
            if (xr < 8u) {
                threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xh_q * 8u]);
                dx[0] = as_type<half4>(vx0.xy); dx[1] = as_type<half4>(vx0.zw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 Bg, Bu, A;
                simdgroup_load(Bg, wg + kk, STR, ulong2(0, 0), true);
                simdgroup_load(Bu, wu + kk, STR, ulong2(0, 0), true);
                simdgroup_load(A, &sX[0u][kk], STR);
                simdgroup_multiply_accumulate(Cg0, A, Bg, Cg0); simdgroup_multiply_accumulate(Cu0, A, Bu, Cu0);
            }
        }
    } else if (rem <= 16u) {
        for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
            half4 wd[4];
            G4Dec16<F>::decode(wp, (k0 >> 4) + h_idx, wd);
            const uint4 vx0 = xm0_ok ? *(device const uint4*)(xh + x0_off + k0) : uint4(0u);
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
            if (xr < 16u) {
                threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xh_q * 8u]);
                dx[0] = as_type<half4>(vx0.xy); dx[1] = as_type<half4>(vx0.zw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 Bg, Bu, A;
                simdgroup_load(Bg, wg + kk, STR, ulong2(0, 0), true);
                simdgroup_load(Bu, wu + kk, STR, ulong2(0, 0), true);
                simdgroup_load(A, &sX[0u][kk], STR);
                simdgroup_multiply_accumulate(Cg0, A, Bg, Cg0); simdgroup_multiply_accumulate(Cu0, A, Bu, Cu0);
                simdgroup_load(A, &sX[8u][kk], STR);
                simdgroup_multiply_accumulate(Cg1, A, Bg, Cg1); simdgroup_multiply_accumulate(Cu1, A, Bu, Cu1);
            }
        }
    } else if (rem <= 32u) {
        for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
            half4 wd[4];
            G4Dec16<F>::decode(wp, (k0 >> 4) + h_idx, wd);
            const uint4 vx0 = xm0_ok ? *(device const uint4*)(xh + x0_off + k0) : uint4(0u);
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
            threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xh_q * 8u]);
            dx[0] = as_type<half4>(vx0.xy); dx[1] = as_type<half4>(vx0.zw);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 Bg, Bu, A;
                simdgroup_load(Bg, wg + kk, STR, ulong2(0, 0), true);
                simdgroup_load(Bu, wu + kk, STR, ulong2(0, 0), true);
                simdgroup_load(A, &sX[0u][kk], STR);
                simdgroup_multiply_accumulate(Cg0, A, Bg, Cg0); simdgroup_multiply_accumulate(Cu0, A, Bu, Cu0);
                simdgroup_load(A, &sX[8u][kk], STR);
                simdgroup_multiply_accumulate(Cg1, A, Bg, Cg1); simdgroup_multiply_accumulate(Cu1, A, Bu, Cu1);
                simdgroup_load(A, &sX[16u][kk], STR);
                simdgroup_multiply_accumulate(Cg2, A, Bg, Cg2); simdgroup_multiply_accumulate(Cu2, A, Bu, Cu2);
                simdgroup_load(A, &sX[24u][kk], STR);
                simdgroup_multiply_accumulate(Cg3, A, Bg, Cg3); simdgroup_multiply_accumulate(Cu3, A, Bu, Cu3);
            }
        }
    } else {
        for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
            half4 wd[4];
            G4Dec16<F>::decode(wp, (k0 >> 4) + h_idx, wd);
            const uint4 vx0 = xm0_ok ? *(device const uint4*)(xh + x0_off + k0) : uint4(0u);
            const uint4 vx1 = xm1_ok ? *(device const uint4*)(xh + x1_off + k0) : uint4(0u);
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
            {
                threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xh_q * 8u]);
                dx[0] = as_type<half4>(vx0.xy); dx[1] = as_type<half4>(vx0.zw);
            }
            if (tid < 64u) {
                threadgroup half4* dx1 = (threadgroup half4*)(&sX[32u + xr][xh_q * 8u]);
                dx1[0] = as_type<half4>(vx1.xy); dx1[1] = as_type<half4>(vx1.zw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 Bg, Bu, A;
                simdgroup_load(Bg, wg + kk, STR, ulong2(0, 0), true);
                simdgroup_load(Bu, wu + kk, STR, ulong2(0, 0), true);
                simdgroup_load(A, &sX[0u][kk], STR);
                simdgroup_multiply_accumulate(Cg0, A, Bg, Cg0); simdgroup_multiply_accumulate(Cu0, A, Bu, Cu0);
                simdgroup_load(A, &sX[8u][kk], STR);
                simdgroup_multiply_accumulate(Cg1, A, Bg, Cg1); simdgroup_multiply_accumulate(Cu1, A, Bu, Cu1);
                simdgroup_load(A, &sX[16u][kk], STR);
                simdgroup_multiply_accumulate(Cg2, A, Bg, Cg2); simdgroup_multiply_accumulate(Cu2, A, Bu, Cu2);
                simdgroup_load(A, &sX[24u][kk], STR);
                simdgroup_multiply_accumulate(Cg3, A, Bg, Cg3); simdgroup_multiply_accumulate(Cu3, A, Bu, Cu3);
                simdgroup_load(A, &sX[32u][kk], STR);
                simdgroup_multiply_accumulate(Cg4, A, Bg, Cg4); simdgroup_multiply_accumulate(Cu4, A, Bu, Cu4);
                simdgroup_load(A, &sX[40u][kk], STR);
                simdgroup_multiply_accumulate(Cg5, A, Bg, Cg5); simdgroup_multiply_accumulate(Cu5, A, Bu, Cu5);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
#define G4_SG_GU_FLUSH(gM, uM, mb) do { \
    if ((mb) < rem && rn < a.n_ff_exp) { \
        simdgroup_store(gM, &sh.c.g[sg][0], 8u); \
        simdgroup_store(uM, &sh.c.u[sg][0], 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (rn + 8u <= a.n_ff_exp) { \
            if (lane < 16u) { \
                const uint r  = uint(lane) >> 1; \
                const uint c  = (uint(lane) & 1u) * 4u; \
                const uint lt = (mb) + r; \
                if (lt < rem) { \
                    const uint ts = uint(s_ts[lt]); \
                    const uint base = r * 8u + c; \
                    const float4 gv = *(threadgroup const float4*)(&sh.c.g[sg][base]); \
                    const float4 uv = *(threadgroup const float4*)(&sh.c.u[sg][base]); \
                    const uint is_silu = (a.tile_m >> 16) & 1u; \
                    const float4 ov = float4( \
                        g4_gate_act(gv.x, is_silu) * uv.x, g4_gate_act(gv.y, is_silu) * uv.y, \
                        g4_gate_act(gv.z, is_silu) * uv.z, g4_gate_act(gv.w, is_silu) * uv.w); \
                    const ulong dst_off = (ulong(ts >> 4) * a.topk + (ts & 15u)) * a.n_ff_exp + rn + c; \
                    *(device half4*)(moe_h + dst_off) = half4(clamp(ov, -65500.0f, 65500.0f)); \
                } \
            } \
        } else { \
            const uint is_silu = (a.tile_m >> 16) & 1u; \
            for (uint i = uint(lane); i < 64u; i += 32u) { \
                const uint r  = i >> 3; \
                const uint c  = i & 7u; \
                const uint lt = (mb) + r; \
                if (lt < rem && rn + c < a.n_ff_exp) { \
                    const uint ts = uint(s_ts[lt]); \
                    const ulong dst_off = (ulong(ts >> 4) * a.topk + (ts & 15u)) * a.n_ff_exp + rn + c; \
                    moe_h[dst_off] = half(clamp(g4_gate_act(sh.c.g[sg][i], is_silu) * sh.c.u[sg][i], -65500.0f, 65500.0f)); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } \
} while (0)
    G4_SG_GU_FLUSH(Cg0, Cu0, 0u);
    G4_SG_GU_FLUSH(Cg1, Cu1, 8u);
    G4_SG_GU_FLUSH(Cg2, Cu2, 16u);
    G4_SG_GU_FLUSH(Cg3, Cu3, 24u);
    G4_SG_GU_FLUSH(Cg4, Cu4, 32u);
    G4_SG_GU_FLUSH(Cg5, Cu5, 40u);
#undef G4_SG_GU_FLUSH
}

template <int F>
kernel void g4_sg_moe_dn_pf_t(device const uchar* w_dn [[buffer(0)]],
                              device const half* moe_h [[buffer(1)]],
                              device float* moe_ye     [[buffer(2)]],
                              device const uint* plan  [[buffer(3)]],
                              constant G4MoeArgs& a    [[buffer(4)]],
                              uint2 tg                 [[threadgroup_position_in_grid]],
                              ushort sg                [[simdgroup_index_in_threadgroup]],
                              ushort lane              [[thread_index_in_simdgroup]],
                              ushort tid               [[thread_index_in_threadgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row_base = tg.x * 64u;
    if (row_base >= a.n_embd) return;

    device const uchar* d_base = w_dn + ulong(e) * a.d_stride;

    constexpr uint STR = 36u;
    threadgroup half sX[48][STR];
    threadgroup union {
        half  w[64][STR];
        float c[4][64];
    } sh;
    threadgroup ushort s_ts[48]; // 96 B; total TGSRAM = 8,160 B (4 TGs/core!)

    const uint wr = uint(tid) >> 1;
    const uint wh = uint(tid) & 1u;
    const uint gr = min(row_base + wr, a.n_embd - 1u);
    device const uchar* dp = d_base + ulong(gr) * a.d_row;
    threadgroup half4* dst_w = (threadgroup half4*)(&sh.w[wr][wh * 16u]);

    const uint xr   = uint(tid) >> 2;
    const uint xh_q = uint(tid) & 3u;
    const uint rem  = min(48u, cnt);
    if (tid < rem) {
        s_ts[tid] = ushort((plan[G4_P_TOK + off0 + tid] << 4) | plan[G4_P_SLT + off0 + tid]);
    }
    const bool xm0_ok = (xr < rem);
    const bool xm1_ok = (tid < 64u) && (32u + xr < rem);
    const ulong h0_off = xm0_ok
        ? ((ulong(plan[G4_P_TOK + off0 + xr]) * a.topk + plan[G4_P_SLT + off0 + xr]) * a.n_ff_exp + xh_q * 8u)
        : 0ul;
    const ulong h1_off = xm1_ok
        ? ((ulong(plan[G4_P_TOK + off0 + 32u + xr]) * a.topk + plan[G4_P_SLT + off0 + 32u + xr]) * a.n_ff_exp + xh_q * 8u)
        : 0ul;

    threadgroup const half* w0 = &sh.w[uint(sg) * 16u][0];
    threadgroup const half* w1 = &sh.w[uint(sg) * 16u + 8u][0];

    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = C00, C02 = C00, C03 = C00, C04 = C00, C05 = C00;
    simdgroup_float8x8 C10 = C00, C11 = C00, C12 = C00, C13 = C00, C14 = C00, C15 = C00;

    if (rem <= 8u) {
        for (uint k0 = 0u; k0 < a.n_ff_exp; k0 += 32u) {
            half4 wd[4];
            G4Dec16<F>::decode(dp, (k0 >> 4) + wh, wd);
            const uint4 vx0 = xm0_ok ? *(device const uint4*)(moe_h + h0_off + k0) : uint4(0u);
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
            if (xr < 8u) {
                threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xh_q * 8u]);
                dx[0] = as_type<half4>(vx0.xy); dx[1] = as_type<half4>(vx0.zw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 B0, B1, A;
                simdgroup_load(B0, w0 + kk, STR, ulong2(0, 0), true);
                simdgroup_load(B1, w1 + kk, STR, ulong2(0, 0), true);
                simdgroup_load(A, &sX[0u][kk], STR);
                simdgroup_multiply_accumulate(C00, A, B0, C00); simdgroup_multiply_accumulate(C10, A, B1, C10);
            }
        }
    } else if (rem <= 16u) {
        for (uint k0 = 0u; k0 < a.n_ff_exp; k0 += 32u) {
            half4 wd[4];
            G4Dec16<F>::decode(dp, (k0 >> 4) + wh, wd);
            const uint4 vx0 = xm0_ok ? *(device const uint4*)(moe_h + h0_off + k0) : uint4(0u);
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
            if (xr < 16u) {
                threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xh_q * 8u]);
                dx[0] = as_type<half4>(vx0.xy); dx[1] = as_type<half4>(vx0.zw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 B0, B1, A;
                simdgroup_load(B0, w0 + kk, STR, ulong2(0, 0), true);
                simdgroup_load(B1, w1 + kk, STR, ulong2(0, 0), true);
                simdgroup_load(A, &sX[0u][kk], STR);
                simdgroup_multiply_accumulate(C00, A, B0, C00); simdgroup_multiply_accumulate(C10, A, B1, C10);
                simdgroup_load(A, &sX[8u][kk], STR);
                simdgroup_multiply_accumulate(C01, A, B0, C01); simdgroup_multiply_accumulate(C11, A, B1, C11);
            }
        }
    } else if (rem <= 32u) {
        for (uint k0 = 0u; k0 < a.n_ff_exp; k0 += 32u) {
            half4 wd[4];
            G4Dec16<F>::decode(dp, (k0 >> 4) + wh, wd);
            const uint4 vx0 = xm0_ok ? *(device const uint4*)(moe_h + h0_off + k0) : uint4(0u);
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
            threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xh_q * 8u]);
            dx[0] = as_type<half4>(vx0.xy); dx[1] = as_type<half4>(vx0.zw);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 B0, B1, A;
                simdgroup_load(B0, w0 + kk, STR, ulong2(0, 0), true);
                simdgroup_load(B1, w1 + kk, STR, ulong2(0, 0), true);
                simdgroup_load(A, &sX[0u][kk], STR);
                simdgroup_multiply_accumulate(C00, A, B0, C00); simdgroup_multiply_accumulate(C10, A, B1, C10);
                simdgroup_load(A, &sX[8u][kk], STR);
                simdgroup_multiply_accumulate(C01, A, B0, C01); simdgroup_multiply_accumulate(C11, A, B1, C11);
                simdgroup_load(A, &sX[16u][kk], STR);
                simdgroup_multiply_accumulate(C02, A, B0, C02); simdgroup_multiply_accumulate(C12, A, B1, C12);
                simdgroup_load(A, &sX[24u][kk], STR);
                simdgroup_multiply_accumulate(C03, A, B0, C03); simdgroup_multiply_accumulate(C13, A, B1, C13);
            }
        }
    } else {
        for (uint k0 = 0u; k0 < a.n_ff_exp; k0 += 32u) {
            half4 wd[4];
            G4Dec16<F>::decode(dp, (k0 >> 4) + wh, wd);
            const uint4 vx0 = xm0_ok ? *(device const uint4*)(moe_h + h0_off + k0) : uint4(0u);
            const uint4 vx1 = xm1_ok ? *(device const uint4*)(moe_h + h1_off + k0) : uint4(0u);
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
            {
                threadgroup half4* dx = (threadgroup half4*)(&sX[xr][xh_q * 8u]);
                dx[0] = as_type<half4>(vx0.xy); dx[1] = as_type<half4>(vx0.zw);
            }
            if (tid < 64u) {
                threadgroup half4* dx1 = (threadgroup half4*)(&sX[32u + xr][xh_q * 8u]);
                dx1[0] = as_type<half4>(vx1.xy); dx1[1] = as_type<half4>(vx1.zw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 B0, B1, A;
                simdgroup_load(B0, w0 + kk, STR, ulong2(0, 0), true);
                simdgroup_load(B1, w1 + kk, STR, ulong2(0, 0), true);
                simdgroup_load(A, &sX[0u][kk], STR);
                simdgroup_multiply_accumulate(C00, A, B0, C00); simdgroup_multiply_accumulate(C10, A, B1, C10);
                simdgroup_load(A, &sX[8u][kk], STR);
                simdgroup_multiply_accumulate(C01, A, B0, C01); simdgroup_multiply_accumulate(C11, A, B1, C11);
                simdgroup_load(A, &sX[16u][kk], STR);
                simdgroup_multiply_accumulate(C02, A, B0, C02); simdgroup_multiply_accumulate(C12, A, B1, C12);
                simdgroup_load(A, &sX[24u][kk], STR);
                simdgroup_multiply_accumulate(C03, A, B0, C03); simdgroup_multiply_accumulate(C13, A, B1, C13);
                simdgroup_load(A, &sX[32u][kk], STR);
                simdgroup_multiply_accumulate(C04, A, B0, C04); simdgroup_multiply_accumulate(C14, A, B1, C14);
                simdgroup_load(A, &sX[40u][kk], STR);
                simdgroup_multiply_accumulate(C05, A, B0, C05); simdgroup_multiply_accumulate(C15, A, B1, C15);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
#define G4_SG_DN_FLUSH(M, mb, nb) do { \
    const uint rn = row_base + (nb); \
    if ((mb) < rem && rn < a.n_embd) { \
        simdgroup_store(M, &sh.c[sg][0], 8u); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (rn + 8u <= a.n_embd) { \
            if (lane < 16u) { \
                const uint r  = uint(lane) >> 1; \
                const uint c  = (uint(lane) & 1u) * 4u; \
                const uint lt = (mb) + r; \
                if (lt < rem) { \
                    const uint ts = uint(s_ts[lt]); \
                    const ulong dst_off = (ulong(ts >> 4) * a.topk + (ts & 15u)) * a.n_embd + rn + c; \
                    *(device float4*)(moe_ye + dst_off) = *(threadgroup const float4*)(&sh.c[sg][r * 8u + c]); \
                } \
            } \
        } else { \
            for (uint i = uint(lane); i < 64u; i += 32u) { \
                const uint r  = i >> 3; \
                const uint c  = i & 7u; \
                const uint lt = (mb) + r; \
                if (lt < rem && rn + c < a.n_embd) { \
                    const uint ts = uint(s_ts[lt]); \
                    const ulong dst_off = (ulong(ts >> 4) * a.topk + (ts & 15u)) * a.n_embd + rn + c; \
                    moe_ye[dst_off] = sh.c[sg][i]; \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } \
} while (0)
    const uint n0 = uint(sg) * 16u;
    G4_SG_DN_FLUSH(C00, 0u,  n0);
    G4_SG_DN_FLUSH(C10, 0u,  n0 + 8u);
    G4_SG_DN_FLUSH(C01, 8u,  n0);
    G4_SG_DN_FLUSH(C11, 8u,  n0 + 8u);
    G4_SG_DN_FLUSH(C02, 16u, n0);
    G4_SG_DN_FLUSH(C12, 16u, n0 + 8u);
    G4_SG_DN_FLUSH(C03, 24u, n0);
    G4_SG_DN_FLUSH(C13, 24u, n0 + 8u);
    G4_SG_DN_FLUSH(C04, 32u, n0);
    G4_SG_DN_FLUSH(C14, 32u, n0 + 8u);
    G4_SG_DN_FLUSH(C05, 40u, n0);
    G4_SG_DN_FLUSH(C15, 40u, n0 + 8u);
#undef G4_SG_DN_FLUSH
}

#define G4_SG_MOE_INST(NAME, F) \
    template [[host_name("g4_sg_moe_gu_pf_" #NAME)]] kernel decltype(g4_sg_moe_gu_pf_t<F>) g4_sg_moe_gu_pf_t<F>; \
    template [[host_name("g4_sg_moe_dn_pf_" #NAME)]] kernel decltype(g4_sg_moe_dn_pf_t<F>) g4_sg_moe_dn_pf_t<F>;

G4_SG_MOE_INST(q8_0, G4_Q8_0)
G4_SG_MOE_INST(q6_k, G4_Q6_K)
G4_SG_MOE_INST(q5_k, G4_Q5_K)
G4_SG_MOE_INST(q4_k, G4_Q4_K)
G4_SG_MOE_INST(q4_0, G4_Q4_0)
G4_SG_MOE_INST(bf16, G4_BF16)
G4_SG_MOE_INST(f16,  G4_F16)
G4_SG_MOE_INST(f32,  G4_F32)

// =================================================================================================
// 10. Universal MLX Affine Quantization Kernels (Q2/Q3/Q4/Q5/Q6/Q8, group_size 32/64/128, BF16/F16)
//     Zero-copy mmap directly from HF/MLX safetensors (weight U32 + scales/biases BF16 or F16).
//     Golden invariant: 32 elements ALWAYS occupy exact BITS uint32 words (100% uint32-aligned).
//     Uses exact 0x64006400u FP16 nibble unpacker for Q4, uchar4 for Q8, and branchless compile-time
//     bit-shift unpacking for Q2/Q3/Q5/Q6.
// =================================================================================================
struct G4MlxArgs {
    uint n_in;          // K (multiple of 32)
    uint n_out;         // N
    uint w_row_u32;     // uint32s per row in W ((K / 32) * BITS)
    uint sb_row_u16;    // uint16s per row in S/B (K >> group_shift)
    uint n_tok;         // M (1..8)
    uint group_shift;   // 5 (g=32), 6 (g=64), 7 (g=128)
    uint sb_is_f16;     // 0 = BF16, 1 = FP16
    uint flags;         // bit 0: 0=GeGLU-tanh, 1=SiLU; bit 1: 1=add residual (y += acc)
};

struct G4MlxMoeArgs {
    ulong w_gu_stride_u32;   // uint32s per expert in gate & up
    ulong sb_gu_stride_u16;  // uint16s per expert in gate & up S/B
    ulong w_dn_stride_u32;   // uint32s per expert in down
    ulong sb_dn_stride_u16;  // uint16s per expert in down S/B
    uint w_gu_row_u32;
    uint sb_gu_row_u16;
    uint w_dn_row_u32;
    uint sb_dn_row_u16;
    uint n_embd;
    uint n_ff_exp;
    uint n_tok;
    uint topk;
    uint n_expert;
    uint group_shift;
    uint sb_is_f16;
    uint tile_m;             // low 16 bits = tile_m; bit 16: 0=GeGLU-tanh, 1=SiLU
};

struct G4MlxEmbedArgs {
    uint n_embd;
    uint w_row_u32;
    uint sb_row_u16;
    uint n_tok;
    uint group_shift;
    uint sb_is_f16;
    float scale;
    uint pad;
};

static inline float g4_mlx_sb(ushort raw, uint is_f16) {
    return is_f16 ? float(as_type<half>(raw)) : as_type<float>(uint(raw) << 16);
}

static inline void g4_mlx_unpack8_q4(uint w, thread float4& qlo, thread float4& qhi) {
    const half2 p0 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 p3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    qlo = float4(p0.x, p1.x, p2.x, p3.x);
    qhi = float4(p0.y, p1.y, p2.y, p3.y);
}

template <int BITS>
static inline void g4_mlx_unpack32(device const uint* wp, uint c32, thread float4 (&wv)[8]) {
    if (BITS == 4) {
        device const uint* p = wp + c32 * 4u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) g4_mlx_unpack8_q4(p[j], wv[2 * j], wv[2 * j + 1]);
    } else if (BITS == 8) {
        device const uint* p = wp + c32 * 8u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) wv[j] = float4(as_type<uchar4>(p[j]));
    } else if (BITS == 2) {
        device const uint* p = wp + c32 * 2u;
        const uint w0 = p[0], w1 = p[1];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint s = uint(j * 8);
            wv[j]     = float4(float((w0 >> s) & 3u), float((w0 >> (s + 2u)) & 3u),
                               float((w0 >> (s + 4u)) & 3u), float((w0 >> (s + 6u)) & 3u));
            wv[4 + j] = float4(float((w1 >> s) & 3u), float((w1 >> (s + 2u)) & 3u),
                               float((w1 >> (s + 4u)) & 3u), float((w1 >> (s + 6u)) & 3u));
        }
    } else {
        device const uint* p = wp + c32 * uint(BITS);
        uint w[BITS + 1];
        #pragma unroll
        for (int i = 0; i < BITS; ++i) w[i] = p[i];
        w[BITS] = 0u;
        constexpr uint MASK = (1u << BITS) - 1u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 qv;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint bit = uint((j * 4 + m) * BITS);
                const uint wi  = bit >> 5;
                const uint sh  = bit & 31u;
                uint v = (w[wi] >> sh) & MASK;
                if (sh + uint(BITS) > 32u) v |= (w[wi + 1u] << (32u - sh)) & MASK;
                qv[m] = float(v);
            }
            wv[j] = qv;
        }
    }
}

template <int BITS>
static inline void g4_mlx_unpack16_h4(device const uint* wr, uint u16, float sc, float bi, thread half4 (&out)[4]) {
    if (BITS == 4) {
        device const uint* p = wr + u16 * 2u;
        const half2 sc_h = half2(half(sc));
        const half2 bi_h = half2(half(bi));
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint w = p[k];
            const half2 p0 = fma(as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 p1 = fma(as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 p2 = fma(as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            const half2 p3 = fma(as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
            out[2 * k + 0] = half4(p0.x, p1.x, p2.x, p3.x);
            out[2 * k + 1] = half4(p0.y, p1.y, p2.y, p3.y);
        }
    } else if (BITS == 8) {
        device const uint* p = wr + u16 * 4u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[k] = half4(fma(float4(as_type<uchar4>(p[k])), sc, bi));
        }
    } else if (BITS == 2) {
        const uint w = wr[u16];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint s = uint(k * 8);
            const float4 q = float4(float((w >> s) & 3u), float((w >> (s + 2u)) & 3u),
                                    float((w >> (s + 4u)) & 3u), float((w >> (s + 6u)) & 3u));
            out[k] = half4(fma(q, sc, bi));
        }
    } else if (BITS == 3) {
        device const uint* p = wr + (u16 >> 1) * 3u;
        uint w[3] = { 0u, 0u, 0u };
        if ((u16 & 1u) == 0u) {
            w[0] = p[0];
            w[1] = p[1];
        } else {
            const uint p1 = p[1], p2 = p[2];
            w[0] = (p1 >> 16) | (p2 << 16);
            w[1] = p2 >> 16;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 qv;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint bit = uint((j * 4 + m) * 3);
                const uint wi  = bit >> 5;
                const uint sh  = bit & 31u;
                uint v = (w[wi] >> sh) & 7u;
                if (sh + 3u > 32u) v |= (w[wi + 1u] << (32u - sh)) & 7u;
                qv[m] = float(v);
            }
            out[j] = half4(fma(qv, sc, bi));
        }
    } else if (BITS == 5) {
        device const uint* p = wr + (u16 >> 1) * 5u;
        uint w[4] = { 0u, 0u, 0u, 0u };
        if ((u16 & 1u) == 0u) {
            w[0] = p[0];
            w[1] = p[1];
            w[2] = p[2];
        } else {
            const uint p2 = p[2], p3 = p[3], p4 = p[4];
            w[0] = (p2 >> 16) | (p3 << 16);
            w[1] = (p3 >> 16) | (p4 << 16);
            w[2] = p4 >> 16;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 qv;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint bit = uint((j * 4 + m) * 5);
                const uint wi  = bit >> 5;
                const uint sh  = bit & 31u;
                uint v = (w[wi] >> sh) & 31u;
                if (sh + 5u > 32u) v |= (w[wi + 1u] << (32u - sh)) & 31u;
                qv[m] = float(v);
            }
            out[j] = half4(fma(qv, sc, bi));
        }
    } else { // BITS == 6
        device const uint* p = wr + u16 * 3u;
        const uint w[4] = { p[0], p[1], p[2], 0u };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 qv;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint bit = uint((j * 4 + m) * 6);
                const uint wi  = bit >> 5;
                const uint sh  = bit & 31u;
                uint v = (w[wi] >> sh) & 63u;
                if (sh + 6u > 32u) v |= (w[wi + 1u] << (32u - sh)) & 63u;
                qv[m] = float(v);
            }
            out[j] = half4(fma(qv, sc, bi));
        }
    }
}

template <int BITS>
static inline void g4_mlx_dot32_x(device const uint* wp, uint c32,
                                  ushort sc_raw, ushort bi_raw, uint sb_is_f16,
                                  thread const float4 (&xv)[8], float sx, thread float& acc) {
    const float sc = g4_mlx_sb(sc_raw, sb_is_f16);
    const float bi = g4_mlx_sb(bi_raw, sb_is_f16);
    float4 wv[8];
    g4_mlx_unpack32<BITS>(wp, c32, wv);
    float qx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) qx += dot(wv[j], xv[j]);
    acc = fma(sc, qx, fma(bi, sx, acc));
}

template <int BITS>
static inline void g4_mlx_dot32(device const uint* wp, uint c32,
                                ushort sc_raw, ushort bi_raw, uint sb_is_f16,
                                device const float* x, uint k0, thread float& acc) {
    device const float4* xp = (device const float4*)(x + k0);
    float4 xv[8];
    float sx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        xv[j] = xp[j];
        sx += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
    }
    g4_mlx_dot32_x<BITS>(wp, c32, sc_raw, bi_raw, sb_is_f16, xv, sx, acc);
}

// M=1 Dense MLX GEMV: 32 rows/TG, 256 threads (4 rows/SG, 8 lanes/row, coalesced 32-elem chunks)
template <int BITS>
kernel void g4_mlx_gemv1_t(device const uint* W      [[buffer(0)]],
                           device const ushort* S    [[buffer(1)]],
                           device const ushort* B    [[buffer(2)]],
                           device const float* x     [[buffer(3)]],
                           device float* y           [[buffer(4)]],
                           constant G4MlxArgs& a     [[buffer(5)]],
                           uint tg                   [[threadgroup_position_in_grid]],
                           ushort sg                 [[simdgroup_index_in_threadgroup]],
                           ushort lane               [[thread_index_in_simdgroup]]) {
    const uint row = tg * 32u + uint(sg) * 4u + (uint(lane) >> 3);
    const uint rl  = uint(lane) & 7u;
    if (row >= a.n_out) return;
    device const uint*   wr = W + ulong(row) * a.w_row_u32;
    device const ushort* sr = S + ulong(row) * a.sb_row_u16;
    device const ushort* br = B + ulong(row) * a.sb_row_u16;
    const uint nc32 = a.n_in >> 5;
    float acc = 0.0f;
    for (uint c32 = rl; c32 < nc32; c32 += 8u) {
        const uint g = (c32 << 5) >> a.group_shift;
        g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, x, c32 << 5, acc);
    }
    acc = g4_lane_sum<8>(acc);
    if (rl == 0u) {
        if (a.flags & 2u) y[row] += acc;
        else              y[row]  = acc;
    }
}

// M=1 Medium-N Dense MLX GEMV (N <= 8192: Q/K/V/O/FFN_DN): 8 rows/TG, 128 threads (2 rows/SG, 16 lanes/row)
template <int BITS>
kernel void g4_mlx_gemv1_s_t(device const uint* W      [[buffer(0)]],
                             device const ushort* S    [[buffer(1)]],
                             device const ushort* B    [[buffer(2)]],
                             device const float* x     [[buffer(3)]],
                             device float* y           [[buffer(4)]],
                             constant G4MlxArgs& a     [[buffer(5)]],
                             uint tg                   [[threadgroup_position_in_grid]],
                             ushort sg                 [[simdgroup_index_in_threadgroup]],
                             ushort lane               [[thread_index_in_simdgroup]]) {
    const uint row = tg * 8u + uint(sg) * 2u + (uint(lane) >> 4);
    const uint rl  = uint(lane) & 15u;
    if (row >= a.n_out) return;
    device const uint*   wr = W + ulong(row) * a.w_row_u32;
    device const ushort* sr = S + ulong(row) * a.sb_row_u16;
    device const ushort* br = B + ulong(row) * a.sb_row_u16;
    const uint nc32 = a.n_in >> 5;
    float acc = 0.0f;
    for (uint c32 = rl; c32 < nc32; c32 += 16u) {
        const uint g = (c32 << 5) >> a.group_shift;
        g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, x, c32 << 5, acc);
    }
    acc = g4_lane_sum<16>(acc);
    if (rl == 0u) {
        if (a.flags & 2u) y[row] += acc;
        else              y[row]  = acc;
    }
}

// M=1 Small-N Dense MLX GEMV (router N<=512): 4 rows/TG, 128 threads (1 row/SG, 32 lanes/row)
template <int BITS>
kernel void g4_mlx_gemv1_nr1_t(device const uint* W    [[buffer(0)]],
                               device const ushort* S  [[buffer(1)]],
                               device const ushort* B  [[buffer(2)]],
                               device const float* x   [[buffer(3)]],
                               device float* y         [[buffer(4)]],
                               constant G4MlxArgs& a   [[buffer(5)]],
                               uint tg                 [[threadgroup_position_in_grid]],
                               ushort sg               [[simdgroup_index_in_threadgroup]],
                               ushort lane             [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + uint(sg);
    if (row >= a.n_out) return;
    device const uint*   wr = W + ulong(row) * a.w_row_u32;
    device const ushort* sr = S + ulong(row) * a.sb_row_u16;
    device const ushort* br = B + ulong(row) * a.sb_row_u16;
    const uint nc32 = a.n_in >> 5;
    float acc = 0.0f;
    for (uint c32 = uint(lane); c32 < nc32; c32 += 32u) {
        const uint g = (c32 << 5) >> a.group_shift;
        g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, x, c32 << 5, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if (a.flags & 2u) y[row] += acc;
        else              y[row]  = acc;
    }
}

// M=2..8 Batched Dense MLX GEMV (PLD verify & NO_PF): 16 rows/TG, 256 threads (16 lanes/row, zero barrier!)
template <int BITS>
kernel void g4_mlx_gemv_batched_t(device const uint* W    [[buffer(0)]],
                                  device const ushort* S  [[buffer(1)]],
                                  device const ushort* B  [[buffer(2)]],
                                  device const float* x   [[buffer(3)]],
                                  device float* y         [[buffer(4)]],
                                  constant G4MlxArgs& a   [[buffer(5)]],
                                  uint tg                 [[threadgroup_position_in_grid]],
                                  ushort sg               [[simdgroup_index_in_threadgroup]],
                                  ushort lane             [[thread_index_in_simdgroup]]) {
    const uint row = tg * 16u + uint(sg) * 2u + (uint(lane) >> 4);
    const uint rl  = uint(lane) & 15u;
    if (row >= a.n_out) return;
    device const uint*   wr = W + ulong(row) * a.w_row_u32;
    device const ushort* sr = S + ulong(row) * a.sb_row_u16;
    device const ushort* br = B + ulong(row) * a.sb_row_u16;
    const uint nc32 = a.n_in >> 5;
    const uint M = a.n_tok;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    for (uint c32 = rl; c32 < nc32; c32 += 16u) {
        const uint k0 = c32 << 5;
        const uint g  = k0 >> a.group_shift;
        const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
        const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
        float4 wv[8];
        g4_mlx_unpack32<BITS>(wr, c32, wv);
        for (uint t = 0u; t < M; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t) * a.n_in + k0);
            float qx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 xv = xp[j];
                qx += dot(wv[j], xv);
                sx += (xv.x + xv.y) + (xv.z + xv.w);
            }
            acc[t] = fma(sc, qx, fma(bi, sx, acc[t]));
        }
    }
    for (uint t = 0u; t < M; ++t) {
        acc[t] = g4_lane_sum<16>(acc[t]);
        if (rl == 0u) {
            const ulong yi = ulong(t) * a.n_out + row;
            if (a.flags & 2u) y[yi] += acc[t];
            else              y[yi]  = acc[t];
        }
    }
}

// Compile-time NT (M=2..4) Zero-Spill Batched Dense MLX GEMV: 16 rows/TG, 256 threads (16 lanes/row)
template <int BITS, int NT>
kernel void g4_mlx_gemv_m_t(device const uint* W    [[buffer(0)]],
                            device const ushort* S  [[buffer(1)]],
                            device const ushort* B  [[buffer(2)]],
                            device const float* x   [[buffer(3)]],
                            device float* y         [[buffer(4)]],
                            constant G4MlxArgs& a   [[buffer(5)]],
                            uint tg                 [[threadgroup_position_in_grid]],
                            ushort sg               [[simdgroup_index_in_threadgroup]],
                            ushort lane             [[thread_index_in_simdgroup]]) {
    const uint row = tg * 16u + uint(sg) * 2u + (uint(lane) >> 4);
    const uint rl  = uint(lane) & 15u;
    if (row >= a.n_out) return;
    device const uint*   wr = W + ulong(row) * a.w_row_u32;
    device const ushort* sr = S + ulong(row) * a.sb_row_u16;
    device const ushort* br = B + ulong(row) * a.sb_row_u16;
    const uint nc32 = a.n_in >> 5;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (uint c32 = rl; c32 < nc32; c32 += 16u) {
        const uint k0 = c32 << 5;
        const uint g  = k0 >> a.group_shift;
        const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
        const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
        float4 wv[8];
        g4_mlx_unpack32<BITS>(wr, c32, wv);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t) * a.n_in + k0);
            float qx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 xv = xp[j];
                qx += dot(wv[j], xv);
                sx += (xv.x + xv.y) + (xv.z + xv.w);
            }
            acc[t] = fma(sc, qx, fma(bi, sx, acc[t]));
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = g4_lane_sum<16>(acc[t]);
        if (rl == 0u) {
            const ulong yi = ulong(t) * a.n_out + row;
            if (a.flags & 2u) y[yi] += acc[t];
            else              y[yi]  = acc[t];
        }
    }
}

// Compile-time NT (M=2..4) Zero-Spill Small-N Batched MLX GEMV (rows <= 512): 4 rows/TG, 128 threads (32 lanes/row)
template <int BITS, int NT>
kernel void g4_mlx_gemv_s_m_t(device const uint* W    [[buffer(0)]],
                              device const ushort* S  [[buffer(1)]],
                              device const ushort* B  [[buffer(2)]],
                              device const float* x   [[buffer(3)]],
                              device float* y         [[buffer(4)]],
                              constant G4MlxArgs& a   [[buffer(5)]],
                              uint tg                 [[threadgroup_position_in_grid]],
                              ushort sg               [[simdgroup_index_in_threadgroup]],
                              ushort lane             [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4u + uint(sg);
    if (row >= a.n_out) return;
    device const uint*   wr = W + ulong(row) * a.w_row_u32;
    device const ushort* sr = S + ulong(row) * a.sb_row_u16;
    device const ushort* br = B + ulong(row) * a.sb_row_u16;
    const uint nc32 = a.n_in >> 5;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (uint c32 = uint(lane); c32 < nc32; c32 += 32u) {
        const uint k0 = c32 << 5;
        const uint g  = k0 >> a.group_shift;
        const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
        const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
        float4 wv[8];
        g4_mlx_unpack32<BITS>(wr, c32, wv);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t) * a.n_in + k0);
            float qx = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 xv = xp[j];
                qx += dot(wv[j], xv);
                sx += (xv.x + xv.y) + (xv.z + xv.w);
            }
            acc[t] = fma(sc, qx, fma(bi, sx, acc[t]));
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = simd_sum(acc[t]);
        if (lane == 0) {
            const ulong yi = ulong(t) * a.n_out + row;
            if (a.flags & 2u) y[yi] += acc[t];
            else              y[yi]  = acc[t];
        }
    }
}

// Compile-time NT (M=2..4) Fused MLX Gate + Up + (GeGLU-tanh | SiLU): 8 rows/TG, 128 threads (16 lanes/row)
template <int BITS, int NT>
kernel void g4_mlx_ffn_gu_m_t(device const uint* Wg    [[buffer(0)]],
                              device const ushort* Sg  [[buffer(1)]],
                              device const ushort* Bg  [[buffer(2)]],
                              device const uint* Wu    [[buffer(3)]],
                              device const ushort* Su  [[buffer(4)]],
                              device const ushort* Bu  [[buffer(5)]],
                              device const float* x    [[buffer(6)]],
                              device float* out        [[buffer(7)]],
                              constant G4MlxArgs& a    [[buffer(8)]],
                              uint tg                  [[threadgroup_position_in_grid]],
                              ushort sg                [[simdgroup_index_in_threadgroup]],
                              ushort lane              [[thread_index_in_simdgroup]]) {
    const uint row = tg * 8u + uint(sg) * 2u + (uint(lane) >> 4);
    const uint rl  = uint(lane) & 15u;
    if (row >= a.n_out) return;
    device const uint*   wgr = Wg + ulong(row) * a.w_row_u32;
    device const ushort* sgr = Sg + ulong(row) * a.sb_row_u16;
    device const ushort* bgr = Bg + ulong(row) * a.sb_row_u16;
    device const uint*   wur = Wu + ulong(row) * a.w_row_u32;
    device const ushort* sur = Su + ulong(row) * a.sb_row_u16;
    device const ushort* bur = Bu + ulong(row) * a.sb_row_u16;
    const uint nc32 = a.n_in >> 5;
    float ag[NT], au[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint c32 = rl; c32 < nc32; c32 += 16u) {
        const uint k0 = c32 << 5;
        const uint g  = k0 >> a.group_shift;
        const float gsc = g4_mlx_sb(sgr[g], a.sb_is_f16), gbi = g4_mlx_sb(bgr[g], a.sb_is_f16);
        const float usc = g4_mlx_sb(sur[g], a.sb_is_f16), ubi = g4_mlx_sb(bur[g], a.sb_is_f16);
        float4 gw[8], uw[8];
        g4_mlx_unpack32<BITS>(wgr, c32, gw);
        g4_mlx_unpack32<BITS>(wur, c32, uw);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t) * a.n_in + k0);
            float qg = 0.0f, qu = 0.0f, sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 xv = xp[j];
                qg += dot(gw[j], xv);
                qu += dot(uw[j], xv);
                sx += (xv.x + xv.y) + (xv.z + xv.w);
            }
            ag[t] = fma(gsc, qg, fma(gbi, sx, ag[t]));
            au[t] = fma(usc, qu, fma(ubi, sx, au[t]));
        }
    }
    const uint is_silu = a.flags & 1u;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        ag[t] = g4_lane_sum<16>(ag[t]);
        au[t] = g4_lane_sum<16>(au[t]);
        if (rl == 0u) out[ulong(t) * a.n_out + row] = g4_gate_act(ag[t], is_silu) * au[t];
    }
}

// M=1 Fused MLX Gate + Up + (GeGLU-tanh | SiLU): 16 rows/TG, 256 threads (single x read!)
template <int BITS>
kernel void g4_mlx_ffn_gu1_t(device const uint* Wg    [[buffer(0)]],
                             device const ushort* Sg  [[buffer(1)]],
                             device const ushort* Bg  [[buffer(2)]],
                             device const uint* Wu    [[buffer(3)]],
                             device const ushort* Su  [[buffer(4)]],
                             device const ushort* Bu  [[buffer(5)]],
                             device const float* x    [[buffer(6)]],
                             device float* out        [[buffer(7)]],
                             constant G4MlxArgs& a    [[buffer(8)]],
                             uint tg                  [[threadgroup_position_in_grid]],
                             ushort sg                [[simdgroup_index_in_threadgroup]],
                             ushort lane              [[thread_index_in_simdgroup]]) {
    const uint row = tg * 16u + uint(sg) * 2u + (uint(lane) >> 4);
    const uint rl  = uint(lane) & 15u;
    if (row >= a.n_out) return;
    device const uint*   wgr = Wg + ulong(row) * a.w_row_u32;
    device const ushort* sgr = Sg + ulong(row) * a.sb_row_u16;
    device const ushort* bgr = Bg + ulong(row) * a.sb_row_u16;
    device const uint*   wur = Wu + ulong(row) * a.w_row_u32;
    device const ushort* sur = Su + ulong(row) * a.sb_row_u16;
    device const ushort* bur = Bu + ulong(row) * a.sb_row_u16;
    const uint nc32 = a.n_in >> 5;
    float ag = 0.0f, au = 0.0f;
    for (uint c32 = rl; c32 < nc32; c32 += 16u) {
        const uint k0 = c32 << 5;
        const uint g  = k0 >> a.group_shift;
        device const float4* xp = (device const float4*)(x + k0);
        float4 xv[8];
        float sx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            xv[j] = xp[j];
            sx += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
        }
        g4_mlx_dot32_x<BITS>(wgr, c32, sgr[g], bgr[g], a.sb_is_f16, xv, sx, ag);
        g4_mlx_dot32_x<BITS>(wur, c32, sur[g], bur[g], a.sb_is_f16, xv, sx, au);
    }
    ag = g4_lane_sum<16>(ag);
    au = g4_lane_sum<16>(au);
    if (rl == 0u) out[row] = g4_gate_act(ag, a.flags & 1u) * au;
}

// M=1 Fused MoE MLX Gate + Up + (GeGLU-tanh | SiLU) (16 rows/TG, 256 threads)
template <int BITS>
kernel void g4_mlx_moe_gu1_t(device const uint* Wg      [[buffer(0)]],
                             device const ushort* Sg    [[buffer(1)]],
                             device const ushort* Bg    [[buffer(2)]],
                             device const uint* Wu      [[buffer(3)]],
                             device const ushort* Su    [[buffer(4)]],
                             device const ushort* Bu    [[buffer(5)]],
                             device const float* x      [[buffer(6)]],
                             device float* moe_h        [[buffer(7)]],
                             device const uint* plan    [[buffer(8)]],
                             constant G4MlxMoeArgs& a   [[buffer(9)]],
                             uint2 tg                   [[threadgroup_position_in_grid]],
                             ushort sg                  [[simdgroup_index_in_threadgroup]],
                             ushort lane                [[thread_index_in_simdgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint slt  = plan[G4_P_SLT + off0];
    const uint row  = tg.x * 16u + uint(sg) * 2u + (uint(lane) >> 4);
    const uint rl   = uint(lane) & 15u;
    if (row >= a.n_ff_exp) return;

    const ulong w_off  = ulong(e) * a.w_gu_stride_u32  + ulong(row) * a.w_gu_row_u32;
    const ulong sb_off = ulong(e) * a.sb_gu_stride_u16 + ulong(row) * a.sb_gu_row_u16;
    device const uint*   wgr = Wg + w_off;
    device const ushort* sgr = Sg + sb_off;
    device const ushort* bgr = Bg + sb_off;
    device const uint*   wur = Wu + w_off;
    device const ushort* sur = Su + sb_off;
    device const ushort* bur = Bu + sb_off;
    const uint nc32 = a.n_embd >> 5;
    float ag = 0.0f, au = 0.0f;
    for (uint c32 = rl; c32 < nc32; c32 += 16u) {
        const uint k0 = c32 << 5;
        const uint g  = k0 >> a.group_shift;
        device const float4* xp = (device const float4*)(x + k0);
        float4 xv[8];
        float sx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            xv[j] = xp[j];
            sx += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
        }
        g4_mlx_dot32_x<BITS>(wgr, c32, sgr[g], bgr[g], a.sb_is_f16, xv, sx, ag);
        g4_mlx_dot32_x<BITS>(wur, c32, sur[g], bur[g], a.sb_is_f16, xv, sx, au);
    }
    ag = g4_lane_sum<16>(ag);
    au = g4_lane_sum<16>(au);
    if (rl == 0u) moe_h[ulong(slt) * a.n_ff_exp + row] = g4_gate_act(ag, (a.tile_m >> 16) & 1u) * au;
}

// M=2..8 Batched MoE MLX Gate + Up + (GeGLU-tanh | SiLU) (16 rows/TG, 256 threads)
template <int BITS>
kernel void g4_mlx_moe_gu_t(device const uint* Wg      [[buffer(0)]],
                            device const ushort* Sg    [[buffer(1)]],
                            device const ushort* Bg    [[buffer(2)]],
                            device const uint* Wu      [[buffer(3)]],
                            device const ushort* Su    [[buffer(4)]],
                            device const ushort* Bu    [[buffer(5)]],
                            device const float* x      [[buffer(6)]],
                            device float* moe_h        [[buffer(7)]],
                            device const uint* plan    [[buffer(8)]],
                            constant G4MlxMoeArgs& a   [[buffer(9)]],
                            uint2 tg                   [[threadgroup_position_in_grid]],
                            ushort sg                  [[simdgroup_index_in_threadgroup]],
                            ushort lane                [[thread_index_in_simdgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row  = tg.x * 16u + uint(sg) * 2u + (uint(lane) >> 4);
    const uint rl   = uint(lane) & 15u;
    if (row >= a.n_ff_exp) return;

    const ulong w_off  = ulong(e) * a.w_gu_stride_u32  + ulong(row) * a.w_gu_row_u32;
    const ulong sb_off = ulong(e) * a.sb_gu_stride_u16 + ulong(row) * a.sb_gu_row_u16;
    device const uint*   wgr = Wg + w_off;
    device const ushort* sgr = Sg + sb_off;
    device const ushort* bgr = Bg + sb_off;
    device const uint*   wur = Wu + w_off;
    device const ushort* sur = Su + sb_off;
    device const ushort* bur = Bu + sb_off;
    const uint nc32 = a.n_embd >> 5;
    const uint is_silu = (a.tile_m >> 16) & 1u;

    // Fast zero-spill cnt==1 path (~90% of active experts at M=2..3 on 256E MoE!)
    if (cnt == 1u) {
        const uint tok0 = plan[G4_P_TOK + off0];
        const uint slt0 = plan[G4_P_SLT + off0];
        device const float* x0 = x + ulong(tok0) * a.n_embd;
        float ag = 0.0f, au = 0.0f;
        for (uint c32 = rl; c32 < nc32; c32 += 16u) {
            const uint k0 = c32 << 5;
            const uint g  = k0 >> a.group_shift;
            device const float4* xp = (device const float4*)(x0 + k0);
            float4 xv[8];
            float sx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                xv[j] = xp[j];
                sx += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
            }
            g4_mlx_dot32_x<BITS>(wgr, c32, sgr[g], bgr[g], a.sb_is_f16, xv, sx, ag);
            g4_mlx_dot32_x<BITS>(wur, c32, sur[g], bur[g], a.sb_is_f16, xv, sx, au);
        }
        ag = g4_lane_sum<16>(ag);
        au = g4_lane_sum<16>(au);
        if (rl == 0u) {
            moe_h[(ulong(tok0) * a.topk + slt0) * a.n_ff_exp + row] = g4_gate_act(ag, is_silu) * au;
        }
        return;
    }

    // Fast zero-spill cnt==2 path (1 weight unpack, 2 scalar accumulators, zero local arrays)
    if (cnt == 2u) {
        const uint tok0 = plan[G4_P_TOK + off0],      slt0 = plan[G4_P_SLT + off0];
        const uint tok1 = plan[G4_P_TOK + off0 + 1u], slt1 = plan[G4_P_SLT + off0 + 1u];
        device const float* x0 = x + ulong(tok0) * a.n_embd;
        device const float* x1 = x + ulong(tok1) * a.n_embd;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint c32 = rl; c32 < nc32; c32 += 16u) {
            const uint k0 = c32 << 5;
            const uint g  = k0 >> a.group_shift;
            const float gsc = g4_mlx_sb(sgr[g], a.sb_is_f16), gbi = g4_mlx_sb(bgr[g], a.sb_is_f16);
            const float usc = g4_mlx_sb(sur[g], a.sb_is_f16), ubi = g4_mlx_sb(bur[g], a.sb_is_f16);
            float4 gw[8], uw[8];
            g4_mlx_unpack32<BITS>(wgr, c32, gw);
            g4_mlx_unpack32<BITS>(wur, c32, uw);
            {
                device const float4* xp = (device const float4*)(x0 + k0);
                float qg = 0.0f, qu = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 xv = xp[j];
                    qg += dot(gw[j], xv); qu += dot(uw[j], xv);
                    sx += (xv.x + xv.y) + (xv.z + xv.w);
                }
                ag0 = fma(gsc, qg, fma(gbi, sx, ag0));
                au0 = fma(usc, qu, fma(ubi, sx, au0));
            }
            {
                device const float4* xp = (device const float4*)(x1 + k0);
                float qg = 0.0f, qu = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 xv = xp[j];
                    qg += dot(gw[j], xv); qu += dot(uw[j], xv);
                    sx += (xv.x + xv.y) + (xv.z + xv.w);
                }
                ag1 = fma(gsc, qg, fma(gbi, sx, ag1));
                au1 = fma(usc, qu, fma(ubi, sx, au1));
            }
        }
        ag0 = g4_lane_sum<16>(ag0); au0 = g4_lane_sum<16>(au0);
        ag1 = g4_lane_sum<16>(ag1); au1 = g4_lane_sum<16>(au1);
        if (rl == 0u) {
            moe_h[(ulong(tok0) * a.topk + slt0) * a.n_ff_exp + row] = g4_gate_act(ag0, is_silu) * au0;
            moe_h[(ulong(tok1) * a.topk + slt1) * a.n_ff_exp + row] = g4_gate_act(ag1, is_silu) * au1;
        }
        return;
    }

    // General cnt>=3 path: 4 scalar accumulators/chunk -> ZERO dynamic array indexing, ZERO stack frame!
    for (uint b0 = 0u; b0 < cnt; b0 += 4u) {
        const uint nb = min(4u, cnt - b0);
        const uint t0 = plan[G4_P_TOK + off0 + b0], s0 = plan[G4_P_SLT + off0 + b0];
        const uint t1 = (nb > 1u) ? plan[G4_P_TOK + off0 + b0 + 1u] : t0;
        const uint s1 = (nb > 1u) ? plan[G4_P_SLT + off0 + b0 + 1u] : s0;
        const uint t2 = (nb > 2u) ? plan[G4_P_TOK + off0 + b0 + 2u] : t0;
        const uint s2 = (nb > 2u) ? plan[G4_P_SLT + off0 + b0 + 2u] : s0;
        const uint t3 = (nb > 3u) ? plan[G4_P_TOK + off0 + b0 + 3u] : t0;
        const uint s3 = (nb > 3u) ? plan[G4_P_SLT + off0 + b0 + 3u] : s0;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
        for (uint c32 = rl; c32 < nc32; c32 += 16u) {
            const uint k0 = c32 << 5;
            const uint g  = k0 >> a.group_shift;
            const float gsc = g4_mlx_sb(sgr[g], a.sb_is_f16), gbi = g4_mlx_sb(bgr[g], a.sb_is_f16);
            const float usc = g4_mlx_sb(sur[g], a.sb_is_f16), ubi = g4_mlx_sb(bur[g], a.sb_is_f16);
            float4 gw[8], uw[8];
            g4_mlx_unpack32<BITS>(wgr, c32, gw);
            g4_mlx_unpack32<BITS>(wur, c32, uw);
            #define G4_MOE_GU_DOT(TK, AG, AU) { \
                device const float4* xp = (device const float4*)(x + ulong(TK) * a.n_embd + k0); \
                float qg = 0.0f, qu = 0.0f, sx = 0.0f; \
                for (int j = 0; j < 8; ++j) { \
                    const float4 xv = xp[j]; \
                    qg += dot(gw[j], xv); qu += dot(uw[j], xv); \
                    sx += (xv.x + xv.y) + (xv.z + xv.w); \
                } \
                AG = fma(gsc, qg, fma(gbi, sx, AG)); \
                AU = fma(usc, qu, fma(ubi, sx, AU)); \
            }
            G4_MOE_GU_DOT(t0, ag0, au0)
            if (nb > 1u) G4_MOE_GU_DOT(t1, ag1, au1)
            if (nb > 2u) G4_MOE_GU_DOT(t2, ag2, au2)
            if (nb > 3u) G4_MOE_GU_DOT(t3, ag3, au3)
            #undef G4_MOE_GU_DOT
        }
        ag0 = g4_lane_sum<16>(ag0); au0 = g4_lane_sum<16>(au0);
        if (rl == 0u) moe_h[(ulong(t0) * a.topk + s0) * a.n_ff_exp + row] = g4_gate_act(ag0, is_silu) * au0;
        if (nb > 1u) {
            ag1 = g4_lane_sum<16>(ag1); au1 = g4_lane_sum<16>(au1);
            if (rl == 0u) moe_h[(ulong(t1) * a.topk + s1) * a.n_ff_exp + row] = g4_gate_act(ag1, is_silu) * au1;
        }
        if (nb > 2u) {
            ag2 = g4_lane_sum<16>(ag2); au2 = g4_lane_sum<16>(au2);
            if (rl == 0u) moe_h[(ulong(t2) * a.topk + s2) * a.n_ff_exp + row] = g4_gate_act(ag2, is_silu) * au2;
        }
        if (nb > 3u) {
            ag3 = g4_lane_sum<16>(ag3); au3 = g4_lane_sum<16>(au3);
            if (rl == 0u) moe_h[(ulong(t3) * a.topk + s3) * a.n_ff_exp + row] = g4_gate_act(ag3, is_silu) * au3;
        }
    }
}

// M=1 MoE MLX Down (32 rows/TG, 256 threads, 8 lanes/row)
template <int BITS>
kernel void g4_mlx_moe_dn1_t(device const uint* Wd      [[buffer(0)]],
                             device const ushort* Sd    [[buffer(1)]],
                             device const ushort* Bd    [[buffer(2)]],
                             device const float* moe_h  [[buffer(3)]],
                             device float* moe_ye       [[buffer(4)]],
                             device const uint* plan    [[buffer(5)]],
                             constant G4MlxMoeArgs& a   [[buffer(6)]],
                             uint2 tg                   [[threadgroup_position_in_grid]],
                             ushort sg                  [[simdgroup_index_in_threadgroup]],
                             ushort lane                [[thread_index_in_simdgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint slt  = plan[G4_P_SLT + off0];
    const uint row  = tg.x * 32u + uint(sg) * 4u + (uint(lane) >> 3);
    const uint rl   = uint(lane) & 7u;
    if (row >= a.n_embd) return;

    device const uint*   wr = Wd + ulong(e) * a.w_dn_stride_u32  + ulong(row) * a.w_dn_row_u32;
    device const ushort* sr = Sd + ulong(e) * a.sb_dn_stride_u16 + ulong(row) * a.sb_dn_row_u16;
    device const ushort* br = Bd + ulong(e) * a.sb_dn_stride_u16 + ulong(row) * a.sb_dn_row_u16;
    device const float*  xh = moe_h + ulong(slt) * a.n_ff_exp;
    const uint nc32 = a.n_ff_exp >> 5;
    float acc = 0.0f;
    for (uint c32 = rl; c32 < nc32; c32 += 8u) {
        const uint g = (c32 << 5) >> a.group_shift;
        g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, xh, c32 << 5, acc);
    }
    acc = g4_lane_sum<8>(acc);
    if (rl == 0u) moe_ye[ulong(slt) * a.n_embd + row] = acc;
}

// M=2..8 Batched MoE MLX Down (32 rows/TG, 256 threads, 8 lanes/row)
template <int BITS>
kernel void g4_mlx_moe_dn_t(device const uint* Wd      [[buffer(0)]],
                            device const ushort* Sd    [[buffer(1)]],
                            device const ushort* Bd    [[buffer(2)]],
                            device const float* moe_h  [[buffer(3)]],
                            device float* moe_ye       [[buffer(4)]],
                            device const uint* plan    [[buffer(5)]],
                            constant G4MlxMoeArgs& a   [[buffer(6)]],
                            uint2 tg                   [[threadgroup_position_in_grid]],
                            ushort sg                  [[simdgroup_index_in_threadgroup]],
                            ushort lane                [[thread_index_in_simdgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row  = tg.x * 32u + uint(sg) * 4u + (uint(lane) >> 3);
    const uint rl   = uint(lane) & 7u;
    if (row >= a.n_embd) return;

    device const uint*   wr = Wd + ulong(e) * a.w_dn_stride_u32  + ulong(row) * a.w_dn_row_u32;
    device const ushort* sr = Sd + ulong(e) * a.sb_dn_stride_u16 + ulong(row) * a.sb_dn_row_u16;
    device const ushort* br = Bd + ulong(e) * a.sb_dn_stride_u16 + ulong(row) * a.sb_dn_row_u16;
    const uint nc32 = a.n_ff_exp >> 5;

    // Fast zero-spill cnt==1 path (~90% of active experts at M=2..3!)
    if (cnt == 1u) {
        const uint tok0 = plan[G4_P_TOK + off0];
        const uint slt0 = plan[G4_P_SLT + off0];
        const ulong base = ulong(tok0) * a.topk + slt0;
        device const float* xh = moe_h + base * a.n_ff_exp;
        float acc = 0.0f;
        for (uint c32 = rl; c32 < nc32; c32 += 8u) {
            const uint g = (c32 << 5) >> a.group_shift;
            g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, xh, c32 << 5, acc);
        }
        acc = g4_lane_sum<8>(acc);
        if (rl == 0u) moe_ye[base * a.n_embd + row] = acc;
        return;
    }

    // Fast zero-spill cnt==2 path (1 weight unpack, 2 scalar accumulators)
    if (cnt == 2u) {
        const ulong b0i = ulong(plan[G4_P_TOK + off0])      * a.topk + plan[G4_P_SLT + off0];
        const ulong b1i = ulong(plan[G4_P_TOK + off0 + 1u]) * a.topk + plan[G4_P_SLT + off0 + 1u];
        device const float* x0 = moe_h + b0i * a.n_ff_exp;
        device const float* x1 = moe_h + b1i * a.n_ff_exp;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint c32 = rl; c32 < nc32; c32 += 8u) {
            const uint k0 = c32 << 5;
            const uint g  = k0 >> a.group_shift;
            const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
            const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
            float4 wv[8];
            g4_mlx_unpack32<BITS>(wr, c32, wv);
            {
                device const float4* xp = (device const float4*)(x0 + k0);
                float qx = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 xv = xp[j];
                    qx += dot(wv[j], xv); sx += (xv.x + xv.y) + (xv.z + xv.w);
                }
                a0 = fma(sc, qx, fma(bi, sx, a0));
            }
            {
                device const float4* xp = (device const float4*)(x1 + k0);
                float qx = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 xv = xp[j];
                    qx += dot(wv[j], xv); sx += (xv.x + xv.y) + (xv.z + xv.w);
                }
                a1 = fma(sc, qx, fma(bi, sx, a1));
            }
        }
        a0 = g4_lane_sum<8>(a0);
        a1 = g4_lane_sum<8>(a1);
        if (rl == 0u) {
            moe_ye[b0i * a.n_embd + row] = a0;
            moe_ye[b1i * a.n_embd + row] = a1;
        }
        return;
    }

    // General cnt>=3 path: 4 scalar accumulators/chunk -> ZERO dynamic array indexing, ZERO stack frame!
    for (uint b0 = 0u; b0 < cnt; b0 += 4u) {
        const uint nb = min(4u, cnt - b0);
        const ulong idx0 = ulong(plan[G4_P_TOK + off0 + b0]) * a.topk + plan[G4_P_SLT + off0 + b0];
        const ulong idx1 = (nb > 1u) ? (ulong(plan[G4_P_TOK + off0 + b0 + 1u]) * a.topk + plan[G4_P_SLT + off0 + b0 + 1u]) : idx0;
        const ulong idx2 = (nb > 2u) ? (ulong(plan[G4_P_TOK + off0 + b0 + 2u]) * a.topk + plan[G4_P_SLT + off0 + b0 + 2u]) : idx0;
        const ulong idx3 = (nb > 3u) ? (ulong(plan[G4_P_TOK + off0 + b0 + 3u]) * a.topk + plan[G4_P_SLT + off0 + b0 + 3u]) : idx0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint c32 = rl; c32 < nc32; c32 += 8u) {
            const uint k0 = c32 << 5;
            const uint g  = k0 >> a.group_shift;
            const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
            const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
            float4 wv[8];
            g4_mlx_unpack32<BITS>(wr, c32, wv);
            #define G4_MOE_DN_DOT(IDX, ACC) { \
                device const float4* xp = (device const float4*)(moe_h + IDX * a.n_ff_exp + k0); \
                float qx = 0.0f, sx = 0.0f; \
                for (int j = 0; j < 8; ++j) { \
                    const float4 xv = xp[j]; \
                    qx += dot(wv[j], xv); sx += (xv.x + xv.y) + (xv.z + xv.w); \
                } \
                ACC = fma(sc, qx, fma(bi, sx, ACC)); \
            }
            G4_MOE_DN_DOT(idx0, a0)
            if (nb > 1u) G4_MOE_DN_DOT(idx1, a1)
            if (nb > 2u) G4_MOE_DN_DOT(idx2, a2)
            if (nb > 3u) G4_MOE_DN_DOT(idx3, a3)
            #undef G4_MOE_DN_DOT
        }
        a0 = g4_lane_sum<8>(a0);
        if (rl == 0u) moe_ye[idx0 * a.n_embd + row] = a0;
        if (nb > 1u) {
            a1 = g4_lane_sum<8>(a1);
            if (rl == 0u) moe_ye[idx1 * a.n_embd + row] = a1;
        }
        if (nb > 2u) {
            a2 = g4_lane_sum<8>(a2);
            if (rl == 0u) moe_ye[idx2 * a.n_embd + row] = a2;
        }
        if (nb > 3u) {
            a3 = g4_lane_sum<8>(a3);
            if (rl == 0u) moe_ye[idx3 * a.n_embd + row] = a3;
        }
    }
}

// Flat coalesced MLX Affine -> FP16 dequant (1 thread = 16 elements, feeds Metal 4 NAX/MPP fnx_mpp_*)
template <int BITS>
kernel void g4_mlx_dq_f16_t(device const uint* W      [[buffer(0)]],
                            device const ushort* S    [[buffer(1)]],
                            device const ushort* B    [[buffer(2)]],
                            device half* out          [[buffer(3)]],
                            constant G4MlxArgs& a     [[buffer(4)]],
                            uint gid                  [[thread_position_in_grid]]) {
    const uint u16_per_row = a.n_in >> 4;
    const uint tot_u16 = a.n_out * u16_per_row;
    if (gid >= tot_u16) return;
    const uint row   = gid / u16_per_row;
    const uint col16 = gid - row * u16_per_row;
    const uint g     = (col16 << 4) >> a.group_shift;
    const float sc   = g4_mlx_sb(S[ulong(row) * a.sb_row_u16 + g], a.sb_is_f16);
    const float bi   = g4_mlx_sb(B[ulong(row) * a.sb_row_u16 + g], a.sb_is_f16);
    half4 vals[4];
    g4_mlx_unpack16_h4<BITS>(W + ulong(row) * a.w_row_u32, col16, sc, bi, vals);
    device half4* dst = (device half4*)(out + ulong(gid) * 16ul);
    #pragma unroll
    for (int k = 0; k < 4; ++k) dst[k] = vals[k];
}

// GPU MLX Affine embedding lookup -> FP32 (1 thread = 16 elements)
template <int BITS>
kernel void g4_mlx_embed_t(device const uint* W        [[buffer(0)]],
                           device const ushort* S      [[buffer(1)]],
                           device const ushort* B      [[buffer(2)]],
                           device const int* tokens    [[buffer(3)]],
                           device float* out           [[buffer(4)]],
                           constant G4MlxEmbedArgs& a  [[buffer(5)]],
                           uint gid                    [[thread_position_in_grid]]) {
    const uint u16_per_tok = a.n_embd >> 4;
    const uint tot_u16 = a.n_tok * u16_per_tok;
    if (gid >= tot_u16) return;
    const uint t     = gid / u16_per_tok;
    const uint col16 = gid - t * u16_per_tok;
    const uint row   = uint(tokens[t]);
    const uint g     = (col16 << 4) >> a.group_shift;
    const float sc   = g4_mlx_sb(S[ulong(row) * a.sb_row_u16 + g], a.sb_is_f16) * a.scale;
    const float bi   = g4_mlx_sb(B[ulong(row) * a.sb_row_u16 + g], a.sb_is_f16) * a.scale;
    half4 raw[4];
    g4_mlx_unpack16_h4<BITS>(W + ulong(row) * a.w_row_u32, col16, 1.0f, 0.0f, raw);
    device float4* dst = (device float4*)(out + ulong(gid) * 16ul);
    #pragma unroll
    for (int k = 0; k < 4; ++k) dst[k] = fma(float4(raw[k]), sc, bi);
}

// Fused 4-row MLX hc_inject GEMM reading FP16 pf_.xnh ONCE across all 4 rows & 4 tokens/TG.
// Grid: (ceil(n_tok / 4), 1, 1), TG: (256, 1, 1)
template <int BITS>
kernel void g4_mlx_gr_inject4_f16_t(device const uint* W      [[buffer(0)]],
                                    device const ushort* S    [[buffer(1)]],
                                    device const ushort* B    [[buffer(2)]],
                                    device const half4* xh    [[buffer(3)]],
                                    device float* y           [[buffer(4)]],
                                    constant G4MlxArgs& a     [[buffer(5)]],
                                    uint tg                   [[threadgroup_position_in_grid]],
                                    ushort tid                [[thread_index_in_threadgroup]],
                                    ushort sg                 [[simdgroup_index_in_threadgroup]],
                                    ushort lane               [[thread_index_in_simdgroup]]) {
    threadgroup float red[8][16];
    const uint t0 = tg * 4u;
    if (t0 >= a.n_tok) return;
    const uint nt = min(4u, a.n_tok - t0);
    const uint nc32 = a.n_in >> 5;
    const uint xh4_stride = a.n_in >> 2;

    float acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[dt][r] = 0.0f;
    }

    for (uint c32 = uint(tid); c32 < nc32; c32 += 256u) {
        half4 xhv[4][8];
        float sx[4];
        #pragma unroll
        for (uint dt = 0u; dt < 4u; ++dt) {
            float s = 0.0f;
            if (dt < nt) {
                device const half4* xp = xh + ulong(t0 + dt) * xh4_stride + ulong(c32) * 8ul;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const half4 v = xp[j];
                    xhv[dt][j] = v;
                    const float4 fv = float4(v);
                    s += (fv.x + fv.y) + (fv.z + fv.w);
                }
            }
            sx[dt] = s;
        }
        const uint g = (c32 << 5) >> a.group_shift;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float4 wv[8];
            g4_mlx_unpack32<BITS>(W + ulong(r) * a.w_row_u32, c32, wv);
            const float sc = g4_mlx_sb(S[ulong(r) * a.sb_row_u16 + g], a.sb_is_f16);
            const float bi = g4_mlx_sb(B[ulong(r) * a.sb_row_u16 + g], a.sb_is_f16);
            #pragma unroll
            for (uint dt = 0u; dt < 4u; ++dt) {
                if (dt < nt) {
                    float qx = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) qx += dot(wv[j], float4(xhv[dt][j]));
                    acc[dt][r] = fma(sc, qx, fma(bi, sx[dt], acc[dt][r]));
                }
            }
        }
    }

    #pragma unroll
    for (uint dt = 0u; dt < 4u; ++dt) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float s = simd_sum(acc[dt][r]);
            if (lane == 0) red[sg][dt * 4u + r] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint dt = uint(tid) >> 2;
        const uint r  = uint(tid) & 3u;
        if (dt < nt) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) sum += red[s][tid];
            y[ulong(t0 + dt) * 4ul + r] = sum;
        }
    }
}

// Skinny-N MLX GEMM reading FP16 xh directly (e.g. shexp_gate_inp [1, H] during prefill: 1 dispatch vs 128!).
// Grid: (ceil(n_tok / 4), n_out, 1), TG: (128, 1, 1) -> 100% lane utilization for n_in = 2048 (nc16 = 128)!
template <int BITS>
kernel void g4_mlx_gemm_skinny4_f16_t(device const uint* W      [[buffer(0)]],
                                      device const ushort* S    [[buffer(1)]],
                                      device const ushort* B    [[buffer(2)]],
                                      device const half4* xh    [[buffer(3)]],
                                      device float* y           [[buffer(4)]],
                                      constant G4MlxArgs& a     [[buffer(5)]],
                                      uint2 tg                  [[threadgroup_position_in_grid]],
                                      ushort tid                [[thread_index_in_threadgroup]],
                                      ushort sg                 [[simdgroup_index_in_threadgroup]],
                                      ushort lane               [[thread_index_in_simdgroup]]) {
    threadgroup float red[4][4];
    const uint t0  = tg.x * 4u;
    const uint row = tg.y;
    if (t0 >= a.n_tok || row >= a.n_out) return;
    const uint nt = min(4u, a.n_tok - t0);
    const uint nc16 = a.n_in >> 4;
    const uint xh4_stride = a.n_in >> 2;
    device const uint*   wr = W + ulong(row) * a.w_row_u32;
    device const ushort* sr = S + ulong(row) * a.sb_row_u16;
    device const ushort* br = B + ulong(row) * a.sb_row_u16;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint u16 = uint(tid); u16 < nc16; u16 += 128u) {
        const uint g = (u16 << 4) >> a.group_shift;
        const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
        const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
        half4 wv[4];
        g4_mlx_unpack16_h4<BITS>(wr, u16, sc, bi, wv);
        const ulong x_col = ulong(u16) * 4ul;
        {
            device const half4* xp = xh + ulong(t0) * xh4_stride + x_col;
            a0 += dot(float4(wv[0]), float4(xp[0])) + dot(float4(wv[1]), float4(xp[1])) +
                  dot(float4(wv[2]), float4(xp[2])) + dot(float4(wv[3]), float4(xp[3]));
        }
        if (nt > 1u) {
            device const half4* xp = xh + ulong(t0 + 1u) * xh4_stride + x_col;
            a1 += dot(float4(wv[0]), float4(xp[0])) + dot(float4(wv[1]), float4(xp[1])) +
                  dot(float4(wv[2]), float4(xp[2])) + dot(float4(wv[3]), float4(xp[3]));
        }
        if (nt > 2u) {
            device const half4* xp = xh + ulong(t0 + 2u) * xh4_stride + x_col;
            a2 += dot(float4(wv[0]), float4(xp[0])) + dot(float4(wv[1]), float4(xp[1])) +
                  dot(float4(wv[2]), float4(xp[2])) + dot(float4(wv[3]), float4(xp[3]));
        }
        if (nt > 3u) {
            device const half4* xp = xh + ulong(t0 + 3u) * xh4_stride + x_col;
            a3 += dot(float4(wv[0]), float4(xp[0])) + dot(float4(wv[1]), float4(xp[1])) +
                  dot(float4(wv[2]), float4(xp[2])) + dot(float4(wv[3]), float4(xp[3]));
        }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        red[sg][0] = a0; red[sg][1] = a1; red[sg][2] = a2; red[sg][3] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        y[ulong(t0 + uint(tid)) * a.n_out + row] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
    }
}

// Fused MLX mHC gr_down + SiLU(/hc) + cross-shard hc_inject (compile-time NT=1..4 zero-spill!).
// 2 rows/TG, 128 threads (2 SGs = 64 lanes/row) -> 130 TGs = 520 SGs saturating all cores.
// Grid: (ceil(n_out / 2), 1, 1), TG: (128, 1, 1)
// a.flags: bits 0..15 = hc_lr, bits 16..23 = hc
template <int BITS, int NT>
kernel void g4_mlx_gr_down_m_t(device const uint* W      [[buffer(0)]],
                               device const ushort* S    [[buffer(1)]],
                               device const ushort* B    [[buffer(2)]],
                               device const float* xn    [[buffer(3)]],
                               device float* lo          [[buffer(4)]],
                               device float* inject      [[buffer(5)]],
                               device const uint* Wi     [[buffer(6)]],
                               device const ushort* Si   [[buffer(7)]],
                               device const ushort* Bi   [[buffer(8)]],
                               constant G4MlxArgs& a     [[buffer(9)]],
                               uint tg                   [[threadgroup_position_in_grid]],
                               ushort sg                 [[simdgroup_index_in_threadgroup]],
                               ushort lane               [[thread_index_in_simdgroup]]) {
    threadgroup float red[2][NT];
    const uint local_r = uint(sg) >> 1;
    const uint sub_sg  = uint(sg) & 1u;
    const uint row     = tg * 2u + local_r;
    const uint hc_lr   = a.flags & 0xFFFFu;
    const uint hc      = (a.flags >> 16) & 0xFFu;
    const float inv_hc = 1.0f / float(hc);
    const uint nc32    = a.n_in >> 5;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if (row < a.n_out) {
        const bool is_inj = (row >= hc_lr);
        const uint lr     = is_inj ? (row - hc_lr) : row;
        device const uint*   wr = (is_inj ? Wi : W) + ulong(lr) * a.w_row_u32;
        device const ushort* sr = (is_inj ? Si : S) + ulong(lr) * a.sb_row_u16;
        device const ushort* br = (is_inj ? Bi : B) + ulong(lr) * a.sb_row_u16;
        if (NT == 1) {
            for (uint c32 = sub_sg * 32u + uint(lane); c32 < nc32; c32 += 64u) {
                const uint g = (c32 << 5) >> a.group_shift;
                g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, xn, c32 << 5, acc[0]);
            }
        } else {
            for (uint c32 = sub_sg * 32u + uint(lane); c32 < nc32; c32 += 64u) {
                const uint k0 = c32 << 5;
                const uint g  = k0 >> a.group_shift;
                const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
                const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
                float4 wv[8];
                g4_mlx_unpack32<BITS>(wr, c32, wv);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    device const float4* xp = (device const float4*)(xn + ulong(t) * a.n_in + k0);
                    float qx = 0.0f, sx = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 xv = xp[j];
                        qx += dot(wv[j], xv);
                        sx += (xv.x + xv.y) + (xv.z + xv.w);
                    }
                    acc[t] = fma(sc, qx, fma(bi, sx, acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = simd_sum(acc[t]);
        if (sub_sg == 1u && lane == 0) red[local_r][t] = acc[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sub_sg == 0u && lane == 0 && row < a.n_out) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float val = acc[t] + red[local_r][t];
            if (row < hc_lr) {
                const float z = val * inv_hc;
                lo[ulong(t) * hc_lr + row] = z / (1.0f + exp(-z));
            } else {
                inject[ulong(t) * hc + (row - hc_lr)] = val;
            }
        }
    }
}

// General M=1..8 Fused MLX mHC gr_down + SiLU(/hc) + cross-shard hc_inject (fallback for M=5..8 / rare bits)
template <int BITS>
kernel void g4_mlx_gr_down_t(device const uint* W      [[buffer(0)]],
                             device const ushort* S    [[buffer(1)]],
                             device const ushort* B    [[buffer(2)]],
                             device const float* xn    [[buffer(3)]],
                             device float* lo          [[buffer(4)]],
                             device float* inject      [[buffer(5)]],
                             device const uint* Wi     [[buffer(6)]],
                             device const ushort* Si   [[buffer(7)]],
                             device const ushort* Bi   [[buffer(8)]],
                             constant G4MlxArgs& a     [[buffer(9)]],
                             uint tg                   [[threadgroup_position_in_grid]],
                             ushort sg                 [[simdgroup_index_in_threadgroup]],
                             ushort lane               [[thread_index_in_simdgroup]]) {
    threadgroup float red[2][8];
    const uint local_r = uint(sg) >> 1;
    const uint sub_sg  = uint(sg) & 1u;
    const uint row     = tg * 2u + local_r;
    const uint hc_lr   = a.flags & 0xFFFFu;
    const uint hc      = (a.flags >> 16) & 0xFFu;
    const float inv_hc = 1.0f / float(hc);
    const uint nc32    = a.n_in >> 5;
    const uint M       = a.n_tok;

    if (M == 1u) {
        float acc = 0.0f;
        if (row < a.n_out) {
            const bool is_inj = (row >= hc_lr);
            const uint lr     = is_inj ? (row - hc_lr) : row;
            device const uint*   wr = (is_inj ? Wi : W) + ulong(lr) * a.w_row_u32;
            device const ushort* sr = (is_inj ? Si : S) + ulong(lr) * a.sb_row_u16;
            device const ushort* br = (is_inj ? Bi : B) + ulong(lr) * a.sb_row_u16;
            for (uint c32 = sub_sg * 32u + uint(lane); c32 < nc32; c32 += 64u) {
                const uint g = (c32 << 5) >> a.group_shift;
                g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, xn, c32 << 5, acc);
            }
        }
        acc = simd_sum(acc);
        if (sub_sg == 1u && lane == 0) red[local_r][0] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sub_sg == 0u && lane == 0 && row < a.n_out) {
            const float val = acc + red[local_r][0];
            if (row < hc_lr) {
                const float z = val * inv_hc;
                lo[row] = z / (1.0f + exp(-z));
            } else {
                inject[row - hc_lr] = val;
            }
        }
        return;
    }

    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (row < a.n_out) {
        const bool is_inj = (row >= hc_lr);
        const uint lr     = is_inj ? (row - hc_lr) : row;
        device const uint*   wr = (is_inj ? Wi : W) + ulong(lr) * a.w_row_u32;
        device const ushort* sr = (is_inj ? Si : S) + ulong(lr) * a.sb_row_u16;
        device const ushort* br = (is_inj ? Bi : B) + ulong(lr) * a.sb_row_u16;
        for (uint c32 = sub_sg * 32u + uint(lane); c32 < nc32; c32 += 64u) {
            const uint g = (c32 << 5) >> a.group_shift;
            const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
            const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
            float4 wv[8];
            g4_mlx_unpack32<BITS>(wr, c32, wv);
            const uint k0 = c32 << 5;
            for (uint t = 0u; t < M; ++t) {
                device const float4* xp = (device const float4*)(xn + ulong(t) * a.n_in + k0);
                float qx = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 xv = xp[j];
                    qx += dot(wv[j], xv);
                    sx += (xv.x + xv.y) + (xv.z + xv.w);
                }
                acc[t] = fma(sc, qx, fma(bi, sx, acc[t]));
            }
        }
    }
    for (uint t = 0u; t < M; ++t) {
        acc[t] = simd_sum(acc[t]);
        if (sub_sg == 1u && lane == 0) red[local_r][t] = acc[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sub_sg == 0u && lane == 0 && row < a.n_out) {
        for (uint t = 0u; t < M; ++t) {
            const float val = acc[t] + red[local_r][t];
            if (row < hc_lr) {
                const float z = val * inv_hc;
                lo[ulong(t) * hc_lr + row] = z / (1.0f + exp(-z));
            } else {
                inject[ulong(t) * hc + (row - hc_lr)] = val;
            }
        }
    }
}

// Compile-time NT (M=1..4) Zero-Spill Fused MLX mHC gr_up + sigmoid + stream mix (/hc) -> out_buf.
// ZERO barriers, ZERO TGSRAM, 100% lane utilization for hc_lr=256 (nc32=8 = 8 lanes/feature!).
// Grid: (ceil(n_embd / 16), 1, 1), TG: (128, 1, 1)
template <int BITS, int NT>
kernel void g4_mlx_gr_up_m_t(device const uint* W      [[buffer(0)]],
                             device const ushort* S    [[buffer(1)]],
                             device const ushort* B    [[buffer(2)]],
                             device const float* lo    [[buffer(3)]],
                             device const float* xn    [[buffer(4)]],
                             device float* mixed       [[buffer(5)]],
                             constant G4MlxArgs& a     [[buffer(6)]],
                             uint tg                   [[threadgroup_position_in_grid]],
                             ushort sg                 [[simdgroup_index_in_threadgroup]],
                             ushort lane               [[thread_index_in_simdgroup]]) {
    const uint d  = tg * 16u + uint(sg) * 4u + (uint(lane) >> 3);
    const uint rl = uint(lane) & 7u;
    if (d >= a.n_out) return;
    const uint hc = a.flags;
    const float inv_hc = 1.0f / float(hc);
    const uint nc32 = a.n_in >> 5;

    float mix[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) mix[t] = 0.0f;

    for (uint c = 0u; c < hc; ++c) {
        const uint row = c * a.n_out + d;
        device const uint*   wr = W + ulong(row) * a.w_row_u32;
        device const ushort* sr = S + ulong(row) * a.sb_row_u16;
        device const ushort* br = B + ulong(row) * a.sb_row_u16;
        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        if (NT == 1) {
            for (uint c32 = rl; c32 < nc32; c32 += 8u) {
                const uint g = (c32 << 5) >> a.group_shift;
                g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, lo, c32 << 5, acc[0]);
            }
        } else {
            for (uint c32 = rl; c32 < nc32; c32 += 8u) {
                const uint k0 = c32 << 5;
                const uint g  = k0 >> a.group_shift;
                const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
                const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
                float4 wv[8];
                g4_mlx_unpack32<BITS>(wr, c32, wv);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    device const float4* xp = (device const float4*)(lo + ulong(t) * a.n_in + k0);
                    float qx = 0.0f, sx = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float4 xv = xp[j];
                        qx += dot(wv[j], xv);
                        sx += (xv.x + xv.y) + (xv.z + xv.w);
                    }
                    acc[t] = fma(sc, qx, fma(bi, sx, acc[t]));
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float u = g4_lane_sum<8>(acc[t]);
            if (rl == 0u) {
                const float g = 1.0f / (1.0f + exp(-u));
                mix[t] = fma(xn[(ulong(t) * hc + c) * a.n_out + d], g, mix[t]);
            }
        }
    }
    if (rl == 0u) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) mixed[ulong(t) * a.n_out + d] = mix[t] * inv_hc;
    }
}

// General M=1..8 Fused MLX mHC gr_up + sigmoid + stream mix (/hc) -> out_buf (fallback for M=5..8 / rare bits)
template <int BITS>
kernel void g4_mlx_gr_up_t(device const uint* W      [[buffer(0)]],
                           device const ushort* S    [[buffer(1)]],
                           device const ushort* B    [[buffer(2)]],
                           device const float* lo    [[buffer(3)]],
                           device const float* xn    [[buffer(4)]],
                           device float* mixed       [[buffer(5)]],
                           constant G4MlxArgs& a     [[buffer(6)]],
                           uint tg                   [[threadgroup_position_in_grid]],
                           ushort sg                 [[simdgroup_index_in_threadgroup]],
                           ushort lane               [[thread_index_in_simdgroup]]) {
    const uint d  = tg * 16u + uint(sg) * 4u + (uint(lane) >> 3);
    const uint rl = uint(lane) & 7u;
    if (d >= a.n_out) return;
    const uint hc = a.flags;
    const float inv_hc = 1.0f / float(hc);
    const uint nc32 = a.n_in >> 5;
    const uint M = a.n_tok;

    if (M == 1u) {
        float m0 = 0.0f;
        for (uint c = 0u; c < hc; ++c) {
            const uint row = c * a.n_out + d;
            device const uint*   wr = W + ulong(row) * a.w_row_u32;
            device const ushort* sr = S + ulong(row) * a.sb_row_u16;
            device const ushort* br = B + ulong(row) * a.sb_row_u16;
            float acc = 0.0f;
            for (uint c32 = rl; c32 < nc32; c32 += 8u) {
                const uint g = (c32 << 5) >> a.group_shift;
                g4_mlx_dot32<BITS>(wr, c32, sr[g], br[g], a.sb_is_f16, lo, c32 << 5, acc);
            }
            const float u = g4_lane_sum<8>(acc);
            if (rl == 0u) {
                const float g = 1.0f / (1.0f + exp(-u));
                m0 = fma(xn[ulong(c) * a.n_out + d], g, m0);
            }
        }
        if (rl == 0u) mixed[d] = m0 * inv_hc;
        return;
    }

    float mix[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) mix[t] = 0.0f;
    for (uint c = 0u; c < hc; ++c) {
        const uint row = c * a.n_out + d;
        device const uint*   wr = W + ulong(row) * a.w_row_u32;
        device const ushort* sr = S + ulong(row) * a.sb_row_u16;
        device const ushort* br = B + ulong(row) * a.sb_row_u16;
        float acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (uint c32 = rl; c32 < nc32; c32 += 8u) {
            const uint g = (c32 << 5) >> a.group_shift;
            const float sc = g4_mlx_sb(sr[g], a.sb_is_f16);
            const float bi = g4_mlx_sb(br[g], a.sb_is_f16);
            float4 wv[8];
            g4_mlx_unpack32<BITS>(wr, c32, wv);
            const uint k0 = c32 << 5;
            for (uint t = 0u; t < M; ++t) {
                device const float4* xp = (device const float4*)(lo + ulong(t) * a.n_in + k0);
                float qx = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 xv = xp[j];
                    qx += dot(wv[j], xv);
                    sx += (xv.x + xv.y) + (xv.z + xv.w);
                }
                acc[t] = fma(sc, qx, fma(bi, sx, acc[t]));
            }
        }
        for (uint t = 0u; t < M; ++t) {
            const float u = g4_lane_sum<8>(acc[t]);
            if (rl == 0u) {
                const float g = 1.0f / (1.0f + exp(-u));
                mix[t] = fma(xn[(ulong(t) * hc + c) * a.n_out + d], g, mix[t]);
            }
        }
    }
    if (rl == 0u) {
        for (uint t = 0u; t < M; ++t) mixed[ulong(t) * a.n_out + d] = mix[t] * inv_hc;
    }
}

#define G4_MLX_INST(NAME, BITS) \
    template [[host_name("g4_mlx_gemv1_" #NAME)]]         kernel decltype(g4_mlx_gemv1_t<BITS>)           g4_mlx_gemv1_t<BITS>; \
    template [[host_name("g4_mlx_gemv1_s_" #NAME)]]       kernel decltype(g4_mlx_gemv1_s_t<BITS>)         g4_mlx_gemv1_s_t<BITS>; \
    template [[host_name("g4_mlx_gemv1_nr1_" #NAME)]]     kernel decltype(g4_mlx_gemv1_nr1_t<BITS>)       g4_mlx_gemv1_nr1_t<BITS>; \
    template [[host_name("g4_mlx_gemv_" #NAME)]]          kernel decltype(g4_mlx_gemv_batched_t<BITS>)    g4_mlx_gemv_batched_t<BITS>; \
    template [[host_name("g4_mlx_ffn_gu1_" #NAME)]]       kernel decltype(g4_mlx_ffn_gu1_t<BITS>)         g4_mlx_ffn_gu1_t<BITS>; \
    template [[host_name("g4_mlx_moe_gu1_" #NAME)]]       kernel decltype(g4_mlx_moe_gu1_t<BITS>)         g4_mlx_moe_gu1_t<BITS>; \
    template [[host_name("g4_mlx_moe_gu_" #NAME)]]        kernel decltype(g4_mlx_moe_gu_t<BITS>)          g4_mlx_moe_gu_t<BITS>; \
    template [[host_name("g4_mlx_moe_dn1_" #NAME)]]       kernel decltype(g4_mlx_moe_dn1_t<BITS>)         g4_mlx_moe_dn1_t<BITS>; \
    template [[host_name("g4_mlx_moe_dn_" #NAME)]]        kernel decltype(g4_mlx_moe_dn_t<BITS>)          g4_mlx_moe_dn_t<BITS>; \
    template [[host_name("g4_mlx_dq_f16_" #NAME)]]        kernel decltype(g4_mlx_dq_f16_t<BITS>)          g4_mlx_dq_f16_t<BITS>; \
    template [[host_name("g4_mlx_embed_" #NAME)]]         kernel decltype(g4_mlx_embed_t<BITS>)           g4_mlx_embed_t<BITS>; \
    template [[host_name("g4_mlx_gr_inject4_f16_" #NAME)]] kernel decltype(g4_mlx_gr_inject4_f16_t<BITS>) g4_mlx_gr_inject4_f16_t<BITS>; \
    template [[host_name("g4_mlx_gemm_skinny4_f16_" #NAME)]] kernel decltype(g4_mlx_gemm_skinny4_f16_t<BITS>) g4_mlx_gemm_skinny4_f16_t<BITS>; \
    template [[host_name("g4_mlx_gr_down_" #NAME)]]       kernel decltype(g4_mlx_gr_down_t<BITS>)         g4_mlx_gr_down_t<BITS>; \
    template [[host_name("g4_mlx_gr_up_" #NAME)]]         kernel decltype(g4_mlx_gr_up_t<BITS>)           g4_mlx_gr_up_t<BITS>;

#define G4_MLX_INST_M(NAME, BITS) \
    template [[host_name("g4_mlx_gemv2_" #NAME)]]         kernel decltype(g4_mlx_gemv_m_t<BITS, 2>)       g4_mlx_gemv_m_t<BITS, 2>; \
    template [[host_name("g4_mlx_gemv3_" #NAME)]]         kernel decltype(g4_mlx_gemv_m_t<BITS, 3>)       g4_mlx_gemv_m_t<BITS, 3>; \
    template [[host_name("g4_mlx_gemv4_" #NAME)]]         kernel decltype(g4_mlx_gemv_m_t<BITS, 4>)       g4_mlx_gemv_m_t<BITS, 4>; \
    template [[host_name("g4_mlx_gemv_s2_" #NAME)]]       kernel decltype(g4_mlx_gemv_s_m_t<BITS, 2>)     g4_mlx_gemv_s_m_t<BITS, 2>; \
    template [[host_name("g4_mlx_gemv_s3_" #NAME)]]       kernel decltype(g4_mlx_gemv_s_m_t<BITS, 3>)     g4_mlx_gemv_s_m_t<BITS, 3>; \
    template [[host_name("g4_mlx_gemv_s4_" #NAME)]]       kernel decltype(g4_mlx_gemv_s_m_t<BITS, 4>)     g4_mlx_gemv_s_m_t<BITS, 4>; \
    template [[host_name("g4_mlx_ffn_gu2_" #NAME)]]       kernel decltype(g4_mlx_ffn_gu_m_t<BITS, 2>)     g4_mlx_ffn_gu_m_t<BITS, 2>; \
    template [[host_name("g4_mlx_ffn_gu3_" #NAME)]]       kernel decltype(g4_mlx_ffn_gu_m_t<BITS, 3>)     g4_mlx_ffn_gu_m_t<BITS, 3>; \
    template [[host_name("g4_mlx_ffn_gu4_" #NAME)]]       kernel decltype(g4_mlx_ffn_gu_m_t<BITS, 4>)     g4_mlx_ffn_gu_m_t<BITS, 4>; \
    template [[host_name("g4_mlx_gr_down1_" #NAME)]]      kernel decltype(g4_mlx_gr_down_m_t<BITS, 1>)    g4_mlx_gr_down_m_t<BITS, 1>; \
    template [[host_name("g4_mlx_gr_down2_" #NAME)]]      kernel decltype(g4_mlx_gr_down_m_t<BITS, 2>)    g4_mlx_gr_down_m_t<BITS, 2>; \
    template [[host_name("g4_mlx_gr_down3_" #NAME)]]      kernel decltype(g4_mlx_gr_down_m_t<BITS, 3>)    g4_mlx_gr_down_m_t<BITS, 3>; \
    template [[host_name("g4_mlx_gr_down4_" #NAME)]]      kernel decltype(g4_mlx_gr_down_m_t<BITS, 4>)    g4_mlx_gr_down_m_t<BITS, 4>; \
    template [[host_name("g4_mlx_gr_up1_" #NAME)]]        kernel decltype(g4_mlx_gr_up_m_t<BITS, 1>)      g4_mlx_gr_up_m_t<BITS, 1>; \
    template [[host_name("g4_mlx_gr_up2_" #NAME)]]        kernel decltype(g4_mlx_gr_up_m_t<BITS, 2>)      g4_mlx_gr_up_m_t<BITS, 2>; \
    template [[host_name("g4_mlx_gr_up3_" #NAME)]]        kernel decltype(g4_mlx_gr_up_m_t<BITS, 3>)      g4_mlx_gr_up_m_t<BITS, 3>; \
    template [[host_name("g4_mlx_gr_up4_" #NAME)]]        kernel decltype(g4_mlx_gr_up_m_t<BITS, 4>)      g4_mlx_gr_up_m_t<BITS, 4>;

G4_MLX_INST(q2, 2)
G4_MLX_INST(q3, 3)
G4_MLX_INST(q4, 4)
G4_MLX_INST(q5, 5)
G4_MLX_INST(q6, 6)
G4_MLX_INST(q8, 8)
G4_MLX_INST_M(q4, 4)
G4_MLX_INST_M(q6, 6)
G4_MLX_INST_M(q8, 8)

// =================================================================================================
// 11. Universal Qwen 3.5 / 3.6 / 3.8 Helper Kernels (Gated Full Attention + Residual RMSNorm)
// =================================================================================================

// Fused x[t, :] += delta[t, :]; out[t, :] = rmsnorm(x[t, :], norm_w)
// Grid: (n_tok, 1, 1), Threads: (256, 1, 1)
kernel void q35_add_rmsnorm(device float* x            [[buffer(0)]],
                            device const float* delta  [[buffer(1)]],
                            device const float* norm_w [[buffer(2)]],
                            device float* out          [[buffer(3)]],
                            constant G4RmsArgs& a      [[buffer(4)]],
                            uint tg                    [[threadgroup_position_in_grid]],
                            ushort sg                  [[simdgroup_index_in_threadgroup]],
                            ushort lane                [[thread_index_in_simdgroup]],
                            ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint t = tg;
    if (t >= a.n_tok) return;
    const uint H  = a.n_embd;
    const uint H4 = H >> 2;
    const ulong off = ulong(t) * H;
    device float4* x4       = (device float4*)(x + off);
    device const float4* d4 = (device const float4*)(delta + off);
    device const float4* w4 = (device const float4*)norm_w;
    device float4* o4       = (device float4*)(out + off);

    threadgroup float sm[9];
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = x4[i] + d4[i];
        x4[i] = v;
        ss += dot(v, v);
    }
    const float inv = g4_tg_rms_inv(ss, H, a.eps, sg, lane, sm);
    for (uint i = tid; i < H4; i += 256u) {
        o4[i] = x4[i] * inv * w4[i];
    }
}

// Qwen 3.5/3.6/3.8 Full Attention Q/K/V Prep + Gate Split + Partial NeoX RoPE + 1/sqrt(D) Q Scale + KV Write
//   q_in:     [n_tok, n_head, 2, head_dim] (first head_dim = Q, second head_dim = output gate)
//   k_in:     [n_tok, n_head_kv, head_dim]
//   v_in:     [n_tok, n_head_kv, head_dim] (stored RAW — NO RMSNorm on V!)
//   q_out:    [n_tok, n_head, head_dim] FP32 (q_layout_pf==0) or [n_head, q_stride_pf, head_dim] FP16 (q_layout_pf==1)
//   gate_out: [n_tok, n_head, head_dim] FP32
// Grid: (n_head + 2*n_head_kv, q_layout_pf ? q_stride_pf : n_tok, 1), Threads: (256, 1, 1)
kernel void q35_qkv_prep_kv(device const float* q_in     [[buffer(0)]],
                            device const float* k_in     [[buffer(1)]],
                            device const float* v_in     [[buffer(2)]],
                            device const float* q_norm_w [[buffer(3)]],
                            device const float* k_norm_w [[buffer(4)]],
                            device const float* inv_freq [[buffer(5)]],
                            device float* q_out          [[buffer(6)]],
                            device uchar* kv_k           [[buffer(7)]],
                            device uchar* kv_v           [[buffer(8)]],
                            device half* kv_ksc          [[buffer(9)]],
                            device half* kv_vsc          [[buffer(10)]],
                            constant G4QkvArgs& a        [[buffer(11)]],
                            device float* gate_out       [[buffer(12)]],
                            uint2 tg                     [[threadgroup_position_in_grid]],
                            ushort sg                    [[simdgroup_index_in_threadgroup]],
                            ushort lane                  [[thread_index_in_simdgroup]],
                            ushort tid                   [[thread_index_in_threadgroup]]) {
    const uint hid = tg.x;
    const uint t   = tg.y;
    const uint hd  = a.head_dim;
    const bool is_q = (hid < a.n_head);
    if (t >= a.n_tok) {
        if (a.q_layout_pf && is_q && t < a.q_stride_pf) {
            device half* dst = ((device half*)q_out) + (ulong(hid) * a.q_stride_pf + t) * hd;
            for (uint i = tid; i < hd; i += 256u) dst[i] = 0.0h;
        }
        return;
    }
    const uint half_rot = a.n_rot >> 1;
    const uint pos = a.pos0 + t;

    threadgroup float sm[9];
    threadgroup float buf[512];

    const bool is_k = (!is_q && hid < a.n_head + a.n_head_kv);
    const uint kh   = is_q ? hid : (is_k ? (hid - a.n_head) : (hid - a.n_head - a.n_head_kv));

    if (is_q) {
        device const float* src = q_in + (ulong(t) * a.n_head + kh) * (2ul * hd);
        device float* gdst      = gate_out + (ulong(t) * a.n_head + kh) * hd;
        float ss = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            const float v = src[i];
            buf[i]  = v;
            gdst[i] = src[hd + i];
            ss = fma(v, v, ss);
        }
        const float inv = g4_tg_rms_inv(ss, hd, a.eps, sg, lane, sm);
        for (uint i = tid; i < hd; i += 256u) buf[i] = buf[i] * inv * q_norm_w[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < half_rot) {
            const float fr = inv_freq[tid];
            if (fr != 0.0f) {
                float c;
                const float s = sincos(float(pos) * fr, c);
                const float x0 = buf[tid];
                const float x1 = buf[tid + half_rot];
                buf[tid]            = fma(x0, c, -x1 * s);
                buf[tid + half_rot] = fma(x0, s,  x1 * c);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Pre-scale Q by 1/sqrt(head_dim) so g4_attn_decode / g4_attn_prefill (scale=1.0) compute exact scaled dot-product!
        const float q_scale = rsqrt(float(hd));
        if (a.q_layout_pf) {
            device half* dst = ((device half*)q_out) + (ulong(kh) * a.q_stride_pf + t) * hd;
            for (uint i = tid; i < hd; i += 256u) dst[i] = half(clamp(buf[i] * q_scale, -65500.0f, 65500.0f));
        } else {
            device float* dst = q_out + (ulong(t) * a.n_head + kh) * hd;
            for (uint i = tid; i < hd; i += 256u) dst[i] = buf[i] * q_scale;
        }
        return;
    }

    if (is_k) {
        device const float* src = k_in + (ulong(t) * a.n_head_kv + kh) * hd;
        float ss = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            const float v = src[i];
            buf[i] = v;
            ss = fma(v, v, ss);
        }
        const float inv = g4_tg_rms_inv(ss, hd, a.eps, sg, lane, sm);
        for (uint i = tid; i < hd; i += 256u) buf[i] = buf[i] * inv * k_norm_w[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < half_rot) {
            const float fr = inv_freq[tid];
            if (fr != 0.0f) {
                float c;
                const float s = sincos(float(pos) * fr, c);
                const float x0 = buf[tid];
                const float x1 = buf[tid + half_rot];
                buf[tid]            = fma(x0, c, -x1 * s);
                buf[tid + half_rot] = fma(x0, s,  x1 * c);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        device const float* src = v_in + (ulong(t) * a.n_head_kv + kh) * hd;
        for (uint i = tid; i < hd; i += 256u) buf[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong kv_head_idx = ulong(pos) * a.n_head_kv + kh;
    if (a.kv_bits == 16u) {
        device half* dst = (device half*)(is_k ? kv_k : kv_v) + kv_head_idx * hd;
        for (uint i = tid; i < hd; i += 256u) dst[i] = half(clamp(buf[i], -65500.0f, 65500.0f));
    } else {
        device char* qdst = (device char*)(is_k ? kv_k : kv_v) + kv_head_idx * hd;
        device half* sdst = (is_k ? kv_ksc : kv_vsc) + kv_head_idx * (hd >> 5);
        const uint n_blk = hd >> 5;
        for (uint b = sg; b < n_blk; b += 8u) {
            const float v = buf[b * 32u + lane];
            const float amax = simd_max(fabs(v));
            const float d  = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qdst[b * 32u + lane] = char(clamp(rint(v * id), -127.0f, 127.0f));
            if (lane == 0) sdst[b] = half(d);
        }
    }
}

// Elementwise in-place sigmoid output gate: attn_y[i] *= sigmoid(gate[i])
kernel void q35_attn_gate_mul(device float* attn_y     [[buffer(0)]],
                              device const float* gate [[buffer(1)]],
                              constant uint& n_elems   [[buffer(2)]],
                              uint gid                 [[thread_position_in_grid]]) {
    if (gid >= n_elems) return;
    const float g = gate[gid];
    attn_y[gid] *= (1.0f / (1.0f + exp(-g)));
}
