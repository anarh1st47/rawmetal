// shaders/blocks.metal - Universal v1.0 Modular Transformer Building-Block Kernels
// Reusable across Llama 3/4, Qwen 2/2.5/3/3-MoE, Mistral/Mixtral, DeepSeek-V2/V3/R1 (MLA + Group MoE),
// GLM-4/4-MoE, and any future architecture built on top of LinearOps.
// Metal 3.0+ (works across Apple7/M1 through Apple10/M5).

#include <metal_stdlib>
using namespace metal;

// Mirrors G4_P_* layout in shaders/gemma4.metal & shaders/flashnext_m4.metal (8192 work-item slots + 32768 pairs!)
#define BLK_P_NACT 0u
#define BLK_P_IGU  1u
#define BLK_P_IDN  4u
#define BLK_P_EID  8u
#define BLK_P_OFF  8200u
#define BLK_P_CNT  16392u
#define BLK_P_TOK  24584u
#define BLK_P_SLT  57352u

inline float blk_tg_rms_inv(float ss, uint n, float eps, ushort sg, ushort lane, threadgroup float* sm) {
    float s = simd_sum(ss);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sm[8] = rsqrt(t / float(n) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[8];
}

// =================================================================================================
// 1. Norms & Elementwise Ops
// =================================================================================================
struct BlkNormArgs {
    uint H;
    uint T;
    float eps;
    float scale;     // multiplicative scale (usually 1.0f)
    uint flags;      // bit 0: has_w, bit 1: add_one (w + 1.0f), bit 2: vec4 aligned
    uint src_stride; // 0 -> H (enables single-dispatch strided MLA kv_a_norm!)
    uint dst_stride; // 0 -> H
    uint pad;
};

kernel void blk_rmsnorm(device const float* x   [[buffer(0)]],
                        device const float* w   [[buffer(1)]],
                        device uchar* y_raw     [[buffer(2)]],
                        constant BlkNormArgs& a [[buffer(3)]],
                        uint tg                 [[threadgroup_position_in_grid]],
                        ushort sg               [[simdgroup_index_in_threadgroup]],
                        ushort lane             [[thread_index_in_simdgroup]],
                        ushort tid              [[thread_index_in_threadgroup]]) {
    if (tg >= a.T) return;
    const uint H = a.H;
    const uint s_str = a.src_stride ? a.src_stride : H;
    const uint d_str = a.dst_stride ? a.dst_stride : H;
    device const float* xp = x + ulong(tg) * s_str;
    const bool has_w   = (a.flags & 1u) != 0u;
    const bool add_one = (a.flags & 2u) != 0u;
    const bool vec4_ok = ((a.flags & 4u) != 0u) && ((H & 3u) == 0u) && ((s_str & 3u) == 0u) && ((d_str & 3u) == 0u);
    const bool out_f16 = (a.flags & 8u) != 0u;
    threadgroup float sm[9];

    if (vec4_ok && H <= 8192u) {
        // Single-pass register-resident float4 RMSNorm (eliminates 2nd DRAM read of x + optional direct FP16!)
        const uint n4 = H >> 2;
        device const float4* xp4 = (device const float4*)xp;
        device const float4* wp4 = (device const float4*)w;
        device float4* yp4f      = (device float4*)(((device float*)y_raw) + ulong(tg) * d_str);
        device half4*  yp4h      = (device half4*)(((device half*)y_raw) + ulong(tg) * d_str);
        float4 reg[8];
        float ss = 0.0f;
        uint it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 v = xp4[i];
            reg[it] = v;
            ss += dot(v, v);
        }
        const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
        it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 gw = has_w ? (add_one ? (wp4[i] + float4(1.0f)) : wp4[i]) : float4(1.0f);
            const float4 o  = reg[it] * inv * gw;
            if (out_f16) yp4h[i] = half4(clamp(o, -65500.0f, 65500.0f));
            else         yp4f[i] = o;
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        float v = xp[i];
        ss = fma(v, v, ss);
    }
    const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
    device float* ypf = ((device float*)y_raw) + ulong(tg) * d_str;
    device half*  yph = ((device half*)y_raw) + ulong(tg) * d_str;
    for (uint i = tid; i < H; i += 256u) {
        const float gw = has_w ? (add_one ? (w[i] + 1.0f) : w[i]) : 1.0f;
        const float o  = xp[i] * inv * gw;
        if (out_f16) yph[i] = half(clamp(o, -65500.0f, 65500.0f));
        else         ypf[i] = o;
    }
}

kernel void blk_add_rmsnorm(device float* x         [[buffer(0)]],
                            device const float* dx  [[buffer(1)]],
                            device const float* w   [[buffer(2)]],
                            device uchar* y_raw     [[buffer(3)]],
                            constant BlkNormArgs& a [[buffer(4)]],
                            uint tg                 [[threadgroup_position_in_grid]],
                            ushort sg               [[simdgroup_index_in_threadgroup]],
                            ushort lane             [[thread_index_in_simdgroup]],
                            ushort tid              [[thread_index_in_threadgroup]]) {
    if (tg >= a.T) return;
    const uint H = a.H;
    device float* xp        = x  + ulong(tg) * H;
    device const float* dxp = dx + ulong(tg) * H;
    const bool has_w   = (a.flags & 1u) != 0u;
    const bool add_one = (a.flags & 2u) != 0u;
    const bool vec4_ok = ((a.flags & 4u) != 0u) && ((H & 3u) == 0u);
    const bool out_f16 = (a.flags & 8u) != 0u;
    threadgroup float sm[9];

    if (vec4_ok && H <= 8192u) {
        const uint n4 = H >> 2;
        device float4* xp4        = (device float4*)xp;
        device const float4* dxp4 = (device const float4*)dxp;
        device const float4* wp4  = (device const float4*)w;
        device float4* yp4f       = (device float4*)(((device float*)y_raw) + ulong(tg) * H);
        device half4*  yp4h       = (device half4*)(((device half*)y_raw) + ulong(tg) * H);
        float4 reg[8];
        float ss = 0.0f;
        uint it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 v = xp4[i] + dxp4[i];
            xp4[i] = v;
            reg[it] = v;
            ss += dot(v, v);
        }
        const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
        it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 gw = has_w ? (add_one ? (wp4[i] + float4(1.0f)) : wp4[i]) : float4(1.0f);
            const float4 o  = reg[it] * inv * gw;
            if (out_f16) yp4h[i] = half4(clamp(o, -65500.0f, 65500.0f));
            else         yp4f[i] = o;
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        float v = xp[i] + dxp[i];
        xp[i] = v;
        ss = fma(v, v, ss);
    }
    const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
    device float* ypf = ((device float*)y_raw) + ulong(tg) * H;
    device half*  yph = ((device half*)y_raw) + ulong(tg) * H;
    for (uint i = tid; i < H; i += 256u) {
        const float gw = has_w ? (add_one ? (w[i] + 1.0f) : w[i]) : 1.0f;
        const float o  = xp[i] * inv * gw;
        if (out_f16) yph[i] = half(clamp(o, -65500.0f, 65500.0f));
        else         ypf[i] = o;
    }
}

kernel void blk_post_norm_add(device float* x         [[buffer(0)]],
                              device const float* dy  [[buffer(1)]],
                              device const float* w   [[buffer(2)]],
                              constant BlkNormArgs& a [[buffer(3)]],
                              uint tg                 [[threadgroup_position_in_grid]],
                              ushort sg               [[simdgroup_index_in_threadgroup]],
                              ushort lane             [[thread_index_in_simdgroup]],
                              ushort tid              [[thread_index_in_threadgroup]]) {
    if (tg >= a.T) return;
    const uint H = a.H;
    device float* xp        = x  + ulong(tg) * H;
    device const float* dyp = dy + ulong(tg) * H;
    const bool has_w   = (a.flags & 1u) != 0u;
    const bool add_one = (a.flags & 2u) != 0u;
    const bool vec4_ok = ((a.flags & 4u) != 0u) && ((H & 3u) == 0u);
    threadgroup float sm[9];

    if (vec4_ok && H <= 8192u) {
        const uint n4 = H >> 2;
        device float4* xp4        = (device float4*)xp;
        device const float4* dyp4 = (device const float4*)dyp;
        device const float4* wp4  = (device const float4*)w;
        float4 reg[8];
        float ss = 0.0f;
        uint it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 v = dyp4[i];
            reg[it] = v;
            ss += dot(v, v);
        }
        const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
        it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 gw = has_w ? (add_one ? (wp4[i] + float4(1.0f)) : wp4[i]) : float4(1.0f);
            xp4[i] += reg[it] * inv * gw;
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        float v = dyp[i];
        ss = fma(v, v, ss);
    }
    const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
    for (uint i = tid; i < H; i += 256u) {
        float gw = has_w ? (add_one ? (w[i] + 1.0f) : w[i]) : 1.0f;
        xp[i] += dyp[i] * inv * gw;
    }
}

// Fused Post-Norm Residual Add + Next Pre-Norm (Gemma 2/3 & GLM-4: cuts norm barriers in HALF!)
// Flags: bit0=has_w_post, bit1=add_one_post, bit2=vec4_ok, bit3=out_f16, bit4=has_w_next, bit5=add_one_next
kernel void blk_post_norm_add_rmsnorm(device float* x           [[buffer(0)]],
                                      device const float* dy    [[buffer(1)]],
                                      device const float* w_p   [[buffer(2)]],
                                      device const float* w_n   [[buffer(3)]],
                                      device uchar* y_raw       [[buffer(4)]],
                                      constant BlkNormArgs& a   [[buffer(5)]],
                                      uint tg                   [[threadgroup_position_in_grid]],
                                      ushort sg                 [[simdgroup_index_in_threadgroup]],
                                      ushort lane               [[thread_index_in_simdgroup]],
                                      ushort tid                [[thread_index_in_threadgroup]]) {
    if (tg >= a.T) return;
    const uint H = a.H;
    device float* xp        = x  + ulong(tg) * H;
    device const float* dyp = dy + ulong(tg) * H;
    const bool has_wp  = (a.flags & 1u) != 0u;
    const bool ao_p    = (a.flags & 2u) != 0u;
    const bool vec4_ok = ((a.flags & 4u) != 0u) && ((H & 3u) == 0u);
    const bool out_f16 = (a.flags & 8u) != 0u;
    const bool has_wn  = (a.flags & 16u) != 0u;
    const bool ao_n    = (a.flags & 32u) != 0u;
    threadgroup float sm[9];

    if (vec4_ok && H <= 8192u) {
        const uint n4 = H >> 2;
        device float4* xp4        = (device float4*)xp;
        device const float4* dyp4 = (device const float4*)dyp;
        device const float4* wpp4 = (device const float4*)w_p;
        device const float4* wnp4 = (device const float4*)w_n;
        device float4* yp4f       = (device float4*)(((device float*)y_raw) + ulong(tg) * H);
        device half4*  yp4h       = (device half4*)(((device half*)y_raw) + ulong(tg) * H);
        float4 reg[8];
        float ss1 = 0.0f;
        uint it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 v = dyp4[i];
            reg[it] = v;
            ss1 += dot(v, v);
        }
        const float inv1 = blk_tg_rms_inv(ss1, H, a.eps, sg, lane, sm);
        float ss2 = 0.0f;
        it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 gwp = has_wp ? (ao_p ? (wpp4[i] + float4(1.0f)) : wpp4[i]) : float4(1.0f);
            const float4 nx  = xp4[i] + reg[it] * inv1 * gwp;
            xp4[i]  = nx;
            reg[it] = nx;
            ss2 += dot(nx, nx);
        }
        const float inv2 = blk_tg_rms_inv(ss2, H, a.eps, sg, lane, sm) * a.scale;
        it = 0u;
        for (uint i = tid; i < n4; i += 256u, ++it) {
            const float4 gwn = has_wn ? (ao_n ? (wnp4[i] + float4(1.0f)) : wnp4[i]) : float4(1.0f);
            const float4 o   = reg[it] * inv2 * gwn;
            if (out_f16) yp4h[i] = half4(clamp(o, -65500.0f, 65500.0f));
            else         yp4f[i] = o;
        }
        return;
    }

    float ss1 = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float v = dyp[i];
        ss1 = fma(v, v, ss1);
    }
    const float inv1 = blk_tg_rms_inv(ss1, H, a.eps, sg, lane, sm);
    float ss2 = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float gwp = has_wp ? (ao_p ? (w_p[i] + 1.0f) : w_p[i]) : 1.0f;
        const float nx  = xp[i] + dyp[i] * inv1 * gwp;
        xp[i] = nx;
        ss2 = fma(nx, nx, ss2);
    }
    const float inv2 = blk_tg_rms_inv(ss2, H, a.eps, sg, lane, sm) * a.scale;
    device float* ypf = ((device float*)y_raw) + ulong(tg) * H;
    device half*  yph = ((device half*)y_raw) + ulong(tg) * H;
    for (uint i = tid; i < H; i += 256u) {
        const float gwn = has_wn ? (ao_n ? (w_n[i] + 1.0f) : w_n[i]) : 1.0f;
        const float o   = xp[i] * inv2 * gwn;
        if (out_f16) yph[i] = half(clamp(o, -65500.0f, 65500.0f));
        else         ypf[i] = o;
    }
}

struct BlkElemArgs {
    uint N;
    uint T;
    uint mode; // 0: SwiGLU, 1: GeGLU-tanh, 2: GeGLU-exact
    uint flags; // bit 0: vec4 aligned
};

kernel void blk_add_bias(device float* y         [[buffer(0)]],
                         device const float* b   [[buffer(1)]],
                         constant BlkElemArgs& a [[buffer(2)]],
                         uint gid                [[thread_position_in_grid]]) {
    if ((a.flags & 1u) != 0u) {
        const uint n4 = a.N >> 2;
        const uint tot4 = a.T * n4;
        if (gid >= tot4) return;
        ((device float4*)y)[gid] += ((device const float4*)b)[gid % n4];
        return;
    }
    const uint tot = a.T * a.N;
    if (gid >= tot) return;
    y[gid] += b[gid % a.N];
}

kernel void blk_add_inplace(device float* a         [[buffer(0)]],
                            device const float* b   [[buffer(1)]],
                            constant BlkElemArgs& p [[buffer(2)]],
                            uint gid                [[thread_position_in_grid]]) {
    if ((p.flags & 1u) != 0u) {
        const uint n4 = p.N >> 2;
        if (gid >= n4) return;
        ((device float4*)a)[gid] += ((device const float4*)b)[gid];
        return;
    }
    if (gid >= p.N) return;
    a[gid] += b[gid];
}

kernel void blk_ffn_act(device const float* g   [[buffer(0)]],
                        device const float* u   [[buffer(1)]],
                        device float* out       [[buffer(2)]],
                        constant BlkElemArgs& a [[buffer(3)]],
                        uint gid                [[thread_position_in_grid]]) {
    if ((a.flags & 1u) != 0u) {
        const uint n4 = a.N >> 2;
        if (gid >= n4) return;
        const float4 x = ((device const float4*)g)[gid];
        const float4 uv = ((device const float4*)u)[gid];
        float4 act;
        if (a.mode == 0u) {
            act = x / (float4(1.0f) + exp(-x));
        } else {
            const float4 k = clamp(float4(0.7978845608f) * (x + float4(0.044715f) * x * x * x), float4(-15.0f), float4(15.0f));
            act = float4(0.5f) * x * (float4(1.0f) + tanh(k));
        }
        ((device float4*)out)[gid] = act * uv;
        return;
    }
    if (gid >= a.N) return;
    const float x = g[gid];
    float act = 0.0f;
    if (a.mode == 0u) {
        act = x / (1.0f + exp(-x)); // SiLU
    } else if (a.mode == 1u) {
        const float k = clamp(0.7978845608f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
        act = 0.5f * x * (1.0f + tanh(k));
    } else {
        const float k = clamp(0.7978845608f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
        act = 0.5f * x * (1.0f + tanh(k));
    }
    out[gid] = act * u[gid];
}

// Vectorized in-place FP16 FFN activation: g[i] = act(g[i]) * u[i] (3x less DRAM traffic on Metal 4 prefill!)
kernel void blk_ffn_act_f16(device half4* g         [[buffer(0)]],
                            device const half4* u   [[buffer(1)]],
                            constant BlkElemArgs& a [[buffer(2)]],
                            uint gid                [[thread_position_in_grid]]) {
    const uint n4 = a.N >> 2;
    if (gid >= n4) return;
    const float4 x  = float4(g[gid]);
    const float4 uv = float4(u[gid]);
    float4 act;
    if (a.mode == 0u) {
        act = x / (float4(1.0f) + exp(-x));
    } else {
        const float4 k = clamp(float4(0.7978845608f) * (x + float4(0.044715f) * x * x * x), float4(-15.0f), float4(15.0f));
        act = float4(0.5f) * x * (float4(1.0f) + tanh(k));
    }
    g[gid] = half4(clamp(act * uv, -65500.0f, 65500.0f));
}

// =================================================================================================
// 2. Universal QKV Prep + RoPE (NoPE / NeoX / Interleaved) + FP16/Q8_0 KV Cache Write
// =================================================================================================
struct BlkQkvArgs {
    uint n_tok;
    uint pos0;
    uint n_head;
    uint n_head_kv;
    uint head_dim;      // Q/K head dim (<= 512)
    uint v_head_dim;    // V head dim (<= 512; usually == head_dim)
    uint rot_dim;       // <= head_dim, even
    uint rope_mode;     // 0: NoPE, 1: NeoX (i, i+rot/2), 2: Interleaved (2i, 2i+1)
    uint kv_cap;        // max_seq or swa_win
    uint kv_bits;       // 16 (FP16) or 8 (Q8_0)
    uint flags;         // bit0: q_bias, bit1: k_bias, bit2: v_bias, bit3: qk_norm, bit4: qk_add_one, bit5: qk_weightless
    float eps;
    float mscale;       // YaRN attention mscale (usually 1.0f)
    float attn_temp_scale;  // Llama-4 temperature tuning (0 = disabled)
    float attn_floor_scale; // Llama-4 floor_scale (e.g. 8192.0f)
    uint pad;
};

inline void blk_store_kv_row(threadgroup const float* buf,
                             uint dim,
                             uint kv_bits,
                             device uchar* kv_dst_base,
                             device half* kv_sc_base,
                             ulong row_idx,
                             ushort tid) {
    if (kv_bits == 16u) {
        device half* dst = ((device half*)kv_dst_base) + row_idx * dim;
        for (uint i = tid; i < dim; i += 256u) {
            dst[i] = half(clamp(buf[i], -65504.0f, 65504.0f));
        }
    } else {
        // Q8_0: 32-element blocks -> 1 int8 per elem + 1 half scale per 32 elems
        const uint nblk = dim >> 5;
        device char* dst = ((device char*)kv_dst_base) + row_idx * dim;
        device half* sc  = kv_sc_base + row_idx * nblk;
        if (tid < dim) {
            const uint blk = tid >> 5;
            const uint lane = tid & 31u;
            const float v = buf[tid];
            const float amax = simd_max(fabs(v));
            const float d = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst[tid] = char(clamp(rint(v * inv), -127.0f, 127.0f));
            if (lane == 0u) sc[blk] = half(d);
        }
        if (dim > 256u && tid + 256u < dim) {
            const uint i = tid + 256u;
            const uint blk = i >> 5;
            const uint lane = i & 31u;
            const float v = buf[i];
            const float amax = simd_max(fabs(v));
            const float d = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst[i] = char(clamp(rint(v * inv), -127.0f, 127.0f));
            if (lane == 0u) sc[blk] = half(d);
        }
    }
}

// Grid: (n_head + 2*n_head_kv, n_tok, 1), TG: (256, 1, 1)
kernel void blk_qkv_prep(device const float* q_in     [[buffer(0)]],
                         device const float* k_in     [[buffer(1)]],
                         device const float* v_in     [[buffer(2)]],
                         device const float* q_bias   [[buffer(3)]],
                         device const float* k_bias   [[buffer(4)]],
                         device const float* v_bias   [[buffer(5)]],
                         device const float* q_norm_w [[buffer(6)]],
                         device const float* k_norm_w [[buffer(7)]],
                         device const float* inv_freq [[buffer(8)]],
                         device float* q_out          [[buffer(9)]],
                         device uchar* kv_k           [[buffer(10)]],
                         device uchar* kv_v           [[buffer(11)]],
                         device half* kv_ksc          [[buffer(12)]],
                         device half* kv_vsc          [[buffer(13)]],
                         constant BlkQkvArgs& a       [[buffer(14)]],
                         uint2 tg                     [[threadgroup_position_in_grid]],
                         ushort sg                    [[simdgroup_index_in_threadgroup]],
                         ushort lane                  [[thread_index_in_simdgroup]],
                         ushort tid                   [[thread_index_in_threadgroup]]) {
    const uint hid = tg.x;
    const uint t   = tg.y;
    if (t >= a.n_tok) return;

    const bool is_q = (hid < a.n_head);
    const bool is_k = (!is_q && hid < a.n_head + a.n_head_kv);
    const uint h    = is_q ? hid : (is_k ? (hid - a.n_head) : (hid - a.n_head - a.n_head_kv));
    const uint pos  = a.pos0 + t;
    const uint slot = pos % a.kv_cap;

    threadgroup float sm[9];
    threadgroup float buf[512];

    if (is_q || is_k) {
        const uint hd = a.head_dim;
        const uint nh = is_q ? a.n_head : a.n_head_kv;
        device const float* src = (is_q ? q_in : k_in) + (ulong(t) * nh + h) * hd;
        const bool has_bias = is_q ? ((a.flags & 1u) != 0u) : ((a.flags & 2u) != 0u);
        device const float* bp = (is_q ? q_bias : k_bias) + ulong(h) * hd;
        float ss = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            float v = src[i] + (has_bias ? bp[i] : 0.0f);
            buf[i] = v;
            ss = fma(v, v, ss);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((a.flags & 8u) != 0u) {
            const float inv = blk_tg_rms_inv(ss, hd, a.eps, sg, lane, sm);
            device const float* nw = is_q ? q_norm_w : k_norm_w;
            const bool add1 = (a.flags & 16u) != 0u;
            const bool weightless = (a.flags & 32u) != 0u;
            for (uint i = tid; i < hd; i += 256u) {
                float gw = weightless ? 1.0f : (add1 ? (nw[i] + 1.0f) : nw[i]);
                buf[i] = buf[i] * inv * gw;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Apply RoPE
        const uint half_rot = a.rot_dim >> 1;
        if (a.rope_mode == 1u && half_rot > 0u) {
            // NeoX half-split: (i, i + half_rot)
            for (uint i = tid; i < half_rot; i += 256u) {
                const float ang = float(pos) * inv_freq[i];
                const float c = cos(ang) * a.mscale;
                const float s = sin(ang) * a.mscale;
                const float x0 = buf[i];
                const float x1 = buf[i + half_rot];
                buf[i]            = fma(x0, c, -x1 * s);
                buf[i + half_rot] = fma(x1, c,  x0 * s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (a.rope_mode == 2u && half_rot > 0u) {
            // Interleaved (LLaMA/GGML norm): (2i, 2i + 1)
            for (uint i = tid; i < half_rot; i += 256u) {
                const float ang = float(pos) * inv_freq[i];
                const float c = cos(ang) * a.mscale;
                const float s = sin(ang) * a.mscale;
                const float x0 = buf[2u * i];
                const float x1 = buf[2u * i + 1u];
                buf[2u * i]      = fma(x0, c, -x1 * s);
                buf[2u * i + 1u] = fma(x1, c,  x0 * s);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (is_q) {
            float q_mul = 1.0f;
            if (a.attn_temp_scale > 0.0f && a.attn_floor_scale > 0.0f) {
                q_mul = log(floor(float(pos + 1u) / a.attn_floor_scale) + 1.0f) * a.attn_temp_scale + 1.0f;
            }
            device float* qd = q_out + (ulong(t) * a.n_head + h) * hd;
            for (uint i = tid; i < hd; i += 256u) qd[i] = buf[i] * q_mul;
        } else {
            blk_store_kv_row(buf, hd, a.kv_bits, kv_k, kv_ksc, ulong(slot) * a.n_head_kv + h, tid);
        }
    } else {
        // V head
        const uint vd = a.v_head_dim;
        device const float* src = v_in + (ulong(t) * a.n_head_kv + h) * vd;
        const bool has_bias = (a.flags & 4u) != 0u;
        device const float* bp = v_bias + ulong(h) * vd;
        for (uint i = tid; i < vd; i += 256u) {
            buf[i] = src[i] + (has_bias ? bp[i] : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        blk_store_kv_row(buf, vd, a.kv_bits, kv_v, kv_vsc, ulong(slot) * a.n_head_kv + h, tid);
    }
}

// =================================================================================================
// 3. DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA) Q/K/V Assembly + Decoupled RoPE
// =================================================================================================
struct BlkMlaArgs {
    uint n_tok;
    uint pos0;
    uint n_head;
    uint qk_nope_dim;
    uint qk_rope_dim;
    uint v_dim;
    uint kv_lora_rank;
    uint rope_mode;   // 1: NeoX, 2: Interleaved (DeepSeek-V2/V3 uses interleaved!)
    uint kv_cap;
    uint kv_bits;
    float mscale;
    uint pad;
};

// Grid: (n_head, n_tok, 1), TG: (256, 1, 1)
// q_in:  [T, Hq, qk_nope + qk_rope]
// kv_b:  [T, Hq, qk_nope + v_dim]
// kv_a:  [T, kv_lora_rank + qk_rope]  (we read k_pe slice [kv_lora_rank .. kv_lora_rank + qk_rope))
kernel void blk_mla_prep(device const float* q_in     [[buffer(0)]],
                         device const float* kv_b     [[buffer(1)]],
                         device const float* kv_a     [[buffer(2)]],
                         device const float* inv_freq [[buffer(3)]],
                         device float* q_out          [[buffer(4)]],
                         device uchar* kv_k           [[buffer(5)]],
                         device uchar* kv_v           [[buffer(6)]],
                         device half* kv_ksc          [[buffer(7)]],
                         device half* kv_vsc          [[buffer(8)]],
                         constant BlkMlaArgs& a       [[buffer(9)]],
                         uint2 tg                     [[threadgroup_position_in_grid]],
                         ushort tid                   [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= a.n_head || t >= a.n_tok) return;

    const uint nope = a.qk_nope_dim;
    const uint rdim = a.qk_rope_dim;
    const uint kdim = nope + rdim;
    const uint vdim = a.v_dim;
    const uint half_rot = rdim >> 1;
    const uint pos = a.pos0 + t;
    const uint slot = pos % a.kv_cap;

    threadgroup float buf[512];

    // 1. Q = [q_nope, RoPE(q_pe)] -> q_out[t, h, 0..kdim)
    device const float* qs = q_in  + (ulong(t) * a.n_head + h) * kdim;
    device float* qd       = q_out + (ulong(t) * a.n_head + h) * kdim;
    for (uint i = tid; i < kdim; i += 256u) buf[i] = qs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.rope_mode == 1u) {
        for (uint i = tid; i < half_rot; i += 256u) {
            const float ang = float(pos) * inv_freq[i];
            const float c = cos(ang) * a.mscale, s = sin(ang) * a.mscale;
            const float x0 = buf[nope + i], x1 = buf[nope + i + half_rot];
            buf[nope + i]            = fma(x0, c, -x1 * s);
            buf[nope + i + half_rot] = fma(x1, c,  x0 * s);
        }
    } else if (a.rope_mode == 2u) {
        for (uint i = tid; i < half_rot; i += 256u) {
            const float ang = float(pos) * inv_freq[i];
            const float c = cos(ang) * a.mscale, s = sin(ang) * a.mscale;
            const float x0 = buf[nope + 2u * i], x1 = buf[nope + 2u * i + 1u];
            buf[nope + 2u * i]      = fma(x0, c, -x1 * s);
            buf[nope + 2u * i + 1u] = fma(x1, c,  x0 * s);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < kdim; i += 256u) qd[i] = buf[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. K = [k_nope, RoPE(k_pe)] -> kv_k[slot, h, 0..kdim)
    device const float* kvbp = kv_b + (ulong(t) * a.n_head + h) * (nope + vdim);
    device const float* kpep = kv_a + ulong(t) * (a.kv_lora_rank + rdim) + a.kv_lora_rank;
    for (uint i = tid; i < nope; i += 256u) buf[i] = kvbp[i];
    for (uint i = tid; i < rdim; i += 256u) buf[nope + i] = kpep[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.rope_mode == 1u) {
        for (uint i = tid; i < half_rot; i += 256u) {
            const float ang = float(pos) * inv_freq[i];
            const float c = cos(ang) * a.mscale, s = sin(ang) * a.mscale;
            const float x0 = buf[nope + i], x1 = buf[nope + i + half_rot];
            buf[nope + i]            = fma(x0, c, -x1 * s);
            buf[nope + i + half_rot] = fma(x1, c,  x0 * s);
        }
    } else if (a.rope_mode == 2u) {
        for (uint i = tid; i < half_rot; i += 256u) {
            const float ang = float(pos) * inv_freq[i];
            const float c = cos(ang) * a.mscale, s = sin(ang) * a.mscale;
            const float x0 = buf[nope + 2u * i], x1 = buf[nope + 2u * i + 1u];
            buf[nope + 2u * i]      = fma(x0, c, -x1 * s);
            buf[nope + 2u * i + 1u] = fma(x1, c,  x0 * s);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    blk_store_kv_row(buf, kdim, a.kv_bits, kv_k, kv_ksc, ulong(slot) * a.n_head + h, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. V -> kv_v[slot, h, 0..vdim)
    for (uint i = tid; i < vdim; i += 256u) buf[i] = kvbp[nope + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    blk_store_kv_row(buf, vdim, a.kv_bits, kv_v, kv_vsc, ulong(slot) * a.n_head + h, tid);
}

// =================================================================================================
// 4. Universal Causal Attention (Any k_dim <= 512, Any v_dim <= 512, GQA/MQA/SWA/MLA, FP16/Q8_0)
//    - Fast path A: Hardware Tiled simdgroup_half8x8 FlashAttention Prefill (n_tok >= 16)
//                   Instantiated for (64,64), (128,128), (192,128) MLA, and (256,256)!
//    - Fast path B: Vectorized Split-K FlashDecoding (n_tok <= 8, eff_seq >= 256)
//    - Fallback C:  Vectorized blk_attn_causal (short seq or exotic dims)
// =================================================================================================
struct BlkAttnArgs {
    uint n_tok;
    uint pos0;
    uint n_head;
    uint n_head_kv;
    uint k_dim;
    uint v_dim;
    uint kv_cap;
    uint swa_win;   // 0 = full causal, >0 = sliding window size
    uint kv_bits;   // 16 or 8
    float scale;    // 1/sqrt(k_dim) or MLA softmax_scale
    float softcap;  // 0 = disabled, >0 = softcap * tanh(score / softcap)
    uint n_part;    // Split-K partition count (0 for non-split kernels)
};

// Hardware Tiled simdgroup_half8x8 Causal/SWA FlashAttention Prefill:
//   - blk_attn_pf_mma_64_64:    BQ=32, BK=32, 4 SGs x 8 Q-rows, 8 Or regs/SG, 11.5 KB (<=16KB -> 2 TGs/core)
//   - blk_attn_pf_split_t:      Splits DV into 64-dim chunks across SGs -> ALWAYS ONLY 8 Or regs/SG (ZERO register spill!)
//       * (128,128): BQ=16, BK=32 (2 Q-tiles x 2 D-halves), 16.0 KB -> 2 TGs/core!
//       * (192,128): BQ=16, BK=16 (2 Q-tiles x 2 D-halves), 14.3 KB -> 2 TGs/core! (DeepSeek-V2/V3 MLA!)
//       * (256,256): BQ=8,  BK=16 (1 Q-tile  x 4 D-qtrs),   14.4 KB -> 2 TGs/core!
// Grid: ((n_tok + BQ - 1)/BQ, n_head, 1), TG: (128, 1, 1)
template <uint DK, uint DV, uint BK>
kernel void blk_attn_prefill_mma_t(device const float* q_in  [[buffer(0)]],
                                   device const uchar* kv_k  [[buffer(1)]],
                                   device const uchar* kv_v  [[buffer(2)]],
                                   device const half* kv_ksc [[buffer(3)]],
                                   device const half* kv_vsc [[buffer(4)]],
                                   device uchar* out_raw     [[buffer(5)]],
                                   constant BlkAttnArgs& a   [[buffer(6)]],
                                   uint2 tg                  [[threadgroup_position_in_grid]],
                                   ushort sg                 [[simdgroup_index_in_threadgroup]],
                                   ushort lane               [[thread_index_in_simdgroup]],
                                   ushort tid                [[thread_index_in_threadgroup]]) {
    constexpr uint DK_BLK   = DK >> 3;
    constexpr uint DV_BLK   = DV >> 3;
    constexpr uint BK_BLK   = BK >> 3;
    constexpr uint DK_STR   = ((DK & 31u) == 0u) ? (DK + 8u) : DK;
    constexpr uint DV_STR   = ((DV & 31u) == 0u) ? (DV + 8u) : DV;
    constexpr uint KV_STR   = (DK_STR >= DV_STR) ? DK_STR : DV_STR;
    constexpr uint P_STR    = BK + 4u;
    constexpr uint DK_V4    = DK >> 2;
    constexpr uint DV_V4    = DV >> 2;
    constexpr uint DK_NBLK  = DK >> 5;
    constexpr uint DV_NBLK  = DV >> 5;
    constexpr uint TOT_Q4   = 32u * DK_V4;
    constexpr uint TOT_K4   = BK * DK_V4;
    constexpr uint TOT_V4   = BK * DV_V4;
    constexpr float kLog2E  = 1.4426950408889634f;

    const uint n_q_tiles = (a.n_tok + 31u) >> 5;
    if (tg.x >= n_q_tiles || tg.y >= a.n_head) return;

    const uint q_tg = (n_q_tiles - 1u - tg.x) * 32u;
    const uint h    = tg.y;
    const uint gqa  = max(1u, a.n_head / a.n_head_kv);
    const uint kvh  = h / gqa;
    const uint q_sg = q_tg + uint(sg) * 8u;

    const uint qid = uint(lane) >> 2;
    const uint fm  = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    threadgroup half Q_s[32u * DK_STR];
    threadgroup half KV_s[BK * KV_STR];
    threadgroup half P_s[4][8][P_STR];

    for (uint idx = tid; idx < TOT_Q4; idx += 128u) {
        const uint qr = idx / DK_V4;
        const uint qc = idx - qr * DK_V4;
        const uint gt = q_tg + qr;
        half4 qh = half4(0.0h);
        if (gt < a.n_tok) {
            const float4 qf = *(device const float4*)(q_in + (ulong(gt) * a.n_head + h) * DK + (qc << 2));
            qh = half4(clamp(qf, -65504.0f, 65504.0f));
        }
        *(threadgroup half4*)(Q_s + qr * DK_STR + (qc << 2)) = qh;
    }

    const uint t_last    = min(q_tg + 31u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + q_tg;
    const uint q_pos_max = a.pos0 + t_last;
    const bool is_swa    = (a.swa_win > 0u);
    const uint kv_lo     = (is_swa && q_pos_min + 1u > a.swa_win) ? (q_pos_min + 1u - a.swa_win) : 0u;
    const uint kv_hi     = q_pos_max + 1u;
    const bool no_wrap   = (!is_swa) || (kv_hi <= a.kv_cap);

    const bool sg_valid      = (q_sg < a.n_tok);
    const bool sg_all_valid  = (q_sg + 8u <= a.n_tok);
    const uint sg_t_hi       = sg_valid ? min(q_sg + 7u, a.n_tok - 1u) : 0u;
    const uint sg_pos_lo     = a.pos0 + q_sg;
    const uint sg_pos_hi     = a.pos0 + sg_t_hi;
    const uint sg_win_lo_min = (sg_valid && is_swa && sg_pos_lo + 1u > a.swa_win) ? (sg_pos_lo + 1u - a.swa_win) : 0u;
    const uint sg_win_lo_max = (sg_valid && is_swa && sg_pos_hi + 1u > a.swa_win) ? (sg_pos_hi + 1u - a.swa_win) : 0u;

    const uint my_t      = q_sg + fm;
    const bool my_valid  = (my_t < a.n_tok);
    const uint my_pos    = a.pos0 + my_t;
    const uint my_win_lo = (my_valid && is_swa && my_pos + 1u > a.swa_win) ? (my_pos + 1u - a.swa_win) : 0u;

    simdgroup_float8x8 Or[DV_BLK];
    #pragma unroll
    for (uint d = 0u; d < DV_BLK; ++d) Or[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m_r = -INFINITY;
    float l_r = 0.0f;
    threadgroup const half* Qsg = Q_s + (uint(sg) * 8u) * DK_STR;
    const bool has_softcap  = (a.softcap > 0.0f);
    const float inv_softcap = has_softcap ? (1.0f / a.softcap) : 0.0f;
    const float scale_l2    = a.scale * kLog2E;

    device const half* kv_k16 = (device const half*)kv_k;
    device const char* kv_k8  = (device const char*)kv_k;
    device const half* kv_v16 = (device const half*)kv_v;
    device const char* kv_v8  = (device const char*)kv_v;

    for (uint k0 = kv_lo; k0 < kv_hi; k0 += BK) {
        if (k0 > kv_lo) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (a.kv_bits == 16u) {
            for (uint idx = tid; idx < TOT_K4; idx += 128u) {
                const uint kr = idx / DK_V4, kc = idx - kr * DK_V4, p = k0 + kr;
                half4 kh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    kh = *(device const half4*)(kv_k16 + row_idx * DK + (kc << 2));
                }
                *(threadgroup half4*)(KV_s + kr * KV_STR + (kc << 2)) = kh;
            }
        } else {
            for (uint idx = tid; idx < TOT_K4; idx += 128u) {
                const uint kr = idx / DK_V4, kc = idx - kr * DK_V4, p = k0 + kr;
                half4 kh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    const char4 q4 = *(device const char4*)(kv_k8 + row_idx * DK + (kc << 2));
                    kh = half4(q4) * kv_ksc[row_idx * DK_NBLK + (kc >> 3)];
                }
                *(threadgroup half4*)(KV_s + kr * KV_STR + (kc << 2)) = kh;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool sg_active = sg_valid && (k0 <= sg_pos_hi) && (k0 + BK > sg_win_lo_min);
        simdgroup_float8x8 S[BK_BLK];
        if (sg_active) {
            #pragma unroll
            for (uint m = 0u; m < BK_BLK; ++m) S[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0u; d < DK_BLK; ++d) {
                simdgroup_half8x8 qa, Kt;
                simdgroup_load(qa, Qsg + d * 8u, DK_STR);
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    simdgroup_load(Kt, KV_s + (m * 8u) * KV_STR + d * 8u, KV_STR, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S[m], qa, Kt, S[m]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (a.kv_bits == 16u) {
            for (uint idx = tid; idx < TOT_V4; idx += 128u) {
                const uint vr = idx / DV_V4, vc = idx - vr * DV_V4, p = k0 + vr;
                half4 vh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    vh = *(device const half4*)(kv_v16 + row_idx * DV + (vc << 2));
                }
                *(threadgroup half4*)(KV_s + vr * KV_STR + (vc << 2)) = vh;
            }
        } else {
            for (uint idx = tid; idx < TOT_V4; idx += 128u) {
                const uint vr = idx / DV_V4, vc = idx - vr * DV_V4, p = k0 + vr;
                half4 vh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    const char4 q4 = *(device const char4*)(kv_v8 + row_idx * DV + (vc << 2));
                    vh = half4(q4) * kv_vsc[row_idx * DV_NBLK + (vc >> 3)];
                }
                *(threadgroup half4*)(KV_s + vr * KV_STR + (vc << 2)) = vh;
            }
        }

        float al = 1.0f;
        if (sg_active) {
            const bool interior = sg_all_valid && (k0 + BK <= sg_pos_lo + 1u) && (!is_swa || k0 >= sg_win_lo_max);
            float sv[BK_BLK * 2u];
            float lm = -INFINITY;
            if (interior && !has_softcap) {
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    const float v0 = S[m].thread_elements()[0] * scale_l2;
                    const float v1 = S[m].thread_elements()[1] * scale_l2;
                    sv[m * 2u] = v0; sv[m * 2u + 1u] = v1;
                    lm = max(lm, max(v0, v1));
                }
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                const float mo = m_r, mn = max(mo, lm);
                al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                float ls = 0.0f;
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    const float pp0 = exp2(sv[m * 2u] - mn), pp1 = exp2(sv[m * 2u + 1u] - mn);
                    ls += pp0 + pp1;
                    *(threadgroup half2*)(&P_s[sg][fm][m * 8u + fn]) = half2(pp0, pp1);
                }
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls);
                m_r = mn;
            } else {
                bool ok[BK_BLK * 2u];
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    const uint p0 = k0 + m * 8u + fn, p1 = p0 + 1u;
                    const bool o0 = my_valid && (p0 <= my_pos) && (p0 >= my_win_lo) && (p0 < kv_hi);
                    const bool o1 = my_valid && (p1 <= my_pos) && (p1 >= my_win_lo) && (p1 < kv_hi);
                    ok[m * 2u] = o0; ok[m * 2u + 1u] = o1;
                    float v0 = S[m].thread_elements()[0], v1 = S[m].thread_elements()[1];
                    if (has_softcap) {
                        v0 = a.softcap * precise::tanh((v0 * a.scale) * inv_softcap) * kLog2E;
                        v1 = a.softcap * precise::tanh((v1 * a.scale) * inv_softcap) * kLog2E;
                    } else { v0 *= scale_l2; v1 *= scale_l2; }
                    if (!o0) v0 = -INFINITY; if (!o1) v1 = -INFINITY;
                    sv[m * 2u] = v0; sv[m * 2u + 1u] = v1;
                    lm = max(lm, max(v0, v1));
                }
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                const float mo = m_r, mn = max(mo, lm);
                al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                float ls = 0.0f;
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    const float pp0 = ok[m * 2u] ? exp2(sv[m * 2u] - mn) : 0.0f;
                    const float pp1 = ok[m * 2u + 1u] ? exp2(sv[m * 2u + 1u] - mn) : 0.0f;
                    ls += pp0 + pp1;
                    *(threadgroup half2*)(&P_s[sg][fm][m * 8u + fn]) = half2(pp0, pp1);
                }
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls);
                m_r = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            if (simd_any(al != 1.0f)) {
                #pragma unroll
                for (uint d = 0u; d < DV_BLK; ++d) {
                    Or[d].thread_elements()[0] = (al == 0.0f) ? 0.0f : (Or[d].thread_elements()[0] * al);
                    Or[d].thread_elements()[1] = (al == 0.0f) ? 0.0f : (Or[d].thread_elements()[1] * al);
                }
            }
            #pragma unroll
            for (uint jb = 0u; jb < BK_BLK; ++jb) {
                simdgroup_half8x8 Pm;
                simdgroup_load(Pm, &P_s[sg][0][jb * 8u], P_STR);
                #pragma unroll
                for (uint d = 0u; d < DV_BLK; ++d) {
                    simdgroup_half8x8 Vm;
                    simdgroup_load(Vm, KV_s + (jb * 8u) * KV_STR + d * 8u, KV_STR);
                    simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                }
            }
        }
    }

    if (my_valid) {
        const float inv_l = 1.0f / max(l_r, 1e-12f);
        const bool out_f16 = (a.n_part == 1u);
        const ulong base_o = (ulong(my_t) * a.n_head + h) * DV;
        device float* opf = ((device float*)out_raw) + base_o;
        device half*  oph = ((device half*)out_raw)  + base_o;
        #pragma unroll
        for (uint d = 0u; d < DV_BLK; ++d) {
            const float2 ov = float2(Or[d].thread_elements()[0], Or[d].thread_elements()[1]) * inv_l;
            if (out_f16) *(device half2*)(oph + d * 8u + fn)  = half2(clamp(ov, -65500.0f, 65500.0f));
            else         *(device float2*)(opf + d * 8u + fn) = ov;
        }
    }
}

// Zero-Spill Split-D FlashAttention Prefill: EVERY SG holds ONLY 8 FP32 simdgroup_float8x8 (64 V-dims = 16 regs!)
// TGSRAM <= 16.0 KB -> 2 TGs/core on Apple7-10!
// Supports (128,128,BQ=16,BK=32), (192,128,BQ=16,BK=16), and (256,256,BQ=8,BK=16)!
template <uint DK, uint DV, uint BQ, uint BK>
kernel void blk_attn_pf_split_t(device const float* q_in  [[buffer(0)]],
                                device const uchar* kv_k  [[buffer(1)]],
                                device const uchar* kv_v  [[buffer(2)]],
                                device const half* kv_ksc [[buffer(3)]],
                                device const half* kv_vsc [[buffer(4)]],
                                device uchar* out_raw     [[buffer(5)]],
                                constant BlkAttnArgs& a   [[buffer(6)]],
                                uint2 tg                  [[threadgroup_position_in_grid]],
                                ushort sg                 [[simdgroup_index_in_threadgroup]],
                                ushort lane               [[thread_index_in_simdgroup]],
                                ushort tid                [[thread_index_in_threadgroup]]) {
    constexpr uint N_Q      = BQ >> 3;        // 2 (BQ=16) or 1 (BQ=8)
    constexpr uint N_D      = 4u / N_Q;       // 2 (DV=128) or 4 (DV=256)
    constexpr uint DK_PART  = DK / N_D;       // 64 (128/2 or 256/4) or 96 (192/2)
    constexpr uint DK_PBLK  = DK_PART >> 3;   // 8 or 12
    constexpr uint BK_BLK   = BK >> 3;        // 2 (BK=16) or 4 (BK=32)
    constexpr uint DK_STR   = DK + 4u;        // bank-conflict-free & compact (132, 196, 260)!
    constexpr uint DV_STR   = DV + 4u;        // (132, 132, 260)
    constexpr uint KV_STR   = (DK_STR >= DV_STR) ? DK_STR : DV_STR;
    constexpr uint P_STR    = BK + 4u;        // (36 or 20)
    constexpr uint DK_V4    = DK >> 2;
    constexpr uint DV_V4    = DV >> 2;
    constexpr uint DK_NBLK  = DK >> 5;
    constexpr uint DV_NBLK  = DV >> 5;
    constexpr uint TOT_Q4   = BQ * DK_V4;
    constexpr uint TOT_K4   = BK * DK_V4;
    constexpr uint TOT_V4   = BK * DV_V4;
    constexpr float kLog2E  = 1.4426950408889634f;

    const uint n_q_tiles = (a.n_tok + BQ - 1u) / BQ;
    if (tg.x >= n_q_tiles || tg.y >= a.n_head) return;

    // Reverse tile scheduling for causal load balance
    const uint q_tg = (n_q_tiles - 1u - tg.x) * BQ;
    const uint h    = tg.y;
    const uint gqa  = max(1u, a.n_head / a.n_head_kv);
    const uint kvh  = h / gqa;

    const uint sg_q  = (N_Q == 1u) ? 0u : (uint(sg) >> 1);
    const uint sg_d  = (N_Q == 1u) ? uint(sg) : (uint(sg) & 1u);
    const uint q_sg  = q_tg + sg_q * 8u;
    const uint k_off = sg_d * DK_PART;
    const uint v_off = sg_d * 64u;

    const uint qid = uint(lane) >> 2;
    const uint fm  = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    // Compact <= 16.0 KB TGSRAM! Only (N_D - 1) non-zero sg_d slices store into sS!
    threadgroup half  Q_s[BQ * DK_STR];
    threadgroup half  KV_s[BK * KV_STR];
    threadgroup float sS[N_Q][N_D - 1u][8][BK];
    threadgroup half  sP[N_Q][8][P_STR];
    threadgroup float sA[N_Q][8];
    threadgroup float sL[N_Q][8];

    // Load Q[q_tg..q_tg+BQ-1] ONCE into Q_s
    for (uint idx = tid; idx < TOT_Q4; idx += 128u) {
        const uint qr = idx / DK_V4;
        const uint qc = idx - qr * DK_V4;
        const uint gt = q_tg + qr;
        half4 qh = half4(0.0h);
        if (gt < a.n_tok) {
            const float4 qf = *(device const float4*)(q_in + (ulong(gt) * a.n_head + h) * DK + (qc << 2));
            qh = half4(clamp(qf, -65504.0f, 65504.0f));
        }
        *(threadgroup half4*)(Q_s + qr * DK_STR + (qc << 2)) = qh;
    }

    const uint t_last    = min(q_tg + BQ - 1u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + q_tg;
    const uint q_pos_max = a.pos0 + t_last;
    const bool is_swa    = (a.swa_win > 0u);
    const uint kv_lo     = (is_swa && q_pos_min + 1u > a.swa_win) ? (q_pos_min + 1u - a.swa_win) : 0u;
    const uint kv_hi     = q_pos_max + 1u;
    const bool no_wrap   = (!is_swa) || (kv_hi <= a.kv_cap);

    const bool sg_valid      = (q_sg < a.n_tok);
    const bool sg_all_valid  = (q_sg + 8u <= a.n_tok);
    const uint sg_t_hi       = sg_valid ? min(q_sg + 7u, a.n_tok - 1u) : 0u;
    const uint sg_pos_lo     = a.pos0 + q_sg;
    const uint sg_pos_hi     = a.pos0 + sg_t_hi;
    const uint sg_win_lo_min = (sg_valid && is_swa && sg_pos_lo + 1u > a.swa_win) ? (sg_pos_lo + 1u - a.swa_win) : 0u;
    const uint sg_win_lo_max = (sg_valid && is_swa && sg_pos_hi + 1u > a.swa_win) ? (sg_pos_hi + 1u - a.swa_win) : 0u;

    const uint my_t      = q_sg + fm;
    const bool my_valid  = (my_t < a.n_tok);
    const uint my_pos    = a.pos0 + my_t;
    const uint my_win_lo = (my_valid && is_swa && my_pos + 1u > a.swa_win) ? (my_pos + 1u - a.swa_win) : 0u;

    // ONLY 8 FP32 simdgroup_float8x8 matrices = 16 FP32 regs/thread -> ZERO REGISTER SPILL!
    simdgroup_float8x8 O0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 O1 = O0, O2 = O0, O3 = O0, O4 = O0, O5 = O0, O6 = O0, O7 = O0;
    float m_r = -INFINITY;
    float l_r = 0.0f;
    if (tid < BQ) sL[tid >> 3][tid & 7u] = 0.0f;

    threadgroup const half* Qsg = Q_s + (sg_q * 8u) * DK_STR + k_off;
    const bool has_softcap  = (a.softcap > 0.0f);
    const float inv_softcap = has_softcap ? (1.0f / a.softcap) : 0.0f;
    const float scale_l2    = a.scale * kLog2E;

    device const half* kv_k16 = (device const half*)kv_k;
    device const char* kv_k8  = (device const char*)kv_k;
    device const half* kv_v16 = (device const half*)kv_v;
    device const char* kv_v8  = (device const char*)kv_v;

    for (uint k0 = kv_lo; k0 < kv_hi; k0 += BK) {
        if (k0 > kv_lo) threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load K[k0..k0+BK-1] into KV_s
        if (a.kv_bits == 16u) {
            for (uint idx = tid; idx < TOT_K4; idx += 128u) {
                const uint kr = idx / DK_V4, kc = idx - kr * DK_V4, p = k0 + kr;
                half4 kh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    kh = *(device const half4*)(kv_k16 + row_idx * DK + (kc << 2));
                }
                *(threadgroup half4*)(KV_s + kr * KV_STR + (kc << 2)) = kh;
            }
        } else {
            for (uint idx = tid; idx < TOT_K4; idx += 128u) {
                const uint kr = idx / DK_V4, kc = idx - kr * DK_V4, p = k0 + kr;
                half4 kh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    const char4 q4 = *(device const char4*)(kv_k8 + row_idx * DK + (kc << 2));
                    kh = half4(q4) * kv_ksc[row_idx * DK_NBLK + (kc >> 3)];
                }
                *(threadgroup half4*)(KV_s + kr * KV_STR + (kc << 2)) = kh;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool sg_active = sg_valid && (k0 <= sg_pos_hi) && (k0 + BK > sg_win_lo_min);

        // 1. Partial S = Q_slice * K_slice^T [8 x BK]
        simdgroup_float8x8 S[BK_BLK];
        if (sg_active) {
            #pragma unroll
            for (uint m = 0u; m < BK_BLK; ++m) S[m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0u; d < DK_PBLK; ++d) {
                simdgroup_half8x8 qa, Kt;
                simdgroup_load(qa, Qsg + d * 8u, DK_STR);
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    simdgroup_load(Kt, KV_s + (m * 8u) * KV_STR + k_off + d * 8u, KV_STR, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S[m], qa, Kt, S[m]);
                }
            }
            if (sg_d > 0u) {
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    *(threadgroup float2*)(&sS[sg_q][sg_d - 1u][fm][m * 8u + fn]) =
                        float2(S[m].thread_elements()[0], S[m].thread_elements()[1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[k0..k0+BK-1] into KV_s (overlaps with sg_d==0 online softmax!)
        if (a.kv_bits == 16u) {
            for (uint idx = tid; idx < TOT_V4; idx += 128u) {
                const uint vr = idx / DV_V4, vc = idx - vr * DV_V4, p = k0 + vr;
                half4 vh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    vh = *(device const half4*)(kv_v16 + row_idx * DV + (vc << 2));
                }
                *(threadgroup half4*)(KV_s + vr * KV_STR + (vc << 2)) = vh;
            }
        } else {
            for (uint idx = tid; idx < TOT_V4; idx += 128u) {
                const uint vr = idx / DV_V4, vc = idx - vr * DV_V4, p = k0 + vr;
                half4 vh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    const char4 q4 = *(device const char4*)(kv_v8 + row_idx * DV + (vc << 2));
                    vh = half4(q4) * kv_vsc[row_idx * DV_NBLK + (vc >> 3)];
                }
                *(threadgroup half4*)(KV_s + vr * KV_STR + (vc << 2)) = vh;
            }
        }

        // 2. sg_d == 0 reduces across N_D slices & computes exact FP32 online softmax -> sP[sg_q] & sA[sg_q]
        if (sg_active && sg_d == 0u) {
            const bool interior = sg_all_valid && (k0 + BK <= sg_pos_lo + 1u) && (!is_swa || k0 >= sg_win_lo_max);
            float sv[BK_BLK * 2u];
            float lm = -INFINITY;
            if (interior && !has_softcap) {
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    float2 v = float2(S[m].thread_elements()[0], S[m].thread_elements()[1]);
                    #pragma unroll
                    for (uint s = 0u; s < N_D - 1u; ++s) v += *(threadgroup float2*)(&sS[sg_q][s][fm][m * 8u + fn]);
                    v *= scale_l2;
                    sv[m * 2u] = v.x; sv[m * 2u + 1u] = v.y;
                    lm = max(lm, max(v.x, v.y));
                }
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                const float mo = m_r, mn = max(mo, lm);
                const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                float ls = 0.0f;
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    const float pp0 = exp2(sv[m * 2u] - mn), pp1 = exp2(sv[m * 2u + 1u] - mn);
                    ls += pp0 + pp1;
                    *(threadgroup half2*)(&sP[sg_q][fm][m * 8u + fn]) = half2(pp0, pp1);
                }
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls);
                m_r = mn;
                if (fn == 0u) { sA[sg_q][fm] = al; sL[sg_q][fm] = l_r; }
            } else {
                bool ok[BK_BLK * 2u];
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    const uint p0 = k0 + m * 8u + fn, p1 = p0 + 1u;
                    const bool o0 = my_valid && (p0 <= my_pos) && (p0 >= my_win_lo) && (p0 < kv_hi);
                    const bool o1 = my_valid && (p1 <= my_pos) && (p1 >= my_win_lo) && (p1 < kv_hi);
                    ok[m * 2u] = o0; ok[m * 2u + 1u] = o1;
                    float2 v = float2(S[m].thread_elements()[0], S[m].thread_elements()[1]);
                    #pragma unroll
                    for (uint s = 0u; s < N_D - 1u; ++s) v += *(threadgroup float2*)(&sS[sg_q][s][fm][m * 8u + fn]);
                    if (has_softcap) {
                        v.x = a.softcap * precise::tanh((v.x * a.scale) * inv_softcap) * kLog2E;
                        v.y = a.softcap * precise::tanh((v.y * a.scale) * inv_softcap) * kLog2E;
                    } else { v *= scale_l2; }
                    if (!o0) v.x = -INFINITY; if (!o1) v.y = -INFINITY;
                    sv[m * 2u] = v.x; sv[m * 2u + 1u] = v.y;
                    lm = max(lm, max(v.x, v.y));
                }
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                const float mo = m_r, mn = max(mo, lm);
                const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                float ls = 0.0f;
                #pragma unroll
                for (uint m = 0u; m < BK_BLK; ++m) {
                    const float pp0 = ok[m * 2u] ? exp2(sv[m * 2u] - mn) : 0.0f;
                    const float pp1 = ok[m * 2u + 1u] ? exp2(sv[m * 2u + 1u] - mn) : 0.0f;
                    ls += pp0 + pp1;
                    *(threadgroup half2*)(&sP[sg_q][fm][m * 8u + fn]) = half2(pp0, pp1);
                }
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls);
                m_r = mn;
                if (fn == 0u) { sA[sg_q][fm] = al; sL[sg_q][fm] = l_r; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. All N_D SGs rescale their 8 Or matrices & accumulate O += P * V_slice [8 x 64]
        if (sg_active) {
            const float al = sA[sg_q][fm];
            if (simd_any(al != 1.0f)) {
#define BLK_SC_O(O) \
    O.thread_elements()[0] = (al == 0.0f) ? 0.0f : (O.thread_elements()[0] * al); \
    O.thread_elements()[1] = (al == 0.0f) ? 0.0f : (O.thread_elements()[1] * al);
                BLK_SC_O(O0); BLK_SC_O(O1); BLK_SC_O(O2); BLK_SC_O(O3);
                BLK_SC_O(O4); BLK_SC_O(O5); BLK_SC_O(O6); BLK_SC_O(O7);
#undef BLK_SC_O
            }
            #pragma unroll
            for (uint jb = 0u; jb < BK_BLK; ++jb) {
                simdgroup_half8x8 Pm, Vm;
                simdgroup_load(Pm, &sP[sg_q][0][jb * 8u], P_STR);
                threadgroup const half* Vb = KV_s + (jb * 8u) * KV_STR + v_off;
                simdgroup_load(Vm, Vb +  0u, KV_STR); simdgroup_multiply_accumulate(O0, Pm, Vm, O0);
                simdgroup_load(Vm, Vb +  8u, KV_STR); simdgroup_multiply_accumulate(O1, Pm, Vm, O1);
                simdgroup_load(Vm, Vb + 16u, KV_STR); simdgroup_multiply_accumulate(O2, Pm, Vm, O2);
                simdgroup_load(Vm, Vb + 24u, KV_STR); simdgroup_multiply_accumulate(O3, Pm, Vm, O3);
                simdgroup_load(Vm, Vb + 32u, KV_STR); simdgroup_multiply_accumulate(O4, Pm, Vm, O4);
                simdgroup_load(Vm, Vb + 40u, KV_STR); simdgroup_multiply_accumulate(O5, Pm, Vm, O5);
                simdgroup_load(Vm, Vb + 48u, KV_STR); simdgroup_multiply_accumulate(O6, Pm, Vm, O6);
                simdgroup_load(Vm, Vb + 56u, KV_STR); simdgroup_multiply_accumulate(O7, Pm, Vm, O7);
            }
        }
    }

    // 100% Register-Direct Epilogue (FP32 or direct FP16 when a.n_part == 1u!)
    if (my_valid) {
        const float inv_l = 1.0f / max(sL[sg_q][fm], 1e-12f);
        const bool out_f16 = (a.n_part == 1u);
        const ulong base_o = (ulong(my_t) * a.n_head + h) * DV + v_off;
        device float* opf = ((device float*)out_raw) + base_o;
        device half*  oph = ((device half*)out_raw)  + base_o;
#define BLK_ST_O(idx, O) do { \
    const float2 _ov = float2(O.thread_elements()[0], O.thread_elements()[1]) * inv_l; \
    if (out_f16) *(device half2*)(oph + 8u * (idx) + fn)  = half2(clamp(_ov, -65500.0f, 65500.0f)); \
    else         *(device float2*)(opf + 8u * (idx) + fn) = _ov; \
} while (0)
        BLK_ST_O(0, O0); BLK_ST_O(1, O1); BLK_ST_O(2, O2); BLK_ST_O(3, O3);
        BLK_ST_O(4, O4); BLK_ST_O(5, O5); BLK_ST_O(6, O6); BLK_ST_O(7, O7);
#undef BLK_ST_O
    }
}

template [[host_name("blk_attn_pf_mma_64_64")]]   kernel decltype(blk_attn_prefill_mma_t<64u,  64u,  32u>)       blk_attn_prefill_mma_t<64u,  64u,  32u>;
template [[host_name("blk_attn_pf_mma_128_128")]] kernel decltype(blk_attn_pf_split_t<128u, 128u, 16u, 32u>)     blk_attn_pf_split_t<128u, 128u, 16u, 32u>;
template [[host_name("blk_attn_pf_mma_192_128")]] kernel decltype(blk_attn_pf_split_t<192u, 128u, 16u, 16u>)     blk_attn_pf_split_t<192u, 128u, 16u, 16u>;
template [[host_name("blk_attn_pf_mma_256_256")]] kernel decltype(blk_attn_pf_split_t<256u, 256u,  8u, 16u>)     blk_attn_pf_split_t<256u, 256u,  8u, 16u>;

// Vectorized Split-K FlashDecoding Stage 1 (4 KB TGSRAM -> up to 8 TGs/core, saturates all GPU cores at long context!)
// Part buffer layout per (t, h, part): stride = (v_dim + 2) floats -> [0..v_dim-1]=O_part, [v_dim]=m, [v_dim+1]=l
// Grid: (n_head, n_tok, n_part), TG: (128, 1, 1)
kernel void blk_attn_decode_splitk(device const float* q_in  [[buffer(0)]],
                                   device const uchar* kv_k  [[buffer(1)]],
                                   device const uchar* kv_v  [[buffer(2)]],
                                   device const half* kv_ksc [[buffer(3)]],
                                   device const half* kv_vsc [[buffer(4)]],
                                   device float* part_buf    [[buffer(5)]],
                                   constant BlkAttnArgs& a   [[buffer(6)]],
                                   uint3 tg                  [[threadgroup_position_in_grid]],
                                   ushort sg                 [[simdgroup_index_in_threadgroup]],
                                   ushort lane               [[thread_index_in_simdgroup]],
                                   ushort tid                [[thread_index_in_threadgroup]]) {
    const uint h    = tg.x;
    const uint t    = tg.y;
    const uint part = tg.z;
    if (h >= a.n_head || t >= a.n_tok || part >= a.n_part) return;

    const uint kd    = a.k_dim;
    const uint vd    = a.v_dim;
    const uint pos_t = a.pos0 + t;
    const uint p_start = (a.swa_win > 0u && pos_t + 1u > a.swa_win) ? (pos_t + 1u - a.swa_win) : 0u;
    const uint n_keys  = pos_t + 1u - p_start;
    const uint chunk   = (n_keys + a.n_part - 1u) / a.n_part;
    const uint p0      = p_start + part * chunk;
    const uint p1      = min(p_start + n_keys, p0 + chunk);

    const ulong part_stride = ulong(vd) + 2ul;
    const ulong part_idx    = (ulong(t) * a.n_head + h) * a.n_part + part;
    device float* p_out     = part_buf + part_idx * part_stride;

    if (p0 >= p1) {
        if (tid == 0u) { p_out[vd] = -INFINITY; p_out[vd + 1u] = 0.0f; }
        return;
    }

    const uint gqa = max(1u, a.n_head / a.n_head_kv);
    const uint kvh = h / gqa;
    const uint k_nblk = kd >> 5;
    const uint v_nblk = vd >> 5;
    const bool k_vec4 = ((kd & 127u) == 0u);
    const bool k_vec2 = (!k_vec4 && (kd & 63u) == 0u);
    const bool v_vec4 = ((vd & 127u) == 0u);
    const bool v_vec2 = (!v_vec4 && (vd & 63u) == 0u);

    device const float* qp = q_in + (ulong(t) * a.n_head + h) * kd;
    float qr[16];
    const uint nk_s = (kd + 31u) >> 5;
    if (k_vec4) {
        const uint nk4 = kd >> 7;
        device const float4* qp4 = (device const float4*)qp;
        for (uint r = 0u; r < nk4; ++r) {
            const float4 qv = qp4[(r << 5) + lane];
            qr[r * 4u + 0u] = qv.x; qr[r * 4u + 1u] = qv.y; qr[r * 4u + 2u] = qv.z; qr[r * 4u + 3u] = qv.w;
        }
    } else if (k_vec2) {
        const uint nk2 = kd >> 6;
        device const float2* qp2 = (device const float2*)qp;
        for (uint r = 0u; r < nk2; ++r) {
            const float2 qv = qp2[(r << 5) + lane];
            qr[r * 2u + 0u] = qv.x; qr[r * 2u + 1u] = qv.y;
        }
    } else {
        for (uint r = 0u; r < nk_s; ++r) {
            const uint d = (r << 5) + lane;
            qr[r] = (d < kd) ? qp[d] : 0.0f;
        }
    }

    float acc[16];
    const uint nv_s = (vd + 31u) >> 5;
    for (uint r = 0u; r < nv_s; ++r) acc[r] = 0.0f;
    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    device const half* kv_k16 = (device const half*)kv_k;
    device const char* kv_k8  = (device const char*)kv_k;
    device const half* kv_v16 = (device const half*)kv_v;
    device const char* kv_v8  = (device const char*)kv_v;

    const bool no_wrap = (a.swa_win == 0u) || (p1 <= a.kv_cap);
    for (uint p = p0 + sg; p < p1; p += 4u) {
        const uint slot = no_wrap ? p : (p % a.kv_cap);
        const ulong row_idx = ulong(slot) * a.n_head_kv + kvh;
        float dot_v = 0.0f;
        if (a.kv_bits == 16u) {
            device const half* kp = kv_k16 + row_idx * kd;
            if (k_vec4) {
                const uint nk4 = kd >> 7;
                device const half4* kp4 = (device const half4*)kp;
                for (uint r = 0u; r < nk4; ++r) {
                    const float4 kv = float4(kp4[(r << 5) + lane]);
                    const float4 qv = float4(qr[r * 4u], qr[r * 4u + 1u], qr[r * 4u + 2u], qr[r * 4u + 3u]);
                    dot_v += dot(qv, kv);
                }
            } else if (k_vec2) {
                const uint nk2 = kd >> 6;
                device const half2* kp2 = (device const half2*)kp;
                for (uint r = 0u; r < nk2; ++r) {
                    const float2 kv = float2(kp2[(r << 5) + lane]);
                    const float2 qv = float2(qr[r * 2u], qr[r * 2u + 1u]);
                    dot_v += dot(qv, kv);
                }
            } else {
                for (uint r = 0u; r < nk_s; ++r) {
                    const uint d = (r << 5) + lane;
                    if (d < kd) dot_v = fma(qr[r], float(kp[d]), dot_v);
                }
            }
        } else {
            device const char* kp = kv_k8 + row_idx * kd;
            device const half* ks = kv_ksc + row_idx * k_nblk;
            if (k_vec4) {
                const uint nk4 = kd >> 7;
                device const char4* kp4 = (device const char4*)kp;
                for (uint r = 0u; r < nk4; ++r) {
                    const uint idx4 = (r << 5) + lane;
                    const float sc = float(ks[idx4 >> 3]);
                    const float4 kv = float4(kp4[idx4]) * sc;
                    const float4 qv = float4(qr[r * 4u], qr[r * 4u + 1u], qr[r * 4u + 2u], qr[r * 4u + 3u]);
                    dot_v += dot(qv, kv);
                }
            } else if (k_vec2) {
                const uint nk2 = kd >> 6;
                device const char2* kp2 = (device const char2*)kp;
                for (uint r = 0u; r < nk2; ++r) {
                    const uint idx2 = (r << 5) + lane;
                    const float sc = float(ks[idx2 >> 4]);
                    const float2 kv = float2(kp2[idx2]) * sc;
                    const float2 qv = float2(qr[r * 2u], qr[r * 2u + 1u]);
                    dot_v += dot(qv, kv);
                }
            } else {
                for (uint r = 0u; r < nk_s; ++r) {
                    const uint d = (r << 5) + lane;
                    if (d < kd) dot_v = fma(qr[r], float(kp[d]) * float(ks[r]), dot_v);
                }
            }
        }
        float score = simd_sum(dot_v) * a.scale;
        if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

        const float m_new = max(m_sg, score);
        const float alpha = isfinite(m_sg) ? exp(m_sg - m_new) : 0.0f;
        const float w     = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        m_sg = m_new;

        if (a.kv_bits == 16u) {
            device const half* vp = kv_v16 + row_idx * vd;
            if (v_vec4) {
                const uint nv4 = vd >> 7;
                device const half4* vp4 = (device const half4*)vp;
                for (uint r = 0u; r < nv4; ++r) {
                    const float4 vv = float4(vp4[(r << 5) + lane]);
                    acc[r * 4u + 0u] = fma(acc[r * 4u + 0u], alpha, w * vv.x);
                    acc[r * 4u + 1u] = fma(acc[r * 4u + 1u], alpha, w * vv.y);
                    acc[r * 4u + 2u] = fma(acc[r * 4u + 2u], alpha, w * vv.z);
                    acc[r * 4u + 3u] = fma(acc[r * 4u + 3u], alpha, w * vv.w);
                }
            } else if (v_vec2) {
                const uint nv2 = vd >> 6;
                device const half2* vp2 = (device const half2*)vp;
                for (uint r = 0u; r < nv2; ++r) {
                    const float2 vv = float2(vp2[(r << 5) + lane]);
                    acc[r * 2u + 0u] = fma(acc[r * 2u + 0u], alpha, w * vv.x);
                    acc[r * 2u + 1u] = fma(acc[r * 2u + 1u], alpha, w * vv.y);
                }
            } else {
                for (uint r = 0u; r < nv_s; ++r) {
                    const uint d = (r << 5) + lane;
                    const float vv = (d < vd) ? float(vp[d]) : 0.0f;
                    acc[r] = fma(acc[r], alpha, w * vv);
                }
            }
        } else {
            device const char* vp = kv_v8 + row_idx * vd;
            device const half* vs = kv_vsc + row_idx * v_nblk;
            if (v_vec4) {
                const uint nv4 = vd >> 7;
                device const char4* vp4 = (device const char4*)vp;
                for (uint r = 0u; r < nv4; ++r) {
                    const uint idx4 = (r << 5) + lane;
                    const float ws = w * float(vs[idx4 >> 3]);
                    const float4 vv = float4(vp4[idx4]);
                    acc[r * 4u + 0u] = fma(acc[r * 4u + 0u], alpha, ws * vv.x);
                    acc[r * 4u + 1u] = fma(acc[r * 4u + 1u], alpha, ws * vv.y);
                    acc[r * 4u + 2u] = fma(acc[r * 4u + 2u], alpha, ws * vv.z);
                    acc[r * 4u + 3u] = fma(acc[r * 4u + 3u], alpha, ws * vv.w);
                }
            } else if (v_vec2) {
                const uint nv2 = vd >> 6;
                device const char2* vp2 = (device const char2*)vp;
                for (uint r = 0u; r < nv2; ++r) {
                    const uint idx2 = (r << 5) + lane;
                    const float ws = w * float(vs[idx2 >> 4]);
                    const float2 vv = float2(vp2[idx2]);
                    acc[r * 2u + 0u] = fma(acc[r * 2u + 0u], alpha, ws * vv.x);
                    acc[r * 2u + 1u] = fma(acc[r * 2u + 1u], alpha, ws * vv.y);
                }
            } else {
                for (uint r = 0u; r < nv_s; ++r) {
                    const uint d = (r << 5) + lane;
                    const float vv = (d < vd) ? (float(vp[d]) * float(vs[r])) : 0.0f;
                    acc[r] = fma(acc[r], alpha, w * vv);
                }
            }
        }
    }

    // 4 KB TGSRAM merge across the 4 SGs (supports up to v_dim=512 in two 256-float passes!)
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    if (lane == 0u) {
        sm_m[sg] = m_sg;
        sm_l[sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float m_all = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
    const float w0 = isfinite(sm_m[0]) ? exp(sm_m[0] - m_all) : 0.0f;
    const float w1 = isfinite(sm_m[1]) ? exp(sm_m[1] - m_all) : 0.0f;
    const float w2 = isfinite(sm_m[2]) ? exp(sm_m[2] - m_all) : 0.0f;
    const float w3 = isfinite(sm_m[3]) ? exp(sm_m[3] - m_all) : 0.0f;
    const float l_all = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
    if (tid == 0u) {
        p_out[vd]      = m_all;
        p_out[vd + 1u] = l_all;
    }

    for (uint base = 0u; base < vd; base += 256u) {
        const uint lim = min(256u, vd - base);
        if (v_vec4) {
            const uint r_lo = base >> 7;
            const uint r_hi = min(vd >> 7, r_lo + 2u);
            for (uint r = r_lo; r < r_hi; ++r) {
                const uint ld = (((r - r_lo) << 5) + lane) << 2;
                sm_o[sg][ld + 0u] = acc[r * 4u + 0u];
                sm_o[sg][ld + 1u] = acc[r * 4u + 1u];
                sm_o[sg][ld + 2u] = acc[r * 4u + 2u];
                sm_o[sg][ld + 3u] = acc[r * 4u + 3u];
            }
        } else if (v_vec2) {
            const uint r_lo = base >> 6;
            const uint r_hi = min(vd >> 6, r_lo + 4u);
            for (uint r = r_lo; r < r_hi; ++r) {
                const uint ld = (((r - r_lo) << 5) + lane) << 1;
                sm_o[sg][ld + 0u] = acc[r * 2u + 0u];
                sm_o[sg][ld + 1u] = acc[r * 2u + 1u];
            }
        } else {
            const uint r_lo = base >> 5;
            const uint r_hi = min(nv_s, r_lo + 8u);
            for (uint r = r_lo; r < r_hi; ++r) {
                const uint ld = ((r - r_lo) << 5) + lane;
                if (ld < lim) sm_o[sg][ld] = acc[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ld = tid; ld < lim; ld += 128u) {
            p_out[base + ld] = sm_o[0][ld] * w0 + sm_o[1][ld] * w1 + sm_o[2][ld] * w2 + sm_o[3][ld] * w3;
        }
        if (base + 256u < vd) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// GQA-Grouped Split-K FlashDecoding Stage 1 (kd=128, vd=128, GQA in {2,3,4}):
// Loads each K and V row ONCE per KV head and updates all GQA Q-heads in registers -> 2-4x less KV DRAM traffic!
// Grid: (n_head_kv, n_tok, n_part), TG: (128, 1, 1), TGSRAM: 2 KB (up to 8 TGs/core!)
template <uint GQA>
kernel void blk_attn_decode_splitk_gqa_t(device const float* q_in  [[buffer(0)]],
                                         device const uchar* kv_k  [[buffer(1)]],
                                         device const uchar* kv_v  [[buffer(2)]],
                                         device const half* kv_ksc [[buffer(3)]],
                                         device const half* kv_vsc [[buffer(4)]],
                                         device float* part_buf    [[buffer(5)]],
                                         constant BlkAttnArgs& a   [[buffer(6)]],
                                         uint3 tg                  [[threadgroup_position_in_grid]],
                                         ushort sg                 [[simdgroup_index_in_threadgroup]],
                                         ushort lane               [[thread_index_in_simdgroup]],
                                         ushort tid                [[thread_index_in_threadgroup]]) {
    const uint kvh  = tg.x;
    const uint t    = tg.y;
    const uint part = tg.z;
    if (kvh >= a.n_head_kv || t >= a.n_tok || part >= a.n_part) return;

    const uint h0    = kvh * GQA;
    const uint pos_t = a.pos0 + t;
    const uint p_start = (a.swa_win > 0u && pos_t + 1u > a.swa_win) ? (pos_t + 1u - a.swa_win) : 0u;
    const uint n_keys  = pos_t + 1u - p_start;
    const uint chunk   = (n_keys + a.n_part - 1u) / a.n_part;
    const uint p0      = p_start + part * chunk;
    const uint p1      = min(p_start + n_keys, p0 + chunk);

    const ulong part_stride = 130ul; // vd(128) + 2
    if (p0 >= p1) {
        if (tid < GQA) {
            const ulong part_idx = (ulong(t) * a.n_head + (h0 + tid)) * a.n_part + part;
            device float* p_out  = part_buf + part_idx * part_stride;
            p_out[128] = -INFINITY;
            p_out[129] = 0.0f;
        }
        return;
    }

    float4 qr[GQA];
    float4 acc[GQA];
    float m_sg[GQA];
    float l_sg[GQA];
    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        device const float4* qp4 = (device const float4*)(q_in + (ulong(t) * a.n_head + (h0 + g)) * 128ul);
        qr[g]   = qp4[lane];
        acc[g]  = float4(0.0f);
        m_sg[g] = -INFINITY;
        l_sg[g] = 0.0f;
    }

    device const half4* kv_k16 = (device const half4*)kv_k;
    device const char4* kv_k8  = (device const char4*)kv_k;
    device const half4* kv_v16 = (device const half4*)kv_v;
    device const char4* kv_v8  = (device const char4*)kv_v;
    const bool no_wrap = (a.swa_win == 0u) || (p1 <= a.kv_cap);
    const bool has_cap = (a.softcap > 0.0f);
    const float inv_cap = has_cap ? (1.0f / a.softcap) : 0.0f;

    for (uint p = p0 + sg; p < p1; p += 4u) {
        const uint slot = no_wrap ? p : (p % a.kv_cap);
        const ulong row_idx = ulong(slot) * a.n_head_kv + kvh;

        float4 kv, vv;
        if (a.kv_bits == 16u) {
            kv = float4(kv_k16[row_idx * 32ul + lane]);
            vv = float4(kv_v16[row_idx * 32ul + lane]);
        } else {
            const float ksc = float(kv_ksc[row_idx * 4ul + (lane >> 3)]);
            const float vsc = float(kv_vsc[row_idx * 4ul + (lane >> 3)]);
            kv = float4(kv_k8[row_idx * 32ul + lane]) * ksc;
            vv = float4(kv_v8[row_idx * 32ul + lane]) * vsc;
        }

        #pragma unroll
        for (uint g = 0u; g < GQA; ++g) {
            float score = simd_sum(dot(qr[g], kv)) * a.scale;
            if (has_cap) score = a.softcap * tanh(score * inv_cap);
            const float m_new = max(m_sg[g], score);
            const float alpha = isfinite(m_sg[g]) ? exp(m_sg[g] - m_new) : 0.0f;
            const float w     = exp(score - m_new);
            l_sg[g] = fma(l_sg[g], alpha, w);
            m_sg[g] = m_new;
            acc[g]  = fma(acc[g], alpha, vv * w);
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][128];

    #pragma unroll
    for (uint g = 0u; g < GQA; ++g) {
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            sm_m[sg] = m_sg[g];
            sm_l[sg] = l_sg[g];
        }
        const uint ld = lane << 2;
        sm_o[sg][ld + 0u] = acc[g].x;
        sm_o[sg][ld + 1u] = acc[g].y;
        sm_o[sg][ld + 2u] = acc[g].z;
        sm_o[sg][ld + 3u] = acc[g].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong part_idx = (ulong(t) * a.n_head + (h0 + g)) * a.n_part + part;
        device float* p_out  = part_buf + part_idx * part_stride;
        const float m_all = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        const float w0 = isfinite(sm_m[0]) ? exp(sm_m[0] - m_all) : 0.0f;
        const float w1 = isfinite(sm_m[1]) ? exp(sm_m[1] - m_all) : 0.0f;
        const float w2 = isfinite(sm_m[2]) ? exp(sm_m[2] - m_all) : 0.0f;
        const float w3 = isfinite(sm_m[3]) ? exp(sm_m[3] - m_all) : 0.0f;
        if (tid == 0u) {
            p_out[128] = m_all;
            p_out[129] = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        }
        p_out[tid] = sm_o[0][tid] * w0 + sm_o[1][tid] * w1 + sm_o[2][tid] * w2 + sm_o[3][tid] * w3;
    }
}

template [[host_name("blk_attn_decode_splitk_gqa2")]] kernel decltype(blk_attn_decode_splitk_gqa_t<2u>) blk_attn_decode_splitk_gqa_t<2u>;
template [[host_name("blk_attn_decode_splitk_gqa3")]] kernel decltype(blk_attn_decode_splitk_gqa_t<3u>) blk_attn_decode_splitk_gqa_t<3u>;
template [[host_name("blk_attn_decode_splitk_gqa4")]] kernel decltype(blk_attn_decode_splitk_gqa_t<4u>) blk_attn_decode_splitk_gqa_t<4u>;

// GQA-2 Split-K FlashDecoding Stage 1 for head_dim=256 (Gemma 2/3): loads K/V ONCE per KV head -> 2x less KV DRAM!
kernel void blk_attn_decode_splitk_gqa2_d256(device const float* q_in  [[buffer(0)]],
                                             device const uchar* kv_k  [[buffer(1)]],
                                             device const uchar* kv_v  [[buffer(2)]],
                                             device const half* kv_ksc [[buffer(3)]],
                                             device const half* kv_vsc [[buffer(4)]],
                                             device float* part_buf    [[buffer(5)]],
                                             constant BlkAttnArgs& a   [[buffer(6)]],
                                             uint3 tg                  [[threadgroup_position_in_grid]],
                                             ushort sg                 [[simdgroup_index_in_threadgroup]],
                                             ushort lane               [[thread_index_in_simdgroup]],
                                             ushort tid                [[thread_index_in_threadgroup]]) {
    const uint kvh  = tg.x;
    const uint t    = tg.y;
    const uint part = tg.z;
    if (kvh >= a.n_head_kv || t >= a.n_tok || part >= a.n_part) return;

    const uint h0    = kvh * 2u;
    const uint pos_t = a.pos0 + t;
    const uint p_start = (a.swa_win > 0u && pos_t + 1u > a.swa_win) ? (pos_t + 1u - a.swa_win) : 0u;
    const uint n_keys  = pos_t + 1u - p_start;
    const uint chunk   = (n_keys + a.n_part - 1u) / a.n_part;
    const uint p0      = p_start + part * chunk;
    const uint p1      = min(p_start + n_keys, p0 + chunk);

    const ulong part_stride = 258ul; // vd(256) + 2
    if (p0 >= p1) {
        if (tid < 2u) {
            const ulong part_idx = (ulong(t) * a.n_head + (h0 + tid)) * a.n_part + part;
            device float* p_out  = part_buf + part_idx * part_stride;
            p_out[256] = -INFINITY;
            p_out[257] = 0.0f;
        }
        return;
    }

    float4 qr0[2], qr1[2], acc0[2], acc1[2];
    device const float4* qp0 = (device const float4*)(q_in + (ulong(t) * a.n_head + h0) * 256ul);
    device const float4* qp1 = (device const float4*)(q_in + (ulong(t) * a.n_head + h0 + 1u) * 256ul);
    qr0[0] = qp0[lane]; qr0[1] = qp0[32u + lane];
    qr1[0] = qp1[lane]; qr1[1] = qp1[32u + lane];
    acc0[0] = float4(0.0f); acc0[1] = float4(0.0f);
    acc1[0] = float4(0.0f); acc1[1] = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    device const half4* kv_k16 = (device const half4*)kv_k;
    device const char4* kv_k8  = (device const char4*)kv_k;
    device const half4* kv_v16 = (device const half4*)kv_v;
    device const char4* kv_v8  = (device const char4*)kv_v;
    const bool no_wrap = (a.swa_win == 0u) || (p1 <= a.kv_cap);
    const bool has_cap = (a.softcap > 0.0f);
    const float inv_cap = has_cap ? (1.0f / a.softcap) : 0.0f;

    for (uint p = p0 + sg; p < p1; p += 4u) {
        const uint slot = no_wrap ? p : (p % a.kv_cap);
        const ulong row_idx = ulong(slot) * a.n_head_kv + kvh;
        float4 kv0, kv1, vv0, vv1;
        if (a.kv_bits == 16u) {
            kv0 = float4(kv_k16[row_idx * 64ul + lane]);
            kv1 = float4(kv_k16[row_idx * 64ul + 32u + lane]);
            vv0 = float4(kv_v16[row_idx * 64ul + lane]);
            vv1 = float4(kv_v16[row_idx * 64ul + 32u + lane]);
        } else {
            const float ksc0 = float(kv_ksc[row_idx * 8ul + (lane >> 3)]);
            const float ksc1 = float(kv_ksc[row_idx * 8ul + 4u + (lane >> 3)]);
            const float vsc0 = float(kv_vsc[row_idx * 8ul + (lane >> 3)]);
            const float vsc1 = float(kv_vsc[row_idx * 8ul + 4u + (lane >> 3)]);
            kv0 = float4(kv_k8[row_idx * 64ul + lane]) * ksc0;
            kv1 = float4(kv_k8[row_idx * 64ul + 32u + lane]) * ksc1;
            vv0 = float4(kv_v8[row_idx * 64ul + lane]) * vsc0;
            vv1 = float4(kv_v8[row_idx * 64ul + 32u + lane]) * vsc1;
        }

        float s0 = simd_sum(dot(qr0[0], kv0) + dot(qr0[1], kv1)) * a.scale;
        float s1 = simd_sum(dot(qr1[0], kv0) + dot(qr1[1], kv1)) * a.scale;
        if (has_cap) { s0 = a.softcap * tanh(s0 * inv_cap); s1 = a.softcap * tanh(s1 * inv_cap); }

        const float mn0 = max(m0, s0);
        const float al0 = isfinite(m0) ? exp(m0 - mn0) : 0.0f;
        const float w0  = exp(s0 - mn0);
        l0 = fma(l0, al0, w0); m0 = mn0;
        acc0[0] = fma(acc0[0], al0, vv0 * w0);
        acc0[1] = fma(acc0[1], al0, vv1 * w0);

        const float mn1 = max(m1, s1);
        const float al1 = isfinite(m1) ? exp(m1 - mn1) : 0.0f;
        const float w1  = exp(s1 - mn1);
        l1 = fma(l1, al1, w1); m1 = mn1;
        acc1[0] = fma(acc1[0], al1, vv0 * w1);
        acc1[1] = fma(acc1[1], al1, vv1 * w1);
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];

    for (uint g = 0u; g < 2u; ++g) {
        if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            sm_m[sg] = (g == 0u) ? m0 : m1;
            sm_l[sg] = (g == 0u) ? l0 : l1;
        }
        const float4 a_lo = (g == 0u) ? acc0[0] : acc1[0];
        const float4 a_hi = (g == 0u) ? acc0[1] : acc1[1];
        const uint ld0 = lane << 2;
        sm_o[sg][ld0 + 0u] = a_lo.x; sm_o[sg][ld0 + 1u] = a_lo.y; sm_o[sg][ld0 + 2u] = a_lo.z; sm_o[sg][ld0 + 3u] = a_lo.w;
        sm_o[sg][128u + ld0 + 0u] = a_hi.x; sm_o[sg][128u + ld0 + 1u] = a_hi.y; sm_o[sg][128u + ld0 + 2u] = a_hi.z; sm_o[sg][128u + ld0 + 3u] = a_hi.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong part_idx = (ulong(t) * a.n_head + (h0 + g)) * a.n_part + part;
        device float* p_out  = part_buf + part_idx * part_stride;
        const float m_all = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        const float w0 = isfinite(sm_m[0]) ? exp(sm_m[0] - m_all) : 0.0f;
        const float w1 = isfinite(sm_m[1]) ? exp(sm_m[1] - m_all) : 0.0f;
        const float w2 = isfinite(sm_m[2]) ? exp(sm_m[2] - m_all) : 0.0f;
        const float w3 = isfinite(sm_m[3]) ? exp(sm_m[3] - m_all) : 0.0f;
        if (tid == 0u) {
            p_out[256] = m_all;
            p_out[257] = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        }
        p_out[tid]        = sm_o[0][tid]        * w0 + sm_o[1][tid]        * w1 + sm_o[2][tid]        * w2 + sm_o[3][tid]        * w3;
        p_out[128u + tid] = sm_o[0][128u + tid] * w0 + sm_o[1][128u + tid] * w1 + sm_o[2][128u + tid] * w2 + sm_o[3][128u + tid] * w3;
    }
}

// Vectorized Split-K FlashDecoding Stage 2: exact online softmax merge across n_part <= 32 partitions
// Grid: (n_head, n_tok, 1), TG: (128, 1, 1)
kernel void blk_attn_decode_merge(device const float* part_buf [[buffer(0)]],
                                  device float* out            [[buffer(1)]],
                                  constant BlkAttnArgs& a      [[buffer(2)]],
                                  uint2 tg                     [[threadgroup_position_in_grid]],
                                  ushort sg                    [[simdgroup_index_in_threadgroup]],
                                  ushort lane                  [[thread_index_in_simdgroup]],
                                  ushort tid                   [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= a.n_head || t >= a.n_tok) return;

    const uint vd = a.v_dim;
    const bool out_f16 = (a.n_part & 0x80000000u) != 0u;
    const uint np = a.n_part & 0x7FFFFFFFu;
    const ulong part_stride = ulong(vd) + 2ul;
    const ulong base_idx = (ulong(t) * a.n_head + h) * np;
    device const float* p_base = part_buf + base_idx * part_stride;

    threadgroup float sw[32];
    if (sg == 0u) {
        const float mp = (lane < np) ? p_base[ulong(lane) * part_stride + vd]      : -INFINITY;
        const float lp = (lane < np) ? p_base[ulong(lane) * part_stride + vd + 1u] : 0.0f;
        const float m_all = simd_max(mp);
        const float wp = (lane < np && isfinite(mp)) ? exp(mp - m_all) : 0.0f;
        const float l_all = simd_sum(lp * wp);
        const float inv_l = 1.0f / max(l_all, 1e-12f);
        if (lane < np) sw[lane] = wp * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong out_elem_off = (ulong(t) * a.n_head + h) * vd;
    device float* op = out + out_elem_off;
    device half*  oh = ((device half*)out) + out_elem_off;
    if ((vd & 3u) == 0u) {
        const uint vd4 = vd >> 2;
        device float4* op4 = (device float4*)op;
        device half4*  oh4 = (device half4*)oh;
        for (uint d4 = tid; d4 < vd4; d4 += 128u) {
            float4 sum = float4(0.0f);
            for (uint p = 0u; p < np; ++p) {
                const float wp = sw[p];
                if (wp != 0.0f) {
                    const float4 pv = *(device const float4*)(p_base + ulong(p) * part_stride + (d4 << 2));
                    sum = fma(pv, wp, sum);
                }
            }
            if (out_f16) oh4[d4] = half4(sum);
            else         op4[d4] = sum;
        }
    } else {
        for (uint d = tid; d < vd; d += 128u) {
            float sum = 0.0f;
            for (uint p = 0u; p < np; ++p) {
                const float wp = sw[p];
                if (wp != 0.0f) {
                    sum = fma(p_base[ulong(p) * part_stride + d], wp, sum);
                }
            }
            if (out_f16) oh[d] = half(sum);
            else         op[d] = sum;
        }
    }
}

// Grid: (n_head, n_tok, 1), TG: (128, 1, 1) (4 SIMD groups split sequence length p; vectorized half4/half2!)
kernel void blk_attn_causal(device const float* q_in  [[buffer(0)]],
                            device const uchar* kv_k  [[buffer(1)]],
                            device const uchar* kv_v  [[buffer(2)]],
                            device const half* kv_ksc [[buffer(3)]],
                            device const half* kv_vsc [[buffer(4)]],
                            device float* out         [[buffer(5)]],
                            constant BlkAttnArgs& a   [[buffer(6)]],
                            uint2 tg                  [[threadgroup_position_in_grid]],
                            ushort sg                 [[simdgroup_index_in_threadgroup]],
                            ushort lane               [[thread_index_in_simdgroup]],
                            ushort tid                [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= a.n_head || t >= a.n_tok) return;

    const uint gqa = max(1u, a.n_head / a.n_head_kv);
    const uint kvh = h / gqa;
    const uint kd  = a.k_dim;
    const uint vd  = a.v_dim;
    const uint pos_t = a.pos0 + t;
    const uint p_start = (a.swa_win > 0u && pos_t + 1u > a.swa_win) ? (pos_t + 1u - a.swa_win) : 0u;

    const bool k_vec4 = ((kd & 127u) == 0u);
    const bool k_vec2 = (!k_vec4 && (kd & 63u) == 0u);
    const bool v_vec4 = ((vd & 127u) == 0u);
    const bool v_vec2 = (!v_vec4 && (vd & 63u) == 0u);

    // Cache Q vector in registers (up to 16 elems/lane = 512 dims!)
    device const float* qp = q_in + (ulong(t) * a.n_head + h) * kd;
    float qr[16];
    const uint nk = (kd + 31u) >> 5;
    if (k_vec4) {
        const uint nk4 = kd >> 7;
        device const float4* qp4 = (device const float4*)qp;
        for (uint r = 0u; r < nk4; ++r) {
            const float4 qv = qp4[(r << 5) + lane];
            qr[r * 4u + 0u] = qv.x; qr[r * 4u + 1u] = qv.y; qr[r * 4u + 2u] = qv.z; qr[r * 4u + 3u] = qv.w;
        }
    } else if (k_vec2) {
        const uint nk2 = kd >> 6;
        device const float2* qp2 = (device const float2*)qp;
        for (uint r = 0u; r < nk2; ++r) {
            const float2 qv = qp2[(r << 5) + lane];
            qr[r * 2u + 0u] = qv.x; qr[r * 2u + 1u] = qv.y;
        }
    } else {
        for (uint r = 0u; r < nk; ++r) {
            const uint d = (r << 5) + lane;
            qr[r] = (d < kd) ? qp[d] : 0.0f;
        }
    }

    float acc[16];
    const uint nv = (vd + 31u) >> 5;
    for (uint r = 0u; r < nv; ++r) acc[r] = 0.0f;
    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    const uint k_nblk = kd >> 5;
    const uint v_nblk = vd >> 5;
    device const half* kv_k16 = (device const half*)kv_k;
    device const char* kv_k8  = (device const char*)kv_k;
    device const half* kv_v16 = (device const half*)kv_v;
    device const char* kv_v8  = (device const char*)kv_v;

    const bool no_wrap = (a.swa_win == 0u) || (pos_t < a.kv_cap);
    for (uint p = p_start + sg; p <= pos_t; p += 4u) {
        const uint slot = no_wrap ? p : (p % a.kv_cap);
        const ulong row_idx = ulong(slot) * a.n_head_kv + kvh;

        float dot_v = 0.0f;
        if (a.kv_bits == 16u) {
            device const half* kp = kv_k16 + row_idx * kd;
            if (k_vec4) {
                const uint nk4 = kd >> 7;
                device const half4* kp4 = (device const half4*)kp;
                for (uint r = 0u; r < nk4; ++r) {
                    const float4 kv = float4(kp4[(r << 5) + lane]);
                    const float4 qv = float4(qr[r * 4u], qr[r * 4u + 1u], qr[r * 4u + 2u], qr[r * 4u + 3u]);
                    dot_v += dot(qv, kv);
                }
            } else if (k_vec2) {
                const uint nk2 = kd >> 6;
                device const half2* kp2 = (device const half2*)kp;
                for (uint r = 0u; r < nk2; ++r) {
                    const float2 kv = float2(kp2[(r << 5) + lane]);
                    const float2 qv = float2(qr[r * 2u], qr[r * 2u + 1u]);
                    dot_v += dot(qv, kv);
                }
            } else {
                for (uint r = 0u; r < nk; ++r) {
                    const uint d = (r << 5) + lane;
                    if (d < kd) dot_v = fma(qr[r], float(kp[d]), dot_v);
                }
            }
        } else {
            device const char* kp = kv_k8 + row_idx * kd;
            device const half* ks = kv_ksc + row_idx * k_nblk;
            if (k_vec4) {
                const uint nk4 = kd >> 7;
                device const char4* kp4 = (device const char4*)kp;
                for (uint r = 0u; r < nk4; ++r) {
                    const uint idx4 = (r << 5) + lane;
                    const float sc = float(ks[idx4 >> 3]);
                    const float4 kv = float4(kp4[idx4]) * sc;
                    const float4 qv = float4(qr[r * 4u], qr[r * 4u + 1u], qr[r * 4u + 2u], qr[r * 4u + 3u]);
                    dot_v += dot(qv, kv);
                }
            } else if (k_vec2) {
                const uint nk2 = kd >> 6;
                device const char2* kp2 = (device const char2*)kp;
                for (uint r = 0u; r < nk2; ++r) {
                    const uint idx2 = (r << 5) + lane;
                    const float sc = float(ks[idx2 >> 4]);
                    const float2 kv = float2(kp2[idx2]) * sc;
                    const float2 qv = float2(qr[r * 2u], qr[r * 2u + 1u]);
                    dot_v += dot(qv, kv);
                }
            } else {
                for (uint r = 0u; r < nk; ++r) {
                    const uint d = (r << 5) + lane;
                    if (d < kd) dot_v = fma(qr[r], float(kp[d]) * float(ks[r]), dot_v);
                }
            }
        }
        float score = simd_sum(dot_v) * a.scale;
        if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

        const float m_new = max(m_sg, score);
        const float alpha = isfinite(m_sg) ? exp(m_sg - m_new) : 0.0f;
        const float w     = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        m_sg = m_new;

        if (a.kv_bits == 16u) {
            device const half* vp = kv_v16 + row_idx * vd;
            if (v_vec4) {
                const uint nv4 = vd >> 7;
                device const half4* vp4 = (device const half4*)vp;
                for (uint r = 0u; r < nv4; ++r) {
                    const float4 vv = float4(vp4[(r << 5) + lane]);
                    acc[r * 4u + 0u] = fma(acc[r * 4u + 0u], alpha, w * vv.x);
                    acc[r * 4u + 1u] = fma(acc[r * 4u + 1u], alpha, w * vv.y);
                    acc[r * 4u + 2u] = fma(acc[r * 4u + 2u], alpha, w * vv.z);
                    acc[r * 4u + 3u] = fma(acc[r * 4u + 3u], alpha, w * vv.w);
                }
            } else if (v_vec2) {
                const uint nv2 = vd >> 6;
                device const half2* vp2 = (device const half2*)vp;
                for (uint r = 0u; r < nv2; ++r) {
                    const float2 vv = float2(vp2[(r << 5) + lane]);
                    acc[r * 2u + 0u] = fma(acc[r * 2u + 0u], alpha, w * vv.x);
                    acc[r * 2u + 1u] = fma(acc[r * 2u + 1u], alpha, w * vv.y);
                }
            } else {
                for (uint r = 0u; r < nv; ++r) {
                    const uint d = (r << 5) + lane;
                    const float vv = (d < vd) ? float(vp[d]) : 0.0f;
                    acc[r] = fma(acc[r], alpha, w * vv);
                }
            }
        } else {
            device const char* vp = kv_v8 + row_idx * vd;
            device const half* vs = kv_vsc + row_idx * v_nblk;
            if (v_vec4) {
                const uint nv4 = vd >> 7;
                device const char4* vp4 = (device const char4*)vp;
                for (uint r = 0u; r < nv4; ++r) {
                    const uint idx4 = (r << 5) + lane;
                    const float ws = w * float(vs[idx4 >> 3]);
                    const float4 vv = float4(vp4[idx4]);
                    acc[r * 4u + 0u] = fma(acc[r * 4u + 0u], alpha, ws * vv.x);
                    acc[r * 4u + 1u] = fma(acc[r * 4u + 1u], alpha, ws * vv.y);
                    acc[r * 4u + 2u] = fma(acc[r * 4u + 2u], alpha, ws * vv.z);
                    acc[r * 4u + 3u] = fma(acc[r * 4u + 3u], alpha, ws * vv.w);
                }
            } else if (v_vec2) {
                const uint nv2 = vd >> 6;
                device const char2* vp2 = (device const char2*)vp;
                for (uint r = 0u; r < nv2; ++r) {
                    const uint idx2 = (r << 5) + lane;
                    const float ws = w * float(vs[idx2 >> 4]);
                    const float2 vv = float2(vp2[idx2]);
                    acc[r * 2u + 0u] = fma(acc[r * 2u + 0u], alpha, ws * vv.x);
                    acc[r * 2u + 1u] = fma(acc[r * 2u + 1u], alpha, ws * vv.y);
                }
            } else {
                for (uint r = 0u; r < nv; ++r) {
                    const uint d = (r << 5) + lane;
                    const float vv = (d < vd) ? (float(vp[d]) * float(vs[r])) : 0.0f;
                    acc[r] = fma(acc[r], alpha, w * vv);
                }
            }
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][256];
    if (lane == 0u) {
        sm_m[sg] = m_sg;
        sm_l[sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 4-SG online softmax merge across all 128 threads (4 KB TGSRAM -> 2x higher occupancy!)
    const float m_all = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
    const float w0 = isfinite(sm_m[0]) ? exp(sm_m[0] - m_all) : 0.0f;
    const float w1 = isfinite(sm_m[1]) ? exp(sm_m[1] - m_all) : 0.0f;
    const float w2 = isfinite(sm_m[2]) ? exp(sm_m[2] - m_all) : 0.0f;
    const float w3 = isfinite(sm_m[3]) ? exp(sm_m[3] - m_all) : 0.0f;
    const float inv_l = 1.0f / max(sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3, 1e-12f);

    const bool out_f16 = (a.n_part & 0x80000000u) != 0u;
    const ulong out_elem_off = (ulong(t) * a.n_head + h) * vd;
    device float* op = out + out_elem_off;
    device half*  oh = ((device half*)out) + out_elem_off;
    for (uint base = 0u; base < vd; base += 256u) {
        const uint lim = min(256u, vd - base);
        if (v_vec4) {
            const uint r_lo = base >> 7;
            const uint r_hi = min(vd >> 7, r_lo + 2u);
            for (uint r = r_lo; r < r_hi; ++r) {
                const uint ld = (((r - r_lo) << 5) + lane) << 2;
                sm_o[sg][ld + 0u] = acc[r * 4u + 0u];
                sm_o[sg][ld + 1u] = acc[r * 4u + 1u];
                sm_o[sg][ld + 2u] = acc[r * 4u + 2u];
                sm_o[sg][ld + 3u] = acc[r * 4u + 3u];
            }
        } else if (v_vec2) {
            const uint r_lo = base >> 6;
            const uint r_hi = min(vd >> 6, r_lo + 4u);
            for (uint r = r_lo; r < r_hi; ++r) {
                const uint ld = (((r - r_lo) << 5) + lane) << 1;
                sm_o[sg][ld + 0u] = acc[r * 2u + 0u];
                sm_o[sg][ld + 1u] = acc[r * 2u + 1u];
            }
        } else {
            const uint r_lo = base >> 5;
            const uint r_hi = min(nv, r_lo + 8u);
            for (uint r = r_lo; r < r_hi; ++r) {
                const uint ld = ((r - r_lo) << 5) + lane;
                if (ld < lim) sm_o[sg][ld] = acc[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ld = tid; ld < lim; ld += 128u) {
            const float v = (sm_o[0][ld] * w0 + sm_o[1][ld] * w1 + sm_o[2][ld] * w2 + sm_o[3][ld] * w3) * inv_l;
            if (out_f16) oh[base + ld] = half(v);
            else         op[base + ld] = v;
        }
        if (base + 256u < vd) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =================================================================================================
// 5. Universal MoE Router (up to 512 experts, Softmax OR Sigmoid + Group-Limited DeepSeek-V3/GLM4)
// =================================================================================================
struct BlkMoeRouteArgs {
    uint n_tok;
    uint n_expert;
    uint topk;
    uint mode;         // 0: Softmax, 1: Sigmoid (DeepSeek-V3 / GLM-4)
    uint n_group;      // 0 or 1 = no grouping; >1 = DeepSeek-V3 group-limited top-k
    uint topk_group;   // number of groups to keep
    uint norm_topk;    // 1 = divide selected weights by their sum
    uint has_bias;     // 1 = add e_bias[e] to sigmoid selection score
    float routed_scale;// routed_scaling_factor (e.g. 1.0 or 2.5)
    uint gx_gu;        // M=1 direct-plan indirect dispatch counts
    uint gx_dn;
    uint pad;
};

// Grid: (n_tok, 1, 1), TG: (256, 1, 1)
kernel void blk_moe_route(device const float* logits  [[buffer(0)]],
                          device const float* e_bias  [[buffer(1)]],
                          device int* out_ids         [[buffer(2)]],
                          device float* out_wts       [[buffer(3)]],
                          device uint* plan           [[buffer(4)]],
                          constant BlkMoeRouteArgs& a [[buffer(5)]],
                          uint t                      [[threadgroup_position_in_grid]],
                          ushort sg                   [[simdgroup_index_in_threadgroup]],
                          ushort lane                 [[thread_index_in_simdgroup]],
                          ushort tid                  [[thread_index_in_threadgroup]]) {
    if (t >= a.n_tok) return;
    const uint E = a.n_expert;
    const uint K = a.topk;
    device const float* lp = logits + ulong(t) * E;

    threadgroup float prob[512];
    threadgroup float sel[512];
    threadgroup float sm[9];

    if (a.mode == 0u) {
        // Softmax across E experts
        float mx = -INFINITY;
        for (uint e = tid; e < E; e += 256u) mx = max(mx, lp[e]);
        mx = simd_max(mx);
        if (lane == 0u) sm[sg] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sm[lane] : -INFINITY;
            v = simd_max(v);
            if (lane == 0u) sm[8] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float gmax = sm[8];

        float sum = 0.0f;
        for (uint e = tid; e < E; e += 256u) {
            float p = exp(lp[e] - gmax);
            prob[e] = p;
            sum += p;
        }
        sum = simd_sum(sum);
        if (lane == 0u) sm[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sm[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) sm[8] = 1.0f / max(v, 1e-12f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sm[8];
        for (uint e = tid; e < E; e += 256u) {
            float p = prob[e] * inv;
            prob[e] = p;
            sel[e]  = p;
        }
    } else {
        // Sigmoid + optional e_score_correction_bias
        for (uint e = tid; e < E; e += 256u) {
            float p = 1.0f / (1.0f + exp(-lp[e]));
            prob[e] = p;
            sel[e]  = p + (a.has_bias ? e_bias[e] : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Optional DeepSeek-V3 group-limited masking (parallelized per-group + parallel mask!)
    if (a.n_group > 1u && a.topk_group > 0u && a.topk_group < a.n_group && (E % a.n_group) == 0u) {
        const uint gsz = E / a.n_group;
        const uint ng  = min(a.n_group, 32u);
        threadgroup float gscore[32];
        threadgroup uchar gkeep[32];
        if (tid < ng) {
            float b1 = -INFINITY, b2 = -INFINITY;
            for (uint j = 0u; j < gsz; ++j) {
                float v = sel[tid * gsz + j];
                if (v > b1) { b2 = b1; b1 = v; }
                else if (v > b2) { b2 = v; }
            }
            gscore[tid] = (gsz >= 2u) ? (b1 + b2) : b1;
            gkeep[tid]  = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            for (uint kg = 0u; kg < a.topk_group; ++kg) {
                uint best_g = 0u;
                float best_v = -INFINITY;
                for (uint g = 0u; g < ng; ++g) {
                    if (!gkeep[g] && gscore[g] > best_v) { best_v = gscore[g]; best_g = g; }
                }
                gkeep[best_g] = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < E; e += 256u) {
            if (!gkeep[e / gsz]) sel[e] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Parallel 256-thread SIMD Top-K selection (exact tie-breaking: lowest expert index wins!)
    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    threadgroup uint  chosen[16];
    threadgroup float wts[16];

    for (uint k = 0u; k < K; ++k) {
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        for (uint e = tid; e < E; e += 256u) {
            const float v = sel[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        for (ushort off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const uint  oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sm_v[0]; uint gi = sm_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
            }
            if (gi >= E) gi = 0u;
            chosen[k] = gi;
            wts[k]    = prob[gi];
            sel[gi]   = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < K; ++k) wsum += wts[k];
        const float inv = (a.norm_topk && wsum > 1e-12f) ? (a.routed_scale / wsum) : a.routed_scale;
        for (uint k = 0u; k < K; ++k) {
            out_ids[t * K + k] = int(chosen[k]);
            out_wts[t * K + k] = wts[k] * inv;
        }
        // For M=1, emit direct plan matching G4/LinearOps indirect layout!
        if (a.n_tok == 1u) {
            plan[BLK_P_NACT]     = K;
            plan[BLK_P_IGU + 0u] = a.gx_gu; plan[BLK_P_IGU + 1u] = K; plan[BLK_P_IGU + 2u] = 1u;
            plan[BLK_P_IDN + 0u] = a.gx_dn; plan[BLK_P_IDN + 1u] = K; plan[BLK_P_IDN + 2u] = 1u;
            for (uint k = 0u; k < K; ++k) {
                plan[BLK_P_EID + k] = chosen[k];
                plan[BLK_P_OFF + k] = k;
                plan[BLK_P_CNT + k] = 1u;
                plan[BLK_P_TOK + k] = 0u;
                plan[BLK_P_SLT + k] = k;
            }
        }
    }
}

struct BlkMoeCombArgs {
    uint H;
    uint T;
    uint topk;
    uint flags; // bit0: has_shexp, bit1: has_sh_gate (sigmoid), bit2: add_to_x (residual), bit3: vec4
};

// Grid: ((T*(vec4 ? H/4 : H) + 255)/256, 1, 1), TG: (256, 1, 1)
kernel void blk_moe_combine(device const float* exp_y  [[buffer(0)]],
                            device const float* rwts   [[buffer(1)]],
                            device const float* sh_y   [[buffer(2)]],
                            device const float* sh_g   [[buffer(3)]],
                            device float* dst          [[buffer(4)]],
                            constant BlkMoeCombArgs& a [[buffer(5)]],
                            uint gid                   [[thread_position_in_grid]]) {
    if ((a.flags & 8u) != 0u) {
        const uint H4 = a.H >> 2;
        const uint tot4 = a.T * H4;
        if (gid >= tot4) return;
        const uint t  = gid / H4;
        const uint h4 = gid - t * H4;
        device const float4* ey4 = (device const float4*)exp_y;
        float4 sum = float4(0.0f);
        for (uint k = 0u; k < a.topk; ++k) {
            sum = fma(ey4[(ulong(t) * a.topk + k) * H4 + h4], rwts[t * a.topk + k], sum);
        }
        if ((a.flags & 1u) != 0u) {
            const float sg = ((a.flags & 2u) != 0u) ? (1.0f / (1.0f + exp(-sh_g[t]))) : 1.0f;
            sum = fma(((device const float4*)sh_y)[gid], sg, sum);
        }
        device float4* dst4 = (device float4*)dst;
        if ((a.flags & 4u) != 0u) dst4[gid] += sum;
        else                      dst4[gid]  = sum;
        return;
    }
    const uint tot = a.T * a.H;
    if (gid >= tot) return;
    const uint t = gid / a.H;
    const uint h = gid - t * a.H;
    float sum = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
        sum = fma(rwts[t * a.topk + k], exp_y[(ulong(t) * a.topk + k) * a.H + h], sum);
    }
    if ((a.flags & 1u) != 0u) {
        float sg = ((a.flags & 2u) != 0u) ? (1.0f / (1.0f + exp(-sh_g[t]))) : 1.0f;
        sum = fma(sg, sh_y[gid], sum);
    }
    if ((a.flags & 4u) != 0u) dst[gid] += sum;
    else                      dst[gid]  = sum;
}

struct BlkArgmaxArgs {
    uint vocab;
    uint n_tok;
    uint n_part; // <= 128
    uint pad;
};

// Stage 1: Parallel 2-stage batched argmax across n_part TGs per token (saturates GPU bandwidth!)
// Grid: (n_part, n_tok, 1), TG: (256, 1, 1)
kernel void blk_argmax_part(device const float* logits [[buffer(0)]],
                            device float* part_v       [[buffer(1)]],
                            device uint* part_i        [[buffer(2)]],
                            constant BlkArgmaxArgs& a  [[buffer(3)]],
                            uint2 tg                   [[threadgroup_position_in_grid]],
                            ushort sg                  [[simdgroup_index_in_threadgroup]],
                            ushort lane                [[thread_index_in_simdgroup]],
                            ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint p = tg.x;
    const uint t = tg.y;
    if (p >= a.n_part || t >= a.n_tok) return;

    const uint chunk = (a.vocab + a.n_part - 1u) / a.n_part;
    const uint start = p * chunk;
    const uint end   = min(a.vocab, start + chunk);
    device const float* row = logits + ulong(t) * a.vocab;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint i = start + tid; i < end; i += 256u) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    for (ushort off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sm_v[0]; uint bi = sm_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sm_v[s] > bv || (sm_v[s] == bv && sm_i[s] < bi)) { bv = sm_v[s]; bi = sm_i[s]; }
        }
        const ulong idx = ulong(t) * a.n_part + p;
        part_v[idx] = bv;
        part_i[idx] = bi;
    }
}

// Stage 2: Final reduction across n_part <= 128 partials per token
// Grid: (n_tok, 1, 1), TG: (128, 1, 1)
kernel void blk_argmax_final(device const float* part_v [[buffer(0)]],
                             device const uint* part_i  [[buffer(1)]],
                             device int* out_ids        [[buffer(2)]],
                             constant BlkArgmaxArgs& a  [[buffer(3)]],
                             uint t                     [[threadgroup_position_in_grid]],
                             ushort sg                  [[simdgroup_index_in_threadgroup]],
                             ushort lane                [[thread_index_in_simdgroup]],
                             ushort tid                 [[thread_index_in_threadgroup]]) {
    if (t >= a.n_tok) return;
    const ulong base = ulong(t) * a.n_part;
    float best_v = (tid < a.n_part) ? part_v[base + tid] : -INFINITY;
    uint  best_i = (tid < a.n_part) ? part_i[base + tid] : 0xFFFFFFFFu;
    for (ushort off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sm_v[4];
    threadgroup uint  sm_i[4];
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sm_v[0]; uint bi = sm_i[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sm_v[s] > bv || (sm_v[s] == bv && sm_i[s] < bi)) { bv = sm_v[s]; bi = sm_i[s]; }
        }
        out_ids[t] = (bi == 0xFFFFFFFFu) ? 0 : int(bi);
    }
}

kernel void blk_argmax(device const float* logits [[buffer(0)]],
                       device int* out_id         [[buffer(1)]],
                       constant uint& vocab       [[buffer(2)]],
                       ushort sg                  [[simdgroup_index_in_threadgroup]],
                       ushort lane                [[thread_index_in_simdgroup]],
                       ushort tid                 [[thread_index_in_threadgroup]]) {
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < vocab; i += 256u) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    for (ushort off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sm_v[0]; uint bi = sm_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sm_v[s] > bv || (sm_v[s] == bv && sm_i[s] < bi)) { bv = sm_v[s]; bi = sm_i[s]; }
        }
        out_id[0] = int(bi);
    }
}

struct BlkSoftcapArgs {
    uint count;
    float cap;
};

// In-place final logit softcapping: y[i] = cap * tanh(y[i] / cap) (Gemma 2 / Gemma 3 optional)
kernel void blk_softcap(device float* y               [[buffer(0)]],
                        constant BlkSoftcapArgs& a    [[buffer(1)]],
                        uint gid                      [[thread_position_in_grid]]) {
    if (gid >= a.count) return;
    const float inv_cap = 1.0f / a.cap;
    y[gid] = a.cap * precise::tanh(y[gid] * inv_cap);
}
