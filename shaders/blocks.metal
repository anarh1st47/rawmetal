// shaders/blocks.metal - Universal v1.0 Modular Transformer Building-Block Kernels
// Reusable across Llama 3/4, Qwen 2/2.5/3/3-MoE, Mistral/Mixtral, DeepSeek-V2/V3/R1 (MLA + Group MoE),
// GLM-4/4-MoE, and any future architecture built on top of LinearOps.
// Metal 3.0+ (works across Apple7/M1 through Apple10/M5).

#include <metal_stdlib>
using namespace metal;

// Mirrors G4_P_* layout in shaders/gemma4.metal & shaders/flashnext_m4.metal (1024 work-item slots!)
#define BLK_P_NACT 0u
#define BLK_P_IGU  1u
#define BLK_P_IDN  4u
#define BLK_P_EID  8u
#define BLK_P_OFF  1032u
#define BLK_P_CNT  2056u
#define BLK_P_TOK  3080u
#define BLK_P_SLT  7176u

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
    float scale;   // multiplicative scale (usually 1.0f)
    uint flags;    // bit 0: has_w, bit 1: add_one (w + 1.0f)
};

kernel void blk_rmsnorm(device const float* x   [[buffer(0)]],
                        device const float* w   [[buffer(1)]],
                        device float* y         [[buffer(2)]],
                        constant BlkNormArgs& a [[buffer(3)]],
                        uint tg                 [[threadgroup_position_in_grid]],
                        ushort sg               [[simdgroup_index_in_threadgroup]],
                        ushort lane             [[thread_index_in_simdgroup]],
                        ushort tid              [[thread_index_in_threadgroup]]) {
    if (tg >= a.T) return;
    const uint H = a.H;
    device const float* xp = x + ulong(tg) * H;
    device float* yp       = y + ulong(tg) * H;
    float ss = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        float v = xp[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sm[9];
    const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
    const bool has_w   = (a.flags & 1u) != 0u;
    const bool add_one = (a.flags & 2u) != 0u;
    for (uint i = tid; i < H; i += 256u) {
        float gw = has_w ? (add_one ? (w[i] + 1.0f) : w[i]) : 1.0f;
        yp[i] = xp[i] * inv * gw;
    }
}

kernel void blk_add_rmsnorm(device float* x         [[buffer(0)]],
                            device const float* dx  [[buffer(1)]],
                            device const float* w   [[buffer(2)]],
                            device float* y         [[buffer(3)]],
                            constant BlkNormArgs& a [[buffer(4)]],
                            uint tg                 [[threadgroup_position_in_grid]],
                            ushort sg               [[simdgroup_index_in_threadgroup]],
                            ushort lane             [[thread_index_in_simdgroup]],
                            ushort tid              [[thread_index_in_threadgroup]]) {
    if (tg >= a.T) return;
    const uint H = a.H;
    device float* xp        = x  + ulong(tg) * H;
    device const float* dxp = dx + ulong(tg) * H;
    device float* yp        = y  + ulong(tg) * H;
    float ss = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        float v = xp[i] + dxp[i];
        xp[i] = v;
        ss = fma(v, v, ss);
    }
    threadgroup float sm[9];
    const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
    const bool has_w   = (a.flags & 1u) != 0u;
    const bool add_one = (a.flags & 2u) != 0u;
    for (uint i = tid; i < H; i += 256u) {
        float gw = has_w ? (add_one ? (w[i] + 1.0f) : w[i]) : 1.0f;
        yp[i] = xp[i] * inv * gw;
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
    float ss = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        float v = dyp[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sm[9];
    const float inv = blk_tg_rms_inv(ss, H, a.eps, sg, lane, sm) * a.scale;
    const bool has_w   = (a.flags & 1u) != 0u;
    const bool add_one = (a.flags & 2u) != 0u;
    for (uint i = tid; i < H; i += 256u) {
        float gw = has_w ? (add_one ? (w[i] + 1.0f) : w[i]) : 1.0f;
        xp[i] += dyp[i] * inv * gw;
    }
}

struct BlkElemArgs {
    uint N;
    uint T;
    uint mode; // 0: SwiGLU, 1: GeGLU-tanh, 2: GeGLU-exact
    uint pad;
};

kernel void blk_add_bias(device float* y         [[buffer(0)]],
                         device const float* b   [[buffer(1)]],
                         constant BlkElemArgs& a [[buffer(2)]],
                         uint gid                [[thread_position_in_grid]]) {
    const uint tot = a.T * a.N;
    if (gid >= tot) return;
    y[gid] += b[gid % a.N];
}

kernel void blk_add_inplace(device float* a         [[buffer(0)]],
                            device const float* b   [[buffer(1)]],
                            constant BlkElemArgs& p [[buffer(2)]],
                            uint gid                [[thread_position_in_grid]]) {
    if (gid >= p.N) return;
    a[gid] += b[gid];
}

kernel void blk_ffn_act(device const float* g   [[buffer(0)]],
                        device const float* u   [[buffer(1)]],
                        device float* out       [[buffer(2)]],
                        constant BlkElemArgs& a [[buffer(3)]],
                        uint gid                [[thread_position_in_grid]]) {
    if (gid >= a.N) return;
    const float x = g[gid];
    float act = 0.0f;
    if (a.mode == 0u) {
        act = x / (1.0f + exp(-x)); // SiLU
    } else if (a.mode == 1u) {
        // GELU tanh approximation
        const float k = 0.7978845608f * (x + 0.044715f * x * x * x);
        act = 0.5f * x * (1.0f + tanh(k));
    } else {
        // Exact GELU via erf approximation
        act = 0.5f * x * (1.0f + tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
    }
    out[gid] = act * u[gid];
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
    uint pad;
};

// Grid: (n_head, n_tok, 1), TG: (128, 1, 1) (4 SIMD groups split sequence length p)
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

    // Cache Q vector in registers (up to 16 elems/lane = 512 dims!)
    device const float* qp = q_in + (ulong(t) * a.n_head + h) * kd;
    float qr[16];
    const uint nk = (kd + 31u) >> 5;
    for (uint r = 0u; r < nk; ++r) {
        const uint d = (r << 5) + lane;
        qr[r] = (d < kd) ? qp[d] : 0.0f;
    }

    float acc[16];
    const uint nv = (vd + 31u) >> 5;
    for (uint r = 0u; r < nv; ++r) acc[r] = 0.0f;
    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    const uint k_nblk = kd >> 5;
    const uint v_nblk = vd >> 5;

    for (uint p = p_start + sg; p <= pos_t; p += 4u) {
        const uint slot = p % a.kv_cap;
        const ulong row_idx = ulong(slot) * a.n_head_kv + kvh;

        float dot = 0.0f;
        if (a.kv_bits == 16u) {
            device const half* kp = ((device const half*)kv_k) + row_idx * kd;
            for (uint r = 0u; r < nk; ++r) {
                const uint d = (r << 5) + lane;
                if (d < kd) dot = fma(qr[r], float(kp[d]), dot);
            }
        } else {
            device const char* kp = ((device const char*)kv_k) + row_idx * kd;
            device const half* ks = kv_ksc + row_idx * k_nblk;
            for (uint r = 0u; r < nk; ++r) {
                const uint d = (r << 5) + lane;
                if (d < kd) dot = fma(qr[r], float(kp[d]) * float(ks[r]), dot);
            }
        }
        float score = simd_sum(dot) * a.scale;
        if (a.softcap > 0.0f) score = a.softcap * tanh(score / a.softcap);

        const float m_new = max(m_sg, score);
        const float alpha = isfinite(m_sg) ? exp(m_sg - m_new) : 0.0f;
        const float w     = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        m_sg = m_new;

        if (a.kv_bits == 16u) {
            device const half* vp = ((device const half*)kv_v) + row_idx * vd;
            for (uint r = 0u; r < nv; ++r) {
                const uint d = (r << 5) + lane;
                const float vv = (d < vd) ? float(vp[d]) : 0.0f;
                acc[r] = fma(acc[r], alpha, w * vv);
            }
        } else {
            device const char* vp = ((device const char*)kv_v) + row_idx * vd;
            device const half* vs = kv_vsc + row_idx * v_nblk;
            for (uint r = 0u; r < nv; ++r) {
                const uint d = (r << 5) + lane;
                const float vv = (d < vd) ? (float(vp[d]) * float(vs[r])) : 0.0f;
                acc[r] = fma(acc[r], alpha, w * vv);
            }
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][512];
    if (lane == 0u) {
        sm_m[sg] = m_sg;
        sm_l[sg] = l_sg;
    }
    for (uint r = 0u; r < nv; ++r) {
        const uint d = (r << 5) + lane;
        if (d < vd) sm_o[sg][d] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 4-SG online softmax merge across all 128 threads
    const float m_all = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
    const float w0 = isfinite(sm_m[0]) ? exp(sm_m[0] - m_all) : 0.0f;
    const float w1 = isfinite(sm_m[1]) ? exp(sm_m[1] - m_all) : 0.0f;
    const float w2 = isfinite(sm_m[2]) ? exp(sm_m[2] - m_all) : 0.0f;
    const float w3 = isfinite(sm_m[3]) ? exp(sm_m[3] - m_all) : 0.0f;
    const float inv_l = 1.0f / max(sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3, 1e-12f);

    device float* op = out + (ulong(t) * a.n_head + h) * vd;
    for (uint d = tid; d < vd; d += 128u) {
        const float v = sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3;
        op[d] = v * inv_l;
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

    // Serial selection on lane 0 (E <= 512, K <= 16 -> < 1 us!)
    if (tid == 0u) {
        // Optional DeepSeek-V3 group-limited masking
        if (a.n_group > 1u && a.topk_group > 0u && a.topk_group < a.n_group && (E % a.n_group) == 0u) {
            const uint gsz = E / a.n_group;
            float gscore[32];
            const uint ng = min(a.n_group, 32u);
            for (uint g = 0u; g < ng; ++g) {
                float b1 = -INFINITY, b2 = -INFINITY;
                for (uint j = 0u; j < gsz; ++j) {
                    float v = sel[g * gsz + j];
                    if (v > b1) { b2 = b1; b1 = v; }
                    else if (v > b2) { b2 = v; }
                }
                gscore[g] = (gsz >= 2u) ? (b1 + b2) : b1;
            }
            bool keep[32];
            for (uint g = 0u; g < ng; ++g) keep[g] = false;
            for (uint kg = 0u; kg < a.topk_group; ++kg) {
                uint best_g = 0u;
                float best_v = -INFINITY;
                for (uint g = 0u; g < ng; ++g) {
                    if (!keep[g] && gscore[g] > best_v) { best_v = gscore[g]; best_g = g; }
                }
                keep[best_g] = true;
            }
            for (uint g = 0u; g < ng; ++g) {
                if (!keep[g]) {
                    for (uint j = 0u; j < gsz; ++j) sel[g * gsz + j] = -INFINITY;
                }
            }
        }

        uint chosen[16];
        float wts[16];
        float wsum = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            uint best_e = 0u;
            float best_s = -INFINITY;
            for (uint e = 0u; e < E; ++e) {
                if (sel[e] > best_s) { best_s = sel[e]; best_e = e; }
            }
            chosen[k] = best_e;
            sel[best_e] = -INFINITY;
            float w = prob[best_e];
            wts[k] = w;
            wsum += w;
        }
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
    uint flags; // bit0: has_shexp, bit1: has_sh_gate (sigmoid), bit2: add_to_x (residual)
};

// Grid: ((T*H + 255)/256, 1, 1), TG: (256, 1, 1)
kernel void blk_moe_combine(device const float* exp_y  [[buffer(0)]],
                            device const float* rwts   [[buffer(1)]],
                            device const float* sh_y   [[buffer(2)]],
                            device const float* sh_g   [[buffer(3)]],
                            device float* dst          [[buffer(4)]],
                            constant BlkMoeCombArgs& a [[buffer(5)]],
                            uint gid                   [[thread_position_in_grid]]) {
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
        if (v > best_v) { best_v = v; best_i = i; }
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
