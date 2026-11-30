#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline uint q4_load_u32(const device uchar* base, ulong word_idx) {
    ulong b = ulong(base);
    uint sh = uint(b & 3ul);
    const device uint* p = (const device uint*)(b & ~3ul) + word_idx;
    if (sh == 0u) return p[0];
    uint s8 = sh << 3;
    return (p[0] >> s8) | (p[1] << (32u - s8));
}

inline ushort q4_load_u16(const device uchar* base, ulong elem_idx) {
    ulong b = ulong(base);
    if ((b & 1ul) == 0ul) return ((const device ushort*)base)[elem_idx];
    const device uchar* p = base + (elem_idx << 1);
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline bool qwen_is_finite_f32(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline float clamp_f16(float x) {
    return clamp(x, -65504.0f, 65504.0f);
}

inline half f32_to_f16_clamped(float x) {
    return half(clamp(x, -65504.0f, 65504.0f));
}

inline float silu_f32(float x) {
    if (x <= -80.0f) return 0.0f;
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >=  80.0f) return 1.0f;
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ============================================================================
// 1. GatedDeltaNet: Causal Depthwise Conv1d (K=4) + SiLU + Conv State Update
//    conv_state: [3, C] (oldest at row 0, newest at row 2)
//    conv_w:     bf16 [C, 4] (taps 0..3 chronological: 0=oldest, 3=current)
//    qkv_in:     f32 [M, C]
//    qkv_out:    f32 [M, C]
// ============================================================================

struct GdnConvParams {
    uint M;
    uint C;
};

kernel void qwen_gdn_conv1d_silu(
    const device float*  qkv_in         [[buffer(0)]],
    const device ushort* conv_w         [[buffer(1)]],
    const device float*  conv_state_in  [[buffer(2)]],
    device float*        qkv_out        [[buffer(3)]],
    constant GdnConvParams& p           [[buffer(4)]],
    device float*        conv_state_out [[buffer(5)]],
    uint c                              [[thread_position_in_grid]]
) {
    if (c >= p.C) return;

    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);

    float s0 = conv_state_in[0u * p.C + c];
    float s1 = conv_state_in[1u * p.C + c];
    float s2 = conv_state_in[2u * p.C + c];

    for (uint t = 0; t < p.M; t++) {
        float x = qkv_in[(ulong)t * p.C + c];
        float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
        qkv_out[(ulong)t * p.C + c] = silu_f32(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state_out[0u * p.C + c] = s0;
    conv_state_out[1u * p.C + c] = s1;
    conv_state_out[2u * p.C + c] = s2;
}

// Parallel prefill Conv1d (K=4) + SiLU: 64x more parallelism over (C, ceil_div(M, 8))!
// Reads conv_state_in read-only (100% race-free); conv_state_out updated concurrently behind existing barrier!
kernel void qwen_gdn_conv1d_silu_prefill(
    const device float*  qkv_in        [[buffer(0)]],
    const device ushort* conv_w        [[buffer(1)]],
    const device float*  conv_state_in [[buffer(2)]],
    device float*        qkv_out       [[buffer(3)]],
    constant GdnConvParams& p          [[buffer(4)]],
    uint2 gid                          [[thread_position_in_grid]]
) {
    uint c  = gid.x;
    uint t0 = gid.y * 8u;
    if (c >= p.C || t0 >= p.M) return;

    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);

    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = conv_state_in[0u * p.C + c];
        s1 = conv_state_in[1u * p.C + c];
        s2 = conv_state_in[2u * p.C + c];
    } else {
        s0 = qkv_in[(ulong)(t0 - 3u) * p.C + c];
        s1 = qkv_in[(ulong)(t0 - 2u) * p.C + c];
        s2 = qkv_in[(ulong)(t0 - 1u) * p.C + c];
    }

    uint t_end = min(t0 + 8u, p.M);
    for (uint t = t0; t < t_end; t++) {
        float x = qkv_in[(ulong)t * p.C + c];
        float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
        qkv_out[(ulong)t * p.C + c] = silu_f32(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
}

kernel void qwen_gdn_conv_state_update(
    const device float* qkv_in         [[buffer(0)]],
    device float*       conv_state_out [[buffer(1)]],
    constant GdnConvParams& p          [[buffer(2)]],
    uint c                             [[thread_position_in_grid]]
) {
    if (c >= p.C || p.M == 0u) return;
    if (p.M >= 3u) {
        conv_state_out[0u * p.C + c] = qkv_in[(ulong)(p.M - 3u) * p.C + c];
        conv_state_out[1u * p.C + c] = qkv_in[(ulong)(p.M - 2u) * p.C + c];
        conv_state_out[2u * p.C + c] = qkv_in[(ulong)(p.M - 1u) * p.C + c];
    } else if (p.M == 2u) {
        float prev2 = conv_state_out[2u * p.C + c];
        conv_state_out[0u * p.C + c] = prev2;
        conv_state_out[1u * p.C + c] = qkv_in[0u * p.C + c];
        conv_state_out[2u * p.C + c] = qkv_in[1u * p.C + c];
    } else {
        float prev1 = conv_state_out[1u * p.C + c];
        float prev2 = conv_state_out[2u * p.C + c];
        conv_state_out[0u * p.C + c] = prev1;
        conv_state_out[1u * p.C + c] = prev2;
        conv_state_out[2u * p.C + c] = qkv_in[0u * p.C + c];
    }
}

// ============================================================================
// 2. GatedDeltaNet: Q/K Unweighted RMSNorm + Scaling + Beta/G Computation
//    qkv_conv: [M, 2*key_dim + value_dim]  (key_dim = Hk*Dk = 2048, value_dim = Hv*Dv = 6144)
//    q_out:    [M, Hk, Dk]  q = (1/Dk) * rmsnorm(q)
//    k_out:    [M, Hk, Dk]  k = (1/sqrt(Dk)) * rmsnorm(k)
// ============================================================================

struct GdnPrepParams {
    uint M;
    uint Hk;
    uint Dk;
    uint Hv;
    uint C;      // conv_dim = 2*Hk*Dk + Hv*Dv
    float eps;
};

kernel void qwen_gdn_qknorm(
    const device float* qkv_conv [[buffer(0)]],
    device float*       q_out    [[buffer(1)]],
    device float*       k_out    [[buffer(2)]],
    constant GdnPrepParams& p    [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    // Grid: (Hk * 2, M) threadgroups, each 1 simdgroup (32 threads)
    uint h_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.M || h_idx >= p.Hk * 2u) return;

    bool is_k = (h_idx >= p.Hk);
    uint hk = is_k ? (h_idx - p.Hk) : h_idx;
    uint key_dim = p.Hk * p.Dk;
    const device float* src = qkv_conv + (ulong)t * p.C + (is_k ? key_dim : 0u) + hk * p.Dk;
    device float* dst = (is_k ? k_out : q_out) + ((ulong)t * p.Hk + hk) * p.Dk;

    // Support any Dk <= 256 (multiple of 32 or general)
    float v[8];
    const uint n_vec = min((p.Dk + 31u) >> 5, 8u);
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        uint idx = i * 32u + lane;
        float x = (idx < p.Dk) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
    }
    sq = simd_sum(sq);

    float inv_rms = rsqrt(sq / float(p.Dk) + p.eps);
    float inv_scale = rsqrt(float(p.Dk));
    float mul = is_k ? (inv_rms * inv_scale) : (inv_rms * inv_scale * inv_scale);

    for (uint i = 0u; i < n_vec; ++i) {
        uint idx = i * 32u + lane;
        if (idx < p.Dk) dst[idx] = v[i] * mul;
    }
}

kernel void qwen_gdn_gates(
    const device float*  a_in    [[buffer(0)]],
    const device float*  b_in    [[buffer(1)]],
    const device ushort* A_log   [[buffer(2)]],
    const device ushort* dt_bias [[buffer(3)]],
    device float*        g_out   [[buffer(4)]],
    device float*        beta_out[[buffer(5)]],
    constant GdnPrepParams& p    [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint hv = gid.x;
    uint t  = gid.y;
    if (hv >= p.Hv || t >= p.M) return;

    ulong idx = (ulong)t * p.Hv + hv;
    float av = a_in[idx];
    float bv = b_in[idx];
    float alog = bf16_to_f32(A_log[hv]);
    float dtb  = bf16_to_f32(dt_bias[hv]);

    g_out[idx]    = exp(-exp(alog) * softplus_f32(av + dtb));
    beta_out[idx] = sigmoid_f32(bv);
}

// ============================================================================
// 2b. Fused GDN Decode Prework (M = 1..8, 128 threads/TG = 1 ch/thread!)
//     Fuses conv1d + SiLU + conv_state_update + Q/K RMSNorm/scaling + gates (g, beta)
//     into ONE single dispatch (80 TGs x 128 threads = 10,240 threads, 7 regs/thread)
//     with ZERO Q/K buf_qkv_conv_ traffic!
// ============================================================================
kernel void qwen_gdn_prework_fused(
    const device float*  qkv_in         [[buffer(0)]],
    const device ushort* conv_w         [[buffer(1)]],
    const device float*  conv_state_in  [[buffer(2)]],
    device float*        conv_state_out [[buffer(3)]],
    device float*        qkv_conv_out   [[buffer(4)]], // only V channels written
    device float*        q_out          [[buffer(5)]],
    device float*        k_out          [[buffer(6)]],
    const device float*  a_in           [[buffer(7)]],
    const device float*  b_in           [[buffer(8)]],
    const device ushort* A_log          [[buffer(9)]],
    const device ushort* dt_bias        [[buffer(10)]],
    device float*        g_out          [[buffer(11)]],
    device float*        beta_out       [[buffer(12)]],
    constant GdnPrepParams& p           [[buffer(13)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint key_dim = p.Hk * p.Dk;
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        bool active = (tid < p.Dk);
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = active ? bf16_to_f32(conv_w[c * 4u + 0u]) : 0.0f;
        float w1 = active ? bf16_to_f32(conv_w[c * 4u + 1u]) : 0.0f;
        float w2 = active ? bf16_to_f32(conv_w[c * 4u + 2u]) : 0.0f;
        float w3 = active ? bf16_to_f32(conv_w[c * 4u + 3u]) : 0.0f;
        float s0 = active ? conv_state_in[0u * p.C + c] : 0.0f;
        float s1 = active ? conv_state_in[1u * p.C + c] : 0.0f;
        float s2 = active ? conv_state_in[2u * p.C + c] : 0.0f;

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = 0; t < p.M; t++) {
            float sv = 0.0f;
            if (active) {
                float x = qkv_in[(ulong)t * p.C + c];
                sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                s0 = s1; s1 = s2; s2 = x;
            }

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            if (active) {
                out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            conv_state_out[0u * p.C + c] = s0;
            conv_state_out[1u * p.C + c] = s1;
            conv_state_out[2u * p.C + c] = s2;
        }
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    const uint Dv = (p.Hv > 0u && p.C > 2u * key_dim) ? ((p.C - 2u * key_dim) / p.Hv) : p.Dk;
    if (tid >= Dv) return;
    uint c = 2u * key_dim + hv * Dv + tid;
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
    float s0 = conv_state_in[0u * p.C + c];
    float s1 = conv_state_in[1u * p.C + c];
    float s2 = conv_state_in[2u * p.C + c];

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }

    for (uint t = 0; t < p.M; t++) {
        float x = qkv_in[(ulong)t * p.C + c];
        qkv_conv_out[(ulong)t * p.C + c] = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
        s0 = s1; s1 = s2; s2 = x;
        if (tid == 0u) {
            ulong gi = (ulong)t * p.Hv + hv;
            g_out[gi]    = exp(neg_ea * softplus_f32(a_in[gi] + dtb));
            beta_out[gi] = sigmoid_f32(b_in[gi]);
        }
    }

    conv_state_out[0u * p.C + c] = s0;
    conv_state_out[1u * p.C + c] = s1;
    conv_state_out[2u * p.C + c] = s2;
}

// ============================================================================
// 2c. Fused GDN Prefill Prework (M > 8, Dk == Dv == 128, BT=8, 128 threads/TG)
//     Fuses conv1d_silu_prefill + Q/K RMSNorm/scaling + gates (g, beta) into ONE dispatch!
//     Eliminates ~2.0 GB FP32 Q/K buf_qkv_conv_ R+W + 48 barriers + 96 launches across 48 layers (1.56x faster!).
//     Reads conv_state_in read-only (100% race-free with in-place st.conv_state);
//     caller runs lightweight qwen_gdn_conv_state_update behind the existing barrier.
//     Grid: (2*Hk + Hv, ceil_div(M, 8), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qwen_gdn_conv_qknorm_gates_prefill(
    const device float*  qkv_in        [[buffer(0)]],
    const device ushort* conv_w        [[buffer(1)]],
    const device float*  conv_state_in [[buffer(2)]],
    device float*        qkv_conv_out  [[buffer(3)]], // only V channels written
    device float*        q_out         [[buffer(4)]],
    device float*        k_out         [[buffer(5)]],
    const device float*  a_in          [[buffer(6)]],
    const device float*  b_in          [[buffer(7)]],
    const device ushort* A_log         [[buffer(8)]],
    const device ushort* dt_bias       [[buffer(9)]],
    device float*        g_out         [[buffer(10)]],
    device float*        beta_out      [[buffer(11)]],
    constant GdnPrepParams& p          [[buffer(12)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  tid                          [[thread_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sg                           [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BT = 8u;
    uint t0 = tgid.y * BT;
    if (t0 >= p.M) return;
    uint t_end = min(t0 + BT, p.M);
    const uint key_dim = p.Hk * p.Dk;

    if (tgid.x < 2u * p.Hk) {
        bool is_k = (tgid.x >= p.Hk);
        uint hk = is_k ? (tgid.x - p.Hk) : tgid.x;
        bool active = (tid < p.Dk);
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = active ? bf16_to_f32(conv_w[c * 4u + 0u]) : 0.0f;
        float w1 = active ? bf16_to_f32(conv_w[c * 4u + 1u]) : 0.0f;
        float w2 = active ? bf16_to_f32(conv_w[c * 4u + 2u]) : 0.0f;
        float w3 = active ? bf16_to_f32(conv_w[c * 4u + 3u]) : 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (active) {
            if (t0 == 0u) {
                s0 = conv_state_in[0u * p.C + c];
                s1 = conv_state_in[1u * p.C + c];
                s2 = conv_state_in[2u * p.C + c];
            } else {
                s0 = qkv_in[(ulong)(t0 - 3u) * p.C + c];
                s1 = qkv_in[(ulong)(t0 - 2u) * p.C + c];
                s2 = qkv_in[(ulong)(t0 - 1u) * p.C + c];
            }
        }

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = t0; t < t_end; t++) {
            float sv = 0.0f;
            if (active) {
                float x = qkv_in[(ulong)t * p.C + c];
                sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                s0 = s1; s1 = s2; s2 = x;
            }

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            if (active) {
                out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    uint hv = tgid.x - 2u * p.Hk;
    if (hv >= p.Hv) return;

    const uint Dv = (p.Hv > 0u && p.C > 2u * key_dim) ? ((p.C - 2u * key_dim) / p.Hv) : p.Dk;
    if (tid >= Dv) return;
    uint c = 2u * key_dim + hv * Dv + tid;
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = conv_state_in[0u * p.C + c];
        s1 = conv_state_in[1u * p.C + c];
        s2 = conv_state_in[2u * p.C + c];
    } else {
        s0 = qkv_in[(ulong)(t0 - 3u) * p.C + c];
        s1 = qkv_in[(ulong)(t0 - 2u) * p.C + c];
        s2 = qkv_in[(ulong)(t0 - 1u) * p.C + c];
    }

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }

    for (uint t = t0; t < t_end; t++) {
        float x = qkv_in[(ulong)t * p.C + c];
        qkv_conv_out[(ulong)t * p.C + c] = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
        s0 = s1; s1 = s2; s2 = x;
        if (tid == 0u) {
            ulong gi = (ulong)t * p.Hv + hv;
            g_out[gi]    = exp(neg_ea * softplus_f32(a_in[gi] + dtb));
            beta_out[gi] = sigmoid_f32(b_in[gi]);
        }
    }
}

// ============================================================================
// 3. GatedDeltaNet Recurrence Kernel (4x-dv Vectorized!)
//    1 simdgroup (32 threads) handles 4 consecutive dv values -> 4x fewer q/k/g/beta
//    reads, coalesced float4 v_val & y_out, 16 state floats/thread in registers!
//    state: [Hv, Dv, Dk] (f32)
//    y_out: [M, Hv, Dv] (f32)
// ============================================================================

struct GdnRecParams {
    uint M;
    uint Hk;
    uint Hv;
    uint Dk;
    uint Dv;
    uint C;      // conv_dim for v offset inside qkv_conv
};

inline float4 bf16x4_to_f32x4(ushort4 b) {
    return as_type<float4>(uint4(b) << 16u);
}

inline ushort4 f32x4_to_bf16x4(float4 v) {
    uint4 u = as_type<uint4>(v);
    bool4 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    uint4 rne = u + 0x7FFFu + ((u >> 16u) & 1u);
    uint4 nan_bits = (u & 0xFFFF0000u) | 0x00400000u;
    return ushort4(select(rne, nan_bits, is_nan) >> 16u);
}

inline uint qwen_hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13u;
    x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return x;
}

inline uint qwen_sr_step_seed(float g, float beta, float4 kv, float4 vv) {
    uint kh = as_type<uint>(kv.x) ^ (as_type<uint>(kv.y) * 0x85EBCA6Bu)
            ^ (as_type<uint>(kv.z) * 0xC2B2AE35u) ^ (as_type<uint>(kv.w) * 0x27D4EB2Du);
    uint vh = as_type<uint>(vv.x) ^ (as_type<uint>(vv.y) * 0x85EBCA6Bu)
            ^ (as_type<uint>(vv.z) * 0xC2B2AE35u) ^ (as_type<uint>(vv.w) * 0x27D4EB2Du);
    return as_type<uint>(g) ^ (as_type<uint>(beta) * 0x9E3779B9u) ^ (kh * 0x165667B1u) ^ (vh * 0x9E3779B1u);
}

// Deterministic, step-varying unbiased stochastic rounding for persistent BF16 ssm_state commits:
// prevents RNE decay freeze (g > 0.99805) while preserving exact BF16 values, zeros, Infs, and qNaNs.
inline ushort4 f32x4_to_bf16x4_sr(float4 v, uint seed) {
    uint4 u = as_type<uint4>(v);
    uint4 abs_u = u & 0x7FFFFFFFu;
    bool4 is_nan = abs_u > 0x7F800000u;
    bool4 is_high = abs_u >= 0x7F7F0000u;
    uint h0 = qwen_hash_u32(seed);
    uint h1 = qwen_hash_u32(seed ^ 0x9E3779B9u);
    uint4 r = uint4(h0 & 0xFFFFu, h0 >> 16u, h1 & 0xFFFFu, h1 >> 16u);
    uint4 sr = u + r;
    uint4 clamped_hi = select((u & 0x80000000u) | 0x7F7F0000u, u, abs_u >= 0x7F800000u);
    uint4 nan_bits = (u & 0xFFFF0000u) | 0x00400000u;
    uint4 special = select(clamped_hi, nan_bits, is_nan);
    return ushort4(select(sr, special, is_high) >> 16u);
}

// BF16 ssm_state (exact FP32 exponent range, 2x smaller state & 2x bandwidth, FP32 register math!)
// Bit 31 of p.C (0x80000000u) enables state-only replay (skips q_in reads, dot(s, q), and y_out writes!)
kernel void qwen_gdn_recurrence(
    const device float*  q_in      [[buffer(0)]],
    const device float*  k_in      [[buffer(1)]],
    const device float*  qkv_conv  [[buffer(2)]],
    const device float*  g_in      [[buffer(3)]],
    const device float*  beta_in   [[buffer(4)]],
    const device ushort* state_in  [[buffer(5)]],
    device float*        y_out     [[buffer(6)]],
    constant GdnRecParams& p       [[buffer(7)]],
    device ushort*       state_out [[buffer(8)]],
    uint3 gid                      [[thread_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {
    uint dv0 = gid.y * 4u;
    uint hv  = gid.z;
    if (dv0 >= p.Dv || hv >= p.Hv) return;

    const bool skip_y = (p.C & 0x80000000u) != 0u;
    const uint C      = p.C & 0x7FFFFFFFu;
    uint hk = hv / (p.Hv / p.Hk);
    uint v_offset = 2u * p.Hk * p.Dk + hv * p.Dv + dv0;
    uint base_k = lane * 4u;
    const bool k_ok = (base_k + 3u < p.Dk);

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk))) : float4(0.0f);
    float4 s1 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk))) : float4(0.0f);
    float4 s2 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk))) : float4(0.0f);
    float4 s3 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk))) : float4(0.0f);

    uint sr_seed = 0u;
    for (uint t = 0; t < p.M; t++) {
        float g    = g_in[(ulong)t * p.Hv + hv];
        float beta = beta_in[(ulong)t * p.Hv + hv];

        float4 kv = k_ok ? *((const device float4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 vv = *((const device float4*)(qkv_conv + (ulong)t * C + v_offset));
        if (t + 1u == p.M) sr_seed = qwen_sr_step_seed(g, beta, kv, vv);

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;

        float d0 = simd_sum(dot(s0, kv));
        float d1 = simd_sum(dot(s1, kv));
        float d2 = simd_sum(dot(s2, kv));
        float d3 = simd_sum(dot(s3, kv));

        float del0 = (vv.x - d0) * beta;
        float del1 = (vv.y - d1) * beta;
        float del2 = (vv.z - d2) * beta;
        float del3 = (vv.w - d3) * beta;

        s0 = fma(kv, float4(del0), s0);
        s1 = fma(kv, float4(del1), s1);
        s2 = fma(kv, float4(del2), s2);
        s3 = fma(kv, float4(del3), s3);

        if (!skip_y) {
            float4 qv = k_ok ? *((const device float4*)(q_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
            float o0 = simd_sum(dot(s0, qv));
            float o1 = simd_sum(dot(s1, qv));
            float o2 = simd_sum(dot(s2, qv));
            float o3 = simd_sum(dot(s3, qv));

            if (lane == 0u) {
                *((device float4*)(y_out + ((ulong)t * p.Hv + hv) * p.Dv + dv0)) = float4(o0, o1, o2, o3);
            }
        }
    }

    if (k_ok) {
        uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
        *((device ushort4*)(state_out + st_base + 0u * p.Dk)) = f32x4_to_bf16x4_sr(s0, row_seed ^ 0u);
        *((device ushort4*)(state_out + st_base + 1u * p.Dk)) = f32x4_to_bf16x4_sr(s1, row_seed ^ 1u);
        *((device ushort4*)(state_out + st_base + 2u * p.Dk)) = f32x4_to_bf16x4_sr(s2, row_seed ^ 2u);
        *((device ushort4*)(state_out + st_base + 3u * p.Dk)) = f32x4_to_bf16x4_sr(s3, row_seed ^ 3u);
    }
}

// Prefill FP16-intermediate GDN pipeline (cuts recurrence working set 33.5 MB -> 10.5 MB < 16 MiB L2!)
kernel void qwen_gdn_conv_qknorm_gates_prefill_f16(
    const device float*  qkv_in        [[buffer(0)]],
    const device ushort* conv_w        [[buffer(1)]],
    const device float*  conv_state_in [[buffer(2)]],
    device half*         v_out         [[buffer(3)]], // contiguous [M, Hv, Dv] FP16
    device half*         q_out         [[buffer(4)]], // [M, Hk, Dk] FP16
    device half*         k_out         [[buffer(5)]], // [M, Hk, Dk] FP16
    const device float*  a_in          [[buffer(6)]],
    const device float*  b_in          [[buffer(7)]],
    const device ushort* A_log         [[buffer(8)]],
    const device ushort* dt_bias       [[buffer(9)]],
    device float*        g_out         [[buffer(10)]],
    device float*        beta_out      [[buffer(11)]],
    constant GdnPrepParams& p          [[buffer(12)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  tid                          [[thread_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sg                           [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BT = 8u;
    uint t0 = tgid.y * BT;
    if (t0 >= p.M) return;
    uint t_end = min(t0 + BT, p.M);
    const uint key_dim = p.Hk * p.Dk;

    if (tgid.x < 2u * p.Hk) {
        bool is_k = (tgid.x >= p.Hk);
        uint hk = is_k ? (tgid.x - p.Hk) : tgid.x;
        bool active = (tid < p.Dk);
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = active ? bf16_to_f32(conv_w[c * 4u + 0u]) : 0.0f;
        float w1 = active ? bf16_to_f32(conv_w[c * 4u + 1u]) : 0.0f;
        float w2 = active ? bf16_to_f32(conv_w[c * 4u + 2u]) : 0.0f;
        float w3 = active ? bf16_to_f32(conv_w[c * 4u + 3u]) : 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        if (active) {
            if (t0 == 0u) {
                s0 = conv_state_in[0u * p.C + c];
                s1 = conv_state_in[1u * p.C + c];
                s2 = conv_state_in[2u * p.C + c];
            } else {
                s0 = qkv_in[(ulong)(t0 - 3u) * p.C + c];
                s1 = qkv_in[(ulong)(t0 - 2u) * p.C + c];
                s2 = qkv_in[(ulong)(t0 - 1u) * p.C + c];
            }
        }

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device half* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = t0; t < t_end; t++) {
            float sv = 0.0f;
            if (active) {
                float x = qkv_in[(ulong)t * p.C + c];
                sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                s0 = s1; s1 = s2; s2 = x;
            }

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            if (active) {
                out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = f32_to_f16_clamped(sv * mul);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    uint hv = tgid.x - 2u * p.Hk;
    if (hv >= p.Hv) return;

    const uint Dv = (p.Hv > 0u && p.C > 2u * key_dim) ? ((p.C - 2u * key_dim) / p.Hv) : p.Dk;
    if (tid >= Dv) return;
    uint c = 2u * key_dim + hv * Dv + tid;
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
    float s0, s1, s2;
    if (t0 == 0u) {
        s0 = conv_state_in[0u * p.C + c];
        s1 = conv_state_in[1u * p.C + c];
        s2 = conv_state_in[2u * p.C + c];
    } else {
        s0 = qkv_in[(ulong)(t0 - 3u) * p.C + c];
        s1 = qkv_in[(ulong)(t0 - 2u) * p.C + c];
        s2 = qkv_in[(ulong)(t0 - 1u) * p.C + c];
    }

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }

    for (uint t = t0; t < t_end; t++) {
        float x = qkv_in[(ulong)t * p.C + c];
        v_out[((ulong)t * p.Hv + hv) * Dv + tid] = f32_to_f16_clamped(silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)))));
        s0 = s1; s1 = s2; s2 = x;
        if (tid == 0u) {
            ulong gi = (ulong)t * p.Hv + hv;
            g_out[gi]    = exp(neg_ea * softplus_f32(a_in[gi] + dtb));
            beta_out[gi] = sigmoid_f32(b_in[gi]);
        }
    }
}

kernel void qwen_gdn_recurrence_f16(
    const device half*   q_in      [[buffer(0)]],
    const device half*   k_in      [[buffer(1)]],
    const device half*   v_in      [[buffer(2)]], // contiguous [M, Hv, Dv] FP16
    const device float*  g_in      [[buffer(3)]],
    const device float*  beta_in   [[buffer(4)]],
    const device ushort* state_in  [[buffer(5)]],
    device half*         y_out     [[buffer(6)]], // [M, Hv, Dv] FP16
    constant GdnRecParams& p       [[buffer(7)]],
    device ushort*       state_out [[buffer(8)]],
    uint3 gid                      [[thread_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {
    uint dv0 = gid.y * 4u;
    uint hv  = gid.z;
    if (dv0 >= p.Dv || hv >= p.Hv) return;

    uint hk = hv / (p.Hv / p.Hk);
    uint base_k = lane * 4u;
    const bool k_ok = (base_k + 3u < p.Dk);

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk))) : float4(0.0f);
    float4 s1 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk))) : float4(0.0f);
    float4 s2 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk))) : float4(0.0f);
    float4 s3 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk))) : float4(0.0f);

    uint sr_seed = 0u;
    for (uint t = 0; t < p.M; t++) {
        float g    = g_in[(ulong)t * p.Hv + hv];
        float beta = beta_in[(ulong)t * p.Hv + hv];

        float4 kv = k_ok ? float4(*((const device half4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k))) : float4(0.0f);
        float4 qv = k_ok ? float4(*((const device half4*)(q_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k))) : float4(0.0f);
        float4 vv = float4(*((const device half4*)(v_in + ((ulong)t * p.Hv + hv) * p.Dv + dv0)));
        if (t + 1u == p.M) sr_seed = qwen_sr_step_seed(g, beta, kv, vv);

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;

        float d0 = simd_sum(dot(s0, kv));
        float d1 = simd_sum(dot(s1, kv));
        float d2 = simd_sum(dot(s2, kv));
        float d3 = simd_sum(dot(s3, kv));

        float del0 = (vv.x - d0) * beta;
        float del1 = (vv.y - d1) * beta;
        float del2 = (vv.z - d2) * beta;
        float del3 = (vv.w - d3) * beta;

        s0 = fma(kv, float4(del0), s0);
        s1 = fma(kv, float4(del1), s1);
        s2 = fma(kv, float4(del2), s2);
        s3 = fma(kv, float4(del3), s3);

        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv));
        float o3 = simd_sum(dot(s3, qv));

        if (lane == 0u) {
            *((device half4*)(y_out + ((ulong)t * p.Hv + hv) * p.Dv + dv0)) = half4(
                f32_to_f16_clamped(o0), f32_to_f16_clamped(o1),
                f32_to_f16_clamped(o2), f32_to_f16_clamped(o3));
        }
    }

    if (k_ok) {
        uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
        *((device ushort4*)(state_out + st_base + 0u * p.Dk)) = f32x4_to_bf16x4_sr(s0, row_seed ^ 0u);
        *((device ushort4*)(state_out + st_base + 1u * p.Dk)) = f32x4_to_bf16x4_sr(s1, row_seed ^ 1u);
        *((device ushort4*)(state_out + st_base + 2u * p.Dk)) = f32x4_to_bf16x4_sr(s2, row_seed ^ 2u);
        *((device ushort4*)(state_out + st_base + 3u * p.Dk)) = f32x4_to_bf16x4_sr(s3, row_seed ^ 3u);
    }
}

// ============================================================================
// 4. GatedDeltaNet: Gated RMSNorm (rmsnorm(y, weight) * silu(z))
//    1 simdgroup (32 threads) per (hv, t), Dv=128 -> 4 elements/lane
// ============================================================================

struct GdnNormParams {
    uint M;
    uint Hv;
    uint Dv;
    float eps;
};

kernel void qwen_gdn_rmsnorm_gated(
    const device float*  y_in   [[buffer(0)]],
    const device float*  z_in   [[buffer(1)]],
    const device ushort* weight [[buffer(2)]],
    device float*        out    [[buffer(3)]],
    constant GdnNormParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint t  = tgid.y;
    if (hv >= p.Hv || t >= p.M) return;

    ulong off = ((ulong)t * p.Hv + hv) * p.Dv;
    const device float* yp = y_in + off;
    const device float* zp = z_in + off;
    device float* op = out + off;

    float yv[8];
    const uint n_vec = min((p.Dv + 31u) >> 5, 8u);
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        uint idx = i * 32u + lane;
        float y = (idx < p.Dv) ? yp[idx] : 0.0f;
        yv[i] = y;
        sq = fma(y, y, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);

    for (uint i = 0u; i < n_vec; ++i) {
        uint idx = i * 32u + lane;
        if (idx < p.Dv) {
            op[idx] = yv[i] * inv_rms * bf16_to_f32(weight[idx]) * silu_f32(zp[idx]);
        }
    }
}

// FP16-output variant feeding 13.5 TFLOPS qmm_q4_g64_tiled_f16x directly (halves output bandwidth!)
kernel void qwen_gdn_rmsnorm_gated_f16(
    const device float*  y_in   [[buffer(0)]],
    const device float*  z_in   [[buffer(1)]],
    const device ushort* weight [[buffer(2)]],
    device half*         out    [[buffer(3)]],
    constant GdnNormParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint t  = tgid.y;
    if (hv >= p.Hv || t >= p.M) return;

    ulong off = ((ulong)t * p.Hv + hv) * p.Dv;
    const device float* yp = y_in + off;
    const device float* zp = z_in + off;
    device half* op = out + off;

    float yv[8];
    const uint n_vec = min((p.Dv + 31u) >> 5, 8u);
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        uint idx = i * 32u + lane;
        float y = (idx < p.Dv) ? yp[idx] : 0.0f;
        yv[i] = y;
        sq = fma(y, y, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);

    for (uint i = 0u; i < n_vec; ++i) {
        uint idx = i * 32u + lane;
        if (idx < p.Dv) {
            op[idx] = f32_to_f16_clamped(yv[i] * inv_rms * bf16_to_f32(weight[idx]) * silu_f32(zp[idx]));
        }
    }
}

// FP16-input + FP16-output gated RMSNorm paired with qwen_gdn_recurrence_f16
kernel void qwen_gdn_rmsnorm_gated_f16_in(
    const device half*   y_in   [[buffer(0)]],
    const device float*  z_in   [[buffer(1)]],
    const device ushort* weight [[buffer(2)]],
    device half*         out    [[buffer(3)]],
    constant GdnNormParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint t  = tgid.y;
    if (hv >= p.Hv || t >= p.M) return;

    ulong off = ((ulong)t * p.Hv + hv) * p.Dv;
    const device half*  yp = y_in + off;
    const device float* zp = z_in + off;
    device half* op = out + off;

    float yv[8];
    const uint n_vec = min((p.Dv + 31u) >> 5, 8u);
    float sq = 0.0f;
    for (uint i = 0u; i < n_vec; ++i) {
        uint idx = i * 32u + lane;
        float y = (idx < p.Dv) ? float(yp[idx]) : 0.0f;
        yv[i] = y;
        sq = fma(y, y, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);

    for (uint i = 0u; i < n_vec; ++i) {
        uint idx = i * 32u + lane;
        if (idx < p.Dv) {
            op[idx] = f32_to_f16_clamped(yv[i] * inv_rms * bf16_to_f32(weight[idx]) * silu_f32(zp[idx]));
        }
    }
}

// ============================================================================
// 5. Full Attention Prep:
//    - Split q_proj [M, Hq, 2*D] into Q [M, Hq, D] + gate [M, Hq, D]
//    - Apply q_norm + partial NeoX RoPE (rotary_dim=64) to Q
//    - Apply k_norm + partial NeoX RoPE (rotary_dim=64) to K, write K & V (half) to KV cache
// ============================================================================

struct FullAttnParams {
    uint  M;
    uint  Hq;
    uint  Hkv;
    uint  D;            // 256 (or 128, 64)
    uint  rotary_dim;   // 64 (or any even <= D)
    uint  pos;          // starting KV cache position
    uint  kv_len;       // total KV length after appending M tokens (pos + M)
    float rope_theta;
    float eps;
    float scale;        // 1/sqrt(D)
    uint  num_splits;
    int   rope_offset;  // M-RoPE delta after images (0 for pure text!)
    uint  win_sink;     // 0 = dense; >0 = windowed attention sink tiles (e.g. 4 = 128 tok)
    uint  win_recent;   // 0 = dense; >win_sink = first recent tile (e.g. total_tiles - 124)
};

// General NeoX split-half RoPE over register array v[0..7] (32 lanes x up to 8 = 256 dims).
// Exact for ANY even rotary_dim <= D <= 256 (0 shuffles for rotary_dim in {64, 128, 192, 256}).
inline void qwen_apply_rope_regs(
    thread float (&v)[8],
    uint D,
    uint rotary_dim,
    float rope_theta,
    int pos_val,
    const device int* pos3d_row,
    bool use_mrope,
    uint lane
) {
    const uint rot = min(rotary_dim, min(D, 256u)) & ~1u;
    const uint half_rot = rot >> 1;
    if (half_rot == 0u) return;
    const float neg_log2_theta = -log2(rope_theta);
    const float inv_rot = 2.0f / float(rot);
    if ((half_rot & 31u) == 0u) {
        const uint hr_blocks = min(half_rot >> 5, 4u);
        for (uint b = 0u; b < hr_blocks; ++b) {
            uint j = b * 32u + lane;
            float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
            float pos_f = use_mrope ? float(pos3d_row[j % 3u]) : float(pos_val);
            float c;
            float s = sincos(pos_f * freq, c);
            float x0 = v[b];
            float x1 = v[b + hr_blocks];
            v[b]             = fma(x0, c, -x1 * s);
            v[b + hr_blocks] = fma(x1, c,  x0 * s);
        }
    } else {
        const uint n_blk = (half_rot + 31u) >> 5;
        const uint off = half_rot & 31u;
        const uint max_blk = (min(D, 256u) > 0u) ? ((min(D, 256u) - 1u) >> 5) : 0u;
        for (uint b = 0u; b < n_blk; ++b) {
            const uint base_k = b * 32u + half_rot;
            const uint blk0 = min(base_k >> 5, max_blk);
            const uint blk1 = min(blk0 + 1u, max_blk);
            const uint src_l0 = min(lane + off, 31u);
            const uint src_l1 = (lane + off >= 32u) ? (lane + off - 32u) : 0u;
            const float sh0 = simd_shuffle(v[blk0], src_l0);
            const float sh1 = simd_shuffle(v[blk1], src_l1);
            const float x1 = (lane + off < 32u) ? sh0 : sh1;
            const uint j = b * 32u + lane;
            float r0 = v[b];
            float r1 = 0.0f;
            if (j < half_rot) {
                float freq = exp2(neg_log2_theta * (float(j) * inv_rot));
                float pos_f = use_mrope ? float(pos3d_row[j % 3u]) : float(pos_val);
                float c;
                float s = sincos(pos_f * freq, c);
                float x0 = v[b];
                r0 = fma(x0, c, -x1 * s);
                r1 = fma(x1, c,  x0 * s);
            }
            const uint dst_l0 = (lane >= off) ? (lane - off) : 0u;
            const uint dst_l1 = min(lane + (32u - off), 31u);
            const float p_r1_0 = simd_shuffle(r1, dst_l0);
            const float p_r1_1 = simd_shuffle(r1, dst_l1);
            const uint hi_end = min((b + 1u) * 32u, half_rot) + half_rot;
            if (j < half_rot) {
                v[b] = r0;
            }
            const uint d0 = blk0 * 32u + lane;
            if (d0 >= base_k && d0 < hi_end) {
                v[blk0] = p_r1_0;
            }
            const uint d1 = blk1 * 32u + lane;
            if (blk1 != blk0 && d1 >= base_k && d1 < hi_end) {
                v[blk1] = p_r1_1;
            }
        }
    }
}

kernel void qwen_full_attn_q_prep(
    const device float*  q_proj  [[buffer(0)]],
    const device ushort* q_norm  [[buffer(1)]],
    device float*        q_out   [[buffer(2)]],
    device float*        gate_out[[buffer(3)]],
    constant FullAttnParams& p   [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.M) return;

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* qdst = q_out + ((ulong)t * p.Hq + h) * p.D;
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float v[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, int(p.pos + t) + p.rope_offset, nullptr, false, lane);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) qdst[idx] = v[i];
    }
}

// Fused Q-prep + pre-scaled (by scale_log2) FP16 packed [Hq, M_pad, D] output for hierarchical FA-2
kernel void qwen_full_attn_q_prep_hier(
    const device float*  q_proj  [[buffer(0)]],
    const device ushort* q_norm  [[buffer(1)]],
    device half*         q_h_out [[buffer(2)]],
    device float*        gate_out[[buffer(3)]],
    constant FullAttnParams& p   [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    uint M_pad = (p.M + 63u) & ~63u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= M_pad) return;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    device half* qhdst = q_h_out + ((ulong)h * M_pad + t) * p.D;
    if (t >= p.M) {
        for (uint i = 0; i < n_vec; i++) {
            uint idx = i * 32u + lane;
            if (idx < p.D) qhdst[idx] = 0.0h;
        }
        return;
    }

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    float v[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, int(p.pos + t) + p.rope_offset, nullptr, false, lane);

    const float scale_log2 = p.scale * 1.4426950408889634f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) qhdst[idx] = f32_to_f16_clamped(v[i] * scale_log2);
    }
}

kernel void qwen_full_attn_q_prep_mrope_hier(
    const device float*  q_proj  [[buffer(0)]],
    const device ushort* q_norm  [[buffer(1)]],
    device half*         q_h_out [[buffer(2)]],
    device float*        gate_out[[buffer(3)]],
    constant FullAttnParams& p   [[buffer(4)]],
    const device int*    pos3d   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    uint M_pad = (p.M + 63u) & ~63u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= M_pad) return;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    device half* qhdst = q_h_out + ((ulong)h * M_pad + t) * p.D;
    if (t >= p.M) {
        for (uint i = 0; i < n_vec; i++) {
            uint idx = i * 32u + lane;
            if (idx < p.D) qhdst[idx] = 0.0h;
        }
        return;
    }

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    float v[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, 0, pos3d + (ulong)t * 3ul, true, lane);

    const float scale_log2 = p.scale * 1.4426950408889634f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) qhdst[idx] = f32_to_f16_clamped(v[i] * scale_log2);
    }
}

kernel void qwen_full_attn_kv_prep(
    const device float*  k_proj   [[buffer(0)]],
    const device float*  v_proj   [[buffer(1)]],
    const device ushort* k_norm   [[buffer(2)]],
    device half*         k_cache  [[buffer(3)]],  // [max_seq, Hkv, D]
    device half*         v_cache  [[buffer(4)]],  // [max_seq, Hkv, D]
    constant FullAttnParams& p    [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;
    ulong cache_off = ((ulong)(p.pos + t) * p.Hkv + h) * p.D;
    device half* kdst = k_cache + cache_off;
    device half* vdst = v_cache + cache_off;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float v[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? ksrc[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) vdst[idx] = f32_to_f16_clamped(vsrc[idx]);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, int(p.pos + t) + p.rope_offset, nullptr, false, lane);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) kdst[idx] = f32_to_f16_clamped(v[i]);
    }
}

// 3D Interleaved M-RoPE variants (mrope_section=[11, 11, 10] -> axis = j % 3!)
// pos3d: int [M, 3] = (pos_t, pos_h, pos_w) per token in this chunk!
kernel void qwen_full_attn_q_prep_mrope(
    const device float*  q_proj  [[buffer(0)]],
    const device ushort* q_norm  [[buffer(1)]],
    device float*        q_out   [[buffer(2)]],
    device float*        gate_out[[buffer(3)]],
    constant FullAttnParams& p   [[buffer(4)]],
    const device int*    pos3d   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.M) return;

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* qdst = q_out + ((ulong)t * p.Hq + h) * p.D;
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float v[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, 0, pos3d + (ulong)t * 3ul, true, lane);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) qdst[idx] = v[i];
    }
}

kernel void qwen_full_attn_kv_prep_mrope(
    const device float*  k_proj   [[buffer(0)]],
    const device float*  v_proj   [[buffer(1)]],
    const device ushort* k_norm   [[buffer(2)]],
    device half*         k_cache  [[buffer(3)]],
    device half*         v_cache  [[buffer(4)]],
    constant FullAttnParams& p    [[buffer(5)]],
    const device int*    pos3d    [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;
    ulong cache_off = ((ulong)(p.pos + t) * p.Hkv + h) * p.D;
    device half* kdst = k_cache + cache_off;
    device half* vdst = v_cache + cache_off;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float v[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? ksrc[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) vdst[idx] = f32_to_f16_clamped(vsrc[idx]);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, 0, pos3d + (ulong)t * 3ul, true, lane);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) kdst[idx] = f32_to_f16_clamped(v[i]);
    }
}

struct ScatterEmbedParams {
    uint count;
    uint D;
};

// Scatter pre-encoded vision embeddings onto <|image_pad|> rows of hid [M, D]
kernel void qwen_scatter_embeds(
    const device float*  vis_emb  [[buffer(0)]], // [count, D]
    const device uint*   row_ids  [[buffer(1)]], // [count]
    device float*        hid      [[buffer(2)]], // [M, D]
    constant ScatterEmbedParams& p [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint k = gid.y;
    if (d >= p.D || k >= p.count) return;
    hid[(ulong)row_ids[k] * p.D + d] = vis_emb[(ulong)k * p.D + d];
}

// ============================================================================
// 7. MTP Drafter Input Fusion:
//    out[row, 0..D-1]   = rmsnorm(embed[row], w_emb)
//    out[row, D..2*D-1] = rmsnorm(hidden[row], w_hid)
// ============================================================================

struct MtpConcatParams {
    uint  M;
    uint  D;
    float eps;
    uint  V;
};

kernel void qwen_mtp_concat_norm(
    const device float*  emb   [[buffer(0)]],
    const device float*  hid   [[buffer(1)]],
    const device ushort* w_emb [[buffer(2)]],
    const device ushort* w_hid [[buffer(3)]],
    device float*        out   [[buffer(4)]], // [M, 2*D]
    constant MtpConcatParams& p [[buffer(5)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const device float* ep = emb + (ulong)row * p.D;
    const device float* hp = hid + (ulong)row * p.D;
    device float* op = out + (ulong)row * (2u * p.D);

    float sq_e = 0.0f, sq_h = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float ve = ep[i], vh = hp[i];
        sq_e = fma(ve, ve, sq_e);
        sq_h = fma(vh, vh, sq_h);
    }
    sq_e = simd_sum(sq_e);
    sq_h = simd_sum(sq_h);

    threadgroup float se[32], sh[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;
    if (lane == 0u) { se[sg] = sq_e; sh[sg] = sq_h; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float te = simd_sum((lane < nsg) ? se[lane] : 0.0f);
        float th = simd_sum((lane < nsg) ? sh[lane] : 0.0f);
        if (lane == 0u) {
            se[0] = rsqrt(te / float(p.D) + p.eps);
            sh[0] = rsqrt(th / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ire = se[0], irh = sh[0];

    for (uint i = tid; i < p.D; i += tg_size) {
        op[i]       = ep[i] * ire * bf16_to_f32(w_emb[i]);
        op[p.D + i] = hp[i] * irh * bf16_to_f32(w_hid[i]);
    }
}

// Fused Q4 Embed + Dual Pre-FC RMSNorm -> FP16 [M, 2*D] for FP16-X mtp.fc!
kernel void qwen_mtp_embed_concat_f16(
    const device uchar*  emb_W [[buffer(0)]],
    const device uchar*  emb_S [[buffer(1)]],
    const device uchar*  emb_B [[buffer(2)]],
    const device int*    ids   [[buffer(3)]],
    const device float*  hid   [[buffer(4)]],
    const device ushort* w_emb [[buffer(5)]],
    const device ushort* w_hid [[buffer(6)]],
    device half*         out   [[buffer(7)]], // FP16 [M, 2*D]
    constant MtpConcatParams& p [[buffer(8)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const int raw_tok = ids[row];
    const uint tok = (raw_tok >= 0 && uint(raw_tok) < p.V) ? uint(raw_tok) : 0u;
    const uint KW = p.D >> 3;
    const uint KG = p.D >> 6;
    const ulong w_base = (ulong)tok * KW;
    const ulong s_base = (ulong)tok * KG;
    const device float*  hp = hid + (ulong)row * p.D;
    device half*         op = out + (ulong)row * (2u * p.D);

    threadgroup float se[32], sh[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D == 5120u && tg_size == 256u) {
        float ve_reg[20], vh_reg[20];
        float sq_e = 0.0f, sq_h = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 20u; k++) {
            uint i = k * 256u + tid;
            uint word = q4_load_u32(emb_W, w_base + (i >> 3));
            float q = float((word >> ((i & 7u) * 4u)) & 15u);
            uint g = i >> 6;
            float ve = fma(q, bf16_to_f32(q4_load_u16(emb_S, s_base + g)), bf16_to_f32(q4_load_u16(emb_B, s_base + g)));
            float vh = hp[i];
            ve_reg[k] = ve;
            vh_reg[k] = vh;
            sq_e = fma(ve, ve, sq_e);
            sq_h = fma(vh, vh, sq_h);
        }
        sq_e = simd_sum(sq_e);
        sq_h = simd_sum(sq_h);
        if (lane == 0u) { se[sg] = sq_e; sh[sg] = sq_h; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float te = simd_sum((lane < nsg) ? se[lane] : 0.0f);
            float th = simd_sum((lane < nsg) ? sh[lane] : 0.0f);
            if (lane == 0u) {
                se[0] = rsqrt(te / float(p.D) + p.eps);
                sh[0] = rsqrt(th / float(p.D) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ire = se[0], irh = sh[0];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 20u; k++) {
            uint i = k * 256u + tid;
            op[i]       = f32_to_f16_clamped(ve_reg[k] * ire * bf16_to_f32(w_emb[i]));
            op[p.D + i] = f32_to_f16_clamped(vh_reg[k] * irh * bf16_to_f32(w_hid[i]));
        }
    } else {
        float sq_e = 0.0f, sq_h = 0.0f;
        for (uint i = tid; i < p.D; i += tg_size) {
            uint word = q4_load_u32(emb_W, w_base + (i >> 3));
            float q = float((word >> ((i & 7u) * 4u)) & 15u);
            uint g = i >> 6;
            float ve = fma(q, bf16_to_f32(q4_load_u16(emb_S, s_base + g)), bf16_to_f32(q4_load_u16(emb_B, s_base + g)));
            float vh = hp[i];
            sq_e = fma(ve, ve, sq_e);
            sq_h = fma(vh, vh, sq_h);
        }
        sq_e = simd_sum(sq_e);
        sq_h = simd_sum(sq_h);
        if (lane == 0u) { se[sg] = sq_e; sh[sg] = sq_h; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float te = simd_sum((lane < nsg) ? se[lane] : 0.0f);
            float th = simd_sum((lane < nsg) ? sh[lane] : 0.0f);
            if (lane == 0u) {
                se[0] = rsqrt(te / float(p.D) + p.eps);
                sh[0] = rsqrt(th / float(p.D) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ire = se[0], irh = sh[0];
        for (uint i = tid; i < p.D; i += tg_size) {
            uint word = q4_load_u32(emb_W, w_base + (i >> 3));
            float q = float((word >> ((i & 7u) * 4u)) & 15u);
            uint g = i >> 6;
            float ve = fma(q, bf16_to_f32(q4_load_u16(emb_S, s_base + g)), bf16_to_f32(q4_load_u16(emb_B, s_base + g)));
            op[i]       = f32_to_f16_clamped(ve * ire * bf16_to_f32(w_emb[i]));
            op[p.D + i] = f32_to_f16_clamped(hp[i] * irh * bf16_to_f32(w_hid[i]));
        }
    }
}

// ============================================================================
// 8. Native Zero-Copy IOSurface ANE MLP Packing & Output Addition Kernels
//    - qwen_rmsnorm_ane_pack: Fuses post_attn RMSNorm + optional inv1 SmoothQuant
//      + per-row scale r = max|x'| + 1e-4 + [x'/r | r | 0] FP16 straight into
//      the ANE CVPixelBuffer/IOSurface MTLTexture (ZERO CPU memcpy!)
//    - qwen_ane_add_output: Adds ANE FP16 down_proj directly from output IOSurface
//      onto buf_hidden_!
// ============================================================================

struct AnePackParams {
    uint  M;          // active rows in this sub-block (<= block_rows, e.g. 256)
    uint  block_rows; // ANE IOSurface height (e.g. 256)
    uint  D;          // hidden_size (5120)
    uint  PW;         // packed width (5184)
    uint  has_inv1;   // 0 if inv1 == 1.0 everywhere, 1 if inv1 buffer provided
    float eps;
};

kernel void qwen_rmsnorm_ane_pack(
    const device float*  hid    [[buffer(0)]],
    const device ushort* norm_w [[buffer(1)]],
    const device float*  inv1   [[buffer(2)]],
    texture2d<half, access::write> ane_in [[texture(0)]],
    constant AnePackParams& p   [[buffer(3)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (row >= p.block_rows) return;

    if (row >= p.M) {
        for (uint i = tid; i < p.PW; i += tg_size) {
            ane_in.write(half4(0.0h), uint2(i, row));
        }
        return;
    }

    const device float* hp = hid + (ulong)row * p.D;
    threadgroup float smem_sq[32];
    threadgroup float smem_max[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D <= 5120u && tg_size == 256u) {
        // Fast register-cached path for D <= 5120 (0.5B..27B, bounds-safe for any D!)
        uint n_k = (p.D + 255u) >> 8;
        float vals[20];
        float sq = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            float v = (idx < p.D) ? hp[idx] : 0.0f;
            vals[k] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem_sq[lane] : 0.0f);
            if (lane == 0u) smem_sq[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem_sq[0];

        float amax = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                float w = bf16_to_f32(norm_w[idx]);
                float s = p.has_inv1 ? inv1[idx] : 1.0f;
                float v = vals[k] * inv_rms * w * s;
                vals[k] = v;
                amax = max(amax, fabs(v));
            }
        }
        amax = simd_max(amax);
        if (lane == 0u) smem_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_max((lane < nsg) ? smem_max[lane] : 0.0f);
            if (lane == 0u) smem_max[0] = tot + 1e-4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half r_h = f32_to_f16_clamped(smem_max[0]);
        float inv_r = (float(r_h) > 0.0f) ? (1.0f / float(r_h)) : 0.0f;

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                ane_in.write(half4(f32_to_f16_clamped(vals[k] * inv_r), 0.0h, 0.0h, 0.0h), uint2(idx, row));
            }
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(r_h, 0.0h, 0.0h, 0.0h), uint2(p.D, row));
        }
    } else {
        // General path for D > 5120 (e.g. 32B/72B)
        float sq = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float v = hp[idx];
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem_sq[lane] : 0.0f);
            if (lane == 0u) smem_sq[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem_sq[0];

        float amax = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            amax = max(amax, fabs(hp[idx] * inv_rms * w * s));
        }
        amax = simd_max(amax);
        if (lane == 0u) smem_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_max((lane < nsg) ? smem_max[lane] : 0.0f);
            if (lane == 0u) smem_max[0] = tot + 1e-4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half r_h = f32_to_f16_clamped(smem_max[0]);
        float inv_r = (float(r_h) > 0.0f) ? (1.0f / float(r_h)) : 0.0f;

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            float v = hp[idx] * inv_rms * w * s;
            ane_in.write(half4(f32_to_f16_clamped(v * inv_r), 0.0h, 0.0h, 0.0h), uint2(idx, row));
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(r_h, 0.0h, 0.0h, 0.0h), uint2(p.D, row));
        }
    }
    if (p.PW > p.D + 1u) {
        for (uint j = tid; j < (p.PW - p.D - 1u); j += tg_size) {
            ane_in.write(half4(0.0h), uint2(p.D + 1u + j, row));
        }
    }
}

struct AneAddParams {
    uint M;
    uint D;
    uint num_pieces;
};

kernel void qwen_ane_add_output(
    texture2d<half, access::read> ane_out0 [[texture(0)]],
    texture2d<half, access::read> ane_out1 [[texture(1)]],
    device float*                 hid      [[buffer(0)]],
    constant AneAddParams&        p        [[buffer(1)]],
    uint2 gid                              [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.D || row >= p.M) return;

    float v = float(ane_out0.read(uint2(col, row)).x);
    if (p.num_pieces > 1u) {
        v += float(ane_out1.read(uint2(col, row)).x);
    }
    hid[(ulong)row * p.D + col] += v;
}

struct AneAddNormParams {
    uint  M;
    uint  D;
    uint  num_pieces;
    float eps;
};

// Fused ANE output residual add + next layer's input RMSNorm in ONE pass!
// Eliminates 126 kernel launches, 126 barriers, and 2.5 GB of hid_buf traffic per 1024-tok chunk!
kernel void qwen_ane_add_and_rmsnorm(
    texture2d<half, access::read> ane_out0 [[texture(0)]],
    texture2d<half, access::read> ane_out1 [[texture(1)]],
    device float*                 hid      [[buffer(0)]],
    const device ushort*          norm_w   [[buffer(1)]],
    device float*                 normed   [[buffer(2)]],
    constant AneAddNormParams&    p        [[buffer(3)]],
    uint row                               [[threadgroup_position_in_grid]],
    uint tid                               [[thread_position_in_threadgroup]],
    uint tg_size                           [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    device float* hp = hid + (ulong)row * p.D;
    device float* np = normed + (ulong)row * p.D;

    threadgroup float smem[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D <= 5120u && tg_size == 256u) {
        uint n_k = (p.D + 255u) >> 8;
        float vals[20];
        float sq = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                float av = float(ane_out0.read(uint2(idx, row)).x);
                if (p.num_pieces > 1u) av += float(ane_out1.read(uint2(idx, row)).x);
                float h = hp[idx] + av;
                hp[idx] = h;
                vals[k] = h;
                sq = fma(h, h, sq);
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                np[idx] = vals[k] * inv_rms * bf16_to_f32(norm_w[idx]);
            }
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float av = float(ane_out0.read(uint2(idx, row)).x);
            if (p.num_pieces > 1u) av += float(ane_out1.read(uint2(idx, row)).x);
            float h = hp[idx] + av;
            hp[idx] = h;
            sq = fma(h, h, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            np[idx] = hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]);
        }
    }
}

// FP16-output variant: adds ANE output + writes FP16 normed directly for 13.5 TFLOPS qmm_q4_g64_tiled_f16x!
kernel void qwen_ane_add_and_rmsnorm_f16(
    texture2d<half, access::read> ane_out0 [[texture(0)]],
    texture2d<half, access::read> ane_out1 [[texture(1)]],
    device float*                 hid      [[buffer(0)]],
    const device ushort*          norm_w   [[buffer(1)]],
    device half*                  normed   [[buffer(2)]],
    constant AneAddNormParams&    p        [[buffer(3)]],
    uint row                               [[threadgroup_position_in_grid]],
    uint tid                               [[thread_position_in_threadgroup]],
    uint tg_size                           [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    device float* hp = hid + (ulong)row * p.D;
    device half*  np = normed + (ulong)row * p.D;

    threadgroup float smem[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D <= 5120u && tg_size == 256u) {
        uint n_k = (p.D + 255u) >> 8;
        float vals[20];
        float sq = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                float av = float(ane_out0.read(uint2(idx, row)).x);
                if (p.num_pieces > 1u) av += float(ane_out1.read(uint2(idx, row)).x);
                float h = hp[idx] + av;
                hp[idx] = h;
                vals[k] = h;
                sq = fma(h, h, sq);
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                np[idx] = f32_to_f16_clamped(vals[k] * inv_rms * bf16_to_f32(norm_w[idx]));
            }
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float av = float(ane_out0.read(uint2(idx, row)).x);
            if (p.num_pieces > 1u) av += float(ane_out1.read(uint2(idx, row)).x);
            float h = hp[idx] + av;
            hp[idx] = h;
            sq = fma(h, h, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            np[idx] = f32_to_f16_clamped(hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]));
        }
    }
}

// ============================================================================
// 8b. 4D conv1x1 Planar IOSurface ANE MLP Pack / Output-Add / Fused-Norm Kernels
//     Drop-in ABI parity with Section 8 (identical buffers, params, and grids!).
//     CoreML 4D [1, C, 1, S] CVPixelBuffer / R16Float MTLTexture layout:
//       - Input  texture: width = S (block_rows), height = PW (5184) -> uint2(row, ch)
//       - Output texture: width = S (block_rows), height = D  (5120) -> uint2(row, col)
//     Zero changes to existing 2D kernels above; host selects via ane_->is_conv4d().
// ============================================================================

kernel void qwen_rmsnorm_ane_pack_conv4d(
    const device float*  hid    [[buffer(0)]],
    const device ushort* norm_w [[buffer(1)]],
    const device float*  inv1   [[buffer(2)]],
    texture2d<half, access::write> ane_in [[texture(0)]],
    constant AnePackParams& p   [[buffer(3)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]
) {
    if (row >= p.block_rows) return;

    if (row >= p.M) {
        for (uint i = tid; i < p.PW; i += tg_size) {
            ane_in.write(half4(0.0h), uint2(row, i));
        }
        return;
    }

    const device float* hp = hid + (ulong)row * p.D;
    threadgroup float smem_sq[32];
    threadgroup float smem_max[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D <= 5120u && tg_size == 256u) {
        uint n_k = (p.D + 255u) >> 8;
        float vals[20];
        float sq = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            float v = (idx < p.D) ? hp[idx] : 0.0f;
            vals[k] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem_sq[lane] : 0.0f);
            if (lane == 0u) smem_sq[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem_sq[0];

        float amax = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                float w = bf16_to_f32(norm_w[idx]);
                float s = p.has_inv1 ? inv1[idx] : 1.0f;
                float v = vals[k] * inv_rms * w * s;
                vals[k] = v;
                amax = max(amax, fabs(v));
            }
        }
        amax = simd_max(amax);
        if (lane == 0u) smem_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_max((lane < nsg) ? smem_max[lane] : 0.0f);
            if (lane == 0u) smem_max[0] = tot + 1e-4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r_scale = smem_max[0];
        half  r_h     = f32_to_f16_clamped(r_scale);
        float inv_r   = 1.0f / float(r_h);

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                ane_in.write(half4(f32_to_f16_clamped(vals[k] * inv_r), 0.0h, 0.0h, 0.0h), uint2(row, idx));
            }
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(r_h, 0.0h, 0.0h, 0.0h), uint2(row, p.D));
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float v = hp[idx];
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem_sq[lane] : 0.0f);
            if (lane == 0u) smem_sq[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem_sq[0];

        float amax = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            amax = max(amax, fabs(hp[idx] * inv_rms * w * s));
        }
        amax = simd_max(amax);
        if (lane == 0u) smem_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_max((lane < nsg) ? smem_max[lane] : 0.0f);
            if (lane == 0u) smem_max[0] = tot + 1e-4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r_scale = smem_max[0];
        half  r_h     = f32_to_f16_clamped(r_scale);
        float inv_r   = 1.0f / float(r_h);

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            float v = hp[idx] * inv_rms * w * s;
            ane_in.write(half4(f32_to_f16_clamped(v * inv_r), 0.0h, 0.0h, 0.0h), uint2(row, idx));
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(r_h, 0.0h, 0.0h, 0.0h), uint2(row, p.D));
        }
    }
    if (p.PW > p.D + 1u) {
        for (uint j = tid; j < (p.PW - p.D - 1u); j += tg_size) {
            ane_in.write(half4(0.0h), uint2(row, p.D + 1u + j));
        }
    }
}

kernel void qwen_ane_add_output_conv4d(
    texture2d<half, access::read> ane_out0 [[texture(0)]],
    texture2d<half, access::read> ane_out1 [[texture(1)]],
    device float*                 hid      [[buffer(0)]],
    constant AneAddParams&        p        [[buffer(1)]],
    uint2 gid                              [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.D || row >= p.M) return;

    float v = float(ane_out0.read(uint2(row, col)).x);
    if (p.num_pieces > 1u) {
        v += float(ane_out1.read(uint2(row, col)).x);
    }
    hid[(ulong)row * p.D + col] += v;
}

kernel void qwen_ane_add_and_rmsnorm_conv4d(
    texture2d<half, access::read> ane_out0 [[texture(0)]],
    texture2d<half, access::read> ane_out1 [[texture(1)]],
    device float*                 hid      [[buffer(0)]],
    const device ushort*          norm_w   [[buffer(1)]],
    device float*                 normed   [[buffer(2)]],
    constant AneAddNormParams&    p        [[buffer(3)]],
    uint row                               [[threadgroup_position_in_grid]],
    uint tid                               [[thread_position_in_threadgroup]],
    uint tg_size                           [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    device float* hp = hid + (ulong)row * p.D;
    device float* np = normed + (ulong)row * p.D;

    threadgroup float smem[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D <= 5120u && tg_size == 256u) {
        uint n_k = (p.D + 255u) >> 8;
        float vals[20];
        float sq = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                float av = float(ane_out0.read(uint2(row, idx)).x);
                if (p.num_pieces > 1u) av += float(ane_out1.read(uint2(row, idx)).x);
                float h = hp[idx] + av;
                hp[idx] = h;
                vals[k] = h;
                sq = fma(h, h, sq);
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                np[idx] = vals[k] * inv_rms * bf16_to_f32(norm_w[idx]);
            }
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float av = float(ane_out0.read(uint2(row, idx)).x);
            if (p.num_pieces > 1u) av += float(ane_out1.read(uint2(row, idx)).x);
            float h = hp[idx] + av;
            hp[idx] = h;
            sq = fma(h, h, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            np[idx] = hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]);
        }
    }
}

kernel void qwen_ane_add_and_rmsnorm_f16_conv4d(
    texture2d<half, access::read> ane_out0 [[texture(0)]],
    texture2d<half, access::read> ane_out1 [[texture(1)]],
    device float*                 hid      [[buffer(0)]],
    const device ushort*          norm_w   [[buffer(1)]],
    device half*                  normed   [[buffer(2)]],
    constant AneAddNormParams&    p        [[buffer(3)]],
    uint row                               [[threadgroup_position_in_grid]],
    uint tid                               [[thread_position_in_threadgroup]],
    uint tg_size                           [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    device float* hp = hid + (ulong)row * p.D;
    device half*  np = normed + (ulong)row * p.D;

    threadgroup float smem[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D <= 5120u && tg_size == 256u) {
        uint n_k = (p.D + 255u) >> 8;
        float vals[20];
        float sq = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                float av = float(ane_out0.read(uint2(row, idx)).x);
                if (p.num_pieces > 1u) av += float(ane_out1.read(uint2(row, idx)).x);
                float h = hp[idx] + av;
                hp[idx] = h;
                vals[k] = h;
                sq = fma(h, h, sq);
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                np[idx] = f32_to_f16_clamped(vals[k] * inv_rms * bf16_to_f32(norm_w[idx]));
            }
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float av = float(ane_out0.read(uint2(row, idx)).x);
            if (p.num_pieces > 1u) av += float(ane_out1.read(uint2(row, idx)).x);
            float h = hp[idx] + av;
            hp[idx] = h;
            sq = fma(h, h, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            np[idx] = f32_to_f16_clamped(hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]));
        }
    }
}

// Coalesced 2-stage 32x32 SRAM-transpose ANE conv4d IOSurface pack & add kernels
// Eliminates 32x uncoalesced column-major texture cache thrashing while keeping 320-1280 TGs (100% 40-core occupancy!)
kernel void qwen_rmsnorm_ane_prep_f16(
    const device float*  hid      [[buffer(0)]],
    const device ushort* norm_w   [[buffer(1)]],
    const device float*  inv1     [[buffer(2)]],
    device half*         normed   [[buffer(3)]],
    texture2d<half, access::write> ane_in [[texture(0)]],
    constant AnePackParams& p     [[buffer(4)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;

    const device float* hp = hid + (ulong)row * p.D;
    device half*        np = normed + (ulong)row * p.D;
    threadgroup float smem_sq[32];
    threadgroup float smem_max[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D <= 5120u && tg_size == 256u) {
        uint n_k = (p.D + 255u) >> 8;
        float vals[20];
        float sq = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            float v = (idx < p.D) ? hp[idx] : 0.0f;
            vals[k] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem_sq[lane] : 0.0f);
            if (lane == 0u) smem_sq[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem_sq[0];

        float amax = 0.0f;
        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                float w = bf16_to_f32(norm_w[idx]);
                float s = p.has_inv1 ? inv1[idx] : 1.0f;
                float v = vals[k] * inv_rms * w * s;
                vals[k] = v;
                amax = max(amax, fabs(v));
            }
        }
        amax = simd_max(amax);
        if (lane == 0u) smem_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_max((lane < nsg) ? smem_max[lane] : 0.0f);
            if (lane == 0u) smem_max[0] = tot + 1e-4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r_scale = smem_max[0];
        half  r_h     = f32_to_f16_clamped(r_scale);
        float inv_r   = 1.0f / float(r_h);

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) np[idx] = f32_to_f16_clamped(vals[k] * inv_r);
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(r_h, 0.0h, 0.0h, 0.0h), uint2(row, p.D));
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float v = hp[idx];
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem_sq[lane] : 0.0f);
            if (lane == 0u) smem_sq[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem_sq[0];

        float amax = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            amax = max(amax, fabs(hp[idx] * inv_rms * w * s));
        }
        amax = simd_max(amax);
        if (lane == 0u) smem_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_max((lane < nsg) ? smem_max[lane] : 0.0f);
            if (lane == 0u) smem_max[0] = tot + 1e-4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r_scale = smem_max[0];
        half  r_h     = f32_to_f16_clamped(r_scale);
        float inv_r   = 1.0f / float(r_h);

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            np[idx] = f32_to_f16_clamped(hp[idx] * inv_rms * w * s * inv_r);
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(r_h, 0.0h, 0.0h, 0.0h), uint2(row, p.D));
        }
    }
}

// Grid: (ceil_div(PW, 32), ceil_div(block_rows, 32), 1), TG: (256, 1, 1)
kernel void qwen_ane_transpose_pack_conv4d(
    const device half* normed             [[buffer(0)]],
    texture2d<half, access::write> ane_in [[texture(0)]],
    constant AnePackParams& p             [[buffer(1)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]]
) {
    const uint c0   = tgid.x * 32u;
    const uint row0 = tgid.y * 32u;
    if (c0 >= p.PW || row0 >= p.block_rows) return;

    const uint sg   = tid >> 5;   // 0..7
    const uint lane = tid & 31u;  // 0..31

    if (c0 >= p.D) {
        const uint out_row = row0 + lane;
        if (out_row < p.block_rows) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = c0 + sg + j * 8u;
                if (c < p.PW && (c > p.D || out_row >= p.M)) {
                    ane_in.write(half4(0.0h), uint2(out_row, c));
                }
            }
        }
        return;
    }

    threadgroup half sTile[32][33];
    const uint in_c = c0 + lane;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint r   = sg + j * 8u;
        const uint row = row0 + r;
        sTile[r][lane] = (row < p.M && in_c < p.D) ? normed[(ulong)row * p.D + in_c] : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_row = row0 + lane;
    if (out_row < p.block_rows) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint c_off = sg + j * 8u;
            const uint c     = c0 + c_off;
            if (c < p.D) {
                ane_in.write(half4(sTile[lane][c_off], 0.0h, 0.0h, 0.0h), uint2(out_row, c));
            } else if (c == p.D) {
                if (out_row >= p.M) ane_in.write(half4(0.0h), uint2(out_row, c));
            } else if (c < p.PW) {
                ane_in.write(half4(0.0h), uint2(out_row, c));
            }
        }
    }
}

// Coalesced 32x32 SRAM-transpose ANE conv4d residual add
// Grid: (ceil_div(D, 32), ceil_div(M, 32), 1), TG: (256, 1, 1)
kernel void qwen_ane_add_conv4d_tiled32(
    texture2d<half, access::read> ane_out0 [[texture(0)]],
    texture2d<half, access::read> ane_out1 [[texture(1)]],
    device float*                 hid      [[buffer(0)]],
    constant AneAddParams&        p        [[buffer(1)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]]
) {
    const uint c0   = tgid.x * 32u;
    const uint row0 = tgid.y * 32u;
    if (c0 >= p.D || row0 >= p.M) return;

    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    threadgroup float sTile[32][33];

    const uint in_row = row0 + lane;
    const bool row_ok = (in_row < p.M);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint c_off = sg + j * 8u;
        const uint c     = c0 + c_off;
        float v = 0.0f;
        if (row_ok && c < p.D) {
            v = float(ane_out0.read(uint2(in_row, c)).x);
            if (p.num_pieces > 1u) v += float(ane_out1.read(uint2(in_row, c)).x);
        }
        sTile[lane][c_off] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_c = c0 + lane;
    if (out_c < p.D) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint r   = sg + j * 8u;
            const uint row = row0 + r;
            if (row < p.M) {
                hid[(ulong)row * p.D + out_c] += sTile[r][lane];
            }
        }
    }
}

// ============================================================================
// 10. Quantized 8-bit & 4-bit Group-64 Affine KV Cache Kernels
//     Cuts KV RAM 1.88x (Q8) to 3.56x (Q4), unlocking 64k-128k context on 48 GB
//     and accelerating long-context decode attention bandwidth!
//     Layout (D=256, 4 groups of 64):
//       Q8: k_cache/v_cache [max_seq, Hkv, 256] uchar,  k_sb/v_sb [max_seq, Hkv, 4] half2(scale, min)
//       Q4: k_cache/v_cache [max_seq, Hkv, 128] uchar,  k_sb/v_sb [max_seq, Hkv, 4] half2(scale, min)
//           In group g (0..3), byte (g*32 + j) packs elem (64*g + j) in low nibble
//           and elem (64*g + 32 + j) in high nibble -> zero-shuffle coalesced across all kernels!
// ============================================================================

template<int KV_BITS, bool USE_MROPE>
inline void qwen_full_attn_kv_prep_quant_impl(
    const device float*  k_proj,
    const device float*  v_proj,
    const device ushort* k_norm,
    device uchar*        k_cache,
    device uchar*        v_cache,
    device half2*        k_sb,
    device half2*        v_sb,
    constant FullAttnParams& p,
    const device int*    pos3d,
    uint2 tgid,
    uint  lane
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;
    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    const uint n_grp = min(p.D >> 6, 4u);
    const uint bytes_per_head = (KV_BITS == 8) ? p.D : (p.D >> 1);
    ulong head_idx = (ulong)(p.pos + t) * p.Hkv + h;
    device uchar* kdst = k_cache + head_idx * (ulong)bytes_per_head;
    device uchar* vdst = v_cache + head_idx * (ulong)bytes_per_head;
    device half2* ksbd = k_sb + head_idx * (ulong)n_grp;
    device half2* vsbd = v_sb + head_idx * (ulong)n_grp;

    float kv[8];
    float vv[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? ksrc[idx] : 0.0f;
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = (idx < p.D) ? vsrc[idx] : 0.0f;
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    qwen_apply_rope_regs(kv, p.D, p.rotary_dim, p.rope_theta, int(p.pos + t) + p.rope_offset,
                         USE_MROPE ? (pos3d + (ulong)t * 3ul) : nullptr, USE_MROPE, lane);

    constexpr float QMAX = (KV_BITS == 8) ? 255.0f : 15.0f;
    for (uint g = 0; g < n_grp; g++) {
        // Quantize K group g (64 elements) against exact finite half2(scale, min) for zero drift & zero NaN!
        float ka = clamp_f16(kv[2u * g]);
        float kb = clamp_f16(kv[2u * g + 1u]);
        float kmn = simd_min(min(ka, kb));
        float kmx = simd_max(max(ka, kb));
        half kmn_h = f32_to_f16_clamped(kmn);
        float kmn_q = float(kmn_h);
        float krng = max(0.0f, kmx - kmn_q);
        half fs_kh = f32_to_f16_clamped((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
        float fs_kq = float(fs_kh);
        float inv_k = (fs_kq > 0.0f && qwen_is_finite_f32(fs_kq)) ? (1.0f / fs_kq) : 0.0f;
        if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
        uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
        uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
        if (KV_BITS == 8) {
            kdst[(2u * g) * 32u + lane]      = uchar(qk0);
            kdst[(2u * g + 1u) * 32u + lane] = uchar(qk1);
        } else {
            kdst[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
        }

        // Quantize V group g
        float va = clamp_f16(vv[2u * g]);
        float vb = clamp_f16(vv[2u * g + 1u]);
        float vmn = simd_min(min(va, vb));
        float vmx = simd_max(max(va, vb));
        half vmn_h = f32_to_f16_clamped(vmn);
        float vmn_q = float(vmn_h);
        float vrng = max(0.0f, vmx - vmn_q);
        half fs_vh = f32_to_f16_clamped((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
        float fs_vq = float(fs_vh);
        float inv_v = (fs_vq > 0.0f && qwen_is_finite_f32(fs_vq)) ? (1.0f / fs_vq) : 0.0f;
        if (lane == 0u) vsbd[g] = half2(fs_vh, vmn_h);
        uint qv0 = uint(clamp(rint((va - vmn_q) * inv_v), 0.0f, QMAX));
        uint qv1 = uint(clamp(rint((vb - vmn_q) * inv_v), 0.0f, QMAX));
        if (KV_BITS == 8) {
            vdst[(2u * g) * 32u + lane]      = uchar(qv0);
            vdst[(2u * g + 1u) * 32u + lane] = uchar(qv1);
        } else {
            vdst[g * 32u + lane] = uchar(qv0 | (qv1 << 4u));
        }
    }
}

kernel void qwen_full_attn_kv_prep_q8(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]], device half2* k_sb [[buffer(5)]],
    device half2* v_sb [[buffer(6)]], constant FullAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_quant_impl<8, false>(k_proj, v_proj, k_norm, k_cache, v_cache, k_sb, v_sb, p, nullptr, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_q8_mrope(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]], device half2* k_sb [[buffer(5)]],
    device half2* v_sb [[buffer(6)]], constant FullAttnParams& p [[buffer(7)]],
    const device int* pos3d [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_quant_impl<8, true>(k_proj, v_proj, k_norm, k_cache, v_cache, k_sb, v_sb, p, pos3d, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_q4(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]], device half2* k_sb [[buffer(5)]],
    device half2* v_sb [[buffer(6)]], constant FullAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_quant_impl<4, false>(k_proj, v_proj, k_norm, k_cache, v_cache, k_sb, v_sb, p, nullptr, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_q4_mrope(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]], device half2* k_sb [[buffer(5)]],
    device half2* v_sb [[buffer(6)]], constant FullAttnParams& p [[buffer(7)]],
    const device int* pos3d [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_quant_impl<4, true>(k_proj, v_proj, k_norm, k_cache, v_cache, k_sb, v_sb, p, pos3d, tgid, lane);
}

// ============================================================================
// 11. Stage 2: Arbitrary Speculative Tree Verification Kernels (M <= 16)
//     Supports ANY multi-fork tree across all 48 GatedDeltaNet layers (4-slot
//     on-chip BF16 checkpoint stack in threadgroup SRAM, zero DRAM traffic!)
//     and all 16 Full-Attention layers (bitmask causal mask + depth-indexed RoPE
//     + winning-path KV cache compaction & exact GDN path replay).
// ============================================================================

struct TreeParams {
    uint is_tree;
    uint n_nodes;
    uint mask_base_pos;
    uint pad0;
    uint mask[16];
    uint depth[16];
    int  parent[16];
    int  gdn_load[16];
    int  gdn_save[16];
};

// Bitflags in PathReplayParams::pad0 and WidePathReplayParams::pad0 (100% ABI-compatible: pad0==0 preserves legacy behavior!)
constexpr constant uint GDN_REPLAY_FLAG_SKIP_Q_OUT      = 1u << 0; // skip Q SiLU/RMSNorm/q_out write; shift conv_state_out in O(1)
constexpr constant uint GDN_REPLAY_FLAG_CONV_STATE_ONLY = 1u << 1; // shift conv_state_out across all Q/K/V channels in O(1) (for Tree-WY Commit!)

struct PathReplayParams {
    uint len;
    uint pre_pos;
    uint Hkv;
    uint D;
    uint kv_bits;
    uint pad0; // bitmask of GDN_REPLAY_FLAG_*
    uint pad1;
    uint pad2;
    uint path[16];
};

kernel void qwen_gdn_prework_tree(
    const device float*  qkv_in         [[buffer(0)]],
    const device ushort* conv_w         [[buffer(1)]],
    const device float*  conv_state_in  [[buffer(2)]],
    device float*        conv_state_out [[buffer(3)]],
    device float*        qkv_conv_out   [[buffer(4)]],
    device float*        q_out          [[buffer(5)]],
    device float*        k_out          [[buffer(6)]],
    const device float*  a_in           [[buffer(7)]],
    const device float*  b_in           [[buffer(8)]],
    const device ushort* A_log          [[buffer(9)]],
    const device ushort* dt_bias        [[buffer(10)]],
    device float*        g_out          [[buffer(11)]],
    device float*        beta_out       [[buffer(12)]],
    constant GdnPrepParams& p           [[buffer(13)]],
    constant TreeParams& tp             [[buffer(14)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    (void)conv_state_out;
    const uint key_dim = p.Hk * p.Dk;
    const uint n_m = min(p.M, 16u);
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        bool active = (tid < p.Dk);
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = active ? bf16_to_f32(conv_w[c * 4u + 0u]) : 0.0f;
        float w1 = active ? bf16_to_f32(conv_w[c * 4u + 1u]) : 0.0f;
        float w2 = active ? bf16_to_f32(conv_w[c * 4u + 2u]) : 0.0f;
        float w3 = active ? bf16_to_f32(conv_w[c * 4u + 3u]) : 0.0f;
        float cs0 = active ? conv_state_in[0u * p.C + c] : 0.0f;
        float cs1 = active ? conv_state_in[1u * p.C + c] : 0.0f;
        float cs2 = active ? conv_state_in[2u * p.C + c] : 0.0f;

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = 0; t < n_m; t++) {
            float sv = 0.0f;
            if (active) {
                int p1 = tp.parent[t];
                int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
                int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
                float x3 = (p3 >= 0) ? qkv_in[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
                float x2 = (p2 >= 0) ? qkv_in[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
                float x1 = (p1 >= 0) ? qkv_in[(ulong)p1 * p.C + c] : cs2;
                float x0 = qkv_in[(ulong)t * p.C + c];
                sv = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
            }

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            if (active) {
                out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    const uint Dv = (p.Hv > 0u && p.C > 2u * key_dim) ? ((p.C - 2u * key_dim) / p.Hv) : p.Dk;
    if (tid >= Dv) return;
    uint c = 2u * key_dim + hv * Dv + tid;
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
    float cs0 = conv_state_in[0u * p.C + c];
    float cs1 = conv_state_in[1u * p.C + c];
    float cs2 = conv_state_in[2u * p.C + c];

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }

    for (uint t = 0; t < n_m; t++) {
        int p1 = tp.parent[t];
        int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
        int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
        float x3 = (p3 >= 0) ? qkv_in[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
        float x2 = (p2 >= 0) ? qkv_in[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
        float x1 = (p1 >= 0) ? qkv_in[(ulong)p1 * p.C + c] : cs2;
        float x0 = qkv_in[(ulong)t * p.C + c];
        qkv_conv_out[(ulong)t * p.C + c] = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
        if (tid == 0u) {
            ulong gi = (ulong)t * p.Hv + hv;
            g_out[gi]    = exp(neg_ea * softplus_f32(a_in[gi] + dtb));
            beta_out[gi] = sigmoid_f32(b_in[gi]);
        }
    }
}

kernel void qwen_gdn_prework_replay_path(
    const device float*  qkv_in         [[buffer(0)]],
    const device ushort* conv_w         [[buffer(1)]],
    const device float*  conv_state_in  [[buffer(2)]],
    device float*        conv_state_out [[buffer(3)]],
    device float*        qkv_conv_out   [[buffer(4)]],
    device float*        q_out          [[buffer(5)]],
    device float*        k_out          [[buffer(6)]],
    const device float*  a_in           [[buffer(7)]],
    const device float*  b_in           [[buffer(8)]],
    const device ushort* A_log          [[buffer(9)]],
    const device ushort* dt_bias        [[buffer(10)]],
    device float*        g_out          [[buffer(11)]],
    device float*        beta_out       [[buffer(12)]],
    constant GdnPrepParams& p           [[buffer(13)]],
    constant PathReplayParams& pr       [[buffer(14)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint key_dim = p.Hk * p.Dk;
    const uint n_m = min(p.M, 16u);
    const bool skip_q    = ((pr.pad0 & GDN_REPLAY_FLAG_SKIP_Q_OUT) != 0u);
    const bool conv_only = ((pr.pad0 & GDN_REPLAY_FLAG_CONV_STATE_ONLY) != 0u);
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        bool active = (tid < p.Dk);
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float s0 = active ? conv_state_in[0u * p.C + c] : 0.0f;
        float s1 = active ? conv_state_in[1u * p.C + c] : 0.0f;
        float s2 = active ? conv_state_in[2u * p.C + c] : 0.0f;

        if (conv_only || (!is_k && skip_q)) {
            if (active) {
                if (n_m >= 3u) {
                    s0 = qkv_in[(ulong)pr.path[n_m - 3u] * p.C + c];
                    s1 = qkv_in[(ulong)pr.path[n_m - 2u] * p.C + c];
                    s2 = qkv_in[(ulong)pr.path[n_m - 1u] * p.C + c];
                } else if (n_m == 2u) {
                    s0 = s2;
                    s1 = qkv_in[(ulong)pr.path[0u] * p.C + c];
                    s2 = qkv_in[(ulong)pr.path[1u] * p.C + c];
                } else if (n_m == 1u) {
                    s0 = s1;
                    s1 = s2;
                    s2 = qkv_in[(ulong)pr.path[0u] * p.C + c];
                }
                conv_state_out[0u * p.C + c] = s0;
                conv_state_out[1u * p.C + c] = s1;
                conv_state_out[2u * p.C + c] = s2;
            }
            return;
        }

        float w0 = active ? bf16_to_f32(conv_w[c * 4u + 0u]) : 0.0f;
        float w1 = active ? bf16_to_f32(conv_w[c * 4u + 1u]) : 0.0f;
        float w2 = active ? bf16_to_f32(conv_w[c * 4u + 2u]) : 0.0f;
        float w3 = active ? bf16_to_f32(conv_w[c * 4u + 3u]) : 0.0f;

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = 0; t < n_m; t++) {
            float sv = 0.0f;
            if (active) {
                uint src_t = pr.path[t];
                float x = qkv_in[(ulong)src_t * p.C + c];
                sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                s0 = s1; s1 = s2; s2 = x;
            }

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            if (active) {
                out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            conv_state_out[0u * p.C + c] = s0;
            conv_state_out[1u * p.C + c] = s1;
            conv_state_out[2u * p.C + c] = s2;
        }
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    const uint Dv = (p.Hv > 0u && p.C > 2u * key_dim) ? ((p.C - 2u * key_dim) / p.Hv) : p.Dk;
    if (tid >= Dv) return;
    uint c = 2u * key_dim + hv * Dv + tid;
    float s0 = conv_state_in[0u * p.C + c];
    float s1 = conv_state_in[1u * p.C + c];
    float s2 = conv_state_in[2u * p.C + c];
    if (conv_only) {
        if (n_m >= 3u) {
            s0 = qkv_in[(ulong)pr.path[n_m - 3u] * p.C + c];
            s1 = qkv_in[(ulong)pr.path[n_m - 2u] * p.C + c];
            s2 = qkv_in[(ulong)pr.path[n_m - 1u] * p.C + c];
        } else if (n_m == 2u) {
            s0 = s2;
            s1 = qkv_in[(ulong)pr.path[0u] * p.C + c];
            s2 = qkv_in[(ulong)pr.path[1u] * p.C + c];
        } else if (n_m == 1u) {
            s0 = s1;
            s1 = s2;
            s2 = qkv_in[(ulong)pr.path[0u] * p.C + c];
        }
        conv_state_out[0u * p.C + c] = s0;
        conv_state_out[1u * p.C + c] = s1;
        conv_state_out[2u * p.C + c] = s2;
        return;
    }
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }

    for (uint t = 0; t < n_m; t++) {
        uint src_t = pr.path[t];
        float x = qkv_in[(ulong)src_t * p.C + c];
        qkv_conv_out[(ulong)t * p.C + c] = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
        s0 = s1; s1 = s2; s2 = x;
        if (tid == 0u) {
            ulong sgi = (ulong)src_t * p.Hv + hv;
            ulong dgi = (ulong)t * p.Hv + hv;
            g_out[dgi]    = exp(neg_ea * softplus_f32(a_in[sgi] + dtb));
            beta_out[dgi] = sigmoid_f32(b_in[sgi]);
        }
    }

    conv_state_out[0u * p.C + c] = s0;
    conv_state_out[1u * p.C + c] = s1;
    conv_state_out[2u * p.C + c] = s2;
}

// 4-slot on-chip BF16 checkpoint stack in threadgroup SRAM (16 KB -> 2 TGs/core, ZERO DRAM cost, ZERO barriers!)
kernel void qwen_gdn_recurrence_tree(
    const device float*  q_in      [[buffer(0)]],
    const device float*  k_in      [[buffer(1)]],
    const device float*  qkv_conv  [[buffer(2)]],
    const device float*  g_in      [[buffer(3)]],
    const device float*  beta_in   [[buffer(4)]],
    const device ushort* state_in  [[buffer(5)]],
    device float*        y_out     [[buffer(6)]],
    constant GdnRecParams& p       [[buffer(7)]],
    device ushort*       state_out [[buffer(8)]],
    constant TreeParams& tp        [[buffer(9)]],
    uint3 gid                      [[thread_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]]
) {
    (void)state_out;
    uint dv0 = gid.y * 4u;
    uint hv  = gid.z;
    if (dv0 >= p.Dv || hv >= p.Hv) return;

    uint hk = hv / (p.Hv / p.Hk);
    uint v_offset = 2u * p.Hk * p.Dk + hv * p.Dv + dv0;
    uint base_k = lane * 4u;
    const bool k_ok = (base_k + 3u < p.Dk);

    threadgroup ushort4 s_stack[4][4][128];

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk))) : float4(0.0f);
    float4 s1 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk))) : float4(0.0f);
    float4 s2 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk))) : float4(0.0f);
    float4 s3 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk))) : float4(0.0f);

    const uint n_m = min(p.M, 16u);
    for (uint t = 0; t < n_m; t++) {
        int ld = tp.gdn_load[t];
        if (ld >= 0) {
            uint uld = min(uint(ld), 3u);
            s0 = bf16x4_to_f32x4(s_stack[uld][0][tid]);
            s1 = bf16x4_to_f32x4(s_stack[uld][1][tid]);
            s2 = bf16x4_to_f32x4(s_stack[uld][2][tid]);
            s3 = bf16x4_to_f32x4(s_stack[uld][3][tid]);
        }

        float g    = g_in[(ulong)t * p.Hv + hv];
        float beta = beta_in[(ulong)t * p.Hv + hv];

        float4 kv = k_ok ? *((const device float4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 qv = k_ok ? *((const device float4*)(q_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 vv = *((const device float4*)(qkv_conv + (ulong)t * p.C + v_offset));

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;

        float d0 = simd_sum(dot(s0, kv));
        float d1 = simd_sum(dot(s1, kv));
        float d2 = simd_sum(dot(s2, kv));
        float d3 = simd_sum(dot(s3, kv));

        float del0 = (vv.x - d0) * beta;
        float del1 = (vv.y - d1) * beta;
        float del2 = (vv.z - d2) * beta;
        float del3 = (vv.w - d3) * beta;

        s0 = fma(kv, float4(del0), s0);
        s1 = fma(kv, float4(del1), s1);
        s2 = fma(kv, float4(del2), s2);
        s3 = fma(kv, float4(del3), s3);

        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv));
        float o3 = simd_sum(dot(s3, qv));

        if (lane == 0u) {
            *((device float4*)(y_out + ((ulong)t * p.Hv + hv) * p.Dv + dv0)) = float4(o0, o1, o2, o3);
        }

        int sv = tp.gdn_save[t];
        if (sv >= 0) {
            uint usv = min(uint(sv), 3u);
            s_stack[usv][0][tid] = f32x4_to_bf16x4(s0);
            s_stack[usv][1][tid] = f32x4_to_bf16x4(s1);
            s_stack[usv][2][tid] = f32x4_to_bf16x4(s2);
            s_stack[usv][3][tid] = f32x4_to_bf16x4(s3);
        }
    }
}

// ============================================================================
// Lazy Fused GDN Replay + Speculative Verify (Zero CB #1 replay pass, Zero bak_ssm_state_!)
//   Phase A: replay pr.len accepted tokens from prev_qkv/prev_a/prev_b (writing slots 0..pr.len-1)
//            and commit exact conv_state_io / state_io ONCE in-place!
//   Phase B: immediately verify p.M tokens from cur_qkv/cur_a/cur_b (linear OR tree, slots 8..8+M-1)
//            keeping conv/ssm state hot in registers with ZERO speculative state writes!
// ============================================================================
kernel void qwen_gdn_prework_lazy(
    const device float*        prev_qkv      [[buffer(0)]],
    const device float*        cur_qkv       [[buffer(1)]],
    const device ushort*       conv_w        [[buffer(2)]],
    device float*              conv_state_io [[buffer(3)]],
    device float*              qkv_conv_out  [[buffer(4)]],
    device float*              q_out         [[buffer(5)]],
    device float*              k_out         [[buffer(6)]],
    const device float*        prev_a        [[buffer(7)]],
    const device float*        prev_b        [[buffer(8)]],
    const device float*        cur_a         [[buffer(9)]],
    const device float*        cur_b         [[buffer(10)]],
    const device ushort*       A_log         [[buffer(11)]],
    const device ushort*       dt_bias       [[buffer(12)]],
    device float*              g_out         [[buffer(13)]],
    device float*              beta_out      [[buffer(14)]],
    constant GdnPrepParams&    p             [[buffer(15)]],
    constant PathReplayParams& pr            [[buffer(16)]],
    constant TreeParams&       tp            [[buffer(17)]],
    uint tgid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_position_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]],
    uint sg                                  [[simdgroup_index_in_threadgroup]]
) {
    const uint key_dim = p.Hk * p.Dk;
    const uint n_pr = min(pr.len, 16u);
    const uint n_m  = (tp.is_tree != 0u) ? min(p.M, 16u) : p.M;
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        bool active = (tid < p.Dk);
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = active ? bf16_to_f32(conv_w[c * 4u + 0u]) : 0.0f;
        float w1 = active ? bf16_to_f32(conv_w[c * 4u + 1u]) : 0.0f;
        float w2 = active ? bf16_to_f32(conv_w[c * 4u + 2u]) : 0.0f;
        float w3 = active ? bf16_to_f32(conv_w[c * 4u + 3u]) : 0.0f;
        float s0 = active ? conv_state_io[0u * p.C + c] : 0.0f;
        float s1 = active ? conv_state_io[1u * p.C + c] : 0.0f;
        float s2 = active ? conv_state_io[2u * p.C + c] : 0.0f;

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        // Phase A: Lazy replay of previous round's accepted tokens + commit conv_state_io
        if (n_pr > 0u) {
            if (is_k) {
                for (uint t = 0u; t < n_pr; t++) {
                    float sv = 0.0f;
                    if (active) {
                        uint src_t = pr.path[t];
                        float x = prev_qkv[(ulong)src_t * p.C + c];
                        sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                        s0 = s1; s1 = s2; s2 = x;
                    }

                    float sq = simd_sum(sv * sv);
                    if (lane == 0u) smem[sg] = sq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float tot = smem[0] + smem[1] + smem[2] + smem[3];
                    float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
                    if (active) {
                        out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                // Q heads don't need replay q_out (recurrence replay skips y_out), only exact conv_state shift!
                if (active) {
                    for (uint t = 0u; t < n_pr; t++) {
                        uint src_t = pr.path[t];
                        float x = prev_qkv[(ulong)src_t * p.C + c];
                        s0 = s1; s1 = s2; s2 = x;
                    }
                }
            }
            if (active) {
                conv_state_io[0u * p.C + c] = s0;
                conv_state_io[1u * p.C + c] = s1;
                conv_state_io[2u * p.C + c] = s2;
            }
        }

        // Phase B: Current round verify tokens -> slots [16 .. 16 + M - 1]
        if (tp.is_tree == 0u) {
            for (uint t = 0u; t < n_m; t++) {
                float sv = 0.0f;
                if (active) {
                    float x = cur_qkv[(ulong)t * p.C + c];
                    sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                    s0 = s1; s1 = s2; s2 = x;
                }

                float sq = simd_sum(sv * sv);
                if (lane == 0u) smem[sg] = sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = smem[0] + smem[1] + smem[2] + smem[3];
                float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
                if (active) {
                    out_base[((ulong)(16u + t) * p.Hk + hk) * p.Dk + tid] = sv * mul;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            float cs0 = s0, cs1 = s1, cs2 = s2;
            for (uint t = 0u; t < n_m; t++) {
                float sv = 0.0f;
                if (active) {
                    int p1 = tp.parent[t];
                    int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
                    int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
                    float x3 = (p3 >= 0) ? cur_qkv[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
                    float x2 = (p2 >= 0) ? cur_qkv[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
                    float x1 = (p1 >= 0) ? cur_qkv[(ulong)p1 * p.C + c] : cs2;
                    float x0 = cur_qkv[(ulong)t * p.C + c];
                    sv = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
                }

                float sq = simd_sum(sv * sv);
                if (lane == 0u) smem[sg] = sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = smem[0] + smem[1] + smem[2] + smem[3];
                float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
                if (active) {
                    out_base[((ulong)(16u + t) * p.Hk + hk) * p.Dk + tid] = sv * mul;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    const uint Dv = (p.Hv > 0u && p.C > 2u * key_dim) ? ((p.C - 2u * key_dim) / p.Hv) : p.Dk;
    if (tid >= Dv) return;
    uint c = 2u * key_dim + hv * Dv + tid;
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
    float s0 = conv_state_io[0u * p.C + c];
    float s1 = conv_state_io[1u * p.C + c];
    float s2 = conv_state_io[2u * p.C + c];

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }

    if (n_pr > 0u) {
        for (uint t = 0u; t < n_pr; t++) {
            uint src_t = pr.path[t];
            float x = prev_qkv[(ulong)src_t * p.C + c];
            qkv_conv_out[(ulong)t * p.C + c] = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;
            if (tid == 0u) {
                ulong sgi = (ulong)src_t * p.Hv + hv;
                ulong dgi = (ulong)t * p.Hv + hv;
                g_out[dgi]    = exp(neg_ea * softplus_f32(prev_a[sgi] + dtb));
                beta_out[dgi] = sigmoid_f32(prev_b[sgi]);
            }
        }
        conv_state_io[0u * p.C + c] = s0;
        conv_state_io[1u * p.C + c] = s1;
        conv_state_io[2u * p.C + c] = s2;
    }

    if (tp.is_tree == 0u) {
        for (uint t = 0u; t < n_m; t++) {
            float x = cur_qkv[(ulong)t * p.C + c];
            uint dst_t = 16u + t;
            qkv_conv_out[(ulong)dst_t * p.C + c] = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;
            if (tid == 0u) {
                ulong sgi = (ulong)t * p.Hv + hv;
                ulong dgi = (ulong)dst_t * p.Hv + hv;
                g_out[dgi]    = exp(neg_ea * softplus_f32(cur_a[sgi] + dtb));
                beta_out[dgi] = sigmoid_f32(cur_b[sgi]);
            }
        }
    } else {
        float cs0 = s0, cs1 = s1, cs2 = s2;
        for (uint t = 0u; t < n_m; t++) {
            int p1 = tp.parent[t];
            int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
            int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
            float x3 = (p3 >= 0) ? cur_qkv[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
            float x2 = (p2 >= 0) ? cur_qkv[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
            float x1 = (p1 >= 0) ? cur_qkv[(ulong)p1 * p.C + c] : cs2;
            float x0 = cur_qkv[(ulong)t * p.C + c];
            uint dst_t = 16u + t;
            qkv_conv_out[(ulong)dst_t * p.C + c] = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
            if (tid == 0u) {
                ulong sgi = (ulong)t * p.Hv + hv;
                ulong dgi = (ulong)dst_t * p.Hv + hv;
                g_out[dgi]    = exp(neg_ea * softplus_f32(cur_a[sgi] + dtb));
                beta_out[dgi] = sigmoid_f32(cur_b[sgi]);
            }
        }
    }
}

kernel void qwen_gdn_recurrence_lazy(
    const device float*        q_in     [[buffer(0)]],
    const device float*        k_in     [[buffer(1)]],
    const device float*        qkv_conv [[buffer(2)]],
    const device float*        g_in     [[buffer(3)]],
    const device float*        beta_in  [[buffer(4)]],
    device ushort*             state_io [[buffer(5)]],
    device float*              y_out    [[buffer(6)]],
    constant GdnRecParams&     p        [[buffer(7)]],
    constant PathReplayParams& pr       [[buffer(8)]],
    uint3 gid                           [[thread_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]
) {
    uint dv0 = gid.y * 4u;
    uint hv  = gid.z;
    if (dv0 >= p.Dv || hv >= p.Hv) return;

    uint hk = hv / (p.Hv / p.Hk);
    uint v_offset = 2u * p.Hk * p.Dk + hv * p.Dv + dv0;
    uint base_k = lane * 4u;
    const bool k_ok = (base_k + 3u < p.Dk);

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 0u * p.Dk))) : float4(0.0f);
    float4 s1 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 1u * p.Dk))) : float4(0.0f);
    float4 s2 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 2u * p.Dk))) : float4(0.0f);
    float4 s3 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 3u * p.Dk))) : float4(0.0f);

    // Phase A: Replay pr.len accepted tokens -> commit ONCE to state_io (exact parity with qwen_gdn_recurrence SR!)
    const uint n_pr = min(pr.len, 16u);
    if (n_pr > 0u) {
        uint sr_seed = 0u;
        for (uint t = 0u; t < n_pr; t++) {
            float g    = g_in[(ulong)t * p.Hv + hv];
            float beta = beta_in[(ulong)t * p.Hv + hv];
            float4 kv  = k_ok ? *((const device float4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
            float4 vv  = *((const device float4*)(qkv_conv + (ulong)t * p.C + v_offset));
            if (t + 1u == n_pr) sr_seed = qwen_sr_step_seed(g, beta, kv, vv);

            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            float d0 = simd_sum(dot(s0, kv));
            float d1 = simd_sum(dot(s1, kv));
            float d2 = simd_sum(dot(s2, kv));
            float d3 = simd_sum(dot(s3, kv));

            s0 = fma(kv, float4((vv.x - d0) * beta), s0);
            s1 = fma(kv, float4((vv.y - d1) * beta), s1);
            s2 = fma(kv, float4((vv.z - d2) * beta), s2);
            s3 = fma(kv, float4((vv.w - d3) * beta), s3);
        }
        if (k_ok) {
            uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
            ushort4 c0 = f32x4_to_bf16x4_sr(s0, row_seed ^ 0u);
            ushort4 c1 = f32x4_to_bf16x4_sr(s1, row_seed ^ 1u);
            ushort4 c2 = f32x4_to_bf16x4_sr(s2, row_seed ^ 2u);
            ushort4 c3 = f32x4_to_bf16x4_sr(s3, row_seed ^ 3u);
            *((device ushort4*)(state_io + st_base + 0u * p.Dk)) = c0;
            *((device ushort4*)(state_io + st_base + 1u * p.Dk)) = c1;
            *((device ushort4*)(state_io + st_base + 2u * p.Dk)) = c2;
            *((device ushort4*)(state_io + st_base + 3u * p.Dk)) = c3;
            s0 = bf16x4_to_f32x4(c0);
            s1 = bf16x4_to_f32x4(c1);
            s2 = bf16x4_to_f32x4(c2);
            s3 = bf16x4_to_f32x4(c3);
        }
    }

    // Phase B: Linear verify on slots [16 .. 16 + M - 1] (zero speculative state write!)
    for (uint t = 0u; t < p.M; t++) {
        uint st_t  = 16u + t;
        float g    = g_in[(ulong)st_t * p.Hv + hv];
        float beta = beta_in[(ulong)st_t * p.Hv + hv];
        float4 kv  = k_ok ? *((const device float4*)(k_in + ((ulong)st_t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 qv  = k_ok ? *((const device float4*)(q_in + ((ulong)st_t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 vv  = *((const device float4*)(qkv_conv + (ulong)st_t * p.C + v_offset));

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        float d0 = simd_sum(dot(s0, kv));
        float d1 = simd_sum(dot(s1, kv));
        float d2 = simd_sum(dot(s2, kv));
        float d3 = simd_sum(dot(s3, kv));

        s0 = fma(kv, float4((vv.x - d0) * beta), s0);
        s1 = fma(kv, float4((vv.y - d1) * beta), s1);
        s2 = fma(kv, float4((vv.z - d2) * beta), s2);
        s3 = fma(kv, float4((vv.w - d3) * beta), s3);

        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv));
        float o3 = simd_sum(dot(s3, qv));

        if (lane == 0u) {
            *((device float4*)(y_out + ((ulong)t * p.Hv + hv) * p.Dv + dv0)) = float4(o0, o1, o2, o3);
        }
    }
}

// Templated Lazy Fused GDN Tree Recurrence: 1 slot (4 KB -> 4 TGs/core!), 2 slots (8 KB -> 4 TGs/core!), 4 slots (16 KB)
template<uint MAX_SLOTS>
inline void qwen_gdn_recurrence_tree_lazy_impl(
    const device float*        q_in,
    const device float*        k_in,
    const device float*        qkv_conv,
    const device float*        g_in,
    const device float*        beta_in,
    device ushort*             state_io,
    device float*              y_out,
    constant GdnRecParams&     p,
    constant PathReplayParams& pr,
    constant TreeParams&       tp,
    uint3 gid,
    uint  tid,
    uint  lane,
    threadgroup ushort4 (&s_stack)[MAX_SLOTS][4][128]
) {
    uint dv0 = gid.y * 4u;
    uint hv  = gid.z;
    if (dv0 >= p.Dv || hv >= p.Hv) return;

    uint hk = hv / (p.Hv / p.Hk);
    uint v_offset = 2u * p.Hk * p.Dk + hv * p.Dv + dv0;
    uint base_k = lane * 4u;
    const bool k_ok = (base_k + 3u < p.Dk);

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 0u * p.Dk))) : float4(0.0f);
    float4 s1 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 1u * p.Dk))) : float4(0.0f);
    float4 s2 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 2u * p.Dk))) : float4(0.0f);
    float4 s3 = k_ok ? bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 3u * p.Dk))) : float4(0.0f);

    // Phase A: Replay pr.len accepted tokens -> commit ONCE to state_io (exact parity with qwen_gdn_recurrence SR!)
    const uint n_pr = min(pr.len, 16u);
    if (n_pr > 0u) {
        uint sr_seed = 0u;
        for (uint t = 0u; t < n_pr; t++) {
            float g    = g_in[(ulong)t * p.Hv + hv];
            float beta = beta_in[(ulong)t * p.Hv + hv];
            float4 kv  = k_ok ? *((const device float4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
            float4 vv  = *((const device float4*)(qkv_conv + (ulong)t * p.C + v_offset));
            if (t + 1u == n_pr) sr_seed = qwen_sr_step_seed(g, beta, kv, vv);

            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            float d0 = simd_sum(dot(s0, kv));
            float d1 = simd_sum(dot(s1, kv));
            float d2 = simd_sum(dot(s2, kv));
            float d3 = simd_sum(dot(s3, kv));

            s0 = fma(kv, float4((vv.x - d0) * beta), s0);
            s1 = fma(kv, float4((vv.y - d1) * beta), s1);
            s2 = fma(kv, float4((vv.z - d2) * beta), s2);
            s3 = fma(kv, float4((vv.w - d3) * beta), s3);
        }
        if (k_ok) {
            uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
            ushort4 c0 = f32x4_to_bf16x4_sr(s0, row_seed ^ 0u);
            ushort4 c1 = f32x4_to_bf16x4_sr(s1, row_seed ^ 1u);
            ushort4 c2 = f32x4_to_bf16x4_sr(s2, row_seed ^ 2u);
            ushort4 c3 = f32x4_to_bf16x4_sr(s3, row_seed ^ 3u);
            *((device ushort4*)(state_io + st_base + 0u * p.Dk)) = c0;
            *((device ushort4*)(state_io + st_base + 1u * p.Dk)) = c1;
            *((device ushort4*)(state_io + st_base + 2u * p.Dk)) = c2;
            *((device ushort4*)(state_io + st_base + 3u * p.Dk)) = c3;
            s0 = bf16x4_to_f32x4(c0);
            s1 = bf16x4_to_f32x4(c1);
            s2 = bf16x4_to_f32x4(c2);
            s3 = bf16x4_to_f32x4(c3);
        }
    }

    // Phase B: Tree verify on slots [16 .. 16 + M - 1]
    const uint n_m = min(p.M, 16u);
    for (uint t = 0u; t < n_m; t++) {
        int ld = tp.gdn_load[t];
        if (ld >= 0) {
            uint uld = (MAX_SLOTS == 1u) ? 0u : min(uint(ld), MAX_SLOTS - 1u);
            s0 = bf16x4_to_f32x4(s_stack[uld][0][tid]);
            s1 = bf16x4_to_f32x4(s_stack[uld][1][tid]);
            s2 = bf16x4_to_f32x4(s_stack[uld][2][tid]);
            s3 = bf16x4_to_f32x4(s_stack[uld][3][tid]);
        }

        uint st_t  = 16u + t;
        float g    = g_in[(ulong)st_t * p.Hv + hv];
        float beta = beta_in[(ulong)st_t * p.Hv + hv];
        float4 kv  = k_ok ? *((const device float4*)(k_in + ((ulong)st_t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 qv  = k_ok ? *((const device float4*)(q_in + ((ulong)st_t * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 vv  = *((const device float4*)(qkv_conv + (ulong)st_t * p.C + v_offset));

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        float d0 = simd_sum(dot(s0, kv));
        float d1 = simd_sum(dot(s1, kv));
        float d2 = simd_sum(dot(s2, kv));
        float d3 = simd_sum(dot(s3, kv));

        s0 = fma(kv, float4((vv.x - d0) * beta), s0);
        s1 = fma(kv, float4((vv.y - d1) * beta), s1);
        s2 = fma(kv, float4((vv.z - d2) * beta), s2);
        s3 = fma(kv, float4((vv.w - d3) * beta), s3);

        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv));
        float o3 = simd_sum(dot(s3, qv));

        if (lane == 0u) {
            *((device float4*)(y_out + ((ulong)t * p.Hv + hv) * p.Dv + dv0)) = float4(o0, o1, o2, o3);
        }

        int sv = tp.gdn_save[t];
        if (sv >= 0) {
            uint usv = (MAX_SLOTS == 1u) ? 0u : min(uint(sv), MAX_SLOTS - 1u);
            s_stack[usv][0][tid] = f32x4_to_bf16x4(s0);
            s_stack[usv][1][tid] = f32x4_to_bf16x4(s1);
            s_stack[usv][2][tid] = f32x4_to_bf16x4(s2);
            s_stack[usv][3][tid] = f32x4_to_bf16x4(s3);
        }
    }
}

kernel void qwen_gdn_recurrence_tree_lazy_s1(
    const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],
    const device float* qkv_conv [[buffer(2)]], const device float* g_in [[buffer(3)]],
    const device float* beta_in [[buffer(4)]], device ushort* state_io [[buffer(5)]],
    device float* y_out [[buffer(6)]], constant GdnRecParams& p [[buffer(7)]],
    constant PathReplayParams& pr [[buffer(8)]], constant TreeParams& tp [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ushort4 s_stack[1][4][128];
    qwen_gdn_recurrence_tree_lazy_impl<1u>(q_in, k_in, qkv_conv, g_in, beta_in, state_io, y_out, p, pr, tp, gid, tid, lane, s_stack);
}

kernel void qwen_gdn_recurrence_tree_lazy_s2(
    const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],
    const device float* qkv_conv [[buffer(2)]], const device float* g_in [[buffer(3)]],
    const device float* beta_in [[buffer(4)]], device ushort* state_io [[buffer(5)]],
    device float* y_out [[buffer(6)]], constant GdnRecParams& p [[buffer(7)]],
    constant PathReplayParams& pr [[buffer(8)]], constant TreeParams& tp [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ushort4 s_stack[2][4][128];
    qwen_gdn_recurrence_tree_lazy_impl<2u>(q_in, k_in, qkv_conv, g_in, beta_in, state_io, y_out, p, pr, tp, gid, tid, lane, s_stack);
}

kernel void qwen_gdn_recurrence_tree_lazy(
    const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],
    const device float* qkv_conv [[buffer(2)]], const device float* g_in [[buffer(3)]],
    const device float* beta_in [[buffer(4)]], device ushort* state_io [[buffer(5)]],
    device float* y_out [[buffer(6)]], constant GdnRecParams& p [[buffer(7)]],
    constant PathReplayParams& pr [[buffer(8)]], constant TreeParams& tp [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ushort4 s_stack[4][4][128];
    qwen_gdn_recurrence_tree_lazy_impl<4u>(q_in, k_in, qkv_conv, g_in, beta_in, state_io, y_out, p, pr, tp, gid, tid, lane, s_stack);
}

kernel void qwen_full_attn_q_prep_tree(
    const device float*  q_proj  [[buffer(0)]],
    const device ushort* q_norm  [[buffer(1)]],
    device float*        q_out   [[buffer(2)]],
    device float*        gate_out[[buffer(3)]],
    constant FullAttnParams& p   [[buffer(4)]],
    constant TreeParams& tp      [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.M || t >= 16u) return;

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* qdst = q_out + ((ulong)t * p.Hq + h) * p.D;
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float v[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset, nullptr, false, lane);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) qdst[idx] = v[i];
    }
}

kernel void qwen_full_attn_kv_prep_tree(
    const device float*  k_proj   [[buffer(0)]],
    const device float*  v_proj   [[buffer(1)]],
    const device ushort* k_norm   [[buffer(2)]],
    device half*         k_cache  [[buffer(3)]],
    device half*         v_cache  [[buffer(4)]],
    constant FullAttnParams& p    [[buffer(5)]],
    constant TreeParams& tp       [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M || t >= 16u) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;
    ulong cache_off = ((ulong)(p.pos + t) * p.Hkv + h) * p.D;
    device half* kdst = k_cache + cache_off;
    device half* vdst = v_cache + cache_off;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float v[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? ksrc[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) vdst[idx] = f32_to_f16_clamped(vsrc[idx]);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset, nullptr, false, lane);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) kdst[idx] = f32_to_f16_clamped(v[i]);
    }
}

template<int KV_BITS>
inline void qwen_full_attn_kv_prep_quant_tree_impl(
    const device float*  k_proj,
    const device float*  v_proj,
    const device ushort* k_norm,
    device uchar*        k_cache,
    device uchar*        v_cache,
    device half2*        k_sb,
    device half2*        v_sb,
    constant FullAttnParams& p,
    constant TreeParams& tp,
    uint2 tgid,
    uint  lane
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M || t >= 16u) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;
    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    const uint n_grp = min(p.D >> 6, 4u);
    const uint bytes_per_head = (KV_BITS == 8) ? p.D : (p.D >> 1);
    ulong head_idx = (ulong)(p.pos + t) * p.Hkv + h;
    device uchar* kdst = k_cache + head_idx * (ulong)bytes_per_head;
    device uchar* vdst = v_cache + head_idx * (ulong)bytes_per_head;
    device half2* ksbd = k_sb + head_idx * (ulong)n_grp;
    device half2* vsbd = v_sb + head_idx * (ulong)n_grp;

    float kv[8], vv[8];
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? ksrc[idx] : 0.0f;
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = (idx < p.D) ? vsrc[idx] : 0.0f;
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    qwen_apply_rope_regs(kv, p.D, p.rotary_dim, p.rope_theta, int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset, nullptr, false, lane);

    constexpr float QMAX = (KV_BITS == 8) ? 255.0f : 15.0f;
    for (uint g = 0; g < n_grp; g++) {
        float ka = clamp_f16(kv[2u * g]), kb = clamp_f16(kv[2u * g + 1u]);
        float kmn = simd_min(min(ka, kb)), kmx = simd_max(max(ka, kb));
        half kmn_h = f32_to_f16_clamped(kmn);
        float kmn_q = float(kmn_h);
        float krng = max(0.0f, kmx - kmn_q);
        half fs_kh = f32_to_f16_clamped((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
        float fs_kq = float(fs_kh);
        float inv_k = (fs_kq > 0.0f && qwen_is_finite_f32(fs_kq)) ? (1.0f / fs_kq) : 0.0f;
        if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
        uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
        uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
        if (KV_BITS == 8) {
            kdst[(2u * g) * 32u + lane]      = uchar(qk0);
            kdst[(2u * g + 1u) * 32u + lane] = uchar(qk1);
        } else {
            kdst[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
        }

        float va = clamp_f16(vv[2u * g]), vb = clamp_f16(vv[2u * g + 1u]);
        float vmn = simd_min(min(va, vb)), vmx = simd_max(max(va, vb));
        half vmn_h = f32_to_f16_clamped(vmn);
        float vmn_q = float(vmn_h);
        float vrng = max(0.0f, vmx - vmn_q);
        half fs_vh = f32_to_f16_clamped((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
        float fs_vq = float(fs_vh);
        float inv_v = (fs_vq > 0.0f && qwen_is_finite_f32(fs_vq)) ? (1.0f / fs_vq) : 0.0f;
        if (lane == 0u) vsbd[g] = half2(fs_vh, vmn_h);
        uint qv0 = uint(clamp(rint((va - vmn_q) * inv_v), 0.0f, QMAX));
        uint qv1 = uint(clamp(rint((vb - vmn_q) * inv_v), 0.0f, QMAX));
        if (KV_BITS == 8) {
            vdst[(2u * g) * 32u + lane]      = uchar(qv0);
            vdst[(2u * g + 1u) * 32u + lane] = uchar(qv1);
        } else {
            vdst[g * 32u + lane] = uchar(qv0 | (qv1 << 4u));
        }
    }
}

kernel void qwen_full_attn_kv_prep_q8_tree(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]], device half2* k_sb [[buffer(5)]],
    device half2* v_sb [[buffer(6)]], constant FullAttnParams& p [[buffer(7)]],
    constant TreeParams& tp [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_quant_tree_impl<8>(k_proj, v_proj, k_norm, k_cache, v_cache, k_sb, v_sb, p, tp, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_q4_tree(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]], device half2* k_sb [[buffer(5)]],
    device half2* v_sb [[buffer(6)]], constant FullAttnParams& p [[buffer(7)]],
    constant TreeParams& tp [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_quant_tree_impl<4>(k_proj, v_proj, k_norm, k_cache, v_cache, k_sb, v_sb, p, tp, tgid, lane);
}

// Gather winning path hidden rows src_hid[path[j]] -> dst_hid[j] for exact MTP KV sync
kernel void qwen_copy_hid_path(
    const device float* src_hid [[buffer(0)]],
    device float*       dst_hid [[buffer(1)]],
    constant PathReplayParams& pr [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint j = gid.y;
    if (d >= pr.D || j >= pr.len) return;
    dst_hid[(ulong)j * pr.D + d] = src_hid[(ulong)pr.path[j] * pr.D + d];
}


struct MtpGatherParams {
    uint  B;
    uint  D;
    float eps;
    uint  V;
    uint  in_tok_idx[8];
    uint  in_hid_idx[8];
    uint  out_hid_idx[8];
};

// Stage 3: Batched Q4 Embed + Dual Pre-FC RMSNorm gathering arbitrary tree parent hidden rows & token IDs -> FP16 [B, 2*D]
kernel void qwen_mtp_embed_concat_gather_f16(
    const device uchar*  emb_W [[buffer(0)]],
    const device uchar*  emb_S [[buffer(1)]],
    const device uchar*  emb_B [[buffer(2)]],
    const device int*    ids   [[buffer(3)]],
    const device float*  hid   [[buffer(4)]],
    const device ushort* w_emb [[buffer(5)]],
    const device ushort* w_hid [[buffer(6)]],
    device half*         out   [[buffer(7)]],
    constant MtpGatherParams& p [[buffer(8)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    if (row >= p.B || row >= 8u) return;
    const int raw_tok = ids[p.in_tok_idx[row]];
    const uint tok = (raw_tok >= 0 && uint(raw_tok) < p.V) ? uint(raw_tok) : 0u;
    const uint KW = p.D >> 3;
    const uint KG = p.D >> 6;
    const ulong w_base = (ulong)tok * KW;
    const ulong s_base = (ulong)tok * KG;
    const device float*  hp = hid + (ulong)p.in_hid_idx[row] * p.D;
    device half*         op = out + (ulong)row * (2u * p.D);

    threadgroup float se[32], sh[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D == 5120u && tg_size == 256u) {
        float ve_reg[20], vh_reg[20];
        float sq_e = 0.0f, sq_h = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 20u; k++) {
            uint i = k * 256u + tid;
            uint word = q4_load_u32(emb_W, w_base + (i >> 3));
            float q = float((word >> ((i & 7u) * 4u)) & 15u);
            uint g = i >> 6;
            float ve = fma(q, bf16_to_f32(q4_load_u16(emb_S, s_base + g)), bf16_to_f32(q4_load_u16(emb_B, s_base + g)));
            float vh = hp[i];
            ve_reg[k] = ve;
            vh_reg[k] = vh;
            sq_e = fma(ve, ve, sq_e);
            sq_h = fma(vh, vh, sq_h);
        }
        sq_e = simd_sum(sq_e);
        sq_h = simd_sum(sq_h);
        if (lane == 0u) { se[sg] = sq_e; sh[sg] = sq_h; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float te = simd_sum((lane < nsg) ? se[lane] : 0.0f);
            float th = simd_sum((lane < nsg) ? sh[lane] : 0.0f);
            if (lane == 0u) {
                se[0] = rsqrt(te / float(p.D) + p.eps);
                sh[0] = rsqrt(th / float(p.D) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ire = se[0], irh = sh[0];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 20u; k++) {
            uint i = k * 256u + tid;
            op[i]       = f32_to_f16_clamped(ve_reg[k] * ire * bf16_to_f32(w_emb[i]));
            op[p.D + i] = f32_to_f16_clamped(vh_reg[k] * irh * bf16_to_f32(w_hid[i]));
        }
    } else {
        float sq_e = 0.0f, sq_h = 0.0f;
        for (uint i = tid; i < p.D; i += tg_size) {
            uint word = q4_load_u32(emb_W, w_base + (i >> 3));
            float q = float((word >> ((i & 7u) * 4u)) & 15u);
            uint g = i >> 6;
            float ve = fma(q, bf16_to_f32(q4_load_u16(emb_S, s_base + g)), bf16_to_f32(q4_load_u16(emb_B, s_base + g)));
            float vh = hp[i];
            sq_e = fma(ve, ve, sq_e);
            sq_h = fma(vh, vh, sq_h);
        }
        sq_e = simd_sum(sq_e);
        sq_h = simd_sum(sq_h);
        if (lane == 0u) { se[sg] = sq_e; sh[sg] = sq_h; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float te = simd_sum((lane < nsg) ? se[lane] : 0.0f);
            float th = simd_sum((lane < nsg) ? sh[lane] : 0.0f);
            if (lane == 0u) {
                se[0] = rsqrt(te / float(p.D) + p.eps);
                sh[0] = rsqrt(th / float(p.D) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ire = se[0], irh = sh[0];
        for (uint i = tid; i < p.D; i += tg_size) {
            uint word = q4_load_u32(emb_W, w_base + (i >> 3));
            float q = float((word >> ((i & 7u) * 4u)) & 15u);
            uint g = i >> 6;
            float ve = fma(q, bf16_to_f32(q4_load_u16(emb_S, s_base + g)), bf16_to_f32(q4_load_u16(emb_B, s_base + g)));
            op[i]       = f32_to_f16_clamped(ve * ire * bf16_to_f32(w_emb[i]));
            op[p.D + i] = f32_to_f16_clamped(hp[i] * irh * bf16_to_f32(w_hid[i]));
        }
    }
}

// Stage 3: Batched dual RMSNorm scattering FP32 hidden rows to dst_f32[out_hid_idx[row]] AND contiguous FP16 dst_f16[row]
kernel void qwen_rmsnorm_dual_scatter_f16(
    const device float*  x       [[buffer(0)]],
    const device ushort* w       [[buffer(1)]],
    device float*        dst_f32 [[buffer(2)]],
    device half*         dst_f16 [[buffer(3)]],
    constant MtpGatherParams& p  [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.B || row >= 8u) return;
    const device float* xp = x + (ulong)row * p.D;
    device float*       of = dst_f32 + (ulong)p.out_hid_idx[row] * p.D;
    device half*        oh = dst_f16 + (ulong)row * p.D;

    float sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = xp[i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float smem[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;
    if (lane == 0u) smem[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[0];
    for (uint i = tid; i < p.D; i += tg_size) {
        float val = xp[i] * inv_rms * bf16_to_f32(w[i]);
        of[i] = val;
        oh[i] = f32_to_f16_clamped(val);
    }
}

// ============================================================================
// 2-Level Hierarchical FP16-AMX + Periodic FP32 Flush FlashAttention-2 (Long-Context Prefill!)
// - BQ=64, BK=32, 256 thr (8 SGs), bank-conflict-free sKV[32][264], L2-GQA grid
// - Inner 512-token chunks (16 tiles): 100% simdgroup_half8x8 (32 FP32 regs -> 11.20 TFLOPs!)
// - Periodic FP32 flush every 512 tokens into o_f32 (reuses 24 MB buf_split_o_ -> 0 extra RAM,
//   mean_err = 6.7e-5 vs FP32 even at 64k-128k!)
// ============================================================================

template<int KV_BITS>
__attribute__((always_inline)) inline void qwen_hier_ld256(
    threadgroup half (&sKV)[32][264],
    const device uchar* kv,
    const device half2* sb,
    uint kb, uint tile_k, uint kr, uint ch, uint Hkv, uint hkv
) {
    threadgroup half4* dst = (threadgroup half4*)(&sKV[kr][ch * 32u]);
    if (kr < tile_k) {
        ulong row = (ulong)(kb + kr) * Hkv + hkv;
        if (KV_BITS == 16) {
            const device uint4* hp = (const device uint4*)(kv + row * 512ul + ch * 64u);
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(&sKV[kr][ch * 32u]);
            dst_u4[0] = hp[0]; dst_u4[1] = hp[1]; dst_u4[2] = hp[2]; dst_u4[3] = hp[3];
        } else if (KV_BITS == 8) {
            // Native half4 FMA affine KV8 dequant (uchar 0..255 exact in FP16, max_err=8.9e-5 vs FP64 at 32k!)
            half2 s = sb[row * 4ul + (ch >> 1)];
            half4 hs = half4(s.x), hb = half4(s.y);
            const device uint4* qp = (const device uint4*)(kv + row * 256ul + ch * 32u);
            uint4 u0 = qp[0], u1 = qp[1];
            dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
            dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
            dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
            dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
            dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
            dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
            dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
            dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
        } else {
            uint grp64  = ch >> 1;
            uint half16 = ch & 1u;
            half2 s = sb[row * 4ul + grp64];
            half4 hs = half4(s.x), hb = half4(s.y);
            uint4 u = *(const device uint4*)(kv + row * 128ul + grp64 * 32u + half16 * 16u);
            threadgroup half4* dst_lo = (threadgroup half4*)(&sKV[kr][grp64 * 64u + half16 * 16u]);
            threadgroup half4* dst_hi = dst_lo + 8u;
            uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
            uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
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
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; i++) dst[i] = half4(0.0h);
    }
}

__attribute__((always_inline)) inline void qwen_hier_flush_qsub(
    const thread simdgroup_half8x8 (&Oq)[8],
    uint r_idx, uint gt, uint h, uint dq, uint fn,
    bool first_chunk, bool is_last_chunk,
    constant FullAttnParams& p,
    const device float* gate,
    device half* out,
    device float* o_f32,
    threadgroup const float (&sLg)[64],
    threadgroup const float (&sAg)[64],
    threadgroup const float (&sAc)[64]
) {
    if (gt >= p.M) return;
    ulong q_off = ((ulong)gt * p.Hq + h) * 256ul;
    device float* og = o_f32 + q_off;
    float ag = sAg[r_idx];
    float ac = sAc[r_idx];
    if (is_last_chunk) {
        float inv_l = (sLg[r_idx] > 0.0f) ? (1.0f / sLg[r_idx]) : 0.0f;
        const device float* gp = gate + q_off;
        device half* op = out + q_off;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            uint c = dq * 64u + 8u * j + fn;
            float2 cv = float2(float(Oq[j].thread_elements()[0]), float(Oq[j].thread_elements()[1]));
            float2 scaled_cv = (ac == 0.0f) ? float2(0.0f) : (cv * ac);
            float2 vv = first_chunk
                ? scaled_cv
                : ((ag == 0.0f) ? scaled_cv : fma(*(const device float2*)(og + c), float2(ag), scaled_cv));
            float2 gv = *(const device float2*)(gp + c);
            *(device half2*)(op + c) = half2(f32_to_f16_clamped((vv.x * inv_l) * sigmoid_f32(gv.x)),
                                             f32_to_f16_clamped((vv.y * inv_l) * sigmoid_f32(gv.y)));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            uint c = dq * 64u + 8u * j + fn;
            float2 cv = float2(float(Oq[j].thread_elements()[0]), float(Oq[j].thread_elements()[1]));
            float2 scaled_cv = (ac == 0.0f) ? float2(0.0f) : (cv * ac);
            device float2* ogp = (device float2*)(og + c);
            *ogp = first_chunk
                ? scaled_cv
                : ((ag == 0.0f) ? scaled_cv : fma(*ogp, float2(ag), scaled_cv));
        }
    }
}

// GQA-2 Grouped Hierarchical FP16-AMX FlashAttention-2 Prefill (drop-in grid: (gqa, Hkv*(M_pad/64), 1), 256 thr):
// - When gqa is even: 2 GQA heads x 32 Q-rows = 64 rows/TG -> 2x KV reuse (odd gqa falls back to 1 head x 64 rows)
// - 1x4 QK^T in FP32 accumulators (pre-scaled Q by scale_log2 -> zero FP16 QK^T overflow!) + In-Register 4-Lane Softmax
// - Native half4 FMA KV8/KV4 dequant (zero-duplicate 16B KV4) + FP32 O rescale with skip-1.0f fast path + CHUNK_K=512
template<int KV_BITS>
inline void qwen_gqa_prefill_flash_hier_impl(
    const device half*   q_h,
    const device float*  gate,
    const device uchar*  k_cache,
    const device uchar*  v_cache,
    const device half2*  k_sb,
    const device half2*  v_sb,
    device half*         out,
    device float*        o_f32, // scratch [M, Hq, 256] FP32 (reuses buf_split_o_)
    constant FullAttnParams& p,
    uint2 tgid, uint tid, uint lane, uint sg,
    threadgroup half  (&sKV)[32][264],
    threadgroup half  (&sP)[64][36],
    threadgroup float (&sA)[64],
    threadgroup float (&sMg)[64],
    threadgroup float (&sLg)[64],
    threadgroup float (&sAg)[64],
    threadgroup float (&sAc)[64]
) {
    constexpr uint BQ = 64u, BK = 32u, STR = 264u, CHUNK_K = 512u;
    if (p.Hkv == 0u) return;
    uint gqa = p.Hq / p.Hkv;
    uint n_qt64 = (p.M + BQ - 1u) / BQ;
    uint M_pad = n_qt64 * BQ;
    uint qt64 = tgid.y % n_qt64, hkv = tgid.y / n_qt64;
    bool use_gqa2 = ((gqa & 1u) == 0u);
    uint h0, t0;
    if (use_gqa2) {
        uint pair_idx = tgid.x >> 1;
        uint sub_q    = tgid.x & 1u;
        h0 = hkv * gqa + pair_idx * 2u;
        t0 = qt64 * 64u + sub_q * 32u;
    } else {
        h0 = hkv * gqa + tgid.x;
        t0 = qt64 * 64u;
    }
    if (tgid.x >= gqa || hkv >= p.Hkv || t0 >= p.M) return;

    uint qh = sg >> 2, dq = sg & 3u;
    uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 64u) { sMg[tid] = -INFINITY; sLg[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each SG owns 8 Q-rows x 32 K-cols in QK^T + 4-lane in-register online softmax!
    uint my_h  = use_gqa2 ? (h0 + qh) : h0;
    uint my_qt = use_gqa2 ? (dq * 8u) : (sg * 8u);
    uint my_r  = sg * 8u + fm;
    uint my_rt = my_qt + fm;
    const device half* qp_qk = q_h + ((ulong)my_h * M_pad + t0 + my_qt) * 256ul;

    const uint Q_SPAN = use_gqa2 ? 32u : 64u;
    uint max_kv = p.pos + min(t0 + Q_SPAN, p.M);
    uint kr = tid >> 3, ch = tid & 7u;

    bool first_chunk = true;
    for (uint kb_c = 0; kb_c < max_kv; kb_c += CHUNK_K) {
        uint kb_c_end = min(max_kv, kb_c + CHUNK_K);

        simdgroup_half8x8 O0[8], O1[8], O2[8], O3[8];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            O0[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O1[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O2[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O3[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
        }
        float m_r = -INFINITY, l_r = 0.0f;

        for (uint kb = kb_c; kb < kb_c_end; kb += BK) {
            uint tile_k = min(BK, kb_c_end - kb);
            // Phase 1: Load K tile into sKV
            qwen_hier_ld256<KV_BITS>(sKV, k_cache, k_sb, kb, tile_k, kr, ch, p.Hkv, hkv);
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

            // Phase 2: 1x4 QK^T -> s0..s3 accumulated in FP32 (q_h pre-scaled by scale_log2 -> zero FP16 QK^T overflow!)
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float,8,8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 256u; kk += 8u) {
                simdgroup_half8x8 qa, k0, k1, k2, k3;
                simdgroup_load(qa, qp_qk + kk, 256);
                simdgroup_load(k0, &sKV[0][kk],  STR, ulong2(0,0), true);
                simdgroup_load(k1, &sKV[8][kk],  STR, ulong2(0,0), true);
                simdgroup_load(k2, &sKV[16][kk], STR, ulong2(0,0), true);
                simdgroup_load(k3, &sKV[24][kk], STR, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s0, qa, k0, s0);
                simdgroup_multiply_accumulate(s1, qa, k1, s1);
                simdgroup_multiply_accumulate(s2, qa, k2, s2);
                simdgroup_multiply_accumulate(s3, qa, k3, s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2 (syncs K reads)

            // Phase 3: Load V into sKV CONCURRENT with 100% in-register 4-lane online softmax!
            qwen_hier_ld256<KV_BITS>(sKV, v_cache, v_sb, kb, tile_k, kr, ch, p.Hkv, hkv);

            bool interior = (kb + BK <= p.pos + t0);
            float v0 = s0.thread_elements()[0];
            float v1 = s0.thread_elements()[1];
            float v2 = s1.thread_elements()[0];
            float v3 = s1.thread_elements()[1];
            float v4 = s2.thread_elements()[0];
            float v5 = s2.thread_elements()[1];
            float v6 = s3.thread_elements()[0];
            float v7 = s3.thread_elements()[1];

            if (interior) {
                float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
                float p0 = finite_m ? exp2(v0 - mn) : 0.0f;
                float p1 = finite_m ? exp2(v1 - mn) : 0.0f;
                float p2 = finite_m ? exp2(v2 - mn) : 0.0f;
                float p3 = finite_m ? exp2(v3 - mn) : 0.0f;
                float p4 = finite_m ? exp2(v4 - mn) : 0.0f;
                float p5 = finite_m ? exp2(v5 - mn) : 0.0f;
                float p6 = finite_m ? exp2(v6 - mn) : 0.0f;
                float p7 = finite_m ? exp2(v7 - mn) : 0.0f;
                float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u  + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u  + fn]) = half2(p2, p3);
                *(threadgroup half2*)(&sP[my_r][16u + fn]) = half2(p4, p5);
                *(threadgroup half2*)(&sP[my_r][24u + fn]) = half2(p6, p7);
                if (fn == 0u) sA[my_r] = al;
            } else {
                uint gt = t0 + my_rt;
                bool tok_ok = (gt < p.M);
                uint lim = tok_ok ? min(tile_k, (p.pos + gt >= kb) ? (p.pos + gt - kb + 1u) : 0u) : 0u;
                bool ok0 = (0u  + fn < lim), ok1 = (1u  + fn < lim);
                bool ok2 = (8u  + fn < lim), ok3 = (9u  + fn < lim);
                bool ok4 = (16u + fn < lim), ok5 = (17u + fn < lim);
                bool ok6 = (24u + fn < lim), ok7 = (25u + fn < lim);
                if (!ok0) v0 = -INFINITY; if (!ok1) v1 = -INFINITY;
                if (!ok2) v2 = -INFINITY; if (!ok3) v3 = -INFINITY;
                if (!ok4) v4 = -INFINITY; if (!ok5) v5 = -INFINITY;
                if (!ok6) v6 = -INFINITY; if (!ok7) v7 = -INFINITY;
                float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
                float p0 = (ok0 && finite_m) ? exp2(v0 - mn) : 0.0f;
                float p1 = (ok1 && finite_m) ? exp2(v1 - mn) : 0.0f;
                float p2 = (ok2 && finite_m) ? exp2(v2 - mn) : 0.0f;
                float p3 = (ok3 && finite_m) ? exp2(v3 - mn) : 0.0f;
                float p4 = (ok4 && finite_m) ? exp2(v4 - mn) : 0.0f;
                float p5 = (ok5 && finite_m) ? exp2(v5 - mn) : 0.0f;
                float p6 = (ok6 && finite_m) ? exp2(v6 - mn) : 0.0f;
                float p7 = (ok7 && finite_m) ? exp2(v7 - mn) : 0.0f;
                float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u  + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u  + fn]) = half2(p2, p3);
                *(threadgroup half2*)(&sP[my_r][16u + fn]) = half2(p4, p5);
                *(threadgroup half2*)(&sP[my_r][24u + fn]) = half2(p6, p7);
                if (fn == 0u) sA[my_r] = al;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3 (syncs V load + sP/sA writes)

            // Phase 4: Exact FP32 rescale of O (skip when all 4 rows in SG have alpha == 1.0f; zero-guard a == 0.0f!) + PV
            uint rb = qh * 32u;
            float a0 = sA[rb+0u+fm], a1 = sA[rb+8u+fm], a2 = sA[rb+16u+fm], a3 = sA[rb+24u+fm];
            if (simd_any((a0 != 1.0f) || (a1 != 1.0f) || (a2 != 1.0f) || (a3 != 1.0f))) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    O0[j].thread_elements()[0] = (a0 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O0[j].thread_elements()[0]) * a0);
                    O0[j].thread_elements()[1] = (a0 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O0[j].thread_elements()[1]) * a0);
                    O1[j].thread_elements()[0] = (a1 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O1[j].thread_elements()[0]) * a1);
                    O1[j].thread_elements()[1] = (a1 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O1[j].thread_elements()[1]) * a1);
                    O2[j].thread_elements()[0] = (a2 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O2[j].thread_elements()[0]) * a2);
                    O2[j].thread_elements()[1] = (a2 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O2[j].thread_elements()[1]) * a2);
                    O3[j].thread_elements()[0] = (a3 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O3[j].thread_elements()[0]) * a3);
                    O3[j].thread_elements()[1] = (a3 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O3[j].thread_elements()[1]) * a3);
                }
            }
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 p0, p1, p2, p3;
                simdgroup_load(p0, &sP[rb + 0u][kk],  36);
                simdgroup_load(p1, &sP[rb + 8u][kk],  36);
                simdgroup_load(p2, &sP[rb + 16u][kk], 36);
                simdgroup_load(p3, &sP[rb + 24u][kk], 36);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    simdgroup_half8x8 vm; simdgroup_load(vm, &sKV[kk][dq * 64u + 8u * j], STR);
                    simdgroup_multiply_accumulate(O0[j], p0, vm, O0[j]);
                    simdgroup_multiply_accumulate(O1[j], p1, vm, O1[j]);
                    simdgroup_multiply_accumulate(O2[j], p2, vm, O2[j]);
                    simdgroup_multiply_accumulate(O3[j], p3, vm, O3[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #4 (syncs V & sP reads)
        }

        if (fn == 0u) {
            float mg = sMg[my_r], lg = sLg[my_r], mn = max(mg, m_r);
            float ag = (mg == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(mg - mn);
            float ac = (m_r == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m_r - mn);
            sMg[my_r] = mn;
            sLg[my_r] = fma(lg, ag, l_r * ac);
            sAg[my_r] = ag;
            sAc[my_r] = ac;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_last_chunk = (kb_c_end >= max_kv);
        uint rb = qh * 32u;
        uint hh = use_gqa2 ? (h0 + qh) : h0;
        uint tb = use_gqa2 ? t0 : (t0 + rb);
        qwen_hier_flush_qsub(O0, rb +  0u + fm, tb +  0u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O1, rb +  8u + fm, tb +  8u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O2, rb + 16u + fm, tb + 16u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O3, rb + 24u + fm, tb + 24u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        first_chunk = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen_gqa_prefill_flash_hier_f16_f16(
    const device half*  q_h   [[buffer(0)]], const device float* gate [[buffer(1)]],
    const device half*  kc    [[buffer(2)]], const device half*  vc   [[buffer(3)]],
    device half*        out   [[buffer(4)]], device float*       of32 [[buffer(5)]],
    constant FullAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[32][264], sP[64][36];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier_impl<16>(q_h, gate, (const device uchar*)kc, (const device uchar*)vc, nullptr, nullptr, out, of32, p, tgid, tid, lane, sg,
                                         sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier_q8_f16(
    const device half*   q_h   [[buffer(0)]], const device float*  gate [[buffer(1)]],
    const device uchar*  kc    [[buffer(2)]], const device uchar*  vc   [[buffer(3)]],
    const device half2*  ksb   [[buffer(4)]], const device half2*  vsb  [[buffer(5)]],
    device half*         out   [[buffer(6)]], device float*        of32 [[buffer(7)]],
    constant FullAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[32][264], sP[64][36];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier_impl<8>(q_h, gate, kc, vc, ksb, vsb, out, of32, p, tgid, tid, lane, sg,
                                        sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier_q4_f16(
    const device half*   q_h   [[buffer(0)]], const device float*  gate [[buffer(1)]],
    const device uchar*  kc    [[buffer(2)]], const device uchar*  vc   [[buffer(3)]],
    const device half2*  ksb   [[buffer(4)]], const device half2*  vsb  [[buffer(5)]],
    device half*         out   [[buffer(6)]], device float*        of32 [[buffer(7)]],
    constant FullAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[32][264], sP[64][36];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier_impl<4>(q_h, gate, kc, vc, ksb, vsb, out, of32, p, tgid, tid, lane, sg,
                                        sKV, sP, sA, sMg, sLg, sAg, sAc);
}

// ============================================================================
// Quest Query-Aware Block-Sparse Decode Attention (Opt-in via --sparse-kv-budget N)
// - Maintains exact per-32-token page (k_min, k_max) bounds in half2 (~1% KV RAM)
// - Scores all middle pages using exact mathematical Quest upper bound over all 6 GQA heads x M tokens,
//   normalized in log-softmax space (score_h - max_h) so every retrieval head is scale-invariant!
// - Always keeps sinks [0..127] + recent [kv_len-2048..kv_len-1] + exact top-K middle pages!
// ============================================================================
struct QuestParams {
    uint kv_len;
    uint Hq;
    uint Hkv;
    uint M;
    uint start_page;
    uint end_page;
    uint total_pages;
    uint sink_pages;
    uint recent_start_page;
    uint budget_pages;
    uint max_active_pages;
    uint score_stride;
};

template<int KV_BITS>
inline void qwen_quest_build_bounds_impl(
    const device uchar*  kc,
    const device half2*  ksb,
    device half2*        k_bounds,
    constant QuestParams& p,
    uint2 tgid, uint tid
) {
    uint hkv = tgid.x;
    uint pg  = p.start_page + tgid.y;
    if (hkv >= p.Hkv || pg >= p.end_page) return;
    uint d = tid; // 0..255
    float mn = INFINITY, mx = -INFINITY;
    uint kb = pg * 32u;
    uint k_lim = (p.kv_len > 0u) ? ((kb < p.kv_len) ? min(32u, p.kv_len - kb) : 0u) : 32u;
    if (k_lim == 0u) {
        k_bounds[((ulong)pg * p.Hkv + hkv) * 256ul + d] = half2(0.0h, 0.0h);
        return;
    }
    #pragma clang loop unroll_count(4)
    for (uint k = 0u; k < k_lim; k++) {
        ulong row = (ulong)(kb + k) * p.Hkv + hkv;
        float v;
        if (KV_BITS == 16) {
            v = float(((const device half*)kc)[row * 256ul + d]);
        } else if (KV_BITS == 8) {
            float2 sb = float2(ksb[row * 4ul + (d >> 6)]);
            v = fma(float(kc[row * 256ul + d]), sb.x, sb.y);
        } else {
            float2 sb = float2(ksb[row * 4ul + (d >> 6)]);
            uint grp = d >> 6, off = d & 63u;
            uchar b = kc[row * 128ul + grp * 32u + (off & 31u)];
            uint qv = (off < 32u) ? (b & 0x0Fu) : (b >> 4u);
            v = fma(float(qv), sb.x, sb.y);
        }
        mn = min(mn, v);
        mx = max(mx, v);
    }
    k_bounds[((ulong)pg * p.Hkv + hkv) * 256ul + d] = half2(f32_to_f16_clamped(mn), f32_to_f16_clamped(mx));
}

kernel void qwen_quest_build_bounds_f16(
    const device half* kc [[buffer(0)]], device half2* kb [[buffer(1)]],
    constant QuestParams& p [[buffer(2)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { qwen_quest_build_bounds_impl<16>((const device uchar*)kc, nullptr, kb, p, tgid, tid); }

kernel void qwen_quest_build_bounds_q8(
    const device uchar* kc [[buffer(0)]], const device half2* ksb [[buffer(1)]], device half2* kb [[buffer(2)]],
    constant QuestParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { qwen_quest_build_bounds_impl<8>(kc, ksb, kb, p, tgid, tid); }

kernel void qwen_quest_build_bounds_q4(
    const device uchar* kc [[buffer(0)]], const device half2* ksb [[buffer(1)]], device half2* kb [[buffer(2)]],
    constant QuestParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { qwen_quest_build_bounds_impl<4>(kc, ksb, kb, p, tgid, tid); }

kernel void qwen_quest_score_pages(
    const device float*  q_in        [[buffer(0)]], // [M, Hq, 256]
    const device half2*  k_bounds    [[buffer(1)]], // [max_pages, Hkv, 256]
    device float*        page_scores [[buffer(2)]], // [Hkv*7, score_stride]
    constant QuestParams& p          [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    if (p.Hkv == 0u || hkv >= p.Hkv) return;

    const uint real_gqa = p.Hq / p.Hkv;
    const uint gqa      = min(6u, real_gqa);

    threadgroup half sQlo[6][256];
    threadgroup half sQhi[6][256];
    for (uint hl = 0u; hl < gqa; hl++) {
        float lo = (p.M > 0u) ? INFINITY : 0.0f;
        float hi = (p.M > 0u) ? -INFINITY : 0.0f;
        for (uint t = 0u; t < p.M; t++) {
            float qv = q_in[((ulong)t * p.Hq + (hkv * real_gqa + hl)) * 256ul + tid];
            lo = min(lo, qv);
            hi = max(hi, qv);
        }
        sQlo[hl][tid] = f32_to_f16_clamped(lo);
        sQhi[hl][tid] = f32_to_f16_clamped(hi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_mid    = (p.recent_start_page > p.sink_pages) ? (p.recent_start_page - p.sink_pages) : 0u;
    uint y_stride = max(1u, n_tg.y) * 8u;
    for (uint idx = tgid.y * 8u + sg; idx < n_mid; idx += y_stride) {
        uint pg = p.sink_pages + idx;
        const device uint4* kb_u4 = (const device uint4*)(k_bounds + ((ulong)pg * p.Hkv + hkv) * 256ul + lane * 8u);
        const uint4 u0 = kb_u4[0];
        const uint4 u1 = kb_u4[1];
        const half2 b0 = as_type<half2>(u0.x), b1 = as_type<half2>(u0.y);
        const half2 b2 = as_type<half2>(u0.z), b3 = as_type<half2>(u0.w);
        const half2 b4 = as_type<half2>(u1.x), b5 = as_type<half2>(u1.y);
        const half2 b6 = as_type<half2>(u1.z), b7 = as_type<half2>(u1.w);
        const float4 kmn0 = float4(b0.x, b1.x, b2.x, b3.x);
        const float4 kmx0 = float4(b0.y, b1.y, b2.y, b3.y);
        const float4 kmn1 = float4(b4.x, b5.x, b6.x, b7.x);
        const float4 kmx1 = float4(b4.y, b5.y, b6.y, b7.y);
        for (uint hl = 0u; hl < gqa; hl++) {
            const float4 ql0 = float4(*(const threadgroup half4*)(&sQlo[hl][lane * 8u]));
            const float4 qh0 = float4(*(const threadgroup half4*)(&sQhi[hl][lane * 8u]));
            const float4 ql1 = float4(*(const threadgroup half4*)(&sQlo[hl][lane * 8u + 4u]));
            const float4 qh1 = float4(*(const threadgroup half4*)(&sQhi[hl][lane * 8u + 4u]));
            const float4 m0  = max(max(qh0 * kmx0, qh0 * kmn0), max(ql0 * kmx0, ql0 * kmn0));
            const float4 m1  = max(max(qh1 * kmx1, qh1 * kmn1), max(ql1 * kmx1, ql1 * kmn1));
            const float4 sum4 = m0 + m1;
            const float acc = (sum4.x + sum4.y) + (sum4.z + sum4.w);
            float s_hl = simd_sum(acc);
            if (lane == 0u && pg < p.score_stride) {
                page_scores[((ulong)hkv * 7u + hl) * p.score_stride + pg] = s_hl;
            }
        }
    }
}

// Exact IEEE-754 order-preserving descending uint key for Quest Radix Top-K:
//   larger finite float -> strictly smaller uint key; +/-0.0f canonicalized to 0x7FFFFFFFu;
//   non-finite (-INF, +INF, NaN) -> 0xFFFFFFFFu (strictly worst key, never stalls selection).
inline uint qwen_float_to_desc_key(float x) {
    if (!qwen_is_finite_f32(x)) return 0xFFFFFFFFu;
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) == 0u) return 0x7FFFFFFFu;
    return ((u & 0x80000000u) != 0u) ? u : (u ^ 0x7FFFFFFFu);
}

// Adaptive 1-to-4-pass 256-bin IEEE-754 radix-histogram Top-K selection (shared by Quest & Quest mblock8).
// Eliminates 20-step binary search (40 barriers -> 6-12 barriers; 5-10x fewer DRAM passes when n_mid > 4096)
// while strictly preserving exact 1-ULP ordering, 100% top-1 needle survival, 400-tie & -INF/NaN safety.
inline void qwen_quest_select_topk_radix_impl(
    device float*         page_scores,
    device uint*          active_pages,
    device uint*          active_counts,
    constant QuestParams& p,
    uint                  slot,
    uint                  tid,
    uint                  lane,
    uint                  sg,
    threadgroup float       (&sMaxH)[6],
    threadgroup float       (&sRedF)[6][8],
    threadgroup uint        (&sRedU)[8],
    threadgroup uint        (&sCut)[3],
    threadgroup atomic_uint (&sBits)[256],
    threadgroup atomic_uint& sTaken
) {
    const uint gqa = min(6u, p.Hq / p.Hkv);

    uint pg_lo = p.sink_pages;
    uint pg_hi = min(p.recent_start_page, min(p.total_pages, min(p.score_stride, 8192u)));
    uint n_rec = (p.total_pages > p.recent_start_page) ? (p.total_pages - p.recent_start_page) : 0u;
    uint K_mid = (p.budget_pages > p.sink_pages + n_rec) ? (p.budget_pages - p.sink_pages - n_rec) : 0u;
    uint n_mid = (pg_hi > pg_lo) ? (pg_hi - pg_lo) : 0u;
    if (K_mid > n_mid) K_mid = n_mid;

    // 1. Fused per-head finite max over middle pages (ignores -INF/NaN)
    float mx[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
        for (uint hl = 0u; hl < gqa; hl++) {
            float sc = page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg];
            if (qwen_is_finite_f32(sc)) mx[hl] = max(mx[hl], sc);
        }
    }
    for (uint hl = 0u; hl < gqa; hl++) {
        float m = simd_max(mx[hl]);
        if (lane == 0u) sRedF[hl][sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint hl = 0u; hl < gqa; hl++) {
            float v = simd_max((lane < 8u) ? sRedF[hl][lane] : -INFINITY);
            if (lane == 0u) sMaxH[hl] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Combined scale-invariant score -> order-preserving descending uint key (<= 4096 pages in regs!)
    const bool use_reg = (n_mid <= 4096u);
    uint  k_reg[16];
    uint  n_own = 0u;
    device uint* comb_u = (device uint*)(page_scores + ((ulong)slot * 7u + 6u) * p.score_stride);
    if (use_reg) {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            float c = -INFINITY;
            for (uint hl = 0u; hl < gqa; hl++) {
                float sc = page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg];
                float mh = sMaxH[hl];
                if (qwen_is_finite_f32(sc) && qwen_is_finite_f32(mh)) c = max(c, sc - mh);
            }
            k_reg[n_own++] = qwen_float_to_desc_key(c);
        }
    } else {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            float c = -INFINITY;
            for (uint hl = 0u; hl < gqa; hl++) {
                float sc = page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg];
                float mh = sMaxH[hl];
                if (qwen_is_finite_f32(sc) && qwen_is_finite_f32(mh)) c = max(c, sc - mh);
            }
            comb_u[pg] = qwen_float_to_desc_key(c);
        }
    }

    // 3. Adaptive 1-to-4-pass 256-bin radix histogram selection (exact down to 1 ULP, zero overflow!)
    uint strict_lt    = 0u;
    uint tie_hi       = 0xFFFFFFFFu;
    bool exact_no_tie = false;
    if (K_mid > 0u && K_mid < n_mid) {
        uint prefix     = 0u;
        uint match_mask = 0u;
        uint rem_k      = K_mid;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            atomic_store_explicit(&sBits[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    uint kv = k_reg[j];
                    if ((kv & match_mask) == prefix) {
                        atomic_fetch_add_explicit(&sBits[(kv >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    uint kv = comb_u[pg];
                    if ((kv & match_mask) == prefix) {
                        atomic_fetch_add_explicit(&sBits[(kv >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Parallel 256-bin prefix sum across 8 SGs (1 bin per thread)
            const uint h  = atomic_load_explicit(&sBits[tid], memory_order_relaxed);
            const uint ex = simd_prefix_exclusive_sum(h);
            const uint st = simd_sum(h);
            if (lane == 0u) sRedU[sg] = st;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_off = 0u;
            for (uint s = 0u; s < sg; ++s) sg_off += sRedU[s];
            const uint excl = sg_off + ex;
            const uint incl = excl + h;
            if (excl < rem_k && incl >= rem_k) {
                sCut[0] = prefix | (tid << shift);
                sCut[1] = rem_k - excl;
                sCut[2] = (incl == rem_k) ? 2u : ((pass == 3u) ? 1u : 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint next_prefix = sCut[0];
            const uint next_rem    = sCut[1];
            const uint done_mode   = sCut[2];
            if (done_mode == 2u) {
                // Exact bin boundary: count(kv <= tie_hi) == K_mid exactly!
                const uint low_mask = (shift == 0u) ? 0u : ((1u << shift) - 1u);
                strict_lt    = next_prefix;
                tie_hi       = next_prefix | low_mask;
                exact_no_tie = true;
                break;
            } else if (done_mode == 1u) {
                // Exact 32-bit key with ties: count(kv < strict_lt) < K_mid, Pass 2 fills from kv == strict_lt!
                strict_lt    = next_prefix;
                tie_hi       = next_prefix;
                exact_no_tie = false;
                break;
            } else {
                prefix     = next_prefix;
                rem_k      = next_rem;
                match_mask |= (0xFFu << shift);
            }
        }
    }

    // 4. Mark sinks + recent + exact top-K_mid middle pages into 8192-bit SRAM bitmask
    atomic_store_explicit(&sBits[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&sTaken, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sink_lim = min(p.sink_pages, 8192u);
    for (uint pg = tid; pg < sink_lim; pg += 256u) {
        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
    }
    uint rec_lim = min(p.total_pages, 8192u);
    for (uint pg = p.recent_start_page + tid; pg < rec_lim; pg += 256u) {
        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
    }
    if (K_mid > 0u) {
        if (K_mid == n_mid) {
            for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                if (pg < 8192u) {
                    atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                }
            }
        } else if (exact_no_tie) {
            // Exact bin boundary: count(kv <= tie_hi) == K_mid -> single race-free pass!
            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    if (k_reg[j] <= tie_hi) {
                        uint pg = pg_lo + tid + j * 256u;
                        if (pg < 8192u) {
                            atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                        }
                    }
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    if (comb_u[pg] <= tie_hi && pg < 8192u) {
                        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            }
        } else {
            // Pass 1: strictly better than cutoff (kv < strict_lt): guaranteed count < K_mid -> 100% needle survival!
            if (use_reg) {
                for (uint j = 0u; j < n_own; ++j) {
                    if (k_reg[j] < strict_lt) {
                        uint pg = pg_lo + tid + j * 256u;
                        uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                        if (taken_slot < K_mid && pg < 8192u) {
                            atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                        }
                    }
                }
            } else {
                for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                    if (comb_u[pg] < strict_lt) {
                        uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                        if (taken_slot < K_mid && pg < 8192u) {
                            atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Pass 2: fill exact remaining K_mid slots from ties (kv == strict_lt)
            if (atomic_load_explicit(&sTaken, memory_order_relaxed) < K_mid) {
                if (use_reg) {
                    for (uint j = 0u; j < n_own; ++j) {
                        if (k_reg[j] == strict_lt) {
                            if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                            uint pg = pg_lo + tid + j * 256u;
                            uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                            if (taken_slot < K_mid && pg < 8192u) {
                                atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                            }
                        }
                    }
                } else {
                    for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                        if (comb_u[pg] == strict_lt) {
                            if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                            uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                            if (taken_slot < K_mid && pg < 8192u) {
                                atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                            }
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Parallel prefix-sum stream compaction into strictly ascending active_pages[slot][0..cnt-1]
    uint w = atomic_load_explicit(&sBits[tid], memory_order_relaxed);
    uint c = popcount(w);
    uint sg_ex = simd_prefix_exclusive_sum(c);
    uint sg_tot = simd_sum(c);
    if (lane == 0u) sRedU[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint k = 0u; k < sg; k++) sg_off += sRedU[k];
    uint out_pos = sg_off + sg_ex;
    ulong out_base = (ulong)slot * p.max_active_pages;
    uint cur_w = w;
    while (cur_w != 0u) {
        uint b = ctz(cur_w);
        if (out_pos < p.max_active_pages) active_pages[out_base + out_pos] = tid * 32u + b;
        out_pos++;
        cur_w &= (cur_w - 1u);
    }
    if (tid == 255u) {
        active_counts[slot] = min(out_pos, p.max_active_pages);
    }
}

kernel void qwen_quest_select_topk(
    device float*        page_scores   [[buffer(0)]], // [Hkv*7, score_stride]
    device uint*         active_pages  [[buffer(1)]], // [Hkv, max_active_pages]
    device uint*         active_counts [[buffer(2)]], // [Hkv]
    constant QuestParams& p            [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint hkv = tgid;
    if (p.Hkv == 0u || hkv >= p.Hkv) return;
    threadgroup float       sMaxH[6];
    threadgroup float       sRedF[6][8];
    threadgroup uint        sRedU[8];
    threadgroup uint        sCut[3];
    threadgroup atomic_uint sBits[256];
    threadgroup atomic_uint sTaken;
    qwen_quest_select_topk_radix_impl(page_scores, active_pages, active_counts, p, hkv, tid, lane, sg,
                                      sMaxH, sRedF, sRedU, sCut, sBits, sTaken);
}

// ============================================================================
// 12. 32-Token COW Radix KV Page-Table Kernels
//     Up to 16 slabs per layer; page-major physical layout inside each slab s:
//       k_slab[s],  v_slab[s] : [pages_in_slab, Hkv, 32, D_bytes]
//       ks_slab[s], vs_slab[s]: [pages_in_slab, Hkv, 32, D/64] half2(scale, min)
//     phys_page_table[logical_pg] = (slab_idx << 16) | page_in_slab
// ============================================================================

struct KvSlabTableRO {
    const device uchar* k_slab[16];
    const device uchar* v_slab[16];
    const device half2* ks_slab[16];
    const device half2* vs_slab[16];
};

struct KvSlabTableRW {
    device uchar* k_slab[16];
    device uchar* v_slab[16];
    device half2* ks_slab[16];
    device half2* vs_slab[16];
};

struct KvCopyPageParams {
    uint src_entry;   // (src_slab << 16) | src_page_in_slab
    uint dst_entry;   // (dst_slab << 16) | dst_page_in_slab
    uint Hkv;
    uint D;           // 256 (or 128, 64)
    uint num_tokens;  // 1..32 (supports partial-page COW split!)
    uint kv_bits;     // 16 = KV16, 8 = KV8, 4 = KV4
    uint pad0;
    uint pad1;
};

struct KvPagedTransferParams {
    uint start_tok;   // logical start token in paged KV cache
    uint num_tokens;  // number of tokens to copy
    uint Hkv;
    uint D;           // 256 (or 128, 64)
    uint kv_bits;     // 16, 8, 4
    uint dir;         // 0 = paged -> flat (save .micache), 1 = flat -> paged (load .micache)
    uint flat_offset; // starting token offset in flat staging buffer
    uint pad0;
};

// ----------------------------------------------------------------------------
// 12a. Paged KV Prep (KV16 / KV8 / KV4 x Standard / M-RoPE / Tree)
//      Grid: (Hkv, M, 1), TG: (32, 1, 1)
//      Buffers: k_proj[0], v_proj[1], k_norm[2], slabs(KvSlabTableRW)[3],
//               phys_page_table[4], FullAttnParams[5] (+ pos3d[6] or TreeParams[6])
// ----------------------------------------------------------------------------
template<int KV_BITS, int MODE>
inline void qwen_full_attn_kv_prep_paged_impl(
    const device float*     k_proj,
    const device float*     v_proj,
    const device ushort*    k_norm,
    constant KvSlabTableRW& slabs,
    const device uint*      phys_page_table,
    constant FullAttnParams& p,
    const device int*       pos3d,
    constant TreeParams*    tp,
    uint2 tgid,
    uint  lane
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M || (MODE == 2 && t >= 16u)) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;

    uint log_tok = p.pos + t;
    uint entry   = phys_page_table[log_tok >> 5];
    uint sidx    = (entry >> 16) & 15u;
    uint pg_s    = entry & 0xFFFFu;
    uint tok_pg  = log_tok & 31u;
    ulong row    = ((ulong)pg_s * p.Hkv + h) * 32ul + tok_pg;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float kv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? ksrc[idx] : 0.0f;
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = (idx < p.D) ? vsrc[idx] : 0.0f;
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    int rope_pos = (MODE == 2) ? (int(tp->mask_base_pos + tp->depth[t]) + p.rope_offset)
                               : (int(log_tok) + p.rope_offset);
    const device int* pos3d_row = (MODE == 1) ? (pos3d + (ulong)t * 3ul) : nullptr;
    qwen_apply_rope_regs(kv, p.D, p.rotary_dim, p.rope_theta, rope_pos, pos3d_row, (MODE == 1), lane);

    if (KV_BITS == 16) {
        device half* kdst = (device half*)(slabs.k_slab[sidx] + row * ((ulong)p.D * 2ul));
        device half* vdst = (device half*)(slabs.v_slab[sidx] + row * ((ulong)p.D * 2ul));
        for (uint i = 0; i < n_vec; i++) {
            uint idx = i * 32u + lane;
            if (idx < p.D) {
                kdst[idx] = f32_to_f16_clamped(kv[i]);
                vdst[idx] = f32_to_f16_clamped(vv[i]);
            }
        }
    } else {
        const ulong bytes_per_head = (KV_BITS == 8) ? (ulong)p.D : (ulong)(p.D >> 1);
        const ulong n_sb = (ulong)(p.D >> 6);
        const uint  n_grp = min(p.D >> 6, 4u);
        constexpr float QMAX = (KV_BITS == 8) ? 255.0f : 15.0f;
        device uchar* kdst = slabs.k_slab[sidx] + row * bytes_per_head;
        device uchar* vdst = slabs.v_slab[sidx] + row * bytes_per_head;
        device half2* ksbd = slabs.ks_slab[sidx] + row * n_sb;
        device half2* vsbd = slabs.vs_slab[sidx] + row * n_sb;

        for (uint g = 0; g < n_grp; g++) {
            float ka = clamp_f16(kv[2u * g]);
            float kb = clamp_f16(kv[2u * g + 1u]);
            float kmn = simd_min(min(ka, kb));
            float kmx = simd_max(max(ka, kb));
            half kmn_h = f32_to_f16_clamped(kmn);
            float kmn_q = float(kmn_h);
            float krng = max(0.0f, kmx - kmn_q);
            half fs_kh = f32_to_f16_clamped((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
            float fs_kq = float(fs_kh);
            float inv_k = (fs_kq > 0.0f && qwen_is_finite_f32(fs_kq)) ? (1.0f / fs_kq) : 0.0f;
            if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
            uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
            uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
            if (KV_BITS == 8) {
                kdst[(2u * g) * 32u + lane]      = uchar(qk0);
                kdst[(2u * g + 1u) * 32u + lane] = uchar(qk1);
            } else {
                kdst[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
            }

            float va = clamp_f16(vv[2u * g]);
            float vb = clamp_f16(vv[2u * g + 1u]);
            float vmn = simd_min(min(va, vb));
            float vmx = simd_max(max(va, vb));
            half vmn_h = f32_to_f16_clamped(vmn);
            float vmn_q = float(vmn_h);
            float vrng = max(0.0f, vmx - vmn_q);
            half fs_vh = f32_to_f16_clamped((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
            float fs_vq = float(fs_vh);
            float inv_v = (fs_vq > 0.0f && qwen_is_finite_f32(fs_vq)) ? (1.0f / fs_vq) : 0.0f;
            if (lane == 0u) vsbd[g] = half2(fs_vh, vmn_h);
            uint qv0 = uint(clamp(rint((va - vmn_q) * inv_v), 0.0f, QMAX));
            uint qv1 = uint(clamp(rint((vb - vmn_q) * inv_v), 0.0f, QMAX));
            if (KV_BITS == 8) {
                vdst[(2u * g) * 32u + lane]      = uchar(qv0);
                vdst[(2u * g + 1u) * 32u + lane] = uchar(qv1);
            } else {
                vdst[g * 32u + lane] = uchar(qv0 | (qv1 << 4u));
            }
        }
    }
}

kernel void qwen_full_attn_kv_prep_paged_f16(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<16, 0>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, nullptr, nullptr, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_paged_f16_mrope(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    const device int* pos3d [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<16, 1>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, pos3d, nullptr, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_paged_f16_tree(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    constant TreeParams& tp [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<16, 2>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, nullptr, &tp, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_paged_q8(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<8, 0>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, nullptr, nullptr, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_paged_q8_mrope(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    const device int* pos3d [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<8, 1>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, pos3d, nullptr, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_paged_q8_tree(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    constant TreeParams& tp [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<8, 2>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, nullptr, &tp, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_paged_q4(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<4, 0>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, nullptr, nullptr, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_paged_q4_mrope(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    const device int* pos3d [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<4, 1>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, pos3d, nullptr, tgid, lane);
}

kernel void qwen_full_attn_kv_prep_paged_q4_tree(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    constant TreeParams& tp [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    qwen_full_attn_kv_prep_paged_impl<4, 2>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, nullptr, &tp, tgid, lane);
}

// ----------------------------------------------------------------------------
// 12b. COW Partial/Full Page Copy (across any two (slab, page_in_slab) entries)
//      Grid: (Hkv, num_tokens, 1), TG: (32, 1, 1) (any TG 32..256 works)
// ----------------------------------------------------------------------------
kernel void qwen_kv_copy_page(
    constant KvSlabTableRW&    slabs [[buffer(0)]],
    constant KvCopyPageParams& p     [[buffer(1)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint2 tg_size                    [[threads_per_threadgroup]]
) {
    const uint hkv = tgid.x;
    const uint tok = tgid.y;
    if (hkv >= p.Hkv || tok >= p.num_tokens || tok >= 32u || p.src_entry == p.dst_entry) return;

    const uint src_sidx = (p.src_entry >> 16) & 15u;
    const uint src_pg   = p.src_entry & 0xFFFFu;
    const uint dst_sidx = (p.dst_entry >> 16) & 15u;
    const uint dst_pg   = p.dst_entry & 0xFFFFu;

    const ulong src_row = ((ulong)src_pg * p.Hkv + hkv) * 32ul + tok;
    const ulong dst_row = ((ulong)dst_pg * p.Hkv + hkv) * 32ul + tok;

    const uint bytes_per_row = (p.kv_bits == 16u) ? (p.D * 2u)
                             : ((p.kv_bits == 8u) ? p.D : (p.D >> 1));
    const uint n_u4 = bytes_per_row >> 4;
    const uint tgs  = tg_size.x;
    const device uint4* sk = (const device uint4*)(slabs.k_slab[src_sidx] + src_row * bytes_per_row);
    const device uint4* sv = (const device uint4*)(slabs.v_slab[src_sidx] + src_row * bytes_per_row);
    device uint4*       dk = (device uint4*)(slabs.k_slab[dst_sidx] + dst_row * bytes_per_row);
    device uint4*       dv = (device uint4*)(slabs.v_slab[dst_sidx] + dst_row * bytes_per_row);
    for (uint i = tid; i < n_u4; i += tgs) {
        dk[i] = sk[i];
        dv[i] = sv[i];
    }
    if (p.kv_bits != 16u) {
        const uint n_sb = p.D >> 6;
        const device half2* sks = slabs.ks_slab[src_sidx] + src_row * n_sb;
        const device half2* svs = slabs.vs_slab[src_sidx] + src_row * n_sb;
        device half2*       dks = slabs.ks_slab[dst_sidx] + dst_row * n_sb;
        device half2*       dvs = slabs.vs_slab[dst_sidx] + dst_row * n_sb;
        for (uint i = tid; i < n_sb; i += tgs) {
            dks[i] = sks[i];
            dvs[i] = svs[i];
        }
    }
}

// ----------------------------------------------------------------------------
// 12c. Paged Tree Winning-Path KV Compaction (KV16 / KV8 / KV4, cross-page/slab safe)
//      Grid: (Hkv, 1, 1), TG: (32, 1, 1) (any TG 32..256 works)
//      Safe in-place because DFS pr.path[j] >= j is strictly increasing.
// ----------------------------------------------------------------------------
kernel void qwen_kv_compact_paged(
    constant KvSlabTableRW&    slabs           [[buffer(0)]],
    const device uint*         phys_page_table [[buffer(1)]],
    constant PathReplayParams& pr              [[buffer(2)]],
    uint  hkv                                  [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint  tg_size                              [[threads_per_threadgroup]]
) {
    if (hkv >= pr.Hkv) return;

    const uint bytes_per_row = (pr.kv_bits == 16u) ? (pr.D * 2u)
                             : ((pr.kv_bits == 8u) ? pr.D : (pr.D >> 1));
    const uint n_u4 = bytes_per_row >> 4;
    const uint n_sb = pr.D >> 6;

    const uint n_len = min(pr.len, 16u);
    for (uint j = 0u; j < n_len; ++j) {
        const uint src = pr.path[j];
        if (src == j) continue;

        const uint d_tok   = pr.pre_pos + j;
        const uint s_tok   = pr.pre_pos + src;
        const uint d_entry = phys_page_table[d_tok >> 5];
        const uint s_entry = phys_page_table[s_tok >> 5];
        const uint d_sidx  = (d_entry >> 16) & 15u;
        const uint s_sidx  = (s_entry >> 16) & 15u;
        const ulong d_row  = ((ulong)(d_entry & 0xFFFFu) * pr.Hkv + hkv) * 32ul + (d_tok & 31u);
        const ulong s_row  = ((ulong)(s_entry & 0xFFFFu) * pr.Hkv + hkv) * 32ul + (s_tok & 31u);

        const device uint4* sk = (const device uint4*)(slabs.k_slab[s_sidx] + s_row * bytes_per_row);
        const device uint4* sv = (const device uint4*)(slabs.v_slab[s_sidx] + s_row * bytes_per_row);
        device uint4*       dk = (device uint4*)(slabs.k_slab[d_sidx] + d_row * bytes_per_row);
        device uint4*       dv = (device uint4*)(slabs.v_slab[d_sidx] + d_row * bytes_per_row);
        for (uint i = tid; i < n_u4; i += tg_size) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        if (pr.kv_bits != 16u) {
            const device half2* sks = slabs.ks_slab[s_sidx] + s_row * n_sb;
            const device half2* svs = slabs.vs_slab[s_sidx] + s_row * n_sb;
            device half2*       dks = slabs.ks_slab[d_sidx] + d_row * n_sb;
            device half2*       dvs = slabs.vs_slab[d_sidx] + d_row * n_sb;
            for (uint i = tid; i < n_sb; i += tg_size) {
                dks[i] = sks[i];
                dvs[i] = svs[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 12d. Paged High-Speed Hierarchical Prefill FlashAttention-2 (M >= 64, BK = 32)
//      Drop-in Grid: (gqa, Hkv * (M_pad / 64), 1), TG: (256, 1, 1)
//      Buffers: q_h[0], gate[1], slabs(KvSlabTableRO)[2], phys_page_table[3],
//               out[4], of32[5], FullAttnParams[6]
// ----------------------------------------------------------------------------
template<int KV_BITS>
__attribute__((always_inline)) inline void qwen_hier_ld256_paged(
    threadgroup half (&sKV)[32][264],
    const device uchar* slab_kv,
    const device half2* slab_sb,
    uint pg_in_slab, uint tile_k, uint kr, uint ch, uint Hkv, uint hkv
) {
    threadgroup half4* dst = (threadgroup half4*)(&sKV[kr][ch * 32u]);
    if (kr < tile_k) {
        ulong row = ((ulong)pg_in_slab * Hkv + hkv) * 32ul + kr;
        if (KV_BITS == 16) {
            const device uint4* hp = (const device uint4*)(slab_kv + row * 512ul + ch * 64u);
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(&sKV[kr][ch * 32u]);
            dst_u4[0] = hp[0]; dst_u4[1] = hp[1]; dst_u4[2] = hp[2]; dst_u4[3] = hp[3];
        } else if (KV_BITS == 8) {
            half2 s = slab_sb[row * 4ul + (ch >> 1)];
            half4 hs = half4(s.x), hb = half4(s.y);
            const device uint4* qp = (const device uint4*)(slab_kv + row * 256ul + ch * 32u);
            uint4 u0 = qp[0], u1 = qp[1];
            dst[0] = fma(half4(as_type<uchar4>(u0.x)), hs, hb);
            dst[1] = fma(half4(as_type<uchar4>(u0.y)), hs, hb);
            dst[2] = fma(half4(as_type<uchar4>(u0.z)), hs, hb);
            dst[3] = fma(half4(as_type<uchar4>(u0.w)), hs, hb);
            dst[4] = fma(half4(as_type<uchar4>(u1.x)), hs, hb);
            dst[5] = fma(half4(as_type<uchar4>(u1.y)), hs, hb);
            dst[6] = fma(half4(as_type<uchar4>(u1.z)), hs, hb);
            dst[7] = fma(half4(as_type<uchar4>(u1.w)), hs, hb);
        } else {
            uint grp64  = ch >> 1;
            uint half16 = ch & 1u;
            half2 s = slab_sb[row * 4ul + grp64];
            half4 hs = half4(s.x), hb = half4(s.y);
            uint4 u = *(const device uint4*)(slab_kv + row * 128ul + grp64 * 32u + half16 * 16u);
            threadgroup half4* dst_lo = (threadgroup half4*)(&sKV[kr][grp64 * 64u + half16 * 16u]);
            threadgroup half4* dst_hi = dst_lo + 8u;
            uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
            uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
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
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; i++) dst[i] = half4(0.0h);
    }
}

template<int KV_BITS>
inline void qwen_gqa_prefill_flash_hier_paged_impl(
    const device half*      q_h,
    const device float*     gate,
    constant KvSlabTableRO& slabs,
    const device uint*      phys_page_table,
    device half*            out,
    device float*           o_f32,
    constant FullAttnParams& p,
    uint2 tgid, uint tid, uint lane, uint sg,
    threadgroup half  (&sKV)[32][264],
    threadgroup half  (&sP)[64][36],
    threadgroup float (&sA)[64],
    threadgroup float (&sMg)[64],
    threadgroup float (&sLg)[64],
    threadgroup float (&sAg)[64],
    threadgroup float (&sAc)[64]
) {
    constexpr uint BQ = 64u, BK = 32u, STR = 264u, CHUNK_K = 512u;
    if (p.Hkv == 0u) return;
    uint gqa = p.Hq / p.Hkv;
    uint n_qt64 = (p.M + BQ - 1u) / BQ;
    uint M_pad = n_qt64 * BQ;
    uint qt64 = tgid.y % n_qt64, hkv = tgid.y / n_qt64;
    bool use_gqa2 = ((gqa & 1u) == 0u);
    uint h0, t0;
    if (use_gqa2) {
        uint pair_idx = tgid.x >> 1;
        uint sub_q    = tgid.x & 1u;
        h0 = hkv * gqa + pair_idx * 2u;
        t0 = qt64 * 64u + sub_q * 32u;
    } else {
        h0 = hkv * gqa + tgid.x;
        t0 = qt64 * 64u;
    }
    if (tgid.x >= gqa || hkv >= p.Hkv || t0 >= p.M) return;

    uint qh = sg >> 2, dq = sg & 3u;
    uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 64u) { sMg[tid] = -INFINITY; sLg[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_h  = use_gqa2 ? (h0 + qh) : h0;
    uint my_qt = use_gqa2 ? (dq * 8u) : (sg * 8u);
    uint my_r  = sg * 8u + fm;
    uint my_rt = my_qt + fm;
    const device half* qp_qk = q_h + ((ulong)my_h * M_pad + t0 + my_qt) * 256ul;

    const uint Q_SPAN = use_gqa2 ? 32u : 64u;
    uint max_kv = p.pos + min(t0 + Q_SPAN, p.M);
    uint kr = tid >> 3, ch = tid & 7u;

    bool first_chunk = true;
    for (uint kb_c = 0; kb_c < max_kv; kb_c += CHUNK_K) {
        uint kb_c_end = min(max_kv, kb_c + CHUNK_K);

        simdgroup_half8x8 O0[8], O1[8], O2[8], O3[8];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            O0[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O1[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O2[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
            O3[j] = make_filled_simdgroup_matrix<half,8,8>(0.0h);
        }
        float m_r = -INFINITY, l_r = 0.0f;

        for (uint kb = kb_c; kb < kb_c_end; kb += BK) {
            uint tile_k   = min(BK, kb_c_end - kb);
            uint pt_entry = phys_page_table[kb >> 5];
            uint sidx     = (pt_entry >> 16) & 15u;
            uint pg_s     = pt_entry & 0xFFFFu;

            // Phase 1: Load K tile into sKV (contiguous 32-tok page-major burst!)
            qwen_hier_ld256_paged<KV_BITS>(sKV, slabs.k_slab[sidx], slabs.ks_slab[sidx], pg_s, tile_k, kr, ch, p.Hkv, hkv);
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

            // Phase 2: 1x4 QK^T -> s0..s3 accumulated in FP32 (q_h pre-scaled by scale_log2 -> zero FP16 QK^T overflow!)
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float,8,8>(0.0f), s1 = s0, s2 = s0, s3 = s0;
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 256u; kk += 8u) {
                simdgroup_half8x8 qa, k0, k1, k2, k3;
                simdgroup_load(qa, qp_qk + kk, 256);
                simdgroup_load(k0, &sKV[0][kk],  STR, ulong2(0,0), true);
                simdgroup_load(k1, &sKV[8][kk],  STR, ulong2(0,0), true);
                simdgroup_load(k2, &sKV[16][kk], STR, ulong2(0,0), true);
                simdgroup_load(k3, &sKV[24][kk], STR, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s0, qa, k0, s0);
                simdgroup_multiply_accumulate(s1, qa, k1, s1);
                simdgroup_multiply_accumulate(s2, qa, k2, s2);
                simdgroup_multiply_accumulate(s3, qa, k3, s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2

            // Phase 3: Load V into sKV CONCURRENT with 100% in-register 4-lane online softmax!
            qwen_hier_ld256_paged<KV_BITS>(sKV, slabs.v_slab[sidx], slabs.vs_slab[sidx], pg_s, tile_k, kr, ch, p.Hkv, hkv);

            bool interior = (kb + BK <= p.pos + t0);
            float v0 = s0.thread_elements()[0];
            float v1 = s0.thread_elements()[1];
            float v2 = s1.thread_elements()[0];
            float v3 = s1.thread_elements()[1];
            float v4 = s2.thread_elements()[0];
            float v5 = s2.thread_elements()[1];
            float v6 = s3.thread_elements()[0];
            float v7 = s3.thread_elements()[1];

            if (interior) {
                float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
                float p0 = finite_m ? exp2(v0 - mn) : 0.0f;
                float p1 = finite_m ? exp2(v1 - mn) : 0.0f;
                float p2 = finite_m ? exp2(v2 - mn) : 0.0f;
                float p3 = finite_m ? exp2(v3 - mn) : 0.0f;
                float p4 = finite_m ? exp2(v4 - mn) : 0.0f;
                float p5 = finite_m ? exp2(v5 - mn) : 0.0f;
                float p6 = finite_m ? exp2(v6 - mn) : 0.0f;
                float p7 = finite_m ? exp2(v7 - mn) : 0.0f;
                float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u  + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u  + fn]) = half2(p2, p3);
                *(threadgroup half2*)(&sP[my_r][16u + fn]) = half2(p4, p5);
                *(threadgroup half2*)(&sP[my_r][24u + fn]) = half2(p6, p7);
                if (fn == 0u) sA[my_r] = al;
            } else {
                uint gt = t0 + my_rt;
                bool tok_ok = (gt < p.M);
                uint lim = tok_ok ? min(tile_k, (p.pos + gt >= kb) ? (p.pos + gt - kb + 1u) : 0u) : 0u;
                bool ok0 = (0u  + fn < lim), ok1 = (1u  + fn < lim);
                bool ok2 = (8u  + fn < lim), ok3 = (9u  + fn < lim);
                bool ok4 = (16u + fn < lim), ok5 = (17u + fn < lim);
                bool ok6 = (24u + fn < lim), ok7 = (25u + fn < lim);
                if (!ok0) v0 = -INFINITY; if (!ok1) v1 = -INFINITY;
                if (!ok2) v2 = -INFINITY; if (!ok3) v3 = -INFINITY;
                if (!ok4) v4 = -INFINITY; if (!ok5) v5 = -INFINITY;
                if (!ok6) v6 = -INFINITY; if (!ok7) v7 = -INFINITY;
                float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
                float p0 = (ok0 && finite_m) ? exp2(v0 - mn) : 0.0f;
                float p1 = (ok1 && finite_m) ? exp2(v1 - mn) : 0.0f;
                float p2 = (ok2 && finite_m) ? exp2(v2 - mn) : 0.0f;
                float p3 = (ok3 && finite_m) ? exp2(v3 - mn) : 0.0f;
                float p4 = (ok4 && finite_m) ? exp2(v4 - mn) : 0.0f;
                float p5 = (ok5 && finite_m) ? exp2(v5 - mn) : 0.0f;
                float p6 = (ok6 && finite_m) ? exp2(v6 - mn) : 0.0f;
                float p7 = (ok7 && finite_m) ? exp2(v7 - mn) : 0.0f;
                float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u  + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u  + fn]) = half2(p2, p3);
                *(threadgroup half2*)(&sP[my_r][16u + fn]) = half2(p4, p5);
                *(threadgroup half2*)(&sP[my_r][24u + fn]) = half2(p6, p7);
                if (fn == 0u) sA[my_r] = al;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3

            // Phase 4: Exact FP32 rescale of O (skip when all 4 rows in SG have alpha == 1.0f; zero-guard a == 0.0f!) + PV
            uint rb = qh * 32u;
            float a0 = sA[rb+0u+fm], a1 = sA[rb+8u+fm], a2 = sA[rb+16u+fm], a3 = sA[rb+24u+fm];
            if (simd_any((a0 != 1.0f) || (a1 != 1.0f) || (a2 != 1.0f) || (a3 != 1.0f))) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    O0[j].thread_elements()[0] = (a0 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O0[j].thread_elements()[0]) * a0);
                    O0[j].thread_elements()[1] = (a0 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O0[j].thread_elements()[1]) * a0);
                    O1[j].thread_elements()[0] = (a1 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O1[j].thread_elements()[0]) * a1);
                    O1[j].thread_elements()[1] = (a1 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O1[j].thread_elements()[1]) * a1);
                    O2[j].thread_elements()[0] = (a2 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O2[j].thread_elements()[0]) * a2);
                    O2[j].thread_elements()[1] = (a2 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O2[j].thread_elements()[1]) * a2);
                    O3[j].thread_elements()[0] = (a3 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O3[j].thread_elements()[0]) * a3);
                    O3[j].thread_elements()[1] = (a3 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O3[j].thread_elements()[1]) * a3);
                }
            }
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 p0, p1, p2, p3;
                simdgroup_load(p0, &sP[rb + 0u][kk],  36);
                simdgroup_load(p1, &sP[rb + 8u][kk],  36);
                simdgroup_load(p2, &sP[rb + 16u][kk], 36);
                simdgroup_load(p3, &sP[rb + 24u][kk], 36);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    simdgroup_half8x8 vm; simdgroup_load(vm, &sKV[kk][dq * 64u + 8u * j], STR);
                    simdgroup_multiply_accumulate(O0[j], p0, vm, O0[j]);
                    simdgroup_multiply_accumulate(O1[j], p1, vm, O1[j]);
                    simdgroup_multiply_accumulate(O2[j], p2, vm, O2[j]);
                    simdgroup_multiply_accumulate(O3[j], p3, vm, O3[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #4
        }

        if (fn == 0u) {
            float mg = sMg[my_r], lg = sLg[my_r], mn = max(mg, m_r);
            float ag = (mg == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(mg - mn);
            float ac = (m_r == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m_r - mn);
            sMg[my_r] = mn;
            sLg[my_r] = fma(lg, ag, l_r * ac);
            sAg[my_r] = ag;
            sAc[my_r] = ac;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_last_chunk = (kb_c_end >= max_kv);
        uint rb = qh * 32u;
        uint hh = use_gqa2 ? (h0 + qh) : h0;
        uint tb = use_gqa2 ? t0 : (t0 + rb);
        qwen_hier_flush_qsub(O0, rb +  0u + fm, tb +  0u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O1, rb +  8u + fm, tb +  8u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O2, rb + 16u + fm, tb + 16u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O3, rb + 24u + fm, tb + 24u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        first_chunk = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen_gqa_prefill_flash_hier_paged_f16_f16(
    const device half*      q_h             [[buffer(0)]],
    const device float*     gate            [[buffer(1)]],
    constant KvSlabTableRO& slabs           [[buffer(2)]],
    const device uint*      phys_page_table [[buffer(3)]],
    device half*            out             [[buffer(4)]],
    device float*           of32            [[buffer(5)]],
    constant FullAttnParams& p              [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[32][264], sP[64][36];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier_paged_impl<16>(q_h, gate, slabs, phys_page_table, out, of32, p, tgid, tid, lane, sg,
                                               sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier_paged_q8_f16(
    const device half*      q_h             [[buffer(0)]],
    const device float*     gate            [[buffer(1)]],
    constant KvSlabTableRO& slabs           [[buffer(2)]],
    const device uint*      phys_page_table [[buffer(3)]],
    device half*            out             [[buffer(4)]],
    device float*           of32            [[buffer(5)]],
    constant FullAttnParams& p              [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[32][264], sP[64][36];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier_paged_impl<8>(q_h, gate, slabs, phys_page_table, out, of32, p, tgid, tid, lane, sg,
                                              sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier_paged_q4_f16(
    const device half*      q_h             [[buffer(0)]],
    const device float*     gate            [[buffer(1)]],
    constant KvSlabTableRO& slabs           [[buffer(2)]],
    const device uint*      phys_page_table [[buffer(3)]],
    device half*            out             [[buffer(4)]],
    device float*           of32            [[buffer(5)]],
    constant FullAttnParams& p              [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[32][264], sP[64][36];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier_paged_impl<4>(q_h, gate, slabs, phys_page_table, out, of32, p, tgid, tid, lane, sg,
                                              sKV, sP, sA, sMg, sLg, sAg, sAc);
}

// ----------------------------------------------------------------------------
// 12e. Paged Quest Bounds Builder (KV16 / KV8 / KV4)
//      Writes k_bounds indexed by logical page -> existing score_pages & select_topk work unchanged!
//      Grid: (Hkv, end_page - start_page, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
template<int KV_BITS>
inline void qwen_quest_build_bounds_paged_impl(
    constant KvSlabTableRO& slabs,
    const device uint*      phys_page_table,
    device half2*           k_bounds,
    constant QuestParams&   p,
    uint2 tgid, uint tid
) {
    uint hkv = tgid.x;
    uint pg  = p.start_page + tgid.y;
    if (hkv >= p.Hkv || pg >= p.end_page) return;

    uint d = tid; // 0..255
    uint kb = pg * 32u;
    uint k_lim = (p.kv_len > 0u) ? ((kb < p.kv_len) ? min(32u, p.kv_len - kb) : 0u) : 32u;
    if (k_lim == 0u) {
        k_bounds[((ulong)pg * p.Hkv + hkv) * 256ul + d] = half2(0.0h, 0.0h);
        return;
    }

    uint entry = phys_page_table[pg];
    uint sidx  = (entry >> 16) & 15u;
    uint pg_s  = entry & 0xFFFFu;
    const device uchar* kc  = slabs.k_slab[sidx];
    const device half2* ksb = slabs.ks_slab[sidx];

    float mn = INFINITY, mx = -INFINITY;
    ulong row_base = ((ulong)pg_s * p.Hkv + hkv) * 32ul;
    #pragma clang loop unroll_count(4)
    for (uint k = 0u; k < k_lim; k++) {
        ulong row = row_base + k;
        float v;
        if (KV_BITS == 16) {
            v = float(((const device half*)kc)[row * 256ul + d]);
        } else if (KV_BITS == 8) {
            float2 sb = float2(ksb[row * 4ul + (d >> 6)]);
            v = fma(float(kc[row * 256ul + d]), sb.x, sb.y);
        } else {
            float2 sb = float2(ksb[row * 4ul + (d >> 6)]);
            uint grp = d >> 6, off = d & 63u;
            uchar b = kc[row * 128ul + grp * 32u + (off & 31u)];
            uint qv = (off < 32u) ? (b & 0x0Fu) : (b >> 4u);
            v = fma(float(qv), sb.x, sb.y);
        }
        mn = min(mn, v);
        mx = max(mx, v);
    }
    k_bounds[((ulong)pg * p.Hkv + hkv) * 256ul + d] = half2(f32_to_f16_clamped(mn), f32_to_f16_clamped(mx));
}

kernel void qwen_quest_build_bounds_paged_f16(
    constant KvSlabTableRO& slabs [[buffer(0)]], const device uint* phys_page_table [[buffer(1)]],
    device half2* kb [[buffer(2)]], constant QuestParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { qwen_quest_build_bounds_paged_impl<16>(slabs, phys_page_table, kb, p, tgid, tid); }

kernel void qwen_quest_build_bounds_paged_q8(
    constant KvSlabTableRO& slabs [[buffer(0)]], const device uint* phys_page_table [[buffer(1)]],
    device half2* kb [[buffer(2)]], constant QuestParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { qwen_quest_build_bounds_paged_impl<8>(slabs, phys_page_table, kb, p, tgid, tid); }

kernel void qwen_quest_build_bounds_paged_q4(
    constant KvSlabTableRO& slabs [[buffer(0)]], const device uint* phys_page_table [[buffer(1)]],
    device half2* kb [[buffer(2)]], constant QuestParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { qwen_quest_build_bounds_paged_impl<4>(slabs, phys_page_table, kb, p, tgid, tid); }

// ----------------------------------------------------------------------------
// 12f. Bidirectional Paged <-> Flat Staging Transfer (for .micache Save/Load)
//      dir == 0: paged -> flat (save), dir == 1: flat -> paged (load)
//      Grid: (Hkv, num_tokens, 1), TG: (32, 1, 1) (any TG 32..256 works)
// ----------------------------------------------------------------------------
kernel void qwen_kv_paged_transfer(
    constant KvSlabTableRW&         slabs           [[buffer(0)]],
    const device uint*              phys_page_table [[buffer(1)]],
    device uchar*                   flat_k          [[buffer(2)]],
    device uchar*                   flat_v          [[buffer(3)]],
    device half2*                   flat_ksb        [[buffer(4)]],
    device half2*                   flat_vsb        [[buffer(5)]],
    constant KvPagedTransferParams& p               [[buffer(6)]],
    uint2 tgid                                      [[threadgroup_position_in_grid]],
    uint  tid                                       [[thread_index_in_threadgroup]],
    uint2 tg_size                                   [[threads_per_threadgroup]]
) {
    const uint hkv = tgid.x;
    const uint t   = tgid.y;
    if (hkv >= p.Hkv || t >= p.num_tokens) return;

    const uint log_tok = p.start_tok + t;
    const uint entry   = phys_page_table[log_tok >> 5];
    const uint sidx    = (entry >> 16) & 15u;
    const uint pg_s    = entry & 0xFFFFu;
    const uint tok_pg  = log_tok & 31u;

    const ulong p_row  = ((ulong)pg_s * p.Hkv + hkv) * 32ul + tok_pg;
    const ulong f_row  = (ulong)(p.flat_offset + t) * p.Hkv + hkv;

    const uint bytes_per_row = (p.kv_bits == 16u) ? (p.D * 2u)
                             : ((p.kv_bits == 8u) ? p.D : (p.D >> 1));
    const uint n_u4 = bytes_per_row >> 4;
    const uint tgs  = tg_size.x;
    device uint4* pk = (device uint4*)(slabs.k_slab[sidx] + p_row * bytes_per_row);
    device uint4* pv = (device uint4*)(slabs.v_slab[sidx] + p_row * bytes_per_row);
    device uint4* fk = (device uint4*)(flat_k + f_row * bytes_per_row);
    device uint4* fv = (device uint4*)(flat_v + f_row * bytes_per_row);

    if (p.dir == 0u) {
        for (uint i = tid; i < n_u4; i += tgs) {
            fk[i] = pk[i];
            fv[i] = pv[i];
        }
        if (p.kv_bits != 16u) {
            const uint n_sb = p.D >> 6;
            device half2* pks = slabs.ks_slab[sidx] + p_row * n_sb;
            device half2* pvs = slabs.vs_slab[sidx] + p_row * n_sb;
            device half2* fks = flat_ksb + f_row * n_sb;
            device half2* fvs = flat_vsb + f_row * n_sb;
            for (uint i = tid; i < n_sb; i += tgs) {
                fks[i] = pks[i];
                fvs[i] = pvs[i];
            }
        }
    } else {
        for (uint i = tid; i < n_u4; i += tgs) {
            pk[i] = fk[i];
            pv[i] = fv[i];
        }
        if (p.kv_bits != 16u) {
            const uint n_sb = p.D >> 6;
            device half2* pks = slabs.ks_slab[sidx] + p_row * n_sb;
            device half2* pvs = slabs.vs_slab[sidx] + p_row * n_sb;
            device half2* fks = flat_ksb + f_row * n_sb;
            device half2* fvs = flat_vsb + f_row * n_sb;
            for (uint i = tid; i < n_sb; i += tgs) {
                pks[i] = fks[i];
                pvs[i] = fvs[i];
            }
        }
    }
}

// ============================================================================
// 13. <=7-Slot Heavy-Light SRAM Tree-GDN (M <= 192),
//     Wide Tree Prework / Q+KV Prep / Paged Compaction (2-Sub-DAG Ready),
//     and Per-m_block8 Quest-4k Scoring & Top-K
// ============================================================================

enum HlDfsFlags : uint {
    HL_FLAG_LOAD_STACK = 1u << 0, // read s_stack[src_slot] pre-step
    HL_FLAG_SAVE_STACK = 1u << 1, // write s_stack[dst_slot] post-step
    HL_FLAG_LOAD_BND   = 1u << 2, // read boundary_io[bnd_slot] pre-step (SubDAG-B root)
    HL_FLAG_EXPORT_BND = 1u << 3, // write boundary_io[bnd_slot] post-step (SubDAG-A boundary parent)
    HL_FLAG_LOAD_BASE  = 1u << 4, // reload state_in pre-step (multi-root attached to pre-tree state)
    HL_FLAG_COMMIT_OUT = 1u << 5  // optional: write post-step BF16 state directly to state_out
};

// 8 bytes, naturally aligned (matches src/wide_dag.hpp HlDfsStep verbatim!)
struct HlDfsStep {
    ushort node_idx; // reads q/k/qkv_conv/g/beta at input_base + node_idx
    uchar  src_slot; // SRAM stack slot 0..6 (when HL_FLAG_LOAD_STACK)
    uchar  dst_slot; // SRAM stack slot 0..6 (when HL_FLAG_SAVE_STACK; dst_slot == src_slot safe!)
    uchar  flags;    // HlDfsFlags bitmask (0 = keep registers from previous step)
    uchar  bnd_slot; // boundary_io slot 0..7 (when HL_FLAG_LOAD_BND or HL_FLAG_EXPORT_BND)
    ushort out_idx;  // output row in y_out (supports SubDAG-local OR global y_out indexing!)
};

// 1,568 bytes (fits < 4 KiB setBytes: limit; matches src/wide_dag.hpp TreeGdnHlParams verbatim!)
struct TreeGdnHlParams {
    uint num_steps;
    uint input_base;
    uint max_slots;
    uint num_boundary;
    uint is_subdag_b;
    uint pad[3];
    HlDfsStep steps[192];
};

// 400 bytes (fits < 4 KiB setBytes: limit; matches src/wide_dag.hpp WideTreePreworkParams verbatim!)
struct WideTreePreworkParams {
    uint  start_node;
    uint  num_nodes;
    uint  total_nodes;
    uint  pad0;
    short parent[192]; // global parent[0..total_nodes-1] (-1 = conv_state_in)
};

// 400 bytes (fits < 4 KiB setBytes: limit; depth[192] matches WideDag::depth[192] uint16_t directly!)
struct WideTreeRoPEParams {
    uint   depth_base_pos; // base sequence position added to depth[node_start + t]
    uint   node_start;     // offset into depth[] (0 for full/SubDAG-A, mA for SubDAG-B)
    uint   pad0;
    uint   pad1;
    ushort depth[192];
};

// 416 bytes (fits < 4 KiB setBytes: limit; matches src/wide_dag.hpp WidePathReplayParams verbatim!)
struct WidePathReplayParams {
    uint   len;     // winning path length (<= 192)
    uint   pre_pos; // base logical KV position before tree nodes
    uint   Hkv;
    uint   D;
    uint   kv_bits; // 16, 8, or 4
    uint   pad0;
    uint   pad1;
    uint   pad2;
    ushort path[192];
};

// ----------------------------------------------------------------------------
// 13. Heavy-Light SRAM Tree-GDN — Exact BF16 Stack (ZERO quantization error!)
//      - hl_bf16    : 7 slots x 2 SGs (TG=(32,2,1)=64 thr)  -> 14,336 B <= 16 KiB (2 TGs/core!)
//      - hl_bf16_s4 : 4 slots x 4 SGs (TG=(32,4,1)=128 thr) -> 16,384 B <= 16 KiB (2 TGs/core!)
// ----------------------------------------------------------------------------
template<uint MAX_SLOTS, uint TG_THR>
inline void qwen_gdn_recurrence_tree_hl_bf16_impl(
    const device float*       q_in,
    const device float*       k_in,
    const device float*       qkv_conv,
    const device float*       g_in,
    const device float*       beta_in,
    const device ushort*      state_in,
    device float*             y_out,
    constant GdnRecParams&    p,
    constant TreeGdnHlParams& hp,
    device ushort*            boundary_io,
    device ushort*            state_out,
    uint3 gid,
    uint  tid,
    uint  lane,
    threadgroup ushort4 (&s_stack)[MAX_SLOTS][4][TG_THR]
) {
    uint dv0 = gid.y * 4u;
    uint hv  = gid.z;
    if (dv0 >= p.Dv || hv >= p.Hv) return;

    uint hk = hv / (p.Hv / p.Hk);
    uint v_offset = 2u * p.Hk * p.Dk + hv * p.Dv + dv0;
    uint base_k = lane * 4u;
    const bool k_ok = (base_k + 3u < p.Dk);

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    ulong state_stride = (ulong)p.Hv * p.Dv * p.Dk;

    float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
    if (hp.is_subdag_b == 0u && k_ok) {
        s0 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk)));
        s1 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk)));
        s2 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk)));
        s3 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk)));
    }

    const uint n_steps = min(hp.num_steps, 192u);
    for (uint i = 0u; i < n_steps; ++i) {
        HlDfsStep st = hp.steps[i];
        uint fl = uint(st.flags);

        if ((fl & HL_FLAG_LOAD_STACK) != 0u) {
            uint ld = min(uint(st.src_slot), MAX_SLOTS - 1u);
            s0 = bf16x4_to_f32x4(s_stack[ld][0][tid]);
            s1 = bf16x4_to_f32x4(s_stack[ld][1][tid]);
            s2 = bf16x4_to_f32x4(s_stack[ld][2][tid]);
            s3 = bf16x4_to_f32x4(s_stack[ld][3][tid]);
        } else if ((fl & HL_FLAG_LOAD_BND) != 0u) {
            if (k_ok) {
                ulong b_base = (ulong)st.bnd_slot * state_stride + st_base;
                s0 = bf16x4_to_f32x4(*((const device ushort4*)(boundary_io + b_base + 0u * p.Dk)));
                s1 = bf16x4_to_f32x4(*((const device ushort4*)(boundary_io + b_base + 1u * p.Dk)));
                s2 = bf16x4_to_f32x4(*((const device ushort4*)(boundary_io + b_base + 2u * p.Dk)));
                s3 = bf16x4_to_f32x4(*((const device ushort4*)(boundary_io + b_base + 3u * p.Dk)));
            }
        } else if ((fl & HL_FLAG_LOAD_BASE) != 0u) {
            if (k_ok) {
                s0 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk)));
                s1 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk)));
                s2 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk)));
                s3 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk)));
            }
        }

        uint in_row  = hp.input_base + uint(st.node_idx);
        uint out_row = uint(st.out_idx);
        float g    = g_in[(ulong)in_row * p.Hv + hv];
        float beta = beta_in[(ulong)in_row * p.Hv + hv];

        float4 kv = k_ok ? *((const device float4*)(k_in + ((ulong)in_row * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 qv = k_ok ? *((const device float4*)(q_in + ((ulong)in_row * p.Hk + hk) * p.Dk + base_k)) : float4(0.0f);
        float4 vv = *((const device float4*)(qkv_conv + (ulong)in_row * p.C + v_offset));

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;

        float d0 = simd_sum(dot(s0, kv));
        float d1 = simd_sum(dot(s1, kv));
        float d2 = simd_sum(dot(s2, kv));
        float d3 = simd_sum(dot(s3, kv));

        s0 = fma(kv, float4((vv.x - d0) * beta), s0);
        s1 = fma(kv, float4((vv.y - d1) * beta), s1);
        s2 = fma(kv, float4((vv.z - d2) * beta), s2);
        s3 = fma(kv, float4((vv.w - d3) * beta), s3);

        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv));
        float o3 = simd_sum(dot(s3, qv));

        if (lane == 0u) {
            *((device float4*)(y_out + ((ulong)out_row * p.Hv + hv) * p.Dv + dv0)) = float4(o0, o1, o2, o3);
        }

        if ((fl & HL_FLAG_SAVE_STACK) != 0u) {
            uint sv = min(uint(st.dst_slot), MAX_SLOTS - 1u);
            s_stack[sv][0][tid] = f32x4_to_bf16x4(s0);
            s_stack[sv][1][tid] = f32x4_to_bf16x4(s1);
            s_stack[sv][2][tid] = f32x4_to_bf16x4(s2);
            s_stack[sv][3][tid] = f32x4_to_bf16x4(s3);
        }
        if ((fl & HL_FLAG_EXPORT_BND) != 0u && k_ok) {
            ulong b_base = (ulong)st.bnd_slot * state_stride + st_base;
            *((device ushort4*)(boundary_io + b_base + 0u * p.Dk)) = f32x4_to_bf16x4(s0);
            *((device ushort4*)(boundary_io + b_base + 1u * p.Dk)) = f32x4_to_bf16x4(s1);
            *((device ushort4*)(boundary_io + b_base + 2u * p.Dk)) = f32x4_to_bf16x4(s2);
            *((device ushort4*)(boundary_io + b_base + 3u * p.Dk)) = f32x4_to_bf16x4(s3);
        }
        if ((fl & HL_FLAG_COMMIT_OUT) != 0u && k_ok) {
            uint sr_seed = qwen_sr_step_seed(g, beta, kv, vv);
            uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
            *((device ushort4*)(state_out + st_base + 0u * p.Dk)) = f32x4_to_bf16x4_sr(s0, row_seed ^ 0u);
            *((device ushort4*)(state_out + st_base + 1u * p.Dk)) = f32x4_to_bf16x4_sr(s1, row_seed ^ 1u);
            *((device ushort4*)(state_out + st_base + 2u * p.Dk)) = f32x4_to_bf16x4_sr(s2, row_seed ^ 2u);
            *((device ushort4*)(state_out + st_base + 3u * p.Dk)) = f32x4_to_bf16x4_sr(s3, row_seed ^ 3u);
        }
    }
}

kernel void qwen_gdn_recurrence_tree_hl_bf16(
    const device float*       q_in        [[buffer(0)]],
    const device float*       k_in        [[buffer(1)]],
    const device float*       qkv_conv    [[buffer(2)]],
    const device float*       g_in        [[buffer(3)]],
    const device float*       beta_in     [[buffer(4)]],
    const device ushort*      state_in    [[buffer(5)]],
    device float*             y_out       [[buffer(6)]],
    constant GdnRecParams&    p           [[buffer(7)]],
    constant TreeGdnHlParams& hp          [[buffer(8)]],
    device ushort*            boundary_io [[buffer(9)]],
    device ushort*            state_out   [[buffer(10)]],
    uint3 gid                             [[thread_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    // 7 * 4 * 64 * 8 = 14,336 B <= 16,384 B (TG = (32, 2, 1) -> 2 TGs/core, EXACT BF16!)
    threadgroup ushort4 s_stack[7][4][64];
    qwen_gdn_recurrence_tree_hl_bf16_impl<7u, 64u>(
        q_in, k_in, qkv_conv, g_in, beta_in, state_in, y_out, p, hp, boundary_io, state_out, gid, tid, lane, s_stack);
}

kernel void qwen_gdn_recurrence_tree_hl_bf16_s4(
    const device float*       q_in        [[buffer(0)]],
    const device float*       k_in        [[buffer(1)]],
    const device float*       qkv_conv    [[buffer(2)]],
    const device float*       g_in        [[buffer(3)]],
    const device float*       beta_in     [[buffer(4)]],
    const device ushort*      state_in    [[buffer(5)]],
    device float*             y_out       [[buffer(6)]],
    constant GdnRecParams&    p           [[buffer(7)]],
    constant TreeGdnHlParams& hp          [[buffer(8)]],
    device ushort*            boundary_io [[buffer(9)]],
    device ushort*            state_out   [[buffer(10)]],
    uint3 gid                             [[thread_position_in_grid]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    // 4 * 4 * 128 * 8 = 16,384 B <= 16,384 B (TG = (32, 4, 1) -> 2 TGs/core = 256 thr/core, EXACT BF16!)
    threadgroup ushort4 s_stack[4][4][128];
    qwen_gdn_recurrence_tree_hl_bf16_impl<4u, 128u>(
        q_in, k_in, qkv_conv, g_in, beta_in, state_in, y_out, p, hp, boundary_io, state_out, gid, tid, lane, s_stack);
}

// ----------------------------------------------------------------------------
// 13c. Wide Tree GDN Prework (M <= 192, BT=8 parallel over nodes, 2-Sub-DAG ready!)
//      Grid: (2*Hk + Hv, ceil_div(wp.num_nodes, 8), 1), TG: (128, 1, 1)
//      Buffers 0..13 identical to qwen_gdn_prework_tree + WideTreePreworkParams at buffer(14)!
// ----------------------------------------------------------------------------
kernel void qwen_gdn_prework_tree_wide(
    const device float*             qkv_in         [[buffer(0)]],
    const device ushort*            conv_w         [[buffer(1)]],
    const device float*             conv_state_in  [[buffer(2)]],
    device float*                   conv_state_out [[buffer(3)]],
    device float*                   qkv_conv_out   [[buffer(4)]],
    device float*                   q_out          [[buffer(5)]],
    device float*                   k_out          [[buffer(6)]],
    const device float*             a_in           [[buffer(7)]],
    const device float*             b_in           [[buffer(8)]],
    const device ushort*            A_log          [[buffer(9)]],
    const device ushort*            dt_bias        [[buffer(10)]],
    device float*                   g_out          [[buffer(11)]],
    device float*                   beta_out       [[buffer(12)]],
    constant GdnPrepParams&         p              [[buffer(13)]],
    constant WideTreePreworkParams& wp             [[buffer(14)]],
    uint2 tgid                                     [[threadgroup_position_in_grid]],
    uint  tid                                      [[thread_index_in_threadgroup]],
    uint  lane                                     [[thread_index_in_simdgroup]],
    uint  sg                                       [[simdgroup_index_in_threadgroup]]
) {
    (void)conv_state_out;
    const uint t_begin = wp.start_node + tgid.y * 8u;
    const uint t_end   = min(min(wp.start_node + wp.num_nodes, 192u), t_begin + 8u);
    if (t_begin >= t_end) return;

    const uint key_dim = p.Hk * p.Dk;
    const uint Dv = (p.Hv > 0u && p.C > 2u * key_dim) ? ((p.C - 2u * key_dim) / p.Hv) : p.Dk;
    if (tgid.x < 2u * p.Hk) {
        bool is_k = (tgid.x >= p.Hk);
        uint hk = is_k ? (tgid.x - p.Hk) : tgid.x;
        const bool active = (tid < p.Dk);
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0  = active ? bf16_to_f32(conv_w[c * 4u + 0u]) : 0.0f;
        float w1  = active ? bf16_to_f32(conv_w[c * 4u + 1u]) : 0.0f;
        float w2  = active ? bf16_to_f32(conv_w[c * 4u + 2u]) : 0.0f;
        float w3  = active ? bf16_to_f32(conv_w[c * 4u + 3u]) : 0.0f;
        float cs0 = active ? conv_state_in[0u * p.C + c] : 0.0f;
        float cs1 = active ? conv_state_in[1u * p.C + c] : 0.0f;
        float cs2 = active ? conv_state_in[2u * p.C + c] : 0.0f;

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = t_begin; t < t_end; ++t) {
            int p1 = int(wp.parent[t]);
            int p2 = (p1 >= 0 && p1 < 192) ? int(wp.parent[p1]) : (p1 - 1);
            int p3 = (p2 >= 0 && p2 < 192) ? int(wp.parent[p2]) : (p2 - 1);
            float sv = 0.0f;
            if (active) {
                float x3 = (p3 >= 0) ? qkv_in[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
                float x2 = (p2 >= 0) ? qkv_in[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
                float x1 = (p1 >= 0) ? qkv_in[(ulong)p1 * p.C + c] : cs2;
                float x0 = qkv_in[(ulong)t * p.C + c];
                sv = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
            }

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            if (active) out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    uint hv = tgid.x - 2u * p.Hk;
    if (hv >= p.Hv || tid >= Dv) return;

    uint c = 2u * key_dim + hv * Dv + tid;
    float w0  = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1  = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2  = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3  = bf16_to_f32(conv_w[c * 4u + 3u]);
    float cs0 = conv_state_in[0u * p.C + c];
    float cs1 = conv_state_in[1u * p.C + c];
    float cs2 = conv_state_in[2u * p.C + c];

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }

    for (uint t = t_begin; t < t_end; ++t) {
        int p1 = int(wp.parent[t]);
        int p2 = (p1 >= 0 && p1 < 192) ? int(wp.parent[p1]) : (p1 - 1);
        int p3 = (p2 >= 0 && p2 < 192) ? int(wp.parent[p2]) : (p2 - 1);
        float x3 = (p3 >= 0) ? qkv_in[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
        float x2 = (p2 >= 0) ? qkv_in[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
        float x1 = (p1 >= 0) ? qkv_in[(ulong)p1 * p.C + c] : cs2;
        float x0 = qkv_in[(ulong)t * p.C + c];
        qkv_conv_out[(ulong)t * p.C + c] = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));
        if (tid == 0u) {
            ulong gi = (ulong)t * p.Hv + hv;
            g_out[gi]    = exp(neg_ea * softplus_f32(a_in[gi] + dtb));
            beta_out[gi] = sigmoid_f32(b_in[gi]);
        }
    }
}

// Wide winning-path GDN replay prework (len <= 192, updates conv_state_out + outputs linear k/v/g/beta!)
// Buffers 0..14 drop-in mirror of qwen_gdn_prework_replay_path using WidePathReplayParams (416 B)!
// Grid: (2*Hk + Hv, 1, 1), TG: (128, 1, 1)
kernel void qwen_gdn_prework_replay_wide(
    const device float*            qkv_in         [[buffer(0)]],
    const device ushort*           conv_w         [[buffer(1)]],
    const device float*            conv_state_in  [[buffer(2)]],
    device float*                  conv_state_out [[buffer(3)]],
    device float*                  qkv_conv_out   [[buffer(4)]],
    device float*                  q_out          [[buffer(5)]],
    device float*                  k_out          [[buffer(6)]],
    const device float*            a_in           [[buffer(7)]],
    const device float*            b_in           [[buffer(8)]],
    const device ushort*           A_log          [[buffer(9)]],
    const device ushort*           dt_bias        [[buffer(10)]],
    device float*                  g_out          [[buffer(11)]],
    device float*                  beta_out       [[buffer(12)]],
    constant GdnPrepParams&        p              [[buffer(13)]],
    constant WidePathReplayParams& pr             [[buffer(14)]],
    uint tgid                                     [[threadgroup_position_in_grid]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]],
    uint sg                                       [[simdgroup_index_in_threadgroup]]
) {
    const uint M_len = (pr.len > 0u) ? min(pr.len, 192u) : min(p.M, 192u);
    const uint key_dim = p.Hk * p.Dk;
    const uint Dv = (p.Hv > 0u && p.C > 2u * key_dim) ? ((p.C - 2u * key_dim) / p.Hv) : p.Dk;
    const bool skip_q    = ((pr.pad0 & GDN_REPLAY_FLAG_SKIP_Q_OUT) != 0u);
    const bool conv_only = ((pr.pad0 & GDN_REPLAY_FLAG_CONV_STATE_ONLY) != 0u);
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        const bool active = (tid < p.Dk);
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float s0 = active ? conv_state_in[0u * p.C + c] : 0.0f;
        float s1 = active ? conv_state_in[1u * p.C + c] : 0.0f;
        float s2 = active ? conv_state_in[2u * p.C + c] : 0.0f;

        if (conv_only || (!is_k && skip_q)) {
            if (active) {
                if (M_len >= 3u) {
                    s0 = qkv_in[(ulong)uint(pr.path[M_len - 3u]) * p.C + c];
                    s1 = qkv_in[(ulong)uint(pr.path[M_len - 2u]) * p.C + c];
                    s2 = qkv_in[(ulong)uint(pr.path[M_len - 1u]) * p.C + c];
                } else if (M_len == 2u) {
                    s0 = s2;
                    s1 = qkv_in[(ulong)uint(pr.path[0u]) * p.C + c];
                    s2 = qkv_in[(ulong)uint(pr.path[1u]) * p.C + c];
                } else if (M_len == 1u) {
                    s0 = s1;
                    s1 = s2;
                    s2 = qkv_in[(ulong)uint(pr.path[0u]) * p.C + c];
                }
                conv_state_out[0u * p.C + c] = s0;
                conv_state_out[1u * p.C + c] = s1;
                conv_state_out[2u * p.C + c] = s2;
            }
            return;
        }

        float w0 = active ? bf16_to_f32(conv_w[c * 4u + 0u]) : 0.0f;
        float w1 = active ? bf16_to_f32(conv_w[c * 4u + 1u]) : 0.0f;
        float w2 = active ? bf16_to_f32(conv_w[c * 4u + 2u]) : 0.0f;
        float w3 = active ? bf16_to_f32(conv_w[c * 4u + 3u]) : 0.0f;

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = 0u; t < M_len; ++t) {
            uint src_t = uint(pr.path[t]);
            float sv = 0.0f;
            if (active) {
                float x = qkv_in[(ulong)src_t * p.C + c];
                sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                s0 = s1; s1 = s2; s2 = x;
            }

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            if (active) out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            conv_state_out[0u * p.C + c] = s0;
            conv_state_out[1u * p.C + c] = s1;
            conv_state_out[2u * p.C + c] = s2;
        }
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv || tid >= Dv) return;

    uint c = 2u * key_dim + hv * Dv + tid;
    float s0 = conv_state_in[0u * p.C + c];
    float s1 = conv_state_in[1u * p.C + c];
    float s2 = conv_state_in[2u * p.C + c];
    if (conv_only) {
        if (M_len >= 3u) {
            s0 = qkv_in[(ulong)uint(pr.path[M_len - 3u]) * p.C + c];
            s1 = qkv_in[(ulong)uint(pr.path[M_len - 2u]) * p.C + c];
            s2 = qkv_in[(ulong)uint(pr.path[M_len - 1u]) * p.C + c];
        } else if (M_len == 2u) {
            s0 = s2;
            s1 = qkv_in[(ulong)uint(pr.path[0u]) * p.C + c];
            s2 = qkv_in[(ulong)uint(pr.path[1u]) * p.C + c];
        } else if (M_len == 1u) {
            s0 = s1;
            s1 = s2;
            s2 = qkv_in[(ulong)uint(pr.path[0u]) * p.C + c];
        }
        conv_state_out[0u * p.C + c] = s0;
        conv_state_out[1u * p.C + c] = s1;
        conv_state_out[2u * p.C + c] = s2;
        return;
    }
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);

    float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) {
        neg_ea = -exp(bf16_to_f32(A_log[hv]));
        dtb    = bf16_to_f32(dt_bias[hv]);
    }

    for (uint t = 0u; t < M_len; ++t) {
        uint src_t = uint(pr.path[t]);
        float x = qkv_in[(ulong)src_t * p.C + c];
        qkv_conv_out[(ulong)t * p.C + c] = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
        s0 = s1; s1 = s2; s2 = x;
        if (tid == 0u) {
            ulong sgi = (ulong)src_t * p.Hv + hv;
            ulong dgi = (ulong)t * p.Hv + hv;
            g_out[dgi]    = exp(neg_ea * softplus_f32(a_in[sgi] + dtb));
            beta_out[dgi] = sigmoid_f32(b_in[sgi]);
        }
    }

    conv_state_out[0u * p.C + c] = s0;
    conv_state_out[1u * p.C + c] = s1;
    conv_state_out[2u * p.C + c] = s2;
}

// ----------------------------------------------------------------------------
// 13d. Wide Tree Full-Attention Q/KV Prep & Paged Compaction (M <= 192, 2-Sub-DAG ready)
// ----------------------------------------------------------------------------
kernel void qwen_full_attn_q_prep_tree_wide(
    const device float*          q_proj   [[buffer(0)]],
    const device ushort*         q_norm   [[buffer(1)]],
    device float*                q_out    [[buffer(2)]],
    device float*                gate_out [[buffer(3)]],
    constant FullAttnParams&     p        [[buffer(4)]],
    constant WideTreeRoPEParams& rp       [[buffer(5)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.M || (rp.node_start + t) >= 192u) return;

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* qdst = q_out + ((ulong)t * p.Hq + h) * p.D;
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? src[idx] : 0.0f;
        v[i] = x;
        sq = fma(x, x, sq);
        if (idx < p.D) gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    int rope_pos = int(rp.depth_base_pos + uint(rp.depth[rp.node_start + t])) + p.rope_offset;
    qwen_apply_rope_regs(v, p.D, p.rotary_dim, p.rope_theta, rope_pos, nullptr, false, lane);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) qdst[idx] = v[i];
    }
}

template<int KV_BITS>
inline void qwen_full_attn_kv_prep_paged_tree_wide_impl(
    const device float*          k_proj,
    const device float*          v_proj,
    const device ushort*         k_norm,
    constant KvSlabTableRW&      slabs,
    const device uint*           phys_page_table,
    constant FullAttnParams&     p,
    constant WideTreeRoPEParams& rp,
    uint2 tgid,
    uint  lane
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hkv || t >= p.M || (rp.node_start + t) >= 192u) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;

    uint log_tok = p.pos + t;
    uint entry   = phys_page_table[log_tok >> 5];
    uint sidx    = (entry >> 16) & 15u;
    uint pg_s    = entry & 0xFFFFu;
    uint tok_pg  = log_tok & 31u;
    ulong row    = ((ulong)pg_s * p.Hkv + h) * 32ul + tok_pg;

    const uint n_vec = min((p.D + 31u) >> 5, 8u);
    float kv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        float x = (idx < p.D) ? ksrc[idx] : 0.0f;
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = (idx < p.D) ? vsrc[idx] : 0.0f;
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < n_vec; i++) {
        uint idx = i * 32u + lane;
        if (idx < p.D) kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    int rope_pos = int(rp.depth_base_pos + uint(rp.depth[rp.node_start + t])) + p.rope_offset;
    qwen_apply_rope_regs(kv, p.D, p.rotary_dim, p.rope_theta, rope_pos, nullptr, false, lane);

    if (KV_BITS == 16) {
        device half* kdst = (device half*)(slabs.k_slab[sidx] + row * ((ulong)p.D * 2ul));
        device half* vdst = (device half*)(slabs.v_slab[sidx] + row * ((ulong)p.D * 2ul));
        for (uint i = 0; i < n_vec; i++) {
            uint idx = i * 32u + lane;
            if (idx < p.D) {
                kdst[idx] = f32_to_f16_clamped(kv[i]);
                vdst[idx] = f32_to_f16_clamped(vv[i]);
            }
        }
    } else {
        const ulong bytes_per_head = (KV_BITS == 8) ? (ulong)p.D : (ulong)(p.D >> 1);
        const ulong n_sb = (ulong)(p.D >> 6);
        const uint  n_grp = min(p.D >> 6, 4u);
        constexpr float QMAX = (KV_BITS == 8) ? 255.0f : 15.0f;
        device uchar* kdst = slabs.k_slab[sidx] + row * bytes_per_head;
        device uchar* vdst = slabs.v_slab[sidx] + row * bytes_per_head;
        device half2* ksbd = slabs.ks_slab[sidx] + row * n_sb;
        device half2* vsbd = slabs.vs_slab[sidx] + row * n_sb;

        for (uint g = 0; g < n_grp; g++) {
            float ka = clamp_f16(kv[2u * g]), kb = clamp_f16(kv[2u * g + 1u]);
            float kmn = simd_min(min(ka, kb)), kmx = simd_max(max(ka, kb));
            half kmn_h = f32_to_f16_clamped(kmn);
            float kmn_q = float(kmn_h);
            float krng = max(0.0f, kmx - kmn_q);
            half fs_kh = f32_to_f16_clamped((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
            float fs_kq = float(fs_kh);
            float inv_k = (fs_kq > 0.0f && qwen_is_finite_f32(fs_kq)) ? (1.0f / fs_kq) : 0.0f;
            if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
            uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
            uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
            if (KV_BITS == 8) {
                kdst[(2u * g) * 32u + lane]      = uchar(qk0);
                kdst[(2u * g + 1u) * 32u + lane] = uchar(qk1);
            } else {
                kdst[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
            }

            float va = clamp_f16(vv[2u * g]), vb = clamp_f16(vv[2u * g + 1u]);
            float vmn = simd_min(min(va, vb)), vmx = simd_max(max(va, vb));
            half vmn_h = f32_to_f16_clamped(vmn);
            float vmn_q = float(vmn_h);
            float vrng = max(0.0f, vmx - vmn_q);
            half fs_vh = f32_to_f16_clamped((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
            float fs_vq = float(fs_vh);
            float inv_v = (fs_vq > 0.0f && qwen_is_finite_f32(fs_vq)) ? (1.0f / fs_vq) : 0.0f;
            if (lane == 0u) vsbd[g] = half2(fs_vh, vmn_h);
            uint qv0 = uint(clamp(rint((va - vmn_q) * inv_v), 0.0f, QMAX));
            uint qv1 = uint(clamp(rint((vb - vmn_q) * inv_v), 0.0f, QMAX));
            if (KV_BITS == 8) {
                vdst[(2u * g) * 32u + lane]      = uchar(qv0);
                vdst[(2u * g + 1u) * 32u + lane] = uchar(qv1);
            } else {
                vdst[g * 32u + lane] = uchar(qv0 | (qv1 << 4u));
            }
        }
    }
}

kernel void qwen_full_attn_kv_prep_paged_f16_tree_wide(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    constant WideTreeRoPEParams& rp [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) { qwen_full_attn_kv_prep_paged_tree_wide_impl<16>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, rp, tgid, lane); }

kernel void qwen_full_attn_kv_prep_paged_q8_tree_wide(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    constant WideTreeRoPEParams& rp [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) { qwen_full_attn_kv_prep_paged_tree_wide_impl<8>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, rp, tgid, lane); }

kernel void qwen_full_attn_kv_prep_paged_q4_tree_wide(
    const device float* k_proj [[buffer(0)]], const device float* v_proj [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], constant KvSlabTableRW& slabs [[buffer(3)]],
    const device uint* phys_page_table [[buffer(4)]], constant FullAttnParams& p [[buffer(5)]],
    constant WideTreeRoPEParams& rp [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) { qwen_full_attn_kv_prep_paged_tree_wide_impl<4>(k_proj, v_proj, k_norm, slabs, phys_page_table, p, rp, tgid, lane); }

// Wide paged tree winning-path KV compaction (len <= 192, cross-page/slab safe; path[j] >= j strictly increasing)
// Drop-in 3-buffer mirror of qwen_kv_compact_paged using WidePathReplayParams (416 B)!
// Grid: (Hkv, 1, 1), TG: (32, 1, 1)
kernel void qwen_kv_compact_paged_wide(
    constant KvSlabTableRW&        slabs           [[buffer(0)]],
    const device uint*             phys_page_table [[buffer(1)]],
    constant WidePathReplayParams& pr              [[buffer(2)]],
    uint hkv                                       [[threadgroup_position_in_grid]],
    uint tid                                       [[thread_index_in_threadgroup]],
    uint tg_size                                   [[threads_per_threadgroup]]
) {
    if (hkv >= pr.Hkv) return;
    const uint bytes_per_row = (pr.kv_bits == 16u) ? (pr.D * 2u)
                             : ((pr.kv_bits == 8u) ? pr.D : (pr.D >> 1));
    const uint n_u4 = bytes_per_row >> 4;
    const uint n_sb = pr.D >> 6;

    const uint n_len = min(pr.len, 192u);
    for (uint j = 0u; j < n_len; ++j) {
        const uint src = uint(pr.path[j]);
        if (src == j) continue;
        const uint d_tok   = pr.pre_pos + j;
        const uint s_tok   = pr.pre_pos + src;
        const uint d_entry = phys_page_table[d_tok >> 5];
        const uint s_entry = phys_page_table[s_tok >> 5];
        const uint d_sidx  = (d_entry >> 16) & 15u;
        const uint s_sidx  = (s_entry >> 16) & 15u;
        const ulong d_row  = ((ulong)(d_entry & 0xFFFFu) * pr.Hkv + hkv) * 32ul + (d_tok & 31u);
        const ulong s_row  = ((ulong)(s_entry & 0xFFFFu) * pr.Hkv + hkv) * 32ul + (s_tok & 31u);

        const device uint4* sk = (const device uint4*)(slabs.k_slab[s_sidx] + s_row * bytes_per_row);
        const device uint4* sv = (const device uint4*)(slabs.v_slab[s_sidx] + s_row * bytes_per_row);
        device uint4*       dk = (device uint4*)(slabs.k_slab[d_sidx] + d_row * bytes_per_row);
        device uint4*       dv = (device uint4*)(slabs.v_slab[d_sidx] + d_row * bytes_per_row);
        for (uint i = tid; i < n_u4; i += tg_size) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        if (pr.kv_bits != 16u) {
            const device half2* sks = slabs.ks_slab[s_sidx] + s_row * n_sb;
            const device half2* svs = slabs.vs_slab[s_sidx] + s_row * n_sb;
            device half2*       dks = slabs.ks_slab[d_sidx] + d_row * n_sb;
            device half2*       dvs = slabs.vs_slab[d_sidx] + d_row * n_sb;
            for (uint i = tid; i < n_sb; i += tg_size) {
                dks[i] = sks[i];
                dvs[i] = svs[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 13e. Per-m_block8 Quest-4k Paged Scoring & Top-K (Eliminates RoPE Smearing for M=64..192!)
//      Each 8-token query block qb = 0 .. ceil_div(M,8)-1 gets its own tight [sQlo, sQhi]
//      and independent active_pages[slot][0..cnt-1], where slot = qb * Hkv + hkv!
//      Consumed directly by mometal_unified_attn_p1 with use_page_table==3 | UATTN_FLAG_QUEST_PER_QBLOCK.
// ----------------------------------------------------------------------------
kernel void qwen_quest_score_pages_mblock8(
    const device float*   q_in        [[buffer(0)]], // [M, Hq, 256]
    const device half2*   k_bounds    [[buffer(1)]], // [max_pages, Hkv, 256]
    device float*         page_scores [[buffer(2)]], // [num_qblocks * Hkv * 7, score_stride]
    constant QuestParams& p           [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],     // (Hkv, 16, ceil_div(num_qb, 4)) or (Hkv, 16, num_qb)
    uint3 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint hkv = tgid.x;
    const uint num_qb = (p.M + 7u) >> 3;
    const uint nz = max(1u, n_tg.z);
    const uint qb_stride = (num_qb + nz - 1u) / nz;
    const uint qb_begin  = tgid.z * qb_stride;
    const uint qb_end    = min(num_qb, qb_begin + qb_stride);
    if (p.Hkv == 0u || hkv >= p.Hkv || qb_begin >= qb_end) return;

    const uint real_gqa = p.Hq / p.Hkv;
    const uint gqa = min(6u, real_gqa);
    const uint n_mid = (p.recent_start_page > p.sink_pages) ? (p.recent_start_page - p.sink_pages) : 0u;
    const uint y_stride = max(1u, n_tg.y) * 8u;

    // Tile up to 2 query blocks per TG in SRAM (12 KiB <= 16 KiB -> 2 TGs/core!) so k_bounds is loaded ONCE per 2 qblocks
    threadgroup half2 sQ[2][6][256];

    for (uint qb0 = qb_begin; qb0 < qb_end; qb0 += 2u) {
        const uint n_lq = min(2u, qb_end - qb0);
        for (uint lq = 0u; lq < n_lq; ++lq) {
            const uint t_start = (qb0 + lq) * 8u;
            const uint t_end   = min(p.M, t_start + 8u);
            for (uint hl = 0u; hl < gqa; ++hl) {
                float lo = (t_start < t_end) ? INFINITY : 0.0f;
                float hi = (t_start < t_end) ? -INFINITY : 0.0f;
                for (uint t = t_start; t < t_end; ++t) {
                    float qv = q_in[((ulong)t * p.Hq + (hkv * real_gqa + hl)) * 256ul + tid];
                    lo = min(lo, qv);
                    hi = max(hi, qv);
                }
                sQ[lq][hl][tid] = half2(f32_to_f16_clamped(lo), f32_to_f16_clamped(hi));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tgid.y * 8u + sg; idx < n_mid; idx += y_stride) {
            const uint pg = p.sink_pages + idx;
            const device uint4* kb_u4 = (const device uint4*)(k_bounds + ((ulong)pg * p.Hkv + hkv) * 256ul + lane * 8u);
            const uint4 u0 = kb_u4[0];
            const uint4 u1 = kb_u4[1];
            const half2 b0 = as_type<half2>(u0.x), b1 = as_type<half2>(u0.y);
            const half2 b2 = as_type<half2>(u0.z), b3 = as_type<half2>(u0.w);
            const half2 b4 = as_type<half2>(u1.x), b5 = as_type<half2>(u1.y);
            const half2 b6 = as_type<half2>(u1.z), b7 = as_type<half2>(u1.w);
            const float4 kmn0 = float4(b0.x, b1.x, b2.x, b3.x);
            const float4 kmx0 = float4(b0.y, b1.y, b2.y, b3.y);
            const float4 kmn1 = float4(b4.x, b5.x, b6.x, b7.x);
            const float4 kmx1 = float4(b4.y, b5.y, b6.y, b7.y);

            for (uint lq = 0u; lq < n_lq; ++lq) {
                const uint slot = (qb0 + lq) * p.Hkv + hkv;
                for (uint hl = 0u; hl < gqa; ++hl) {
                    const threadgroup uint4* qp = (const threadgroup uint4*)(&sQ[lq][hl][lane * 8u]);
                    const uint4 q0 = qp[0], q1 = qp[1];
                    const half2 qa0 = as_type<half2>(q0.x), qa1 = as_type<half2>(q0.y);
                    const half2 qa2 = as_type<half2>(q0.z), qa3 = as_type<half2>(q0.w);
                    const half2 qa4 = as_type<half2>(q1.x), qa5 = as_type<half2>(q1.y);
                    const half2 qa6 = as_type<half2>(q1.z), qa7 = as_type<half2>(q1.w);
                    const float4 ql0 = float4(qa0.x, qa1.x, qa2.x, qa3.x);
                    const float4 qh0 = float4(qa0.y, qa1.y, qa2.y, qa3.y);
                    const float4 ql1 = float4(qa4.x, qa5.x, qa6.x, qa7.x);
                    const float4 qh1 = float4(qa4.y, qa5.y, qa6.y, qa7.y);
                    const float4 m0  = max(max(qh0 * kmx0, qh0 * kmn0), max(ql0 * kmx0, ql0 * kmn0));
                    const float4 m1  = max(max(qh1 * kmx1, qh1 * kmn1), max(ql1 * kmx1, ql1 * kmn1));
                    const float4 sum4 = m0 + m1;
                    const float acc = (sum4.x + sum4.y) + (sum4.z + sum4.w);
                    const float s_hl = simd_sum(acc);
                    if (lane == 0u && pg < p.score_stride) {
                        page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg] = s_hl;
                    }
                }
            }
        }
        if (qb0 + 2u < qb_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen_quest_select_topk_mblock8(
    device float*         page_scores   [[buffer(0)]], // [num_qblocks * Hkv * 7, score_stride]
    device uint*          active_pages  [[buffer(1)]], // [num_qblocks * Hkv, max_active_pages]
    device uint*          active_counts [[buffer(2)]], // [num_qblocks * Hkv]
    constant QuestParams& p             [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],       // (Hkv, num_qblocks)
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint qb  = tgid.y;
    if (p.Hkv == 0u || hkv >= p.Hkv || qb * 8u >= p.M) return;
    const uint slot = qb * p.Hkv + hkv;
    threadgroup float       sMaxH[6];
    threadgroup float       sRedF[6][8];
    threadgroup uint        sRedU[8];
    threadgroup uint        sCut[3];
    threadgroup atomic_uint sBits[256];
    threadgroup atomic_uint sTaken;
    qwen_quest_select_topk_radix_impl(page_scores, active_pages, active_counts, p, slot, tid, lane, sg,
                                      sMaxH, sRedF, sRedU, sCut, sBits, sTaken);
}

// ============================================================================
// 14. Wave 1A High-Throughput Numerical Linear Algebra & Fusion Kernels
//     14a. Chunkwise Extended-WY + Recursive Block-Triangular UT GDN Prefill (BT=64)
//     14b. Tree-WY / DAG-WY Speculative GDN Verify (M<=8 & WideDag M<=64) + Rank-L Commit
//     14c. 16 KiB Q-Register-Pinned Prefill FlashAttention (Hier16, 2 TGs/core)
//     14d. Fused ANE Conv4D Direct MTLBuffer Vectorized Kernels (zero texture2d!)
// ============================================================================

// ----------------------------------------------------------------------------
// 14a. Chunkwise Extended-WY + Recursive Block-Triangular UT GDN Prefill (BT=64)
//      - Stage 1 (qwen_gdn_wy_chunk_factor): Grid=(Hk, ceil_div(M,64), 1), TG=(128,1,1), 15,360 B <= 16 KiB
//          * 3:1 Hv/Hk Gram-matrix sharing (GK = K*K^T and GQK = Q*K^T kept in FP32 SG registers!)
//          * Exact epoch-aware log-decay prefix scan (handles g==0 resets without NaN or precision loss)
//          * Unconditionally stable FP32 Recursive Block-Triangular UT Inversion (4x16 -> 2x32 -> 64)
//            with ||T||_1 bounded even for adversarial beta=1.9, colinear keys k_t == k_0!
//      - Stage 2 (qwen_gdn_wy_chunk_recurrence): Grid=(ceil_div(Dv,32), Hv, 1), TG=(128,1,1), 9,744 B <= 16 KiB
//          * S_c stays in FP32 SG registers across all chunks (0 inter-chunk DRAM round-trips!)
//          * Block-scaled FP16->FP32 MMA (zero underflow/overflow) + exact Wave-0 BF16 SR final commit!
// ----------------------------------------------------------------------------

struct GdnWyParams {
    uint M;          // total tokens
    uint Hk;         // key/query heads (16)
    uint Hv;         // value heads (48)
    uint Dk;         // key dim (128, supports <= 128)
    uint Dv;         // value dim (128)
    uint num_chunks; // ceil_div(M, 64)
    uint sr_salt;    // step/layer salt for unbiased BF16 SR final commit
    uint flags;      // reserved (0)
};

// Multiply 8 rows (row_off = 0 or 8) of 16x16 A by 16x16 B -> 8x16 C (all FP32, stride 16)
__attribute__((always_inline)) inline void qwen_wy_mm8x16_f32(
    const threadgroup float* A,
    const threadgroup float* B,
    threadgroup float*       C,
    uint row_off,
    bool negate_out
) {
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = c0;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; k += 8u) {
        simdgroup_float8x8 a0, b0, b1;
        simdgroup_load(a0, A + row_off * 16u + k, 16u);
        simdgroup_load(b0, B + k * 16u + 0u, 16u);
        simdgroup_load(b1, B + k * 16u + 8u, 16u);
        simdgroup_multiply_accumulate(c0, a0, b0, c0);
        simdgroup_multiply_accumulate(c1, a0, b1, c1);
    }
    if (negate_out) {
        c0.thread_elements()[0] = -c0.thread_elements()[0];
        c0.thread_elements()[1] = -c0.thread_elements()[1];
        c1.thread_elements()[0] = -c1.thread_elements()[0];
        c1.thread_elements()[1] = -c1.thread_elements()[1];
    }
    simdgroup_store(c0, C + row_off * 16u + 0u, 16u);
    simdgroup_store(c1, C + row_off * 16u + 8u, 16u);
}

// Multiply 16x16 A by 16x16 B (optional second term A2*B2) -> 16x16 C (all FP32, stride 16)
__attribute__((always_inline)) inline void qwen_wy_mm16x16_f32(
    const threadgroup float* A0,
    const threadgroup float* B0,
    const threadgroup float* A1,
    const threadgroup float* B1,
    threadgroup float*       C,
    bool has_second,
    bool negate_out
) {
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; k += 8u) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, A0 + 0u * 16u + k, 16u);
        simdgroup_load(a1, A0 + 8u * 16u + k, 16u);
        simdgroup_load(b0, B0 + k * 16u + 0u, 16u);
        simdgroup_load(b1, B0 + k * 16u + 8u, 16u);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
    if (has_second) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; k += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, A1 + 0u * 16u + k, 16u);
            simdgroup_load(a1, A1 + 8u * 16u + k, 16u);
            simdgroup_load(b0, B1 + k * 16u + 0u, 16u);
            simdgroup_load(b1, B1 + k * 16u + 8u, 16u);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
    }
    if (negate_out) {
        c00.thread_elements()[0] = -c00.thread_elements()[0];
        c00.thread_elements()[1] = -c00.thread_elements()[1];
        c01.thread_elements()[0] = -c01.thread_elements()[0];
        c01.thread_elements()[1] = -c01.thread_elements()[1];
        c10.thread_elements()[0] = -c10.thread_elements()[0];
        c10.thread_elements()[1] = -c10.thread_elements()[1];
        c11.thread_elements()[0] = -c11.thread_elements()[0];
        c11.thread_elements()[1] = -c11.thread_elements()[1];
    }
    simdgroup_store(c00, C + 0u * 16u + 0u, 16u);
    simdgroup_store(c01, C + 0u * 16u + 8u, 16u);
    simdgroup_store(c10, C + 8u * 16u + 0u, 16u);
    simdgroup_store(c11, C + 8u * 16u + 8u, 16u);
}

// In-place Recursive Block-Triangular Inversion of 64x64 unit lower-triangular (I + A) in FP32.
// sBlk[10][16][16] holds lower-triangular blocks: 0:(0,0), 1:(1,0), 2:(1,1), 3:(2,0), 4:(2,1),
// 5:(2,2), 6:(3,0), 7:(3,1), 8:(3,2), 9:(3,3). sTmp[4][16][16] is scratch. 4 SGs (128 thr).
__attribute__((always_inline)) inline void qwen_gdn_wy_invert_ut64_f32(
    threadgroup float* sBlk,
    threadgroup float* sTmp,
    uint sg,
    uint lane
) {
    // Step 1: 4 parallel SGs invert the four 16x16 diagonal blocks via exact FP32 forward-sub
    const uint diag_ids[4] = {0u, 2u, 5u, 9u};
    threadgroup float* diag_blk = sBlk + diag_ids[sg] * 256u;
    const uint c = lane & 15u;
    float t_col[16];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) t_col[r] = (r == c) ? 1.0f : 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 1u; r < 16u; ++r) {
        float lr = (lane < 16u) ? diag_blk[r * 16u + c] : 0.0f;
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < r; ++k) {
            float l_rk = simd_shuffle(lr, k);
            sum = fma(l_rk, t_col[k], sum);
        }
        if (lane < r) {
            float val = -sum;
            t_col[r] = val;
            diag_blk[r * 16u + lane] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Merge 16 -> 32: T_{1,0} = -T_{1,1} B_{1,0} T_{0,0} and T_{3,2} = -T_{3,3} B_{3,2} T_{2,2}
    if (sg < 2u) {
        qwen_wy_mm8x16_f32(sBlk + 1u * 256u, sBlk + 0u * 256u, sTmp + 0u * 256u, (sg & 1u) * 8u, false);
    } else {
        qwen_wy_mm8x16_f32(sBlk + 8u * 256u, sBlk + 5u * 256u, sTmp + 1u * 256u, (sg & 1u) * 8u, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        qwen_wy_mm8x16_f32(sBlk + 2u * 256u, sTmp + 0u * 256u, sBlk + 1u * 256u, (sg & 1u) * 8u, true);
    } else {
        qwen_wy_mm8x16_f32(sBlk + 9u * 256u, sTmp + 1u * 256u, sBlk + 8u * 256u, (sg & 1u) * 8u, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3a: Merge 32 -> 64: X = B_BL * T_TL into sTmp[0..3] (1 SG per 16x16 block)
    if (sg == 0u) {
        qwen_wy_mm16x16_f32(sBlk + 3u * 256u, sBlk + 0u * 256u, sBlk + 4u * 256u, sBlk + 1u * 256u, sTmp + 0u * 256u, true,  false);
    } else if (sg == 1u) {
        qwen_wy_mm16x16_f32(sBlk + 4u * 256u, sBlk + 2u * 256u, nullptr,          nullptr,          sTmp + 1u * 256u, false, false);
    } else if (sg == 2u) {
        qwen_wy_mm16x16_f32(sBlk + 6u * 256u, sBlk + 0u * 256u, sBlk + 7u * 256u, sBlk + 1u * 256u, sTmp + 2u * 256u, true,  false);
    } else {
        qwen_wy_mm16x16_f32(sBlk + 7u * 256u, sBlk + 2u * 256u, nullptr,          nullptr,          sTmp + 3u * 256u, false, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3b: T_BL = -T_BR * X directly into sBlk[{3, 4, 6, 7}]
    if (sg == 0u) {
        qwen_wy_mm16x16_f32(sBlk + 5u * 256u, sTmp + 0u * 256u, nullptr,          nullptr,          sBlk + 3u * 256u, false, true);
    } else if (sg == 1u) {
        qwen_wy_mm16x16_f32(sBlk + 5u * 256u, sTmp + 1u * 256u, nullptr,          nullptr,          sBlk + 4u * 256u, false, true);
    } else if (sg == 2u) {
        qwen_wy_mm16x16_f32(sBlk + 8u * 256u, sTmp + 0u * 256u, sBlk + 9u * 256u, sTmp + 2u * 256u, sBlk + 6u * 256u, true,  true);
    } else {
        qwen_wy_mm16x16_f32(sBlk + 8u * 256u, sTmp + 1u * 256u, sBlk + 9u * 256u, sTmp + 3u * 256u, sBlk + 7u * 256u, true,  true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Stage 1: Chunkwise Extended-WY Factorizer (Prefill FP16 I/O, 100% FP32 UT & workspace!)
// Grid: (Hv, num_chunks, 1), TG: (128, 1, 1), Static TG SRAM: 15,360 B <= 16 KiB (2 TGs/core!)
// 1 TG per (hv, chunk) eliminates cross-head GK/GQK register live ranges -> zero register spill during UT inversion!
kernel void qwen_gdn_wy_chunk_factor(
    const device half*    q_in       [[buffer(0)]], // [M, Hk, Dk] FP16
    const device half*    k_in       [[buffer(1)]], // [M, Hk, Dk] FP16
    const device half*    v_in       [[buffer(2)]], // [M, Hv, Dv] FP16
    const device float*   g_in       [[buffer(3)]], // [M, Hv] FP32
    const device float*   beta_in    [[buffer(4)]], // [M, Hv] FP32
    device float*         W_out      [[buffer(5)]], // [num_chunks, Hv, 64, Dk] FP32
    device float*         Utilde_out [[buffer(6)]], // [num_chunks, Hv, 64, Dv] FP32
    device float*         M_out      [[buffer(7)]], // [num_chunks, Hv, 64, 64] FP32
    device float*         decay_out  [[buffer(8)]], // [num_chunks, Hv, 132] FP32
    constant GdnWyParams& p          [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]]
) {
    const uint hv = tgid.x;
    const uint c_idx = tgid.y;
    if (p.Hk == 0u || hv >= p.Hv || c_idx >= p.num_chunks) return;

    const uint t_base = c_idx * 64u;
    if (t_base >= p.M) return;
    const uint L = min(64u, p.M - t_base);
    const uint ratio = p.Hv / p.Hk;
    const uint hk = hv / ratio;
    const ulong chunk_hv = (ulong)c_idx * p.Hv + hv;

    // 14,336 B + 1,024 B = 15,360 B <= 16,384 B (2 TGs/core on Apple Silicon!)
    threadgroup float sBuf[3584];
    threadgroup float sGamma[64];
    threadgroup float sBeta[64];
    threadgroup float sDecayInit[64];
    threadgroup uint  sEpoch[64];

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    // Exact associative prefix scan of (epoch, gamma) across 64 tokens in SG 0 (32 lanes x 2 elems)
    if (sg == 0u) {
        uint i0 = lane * 2u;
        uint i1 = i0 + 1u;
        float g0 = (i0 < L) ? g_in[(ulong)(t_base + i0) * p.Hv + hv] : 1.0f;
        float g1 = (i1 < L) ? g_in[(ulong)(t_base + i1) * p.Hv + hv] : 1.0f;
        sBeta[i0] = (i0 < L) ? beta_in[(ulong)(t_base + i0) * p.Hv + hv] : 0.0f;
        sBeta[i1] = (i1 < L) ? beta_in[(ulong)(t_base + i1) * p.Hv + hv] : 0.0f;

        uint  e0 = (g0 > 1e-30f) ? 0u : 1u;
        float l0 = (g0 > 1e-30f) ? log(g0) : 0.0f;
        uint  e1 = (g1 > 1e-30f) ? 0u : 1u;
        float l1 = (g1 > 1e-30f) ? log(g1) : 0.0f;

        uint  ep = e0 + e1;
        float lp = (e1 != 0u) ? l1 : (l0 + l1);

        uint  scan_e = ep;
        float scan_l = lp;
        #pragma clang loop unroll(full)
        for (uint off = 1u; off < 32u; off <<= 1u) {
            uint  pe = simd_shuffle_up(scan_e, off);
            float pl = simd_shuffle_up(scan_l, off);
            if (lane >= off) {
                scan_l = (scan_e != 0u) ? scan_l : (pl + scan_l);
                scan_e = pe + scan_e;
            }
        }
        uint  prev_e = simd_shuffle_up(scan_e, 1u);
        float prev_l = simd_shuffle_up(scan_l, 1u);
        if (lane == 0u) { prev_e = 0u; prev_l = 0.0f; }

        uint  fe0 = prev_e + e0;
        float fl0 = (e0 != 0u) ? l0 : (prev_l + l0);
        uint  fe1 = scan_e;
        float fl1 = scan_l;

        sEpoch[i0] = fe0; sGamma[i0] = fl0;
        sEpoch[i1] = fe1; sGamma[i1] = fl1;
        float di0 = (i0 < L && fe0 == 0u) ? exp(fl0) : 0.0f;
        float di1 = (i1 < L && fe1 == 0u) ? exp(fl1) : 0.0f;
        sDecayInit[i0] = di0;
        sDecayInit[i1] = di1;

        device float* dout = decay_out + chunk_hv * 132ul;
        dout[i0] = di0;
        dout[i1] = di1;
    }

    const uint ld_row = tid >> 1;      // 0..63
    const uint ld_h16 = (tid & 1u) * 16u;
    const uint max_c8 = (sg + 1u) * 2u;
    const uint blk_row_base = (sg * (sg + 1u)) >> 1;

    threadgroup float* sBlk   = sBuf;              // 10 * 256 = 2,560 floats (10,240 B)
    threadgroup float* sTmp   = sBuf + 10u * 256u; //  4 * 256 = 1,024 floats ( 4,096 B)
    threadgroup float* sStrip = sTmp;              // 64 * 16  = 1,024 floats ( 4,096 B)

    // Phase A + B.2 scoped so GK[2][8] & GQK[2][8] die BEFORE UT inversion -> ZERO register spill!
    {
        simdgroup_float8x8 GK[2][8];
        simdgroup_float8x8 GQK[2][8];
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                GK[r8][c8]  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                GQK[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        threadgroup half* sK = (threadgroup half*)(sBuf);
        threadgroup half* sQ = sK + 64u * 36u; // 4,608 + 4,608 = 9,216 B <= 14,336 B

        for (uint dk0 = 0u; dk0 < p.Dk; dk0 += 32u) {
            if (ld_row < L) {
                const ulong row_off = ((ulong)(t_base + ld_row) * p.Hk + hk) * p.Dk + dk0 + ld_h16;
                const device half* kp = k_in + row_off;
                const device half* qp = q_in + row_off;
                threadgroup half* dsk = sK + ld_row * 36u + ld_h16;
                threadgroup half* dsq = sQ + ld_row * 36u + ld_h16;
                if (dk0 + ld_h16 + 16u <= p.Dk) {
                    const device uint4* k4 = (const device uint4*)kp;
                    const device uint4* q4 = (const device uint4*)qp;
                    threadgroup uint4* sk4 = (threadgroup uint4*)dsk;
                    threadgroup uint4* sq4 = (threadgroup uint4*)dsq;
                    sk4[0] = k4[0]; sk4[1] = k4[1];
                    sq4[0] = q4[0]; sq4[1] = q4[1];
                } else {
                    for (uint d = 0u; d < 16u; ++d) {
                        bool ok = (dk0 + ld_h16 + d < p.Dk);
                        dsk[d] = ok ? kp[d] : 0.0h;
                        dsq[d] = ok ? qp[d] : 0.0h;
                    }
                }
            } else {
                threadgroup uint4* sk4 = (threadgroup uint4*)(sK + ld_row * 36u + ld_h16);
                threadgroup uint4* sq4 = (threadgroup uint4*)(sQ + ld_row * 36u + ld_h16);
                sk4[0] = uint4(0u); sk4[1] = uint4(0u);
                sq4[0] = uint4(0u); sq4[1] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 ka0, ka1, qa0, qa1;
                simdgroup_load(ka0, sK + (sg * 16u + 0u) * 36u + kk, 36u);
                simdgroup_load(ka1, sK + (sg * 16u + 8u) * 36u + kk, 36u);
                simdgroup_load(qa0, sQ + (sg * 16u + 0u) * 36u + kk, 36u);
                simdgroup_load(qa1, sQ + (sg * 16u + 8u) * 36u + kk, 36u);
                #pragma clang loop unroll(full)
                for (uint c8 = 0u; c8 < 8u; ++c8) {
                    if (c8 < max_c8) {
                        simdgroup_half8x8 kb;
                        simdgroup_load(kb, sK + (c8 * 8u) * 36u + kk, 36u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(GK[0][c8],  ka0, kb, GK[0][c8]);
                        simdgroup_multiply_accumulate(GK[1][c8],  ka1, kb, GK[1][c8]);
                        simdgroup_multiply_accumulate(GQK[0][c8], qa0, kb, GQK[0][c8]);
                        simdgroup_multiply_accumulate(GQK[1][c8], qa1, kb, GQK[1][c8]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < 64u) {
            device float* dout = decay_out + chunk_hv * 132ul;
            const uint last_i = L - 1u;
            const uint  ep_end = sEpoch[last_i];
            const float gm_end = sGamma[last_i];
            dout[64u + tid] = (tid < L && sEpoch[tid] == ep_end) ? exp(gm_end - sGamma[tid]) : 0.0f;
            if (tid == 0u) {
                dout[128u] = (ep_end == 0u) ? exp(gm_end) : 0.0f;
            }
        }

        device float* m_base = M_out + chunk_hv * 4096ul;
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            const uint i = sg * 16u + r8 * 8u + fm;
            const float gi = sGamma[i];
            const uint  ei = sEpoch[i];
            const float bi = sBeta[i];
            const bool  i_ok = (i < L);
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                const uint j0 = c8 * 8u + fn;
                const uint j1 = j0 + 1u;
                if (c8 < max_c8) {
                    const float gk0  = GK[r8][c8].thread_elements()[0];
                    const float gk1  = GK[r8][c8].thread_elements()[1];
                    const float gqk0 = GQK[r8][c8].thread_elements()[0];
                    const float gqk1 = GQK[r8][c8].thread_elements()[1];

                    const float gam0 = (i_ok && j0 <= i && ei == sEpoch[j0]) ? exp(gi - sGamma[j0]) : 0.0f;
                    const float gam1 = (i_ok && j1 <= i && ei == sEpoch[j1]) ? exp(gi - sGamma[j1]) : 0.0f;

                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(gam0 * gqk0, gam1 * gqk1);

                    const uint bc = c8 >> 1;
                    const uint lc = (c8 & 1u) * 8u + fn;
                    const uint lr = r8 * 8u + fm;
                    threadgroup float* dst_b = sBlk + (blk_row_base + bc) * 256u + lr * 16u + lc;
                    dst_b[0] = (j0 < i) ? (bi * gam0 * gk0) : ((j0 == i) ? 1.0f : 0.0f);
                    dst_b[1] = (j1 < i) ? (bi * gam1 * gk1) : ((j1 == i) ? 1.0f : 0.0f);
                } else {
                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(0.0f, 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Exact FP32 Recursive Block-Triangular UT Inversion: sBlk <- T = (I + A)^{-1}
    qwen_gdn_wy_invert_ut64_f32(sBlk, sTmp, sg, lane);

    // Compute FP32 W_out = T * diag(beta * decay_init) * K
    device float* w_base = W_out + chunk_hv * (64ul * p.Dk);
    const uint st_row = tid >> 1;
    const uint st_c0  = (tid & 1u) * 8u;
    for (uint d0 = 0u; d0 < p.Dk; d0 += 16u) {
        const float sc = (st_row < L) ? (sBeta[st_row] * sDecayInit[st_row]) : 0.0f;
        const ulong koff = ((ulong)(t_base + st_row) * p.Hk + hk) * p.Dk + d0 + st_c0;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) {
            bool ok = (st_row < L) && (d0 + st_c0 + d < p.Dk);
            sStrip[st_row * 16u + st_c0 + d] = ok ? (sc * float(k_in[koff + d])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 w00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w01 = w00, w10 = w00, w11 = w00;
        for (uint bc = 0u; bc <= sg; ++bc) {
            const threadgroup float* Tblk = sBlk + (blk_row_base + bc) * 256u;
            const threadgroup float* Sblk = sStrip + (bc * 16u) * 16u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; k += 8u) {
                simdgroup_float8x8 t0, t1, s0, s1;
                simdgroup_load(t0, Tblk + 0u * 16u + k, 16u);
                simdgroup_load(t1, Tblk + 8u * 16u + k, 16u);
                simdgroup_load(s0, Sblk + k * 16u + 0u, 16u);
                simdgroup_load(s1, Sblk + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(w00, t0, s0, w00);
                simdgroup_multiply_accumulate(w01, t0, s1, w01);
                simdgroup_multiply_accumulate(w10, t1, s0, w10);
                simdgroup_multiply_accumulate(w11, t1, s1, w11);
            }
        }
        const uint r0 = sg * 16u + fm, r1 = sg * 16u + 8u + fm;
        const uint c0 = d0 + fn, c1 = d0 + 8u + fn;
        if (c0 + 1u < p.Dk) {
            *(device float2*)(w_base + (ulong)r0 * p.Dk + c0) = float2(w00.thread_elements()[0], w00.thread_elements()[1]);
            *(device float2*)(w_base + (ulong)r1 * p.Dk + c0) = float2(w10.thread_elements()[0], w10.thread_elements()[1]);
        } else if (c0 < p.Dk) {
            w_base[(ulong)r0 * p.Dk + c0] = w00.thread_elements()[0];
            w_base[(ulong)r1 * p.Dk + c0] = w10.thread_elements()[0];
        }
        if (c1 + 1u < p.Dk) {
            *(device float2*)(w_base + (ulong)r0 * p.Dk + c1) = float2(w01.thread_elements()[0], w01.thread_elements()[1]);
            *(device float2*)(w_base + (ulong)r1 * p.Dk + c1) = float2(w11.thread_elements()[0], w11.thread_elements()[1]);
        } else if (c1 < p.Dk) {
            w_base[(ulong)r0 * p.Dk + c1] = w01.thread_elements()[0];
            w_base[(ulong)r1 * p.Dk + c1] = w11.thread_elements()[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Compute FP32 Utilde_out = T * diag(beta) * V
    device float* ut_base = Utilde_out + chunk_hv * (64ul * p.Dv);
    for (uint d0 = 0u; d0 < p.Dv; d0 += 16u) {
        const float sc = (st_row < L) ? sBeta[st_row] : 0.0f;
        const ulong voff = ((ulong)(t_base + st_row) * p.Hv + hv) * p.Dv + d0 + st_c0;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) {
            bool ok = (st_row < L) && (d0 + st_c0 + d < p.Dv);
            sStrip[st_row * 16u + st_c0 + d] = ok ? (sc * float(v_in[voff + d])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u01 = u00, u10 = u00, u11 = u00;
        for (uint bc = 0u; bc <= sg; ++bc) {
            const threadgroup float* Tblk = sBlk + (blk_row_base + bc) * 256u;
            const threadgroup float* Sblk = sStrip + (bc * 16u) * 16u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; k += 8u) {
                simdgroup_float8x8 t0, t1, s0, s1;
                simdgroup_load(t0, Tblk + 0u * 16u + k, 16u);
                simdgroup_load(t1, Tblk + 8u * 16u + k, 16u);
                simdgroup_load(s0, Sblk + k * 16u + 0u, 16u);
                simdgroup_load(s1, Sblk + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(u00, t0, s0, u00);
                simdgroup_multiply_accumulate(u01, t0, s1, u01);
                simdgroup_multiply_accumulate(u10, t1, s0, u10);
                simdgroup_multiply_accumulate(u11, t1, s1, u11);
            }
        }
        const uint r0 = sg * 16u + fm, r1 = sg * 16u + 8u + fm;
        const uint c0 = d0 + fn, c1 = d0 + 8u + fn;
        if (c0 + 1u < p.Dv) {
            *(device float2*)(ut_base + (ulong)r0 * p.Dv + c0) = float2(u00.thread_elements()[0], u00.thread_elements()[1]);
            *(device float2*)(ut_base + (ulong)r1 * p.Dv + c0) = float2(u10.thread_elements()[0], u10.thread_elements()[1]);
        } else if (c0 < p.Dv) {
            ut_base[(ulong)r0 * p.Dv + c0] = u00.thread_elements()[0];
            ut_base[(ulong)r1 * p.Dv + c0] = u10.thread_elements()[0];
        }
        if (c1 + 1u < p.Dv) {
            *(device float2*)(ut_base + (ulong)r0 * p.Dv + c1) = float2(u01.thread_elements()[0], u01.thread_elements()[1]);
            *(device float2*)(ut_base + (ulong)r1 * p.Dv + c1) = float2(u11.thread_elements()[0], u11.thread_elements()[1]);
        } else if (c1 < p.Dv) {
            ut_base[(ulong)r0 * p.Dv + c1] = u01.thread_elements()[0];
            ut_base[(ulong)r1 * p.Dv + c1] = u11.thread_elements()[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 2: Chunkwise Inter-Chunk 100% FP32 MMA State Update & Intra-Chunk Output (ZERO spill, ZERO transpose!)
// Grid: (ceil_div(Dv, 32), Hv, 1), TG: (128, 1, 1) (4 SGs), Static TG SRAM: 9,744 B <= 16 KiB (2+ TGs/core!)
// Safe for in-place state_in == state_out! Every simdgroup_load uses transpose=false!
kernel void qwen_gdn_wy_chunk_recurrence(
    const device half*    q_in       [[buffer(0)]], // [M, Hk, Dk] FP16
    const device half*    k_in       [[buffer(1)]], // [M, Hk, Dk] FP16
    const device float*   W_in       [[buffer(2)]], // [num_chunks, Hv, 64, Dk] FP32
    const device float*   Utilde_in  [[buffer(3)]], // [num_chunks, Hv, 64, Dv] FP32
    const device float*   M_in       [[buffer(4)]], // [num_chunks, Hv, 64, 64] FP32
    const device float*   decay_in   [[buffer(5)]], // [num_chunks, Hv, 132] FP32
    const device ushort*  state_in   [[buffer(6)]], // [Hv, Dv, Dk] BF16
    device half*          y_out      [[buffer(7)]], // [M, Hv, Dv] FP16
    device ushort*        state_out  [[buffer(8)]], // [Hv, Dv, Dk] BF16
    constant GdnWyParams& p          [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sg                         [[simdgroup_index_in_threadgroup]]
) {
    const uint dv_tg = tgid.x * 32u;
    const uint hv    = tgid.y;
    if (p.Hk == 0u || dv_tg >= p.Dv || hv >= p.Hv) return;

    const uint hk    = hv / (p.Hv / p.Hk);
    const uint dv_sg = dv_tg + sg * 8u;
    const uint qid   = lane >> 2;
    const uint fm    = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r  = dv_sg + fm;
    const bool dv_ok = (dv_r < p.Dv);

    // 2,304 * 4 = 9,216 B + 528 B = 9,744 B <= 16,384 B (2+ TGs/core!)
    // Aliased as pre-transposed sBT[32][68] (2,176 floats) for Steps 1-4 AND sB[64][36] (2,304 floats) for Step 5!
    threadgroup float sBuf[2304];
    threadgroup float sDec[132];

    // Load 8 x Dk (Dk <= 128) slice of S_0 into persistent FP32 SG registers (100% compile-time indexed -> ZERO spill!)
    simdgroup_float8x8 S_reg[16];
    const ulong st_row = ((ulong)hv * p.Dv + dv_r) * p.Dk;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) {
        const uint dk0 = j * 8u + fn;
        float e0 = 0.0f, e1 = 0.0f;
        if (dv_ok) {
            if (dk0 + 1u < p.Dk) {
                ushort2 b2 = *(const device ushort2*)(state_in + st_row + dk0);
                e0 = bf16_to_f32(b2.x);
                e1 = bf16_to_f32(b2.y);
            } else if (dk0 < p.Dk) {
                e0 = bf16_to_f32(state_in[st_row + dk0]);
            }
        }
        S_reg[j].thread_elements()[0] = e0;
        S_reg[j].thread_elements()[1] = e1;
    }

    const uint ld_row = tid >> 1;
    const uint ld_c16 = (tid & 1u) * 16u;

    for (uint c_idx = 0u; c_idx < p.num_chunks; ++c_idx) {
        const uint t_base = c_idx * 64u;
        if (t_base >= p.M) break;
        const uint L = min(64u, p.M - t_base);
        const ulong chunk_hv = (ulong)c_idx * p.Hv + hv;

        sDec[tid] = decay_in[chunk_hv * 132ul + tid];
        if (tid == 0u) sDec[128u] = decay_in[chunk_hv * 132ul + 128u];

        // 1. SW = S_c @ W^T (pre-transposed into sBT[32][68] -> transpose=false!)
        simdgroup_float8x8 U_reg[8];
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) U_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const device float* w_base = W_in + chunk_hv * (64ul * p.Dk);
        #pragma clang loop unroll(full)
        for (uint sl = 0u; sl < 4u; ++sl) {
            if (sl * 32u < p.Dk) {
                const uint col_base = sl * 32u + ld_c16;
                const device float* wp = w_base + (ulong)ld_row * p.Dk + col_base;
                if (col_base + 16u <= p.Dk) {
                    const device float4* w4 = (const device float4*)wp;
                    float4 v0 = w4[0], v1 = w4[1], v2 = w4[2], v3 = w4[3];
                    sBuf[(ld_c16 +  0u) * 68u + ld_row] = v0.x; sBuf[(ld_c16 +  1u) * 68u + ld_row] = v0.y;
                    sBuf[(ld_c16 +  2u) * 68u + ld_row] = v0.z; sBuf[(ld_c16 +  3u) * 68u + ld_row] = v0.w;
                    sBuf[(ld_c16 +  4u) * 68u + ld_row] = v1.x; sBuf[(ld_c16 +  5u) * 68u + ld_row] = v1.y;
                    sBuf[(ld_c16 +  6u) * 68u + ld_row] = v1.z; sBuf[(ld_c16 +  7u) * 68u + ld_row] = v1.w;
                    sBuf[(ld_c16 +  8u) * 68u + ld_row] = v2.x; sBuf[(ld_c16 +  9u) * 68u + ld_row] = v2.y;
                    sBuf[(ld_c16 + 10u) * 68u + ld_row] = v2.z; sBuf[(ld_c16 + 11u) * 68u + ld_row] = v2.w;
                    sBuf[(ld_c16 + 12u) * 68u + ld_row] = v3.x; sBuf[(ld_c16 + 13u) * 68u + ld_row] = v3.y;
                    sBuf[(ld_c16 + 14u) * 68u + ld_row] = v3.z; sBuf[(ld_c16 + 15u) * 68u + ld_row] = v3.w;
                } else {
                    for (uint d = 0u; d < 16u; ++d) sBuf[(ld_c16 + d) * 68u + ld_row] = (col_base + d < p.Dk) ? wp[d] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kb = 0u; kb < 4u; ++kb) {
                    #pragma clang loop unroll(full)
                    for (uint tb = 0u; tb < 8u; ++tb) {
                        simdgroup_float8x8 w_t;
                        simdgroup_load(w_t, sBuf + (kb * 8u) * 68u + tb * 8u, 68u);
                        simdgroup_multiply_accumulate(U_reg[tb], S_reg[sl * 4u + kb], w_t, U_reg[tb]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 2. U^T = Utilde^T - SW (pre-transposed into sBT[32][68])
        const device float* ut_base = Utilde_in + chunk_hv * (64ul * p.Dv);
        {
            const uint col_base = dv_tg + ld_c16;
            const device float* up = ut_base + (ulong)ld_row * p.Dv + col_base;
            if (col_base + 16u <= p.Dv) {
                const device float4* u4 = (const device float4*)up;
                float4 v0 = u4[0], v1 = u4[1], v2 = u4[2], v3 = u4[3];
                sBuf[(ld_c16 +  0u) * 68u + ld_row] = v0.x; sBuf[(ld_c16 +  1u) * 68u + ld_row] = v0.y;
                sBuf[(ld_c16 +  2u) * 68u + ld_row] = v0.z; sBuf[(ld_c16 +  3u) * 68u + ld_row] = v0.w;
                sBuf[(ld_c16 +  4u) * 68u + ld_row] = v1.x; sBuf[(ld_c16 +  5u) * 68u + ld_row] = v1.y;
                sBuf[(ld_c16 +  6u) * 68u + ld_row] = v1.z; sBuf[(ld_c16 +  7u) * 68u + ld_row] = v1.w;
                sBuf[(ld_c16 +  8u) * 68u + ld_row] = v2.x; sBuf[(ld_c16 +  9u) * 68u + ld_row] = v2.y;
                sBuf[(ld_c16 + 10u) * 68u + ld_row] = v2.z; sBuf[(ld_c16 + 11u) * 68u + ld_row] = v2.w;
                sBuf[(ld_c16 + 12u) * 68u + ld_row] = v3.x; sBuf[(ld_c16 + 13u) * 68u + ld_row] = v3.y;
                sBuf[(ld_c16 + 14u) * 68u + ld_row] = v3.z; sBuf[(ld_c16 + 15u) * 68u + ld_row] = v3.w;
            } else {
                for (uint d = 0u; d < 16u; ++d) sBuf[(ld_c16 + d) * 68u + ld_row] = (col_base + d < p.Dv) ? up[d] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            simdgroup_float8x8 ut_f;
            simdgroup_load(ut_f, sBuf + (sg * 8u) * 68u + tb * 8u, 68u);
            U_reg[tb].thread_elements()[0] = ut_f.thread_elements()[0] - U_reg[tb].thread_elements()[0];
            U_reg[tb].thread_elements()[1] = ut_f.thread_elements()[1] - U_reg[tb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3 & 4. Y^T = (S_c @ Q^T) * diag(decay_init) + U^T @ M^T
        {
            simdgroup_float8x8 Y_reg[8];
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) Y_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma clang loop unroll(full)
            for (uint sl = 0u; sl < 4u; ++sl) {
                if (sl * 32u < p.Dk) {
                    const uint col_base = sl * 32u + ld_c16;
                    if (ld_row < L) {
                        const device half* qp = q_in + ((ulong)(t_base + ld_row) * p.Hk + hk) * p.Dk + col_base;
                        if (col_base + 16u <= p.Dk) {
                            const device half4* q4 = (const device half4*)qp;
                            float4 v0 = float4(q4[0]), v1 = float4(q4[1]), v2 = float4(q4[2]), v3 = float4(q4[3]);
                            sBuf[(ld_c16 +  0u) * 68u + ld_row] = v0.x; sBuf[(ld_c16 +  1u) * 68u + ld_row] = v0.y;
                            sBuf[(ld_c16 +  2u) * 68u + ld_row] = v0.z; sBuf[(ld_c16 +  3u) * 68u + ld_row] = v0.w;
                            sBuf[(ld_c16 +  4u) * 68u + ld_row] = v1.x; sBuf[(ld_c16 +  5u) * 68u + ld_row] = v1.y;
                            sBuf[(ld_c16 +  6u) * 68u + ld_row] = v1.z; sBuf[(ld_c16 +  7u) * 68u + ld_row] = v1.w;
                            sBuf[(ld_c16 +  8u) * 68u + ld_row] = v2.x; sBuf[(ld_c16 +  9u) * 68u + ld_row] = v2.y;
                            sBuf[(ld_c16 + 10u) * 68u + ld_row] = v2.z; sBuf[(ld_c16 + 11u) * 68u + ld_row] = v2.w;
                            sBuf[(ld_c16 + 12u) * 68u + ld_row] = v3.x; sBuf[(ld_c16 + 13u) * 68u + ld_row] = v3.y;
                            sBuf[(ld_c16 + 14u) * 68u + ld_row] = v3.z; sBuf[(ld_c16 + 15u) * 68u + ld_row] = v3.w;
                        } else {
                            for (uint d = 0u; d < 16u; ++d) sBuf[(ld_c16 + d) * 68u + ld_row] = (col_base + d < p.Dk) ? float(qp[d]) : 0.0f;
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint d = 0u; d < 16u; ++d) sBuf[(ld_c16 + d) * 68u + ld_row] = 0.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma clang loop unroll(full)
                    for (uint kb = 0u; kb < 4u; ++kb) {
                        #pragma clang loop unroll(full)
                        for (uint tb = 0u; tb < 8u; ++tb) {
                            simdgroup_float8x8 q_t;
                            simdgroup_load(q_t, sBuf + (kb * 8u) * 68u + tb * 8u, 68u);
                            simdgroup_multiply_accumulate(Y_reg[tb], S_reg[sl * 4u + kb], q_t, Y_reg[tb]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) {
                Y_reg[tb].thread_elements()[0] *= sDec[tb * 8u + fn];
                Y_reg[tb].thread_elements()[1] *= sDec[tb * 8u + fn + 1u];
            }

            const device float* m_base = M_in + chunk_hv * 4096ul;
            {
                const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + ld_c16);
                float4 v0 = m4[0], v1 = m4[1], v2 = m4[2], v3 = m4[3];
                sBuf[(ld_c16 +  0u) * 68u + ld_row] = v0.x; sBuf[(ld_c16 +  1u) * 68u + ld_row] = v0.y;
                sBuf[(ld_c16 +  2u) * 68u + ld_row] = v0.z; sBuf[(ld_c16 +  3u) * 68u + ld_row] = v0.w;
                sBuf[(ld_c16 +  4u) * 68u + ld_row] = v1.x; sBuf[(ld_c16 +  5u) * 68u + ld_row] = v1.y;
                sBuf[(ld_c16 +  6u) * 68u + ld_row] = v1.z; sBuf[(ld_c16 +  7u) * 68u + ld_row] = v1.w;
                sBuf[(ld_c16 +  8u) * 68u + ld_row] = v2.x; sBuf[(ld_c16 +  9u) * 68u + ld_row] = v2.y;
                sBuf[(ld_c16 + 10u) * 68u + ld_row] = v2.z; sBuf[(ld_c16 + 11u) * 68u + ld_row] = v2.w;
                sBuf[(ld_c16 + 12u) * 68u + ld_row] = v3.x; sBuf[(ld_c16 + 13u) * 68u + ld_row] = v3.y;
                sBuf[(ld_c16 + 14u) * 68u + ld_row] = v3.z; sBuf[(ld_c16 + 15u) * 68u + ld_row] = v3.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < 4u; ++jb) {
                #pragma clang loop unroll(full)
                for (uint tb = jb; tb < 8u; ++tb) {
                    simdgroup_float8x8 m_t;
                    simdgroup_load(m_t, sBuf + (jb * 8u) * 68u + tb * 8u, 68u);
                    simdgroup_multiply_accumulate(Y_reg[tb], U_reg[jb], m_t, Y_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (ld_row >= 32u) {
                const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + 32u + ld_c16);
                float4 v0 = m4[0], v1 = m4[1], v2 = m4[2], v3 = m4[3];
                sBuf[(ld_c16 +  0u) * 68u + ld_row] = v0.x; sBuf[(ld_c16 +  1u) * 68u + ld_row] = v0.y;
                sBuf[(ld_c16 +  2u) * 68u + ld_row] = v0.z; sBuf[(ld_c16 +  3u) * 68u + ld_row] = v0.w;
                sBuf[(ld_c16 +  4u) * 68u + ld_row] = v1.x; sBuf[(ld_c16 +  5u) * 68u + ld_row] = v1.y;
                sBuf[(ld_c16 +  6u) * 68u + ld_row] = v1.z; sBuf[(ld_c16 +  7u) * 68u + ld_row] = v1.w;
                sBuf[(ld_c16 +  8u) * 68u + ld_row] = v2.x; sBuf[(ld_c16 +  9u) * 68u + ld_row] = v2.y;
                sBuf[(ld_c16 + 10u) * 68u + ld_row] = v2.z; sBuf[(ld_c16 + 11u) * 68u + ld_row] = v2.w;
                sBuf[(ld_c16 + 12u) * 68u + ld_row] = v3.x; sBuf[(ld_c16 + 13u) * 68u + ld_row] = v3.y;
                sBuf[(ld_c16 + 14u) * 68u + ld_row] = v3.z; sBuf[(ld_c16 + 15u) * 68u + ld_row] = v3.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < 4u; ++jb) {
                #pragma clang loop unroll(full)
                for (uint tb = 4u + jb; tb < 8u; ++tb) {
                    simdgroup_float8x8 m_t;
                    simdgroup_load(m_t, sBuf + (jb * 8u) * 68u + tb * 8u, 68u);
                    simdgroup_multiply_accumulate(Y_reg[tb], U_reg[4u + jb], m_t, Y_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Transpose Y_reg[8] via sB[64][36] (inside sBuf) and write coalesced FP16 y_out
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) {
                sBuf[(tb * 8u + fn) * 36u + sg * 8u + fm]      = Y_reg[tb].thread_elements()[0];
                sBuf[(tb * 8u + fn + 1u) * 36u + sg * 8u + fm] = Y_reg[tb].thread_elements()[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (ld_row < L) {
                const uint col_base = dv_tg + ld_c16;
                const ulong yoff = ((ulong)(t_base + ld_row) * p.Hv + hv) * p.Dv + col_base;
                if (col_base + 16u <= p.Dv) {
                    const threadgroup float4* sp = (const threadgroup float4*)(sBuf + ld_row * 36u + ld_c16);
                    device half4* yp = (device half4*)(y_out + yoff);
                    #pragma clang loop unroll(full)
                    for (uint q = 0u; q < 4u; ++q) {
                        float4 fv = sp[q];
                        yp[q] = half4(f32_to_f16_clamped(fv.x), f32_to_f16_clamped(fv.y),
                                      f32_to_f16_clamped(fv.z), f32_to_f16_clamped(fv.w));
                    }
                } else {
                    device half* yp = y_out + yoff;
                    for (uint d = 0u; d < 16u; ++d) {
                        if (col_base + d < p.Dv) yp[d] = f32_to_f16_clamped(sBuf[ld_row * 36u + ld_c16 + d]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5. Inter-chunk state update: S_reg = decay_chunk * S_reg + U^T @ K_scaled (sB[64][36] -> transpose=false!)
        const float decay_chunk = sDec[128u];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            if (decay_chunk == 0.0f) {
                S_reg[j].thread_elements()[0] = 0.0f;
                S_reg[j].thread_elements()[1] = 0.0f;
            } else {
                S_reg[j].thread_elements()[0] *= decay_chunk;
                S_reg[j].thread_elements()[1] *= decay_chunk;
            }
        }

        const float dec_end_row = (ld_row < L) ? sDec[64u + ld_row] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint sl = 0u; sl < 4u; ++sl) {
            if (sl * 32u < p.Dk) {
                const uint col_base = sl * 32u + ld_c16;
                threadgroup float* dst_b = sBuf + ld_row * 36u + ld_c16;
                if (ld_row < L && dec_end_row != 0.0f) {
                    const device half* kp = k_in + ((ulong)(t_base + ld_row) * p.Hk + hk) * p.Dk + col_base;
                    if (col_base + 16u <= p.Dk) {
                        const device half4* k4 = (const device half4*)kp;
                        threadgroup float4* dp = (threadgroup float4*)dst_b;
                        float4 sc4 = float4(dec_end_row);
                        dp[0] = float4(k4[0]) * sc4; dp[1] = float4(k4[1]) * sc4;
                        dp[2] = float4(k4[2]) * sc4; dp[3] = float4(k4[3]) * sc4;
                    } else {
                        for (uint d = 0u; d < 16u; ++d) {
                            dst_b[d] = (col_base + d < p.Dk) ? (float(kp[d]) * dec_end_row) : 0.0f;
                        }
                    }
                } else {
                    threadgroup float4* dp = (threadgroup float4*)dst_b;
                    dp[0] = float4(0.0f); dp[1] = float4(0.0f); dp[2] = float4(0.0f); dp[3] = float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint jb = 0u; jb < 8u; ++jb) {
                    #pragma clang loop unroll(full)
                    for (uint kb = 0u; kb < 4u; ++kb) {
                        simdgroup_float8x8 k_m;
                        simdgroup_load(k_m, sBuf + (jb * 8u) * 36u + kb * 8u, 36u);
                        simdgroup_multiply_accumulate(S_reg[sl * 4u + kb], U_reg[jb], k_m, S_reg[sl * 4u + kb]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Commit final S_reg to BF16 state_out using unbiased stochastic rounding (Wave-0 parity!)
    uint sr_seed = p.sr_salt ^ (p.M * 0x9E3779B9u) ^ (hv * 0x85EBCA6Bu);
    if (p.M > 0u && p.Dk > 0u) {
        const ulong last_c = (ulong)(p.num_chunks - 1u) * p.Hv + hv;
        sr_seed ^= as_type<uint>(decay_in[last_c * 132ul + 128u]) * 0xC2B2AE35u;
        const uint k_probe = min(lane, p.Dk - 1u);
        sr_seed ^= uint(as_type<ushort>(k_in[((ulong)(p.M - 1u) * p.Hk + hk) * p.Dk + k_probe])) * 0x27D4EB2Du;
    }
    if (dv_ok) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const uint dk0 = j * 8u + fn;
            if (dk0 < p.Dk) {
                const uint cell_seed = sr_seed ^ (((hv * 131u + dv_r) * 257u + dk0) << 2u);
                const ushort4 b4 = f32x4_to_bf16x4_sr(
                    float4(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1], 0.0f, 0.0f),
                    cell_seed);
                if (dk0 + 1u < p.Dk) {
                    *(device ushort2*)(state_out + st_row + dk0) = ushort2(b4.x, b4.y);
                } else {
                    state_out[st_row + dk0] = b4.x;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 14b. Tree-WY / DAG-WY Speculative GDN Verify & Zero-Replay Rank-L Commit
//      - qwen_gdn_tree_wy_verify_m8: Single-dispatch 100% FP32 Tree-WY verify (M <= 8)
//          * Grid=(ceil_div(Dv,32), Hv, 1), TG=(128,1,1), Static TG SRAM=12,960 B <= 16 KiB (2 TGs/core!)
//          * Reads state_in ONCE (read-only), zero s_stack, zero BF16 fork drift, immune to non-DFS order!
//          * Emits FP32 y_out, u_out, and float2 gamma_out=(gamma, as_float(epoch)) for direct Rank-L commit!
//      - qwen_gdn_tree_wy_commit: Zero-replay Rank-L state commit (L <= 192, works for m8 & m64!)
//          * Grid=(ceil_div(Dv,32), Hv, 1), TG=(128,1,1), Static TG SRAM=5,120 B (4 TGs/core!)
//          * 100% FP32 MMA update + Wave-0 unbiased BF16 SR commit (in-place state_in == state_out safe!)
//      - qwen_gdn_tree_wy_factor_m64 + qwen_gdn_tree_wy_verify_m64: WideDag::mask64 support (M <= 64)
//          * Grid factor=(Hk,1,1) [15,360 B], verify=(ceil_div(Dv,32), Hv, 1) [9,744 B]
// ----------------------------------------------------------------------------

struct GdnTreeWyParams {
    uint M;          // number of tree nodes (1..8)
    uint Hk;         // key/query heads (16)
    uint Hv;         // value heads (48)
    uint Dk;         // key dim (<= 128)
    uint Dv;         // value dim (128)
    uint v_stride;   // row stride of v_in in floats (C for qkv_conv, Hv*Dv for contiguous v)
    uint v_offset;   // base float offset of V in v_in (2*Hk*Dk for qkv_conv, 0 for contiguous v)
    uint slot_base;  // input row offset in q_in/k_in/v_in/g_in/beta_in (0 or 16)
    uint out_base;   // output row offset in y_out/u_out/gamma_out (usually 0)
    uint pad0;
    uint pad1;
    uint pad2;
    int  parent[8];  // parent[i] in {-1, 0..i-1} (topological order, -1 = root attached to state_in)
    uint mask[8];    // ancestor bitmask (bit j set iff j <=_T i); if mask[0]==0, auto-built from parent[]
};

struct GdnTreeWyCommitParams {
    uint   len;         // winning path length (0..192)
    uint   Hk;          // 16
    uint   Hv;          // 48
    uint   Dk;          // <= 128
    uint   Dv;          // 128
    uint   k_slot_base; // offset added to path[r] when reading k_in
    uint   u_slot_base; // offset added to path[r] when reading u_in & gamma_in
    uint   sr_salt;     // step/layer salt for unbiased BF16 SR commit
    ushort path[192];   // winning node indices [0..len-1], path[len-1] is winning leaf w
};

struct GdnTreeWy64Params {
    uint   M;          // number of tree nodes (1..64)
    uint   Hk;         // 16
    uint   Hv;         // 48
    uint   Dk;         // <= 128
    uint   Dv;         // 128
    uint   v_stride;   // C (for qkv_conv) or Hv*Dv (for contiguous v)
    uint   v_offset;   // 2*Hk*Dk (for qkv_conv) or 0 (for contiguous v)
    uint   slot_base;  // input row offset (usually 0)
    uint   out_base;   // output row offset (usually 0)
    uint   pad0;
    uint   pad1;
    uint   pad2;
    short  parent[64]; // parent[i] in {-1, 0..i-1} (matches WideDag::parent[0..63])
    ulong  mask64[64]; // ancestor bitmask (matches WideDag::mask64[i][0])
};

kernel void qwen_gdn_tree_wy_verify_m8(
    const device float*       q_in      [[buffer(0)]], // [M_tot, Hk, Dk] FP32
    const device float*       k_in      [[buffer(1)]], // [M_tot, Hk, Dk] FP32
    const device float*       v_in      [[buffer(2)]], // qkv_conv [M_tot, C] or contiguous [M_tot, Hv, Dv] FP32
    const device float*       g_in      [[buffer(3)]], // [M_tot, Hv] FP32
    const device float*       beta_in   [[buffer(4)]], // [M_tot, Hv] FP32
    const device ushort*      state_in  [[buffer(5)]], // [Hv, Dv, Dk] BF16 (read-only!)
    device float*             y_out     [[buffer(6)]], // [M_out, Hv, Dv] FP32
    device float*             u_out     [[buffer(7)]], // [M_out, Hv, Dv] FP32 (for Rank-L commit)
    device float2*            gamma_out [[buffer(8)]], // [M_out, Hv] (gamma, as_float(epoch))
    constant GdnTreeWyParams& p         [[buffer(9)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint dv_tg = tgid.x * 32u;
    const uint hv    = tgid.y;
    const uint n_m   = min(p.M, 8u);
    if (p.Hk == 0u || dv_tg >= p.Dv || hv >= p.Hv || n_m == 0u) return;

    const uint hk    = hv / (p.Hv / p.Hk);
    const uint dv_sg = dv_tg + sg * 8u;
    const uint qid   = lane >> 2;
    const uint fm    = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r  = dv_sg + fm;
    const bool dv_ok = (dv_r < p.Dv);

    // 4096*3 + 256*2 + 32*5 = 12,960 B <= 16,384 B (2 TGs/core!)
    threadgroup float sK[8][128];
    threadgroup float sQ[8][128];
    threadgroup float sW[8][128];
    threadgroup float sT[8][8];
    threadgroup float sM[8][8];
    threadgroup float sGamma[8];
    threadgroup float sBeta[8];
    threadgroup float sDec[8];
    threadgroup uint  sEpoch[8];
    threadgroup uint  sMask[8];

    // 1. Load K[0..7, 0..Dk-1] and Q[0..7, 0..Dk-1] (128 threads -> 1 column per thread across 8 nodes!)
    const uint dk = tid; // 0..127
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 8u; ++t) {
        if (t < n_m && dk < p.Dk) {
            const ulong off = ((ulong)(p.slot_base + t) * p.Hk + hk) * p.Dk + dk;
            sK[t][dk] = k_in[off];
            sQ[t][dk] = q_in[off];
        } else {
            sK[t][dk] = 0.0f;
            sQ[t][dk] = 0.0f;
        }
    }

    // Compute exact tree path cumulative (gamma, epoch, decay_init, mask) in tid == 0 (<= 8 steps!)
    if (tid == 0u) {
        const bool build_mask = (p.mask[0] == 0u);
        for (uint i = 0u; i < 8u; ++i) {
            if (i < n_m) {
                const ulong gi = (ulong)(p.slot_base + i) * p.Hv + hv;
                const float g  = g_in[gi];
                sBeta[i] = beta_in[gi];
                const int par = p.parent[i];
                const uint  par_ep = (par >= 0 && uint(par) < i) ? sEpoch[uint(par)] : 0u;
                const float par_gm = (par >= 0 && uint(par) < i) ? sGamma[uint(par)] : 0.0f;
                if (g > 1e-30f) {
                    sEpoch[i] = par_ep;
                    sGamma[i] = par_gm + log(g);
                } else {
                    sEpoch[i] = par_ep + 1u;
                    sGamma[i] = 0.0f;
                }
                sDec[i] = (sEpoch[i] == 0u) ? exp(sGamma[i]) : 0.0f;
                if (build_mask) {
                    uint pm = (par >= 0 && uint(par) < i) ? sMask[uint(par)] : 0u;
                    sMask[i] = pm | (1u << i);
                } else {
                    sMask[i] = p.mask[i];
                }
                if (tgid.x == 0u) {
                    gamma_out[(ulong)(p.out_base + i) * p.Hv + hv] = float2(sGamma[i], as_type<float>(sEpoch[i]));
                }
            } else {
                sBeta[i]  = 0.0f;
                sEpoch[i] = 0u;
                sGamma[i] = 0.0f;
                sDec[i]   = 0.0f;
                sMask[i]  = 1u << i;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. SG 0 computes 8x8 GK = K*K^T into sT; SG 1 computes 8x8 GQK = Q*K^T into sM (100% FP32 MMA!)
    if (sg == 0u) {
        simdgroup_float8x8 gk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < p.Dk; k0 += 8u) {
            simdgroup_float8x8 ka, kb;
            simdgroup_load(ka, &sK[0][k0], 128u);
            simdgroup_load(kb, &sK[0][k0], 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(gk, ka, kb, gk);
        }
        simdgroup_store(gk, &sT[0][0], 8u);
    } else if (sg == 1u) {
        simdgroup_float8x8 gqk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < p.Dk; k0 += 8u) {
            simdgroup_float8x8 qa, kb;
            simdgroup_load(qa, &sQ[0][k0], 128u);
            simdgroup_load(kb, &sK[0][k0], 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(gqk, qa, kb, gqk);
        }
        simdgroup_store(gqk, &sM[0][0], 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. SG 0 builds tree-masked M^T = Gamma^T (*) GQK in sM AND solves exact 8x8 T^T = (I + A^T)^{-1} in sT!
    if (sg == 0u) {
        const uint c = lane & 7u;
        float t_col[8];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) t_col[r] = (r == c) ? 1.0f : 0.0f;

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            const bool anc = (r < n_m) && (c < n_m) && (((sMask[r] >> c) & 1u) != 0u);
            const float gam = (anc && sEpoch[r] == sEpoch[c]) ? exp(sGamma[r] - sGamma[c]) : 0.0f;
            if (lane < 8u) {
                sM[r][c] = gam * sM[r][c];
            }
            const float lr = (lane < 8u)
                ? ((c < r) ? (sBeta[r] * gam * sT[r][c]) : ((c == r) ? 1.0f : 0.0f))
                : 0.0f;
            if (r == 0u) {
                if (lane < 8u) sT[0][c] = (c == 0u) ? 1.0f : 0.0f;
            } else {
                float sum = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < r; ++k) {
                    float l_rk = simd_shuffle(lr, k);
                    sum = fma(l_rk, t_col[k], sum);
                }
                if (lane < r) {
                    float val = -sum;
                    t_col[r] = val;
                    sT[r][lane] = val;
                } else if (lane < 8u) {
                    sT[r][c] = (c == r) ? 1.0f : 0.0f;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. All 128 threads compute W = T^T * diag(beta * decay_init) * K into sW[8][128] (1 col/thread!)
    {
        float ksc[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            ksc[j] = (j < n_m && dk < p.Dk) ? (sBeta[j] * sDec[j] * sK[j][dk]) : 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j <= i; ++j) {
                acc = fma(sT[i][j], ksc[j], acc);
            }
            sW[i][dk] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Stream read-only BF16 state_in ONCE through FP32 MMA to compute SW = S_0 W^T and SQ = S_0 Q^T!
    simdgroup_float8x8 SW = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 SQ = SW;
    const ulong st_row = ((ulong)hv * p.Dv + dv_r) * p.Dk;
    for (uint k0 = 0u; k0 < p.Dk; k0 += 8u) {
        const uint dk0 = k0 + fn;
        float e0 = 0.0f, e1 = 0.0f;
        if (dv_ok) {
            if (dk0 + 1u < p.Dk) {
                ushort2 b2 = *(const device ushort2*)(state_in + st_row + dk0);
                e0 = bf16_to_f32(b2.x);
                e1 = bf16_to_f32(b2.y);
            } else if (dk0 < p.Dk) {
                e0 = bf16_to_f32(state_in[st_row + dk0]);
            }
        }
        simdgroup_float8x8 s_tile, w_t, q_t;
        s_tile.thread_elements()[0] = e0;
        s_tile.thread_elements()[1] = e1;
        simdgroup_load(w_t, &sW[0][k0], 128u, ulong2(0, 0), true);
        simdgroup_load(q_t, &sQ[0][k0], 128u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(SW, s_tile, w_t, SW);
        simdgroup_multiply_accumulate(SQ, s_tile, q_t, SQ);
    }

    // 6. In-register 100% FP32 U^T = V^T diag(beta) (T^T)^T - SW and Y^T = SQ diag(decay_init) + U^T (M^T)^T
    const uint t0 = fn;
    const uint t1 = fn + 1u;
    const ulong v_ch = (ulong)p.v_offset + (ulong)hv * p.Dv + dv_r;
    simdgroup_float8x8 Vbeta_T;
    Vbeta_T.thread_elements()[0] = (dv_ok && t0 < n_m) ? (sBeta[t0] * v_in[(ulong)(p.slot_base + t0) * p.v_stride + v_ch]) : 0.0f;
    Vbeta_T.thread_elements()[1] = (dv_ok && t1 < n_m) ? (sBeta[t1] * v_in[(ulong)(p.slot_base + t1) * p.v_stride + v_ch]) : 0.0f;

    simdgroup_float8x8 U_tile, t_t, m_t;
    U_tile.thread_elements()[0] = -SW.thread_elements()[0];
    U_tile.thread_elements()[1] = -SW.thread_elements()[1];
    simdgroup_load(t_t, &sT[0][0], 8u, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(U_tile, Vbeta_T, t_t, U_tile);

    // Emit u_out[out_base + t, hv, dv]
    if (dv_ok) {
        if (t0 < n_m) u_out[((ulong)(p.out_base + t0) * p.Hv + hv) * p.Dv + dv_r] = U_tile.thread_elements()[0];
        if (t1 < n_m) u_out[((ulong)(p.out_base + t1) * p.Hv + hv) * p.Dv + dv_r] = U_tile.thread_elements()[1];
    }

    // Y^T = SQ * diag(decay_init) + U^T * (M^T)^T
    SQ.thread_elements()[0] *= sDec[t0];
    SQ.thread_elements()[1] *= sDec[t1];
    simdgroup_load(m_t, &sM[0][0], 8u, ulong2(0, 0), true);
    simdgroup_float8x8 Y_tile = SQ;
    simdgroup_multiply_accumulate(Y_tile, U_tile, m_t, Y_tile);

    if (dv_ok) {
        if (t0 < n_m) y_out[((ulong)(p.out_base + t0) * p.Hv + hv) * p.Dv + dv_r] = Y_tile.thread_elements()[0];
        if (t1 < n_m) y_out[((ulong)(p.out_base + t1) * p.Hv + hv) * p.Dv + dv_r] = Y_tile.thread_elements()[1];
    }
}

// Zero-Replay Rank-L GDN Commit: S_w = decay_w * S_0 + sum_{r=0..L-1} exp(gamma_w - gamma_{p_r}) * u_{p_r} * k_{p_r}^T
// Grid: (ceil_div(Dv, 32), Hv, 1), TG: (128, 1, 1), Static TG SRAM: 5,120 B (4 TGs/core!)
// Safe for in-place commit (state_in == state_out) and arbitrary L in [0, 192]!
kernel void qwen_gdn_tree_wy_commit(
    const device float*             k_in      [[buffer(0)]], // [M_k, Hk, Dk] FP32
    const device float*             u_in      [[buffer(1)]], // [M_u, Hv, Dv] FP32 (from verify_m8 or verify_m64)
    const device float2*            gamma_in  [[buffer(2)]], // [M_u, Hv] (gamma, as_float(epoch))
    const device ushort*            state_in  [[buffer(3)]], // [Hv, Dv, Dk] BF16
    device ushort*                  state_out [[buffer(4)]], // [Hv, Dv, Dk] BF16 (may alias state_in)
    constant GdnTreeWyCommitParams& p         [[buffer(5)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint  tid                                 [[thread_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]]
) {
    const uint dv_tg = tgid.x * 32u;
    const uint hv    = tgid.y;
    if (p.Hk == 0u || dv_tg >= p.Dv || hv >= p.Hv) return;

    const uint hk    = hv / (p.Hv / p.Hk);
    const uint dv_sg = dv_tg + sg * 8u;
    const uint qid   = lane >> 2;
    const uint fm    = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r  = dv_sg + fm;
    const bool dv_ok = (dv_r < p.Dv);
    const ulong st_row = ((ulong)hv * p.Dv + dv_r) * p.Dk;

    const uint L = min(p.len, 192u);
    if (L == 0u) {
        if (state_out != state_in && dv_ok) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                const uint dk0 = j * 8u + fn;
                if (dk0 + 1u < p.Dk) {
                    *(device ushort2*)(state_out + st_row + dk0) = *(const device ushort2*)(state_in + st_row + dk0);
                } else if (dk0 < p.Dk) {
                    state_out[st_row + dk0] = state_in[st_row + dk0];
                }
            }
        }
        return;
    }

    // 4,096 B + 1,024 B = 5,120 B (4 TGs/core!)
    threadgroup float sK[8][128];
    threadgroup float sU[32][8];

    const uint w_node  = uint(p.path[L - 1u]);
    const float2 gw    = gamma_in[(ulong)(p.u_slot_base + w_node) * p.Hv + hv];
    const float gamma_w = gw.x;
    const uint  epoch_w = as_type<uint>(gw.y);
    const float decay_base = (epoch_w == 0u) ? exp(gamma_w) : 0.0f;

    // Load S_0 into FP32 SG registers and apply base decay
    simdgroup_float8x8 S_reg[16];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) {
        const uint dk0 = j * 8u + fn;
        float e0 = 0.0f, e1 = 0.0f;
        if (dv_ok && decay_base != 0.0f) {
            if (dk0 + 1u < p.Dk) {
                ushort2 b2 = *(const device ushort2*)(state_in + st_row + dk0);
                e0 = bf16_to_f32(b2.x) * decay_base;
                e1 = bf16_to_f32(b2.y) * decay_base;
            } else if (dk0 < p.Dk) {
                e0 = bf16_to_f32(state_in[st_row + dk0]) * decay_base;
            }
        }
        S_reg[j].thread_elements()[0] = e0;
        S_reg[j].thread_elements()[1] = e1;
    }

    // Accumulate winning path in parallel rank-8 FP32 MMA strips
    const uint dk = tid; // 0..127
    for (uint r0 = 0u; r0 < L; r0 += 8u) {
        const uint nr = min(8u, L - r0);
        // Load sK[0..7][dk] = dec_r * k_{path[r0+r]}
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nr && dk < p.Dk) {
                const uint node = uint(p.path[r0 + r]);
                const float2 gr = gamma_in[(ulong)(p.u_slot_base + node) * p.Hv + hv];
                const float dec_r = (as_type<uint>(gr.y) == epoch_w) ? exp(gamma_w - gr.x) : 0.0f;
                sK[r][dk] = dec_r * k_in[((ulong)(p.k_slot_base + node) * p.Hk + hk) * p.Dk + dk];
            } else {
                sK[r][dk] = 0.0f;
            }
        }
        // Load sU[0..31][0..7] = u_{path[r0+r]} (128 threads x 2 elems = 256 elems)
        #pragma clang loop unroll(full)
        for (uint idx = tid; idx < 256u; idx += 128u) {
            const uint dv_l = idx >> 3;  // 0..31
            const uint r    = idx & 7u;  // 0..7
            const uint dv_g = dv_tg + dv_l;
            if (r < nr && dv_g < p.Dv) {
                const uint node = uint(p.path[r0 + r]);
                sU[dv_l][r] = u_in[((ulong)(p.u_slot_base + node) * p.Hv + hv) * p.Dv + dv_g];
            } else {
                sU[dv_l][r] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 u_tile;
        simdgroup_load(u_tile, &sU[sg * 8u][0], 8u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            if (j * 8u < p.Dk) {
                simdgroup_float8x8 k_tile;
                simdgroup_load(k_tile, &sK[0][j * 8u], 128u);
                simdgroup_multiply_accumulate(S_reg[j], u_tile, k_tile, S_reg[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Commit final S_reg to BF16 state_out using Wave-0 unbiased stochastic rounding
    uint sr_seed = p.sr_salt ^ (L * 0x9E3779B9u) ^ (w_node * 0x165667B1u) ^ (as_type<uint>(gamma_w) * 0xC2B2AE35u);
    if (p.Dk > 0u) {
        const uint k_probe = min(lane, p.Dk - 1u);
        sr_seed ^= as_type<uint>(k_in[((ulong)(p.k_slot_base + w_node) * p.Hk + hk) * p.Dk + k_probe]) * 0x27D4EB2Du;
    }
    if (dv_ok) {
        sr_seed ^= as_type<uint>(u_in[((ulong)(p.u_slot_base + w_node) * p.Hv + hv) * p.Dv + dv_r]) * 0x85EBCA6Bu;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const uint dk0 = j * 8u + fn;
            if (dk0 < p.Dk) {
                const uint cell_seed = sr_seed ^ (((hv * 131u + dv_r) * 257u + dk0) << 2u);
                const ushort4 b4 = f32x4_to_bf16x4_sr(
                    float4(S_reg[j].thread_elements()[0], S_reg[j].thread_elements()[1], 0.0f, 0.0f),
                    cell_seed);
                if (dk0 + 1u < p.Dk) {
                    *(device ushort2*)(state_out + st_row + dk0) = ushort2(b4.x, b4.y);
                } else {
                    state_out[st_row + dk0] = b4.x;
                }
            }
        }
    }
}

// WideDag::mask64 Tree-WY Stage 1 Factorizer (M <= 64, 100% FP32 inputs & workspace!)
// Grid: (Hv, 1, 1), TG: (128, 1, 1), Static TG SRAM: 15,360 B <= 16 KiB (2 TGs/core!)
// 1 TG per Hv head fills ALL 40 M4 Max cores (48 TGs vs 16 TGs) and scopes GK/GQK -> ZERO register spill!
kernel void qwen_gdn_tree_wy_factor_m64(
    const device float*         q_in           [[buffer(0)]], // [M_tot, Hk, Dk] FP32
    const device float*         k_in           [[buffer(1)]], // [M_tot, Hk, Dk] FP32
    const device float*         v_in           [[buffer(2)]], // qkv_conv [M_tot, C] or [M_tot, Hv, Dv] FP32
    const device float*         g_in           [[buffer(3)]], // [M_tot, Hv] FP32
    const device float*         beta_in        [[buffer(4)]], // [M_tot, Hv] FP32
    device float*               W_out          [[buffer(5)]], // [Hv, 64, Dk] FP32
    device float*               Utilde_out     [[buffer(6)]], // [Hv, 64, Dv] FP32
    device float*               M_out          [[buffer(7)]], // [Hv, 64, 64] FP32
    device float2*              gamma_out      [[buffer(8)]], // [M_out, Hv] (gamma, as_float(epoch))
    device float*               decay_init_out [[buffer(9)]], // [Hv, 64] FP32
    constant GdnTreeWy64Params& p              [[buffer(10)]],
    uint  hv                                   [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint  lane                                 [[thread_index_in_simdgroup]],
    uint  sg                                   [[simdgroup_index_in_threadgroup]]
) {
    const uint n_m = min(p.M, 64u);
    if (p.Hk == 0u || hv >= p.Hv || n_m == 0u) return;

    const uint ratio = p.Hv / p.Hk;
    const uint hk    = hv / ratio;

    // 14,336 B + 1,024 B = 15,360 B <= 16,384 B (2 TGs/core!)
    threadgroup float sBuf[3584];
    threadgroup float sGamma[64];
    threadgroup float sBeta[64];
    threadgroup float sDecayInit[64];
    threadgroup uint  sEpoch[64];

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    const uint ld_row       = tid >> 1;      // 0..63
    const uint ld_c0        = (tid & 1u) * 8u;
    const uint max_c8       = (sg + 1u) * 2u;
    const uint blk_row_base = (sg * (sg + 1u)) >> 1;

    threadgroup float* sBlk   = sBuf;
    threadgroup float* sTmp   = sBuf + 10u * 256u;
    threadgroup float* sStrip = sTmp;

    // Tree path cumulative (gamma, epoch, decay_init) for this hv head
    if (tid == 0u) {
        device float* di_out = decay_init_out + (ulong)hv * 64ul;
        for (uint i = 0u; i < 64u; ++i) {
            if (i < n_m) {
                const ulong gi = (ulong)(p.slot_base + i) * p.Hv + hv;
                const float g  = g_in[gi];
                sBeta[i] = beta_in[gi];
                const int par = int(p.parent[i]);
                const uint  par_ep = (par >= 0 && uint(par) < i) ? sEpoch[uint(par)] : 0u;
                const float par_gm = (par >= 0 && uint(par) < i) ? sGamma[uint(par)] : 0.0f;
                if (g > 1e-30f) {
                    sEpoch[i] = par_ep;
                    sGamma[i] = par_gm + log(g);
                } else {
                    sEpoch[i] = par_ep + 1u;
                    sGamma[i] = 0.0f;
                }
                const float di = (sEpoch[i] == 0u) ? exp(sGamma[i]) : 0.0f;
                sDecayInit[i] = di;
                di_out[i]     = di;
                gamma_out[(ulong)(p.out_base + i) * p.Hv + hv] = float2(sGamma[i], as_type<float>(sEpoch[i]));
            } else {
                sBeta[i]      = 0.0f;
                sEpoch[i]     = 0u;
                sGamma[i]     = 0.0f;
                sDecayInit[i] = 0.0f;
                di_out[i]     = 0.0f;
            }
        }
    }

    // Scoped GK/GQK + tree-masked matrix assembly so GK/GQK die BEFORE UT inversion -> ZERO register spill!
    {
        simdgroup_float8x8 GK[2][8];
        simdgroup_float8x8 GQK[2][8];
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                GK[r8][c8]  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                GQK[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        // Bank-conflict-free stride 20: 64*20*2 = 2,560 floats <= 3,584 floats!
        threadgroup float* sKf = sBuf;
        threadgroup float* sQf = sBuf + 64u * 20u;

        for (uint dk0 = 0u; dk0 < p.Dk; dk0 += 16u) {
            if (ld_row < n_m) {
                const ulong off = ((ulong)(p.slot_base + ld_row) * p.Hk + hk) * p.Dk + dk0 + ld_c0;
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 8u; ++d) {
                    bool ok = (dk0 + ld_c0 + d < p.Dk);
                    sKf[ld_row * 20u + ld_c0 + d] = ok ? k_in[off + d] : 0.0f;
                    sQf[ld_row * 20u + ld_c0 + d] = ok ? q_in[off + d] : 0.0f;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 8u; ++d) {
                    sKf[ld_row * 20u + ld_c0 + d] = 0.0f;
                    sQf[ld_row * 20u + ld_c0 + d] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 ka0, ka1, qa0, qa1;
                simdgroup_load(ka0, sKf + (sg * 16u + 0u) * 20u + kk, 20u);
                simdgroup_load(ka1, sKf + (sg * 16u + 8u) * 20u + kk, 20u);
                simdgroup_load(qa0, sQf + (sg * 16u + 0u) * 20u + kk, 20u);
                simdgroup_load(qa1, sQf + (sg * 16u + 8u) * 20u + kk, 20u);
                #pragma clang loop unroll(full)
                for (uint c8 = 0u; c8 < 8u; ++c8) {
                    if (c8 < max_c8) {
                        simdgroup_float8x8 kb;
                        simdgroup_load(kb, sKf + (c8 * 8u) * 20u + kk, 20u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(GK[0][c8],  ka0, kb, GK[0][c8]);
                        simdgroup_multiply_accumulate(GK[1][c8],  ka1, kb, GK[1][c8]);
                        simdgroup_multiply_accumulate(GQK[0][c8], qa0, kb, GQK[0][c8]);
                        simdgroup_multiply_accumulate(GQK[1][c8], qa1, kb, GQK[1][c8]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Fill tree-masked 10 lower-triangular blocks of (I + A^T) and write FP32 M_out[hv, 64, 64]
        device float* m_base = M_out + (ulong)hv * 4096ul;
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            const uint i = sg * 16u + r8 * 8u + fm;
            const float gi = sGamma[i];
            const uint  ei = sEpoch[i];
            const float bi = sBeta[i];
            const bool  i_ok = (i < n_m);
            const ulong msk_i = i_ok ? p.mask64[i] : 0ul;
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                const uint j0 = c8 * 8u + fn;
                const uint j1 = j0 + 1u;
                if (c8 < max_c8) {
                    const float gk0  = GK[r8][c8].thread_elements()[0];
                    const float gk1  = GK[r8][c8].thread_elements()[1];
                    const float gqk0 = GQK[r8][c8].thread_elements()[0];
                    const float gqk1 = GQK[r8][c8].thread_elements()[1];

                    const bool anc0 = i_ok && (j0 < n_m) && (((msk_i >> j0) & 1ul) != 0ul);
                    const bool anc1 = i_ok && (j1 < n_m) && (((msk_i >> j1) & 1ul) != 0ul);
                    const float gam0 = (anc0 && ei == sEpoch[j0]) ? exp(gi - sGamma[j0]) : 0.0f;
                    const float gam1 = (anc1 && ei == sEpoch[j1]) ? exp(gi - sGamma[j1]) : 0.0f;

                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(gam0 * gqk0, gam1 * gqk1);

                    const uint bc = c8 >> 1;
                    const uint lc = (c8 & 1u) * 8u + fn;
                    const uint lr = r8 * 8u + fm;
                    threadgroup float* dst_b = sBlk + (blk_row_base + bc) * 256u + lr * 16u + lc;
                    dst_b[0] = (j0 < i) ? (bi * gam0 * gk0) : ((j0 == i) ? 1.0f : 0.0f);
                    dst_b[1] = (j1 < i) ? (bi * gam1 * gk1) : ((j1 == i) ? 1.0f : 0.0f);
                } else {
                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(0.0f, 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Exact FP32 Recursive Block-Triangular UT Inversion
    qwen_gdn_wy_invert_ut64_f32(sBlk, sTmp, sg, lane);

    // Compute FP32 W_out = T^T * diag(beta * decay_init) * K
    device float* w_base = W_out + (ulong)hv * (64ul * p.Dk);
    for (uint d0 = 0u; d0 < p.Dk; d0 += 16u) {
        const float sc = (ld_row < n_m) ? (sBeta[ld_row] * sDecayInit[ld_row]) : 0.0f;
        const ulong koff = ((ulong)(p.slot_base + ld_row) * p.Hk + hk) * p.Dk + d0 + ld_c0;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) {
            bool ok = (ld_row < n_m) && (d0 + ld_c0 + d < p.Dk);
            sStrip[ld_row * 16u + ld_c0 + d] = ok ? (sc * k_in[koff + d]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 w00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 w01 = w00, w10 = w00, w11 = w00;
        for (uint bc = 0u; bc <= sg; ++bc) {
            const threadgroup float* Tblk = sBlk + (blk_row_base + bc) * 256u;
            const threadgroup float* Sblk = sStrip + (bc * 16u) * 16u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; k += 8u) {
                simdgroup_float8x8 t0, t1, s0, s1;
                simdgroup_load(t0, Tblk + 0u * 16u + k, 16u);
                simdgroup_load(t1, Tblk + 8u * 16u + k, 16u);
                simdgroup_load(s0, Sblk + k * 16u + 0u, 16u);
                simdgroup_load(s1, Sblk + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(w00, t0, s0, w00);
                simdgroup_multiply_accumulate(w01, t0, s1, w01);
                simdgroup_multiply_accumulate(w10, t1, s0, w10);
                simdgroup_multiply_accumulate(w11, t1, s1, w11);
            }
        }
        const uint r0 = sg * 16u + fm, r1 = sg * 16u + 8u + fm;
        const uint c0 = d0 + fn, c1 = d0 + 8u + fn;
        if (c0 + 1u < p.Dk) {
            *(device float2*)(w_base + (ulong)r0 * p.Dk + c0) = float2(w00.thread_elements()[0], w00.thread_elements()[1]);
            *(device float2*)(w_base + (ulong)r1 * p.Dk + c0) = float2(w10.thread_elements()[0], w10.thread_elements()[1]);
        } else if (c0 < p.Dk) {
            w_base[(ulong)r0 * p.Dk + c0] = w00.thread_elements()[0];
            w_base[(ulong)r1 * p.Dk + c0] = w10.thread_elements()[0];
        }
        if (c1 + 1u < p.Dk) {
            *(device float2*)(w_base + (ulong)r0 * p.Dk + c1) = float2(w01.thread_elements()[0], w01.thread_elements()[1]);
            *(device float2*)(w_base + (ulong)r1 * p.Dk + c1) = float2(w11.thread_elements()[0], w11.thread_elements()[1]);
        } else if (c1 < p.Dk) {
            w_base[(ulong)r0 * p.Dk + c1] = w01.thread_elements()[0];
            w_base[(ulong)r1 * p.Dk + c1] = w11.thread_elements()[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Compute FP32 Utilde_out = T^T * diag(beta) * V
    device float* ut_base = Utilde_out + (ulong)hv * (64ul * p.Dv);
    const ulong v_hv_off = (ulong)p.v_offset + (ulong)hv * p.Dv;
    for (uint d0 = 0u; d0 < p.Dv; d0 += 16u) {
        const float sc = (ld_row < n_m) ? sBeta[ld_row] : 0.0f;
        const ulong voff = (ulong)(p.slot_base + ld_row) * p.v_stride + v_hv_off + d0 + ld_c0;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) {
            bool ok = (ld_row < n_m) && (d0 + ld_c0 + d < p.Dv);
            sStrip[ld_row * 16u + ld_c0 + d] = ok ? (sc * v_in[voff + d]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u01 = u00, u10 = u00, u11 = u00;
        for (uint bc = 0u; bc <= sg; ++bc) {
            const threadgroup float* Tblk = sBlk + (blk_row_base + bc) * 256u;
            const threadgroup float* Sblk = sStrip + (bc * 16u) * 16u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; k += 8u) {
                simdgroup_float8x8 t0, t1, s0, s1;
                simdgroup_load(t0, Tblk + 0u * 16u + k, 16u);
                simdgroup_load(t1, Tblk + 8u * 16u + k, 16u);
                simdgroup_load(s0, Sblk + k * 16u + 0u, 16u);
                simdgroup_load(s1, Sblk + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(u00, t0, s0, u00);
                simdgroup_multiply_accumulate(u01, t0, s1, u01);
                simdgroup_multiply_accumulate(u10, t1, s0, u10);
                simdgroup_multiply_accumulate(u11, t1, s1, u11);
            }
        }
        const uint r0 = sg * 16u + fm, r1 = sg * 16u + 8u + fm;
        const uint c0 = d0 + fn, c1 = d0 + 8u + fn;
        if (c0 + 1u < p.Dv) {
            *(device float2*)(ut_base + (ulong)r0 * p.Dv + c0) = float2(u00.thread_elements()[0], u00.thread_elements()[1]);
            *(device float2*)(ut_base + (ulong)r1 * p.Dv + c0) = float2(u10.thread_elements()[0], u10.thread_elements()[1]);
        } else if (c0 < p.Dv) {
            ut_base[(ulong)r0 * p.Dv + c0] = u00.thread_elements()[0];
            ut_base[(ulong)r1 * p.Dv + c0] = u10.thread_elements()[0];
        }
        if (c1 + 1u < p.Dv) {
            *(device float2*)(ut_base + (ulong)r0 * p.Dv + c1) = float2(u01.thread_elements()[0], u01.thread_elements()[1]);
            *(device float2*)(ut_base + (ulong)r1 * p.Dv + c1) = float2(u11.thread_elements()[0], u11.thread_elements()[1]);
        } else if (c1 < p.Dv) {
            ut_base[(ulong)r0 * p.Dv + c1] = u01.thread_elements()[0];
            ut_base[(ulong)r1 * p.Dv + c1] = u11.thread_elements()[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// WideDag::mask64 Tree-WY Stage 2 Verify (M <= 64, 100% FP32 MMA, ZERO spill, ZERO transpose!)
// Grid: (ceil_div(Dv, 32), Hv, 1), TG: (128, 1, 1), Static TG SRAM: 8,960 B <= 16 KiB (2+ TGs/core!)
kernel void qwen_gdn_tree_wy_verify_m64(
    const device float*         q_in          [[buffer(0)]], // [M_tot, Hk, Dk] FP32
    const device float*         W_in          [[buffer(1)]], // [Hv, 64, Dk] FP32
    const device float*         Utilde_in     [[buffer(2)]], // [Hv, 64, Dv] FP32
    const device float*         M_in          [[buffer(3)]], // [Hv, 64, 64] FP32
    const device float*         decay_init_in [[buffer(4)]], // [Hv, 64] FP32
    const device ushort*        state_in      [[buffer(5)]], // [Hv, Dv, Dk] BF16 (read-only!)
    device float*               y_out         [[buffer(6)]], // [M_out, Hv, Dv] FP32
    device float*               u_out         [[buffer(7)]], // [M_out, Hv, Dv] FP32 (for Rank-L commit!)
    constant GdnTreeWy64Params& p             [[buffer(8)]],
    uint2 tgid                                [[threadgroup_position_in_grid]],
    uint  tid                                 [[thread_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]]
) {
    const uint dv_tg = tgid.x * 32u;
    const uint hv    = tgid.y;
    const uint n_m   = min(p.M, 64u);
    if (p.Hk == 0u || dv_tg >= p.Dv || hv >= p.Hv || n_m == 0u) return;

    const uint hk    = hv / (p.Hv / p.Hk);
    const uint dv_sg = dv_tg + sg * 8u;
    const uint qid   = lane >> 2;
    const uint fm    = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint dv_r  = dv_sg + fm;
    const bool dv_ok = (dv_r < p.Dv);

    // 32 * 68 * 4 = 8,704 B + 256 B = 8,960 B <= 16,384 B (pre-transposed -> ZERO transpose=true!)
    threadgroup float sBT[32][68];
    threadgroup float sDec[64];

    if (tid < 64u) sDec[tid] = decay_init_in[(ulong)hv * 64ul + tid];

    simdgroup_float8x8 S_reg[16];
    const ulong st_row = ((ulong)hv * p.Dv + dv_r) * p.Dk;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) {
        const uint dk0 = j * 8u + fn;
        float e0 = 0.0f, e1 = 0.0f;
        if (dv_ok) {
            if (dk0 + 1u < p.Dk) {
                ushort2 b2 = *(const device ushort2*)(state_in + st_row + dk0);
                e0 = bf16_to_f32(b2.x);
                e1 = bf16_to_f32(b2.y);
            } else if (dk0 < p.Dk) {
                e0 = bf16_to_f32(state_in[st_row + dk0]);
            }
        }
        S_reg[j].thread_elements()[0] = e0;
        S_reg[j].thread_elements()[1] = e1;
    }

    const uint ld_row = tid >> 1;
    const uint ld_c16 = (tid & 1u) * 16u;

    // 1. SW = S_0 @ W^T
    simdgroup_float8x8 U_reg[8];
    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) U_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device float* w_base = W_in + (ulong)hv * (64ul * p.Dk);
    #pragma clang loop unroll(full)
    for (uint sl = 0u; sl < 4u; ++sl) {
        if (sl * 32u < p.Dk) {
            const uint col_base = sl * 32u + ld_c16;
            const device float* wp = w_base + (ulong)ld_row * p.Dk + col_base;
            if (col_base + 16u <= p.Dk) {
                const device float4* w4 = (const device float4*)wp;
                float4 v0 = w4[0], v1 = w4[1], v2 = w4[2], v3 = w4[3];
                sBT[ld_c16 +  0u][ld_row] = v0.x; sBT[ld_c16 +  1u][ld_row] = v0.y;
                sBT[ld_c16 +  2u][ld_row] = v0.z; sBT[ld_c16 +  3u][ld_row] = v0.w;
                sBT[ld_c16 +  4u][ld_row] = v1.x; sBT[ld_c16 +  5u][ld_row] = v1.y;
                sBT[ld_c16 +  6u][ld_row] = v1.z; sBT[ld_c16 +  7u][ld_row] = v1.w;
                sBT[ld_c16 +  8u][ld_row] = v2.x; sBT[ld_c16 +  9u][ld_row] = v2.y;
                sBT[ld_c16 + 10u][ld_row] = v2.z; sBT[ld_c16 + 11u][ld_row] = v2.w;
                sBT[ld_c16 + 12u][ld_row] = v3.x; sBT[ld_c16 + 13u][ld_row] = v3.y;
                sBT[ld_c16 + 14u][ld_row] = v3.z; sBT[ld_c16 + 15u][ld_row] = v3.w;
            } else {
                for (uint d = 0u; d < 16u; ++d) sBT[ld_c16 + d][ld_row] = (col_base + d < p.Dk) ? wp[d] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kb = 0u; kb < 4u; ++kb) {
                #pragma clang loop unroll(full)
                for (uint tb = 0u; tb < 8u; ++tb) {
                    simdgroup_float8x8 w_t;
                    simdgroup_load(w_t, &sBT[kb * 8u][tb * 8u], 68u);
                    simdgroup_multiply_accumulate(U_reg[tb], S_reg[sl * 4u + kb], w_t, U_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. U^T = Utilde^T - SW -> store FP32 u_out
    const device float* ut_base = Utilde_in + (ulong)hv * (64ul * p.Dv);
    {
        const uint col_base = dv_tg + ld_c16;
        const device float* up = ut_base + (ulong)ld_row * p.Dv + col_base;
        if (col_base + 16u <= p.Dv) {
            const device float4* u4 = (const device float4*)up;
            float4 v0 = u4[0], v1 = u4[1], v2 = u4[2], v3 = u4[3];
            sBT[ld_c16 +  0u][ld_row] = v0.x; sBT[ld_c16 +  1u][ld_row] = v0.y;
            sBT[ld_c16 +  2u][ld_row] = v0.z; sBT[ld_c16 +  3u][ld_row] = v0.w;
            sBT[ld_c16 +  4u][ld_row] = v1.x; sBT[ld_c16 +  5u][ld_row] = v1.y;
            sBT[ld_c16 +  6u][ld_row] = v1.z; sBT[ld_c16 +  7u][ld_row] = v1.w;
            sBT[ld_c16 +  8u][ld_row] = v2.x; sBT[ld_c16 +  9u][ld_row] = v2.y;
            sBT[ld_c16 + 10u][ld_row] = v2.z; sBT[ld_c16 + 11u][ld_row] = v2.w;
            sBT[ld_c16 + 12u][ld_row] = v3.x; sBT[ld_c16 + 13u][ld_row] = v3.y;
            sBT[ld_c16 + 14u][ld_row] = v3.z; sBT[ld_c16 + 15u][ld_row] = v3.w;
        } else {
            for (uint d = 0u; d < 16u; ++d) sBT[ld_c16 + d][ld_row] = (col_base + d < p.Dv) ? up[d] : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) {
        simdgroup_float8x8 ut_f;
        simdgroup_load(ut_f, &sBT[sg * 8u][tb * 8u], 68u);
        const float u0 = ut_f.thread_elements()[0] - U_reg[tb].thread_elements()[0];
        const float u1 = ut_f.thread_elements()[1] - U_reg[tb].thread_elements()[1];
        U_reg[tb].thread_elements()[0] = u0;
        U_reg[tb].thread_elements()[1] = u1;
        if (dv_ok) {
            const uint t0 = tb * 8u + fn;
            const uint t1 = t0 + 1u;
            if (t0 < n_m) u_out[((ulong)(p.out_base + t0) * p.Hv + hv) * p.Dv + dv_r] = u0;
            if (t1 < n_m) u_out[((ulong)(p.out_base + t1) * p.Hv + hv) * p.Dv + dv_r] = u1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. SQ = S_0 @ Q^T
    simdgroup_float8x8 Y_reg[8];
    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) Y_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #pragma clang loop unroll(full)
    for (uint sl = 0u; sl < 4u; ++sl) {
        if (sl * 32u < p.Dk) {
            const uint col_base = sl * 32u + ld_c16;
            if (ld_row < n_m) {
                const device float* qp = q_in + ((ulong)(p.slot_base + ld_row) * p.Hk + hk) * p.Dk + col_base;
                if (col_base + 16u <= p.Dk) {
                    const device float4* q4 = (const device float4*)qp;
                    float4 v0 = q4[0], v1 = q4[1], v2 = q4[2], v3 = q4[3];
                    sBT[ld_c16 +  0u][ld_row] = v0.x; sBT[ld_c16 +  1u][ld_row] = v0.y;
                    sBT[ld_c16 +  2u][ld_row] = v0.z; sBT[ld_c16 +  3u][ld_row] = v0.w;
                    sBT[ld_c16 +  4u][ld_row] = v1.x; sBT[ld_c16 +  5u][ld_row] = v1.y;
                    sBT[ld_c16 +  6u][ld_row] = v1.z; sBT[ld_c16 +  7u][ld_row] = v1.w;
                    sBT[ld_c16 +  8u][ld_row] = v2.x; sBT[ld_c16 +  9u][ld_row] = v2.y;
                    sBT[ld_c16 + 10u][ld_row] = v2.z; sBT[ld_c16 + 11u][ld_row] = v2.w;
                    sBT[ld_c16 + 12u][ld_row] = v3.x; sBT[ld_c16 + 13u][ld_row] = v3.y;
                    sBT[ld_c16 + 14u][ld_row] = v3.z; sBT[ld_c16 + 15u][ld_row] = v3.w;
                } else {
                    for (uint d = 0u; d < 16u; ++d) sBT[ld_c16 + d][ld_row] = (col_base + d < p.Dk) ? qp[d] : 0.0f;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 16u; ++d) sBT[ld_c16 + d][ld_row] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kb = 0u; kb < 4u; ++kb) {
                #pragma clang loop unroll(full)
                for (uint tb = 0u; tb < 8u; ++tb) {
                    simdgroup_float8x8 q_t;
                    simdgroup_load(q_t, &sBT[kb * 8u][tb * 8u], 68u);
                    simdgroup_multiply_accumulate(Y_reg[tb], S_reg[sl * 4u + kb], q_t, Y_reg[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) {
        Y_reg[tb].thread_elements()[0] *= sDec[tb * 8u + fn];
        Y_reg[tb].thread_elements()[1] *= sDec[tb * 8u + fn + 1u];
    }

    // 4. Add tree-masked intra-tree output: Y^T += U^T @ M^T
    const device float* m_base = M_in + (ulong)hv * 4096ul;
    {
        const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + ld_c16);
        float4 v0 = m4[0], v1 = m4[1], v2 = m4[2], v3 = m4[3];
        sBT[ld_c16 +  0u][ld_row] = v0.x; sBT[ld_c16 +  1u][ld_row] = v0.y;
        sBT[ld_c16 +  2u][ld_row] = v0.z; sBT[ld_c16 +  3u][ld_row] = v0.w;
        sBT[ld_c16 +  4u][ld_row] = v1.x; sBT[ld_c16 +  5u][ld_row] = v1.y;
        sBT[ld_c16 +  6u][ld_row] = v1.z; sBT[ld_c16 +  7u][ld_row] = v1.w;
        sBT[ld_c16 +  8u][ld_row] = v2.x; sBT[ld_c16 +  9u][ld_row] = v2.y;
        sBT[ld_c16 + 10u][ld_row] = v2.z; sBT[ld_c16 + 11u][ld_row] = v2.w;
        sBT[ld_c16 + 12u][ld_row] = v3.x; sBT[ld_c16 + 13u][ld_row] = v3.y;
        sBT[ld_c16 + 14u][ld_row] = v3.z; sBT[ld_c16 + 15u][ld_row] = v3.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint jb = 0u; jb < 4u; ++jb) {
        #pragma clang loop unroll(full)
        for (uint tb = jb; tb < 8u; ++tb) {
            simdgroup_float8x8 m_t;
            simdgroup_load(m_t, &sBT[jb * 8u][tb * 8u], 68u);
            simdgroup_multiply_accumulate(Y_reg[tb], U_reg[jb], m_t, Y_reg[tb]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ld_row >= 32u) {
        const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + 32u + ld_c16);
        float4 v0 = m4[0], v1 = m4[1], v2 = m4[2], v3 = m4[3];
        sBT[ld_c16 +  0u][ld_row] = v0.x; sBT[ld_c16 +  1u][ld_row] = v0.y;
        sBT[ld_c16 +  2u][ld_row] = v0.z; sBT[ld_c16 +  3u][ld_row] = v0.w;
        sBT[ld_c16 +  4u][ld_row] = v1.x; sBT[ld_c16 +  5u][ld_row] = v1.y;
        sBT[ld_c16 +  6u][ld_row] = v1.z; sBT[ld_c16 +  7u][ld_row] = v1.w;
        sBT[ld_c16 +  8u][ld_row] = v2.x; sBT[ld_c16 +  9u][ld_row] = v2.y;
        sBT[ld_c16 + 10u][ld_row] = v2.z; sBT[ld_c16 + 11u][ld_row] = v2.w;
        sBT[ld_c16 + 12u][ld_row] = v3.x; sBT[ld_c16 + 13u][ld_row] = v3.y;
        sBT[ld_c16 + 14u][ld_row] = v3.z; sBT[ld_c16 + 15u][ld_row] = v3.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint jb = 0u; jb < 4u; ++jb) {
        #pragma clang loop unroll(full)
        for (uint tb = 4u + jb; tb < 8u; ++tb) {
            simdgroup_float8x8 m_t;
            simdgroup_load(m_t, &sBT[jb * 8u][tb * 8u], 68u);
            simdgroup_multiply_accumulate(Y_reg[tb], U_reg[4u + jb], m_t, Y_reg[tb]);
        }
    }

    if (dv_ok) {
        #pragma clang loop unroll(full)
        for (uint tb = 0u; tb < 8u; ++tb) {
            const uint t0 = tb * 8u + fn;
            const uint t1 = t0 + 1u;
            if (t0 < n_m) y_out[((ulong)(p.out_base + t0) * p.Hv + hv) * p.Dv + dv_r] = Y_reg[tb].thread_elements()[0];
            if (t1 < n_m) y_out[((ulong)(p.out_base + t1) * p.Hv + hv) * p.Dv + dv_r] = Y_reg[tb].thread_elements()[1];
        }
    }
}

// ----------------------------------------------------------------------------
// 14c. 12 KiB Occupancy-Optimized Prefill FlashAttention (Hier16, 12,288 B <= 16 KiB -> 2 TGs/core!)
//      - Drop-in Grid=(gqa, Hkv*(M_pad/64), 1), TG=(256, 1, 1) (8 SGs), identical FullAttnParams & bindings!
//      - BQ=64, BK=16 (divides 32-tok Radix KV page cleanly -> 1 page lookup/tile!), STR=264 (0 bank conflicts!),
//        CHUNK_K=512:
//        * Static TG SRAM = sKV[16][264] (8,448 B) + sP[64][20] (2,560 B) + 5*64f (1,280 B) = 12,288 B (46% smaller
//          than hier's 22,784 B -> 2 TGs/core on Apple Silicon!).
//        * Keeps 4:1 PV vm reuse (O0..O3[8]) and low register footprint so 2 TGs/core actually activates!
//        * Preserves Wave-0 FP32 QK^T accumulators, CHUNK_K=512 FP32 flush, and al==0 zero-guard!
// ----------------------------------------------------------------------------

template<int KV_BITS>
__attribute__((always_inline)) inline void qwen_hier16_ld256(
    threadgroup half (&sKV)[16][264],
    const device uchar* kv,
    const device half2* sb,
    uint kb, uint tile_k, uint kr, uint ch, uint Hkv, uint hkv
) {
    threadgroup half4* dst = (threadgroup half4*)(&sKV[kr][ch * 16u]);
    if (kr < tile_k) {
        ulong row = (ulong)(kb + kr) * Hkv + hkv;
        if (KV_BITS == 16) {
            const device uint4* hp = (const device uint4*)(kv + row * 512ul + ch * 32u);
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(&sKV[kr][ch * 16u]);
            dst_u4[0] = hp[0]; dst_u4[1] = hp[1];
        } else if (KV_BITS == 8) {
            half2 s = sb[row * 4ul + (ch >> 2)];
            half4 hs = half4(s.x), hb = half4(s.y);
            uint4 u = *(const device uint4*)(kv + row * 256ul + ch * 16u);
            dst[0] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
            dst[1] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
            dst[2] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
            dst[3] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
        } else {
            uint grp64 = ch >> 2;
            uint q8    = ch & 3u;
            half2 s = sb[row * 4ul + grp64];
            half4 hs = half4(s.x), hb = half4(s.y);
            uint2 u = *(const device uint2*)(kv + row * 128ul + grp64 * 32u + q8 * 8u);
            threadgroup half4* dst_lo = (threadgroup half4*)(&sKV[kr][grp64 * 64u + q8 * 8u]);
            threadgroup half4* dst_hi = dst_lo + 8u;
            uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
            dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
            dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
            dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
            dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
        }
    } else {
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(&sKV[kr][ch * 16u]);
        dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u);
    }
}

template<int KV_BITS>
__attribute__((always_inline)) inline void qwen_hier16_ld256_paged(
    threadgroup half (&sKV)[16][264],
    const device uchar* slab_kv,
    const device half2* slab_sb,
    uint pg_in_slab, uint sub_k, uint tile_k, uint kr, uint ch, uint Hkv, uint hkv
) {
    threadgroup half4* dst = (threadgroup half4*)(&sKV[kr][ch * 16u]);
    if (kr < tile_k) {
        ulong row = ((ulong)pg_in_slab * Hkv + hkv) * 32ul + (sub_k + kr);
        if (KV_BITS == 16) {
            const device uint4* hp = (const device uint4*)(slab_kv + row * 512ul + ch * 32u);
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(&sKV[kr][ch * 16u]);
            dst_u4[0] = hp[0]; dst_u4[1] = hp[1];
        } else if (KV_BITS == 8) {
            half2 s = slab_sb[row * 4ul + (ch >> 2)];
            half4 hs = half4(s.x), hb = half4(s.y);
            uint4 u = *(const device uint4*)(slab_kv + row * 256ul + ch * 16u);
            dst[0] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
            dst[1] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
            dst[2] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
            dst[3] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
        } else {
            uint grp64 = ch >> 2;
            uint q8    = ch & 3u;
            half2 s = slab_sb[row * 4ul + grp64];
            half4 hs = half4(s.x), hb = half4(s.y);
            uint2 u = *(const device uint2*)(slab_kv + row * 128ul + grp64 * 32u + q8 * 8u);
            threadgroup half4* dst_lo = (threadgroup half4*)(&sKV[kr][grp64 * 64u + q8 * 8u]);
            threadgroup half4* dst_hi = dst_lo + 8u;
            uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
            dst_lo[0] = fma(half4(b0 & uchar4(0x0Fu)), hs, hb);
            dst_lo[1] = fma(half4(b1 & uchar4(0x0Fu)), hs, hb);
            dst_hi[0] = fma(half4(b0 >> uchar4(4u)),   hs, hb);
            dst_hi[1] = fma(half4(b1 >> uchar4(4u)),   hs, hb);
        }
    } else {
        threadgroup uint4* dst_u4 = (threadgroup uint4*)(&sKV[kr][ch * 16u]);
        dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u);
    }
}

template<int KV_BITS>
inline void qwen_gqa_prefill_flash_hier16_impl(
    const device half*   q_h,
    const device float*  gate,
    const device uchar*  k_cache,
    const device uchar*  v_cache,
    const device half2*  k_sb,
    const device half2*  v_sb,
    device half*         out,
    device float*        o_f32,
    constant FullAttnParams& p,
    uint2 tgid, uint tid, uint lane, uint sg,
    threadgroup half  (&sKV)[16][264],
    threadgroup half  (&sP)[64][20],
    threadgroup float (&sA)[64],
    threadgroup float (&sMg)[64],
    threadgroup float (&sLg)[64],
    threadgroup float (&sAg)[64],
    threadgroup float (&sAc)[64]
) {
    constexpr uint BQ = 64u, BK = 16u, STR = 264u, CHUNK_K = 512u;
    if (p.Hkv == 0u) return;
    uint gqa = p.Hq / p.Hkv;
    uint n_qt64 = (p.M + BQ - 1u) / BQ;
    uint M_pad = n_qt64 * BQ;
    uint qt64 = tgid.y % n_qt64, hkv = tgid.y / n_qt64;
    bool use_gqa2 = ((gqa & 1u) == 0u);
    uint h0, t0;
    if (use_gqa2) {
        uint pair_idx = tgid.x >> 1;
        uint sub_q    = tgid.x & 1u;
        h0 = hkv * gqa + pair_idx * 2u;
        t0 = qt64 * 64u + sub_q * 32u;
    } else {
        h0 = hkv * gqa + tgid.x;
        t0 = qt64 * 64u;
    }
    if (tgid.x >= gqa || hkv >= p.Hkv || t0 >= p.M) return;

    uint qh = sg >> 2, dq = sg & 3u;
    uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 64u) { sMg[tid] = -INFINITY; sLg[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_h  = use_gqa2 ? (h0 + qh) : h0;
    uint my_qt = use_gqa2 ? (dq * 8u) : (sg * 8u);
    uint my_r  = sg * 8u + fm;
    uint my_rt = my_qt + fm;
    const device half* qp_qk = q_h + ((ulong)my_h * M_pad + t0 + my_qt) * 256ul;

    const uint Q_SPAN = use_gqa2 ? 32u : 64u;
    uint max_kv = p.pos + min(t0 + Q_SPAN, p.M);
    uint kr = tid >> 4, ch = tid & 15u;

    bool first_chunk = true;
    for (uint kb_c = 0u; kb_c < max_kv; kb_c += CHUNK_K) {
        uint kb_c_end = min(max_kv, kb_c + CHUNK_K);

        simdgroup_half8x8 O0[8], O1[8], O2[8], O3[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            O0[j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            O1[j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            O2[j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            O3[j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
        }
        float m_r = -INFINITY, l_r = 0.0f;

        for (uint kb = kb_c; kb < kb_c_end; kb += BK) {
            uint tile_k = min(BK, kb_c_end - kb);

            // Phase 1: Load 16x256 K tile into bank-conflict-free sKV[16][264]
            qwen_hier16_ld256<KV_BITS>(sKV, k_cache, k_sb, kb, tile_k, kr, ch, p.Hkv, hkv);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase 2: 1x2 FP32 QK^T (Wave-0 FP32 accumulators!)
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0;
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 256u; kk += 8u) {
                simdgroup_half8x8 qa, k0, k1;
                simdgroup_load(qa, qp_qk + kk, 256u);
                simdgroup_load(k0, &sKV[0][kk], STR, ulong2(0, 0), true);
                simdgroup_load(k1, &sKV[8][kk], STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qa, k0, s0);
                simdgroup_multiply_accumulate(s1, qa, k1, s1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase 3: Load V concurrent with in-register 4-lane online softmax -> sP[64][20]
            qwen_hier16_ld256<KV_BITS>(sKV, v_cache, v_sb, kb, tile_k, kr, ch, p.Hkv, hkv);

            bool interior = (kb + BK <= p.pos + t0);
            float v0 = s0.thread_elements()[0], v1 = s0.thread_elements()[1];
            float v2 = s1.thread_elements()[0], v3 = s1.thread_elements()[1];

            if (interior) {
                float lm = max(max(v0, v1), max(v2, v3));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
                float p0 = finite_m ? exp2(v0 - mn) : 0.0f, p1 = finite_m ? exp2(v1 - mn) : 0.0f;
                float p2 = finite_m ? exp2(v2 - mn) : 0.0f, p3 = finite_m ? exp2(v3 - mn) : 0.0f;
                float ls = (p0 + p1) + (p2 + p3);
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u + fn]) = half2(p2, p3);
                if (fn == 0u) sA[my_r] = al;
            } else {
                uint gt = t0 + my_rt;
                bool tok_ok = (gt < p.M);
                uint lim = tok_ok ? min(tile_k, (p.pos + gt >= kb) ? (p.pos + gt - kb + 1u) : 0u) : 0u;
                bool ok0 = (0u + fn < lim), ok1 = (1u + fn < lim);
                bool ok2 = (8u + fn < lim), ok3 = (9u + fn < lim);
                if (!ok0) v0 = -INFINITY; if (!ok1) v1 = -INFINITY;
                if (!ok2) v2 = -INFINITY; if (!ok3) v3 = -INFINITY;
                float lm = max(max(v0, v1), max(v2, v3));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
                float p0 = (ok0 && finite_m) ? exp2(v0 - mn) : 0.0f, p1 = (ok1 && finite_m) ? exp2(v1 - mn) : 0.0f;
                float p2 = (ok2 && finite_m) ? exp2(v2 - mn) : 0.0f, p3 = (ok3 && finite_m) ? exp2(v3 - mn) : 0.0f;
                float ls = (p0 + p1) + (p2 + p3);
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u + fn]) = half2(p2, p3);
                if (fn == 0u) sA[my_r] = al;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase 4: Wave-0 FP32 rescale (al==0 zero-guard!) + 4:1 vm-reuse PV!
            uint rb = qh * 32u;
            float a0 = sA[rb + 0u + fm], a1 = sA[rb + 8u + fm], a2 = sA[rb + 16u + fm], a3 = sA[rb + 24u + fm];
            if (simd_any((a0 != 1.0f) || (a1 != 1.0f) || (a2 != 1.0f) || (a3 != 1.0f))) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    O0[j].thread_elements()[0] = (a0 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O0[j].thread_elements()[0]) * a0);
                    O0[j].thread_elements()[1] = (a0 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O0[j].thread_elements()[1]) * a0);
                    O1[j].thread_elements()[0] = (a1 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O1[j].thread_elements()[0]) * a1);
                    O1[j].thread_elements()[1] = (a1 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O1[j].thread_elements()[1]) * a1);
                    O2[j].thread_elements()[0] = (a2 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O2[j].thread_elements()[0]) * a2);
                    O2[j].thread_elements()[1] = (a2 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O2[j].thread_elements()[1]) * a2);
                    O3[j].thread_elements()[0] = (a3 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O3[j].thread_elements()[0]) * a3);
                    O3[j].thread_elements()[1] = (a3 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O3[j].thread_elements()[1]) * a3);
                }
            }
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_half8x8 pm0, pm1, pm2, pm3;
                simdgroup_load(pm0, &sP[rb + 0u][kk],  20u);
                simdgroup_load(pm1, &sP[rb + 8u][kk],  20u);
                simdgroup_load(pm2, &sP[rb + 16u][kk], 20u);
                simdgroup_load(pm3, &sP[rb + 24u][kk], 20u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    simdgroup_half8x8 vm;
                    simdgroup_load(vm, &sKV[kk][dq * 64u + 8u * j], STR);
                    simdgroup_multiply_accumulate(O0[j], pm0, vm, O0[j]);
                    simdgroup_multiply_accumulate(O1[j], pm1, vm, O1[j]);
                    simdgroup_multiply_accumulate(O2[j], pm2, vm, O2[j]);
                    simdgroup_multiply_accumulate(O3[j], pm3, vm, O3[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (fn == 0u) {
            float mg = sMg[my_r], lg = sLg[my_r], mn = max(mg, m_r);
            float ag = (mg == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(mg - mn);
            float ac = (m_r == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m_r - mn);
            sMg[my_r] = mn;
            sLg[my_r] = fma(lg, ag, l_r * ac);
            sAg[my_r] = ag;
            sAc[my_r] = ac;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_last_chunk = (kb_c_end >= max_kv);
        uint rb = qh * 32u;
        uint hh = use_gqa2 ? (h0 + qh) : h0;
        uint tb = use_gqa2 ? t0 : (t0 + rb);
        qwen_hier_flush_qsub(O0, rb +  0u + fm, tb +  0u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O1, rb +  8u + fm, tb +  8u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O2, rb + 16u + fm, tb + 16u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O3, rb + 24u + fm, tb + 24u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        first_chunk = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template<int KV_BITS>
inline void qwen_gqa_prefill_flash_hier16_paged_impl(
    const device half*      q_h,
    const device float*     gate,
    constant KvSlabTableRO& slabs,
    const device uint*      phys_page_table,
    device half*            out,
    device float*           o_f32,
    constant FullAttnParams& p,
    uint2 tgid, uint tid, uint lane, uint sg,
    threadgroup half  (&sKV)[16][264],
    threadgroup half  (&sP)[64][20],
    threadgroup float (&sA)[64],
    threadgroup float (&sMg)[64],
    threadgroup float (&sLg)[64],
    threadgroup float (&sAg)[64],
    threadgroup float (&sAc)[64]
) {
    constexpr uint BQ = 64u, BK = 16u, STR = 264u, CHUNK_K = 512u;
    if (p.Hkv == 0u) return;
    uint gqa = p.Hq / p.Hkv;
    uint n_qt64 = (p.M + BQ - 1u) / BQ;
    uint M_pad = n_qt64 * BQ;
    uint qt64 = tgid.y % n_qt64, hkv = tgid.y / n_qt64;
    bool use_gqa2 = ((gqa & 1u) == 0u);
    uint h0, t0;
    if (use_gqa2) {
        uint pair_idx = tgid.x >> 1;
        uint sub_q    = tgid.x & 1u;
        h0 = hkv * gqa + pair_idx * 2u;
        t0 = qt64 * 64u + sub_q * 32u;
    } else {
        h0 = hkv * gqa + tgid.x;
        t0 = qt64 * 64u;
    }
    if (tgid.x >= gqa || hkv >= p.Hkv || t0 >= p.M) return;

    uint qh = sg >> 2, dq = sg & 3u;
    uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    if (tid < 64u) { sMg[tid] = -INFINITY; sLg[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_h  = use_gqa2 ? (h0 + qh) : h0;
    uint my_qt = use_gqa2 ? (dq * 8u) : (sg * 8u);
    uint my_r  = sg * 8u + fm;
    uint my_rt = my_qt + fm;
    const device half* qp_qk = q_h + ((ulong)my_h * M_pad + t0 + my_qt) * 256ul;

    const uint Q_SPAN = use_gqa2 ? 32u : 64u;
    uint max_kv = p.pos + min(t0 + Q_SPAN, p.M);
    uint kr = tid >> 4, ch = tid & 15u;

    bool first_chunk = true;
    for (uint kb_c = 0u; kb_c < max_kv; kb_c += CHUNK_K) {
        uint kb_c_end = min(max_kv, kb_c + CHUNK_K);

        simdgroup_half8x8 O0[8], O1[8], O2[8], O3[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            O0[j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            O1[j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            O2[j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
            O3[j] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
        }
        float m_r = -INFINITY, l_r = 0.0f;

        for (uint kb = kb_c; kb < kb_c_end; kb += BK) {
            uint tile_k   = min(BK, kb_c_end - kb);
            uint pt_entry = phys_page_table[kb >> 5];
            uint sidx     = (pt_entry >> 16) & 15u;
            uint pg_s     = pt_entry & 0xFFFFu;
            uint sub_k    = kb & 16u;

            qwen_hier16_ld256_paged<KV_BITS>(sKV, slabs.k_slab[sidx], slabs.ks_slab[sidx], pg_s, sub_k, tile_k, kr, ch, p.Hkv, hkv);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), s1 = s0;
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 256u; kk += 8u) {
                simdgroup_half8x8 qa, k0, k1;
                simdgroup_load(qa, qp_qk + kk, 256u);
                simdgroup_load(k0, &sKV[0][kk], STR, ulong2(0, 0), true);
                simdgroup_load(k1, &sKV[8][kk], STR, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qa, k0, s0);
                simdgroup_multiply_accumulate(s1, qa, k1, s1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            qwen_hier16_ld256_paged<KV_BITS>(sKV, slabs.v_slab[sidx], slabs.vs_slab[sidx], pg_s, sub_k, tile_k, kr, ch, p.Hkv, hkv);

            bool interior = (kb + BK <= p.pos + t0);
            float v0 = s0.thread_elements()[0], v1 = s0.thread_elements()[1];
            float v2 = s1.thread_elements()[0], v3 = s1.thread_elements()[1];

            if (interior) {
                float lm = max(max(v0, v1), max(v2, v3));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
                float p0 = finite_m ? exp2(v0 - mn) : 0.0f, p1 = finite_m ? exp2(v1 - mn) : 0.0f;
                float p2 = finite_m ? exp2(v2 - mn) : 0.0f, p3 = finite_m ? exp2(v3 - mn) : 0.0f;
                float ls = (p0 + p1) + (p2 + p3);
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u + fn]) = half2(p2, p3);
                if (fn == 0u) sA[my_r] = al;
            } else {
                uint gt = t0 + my_rt;
                bool tok_ok = (gt < p.M);
                uint lim = tok_ok ? min(tile_k, (p.pos + gt >= kb) ? (p.pos + gt - kb + 1u) : 0u) : 0u;
                bool ok0 = (0u + fn < lim), ok1 = (1u + fn < lim);
                bool ok2 = (8u + fn < lim), ok3 = (9u + fn < lim);
                if (!ok0) v0 = -INFINITY; if (!ok1) v1 = -INFINITY;
                if (!ok2) v2 = -INFINITY; if (!ok3) v3 = -INFINITY;
                float lm = max(max(v0, v1), max(v2, v3));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
                bool finite_m = (mn != -INFINITY);
                float p0 = (ok0 && finite_m) ? exp2(v0 - mn) : 0.0f, p1 = (ok1 && finite_m) ? exp2(v1 - mn) : 0.0f;
                float p2 = (ok2 && finite_m) ? exp2(v2 - mn) : 0.0f, p3 = (ok3 && finite_m) ? exp2(v3 - mn) : 0.0f;
                float ls = (p0 + p1) + (p2 + p3);
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u + fn]) = half2(p2, p3);
                if (fn == 0u) sA[my_r] = al;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint rb = qh * 32u;
            float a0 = sA[rb + 0u + fm], a1 = sA[rb + 8u + fm], a2 = sA[rb + 16u + fm], a3 = sA[rb + 24u + fm];
            if (simd_any((a0 != 1.0f) || (a1 != 1.0f) || (a2 != 1.0f) || (a3 != 1.0f))) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    O0[j].thread_elements()[0] = (a0 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O0[j].thread_elements()[0]) * a0);
                    O0[j].thread_elements()[1] = (a0 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O0[j].thread_elements()[1]) * a0);
                    O1[j].thread_elements()[0] = (a1 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O1[j].thread_elements()[0]) * a1);
                    O1[j].thread_elements()[1] = (a1 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O1[j].thread_elements()[1]) * a1);
                    O2[j].thread_elements()[0] = (a2 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O2[j].thread_elements()[0]) * a2);
                    O2[j].thread_elements()[1] = (a2 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O2[j].thread_elements()[1]) * a2);
                    O3[j].thread_elements()[0] = (a3 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O3[j].thread_elements()[0]) * a3);
                    O3[j].thread_elements()[1] = (a3 == 0.0f) ? 0.0h : f32_to_f16_clamped(float(O3[j].thread_elements()[1]) * a3);
                }
            }
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_half8x8 pm0, pm1, pm2, pm3;
                simdgroup_load(pm0, &sP[rb + 0u][kk],  20u);
                simdgroup_load(pm1, &sP[rb + 8u][kk],  20u);
                simdgroup_load(pm2, &sP[rb + 16u][kk], 20u);
                simdgroup_load(pm3, &sP[rb + 24u][kk], 20u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    simdgroup_half8x8 vm;
                    simdgroup_load(vm, &sKV[kk][dq * 64u + 8u * j], STR);
                    simdgroup_multiply_accumulate(O0[j], pm0, vm, O0[j]);
                    simdgroup_multiply_accumulate(O1[j], pm1, vm, O1[j]);
                    simdgroup_multiply_accumulate(O2[j], pm2, vm, O2[j]);
                    simdgroup_multiply_accumulate(O3[j], pm3, vm, O3[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (fn == 0u) {
            float mg = sMg[my_r], lg = sLg[my_r], mn = max(mg, m_r);
            float ag = (mg == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(mg - mn);
            float ac = (m_r == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(m_r - mn);
            sMg[my_r] = mn;
            sLg[my_r] = fma(lg, ag, l_r * ac);
            sAg[my_r] = ag;
            sAc[my_r] = ac;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_last_chunk = (kb_c_end >= max_kv);
        uint rb = qh * 32u;
        uint hh = use_gqa2 ? (h0 + qh) : h0;
        uint tb = use_gqa2 ? t0 : (t0 + rb);
        qwen_hier_flush_qsub(O0, rb +  0u + fm, tb +  0u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O1, rb +  8u + fm, tb +  8u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O2, rb + 16u + fm, tb + 16u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        qwen_hier_flush_qsub(O3, rb + 24u + fm, tb + 24u + fm, hh, dq, fn, first_chunk, is_last_chunk, p, gate, out, o_f32, sLg, sAg, sAc);
        first_chunk = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen_gqa_prefill_flash_hier16_f16_f16(
    const device half*  q_h   [[buffer(0)]], const device float* gate [[buffer(1)]],
    const device half*  kc    [[buffer(2)]], const device half*  vc   [[buffer(3)]],
    device half*        out   [[buffer(4)]], device float*       of32 [[buffer(5)]],
    constant FullAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[16][264], sP[64][20];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier16_impl<16>(q_h, gate, (const device uchar*)kc, (const device uchar*)vc, nullptr, nullptr, out, of32, p, tgid, tid, lane, sg,
                                           sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier16_q8_f16(
    const device half*   q_h   [[buffer(0)]], const device float*  gate [[buffer(1)]],
    const device uchar*  kc    [[buffer(2)]], const device uchar*  vc   [[buffer(3)]],
    const device half2*  ksb   [[buffer(4)]], const device half2*  vsb  [[buffer(5)]],
    device half*         out   [[buffer(6)]], device float*        of32 [[buffer(7)]],
    constant FullAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[16][264], sP[64][20];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier16_impl<8>(q_h, gate, kc, vc, ksb, vsb, out, of32, p, tgid, tid, lane, sg,
                                          sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier16_q4_f16(
    const device half*   q_h   [[buffer(0)]], const device float*  gate [[buffer(1)]],
    const device uchar*  kc    [[buffer(2)]], const device uchar*  vc   [[buffer(3)]],
    const device half2*  ksb   [[buffer(4)]], const device half2*  vsb  [[buffer(5)]],
    device half*         out   [[buffer(6)]], device float*        of32 [[buffer(7)]],
    constant FullAttnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[16][264], sP[64][20];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier16_impl<4>(q_h, gate, kc, vc, ksb, vsb, out, of32, p, tgid, tid, lane, sg,
                                          sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier16_paged_f16_f16(
    const device half*      q_h             [[buffer(0)]],
    const device float*     gate            [[buffer(1)]],
    constant KvSlabTableRO& slabs           [[buffer(2)]],
    const device uint*      phys_page_table [[buffer(3)]],
    device half*            out             [[buffer(4)]],
    device float*           of32            [[buffer(5)]],
    constant FullAttnParams& p              [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[16][264], sP[64][20];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier16_paged_impl<16>(q_h, gate, slabs, phys_page_table, out, of32, p, tgid, tid, lane, sg,
                                                 sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier16_paged_q8_f16(
    const device half*      q_h             [[buffer(0)]],
    const device float*     gate            [[buffer(1)]],
    constant KvSlabTableRO& slabs           [[buffer(2)]],
    const device uint*      phys_page_table [[buffer(3)]],
    device half*            out             [[buffer(4)]],
    device float*           of32            [[buffer(5)]],
    constant FullAttnParams& p              [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[16][264], sP[64][20];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier16_paged_impl<8>(q_h, gate, slabs, phys_page_table, out, of32, p, tgid, tid, lane, sg,
                                                sKV, sP, sA, sMg, sLg, sAg, sAc);
}

kernel void qwen_gqa_prefill_flash_hier16_paged_q4_f16(
    const device half*      q_h             [[buffer(0)]],
    const device float*     gate            [[buffer(1)]],
    constant KvSlabTableRO& slabs           [[buffer(2)]],
    const device uint*      phys_page_table [[buffer(3)]],
    device half*            out             [[buffer(4)]],
    device float*           of32            [[buffer(5)]],
    constant FullAttnParams& p              [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sKV[16][264], sP[64][20];
    threadgroup float sA[64], sMg[64], sLg[64], sAg[64], sAc[64];
    qwen_gqa_prefill_flash_hier16_paged_impl<4>(q_h, gate, slabs, phys_page_table, out, of32, p, tgid, tid, lane, sg,
                                                sKV, sP, sA, sMg, sLg, sAg, sAc);
}

// ----------------------------------------------------------------------------
// 14d. Fused ANE Conv4D Direct MTLBuffer Vectorized Kernels (Zero texture2d!)
//      Matches AneMlpEngine::output_mtl_buffer / input_mtl_buffer layout (src/ane_mlp.hpp):
//        conv4d=true: elem(tok, ch) = buf[ch * row_stride_elems + tok]  (row_stride_elems % 32 == 0)
//      - qwen_ane_add_rmsnorm_conv4d_buf:
//          Grid=(ceil_div(M, 8), 1, 1), TG=(256, 1, 1), Static TG SRAM=256 B
//          Fuses 16B uint4 (half8) vectorized conv4d read + residual add + RMSNorm -> FP16 normed!
//          Eliminates 2B texture2d copies, 8x norm_w reloads, and 126 barriers/chunk!
//      - qwen_ane_pack_conv4d_buf:
//          Grid=(ceil_div(PW, 32), ceil_div(block_rows, 32), 1), TG=(256, 1, 1), Static TG SRAM=2,112 B
//          32x32 SRAM transpose + 16B uint4 (half8) vectorized stores into IOSurface MTLBuffer!
//      - qwen_rmsnorm_ane_prep_buf_f16:
//          Grid=(M, 1, 1), TG=(256, 1, 1) — drop-in buffer replacement for qwen_rmsnorm_ane_prep_f16!
// ----------------------------------------------------------------------------

struct AneBufAddNormParams {
    uint  M;            // active tokens in this sub-block
    uint  D;            // hidden dim (e.g. 5120)
    uint  num_pieces;   // 1 or 2
    uint  stride_half0; // output_row_stride_elems(slot, sub, 0) = bytes_per_row0 / 2
    uint  stride_half1; // output_row_stride_elems(slot, sub, 1) = bytes_per_row1 / 2
    float eps;          // RMSNorm epsilon
    uint  tok_offset;   // optional token offset inside ane_out (0 default)
    uint  pad0;
};

struct AneBufPackParams {
    uint  M;           // active tokens (<= block_rows)
    uint  D;           // hidden dim (e.g. 5120)
    uint  PW;          // packed width (e.g. 5184)
    uint  block_rows;  // ANE IOSurface sequence width (e.g. 64 or 256)
    uint  stride_half; // input_row_stride_elems(slot, sub) = bytes_per_row / 2
    uint  has_inv1;    // 1 if inv1 != nullptr, else 0
    float eps;         // RMSNorm epsilon
    uint  tok_offset;  // optional token offset inside ane_in (0 default)
};

kernel void qwen_ane_add_rmsnorm_conv4d_buf(
    const device half*            ane_out0 [[buffer(0)]], // IOSurface-backed conv4d [D, stride_half0]
    const device half*            ane_out1 [[buffer(1)]], // optional piece 1 (unused if num_pieces <= 1)
    device float*                 hid      [[buffer(2)]], // [M, D] FP32 (updated in-place!)
    const device ushort*          norm_w   [[buffer(3)]], // [D] BF16
    device half*                  normed   [[buffer(4)]], // [M, D] FP16
    constant AneBufAddNormParams& p        [[buffer(5)]],
    uint tgid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_position_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint row0 = tgid * 8u;
    if (row0 >= p.M || p.D == 0u) return;

    const uint n_rows = min(8u, p.M - row0);
    const uint tok0   = p.tok_offset + row0;
    const bool vec8_ok = (n_rows == 8u)
                      && ((tok0 & 7u) == 0u)
                      && ((p.stride_half0 & 7u) == 0u)
                      && (p.num_pieces <= 1u || (p.stride_half1 & 7u) == 0u);

    threadgroup float sRed[8][8]; // [row 0..7][sg 0..7] = 256 B
    float sq[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (vec8_ok) {
        // Fast path: 16-byte uint4 (half8) vectorized IOSurface loads + coalesced hid updates!
        for (uint c = tid; c < p.D; c += 256u) {
            const uint4 raw0 = *(const device uint4*)(ane_out0 + (ulong)c * p.stride_half0 + tok0);
            half2 h0 = as_type<half2>(raw0.x), h1 = as_type<half2>(raw0.y);
            half2 h2 = as_type<half2>(raw0.z), h3 = as_type<half2>(raw0.w);
            float a0 = float(h0.x), a1 = float(h0.y), a2 = float(h1.x), a3 = float(h1.y);
            float a4 = float(h2.x), a5 = float(h2.y), a6 = float(h3.x), a7 = float(h3.y);

            if (p.num_pieces > 1u) {
                const uint4 raw1 = *(const device uint4*)(ane_out1 + (ulong)c * p.stride_half1 + tok0);
                half2 b0 = as_type<half2>(raw1.x), b1 = as_type<half2>(raw1.y);
                half2 b2 = as_type<half2>(raw1.z), b3 = as_type<half2>(raw1.w);
                a0 += float(b0.x); a1 += float(b0.y); a2 += float(b1.x); a3 += float(b1.y);
                a4 += float(b2.x); a5 += float(b2.y); a6 += float(b3.x); a7 += float(b3.y);
            }

            device float* hp = hid + (ulong)row0 * p.D + c;
            float v0 = hp[0ul * p.D] + a0; hp[0ul * p.D] = v0; sq[0] = fma(v0, v0, sq[0]);
            float v1 = hp[1ul * p.D] + a1; hp[1ul * p.D] = v1; sq[1] = fma(v1, v1, sq[1]);
            float v2 = hp[2ul * p.D] + a2; hp[2ul * p.D] = v2; sq[2] = fma(v2, v2, sq[2]);
            float v3 = hp[3ul * p.D] + a3; hp[3ul * p.D] = v3; sq[3] = fma(v3, v3, sq[3]);
            float v4 = hp[4ul * p.D] + a4; hp[4ul * p.D] = v4; sq[4] = fma(v4, v4, sq[4]);
            float v5 = hp[5ul * p.D] + a5; hp[5ul * p.D] = v5; sq[5] = fma(v5, v5, sq[5]);
            float v6 = hp[6ul * p.D] + a6; hp[6ul * p.D] = v6; sq[6] = fma(v6, v6, sq[6]);
            float v7 = hp[7ul * p.D] + a7; hp[7ul * p.D] = v7; sq[7] = fma(v7, v7, sq[7]);
        }
    } else {
        // Exact scalar tail path (handles non-multiple-of-8 M or arbitrary tok_offset/stride)
        for (uint c = tid; c < p.D; c += 256u) {
            const device half* p0 = ane_out0 + (ulong)c * p.stride_half0 + tok0;
            const device half* p1 = (p.num_pieces > 1u) ? (ane_out1 + (ulong)c * p.stride_half1 + tok0) : nullptr;
            device float* hp = hid + (ulong)row0 * p.D + c;
            for (uint r = 0u; r < n_rows; ++r) {
                float av = float(p0[r]);
                if (p.num_pieces > 1u) av += float(p1[r]);
                float v = hp[(ulong)r * p.D] + av;
                hp[(ulong)r * p.D] = v;
                sq[r] = fma(v, v, sq[r]);
            }
        }
    }

    // Reduce sq[0..n_rows-1] across 8 SGs (2 barriers total)
    for (uint r = 0u; r < n_rows; ++r) {
        float s = simd_sum(sq[r]);
        if (lane == 0u) sRed[r][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint r = 0u; r < n_rows; ++r) {
            float tot = simd_sum((lane < 8u) ? sRed[r][lane] : 0.0f);
            if (lane == 0u) sRed[r][0] = rsqrt(tot / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) inv_rms[r] = (r < n_rows) ? sRed[r][0] : 0.0f;

    // Pass 2: Load norm_w[c] ONCE per 8 rows + L2-hot hid -> coalesced FP16 normed!
    if (n_rows == 8u) {
        for (uint c = tid; c < p.D; c += 256u) {
            const float w = bf16_to_f32(norm_w[c]);
            const device float* hp = hid    + (ulong)row0 * p.D + c;
            device half*        np = normed + (ulong)row0 * p.D + c;
            np[0ul * p.D] = f32_to_f16_clamped(hp[0ul * p.D] * (inv_rms[0] * w));
            np[1ul * p.D] = f32_to_f16_clamped(hp[1ul * p.D] * (inv_rms[1] * w));
            np[2ul * p.D] = f32_to_f16_clamped(hp[2ul * p.D] * (inv_rms[2] * w));
            np[3ul * p.D] = f32_to_f16_clamped(hp[3ul * p.D] * (inv_rms[3] * w));
            np[4ul * p.D] = f32_to_f16_clamped(hp[4ul * p.D] * (inv_rms[4] * w));
            np[5ul * p.D] = f32_to_f16_clamped(hp[5ul * p.D] * (inv_rms[5] * w));
            np[6ul * p.D] = f32_to_f16_clamped(hp[6ul * p.D] * (inv_rms[6] * w));
            np[7ul * p.D] = f32_to_f16_clamped(hp[7ul * p.D] * (inv_rms[7] * w));
        }
    } else {
        for (uint c = tid; c < p.D; c += 256u) {
            const float w = bf16_to_f32(norm_w[c]);
            const device float* hp = hid    + (ulong)row0 * p.D + c;
            device half*        np = normed + (ulong)row0 * p.D + c;
            for (uint r = 0u; r < n_rows; ++r) {
                np[(ulong)r * p.D] = f32_to_f16_clamped(hp[(ulong)r * p.D] * (inv_rms[r] * w));
            }
        }
    }
}

// Drop-in direct MTLBuffer replacement for qwen_rmsnorm_ane_prep_f16 (writes r_h to ane_in buffer!)
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void qwen_rmsnorm_ane_prep_buf_f16(
    const device float*       hid    [[buffer(0)]],
    const device ushort*      norm_w [[buffer(1)]],
    const device float*       inv1   [[buffer(2)]],
    device half*              normed [[buffer(3)]],
    device half*              ane_in [[buffer(4)]], // IOSurface-backed conv4d [PW, stride_half]
    constant AneBufPackParams& p     [[buffer(5)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    if (row >= p.M || p.D == 0u) return;

    const device float* hp = hid    + (ulong)row * p.D;
    device half*        np = normed + (ulong)row * p.D;
    threadgroup float smem_sq[32];
    threadgroup float smem_max[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;

    if (p.D <= 5120u && tg_size == 256u) {
        uint n_k = (p.D + 255u) >> 8;
        float vals[20];
        float sq = 0.0f;
        for (uint k = 0u; k < n_k; ++k) {
            uint idx = k * 256u + tid;
            float v = (idx < p.D) ? hp[idx] : 0.0f;
            vals[k] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem_sq[lane] : 0.0f);
            if (lane == 0u) smem_sq[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem_sq[0];

        float amax = 0.0f;
        for (uint k = 0u; k < n_k; ++k) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                float w = bf16_to_f32(norm_w[idx]);
                float s = (p.has_inv1 != 0u) ? inv1[idx] : 1.0f;
                float v = vals[k] * inv_rms * w * s;
                vals[k] = v;
                amax = max(amax, fabs(v));
            }
        }
        amax = simd_max(amax);
        if (lane == 0u) smem_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_max((lane < nsg) ? smem_max[lane] : 0.0f);
            if (lane == 0u) smem_max[0] = tot + 1e-4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half  r_h   = f32_to_f16_clamped(smem_max[0]);
        float inv_r = 1.0f / float(r_h);

        for (uint k = 0u; k < n_k; ++k) {
            uint idx = k * 256u + tid;
            if (idx < p.D) np[idx] = f32_to_f16_clamped(vals[k] * inv_r);
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in[(ulong)p.D * p.stride_half + p.tok_offset + row] = r_h;
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float v = hp[idx];
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem_sq[lane] : 0.0f);
            if (lane == 0u) smem_sq[0] = rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem_sq[0];

        float amax = 0.0f;
        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = (p.has_inv1 != 0u) ? inv1[idx] : 1.0f;
            amax = max(amax, fabs(hp[idx] * inv_rms * w * s));
        }
        amax = simd_max(amax);
        if (lane == 0u) smem_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_max((lane < nsg) ? smem_max[lane] : 0.0f);
            if (lane == 0u) smem_max[0] = tot + 1e-4f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half  r_h   = f32_to_f16_clamped(smem_max[0]);
        float inv_r = 1.0f / float(r_h);

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = (p.has_inv1 != 0u) ? inv1[idx] : 1.0f;
            np[idx] = f32_to_f16_clamped(hp[idx] * inv_rms * w * s * inv_r);
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in[(ulong)p.D * p.stride_half + p.tok_offset + row] = r_h;
        }
    }
}

// Drop-in direct MTLBuffer 32x32 SRAM-transpose ANE conv4d pack with 16-byte uint4 (half8) stores!
// Grid: (ceil_div(PW, 32), ceil_div(block_rows, 32), 1), TG: (256, 1, 1), Static TG SRAM: 2,112 B
kernel void qwen_ane_pack_conv4d_buf(
    const device half*         normed [[buffer(0)]], // [M, D] FP16
    device half*               ane_in [[buffer(1)]], // IOSurface-backed conv4d [PW, stride_half]
    constant AneBufPackParams& p      [[buffer(2)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]]
) {
    const uint c0   = tgid.x * 32u;
    const uint row0 = tgid.y * 32u;
    if (c0 >= p.PW || row0 >= p.block_rows) return;

    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const bool aligned8 = (((p.tok_offset + row0) & 7u) == 0u) && ((p.stride_half & 7u) == 0u);

    if (c0 >= p.D) {
        if (tid < 128u) {
            const uint ch     = tid >> 2;        // 0..31
            const uint chunk8 = (tid & 3u) * 8u; // 0, 8, 16, 24
            const uint c      = c0 + ch;
            const uint r_base = row0 + chunk8;
            if (c < p.PW && r_base < p.block_rows) {
                device half* dst = ane_in + (ulong)c * p.stride_half + p.tok_offset + r_base;
                if (c > p.D && aligned8 && r_base + 8u <= p.block_rows) {
                    *(device uint4*)dst = uint4(0u);
                } else {
                    const uint r_lim = min(8u, p.block_rows - r_base);
                    for (uint k = 0u; k < r_lim; ++k) {
                        if (c > p.D || (r_base + k) >= p.M) dst[k] = 0.0h;
                    }
                }
            }
        }
        return;
    }

    threadgroup half sTile[32][33];
    const uint in_c = c0 + lane;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint r   = sg + j * 8u;
        const uint row = row0 + r;
        sTile[r][lane] = (row < p.M && in_c < p.D) ? normed[(ulong)row * p.D + in_c] : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        const uint ch     = tid >> 2;        // 0..31
        const uint chunk8 = (tid & 3u) * 8u; // 0, 8, 16, 24
        const uint c      = c0 + ch;
        const uint r_base = row0 + chunk8;
        if (c < p.PW && r_base < p.block_rows) {
            device half* dst = ane_in + (ulong)c * p.stride_half + p.tok_offset + r_base;
            if (c < p.D && aligned8 && r_base + 8u <= p.block_rows) {
                uint4 packed = uint4(
                    as_type<uint>(half2(sTile[chunk8 + 0u][ch], sTile[chunk8 + 1u][ch])),
                    as_type<uint>(half2(sTile[chunk8 + 2u][ch], sTile[chunk8 + 3u][ch])),
                    as_type<uint>(half2(sTile[chunk8 + 4u][ch], sTile[chunk8 + 5u][ch])),
                    as_type<uint>(half2(sTile[chunk8 + 6u][ch], sTile[chunk8 + 7u][ch]))
                );
                *(device uint4*)dst = packed;
            } else if (c > p.D && aligned8 && r_base + 8u <= p.block_rows) {
                *(device uint4*)dst = uint4(0u);
            } else {
                const uint r_lim = min(8u, p.block_rows - r_base);
                for (uint k = 0u; k < r_lim; ++k) {
                    if (c < p.D) {
                        dst[k] = sTile[chunk8 + k][ch];
                    } else if (c == p.D) {
                        if (r_base + k >= p.M) dst[k] = 0.0h;
                    } else {
                        dst[k] = 0.0h;
                    }
                }
            }
        }
    }
}
