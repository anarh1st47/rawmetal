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

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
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
    if (c >= p.C) return;
    conv_state_out[0u * p.C + c] = qkv_in[(ulong)(p.M - 3u) * p.C + c];
    conv_state_out[1u * p.C + c] = qkv_in[(ulong)(p.M - 2u) * p.C + c];
    conv_state_out[2u * p.C + c] = qkv_in[(ulong)(p.M - 1u) * p.C + c];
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

    // Dk = 128 -> 4 elements per lane
    float v0 = src[lane];
    float v1 = src[lane + 32u];
    float v2 = src[lane + 64u];
    float v3 = src[lane + 96u];
    float sq = fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3)));
    sq = simd_sum(sq);

    float inv_rms = rsqrt(sq / float(p.Dk) + p.eps);
    float inv_scale = rsqrt(float(p.Dk));
    float mul = is_k ? (inv_rms * inv_scale) : (inv_rms * inv_scale * inv_scale);

    dst[lane]       = v0 * mul;
    dst[lane + 32u] = v1 * mul;
    dst[lane + 64u] = v2 * mul;
    dst[lane + 96u] = v3 * mul;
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
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
        float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
        float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
        float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
        float s0 = conv_state_in[0u * p.C + c];
        float s1 = conv_state_in[1u * p.C + c];
        float s2 = conv_state_in[2u * p.C + c];

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = 0; t < p.M; t++) {
            float x = qkv_in[(ulong)t * p.C + c];
            float sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        conv_state_out[0u * p.C + c] = s0;
        conv_state_out[1u * p.C + c] = s1;
        conv_state_out[2u * p.C + c] = s2;
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    uint c = 2u * key_dim + hv * p.Dk + tid; // Dv == Dk == 128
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
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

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

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = t0; t < t_end; t++) {
            float x = qkv_in[(ulong)t * p.C + c];
            float sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    uint hv = tgid.x - 2u * p.Hk;
    if (hv >= p.Hv) return;

    uint c = 2u * key_dim + hv * p.Dk + tid; // Dv == Dk == 128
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
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort4(u >> 16u);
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

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk)));
    float4 s1 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk)));
    float4 s2 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk)));
    float4 s3 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk)));

    for (uint t = 0; t < p.M; t++) {
        float g    = g_in[(ulong)t * p.Hv + hv];
        float beta = beta_in[(ulong)t * p.Hv + hv];

        float4 kv = *((const device float4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k));
        float4 vv = *((const device float4*)(qkv_conv + (ulong)t * C + v_offset));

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
            float4 qv = *((const device float4*)(q_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k));
            float o0 = simd_sum(dot(s0, qv));
            float o1 = simd_sum(dot(s1, qv));
            float o2 = simd_sum(dot(s2, qv));
            float o3 = simd_sum(dot(s3, qv));

            if (lane == 0u) {
                *((device float4*)(y_out + ((ulong)t * p.Hv + hv) * p.Dv + dv0)) = float4(o0, o1, o2, o3);
            }
        }
    }

    *((device ushort4*)(state_out + st_base + 0u * p.Dk)) = f32x4_to_bf16x4(s0);
    *((device ushort4*)(state_out + st_base + 1u * p.Dk)) = f32x4_to_bf16x4(s1);
    *((device ushort4*)(state_out + st_base + 2u * p.Dk)) = f32x4_to_bf16x4(s2);
    *((device ushort4*)(state_out + st_base + 3u * p.Dk)) = f32x4_to_bf16x4(s3);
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
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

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

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device half* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = t0; t < t_end; t++) {
            float x = qkv_in[(ulong)t * p.C + c];
            float sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (smem[0] + smem[1]) + (smem[2] + smem[3]);
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = half(sv * mul);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    uint hv = tgid.x - 2u * p.Hk;
    if (hv >= p.Hv) return;

    uint c = 2u * key_dim + hv * p.Dk + tid; // Dv == Dk == 128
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
        v_out[((ulong)t * p.Hv + hv) * p.Dk + tid] = half(silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)))));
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

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk)));
    float4 s1 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk)));
    float4 s2 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk)));
    float4 s3 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk)));

    for (uint t = 0; t < p.M; t++) {
        float g    = g_in[(ulong)t * p.Hv + hv];
        float beta = beta_in[(ulong)t * p.Hv + hv];

        float4 kv = float4(*((const device half4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k)));
        float4 qv = float4(*((const device half4*)(q_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k)));
        float4 vv = float4(*((const device half4*)(v_in + ((ulong)t * p.Hv + hv) * p.Dv + dv0)));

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
            *((device half4*)(y_out + ((ulong)t * p.Hv + hv) * p.Dv + dv0)) = half4(half(o0), half(o1), half(o2), half(o3));
        }
    }

    *((device ushort4*)(state_out + st_base + 0u * p.Dk)) = f32x4_to_bf16x4(s0);
    *((device ushort4*)(state_out + st_base + 1u * p.Dk)) = f32x4_to_bf16x4(s1);
    *((device ushort4*)(state_out + st_base + 2u * p.Dk)) = f32x4_to_bf16x4(s2);
    *((device ushort4*)(state_out + st_base + 3u * p.Dk)) = f32x4_to_bf16x4(s3);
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

    float y0 = yp[lane], y1 = yp[lane + 32u], y2 = yp[lane + 64u], y3 = yp[lane + 96u];
    float sq = fma(y0, y0, fma(y1, y1, fma(y2, y2, y3 * y3)));
    float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);

    op[lane]       = y0 * inv_rms * bf16_to_f32(weight[lane])       * silu_f32(zp[lane]);
    op[lane + 32u] = y1 * inv_rms * bf16_to_f32(weight[lane + 32u]) * silu_f32(zp[lane + 32u]);
    op[lane + 64u] = y2 * inv_rms * bf16_to_f32(weight[lane + 64u]) * silu_f32(zp[lane + 64u]);
    op[lane + 96u] = y3 * inv_rms * bf16_to_f32(weight[lane + 96u]) * silu_f32(zp[lane + 96u]);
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

    float y0 = yp[lane], y1 = yp[lane + 32u], y2 = yp[lane + 64u], y3 = yp[lane + 96u];
    float sq = fma(y0, y0, fma(y1, y1, fma(y2, y2, y3 * y3)));
    float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);

    op[lane]       = half(y0 * inv_rms * bf16_to_f32(weight[lane])       * silu_f32(zp[lane]));
    op[lane + 32u] = half(y1 * inv_rms * bf16_to_f32(weight[lane + 32u]) * silu_f32(zp[lane + 32u]));
    op[lane + 64u] = half(y2 * inv_rms * bf16_to_f32(weight[lane + 64u]) * silu_f32(zp[lane + 64u]));
    op[lane + 96u] = half(y3 * inv_rms * bf16_to_f32(weight[lane + 96u]) * silu_f32(zp[lane + 96u]));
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

    float y0 = float(yp[lane]), y1 = float(yp[lane + 32u]), y2 = float(yp[lane + 64u]), y3 = float(yp[lane + 96u]);
    float sq = fma(y0, y0, fma(y1, y1, fma(y2, y2, y3 * y3)));
    float inv_rms = rsqrt(simd_sum(sq) / float(p.Dv) + p.eps);

    op[lane]       = half(y0 * inv_rms * bf16_to_f32(weight[lane])       * silu_f32(zp[lane]));
    op[lane + 32u] = half(y1 * inv_rms * bf16_to_f32(weight[lane + 32u]) * silu_f32(zp[lane + 32u]));
    op[lane + 64u] = half(y2 * inv_rms * bf16_to_f32(weight[lane + 64u]) * silu_f32(zp[lane + 64u]));
    op[lane + 96u] = half(y3 * inv_rms * bf16_to_f32(weight[lane + 96u]) * silu_f32(zp[lane + 96u]));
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
    uint  D;            // 256
    uint  rotary_dim;   // 64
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

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = src[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1; // 32
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle = float(int(p.pos + t) + p.rope_offset) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0];
        float x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        qdst[i * 32u + lane] = v[i];
    }
}

// Fused Q-prep + FP16 packed [Hq, M_pad, 256] output for hierarchical FA-2 (eliminates qwen_pack_q_pf_h pass & barrier!)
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

    device half* qhdst = q_h_out + ((ulong)h * M_pad + t) * p.D;
    if (t >= p.M) {
        #pragma unroll
        for (uint i = 0; i < 8u; i++) qhdst[i * 32u + lane] = 0.0h;
        return;
    }

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = src[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle = float(int(p.pos + t) + p.rope_offset) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0];
        float x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        qhdst[i * 32u + lane] = half(v[i]);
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

    device half* qhdst = q_h_out + ((ulong)h * M_pad + t) * p.D;
    if (t >= p.M) {
        #pragma unroll
        for (uint i = 0; i < 8u; i++) qhdst[i * 32u + lane] = 0.0h;
        return;
    }

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = src[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        uint axis = lane % 3u;
        float angle = float(pos3d[t * 3u + axis]) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0];
        float x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        qhdst[i * 32u + lane] = half(v[i]);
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

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = ksrc[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        vdst[idx] = half(vsrc[idx]);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle = float(int(p.pos + t) + p.rope_offset) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0];
        float x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        kdst[i * 32u + lane] = half(v[i]);
    }
}

// 3D Interleaved M-RoPE variants (mrope_section=[11, 11, 10] -> axis = lane % 3!)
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

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = src[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1; // 32
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        uint axis = lane % 3u;
        float angle = float(pos3d[t * 3u + axis]) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0];
        float x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        qdst[i * 32u + lane] = v[i];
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

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = ksrc[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        vdst[idx] = half(vsrc[idx]);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        uint axis = lane % 3u;
        float angle = float(pos3d[t * 3u + axis]) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0];
        float x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        kdst[i * 32u + lane] = half(v[i]);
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
            op[i]       = half(ve_reg[k] * ire * bf16_to_f32(w_emb[i]));
            op[p.D + i] = half(vh_reg[k] * irh * bf16_to_f32(w_hid[i]));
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
            op[i]       = half(ve * ire * bf16_to_f32(w_emb[i]));
            op[p.D + i] = half(hp[i] * irh * bf16_to_f32(w_hid[i]));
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
        float r_scale = smem_max[0];
        float inv_r = 1.0f / r_scale;

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                ane_in.write(half4(half(vals[k] * inv_r), 0.0h, 0.0h, 0.0h), uint2(idx, row));
            }
        }
        if (tid == 0u) {
            ane_in.write(half4(half(r_scale), 0.0h, 0.0h, 0.0h), uint2(p.D, row));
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
        float r_scale = smem_max[0];
        float inv_r = 1.0f / r_scale;

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            float v = hp[idx] * inv_rms * w * s;
            ane_in.write(half4(half(v * inv_r), 0.0h, 0.0h, 0.0h), uint2(idx, row));
        }
        if (tid == 0u) {
            ane_in.write(half4(half(r_scale), 0.0h, 0.0h, 0.0h), uint2(p.D, row));
        }
    }
    for (uint j = tid; j < (p.PW - p.D - 1u); j += tg_size) {
        ane_in.write(half4(0.0h), uint2(p.D + 1u + j, row));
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
                np[idx] = half(vals[k] * inv_rms * bf16_to_f32(norm_w[idx]));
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
            np[idx] = half(hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]));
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
        float inv_r = 1.0f / r_scale;

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) {
                ane_in.write(half4(half(vals[k] * inv_r), 0.0h, 0.0h, 0.0h), uint2(row, idx));
            }
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(half(r_scale), 0.0h, 0.0h, 0.0h), uint2(row, p.D));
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
        float inv_r = 1.0f / r_scale;

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            float v = hp[idx] * inv_rms * w * s;
            ane_in.write(half4(half(v * inv_r), 0.0h, 0.0h, 0.0h), uint2(row, idx));
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(half(r_scale), 0.0h, 0.0h, 0.0h), uint2(row, p.D));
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
                np[idx] = half(vals[k] * inv_rms * bf16_to_f32(norm_w[idx]));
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
            np[idx] = half(hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]));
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
        float inv_r = 1.0f / r_scale;

        for (uint k = 0; k < n_k; k++) {
            uint idx = k * 256u + tid;
            if (idx < p.D) np[idx] = half(vals[k] * inv_r);
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(half(r_scale), 0.0h, 0.0h, 0.0h), uint2(row, p.D));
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
        float inv_r = 1.0f / r_scale;

        for (uint idx = tid; idx < p.D; idx += tg_size) {
            float w = bf16_to_f32(norm_w[idx]);
            float s = p.has_inv1 ? inv1[idx] : 1.0f;
            np[idx] = half(hp[idx] * inv_rms * w * s * inv_r);
        }
        if (tid == 0u && p.D < p.PW) {
            ane_in.write(half4(half(r_scale), 0.0h, 0.0h, 0.0h), uint2(row, p.D));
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
    constexpr uint BYTES_PER_HEAD = (KV_BITS == 8) ? 256u : 128u;
    ulong head_idx = (ulong)(p.pos + t) * p.Hkv + h;
    device uchar* kdst = k_cache + head_idx * BYTES_PER_HEAD;
    device uchar* vdst = v_cache + head_idx * BYTES_PER_HEAD;
    device half2* ksbd = k_sb + head_idx * 4ul;
    device half2* vsbd = v_sb + head_idx * 4ul;

    float kv[8];
    float vv[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = ksrc[idx];
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = vsrc[idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle;
        if (USE_MROPE) {
            uint axis = lane % 3u;
            angle = float(pos3d[t * 3u + axis]) * freq;
        } else {
            angle = float(int(p.pos + t) + p.rope_offset) * freq;
        }
        float c;
        float s = sincos(angle, c);
        float x0 = kv[0];
        float x1 = kv[1];
        kv[0] = fma(x0, c, -x1 * s);
        kv[1] = fma(x1, c,  x0 * s);
    }

    constexpr float QMAX = (KV_BITS == 8) ? 255.0f : 15.0f;
    #pragma unroll
    for (uint g = 0; g < 4u; g++) {
        // Quantize K group g (64 elements) against exact stored half2(scale, min) for zero systematic rounding drift!
        float ka = kv[2u * g];
        float kb = kv[2u * g + 1u];
        float kmn = simd_min(min(ka, kb));
        float kmx = simd_max(max(ka, kb));
        half kmn_h = half(kmn);
        float kmn_q = float(kmn_h);
        float krng = max(0.0f, kmx - kmn_q);
        half fs_kh = half((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
        float fs_kq = float(fs_kh);
        float inv_k = (fs_kq > 0.0f) ? (1.0f / fs_kq) : 0.0f;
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
        float va = vv[2u * g];
        float vb = vv[2u * g + 1u];
        float vmn = simd_min(min(va, vb));
        float vmx = simd_max(max(va, vb));
        half vmn_h = half(vmn);
        float vmn_q = float(vmn_h);
        float vrng = max(0.0f, vmx - vmn_q);
        half fs_vh = half((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
        float fs_vq = float(fs_vh);
        float inv_v = (fs_vq > 0.0f) ? (1.0f / fs_vq) : 0.0f;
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

struct PathReplayParams {
    uint len;
    uint pre_pos;
    uint Hkv;
    uint D;
    uint kv_bits;
    uint pad0;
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
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
        float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
        float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
        float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
        float cs0 = conv_state_in[0u * p.C + c];
        float cs1 = conv_state_in[1u * p.C + c];
        float cs2 = conv_state_in[2u * p.C + c];

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = 0; t < p.M; t++) {
            int p1 = tp.parent[t];
            int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
            int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
            float x3 = (p3 >= 0) ? qkv_in[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
            float x2 = (p2 >= 0) ? qkv_in[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
            float x1 = (p1 >= 0) ? qkv_in[(ulong)p1 * p.C + c] : cs2;
            float x0 = qkv_in[(ulong)t * p.C + c];
            float sv = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    uint c = 2u * key_dim + hv * p.Dk + tid;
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

    for (uint t = 0; t < p.M; t++) {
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
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
        float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
        float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
        float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
        float s0 = conv_state_in[0u * p.C + c];
        float s1 = conv_state_in[1u * p.C + c];
        float s2 = conv_state_in[2u * p.C + c];

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = 0; t < p.M; t++) {
            uint src_t = pr.path[t];
            float x = qkv_in[(ulong)src_t * p.C + c];
            float sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        conv_state_out[0u * p.C + c] = s0;
        conv_state_out[1u * p.C + c] = s1;
        conv_state_out[2u * p.C + c] = s2;
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    uint c = 2u * key_dim + hv * p.Dk + tid;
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

    threadgroup ushort4 s_stack[4][4][128];

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk)));
    float4 s1 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk)));
    float4 s2 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk)));
    float4 s3 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk)));

    for (uint t = 0; t < p.M; t++) {
        int ld = tp.gdn_load[t];
        if (ld >= 0) {
            s0 = bf16x4_to_f32x4(s_stack[ld][0][tid]);
            s1 = bf16x4_to_f32x4(s_stack[ld][1][tid]);
            s2 = bf16x4_to_f32x4(s_stack[ld][2][tid]);
            s3 = bf16x4_to_f32x4(s_stack[ld][3][tid]);
        }

        float g    = g_in[(ulong)t * p.Hv + hv];
        float beta = beta_in[(ulong)t * p.Hv + hv];

        float4 kv = *((const device float4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k));
        float4 qv = *((const device float4*)(q_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k));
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
            s_stack[sv][0][tid] = f32x4_to_bf16x4(s0);
            s_stack[sv][1][tid] = f32x4_to_bf16x4(s1);
            s_stack[sv][2][tid] = f32x4_to_bf16x4(s2);
            s_stack[sv][3][tid] = f32x4_to_bf16x4(s3);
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
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
        float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
        float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
        float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
        float s0 = conv_state_io[0u * p.C + c];
        float s1 = conv_state_io[1u * p.C + c];
        float s2 = conv_state_io[2u * p.C + c];

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        // Phase A: Lazy replay of previous round's accepted tokens + commit conv_state_io
        if (pr.len > 0u) {
            if (is_k) {
                for (uint t = 0u; t < pr.len; t++) {
                    uint src_t = pr.path[t];
                    float x = prev_qkv[(ulong)src_t * p.C + c];
                    float sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                    s0 = s1; s1 = s2; s2 = x;

                    float sq = simd_sum(sv * sv);
                    if (lane == 0u) smem[sg] = sq;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float tot = smem[0] + smem[1] + smem[2] + smem[3];
                    float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
                    out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                // Q heads don't need replay q_out (recurrence replay skips y_out), only exact conv_state shift!
                for (uint t = 0u; t < pr.len; t++) {
                    uint src_t = pr.path[t];
                    float x = prev_qkv[(ulong)src_t * p.C + c];
                    s0 = s1; s1 = s2; s2 = x;
                }
            }
            conv_state_io[0u * p.C + c] = s0;
            conv_state_io[1u * p.C + c] = s1;
            conv_state_io[2u * p.C + c] = s2;
        }

        // Phase B: Current round verify tokens -> slots [8 .. 8 + M - 1]
        if (tp.is_tree == 0u) {
            for (uint t = 0u; t < p.M; t++) {
                float x = cur_qkv[(ulong)t * p.C + c];
                float sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
                s0 = s1; s1 = s2; s2 = x;

                float sq = simd_sum(sv * sv);
                if (lane == 0u) smem[sg] = sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = smem[0] + smem[1] + smem[2] + smem[3];
                float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
                out_base[((ulong)(8u + t) * p.Hk + hk) * p.Dk + tid] = sv * mul;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            float cs0 = s0, cs1 = s1, cs2 = s2;
            for (uint t = 0u; t < p.M; t++) {
                int p1 = tp.parent[t];
                int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
                int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
                float x3 = (p3 >= 0) ? cur_qkv[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
                float x2 = (p2 >= 0) ? cur_qkv[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
                float x1 = (p1 >= 0) ? cur_qkv[(ulong)p1 * p.C + c] : cs2;
                float x0 = cur_qkv[(ulong)t * p.C + c];
                float sv = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));

                float sq = simd_sum(sv * sv);
                if (lane == 0u) smem[sg] = sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = smem[0] + smem[1] + smem[2] + smem[3];
                float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
                out_base[((ulong)(8u + t) * p.Hk + hk) * p.Dk + tid] = sv * mul;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    uint c = 2u * key_dim + hv * p.Dk + tid;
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

    if (pr.len > 0u) {
        for (uint t = 0u; t < pr.len; t++) {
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
        for (uint t = 0u; t < p.M; t++) {
            float x = cur_qkv[(ulong)t * p.C + c];
            uint dst_t = 8u + t;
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
        for (uint t = 0u; t < p.M; t++) {
            int p1 = tp.parent[t];
            int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
            int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);
            float x3 = (p3 >= 0) ? cur_qkv[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
            float x2 = (p2 >= 0) ? cur_qkv[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
            float x1 = (p1 >= 0) ? cur_qkv[(ulong)p1 * p.C + c] : cs2;
            float x0 = cur_qkv[(ulong)t * p.C + c];
            uint dst_t = 8u + t;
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

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 0u * p.Dk)));
    float4 s1 = bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 1u * p.Dk)));
    float4 s2 = bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 2u * p.Dk)));
    float4 s3 = bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 3u * p.Dk)));

    // Phase A: Replay pr.len accepted tokens -> commit ONCE to state_io (with exact BF16 boundary parity!)
    if (pr.len > 0u) {
        for (uint t = 0u; t < pr.len; t++) {
            float g    = g_in[(ulong)t * p.Hv + hv];
            float beta = beta_in[(ulong)t * p.Hv + hv];
            float4 kv  = *((const device float4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k));
            float4 vv  = *((const device float4*)(qkv_conv + (ulong)t * p.C + v_offset));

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
        ushort4 c0 = f32x4_to_bf16x4(s0);
        ushort4 c1 = f32x4_to_bf16x4(s1);
        ushort4 c2 = f32x4_to_bf16x4(s2);
        ushort4 c3 = f32x4_to_bf16x4(s3);
        *((device ushort4*)(state_io + st_base + 0u * p.Dk)) = c0;
        *((device ushort4*)(state_io + st_base + 1u * p.Dk)) = c1;
        *((device ushort4*)(state_io + st_base + 2u * p.Dk)) = c2;
        *((device ushort4*)(state_io + st_base + 3u * p.Dk)) = c3;
        s0 = bf16x4_to_f32x4(c0);
        s1 = bf16x4_to_f32x4(c1);
        s2 = bf16x4_to_f32x4(c2);
        s3 = bf16x4_to_f32x4(c3);
    }

    // Phase B: Linear verify on slots [8 .. 8 + M - 1] (zero speculative state write!)
    for (uint t = 0u; t < p.M; t++) {
        uint st_t  = 8u + t;
        float g    = g_in[(ulong)st_t * p.Hv + hv];
        float beta = beta_in[(ulong)st_t * p.Hv + hv];
        float4 kv  = *((const device float4*)(k_in + ((ulong)st_t * p.Hk + hk) * p.Dk + base_k));
        float4 qv  = *((const device float4*)(q_in + ((ulong)st_t * p.Hk + hk) * p.Dk + base_k));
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

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    float4 s0 = bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 0u * p.Dk)));
    float4 s1 = bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 1u * p.Dk)));
    float4 s2 = bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 2u * p.Dk)));
    float4 s3 = bf16x4_to_f32x4(*((const device ushort4*)(state_io + st_base + 3u * p.Dk)));

    // Phase A: Replay pr.len accepted tokens -> commit ONCE to state_io (with exact BF16 boundary parity!)
    if (pr.len > 0u) {
        for (uint t = 0u; t < pr.len; t++) {
            float g    = g_in[(ulong)t * p.Hv + hv];
            float beta = beta_in[(ulong)t * p.Hv + hv];
            float4 kv  = *((const device float4*)(k_in + ((ulong)t * p.Hk + hk) * p.Dk + base_k));
            float4 vv  = *((const device float4*)(qkv_conv + (ulong)t * p.C + v_offset));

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
        ushort4 c0 = f32x4_to_bf16x4(s0);
        ushort4 c1 = f32x4_to_bf16x4(s1);
        ushort4 c2 = f32x4_to_bf16x4(s2);
        ushort4 c3 = f32x4_to_bf16x4(s3);
        *((device ushort4*)(state_io + st_base + 0u * p.Dk)) = c0;
        *((device ushort4*)(state_io + st_base + 1u * p.Dk)) = c1;
        *((device ushort4*)(state_io + st_base + 2u * p.Dk)) = c2;
        *((device ushort4*)(state_io + st_base + 3u * p.Dk)) = c3;
        s0 = bf16x4_to_f32x4(c0);
        s1 = bf16x4_to_f32x4(c1);
        s2 = bf16x4_to_f32x4(c2);
        s3 = bf16x4_to_f32x4(c3);
    }

    // Phase B: Tree verify on slots [8 .. 8 + M - 1]
    for (uint t = 0u; t < p.M; t++) {
        int ld = tp.gdn_load[t];
        if (ld >= 0) {
            uint uld = (MAX_SLOTS == 1u) ? 0u : uint(ld);
            s0 = bf16x4_to_f32x4(s_stack[uld][0][tid]);
            s1 = bf16x4_to_f32x4(s_stack[uld][1][tid]);
            s2 = bf16x4_to_f32x4(s_stack[uld][2][tid]);
            s3 = bf16x4_to_f32x4(s_stack[uld][3][tid]);
        }

        uint st_t  = 8u + t;
        float g    = g_in[(ulong)st_t * p.Hv + hv];
        float beta = beta_in[(ulong)st_t * p.Hv + hv];
        float4 kv  = *((const device float4*)(k_in + ((ulong)st_t * p.Hk + hk) * p.Dk + base_k));
        float4 qv  = *((const device float4*)(q_in + ((ulong)st_t * p.Hk + hk) * p.Dk + base_k));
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
            uint usv = (MAX_SLOTS == 1u) ? 0u : uint(sv);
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
    if (h >= p.Hq || t >= p.M) return;

    const device float* src = q_proj + ((ulong)t * p.Hq + h) * (2u * p.D);
    device float* qdst = q_out + ((ulong)t * p.Hq + h) * p.D;
    device float* gdst = gate_out + ((ulong)t * p.Hq + h) * p.D;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = src[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle = float(int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0];
        float x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        qdst[i * 32u + lane] = v[i];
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
    if (h >= p.Hkv || t >= p.M) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;
    ulong cache_off = ((ulong)(p.pos + t) * p.Hkv + h) * p.D;
    device half* kdst = k_cache + cache_off;
    device half* vdst = v_cache + cache_off;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = ksrc[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        vdst[idx] = half(vsrc[idx]);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle = float(int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0];
        float x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        kdst[i * 32u + lane] = half(v[i]);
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
    if (h >= p.Hkv || t >= p.M) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;
    constexpr uint BYTES_PER_HEAD = (KV_BITS == 8) ? 256u : 128u;
    ulong head_idx = (ulong)(p.pos + t) * p.Hkv + h;
    device uchar* kdst = k_cache + head_idx * BYTES_PER_HEAD;
    device uchar* vdst = v_cache + head_idx * BYTES_PER_HEAD;
    device half2* ksbd = k_sb + head_idx * 4ul;
    device half2* vsbd = v_sb + head_idx * 4ul;

    float kv[8], vv[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = ksrc[idx];
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = vsrc[idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle = float(int(tp.mask_base_pos + tp.depth[t]) + p.rope_offset) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = kv[0];
        float x1 = kv[1];
        kv[0] = fma(x0, c, -x1 * s);
        kv[1] = fma(x1, c,  x0 * s);
    }

    constexpr float QMAX = (KV_BITS == 8) ? 255.0f : 15.0f;
    #pragma unroll
    for (uint g = 0; g < 4u; g++) {
        float ka = kv[2u * g], kb = kv[2u * g + 1u];
        float kmn = simd_min(min(ka, kb)), kmx = simd_max(max(ka, kb));
        half kmn_h = half(kmn);
        float kmn_q = float(kmn_h);
        float krng = max(0.0f, kmx - kmn_q);
        half fs_kh = half((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
        float fs_kq = float(fs_kh);
        float inv_k = (fs_kq > 0.0f) ? (1.0f / fs_kq) : 0.0f;
        if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
        uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
        uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
        if (KV_BITS == 8) {
            kdst[(2u * g) * 32u + lane]      = uchar(qk0);
            kdst[(2u * g + 1u) * 32u + lane] = uchar(qk1);
        } else {
            kdst[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
        }

        float va = vv[2u * g], vb = vv[2u * g + 1u];
        float vmn = simd_min(min(va, vb)), vmx = simd_max(max(va, vb));
        half vmn_h = half(vmn);
        float vmn_q = float(vmn_h);
        float vrng = max(0.0f, vmx - vmn_q);
        half fs_vh = half((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
        float fs_vq = float(fs_vh);
        float inv_v = (fs_vq > 0.0f) ? (1.0f / fs_vq) : 0.0f;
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
    if (row >= p.B) return;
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
            op[i]       = half(ve_reg[k] * ire * bf16_to_f32(w_emb[i]));
            op[p.D + i] = half(vh_reg[k] * irh * bf16_to_f32(w_hid[i]));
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
            op[i]       = half(ve * ire * bf16_to_f32(w_emb[i]));
            op[p.D + i] = half(hp[i] * irh * bf16_to_f32(w_hid[i]));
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
    if (row >= p.B) return;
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
        oh[i] = half(val);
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
            half2 s = sb[row * 4ul + (ch >> 1)];
            half4 hs = half4(s.x), hb = half4(s.y);
            const device uint4* qp = (const device uint4*)(kv + row * 128ul + (ch >> 1) * 32u);
            uint4 u0 = qp[0], u1 = qp[1];
            if ((ch & 1u) == 0u) {
                dst[0] = fma(half4(as_type<uchar4>(u0.x) & uchar4(0x0Fu)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u0.y) & uchar4(0x0Fu)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u0.z) & uchar4(0x0Fu)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u0.w) & uchar4(0x0Fu)), hs, hb);
                dst[4] = fma(half4(as_type<uchar4>(u1.x) & uchar4(0x0Fu)), hs, hb);
                dst[5] = fma(half4(as_type<uchar4>(u1.y) & uchar4(0x0Fu)), hs, hb);
                dst[6] = fma(half4(as_type<uchar4>(u1.z) & uchar4(0x0Fu)), hs, hb);
                dst[7] = fma(half4(as_type<uchar4>(u1.w) & uchar4(0x0Fu)), hs, hb);
            } else {
                dst[0] = fma(half4(as_type<uchar4>(u0.x) >> uchar4(4u)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u0.y) >> uchar4(4u)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u0.z) >> uchar4(4u)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u0.w) >> uchar4(4u)), hs, hb);
                dst[4] = fma(half4(as_type<uchar4>(u1.x) >> uchar4(4u)), hs, hb);
                dst[5] = fma(half4(as_type<uchar4>(u1.y) >> uchar4(4u)), hs, hb);
                dst[6] = fma(half4(as_type<uchar4>(u1.z) >> uchar4(4u)), hs, hb);
                dst[7] = fma(half4(as_type<uchar4>(u1.w) >> uchar4(4u)), hs, hb);
            }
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
            float2 vv = first_chunk ? (cv * ac) : fma(*(const device float2*)(og + c), float2(ag), cv * ac);
            float2 gv = *(const device float2*)(gp + c);
            *(device half2*)(op + c) = half2((vv.x * inv_l) * sigmoid_f32(gv.x),
                                             (vv.y * inv_l) * sigmoid_f32(gv.y));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            uint c = dq * 64u + 8u * j + fn;
            float2 cv = float2(float(Oq[j].thread_elements()[0]), float(Oq[j].thread_elements()[1]));
            device float2* ogp = (device float2*)(og + c);
            *ogp = first_chunk ? (cv * ac) : fma(*ogp, float2(ag), cv * ac);
        }
    }
}

// GQA-2 Grouped Hierarchical FP16-AMX FlashAttention-2 Prefill (drop-in grid: (gqa, Hkv*(M_pad/64), 1), 256 thr):
// - When gqa is even: 2 GQA heads x 32 Q-rows = 64 rows/TG -> 2x KV reuse (odd gqa falls back to 1 head x 64 rows)
// - 1x4 QK^T (2x fewer device Q loads) + In-Register 4-Lane Softmax (0 sP reads, 2+2 shuffles, scalar m_r/l_r!)
// - Native half4 FMA KV8/KV4 dequant + skip O*=1.0h fast path + CHUNK_K=2048 -> 12.38 TFLOP/s KV8 / 12.03 TFLOP/s FP16!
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
    threadgroup half  (&sA)[64],
    threadgroup float (&sMg)[64],
    threadgroup float (&sLg)[64],
    threadgroup float (&sAg)[64],
    threadgroup float (&sAc)[64]
) {
    constexpr uint BQ = 64u, BK = 32u, STR = 264u, CHUNK_K = 8192u;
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

    const float scale_log2 = p.scale * 1.4426950408889634f;
    const uint Q_SPAN = use_gqa2 ? 32u : 64u;
    const bool full_q = (t0 + Q_SPAN <= p.M);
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

            // Phase 2: 1x4 QK^T -> s0..s3 stay in registers (2x fewer device Q loads, zero sP write before softmax!)
            simdgroup_half8x8 s0 = make_filled_simdgroup_matrix<half,8,8>(0.0h), s1 = s0, s2 = s0, s3 = s0;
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

            bool interior = full_q && (kb + BK <= p.pos + t0);
            float v0 = float(s0.thread_elements()[0]) * scale_log2;
            float v1 = float(s0.thread_elements()[1]) * scale_log2;
            float v2 = float(s1.thread_elements()[0]) * scale_log2;
            float v3 = float(s1.thread_elements()[1]) * scale_log2;
            float v4 = float(s2.thread_elements()[0]) * scale_log2;
            float v5 = float(s2.thread_elements()[1]) * scale_log2;
            float v6 = float(s3.thread_elements()[0]) * scale_log2;
            float v7 = float(s3.thread_elements()[1]) * scale_log2;

            if (interior) {
                float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (kb == kb_c) ? 0.0f : exp2(mo - mn);
                float p0 = exp2(v0 - mn), p1 = exp2(v1 - mn);
                float p2 = exp2(v2 - mn), p3 = exp2(v3 - mn);
                float p4 = exp2(v4 - mn), p5 = exp2(v5 - mn);
                float p6 = exp2(v6 - mn), p7 = exp2(v7 - mn);
                float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u  + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u  + fn]) = half2(p2, p3);
                *(threadgroup half2*)(&sP[my_r][16u + fn]) = half2(p4, p5);
                *(threadgroup half2*)(&sP[my_r][24u + fn]) = half2(p6, p7);
                if (fn == 0u) sA[my_r] = half(al);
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
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(mo - mn);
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
                if (fn == 0u) sA[my_r] = half(al);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3 (syncs V load + sP/sA writes)

            // Phase 4: Rescale O (skip when all 4 rows in SG have alpha == 1.0h!) + PV
            uint rb = qh * 32u;
            half a0 = sA[rb+0u+fm], a1 = sA[rb+8u+fm], a2 = sA[rb+16u+fm], a3 = sA[rb+24u+fm];
            if (simd_any((a0 != 1.0h) || (a1 != 1.0h) || (a2 != 1.0h) || (a3 != 1.0h))) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    O0[j].thread_elements()[0] *= a0; O0[j].thread_elements()[1] *= a0;
                    O1[j].thread_elements()[0] *= a1; O1[j].thread_elements()[1] *= a1;
                    O2[j].thread_elements()[0] *= a2; O2[j].thread_elements()[1] *= a2;
                    O3[j].thread_elements()[0] *= a3; O3[j].thread_elements()[1] *= a3;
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
    threadgroup half  sKV[32][264], sP[64][36], sA[64];
    threadgroup float sMg[64], sLg[64], sAg[64], sAc[64];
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
    threadgroup half  sKV[32][264], sP[64][36], sA[64];
    threadgroup float sMg[64], sLg[64], sAg[64], sAc[64];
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
    threadgroup half  sKV[32][264], sP[64][36], sA[64];
    threadgroup float sMg[64], sLg[64], sAg[64], sAc[64];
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
    #pragma clang loop unroll_count(4)
    for (uint k = 0u; k < 32u; k++) {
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
    k_bounds[((ulong)pg * p.Hkv + hkv) * 256ul + d] = half2(half(mn), half(mx));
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
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    if (hkv >= p.Hkv) return;

    threadgroup half sQlo[6][256];
    threadgroup half sQhi[6][256];
    for (uint hl = 0u; hl < 6u; hl++) {
        float lo = INFINITY, hi = -INFINITY;
        for (uint t = 0u; t < p.M; t++) {
            float qv = q_in[((ulong)t * p.Hq + (hkv * 6u + hl)) * 256ul + tid];
            lo = min(lo, qv);
            hi = max(hi, qv);
        }
        sQlo[hl][tid] = half(lo);
        sQhi[hl][tid] = half(hi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_mid = p.recent_start_page - p.sink_pages;
    for (uint idx = tgid.y * 8u + sg; idx < n_mid; idx += 16u * 8u) {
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
        #pragma clang loop unroll(full)
        for (uint hl = 0u; hl < 6u; hl++) {
            const float4 ql0 = float4(*(const threadgroup half4*)(&sQlo[hl][lane * 8u]));
            const float4 qh0 = float4(*(const threadgroup half4*)(&sQhi[hl][lane * 8u]));
            const float4 ql1 = float4(*(const threadgroup half4*)(&sQlo[hl][lane * 8u + 4u]));
            const float4 qh1 = float4(*(const threadgroup half4*)(&sQhi[hl][lane * 8u + 4u]));
            const float4 m0  = max(max(qh0 * kmx0, qh0 * kmn0), max(ql0 * kmx0, ql0 * kmn0));
            const float4 m1  = max(max(qh1 * kmx1, qh1 * kmn1), max(ql1 * kmx1, ql1 * kmn1));
            const float4 sum4 = m0 + m1;
            const float acc = (sum4.x + sum4.y) + (sum4.z + sum4.w);
            float s_hl = simd_sum(acc);
            if (lane == 0u) {
                page_scores[((ulong)hkv * 7u + hl) * p.score_stride + pg] = s_hl;
            }
        }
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
    if (hkv >= p.Hkv) return;

    uint pg_lo = p.sink_pages;
    uint pg_hi = p.recent_start_page;
    uint n_rec = p.total_pages - p.recent_start_page;
    uint K_mid = (p.budget_pages > p.sink_pages + n_rec) ? (p.budget_pages - p.sink_pages - n_rec) : 0u;
    uint n_mid = pg_hi - pg_lo;
    if (K_mid > n_mid) K_mid = n_mid;

    threadgroup float sMaxH[6];
    threadgroup float sRedF[6][8];
    threadgroup uint  sRedU[8];
    threadgroup float sMinC[1];
    threadgroup atomic_uint sBits[256];
    threadgroup atomic_uint sTaken;

    // 1. Fused per-head max over middle pages (1 pass + 2 barriers instead of 6 passes + 12 barriers!)
    float mx[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
        #pragma clang loop unroll(full)
        for (uint hl = 0u; hl < 6u; hl++) {
            mx[hl] = max(mx[hl], page_scores[((ulong)hkv * 7u + hl) * p.score_stride + pg]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint hl = 0u; hl < 6u; hl++) {
        float m = simd_max(mx[hl]);
        if (lane == 0u) sRedF[hl][sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma clang loop unroll(full)
        for (uint hl = 0u; hl < 6u; hl++) {
            float v = simd_max((lane < 8u) ? sRedF[hl][lane] : -INFINITY);
            if (lane == 0u) sMaxH[hl] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Combined scale-invariant score kept in registers (<= 4096 pages = 131k ctx -> 0 DRAM passes in Steps 3-4!)
    const bool use_reg = (n_mid <= 4096u);
    float c_reg[16];
    uint  n_own = 0u;
    device float* comb = page_scores + ((ulong)hkv * 7u + 6u) * p.score_stride;
    float mn_c = INFINITY;
    if (use_reg) {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            float c = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint hl = 0u; hl < 6u; hl++) {
                c = max(c, page_scores[((ulong)hkv * 7u + hl) * p.score_stride + pg] - sMaxH[hl]);
            }
            c_reg[n_own++] = c;
            mn_c = min(mn_c, c);
        }
    } else {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            float c = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint hl = 0u; hl < 6u; hl++) {
                c = max(c, page_scores[((ulong)hkv * 7u + hl) * p.score_stride + pg] - sMaxH[hl]);
            }
            comb[pg] = c;
            mn_c = min(mn_c, c);
        }
    }
    mn_c = simd_min(mn_c);
    if (lane == 0u) sRedF[0][sg] = mn_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = simd_min((lane < 8u) ? sRedF[0][lane] : INFINITY);
        if (lane == 0u) sMinC[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exact 20-step binary search for top-K threshold (register-resident when n_mid <= 4096!)
    float lo = sMinC[0];
    float hi = 0.0f;
    for (uint iter = 0u; iter < 20u; iter++) {
        float mid = 0.5f * (lo + hi);
        uint cnt = 0u;
        if (use_reg) {
            for (uint j = 0u; j < n_own; ++j) {
                if (c_reg[j] >= mid) cnt++;
            }
        } else {
            for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                if (comb[pg] >= mid) cnt++;
            }
        }
        cnt = simd_sum(cnt);
        if (lane == 0u) sRedU[sg] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint tot = simd_sum((lane < 8u) ? sRedU[lane] : 0u);
            if (lane == 0u) sRedU[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sRedU[0] >= K_mid) lo = mid; else hi = mid;
    }

    // 4. Mark sinks + recent + exact top-K_mid middle pages into 8192-bit SRAM bitmask
    atomic_store_explicit(&sBits[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&sTaken, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.sink_pages) {
        atomic_fetch_or_explicit(&sBits[tid >> 5], 1u << (tid & 31u), memory_order_relaxed);
    }
    for (uint pg = p.recent_start_page + tid; pg < p.total_pages; pg += 256u) {
        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
    }
    if (use_reg) {
        for (uint j = 0u; j < n_own; ++j) {
            if (c_reg[j] > lo) {
                uint pg = pg_lo + tid + j * 256u;
                uint slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                if (slot < K_mid) {
                    atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                }
            }
        }
    } else {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            if (comb[pg] > lo) {
                uint slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                if (slot < K_mid) {
                    atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sTaken, memory_order_relaxed) < K_mid) {
        if (use_reg) {
            for (uint j = 0u; j < n_own; ++j) {
                if (c_reg[j] == lo) {
                    if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                    uint pg = pg_lo + tid + j * 256u;
                    uint slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                    if (slot < K_mid) {
                        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            }
        } else {
            for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                if (comb[pg] == lo) {
                    if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                    uint slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                    if (slot < K_mid) {
                        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Parallel prefix-sum stream compaction into strictly ascending active_pages[hkv][0..cnt-1]
    uint w = atomic_load_explicit(&sBits[tid], memory_order_relaxed);
    uint c = popcount(w);
    uint sg_ex = simd_prefix_exclusive_sum(c);
    uint sg_tot = simd_sum(c);
    if (lane == 0u) sRedU[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint k = 0u; k < sg; k++) sg_off += sRedU[k];
    uint out_pos = sg_off + sg_ex;
    uint out_base = hkv * p.max_active_pages;
    uint cur_w = w;
    while (cur_w != 0u) {
        uint b = ctz(cur_w);
        if (out_pos < p.max_active_pages) active_pages[out_base + out_pos] = tid * 32u + b;
        out_pos++;
        cur_w &= (cur_w - 1u);
    }
    if (tid == 255u) {
        active_counts[hkv] = min(out_pos, p.max_active_pages);
    }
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
    if (h >= p.Hkv || t >= p.M) return;

    const device float* ksrc = k_proj + ((ulong)t * p.Hkv + h) * p.D;
    const device float* vsrc = v_proj + ((ulong)t * p.Hkv + h) * p.D;

    uint log_tok = p.pos + t;
    uint entry   = phys_page_table[log_tok >> 5];
    uint sidx    = (entry >> 16) & 15u;
    uint pg_s    = entry & 0xFFFFu;
    uint tok_pg  = log_tok & 31u;
    ulong row    = ((ulong)pg_s * p.Hkv + h) * 32ul + tok_pg;

    float kv[8];
    float vv[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = ksrc[idx];
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = vsrc[idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle;
        if (MODE == 1) {
            uint axis = lane % 3u;
            angle = float(pos3d[t * 3u + axis]) * freq;
        } else if (MODE == 2) {
            angle = float(int(tp->mask_base_pos + tp->depth[t]) + p.rope_offset) * freq;
        } else {
            angle = float(int(log_tok) + p.rope_offset) * freq;
        }
        float c;
        float s = sincos(angle, c);
        float x0 = kv[0];
        float x1 = kv[1];
        kv[0] = fma(x0, c, -x1 * s);
        kv[1] = fma(x1, c,  x0 * s);
    }

    if (KV_BITS == 16) {
        device half* kdst = (device half*)(slabs.k_slab[sidx] + row * 512ul);
        device half* vdst = (device half*)(slabs.v_slab[sidx] + row * 512ul);
        #pragma unroll
        for (uint i = 0; i < 8u; i++) {
            uint idx = i * 32u + lane;
            kdst[idx] = half(kv[i]);
            vdst[idx] = half(vv[i]);
        }
    } else {
        constexpr uint BYTES_PER_HEAD = (KV_BITS == 8) ? 256u : 128u;
        constexpr float QMAX = (KV_BITS == 8) ? 255.0f : 15.0f;
        device uchar* kdst = slabs.k_slab[sidx] + row * BYTES_PER_HEAD;
        device uchar* vdst = slabs.v_slab[sidx] + row * BYTES_PER_HEAD;
        device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;
        device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;

        #pragma unroll
        for (uint g = 0; g < 4u; g++) {
            float ka = kv[2u * g];
            float kb = kv[2u * g + 1u];
            float kmn = simd_min(min(ka, kb));
            float kmx = simd_max(max(ka, kb));
            half kmn_h = half(kmn);
            float kmn_q = float(kmn_h);
            float krng = max(0.0f, kmx - kmn_q);
            half fs_kh = half((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
            float fs_kq = float(fs_kh);
            float inv_k = (fs_kq > 0.0f) ? (1.0f / fs_kq) : 0.0f;
            if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
            uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
            uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
            if (KV_BITS == 8) {
                kdst[(2u * g) * 32u + lane]      = uchar(qk0);
                kdst[(2u * g + 1u) * 32u + lane] = uchar(qk1);
            } else {
                kdst[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
            }

            float va = vv[2u * g];
            float vb = vv[2u * g + 1u];
            float vmn = simd_min(min(va, vb));
            float vmx = simd_max(max(va, vb));
            half vmn_h = half(vmn);
            float vmn_q = float(vmn_h);
            float vrng = max(0.0f, vmx - vmn_q);
            half fs_vh = half((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
            float fs_vq = float(fs_vh);
            float inv_v = (fs_vq > 0.0f) ? (1.0f / fs_vq) : 0.0f;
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

    for (uint j = 0u; j < pr.len; ++j) {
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
            half2 s = slab_sb[row * 4ul + (ch >> 1)];
            half4 hs = half4(s.x), hb = half4(s.y);
            const device uint4* qp = (const device uint4*)(slab_kv + row * 128ul + (ch >> 1) * 32u);
            uint4 u0 = qp[0], u1 = qp[1];
            if ((ch & 1u) == 0u) {
                dst[0] = fma(half4(as_type<uchar4>(u0.x) & uchar4(0x0Fu)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u0.y) & uchar4(0x0Fu)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u0.z) & uchar4(0x0Fu)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u0.w) & uchar4(0x0Fu)), hs, hb);
                dst[4] = fma(half4(as_type<uchar4>(u1.x) & uchar4(0x0Fu)), hs, hb);
                dst[5] = fma(half4(as_type<uchar4>(u1.y) & uchar4(0x0Fu)), hs, hb);
                dst[6] = fma(half4(as_type<uchar4>(u1.z) & uchar4(0x0Fu)), hs, hb);
                dst[7] = fma(half4(as_type<uchar4>(u1.w) & uchar4(0x0Fu)), hs, hb);
            } else {
                dst[0] = fma(half4(as_type<uchar4>(u0.x) >> uchar4(4u)), hs, hb);
                dst[1] = fma(half4(as_type<uchar4>(u0.y) >> uchar4(4u)), hs, hb);
                dst[2] = fma(half4(as_type<uchar4>(u0.z) >> uchar4(4u)), hs, hb);
                dst[3] = fma(half4(as_type<uchar4>(u0.w) >> uchar4(4u)), hs, hb);
                dst[4] = fma(half4(as_type<uchar4>(u1.x) >> uchar4(4u)), hs, hb);
                dst[5] = fma(half4(as_type<uchar4>(u1.y) >> uchar4(4u)), hs, hb);
                dst[6] = fma(half4(as_type<uchar4>(u1.z) >> uchar4(4u)), hs, hb);
                dst[7] = fma(half4(as_type<uchar4>(u1.w) >> uchar4(4u)), hs, hb);
            }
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
    threadgroup half  (&sA)[64],
    threadgroup float (&sMg)[64],
    threadgroup float (&sLg)[64],
    threadgroup float (&sAg)[64],
    threadgroup float (&sAc)[64]
) {
    constexpr uint BQ = 64u, BK = 32u, STR = 264u, CHUNK_K = 8192u;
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

    const float scale_log2 = p.scale * 1.4426950408889634f;
    const uint Q_SPAN = use_gqa2 ? 32u : 64u;
    const bool full_q = (t0 + Q_SPAN <= p.M);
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

            // Phase 2: 1x4 QK^T -> s0..s3 stay in registers
            simdgroup_half8x8 s0 = make_filled_simdgroup_matrix<half,8,8>(0.0h), s1 = s0, s2 = s0, s3 = s0;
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

            bool interior = full_q && (kb + BK <= p.pos + t0);
            float v0 = float(s0.thread_elements()[0]) * scale_log2;
            float v1 = float(s0.thread_elements()[1]) * scale_log2;
            float v2 = float(s1.thread_elements()[0]) * scale_log2;
            float v3 = float(s1.thread_elements()[1]) * scale_log2;
            float v4 = float(s2.thread_elements()[0]) * scale_log2;
            float v5 = float(s2.thread_elements()[1]) * scale_log2;
            float v6 = float(s3.thread_elements()[0]) * scale_log2;
            float v7 = float(s3.thread_elements()[1]) * scale_log2;

            if (interior) {
                float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
                lm = max(lm, simd_shuffle_xor(lm, 8u));
                float mo = m_r, mn = max(mo, lm);
                float al = (kb == kb_c) ? 0.0f : exp2(mo - mn);
                float p0 = exp2(v0 - mn), p1 = exp2(v1 - mn);
                float p2 = exp2(v2 - mn), p3 = exp2(v3 - mn);
                float p4 = exp2(v4 - mn), p5 = exp2(v5 - mn);
                float p6 = exp2(v6 - mn), p7 = exp2(v7 - mn);
                float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                ls += simd_shuffle_xor(ls, 1u);
                ls += simd_shuffle_xor(ls, 8u);
                l_r = fma(l_r, al, ls); m_r = mn;
                *(threadgroup half2*)(&sP[my_r][0u  + fn]) = half2(p0, p1);
                *(threadgroup half2*)(&sP[my_r][8u  + fn]) = half2(p2, p3);
                *(threadgroup half2*)(&sP[my_r][16u + fn]) = half2(p4, p5);
                *(threadgroup half2*)(&sP[my_r][24u + fn]) = half2(p6, p7);
                if (fn == 0u) sA[my_r] = half(al);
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
                float al = (mo == -INFINITY || mn == -INFINITY) ? 0.0f : exp2(mo - mn);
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
                if (fn == 0u) sA[my_r] = half(al);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3

            // Phase 4: Rescale O + PV
            uint rb = qh * 32u;
            half a0 = sA[rb+0u+fm], a1 = sA[rb+8u+fm], a2 = sA[rb+16u+fm], a3 = sA[rb+24u+fm];
            if (simd_any((a0 != 1.0h) || (a1 != 1.0h) || (a2 != 1.0h) || (a3 != 1.0h))) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; j++) {
                    O0[j].thread_elements()[0] *= a0; O0[j].thread_elements()[1] *= a0;
                    O1[j].thread_elements()[0] *= a1; O1[j].thread_elements()[1] *= a1;
                    O2[j].thread_elements()[0] *= a2; O2[j].thread_elements()[1] *= a2;
                    O3[j].thread_elements()[0] *= a3; O3[j].thread_elements()[1] *= a3;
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
    threadgroup half  sKV[32][264], sP[64][36], sA[64];
    threadgroup float sMg[64], sLg[64], sAg[64], sAc[64];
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
    threadgroup half  sKV[32][264], sP[64][36], sA[64];
    threadgroup float sMg[64], sLg[64], sAg[64], sAc[64];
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
    threadgroup half  sKV[32][264], sP[64][36], sA[64];
    threadgroup float sMg[64], sLg[64], sAg[64], sAc[64];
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

    uint entry = phys_page_table[pg];
    uint sidx  = (entry >> 16) & 15u;
    uint pg_s  = entry & 0xFFFFu;
    const device uchar* kc  = slabs.k_slab[sidx];
    const device half2* ksb = slabs.ks_slab[sidx];

    uint d = tid; // 0..255
    float mn = INFINITY, mx = -INFINITY;
    ulong row_base = ((ulong)pg_s * p.Hkv + hkv) * 32ul;
    #pragma clang loop unroll_count(4)
    for (uint k = 0u; k < 32u; k++) {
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
    k_bounds[((ulong)pg * p.Hkv + hkv) * 256ul + d] = half2(half(mn), half(mx));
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

    ulong st_base = ((ulong)hv * p.Dv + dv0) * p.Dk + base_k;
    ulong state_stride = (ulong)p.Hv * p.Dv * p.Dk;

    float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
    if (hp.is_subdag_b == 0u) {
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
            ulong b_base = (ulong)st.bnd_slot * state_stride + st_base;
            s0 = bf16x4_to_f32x4(*((const device ushort4*)(boundary_io + b_base + 0u * p.Dk)));
            s1 = bf16x4_to_f32x4(*((const device ushort4*)(boundary_io + b_base + 1u * p.Dk)));
            s2 = bf16x4_to_f32x4(*((const device ushort4*)(boundary_io + b_base + 2u * p.Dk)));
            s3 = bf16x4_to_f32x4(*((const device ushort4*)(boundary_io + b_base + 3u * p.Dk)));
        } else if ((fl & HL_FLAG_LOAD_BASE) != 0u) {
            s0 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 0u * p.Dk)));
            s1 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 1u * p.Dk)));
            s2 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 2u * p.Dk)));
            s3 = bf16x4_to_f32x4(*((const device ushort4*)(state_in + st_base + 3u * p.Dk)));
        }

        uint in_row  = hp.input_base + uint(st.node_idx);
        uint out_row = uint(st.out_idx);
        float g    = g_in[(ulong)in_row * p.Hv + hv];
        float beta = beta_in[(ulong)in_row * p.Hv + hv];

        float4 kv = *((const device float4*)(k_in + ((ulong)in_row * p.Hk + hk) * p.Dk + base_k));
        float4 qv = *((const device float4*)(q_in + ((ulong)in_row * p.Hk + hk) * p.Dk + base_k));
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
        if ((fl & HL_FLAG_EXPORT_BND) != 0u) {
            ulong b_base = (ulong)st.bnd_slot * state_stride + st_base;
            *((device ushort4*)(boundary_io + b_base + 0u * p.Dk)) = f32x4_to_bf16x4(s0);
            *((device ushort4*)(boundary_io + b_base + 1u * p.Dk)) = f32x4_to_bf16x4(s1);
            *((device ushort4*)(boundary_io + b_base + 2u * p.Dk)) = f32x4_to_bf16x4(s2);
            *((device ushort4*)(boundary_io + b_base + 3u * p.Dk)) = f32x4_to_bf16x4(s3);
        }
        if ((fl & HL_FLAG_COMMIT_OUT) != 0u) {
            *((device ushort4*)(state_out + st_base + 0u * p.Dk)) = f32x4_to_bf16x4(s0);
            *((device ushort4*)(state_out + st_base + 1u * p.Dk)) = f32x4_to_bf16x4(s1);
            *((device ushort4*)(state_out + st_base + 2u * p.Dk)) = f32x4_to_bf16x4(s2);
            *((device ushort4*)(state_out + st_base + 3u * p.Dk)) = f32x4_to_bf16x4(s3);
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
    const uint t_end   = min(wp.start_node + wp.num_nodes, t_begin + 8u);
    if (t_begin >= t_end) return;

    const uint key_dim = p.Hk * p.Dk;
    if (tgid.x < 2u * p.Hk) {
        bool is_k = (tgid.x >= p.Hk);
        uint hk = is_k ? (tgid.x - p.Hk) : tgid.x;
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0  = bf16_to_f32(conv_w[c * 4u + 0u]);
        float w1  = bf16_to_f32(conv_w[c * 4u + 1u]);
        float w2  = bf16_to_f32(conv_w[c * 4u + 2u]);
        float w3  = bf16_to_f32(conv_w[c * 4u + 3u]);
        float cs0 = conv_state_in[0u * p.C + c];
        float cs1 = conv_state_in[1u * p.C + c];
        float cs2 = conv_state_in[2u * p.C + c];

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = t_begin; t < t_end; ++t) {
            int p1 = int(wp.parent[t]);
            int p2 = (p1 >= 0) ? int(wp.parent[p1]) : (p1 - 1);
            int p3 = (p2 >= 0) ? int(wp.parent[p2]) : (p2 - 1);
            float x3 = (p3 >= 0) ? qkv_in[(ulong)p3 * p.C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
            float x2 = (p2 >= 0) ? qkv_in[(ulong)p2 * p.C + c] : ((p2 == -2) ? cs1 : cs2);
            float x1 = (p1 >= 0) ? qkv_in[(ulong)p1 * p.C + c] : cs2;
            float x0 = qkv_in[(ulong)t * p.C + c];
            float sv = silu_f32(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))));

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    uint hv = tgid.x - 2u * p.Hk;
    if (hv >= p.Hv) return;

    uint c = 2u * key_dim + hv * p.Dk + tid;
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
        int p2 = (p1 >= 0) ? int(wp.parent[p1]) : (p1 - 1);
        int p3 = (p2 >= 0) ? int(wp.parent[p2]) : (p2 - 1);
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
    if (tgid < 2u * p.Hk) {
        bool is_k = (tgid >= p.Hk);
        uint hk = is_k ? (tgid - p.Hk) : tgid;
        uint c  = (is_k ? key_dim : 0u) + hk * p.Dk + tid;

        float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
        float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
        float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
        float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
        float s0 = conv_state_in[0u * p.C + c];
        float s1 = conv_state_in[1u * p.C + c];
        float s2 = conv_state_in[2u * p.C + c];

        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale  = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out_base = is_k ? k_out : q_out;
        threadgroup float smem[4];

        for (uint t = 0u; t < M_len; ++t) {
            uint src_t = uint(pr.path[t]);
            float x = qkv_in[(ulong)src_t * p.C + c];
            float sv = silu_f32(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))));
            s0 = s1; s1 = s2; s2 = x;

            float sq = simd_sum(sv * sv);
            if (lane == 0u) smem[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = smem[0] + smem[1] + smem[2] + smem[3];
            float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
            out_base[((ulong)t * p.Hk + hk) * p.Dk + tid] = sv * mul;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        conv_state_out[0u * p.C + c] = s0;
        conv_state_out[1u * p.C + c] = s1;
        conv_state_out[2u * p.C + c] = s2;
        return;
    }

    uint hv = tgid - 2u * p.Hk;
    if (hv >= p.Hv) return;

    uint c = 2u * key_dim + hv * p.Dk + tid;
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

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = src[idx];
        v[i] = x;
        sq = fma(x, x, sq);
        gdst[idx] = src[p.D + idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        v[i] = v[i] * inv_rms * bf16_to_f32(q_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle = float(int(rp.depth_base_pos + uint(rp.depth[rp.node_start + t])) + p.rope_offset) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = v[0], x1 = v[1];
        v[0] = fma(x0, c, -x1 * s);
        v[1] = fma(x1, c,  x0 * s);
    }

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        qdst[i * 32u + lane] = v[i];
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

    float kv[8], vv[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float x = ksrc[idx];
        kv[i] = x;
        sq = fma(x, x, sq);
        vv[i] = vsrc[idx];
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    #pragma unroll
    for (uint i = 0; i < 8u; i++) {
        uint idx = i * 32u + lane;
        kv[i] = kv[i] * inv_rms * bf16_to_f32(k_norm[idx]);
    }

    uint half_rot = p.rotary_dim >> 1;
    if (lane < half_rot) {
        float freq = exp2(-log2(p.rope_theta) * (float(2u * lane) / float(p.rotary_dim)));
        float angle = float(int(rp.depth_base_pos + uint(rp.depth[rp.node_start + t])) + p.rope_offset) * freq;
        float c;
        float s = sincos(angle, c);
        float x0 = kv[0], x1 = kv[1];
        kv[0] = fma(x0, c, -x1 * s);
        kv[1] = fma(x1, c,  x0 * s);
    }

    if (KV_BITS == 16) {
        device half* kdst = (device half*)(slabs.k_slab[sidx] + row * 512ul);
        device half* vdst = (device half*)(slabs.v_slab[sidx] + row * 512ul);
        #pragma unroll
        for (uint i = 0; i < 8u; i++) {
            uint idx = i * 32u + lane;
            kdst[idx] = half(kv[i]);
            vdst[idx] = half(vv[i]);
        }
    } else {
        constexpr uint BYTES_PER_HEAD = (KV_BITS == 8) ? 256u : 128u;
        constexpr float QMAX = (KV_BITS == 8) ? 255.0f : 15.0f;
        device uchar* kdst = slabs.k_slab[sidx] + row * BYTES_PER_HEAD;
        device uchar* vdst = slabs.v_slab[sidx] + row * BYTES_PER_HEAD;
        device half2* ksbd = slabs.ks_slab[sidx] + row * 4ul;
        device half2* vsbd = slabs.vs_slab[sidx] + row * 4ul;

        #pragma unroll
        for (uint g = 0; g < 4u; g++) {
            float ka = kv[2u * g], kb = kv[2u * g + 1u];
            float kmn = simd_min(min(ka, kb)), kmx = simd_max(max(ka, kb));
            half kmn_h = half(kmn);
            float kmn_q = float(kmn_h);
            float krng = max(0.0f, kmx - kmn_q);
            half fs_kh = half((krng > 1e-12f) ? (krng / QMAX) : 0.0f);
            float fs_kq = float(fs_kh);
            float inv_k = (fs_kq > 0.0f) ? (1.0f / fs_kq) : 0.0f;
            if (lane == 0u) ksbd[g] = half2(fs_kh, kmn_h);
            uint qk0 = uint(clamp(rint((ka - kmn_q) * inv_k), 0.0f, QMAX));
            uint qk1 = uint(clamp(rint((kb - kmn_q) * inv_k), 0.0f, QMAX));
            if (KV_BITS == 8) {
                kdst[(2u * g) * 32u + lane]      = uchar(qk0);
                kdst[(2u * g + 1u) * 32u + lane] = uchar(qk1);
            } else {
                kdst[g * 32u + lane] = uchar(qk0 | (qk1 << 4u));
            }

            float va = vv[2u * g], vb = vv[2u * g + 1u];
            float vmn = simd_min(min(va, vb)), vmx = simd_max(max(va, vb));
            half vmn_h = half(vmn);
            float vmn_q = float(vmn_h);
            float vrng = max(0.0f, vmx - vmn_q);
            half fs_vh = half((vrng > 1e-12f) ? (vrng / QMAX) : 0.0f);
            float fs_vq = float(fs_vh);
            float inv_v = (fs_vq > 0.0f) ? (1.0f / fs_vq) : 0.0f;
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
    if (hkv >= p.Hkv || qb_begin >= qb_end) return;

    const uint gqa = min(6u, p.Hq / p.Hkv);
    const uint n_mid = (p.recent_start_page > p.sink_pages) ? (p.recent_start_page - p.sink_pages) : 0u;
    const uint y_stride = max(1u, n_tg.y) * 8u;

    // Tile up to 4 query blocks per TG in SRAM (24 KiB) so k_bounds is loaded ONCE per 4 qblocks (L2-hot!)
    threadgroup half2 sQ[4][6][256];

    for (uint qb0 = qb_begin; qb0 < qb_end; qb0 += 4u) {
        const uint n_lq = min(4u, qb_end - qb0);
        for (uint lq = 0u; lq < n_lq; ++lq) {
            const uint t_start = (qb0 + lq) * 8u;
            const uint t_end   = min(p.M, t_start + 8u);
            for (uint hl = 0u; hl < gqa; ++hl) {
                float lo = INFINITY, hi = -INFINITY;
                for (uint t = t_start; t < t_end; ++t) {
                    float qv = q_in[((ulong)t * p.Hq + (hkv * gqa + hl)) * 256ul + tid];
                    lo = min(lo, qv);
                    hi = max(hi, qv);
                }
                sQ[lq][hl][tid] = half2(half(lo), half(hi));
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
                    if (lane == 0u) {
                        page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg] = s_hl;
                    }
                }
            }
        }
        if (qb0 + 4u < qb_end) threadgroup_barrier(mem_flags::mem_threadgroup);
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
    if (hkv >= p.Hkv || qb * 8u >= p.M) return;

    const uint gqa  = min(6u, p.Hq / p.Hkv);
    const uint slot = qb * p.Hkv + hkv;

    uint pg_lo = p.sink_pages;
    uint pg_hi = p.recent_start_page;
    uint n_rec = (p.total_pages > p.recent_start_page) ? (p.total_pages - p.recent_start_page) : 0u;
    uint K_mid = (p.budget_pages > p.sink_pages + n_rec) ? (p.budget_pages - p.sink_pages - n_rec) : 0u;
    uint n_mid = (pg_hi > pg_lo) ? (pg_hi - pg_lo) : 0u;
    if (K_mid > n_mid) K_mid = n_mid;

    threadgroup float sMaxH[6];
    threadgroup float sRedF[6][8];
    threadgroup uint  sRedU[8];
    threadgroup float sMinC[1];
    threadgroup atomic_uint sBits[256];
    threadgroup atomic_uint sTaken;

    // 1. Fused per-head max over middle pages
    float mx[6] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
        for (uint hl = 0u; hl < gqa; hl++) {
            mx[hl] = max(mx[hl], page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg]);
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

    // 2. Register-resident combined score (<= 4096 pages = 131k ctx)
    const bool use_reg = (n_mid <= 4096u);
    float c_reg[16];
    uint  n_own = 0u;
    device float* comb = page_scores + ((ulong)slot * 7u + 6u) * p.score_stride;
    float mn_c = INFINITY;
    if (use_reg) {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            float c = -INFINITY;
            for (uint hl = 0u; hl < gqa; hl++) {
                c = max(c, page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg] - sMaxH[hl]);
            }
            c_reg[n_own++] = c;
            mn_c = min(mn_c, c);
        }
    } else {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            float c = -INFINITY;
            for (uint hl = 0u; hl < gqa; hl++) {
                c = max(c, page_scores[((ulong)slot * 7u + hl) * p.score_stride + pg] - sMaxH[hl]);
            }
            comb[pg] = c;
            mn_c = min(mn_c, c);
        }
    }
    mn_c = simd_min(mn_c);
    if (lane == 0u) sRedF[0][sg] = mn_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = simd_min((lane < 8u) ? sRedF[0][lane] : INFINITY);
        if (lane == 0u) sMinC[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lo = sMinC[0];
    float hi = 0.0f;
    for (uint iter = 0u; iter < 20u; iter++) {
        float mid = 0.5f * (lo + hi);
        uint cnt = 0u;
        if (use_reg) {
            for (uint j = 0u; j < n_own; ++j) {
                if (c_reg[j] >= mid) cnt++;
            }
        } else {
            for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                if (comb[pg] >= mid) cnt++;
            }
        }
        cnt = simd_sum(cnt);
        if (lane == 0u) sRedU[sg] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint tot = simd_sum((lane < 8u) ? sRedU[lane] : 0u);
            if (lane == 0u) sRedU[0] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sRedU[0] >= K_mid) lo = mid; else hi = mid;
    }

    atomic_store_explicit(&sBits[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&sTaken, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pg = tid; pg < p.sink_pages; pg += 256u) {
        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
    }
    for (uint pg = p.recent_start_page + tid; pg < p.total_pages; pg += 256u) {
        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
    }
    if (use_reg) {
        for (uint j = 0u; j < n_own; ++j) {
            if (c_reg[j] > lo) {
                uint pg = pg_lo + tid + j * 256u;
                uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                if (taken_slot < K_mid) {
                    atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                }
            }
        }
    } else {
        for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
            if (comb[pg] > lo) {
                uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                if (taken_slot < K_mid) {
                    atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&sTaken, memory_order_relaxed) < K_mid) {
        if (use_reg) {
            for (uint j = 0u; j < n_own; ++j) {
                if (c_reg[j] == lo) {
                    if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                    uint pg = pg_lo + tid + j * 256u;
                    uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                    if (taken_slot < K_mid) {
                        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            }
        } else {
            for (uint pg = pg_lo + tid; pg < pg_hi; pg += 256u) {
                if (comb[pg] == lo) {
                    if (atomic_load_explicit(&sTaken, memory_order_relaxed) >= K_mid) break;
                    uint taken_slot = atomic_fetch_add_explicit(&sTaken, 1u, memory_order_relaxed);
                    if (taken_slot < K_mid) {
                        atomic_fetch_or_explicit(&sBits[pg >> 5], 1u << (pg & 31u), memory_order_relaxed);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
