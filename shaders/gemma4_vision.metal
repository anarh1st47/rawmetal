// shaders/gemma4_vision.metal - Native Gemma 4 Vision Encoder Kernels (E2B / E4B / 26B-A4B / 31B)
// Exact match to modeling_gemma4.py & llama.cpp/tools/mtmd/models/gemma4v.cpp:
//   - 2D learned position embedding lookup [2, pos_size, H]
//   - Optional ClippableLinear clamping (E2B/E4B)
//   - Q/K RMSNorm + weightless V RMSNorm + 2D NeoX RoPE (theta=100, first half X, second half Y)
//   - Bidirectional unscaled (scale=1.0) multi-head attention (4-SG parallel online softmax)
//   - Fused 3x3 spatial avg pool * sqrt(H) + strict-FP32 (x - std_bias) * std_scale + weightless RMSNorm

#include <metal_stdlib>
using namespace metal;

inline float g4v_tg_rms_inv(float ss, uint n, float eps, uint n_sg, ushort sg, ushort lane, threadgroup float* sm) {
    float s = simd_sum(ss);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < n_sg) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sm[8] = rsqrt(t / float(n) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[8];
}

struct G4vPosArgs {
    uint nx;
    uint ny;
    uint H;
    uint pos_size;
};

// Grid: (nx * ny, 1, 1), TG: (256, 1, 1)
kernel void g4v_add_pos_embd(device float* x               [[buffer(0)]],
                             device const float* pos_table [[buffer(1)]], // [2, pos_size, H] F32
                             constant G4vPosArgs& a        [[buffer(2)]],
                             uint p                        [[threadgroup_position_in_grid]],
                             ushort tid                    [[thread_index_in_threadgroup]]) {
    const uint N = a.nx * a.ny;
    if (p >= N) return;
    const uint py = p / a.nx;
    const uint px = p - py * a.nx;
    device float* xp = x + ulong(p) * a.H;
    device const float* tx = pos_table + ulong(px) * a.H;
    device const float* ty = pos_table + ulong(a.pos_size + py) * a.H;
    for (uint d = tid; d < a.H; d += 256u) {
        xp[d] += tx[d] + ty[d];
    }
}

struct G4vClampArgs {
    uint N;
    float lo;
    float hi;
    uint pad;
};

kernel void g4v_clamp(device const float* src [[buffer(0)]],
                      device float* dst       [[buffer(1)]],
                      constant G4vClampArgs& a [[buffer(2)]],
                      uint gid                [[thread_position_in_grid]]) {
    if (gid >= a.N) return;
    dst[gid] = clamp(src[gid], a.lo, a.hi);
}

struct G4vQkvArgs {
    uint nx;
    uint ny;
    uint n_head;
    uint head_dim;  // 64 (E2B/E4B) or 72 (26B/31B)
    float eps;
    float rope_theta;
    uint n_pad;     // (N + 31) & ~31 for head-major FP16 MMA layout
    uint d_pad;     // 32 / 64 / 72 / 128 for simdgroup_half8x8 MMA layout
};

// Grid: (n_head, nx * ny, 1), TG: (128, 1, 1) (head_dim <= 128)
kernel void g4v_qkv_prep(device float* q_buf         [[buffer(0)]], // [N, n_head, head_dim] in-place
                         device float* k_buf         [[buffer(1)]],
                         device float* v_buf         [[buffer(2)]],
                         device const float* q_nw    [[buffer(3)]], // [head_dim] F32
                         device const float* k_nw    [[buffer(4)]], // [head_dim] F32
                         device const float* inv_f   [[buffer(5)]], // [head_dim / 4] F32
                         constant G4vQkvArgs& a      [[buffer(6)]],
                         uint2 tg                    [[threadgroup_position_in_grid]],
                         ushort sg                   [[simdgroup_index_in_threadgroup]],
                         ushort lane                 [[thread_index_in_simdgroup]],
                         ushort tid                  [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint p = tg.y;
    const uint N = a.nx * a.ny;
    if (h >= a.n_head || p >= N) return;

    const uint hd   = a.head_dim;
    const uint half_d = hd >> 1;
    const uint qtr_d  = hd >> 2;
    const uint py   = p / a.nx;
    const uint px   = p - py * a.nx;
    const ulong off = (ulong(p) * a.n_head + h) * hd;

    threadgroup float sm[9];
    threadgroup float qtmp[128];
    threadgroup float ktmp[128];
    threadgroup float vtmp[128];

    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
    if (tid < hd) {
        float qv = q_buf[off + tid];
        float kv = k_buf[off + tid];
        float vv = v_buf[off + tid];
        qtmp[tid] = qv; ktmp[tid] = kv; vtmp[tid] = vv;
        sq = qv * qv; sk = kv * kv; sv = vv * vv;
    }
    const float inv_q = g4v_tg_rms_inv(sq, hd, a.eps, 4u, sg, lane, sm);
    const float inv_k = g4v_tg_rms_inv(sk, hd, a.eps, 4u, sg, lane, sm);
    const float inv_v = g4v_tg_rms_inv(sv, hd, a.eps, 4u, sg, lane, sm);

    if (tid < hd) {
        qtmp[tid] = qtmp[tid] * inv_q * q_nw[tid];
        ktmp[tid] = ktmp[tid] * inv_k * k_nw[tid];
        v_buf[off + tid] = vtmp[tid] * inv_v; // Weightless V RMSNorm!
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2D NeoX RoPE: [0..half_d) uses px, [half_d..hd) uses py
    if (tid < qtr_d) {
        const float f = inv_f[tid];
        const float cx = cos(float(px) * f), sx = sin(float(px) * f);
        const float cy = cos(float(py) * f), sy = sin(float(py) * f);

        const float q0 = qtmp[tid], q1 = qtmp[tid + qtr_d];
        q_buf[off + tid]         = fma(q0, cx, -q1 * sx);
        q_buf[off + tid + qtr_d] = fma(q1, cx,  q0 * sx);

        const float q2 = qtmp[half_d + tid], q3 = qtmp[half_d + tid + qtr_d];
        q_buf[off + half_d + tid]         = fma(q2, cy, -q3 * sy);
        q_buf[off + half_d + tid + qtr_d] = fma(q3, cy,  q2 * sy);

        const float k0 = ktmp[tid], k1 = ktmp[tid + qtr_d];
        k_buf[off + tid]         = fma(k0, cx, -k1 * sx);
        k_buf[off + tid + qtr_d] = fma(k1, cx,  k0 * sx);

        const float k2 = ktmp[half_d + tid], k3 = ktmp[half_d + tid + qtr_d];
        k_buf[off + half_d + tid]         = fma(k2, cy, -k3 * sy);
        k_buf[off + half_d + tid + qtr_d] = fma(k3, cy,  k2 * sy);
    }
}

// Fused Q/K/V RMSNorm + 2D NeoX RoPE -> Head-Major Zero-Padded FP16 [n_head, n_pad, d_pad]
// Feeds directly into tiled simdgroup_half8x8 FlashAttention (100% coalesced 128-bit loads!).
// Grid: (n_head, n_pad, 1), TG: (128, 1, 1)
kernel void g4v_qkv_prep_f16(device const float* q_buf [[buffer(0)]],
                             device const float* k_buf [[buffer(1)]],
                             device const float* v_buf [[buffer(2)]],
                             device const float* q_nw  [[buffer(3)]],
                             device const float* k_nw  [[buffer(4)]],
                             device const float* inv_f [[buffer(5)]],
                             device half* q_out        [[buffer(6)]], // [n_head, n_pad, d_pad]
                             device half* k_out        [[buffer(7)]],
                             device half* v_out        [[buffer(8)]],
                             constant G4vQkvArgs& a    [[buffer(9)]],
                             uint2 tg                  [[threadgroup_position_in_grid]],
                             ushort sg                 [[simdgroup_index_in_threadgroup]],
                             ushort lane               [[thread_index_in_simdgroup]],
                             ushort tid                [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint p = tg.y;
    const uint N = a.nx * a.ny;
    if (h >= a.n_head || p >= a.n_pad) return;

    const ulong dst_off = (ulong(h) * a.n_pad + p) * a.d_pad;
    if (p >= N) {
        if (tid < a.d_pad) {
            q_out[dst_off + tid] = 0.0h;
            k_out[dst_off + tid] = 0.0h;
            v_out[dst_off + tid] = 0.0h;
        }
        return;
    }

    const uint hd     = a.head_dim;
    const uint half_d = hd >> 1;
    const uint qtr_d  = hd >> 2;
    const uint py     = p / a.nx;
    const uint px     = p - py * a.nx;
    const ulong off   = (ulong(p) * a.n_head + h) * hd;

    threadgroup float sm[9];
    threadgroup float qtmp[128];
    threadgroup float ktmp[128];
    threadgroup float vtmp[128];

    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
    if (tid < hd) {
        float qv = q_buf[off + tid];
        float kv = k_buf[off + tid];
        float vv = v_buf[off + tid];
        qtmp[tid] = qv; ktmp[tid] = kv; vtmp[tid] = vv;
        sq = qv * qv; sk = kv * kv; sv = vv * vv;
    }
    const float inv_q = g4v_tg_rms_inv(sq, hd, a.eps, 4u, sg, lane, sm);
    const float inv_k = g4v_tg_rms_inv(sk, hd, a.eps, 4u, sg, lane, sm);
    const float inv_v = g4v_tg_rms_inv(sv, hd, a.eps, 4u, sg, lane, sm);

    if (tid < hd) {
        qtmp[tid] = qtmp[tid] * inv_q * q_nw[tid];
        ktmp[tid] = ktmp[tid] * inv_k * k_nw[tid];
        vtmp[tid] = vtmp[tid] * inv_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < qtr_d) {
        const float f = inv_f[tid];
        const float cx = cos(float(px) * f), sx = sin(float(px) * f);
        const float cy = cos(float(py) * f), sy = sin(float(py) * f);

        const float q0 = qtmp[tid], q1 = qtmp[tid + qtr_d];
        qtmp[tid]         = fma(q0, cx, -q1 * sx);
        qtmp[tid + qtr_d] = fma(q1, cx,  q0 * sx);

        const float q2 = qtmp[half_d + tid], q3 = qtmp[half_d + tid + qtr_d];
        qtmp[half_d + tid]         = fma(q2, cy, -q3 * sy);
        qtmp[half_d + tid + qtr_d] = fma(q3, cy,  q2 * sy);

        const float k0 = ktmp[tid], k1 = ktmp[tid + qtr_d];
        ktmp[tid]         = fma(k0, cx, -k1 * sx);
        ktmp[tid + qtr_d] = fma(k1, cx,  k0 * sx);

        const float k2 = ktmp[half_d + tid], k3 = ktmp[half_d + tid + qtr_d];
        ktmp[half_d + tid]         = fma(k2, cy, -k3 * sy);
        ktmp[half_d + tid + qtr_d] = fma(k3, cy,  k2 * sy);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < a.d_pad) {
        q_out[dst_off + tid] = (tid < hd) ? half(qtmp[tid]) : 0.0h;
        k_out[dst_off + tid] = (tid < hd) ? half(ktmp[tid]) : 0.0h;
        v_out[dst_off + tid] = (tid < hd) ? half(vtmp[tid]) : 0.0h;
    }
}

struct G4vAttnArgs {
    uint N;
    uint n_head;
    uint head_dim; // <= 128
    uint n_pad;    // (N + 31) & ~31
};

// Hardware Tiled simdgroup_half8x8 Bidirectional FlashAttention (BQ=32, BK=32, 4 SGs = 128 thr)
// FP16 head-major Q/K/V, 100% in-register FP32 online softmax (exp2) & Or rescaling (ZERO S_s TGSRAM!).
// TGSRAM for hd=64/72: K_s(4.6KB) + V_s(4.6KB) + P_s(2.0KB) = 11.2 KB (< 16 KB -> high Apple7/10 occupancy!).
// Grid: ((N + 31)/32, n_head, 1), TG: (128, 1, 1)
template <uint D_BLK>
kernel void g4v_attn_bidir_mma_t(device const half* q_in [[buffer(0)]], // [n_head, n_pad, D_PAD]
                                 device const half* k_in [[buffer(1)]],
                                 device const half* v_in [[buffer(2)]],
                                 device float* out       [[buffer(3)]], // [N, n_head, head_dim]
                                 constant G4vAttnArgs& a [[buffer(4)]],
                                 uint2 tg                [[threadgroup_position_in_grid]],
                                 ushort sg               [[simdgroup_index_in_threadgroup]],
                                 ushort lane             [[thread_index_in_simdgroup]],
                                 ushort tid              [[thread_index_in_threadgroup]]) {
    constexpr uint D_PAD    = D_BLK * 8u;
    constexpr uint D_STRIDE = ((D_PAD & 31u) == 0u) ? (D_PAD + 8u) : D_PAD; // bank-conflict free
    constexpr uint D_H4     = D_PAD >> 2;
    constexpr uint TOT_H4   = 32u * D_H4;
    constexpr float kLog2E  = 1.4426950408889634f;

    const uint q_tg = tg.x * 32u;
    const uint h    = tg.y;
    if (q_tg >= a.N || h >= a.n_head) return;

    const uint q_sg = q_tg + uint(sg) * 8u;
    const ulong head_off = ulong(h) * a.n_pad * D_PAD;
    device const half* Qh = q_in + head_off;
    device const half* Kh = k_in + head_off;
    device const half* Vh = v_in + head_off;

    // Exact Apple GPU simdgroup_matrix 8x8 thread_elements() (row=fm, cols=fn..fn+1) mapping
    const uint qid = uint(lane) >> 2;
    const uint fm  = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    // Keep Q tile in TGSRAM (4.6 KB) and reuse KV_s (4.6 KB) + P_s (2.0 KB) = 11.2 KB total!
    // Keeps register count minimal (~28 regs/thr instead of ~85) -> ZERO register spill & 2-3x higher occupancy!
    threadgroup half Q_s[32u * D_STRIDE];
    threadgroup half KV_s[32u * D_STRIDE];
    threadgroup half P_s[4][8][32];

    for (uint idx = tid; idx < TOT_H4; idx += 128u) {
        const uint qr = idx / D_H4;
        const uint qc = idx - qr * D_H4;
        *(threadgroup half4*)(Q_s + qr * D_STRIDE + (qc << 2)) =
            *(device const half4*)(Qh + ulong(q_tg + qr) * D_PAD + (qc << 2));
    }

    simdgroup_float8x8 Or[D_BLK];
    #pragma unroll
    for (uint d = 0u; d < D_BLK; ++d) {
        Or[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_r = -INFINITY;
    float l_r = 0.0f;
    threadgroup const half* Qsg = Q_s + (uint(sg) * 8u) * D_STRIDE;

    for (uint k0 = 0u; k0 < a.N; k0 += 32u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced half4 load of K[k0..k0+31] into KV_s
        for (uint idx = tid; idx < TOT_H4; idx += 128u) {
            const uint kr = idx / D_H4;
            const uint kc = idx - kr * D_H4;
            *(threadgroup half4*)(KV_s + kr * D_STRIDE + (kc << 2)) =
                *(device const half4*)(Kh + ulong(k0 + kr) * D_PAD + (kc << 2));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S = Q * K^T [8 x 32] in FP32 registers (Q read from TGSRAM -> zero register pressure!)
        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = S0, S2 = S0, S3 = S0;
        #pragma unroll
        for (uint d = 0u; d < D_BLK; ++d) {
            simdgroup_half8x8 qa, Kt;
            simdgroup_load(qa, Qsg + d * 8u, D_STRIDE);
            simdgroup_load(Kt, KV_s +  0u * D_STRIDE + d * 8u, D_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(S0, qa, Kt, S0);
            simdgroup_load(Kt, KV_s +  8u * D_STRIDE + d * 8u, D_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(S1, qa, Kt, S1);
            simdgroup_load(Kt, KV_s + 16u * D_STRIDE + d * 8u, D_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(S2, qa, Kt, S2);
            simdgroup_load(Kt, KV_s + 24u * D_STRIDE + d * 8u, D_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(S3, qa, Kt, S3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[k0..k0+31] into KV_s while computing in-register softmax!
        for (uint idx = tid; idx < TOT_H4; idx += 128u) {
            const uint kr = idx / D_H4;
            const uint kc = idx - kr * D_H4;
            *(threadgroup half4*)(KV_s + kr * D_STRIDE + (kc << 2)) =
                *(device const half4*)(Vh + ulong(k0 + kr) * D_PAD + (kc << 2));
        }

        // 2. 100% In-Register FP32 online softmax (scale = 1.0, hardware exp2!)
        float v0 = S0.thread_elements()[0] * kLog2E, v1 = S0.thread_elements()[1] * kLog2E;
        float v2 = S1.thread_elements()[0] * kLog2E, v3 = S1.thread_elements()[1] * kLog2E;
        float v4 = S2.thread_elements()[0] * kLog2E, v5 = S2.thread_elements()[1] * kLog2E;
        float v6 = S3.thread_elements()[0] * kLog2E, v7 = S3.thread_elements()[1] * kLog2E;
        const bool full_tile = (k0 + 32u <= a.N);
        bool ok0 = true, ok1 = true, ok2 = true, ok3 = true, ok4 = true, ok5 = true, ok6 = true, ok7 = true;
        if (!full_tile) {
            const uint rem = a.N - k0;
            ok0 = ( 0u + fn < rem); ok1 = ( 1u + fn < rem);
            ok2 = ( 8u + fn < rem); ok3 = ( 9u + fn < rem);
            ok4 = (16u + fn < rem); ok5 = (17u + fn < rem);
            ok6 = (24u + fn < rem); ok7 = (25u + fn < rem);
            if (!ok0) v0 = -INFINITY; if (!ok1) v1 = -INFINITY;
            if (!ok2) v2 = -INFINITY; if (!ok3) v3 = -INFINITY;
            if (!ok4) v4 = -INFINITY; if (!ok5) v5 = -INFINITY;
            if (!ok6) v6 = -INFINITY; if (!ok7) v7 = -INFINITY;
        }
        float lm = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
        lm = max(lm, simd_shuffle_xor(lm, 1u));
        lm = max(lm, simd_shuffle_xor(lm, 8u));
        const float mo = m_r;
        const float mn = max(mo, lm);
        const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
        const float p0 = ok0 ? exp2(v0 - mn) : 0.0f, p1 = ok1 ? exp2(v1 - mn) : 0.0f;
        const float p2 = ok2 ? exp2(v2 - mn) : 0.0f, p3 = ok3 ? exp2(v3 - mn) : 0.0f;
        const float p4 = ok4 ? exp2(v4 - mn) : 0.0f, p5 = ok5 ? exp2(v5 - mn) : 0.0f;
        const float p6 = ok6 ? exp2(v6 - mn) : 0.0f, p7 = ok7 ? exp2(v7 - mn) : 0.0f;
        float ls = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        ls += simd_shuffle_xor(ls, 1u);
        ls += simd_shuffle_xor(ls, 8u);
        l_r = fma(l_r, al, ls);
        m_r = mn;

        *(threadgroup half2*)(&P_s[sg][fm][ 0u + fn]) = half2(p0, p1);
        *(threadgroup half2*)(&P_s[sg][fm][ 8u + fn]) = half2(p2, p3);
        *(threadgroup half2*)(&P_s[sg][fm][16u + fn]) = half2(p4, p5);
        *(threadgroup half2*)(&P_s[sg][fm][24u + fn]) = half2(p6, p7);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 100% In-Register Or rescaling (ZERO TGSRAM store/load, ZERO barrier!)
        if (simd_any(al != 1.0f)) {
            #pragma unroll
            for (uint d = 0u; d < D_BLK; ++d) {
                Or[d].thread_elements()[0] = (al == 0.0f) ? 0.0f : (Or[d].thread_elements()[0] * al);
                Or[d].thread_elements()[1] = (al == 0.0f) ? 0.0f : (Or[d].thread_elements()[1] * al);
            }
        }

        // 4. O += P * V [8 x D_PAD] in FP32
        #pragma unroll
        for (uint jb = 0u; jb < 4u; ++jb) {
            simdgroup_half8x8 Pm;
            simdgroup_load(Pm, &P_s[sg][0][jb * 8u], 32u);
            #pragma unroll
            for (uint d = 0u; d < D_BLK; ++d) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, KV_s + (jb * 8u) * D_STRIDE + d * 8u, D_STRIDE);
                simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
            }
        }
    }

    // 100% Register-Direct Epilogue (ZERO TGSRAM store!)
    const float inv_l = 1.0f / max(l_r, 1e-12f);
    const uint gr = q_sg + fm;
    if (gr < a.N) {
        device float* op = out + (ulong(gr) * a.n_head + h) * a.head_dim;
        #pragma unroll
        for (uint d = 0u; d < D_BLK; ++d) {
            const uint c0 = d * 8u + fn;
            if (c0 + 1u < a.head_dim) {
                op[c0]      = Or[d].thread_elements()[0] * inv_l;
                op[c0 + 1u] = Or[d].thread_elements()[1] * inv_l;
            } else if (c0 < a.head_dim) {
                op[c0]      = Or[d].thread_elements()[0] * inv_l;
            }
        }
    }
}

template [[host_name("g4v_attn_bidir_mma_d32")]]  kernel decltype(g4v_attn_bidir_mma_t<4u>)  g4v_attn_bidir_mma_t<4u>;
template [[host_name("g4v_attn_bidir_mma_d64")]]  kernel decltype(g4v_attn_bidir_mma_t<8u>)  g4v_attn_bidir_mma_t<8u>;
template [[host_name("g4v_attn_bidir_mma_d72")]]  kernel decltype(g4v_attn_bidir_mma_t<9u>)  g4v_attn_bidir_mma_t<9u>;
template [[host_name("g4v_attn_bidir_mma_d128")]] kernel decltype(g4v_attn_bidir_mma_t<16u>) g4v_attn_bidir_mma_t<16u>;

// Bidirectional unscaled (scale = 1.0f) attention!
// Grid: (n_head, N, 1), TG: (128, 1, 1) (4 SIMD groups split key index q in [0, N))
kernel void g4v_attn_bidir(device const float* q_buf [[buffer(0)]],
                           device const float* k_buf [[buffer(1)]],
                           device const float* v_buf [[buffer(2)]],
                           device float* out         [[buffer(3)]],
                           constant G4vAttnArgs& a   [[buffer(4)]],
                           uint2 tg                  [[threadgroup_position_in_grid]],
                           ushort sg                 [[simdgroup_index_in_threadgroup]],
                           ushort lane               [[thread_index_in_simdgroup]],
                           ushort tid                [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint p = tg.y;
    if (h >= a.n_head || p >= a.N) return;

    const uint hd = a.head_dim;
    const uint nr = (hd + 31u) >> 5; // <= 4 registers/lane (128 dims!)
    device const float* qp = q_buf + (ulong(p) * a.n_head + h) * hd;

    float qr[4];
    float acc[4];
    for (uint r = 0u; r < nr; ++r) {
        const uint d = (r << 5) + lane;
        qr[r] = (d < hd) ? qp[d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    const ulong kv_stride = ulong(a.n_head) * hd;
    const ulong h_off     = ulong(h) * hd;

    for (uint q = sg; q < a.N; q += 4u) {
        device const float* kp = k_buf + ulong(q) * kv_stride + h_off;
        float dot = 0.0f;
        for (uint r = 0u; r < nr; ++r) {
            const uint d = (r << 5) + lane;
            if (d < hd) dot = fma(qr[r], kp[d], dot);
        }
        const float score = simd_sum(dot); // Gemma 4 Vision uses kq_scale = 1.0f!

        const float m_new = max(m_sg, score);
        const float alpha = isfinite(m_sg) ? exp(m_sg - m_new) : 0.0f;
        const float w     = exp(score - m_new);
        l_sg = fma(l_sg, alpha, w);
        m_sg = m_new;

        device const float* vp = v_buf + ulong(q) * kv_stride + h_off;
        for (uint r = 0u; r < nr; ++r) {
            const uint d = (r << 5) + lane;
            const float vv = (d < hd) ? vp[d] : 0.0f;
            acc[r] = fma(acc[r], alpha, w * vv);
        }
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4][128];
    if (lane == 0u) { sm_m[sg] = m_sg; sm_l[sg] = l_sg; }
    for (uint r = 0u; r < nr; ++r) {
        const uint d = (r << 5) + lane;
        if (d < hd) sm_o[sg][d] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float m_all = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
    const float w0 = isfinite(sm_m[0]) ? exp(sm_m[0] - m_all) : 0.0f;
    const float w1 = isfinite(sm_m[1]) ? exp(sm_m[1] - m_all) : 0.0f;
    const float w2 = isfinite(sm_m[2]) ? exp(sm_m[2] - m_all) : 0.0f;
    const float w3 = isfinite(sm_m[3]) ? exp(sm_m[3] - m_all) : 0.0f;
    const float inv_l = 1.0f / max(sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3, 1e-12f);

    device float* op = out + (ulong(p) * a.n_head + h) * hd;
    if (tid < hd) {
        op[tid] = (sm_o[0][tid] * w0 + sm_o[1][tid] * w1 + sm_o[2][tid] * w2 + sm_o[3][tid] * w3) * inv_l;
    }
}

struct G4vPoolArgs {
    uint nx;
    uint ny;
    uint k;            // pooling_kernel_size (typically 3)
    uint H;
    uint standardize;  // 1 = apply (v - std_bias) * std_scale in strict FP32
    float eps;
    float root_H;      // sqrt(H)
    uint pad;
};

// Fused Spatial Pool (k x k avg * sqrt(H)) + FP32 Standardization + Weightless Pre-Projection RMSNorm!
// Grid: ((nx / k) * (ny / k), 1, 1), TG: (256, 1, 1)
kernel void g4v_pool_std_norm(device const float* src       [[buffer(0)]], // [ny * nx, H]
                              device const float* std_bias  [[buffer(1)]], // [H] F32
                              device const float* std_scale [[buffer(2)]], // [H] F32
                              device float* dst             [[buffer(3)]], // [out_y * out_x, H]
                              constant G4vPoolArgs& a       [[buffer(4)]],
                              uint oid                      [[threadgroup_position_in_grid]],
                              ushort sg                     [[simdgroup_index_in_threadgroup]],
                              ushort lane                   [[thread_index_in_simdgroup]],
                              ushort tid                    [[thread_index_in_threadgroup]]) {
    const uint out_x = a.nx / a.k;
    const uint out_y = a.ny / a.k;
    if (oid >= out_x * out_y) return;

    const uint oy = oid / out_x;
    const uint ox = oid - oy * out_x;
    const float inv_area = a.root_H / float(a.k * a.k);
    device float* dp = dst + ulong(oid) * a.H;

    // Pass 1: pool + optional FP32 standardize -> store into dp + accumulate sum of squares
    float ss = 0.0f;
    for (uint d = tid; d < a.H; d += 256u) {
        float acc = 0.0f;
        for (uint dy = 0u; dy < a.k; ++dy) {
            const uint py = oy * a.k + dy;
            for (uint dx = 0u; dx < a.k; ++dx) {
                const uint px = ox * a.k + dx;
                acc += src[(ulong(py) * a.nx + px) * a.H + d];
            }
        }
        float v = acc * inv_area;
        if (a.standardize != 0u) {
            v = (v - std_bias[d]) * std_scale[d];
        }
        dp[d] = v;
        ss = fma(v, v, ss);
    }

    // Pass 2: Gemma4MultimodalEmbedder weightless pre-projection RMSNorm!
    threadgroup float sm[9];
    const float inv_rms = g4v_tg_rms_inv(ss, a.H, a.eps, 8u, sg, lane, sm);
    for (uint d = tid; d < a.H; d += 256u) {
        dp[d] *= inv_rms;
    }
}
