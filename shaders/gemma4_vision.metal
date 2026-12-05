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
    uint pad0;
    uint pad1;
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

struct G4vAttnArgs {
    uint N;
    uint n_head;
    uint head_dim; // <= 128
    uint pad;
};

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
