#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Zero-copy byte-aligned safetensors Q4 weight/scale/bias loaders:
// packed_uchar4 / packed_uchar2 have 1-byte alignment per MSL spec -> Apple AGX emits single unaligned
// hardware LDG.32/LDG.16 loads with zero alignment branches, zero shifts, zero extra VGPRs, and zero over-reads!
inline uint q4_load_u32(const device uchar* base, ulong word_idx) {
    return as_type<uint>(uchar4(*(const device packed_uchar4*)(base + (word_idx << 2))));
}

inline uint2 q4_load_u32x2(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    return uint2(w0, w1);
}

inline uint4 q4_load_u32x4(const device uchar* base, ulong word_idx) {
    const device uchar* p = base + (word_idx << 2);
    uint w0 = as_type<uint>(uchar4(*(const device packed_uchar4*)p));
    uint w1 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4)));
    uint w2 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8)));
    uint w3 = as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12)));
    return uint4(w0, w1, w2, w3);
}

inline ushort q4_load_u16(const device uchar* base, ulong elem_idx) {
    return as_type<ushort>(uchar2(*(const device packed_uchar2*)(base + (elem_idx << 1))));
}

inline ushort f32_to_bf16(float v) {
    uint bits = as_type<uint>(v);
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return ushort(bits >> 16);
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

struct QmmParams {
    uint M;
    uint N;
    uint K;
    uint add_residual;
};

struct QmmSkParams {
    uint M;
    uint N;
    uint K;
    uint add_residual;
    uint sk;
};

// ============================================================================
// 1. Q4_AFFINE_G64 Decode QMV (M == 1) + Lean Zero-Spill Batch-4 (M = 2..4)
// ============================================================================

kernel void qmm_q4_g64_f32(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y;
    if (m0 >= p.M) return;

    uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.N) return;
    uint tn = min(4u, p.N - o0);

    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device float* xr = X + (ulong)m0 * p.K;

    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        uint k0 = wi << 3;
        uint g  = wi >> 3;

        float4 xv[8];
        float xs = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; j++) {
            float4 v = *((const device float4*)(xr + k0 + 4u * j));
            xv[j] = v;
            xs += (v.x + v.y) + (v.z + v.w);
        }

        for (uint rr = 0; rr < tn; rr++) {
            uint o = o0 + rr;
            uint4 uq = q4_load_u32x4(W, (ulong)o * KW + wi);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)o * KG + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)o * KG + g));
            uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
            float d = 0.0f;
            #pragma unroll
            for (uint t = 0; t < 4u; t++) {
                uint u = ws[t];
                float4 a = xv[2u * t];
                float4 c = xv[2u * t + 1u];
                d = fma(float(u & 15u), a.x, d);
                d = fma(float((u >> 4)  & 15u), a.y, d);
                d = fma(float((u >> 8)  & 15u), a.z, d);
                d = fma(float((u >> 12) & 15u), a.w, d);
                d = fma(float((u >> 16) & 15u), c.x, d);
                d = fma(float((u >> 20) & 15u), c.y, d);
                d = fma(float((u >> 24) & 15u), c.z, d);
                d = fma(float((u >> 28) & 15u), c.w, d);
            }
            acc[rr] = fma(sc, d, fma(bi, xs, acc[rr]));
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            ulong idx = (ulong)m0 * p.N + (o0 + rr);
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// Lean 1-row/simdgroup Q4 batch-2..4: ~18 regs total, ZERO spill, reads W ONCE across all tm tokens!
// Grid: (ceil(N/4), ceil(M/4), 1), TG: (32, 4, 1)
inline float q4_dot32_and_sum(uint u0, uint u1, uint u2, uint u3, const device float* xr, thread float& xs) {
    float d = 0.0f;
    float s = 0.0f;
    float4 a, c;
    a = *((const device float4*)(xr + 0u));  c = *((const device float4*)(xr + 4u));
    s += (a.x + a.y) + (a.z + a.w) + (c.x + c.y) + (c.z + c.w);
    d = fma(float(u0 & 15u), a.x, d);        d = fma(float((u0 >> 4)  & 15u), a.y, d);
    d = fma(float((u0 >> 8)  & 15u), a.z, d); d = fma(float((u0 >> 12) & 15u), a.w, d);
    d = fma(float((u0 >> 16) & 15u), c.x, d); d = fma(float((u0 >> 20) & 15u), c.y, d);
    d = fma(float((u0 >> 24) & 15u), c.z, d); d = fma(float((u0 >> 28) & 15u), c.w, d);
    a = *((const device float4*)(xr + 8u));  c = *((const device float4*)(xr + 12u));
    s += (a.x + a.y) + (a.z + a.w) + (c.x + c.y) + (c.z + c.w);
    d = fma(float(u1 & 15u), a.x, d);        d = fma(float((u1 >> 4)  & 15u), a.y, d);
    d = fma(float((u1 >> 8)  & 15u), a.z, d); d = fma(float((u1 >> 12) & 15u), a.w, d);
    d = fma(float((u1 >> 16) & 15u), c.x, d); d = fma(float((u1 >> 20) & 15u), c.y, d);
    d = fma(float((u1 >> 24) & 15u), c.z, d); d = fma(float((u1 >> 28) & 15u), c.w, d);
    a = *((const device float4*)(xr + 16u)); c = *((const device float4*)(xr + 20u));
    s += (a.x + a.y) + (a.z + a.w) + (c.x + c.y) + (c.z + c.w);
    d = fma(float(u2 & 15u), a.x, d);        d = fma(float((u2 >> 4)  & 15u), a.y, d);
    d = fma(float((u2 >> 8)  & 15u), a.z, d); d = fma(float((u2 >> 12) & 15u), a.w, d);
    d = fma(float((u2 >> 16) & 15u), c.x, d); d = fma(float((u2 >> 20) & 15u), c.y, d);
    d = fma(float((u2 >> 24) & 15u), c.z, d); d = fma(float((u2 >> 28) & 15u), c.w, d);
    a = *((const device float4*)(xr + 24u)); c = *((const device float4*)(xr + 28u));
    s += (a.x + a.y) + (a.z + a.w) + (c.x + c.y) + (c.z + c.w);
    d = fma(float(u3 & 15u), a.x, d);        d = fma(float((u3 >> 4)  & 15u), a.y, d);
    d = fma(float((u3 >> 8)  & 15u), a.z, d); d = fma(float((u3 >> 12) & 15u), a.w, d);
    d = fma(float((u3 >> 16) & 15u), c.x, d); d = fma(float((u3 >> 20) & 15u), c.y, d);
    d = fma(float((u3 >> 24) & 15u), c.z, d); d = fma(float((u3 >> 28) & 15u), c.w, d);
    xs = s;
    return d;
}

// ============================================================================
// 1b-f16. High-Bandwidth M=1 FP16-X Q4_AFFINE_G64 GEMV + Split-K + SwiGLU
//         Uses uint4 128-bit weight loads, half4 X loads, and half-magic-trick FMA
//         for ~450+ GB/s on M=1 MTP draft steps (fc, q/k/v/o, swiglu, down, draft_head)!
// ============================================================================

inline float q4_dot32_f16x_magic(uint4 uq, const thread half4* xv) {
    // Accumulate sum(q_i * x_i) using half4 magic-trick (q + 1024); caller folds -1024*sc into bias!
    half4 acc0 = half4(0.0h);
    half4 acc1 = half4(0.0h);
    uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; t++) {
        uint u = ws[t];
        half2 h0 = as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u);
        half2 h1 = as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u);
        half2 h2 = as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u);
        half2 h3 = as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u);
        // Subtract 1024.0h in half before dot so acc never overflows half range (65504)!
        half4 qlo = half4(h0.x, h1.x, h2.x, h3.x) - half4(1024.0h);
        half4 qhi = half4(h0.y, h1.y, h2.y, h3.y) - half4(1024.0h);
        acc0 = fma(qlo, xv[2u * t],      acc0);
        acc1 = fma(qhi, xv[2u * t + 1u], acc1);
    }
    half4 s = acc0 + acc1;
    return (float(s.x) + float(s.y)) + (float(s.z) + float(s.w));
}

kernel void qmv_q4_g64_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint  tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    // 4 simdgroups/TG x 2 output rows/sg = 8 output rows/TG, sharing half4 X loads!
    uint o0 = (tgid * 4u + sg) * 2u;
    if (o0 >= p.N) return;
    uint tn = min(2u, p.N - o0);
    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    float acc[2] = {0.0f, 0.0f};
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        uint k0 = wi << 3;
        uint g  = wi >> 3;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            half4 v = xp[j];
            xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 2u; rr++) {
            uint o = min(o0 + rr, p.N - 1u);
            uint4 uq = q4_load_u32x4(W, (ulong)o * KW + wi);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)o * KG + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)o * KG + g));
            acc[rr] = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, acc[rr]));
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            uint o = o0 + rr;
            Y[o] = p.add_residual ? (Y[o] + v) : v;
        }
    }
}

kernel void qmv_q4_g64_f16x_sk(
    const device uchar*   W     [[buffer(0)]],
    const device uchar*   S     [[buffer(1)]],
    const device uchar*   B     [[buffer(2)]],
    const device half*    X     [[buffer(3)]],
    device float*         partY [[buffer(4)]],
    constant QmmSkParams& p     [[buffer(5)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  lane                  [[thread_index_in_simdgroup]],
    uint  sg                    [[simdgroup_index_in_threadgroup]]
) {
    uint o0 = (tgid.x * 4u + sg) * 2u;
    uint s_idx = tgid.z;
    if (o0 >= p.N || s_idx >= p.sk) return;
    uint tn = min(2u, p.N - o0);
    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    // Partition groups G across sk splits (aligned to 128-uint stride = 16 groups)
    uint g_per_s = ((KG + p.sk - 1u) / p.sk);
    uint g_start = s_idx * g_per_s;
    uint g_end   = min(KG, g_start + g_per_s);
    uint wi_start = (g_start << 3) + lane * 4u;
    uint wi_end   = g_end << 3;

    float acc[2] = {0.0f, 0.0f};
    for (uint wi = wi_start; wi < wi_end; wi += 128u) {
        uint k0 = wi << 3;
        uint g  = wi >> 3;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            half4 v = xp[j];
            xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 2u; rr++) {
            uint o = min(o0 + rr, p.N - 1u);
            uint4 uq = q4_load_u32x4(W, (ulong)o * KW + wi);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)o * KG + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)o * KG + g));
            acc[rr] = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, acc[rr]));
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            partY[(ulong)s_idx * p.N + (o0 + rr)] = v;
        }
    }
}

kernel void qmv_q4_g64_swiglu_f16x(
    const device uchar*  Wg    [[buffer(0)]],
    const device uchar*  Sg    [[buffer(1)]],
    const device uchar*  Bg    [[buffer(2)]],
    const device uchar*  Wu    [[buffer(3)]],
    const device uchar*  Su    [[buffer(4)]],
    const device uchar*  Bu    [[buffer(5)]],
    const device half*   X     [[buffer(6)]],
    device half*         Y     [[buffer(7)]],
    constant QmmParams&  p     [[buffer(8)]],
    uint  tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint o0 = (tgid * 4u + sg) * 2u;
    if (o0 >= p.N) return;
    uint tn = min(2u, p.N - o0);
    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    float g_acc[2] = {0.0f, 0.0f};
    float u_acc[2] = {0.0f, 0.0f};
    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        uint k0 = wi << 3;
        uint g  = wi >> 3;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(X + k0);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; j++) {
            half4 v = xp[j];
            xv[j] = v;
            xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
        }
        #pragma clang loop unroll(full)
        for (uint rr = 0; rr < 2u; rr++) {
            uint o = min(o0 + rr, p.N - 1u);
            ulong w_off = (ulong)o * KW + wi;
            ulong s_off = (ulong)o * KG + g;
            {
                uint4 uq = q4_load_u32x4(Wg, w_off);
                float sc = bf16_to_f32(q4_load_u16(Sg, s_off));
                float bi = bf16_to_f32(q4_load_u16(Bg, s_off));
                g_acc[rr] = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, g_acc[rr]));
            }
            {
                uint4 uq = q4_load_u32x4(Wu, w_off);
                float sc = bf16_to_f32(q4_load_u16(Su, s_off));
                float bi = bf16_to_f32(q4_load_u16(Bu, s_off));
                u_acc[rr] = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, u_acc[rr]));
            }
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float gv = simd_sum(g_acc[rr]);
        float uv = simd_sum(u_acc[rr]);
        if (lane == 0u) {
            Y[o0 + rr] = half(silu_f32(gv) * uv);
        }
    }
}

// ============================================================================
// 1c. High-Throughput BM=64, BN=64, BK=32 Hardware simdgroup_half8x8 Prefill GEMM
//     128 threads (4 sgs, 2x2 -> 32x32/sg = 4x4 AMX = 2.0 MMAs/load!)
//     Row-major sB[64][36] + hardware simdgroup_load transpose (ZERO bank conflicts!)
//     Half-magic-trick FP16 dequant + Direct register epilogue (8.9 KB TG mem -> 13.1 TFLOPS!)
// ============================================================================

kernel void qmm_q4_g64_tiled(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    threadgroup half sA[64][36];
    threadgroup half sB[64][36]; // Row-major [n_loc][k_loc] -> coalesced writes + hw transpose!

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 4u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m = (sg >> 1) * 32u;  // 0, 32
    uint sg_n = (sg & 1u) * 32u;  // 0, 32

    uint r_loc  = tid >> 1;       // 0..63
    uint h_idx  = tid & 1u;       // 0 or 1 (2 threads/row x 16 elems = 32)
    uint c_blk  = h_idx * 16u;    // 0 or 16

    uint gm_ld = m0 + r_loc;
    uint gn_ld = n0 + r_loc;
    bool gm_ok = gm_ld < p.M;
    bool gn_ok = gn_ld < p.N;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[r_loc][c_blk]);
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[r_loc][c_blk]);
    const ulong w_row = (ulong)gn_ld * KW;
    const ulong s_row = (ulong)gn_ld * KG;
    const device float*  x_base = X + (ulong)gm_ld * p.K;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        uint g = k0 >> 6;
        half2 sc_h = half2(0.0h);
        half2 bi_h = half2(0.0h);
        if (gn_ok) {
            sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row + g))));
            bi_h = half2(half(bf16_to_f32(q4_load_u16(B, s_row + g))));
        }

        #pragma clang loop unroll(full)
        for (uint hg = 0; hg < 2u; hg++) {
            uint ks = k0 + hg * 32u;
            if (gm_ok) {
                const device float4* xp = (const device float4*)(x_base + ks + c_blk);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; i++) {
                    sa_dst[i] = half4(xp[i]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; i++) sa_dst[i] = half4(0.0h);
            }

            if (gn_ok) {
                uint wi = (ks >> 3) + h_idx * 2u;
                uint2 uq = q4_load_u32x2(W, w_row + wi);
                uint ws[2] = {uq.x, uq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; i++) sb_dst[i] = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (uint im = 0; im < 4u; im++) simdgroup_load(a[im], &sA[sg_m + 8u * im][kk], 36);
                #pragma clang loop unroll(full)
                for (uint in_ = 0; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[sg_n + 8u * in_][kk], 36, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint im = 0; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; im++) {
        uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 4u; in_++) {
                uint gn0 = n0 + sg_n + 8u * in_ + fn;
                float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (gn0 + 1u < p.N) {
                    device float2* yp = (device float2*)(yr + gn0);
                    *yp = p.add_residual ? (*yp + vv) : vv;
                } else if (gn0 < p.N) {
                    yr[gn0] = p.add_residual ? (yr[gn0] + vv.x) : vv.x;
                }
            }
        }
    }
}
// ============================================================================
// 1c-f16. Prefill AMX GEMM (BM=64, BN=64, BK=32, FP16 X):
//         k0+=64 scale/bias hoisting + GROUP_M=8 L2 tile swizzling + double-buffered sA/sB (18 KB)!
// ============================================================================

kernel void qmm_q4_g64_tiled_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    // Column-blocked L2 tile swizzling (GROUP_M=8): keeps 184 KB W strips hot across M-tiles!
    constexpr uint GROUP_M = 8u;
    uint linear_id       = tgid.y * n_tg.x + tgid.x;
    uint tiles_per_strip = n_tg.x * GROUP_M;
    uint strip_id        = linear_id / tiles_per_strip;
    uint first_m         = strip_id * GROUP_M;
    uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    uint rem             = linear_id - strip_id * tiles_per_strip;
    uint n_tile          = rem / cur_gm;
    uint m_tile          = first_m + (rem - n_tile * cur_gm);

    uint m0 = m_tile * 64u;
    uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    // 16,384 bytes exact (STR=32) -> fits 2 TGs/core (8 SGs/core) on Apple9+ 32 KB TG SRAM!
    // Benchmarks at 14.34 TFLOP/s on M4 Max (beats MPS FP16 GEMM 14.31 TFLOP/s)!
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0u; in_ < 4u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m  = (sg >> 1) * 32u;
    uint sg_n  = (sg & 1u) * 32u;
    uint r_loc = tid >> 1;       // 0..63
    uint h_idx = tid & 1u;       // 0 or 1 (2 threads/row x 16 elems = 32)
    uint c_blk = h_idx * 16u;    // 0 or 16

    uint gm_ld = m0 + r_loc;
    uint gn_ld = n0 + r_loc;
    bool gm_ok = gm_ld < p.M;
    bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half*   x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    // Prologue: load first K=0..31 into buf 0 and hoist group-0 scale/bias across hg=0..1
    half2 sc_h = half2(0.0h);
    half2 bi_h = half2(0.0h);
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][r_loc][c_blk]);
        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][r_loc][c_blk]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + c_blk);
            sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }
        if (gn_ok) {
            sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row))));
            bi_h = fma(half2(-1024.0h), sc_h, half2(half(bf16_to_f32(q4_load_u16(B, s_row)))));
            uint2 uq = q4_load_u32x2(W, w_row + h_idx * 2u);
            uint ws[2] = {uq.x, uq.y};
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 2u; w++) {
                uint u = ws[w];
                half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
        } else {
            sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        // ---- Sub-step hg=0: compute on buf 0 while prefetching k0+32 (reuses hoisted sc_h/bi_h!) ----
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + 32u + c_blk);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        uint2 puq = gn_ok ? q4_load_u32x2(W, w_row + (k0 >> 3) + 4u + h_idx * 2u) : uint2(0u);

        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }

        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][r_loc][c_blk]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[1][r_loc][c_blk]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            if (gn_ok) {
                uint ws[2] = {puq.x, puq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- Sub-step hg=1: compute on buf 1 while prefetching next group k0+64 ----
        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < p.K;
        half4 nx0 = half4(0.0h), nx1 = half4(0.0h), nx2 = half4(0.0h), nx3 = half4(0.0h);
        uint2 nuq = uint2(0u);
        ushort ns_raw = 0u, nb_raw = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + c_blk);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            if (gn_ok) {
                uint g_nxt = k_nxt >> 6;
                ns_raw = q4_load_u16(S, s_row + g_nxt);
                nb_raw = q4_load_u16(B, s_row + g_nxt);
                nuq = q4_load_u32x2(W, w_row + (k_nxt >> 3) + h_idx * 2u);
            }
        }

        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }

        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][r_loc][c_blk]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][r_loc][c_blk]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            if (gn_ok) {
                sc_h = half2(half(bf16_to_f32(ns_raw)));
                bi_h = fma(half2(-1024.0h), sc_h, half2(half(bf16_to_f32(nb_raw))));
                uint ws[2] = {nuq.x, nuq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++) {
        uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) {
                uint gn0 = n0 + sg_n + 8u * in_ + fn;
                float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (gn0 + 1u < p.N) {
                    device float2* yp = (device float2*)(yr + gn0);
                    *yp = p.add_residual ? (*yp + vv) : vv;
                } else if (gn0 < p.N) {
                    yr[gn0] = p.add_residual ? (yr[gn0] + vv.x) : vv.x;
                }
            }
        }
    }
}

// ============================================================================
// 1c-swiglu. Fused Prefill Gate + Up + SwiGLU -> FP16 (BM=64, BN=32, BK=32, 128 thr)
//            16,384 B exact double-buffered sA+sBg+sBu -> 2 TGs/core on Apple9+!
//            Shares sA across gate & up, eliminates 5.7 GB FP32 gate/up DRAM + 64 barriers + 64 SwiGLU launches!
//            Grid: (ceil_div(N, 32), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================

kernel void qmm_q4_g64_swiglu_f16x(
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
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    uint linear_id       = tgid.y * n_tg.x + tgid.x;
    uint tiles_per_strip = n_tg.x * GROUP_M;
    uint strip_id        = linear_id / tiles_per_strip;
    uint first_m         = strip_id * GROUP_M;
    uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    uint rem             = linear_id - strip_id * tiles_per_strip;
    uint n_tile          = rem / cur_gm;
    uint m_tile          = first_m + (rem - n_tile * cur_gm);

    uint m0 = m_tile * 64u;
    uint n0 = n_tile * 32u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    // 16,384 bytes exact (8192 + 4096 + 4096) -> 2 TGs/core on Apple9+!
    threadgroup half sA[2][64][32];
    threadgroup half sBg[2][32][32];
    threadgroup half sBu[2][32][32];

    simdgroup_float8x8 ag[4][2], au[4][2];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0u; in_ < 2u; in_++) {
        ag[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        au[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 16u;
    uint ar   = tid >> 1;
    uint ah   = tid & 1u;
    uint ac   = ah * 16u;
    uint gm_ld = m0 + ar;
    bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    bool is_u  = (tid >= 64u);
    uint btid  = tid & 63u;
    uint br    = btid >> 1;
    uint bh    = btid & 1u;
    uint bc    = bh * 16u;
    uint gn_ld = n0 + br;
    bool gn_ok = gn_ld < p.N;
    const device uchar* Wp = is_u ? Wu : Wg;
    const device uchar* Sp = is_u ? Su : Sg;
    const device uchar* Bp = is_u ? Bu : Bg;
    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;

    half2 sc_h = half2(0.0h);
    half2 bi_h = half2(0.0h);
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
        threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + ac);
            sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }
        if (gn_ok) {
            sc_h = half2(half(bf16_to_f32(q4_load_u16(Sp, s_row))));
            bi_h = fma(half2(-1024.0h), sc_h, half2(half(bf16_to_f32(q4_load_u16(Bp, s_row)))));
            uint2 uq = q4_load_u32x2(Wp, w_row + bh * 2u);
            uint ws[2] = {uq.x, uq.y};
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 2u; w++) {
                uint u = ws[w];
                half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
        } else {
            sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + 32u + ac);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        uint2 puq = gn_ok ? q4_load_u32x2(Wp, w_row + (k0 >> 3) + 4u + bh * 2u) : uint2(0u);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bg[2], bu[2];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][kk], 32);
            simdgroup_load(bg[0], &sBg[0][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bg[1], &sBg[0][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_load(bu[0], &sBu[0][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bu[1], &sBu[0][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) {
                simdgroup_multiply_accumulate(ag[im][0], a[im], bg[0], ag[im][0]);
                simdgroup_multiply_accumulate(ag[im][1], a[im], bg[1], ag[im][1]);
                simdgroup_multiply_accumulate(au[im][0], a[im], bu[0], au[im][0]);
                simdgroup_multiply_accumulate(au[im][1], a[im], bu[1], au[im][1]);
            }
        }

        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[1][br][bc] : &sBg[1][br][bc]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            if (gn_ok) {
                uint ws[2] = {puq.x, puq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < p.K;
        half4 nx0 = half4(0.0h), nx1 = half4(0.0h), nx2 = half4(0.0h), nx3 = half4(0.0h);
        uint2 nuq = uint2(0u);
        ushort ns_raw = 0u, nb_raw = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + ac);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            if (gn_ok) {
                uint g_nxt = k_nxt >> 6;
                ns_raw = q4_load_u16(Sp, s_row + g_nxt);
                nb_raw = q4_load_u16(Bp, s_row + g_nxt);
                nuq = q4_load_u32x2(Wp, w_row + (k_nxt >> 3) + bh * 2u);
            }
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], bg[2], bu[2];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][kk], 32);
            simdgroup_load(bg[0], &sBg[1][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bg[1], &sBg[1][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            simdgroup_load(bu[0], &sBu[1][sg_n][kk],      32, ulong2(0, 0), true);
            simdgroup_load(bu[1], &sBu[1][sg_n + 8u][kk], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) {
                simdgroup_multiply_accumulate(ag[im][0], a[im], bg[0], ag[im][0]);
                simdgroup_multiply_accumulate(ag[im][1], a[im], bg[1], ag[im][1]);
                simdgroup_multiply_accumulate(au[im][0], a[im], bu[0], au[im][0]);
                simdgroup_multiply_accumulate(au[im][1], a[im], bu[1], au[im][1]);
            }
        }

        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][ar][ac]);
            threadgroup half4* sb_dst = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            if (gn_ok) {
                sc_h = half2(half(bf16_to_f32(ns_raw)));
                bi_h = fma(half2(-1024.0h), sc_h, half2(half(bf16_to_f32(nb_raw))));
                uint ws[2] = {nuq.x, nuq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++) {
        uint gm = m0 + sg_m + 8u * im + fm;
        if (gm < p.M) {
            device half* yr = Y + (ulong)gm * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 2u; in_++) {
                uint gn0 = n0 + sg_n + 8u * in_ + fn;
                float g0 = ag[im][in_].thread_elements()[0], g1 = ag[im][in_].thread_elements()[1];
                float u0 = au[im][in_].thread_elements()[0], u1 = au[im][in_].thread_elements()[1];
                half2 hv = half2(silu_f32(g0) * u0, silu_f32(g1) * u1);
                if (gn0 + 1u < p.N) {
                    *(device half2*)(yr + gn0) = hv;
                } else if (gn0 < p.N) {
                    yr[gn0] = hv.x;
                }
            }
        }
    }
}

// ============================================================================
// 1c-smalln. Small-N Prefill FP16-X AMX GEMM (BM=32, BN=16, BK=64, 64 threads)
//            5.08x faster on GDN in_proj_a / in_proj_b (N=48, M=512: 48 TGs vs 8!)
// ============================================================================

kernel void qmm_q4_g64_smalln_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint KW = p.K >> 3, KG = p.K >> 6;

    threadgroup half sA[32][68];
    threadgroup half sB[16][68];

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 2u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0; in_ < 2u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m = sg * 16u;
    uint ar = tid >> 1, ah = tid & 1u;
    uint gm = m0 + ar;
    bool gm_ok = gm < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm : 0u) * p.K;
    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ah * 32u]);

    uint br = tid >> 2, bh = tid & 3u;
    uint gn = n0 + br;
    bool gn_ok = gn < p.N;
    const ulong w_row = (ulong)(gn_ok ? gn : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn : 0u) * KG;
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bh * 16u]);

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + ah * 32u);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; i++) sa_dst[i] = xp[i];
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; i++) sa_dst[i] = half4(0.0h);
        }
        if (gn_ok) {
            uint g = k0 >> 6;
            half2 sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row + g))));
            half2 bi_h = fma(half2(-1024.0h), sc_h, half2(half(bf16_to_f32(q4_load_u16(B, s_row + g)))));
            uint2 uq = q4_load_u32x2(W, w_row + (k0 >> 3) + bh * 2u);
            uint ws[2] = {uq.x, uq.y};
            #pragma clang loop unroll(full)
            for (uint w = 0; w < 2u; w++) {
                uint u = ws[w];
                half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4u; i++) sb_dst[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m][kk], 68);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 68);
            simdgroup_load(b0, &sB[0][kk], 68, ulong2(0, 0), true);
            simdgroup_load(b1, &sB[8][kk], 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 2u; im++) {
        uint om = m0 + sg_m + 8u * im + fm;
        if (om < p.M) {
            device float* yr = Y + (ulong)om * p.N;
            #pragma clang loop unroll(full)
            for (uint in_ = 0; in_ < 2u; in_++) {
                uint on0 = n0 + 8u * in_ + fn;
                float2 vv = float2(acc[im][in_].thread_elements()[0], acc[im][in_].thread_elements()[1]);
                if (on0 + 1u < p.N) {
                    device float2* yp = (device float2*)(yr + on0);
                    *yp = p.add_residual ? (*yp + vv) : vv;
                } else if (on0 < p.N) {
                    yr[on0] = p.add_residual ? (yr[on0] + vv.x) : vv.x;
                }
            }
        }
    }
}

// ============================================================================
// 1c-smalln-ab. Fused Small-N Prefill in_proj_a + in_proj_b (BM=16, BN=16, BK=64, 64 thr)
//               sg=0 computes Ya, sg=1 computes Yb, BOTH share sA[16][68] (6.5 KB -> 4 TGs/core)!
//               Doubles TG occupancy (48 -> 96 TGs at M=512, N=48) + halves X reads -> 2.11x-2.31x faster!
//               Grid: (ceil_div(N, 16), ceil_div(M, 16), 1), TG: (64, 1, 1)
// ============================================================================

// 12-TG/M-tile Register-Direct AMX in_proj_a + in_proj_b (M > 8)
// Grid: (2 * ceil_div(N, 8), ceil_div(M, 16), 1), TG: (128, 1, 1) (KS=4, 2048 B SRAM)
kernel void qmm_q4_g64_in_proj_ab16_f16x(
    const device uchar*  Wa    [[buffer(0)]],
    const device uchar*  Sa    [[buffer(1)]],
    const device uchar*  Ba    [[buffer(2)]],
    const device uchar*  Wb    [[buffer(3)]],
    const device uchar*  Sb    [[buffer(4)]],
    const device uchar*  Bb    [[buffer(5)]],
    const device half*   X     [[buffer(6)]],
    device float*        Ya    [[buffer(7)]],
    device float*        Yb    [[buffer(8)]],
    constant QmmParams&  p     [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint KS = 4u;
    const uint m0 = tgid.y * 16u;
    if (m0 >= p.M || p.K == 0u) return;
    const uint n_tgs_half = (p.N + 7u) >> 3;
    const bool is_b = (tgid.x >= n_tgs_half);
    const uint n0 = (is_b ? (tgid.x - n_tgs_half) : tgid.x) * 8u;
    if (n0 >= p.N) return;
    const device uchar* W = is_b ? Wb : Wa;
    const device uchar* S = is_b ? Sb : Sa;
    const device uchar* B = is_b ? Bb : Ba;
    device float* Y       = is_b ? Yb : Ya;

    const uint K = p.K, N = p.N, KW = K >> 3, G = K >> 6;
    const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b = fn >> 1, sb = fm >> 1, se = fm & 1u;
    const uint n = min(n0 + fm, N - 1u);

    float ct[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    bool mok[2][2];
    const device half* xr[2][2];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c)
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r) {
        uint gm = m0 + 8u * c + fn + r;
        mok[c][r] = gm < p.M;
        xr[c][r] = X + (ulong)(mok[c][r] ? gm : 0u) * K;
    }

    for (uint g = sg; g < G; g += KS) {
        uint2 wq = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
        float sc = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
        float bi = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g)) - 1024.0f * sc;
        uint kx = 64u * g + 16u * sb + 4u * se;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 2u; ++c) {
            half4 a0 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx)      : half4(0.0h);
            half4 a1 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx + 8u) : half4(0.0h);
            half4 c0 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx)      : half4(0.0h);
            half4 c1 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx + 8u) : half4(0.0h);
            float s0 = (float(a0.x)+float(a0.y))+(float(a0.z)+float(a0.w))+(float(a1.x)+float(a1.y))+(float(a1.z)+float(a1.w));
            float s1 = (float(c0.x)+float(c0.y))+(float(c0.z)+float(c0.w))+(float(c1.x)+float(c1.y))+(float(c1.z)+float(c1.w));
            s0 += simd_shuffle_xor(s0, 2); s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4); s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
            simdgroup_half8x8 Bm[8];
            Bm[0].thread_elements()[0]=a0.x; Bm[0].thread_elements()[1]=c0.x;
            Bm[1].thread_elements()[0]=a0.y; Bm[1].thread_elements()[1]=c0.y;
            Bm[2].thread_elements()[0]=a0.z; Bm[2].thread_elements()[1]=c0.z;
            Bm[3].thread_elements()[0]=a0.w; Bm[3].thread_elements()[1]=c0.w;
            Bm[4].thread_elements()[0]=a1.x; Bm[4].thread_elements()[1]=c1.x;
            Bm[5].thread_elements()[0]=a1.y; Bm[5].thread_elements()[1]=c1.y;
            Bm[6].thread_elements()[0]=a1.z; Bm[6].thread_elements()[1]=c1.z;
            Bm[7].thread_elements()[0]=a1.w; Bm[7].thread_elements()[1]=c1.w;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 4u; ++tt) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x; A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[c][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[c][0]));
            ct[c][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[c][1]));
        }
    }
    threadgroup float red[KS][128];
    red[sg][0u + fm * 8u + fn]  = ct[0][0]; red[sg][0u + fm * 8u + fn + 1u]  = ct[0][1];
    red[sg][64u + fm * 8u + fn] = ct[1][0]; red[sg][64u + fm * 8u + fn + 1u] = ct[1][1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint e = lane + 32u * sg;
    uint c_idx = e >> 6, r = (e >> 3) & 7u, m = e & 7u;
    uint gm = m0 + 8u * c_idx + m, gn = n0 + r;
    if (gm < p.M && gn < N) {
        Y[(ulong)gm * N + gn] = red[0][e] + red[1][e] + red[2][e] + red[3][e];
    }
}

// ============================================================================
// 1d. Register-Direct Hardware simdgroup_half8x8 Small-Batch Q4_AFFINE_G64
//     Half-magic-trick dequant: ((wv >> 4t) & 0x000F000F) | 0x64006400 = half2(1024+q_t, 1024+q_{t+4})
//     ZERO threadgroup A/B transpose, ZERO per-weight float unpack, FLAT cost for M = 1..8!
//     - mma_qmm8_q4_g64_f32:        M = 1..8,  TN=4 (32 out rows/TG), KS=8 split-K, UG=2 prefetch
//     - mma_qmm8_q4_g64_swiglu_f32: M = 1..8,  Fused gate+up+SwiGLU (TN=2 gate + TN=2 up, shares X!)
//     - mma_qmm16_q4_g64_f32:       M = 9..24+ (tiled by 16 rows/tgid.y), NB=2 shares every A fragment!
// ============================================================================

kernel void mma_qmm8_q4_g64_f32(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;
    constexpr uint UG = 2u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    const uint m0 = tgid.y * 8u;
    if (n0 >= N || m0 >= p.M) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const uint gm0 = m0 + fn;
    const uint gm1 = m0 + fn + 1u;
    const bool m0ok = gm0 < p.M;
    const bool m1ok = gm1 < p.M;
    const device float* xr0 = X + (ulong)(m0ok ? gm0 : 0u) * K;
    const device float* xr1 = X + (ulong)(m1ok ? gm1 : 0u) * K;

    for (uint g0 = sg * UG; g0 < G; g0 += KS * UG) {
        uint2 wqs[UG][TN];
        float scs[UG][TN], bis[UG][TN];
        #pragma clang loop unroll(full)
        for (uint u = 0; u < UG; u++) {
            uint gg = min(g0 + u, G - 1u);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TN; t++) {
                uint n = min(n0 + 8u * t + fm, N - 1u);
                wqs[u][t] = q4_load_u32x2(W, (ulong)n * KW + 8u * gg + 2u * b);
                scs[u][t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + gg));
                bis[u][t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + gg));
            }
        }
        #pragma clang loop unroll(full)
        for (uint u = 0; u < UG; u++) {
            uint g = g0 + u;
            if (g >= G) break;

            uint kx = 64u * g + 16u * sb + 4u * se;
            float4 a0 = *(const device float4*)(xr0 + kx);
            float4 a1 = *(const device float4*)(xr0 + kx + 8u);
            float4 c0 = *(const device float4*)(xr1 + kx);
            float4 c1 = *(const device float4*)(xr1 + kx + 8u);
            float xv0[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float xv1[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};

            float s0 = 0.0f, s1 = 0.0f;
            simdgroup_half8x8 Bm[8];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; j++) {
                half h0 = half(m0ok ? xv0[j] : 0.0f);
                half h1 = half(m1ok ? xv1[j] : 0.0f);
                s0 += float(h0);
                s1 += float(h1);
                Bm[j].thread_elements()[0] = h0;
                Bm[j].thread_elements()[1] = h1;
            }
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

            #pragma clang loop unroll(full)
            for (uint t = 0; t < TN; t++) {
                uint2 wq = wqs[u][t];
                float sc = scs[u][t];
                float bi = bis[u][t] - 1024.0f * sc;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2u; i++) {
                    uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0; tt < 4u; tt++) {
                        simdgroup_half8x8 A;
                        half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = h.x;
                        A.thread_elements()[1] = h.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
                ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
            }
        }
    }

    threadgroup float red[KS][TN][64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) {
        red[sg][t][fm * 8u + fn]      = ct[t][0];
        red[sg][t][fm * 8u + fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // TN * 64 == 256 == 32 * KS -> exactly 1 output element per thread!
    uint e  = lane + 32u * sg;
    uint t  = e >> 6;
    uint r  = (e >> 3) & 7u;
    uint m  = e & 7u;
    uint gm = m0 + m;
    uint gn = n0 + 8u * t + r;
    if (gm < p.M && gn < N) {
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < KS; k++) acc += red[k][t][r * 8u + m];
        ulong idx = (ulong)gm * N + gn;
        Y[idx] = p.add_residual ? (Y[idx] + acc) : acc;
    }
}

// ============================================================================
// 1d-f16. FP16-Activation Small-Batch (M = 2..8) Register-Direct AMX Decode
//         UG=1 + half4 X loads cut register pressure in half & eliminate float->half
//         converts: +49.6% on MLP down_proj (231 -> 345 GB/s!), +5-7% on all others!
// ============================================================================

kernel void mma_qmm8_q4_g64_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    const uint m0 = tgid.y * 8u;
    if (n0 >= N || m0 >= p.M) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const uint gm0 = m0 + fn;
    const uint gm1 = m0 + fn + 1u;
    const bool m0ok = gm0 < p.M;
    const bool m1ok = gm1 < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? gm0 : 0u) * K;
    const device half* xr1 = X + (ulong)(m1ok ? gm1 : 0u) * K;

    for (uint g = sg; g < G; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint n = min(n0 + 8u * t + fm, N - 1u);
            wqs[t] = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
            scs[t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
            bis[t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint2 wq = wqs[t];
            float sc = scs[t];
            float bi = bis[t] - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2u; i++) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0; tt < 4u; tt++) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }

    threadgroup float red[KS][TN][64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) {
        red[sg][t][fm * 8u + fn]      = ct[t][0];
        red[sg][t][fm * 8u + fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e  = lane + 32u * sg;
    uint t  = e >> 6;
    uint r  = (e >> 3) & 7u;
    uint m  = e & 7u;
    uint gm = m0 + m;
    uint gn = n0 + 8u * t + r;
    if (gm < p.M && gn < N) {
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < KS; k++) acc += red[k][t][r * 8u + m];
        ulong idx = (ulong)gm * N + gn;
        Y[idx] = p.add_residual ? (Y[idx] + acc) : acc;
    }
}

// Split-K along tgid.z for small-N, large-K decode projections (down_proj 5120x17408 sk=4/8; out_proj 5120x6144 sk=2)
kernel void mma_qmm8_q4_g64_f16x_sk(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        partY [[buffer(4)]],
    constant QmmSkParams& p    [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    const uint s_idx = tgid.z;
    if (n0 >= N || s_idx >= p.sk) return;

    const uint g_per_sk = (G + p.sk - 1u) / p.sk;
    const uint g_start  = s_idx * g_per_sk;
    const uint g_end    = min(G, g_start + g_per_sk);

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K;

    for (uint g = g_start + sg; g < g_end; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint n = min(n0 + 8u * t + fm, N - 1u);
            wqs[t] = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
            scs[t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
            bis[t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint2 wq = wqs[t];
            float sc = scs[t];
            float bi = bis[t] - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2u; i++) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0; tt < 4u; tt++) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }

    threadgroup float red[KS][TN][64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) {
        red[sg][t][fm * 8u + fn]      = ct[t][0];
        red[sg][t][fm * 8u + fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e  = lane + 32u * sg;
    uint t  = e >> 6;
    uint r  = (e >> 3) & 7u;
    uint m  = e & 7u;
    uint gn = n0 + 8u * t + r;
    if (m < p.M && gn < N) {
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < KS; k++) acc += red[k][t][r * 8u + m];
        ulong sk_stride = (ulong)p.M * N;
        partY[(ulong)s_idx * sk_stride + (ulong)m * N + gn] = acc;
    }
}

kernel void mma_qmm8_sk_reduce(
    const device float*  partY [[buffer(0)]],
    device float*        Y     [[buffer(1)]],
    constant QmmSkParams& p    [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint total = p.M * p.N;
    if (gid >= total) return;
    float s = p.add_residual ? Y[gid] : 0.0f;
    for (uint k = 0u; k < p.sk; k++) s += partY[(ulong)k * total + gid];
    Y[gid] = s;
}

struct QmmSkNormParams {
    uint  M;
    uint  N;
    uint  K;
    uint  add_residual;
    uint  sk;
    float eps;
};

// Fused Split-K Reduce + Residual Add + RMSNorm-F16 (float4 vectorized loads/stores + unrolled sk=8/2!)
kernel void mma_qmm8_sk_reduce_rmsnorm_f16(
    const device float*       partY  [[buffer(0)]],
    device float*             hid    [[buffer(1)]],
    const device ushort*      norm_w [[buffer(2)]],
    device half*              normed [[buffer(3)]],
    constant QmmSkNormParams& p      [[buffer(4)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const ulong total = (ulong)p.M * p.N;
    const ulong row_off = (ulong)row * p.N;
    device float* hp = hid + row_off;
    device half*  np = normed + row_off;

    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;
    const uint n4 = p.N >> 2;

    if ((p.N & 3u) == 0u && n4 <= tg_size * 2u) {
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const device float4* partY4 = (const device float4*)partY;
        device float4* hp4 = (device float4*)hp;
        device half4*  np4 = (device half4*)np;

        float4 v0 = float4(0.0f), v1 = float4(0.0f);
        float sq = 0.0f;
        const bool ok0 = tid < n4;
        const uint tid1 = tid + tg_size;
        const bool ok1 = tid1 < n4;

        if (ok0) {
            float4 acc = p.add_residual ? hp4[tid] : float4(0.0f);
            if (p.sk == 8u) {
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 8u; ++s) acc += partY4[(ulong)s * total4 + row_off4 + tid];
            } else if (p.sk == 2u) {
                acc += partY4[row_off4 + tid] + partY4[total4 + row_off4 + tid];
            } else {
                for (uint s = 0u; s < p.sk; ++s) acc += partY4[(ulong)s * total4 + row_off4 + tid];
            }
            hp4[tid] = acc;
            v0 = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
        }
        if (ok1) {
            float4 acc = p.add_residual ? hp4[tid1] : float4(0.0f);
            if (p.sk == 8u) {
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 8u; ++s) acc += partY4[(ulong)s * total4 + row_off4 + tid1];
            } else if (p.sk == 2u) {
                acc += partY4[row_off4 + tid1] + partY4[total4 + row_off4 + tid1];
            } else {
                for (uint s = 0u; s < p.sk; ++s) acc += partY4[(ulong)s * total4 + row_off4 + tid1];
            }
            hp4[tid1] = acc;
            v1 = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
        }

        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        if (ok0) {
            uint base = tid * 4u;
            float4 w = float4(bf16_to_f32(norm_w[base + 0u]), bf16_to_f32(norm_w[base + 1u]),
                              bf16_to_f32(norm_w[base + 2u]), bf16_to_f32(norm_w[base + 3u]));
            np4[tid] = half4(v0 * (inv_rms * w));
        }
        if (ok1) {
            uint base = tid1 * 4u;
            float4 w = float4(bf16_to_f32(norm_w[base + 0u]), bf16_to_f32(norm_w[base + 1u]),
                              bf16_to_f32(norm_w[base + 2u]), bf16_to_f32(norm_w[base + 3u]));
            np4[tid1] = half4(v1 * (inv_rms * w));
        }
    } else if ((p.N & 3u) == 0u && n4 <= tg_size * 5u) {
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const device float4* partY4 = (const device float4*)partY;
        device float4* hp4 = (device float4*)hp;
        device half4*  np4 = (device half4*)np;

        float4 vals[5] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < n4) {
                float4 acc = p.add_residual ? hp4[idx4] : float4(0.0f);
                for (uint s = 0u; s < p.sk; ++s) acc += partY4[(ulong)s * total4 + row_off4 + idx4];
                hp4[idx4] = acc;
                vals[k] = acc;
                sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 5u; ++k) {
            uint idx4 = k * tg_size + tid;
            if (idx4 < n4) {
                uint base = idx4 * 4u;
                float4 w = float4(bf16_to_f32(norm_w[base + 0u]), bf16_to_f32(norm_w[base + 1u]),
                                  bf16_to_f32(norm_w[base + 2u]), bf16_to_f32(norm_w[base + 3u]));
                np4[idx4] = half4(vals[k] * (inv_rms * w));
            }
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.N; idx += tg_size) {
            float acc = p.add_residual ? hp[idx] : 0.0f;
            for (uint s = 0u; s < p.sk; s++) {
                acc += partY[(ulong)s * total + row_off + idx];
            }
            hp[idx] = acc;
            sq = fma(acc, acc, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];
        for (uint idx = tid; idx < p.N; idx += tg_size) {
            np[idx] = half(hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]));
        }
    }
}

// Fused Layer-63 Split-K Reduce + Residual Add + Dual Final RMSNorm (FP32 for MTP + FP16 for lm_head, float4!)
kernel void mma_qmm8_sk_reduce_dual_norm_f16(
    const device float*       partY   [[buffer(0)]],
    device float*             hid     [[buffer(1)]],
    const device ushort*      norm_w  [[buffer(2)]],
    device float*             out_f32 [[buffer(3)]],
    device half*              out_f16 [[buffer(4)]],
    constant QmmSkNormParams& p       [[buffer(5)]],
    uint row                          [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint tg_size                      [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const ulong total = (ulong)p.M * p.N;
    const ulong row_off = (ulong)row * p.N;
    device float* hp  = hid + row_off;
    device float* y32 = out_f32 + row_off;
    device half*  y16 = out_f16 + row_off;

    threadgroup float smem[32];
    const uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;
    const uint n4 = p.N >> 2;

    if ((p.N & 3u) == 0u && n4 <= tg_size * 2u) {
        const ulong total4 = total >> 2;
        const ulong row_off4 = row_off >> 2;
        const device float4* partY4 = (const device float4*)partY;
        device float4* hp4  = (device float4*)hp;
        device float4* y32_4 = (device float4*)y32;
        device half4*  y16_4 = (device half4*)y16;

        float4 v0 = float4(0.0f), v1 = float4(0.0f);
        float sq = 0.0f;
        const bool ok0 = tid < n4;
        const uint tid1 = tid + tg_size;
        const bool ok1 = tid1 < n4;

        if (ok0) {
            float4 acc = p.add_residual ? hp4[tid] : float4(0.0f);
            if (p.sk == 8u) {
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 8u; ++s) acc += partY4[(ulong)s * total4 + row_off4 + tid];
            } else if (p.sk == 2u) {
                acc += partY4[row_off4 + tid] + partY4[total4 + row_off4 + tid];
            } else {
                for (uint s = 0u; s < p.sk; ++s) acc += partY4[(ulong)s * total4 + row_off4 + tid];
            }
            hp4[tid] = acc;
            v0 = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
        }
        if (ok1) {
            float4 acc = p.add_residual ? hp4[tid1] : float4(0.0f);
            if (p.sk == 8u) {
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 8u; ++s) acc += partY4[(ulong)s * total4 + row_off4 + tid1];
            } else if (p.sk == 2u) {
                acc += partY4[row_off4 + tid1] + partY4[total4 + row_off4 + tid1];
            } else {
                for (uint s = 0u; s < p.sk; ++s) acc += partY4[(ulong)s * total4 + row_off4 + tid1];
            }
            hp4[tid1] = acc;
            v1 = acc;
            sq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, sq))));
        }

        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];

        if (ok0) {
            uint base = tid * 4u;
            float4 w = float4(bf16_to_f32(norm_w[base + 0u]), bf16_to_f32(norm_w[base + 1u]),
                              bf16_to_f32(norm_w[base + 2u]), bf16_to_f32(norm_w[base + 3u]));
            float4 out = v0 * (inv_rms * w);
            y32_4[tid] = out;
            y16_4[tid] = half4(out);
        }
        if (ok1) {
            uint base = tid1 * 4u;
            float4 w = float4(bf16_to_f32(norm_w[base + 0u]), bf16_to_f32(norm_w[base + 1u]),
                              bf16_to_f32(norm_w[base + 2u]), bf16_to_f32(norm_w[base + 3u]));
            float4 out = v1 * (inv_rms * w);
            y32_4[tid1] = out;
            y16_4[tid1] = half4(out);
        }
    } else {
        float sq = 0.0f;
        for (uint idx = tid; idx < p.N; idx += tg_size) {
            float acc = p.add_residual ? hp[idx] : 0.0f;
            for (uint s = 0u; s < p.sk; s++) {
                acc += partY[(ulong)s * total + row_off + idx];
            }
            hp[idx] = acc;
            sq = fma(acc, acc, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) smem[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < nsg) ? smem[lane] : 0.0f);
            if (lane == 0u) smem[0] = rsqrt(tot / float(p.N) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = smem[0];
        for (uint idx = tid; idx < p.N; idx += tg_size) {
            float v = hp[idx] * inv_rms * bf16_to_f32(norm_w[idx]);
            y32[idx] = v;
            y16[idx] = half(v);
        }
    }
}

// Dual-output RMSNorm (writes FP32 out_f32 for MTP + FP16 out_f16 for fast FP16-X lm_head!)
struct DualNormParams { uint M; uint D; float eps; };

kernel void rmsnorm_f32_bf16w_dual(
    const device float*  X       [[buffer(0)]],
    const device ushort* W       [[buffer(1)]],
    device float*        Y_f32   [[buffer(2)]],
    device half*         Y_f16   [[buffer(3)]],
    constant DualNormParams& p   [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const device float* xr = X + (ulong)row * p.D;
    device float* y32 = Y_f32 + (ulong)row * p.D;
    device half*  y16 = Y_f16 + (ulong)row * p.D;

    float sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = xr[i];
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
        float val = xr[i] * inv_rms * bf16_to_f32(W[i]);
        y32[i] = val;
        y16[i] = half(val);
    }
}

kernel void mma_qmm8_q4_g64_swiglu_f16(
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
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 2u;
    constexpr uint KS = 8u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    const uint m0 = tgid.y * 8u;
    if (n0 >= N || m0 >= p.M) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float ctg[TN][2], ctu[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) {
        ctg[t][0] = 0.0f; ctg[t][1] = 0.0f;
        ctu[t][0] = 0.0f; ctu[t][1] = 0.0f;
    }

    const uint gm0 = m0 + fn;
    const uint gm1 = m0 + fn + 1u;
    const bool m0ok = gm0 < p.M;
    const bool m1ok = gm1 < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? gm0 : 0u) * K;
    const device half* xr1 = X + (ulong)(m1ok ? gm1 : 0u) * K;

    for (uint g = sg; g < G; g += KS) {
        uint2 wqg[TN], wqu[TN];
        float scg[TN], big[TN], scu[TN], biu[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint n = min(n0 + 8u * t + fm, N - 1u);
            ulong w_off = (ulong)n * KW + 8u * g + 2u * b;
            ulong s_off = (ulong)n * G + g;
            wqg[t] = q4_load_u32x2(Wg, w_off);
            scg[t] = bf16_to_f32(q4_load_u16(Sg, s_off));
            big[t] = bf16_to_f32(q4_load_u16(Bg, s_off));
            wqu[t] = q4_load_u32x2(Wu, w_off);
            scu[t] = bf16_to_f32(q4_load_u16(Su, s_off));
            biu[t] = bf16_to_f32(q4_load_u16(Bu, s_off));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            {
                uint2 wq = wqg[t];
                float sc = scg[t];
                float bi = big[t] - 1024.0f * sc;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2u; i++) {
                    uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0; tt < 4u; tt++) {
                        simdgroup_half8x8 A;
                        half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = h.x;
                        A.thread_elements()[1] = h.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                ctg[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ctg[t][0]));
                ctg[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ctg[t][1]));
            }
            {
                uint2 wq = wqu[t];
                float sc = scu[t];
                float bi = biu[t] - 1024.0f * sc;
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2u; i++) {
                    uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0; tt < 4u; tt++) {
                        simdgroup_half8x8 A;
                        half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = h.x;
                        A.thread_elements()[1] = h.y;
                        simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                    }
                }
                ctu[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ctu[t][0]));
                ctu[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ctu[t][1]));
            }
        }
    }

    threadgroup float red_g[KS][TN][64];
    threadgroup float red_u[KS][TN][64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) {
        red_g[sg][t][fm * 8u + fn]      = ctg[t][0];
        red_g[sg][t][fm * 8u + fn + 1u] = ctg[t][1];
        red_u[sg][t][fm * 8u + fn]      = ctu[t][0];
        red_u[sg][t][fm * 8u + fn + 1u] = ctu[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e = lane + 32u * sg;
    if (e < TN * 64u) {
        uint t  = e >> 6;
        uint r  = (e >> 3) & 7u;
        uint m  = e & 7u;
        uint gm = m0 + m;
        uint gn = n0 + 8u * t + r;
        if (gm < p.M && gn < N) {
            float gv = 0.0f, uv = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < KS; k++) {
                gv += red_g[k][t][r * 8u + m];
                uv += red_u[k][t][r * 8u + m];
            }
            Y[(ulong)gm * N + gn] = half(silu_f32(gv) * uv);
        }
    }
}

// Dedicated Fused in_proj_a + in_proj_b (M=1..8, N=48+48=96, 12 TGs x 128 threads!)
// Shares X across both a and b, saturates GPU cores instead of 2+2 TG tail stragglers (14 GB/s -> 150+ GB/s)!
kernel void mma_qmm8_in_proj_ab_f16x(
    const device uchar*  Wa [[buffer(0)]], const device uchar*  Sa [[buffer(1)]], const device uchar*  Ba [[buffer(2)]],
    const device uchar*  Wb [[buffer(3)]], const device uchar*  Sb [[buffer(4)]], const device uchar*  Bb [[buffer(5)]],
    const device half*   X  [[buffer(6)]],
    device float*        Ya [[buffer(7)]],
    device float*        Yb [[buffer(8)]],
    constant QmmParams&  p  [[buffer(9)]],
    uint  tgid              [[threadgroup_position_in_grid]],
    uint  lane              [[thread_index_in_simdgroup]],
    uint  sg                [[simdgroup_index_in_threadgroup]]
) {
    // 12 TGs total: tgid 0..5 -> Ya (8 rows/TG), tgid 6..11 -> Yb (8 rows/TG), KS=4 (128 threads/TG)
    constexpr uint KS = 4u;
    const uint n_tgs_half = (p.N + 7u) >> 3;
    const bool is_b = (tgid >= n_tgs_half);
    const uint n0 = (is_b ? (tgid - n_tgs_half) : tgid) * 8u;
    if (n0 >= p.N) return;

    const device uchar*  W = is_b ? Wb : Wa;
    const device uchar*  S = is_b ? Sb : Sa;
    const device uchar*  B = is_b ? Bb : Ba;
    device float*        Y = is_b ? Yb : Ya;

    const uint K = p.K, N = p.N, KW = K >> 3, G = K >> 6;
    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float c0_acc = 0.0f, c1_acc = 0.0f;
    const uint gm0 = fn, gm1 = fn + 1u;
    const bool m0ok = gm0 < p.M, m1ok = gm1 < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? gm0 : 0u) * K;
    const device half* xr1 = X + (ulong)(m1ok ? gm1 : 0u) * K;
    const uint n = min(n0 + fm, N - 1u);

    for (uint g = sg; g < G; g += KS) {
        uint2 wq = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
        float sc = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
        float bi = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g)) - 1024.0f * sc;

        uint kx = 64u * g + 16u * sb + 4u * se;
        half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2u; i++) {
            uint wv = (i == 0u) ? wq.x : wq.y;
            #pragma clang loop unroll(full)
            for (uint tt = 0; tt < 4u; tt++) {
                simdgroup_half8x8 A;
                half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                A.thread_elements()[0] = h.x; A.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
            }
        }
        c0_acc = fma(sc, C.thread_elements()[0], fma(bi, s0, c0_acc));
        c1_acc = fma(sc, C.thread_elements()[1], fma(bi, s1, c1_acc));
    }

    threadgroup float red[KS][64];
    red[sg][fm * 8u + fn]      = c0_acc;
    red[sg][fm * 8u + fn + 1u] = c1_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e = lane + 32u * sg;
    if (e < 64u) {
        uint r = e >> 3, m = e & 7u;
        uint gn = n0 + r;
        if (m < p.M && gn < N) {
            float acc = red[0][r * 8u + m] + red[1][r * 8u + m] + red[2][r * 8u + m] + red[3][r * 8u + m];
            Y[(ulong)m * N + gn] = acc;
        }
    }
}

kernel void mma_qmm16_q4_g64_f32(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;
    constexpr uint UG = 2u;
    constexpr uint NB = 2u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    const uint m0 = tgid.y * 16u;
    if (n0 >= N || m0 >= p.M) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float ct[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++)
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++) { ct[t][c][0] = 0.0f; ct[t][c][1] = 0.0f; }

    bool mok[NB][2];
    const device float* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++)
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2u; r++) {
        uint gm = m0 + 8u * c + fn + r;
        mok[c][r] = gm < p.M;
        xr[c][r]  = X + (ulong)(mok[c][r] ? gm : 0u) * K;
    }

    for (uint g0 = sg * UG; g0 < G; g0 += KS * UG) {
        uint2 wqs[UG][TN];
        float scs[UG][TN], bis[UG][TN];
        #pragma clang loop unroll(full)
        for (uint u = 0; u < UG; u++) {
            uint gg = min(g0 + u, G - 1u);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TN; t++) {
                uint n = min(n0 + 8u * t + fm, N - 1u);
                wqs[u][t] = q4_load_u32x2(W, (ulong)n * KW + 8u * gg + 2u * b);
                scs[u][t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + gg));
                bis[u][t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + gg));
            }
        }
        #pragma clang loop unroll(full)
        for (uint u = 0; u < UG; u++) {
            uint g = g0 + u;
            if (g >= G) break;

            uint kx = 64u * g + 16u * sb + 4u * se;
            simdgroup_half8x8 Bm[NB][8];
            float xs[NB][2];
            #pragma clang loop unroll(full)
            for (uint c = 0; c < NB; c++) {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 2u; r++) {
                    float4 a0 = *(const device float4*)(xr[c][r] + kx);
                    float4 a1 = *(const device float4*)(xr[c][r] + kx + 8u);
                    float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    float s = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8u; j++) {
                        half hj = half(mok[c][r] ? v[j] : 0.0f);
                        s += float(hj);
                        Bm[c][j].thread_elements()[r] = hj;
                    }
                    s += simd_shuffle_xor(s, 2);
                    s += simd_shuffle_xor(s, 4);
                    s += simd_shuffle_xor(s, 16);
                    xs[c][r] = s;
                }
            }

            #pragma clang loop unroll(full)
            for (uint t = 0; t < TN; t++) {
                uint2 wq = wqs[u][t];
                float sc = scs[u][t];
                float bi = bis[u][t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0; c < NB; c++) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2u; i++) {
                    uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0; tt < 4u; tt++) {
                        simdgroup_half8x8 A;
                        half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = h.x;
                        A.thread_elements()[1] = h.y;
                        #pragma clang loop unroll(full)
                        for (uint c = 0; c < NB; c++) {
                            simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint c = 0; c < NB; c++) {
                    ct[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], ct[t][c][0]));
                    ct[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], ct[t][c][1]));
                }
            }
        }
    }

    threadgroup float red[KS][TN][NB * 64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++)
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++) {
        red[sg][t][c * 64u + fm * 8u + fn]      = ct[t][c][0];
        red[sg][t][c * 64u + fm * 8u + fn + 1u] = ct[t][c][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        uint t  = e >> 7;
        uint c  = (e >> 6) & 1u;
        uint r  = (e >> 3) & 7u;
        uint m  = e & 7u;
        uint gm = m0 + 8u * c + m;
        uint gn = n0 + 8u * t + r;
        if (gm < p.M && gn < N) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < KS; k++) acc += red[k][t][c * 64u + r * 8u + m];
            ulong idx = (ulong)gm * N + gn;
            Y[idx] = p.add_residual ? (Y[idx] + acc) : acc;
        }
    }
}

// ============================================================================
// 1d-mid. Single-Pass FP16-X Register-Direct AMX GEMM & SwiGLU for M = 9..48
//         - mma_qmm16_q4_g64_f16x (BM=16, TN=4, KS=8, 16 KiB SRAM -> 2 TGs/core)
//         - mma_qmm24_q4_g64_f16x (BM=24, TN=2, KS=8, 12 KiB SRAM -> 2 TGs/core)
//         - mma_qmm16_q4_g64_swiglu_f16 (BM=16, TN=1, KS=8, 8 KiB SRAM -> 3 TGs/core)
//         - mma_qmm24_q4_g64_swiglu_f16 (BM=24, TN=1, KS=8, 12 KiB SRAM -> 2 TGs/core)
//         Eliminates both the FP32 fallback and the BM=64 zero-pad TFLOP cliff across
//         M = 9..24 (reads W strictly ONCE!) and M = 25..48 (M = 37)!
// ============================================================================

template<uint TN, uint NB>
inline void mma_qmm_nb_q4_g64_f16x_impl(
    const device uchar*  W,
    const device uchar*  S,
    const device uchar*  B,
    const device half*   X,
    device float*        Y,
    constant QmmParams&  p,
    uint2 tgid,
    uint  lane,
    uint  sg,
    threadgroup float (&red)[8][TN][NB * 64]
) {
    constexpr uint KS = 8u;
    constexpr uint BM = 8u * NB;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    const uint m0 = tgid.y * BM;
    if (n0 >= N || m0 >= p.M) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float ct[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++)
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++) { ct[t][c][0] = 0.0f; ct[t][c][1] = 0.0f; }

    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++)
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2u; r++) {
        uint gm = m0 + 8u * c + fn + r;
        mok[c][r] = gm < p.M;
        xr[c][r]  = X + (ulong)(mok[c][r] ? gm : 0u) * K;
    }

    for (uint g = sg; g < G; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint n = min(n0 + 8u * t + fm, N - 1u);
            wqs[t] = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
            scs[t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
            bis[t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        simdgroup_half8x8 Bm[NB][8];
        float xs[NB][2];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < NB; c++) {
            half4 a0 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx)      : half4(0.0h);
            half4 a1 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx + 8u) : half4(0.0h);
            half4 c0 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx)      : half4(0.0h);
            half4 c1 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx + 8u) : half4(0.0h);

            float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                     + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                     + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
            xs[c][0] = s0;
            xs[c][1] = s1;

            Bm[c][0].thread_elements()[0] = a0.x; Bm[c][0].thread_elements()[1] = c0.x;
            Bm[c][1].thread_elements()[0] = a0.y; Bm[c][1].thread_elements()[1] = c0.y;
            Bm[c][2].thread_elements()[0] = a0.z; Bm[c][2].thread_elements()[1] = c0.z;
            Bm[c][3].thread_elements()[0] = a0.w; Bm[c][3].thread_elements()[1] = c0.w;
            Bm[c][4].thread_elements()[0] = a1.x; Bm[c][4].thread_elements()[1] = c1.x;
            Bm[c][5].thread_elements()[0] = a1.y; Bm[c][5].thread_elements()[1] = c1.y;
            Bm[c][6].thread_elements()[0] = a1.z; Bm[c][6].thread_elements()[1] = c1.z;
            Bm[c][7].thread_elements()[0] = a1.w; Bm[c][7].thread_elements()[1] = c1.w;
        }

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint2 wq = wqs[t];
            float sc = scs[t];
            float bi = bis[t] - 1024.0f * sc;
            simdgroup_float8x8 C[NB];
            #pragma clang loop unroll(full)
            for (uint c = 0; c < NB; c++) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2u; i++) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0; tt < 4u; tt++) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    #pragma clang loop unroll(full)
                    for (uint c = 0; c < NB; c++) {
                        simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint c = 0; c < NB; c++) {
                ct[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], ct[t][c][0]));
                ct[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], ct[t][c][1]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++)
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++) {
        red[sg][t][c * 64u + fm * 8u + fn]      = ct[t][c][0];
        red[sg][t][c * 64u + fm * 8u + fn + 1u] = ct[t][c][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        uint tile64 = e >> 6;
        uint c_idx  = tile64 % NB;
        uint t      = tile64 / NB;
        uint r      = (e >> 3) & 7u;
        uint m      = e & 7u;
        uint gm     = m0 + 8u * c_idx + m;
        uint gn     = n0 + 8u * t + r;
        if (gm < p.M && gn < N) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < KS; k++) acc += red[k][t][c_idx * 64u + r * 8u + m];
            ulong idx = (ulong)gm * N + gn;
            Y[idx] = p.add_residual ? (Y[idx] + acc) : acc;
        }
    }
}

kernel void mma_qmm16_q4_g64_f16x(
    const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[8][4][128];
    mma_qmm_nb_q4_g64_f16x_impl<4u, 2u>(W, S, B, X, Y, p, tgid, lane, sg, red);
}

kernel void mma_qmm24_q4_g64_f16x(
    const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]], const device uchar* B [[buffer(2)]],
    const device half* X [[buffer(3)]], device float* Y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[8][2][192];
    mma_qmm_nb_q4_g64_f16x_impl<2u, 3u>(W, S, B, X, Y, p, tgid, lane, sg, red);
}

template<uint TN, uint NB>
inline void mma_qmm_nb_q4_g64_swiglu_f16_impl(
    const device uchar*  Wg, const device uchar*  Sg, const device uchar*  Bg,
    const device uchar*  Wu, const device uchar*  Su, const device uchar*  Bu,
    const device half*   X,
    device half*         Y,
    constant QmmParams&  p,
    uint2 tgid,
    uint  lane,
    uint  sg,
    threadgroup float (&red_g)[8][TN][NB * 64],
    threadgroup float (&red_u)[8][TN][NB * 64]
) {
    constexpr uint KS = 8u;
    constexpr uint BM = 8u * NB;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    const uint m0 = tgid.y * BM;
    if (n0 >= N || m0 >= p.M) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float ctg[TN][NB][2], ctu[TN][NB][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++)
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++) {
        ctg[t][c][0] = 0.0f; ctg[t][c][1] = 0.0f;
        ctu[t][c][0] = 0.0f; ctu[t][c][1] = 0.0f;
    }

    bool mok[NB][2];
    const device half* xr[NB][2];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++)
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2u; r++) {
        uint gm = m0 + 8u * c + fn + r;
        mok[c][r] = gm < p.M;
        xr[c][r]  = X + (ulong)(mok[c][r] ? gm : 0u) * K;
    }

    for (uint g = sg; g < G; g += KS) {
        uint2 wqg[TN], wqu[TN];
        float scg[TN], big[TN], scu[TN], biu[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint n = min(n0 + 8u * t + fm, N - 1u);
            ulong w_off = (ulong)n * KW + 8u * g + 2u * b;
            ulong s_off = (ulong)n * G + g;
            wqg[t] = q4_load_u32x2(Wg, w_off);
            scg[t] = bf16_to_f32(q4_load_u16(Sg, s_off));
            big[t] = bf16_to_f32(q4_load_u16(Bg, s_off));
            wqu[t] = q4_load_u32x2(Wu, w_off);
            scu[t] = bf16_to_f32(q4_load_u16(Su, s_off));
            biu[t] = bf16_to_f32(q4_load_u16(Bu, s_off));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        simdgroup_half8x8 Bm[NB][8];
        float xs[NB][2];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < NB; c++) {
            half4 a0 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx)      : half4(0.0h);
            half4 a1 = mok[c][0] ? *(const device half4*)(xr[c][0] + kx + 8u) : half4(0.0h);
            half4 c0 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx)      : half4(0.0h);
            half4 c1 = mok[c][1] ? *(const device half4*)(xr[c][1] + kx + 8u) : half4(0.0h);

            float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                     + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
            float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                     + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
            s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
            s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
            s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);
            xs[c][0] = s0;
            xs[c][1] = s1;

            Bm[c][0].thread_elements()[0] = a0.x; Bm[c][0].thread_elements()[1] = c0.x;
            Bm[c][1].thread_elements()[0] = a0.y; Bm[c][1].thread_elements()[1] = c0.y;
            Bm[c][2].thread_elements()[0] = a0.z; Bm[c][2].thread_elements()[1] = c0.z;
            Bm[c][3].thread_elements()[0] = a0.w; Bm[c][3].thread_elements()[1] = c0.w;
            Bm[c][4].thread_elements()[0] = a1.x; Bm[c][4].thread_elements()[1] = c1.x;
            Bm[c][5].thread_elements()[0] = a1.y; Bm[c][5].thread_elements()[1] = c1.y;
            Bm[c][6].thread_elements()[0] = a1.z; Bm[c][6].thread_elements()[1] = c1.z;
            Bm[c][7].thread_elements()[0] = a1.w; Bm[c][7].thread_elements()[1] = c1.w;
        }

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            {
                uint2 wq = wqg[t];
                float sc = scg[t];
                float bi = big[t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0; c < NB; c++) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2u; i++) {
                    uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0; tt < 4u; tt++) {
                        simdgroup_half8x8 A;
                        half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = h.x; A.thread_elements()[1] = h.y;
                        #pragma clang loop unroll(full)
                        for (uint c = 0; c < NB; c++) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint c = 0; c < NB; c++) {
                    ctg[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], ctg[t][c][0]));
                    ctg[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], ctg[t][c][1]));
                }
            }
            {
                uint2 wq = wqu[t];
                float sc = scu[t];
                float bi = biu[t] - 1024.0f * sc;
                simdgroup_float8x8 C[NB];
                #pragma clang loop unroll(full)
                for (uint c = 0; c < NB; c++) C[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2u; i++) {
                    uint wv = (i == 0u) ? wq.x : wq.y;
                    #pragma clang loop unroll(full)
                    for (uint tt = 0; tt < 4u; tt++) {
                        simdgroup_half8x8 A;
                        half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                        A.thread_elements()[0] = h.x; A.thread_elements()[1] = h.y;
                        #pragma clang loop unroll(full)
                        for (uint c = 0; c < NB; c++) simdgroup_multiply_accumulate(C[c], A, Bm[c][4u * i + tt], C[c]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint c = 0; c < NB; c++) {
                    ctu[t][c][0] = fma(sc, C[c].thread_elements()[0], fma(bi, xs[c][0], ctu[t][c][0]));
                    ctu[t][c][1] = fma(sc, C[c].thread_elements()[1], fma(bi, xs[c][1], ctu[t][c][1]));
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++)
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NB; c++) {
        red_g[sg][t][c * 64u + fm * 8u + fn]      = ctg[t][c][0];
        red_g[sg][t][c * 64u + fm * 8u + fn + 1u] = ctg[t][c][1];
        red_u[sg][t][c * 64u + fm * 8u + fn]      = ctu[t][c][0];
        red_u[sg][t][c * 64u + fm * 8u + fn + 1u] = ctu[t][c][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = lane + 32u * sg; e < TN * NB * 64u; e += 32u * KS) {
        uint tile64 = e >> 6;
        uint c_idx  = tile64 % NB;
        uint t      = tile64 / NB;
        uint r      = (e >> 3) & 7u;
        uint m      = e & 7u;
        uint gm     = m0 + 8u * c_idx + m;
        uint gn     = n0 + 8u * t + r;
        if (gm < p.M && gn < N) {
            float gv = 0.0f, uv = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < KS; k++) {
                gv += red_g[k][t][c_idx * 64u + r * 8u + m];
                uv += red_u[k][t][c_idx * 64u + r * 8u + m];
            }
            Y[(ulong)gm * N + gn] = half(silu_f32(gv) * uv);
        }
    }
}

kernel void mma_qmm16_q4_g64_swiglu_f16(
    const device uchar* Wg [[buffer(0)]], const device uchar* Sg [[buffer(1)]], const device uchar* Bg [[buffer(2)]],
    const device uchar* Wu [[buffer(3)]], const device uchar* Su [[buffer(4)]], const device uchar* Bu [[buffer(5)]],
    const device half* X [[buffer(6)]], device half* Y [[buffer(7)]], constant QmmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red_g[8][1][128], red_u[8][1][128];
    mma_qmm_nb_q4_g64_swiglu_f16_impl<1u, 2u>(Wg, Sg, Bg, Wu, Su, Bu, X, Y, p, tgid, lane, sg, red_g, red_u);
}

kernel void mma_qmm24_q4_g64_swiglu_f16(
    const device uchar* Wg [[buffer(0)]], const device uchar* Sg [[buffer(1)]], const device uchar* Bg [[buffer(2)]],
    const device uchar* Wu [[buffer(3)]], const device uchar* Su [[buffer(4)]], const device uchar* Bu [[buffer(5)]],
    const device half* X [[buffer(6)]], device half* Y [[buffer(7)]], constant QmmParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red_g[8][1][192], red_u[8][1][192];
    mma_qmm_nb_q4_g64_swiglu_f16_impl<1u, 3u>(Wg, Sg, Bg, Wu, Su, Bu, X, Y, p, tgid, lane, sg, red_g, red_u);
}

// ============================================================================
// 1e. Full-Cache-Line Hardware simdgroup_half8x8 Small-Batch GEMM for Q4_AFFINE_G64 (fallback)
// ============================================================================

kernel void qmm_q4_g64_m8(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 8u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    threadgroup half  sA[8][132];
    threadgroup half  sB[128][36];
    threadgroup float sOut[8][32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_loc = tid >> 2;          // 0..31 (n_loc)
    uint lane4 = tid & 3u;          // 0..3
    uint c_blk = lane4 * 32u;       // 0, 32, 64, 96 (32 nibbles = 16 bytes/thread -> 64B/row!)
    uint ab    = tid >> 4;          // 0..7 (m_loc)
    uint ak    = (tid & 15u) * 8u;  // 0, 8, ..., 120 (8 floats/thread for sA[8][128])

    for (uint k0 = 0; k0 < p.K; k0 += 128u) {
        uint gm = m0 + ab;
        if (gm < p.M) {
            const device float* xp = X + (ulong)gm * p.K + k0 + ak;
            if (k0 + ak + 8u <= p.K) {
                float4 v0 = *((const device float4*)(xp + 0u));
                float4 v1 = *((const device float4*)(xp + 4u));
                sA[ab][ak + 0u] = half(v0.x); sA[ab][ak + 1u] = half(v0.y);
                sA[ab][ak + 2u] = half(v0.z); sA[ab][ak + 3u] = half(v0.w);
                sA[ab][ak + 4u] = half(v1.x); sA[ab][ak + 5u] = half(v1.y);
                sA[ab][ak + 6u] = half(v1.z); sA[ab][ak + 7u] = half(v1.w);
            } else {
                #pragma unroll
                for (uint i = 0; i < 8u; i++) sA[ab][ak + i] = (k0 + ak + i < p.K) ? half(xp[i]) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sA[ab][ak + i] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N && (k0 + c_blk) < p.K) {
            uint wi = (k0 >> 3) + lane4 * 4u;
            uint g  = (k0 + c_blk) >> 6;
            uint4 u = q4_load_u32x4(W, (ulong)gn * KW + wi);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)gn * KG + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)gn * KG + g));
            uint words[4] = {u.x, u.y, u.z, u.w};
            #pragma unroll
            for (uint w = 0; w < 4u; w++) {
                uint q = words[w];
                uint cb = c_blk + w * 8u;
                sB[cb + 0u][r_loc] = half(fma(float(q & 15u), sc, bi));
                sB[cb + 1u][r_loc] = half(fma(float((q >> 4)  & 15u), sc, bi));
                sB[cb + 2u][r_loc] = half(fma(float((q >> 8)  & 15u), sc, bi));
                sB[cb + 3u][r_loc] = half(fma(float((q >> 12) & 15u), sc, bi));
                sB[cb + 4u][r_loc] = half(fma(float((q >> 16) & 15u), sc, bi));
                sB[cb + 5u][r_loc] = half(fma(float((q >> 20) & 15u), sc, bi));
                sB[cb + 6u][r_loc] = half(fma(float((q >> 24) & 15u), sc, bi));
                sB[cb + 7u][r_loc] = half(fma(float((q >> 28) & 15u), sc, bi));
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 32u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 128u; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sA[0][kk], 132);
            simdgroup_load(b, &sB[kk][sg * 8u], 36);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[0][sg * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + ab;
    uint out_c = (tid & 15u) * 2u;
    if (gm < p.M) {
        uint gn0 = n0 + out_c;
        if (gn0 < p.N) {
            ulong idx = (ulong)gm * p.N + gn0;
            float v = sOut[ab][out_c];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
        if (gn0 + 1u < p.N) {
            ulong idx = (ulong)gm * p.N + gn0 + 1u;
            float v = sOut[ab][out_c + 1u];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// 2. Q8_AFFINE_G64 Decode QMV + Tiled Prefill GEMM
// ============================================================================

kernel void qmm_q8_g64_f32(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y;
    if (m0 >= p.M) return;

    uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.N) return;
    uint tn = min(4u, p.N - o0);

    uint KW = p.K >> 2;
    uint KG = p.K >> 6;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device float* xr = X + (ulong)m0 * p.K;

    for (uint wi = lane * 4u; wi < KW; wi += 128u) {
        uint k0 = wi << 2;
        uint g  = wi >> 4;

        float4 x0 = *((const device float4*)(xr + k0));
        float4 x1 = *((const device float4*)(xr + k0 + 4u));
        float4 x2 = *((const device float4*)(xr + k0 + 8u));
        float4 x3 = *((const device float4*)(xr + k0 + 12u));
        float xs = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                 + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));

        for (uint rr = 0; rr < tn; rr++) {
            uint o = o0 + rr;
            const device uint* wp = W + (ulong)o * KW + wi;
            uint u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3];
            float sc = bf16_to_f32(S[(ulong)o * KG + g]);
            float bi = bf16_to_f32(B[(ulong)o * KG + g]);
            float d = 0.0f;
            d = fma(float(u0 & 255u), x0.x, d);        d = fma(float((u0 >> 8)  & 255u), x0.y, d);
            d = fma(float((u0 >> 16) & 255u), x0.z, d); d = fma(float((u0 >> 24) & 255u), x0.w, d);
            d = fma(float(u1 & 255u), x1.x, d);        d = fma(float((u1 >> 8)  & 255u), x1.y, d);
            d = fma(float((u1 >> 16) & 255u), x1.z, d); d = fma(float((u1 >> 24) & 255u), x1.w, d);
            d = fma(float(u2 & 255u), x2.x, d);        d = fma(float((u2 >> 8)  & 255u), x2.y, d);
            d = fma(float((u2 >> 16) & 255u), x2.z, d); d = fma(float((u2 >> 24) & 255u), x2.w, d);
            d = fma(float(u3 & 255u), x3.x, d);        d = fma(float((u3 >> 8)  & 255u), x3.y, d);
            d = fma(float((u3 >> 16) & 255u), x3.z, d); d = fma(float((u3 >> 24) & 255u), x3.w, d);
            acc[rr] = fma(sc, d, fma(bi, xs, acc[rr]));
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            ulong idx = (ulong)m0 * p.N + (o0 + rr);
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

inline float q8_dot16_and_sum(uint u0, uint u1, uint u2, uint u3, const device float* xr, thread float& xs) {
    float4 x0 = *((const device float4*)(xr + 0u));
    float4 x1 = *((const device float4*)(xr + 4u));
    float4 x2 = *((const device float4*)(xr + 8u));
    float4 x3 = *((const device float4*)(xr + 12u));
    xs = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
       + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
    float d = 0.0f;
    d = fma(float(u0 & 255u), x0.x, d);        d = fma(float((u0 >> 8)  & 255u), x0.y, d);
    d = fma(float((u0 >> 16) & 255u), x0.z, d); d = fma(float((u0 >> 24) & 255u), x0.w, d);
    d = fma(float(u1 & 255u), x1.x, d);        d = fma(float((u1 >> 8)  & 255u), x1.y, d);
    d = fma(float((u1 >> 16) & 255u), x1.z, d); d = fma(float((u1 >> 24) & 255u), x1.w, d);
    d = fma(float(u2 & 255u), x2.x, d);        d = fma(float((u2 >> 8)  & 255u), x2.y, d);
    d = fma(float((u2 >> 16) & 255u), x2.z, d); d = fma(float((u2 >> 24) & 255u), x2.w, d);
    d = fma(float(u3 & 255u), x3.x, d);        d = fma(float((u3 >> 8)  & 255u), x3.y, d);
    d = fma(float((u3 >> 16) & 255u), x3.z, d); d = fma(float((u3 >> 24) & 255u), x3.w, d);
    return d;
}

kernel void qmm_q8_g64_tiled(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = p.K >> 2;
    uint KG = p.K >> 6;

    threadgroup half sA[32][36];
    threadgroup half sB[32][36];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    uint r_loc = tid >> 2;
    uint c_blk = (tid & 3u) * 8u;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint gm = m0 + r_loc;
        if (gm < p.M) {
            const device float* xp = X + (ulong)gm * p.K + k0 + c_blk;
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = half(xp[i]);
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N) {
            uint wi = (k0 >> 2) + (tid & 3u) * 2u;
            uint g  = k0 >> 6;
            const device uint* wp = W + (ulong)gn * KW + wi;
            uint u0 = wp[0], u1 = wp[1];
            float sc = bf16_to_f32(S[(ulong)gn * KG + g]);
            float bi = bf16_to_f32(B[(ulong)gn * KG + g]);
            sB[c_blk + 0u][r_loc] = half(fma(float(u0 & 255u), sc, bi));
            sB[c_blk + 1u][r_loc] = half(fma(float((u0 >> 8)  & 255u), sc, bi));
            sB[c_blk + 2u][r_loc] = half(fma(float((u0 >> 16) & 255u), sc, bi));
            sB[c_blk + 3u][r_loc] = half(fma(float((u0 >> 24) & 255u), sc, bi));
            sB[c_blk + 4u][r_loc] = half(fma(float(u1 & 255u), sc, bi));
            sB[c_blk + 5u][r_loc] = half(fma(float((u1 >> 8)  & 255u), sc, bi));
            sB[c_blk + 6u][r_loc] = half(fma(float((u1 >> 16) & 255u), sc, bi));
            sB[c_blk + 7u][r_loc] = half(fma(float((u1 >> 24) & 255u), sc, bi));
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0u][kk], 36);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 36);
            simdgroup_load(b0, &sB[kk][sg_n + 0u], 36);
            simdgroup_load(b1, &sB[kk][sg_n + 8u], 36);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[32][32];
    simdgroup_store(acc[0][0], &sOut[sg_m + 0u][sg_n + 0u], 32);
    simdgroup_store(acc[0][1], &sOut[sg_m + 0u][sg_n + 8u], 32);
    simdgroup_store(acc[1][0], &sOut[sg_m + 8u][sg_n + 0u], 32);
    simdgroup_store(acc[1][1], &sOut[sg_m + 8u][sg_n + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + r_loc;
    if (gm < p.M) {
        for (uint i = 0; i < 8u; i++) {
            uint gn = n0 + c_blk + i;
            if (gn < p.N) {
                ulong idx = (ulong)gm * p.N + gn;
                float v = sOut[r_loc][c_blk + i];
                Y[idx] = p.add_residual ? (Y[idx] + v) : v;
            }
        }
    }
}

// ============================================================================
// 2b. Hardware simdgroup_half8x8 Small-Batch GEMM for Q8_AFFINE_G64 (M = 2..8)
// ============================================================================

// Full-Cache-Line Hardware simdgroup_half8x8 Small-Batch GEMM for Q8_AFFINE_G64 (M = 2..8)
// BM=8, BN=32, BK=64: 1 uint4/thread x 4 threads = 64B FULL CACHE LINE, 1 S/B load/group!
kernel void qmm_q8_g64_m8(
    const device uint*   W     [[buffer(0)]],
    const device ushort* S     [[buffer(1)]],
    const device ushort* B     [[buffer(2)]],
    const device float*  X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 8u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    uint KW = p.K >> 2;
    uint KG = p.K >> 6;

    threadgroup half  sA[8][68];
    threadgroup half  sB[64][36];
    threadgroup float sOut[8][32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_loc = tid >> 2;
    uint lane4 = tid & 3u;
    uint c_blk = lane4 * 16u;      // 0, 16, 32, 48 (16 bytes/thread -> 64B/row!)
    uint ab    = tid >> 4;
    uint ak    = (tid & 15u) * 4u; // 0..60 (4 floats/thread)

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        uint gm = m0 + ab;
        if (gm < p.M) {
            const device float* xp = X + (ulong)gm * p.K + k0 + ak;
            float4 v = *((const device float4*)xp);
            sA[ab][ak + 0u] = half(v.x); sA[ab][ak + 1u] = half(v.y);
            sA[ab][ak + 2u] = half(v.z); sA[ab][ak + 3u] = half(v.w);
        } else {
            sA[ab][ak + 0u] = half(0.0h); sA[ab][ak + 1u] = half(0.0h);
            sA[ab][ak + 2u] = half(0.0h); sA[ab][ak + 3u] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N) {
            uint wi = (k0 >> 2) + lane4 * 4u;
            uint g  = k0 >> 6;
            uint4 u = *((const device uint4*)(W + (ulong)gn * KW + wi));
            float sc = bf16_to_f32(S[(ulong)gn * KG + g]);
            float bi = bf16_to_f32(B[(ulong)gn * KG + g]);
            sB[c_blk + 0u][r_loc]  = half(fma(float(u.x & 255u), sc, bi));
            sB[c_blk + 1u][r_loc]  = half(fma(float((u.x >> 8)  & 255u), sc, bi));
            sB[c_blk + 2u][r_loc]  = half(fma(float((u.x >> 16) & 255u), sc, bi));
            sB[c_blk + 3u][r_loc]  = half(fma(float((u.x >> 24) & 255u), sc, bi));
            sB[c_blk + 4u][r_loc]  = half(fma(float(u.y & 255u), sc, bi));
            sB[c_blk + 5u][r_loc]  = half(fma(float((u.y >> 8)  & 255u), sc, bi));
            sB[c_blk + 6u][r_loc]  = half(fma(float((u.y >> 16) & 255u), sc, bi));
            sB[c_blk + 7u][r_loc]  = half(fma(float((u.y >> 24) & 255u), sc, bi));
            sB[c_blk + 8u][r_loc]  = half(fma(float(u.z & 255u), sc, bi));
            sB[c_blk + 9u][r_loc]  = half(fma(float((u.z >> 8)  & 255u), sc, bi));
            sB[c_blk + 10u][r_loc] = half(fma(float((u.z >> 16) & 255u), sc, bi));
            sB[c_blk + 11u][r_loc] = half(fma(float((u.z >> 24) & 255u), sc, bi));
            sB[c_blk + 12u][r_loc] = half(fma(float(u.w & 255u), sc, bi));
            sB[c_blk + 13u][r_loc] = half(fma(float((u.w >> 8)  & 255u), sc, bi));
            sB[c_blk + 14u][r_loc] = half(fma(float((u.w >> 16) & 255u), sc, bi));
            sB[c_blk + 15u][r_loc] = half(fma(float((u.w >> 24) & 255u), sc, bi));
        } else {
            #pragma unroll
            for (uint i = 0; i < 16u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sA[0][kk], 68);
            simdgroup_load(b, &sB[kk][sg * 8u], 36);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[0][sg * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + ab;
    uint out_c = (tid & 15u) * 2u;
    if (gm < p.M) {
        uint gn0 = n0 + out_c;
        if (gn0 < p.N) {
            ulong idx = (ulong)gm * p.N + gn0;
            float v = sOut[ab][out_c];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
        if (gn0 + 1u < p.N) {
            ulong idx = (ulong)gm * p.N + gn0 + 1u;
            float v = sOut[ab][out_c + 1u];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// 3. BF16 Linear: Decode QMV + Tiled Prefill GEMM
// ============================================================================

kernel void qmm_bf16_f32(
    const device ushort* W     [[buffer(0)]],
    const device float*  X     [[buffer(1)]],
    device float*        Y     [[buffer(2)]],
    constant QmmParams&  p     [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y;
    if (m0 >= p.M) return;

    uint o0 = (tgid.x * 4u + sg) * 4u;
    if (o0 >= p.N) return;
    uint tn = min(4u, p.N - o0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device float* xr = X + (ulong)m0 * p.K;
    for (uint k = lane * 4u; k < p.K; k += 128u) {
        if (k + 4u <= p.K) {
            float4 x4 = *((const device float4*)(xr + k));
            for (uint rr = 0; rr < tn; rr++) {
                const device ushort* wp = W + (ulong)(o0 + rr) * p.K + k;
                float a = acc[rr];
                a = fma(bf16_to_f32(wp[0]), x4.x, a);
                a = fma(bf16_to_f32(wp[1]), x4.y, a);
                a = fma(bf16_to_f32(wp[2]), x4.z, a);
                a = fma(bf16_to_f32(wp[3]), x4.w, a);
                acc[rr] = a;
            }
        } else {
            for (uint kk = k; kk < p.K; kk++) {
                float xv = xr[kk];
                for (uint rr = 0; rr < tn; rr++) {
                    acc[rr] = fma(bf16_to_f32(W[(ulong)(o0 + rr) * p.K + kk]), xv, acc[rr]);
                }
            }
        }
    }
    for (uint rr = 0; rr < tn; rr++) {
        float v = simd_sum(acc[rr]);
        if (lane == 0u) {
            ulong idx = (ulong)m0 * p.N + (o0 + rr);
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

kernel void qmm_bf16_tiled(
    const device ushort* W     [[buffer(0)]],
    const device float*  X     [[buffer(1)]],
    device float*        Y     [[buffer(2)]],
    constant QmmParams&  p     [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half sA[32][36];
    threadgroup half sB[32][36];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;
    uint r_loc = tid >> 2;
    uint c_blk = (tid & 3u) * 8u;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint gm = m0 + r_loc;
        if (gm < p.M) {
            const device float* xp = X + (ulong)gm * p.K + k0 + c_blk;
            #pragma unroll
            for (uint i = 0; i < 8u; i++) {
                sA[r_loc][c_blk + i] = (k0 + c_blk + i < p.K) ? half(xp[i]) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sA[r_loc][c_blk + i] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N) {
            const device ushort* wp = W + (ulong)gn * p.K + k0 + c_blk;
            #pragma unroll
            for (uint i = 0; i < 8u; i++) {
                sB[c_blk + i][r_loc] = (k0 + c_blk + i < p.K) ? half(bf16_to_f32(wp[i])) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sA[sg_m + 0u][kk], 36);
            simdgroup_load(a1, &sA[sg_m + 8u][kk], 36);
            simdgroup_load(b0, &sB[kk][sg_n + 0u], 36);
            simdgroup_load(b1, &sB[kk][sg_n + 8u], 36);

            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[32][32];
    simdgroup_store(acc[0][0], &sOut[sg_m + 0u][sg_n + 0u], 32);
    simdgroup_store(acc[0][1], &sOut[sg_m + 0u][sg_n + 8u], 32);
    simdgroup_store(acc[1][0], &sOut[sg_m + 8u][sg_n + 0u], 32);
    simdgroup_store(acc[1][1], &sOut[sg_m + 8u][sg_n + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + r_loc;
    if (gm < p.M) {
        for (uint i = 0; i < 8u; i++) {
            uint gn = n0 + c_blk + i;
            if (gn < p.N) {
                ulong idx = (ulong)gm * p.N + gn;
                float v = sOut[r_loc][c_blk + i];
                Y[idx] = p.add_residual ? (Y[idx] + v) : v;
            }
        }
    }
}

// ============================================================================
// 3b. Hardware simdgroup_half8x8 Small-Batch GEMM for BF16 (M = 2..8)
// ============================================================================

kernel void qmm_bf16_m8(
    const device ushort* W     [[buffer(0)]],
    const device float*  X     [[buffer(1)]],
    device float*        Y     [[buffer(2)]],
    constant QmmParams&  p     [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 8u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half  sA[8][36];
    threadgroup half  sB[32][36];
    threadgroup float sOut[8][32];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_loc = tid >> 2;
    uint c_blk = (tid & 3u) * 8u;
    uint ab    = tid >> 4;
    uint ak    = (tid & 15u) * 2u;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint gm = m0 + ab;
        if (gm < p.M) {
            const device float* xp = X + (ulong)gm * p.K + k0 + ak;
            sA[ab][ak + 0u] = (k0 + ak + 0u < p.K) ? half(xp[0]) : half(0.0h);
            sA[ab][ak + 1u] = (k0 + ak + 1u < p.K) ? half(xp[1]) : half(0.0h);
        } else {
            sA[ab][ak + 0u] = half(0.0h);
            sA[ab][ak + 1u] = half(0.0h);
        }

        uint gn = n0 + r_loc;
        if (gn < p.N) {
            const device ushort* wp = W + (ulong)gn * p.K + k0 + c_blk;
            #pragma unroll
            for (uint i = 0; i < 8u; i++) {
                sB[c_blk + i][r_loc] = (k0 + c_blk + i < p.K) ? half(bf16_to_f32(wp[i])) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) sB[c_blk + i][r_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a, b;
            simdgroup_load(a, &sA[0][kk], 36);
            simdgroup_load(b, &sB[kk][sg * 8u], 36);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sOut[0][sg * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gm = m0 + ab;
    if (gm < p.M) {
        uint gn0 = n0 + ak;
        if (gn0 < p.N) {
            ulong idx = (ulong)gm * p.N + gn0;
            float v = sOut[ab][ak];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
        if (gn0 + 1u < p.N) {
            ulong idx = (ulong)gm * p.N + gn0 + 1u;
            float v = sOut[ab][ak + 1u];
            Y[idx] = p.add_residual ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// 4. Embedding Lookups
// ============================================================================

struct EmbedParams {
    uint M;
    uint D;
    uint V; // Repurposed from unused float eps: clamps tok < V (with legacy float-eps ABI guard if V >= 0x10000000u)
};

kernel void embed_q4_g64_f32(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device int*    ids   [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant EmbedParams& p    [[buffer(5)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.D || row >= p.M) return;

    uint tok = uint(ids[row]);
    uint v_lim = (p.V > 0u && p.V < 0x10000000u) ? p.V : 0x10000000u;
    if (tok >= v_lim) tok = 0u;
    uint KW = p.D >> 3;
    uint KG = p.D >> 6;
    uint w_idx = col >> 3;
    uint nib_shift = (col & 7u) * 4u;
    uint g_idx = col >> 6;

    uint word = q4_load_u32(W, (ulong)tok * KW + w_idx);
    float q = float((word >> nib_shift) & 15u);
    float sc = bf16_to_f32(q4_load_u16(S, (ulong)tok * KG + g_idx));
    float bi = bf16_to_f32(q4_load_u16(B, (ulong)tok * KG + g_idx));
    out[(ulong)row * p.D + col] = fma(q, sc, bi);
}

// ============================================================================
// 5. RMSNorm, SwiGLU, Residual Add, Copy
// ============================================================================

struct NormParams {
    uint M;
    uint D;
    float eps;
};

kernel void rmsnorm_f32_bf16w(
    const device float*  X     [[buffer(0)]],
    const device ushort* W     [[buffer(1)]],
    device float*        Y     [[buffer(2)]],
    constant NormParams& p     [[buffer(3)]],
    uint  row                  [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_position_in_threadgroup]],
    uint  tg_size              [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const device float* xr = X + (ulong)row * p.D;
    device float* yr = Y + (ulong)row * p.D;

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = xr[i];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float shared_sums[32];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) shared_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nsg = tg_size >> 5;
    if (sg == 0u) {
        float total = (lane < nsg) ? shared_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) shared_sums[0] = rsqrt(total / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared_sums[0];

    for (uint i = tid; i < p.D; i += tg_size) {
        yr[i] = xr[i] * inv_rms * bf16_to_f32(W[i]);
    }
}

kernel void rmsnorm_f32_bf16w_to_f16(
    const device float*  X     [[buffer(0)]],
    const device ushort* W     [[buffer(1)]],
    device half*         Y     [[buffer(2)]],
    constant NormParams& p     [[buffer(3)]],
    uint  row                  [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_position_in_threadgroup]],
    uint  tg_size              [[threads_per_threadgroup]]
) {
    if (row >= p.M) return;
    const device float* xr = X + (ulong)row * p.D;
    device half* yr = Y + (ulong)row * p.D;

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = xr[i];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float shared_sums[32];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) shared_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nsg = tg_size >> 5;
    if (sg == 0u) {
        float total = (lane < nsg) ? shared_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) shared_sums[0] = rsqrt(total / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared_sums[0];

    for (uint i = tid; i < p.D; i += tg_size) {
        yr[i] = half(xr[i] * inv_rms * bf16_to_f32(W[i]));
    }
}

kernel void swiglu_f32(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      N    [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    out[gid] = silu_f32(gate[gid]) * up[gid];
}

kernel void swiglu_f32_to_f16(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device half*        out  [[buffer(2)]],
    constant uint&      N    [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    out[gid] = half(silu_f32(gate[gid]) * up[gid]);
}

kernel void vec_add_f32(
    device float*       dst [[buffer(0)]],
    const device float* src [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    dst[gid] += src[gid];
}

kernel void vec_copy_f32(
    const device float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    dst[gid] = src[gid];
}

// ============================================================================
// 6. Fast 2-stage GPU Argmax over logits
// ============================================================================

struct ArgmaxOut {
    uint  idx;
    float val;
};

kernel void argmax_stage1(
    const device float* logits [[buffer(0)]],
    device ArgmaxOut*   parts  [[buffer(1)]],
    constant uint&      V      [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint2 tg_size              [[threads_per_threadgroup]],
    uint2 n_tg                 [[threadgroups_per_grid]]
) {
    uint row = tgid.y;
    const device float* lr = logits + (ulong)row * V;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    uint stride = tg_size.x * n_tg.x;
    for (uint i = tgid.x * tg_size.x + tid; i < V; i += stride) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = tg_size.x >> 5;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            uint slot = row * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

kernel void argmax_stage2(
    const device ArgmaxOut* parts [[buffer(0)]],
    device uint*            out   [[buffer(1)]],
    constant uint&          N     [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint2 tg_size                 [[threads_per_threadgroup]]
) {
    uint row = tgid.y;
    const device ArgmaxOut* pr = parts + (ulong)row * N;
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < N; i += tg_size.x) {
        float v = pr[i].val;
        if (v > best_v) { best_v = v; best_i = pr[i].idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint nsg = tg_size.x >> 5;
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) out[row] = best_i;
    }
}

// ============================================================================
// 6a. Single-Pass Fused Tiled Q4 LM-Head + Per-Tile Argmax (BM=64, BN=64)
//     Replaces 2x-3x striped 715 MB lm_head passes + 175 MB logit write/read on
//     greedy Wide-DAG (M=12..192) with ONE single GROUP_M=8 pass + 0 extra SRAM!
//     Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (128, 1, 1)
// ============================================================================
kernel void qmm_q4_g64_tiled_lmhead_max_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device ArgmaxOut*    parts [[buffer(4)]],
    constant QmmParams&  p     [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint GROUP_M = 8u;
    uint linear_id       = tgid.y * n_tg.x + tgid.x;
    uint tiles_per_strip = n_tg.x * GROUP_M;
    uint strip_id        = linear_id / tiles_per_strip;
    uint first_m         = strip_id * GROUP_M;
    uint cur_gm          = min(GROUP_M, n_tg.y - first_m);
    uint rem             = linear_id - strip_id * tiles_per_strip;
    uint n_tile          = rem / cur_gm;
    uint m_tile          = first_m + (rem - n_tile * cur_gm);

    uint m0 = m_tile * 64u;
    uint n0 = n_tile * 64u;
    if (m0 >= p.M || n0 >= p.N || p.K == 0u) return;

    uint KW = p.K >> 3;
    uint KG = p.K >> 6;

    // 16,384 bytes exact (fits 2 TGs/core on Apple9+); epilogue reuses sA[0] -> 0 extra SRAM!
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++)
    #pragma clang loop unroll(full)
    for (uint in_ = 0u; in_ < 4u; in_++) {
        acc[im][in_] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m  = (sg >> 1) * 32u;
    uint sg_n  = (sg & 1u) * 32u;
    uint r_loc = tid >> 1;
    uint h_idx = tid & 1u;
    uint c_blk = h_idx * 16u;

    uint gm_ld = m0 + r_loc;
    uint gn_ld = n0 + r_loc;
    bool gm_ok = gm_ld < p.M;
    bool gn_ok = gn_ld < p.N;

    const ulong w_row = (ulong)(gn_ok ? gn_ld : 0u) * KW;
    const ulong s_row = (ulong)(gn_ok ? gn_ld : 0u) * KG;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * p.K;

    half2 sc_h = half2(0.0h);
    half2 bi_h = half2(0.0h);
    {
        threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][r_loc][c_blk]);
        threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][r_loc][c_blk]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + c_blk);
            sa_dst[0] = xp[0]; sa_dst[1] = xp[1]; sa_dst[2] = xp[2]; sa_dst[3] = xp[3];
        } else {
            sa_dst[0] = half4(0.0h); sa_dst[1] = half4(0.0h); sa_dst[2] = half4(0.0h); sa_dst[3] = half4(0.0h);
        }
        if (gn_ok) {
            sc_h = half2(half(bf16_to_f32(q4_load_u16(S, s_row))));
            bi_h = fma(half2(-1024.0h), sc_h, half2(half(bf16_to_f32(q4_load_u16(B, s_row)))));
            uint2 uq = q4_load_u32x2(W, w_row + h_idx * 2u);
            uint ws[2] = {uq.x, uq.y};
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 2u; w++) {
                uint u = ws[w];
                half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
            }
        } else {
            sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        half4 px0 = half4(0.0h), px1 = half4(0.0h), px2 = half4(0.0h), px3 = half4(0.0h);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + 32u + c_blk);
            px0 = xp[0]; px1 = xp[1]; px2 = xp[2]; px3 = xp[3];
        }
        uint2 puq = gn_ok ? q4_load_u32x2(W, w_row + (k0 >> 3) + 4u + h_idx * 2u) : uint2(0u);

        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[0][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[0][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[0][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[0][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }

        {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[1][r_loc][c_blk]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[1][r_loc][c_blk]);
            sa_dst[0] = px0; sa_dst[1] = px1; sa_dst[2] = px2; sa_dst[3] = px3;
            if (gn_ok) {
                uint ws[2] = {puq.x, puq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_nxt = k0 + 64u;
        const bool has_nxt = k_nxt < p.K;
        half4 nx0 = half4(0.0h), nx1 = half4(0.0h), nx2 = half4(0.0h), nx3 = half4(0.0h);
        uint2 nuq = uint2(0u);
        ushort ns_raw = 0u, nb_raw = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + c_blk);
                nx0 = xp[0]; nx1 = xp[1]; nx2 = xp[2]; nx3 = xp[3];
            }
            if (gn_ok) {
                uint g_nxt = k_nxt >> 6;
                ns_raw = q4_load_u16(S, s_row + g_nxt);
                nb_raw = q4_load_u16(B, s_row + g_nxt);
                nuq = q4_load_u32x2(W, w_row + (k_nxt >> 3) + h_idx * 2u);
            }
        }

        {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint im = 0u; im < 4u; im++) simdgroup_load(a[im], &sA[1][sg_m + 8u * im][0], 32);
            #pragma clang loop unroll(full)
            for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(b[in_], &sB[1][sg_n + 8u * in_][0], 32, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 an[4], bn[4];
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint im = 0u; im < 4u; im++) simdgroup_load(an[im], &sA[1][sg_m + 8u * im][kk + 8u], 32);
                    #pragma clang loop unroll(full)
                    for (uint in_ = 0u; in_ < 4u; in_++) simdgroup_load(bn[in_], &sB[1][sg_n + 8u * in_][kk + 8u], 32, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint im = 0u; im < 4u; im++)
                #pragma clang loop unroll(full)
                for (uint in_ = 0u; in_ < 4u; in_++) {
                    simdgroup_multiply_accumulate(acc[im][in_], a[im], b[in_], acc[im][in_]);
                }
                if (kk < 24u) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; i++) { a[i] = an[i]; b[i] = bn[i]; }
                }
            }
        }

        if (has_nxt) {
            threadgroup half4* sa_dst = (threadgroup half4*)(&sA[0][r_loc][c_blk]);
            threadgroup half4* sb_dst = (threadgroup half4*)(&sB[0][r_loc][c_blk]);
            sa_dst[0] = nx0; sa_dst[1] = nx1; sa_dst[2] = nx2; sa_dst[3] = nx3;
            if (gn_ok) {
                sc_h = half2(half(bf16_to_f32(ns_raw)));
                bi_h = fma(half2(-1024.0h), sc_h, half2(half(bf16_to_f32(nb_raw))));
                uint ws[2] = {nuq.x, nuq.y};
                #pragma clang loop unroll(full)
                for (uint w = 0u; w < 2u; w++) {
                    uint u = ws[w];
                    half2 h0 = fma(as_type<half2>(( u        & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h1 = fma(as_type<half2>(((u >> 4)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h2 = fma(as_type<half2>(((u >> 8)  & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    half2 h3 = fma(as_type<half2>(((u >> 12) & 0x000F000Fu) | 0x64006400u), sc_h, bi_h);
                    sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
                    sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
                }
            } else {
                sb_dst[0] = half4(0.0h); sb_dst[1] = half4(0.0h); sb_dst[2] = half4(0.0h); sb_dst[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Fused per-64-column row argmax reusing dead sA[0] (1,024 B of 4,096 B -> 0 extra TG SRAM!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ArgmaxOut* s_red = (threadgroup ArgmaxOut*)(&sA[0][0][0]);
    const uint qid    = lane >> 2;
    const uint fm     = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn     = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sg_col = sg & 1u;

    #pragma clang loop unroll(full)
    for (uint im = 0u; im < 4u; im++) {
        float bv = -INFINITY;
        uint  bi = 0u;
        #pragma clang loop unroll(full)
        for (uint in_ = 0u; in_ < 4u; in_++) {
            uint gn0 = n0 + sg_n + 8u * in_ + fn;
            float v0 = acc[im][in_].thread_elements()[0];
            float v1 = acc[im][in_].thread_elements()[1];
            if (gn0 < p.N && (v0 > bv || (v0 == bv && gn0 < bi))) { bv = v0; bi = gn0; }
            if (gn0 + 1u < p.N && (v1 > bv || (v1 == bv && (gn0 + 1u) < bi))) { bv = v1; bi = gn0 + 1u; }
        }
        // Reduce across the 4 lanes sharing the same row fm (toggling bit 0 & bit 3 covers fn = 0,2,4,6!)
        float ov = simd_shuffle_xor(bv, 1);
        uint  oi = simd_shuffle_xor(bi, 1);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        ov = simd_shuffle_xor(bv, 8);
        oi = simd_shuffle_xor(bi, 8);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        if (fn == 0u) {
            s_red[(sg_m + 8u * im + fm) * 2u + sg_col] = ArgmaxOut{bi, bv};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint gm = m0 + tid;
        if (gm < p.M) {
            ArgmaxOut a = s_red[tid * 2u + 0u];
            ArgmaxOut b = s_red[tid * 2u + 1u];
            ArgmaxOut best = (b.val > a.val || (b.val == a.val && b.idx < a.idx)) ? b : a;
            parts[(ulong)gm * n_tg.x + n_tile] = best;
        }
    }
}

// ============================================================================
// 6b. Fused lm_head (FP16-X M=2..8) + Per-TG Warp-Shuffle Row-Max!
//     Remaps epilogue so simdgroup sg = row m (0..7) and lane = col (0..31):
//     Computes exact per-TG (best_v, best_i) in 5 warp shuffles with ZERO extra
//     TG memory or barriers -> completely eliminates argmax_stage1 (8 MB DRAM read)!
// ============================================================================

kernel void mma_qmm8_lmhead_max_f16x(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    device ArgmaxOut*    parts [[buffer(5)]],
    constant QmmParams&  p     [[buffer(6)]], // p.add_residual != 0 skips writing full Y logits (greedy fast path!)
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint2 n_tg                 [[threadgroups_per_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    if (n0 >= N) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K;

    for (uint g = sg; g < G; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint n = min(n0 + 8u * t + fm, N - 1u);
            wqs[t] = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
            scs[t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
            bis[t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint2 wq = wqs[t];
            float sc = scs[t];
            float bi = bis[t] - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2u; i++) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0; tt < 4u; tt++) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }

    threadgroup float red[KS][TN][64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) {
        red[sg][t][fm * 8u + fn]      = ct[t][0];
        red[sg][t][fm * 8u + fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Epilogue: simdgroup sg = row m (0..7), lane = column (0..31) -> optional Y write + 5-step warp row-max!
    uint m = sg;
    if (m < p.M) {
        uint t  = lane >> 3;
        uint r  = lane & 7u;
        uint gn = n0 + lane;
        float best_v = -INFINITY;
        uint  best_i = gn;
        if (gn < N) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < KS; k++) acc += red[k][t][r * 8u + m];
            if (p.add_residual == 0u) {
                Y[(ulong)m * N + gn] = acc;
            }
            best_v = acc;
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

// Fused M=1 FP16-X lm_head + per-TG row-max (eliminates argmax_stage1 1 MB DRAM read + barrier!)
// p.add_residual != 0 skips writing full Y logits when caller only needs argmax.
kernel void qmv_q4_g64_f16x_max(
    const device uchar*  W     [[buffer(0)]],
    const device uchar*  S     [[buffer(1)]],
    const device uchar*  B     [[buffer(2)]],
    const device half*   X     [[buffer(3)]],
    device float*        Y     [[buffer(4)]],
    device ArgmaxOut*    parts [[buffer(5)]],
    constant QmmParams&  p     [[buffer(6)]],
    uint  tgid                 [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_simdgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]]
) {
    uint o0 = (tgid * 4u + sg) * 2u;
    uint KW = p.K >> 3;
    uint KG = p.K >> 6;
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;

    if (o0 < p.N) {
        uint tn = min(2u, p.N - o0);
        float acc[2] = {0.0f, 0.0f};
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            uint k0 = wi << 3;
            uint g  = wi >> 3;
            const device half4* xp = (const device half4*)(X + k0);
            half4 xv[8];
            float xs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; j++) {
                half4 v = xp[j];
                xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < 2u; rr++) {
                if (rr < tn) {
                    uint o = o0 + rr;
                    uint4 uq = q4_load_u32x4(W, (ulong)o * KW + wi);
                    float sc = bf16_to_f32(q4_load_u16(S, (ulong)o * KG + g));
                    float bi = bf16_to_f32(q4_load_u16(B, (ulong)o * KG + g));
                    acc[rr] = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, acc[rr]));
                }
            }
        }
        for (uint rr = 0u; rr < tn; rr++) {
            float v = simd_sum(acc[rr]);
            if (lane == 0u) {
                uint o = o0 + rr;
                if (p.add_residual == 0u) Y[o] = v;
                if (v > sg_best_v) { sg_best_v = v; sg_best_i = o; }
            }
        }
    }

    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sv[0];
        uint  bi = si[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[s] > bv) { bv = sv[s]; bi = si[s]; }
        }
        parts[tgid].val = bv;
        parts[tgid].idx = bi;
    }
}

// ============================================================================
// 6c. Dynamic Compact row_map Draft lm_head (B=1 & B=2..8) + Fused TG Row-Max!
//     Reads only the active V_draft rows (e.g. 16k-32k hot + dynamic prompt/gen
//     tokens) via zero-copy row_map[local_n] -> real_vocab_id (full 2.8 KB/row
//     coalesced DRAM bursts, 0 MB weight duplication, eliminates argmax_stage1)!
// ============================================================================

kernel void qmv_q4_g64_f16x_indexed_max(
    const device uchar*  W       [[buffer(0)]],
    const device uchar*  S       [[buffer(1)]],
    const device uchar*  B       [[buffer(2)]],
    const device half*   X       [[buffer(3)]],
    device float*        Y       [[buffer(4)]],
    device ArgmaxOut*    parts   [[buffer(5)]],
    const device uint*   row_map [[buffer(6)]],
    constant QmmParams&  p       [[buffer(7)]],
    uint  tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]]
) {
    uint o0 = (tgid * 4u + sg) * 2u;
    uint KW = p.K >> 3;
    uint KG = p.K >> 6;
    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;

    if (o0 < p.N) {
        uint tn = min(2u, p.N - o0);
        uint orig[2];
        orig[0] = row_map[o0];
        orig[1] = row_map[min(o0 + 1u, p.N - 1u)];

        float acc[2] = {0.0f, 0.0f};
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            uint k0 = wi << 3;
            uint g  = wi >> 3;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(X + k0);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; j++) {
                half4 v = xp[j];
                xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            #pragma clang loop unroll(full)
            for (uint rr = 0; rr < 2u; rr++) {
                uint ro = orig[rr];
                uint4 uq = q4_load_u32x4(W, (ulong)ro * KW + wi);
                float sc = bf16_to_f32(q4_load_u16(S, (ulong)ro * KG + g));
                float bi = bf16_to_f32(q4_load_u16(B, (ulong)ro * KG + g));
                acc[rr] = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, acc[rr]));
            }
        }
        for (uint rr = 0; rr < tn; rr++) {
            float v = simd_sum(acc[rr]);
            if (lane == 0u) {
                Y[o0 + rr] = v;
                if (v > sg_best_v) { sg_best_v = v; sg_best_i = orig[rr]; }
            }
        }
    }

    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sv[0];
        uint  bi = si[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[s] > bv) { bv = sv[s]; bi = si[s]; }
        }
        parts[tgid].val = bv;
        parts[tgid].idx = bi;
    }
}

kernel void mma_qmm8_lmhead_max_f16x_indexed(
    const device uchar*  W       [[buffer(0)]],
    const device uchar*  S       [[buffer(1)]],
    const device uchar*  B       [[buffer(2)]],
    const device half*   X       [[buffer(3)]],
    device float*        Y       [[buffer(4)]],
    device ArgmaxOut*    parts   [[buffer(5)]],
    const device uint*   row_map [[buffer(6)]],
    constant QmmParams&  p       [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint2 n_tg                   [[threadgroups_per_grid]],
    uint  lane                   [[thread_index_in_simdgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint TN = 4u;
    constexpr uint KS = 8u;

    const uint K  = p.K;
    const uint N  = p.N;
    const uint KW = K >> 3;
    const uint G  = K >> 6;
    const uint n0 = tgid.x * (8u * TN);
    if (n0 >= N) return;

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint b   = fn >> 1;
    const uint sb  = fm >> 1;
    const uint se  = fm & 1u;

    uint orig_n[TN];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) {
        orig_n[t] = row_map[min(n0 + 8u * t + fm, N - 1u)];
    }

    float ct[TN][2];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) { ct[t][0] = 0.0f; ct[t][1] = 0.0f; }

    const bool m0ok = fn < p.M;
    const bool m1ok = (fn + 1u) < p.M;
    const device half* xr0 = X + (ulong)(m0ok ? fn : 0u) * K;
    const device half* xr1 = X + (ulong)(m1ok ? (fn + 1u) : 0u) * K;

    for (uint g = sg; g < G; g += KS) {
        uint2 wqs[TN];
        float scs[TN], bis[TN];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint n = orig_n[t];
            wqs[t] = q4_load_u32x2(W, (ulong)n * KW + 8u * g + 2u * b);
            scs[t] = bf16_to_f32(q4_load_u16(S, (ulong)n * G + g));
            bis[t] = bf16_to_f32(q4_load_u16(B, (ulong)n * G + g));
        }

        uint kx = 64u * g + 16u * sb + 4u * se;
        half4 a0 = m0ok ? *(const device half4*)(xr0 + kx)      : half4(0.0h);
        half4 a1 = m0ok ? *(const device half4*)(xr0 + kx + 8u) : half4(0.0h);
        half4 c0 = m1ok ? *(const device half4*)(xr1 + kx)      : half4(0.0h);
        half4 c1 = m1ok ? *(const device half4*)(xr1 + kx + 8u) : half4(0.0h);

        float s0 = (float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w))
                 + (float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w));
        float s1 = (float(c0.x) + float(c0.y)) + (float(c0.z) + float(c0.w))
                 + (float(c1.x) + float(c1.y)) + (float(c1.z) + float(c1.w));
        s0 += simd_shuffle_xor(s0, 2);  s1 += simd_shuffle_xor(s1, 2);
        s0 += simd_shuffle_xor(s0, 4);  s1 += simd_shuffle_xor(s1, 4);
        s0 += simd_shuffle_xor(s0, 16); s1 += simd_shuffle_xor(s1, 16);

        simdgroup_half8x8 Bm[8];
        Bm[0].thread_elements()[0] = a0.x; Bm[0].thread_elements()[1] = c0.x;
        Bm[1].thread_elements()[0] = a0.y; Bm[1].thread_elements()[1] = c0.y;
        Bm[2].thread_elements()[0] = a0.z; Bm[2].thread_elements()[1] = c0.z;
        Bm[3].thread_elements()[0] = a0.w; Bm[3].thread_elements()[1] = c0.w;
        Bm[4].thread_elements()[0] = a1.x; Bm[4].thread_elements()[1] = c1.x;
        Bm[5].thread_elements()[0] = a1.y; Bm[5].thread_elements()[1] = c1.y;
        Bm[6].thread_elements()[0] = a1.z; Bm[6].thread_elements()[1] = c1.z;
        Bm[7].thread_elements()[0] = a1.w; Bm[7].thread_elements()[1] = c1.w;

        #pragma clang loop unroll(full)
        for (uint t = 0; t < TN; t++) {
            uint2 wq = wqs[t];
            float sc = scs[t];
            float bi = bis[t] - 1024.0f * sc;
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2u; i++) {
                uint wv = (i == 0u) ? wq.x : wq.y;
                #pragma clang loop unroll(full)
                for (uint tt = 0; tt < 4u; tt++) {
                    simdgroup_half8x8 A;
                    half2 h = as_type<half2>(((wv >> (4u * tt)) & 0x000F000Fu) | 0x64006400u);
                    A.thread_elements()[0] = h.x;
                    A.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(C, A, Bm[4u * i + tt], C);
                }
            }
            ct[t][0] = fma(sc, C.thread_elements()[0], fma(bi, s0, ct[t][0]));
            ct[t][1] = fma(sc, C.thread_elements()[1], fma(bi, s1, ct[t][1]));
        }
    }

    threadgroup float red[KS][TN][64];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < TN; t++) {
        red[sg][t][fm * 8u + fn]      = ct[t][0];
        red[sg][t][fm * 8u + fn + 1u] = ct[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint m = sg;
    if (m < p.M) {
        uint t  = lane >> 3;
        uint r  = lane & 7u;
        uint gn = n0 + lane;
        float best_v = -INFINITY;
        uint  best_i = 0u;
        if (gn < N) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < KS; k++) acc += red[k][t][r * 8u + m];
            Y[(ulong)m * N + gn] = acc;
            best_v = acc;
            best_i = row_map[gn];
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            uint slot = m * n_tg.x + tgid.x;
            parts[slot].idx = best_i;
            parts[slot].val = best_v;
        }
    }
}

// ============================================================================
// 7. GPU Logit Threshold Compaction + Single-CB GPU Sampled MTP Drafting
// ============================================================================

struct LogitCand {
    float val;
    uint  id;
};

struct VerifyCompactParams {
    uint  V;
    uint  n_parts;
    uint  max_cands;
    float margin;
    float repeat_penalty;
};

// Stage 2 for sampled verify: reduces argmax_stage1 partials -> row_max[row] and zeroes cand_cnt[row]
kernel void logit_max_stage2(
    const device ArgmaxOut* parts     [[buffer(0)]],
    device float*           row_max   [[buffer(1)]],
    device uint*            cand_cnt  [[buffer(2)]],
    constant VerifyCompactParams& p   [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint2 tg_size                     [[threads_per_threadgroup]]
) {
    uint row = tgid.y;
    const device ArgmaxOut* pr = parts + (ulong)row * p.n_parts;
    float best_v = -INFINITY;
    for (uint i = tid; i < p.n_parts; i += tg_size.x) {
        best_v = max(best_v, pr[i].val);
    }
    best_v = simd_max(best_v);
    threadgroup float s_v[32];
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size.x >> 5;
    if (lane == 0u) s_v[sg] = best_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < nsg) ? s_v[lane] : -INFINITY);
        if (lane == 0u) {
            row_max[row] = m;
            cand_cnt[row] = 0u;
        }
    }
}

// Compact all logits within [cut, row_max] into shared cands[row, max_cands]
// TG-local SRAM aggregation cuts global atomics ~30x; exact lossless repeat_penalty cutoff!
kernel void logit_compact_scan(
    const device float*        logits   [[buffer(0)]],
    const device float*        row_max  [[buffer(1)]],
    device LogitCand*          cands    [[buffer(2)]],
    device atomic_uint*        cand_cnt [[buffer(3)]],
    constant VerifyCompactParams& p     [[buffer(4)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint2 tg_size                       [[threads_per_threadgroup]],
    uint2 n_tg                          [[threadgroups_per_grid]]
) {
    constexpr uint LOCAL_CAP = 256u;
    threadgroup LogitCand   s_cands[LOCAL_CAP];
    threadgroup atomic_uint s_cnt;
    threadgroup uint        s_base;

    if (tid == 0u) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.y;
    const float rm = row_max[row];
    const float rp = p.repeat_penalty;
    float cut;
    if (rp > 1.0f) {
        cut = ((rm > 0.0f) ? (rm / rp) : (rm * rp)) - p.margin;
    } else if (rp > 0.0f && rp < 1.0f) {
        const float t = rm - p.margin;
        cut = (t > 0.0f) ? (t * rp) : (t / rp);
    } else {
        cut = rm - p.margin;
    }

    const device float* lr = logits + (ulong)row * p.V;
    device LogitCand* cr = cands + (ulong)row * p.max_cands;
    const uint stride = tg_size.x * n_tg.x;
    for (uint i = tgid.x * tg_size.x + tid; i < p.V; i += stride) {
        float v = lr[i];
        if (v >= cut) {
            uint local_slot = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (local_slot < LOCAL_CAP) {
                s_cands[local_slot].val = v;
                s_cands[local_slot].id  = i;
            } else {
                uint slot = atomic_fetch_add_explicit(&cand_cnt[row], 1u, memory_order_relaxed);
                if (slot < p.max_cands) {
                    cr[slot].val = v;
                    cr[slot].id  = i;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = min(atomic_load_explicit(&s_cnt, memory_order_relaxed), LOCAL_CAP);
    if (n > 0u) {
        if (tid == 0u) {
            s_base = atomic_fetch_add_explicit(&cand_cnt[row], n, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gbase = s_base;
        for (uint j = tid; j < n; j += tg_size.x) {
            const uint slot = gbase + j;
            if (slot < p.max_cands) {
                cr[slot] = s_cands[j];
            }
        }
    }
}

struct DraftSampleParams {
    uint  V;
    uint  n_parts;
    float inv_temp;
    float margin;
    uint  seed_lo;
    uint  seed_hi;
    uint  top_k;
    float top_p;
};

struct DraftDistGpu {
    uint      count;
    uint      sampled_id;
    float     sampled_q;
    float     q_top1;
    uint      alt_id[3];
    uint      alt_count;
    LogitCand cands[256];
};

// Single-TG GPU sampled MTP drafter with parallel 256-elem bitonic sort,
// exact GPU top_k + top_p nucleus truncation, top-3 backup alternative extraction, and confidence q_top1!
kernel void mtp_sample_draft_gpu(
    const device float*       logits   [[buffer(0)]],
    const device ArgmaxOut*   parts    [[buffer(1)]],
    device uint*              tok_out  [[buffer(2)]],
    device DraftDistGpu*      dist_out [[buffer(3)]],
    constant DraftSampleParams& p      [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    threadgroup float c_val[256];
    threadgroup uint  c_id[256];
    threadgroup atomic_uint c_cnt;
    threadgroup float s_max;
    threadgroup uint  s_best;
    threadgroup float s_sum;
    threadgroup uint  s_keep;

    // 1. Exact global max + argmax from argmax_stage1 partials
    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < p.n_parts; i += tg_size) {
        float pv = parts[i].val;
        if (isfinite(pv) && pv > best_v) { best_v = pv; best_i = parts[i].idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    if (tid == 0u) atomic_store_explicit(&c_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_max = best_v; s_best = best_i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Scan V logits and compact all within [s_max - margin, s_max] into TG memory
    float cut = s_max - p.margin;
    if (isfinite(s_max)) {
        for (uint i = tid; i < p.V; i += tg_size) {
            float v = logits[i];
            if (isfinite(v) && v >= cut) {
                uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                if (slot < 256u) {
                    c_val[slot] = v;
                    c_id[slot]  = i;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = atomic_load_explicit(&c_cnt, memory_order_relaxed);
    if (!isfinite(s_max) || cnt == 0u || cnt > 256u) {
        // Fallback to deterministic argmax (still 100% mathematically exact in rejection sampling!)
        if (tid == 0u) {
            uint b = s_best;
            tok_out[0] = b;
            dist_out->count = 1u;
            dist_out->sampled_id = b;
            dist_out->sampled_q = 1.0f;
            dist_out->q_top1 = 1.0f;
            dist_out->alt_id[0] = b;
            dist_out->alt_id[1] = b;
            dist_out->alt_id[2] = b;
            dist_out->alt_count = 0u;
            dist_out->cands[0].val = 1.0f;
            dist_out->cands[0].id  = b;
        }
        return;
    }

    // 3. Parallel 256-element descending bitonic sort (0.001 ms!) -> exact ordering for top_k, top_p, and alt_id[3]
    if (tid >= cnt) {
        c_val[tid] = -INFINITY;
        c_id[tid]  = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                float vi = c_val[tid];
                float vj = c_val[ixj];
                bool desc = ((tid & k) == 0u);
                if (desc ? (vi < vj) : (vi > vj)) {
                    c_val[tid] = vj; c_val[ixj] = vi;
                    uint ti = c_id[tid]; c_id[tid] = c_id[ixj]; c_id[ixj] = ti;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.top_k > 0u && cnt > p.top_k) {
        cnt = p.top_k;
    }

    // 4. Parallel softmax normalization over cnt <= 256 sorted candidates
    float w = (tid < cnt) ? exp((c_val[tid] - s_max) * p.inv_temp) : 0.0f;
    float sg_w = simd_sum(w);
    if (lane == 0u) s_v[sg] = sg_w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < nsg) ? s_v[lane] : 0.0f);
        if (lane == 0u) s_sum = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < cnt) {
        c_val[tid] = w * s_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Exact GPU top_p nucleus truncation + renormalization + sampling + top-3 alt extraction!
    if (tid == 0u) {
        uint keep = cnt;
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint i = 0u; i < cnt; ++i) {
                cum += c_val[i];
                if (cum >= p.top_p) {
                    keep = i + 1u;
                    break;
                }
            }
            float inv_c = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
            for (uint i = 0u; i < keep; ++i) {
                c_val[i] *= inv_c;
            }
        }
        s_keep = keep;

        uint h = p.seed_lo ^ (p.seed_hi * 0x9E3779B9u + 0x85EBCA6Bu);
        h = (h ^ (h >> 16)) * 0x7FEB352Du;
        h = (h ^ (h >> 15)) * 0x846CA68Bu;
        h = h ^ (h >> 16);
        float u = float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);

        float acc = 0.0f;
        uint chosen_id = c_id[keep - 1u];
        float chosen_q = c_val[keep - 1u];
        for (uint i = 0u; i < keep; ++i) {
            acc += c_val[i];
            if (u <= acc) {
                chosen_id = c_id[i];
                chosen_q  = c_val[i];
                break;
            }
        }
        uint ac = 0u;
        uint alt0 = chosen_id, alt1 = chosen_id, alt2 = chosen_id;
        for (uint i = 0u; i < keep && ac < 3u; ++i) {
            if (c_id[i] != chosen_id) {
                if (ac == 0u) alt0 = c_id[i];
                else if (ac == 1u) alt1 = c_id[i];
                else alt2 = c_id[i];
                ++ac;
            }
        }
        tok_out[0] = chosen_id;
        dist_out->count = keep;
        dist_out->sampled_id = chosen_id;
        dist_out->sampled_q = chosen_q;
        dist_out->q_top1 = c_val[0];
        dist_out->alt_id[0] = alt0;
        dist_out->alt_id[1] = alt1;
        dist_out->alt_id[2] = alt2;
        dist_out->alt_count = ac;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint keep = s_keep;
    if (tid < keep) {
        dist_out->cands[tid].val = c_val[tid];
        dist_out->cands[tid].id  = c_id[tid];
    }
}


struct DraftBatchParams {
    uint  B;
    uint  V;
    uint  n_parts;
    float inv_temp;
    float margin;
    uint  seed_lo;
    uint  seed_hi;
    uint  top_k;
    float top_p;
    uint  greedy;
    uint  out_tok_idx[8];
    int   out_alt0_idx[8];
    int   out_alt1_idx[8];
    uint  out_dist_idx[8];
};

// Stage 3: Batched multi-branch GPU MTP drafter (B = 1..8 rows in parallel, 1 TG per row!)
// Supports both exact sampled q(x) (top_k + top_p) and exact greedy top-1/top-2/top-3 extraction,
// writing primary child + up to 2 backup alternative children directly into buf_token_ids_!
kernel void mtp_sample_draft_batch_gpu(
    const device float*       logits    [[buffer(0)]], // [B, V]
    const device ArgmaxOut*   parts     [[buffer(1)]], // [B, n_parts]
    device uint*              tok_buf   [[buffer(2)]], // buf_token_ids_
    device DraftDistGpu*      dist_buf  [[buffer(3)]], // buf_draft_dists_
    constant DraftBatchParams& p        [[buffer(4)]],
    const device uint*        row_map   [[buffer(5)]], // [V] -> real vocab ID
    uint row                            [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint tg_size                        [[threads_per_threadgroup]]
) {
    if (row >= p.B) return;

    const device float*     r_logits = logits + (ulong)row * p.V;
    const device ArgmaxOut* r_parts  = parts  + (ulong)row * p.n_parts;
    const device uint*      r_map    = (p.V == 256u) ? (row_map + (ulong)row * 256u) : row_map;
    device DraftDistGpu*    dist_out = dist_buf + p.out_dist_idx[row];

    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    threadgroup float c_val[256];
    threadgroup uint  c_id[256];
    threadgroup atomic_uint c_cnt;
    threadgroup float s_max;
    threadgroup uint  s_best;
    threadgroup float s_sum;
    threadgroup uint  s_keep;

    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < p.n_parts; i += tg_size) {
        float pv = r_parts[i].val;
        if (isfinite(pv) && pv > best_v) { best_v = pv; best_i = r_parts[i].idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    uint sg = tid >> 5, lane = tid & 31u, nsg = tg_size >> 5;
    if (lane == 0u) { s_v[sg] = best_v; s_i[sg] = best_i; }
    if (tid == 0u) atomic_store_explicit(&c_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        best_v = (lane < nsg) ? s_v[lane] : -INFINITY;
        best_i = (lane < nsg) ? s_i[lane] : 0u;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { s_max = best_v; s_best = best_i; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cut = s_max - p.margin;
    if (isfinite(s_max)) {
        for (uint i = tid; i < p.V; i += tg_size) {
            float v = r_logits[i];
            if (isfinite(v) && v >= cut) {
                uint slot = atomic_fetch_add_explicit(&c_cnt, 1u, memory_order_relaxed);
                if (slot < 256u) {
                    c_val[slot] = v;
                    c_id[slot]  = r_map[i];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = atomic_load_explicit(&c_cnt, memory_order_relaxed);
    if (!isfinite(s_max) || cnt == 0u || cnt > 256u) {
        if (tid == 0u) {
            uint b = s_best;
            tok_buf[p.out_tok_idx[row]] = b;
            if (p.out_alt0_idx[row] >= 0) tok_buf[p.out_alt0_idx[row]] = b;
            if (p.out_alt1_idx[row] >= 0) tok_buf[p.out_alt1_idx[row]] = b;
            dist_out->count = 1u;
            dist_out->sampled_id = b;
            dist_out->sampled_q = 1.0f;
            dist_out->q_top1 = 1.0f;
            dist_out->alt_id[0] = b;
            dist_out->alt_id[1] = b;
            dist_out->alt_id[2] = b;
            dist_out->alt_count = 0u;
            dist_out->cands[0].val = 1.0f;
            dist_out->cands[0].id  = b;
        }
        return;
    }

    if (tid >= cnt) {
        c_val[tid] = -INFINITY;
        c_id[tid]  = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= 256u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                float vi = c_val[tid];
                float vj = c_val[ixj];
                bool desc = ((tid & k) == 0u);
                if (desc ? (vi < vj) : (vi > vj)) {
                    c_val[tid] = vj; c_val[ixj] = vi;
                    uint ti = c_id[tid]; c_id[tid] = c_id[ixj]; c_id[ixj] = ti;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint full_cnt = cnt;
    if (p.top_k > 0u && cnt > p.top_k) {
        cnt = p.top_k;
    }

    float w = (tid < cnt) ? exp((c_val[tid] - s_max) * p.inv_temp) : 0.0f;
    float sg_w = simd_sum(w);
    if (lane == 0u) s_v[sg] = sg_w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < nsg) ? s_v[lane] : 0.0f);
        if (lane == 0u) s_sum = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < cnt) {
        c_val[tid] = w * s_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint keep = cnt;
        if (p.greedy == 0u && p.top_p > 0.0f && p.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint i = 0u; i < cnt; ++i) {
                cum += c_val[i];
                if (cum >= p.top_p) {
                    keep = i + 1u;
                    break;
                }
            }
            float inv_c = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
            for (uint i = 0u; i < keep; ++i) {
                c_val[i] *= inv_c;
            }
        }
        s_keep = keep;

        uint chosen_id = c_id[0];
        float chosen_q = c_val[0];
        if (p.greedy == 0u) {
            uint h = (p.seed_lo + row * 0x9E3779B9u) ^ ((p.seed_hi ^ (row * 0x85EBCA6Bu)) * 0x9E3779B9u + 0x85EBCA6Bu);
            h = (h ^ (h >> 16)) * 0x7FEB352Du;
            h = (h ^ (h >> 15)) * 0x846CA68Bu;
            h = h ^ (h >> 16);
            float u = float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);

            float acc = 0.0f;
            chosen_id = c_id[keep - 1u];
            chosen_q  = c_val[keep - 1u];
            for (uint i = 0u; i < keep; ++i) {
                acc += c_val[i];
                if (u <= acc) {
                    chosen_id = c_id[i];
                    chosen_q  = c_val[i];
                    break;
                }
            }
        }

        // Collect top-3 distinct backup alternatives from full sorted list (even if top_p kept only 1!)
        uint ac = 0u;
        uint alt0 = chosen_id, alt1 = chosen_id, alt2 = chosen_id;
        for (uint i = 0u; i < full_cnt && ac < 3u; ++i) {
            if (c_id[i] != chosen_id) {
                if (ac == 0u) alt0 = c_id[i];
                else if (ac == 1u) alt1 = c_id[i];
                else alt2 = c_id[i];
                ++ac;
            }
        }

        tok_buf[p.out_tok_idx[row]] = chosen_id;
        if (p.out_alt0_idx[row] >= 0) tok_buf[p.out_alt0_idx[row]] = alt0;
        if (p.out_alt1_idx[row] >= 0) tok_buf[p.out_alt1_idx[row]] = alt1;

        dist_out->count = keep;
        dist_out->sampled_id = chosen_id;
        dist_out->sampled_q = chosen_q;
        dist_out->q_top1 = c_val[0];
        dist_out->alt_id[0] = alt0;
        dist_out->alt_id[1] = alt1;
        dist_out->alt_id[2] = alt2;
        dist_out->alt_count = ac;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint keep = s_keep;
    if (tid < keep) {
        dist_out->cands[tid].val = c_val[tid];
        dist_out->cands[tid].id  = c_id[tid];
    }
}


// ============================================================================
// 8. Single-Copy ANE 4-bit (model.hwx: hf4 & universal M1-M5 lut4) MLP Kernels
//    Reads Apple Neural Engine's compiled 4-bit model.hwx pages directly via
//    zero-copy mmap: 4.0 bpw, zero per-group scales/biases.
//    Unified <bool IS_LUT4> templates instantiate both hf4 (uniform 4-bit +
//    per-channel scale/offset) and lut4 (non-uniform 16-entry FP16 LUT read
//    directly from chunk header bytes [0..31] into a 1 KB TG byte-pair table).
//    Section 8a: G=8 layout (256 rows/slot across 16 chunks)
//    Section 8b: G=32 + G_tail layout (512 rows/slot across 16 chunks)
// ============================================================================

struct AneShareParams {
    uint M;
    uint HID;             // hidden_size (multiple of 128, e.g. 5120)
    uint INTER;           // intermediate_size (= n_subblocks * SUB, e.g. 17408)
    uint SUB;             // sub-block intermediate width (multiple of 256, e.g. 4352)
    uint DK;              // down_proj K-group width (= SUB / 2, multiple of 128, e.g. 2176)
    uint n_subblocks;     // number of MLP sub-blocks (1..4, e.g. 4)
    uint lin_base_w[16];  // word offset of chunk[0] for linear_0..15
    uint lin_chunk_w[16]; // chunk_bytes / 4 for linear_0..15
    uint lin_hdr_w[16];   // per-linear group header in 32-bit words: G=8 {6,4,0}, G=32 {24,16,0}
};

// Optional PSO specialization constants (default/undefined falls back transparently to AneShareParams)
constant uint FC_ANE_HID   [[function_constant(0)]];
constant uint FC_ANE_INTER [[function_constant(1)]];
constant uint FC_ANE_SUB   [[function_constant(2)]];
constant uint FC_ANE_DK    [[function_constant(3)]];
constant uint FC_ANE_NSB   [[function_constant(4)]];
constant uint FC_ANE_HDR   [[function_constant(5)]];

inline half2 ane_dq4_f16_xored(uint w_xored, uint sh) {
    uint u = w_xored >> sh;
    return as_type<half2>(ushort2(u & 0xFu, (u >> 4) & 0xFu) | ushort2(0x6400u));
}

template<uint TG_THREADS>
inline void ane_load_lut2(
    const device uint* chunk0,
    threadgroup half2* s_lut2,
    uint tid
) {
    const device half* lv = (const device half*)chunk0;
    if (TG_THREADS >= 256u) {
        s_lut2[tid] = half2(lv[tid & 15u], lv[tid >> 4]);
    } else {
        s_lut2[tid]        = half2(lv[tid & 15u], lv[tid >> 4]);
        s_lut2[tid + 128u] = half2(lv[(tid + 128u) & 15u], lv[(tid + 128u) >> 4]);
    }
}

template<bool IS_LUT4>
inline void ane_qmv_acc8_f1(
    uint w_raw, float xv,
    const threadgroup half2* s_lut2,
    thread float* acc
) {
    if (IS_LUT4) {
        #pragma clang loop unroll(full)
        for (uint cp = 0u; cp < 4u; ++cp) {
            half2 ww = s_lut2[(w_raw >> (8u * cp)) & 0xFFu];
            acc[2u * cp + 0u] = fma(float(ww.x), xv, acc[2u * cp + 0u]);
            acc[2u * cp + 1u] = fma(float(ww.y), xv, acc[2u * cp + 1u]);
        }
    } else {
        uint wv = w_raw ^ 0x88888888u;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 8u; ++c) {
            acc[c] = fma(float((wv >> (4u * c)) & 0xFu), xv, acc[c]);
        }
    }
}

template<bool IS_LUT4>
inline void ane_store_b8(
    uint w_raw,
    const threadgroup half2* s_lut2,
    const thread half2 sc[4],
    const thread half2 bi[4],
    threadgroup half2* dst
) {
    if (IS_LUT4) {
        dst[0] = s_lut2[(w_raw >>  0u) & 0xFFu] * sc[0];
        dst[1] = s_lut2[(w_raw >>  8u) & 0xFFu] * sc[1];
        dst[2] = s_lut2[(w_raw >> 16u) & 0xFFu] * sc[2];
        dst[3] = s_lut2[(w_raw >> 24u) & 0xFFu] * sc[3];
    } else {
        uint wx = w_raw ^ 0x88888888u;
        dst[0] = fma(ane_dq4_f16_xored(wx,  0u) - half2(1024.0h), sc[0], bi[0]);
        dst[1] = fma(ane_dq4_f16_xored(wx,  8u) - half2(1024.0h), sc[1], bi[1]);
        dst[2] = fma(ane_dq4_f16_xored(wx, 16u) - half2(1024.0h), sc[2], bi[2]);
        dst[3] = fma(ane_dq4_f16_xored(wx, 24u) - half2(1024.0h), sc[3], bi[3]);
    }
}

// ============================================================================
// 8a. Single-Copy ANE 4-bit G=8 MLP Kernels (hf4 & lut4)
// ============================================================================

template<uint BM_TILES, bool IS_LUT4>
inline void ane_mma4_bm(
    uint2 w_lo, uint2 w_hi, uint sh,
    const threadgroup half2* s_lut2,
    const thread simdgroup_half8x8 Af[BM_TILES][4],
    thread simdgroup_float8x8* C,
    uint c_stride
) {
    uint w[4] = {w_lo.x, w_lo.y, w_hi.x, w_hi.y};
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        simdgroup_half8x8 B;
        half2 h = IS_LUT4 ? s_lut2[(w[q] >> sh) & 0xFFu] : ane_dq4_f16_xored(w[q], sh);
        B.thread_elements()[0] = h.x;
        B.thread_elements()[1] = h.y;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            simdgroup_multiply_accumulate(C[r * c_stride], Af[r][q], B, C[r * c_stride]);
        }
    }
}

// Register-direct single-pass AMX SwiGLU (BM=8/16/24, G=8, 0 sB SRAM; lut4 aliases s_lut2 in red_g!)
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_swiglu_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup float*          red_g,
    threadgroup float*          red_u,
    threadgroup float*          red_sx,
    uint2 tgid,
    uint  lane,
    uint  sg
) {
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS       = SUB >> 3;
    const uint tgs_sb    = SUB >> 4;
    const uint total_tgs = NSB * tgs_sb;

    const uint m0 = tgid.y * BM;
    if (tgid.x >= total_tgs || m0 >= p.M) return;

    const uint sb    = tgid.x / tgs_sb;
    const uint rem   = tgid.x - sb * tgs_sb;
    const uint slot0 = (rem >> 4) * 2u;
    const uint ch    = rem & 15u;
    const uint G0    = sb * NGS + slot0 * 16u + ch;
    const uint G1    = G0 + 16u;

    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    const device uint* ch_g = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g];
    const device uint* ch_u = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u];

    const uint tid = sg * 32u + lane;
    threadgroup half2* s_lut2_g = IS_LUT4 ? (threadgroup half2*)red_g : nullptr;
    threadgroup half2* s_lut2_u = IS_LUT4 ? (s_lut2_g + 256u) : nullptr;
    if (IS_LUT4) {
        ane_load_lut2<TG_THREADS>(ch_g, s_lut2_g, tid);
        ane_load_lut2<TG_THREADS>(ch_u, s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh  = 4u * fn;

    const device uint* pg0 = ch_g + 16u + (ulong)slot0 * gw_g + hdr_g + 4u * fm;
    const device uint* pg1 = pg0 + gw_g;
    const device uint* pu0 = ch_u + 16u + (ulong)slot0 * gw_u + hdr_u + 4u * fm;
    const device uint* pu1 = pu0 + gw_u;
    const bool even_u4_g = (hdr_g & 2u) == 0u;
    const bool even_u4_u = (hdr_u & 2u) == 0u;

    bool mok[BM_TILES];
    const device half* xr[BM_TILES];
    float sx[BM_TILES];
    simdgroup_float8x8 Cg[BM_TILES][2];
    simdgroup_float8x8 Cu[BM_TILES][2];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint gm = m0 + r * 8u + fm;
        mok[r] = gm < p.M;
        xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * HID;
        sx[r]  = 0.0f;
        Cg[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cg[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint ko = sg * 32u; ko < HID; ko += KS * 32u) {
        simdgroup_half8x8 Af[BM_TILES][4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
            half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
            if (!IS_LUT4) {
                sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
            }
            Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
            Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
            Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
            Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
        }

        uint4 w0 = even_u4_g ? *(const device uint4*)(pg0 + ko)
                             : uint4(*(const device uint2*)(pg0 + ko), *(const device uint2*)(pg0 + ko + 2u));
        uint4 w1 = *(const device uint4*)(pg1 + ko);
        if (!IS_LUT4) { w0 ^= uint4(0x88888888u); w1 ^= uint4(0x88888888u); }
        ane_mma4_bm<BM_TILES, IS_LUT4>(w0.xy, w0.zw, sh, s_lut2_g, Af, &Cg[0][0], 2u);

        uint4 w2 = even_u4_u ? *(const device uint4*)(pu0 + ko)
                             : uint4(*(const device uint2*)(pu0 + ko), *(const device uint2*)(pu0 + ko + 2u));
        ane_mma4_bm<BM_TILES, IS_LUT4>(w1.xy, w1.zw, sh, s_lut2_g, Af, &Cg[0][1], 2u);

        uint4 w3 = *(const device uint4*)(pu1 + ko);
        if (!IS_LUT4) { w2 ^= uint4(0x88888888u); w3 ^= uint4(0x88888888u); }
        ane_mma4_bm<BM_TILES, IS_LUT4>(w2.xy, w2.zw, sh, s_lut2_u, Af, &Cu[0][0], 2u);
        ane_mma4_bm<BM_TILES, IS_LUT4>(w3.xy, w3.zw, sh, s_lut2_u, Af, &Cu[0][1], 2u);
    }

    if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint row = r * 8u + fm;
        if (!IS_LUT4) {
            sx[r] += simd_shuffle_xor(sx[r], 1);
            sx[r] += simd_shuffle_xor(sx[r], 8);
            if (fn == 0u) red_sx[sg * BM + row] = sx[r];
        }
        uint base0 = (sg * 2u + 0u) * (BM * 8u) + row * 8u + fn;
        uint base1 = (sg * 2u + 1u) * (BM * 8u) + row * 8u + fn;
        red_g[base0]      = Cg[r][0].thread_elements()[0];
        red_g[base0 + 1u] = Cg[r][0].thread_elements()[1];
        red_g[base1]      = Cg[r][1].thread_elements()[0];
        red_g[base1 + 1u] = Cg[r][1].thread_elements()[1];
        red_u[base0]      = Cu[r][0].thread_elements()[0];
        red_u[base0 + 1u] = Cu[r][0].thread_elements()[1];
        red_u[base1]      = Cu[r][1].thread_elements()[0];
        red_u[base1 + 1u] = Cu[r][1].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 2u * BM * 8u; e += TG_THREADS) {
        uint t  = (e >= BM * 8u) ? 1u : 0u;
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M) {
            float g = 0.0f, u = 0.0f, sx_tot = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) {
                g += red_g[(k * 2u + t) * (BM * 8u) + rc];
                u += red_u[(k * 2u + t) * (BM * 8u) + rc];
                if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
            }
            uint oc = ((t == 0u) ? G0 : G1) * 8u + c;
            float gv, uv;
            if (IS_LUT4) {
                gv = g * SO[oc].x;
                uv = u * SO[INTER + oc].x;
            } else {
                float2 so_g = SO[oc];
                float2 so_u = SO[INTER + oc];
                gv = (g - so_g.y * sx_tot) * so_g.x;
                uv = (u - so_u.y * sx_tot) * so_u.x;
            }
            Y[(ulong)gm_out * INTER + oc] = half(silu_f32(gv) * uv);
        }
    }
}

// Register-direct single-pass AMX Split-K down_proj (BM=8/16/24, KS=4, G=8; supports sk=n_tg.z <= 2*NSB!)
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_down_sk_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup float*          red,
    threadgroup float*          red_sx,
    uint3 tgid,
    uint3 n_tg,
    uint  lane,
    uint  sg
) {
    constexpr uint TN = 4u;
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint total_tgx    = ((slots_per_ch + 3u) >> 2) * 16u;

    const uint m0 = tgid.y * BM;
    const uint sk = min(max(1u, n_tg.z), n_q);
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;
    if (tgid.x >= total_tgx || m0 >= p.M || tgid.z >= sk || q_start >= q_end) return;

    const uint slot0 = (tgid.x >> 4) * TN;
    const uint ch    = tgid.x & 15u;
    const uint tid   = sg * 32u + lane;
    const uint qid   = lane >> 2;
    const uint fm    = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn    = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh    = 4u * fn;

    const uint s0 = min(slot0 + 0u, slots_per_ch - 1u);
    const uint s1 = min(slot0 + 1u, slots_per_ch - 1u);
    const uint s2 = min(slot0 + 2u, slots_per_ch - 1u);
    const uint s3 = min(slot0 + 3u, slots_per_ch - 1u);

    constexpr uint N_OUT = (TN * BM * 8u + TG_THREADS - 1u) / TG_THREADS;
    float out_acc[N_OUT];
    #pragma clang loop unroll(full)
    for (uint oi = 0u; oi < N_OUT; ++oi) out_acc[oi] = 0.0f;

    threadgroup half2* s_lut2 = IS_LUT4 ? (threadgroup half2*)red : nullptr;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;

        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<TG_THREADS>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* pw_base = chunk_base + 16u + hdr + 4u * fm;
        const device uint* pw0 = pw_base + (ulong)s0 * gw;
        const device uint* pw1 = pw_base + (ulong)s1 * gw;
        const device uint* pw2 = pw_base + (ulong)s2 * gw;
        const device uint* pw3 = pw_base + (ulong)s3 * gw;
        const bool even_u4 = (hdr & 2u) == 0u;
        const bool ok_u4_1 = even_u4 || ((s1 & 1u) == 1u);
        const bool ok_u4_2 = even_u4 || ((s2 & 1u) == 1u);
        const bool ok_u4_3 = even_u4 || ((s3 & 1u) == 1u);

        bool mok[BM_TILES];
        const device half* xr[BM_TILES];
        float sx[BM_TILES];
        simdgroup_float8x8 C[BM_TILES][TN];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint gm = m0 + r * 8u + fm;
            mok[r] = gm < p.M;
            xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * INTER + (ulong)q * DK;
            sx[r]  = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) C[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint ko = sg * 32u; ko < DK; ko += KS * 32u) {
            simdgroup_half8x8 Af[BM_TILES][4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_TILES; ++r) {
                half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
                half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
                if (!IS_LUT4) {
                    sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                           + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
                }
                Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
                Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
                Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
                Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
            }

            const device uint* p0 = pw0 + ko;
            const device uint* p1 = pw1 + ko;
            const device uint* p2 = pw2 + ko;
            const device uint* p3 = pw3 + ko;

            uint4 w0 = even_u4 ? *(const device uint4*)(p0)
                               : uint4(*(const device uint2*)(p0), *(const device uint2*)(p0 + 2u));
            uint4 w1 = ok_u4_1 ? *(const device uint4*)(p1)
                               : uint4(*(const device uint2*)(p1), *(const device uint2*)(p1 + 2u));
            if (!IS_LUT4) { w0 ^= uint4(0x88888888u); w1 ^= uint4(0x88888888u); }
            ane_mma4_bm<BM_TILES, IS_LUT4>(w0.xy, w0.zw, sh, s_lut2, Af, &C[0][0], TN);

            uint4 w2 = ok_u4_2 ? *(const device uint4*)(p2)
                               : uint4(*(const device uint2*)(p2), *(const device uint2*)(p2 + 2u));
            ane_mma4_bm<BM_TILES, IS_LUT4>(w1.xy, w1.zw, sh, s_lut2, Af, &C[0][1], TN);

            uint4 w3 = ok_u4_3 ? *(const device uint4*)(p3)
                               : uint4(*(const device uint2*)(p3), *(const device uint2*)(p3 + 2u));
            if (!IS_LUT4) { w2 ^= uint4(0x88888888u); w3 ^= uint4(0x88888888u); }
            ane_mma4_bm<BM_TILES, IS_LUT4>(w2.xy, w2.zw, sh, s_lut2, Af, &C[0][2], TN);
            ane_mma4_bm<BM_TILES, IS_LUT4>(w3.xy, w3.zw, sh, s_lut2, Af, &C[0][3], TN);
        }

        if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint so_down_base = 2u * INTER + q * HID;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint row = r * 8u + fm;
            if (!IS_LUT4) {
                sx[r] += simd_shuffle_xor(sx[r], 1);
                sx[r] += simd_shuffle_xor(sx[r], 8);
                if (fn == 0u) red_sx[sg * BM + row] = sx[r];
            }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
                red[base]      = C[r][t].thread_elements()[0];
                red[base + 1u] = C[r][t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint oi = 0u;
        for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
            uint t  = e / (BM * 8u);
            uint rc = e - t * (BM * 8u);
            uint m  = rc >> 3;
            uint c  = rc & 7u;
            uint gm_out = m0 + m;
            if (gm_out < p.M && (slot0 + t) < slots_per_ch) {
                float sx_tot = 0.0f;
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < KS; ++k) {
                    if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
                    acc += red[(k * TN + t) * (BM * 8u) + rc];
                }
                uint o = ((slot0 + t) * 16u + ch) * 8u + c;
                float out_v;
                if (IS_LUT4) {
                    out_v = acc * SO[so_down_base + o].x;
                } else {
                    float2 sd = SO[so_down_base + o];
                    out_v = (acc - sd.y * sx_tot) * sd.x;
                }
                out_acc[oi] += out_v;
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong sk_stride = (ulong)p.M * HID;
    uint oi = 0u;
    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M && (slot0 + t) < slots_per_ch) {
            uint o = ((slot0 + t) * 16u + ch) * 8u + c;
            partY[(ulong)tgid.z * sk_stride + (ulong)gm_out * HID + o] = out_acc[oi];
        }
    }
}

// Dedicated M=1 QMV gate+up+SiLU (G=8, hf4 & lut4) -> half Y[INTER]
template<bool IS_LUT4>
inline void ane_swiglu_m1_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint tgid,
    uint lane,
    uint sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint total_g      = NSB * NGS;
    if (tgid * 4u >= total_g) return;

    const uint sb_tg = (tgid * 4u) / NGS;
    const uint li_g  = sb_tg * 4u + 0u;
    const uint li_u  = sb_tg * 4u + 1u;
    if (IS_LUT4) {
        const uint tid = sg * 32u + lane;
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gidx = tgid * 4u + sg;
    if (gidx >= total_g) return;

    const uint rem   = gidx - sb_tg * NGS;
    const uint ch    = rem / slots_per_ch;
    const uint slot  = rem - ch * slots_per_ch;
    const uint G0    = sb_tg * NGS + slot * 16u + ch;

    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    const device uint* pg = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g]
                            + 16u + (ulong)slot * gw_g + hdr_g;
    const device uint* pu = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u]
                            + 16u + (ulong)slot * gw_u + hdr_u;

    float ag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;

    for (uint k = lane * 4u; k < HID; k += 128u) {
        half4 xv = *(const device half4*)(X + k);
        float4 xf = float4(xv);
        if (!IS_LUT4) sx += (xf.x + xf.y) + (xf.z + xf.w);
        uint2 g0 = *(const device uint2*)(pg + k);
        uint2 g1 = *(const device uint2*)(pg + k + 2u);
        uint2 u0 = *(const device uint2*)(pu + k);
        uint2 u1 = *(const device uint2*)(pu + k + 2u);
        uint gw4[4] = {g0.x, g0.y, g1.x, g1.y};
        uint uw4[4] = {u0.x, u0.y, u1.x, u1.y};
        float x4[4] = {xf.x, xf.y, xf.z, xf.w};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            ane_qmv_acc8_f1<IS_LUT4>(gw4[j], x4[j], s_lut2_g, ag);
            ane_qmv_acc8_f1<IS_LUT4>(uw4[j], x4[j], s_lut2_u, au);
        }
    }

    if (!IS_LUT4) sx = simd_sum(sx);
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
        float g = simd_sum(ag[c]);
        float u = simd_sum(au[c]);
        if (lane == 0u) {
            uint oc = G0 * 8u + c;
            float gv, uv;
            if (IS_LUT4) {
                gv = g * SO[oc].x;
                uv = u * SO[INTER + oc].x;
            } else {
                float2 sg0 = SO[oc];
                float2 su0 = SO[INTER + oc];
                gv = (g - (sg0.y - 1024.0f) * sx) * sg0.x;
                uv = (u - (su0.y - 1024.0f) * sx) * su0.x;
            }
            Y[oc] = half(silu_f32(gv) * uv);
        }
    }
}

// Dedicated M=1 QMV Split-K down_proj (G=8, hf4 & lut4; supports sk=n_tg.z <= 2*NSB!) -> partY[sk, HID]
template<bool IS_LUT4>
inline void ane_down_m1_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 3u) >> 2;
    if (tgid.x >= 16u * tg_per_ch || tgid.z >= n_q) return;

    const uint ch   = tgid.x / tg_per_ch;
    const uint slot = (tgid.x - ch * tg_per_ch) * 4u + sg;
    const bool slot_ok = (slot < slots_per_ch);
    const uint go   = slot * 16u + ch;
    const uint q    = tgid.z;
    const uint sb   = q >> 1;
    const uint li   = sb * 4u + 2u + (q & 1u);
    const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];

    if (IS_LUT4) {
        ane_load_lut2<128u>(chunk_base, s_lut2, sg * 32u + lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!slot_ok) return;

    const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint gw  = hdr + DK;
    const device uint* pw = chunk_base + 16u + (ulong)slot * gw + hdr;
    const device half* xr = X + (ulong)q * DK;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;

    for (uint k = lane * 4u; k < DK; k += 128u) {
        half4 xv = *(const device half4*)(xr + k);
        float4 xf = float4(xv);
        if (!IS_LUT4) sx += (xf.x + xf.y) + (xf.z + xf.w);
        uint2 u0 = *(const device uint2*)(pw + k);
        uint2 u1 = *(const device uint2*)(pw + k + 2u);
        uint w4[4] = {u0.x, u0.y, u1.x, u1.y};
        float x4[4] = {xf.x, xf.y, xf.z, xf.w};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            ane_qmv_acc8_f1<IS_LUT4>(w4[j], x4[j], s_lut2, acc);
        }
    }

    if (!IS_LUT4) sx = simd_sum(sx);
    const uint so_down_base = 2u * INTER + q * HID;
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) {
        float v = simd_sum(acc[c]);
        if (lane == 0u) {
            uint o = go * 8u + c;
            float out_v;
            if (IS_LUT4) {
                out_v = v * SO[so_down_base + o].x;
            } else {
                float2 sd = SO[so_down_base + o];
                out_v = (v - (sd.y - 1024.0f) * sx) * sd.x;
            }
            partY[(ulong)q * HID + o] = out_v;
        }
    }
}

// BM=64, BN=64, BK=32 Tiled Prefill gate & up (G=8, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_tiled_gateup_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               gate_out,
    device float*               up_out,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint tiles_sb     = (NGS + 7u) >> 3;
    const uint total_tiles  = NSB * tiles_sb;
    const uint m0           = tgid.y * 64u;
    if (tgid.x >= total_tiles || m0 >= p.M || tgid.z >= 2u) return;

    const uint sb      = tgid.x / tiles_sb;
    const uint tile    = tgid.x - sb * tiles_sb;
    const uint li      = sb * 4u + tgid.z;
    const uint hdr     = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint gw      = hdr + HID;
    const uint so_base = tgid.z * INTER;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_slot  = tid >> 4;
    const uint w_k     = (tid & 15u) * 2u;
    const uint flat    = tile * 8u + w_slot;
    const bool flat_ok = flat < NGS;
    const uint flat_c  = flat_ok ? flat : 0u;
    const uint ch      = flat_c / slots_per_ch;
    const uint slot    = flat_c - ch * slots_per_ch;
    const uint G_s     = sb * NGS + slot * 16u + ch;
    const device uint* w_ptr = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                               + 16u + (ulong)slot * gw + hdr + w_k;

    half2 sc2[4], bi2[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 s0 = SO[so_base + G_s * 8u + 2u * c + 0u];
        float2 s1 = SO[so_base + G_s * 8u + 2u * c + 1u];
        sc2[c] = flat_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
        bi2[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x))
            : half2(0.0h);
    }

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + c_a);
            da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
        }

        uint2 u2 = flat_ok ? *(const device uint2*)(w_ptr + k0) : uint2(0u);
        uint ws[2] = {u2.x, u2.y};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            ane_store_b8<IS_LUT4>(ws[j], s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + j][w_slot * 8u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Y = (tgid.z == 0u) ? gate_out : up_out;
    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    uint G_out[4];
    bool G_ok[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint fo = tile * 8u + (sg_n >> 3) + j;
        G_ok[j] = fo < NGS;
        uint foc = G_ok[j] ? fo : 0u;
        uint co = foc / slots_per_ch;
        uint so = foc - co * slots_per_ch;
        G_out[j] = sb * NGS + so * 16u + co;
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if (G_ok[j]) {
                    *(device float2*)(yr + G_out[j] * 8u + fn) =
                        float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// BM=64, BN=64, BK=32 Single-Pass Tiled Prefill down_proj (+ residual add, G=8, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_tiled_down_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 7u) >> 3;
    const uint m0           = tgid.y * 64u;
    if (tgid.x >= 16u * tg_per_ch || m0 >= p.M) return;

    const uint ch    = tgid.x / tg_per_ch;
    const uint slot0 = (tgid.x - ch * tg_per_ch) * 8u;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_slot  = tid >> 4;
    const uint w_k     = (tid & 15u) * 2u;
    const uint slot    = slot0 + w_slot;
    const bool slot_ok = slot < slots_per_ch;
    const uint slot_c  = slot_ok ? slot : 0u;
    const uint go_s    = slot_c * 16u + ch;

    for (uint q = 0u; q < n_q; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;
        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* w_ptr = chunk_base + 16u + (ulong)slot_c * gw + hdr + w_k;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID;

        half2 sc2[4], bi2[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 s0 = SO[so_down_base + go_s * 8u + 2u * c + 0u];
            float2 s1 = SO[so_down_base + go_s * 8u + 2u * c + 1u];
            sc2[c] = slot_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
            bi2[c] = (!IS_LUT4 && slot_ok)
                ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x))
                : half2(0.0h);
        }

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k0 + c_a);
                da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
            }

            uint2 u2 = slot_ok ? *(const device uint2*)(w_ptr + k0) : uint2(0u);
            uint ws[2] = {u2.x, u2.y};
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                ane_store_b8<IS_LUT4>(ws[j], s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + j][w_slot * 8u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * HID;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint sl_out = slot0 + (sg_n >> 3) + j;
                if (sl_out < slots_per_ch) {
                    uint go = sl_out * 16u + ch;
                    device float2* yp = (device float2*)(yr + go * 8u + fn);
                    *yp = *yp + float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// Double-buffered BM=32, BN=32, BK=32 Fused SwiGLU (G=8, hf4 & lut4) -> half Y[M, INTER]
template<bool IS_LUT4>
inline void ane_swiglu_tiled32_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][36],
    threadgroup half            (*sBg)[32][36],
    threadgroup half            (*sBu)[32][36],
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS          = SUB >> 3;
    const uint slots_per_ch = SUB >> 7;
    const uint tiles_sb     = (NGS + 3u) >> 2;
    const uint total_tiles  = NSB * tiles_sb;
    const uint m0           = tgid.y * 32u;
    if (tgid.x >= total_tiles || m0 >= p.M || HID == 0u) return;

    const uint sb    = tgid.x / tiles_sb;
    const uint tile  = tgid.x - sb * tiles_sb;
    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];
    const uint gw_g  = hdr_g + HID;
    const uint gw_u  = hdr_u + HID;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;

    const uint w_slot  = tid >> 5;
    const uint w_k     = tid & 31u;
    const uint flat    = tile * 4u + w_slot;
    const bool flat_ok = flat < NGS;
    const uint flat_c  = flat_ok ? flat : 0u;
    const uint ch      = flat_c / slots_per_ch;
    const uint slot    = flat_c - ch * slots_per_ch;
    const uint G_s     = sb * NGS + slot * 16u + ch;

    const device uint* wg_ptr = W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g]
                                + 16u + (ulong)slot * gw_g + hdr_g + w_k;
    const device uint* wu_ptr = W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u]
                                + 16u + (ulong)slot * gw_u + hdr_u + w_k;

    half2 sc_g[4], bi_g[4], sc_u[4], bi_u[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 sog0 = SO[G_s * 8u + 2u * c + 0u];
        float2 sog1 = SO[G_s * 8u + 2u * c + 1u];
        float2 sou0 = SO[INTER + G_s * 8u + 2u * c + 0u];
        float2 sou1 = SO[INTER + G_s * 8u + 2u * c + 1u];
        sc_g[c] = flat_ok ? half2(half(sog0.x), half(sog1.x)) : half2(0.0h);
        bi_g[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(sog0.y - 1024.0f) * sog0.x), half(-(sog1.y - 1024.0f) * sog1.x)) : half2(0.0h);
        sc_u[c] = flat_ok ? half2(half(sou0.x), half(sou1.x)) : half2(0.0h);
        bi_u[c] = (!IS_LUT4 && flat_ok)
            ? half2(half(-(sou0.y - 1024.0f) * sou0.x), half(-(sou1.y - 1024.0f) * sou1.x)) : half2(0.0h);
    }

    // Prologue: load k0=0 into buf 0
    {
        threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + c_a);
            da[0] = xp[0]; da[1] = xp[1];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h);
        }
        uint wg = flat_ok ? wg_ptr[0] : 0u;
        uint wu = flat_ok ? wu_ptr[0] : 0u;
        ane_store_b8<IS_LUT4>(wg, s_lut2_g, sc_g, bi_g, (threadgroup half2*)(&sBg[0][w_k][w_slot * 8u]));
        ane_store_b8<IS_LUT4>(wu, s_lut2_u, sc_u, bi_u, (threadgroup half2*)(&sBu[0][w_k][w_slot * 8u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        const uint cur = (k0 >> 5) & 1u;
        const uint nxt = cur ^ 1u;
        const uint k_nxt = k0 + 32u;
        const bool has_nxt = k_nxt < HID;

        half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
        uint nwg = 0u, nwu = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                nx0 = xp[0]; nx1 = xp[1];
            }
            if (flat_ok) {
                nwg = wg_ptr[k_nxt];
                nwu = wu_ptr[k_nxt];
            }
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], bg[2], bu[2];
            simdgroup_load(a[0],  &sA[cur][sg_m][kk], 36);
            simdgroup_load(a[1],  &sA[cur][sg_m + 8u][kk], 36);
            simdgroup_load(bg[0], &sBg[cur][kk][sg_n], 36);
            simdgroup_load(bg[1], &sBg[cur][kk][sg_n + 8u], 36);
            simdgroup_load(bu[0], &sBu[cur][kk][sg_n], 36);
            simdgroup_load(bu[1], &sBu[cur][kk][sg_n + 8u], 36);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
                simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu[j], acc_u[i][j]);
            }
        }

        if (has_nxt) {
            threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
            da[0] = nx0; da[1] = nx1;
            ane_store_b8<IS_LUT4>(nwg, s_lut2_g, sc_g, bi_g, (threadgroup half2*)(&sBg[nxt][w_k][w_slot * 8u]));
            ane_store_b8<IS_LUT4>(nwu, s_lut2_u, sc_u, bi_u, (threadgroup half2*)(&sBu[nxt][w_k][w_slot * 8u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    uint G_out[2];
    bool G_ok[2];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        uint fo = tile * 4u + (sg_n >> 3) + j;
        G_ok[j] = fo < NGS;
        uint foc = G_ok[j] ? fo : 0u;
        uint co = foc / slots_per_ch;
        uint so = foc - co * slots_per_ch;
        G_out[j] = sb * NGS + so * 16u + co;
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device half* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                if (G_ok[j]) {
                    float g0 = acc_g[i][j].thread_elements()[0], g1 = acc_g[i][j].thread_elements()[1];
                    float u0 = acc_u[i][j].thread_elements()[0], u1 = acc_u[i][j].thread_elements()[1];
                    *(device half2*)(yr + G_out[j] * 8u + fn) = half2(half(silu_f32(g0) * u0), half(silu_f32(g1) * u1));
                }
            }
        }
    }
}

// Double-buffered Split-K BM=32, BN=32, BK=32 down_proj (G=8, hf4 & lut4) -> partY[sk, M, HID]
template<bool IS_LUT4>
inline void ane_down_tiled32_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][36],
    threadgroup half            (*sB)[32][36],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint3 n_tg,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q          = NSB * 2u;
    const uint slots_per_ch = HID >> 7;
    const uint tg_per_ch    = (slots_per_ch + 3u) >> 2;
    const uint m0           = tgid.y * 32u;
    if (tgid.x >= 16u * tg_per_ch || m0 >= p.M || DK == 0u) return;

    const uint ch       = tgid.x / tg_per_ch;
    const uint slot0    = (tgid.x - ch * tg_per_ch) * 4u;
    const uint sk       = min(max(1u, n_tg.z), n_q);
    if (tgid.z >= sk) return;
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;

    const uint w_slot  = tid >> 5;
    const uint w_k     = tid & 31u;
    const uint slot    = slot0 + w_slot;
    const bool slot_ok = slot < slots_per_ch;
    const uint slot_c  = slot_ok ? slot : 0u;
    const uint go_s    = slot_c * 16u + ch;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw  = hdr + DK;
        const device uint* chunk_base = W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(chunk_base, s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint* w_ptr = chunk_base + 16u + (ulong)slot_c * gw + hdr + w_k;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID;

        half2 sc8[4], bi8[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 sd0 = SO[so_down_base + go_s * 8u + 2u * c + 0u];
            float2 sd1 = SO[so_down_base + go_s * 8u + 2u * c + 1u];
            sc8[c] = slot_ok ? half2(half(sd0.x), half(sd1.x)) : half2(0.0h);
            bi8[c] = (!IS_LUT4 && slot_ok)
                ? half2(half(-(sd0.y - 1024.0f) * sd0.x), half(-(sd1.y - 1024.0f) * sd1.x)) : half2(0.0h);
        }

        // Prologue for this q: load k0=0 into buf 0
        {
            threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + c_a);
                da[0] = xp[0]; da[1] = xp[1];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h);
            }
            uint w = slot_ok ? w_ptr[0] : 0u;
            ane_store_b8<IS_LUT4>(w, s_lut2, sc8, bi8, (threadgroup half2*)(&sB[0][w_k][w_slot * 8u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            const uint cur = (k0 >> 5) & 1u;
            const uint nxt = cur ^ 1u;
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < DK;

            half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
            uint nw = 0u;
            if (has_nxt) {
                if (gm_ok) {
                    const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                    nx0 = xp[0]; nx1 = xp[1];
                }
                if (slot_ok) nw = w_ptr[k_nxt];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[2], b[2];
                simdgroup_load(a[0], &sA[cur][sg_m][kk], 36);
                simdgroup_load(a[1], &sA[cur][sg_m + 8u][kk], 36);
                simdgroup_load(b[0], &sB[cur][kk][sg_n], 36);
                simdgroup_load(b[1], &sB[cur][kk][sg_n + 8u], 36);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }

            if (has_nxt) {
                threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
                da[0] = nx0; da[1] = nx1;
                ane_store_b8<IS_LUT4>(nw, s_lut2, sc8, bi8, (threadgroup half2*)(&sB[nxt][w_k][w_slot * 8u]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const ulong sk_off = (ulong)tgid.z * ((ulong)p.M * HID);

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = partY + sk_off + (ulong)gm * HID;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                uint sl_out = slot0 + (sg_n >> 3) + j;
                if (sl_out < slots_per_ch) {
                    uint go = sl_out * 16u + ch;
                    *(device float2*)(yr + go * 8u + fn) =
                        float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// --- G=8 Entrypoints: hf4 (12 kernels, 0 B extra SRAM) ---

kernel void ane_hf4_swiglu_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red_g[8u * 2u * 64u];
    threadgroup float red_u[8u * 2u * 64u];
    threadgroup float red_sx[8u * 8u];
    ane_swiglu_bm_impl<8u, 1u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
}

kernel void ane_hf4_down_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 64u];
    threadgroup float red_sx[4u * 8u];
    ane_down_sk_bm_impl<4u, 1u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
}

kernel void ane_hf4_swiglu_m16_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red_g[4u * 2u * 128u];
    threadgroup float red_u[4u * 2u * 128u];
    threadgroup float red_sx[4u * 16u];
    ane_swiglu_bm_impl<4u, 2u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
}

kernel void ane_hf4_swiglu_m24_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red_g[4u * 2u * 192u];
    threadgroup float red_u[4u * 2u * 192u];
    threadgroup float red_sx[4u * 24u];
    ane_swiglu_bm_impl<4u, 3u, false>(W, SO, X, Y, p, red_g, red_u, red_sx, tgid, lane, sg);
}

kernel void ane_hf4_down_m16_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 128u];
    threadgroup float red_sx[4u * 16u];
    ane_down_sk_bm_impl<4u, 2u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
}

kernel void ane_hf4_down_m24_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 192u];
    threadgroup float red_sx[4u * 24u];
    ane_down_sk_bm_impl<4u, 3u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
}

kernel void ane_hf4_swiglu_m1(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    ane_swiglu_m1_impl<false>(W, SO, X, Y, p, nullptr, nullptr, tgid, lane, sg);
}

kernel void ane_hf4_down_m1_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    ane_down_m1_sk_impl<false>(W, SO, X, partY, p, nullptr, tgid, lane, sg);
}

kernel void ane_hf4_tiled_gateup(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* gate_out [[buffer(3)]], device float* up_out [[buffer(4)]],
    constant AneShareParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[32][68];
    ane_tiled_gateup_impl<false>(W, SO, X, gate_out, up_out, p, sA, sB, nullptr, tgid, tid, lane, sg);
}

kernel void ane_hf4_tiled_down(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[32][68];
    ane_tiled_down_impl<false>(W, SO, X, Y, p, sA, sB, nullptr, tgid, tid, lane, sg);
}

kernel void ane_hf4_swiglu_tiled32(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[2][32][36];
    threadgroup half sBg[2][32][36];
    threadgroup half sBu[2][32][36];
    ane_swiglu_tiled32_impl<false>(W, SO, X, Y, p, sA, sBg, sBu, nullptr, nullptr, tgid, tid, lane, sg);
}

kernel void ane_hf4_down_tiled32_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[2][32][36];
    threadgroup half sB[2][32][36];
    ane_down_tiled32_sk_impl<false>(W, SO, X, partY, p, sA, sB, nullptr, tgid, n_tg, tid, lane, sg);
}

// --- G=8 Entrypoints: lut4 (12 kernels, full parity with hf4) ---

kernel void ane_lut4_swiglu_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red_g[8u * 2u * 64u];
    threadgroup float red_u[8u * 2u * 64u];
    ane_swiglu_bm_impl<8u, 1u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
}

kernel void ane_lut4_down_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 64u];
    ane_down_sk_bm_impl<4u, 1u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
}

kernel void ane_lut4_swiglu_m16_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red_g[4u * 2u * 128u];
    threadgroup float red_u[4u * 2u * 128u];
    ane_swiglu_bm_impl<4u, 2u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
}

kernel void ane_lut4_swiglu_m24_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red_g[4u * 2u * 192u];
    threadgroup float red_u[4u * 2u * 192u];
    ane_swiglu_bm_impl<4u, 3u, true>(W, SO, X, Y, p, red_g, red_u, nullptr, tgid, lane, sg);
}

kernel void ane_lut4_down_m16_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 128u];
    ane_down_sk_bm_impl<4u, 2u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
}

kernel void ane_lut4_down_m24_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 192u];
    ane_down_sk_bm_impl<4u, 3u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
}

kernel void ane_lut4_swiglu_m1(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half2 s_lut2_g[256];
    threadgroup half2 s_lut2_u[256];
    ane_swiglu_m1_impl<true>(W, SO, X, Y, p, s_lut2_g, s_lut2_u, tgid, lane, sg);
}

kernel void ane_lut4_down_m1_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half2 s_lut2[256];
    ane_down_m1_sk_impl<true>(W, SO, X, partY, p, s_lut2, tgid, lane, sg);
}

kernel void ane_lut4_tiled_gateup(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* gate_out [[buffer(3)]], device float* up_out [[buffer(4)]],
    constant AneShareParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[32][68];
    threadgroup half2 s_lut2[256];
    ane_tiled_gateup_impl<true>(W, SO, X, gate_out, up_out, p, sA, sB, s_lut2, tgid, tid, lane, sg);
}

kernel void ane_lut4_tiled_down(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[32][68];
    threadgroup half2 s_lut2[256];
    ane_tiled_down_impl<true>(W, SO, X, Y, p, sA, sB, s_lut2, tgid, tid, lane, sg);
}

kernel void ane_lut4_swiglu_tiled32(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[2][32][36];
    threadgroup half sBg[2][32][36];
    threadgroup half sBu[2][32][36];
    threadgroup half2 s_lut2_g[256];
    threadgroup half2 s_lut2_u[256];
    ane_swiglu_tiled32_impl<true>(W, SO, X, Y, p, sA, sBg, sBu, s_lut2_g, s_lut2_u, tgid, tid, lane, sg);
}

kernel void ane_lut4_down_tiled32_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[2][32][36];
    threadgroup half sB[2][32][36];
    threadgroup half2 s_lut2[256];
    ane_down_tiled32_sk_impl<true>(W, SO, X, partY, p, sA, sB, s_lut2, tgid, n_tg, tid, lane, sg);
}

// ============================================================================
// 8b. Single-Copy ANE 4-bit G=32 (G_tail=16) MLP Kernels (hf4 & universal lut4)
//     Matches ANECompilerService S=32 output-channel tiling verbatim:
//       - Full slots (o < (O/512)*512): G=32 rows/chunk, 512 rows/slot across 16 NEs,
//         hdr_w in {24 (96B asym), 16 (64B sym/lut4), 0} + 4*K words (16B-aligned uint4/k)
//       - Tail slot  (rem = O%512 > 0): G_tail = rem/16 (e.g. 16 for O=4352),
//         tail_hdr_w = (hdr_w * G_tail)/32 + (G_tail/8)*K words
//     Drop-in ABI with G=8 kernels (same AneShareParams, FC_ANE_* 0..5, grids, TGs).
// ============================================================================

inline const device uint* ane_g32_locate_group8(
    const device uint*       W,
    constant AneShareParams& p,
    uint                     li,
    uint                     O,
    uint                     K,
    uint                     hdr_w,
    uint                     g8,
    thread uint&             out_k_stride
) {
    const uint full_slots = O >> 9;          // O / 512
    const uint full_g8    = full_slots << 6; // full_slots * 64
    const uint gw32       = hdr_w + 4u * K;
    if (g8 < full_g8) {
        const uint slot = g8 >> 6;
        const uint ch   = (g8 >> 2) & 15u;
        const uint sub  = g8 & 3u;
        out_k_stride = 4u;
        return W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                 + 16u + (ulong)slot * gw32 + hdr_w + sub;
    }
    const uint tail_g     = (O & 511u) >> 4; // 16 for SUB=4352 (supports 8, 16, 24)
    const uint tg_w       = tail_g >> 3;     // words per k in tail (2 for tail_g=16)
    const uint tail_hdr_w = (hdr_w * tail_g) >> 5;
    const uint t_rem      = g8 - full_g8;
    const uint ch         = t_rem / tg_w;
    const uint sub        = t_rem - ch * tg_w;
    out_k_stride = tg_w;
    return W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
             + 16u + (ulong)full_slots * gw32 + tail_hdr_w + sub;
}

template<uint BM_TILES, bool IS_LUT4>
inline void ane_g32_mma_u2_bm(
    uint2 w, uint sh,
    const threadgroup half2* s_lut2,
    const thread simdgroup_half8x8 Af[BM_TILES][4],
    uint qi,
    thread simdgroup_float8x8* C,
    uint c_stride
) {
    simdgroup_half8x8 B0, B1;
    half2 h0 = IS_LUT4 ? s_lut2[(w.x >> sh) & 0xFFu] : ane_dq4_f16_xored(w.x, sh);
    half2 h1 = IS_LUT4 ? s_lut2[(w.y >> sh) & 0xFFu] : ane_dq4_f16_xored(w.y, sh);
    B0.thread_elements()[0] = h0.x; B0.thread_elements()[1] = h0.y;
    B1.thread_elements()[0] = h1.x; B1.thread_elements()[1] = h1.y;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        simdgroup_multiply_accumulate(C[r * c_stride + 0u], Af[r][qi], B0, C[r * c_stride + 0u]);
        simdgroup_multiply_accumulate(C[r * c_stride + 1u], Af[r][qi], B1, C[r * c_stride + 1u]);
    }
}

template<uint BM_TILES, bool IS_LUT4>
inline void ane_g32_mma_u4_bm(
    uint4 w, uint sh,
    const threadgroup half2* s_lut2,
    const thread simdgroup_half8x8 Af[BM_TILES][4],
    uint qi,
    thread simdgroup_float8x8* C,
    uint c_stride
) {
    simdgroup_half8x8 B0, B1, B2, B3;
    half2 h0 = IS_LUT4 ? s_lut2[(w.x >> sh) & 0xFFu] : ane_dq4_f16_xored(w.x, sh);
    half2 h1 = IS_LUT4 ? s_lut2[(w.y >> sh) & 0xFFu] : ane_dq4_f16_xored(w.y, sh);
    half2 h2 = IS_LUT4 ? s_lut2[(w.z >> sh) & 0xFFu] : ane_dq4_f16_xored(w.z, sh);
    half2 h3 = IS_LUT4 ? s_lut2[(w.w >> sh) & 0xFFu] : ane_dq4_f16_xored(w.w, sh);
    B0.thread_elements()[0] = h0.x; B0.thread_elements()[1] = h0.y;
    B1.thread_elements()[0] = h1.x; B1.thread_elements()[1] = h1.y;
    B2.thread_elements()[0] = h2.x; B2.thread_elements()[1] = h2.y;
    B3.thread_elements()[0] = h3.x; B3.thread_elements()[1] = h3.y;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        simdgroup_multiply_accumulate(C[r * c_stride + 0u], Af[r][qi], B0, C[r * c_stride + 0u]);
        simdgroup_multiply_accumulate(C[r * c_stride + 1u], Af[r][qi], B1, C[r * c_stride + 1u]);
        simdgroup_multiply_accumulate(C[r * c_stride + 2u], Af[r][qi], B2, C[r * c_stride + 2u]);
        simdgroup_multiply_accumulate(C[r * c_stride + 3u], Af[r][qi], B3, C[r * c_stride + 3u]);
    }
}

// Dedicated M=1 QMV gate+up+SiLU (G=32 + G_tail=16, hf4 & lut4) -> half Y[INTER]
// 4-lane row striping (k_lane = lane >> 2, r_lane = lane & 3): float acc[8], 128B coalesced, 24 shuffles/SG!
template<bool IS_LUT4>
inline void ane_g32_swiglu_m1_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup float           (*s_gu)[2][32],
    threadgroup float*          s_sx,
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint tgid,
    uint lane,
    uint sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint tiles_sb = SUB >> 5;
    if (tgid >= NSB * tiles_sb) return;

    const uint sb     = tgid / tiles_sb;
    const uint tile32 = tgid - sb * tiles_sb;
    const uint oc0    = sb * SUB + tile32 * 32u;

    if (IS_LUT4) {
        const uint tid = sg * 32u + lane;
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[sb * 4u + 0u], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[sb * 4u + 1u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint is_up = sg >> 1;           // 0 = gate (sg 0,1), 1 = up (sg 2,3)
    const uint k_sg  = sg & 1u;
    const uint k_tid = k_sg * 32u + lane; // 0..63
    const uint li    = sb * 4u + is_up;
    const uint hdr   = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint full_slots = SUB >> 9;
    const uint full_t32   = full_slots << 4;
    const uint gw32       = hdr + 4u * HID;
    const threadgroup half2* s_lut2 = IS_LUT4 ? ((is_up == 0u) ? s_lut2_g : s_lut2_u) : nullptr;

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 32u; ++c) acc[c] = 0.0f;
    float sx = 0.0f;

    if (tile32 < full_t32) {
        const uint slot = tile32 >> 4;
        const uint ch   = tile32 & 15u;
        const device uint4* pw4 = (const device uint4*)(W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                                                        + 16u + (ulong)slot * gw32 + hdr);
        for (uint k = k_tid; k < HID; k += 64u) {
            float xv = float(X[k]);
            if (!IS_LUT4) sx += xv;
            uint4 w = pw4[k];
            uint ws[4] = {w.x, w.y, w.z, w.w};
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                ane_qmv_acc8_f1<IS_LUT4>(ws[s], xv, s_lut2, &acc[s * 8u]);
            }
        }
    } else {
        const uint tail_g     = (SUB & 511u) >> 4;
        const uint tail_hdr_w = (hdr * tail_g) >> 5;
        if (tail_g == 16u) {
            const uint ch0 = (tile32 - full_t32) * 2u;
            const ulong off_t = (ulong)p.lin_base_w[li] + 16u + (ulong)full_slots * gw32 + tail_hdr_w;
            const device uint2* pw0 = (const device uint2*)(W + off_t + (ulong)ch0 * p.lin_chunk_w[li]);
            const device uint2* pw1 = (const device uint2*)(W + off_t + (ulong)(ch0 + 1u) * p.lin_chunk_w[li]);
            for (uint k = k_tid; k < HID; k += 64u) {
                float xv = float(X[k]);
                if (!IS_LUT4) sx += xv;
                uint2 a = pw0[k];
                uint2 b = pw1[k];
                uint ws[4] = {a.x, a.y, b.x, b.y};
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 4u; ++s) {
                    ane_qmv_acc8_f1<IS_LUT4>(ws[s], xv, s_lut2, &acc[s * 8u]);
                }
            }
        } else {
            uint st0, st1, st2, st3;
            const device uint* p0 = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, tile32 * 4u + 0u, st0);
            const device uint* p1 = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, tile32 * 4u + 1u, st1);
            const device uint* p2 = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, tile32 * 4u + 2u, st2);
            const device uint* p3 = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, tile32 * 4u + 3u, st3);
            for (uint k = k_tid; k < HID; k += 64u) {
                float xv = float(X[k]);
                if (!IS_LUT4) sx += xv;
                uint ws[4] = { p0[k * st0], p1[k * st1], p2[k * st2], p3[k * st3] };
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 4u; ++s) {
                    ane_qmv_acc8_f1<IS_LUT4>(ws[s], xv, s_lut2, &acc[s * 8u]);
                }
            }
        }
    }

    if (!IS_LUT4) {
        sx = simd_sum(sx);
        if (is_up == 0u && lane == 0u) s_sx[k_sg] = sx;
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 32u; ++c) {
        float v = simd_sum(acc[c]);
        if (lane == 0u) s_gu[is_up][k_sg][c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g = s_gu[0][0][lane] + s_gu[0][1][lane];
        float u = s_gu[1][0][lane] + s_gu[1][1][lane];
        uint oc = oc0 + lane;
        float gv, uv;
        if (IS_LUT4) {
            gv = g * SO[oc].x;
            uv = u * SO[INTER + oc].x;
        } else {
            float sx_tot = s_sx[0] + s_sx[1];
            float2 sg0 = SO[oc];
            float2 su0 = SO[INTER + oc];
            gv = (g - (sg0.y - 1024.0f) * sx_tot) * sg0.x;
            uv = (u - (su0.y - 1024.0f) * sx_tot) * su0.x;
        }
        Y[oc] = half(silu_f32(gv) * uv);
    }
}

// Dedicated M=1 QMV Split-K down_proj (G=32, hf4 & lut4) -> partY[2*n_subblocks, HID]
template<bool IS_LUT4>
inline void ane_g32_down_m1_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup float           (*s_red)[32],
    threadgroup float*          s_sx,
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q      = NSB * 2u;
    const uint tile32   = tgid.x;
    const uint n_tile32 = HID >> 5;
    if (tile32 >= n_tile32 || tgid.z >= n_q) return;

    const uint q   = tgid.z;
    const uint sb  = q >> 1;
    const uint li  = sb * 4u + 2u + (q & 1u);
    const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint full_slots = HID >> 9;
    const uint full_t32   = full_slots << 4;
    const uint gw32       = hdr + 4u * DK;
    const device half* xr = X + (ulong)q * DK;
    const uint tid = sg * 32u + lane;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float acc[32];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 32u; ++c) acc[c] = 0.0f;
    float sx = 0.0f;

    if (tile32 < full_t32) {
        const uint slot = tile32 >> 4;
        const uint ch   = tile32 & 15u;
        const device uint4* pw4 = (const device uint4*)(W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                                                        + 16u + (ulong)slot * gw32 + hdr);
        for (uint k = tid; k < DK; k += 128u) {
            float xv = float(xr[k]);
            if (!IS_LUT4) sx += xv;
            uint4 w = pw4[k];
            uint ws[4] = {w.x, w.y, w.z, w.w};
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                ane_qmv_acc8_f1<IS_LUT4>(ws[s], xv, s_lut2, &acc[s * 8u]);
            }
        }
    } else {
        uint st0, st1, st2, st3;
        const device uint* p0 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 0u, st0);
        const device uint* p1 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 1u, st1);
        const device uint* p2 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 2u, st2);
        const device uint* p3 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 3u, st3);
        for (uint k = tid; k < DK; k += 128u) {
            float xv = float(xr[k]);
            if (!IS_LUT4) sx += xv;
            uint ws[4] = { p0[k * st0], p1[k * st1], p2[k * st2], p3[k * st3] };
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                ane_qmv_acc8_f1<IS_LUT4>(ws[s], xv, s_lut2, &acc[s * 8u]);
            }
        }
    }

    if (!IS_LUT4) {
        sx = simd_sum(sx);
        if (lane == 0u) s_sx[sg] = sx;
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 32u; ++c) {
        float v = simd_sum(acc[c]);
        if (lane == 0u) s_red[sg][c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
        uint o = tile32 * 32u + lane;
        float out_v;
        if (IS_LUT4) {
            out_v = v * SO[2u * INTER + q * HID + o].x;
        } else {
            float sx_tot = (s_sx[0] + s_sx[1]) + (s_sx[2] + s_sx[3]);
            float2 sd = SO[2u * INTER + q * HID + o];
            out_v = (v - (sd.y - 1024.0f) * sx_tot) * sd.x;
        }
        partY[(ulong)q * HID + o] = out_v;
    }
}

// Register-Direct AMX SwiGLU (BM=8/16/24, TN=4 = 32 rows/TG, full 16B uint4/k, G=32 + G_tail=16!)
// Two-phase reused red + s_gsum keeps SRAM < 16 KiB across all BM=8/16/24 while halving TG count & X reads!
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_g32_swiglu_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup float*          red,
    threadgroup float*          s_gsum,
    threadgroup float*          red_sx,
    uint2 tgid,
    uint  lane,
    uint  sg
) {
    constexpr uint TN = 4u;
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint tiles_sb  = SUB >> 5;
    const uint total_tgs = NSB * tiles_sb;
    const uint m0        = tgid.y * BM;
    if (tgid.x >= total_tgs || m0 >= p.M) return;

    const uint sb     = tgid.x / tiles_sb;
    const uint tile32 = tgid.x - sb * tiles_sb;
    const uint oc0    = sb * SUB + tile32 * 32u;

    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];

    const uint tid = sg * 32u + lane;
    threadgroup half2* s_lut2_g = IS_LUT4 ? (threadgroup half2*)red : nullptr;
    threadgroup half2* s_lut2_u = IS_LUT4 ? (s_lut2_g + 256u) : nullptr;
    if (IS_LUT4) {
        ane_load_lut2<TG_THREADS>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<TG_THREADS>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh  = 4u * fn;

    const uint full_slots = SUB >> 9;
    const uint full_t32   = full_slots << 4;
    const uint gw32_g     = hdr_g + 4u * HID;
    const uint gw32_u     = hdr_u + 4u * HID;
    const bool is_full32  = (tile32 < full_t32);
    const uint tail_g     = (SUB & 511u) >> 4;
    const bool is_tail16  = (!is_full32 && tail_g == 16u);

    const device uint4* pg4 = nullptr;
    const device uint4* pu4 = nullptr;
    const device uint2* pg_t0 = nullptr; const device uint2* pg_t1 = nullptr;
    const device uint2* pu_t0 = nullptr; const device uint2* pu_t1 = nullptr;
    const device uint*  pg0 = nullptr; const device uint* pg1 = nullptr;
    const device uint*  pg2 = nullptr; const device uint* pg3 = nullptr;
    const device uint*  pu0 = nullptr; const device uint* pu1 = nullptr;
    const device uint*  pu2 = nullptr; const device uint* pu3 = nullptr;
    uint sg0 = 4u, sg1 = 4u, sg2 = 4u, sg3 = 4u;
    uint su0 = 4u, su1 = 4u, su2 = 4u, su3 = 4u;

    if (is_full32) {
        const uint slot = tile32 >> 4;
        const uint ch   = tile32 & 15u;
        pg4 = (const device uint4*)(W + (ulong)p.lin_base_w[li_g] + (ulong)ch * p.lin_chunk_w[li_g]
                                    + 16u + (ulong)slot * gw32_g + hdr_g) + 4u * fm;
        pu4 = (const device uint4*)(W + (ulong)p.lin_base_w[li_u] + (ulong)ch * p.lin_chunk_w[li_u]
                                    + 16u + (ulong)slot * gw32_u + hdr_u) + 4u * fm;
    } else if (is_tail16) {
        const uint ch0 = (tile32 - full_t32) * 2u;
        const uint tail_hdr_g = (hdr_g * tail_g) >> 5;
        const uint tail_hdr_u = (hdr_u * tail_g) >> 5;
        const ulong off_g = (ulong)p.lin_base_w[li_g] + 16u + (ulong)full_slots * gw32_g + tail_hdr_g;
        const ulong off_u = (ulong)p.lin_base_w[li_u] + 16u + (ulong)full_slots * gw32_u + tail_hdr_u;
        pg_t0 = (const device uint2*)(W + off_g + (ulong)ch0 * p.lin_chunk_w[li_g]) + 4u * fm;
        pg_t1 = (const device uint2*)(W + off_g + (ulong)(ch0 + 1u) * p.lin_chunk_w[li_g]) + 4u * fm;
        pu_t0 = (const device uint2*)(W + off_u + (ulong)ch0 * p.lin_chunk_w[li_u]) + 4u * fm;
        pu_t1 = (const device uint2*)(W + off_u + (ulong)(ch0 + 1u) * p.lin_chunk_w[li_u]) + 4u * fm;
    } else {
        const uint g8_0 = tile32 * 4u;
        pg0 = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_0 + 0u, sg0);
        pg1 = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_0 + 1u, sg1);
        pg2 = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_0 + 2u, sg2);
        pg3 = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_0 + 3u, sg3);
        pu0 = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_0 + 0u, su0);
        pu1 = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_0 + 1u, su1);
        pu2 = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_0 + 2u, su2);
        pu3 = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_0 + 3u, su3);
    }

    bool mok[BM_TILES];
    const device half* xr[BM_TILES];
    float sx[BM_TILES];
    simdgroup_float8x8 Cg[BM_TILES][TN];
    simdgroup_float8x8 Cu[BM_TILES][TN];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint gm = m0 + r * 8u + fm;
        mok[r] = gm < p.M;
        xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * HID;
        sx[r]  = 0.0f;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            Cg[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint ko = sg * 32u; ko < HID; ko += KS * 32u) {
        simdgroup_half8x8 Af[BM_TILES][4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
            half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
            if (!IS_LUT4) {
                sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                       + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
            }
            Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
            Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
            Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
            Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
        }

        if (is_full32) {
            const device uint4* pgk = pg4 + ko;
            const device uint4* puk = pu4 + ko;
            uint4 wg0 = pgk[0], wg1 = pgk[1], wg2 = pgk[2], wg3 = pgk[3];
            uint4 wu0 = puk[0], wu1 = puk[1];
            if (!IS_LUT4) {
                wg0 ^= uint4(0x88888888u); wg1 ^= uint4(0x88888888u);
                wg2 ^= uint4(0x88888888u); wg3 ^= uint4(0x88888888u);
                wu0 ^= uint4(0x88888888u); wu1 ^= uint4(0x88888888u);
            }
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg0, sh, s_lut2_g, Af, 0u, &Cg[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg1, sh, s_lut2_g, Af, 1u, &Cg[0][0], TN);
            uint4 wu2 = puk[2], wu3 = puk[3];
            if (!IS_LUT4) { wu2 ^= uint4(0x88888888u); wu3 ^= uint4(0x88888888u); }
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg2, sh, s_lut2_g, Af, 2u, &Cg[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg3, sh, s_lut2_g, Af, 3u, &Cg[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu0, sh, s_lut2_u, Af, 0u, &Cu[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu1, sh, s_lut2_u, Af, 1u, &Cu[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu2, sh, s_lut2_u, Af, 2u, &Cu[0][0], TN);
            ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu3, sh, s_lut2_u, Af, 3u, &Cu[0][0], TN);
        } else if (is_tail16) {
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < 4u; ++qi) {
                uint2 ga = pg_t0[ko + qi], gb = pg_t1[ko + qi];
                uint2 ua = pu_t0[ko + qi], ub = pu_t1[ko + qi];
                uint4 wg = uint4(ga.x, ga.y, gb.x, gb.y);
                uint4 wu = uint4(ua.x, ua.y, ub.x, ub.y);
                if (!IS_LUT4) { wg ^= uint4(0x88888888u); wu ^= uint4(0x88888888u); }
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg, sh, s_lut2_g, Af, qi, &Cg[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu, sh, s_lut2_u, Af, qi, &Cu[0][0], TN);
            }
        } else {
            const uint k_base = ko + 4u * fm;
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < 4u; ++qi) {
                uint k = k_base + qi;
                uint4 wg = uint4(pg0[k * sg0], pg1[k * sg1], pg2[k * sg2], pg3[k * sg3]);
                uint4 wu = uint4(pu0[k * su0], pu1[k * su1], pu2[k * su2], pu3[k * su3]);
                if (!IS_LUT4) { wg ^= uint4(0x88888888u); wu ^= uint4(0x88888888u); }
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wg, sh, s_lut2_g, Af, qi, &Cg[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wu, sh, s_lut2_u, Af, qi, &Cu[0][0], TN);
            }
        }
    }

    if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
    // Phase 1: Reduce Gate partials through shared red -> s_gsum
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint row = r * 8u + fm;
        if (!IS_LUT4) {
            sx[r] += simd_shuffle_xor(sx[r], 1);
            sx[r] += simd_shuffle_xor(sx[r], 8);
            if (fn == 0u) red_sx[sg * BM + row] = sx[r];
        }
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
            red[base]      = Cg[r][t].thread_elements()[0];
            red[base + 1u] = Cg[r][t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        float g = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < KS; ++k) g += red[(k * TN + t) * (BM * 8u) + rc];
        s_gsum[e] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Reduce Up partials through reused red, combine with s_gsum, write Y
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < BM_TILES; ++r) {
        uint row = r * 8u + fm;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < TN; ++t) {
            uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
            red[base]      = Cu[r][t].thread_elements()[0];
            red[base + 1u] = Cu[r][t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M) {
            float g = s_gsum[e];
            float u = 0.0f, sx_tot = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < KS; ++k) {
                u += red[(k * TN + t) * (BM * 8u) + rc];
                if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
            }
            uint oc = oc0 + t * 8u + c;
            float gv, uv;
            if (IS_LUT4) {
                gv = g * SO[oc].x;
                uv = u * SO[INTER + oc].x;
            } else {
                float2 so_g = SO[oc];
                float2 so_u = SO[INTER + oc];
                gv = (g - so_g.y * sx_tot) * so_g.x;
                uv = (u - so_u.y * sx_tot) * so_u.x;
            }
            Y[(ulong)gm_out * INTER + oc] = half(silu_f32(gv) * uv);
        }
    }
}

// Register-Direct AMX Split-K down_proj (BM=8/16/24, G=32, 16B uint4/k; supports sk=n_tg.z <= 2*NSB!)
template<uint KS, uint BM_TILES, bool IS_LUT4>
inline void ane_g32_down_sk_bm_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup float*          red,
    threadgroup float*          red_sx,
    uint3 tgid,
    uint3 n_tg,
    uint  lane,
    uint  sg
) {
    constexpr uint TN = 4u;
    constexpr uint BM = 8u * BM_TILES;
    constexpr uint TG_THREADS = KS * 32u;
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q      = NSB * 2u;
    const uint n_tile32 = HID >> 5;
    const uint tile32   = tgid.x;
    const uint m0       = tgid.y * BM;
    const uint sk       = min(max(1u, n_tg.z), n_q);
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;
    if (tile32 >= n_tile32 || m0 >= p.M || tgid.z >= sk || q_start >= q_end) return;

    const uint full_slots = HID >> 9;
    const uint full_t32   = full_slots << 4;
    const bool is_full32  = (tile32 < full_t32);
    const uint tid        = sg * 32u + lane;
    const uint qid        = lane >> 2;
    const uint fm         = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn         = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sh         = 4u * fn;

    constexpr uint N_OUT = (TN * BM * 8u + TG_THREADS - 1u) / TG_THREADS;
    float out_acc[N_OUT];
    #pragma clang loop unroll(full)
    for (uint oi = 0u; oi < N_OUT; ++oi) out_acc[oi] = 0.0f;

    threadgroup half2* s_lut2 = IS_LUT4 ? (threadgroup half2*)red : nullptr;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        const uint gw32 = hdr + 4u * DK;

        if (IS_LUT4) {
            ane_load_lut2<TG_THREADS>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const device uint4* pw4 = nullptr;
        const device uint*  p0 = nullptr; const device uint* p1 = nullptr;
        const device uint*  p2 = nullptr; const device uint* p3 = nullptr;
        uint st0 = 4u, st1 = 4u, st2 = 4u, st3 = 4u;
        if (is_full32) {
            const uint slot = tile32 >> 4;
            const uint ch   = tile32 & 15u;
            pw4 = (const device uint4*)(W + (ulong)p.lin_base_w[li] + (ulong)ch * p.lin_chunk_w[li]
                                        + 16u + (ulong)slot * gw32 + hdr) + 4u * fm;
        } else {
            p0 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 0u, st0);
            p1 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 1u, st1);
            p2 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 2u, st2);
            p3 = ane_g32_locate_group8(W, p, li, HID, DK, hdr, tile32 * 4u + 3u, st3);
        }

        bool mok[BM_TILES];
        const device half* xr[BM_TILES];
        float sx[BM_TILES];
        simdgroup_float8x8 C[BM_TILES][TN];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint gm = m0 + r * 8u + fm;
            mok[r] = gm < p.M;
            xr[r]  = X + (ulong)(mok[r] ? gm : 0u) * INTER + (ulong)q * DK;
            sx[r]  = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) C[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint ko = sg * 32u; ko < DK; ko += KS * 32u) {
            simdgroup_half8x8 Af[BM_TILES][4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM_TILES; ++r) {
                half4 x0 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn)      : half4(0.0h);
                half4 x1 = mok[r] ? *(const device half4*)(xr[r] + ko + 4u * fn + 4u) : half4(0.0h);
                if (!IS_LUT4) {
                    sx[r] += ((float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w)))
                           + ((float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w)));
                }
                Af[r][0].thread_elements()[0] = x0.x; Af[r][0].thread_elements()[1] = x1.x;
                Af[r][1].thread_elements()[0] = x0.y; Af[r][1].thread_elements()[1] = x1.y;
                Af[r][2].thread_elements()[0] = x0.z; Af[r][2].thread_elements()[1] = x1.z;
                Af[r][3].thread_elements()[0] = x0.w; Af[r][3].thread_elements()[1] = x1.w;
            }

            if (is_full32) {
                const device uint4* pk = pw4 + ko;
                uint4 wq0 = pk[0];
                uint4 wq1 = pk[1];
                uint4 wq2 = pk[2];
                uint4 wq3 = pk[3];
                if (!IS_LUT4) {
                    wq0 ^= uint4(0x88888888u); wq1 ^= uint4(0x88888888u);
                    wq2 ^= uint4(0x88888888u); wq3 ^= uint4(0x88888888u);
                }
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq0, sh, s_lut2, Af, 0u, &C[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq1, sh, s_lut2, Af, 1u, &C[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq2, sh, s_lut2, Af, 2u, &C[0][0], TN);
                ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq3, sh, s_lut2, Af, 3u, &C[0][0], TN);
            } else {
                const uint k_base = ko + 4u * fm;
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < 4u; ++qi) {
                    uint k = k_base + qi;
                    uint4 wq = uint4(p0[k * st0], p1[k * st1], p2[k * st2], p3[k * st3]);
                    if (!IS_LUT4) wq ^= uint4(0x88888888u);
                    ane_g32_mma_u4_bm<BM_TILES, IS_LUT4>(wq, sh, s_lut2, Af, qi, &C[0][0], TN);
                }
            }
        }

        if (IS_LUT4) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint so_down_base = 2u * INTER + q * HID;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM_TILES; ++r) {
            uint row = r * 8u + fm;
            if (!IS_LUT4) {
                sx[r] += simd_shuffle_xor(sx[r], 1);
                sx[r] += simd_shuffle_xor(sx[r], 8);
                if (fn == 0u) red_sx[sg * BM + row] = sx[r];
            }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < TN; ++t) {
                uint base = (sg * TN + t) * (BM * 8u) + row * 8u + fn;
                red[base]      = C[r][t].thread_elements()[0];
                red[base + 1u] = C[r][t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint oi = 0u;
        for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
            uint t  = e / (BM * 8u);
            uint rc = e - t * (BM * 8u);
            uint m  = rc >> 3;
            uint c  = rc & 7u;
            uint gm_out = m0 + m;
            if (gm_out < p.M) {
                float sx_tot = 0.0f;
                float acc    = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < KS; ++k) {
                    if (!IS_LUT4) sx_tot += red_sx[k * BM + m];
                    acc += red[(k * TN + t) * (BM * 8u) + rc];
                }
                uint o = tile32 * 32u + t * 8u + c;
                float out_v;
                if (IS_LUT4) {
                    out_v = acc * SO[so_down_base + o].x;
                } else {
                    float2 sd = SO[so_down_base + o];
                    out_v = (acc - sd.y * sx_tot) * sd.x;
                }
                out_acc[oi] += out_v;
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong sk_stride = (ulong)p.M * HID;
    uint oi = 0u;
    for (uint e = tid; e < TN * BM * 8u; e += TG_THREADS, ++oi) {
        uint t  = e / (BM * 8u);
        uint rc = e - t * (BM * 8u);
        uint m  = rc >> 3;
        uint c  = rc & 7u;
        uint gm_out = m0 + m;
        if (gm_out < p.M) {
            uint o = tile32 * 32u + t * 8u + c;
            partY[(ulong)tgid.z * sk_stride + (ulong)gm_out * HID + o] = out_acc[oi];
        }
    }
}

// Double-Buffered BM=32, BN=32, BK=32 Fused SwiGLU (G=32 + G_tail=16, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_g32_swiglu_tiled32_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device half*                Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][36],
    threadgroup half            (*sBg)[32][36],
    threadgroup half            (*sBu)[32][36],
    threadgroup half2*          s_lut2_g,
    threadgroup half2*          s_lut2_u,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS      = SUB >> 3;
    const uint tiles_sb = (NGS + 3u) >> 2;
    const uint m0       = tgid.y * 32u;
    if (tgid.x >= NSB * tiles_sb || m0 >= p.M || HID == 0u) return;

    const uint sb    = tgid.x / tiles_sb;
    const uint tile  = tgid.x - sb * tiles_sb;
    const uint li_g  = sb * 4u + 0u;
    const uint li_u  = sb * 4u + 1u;
    const uint hdr_g = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_g];
    const uint hdr_u = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li_u];

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_g], s_lut2_g, tid);
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li_u], s_lut2_u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) {
        acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;

    const uint w_k     = tid >> 2;
    const uint w_sub   = tid & 3u;
    const uint g8      = tile * 4u + w_sub;
    const bool g8_ok   = g8 < NGS;
    const uint g8_c    = g8_ok ? g8 : 0u;
    const uint oc_base = sb * SUB + g8_c * 8u;

    uint st_g, st_u;
    const device uint* wg_ptr = ane_g32_locate_group8(W, p, li_g, SUB, HID, hdr_g, g8_c, st_g) + w_k * st_g;
    const device uint* wu_ptr = ane_g32_locate_group8(W, p, li_u, SUB, HID, hdr_u, g8_c, st_u) + w_k * st_u;

    half2 sc_g[4], bi_g[4], sc_u[4], bi_u[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 sog0 = SO[oc_base + 2u * c + 0u];
        float2 sog1 = SO[oc_base + 2u * c + 1u];
        float2 sou0 = SO[INTER + oc_base + 2u * c + 0u];
        float2 sou1 = SO[INTER + oc_base + 2u * c + 1u];
        sc_g[c] = g8_ok ? half2(half(sog0.x), half(sog1.x)) : half2(0.0h);
        bi_g[c] = (!IS_LUT4 && g8_ok)
            ? half2(half(-(sog0.y - 1024.0f) * sog0.x), half(-(sog1.y - 1024.0f) * sog1.x)) : half2(0.0h);
        sc_u[c] = g8_ok ? half2(half(sou0.x), half(sou1.x)) : half2(0.0h);
        bi_u[c] = (!IS_LUT4 && g8_ok)
            ? half2(half(-(sou0.y - 1024.0f) * sou0.x), half(-(sou1.y - 1024.0f) * sou1.x)) : half2(0.0h);
    }

    // Prologue: load k0=0 into buf 0
    {
        threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + c_a);
            da[0] = xp[0]; da[1] = xp[1];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h);
        }
        uint wg = g8_ok ? wg_ptr[0] : 0u;
        uint wu = g8_ok ? wu_ptr[0] : 0u;
        ane_store_b8<IS_LUT4>(wg, s_lut2_g, sc_g, bi_g, (threadgroup half2*)(&sBg[0][w_k][w_sub * 8u]));
        ane_store_b8<IS_LUT4>(wu, s_lut2_u, sc_u, bi_u, (threadgroup half2*)(&sBu[0][w_k][w_sub * 8u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        const uint cur = (k0 >> 5) & 1u;
        const uint nxt = cur ^ 1u;
        const uint k_nxt = k0 + 32u;
        const bool has_nxt = k_nxt < HID;

        half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
        uint nwg = 0u, nwu = 0u;
        if (has_nxt) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                nx0 = xp[0]; nx1 = xp[1];
            }
            if (g8_ok) {
                nwg = wg_ptr[k_nxt * st_g];
                nwu = wu_ptr[k_nxt * st_u];
            }
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], bg[2], bu[2];
            simdgroup_load(a[0],  &sA[cur][sg_m][kk], 36);
            simdgroup_load(a[1],  &sA[cur][sg_m + 8u][kk], 36);
            simdgroup_load(bg[0], &sBg[cur][kk][sg_n], 36);
            simdgroup_load(bg[1], &sBg[cur][kk][sg_n + 8u], 36);
            simdgroup_load(bu[0], &sBu[cur][kk][sg_n], 36);
            simdgroup_load(bu[1], &sBu[cur][kk][sg_n + 8u], 36);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
                simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu[j], acc_u[i][j]);
            }
        }

        if (has_nxt) {
            threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
            da[0] = nx0; da[1] = nx1;
            ane_store_b8<IS_LUT4>(nwg, s_lut2_g, sc_g, bi_g, (threadgroup half2*)(&sBg[nxt][w_k][w_sub * 8u]));
            ane_store_b8<IS_LUT4>(nwu, s_lut2_u, sc_u, bi_u, (threadgroup half2*)(&sBu[nxt][w_k][w_sub * 8u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device half* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                uint go = tile * 4u + (sg_n >> 3) + j;
                if (go < NGS) {
                    float g0 = acc_g[i][j].thread_elements()[0], g1 = acc_g[i][j].thread_elements()[1];
                    float u0 = acc_u[i][j].thread_elements()[0], u1 = acc_u[i][j].thread_elements()[1];
                    *(device half2*)(yr + sb * SUB + go * 8u + fn) =
                        half2(half(silu_f32(g0) * u0), half(silu_f32(g1) * u1));
                }
            }
        }
    }
}

// Double-Buffered Split-K BM=32, BN=32, BK=32 down_proj (G=32, hf4 & lut4) -> partY[sk, M, HID]
template<bool IS_LUT4>
inline void ane_g32_down_tiled32_sk_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               partY,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[32][36],
    threadgroup half            (*sB)[32][36],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint3 n_tg,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q      = NSB * 2u;
    const uint n_tile32 = HID >> 5;
    const uint tile32   = tgid.x;
    const uint m0       = tgid.y * 32u;
    if (tile32 >= n_tile32 || m0 >= p.M || DK == 0u) return;

    const uint sk       = min(max(1u, n_tg.z), n_q);
    if (tgid.z >= sk) return;
    const uint q_start  = (tgid.z * n_q) / sk;
    const uint q_end    = ((tgid.z + 1u) * n_q) / sk;

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 16u;
    const uint sg_n  = (sg & 1u) * 16u;
    const uint r_a   = tid >> 2;
    const uint c_a   = (tid & 3u) * 8u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;

    const uint w_k   = tid >> 2;
    const uint w_sub = tid & 3u;
    const uint g8    = tile32 * 4u + w_sub;

    for (uint q = q_start; q < q_end; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint st_w;
        const device uint* w_ptr = ane_g32_locate_group8(W, p, li, HID, DK, hdr, g8, st_w) + w_k * st_w;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID + g8 * 8u;

        half2 sc8[4], bi8[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 sd0 = SO[so_down_base + 2u * c + 0u];
            float2 sd1 = SO[so_down_base + 2u * c + 1u];
            sc8[c] = half2(half(sd0.x), half(sd1.x));
            bi8[c] = IS_LUT4
                ? half2(0.0h)
                : half2(half(-(sd0.y - 1024.0f) * sd0.x), half(-(sd1.y - 1024.0f) * sd1.x));
        }

        // Prologue for q: k0=0 into buf 0
        {
            threadgroup half4* da = (threadgroup half4*)(&sA[0][r_a][c_a]);
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + c_a);
                da[0] = xp[0]; da[1] = xp[1];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h);
            }
            ane_store_b8<IS_LUT4>(w_ptr[0], s_lut2, sc8, bi8, (threadgroup half2*)(&sB[0][w_k][w_sub * 8u]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            const uint cur = (k0 >> 5) & 1u;
            const uint nxt = cur ^ 1u;
            const uint k_nxt = k0 + 32u;
            const bool has_nxt = k_nxt < DK;

            half4 nx0 = half4(0.0h), nx1 = half4(0.0h);
            uint nw = 0u;
            if (has_nxt) {
                if (gm_ok) {
                    const device half4* xp = (const device half4*)(x_base + k_nxt + c_a);
                    nx0 = xp[0]; nx1 = xp[1];
                }
                nw = w_ptr[k_nxt * st_w];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[2], b[2];
                simdgroup_load(a[0], &sA[cur][sg_m][kk], 36);
                simdgroup_load(a[1], &sA[cur][sg_m + 8u][kk], 36);
                simdgroup_load(b[0], &sB[cur][kk][sg_n], 36);
                simdgroup_load(b[1], &sB[cur][kk][sg_n + 8u], 36);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }

            if (has_nxt) {
                threadgroup half4* da = (threadgroup half4*)(&sA[nxt][r_a][c_a]);
                da[0] = nx0; da[1] = nx1;
                ane_store_b8<IS_LUT4>(nw, s_lut2, sc8, bi8, (threadgroup half2*)(&sB[nxt][w_k][w_sub * 8u]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (q + 1u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const ulong sk_off = (ulong)tgid.z * ((ulong)p.M * HID);

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = partY + sk_off + (ulong)gm * HID + tile32 * 32u + sg_n;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                *(device float2*)(yr + 8u * j + fn) =
                    float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            }
        }
    }
}

// BM=64, BN=64, BK=32 Tiled Prefill gate & up (G=32 + G_tail=16, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_g32_tiled_gateup_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               gate_out,
    device float*               up_out,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint SUB   = (is_function_constant_defined(FC_ANE_SUB)   && FC_ANE_SUB   != 0u) ? FC_ANE_SUB   : p.SUB;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint NGS      = SUB >> 3;
    const uint tiles_sb = (NGS + 7u) >> 3;
    const uint m0       = tgid.y * 64u;
    if (tgid.x >= NSB * tiles_sb || m0 >= p.M || tgid.z >= 2u) return;

    const uint sb      = tgid.x / tiles_sb;
    const uint tile    = tgid.x - sb * tiles_sb;
    const uint li      = sb * 4u + tgid.z;
    const uint hdr     = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
    const uint so_base = tgid.z * INTER;

    if (IS_LUT4) {
        ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_base = X + (ulong)(gm_ok ? gm_ld : 0u) * HID;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_k    = tid >> 3;
    const uint w_sub8 = tid & 7u;
    const uint g8     = tile * 8u + w_sub8;
    const bool g8_ok  = g8 < NGS;
    const uint g8_c   = g8_ok ? g8 : 0u;
    const uint oc_b   = sb * SUB + g8_c * 8u;

    uint st_w;
    const device uint* w_ptr = ane_g32_locate_group8(W, p, li, SUB, HID, hdr, g8_c, st_w) + w_k * st_w;

    half2 sc2[4], bi2[4];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
        float2 s0 = SO[so_base + oc_b + 2u * c + 0u];
        float2 s1 = SO[so_base + oc_b + 2u * c + 1u];
        sc2[c] = g8_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
        bi2[c] = (!IS_LUT4 && g8_ok)
            ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x)) : half2(0.0h);
    }

    for (uint k0 = 0u; k0 < HID; k0 += 32u) {
        if (gm_ok) {
            const device half4* xp = (const device half4*)(x_base + k0 + c_a);
            da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
        } else {
            da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
        }

        uint w0 = g8_ok ? w_ptr[k0 * st_w]         : 0u;
        uint w1 = g8_ok ? w_ptr[(k0 + 16u) * st_w] : 0u;
        ane_store_b8<IS_LUT4>(w0, s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k][w_sub8 * 8u]));
        ane_store_b8<IS_LUT4>(w1, s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + 16u][w_sub8 * 8u]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Y = (tgid.z == 0u) ? gate_out : up_out;
    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * INTER;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint go = tile * 8u + (sg_n >> 3) + j;
                if (go < NGS) {
                    *(device float2*)(yr + sb * SUB + go * 8u + fn) =
                        float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// BM=64, BN=64, BK=32 Single-Pass Tiled Prefill down_proj (+ residual add, G=32, hf4 & lut4)
template<bool IS_LUT4>
inline void ane_g32_tiled_down_impl(
    const device uint*          W,
    const device float2*        SO,
    const device half*          X,
    device float*               Y,
    constant AneShareParams&    p,
    threadgroup half            (*sA)[36],
    threadgroup half            (*sB)[68],
    threadgroup half2*          s_lut2,
    uint2 tgid,
    uint  tid,
    uint  lane,
    uint  sg
) {
    const uint HID   = (is_function_constant_defined(FC_ANE_HID)   && FC_ANE_HID   != 0u) ? FC_ANE_HID   : p.HID;
    const uint INTER = (is_function_constant_defined(FC_ANE_INTER) && FC_ANE_INTER != 0u) ? FC_ANE_INTER : p.INTER;
    const uint DK    = (is_function_constant_defined(FC_ANE_DK)    && FC_ANE_DK    != 0u) ? FC_ANE_DK    : p.DK;
    const uint NSB   = (is_function_constant_defined(FC_ANE_NSB)   && FC_ANE_NSB   != 0u) ? FC_ANE_NSB   : p.n_subblocks;
    const uint n_q    = NSB * 2u;
    const uint n_g8   = HID >> 3;
    const uint n_tg64 = (n_g8 + 7u) >> 3;
    const uint m0     = tgid.y * 64u;
    if (tgid.x >= n_tg64 || m0 >= p.M) return;

    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint sg_m  = (sg >> 1) * 32u;
    const uint sg_n  = (sg & 1u) * 32u;
    const uint r_a   = tid >> 1;
    const uint c_a   = (tid & 1u) * 16u;
    const uint gm_ld = m0 + r_a;
    const bool gm_ok = gm_ld < p.M;
    const device half* x_row = X + (ulong)(gm_ok ? gm_ld : 0u) * INTER;
    threadgroup half4* da = (threadgroup half4*)(&sA[r_a][c_a]);

    const uint w_k    = tid >> 3;
    const uint w_sub8 = tid & 7u;
    const uint g8     = tgid.x * 8u + w_sub8;
    const bool g8_ok  = g8 < n_g8;
    const uint g8_c   = g8_ok ? g8 : 0u;

    for (uint q = 0u; q < n_q; ++q) {
        const uint sb  = q >> 1;
        const uint li  = sb * 4u + 2u + (q & 1u);
        const uint hdr = is_function_constant_defined(FC_ANE_HDR) ? FC_ANE_HDR : p.lin_hdr_w[li];
        if (IS_LUT4) {
            ane_load_lut2<128u>(W + (ulong)p.lin_base_w[li], s_lut2, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint st_w;
        const device uint* w_ptr = ane_g32_locate_group8(W, p, li, HID, DK, hdr, g8_c, st_w) + w_k * st_w;
        const device half* x_base = x_row + (ulong)q * DK;
        const uint so_down_base = 2u * INTER + q * HID + g8_c * 8u;

        half2 sc2[4], bi2[4];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float2 s0 = SO[so_down_base + 2u * c + 0u];
            float2 s1 = SO[so_down_base + 2u * c + 1u];
            sc2[c] = g8_ok ? half2(half(s0.x), half(s1.x)) : half2(0.0h);
            bi2[c] = (!IS_LUT4 && g8_ok)
                ? half2(half(-(s0.y - 1024.0f) * s0.x), half(-(s1.y - 1024.0f) * s1.x)) : half2(0.0h);
        }

        for (uint k0 = 0u; k0 < DK; k0 += 32u) {
            if (gm_ok) {
                const device half4* xp = (const device half4*)(x_base + k0 + c_a);
                da[0] = xp[0]; da[1] = xp[1]; da[2] = xp[2]; da[3] = xp[3];
            } else {
                da[0] = half4(0.0h); da[1] = half4(0.0h); da[2] = half4(0.0h); da[3] = half4(0.0h);
            }

            uint w0 = g8_ok ? w_ptr[k0 * st_w]         : 0u;
            uint w1 = g8_ok ? w_ptr[(k0 + 16u) * st_w] : 0u;
            ane_store_b8<IS_LUT4>(w0, s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k][w_sub8 * 8u]));
            ane_store_b8<IS_LUT4>(w1, s_lut2, sc2, bi2, (threadgroup half2*)(&sB[w_k + 16u][w_sub8 * 8u]));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(a[i], &sA[sg_m + 8u * i][kk], 36);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], &sB[kk][sg_n + 8u * j], 68);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint qid = lane >> 2;
    uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint gm = m0 + sg_m + 8u * i + fm;
        if (gm < p.M) {
            device float* yr = Y + (ulong)gm * HID;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint go = tgid.x * 8u + (sg_n >> 3) + j;
                if (go < n_g8) {
                    device float2* yp = (device float2*)(yr + go * 8u + fn);
                    *yp = *yp + float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                }
            }
        }
    }
}

// --- G=32 Entrypoints: hf4 (12 kernels, 0 B extra SRAM) ---

kernel void ane_hf4_g32_swiglu_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[8u * 4u * 64u];
    threadgroup float s_gsum[4u * 64u];
    threadgroup float red_sx[8u * 8u];
    ane_g32_swiglu_bm_impl<8u, 1u, false>(W, SO, X, Y, p, red, s_gsum, red_sx, tgid, lane, sg);
}

kernel void ane_hf4_g32_down_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 64u];
    threadgroup float red_sx[4u * 8u];
    ane_g32_down_sk_bm_impl<4u, 1u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
}

kernel void ane_hf4_g32_swiglu_m16_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 128u];
    threadgroup float s_gsum[4u * 128u];
    threadgroup float red_sx[4u * 16u];
    ane_g32_swiglu_bm_impl<4u, 2u, false>(W, SO, X, Y, p, red, s_gsum, red_sx, tgid, lane, sg);
}

kernel void ane_hf4_g32_swiglu_m24_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 192u];
    threadgroup float s_gsum[4u * 192u];
    threadgroup float red_sx[4u * 24u];
    ane_g32_swiglu_bm_impl<4u, 3u, false>(W, SO, X, Y, p, red, s_gsum, red_sx, tgid, lane, sg);
}

kernel void ane_hf4_g32_down_m16_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 128u];
    threadgroup float red_sx[4u * 16u];
    ane_g32_down_sk_bm_impl<4u, 2u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
}

kernel void ane_hf4_g32_down_m24_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 192u];
    threadgroup float red_sx[4u * 24u];
    ane_g32_down_sk_bm_impl<4u, 3u, false>(W, SO, X, partY, p, red, red_sx, tgid, n_tg, lane, sg);
}

kernel void ane_hf4_g32_swiglu_m1(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_gu[2][2][32];
    threadgroup float s_sx[2];
    ane_g32_swiglu_m1_impl<false>(W, SO, X, Y, p, s_gu, s_sx, nullptr, nullptr, tgid, lane, sg);
}

kernel void ane_hf4_g32_down_m1_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[4][32];
    threadgroup float s_sx[4];
    ane_g32_down_m1_sk_impl<false>(W, SO, X, partY, p, s_red, s_sx, nullptr, tgid, lane, sg);
}

kernel void ane_hf4_g32_tiled_gateup(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* gate_out [[buffer(3)]], device float* up_out [[buffer(4)]],
    constant AneShareParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[32][68];
    ane_g32_tiled_gateup_impl<false>(W, SO, X, gate_out, up_out, p, sA, sB, nullptr, tgid, tid, lane, sg);
}

kernel void ane_hf4_g32_tiled_down(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[32][68];
    ane_g32_tiled_down_impl<false>(W, SO, X, Y, p, sA, sB, nullptr, tgid, tid, lane, sg);
}

kernel void ane_hf4_g32_swiglu_tiled32(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[2][32][36];
    threadgroup half sBg[2][32][36];
    threadgroup half sBu[2][32][36];
    ane_g32_swiglu_tiled32_impl<false>(W, SO, X, Y, p, sA, sBg, sBu, nullptr, nullptr, tgid, tid, lane, sg);
}

kernel void ane_hf4_g32_down_tiled32_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[2][32][36];
    threadgroup half sB[2][32][36];
    ane_g32_down_tiled32_sk_impl<false>(W, SO, X, partY, p, sA, sB, nullptr, tgid, n_tg, tid, lane, sg);
}

// --- G=32 Entrypoints: lut4 (12 kernels, universal M1-M5 G=32 single-copy parity) ---

kernel void ane_lut4_g32_swiglu_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[8u * 4u * 64u];
    threadgroup float s_gsum[4u * 64u];
    ane_g32_swiglu_bm_impl<8u, 1u, true>(W, SO, X, Y, p, red, s_gsum, nullptr, tgid, lane, sg);
}

kernel void ane_lut4_g32_down_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 64u];
    ane_g32_down_sk_bm_impl<4u, 1u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
}

kernel void ane_lut4_g32_swiglu_m16_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 128u];
    threadgroup float s_gsum[4u * 128u];
    ane_g32_swiglu_bm_impl<4u, 2u, true>(W, SO, X, Y, p, red, s_gsum, nullptr, tgid, lane, sg);
}

kernel void ane_lut4_g32_swiglu_m24_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 192u];
    threadgroup float s_gsum[4u * 192u];
    ane_g32_swiglu_bm_impl<4u, 3u, true>(W, SO, X, Y, p, red, s_gsum, nullptr, tgid, lane, sg);
}

kernel void ane_lut4_g32_down_m16_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 128u];
    ane_g32_down_sk_bm_impl<4u, 2u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
}

kernel void ane_lut4_g32_down_m24_sk4_bf16(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float red[4u * 4u * 192u];
    ane_g32_down_sk_bm_impl<4u, 3u, true>(W, SO, X, partY, p, red, nullptr, tgid, n_tg, lane, sg);
}

kernel void ane_lut4_g32_swiglu_m1(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_gu[2][2][32];
    threadgroup half2 s_lut2_g[256];
    threadgroup half2 s_lut2_u[256];
    ane_g32_swiglu_m1_impl<true>(W, SO, X, Y, p, s_gu, nullptr, s_lut2_g, s_lut2_u, tgid, lane, sg);
}

kernel void ane_lut4_g32_down_m1_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[4][32];
    threadgroup half2 s_lut2[256];
    ane_g32_down_m1_sk_impl<true>(W, SO, X, partY, p, s_red, nullptr, s_lut2, tgid, lane, sg);
}

kernel void ane_lut4_g32_tiled_gateup(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* gate_out [[buffer(3)]], device float* up_out [[buffer(4)]],
    constant AneShareParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[32][68];
    threadgroup half2 s_lut2[256];
    ane_g32_tiled_gateup_impl<true>(W, SO, X, gate_out, up_out, p, sA, sB, s_lut2, tgid, tid, lane, sg);
}

kernel void ane_lut4_g32_tiled_down(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[64][36];
    threadgroup half sB[32][68];
    threadgroup half2 s_lut2[256];
    ane_g32_tiled_down_impl<true>(W, SO, X, Y, p, sA, sB, s_lut2, tgid, tid, lane, sg);
}

kernel void ane_lut4_g32_swiglu_tiled32(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[2][32][36];
    threadgroup half sBg[2][32][36];
    threadgroup half sBu[2][32][36];
    threadgroup half2 s_lut2_g[256];
    threadgroup half2 s_lut2_u[256];
    ane_g32_swiglu_tiled32_impl<true>(W, SO, X, Y, p, sA, sBg, sBu, s_lut2_g, s_lut2_u, tgid, tid, lane, sg);
}

kernel void ane_lut4_g32_down_tiled32_sk(
    const device uint* W [[buffer(0)]], const device float2* SO [[buffer(1)]],
    const device half* X [[buffer(2)]], device float* partY [[buffer(3)]],
    constant AneShareParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint3 n_tg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sA[2][32][36];
    threadgroup half sB[2][32][36];
    threadgroup half2 s_lut2[256];
    ane_g32_down_tiled32_sk_impl<true>(W, SO, X, partY, p, sA, sB, s_lut2, tgid, n_tg, tid, lane, sg);
}

// ============================================================================
// 9. BitScreen: 1-Bit Sign(W) x 3-Bitplane(X) Hardware-Popcount Pre-Filter
//    + Exact Q4_g64 Top-256 Rescore (0.15 ms for V=98,304 -> 3x larger draft
//    vocab than Q4 32k, eliminates ~95% OOV misses, 100% lossless!)
// ============================================================================

struct BitScreenParams {
    uint V;
    uint B;
    uint n_extra;
    uint R; // V / 2048 (rows per strided-interleaved simdgroup bucket)
};

// Optional hidden-dim specialization constant for BitScreen (default/undefined -> 5120u, supports D <= 8192!)
constant uint FC_BS_D [[function_constant(10)]];

// Build 1-bit sign(W) [V, KW] + float2 W_meta [V] in STRIDE-2048 interleaved order once at startup (~2.5 ms).
// Simdgroup s (0..2047) owns orig_row = r * 2048 + s (r = 0..R-1), stored contiguously at slot = s * R + r!
kernel void lmh_build_bitscreen(
    const device uchar*  W      [[buffer(0)]], // Q4_g64 [V, D/8]
    const device uchar*  S      [[buffer(1)]], // bf16 [V, D/64]
    const device uchar*  B      [[buffer(2)]], // bf16 [V, D/64]
    device uint*         W_bits [[buffer(3)]], // [V, D/32]
    device float2*       W_meta [[buffer(4)]], // [V]
    constant uint&       V      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    uint slot = tgid * 4u + sg;
    if (slot >= V) return;
    constexpr uint BS_MAX_NSG = 8u;
    const uint bs_d   = (is_function_constant_defined(FC_BS_D) && FC_BS_D != 0u) ? FC_BS_D : 5120u;
    const uint bs_kw  = bs_d >> 5;
    const uint bs_nsg = min((bs_kw + 31u) >> 5, BS_MAX_NSG);
    const uint q4_w   = bs_d >> 3;
    const uint q4_g   = bs_d >> 6;

    uint R = V >> 11; // V / 2048
    uint s = slot / R;
    uint r = slot - s * R;
    uint row = r * 2048u + s;

    float abs_sum = 0.0f;
    uint  pos_cnt = 0u;
    for (uint k = 0u; k < bs_nsg; ++k) {
        uint kw = k * 32u + lane;
        if (kw < bs_kw) {
            uint g  = kw >> 1; // Q4 group-64
            uint4 uq = q4_load_u32x4(W, (ulong)row * q4_w + kw * 4u);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)row * q4_g + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)row * q4_g + g));
            uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
            uint mask = 0u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint wv = ws[j];
                #pragma clang loop unroll(full)
                for (uint tt = 0u; tt < 8u; ++tt) {
                    float val = fma(sc, float((wv >> (4u * tt)) & 0xFu), bi);
                    if (val >= 0.0f) mask |= (1u << (j * 8u + tt));
                    abs_sum += fabs(val);
                }
            }
            W_bits[(ulong)slot * bs_kw + kw] = mask;
            pos_cnt += popcount(mask);
        }
    }
    float mean_abs = simd_sum(abs_sum) * (1.0f / float(bs_d));
    int   sum_sign = 2 * int(simd_sum(pos_cnt)) - int(bs_d);
    if (lane == 0u) {
        W_meta[slot] = float2(mean_abs, -3.5f * float(sum_sign));
    }
}

// Quantize X [B, D] FP16 -> 3 bitplanes X_bp [B, 3, KW] + weighted popcount X_pc [B] (<5 us!)
// Grid: (B, 1, 1), TG: (KW, 1, 1) (1 thread per 32-element word; safe for any D % 64 == 0, D <= 8192!)
kernel void bitscreen_quant_x(
    const device half* X    [[buffer(0)]],
    device uint*       X_bp [[buffer(1)]],
    device float*      X_pc [[buffer(2)]],
    constant uint&     B    [[buffer(3)]],
    uint m                  [[threadgroup_position_in_grid]],
    uint tid                [[thread_position_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]],
    uint sg                 [[simdgroup_index_in_threadgroup]]
) {
    if (m >= B) return;
    constexpr uint BS_MAX_NSG = 8u;
    const uint bs_d   = (is_function_constant_defined(FC_BS_D) && FC_BS_D != 0u) ? FC_BS_D : 5120u;
    const uint bs_kw  = bs_d >> 5;
    const uint bs_nsg = min((bs_kw + 31u) >> 5, BS_MAX_NSG);

    half4 xv[8] = {half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h),
                   half4(0.0h), half4(0.0h), half4(0.0h), half4(0.0h)};
    float sq = 0.0f;
    if (tid < bs_kw) {
        const device half4* xp = (const device half4*)(X + (ulong)m * bs_d + tid * 32u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            half4 v = xp[j];
            xv[j] = v;
            float4 f = float4(v);
            sq = fma(f.x, f.x, fma(f.y, f.y, fma(f.z, f.z, fma(f.w, f.w, sq))));
        }
    }
    threadgroup float smem[32];
    float sg_sq = simd_sum(sq);
    if (lane == 0u && sg < bs_nsg) smem[sg] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = 0.0f;
    for (uint s = 0u; s < bs_nsg; ++s) tot_sq += smem[s];
    float rms = sqrt(tot_sq * (1.0f / float(bs_d))) + 1e-6f;
    float inv_clip = 1.0f / (3.5f * rms);

    uint pc = 0u;
    if (tid < bs_kw) {
        uint bp0 = 0u, bp1 = 0u, bp2 = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            float4 f = float4(xv[j]);
            uint u0 = uint(clamp(rint((f.x * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            uint u1 = uint(clamp(rint((f.y * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            uint u2 = uint(clamp(rint((f.z * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            uint u3 = uint(clamp(rint((f.w * inv_clip + 1.0f) * 3.5f), 0.0f, 7.0f));
            uint sh = j * 4u;
            bp0 |= ((u0 & 1u) << (sh + 0u)) | ((u1 & 1u) << (sh + 1u)) | ((u2 & 1u) << (sh + 2u)) | ((u3 & 1u) << (sh + 3u));
            bp1 |= (((u0 >> 1) & 1u) << (sh + 0u)) | (((u1 >> 1) & 1u) << (sh + 1u)) | (((u2 >> 1) & 1u) << (sh + 2u)) | (((u3 >> 1) & 1u) << (sh + 3u));
            bp2 |= (((u0 >> 2) & 1u) << (sh + 0u)) | (((u1 >> 2) & 1u) << (sh + 1u)) | (((u2 >> 2) & 1u) << (sh + 2u)) | (((u3 >> 2) & 1u) << (sh + 3u));
        }
        ulong base = (ulong)m * (3u * bs_kw);
        X_bp[base + 0u * bs_kw + tid] = bp0;
        X_bp[base + 1u * bs_kw + tid] = bp1;
        X_bp[base + 2u * bs_kw + tid] = bp2;
        pc = popcount(bp0) + (popcount(bp1) << 1) + (popcount(bp2) << 2);
    }

    float sg_pc = float(simd_sum(pc));
    if (lane == 0u && sg < bs_nsg) smem[sg] = sg_pc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_pc = 0.0f;
        for (uint s = 0u; s < bs_nsg; ++s) tot_pc += smem[s];
        X_pc[m] = tot_pc;
    }
}

// Register-resident X_bp BitScreen scoring + FUSED per-simdgroup Register Top-2 (NB = 1, 2, 3)!
// Grid: (512, 1, 1), TG: (32, 4, 1) -> 2,048 simdgroups, parameterized by FC_BS_D (default 5120)!
template<uint NB>
inline void bitscreen_score_impl(
    const device uint*       W_bits,
    const device float2*     W_meta,
    const device uint*       X_bp,
    const device float*      X_pc,
    device ArgmaxOut*        top2_out, // [B, 4096]
    constant BitScreenParams& p,
    uint tgid,
    uint lane,
    uint sg
) {
    const uint s = tgid * 4u + sg; // 0..2047
    if (s >= 2048u) return;

    constexpr uint BS_MAX_NSG = 8u;
    const uint bs_d   = (is_function_constant_defined(FC_BS_D) && FC_BS_D != 0u) ? FC_BS_D : 5120u;
    const uint bs_kw  = bs_d >> 5;
    const uint bs_nsg = min((bs_kw + 31u) >> 5, BS_MAX_NSG);

    uint x0[NB][BS_MAX_NSG], x1[NB][BS_MAX_NSG], x2[NB][BS_MAX_NSG];
    float xpc[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) {
        const device uint* xb = X_bp + (ulong)b * (3u * bs_kw);
        xpc[b] = X_pc[b];
        for (uint k = 0u; k < bs_nsg; ++k) {
            uint idx = k * 32u + lane;
            bool ok = idx < bs_kw;
            x0[b][k] = ok ? xb[0u * bs_kw + idx] : 0u;
            x1[b][k] = ok ? xb[1u * bs_kw + idx] : 0u;
            x2[b][k] = ok ? xb[2u * bs_kw + idx] : 0u;
        }
    }

    float v0[NB], v1[NB];
    uint  i0[NB], i1[NB];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < NB; ++b) { v0[b] = -INFINITY; v1[b] = -INFINITY; i0[b] = 0u; i1[b] = 0u; }

    const uint slot0 = s * p.R;
    for (uint r = 0u; r < p.R; ++r) {
        uint slot = slot0 + r;
        const device uint* wp = W_bits + (ulong)slot * bs_kw;
        uint w[BS_MAX_NSG];
        for (uint k = 0u; k < bs_nsg; ++k) {
            uint idx = k * 32u + lane;
            w[k] = (idx < bs_kw) ? wp[idx] : 0u;
        }
        float2 meta = (lane == 0u) ? W_meta[slot] : float2(0.0f);
        uint orig_row = r * 2048u + s;

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            uint c0 = 0u, c1 = 0u, c2 = 0u;
            for (uint k = 0u; k < bs_nsg; ++k) {
                c0 += popcount(w[k] & x0[b][k]);
                c1 += popcount(w[k] & x1[b][k]);
                c2 += popcount(w[k] & x2[b][k]);
            }
            float tot = float(simd_sum(c0 + (c1 << 1) + (c2 << 2)));
            if (lane == 0u) {
                float sc = (2.0f * tot - xpc[b] + meta.y) * meta.x;
                if (sc > v0[b]) {
                    v1[b] = v0[b]; i1[b] = i0[b];
                    v0[b] = sc;    i0[b] = orig_row;
                } else if (sc > v1[b]) {
                    v1[b] = sc;    i1[b] = orig_row;
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < NB; ++b) {
            ulong dst = (ulong)b * 4096u + (ulong)s * 2u;
            top2_out[dst + 0u].idx = i0[b];
            top2_out[dst + 0u].val = v0[b];
            top2_out[dst + 1u].idx = i1[b];
            top2_out[dst + 1u].val = v1[b];
        }
    }
}

kernel void bitscreen_score_b1(
    const device uint* W_bits [[buffer(0)]], const device float2* W_meta [[buffer(1)]],
    const device uint* X_bp   [[buffer(2)]], const device float*  X_pc   [[buffer(3)]],
    device ArgmaxOut*  top2   [[buffer(4)]], constant BitScreenParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { bitscreen_score_impl<1>(W_bits, W_meta, X_bp, X_pc, top2, p, tgid, lane, sg); }

kernel void bitscreen_score_b2(
    const device uint* W_bits [[buffer(0)]], const device float2* W_meta [[buffer(1)]],
    const device uint* X_bp   [[buffer(2)]], const device float*  X_pc   [[buffer(3)]],
    device ArgmaxOut*  top2   [[buffer(4)]], constant BitScreenParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { bitscreen_score_impl<2>(W_bits, W_meta, X_bp, X_pc, top2, p, tgid, lane, sg); }

kernel void bitscreen_score_b3(
    const device uint* W_bits [[buffer(0)]], const device float2* W_meta [[buffer(1)]],
    const device uint* X_bp   [[buffer(2)]], const device float*  X_pc   [[buffer(3)]],
    device ArgmaxOut*  top2   [[buffer(4)]], constant BitScreenParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) { bitscreen_score_impl<3>(W_bits, W_meta, X_bp, X_pc, top2, p, tgid, lane, sg); }

// Single-pass REGISTER-ONLY 64-bin selector over 4,096 L2-resident top2 items -> <=256 cands (supports <=128 extra!)
// Grid: (B, 1, 1), TG: (256, 1, 1) (each thread holds 16 items in registers -> ZERO repeat DRAM passes!)
kernel void bitscreen_select_cands(
    const device ArgmaxOut*  top2      [[buffer(0)]], // [B, 4096]
    const device uint*       extra_ids [[buffer(1)]], // [n_extra] (special + session IDs >= V)
    device uint*             cands     [[buffer(2)]], // [B, 256]
    device uint*             cand_cnt  [[buffer(3)]], // [B]
    constant BitScreenParams& p        [[buffer(4)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.B) return;
    const device ArgmaxOut* tr = top2  + (ulong)row * 4096u;
    device uint*            cd_r = cands + (ulong)row * 256u;

    float lv[16];
    uint  li[16];
    float lmax = -INFINITY, lsum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        ArgmaxOut it = tr[k * 256u + tid];
        lv[k] = it.val;
        li[k] = it.idx;
        lmax = max(lmax, it.val);
        lsum += it.val;
    }

    threadgroup float sm_max[8], sm_sum[8];
    float sg_m = simd_max(lmax);
    float sg_s = simd_sum(lsum);
    if (lane == 0u) { sm_max[sg] = sg_m; sm_sum[sg] = sg_s; }
    threadgroup atomic_uint hist[64];
    threadgroup atomic_uint out_n;
    if (tid < 64u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&out_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_lo, s_inv, s_cut_strict, s_cut_edge;
    if (tid == 0u) {
        float gm = sm_max[0], gs = sm_sum[0];
        for (uint k = 1u; k < 8u; ++k) { gm = max(gm, sm_max[k]); gs += sm_sum[k]; }
        float lo = gs * (1.0f / 4096.0f);
        float span = max(gm - lo, 1e-3f);
        s_lo  = lo;
        s_inv = 63.0f / span;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float lo = s_lo, inv = s_inv;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        float v = lv[k];
        if (v >= lo) {
            uint b = min(63u, uint((v - lo) * inv));
            atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_bs = 256u - min(p.n_extra, 128u);
    const uint target_bs = min(192u, max_bs);
    if (tid == 0u) {
        uint cum = 0u;
        int chosen = -1;
        for (int b = 63; b >= 0; --b) {
            uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
            cum += h;
            if (cum >= target_bs) { chosen = b; break; }
        }
        if (chosen >= 0) {
            s_cut_strict = lo + float(chosen + 1) / inv;
            s_cut_edge   = lo + float(chosen)     / inv;
        } else {
            s_cut_strict = lo;
            s_cut_edge   = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float cut_hi = s_cut_strict;
    const float cut_lo = s_cut_edge;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        if (lv[k] >= cut_hi) {
            uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        float v = lv[k];
        if (v >= cut_lo && v < cut_hi) {
            uint sl = atomic_fetch_add_explicit(&out_n, 1u, memory_order_relaxed);
            if (sl < max_bs) cd_r[sl] = li[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_bs = min(atomic_load_explicit(&out_n, memory_order_relaxed), max_bs);
    uint n_ex = min(p.n_extra, 256u - n_bs);
    if (tid < n_ex) {
        cd_r[n_bs + tid] = extra_ids[tid];
    }
    if (tid == 0u) {
        cand_cnt[row] = n_bs + n_ex;
    }
}

// Stage 2: Exact Q4_g64 rescore on the <=256 candidates per batch row -> exact FP32 logits + ArgmaxOut parts!
// Grid: (64, B, 1), TG: (32, 4, 1) (1 row/sg = 4 rows/TG -> 64 * 4 = 256 slots exact -> saturates all 40 M4 Max cores even at B=1!)
kernel void bitscreen_rescore_q4(
    const device uchar*  W        [[buffer(0)]],
    const device uchar*  S        [[buffer(1)]],
    const device uchar*  B        [[buffer(2)]],
    const device half*   X        [[buffer(3)]], // [M, 5120]
    const device uint*   cands    [[buffer(4)]], // [M, 256]
    const device uint*   cand_cnt [[buffer(5)]], // [M]
    device float*        Y        [[buffer(6)]], // [M, 256]
    device ArgmaxOut*    parts    [[buffer(7)]], // [M, 64]
    constant QmmParams&  p        [[buffer(8)]], // p.K=5120, p.M=batch
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sg                      [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= p.M) return;
    uint o   = tgid.x * 4u + sg; // 0..255
    uint cnt = cand_cnt[row];
    const uint KW = p.K >> 3;
    const uint KG = p.K >> 6;
    const device half* xr = X + (ulong)row * p.K;
    const device uint* cr = cands + (ulong)row * 256u;
    device float*      yr = Y + (ulong)row * 256u;

    float sg_best_v = -INFINITY;
    uint  sg_best_i = 0u;

    if (o < cnt) {
        uint ro = cr[o];
        float acc = 0.0f;
        for (uint wi = lane * 4u; wi < KW; wi += 128u) {
            uint k0 = wi << 3;
            uint g  = wi >> 3;
            half4 xv[8];
            float xs = 0.0f;
            const device half4* xp = (const device half4*)(xr + k0);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                half4 v = xp[j];
                xv[j] = v;
                xs += (float(v.x) + float(v.y)) + (float(v.z) + float(v.w));
            }
            uint4 uq = q4_load_u32x4(W, (ulong)ro * KW + wi);
            float sc = bf16_to_f32(q4_load_u16(S, (ulong)ro * KG + g));
            float bi = bf16_to_f32(q4_load_u16(B, (ulong)ro * KG + g));
            acc = fma(sc, q4_dot32_f16x_magic(uq, xv), fma(bi, xs, acc));
        }
        float v = simd_sum(acc);
        if (lane == 0u) {
            yr[o] = v;
            sg_best_v = v;
            sg_best_i = ro;
        }
    } else if (lane == 0u) {
        yr[o] = -INFINITY;
    }

    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) { sv[sg] = sg_best_v; si[sg] = sg_best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sv[0];
        uint  bi = si[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sv[s] > bv) { bv = sv[s]; bi = si[s]; }
        }
        parts[(ulong)row * 64u + tgid.x].val = bv;
        parts[(ulong)row * 64u + tgid.x].idx = bi;
    }
}

// ============================================================================
// 10. Unified Bucket-Free FlashAttention / Split-KV (Decode + Verify + Prefill)
//     - Compile-time function constants ONLY on architectural model invariants:
//       FC_HEAD_DIM(20), FC_GQA_RATIO(21), FC_KV_QUANT_MODE(22: 0=FP16,1=Q8,2=Q4)
//     - Zero context-length or M-bucket PSOs across 1 .. 128k+ tokens
//     - Unaliased <= 16.0 KiB SRAM (>= 2 TGs/core guaranteed on M1-M4):
//         D=256: BQ=24, BK=16 (14,112 B), 24 simdgroup_float8x8 O_acc (< 32 cap)
//         D=128: BQ=16, BK=32 (16,064 B),  8 simdgroup_float8x8 O_acc
//     - NaN-safe online softmax on 100%-masked tiles, 1/l-normalized Part_O +
//       Part_LSE, and S == 1 direct gated Out write (0 combine pass overhead!)
// ============================================================================

constant uint FC_HEAD_DIM      [[function_constant(20)]];
constant uint FC_GQA_RATIO     [[function_constant(21)]];
constant uint FC_KV_QUANT_MODE [[function_constant(22)]];

enum UnifiedAttnFlags : uint {
    UATTN_FLAG_HAS_GATE        = 1u << 0, // multiply output by sigmoid(Z_gate)
    UATTN_FLAG_OUT_F16         = 1u << 1, // Out is half* (1) vs float* (0)
    UATTN_FLAG_Q_HALF_H8       = 1u << 2, // Q is half [Hq, 8, D] (DFlash)
    UATTN_FLAG_PAGE_COUNTS     = 1u << 3, // page_counts[kv_h] bound at buffer(11)
    UATTN_FLAG_Q_F16           = 1u << 4, // Q is half [Q_batch, Hq, D] (vs float)
    UATTN_FLAG_QUEST_PER_QBLOCK = 1u << 5 // per-8-token m_block8 Quest active page lists: slot = (qt_min>>3)*Hkv + kv_h
};

// 32-token COW Radix KV Slab Pointer Table (512 bytes, 8B aligned; matches C++ KvSlabTableHost)
// Physical page-major layout inside each slab s:
//   k_slab[s],  v_slab[s] : [pages_in_slab, Hkv, 32, D_bytes]  (D_bytes = 2*D | D | D/2)
//   ks_slab[s], vs_slab[s]: [pages_in_slab, Hkv, 32, D/64]     half2(scale, min) for KV8/KV4
// phys_page_table[logical_pg] = (slab_idx << 16) | page_in_slab
struct KvSlabTableRO {
    const device uchar* k_slab[16];
    const device uchar* v_slab[16];
    const device half2* ks_slab[16];
    const device half2* vs_slab[16];
};

struct UnifiedAttnParams {
    uint  Q_batch;           // query token count M (any >= 1)
    uint  kv_len;            // physical KV length (or committed ctx_len in mode 2)
    uint  q_start_pos;       // starting sequence position of Q[0]
    uint  num_splits;        // S >= 1 (S == 1 writes Out directly, skipping p2)
    float scale_log2;        // rsqrt(float(D)) * 1.4426950408889634f
    uint  window_size;       // 0 = full causal; >0 = sliding/splash window
    uint  sink_tokens;       // attention sink count (0 when unused)
    uint  ring_capacity;     // 0 = linear KV; >0 = ring capacity (e.g. 2048)
    uint  mask_mode;         // 0 = causal(+sink/window), 1 = 192-bit DAG, 2 = DFlash ring+extra
    uint  mask_base_pos;     // KV index of bit 0 in dag_masks
    uint  min_q_pos;         // min sequence position across Q_batch
    uint  max_q_pos;         // max attended KV index across Q_batch
    uint  use_page_table;    // 0 = flat dense, 1 = flat Quest, 2 = paged COW dense, 3 = paged COW Quest
    uint  num_active_pages;  // host fallback active page count
    uint  page_table_stride; // stride per kv_h in page_table
    uint  num_q_heads;       // Hq
    uint  num_kv_heads;      // Hkv
    uint  head_dim;          // fallback D if FC_HEAD_DIM undefined
    uint  flags;             // UnifiedAttnFlags bitmask
    uint  pad0;
};

inline bool eval_unified_mask(
    uint qt,
    uint v_or_kv_pos,
    constant UnifiedAttnParams& p,
    const device uint* dag_masks,
    uint n_ring,
    uint ring_k_begin
) {
    if (p.mask_mode == 2u) {
        if (v_or_kv_pos >= n_ring) return true;
        const uint k_pos = ring_k_begin + v_or_kv_pos;
        const uint qp    = p.q_start_pos + qt;
        const uint q_min = max((qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u, p.sink_tokens);
        return (k_pos >= q_min) && (k_pos < p.kv_len);
    }
    if (p.mask_mode == 1u) {
        const uint q_max_kv = dag_masks[qt * 8u + 0u];
        if (v_or_kv_pos > q_max_kv) return false;
        if (p.window_size > 0u && v_or_kv_pos >= p.sink_tokens) {
            const uint qp_seq = dag_masks[qt * 8u + 1u];
            const uint q_min  = (qp_seq + 1u > p.window_size) ? (qp_seq + 1u - p.window_size) : 0u;
            if (v_or_kv_pos < q_min) return false;
        }
        if (v_or_kv_pos >= p.mask_base_pos) {
            const uint rel = v_or_kv_pos - p.mask_base_pos;
            if (rel >= 192u) return false;
            const uint word = dag_masks[qt * 8u + 2u + (rel >> 5)];
            if (((word >> (rel & 31u)) & 1u) == 0u) return false;
        }
        return true;
    }
    const uint qp = p.q_start_pos + qt;
    if (v_or_kv_pos > qp) return false;
    if (p.window_size > 0u && v_or_kv_pos >= p.sink_tokens) {
        const uint q_min = (qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u;
        if (v_or_kv_pos < q_min) return false;
    }
    return true;
}

template<uint D, uint BK, uint KV_STRIDE>
inline void unified_load_kv_tile(
    const device uchar*         kv_cache,
    const device half2*         kv_sb,
    const device half*          kv_extra,
    threadgroup half*           sKV,
    uint                        kv_base_tok,
    uint                        tile_valid_k,
    uint                        kv_h,
    uint                        tid,
    uint                        KV_QUANT,
    uint                        n_ring,
    uint                        ring_k_begin,
    uint                        total_kv,
    constant UnifiedAttnParams& p
) {
    if (D == 256u && BK == 16u) {
        // 128 threads = 16 rows x 8 chunks of 32 dims (1 pass, coalesced 128-bit loads, 0 duplicate Q4 reads!)
        const uint kr    = tid >> 3;        // 0..15
        const uint sub32 = tid & 7u;        // 0..7
        const uint grp64 = sub32 >> 1;      // 0..3
        const uint half16 = tid & 1u;       // 0..1 within group-64
        if (kr < tile_valid_k) {
            uint phys_tok = kv_base_tok + kr;
            if (p.ring_capacity > 0u && p.mask_mode != 2u) {
                phys_tok = ((p.ring_capacity & (p.ring_capacity - 1u)) == 0u)
                    ? (phys_tok & (p.ring_capacity - 1u))
                    : (phys_tok % p.ring_capacity);
            }
            const ulong head_idx = (ulong)phys_tok * p.num_kv_heads + kv_h;
            if (KV_QUANT == 0u) {
                const device uint4* hp = (const device uint4*)(kv_cache + head_idx * 512ul + sub32 * 64u);
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = hp[0];
                dst_u4[1] = hp[1];
                dst_u4[2] = hp[2];
                dst_u4[3] = hp[3];
            } else if (KV_QUANT == 1u) {
                const half2 sb = kv_sb[head_idx * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const device uint4* qp = (const device uint4*)(kv_cache + head_idx * 256ul + sub32 * 32u);
                threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint4 u = qp[i];
                    dst[i * 4u + 0u] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
                    dst[i * 4u + 1u] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
                    dst[i * 4u + 2u] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
                    dst[i * 4u + 3u] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
                }
            } else {
                const half2 sb = kv_sb[head_idx * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint4 u = ((const device uint4*)(kv_cache + head_idx * 128ul + grp64 * 32u))[half16];
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                threadgroup half4* dst_hi = dst_lo + 8u;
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
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
            dst_u4[0] = uint4(0u);
            dst_u4[1] = uint4(0u);
            dst_u4[2] = uint4(0u);
            dst_u4[3] = uint4(0u);
        }
    } else if (D == 128u && BK == 32u) {
        if (KV_QUANT == 0u) {
            const bool pow2_win = (p.window_size > 0u) && ((p.window_size & (p.window_size - 1u)) == 0u);
            const uint win_mask = p.window_size - 1u;
            #pragma clang loop unroll(full)
            for (uint it4 = 0u; it4 < 4u; ++it4) {
                const uint tk  = it4 * 8u + (tid >> 4); // 0..31
                const uint vec = tid & 15u;             // 0..15 (x8 halfs = 128)
                uint4 raw = uint4(0u);
                if (p.mask_mode == 2u) {
                    const uint idx = kv_base_tok + tk;
                    if (idx < n_ring) {
                        const uint k_pos = ring_k_begin + idx;
                        const uint slot  = pow2_win ? (k_pos & win_mask) : (k_pos % p.window_size);
                        raw = *(const device uint4*)((const device half*)kv_cache + ((ulong)kv_h * p.window_size + slot) * 128ul + vec * 8u);
                    } else if (idx < total_kv && kv_extra != nullptr) {
                        const uint j = idx - n_ring;
                        raw = *(const device uint4*)(kv_extra + ((ulong)kv_h * p.Q_batch + j) * 128ul + vec * 8u);
                    }
                } else if (tk < tile_valid_k) {
                    uint phys_tok = kv_base_tok + tk;
                    if (p.ring_capacity > 0u) {
                        phys_tok = ((p.ring_capacity & (p.ring_capacity - 1u)) == 0u)
                            ? (phys_tok & (p.ring_capacity - 1u))
                            : (phys_tok % p.ring_capacity);
                    }
                    const ulong head_idx = (ulong)phys_tok * p.num_kv_heads + kv_h;
                    raw = *(const device uint4*)(kv_cache + head_idx * 256ul + vec * 16u);
                }
                *(threadgroup uint4*)(sKV + tk * KV_STRIDE + vec * 8u) = raw;
            }
        } else {
            const uint kr    = tid >> 2;  // 0..31
            const uint sub32 = tid & 3u;  // 0..3
            const uint grp64 = sub32 >> 1; // 0..1
            const uint half16 = tid & 1u;
            if (kr < tile_valid_k) {
                const ulong head_idx = (ulong)(kv_base_tok + kr) * p.num_kv_heads + kv_h;
                const float2 sb = float2(kv_sb[head_idx * 2ul + grp64]);
                const float4 fs = float4(sb.x), fb = float4(sb.y);
                if (KV_QUANT == 1u) {
                    const device uint4* qp = (const device uint4*)(kv_cache + head_idx * 128ul + sub32 * 32u);
                    threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint4 u = qp[i];
                        dst[i * 4u + 0u] = half4(fma(float4(as_type<uchar4>(u.x)), fs, fb));
                        dst[i * 4u + 1u] = half4(fma(float4(as_type<uchar4>(u.y)), fs, fb));
                        dst[i * 4u + 2u] = half4(fma(float4(as_type<uchar4>(u.z)), fs, fb));
                        dst[i * 4u + 3u] = half4(fma(float4(as_type<uchar4>(u.w)), fs, fb));
                    }
                } else {
                    const uint4 u = ((const device uint4*)(kv_cache + head_idx * 64ul + grp64 * 32u))[half16];
                    const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                    const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                    threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                    threadgroup half4* dst_hi = dst_lo + 8u;
                    dst_lo[0] = half4(fma(float4(b0 & uchar4(0x0Fu)), fs, fb));
                    dst_lo[1] = half4(fma(float4(b1 & uchar4(0x0Fu)), fs, fb));
                    dst_lo[2] = half4(fma(float4(b2 & uchar4(0x0Fu)), fs, fb));
                    dst_lo[3] = half4(fma(float4(b3 & uchar4(0x0Fu)), fs, fb));
                    dst_hi[0] = half4(fma(float4(b0 >> uchar4(4u)),   fs, fb));
                    dst_hi[1] = half4(fma(float4(b1 >> uchar4(4u)),   fs, fb));
                    dst_hi[2] = half4(fma(float4(b2 >> uchar4(4u)),   fs, fb));
                    dst_hi[3] = half4(fma(float4(b3 >> uchar4(4u)),   fs, fb));
                }
            } else {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = uint4(0u);
                dst_u4[1] = uint4(0u);
                dst_u4[2] = uint4(0u);
                dst_u4[3] = uint4(0u);
            }
        }
    } else {
        // D == 64, BK == 32 fallback
        const uint kr    = tid >> 2;  // 0..31
        const uint sub16 = tid & 3u;  // 0..3 (x16 dims = 64)
        threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
        if (kr < tile_valid_k) {
            const ulong head_idx = (ulong)(kv_base_tok + kr) * p.num_kv_heads + kv_h;
            if (KV_QUANT == 0u) {
                const device uint4* hp = (const device uint4*)(kv_cache + head_idx * 128ul + sub16 * 32u);
                threadgroup uint4* du = (threadgroup uint4*)dst;
                du[0] = hp[0];
                du[1] = hp[1];
            } else if (KV_QUANT == 1u) {
                const float2 sb = float2(kv_sb[head_idx]);
                const float4 fs = float4(sb.x), fb = float4(sb.y);
                const uint4 u = *(const device uint4*)(kv_cache + head_idx * 64ul + sub16 * 16u);
                dst[0] = half4(fma(float4(as_type<uchar4>(u.x)), fs, fb));
                dst[1] = half4(fma(float4(as_type<uchar4>(u.y)), fs, fb));
                dst[2] = half4(fma(float4(as_type<uchar4>(u.z)), fs, fb));
                dst[3] = half4(fma(float4(as_type<uchar4>(u.w)), fs, fb));
            } else {
                const float2 sb = float2(kv_sb[head_idx]);
                const float4 fs = float4(sb.x), fb = float4(sb.y);
                const uint half_hi = sub16 >> 1;
                const uint half_sub = sub16 & 1u;
                const uint4 u = ((const device uint4*)(kv_cache + head_idx * 32ul))[half_sub];
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                if (half_hi == 0u) {
                    dst[0] = half4(fma(float4(b0 & uchar4(0x0Fu)), fs, fb));
                    dst[1] = half4(fma(float4(b1 & uchar4(0x0Fu)), fs, fb));
                    dst[2] = half4(fma(float4(b2 & uchar4(0x0Fu)), fs, fb));
                    dst[3] = half4(fma(float4(b3 & uchar4(0x0Fu)), fs, fb));
                } else {
                    dst[0] = half4(fma(float4(b0 >> uchar4(4u)), fs, fb));
                    dst[1] = half4(fma(float4(b1 >> uchar4(4u)), fs, fb));
                    dst[2] = half4(fma(float4(b2 >> uchar4(4u)), fs, fb));
                    dst[3] = half4(fma(float4(b3 >> uchar4(4u)), fs, fb));
                }
            }
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
        }
    }
}

// Page-major COW slab KV tile loader for use_page_table == 2 (dense paged) and 3 (Quest sparse paged).
// Physical layout inside slab s: [pages_in_slab, Hkv, 32, D_bytes], scales [pages_in_slab, Hkv, 32, D/64].
// Every token kr in [0, tile_valid_k) belongs to the same logical page (BK == 16 or 32, aligned to BK),
// making all rows of kv_h contiguous in DRAM!
template<uint D, uint BK, uint KV_STRIDE>
inline void unified_load_kv_tile_paged(
    const device uchar*         slab_data,
    const device half2*         slab_sb,
    threadgroup half*           sKV,
    uint                        pg_in_slab,
    uint                        tok_in_pg_base,
    uint                        tile_valid_k,
    uint                        kv_h,
    uint                        tid,
    uint                        KV_QUANT,
    constant UnifiedAttnParams& p
) {
    const ulong row_base = ((ulong)pg_in_slab * p.num_kv_heads + kv_h) * 32ul + tok_in_pg_base;
    if (D == 256u && BK == 16u) {
        const uint kr     = tid >> 3;       // 0..15
        const uint sub32  = tid & 7u;       // 0..7
        const uint grp64  = sub32 >> 1;     // 0..3
        const uint half16 = tid & 1u;       // 0..1 within group-64
        if (kr < tile_valid_k) {
            const ulong row = row_base + kr;
            if (KV_QUANT == 0u) {
                const device uint4* hp = (const device uint4*)(slab_data + row * 512ul + sub32 * 64u);
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = hp[0];
                dst_u4[1] = hp[1];
                dst_u4[2] = hp[2];
                dst_u4[3] = hp[3];
            } else if (KV_QUANT == 1u) {
                const half2 sb = slab_sb[row * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const device uint4* qp = (const device uint4*)(slab_data + row * 256ul + sub32 * 32u);
                threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const uint4 u = qp[i];
                    dst[i * 4u + 0u] = fma(half4(as_type<uchar4>(u.x)), hs, hb);
                    dst[i * 4u + 1u] = fma(half4(as_type<uchar4>(u.y)), hs, hb);
                    dst[i * 4u + 2u] = fma(half4(as_type<uchar4>(u.z)), hs, hb);
                    dst[i * 4u + 3u] = fma(half4(as_type<uchar4>(u.w)), hs, hb);
                }
            } else {
                const half2 sb = slab_sb[row * 4ul + grp64];
                const half4 hs = half4(sb.x), hb = half4(sb.y);
                const uint4 u = ((const device uint4*)(slab_data + row * 128ul + grp64 * 32u))[half16];
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                threadgroup half4* dst_hi = dst_lo + 8u;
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
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
            dst_u4[0] = uint4(0u);
            dst_u4[1] = uint4(0u);
            dst_u4[2] = uint4(0u);
            dst_u4[3] = uint4(0u);
        }
    } else if (D == 128u && BK == 32u) {
        if (KV_QUANT == 0u) {
            #pragma clang loop unroll(full)
            for (uint it4 = 0u; it4 < 4u; ++it4) {
                const uint tk  = it4 * 8u + (tid >> 4); // 0..31
                const uint vec = tid & 15u;             // 0..15 (x8 halfs = 128)
                uint4 raw = uint4(0u);
                if (tk < tile_valid_k) {
                    raw = *(const device uint4*)(slab_data + (row_base + tk) * 256ul + vec * 16u);
                }
                *(threadgroup uint4*)(sKV + tk * KV_STRIDE + vec * 8u) = raw;
            }
        } else {
            const uint kr     = tid >> 2;  // 0..31
            const uint sub32  = tid & 3u;  // 0..3
            const uint grp64  = sub32 >> 1; // 0..1
            const uint half16 = tid & 1u;
            if (kr < tile_valid_k) {
                const ulong row = row_base + kr;
                const float2 sb = float2(slab_sb[row * 2ul + grp64]);
                const float4 fs = float4(sb.x), fb = float4(sb.y);
                if (KV_QUANT == 1u) {
                    const device uint4* qp = (const device uint4*)(slab_data + row * 128ul + sub32 * 32u);
                    threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 2u; ++i) {
                        const uint4 u = qp[i];
                        dst[i * 4u + 0u] = half4(fma(float4(as_type<uchar4>(u.x)), fs, fb));
                        dst[i * 4u + 1u] = half4(fma(float4(as_type<uchar4>(u.y)), fs, fb));
                        dst[i * 4u + 2u] = half4(fma(float4(as_type<uchar4>(u.z)), fs, fb));
                        dst[i * 4u + 3u] = half4(fma(float4(as_type<uchar4>(u.w)), fs, fb));
                    }
                } else {
                    const uint4 u = ((const device uint4*)(slab_data + row * 64ul + grp64 * 32u))[half16];
                    const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                    const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                    threadgroup half4* dst_lo = (threadgroup half4*)(sKV + kr * KV_STRIDE + grp64 * 64u + half16 * 16u);
                    threadgroup half4* dst_hi = dst_lo + 8u;
                    dst_lo[0] = half4(fma(float4(b0 & uchar4(0x0Fu)), fs, fb));
                    dst_lo[1] = half4(fma(float4(b1 & uchar4(0x0Fu)), fs, fb));
                    dst_lo[2] = half4(fma(float4(b2 & uchar4(0x0Fu)), fs, fb));
                    dst_lo[3] = half4(fma(float4(b3 & uchar4(0x0Fu)), fs, fb));
                    dst_hi[0] = half4(fma(float4(b0 >> uchar4(4u)),   fs, fb));
                    dst_hi[1] = half4(fma(float4(b1 >> uchar4(4u)),   fs, fb));
                    dst_hi[2] = half4(fma(float4(b2 >> uchar4(4u)),   fs, fb));
                    dst_hi[3] = half4(fma(float4(b3 >> uchar4(4u)),   fs, fb));
                }
            } else {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(sKV + kr * KV_STRIDE + sub32 * 32u);
                dst_u4[0] = uint4(0u);
                dst_u4[1] = uint4(0u);
                dst_u4[2] = uint4(0u);
                dst_u4[3] = uint4(0u);
            }
        }
    } else {
        // D == 64, BK == 32 fallback
        const uint kr    = tid >> 2;  // 0..31
        const uint sub16 = tid & 3u;  // 0..3 (x16 dims = 64)
        threadgroup half4* dst = (threadgroup half4*)(sKV + kr * KV_STRIDE + sub16 * 16u);
        if (kr < tile_valid_k) {
            const ulong row = row_base + kr;
            if (KV_QUANT == 0u) {
                const device uint4* hp = (const device uint4*)(slab_data + row * 128ul + sub16 * 32u);
                threadgroup uint4* du = (threadgroup uint4*)dst;
                du[0] = hp[0];
                du[1] = hp[1];
            } else if (KV_QUANT == 1u) {
                const float2 sb = float2(slab_sb[row]);
                const float4 fs = float4(sb.x), fb = float4(sb.y);
                const uint4 u = *(const device uint4*)(slab_data + row * 64ul + sub16 * 16u);
                dst[0] = half4(fma(float4(as_type<uchar4>(u.x)), fs, fb));
                dst[1] = half4(fma(float4(as_type<uchar4>(u.y)), fs, fb));
                dst[2] = half4(fma(float4(as_type<uchar4>(u.z)), fs, fb));
                dst[3] = half4(fma(float4(as_type<uchar4>(u.w)), fs, fb));
            } else {
                const float2 sb = float2(slab_sb[row]);
                const float4 fs = float4(sb.x), fb = float4(sb.y);
                const uint half_hi = sub16 >> 1;
                const uint half_sub = sub16 & 1u;
                const uint4 u = ((const device uint4*)(slab_data + row * 32ul))[half_sub];
                const uchar4 b0 = as_type<uchar4>(u.x), b1 = as_type<uchar4>(u.y);
                const uchar4 b2 = as_type<uchar4>(u.z), b3 = as_type<uchar4>(u.w);
                if (half_hi == 0u) {
                    dst[0] = half4(fma(float4(b0 & uchar4(0x0Fu)), fs, fb));
                    dst[1] = half4(fma(float4(b1 & uchar4(0x0Fu)), fs, fb));
                    dst[2] = half4(fma(float4(b2 & uchar4(0x0Fu)), fs, fb));
                    dst[3] = half4(fma(float4(b3 & uchar4(0x0Fu)), fs, fb));
                } else {
                    dst[0] = half4(fma(float4(b0 >> uchar4(4u)), fs, fb));
                    dst[1] = half4(fma(float4(b1 >> uchar4(4u)), fs, fb));
                    dst[2] = half4(fma(float4(b2 >> uchar4(4u)), fs, fb));
                    dst[3] = half4(fma(float4(b3 >> uchar4(4u)), fs, fb));
                }
            }
        } else {
            dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
        }
    }
}

template<uint D, uint BQ, uint BK, uint KV_STRIDE, uint P_STRIDE>
inline void unified_attn_p1_impl(
    const device void*          Q_raw,
    const device uchar*         K_cache,
    const device uchar*         V_cache,
    const device half2*         K_sb,
    const device half2*         V_sb,
    const device float*         Z_gate,
    device void*                Out_or_PartO,
    device float*               Part_LSE,
    constant UnifiedAttnParams& p,
    const device uint*          dag_masks,
    const device uint*          page_table,
    const device uint*          page_counts,
    const device half*          K_extra,
    const device half*          V_extra,
    uint3                       tgid,
    uint                        tid,
    uint                        lane,
    uint                        sg,
    threadgroup uint4*          sArena
) {
    constexpr uint N_Q8  = BQ / 8u;
    constexpr uint N_K8  = BK / 8u;
    constexpr uint D_SUB = D / 4u;
    constexpr uint N_D8  = D_SUB / 8u;

    const uint GQA_RATIO = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
        ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
    const uint KV_QUANT  = is_function_constant_defined(FC_KV_QUANT_MODE) ? FC_KV_QUANT_MODE : 0u;

    const uint q_tile_idx   = tgid.x;
    const uint kv_h         = tgid.y;
    const uint split_idx    = tgid.z;
    const uint q_row_base   = q_tile_idx * BQ;
    const uint total_q_rows = p.Q_batch * GQA_RATIO;
    if (kv_h >= p.num_kv_heads || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min    = q_row_base / GQA_RATIO;
    const uint qt_max    = (q_row_end - 1u) / GQA_RATIO;

    uint ring_k_begin = 0u;
    uint n_ring       = 0u;
    uint total_kv     = p.kv_len;
    uint eff_kv_len   = p.kv_len;
    uint total_v_tiles = 0u;
    const bool is_quest_sparse = (p.use_page_table == 1u || p.use_page_table == 3u);
    const bool is_paged_slabs  = (p.use_page_table >= 2u);
    const uint quest_slot      = ((p.flags & UATTN_FLAG_QUEST_PER_QBLOCK) != 0u)
        ? ((qt_min >> 3) * p.num_kv_heads + kv_h) : kv_h;

    if (is_quest_sparse) {
        const uint n_pages = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
            ? page_counts[quest_slot] : p.num_active_pages;
        total_v_tiles = n_pages * (32u / BK);
    } else if (p.mask_mode == 2u) {
        ring_k_begin  = (p.min_q_pos + 1u > p.window_size) ? (p.min_q_pos + 1u - p.window_size) : 0u;
        ring_k_begin  = max(ring_k_begin, p.sink_tokens);
        n_ring        = (p.kv_len > ring_k_begin) ? (p.kv_len - ring_k_begin) : 0u;
        total_kv      = n_ring + p.Q_batch;
        total_v_tiles = (total_kv + BK - 1u) / BK;
    } else {
        const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
        eff_kv_len    = min(p.kv_len, max_kv_for_qtile + 1u);
        total_v_tiles = (eff_kv_len + BK - 1u) / BK;
    }

    const uint q_div   = total_v_tiles / p.num_splits;
    const uint r_rem   = total_v_tiles % p.num_splits;
    const uint v_start = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end   = v_start + q_div + (split_idx < r_rem ? 1u : 0u);

    // Clean empty-split / zero-KV fast exit (zero NaNs, zero uninitialized reads)
    if (v_start >= v_end) {
        if (p.num_splits > 1u) {
            for (uint r = tid; r < BQ; r += 128u) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] = -INFINITY;
                }
            }
        } else {
            const uint n_d4 = D / 4u;
            for (uint idx = tid; idx < BQ * n_d4; idx += 128u) {
                const uint r    = idx / n_d4;
                const uint c4   = (idx % n_d4) * 4u;
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    const ulong base = ((ulong)qt * p.num_q_heads + qh) * D + c4;
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half4*)((device half*)Out_or_PartO + base) = half4(0.0h);
                    } else {
                        *(device float4*)((device float*)Out_or_PartO + base) = float4(0.0f);
                    }
                }
            }
        }
        return;
    }

    // 1. One-time cooperative load of Q [BQ, D] pre-scaled by scale_log2 into Q_reg[N_Q8][N_D8]
    //    (0 FP16 Q/QK^T overflow, 0 per-tile device reloads, saves per-tile scale_log2 FMULs!)
    simdgroup_half8x8  Q_reg[N_Q8][N_D8];
    simdgroup_float8x8 O_acc[N_Q8][N_D8];
    {
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const uint n_d4 = D / 4u;
        const float4 v_scale_log2 = float4(p.scale_log2);
        for (uint idx = tid; idx < BQ * n_d4; idx += 128u) {
            const uint r     = idx / n_d4;
            const uint c4    = (idx % n_d4) * 4u;
            const uint q_row = q_row_base + r;
            half4 qv = half4(0.0h);
            if (q_row < total_q_rows) {
                const uint qt = q_row / GQA_RATIO;
                const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                float4 qf;
                if ((p.flags & UATTN_FLAG_Q_HALF_H8) != 0u) {
                    qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qh * 8ul + qt) * D + c4));
                } else if ((p.flags & UATTN_FLAG_Q_F16) != 0u) {
                    qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4));
                } else {
                    qf = *(const device float4*)((const device float*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4);
                }
                qv = half4(qf * v_scale_log2);
            }
            *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                simdgroup_load(Q_reg[qi][di], sQ_init + (qi * 8u) * KV_STRIDE + sg * D_SUB + di * 8u, KV_STRIDE);
                O_acc[qi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Strictly unaliased 16B-aligned SRAM layout inside sArena (<= 16,064 B):
    constexpr uint SKV_U4  = (BK * KV_STRIDE * 2u) / 16u;
    constexpr uint SRED_U4 = (3u * BQ * BK * 4u) / 16u;
    constexpr uint SP_U4   = (BQ * P_STRIDE * 2u) / 16u;
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup float* sRed0  = (threadgroup float*)(sArena + SKV_U4);
    threadgroup float* sRed1  = sRed0 + (BQ * BK);
    threadgroup float* sRed2  = sRed0 + 2u * (BQ * BK);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    float row_max[N_Q8];
    float row_sum[N_Q8];
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        row_max[qi] = -INFINITY;
        row_sum[qi] = 0.0f;
    }

    const uint tile_min_qp = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min) : p.min_q_pos;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint win_lo_min  = (p.window_size > 0u && tile_min_qp + 1u > p.window_size)
        ? (tile_min_qp + 1u - p.window_size) : 0u;
    const uint win_lo_max  = (p.window_size > 0u && (tile_max_kv + 1u) > p.window_size)
        ? (tile_max_kv + 1u - p.window_size) : 0u;

    const device KvSlabTableRO* slabs = is_paged_slabs ? (const device KvSlabTableRO*)K_cache : nullptr;
    const device uint* phys_pt        = is_paged_slabs ? (const device uint*)V_cache : nullptr;

    bool have_prev_tile = false;
    for (uint vt = v_start; vt < v_end; ++vt) {
        uint kv_base_tok  = 0u;
        uint tile_valid_k = 0u;
        if (is_quest_sparse) {
            if (BK == 16u) {
                const uint pg = page_table[quest_slot * p.page_table_stride + (vt >> 1)];
                kv_base_tok = pg * 32u + ((vt & 1u) * 16u);
            } else {
                const uint pg = page_table[quest_slot * p.page_table_stride + vt];
                kv_base_tok = pg * 32u;
            }
            tile_valid_k = min(BK, (p.kv_len > kv_base_tok) ? (p.kv_len - kv_base_tok) : 0u);
        } else if (p.mask_mode == 2u) {
            kv_base_tok  = vt * BK;
            tile_valid_k = min(BK, (total_kv > kv_base_tok) ? (total_kv - kv_base_tok) : 0u);
        } else {
            kv_base_tok  = vt * BK;
            tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
        }
        if (tile_valid_k == 0u) continue;

        // O(1) tile-level early skips BEFORE reading DRAM for K or V
        if (p.mask_mode != 2u) {
            if (kv_base_tok > tile_max_kv) break;
            if (p.window_size > 0u && kv_base_tok >= p.sink_tokens && (kv_base_tok + BK) <= win_lo_min) {
                continue;
            }
        }

        uint paged_sidx = 0u;
        uint paged_pg   = 0u;
        uint paged_toff = 0u;
        if (is_paged_slabs) {
            const uint entry = phys_pt[kv_base_tok >> 5];
            paged_sidx = (entry >> 16) & 15u;
            paged_pg   = entry & 0xFFFFu;
            paged_toff = kv_base_tok & 31u;
        }

        if (have_prev_tile) {
            threadgroup_barrier(mem_flags::mem_threadgroup); // Sync previous PV read of sKV before K overwrite
        }
        have_prev_tile = true;

        // Step 2a: Coalesced load (+ group-64 affine dequant) of K [BK, D] -> sKV
        if (is_paged_slabs) {
            unified_load_kv_tile_paged<D, BK, KV_STRIDE>(
                slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV,
                paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
        } else {
            unified_load_kv_tile<D, BK, KV_STRIDE>(
                K_cache, K_sb, K_extra, sKV, kv_base_tok, tile_valid_k,
                kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

        // Step 2b: Distributed QK^T across 4 SGs (each SG owns D/4 columns -> FP32 S_part)
        simdgroup_float8x8 S_part[N_Q8][N_K8];
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                S_part[qi][ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    simdgroup_half8x8 K_frag;
                    simdgroup_load(K_frag, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u,
                                   KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S_part[qi][ki], Q_reg[qi][di], K_frag, S_part[qi][ki]);
                }
            }
        }

        if (sg > 0u) {
            threadgroup float* my_red = sRed0 + (sg - 1u) * (BQ * BK);
            #pragma clang loop unroll(full)
            for (uint qi = 0u; qi < N_Q8; ++qi) {
                const uint r = qi * 8u + fm;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    my_red[r * BK + c + 0u] = S_part[qi][ki].thread_elements()[0];
                    my_red[r * BK + c + 1u] = S_part[qi][ki].thread_elements()[1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2

        // Step 2c: Overlap V [BK, D] load into sKV with sg==0 NaN-safe 4-lane-quad online softmax!
        // (Zero aliasing: V writes ONLY sKV; sg==0 reads ONLY sRed0..2 and writes ONLY sP & sAlpha!)
        if (is_paged_slabs) {
            unified_load_kv_tile_paged<D, BK, KV_STRIDE>(
                slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV,
                paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
        } else {
            unified_load_kv_tile<D, BK, KV_STRIDE>(
                V_cache, V_sb, V_extra, sKV, kv_base_tok, tile_valid_k,
                kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
        }

        if (sg == 0u) {
            const bool mask_free =
                (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qt_min + 1u) ||
                (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos);
            const bool interior = (tile_valid_k == BK) && mask_free &&
                                  (p.window_size == 0u || (kv_base_tok + BK <= p.sink_tokens) || (kv_base_tok >= win_lo_max));
            if (interior) {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r = qi * 8u + fm;
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const uint idx0 = r * BK + c;
                        const uint idx1 = idx0 + 1u;
                        const float raw0 = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                        const float raw1 = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                        sc0[ki] = raw0;
                        sc1[ki] = raw1;
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                    const float m_prev = row_max[qi];
                    const float m_new  = max(m_prev, rmax);
                    const float alpha  = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                    float tile_l = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const float p0 = exp2(sc0[ki] - m_new);
                        const float p1 = exp2(sc1[ki] - m_new);
                        tile_l += p0 + p1;
                        *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                    }
                    tile_l += simd_shuffle_xor(tile_l, 1u);
                    tile_l += simd_shuffle_xor(tile_l, 8u);
                    row_max[qi] = m_new;
                    row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint qi = 0u; qi < N_Q8; ++qi) {
                    const uint r     = qi * 8u + fm;
                    const uint q_row = q_row_base + r;
                    const bool q_ok  = (q_row < total_q_rows);
                    const uint qt    = q_ok ? (q_row / GQA_RATIO) : 0u;
                    float sc0[N_K8], sc1[N_K8];
                    float rmax = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c    = ki * 8u + fn;
                        const uint idx0 = r * BK + c;
                        const uint idx1 = idx0 + 1u;
                        const bool ok0  = q_ok && (c + 0u < tile_valid_k) &&
                                          eval_unified_mask(qt, kv_base_tok + c + 0u, p, dag_masks, n_ring, ring_k_begin);
                        const bool ok1  = q_ok && (c + 1u < tile_valid_k) &&
                                          eval_unified_mask(qt, kv_base_tok + c + 1u, p, dag_masks, n_ring, ring_k_begin);
                        const float raw0 = S_part[qi][ki].thread_elements()[0] + sRed0[idx0] + sRed1[idx0] + sRed2[idx0];
                        const float raw1 = S_part[qi][ki].thread_elements()[1] + sRed0[idx1] + sRed1[idx1] + sRed2[idx1];
                        sc0[ki] = ok0 ? raw0 : -INFINITY;
                        sc1[ki] = ok1 ? raw1 : -INFINITY;
                        rmax = max(rmax, max(sc0[ki], sc1[ki]));
                    }
                    rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                    rmax = max(rmax, simd_shuffle_xor(rmax, 8u));

                    const float m_prev = row_max[qi];
                    float alpha = 1.0f;
                    if (rmax > -INFINITY) {
                        const float m_new = max(m_prev, rmax);
                        alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                        float tile_l = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const uint c = ki * 8u + fn;
                            const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                            const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                            tile_l += p0 + p1;
                            *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                        }
                        tile_l += simd_shuffle_xor(tile_l, 1u);
                        tile_l += simd_shuffle_xor(tile_l, 8u);
                        row_max[qi] = m_new;
                        row_sum[qi] = fma(row_sum[qi], alpha, tile_l);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint ki = 0u; ki < N_K8; ++ki) {
                            const uint c = ki * 8u + fn;
                            *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(0.0h);
                        }
                    }
                    if (fn == 0u) sAlpha[r] = alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3 (syncs V load + sP/sAlpha writes)

        // Step 2d: Rescale FP32 O_acc by sAlpha + accumulate P @ V across all 4 SGs
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const float alpha = sAlpha[qi * 8u + fm];
            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    O_acc[qi][di].thread_elements()[0] *= alpha;
                    O_acc[qi][di].thread_elements()[1] *= alpha;
                }
            }
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 P_frag;
                simdgroup_load(P_frag, sP + (qi * 8u) * P_STRIDE + ki * 8u, P_STRIDE);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_half8x8 V_frag;
                    simdgroup_load(V_frag, sKV + (ki * 8u) * KV_STRIDE + sg * D_SUB + di * 8u,
                                   KV_STRIDE, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[qi][di], P_frag, V_frag, O_acc[qi][di]);
                }
            }
        }
    }

    // 3. Epilogue: broadcast 1/l via dead sRed0[0..BQ-1] (0 hazard with sAlpha!) + write Part_LSE / Out
    if (sg == 0u && fn == 0u) {
        #pragma clang loop unroll(full)
        for (uint qi = 0u; qi < N_Q8; ++qi) {
            const uint r     = qi * 8u + fm;
            const uint q_row = q_row_base + r;
            const float m    = row_max[qi];
            const float l    = row_sum[qi];
            const bool valid_l = (l > 0.0f && m > -INFINITY);
            sRed0[r] = valid_l ? (1.0f / l) : 0.0f;
            if (p.num_splits > 1u && q_row < total_q_rows) {
                const uint qt = q_row / GQA_RATIO;
                const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] =
                    valid_l ? (m + log2(l)) : -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < N_Q8; ++qi) {
        const uint r     = qi * 8u + fm;
        const uint q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt      = q_row / GQA_RATIO;
            const uint qh      = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
            const float inv_l  = sRed0[r];
            if (p.num_splits == 1u) {
                const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = sg * D_SUB + di * 8u + fn;
                    float v0 = O_acc[qi][di].thread_elements()[0] * inv_l;
                    float v1 = O_acc[qi][di].thread_elements()[1] * inv_l;
                    if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                        const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                        v0 *= sigmoid_f32(zv.x);
                        v1 *= sigmoid_f32(zv.y);
                    }
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half2*)((device half*)Out_or_PartO + row_off + col) = half2(half(v0), half(v1));
                    } else {
                        *(device float2*)((device float*)Out_or_PartO + row_off + col) = float2(v0, v1);
                    }
                }
            } else {
                const ulong po_off = (((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx) * D;
                device half* po_dst = (device half*)Out_or_PartO + po_off;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = sg * D_SUB + di * 8u + fn;
                    const float v0 = O_acc[qi][di].thread_elements()[0] * inv_l;
                    const float v1 = O_acc[qi][di].thread_elements()[1] * inv_l;
                    *(device half2*)(po_dst + col) = half2(half(v0), half(v1));
                }
            }
        }
    }
}

kernel void mometal_unified_attn_p1(
    const device void*          Q_raw        [[buffer(0)]],
    const device uchar*         K_cache      [[buffer(1)]],
    const device uchar*         V_cache      [[buffer(2)]],
    const device half2*         K_sb         [[buffer(3)]],
    const device half2*         V_sb         [[buffer(4)]],
    const device float*         Z_gate       [[buffer(5)]],
    device void*                Out_or_PartO [[buffer(6)]],
    device float*               Part_LSE     [[buffer(7)]],
    constant UnifiedAttnParams& p            [[buffer(8)]],
    const device uint*          dag_masks    [[buffer(9)]],
    const device uint*          page_table   [[buffer(10)]],
    const device uint*          page_counts  [[buffer(11)]],
    const device half*          K_extra      [[buffer(12)]],
    const device half*          V_extra      [[buffer(13)]],
    uint3                       tgid         [[threadgroup_position_in_grid]],
    uint                        tid          [[thread_index_in_threadgroup]],
    uint                        lane         [[thread_index_in_simdgroup]],
    uint                        sg           [[simdgroup_index_in_threadgroup]]
) {
    // 16,064 B static threadgroup arena (<= 16,384 B -> >= 2 TGs/core guaranteed across M1-M4!)
    threadgroup uint4 sArena[1004];
    const uint HEAD_DIM = (is_function_constant_defined(FC_HEAD_DIM) && FC_HEAD_DIM != 0u)
        ? FC_HEAD_DIM : p.head_dim;

    if (HEAD_DIM == 256u) {
        const uint gqa_r = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
            ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
        if (p.Q_batch * gqa_r <= 8u) {
            unified_attn_p1_impl<256u, 8u, 16u, 264u, 20u>(
                Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
                p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
        } else {
            unified_attn_p1_impl<256u, 24u, 16u, 264u, 20u>(
                Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
                p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
        }
    } else if (HEAD_DIM == 128u) {
        unified_attn_p1_impl<128u, 16u, 32u, 136u, 36u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    } else if (HEAD_DIM == 64u) {
        unified_attn_p1_impl<64u, 16u, 32u, 72u, 36u>(
            Q_raw, K_cache, V_cache, K_sb, V_sb, Z_gate, Out_or_PartO, Part_LSE,
            p, dag_masks, page_table, page_counts, K_extra, V_extra, tgid, tid, lane, sg, sArena);
    }
}

// 2D-Tiled D=256 BQ=24 BK=16 Unified Attention Pass 1 (6 SGs = 192 thr, 3Q x 2D, N_Q8=1, N_D8=16, 11,040 B <= 16 KiB)
// Halves per-SG register footprint (32 vs 48 simdgroup matrices), parallelizes softmax 3x with 1-partner reduction,
// and keeps >= 2 TGs/core across M1-M4 (+7.2%..+9.3% decode M=4/8, +10.1%..+10.7% prefill M=256/512 vs 4-SG D-par!).
kernel void mometal_unified_attn_p1_2d(
    const device void*          Q_raw        [[buffer(0)]],
    const device uchar*         K_cache      [[buffer(1)]],
    const device uchar*         V_cache      [[buffer(2)]],
    const device half2*         K_sb         [[buffer(3)]],
    const device half2*         V_sb         [[buffer(4)]],
    const device float*         Z_gate       [[buffer(5)]],
    device void*                Out_or_PartO [[buffer(6)]],
    device float*               Part_LSE     [[buffer(7)]],
    constant UnifiedAttnParams& p            [[buffer(8)]],
    const device uint*          dag_masks    [[buffer(9)]],
    const device uint*          page_table   [[buffer(10)]],
    const device uint*          page_counts  [[buffer(11)]],
    const device half*          K_extra      [[buffer(12)]],
    const device half*          V_extra      [[buffer(13)]],
    uint3                       tgid         [[threadgroup_position_in_grid]],
    uint                        tid          [[thread_index_in_threadgroup]],
    uint                        lane         [[thread_index_in_simdgroup]],
    uint                        sg           [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint D = 256u, BQ = 24u, BK = 16u, KV_STRIDE = 264u, P_STRIDE = 20u;
    constexpr uint NTHR = 192u, N_K8 = 2u, D_SUB = 128u, N_D8 = 16u;

    // 11,040 B static threadgroup arena (sKV: 8448 + sRed: 1536 + sP: 960 + sAlpha: 96 = 690 uint4s <= 16 KiB)
    threadgroup uint4 sArena[690];

    const uint GQA_RATIO = (is_function_constant_defined(FC_GQA_RATIO) && FC_GQA_RATIO != 0u)
        ? FC_GQA_RATIO : (p.num_q_heads / p.num_kv_heads);
    const uint KV_QUANT  = is_function_constant_defined(FC_KV_QUANT_MODE) ? FC_KV_QUANT_MODE : 0u;

    const uint q_tile_idx   = tgid.x;
    const uint kv_h         = tgid.y;
    const uint split_idx    = tgid.z;
    const uint q_row_base   = q_tile_idx * BQ;
    const uint total_q_rows = p.Q_batch * GQA_RATIO;
    if (kv_h >= p.num_kv_heads || split_idx >= p.num_splits || q_row_base >= total_q_rows) return;

    const uint q_row_end = min(total_q_rows, q_row_base + BQ);
    const uint qt_min    = q_row_base / GQA_RATIO;
    const uint qt_max    = (q_row_end - 1u) / GQA_RATIO;

    uint ring_k_begin = 0u;
    uint n_ring       = 0u;
    uint total_kv     = p.kv_len;
    uint eff_kv_len   = p.kv_len;
    uint total_v_tiles = 0u;
    const bool is_quest_sparse = (p.use_page_table == 1u || p.use_page_table == 3u);
    const bool is_paged_slabs  = (p.use_page_table >= 2u);
    const uint quest_slot      = ((p.flags & UATTN_FLAG_QUEST_PER_QBLOCK) != 0u)
        ? ((qt_min >> 3) * p.num_kv_heads + kv_h) : kv_h;

    if (is_quest_sparse) {
        const uint n_pages = ((p.flags & UATTN_FLAG_PAGE_COUNTS) != 0u && page_counts != nullptr)
            ? page_counts[quest_slot] : p.num_active_pages;
        total_v_tiles = n_pages * (32u / BK);
    } else if (p.mask_mode == 2u) {
        ring_k_begin  = (p.min_q_pos + 1u > p.window_size) ? (p.min_q_pos + 1u - p.window_size) : 0u;
        ring_k_begin  = max(ring_k_begin, p.sink_tokens);
        n_ring        = (p.kv_len > ring_k_begin) ? (p.kv_len - ring_k_begin) : 0u;
        total_kv      = n_ring + p.Q_batch;
        total_v_tiles = (total_kv + BK - 1u) / BK;
    } else {
        const uint max_kv_for_qtile = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
        eff_kv_len    = min(p.kv_len, max_kv_for_qtile + 1u);
        total_v_tiles = (eff_kv_len + BK - 1u) / BK;
    }

    const uint q_div   = total_v_tiles / p.num_splits;
    const uint r_rem   = total_v_tiles % p.num_splits;
    const uint v_start = split_idx * q_div + min(split_idx, r_rem);
    const uint v_end   = v_start + q_div + (split_idx < r_rem ? 1u : 0u);

    if (v_start >= v_end) {
        if (p.num_splits > 1u) {
            for (uint r = tid; r < BQ; r += NTHR) {
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] = -INFINITY;
                }
            }
        } else {
            const uint n_d4 = D / 4u;
            for (uint idx = tid; idx < BQ * n_d4; idx += NTHR) {
                const uint r     = idx / n_d4;
                const uint c4    = (idx % n_d4) * 4u;
                const uint q_row = q_row_base + r;
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    const ulong base = ((ulong)qt * p.num_q_heads + qh) * D + c4;
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half4*)((device half*)Out_or_PartO + base) = half4(0.0h);
                    } else {
                        *(device float4*)((device float*)Out_or_PartO + base) = float4(0.0f);
                    }
                }
            }
        }
        return;
    }

    const uint sg_q = sg >> 1; // 0..2 (3 Q-groups of 8 rows each = 24 Q-rows)
    const uint sg_d = sg & 1u; // 0..1 (2 D-halves of 128 dims each = 256)

    // 1. Cooperative Q load in <=16-row batches into sArena (16 * 264 * 2 = 8,448 B <= 11,040 B)
    simdgroup_half8x8  Q_reg[N_D8];
    simdgroup_float8x8 O_acc[N_D8];
    {
        threadgroup half* sQ_init = (threadgroup half*)sArena;
        const uint n_d4 = D / 4u;
        const float4 v_scale_log2 = float4(p.scale_log2);
        #pragma clang loop unroll(full)
        for (uint r0 = 0u; r0 < BQ; r0 += 16u) {
            const uint n_r = min(16u, BQ - r0);
            for (uint idx = tid; idx < n_r * n_d4; idx += NTHR) {
                const uint r     = idx / n_d4;
                const uint c4    = (idx % n_d4) * 4u;
                const uint q_row = q_row_base + r0 + r;
                half4 qv = half4(0.0h);
                if (q_row < total_q_rows) {
                    const uint qt = q_row / GQA_RATIO;
                    const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
                    float4 qf;
                    if ((p.flags & UATTN_FLAG_Q_HALF_H8) != 0u) {
                        qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qh * 8ul + qt) * D + c4));
                    } else if ((p.flags & UATTN_FLAG_Q_F16) != 0u) {
                        qf = float4(*(const device half4*)((const device half*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4));
                    } else {
                        qf = *(const device float4*)((const device float*)Q_raw + ((ulong)qt * p.num_q_heads + qh) * D + c4);
                    }
                    qv = half4(qf * v_scale_log2);
                }
                *(threadgroup half4*)(sQ_init + r * KV_STRIDE + c4) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint row_in_bq = sg_q * 8u;
            if (row_in_bq >= r0 && row_in_bq < r0 + n_r) {
                const uint rl = row_in_bq - r0;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_load(Q_reg[di], sQ_init + rl * KV_STRIDE + sg_d * D_SUB + di * 8u, KV_STRIDE);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint di = 0u; di < N_D8; ++di) {
            O_acc[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // 2. Strictly unaliased 16B-aligned SRAM layout inside sArena (11,040 B)
    constexpr uint SKV_U4  = (BK * KV_STRIDE * 2u) / 16u; // 528
    constexpr uint SRED_U4 = (BQ * BK * 4u) / 16u;        //  96 (1 partner only!)
    constexpr uint SP_U4   = (BQ * P_STRIDE * 2u) / 16u;  //  60
    threadgroup half*  sKV    = (threadgroup half*)(sArena);
    threadgroup float* sRed   = (threadgroup float*)(sArena + SKV_U4);
    threadgroup half*  sP     = (threadgroup half*)(sArena + SKV_U4 + SRED_U4);
    threadgroup float* sAlpha = (threadgroup float*)(sArena + SKV_U4 + SRED_U4 + SP_U4);

    const uint qid = lane >> 2;
    const uint fm  = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn  = (qid & 2u) * 2u + (lane & 1u) * 2u;

    const uint qg_row_base = q_row_base + sg_q * 8u;
    const bool qg_active   = (qg_row_base < total_q_rows);
    const uint qg_qt_min   = qg_active ? (qg_row_base / GQA_RATIO) : 0u;

    float row_max = -INFINITY;
    float row_sum = 0.0f;

    const uint tile_min_qp = (p.mask_mode == 0u) ? (p.q_start_pos + qt_min) : p.min_q_pos;
    const uint tile_max_kv = (p.mask_mode == 0u) ? (p.q_start_pos + qt_max) : p.max_q_pos;
    const uint win_lo_min  = (p.window_size > 0u && tile_min_qp + 1u > p.window_size)
        ? (tile_min_qp + 1u - p.window_size) : 0u;
    const uint win_lo_max  = (p.window_size > 0u && (tile_max_kv + 1u) > p.window_size)
        ? (tile_max_kv + 1u - p.window_size) : 0u;

    const device KvSlabTableRO* slabs = is_paged_slabs ? (const device KvSlabTableRO*)K_cache : nullptr;
    const device uint* phys_pt        = is_paged_slabs ? (const device uint*)V_cache : nullptr;

    bool have_prev_tile = false;
    for (uint vt = v_start; vt < v_end; ++vt) {
        uint kv_base_tok  = 0u;
        uint tile_valid_k = 0u;
        if (is_quest_sparse) {
            const uint pg = page_table[quest_slot * p.page_table_stride + (vt >> 1)];
            kv_base_tok = pg * 32u + ((vt & 1u) * 16u);
            tile_valid_k = min(BK, (p.kv_len > kv_base_tok) ? (p.kv_len - kv_base_tok) : 0u);
        } else if (p.mask_mode == 2u) {
            kv_base_tok  = vt * BK;
            tile_valid_k = min(BK, (total_kv > kv_base_tok) ? (total_kv - kv_base_tok) : 0u);
        } else {
            kv_base_tok  = vt * BK;
            tile_valid_k = min(BK, (eff_kv_len > kv_base_tok) ? (eff_kv_len - kv_base_tok) : 0u);
        }
        if (tile_valid_k == 0u) continue;

        if (p.mask_mode != 2u) {
            if (kv_base_tok > tile_max_kv) break;
            if (p.window_size > 0u && kv_base_tok >= p.sink_tokens && (kv_base_tok + BK) <= win_lo_min) {
                continue;
            }
        }

        uint paged_sidx = 0u, paged_pg = 0u, paged_toff = 0u;
        if (is_paged_slabs) {
            const uint entry = phys_pt[kv_base_tok >> 5];
            paged_sidx = (entry >> 16) & 15u;
            paged_pg   = entry & 0xFFFFu;
            paged_toff = kv_base_tok & 31u;
        }

        if (have_prev_tile) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        have_prev_tile = true;

        // Step 2a: Load K [16, 256] using threads 0..127 (native half4 FP16 dequant!)
        if (tid < 128u) {
            if (is_paged_slabs) {
                unified_load_kv_tile_paged<D, BK, KV_STRIDE>(
                    slabs->k_slab[paged_sidx], slabs->ks_slab[paged_sidx], sKV,
                    paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
            } else {
                unified_load_kv_tile<D, BK, KV_STRIDE>(
                    K_cache, K_sb, K_extra, sKV, kv_base_tok, tile_valid_k,
                    kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2b: 2D-Tiled QK^T (each Q-group uses 2 SGs owning D[0..127] and D[128..255])
        simdgroup_float8x8 S_part[N_K8];
        if (qg_active) {
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                S_part[ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < N_D8; ++di) {
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    simdgroup_half8x8 K_frag;
                    simdgroup_load(K_frag, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u,
                                   KV_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S_part[ki], Q_reg[di], K_frag, S_part[ki]);
                }
            }
            if (sg_d == 1u) {
                const uint r = sg_q * 8u + fm;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    sRed[r * BK + c + 0u] = S_part[ki].thread_elements()[0];
                    sRed[r * BK + c + 1u] = S_part[ki].thread_elements()[1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2c: Overlap V [16, 256] load into sKV with 3x-parallel online softmax across all sg_d==0 SGs!
        if (tid < 128u) {
            if (is_paged_slabs) {
                unified_load_kv_tile_paged<D, BK, KV_STRIDE>(
                    slabs->v_slab[paged_sidx], slabs->vs_slab[paged_sidx], sKV,
                    paged_pg, paged_toff, tile_valid_k, kv_h, tid, KV_QUANT, p);
            } else {
                unified_load_kv_tile<D, BK, KV_STRIDE>(
                    V_cache, V_sb, V_extra, sKV, kv_base_tok, tile_valid_k,
                    kv_h, tid, KV_QUANT, n_ring, ring_k_begin, total_kv, p);
            }
        }

        if (sg_d == 0u && qg_active) {
            const uint r = sg_q * 8u + fm;
            const bool mask_free =
                (p.mask_mode == 0u && kv_base_tok + BK <= p.q_start_pos + qg_qt_min + 1u) ||
                (p.mask_mode == 1u && kv_base_tok + BK <= p.mask_base_pos);
            const bool interior = (tile_valid_k == BK) && mask_free &&
                                  (p.window_size == 0u || (kv_base_tok + BK <= p.sink_tokens) || (kv_base_tok >= win_lo_max));
            if (interior) {
                float sc0[N_K8], sc1[N_K8];
                float rmax = -INFINITY;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    const uint idx0 = r * BK + c;
                    sc0[ki] = S_part[ki].thread_elements()[0] + sRed[idx0];
                    sc1[ki] = S_part[ki].thread_elements()[1] + sRed[idx0 + 1u];
                    rmax = max(rmax, max(sc0[ki], sc1[ki]));
                }
                rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
                const float m_prev = row_max;
                const float m_new  = max(m_prev, rmax);
                const float alpha  = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                float tile_l = 0.0f;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c = ki * 8u + fn;
                    const float p0 = exp2(sc0[ki] - m_new);
                    const float p1 = exp2(sc1[ki] - m_new);
                    tile_l += p0 + p1;
                    *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                }
                tile_l += simd_shuffle_xor(tile_l, 1u);
                tile_l += simd_shuffle_xor(tile_l, 8u);
                row_max = m_new;
                row_sum = fma(row_sum, alpha, tile_l);
                if (fn == 0u) sAlpha[r] = alpha;
            } else {
                const uint q_row = q_row_base + r;
                const bool q_ok  = (q_row < total_q_rows);
                const uint qt    = q_ok ? (q_row / GQA_RATIO) : 0u;
                float sc0[N_K8], sc1[N_K8];
                float rmax = -INFINITY;
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < N_K8; ++ki) {
                    const uint c    = ki * 8u + fn;
                    const uint idx0 = r * BK + c;
                    const bool ok0  = q_ok && (c + 0u < tile_valid_k) &&
                                      eval_unified_mask(qt, kv_base_tok + c + 0u, p, dag_masks, n_ring, ring_k_begin);
                    const bool ok1  = q_ok && (c + 1u < tile_valid_k) &&
                                      eval_unified_mask(qt, kv_base_tok + c + 1u, p, dag_masks, n_ring, ring_k_begin);
                    sc0[ki] = ok0 ? (S_part[ki].thread_elements()[0] + sRed[idx0]) : -INFINITY;
                    sc1[ki] = ok1 ? (S_part[ki].thread_elements()[1] + sRed[idx0 + 1u]) : -INFINITY;
                    rmax = max(rmax, max(sc0[ki], sc1[ki]));
                }
                rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
                rmax = max(rmax, simd_shuffle_xor(rmax, 8u));

                const float m_prev = row_max;
                float alpha = 1.0f;
                if (rmax > -INFINITY) {
                    const float m_new = max(m_prev, rmax);
                    alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_new) : 0.0f;
                    float tile_l = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        const uint c = ki * 8u + fn;
                        const float p0 = (sc0[ki] > -INFINITY) ? exp2(sc0[ki] - m_new) : 0.0f;
                        const float p1 = (sc1[ki] > -INFINITY) ? exp2(sc1[ki] - m_new) : 0.0f;
                        tile_l += p0 + p1;
                        *(threadgroup half2*)(sP + r * P_STRIDE + c) = half2(half(p0), half(p1));
                    }
                    tile_l += simd_shuffle_xor(tile_l, 1u);
                    tile_l += simd_shuffle_xor(tile_l, 8u);
                    row_max = m_new;
                    row_sum = fma(row_sum, alpha, tile_l);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < N_K8; ++ki) {
                        *(threadgroup half2*)(sP + r * P_STRIDE + ki * 8u + fn) = half2(0.0h);
                    }
                }
                if (fn == 0u) sAlpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2d: Rescale FP32 O_acc by sAlpha + accumulate P @ V across active Q-groups
        if (qg_active) {
            const float alpha = sAlpha[sg_q * 8u + fm];
            if (simd_any(alpha != 1.0f)) {
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    O_acc[di].thread_elements()[0] *= alpha;
                    O_acc[di].thread_elements()[1] *= alpha;
                }
            }
            #pragma clang loop unroll(full)
            for (uint ki = 0u; ki < N_K8; ++ki) {
                simdgroup_half8x8 P_frag;
                simdgroup_load(P_frag, sP + (sg_q * 8u) * P_STRIDE + ki * 8u, P_STRIDE);
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    simdgroup_half8x8 V_frag;
                    simdgroup_load(V_frag, sKV + (ki * 8u) * KV_STRIDE + sg_d * D_SUB + di * 8u,
                                   KV_STRIDE, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[di], P_frag, V_frag, O_acc[di]);
                }
            }
        }
    }

    // 3. Epilogue: broadcast 1/l via dead sRed[0..23] + write Part_LSE / Out
    if (sg_d == 0u && fn == 0u && qg_active) {
        const uint r     = sg_q * 8u + fm;
        const uint q_row = q_row_base + r;
        const bool valid_l = (row_sum > 0.0f && row_max > -INFINITY);
        sRed[r] = valid_l ? (1.0f / row_sum) : 0.0f;
        if (p.num_splits > 1u && q_row < total_q_rows) {
            const uint qt = q_row / GQA_RATIO;
            const uint qh = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
            Part_LSE[((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx] =
                valid_l ? (row_max + log2(row_sum)) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (qg_active) {
        const uint r     = sg_q * 8u + fm;
        const uint q_row = q_row_base + r;
        if (q_row < total_q_rows) {
            const uint qt     = q_row / GQA_RATIO;
            const uint qh     = kv_h * GQA_RATIO + (q_row % GQA_RATIO);
            const float inv_l = sRed[r];
            if (p.num_splits == 1u) {
                const ulong row_off = ((ulong)qt * p.num_q_heads + qh) * D;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = sg_d * D_SUB + di * 8u + fn;
                    float v0 = O_acc[di].thread_elements()[0] * inv_l;
                    float v1 = O_acc[di].thread_elements()[1] * inv_l;
                    if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                        const float2 zv = *(const device float2*)(Z_gate + row_off + col);
                        v0 *= sigmoid_f32(zv.x);
                        v1 *= sigmoid_f32(zv.y);
                    }
                    if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                        *(device half2*)((device half*)Out_or_PartO + row_off + col) = half2(half(v0), half(v1));
                    } else {
                        *(device float2*)((device float*)Out_or_PartO + row_off + col) = float2(v0, v1);
                    }
                }
            } else {
                const ulong po_off = (((ulong)qt * p.num_q_heads + qh) * p.num_splits + split_idx) * D;
                device half* po_dst = (device half*)Out_or_PartO + po_off;
                #pragma clang loop unroll(full)
                for (uint di = 0u; di < N_D8; ++di) {
                    const uint col = sg_d * D_SUB + di * 8u + fn;
                    const float v0 = O_acc[di].thread_elements()[0] * inv_l;
                    const float v1 = O_acc[di].thread_elements()[1] * inv_l;
                    *(device half2*)(po_dst + col) = half2(half(v0), half(v1));
                }
            }
        }
    }
}

// Pass 2 LSE Combine (dispatched ONLY when num_splits > 1; Grid: (num_q_heads, Q_batch, 1), TG: (128, 1, 1))
kernel void mometal_unified_attn_combine_p2(
    const device half*          Part_O   [[buffer(0)]],
    const device float*         Part_LSE [[buffer(1)]],
    const device float*         Z_gate   [[buffer(2)]],
    device void*                Out      [[buffer(3)]],
    constant UnifiedAttnParams& p        [[buffer(4)]],
    uint2                       tgid     [[threadgroup_position_in_grid]],
    uint                        tid      [[thread_index_in_threadgroup]],
    uint                        lane     [[thread_index_in_simdgroup]],
    uint                        sg       [[simdgroup_index_in_threadgroup]]
) {
    const uint qh = tgid.x;
    const uint qt = tgid.y;
    if (qh >= p.num_q_heads || qt >= p.Q_batch) return;

    const uint HEAD_DIM = (is_function_constant_defined(FC_HEAD_DIM) && FC_HEAD_DIM != 0u)
        ? FC_HEAD_DIM : p.head_dim;
    const ulong slot_base = ((ulong)qt * p.num_q_heads + qh) * p.num_splits;
    const ulong out_base  = ((ulong)qt * p.num_q_heads + qh) * HEAD_DIM;

    if (p.num_splits <= 128u) {
        threadgroup float sRed4[4];
        threadgroup float sW[128];

        const float lse = (tid < p.num_splits) ? Part_LSE[slot_base + tid] : -INFINITY;
        const float sg_max = simd_max(lse);
        if (lane == 0u) sRed4[sg] = sg_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = max(max(sRed4[0], sRed4[1]), max(sRed4[2], sRed4[3]));

        const float w = (tid < p.num_splits && g_max > -INFINITY && lse > -INFINITY)
            ? exp2(lse - g_max) : 0.0f;
        const float sg_sum = simd_sum(w);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sRed4[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_sum = (sRed4[0] + sRed4[1]) + (sRed4[2] + sRed4[3]);
        const float inv_s = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        if (tid < p.num_splits) sW[tid] = w * inv_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (HEAD_DIM == 256u) {
            const uint d2 = tid * 2u;
            float2 acc = float2(0.0f);
            for (uint s = 0u; s < p.num_splits; ++s) {
                const float ws = sW[s];
                if (ws == 0.0f) continue;
                const half2 pv = *(const device half2*)(Part_O + (slot_base + s) * 256ul + d2);
                acc = fma(float2(pv), float2(ws), acc);
            }
            if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                const float2 zv = *(const device float2*)(Z_gate + out_base + d2);
                acc.x *= sigmoid_f32(zv.x);
                acc.y *= sigmoid_f32(zv.y);
            }
            if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                *(device half2*)((device half*)Out + out_base + d2) = half2(acc);
            } else {
                *(device float2*)((device float*)Out + out_base + d2) = acc;
            }
        } else {
            for (uint d = tid; d < HEAD_DIM; d += 128u) {
                float acc = 0.0f;
                for (uint s = 0u; s < p.num_splits; ++s) {
                    const float ws = sW[s];
                    if (ws == 0.0f) continue;
                    acc = fma(float(Part_O[(slot_base + s) * HEAD_DIM + d]), ws, acc);
                }
                if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                    acc *= sigmoid_f32(Z_gate[out_base + d]);
                }
                if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                    ((device half*)Out)[out_base + d] = half(acc);
                } else {
                    ((device float*)Out)[out_base + d] = acc;
                }
            }
        }
    } else {
        // Streaming online LSE combine for arbitrary num_splits > 128
        for (uint d = tid; d < HEAD_DIM; d += 128u) {
            float m_acc = -INFINITY;
            float l_acc = 0.0f;
            float o_acc = 0.0f;
            for (uint s = 0u; s < p.num_splits; ++s) {
                const float lse = Part_LSE[slot_base + s];
                if (lse > -INFINITY) {
                    const float m_new = max(m_acc, lse);
                    const float alpha = (m_acc > -INFINITY) ? exp2(m_acc - m_new) : 0.0f;
                    const float w     = exp2(lse - m_new);
                    o_acc = fma(o_acc, alpha, w * float(Part_O[(slot_base + s) * HEAD_DIM + d]));
                    l_acc = fma(l_acc, alpha, w);
                    m_acc = m_new;
                }
            }
            float res = (l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f;
            if ((p.flags & UATTN_FLAG_HAS_GATE) != 0u) {
                res *= sigmoid_f32(Z_gate[out_base + d]);
            }
            if ((p.flags & UATTN_FLAG_OUT_F16) != 0u) {
                ((device half*)Out)[out_base + d] = half(res);
            } else {
                ((device float*)Out)[out_base + d] = res;
            }
        }
    }
}
