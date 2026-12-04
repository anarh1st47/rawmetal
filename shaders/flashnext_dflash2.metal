// shaders/flashnext_dflash2.metal - Native Apple7 Metal kernels for Qwen3.8-Flash-Next DFlash2 (DF2P) drafter.
//
// Supports both Q4_0 (fragment-order simdgroup_matrix MMA) and Q8_0 (repacked int8+half) DF2P packs,
// plus Q8_0 fragment-order MMA draft head and BF16 / Q4_0 candidate selector codebooks.
// Runs a full 5-layer DFlash2 draft round (8 rows + 106K vocab head + top-16 + selector) in ~3-5 ms on M1 Max.

#include <metal_stdlib>
using namespace metal;

constant int DF2_HD    = 128;
constant int DF2_AK    = 64;
constant int DF2_AROWS = 8;
constant int DF2_TOPB  = 64;
constant int DF2_TOPK  = 16;

constant uint DF2_NCOL [[function_constant(0)]];

struct Df2RmsArgs  { uint n; float eps; };
struct Df2ConvArgs { uint rows; uint H; uint group; uint dyn_stride; uint has_resid; };
struct Df2NrArgs   { uint in_stride; uint slot_mod; uint heads; float eps; uint has_rope; };
struct Df2CopyArgs { uint slot_mod; uint rows; uint cols; };
struct Df2SwArgs   { uint n; };
struct Df2AttnArgs { uint ring; uint window; };
struct Df2TkArgs   { int n; };
struct Df2TkMArgs  { int use_map; };
struct Df2SelArgs  { uint rank; uint rows; };
struct Df2MmArgs   { uint K; uint rows; uint y_stride; uint x_stride; };

// ---- float -> half conversion (for fc.weight reading FP32 taps)
kernel void fnx_df2_f16(device const float* x [[buffer(0)]],
                        device half* y        [[buffer(1)]],
                        constant uint& n      [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = half(x[i]);
}

// ---- RMSNorm with fused FP16 output for MMA activations
kernel void fnx_df2_rms_h(device const float* x [[buffer(0)]],
                          device const float* w [[buffer(1)]],
                          device float* y       [[buffer(2)]],
                          constant Df2RmsArgs& a [[buffer(3)]],
                          device half* yh       [[buffer(4)]],
                          uint3 tg   [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]],
                          ushort sg  [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device const float* xr = x + tg.x * a.n;
    float ss = 0.0f;
    for (uint d = tid; d < a.n; d += 256u) ss = fma(xr[d], xr[d], ss);
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(a.n) + a.eps);
    device float* yr = y + tg.x * a.n;
    device half* yhr = yh + tg.x * a.n;
    for (uint d = tid; d < a.n; d += 256u) {
        const float v = xr[d] * rs * w[d];
        yr[d] = v;
        yhr[d] = half(v);
    }
}

// ---- Dynamic grouped 2-tap conv over 8 block rows (plain & fused FP16)
kernel void fnx_df2_conv(device const float* x     [[buffer(0)]],
                         device const float* dyn   [[buffer(1)]],
                         device const float* base  [[buffer(2)]],
                         device const float* resid [[buffer(3)]],
                         device float* out         [[buffer(4)]],
                         constant Df2ConvArgs& a   [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= a.rows * a.H) return;
    const uint b = i / a.H, c = i % a.H;
    const uint groups = a.H / a.group;
    float acc = 0.0f;
    for (uint o = 0; o < 2u; ++o) {
        if (b < o) continue;
        const float k = base[o * a.H + c] + dyn[b * a.dyn_stride + o * groups + c / a.group];
        acc = fma(k, x[(b - o) * a.H + c], acc);
    }
    out[i] = a.has_resid ? (resid[i] + acc) : acc;
}

kernel void fnx_df2_conv_h(device const float* x     [[buffer(0)]],
                           device const float* dyn   [[buffer(1)]],
                           device const float* base  [[buffer(2)]],
                           device const float* resid [[buffer(3)]],
                           device float* out         [[buffer(4)]],
                           constant Df2ConvArgs& a   [[buffer(5)]],
                           device half* outh         [[buffer(6)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= a.rows * a.H) return;
    const uint b = i / a.H, c = i % a.H;
    const uint groups = a.H / a.group;
    float acc = 0.0f;
    for (uint o = 0; o < 2u; ++o) {
        if (b < o) continue;
        const float k = base[o * a.H + c] + dyn[b * a.dyn_stride + o * groups + c / a.group];
        acc = fma(k, x[(b - o) * a.H + c], acc);
    }
    const float v = a.has_resid ? (resid[i] + acc) : acc;
    out[i] = v;
    outh[i] = half(v);
}

// ---- Per-(row, head) RMSNorm + RoPE (grid: rows x heads, 128 threads)
kernel void fnx_df2_norm_rope(device const float* in    [[buffer(0)]],
                              device const float* gamma [[buffer(1)]],
                              device const int* pos     [[buffer(2)]],
                              device const float* table [[buffer(3)]],
                              device float* out         [[buffer(4)]],
                              constant Df2NrArgs& a     [[buffer(5)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort d    [[thread_index_in_threadgroup]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    threadgroup float y[DF2_HD];
    const uint r = tg.x, h = tg.y;
    const float x = in[r * a.in_stride + h * DF2_HD + d];
    float ss = simd_sum(x * x);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]);
    const float v = x * rsqrt(tot / float(DF2_HD) + a.eps) * gamma[d];
    float res = v;
    if (a.has_rope) {
        y[d] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int idx = int(d & 63u);
        const float c = table[(r * 2u + 0u) * 64u + uint(idx)];
        const float s = table[(r * 2u + 1u) * 64u + uint(idx)];
        res = (d < 64u) ? (v * c - y[d + 64u] * s) : (v * c + y[d - 64u] * s);
    }
    const uint slot = (a.slot_mod > 0u) ? (uint(pos[r]) % a.slot_mod) : r;
    out[(slot * a.heads + h) * DF2_HD + d] = res;
}

kernel void fnx_df2_copy_rows(device const float* in [[buffer(0)]],
                              device float* out      [[buffer(1)]],
                              device const int* pos  [[buffer(2)]],
                              constant Df2CopyArgs& a [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= a.rows * a.cols) return;
    const uint r = i / a.cols, c = i % a.cols;
    const uint slot = (a.slot_mod > 0u) ? (uint(pos[r]) % a.slot_mod) : r;
    out[slot * a.cols + c] = in[i];
}

kernel void fnx_df2_swiglu_h(device const float* g [[buffer(0)]],
                             device const float* u [[buffer(1)]],
                             device float* y       [[buffer(2)]],
                             constant Df2SwArgs& a [[buffer(3)]],
                             device half* yh       [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const float gv = g[i];
    const float v = (gv / (1.0f + exp(-gv))) * u[i];
    y[i] = v;
    yh[i] = half(v);
}

// ---- Windowed Attention over context ring + 8 non-causal block keys
kernel void fnx_df2_attn_part(device const float* q      [[buffer(0)]],
                              device const float* kring  [[buffer(1)]],
                              device const float* vring  [[buffer(2)]],
                              device const float* kblk   [[buffer(3)]],
                              device const float* vblk   [[buffer(4)]],
                              device const int* anchor_p [[buffer(5)]],
                              device float* part         [[buffer(6)]],
                              constant Df2AttnArgs& a    [[buffer(7)]],
                              uint3 tg   [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float Qs[32 * DF2_HD];
    threadgroup float Ss[32 * DF2_AK];
    threadgroup float Mx[32];
    threadgroup float Ls[32];
    const uint kvh = tg.x, chunk = tg.y;
    const int s = anchor_p[0];
    const int lo = max(max(0, s - (int(a.window) - 1)), anchor_p[1]);
    const int nctx = s - lo;
    const int nkeys = nctx + DF2_AROWS;
    const int k_begin = int(chunk) * DF2_AK;
    device float* pbase = part + ((chunk * 8u + kvh) * 32u) * 130u;
    if (k_begin >= nkeys) {
        for (int qi = 0; qi < 32; ++qi) {
            if (tid == 0) { pbase[qi * 130] = -INFINITY; pbase[qi * 130 + 1] = 0.0f; }
            pbase[qi * 130 + 2 + tid] = 0.0f;
            pbase[qi * 130 + 2 + tid + 64] = 0.0f;
        }
        return;
    }
    const float scale = rsqrt(float(DF2_HD));
    for (int i = int(tid); i < 32 * DF2_HD; i += DF2_AK) {
        const int qa = i / DF2_HD, d = i % DF2_HD;
        const int row = qa >> 2, g = qa & 3;
        Qs[qa * DF2_HD + d] = q[(row * 32 + int(kvh) * 4 + g) * DF2_HD + d] * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k = k_begin + int(tid);
    const bool valid = k < nkeys;
    float sc[32];
    for (int qi = 0; qi < 32; ++qi) sc[qi] = 0.0f;
    if (valid) {
        device const float4* kp = (device const float4*)(
            (k < nctx) ? (kring + ((uint(lo + k) % a.ring) * 8u + kvh) * DF2_HD)
                       : (kblk  + (uint(k - nctx) * 8u + kvh) * DF2_HD));
        for (int d4 = 0; d4 < DF2_HD / 4; ++d4) {
            const float4 kv = kp[d4];
            for (int qi = 0; qi < 32; ++qi) {
                sc[qi] += dot(kv, *(threadgroup const float4*)(Qs + qi * DF2_HD + d4 * 4));
            }
        }
    }
    for (int qi = 0; qi < 32; ++qi) {
        const int row = qi >> 2;
        bool ok = valid;
        if (ok && k < nctx) ok = (lo + k) > (s + row - int(a.window));
        Ss[qi * DF2_AK + tid] = ok ? sc[qi] : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        float m = -INFINITY;
        for (int j = 0; j < DF2_AK; ++j) m = max(m, Ss[tid * DF2_AK + j]);
        float l = 0.0f;
        for (int j = 0; j < DF2_AK; ++j) {
            const float sv = Ss[tid * DF2_AK + j];
            const float p = (sv == -INFINITY) ? 0.0f : exp(sv - m);
            Ss[tid * DF2_AK + j] = p;
            l += p;
        }
        Mx[tid] = m;
        Ls[tid] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0[32], acc1[32];
    for (int qi = 0; qi < 32; ++qi) { acc0[qi] = 0.0f; acc1[qi] = 0.0f; }
    const int kend = min(DF2_AK, nkeys - k_begin);
    for (int j = 0; j < kend; ++j) {
        const int kk = k_begin + j;
        device const float* vp = (kk < nctx)
            ? (vring + ((uint(lo + kk) % a.ring) * 8u + kvh) * DF2_HD)
            : (vblk  + (uint(kk - nctx) * 8u + kvh) * DF2_HD);
        const float v0 = vp[tid], v1 = vp[tid + 64u];
        for (int qi = 0; qi < 32; ++qi) {
            const float p = Ss[qi * DF2_AK + j];
            acc0[qi] = fma(p, v0, acc0[qi]);
            acc1[qi] = fma(p, v1, acc1[qi]);
        }
    }
    for (int qi = 0; qi < 32; ++qi) {
        if (tid == 0) { pbase[qi * 130] = Mx[qi]; pbase[qi * 130 + 1] = Ls[qi]; }
        pbase[qi * 130 + 2 + tid] = acc0[qi];
        pbase[qi * 130 + 2 + tid + 64] = acc1[qi];
    }
}

kernel void fnx_df2_attn_merge_h(device const float* part   [[buffer(0)]],
                                 device const int* anchor_p [[buffer(1)]],
                                 device float* out          [[buffer(2)]],
                                 constant Df2AttnArgs& a    [[buffer(3)]],
                                 device half* outh          [[buffer(4)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort d [[thread_index_in_threadgroup]]) {
    const uint kvh = tg.x >> 5, qi = tg.x & 31u;
    const int s = anchor_p[0];
    const int lo = max(max(0, s - (int(a.window) - 1)), anchor_p[1]);
    const int nchunks = ((s - lo) + DF2_AROWS + DF2_AK - 1) / DF2_AK;
    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) M = max(M, part[(((uint(c) * 8u + kvh) * 32u) + qi) * 130u]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        device const float* p = part + (((uint(c) * 8u + kvh) * 32u) + qi) * 130u;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : exp(mc - M);
        L += p[1] * w;
        o = fma(p[2 + d], w, o);
    }
    const uint row = qi >> 2, g = qi & 3u;
    const float v = (L > 0.0f) ? (o / L) : 0.0f;
    const uint idx = (row * 32u + kvh * 4u + g) * DF2_HD + d;
    out[idx] = v;
    outh[idx] = half(v);
}

// ---- Q8_0 repacked GEMM (qs: int8[rows][K], sc: half[rows][K/32]) x 1..8 float columns
kernel void fnx_df2_mm_q8(device const char* qs   [[buffer(0)]],
                          device const half* sc   [[buffer(1)]],
                          device const float* x   [[buffer(2)]],
                          device float* y         [[buffer(3)]],
                          constant Df2MmArgs& a   [[buffer(4)]],
                          uint3 tg    [[threadgroup_position_in_grid]],
                          ushort tid  [[thread_index_in_threadgroup]],
                          ushort sgi  [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int R = 2, SG = 8;
    threadgroup float4 xs[8 * 128];
    const uint row0 = (tg.x * SG + sgi) * R;
    const uint nb = a.K / 32u;
    device const char* wr[R];
    device const half* sr[R];
    for (int r = 0; r < R; ++r) {
        const uint row = min(row0 + uint(r), a.rows - 1u);
        wr[r] = qs + ulong(row) * a.K;
        sr[r] = sc + ulong(row) * nb;
    }
    float acc[R][8];
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
    const uint kk = uint(lane) * 16u;
    uint4 raw[R];
    float d[R];
    for (int r = 0; r < R; ++r) {
        raw[r] = *(device const uint4*)(wr[r] + kk);
        d[r] = float(sr[r][kk / 32u]);
    }
    for (uint k0 = 0u; k0 < a.K; k0 += 512u) {
        uint4 rawn[R];
        float dn[R];
        const bool more = (k0 + 512u < a.K);
        if (more) {
            for (int r = 0; r < R; ++r) {
                rawn[r] = *(device const uint4*)(wr[r] + k0 + 512u + kk);
                dn[r] = float(sr[r][(k0 + 512u + kk) / 32u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < DF2_NCOL * 128u; i += SG * 32u) {
            const uint c = i / 128u, j = i % 128u;
            xs[c * 128u + (j & 3u) * 32u + (j >> 2)] = ((device const float4*)(x + ulong(c) * a.x_stride + k0))[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int sub = 0; sub < 4; ++sub) {
            float4 xv[8];
            for (uint c = 0u; c < DF2_NCOL; ++c) xv[c] = xs[c * 128u + uint(sub) * 32u + lane];
            for (int r = 0; r < R; ++r) {
                const uint word = (sub == 0) ? raw[r].x : ((sub == 1) ? raw[r].y : ((sub == 2) ? raw[r].z : raw[r].w));
                const float4 w = float4(as_type<char4>(word)) * d[r];
                for (uint c = 0u; c < DF2_NCOL; ++c) acc[r][c] += dot(w, xv[c]);
            }
        }
        if (more) {
            for (int r = 0; r < R; ++r) { raw[r] = rawn[r]; d[r] = dn[r]; }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (uint c = 0u; c < DF2_NCOL; ++c) {
            const float v = simd_sum(acc[r][c]);
            if (lane == 0 && row0 + uint(r) < a.rows) y[ulong(c) * a.y_stride + row0 + uint(r)] = v;
        }
    }
}

// ---- Q4_0 fragment-order split-K MMA (simdgroup_half8x8 -> float8x8, 2 row tiles x 8 SG = 256 threads)
kernel void fnx_df2_mma4s(device const uint* qw [[buffer(0)]],
                          device const half* sc [[buffer(1)]],
                          device const half* xh [[buffer(2)]],
                          device float* y       [[buffer(3)]],
                          constant Df2MmArgs& a [[buffer(4)]],
                          uint3 tg    [[threadgroup_position_in_grid]],
                          ushort sgi  [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RT = 2, SG = 8;
    threadgroup float part[SG][RT][2][32];
    const uint nb = a.K / 32u;
    const uint nrt_total = (a.rows + 7u) / 8u;
    const uint rt0 = tg.x * RT;
    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint b0 = nb * uint(sgi) / SG, b1 = nb * (uint(sgi) + 1u) / SG;
    float acc0[RT], acc1[RT];
    for (int r = 0; r < RT; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    device const uint* wp[RT];
    device const half* sp[RT];
    for (int r = 0; r < RT; ++r) {
        const uint rt = min(rt0 + uint(r), nrt_total - 1u);
        wp[r] = qw + (ulong(rt) * nb) * 32ul + lane;
        sp[r] = sc + (ulong(rt) * nb) * 8ul + fm;
    }
    for (uint b = b0; b < b1; b += 2u) {
        const bool two = (b + 1u < b1);
        uint w0[RT], w1[RT];
        half d0[RT], d1[RT];
        for (int r = 0; r < RT; ++r) {
            w0[r] = wp[r][b * 32u]; d0[r] = sp[r][b * 8u];
            w1[r] = two ? wp[r][(b + 1u) * 32u] : 0u;
            d1[r] = two ? sp[r][(b + 1u) * 8u] : half(0.0h);
        }
        for (int h = 0; h < (two ? 2 : 1); ++h) {
            const uint bb = b + uint(h);
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, xh + bb * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B1, xh + bb * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B2, xh + bb * 32u + 16u, a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B3, xh + bb * 32u + 24u, a.x_stride, ulong2(0, 0), true);
            for (int r = 0; r < RT; ++r) {
                const uint w = (h == 0) ? w0[r] : w1[r];
                simdgroup_half8x8 A0, A1, A2, A3;
                A0.thread_elements()[0] = half(int((w >> 0)  & 15u) - 8); A0.thread_elements()[1] = half(int((w >> 4)  & 15u) - 8);
                A1.thread_elements()[0] = half(int((w >> 8)  & 15u) - 8); A1.thread_elements()[1] = half(int((w >> 12) & 15u) - 8);
                A2.thread_elements()[0] = half(int((w >> 16) & 15u) - 8); A2.thread_elements()[1] = half(int((w >> 20) & 15u) - 8);
                A3.thread_elements()[0] = half(int((w >> 24) & 15u) - 8); A3.thread_elements()[1] = half(int((w >> 28) & 15u) - 8);
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C, A0, B0, C);
                simdgroup_multiply_accumulate(C, A1, B1, C);
                simdgroup_multiply_accumulate(C, A2, B2, C);
                simdgroup_multiply_accumulate(C, A3, B3, C);
                const float d = float((h == 0) ? d0[r] : d1[r]);
                acc0[r] = fma(d, C.thread_elements()[0], acc0[r]);
                acc1[r] = fma(d, C.thread_elements()[1], acc1[r]);
            }
        }
    }
    for (int r = 0; r < RT; ++r) { part[sgi][r][0][lane] = acc0[r]; part[sgi][r][1][lane] = acc1[r]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        for (int r = 0; r < RT; ++r) {
            float t0 = 0.0f, t1 = 0.0f;
            for (int g = 0; g < SG; ++g) { t0 += part[g][r][0][lane]; t1 += part[g][r][1][lane]; }
            const uint row = (rt0 + uint(r)) * 8u + fm;
            if (rt0 + uint(r) < nrt_total && row < a.rows) {
                y[ulong(fn) * a.y_stride + row] = t0;
                y[ulong(fn + 1u) * a.y_stride + row] = t1;
            }
        }
    }
}

// ---- Q8_0 fragment-order MMA for the draft LM head (RT=2, SG=4 = 128 threads -> 64 rows/TG)
kernel void fnx_df2_mma8(device const uint2* qw [[buffer(0)]],
                         device const half* sc  [[buffer(1)]],
                         device const half* xh  [[buffer(2)]],
                         device float* y        [[buffer(3)]],
                         constant Df2MmArgs& a  [[buffer(4)]],
                         uint3 tg    [[threadgroup_position_in_grid]],
                         ushort sgi  [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RT = 2, SG = 4;
    const uint nb = a.K / 32u;
    const uint nrt_total = (a.rows + 7u) / 8u;
    const uint rt0 = (tg.x * SG + sgi) * RT;
    if (rt0 >= nrt_total) return;
    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    float acc0[RT], acc1[RT];
    for (int r = 0; r < RT; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    device const uint2* wp[RT];
    device const half* sp[RT];
    for (int r = 0; r < RT; ++r) {
        const uint rt = min(rt0 + uint(r), nrt_total - 1u);
        wp[r] = qw + (ulong(rt) * nb) * 32ul + lane;
        sp[r] = sc + (ulong(rt) * nb) * 8ul + fm;
    }
    uint2 wcur[RT];
    half dcur[RT];
    for (int r = 0; r < RT; ++r) { wcur[r] = wp[r][0]; dcur[r] = sp[r][0]; }
    for (uint b = 0u; b < nb; ++b) {
        uint2 wn[RT];
        half dn[RT];
        const bool more = (b + 1u < nb);
        if (more) {
            for (int r = 0; r < RT; ++r) { wn[r] = wp[r][(b + 1u) * 32u]; dn[r] = sp[r][(b + 1u) * 8u]; }
        }
        simdgroup_half8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xh + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B1, xh + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B2, xh + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B3, xh + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        for (int r = 0; r < RT; ++r) {
            const char4 c0 = as_type<char4>(wcur[r].x), c1 = as_type<char4>(wcur[r].y);
            simdgroup_half8x8 A0, A1, A2, A3;
            A0.thread_elements()[0] = half(c0.x); A0.thread_elements()[1] = half(c0.y);
            A1.thread_elements()[0] = half(c0.z); A1.thread_elements()[1] = half(c0.w);
            A2.thread_elements()[0] = half(c1.x); A2.thread_elements()[1] = half(c1.y);
            A3.thread_elements()[0] = half(c1.z); A3.thread_elements()[1] = half(c1.w);
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(C, A0, B0, C);
            simdgroup_multiply_accumulate(C, A1, B1, C);
            simdgroup_multiply_accumulate(C, A2, B2, C);
            simdgroup_multiply_accumulate(C, A3, B3, C);
            const float d = float(dcur[r]);
            acc0[r] = fma(d, C.thread_elements()[0], acc0[r]);
            acc1[r] = fma(d, C.thread_elements()[1], acc1[r]);
        }
        if (more) {
            for (int r = 0; r < RT; ++r) { wcur[r] = wn[r]; dcur[r] = dn[r]; }
        }
    }
    for (int r = 0; r < RT; ++r) {
        const uint row = (rt0 + uint(r)) * 8u + fm;
        if (rt0 + uint(r) < nrt_total && row < a.rows) {
            y[ulong(fn) * a.y_stride + row] = acc0[r];
            y[ulong(fn + 1u) * a.y_stride + row] = acc1[r];
        }
    }
}

// ---- Top-16 per draft row (2-stage deterministic tie-break)
static inline bool df2_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

kernel void fnx_df2_topk_part(device const float* logits [[buffer(0)]],
                              device float* cval         [[buffer(1)]],
                              device int* cidx           [[buffer(2)]],
                              constant Df2TkArgs& a      [[buffer(3)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort tid  [[thread_index_in_threadgroup]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float vals[4096];
    threadgroup float wv[8];
    threadgroup int wi[8];
    const int row = int(tg.x), blk = int(tg.y), n = a.n;
    const int cs = (n + DF2_TOPB - 1) / DF2_TOPB;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    for (int i = int(tid); i < cs; i += 256) vals[i] = (c0 + i < c1) ? logits[row * n + c0 + i] : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < DF2_TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = int(tid); i < cs; i += 256)
            if (df2_better(vals[i], i, bv, bi)) { bv = vals[i]; bi = i; }
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[sg] = bv; wi[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (df2_better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const int o = (row * DF2_TOPB + blk) * DF2_TOPK + k;
            cval[o] = v;
            cidx[o] = (v == -INFINITY) ? -1 : (c0 + ix);
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void fnx_df2_topk_merge(device const float* cval [[buffer(0)]],
                               device const int* cidx   [[buffer(1)]],
                               device const int* vmap   [[buffer(2)]],
                               device float* val        [[buffer(3)]],
                               device int* tok          [[buffer(4)]],
                               constant Df2TkMArgs& a   [[buffer(5)]],
                               uint3 tg    [[threadgroup_position_in_grid]],
                               ushort tid  [[thread_index_in_threadgroup]],
                               ushort sg   [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NC = DF2_TOPB * DF2_TOPK;
    threadgroup float sv[NC];
    threadgroup int si[NC];
    threadgroup float wv[8];
    threadgroup int wi[8], wp[8];
    const int row = int(tg.x);
    for (int i = int(tid); i < NC; i += 256) { sv[i] = cval[row * NC + i]; si[i] = cidx[row * NC + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < DF2_TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = int(tid); i < NC; i += 256)
            if (si[i] >= 0 && df2_better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            const int op = simd_shuffle_xor(bp, o);
            if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { wv[sg] = bv; wi[sg] = bi; wp[sg] = bp; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (df2_better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            if (p >= 0) si[p] = -1;
            val[row * DF2_TOPK + k] = v;
            tok[row * DF2_TOPK + k] = (p >= 0) ? (a.use_map ? vmap[ix] : ix) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Candidate Selector Left-to-Right Walk (BF16 & Q4_0 codebooks)
static inline float df2_bf16f(ushort h) { return as_type<float>(uint(h) << 16); }

kernel void fnx_df2_select_bf16(device const float* hp      [[buffer(0)]],
                                device const float* unary   [[buffer(1)]],
                                device const int* tok       [[buffer(2)]],
                                device const ushort* pred   [[buffer(3)]],
                                device const ushort* succ   [[buffer(4)]],
                                device const int* anchor    [[buffer(5)]],
                                device int* out_tok         [[buffer(6)]],
                                device float* out_prob      [[buffer(7)]],
                                constant Df2SelArgs& a      [[buffer(8)]],
                                ushort tid  [[thread_index_in_threadgroup]],
                                ushort w    [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[DF2_TOPK];
    threadgroup int prev;
    threadgroup int alt_prev;
    threadgroup int do_alt;
    if (tid == 0) { prev = anchor[0]; alt_prev = anchor[0]; do_alt = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pass 1: primary greedy walk + top-2/top-3 runner-up candidates & probs at every step
    for (uint i = 0; i < a.rows; ++i) {
        vp[tid] = df2_bf16f(pred[uint(prev) * a.rank + tid]) * hp[i * a.rank + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
            const int t = tok[i * DF2_TOPK + uint(j)];
            const uint4 raw = *(device const uint4*)(succ + uint(t) * a.rank + uint(lane) * 8u);
            const uint u[4] = {raw.x, raw.y, raw.z, raw.w};
            float acc = 0.0f;
            for (int e = 0; e < 4; ++e) {
                acc = fma(as_type<float>(u[e] << 16), vp[lane * 8u + uint(e * 2)], acc);
                acc = fma(as_type<float>(u[e] & 0xffff0000u), vp[lane * 8u + uint(e * 2 + 1)], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0) sc[j] = unary[i * DF2_TOPK + uint(j)] + acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int b0 = 0, b1 = 1, b2 = 2;
            float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY;
            for (int j = 0; j < DF2_TOPK; ++j) {
                const float v = sc[j];
                if (v > v0)      { v2 = v1; b2 = b1; v1 = v0; b1 = b0; v0 = v; b0 = j; }
                else if (v > v1) { v2 = v1; b2 = b1; v1 = v; b1 = j; }
                else if (v > v2) { v2 = v; b2 = j; }
            }
            float z = 0.0f;
            for (int j = 0; j < DF2_TOPK; ++j) z += exp(sc[j] - v0);
            const float inv_z = 1.0f / z;
            out_tok[i]       = tok[i * DF2_TOPK + uint(b0)];
            out_prob[i]      = inv_z;
            out_tok[8u + i]  = tok[i * DF2_TOPK + uint(b1)];
            out_prob[8u + i] = exp(v1 - v0) * inv_z;
            out_tok[16u + i] = tok[i * DF2_TOPK + uint(b2)];
            out_prob[16u + i]= exp(v2 - v0) * inv_z;
            prev = out_tok[i];
            if (i == 0u) {
                alt_prev = out_tok[8u];
                out_tok[24u] = alt_prev;
                out_prob[24u] = out_prob[8u];
                do_alt = (out_prob[8u] >= 0.04f && a.rows > 1u) ? 1 : 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Pass 2: conditioned secondary branch starting from alt2[0] (up to 3 extra tokens)
    if (do_alt != 0) {
        if (tid == 0) prev = alt_prev;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint lim = min(a.rows, 4u);
        for (uint i = 1u; i < lim; ++i) {
            vp[tid] = df2_bf16f(pred[uint(prev) * a.rank + tid]) * hp[i * a.rank + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
                const int t = tok[i * DF2_TOPK + uint(j)];
                const uint4 raw = *(device const uint4*)(succ + uint(t) * a.rank + uint(lane) * 8u);
                const uint u[4] = {raw.x, raw.y, raw.z, raw.w};
                float acc = 0.0f;
                for (int e = 0; e < 4; ++e) {
                    acc = fma(as_type<float>(u[e] << 16), vp[lane * 8u + uint(e * 2)], acc);
                    acc = fma(as_type<float>(u[e] & 0xffff0000u), vp[lane * 8u + uint(e * 2 + 1)], acc);
                }
                acc = simd_sum(acc);
                if (lane == 0) sc[j] = unary[i * DF2_TOPK + uint(j)] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int bj = 0;
                float bv = sc[0];
                for (int j = 1; j < DF2_TOPK; ++j) if (sc[j] > bv) { bv = sc[j]; bj = j; }
                float z = 0.0f;
                for (int j = 0; j < DF2_TOPK; ++j) z += exp(sc[j] - bv);
                out_tok[24u + i]  = tok[i * DF2_TOPK + uint(bj)];
                out_prob[24u + i] = 1.0f / z;
                prev = out_tok[24u + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline float df2_q4_0_val(device const uchar* row, uint e) {
    device const uchar* b = row + (e >> 5) * 18u;
    const float d = float(*(device const half*)b);
    const uint j = e & 31u;
    const uint q = (j < 16u) ? (b[2u + j] & 15u) : (b[2u + j - 16u] >> 4);
    return d * (float(q) - 8.0f);
}

kernel void fnx_df2_select_q4(device const float* hp    [[buffer(0)]],
                              device const float* unary [[buffer(1)]],
                              device const int* tok     [[buffer(2)]],
                              device const uchar* pred  [[buffer(3)]],
                              device const uchar* succ  [[buffer(4)]],
                              device const int* anchor  [[buffer(5)]],
                              device int* out_tok       [[buffer(6)]],
                              device float* out_prob    [[buffer(7)]],
                              constant Df2SelArgs& a    [[buffer(8)]],
                              ushort tid  [[thread_index_in_threadgroup]],
                              ushort w    [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[DF2_TOPK];
    threadgroup int prev;
    threadgroup int alt_prev;
    threadgroup int do_alt;
    const uint rowb = (a.rank / 32u) * 18u;
    if (tid == 0) { prev = anchor[0]; alt_prev = anchor[0]; do_alt = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < a.rows; ++i) {
        vp[tid] = df2_q4_0_val(pred + uint(prev) * rowb, tid) * hp[i * a.rank + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
            const int t = tok[i * DF2_TOPK + uint(j)];
            device const uchar* row = succ + uint(t) * rowb;
            float acc = 0.0f;
            for (int e = 0; e < 8; ++e) acc = fma(df2_q4_0_val(row, lane * 8u + uint(e)), vp[lane * 8u + uint(e)], acc);
            acc = simd_sum(acc);
            if (lane == 0) sc[j] = unary[i * DF2_TOPK + uint(j)] + acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int b0 = 0, b1 = 1, b2 = 2;
            float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY;
            for (int j = 0; j < DF2_TOPK; ++j) {
                const float v = sc[j];
                if (v > v0)      { v2 = v1; b2 = b1; v1 = v0; b1 = b0; v0 = v; b0 = j; }
                else if (v > v1) { v2 = v1; b2 = b1; v1 = v; b1 = j; }
                else if (v > v2) { v2 = v; b2 = j; }
            }
            float z = 0.0f;
            for (int j = 0; j < DF2_TOPK; ++j) z += exp(sc[j] - v0);
            const float inv_z = 1.0f / z;
            out_tok[i]        = tok[i * DF2_TOPK + uint(b0)];
            out_prob[i]       = inv_z;
            out_tok[8u + i]   = tok[i * DF2_TOPK + uint(b1)];
            out_prob[8u + i]  = exp(v1 - v0) * inv_z;
            out_tok[16u + i]  = tok[i * DF2_TOPK + uint(b2)];
            out_prob[16u + i] = exp(v2 - v0) * inv_z;
            prev = out_tok[i];
            if (i == 0u) {
                alt_prev = out_tok[8u];
                out_tok[24u] = alt_prev;
                out_prob[24u] = out_prob[8u];
                do_alt = (out_prob[8u] >= 0.04f && a.rows > 1u) ? 1 : 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (do_alt != 0) {
        if (tid == 0) prev = alt_prev;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint lim = min(a.rows, 4u);
        for (uint i = 1u; i < lim; ++i) {
            vp[tid] = df2_q4_0_val(pred + uint(prev) * rowb, tid) * hp[i * a.rank + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
                const int t = tok[i * DF2_TOPK + uint(j)];
                device const uchar* row = succ + uint(t) * rowb;
                float acc = 0.0f;
                for (int e = 0; e < 8; ++e) acc = fma(df2_q4_0_val(row, lane * 8u + uint(e)), vp[lane * 8u + uint(e)], acc);
                acc = simd_sum(acc);
                if (lane == 0) sc[j] = unary[i * DF2_TOPK + uint(j)] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int bj = 0;
                float bv = sc[0];
                for (int j = 1; j < DF2_TOPK; ++j) if (sc[j] > bv) { bv = sc[j]; bj = j; }
                float z = 0.0f;
                for (int j = 0; j < DF2_TOPK; ++j) z += exp(sc[j] - bv);
                out_tok[24u + i]  = tok[i * DF2_TOPK + uint(bj)];
                out_prob[24u + i] = 1.0f / z;
                prev = out_tok[24u + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
