#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "flashnext_grids.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Metal 4.0 (MTLLanguageVersion4_0) Flash-Next Chunked Prefill Kernels
// Powered by Apple's MetalPerformancePrimitives matmul2d (Apple7+ on macOS 26.0+):
//   1. FP16->FP32 MPP GEMM (fnx_mpp_*) for dense projections (paired with 8-row/TG fnx_dq_f16).
//   2. Fused grouped MoE Prefill Gate+Up+SwiGLU (fnx_m4_moe_gu_pf_*):
//      NR0=32, NR1=32 (2x16), NK=32, 128 threads, reads FP16 pf_.xh, <=10.3 KB TG mem -> 3 TGs/core!
//   3. Fused grouped MoE Prefill Down+Weight (fnx_m4_moe_down_pf_*):
//      NR0=64, NR1=32 (2x16), NK=32, 128 threads, TG-cached IQ4 LUT, <=7.2 KB TG mem -> 4 TGs/core!

#define FNX_F32      0
#define FNX_F16      1
#define FNX_Q4_0     2
#define FNX_Q4_1     3
#define FNX_Q5_0     6
#define FNX_Q5_1     7
#define FNX_Q8_0     8
#define FNX_Q2_K    10
#define FNX_Q3_K    11
#define FNX_Q4_K    12
#define FNX_Q5_K    13
#define FNX_Q6_K    14
#define FNX_IQ2_XXS 16
#define FNX_IQ2_XS  17
#define FNX_IQ3_XXS 18
#define FNX_IQ4_NL  20
#define FNX_IQ3_S   21
#define FNX_IQ2_S   22
#define FNX_IQ4_XS  23
#define FNX_BF16    30
#define FNX_Q2_0    42

constant bool FNX_ARENA_C   [[function_constant(1)]];
constant bool FNX_MOE_H16_C [[function_constant(2)]];
constant bool kArena   = is_function_constant_defined(FNX_ARENA_C)   && FNX_ARENA_C;
constant bool kMoeH16  = is_function_constant_defined(FNX_MOE_H16_C) && FNX_MOE_H16_C;

struct FnxMppArgs {
    int M;
    int N;
    int K;
    int pad;
};

struct FnxMoeArgs {
    ulong gate_off;
    ulong up_off;
    ulong down_off;
    ulong gu_stride;
    ulong d_stride;
    uint gu_row;
    uint d_row;
    uint n_embd;
    uint n_ff;
    uint n_tok;
    uint topk;
    uint n_expert;
    uint gx_gu;
    uint gx_dn;
    uint hc;
    float eps;
};

#define PF_NG      0
#define PF_IGU     4
#define PF_IDN     8
#define PF_GEXP    16
#define PF_GSTART  (PF_GEXP + 512)
#define PF_ETOK    (PF_GSTART + 516)
#define PF_EW      (PF_ETOK + 32768)
#define PF_TOKENT  (PF_EW + 32768)

static inline device const uchar* fnx_arena_slot(uint v, device const uchar* W0, device const uchar* W1,
                                                 device const uchar* W2, device const uchar* W3) {
    const uint c = v >> 28;
    device const uchar* b = (c == 0u) ? W0 : ((c == 1u) ? W1 : ((c == 2u) ? W2 : W3));
    return b + ulong(v & 0x0FFFFFFFu) * 16384ul;
}

static inline uint m4_rd_u32_u16(device const uchar* p) {
    device const ushort* s = (device const ushort*)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}

static inline float m4_rd_f16(device const uchar* p) {
    return float(*(device const half*)p);
}

static inline half4 m4_signed4_h4(uint g, uint s) {
    const half4 hv = half4(as_type<uchar4>(g));
    const bool4 neg = bool4((s & 1u) != 0u, (s & 2u) != 0u, (s & 4u) != 0u, (s & 8u) != 0u);
    return select(hv, -hv, neg);
}

static inline void m4_scale_min_k4(int j, device const uchar* sc, thread uint& d, thread uint& m) {
    if (j < 4) {
        d = uint(sc[j] & 63u);
        m = uint(sc[j + 4] & 63u);
    } else {
        d = uint((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        m = uint((sc[j + 4] >> 4)    | ((sc[j] >> 6) << 4));
    }
}

// =================================================================================================
// Threadgroup-Cached LUT Metadata (eliminates Apple7 constant-cache divergent serialization!)
// =================================================================================================
template <int F> struct M4Tab { enum { SZ = 1 }; };
template <> struct M4Tab<FNX_IQ4_NL>  { enum { SZ = 256 }; };
template <> struct M4Tab<FNX_IQ4_XS>  { enum { SZ = 256 }; };
template <> struct M4Tab<FNX_IQ3_XXS> { enum { SZ = 288 }; };  // 256 grid + 32 signs
template <> struct M4Tab<FNX_IQ3_S>   { enum { SZ = 512 }; };
template <> struct M4Tab<FNX_IQ2_XXS> { enum { SZ = 544 }; };  // 512 grid + 32 signs
template <> struct M4Tab<FNX_IQ2_XS>  { enum { SZ = 1056 }; }; // 1024 grid + 32 signs
template <> struct M4Tab<FNX_IQ2_S>   { enum { SZ = 2048 }; };

static inline void m4_load_signs(threadgroup uint* tab, int off, ushort tid, ushort nth) {
    threadgroup uchar* dst = (threadgroup uchar*)(tab + off);
    for (int i = tid; i < 128; i += nth) dst[i] = ksigns_iq2xs[i];
}

template <int F>
static inline void m4_load_tab(threadgroup uint*, ushort, ushort) {}

template <> inline void m4_load_tab<FNX_IQ4_NL>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth) {
        tab[i] = as_type<uint>(half2(half(kvalues_iq4nl[i & 15]), half(kvalues_iq4nl[i >> 4])));
    }
}
template <> inline void m4_load_tab<FNX_IQ4_XS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth) {
        tab[i] = as_type<uint>(half2(half(kvalues_iq4nl[i & 15]), half(kvalues_iq4nl[i >> 4])));
    }
}
template <> inline void m4_load_tab<FNX_IQ3_XXS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth) tab[i] = iq3xxs_grid[i];
    m4_load_signs(tab, 256, tid, nth);
}
template <> inline void m4_load_tab<FNX_IQ3_S>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 512; i += nth) tab[i] = iq3s_grid[i];
}
template <> inline void m4_load_tab<FNX_IQ2_XXS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth) {
        ulong g = iq2xxs_grid[i];
        tab[2 * i] = uint(g);
        tab[2 * i + 1] = uint(g >> 32);
    }
    m4_load_signs(tab, 512, tid, nth);
}
template <> inline void m4_load_tab<FNX_IQ2_XS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 512; i += nth) {
        ulong g = iq2xs_grid[i];
        tab[2 * i] = uint(g);
        tab[2 * i + 1] = uint(g >> 32);
    }
    m4_load_signs(tab, 1024, tid, nth);
}
template <> inline void m4_load_tab<FNX_IQ2_S>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 1024; i += nth) {
        ulong g = iq2s_grid[i];
        tab[2 * i] = uint(g);
        tab[2 * i + 1] = uint(g >> 32);
    }
}

// =================================================================================================
// Unified Register-Only 16-Element Dequantizer Using TG-Cached LUTs
// =================================================================================================
template <int F> struct M4Dec16;

template <> struct M4Dec16<FNX_F32> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const packed_float4* p = (device const packed_float4*)(row + ulong(u16) * 64ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = half4(float4(p[j]));
    }
};

template <> struct M4Dec16<FNX_F16> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const packed_half4* p = (device const packed_half4*)(row + ulong(u16) * 32ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = half4(p[j]);
    }
};

template <> struct M4Dec16<FNX_BF16> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const packed_ushort4* p = (device const packed_ushort4*)(row + ulong(u16) * 32ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = half4(as_type<float4>(uint4(ushort4(p[j])) << 16));
    }
};

template <> struct M4Dec16<FNX_Q8_0> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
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

template <> struct M4Dec16<FNX_Q4_0> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 1) * 18ul;
        const half d = *(device const half*)b;
        const uint sh = (u16 & 1u) ? 4u : 0u;
        device const ushort* p = (device const ushort*)(b + 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            out[j] = (half4(as_type<uchar4>((w32 >> sh) & 0x0F0F0F0Fu)) - 8.0h) * d;
        }
    }
};

template <> struct M4Dec16<FNX_Q4_1> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 1) * 20ul;
        const half d = *(device const half*)b;
        const half m = *(device const half*)(b + 2);
        const uint sh = (u16 & 1u) ? 4u : 0u;
        device const ushort* p = (device const ushort*)(b + 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            out[j] = fma(half4(as_type<uchar4>((w32 >> sh) & 0x0F0F0F0Fu)), d, m);
        }
    }
};

template <> struct M4Dec16<FNX_Q5_0> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 1) * 22ul;
        const half d = *(device const half*)b;
        const uint hb = m4_rd_u32_u16(b + 2);
        const uint hi = u16 & 1u;
        const uint sh = hi ? 4u : 0u;
        const uint hbase = hi ? 16u : 0u;
        device const ushort* p = (device const ushort*)(b + 6);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            const uchar4 q4 = as_type<uchar4>((w32 >> sh) & 0x0F0F0F0Fu);
            const uint j0 = hbase + uint(4 * j);
            out[j] = (half4(
                half(int(q4.x) | int(((hb >> (j0 + 0u)) & 1u) << 4)),
                half(int(q4.y) | int(((hb >> (j0 + 1u)) & 1u) << 4)),
                half(int(q4.z) | int(((hb >> (j0 + 2u)) & 1u) << 4)),
                half(int(q4.w) | int(((hb >> (j0 + 3u)) & 1u) << 4))
            ) - 16.0h) * d;
        }
    }
};

template <> struct M4Dec16<FNX_Q5_1> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 1) * 24ul;
        const half d = *(device const half*)b;
        const half m = *(device const half*)(b + 2);
        const uint hb = m4_rd_u32_u16(b + 4);
        const uint hi = u16 & 1u;
        const uint sh = hi ? 4u : 0u;
        const uint hbase = hi ? 16u : 0u;
        device const ushort* p = (device const ushort*)(b + 8);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            const uchar4 q4 = as_type<uchar4>((w32 >> sh) & 0x0F0F0F0Fu);
            const uint j0 = hbase + uint(4 * j);
            out[j] = fma(half4(
                half(int(q4.x) | int(((hb >> (j0 + 0u)) & 1u) << 4)),
                half(int(q4.y) | int(((hb >> (j0 + 1u)) & 1u) << 4)),
                half(int(q4.z) | int(((hb >> (j0 + 2u)) & 1u) << 4)),
                half(int(q4.w) | int(((hb >> (j0 + 3u)) & 1u) << 4))
            ), d, m);
        }
    }
};

template <> struct M4Dec16<FNX_Q2_0> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 2) * 18ul;
        const half d = *(device const half*)b;
        device const ushort* p = (device const ushort*)(b + 2u + 4u * (u16 & 3u));
        const ushort a = p[0], c = p[1];
        out[0] = (half4(half(a & 3u), half((a >> 2) & 3u), half((a >> 4) & 3u), half((a >> 6) & 3u)) - 1.0h) * d;
        out[1] = (half4(half((a >> 8) & 3u), half((a >> 10) & 3u), half((a >> 12) & 3u), half(a >> 14)) - 1.0h) * d;
        out[2] = (half4(half(c & 3u), half((c >> 2) & 3u), half((c >> 4) & 3u), half((c >> 6) & 3u)) - 1.0h) * d;
        out[3] = (half4(half((c >> 8) & 3u), half((c >> 10) & 3u), half((c >> 12) & 3u), half(c >> 14)) - 1.0h) * d;
    }
};

template <> struct M4Dec16<FNX_IQ4_NL> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u16 >> 1) * 18ul;
        const half d = *(device const half*)b;
        const bool hi = (u16 & 1u) != 0u;
        device const ushort* p = (device const ushort*)(b + 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort v0 = p[2 * j], v1 = p[2 * j + 1];
            const half2 a0 = as_type<half2>(tab[v0 & 255u]);
            const half2 a1 = as_type<half2>(tab[v0 >> 8]);
            const half2 a2 = as_type<half2>(tab[v1 & 255u]);
            const half2 a3 = as_type<half2>(tab[v1 >> 8]);
            out[j] = (hi ? half4(a0.y, a1.y, a2.y, a3.y) : half4(a0.x, a1.x, a2.x, a3.x)) * d;
        }
    }
};

template <> struct M4Dec16<FNX_IQ4_XS> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u16 >> 4) * 136ul;
        const uint ui = (u16 >> 1) & 7u;
        const bool hi = (u16 & 1u) != 0u;
        const uint sh2 = *(device const ushort*)(b + 2);
        const int ls = int((b[4u + (ui >> 1)] >> (4u * (ui & 1u))) & 15u) | int(((sh2 >> (2u * ui)) & 3u) << 4);
        const half dl = half(m4_rd_f16(b) * float(ls - 32));
        device const uint2* p = (device const uint2*)(b + 8u + 16u * ui);
        const uint2 p0 = p[0], p1 = p[1];
        const uint ws[4] = {p0.x, p0.y, p1.x, p1.y};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w = ws[j];
            const half2 a0 = as_type<half2>(tab[w & 255u]);
            const half2 a1 = as_type<half2>(tab[(w >> 8) & 255u]);
            const half2 a2 = as_type<half2>(tab[(w >> 16) & 255u]);
            const half2 a3 = as_type<half2>(tab[w >> 24]);
            out[j] = (hi ? half4(a0.y, a1.y, a2.y, a3.y) : half4(a0.x, a1.x, a2.x, a3.x)) * dl;
        }
    }
};

template <> struct M4Dec16<FNX_IQ2_XXS> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u16 >> 4) * 66ul;
        const uint ui = u16 & 15u;
        const uint ib = ui >> 1, h = ui & 1u;
        const uint a0 = m4_rd_u32_u16(b + 2u + 8u * ib);
        const uint a1 = m4_rd_u32_u16(b + 2u + 8u * ib + 4u);
        const half db = half(m4_rd_f16(b) * (0.5f + float(a1 >> 28)) * 0.25f);
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 512);
        #pragma unroll
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            const uint l = 2u * h + l2;
            const uint idx = (a0 >> (8u * l)) & 255u;
            const uint s = uint(signs[(a1 >> (7u * l)) & 127u]);
            out[2u * l2]      = m4_signed4_h4(tab[2u * idx],      s)      * db;
            out[2u * l2 + 1u] = m4_signed4_h4(tab[2u * idx + 1u], s >> 4) * db;
        }
    }
};

template <> struct M4Dec16<FNX_IQ2_XS> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u16 >> 4) * 74ul;
        const uint ui = u16 & 15u;
        const uint ib = ui >> 1, h = ui & 1u;
        const uint sc = uint(b[66u + ib]);
        const half db = half(m4_rd_f16(b) * (0.5f + float((sc >> (4u * h)) & 15u)) * 0.25f);
        device const ushort* qs = (device const ushort*)(b + 2);
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 1024);
        #pragma unroll
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            const uint v = uint(qs[4u * ib + 2u * h + l2]);
            const uint idx = v & 511u;
            const uint s = uint(signs[v >> 9]);
            out[2u * l2]      = m4_signed4_h4(tab[2u * idx],      s)      * db;
            out[2u * l2 + 1u] = m4_signed4_h4(tab[2u * idx + 1u], s >> 4) * db;
        }
    }
};

template <> struct M4Dec16<FNX_IQ2_S> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u16 >> 4) * 82ul;
        const uint ui = u16 & 15u;
        const uint ib = ui >> 1, h = ui & 1u;
        const uint qh = uint(b[66u + ib]);
        const uint sc = uint(b[74u + ib]);
        const half db = half(m4_rd_f16(b) * (0.5f + float((sc >> (4u * h)) & 15u)) * 0.25f);
        const uint q2 = uint(*(device const ushort*)(b + 2u + 4u * ib + 2u * h));
        const uint s2 = uint(*(device const ushort*)(b + 34u + 4u * ib + 2u * h));
        #pragma unroll
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            const uint l = 2u * h + l2;
            const uint idx = ((q2 >> (8u * l2)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
            const uint s = (s2 >> (8u * l2)) & 255u;
            out[2u * l2]      = m4_signed4_h4(tab[2u * idx],      s)      * db;
            out[2u * l2 + 1u] = m4_signed4_h4(tab[2u * idx + 1u], s >> 4) * db;
        }
    }
};

template <> struct M4Dec16<FNX_IQ3_XXS> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u16 >> 4) * 98ul;
        const uint ui = u16 & 15u;
        const uint ib = ui >> 1, h = ui & 1u;
        const uint aux = m4_rd_u32_u16(b + 2u + 64u + 4u * ib);
        const half db = half(m4_rd_f16(b) * (0.5f + float(aux >> 28)) * 0.5f);
        const uint q4 = m4_rd_u32_u16(b + 2u + 8u * ib + 4u * h);
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 256);
        #pragma unroll
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            const uint l = 2u * h + l2;
            const uint s = uint(signs[(aux >> (7u * l)) & 127u]);
            out[2u * l2]      = m4_signed4_h4(tab[(q4 >> (16u * l2)) & 255u],       s)      * db;
            out[2u * l2 + 1u] = m4_signed4_h4(tab[(q4 >> (16u * l2 + 8u)) & 255u],  s >> 4) * db;
        }
    }
};

template <> struct M4Dec16<FNX_IQ3_S> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u16 >> 4) * 110ul;
        const uint ui = u16 & 15u;
        const uint ib = ui >> 1, h = ui & 1u;
        const uint qh = uint(b[66u + ib]);
        const uint sc = uint(b[106u + (ib >> 1)]);
        const half db = half(m4_rd_f16(b) * float(1u + 2u * ((sc >> (4u * (ib & 1u))) & 15u)));
        const uint q4 = m4_rd_u32_u16(b + 2u + 8u * ib + 4u * h);
        const uint s2 = uint(*(device const ushort*)(b + 74u + 4u * ib + 2u * h));
        #pragma unroll
        for (uint l2 = 0u; l2 < 2u; ++l2) {
            const uint l = 2u * h + l2;
            const uint i1 = ((q4 >> (16u * l2)) & 255u)       | ((qh << (8u - 2u * l)) & 256u);
            const uint i2 = ((q4 >> (16u * l2 + 8u)) & 255u)  | ((qh << (7u - 2u * l)) & 256u);
            const uint s = (s2 >> (8u * l2)) & 255u;
            out[2u * l2]      = m4_signed4_h4(tab[i1], s)      * db;
            out[2u * l2 + 1u] = m4_signed4_h4(tab[i2], s >> 4) * db;
        }
    }
};

static inline int m4_scale_k3(uint s_idx, device const uchar* sc) {
    const uint q4 = s_idx >> 2;
    const uint r4 = s_idx & 3u;
    const uint lo = (s_idx < 8u) ? (uint(sc[s_idx]) & 0x0Fu) : (uint(sc[s_idx - 8u]) >> 4);
    const uint hi = (uint(sc[8u + r4]) >> (2u * q4)) & 3u;
    return int(lo | (hi << 4)) - 32;
}

template <> struct M4Dec16<FNX_Q2_K> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 4) * 84ul;
        const uint ui = (u16 >> 1) & 7u;
        const uint half16 = u16 & 1u;
        const uint h = ui >> 2;
        const uint sh = (ui & 3u) * 2u;
        const uint sc = uint(b[2u * ui + half16]);
        const half ds = half(m4_rd_f16(b + 80) * float(sc & 0x0Fu));
        const half ms = half(-m4_rd_f16(b + 82) * float(sc >> 4));
        device const ushort* qp = (device const ushort*)(b + 16u + 32u * h + 16u * half16);
        const ushort4 q0 = ushort4(*(device const packed_ushort4*)qp);
        const ushort4 q1 = ushort4(*(device const packed_ushort4*)(qp + 4u));
        const uint qv[4] = {
            uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
            uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j] = fma(half4(as_type<uchar4>((qv[j] >> sh) & 0x03030303u)), ds, ms);
        }
    }
};

template <> struct M4Dec16<FNX_Q3_K> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 4) * 110ul;
        const uint ui = (u16 >> 1) & 7u;
        const uint half16 = u16 & 1u;
        const uint h = ui >> 2;
        const uint sh = (ui & 3u) * 2u;
        const half ds = half(m4_rd_f16(b + 108) * float(m4_scale_k3(2u * ui + half16, b + 96)));
        device const ushort* hm = (device const ushort*)(b + 16u * half16);
        device const ushort* qp = (device const ushort*)(b + 32u + 32u * h + 16u * half16);
        const ushort4 h0 = ushort4(*(device const packed_ushort4*)hm);
        const ushort4 h1 = ushort4(*(device const packed_ushort4*)(hm + 4u));
        const ushort4 q0 = ushort4(*(device const packed_ushort4*)qp);
        const ushort4 q1 = ushort4(*(device const packed_ushort4*)(qp + 4u));
        const uint hv[4] = {
            uint(h0.x) | (uint(h0.y) << 16), uint(h0.z) | (uint(h0.w) << 16),
            uint(h1.x) | (uint(h1.y) << 16), uint(h1.z) | (uint(h1.w) << 16)
        };
        const uint qv[4] = {
            uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
            uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16)
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint qlo = (qv[j] >> sh) & 0x03030303u;
            const uint qhi = ((hv[j] >> ui) & 0x01010101u) << 2;
            out[j] = (half4(as_type<uchar4>(qlo | qhi)) - 4.0h) * ds;
        }
    }
};

template <> struct M4Dec16<FNX_Q4_K> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 4) * 144ul;
        const uint ui = (u16 >> 1) & 7u;
        const uint half16 = u16 & 1u;
        const uint c = ui >> 1, hi = ui & 1u;
        uint su, mu;
        m4_scale_min_k4(int(ui), b + 4, su, mu);
        const half ds = half(m4_rd_f16(b) * float(su));
        const half ms = half(-m4_rd_f16(b + 2) * float(mu));
        const uint4 q = *(device const uint4*)(b + 16u + 32u * c + 16u * half16);
        const uint qv[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uchar4 qb = as_type<uchar4>(hi ? ((qv[j] >> 4) & 0x0F0F0F0Fu) : (qv[j] & 0x0F0F0F0Fu));
            out[j] = fma(half4(qb), ds, ms);
        }
    }
};

template <> struct M4Dec16<FNX_Q5_K> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 4) * 176ul;
        const uint ui = (u16 >> 1) & 7u;
        const uint half16 = u16 & 1u;
        const uint c = ui >> 1, hi = ui & 1u;
        uint su, mu;
        m4_scale_min_k4(int(ui), b + 4, su, mu);
        const half ds = half(m4_rd_f16(b) * float(su));
        const half ms = half(-m4_rd_f16(b + 2) * float(mu));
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

template <> struct M4Dec16<FNX_Q6_K> {
    static inline void decode(device const uchar* row, uint u16, thread half4 (&out)[4], threadgroup const uint*) {
        device const uchar* b = row + ulong(u16 >> 4) * 210ul;
        const uint ui = (u16 >> 1) & 7u;
        const uint half16 = u16 & 1u;
        const uint h = ui >> 2, qid = ui & 3u;
        device const ushort* ql = (device const ushort*)(b + 64u * h + ((qid & 1u) ? 32u : 0u) + 16u * half16);
        device const ushort* qh = (device const ushort*)(b + 128u + 32u * h + 16u * half16);
        device const char*   sc = (device const char*)(b + 192u + 8u * h);
        const half ds = half(m4_rd_f16(b + 208) * float(sc[2u * qid + half16]));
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

static inline void m4_scale_min_k4_u32(uint ui, uint sc0, uint sc1, uint sc2, thread uint& d, thread uint& m) {
    if (ui < 4u) {
        const uint sh = ui << 3;
        d = (sc0 >> sh) & 63u;
        m = (sc1 >> sh) & 63u;
    } else {
        const uint k = (ui - 4u) << 3;
        d = ((sc2 >> k) & 15u) | (((sc0 >> (k + 6u)) & 3u) << 4);
        m = ((sc2 >> (k + 4u)) & 15u) | (((sc1 >> (k + 6u)) & 3u) << 4);
    }
}

// =================================================================================================
// 1. Direct Zero-Barrier Small-ne Helper for MoE Down (128 threads = 32 groups x 4 lanes x 2 rows = 64 rows/TG)
// =================================================================================================
template <int F, int NT>
static inline void m4_moe_dn_small(device const uchar* E, device const uchar* h_raw, device float* ye,
                                   device const int* plan, int c, uint row_base, ushort tid,
                                   constant FnxMoeArgs& a, threadgroup const uint* tab) {
    const uint grp = uint(tid) >> 2;
    const uint li  = uint(tid) & 3u;
    const uint r0 = row_base + grp * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= a.n_embd) return;
    const uint r1c = min(r1, a.n_embd - 1u);
    device const uchar* d0 = E + a.down_off + ulong(r0)  * a.d_row;
    device const uchar* d1 = E + a.down_off + ulong(r1c) * a.d_row;
    float a0[NT], a1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    device const float* hf = (device const float*)h_raw;
    device const half*  hh = (device const half*)h_raw;
    const uint U16 = a.n_ff >> 4;
    for (uint u16 = li; u16 < U16; u16 += 4u) {
        float4 xv[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (kMoeH16) {
                device const half4* xp = (device const half4*)(hh + uint(c + t) * a.n_ff + u16 * 16u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) xv[t][j] = float4(xp[j]);
            } else {
                device const float4* xp = (device const float4*)(hf + uint(c + t) * a.n_ff + u16 * 16u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) xv[t][j] = xp[j];
            }
        }
        half4 w[4];
        M4Dec16<F>::decode(d0, u16, w, tab);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            a0[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
        M4Dec16<F>::decode(d1, u16, w, tab);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            a1[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        a0[t] += simd_shuffle_xor(a0[t], 2); a0[t] += simd_shuffle_xor(a0[t], 1);
        a1[t] += simd_shuffle_xor(a1[t], 2); a1[t] += simd_shuffle_xor(a1[t], 1);
        if (li == 0u) {
            const float ew = as_type<float>(plan[PF_EW + c + t]);
            ye[uint(c + t) * a.n_embd + r0] = ew * a0[t];
            if (r1 < a.n_embd) ye[uint(c + t) * a.n_embd + r1] = ew * a1[t];
        }
    }
}

// =================================================================================================
// 2. Metal 4 MPP Grouped MoE Prefill Down+Weight: NR0=64, NR1=32 (2x16), NK=32, 128 threads
//    6 KB TGSRAM (5 TGs/core!), superblock-hoisted Q4_K/Q5_K (16x fewer scale/qh reads, 16B uint4 FP16 h!)
// =================================================================================================
template <int F>
kernel void fnx_m4_moe_down_pf_t(device const uchar* W0    [[buffer(0)]],
                                 device const uchar* h_raw [[buffer(1)]],
                                 device float* ye          [[buffer(2)]],
                                 device const int* plan    [[buffer(3)]],
                                 constant FnxMoeArgs& a    [[buffer(4)]],
                                 device const uint* smap   [[buffer(5), function_constant(kArena)]],
                                 device const uchar* W1    [[buffer(6), function_constant(kArena)]],
                                 device const uchar* W2    [[buffer(7), function_constant(kArena)]],
                                 device const uchar* W3    [[buffer(8), function_constant(kArena)]],
                                 uint3 tg   [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[M4Tab<F>::SZ];
    if (M4Tab<F>::SZ > 1) {
        m4_load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[PF_NG]) return;
    const ulong ex = ulong(plan[PF_GEXP + g]);
    const int c = plan[PF_GSTART + g];
    const int ne = plan[PF_GSTART + g + 1] - c;
    device const uchar* E = kArena ? fnx_arena_slot(smap[ex], W0, W1, W2, W3) : (W0 + ex * a.d_stride);

    const uint row_base = tg.x * 64u;
    if (ne == 1) { m4_moe_dn_small<F, 1>(E, h_raw, ye, plan, c, row_base, tid, a, tab); return; }
    if (ne == 2) { m4_moe_dn_small<F, 2>(E, h_raw, ye, plan, c, row_base, tid, a, tab); return; }

    threadgroup half sX[32][32];
    threadgroup half sW[64][32];

    const uint r_loc = uint(tid) >> 1;
    const uint h_idx = uint(tid) & 1u;
    const uint gr = min(row_base + r_loc, a.n_embd - 1u);
    device const uchar* dp = E + a.down_off + ulong(gr) * a.d_row;
    threadgroup half4* dst_w = (threadgroup half4*)(&sW[r_loc][h_idx * 16u]);

    const uint cc0 = kMoeH16 ? (uint(tid) >> 2) : (uint(tid) >> 3);
    const uint j_x = kMoeH16 ? (uint(tid) & 3u) : (uint(tid) & 7u);
    threadgroup half4* dst_x0 = (threadgroup half4*)(&sX[cc0][j_x * 4u]);
    threadgroup half4* dst_x1 = (threadgroup half4*)(&sX[cc0 + 16u][j_x * 4u]);
    threadgroup uint4* dst_xu = (threadgroup uint4*)(&sX[cc0][j_x * 8u]);

    using tX_t = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    using tW_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tX_t tX0(&sX[0][0],  extents<int32_t, 32, 16>());
    tX_t tX1(&sX[16][0], extents<int32_t, 32, 16>());
    tW_t tW(&sW[0][0],   extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    device const float* hf = (device const float*)h_raw;
    device const half*  hh = (device const half*)h_raw;

    for (int k_tok = 0; k_tok < ne; k_tok += 32) {
        const uint rem = uint(min(32, ne - k_tok));
        const bool has_hi = (rem > 16u);
        const bool ok0 = (cc0 < rem);
        const bool ok1 = !kMoeH16 && (cc0 + 16u < rem);
        const uint x_off0 = ok0 ? uint(c + k_tok + int(cc0)) * a.n_ff : 0u;
        const uint x_off1 = ok1 ? uint(c + k_tok + int(cc0 + 16u)) * a.n_ff : 0u;

        auto cT0 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        auto cT1 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) cT0[i] = 0.0f;
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT1.get_capacity(); ++i) {
                if (cT1.is_valid_element(i)) cT1[i] = 0.0f;
            }
        }

        if ((F == FNX_Q4_K || F == FNX_Q5_K) && (a.n_ff & 255u) == 0u) {
            // Superblock-hoisted Q4_K/Q5_K (6 KB TGSRAM! Reads d/dmin/scales/qh ONCE per 256 elems, ql ONCE per 64!)
            constexpr ulong BLK_B = (F == FNX_Q4_K) ? 144ul : 176ul;
            constexpr uint  QS_O  = (F == FNX_Q4_K) ? 16u : 48u;
            const uint n_sb = a.n_ff >> 8;
            for (uint sb = 0u; sb < n_sb; ++sb) {
                device const uchar* b = dp + ulong(sb) * BLK_B;
                const half2 dd = *(device const half2*)b;
                const float d = float(dd.x), dm = -float(dd.y);
                device const uint* sp = (device const uint*)(b + 4u);
                const uint sc0 = sp[0], sc1 = sp[1], sc2 = sp[2];
                uint4 hq = uint4(0u);
                if (F == FNX_Q5_K) hq = *(device const uint4*)(b + 16u + 16u * h_idx);
                const uint hv[4] = {hq.x, hq.y, hq.z, hq.w};
                for (uint ch = 0u; ch < 4u; ++ch) {
                    const uint4 lq = *(device const uint4*)(b + QS_O + 32u * ch + 16u * h_idx);
                    const uint lv[4] = {lq.x, lq.y, lq.z, lq.w};
                    #pragma unroll
                    for (uint hi = 0u; hi < 2u; ++hi) {
                        const uint k0 = sb * 256u + ch * 64u + hi * 32u;
                        const uint ui = (ch << 1) + hi;
                        uint su, mu;
                        m4_scale_min_k4_u32(ui, sc0, sc1, sc2, su, mu);
                        const half ds = half(d * float(su)), ms = half(dm * float(mu));
                        const uint sh = hi * 4u;
                        half4 wd[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint q = (lv[j] >> sh) & 0x0F0F0F0Fu;
                            if (F == FNX_Q5_K) q |= ((hv[j] >> ui) & 0x01010101u) << 4;
                            wd[j] = fma(half4(as_type<uchar4>(q)), ds, ms);
                        }
                        uint4 vxu = uint4(0u);
                        half4 vx0 = half4(0.0h), vx1 = half4(0.0h);
                        if (kMoeH16) {
                            if (ok0) vxu = *(device const uint4*)(hh + x_off0 + k0 + j_x * 8u);
                        } else {
                            if (ok0) vx0 = half4(clamp(*(device const float4*)(hf + x_off0 + k0 + j_x * 4u), -65500.0f, 65500.0f));
                            if (ok1) vx1 = half4(clamp(*(device const float4*)(hf + x_off1 + k0 + j_x * 4u), -65500.0f, 65500.0f));
                        }
                        if (k_tok > 0 || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                        if (kMoeH16) *dst_xu = vxu;
                        else { *dst_x0 = vx0; if (has_hi) *dst_x1 = vx1; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        op.run(tX0, tW, cT0);
                        if (has_hi) op.run(tX1, tW, cT1);
                    }
                }
            }
        } else {
            for (uint k0 = 0u; k0 < a.n_ff; k0 += 32u) {
                const uint u16 = (k0 >> 4) + h_idx;
                half4 wd[4];
                M4Dec16<F>::decode(dp, u16, wd, tab);
                uint4 vxu = uint4(0u);
                half4 vx0 = half4(0.0h), vx1 = half4(0.0h);
                if (kMoeH16) {
                    if (ok0) vxu = *(device const uint4*)(hh + x_off0 + k0 + j_x * 8u);
                } else {
                    if (ok0) vx0 = half4(clamp(*(device const float4*)(hf + x_off0 + k0 + j_x * 4u), -65500.0f, 65500.0f));
                    if (ok1) vx1 = half4(clamp(*(device const float4*)(hf + x_off1 + k0 + j_x * 4u), -65500.0f, 65500.0f));
                }
                if (k_tok > 0 || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                if (kMoeH16) *dst_xu = vxu;
                else { *dst_x0 = vx0; if (has_hi) *dst_x1 = vx1; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tX0, tW, cT0);
                if (has_hi) op.run(tX1, tW, cT1);
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) {
                auto idx = cT0.get_multidimensional_index(i);
                const uint r = row_base + uint(idx[0]);
                const uint t = uint(idx[1]);
                if (t < rem && r < a.n_embd) {
                    const float ew = as_type<float>(plan[PF_EW + c + k_tok + int(t)]);
                    ye[uint(c + k_tok + int(t)) * a.n_embd + r] = ew * cT0[i];
                }
            }
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT1.get_capacity(); ++i) {
                if (cT1.is_valid_element(i)) {
                    auto idx = cT1.get_multidimensional_index(i);
                    const uint r = row_base + uint(idx[0]);
                    const uint t = 16u + uint(idx[1]);
                    if (t < rem && r < a.n_embd) {
                        const float ew = as_type<float>(plan[PF_EW + c + k_tok + int(t)]);
                        ye[uint(c + k_tok + int(t)) * a.n_embd + r] = ew * cT1[i];
                    }
                }
            }
        }
    }
}

// =================================================================================================
// 3. Direct Zero-Barrier Small-ne Helper & Metal 4 MPP Grouped MoE Prefill Gate+Up+SwiGLU
//    6 KB TGSRAM (5 TGs/core!), superblock-hoisted Q4_K/Q5_K, 16B uint4 sX loads, optional FP16 moe_h!
// =================================================================================================
template <int F, int NT>
static inline void m4_moe_gu_small(device const uchar* E, device const half* xh, device uchar* h_raw,
                                   device const int* etok, int c, uint row_base, ushort tid,
                                   constant FnxMoeArgs& a, threadgroup const uint* tab) {
    const uint grp = uint(tid) >> 2;
    const uint li  = uint(tid) & 3u;
    const uint row = row_base + grp;
    if (row >= a.n_ff) return;
    device const uchar* gp = E + a.gate_off + ulong(row) * a.gu_row;
    device const uchar* up = E + a.up_off   + ulong(row) * a.gu_row;
    uint xoff[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) xoff[t] = uint(etok[t]) * a.n_embd;

    float ag[NT], au[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    const uint U16 = a.n_embd >> 4;
    for (uint u16 = li; u16 < U16; u16 += 4u) {
        float4 xv[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            device const half4* xp = (device const half4*)(xh + xoff[t] + u16 * 16u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) xv[t][j] = float4(xp[j]);
        }
        half4 w[4];
        M4Dec16<F>::decode(gp, u16, w, tab);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            ag[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
        M4Dec16<F>::decode(up, u16, w, tab);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            au[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
    }
    device float* hf = (device float*)h_raw;
    device half*  hh = (device half*)h_raw;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        ag[t] += simd_shuffle_xor(ag[t], 2); ag[t] += simd_shuffle_xor(ag[t], 1);
        au[t] += simd_shuffle_xor(au[t], 2); au[t] += simd_shuffle_xor(au[t], 1);
        if (li == 0u) {
            const float gv = ag[t];
            const float v  = (gv / (1.0f + exp(-gv))) * au[t];
            if (kMoeH16) hh[uint(c + t) * a.n_ff + row] = half(clamp(v, -65500.0f, 65500.0f));
            else         hf[uint(c + t) * a.n_ff + row] = v;
        }
    }
}

template <int F>
kernel void fnx_m4_moe_gu_pf_t(device const uchar* W0  [[buffer(0)]],
                               device const half* xh   [[buffer(1)]],
                               device uchar* h_raw     [[buffer(2)]],
                               device const int* plan  [[buffer(3)]],
                               constant FnxMoeArgs& a  [[buffer(4)]],
                               device const uint* smap [[buffer(5), function_constant(kArena)]],
                               device const uchar* W1  [[buffer(6), function_constant(kArena)]],
                               device const uchar* W2  [[buffer(7), function_constant(kArena)]],
                               device const uchar* W3  [[buffer(8), function_constant(kArena)]],
                               uint3 tg   [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[M4Tab<F>::SZ];
    if (M4Tab<F>::SZ > 1) {
        m4_load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[PF_NG]) return;
    const ulong ex = ulong(plan[PF_GEXP + g]);
    const int c = plan[PF_GSTART + g];
    const int ne = plan[PF_GSTART + g + 1] - c;
    device const int* etok = plan + PF_ETOK + c;
    device const uchar* E = kArena ? fnx_arena_slot(smap[ex], W0, W1, W2, W3) : (W0 + ex * a.gu_stride);

    const uint row_base = tg.x * 32u;
    if (ne == 1) { m4_moe_gu_small<F, 1>(E, xh, h_raw, etok, c, row_base, tid, a, tab); return; }
    if (ne == 2) { m4_moe_gu_small<F, 2>(E, xh, h_raw, etok, c, row_base, tid, a, tab); return; }
    if (ne == 3) { m4_moe_gu_small<F, 3>(E, xh, h_raw, etok, c, row_base, tid, a, tab); return; }

    threadgroup half sX[32][32];
    threadgroup half sWg[32][32];
    threadgroup half sWu[32][32];

    const bool is_up = (tid >= 64u);
    const uint wt_id = is_up ? (uint(tid) - 64u) : uint(tid);
    const uint r_loc = wt_id >> 1;
    const uint h_idx = wt_id & 1u;
    const uint gr = min(row_base + r_loc, a.n_ff - 1u);
    device const uchar* wp = E + (is_up ? a.up_off : a.gate_off) + ulong(gr) * a.gu_row;
    threadgroup half4* dst_w = (threadgroup half4*)(is_up ? &sWu[r_loc][h_idx * 16u] : &sWg[r_loc][h_idx * 16u]);

    // 128 threads load 32 rows x 32 halfs via 16B uint4 (32 rows x 4 quarters = 128 thr -> 1 load/thr!)
    const uint cc = uint(tid) >> 2;
    const uint j8 = uint(tid) & 3u;
    threadgroup uint4* dst_x = (threadgroup uint4*)(&sX[cc][j8 * 8u]);

    using tX_t = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    using tW_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    tX_t tX0(&sX[0][0],  extents<int32_t, 32, 16>());
    tX_t tX1(&sX[16][0], extents<int32_t, 32, 16>());
    tW_t tWg(&sWg[0][0], extents<int32_t, 32, 32>());
    tW_t tWu(&sWu[0][0], extents<int32_t, 32, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    device float* hf = (device float*)h_raw;
    device half*  hh = (device half*)h_raw;

    for (int k_tok = 0; k_tok < ne; k_tok += 32) {
        const uint rem = uint(min(32, ne - k_tok));
        const bool has_hi = (rem > 16u);
        const bool ok = (cc < rem);
        const uint x_off = ok ? uint(etok[k_tok + int(cc)]) * a.n_embd : 0u;

        auto cG0 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        auto cU0 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        auto cG1 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        auto cU1 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG0.get_capacity(); ++i) {
            if (cG0.is_valid_element(i)) { cG0[i] = 0.0f; cU0[i] = 0.0f; }
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG1.get_capacity(); ++i) {
                if (cG1.is_valid_element(i)) { cG1[i] = 0.0f; cU1[i] = 0.0f; }
            }
        }

        if ((F == FNX_Q4_K || F == FNX_Q5_K) && (a.n_embd & 255u) == 0u) {
            // Superblock-hoisted Q4_K/Q5_K (6 KB TGSRAM! Reads d/dmin/scales/qh ONCE per 256 elems, ql ONCE per 64!)
            constexpr ulong BLK_B = (F == FNX_Q4_K) ? 144ul : 176ul;
            constexpr uint  QS_O  = (F == FNX_Q4_K) ? 16u : 48u;
            const uint n_sb = a.n_embd >> 8;
            for (uint sb = 0u; sb < n_sb; ++sb) {
                device const uchar* b = wp + ulong(sb) * BLK_B;
                const half2 dd = *(device const half2*)b;
                const float d = float(dd.x), dm = -float(dd.y);
                device const uint* sp = (device const uint*)(b + 4u);
                const uint sc0 = sp[0], sc1 = sp[1], sc2 = sp[2];
                uint4 hq = uint4(0u);
                if (F == FNX_Q5_K) hq = *(device const uint4*)(b + 16u + 16u * h_idx);
                const uint hv[4] = {hq.x, hq.y, hq.z, hq.w};
                for (uint ch = 0u; ch < 4u; ++ch) {
                    const uint4 lq = *(device const uint4*)(b + QS_O + 32u * ch + 16u * h_idx);
                    const uint lv[4] = {lq.x, lq.y, lq.z, lq.w};
                    #pragma unroll
                    for (uint hi = 0u; hi < 2u; ++hi) {
                        const uint k0 = sb * 256u + ch * 64u + hi * 32u;
                        const uint ui = (ch << 1) + hi;
                        uint su, mu;
                        m4_scale_min_k4_u32(ui, sc0, sc1, sc2, su, mu);
                        const half ds = half(d * float(su)), ms = half(dm * float(mu));
                        const uint sh = hi * 4u;
                        half4 wd[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint q = (lv[j] >> sh) & 0x0F0F0F0Fu;
                            if (F == FNX_Q5_K) q |= ((hv[j] >> ui) & 0x01010101u) << 4;
                            wd[j] = fma(half4(as_type<uchar4>(q)), ds, ms);
                        }
                        const uint4 vx = ok ? *(device const uint4*)(xh + x_off + k0 + j8 * 8u) : uint4(0u);
                        if (k_tok > 0 || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                        *dst_x = vx;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        op.run(tX0, tWg, cG0);
                        op.run(tX0, tWu, cU0);
                        if (has_hi) {
                            op.run(tX1, tWg, cG1);
                            op.run(tX1, tWu, cU1);
                        }
                    }
                }
            }
        } else {
            for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
                const uint u16 = (k0 >> 4) + h_idx;
                half4 wd[4];
                M4Dec16<F>::decode(wp, u16, wd, tab);
                const uint4 vx = ok ? *(device const uint4*)(xh + x_off + k0 + j8 * 8u) : uint4(0u);
                if (k_tok > 0 || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                *dst_x = vx;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tX0, tWg, cG0);
                op.run(tX0, tWu, cU0);
                if (has_hi) {
                    op.run(tX1, tWg, cG1);
                    op.run(tX1, tWu, cU1);
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG0.get_capacity(); ++i) {
            if (cG0.is_valid_element(i)) {
                auto idx = cG0.get_multidimensional_index(i);
                const uint r = row_base + uint(idx[0]);
                const uint t = uint(idx[1]);
                if (t < rem && r < a.n_ff) {
                    const float gv = cG0[i];
                    const float v  = (gv / (1.0f + exp(-gv))) * cU0[i];
                    if (kMoeH16) hh[uint(c + k_tok + int(t)) * a.n_ff + r] = half(clamp(v, -65500.0f, 65500.0f));
                    else         hf[uint(c + k_tok + int(t)) * a.n_ff + r] = v;
                }
            }
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG1.get_capacity(); ++i) {
                if (cG1.is_valid_element(i)) {
                    auto idx = cG1.get_multidimensional_index(i);
                    const uint r = row_base + uint(idx[0]);
                    const uint t = 16u + uint(idx[1]);
                    if (t < rem && r < a.n_ff) {
                        const float gv = cG1[i];
                        const float v  = (gv / (1.0f + exp(-gv))) * cU1[i];
                        if (kMoeH16) hh[uint(c + k_tok + int(t)) * a.n_ff + r] = half(clamp(v, -65500.0f, 65500.0f));
                        else         hf[uint(c + k_tok + int(t)) * a.n_ff + r] = v;
                    }
                }
            }
        }
    }
}

// =================================================================================================
// 4. Apple Metal 4 MPP FP16->FP32 Dense GEMM (paired with 8-row/TG fnx_dq_f16)
// =================================================================================================
template <int TM, int TN, int SG, typename OutT = float>
kernel void fnx_mpp_gemm_f16(device half* A          [[buffer(0)]],
                             device half* B          [[buffer(1)]],
                             device OutT* Y          [[buffer(2)]],
                             constant FnxMppArgs& a  [[buffer(3)]],
                             uint3 tg [[threadgroup_position_in_grid]]) {
    // a.pad == 1 swaps tg.x/tg.y (1-N-tile SLC sweep); a.pad == 2 uses 4-N-tile SLC swizzle for large Wh on Apple10!
    int bx, by;
    if (a.pad == 2u) {
        const uint gx = (a.N + uint(TN) - 1u) / uint(TN);
        const uint gy = (a.M + uint(TM) - 1u) / uint(TM);
        const uint gid = tg.y * gx + tg.x;
        constexpr uint SW = 4u;
        const uint tiles_per_strip = SW * gy;
        const uint strip = gid / tiles_per_strip;
        const uint rem   = gid - strip * tiles_per_strip;
        const uint w = min(SW, gx - strip * SW);
        by = int(rem / w);
        bx = int(strip * SW + (rem - uint(by) * w));
    } else {
        bx = a.pad ? int(tg.y) : int(tg.x);
        by = a.pad ? int(tg.x) : int(tg.y);
    }
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, by * TM);
    auto mB = tB.slice(0, bx * TN);
    auto mY = tY.slice(bx * TN, by * TM);
    op.run(mA, mB, mY);
}

template [[host_name("fnx_mpp_16_32_4")]]  kernel decltype(fnx_mpp_gemm_f16<16, 32, 4, float>)  fnx_mpp_gemm_f16<16, 32, 4, float>;
template [[host_name("fnx_mpp_32_32_4")]]  kernel decltype(fnx_mpp_gemm_f16<32, 32, 4, float>)  fnx_mpp_gemm_f16<32, 32, 4, float>;
template [[host_name("fnx_mpp_32_64_4")]]  kernel decltype(fnx_mpp_gemm_f16<32, 64, 4, float>)  fnx_mpp_gemm_f16<32, 64, 4, float>;
template [[host_name("fnx_mpp_64_32_4")]]  kernel decltype(fnx_mpp_gemm_f16<64, 32, 4, float>)  fnx_mpp_gemm_f16<64, 32, 4, float>;
template [[host_name("fnx_mpp_64_64_4")]]  kernel decltype(fnx_mpp_gemm_f16<64, 64, 4, float>)  fnx_mpp_gemm_f16<64, 64, 4, float>;
template [[host_name("fnx_mpp_64_128_4")]] kernel decltype(fnx_mpp_gemm_f16<64, 128, 4, float>) fnx_mpp_gemm_f16<64, 128, 4, float>;
template [[host_name("fnx_mpp_128_64_4")]] kernel decltype(fnx_mpp_gemm_f16<128, 64, 4, float>) fnx_mpp_gemm_f16<128, 64, 4, float>;
template [[host_name("fnx_mpp_128_64_8")]] kernel decltype(fnx_mpp_gemm_f16<128, 64, 8, float>) fnx_mpp_gemm_f16<128, 64, 8, float>;

template [[host_name("fnx_mpp_32_64_4_f16")]]  kernel decltype(fnx_mpp_gemm_f16<32, 64, 4, half>)  fnx_mpp_gemm_f16<32, 64, 4, half>;
template [[host_name("fnx_mpp_64_64_4_f16")]]  kernel decltype(fnx_mpp_gemm_f16<64, 64, 4, half>)  fnx_mpp_gemm_f16<64, 64, 4, half>;
template [[host_name("fnx_mpp_64_128_4_f16")]] kernel decltype(fnx_mpp_gemm_f16<64, 128, 4, half>) fnx_mpp_gemm_f16<64, 128, 4, half>;
template [[host_name("fnx_mpp_128_64_4_f16")]] kernel decltype(fnx_mpp_gemm_f16<128, 64, 4, half>) fnx_mpp_gemm_f16<128, 64, 4, half>;

#define FNX_M4_MOE_INST(NAME, F) \
    template [[host_name("fnx_m4_moe_gu_pf_" #NAME)]]   kernel decltype(fnx_m4_moe_gu_pf_t<F>)   fnx_m4_moe_gu_pf_t<F>; \
    template [[host_name("fnx_m4_moe_down_pf_" #NAME)]] kernel decltype(fnx_m4_moe_down_pf_t<F>) fnx_m4_moe_down_pf_t<F>;

FNX_M4_MOE_INST(iq2_xxs, FNX_IQ2_XXS)
FNX_M4_MOE_INST(iq2_xs,  FNX_IQ2_XS)
FNX_M4_MOE_INST(iq2_s,   FNX_IQ2_S)
FNX_M4_MOE_INST(iq3_xxs, FNX_IQ3_XXS)
FNX_M4_MOE_INST(iq3_s,   FNX_IQ3_S)
FNX_M4_MOE_INST(q2_0,    FNX_Q2_0)
FNX_M4_MOE_INST(q2_k,    FNX_Q2_K)
FNX_M4_MOE_INST(q3_k,    FNX_Q3_K)
FNX_M4_MOE_INST(iq4_nl,  FNX_IQ4_NL)
FNX_M4_MOE_INST(iq4_xs,  FNX_IQ4_XS)
FNX_M4_MOE_INST(q4_k,    FNX_Q4_K)
FNX_M4_MOE_INST(q5_k,    FNX_Q5_K)
FNX_M4_MOE_INST(q6_k,    FNX_Q6_K)
FNX_M4_MOE_INST(q8_0,    FNX_Q8_0)
FNX_M4_MOE_INST(q4_0,    FNX_Q4_0)
FNX_M4_MOE_INST(q4_1,    FNX_Q4_1)
FNX_M4_MOE_INST(q5_0,    FNX_Q5_0)
FNX_M4_MOE_INST(q5_1,    FNX_Q5_1)
FNX_M4_MOE_INST(f32,     FNX_F32)
FNX_M4_MOE_INST(f16,     FNX_F16)
FNX_M4_MOE_INST(bf16,    FNX_BF16)

// =================================================================================================
// 5. Gemma 4 Metal 4 MPP Grouped MoE Prefill (GEGLU + Down):
//    128 threads (4 SGs), NR1=32 (2x16), NK=32, <= 6 KB TGSRAM (4-5 TGs/core!), register-overlapped dequant!
// =================================================================================================
#define G4_P_NACT 0u
#define G4_P_EID  8u
#define G4_P_OFF  8200u
#define G4_P_CNT  16392u
#define G4_P_TOK  24584u
#define G4_P_SLT  57352u

struct G4M4MoeArgs {
    ulong gate_off;
    ulong up_off;
    ulong gu_stride;
    ulong d_stride;
    uint gu_row;
    uint d_row;
    uint n_embd;
    uint n_ff_exp;
    uint n_tok;
    uint topk;
    uint n_expert;
    uint gx_gu;
    uint gx_dn;
    uint has_down_scale;
    uint separate_up;
    uint pad;
};

static inline float g4_m4_gelu_tanh(float x) {
    constexpr float kS = 0.7978845608028654f;
    constexpr float kC = 0.044715f;
    float inner = clamp(kS * x * fma(kC * x, x, 1.0f), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + precise::tanh(inner));
}

static inline float g4_m4_gate_act(float x, uint is_silu) {
    return is_silu ? (x / (1.0f + exp(-x))) : g4_m4_gelu_tanh(x);
}

template <int F, int NT>
static inline void g4_m4_gu_small(device const uchar* g_base, device const uchar* u_base,
                                  device const half* xh, device float* moe_h,
                                  device const uint* plan, uint off0, uint row_base, ushort tid,
                                  constant G4M4MoeArgs& a, threadgroup const uint* tab) {
    const uint row = row_base + (uint(tid) >> 2);
    const uint li  = uint(tid) & 3u;
    if (row >= a.n_ff_exp) return;
    device const uchar* gp = g_base + ulong(row) * a.gu_row;
    device const uchar* up = u_base + ulong(row) * a.gu_row;
    uint toks[NT], slts[NT];
    ulong xoff[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        toks[t] = plan[G4_P_TOK + off0 + uint(t)];
        slts[t] = plan[G4_P_SLT + off0 + uint(t)];
        xoff[t] = ulong(toks[t]) * a.n_embd;
    }
    float ag[NT], au[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
    const uint U16 = a.n_embd >> 4;
    for (uint u16 = li; u16 < U16; u16 += 4u) {
        float4 xv[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            device const half4* xp = (device const half4*)(xh + xoff[t] + u16 * 16u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) xv[t][j] = float4(xp[j]);
        }
        half4 w[4];
        M4Dec16<F>::decode(gp, u16, w, tab);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            ag[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
        M4Dec16<F>::decode(up, u16, w, tab);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            au[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        ag[t] += simd_shuffle_xor(ag[t], 2); ag[t] += simd_shuffle_xor(ag[t], 1);
        au[t] += simd_shuffle_xor(au[t], 2); au[t] += simd_shuffle_xor(au[t], 1);
        if (li == 0u) {
            moe_h[(ulong(toks[t]) * a.topk + slts[t]) * a.n_ff_exp + row] = g4_m4_gate_act(ag[t], (a.pad >> 16) & 1u) * au[t];
        }
    }
}

template <int F>
kernel void g4_m4_moe_gu_pf_t(device const uchar* w_gu   [[buffer(0)]],
                              device const half* xh      [[buffer(1)]],
                              device float* moe_h        [[buffer(2)]],
                              device const uint* plan    [[buffer(3)]],
                              constant G4M4MoeArgs& a    [[buffer(4)]],
                              device const uchar* w_up_s [[buffer(5)]],
                              uint2 tg                   [[threadgroup_position_in_grid]],
                              ushort tid                 [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[M4Tab<F>::SZ];
    if (M4Tab<F>::SZ > 1) {
        m4_load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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

    if (cnt == 1u) { g4_m4_gu_small<F, 1>(g_base, u_base, xh, moe_h, plan, off0, row_base, tid, a, tab); return; }
    if (cnt == 2u) { g4_m4_gu_small<F, 2>(g_base, u_base, xh, moe_h, plan, off0, row_base, tid, a, tab); return; }
    if (cnt == 3u) { g4_m4_gu_small<F, 3>(g_base, u_base, xh, moe_h, plan, off0, row_base, tid, a, tab); return; }

    threadgroup half sX[32][32];
    threadgroup half sWg[32][32];
    threadgroup half sWu[32][32];

    const bool is_up = (tid >= 64u);
    const uint wt_id = is_up ? (uint(tid) - 64u) : uint(tid);
    const uint r_loc = wt_id >> 1;
    const uint h_idx = wt_id & 1u;
    const uint gr = min(row_base + r_loc, a.n_ff_exp - 1u);
    device const uchar* wp = (is_up ? u_base : g_base) + ulong(gr) * a.gu_row;
    threadgroup half4* dst_w = (threadgroup half4*)(is_up ? &sWu[r_loc][h_idx * 16u] : &sWg[r_loc][h_idx * 16u]);

    // 128 threads load 32 rows x 32 halfs via 16B uint4 (1 load/thr instead of 2 half4 loads!)
    const uint cc = uint(tid) >> 2;
    const uint j8 = uint(tid) & 3u;
    threadgroup uint4* dst_x = (threadgroup uint4*)(&sX[cc][j8 * 8u]);

    using tX_t = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    using tW_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    tX_t tX0(&sX[0][0],  extents<int32_t, 32, 16>());
    tX_t tX1(&sX[16][0], extents<int32_t, 32, 16>());
    tW_t tWg(&sWg[0][0], extents<int32_t, 32, 32>());
    tW_t tWu(&sWu[0][0], extents<int32_t, 32, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint k_tok = 0u; k_tok < cnt; k_tok += 32u) {
        const uint rem = min(32u, cnt - k_tok);
        const bool has_hi = (rem > 16u);
        const bool ok = (cc < rem);
        const ulong x_off = ok ? (ulong(plan[G4_P_TOK + off0 + k_tok + cc]) * a.n_embd) : 0ul;

        auto cG0 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        auto cU0 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        auto cG1 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        auto cU1 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG0.get_capacity(); ++i) {
            if (cG0.is_valid_element(i)) { cG0[i] = 0.0f; cU0[i] = 0.0f; }
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG1.get_capacity(); ++i) {
                if (cG1.is_valid_element(i)) { cG1[i] = 0.0f; cU1[i] = 0.0f; }
            }
        }

        if ((F == FNX_Q4_K || F == FNX_Q5_K) && (a.n_embd & 255u) == 0u) {
            // Superblock-hoisted Q4_K/Q5_K (6 KB TGSRAM! Reads d/dmin/scales/qh ONCE per 256 elems, ql ONCE per 64!)
            constexpr ulong BLK_B = (F == FNX_Q4_K) ? 144ul : 176ul;
            constexpr uint  QS_O  = (F == FNX_Q4_K) ? 16u : 48u;
            const uint n_sb = a.n_embd >> 8;
            for (uint sb = 0u; sb < n_sb; ++sb) {
                device const uchar* b = wp + ulong(sb) * BLK_B;
                const half2 dd = *(device const half2*)b;
                const float d = float(dd.x), dm = -float(dd.y);
                device const uint* sp = (device const uint*)(b + 4u);
                const uint sc0 = sp[0], sc1 = sp[1], sc2 = sp[2];
                uint4 hq = uint4(0u);
                if (F == FNX_Q5_K) hq = *(device const uint4*)(b + 16u + 16u * h_idx);
                const uint hv[4] = {hq.x, hq.y, hq.z, hq.w};
                for (uint ch = 0u; ch < 4u; ++ch) {
                    const uint4 lq = *(device const uint4*)(b + QS_O + 32u * ch + 16u * h_idx);
                    const uint lv[4] = {lq.x, lq.y, lq.z, lq.w};
                    #pragma unroll
                    for (uint hi = 0u; hi < 2u; ++hi) {
                        const uint k0 = sb * 256u + ch * 64u + hi * 32u;
                        const uint ui = (ch << 1) + hi;
                        uint su, mu;
                        m4_scale_min_k4_u32(ui, sc0, sc1, sc2, su, mu);
                        const half ds = half(d * float(su)), ms = half(dm * float(mu));
                        const uint sh = hi * 4u;
                        half4 wd[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint q = (lv[j] >> sh) & 0x0F0F0F0Fu;
                            if (F == FNX_Q5_K) q |= ((hv[j] >> ui) & 0x01010101u) << 4;
                            wd[j] = fma(half4(as_type<uchar4>(q)), ds, ms);
                        }
                        const uint4 vx = ok ? *(device const uint4*)(xh + x_off + k0 + j8 * 8u) : uint4(0u);
                        if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                        *dst_x = vx;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        op.run(tX0, tWg, cG0);
                        op.run(tX0, tWu, cU0);
                        if (has_hi) {
                            op.run(tX1, tWg, cG1);
                            op.run(tX1, tWu, cU1);
                        }
                    }
                }
            }
        } else {
            for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
                const uint u16 = (k0 >> 4) + h_idx;
                half4 wd[4];
                M4Dec16<F>::decode(wp, u16, wd, tab);
                const uint4 vx = ok ? *(device const uint4*)(xh + x_off + k0 + j8 * 8u) : uint4(0u);

                if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                *dst_x = vx;

                threadgroup_barrier(mem_flags::mem_threadgroup);

                op.run(tX0, tWg, cG0);
                op.run(tX0, tWu, cU0);
                if (has_hi) {
                    op.run(tX1, tWg, cG1);
                    op.run(tX1, tWu, cU1);
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG0.get_capacity(); ++i) {
            if (cG0.is_valid_element(i)) {
                auto idx = cG0.get_multidimensional_index(i);
                const uint r = row_base + uint(idx[0]);
                const uint t = uint(idx[1]);
                if (t < rem && r < a.n_ff_exp) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + t];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + t];
                    moe_h[(ulong(tok) * a.topk + slt) * a.n_ff_exp + r] = g4_m4_gate_act(cG0[i], (a.pad >> 16) & 1u) * cU0[i];
                }
            }
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG1.get_capacity(); ++i) {
                if (cG1.is_valid_element(i)) {
                    auto idx = cG1.get_multidimensional_index(i);
                    const uint r = row_base + uint(idx[0]);
                    const uint t = 16u + uint(idx[1]);
                    if (t < rem && r < a.n_ff_exp) {
                        const uint tok = plan[G4_P_TOK + off0 + k_tok + t];
                        const uint slt = plan[G4_P_SLT + off0 + k_tok + t];
                        moe_h[(ulong(tok) * a.topk + slt) * a.n_ff_exp + r] = g4_m4_gate_act(cG1[i], (a.pad >> 16) & 1u) * cU1[i];
                    }
                }
            }
        }
    }
}

template <int F, int NT>
static inline void g4_m4_dn_small(device const uchar* d_base, device const float* moe_h, device float* moe_ye,
                                  device const uint* plan, uint off0, uint row_base, ushort tid,
                                  constant G4M4MoeArgs& a, threadgroup const uint* tab) {
    const uint grp = uint(tid) >> 2;
    const uint li  = uint(tid) & 3u;
    const uint r0 = row_base + grp * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= a.n_embd) return;
    const uint r1c = min(r1, a.n_embd - 1u);
    device const uchar* d0 = d_base + ulong(r0)  * a.d_row;
    device const uchar* d1 = d_base + ulong(r1c) * a.d_row;
    uint toks[NT], slts[NT];
    ulong hoff[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        toks[t] = plan[G4_P_TOK + off0 + uint(t)];
        slts[t] = plan[G4_P_SLT + off0 + uint(t)];
        hoff[t] = (ulong(toks[t]) * a.topk + slts[t]) * a.n_ff_exp;
    }
    float a0[NT], a1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    const uint U16 = a.n_ff_exp >> 4;
    for (uint u16 = li; u16 < U16; u16 += 4u) {
        float4 xv[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(moe_h + hoff[t] + u16 * 16u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) xv[t][j] = xp[j];
        }
        half4 w[4];
        M4Dec16<F>::decode(d0, u16, w, tab);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            a0[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
        M4Dec16<F>::decode(d1, u16, w, tab);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            a1[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        a0[t] += simd_shuffle_xor(a0[t], 2); a0[t] += simd_shuffle_xor(a0[t], 1);
        a1[t] += simd_shuffle_xor(a1[t], 2); a1[t] += simd_shuffle_xor(a1[t], 1);
        if (li == 0u) {
            const ulong yoff = (ulong(toks[t]) * a.topk + slts[t]) * a.n_embd;
            moe_ye[yoff + r0] = a0[t];
            if (r1 < a.n_embd) moe_ye[yoff + r1] = a1[t];
        }
    }
}

template <int F>
kernel void g4_m4_moe_down_pf_t(device const uchar* w_dn  [[buffer(0)]],
                                device const float* moe_h [[buffer(1)]],
                                device float* moe_ye      [[buffer(2)]],
                                device const uint* plan   [[buffer(3)]],
                                constant G4M4MoeArgs& a   [[buffer(4)]],
                                uint2 tg                  [[threadgroup_position_in_grid]],
                                ushort tid                [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[M4Tab<F>::SZ];
    if (M4Tab<F>::SZ > 1) {
        m4_load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row_base = tg.x * 64u;
    if (row_base >= a.n_embd) return;

    device const uchar* d_base = w_dn + ulong(e) * a.d_stride;
    if (cnt == 1u) { g4_m4_dn_small<F, 1>(d_base, moe_h, moe_ye, plan, off0, row_base, tid, a, tab); return; }
    if (cnt == 2u) { g4_m4_dn_small<F, 2>(d_base, moe_h, moe_ye, plan, off0, row_base, tid, a, tab); return; }

    threadgroup half sX[32][32];
    threadgroup half sW[64][32];

    const uint r_loc = uint(tid) >> 1;
    const uint h_idx = uint(tid) & 1u;
    const uint gr = min(row_base + r_loc, a.n_embd - 1u);
    device const uchar* dp = d_base + ulong(gr) * a.d_row;
    threadgroup half4* dst_w = (threadgroup half4*)(&sW[r_loc][h_idx * 16u]);

    const uint cc0 = uint(tid) >> 3;
    const uint j4  = uint(tid) & 7u;
    threadgroup half4* dst_x0 = (threadgroup half4*)(&sX[cc0][j4 * 4u]);
    threadgroup half4* dst_x1 = (threadgroup half4*)(&sX[cc0 + 16u][j4 * 4u]);

    using tX_t = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>;
    using tW_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tX_t tX0(&sX[0][0],  extents<int32_t, 32, 16>());
    tX_t tX1(&sX[16][0], extents<int32_t, 32, 16>());
    tW_t tW(&sW[0][0],   extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint k_tok = 0u; k_tok < cnt; k_tok += 32u) {
        const uint rem = min(32u, cnt - k_tok);
        const bool has_hi = (rem > 16u);
        const bool ok0 = (cc0 < rem);
        const bool ok1 = (cc0 + 16u < rem);
        const ulong x_off0 = ok0 ? ((ulong(plan[G4_P_TOK + off0 + k_tok + cc0]) * a.topk + plan[G4_P_SLT + off0 + k_tok + cc0]) * a.n_ff_exp) : 0ul;
        const ulong x_off1 = ok1 ? ((ulong(plan[G4_P_TOK + off0 + k_tok + cc0 + 16u]) * a.topk + plan[G4_P_SLT + off0 + k_tok + cc0 + 16u]) * a.n_ff_exp) : 0ul;

        auto cT0 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        auto cT1 = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) cT0[i] = 0.0f;
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT1.get_capacity(); ++i) {
                if (cT1.is_valid_element(i)) cT1[i] = 0.0f;
            }
        }

        if ((F == FNX_Q4_K || F == FNX_Q5_K) && (a.n_ff_exp & 255u) == 0u) {
            // Superblock-hoisted Q4_K/Q5_K (6 KB TGSRAM! Reads d/dmin/scales/qh ONCE per 256 elems, ql ONCE per 64!)
            constexpr ulong BLK_B = (F == FNX_Q4_K) ? 144ul : 176ul;
            constexpr uint  QS_O  = (F == FNX_Q4_K) ? 16u : 48u;
            const uint n_sb = a.n_ff_exp >> 8;
            for (uint sb = 0u; sb < n_sb; ++sb) {
                device const uchar* b = dp + ulong(sb) * BLK_B;
                const half2 dd = *(device const half2*)b;
                const float d = float(dd.x), dm = -float(dd.y);
                device const uint* sp = (device const uint*)(b + 4u);
                const uint sc0 = sp[0], sc1 = sp[1], sc2 = sp[2];
                uint4 hq = uint4(0u);
                if (F == FNX_Q5_K) hq = *(device const uint4*)(b + 16u + 16u * h_idx);
                const uint hv[4] = {hq.x, hq.y, hq.z, hq.w};
                for (uint ch = 0u; ch < 4u; ++ch) {
                    const uint4 lq = *(device const uint4*)(b + QS_O + 32u * ch + 16u * h_idx);
                    const uint lv[4] = {lq.x, lq.y, lq.z, lq.w};
                    #pragma unroll
                    for (uint hi = 0u; hi < 2u; ++hi) {
                        const uint k0 = sb * 256u + ch * 64u + hi * 32u;
                        const uint ui = (ch << 1) + hi;
                        uint su, mu;
                        m4_scale_min_k4_u32(ui, sc0, sc1, sc2, su, mu);
                        const half ds = half(d * float(su)), ms = half(dm * float(mu));
                        const uint sh = hi * 4u;
                        half4 wd[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint q = (lv[j] >> sh) & 0x0F0F0F0Fu;
                            if (F == FNX_Q5_K) q |= ((hv[j] >> ui) & 0x01010101u) << 4;
                            wd[j] = fma(half4(as_type<uchar4>(q)), ds, ms);
                        }
                        const half4 vx0 = ok0 ? half4(clamp(*(device const float4*)(moe_h + x_off0 + k0 + j4 * 4u), -65500.0f, 65500.0f)) : half4(0.0h);
                        const half4 vx1 = ok1 ? half4(clamp(*(device const float4*)(moe_h + x_off1 + k0 + j4 * 4u), -65500.0f, 65500.0f)) : half4(0.0h);
                        if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                        *dst_x0 = vx0;
                        if (has_hi) *dst_x1 = vx1;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        op.run(tX0, tW, cT0);
                        if (has_hi) op.run(tX1, tW, cT1);
                    }
                }
            }
        } else {
            for (uint k0 = 0u; k0 < a.n_ff_exp; k0 += 32u) {
                const uint u16 = (k0 >> 4) + h_idx;
                half4 wd[4];
                M4Dec16<F>::decode(dp, u16, wd, tab);
                const half4 vx0 = ok0 ? half4(clamp(*(device const float4*)(moe_h + x_off0 + k0 + j4 * 4u), -65500.0f, 65500.0f)) : half4(0.0h);
                const half4 vx1 = ok1 ? half4(clamp(*(device const float4*)(moe_h + x_off1 + k0 + j4 * 4u), -65500.0f, 65500.0f)) : half4(0.0h);

                if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                *dst_x0 = vx0;
                if (has_hi) *dst_x1 = vx1;

                threadgroup_barrier(mem_flags::mem_threadgroup);

                op.run(tX0, tW, cT0);
                if (has_hi) op.run(tX1, tW, cT1);
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) {
                auto idx = cT0.get_multidimensional_index(i);
                const uint r = row_base + uint(idx[0]);
                const uint t = uint(idx[1]);
                if (t < rem && r < a.n_embd) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + t];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + t];
                    moe_ye[(ulong(tok) * a.topk + slt) * a.n_embd + r] = cT0[i];
                }
            }
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT1.get_capacity(); ++i) {
                if (cT1.is_valid_element(i)) {
                    auto idx = cT1.get_multidimensional_index(i);
                    const uint r = row_base + uint(idx[0]);
                    const uint t = 16u + uint(idx[1]);
                    if (t < rem && r < a.n_embd) {
                        const uint tok = plan[G4_P_TOK + off0 + k_tok + t];
                        const uint slt = plan[G4_P_SLT + off0 + k_tok + t];
                        moe_ye[(ulong(tok) * a.topk + slt) * a.n_embd + r] = cT1[i];
                    }
                }
            }
        }
    }
}

#define G4_M4_MOE_INST(NAME, F) \
    template [[host_name("g4_m4_moe_gu_pf_" #NAME)]]   kernel decltype(g4_m4_moe_gu_pf_t<F>)   g4_m4_moe_gu_pf_t<F>; \
    template [[host_name("g4_m4_moe_down_pf_" #NAME)]] kernel decltype(g4_m4_moe_down_pf_t<F>) g4_m4_moe_down_pf_t<F>;

G4_M4_MOE_INST(q8_0,    FNX_Q8_0)
G4_M4_MOE_INST(q6_k,    FNX_Q6_K)
G4_M4_MOE_INST(q5_k,    FNX_Q5_K)
G4_M4_MOE_INST(q4_k,    FNX_Q4_K)
G4_M4_MOE_INST(q3_k,    FNX_Q3_K)
G4_M4_MOE_INST(q2_k,    FNX_Q2_K)
G4_M4_MOE_INST(q4_0,    FNX_Q4_0)
G4_M4_MOE_INST(q4_1,    FNX_Q4_1)
G4_M4_MOE_INST(q5_0,    FNX_Q5_0)
G4_M4_MOE_INST(q5_1,    FNX_Q5_1)
G4_M4_MOE_INST(q2_0,    FNX_Q2_0)
G4_M4_MOE_INST(iq4_nl,  FNX_IQ4_NL)
G4_M4_MOE_INST(iq4_xs,  FNX_IQ4_XS)
G4_M4_MOE_INST(iq3_s,   FNX_IQ3_S)
G4_M4_MOE_INST(iq3_xxs, FNX_IQ3_XXS)
G4_M4_MOE_INST(iq2_xxs, FNX_IQ2_XXS)
G4_M4_MOE_INST(iq2_xs,  FNX_IQ2_XS)
G4_M4_MOE_INST(iq2_s,   FNX_IQ2_S)
G4_M4_MOE_INST(bf16,    FNX_BF16)
G4_M4_MOE_INST(f16,     FNX_F16)
G4_M4_MOE_INST(f32,     FNX_F32)

// =================================================================================================
// 5. Gemma 4 MLX Affine Grouped MoE Prefill (Metal 4 matmul2d -> Native M5 Max NAX + Apple7-9 MPP)
// =================================================================================================
struct G4M4MlxMoeArgs {
    ulong w_gu_stride_u32;
    ulong sb_gu_stride_u16;
    ulong w_dn_stride_u32;
    ulong sb_dn_stride_u16;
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
    uint tile_m;
};

static inline float g4_m4_mlx_sb(ushort raw, uint is_f16) {
    return is_f16 ? float(as_type<half>(raw)) : as_type<float>(uint(raw) << 16);
}

template <int BITS>
static inline void g4_m4_mlx_dec16(device const uint* wr, device const ushort* sr, device const ushort* br,
                                   uint u16, uint group_shift, uint sb_is_f16, thread half4 (&out)[4]) {
    const uint g = (u16 << 4) >> group_shift;
    const half sc = half(g4_m4_mlx_sb(sr[g], sb_is_f16));
    const half bi = half(g4_m4_mlx_sb(br[g], sb_is_f16));
    if (BITS == 4) {
        device const uint* p = wr + u16 * 2u;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint w = p[k];
            const half2 p0 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            const half2 p1 = as_type<half2>(((w >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            const half2 p2 = as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            const half2 p3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
            out[2 * k + 0] = fma(half4(p0.x, p1.x, p2.x, p3.x), sc, bi);
            out[2 * k + 1] = fma(half4(p0.y, p1.y, p2.y, p3.y), sc, bi);
        }
    } else if (BITS == 8) {
        device const uint* p = wr + u16 * 4u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[k] = fma(half4(as_type<uchar4>(p[k])), sc, bi);
        }
    } else if (BITS == 2) {
        const uint w = wr[u16];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint s = uint(k * 8);
            const half4 q = half4(half((w >> s) & 3u), half((w >> (s + 2u)) & 3u),
                                  half((w >> (s + 4u)) & 3u), half((w >> (s + 6u)) & 3u));
            out[k] = fma(q, sc, bi);
        }
    } else if (BITS == 3) {
        device const uint* p = wr + (u16 >> 1) * 3u;
        uint w0, w1;
        if ((u16 & 1u) == 0u) {
            w0 = p[0];
            w1 = p[1];
        } else {
            const uint p1 = p[1], p2 = p[2];
            w0 = (p1 >> 16) | (p2 << 16);
            w1 = p2 >> 16;
        }
        out[0] = fma(half4(half(w0 & 7u), half((w0 >> 3) & 7u), half((w0 >> 6) & 7u), half((w0 >> 9) & 7u)), sc, bi);
        out[1] = fma(half4(half((w0 >> 12) & 7u), half((w0 >> 15) & 7u), half((w0 >> 18) & 7u), half((w0 >> 21) & 7u)), sc, bi);
        out[2] = fma(half4(half((w0 >> 24) & 7u), half((w0 >> 27) & 7u), half(((w0 >> 30) | (w1 << 2)) & 7u), half((w1 >> 1) & 7u)), sc, bi);
        out[3] = fma(half4(half((w1 >> 4) & 7u), half((w1 >> 7) & 7u), half((w1 >> 10) & 7u), half((w1 >> 13) & 7u)), sc, bi);
    } else if (BITS == 5) {
        device const uint* p = wr + (u16 >> 1) * 5u;
        uint w0, w1, w2;
        if ((u16 & 1u) == 0u) {
            w0 = p[0];
            w1 = p[1];
            w2 = p[2];
        } else {
            const uint p2 = p[2], p3 = p[3], p4 = p[4];
            w0 = (p2 >> 16) | (p3 << 16);
            w1 = (p3 >> 16) | (p4 << 16);
            w2 = p4 >> 16;
        }
        out[0] = fma(half4(half(w0 & 31u), half((w0 >> 5) & 31u), half((w0 >> 10) & 31u), half((w0 >> 15) & 31u)), sc, bi);
        out[1] = fma(half4(half((w0 >> 20) & 31u), half((w0 >> 25) & 31u), half(((w0 >> 30) | (w1 << 2)) & 31u), half((w1 >> 3) & 31u)), sc, bi);
        out[2] = fma(half4(half((w1 >> 8) & 31u), half((w1 >> 13) & 31u), half((w1 >> 18) & 31u), half((w1 >> 23) & 31u)), sc, bi);
        out[3] = fma(half4(half(((w1 >> 28) | (w2 << 4)) & 31u), half((w2 >> 1) & 31u), half((w2 >> 6) & 31u), half((w2 >> 11) & 31u)), sc, bi);
    } else { // BITS == 6
        device const uint* p = wr + u16 * 3u;
        const uint w0 = p[0], w1 = p[1], w2 = p[2];
        out[0] = fma(half4(half(w0 & 63u), half((w0 >> 6) & 63u), half((w0 >> 12) & 63u), half((w0 >> 18) & 63u)), sc, bi);
        out[1] = fma(half4(half((w0 >> 24) & 63u), half(((w0 >> 30) | (w1 << 2)) & 63u), half((w1 >> 4) & 63u), half((w1 >> 10) & 63u)), sc, bi);
        out[2] = fma(half4(half((w1 >> 16) & 63u), half((w1 >> 22) & 63u), half(((w1 >> 28) | (w2 << 4)) & 63u), half((w2 >> 2) & 63u)), sc, bi);
        out[3] = fma(half4(half((w2 >> 8) & 63u), half((w2 >> 14) & 63u), half((w2 >> 20) & 63u), half((w2 >> 26) & 63u)), sc, bi);
    }
}

template <int BITS, int NT>
static inline void g4_m4_mlx_gu_small(device const uint* Wg, device const ushort* Sg, device const ushort* Bg,
                                      device const uint* Wu, device const ushort* Su, device const ushort* Bu,
                                      device const half* xh, device uchar* moe_h_raw,
                                      device const uint* plan, uint e, uint off0, uint row_base, ushort tid,
                                      constant G4M4MlxMoeArgs& a) {
    const uint row = row_base + (uint(tid) >> 2);
    const uint li  = uint(tid) & 3u;
    if (row >= a.n_ff_exp) return;
    const ulong wo = ulong(e) * a.w_gu_stride_u32  + ulong(row) * a.w_gu_row_u32;
    const ulong so = ulong(e) * a.sb_gu_stride_u16 + ulong(row) * a.sb_gu_row_u16;

    uint toks[NT], slts[NT];
    ulong xoff[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        toks[t] = plan[G4_P_TOK + off0 + uint(t)];
        slts[t] = plan[G4_P_SLT + off0 + uint(t)];
        xoff[t] = ulong(toks[t]) * a.n_embd;
    }
    float ag[NT], au[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
    const uint U16 = a.n_embd >> 4;
    for (uint u16 = li; u16 < U16; u16 += 4u) {
        float4 xv[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            device const half4* xp = (device const half4*)(xh + xoff[t] + u16 * 16u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) xv[t][j] = float4(xp[j]);
        }
        half4 w[4];
        g4_m4_mlx_dec16<BITS>(Wg + wo, Sg + so, Bg + so, u16, a.group_shift, a.sb_is_f16, w);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            ag[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
        g4_m4_mlx_dec16<BITS>(Wu + wo, Su + so, Bu + so, u16, a.group_shift, a.sb_is_f16, w);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            au[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
    }
    const uint act_mode = (a.tile_m >> 16) & 1u;
    const bool h16_out  = ((a.tile_m >> 17) & 1u) != 0u;
    device float* moe_hf = (device float*)moe_h_raw;
    device half*  moe_hh = (device half*)moe_h_raw;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        ag[t] += simd_shuffle_xor(ag[t], 2); ag[t] += simd_shuffle_xor(ag[t], 1);
        au[t] += simd_shuffle_xor(au[t], 2); au[t] += simd_shuffle_xor(au[t], 1);
        if (li == 0u) {
            const ulong out_idx = (ulong(toks[t]) * a.topk + slts[t]) * a.n_ff_exp + row;
            const float val = g4_m4_gate_act(ag[t], act_mode) * au[t];
            if (h16_out) moe_hh[out_idx] = half(clamp(val, -65500.0f, 65500.0f));
            else         moe_hf[out_idx] = val;
        }
    }
}

template <int BITS>
kernel void g4_m4_moe_gu_pf_mlx_t(device const uint* Wg      [[buffer(0)]],
                                  device const ushort* Sg    [[buffer(1)]],
                                  device const ushort* Bg    [[buffer(2)]],
                                  device const uint* Wu      [[buffer(3)]],
                                  device const ushort* Su    [[buffer(4)]],
                                  device const ushort* Bu    [[buffer(5)]],
                                  device const half* xh      [[buffer(6)]],
                                  device uchar* moe_h_raw    [[buffer(7)]],
                                  device const uint* plan    [[buffer(8)]],
                                  constant G4M4MlxMoeArgs& a [[buffer(9)]],
                                  uint2 tg                   [[threadgroup_position_in_grid]],
                                  ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row_base = tg.x * 32u;
    if (row_base >= a.n_ff_exp) return;

    if (cnt == 1u) { g4_m4_mlx_gu_small<BITS, 1>(Wg, Sg, Bg, Wu, Su, Bu, xh, moe_h_raw, plan, e, off0, row_base, tid, a); return; }
    if (cnt == 2u) { g4_m4_mlx_gu_small<BITS, 2>(Wg, Sg, Bg, Wu, Su, Bu, xh, moe_h_raw, plan, e, off0, row_base, tid, a); return; }
    if (cnt == 3u) { g4_m4_mlx_gu_small<BITS, 3>(Wg, Sg, Bg, Wu, Su, Bu, xh, moe_h_raw, plan, e, off0, row_base, tid, a); return; }

    // BM=64 (single 64x32 NAX tile when rem>32!), BN=32 (64 thr Gate + 64 thr Up), BK=32 (8 KB TGSRAM -> 4 TGs/core!)
    threadgroup half sX[64][32];
    threadgroup half sWg[32][32];
    threadgroup half sWu[32][32];

    const bool is_up = (tid >= 64u);
    const uint wt_id = is_up ? (uint(tid) - 64u) : uint(tid);
    const uint r_loc = wt_id >> 1;
    const uint h_idx = wt_id & 1u;
    const uint gr = min(row_base + r_loc, a.n_ff_exp - 1u);
    const ulong w_off  = ulong(e) * a.w_gu_stride_u32  + ulong(gr) * a.w_gu_row_u32;
    const ulong sb_off = ulong(e) * a.sb_gu_stride_u16 + ulong(gr) * a.sb_gu_row_u16;
    device const uint*   wp = (is_up ? Wu : Wg) + w_off;
    device const ushort* sp = (is_up ? Su : Sg) + sb_off;
    device const ushort* bp = (is_up ? Bu : Bg) + sb_off;
    threadgroup half4* dst_w = (threadgroup half4*)(is_up ? &sWu[r_loc][h_idx * 16u] : &sWg[r_loc][h_idx * 16u]);

    // 128 threads load 32 rows x 32 halfs via 16-byte uint4 loads (up to 64 tokens per weight read!)
    const uint cc0 = uint(tid) >> 2;
    const uint j8  = uint(tid) & 3u;
    threadgroup uint4* dst_x0 = (threadgroup uint4*)(&sX[cc0][j8 * 8u]);
    threadgroup uint4* dst_x1 = (threadgroup uint4*)(&sX[cc0 + 32u][j8 * 8u]);

    using tX64_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    using tX32_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    using tW_t   = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    tX64_t tX64(&sX[0][0],  extents<int32_t, 32, 64>());
    tX32_t tX32(&sX[0][0],  extents<int32_t, 32, 32>());
    tW_t   tWg(&sWg[0][0],  extents<int32_t, 32, 32>());
    tW_t   tWu(&sWu[0][0],  extents<int32_t, 32, 32>());

    constexpr auto desc64 = matmul2d_descriptor(
        64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc32 = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc64, execution_simdgroups<4>> op64;
    matmul2d<desc32, execution_simdgroups<4>> op32;

    const uint act_mode = (a.tile_m >> 16) & 1u;
    const bool h16_out  = ((a.tile_m >> 17) & 1u) != 0u;
    device float* moe_hf = (device float*)moe_h_raw;
    device half*  moe_hh = (device half*)moe_h_raw;
    const bool full_n = (row_base + 32u <= a.n_ff_exp);

    for (uint k_tok = 0u; k_tok < cnt; k_tok += 64u) {
        const uint rem = min(64u, cnt - k_tok);
        const bool has_hi = (rem > 32u);
        const bool ok0 = (cc0 < rem);
        const bool ok1 = has_hi && ((cc0 + 32u) < rem);
        const ulong x_off0 = ok0 ? (ulong(plan[G4_P_TOK + off0 + k_tok + cc0]) * a.n_embd) : 0ul;
        const ulong x_off1 = ok1 ? (ulong(plan[G4_P_TOK + off0 + k_tok + cc0 + 32u]) * a.n_embd) : 0ul;

        if (has_hi) {
            auto cG = op64.template get_destination_cooperative_tensor<tX64_t, tW_t, float>();
            auto cU = op64.template get_destination_cooperative_tensor<tX64_t, tW_t, float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
            }
            for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
                const uint u16 = (k0 >> 4) + h_idx;
                half4 wd[4];
                g4_m4_mlx_dec16<BITS>(wp, sp, bp, u16, a.group_shift, a.sb_is_f16, wd);
                const uint4 vx0 = ok0 ? *(device const uint4*)(xh + x_off0 + k0 + j8 * 8u) : uint4(0u);
                const uint4 vx1 = ok1 ? *(device const uint4*)(xh + x_off1 + k0 + j8 * 8u) : uint4(0u);
                if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                *dst_x0 = vx0;
                *dst_x1 = vx1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op64.run(tX64, tWg, cG);
                op64.run(tX64, tWu, cU);
            }
            if (h16_out) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup half* sOut0 = &sWg[0][0]; // 32 x 32 halfs
                threadgroup half* sOut1 = &sWu[0][0]; // 32 x 32 halfs
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                    if (cG.is_valid_element(i)) {
                        auto idx = cG.get_multidimensional_index(i);
                        const uint rl = uint(idx[0]);
                        const uint t  = uint(idx[1]);
                        const float val = g4_m4_gate_act(cG[i], act_mode) * cU[i];
                        const half hv = half(clamp(val, -65500.0f, 65500.0f));
                        if (t < 32u) sOut0[t * 32u + rl] = hv;
                        else         sOut1[(t - 32u) * 32u + rl] = hv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint rc = j8 * 8u;
                if (ok0) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + cc0];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + cc0];
                    device half* dst = moe_hh + (ulong(tok) * a.topk + slt) * a.n_ff_exp + row_base;
                    if (full_n) *(device uint4*)(dst + rc) = *(threadgroup const uint4*)(sOut0 + cc0 * 32u + rc);
                    else for (uint c = rc; c < rc + 8u && row_base + c < a.n_ff_exp; ++c) dst[c] = sOut0[cc0 * 32u + c];
                }
                if (ok1) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + cc0 + 32u];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + cc0 + 32u];
                    device half* dst = moe_hh + (ulong(tok) * a.topk + slt) * a.n_ff_exp + row_base;
                    if (full_n) *(device uint4*)(dst + rc) = *(threadgroup const uint4*)(sOut1 + cc0 * 32u + rc);
                    else for (uint c = rc; c < rc + 8u && row_base + c < a.n_ff_exp; ++c) dst[c] = sOut1[cc0 * 32u + c];
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                    if (cG.is_valid_element(i)) {
                        auto idx = cG.get_multidimensional_index(i);
                        const uint r = row_base + uint(idx[0]);
                        const uint t = uint(idx[1]);
                        if (t < rem && r < a.n_ff_exp) {
                            const uint tok = plan[G4_P_TOK + off0 + k_tok + t];
                            const uint slt = plan[G4_P_SLT + off0 + k_tok + t];
                            moe_hf[(ulong(tok) * a.topk + slt) * a.n_ff_exp + r] = g4_m4_gate_act(cG[i], act_mode) * cU[i];
                        }
                    }
                }
            }
        } else {
            auto cG = op32.template get_destination_cooperative_tensor<tX32_t, tW_t, float>();
            auto cU = op32.template get_destination_cooperative_tensor<tX32_t, tW_t, float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
            }
            for (uint k0 = 0u; k0 < a.n_embd; k0 += 32u) {
                const uint u16 = (k0 >> 4) + h_idx;
                half4 wd[4];
                g4_m4_mlx_dec16<BITS>(wp, sp, bp, u16, a.group_shift, a.sb_is_f16, wd);
                const uint4 vx0 = ok0 ? *(device const uint4*)(xh + x_off0 + k0 + j8 * 8u) : uint4(0u);
                if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                *dst_x0 = vx0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op32.run(tX32, tWg, cG);
                op32.run(tX32, tWu, cU);
            }
            if (h16_out) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup half* sOut0 = &sWg[0][0];
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                    if (cG.is_valid_element(i)) {
                        auto idx = cG.get_multidimensional_index(i);
                        const float val = g4_m4_gate_act(cG[i], act_mode) * cU[i];
                        sOut0[uint(idx[1]) * 32u + uint(idx[0])] = half(clamp(val, -65500.0f, 65500.0f));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint rc = j8 * 8u;
                if (ok0) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + cc0];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + cc0];
                    device half* dst = moe_hh + (ulong(tok) * a.topk + slt) * a.n_ff_exp + row_base;
                    if (full_n) *(device uint4*)(dst + rc) = *(threadgroup const uint4*)(sOut0 + cc0 * 32u + rc);
                    else for (uint c = rc; c < rc + 8u && row_base + c < a.n_ff_exp; ++c) dst[c] = sOut0[cc0 * 32u + c];
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
                    if (cG.is_valid_element(i)) {
                        auto idx = cG.get_multidimensional_index(i);
                        const uint r = row_base + uint(idx[0]);
                        const uint t = uint(idx[1]);
                        if (t < rem && r < a.n_ff_exp) {
                            const uint tok = plan[G4_P_TOK + off0 + k_tok + t];
                            const uint slt = plan[G4_P_SLT + off0 + k_tok + t];
                            moe_hf[(ulong(tok) * a.topk + slt) * a.n_ff_exp + r] = g4_m4_gate_act(cG[i], act_mode) * cU[i];
                        }
                    }
                }
            }
        }
    }
}

template <int BITS, int NT>
static inline void g4_m4_mlx_dn_small(device const uint* Wd, device const ushort* Sd, device const ushort* Bd,
                                      device const uchar* moe_h_raw, device uchar* moe_ye_raw,
                                      device const uint* plan, uint e, uint off0, uint row_base, ushort tid,
                                      constant G4M4MlxMoeArgs& a) {
    const uint grp = uint(tid) >> 2;
    const uint li  = uint(tid) & 3u;
    const uint r0 = row_base + grp * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= a.n_embd) return;
    const uint r1c = min(r1, a.n_embd - 1u);
    const ulong ew  = ulong(e) * a.w_dn_stride_u32;
    const ulong esb = ulong(e) * a.sb_dn_stride_u16;
    device const uint*   w0 = Wd + ew  + ulong(r0)  * a.w_dn_row_u32;
    device const ushort* s0 = Sd + esb + ulong(r0)  * a.sb_dn_row_u16;
    device const ushort* b0 = Bd + esb + ulong(r0)  * a.sb_dn_row_u16;
    device const uint*   w1 = Wd + ew  + ulong(r1c) * a.w_dn_row_u32;
    device const ushort* s1 = Sd + esb + ulong(r1c) * a.sb_dn_row_u16;
    device const ushort* b1 = Bd + esb + ulong(r1c) * a.sb_dn_row_u16;

    uint toks[NT], slts[NT];
    ulong hoff[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        toks[t] = plan[G4_P_TOK + off0 + uint(t)];
        slts[t] = plan[G4_P_SLT + off0 + uint(t)];
        hoff[t] = (ulong(toks[t]) * a.topk + slts[t]) * a.n_ff_exp;
    }
    float a0[NT], a1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    const bool h16_in   = ((a.tile_m >> 17) & 1u) != 0u;
    const bool ye_bf16  = ((a.tile_m >> 18) & 1u) != 0u;
    device const float* moe_hf = (device const float*)moe_h_raw;
    device const half*  moe_hh = (device const half*)moe_h_raw;
    device float*  moe_ye_f = (device float*)moe_ye_raw;
    device ushort* moe_ye_b = (device ushort*)moe_ye_raw;
    const uint U16 = a.n_ff_exp >> 4;
    for (uint u16 = li; u16 < U16; u16 += 4u) {
        float4 xv[NT][4];
        if (h16_in) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                device const half4* xp = (device const half4*)(moe_hh + hoff[t] + u16 * 16u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) xv[t][j] = float4(xp[j]);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(moe_hf + hoff[t] + u16 * 16u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) xv[t][j] = xp[j];
            }
        }
        half4 w[4];
        g4_m4_mlx_dec16<BITS>(w0, s0, b0, u16, a.group_shift, a.sb_is_f16, w);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            a0[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
        g4_m4_mlx_dec16<BITS>(w1, s1, b1, u16, a.group_shift, a.sb_is_f16, w);
        #pragma unroll
        for (int t = 0; t < NT; ++t)
            a1[t] += dot(float4(w[0]), xv[t][0]) + dot(float4(w[1]), xv[t][1]) +
                     dot(float4(w[2]), xv[t][2]) + dot(float4(w[3]), xv[t][3]);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        a0[t] += simd_shuffle_xor(a0[t], 2); a0[t] += simd_shuffle_xor(a0[t], 1);
        a1[t] += simd_shuffle_xor(a1[t], 2); a1[t] += simd_shuffle_xor(a1[t], 1);
        if (li == 0u) {
            const ulong yoff = (ulong(toks[t]) * a.topk + slts[t]) * a.n_embd;
            if (ye_bf16) {
                uint u0 = as_type<uint>(a0[t]);
                moe_ye_b[yoff + r0] = ushort((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16);
                if (r1 < a.n_embd) {
                    uint u1 = as_type<uint>(a1[t]);
                    moe_ye_b[yoff + r1] = ushort((u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
                }
            } else {
                moe_ye_f[yoff + r0] = a0[t];
                if (r1 < a.n_embd) moe_ye_f[yoff + r1] = a1[t];
            }
        }
    }
}

template <int BITS>
kernel void g4_m4_moe_dn_pf_mlx_t(device const uint* Wd      [[buffer(0)]],
                                  device const ushort* Sd    [[buffer(1)]],
                                  device const ushort* Bd    [[buffer(2)]],
                                  device const uchar* moe_h_raw [[buffer(3)]],
                                  device uchar* moe_ye_raw   [[buffer(4)]],
                                  device const uint* plan    [[buffer(5)]],
                                  constant G4M4MlxMoeArgs& a [[buffer(6)]],
                                  uint2 tg                   [[threadgroup_position_in_grid]],
                                  ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint ai = tg.y;
    if (ai >= plan[G4_P_NACT]) return;
    const uint e    = plan[G4_P_EID + ai];
    const uint off0 = plan[G4_P_OFF + ai];
    const uint cnt  = plan[G4_P_CNT + ai];
    const uint row_base = tg.x * 64u;
    if (row_base >= a.n_embd) return;

    if (cnt == 1u) { g4_m4_mlx_dn_small<BITS, 1>(Wd, Sd, Bd, moe_h_raw, moe_ye_raw, plan, e, off0, row_base, tid, a); return; }
    if (cnt == 2u) { g4_m4_mlx_dn_small<BITS, 2>(Wd, Sd, Bd, moe_h_raw, moe_ye_raw, plan, e, off0, row_base, tid, a); return; }

    // BM=64 (single 64x64 NAX tile when rem>32!), BN=64, BK=32 (8 KB TGSRAM -> 4 TGs/core, coalesced uint4/float4 epilogue!)
    threadgroup half sX[64][32];
    threadgroup half sW[64][32];

    const uint r_loc = uint(tid) >> 1;
    const uint h_idx = uint(tid) & 1u;
    const uint gr = min(row_base + r_loc, a.n_embd - 1u);
    device const uint*   dp = Wd + ulong(e) * a.w_dn_stride_u32  + ulong(gr) * a.w_dn_row_u32;
    device const ushort* sp = Sd + ulong(e) * a.sb_dn_stride_u16 + ulong(gr) * a.sb_dn_row_u16;
    device const ushort* bp = Bd + ulong(e) * a.sb_dn_stride_u16 + ulong(gr) * a.sb_dn_row_u16;
    threadgroup half4* dst_w = (threadgroup half4*)(&sW[r_loc][h_idx * 16u]);

    const uint cc0 = uint(tid) >> 2;
    const uint j8  = uint(tid) & 3u;
    threadgroup uint4* dst_x0u = (threadgroup uint4*)(&sX[cc0][j8 * 8u]);
    threadgroup uint4* dst_x1u = (threadgroup uint4*)(&sX[cc0 + 32u][j8 * 8u]);
    threadgroup half4* dst_x0h = (threadgroup half4*)(&sX[cc0][j8 * 8u]);
    threadgroup half4* dst_x1h = (threadgroup half4*)(&sX[cc0 + 32u][j8 * 8u]);

    using tX64_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    using tX32_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    using tW_t   = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tX64_t tX64(&sX[0][0], extents<int32_t, 32, 64>());
    tX32_t tX32(&sX[0][0], extents<int32_t, 32, 32>());
    tW_t   tW(&sW[0][0],   extents<int32_t, 32, 64>());

    constexpr auto desc64 = matmul2d_descriptor(
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc32 = matmul2d_descriptor(
        32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc64, execution_simdgroups<4>> op64;
    matmul2d<desc32, execution_simdgroups<4>> op32;

    const bool h16_in   = ((a.tile_m >> 17) & 1u) != 0u;
    const bool ye_bf16  = ((a.tile_m >> 18) & 1u) != 0u;
    device const float* moe_hf = (device const float*)moe_h_raw;
    device const half*  moe_hh = (device const half*)moe_h_raw;
    device float*  moe_ye_f = (device float*)moe_ye_raw;
    device ushort* moe_ye_b = (device ushort*)moe_ye_raw;
    const bool full_n = (row_base + 64u <= a.n_embd);

    for (uint k_tok = 0u; k_tok < cnt; k_tok += 64u) {
        const uint rem = min(64u, cnt - k_tok);
        const bool has_hi = (rem > 32u);
        const bool ok0 = (cc0 < rem);
        const bool ok1 = has_hi && ((cc0 + 32u) < rem);
        const ulong x_off0 = ok0 ? ((ulong(plan[G4_P_TOK + off0 + k_tok + cc0]) * a.topk + plan[G4_P_SLT + off0 + k_tok + cc0]) * a.n_ff_exp) : 0ul;
        const ulong x_off1 = ok1 ? ((ulong(plan[G4_P_TOK + off0 + k_tok + cc0 + 32u]) * a.topk + plan[G4_P_SLT + off0 + k_tok + cc0 + 32u]) * a.n_ff_exp) : 0ul;

        if (has_hi) {
            auto cT = op64.template get_destination_cooperative_tensor<tX64_t, tW_t, float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            for (uint k0 = 0u; k0 < a.n_ff_exp; k0 += 32u) {
                const uint u16 = (k0 >> 4) + h_idx;
                half4 wd[4];
                g4_m4_mlx_dec16<BITS>(dp, sp, bp, u16, a.group_shift, a.sb_is_f16, wd);
                if (h16_in) {
                    const uint4 vx0 = ok0 ? *(device const uint4*)(moe_hh + x_off0 + k0 + j8 * 8u) : uint4(0u);
                    const uint4 vx1 = ok1 ? *(device const uint4*)(moe_hh + x_off1 + k0 + j8 * 8u) : uint4(0u);
                    if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                    *dst_x0u = vx0;
                    *dst_x1u = vx1;
                } else {
                    half4 vx0_a = half4(0.0h), vx0_b = half4(0.0h);
                    half4 vx1_a = half4(0.0h), vx1_b = half4(0.0h);
                    if (ok0) {
                        device const float4* xp0 = (device const float4*)(moe_hf + x_off0 + k0 + j8 * 8u);
                        vx0_a = half4(clamp(xp0[0], -65500.0f, 65500.0f));
                        vx0_b = half4(clamp(xp0[1], -65500.0f, 65500.0f));
                    }
                    if (ok1) {
                        device const float4* xp1 = (device const float4*)(moe_hf + x_off1 + k0 + j8 * 8u);
                        vx1_a = half4(clamp(xp1[0], -65500.0f, 65500.0f));
                        vx1_b = half4(clamp(xp1[1], -65500.0f, 65500.0f));
                    }
                    if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                    dst_x0h[0] = vx0_a; dst_x0h[1] = vx0_b;
                    dst_x1h[0] = vx1_a; dst_x1h[1] = vx1_b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op64.run(tX64, tW, cT);
            }
            if (ye_bf16) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup ushort* sOut0 = (threadgroup ushort*)(&sX[0][0]); // 32 x 64 bf16 = 4 KB
                threadgroup ushort* sOut1 = (threadgroup ushort*)(&sW[0][0]); // 32 x 64 bf16 = 4 KB
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint rl = uint(idx[0]);
                        const uint t  = uint(idx[1]);
                        const uint u  = as_type<uint>(cT[i]);
                        const ushort bv = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                        if (t < 32u) sOut0[t * 64u + rl] = bv;
                        else         sOut1[(t - 32u) * 64u + rl] = bv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint rc = j8 * 16u;
                if (ok0) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + cc0];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + cc0];
                    device ushort* dst = moe_ye_b + (ulong(tok) * a.topk + slt) * a.n_embd + row_base;
                    if (full_n) {
                        device uint4* du = (device uint4*)(dst + rc);
                        threadgroup const uint4* su = (threadgroup const uint4*)(sOut0 + cc0 * 64u + rc);
                        du[0] = su[0]; du[1] = su[1];
                    } else {
                        for (uint c = rc; c < rc + 16u && row_base + c < a.n_embd; ++c) dst[c] = sOut0[cc0 * 64u + c];
                    }
                }
                if (ok1) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + cc0 + 32u];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + cc0 + 32u];
                    device ushort* dst = moe_ye_b + (ulong(tok) * a.topk + slt) * a.n_embd + row_base;
                    if (full_n) {
                        device uint4* du = (device uint4*)(dst + rc);
                        threadgroup const uint4* su = (threadgroup const uint4*)(sOut1 + cc0 * 64u + rc);
                        du[0] = su[0]; du[1] = su[1];
                    } else {
                        for (uint c = rc; c < rc + 16u && row_base + c < a.n_embd; ++c) dst[c] = sOut1[cc0 * 64u + c];
                    }
                }
            } else {
                threadgroup float* sOut0 = (threadgroup float*)(&sX[0][0]); // 16 x 64 floats = 4 KB
                threadgroup float* sOut1 = (threadgroup float*)(&sW[0][0]); // 16 x 64 floats = 4 KB
                const uint rt = uint(tid) >> 3;         // 0..15
                const uint rc = (uint(tid) & 7u) * 8u;  // 8 floats = 2 float4s
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint t_lo = pass * 32u;
                    if (t_lo >= rem) break;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                        if (cT.is_valid_element(i)) {
                            auto idx = cT.get_multidimensional_index(i);
                            const uint t = uint(idx[1]);
                            if (t >= t_lo && t < t_lo + 32u) {
                                const uint tr = t - t_lo;
                                if (tr < 16u) sOut0[tr * 64u + uint(idx[0])] = cT[i];
                                else          sOut1[(tr - 16u) * 64u + uint(idx[0])] = cT[i];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (t_lo + rt < rem) {
                        const uint tok = plan[G4_P_TOK + off0 + k_tok + t_lo + rt];
                        const uint slt = plan[G4_P_SLT + off0 + k_tok + t_lo + rt];
                        device float* dst = moe_ye_f + (ulong(tok) * a.topk + slt) * a.n_embd + row_base;
                        if (full_n) {
                            device float4* df = (device float4*)(dst + rc);
                            threadgroup const float4* sf = (threadgroup const float4*)(sOut0 + rt * 64u + rc);
                            df[0] = sf[0]; df[1] = sf[1];
                        } else {
                            for (uint c = rc; c < rc + 8u && row_base + c < a.n_embd; ++c) dst[c] = sOut0[rt * 64u + c];
                        }
                    }
                    if (t_lo + 16u + rt < rem) {
                        const uint tok = plan[G4_P_TOK + off0 + k_tok + t_lo + 16u + rt];
                        const uint slt = plan[G4_P_SLT + off0 + k_tok + t_lo + 16u + rt];
                        device float* dst = moe_ye_f + (ulong(tok) * a.topk + slt) * a.n_embd + row_base;
                        if (full_n) {
                            device float4* df = (device float4*)(dst + rc);
                            threadgroup const float4* sf = (threadgroup const float4*)(sOut1 + rt * 64u + rc);
                            df[0] = sf[0]; df[1] = sf[1];
                        } else {
                            for (uint c = rc; c < rc + 8u && row_base + c < a.n_embd; ++c) dst[c] = sOut1[rt * 64u + c];
                        }
                    }
                }
            }
        } else {
            auto cT = op32.template get_destination_cooperative_tensor<tX32_t, tW_t, float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            for (uint k0 = 0u; k0 < a.n_ff_exp; k0 += 32u) {
                const uint u16 = (k0 >> 4) + h_idx;
                half4 wd[4];
                g4_m4_mlx_dec16<BITS>(dp, sp, bp, u16, a.group_shift, a.sb_is_f16, wd);
                if (h16_in) {
                    const uint4 vx0 = ok0 ? *(device const uint4*)(moe_hh + x_off0 + k0 + j8 * 8u) : uint4(0u);
                    if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                    *dst_x0u = vx0;
                } else {
                    half4 vx0_a = half4(0.0h), vx0_b = half4(0.0h);
                    if (ok0) {
                        device const float4* xp0 = (device const float4*)(moe_hf + x_off0 + k0 + j8 * 8u);
                        vx0_a = half4(clamp(xp0[0], -65500.0f, 65500.0f));
                        vx0_b = half4(clamp(xp0[1], -65500.0f, 65500.0f));
                    }
                    if (k_tok > 0u || k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
                    dst_x0h[0] = vx0_a; dst_x0h[1] = vx0_b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op32.run(tX32, tW, cT);
            }
            if (ye_bf16) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup ushort* sOut0 = (threadgroup ushort*)(&sW[0][0]);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint u = as_type<uint>(cT[i]);
                        sOut0[uint(idx[1]) * 64u + uint(idx[0])] = ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint rc = j8 * 16u;
                if (ok0) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + cc0];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + cc0];
                    device ushort* dst = moe_ye_b + (ulong(tok) * a.topk + slt) * a.n_embd + row_base;
                    if (full_n) {
                        device uint4* du = (device uint4*)(dst + rc);
                        threadgroup const uint4* su = (threadgroup const uint4*)(sOut0 + cc0 * 64u + rc);
                        du[0] = su[0]; du[1] = su[1];
                    } else {
                        for (uint c = rc; c < rc + 16u && row_base + c < a.n_embd; ++c) dst[c] = sOut0[cc0 * 64u + c];
                    }
                }
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float* sOut0 = (threadgroup float*)(&sX[0][0]);
                threadgroup float* sOut1 = (threadgroup float*)(&sW[0][0]);
                const uint rt = uint(tid) >> 3;
                const uint rc = (uint(tid) & 7u) * 8u;
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint t = uint(idx[1]);
                        if (t < 16u) sOut0[t * 64u + uint(idx[0])] = cT[i];
                        else         sOut1[(t - 16u) * 64u + uint(idx[0])] = cT[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rt < rem) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + rt];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + rt];
                    device float* dst = moe_ye_f + (ulong(tok) * a.topk + slt) * a.n_embd + row_base;
                    if (full_n) {
                        device float4* df = (device float4*)(dst + rc);
                        threadgroup const float4* sf = (threadgroup const float4*)(sOut0 + rt * 64u + rc);
                        df[0] = sf[0]; df[1] = sf[1];
                    } else {
                        for (uint c = rc; c < rc + 8u && row_base + c < a.n_embd; ++c) dst[c] = sOut0[rt * 64u + c];
                    }
                }
                if (16u + rt < rem) {
                    const uint tok = plan[G4_P_TOK + off0 + k_tok + 16u + rt];
                    const uint slt = plan[G4_P_SLT + off0 + k_tok + 16u + rt];
                    device float* dst = moe_ye_f + (ulong(tok) * a.topk + slt) * a.n_embd + row_base;
                    if (full_n) {
                        device float4* df = (device float4*)(dst + rc);
                        threadgroup const float4* sf = (threadgroup const float4*)(sOut1 + rt * 64u + rc);
                        df[0] = sf[0]; df[1] = sf[1];
                    } else {
                        for (uint c = rc; c < rc + 8u && row_base + c < a.n_embd; ++c) dst[c] = sOut1[rt * 64u + c];
                    }
                }
            }
        }
    }
}

#define G4_M4_MLX_MOE_INST(NAME, BITS) \
    template [[host_name("g4_m4_moe_gu_pf_mlx_" #NAME)]] kernel decltype(g4_m4_moe_gu_pf_mlx_t<BITS>) g4_m4_moe_gu_pf_mlx_t<BITS>; \
    template [[host_name("g4_m4_moe_dn_pf_mlx_" #NAME)]] kernel decltype(g4_m4_moe_dn_pf_mlx_t<BITS>) g4_m4_moe_dn_pf_mlx_t<BITS>;

G4_M4_MLX_MOE_INST(q2, 2)
G4_M4_MLX_MOE_INST(q3, 3)
G4_M4_MLX_MOE_INST(q4, 4)
G4_M4_MLX_MOE_INST(q5, 5)
G4_M4_MLX_MOE_INST(q6, 6)
G4_M4_MLX_MOE_INST(q8, 8)

// =================================================================================================
// 5b. 1-Pass Fused MLX Affine Metal 4 matmul2d Dense GEMM (ZERO Wh FP16 DRAM round-trip!)
//     BM in {32, 64}, BN = 64, BK = 32, 4 SGs (128 threads), 6-8 KB TGSM (4 TGs/core, 32 acc regs/thr!)
//     4-N-tile SLC swizzle keeps each 256-row Q4/Q8 weight strip 100% resident in L2/SLC across all M-tiles!
// =================================================================================================
struct FnxM4MlxGemmArgs {
    uint M;
    uint N;
    uint K;
    uint w_row_u32;
    uint sb_row_u16;
    uint group_shift;
    uint sb_is_f16;
    uint flags; // bits 0..1: swizzle mode (0=none, 1=swap_xy, 2=4-N-tile SLC swizzle)
};

template <int BITS, int BM, typename OutT>
kernel void fnx_m4_mlx_gemm_t(device const uint* W          [[buffer(0)]],
                              device const ushort* S        [[buffer(1)]],
                              device const ushort* B        [[buffer(2)]],
                              device const half* X          [[buffer(3)]],
                              device OutT* Y                [[buffer(4)]],
                              constant FnxM4MlxGemmArgs& a  [[buffer(5)]],
                              uint2 tg                      [[threadgroup_position_in_grid]],
                              ushort tid                    [[thread_index_in_threadgroup]]) {
    const uint sw = a.flags & 3u;
    uint bx, by;
    if (sw == 2u) {
        const uint gx = (a.N + 63u) >> 6;
        const uint gy = (a.M + uint(BM) - 1u) / uint(BM);
        const uint gid = tg.y * gx + tg.x;
        constexpr uint SW = 4u;
        const uint tiles_per_strip = SW * gy;
        const uint strip = gid / tiles_per_strip;
        const uint rem   = gid - strip * tiles_per_strip;
        const uint w     = min(SW, gx - strip * SW);
        by = rem / w;
        bx = strip * SW + (rem - by * w);
    } else if (sw == 1u) {
        bx = tg.y;
        by = tg.x;
    } else {
        bx = tg.x;
        by = tg.y;
    }

    const uint row_base = bx * 64u;
    const uint m_base   = by * uint(BM);
    if (row_base >= a.N || m_base >= a.M) return;

    threadgroup half sX[BM][32];
    threadgroup half sW[64][32];

    const uint r_loc = uint(tid) >> 1;
    const uint h_idx = uint(tid) & 1u;
    const uint gr = min(row_base + r_loc, a.N - 1u);
    device const uint*   dp = W + ulong(gr) * a.w_row_u32;
    device const ushort* sp = S + ulong(gr) * a.sb_row_u16;
    device const ushort* bp = B + ulong(gr) * a.sb_row_u16;
    threadgroup half4* dst_w = (threadgroup half4*)(&sW[r_loc][h_idx * 16u]);

    const uint cc0 = uint(tid) >> 2;
    const uint j8  = uint(tid) & 3u;
    const uint m0  = m_base + cc0;
    const bool ok0 = (m0 < a.M);
    device const half* xp0 = ok0 ? (X + ulong(m0) * a.K + j8 * 8u) : X;
    threadgroup uint4* dst_x0 = (threadgroup uint4*)(&sX[cc0][j8 * 8u]);

    const uint m1  = m_base + cc0 + 32u;
    const bool ok1 = (BM == 64) && (m1 < a.M);
    device const half* xp1 = ok1 ? (X + ulong(m1) * a.K + j8 * 8u) : X;
    threadgroup uint4* dst_x1 = (BM == 64) ? (threadgroup uint4*)(&sX[cc0 + 32u][j8 * 8u]) : dst_x0;

    using tX_t = tensor<threadgroup half, extents<int32_t, 32, BM>, tensor_inline>;
    using tW_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tX_t tX(&sX[0][0], extents<int32_t, 32, BM>());
    tW_t tW(&sW[0][0], extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cT = op.template get_destination_cooperative_tensor<tX_t, tW_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < a.K; k0 += 32u) {
        const uint u16 = (k0 >> 4) + h_idx;
        half4 wd[4];
        g4_m4_mlx_dec16<BITS>(dp, sp, bp, u16, a.group_shift, a.sb_is_f16, wd);
        const uint4 vx0 = ok0 ? *(device const uint4*)(xp0 + k0) : uint4(0u);
        uint4 vx1 = uint4(0u);
        if (BM == 64 && ok1) vx1 = *(device const uint4*)(xp1 + k0);
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 4; ++j) dst_w[j] = wd[j];
        *dst_x0 = vx0;
        if (BM == 64) *dst_x1 = vx1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, cT);
    }

    if (sizeof(OutT) == 2) {
        device half* Yh = (device half*)Y;
        const bool vec_n = (row_base + 64u <= a.N) && ((a.N & 7u) == 0u);
        const uint rc = j8 * 16u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (BM == 64) {
            threadgroup half* sOut0 = &sX[0][0]; // 32 x 64 half = 4 KB
            threadgroup half* sOut1 = &sW[0][0]; // 32 x 64 half = 4 KB
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint rl = uint(idx[0]);
                    const uint t  = uint(idx[1]);
                    const half hv = half(clamp(cT[i], -65500.0f, 65500.0f));
                    if (t < 32u) sOut0[t * 64u + rl] = hv;
                    else         sOut1[(t - 32u) * 64u + rl] = hv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ok0) {
                device half* dst = Yh + ulong(m0) * a.N + row_base;
                if (vec_n) {
                    device uint4* du = (device uint4*)(dst + rc);
                    threadgroup const uint4* su = (threadgroup const uint4*)(sOut0 + cc0 * 64u + rc);
                    du[0] = su[0]; du[1] = su[1];
                } else {
                    for (uint c = rc; c < rc + 16u && row_base + c < a.N; ++c) dst[c] = sOut0[cc0 * 64u + c];
                }
            }
            if (ok1) {
                device half* dst = Yh + ulong(m1) * a.N + row_base;
                if (vec_n) {
                    device uint4* du = (device uint4*)(dst + rc);
                    threadgroup const uint4* su = (threadgroup const uint4*)(sOut1 + cc0 * 64u + rc);
                    du[0] = su[0]; du[1] = su[1];
                } else {
                    for (uint c = rc; c < rc + 16u && row_base + c < a.N; ++c) dst[c] = sOut1[cc0 * 64u + c];
                }
            }
        } else {
            threadgroup half* sOut0 = &sW[0][0]; // 32 x 64 half = 4 KB
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    sOut0[uint(idx[1]) * 64u + uint(idx[0])] = half(clamp(cT[i], -65500.0f, 65500.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ok0) {
                device half* dst = Yh + ulong(m0) * a.N + row_base;
                if (vec_n) {
                    device uint4* du = (device uint4*)(dst + rc);
                    threadgroup const uint4* su = (threadgroup const uint4*)(sOut0 + cc0 * 64u + rc);
                    du[0] = su[0]; du[1] = su[1];
                } else {
                    for (uint c = rc; c < rc + 16u && row_base + c < a.N; ++c) dst[c] = sOut0[cc0 * 64u + c];
                }
            }
        }
    } else {
        device float* Yf = (device float*)Y;
        const bool vec_n = (row_base + 64u <= a.N) && ((a.N & 3u) == 0u);
        const uint rt = uint(tid) >> 3;        // 0..15
        const uint rc = (uint(tid) & 7u) * 8u; // 8 floats = 2 float4s
        if (BM == 64) {
            threadgroup float* sOut0 = (threadgroup float*)(&sX[0][0]); // 16 x 64 floats = 4 KB
            threadgroup float* sOut1 = (threadgroup float*)(&sW[0][0]); // 16 x 64 floats = 4 KB
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint t_lo = pass * 32u;
                if (m_base + t_lo >= a.M) break;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint t = uint(idx[1]);
                        if (t >= t_lo && t < t_lo + 32u) {
                            const uint tr = t - t_lo;
                            if (tr < 16u) sOut0[tr * 64u + uint(idx[0])] = cT[i];
                            else          sOut1[(tr - 16u) * 64u + uint(idx[0])] = cT[i];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint r0 = m_base + t_lo + rt;
                if (r0 < a.M) {
                    device float* dst = Yf + ulong(r0) * a.N + row_base;
                    if (vec_n) {
                        device float4* df = (device float4*)(dst + rc);
                        threadgroup const float4* sf = (threadgroup const float4*)(sOut0 + rt * 64u + rc);
                        df[0] = sf[0]; df[1] = sf[1];
                    } else {
                        for (uint c = rc; c < rc + 8u && row_base + c < a.N; ++c) dst[c] = sOut0[rt * 64u + c];
                    }
                }
                const uint r1 = m_base + t_lo + 16u + rt;
                if (r1 < a.M) {
                    device float* dst = Yf + ulong(r1) * a.N + row_base;
                    if (vec_n) {
                        device float4* df = (device float4*)(dst + rc);
                        threadgroup const float4* sf = (threadgroup const float4*)(sOut1 + rt * 64u + rc);
                        df[0] = sf[0]; df[1] = sf[1];
                    } else {
                        for (uint c = rc; c < rc + 8u && row_base + c < a.N; ++c) dst[c] = sOut1[rt * 64u + c];
                    }
                }
            }
        } else {
            threadgroup float* sOut0 = (threadgroup float*)(&sW[0][0]); // 16 x 64 floats = 4 KB
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint t_lo = pass * 16u;
                if (m_base + t_lo >= a.M) break;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint t = uint(idx[1]);
                        if (t >= t_lo && t < t_lo + 16u) {
                            sOut0[(t - t_lo) * 64u + uint(idx[0])] = cT[i];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint r0 = m_base + t_lo + rt;
                if (r0 < a.M) {
                    device float* dst = Yf + ulong(r0) * a.N + row_base;
                    if (vec_n) {
                        device float4* df = (device float4*)(dst + rc);
                        threadgroup const float4* sf = (threadgroup const float4*)(sOut0 + rt * 64u + rc);
                        df[0] = sf[0]; df[1] = sf[1];
                    } else {
                        for (uint c = rc; c < rc + 8u && row_base + c < a.N; ++c) dst[c] = sOut0[rt * 64u + c];
                    }
                }
            }
        }
    }
}

#define FNX_M4_MLX_GEMM_INST(NAME, BITS) \
    template [[host_name("fnx_m4_mlx_gemm_32_64_" #NAME)]]     kernel decltype(fnx_m4_mlx_gemm_t<BITS, 32, float>) fnx_m4_mlx_gemm_t<BITS, 32, float>; \
    template [[host_name("fnx_m4_mlx_gemm_64_64_" #NAME)]]     kernel decltype(fnx_m4_mlx_gemm_t<BITS, 64, float>) fnx_m4_mlx_gemm_t<BITS, 64, float>; \
    template [[host_name("fnx_m4_mlx_gemm_32_64_" #NAME "_f16")]] kernel decltype(fnx_m4_mlx_gemm_t<BITS, 32, half>)  fnx_m4_mlx_gemm_t<BITS, 32, half>; \
    template [[host_name("fnx_m4_mlx_gemm_64_64_" #NAME "_f16")]] kernel decltype(fnx_m4_mlx_gemm_t<BITS, 64, half>)  fnx_m4_mlx_gemm_t<BITS, 64, half>;

FNX_M4_MLX_GEMM_INST(q4, 4)
FNX_M4_MLX_GEMM_INST(q8, 8)

// =================================================================================================
// 6. Metal 4 MPP / Apple10 NAX FlashAttention2 Causal/SWA Prefill (supports FP16 & Q8_0 KV + Softcap)
//    Uses 4 simdgroups (128 threads): BQ x BK Q*K^T and P*V via hardware NAX matmul2d,
//    with 32-lane exact warp online softmax (BK = 32 -> 1 simd_max + 1 simd_sum per row!).
// =================================================================================================
struct BlkAttnM4Args {
    uint n_tok;
    uint pos0;
    uint n_head;
    uint n_head_kv;
    uint k_dim;
    uint v_dim;
    uint kv_cap;
    uint swa_win;
    uint kv_bits;
    float scale;
    float softcap;
    uint n_part;
};

template <uint DK, uint DV, uint BQ, uint BK>
kernel void blk_attn_pf_m4_t(device const float* q_in  [[buffer(0)]],
                             device const uchar* kv_k  [[buffer(1)]],
                             device const uchar* kv_v  [[buffer(2)]],
                             device const half* kv_ksc [[buffer(3)]],
                             device const half* kv_vsc [[buffer(4)]],
                             device uchar* out_raw     [[buffer(5)]],
                             constant BlkAttnM4Args& a [[buffer(6)]],
                             uint3 tg                  [[threadgroup_position_in_grid]],
                             ushort tid                [[thread_index_in_threadgroup]],
                             ushort sg                 [[simdgroup_index_in_threadgroup]],
                             ushort lane               [[thread_index_in_simdgroup]]) {
    constexpr uint KV_D   = (DK > DV) ? DK : DV;
    constexpr uint DK_V4  = DK >> 2;
    constexpr uint DV_V4  = DV >> 2;
    constexpr uint DK_NBLK = DK >> 5;
    constexpr uint DV_NBLK = DV >> 5;
    constexpr uint TOT_Q4 = BQ * DK_V4;
    constexpr uint TOT_K4 = BK * DK_V4;
    constexpr uint TOT_V4 = BK * DV_V4;
    constexpr uint ROWS_PER_SG = BQ / 4u;
    constexpr uint K_PER_LANE  = BK / 32u; // 1 for BK=32, 2 for BK=64
    constexpr float kLog2E = 1.4426950408889634f;

    const uint q0 = tg.x * BQ;
    const uint h  = tg.y;
    if (q0 >= a.n_tok || h >= a.n_head) return;

    const uint gqa = max(1u, a.n_head / a.n_head_kv);
    const uint kvh = h / gqa;
    const uint q_end = min(q0 + BQ, a.n_tok);
    const bool is_swa = (a.swa_win > 0u);
    const uint kv_hi = a.pos0 + q_end;
    const uint kv_lo = (is_swa && (a.pos0 + q0 + 1u > a.swa_win)) ? (a.pos0 + q0 + 1u - a.swa_win) : 0u;
    const bool no_wrap = (!is_swa) && (kv_hi <= a.kv_cap);
    const bool has_softcap = (a.softcap > 0.0f);
    const float scale_l2 = a.scale * kLog2E;
    const float inv_softcap = has_softcap ? (1.0f / a.softcap) : 0.0f;

    // Separate S_s and P_s eliminates the extra alias barrier (only 3 barriers/iter!);
    // m_reg & l_reg live in warp registers (0 B TGSRAM), and row_aux only holds BQ floats!
    threadgroup half  Q_s[BQ * DK];
    threadgroup half  KV_s[BK * KV_D];
    threadgroup float S_s[BQ * BK];
    threadgroup half  P_s[BQ * BK];
    threadgroup float row_aux[BQ];
    threadgroup atomic_uint tg_rescale;

    float m_reg[ROWS_PER_SG];
    float l_reg[ROWS_PER_SG];
    #pragma unroll
    for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
        m_reg[ri] = -INFINITY;
        l_reg[ri] = 0.0f;
    }

    // Load Q[q0..q0+BQ-1, h, 0..DK-1] FP32 -> Q_s FP16 once per TG
    for (uint idx = tid; idx < TOT_Q4; idx += 128u) {
        const uint qr = idx / DK_V4;
        const uint qc = idx - qr * DK_V4;
        const uint qt = q0 + qr;
        half4 qh = half4(0.0h);
        if (qt < a.n_tok) {
            const float4 qf = *(device const float4*)(q_in + (ulong(qt) * a.n_head + h) * DK + (qc << 2));
            qh = half4(clamp(qf, -65500.0f, 65500.0f));
        }
        *(threadgroup half4*)(Q_s + qr * DK + (qc << 2)) = qh;
    }

    device const half* kv_k16 = (device const half*)kv_k;
    device const half* kv_v16 = (device const half*)kv_v;
    device const char* kv_k8  = (device const char*)kv_k;
    device const char* kv_v8  = (device const char*)kv_v;

    using tQ_t = tensor<threadgroup half, extents<int32_t, int(DK), int(BQ)>, tensor_inline>;
    using tK_t = tensor<threadgroup half, extents<int32_t, int(DK), int(BK)>, tensor_inline>;
    using tP_t = tensor<threadgroup half, extents<int32_t, int(BK), int(BQ)>, tensor_inline>;
    using tV_t = tensor<threadgroup half, extents<int32_t, int(DV), int(BK)>, tensor_inline>;

    tQ_t tQ(Q_s,  extents<int32_t, int(DK), int(BQ)>());
    tK_t tK(KV_s, extents<int32_t, int(DK), int(BK)>());
    tP_t tP(P_s,  extents<int32_t, int(BK), int(BQ)>());
    tV_t tV(KV_s, extents<int32_t, int(DV), int(BK)>());

    constexpr auto descQK = matmul2d_descriptor(
        int(BQ), int(BK), int(DK), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        int(BQ), int(DV), int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO = opPV.template get_destination_cooperative_tensor<tP_t, tV_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    for (uint k0 = kv_lo; k0 < kv_hi; k0 += BK) {
        // 1. Load K[k0..k0+BK-1] -> KV_s
        if (a.kv_bits == 16u) {
            for (uint idx = tid; idx < TOT_K4; idx += 128u) {
                const uint kr = idx / DK_V4;
                const uint kc = idx - kr * DK_V4;
                const uint p  = k0 + kr;
                half4 kh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    kh = *(device const half4*)(kv_k16 + row_idx * DK + (kc << 2));
                }
                *(threadgroup half4*)(KV_s + kr * DK + (kc << 2)) = kh;
            }
        } else {
            for (uint idx = tid; idx < TOT_K4; idx += 128u) {
                const uint kr = idx / DK_V4;
                const uint kc = idx - kr * DK_V4;
                const uint p  = k0 + kr;
                half4 kh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    const char4 q4 = *(device const char4*)(kv_k8 + row_idx * DK + (kc << 2));
                    kh = half4(q4) * kv_ksc[row_idx * DK_NBLK + (kc >> 3)];
                }
                *(threadgroup half4*)(KV_s + kr * DK + (kc << 2)) = kh;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Hardware NAX S = Q_s[BQ, DK] * K_s[BK, DK]^T -> cS -> S_s[BQ, BK]
        auto cS = opQK.template get_destination_cooperative_tensor<tQ_t, tK_t, float>();
        opQK.run(tQ, tK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                S_s[uint(idx[1]) * BK + uint(idx[0])] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load V[k0..k0+BK-1] -> KV_s (K in KV_s is consumed; S_s is untouched!)
        if (a.kv_bits == 16u) {
            for (uint idx = tid; idx < TOT_V4; idx += 128u) {
                const uint vr = idx / DV_V4;
                const uint vc = idx - vr * DV_V4;
                const uint p  = k0 + vr;
                half4 vh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    vh = *(device const half4*)(kv_v16 + row_idx * DV + (vc << 2));
                }
                *(threadgroup half4*)(KV_s + vr * DV + (vc << 2)) = vh;
            }
        } else {
            for (uint idx = tid; idx < TOT_V4; idx += 128u) {
                const uint vr = idx / DV_V4;
                const uint vc = idx - vr * DV_V4;
                const uint p  = k0 + vr;
                half4 vh = half4(0.0h);
                if (p < kv_hi) {
                    const ulong row_idx = ulong(no_wrap ? p : (p % a.kv_cap)) * a.n_head_kv + kvh;
                    const char4 q4 = *(device const char4*)(kv_v8 + row_idx * DV + (vc << 2));
                    vh = half4(q4) * kv_vsc[row_idx * DV_NBLK + (vc >> 3)];
                }
                *(threadgroup half4*)(KV_s + vr * DV + (vc << 2)) = vh;
            }
        }

        // 4. Exact 32-lane warp online softmax directly into P_s + row_aux (single barrier!)
        if (tid == 0u) atomic_store_explicit(&tg_rescale, 0u, memory_order_relaxed);
        bool sg_needs_rescale = false;
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            const uint r  = uint(sg) * ROWS_PER_SG + ri;
            const uint qt = q0 + r;
            const bool r_valid = (qt < a.n_tok);
            const uint qpos = a.pos0 + qt;
            const uint win_lo = (is_swa && (qpos + 1u > a.swa_win)) ? (qpos + 1u - a.swa_win) : 0u;

            float v[K_PER_LANE];
            bool  ok[K_PER_LANE];
            float lm = -INFINITY;
            #pragma unroll
            for (uint ki = 0u; ki < K_PER_LANE; ++ki) {
                const uint col = ki * 32u + uint(lane);
                const uint kp  = k0 + col;
                ok[ki] = r_valid && (kp <= qpos) && (kp >= win_lo) && (kp < kv_hi);
                float sv = S_s[r * BK + col];
                if (has_softcap) {
                    sv = a.softcap * precise::tanh((sv * a.scale) * inv_softcap) * kLog2E;
                } else {
                    sv *= scale_l2;
                }
                if (!ok[ki]) sv = -INFINITY;
                v[ki] = sv;
                lm = max(lm, sv);
            }
            lm = simd_max(lm);
            const float mo = m_reg[ri];
            const float mn = max(mo, lm);
            const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
            float ls = 0.0f;
            #pragma unroll
            for (uint ki = 0u; ki < K_PER_LANE; ++ki) {
                const float pv = ok[ki] ? exp2(v[ki] - mn) : 0.0f;
                ls += pv;
                P_s[r * BK + ki * 32u + uint(lane)] = half(pv);
            }
            ls = simd_sum(ls);
            m_reg[ri] = mn;
            l_reg[ri] = fma(l_reg[ri], al, ls);
            if (lane == 0u) {
                row_aux[r] = al;
                if (al != 1.0f) sg_needs_rescale = true;
            }
        }
        if (lane == 0u && sg_needs_rescale) atomic_store_explicit(&tg_rescale, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale cO in registers (skipped on tile 0 AND when all rows have al == 1.0!) & Hardware NAX cO += P*V
        if (k0 > kv_lo && atomic_load_explicit(&tg_rescale, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    const float al = row_aux[uint(idx[1])];
                    if (al != 1.0f) cO[i] = (al == 0.0f) ? 0.0f : (cO[i] * al);
                }
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Epilogue: commit row_l into row_aux, then write normalized O[q0..q0+BQ-1, h, 0..DV-1] (FP32 or direct FP16!)
    if (lane == 0u) {
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            row_aux[uint(sg) * ROWS_PER_SG + ri] = l_reg[ri];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool out_f16 = (a.n_part == 1u);
    device float* out_f = (device float*)out_raw;
    device half*  out_h = (device half*)out_raw;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint r  = uint(idx[1]);
            const uint qt = q0 + r;
            if (qt < a.n_tok) {
                const uint d = uint(idx[0]);
                const float inv_l = 1.0f / max(row_aux[r], 1e-12f);
                const float v = cO[i] * inv_l;
                const ulong oidx = (ulong(qt) * a.n_head + h) * DV + d;
                if (out_f16) out_h[oidx] = half(clamp(v, -65500.0f, 65500.0f));
                else         out_f[oidx] = v;
            }
        }
    }
}

template [[host_name("blk_attn_pf_m4_64_64")]]   kernel decltype(blk_attn_pf_m4_t<64u,  64u,  32u, 32u>) blk_attn_pf_m4_t<64u,  64u,  32u, 32u>;
template [[host_name("blk_attn_pf_m4_128_128")]] kernel decltype(blk_attn_pf_m4_t<128u, 128u, 32u, 32u>) blk_attn_pf_m4_t<128u, 128u, 32u, 32u>;
template [[host_name("blk_attn_pf_m4_192_128")]] kernel decltype(blk_attn_pf_m4_t<192u, 128u, 32u, 32u>) blk_attn_pf_m4_t<192u, 128u, 32u, 32u>;
template [[host_name("blk_attn_pf_m4_256_256")]] kernel decltype(blk_attn_pf_m4_t<256u, 256u, 16u, 32u>) blk_attn_pf_m4_t<256u, 256u, 16u, 32u>;

// =================================================================================================
// 7. Flash-Next QSA Dense Causal Metal 4 MPP/NAX FlashAttention2 Prefill (pos0 + n_tok <= 2051)
//    Replaces 16x scalar fnx_qsa_attn + fnx_qsa_merge loops (1,024 KV sweeps + qsa_part DRAM!)
//    with 1 hardware matmul2d pass (BQ=16, BK=32, D=256, INT8 g64 KV, fused sigmoid Q-gate epilogue!).
// =================================================================================================
struct FnxQsaM4Args {
    uint pos0;
    uint max_cells;
    uint n_tok;
    float eps;
    uint n_head;
};

kernel void fnx_qsa_pf_m4(device const float* qcur  [[buffer(0)]],
                          device const char* kq     [[buffer(1)]],
                          device const char* vq     [[buffer(2)]],
                          device const half* ksc    [[buffer(3)]],
                          device const half* vsc    [[buffer(4)]],
                          device const float* qfull [[buffer(5)]],
                          device float* y           [[buffer(6)]],
                          constant FnxQsaM4Args& a  [[buffer(7)]],
                          uint3 tg                  [[threadgroup_position_in_grid]],
                          ushort tid                [[thread_index_in_threadgroup]],
                          ushort sg                 [[simdgroup_index_in_threadgroup]],
                          ushort lane               [[thread_index_in_simdgroup]]) {
    constexpr uint QD  = 256u;
    constexpr uint QKV = 2u;
    constexpr uint BQ  = 16u;
    constexpr uint BK  = 32u;
    constexpr uint QD_V4 = QD >> 2; // 64
    constexpr uint TOT_Q4 = BQ * QD_V4; // 1024
    constexpr uint ROWS_PER_SG = BQ / 4u; // 4
    constexpr float kScaleL2 = 0.0625f * 1.4426950408889634f; // (1/sqrt(256)) * log2(e)

    const uint h  = tg.x;
    const uint q0 = tg.y * BQ;
    if (h >= a.n_head || q0 >= a.n_tok) return;

    const uint gqa = max(1u, a.n_head / QKV);
    const uint kvh = h / gqa;
    const uint q_end = min(q0 + BQ, a.n_tok);
    const uint kv_hi = a.pos0 + q_end;

    threadgroup half  Q_s[BQ * QD];   // 8 KB
    threadgroup half  KV_s[BK * QD];  // 16 KB
    threadgroup float S_s[BQ * BK];   // 2 KB
    threadgroup half  P_s[BQ * BK];   // 1 KB
    threadgroup float row_aux[BQ];    // 64 B -> total 27.1 KB

    float m_reg[ROWS_PER_SG];
    float l_reg[ROWS_PER_SG];
    #pragma unroll
    for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
        m_reg[ri] = -INFINITY;
        l_reg[ri] = 0.0f;
    }

    for (uint idx = tid; idx < TOT_Q4; idx += 128u) {
        const uint qr = idx >> 6;
        const uint qc = idx & 63u;
        const uint qt = q0 + qr;
        half4 qh = half4(0.0h);
        if (qt < a.n_tok) {
            const float4 qf = *(device const float4*)(qcur + (ulong(qt) * a.n_head + h) * QD + (qc << 2));
            qh = half4(clamp(qf, -65500.0f, 65500.0f));
        }
        *(threadgroup half4*)(Q_s + qr * QD + (qc << 2)) = qh;
    }

    using tQ_t = tensor<threadgroup half, extents<int32_t, int(QD), int(BQ)>, tensor_inline>;
    using tK_t = tensor<threadgroup half, extents<int32_t, int(QD), int(BK)>, tensor_inline>;
    using tP_t = tensor<threadgroup half, extents<int32_t, int(BK), int(BQ)>, tensor_inline>;
    using tV_t = tensor<threadgroup half, extents<int32_t, int(QD), int(BK)>, tensor_inline>;

    tQ_t tQ(Q_s,  extents<int32_t, int(QD), int(BQ)>());
    tK_t tK(KV_s, extents<int32_t, int(QD), int(BK)>());
    tP_t tP(P_s,  extents<int32_t, int(BK), int(BQ)>());
    tV_t tV(KV_s, extents<int32_t, int(QD), int(BK)>());

    constexpr auto descQK = matmul2d_descriptor(
        int(BQ), int(BK), int(QD), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        int(BQ), int(QD), int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO = opPV.template get_destination_cooperative_tensor<tP_t, tV_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    const uint kv_r   = uint(tid) >> 2;  // 0..31 (row in BK=32 tile)
    const uint kv_grp = uint(tid) & 3u;  // 0..3  (g64 group in D=256 -> 1:1 thread-to-g64!)
    const ulong kv_col_off = ulong(kv_grp) * 64ul;
    threadgroup half4* kv_dst = (threadgroup half4*)(KV_s + kv_r * QD + kv_grp * 64u);

    for (uint k0 = 0u; k0 < kv_hi; k0 += BK) {
        const uint p = k0 + kv_r;
        const bool p_ok = (p < kv_hi);
        const ulong rowi = ulong(p) * QKV + kvh;

        // 1. Coalesced 1:1 g64 INT8 K[k0..k0+31] dequant -> KV_s (4x 16B uint4 loads + 1 scale load/thr!)
        if (p_ok) {
            const half sc = ksc[rowi * 4ul + kv_grp];
            device const uint4* kp = (device const uint4*)(kq + rowi * QD + kv_col_off);
            const uint4 w0 = kp[0], w1 = kp[1], w2 = kp[2], w3 = kp[3];
            kv_dst[0]  = half4(as_type<char4>(w0.x)) * sc;
            kv_dst[1]  = half4(as_type<char4>(w0.y)) * sc;
            kv_dst[2]  = half4(as_type<char4>(w0.z)) * sc;
            kv_dst[3]  = half4(as_type<char4>(w0.w)) * sc;
            kv_dst[4]  = half4(as_type<char4>(w1.x)) * sc;
            kv_dst[5]  = half4(as_type<char4>(w1.y)) * sc;
            kv_dst[6]  = half4(as_type<char4>(w1.z)) * sc;
            kv_dst[7]  = half4(as_type<char4>(w1.w)) * sc;
            kv_dst[8]  = half4(as_type<char4>(w2.x)) * sc;
            kv_dst[9]  = half4(as_type<char4>(w2.y)) * sc;
            kv_dst[10] = half4(as_type<char4>(w2.z)) * sc;
            kv_dst[11] = half4(as_type<char4>(w2.w)) * sc;
            kv_dst[12] = half4(as_type<char4>(w3.x)) * sc;
            kv_dst[13] = half4(as_type<char4>(w3.y)) * sc;
            kv_dst[14] = half4(as_type<char4>(w3.z)) * sc;
            kv_dst[15] = half4(as_type<char4>(w3.w)) * sc;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) kv_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. NAX S = Q_s[16, 256] * K_s[32, 256]^T -> S_s[16, 32]
        auto cS = opQK.template get_destination_cooperative_tensor<tQ_t, tK_t, float>();
        opQK.run(tQ, tK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                S_s[uint(idx[1]) * BK + uint(idx[0])] = cS[i];
            }
        }
        // Issue V device loads BEFORE softmax/barrier so DRAM/L2 latency overlaps with exp2/simd_sum!
        half v_sc = 0.0h;
        uint4 v0 = uint4(0u), v1 = uint4(0u), v2 = uint4(0u), v3 = uint4(0u);
        if (p_ok) {
            v_sc = vsc[rowi * 4ul + kv_grp];
            device const uint4* vp = (device const uint4*)(vq + rowi * QD + kv_col_off);
            v0 = vp[0]; v1 = vp[1]; v2 = vp[2]; v3 = vp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Exact 32-lane warp online softmax directly into P_s + row_aux (overlaps with V fetch!)
        const uint kp_pos = k0 + uint(lane);
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            const uint r  = uint(sg) * ROWS_PER_SG + ri;
            const uint qt = q0 + r;
            const bool ok = (qt < a.n_tok) && (kp_pos <= a.pos0 + qt) && (kp_pos < kv_hi);
            float sv = ok ? (S_s[r * BK + uint(lane)] * kScaleL2) : -INFINITY;
            const float lm = simd_max(sv);
            const float mo = m_reg[ri];
            const float mn = max(mo, lm);
            const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
            const float pv = ok ? exp2(sv - mn) : 0.0f;
            const float ls = simd_sum(pv);
            P_s[r * BK + uint(lane)] = half(pv);
            m_reg[ri] = mn;
            l_reg[ri] = fma(l_reg[ri], al, ls);
            if (lane == 0u) row_aux[r] = al;
        }

        // 4. Unpack prefetched INT8 g64 V -> KV_s
        if (p_ok) {
            kv_dst[0]  = half4(as_type<char4>(v0.x)) * v_sc;
            kv_dst[1]  = half4(as_type<char4>(v0.y)) * v_sc;
            kv_dst[2]  = half4(as_type<char4>(v0.z)) * v_sc;
            kv_dst[3]  = half4(as_type<char4>(v0.w)) * v_sc;
            kv_dst[4]  = half4(as_type<char4>(v1.x)) * v_sc;
            kv_dst[5]  = half4(as_type<char4>(v1.y)) * v_sc;
            kv_dst[6]  = half4(as_type<char4>(v1.z)) * v_sc;
            kv_dst[7]  = half4(as_type<char4>(v1.w)) * v_sc;
            kv_dst[8]  = half4(as_type<char4>(v2.x)) * v_sc;
            kv_dst[9]  = half4(as_type<char4>(v2.y)) * v_sc;
            kv_dst[10] = half4(as_type<char4>(v2.z)) * v_sc;
            kv_dst[11] = half4(as_type<char4>(v2.w)) * v_sc;
            kv_dst[12] = half4(as_type<char4>(v3.x)) * v_sc;
            kv_dst[13] = half4(as_type<char4>(v3.y)) * v_sc;
            kv_dst[14] = half4(as_type<char4>(v3.z)) * v_sc;
            kv_dst[15] = half4(as_type<char4>(v3.w)) * v_sc;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) kv_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale cO (skipped on tile 0) & NAX cO += P_s[16, 32] * V_s[32, 256]
        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    const float al = row_aux[uint(idx[1])];
                    cO[i] = (al == 0.0f) ? 0.0f : (cO[i] * al);
                }
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Epilogue: fused normalize + Q-gate sigmoid multiplication directly into y!
    if (lane == 0u) {
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            row_aux[uint(sg) * ROWS_PER_SG + ri] = l_reg[ri];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint r  = uint(idx[1]);
            const uint qt = q0 + r;
            if (qt < a.n_tok) {
                const uint d = uint(idx[0]);
                const float L = row_aux[r];
                const float o = (L > 0.0f) ? (cO[i] / L) : 0.0f;
                const float gate = qfull[(ulong(qt) * a.n_head + h) * (2ul * QD) + QD + d];
                y[(ulong(qt) * a.n_head + h) * QD + d] = o * (1.0f / (1.0f + exp(-gate)));
            }
        }
    }
}

// =================================================================================================
// 7a2. Flash-Next QSA Dense Causal BQ=32, BK=32, 8-SG (256-thr), 0-KB Q_s Metal 4 NAX Prefill
//      Halves INT8 K/V sweeps (2x token reuse), uses reverse causal tile order (zero wave tail),
//      and 1:1 32-col thread-to-g64 KV unpack (only 2x uint4 loads per thread!).
// =================================================================================================
kernel void fnx_qsa_q_to_f16(device const float* qcur [[buffer(0)]], // [n_tok, n_head, 256]
                             device half* q_h         [[buffer(1)]], // [n_head, q_stride, 256]
                             constant FnxQsaM4Args& a [[buffer(2)]], // max_cells = q_stride
                             uint2 tg                 [[threadgroup_position_in_grid]],
                             ushort tid               [[thread_index_in_threadgroup]]) {
    constexpr uint QD = 256u;
    const uint t = tg.x;
    const uint h = tg.y;
    const uint q_stride = a.max_cells;
    if (t >= q_stride || h >= a.n_head) return;
    device half* dst = q_h + (ulong(h) * q_stride + t) * QD;
    if (t < a.n_tok) {
        const float v = qcur[(ulong(t) * a.n_head + h) * QD + tid];
        dst[tid] = half(clamp(v, -65500.0f, 65500.0f));
    } else {
        dst[tid] = 0.0h;
    }
}

kernel void fnx_qsa_pf_m4_32(device half* q_h          [[buffer(0)]], // [n_head, q_stride, 256]
                             device const char* kq     [[buffer(1)]],
                             device const char* vq     [[buffer(2)]],
                             device const half* ksc    [[buffer(3)]],
                             device const half* vsc    [[buffer(4)]],
                             device const float* qfull [[buffer(5)]],
                             device float* y           [[buffer(6)]],
                             constant FnxQsaM4Args& a  [[buffer(7)]], // max_cells = q_stride
                             uint2 tg                  [[threadgroup_position_in_grid]],
                             ushort tid                [[thread_index_in_threadgroup]],
                             ushort sg                 [[simdgroup_index_in_threadgroup]],
                             ushort lane               [[thread_index_in_simdgroup]]) {
    constexpr uint QD = 256u;
    constexpr uint QKV = 2u;
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint ROWS_PER_SG = 4u; // 32 / 8 SGs
    constexpr float kScaleL2 = 0.0625f * 1.4426950408889634f; // (1/sqrt(256)) * log2(e)

    const uint n_tiles = (a.n_tok + BQ - 1u) / BQ;
    if (tg.x >= n_tiles || tg.y >= a.n_head) return;
    const uint q0 = (n_tiles - 1u - tg.x) * BQ; // reverse causal order -> balanced wave latency!
    const uint h  = tg.y;

    const uint gqa = max(1u, a.n_head / QKV);
    const uint kvh = h / gqa;
    const uint q_end = min(q0 + BQ, a.n_tok);
    const uint q_pos_min = a.pos0 + q0;
    const uint kv_hi = a.pos0 + q_end;

    threadgroup half  KV_s[BK * QD]; // 16 KB
    threadgroup float S_s[BQ * BK];  // 4 KB
    threadgroup half  P_s[BQ * BK];  // 2 KB
    threadgroup float row_aux[BQ];   // 128 B -> 22.1 KB total (0 KB Q_s!)

    float m_reg[ROWS_PER_SG];
    float l_reg[ROWS_PER_SG];
    #pragma unroll
    for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
        m_reg[ri] = -INFINITY;
        l_reg[ri] = 0.0f;
    }

    using tQ_t = tensor<device half,      extents<int32_t, int(QD), int(BQ)>, tensor_inline>;
    using tK_t = tensor<threadgroup half, extents<int32_t, int(QD), int(BK)>, tensor_inline>;
    using tP_t = tensor<threadgroup half, extents<int32_t, int(BK), int(BQ)>, tensor_inline>;
    using tV_t = tensor<threadgroup half, extents<int32_t, int(QD), int(BK)>, tensor_inline>;

    device half* q_ptr = q_h + (ulong(h) * a.max_cells + q0) * QD;
    tQ_t tQ(q_ptr, extents<int32_t, int(QD), int(BQ)>());
    tK_t tK(KV_s,  extents<int32_t, int(QD), int(BK)>());
    tP_t tP(P_s,   extents<int32_t, int(BK), int(BQ)>());
    tV_t tV(KV_s,  extents<int32_t, int(QD), int(BK)>());

    constexpr auto descQK = matmul2d_descriptor(
        int(BQ), int(BK), int(QD), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        int(BQ), int(QD), int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto cO = opPV.template get_destination_cooperative_tensor<tP_t, tV_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    // 256 threads == 32 rows * 8 chunks of 32 cols -> only 2x uint4 loads per thread!
    const uint kv_r   = uint(tid) >> 3;      // 0..31
    const uint kv_ch  = uint(tid) & 7u;      // 0..7 (32-col chunk)
    const uint kv_grp = kv_ch >> 1;          // 0..3 (g64 scale group)
    const ulong kv_col_off = ulong(kv_ch) * 32ul;
    threadgroup half4* kv_dst = (threadgroup half4*)(KV_s + kv_r * QD + kv_ch * 32u);

    for (uint k0 = 0u; k0 < kv_hi; k0 += BK) {
        const uint p = k0 + kv_r;
        const bool p_ok = (p < kv_hi);
        const ulong rowi = ulong(p) * QKV + kvh;

        if (p_ok) {
            const half sc = ksc[rowi * 4ul + kv_grp];
            device const uint4* kp = (device const uint4*)(kq + rowi * QD + kv_col_off);
            const uint4 w0 = kp[0], w1 = kp[1];
            kv_dst[0] = half4(as_type<char4>(w0.x)) * sc;
            kv_dst[1] = half4(as_type<char4>(w0.y)) * sc;
            kv_dst[2] = half4(as_type<char4>(w0.z)) * sc;
            kv_dst[3] = half4(as_type<char4>(w0.w)) * sc;
            kv_dst[4] = half4(as_type<char4>(w1.x)) * sc;
            kv_dst[5] = half4(as_type<char4>(w1.y)) * sc;
            kv_dst[6] = half4(as_type<char4>(w1.z)) * sc;
            kv_dst[7] = half4(as_type<char4>(w1.w)) * sc;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) kv_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cS = opQK.template get_destination_cooperative_tensor<tQ_t, tK_t, float>();
        opQK.run(tQ, tK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                S_s[uint(idx[1]) * BK + uint(idx[0])] = cS[i];
            }
        }
        // Overlap V fetch behind softmax!
        half v_sc = 0.0h;
        uint4 v0 = uint4(0u), v1 = uint4(0u);
        if (p_ok) {
            v_sc = vsc[rowi * 4ul + kv_grp];
            device const uint4* vp = (device const uint4*)(vq + rowi * QD + kv_col_off);
            v0 = vp[0]; v1 = vp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kp_pos = k0 + uint(lane);
        const bool interior = (k0 + BK <= q_pos_min);
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            const uint r  = uint(sg) * ROWS_PER_SG + ri;
            const uint qt = q0 + r;
            const bool ok = (qt < a.n_tok) && (interior || ((kp_pos <= a.pos0 + qt) && (kp_pos < kv_hi)));
            float sv = ok ? (S_s[r * BK + uint(lane)] * kScaleL2) : -INFINITY;
            const float lm = simd_max(sv);
            const float mo = m_reg[ri];
            const float mn = max(mo, lm);
            const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
            const float pv = ok ? exp2(sv - mn) : 0.0f;
            const float ls = simd_sum(pv);
            P_s[r * BK + uint(lane)] = half(pv);
            m_reg[ri] = mn;
            l_reg[ri] = fma(l_reg[ri], al, ls);
            if (lane == 0u) row_aux[r] = al;
        }

        if (p_ok) {
            kv_dst[0] = half4(as_type<char4>(v0.x)) * v_sc;
            kv_dst[1] = half4(as_type<char4>(v0.y)) * v_sc;
            kv_dst[2] = half4(as_type<char4>(v0.z)) * v_sc;
            kv_dst[3] = half4(as_type<char4>(v0.w)) * v_sc;
            kv_dst[4] = half4(as_type<char4>(v1.x)) * v_sc;
            kv_dst[5] = half4(as_type<char4>(v1.y)) * v_sc;
            kv_dst[6] = half4(as_type<char4>(v1.z)) * v_sc;
            kv_dst[7] = half4(as_type<char4>(v1.w)) * v_sc;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) kv_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    const float al = row_aux[uint(idx[1])];
                    cO[i] = (al == 0.0f) ? 0.0f : (cO[i] * al);
                }
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            row_aux[uint(sg) * ROWS_PER_SG + ri] = l_reg[ri];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint r  = uint(idx[1]);
            const uint qt = q0 + r;
            if (qt < a.n_tok) {
                const uint d = uint(idx[0]);
                const float L = row_aux[r];
                const float o = (L > 0.0f) ? (cO[i] / L) : 0.0f;
                const float gate = qfull[(ulong(qt) * a.n_head + h) * (2ul * QD) + QD + d];
                y[(ulong(qt) * a.n_head + h) * QD + d] = o * (1.0f / (1.0f + exp(-gate)));
            }
        }
    }
}

// =================================================================================================
// 7b. Flash-Next QSA Sparse Top-2051 Metal 4 MPP/NAX FlashAttention2 Prefill (pos0 + n_tok > 2051)
//     Grid: (n_head_kv=2, n_tok, 1), 128 threads (4 SGs).
//     Templated on BQ (8 for QH=16 / HPG=8 -> 21.6 KB TGSRAM, 2x less NAX/softmax work; 16 for QH=24 / HPG=12).
// =================================================================================================
template <uint BQ>
kernel void fnx_qsa_sparse_pf_m4_t(device const float* qcur  [[buffer(0)]],
                                   device const char* kq     [[buffer(1)]],
                                   device const char* vq     [[buffer(2)]],
                                   device const half* ksc    [[buffer(3)]],
                                   device const half* vsc    [[buffer(4)]],
                                   device const int* ids     [[buffer(5)]],
                                   device const float* qfull [[buffer(6)]],
                                   device float* y           [[buffer(7)]],
                                   constant FnxQsaM4Args& a  [[buffer(8)]],
                                   uint3 tg                  [[threadgroup_position_in_grid]],
                                   ushort tid                [[thread_index_in_threadgroup]],
                                   ushort sg                 [[simdgroup_index_in_threadgroup]],
                                   ushort lane               [[thread_index_in_simdgroup]]) {
    constexpr uint QD = 256u;
    constexpr uint QKV = 2u;
    constexpr uint BK = 32u;
    constexpr uint BUD = 2051u;
    constexpr uint QD_V4 = QD >> 2;       // 64
    constexpr uint TOT_Q4 = BQ * QD_V4;   // 512 (BQ=8) or 1024 (BQ=16)
    constexpr uint ROWS_PER_SG = BQ / 4u; // 2 (BQ=8) or 4 (BQ=16)
    constexpr float kScaleL2 = 0.0625f * 1.4426950408889634f; // (1/sqrt(256)) * log2(e)

    const uint kvh = tg.x;
    const uint qt  = tg.y;
    if (kvh >= QKV || qt >= a.n_tok) return;

    const uint hpg    = max(1u, a.n_head / QKV); // 8 (QH=16) or 12 (QH=24), <= BQ
    const uint h_base = kvh * hpg;
    const uint n_kv   = a.pos0 + qt + 1u;
    const uint width  = min(n_kv, BUD);

    threadgroup half  Q_s[BQ * QD];   // 4 KB (BQ=8) or 8 KB (BQ=16)
    threadgroup half  KV_s[BK * QD];  // 16 KB
    threadgroup float S_s[BQ * BK];   // 1 KB or 2 KB
    threadgroup half  P_s[BQ * BK];   // 512 B or 1 KB
    threadgroup float row_aux[BQ];    // 32 B or 64 B -> 21.6 KB (BQ=8) / 27.1 KB (BQ=16)

    float m_reg[ROWS_PER_SG];
    float l_reg[ROWS_PER_SG];
    #pragma unroll
    for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
        m_reg[ri] = -INFINITY;
        l_reg[ri] = 0.0f;
    }

    for (uint idx = tid; idx < TOT_Q4; idx += 128u) {
        const uint qr = idx >> 6;
        const uint qc = idx & 63u;
        half4 qh = half4(0.0h);
        if (qr < hpg) {
            const float4 qf = *(device const float4*)(qcur + (ulong(qt) * a.n_head + h_base + qr) * QD + (qc << 2));
            qh = half4(clamp(qf, -65500.0f, 65500.0f));
        }
        *(threadgroup half4*)(Q_s + qr * QD + (qc << 2)) = qh;
    }

    using tQ_t = tensor<threadgroup half, extents<int32_t, int(QD), int(BQ)>, tensor_inline>;
    using tK_t = tensor<threadgroup half, extents<int32_t, int(QD), int(BK)>, tensor_inline>;
    using tP_t = tensor<threadgroup half, extents<int32_t, int(BK), int(BQ)>, tensor_inline>;
    using tV_t = tensor<threadgroup half, extents<int32_t, int(QD), int(BK)>, tensor_inline>;

    tQ_t tQ(Q_s,  extents<int32_t, int(QD), int(BQ)>());
    tK_t tK(KV_s, extents<int32_t, int(QD), int(BK)>());
    tP_t tP(P_s,  extents<int32_t, int(BK), int(BQ)>());
    tV_t tV(KV_s, extents<int32_t, int(QD), int(BK)>());

    constexpr auto descQK = matmul2d_descriptor(
        int(BQ), int(BK), int(QD), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        int(BQ), int(QD), int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO = opPV.template get_destination_cooperative_tensor<tP_t, tV_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    const uint kv_r   = uint(tid) >> 2;  // 0..31 (row in BK=32 tile)
    const uint kv_grp = uint(tid) & 3u;  // 0..3  (g64 group in D=256)
    const ulong kv_col_off = ulong(kv_grp) * 64ul;
    threadgroup half4* kv_dst = (threadgroup half4*)(KV_s + kv_r * QD + kv_grp * 64u);

    for (uint k0 = 0u; k0 < width; k0 += BK) {
        const uint k_idx = k0 + kv_r;
        const bool p_ok = (k_idx < width);
        const uint p = p_ok ? ((n_kv <= BUD) ? k_idx : uint(ids[ulong(qt) * BUD + k_idx])) : 0u;
        const ulong rowi = ulong(p) * QKV + kvh;

        // 1. Gathered coalesced 1:1 g64 INT8 K dequant -> KV_s
        if (p_ok) {
            const half sc = ksc[rowi * 4ul + kv_grp];
            device const uint4* kp = (device const uint4*)(kq + rowi * QD + kv_col_off);
            const uint4 w0 = kp[0], w1 = kp[1], w2 = kp[2], w3 = kp[3];
            kv_dst[0]  = half4(as_type<char4>(w0.x)) * sc;
            kv_dst[1]  = half4(as_type<char4>(w0.y)) * sc;
            kv_dst[2]  = half4(as_type<char4>(w0.z)) * sc;
            kv_dst[3]  = half4(as_type<char4>(w0.w)) * sc;
            kv_dst[4]  = half4(as_type<char4>(w1.x)) * sc;
            kv_dst[5]  = half4(as_type<char4>(w1.y)) * sc;
            kv_dst[6]  = half4(as_type<char4>(w1.z)) * sc;
            kv_dst[7]  = half4(as_type<char4>(w1.w)) * sc;
            kv_dst[8]  = half4(as_type<char4>(w2.x)) * sc;
            kv_dst[9]  = half4(as_type<char4>(w2.y)) * sc;
            kv_dst[10] = half4(as_type<char4>(w2.z)) * sc;
            kv_dst[11] = half4(as_type<char4>(w2.w)) * sc;
            kv_dst[12] = half4(as_type<char4>(w3.x)) * sc;
            kv_dst[13] = half4(as_type<char4>(w3.y)) * sc;
            kv_dst[14] = half4(as_type<char4>(w3.z)) * sc;
            kv_dst[15] = half4(as_type<char4>(w3.w)) * sc;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) kv_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. NAX S = Q_s[16, 256] * K_s[32, 256]^T -> S_s[16, 32]
        auto cS = opQK.template get_destination_cooperative_tensor<tQ_t, tK_t, float>();
        opQK.run(tQ, tK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                S_s[uint(idx[1]) * BK + uint(idx[0])] = cS[i];
            }
        }
        // Overlap V gather loads behind softmax!
        half v_sc = 0.0h;
        uint4 v0 = uint4(0u), v1 = uint4(0u), v2 = uint4(0u), v3 = uint4(0u);
        if (p_ok) {
            v_sc = vsc[rowi * 4ul + kv_grp];
            device const uint4* vp = (device const uint4*)(vq + rowi * QD + kv_col_off);
            v0 = vp[0]; v1 = vp[1]; v2 = vp[2]; v3 = vp[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Exact 32-lane warp online softmax across active GQA heads
        const uint k_lane = k0 + uint(lane);
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            const uint r  = uint(sg) * ROWS_PER_SG + ri;
            const bool ok = (r < hpg) && (k_lane < width);
            float sv = ok ? (S_s[r * BK + uint(lane)] * kScaleL2) : -INFINITY;
            const float lm = simd_max(sv);
            const float mo = m_reg[ri];
            const float mn = max(mo, lm);
            const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
            const float pv = ok ? exp2(sv - mn) : 0.0f;
            const float ls = simd_sum(pv);
            P_s[r * BK + uint(lane)] = half(pv);
            m_reg[ri] = mn;
            l_reg[ri] = fma(l_reg[ri], al, ls);
            if (lane == 0u) row_aux[r] = al;
        }

        // 4. Unpack prefetched V -> KV_s
        if (p_ok) {
            kv_dst[0]  = half4(as_type<char4>(v0.x)) * v_sc;
            kv_dst[1]  = half4(as_type<char4>(v0.y)) * v_sc;
            kv_dst[2]  = half4(as_type<char4>(v0.z)) * v_sc;
            kv_dst[3]  = half4(as_type<char4>(v0.w)) * v_sc;
            kv_dst[4]  = half4(as_type<char4>(v1.x)) * v_sc;
            kv_dst[5]  = half4(as_type<char4>(v1.y)) * v_sc;
            kv_dst[6]  = half4(as_type<char4>(v1.z)) * v_sc;
            kv_dst[7]  = half4(as_type<char4>(v1.w)) * v_sc;
            kv_dst[8]  = half4(as_type<char4>(v2.x)) * v_sc;
            kv_dst[9]  = half4(as_type<char4>(v2.y)) * v_sc;
            kv_dst[10] = half4(as_type<char4>(v2.z)) * v_sc;
            kv_dst[11] = half4(as_type<char4>(v2.w)) * v_sc;
            kv_dst[12] = half4(as_type<char4>(v3.x)) * v_sc;
            kv_dst[13] = half4(as_type<char4>(v3.y)) * v_sc;
            kv_dst[14] = half4(as_type<char4>(v3.z)) * v_sc;
            kv_dst[15] = half4(as_type<char4>(v3.w)) * v_sc;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) kv_dst[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale cO & NAX cO += P_s[16, 32] * V_s[32, 256]
        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    const float al = row_aux[uint(idx[1])];
                    cO[i] = (al == 0.0f) ? 0.0f : (cO[i] * al);
                }
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Epilogue: fused normalize + Q-gate sigmoid multiplication directly into y!
    if (lane == 0u) {
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            row_aux[uint(sg) * ROWS_PER_SG + ri] = l_reg[ri];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint r = uint(idx[1]);
            if (r < hpg) {
                const uint d = uint(idx[0]);
                const uint h = h_base + r;
                const float L = row_aux[r];
                const float o = (L > 0.0f) ? (cO[i] / L) : 0.0f;
                const float gate = qfull[(ulong(qt) * a.n_head + h) * (2ul * QD) + QD + d];
                y[(ulong(qt) * a.n_head + h) * QD + d] = o * (1.0f / (1.0f + exp(-gate)));
            }
        }
    }
}
template [[host_name("fnx_qsa_sparse_pf_m4_8")]]  kernel decltype(fnx_qsa_sparse_pf_m4_t<8u>)  fnx_qsa_sparse_pf_m4_t<8u>;
template [[host_name("fnx_qsa_sparse_pf_m4_16")]] kernel decltype(fnx_qsa_sparse_pf_m4_t<16u>) fnx_qsa_sparse_pf_m4_t<16u>;

// =================================================================================================
// 8. Gemma 4 Metal 4 MPP/NAX FlashAttention2 Prefill (SWA hd=256 & Full hd=512, FP16/INT8 KV)
//    Reads pre-transposed zero-padded half Q directly from device memory (0 KB Q_s TGSRAM!).
//    256 threads (8 SGs), 1:1 thread-to-g32 KV loader, V fetch overlapped behind warp softmax!
// =================================================================================================
struct G4AttnM4Args {
    uint pos0, n_tok, n_head, n_head_kv, head_dim, kv_cap;
    uint is_swa, sliding_window, kv_bits, n_parts, part_size, q_stride_pf;
};

template <uint HD, uint BQ, uint BK>
kernel void g4_attn_pf_m4_t(device half* q_h          [[buffer(0)]], // [n_head, q_stride_pf, HD]
                            device const uchar* kv_k  [[buffer(1)]],
                            device const uchar* kv_v  [[buffer(2)]],
                            device const half* kv_ksc [[buffer(3)]],
                            device const half* kv_vsc [[buffer(4)]],
                            device uchar* attn_y_raw  [[buffer(5)]], // [n_tok, n_head, HD] FP32 or FP16 (n_parts==2)
                            constant G4AttnM4Args& a  [[buffer(6)]],
                            uint2 tg                  [[threadgroup_position_in_grid]],
                            ushort tid                [[thread_index_in_threadgroup]],
                            ushort sg                 [[simdgroup_index_in_threadgroup]],
                            ushort lane               [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (a.n_tok + BQ - 1u) / BQ;
    if (tg.x >= n_tiles || tg.y >= a.n_head) return;
    const uint t0 = (n_tiles - 1u - tg.x) * BQ; // reverse-tile order for balanced tail latency
    const uint qh = tg.y;

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr uint NCH = HD >> 5;           // 8 (HD=256) or 16 (HD=512)
    constexpr uint CH_SH = (HD == 256u) ? 3u : 4u;
    constexpr uint CH_MK = NCH - 1u;
    constexpr uint HW_PER_SG = (BK == 32u) ? 1u : 2u;
    constexpr uint ROWS_PER_GRP = BQ / (8u * HW_PER_SG);

    const uint gqa = max(1u, a.n_head / a.n_head_kv);
    const uint kh  = qh / gqa;

    const uint t_last = min(t0 + BQ - 1u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + t0;
    const uint q_pos_max = a.pos0 + t_last;
    const uint kv_lo = (a.is_swa && q_pos_min >= a.sliding_window) ? (q_pos_min + 1u - a.sliding_window) : 0u;
    const uint kv_hi = (a.part_size != 0u) ? (a.pos0 + a.n_tok) : (q_pos_max + 1u);
    const uint win_lo_max = (a.is_swa && q_pos_max >= a.sliding_window) ? (q_pos_max + 1u - a.sliding_window) : 0u;

    threadgroup half  KV_s[BK * HD]; // 16 KB (32x256 or 16x512)
    threadgroup float S_s[BQ * BK];  // 4 KB (32x32) or 2 KB (32x16)
    threadgroup half  P_s[BQ * BK];  // 2 KB or 1 KB
    threadgroup float row_aux[BQ];   // 128 B
    threadgroup atomic_uint tg_rescale;

    float m_reg[ROWS_PER_GRP];
    float l_reg[ROWS_PER_GRP];
    #pragma unroll
    for (uint ri = 0u; ri < ROWS_PER_GRP; ++ri) {
        m_reg[ri] = -INFINITY;
        l_reg[ri] = 0.0f;
    }

    using tQ_t = tensor<device half,      extents<int32_t, int(HD), int(BQ)>, tensor_inline>;
    using tK_t = tensor<threadgroup half, extents<int32_t, int(HD), int(BK)>, tensor_inline>;
    using tP_t = tensor<threadgroup half, extents<int32_t, int(BK), int(BQ)>, tensor_inline>;
    using tV_t = tensor<threadgroup half, extents<int32_t, int(HD), int(BK)>, tensor_inline>;

    device half* q_ptr = q_h + (ulong(qh) * a.q_stride_pf + t0) * HD;
    tQ_t tQ(q_ptr, extents<int32_t, int(HD), int(BQ)>());
    tK_t tK(KV_s,  extents<int32_t, int(HD), int(BK)>());
    tP_t tP(P_s,   extents<int32_t, int(BK), int(BQ)>());
    tV_t tV(KV_s,  extents<int32_t, int(HD), int(BK)>());

    constexpr auto descQK = matmul2d_descriptor(
        int(BQ), int(BK), int(HD), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        int(BQ), int(HD), int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto cO = opPV.template get_destination_cooperative_tensor<tP_t, tV_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    // 1:1 thread-to-g32 KV block mapping (256 threads == BK * (HD/32))
    const uint kr = uint(tid) >> CH_SH;
    const uint ch = uint(tid) & CH_MK;
    threadgroup half*  kv_dst_h  = KV_s + kr * HD + ch * 32u;
    threadgroup uint4* kv_dst_u4 = (threadgroup uint4*)kv_dst_h;
    threadgroup half4* kv_dst_h4 = (threadgroup half4*)kv_dst_h;

    const uint grp_id = (BK == 32u) ? uint(sg) : (uint(sg) * 2u + (uint(lane) >> 4));
    const uint col    = (BK == 32u) ? uint(lane) : (uint(lane) & 15u);

    for (uint kb = kv_lo; kb < kv_hi; kb += BK) {
        const uint kp_row = kb + kr;
        const bool k_ok = (kp_row < kv_hi);
        const uint slot = a.is_swa ? (kp_row % a.kv_cap) : kp_row;
        const ulong kh_idx = ulong(slot) * a.n_head_kv + kh;

        // 1. Load K[kb..kb+BK-1] -> KV_s (FP16 4x uint4 or INT8 g32 2x uint4)
        if (k_ok) {
            if (a.kv_bits == 16u) {
                device const uint4* hp = (device const uint4*)(kv_k + (kh_idx * HD + ch * 32u) * 2ul);
                kv_dst_u4[0] = hp[0]; kv_dst_u4[1] = hp[1]; kv_dst_u4[2] = hp[2]; kv_dst_u4[3] = hp[3];
            } else {
                const half4 hs = half4(kv_ksc[kh_idx * NCH + ch]);
                device const uint4* qp = (device const uint4*)(kv_k + kh_idx * HD + ch * 32u);
                const uint4 u0 = qp[0], u1 = qp[1];
                kv_dst_h4[0] = half4(as_type<char4>(u0.x)) * hs;
                kv_dst_h4[1] = half4(as_type<char4>(u0.y)) * hs;
                kv_dst_h4[2] = half4(as_type<char4>(u0.z)) * hs;
                kv_dst_h4[3] = half4(as_type<char4>(u0.w)) * hs;
                kv_dst_h4[4] = half4(as_type<char4>(u1.x)) * hs;
                kv_dst_h4[5] = half4(as_type<char4>(u1.y)) * hs;
                kv_dst_h4[6] = half4(as_type<char4>(u1.z)) * hs;
                kv_dst_h4[7] = half4(as_type<char4>(u1.w)) * hs;
            }
        } else {
            kv_dst_u4[0] = uint4(0u); kv_dst_u4[1] = uint4(0u); kv_dst_u4[2] = uint4(0u); kv_dst_u4[3] = uint4(0u);
        }
        if (tid == 0u) atomic_store_explicit(&tg_rescale, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. NAX S = Q[BQ, HD] * K_s[BK, HD]^T -> S_s[BQ, BK]
        auto cS = opQK.template get_destination_cooperative_tensor<tQ_t, tK_t, float>();
        opQK.run(tQ, tK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                S_s[uint(idx[1]) * BK + uint(idx[0])] = cS[i];
            }
        }

        // Prefetch V device loads BEFORE softmax/barrier so DRAM/L2 latency overlaps with exp2/reduction!
        uint4 v0 = uint4(0u), v1 = uint4(0u), v2 = uint4(0u), v3 = uint4(0u);
        half4 v_hs = half4(0.0h);
        if (k_ok) {
            if (a.kv_bits == 16u) {
                device const uint4* hp = (device const uint4*)(kv_v + (kh_idx * HD + ch * 32u) * 2ul);
                v0 = hp[0]; v1 = hp[1]; v2 = hp[2]; v3 = hp[3];
            } else {
                v_hs = half4(kv_vsc[kh_idx * NCH + ch]);
                device const uint4* qp = (device const uint4*)(kv_v + kh_idx * HD + ch * 32u);
                v0 = qp[0]; v1 = qp[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Exact parallel online softmax (all 8 SGs / 16 half-warps active!)
        const uint kp_col = kb + col;
        const bool interior = (a.part_size == 0u) && (kb + BK <= q_pos_min) && (!a.is_swa || kb >= win_lo_max);
        bool any_al_ne1 = false;
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_GRP; ++ri) {
            const uint r  = grp_id * ROWS_PER_GRP + ri;
            const uint qt = t0 + r;
            const bool valid_q = (qt < a.n_tok);
            bool ok = valid_q;
            if (!interior) {
                const uint q_pos = a.pos0 + qt;
                const uint q_hi = (a.part_size != 0u) ? (a.pos0 + a.n_tok - 1u) : q_pos;
                const uint my_win_lo = (a.is_swa && q_pos >= a.sliding_window) ? (q_pos + 1u - a.sliding_window) : 0u;
                ok = valid_q && (kp_col < kv_hi) && (kp_col <= q_hi) && (kp_col >= my_win_lo);
            }
            float sv = ok ? (S_s[r * BK + col] * kLog2E) : -INFINITY;
            float lm;
            if (BK == 32u) {
                lm = simd_max(sv);
            } else {
                lm = max(sv, simd_shuffle_xor(sv, 8u));
                lm = max(lm, simd_shuffle_xor(lm, 4u));
                lm = max(lm, simd_shuffle_xor(lm, 2u));
                lm = max(lm, simd_shuffle_xor(lm, 1u));
            }
            const float mo = m_reg[ri];
            const float mn = max(mo, lm);
            const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
            const bool fm_ok = (mn != -INFINITY);
            const float pv = (ok && fm_ok) ? exp2(sv - mn) : 0.0f;
            float ls;
            if (BK == 32u) {
                ls = simd_sum(pv);
            } else {
                ls = pv + simd_shuffle_xor(pv, 8u);
                ls += simd_shuffle_xor(ls, 4u);
                ls += simd_shuffle_xor(ls, 2u);
                ls += simd_shuffle_xor(ls, 1u);
            }
            P_s[r * BK + col] = half(pv);
            m_reg[ri] = mn;
            l_reg[ri] = fma(l_reg[ri], al, ls);
            if (col == 0u) {
                row_aux[r] = al;
                if (al != 1.0f) any_al_ne1 = true;
            }
        }
        if (any_al_ne1) atomic_store_explicit(&tg_rescale, 1u, memory_order_relaxed);

        // 4. Write prefetched V -> KV_s
        if (k_ok) {
            if (a.kv_bits == 16u) {
                kv_dst_u4[0] = v0; kv_dst_u4[1] = v1; kv_dst_u4[2] = v2; kv_dst_u4[3] = v3;
            } else {
                kv_dst_h4[0] = half4(as_type<char4>(v0.x)) * v_hs;
                kv_dst_h4[1] = half4(as_type<char4>(v0.y)) * v_hs;
                kv_dst_h4[2] = half4(as_type<char4>(v0.z)) * v_hs;
                kv_dst_h4[3] = half4(as_type<char4>(v0.w)) * v_hs;
                kv_dst_h4[4] = half4(as_type<char4>(v1.x)) * v_hs;
                kv_dst_h4[5] = half4(as_type<char4>(v1.y)) * v_hs;
                kv_dst_h4[6] = half4(as_type<char4>(v1.z)) * v_hs;
                kv_dst_h4[7] = half4(as_type<char4>(v1.w)) * v_hs;
            }
        } else {
            kv_dst_u4[0] = uint4(0u); kv_dst_u4[1] = uint4(0u); kv_dst_u4[2] = uint4(0u); kv_dst_u4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale cO (skipped on first tile or when all rows kept their max!) & NAX cO += P_s * V_s
        if (kb > kv_lo && atomic_load_explicit(&tg_rescale, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    const float al = row_aux[uint(idx[1])];
                    cO[i] = (al == 0.0f) ? 0.0f : (cO[i] * al);
                }
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Epilogue: normalize cO and store directly to attn_y[n_tok, n_head, HD] (FP32 or FP16)
    if (col == 0u) {
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_GRP; ++ri) {
            row_aux[grp_id * ROWS_PER_GRP + ri] = l_reg[ri];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool out_f16 = (a.n_parts == 2u);
    device float* attn_yf = (device float*)attn_y_raw;
    device half*  attn_yh = (device half*)attn_y_raw;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint r  = uint(idx[1]);
            const uint qt = t0 + r;
            if (qt < a.n_tok) {
                const uint d = uint(idx[0]);
                const float L = row_aux[r];
                const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
                const float val = cO[i] * inv_l;
                const ulong oidx = (ulong(qt) * a.n_head + qh) * HD + d;
                if (out_f16) attn_yh[oidx] = half(clamp(val, -65500.0f, 65500.0f));
                else         attn_yf[oidx] = val;
            }
        }
    }
}

// Split-256 BK=32 NAX FlashAttention for Gemma 4 Full Attention (HD=512, BQ=32, BK=32):
// Halves outer loop iterations, softmaxes, and cO rescalings vs BK=16, using full 32x32 NAX tiles in 22.1 KB TGSM!
kernel void g4_attn_pf_m4_512_bk32(device half* q_h          [[buffer(0)]], // [n_head, q_stride_pf, 512]
                                   device const uchar* kv_k  [[buffer(1)]],
                                   device const uchar* kv_v  [[buffer(2)]],
                                   device const half* kv_ksc [[buffer(3)]],
                                   device const half* kv_vsc [[buffer(4)]],
                                   device uchar* attn_y_raw  [[buffer(5)]], // [n_tok, n_head, 512] FP32 or FP16 (n_parts==2)
                                   constant G4AttnM4Args& a  [[buffer(6)]],
                                   uint2 tg                  [[threadgroup_position_in_grid]],
                                   ushort tid                [[thread_index_in_threadgroup]],
                                   ushort sg                 [[simdgroup_index_in_threadgroup]],
                                   ushort lane               [[thread_index_in_simdgroup]]) {
    constexpr uint HD = 512u;
    constexpr uint HHALF = 256u;
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint NCH_TOT = 16u;
    constexpr uint ROWS_PER_SG = 4u;
    constexpr float kLog2E = 1.4426950408889634f;

    const uint n_tiles = (a.n_tok + BQ - 1u) / BQ;
    if (tg.x >= n_tiles || tg.y >= a.n_head) return;
    const uint t0 = (n_tiles - 1u - tg.x) * BQ;
    const uint qh = tg.y;

    const uint gqa = max(1u, a.n_head / a.n_head_kv);
    const uint kh  = qh / gqa;

    const uint t_last = min(t0 + BQ - 1u, a.n_tok - 1u);
    const uint q_pos_min = a.pos0 + t0;
    const uint q_pos_max = a.pos0 + t_last;
    const uint kv_lo = (a.is_swa && q_pos_min >= a.sliding_window) ? (q_pos_min + 1u - a.sliding_window) : 0u;
    const uint kv_hi = (a.part_size != 0u) ? (a.pos0 + a.n_tok) : (q_pos_max + 1u);
    const uint win_lo_max = (a.is_swa && q_pos_max >= a.sliding_window) ? (q_pos_max + 1u - a.sliding_window) : 0u;

    threadgroup half  KV_s[BK * HHALF]; // 16 KB (32 x 256)
    threadgroup float S_s[BQ * BK];      // 4 KB  (32 x 32)
    threadgroup half  P_s[BQ * BK];      // 2 KB  (32 x 32)
    threadgroup float row_aux[BQ];       // 128 B
    threadgroup atomic_uint tg_rescale;

    float m_reg[ROWS_PER_SG];
    float l_reg[ROWS_PER_SG];
    #pragma unroll
    for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) { m_reg[ri] = -INFINITY; l_reg[ri] = 0.0f; }

    using tQ_t  = tensor<device half,      extents<int32_t, 512, 32>, tensor_inline>;
    using tKV_t = tensor<threadgroup half, extents<int32_t, 256, 32>, tensor_inline>;
    using tP_t  = tensor<threadgroup half, extents<int32_t, 32,  32>, tensor_inline>;

    device half* q_ptr = q_h + (ulong(qh) * a.q_stride_pf + t0) * HD;
    tQ_t  tQ(q_ptr, extents<int32_t, 512, 32>());
    auto  tQ0 = tQ.slice(0, 0);
    auto  tQ1 = tQ.slice(256, 0);
    tKV_t tKV(KV_s, extents<int32_t, 256, 32>());
    tP_t  tP(P_s,   extents<int32_t, 32,  32>());

    constexpr auto descQK0 = matmul2d_descriptor(32, 32, 256, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto descQK1 = matmul2d_descriptor(32, 32, 256, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descPV  = matmul2d_descriptor(32, 256, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK0, execution_simdgroups<8>> opQK0;
    matmul2d<descQK1, execution_simdgroups<8>> opQK1;
    matmul2d<descPV,  execution_simdgroups<8>> opPV;

    auto cO0 = opPV.template get_destination_cooperative_tensor<tP_t, tKV_t, float>();
    auto cO1 = opPV.template get_destination_cooperative_tensor<tP_t, tKV_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    const uint kr = uint(tid) >> 3;
    const uint ch = uint(tid) & 7u;
    threadgroup half*  kv_dst_h  = KV_s + kr * HHALF + ch * 32u;
    threadgroup uint4* kv_dst_u4 = (threadgroup uint4*)kv_dst_h;
    threadgroup half4* kv_dst_h4 = (threadgroup half4*)kv_dst_h;

    for (uint kb = kv_lo; kb < kv_hi; kb += BK) {
        const uint kp_row = kb + kr;
        const bool k_ok = (kp_row < kv_hi);
        const uint slot = a.is_swa ? (kp_row % a.kv_cap) : kp_row;
        const ulong kh_idx = ulong(slot) * a.n_head_kv + kh;

        // 1a. Load K[0:256] -> KV_s
        if (k_ok) {
            if (a.kv_bits == 16u) {
                device const uint4* hp = (device const uint4*)(kv_k + (kh_idx * HD + ch * 32u) * 2ul);
                kv_dst_u4[0] = hp[0]; kv_dst_u4[1] = hp[1]; kv_dst_u4[2] = hp[2]; kv_dst_u4[3] = hp[3];
            } else {
                const half4 hs = half4(kv_ksc[kh_idx * NCH_TOT + ch]);
                device const uint4* qp = (device const uint4*)(kv_k + kh_idx * HD + ch * 32u);
                const uint4 u0 = qp[0], u1 = qp[1];
                kv_dst_h4[0] = half4(as_type<char4>(u0.x)) * hs; kv_dst_h4[1] = half4(as_type<char4>(u0.y)) * hs;
                kv_dst_h4[2] = half4(as_type<char4>(u0.z)) * hs; kv_dst_h4[3] = half4(as_type<char4>(u0.w)) * hs;
                kv_dst_h4[4] = half4(as_type<char4>(u1.x)) * hs; kv_dst_h4[5] = half4(as_type<char4>(u1.y)) * hs;
                kv_dst_h4[6] = half4(as_type<char4>(u1.z)) * hs; kv_dst_h4[7] = half4(as_type<char4>(u1.w)) * hs;
            }
        } else {
            kv_dst_u4[0] = uint4(0u); kv_dst_u4[1] = uint4(0u); kv_dst_u4[2] = uint4(0u); kv_dst_u4[3] = uint4(0u);
        }
        if (tid == 0u) atomic_store_explicit(&tg_rescale, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1b. QK half 0 + prefetch K[256:512]
        auto cS = opQK0.template get_destination_cooperative_tensor<decltype(tQ0), tKV_t, float>();
        opQK0.run(tQ0, tKV, cS);
        uint4 k1_0 = uint4(0u), k1_1 = uint4(0u), k1_2 = uint4(0u), k1_3 = uint4(0u);
        half4 k1_hs = half4(0.0h);
        if (k_ok) {
            if (a.kv_bits == 16u) {
                device const uint4* hp = (device const uint4*)(kv_k + (kh_idx * HD + HHALF + ch * 32u) * 2ul);
                k1_0 = hp[0]; k1_1 = hp[1]; k1_2 = hp[2]; k1_3 = hp[3];
            } else {
                k1_hs = half4(kv_ksc[kh_idx * NCH_TOT + 8u + ch]);
                device const uint4* qp = (device const uint4*)(kv_k + kh_idx * HD + HHALF + ch * 32u);
                k1_0 = qp[0]; k1_1 = qp[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2a. Store K[256:512] -> KV_s
        if (k_ok) {
            if (a.kv_bits == 16u) {
                kv_dst_u4[0] = k1_0; kv_dst_u4[1] = k1_1; kv_dst_u4[2] = k1_2; kv_dst_u4[3] = k1_3;
            } else {
                kv_dst_h4[0] = half4(as_type<char4>(k1_0.x)) * k1_hs; kv_dst_h4[1] = half4(as_type<char4>(k1_0.y)) * k1_hs;
                kv_dst_h4[2] = half4(as_type<char4>(k1_0.z)) * k1_hs; kv_dst_h4[3] = half4(as_type<char4>(k1_0.w)) * k1_hs;
                kv_dst_h4[4] = half4(as_type<char4>(k1_1.x)) * k1_hs; kv_dst_h4[5] = half4(as_type<char4>(k1_1.y)) * k1_hs;
                kv_dst_h4[6] = half4(as_type<char4>(k1_1.z)) * k1_hs; kv_dst_h4[7] = half4(as_type<char4>(k1_1.w)) * k1_hs;
            }
        } else {
            kv_dst_u4[0] = uint4(0u); kv_dst_u4[1] = uint4(0u); kv_dst_u4[2] = uint4(0u); kv_dst_u4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. QK half 1 -> S_s + prefetch V[0:256]
        opQK1.run(tQ1, tKV, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                S_s[uint(idx[1]) * BK + uint(idx[0])] = cS[i];
            }
        }
        uint4 v0 = uint4(0u), v1 = uint4(0u), v2 = uint4(0u), v3 = uint4(0u);
        half4 v_hs = half4(0.0h);
        if (k_ok) {
            if (a.kv_bits == 16u) {
                device const uint4* hp = (device const uint4*)(kv_v + (kh_idx * HD + ch * 32u) * 2ul);
                v0 = hp[0]; v1 = hp[1]; v2 = hp[2]; v3 = hp[3];
            } else {
                v_hs = half4(kv_vsc[kh_idx * NCH_TOT + ch]);
                device const uint4* qp = (device const uint4*)(kv_v + kh_idx * HD + ch * 32u);
                v0 = qp[0]; v1 = qp[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Full 32-lane native SIMD online softmax (BK=32!)
        const uint kp_col = kb + uint(lane);
        const bool interior = (a.part_size == 0u) && (kb + BK <= q_pos_min) && (!a.is_swa || kb >= win_lo_max);
        bool any_al_ne1 = false;
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            const uint r  = uint(sg) * ROWS_PER_SG + ri;
            const uint qt = t0 + r;
            const bool valid_q = (qt < a.n_tok);
            bool ok = valid_q;
            if (!interior) {
                const uint q_pos = a.pos0 + qt;
                const uint q_hi = (a.part_size != 0u) ? (a.pos0 + a.n_tok - 1u) : q_pos;
                const uint my_win_lo = (a.is_swa && q_pos >= a.sliding_window) ? (q_pos + 1u - a.sliding_window) : 0u;
                ok = valid_q && (kp_col < kv_hi) && (kp_col <= q_hi) && (kp_col >= my_win_lo);
            }
            const float sv = ok ? (S_s[r * BK + uint(lane)] * kLog2E) : -INFINITY;
            const float lm = simd_max(sv);
            const float mo = m_reg[ri];
            const float mn = max(mo, lm);
            const float al = (mo == -INFINITY) ? 0.0f : ((lm > mo) ? exp2(mo - mn) : 1.0f);
            const bool fm_ok = (mn != -INFINITY);
            const float pv = (ok && fm_ok) ? exp2(sv - mn) : 0.0f;
            const float ls = simd_sum(pv);
            P_s[r * BK + uint(lane)] = half(pv);
            m_reg[ri] = mn;
            l_reg[ri] = fma(l_reg[ri], al, ls);
            if (lane == 0u) {
                row_aux[r] = al;
                if (al != 1.0f) any_al_ne1 = true;
            }
        }
        if (any_al_ne1) atomic_store_explicit(&tg_rescale, 1u, memory_order_relaxed);

        // 4a. Write prefetched V[0:256] -> KV_s
        if (k_ok) {
            if (a.kv_bits == 16u) {
                kv_dst_u4[0] = v0; kv_dst_u4[1] = v1; kv_dst_u4[2] = v2; kv_dst_u4[3] = v3;
            } else {
                kv_dst_h4[0] = half4(as_type<char4>(v0.x)) * v_hs; kv_dst_h4[1] = half4(as_type<char4>(v0.y)) * v_hs;
                kv_dst_h4[2] = half4(as_type<char4>(v0.z)) * v_hs; kv_dst_h4[3] = half4(as_type<char4>(v0.w)) * v_hs;
                kv_dst_h4[4] = half4(as_type<char4>(v1.x)) * v_hs; kv_dst_h4[5] = half4(as_type<char4>(v1.y)) * v_hs;
                kv_dst_h4[6] = half4(as_type<char4>(v1.z)) * v_hs; kv_dst_h4[7] = half4(as_type<char4>(v1.w)) * v_hs;
            }
        } else {
            kv_dst_u4[0] = uint4(0u); kv_dst_u4[1] = uint4(0u); kv_dst_u4[2] = uint4(0u); kv_dst_u4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4b. Rescale cO0 & cO1 (only if needed) + PV half 0 + prefetch V[256:512]
        if (kb > kv_lo && atomic_load_explicit(&tg_rescale, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    const float al = row_aux[uint(idx[1])];
                    cO0[i] = (al == 0.0f) ? 0.0f : (cO0[i] * al);
                    cO1[i] = (al == 0.0f) ? 0.0f : (cO1[i] * al);
                }
            }
        }
        opPV.run(tP, tKV, cO0);
        if (k_ok) {
            if (a.kv_bits == 16u) {
                device const uint4* hp = (device const uint4*)(kv_v + (kh_idx * HD + HHALF + ch * 32u) * 2ul);
                v0 = hp[0]; v1 = hp[1]; v2 = hp[2]; v3 = hp[3];
            } else {
                v_hs = half4(kv_vsc[kh_idx * NCH_TOT + 8u + ch]);
                device const uint4* qp = (device const uint4*)(kv_v + kh_idx * HD + HHALF + ch * 32u);
                v0 = qp[0]; v1 = qp[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Write V[256:512] -> KV_s + PV half 1
        if (k_ok) {
            if (a.kv_bits == 16u) {
                kv_dst_u4[0] = v0; kv_dst_u4[1] = v1; kv_dst_u4[2] = v2; kv_dst_u4[3] = v3;
            } else {
                kv_dst_h4[0] = half4(as_type<char4>(v0.x)) * v_hs; kv_dst_h4[1] = half4(as_type<char4>(v0.y)) * v_hs;
                kv_dst_h4[2] = half4(as_type<char4>(v0.z)) * v_hs; kv_dst_h4[3] = half4(as_type<char4>(v0.w)) * v_hs;
                kv_dst_h4[4] = half4(as_type<char4>(v1.x)) * v_hs; kv_dst_h4[5] = half4(as_type<char4>(v1.y)) * v_hs;
                kv_dst_h4[6] = half4(as_type<char4>(v1.z)) * v_hs; kv_dst_h4[7] = half4(as_type<char4>(v1.w)) * v_hs;
            }
        } else {
            kv_dst_u4[0] = uint4(0u); kv_dst_u4[1] = uint4(0u); kv_dst_u4[2] = uint4(0u); kv_dst_u4[3] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opPV.run(tP, tKV, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Epilogue: normalize cO0 & cO1 and store to attn_y[n_tok, n_head, 512]
    if (lane == 0u) {
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            row_aux[uint(sg) * ROWS_PER_SG + ri] = l_reg[ri];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool out_f16 = (a.n_parts == 2u);
    device float* attn_yf = (device float*)attn_y_raw;
    device half*  attn_yh = (device half*)attn_y_raw;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            const uint r  = uint(idx[1]);
            const uint qt = t0 + r;
            if (qt < a.n_tok) {
                const uint d = uint(idx[0]);
                const float L = row_aux[r];
                const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
                const ulong base = (ulong(qt) * a.n_head + qh) * HD;
                const float v_lo = cO0[i] * inv_l;
                const float v_hi = cO1[i] * inv_l;
                if (out_f16) {
                    attn_yh[base + d]         = half(clamp(v_lo, -65500.0f, 65500.0f));
                    attn_yh[base + HHALF + d] = half(clamp(v_hi, -65500.0f, 65500.0f));
                } else {
                    attn_yf[base + d]         = v_lo;
                    attn_yf[base + HHALF + d] = v_hi;
                }
            }
        }
    }
}

template [[host_name("g4_attn_pf_m4_256")]] kernel decltype(g4_attn_pf_m4_t<256u, 32u, 32u>) g4_attn_pf_m4_t<256u, 32u, 32u>;
template [[host_name("g4_attn_pf_m4_512")]] kernel decltype(g4_attn_pf_m4_t<512u, 32u, 16u>) g4_attn_pf_m4_t<512u, 32u, 16u>;

// =================================================================================================
// 9. Metal 4 MPP/NAX Chunkwise Parallel Gated Delta Rule Prefill (BT=32, D=128)
//    Replaces 2048-step sequential fnx_gdn_rec_pf with exact WY-transform + 64-step NAX matmul2d!
//    Zero extra memory allocation (reuses pf_.qkv, pf_.up, pf_.qcur scratch during GDN layers).
// =================================================================================================
struct FnxGdnM4Args {
    uint h_k;       // bit 31 = grouped_v, low 30 bits = ssm_k_heads
    uint h_v;       // ssm_v_heads (e.g. 32 or 48)
    uint channels;  // (2*h_k + h_v) * 128
    uint flags;     // bit 0 = gdn_bf16
    float eps;
    uint n_tok;
};

static inline half gdn_m4_bf16_to_h(ushort b) {
    return half(as_type<float>(uint(b) << 16));
}

static inline ushort gdn_m4_h_to_bf16(half h) {
    uint u = as_type<uint>(float(h));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// Stage 1: 100%-parallel per-(chunk, head) WY-transform preparation.
// Grid: (ceil(n_tok / 32), h_v, 1), Threads: (128, 1, 1) (4 SGs)
// Outputs (contiguous per chunk*h_v):
//   UW_buf:  [U (n_chunks*h_v*32*128 half) | W (n_chunks*h_v*32*128 half)]
//   QK_buf:  [Q_sc (n_chunks*h_v*32*128 half) | K_dec (n_chunks*h_v*32*128 half)]
//   MG_buf:  [M_mat (n_chunks*h_v*32*32 half) | g_last (n_chunks*h_v float)]
kernel void fnx_gdn_chunk_prep_m4(device const float* qkv   [[buffer(0)]],
                                  device const float* alpha [[buffer(1)]],
                                  device const float* beta  [[buffer(2)]],
                                  device half* UW_buf       [[buffer(3)]],
                                  device half* QK_buf       [[buffer(4)]],
                                  device uchar* MG_buf      [[buffer(5)]],
                                  constant FnxGdnM4Args& a  [[buffer(6)]],
                                  uint2 tg                  [[threadgroup_position_in_grid]],
                                  ushort tid                [[thread_index_in_threadgroup]],
                                  ushort sg                 [[simdgroup_index_in_threadgroup]],
                                  ushort lane               [[thread_index_in_simdgroup]]) {
    const uint c        = tg.x;
    const uint h        = tg.y;
    const uint n_chunks = (a.n_tok + 31u) >> 5;
    const uint hv       = a.h_v;
    if (c >= n_chunks || h >= hv) return;

    const uint h_k_u = a.h_k & 0x3FFFFFFFu;
    const uint hk    = ((a.h_k >> 31) != 0u) ? (h / (hv / h_k_u)) : (h % h_k_u);
    const uint t0    = c * 32u;
    const uint L     = min(32u, a.n_tok - t0);
    const ulong ch_id = ulong(c) * hv + h;
    const ulong tot_ch = ulong(n_chunks) * hv;

    device half* U_out     = UW_buf + ch_id * 4096ul;
    device half* W_out     = UW_buf + (tot_ch + ch_id) * 4096ul;
    device half* Q_sc_out  = QK_buf + ch_id * 4096ul;
    device half* K_dec_out = QK_buf + (tot_ch + ch_id) * 4096ul;
    device half* M_out     = ((device half*)MG_buf) + ch_id * 1024ul;
    device float* g_last_out = (device float*)(MG_buf + tot_ch * 2048ul);

    // 18.4 KB TGSRAM (no sTf!) -> 2x occupancy! In-place T = (I + A)^{-1} directly in sA[32][32]!
    threadgroup half  sK[32][128];
    threadgroup half  sQ[32][128];
    threadgroup float sA[32][32];
    threadgroup half  sT[32][32];
    threadgroup float s_logG[32];
    threadgroup float s_G[32];
    threadgroup float s_be[32];

    // 1. Cumulative log-decay (exact, overflow-free: logG[t] <= 0) + beta
    if (sg == 0) {
        const uint t = lane;
        const bool ok = (t < L);
        const float g_raw = ok ? alpha[(t0 + t) * hv + h] : 1.0f;
        const float lg    = ok ? log(max(g_raw, 1e-30f)) : 0.0f;
        const float pref  = simd_prefix_inclusive_sum(lg);
        s_logG[t] = pref;
        s_G[t]    = ok ? exp(pref) : 0.0f;
        s_be[t]   = ok ? beta[(t0 + t) * hv + h] : 0.0f;
        if (t == L - 1u) g_last_out[ch_id] = s_G[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float logG_last = s_logG[L - 1u];
    const uint q_base_ch = hk * 128u;
    const uint k_base_ch = (h_k_u + hk) * 128u;
    const uint v_base_ch = (2u * h_k_u + h) * 128u;

    // 2. Vectorized float4/half4 coalesced load of Q & K (128 threads = 4 rows x 32 float4s per step -> 8 iters!)
    const uint r_loc = uint(tid) >> 5;  // 0..3
    const uint d4    = uint(tid) & 31u; // 0..31 (4 elems/thread)
    for (uint t = r_loc; t < 32u; t += 4u) {
        threadgroup half4* dq = (threadgroup half4*)&sQ[t][d4 * 4u];
        threadgroup half4* dk = (threadgroup half4*)&sK[t][d4 * 4u];
        device half4* oq      = (device half4*)(Q_sc_out  + t * 128u + d4 * 4u);
        device half4* ok_d    = (device half4*)(K_dec_out + t * 128u + d4 * 4u);
        if (t < L) {
            const ulong base = ulong(t0 + t) * a.channels;
            const float4 qv = *(device const float4*)(qkv + base + q_base_ch + d4 * 4u);
            const float4 kv = *(device const float4*)(qkv + base + k_base_ch + d4 * 4u);
            *dq   = half4(qv);
            *dk   = half4(kv);
            *oq   = half4(qv * s_G[t]);
            *ok_d = half4(kv * exp(logG_last - s_logG[t]));
        } else {
            *dq = half4(0.0h); *dk = half4(0.0h); *oq = half4(0.0h); *ok_d = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. NAX matmul2d: KK = sK @ sK^T (32x32) and QK = sQ @ sK^T (32x32)
    using tQK_t = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>;
    tQK_t tQ(&sQ[0][0], extents<int32_t, 128, 32>());
    tQK_t tK(&sK[0][0], extents<int32_t, 128, 32>());
    constexpr auto desc_32_32_128 = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc_32_32_128, execution_simdgroups<4>> op_qk;

    auto cKK = op_qk.template get_destination_cooperative_tensor<tQK_t, tQK_t, float>();
    auto cQK = op_qk.template get_destination_cooperative_tensor<tQK_t, tQK_t, float>();
    op_qk.run(tK, tK, cKK);
    op_qk.run(tQ, tK, cQK);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cKK.get_capacity(); ++i) {
        if (cKK.is_valid_element(i)) {
            auto idx = cKK.get_multidimensional_index(i);
            const uint j = uint(idx[0]);
            const uint t = uint(idx[1]);
            const bool ok_a = (j < t) && (t < L);
            const bool ok_m = (j <= t) && (t < L);
            const float gam = ok_m ? exp(s_logG[t] - s_logG[j]) : 0.0f;
            sA[t][j] = ok_a ? (s_be[t] * gam * cKK[i]) : ((t == j) ? 1.0f : 0.0f);
            M_out[t * 32u + j] = ok_m ? half(gam * cQK[i]) : 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Exact in-place unit lower-triangular inversion T = (I + A)^{-1} in FP32 directly in sA (SG 0)!
    //    Concurrently (SGs 1..3 + SG 0 after solve) scale sK -> (be * G * K) and load (be * V) into sQ!
    if (sg == 0) {
        const uint j = lane;
        sT[0][j] = (j == 0u) ? 1.0h : 0.0h;
        for (uint t = 1u; t < L; ++t) {
            float acc = 0.0f;
            if (j < t) {
                for (uint m = j; m < t; ++m) acc -= sA[t][m] * sA[m][j];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float tv = (j == t) ? 1.0f : ((j < t) ? acc : 0.0f);
            sA[t][j] = tv;
            sT[t][j] = half(tv);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint t = L; t < 32u; ++t) sT[t][j] = (t == j) ? 1.0h : 0.0h;
    }
    for (uint t = r_loc; t < 32u; t += 4u) {
        threadgroup half4* dk = (threadgroup half4*)&sK[t][d4 * 4u];
        threadgroup half4* dq = (threadgroup half4*)&sQ[t][d4 * 4u];
        if (t < L) {
            const float be = s_be[t];
            *dk = half4(float4(*dk) * (be * s_G[t]));
            const float4 vv = *(device const float4*)(qkv + ulong(t0 + t) * a.channels + v_base_ch + d4 * 4u);
            *dq = half4(vv * be);
        } else {
            *dk = half4(0.0h); *dq = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. NAX matmul2d: W = T @ (be * G * K) and U = T @ (be * V) directly into device memory!
    using tT_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    using tDevOut_t = tensor<device half, extents<int32_t, 128, 32>, tensor_inline>;
    tT_t tT(&sT[0][0], extents<int32_t, 32, 32>());
    tDevOut_t tW_dev(W_out, extents<int32_t, 128, 32>());
    tDevOut_t tU_dev(U_out, extents<int32_t, 128, 32>());
    constexpr auto desc_32_128_32 = matmul2d_descriptor(32, 128, 32, false, false, false);
    matmul2d<desc_32_128_32, execution_simdgroups<4>> op_tu;
    op_tu.run(tT, tK, tW_dev);
    op_tu.run(tT, tQ, tU_dev);
}

// Stage 2: NAX Chunkwise State Recurrence (4x32 V-col tiles -> 128 TGs, ONLY 10 KB TGSRAM = 3+ TGs/core!)
// Grid: (h_v, 4, 1), Threads: (128, 1, 1) (4 SGs, 32 V-cols per TG -> full 40-core saturation + L2 reuse!)
kernel void fnx_gdn_chunk_rec_m4(device uchar* state_raw    [[buffer(0)]],
                                 device half* UW_buf        [[buffer(1)]],
                                 device half* QK_buf        [[buffer(2)]],
                                 device uchar* MG_buf       [[buffer(3)]],
                                 device float* y            [[buffer(4)]],
                                 constant FnxGdnM4Args& a   [[buffer(5)]],
                                 uint2 tg                   [[threadgroup_position_in_grid]],
                                 ushort tid                 [[thread_index_in_threadgroup]]) {
    const uint h        = tg.x;
    const uint col_tile = tg.y; // 0..3 -> 32 cols each
    const uint hv       = a.h_v;
    if (h >= hv) return;
    const uint j0       = col_tile * 32u;
    const uint n_chunks = (a.n_tok + 31u) >> 5;
    const ulong tot_ch  = ulong(n_chunks) * hv;
    const bool is_bf16  = (a.flags & 1u) != 0u;
    const float scale   = 1.0f / sqrt(128.0f);

    // 10 KB TGSRAM -> 3-4 TGs/core occupancy!
    threadgroup half sS[128][32];
    threadgroup half sD[32][32];

    // 1. Load initial state S[128, j0..j0+31] into TGSRAM (128 threads = 4 rows x 32 cols per step)
    const uint r_off = uint(tid) >> 5;  // 0..3
    const uint c_loc = uint(tid) & 31u; // 0..31
    if (is_bf16) {
        device const ushort* st16 = (device const ushort*)state_raw;
        for (uint i = r_off; i < 128u; i += 4u) {
            sS[i][c_loc] = gdn_m4_bf16_to_h(st16[(i * hv + h) * 128u + j0 + c_loc]);
        }
    } else {
        device const float* st32 = (device const float*)state_raw;
        for (uint i = r_off; i < 128u; i += 4u) {
            sS[i][c_loc] = half(clamp(st32[(i * hv + h) * 128u + j0 + c_loc], -65500.0f, 65500.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using tS_t         = tensor<threadgroup half, extents<int32_t, 32, 128>, tensor_inline>;
    using tD_t         = tensor<threadgroup half, extents<int32_t, 32, 32>,  tensor_inline>;
    using tDev32x128_t = tensor<device half, extents<int32_t, 128, 32>, tensor_inline>;
    using tDev32x32_t  = tensor<device half, extents<int32_t, 32, 32>,  tensor_inline>;
    using tDevKd_t     = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    tS_t tS(&sS[0][0], extents<int32_t, 32, 128>());
    tD_t tD(&sD[0][0], extents<int32_t, 32, 32>());

    constexpr auto desc_ws = matmul2d_descriptor(32, 32, 128, false, false, false);
    constexpr auto desc_md = matmul2d_descriptor(32, 32, 32,  false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_kd = matmul2d_descriptor(128, 32, 32, true,  false, false);
    matmul2d<desc_ws, execution_simdgroups<4>> op_ws;
    matmul2d<desc_md, execution_simdgroups<4>> op_md;
    matmul2d<desc_kd, execution_simdgroups<4>> op_kd;

    device const float* g_last_arr = (device const float*)(MG_buf + tot_ch * 2048ul);

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint t0 = c * 32u;
        const uint L  = min(32u, a.n_tok - t0);
        const ulong ch_id = ulong(c) * hv + h;

        device half* U_ptr     = UW_buf + ch_id * 4096ul;
        device half* W_ptr     = UW_buf + (tot_ch + ch_id) * 4096ul;
        device half* Q_sc_ptr  = QK_buf + ch_id * 4096ul;
        device half* K_dec_ptr = QK_buf + (tot_ch + ch_id) * 4096ul;
        device half* M_ptr     = ((device half*)MG_buf) + ch_id * 1024ul;
        const float g_last = g_last_arr[ch_id];

        tDev32x128_t tW(W_ptr,    extents<int32_t, 128, 32>());
        tDev32x128_t tQ(Q_sc_ptr, extents<int32_t, 128, 32>());
        tDev32x32_t  tM(M_ptr,    extents<int32_t, 32, 32>());

        // A. D_c = U_c - W_c @ S  (32x32)
        auto cWS = op_ws.template get_destination_cooperative_tensor<tDev32x128_t, tS_t, float>();
        op_ws.run(tW, tS, cWS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
            if (cWS.is_valid_element(i)) {
                auto idx = cWS.get_multidimensional_index(i);
                const uint j = uint(idx[0]);
                const uint t = uint(idx[1]);
                const float dval = (t < L) ? (float(U_ptr[t * 128u + j0 + j]) - cWS[i]) : 0.0f;
                sD[t][j] = half(clamp(dval, -65500.0f, 65500.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // B. Y_c = (Q_sc @ S + M_c @ D_c) * (1 / sqrt(128))
        auto cY = op_ws.template get_destination_cooperative_tensor<tDev32x128_t, tS_t, float>();
        op_ws.run(tQ, tS, cY);
        op_md.run(tM, tD, cY);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cY.get_capacity(); ++i) {
            if (cY.is_valid_element(i)) {
                auto idx = cY.get_multidimensional_index(i);
                const uint j = uint(idx[0]);
                const uint t = uint(idx[1]);
                if (t < L) {
                    y[(ulong(t0 + t) * hv + h) * 128ul + j0 + j] = cY[i] * scale;
                }
            }
        }

        // C. S <- g_last * S + K_dec^T @ D_c  (single 128x32x32 NAX op!)
        tDevKd_t tK_all(K_dec_ptr, dextents<int32_t, 2>(128, 32));
        auto cKD = op_kd.template get_destination_cooperative_tensor<tDevKd_t, tD_t, float>();
        op_kd.run(tK_all, tD, cKD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cKD.get_capacity(); ++i) {
            if (cKD.is_valid_element(i)) {
                auto idx = cKD.get_multidimensional_index(i);
                const uint j = uint(idx[0]);
                const uint r = uint(idx[1]);
                sS[r][j] = half(clamp(fma(g_last, float(sS[r][j]), cKD[i]), -65500.0f, 65500.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Store final state back to state_raw
    if (is_bf16) {
        device ushort* st16 = (device ushort*)state_raw;
        for (uint i = r_off; i < 128u; i += 4u) {
            st16[(i * hv + h) * 128u + j0 + c_loc] = gdn_m4_h_to_bf16(sS[i][c_loc]);
        }
    } else {
        device float* st32 = (device float*)state_raw;
        for (uint i = r_off; i < 128u; i += 4u) {
            st32[(i * hv + h) * 128u + j0 + c_loc] = float(sS[i][c_loc]);
        }
    }
}
