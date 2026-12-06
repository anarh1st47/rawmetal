// shaders/flashnext.metal - Apple7-optimized Metal compute kernels for Qwen3.8-Flash-Next (qwen4exp).
//
// Design goals for Apple M1 Max (Apple7, 32 GPU cores, 400 GB/s):
//   - Direct float4 activation dot products with zero 4-plane xprep overhead.
//   - All 14 GGML quant formats used by GSQ-RCO (IQ3_XXS / Q2_0 / IQ2_XS / IQ3_S) and Unsloth UD packs:
//     F32, BF16, Q8_0, Q4_0, Q5_0, Q5_1, Q2_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS.
//   - Threadgroup-cached i-quant grid/sign/IQ4 tables to avoid constant-cache divergent serialization on Apple7.
//   - Native batched window M = 1..8 via function constant FNX_NTOK (decode, batched prefill, DFlash2 verify).
//   - Fused hyper-connection apply + RMSNorm (FNX_HCF) eliminating 96 dispatches/token.
//   - Fused router GEMV + softmax + top-10 + expert-grouping plan in one dispatch.
//   - Both zero-copy mmap GGUF addressing (FNX_ARENA=false) and 4-chunk streaming arena (FNX_ARENA=true).

#include <metal_stdlib>
using namespace metal;

#include "flashnext_grids.h"

// GGML type IDs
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

// Function constants
constant uint FNX_NTOK_C     [[function_constant(0)]];
constant bool FNX_ARENA_C    [[function_constant(1)]];
constant bool FNX_GDN_BF16_C [[function_constant(2)]];

constant uint kNtok    = is_function_constant_defined(FNX_NTOK_C)     ? FNX_NTOK_C  : 1u;
constant bool kArena   = is_function_constant_defined(FNX_ARENA_C)    && FNX_ARENA_C;
constant bool kGdnBf16 = is_function_constant_defined(FNX_GDN_BF16_C) && FNX_GDN_BF16_C;

static inline float fnx_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

static inline ushort fnx_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// =================================================================================================
// Low-level unaligned readers & SIMD reductions
// =================================================================================================
static inline uint rd_u32_u16(device const uchar* p) {
    device const ushort* s = (device const ushort*)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}

static inline float rd_f16(device const uchar* p) {
    return float(*(device const half*)p);
}

template <int LPR>
static inline float lane_sum(float v) {
    if (LPR == 32) return simd_sum(v);
    for (ushort o = LPR / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, o);
    return v;
}

static inline float4 load_f4(device const float* p) {
    return *(device const float4*)p;
}

// =================================================================================================
// Format metadata & threadgroup table loaders
// =================================================================================================
template <int F> struct FnxFmt;
template <> struct FnxFmt<FNX_F32>     { enum { QK = 16,  BB = 64,  UNIT = 16, TAB = 1 }; };
template <> struct FnxFmt<FNX_F16>     { enum { QK = 16,  BB = 32,  UNIT = 16, TAB = 1 }; };
template <> struct FnxFmt<FNX_BF16>    { enum { QK = 16,  BB = 32,  UNIT = 16, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q8_0>    { enum { QK = 32,  BB = 34,  UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q4_0>    { enum { QK = 32,  BB = 18,  UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q4_1>    { enum { QK = 32,  BB = 20,  UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q5_0>    { enum { QK = 32,  BB = 22,  UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q5_1>    { enum { QK = 32,  BB = 24,  UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q2_0>    { enum { QK = 64,  BB = 18,  UNIT = 16, TAB = 1 }; };
template <> struct FnxFmt<FNX_IQ4_NL>  { enum { QK = 32,  BB = 18,  UNIT = 32, TAB = 256 }; };
template <> struct FnxFmt<FNX_IQ4_XS>  { enum { QK = 256, BB = 136, UNIT = 32, TAB = 256 }; };
template <> struct FnxFmt<FNX_Q2_K>    { enum { QK = 256, BB = 84,  UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q3_K>    { enum { QK = 256, BB = 110, UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q4_K>    { enum { QK = 256, BB = 144, UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q5_K>    { enum { QK = 256, BB = 176, UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_Q6_K>    { enum { QK = 256, BB = 210, UNIT = 32, TAB = 1 }; };
template <> struct FnxFmt<FNX_IQ2_XXS> { enum { QK = 256, BB = 66,  UNIT = 16, TAB = 512 + 32 }; };
template <> struct FnxFmt<FNX_IQ2_XS>  { enum { QK = 256, BB = 74,  UNIT = 16, TAB = 1024 + 32 }; };
template <> struct FnxFmt<FNX_IQ2_S>   { enum { QK = 256, BB = 82,  UNIT = 16, TAB = 2048 }; };
template <> struct FnxFmt<FNX_IQ3_XXS> { enum { QK = 256, BB = 98,  UNIT = 16, TAB = 256 + 32 }; };
template <> struct FnxFmt<FNX_IQ3_S>   { enum { QK = 256, BB = 110, UNIT = 16, TAB = 512 }; };

template <int F> static inline void fnx_load_tab(threadgroup uint* tab, ushort tid, ushort nth) {
    (void)tab; (void)tid; (void)nth;
}

static inline void fnx_load_signs(threadgroup uint* tab, int at, ushort tid, ushort nth) {
    threadgroup uchar* s = (threadgroup uchar*)(tab + at);
    for (int i = tid; i < 128; i += nth) s[i] = ksigns_iq2xs[i];
}

template <> inline void fnx_load_tab<FNX_IQ4_NL>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth)
        tab[i] = as_type<uint>(half2(half(kvalues_iq4nl[i & 15]), half(kvalues_iq4nl[i >> 4])));
}
template <> inline void fnx_load_tab<FNX_IQ4_XS>(threadgroup uint* tab, ushort tid, ushort nth) {
    fnx_load_tab<FNX_IQ4_NL>(tab, tid, nth);
}
template <> inline void fnx_load_tab<FNX_IQ3_XXS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth) tab[i] = iq3xxs_grid[i];
    fnx_load_signs(tab, 256, tid, nth);
}
template <> inline void fnx_load_tab<FNX_IQ3_S>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 512; i += nth) tab[i] = iq3s_grid[i];
}
template <> inline void fnx_load_tab<FNX_IQ2_XXS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth) {
        ulong g = iq2xxs_grid[i];
        tab[2 * i]     = uint(g);
        tab[2 * i + 1] = uint(g >> 32);
    }
    fnx_load_signs(tab, 512, tid, nth);
}
template <> inline void fnx_load_tab<FNX_IQ2_XS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 512; i += nth) {
        ulong g = iq2xs_grid[i];
        tab[2 * i]     = uint(g);
        tab[2 * i + 1] = uint(g >> 32);
    }
    fnx_load_signs(tab, 1024, tid, nth);
}
template <> inline void fnx_load_tab<FNX_IQ2_S>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = tid; i < 1024; i += nth) {
        ulong g = iq2s_grid[i];
        tab[2 * i]     = uint(g);
        tab[2 * i + 1] = uint(g >> 32);
    }
}

// =================================================================================================
// Streaming Unit Dot-Accumulate Decoders (ZERO float4 w[16] register arrays -> zero Apple7 spill!)
// Each format streams 4 elements at a time directly into acc[0..NT-1] using aligned loads.
// =================================================================================================
static inline float4 make_signed4_f4(uint g, uint s) {
    const uchar4 v = as_type<uchar4>(g);
    const float4 fv = float4(v);
    const bool4 neg = bool4((s & 1u) != 0u, (s & 2u) != 0u, (s & 4u) != 0u, (s & 8u) != 0u);
    return select(fv, -fv, neg);
}

static inline half4 make_signed4_h4(uint g, uint s) {
    const uchar4 v = as_type<uchar4>(g);
    const half4 hv = half4(v);
    const bool4 neg = bool4((s & 1u) != 0u, (s & 2u) != 0u, (s & 4u) != 0u, (s & 8u) != 0u);
    return select(hv, -hv, neg);
}

template <int NT>
static inline void acc_f4_strided(float4 w, device const float* xbase, uint x_stride, uint k, thread float (&acc)[NT]) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] += dot(w, *(device const float4*)(xbase + uint(t) * x_stride + k));
    }
}

template <int NT>
static inline void acc_f4_indexed(float4 w, device const float* xbase, thread const uint (&xoff)[NT], uint k, thread float (&acc)[NT]) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] += dot(w, *(device const float4*)(xbase + xoff[t] + k));
    }
}

// Unified strided/TG x accessors (compile-time constant NT -> 100% SSA register promotion, ZERO stack spill!)
struct FnxXStrided {
    device const float* base;
    uint stride;
    template <int NT>
    inline void acc4(float4 w, uint k, thread float (&acc)[NT]) const {
        acc_f4_strided<NT>(w, base, stride, k, acc);
    }
    template <int NT>
    inline void acc4_h(half4 w, uint k, thread half (&acc)[NT]) const {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += dot(w, half4(*(device const float4*)(base + uint(t) * stride + k)));
        }
    }
};

struct FnxXTG32 {
    threadgroup const float4* xs; // [t * 64 + (k_in_tile >> 2)] (overflow-proof FP32 for SwiGLU h!)
    template <int NT>
    inline void acc4(float4 w, uint k_in_tile, thread float (&acc)[NT]) const {
        const uint j = k_in_tile >> 2;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += dot(w, xs[uint(t) * 64u + j]);
        }
    }
    template <int NT>
    inline void acc4_h(half4 w, uint k_in_tile, thread half (&acc)[NT]) const {
        const uint j = k_in_tile >> 2;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += dot(w, half4(xs[uint(t) * 64u + j]));
        }
    }
};

struct FnxXTG {
    threadgroup const half4* xs; // [t * 64 + (k_in_tile >> 2)] (half the TGSRAM traffic -> 2x bandwidth on Apple7!)
    template <int NT>
    inline void acc4(float4 w, uint k_in_tile, thread float (&acc)[NT]) const {
        const uint j = k_in_tile >> 2;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += dot(w, float4(xs[uint(t) * 64u + j]));
        }
    }
    template <int NT>
    inline void acc4_h(half4 w, uint k_in_tile, thread half (&acc)[NT]) const {
        const uint j = k_in_tile >> 2;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += dot(w, xs[uint(t) * 64u + j]);
        }
    }
};

template <int NT>
struct FnxXIndexed {
    device const float* base;
    uint off[NT];
    inline void acc4(float4 w, uint k, thread float (&acc)[NT]) const {
        acc_f4_indexed<NT>(w, base, off, k, acc);
    }
    inline void acc4_h(half4 w, uint k, thread half (&acc)[NT]) const {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += dot(w, half4(*(device const float4*)(base + off[t] + k)));
        }
    }
};

template <int F> struct FnxDec;

template <> struct FnxDec<FNX_F32> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const packed_float4* p = (device const packed_float4*)(row + ulong(u) * 64ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) xa.acc4(float4(p[j]), k0 + uint(4 * j), acc);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const packed_float4* p = (device const packed_float4*)(row + ulong(u) * 64ul);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) d4[j] = half4(float4(p[j]));
    }
};

template <> struct FnxDec<FNX_F16> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const packed_half4* p = (device const packed_half4*)(row + ulong(u) * 32ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) xa.acc4(float4(half4(p[j])), k0 + uint(4 * j), acc);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const packed_half4* p = (device const packed_half4*)(row + ulong(u) * 32ul);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) d4[j] = half4(p[j]);
    }
};

template <> struct FnxDec<FNX_BF16> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const packed_ushort4* p = (device const packed_ushort4*)(row + ulong(u) * 32ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xa.acc4(as_type<float4>(uint4(ushort4(p[j])) << 16), k0 + uint(4 * j), acc);
        }
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const packed_ushort4* p = (device const packed_ushort4*)(row + ulong(u) * 32ul);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d4[j] = half4(as_type<float4>(uint4(ushort4(p[j])) << 16));
        }
    }
};

template <> struct FnxDec<FNX_Q8_0> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 34ul;
        const float d = rd_f16(b);
        device const ushort* p = (device const ushort*)(b + 2);
        float ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort4 v = ushort4(*(device const packed_ushort4*)(p + 4 * j));
            const uint w0 = uint(v.x) | (uint(v.y) << 16);
            const uint w1 = uint(v.z) | (uint(v.w) << 16);
            xa.acc4(float4(as_type<char4>(w0)), k0 + uint(8 * j),      ua);
            xa.acc4(float4(as_type<char4>(w1)), k0 + uint(8 * j + 4),  ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(d, ua[t], acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 34ul;
        const half d = *(device const half*)b;
        device const ushort* p = (device const ushort*)(b + 2);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort4 v = ushort4(*(device const packed_ushort4*)(p + 4 * j));
            const uint w0 = uint(v.x) | (uint(v.y) << 16);
            const uint w1 = uint(v.z) | (uint(v.w) << 16);
            d4[2 * j]     = half4(as_type<char4>(w0)) * d;
            d4[2 * j + 1] = half4(as_type<char4>(w1)) * d;
        }
    }
};

template <> struct FnxDec<FNX_Q4_0> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 18ul;
        const float d = rd_f16(b);
        device const ushort* p = (device const ushort*)(b + 2);
        float ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            const float4 lo = float4(as_type<uchar4>(w32 & 0x0F0F0F0Fu)) - 8.0f;
            const float4 hi = float4(as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu)) - 8.0f;
            xa.acc4(lo, k0 + uint(4 * j), ua);
            xa.acc4(hi, k0 + 16u + uint(4 * j), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(d, ua[t], acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 18ul;
        const half d = *(device const half*)b;
        device const ushort* p = (device const ushort*)(b + 2);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            d4[j]     = (half4(as_type<uchar4>(w32 & 0x0F0F0F0Fu)) - 8.0h) * d;
            d4[4 + j] = (half4(as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu)) - 8.0h) * d;
        }
    }
};

template <> struct FnxDec<FNX_Q4_1> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 20ul;
        const float d = rd_f16(b);
        const float m = rd_f16(b + 2);
        device const ushort* p = (device const ushort*)(b + 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            const float4 lo = fma(float4(as_type<uchar4>(w32 & 0x0F0F0F0Fu)), d, m);
            const float4 hi = fma(float4(as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu)), d, m);
            xa.acc4(lo, k0 + uint(4 * j), acc);
            xa.acc4(hi, k0 + 16u + uint(4 * j), acc);
        }
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 20ul;
        const half d = *(device const half*)b;
        const half m = *(device const half*)(b + 2);
        device const ushort* p = (device const ushort*)(b + 4);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            d4[j]     = fma(half4(as_type<uchar4>(w32 & 0x0F0F0F0Fu)), d, m);
            d4[4 + j] = fma(half4(as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu)), d, m);
        }
    }
};

template <> struct FnxDec<FNX_Q5_0> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 22ul;
        const float d = rd_f16(b);
        const uint hb = rd_u32_u16(b + 2);
        device const ushort* p = (device const ushort*)(b + 6);
        float ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            const int j0 = 4 * j;
            const uchar4 lo4 = as_type<uchar4>(w32 & 0x0F0F0F0Fu);
            const uchar4 hi4 = as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu);
            const float4 lo = float4(
                float(int(lo4.x) | int(((hb >> (j0 + 0)) & 1u) << 4)),
                float(int(lo4.y) | int(((hb >> (j0 + 1)) & 1u) << 4)),
                float(int(lo4.z) | int(((hb >> (j0 + 2)) & 1u) << 4)),
                float(int(lo4.w) | int(((hb >> (j0 + 3)) & 1u) << 4))
            ) - 16.0f;
            const float4 hi = float4(
                float(int(hi4.x) | int(((hb >> (j0 + 16)) & 1u) << 4)),
                float(int(hi4.y) | int(((hb >> (j0 + 17)) & 1u) << 4)),
                float(int(hi4.z) | int(((hb >> (j0 + 18)) & 1u) << 4)),
                float(int(hi4.w) | int(((hb >> (j0 + 19)) & 1u) << 4))
            ) - 16.0f;
            xa.acc4(lo, k0 + uint(4 * j), ua);
            xa.acc4(hi, k0 + 16u + uint(4 * j), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(d, ua[t], acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 22ul;
        const half d = *(device const half*)b;
        const uint hb = rd_u32_u16(b + 2);
        device const ushort* p = (device const ushort*)(b + 6);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            const int j0 = 4 * j;
            const uchar4 lo4 = as_type<uchar4>(w32 & 0x0F0F0F0Fu);
            const uchar4 hi4 = as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu);
            const half4 lo = half4(
                half(int(lo4.x) | int(((hb >> (j0 + 0)) & 1u) << 4)),
                half(int(lo4.y) | int(((hb >> (j0 + 1)) & 1u) << 4)),
                half(int(lo4.z) | int(((hb >> (j0 + 2)) & 1u) << 4)),
                half(int(lo4.w) | int(((hb >> (j0 + 3)) & 1u) << 4))
            ) - 16.0h;
            const half4 hi = half4(
                half(int(hi4.x) | int(((hb >> (j0 + 16)) & 1u) << 4)),
                half(int(hi4.y) | int(((hb >> (j0 + 17)) & 1u) << 4)),
                half(int(hi4.z) | int(((hb >> (j0 + 18)) & 1u) << 4)),
                half(int(hi4.w) | int(((hb >> (j0 + 19)) & 1u) << 4))
            ) - 16.0h;
            d4[j]     = lo * d;
            d4[4 + j] = hi * d;
        }
    }
};

template <> struct FnxDec<FNX_Q5_1> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 24ul;
        const float d = rd_f16(b);
        const float m = rd_f16(b + 2);
        const uint hb = rd_u32_u16(b + 4);
        device const ushort* p = (device const ushort*)(b + 8);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            const int j0 = 4 * j;
            const uchar4 lo4 = as_type<uchar4>(w32 & 0x0F0F0F0Fu);
            const uchar4 hi4 = as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu);
            const float4 lo = fma(float4(
                float(int(lo4.x) | int(((hb >> (j0 + 0)) & 1u) << 4)),
                float(int(lo4.y) | int(((hb >> (j0 + 1)) & 1u) << 4)),
                float(int(lo4.z) | int(((hb >> (j0 + 2)) & 1u) << 4)),
                float(int(lo4.w) | int(((hb >> (j0 + 3)) & 1u) << 4))
            ), d, m);
            const float4 hi = fma(float4(
                float(int(hi4.x) | int(((hb >> (j0 + 16)) & 1u) << 4)),
                float(int(hi4.y) | int(((hb >> (j0 + 17)) & 1u) << 4)),
                float(int(hi4.z) | int(((hb >> (j0 + 18)) & 1u) << 4)),
                float(int(hi4.w) | int(((hb >> (j0 + 19)) & 1u) << 4))
            ), d, m);
            xa.acc4(lo, k0 + uint(4 * j), acc);
            xa.acc4(hi, k0 + 16u + uint(4 * j), acc);
        }
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u) * 24ul;
        const half d = *(device const half*)b;
        const half m = *(device const half*)(b + 2);
        const uint hb = rd_u32_u16(b + 4);
        device const ushort* p = (device const ushort*)(b + 8);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w32 = uint(p[2 * j]) | (uint(p[2 * j + 1]) << 16);
            const int j0 = 4 * j;
            const uchar4 lo4 = as_type<uchar4>(w32 & 0x0F0F0F0Fu);
            const uchar4 hi4 = as_type<uchar4>((w32 >> 4) & 0x0F0F0F0Fu);
            d4[j] = fma(half4(
                half(int(lo4.x) | int(((hb >> (j0 + 0)) & 1u) << 4)),
                half(int(lo4.y) | int(((hb >> (j0 + 1)) & 1u) << 4)),
                half(int(lo4.z) | int(((hb >> (j0 + 2)) & 1u) << 4)),
                half(int(lo4.w) | int(((hb >> (j0 + 3)) & 1u) << 4))
            ), d, m);
            d4[4 + j] = fma(half4(
                half(int(hi4.x) | int(((hb >> (j0 + 16)) & 1u) << 4)),
                half(int(hi4.y) | int(((hb >> (j0 + 17)) & 1u) << 4)),
                half(int(hi4.z) | int(((hb >> (j0 + 18)) & 1u) << 4)),
                half(int(hi4.w) | int(((hb >> (j0 + 19)) & 1u) << 4))
            ), d, m);
        }
    }
};

template <> struct FnxDec<FNX_Q2_0> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 2) * 18ul;
        const float d = rd_f16(b);
        device const ushort* p = (device const ushort*)(b + 2 + 4 * (u & 3));
        const ushort a = p[0], c = p[1];
        float ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0f;
        xa.acc4(float4(float(a & 3u), float((a >> 2) & 3u), float((a >> 4) & 3u), float((a >> 6) & 3u)) - 1.0f, k0,      ua);
        xa.acc4(float4(float((a >> 8) & 3u), float((a >> 10) & 3u), float((a >> 12) & 3u), float(a >> 14)) - 1.0f, k0 + 4u,  ua);
        xa.acc4(float4(float(c & 3u), float((c >> 2) & 3u), float((c >> 4) & 3u), float((c >> 6) & 3u)) - 1.0f, k0 + 8u,  ua);
        xa.acc4(float4(float((c >> 8) & 3u), float((c >> 10) & 3u), float((c >> 12) & 3u), float(c >> 14)) - 1.0f, k0 + 12u, ua);
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(d, ua[t], acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 2) * 18ul;
        const half d = *(device const half*)b;
        device const ushort* p = (device const ushort*)(b + 2 + 4 * (u & 3));
        const ushort a = p[0], c = p[1];
        threadgroup half4* d4 = (threadgroup half4*)dst;
        d4[0] = (half4(half(a & 3u), half((a >> 2) & 3u), half((a >> 4) & 3u), half((a >> 6) & 3u)) - 1.0h) * d;
        d4[1] = (half4(half((a >> 8) & 3u), half((a >> 10) & 3u), half((a >> 12) & 3u), half(a >> 14)) - 1.0h) * d;
        d4[2] = (half4(half(c & 3u), half((c >> 2) & 3u), half((c >> 4) & 3u), half((c >> 6) & 3u)) - 1.0h) * d;
        d4[3] = (half4(half((c >> 8) & 3u), half((c >> 10) & 3u), half((c >> 12) & 3u), half(c >> 14)) - 1.0h) * d;
    }
};

template <> struct FnxDec<FNX_IQ4_NL> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u) * 18ul;
        const float d = rd_f16(b);
        device const ushort* p = (device const ushort*)(b + 2);
        float ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort v0 = p[2 * j], v1 = p[2 * j + 1];
            const half2 a0 = as_type<half2>(tab[v0 & 255u]);
            const half2 a1 = as_type<half2>(tab[v0 >> 8]);
            const half2 a2 = as_type<half2>(tab[v1 & 255u]);
            const half2 a3 = as_type<half2>(tab[v1 >> 8]);
            xa.acc4(float4(a0.x, a1.x, a2.x, a3.x), k0 + uint(4 * j), ua);
            xa.acc4(float4(a0.y, a1.y, a2.y, a3.y), k0 + 16u + uint(4 * j), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(d, ua[t], acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u) * 18ul;
        const half d = *(device const half*)b;
        device const ushort* p = (device const ushort*)(b + 2);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort v0 = p[2 * j], v1 = p[2 * j + 1];
            const half2 a0 = as_type<half2>(tab[v0 & 255u]);
            const half2 a1 = as_type<half2>(tab[v0 >> 8]);
            const half2 a2 = as_type<half2>(tab[v1 & 255u]);
            const half2 a3 = as_type<half2>(tab[v1 >> 8]);
            d4[j]     = half4(a0.x, a1.x, a2.x, a3.x) * d;
            d4[4 + j] = half4(a0.y, a1.y, a2.y, a3.y) * d;
        }
    }
};

template <> struct FnxDec<FNX_IQ4_XS> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 3) * 136ul;
        const int ui = u & 7;
        const uint sh = *(device const ushort*)(b + 2);
        const int ls = int((b[4 + (ui >> 1)] >> (4 * (ui & 1))) & 15u) | int(((sh >> (2 * ui)) & 3u) << 4);
        const float dl = rd_f16(b) * float(ls - 32);
        device const uint2* p = (device const uint2*)(b + 8 + 16 * ui);
        const uint2 p0 = p[0];
        const uint2 p1 = p[1];
        const uint ws[4] = {p0.x, p0.y, p1.x, p1.y};
        half ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0h;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w = ws[j];
            const half2 a0 = as_type<half2>(tab[w & 255u]);
            const half2 a1 = as_type<half2>(tab[(w >> 8) & 255u]);
            const half2 a2 = as_type<half2>(tab[(w >> 16) & 255u]);
            const half2 a3 = as_type<half2>(tab[w >> 24]);
            xa.acc4_h(half4(a0.x, a1.x, a2.x, a3.x), k0 + uint(4 * j), ua);
            xa.acc4_h(half4(a0.y, a1.y, a2.y, a3.y), k0 + 16u + uint(4 * j), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(dl, float(ua[t]), acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 3) * 136ul;
        const int ui = u & 7;
        const uint sh = *(device const ushort*)(b + 2);
        const int ls = int((b[4 + (ui >> 1)] >> (4 * (ui & 1))) & 15u) | int(((sh >> (2 * ui)) & 3u) << 4);
        const half dl = half(rd_f16(b) * float(ls - 32));
        device const uint2* p = (device const uint2*)(b + 8 + 16 * ui);
        const uint2 p0 = p[0];
        const uint2 p1 = p[1];
        const uint ws[4] = {p0.x, p0.y, p1.x, p1.y};
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint w = ws[j];
            const half2 a0 = as_type<half2>(tab[w & 255u]);
            const half2 a1 = as_type<half2>(tab[(w >> 8) & 255u]);
            const half2 a2 = as_type<half2>(tab[(w >> 16) & 255u]);
            const half2 a3 = as_type<half2>(tab[w >> 24]);
            d4[j]     = half4(a0.x, a1.x, a2.x, a3.x) * dl;
            d4[4 + j] = half4(a0.y, a1.y, a2.y, a3.y) * dl;
        }
    }
};

template <> struct FnxDec<FNX_IQ2_XXS> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 66ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint a0 = rd_u32_u16(b + 2 + 8 * ib);
        const uint a1 = rd_u32_u16(b + 2 + 8 * ib + 4);
        const float db = rd_f16(b) * (0.5f + float(a1 >> 28)) * 0.25f;
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 512);
        half ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0h;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int l = 2 * h + l2;
            const uint idx = (a0 >> (8 * l)) & 255u;
            const uint s = uint(signs[(a1 >> (7 * l)) & 127u]);
            xa.acc4_h(make_signed4_h4(tab[2 * idx],     s),      k0 + uint(8 * l2),     ua);
            xa.acc4_h(make_signed4_h4(tab[2 * idx + 1], s >> 4), k0 + uint(8 * l2 + 4), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(db, float(ua[t]), acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 66ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint a0 = rd_u32_u16(b + 2 + 8 * ib);
        const uint a1 = rd_u32_u16(b + 2 + 8 * ib + 4);
        const half db = half(rd_f16(b) * (0.5f + float(a1 >> 28)) * 0.25f);
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 512);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int l = 2 * h + l2;
            const uint idx = (a0 >> (8 * l)) & 255u;
            const uint s = uint(signs[(a1 >> (7 * l)) & 127u]);
            d4[2 * l2]     = make_signed4_h4(tab[2 * idx],     s) * db;
            d4[2 * l2 + 1] = make_signed4_h4(tab[2 * idx + 1], s >> 4) * db;
        }
    }
};

template <> struct FnxDec<FNX_IQ2_XS> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 74ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint sc = uint(b[66 + ib]);
        const float db = rd_f16(b) * (0.5f + float((sc >> (4 * h)) & 15u)) * 0.25f;
        device const ushort* qs = (device const ushort*)(b + 2);
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 1024);
        half ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0h;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const uint v = uint(qs[4 * ib + 2 * h + l2]);
            const uint idx = v & 511u;
            const uint s = uint(signs[v >> 9]);
            xa.acc4_h(make_signed4_h4(tab[2 * idx],     s),      k0 + uint(8 * l2),     ua);
            xa.acc4_h(make_signed4_h4(tab[2 * idx + 1], s >> 4), k0 + uint(8 * l2 + 4), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(db, float(ua[t]), acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 74ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint sc = uint(b[66 + ib]);
        const half db = half(rd_f16(b) * (0.5f + float((sc >> (4 * h)) & 15u)) * 0.25f);
        device const ushort* qs = (device const ushort*)(b + 2);
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 1024);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const uint v = uint(qs[4 * ib + 2 * h + l2]);
            const uint idx = v & 511u;
            const uint s = uint(signs[v >> 9]);
            d4[2 * l2]     = make_signed4_h4(tab[2 * idx],     s) * db;
            d4[2 * l2 + 1] = make_signed4_h4(tab[2 * idx + 1], s >> 4) * db;
        }
    }
};

template <> struct FnxDec<FNX_IQ2_S> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 82ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint qh = uint(b[66 + ib]);
        const uint sc = uint(b[74 + ib]);
        const float db = rd_f16(b) * (0.5f + float((sc >> (4 * h)) & 15u)) * 0.25f;
        const uint q2 = uint(*(device const ushort*)(b + 2 + 4 * ib + 2 * h));
        const uint s2 = uint(*(device const ushort*)(b + 34 + 4 * ib + 2 * h));
        half ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0h;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int l = 2 * h + l2;
            const uint idx = ((q2 >> (8 * l2)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint s = (s2 >> (8 * l2)) & 255u;
            xa.acc4_h(make_signed4_h4(tab[2 * idx],     s),      k0 + uint(8 * l2),     ua);
            xa.acc4_h(make_signed4_h4(tab[2 * idx + 1], s >> 4), k0 + uint(8 * l2 + 4), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(db, float(ua[t]), acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 82ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint qh = uint(b[66 + ib]);
        const uint sc = uint(b[74 + ib]);
        const half db = half(rd_f16(b) * (0.5f + float((sc >> (4 * h)) & 15u)) * 0.25f);
        const uint q2 = uint(*(device const ushort*)(b + 2 + 4 * ib + 2 * h));
        const uint s2 = uint(*(device const ushort*)(b + 34 + 4 * ib + 2 * h));
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int l = 2 * h + l2;
            const uint idx = ((q2 >> (8 * l2)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint s = (s2 >> (8 * l2)) & 255u;
            d4[2 * l2]     = make_signed4_h4(tab[2 * idx],     s) * db;
            d4[2 * l2 + 1] = make_signed4_h4(tab[2 * idx + 1], s >> 4) * db;
        }
    }
};

template <> struct FnxDec<FNX_IQ3_XXS> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 98ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint aux = rd_u32_u16(b + 2 + 64 + 4 * ib);
        const float db = rd_f16(b) * (0.5f + float(aux >> 28)) * 0.5f;
        const uint q4 = rd_u32_u16(b + 2 + 8 * ib + 4 * h);
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 256);
        half ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0h;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int l = 2 * h + l2;
            const uint s = uint(signs[(aux >> (7 * l)) & 127u]);
            xa.acc4_h(make_signed4_h4(tab[(q4 >> (16 * l2)) & 255u],     s),      k0 + uint(8 * l2),     ua);
            xa.acc4_h(make_signed4_h4(tab[(q4 >> (16 * l2 + 8)) & 255u], s >> 4), k0 + uint(8 * l2 + 4), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(db, float(ua[t]), acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 98ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint aux = rd_u32_u16(b + 2 + 64 + 4 * ib);
        const half db = half(rd_f16(b) * (0.5f + float(aux >> 28)) * 0.5f);
        const uint q4 = rd_u32_u16(b + 2 + 8 * ib + 4 * h);
        threadgroup const uchar* signs = (threadgroup const uchar*)(tab + 256);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int l = 2 * h + l2;
            const uint s = uint(signs[(aux >> (7 * l)) & 127u]);
            d4[2 * l2]     = make_signed4_h4(tab[(q4 >> (16 * l2)) & 255u],     s) * db;
            d4[2 * l2 + 1] = make_signed4_h4(tab[(q4 >> (16 * l2 + 8)) & 255u], s >> 4) * db;
        }
    }
};

template <> struct FnxDec<FNX_IQ3_S> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 110ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint qh = uint(b[66 + ib]);
        const uint sc = uint(b[106 + (ib >> 1)]);
        const float db = rd_f16(b) * float(1u + 2u * ((sc >> (4 * (ib & 1))) & 15u));
        const uint q4 = rd_u32_u16(b + 2 + 8 * ib + 4 * h);
        const uint s2 = uint(*(device const ushort*)(b + 74 + 4 * ib + 2 * h));
        half ua[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) ua[t] = 0.0h;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int l = 2 * h + l2;
            const uint i1 = ((q4 >> (16 * l2)) & 255u)     | ((qh << (8 - 2 * l)) & 256u);
            const uint i2 = ((q4 >> (16 * l2 + 8)) & 255u) | ((qh << (7 - 2 * l)) & 256u);
            const uint s = (s2 >> (8 * l2)) & 255u;
            xa.acc4_h(make_signed4_h4(tab[i1], s),      k0 + uint(8 * l2),     ua);
            xa.acc4_h(make_signed4_h4(tab[i2], s >> 4), k0 + uint(8 * l2 + 4), ua);
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fma(db, float(ua[t]), acc[t]);
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint* tab) {
        device const uchar* b = row + ulong(u >> 4) * 110ul;
        const int ui = u & 15;
        const int ib = ui >> 1, h = ui & 1;
        const uint qh = uint(b[66 + ib]);
        const uint sc = uint(b[106 + (ib >> 1)]);
        const half db = half(rd_f16(b) * float(1u + 2u * ((sc >> (4 * (ib & 1))) & 15u)));
        const uint q4 = rd_u32_u16(b + 2 + 8 * ib + 4 * h);
        const uint s2 = uint(*(device const ushort*)(b + 74 + 4 * ib + 2 * h));
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int l = 2 * h + l2;
            const uint i1 = ((q4 >> (16 * l2)) & 255u)     | ((qh << (8 - 2 * l)) & 256u);
            const uint i2 = ((q4 >> (16 * l2 + 8)) & 255u) | ((qh << (7 - 2 * l)) & 256u);
            const uint s = (s2 >> (8 * l2)) & 255u;
            d4[2 * l2]     = make_signed4_h4(tab[i1], s) * db;
            d4[2 * l2 + 1] = make_signed4_h4(tab[i2], s >> 4) * db;
        }
    }
};

static inline int fnx_scale_k3(int s_idx, device const uchar* sc) {
    const int q4 = s_idx >> 2;
    const int r4 = s_idx & 3;
    const uint lo = (s_idx < 8) ? (uint(sc[s_idx]) & 0x0Fu) : (uint(sc[s_idx - 8]) >> 4);
    const uint hi = (uint(sc[8 + r4]) >> uint(2 * q4)) & 3u;
    return int(lo | (hi << 4)) - 32;
}

template <> struct FnxDec<FNX_Q2_K> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 84ul;
        const int ui = u & 7;
        const int h = ui >> 2;
        const uint sh = uint((ui & 3) * 2);
        const float d  = rd_f16(b + 80);
        const float mn = rd_f16(b + 82);
        #pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            const uint sc = uint(b[2 * ui + half16]);
            const float ds = d * float(sc & 0x0Fu);
            const float ms = -mn * float(sc >> 4);
            device const ushort* qp = (device const ushort*)(b + 16 + 32 * h + 16 * half16);
            const ushort4 q0 = ushort4(*(device const packed_ushort4*)qp);
            const ushort4 q1 = ushort4(*(device const packed_ushort4*)(qp + 4));
            const uint qv[4] = {
                uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
                uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16)
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uchar4 qb = as_type<uchar4>((qv[j] >> sh) & 0x03030303u);
                xa.acc4(fma(float4(qb), ds, ms), k0 + uint(16 * half16 + 4 * j), acc);
            }
        }
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 84ul;
        const int ui = u & 7;
        const int h = ui >> 2;
        const uint sh = uint((ui & 3) * 2);
        const float d  = rd_f16(b + 80);
        const float mn = rd_f16(b + 82);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            const uint sc = uint(b[2 * ui + half16]);
            const half ds = half(d * float(sc & 0x0Fu));
            const half ms = half(-mn * float(sc >> 4));
            device const ushort* qp = (device const ushort*)(b + 16 + 32 * h + 16 * half16);
            const ushort4 q0 = ushort4(*(device const packed_ushort4*)qp);
            const ushort4 q1 = ushort4(*(device const packed_ushort4*)(qp + 4));
            const uint qv[4] = {
                uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
                uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16)
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uchar4 qb = as_type<uchar4>((qv[j] >> sh) & 0x03030303u);
                d4[4 * half16 + j] = fma(half4(qb), ds, ms);
            }
        }
    }
};

template <> struct FnxDec<FNX_Q3_K> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 110ul;
        const int ui = u & 7;
        const int h = ui >> 2;
        const uint sh = uint((ui & 3) * 2);
        const float d = rd_f16(b + 108);
        #pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            const float ds = d * float(fnx_scale_k3(2 * ui + half16, b + 96));
            device const ushort* hm = (device const ushort*)(b + 16 * half16);
            device const ushort* qp = (device const ushort*)(b + 32 + 32 * h + 16 * half16);
            const ushort4 h0 = ushort4(*(device const packed_ushort4*)hm);
            const ushort4 h1 = ushort4(*(device const packed_ushort4*)(hm + 4));
            const ushort4 q0 = ushort4(*(device const packed_ushort4*)qp);
            const ushort4 q1 = ushort4(*(device const packed_ushort4*)(qp + 4));
            const uint hv[4] = {
                uint(h0.x) | (uint(h0.y) << 16), uint(h0.z) | (uint(h0.w) << 16),
                uint(h1.x) | (uint(h1.y) << 16), uint(h1.z) | (uint(h1.w) << 16)
            };
            const uint qv[4] = {
                uint(q0.x) | (uint(q0.y) << 16), uint(q0.z) | (uint(q0.w) << 16),
                uint(q1.x) | (uint(q1.y) << 16), uint(q1.z) | (uint(q1.w) << 16)
            };
            float ua[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) ua[t] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint qlo = (qv[j] >> sh) & 0x03030303u;
                const uint qhi = ((hv[j] >> uint(ui)) & 0x01010101u) << 2;
                xa.acc4(float4(as_type<uchar4>(qlo | qhi)) - 4.0f, k0 + uint(16 * half16 + 4 * j), ua);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fma(ds, ua[t], acc[t]);
        }
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 110ul;
        const int ui = u & 7;
        const int h = ui >> 2;
        const uint sh = uint((ui & 3) * 2);
        const float d = rd_f16(b + 108);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            const half ds = half(d * float(fnx_scale_k3(2 * ui + half16, b + 96)));
            device const ushort* hm = (device const ushort*)(b + 16 * half16);
            device const ushort* qp = (device const ushort*)(b + 32 + 32 * h + 16 * half16);
            const ushort4 h0 = ushort4(*(device const packed_ushort4*)hm);
            const ushort4 h1 = ushort4(*(device const packed_ushort4*)(hm + 4));
            const ushort4 q0 = ushort4(*(device const packed_ushort4*)qp);
            const ushort4 q1 = ushort4(*(device const packed_ushort4*)(qp + 4));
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
                const uint qhi = ((hv[j] >> uint(ui)) & 0x01010101u) << 2;
                d4[4 * half16 + j] = (half4(as_type<uchar4>(qlo | qhi)) - 4.0h) * ds;
            }
        }
    }
};

static inline void fnx_scale_min_k4(int j, device const uchar* sc, thread uint& d, thread uint& m) {
    if (j < 4) {
        d = uint(sc[j] & 63u);
        m = uint(sc[j + 4] & 63u);
    } else {
        d = uint((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        m = uint((sc[j + 4] >> 4)    | ((sc[j] >> 6) << 4));
    }
}

template <> struct FnxDec<FNX_Q4_K> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 144ul;
        const int ui = u & 7;
        const int c = ui >> 1, hi = ui & 1;
        uint su, mu;
        fnx_scale_min_k4(ui, b + 4, su, mu);
        const float ds = rd_f16(b) * float(su);
        const float ms = -rd_f16(b + 2) * float(mu);
        device const uint4* ql = (device const uint4*)(b + 16 + 32 * c);
        const uint4 q0 = ql[0];
        const uint4 q1 = ql[1];
        const uint qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint ql4 = qv[j];
            const uchar4 qb = as_type<uchar4>(hi ? ((ql4 >> 4) & 0x0F0F0F0Fu) : (ql4 & 0x0F0F0F0Fu));
            xa.acc4(fma(float4(qb), ds, ms), k0 + uint(4 * j), acc);
        }
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 144ul;
        const int ui = u & 7;
        const int c = ui >> 1, hi = ui & 1;
        uint su, mu;
        fnx_scale_min_k4(ui, b + 4, su, mu);
        const half ds = half(rd_f16(b) * float(su));
        const half ms = half(-rd_f16(b + 2) * float(mu));
        device const uint4* ql = (device const uint4*)(b + 16 + 32 * c);
        const uint4 q0 = ql[0];
        const uint4 q1 = ql[1];
        const uint qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint ql4 = qv[j];
            const uchar4 qb = as_type<uchar4>(hi ? ((ql4 >> 4) & 0x0F0F0F0Fu) : (ql4 & 0x0F0F0F0Fu));
            d4[j] = fma(half4(qb), ds, ms);
        }
    }
};

template <> struct FnxDec<FNX_Q5_K> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 176ul;
        const int ui = u & 7;
        const int c = ui >> 1, hi = ui & 1;
        uint su, mu;
        fnx_scale_min_k4(ui, b + 4, su, mu);
        const float ds = rd_f16(b) * float(su);
        const float ms = -rd_f16(b + 2) * float(mu);
        device const uint4* qh = (device const uint4*)(b + 16);
        device const uint4* ql = (device const uint4*)(b + 48 + 32 * c);
        const uint q_sh = hi ? 4u : 0u;
        #pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            const uint4 l = ql[half16];
            const uint4 h = qh[half16];
            const uint lv[4] = {l.x, l.y, l.z, l.w};
            const uint hv[4] = {h.x, h.y, h.z, h.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint qlo = (lv[j] >> q_sh) & 0x0F0F0F0Fu;
                const uint qhi = ((hv[j] >> uint(ui)) & 0x01010101u) << 4;
                const uchar4 qb = as_type<uchar4>(qlo | qhi);
                xa.acc4(fma(float4(qb), ds, ms), k0 + uint(16 * half16 + 4 * j), acc);
            }
        }
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 176ul;
        const int ui = u & 7;
        const int c = ui >> 1, hi = ui & 1;
        uint su, mu;
        fnx_scale_min_k4(ui, b + 4, su, mu);
        const half ds = half(rd_f16(b) * float(su));
        const half ms = half(-rd_f16(b + 2) * float(mu));
        device const uint4* qh = (device const uint4*)(b + 16);
        device const uint4* ql = (device const uint4*)(b + 48 + 32 * c);
        const uint4 l0 = ql[0], l1 = ql[1];
        const uint4 h0 = qh[0], h1 = qh[1];
        const uint lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const uint hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint ql4 = lv[j];
            const uint qh4 = hv[j];
            const uint qlo = hi ? ((ql4 >> 4) & 0x0F0F0F0Fu) : (ql4 & 0x0F0F0F0Fu);
            const uint qhi = ((qh4 >> uint(ui)) & 0x01010101u) << 4;
            const uchar4 qb = as_type<uchar4>(qlo | qhi);
            d4[j] = fma(half4(qb), ds, ms);
        }
    }
};

template <> struct FnxDec<FNX_Q6_K> {
    template <int NT, typename XAcc>
    static inline void dot_acc(device const uchar* row, int u, thread const XAcc& xa,
                               uint k0, thread float (&acc)[NT], threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 210ul;
        const int ui = u & 7;
        const int h = ui >> 2;
        const int qid = ui & 3;
        device const ushort* ql = (device const ushort*)(b + 64 * h + ((qid & 1) ? 32 : 0));
        device const ushort* qh = (device const ushort*)(b + 128 + 32 * h);
        device const char*   sc = (device const char*)(b + 192 + 8 * h);
        const float d = rd_f16(b + 208);
        const float ds0 = d * float(sc[2 * qid]);
        const float ds1 = d * float(sc[2 * qid + 1]);
        const uint ql_shr = (qid >= 2) ? 4u : 0u;
        const uint qh_shr = uint(2 * qid);
        #pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            const float ds = (half16 == 0) ? ds0 : ds1;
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
            float ua[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) ua[t] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint qlo = (lv[j] >> ql_shr) & 0x0F0F0F0Fu;
                const uint qhi = ((hv[j] >> qh_shr) & 0x03030303u) << 4;
                const float4 qv = float4(as_type<uchar4>(qlo | qhi)) - 32.0f;
                xa.acc4(qv, k0 + uint(16 * half16 + 4 * j), ua);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fma(ds, ua[t], acc[t]);
        }
    }
    static inline void dequant_to_tg(device const uchar* row, int u, threadgroup half* dst, threadgroup const uint*) {
        device const uchar* b = row + ulong(u >> 3) * 210ul;
        const int ui = u & 7;
        const int h = ui >> 2;
        const int qid = ui & 3;
        device const ushort* ql = (device const ushort*)(b + 64 * h + ((qid & 1) ? 32 : 0));
        device const ushort* qh = (device const ushort*)(b + 128 + 32 * h);
        device const char*   sc = (device const char*)(b + 192 + 8 * h);
        const float d = rd_f16(b + 208);
        const half ds0 = half(d * float(sc[2 * qid]));
        const half ds1 = half(d * float(sc[2 * qid + 1]));
        const uint ql_shr = (qid >= 2) ? 4u : 0u;
        const uint qh_shr = uint(2 * qid);
        threadgroup half4* d4 = (threadgroup half4*)dst;
        #pragma unroll
        for (int half16 = 0; half16 < 2; ++half16) {
            const half ds = (half16 == 0) ? ds0 : ds1;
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
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint qlo = (lv[j] >> ql_shr) & 0x0F0F0F0Fu;
                const uint qhi = ((hv[j] >> qh_shr) & 0x03030303u) << 4;
                d4[4 * half16 + j] = (half4(as_type<uchar4>(qlo | qhi)) - 32.0h) * ds;
            }
        }
    }
};

// =================================================================================================
// Hyper-Connection (mHC) Helpers & Kernels
// =================================================================================================
struct FnxGrArgs {
    uint n_embd;   // 2560
    uint hc;       // 4
    uint hc_lr;    // 320
    uint n_tok;    // 1..8
    uint apply;    // 0 or 1
    float eps;     // 1e-6
    uint has_inj;  // 1 normally, 0 for output_hc
    uint skip_xn;  // 1 in prefill when all consumers read FP16 xnh (skips 20MB FP32 xn write!)
};

// Helper: register-resident gr_norm for common multiples of 256 (H=2560 -> NJ=10, H=2048 -> NJ=8)
template <int NJ>
static inline void fnx_gr_norm_fixed(device float* r, device const float* b, device const float* w,
                                     device float* o, device half* oh, float g, uint apply, uint skip_xn,
                                     uint n, float eps, threadgroup float* part, ushort tid, ushort sg, ushort lane) {
    float rv[NJ], wv[NJ], bv[NJ];
    #pragma unroll
    for (int j = 0; j < NJ; ++j) rv[j] = r[tid + 256u * uint(j)];
    if (apply) {
        #pragma unroll
        for (int j = 0; j < NJ; ++j) bv[j] = b[tid + 256u * uint(j)];
    }
    #pragma unroll
    for (int j = 0; j < NJ; ++j) wv[j] = w[tid + 256u * uint(j)];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        float v = rv[j];
        if (apply) {
            v = fma(bv[j], g, v);
            rv[j] = v;
        }
        ss = fma(v, v, ss);
    }
    if (apply) {
        #pragma unroll
        for (int j = 0; j < NJ; ++j) r[tid + 256u * uint(j)] = rv[j];
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + eps);
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const float v = rv[j] * wv[j] * rs;
        if ((skip_xn & 1u) == 0u) o[tid + 256u * uint(j)] = v;
        if ((skip_xn & 2u) == 0u) oh[tid + 256u * uint(j)] = half(clamp(v, -65500.0f, 65500.0f));
    }
}

// Vectorized float4 gr_norm for H=2048 (2 float4s/thread -> 4x fewer memory instructions!)
static inline void fnx_gr_norm_2048(device float* r, device const float* b, device const float* w,
                                    device float* o, device half* oh, float g, uint apply, uint skip_xn,
                                    float eps, threadgroup float* part, ushort tid, ushort sg, ushort lane) {
    device float4* r4 = (device float4*)r;
    device const float4* b4 = (device const float4*)b;
    device const float4* w4 = (device const float4*)w;
    device float4* o4 = (device float4*)o;
    device half4*  oh4 = (device half4*)oh;
    float4 rv0 = r4[tid], rv1 = r4[tid + 256u];
    const float4 wv0 = w4[tid], wv1 = w4[tid + 256u];
    if (apply) {
        rv0 = fma(b4[tid], g, rv0);
        rv1 = fma(b4[tid + 256u], g, rv1);
        r4[tid]        = rv0;
        r4[tid + 256u] = rv1;
    }
    float ss = simd_sum(dot(rv0, rv0) + dot(rv1, rv1));
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / 2048.0f + eps);
    const float4 v0 = rv0 * wv0 * rs;
    const float4 v1 = rv1 * wv1 * rs;
    if ((skip_xn & 1u) == 0u) { o4[tid] = v0; o4[tid + 256u] = v1; }
    if ((skip_xn & 2u) == 0u) {
        oh4[tid]        = half4(clamp(v0, -65500.0f, 65500.0f));
        oh4[tid + 256u] = half4(clamp(v1, -65500.0f, 65500.0f));
    }
}

// Standalone batched-load gr_norm: grid (hc=4, n_tok), 256 threads
// Writes both FP32 xn (for gr_up / M=1) and FP16 xnh (for zero-barrier Apple7 MMA gr_down!).
kernel void fnx_gr_norm(device float* R          [[buffer(0)]],
                        device const float* bo   [[buffer(1)]],
                        device const float* inj  [[buffer(2)]],
                        device const float* wn   [[buffer(3)]],
                        device float* xn         [[buffer(4)]],
                        constant FnxGrArgs& a    [[buffer(5)]],
                        device half* xnh         [[buffer(6)]],
                        uint3 tg   [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]],
                        ushort sg  [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    device const float* b = bo + t * n;
    device const float* w = wn + c * n;
    device float* o  = xn  + (t * a.hc + c) * n;
    device half*  oh = xnh + (t * a.hc + c) * n;
    const float g = a.apply ? (2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc)))) : 0.0f;
    if (n == 2560u) {
        fnx_gr_norm_fixed<10>(r, b, w, o, oh, g, a.apply, a.skip_xn, n, a.eps, part, tid, sg, lane);
        return;
    }
    if (n == 2048u) {
        fnx_gr_norm_2048(r, b, w, o, oh, g, a.apply, a.skip_xn, a.eps, part, tid, sg, lane);
        return;
    }
    float ss = 0.0f;
    for (uint i = uint(tid); i < n; i += 256u) {
        float v = r[i];
        if (a.apply) {
            v = fma(b[i], g, v);
            r[i] = v;
        }
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    for (uint i = uint(tid); i < n; i += 256u) {
        const float v = r[i] * w[i] * rs;
        if ((a.skip_xn & 1u) == 0u) o[i] = v;
        if ((a.skip_xn & 2u) == 0u) oh[i] = half(clamp(v, -65500.0f, 65500.0f));
    }
}

// Fast 4-thread-per-block coalesced Q8_0 helper (ix=lane>>2 reads 8 consecutive blocks, il=lane&3 reads 8 consecutive int8s!)
static inline float fnx_q8_dot8(device const uchar* blk, uint il, float4 yl0, float4 yl1) {
    const float d = rd_f16(blk);
    const ushort4 v = ushort4(*(device const packed_ushort4*)(blk + 2u + il * 8u));
    const uint w0 = uint(v.x) | (uint(v.y) << 16);
    const uint w1 = uint(v.z) | (uint(v.w) << 16);
    return d * (dot(float4(as_type<char4>(w0)), yl0) + dot(float4(as_type<char4>(w1)), yl1));
}

// gr_down M=1: 2 rows/TG (162 TGs x 2 SGs = 324 SGs -> 5.06 waves on 32 cores!), ZERO barriers, ZERO TGSRAM!
template <int F, int FI>
kernel void fnx_gr_down1_t(device const uchar* w_down   [[buffer(0)]],
                           device const uchar* w_inject [[buffer(1)]],
                           device const float* xn       [[buffer(2)]],
                           device float* lo             [[buffer(3)]],
                           device float* inject         [[buffer(4)]],
                           constant FnxGrArgs& a        [[buffer(5)]],
                           uint3 tg   [[threadgroup_position_in_grid]],
                           ushort sg  [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint notab[1];
    const uint row = tg.x * 2u + uint(sg);
    const uint nrows = a.hc_lr + (a.has_inj ? a.hc : 0u);
    if (row >= nrows) return;
    const int nin = int(a.hc * a.n_embd);
    const FnxXStrided xa{xn, uint(nin)};
    float acc[1] = {0.0f};
    if (row < a.hc_lr) {
        constexpr int UNIT = FnxFmt<F>::UNIT;
        const ulong rb = ulong(nin / FnxFmt<F>::QK) * ulong(FnxFmt<F>::BB);
        device const uchar* rp = w_down + ulong(row) * rb;
        const int U = nin / UNIT;
        int u = int(lane);
        for (; u + 32 < U; u += 64) {
            FnxDec<F>::template dot_acc<1>(rp, u,      xa, uint(u * UNIT),        acc, notab);
            FnxDec<F>::template dot_acc<1>(rp, u + 32, xa, uint((u + 32) * UNIT), acc, notab);
        }
        if (u < U) {
            FnxDec<F>::template dot_acc<1>(rp, u, xa, uint(u * UNIT), acc, notab);
        }
    } else {
        constexpr int UNIT = FnxFmt<FI>::UNIT;
        const ulong rbi = ulong(nin / FnxFmt<FI>::QK) * ulong(FnxFmt<FI>::BB);
        device const uchar* rp = w_inject + ulong(row - a.hc_lr) * rbi;
        const int U = nin / UNIT;
        for (int u = int(lane); u < U; u += 32) {
            FnxDec<FI>::template dot_acc<1>(rp, u, xa, uint(u * UNIT), acc, notab);
        }
    }
    const float v = simd_sum(acc[0]);
    if (lane == 0) {
        if (row < a.hc_lr) {
            const float z = v / float(a.hc);
            lo[row] = z / (1.0f + exp(-z));
        } else {
            inject[row - a.hc_lr] = v;
        }
    }
}

template <uint STRIDE4>
struct FnxXTGS {
    threadgroup const half4* xs;
    template <int M>
    inline void acc4(float4 w, uint k_local, thread float (&acc)[M]) const {
        const uint k4 = k_local >> 2;
        #pragma unroll
        for (int t = 0; t < M; ++t) acc[t] += dot(w, float4(xs[uint(t) * STRIDE4 + k4]));
    }
    template <int M>
    inline void acc4_h(half4 w, uint k_local, thread half (&acc)[M]) const {
        const uint k4 = k_local >> 2;
        #pragma unroll
        for (int t = 0; t < M; ++t) acc[t] += dot(w, xs[uint(t) * STRIDE4 + k4]);
    }
};

template <uint STRIDE4>
struct FnxXTGS32 {
    threadgroup const float4* xs;
    template <int M>
    inline void acc4(float4 w, uint k_local, thread float (&acc)[M]) const {
        const uint k4 = k_local >> 2;
        #pragma unroll
        for (int t = 0; t < M; ++t) acc[t] += dot(w, xs[uint(t) * STRIDE4 + k4]);
    }
};

// gr_down batched (M=2..8): 8 rows/TG (41 TGs filling all 32 Apple7 cores) with FP32 TG-staged
// float4 tiles! Cuts L2 xn-traffic 8x, keeps 100% FP32 accuracy, and runs 15-40x faster at M=7!
template <int F, int FI, int NT>
kernel void fnx_gr_down_batched_t(device const uchar* w_down   [[buffer(0)]],
                                  device const uchar* w_inject [[buffer(1)]],
                                  device const float* xn       [[buffer(2)]],
                                  device float* lo             [[buffer(3)]],
                                  device float* inject         [[buffer(4)]],
                                  constant FnxGrArgs& a        [[buffer(5)]],
                                  uint3 tg   [[threadgroup_position_in_grid]],
                                  ushort sg  [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT_F = FnxFmt<F>::UNIT;
    constexpr int TILE = 512;
    constexpr int F4_TILE = TILE / 4; // 128
    // UNIT=16 (BF16): LPR=32, RG=1, SG=8 (256 th) -> 8 rows/TG, 100% lanes active!
    // UNIT=32 (Q8_0): LPR=16, RG=2, SG=4 (128 th) -> 8 rows/TG, 100% lanes active!
    constexpr int LPR = TILE / UNIT_F;
    constexpr int RG  = 32 / LPR;
    constexpr int SG  = 8 / RG;
    constexpr int NTH = SG * 32;
    threadgroup float4 xs[NT * F4_TILE]; // 8 KB (NT=4) / 16 KB (NT=8) — 100% FP32 exact!
    threadgroup uint notab[1];
    const uint row = tg.x * 8u + uint(sg) * uint(RG) + (uint(lane) / uint(LPR));
    const uint li  = uint(lane) % uint(LPR);
    const uint nrows = a.hc_lr + (a.has_inj ? a.hc : 0u);
    const uint nin = a.hc * a.n_embd;
    const uint n_f4 = nin >> 2;
    const bool is_dn = (row < a.hc_lr);
    const bool valid = (row < nrows);

    device const uchar* rp = w_down;
    if (valid) {
        if (is_dn) {
            const ulong rb = ulong(nin / uint(FnxFmt<F>::QK)) * ulong(FnxFmt<F>::BB);
            rp = w_down + ulong(row) * rb;
        } else {
            const ulong rbi = ulong(nin / uint(FnxFmt<FI>::QK)) * ulong(FnxFmt<FI>::BB);
            rp = w_inject + ulong(row - a.hc_lr) * rbi;
        }
    }

    const FnxXTGS32<128u> xtg{xs};
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (uint k0 = 0u; k0 < nin; k0 += uint(TILE)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(NT * F4_TILE); i += uint(NTH)) {
            const uint c = i >> 7;
            const uint j = i & 127u;
            const uint cc = min(c, a.n_tok - 1u);
            const uint kf4 = (k0 >> 2) + j;
            xs[i] = (kf4 < n_f4) ? *(device const float4*)(xn + cc * nin + kf4 * 4u) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            if (is_dn) {
                const uint k_off = k0 + li * uint(UNIT_F);
                if (k_off < nin) FnxDec<F>::template dot_acc<NT>(rp, int(k_off / uint(UNIT_F)), xtg, li * uint(UNIT_F), acc, notab);
            } else {
                constexpr int UNIT_I = FnxFmt<FI>::UNIT;
                constexpr int U_TILE_I = TILE / UNIT_I;
                for (int ul = int(li); ul < U_TILE_I; ul += LPR) {
                    const uint k_off = k0 + uint(ul * UNIT_I);
                    if (k_off < nin) FnxDec<FI>::template dot_acc<NT>(rp, int(k_off / uint(UNIT_I)), xtg, uint(ul * UNIT_I), acc, notab);
                }
            }
        }
    }
    if (!valid) return;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = lane_sum<LPR>(acc[t]);
        if (li == 0 && uint(t) < a.n_tok) {
            if (is_dn) {
                const float z = v / float(a.hc);
                lo[uint(t) * a.hc_lr + row] = z / (1.0f + exp(-z));
            } else {
                inject[uint(t) * a.hc + (row - a.hc_lr)] = v;
            }
        }
    }
}

// gr_up:
// - NT == 1: ZERO-barrier, ZERO-TGSRAM 128-thread (4 SG, LPR=8 -> 16 d/TG) register-accumulating across c=0..hc-1!
// - NT = 2..8: 256-thread (8 SG, LPR=4, 2 SGs per stream c) -> minimal registers (no m[NT] spill!) + TG-staged lo[]!
template <int F, int NT>
kernel void fnx_gr_up_nt_t(device const uchar* w_up [[buffer(0)]],
                           device const float* lo   [[buffer(1)]],
                           device const float* xn   [[buffer(2)]],
                           device float* mixed      [[buffer(3)]],
                           constant FnxGrArgs& a    [[buffer(4)]],
                           uint3 tg   [[threadgroup_position_in_grid]],
                           ushort sg  [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    threadgroup uint notab[1];
    const uint n = a.n_embd;
    const ulong rb = ulong(a.hc_lr / uint(FnxFmt<F>::QK)) * ulong(FnxFmt<F>::BB);
    const int U = int(a.hc_lr) / UNIT;

    if (NT == 1) {
        const uint dl = uint(sg) * 4u + (uint(lane) >> 3);
        const uint li = uint(lane) & 7u;
        const uint d  = tg.x * 16u + dl;
        if (d >= n) return;
        const FnxXStrided xlo_l1{lo, a.hc_lr};
        float m = 0.0f;
        for (uint c = 0u; c < a.hc; ++c) {
            device const uchar* wp = w_up + ulong(c * n + d) * rb;
            float acc[1] = {0.0f};
            for (int u = int(li); u < U; u += 8) {
                FnxDec<F>::template dot_acc<1>(wp, u, xlo_l1, uint(u * UNIT), acc, notab);
            }
            const float v = lane_sum<8>(acc[0]);
            if (li == 0) m = fma(xn[c * n + d], 1.0f / (1.0f + exp(-v)), m);
        }
        if (li == 0) mixed[d] = m / float(a.hc);
        return;
    }

    threadgroup float gate[NT == 1 ? 1 : NT][4][16];
    threadgroup float4 los[NT == 1 ? 1 : (NT * 80)];
    const uint lr4 = a.hc_lr >> 2;
    const bool use_tg = (lr4 <= 80u);
    if (use_tg) {
        for (uint i = tid; i < uint(NT) * lr4; i += 256u) {
            const uint t = i / lr4;
            const uint j = i % lr4;
            const uint tt = min(t, a.n_tok - 1u);
            los[t * 80u + j] = *(device const float4*)(lo + tt * a.hc_lr + j * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint c = sg >> 1;
    const uint dl = 8u * (sg & 1u) + (lane >> 2);
    const uint li = lane & 3u;
    const uint d = tg.x * 16u + dl;
    device const uchar* wp = w_up + ulong(c * n + min(d, n - 1u)) * rb;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if (use_tg) {
        const FnxXTGS32<80u> xlo{los};
        for (int u = int(li); u < U; u += 4) {
            FnxDec<F>::template dot_acc<NT>(wp, u, xlo, uint(u * UNIT), acc, notab);
        }
    } else {
        const FnxXStrided xa{lo, a.hc_lr};
        for (int u = int(li); u < U; u += 4) {
            FnxDec<F>::template dot_acc<NT>(wp, u, xa, uint(u * UNIT), acc, notab);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = lane_sum<4>(acc[t]);
        if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t = tid >> 4;
    const uint j = tid & 15u;
    if (int(t) < NT && t < a.n_tok) {
        const uint dd = tg.x * 16u + j;
        if (dd < n) {
            float m = 0.0f;
            for (uint cc = 0; cc < a.hc; ++cc) m = fma(xn[(t * a.hc + cc) * n + dd], gate[t][cc][j], m);
            mixed[t * n + dd] = m / float(a.hc);
        }
    }
}

// gr_down BF16 batched (M=2..8) using ZERO-BARRIER Apple7 hardware simdgroup_half8x8 -> float8x8 MMA!
// Direct register fragment loads from BF16 weights + direct simdgroup_load from FP16 xnh (written by gr_norm).
// Zero loop barriers, 2 KB TGSRAM, SG=8 split-K (41 TGs x 8 SGs = 328 SGs -> 10+ SGs/core on M1 Max!).
template <int NT>
kernel void fnx_gr_down_mma_bf16(device const uchar* w_down   [[buffer(0)]],
                                 device const uchar* w_inject [[buffer(1)]],
                                 device const half* xnh       [[buffer(2)]],
                                 device float* lo             [[buffer(3)]],
                                 device float* inject         [[buffer(4)]],
                                 constant FnxGrArgs& a        [[buffer(5)]],
                                 uint3 tg    [[threadgroup_position_in_grid]],
                                 ushort sgi  [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = 8;
    threadgroup float part[SG][2][32];
    const uint nrows = a.hc_lr + (a.has_inj ? a.hc : 0u);
    const uint row0 = tg.x * 8u;
    if (row0 >= nrows) return;
    const uint nin = a.hc * a.n_embd;
    const uint nb = nin / 32u;
    const uint b0 = nb * uint(sgi) / uint(SG);
    const uint b1 = nb * (uint(sgi) + 1u) / uint(SG);

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    const uint row = row0 + fm;
    const bool valid = (row < nrows);
    const bool is_dn = (row < a.hc_lr);
    device const ushort* wp = valid
        ? (is_dn ? (device const ushort*)(w_down + ulong(row) * ulong(nin) * 2ul)
                 : (device const ushort*)(w_inject + ulong(row - a.hc_lr) * ulong(nin) * 2ul))
        : (device const ushort*)w_down;
    wp += fn; // fn is always even (0,2,4,6) -> 4-byte aligned uint loads of BF16 pairs!

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint b = b0; b < b1; ++b) {
        const uint k0 = b * 32u;
        const uint u0 = *(device const uint*)(wp + k0 + 0u);
        const uint u1 = *(device const uint*)(wp + k0 + 8u);
        const uint u2 = *(device const uint*)(wp + k0 + 16u);
        const uint u3 = *(device const uint*)(wp + k0 + 24u);

        simdgroup_half8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xnh + k0 + 0u,  nin, ulong2(0, 0), true);
        simdgroup_load(B1, xnh + k0 + 8u,  nin, ulong2(0, 0), true);
        simdgroup_load(B2, xnh + k0 + 16u, nin, ulong2(0, 0), true);
        simdgroup_load(B3, xnh + k0 + 24u, nin, ulong2(0, 0), true);

        simdgroup_half8x8 A0, A1, A2, A3;
        A0.thread_elements()[0] = half(as_type<float>(u0 << 16));         A0.thread_elements()[1] = half(as_type<float>(u0 & 0xffff0000u));
        A1.thread_elements()[0] = half(as_type<float>(u1 << 16));         A1.thread_elements()[1] = half(as_type<float>(u1 & 0xffff0000u));
        A2.thread_elements()[0] = half(as_type<float>(u2 << 16));         A2.thread_elements()[1] = half(as_type<float>(u2 & 0xffff0000u));
        A3.thread_elements()[0] = half(as_type<float>(u3 << 16));         A3.thread_elements()[1] = half(as_type<float>(u3 & 0xffff0000u));

        simdgroup_multiply_accumulate(C, A0, B0, C);
        simdgroup_multiply_accumulate(C, A1, B1, C);
        simdgroup_multiply_accumulate(C, A2, B2, C);
        simdgroup_multiply_accumulate(C, A3, B3, C);
    }

    part[sgi][0][lane] = C.thread_elements()[0];
    part[sgi][1][lane] = C.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0 && valid) {
        float t0 = 0.0f, t1 = 0.0f;
        for (int g = 0; g < SG; ++g) { t0 += part[g][0][lane]; t1 += part[g][1][lane]; }
        if (fn < a.n_tok) {
            if (is_dn) { const float z = t0 / float(a.hc); lo[ulong(fn) * a.hc_lr + row] = z / (1.0f + exp(-z)); }
            else       { inject[ulong(fn) * a.hc + (row - a.hc_lr)] = t0; }
        }
        if (fn + 1u < a.n_tok) {
            if (is_dn) { const float z = t1 / float(a.hc); lo[ulong(fn + 1u) * a.hc_lr + row] = z / (1.0f + exp(-z)); }
            else       { inject[ulong(fn + 1u) * a.hc + (row - a.hc_lr)] = t1; }
        }
    }
}

// gr_down Q8_0 batched (M=2..8) using ZERO-BARRIER Apple7 hardware simdgroup_half8x8 -> float8x8 MMA!
// Each loop iteration b=0..nin/32-1 aligns 1:1 to one 32-element Q8_0 block (1.88x less weight DRAM than BF16!).
// INJ_Q8=false: w_inject is BF16; INJ_Q8=true: w_inject is Q8_0 (Qwen4-35B-A3B fused hc_*_down_inject!).
template <int NT, bool INJ_Q8>
kernel void fnx_gr_down_mma_q8(device const uchar* w_down   [[buffer(0)]],
                               device const uchar* w_inject [[buffer(1)]],
                               device const half* xnh       [[buffer(2)]],
                               device float* lo             [[buffer(3)]],
                               device float* inject         [[buffer(4)]],
                               constant FnxGrArgs& a        [[buffer(5)]],
                               uint3 tg    [[threadgroup_position_in_grid]],
                               ushort sgi  [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = 8;
    threadgroup float part[SG][2][32];
    const uint nrows = a.hc_lr + (a.has_inj ? a.hc : 0u);
    const uint row0 = tg.x * 8u;
    if (row0 >= nrows) return;
    const uint nin = a.hc * a.n_embd;
    const uint nb = nin / 32u;
    const uint b0 = nb * uint(sgi) / uint(SG);
    const uint b1 = nb * (uint(sgi) + 1u) / uint(SG);

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    const uint row = row0 + fm;
    const bool valid = (row < nrows);
    const bool is_dn = (row < a.hc_lr);
    const ulong rb_dn = ulong(nb) * 34ul;
    device const uchar* q8_row = valid
        ? (is_dn ? (w_down + ulong(row) * rb_dn)
                 : (INJ_Q8 ? (w_inject + ulong(row - a.hc_lr) * rb_dn) : w_down))
        : w_down;
    device const ushort* inj_wp = (valid && !is_dn && !INJ_Q8)
        ? ((device const ushort*)(w_inject + ulong(row - a.hc_lr) * ulong(nin) * 2ul) + fn)
        : (device const ushort*)w_inject;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint b = b0; b < b1; ++b) {
        const uint k0 = b * 32u;
        simdgroup_half8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xnh + k0 + 0u,  nin, ulong2(0, 0), true);
        simdgroup_load(B1, xnh + k0 + 8u,  nin, ulong2(0, 0), true);
        simdgroup_load(B2, xnh + k0 + 16u, nin, ulong2(0, 0), true);
        simdgroup_load(B3, xnh + k0 + 24u, nin, ulong2(0, 0), true);

        simdgroup_half8x8 A0, A1, A2, A3;
        if (is_dn || INJ_Q8) {
            device const uchar* blk = q8_row + ulong(b) * 34ul;
            const half d = *(device const half*)blk;
            device const uchar* qs = blk + 2u + fn;
            const ushort p0 = *(device const ushort*)(qs + 0u);
            const ushort p1 = *(device const ushort*)(qs + 8u);
            const ushort p2 = *(device const ushort*)(qs + 16u);
            const ushort p3 = *(device const ushort*)(qs + 24u);
            A0.thread_elements()[0] = half(char(p0 & 0xFFu)) * d; A0.thread_elements()[1] = half(char(p0 >> 8)) * d;
            A1.thread_elements()[0] = half(char(p1 & 0xFFu)) * d; A1.thread_elements()[1] = half(char(p1 >> 8)) * d;
            A2.thread_elements()[0] = half(char(p2 & 0xFFu)) * d; A2.thread_elements()[1] = half(char(p2 >> 8)) * d;
            A3.thread_elements()[0] = half(char(p3 & 0xFFu)) * d; A3.thread_elements()[1] = half(char(p3 >> 8)) * d;
        } else {
            const uint u0 = *(device const uint*)(inj_wp + k0 + 0u);
            const uint u1 = *(device const uint*)(inj_wp + k0 + 8u);
            const uint u2 = *(device const uint*)(inj_wp + k0 + 16u);
            const uint u3 = *(device const uint*)(inj_wp + k0 + 24u);
            A0.thread_elements()[0] = half(as_type<float>(u0 << 16)); A0.thread_elements()[1] = half(as_type<float>(u0 & 0xffff0000u));
            A1.thread_elements()[0] = half(as_type<float>(u1 << 16)); A1.thread_elements()[1] = half(as_type<float>(u1 & 0xffff0000u));
            A2.thread_elements()[0] = half(as_type<float>(u2 << 16)); A2.thread_elements()[1] = half(as_type<float>(u2 & 0xffff0000u));
            A3.thread_elements()[0] = half(as_type<float>(u3 << 16)); A3.thread_elements()[1] = half(as_type<float>(u3 & 0xffff0000u));
        }

        simdgroup_multiply_accumulate(C, A0, B0, C);
        simdgroup_multiply_accumulate(C, A1, B1, C);
        simdgroup_multiply_accumulate(C, A2, B2, C);
        simdgroup_multiply_accumulate(C, A3, B3, C);
    }

    part[sgi][0][lane] = C.thread_elements()[0];
    part[sgi][1][lane] = C.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0 && valid) {
        float t0 = 0.0f, t1 = 0.0f;
        for (int g = 0; g < SG; ++g) { t0 += part[g][0][lane]; t1 += part[g][1][lane]; }
        if (fn < a.n_tok) {
            if (is_dn) { const float z = t0 / float(a.hc); lo[ulong(fn) * a.hc_lr + row] = z / (1.0f + exp(-z)); }
            else       { inject[ulong(fn) * a.hc + (row - a.hc_lr)] = t0; }
        }
        if (fn + 1u < a.n_tok) {
            if (is_dn) { const float z = t1 / float(a.hc); lo[ulong(fn + 1u) * a.hc_lr + row] = z / (1.0f + exp(-z)); }
            else       { inject[ulong(fn + 1u) * a.hc + (row - a.hc_lr)] = t1; }
        }
    }
}

// Coalesced Split-K 4-thread-per-block Q8_0 gr_down+inject for M=1..8 (2 rows/TG, 4 SGs = 128 thr!)
// - 130 TGs (Qwen4-35B) / 162 TGs (Flash-Next 125B) -> 520-648 SGs saturating ALL cores on M1-M5!
// - Reuses xn across 2 rows per TG (2x less L1/L2 xn traffic + 2x DRAM weight MLP!), ZERO loop barriers!
template <int NT, bool INJ_Q8>
kernel void fnx_gr_down_q8_nt_t(device const uchar* w_down   [[buffer(0)]],
                                device const uchar* w_inject [[buffer(1)]],
                                device const float* xn       [[buffer(2)]],
                                device float* lo             [[buffer(3)]],
                                device float* inject         [[buffer(4)]],
                                constant FnxGrArgs& a        [[buffer(5)]],
                                uint3 tg    [[threadgroup_position_in_grid]],
                                ushort sg   [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4][2][NT];
    const uint r0    = tg.x * 2u;
    const uint r1    = r0 + 1u;
    const uint nrows = a.hc_lr + (a.has_inj ? a.hc : 0u);
    if (r0 >= nrows) return;
    const bool r1_ok = (r1 < nrows);
    const bool r0_dn = (r0 < a.hc_lr);
    const bool r1_dn = (r1 < a.hc_lr);

    const uint nin = a.hc * a.n_embd;
    const uint nb  = nin >> 5;
    const uint ix  = uint(lane) >> 2; // 0..7 -> 8 consecutive 32-elem blocks per SG
    const uint il  = uint(lane) & 3u; // 0..3 -> 8 consecutive elements inside block
    const ulong rb_q8 = ulong(nb) * 34ul;

    device const uchar* rp0 = r0_dn
        ? (w_down + ulong(r0) * rb_q8)
        : (INJ_Q8 ? (w_inject + ulong(r0 - a.hc_lr) * rb_q8)
                  : (w_inject + ulong(r0 - a.hc_lr) * ulong(nin) * 2ul));
    device const uchar* rp1 = r1_ok
        ? (r1_dn ? (w_down + ulong(r1) * rb_q8)
                 : (INJ_Q8 ? (w_inject + ulong(r1 - a.hc_lr) * rb_q8)
                           : (w_inject + ulong(r1 - a.hc_lr) * ulong(nin) * 2ul)))
        : rp0;

    float s0[NT], s1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { s0[t] = 0.0f; s1[t] = 0.0f; }

    for (uint ib = uint(sg) * 8u + ix; ib < nb; ib += 32u) {
        const uint k = ib * 32u + il * 8u;
        const ulong q8_off = ulong(ib) * 34ul;
        float d0, d1 = 0.0f;
        float4 q0a, q1a, q0b = float4(0.0f), q1b = float4(0.0f);
        if (r0_dn || INJ_Q8) {
            device const uchar* blk = rp0 + q8_off;
            d0 = rd_f16(blk);
            const ushort4 v = ushort4(*(device const packed_ushort4*)(blk + 2u + il * 8u));
            q0a = float4(as_type<char4>(uint(v.x) | (uint(v.y) << 16)));
            q1a = float4(as_type<char4>(uint(v.z) | (uint(v.w) << 16)));
        } else {
            device const ushort* bp = (device const ushort*)rp0 + k;
            d0 = 1.0f;
            q0a = as_type<float4>(uint4(ushort4(*(device const packed_ushort4*)(bp))) << 16);
            q1a = as_type<float4>(uint4(ushort4(*(device const packed_ushort4*)(bp + 4u))) << 16);
        }
        if (r1_ok) {
            if (r1_dn || INJ_Q8) {
                device const uchar* blk = rp1 + q8_off;
                d1 = rd_f16(blk);
                const ushort4 v = ushort4(*(device const packed_ushort4*)(blk + 2u + il * 8u));
                q0b = float4(as_type<char4>(uint(v.x) | (uint(v.y) << 16)));
                q1b = float4(as_type<char4>(uint(v.z) | (uint(v.w) << 16)));
            } else {
                device const ushort* bp = (device const ushort*)rp1 + k;
                d1 = 1.0f;
                q0b = as_type<float4>(uint4(ushort4(*(device const packed_ushort4*)(bp))) << 16);
                q1b = as_type<float4>(uint4(ushort4(*(device const packed_ushort4*)(bp + 4u))) << 16);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint tt = min(uint(t), a.n_tok - 1u);
            device const float* xp = xn + ulong(tt) * nin + k;
            const float4 yl0 = *(device const float4*)(xp);
            const float4 yl1 = *(device const float4*)(xp + 4u);
            s0[t] = fma(d0, dot(q0a, yl0) + dot(q1a, yl1), s0[t]);
            if (r1_ok) s1[t] = fma(d1, dot(q0b, yl0) + dot(q1b, yl1), s1[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v0 = simd_sum(s0[t]);
        const float v1 = simd_sum(s1[t]);
        if (lane == 0) { part[sg][0][t] = v0; part[sg][1][t] = v1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && int(lane) < NT && uint(lane) < a.n_tok) {
        const float v0 = (part[0][0][lane] + part[1][0][lane]) + (part[2][0][lane] + part[3][0][lane]);
        if (r0_dn) { const float z = v0 / float(a.hc); lo[ulong(lane) * a.hc_lr + r0] = z / (1.0f + exp(-z)); }
        else       { inject[ulong(lane) * a.hc + (r0 - a.hc_lr)] = v0; }
        if (r1_ok) {
            const float v1 = (part[0][1][lane] + part[1][1][lane]) + (part[2][1][lane] + part[3][1][lane]);
            if (r1_dn) { const float z = v1 / float(a.hc); lo[ulong(lane) * a.hc_lr + r1] = z / (1.0f + exp(-z)); }
            else       { inject[ulong(lane) * a.hc + (r1 - a.hc_lr)] = v1; }
        }
    }
}

// Coalesced 4-thread-per-block Q8_0 gr_up + stream mix for M=1..8 (ZERO barriers, ZERO TGSRAM!)
// Issues parallel multi-row/multi-stream DRAM loads before simd_sum for peak MLP and zero register spill!
// - NT=1:    NR=4 (16 d/TG, 128 thr -> 128 TGs x 4 SGs = 512 SGs)
// - NT=2:    NR=2 ( 8 d/TG, 128 thr -> 256 TGs x 4 SGs = 1024 SGs)
// - NT=3..8: NR=1 ( 4 d/TG, 128 thr -> 512 TGs x 4 SGs = 2048 SGs, 2-stream parallel MLP, zero spill!)
template <int NT>
kernel void fnx_gr_up_q8_nt_t(device const uchar* w_up [[buffer(0)]],
                              device const float* lo   [[buffer(1)]],
                              device const float* xn   [[buffer(2)]],
                              device float* mixed      [[buffer(3)]],
                              constant FnxGrArgs& a    [[buffer(4)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NR = (NT == 1) ? 4 : ((NT == 2) ? 2 : 1);
    const uint n  = a.n_embd;
    const uint d0 = (tg.x * 4u + uint(sg)) * uint(NR);
    if (d0 >= n) return;
    const uint nb = a.hc_lr >> 5;
    const ulong rb = ulong(nb) * 34ul;
    const uint ix = uint(lane) >> 2;
    const uint il = uint(lane) & 3u;

    if (NT == 1 && nb == 8u) {
        const uint k = ix * 32u + il * 8u;
        const float4 yl0 = *(device const float4*)(lo + k);
        const float4 yl1 = *(device const float4*)(lo + k + 4u);
        const ulong blk_off = ulong(ix) * 34ul;
        const uint d1 = min(d0 + 1u, n - 1u);
        const uint d2 = min(d0 + 2u, n - 1u);
        const uint d3 = min(d0 + 3u, n - 1u);
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        for (uint c = 0u; c < a.hc; ++c) {
            const ulong cbase = ulong(c * n) * rb + blk_off;
            // Issue all 4 contiguous rows BEFORE simd_sum for 4x DRAM MLP!
            const float s0 = fnx_q8_dot8(w_up + cbase + ulong(d0) * rb, il, yl0, yl1);
            const float s1 = fnx_q8_dot8(w_up + cbase + ulong(d1) * rb, il, yl0, yl1);
            const float s2 = fnx_q8_dot8(w_up + cbase + ulong(d2) * rb, il, yl0, yl1);
            const float s3 = fnx_q8_dot8(w_up + cbase + ulong(d3) * rb, il, yl0, yl1);
            const float v0 = simd_sum(s0);
            const float v1 = simd_sum(s1);
            const float v2 = simd_sum(s2);
            const float v3 = simd_sum(s3);
            if (lane == 0) {
                const uint xoff = c * n;
                m0 = fma(xn[xoff + d0], 1.0f / (1.0f + exp(-v0)), m0);
                m1 = fma(xn[xoff + d1], 1.0f / (1.0f + exp(-v1)), m1);
                m2 = fma(xn[xoff + d2], 1.0f / (1.0f + exp(-v2)), m2);
                m3 = fma(xn[xoff + d3], 1.0f / (1.0f + exp(-v3)), m3);
            }
        }
        if (lane == 0) {
            const float inv_hc = 1.0f / float(a.hc);
            mixed[d0] = m0 * inv_hc;
            if (d0 + 1u < n) mixed[d0 + 1u] = m1 * inv_hc;
            if (d0 + 2u < n) mixed[d0 + 2u] = m2 * inv_hc;
            if (d0 + 3u < n) mixed[d0 + 3u] = m3 * inv_hc;
        }
        return;
    }

    if (NT == 2 && nb == 8u) {
        const uint k = ix * 32u + il * 8u;
        const float4 y0a = *(device const float4*)(lo + k);
        const float4 y0b = *(device const float4*)(lo + k + 4u);
        const uint t1 = min(1u, a.n_tok - 1u);
        const float4 y1a = *(device const float4*)(lo + ulong(t1) * a.hc_lr + k);
        const float4 y1b = *(device const float4*)(lo + ulong(t1) * a.hc_lr + k + 4u);
        const ulong blk_off = ulong(ix) * 34ul;
        const uint d1 = min(d0 + 1u, n - 1u);
        float m00 = 0.0f, m01 = 0.0f, m10 = 0.0f, m11 = 0.0f;
        for (uint c = 0u; c < a.hc; ++c) {
            device const uchar* b0 = w_up + ulong(c * n + d0) * rb + blk_off;
            device const uchar* b1 = w_up + ulong(c * n + d1) * rb + blk_off;
            const float sc0 = rd_f16(b0), sc1 = rd_f16(b1);
            const ushort4 v0 = ushort4(*(device const packed_ushort4*)(b0 + 2u + il * 8u));
            const ushort4 v1 = ushort4(*(device const packed_ushort4*)(b1 + 2u + il * 8u));
            const float4 q0a = float4(as_type<char4>(uint(v0.x) | (uint(v0.y) << 16)));
            const float4 q0b = float4(as_type<char4>(uint(v0.z) | (uint(v0.w) << 16)));
            const float4 q1a = float4(as_type<char4>(uint(v1.x) | (uint(v1.y) << 16)));
            const float4 q1b = float4(as_type<char4>(uint(v1.z) | (uint(v1.w) << 16)));
            const float g00 = simd_sum(sc0 * (dot(q0a, y0a) + dot(q0b, y0b)));
            const float g01 = simd_sum(sc0 * (dot(q0a, y1a) + dot(q0b, y1b)));
            const float g10 = simd_sum(sc1 * (dot(q1a, y0a) + dot(q1b, y0b)));
            const float g11 = simd_sum(sc1 * (dot(q1a, y1a) + dot(q1b, y1b)));
            if (lane == 0) {
                m00 = fma(xn[ulong(c) * n + d0], 1.0f / (1.0f + exp(-g00)), m00);
                m10 = fma(xn[ulong(c) * n + d1], 1.0f / (1.0f + exp(-g10)), m10);
                if (a.n_tok > 1u) {
                    m01 = fma(xn[ulong(a.hc + c) * n + d0], 1.0f / (1.0f + exp(-g01)), m01);
                    m11 = fma(xn[ulong(a.hc + c) * n + d1], 1.0f / (1.0f + exp(-g11)), m11);
                }
            }
        }
        if (lane == 0) {
            const float inv_hc = 1.0f / float(a.hc);
            mixed[d0] = m00 * inv_hc;
            if (d0 + 1u < n) mixed[d0 + 1u] = m10 * inv_hc;
            if (a.n_tok > 1u) {
                mixed[n + d0] = m01 * inv_hc;
                if (d0 + 1u < n) mixed[n + d0 + 1u] = m11 * inv_hc;
            }
        }
        return;
    }

    // General path (NT=3..8 or nb != 8): NR=1 (or NR for NT<=2/nb!=8), stream pairs (c, c+1) in parallel!
    float m[NR][NT];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) m[r][t] = 0.0f;
    }

    if (NR == 1 && a.hc == 4u && nb == 8u) {
        // Unrolled 2x2 stream pair path for Qwen4-35B-A3B M=3..8: loads lo[] from L1 ONCE per 2 streams, ZERO spill!
        const uint k = ix * 32u + il * 8u;
        const ulong blk_off = ulong(ix) * 34ul;
        #pragma unroll
        for (uint cp = 0u; cp < 4u; cp += 2u) {
            device const uchar* b0 = w_up + ulong(cp * n + d0) * rb + blk_off;
            device const uchar* b1 = w_up + ulong((cp + 1u) * n + d0) * rb + blk_off;
            const float sc0 = rd_f16(b0), sc1 = rd_f16(b1);
            const ushort4 v0 = ushort4(*(device const packed_ushort4*)(b0 + 2u + il * 8u));
            const ushort4 v1 = ushort4(*(device const packed_ushort4*)(b1 + 2u + il * 8u));
            const float4 q0a = float4(as_type<char4>(uint(v0.x) | (uint(v0.y) << 16)));
            const float4 q0b = float4(as_type<char4>(uint(v0.z) | (uint(v0.w) << 16)));
            const float4 q1a = float4(as_type<char4>(uint(v1.x) | (uint(v1.y) << 16)));
            const float4 q1b = float4(as_type<char4>(uint(v1.z) | (uint(v1.w) << 16)));
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint tt = min(uint(t), a.n_tok - 1u);
                device const float* lp = lo + ulong(tt) * a.hc_lr + k;
                const float4 yl0 = *(device const float4*)(lp);
                const float4 yl1 = *(device const float4*)(lp + 4u);
                const float g0 = simd_sum(sc0 * (dot(q0a, yl0) + dot(q0b, yl1)));
                const float g1 = simd_sum(sc1 * (dot(q1a, yl0) + dot(q1b, yl1)));
                if (lane == 0 && uint(t) < a.n_tok) {
                    m[0][t] = fma(xn[(ulong(t) * 4u + cp) * n + d0],      1.0f / (1.0f + exp(-g0)), m[0][t]);
                    m[0][t] = fma(xn[(ulong(t) * 4u + cp + 1u) * n + d0], 1.0f / (1.0f + exp(-g1)), m[0][t]);
                }
            }
        }
    } else {
        for (uint c = 0u; c < a.hc; ++c) {
            float s[NR][NT];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) s[r][t] = 0.0f;
            }
            for (uint ib = ix; ib < nb; ib += 8u) {
                const uint k = ib * 32u + il * 8u;
                const ulong blk_off = ulong(ib) * 34ul;
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const uint d = min(d0 + uint(r), n - 1u);
                    device const uchar* blk = w_up + ulong(c * n + d) * rb + blk_off;
                    const float sc = rd_f16(blk);
                    const ushort4 v = ushort4(*(device const packed_ushort4*)(blk + 2u + il * 8u));
                    const float4 q0 = float4(as_type<char4>(uint(v.x) | (uint(v.y) << 16)));
                    const float4 q1 = float4(as_type<char4>(uint(v.z) | (uint(v.w) << 16)));
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint tt = min(uint(t), a.n_tok - 1u);
                        device const float* lp = lo + ulong(tt) * a.hc_lr + k;
                        const float4 yl0 = *(device const float4*)(lp);
                        const float4 yl1 = *(device const float4*)(lp + 4u);
                        s[r][t] = fma(sc, dot(q0, yl0) + dot(q1, yl1), s[r][t]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                const uint d = min(d0 + uint(r), n - 1u);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float gv = simd_sum(s[r][t]);
                    if (lane == 0 && uint(t) < a.n_tok) {
                        m[r][t] = fma(xn[(ulong(t) * a.hc + c) * n + d], 1.0f / (1.0f + exp(-gv)), m[r][t]);
                    }
                }
            }
        }
    }

    if (lane == 0) {
        const float inv_hc = 1.0f / float(a.hc);
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint d = d0 + uint(r);
            if (d < n) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (uint(t) < a.n_tok) mixed[ulong(t) * n + d] = m[r][t] * inv_hc;
                }
            }
        }
    }
}

template [[host_name("fnx_gr_down1_bf16")]] kernel decltype(fnx_gr_down1_t<FNX_BF16, FNX_BF16>)        fnx_gr_down1_t<FNX_BF16, FNX_BF16>;
template [[host_name("fnx_gr_down4_bf16")]] kernel decltype(fnx_gr_down_mma_bf16<4>)                   fnx_gr_down_mma_bf16<4>;
template [[host_name("fnx_gr_down8_bf16")]] kernel decltype(fnx_gr_down_mma_bf16<8>)                   fnx_gr_down_mma_bf16<8>;

#define FNX_GR_Q8_INST(NT) \
    template [[host_name("fnx_gr_down" #NT "_q8")]]   kernel decltype(fnx_gr_down_q8_nt_t<NT, false>) fnx_gr_down_q8_nt_t<NT, false>; \
    template [[host_name("fnx_gr_down" #NT "_q8q8")]] kernel decltype(fnx_gr_down_q8_nt_t<NT, true>)  fnx_gr_down_q8_nt_t<NT, true>; \
    template [[host_name("fnx_gr_up" #NT "_bf16")]]   kernel decltype(fnx_gr_up_nt_t<FNX_BF16, NT>)   fnx_gr_up_nt_t<FNX_BF16, NT>; \
    template [[host_name("fnx_gr_up" #NT "_q8")]]     kernel decltype(fnx_gr_up_q8_nt_t<NT>)          fnx_gr_up_q8_nt_t<NT>;
FNX_GR_Q8_INST(1)
FNX_GR_Q8_INST(2)
FNX_GR_Q8_INST(3)
FNX_GR_Q8_INST(4)
FNX_GR_Q8_INST(5)
FNX_GR_Q8_INST(6)
FNX_GR_Q8_INST(7)
FNX_GR_Q8_INST(8)

// =================================================================================================
// Unified Streaming Quantized GEMV (Apple7 M1 Max Tuned: separate M=1 vs TG-staged M=2..4 & M=5..8!)
// - fnx_gemv_<T>:  M=1 dedicated (LPR=32, NR=2, SG=4 -> 8 rows/TG, 128 threads, ZERO spill, 200-300 GB/s!)
// - fnx_gemv1_<T>: M=1 skinny    (LPR=32, NR=1, SG=4 -> 4 rows/TG, 128 threads, max K-parallelism!)
// - fnx_gemv4_<T>: M=2..4 batched (TG-staged 256-elem xs[4][64], SG=8 -> 32 rows/TG [UNIT=32] or 16 [UNIT=16])
// - fnx_gemv8_<T>: M=5..8 batched (TG-staged 256-elem xs[8][64], SG=8 -> 32 rows/TG [UNIT=32] or 16 [UNIT=16])
// Staging x once per 256-elem superblock cuts L2 x-traffic by 16x-32x (lm_head M=7: 53.5ms -> ~2.5ms!)
// =================================================================================================
struct FnxGemvArgs {
    uint n_in;
    uint n_out;
    uint row_bytes;
    uint x_stride;
    uint y_stride;
    uint n_tok;
    uint hc;
    float eps;
};

// Dedicated M=1 kernel:
//   NR==2 (general): SG=8 (256 th), LPR=256/UNIT (8 for UNIT=32 -> 32 rows/TG, 16 for UNIT=16 -> 16 rows/TG)
//                    Cuts TGSRAM table-copy overhead 2-4x on IQ4_XS/IQ4_NL/IQ3_S and maximizes L1 x-reuse!
//   NR==1 (skinny):  SG=4 (128 th), LPR=32 -> 4 rows/TG (max K-parallelism for tiny row counts like 1, 48, 128)
template <int F, int NR>
kernel void fnx_gemv_m1_t(device const uchar* W        [[buffer(0)]],
                          device const float* x        [[buffer(1)]],
                          device float* y              [[buffer(2)]],
                          constant FnxGemvArgs& a      [[buffer(3)]],
                          uint3 tg    [[threadgroup_position_in_grid]],
                          ushort sg   [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr int SG   = (NR == 2) ? 8 : 4;
    if (F == FNX_Q8_0) {
        // Coalesced 4-thread-per-block Q8_0 M=1 GEMV (reuses yl0/yl1 in registers across 4 rows/SG [NR==2] or 1 row/SG [NR==1]!)
        const uint nb = a.n_in >> 5;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        if (NR == 2) {
            const uint row0 = (tg.x * 8u + uint(sg)) * 4u;
            if (row0 >= a.n_out) return;
            device const uchar* rp0 = W + ulong(row0) * ulong(a.row_bytes);
            device const uchar* rp1 = W + ulong(min(row0 + 1u, a.n_out - 1u)) * ulong(a.row_bytes);
            device const uchar* rp2 = W + ulong(min(row0 + 2u, a.n_out - 1u)) * ulong(a.row_bytes);
            device const uchar* rp3 = W + ulong(min(row0 + 3u, a.n_out - 1u)) * ulong(a.row_bytes);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint ib = ix; ib < nb; ib += 8u) {
                const uint k = ib * 32u + il * 8u;
                const float4 yl0 = *(device const float4*)(x + k);
                const float4 yl1 = *(device const float4*)(x + k + 4u);
                const ulong off = ulong(ib) * 34ul;
                s0 += fnx_q8_dot8(rp0 + off, il, yl0, yl1);
                s1 += fnx_q8_dot8(rp1 + off, il, yl0, yl1);
                s2 += fnx_q8_dot8(rp2 + off, il, yl0, yl1);
                s3 += fnx_q8_dot8(rp3 + off, il, yl0, yl1);
            }
            const float v0 = simd_sum(s0), v1 = simd_sum(s1), v2 = simd_sum(s2), v3 = simd_sum(s3);
            if (lane == 0) {
                y[row0] = v0;
                if (row0 + 1u < a.n_out) y[row0 + 1u] = v1;
                if (row0 + 2u < a.n_out) y[row0 + 2u] = v2;
                if (row0 + 3u < a.n_out) y[row0 + 3u] = v3;
            }
        } else {
            const uint row = tg.x * 4u + uint(sg);
            if (row >= a.n_out) return;
            device const uchar* rp = W + ulong(row) * ulong(a.row_bytes);
            float s0 = 0.0f;
            for (uint ib = ix; ib < nb; ib += 8u) {
                const uint k = ib * 32u + il * 8u;
                const float4 yl0 = *(device const float4*)(x + k);
                const float4 yl1 = *(device const float4*)(x + k + 4u);
                s0 += fnx_q8_dot8(rp + ulong(ib) * 34ul, il, yl0, yl1);
            }
            const float v0 = simd_sum(s0);
            if (lane == 0) y[row] = v0;
        }
        return;
    }
    if (F == FNX_Q6_K && NR == 2) {
        // Coalesced 16-lane/SB sequential 4-quarter Q6_K M=1 GEMV (4 rows/SG x 8 SGs = 32 rows/TG, maxTh=1024!)
        const uint half_sg = uint(lane) >> 4;
        const uint l16 = uint(lane) & 15u;
        const uint ip  = l16 >> 3;
        const uint l0  = (l16 & 7u) * 4u;
        const uint is  = ip * 8u + ((l16 >> 2) & 1u);
        const uint row0 = ((tg.x * 8u + uint(sg)) * 2u + half_sg) * 2u;
        if (row0 >= a.n_out) return;
        const uint row1 = min(row0 + 1u, a.n_out - 1u);
        const uint n_sb = a.n_in >> 8;
        device const uchar* rp0 = W + ulong(row0) * ulong(a.row_bytes);
        device const uchar* rp1 = W + ulong(row1) * ulong(a.row_bytes);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint sb = 0u; sb < n_sb; ++sb) {
            device const float* xp = x + sb * 256u + 128u * ip + l0;
            const float4 x0 = *(device const float4*)(xp);
            const float4 x1 = *(device const float4*)(xp + 32u);
            const float4 x2 = *(device const float4*)(xp + 64u);
            const float4 x3 = *(device const float4*)(xp + 96u);
            const ulong boff = ulong(sb) * 210ul;
            {
                device const uchar* blk = rp0 + boff;
                const uchar4 q1 = uchar4(*(device const packed_uchar4*)(blk + 64u * ip + l0));
                const uchar4 q2 = uchar4(*(device const packed_uchar4*)(blk + 64u * ip + l0 + 32u));
                const uchar4 qh = uchar4(*(device const packed_uchar4*)(blk + 128u + 32u * ip + l0));
                device const char* sc = (device const char*)(blk + 192u + is);
                const float d = rd_f16(blk + 208u);
                acc0 = fma(d * float(sc[0]), dot(float4((q1 & uchar4(0x0Fu)) | ((qh & uchar4(0x03u)) << 4)) - 32.0f, x0), acc0);
                acc0 = fma(d * float(sc[2]), dot(float4((q2 & uchar4(0x0Fu)) | ((qh & uchar4(0x0Cu)) << 2)) - 32.0f, x1), acc0);
                acc0 = fma(d * float(sc[4]), dot(float4((q1 >> 4)            |  (qh & uchar4(0x30u))      ) - 32.0f, x2), acc0);
                acc0 = fma(d * float(sc[6]), dot(float4((q2 >> 4)            | ((qh & uchar4(0xC0u)) >> 2)) - 32.0f, x3), acc0);
            }
            {
                device const uchar* blk = rp1 + boff;
                const uchar4 q1 = uchar4(*(device const packed_uchar4*)(blk + 64u * ip + l0));
                const uchar4 q2 = uchar4(*(device const packed_uchar4*)(blk + 64u * ip + l0 + 32u));
                const uchar4 qh = uchar4(*(device const packed_uchar4*)(blk + 128u + 32u * ip + l0));
                device const char* sc = (device const char*)(blk + 192u + is);
                const float d = rd_f16(blk + 208u);
                acc1 = fma(d * float(sc[0]), dot(float4((q1 & uchar4(0x0Fu)) | ((qh & uchar4(0x03u)) << 4)) - 32.0f, x0), acc1);
                acc1 = fma(d * float(sc[2]), dot(float4((q2 & uchar4(0x0Fu)) | ((qh & uchar4(0x0Cu)) << 2)) - 32.0f, x1), acc1);
                acc1 = fma(d * float(sc[4]), dot(float4((q1 >> 4)            |  (qh & uchar4(0x30u))      ) - 32.0f, x2), acc1);
                acc1 = fma(d * float(sc[6]), dot(float4((q2 >> 4)            | ((qh & uchar4(0xC0u)) >> 2)) - 32.0f, x3), acc1);
            }
        }
        const float v0 = lane_sum<16>(acc0);
        const float v1 = lane_sum<16>(acc1);
        if (l16 == 0u) {
            y[row0] = v0;
            if (row0 + 1u < a.n_out) y[row0 + 1u] = v1;
        }
        return;
    }
    if (F == FNX_F32) {
        // Coalesced float4 F32 M=1 GEMV (4 rows/TG [NR==1] or 16 rows/TG [NR==2], 32-lane contiguous 512B bursts!)
        const uint n4 = a.n_in >> 2;
        device const float4* x4 = (device const float4*)x;
        if (NR == 1) {
            const uint row = tg.x * 4u + uint(sg);
            if (row >= a.n_out) return;
            device const float4* r4 = (device const float4*)(W + ulong(row) * ulong(a.row_bytes));
            float s0 = 0.0f;
            for (uint k4 = uint(lane); k4 < n4; k4 += 32u) s0 += dot(r4[k4], x4[k4]);
            const float v0 = simd_sum(s0);
            if (lane == 0) y[row] = v0;
        } else {
            const uint row0 = (tg.x * 8u + uint(sg)) * 2u;
            if (row0 >= a.n_out) return;
            device const float4* r0 = (device const float4*)(W + ulong(row0) * ulong(a.row_bytes));
            device const float4* r1 = (device const float4*)(W + ulong(min(row0 + 1u, a.n_out - 1u)) * ulong(a.row_bytes));
            float s0 = 0.0f, s1 = 0.0f;
            for (uint k4 = uint(lane); k4 < n4; k4 += 32u) {
                const float4 xv = x4[k4];
                s0 += dot(r0[k4], xv);
                s1 += dot(r1[k4], xv);
            }
            const float v0 = simd_sum(s0), v1 = simd_sum(s1);
            if (lane == 0) {
                y[row0] = v0;
                if (row0 + 1u < a.n_out) y[row0 + 1u] = v1;
            }
        }
        return;
    }
    constexpr int LPR  = (NR == 2) ? (256 / UNIT) : 32;
    constexpr int RG   = 32 / LPR;
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint row = (tg.x * uint(SG) + uint(sg)) * uint(RG) + (uint(lane) / uint(LPR));
    const uint li  = uint(lane) % uint(LPR);
    const int U = int(a.n_in) / UNIT;
    const FnxXStrided xa{x, a.x_stride};
    float acc[1] = {0.0f};
    device const uchar* rp = W + ulong(min(row, a.n_out - 1u)) * ulong(a.row_bytes);
    for (int u = int(li); u < U; u += LPR) {
        FnxDec<F>::template dot_acc<1>(rp, u, xa, uint(u * UNIT), acc, tab);
    }
    const float v = lane_sum<LPR>(acc[0]);
    if (li == 0 && row < a.n_out) y[row] = v;
}

// Batched TG-staged GEMV for M=2..4 (NT=4) and M=5..8 (NT=8):
// Keeps xs TGSRAM capped at 4 KB for max occupancy on Apple7 (TILE=512 for NT=4 -> halves barriers; TILE=256 for NT=8).
template <int F, int NT>
kernel void fnx_gemv_batched_t(device const uchar* W        [[buffer(0)]],
                               device const float* x        [[buffer(1)]],
                               device float* y              [[buffer(2)]],
                               constant FnxGemvArgs& a      [[buffer(3)]],
                               uint3 tg    [[threadgroup_position_in_grid]],
                               ushort sg   [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int SG = 8;
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr bool Q8_L1 = (F == FNX_Q8_0 && NT == 2);
    constexpr bool Q8_TG = (F == FNX_Q8_0 && NT >= 3);
    constexpr bool Q6_TG = (F == FNX_Q6_K);
    constexpr bool F32_L1 = (F == FNX_F32);
    if (F32_L1) {
        // Zero-barrier, zero-TGSRAM coalesced float4 F32 batched GEMV (2 rows/SG x 8 SGs = 16 rows/TG, ~350 GB/s!)
        const uint row0 = (tg.x * 8u + uint(sg)) * 2u;
        if (row0 >= a.n_out) return;
        const uint n4 = a.n_in >> 2;
        device const float4* r0 = (device const float4*)(W + ulong(row0) * ulong(a.row_bytes));
        device const float4* r1 = (device const float4*)(W + ulong(min(row0 + 1u, a.n_out - 1u)) * ulong(a.row_bytes));
        float s0[NT], s1[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { s0[t] = 0.0f; s1[t] = 0.0f; }
        for (uint k4 = uint(lane); k4 < n4; k4 += 32u) {
            const float4 w0 = r0[k4];
            const float4 w1 = r1[k4];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint tt = min(uint(t), a.n_tok - 1u);
                const float4 xv = *(device const float4*)(x + tt * a.x_stride + k4 * 4u);
                s0[t] += dot(w0, xv);
                s1[t] += dot(w1, xv);
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v0 = simd_sum(s0[t]);
            const float v1 = simd_sum(s1[t]);
            if (lane == 0 && uint(t) < a.n_tok) {
                y[uint(t) * a.y_stride + row0] = v0;
                if (row0 + 1u < a.n_out) y[uint(t) * a.y_stride + row0 + 1u] = v1;
            }
        }
        return;
    }
    if (Q8_L1) {
        // Zero-barrier, zero-TGSRAM coalesced 4-thread/block Q8_0 batched GEMV for M=2 (maxTh=1024, 341 GB/s!)
        // Reads Q8_0 weights ONCE and loads x[t] from L1 without holding yl0[NT]/yl1[NT] arrays in registers.
        const uint row0 = (tg.x * 8u + uint(sg)) * 4u;
        if (row0 >= a.n_out) return;
        const uint nb = a.n_in >> 5;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        device const uchar* rp[4] = {
            W + ulong(row0) * ulong(a.row_bytes),
            W + ulong(min(row0 + 1u, a.n_out - 1u)) * ulong(a.row_bytes),
            W + ulong(min(row0 + 2u, a.n_out - 1u)) * ulong(a.row_bytes),
            W + ulong(min(row0 + 3u, a.n_out - 1u)) * ulong(a.row_bytes)
        };
        float s[4][NT];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) s[r][t] = 0.0f;
        }
        for (uint ib = ix; ib < nb; ib += 8u) {
            const uint k = ib * 32u + il * 8u;
            const ulong off = ulong(ib) * 34ul;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                device const uchar* blk = rp[r] + off;
                const float d = rd_f16(blk);
                const ushort4 v = ushort4(*(device const packed_ushort4*)(blk + 2u + il * 8u));
                const float4 q0 = float4(as_type<char4>(uint(v.x) | (uint(v.y) << 16)));
                const float4 q1 = float4(as_type<char4>(uint(v.z) | (uint(v.w) << 16)));
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint tt = min(uint(t), a.n_tok - 1u);
                    device const float* xp = x + tt * a.x_stride + k;
                    const float4 y0 = *(device const float4*)(xp);
                    const float4 y1 = *(device const float4*)(xp + 4u);
                    s[r][t] = fma(d, dot(q0, y0) + dot(q1, y1), s[r][t]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float v = simd_sum(s[r][t]);
                if (lane == 0 && uint(t) < a.n_tok && row0 + uint(r) < a.n_out) {
                    y[uint(t) * a.y_stride + row0 + uint(r)] = v;
                }
            }
        }
        return;
    }
    constexpr uint H4_TILE = (Q8_TG || Q6_TG) ? 64u : 128u;
    constexpr uint H4_SHIFT = (Q8_TG || Q6_TG) ? 6u : 7u;
    constexpr uint H4_MASK = H4_TILE - 1u;
    threadgroup half4 xs[(Q8_L1 || F32_L1) ? 1u : (uint(NT) * H4_TILE)];
    if (Q8_TG) {
        // Coalesced 4-thread/block Q8_0 with 1.5-4 KB TG-staged half4 xs[NT][64] (32 rows/TG, ~300 GB/s at M=3..4!)
        const uint row0 = (tg.x * 8u + uint(sg)) * 4u;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        const uint n_f4 = a.n_in >> 2;
        device const uchar* rp[4] = {
            W + ulong(min(row0,      a.n_out - 1u)) * ulong(a.row_bytes),
            W + ulong(min(row0 + 1u, a.n_out - 1u)) * ulong(a.row_bytes),
            W + ulong(min(row0 + 2u, a.n_out - 1u)) * ulong(a.row_bytes),
            W + ulong(min(row0 + 3u, a.n_out - 1u)) * ulong(a.row_bytes)
        };
        float s[4][NT];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) s[r][t] = 0.0f;
        }
        for (uint k0 = 0u; k0 < a.n_in; k0 += 256u) {
            if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < uint(NT) * 64u; i += 256u) {
                const uint c = i >> 6;
                const uint j = i & 63u;
                const uint cc = min(c, a.n_tok - 1u);
                const uint kf4 = (k0 >> 2) + j;
                xs[i] = (kf4 < n_f4)
                    ? half4(clamp(*(device const float4*)(x + cc * a.x_stride + kf4 * 4u), -65500.0f, 65500.0f))
                    : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k0 + ix * 32u < a.n_in) {
                const ulong off = ulong((k0 >> 5) + ix) * 34ul;
                const uint xj = ix * 8u + il * 2u;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    device const uchar* blk = rp[r] + off;
                    const float d = rd_f16(blk);
                    const ushort4 v = ushort4(*(device const packed_ushort4*)(blk + 2u + il * 8u));
                    const uint w0 = uint(v.x) | (uint(v.y) << 16);
                    const uint w1 = uint(v.z) | (uint(v.w) << 16);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const uint base = uint(t) * 64u + xj;
                        s[r][t] = fma(d, dot(float4(as_type<char4>(w0)), float4(xs[base])) +
                                         dot(float4(as_type<char4>(w1)), float4(xs[base + 1u])), s[r][t]);
                    }
                }
            }
        }
        if (row0 >= a.n_out) return;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float v = simd_sum(s[r][t]);
                if (lane == 0 && uint(t) < a.n_tok && row0 + uint(r) < a.n_out) {
                    y[uint(t) * a.y_stride + row0 + uint(r)] = v;
                }
            }
        }
        return;
    }
    if (Q6_TG) {
        // Coalesced 16-lane/SB Q6_K with 1-4 KB TG-staged half4 xs[NT][64] (4 rows/SG x 8 SGs = 32 rows/TG!)
        const uint half_sg = uint(lane) >> 4;
        const uint l16 = uint(lane) & 15u;
        const uint ip  = l16 >> 3;
        const uint l0  = (l16 & 7u) * 4u;
        const uint is  = ip * 8u + ((l16 >> 2) & 1u);
        const uint row0 = ((tg.x * 8u + uint(sg)) * 2u + half_sg) * 2u;
        const uint n_sb = a.n_in >> 8;
        const uint xj = ip * 32u + (l16 & 7u);
        float acc[2][NT];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
        }
        for (uint sb = 0u; sb < n_sb; ++sb) {
            if (sb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < uint(NT) * 64u; i += 256u) {
                const uint c = i >> 6;
                const uint j = i & 63u;
                const uint cc = min(c, a.n_tok - 1u);
                xs[i] = half4(clamp(*(device const float4*)(x + cc * a.x_stride + sb * 256u + j * 4u), -65500.0f, 65500.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong boff = ulong(sb) * 210ul;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                device const uchar* blk = W + ulong(min(row0 + uint(r), a.n_out - 1u)) * ulong(a.row_bytes) + boff;
                const uchar4 q1 = uchar4(*(device const packed_uchar4*)(blk + 64u * ip + l0));
                const uchar4 q2 = uchar4(*(device const packed_uchar4*)(blk + 64u * ip + l0 + 32u));
                const uchar4 qh = uchar4(*(device const packed_uchar4*)(blk + 128u + 32u * ip + l0));
                device const char* sc = (device const char*)(blk + 192u + is);
                const float d = rd_f16(blk + 208u);
                {
                    const float4 w = float4((q1 & uchar4(0x0Fu)) | ((qh & uchar4(0x03u)) << 4)) - 32.0f;
                    const float ds = d * float(sc[0]);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) acc[r][t] = fma(ds, dot(w, float4(xs[uint(t) * 64u + xj])), acc[r][t]);
                }
                {
                    const float4 w = float4((q2 & uchar4(0x0Fu)) | ((qh & uchar4(0x0Cu)) << 2)) - 32.0f;
                    const float ds = d * float(sc[2]);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) acc[r][t] = fma(ds, dot(w, float4(xs[uint(t) * 64u + xj + 8u])), acc[r][t]);
                }
                {
                    const float4 w = float4((q1 >> 4) | (qh & uchar4(0x30u))) - 32.0f;
                    const float ds = d * float(sc[4]);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) acc[r][t] = fma(ds, dot(w, float4(xs[uint(t) * 64u + xj + 16u])), acc[r][t]);
                }
                {
                    const float4 w = float4((q2 >> 4) | ((qh & uchar4(0xC0u)) >> 2)) - 32.0f;
                    const float ds = d * float(sc[6]);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) acc[r][t] = fma(ds, dot(w, float4(xs[uint(t) * 64u + xj + 24u])), acc[r][t]);
                }
            }
        }
        if (row0 >= a.n_out) return;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float v = lane_sum<16>(acc[r][t]);
                if (l16 == 0u && uint(t) < a.n_tok && row0 + uint(r) < a.n_out) {
                    y[uint(t) * a.y_stride + row0 + uint(r)] = v;
                }
            }
        }
        return;
    }
    constexpr int LPR = 256 / UNIT;   // 8 for UNIT=32 (32 rows/TG!), 16 for UNIT=16 (16 rows/TG!)
    constexpr int RG = 32 / LPR;      // 4 rows/SG for UNIT=32, 2 rows/SG for UNIT=16
    constexpr uint TILE = 512u;
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, SG * 32);
    }
    const uint row = (tg.x * uint(SG) + uint(sg)) * uint(RG) + (uint(lane) / uint(LPR));
    const uint li  = uint(lane) % uint(LPR);
    device const uchar* rp = W + ulong(min(row, a.n_out - 1u)) * ulong(a.row_bytes);
    const FnxXTGS<H4_TILE> xtg{xs};
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint n_f4 = a.n_in >> 2;
    for (uint k0 = 0u; k0 < a.n_in; k0 += TILE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(NT) * H4_TILE; i += SG * 32u) {
            const uint c = i >> H4_SHIFT;
            const uint j = i & H4_MASK;
            const uint cc = min(c, a.n_tok - 1u);
            const uint kf4 = (k0 >> 2) + j;
            xs[i] = (kf4 < n_f4) ? half4(clamp(*(device const float4*)(x + cc * a.x_stride + kf4 * 4u), -65500.0f, 65500.0f)) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_off0 = k0 + li * uint(UNIT);
        if (k_off0 < a.n_in) {
            FnxDec<F>::template dot_acc<NT>(rp, int(k_off0 / uint(UNIT)), xtg, li * uint(UNIT), acc, tab);
        }
        if (TILE == 512u) {
            const uint k_off1 = k0 + 256u + li * uint(UNIT);
            if (k_off1 < a.n_in) {
                FnxDec<F>::template dot_acc<NT>(rp, int(k_off1 / uint(UNIT)), xtg, 256u + li * uint(UNIT), acc, tab);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = lane_sum<LPR>(acc[t]);
        if (li == 0 && uint(t) < a.n_tok && row < a.n_out) {
            y[uint(t) * a.y_stride + row] = v;
        }
    }
}

// Hardware simdgroup_half8x8 MMA batched GEMV for M=2..8 (32 rows/TG, 128 threads = 4 SGs):
// - UNIT == 32 (Q8_0/Q6_K/Q5_K/Q4_K): BK = 128 -> ALL 128 threads dequant 1 block each (2x dequant throughput, 2x fewer barriers!)
//   TGSRAM = 32*136*2 + 8*136*2 = 10.6 KB (< 16 KB on Apple7 -> full occupancy!).
// - UNIT == 16 (IQ3_S/IQ4_XS/BF16): BK = 64 -> ALL 128 threads dequant 1 unit each, TGSRAM <= 7.8 KB!
template <int F>
kernel void fnx_gemv_mma8_t(device const uchar* W        [[buffer(0)]],
                            device const float* x        [[buffer(1)]],
                            device float* y              [[buffer(2)]],
                            constant FnxGemvArgs& a      [[buffer(3)]],
                            uint3 tg    [[threadgroup_position_in_grid]],
                            ushort sg   [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr uint BK = 64u; // 5.76 KB TGSRAM -> 5 TGs/core (beats BK=128 10.88 KB by +22% on Apple7!)
    constexpr uint K_STRIDE = BK + 8u; // +8 half padding -> zero bank conflicts in simdgroup_load!
    threadgroup union {
        half  ws[32u * K_STRIDE];
        float cs[4][64];
    } sh;
    threadgroup half xs[8u * K_STRIDE];
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint n_f4 = a.n_in >> 2;
    const uint wr_u32 = uint(tid) >> 1; // 0..31 (tid < 64 when UNIT==32)
    const uint wl_u32 = uint(tid) & 1u; // 0..1
    const uint wr = (UNIT == 16) ? (uint(tid) >> 2) : min(wr_u32, 31u);
    const uint wl = uint(tid) & 3u;
    const uint row = tg.x * 32u + wr;
    device const uchar* rp = W + ulong(min(row, a.n_out - 1u)) * ulong(a.row_bytes);

    // Coalesced 4-lane/block Q8_0 row pointers (16 rows x 8 lanes x 2 passes = 32 rows, 100% coalesced!)
    const uint q8_r  = uint(tid) >> 3;         // 0..15
    const uint q8_b  = (uint(tid) >> 2) & 1u;  // 0..1
    const uint q8_il = uint(tid) & 3u;         // 0..3
    device const uchar* q8_rp0 = W + ulong(min(tg.x * 32u + q8_r,       a.n_out - 1u)) * ulong(a.row_bytes);
    device const uchar* q8_rp1 = W + ulong(min(tg.x * 32u + q8_r + 16u, a.n_out - 1u)) * ulong(a.row_bytes);

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup const half* wa = sh.ws + uint(sg) * 8u * K_STRIDE;

    for (uint k0 = 0u; k0 < a.n_in; k0 += BK) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (F == FNX_Q8_0) {
            const uint k_off = k0 + q8_b * 32u;
            const ulong boff = ulong(k_off >> 5) * 34ul;
            threadgroup half4* d0 = (threadgroup half4*)(sh.ws + q8_r * K_STRIDE + q8_b * 32u + q8_il * 8u);
            threadgroup half4* d1 = (threadgroup half4*)(sh.ws + (q8_r + 16u) * K_STRIDE + q8_b * 32u + q8_il * 8u);
            if (k_off < a.n_in) {
                device const uchar* b0 = q8_rp0 + boff;
                const half sc0 = *(device const half*)b0;
                const ushort4 v0 = ushort4(*(device const packed_ushort4*)(b0 + 2u + q8_il * 8u));
                d0[0] = half4(as_type<char4>(uint(v0.x) | (uint(v0.y) << 16))) * sc0;
                d0[1] = half4(as_type<char4>(uint(v0.z) | (uint(v0.w) << 16))) * sc0;

                device const uchar* b1 = q8_rp1 + boff;
                const half sc1 = *(device const half*)b1;
                const ushort4 v1 = ushort4(*(device const packed_ushort4*)(b1 + 2u + q8_il * 8u));
                d1[0] = half4(as_type<char4>(uint(v1.x) | (uint(v1.y) << 16))) * sc1;
                d1[1] = half4(as_type<char4>(uint(v1.z) | (uint(v1.w) << 16))) * sc1;
            } else {
                d0[0] = half4(0.0h); d0[1] = half4(0.0h);
                d1[0] = half4(0.0h); d1[1] = half4(0.0h);
            }
            const uint c = uint(tid) >> 4;
            const uint j = uint(tid) & 15u;
            const uint kf4 = (k0 >> 2) + j;
            const half4 xv = (c < a.n_tok && kf4 < n_f4)
                ? half4(clamp(*(device const float4*)(x + c * a.x_stride + kf4 * 4u), -65500.0f, 65500.0f))
                : half4(0.0h);
            *(threadgroup half4*)(xs + c * K_STRIDE + j * 4u) = xv;
        } else if (UNIT == 32) {
            if (tid < 64u) {
                const uint k_off = k0 + wl_u32 * 32u;
                threadgroup half* wdst = sh.ws + wr_u32 * K_STRIDE + wl_u32 * 32u;
                if (k_off < a.n_in) {
                    FnxDec<F>::dequant_to_tg(rp, int(k_off >> 5), wdst, tab);
                } else {
                    threadgroup half4* z = (threadgroup half4*)wdst;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) z[j] = half4(0.0h);
                }
            } else {
                const uint t64 = uint(tid) - 64u;
                #pragma unroll
                for (uint step = 0u; step < 2u; ++step) {
                    const uint i = step * 64u + t64;
                    const uint c = i >> 4;
                    const uint j = i & 15u;
                    const uint kf4 = (k0 >> 2) + j;
                    const half4 v = (c < a.n_tok && kf4 < n_f4)
                        ? half4(clamp(*(device const float4*)(x + c * a.x_stride + kf4 * 4u), -65500.0f, 65500.0f))
                        : half4(0.0h);
                    *(threadgroup half4*)(xs + c * K_STRIDE + j * 4u) = v;
                }
            }
        } else {
            // UNIT == 16: all 128 threads decode 1 unit of W + load 1 float4 of X
            const uint k_off = k0 + wl * 16u;
            threadgroup half* wdst = sh.ws + wr * K_STRIDE + wl * 16u;
            if (k_off < a.n_in) {
                FnxDec<F>::dequant_to_tg(rp, int(k_off >> 4), wdst, tab);
            } else {
                threadgroup half4* z = (threadgroup half4*)wdst;
                #pragma unroll
                for (int j = 0; j < 4; ++j) z[j] = half4(0.0h);
            }
            const uint c = uint(tid) >> 4;
            const uint j = uint(tid) & 15u;
            const uint kf4 = (k0 >> 2) + j;
            const half4 v = (c < a.n_tok && kf4 < n_f4)
                ? half4(clamp(*(device const float4*)(x + c * a.x_stride + kf4 * 4u), -65500.0f, 65500.0f))
                : half4(0.0h);
            *(threadgroup half4*)(xs + c * K_STRIDE + j * 4u) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A, B;
            simdgroup_load(A, wa + kk, K_STRIDE);
            simdgroup_load(B, xs + kk, K_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C, &sh.cs[sg][0], 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = uint(lane); i < 64u; i += 32u) {
        const uint r = i >> 3;
        const uint t = i & 7u;
        const uint gr = tg.x * 32u + uint(sg) * 8u + r;
        if (t < a.n_tok && gr < a.n_out) {
            y[t * a.y_stride + gr] = sh.cs[sg][i];
        }
    }
}

#define FNX_GEMV_INST(NAME, F) \
    template [[host_name("fnx_gemv_" #NAME)]]      kernel decltype(fnx_gemv_m1_t<F, 2>)      fnx_gemv_m1_t<F, 2>; \
    template [[host_name("fnx_gemv1_" #NAME)]]     kernel decltype(fnx_gemv_m1_t<F, 1>)      fnx_gemv_m1_t<F, 1>; \
    template [[host_name("fnx_gemv2_" #NAME)]]     kernel decltype(fnx_gemv_batched_t<F, 2>) fnx_gemv_batched_t<F, 2>; \
    template [[host_name("fnx_gemv3_" #NAME)]]     kernel decltype(fnx_gemv_batched_t<F, 3>) fnx_gemv_batched_t<F, 3>; \
    template [[host_name("fnx_gemv4_" #NAME)]]     kernel decltype(fnx_gemv_batched_t<F, 4>) fnx_gemv_batched_t<F, 4>; \
    template [[host_name("fnx_gemv5_" #NAME)]]     kernel decltype(fnx_gemv_batched_t<F, 5>) fnx_gemv_batched_t<F, 5>; \
    template [[host_name("fnx_gemv6_" #NAME)]]     kernel decltype(fnx_gemv_batched_t<F, 6>) fnx_gemv_batched_t<F, 6>; \
    template [[host_name("fnx_gemv7_" #NAME)]]     kernel decltype(fnx_gemv_batched_t<F, 7>) fnx_gemv_batched_t<F, 7>; \
    template [[host_name("fnx_gemv8_" #NAME)]]     kernel decltype(fnx_gemv_batched_t<F, 8>) fnx_gemv_batched_t<F, 8>; \
    template [[host_name("fnx_gemv_mma8_" #NAME)]] kernel decltype(fnx_gemv_mma8_t<F>)       fnx_gemv_mma8_t<F>;

FNX_GEMV_INST(f32,     FNX_F32)
FNX_GEMV_INST(f16,     FNX_F16)
FNX_GEMV_INST(bf16,    FNX_BF16)
FNX_GEMV_INST(q8_0,    FNX_Q8_0)
FNX_GEMV_INST(q4_0,    FNX_Q4_0)
FNX_GEMV_INST(q4_1,    FNX_Q4_1)
FNX_GEMV_INST(q5_0,    FNX_Q5_0)
FNX_GEMV_INST(q5_1,    FNX_Q5_1)
FNX_GEMV_INST(q2_0,    FNX_Q2_0)
FNX_GEMV_INST(q2_k,    FNX_Q2_K)
FNX_GEMV_INST(q3_k,    FNX_Q3_K)
FNX_GEMV_INST(q4_k,    FNX_Q4_K)
FNX_GEMV_INST(q5_k,    FNX_Q5_K)
FNX_GEMV_INST(q6_k,    FNX_Q6_K)
FNX_GEMV_INST(iq4_nl,  FNX_IQ4_NL)
FNX_GEMV_INST(iq4_xs,  FNX_IQ4_XS)
FNX_GEMV_INST(iq3_s,   FNX_IQ3_S)
FNX_GEMV_INST(iq3_xxs, FNX_IQ3_XXS)
FNX_GEMV_INST(iq2_xxs, FNX_IQ2_XXS)
FNX_GEMV_INST(iq2_xs,  FNX_IQ2_XS)
FNX_GEMV_INST(iq2_s,   FNX_IQ2_S)

// =================================================================================================
// GDN Recurrence (36 layers): exact Flash-Next math (16 K heads, 48 V heads, state 128x128)
// =================================================================================================
struct FnxGdnArgs {
    uint h_k;       // 16
    uint h_v;       // 48
    uint channels;  // 10240
    uint commit;    // 0=verify, 1=commit all ntok, (0x100|k)=commit after k tokens
    float eps;      // 1e-6
    uint n_tok;     // dynamic n_tok when kNtok == 0 (chunked prefill)
};

[[max_total_threads_per_threadgroup(512)]]
kernel void fnx_gdn_step(device uchar* state_raw     [[buffer(0)]],
                         device const float* hist_in [[buffer(1)]],
                         device const float* qkv     [[buffer(2)]],
                         device const float* alpha   [[buffer(3)]],
                         device const float* beta    [[buffer(4)]],
                         device const float* z       [[buffer(5)]],
                         device const float* conv_w  [[buffer(6)]],
                         device const float* dt      [[buffer(7)]],
                         device const float* ssm_a   [[buffer(8)]],
                         device const float* gamma   [[buffer(9)]],
                         device float* y             [[buffer(10)]],
                         constant FnxGdnArgs& a      [[buffer(11)]],
                         device float* hist_out      [[buffer(12)]],
                         uint3 tg    [[threadgroup_position_in_grid]],
                         ushort tid  [[thread_index_in_threadgroup]],
                         ushort sg   [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int S = 128, IB = 4, RPT = S / IB;
    threadgroup float qs[S], ks[S], vs[S];
    threadgroup float red[IB][S];
    threadgroup float part[16];
    threadgroup float gb[2];

    const int h = int(tg.x);
    const int hk_cnt = int(a.h_k & 0x3FFFFFFFu);
    const int hv = int(a.h_v);
    const bool grouped_v = ((a.h_k >> 31) != 0u);
    const bool z_silu    = ((a.h_k & 0x40000000u) != 0u);
    const int hk = grouped_v ? (h / (hv / hk_cnt)) : (h % hk_cnt);
    const int cb = int(sg & 3u), ib = int(sg >> 2);
    const int j = 32 * cb + int(lane), i0 = RPT * ib;
    const float scale = 1.0f / sqrt(float(S));

    int ch = -1;
    if (tid < 128)      ch = hk * S + int(tid);
    else if (tid < 256) ch = hk_cnt * S + hk * S + int(tid - 128);
    else if (tid < 384) ch = 2 * hk_cnt * S + h * S + int(tid - 256);

    float hst[3] = {0.0f, 0.0f, 0.0f};
    float cw[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    if (ch >= 0) {
        for (int k = 0; k < 3; ++k) hst[k] = hist_in[ch * 3 + k];
        for (int k = 0; k < 4; ++k) cw[k]  = conv_w[ch * 4 + k];
    }
    float st[RPT];
    if (kGdnBf16) {
        device const ushort* st16 = (device const ushort*)state_raw;
        for (int r = 0; r < RPT; ++r) st[r] = fnx_bf16_to_f32(st16[((i0 + r) * hv + h) * S + j]);
    } else {
        device const float* st32 = (device const float*)state_raw;
        for (int r = 0; r < RPT; ++r) st[r] = st32[((i0 + r) * hv + h) * S + j];
    }

    const uint ntok = (kNtok > 0u) ? kNtok : a.n_tok;
    const uint commit_at = (a.commit == 1u) ? ntok : ((a.commit >> 8) ? (a.commit & 0xFFu) : 0u);

    for (uint t = 0; t < ntok; ++t) {
        const uint src_t = (kNtok > 0u && (a.n_tok & 0x80000000u) != 0u) ? ((a.n_tok >> (4u * t)) & 7u) : t;
        float cv = 0.0f;
        if (ch >= 0) {
            const float in_v = qkv[src_t * a.channels + uint(ch)];
            float s = fma(hst[0], cw[0], fma(hst[1], cw[1], fma(hst[2], cw[2], in_v * cw[3])));
            cv = s / (1.0f + exp(-s));
            hst[0] = hst[1];
            hst[1] = hst[2];
            hst[2] = in_v;
        }
        const float ssq = simd_sum(cv * cv);
        if (lane == 0) part[sg] = ssq;
        if (tid == 0) {
            const float v = alpha[src_t * uint(hv) + uint(h)] + dt[h];
            const float e = exp(v), u = 1.0f + e;
            const float sp = (v > 20.0f) ? v : ((u == 1.0f) ? e : (log(u) * e / (u - 1.0f)));
            gb[0] = exp(sp * ssm_a[h]);
            gb[1] = 1.0f / (1.0f + exp(-beta[src_t * uint(hv) + uint(h)]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            const int base = (tid < 128) ? 0 : 4;
            const float tot = (part[base] + part[base + 1]) + (part[base + 2] + part[base + 3]);
            const float rs = rsqrt(tot / float(S) + a.eps / float(S));
            const float nv = (rs * cv) * scale;
            if (tid < 128) qs[tid] = nv;
            else           ks[tid - 128] = nv;
        } else if (tid < 384) {
            vs[tid - 256] = cv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g = gb[0], be = gb[1];
        float kv = 0.0f;
        for (int r = 0; r < RPT; ++r) kv = fma(st[r], ks[i0 + r], kv);
        red[ib][j] = kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv = (red[0][j] + red[1][j]) + (red[2][j] + red[3][j]);
        const float delta = (vs[j] - g * kv) * be;

        float o = 0.0f;
        for (int r = 0; r < RPT; ++r) {
            st[r] = fma(g, st[r], ks[i0 + r] * delta);
            o = fma(st[r], qs[i0 + r], o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        red[ib][j] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o = ((red[0][j] + red[1][j]) + (red[2][j] + red[3][j])) * scale;

        const float osq = (ib == 0) ? simd_sum(o * o) : 0.0f;
        if (ib == 0 && lane == 0) part[cb] = osq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ib == 0) {
            const float tot = (part[0] + part[1]) + (part[2] + part[3]);
            const float rs = rsqrt(tot / float(S) + a.eps);
            const float zz = z[src_t * uint(hv * S) + uint(h * S + j)];
            const float gz = z_silu ? (zz / (1.0f + exp(-zz))) : (1.0f / (1.0f + exp(-zz)));
            y[t * uint(hv * S) + uint(h * S + j)] = ((rs * o) * gamma[j]) * gz;
        }
        if (t + 1u == commit_at) {
            if (kGdnBf16) {
                device ushort* st16 = (device ushort*)state_raw;
                for (int r = 0; r < RPT; ++r) st16[((i0 + r) * hv + h) * S + j] = fnx_f32_to_bf16(st[r]);
            } else {
                device float* st32 = (device float*)state_raw;
                for (int r = 0; r < RPT; ++r) st32[((i0 + r) * hv + h) * S + j] = st[r];
            }
            const bool write_qk_hist = grouped_v ? ((h % (hv / hk_cnt)) == 0) : (h < hk_cnt);
            if (ch >= 0 && (tid >= 256 || write_qk_hist)) {
                for (int k = 0; k < 3; ++k) hist_out[ch * 3 + k] = hst[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =================================================================================================
// QSA Sparse Full Attention: 24 or 16 Q heads (a.n_head), 2 KV heads, D=256, n_rot=64, INT8 KV + Indexer
// =================================================================================================
#define FNX_QKV     2
#define FNX_QD    256
#define FNX_QROT   64
#define FNX_IH      4
#define FNX_ID    128
#define FNX_BUD  2051
#define FNX_QCH    64
#define FNX_QCHUNKS ((FNX_BUD + FNX_QCH - 1) / FNX_QCH)

struct FnxQsaArgs {
    uint pos0;
    uint max_cells;
    uint n_tok;
    float eps;
    uint n_head;
};

static inline float qsa_tg_sum256(float v, threadgroup float* part, ushort sg, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) t += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

static inline float qsa_norm_rope(float x, device const float* g, threadgroup float* row,
                                  threadgroup float* part, ushort tid, ushort sg, ushort lane,
                                  int w, float eps, device const float2* cs, uint pos, bool do_rope) {
    const float ss = qsa_tg_sum256((int(tid) < w) ? (x * x) : 0.0f, part, sg, lane);
    const float rs = rsqrt(ss / float(w) + eps);
    const float y = (int(tid) < w) ? ((rs * x) * g[tid]) : 0.0f;
    row[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = y;
    if (do_rope && tid < FNX_QROT) {
        const uint p = tid & 31u;
        const float2 c = cs[pos * 32u + p];
        const float a = row[p], b = row[p + 32u];
        o = (tid < 32u) ? (a * c.x - b * c.y) : (a * c.y + b * c.x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return o;
}

// grid (33, n_tok), 256 threads
kernel void fnx_qsa_prep(device const float* qfull  [[buffer(0)]],
                         device const float* kcur   [[buffer(1)]],
                         device const float* vcur   [[buffer(2)]],
                         device const float* iqraw  [[buffer(3)]],
                         device const float* ikraw  [[buffer(4)]],
                         device const float* qn     [[buffer(5)]],
                         device const float* kn     [[buffer(6)]],
                         device const float* iqn    [[buffer(7)]],
                         device const float* ikn    [[buffer(8)]],
                         device const float2* cs    [[buffer(9)]],
                         device float* qcur         [[buffer(10)]],
                         device float* qidx         [[buffer(11)]],
                         device char* kq            [[buffer(12)]],
                         device char* vq            [[buffer(13)]],
                         device half* ksc           [[buffer(14)]],
                         device half* vsc           [[buffer(15)]],
                         device float* tail         [[buffer(16)]],
                         device half* dead          [[buffer(17)]],
                         device half* pooled        [[buffer(18)]],
                         constant FnxQsaArgs& a     [[buffer(19)]],
                         uint3 tg    [[threadgroup_position_in_grid]],
                         ushort tid  [[thread_index_in_threadgroup]],
                         ushort sg   [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup float row[256];
    threadgroup float amax[8];
    const int r = int(tg.x);
    const int n_qh = int(a.n_head);
    if (r == (n_qh + 2 * FNX_QKV + FNX_IH)) {
        if (tg.y != 0) return;
        for (uint t = 0; t < a.n_tok; ++t) {
            const uint cell = a.pos0 + t;
            const float x = (tid < FNX_ID) ? ikraw[t * FNX_ID + tid] : 0.0f;
            if (tid < FNX_ID) tail[(cell & 3u) * FNX_ID + tid] = x;
            threadgroup_barrier(mem_flags::mem_device);
            if (cell == 0u) {
                const float o = qsa_norm_rope(x, ikn, row, part, tid, sg, lane, FNX_ID, a.eps, cs, 0u, false);
                if (tid < FNX_ID) dead[tid] = half(clamp(o, -65500.0f, 65500.0f));
            }
            if ((cell & 3u) == 3u) {
                float m = 0.0f;
                if (tid < FNX_ID)
                    m = (((tail[tid] + tail[FNX_ID + tid]) + tail[2 * FNX_ID + tid]) + tail[3 * FNX_ID + tid]) * 0.25f;
                const uint b = cell >> 2;
                const float o = qsa_norm_rope(m, ikn, row, part, tid, sg, lane, FNX_ID, a.eps, cs, 4u * b, true);
                if (tid < FNX_ID) pooled[b * FNX_ID + tid] = half(clamp(o, -65500.0f, 65500.0f));
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        return;
    }
    const uint t = tg.y;
    const uint cell = a.pos0 + t;
    if (r < n_qh) {
        const float x = qfull[(t * a.n_head + uint(r)) * 2u * FNX_QD + tid];
        const float o = qsa_norm_rope(x, qn, row, part, tid, sg, lane, FNX_QD, a.eps, cs, cell, true);
        qcur[(t * a.n_head + uint(r)) * FNX_QD + tid] = o;
    } else if (r < n_qh + 2 * FNX_QKV) {
        const bool isv = (r >= n_qh + FNX_QKV);
        const uint h = uint(r - n_qh - (isv ? FNX_QKV : 0));
        float x = (isv ? vcur : kcur)[(t * FNX_QKV + h) * FNX_QD + tid];
        if (!isv) x = qsa_norm_rope(x, kn, row, part, tid, sg, lane, FNX_QD, a.eps, cs, cell, true);
        float m = simd_max(fabs(x));
        if (lane == 0) amax[sg] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint g = tid >> 6;
        m = max(amax[2u * g], amax[2u * g + 1u]);
        const half sh = half(m / 127.0f);
        const float sf = float(sh);
        int q = (sf > 0.0f) ? clamp(int(rint(x / sf)), -127, 127) : 0;
        const uint rowi = cell * FNX_QKV + h;
        (isv ? vq : kq)[rowi * FNX_QD + tid] = char(q);
        if ((tid & 63u) == 0u) (isv ? vsc : ksc)[rowi * 4u + g] = sh;
    } else {
        const uint h = uint(r - n_qh - 2 * FNX_QKV);
        const float x = (tid < FNX_ID) ? iqraw[(t * FNX_IH + h) * FNX_ID + tid] : 0.0f;
        const float o = qsa_norm_rope(x, iqn, row, part, tid, sg, lane, FNX_ID, a.eps, cs, cell, true);
        if (tid < FNX_ID) qidx[(t * FNX_IH + h) * FNX_ID + tid] = o;
    }
}

// grid (ceil((n_bid+1)/8), n_tok), 256 threads (FP16 pooled/dead keys + vectorized half4/float4 dot!)
kernel void fnx_qsa_score(device const float* qidx  [[buffer(0)]],
                          device const half* pooled [[buffer(1)]],
                          device const half* dead   [[buffer(2)]],
                          device float* scores      [[buffer(3)]],
                          constant FnxQsaArgs& a    [[buffer(4)]],
                          uint3 tg    [[threadgroup_position_in_grid]],
                          ushort sg   [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.y;
    const uint n_kv = a.pos0 + t + 1u;
    const uint n_bid = n_kv >> 2;
    const uint b = tg.x * 8u + uint(sg);
    if (b > n_bid) return;
    device const half* key = (b == n_bid) ? dead : (pooled + b * FNX_ID);
    const float4 k4 = float4(*(device const half4*)(key + uint(lane) * 4u));
    float s = 0.0f;
    #pragma unroll
    for (uint h = 0; h < FNX_IH; ++h) {
        const float4 q4 = *(device const float4*)(qidx + (t * FNX_IH + h) * FNX_ID + uint(lane) * 4u);
        const float d = simd_sum(dot(q4, k4));
        s += max(d, 0.0f);
    }
    if (b == n_bid && (n_kv & 3u) != 0u) s += 1e9f;
    if (lane == 0) scores[t * (a.max_cells / 4u + 2u) + b] = s;
}

static inline uint qsa_okey(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// grid (n_tok, 1), 1024 threads
kernel void fnx_qsa_topk(device const float* scores [[buffer(0)]],
                         device int* ids            [[buffer(1)]],
                         constant FnxQsaArgs& a     [[buffer(2)]],
                         uint3 tg    [[threadgroup_position_in_grid]],
                         ushort tid  [[thread_index_in_threadgroup]],
                         ushort sg   [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sel[4];
    threadgroup uint pref[32];
    const uint t = tg.x;
    const uint n_kv = a.pos0 + t + 1u;
    const uint n_bid = n_kv >> 2;
    const uint nb = n_bid + 1u;
    device int* out = ids + t * FNX_BUD;
    device const float* sc = scores + t * (a.max_cells / 4u + 2u);
    if (n_kv <= FNX_BUD) {
        for (uint c = tid; c < n_kv; c += 1024u) out[c] = int(c);
        return;
    }
    uint prefix = 0u, pmask = 0u, need = FNX_BUD;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < nb; b += 1024u) {
            const uint k = qsa_okey(sc[b]);
            if ((k & pmask) == prefix) {
                const uint w = (b < n_bid) ? 4u : (n_kv & 3u);
                if (w) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint acc = 0u, d = 0u;
            for (int v = 255; v >= 0; --v) {
                const uint h = atomic_load_explicit(&hist[v], memory_order_relaxed);
                if (acc + h >= need) { d = uint(v); break; }
                acc += h;
            }
            sel[0] = d;
            sel[1] = need - acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sel[0] << shift;
        pmask  |= 255u << shift;
        need    = sel[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint T = prefix;
    uint base = 0u, eq_taken = 0u;
    for (uint b0 = 0u; b0 < nb; b0 += 1024u) {
        const uint b = b0 + tid;
        uint w = 0u, weq = 0u;
        if (b < nb) {
            const uint k = qsa_okey(sc[b]);
            const uint cells = (b < n_bid) ? 4u : (n_kv & 3u);
            if (k > T)       w = cells;
            else if (k == T) weq = cells;
        }
        const uint eq_before = simd_prefix_exclusive_sum(weq);
        if (lane == 31) pref[sg] = eq_before + weq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_sg = 0u, eq_tot = 0u;
        for (int i = 0; i < int(sg); ++i) eq_sg += pref[i];
        for (int i = 0; i < 32; ++i) eq_tot += pref[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint eq0 = eq_taken + eq_sg + eq_before;
        const uint take_eq = (weq && eq0 < need) ? min(weq, need - eq0) : 0u;
        const uint mine = w + take_eq;
        const uint before = simd_prefix_exclusive_sum(mine);
        if (lane == 31) pref[sg] = before + mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = base, tot = 0u;
        for (int i = 0; i < int(sg); ++i) off += pref[i];
        for (int i = 0; i < 32; ++i) tot += pref[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        off += before;
        for (uint c = 0u; c < mine; ++c) out[off + c] = int(4u * b + c);
        base += tot;
        eq_taken += eq_tot;
    }
}

// grid (FNX_QCHUNKS=33, FNX_QKV=2, n_tok), 256 threads
template <uint QH>
kernel void fnx_qsa_attn_t(device const float* qcur [[buffer(0)]],
                           device const char* kq    [[buffer(1)]],
                           device const char* vq    [[buffer(2)]],
                           device const half* ksc   [[buffer(3)]],
                           device const half* vsc   [[buffer(4)]],
                           device const int* ids    [[buffer(5)]],
                           device float* part       [[buffer(6)]],
                           constant FnxQsaArgs& a   [[buffer(7)]],
                           uint3 tg    [[threadgroup_position_in_grid]],
                           ushort tid  [[thread_index_in_threadgroup]],
                           ushort sg   [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = int(QH / FNX_QKV); // 12 (QH=24) or 8 (QH=16)
    threadgroup float qs[HPG][FNX_QD];
    threadgroup float s[HPG][FNX_QCH];
    threadgroup int cid[FNX_QCH];
    const uint chunk = tg.x, g = tg.y, t = tg.z;
    const uint n_kv = a.pos0 + t + 1u;
    const uint width = min(n_kv, uint(FNX_BUD));
    const uint c0 = chunk * FNX_QCH;
    device float* pp = part + ((t * FNX_QCHUNKS + chunk) * QH) * (FNX_QD + 2u);
    if (c0 >= width) {
        if (tid == 0) {
            for (int h = 0; h < HPG; ++h) {
                pp[(g * uint(HPG) + uint(h)) * (FNX_QD + 2u) + FNX_QD]      = -INFINITY;
                pp[(g * uint(HPG) + uint(h)) * (FNX_QD + 2u) + FNX_QD + 1u] = 0.0f;
            }
        }
        return;
    }
    const int nc = int(min(uint(FNX_QCH), width - c0));
    for (int h = 0; h < HPG; ++h) qs[h][tid] = qcur[(t * QH + g * uint(HPG) + uint(h)) * FNX_QD + tid];
    if (tid < FNX_QCH) {
        cid[tid] = (int(tid) < nc) ? ((n_kv <= FNX_BUD) ? int(c0 + tid) : ids[t * FNX_BUD + c0 + tid]) : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = int(sg); c < nc; c += 8) {
        const uint rowi = uint(cid[c]) * FNX_QKV + g;
        device const char* kr = kq + rowi * FNX_QD;
        const float scl = float(ksc[rowi * 4u + (lane >> 3)]);
        float kv[8];
        for (int i = 0; i < 8; ++i) kv[i] = float(kr[lane * 8u + uint(i)]) * scl;
        for (int h = 0; h < HPG; ++h) {
            float d = 0.0f;
            for (int i = 0; i < 8; ++i) d = fma(qs[h][lane * 8u + uint(i)], kv[i], d);
            d = simd_sum(d);
            if (lane == 0) s[h][c] = d * 0.0625f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float mh[HPG], lh[HPG];
    for (int h = int(sg); h < HPG; h += 8) {
        float m = -INFINITY;
        for (int c = int(lane); c < nc; c += 32) m = max(m, s[h][c]);
        m = simd_max(m);
        float l = 0.0f;
        for (int c = int(lane); c < nc; c += 32) {
            const float p = exp(s[h][c] - m);
            s[h][c] = p;
            l += p;
        }
        l = simd_sum(l);
        if (lane == 0) { mh[h] = m; lh[h] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[HPG];
    for (int h = 0; h < HPG; ++h) acc[h] = 0.0f;
    for (int c = 0; c < nc; ++c) {
        const uint rowi = uint(cid[c]) * FNX_QKV + g;
        const float v = float(vq[rowi * FNX_QD + tid]) * float(vsc[rowi * 4u + (tid >> 6)]);
        for (int h = 0; h < HPG; ++h) acc[h] = fma(s[h][c], v, acc[h]);
    }
    for (int h = 0; h < HPG; ++h) {
        device float* o = pp + (g * uint(HPG) + uint(h)) * (FNX_QD + 2u);
        o[tid] = acc[h];
        if (tid == 0) { o[FNX_QD] = mh[h]; o[FNX_QD + 1u] = lh[h]; }
    }
}
template [[host_name("fnx_qsa_attn")]]     kernel decltype(fnx_qsa_attn_t<24u>) fnx_qsa_attn_t<24u>;
template [[host_name("fnx_qsa_attn_h16")]] kernel decltype(fnx_qsa_attn_t<16u>) fnx_qsa_attn_t<16u>;

// grid (a.n_head, n_tok), 256 threads -> writes flat float y[ntok, a.n_head * 256]
kernel void fnx_qsa_merge(device const float* part  [[buffer(0)]],
                          device const float* qfull [[buffer(1)]],
                          device float* y           [[buffer(2)]],
                          constant FnxQsaArgs& a    [[buffer(3)]],
                          uint3 tg   [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, t = tg.y;
    const uint n_kv = a.pos0 + t + 1u;
    const uint width = min(n_kv, uint(FNX_BUD));
    const uint nc = (width + FNX_QCH - 1u) / FNX_QCH;
    device const float* pp = part + (t * FNX_QCHUNKS * a.n_head + h) * (FNX_QD + 2u);
    float M = -INFINITY;
    for (uint k = 0; k < nc; ++k) M = max(M, pp[k * a.n_head * (FNX_QD + 2u) + FNX_QD]);
    float L = 0.0f, o = 0.0f;
    for (uint k = 0; k < nc; ++k) {
        device const float* q = pp + k * a.n_head * (FNX_QD + 2u);
        const float e = exp(q[FNX_QD] - M);
        L = fma(q[FNX_QD + 1u], e, L);
        o = fma(q[tid], e, o);
    }
    o = (L > 0.0f) ? (o / L) : 0.0f;
    const float gate = qfull[(t * a.n_head + h) * 2u * FNX_QD + FNX_QD + tid];
    y[t * (a.n_head * FNX_QD) + h * FNX_QD + tid] = o * (1.0f / (1.0f + exp(-gate)));
}

// =================================================================================================
// MoE Router + Expert Grouping Plan + Routed Experts (Direct GGUF or 4-Chunk Streaming Arena)
// =================================================================================================
#define P_NG      0
#define P_IGU     4
#define P_IDN     8
#define P_MAXE  128
#define P_GEXP   16
#define P_GSTART (P_GEXP + P_MAXE)
#define P_ETOK   (P_GSTART + P_MAXE + 4)
#define P_EW     (P_ETOK + P_MAXE)
#define P_TOKENT (P_EW + P_MAXE)
#define P_INTS   (P_TOKENT + P_MAXE)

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

static inline device const uchar* fnx_arena_slot(uint v, device const uchar* W0, device const uchar* W1,
                                                 device const uchar* W2, device const uchar* W3) {
    const uint c = v >> 28;
    device const uchar* b = (c == 0u) ? W0 : ((c == 1u) ? W1 : ((c == 2u) ? W2 : W3));
    return b + ulong(v & 0x0FFFFFFFu) * 16384ul;
}

template <int NL>
static inline void fnx_route_tok(device const float* l, device int* ids, device float* w, uint topk, ushort lane) {
    float v[NL];
    for (int i = 0; i < NL; ++i) v[i] = l[lane + 32 * i];
    float mx = -INFINITY;
    for (int i = 0; i < NL; ++i) mx = max(mx, v[i]);
    for (ushort m = 16; m > 0; m >>= 1) mx = max(mx, simd_shuffle_xor(mx, m));
    float sum = 0.0f;
    for (int i = 0; i < NL; ++i) {
        v[i] = exp(v[i] - mx);
        sum += v[i];
    }
    for (ushort m = 16; m > 0; m >>= 1) sum += simd_shuffle_xor(sum, m);
    const float rcp = 1.0f / sum;
    for (int i = 0; i < NL; ++i) {
        v[i] *= rcp;
        if (isnan(v[i])) v[i] = -FLT_MAX;
    }
    float selected = 0.0f, ssum = 0.0f;
    for (uint rank = 0; rank < topk; ++rank) {
        float best = v[0];
        int ex = int(lane);
        for (int i = 1; i < NL; ++i) {
            if (v[i] > best) { best = v[i]; ex = int(lane) + 32 * i; }
        }
        for (ushort m = 16; m > 0; m >>= 1) {
            const float ob = simd_shuffle_xor(best, m);
            const int oe = simd_shuffle_xor(ex, m);
            if (ob > best || (ob == best && oe < ex)) { best = ob; ex = oe; }
        }
        if ((ex & 31) == int(lane)) {
            v[ex / 32] = -INFINITY;
            ids[rank] = ex;
            ssum += best;
        }
        if (rank == uint(lane)) selected = best;
    }
    for (ushort m = 16; m > 0; m >>= 1) ssum += simd_shuffle_xor(ssum, m);
    ssum = max(ssum, 6.103515625e-5f);
    const float inv = 1.0f / ssum;
    if (uint(lane) < topk) w[lane] = selected * inv;
}

static inline void fnx_plan_body(device const int* ids, device const float* w, device int* plan,
                                 constant FnxMoeArgs& a, ushort tid, ushort nth, ushort sg, ushort lane,
                                 threadgroup int* s_grp, threadgroup int* s_ent) {
    const int ne = int(a.n_tok * a.topk);
    const int e = int(tid);
    int cnt = 0;
    if (e < int(a.n_expert)) {
        for (int i = 0; i < ne; ++i) cnt += (ids[i] == e) ? 1 : 0;
    }
    const int has = (cnt > 0) ? 1 : 0;
    const int pg = simd_prefix_exclusive_sum(has);
    const int pe = simd_prefix_exclusive_sum(cnt);
    if (lane == 31) { s_grp[sg] = pg + has; s_ent[sg] = pe + cnt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int og = 0, oe = 0;
        const int nsg = (int(nth) + 31) / 32;
        for (int i = 0; i < nsg; ++i) {
            const int g = s_grp[i], n = s_ent[i];
            s_grp[i] = og; s_ent[i] = oe;
            og += g; oe += n;
        }
        plan[P_NG] = og;
        plan[P_IGU]     = int(a.gx_gu); plan[P_IGU + 1] = og; plan[P_IGU + 2] = 1;
        plan[P_IDN]     = int(a.gx_dn); plan[P_IDN + 1] = og; plan[P_IDN + 2] = 1;
        plan[P_GSTART + og] = oe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (has) {
        const int gi = s_grp[sg] + pg, off = s_ent[sg] + pe;
        plan[P_GEXP + gi] = e;
        plan[P_GSTART + gi] = off;
        int j = 0;
        for (int i = 0; i < ne; ++i) {
            if (ids[i] == e) {
                plan[P_ETOK + off + j] = i / int(a.topk);
                plan[P_EW + off + j]   = as_type<int>(w[i]);
                plan[P_TOKENT + i]     = off + j;
                ++j;
            }
        }
    }
}

// Softmax + top-10 + deterministic expert-grouping plan in 1 threadgroup of 512 threads
kernel void fnx_moe_route(device const float* logits [[buffer(0)]],
                          device int* ids            [[buffer(1)]],
                          device float* w            [[buffer(2)]],
                          device int* plan           [[buffer(3)]],
                          constant FnxMoeArgs& a     [[buffer(4)]],
                          ushort tid  [[thread_index_in_threadgroup]],
                          ushort nth  [[threads_per_threadgroup]],
                          ushort sg   [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup int s_grp[32], s_ent[32];
    if (sg < a.n_tok) {
        if (a.n_expert == 256u) fnx_route_tok<8>(logits + uint(sg) * a.n_expert, ids + uint(sg) * a.topk, w + uint(sg) * a.topk, a.topk, lane);
        else                    fnx_route_tok<16>(logits + uint(sg) * a.n_expert, ids + uint(sg) * a.topk, w + uint(sg) * a.topk, a.topk, lane);
    }
    threadgroup_barrier(mem_flags::mem_device);
    fnx_plan_body(ids, w, plan, a, tid, nth, sg, lane, s_grp, s_ent);
}

// SwiGLU helper for shared expert: grid (n_ff / 64, n_tok), 64 threads
kernel void fnx_swiglu(device const float* gate [[buffer(0)]],
                       device const float* up   [[buffer(1)]],
                       device float* out        [[buffer(2)]],
                       constant uint& n_ff      [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= n_ff) return;
    const uint idx = t * n_ff + d;
    const float g = gate[idx];
    out[idx] = (g / (1.0f + exp(-g))) * up[idx];
}

// Fused SwiGLU -> FP16 directly for Metal 4 MPP shexp_down (eliminates fnx_act_f16 pass!)
kernel void fnx_swiglu_f16(device const float* gate [[buffer(0)]],
                           device const float* up   [[buffer(1)]],
                           device half* out_h       [[buffer(2)]],
                           constant uint& n_ff      [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= n_ff) return;
    const uint idx = t * n_ff + d;
    const float g = gate[idx];
    const float v = (g / (1.0f + exp(-g))) * up[idx];
    out_h[idx] = half(clamp(v, -65500.0f, 65500.0f));
}

// Fused MoE gate + up + SwiGLU (Apple7 tuned: TG-staged xs[256] shared across 16 rows -> zero L1/L2 x-thrash!):
// - fnx_moe_gu1_<T>: dedicated M=1 (NE=1 only, zero switch(ne) register inflation!)
// - fnx_moe_gu_<T>:  batched M>1 (TG-staged xs[NE][64] for NE=1..4 -> 16x L2 x-reuse!)
template <int F, int LPR, int SG, int NE>
static inline void fnx_gu_tg_body(device const uchar* g0, device const uchar* u0,
                                  device const float* x, device float* h,
                                  device const int* etok, int c, uint row, uint li, ushort tid,
                                  constant FnxMoeArgs& a, threadgroup half4* xs, threadgroup const uint* tab) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr int U_TILE = 256 / UNIT;
    uint xtok[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) xtok[t] = uint(etok[t]) * a.n_embd;
    float ag[NE], au[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
    const FnxXTG xtg{xs};
    for (uint k0 = 0u; k0 < a.n_embd; k0 += 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(NE) * 64u; i += SG * 32u) {
            const uint t = i >> 6;
            const uint j = i & 63u;
            xs[i] = half4(*(device const float4*)(x + xtok[t] + k0 + j * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (LPR == U_TILE) {
            const int u = int(k0 / uint(UNIT)) + int(li);
            FnxDec<F>::template dot_acc<NE>(g0, u, xtg, li * uint(UNIT), ag, tab);
            FnxDec<F>::template dot_acc<NE>(u0, u, xtg, li * uint(UNIT), au, tab);
        } else {
            for (int ul = int(li); ul < U_TILE; ul += LPR) {
                const int u = int(k0 / uint(UNIT)) + ul;
                FnxDec<F>::template dot_acc<NE>(g0, u, xtg, uint(ul * UNIT), ag, tab);
                FnxDec<F>::template dot_acc<NE>(u0, u, xtg, uint(ul * UNIT), au, tab);
            }
        }
    }
    if (row >= a.n_ff) return;
    #pragma unroll
    for (int t = 0; t < NE; ++t) {
        const float gv = lane_sum<LPR>(ag[t]);
        const float uv = lane_sum<LPR>(au[t]);
        if (li == 0) h[uint(c + t) * a.n_ff + row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// Coalesced 16-thread-per-superblock Q6_K dot helper (4 consecutive elements per quarter, 4 quarters = 16 elements/lane)
static inline float fnx_q6k_dot16(device const uchar* blk, uint ip, uint l0, uint is,
                                  float4 y0, float4 y1, float4 y2, float4 y3) {
    const uchar4 q1 = uchar4(*(device const packed_uchar4*)(blk + 64u * ip + l0));
    const uchar4 q2 = uchar4(*(device const packed_uchar4*)(blk + 64u * ip + l0 + 32u));
    const uchar4 qh = uchar4(*(device const packed_uchar4*)(blk + 128u + 32u * ip + l0));
    device const char* sc = (device const char*)(blk + 192u + is);
    const float d = rd_f16(blk + 208u);
    const float s0 = dot(float4((q1 & uchar4(0x0Fu)) | ((qh & uchar4(0x03u)) << 4)) - 32.0f, y0);
    const float s1 = dot(float4((q2 & uchar4(0x0Fu)) | ((qh & uchar4(0x0Cu)) << 2)) - 32.0f, y1);
    const float s2 = dot(float4((q1 >> 4)            |  (qh & uchar4(0x30u))      ) - 32.0f, y2);
    const float s3 = dot(float4((q2 >> 4)            | ((qh & uchar4(0xC0u)) >> 2)) - 32.0f, y3);
    return d * (s0 * float(sc[0]) + s1 * float(sc[2]) + s2 * float(sc[4]) + s3 * float(sc[6]));
}

// Low-register zero-overlap 8-lane/SB FP16-half2-trick Q4_K/Q5_K MoE Gate+Up+SwiGLU (M=1..8, 0 barriers, 0 TGSRAM!)
// - Single base pointer g0 + du_off, folded xbase + unroll(disable) on hi -> maxTh=832 (3 TGs/core!), 2x fewer ql loads!
// - Only NE=1 and NE=2 instantiated -> avoids register inflation (maxTh=384) while handling ne>=2 zero-barrier!
template <int F, int LPR, int NE>
static inline void fnx_moe_gu_k_h2(device const uchar* g0, ulong du_off,
                                   device const float* x, device float* h,
                                   device const int* etok, int c_out, uint row, uint li,
                                   constant FnxMoeArgs& a) {
    const uint sb0 = (LPR == 8) ? 0u : (li >> 3);
    const uint l8  = li & 7u;
    const uint ch  = l8 >> 1;
    const uint sub = l8 & 1u;
    const uint k_in = ch * 64u + sub * 16u;
    const uint n_sb = a.n_embd >> 8;
    const uint sb_step = (LPR == 8) ? 1u : (uint(LPR) >> 3);

    device const float* xbase[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) xbase[t] = x + uint(etok[t]) * a.n_embd + k_in;

    float ag[NE], au[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    constexpr ulong BLK_B = (F == FNX_Q4_K) ? 144ul : 176ul;
    constexpr uint  QS_O  = (F == FNX_Q4_K) ? 16u : 48u;
    constexpr uint  QMASK = (F == FNX_Q4_K) ? 0x000F000Fu : 0x001F001Fu;

    for (uint sb = sb0; sb < n_sb; sb += sb_step) {
        device const uchar* bg = g0 + ulong(sb) * BLK_B;
        device const uchar* bu = bg + du_off;
        const uint4 qg = *(device const uint4*)(bg + QS_O + l8 * 16u);
        const uint4 qu = *(device const uint4*)(bu + QS_O + l8 * 16u);
        const uint gqv[4] = {qg.x, qg.y, qg.z, qg.w};
        const uint uqv[4] = {qu.x, qu.y, qu.z, qu.w};
        uint4 hg = uint4(0u), hu = uint4(0u);
        if (F == FNX_Q5_K) {
            hg = *(device const uint4*)(bg + 16u + sub * 16u);
            hu = *(device const uint4*)(bu + 16u + sub * 16u);
        }
        const uint hgv[4] = {hg.x, hg.y, hg.z, hg.w};
        const uint huv[4] = {hu.x, hu.y, hu.z, hu.w};
        const half2 dg = *(device const half2*)bg;
        const half2 du = *(device const half2*)bu;
        const uint kb = sb * 256u;

        #pragma clang loop unroll(disable)
        for (uint hi = 0u; hi < 2u; ++hi) {
            const uint ui = (ch << 1) + hi;
            const uint sh = hi * 4u;
            uint s1, m1, s2, m2;
            fnx_scale_min_k4(int(ui), bg + 4u, s1, m1);
            fnx_scale_min_k4(int(ui), bu + 4u, s2, m2);
            #pragma unroll
            for (int t = 0; t < NE; ++t) {
                device const float4* xp = (device const float4*)(xbase[t] + kb + hi * 32u);
                float2 ug = 0.0f, uu = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 xv = xp[j];
                    const float2 xa = float2(xv.x, xv.z), xb = float2(xv.y, xv.w);
                    sx += xa + xb;
                    uint wg = gqv[j] >> sh;
                    uint wu = uqv[j] >> sh;
                    if (F == FNX_Q5_K) {
                        wg = (wg & 0x0F0F0F0Fu) | (((hgv[j] >> ui) & 0x01010101u) << 4);
                        wu = (wu & 0x0F0F0F0Fu) | (((huv[j] >> ui) & 0x01010101u) << 4);
                    }
                    ug = fma(float2(as_type<half2>((wg & QMASK) | 0x64006400u) - 1024.0h), xa,
                         fma(float2(as_type<half2>(((wg >> 8) & QMASK) | 0x64006400u) - 1024.0h), xb, ug));
                    uu = fma(float2(as_type<half2>((wu & QMASK) | 0x64006400u) - 1024.0h), xa,
                         fma(float2(as_type<half2>(((wu >> 8) & QMASK) | 0x64006400u) - 1024.0h), xb, uu));
                }
                const float sx1 = sx.x + sx.y;
                ag[t] = fma(float(dg.x) * float(s1), ug.x + ug.y, fma(-float(dg.y) * float(m1), sx1, ag[t]));
                au[t] = fma(float(du.x) * float(s2), uu.x + uu.y, fma(-float(du.y) * float(m2), sx1, au[t]));
            }
        }
    }

    if (row >= a.n_ff) return;
    #pragma unroll
    for (int t = 0; t < NE; ++t) {
        const float gv = lane_sum<LPR>(ag[t]);
        const float uv = lane_sum<LPR>(au[t]);
        if (li == 0u) h[uint(c_out + t) * a.n_ff + row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// Low-register zero-overlap 8-lane/SB FP16-half2-trick Q4_K/Q5_K MoE Down (M=1..8, maxTh=1024, 0 barriers!)
template <int F, int LPR, int NE>
static inline void fnx_moe_dn_k_h2(device const uchar* d0, device const float* h, device float* ye,
                                   device const int* plan, int c_out, uint row, uint li,
                                   constant FnxMoeArgs& a, int ew_base = P_EW) {
    const uint sb0 = (LPR == 8) ? 0u : (li >> 3);
    const uint l8  = li & 7u;
    const uint ch  = l8 >> 1;
    const uint sub = l8 & 1u;
    const uint k_in = ch * 64u + sub * 16u;
    const uint n_sb = a.n_ff >> 8;
    const uint sb_step = (LPR == 8) ? 1u : (uint(LPR) >> 3);

    float ew_v[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) ew_v[t] = as_type<float>(plan[ew_base + c_out + t]);
    device const float* hbase = h + uint(c_out) * a.n_ff + k_in;

    float ac[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) ac[t] = 0.0f;

    constexpr ulong BLK_B = (F == FNX_Q4_K) ? 144ul : 176ul;
    constexpr uint  QS_O  = (F == FNX_Q4_K) ? 16u : 48u;
    constexpr uint  QMASK = (F == FNX_Q4_K) ? 0x000F000Fu : 0x001F001Fu;

    for (uint sb = sb0; sb < n_sb; sb += sb_step) {
        device const uchar* bd = d0 + ulong(sb) * BLK_B;
        const uint4 qd = *(device const uint4*)(bd + QS_O + l8 * 16u);
        const uint qv[4] = {qd.x, qd.y, qd.z, qd.w};
        uint4 hd = uint4(0u);
        if (F == FNX_Q5_K) {
            hd = *(device const uint4*)(bd + 16u + sub * 16u);
        }
        const uint hv[4] = {hd.x, hd.y, hd.z, hd.w};
        const half2 dd = *(device const half2*)bd;
        const uint kb = sb * 256u;

        #pragma clang loop unroll(disable)
        for (uint hi = 0u; hi < 2u; ++hi) {
            const uint ui = (ch << 1) + hi;
            const uint sh = hi * 4u;
            uint s1, m1;
            fnx_scale_min_k4(int(ui), bd + 4u, s1, m1);
            #pragma unroll
            for (int t = 0; t < NE; ++t) {
                device const float4* xp = (device const float4*)(hbase + uint(t) * a.n_ff + kb + hi * 32u);
                float2 u = 0.0f, sx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 xv = xp[j];
                    const float2 xa = float2(xv.x, xv.z), xb = float2(xv.y, xv.w);
                    sx += xa + xb;
                    uint q = qv[j] >> sh;
                    if (F == FNX_Q5_K) q = (q & 0x0F0F0F0Fu) | (((hv[j] >> ui) & 0x01010101u) << 4);
                    u = fma(float2(as_type<half2>((q & QMASK) | 0x64006400u) - 1024.0h), xa,
                        fma(float2(as_type<half2>(((q >> 8) & QMASK) | 0x64006400u) - 1024.0h), xb, u));
                }
                ac[t] = fma(float(dd.x) * float(s1), u.x + u.y, fma(-float(dd.y) * float(m1), sx.x + sx.y, ac[t]));
            }
        }
    }

    if (row >= a.n_embd) return;
    #pragma unroll
    for (int t = 0; t < NE; ++t) {
        const float v = lane_sum<LPR>(ac[t]);
        if (li == 0u) ye[uint(c_out + t) * a.n_embd + row] = ew_v[t] * v;
    }
}

template <int F, int LPR, int SG>
kernel void fnx_moe_gu1_t(device const uchar* W0  [[buffer(0)]],
                          device const float* x   [[buffer(1)]],
                          device float* h         [[buffer(2)]],
                          device const int* plan  [[buffer(3)]],
                          constant FnxMoeArgs& a  [[buffer(4)]],
                          device const uint* smap [[buffer(5), function_constant(kArena)]],
                          device const uchar* W1  [[buffer(6), function_constant(kArena)]],
                          device const uchar* W2  [[buffer(7), function_constant(kArena)]],
                          device const uchar* W3  [[buffer(8), function_constant(kArena)]],
                          uint3 tg    [[threadgroup_position_in_grid]],
                          ushort sg   [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    constexpr int UNIT = FnxFmt<F>::UNIT;
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const uint li = lane % uint(LPR);
    const uint row = (tg.x * uint(SG) + uint(sg)) * uint(RG) + (lane / uint(LPR));
    const ulong ex = ulong(plan[P_GEXP + g]);
    const int c = plan[P_GSTART + g];
    device const uchar* E = kArena ? fnx_arena_slot(smap[ex], W0, W1, W2, W3) : (W0 + ex * a.gu_stride);
    device const uchar* g0 = E + a.gate_off + ulong(min(row, a.n_ff - 1u)) * a.gu_row;
    if (F == FNX_Q4_K || F == FNX_Q5_K) {
        fnx_moe_gu_k_h2<F, LPR, 1>(g0, a.up_off - a.gate_off, x, h, plan + P_ETOK + c, c, row, li, a);
        return;
    }
    device const uchar* u0 = E + a.up_off   + ulong(min(row, a.n_ff - 1u)) * a.gu_row;
    const uint xtok = uint(plan[P_ETOK + c]) * a.n_embd;
    float ag[1] = {0.0f}, au[1] = {0.0f};
    const int U = int(a.n_embd) / UNIT;
    const FnxXStrided xa{x + xtok, a.n_embd};
    for (int u = int(li); u < U; u += LPR) {
        FnxDec<F>::template dot_acc<1>(g0, u, xa, uint(u * UNIT), ag, tab);
        FnxDec<F>::template dot_acc<1>(u0, u, xa, uint(u * UNIT), au, tab);
    }
    if (row >= a.n_ff) return;
    const float gv = lane_sum<LPR>(ag[0]);
    const float uv = lane_sum<LPR>(au[0]);
    if (li == 0) h[uint(c) * a.n_ff + row] = (gv / (1.0f + exp(-gv))) * uv;
}

template <int F, int LPR, int SG>
kernel void fnx_moe_gu_t(device const uchar* W0  [[buffer(0)]],
                         device const float* x   [[buffer(1)]],
                         device float* h         [[buffer(2)]],
                         device const int* plan  [[buffer(3)]],
                         constant FnxMoeArgs& a  [[buffer(4)]],
                         device const uint* smap [[buffer(5), function_constant(kArena)]],
                         device const uchar* W1  [[buffer(6), function_constant(kArena)]],
                         device const uchar* W2  [[buffer(7), function_constant(kArena)]],
                         device const uchar* W3  [[buffer(8), function_constant(kArena)]],
                         uint3 tg    [[threadgroup_position_in_grid]],
                         ushort sg   [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    threadgroup half4 xs[(F == FNX_Q4_K || F == FNX_Q5_K) ? 1 : (2 * 64)];
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const uint li = lane % uint(LPR);
    const uint row = (tg.x * uint(SG) + uint(sg)) * uint(RG) + (lane / uint(LPR));
    const ulong ex = ulong(plan[P_GEXP + g]);
    const int c = plan[P_GSTART + g];
    const int ne = plan[P_GSTART + g + 1] - c;
    device const int* etok = plan + P_ETOK + c;
    device const uchar* E = kArena ? fnx_arena_slot(smap[ex], W0, W1, W2, W3) : (W0 + ex * a.gu_stride);
    device const uchar* g0 = E + a.gate_off + ulong(min(row, a.n_ff - 1u)) * a.gu_row;
    if (F == FNX_Q4_K || F == FNX_Q5_K) {
        const ulong du_off = a.up_off - a.gate_off;
        // Only NE=1 & NE=2 -> keeps maxTh high while handling ne>=2 zero-barrier, zero-TGSRAM!
        if (ne == 1) {
            fnx_moe_gu_k_h2<F, LPR, 1>(g0, du_off, x, h, etok, c, row, li, a);
            return;
        }
        for (int k = 0; k < ne; k += 2) {
            if (ne - k >= 2) fnx_moe_gu_k_h2<F, LPR, 2>(g0, du_off, x, h, etok + k, c + k, row, li, a);
            else             fnx_moe_gu_k_h2<F, LPR, 1>(g0, du_off, x, h, etok + k, c + k, row, li, a);
        }
        return;
    }
    device const uchar* u0 = E + a.up_off   + ulong(min(row, a.n_ff - 1u)) * a.gu_row;
    // Uniform ne==1 fast path (~85% of experts at M=2..4): direct L1 read, 0 loop barriers, exact FP32!
    if (ne == 1) {
        constexpr int UNIT = FnxFmt<F>::UNIT;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        const int U = int(a.n_embd) / UNIT;
        const FnxXStrided xa{x + uint(etok[0]) * a.n_embd, a.n_embd};
        for (int u = int(li); u < U; u += LPR) {
            FnxDec<F>::template dot_acc<1>(g0, u, xa, uint(u * UNIT), ag, tab);
            FnxDec<F>::template dot_acc<1>(u0, u, xa, uint(u * UNIT), au, tab);
        }
        if (row < a.n_ff) {
            const float gv = lane_sum<LPR>(ag[0]);
            const float uv = lane_sum<LPR>(au[0]);
            if (li == 0) h[uint(c) * a.n_ff + row] = (gv / (1.0f + exp(-gv))) * uv;
        }
        return;
    }
    for (int k = 0; k < ne; k += 2) {
        if (ne - k >= 2) fnx_gu_tg_body<F, LPR, SG, 2>(g0, u0, x, h, etok + k, c + k, row, li, tid, a, xs, tab);
        else             fnx_gu_tg_body<F, LPR, SG, 1>(g0, u0, x, h, etok + k, c + k, row, li, tid, a, xs, tab);
    }
}

// MoE down projection (FP32 TG-staged hs[NE][64] -> overflow-proof for SwiGLU outliers!)
template <int F, int LPR, int SG, int NE>
static inline void fnx_dn_tg_body(device const uchar* d0, device const float* h, device float* ye,
                                  device const int* plan, int c, uint row, uint li, ushort tid,
                                  constant FnxMoeArgs& a, threadgroup float4* xs, threadgroup const uint* tab,
                                  int ew_base = P_EW) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr int U_TILE = 256 / UNIT;
    float ac[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) ac[t] = 0.0f;
    const FnxXTG32 xtg{xs};
    const uint n_f4 = a.n_ff >> 2;
    for (uint k0 = 0u; k0 < a.n_ff; k0 += 256u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < uint(NE) * 64u; i += SG * 32u) {
            const uint t = i >> 6;
            const uint j = i & 63u;
            const uint kf4 = (k0 >> 2) + j;
            xs[i] = (kf4 < n_f4) ? *(device const float4*)(h + uint(c + int(t)) * a.n_ff + kf4 * 4u) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int ul = int(li); ul < U_TILE; ul += LPR) {
            const uint k_off = k0 + uint(ul * UNIT);
            if (k_off < a.n_ff) {
                FnxDec<F>::template dot_acc<NE>(d0, int(k_off / uint(UNIT)), xtg, uint(ul * UNIT), ac, tab);
            }
        }
    }
    if (row >= a.n_embd) return;
    #pragma unroll
    for (int t = 0; t < NE; ++t) {
        const float v = lane_sum<LPR>(ac[t]);
        if (li == 0) ye[uint(c + t) * a.n_embd + row] = as_type<float>(plan[ew_base + c + t]) * v;
    }
}

// Direct L1 MoE down body — 1 row per lane-group (32 rows/TG at LPR=8, SG=8: optimal for IQ4_NL!)
template <int F, int LPR, int NE>
static inline void fnx_dn_l1_1r_body(device const uchar* d0,
                                     device const float* h, device float* ye,
                                     device const int* plan, int c, uint row, uint li,
                                     constant FnxMoeArgs& a, threadgroup const uint* tab,
                                     int ew_base = P_EW) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    const FnxXStrided xa{h + uint(c) * a.n_ff, a.n_ff};
    float ac[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) ac[t] = 0.0f;
    const int U = int(a.n_ff) / UNIT;
    for (int u = int(li); u < U; u += LPR) {
        FnxDec<F>::template dot_acc<NE>(d0, u, xa, uint(u * UNIT), ac, tab);
    }
    if (row >= a.n_embd) return;
    #pragma unroll
    for (int t = 0; t < NE; ++t) {
        const float v = lane_sum<LPR>(ac[t]);
        if (li == 0) ye[uint(c + t) * a.n_embd + row] = as_type<float>(plan[ew_base + c + t]) * v;
    }
}

// Direct L1 MoE down body — 2 rows per lane-group (64 rows/TG at LPR=8, SG=8: optimal for Q2_0!)
template <int F, int LPR, int NE>
static inline void fnx_dn_l1_2r_body(device const uchar* d0, device const uchar* d1,
                                     device const float* h, device float* ye,
                                     device const int* plan, int c, uint row0, uint li,
                                     constant FnxMoeArgs& a, threadgroup const uint* tab,
                                     int ew_base = P_EW) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    const FnxXStrided xa{h + uint(c) * a.n_ff, a.n_ff};
    float ac0[NE], ac1[NE];
    #pragma unroll
    for (int t = 0; t < NE; ++t) { ac0[t] = 0.0f; ac1[t] = 0.0f; }
    const int U = int(a.n_ff) / UNIT;
    for (int u = int(li); u < U; u += LPR) {
        FnxDec<F>::template dot_acc<NE>(d0, u, xa, uint(u * UNIT), ac0, tab);
        FnxDec<F>::template dot_acc<NE>(d1, u, xa, uint(u * UNIT), ac1, tab);
    }
    #pragma unroll
    for (int t = 0; t < NE; ++t) {
        const float v0 = lane_sum<LPR>(ac0[t]);
        const float v1 = lane_sum<LPR>(ac1[t]);
        if (li == 0) {
            const float ew = as_type<float>(plan[ew_base + c + t]);
            if (row0 < a.n_embd)      ye[uint(c + t) * a.n_embd + row0]      = ew * v0;
            if (row0 + 1u < a.n_embd) ye[uint(c + t) * a.n_embd + row0 + 1u] = ew * v1;
        }
    }
}

template <int F, int LPR, int SG, int NR>
kernel void fnx_moe_down1_t(device const uchar* W0  [[buffer(0)]],
                            device const float* h   [[buffer(1)]],
                            device float* ye        [[buffer(2)]],
                            device const int* plan  [[buffer(3)]],
                            constant FnxMoeArgs& a  [[buffer(4)]],
                            device const uint* smap [[buffer(5), function_constant(kArena)]],
                            device const uchar* W1  [[buffer(6), function_constant(kArena)]],
                            device const uchar* W2  [[buffer(7), function_constant(kArena)]],
                            device const uchar* W3  [[buffer(8), function_constant(kArena)]],
                            uint3 tg    [[threadgroup_position_in_grid]],
                            ushort sg   [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const uint li = lane % uint(LPR);
    const uint base_r = (tg.x * uint(SG) + uint(sg)) * uint(RG) + (lane / uint(LPR));
    const ulong ex = ulong(plan[P_GEXP + g]);
    const int c = plan[P_GSTART + g];
    device const uchar* E = kArena ? fnx_arena_slot(smap[ex], W0, W1, W2, W3) : (W0 + ex * a.d_stride);
    if (F == FNX_Q4_K || F == FNX_Q5_K) {
        device const uchar* d0 = E + a.down_off + ulong(min(base_r, a.n_embd - 1u)) * a.d_row;
        fnx_moe_dn_k_h2<F, LPR, 1>(d0, h, ye, plan, c, base_r, li, a);
        return;
    }
    if (NR == 2) {
        const uint row0 = base_r * 2u;
        device const uchar* d0 = E + a.down_off + ulong(min(row0,      a.n_embd - 1u)) * a.d_row;
        device const uchar* d1 = E + a.down_off + ulong(min(row0 + 1u, a.n_embd - 1u)) * a.d_row;
        fnx_dn_l1_2r_body<F, LPR, 1>(d0, d1, h, ye, plan, c, row0, li, a, tab);
    } else {
        device const uchar* d0 = E + a.down_off + ulong(min(base_r, a.n_embd - 1u)) * a.d_row;
        fnx_dn_l1_1r_body<F, LPR, 1>(d0, h, ye, plan, c, base_r, li, a, tab);
    }
}

template <int F, int LPR, int SG, int NR>
kernel void fnx_moe_down_t(device const uchar* W0  [[buffer(0)]],
                           device const float* h   [[buffer(1)]],
                           device float* ye        [[buffer(2)]],
                           device const int* plan  [[buffer(3)]],
                           constant FnxMoeArgs& a  [[buffer(4)]],
                           device const uint* smap [[buffer(5), function_constant(kArena)]],
                           device const uchar* W1  [[buffer(6), function_constant(kArena)]],
                           device const uchar* W2  [[buffer(7), function_constant(kArena)]],
                           device const uchar* W3  [[buffer(8), function_constant(kArena)]],
                           uint3 tg    [[threadgroup_position_in_grid]],
                           ushort sg   [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    threadgroup float4 xs[(NR == 1 && F != FNX_Q4_K && F != FNX_Q5_K) ? 2 * 64 : 1];
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const uint li = lane % uint(LPR);
    const uint base_r = (tg.x * uint(SG) + uint(sg)) * uint(RG) + (lane / uint(LPR));
    const ulong ex = ulong(plan[P_GEXP + g]);
    const int c = plan[P_GSTART + g];
    const int ne = plan[P_GSTART + g + 1] - c;
    device const uchar* E = kArena ? fnx_arena_slot(smap[ex], W0, W1, W2, W3) : (W0 + ex * a.d_stride);
    if (F == FNX_Q4_K || F == FNX_Q5_K) {
        device const uchar* d0 = E + a.down_off + ulong(min(base_r, a.n_embd - 1u)) * a.d_row;
        if (ne == 1) {
            fnx_moe_dn_k_h2<F, LPR, 1>(d0, h, ye, plan, c, base_r, li, a);
            return;
        }
        for (int k = 0; k < ne; k += 2) {
            if (ne - k >= 2) fnx_moe_dn_k_h2<F, LPR, 2>(d0, h, ye, plan, c + k, base_r, li, a);
            else             fnx_moe_dn_k_h2<F, LPR, 1>(d0, h, ye, plan, c + k, base_r, li, a);
        }
        return;
    }
    if (NR == 2) {
        const uint row0 = base_r * 2u;
        device const uchar* d0 = E + a.down_off + ulong(min(row0,      a.n_embd - 1u)) * a.d_row;
        device const uchar* d1 = E + a.down_off + ulong(min(row0 + 1u, a.n_embd - 1u)) * a.d_row;
        if (ne == 1) {
            fnx_dn_l1_2r_body<F, LPR, 1>(d0, d1, h, ye, plan, c, row0, li, a, tab);
            return;
        }
        for (int k = 0; k < ne; k += 2) {
            if (ne - k >= 2) fnx_dn_l1_2r_body<F, LPR, 2>(d0, d1, h, ye, plan, c + k, row0, li, a, tab);
            else             fnx_dn_l1_2r_body<F, LPR, 1>(d0, d1, h, ye, plan, c + k, row0, li, a, tab);
        }
    } else {
        device const uchar* d0 = E + a.down_off + ulong(min(base_r, a.n_embd - 1u)) * a.d_row;
        if (ne == 1) {
            fnx_dn_l1_1r_body<F, LPR, 1>(d0, h, ye, plan, c, base_r, li, a, tab);
            return;
        }
        for (int k = 0; k < ne; k += 2) {
            if (ne - k >= 2) fnx_dn_tg_body<F, LPR, SG, 2>(d0, h, ye, plan, c + k, base_r, li, tid, a, xs, tab);
            else             fnx_dn_l1_1r_body<F, LPR, 1>(d0, h, ye, plan, c + k, base_r, li, a, tab);
        }
    }
}

// MoE gate/up instantiations (16 rows/TG: LPR=16 matches 16x16=256 superblock coalescing! Direct-L1 for M=1!)
#define FNX_GU_INST(NAME, F) \
    template [[host_name("fnx_moe_gu1_" #NAME)]] kernel decltype(fnx_moe_gu1_t<F, 16, 8>) fnx_moe_gu1_t<F, 16, 8>; \
    template [[host_name("fnx_moe_gu_" #NAME)]]  kernel decltype(fnx_moe_gu_t<F, 16, 8>)  fnx_moe_gu_t<F, 16, 8>;
FNX_GU_INST(iq2_xxs, FNX_IQ2_XXS)
FNX_GU_INST(iq2_xs,  FNX_IQ2_XS)
FNX_GU_INST(iq2_s,   FNX_IQ2_S)
FNX_GU_INST(iq3_xxs, FNX_IQ3_XXS)
FNX_GU_INST(iq3_s,   FNX_IQ3_S)
FNX_GU_INST(q2_0,    FNX_Q2_0)
FNX_GU_INST(q2_k,    FNX_Q2_K)
FNX_GU_INST(q3_k,    FNX_Q3_K)
FNX_GU_INST(iq4_nl,  FNX_IQ4_NL)
FNX_GU_INST(iq4_xs,  FNX_IQ4_XS)
FNX_GU_INST(q4_k,    FNX_Q4_K)
FNX_GU_INST(q5_k,    FNX_Q5_K)
FNX_GU_INST(q6_k,    FNX_Q6_K)
FNX_GU_INST(q8_0,    FNX_Q8_0)
FNX_GU_INST(q4_0,    FNX_Q4_0)
FNX_GU_INST(q4_1,    FNX_Q4_1)
FNX_GU_INST(q5_0,    FNX_Q5_0)
FNX_GU_INST(q5_1,    FNX_Q5_1)
FNX_GU_INST(bf16,    FNX_BF16)
FNX_GU_INST(f16,     FNX_F16)
FNX_GU_INST(f32,     FNX_F32)

// MoE down instantiations (256 threads/TG: Q2_0 -> LPR=8, NR=2 = 64 rows/TG; IQ4_NL/Q2_K/Q3_K/IQ* -> LPR=8, NR=1 = 32 rows/TG!)
#define FNX_DN_INST(NAME, F, L, S, R) \
    template [[host_name("fnx_moe_down1_" #NAME)]] kernel decltype(fnx_moe_down1_t<F, L, S, R>) fnx_moe_down1_t<F, L, S, R>; \
    template [[host_name("fnx_moe_down_" #NAME)]]  kernel decltype(fnx_moe_down_t<F, L, S, R>)  fnx_moe_down_t<F, L, S, R>;
FNX_DN_INST(iq2_xxs, FNX_IQ2_XXS, 8, 8, 1)
FNX_DN_INST(iq2_xs,  FNX_IQ2_XS,  8, 8, 1)
FNX_DN_INST(iq2_s,   FNX_IQ2_S,   8, 8, 1)
FNX_DN_INST(iq3_xxs, FNX_IQ3_XXS, 8, 8, 1)
FNX_DN_INST(iq3_s,   FNX_IQ3_S,   8, 8, 1)
FNX_DN_INST(q2_0,    FNX_Q2_0,    8, 8, 2)
FNX_DN_INST(q2_k,    FNX_Q2_K,    8, 8, 1)
FNX_DN_INST(q3_k,    FNX_Q3_K,    8, 8, 1)
FNX_DN_INST(iq4_nl,  FNX_IQ4_NL,  8, 8, 1)
FNX_DN_INST(iq4_xs,  FNX_IQ4_XS,  8, 8, 1)
FNX_DN_INST(q4_k,    FNX_Q4_K,    8, 8, 1)
FNX_DN_INST(q5_k,    FNX_Q5_K,    8, 8, 1)
FNX_DN_INST(q6_k,    FNX_Q6_K,    8, 8, 1)
FNX_DN_INST(q8_0,    FNX_Q8_0,    8, 8, 2)
FNX_DN_INST(q4_0,    FNX_Q4_0,    8, 8, 2)
FNX_DN_INST(q4_1,    FNX_Q4_1,    8, 8, 2)
FNX_DN_INST(q5_0,    FNX_Q5_0,    8, 8, 2)
FNX_DN_INST(q5_1,    FNX_Q5_1,    8, 8, 2)
FNX_DN_INST(bf16,    FNX_BF16,    8, 8, 2)
FNX_DN_INST(f16,     FNX_F16,     8, 8, 2)
FNX_DN_INST(f32,     FNX_F32,     8, 8, 2)

// MoE combine + shared expert (batched loads for low latency, 256 threads/TG)
kernel void fnx_moe_combine(device const float* ye         [[buffer(0)]],
                            device const int* plan         [[buffer(1)]],
                            device const float* ysh        [[buffer(2)]],
                            device const float* sg_gate    [[buffer(3)]],
                            device float* bo               [[buffer(4)]],
                            constant FnxMoeArgs& a         [[buffer(5)]],
                            uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd;
    const uint k = gid % a.n_embd;
    if (t >= a.n_tok) return;
    float s = 0.0f;
    for (uint j = 0; j < a.topk; ++j) s += ye[uint(plan[P_TOKENT + t * a.topk + j]) * a.n_embd + k];
    const float gs = 1.0f / (1.0f + exp(-sg_gate[t]));
    bo[gid] = fma(gs, ysh[gid], s);
}

// Fused MoE combine + next-layer gr_norm (eliminates buf_bo_ round-trip + 40 combine dispatches/barriers per token!)
// Pack topk into a.apply (always >= 1). Grid: (hc, n_tok, 1), TG: 256 threads.
kernel void fnx_moe_combine_gr_norm(device float* R            [[buffer(0)]],
                                    device const float* ye     [[buffer(1)]],
                                    device const int* plan     [[buffer(2)]],
                                    device const float* ysh    [[buffer(3)]],
                                    device const float* sg_gate [[buffer(4)]],
                                    device const float* inj    [[buffer(5)]],
                                    device const float* wn     [[buffer(6)]],
                                    device float* xn           [[buffer(7)]],
                                    device half* xnh           [[buffer(8)]],
                                    constant FnxGrArgs& a      [[buffer(9)]],
                                    uint3 tg    [[threadgroup_position_in_grid]],
                                    ushort tid  [[thread_index_in_threadgroup]],
                                    ushort sg   [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup uint eidx[16];
    const uint c = tg.x, t = tg.y, n = a.n_embd, topk = a.apply;
    if (tid < topk && tid < 16u) {
        eidx[tid] = uint(plan[P_TOKENT + t * topk + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* r = R + (t * a.hc + c) * n;
    device const float* w = wn + c * n;
    device float* o  = xn  + (t * a.hc + c) * n;
    device half*  oh = xnh + (t * a.hc + c) * n;
    const float g  = 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc)));
    const float gs = 1.0f / (1.0f + exp(-sg_gate[t]));

    if (n == 2048u) {
        device float4* r4 = (device float4*)r;
        device const float4* w4 = (device const float4*)w;
        device const float4* ye4 = (device const float4*)ye;
        device const float4* ys4 = (device const float4*)(ysh + t * 2048u);
        device float4* o4 = (device float4*)o;
        device half4* oh4 = (device half4*)oh;
        float4 b0 = ys4[tid] * gs;
        float4 b1 = ys4[tid + 256u] * gs;
        for (uint j = 0u; j < topk; ++j) {
            const uint base4 = eidx[j] * 512u;
            b0 += ye4[base4 + tid];
            b1 += ye4[base4 + tid + 256u];
        }
        const float4 rv0 = fma(b0, g, r4[tid]);
        const float4 rv1 = fma(b1, g, r4[tid + 256u]);
        const float4 wv0 = w4[tid], wv1 = w4[tid + 256u];
        r4[tid]        = rv0;
        r4[tid + 256u] = rv1;
        float ss = simd_sum(dot(rv0, rv0) + dot(rv1, rv1));
        if (lane == 0) part[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[i];
        const float rs = rsqrt(tot / 2048.0f + a.eps);
        const float4 v0 = rv0 * wv0 * rs;
        const float4 v1 = rv1 * wv1 * rs;
        if ((a.skip_xn & 1u) == 0u) { o4[tid] = v0; o4[tid + 256u] = v1; }
        if ((a.skip_xn & 2u) == 0u) {
            oh4[tid]        = half4(clamp(v0, -65500.0f, 65500.0f));
            oh4[tid + 256u] = half4(clamp(v1, -65500.0f, 65500.0f));
        }
        return;
    }

    // General path (including H=2560 Flash-Next)
    float ss = 0.0f;
    for (uint i = uint(tid); i < n; i += 256u) {
        float s = 0.0f;
        for (uint j = 0u; j < topk; ++j) s += ye[eidx[j] * n + i];
        const float bo = fma(gs, ysh[t * n + i], s);
        const float v = fma(bo, g, r[i]);
        r[i] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    for (uint i = uint(tid); i < n; i += 256u) {
        const float v = r[i] * w[i] * rs;
        if ((a.skip_xn & 1u) == 0u) o[i] = v;
        if ((a.skip_xn & 2u) == 0u) oh[i] = half(clamp(v, -65500.0f, 65500.0f));
    }
}

// Fused M=1 Shared-Expert Gate+Up+SwiGLU + 1-row gate_inp scalar dot (4 dispatches -> 1, 65 TGs saturating 32 cores!)
struct FnxShexpGuArgs {
    uint n_embd;
    uint n_ff;
    uint gu_row;
    uint sg_type; // 0 = F32, 1 = BF16, 2 = Q8_0
};

template <int F>
kernel void fnx_shexp_gu1_t(device const uchar* w_gate [[buffer(0)]],
                            device const uchar* w_up   [[buffer(1)]],
                            device const uchar* w_sg   [[buffer(2)]],
                            device const float* x      [[buffer(3)]],
                            device float* sh_h         [[buffer(4)]],
                            device float* sh_sg        [[buffer(5)]],
                            constant FnxShexpGuArgs& a [[buffer(6)]],
                            uint3 tg    [[threadgroup_position_in_grid]],
                            ushort sg   [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid  [[thread_index_in_threadgroup]]) {
    const uint n_gu_tg = (a.n_ff + 7u) >> 3;
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (tg.x >= n_gu_tg) {
        if (sg > 0u) return;
        const FnxXStrided xa{x, a.n_embd};
        float acc[1] = {0.0f};
        if (a.sg_type == 1u) {
            const int U = int(a.n_embd) / 16;
            for (int u = int(lane); u < U; u += 32) FnxDec<FNX_BF16>::template dot_acc<1>(w_sg, u, xa, uint(u * 16), acc, tab);
        } else if (a.sg_type == 0u) {
            const uint n4 = a.n_embd >> 2;
            device const float4* w4 = (device const float4*)w_sg;
            device const float4* x4 = (device const float4*)x;
            float s0 = 0.0f;
            for (uint k4 = uint(lane); k4 < n4; k4 += 32u) s0 += dot(w4[k4], x4[k4]);
            acc[0] = s0;
        } else {
            const uint nb = a.n_embd >> 5;
            const uint ix = uint(lane) >> 2, il = uint(lane) & 3u;
            float s0 = 0.0f;
            for (uint ib = ix; ib < nb; ib += 8u) {
                const uint k = ib * 32u + il * 8u;
                s0 += fnx_q8_dot8(w_sg + ulong(ib) * 34ul, il, *(device const float4*)(x + k), *(device const float4*)(x + k + 4u));
            }
            acc[0] = s0;
        }
        const float v = simd_sum(acc[0]);
        if (lane == 0) sh_sg[0] = v;
        return;
    }

    if (F == FNX_Q8_0) {
        // Coalesced 4-thread/block Q8_0 fused shexp gate+up+SwiGLU: 2 rows/SG x 4 SGs = 8 rows/TG, reads x ONCE for 4 blocks!
        const uint row0 = (tg.x * 4u + uint(sg)) * 2u;
        if (row0 >= a.n_ff) return;
        const uint row1 = min(row0 + 1u, a.n_ff - 1u);
        const uint nb = a.n_embd >> 5;
        const uint ix = uint(lane) >> 2;
        const uint il = uint(lane) & 3u;
        device const uchar* g0 = w_gate + ulong(row0) * ulong(a.gu_row);
        device const uchar* u0 = w_up   + ulong(row0) * ulong(a.gu_row);
        device const uchar* g1 = w_gate + ulong(row1) * ulong(a.gu_row);
        device const uchar* u1 = w_up   + ulong(row1) * ulong(a.gu_row);
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint ib = ix; ib < nb; ib += 8u) {
            const uint k = ib * 32u + il * 8u;
            const float4 yl0 = *(device const float4*)(x + k);
            const float4 yl1 = *(device const float4*)(x + k + 4u);
            const ulong off = ulong(ib) * 34ul;
            ag0 += fnx_q8_dot8(g0 + off, il, yl0, yl1);
            au0 += fnx_q8_dot8(u0 + off, il, yl0, yl1);
            ag1 += fnx_q8_dot8(g1 + off, il, yl0, yl1);
            au1 += fnx_q8_dot8(u1 + off, il, yl0, yl1);
        }
        const float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        const float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0) {
            sh_h[row0] = (gv0 / (1.0f + exp(-gv0))) * uv0;
            if (row0 + 1u < a.n_ff) sh_h[row0 + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1;
        }
        return;
    }

    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint row = (tg.x * 4u + uint(sg)) * 2u + (uint(lane) >> 4);
    const uint li  = uint(lane) & 15u;
    if (row >= a.n_ff) return;
    constexpr int UNIT = FnxFmt<F>::UNIT;
    device const uchar* g0 = w_gate + ulong(row) * ulong(a.gu_row);
    device const uchar* u0 = w_up   + ulong(row) * ulong(a.gu_row);
    float ag[1] = {0.0f}, au[1] = {0.0f};
    const FnxXStrided xa{x, a.n_embd};
    const int U = int(a.n_embd) / UNIT;
    for (int u = int(li); u < U; u += 16) {
        FnxDec<F>::template dot_acc<1>(g0, u, xa, uint(u * UNIT), ag, tab);
        FnxDec<F>::template dot_acc<1>(u0, u, xa, uint(u * UNIT), au, tab);
    }
    const float gv = lane_sum<16>(ag[0]);
    const float uv = lane_sum<16>(au[0]);
    if (li == 0) sh_h[row] = (gv / (1.0f + exp(-gv))) * uv;
}

#define FNX_SHEXP_GU1_INST(NAME, F) \
    template [[host_name("fnx_shexp_gu1_" #NAME)]] kernel decltype(fnx_shexp_gu1_t<F>) fnx_shexp_gu1_t<F>;
FNX_SHEXP_GU1_INST(q8_0,   FNX_Q8_0)
FNX_SHEXP_GU1_INST(bf16,   FNX_BF16)
FNX_SHEXP_GU1_INST(f16,    FNX_F16)
FNX_SHEXP_GU1_INST(f32,    FNX_F32)
FNX_SHEXP_GU1_INST(q4_0,   FNX_Q4_0)
FNX_SHEXP_GU1_INST(q4_1,   FNX_Q4_1)
FNX_SHEXP_GU1_INST(q2_k,   FNX_Q2_K)
FNX_SHEXP_GU1_INST(q3_k,   FNX_Q3_K)
FNX_SHEXP_GU1_INST(q4_k,   FNX_Q4_K)
FNX_SHEXP_GU1_INST(q5_k,   FNX_Q5_K)
FNX_SHEXP_GU1_INST(q6_k,   FNX_Q6_K)
FNX_SHEXP_GU1_INST(iq4_nl, FNX_IQ4_NL)
FNX_SHEXP_GU1_INST(iq4_xs, FNX_IQ4_XS)
FNX_SHEXP_GU1_INST(iq3_s,  FNX_IQ3_S)

// =================================================================================================
// PLE (Per-Layer Embeddings N-Gram Block, between layer 0 and layer 1)
// =================================================================================================
struct FnxPleArgs {
    uint n_embd;
    uint hc;
    float eps;
    uint pad;
};

static inline float ple_tg_sum(float v, threadgroup float* part, ushort sg, ushort lane) {
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) t += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

kernel void fnx_ple_gnorm(device const float* x  [[buffer(0)]],
                          device const float* w  [[buffer(1)]],
                          device float* y        [[buffer(2)]],
                          constant FnxPleArgs& a [[buffer(3)]],
                          uint3 tg    [[threadgroup_position_in_grid]],
                          ushort tid  [[thread_index_in_threadgroup]],
                          ushort sg   [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device const float* xc = x + (t * a.hc + c) * n;
    float ss = 0.0f;
    for (uint d = tid; d < n; d += 256u) ss = fma(xc[d], xc[d], ss);
    const float mean = ple_tg_sum(ss, part, sg, lane) / float(n);
    const float scale = rsqrt(mean + a.eps);
    device float* yc = y + (t * a.hc + c) * n;
    for (uint d = tid; d < n; d += 256u) yc[d] = xc[d] * scale * w[c * n + d];
}

kernel void fnx_ple_gate_norm(device const float* key    [[buffer(0)]],
                              device const float* query  [[buffer(1)]],
                              device const float* value  [[buffer(2)]],
                              device const float* w_conv [[buffer(3)]],
                              device float* gated        [[buffer(4)]],
                              device float* norm_w       [[buffer(5)]],
                              constant FnxPleArgs& a     [[buffer(6)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort tid  [[thread_index_in_threadgroup]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    const uint row = (t * a.hc + c) * n;
    float acc = 0.0f;
    for (uint d = tid; d < n; d += 256u) acc = fma(key[row + d], query[row + d], acc);
    const float s = ple_tg_sum(acc, part, sg, lane) * (1.0f / sqrt(float(n)));
    const float mag = sqrt(max(fabs(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float gate = 1.0f / (1.0f + exp(-(sgn * mag)));
    float ss = 0.0f;
    for (uint d = tid; d < n; d += 256u) {
        const float g = value[t * n + d] * gate;
        gated[row + d] = g;
        ss = fma(g, g, ss);
    }
    const float mean = ple_tg_sum(ss, part, sg, lane) / float(n);
    const float scale = rsqrt(mean + a.eps);
    for (uint d = tid; d < n; d += 256u) norm_w[row + d] = gated[row + d] * scale * w_conv[c * n + d];
}

kernel void fnx_ple_conv_add(device const float* hist   [[buffer(0)]],
                             device const float* norm_w [[buffer(1)]],
                             device const half* kw      [[buffer(2)]],
                             device const float* gated  [[buffer(3)]],
                             device float* R            [[buffer(4)]],
                             constant FnxPleArgs& a     [[buffer(5)]],
                             uint3 tg   [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
    const uint ch = tg.x * 256u + uint(tid);
    const uint t = tg.y;
    const uint hcd = a.hc * a.n_embd;
    if (ch >= hcd) return;
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const int p = int(t) - (3 - k) * 3;
        const float v = (p >= 0) ? norm_w[uint(p) * hcd + ch] : hist[uint(9 + p) + 9u * ch];
        acc = fma(float(kw[uint(k) + 4u * ch]), v, acc);
    }
    const float conv = acc / (1.0f + exp(-acc));
    device float* r = R + t * hcd;
    r[ch] = r[ch] + gated[t * hcd + ch] + conv;
}

// =================================================================================================
// Argmax (Zero-copy GPU argmax over vocab) & DFlash2 Hidden-State Tap
// =================================================================================================
struct FnxArgmaxArgs {
    uint vocab_size;
    uint n_parts;
};

kernel void fnx_argmax_part(device const float* logits [[buffer(0)]],
                            device float* part_val     [[buffer(1)]],
                            device uint* part_idx      [[buffer(2)]],
                            constant FnxArgmaxArgs& a  [[buffer(3)]],
                            uint3 tg    [[threadgroup_position_in_grid]],
                            ushort tid  [[thread_index_in_threadgroup]],
                            ushort sg   [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    const uint t = tg.y, p = tg.x;
    device const float* row = logits + t * a.vocab_size;
    float best = -INFINITY;
    uint  bidx = 0u;
    const uint stride = a.n_parts * 256u;
    for (uint i = p * 256u + tid; i < a.vocab_size; i += stride) {
        const float v = row[i];
        if (v > best) { best = v; bidx = i; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(best, o);
        const uint  oi = simd_shuffle_xor(bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { sv[sg] = best; si[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mb = sv[0]; uint mi = si[0];
        for (int i = 1; i < 8; ++i) {
            if (sv[i] > mb || (sv[i] == mb && si[i] < mi)) { mb = sv[i]; mi = si[i]; }
        }
        part_val[t * a.n_parts + p] = mb;
        part_idx[t * a.n_parts + p] = mi;
    }
}

kernel void fnx_argmax_final(device const float* part_val [[buffer(0)]],
                             device const uint* part_idx  [[buffer(1)]],
                             device int* out_tok          [[buffer(2)]],
                             constant FnxArgmaxArgs& a    [[buffer(3)]],
                             uint3 tg    [[threadgroup_position_in_grid]],
                             ushort tid  [[thread_index_in_threadgroup]],
                             ushort sg   [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    const uint t = tg.x;
    float best = -INFINITY;
    uint  bidx = 0u;
    for (uint i = tid; i < a.n_parts; i += 256u) {
        const float v = part_val[t * a.n_parts + i];
        const uint  id = part_idx[t * a.n_parts + i];
        if (v > best || (v == best && id < bidx)) { best = v; bidx = id; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(best, o);
        const uint  oi = simd_shuffle_xor(bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    if (lane == 0) { sv[sg] = best; si[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mb = sv[0]; uint mi = si[0];
        for (int i = 1; i < 8; ++i) {
            if (sv[i] > mb || (sv[i] == mb && si[i] < mi)) { mb = sv[i]; mi = si[i]; }
        }
        out_tok[t] = int(mi);
    }
}

// DFlash2 tap capture: out[t][slot][d] = mean_c(R[t][c][d] + bo[t][d] * 2*sigmoid(inj[t][c]/hc))
struct FnxTapArgs {
    uint n_embd;
    uint hc;
    uint n_taps;
    uint tap_slot;
};

kernel void fnx_df2_tap(device const float* R   [[buffer(0)]],
                        device const float* bo  [[buffer(1)]],
                        device const float* inj [[buffer(2)]],
                        device float* out       [[buffer(3)]],
                        constant FnxTapArgs& a  [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= a.n_embd) return;
    const float b = bo[t * a.n_embd + d];
    float s = 0.0f;
    for (uint c = 0; c < a.hc; ++c) {
        const float g = 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc)));
        s += fma(b, g, R[(t * a.hc + c) * a.n_embd + d]);
    }
    out[(t * a.n_taps + a.tap_slot) * a.n_embd + d] = s / float(a.hc);
}

// =================================================================================================
// Fast Chunked Prefill (PF = 64 tokens):
//   1. Universal Apple7 simdgroup_half8x8 MMA GEMM (BN=32, BM=64, BK=64, SG=4) for all 17 GGML types
//   2. mHC prefill epilogues (gr_silu_pf & gr_mix_pf) reusing MMA GEMM for w_down & w_up
//   3. Grouped MoE Prefill (up to PF=64 tokens, 640 routed entries, 512 experts, NE=4 reuse!)
// =================================================================================================
template <int F>
kernel void fnx_gemm_pf_t(device const uchar* W        [[buffer(0)]],
                          device const float* x        [[buffer(1)]],
                          device float* y              [[buffer(2)]],
                          constant FnxGemvArgs& a      [[buffer(3)]],
                          uint3 tg    [[threadgroup_position_in_grid]],
                          ushort sg   [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr uint K_STRIDE = 72u; // 64 + 8 half padding -> zero bank conflicts in simdgroup_load!
    threadgroup half ws[32u * K_STRIDE];
    threadgroup half xs[64u * K_STRIDE];
    threadgroup float cs[4][64];
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint m0 = tg.y * 64u;
    const uint n_f4 = a.n_in >> 2;
    const uint sg_r = uint(sg) >> 1; // 0..1 -> 16 output rows per SG
    const uint sg_c = uint(sg) & 1u; // 0..1 -> 32 token cols per SG

    // Precompute per-thread weight row pointer
    const uint wr_u32 = uint(tid) >> 1; // 0..31 (used when tid < 64 for UNIT=32)
    const uint wl_u32 = uint(tid) & 1u; // 0..1
    const uint wr_u16 = uint(tid) >> 2; // 0..31 (used by all 128 threads for UNIT=16)
    const uint wl_u16 = uint(tid) & 3u; // 0..3
    const uint wr = (UNIT == 32) ? min(wr_u32, 31u) : wr_u16;
    const uint row = tg.x * 32u + wr;
    device const uchar* rp = W + ulong(min(row, a.n_out - 1u)) * ulong(a.row_bytes);

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int ir = 0; ir < 2; ++ir)
        #pragma unroll
        for (int ic = 0; ic < 4; ++ic)
            C[ir][ic] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < a.n_in; k0 += 64u) {
        if (UNIT == 32) {
            // Overlap W dequant (SG 0..1) and X load (SG 2..3) concurrently before ONE barrier!
            if (tid < 64) {
                const uint k_off = k0 + wl_u32 * 32u;
                threadgroup half* wdst = ws + wr_u32 * K_STRIDE + wl_u32 * 32u;
                if (k_off < a.n_in) {
                    FnxDec<F>::dequant_to_tg(rp, int(k_off >> 5), wdst, tab);
                } else {
                    threadgroup half4* z = (threadgroup half4*)wdst;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) z[j] = half4(0.0h);
                }
            } else {
                const uint t64 = uint(tid) - 64u;
                #pragma unroll
                for (uint step = 0u; step < 16u; ++step) {
                    const uint i = step * 64u + t64; // 0..1023
                    const uint c = i >> 4;           // 0..63
                    const uint j = i & 15u;          // 0..15 (16 float4 = 64 elems)
                    const uint cc = min(m0 + c, a.n_tok - 1u);
                    const uint kf4 = (k0 >> 2) + j;
                    const half4 v = (kf4 < n_f4)
                        ? half4(clamp(*(device const float4*)(x + cc * a.x_stride + kf4 * 4u), -65500.0f, 65500.0f))
                        : half4(0.0h);
                    *(threadgroup half4*)(xs + c * K_STRIDE + j * 4u) = v;
                }
            }
        } else {
            // UNIT == 16: all 128 threads decode 1 unit of W + load 8 float4 of X
            const uint k_off = k0 + wl_u16 * 16u;
            threadgroup half* wdst = ws + wr_u16 * K_STRIDE + wl_u16 * 16u;
            if (k_off < a.n_in) {
                FnxDec<F>::dequant_to_tg(rp, int(k_off >> 4), wdst, tab);
            } else {
                threadgroup half4* z = (threadgroup half4*)wdst;
                #pragma unroll
                for (int j = 0; j < 4; ++j) z[j] = half4(0.0h);
            }
            #pragma unroll
            for (uint step = 0u; step < 8u; ++step) {
                const uint i = step * 128u + uint(tid);
                const uint c = i >> 4;
                const uint j = i & 15u;
                const uint cc = min(m0 + c, a.n_tok - 1u);
                const uint kf4 = (k0 >> 2) + j;
                const half4 v = (kf4 < n_f4)
                    ? half4(clamp(*(device const float4*)(x + cc * a.x_stride + kf4 * 4u), -65500.0f, 65500.0f))
                    : half4(0.0h);
                *(threadgroup half4*)(xs + c * K_STRIDE + j * 4u) = v;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* wa0 = ws + (sg_r * 16u + 0u) * K_STRIDE;
        threadgroup const half* wa1 = ws + (sg_r * 16u + 8u) * K_STRIDE;
        threadgroup const half* xb0 = xs + (sg_c * 32u + 0u) * K_STRIDE;
        threadgroup const half* xb1 = xs + (sg_c * 32u + 8u) * K_STRIDE;
        threadgroup const half* xb2 = xs + (sg_c * 32u + 16u) * K_STRIDE;
        threadgroup const half* xb3 = xs + (sg_c * 32u + 24u) * K_STRIDE;

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, wa0 + kk, K_STRIDE);
            simdgroup_load(A1, wa1 + kk, K_STRIDE);
            simdgroup_load(B0, xb0 + kk, K_STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, xb1 + kk, K_STRIDE, ulong2(0, 0), true);
            simdgroup_load(B2, xb2 + kk, K_STRIDE, ulong2(0, 0), true);
            simdgroup_load(B3, xb3 + kk, K_STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[0][2], A0, B2, C[0][2]);
            simdgroup_multiply_accumulate(C[0][3], A0, B3, C[0][3]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_multiply_accumulate(C[1][2], A1, B2, C[1][2]);
            simdgroup_multiply_accumulate(C[1][3], A1, B3, C[1][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int ir = 0; ir < 2; ++ir) {
        #pragma unroll
        for (int ic = 0; ic < 4; ++ic) {
            simdgroup_store(C[ir][ic], &cs[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = uint(lane); i < 64u; i += 32u) {
                const uint r = i >> 3;
                const uint t = i & 7u;
                const uint gr = tg.x * 32u + sg_r * 16u + uint(ir) * 8u + r;
                const uint gt = m0 + sg_c * 32u + uint(ic) * 8u + t;
                if (gt < a.n_tok && gr < a.n_out) {
                    y[gt * a.y_stride + gr] = cs[sg][i];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Fast FP32 -> FP16 activation conversion for Metal 4 MPP matmul2d
kernel void fnx_act_f16(device const float* x [[buffer(0)]],
                        device half* xh       [[buffer(1)]],
                        constant uint& n      [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint i4 = gid * 4u;
    if (i4 + 3u < n) {
        *(device half4*)(xh + i4) = half4(clamp(*(device const float4*)(x + i4), -65500.0f, 65500.0f));
    } else {
        for (uint i = i4; i < n; ++i) xh[i] = half(clamp(x[i], -65500.0f, 65500.0f));
    }
}

// Fast skinny-N BF16 GEMM (N <= 128: hc_inject, shexp_gate_inp, ssm_alpha/beta, indexer.k_proj)
// Launches (N, ceil(M/MT)) TGs of 256 threads -> 100% Apple7 core occupancy with ZERO dq_f16/act_f16!
template <int MT>
kernel void fnx_gemm_skinny_bf16_t(device const uchar* W   [[buffer(0)]],
                                   device const float* x   [[buffer(1)]],
                                   device float* y         [[buffer(2)]],
                                   constant FnxGemvArgs& a [[buffer(3)]],
                                   uint3 tg    [[threadgroup_position_in_grid]],
                                   ushort tid  [[thread_index_in_threadgroup]],
                                   ushort sg   [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[MT][8];
    const uint row = tg.x;
    const uint t0  = tg.y * uint(MT);
    if (row >= a.n_out || t0 >= a.n_tok) return;
    device const packed_ushort4* wp = (device const packed_ushort4*)(W + ulong(row) * ulong(a.row_bytes));
    const uint k8 = a.n_in >> 3;
    float acc[MT];
    #pragma unroll
    for (int dt = 0; dt < MT; ++dt) acc[dt] = 0.0f;
    for (uint j = uint(tid); j < k8; j += 256u) {
        const float4 w0 = as_type<float4>(uint4(ushort4(wp[j * 2u + 0u])) << 16);
        const float4 w1 = as_type<float4>(uint4(ushort4(wp[j * 2u + 1u])) << 16);
        #pragma unroll
        for (int dt = 0; dt < MT; ++dt) {
            const uint tt = min(t0 + uint(dt), a.n_tok - 1u);
            device const float4* xp = (device const float4*)(x + tt * a.x_stride + j * 8u);
            acc[dt] += dot(w0, xp[0]) + dot(w1, xp[1]);
        }
    }
    #pragma unroll
    for (int dt = 0; dt < MT; ++dt) {
        const float s = simd_sum(acc[dt]);
        if (lane == 0) part[dt][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        #pragma unroll
        for (int dt = 0; dt < MT; ++dt) {
            if (t0 + uint(dt) < a.n_tok) {
                const float tot = ((part[dt][0] + part[dt][1]) + (part[dt][2] + part[dt][3])) +
                                  ((part[dt][4] + part[dt][5]) + (part[dt][6] + part[dt][7]));
                y[(t0 + uint(dt)) * a.y_stride + row] = tot;
            }
        }
    }
}
template [[host_name("fnx_gemm_skinny1_bf16")]] kernel decltype(fnx_gemm_skinny_bf16_t<1>) fnx_gemm_skinny_bf16_t<1>;
template [[host_name("fnx_gemm_skinny4_bf16")]] kernel decltype(fnx_gemm_skinny_bf16_t<4>) fnx_gemm_skinny_bf16_t<4>;

// Fast flat 1D BF16 -> FP16 dequant (8 elems/thread, 2-byte-safe packed loads, zero TG mem)
kernel void fnx_dq_f16_bf16_flat(device const packed_ushort4* W [[buffer(0)]],
                                 device half4* Wh               [[buffer(1)]],
                                 constant uint& n8              [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= n8) return;
    Wh[gid * 2u + 0u] = half4(as_type<float4>(uint4(ushort4(W[gid * 2u + 0u])) << 16));
    Wh[gid * 2u + 1u] = half4(as_type<float4>(uint4(ushort4(W[gid * 2u + 1u])) << 16));
}

// Fast coalesced flat 1D Q8_0 -> FP16 dequant (8 threads per 32-elem Q8_0 block -> 100% coalesced half4 stores!)
kernel void fnx_dq_f16_q8_0_flat(device const uchar* W [[buffer(0)]],
                                 device half4* Wh      [[buffer(1)]],
                                 constant uint& n4     [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= n4) return;
    const uint blk_id = gid >> 3;
    const uint sub    = gid & 7u;
    device const uchar* blk = W + ulong(blk_id) * 34ul;
    const half d = *(device const half*)blk;
    device const ushort* qs = (device const ushort*)(blk + 2u + sub * 4u);
    const uint w = uint(qs[0]) | (uint(qs[1]) << 16);
    Wh[gid] = half4(as_type<char4>(w)) * d;
}

// Flat coalesced Q4_K -> FP16 dequant (8 threads per 256-elem 144B block, reads each block ONCE -> 320+ GB/s!)
kernel void fnx_dq_f16_q4_k_flat(device const uchar* W [[buffer(0)]],
                                 device half4* Wh      [[buffer(1)]],
                                 constant uint& n_th   [[buffer(2)]], // n_blocks * 8
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= n_th) return;
    const uint blk_id = gid >> 3;
    const uint il     = gid & 7u;
    device const uchar* b = W + ulong(blk_id) * 144ul;
    const half2 dd = *(device const half2*)b;
    const float d  = float(dd.x);
    const float dm = float(dd.y);
    device const uint* sp = (device const uint*)(b + 4);
    const uint sc0 = sp[0], sc1 = sp[1], sc2 = sp[2];
    const ulong base4 = ulong(blk_id) * 64ul;
    #pragma unroll
    for (uint grp = 0u; grp < 4u; ++grp) {
        const uint q4 = *(device const uint*)(b + 16u + (grp << 5) + (il << 2));
        const uint sb_lo = grp << 1;
        const uint sb_hi = sb_lo + 1u;
        const uchar4 lo = as_type<uchar4>(q4 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((q4 >> 4) & 0x0F0F0F0Fu);
        uint s_lo, m_lo, s_hi, m_hi;
        if (grp < 2u) {
            const uint sh0 = sb_lo << 3;
            const uint sh1 = sb_hi << 3;
            s_lo = (sc0 >> sh0) & 63u; m_lo = (sc1 >> sh0) & 63u;
            s_hi = (sc0 >> sh1) & 63u; m_hi = (sc1 >> sh1) & 63u;
        } else {
            const uint k0 = (sb_lo - 4u) << 3;
            const uint k1 = (sb_hi - 4u) << 3;
            s_lo = ((sc2 >> k0) & 15u) | (((sc0 >> (k0 + 6u)) & 3u) << 4);
            m_lo = ((sc2 >> (k0 + 4u)) & 15u) | (((sc1 >> (k0 + 6u)) & 3u) << 4);
            s_hi = ((sc2 >> k1) & 15u) | (((sc0 >> (k1 + 6u)) & 3u) << 4);
            m_hi = ((sc2 >> (k1 + 4u)) & 15u) | (((sc1 >> (k1 + 6u)) & 3u) << 4);
        }
        Wh[base4 + ulong(sb_lo) * 8ul + il] = half4(fma(float4(lo), d * float(s_lo), -(dm * float(m_lo))));
        Wh[base4 + ulong(sb_hi) * 8ul + il] = half4(fma(float4(hi), d * float(s_hi), -(dm * float(m_hi))));
    }
}

// Flat coalesced Q5_K -> FP16 dequant (8 threads per 256-elem block, reads each 176B block ONCE -> 320+ GB/s!)
kernel void fnx_dq_f16_q5_k_flat(device const uchar* W [[buffer(0)]],
                                 device half4* Wh      [[buffer(1)]],
                                 constant uint& n_th   [[buffer(2)]], // n_blocks * 8
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= n_th) return;
    const uint blk_id = gid >> 3;
    const uint il     = gid & 7u;
    device const uchar* b = W + ulong(blk_id) * 176ul;
    const half2 dd = *(device const half2*)b;
    const float d  = float(dd.x);
    const float dm = float(dd.y);
    device const uint* sp = (device const uint*)(b + 4);
    const uint sc0 = sp[0], sc1 = sp[1], sc2 = sp[2];
    const uint h4  = *(device const uint*)(b + 16u + (il << 2));
    const ulong base4 = ulong(blk_id) * 64ul;
    #pragma unroll
    for (uint grp = 0u; grp < 4u; ++grp) {
        const uint q4 = *(device const uint*)(b + 48u + (grp << 5) + (il << 2));
        const uint sb_lo = grp << 1;
        const uint sb_hi = sb_lo + 1u;
        const uchar4 lo = as_type<uchar4>(q4 & 0x0F0F0F0Fu) | (as_type<uchar4>((h4 >> sb_lo) & 0x01010101u) << 4);
        const uchar4 hi = as_type<uchar4>((q4 >> 4) & 0x0F0F0F0Fu) | (as_type<uchar4>((h4 >> sb_hi) & 0x01010101u) << 4);
        uint s_lo, m_lo, s_hi, m_hi;
        if (grp < 2u) {
            const uint sh0 = sb_lo << 3;
            const uint sh1 = sb_hi << 3;
            s_lo = (sc0 >> sh0) & 63u; m_lo = (sc1 >> sh0) & 63u;
            s_hi = (sc0 >> sh1) & 63u; m_hi = (sc1 >> sh1) & 63u;
        } else {
            const uint k0 = (sb_lo - 4u) << 3;
            const uint k1 = (sb_hi - 4u) << 3;
            s_lo = ((sc2 >> k0) & 15u) | (((sc0 >> (k0 + 6u)) & 3u) << 4);
            m_lo = ((sc2 >> (k0 + 4u)) & 15u) | (((sc1 >> (k0 + 6u)) & 3u) << 4);
            s_hi = ((sc2 >> k1) & 15u) | (((sc0 >> (k1 + 6u)) & 3u) << 4);
            m_hi = ((sc2 >> (k1 + 4u)) & 15u) | (((sc1 >> (k1 + 6u)) & 3u) << 4);
        }
        Wh[base4 + ulong(sb_lo) * 8ul + il] = half4(fma(float4(lo), d * float(s_lo), -(dm * float(m_lo))));
        Wh[base4 + ulong(sb_hi) * 8ul + il] = half4(fma(float4(hi), d * float(s_hi), -(dm * float(m_hi))));
    }
}

// Flat coalesced Q6_K -> FP16 dequant (16 threads per 256-elem 210B block, 16 elems/thread, ZERO TGSRAM/barriers!)
kernel void fnx_dq_f16_q6_k_flat(device const uchar* W [[buffer(0)]],
                                 device half4* Wh      [[buffer(1)]],
                                 constant uint& n_th   [[buffer(2)]], // n_blocks * 16
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= n_th) return;
    const uint blk_id = gid >> 4;
    const uint il     = gid & 15u; // 0..15 (16-elem sub-block with 1 scale!)
    device const uchar* b = W + ulong(blk_id) * 210ul;
    const uint ui     = il >> 1;
    const uint half16 = il & 1u;
    const uint h      = ui >> 2;
    const uint qid    = ui & 3u;
    device const ushort* ql = (device const ushort*)(b + 64u * h + ((qid & 1u) ? 32u : 0u) + 16u * half16);
    device const ushort* qh = (device const ushort*)(b + 128u + 32u * h + 16u * half16);
    const half ds = half(float(*(device const half*)(b + 208)) * float(((device const char*)(b + 192))[il]));
    const uint ql_shr = (qid >= 2u) ? 4u : 0u;
    const uint qh_shr = 2u * qid;
    const ulong dst_base = ulong(blk_id) * 64ul + ulong(il) * 4ul;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint ql4 = uint(ql[2u * j]) | (uint(ql[2u * j + 1u]) << 16);
        const uint qh4 = uint(qh[2u * j]) | (uint(qh[2u * j + 1u]) << 16);
        const uint qlo = (ql4 >> ql_shr) & 0x0F0F0F0Fu;
        const uint qhi = ((qh4 >> qh_shr) & 0x03030303u) << 4;
        Wh[dst_base + j] = (half4(as_type<uchar4>(qlo | qhi)) - half4(32.0h)) * ds;
    }
}

// Fast quant -> FP16 row dequantization for Metal 4 MPP matmul2d (reuses all 17 FnxDec::dequant_to_tg!)
// Grid: (ceil(n_out / 8), 1, 1), TG: (128, 1, 1) -> 8 rows/TG x 16 threads/row (8x less tab copy, zero idle threads!)
template <int F>
kernel void fnx_dq_f16_t(device const uchar* W   [[buffer(0)]],
                         device half* Wh         [[buffer(1)]],
                         constant FnxGemvArgs& a [[buffer(2)]],
                         uint3 tg   [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr int H4 = UNIT / 4;
    threadgroup half tmp[128 * UNIT];
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint row = tg.x * 8u + (uint(tid) >> 4);
    const uint li  = uint(tid) & 15u;
    if (row >= a.n_out) return;
    device const uchar* rp = W + ulong(row) * ulong(a.row_bytes);
    device half* dst_row = Wh + ulong(row) * ulong(a.n_in);
    threadgroup half* my_tmp = tmp + uint(tid) * uint(UNIT);
    threadgroup const half4* src4 = (threadgroup const half4*)my_tmp;
    const uint U = a.n_in / uint(UNIT);
    for (uint u = li; u < U; u += 16u) {
        FnxDec<F>::dequant_to_tg(rp, int(u), my_tmp, tab);
        device half4* d4 = (device half4*)(dst_row + u * uint(UNIT));
        #pragma unroll
        for (int j = 0; j < H4; ++j) d4[j] = src4[j];
    }
}

#define FNX_GEMM_PF_INST(NAME, F) \
    template [[host_name("fnx_gemm_pf_" #NAME)]] kernel decltype(fnx_gemm_pf_t<F>) fnx_gemm_pf_t<F>; \
    template [[host_name("fnx_dq_f16_" #NAME)]]  kernel decltype(fnx_dq_f16_t<F>)  fnx_dq_f16_t<F>;

FNX_GEMM_PF_INST(f32,     FNX_F32)
FNX_GEMM_PF_INST(f16,     FNX_F16)
FNX_GEMM_PF_INST(bf16,    FNX_BF16)
FNX_GEMM_PF_INST(q8_0,    FNX_Q8_0)
FNX_GEMM_PF_INST(q4_0,    FNX_Q4_0)
FNX_GEMM_PF_INST(q4_1,    FNX_Q4_1)
FNX_GEMM_PF_INST(q5_0,    FNX_Q5_0)
FNX_GEMM_PF_INST(q5_1,    FNX_Q5_1)
FNX_GEMM_PF_INST(q2_0,    FNX_Q2_0)
FNX_GEMM_PF_INST(q2_k,    FNX_Q2_K)
FNX_GEMM_PF_INST(q3_k,    FNX_Q3_K)
FNX_GEMM_PF_INST(q4_k,    FNX_Q4_K)
FNX_GEMM_PF_INST(q5_k,    FNX_Q5_K)
FNX_GEMM_PF_INST(q6_k,    FNX_Q6_K)
FNX_GEMM_PF_INST(iq4_nl,  FNX_IQ4_NL)
FNX_GEMM_PF_INST(iq4_xs,  FNX_IQ4_XS)
FNX_GEMM_PF_INST(iq3_s,   FNX_IQ3_S)
FNX_GEMM_PF_INST(iq3_xxs, FNX_IQ3_XXS)
FNX_GEMM_PF_INST(iq2_xxs, FNX_IQ2_XXS)
FNX_GEMM_PF_INST(iq2_xs,  FNX_IQ2_XS)
FNX_GEMM_PF_INST(iq2_s,   FNX_IQ2_S)

// mHC prefill epilogues (reusing fnx_gemm_pf for w_down and w_up!)
kernel void fnx_gr_silu_pf(device float* lo        [[buffer(0)]],
                           constant FnxGrArgs& a   [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint total = a.n_tok * a.hc_lr;
    if (gid >= total) return;
    const float z = lo[gid] / float(a.hc);
    lo[gid] = z / (1.0f + exp(-z));
}

// Fused SiLU(/hc) -> FP16 directly into pf_.xh (eliminates 96x fnx_act_f16 dispatches before hc_up!)
kernel void fnx_gr_silu_f16_pf(device const float* lo [[buffer(0)]],
                               device half* xh        [[buffer(1)]],
                               constant FnxGrArgs& a  [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint total = a.n_tok * a.hc_lr;
    if (gid >= total) return;
    const float z = lo[gid] / float(a.hc);
    const float v = z / (1.0f + exp(-z));
    xh[gid] = half(clamp(v, -65500.0f, 65500.0f));
}

// Fused 4-row BF16 hc_inject GEMM reading FP16 pf_.xnh ONCE across all 4 rows & 4 tokens/TG (8x less DRAM!)
// Grid: (ceil(n_tok / 4), 1, 1), TG: (256, 1, 1)
kernel void fnx_gr_inject4_f16_bf16(device const uint4* W    [[buffer(0)]],
                                    device const half4* xh   [[buffer(1)]],
                                    device float* y          [[buffer(2)]],
                                    constant FnxGemvArgs& a  [[buffer(3)]],
                                    uint3 tg    [[threadgroup_position_in_grid]],
                                    ushort tid  [[thread_index_in_threadgroup]],
                                    ushort sg   [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8][16];
    const uint t0 = tg.x * 4u;
    const uint nt = min(4u, a.n_tok - t0);
    const uint k8_tot = a.n_in >> 3;
    const uint xh4_stride = a.n_in >> 2;
    device const uint4* w0 = W;
    device const uint4* w1 = W + k8_tot;
    device const uint4* w2 = W + 2u * k8_tot;
    device const uint4* w3 = W + 3u * k8_tot;

    float acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;
    }

    for (uint k8 = uint(tid); k8 < k8_tot; k8 += 256u) {
        const uint4 v0 = w0[k8], v1 = w1[k8], v2 = w2[k8], v3 = w3[k8];
        const float4 wa0 = as_type<float4>(uint4(v0.x << 16, v0.x & 0xFFFF0000u, v0.y << 16, v0.y & 0xFFFF0000u));
        const float4 wb0 = as_type<float4>(uint4(v0.z << 16, v0.z & 0xFFFF0000u, v0.w << 16, v0.w & 0xFFFF0000u));
        const float4 wa1 = as_type<float4>(uint4(v1.x << 16, v1.x & 0xFFFF0000u, v1.y << 16, v1.y & 0xFFFF0000u));
        const float4 wb1 = as_type<float4>(uint4(v1.z << 16, v1.z & 0xFFFF0000u, v1.w << 16, v1.w & 0xFFFF0000u));
        const float4 wa2 = as_type<float4>(uint4(v2.x << 16, v2.x & 0xFFFF0000u, v2.y << 16, v2.y & 0xFFFF0000u));
        const float4 wb2 = as_type<float4>(uint4(v2.z << 16, v2.z & 0xFFFF0000u, v2.w << 16, v2.w & 0xFFFF0000u));
        const float4 wa3 = as_type<float4>(uint4(v3.x << 16, v3.x & 0xFFFF0000u, v3.y << 16, v3.y & 0xFFFF0000u));
        const float4 wb3 = as_type<float4>(uint4(v3.z << 16, v3.z & 0xFFFF0000u, v3.w << 16, v3.w & 0xFFFF0000u));
        const uint idx4 = k8 * 2u;
        #pragma unroll
        for (uint dt = 0u; dt < 4u; ++dt) {
            if (dt < nt) {
                device const half4* xp = xh + (t0 + dt) * xh4_stride + idx4;
                const float4 xa = float4(xp[0]);
                const float4 xb = float4(xp[1]);
                acc[dt][0] += dot(wa0, xa) + dot(wb0, xb);
                acc[dt][1] += dot(wa1, xa) + dot(wb1, xb);
                acc[dt][2] += dot(wa2, xa) + dot(wb2, xb);
                acc[dt][3] += dot(wa3, xa) + dot(wb3, xb);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float s = simd_sum(acc[t][r]);
            if (lane == 0) red[sg][t * 4 + r] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint dt = uint(tid) >> 2;
        const uint r  = uint(tid) & 3u;
        if (dt < nt) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tot += red[i][tid];
            y[(t0 + dt) * 4u + r] = tot;
        }
    }
}

// Fused 4-row Q8_0 hc_inject GEMM reading FP16 pf_.xnh 100% coalesced across all 4 rows & 4 tokens/TG!
// 8 threads per 32-elem Q8_0 block (s = tid & 7) -> 256 contiguous half4 loads per step, zero stride-64B thrash!
// Grid: (ceil(n_tok / 4), 1, 1), TG: (256, 1, 1)
kernel void fnx_gr_inject4_f16_q8(device const uchar* W    [[buffer(0)]],
                                  device const half4* xh   [[buffer(1)]],
                                  device float* y          [[buffer(2)]],
                                  constant FnxGemvArgs& a  [[buffer(3)]],
                                  uint3 tg    [[threadgroup_position_in_grid]],
                                  ushort tid  [[thread_index_in_threadgroup]],
                                  ushort sg   [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8][16];
    const uint t0 = tg.x * 4u;
    const uint nt = min(4u, a.n_tok - t0);
    const uint nb = a.n_in >> 5;
    const ulong rb = ulong(a.row_bytes);
    const uint xh4_stride = a.n_in >> 2;
    const uint s  = uint(tid) & 7u;
    const uint b0_id = uint(tid) >> 3;

    float acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;
    }

    for (uint b = b0_id; b < nb; b += 32u) {
        const ulong boff = ulong(b) * 34ul;
        device const uchar* r0 = W + 0ul * rb + boff;
        device const uchar* r1 = W + 1ul * rb + boff;
        device const uchar* r2 = W + 2ul * rb + boff;
        device const uchar* r3 = W + 3ul * rb + boff;
        const float d0 = float(*(device const half*)r0);
        const float d1 = float(*(device const half*)r1);
        const float d2 = float(*(device const half*)r2);
        const float d3 = float(*(device const half*)r3);
        device const ushort* q0p = (device const ushort*)(r0 + 2u + s * 4u);
        device const ushort* q1p = (device const ushort*)(r1 + 2u + s * 4u);
        device const ushort* q2p = (device const ushort*)(r2 + 2u + s * 4u);
        device const ushort* q3p = (device const ushort*)(r3 + 2u + s * 4u);
        const float4 w0 = float4(as_type<char4>(uint(q0p[0]) | (uint(q0p[1]) << 16))) * d0;
        const float4 w1 = float4(as_type<char4>(uint(q1p[0]) | (uint(q1p[1]) << 16))) * d1;
        const float4 w2 = float4(as_type<char4>(uint(q2p[0]) | (uint(q2p[1]) << 16))) * d2;
        const float4 w3 = float4(as_type<char4>(uint(q3p[0]) | (uint(q3p[1]) << 16))) * d3;
        const uint idx4 = b * 8u + s;
        #pragma unroll
        for (uint dt = 0u; dt < 4u; ++dt) {
            if (dt < nt) {
                const float4 xv = float4(xh[(t0 + dt) * xh4_stride + idx4]);
                acc[dt][0] += dot(w0, xv);
                acc[dt][1] += dot(w1, xv);
                acc[dt][2] += dot(w2, xv);
                acc[dt][3] += dot(w3, xv);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sv = simd_sum(acc[t][r]);
            if (lane == 0) red[sg][t * 4 + r] = sv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        const uint dt = uint(tid) >> 2;
        const uint r  = uint(tid) & 3u;
        if (dt < nt) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) tot += red[i][tid];
            y[(t0 + dt) * 4u + r] = tot;
        }
    }
}

kernel void fnx_gr_mix_pf(device const float* xn  [[buffer(0)]],
                          device const float* up  [[buffer(1)]],
                          device float* mixed     [[buffer(2)]],
                          constant FnxGrArgs& a   [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= a.n_embd || t >= a.n_tok) return;
    float m = 0.0f;
    for (uint c = 0u; c < a.hc; ++c) {
        const uint idx = (t * a.hc + c) * a.n_embd + d;
        const float g = 1.0f / (1.0f + exp(-up[idx]));
        m = fma(xn[idx], g, m);
    }
    mixed[t * a.n_embd + d] = m / float(a.hc);
}

// Vectorized float4/half4 mHC mix reading FP16 pf_.xnh (half the DRAM reads, 100% 16B coalesced!)
kernel void fnx_gr_mix_pf_h(device const half4* xnh [[buffer(0)]],
                            device const float4* up [[buffer(1)]],
                            device float4* mixed    [[buffer(2)]],
                            constant FnxGrArgs& a   [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint d4 = gid.x, t = gid.y;
    const uint n4 = a.n_embd >> 2;
    if (d4 >= n4 || t >= a.n_tok) return;
    float4 m = float4(0.0f);
    for (uint c = 0u; c < a.hc; ++c) {
        const uint idx = (t * a.hc + c) * n4 + d4;
        const float4 u = up[idx];
        const float4 g = float4(1.0f) / (float4(1.0f) + exp(-u));
        m = fma(float4(xnh[idx]), g, m);
    }
    mixed[t * n4 + d4] = m * (1.0f / float(a.hc));
}

// FP16-input/output stream mix: reads half4 xnh + half4 up (2x less DRAM than FP32 up!),
// optionally skips FP32 mixed (a.skip_xn & 1) and writes FP16 mixed_h (a.skip_xn & 2) directly into pf_.xh!
kernel void fnx_gr_mix_pf_hh(device const half4* xnh [[buffer(0)]],
                             device const half4* up  [[buffer(1)]],
                             device float4* mixed    [[buffer(2)]],
                             constant FnxGrArgs& a   [[buffer(3)]],
                             device half4* mixed_h   [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const uint d4 = gid.x, t = gid.y;
    const uint n4 = a.n_embd >> 2;
    if (d4 >= n4 || t >= a.n_tok) return;
    float4 m = float4(0.0f);
    for (uint c = 0u; c < a.hc; ++c) {
        const uint idx = (t * a.hc + c) * n4 + d4;
        const float4 u = float4(up[idx]);
        const float4 g = float4(1.0f) / (float4(1.0f) + exp(-u));
        m = fma(float4(xnh[idx]), g, m);
    }
    const float4 res = m * (1.0f / float(a.hc));
    if ((a.skip_xn & 1u) == 0u) mixed[t * n4 + d4] = res;
    if ((a.skip_xn & 2u) != 0u) mixed_h[t * n4 + d4] = half4(clamp(res, -65500.0f, 65500.0f));
}

// Grouped MoE Prefill plan layout (supports PF <= 4096 tokens, 32768 entries, 512 experts)
#define PF_NG      0
#define PF_IGU     4
#define PF_IDN     8
#define PF_GEXP    16
#define PF_GSTART  (PF_GEXP + 512)
#define PF_ETOK    (PF_GSTART + 516)
#define PF_EW      (PF_ETOK + 32768)
#define PF_TOKENT  (PF_EW + 32768)
#define PF_INTS    (PF_TOKENT + 32768)
#define PF_CNT     PF_INTS
#define PF_CUR     (PF_CNT + 512)

// 3-Stage 100%-Parallel MoE Prefill Router & Planner (replaces 1-TG 10240-iter serial scan -> 25x faster!)
// Stage 1: Grid (ceil(n_tok / 4), 1, 1), TG (128, 1, 1) -> 1 SG per token softmax+top10 + atomic histogram
kernel void fnx_moe_topk_pf(device const float* logits [[buffer(0)]],
                            device int* ids            [[buffer(1)]],
                            device float* w            [[buffer(2)]],
                            device atomic_int* plan_a  [[buffer(3)]],
                            constant FnxMoeArgs& a     [[buffer(4)]],
                            uint3 tg    [[threadgroup_position_in_grid]],
                            ushort sg   [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x * 4u + uint(sg);
    if (t < a.n_tok) {
        if (a.n_expert == 256u) fnx_route_tok<8>(logits + t * a.n_expert, ids + t * a.topk, w + t * a.topk, a.topk, lane);
        else                    fnx_route_tok<16>(logits + t * a.n_expert, ids + t * a.topk, w + t * a.topk, a.topk, lane);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (t < a.n_tok && uint(lane) < a.topk) {
        const int ex = ids[t * a.topk + uint(lane)];
        atomic_fetch_add_explicit(plan_a + PF_CNT + ex, 1, memory_order_relaxed);
    }
}

// Stage 2: Grid (1, 1, 1), TG (512, 1, 1) -> 1 read + SIMD prefix sum + resets PF_CNT[e]=0 for next layer (~5 us!)
kernel void fnx_moe_plan_scan_pf(device int* plan       [[buffer(0)]],
                                 constant FnxMoeArgs& a [[buffer(1)]],
                                 ushort tid  [[thread_index_in_threadgroup]],
                                 ushort nth  [[threads_per_threadgroup]],
                                 ushort sg   [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup int s_grp[32], s_ent[32];
    const int e = int(tid);
    const int cnt = (e < int(a.n_expert)) ? plan[PF_CNT + e] : 0;
    if (e < int(a.n_expert)) plan[PF_CNT + e] = 0;
    const int has = (cnt > 0) ? 1 : 0;
    const int pg = simd_prefix_exclusive_sum(has);
    const int pe = simd_prefix_exclusive_sum(cnt);
    if (lane == 31) { s_grp[sg] = pg + has; s_ent[sg] = pe + cnt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int og = 0, oe = 0;
        const int nsg = (int(nth) + 31) / 32;
        for (int i = 0; i < nsg; ++i) {
            const int g = s_grp[i], n = s_ent[i];
            s_grp[i] = og; s_ent[i] = oe;
            og += g; oe += n;
        }
        plan[PF_NG] = og;
        plan[PF_IGU]     = int(a.gx_gu); plan[PF_IGU + 1] = og; plan[PF_IGU + 2] = 1;
        plan[PF_IDN]     = int(a.gx_dn); plan[PF_IDN + 1] = og; plan[PF_IDN + 2] = 1;
        plan[PF_GSTART + og] = oe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int gi = s_grp[sg] + pg, off = s_ent[sg] + pe;
    if (e < int(a.n_expert)) plan[PF_CUR + e] = off;
    if (has) {
        plan[PF_GEXP + gi] = e;
        plan[PF_GSTART + gi] = off;
    }
}

// Stage 3: Grid (ceil(n_tok * topk / 256), 1, 1), TG (256, 1, 1) -> parallel atomic scatter of 5120 entries!
kernel void fnx_moe_scatter_pf(device const int* ids    [[buffer(0)]],
                               device const float* w    [[buffer(1)]],
                               device int* plan         [[buffer(2)]],
                               constant FnxMoeArgs& a   [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint ne = a.n_tok * a.topk;
    if (gid >= ne) return;
    const int e = ids[gid];
    device atomic_int* plan_a = (device atomic_int*)plan;
    const int pos = atomic_fetch_add_explicit(plan_a + PF_CUR + e, 1, memory_order_relaxed);
    plan[PF_ETOK + pos]   = int(gid / a.topk);
    plan[PF_EW + pos]     = as_type<int>(w[gid]);
    plan[PF_TOKENT + gid] = pos;
}

// Direct zero-barrier L1 vector helper for small ne=1..3 experts in fnx_moe_gu_pf_t (32 rows/TG, 8 lanes/row)
template <int F, int NT>
static inline void fnx_gu_pf_small(device const uchar* E, device const float* x, device float* h,
                                   device const int* etok, int c, uint row_base, ushort sg, ushort lane,
                                   constant FnxMoeArgs& a, threadgroup const uint* tab) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    const uint row = row_base + uint(sg) * 4u + (uint(lane) >> 3);
    const uint li  = uint(lane) & 7u;
    if (row >= a.n_ff) return;
    FnxXIndexed<NT> xa;
    xa.base = x;
    #pragma unroll
    for (int t = 0; t < NT; ++t) xa.off[t] = uint(etok[t]) * a.n_embd;
    device const uchar* gp = E + a.gate_off + ulong(row) * a.gu_row;
    device const uchar* up = E + a.up_off   + ulong(row) * a.gu_row;
    const int U = int(a.n_embd) / UNIT;
    float ag[NT], au[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
    for (int u = int(li); u < U; u += 8) {
        FnxDec<F>::template dot_acc<NT>(gp, u, xa, uint(u * UNIT), ag, tab);
        FnxDec<F>::template dot_acc<NT>(up, u, xa, uint(u * UNIT), au, tab);
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float gv = lane_sum<8>(ag[t]);
        const float uv = lane_sum<8>(au[t]);
        if (li == 0u) h[uint(c + t) * a.n_ff + row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// Grouped MoE Prefill Gate+Up+SwiGLU: BN=32, BM=16, BK=64, SG=8 (256 threads)
// Union-aliased cs_g/cs_u onto ws_g/ws_u -> <=15.7 KB TG mem -> 2x occupancy (2 TGs/core on Apple7)!
// Direct L1 fast path for ne<=3 (kills M=46..128 MMA waste) + skips dead sg_c==1 MMA when rem<=8!
template <int F, int LPR, int SG>
kernel void fnx_moe_gu_pf_t(device const uchar* W0  [[buffer(0)]],
                            device const float* x   [[buffer(1)]],
                            device float* h         [[buffer(2)]],
                            device const int* plan  [[buffer(3)]],
                            constant FnxMoeArgs& a  [[buffer(4)]],
                            device const uint* smap [[buffer(5), function_constant(kArena)]],
                            device const uchar* W1  [[buffer(6), function_constant(kArena)]],
                            device const uchar* W2  [[buffer(7), function_constant(kArena)]],
                            device const uchar* W3  [[buffer(8), function_constant(kArena)]],
                            uint3 tg    [[threadgroup_position_in_grid]],
                            ushort sg   [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr uint K_STRIDE = 72u; // 64 + 8 half padding -> bank-conflict-free simdgroup_load
    threadgroup union {
        struct { half g[32u * K_STRIDE]; half u[32u * K_STRIDE]; } ws;
        struct { float g[8][64]; float u[8][64]; } cs;
    } sh;
    threadgroup half xs[16u * K_STRIDE];
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, SG * 32);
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
    if (ne == 1) { fnx_gu_pf_small<F, 1>(E, x, h, etok, c, row_base, sg, lane, a, tab); return; }
    if (ne == 2) { fnx_gu_pf_small<F, 2>(E, x, h, etok, c, row_base, sg, lane, a, tab); return; }
    if (ne == 3) { fnx_gu_pf_small<F, 3>(E, x, h, etok, c, row_base, sg, lane, a, tab); return; }

    const uint sg_r = uint(sg) >> 1; // 0..3 -> 32 output rows (8/SG)
    const uint sg_c = uint(sg) & 1u; // 0..1 -> 16 token cols (8/SG)
    const uint n_f4 = a.n_embd >> 2;

    for (int k_tok = 0; k_tok < ne; k_tok += 16) {
        const uint rem = uint(min(16, ne - k_tok));
        const bool active_sg = (sg_c == 0u || rem > 8u);
        simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < a.n_embd; k0 += 64u) {
            // 1. Load xs[16][64] (256 float4s -> 1 single coalesced load per thread!)
            {
                const uint cc = uint(tid) >> 4; // 0..15
                const uint j  = uint(tid) & 15u; // 0..15
                const uint kf4 = (k0 >> 2) + j;
                const half4 v = (cc < rem && kf4 < n_f4)
                    ? half4(clamp(*(device const float4*)(x + uint(etok[k_tok + int(cc)]) * a.n_embd + kf4 * 4u), -65500.0f, 65500.0f))
                    : half4(0.0h);
                *(threadgroup half4*)(xs + cc * K_STRIDE + j * 4u) = v;
            }
            // 2. Dequantize gate[32][64] (tid 0..127) and up[32][64] (tid 128..255)
            if (UNIT == 16) {
                if (tid < 128) {
                    const uint wr = uint(tid) >> 2;
                    const uint wl = uint(tid) & 3u;
                    const uint gr = min(row_base + wr, a.n_ff - 1u);
                    device const uchar* rp = E + a.gate_off + ulong(gr) * a.gu_row;
                    FnxDec<F>::dequant_to_tg(rp, int((k0 + wl * 16u) >> 4), sh.ws.g + wr * K_STRIDE + wl * 16u, tab);
                } else {
                    const uint t = uint(tid) - 128u;
                    const uint wr = t >> 2;
                    const uint wl = t & 3u;
                    const uint gr = min(row_base + wr, a.n_ff - 1u);
                    device const uchar* rp = E + a.up_off + ulong(gr) * a.gu_row;
                    FnxDec<F>::dequant_to_tg(rp, int((k0 + wl * 16u) >> 4), sh.ws.u + wr * K_STRIDE + wl * 16u, tab);
                }
            } else {
                if (tid < 64) {
                    const uint wr = uint(tid) >> 1;
                    const uint wl = uint(tid) & 1u;
                    const uint gr = min(row_base + wr, a.n_ff - 1u);
                    device const uchar* rp = E + a.gate_off + ulong(gr) * a.gu_row;
                    FnxDec<F>::dequant_to_tg(rp, int((k0 + wl * 32u) >> 5), sh.ws.g + wr * K_STRIDE + wl * 32u, tab);
                } else if (tid < 128) {
                    const uint t = uint(tid) - 64u;
                    const uint wr = t >> 1;
                    const uint wl = t & 1u;
                    const uint gr = min(row_base + wr, a.n_ff - 1u);
                    device const uchar* rp = E + a.up_off + ulong(gr) * a.gu_row;
                    FnxDec<F>::dequant_to_tg(rp, int((k0 + wl * 32u) >> 5), sh.ws.u + wr * K_STRIDE + wl * 32u, tab);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                threadgroup const half* wg = sh.ws.g + sg_r * 8u * K_STRIDE;
                threadgroup const half* wu = sh.ws.u + sg_r * 8u * K_STRIDE;
                threadgroup const half* xb = xs      + sg_c * 8u * K_STRIDE;
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 Ag, Au, B;
                    simdgroup_load(Ag, wg + kk, K_STRIDE);
                    simdgroup_load(Au, wu + kk, K_STRIDE);
                    simdgroup_load(B,  xb + kk, K_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(Cg, Ag, B, Cg);
                    simdgroup_multiply_accumulate(Cu, Au, B, Cu);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_sg) {
            simdgroup_store(Cg, &sh.cs.g[sg][0], 8u);
            simdgroup_store(Cu, &sh.cs.u[sg][0], 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = uint(lane); i < 64u; i += 32u) {
                const uint r = i >> 3;
                const uint t = i & 7u;
                const uint gr = row_base + sg_r * 8u + r;
                const uint lt = sg_c * 8u + t;
                if (lt < rem && gr < a.n_ff) {
                    const float gv = sh.cs.g[sg][i];
                    const float uv = sh.cs.u[sg][i];
                    h[uint(c + k_tok + int(lt)) * a.n_ff + gr] = (gv / (1.0f + exp(-gv))) * uv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grouped MoE Prefill Down: BN=32 (IQ4_NL, 1 C/SG) or BN=64 (Q2_0, 2 C/SG), BM=16, BK=64, SG=8
template <int F, int LPR, int SG, int NR>
kernel void fnx_moe_down_pf_t(device const uchar* W0  [[buffer(0)]],
                              device const float* h   [[buffer(1)]],
                              device float* ye        [[buffer(2)]],
                              device const int* plan  [[buffer(3)]],
                              constant FnxMoeArgs& a  [[buffer(4)]],
                              device const uint* smap [[buffer(5), function_constant(kArena)]],
                              device const uchar* W1  [[buffer(6), function_constant(kArena)]],
                              device const uchar* W2  [[buffer(7), function_constant(kArena)]],
                              device const uchar* W3  [[buffer(8), function_constant(kArena)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort tid  [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    constexpr int UNIT = FnxFmt<F>::UNIT;
    constexpr uint BN = uint(SG * RG * NR); // 64 for NR=2 (Q2_0), 32 for NR=1 (IQ4_NL)
    constexpr uint K_STRIDE = 72u;
    threadgroup union {
        half  ws[BN * K_STRIDE];
        float cs[8][64];
    } sh;
    threadgroup half xs[16u * K_STRIDE];
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[PF_NG]) return;
    const ulong ex = ulong(plan[PF_GEXP + g]);
    const int c = plan[PF_GSTART + g];
    const int ne = plan[PF_GSTART + g + 1] - c;
    device const uchar* E = kArena ? fnx_arena_slot(smap[ex], W0, W1, W2, W3) : (W0 + ex * a.d_stride);

    if (ne <= 2) {
        const uint li = lane % uint(LPR);
        const uint base_r = (tg.x * uint(SG) + uint(sg)) * uint(RG) + (lane / uint(LPR));
        if (NR == 2) {
            const uint row0 = base_r * 2u;
            device const uchar* d0 = E + a.down_off + ulong(min(row0,      a.n_embd - 1u)) * a.d_row;
            device const uchar* d1 = E + a.down_off + ulong(min(row0 + 1u, a.n_embd - 1u)) * a.d_row;
            if (ne == 1) fnx_dn_l1_2r_body<F, LPR, 1>(d0, d1, h, ye, plan, c, row0, li, a, tab, PF_EW);
            else         fnx_dn_l1_2r_body<F, LPR, 2>(d0, d1, h, ye, plan, c, row0, li, a, tab, PF_EW);
        } else {
            device const uchar* d0 = E + a.down_off + ulong(min(base_r, a.n_embd - 1u)) * a.d_row;
            if (ne == 1) fnx_dn_l1_1r_body<F, LPR, 1>(d0, h, ye, plan, c, base_r, li, a, tab, PF_EW);
            else         fnx_dn_l1_1r_body<F, LPR, 2>(d0, h, ye, plan, c, base_r, li, a, tab, PF_EW);
        }
        return;
    }

    constexpr int N_RBLK = (BN == 64u) ? 2 : 1; // 2x8=16 rows/SG for BN=64, 1x8=8 rows/SG for BN=32!
    const uint sg_r = uint(sg) >> 1; // 0..3
    const uint sg_c = uint(sg) & 1u; // 0..1 -> 16 tokens total
    const uint n_f4 = a.n_ff >> 2;
    const uint row_base = tg.x * BN;

    for (int k_tok = 0; k_tok < ne; k_tok += 16) {
        const uint rem = uint(min(16, ne - k_tok));
        const bool active_sg = (sg_c == 0u || rem > 8u);
        simdgroup_float8x8 C[N_RBLK];
        #pragma unroll
        for (int ir = 0; ir < N_RBLK; ++ir) C[ir] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < a.n_ff; k0 += 64u) {
            // 1. Load xs[16][64] (256 float4s -> 1 single coalesced load per thread!)
            {
                const uint cc = uint(tid) >> 4;
                const uint j  = uint(tid) & 15u;
                const uint kf4 = (k0 >> 2) + j;
                const half4 v = (cc < rem && kf4 < n_f4)
                    ? half4(clamp(*(device const float4*)(h + uint(c + k_tok + int(cc)) * a.n_ff + kf4 * 4u), -65500.0f, 65500.0f))
                    : half4(0.0h);
                *(threadgroup half4*)(xs + cc * K_STRIDE + j * 4u) = v;
            }
            if (UNIT == 16) {
                const uint n_u = BN * 4u;
                if (uint(tid) < n_u) {
                    const uint wr = uint(tid) >> 2;
                    const uint wl = uint(tid) & 3u;
                    const uint gr = min(row_base + wr, a.n_embd - 1u);
                    device const uchar* rp = E + a.down_off + ulong(gr) * a.d_row;
                    FnxDec<F>::dequant_to_tg(rp, int((k0 + wl * 16u) >> 4), sh.ws + wr * K_STRIDE + wl * 16u, tab);
                }
            } else {
                const uint n_u = BN * 2u;
                if (uint(tid) < n_u) {
                    const uint wr = uint(tid) >> 1;
                    const uint wl = uint(tid) & 1u;
                    const uint gr = min(row_base + wr, a.n_embd - 1u);
                    device const uchar* rp = E + a.down_off + ulong(gr) * a.d_row;
                    FnxDec<F>::dequant_to_tg(rp, int((k0 + wl * 32u) >> 5), sh.ws + wr * K_STRIDE + wl * 32u, tab);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                threadgroup const half* xb = xs + sg_c * 8u * K_STRIDE;
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 B;
                    simdgroup_load(B, xb + kk, K_STRIDE, ulong2(0, 0), true);
                    #pragma unroll
                    for (int ir = 0; ir < N_RBLK; ++ir) {
                        simdgroup_half8x8 A;
                        simdgroup_load(A, sh.ws + (sg_r * uint(N_RBLK * 8) + uint(ir * 8)) * K_STRIDE + kk, K_STRIDE);
                        simdgroup_multiply_accumulate(C[ir], A, B, C[ir]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_sg) {
            #pragma unroll
            for (int ir = 0; ir < N_RBLK; ++ir) {
                simdgroup_store(C[ir], &sh.cs[sg][0], 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = uint(lane); i < 64u; i += 32u) {
                    const uint r = i >> 3;
                    const uint t = i & 7u;
                    const uint gr = row_base + sg_r * uint(N_RBLK * 8) + uint(ir * 8) + r;
                    const uint lt = sg_c * 8u + t;
                    if (lt < rem && gr < a.n_embd) {
                        const float ew = as_type<float>(plan[PF_EW + c + k_tok + int(lt)]);
                        ye[uint(c + k_tok + int(lt)) * a.n_embd + gr] = ew * sh.cs[sg][i];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define FNX_GU_PF_INST(NAME, F) \
    template [[host_name("fnx_moe_gu_pf_" #NAME)]] kernel decltype(fnx_moe_gu_pf_t<F, 16, 8>) fnx_moe_gu_pf_t<F, 16, 8>;
FNX_GU_PF_INST(iq2_xxs, FNX_IQ2_XXS)
FNX_GU_PF_INST(iq2_xs,  FNX_IQ2_XS)
FNX_GU_PF_INST(iq2_s,   FNX_IQ2_S)
FNX_GU_PF_INST(iq3_xxs, FNX_IQ3_XXS)
FNX_GU_PF_INST(iq3_s,   FNX_IQ3_S)
FNX_GU_PF_INST(q2_0,    FNX_Q2_0)
FNX_GU_PF_INST(q2_k,    FNX_Q2_K)
FNX_GU_PF_INST(q3_k,    FNX_Q3_K)
FNX_GU_PF_INST(iq4_nl,  FNX_IQ4_NL)
FNX_GU_PF_INST(iq4_xs,  FNX_IQ4_XS)
FNX_GU_PF_INST(q4_k,    FNX_Q4_K)
FNX_GU_PF_INST(q5_k,    FNX_Q5_K)
FNX_GU_PF_INST(q6_k,    FNX_Q6_K)
FNX_GU_PF_INST(q8_0,    FNX_Q8_0)
FNX_GU_PF_INST(q4_0,    FNX_Q4_0)
FNX_GU_PF_INST(q4_1,    FNX_Q4_1)
FNX_GU_PF_INST(q5_0,    FNX_Q5_0)
FNX_GU_PF_INST(q5_1,    FNX_Q5_1)
FNX_GU_PF_INST(bf16,    FNX_BF16)
FNX_GU_PF_INST(f16,     FNX_F16)
FNX_GU_PF_INST(f32,     FNX_F32)

#define FNX_DN_PF_INST(NAME, F, L, S, R) \
    template [[host_name("fnx_moe_down_pf_" #NAME)]] kernel decltype(fnx_moe_down_pf_t<F, L, S, R>) fnx_moe_down_pf_t<F, L, S, R>;
FNX_DN_PF_INST(iq2_xxs, FNX_IQ2_XXS, 8, 8, 1)
FNX_DN_PF_INST(iq2_xs,  FNX_IQ2_XS,  8, 8, 1)
FNX_DN_PF_INST(iq2_s,   FNX_IQ2_S,   8, 8, 1)
FNX_DN_PF_INST(iq3_xxs, FNX_IQ3_XXS, 8, 8, 1)
FNX_DN_PF_INST(iq3_s,   FNX_IQ3_S,   8, 8, 1)
FNX_DN_PF_INST(q2_0,    FNX_Q2_0,    8, 8, 2)
FNX_DN_PF_INST(q2_k,    FNX_Q2_K,    8, 8, 1)
FNX_DN_PF_INST(q3_k,    FNX_Q3_K,    8, 8, 1)
FNX_DN_PF_INST(iq4_nl,  FNX_IQ4_NL,  8, 8, 1)
FNX_DN_PF_INST(iq4_xs,  FNX_IQ4_XS,  8, 8, 1)
FNX_DN_PF_INST(q4_k,    FNX_Q4_K,    8, 8, 1)
FNX_DN_PF_INST(q5_k,    FNX_Q5_K,    8, 8, 1)
FNX_DN_PF_INST(q6_k,    FNX_Q6_K,    8, 8, 1)
FNX_DN_PF_INST(q8_0,    FNX_Q8_0,    8, 8, 2)
FNX_DN_PF_INST(q4_0,    FNX_Q4_0,    8, 8, 2)
FNX_DN_PF_INST(q4_1,    FNX_Q4_1,    8, 8, 2)
FNX_DN_PF_INST(q5_0,    FNX_Q5_0,    8, 8, 2)
FNX_DN_PF_INST(q5_1,    FNX_Q5_1,    8, 8, 2)
FNX_DN_PF_INST(bf16,    FNX_BF16,    8, 8, 2)
FNX_DN_PF_INST(f16,     FNX_F16,     8, 8, 2)
FNX_DN_PF_INST(f32,     FNX_F32,     8, 8, 2)

kernel void fnx_moe_combine_pf(device const float* ye      [[buffer(0)]],
                               device const int* plan      [[buffer(1)]],
                               device const float* ysh     [[buffer(2)]],
                               device const float* sg_gate [[buffer(3)]],
                               device float* bo            [[buffer(4)]],
                               constant FnxMoeArgs& a      [[buffer(5)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd;
    const uint k = gid % a.n_embd;
    if (t >= a.n_tok) return;
    float s = 0.0f;
    for (uint j = 0; j < a.topk; ++j) s += ye[uint(plan[PF_TOKENT + t * a.topk + j]) * a.n_embd + k];
    const float gs = 1.0f / (1.0f + exp(-sg_gate[t]));
    bo[gid] = fma(gs, ysh[gid], s);
}

// =================================================================================================
// Fast Parallel GDN Prefill (4 stages: coalesced Conv1D -> Q/K norm + g/be -> 768-TG SIMD Recurrence -> RMSNorm+SiLU)
// =================================================================================================
kernel void fnx_gdn_conv_pf(device float* qkv           [[buffer(0)]],
                            device const float* hist_in [[buffer(1)]],
                            device float* hist_out      [[buffer(2)]],
                            device const float* conv_w  [[buffer(3)]],
                            constant FnxGdnArgs& a      [[buffer(4)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= a.channels) return;
    float h0 = hist_in[gid * 3u + 0u];
    float h1 = hist_in[gid * 3u + 1u];
    float h2 = hist_in[gid * 3u + 2u];
    const float w0 = conv_w[gid * 4u + 0u];
    const float w1 = conv_w[gid * 4u + 1u];
    const float w2 = conv_w[gid * 4u + 2u];
    const float w3 = conv_w[gid * 4u + 3u];
    for (uint t = 0u; t < a.n_tok; ++t) {
        const uint idx = t * a.channels + gid;
        const float in_v = qkv[idx];
        const float s = fma(h0, w0, fma(h1, w1, fma(h2, w2, in_v * w3)));
        qkv[idx] = s / (1.0f + exp(-s));
        h0 = h1; h1 = h2; h2 = in_v;
    }
    hist_out[gid * 3u + 0u] = h0;
    hist_out[gid * 3u + 1u] = h1;
    hist_out[gid * 3u + 2u] = h2;
}

kernel void fnx_gdn_norm_pf(device float* qkv         [[buffer(0)]],
                            device float* alpha       [[buffer(1)]],
                            device float* beta        [[buffer(2)]],
                            device const float* dt    [[buffer(3)]],
                            device const float* ssm_a [[buffer(4)]],
                            constant FnxGdnArgs& a    [[buffer(5)]],
                            uint3 tg    [[threadgroup_position_in_grid]],
                            ushort tid  [[thread_index_in_threadgroup]],
                            ushort sg   [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.y;
    const uint h_k_u = a.h_k & 0x3FFFFFFFu;
    if (tg.x < 2u * h_k_u) {
        threadgroup float part[4];
        const uint off = t * a.channels + tg.x * 128u + uint(tid);
        const float cv = qkv[off];
        const float ssq = simd_sum(cv * cv);
        if (lane == 0) part[sg] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (part[0] + part[1]) + (part[2] + part[3]);
        const float rs = rsqrt(tot / 128.0f + a.eps / 128.0f);
        qkv[off] = (rs * cv) * (1.0f / sqrt(128.0f));
    } else if (uint(tid) < a.h_v) {
        const uint h = uint(tid);
        const float v = alpha[t * a.h_v + h] + dt[h];
        const float e = exp(v), u = 1.0f + e;
        const float sp = (v > 20.0f) ? v : ((u == 1.0f) ? e : (log(u) * e / (u - 1.0f)));
        alpha[t * a.h_v + h] = exp(sp * ssm_a[h]);
        beta[t * a.h_v + h]  = 1.0f / (1.0f + exp(-beta[t * a.h_v + h]));
    }
}

// Fused 1-Pass Parallel GDN Conv1D + SiLU + Q/K L2-Norm + alpha/beta (eliminates 2x qkv DRAM round-trip & 32KB thrashing!)
// Grid: (2*h_k + h_v + 1, ceil(n_tok / 32), 1), Threads: (128, 1, 1)
kernel void fnx_gdn_conv_norm_pf(device const float* qkv_in  [[buffer(0)]],
                                 device float* qkv_out       [[buffer(1)]],
                                 device const float* hist_in [[buffer(2)]],
                                 device float* hist_out      [[buffer(3)]],
                                 device const float* conv_w  [[buffer(4)]],
                                 device float* alpha         [[buffer(5)]],
                                 device float* beta          [[buffer(6)]],
                                 device const float* dt      [[buffer(7)]],
                                 device const float* ssm_a   [[buffer(8)]],
                                 constant FnxGdnArgs& a      [[buffer(9)]],
                                 uint3 tg    [[threadgroup_position_in_grid]],
                                 ushort tid  [[thread_index_in_threadgroup]],
                                 ushort sg   [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint h_k_u = a.h_k & 0x3FFFFFFFu;
    const uint n_heads_tot = 2u * h_k_u + a.h_v;
    const uint t0 = tg.y * 32u;
    if (t0 >= a.n_tok) return;
    const uint t1 = min(t0 + 32u, a.n_tok);

    if (tg.x < n_heads_tot) {
        threadgroup float part[4];
        const uint ch = tg.x * 128u + uint(tid);
        const bool do_norm = (tg.x < 2u * h_k_u);
        const float w0 = conv_w[ch * 4u + 0u];
        const float w1 = conv_w[ch * 4u + 1u];
        const float w2 = conv_w[ch * 4u + 2u];
        const float w3 = conv_w[ch * 4u + 3u];
        float h0 = (t0 >= 3u) ? qkv_in[(t0 - 3u) * a.channels + ch] : hist_in[ch * 3u + t0];
        float h1 = (t0 >= 2u) ? qkv_in[(t0 - 2u) * a.channels + ch] : hist_in[ch * 3u + (t0 + 1u)];
        float h2 = (t0 >= 1u) ? qkv_in[(t0 - 1u) * a.channels + ch] : hist_in[ch * 3u + 2u];
        for (uint t = t0; t < t1; ++t) {
            const uint off = t * a.channels + ch;
            const float in_v = qkv_in[off];
            const float s = fma(h0, w0, fma(h1, w1, fma(h2, w2, in_v * w3)));
            float cv = s / (1.0f + exp(-s));
            h0 = h1; h1 = h2; h2 = in_v;
            if (do_norm) {
                const float ssq = simd_sum(cv * cv);
                if (lane == 0) part[sg] = ssq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float tot = (part[0] + part[1]) + (part[2] + part[3]);
                const float rs = rsqrt(tot / 128.0f + a.eps / 128.0f);
                cv = (rs * cv) * (1.0f / sqrt(128.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            qkv_out[off] = cv;
        }
        if (t1 == a.n_tok) {
            hist_out[ch * 3u + 0u] = h0;
            hist_out[ch * 3u + 1u] = h1;
            hist_out[ch * 3u + 2u] = h2;
        }
    } else if (uint(tid) < a.h_v) {
        const uint h = uint(tid);
        const float dth = dt[h];
        const float ah  = ssm_a[h];
        for (uint t = t0; t < t1; ++t) {
            const uint idx = t * a.h_v + h;
            const float v = alpha[idx] + dth;
            const float e = exp(v), u = 1.0f + e;
            const float sp = (v > 20.0f) ? v : ((u == 1.0f) ? e : (log(u) * e / (u - 1.0f)));
            alpha[idx] = exp(sp * ah);
            beta[idx]  = 1.0f / (1.0f + exp(-beta[idx]));
        }
    }
}

// 4-column ILP GDN Prefill Recurrence: 1 SIMD group = 4 cols of S[128,128], 8 SGs/TG = 32 cols/TG -> 48*4 = 192 TGs!
// 4x fewer Q/K DRAM & SRAM reads, 4x FMA/simd_sum ILP, and 100% coalesced 128-byte y flush every CH=8 tokens!
kernel void fnx_gdn_rec_pf(device uchar* state_raw   [[buffer(0)]],
                           device const float* qkv   [[buffer(1)]],
                           device const float* alpha [[buffer(2)]],
                           device const float* beta  [[buffer(3)]],
                           device float* y           [[buffer(4)]],
                           constant FnxGdnArgs& a    [[buffer(5)]],
                           uint3 tg    [[threadgroup_position_in_grid]],
                           ushort tid  [[thread_index_in_threadgroup]],
                           ushort sg   [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint CH = 8u;
    threadgroup float4 s_q[CH][32];
    threadgroup float4 s_k[CH][32];
    threadgroup float  s_v[CH][32];
    threadgroup float  s_y[CH][32];
    threadgroup float  s_g[CH];
    threadgroup float  s_be[CH];

    const uint h  = tg.x;
    const uint h_k_u = a.h_k & 0x3FFFFFFFu;
    const uint hv = a.h_v;
    const uint hk = ((a.h_k >> 31) != 0u) ? (h / (hv / h_k_u)) : (h % h_k_u);
    const uint j0 = tg.y * 32u;
    const uint jc = uint(sg) * 4u;
    const uint j  = j0 + jc;
    const uint i0 = uint(lane) * 4u;
    const float scale = 1.0f / sqrt(128.0f);

    float4 st0, st1, st2, st3;
    if (kGdnBf16) {
        device const ushort* st16 = (device const ushort*)state_raw;
        const uint r0 = ((i0 + 0u) * hv + h) * 128u + j;
        const uint r1 = ((i0 + 1u) * hv + h) * 128u + j;
        const uint r2 = ((i0 + 2u) * hv + h) * 128u + j;
        const uint r3 = ((i0 + 3u) * hv + h) * 128u + j;
        st0 = float4(fnx_bf16_to_f32(st16[r0 + 0u]), fnx_bf16_to_f32(st16[r1 + 0u]),
                     fnx_bf16_to_f32(st16[r2 + 0u]), fnx_bf16_to_f32(st16[r3 + 0u]));
        st1 = float4(fnx_bf16_to_f32(st16[r0 + 1u]), fnx_bf16_to_f32(st16[r1 + 1u]),
                     fnx_bf16_to_f32(st16[r2 + 1u]), fnx_bf16_to_f32(st16[r3 + 1u]));
        st2 = float4(fnx_bf16_to_f32(st16[r0 + 2u]), fnx_bf16_to_f32(st16[r1 + 2u]),
                     fnx_bf16_to_f32(st16[r2 + 2u]), fnx_bf16_to_f32(st16[r3 + 2u]));
        st3 = float4(fnx_bf16_to_f32(st16[r0 + 3u]), fnx_bf16_to_f32(st16[r1 + 3u]),
                     fnx_bf16_to_f32(st16[r2 + 3u]), fnx_bf16_to_f32(st16[r3 + 3u]));
    } else {
        device const float* st32 = (device const float*)state_raw;
        const uint r0 = ((i0 + 0u) * hv + h) * 128u + j;
        const uint r1 = ((i0 + 1u) * hv + h) * 128u + j;
        const uint r2 = ((i0 + 2u) * hv + h) * 128u + j;
        const uint r3 = ((i0 + 3u) * hv + h) * 128u + j;
        const float4 row0 = *(device const float4*)(st32 + r0);
        const float4 row1 = *(device const float4*)(st32 + r1);
        const float4 row2 = *(device const float4*)(st32 + r2);
        const float4 row3 = *(device const float4*)(st32 + r3);
        st0 = float4(row0.x, row1.x, row2.x, row3.x);
        st1 = float4(row0.y, row1.y, row2.y, row3.y);
        st2 = float4(row0.z, row1.z, row2.z, row3.z);
        st3 = float4(row0.w, row1.w, row2.w, row3.w);
    }

    const uint dt_ld = uint(tid) >> 5;  // 0..7
    const uint l_ld  = uint(tid) & 31u; // 0..31
    const uint q_off = hk * 128u + l_ld * 4u;
    const uint k_off = (h_k_u + hk) * 128u + l_ld * 4u;
    const uint v_off = (2u * h_k_u + h) * 128u + j0 + l_ld;

    for (uint t0 = 0u; t0 < a.n_tok; t0 += CH) {
        const uint t_ld = t0 + dt_ld;
        if (t_ld < a.n_tok) {
            const uint base = t_ld * a.channels;
            s_q[dt_ld][l_ld] = *(device const float4*)(qkv + base + q_off);
            s_k[dt_ld][l_ld] = *(device const float4*)(qkv + base + k_off);
            s_v[dt_ld][l_ld] = qkv[base + v_off];
        } else {
            s_v[dt_ld][l_ld] = 0.0f;
        }
        if (tid < CH) {
            const uint tg_t = t0 + uint(tid);
            s_g[tid]  = (tg_t < a.n_tok) ? alpha[tg_t * hv + h] : 1.0f;
            s_be[tid] = (tg_t < a.n_tok) ? beta[tg_t * hv + h]  : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint lim = min(CH, a.n_tok - t0);
        for (uint dt = 0u; dt < lim; ++dt) {
            const float4 k4 = s_k[dt][lane];
            const float4 q4 = s_q[dt][lane];
            const float g = s_g[dt], be = s_be[dt];
            const float kv0 = simd_sum(dot(st0, k4));
            const float kv1 = simd_sum(dot(st1, k4));
            const float kv2 = simd_sum(dot(st2, k4));
            const float kv3 = simd_sum(dot(st3, k4));
            const float d0 = (s_v[dt][jc + 0u] - g * kv0) * be;
            const float d1 = (s_v[dt][jc + 1u] - g * kv1) * be;
            const float d2 = (s_v[dt][jc + 2u] - g * kv2) * be;
            const float d3 = (s_v[dt][jc + 3u] - g * kv3) * be;
            st0 = fma(float4(g), st0, k4 * d0);
            st1 = fma(float4(g), st1, k4 * d1);
            st2 = fma(float4(g), st2, k4 * d2);
            st3 = fma(float4(g), st3, k4 * d3);
            const float o0 = simd_sum(dot(st0, q4));
            const float o1 = simd_sum(dot(st1, q4));
            const float o2 = simd_sum(dot(st2, q4));
            const float o3 = simd_sum(dot(st3, q4));
            if (lane == 0) {
                s_y[dt][jc + 0u] = o0 * scale;
                s_y[dt][jc + 1u] = o1 * scale;
                s_y[dt][jc + 2u] = o2 * scale;
                s_y[dt][jc + 3u] = o3 * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t_ld < a.n_tok) {
            y[(t_ld * hv + h) * 128u + j0 + l_ld] = s_y[dt_ld][l_ld];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (kGdnBf16) {
        device ushort* st16 = (device ushort*)state_raw;
        const uint r0 = ((i0 + 0u) * hv + h) * 128u + j;
        const uint r1 = ((i0 + 1u) * hv + h) * 128u + j;
        const uint r2 = ((i0 + 2u) * hv + h) * 128u + j;
        const uint r3 = ((i0 + 3u) * hv + h) * 128u + j;
        st16[r0 + 0u] = fnx_f32_to_bf16(st0.x); st16[r0 + 1u] = fnx_f32_to_bf16(st1.x);
        st16[r0 + 2u] = fnx_f32_to_bf16(st2.x); st16[r0 + 3u] = fnx_f32_to_bf16(st3.x);
        st16[r1 + 0u] = fnx_f32_to_bf16(st0.y); st16[r1 + 1u] = fnx_f32_to_bf16(st1.y);
        st16[r1 + 2u] = fnx_f32_to_bf16(st2.y); st16[r1 + 3u] = fnx_f32_to_bf16(st3.y);
        st16[r2 + 0u] = fnx_f32_to_bf16(st0.z); st16[r2 + 1u] = fnx_f32_to_bf16(st1.z);
        st16[r2 + 2u] = fnx_f32_to_bf16(st2.z); st16[r2 + 3u] = fnx_f32_to_bf16(st3.z);
        st16[r3 + 0u] = fnx_f32_to_bf16(st0.w); st16[r3 + 1u] = fnx_f32_to_bf16(st1.w);
        st16[r3 + 2u] = fnx_f32_to_bf16(st2.w); st16[r3 + 3u] = fnx_f32_to_bf16(st3.w);
    } else {
        device float* st32 = (device float*)state_raw;
        const uint r0 = ((i0 + 0u) * hv + h) * 128u + j;
        const uint r1 = ((i0 + 1u) * hv + h) * 128u + j;
        const uint r2 = ((i0 + 2u) * hv + h) * 128u + j;
        const uint r3 = ((i0 + 3u) * hv + h) * 128u + j;
        *(device float4*)(st32 + r0) = float4(st0.x, st1.x, st2.x, st3.x);
        *(device float4*)(st32 + r1) = float4(st0.y, st1.y, st2.y, st3.y);
        *(device float4*)(st32 + r2) = float4(st0.z, st1.z, st2.z, st3.z);
        *(device float4*)(st32 + r3) = float4(st0.w, st1.w, st2.w, st3.w);
    }
}

kernel void fnx_gdn_post_pf(device float* y           [[buffer(0)]],
                            device const float* z     [[buffer(1)]],
                            device const float* gamma [[buffer(2)]],
                            constant FnxGdnArgs& a    [[buffer(3)]],
                            uint3 tg    [[threadgroup_position_in_grid]],
                            ushort tid  [[thread_index_in_threadgroup]],
                            ushort sg   [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4];
    const uint off = (tg.y * a.h_v + tg.x) * 128u + uint(tid);
    const float o = y[off];
    const float ssq = simd_sum(o * o);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1]) + (part[2] + part[3]);
    const float rs = rsqrt(tot / 128.0f + a.eps);
    const float zz = z[off];
    const float gz = ((a.h_k & 0x40000000u) != 0u) ? (zz / (1.0f + exp(-zz))) : (1.0f / (1.0f + exp(-zz)));
    y[off] = ((rs * o) * gamma[tid]) * gz;
}

// FP16-gated GDN post-norm writing directly to FP16 pf_.xh (eliminates 32MB FP32 y write + fnx_act_f16!)
kernel void fnx_gdn_post_pf_f16(device const float* y     [[buffer(0)]],
                                device const half* z      [[buffer(1)]],
                                device const float* gamma [[buffer(2)]],
                                constant FnxGdnArgs& a    [[buffer(3)]],
                                device half* out_h        [[buffer(4)]],
                                uint3 tg    [[threadgroup_position_in_grid]],
                                ushort tid  [[thread_index_in_threadgroup]],
                                ushort sg   [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4];
    const uint off = (tg.y * a.h_v + tg.x) * 128u + uint(tid);
    const float o = y[off];
    const float ssq = simd_sum(o * o);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1]) + (part[2] + part[3]);
    const float rs = rsqrt(tot / 128.0f + a.eps);
    const float zz = float(z[off]);
    const float gz = ((a.h_k & 0x40000000u) != 0u) ? (zz / (1.0f + exp(-zz))) : (1.0f / (1.0f + exp(-zz)));
    const float res = ((rs * o) * gamma[tid]) * gz;
    out_h[off] = half(clamp(res, -65500.0f, 65500.0f));
}

// =================================================================================================
// Tree Speculative Verification Kernels (M <= 8, Multi-Branch PLD & BTV DFlash2 Trees)
// Zero overhead on linear path; 100% bit-exact state branching for GDN, QSA (dense+sparse), and PLE!
// =================================================================================================
struct FnxTreeArgs {
    uint n_nodes;
    uint n_base_blks;
    uint gather_map; // packed 4-bit winning node indices for fnx_qsa_commit_tree
    uint n_keep;
    int  parent[8];
    uint depth[8];
    uint anc_mask[8];
    int  fork_save[8];
    int  fork_load[8];
    int  ple_tap[32];  // [t * 4 + k]: >= 0 node idx in norm_w, < 0 hist offset (9 + tap)
    uint anc_at_d[64]; // [t * 8 + d]: ancestor node index of t at relative depth d
};

kernel void fnx_ple_conv_add_tree(device const float* hist   [[buffer(0)]],
                                  device const float* norm_w [[buffer(1)]],
                                  device const half* kw      [[buffer(2)]],
                                  device const float* gated  [[buffer(3)]],
                                  device float* R            [[buffer(4)]],
                                  constant FnxPleArgs& a     [[buffer(5)]],
                                  constant FnxTreeArgs& tr   [[buffer(6)]],
                                  uint3 tg   [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    const uint ch = tg.x * 256u + uint(tid);
    const uint t = tg.y;
    const uint hcd = a.hc * a.n_embd;
    if (ch >= hcd) return;
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) {
        const int p = tr.ple_tap[t * 4u + uint(k)];
        const float v = (p >= 0) ? norm_w[uint(p) * hcd + ch] : hist[uint(9 + p) + 9u * ch];
        acc = fma(float(kw[uint(k) + 4u * ch]), v, acc);
    }
    const float conv = acc / (1.0f + exp(-acc));
    device float* r = R + t * hcd;
    r[ch] = r[ch] + gated[t * hcd + ch] + conv;
}

[[max_total_threads_per_threadgroup(512)]]
kernel void fnx_gdn_step_tree(device uchar* state_raw     [[buffer(0)]],
                              device const float* hist_in [[buffer(1)]],
                              device const float* qkv     [[buffer(2)]],
                              device const float* alpha   [[buffer(3)]],
                              device const float* beta    [[buffer(4)]],
                              device const float* z       [[buffer(5)]],
                              device const float* conv_w  [[buffer(6)]],
                              device const float* dt      [[buffer(7)]],
                              device const float* ssm_a   [[buffer(8)]],
                              device const float* gamma   [[buffer(9)]],
                              device float* y             [[buffer(10)]],
                              constant FnxGdnArgs& a      [[buffer(11)]],
                              device float* hist_out      [[buffer(12)]],
                              device uchar* fork_st       [[buffer(13)]],
                              device float* fork_hst      [[buffer(14)]],
                              constant FnxTreeArgs& tr    [[buffer(15)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort tid  [[thread_index_in_threadgroup]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    (void)hist_out;
    constexpr int S = 128, IB = 4, RPT = S / IB;
    threadgroup float qs[S], ks[S], vs[S];
    threadgroup float red[IB][S];
    threadgroup float part[16];
    threadgroup float gb[2];

    const int h = int(tg.x);
    const int hk_cnt = int(a.h_k & 0x3FFFFFFFu);
    const int hv = int(a.h_v);
    const bool grouped_v = ((a.h_k >> 31) != 0u);
    const bool z_silu    = ((a.h_k & 0x40000000u) != 0u);
    const int hk = grouped_v ? (h / (hv / hk_cnt)) : (h % hk_cnt);
    const int cb = int(sg & 3u), ib = int(sg >> 2);
    const int j = 32 * cb + int(lane), i0 = RPT * ib;
    const float scale = 1.0f / sqrt(float(S));

    int ch = -1;
    if (tid < 128)      ch = hk * S + int(tid);
    else if (tid < 256) ch = hk_cnt * S + hk * S + int(tid - 128);
    else if (tid < 384) ch = 2 * hk_cnt * S + h * S + int(tid - 256);

    float hst[3] = {0.0f, 0.0f, 0.0f};
    float cw[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    if (ch >= 0) {
        for (int k = 0; k < 3; ++k) hst[k] = hist_in[ch * 3 + k];
        for (int k = 0; k < 4; ++k) cw[k]  = conv_w[ch * 4 + k];
    }
    float st[RPT];
    if (kGdnBf16) {
        device const ushort* st16 = (device const ushort*)state_raw;
        for (int r = 0; r < RPT; ++r) st[r] = fnx_bf16_to_f32(st16[((i0 + r) * hv + h) * S + j]);
    } else {
        device const float* st32 = (device const float*)state_raw;
        for (int r = 0; r < RPT; ++r) st[r] = st32[((i0 + r) * hv + h) * S + j];
    }

    const uint ntok = (kNtok > 0u) ? kNtok : tr.n_nodes;
    const ulong st_slot_elems = ulong(S) * ulong(hv) * ulong(S);
    const ulong hs_slot_elems = ulong(hv) * 384ul * 3ul;

    for (uint t = 0; t < ntok; ++t) {
        const int fl = tr.fork_load[t];
        if (fl >= 0) {
            const ulong so = ulong(fl) * st_slot_elems;
            if (kGdnBf16) {
                device const ushort* f16 = ((device const ushort*)fork_st) + so;
                for (int r = 0; r < RPT; ++r) st[r] = fnx_bf16_to_f32(f16[((i0 + r) * hv + h) * S + j]);
            } else {
                device const float* f32 = ((device const float*)fork_st) + so;
                for (int r = 0; r < RPT; ++r) st[r] = f32[((i0 + r) * hv + h) * S + j];
            }
            if (tid < 384) {
                device const float* fh = fork_hst + ulong(fl) * hs_slot_elems + (ulong(h) * 384ul + ulong(tid)) * 3ul;
                hst[0] = fh[0]; hst[1] = fh[1]; hst[2] = fh[2];
            }
            threadgroup_barrier(mem_flags::mem_device);
        }

        float cv = 0.0f;
        if (ch >= 0) {
            const float in_v = qkv[t * a.channels + uint(ch)];
            float s = fma(hst[0], cw[0], fma(hst[1], cw[1], fma(hst[2], cw[2], in_v * cw[3])));
            cv = s / (1.0f + exp(-s));
            hst[0] = hst[1];
            hst[1] = hst[2];
            hst[2] = in_v;
        }
        const float ssq = simd_sum(cv * cv);
        if (lane == 0) part[sg] = ssq;
        if (tid == 0) {
            const float v = alpha[t * uint(hv) + uint(h)] + dt[h];
            const float e = exp(v), u = 1.0f + e;
            const float sp = (v > 20.0f) ? v : ((u == 1.0f) ? e : (log(u) * e / (u - 1.0f)));
            gb[0] = exp(sp * ssm_a[h]);
            gb[1] = 1.0f / (1.0f + exp(-beta[t * uint(hv) + uint(h)]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            const int base = (tid < 128) ? 0 : 4;
            const float tot = (part[base] + part[base + 1]) + (part[base + 2] + part[base + 3]);
            const float rs = rsqrt(tot / float(S) + a.eps / float(S));
            const float nv = (rs * cv) * scale;
            if (tid < 128) qs[tid] = nv;
            else           ks[tid - 128] = nv;
        } else if (tid < 384) {
            vs[tid - 256] = cv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g = gb[0], be = gb[1];
        float kv = 0.0f;
        for (int r = 0; r < RPT; ++r) kv = fma(st[r], ks[i0 + r], kv);
        red[ib][j] = kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv = (red[0][j] + red[1][j]) + (red[2][j] + red[3][j]);
        const float delta = (vs[j] - g * kv) * be;

        float o = 0.0f;
        for (int r = 0; r < RPT; ++r) {
            st[r] = fma(g, st[r], ks[i0 + r] * delta);
            o = fma(st[r], qs[i0 + r], o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        red[ib][j] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o = ((red[0][j] + red[1][j]) + (red[2][j] + red[3][j])) * scale;

        const float osq = (ib == 0) ? simd_sum(o * o) : 0.0f;
        if (ib == 0 && lane == 0) part[cb] = osq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ib == 0) {
            const float tot = (part[0] + part[1]) + (part[2] + part[3]);
            const float rs = rsqrt(tot / float(S) + a.eps);
            const float zz = z[t * uint(hv * S) + uint(h * S + j)];
            const float gz = z_silu ? (zz / (1.0f + exp(-zz))) : (1.0f / (1.0f + exp(-zz)));
            y[t * uint(hv * S) + uint(h * S + j)] = ((rs * o) * gamma[j]) * gz;
        }

        const int fs = tr.fork_save[t];
        if (fs >= 0) {
            const ulong so = ulong(fs) * st_slot_elems;
            if (kGdnBf16) {
                device ushort* f16 = ((device ushort*)fork_st) + so;
                for (int r = 0; r < RPT; ++r) f16[((i0 + r) * hv + h) * S + j] = fnx_f32_to_bf16(st[r]);
            } else {
                device float* f32 = ((device float*)fork_st) + so;
                for (int r = 0; r < RPT; ++r) f32[((i0 + r) * hv + h) * S + j] = st[r];
            }
            if (tid < 384) {
                device float* fh = fork_hst + ulong(fs) * hs_slot_elems + (ulong(h) * 384ul + ulong(tid)) * 3ul;
                fh[0] = hst[0]; fh[1] = hst[1]; fh[2] = hst[2];
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// QSA Tree Prep: RoPE uses pos0 + tr.depth[t], KV writes to pos0 + t; does NOT mutate tail/dead/pooled!
// Computes per-node tree_pooled[t][0..1] for any 4-token blocks completed along t's path when sparse (>2051).
kernel void fnx_qsa_prep_tree(device const float* qfull  [[buffer(0)]],
                              device const float* kcur   [[buffer(1)]],
                              device const float* vcur   [[buffer(2)]],
                              device const float* iqraw  [[buffer(3)]],
                              device const float* ikraw  [[buffer(4)]],
                              device const float* qn     [[buffer(5)]],
                              device const float* kn     [[buffer(6)]],
                              device const float* iqn    [[buffer(7)]],
                              device const float* ikn    [[buffer(8)]],
                              device const float2* cs    [[buffer(9)]],
                              device float* qcur         [[buffer(10)]],
                              device float* qidx         [[buffer(11)]],
                              device char* kq            [[buffer(12)]],
                              device char* vq            [[buffer(13)]],
                              device half* ksc           [[buffer(14)]],
                              device half* vsc           [[buffer(15)]],
                              device const float* tail   [[buffer(16)]],
                              device half* tree_pooled   [[buffer(17)]],
                              constant FnxQsaArgs& a     [[buffer(18)]],
                              constant FnxTreeArgs& tr   [[buffer(19)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort tid  [[thread_index_in_threadgroup]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup float row[256];
    threadgroup float amax[8];
    const int r = int(tg.x);
    const int n_qh = int(a.n_head);
    const uint t = tg.y;
    const uint rope_pos = a.pos0 + tr.depth[t];
    const uint cell = a.pos0 + t;
    if (r == (n_qh + 2 * FNX_QKV + FNX_IH)) {
        const uint n_kv = rope_pos + 1u;
        if (n_kv <= FNX_BUD) return;
        const uint n_bid = n_kv >> 2;
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint b = tr.n_base_blks + bi;
            if (b >= n_bid) break;
            float m = 0.0f;
            if (tid < FNX_ID) {
                for (uint s = 0u; s < 4u; ++s) {
                    const uint p = 4u * b + s;
                    if (p < a.pos0) {
                        m += tail[(p & 3u) * FNX_ID + tid];
                    } else {
                        const uint node = tr.anc_at_d[t * 8u + (p - a.pos0)];
                        m += ikraw[node * FNX_ID + tid];
                    }
                }
                m *= 0.25f;
            }
            const float o = qsa_norm_rope(m, ikn, row, part, tid, sg, lane, FNX_ID, a.eps, cs, 4u * b, true);
            if (tid < FNX_ID) tree_pooled[(t * 2u + bi) * FNX_ID + tid] = half(clamp(o, -65500.0f, 65500.0f));
        }
        return;
    }
    if (r < n_qh) {
        const float x = qfull[(t * a.n_head + uint(r)) * 2u * FNX_QD + tid];
        const float o = qsa_norm_rope(x, qn, row, part, tid, sg, lane, FNX_QD, a.eps, cs, rope_pos, true);
        qcur[(t * a.n_head + uint(r)) * FNX_QD + tid] = o;
    } else if (r < n_qh + 2 * FNX_QKV) {
        const bool isv = (r >= n_qh + FNX_QKV);
        const uint h = uint(r - n_qh - (isv ? FNX_QKV : 0));
        float x = (isv ? vcur : kcur)[(t * FNX_QKV + h) * FNX_QD + tid];
        if (!isv) x = qsa_norm_rope(x, kn, row, part, tid, sg, lane, FNX_QD, a.eps, cs, rope_pos, true);
        float m = simd_max(fabs(x));
        if (lane == 0) amax[sg] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint g = tid >> 6;
        m = max(amax[2u * g], amax[2u * g + 1u]);
        const half sh = half(m / 127.0f);
        const float sf = float(sh);
        int q = (sf > 0.0f) ? clamp(int(rint(x / sf)), -127, 127) : 0;
        const uint rowi = cell * FNX_QKV + h;
        (isv ? vq : kq)[rowi * FNX_QD + tid] = char(q);
        if ((tid & 63u) == 0u) (isv ? vsc : ksc)[rowi * 4u + g] = sh;
    } else {
        const uint h = uint(r - n_qh - 2 * FNX_QKV);
        const float x = (tid < FNX_ID) ? iqraw[(t * FNX_IH + h) * FNX_ID + tid] : 0.0f;
        const float o = qsa_norm_rope(x, iqn, row, part, tid, sg, lane, FNX_ID, a.eps, cs, rope_pos, true);
        if (tid < FNX_ID) qidx[(t * FNX_IH + h) * FNX_ID + tid] = o;
    }
}

kernel void fnx_qsa_score_tree(device const float* qidx       [[buffer(0)]],
                               device const half* pooled      [[buffer(1)]],
                               device const half* dead        [[buffer(2)]],
                               device float* scores           [[buffer(3)]],
                               constant FnxQsaArgs& a         [[buffer(4)]],
                               device const half* tree_pooled [[buffer(5)]],
                               constant FnxTreeArgs& tr       [[buffer(6)]],
                               uint3 tg    [[threadgroup_position_in_grid]],
                               ushort sg   [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.y;
    const uint n_kv = a.pos0 + tr.depth[t] + 1u;
    const uint n_bid = n_kv >> 2;
    const uint b = tg.x * 8u + uint(sg);
    if (b > n_bid) return;
    device const half* key = (b == n_bid) ? dead :
        ((b >= tr.n_base_blks) ? (tree_pooled + (t * 2u + (b - tr.n_base_blks)) * FNX_ID) : (pooled + b * FNX_ID));
    const float4 k4 = float4(*(device const half4*)(key + uint(lane) * 4u));
    float s = 0.0f;
    #pragma unroll
    for (uint h = 0; h < FNX_IH; ++h) {
        const float4 q4 = *(device const float4*)(qidx + (t * FNX_IH + h) * FNX_ID + uint(lane) * 4u);
        const float d = simd_sum(dot(q4, k4));
        s += max(d, 0.0f);
    }
    if (b == n_bid && (n_kv & 3u) != 0u) s += 1e9f;
    if (lane == 0) scores[t * (a.max_cells / 4u + 2u) + b] = s;
}

kernel void fnx_qsa_topk_tree(device const float* scores [[buffer(0)]],
                              device int* ids            [[buffer(1)]],
                              constant FnxQsaArgs& a     [[buffer(2)]],
                              constant FnxTreeArgs& tr   [[buffer(3)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort tid  [[thread_index_in_threadgroup]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sel[4];
    threadgroup uint pref[32];
    const uint t = tg.x;
    const uint n_kv = a.pos0 + tr.depth[t] + 1u;
    const uint n_bid = n_kv >> 2;
    const uint nb = n_bid + 1u;
    device int* out = ids + t * FNX_BUD;
    device const float* sc = scores + t * (a.max_cells / 4u + 2u);
    if (n_kv <= FNX_BUD) {
        for (uint c = tid; c < n_kv; c += 1024u) out[c] = int(c);
        return;
    }
    uint prefix = 0u, pmask = 0u, need = FNX_BUD;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < nb; b += 1024u) {
            const uint k = qsa_okey(sc[b]);
            if ((k & pmask) == prefix) {
                const uint w = (b < n_bid) ? 4u : (n_kv & 3u);
                if (w) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint acc = 0u, d = 0u;
            for (int v = 255; v >= 0; --v) {
                const uint h = atomic_load_explicit(&hist[v], memory_order_relaxed);
                if (acc + h >= need) { d = uint(v); break; }
                acc += h;
            }
            sel[0] = d;
            sel[1] = need - acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sel[0] << shift;
        pmask  |= 255u << shift;
        need    = sel[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint T = prefix;
    uint base = 0u, eq_taken = 0u;
    for (uint b0 = 0u; b0 < nb; b0 += 1024u) {
        const uint b = b0 + tid;
        uint w = 0u, weq = 0u;
        if (b < nb) {
            const uint k = qsa_okey(sc[b]);
            const uint cells = (b < n_bid) ? 4u : (n_kv & 3u);
            if (k > T)       w = cells;
            else if (k == T) weq = cells;
        }
        const uint eq_before = simd_prefix_exclusive_sum(weq);
        if (lane == 31) pref[sg] = eq_before + weq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_sg = 0u, eq_tot = 0u;
        for (int i = 0; i < int(sg); ++i) eq_sg += pref[i];
        for (int i = 0; i < 32; ++i) eq_tot += pref[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint eq0 = eq_taken + eq_sg + eq_before;
        const uint take_eq = (weq && eq0 < need) ? min(weq, need - eq0) : 0u;
        const uint mine = w + take_eq;
        const uint before = simd_prefix_exclusive_sum(mine);
        if (lane == 31) pref[sg] = before + mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = base, tot = 0u;
        for (int i = 0; i < int(sg); ++i) off += pref[i];
        for (int i = 0; i < 32; ++i) tot += pref[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        off += before;
        for (uint c = 0u; c < mine; ++c) out[off + c] = int(4u * b + c);
        base += tot;
        eq_taken += eq_tot;
    }
}

template <uint QH>
kernel void fnx_qsa_attn_tree_t(device const float* qcur [[buffer(0)]],
                                device const char* kq    [[buffer(1)]],
                                device const char* vq    [[buffer(2)]],
                                device const half* ksc   [[buffer(3)]],
                                device const half* vsc   [[buffer(4)]],
                                device const int* ids    [[buffer(5)]],
                                device float* part       [[buffer(6)]],
                                constant FnxQsaArgs& a   [[buffer(7)]],
                                constant FnxTreeArgs& tr [[buffer(8)]],
                                uint3 tg    [[threadgroup_position_in_grid]],
                                ushort tid  [[thread_index_in_threadgroup]],
                                ushort sg   [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = int(QH / FNX_QKV);
    threadgroup float qs[HPG][FNX_QD];
    threadgroup float s[HPG][FNX_QCH];
    threadgroup int cid[FNX_QCH];
    const uint chunk = tg.x, g = tg.y, t = tg.z;
    const uint n_kv = a.pos0 + tr.depth[t] + 1u;
    const uint width = min(n_kv, uint(FNX_BUD));
    const uint c0 = chunk * FNX_QCH;
    device float* pp = part + ((t * FNX_QCHUNKS + chunk) * QH) * (FNX_QD + 2u);
    if (c0 >= width) {
        if (tid == 0) {
            for (int h = 0; h < HPG; ++h) {
                pp[(g * uint(HPG) + uint(h)) * (FNX_QD + 2u) + FNX_QD]      = -INFINITY;
                pp[(g * uint(HPG) + uint(h)) * (FNX_QD + 2u) + FNX_QD + 1u] = 0.0f;
            }
        }
        return;
    }
    const int nc = int(min(uint(FNX_QCH), width - c0));
    for (int h = 0; h < HPG; ++h) qs[h][tid] = qcur[(t * QH + g * uint(HPG) + uint(h)) * FNX_QD + tid];
    if (tid < FNX_QCH) {
        int raw_c = (int(tid) < nc) ? ((n_kv <= FNX_BUD) ? int(c0 + tid) : ids[t * FNX_BUD + c0 + tid]) : 0;
        if (int(tid) < nc && uint(raw_c) >= a.pos0) {
            raw_c = int(a.pos0 + tr.anc_at_d[t * 8u + (uint(raw_c) - a.pos0)]);
        }
        cid[tid] = raw_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = int(sg); c < nc; c += 8) {
        const uint rowi = uint(cid[c]) * FNX_QKV + g;
        device const char* kr = kq + rowi * FNX_QD;
        const float scl = float(ksc[rowi * 4u + (lane >> 3)]);
        float kv[8];
        for (int i = 0; i < 8; ++i) kv[i] = float(kr[lane * 8u + uint(i)]) * scl;
        for (int h = 0; h < HPG; ++h) {
            float d = 0.0f;
            for (int i = 0; i < 8; ++i) d = fma(qs[h][lane * 8u + uint(i)], kv[i], d);
            d = simd_sum(d);
            if (lane == 0) s[h][c] = d * 0.0625f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float mh[HPG], lh[HPG];
    for (int h = int(sg); h < HPG; h += 8) {
        float m = -INFINITY;
        for (int c = int(lane); c < nc; c += 32) m = max(m, s[h][c]);
        m = simd_max(m);
        float l = 0.0f;
        for (int c = int(lane); c < nc; c += 32) {
            const float p = exp(s[h][c] - m);
            s[h][c] = p;
            l += p;
        }
        l = simd_sum(l);
        if (lane == 0) { mh[h] = m; lh[h] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[HPG];
    for (int h = 0; h < HPG; ++h) acc[h] = 0.0f;
    for (int c = 0; c < nc; ++c) {
        const uint rowi = uint(cid[c]) * FNX_QKV + g;
        const float v = float(vq[rowi * FNX_QD + tid]) * float(vsc[rowi * 4u + (tid >> 6)]);
        for (int h = 0; h < HPG; ++h) acc[h] = fma(s[h][c], v, acc[h]);
    }
    for (int h = 0; h < HPG; ++h) {
        device float* o = pp + (g * uint(HPG) + uint(h)) * (FNX_QD + 2u);
        o[tid] = acc[h];
        if (tid == 0) { o[FNX_QD] = mh[h]; o[FNX_QD + 1u] = lh[h]; }
    }
}
template [[host_name("fnx_qsa_attn_tree")]]     kernel decltype(fnx_qsa_attn_tree_t<24u>) fnx_qsa_attn_tree_t<24u>;
template [[host_name("fnx_qsa_attn_tree_h16")]] kernel decltype(fnx_qsa_attn_tree_t<16u>) fnx_qsa_attn_tree_t<16u>;

kernel void fnx_qsa_merge_tree(device const float* part  [[buffer(0)]],
                               device const float* qfull [[buffer(1)]],
                               device float* y           [[buffer(2)]],
                               constant FnxQsaArgs& a    [[buffer(3)]],
                               constant FnxTreeArgs& tr  [[buffer(4)]],
                               uint3 tg   [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, t = tg.y;
    const uint n_kv = a.pos0 + tr.depth[t] + 1u;
    const uint width = min(n_kv, uint(FNX_BUD));
    const uint nc = (width + FNX_QCH - 1u) / FNX_QCH;
    device const float* pp = part + (t * FNX_QCHUNKS * a.n_head + h) * (FNX_QD + 2u);
    float M = -INFINITY;
    for (uint k = 0; k < nc; ++k) M = max(M, pp[k * a.n_head * (FNX_QD + 2u) + FNX_QD]);
    float L = 0.0f, o = 0.0f;
    for (uint k = 0; k < nc; ++k) {
        device const float* q = pp + k * a.n_head * (FNX_QD + 2u);
        const float e = exp(q[FNX_QD] - M);
        L = fma(q[FNX_QD + 1u], e, L);
        o = fma(q[tid], e, o);
    }
    o = (L > 0.0f) ? (o / L) : 0.0f;
    const float gate = qfull[(t * a.n_head + h) * 2u * FNX_QD + FNX_QD + tid];
    y[t * (a.n_head * FNX_QD) + h * FNX_QD + tid] = o * (1.0f / (1.0f + exp(-gate)));
}

// Compact winning tree path KV rows [pos0 + src_node] -> [pos0 + t] in-place (src_node >= t!)
// and commit tail/dead/pooled indexer state (grid (1, 1, 1), 256 threads; piggybacked inside encode_pending_fold!).
kernel void fnx_qsa_commit_tree(device char* kq          [[buffer(0)]],
                                device char* vq          [[buffer(1)]],
                                device half* ksc         [[buffer(2)]],
                                device half* vsc         [[buffer(3)]],
                                device const float* ikr  [[buffer(4)]],
                                device const float* ikn  [[buffer(5)]],
                                device const float2* cs  [[buffer(6)]],
                                device float* tail       [[buffer(7)]],
                                device half* dead        [[buffer(8)]],
                                device half* pooled      [[buffer(9)]],
                                constant FnxQsaArgs& a   [[buffer(10)]],
                                constant FnxTreeArgs& tr [[buffer(11)]],
                                ushort tid  [[thread_index_in_threadgroup]],
                                ushort sg   [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup float row[256];
    for (uint t = 0u; t < tr.n_keep; ++t) {
        const uint src = (tr.gather_map >> (4u * t)) & 7u;
        const uint cell = a.pos0 + t;
        if (src != t) {
            const uint scell = a.pos0 + src;
            for (uint h = 0u; h < FNX_QKV; ++h) {
                const uint sr = scell * FNX_QKV + h;
                const uint dr = cell  * FNX_QKV + h;
                kq[dr * FNX_QD + tid] = kq[sr * FNX_QD + tid];
                vq[dr * FNX_QD + tid] = vq[sr * FNX_QD + tid];
                if ((tid & 63u) == 0u) {
                    const uint g = tid >> 6;
                    ksc[dr * 4u + g] = ksc[sr * 4u + g];
                    vsc[dr * 4u + g] = vsc[sr * 4u + g];
                }
            }
        }
        const float x = (tid < FNX_ID) ? ikr[src * FNX_ID + tid] : 0.0f;
        if (tid < FNX_ID) tail[(cell & 3u) * FNX_ID + tid] = x;
        threadgroup_barrier(mem_flags::mem_device);
        if (cell == 0u) {
            const float o = qsa_norm_rope(x, ikn, row, part, tid, sg, lane, FNX_ID, a.eps, cs, 0u, false);
            if (tid < FNX_ID) dead[tid] = half(clamp(o, -65500.0f, 65500.0f));
        }
        if ((cell & 3u) == 3u) {
            float m = 0.0f;
            if (tid < FNX_ID)
                m = (((tail[tid] + tail[FNX_ID + tid]) + tail[2 * FNX_ID + tid]) + tail[3 * FNX_ID + tid]) * 0.25f;
            const uint b = cell >> 2;
            const float o = qsa_norm_rope(m, ikn, row, part, tid, sg, lane, FNX_ID, a.eps, cs, 4u * b, true);
            if (tid < FNX_ID) pooled[b * FNX_ID + tid] = half(clamp(o, -65500.0f, 65500.0f));
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// =================================================================================================
// Native qwen4exp MTP Sidecar Kernels (enorm/hnorm concat -> eh_proj, plus GPU top-1 softmax prob)
// =================================================================================================
struct FnxMtpEhArgs {
    uint  n_embd;
    uint  hc;
    uint  n_tok;
    float eps;
    uint  enorm_bf16;
    uint  hnorm_bf16;
};

// Grid (hc, n_tok), 256 threads: builds [enorm(tok_emb[t]) ; hnorm(h[t,c])] into eh_in[(t*hc+c) * 2*n_embd]
kernel void fnx_mtp_eh_concat(device const float* tok_emb [[buffer(0)]],
                              device const float* h_in    [[buffer(1)]],
                              device const uchar* enorm_p [[buffer(2)]],
                              device const uchar* hnorm_p [[buffer(3)]],
                              device float* eh_out        [[buffer(4)]],
                              constant FnxMtpEhArgs& a    [[buffer(5)]],
                              uint3 tg    [[threadgroup_position_in_grid]],
                              ushort tid  [[thread_index_in_threadgroup]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float pe[8], ph[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device const float* ep = tok_emb + t * n;
    device const float* hp = h_in + (t * a.hc + c) * n;
    device float* dst = eh_out + (t * a.hc + c) * (2u * n);

    float sse = 0.0f, ssh = 0.0f;
    for (uint d = uint(tid); d < n; d += 256u) {
        const float ev = ep[d], hv = hp[d];
        sse = fma(ev, ev, sse);
        ssh = fma(hv, hv, ssh);
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    if (lane == 0) { pe[sg] = sse; ph[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float te = 0.0f, th = 0.0f;
    for (int i = 0; i < 8; ++i) { te += pe[i]; th += ph[i]; }
    const float rse = rsqrt(te / float(n) + a.eps);
    const float rsh = rsqrt(th / float(n) + a.eps);

    device const float*  enf = (device const float*)enorm_p;
    device const ushort* enb = (device const ushort*)enorm_p;
    device const float*  hnf = (device const float*)hnorm_p;
    device const ushort* hnb = (device const ushort*)hnorm_p;
    for (uint d = uint(tid); d < n; d += 256u) {
        const float ew = a.enorm_bf16 ? fnx_bf16_to_f32(enb[d]) : enf[d];
        const float hw = a.hnorm_bf16 ? fnx_bf16_to_f32(hnb[c * n + d]) : hnf[c * n + d];
        dst[d]     = ep[d] * rse * ew;
        dst[n + d] = hp[d] * rsh * hw;
    }
}

// Split-FC MTP input RMSNorm (Qwen4-oQ4e-mtp):
// Grid (2, n_tok, 1), 256 threads:
//   tg.x == 0: RMSNorm(tok_emb[t], enorm, width=n_embd) -> norm_e[t]
//   tg.x == 1: RMSNorm(h_in[t],    hnorm, width=hc*n_embd) -> norm_h[t] (normalized over FULL hc*n_embd!)
kernel void fnx_mtp_eh_split_norm(device const float* tok_emb [[buffer(0)]],
                                  device const float* h_in    [[buffer(1)]],
                                  device const uchar* enorm_p [[buffer(2)]],
                                  device const uchar* hnorm_p [[buffer(3)]],
                                  device float* norm_e        [[buffer(4)]],
                                  device float* norm_h        [[buffer(5)]],
                                  constant FnxMtpEhArgs& a    [[buffer(6)]],
                                  uint3 tg    [[threadgroup_position_in_grid]],
                                  ushort tid  [[thread_index_in_threadgroup]],
                                  ushort sg   [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float p[8];
    const uint t = tg.y, n = a.n_embd;
    if (tg.x == 0u) {
        device const float* ep = tok_emb + t * n;
        device float* dst      = norm_e  + t * n;
        float ss = 0.0f;
        for (uint d = uint(tid); d < n; d += 256u) { const float v = ep[d]; ss = fma(v, v, ss); }
        ss = simd_sum(ss);
        if (lane == 0) p[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += p[i];
        const float rs = rsqrt(tot / float(n) + a.eps);
        device const float*  wf = (device const float*)enorm_p;
        device const ushort* wb = (device const ushort*)enorm_p;
        for (uint d = uint(tid); d < n; d += 256u) {
            const float w = a.enorm_bf16 ? fnx_bf16_to_f32(wb[d]) : wf[d];
            dst[d] = ep[d] * rs * w;
        }
    } else {
        const uint hcd = a.hc * n;
        device const float* hp = h_in   + t * hcd;
        device float* dst      = norm_h + t * hcd;
        float ss = 0.0f;
        for (uint d = uint(tid); d < hcd; d += 256u) { const float v = hp[d]; ss = fma(v, v, ss); }
        ss = simd_sum(ss);
        if (lane == 0) p[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += p[i];
        const float rs = rsqrt(tot / float(hcd) + a.eps);
        device const float*  wf = (device const float*)hnorm_p;
        device const ushort* wb = (device const ushort*)hnorm_p;
        for (uint d = uint(tid); d < hcd; d += 256u) {
            const float w = a.hnorm_bf16 ? fnx_bf16_to_f32(wb[d]) : wf[d];
            dst[d] = hp[d] * rs * w;
        }
    }
}

// Broadcast-add projected token embedding [n_tok, n_embd] into R [n_tok, hc, n_embd]
// Grid (ceil(n_embd / 256), hc, n_tok), 256 threads
kernel void fnx_mtp_add_emb_bcast(device const float* proj_e [[buffer(0)]],
                                  device float* R_dst        [[buffer(1)]],
                                  constant FnxMtpEhArgs& a   [[buffer(2)]],
                                  uint3 tg   [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * 256u + uint(tid);
    if (d >= a.n_embd) return;
    const uint c = tg.y, t = tg.z;
    R_dst[(t * a.hc + c) * a.n_embd + d] += proj_e[t * a.n_embd + d];
}

// Parallel 128-TG fused argmax + exact top-1 softmax probability for MTP (replaces serial 1-TG 248K exp loop!)
// Pass 1: Grid (128, 1), TG (256, 1) -> online max + sum_exp over all vocab entries
kernel void fnx_mtp_argmax_prob_part(device const float* logits [[buffer(0)]],
                                     device float* part_val     [[buffer(1)]],
                                     device uint* part_idx      [[buffer(2)]],
                                     device float* part_sum     [[buffer(3)]],
                                     constant FnxArgmaxArgs& a  [[buffer(4)]],
                                     uint3 tg    [[threadgroup_position_in_grid]],
                                     ushort tid  [[thread_index_in_threadgroup]],
                                     ushort sg   [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    threadgroup float sl[8];
    const uint p = tg.x;
    const uint stride = a.n_parts * 256u;
    float best = -INFINITY;
    uint  bidx = 0u;
    float sum  = 0.0f;
    for (uint i = p * 256u + uint(tid); i < a.vocab_size; i += stride) {
        const float v = logits[i];
        if (v > best) {
            sum = (best > -INFINITY) ? (sum * exp(best - v) + 1.0f) : 1.0f;
            best = v;
            bidx = i;
        } else {
            sum += exp(v - best);
        }
    }
    float sm = best;
    uint  si_l = bidx;
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(sm, o);
        const uint  oi = simd_shuffle_xor(si_l, o);
        if (ov > sm || (ov == sm && oi < si_l)) { sm = ov; si_l = oi; }
    }
    const float s_sum = simd_sum((best > -INFINITY) ? (sum * exp(best - sm)) : 0.0f);
    if (lane == 0) { sv[sg] = sm; si[sg] = si_l; sl[sg] = s_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mb = sv[0]; uint mi = si[0];
        for (int i = 1; i < 8; ++i) {
            if (sv[i] > mb || (sv[i] == mb && si[i] < mi)) { mb = sv[i]; mi = si[i]; }
        }
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) {
            if (sv[i] > -INFINITY) tot += sl[i] * exp(sv[i] - mb);
        }
        part_val[p] = mb;
        part_idx[p] = mi;
        part_sum[p] = tot;
    }
}

// Pass 2: Grid (1, 1), TG (256, 1) -> reduces 128 partial (max, idx, sum_exp) to out_tok[0] + out_prob[0]
kernel void fnx_mtp_argmax_prob_final(device const float* part_val [[buffer(0)]],
                                      device const uint* part_idx  [[buffer(1)]],
                                      device const float* part_sum [[buffer(2)]],
                                      device int* out_tok          [[buffer(3)]],
                                      device float* out_prob       [[buffer(4)]],
                                      constant FnxArgmaxArgs& a    [[buffer(5)]],
                                      ushort tid  [[thread_index_in_threadgroup]],
                                      ushort sg   [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    threadgroup float sl[8];
    float best = -INFINITY;
    uint  bidx = 0u;
    float sum  = 0.0f;
    for (uint i = uint(tid); i < a.n_parts; i += 256u) {
        const float v = part_val[i];
        const uint  ix = part_idx[i];
        const float l = part_sum[i];
        if (v > best || (v == best && ix < bidx)) {
            sum = (best > -INFINITY) ? (sum * exp(best - v) + l) : l;
            best = v;
            bidx = ix;
        } else if (v > -INFINITY) {
            sum += l * exp(v - best);
        }
    }
    float sm = best;
    uint  si_l = bidx;
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(sm, o);
        const uint  oi = simd_shuffle_xor(si_l, o);
        if (ov > sm || (ov == sm && oi < si_l)) { sm = ov; si_l = oi; }
    }
    const float s_sum = simd_sum((best > -INFINITY) ? (sum * exp(best - sm)) : 0.0f);
    if (lane == 0) { sv[sg] = sm; si[sg] = si_l; sl[sg] = s_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mb = sv[0]; uint mi = si[0];
        for (int i = 1; i < 8; ++i) {
            if (sv[i] > mb || (sv[i] == mb && si[i] < mi)) { mb = sv[i]; mi = si[i]; }
        }
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) {
            if (sv[i] > -INFINITY) tot += sl[i] * exp(sv[i] - mb);
        }
        out_tok[0]  = int(mi);
        out_prob[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

// Grid (1, 1), 256 threads: legacy top1_prob kept for compatibility
kernel void fnx_mtp_top1_prob(device const float* logits [[buffer(0)]],
                              device const int* out_tok  [[buffer(1)]],
                              device float* out_prob     [[buffer(2)]],
                              constant FnxArgmaxArgs& a  [[buffer(3)]],
                              ushort tid  [[thread_index_in_threadgroup]],
                              ushort sg   [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sp[8];
    const int best = out_tok[0];
    const float mv = logits[uint(best)];
    float z = 0.0f;
    for (uint i = uint(tid); i < a.vocab_size; i += 256u) {
        z += exp(logits[i] - mv);
    }
    z = simd_sum(z);
    if (lane == 0) sp[sg] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sp[i];
        out_prob[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

// Fast 1-shot GPU Q6_K -> Q4_0 shadow lm_head repacker for MTP draft speed (~1.5 ms on M1 Max, 100% lossless target verify!)
struct FnxRepackArgs {
    uint rows;
    uint cols;
    uint src_rb;
    uint dst_rb;
};

kernel void fnx_repack_q6k_to_q4_0(device const uchar* src    [[buffer(0)]],
                                   device uchar* dst          [[buffer(1)]],
                                   constant FnxRepackArgs& a  [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    const uint nb = a.cols >> 5;
    const uint tot = a.rows * nb;
    if (gid >= tot) return;
    const uint r = gid / nb;
    const uint u = gid % nb;
    device const uchar* row = src + ulong(r) * ulong(a.src_rb);
    device const uchar* b = row + ulong(u >> 3) * 210ul;
    const int ui = int(u & 7u);
    const int h = ui >> 2;
    const int qid = ui & 3;
    device const ushort* ql = (device const ushort*)(b + 64 * h + ((qid & 1) ? 32 : 0));
    device const ushort* qh = (device const ushort*)(b + 128 + 32 * h);
    device const char*   sc = (device const char*)(b + 192 + 8 * h);
    const float d6 = rd_f16(b + 208);
    const float ds0 = d6 * float(sc[2 * qid]);
    const float ds1 = d6 * float(sc[2 * qid + 1]);
    const uint ql_shr = (qid >= 2) ? 4u : 0u;
    const uint qh_shr = uint(2 * qid);

    float vals[32];
    float amax = 0.0f;
    float max_v = 0.0f;
    #pragma unroll
    for (int half16 = 0; half16 < 2; ++half16) {
        const float ds = (half16 == 0) ? ds0 : ds1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int jj = 4 * half16 + j;
            const uint ql4 = uint(ql[2 * jj]) | (uint(ql[2 * jj + 1]) << 16);
            const uint qh4 = uint(qh[2 * jj]) | (uint(qh[2 * jj + 1]) << 16);
            const uint qlo = (ql4 >> ql_shr) & 0x0F0F0F0Fu;
            const uint qhi = ((qh4 >> qh_shr) & 0x03030303u) << 4;
            const float4 qv = (float4(as_type<uchar4>(qlo | qhi)) - 32.0f) * ds;
            vals[4 * jj + 0] = qv.x;
            vals[4 * jj + 1] = qv.y;
            vals[4 * jj + 2] = qv.z;
            vals[4 * jj + 3] = qv.w;
            if (fabs(qv.x) > amax) { amax = fabs(qv.x); max_v = qv.x; }
            if (fabs(qv.y) > amax) { amax = fabs(qv.y); max_v = qv.y; }
            if (fabs(qv.z) > amax) { amax = fabs(qv.z); max_v = qv.z; }
            if (fabs(qv.w) > amax) { amax = fabs(qv.w); max_v = qv.w; }
        }
    }
    const float d4 = max_v / -8.0f;
    const float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
    device uchar* out = dst + ulong(r) * ulong(a.dst_rb) + ulong(u) * 18ul;
    *(device half*)out = half(d4);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint lo = uint(clamp(int(vals[j]      * id4 + 8.5f), 0, 15));
        const uint hi = uint(clamp(int(vals[j + 16] * id4 + 8.5f), 0, 15));
        out[2 + j] = uchar(lo | (hi << 4));
    }
}

// =================================================================================================
// Flash-Next ANE Co-Execution Pack/Unpack Kernels (coalesced 32x32 SRAM transpose for conv4d IOSurfaces)
// =================================================================================================
struct FnxAnePackArgs {
    uint n_embd;      // 2560
    uint n_tok;       // total tokens in prefill chunk
    uint tok_off;     // starting token index for this ANE sub-block
    uint block_rows;  // 256 (or 64/32)
    uint row_stride;  // input/output row stride in halfs
    uint has_inv1;    // 1 if SmoothQuant inv1 buffer provided
};

// Pass 1 — Grid (block_rows, 1), 256 threads: computes per-token max abs r[t] into ane_in[n_embd * stride + t]
kernel void fnx_ane_rmax_c4d(device const float* x      [[buffer(0)]],
                             device const float* inv1   [[buffer(1)]],
                             device half* ane_in        [[buffer(2)]],
                             constant FnxAnePackArgs& a [[buffer(3)]],
                             uint3 tg    [[threadgroup_position_in_grid]],
                             ushort tid  [[thread_index_in_threadgroup]],
                             ushort sg   [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float smax[8];
    const uint t = tg.x;
    const uint gt = a.tok_off + t;
    if (gt >= a.n_tok) {
        if (tid == 0) ane_in[ulong(a.n_embd) * a.row_stride + t] = 1.0h;
        return;
    }
    device const float* xr = x + ulong(gt) * a.n_embd;
    float mx = 0.0f;
    for (uint d = uint(tid); d < a.n_embd; d += 256u) {
        const float v = a.has_inv1 ? (xr[d] * inv1[d]) : xr[d];
        mx = max(mx, fabs(v));
    }
    mx = simd_max(mx);
    if (lane == 0) smax[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float r = 0.0f;
        for (int i = 0; i < 8; ++i) r = max(r, smax[i]);
        ane_in[ulong(a.n_embd) * a.row_stride + t] = half(clamp(r, 1e-4f, 65500.0f));
    }
}

// Pass 2 — Grid (n_embd/32, block_rows/32), 256 threads: 100% coalesced 32x32 SRAM transpose pack!
kernel void fnx_ane_pack_c4d(device const float* x      [[buffer(0)]],
                             device const float* inv1   [[buffer(1)]],
                             device half* ane_in        [[buffer(2)]],
                             constant FnxAnePackArgs& a [[buffer(3)]],
                             uint3 tg   [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half tile[32][33]; // +1 bank-conflict-free padding
    threadgroup float inv1_s[32];
    threadgroup float invr_s[32];
    const uint c0 = tg.x * 32u;
    const uint t0 = tg.y * 32u;
    const uint lx = tid & 31u;
    const uint ly = tid >> 5; // 0..7
    if (tid < 32u) {
        inv1_s[tid] = a.has_inv1 ? inv1[c0 + tid] : 1.0f;
        const uint gt = a.tok_off + t0 + tid;
        const float r = (gt < a.n_tok) ? float(ane_in[ulong(a.n_embd) * a.row_stride + t0 + tid]) : 1.0f;
        invr_s[tid] = (r > 0.0f) ? (1.0f / r) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc_c = inv1_s[lx];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint tr = ly + k * 8u;
        const uint gt = a.tok_off + t0 + tr;
        half h = 0.0h;
        if (gt < a.n_tok) {
            const float v = x[ulong(gt) * a.n_embd + c0 + lx] * sc_c * invr_s[tr];
            h = half(clamp(v, -1.0f, 1.0f));
        }
        tile[tr][lx] = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Coalesced writes along t (lx = 0..31 contiguous in ane_in!)
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint cr = ly + k * 8u;
        ane_in[ulong(c0 + cr) * a.row_stride + (t0 + lx)] = tile[lx][cr];
    }
}

// Grid (n_embd/32, ceil(sub_toks/32)), 256 threads: 100% coalesced 32x32 SRAM transpose unpack!
kernel void fnx_ane_unpack_c4d(device const half* ane_out [[buffer(0)]],
                               device float* y_out        [[buffer(1)]],
                               constant FnxAnePackArgs& a [[buffer(2)]],
                               uint3 tg   [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half tile[32][33];
    const uint c0 = tg.x * 32u;
    const uint t0 = tg.y * 32u;
    const uint lx = tid & 31u;
    const uint ly = tid >> 5;
    // Coalesced reads along t (lx = 0..31 contiguous in ane_out!)
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint cr = ly + k * 8u;
        tile[cr][lx] = ane_out[ulong(c0 + cr) * a.row_stride + (t0 + lx)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Coalesced writes along c (lx = 0..31 contiguous in y_out!)
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint tr = ly + k * 8u;
        const uint gt = a.tok_off + t0 + tr;
        if (gt < a.n_tok) {
            y_out[ulong(gt) * a.n_embd + c0 + lx] = float(tile[lx][tr]);
        }
    }
}

// =================================================================================================
// Universal G4-Plan MoE Kernels (M=1 & Batched M>=2) for ALL Remaining GGML Formats (IQ*, Q2_K, Q3_K, Q4_1, Q5_0/1, Q2_0)
// Matches gemma4.metal::G4MoeArgs & G4_P_* plan layout 1:1 (16 rows/TG GU, 32 rows/TG DN, 256 thr/TG, 4-tok weight reuse!)
// =================================================================================================
#define FNX_G4_P_NACT 0u
#define FNX_G4_P_EID  8u
#define FNX_G4_P_OFF  8200u
#define FNX_G4_P_CNT  16392u
#define FNX_G4_P_TOK  24584u
#define FNX_G4_P_SLT  57352u

struct FnxG4MoeArgs {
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
    uint tile_m;
};

static inline float fnx_g4_gate_act(float x, uint is_silu) {
    if (is_silu != 0u) return x / (1.0f + exp(-x));
    constexpr float kS = 0.7978845608028654f;
    constexpr float kC = 0.044715f;
    const float inner = clamp(kS * x * fma(kC * x, x, 1.0f), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + precise::tanh(inner));
}

template <int F>
kernel void fnx_g4_moe_gu1_t(device const uchar* w_gu   [[buffer(0)]],
                             device const float* x      [[buffer(1)]],
                             device float* moe_h        [[buffer(2)]],
                             device const uint* plan    [[buffer(3)]],
                             constant FnxG4MoeArgs& a   [[buffer(4)]],
                             device const uchar* w_up_s [[buffer(5)]],
                             uint2 tg                   [[threadgroup_position_in_grid]],
                             ushort sg                  [[simdgroup_index_in_threadgroup]],
                             ushort lane                [[thread_index_in_simdgroup]],
                             ushort tid                 [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, 256);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ai = tg.y;
    if (ai >= plan[FNX_G4_P_NACT]) return;
    const uint e    = plan[FNX_G4_P_EID + ai];
    const uint off0 = plan[FNX_G4_P_OFF + ai];
    const uint slt  = plan[FNX_G4_P_SLT + off0];
    const uint row  = tg.x * 16u + uint(sg) * 2u + uint(lane >> 4);
    const uint rl   = uint(lane & 15u);
    if (row >= a.n_ff_exp) return;

    device const uchar* g_base = w_gu + ulong(e) * a.gu_stride + a.gate_off;
    device const uchar* u_base = a.separate_up
        ? (w_up_s + ulong(e) * a.gu_stride)
        : (w_gu + ulong(e) * a.gu_stride + a.up_off);
    device const uchar* gr = g_base + ulong(row) * a.gu_row;
    device const uchar* ur = u_base + ulong(row) * a.gu_row;

    constexpr uint UNIT = FnxFmt<F>::UNIT;
    const uint nu = a.n_embd / UNIT;
    FnxXIndexed<1> xa;
    xa.base = x;
    xa.off[0] = 0u;
    float ag[1] = {0.0f}, au[1] = {0.0f};
    for (uint u = rl; u < nu; u += 16u) {
        FnxDec<F>::dot_acc(gr, int(u), xa, u * UNIT, ag, tab);
        FnxDec<F>::dot_acc(ur, int(u), xa, u * UNIT, au, tab);
    }
    const float sgv = lane_sum<16>(ag[0]);
    const float suv = lane_sum<16>(au[0]);
    if (rl == 0u) {
        moe_h[ulong(slt) * a.n_ff_exp + row] = fnx_g4_gate_act(sgv, (a.tile_m >> 16) & 1u) * suv;
    }
}

template <int F>
kernel void fnx_g4_moe_gu_t(device const uchar* w_gu   [[buffer(0)]],
                            device const float* x_all  [[buffer(1)]],
                            device float* moe_h        [[buffer(2)]],
                            device const uint* plan    [[buffer(3)]],
                            constant FnxG4MoeArgs& a   [[buffer(4)]],
                            device const uchar* w_up_s [[buffer(5)]],
                            uint2 tg                   [[threadgroup_position_in_grid]],
                            ushort sg                  [[simdgroup_index_in_threadgroup]],
                            ushort lane                [[thread_index_in_simdgroup]],
                            ushort tid                 [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, 256);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ai = tg.y;
    if (ai >= plan[FNX_G4_P_NACT]) return;
    const uint e    = plan[FNX_G4_P_EID + ai];
    const uint off0 = plan[FNX_G4_P_OFF + ai];
    const uint cnt  = plan[FNX_G4_P_CNT + ai];
    const uint row  = tg.x * 16u + uint(sg) * 2u + uint(lane >> 4);
    const uint rl   = uint(lane & 15u);
    if (row >= a.n_ff_exp) return;

    device const uchar* g_base = w_gu + ulong(e) * a.gu_stride + a.gate_off;
    device const uchar* u_base = a.separate_up
        ? (w_up_s + ulong(e) * a.gu_stride)
        : (w_gu + ulong(e) * a.gu_stride + a.up_off);
    device const uchar* gr = g_base + ulong(row) * a.gu_row;
    device const uchar* ur = u_base + ulong(row) * a.gu_row;

    constexpr uint UNIT = FnxFmt<F>::UNIT;
    const uint nu = a.n_embd / UNIT;
    const uint is_silu = (a.tile_m >> 16) & 1u;
    for (uint p0 = 0u; p0 < cnt; p0 += 4u) {
        const uint ne = min(4u, cnt - p0);
        uint toks[4], slts[4];
        FnxXIndexed<4> xa;
        xa.base = x_all;
        for (uint i = 0u; i < 4u; ++i) {
            const uint pi = off0 + p0 + ((i < ne) ? i : 0u);
            toks[i] = plan[FNX_G4_P_TOK + pi];
            slts[i] = plan[FNX_G4_P_SLT + pi];
            xa.off[i] = toks[i] * a.n_embd;
        }
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint u = rl; u < nu; u += 16u) {
            FnxDec<F>::dot_acc(gr, int(u), xa, u * UNIT, ag, tab);
            FnxDec<F>::dot_acc(ur, int(u), xa, u * UNIT, au, tab);
        }
        for (uint i = 0u; i < ne; ++i) {
            const float sgv = lane_sum<16>(ag[i]);
            const float suv = lane_sum<16>(au[i]);
            if (rl == 0u) {
                moe_h[(ulong(toks[i]) * a.topk + slts[i]) * a.n_ff_exp + row] = fnx_g4_gate_act(sgv, is_silu) * suv;
            }
        }
    }
}

template <int F>
kernel void fnx_g4_moe_dn1_t(device const uchar* w_dn  [[buffer(0)]],
                             device const float* moe_h [[buffer(1)]],
                             device float* moe_ye      [[buffer(2)]],
                             device const uint* plan   [[buffer(3)]],
                             constant FnxG4MoeArgs& a  [[buffer(4)]],
                             uint2 tg                  [[threadgroup_position_in_grid]],
                             ushort sg                 [[simdgroup_index_in_threadgroup]],
                             ushort lane               [[thread_index_in_simdgroup]],
                             ushort tid                [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, 256);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ai = tg.y;
    if (ai >= plan[FNX_G4_P_NACT]) return;
    const uint e    = plan[FNX_G4_P_EID + ai];
    const uint off0 = plan[FNX_G4_P_OFF + ai];
    const uint slt  = plan[FNX_G4_P_SLT + off0];
    const uint row  = tg.x * 32u + uint(sg) * 4u + uint(lane >> 3);
    const uint rl   = uint(lane & 7u);
    if (row >= a.n_embd) return;

    device const uchar* dr = w_dn + ulong(e) * a.d_stride + ulong(row) * a.d_row;
    constexpr uint UNIT = FnxFmt<F>::UNIT;
    const uint nu = a.n_ff_exp / UNIT;
    FnxXIndexed<1> xa;
    xa.base = moe_h + ulong(slt) * a.n_ff_exp;
    xa.off[0] = 0u;
    float acc[1] = {0.0f};
    for (uint u = rl; u < nu; u += 8u) {
        FnxDec<F>::dot_acc(dr, int(u), xa, u * UNIT, acc, tab);
    }
    const float s = lane_sum<8>(acc[0]);
    if (rl == 0u) moe_ye[ulong(slt) * a.n_embd + row] = s;
}

template <int F>
kernel void fnx_g4_moe_dn_t(device const uchar* w_dn  [[buffer(0)]],
                            device const float* moe_h [[buffer(1)]],
                            device float* moe_ye      [[buffer(2)]],
                            device const uint* plan   [[buffer(3)]],
                            constant FnxG4MoeArgs& a  [[buffer(4)]],
                            uint2 tg                  [[threadgroup_position_in_grid]],
                            ushort sg                 [[simdgroup_index_in_threadgroup]],
                            ushort lane               [[thread_index_in_simdgroup]],
                            ushort tid                [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[FnxFmt<F>::TAB];
    if (FnxFmt<F>::TAB > 1) {
        fnx_load_tab<F>(tab, tid, 256);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ai = tg.y;
    if (ai >= plan[FNX_G4_P_NACT]) return;
    const uint e    = plan[FNX_G4_P_EID + ai];
    const uint off0 = plan[FNX_G4_P_OFF + ai];
    const uint cnt  = plan[FNX_G4_P_CNT + ai];
    const uint row  = tg.x * 32u + uint(sg) * 4u + uint(lane >> 3);
    const uint rl   = uint(lane & 7u);
    if (row >= a.n_embd) return;

    device const uchar* dr = w_dn + ulong(e) * a.d_stride + ulong(row) * a.d_row;
    constexpr uint UNIT = FnxFmt<F>::UNIT;
    const uint nu = a.n_ff_exp / UNIT;
    for (uint p0 = 0u; p0 < cnt; p0 += 4u) {
        const uint ne = min(4u, cnt - p0);
        uint toks[4], slts[4];
        FnxXIndexed<4> xa;
        xa.base = moe_h;
        for (uint i = 0u; i < 4u; ++i) {
            const uint pi = off0 + p0 + ((i < ne) ? i : 0u);
            toks[i] = plan[FNX_G4_P_TOK + pi];
            slts[i] = plan[FNX_G4_P_SLT + pi];
            xa.off[i] = (toks[i] * a.topk + slts[i]) * a.n_ff_exp;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint u = rl; u < nu; u += 8u) {
            FnxDec<F>::dot_acc(dr, int(u), xa, u * UNIT, acc, tab);
        }
        for (uint i = 0u; i < ne; ++i) {
            const float s = lane_sum<8>(acc[i]);
            if (rl == 0u) moe_ye[(ulong(toks[i]) * a.topk + slts[i]) * a.n_embd + row] = s;
        }
    }
}

#define FNX_G4_MOE_INST(NAME, F) \
    template [[host_name("fnx_g4_moe_gu1_" #NAME)]] kernel decltype(fnx_g4_moe_gu1_t<F>) fnx_g4_moe_gu1_t<F>; \
    template [[host_name("fnx_g4_moe_gu_" #NAME)]]  kernel decltype(fnx_g4_moe_gu_t<F>)  fnx_g4_moe_gu_t<F>; \
    template [[host_name("fnx_g4_moe_dn1_" #NAME)]] kernel decltype(fnx_g4_moe_dn1_t<F>) fnx_g4_moe_dn1_t<F>; \
    template [[host_name("fnx_g4_moe_dn_" #NAME)]]  kernel decltype(fnx_g4_moe_dn_t<F>)  fnx_g4_moe_dn_t<F>;

FNX_G4_MOE_INST(q4_1,    FNX_Q4_1)
FNX_G4_MOE_INST(q5_0,    FNX_Q5_0)
FNX_G4_MOE_INST(q5_1,    FNX_Q5_1)
FNX_G4_MOE_INST(q2_0,    FNX_Q2_0)
FNX_G4_MOE_INST(q2_k,    FNX_Q2_K)
FNX_G4_MOE_INST(q3_k,    FNX_Q3_K)
FNX_G4_MOE_INST(iq4_nl,  FNX_IQ4_NL)
FNX_G4_MOE_INST(iq4_xs,  FNX_IQ4_XS)
FNX_G4_MOE_INST(iq3_s,   FNX_IQ3_S)
FNX_G4_MOE_INST(iq3_xxs, FNX_IQ3_XXS)
FNX_G4_MOE_INST(iq2_xxs, FNX_IQ2_XXS)
FNX_G4_MOE_INST(iq2_xs,  FNX_IQ2_XS)
FNX_G4_MOE_INST(iq2_s,   FNX_IQ2_S)
