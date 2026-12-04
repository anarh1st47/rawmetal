// Shared Host (C++20) <-> Device (Metal Shading Language) ABI Header.
// Single source of truth for cross-TU parameter structs so host/shader layout drift
// becomes a compile-time error instead of silent GPU memory corruption.
#pragma once

#ifdef __METAL_VERSION__
    #define MOMETAL_U32  uint
    #define MOMETAL_I32  int
    #define MOMETAL_U16  ushort
    #define MOMETAL_I16  short
    #define MOMETAL_F32  float
#else
    #include <cstdint>
    #include <type_traits>
    #define MOMETAL_U32  uint32_t
    #define MOMETAL_I32  int32_t
    #define MOMETAL_U16  uint16_t
    #define MOMETAL_I16  int16_t
    #define MOMETAL_F32  float
    namespace mi {
#endif

struct QmmParams {
    MOMETAL_U32 M;
    MOMETAL_U32 N;
    MOMETAL_U32 K;
    MOMETAL_U32 add_residual;
};

struct QmmSkParams {
    MOMETAL_U32 M;
    MOMETAL_U32 N;
    MOMETAL_U32 K;
    MOMETAL_U32 add_residual;
    MOMETAL_U32 sk;
};

struct QmmSkNormParams {
    MOMETAL_U32 M;
    MOMETAL_U32 N;
    MOMETAL_U32 K;
    MOMETAL_U32 add_residual;
    MOMETAL_U32 sk;
    MOMETAL_F32 eps;
};

struct EmbedParams {
    MOMETAL_U32 M;
    MOMETAL_U32 D;
    MOMETAL_U32 V; // Clamps tok < V (with legacy float-eps ABI guard if V >= 0x10000000u)
};

struct NormParams {
    MOMETAL_U32 M;
    MOMETAL_U32 D;
    MOMETAL_F32 eps;
};

struct ArgmaxOut {
    MOMETAL_U32 idx;
    MOMETAL_F32 val;
};

struct LogitCand {
    MOMETAL_F32 val;
    MOMETAL_U32 id;
};

struct VerifyCompactParams {
    MOMETAL_U32 V;
    MOMETAL_U32 n_parts;
    MOMETAL_U32 max_cands;
    MOMETAL_F32 margin;
    MOMETAL_F32 repeat_penalty;
};

struct DraftSampleParams {
    MOMETAL_U32 V;
    MOMETAL_U32 n_parts;
    MOMETAL_F32 inv_temp;
    MOMETAL_F32 margin;
    MOMETAL_U32 seed_lo;
    MOMETAL_U32 seed_hi;
    MOMETAL_U32 top_k;
    MOMETAL_F32 top_p;
};

struct DraftBatchParams {
    MOMETAL_U32 B;
    MOMETAL_U32 V;
    MOMETAL_U32 n_parts;
    MOMETAL_F32 inv_temp;
    MOMETAL_F32 margin;
    MOMETAL_U32 seed_lo;
    MOMETAL_U32 seed_hi;
    MOMETAL_U32 top_k;
    MOMETAL_F32 top_p;
    MOMETAL_U32 greedy;
    MOMETAL_U32 out_tok_idx[8];
    MOMETAL_I32 out_alt0_idx[8];
    MOMETAL_I32 out_alt1_idx[8];
    MOMETAL_U32 out_dist_idx[8];
};

struct AneShareParams {
    MOMETAL_U32 M;
    MOMETAL_U32 HID;
    MOMETAL_U32 INTER;
    MOMETAL_U32 SUB;
    MOMETAL_U32 DK;
    MOMETAL_U32 n_subblocks;
    MOMETAL_U32 lin_base_w[16];
    MOMETAL_U32 lin_chunk_w[16];
    MOMETAL_U32 lin_hdr_w[16];
};

struct BitScreenParams {
    MOMETAL_U32 V;
    MOMETAL_U32 B;
    MOMETAL_U32 n_extra;
    MOMETAL_U32 R;
};

struct UnifiedAttnParams {
    MOMETAL_U32 Q_batch;
    MOMETAL_U32 kv_len;
    MOMETAL_U32 q_start_pos;
    MOMETAL_U32 num_splits;
    MOMETAL_F32 scale_log2;
    MOMETAL_U32 window_size;
    MOMETAL_U32 sink_tokens;
    MOMETAL_U32 ring_capacity;
    MOMETAL_U32 mask_mode;
    MOMETAL_U32 mask_base_pos;
    MOMETAL_U32 min_q_pos;
    MOMETAL_U32 max_q_pos;
    MOMETAL_U32 use_page_table;
    MOMETAL_U32 num_active_pages;
    MOMETAL_U32 page_table_stride;
    MOMETAL_U32 num_q_heads;
    MOMETAL_U32 num_kv_heads;
    MOMETAL_U32 head_dim;
    MOMETAL_U32 flags;
    MOMETAL_U32 pad0;
};

struct FullAttnParams {
    MOMETAL_U32 M;
    MOMETAL_U32 Hq;
    MOMETAL_U32 Hkv;
    MOMETAL_U32 D;
    MOMETAL_U32 rotary_dim;
    MOMETAL_U32 pos;
    MOMETAL_U32 kv_len;
    MOMETAL_F32 rope_theta;
    MOMETAL_F32 eps;
    MOMETAL_F32 scale;
    MOMETAL_U32 num_splits;
    MOMETAL_I32 rope_offset;
    MOMETAL_U32 win_sink;
    MOMETAL_U32 win_recent;
};

struct QuestParams {
    MOMETAL_U32 kv_len;
    MOMETAL_U32 Hq;
    MOMETAL_U32 Hkv;
    MOMETAL_U32 M;
    MOMETAL_U32 start_page;
    MOMETAL_U32 end_page;
    MOMETAL_U32 total_pages;
    MOMETAL_U32 sink_pages;
    MOMETAL_U32 recent_start_page;
    MOMETAL_U32 budget_pages;
    MOMETAL_U32 max_active_pages;
    MOMETAL_U32 score_stride;
};

struct KvCopyPageParams {
    MOMETAL_U32 src_entry;
    MOMETAL_U32 dst_entry;
    MOMETAL_U32 Hkv;
    MOMETAL_U32 D;
    MOMETAL_U32 num_tokens;
    MOMETAL_U32 kv_bits;
    MOMETAL_U32 pad0;
    MOMETAL_U32 pad1;
};

struct KvPagedTransferParams {
    MOMETAL_U32 start_tok;
    MOMETAL_U32 num_tokens;
    MOMETAL_U32 Hkv;
    MOMETAL_U32 D;
    MOMETAL_U32 kv_bits;
    MOMETAL_U32 dir;
    MOMETAL_U32 flat_offset;
    MOMETAL_U32 pad0;
};

struct MoeRouterParams {
    MOMETAL_U32 M;
    MOMETAL_U32 H;
    MOMETAL_U32 E;
    MOMETAL_U32 K_top;
    MOMETAL_U32 router_is_bf16;
    MOMETAL_U32 norm_topk;
    MOMETAL_U32 has_shared_gate;
    MOMETAL_U32 pad0;
};

struct MoeExecParams {
    MOMETAL_U32 M;
    MOMETAL_U32 N;           // output rows (I_exp for SwiGLU, H for Down)
    MOMETAL_U32 K;           // inner dim (H for SwiGLU, I_exp for Down)
    MOMETAL_U32 K_top;
    MOMETAL_U32 E;           // total routed experts
    MOMETAL_U32 I_sh;        // shared expert intermediate dim
    MOMETAL_U32 w_slot_u32;  // stride between expert slots in uint32 elements
    MOMETAL_U32 sb_slot_u16; // stride between expert slots in uint16 elements
    MOMETAL_U32 has_shared;  // 1 when shared expert is folded into down_acc / scatter_add
    MOMETAL_U32 pad0;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(QmmParams)             == 16,  "QmmParams ABI mismatch");
static_assert(sizeof(QmmSkParams)           == 20,  "QmmSkParams ABI mismatch");
static_assert(sizeof(QmmSkNormParams)       == 24,  "QmmSkNormParams ABI mismatch");
static_assert(sizeof(EmbedParams)           == 12,  "EmbedParams ABI mismatch");
static_assert(sizeof(NormParams)            == 12,  "NormParams ABI mismatch");
static_assert(sizeof(ArgmaxOut)             == 8,   "ArgmaxOut ABI mismatch");
static_assert(sizeof(LogitCand)             == 8,   "LogitCand ABI mismatch");
static_assert(sizeof(VerifyCompactParams)   == 20,  "VerifyCompactParams ABI mismatch");
static_assert(sizeof(DraftSampleParams)     == 32,  "DraftSampleParams ABI mismatch");
static_assert(sizeof(DraftBatchParams)      == 168, "DraftBatchParams ABI mismatch");
static_assert(sizeof(AneShareParams)        == 216, "AneShareParams ABI mismatch");
static_assert(sizeof(BitScreenParams)       == 16,  "BitScreenParams ABI mismatch");
static_assert(sizeof(UnifiedAttnParams)     == 80,  "UnifiedAttnParams ABI mismatch");
static_assert(sizeof(FullAttnParams)        == 56,  "FullAttnParams ABI mismatch");
static_assert(sizeof(QuestParams)           == 48,  "QuestParams ABI mismatch");
static_assert(sizeof(KvCopyPageParams)      == 32,  "KvCopyPageParams ABI mismatch");
static_assert(sizeof(KvPagedTransferParams) == 32,  "KvPagedTransferParams ABI mismatch");

static_assert(std::is_trivially_copyable_v<QmmParams>);
static_assert(std::is_trivially_copyable_v<UnifiedAttnParams>);
static_assert(std::is_trivially_copyable_v<FullAttnParams>);
static_assert(std::is_trivially_copyable_v<AneShareParams>);
static_assert(std::is_trivially_copyable_v<QuestParams>);

} // namespace mi
#endif

#undef MOMETAL_U32
#undef MOMETAL_I32
#undef MOMETAL_U16
#undef MOMETAL_I16
#undef MOMETAL_F32
