// Shared Host (C++20) <-> Device (Metal Shading Language) ABI Header.
// Single source of truth for cross-TU parameter structs so host/shader layout drift
// becomes a compile-time error instead of silent GPU memory corruption.
#pragma once

#ifdef __METAL_VERSION__
    #define RAWMETAL_U32  uint
    #define RAWMETAL_I32  int
    #define RAWMETAL_U16  ushort
    #define RAWMETAL_I16  short
    #define RAWMETAL_F32  float
#else
    #include <cstdint>
    #include <type_traits>
    #define RAWMETAL_U32  uint32_t
    #define RAWMETAL_I32  int32_t
    #define RAWMETAL_U16  uint16_t
    #define RAWMETAL_I16  int16_t
    #define RAWMETAL_F32  float
    namespace mi {
#endif

struct QmmParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 N;
    RAWMETAL_U32 K;
    RAWMETAL_U32 add_residual;
};

struct QmmSkParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 N;
    RAWMETAL_U32 K;
    RAWMETAL_U32 add_residual;
    RAWMETAL_U32 sk;
};

struct QmmSkNormParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 N;
    RAWMETAL_U32 K;
    RAWMETAL_U32 add_residual;
    RAWMETAL_U32 sk;
    RAWMETAL_F32 eps;
};

struct EmbedParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 D;
    RAWMETAL_U32 V; // Clamps tok < V (with legacy float-eps ABI guard if V >= 0x10000000u)
};

struct NormParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 D;
    RAWMETAL_F32 eps;
};

struct ArgmaxOut {
    RAWMETAL_U32 idx;
    RAWMETAL_F32 val;
};

struct LogitCand {
    RAWMETAL_F32 val;
    RAWMETAL_U32 id;
};

struct VerifyCompactParams {
    RAWMETAL_U32 V;
    RAWMETAL_U32 n_parts;
    RAWMETAL_U32 max_cands;
    RAWMETAL_F32 margin;
    RAWMETAL_F32 repeat_penalty;
};

struct DraftSampleParams {
    RAWMETAL_U32 V;
    RAWMETAL_U32 n_parts;
    RAWMETAL_F32 inv_temp;
    RAWMETAL_F32 margin;
    RAWMETAL_U32 seed_lo;
    RAWMETAL_U32 seed_hi;
    RAWMETAL_U32 top_k;
    RAWMETAL_F32 top_p;
};

struct DraftBatchParams {
    RAWMETAL_U32 B;
    RAWMETAL_U32 V;
    RAWMETAL_U32 n_parts;
    RAWMETAL_F32 inv_temp;
    RAWMETAL_F32 margin;
    RAWMETAL_U32 seed_lo;
    RAWMETAL_U32 seed_hi;
    RAWMETAL_U32 top_k;
    RAWMETAL_F32 top_p;
    RAWMETAL_U32 greedy;
    RAWMETAL_U32 out_tok_idx[8];
    RAWMETAL_I32 out_alt0_idx[8];
    RAWMETAL_I32 out_alt1_idx[8];
    RAWMETAL_U32 out_dist_idx[8];
};

struct AneShareParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 HID;
    RAWMETAL_U32 INTER;
    RAWMETAL_U32 SUB;
    RAWMETAL_U32 DK;
    RAWMETAL_U32 n_subblocks;
    RAWMETAL_U32 lin_base_w[16];
    RAWMETAL_U32 lin_chunk_w[16];
    RAWMETAL_U32 lin_hdr_w[16];
};

struct BitScreenParams {
    RAWMETAL_U32 V;
    RAWMETAL_U32 B;
    RAWMETAL_U32 n_extra;
    RAWMETAL_U32 R;
};

struct UnifiedAttnParams {
    RAWMETAL_U32 Q_batch;
    RAWMETAL_U32 kv_len;
    RAWMETAL_U32 q_start_pos;
    RAWMETAL_U32 num_splits;
    RAWMETAL_F32 scale_log2;
    RAWMETAL_U32 window_size;
    RAWMETAL_U32 sink_tokens;
    RAWMETAL_U32 ring_capacity;
    RAWMETAL_U32 mask_mode;
    RAWMETAL_U32 mask_base_pos;
    RAWMETAL_U32 min_q_pos;
    RAWMETAL_U32 max_q_pos;
    RAWMETAL_U32 use_page_table;
    RAWMETAL_U32 num_active_pages;
    RAWMETAL_U32 page_table_stride;
    RAWMETAL_U32 num_q_heads;
    RAWMETAL_U32 num_kv_heads;
    RAWMETAL_U32 head_dim;
    RAWMETAL_U32 flags;
    RAWMETAL_U32 pad0;
};

struct FullAttnParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 Hq;
    RAWMETAL_U32 Hkv;
    RAWMETAL_U32 D;
    RAWMETAL_U32 rotary_dim;
    RAWMETAL_U32 pos;
    RAWMETAL_U32 kv_len;
    RAWMETAL_F32 rope_theta;
    RAWMETAL_F32 eps;
    RAWMETAL_F32 scale;
    RAWMETAL_U32 num_splits;
    RAWMETAL_I32 rope_offset;
    RAWMETAL_U32 win_sink;
    RAWMETAL_U32 win_recent;
};

struct QuestParams {
    RAWMETAL_U32 kv_len;
    RAWMETAL_U32 Hq;
    RAWMETAL_U32 Hkv;
    RAWMETAL_U32 M;
    RAWMETAL_U32 start_page;
    RAWMETAL_U32 end_page;
    RAWMETAL_U32 total_pages;
    RAWMETAL_U32 sink_pages;
    RAWMETAL_U32 recent_start_page;
    RAWMETAL_U32 budget_pages;
    RAWMETAL_U32 max_active_pages;
    RAWMETAL_U32 score_stride;
};

struct KvCopyPageParams {
    RAWMETAL_U32 src_entry;
    RAWMETAL_U32 dst_entry;
    RAWMETAL_U32 Hkv;
    RAWMETAL_U32 D;
    RAWMETAL_U32 num_tokens;
    RAWMETAL_U32 kv_bits;
    RAWMETAL_U32 pad0;
    RAWMETAL_U32 pad1;
};

struct KvPagedTransferParams {
    RAWMETAL_U32 start_tok;
    RAWMETAL_U32 num_tokens;
    RAWMETAL_U32 Hkv;
    RAWMETAL_U32 D;
    RAWMETAL_U32 kv_bits;
    RAWMETAL_U32 dir;
    RAWMETAL_U32 flat_offset;
    RAWMETAL_U32 pad0;
};

struct MoeRouterParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 H;
    RAWMETAL_U32 E;
    RAWMETAL_U32 K_top;
    RAWMETAL_U32 router_is_bf16;
    RAWMETAL_U32 norm_topk;
    RAWMETAL_U32 has_shared_gate;
    RAWMETAL_U32 pad0;
};

struct MoeExecParams {
    RAWMETAL_U32 M;
    RAWMETAL_U32 N;           // output rows (I_exp for SwiGLU, H for Down)
    RAWMETAL_U32 K;           // inner dim (H for SwiGLU, I_exp for Down)
    RAWMETAL_U32 K_top;
    RAWMETAL_U32 E;           // total routed experts
    RAWMETAL_U32 I_sh;        // shared expert intermediate dim
    RAWMETAL_U32 w_slot_u32;  // stride between expert slots in uint32 elements
    RAWMETAL_U32 sb_slot_u16; // stride between expert slots in uint16 elements
    RAWMETAL_U32 has_shared;  // 1 when shared expert is folded into down_acc / scatter_add
    RAWMETAL_U32 pad0;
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

#undef RAWMETAL_U32
#undef RAWMETAL_I32
#undef RAWMETAL_U16
#undef RAWMETAL_I16
#undef RAWMETAL_F32
