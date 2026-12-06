#pragma once

#include "gguf_loader.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#else
typedef void* id;
#endif

namespace mi {

// Universal linear weight descriptor spanning ALL 27 supported formats:
//   - 21 GGML / HF unquantized formats:
//     F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8),
//     Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
//     IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23),
//     BF16(30), Q2_0(42)
//   - 6 MLX Affine bit-widths:
//     0x102 (2-bit), 0x103 (3-bit), 0x104 (4-bit), 0x105 (5-bit), 0x106 (6-bit), 0x108 (8-bit)
//     with group_size in {32, 64, 128}, BF16 or FP16 scales/biases, and mixed per-tensor bit-widths.
struct LinearWeight {
    id buf = nil;              // id<MTLBuffer> for packed weights (W)
    uint64_t offset = 0;       // byte offset in buf
    uint64_t bytes = 0;        // total byte size
    uint32_t rows = 0;         // N (output features, or per-expert rows for 3D MoE)
    uint32_t cols = 0;         // K (input features)
    uint32_t row_bytes = 0;    // byte stride per row
    uint32_t type = 0;         // GGML type ID or (0x100u | mlx_bits)
    uint32_t n_experts = 0;    // 0 for 2D dense, E for 3D MoE [E, rows, cols]
    uint64_t exp_stride = 0;   // byte stride per expert (rows * row_bytes)

    // MLX Affine metadata (populated when is_mlx() == true)
    id scales_buf = nil;
    uint64_t scales_off = 0;
    id biases_buf = nil;
    uint64_t biases_off = 0;
    uint32_t mlx_bits = 0;      // 2, 3, 4, 5, 6, 8
    uint32_t mlx_group = 64;    // 32, 64, 128
    uint32_t mlx_sb_f16 = 0;    // 0 = BF16, 1 = FP16
    uint32_t sb_row_bytes = 0;  // (cols / mlx_group) * 2
    uint64_t sb_exp_stride = 0; // rows * sb_row_bytes (for 3D MoE)

    bool valid() const { return buf != nil && rows > 0u && cols > 0u; }
    bool is_mlx() const { return (type & 0xF00u) == 0x100u; }
    uint32_t group_shift() const { return mlx_group == 32u ? 5u : (mlx_group == 128u ? 7u : 6u); }
};

inline bool linear_is_mlx_type(uint32_t type) {
    return (type & 0xF00u) == 0x100u;
}

inline uint32_t linear_mlx_bits(uint32_t type) {
    if (!linear_is_mlx_type(type)) return 0u;
    const uint32_t b = type & 0xFFu;
    return (b == 2u || b == 3u || b == 4u || b == 5u || b == 6u || b == 8u) ? b : 0u;
}

inline uint32_t linear_mlx_type_from_bits(uint32_t bits) {
    return (bits == 2u || bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u)
        ? (0x100u | bits) : 0u;
}

const char* linear_mlx_suffix(uint32_t type);
const char* linear_ggml_suffix(uint32_t type);
bool linear_g4_fused_supported(uint32_t type);
std::string linear_format_label(const LinearWeight& w);

// Resolve per-tensor MLX quantization config entry (checks exact key + common HF/MLX prefixes).
const Json* find_mlx_quant_override(const Json* qcfg, const std::string& base);

// Bind a 2D dense or 3D MoE linear layer from a SafetensorsStore (MLX 2..8-bit or HF BF16/F16/F32).
LinearWeight bind_safetensors_linear(const SafetensorsStore& store,
                                     const std::string& base,
                                     const Json* qcfg,
                                     uint32_t default_group,
                                     bool required = true);

// Bind a 2D dense or 3D MoE linear layer from mmap'd GGUF shard buffers (any of 18 GGML formats).
LinearWeight bind_gguf_linear(const GgufModelMeta& meta,
                              const std::vector<id>& shard_bufs,
                              const std::string& name,
                              bool required = true);

// Exact CPU float32 row dequantization for ALL 24 formats (18 GGML + 6 MLX bit-widths).
void dequantize_linear_row(const LinearWeight& w, uint32_t row, float* out_f32, uint32_t expert_idx = 0u);

// Universal Metal linear / FFN / MoE / embedding compute dispatcher shared across all architectures.
class LinearOps {
public:
    explicit LinearOps(MetalContext& ctx);
    ~LinearOps() = default;

    LinearOps(const LinearOps&) = delete;
    LinearOps& operator=(const LinearOps&) = delete;

    // Load shaders lazily (idempotent; safe to call multiple times or alongside model-specific loaders).
    void init(bool allow_metal4 = true);
    bool has_metal4() const { return has_metal4_; }

    // Ensure internal FP16 weight staging & FP16 activation staging scratch buffers have at least these sizes.
    void ensure_scratch(size_t max_dq_elems, size_t max_act_f16_elems);

    // FP32 -> FP16 activation conversion helper (reused across prefill projections).
    void encode_act_f16(id enc, id x_f32, uint64_t x_off, id x_f16, uint64_t x_f16_off, uint32_t n_elems);

    // Dequantize any 2D LinearWeight [N, K] into contiguous FP16 [N, K] in out_f16.
    void encode_dq_f16(id enc, const LinearWeight& w, id out_f16, uint64_t out_f16_off = 0u);

    // Dense linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (M >= 1; optional x_f16_buf avoids re-converting X).
    // Supports ALL 24 formats (M=1 fast GEMV, M=2..8 batched GEMV/MMA, M>=9 Metal 4 MPP/NAX or Metal 3.2 MMA).
    void encode_linear(id enc, const LinearWeight& w,
                       id x_buf, uint64_t x_off,
                       id y_buf, uint64_t y_off,
                       uint32_t M,
                       id x_f16_buf = nil, uint64_t x_f16_off = 0u,
                       id dq_buf = nil);

    // Metal 4 FP16-output linear projection: Y_f16[M, N] = X_f16[M, K] @ W[N, K]^T.
    // Returns true if executed via Metal 4 MPP FP16 output; returns false if caller should fall back to FP32 encode_linear.
    bool encode_linear_f16(id enc, const LinearWeight& w,
                           id x_f16_buf, uint64_t x_f16_off,
                           id y_f16_buf, uint64_t y_f16_off,
                           uint32_t M,
                           id dq_buf = nil);

    // True when M=1 FP16-input Q4_AFFINE_G64 BF16-scale QMV (common.metal qmv_q4_g64_f16x_unified) is supported.
    bool supports_qmv_q4_f16x(const LinearWeight& w) const {
        static const bool disabled = []() {
            const char* e = std::getenv("RAWMETAL_NO_QMV_F16X");
            return e && std::atoi(e) != 0;
        }();
        return !disabled && w.is_mlx() && w.mlx_bits == 4u && w.mlx_group == 64u &&
               w.mlx_sb_f16 == 0u && ((w.cols & 63u) == 0u);
    }

    // Fused M=1 Gate + Up + SiLU with FP16 input & FP16 output via common.metal::qmv_q4_g64_swiglu_f16x.
    // Returns true if dispatched (requires supports_qmv_q4_f16x on both weights).
    bool encode_fused_gu1_f16x(id enc, const LinearWeight& w_gate, const LinearWeight& w_up,
                               id x_f16_buf, uint64_t x_f16_off,
                               id out_f16_buf, uint64_t out_f16_off);

    // Fused M=1 Gate + Up + (SiLU | GeGLU-tanh) for dense FFN / shared expert.
    // Falls back automatically to 2 separate matmuls + activation if formats differ or are non-fused.
    void encode_fused_gu1(id enc, const LinearWeight& w_gate, const LinearWeight& w_up,
                          id x_buf, uint64_t x_off,
                          id out_buf, uint64_t out_off,
                          bool is_silu,
                          id scratch_gate = nil, id scratch_up = nil);

    // Returns true when encode_moe_gu / encode_moe_dn will select Metal 4 MPP/NAX kernels (32-row GU / 64-row DN tiles)
    bool use_m4_moe(uint32_t M, const LinearWeight& w) const {
        return has_metal4_ && M >= 16u &&
               ((w.cols & 31u) == 0u) && ((w.rows & 31u) == 0u) &&
               (w.is_mlx() || linear_ggml_suffix(w.type) != nullptr);
    }

    // Grouped MoE Gate + Up + (SiLU | GeGLU-tanh) using G4_P_* indirect plan buffer (or direct grid when max_act > 0).
    // Supports all 6 MLX bit-widths (2/3/4/5/6/8) + GGML (Q8_0/Q6_K/Q5_K/Q4_K/Q4_0/BF16/F16/F32).
    void encode_moe_gu(id enc, const LinearWeight& w_gate, const LinearWeight& w_up,
                       bool separate_up,
                       id x_buf, uint64_t x_off,
                       id x_f16_buf, uint64_t x_f16_off,
                       id moe_h_buf, uint64_t moe_h_off,
                       id plan_buf, uint32_t M, uint32_t topk, uint32_t n_expert,
                       bool is_silu, uint32_t tile_m = 0u, uint32_t max_act = 0u);

    // Grouped MoE Down projection using G4_P_* indirect plan buffer (or direct grid when max_act > 0).
    // Supports all 6 MLX bit-widths (2/3/4/5/6/8) + GGML (Q8_0/Q6_K/Q5_K/Q4_K/Q4_0/BF16/F16/F32).
    void encode_moe_dn(id enc, const LinearWeight& w_down,
                       id moe_h_buf, uint64_t moe_h_off,
                       id moe_ye_buf, uint64_t moe_ye_off,
                       id plan_buf, uint32_t M, uint32_t topk, uint32_t n_expert,
                       uint32_t tile_m = 0u, uint32_t max_act = 0u);

    // GPU embedding lookup for MLX 2/3/4/5/6/8-bit weights into FP32 [M, K] scaled by `scale`.
    void encode_mlx_embed(id enc, const LinearWeight& w_embd,
                          id tok_ids_buf, uint64_t tok_off,
                          id out_buf, uint64_t out_off,
                          uint32_t M, float scale = 1.0f);

    // Elementwise activations & residual add helpers
    void encode_swiglu(id enc, id gate_buf, uint64_t gate_off, id up_buf, uint64_t up_off,
                       id out_buf, uint64_t out_off, uint32_t n_elems);
    void encode_geglu(id enc, id gate_buf, uint64_t gate_off, id up_buf, uint64_t up_off,
                      id out_buf, uint64_t out_off, uint32_t n_elems);
    void encode_add_inplace(id enc, id dst_buf, uint64_t dst_off, id src_buf, uint64_t src_off, uint32_t n_elems);

private:
    id pso_fnx(const std::string& name);
    id pso_g4(const std::string& name);
    id pso_m4(const std::string& name);
    id pso_qmv_q4_f16x(bool aligned16);
    id pso_qmv_q4_swiglu_f16x(bool aligned16);
    void encode_mpp_f16(id enc, id a_f16, uint64_t a_off, id b_f16, uint64_t b_off,
                        id y_f32, uint64_t y_off, uint32_t M, uint32_t N, uint32_t K);

    MetalContext& ctx_;
    bool initialized_ = false;
    bool has_metal4_ = false;
    bool common_loaded_ = false;

    std::unordered_map<std::string, id> pso_cache_;
    id dq_scratch_ = nil;
    size_t dq_scratch_bytes_ = 0;
    id x_f16_scratch_ = nil;
    size_t x_f16_scratch_bytes_ = 0;
};

} // namespace mi
