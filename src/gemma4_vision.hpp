#pragma once

// src/gemma4_vision.hpp - Native Zero-Python Gemma 4 Vision Encoder (E2B / E4B / 26B-A4B / 31B)
// Loads from EITHER:
//   1. MLX / HuggingFace safetensors (`vision_tower.*` + `embed_vision.*`, any MLX 2..8-bit or BF16/F16/F32)
//   2. GGUF `mmproj` file (auto-discovered `*mmproj*.gguf` next to model GGUF, or explicit `--mmproj <path>`)
// Lazy-initialized so text-only Gemma 4 runs incur 0 B vision RAM and 0 ms vision shader compile!

#include "linear_ops.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "model_blocks.hpp"
#include "safetensors.hpp"

#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

class Gemma4VisionTower {
public:
    explicit Gemma4VisionTower(MetalContext& ctx);
    ~Gemma4VisionTower();

    Gemma4VisionTower(const Gemma4VisionTower&) = delete;
    Gemma4VisionTower& operator=(const Gemma4VisionTower&) = delete;

    // Lazy detection (0 MB mmap, 0 ms shader compile):
    //   - For safetensors model_spec: checks `vision_config` in config.json + presence of `vision_tower.*`
    //   - For GGUF model_spec: uses `explicit_mmproj` if given, else auto-discovers `*mmproj*.gguf` in parent dir
    bool init_lazy(const std::string& model_spec, const std::string& explicit_mmproj = "");
    static std::unique_ptr<Gemma4VisionTower> create_lazy(MetalContext& ctx,
                                                          const std::string& model_spec,
                                                          const std::string& explicit_mmproj = "");

    bool ready() const { return ready_; }
    bool loaded() const { return loaded_.load(std::memory_order_acquire); }
    int out_hidden_size() const { return out_hidden_size_; }
    int pooling_kernel() const { return pooling_kernel_; }
    int image_token_id() const { return image_token_id_; }
    int boi_token_id() const { return boi_token_id_; }
    int eoi_token_id() const { return eoi_token_id_; }
    bool use_bidirectional_image_attn() const {
        // Per official Gemma 4 spec & llama.cpp mtmd: 26B/31B use bidirectional attention over image tokens;
        // E2B (H=1536) and E4B (H=2560) use standard causal attention.
        return out_hidden_size_ != 1536 && out_hidden_size_ != 2560;
    }

    EncodedImage encode_url(const std::string& url, int max_edge = 1280);
    EncodedImage encode_bytes(const uint8_t* data, size_t len, int max_edge = 1280);
    // Direct raw RGB888 buffer [H * W * 3] entry point (handy for unit tests & synthetic benchmarks)
    EncodedImage encode_rgb(const uint8_t* rgb, int width, int height, int max_edge = 1280);

    int count_image_tokens_url(const std::string& url, int max_edge = 1280) const;
    int count_image_tokens_bytes(const uint8_t* data, size_t len, int max_edge = 1280) const;

    // Deterministic NaFlex target dimensions (divisible by patch_size * pooling_kernel_size)
    void compute_target_grid(int orig_w, int orig_h, int max_edge, int& out_w, int& out_h) const;

private:
    struct ClampBounds {
        bool has_in = false;
        bool has_out = false;
        float in_min = -1e30f, in_max = 1e30f;
        float out_min = -1e30f, out_max = 1e30f;
    };

    struct ClippableLinear {
        LinearWeight w;
        ClampBounds clamp;
    };

    struct ViTLayer {
        NormVec ln1, attn_post_norm, ln2, ffn_post_norm;
        NormVec q_norm, k_norm;
        ClippableLinear q_proj, k_proj, v_proj, o_proj;
        ClippableLinear gate_proj, up_proj, down_proj;
    };

    MetalContext& ctx_;
    LinearOps lin_;
    ModelBlocks blk_;
    bool ready_ = false;
    std::atomic<bool> loaded_{false};
    bool is_gguf_mmproj_ = false;
    std::string model_spec_;
    std::string mmproj_path_;
    std::mutex load_mtx_;
    std::mutex run_mtx_;

    // Vision hyperparameters
    int depth_ = 27;
    int hidden_size_ = 1152;
    int intermediate_size_ = 4304;
    int num_heads_ = 16;
    int head_dim_ = 72;
    int out_hidden_size_ = 5376;
    int patch_size_ = 16;
    int pooling_kernel_ = 3;
    int pos_embd_size_ = 10240;
    int default_output_length_ = 280;
    float eps_ = 1e-6f;
    float rope_theta_ = 100.0f;
    bool standardize_ = false;
    bool patch_channel_first_ = false; // true = GGUF [H, 3, 16, 16], false = HF/MLX [H, 768] HWC
    int image_token_id_ = 258880;
    int boi_token_id_ = 255999;
    int eoi_token_id_ = 258882;

    // Weight storage
    std::unique_ptr<SafetensorsStore> st_store_;
    int mmproj_fd_ = -1;
    void* mmproj_addr_ = nullptr;
    size_t mmproj_size_ = 0;
    id mmproj_buf_ = nil;
    id f32_buf_ = nil; // contiguous F32 norms, pos_table, std_bias, std_scale

    LinearWeight patch_proj_;
    id pos_table_buf_ = nil;
    uint64_t pos_table_off_ = 0;
    NormVec std_bias_;
    NormVec std_scale_;
    std::vector<ViTLayer> layers_;
    LinearWeight mm_proj_;
    id inv_freq_buf_ = nil;

    // Pipelines
    id pso_pos_ = nil;
    id pso_clamp_ = nil;
    id pso_qkv_ = nil;
    id pso_qkv_f16_ = nil;
    id pso_attn_ = nil;
    id pso_attn_mma_ = nil;
    id pso_pool_ = nil;
    uint32_t mma_d_pad_ = 0;

    // Scratch buffers (grown on demand up to max_patches)
    uint32_t scratch_cap_n_ = 0;
    id buf_patches_ = nil;
    id buf_x_ = nil;
    id buf_norm_ = nil;
    id buf_xf16_ = nil;
    id buf_clamp_ = nil;
    id buf_q_ = nil;
    id buf_k_ = nil;
    id buf_v_ = nil;
    id buf_qh_ = nil;
    id buf_kh_ = nil;
    id buf_vh_ = nil;
    id buf_attn_ = nil;
    id buf_proj_ = nil;
    id buf_ff_g_ = nil;
    id buf_ff_u_ = nil;
    id buf_pooled_ = nil;
    id buf_out_ = nil;

    // In-memory LRU cache keyed by FNV-1a content hash
    struct CacheNode {
        uint64_t key;
        EncodedImage img;
    };
    static constexpr size_t kMaxCache = 16;
    std::list<CacheNode> lru_;
    std::unordered_map<uint64_t, std::list<CacheNode>::iterator> cache_map_;

    void ensure_loaded();
    void load_from_safetensors();
    void load_from_gguf_mmproj();
    void ensure_scratch(uint32_t n_patches);
    void encode_clippable_linear(id enc, const ClippableLinear& cl, id x, id y, uint32_t N, id x_f16 = nil);
};

} // namespace mi
