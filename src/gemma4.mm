#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "gemma4.hpp"
#include "json.hpp"
#include "linear_ops.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace mi {

namespace {

constexpr uint64_t kPage16K = 16384ull;

uint64_t align_up(uint64_t v, uint64_t a) {
    return ((v + a - 1ull) / a) * a;
}

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

const char* g4_gemv_suffix(uint32_t t) {
    if (const char* s = linear_ggml_suffix(t)) return s;
    throw std::runtime_error("Gemma4: unsupported GGML type " + std::to_string(t));
}

const char* g4_mlx_suffix(uint32_t bits) {
    const char* s = linear_mlx_suffix(linear_mlx_type_from_bits(bits));
    if (!s) throw std::runtime_error("Gemma4: unsupported MLX bits " + std::to_string(bits));
    return s;
}

uint32_t g4_gemv_rows_per_tg(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::Q2_0:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
            return 16u;
        default:
            return 32u;
    }
}

bool g4_fused_gu_supported(uint32_t t) {
    return linear_g4_fused_supported(t);
}

bool g4_m4_dq_supported(uint32_t t) {
    return linear_ggml_suffix(t) != nullptr;
}

// Mirror structs matching shaders/flashnext.metal & shaders/gemma4.metal
struct FnxGemvArgs {
    uint32_t n_in, n_out, row_bytes, x_stride, y_stride, n_tok, hc;
    float eps;
};

struct G4RmsArgs {
    uint32_t n_embd, n_tok;
    float eps, scale;
    uint32_t has_weight, has_out_scale, has_next_norm, topk;
};

struct G4QkvArgs {
    uint32_t pos0, n_tok, n_head, n_head_kv, head_dim, n_rot, kv_cap;
    uint32_t is_swa, write_kv, has_v, kv_bits;
    float eps;
    uint32_t q_layout_pf, q_stride_pf, pad0, pad1;
};

struct G4AttnArgs {
    uint32_t pos0, n_tok, n_head, n_head_kv, head_dim, kv_cap;
    uint32_t is_swa, sliding_window, kv_bits, n_parts, part_size, q_stride_pf;
};

struct G4FfnGuArgs {
    uint32_t n_in, n_ff, row_bytes, pad;
};

struct G4MoeArgs {
    uint64_t gate_off, up_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff_exp, n_tok, topk, n_expert;
    uint32_t gx_gu, gx_dn, has_down_scale, separate_up, tile_m;
};

struct G4LogitArgs {
    uint32_t vocab_size, n_tok, n_parts;
    float softcap;
};

struct G4PleArgs {
    uint32_t ple_dim, n_layers, n_tok, layer_idx;
    float eps, proj_scale, inp_scale;
    uint32_t pad;
};

struct G4MlxArgs {
    uint32_t n_in, n_out, w_row_u32, sb_row_u16, n_tok, group_shift, sb_is_f16, pad;
};

struct G4MlxMoeArgs {
    uint64_t w_gu_stride_u32, sb_gu_stride_u16, w_dn_stride_u32, sb_dn_stride_u16;
    uint32_t w_gu_row_u32, sb_gu_row_u16, w_dn_row_u32, sb_dn_row_u16;
    uint32_t n_embd, n_ff_exp, n_tok, topk, n_expert, group_shift, sb_is_f16, tile_m;
};

static inline uint32_t mlx_group_shift(uint32_t g) {
    if (g == 32u) return 5u;
    if (g == 128u) return 7u;
    return 6u; // default g=64
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &v, sizeof(f));
    return f;
}

static inline float f16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, sizeof(h));
    return static_cast<float>(h);
}

static bool is_mlx_safetensors_dir(const std::string& spec) {
    if (spec.rfind("ollama://", 0) == 0) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(spec, ec)) return false;
    if (!fs::exists(spec + "/config.json", ec)) return false;
    if (fs::exists(spec + "/model.safetensors.index.json", ec) ||
        fs::exists(spec + "/model.safetensors", ec)) return true;
    for (const auto& ent : fs::directory_iterator(spec, ec)) {
        if (ent.path().extension() == ".safetensors") return true;
    }
    return false;
}

constexpr uint32_t G4_P_IGU = 1u;
constexpr uint32_t G4_P_IDN = 4u;
constexpr uint32_t G4_PLAN_UINTS = 57352u + 32768u; // up to 8192 tile-split work items (<=512 experts) + 32768 pairs

} // namespace

Gemma4Model::Gemma4Model(MetalContext& ctx,
                         const std::string& model_spec,
                         int max_seq_len,
                         int kv_bits,
                         bool enable_pld,
                         const std::string& mmproj_path)
    : ctx_(ctx),
      enable_pld_(enable_pld),
      max_seq_len_(std::max(1024, max_seq_len)),
      kv_bits_((kv_bits == 16) ? 16 : 8) {
    const double t0 = now_ms();

    // 1. Load Metal shader libraries (reuse flashnext GEMV/GEMM + flashnext_m4 MPP + dedicated gemma4 shaders)
    ctx_.load_shader_file("flashnext", std::string(RAWMETAL_SHADER_DIR) + "/flashnext.metal");
    ctx_.load_shader_file("gemma4",    std::string(RAWMETAL_SHADER_DIR) + "/gemma4.metal");
    const char* no_m4 = std::getenv("RAWMETAL_G4_NO_M4");
    if (!no_m4 || std::atoi(no_m4) == 0) {
        m4_loaded_ = ctx_.load_library_metal4("fnx_m4", std::string(RAWMETAL_SHADER_DIR) + "/flashnext_m4.metal",
                                              /*allow_all_apple_gpus=*/true);
    }

    // 2. Load weights: either HF/MLX Safetensors (Q4/Q8 affine zero-copy mmap) or GGUF zero-copy mmap
    size_t total_mapped_bytes = 0;
    std::string display_name;
    std::vector<int> eos_ids;
    is_mlx_ = is_mlx_safetensors_dir(model_spec);
    if (is_mlx_) {
        load_mlx_safetensors(model_spec, total_mapped_bytes, display_name, eos_ids);
    } else {
        load_gguf(model_spec, total_mapped_bytes, display_name, eos_ids);
    }

    if (n_layers_ <= 0 || n_embd_ <= 0 || n_head_ <= 0 || vocab_size_ <= 0) {
        throw std::runtime_error("Gemma4Model: invalid dimensions in model metadata");
    }

    // 3. Compress F32 MoE routers -> BF16 (GGUF) & precompute RoPE inverse frequencies
    build_routers_and_rope();

    // 4. Allocate KV caches & runtime scratch buffers
    alloc_runtime_buffers();
    reset();

    // 4.5. Lazy-detect Gemma 4 Vision (safetensors vision_tower.* or GGUF *mmproj*.gguf; 0 B until first image)
    std::string effective_mmproj = mmproj_path;
    if (effective_mmproj.empty()) {
        if (const char* env = std::getenv("RAWMETAL_MMPROJ"); env && *env) effective_mmproj = env;
    }
    vision_ = Gemma4VisionTower::create_lazy(ctx_, model_spec, effective_mmproj);

    // 5. Populate ModelInfo
    info_.arch = "gemma4";
    info_.model_dir = model_spec;
    info_.vocab_size = vocab_size_;
    info_.hidden_size = n_embd_;
    info_.num_layers = n_layers_;
    info_.num_visits = n_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.eos_token_ids = eos_ids.empty() ? std::vector<int>{1, 106} : eos_ids;
    info_.mapped_weight_bytes = total_mapped_bytes;

    size_t kv_bytes = 0;
    for (int il = 0; il < n_layers_; ++il) {
        if (!layers_[static_cast<size_t>(il)].has_kv) continue;
        const auto& kv = kv_[static_cast<size_t>(il)];
        if (kv.k) kv_bytes += [(id<MTLBuffer>)kv.k length];
        if (kv.v) kv_bytes += [(id<MTLBuffer>)kv.v length];
        if (kv.ksc) kv_bytes += [(id<MTLBuffer>)kv.ksc length];
        if (kv.vsc) kv_bytes += [(id<MTLBuffer>)kv.vsc length];
    }
    info_.kv_cache_bytes = kv_bytes;
    info_.load_time_ms = now_ms() - t0;

    std::string qname;
    if (layers_[0].attn_q.is_mlx()) {
        qname = "MLX-Q" + std::to_string(layers_[0].attn_q.mlx_bits) + "_G" + std::to_string(layers_[0].attn_q.mlx_group);
        if (layers_[0].ffn_gate.is_mlx() && layers_[0].ffn_gate.mlx_bits != layers_[0].attn_q.mlx_bits) {
            qname += "/Q" + std::to_string(layers_[0].ffn_gate.mlx_bits);
        }
    } else {
        qname = ggml_type_name(layers_[0].attn_q.ggml_type);
    }
    std::string desc = is_moe_ ? "Gemma4-MoE" : "Gemma4-Dense";
    desc += " (" + qname +
            ", KV=" + (kv_bits_ == 16 ? "FP16" : "Q8_0") +
            (m4_loaded_ ? (ctx_.is_apple10_m5() ? ", NAX-PF" : ", MPP-PF") : ", MMA-PF") +
            (enable_pld_ ? ", PLD" : "") +
            ((vision_ && vision_->ready()) ? ", Vision" : "") + ")";
    info_.quant_desc = desc;

    int n_swa = 0, n_full = 0;
    for (const auto& lw : layers_) { if (lw.is_swa) ++n_swa; else ++n_full; }
    std::fprintf(stderr,
                 "[gemma4] Loaded %s (%dL: %d SWA@%d + %d Full@%d, H=%d, FF=%d%s) | %s | weights=%.2f GiB | kv=%.2f GiB | load=%.1f ms\n",
                 display_name.c_str(), n_layers_, n_swa, head_dim_swa_, n_full, head_dim_full_,
                 n_embd_, n_ff_,
                 is_moe_ ? (", " + std::to_string(n_expert_) + " exp top-" + std::to_string(topk_) + " x " + std::to_string(n_ff_exp_)).c_str() : "",
                 desc.c_str(),
                 static_cast<double>(total_mapped_bytes) / double(1ull << 30),
                 static_cast<double>(kv_bytes) / double(1ull << 30),
                 info_.load_time_ms);
}

void Gemma4Model::load_gguf(const std::string& model_spec, size_t& total_mapped_bytes,
                            std::string& display_name, std::vector<int>& eos_ids) {
    GgufModelMeta meta = parse_gguf_model(model_spec);
    if (meta.arch != "gemma4") {
        throw std::runtime_error("Gemma4Model requires arch 'gemma4', got '" + meta.arch + "'");
    }

    display_name    = meta.display_name;
    eos_ids         = meta.eos_token_ids;
    n_layers_       = meta.num_layers;
    n_embd_         = meta.hidden_size;
    n_ff_           = meta.dense_intermediate_size > 0 ? meta.dense_intermediate_size : meta.intermediate_size;
    n_ff_exp_       = meta.moe_intermediate_size;
    n_expert_       = meta.num_experts;
    topk_           = (n_expert_ > 0) ? meta.num_experts_per_tok : 0;
    is_moe_         = (n_expert_ > 0);
    n_head_         = meta.num_attn_heads;
    head_dim_full_  = meta.head_dim > 0 ? meta.head_dim : 512;
    head_dim_swa_   = meta.head_dim_swa > 0 ? meta.head_dim_swa : 256;
    rope_dim_full_  = meta.rope_dim > 0 ? meta.rope_dim : head_dim_full_;
    rope_dim_swa_   = meta.rope_dim_swa > 0 ? meta.rope_dim_swa : head_dim_swa_;
    rope_base_full_ = meta.rope_freq_base > 0.0 ? meta.rope_freq_base : 1000000.0;
    rope_base_swa_  = meta.rope_freq_base_swa > 0.0 ? meta.rope_freq_base_swa : 10000.0;
    rope_partial_full_ = 1.0;
    sliding_window_ = meta.sliding_window > 0 ? meta.sliding_window : 1024;
    {
        const uint64_t ws_bytes = ctx_.recommended_max_working_set_size();
        if (is_moe_) {
            pf_max_chunk_ = (ws_bytes >= (32ull << 30)) ? PF_CHUNK
                          : (ws_bytes >= (24ull << 30)) ? 2048 : 1024;
            pf_max_chunk_ = std::min(pf_max_chunk_, 32768 / std::max(1, topk_));
        } else {
            pf_max_chunk_ = (ws_bytes >= (32ull << 30) && n_ff_ <= 16384) ? 2048 : 1024;
        }
        swa_kv_cap_ = sliding_window_ + pf_max_chunk_ + MAX_WIN + 8;
    }
    shared_kv_layers_ = std::max(0, meta.shared_kv_layers);
    ple_dim_        = std::max(0, meta.gemma4_ple_dim);
    vocab_size_     = meta.vocab_size;
    rms_eps_        = static_cast<float>(meta.rms_eps > 0.0 ? meta.rms_eps : 1e-6);
    softcap_        = meta.final_logit_softcapping;

    // Zero-copy mmap all GGUF shards into Metal buffers
    shards_.resize(meta.shard_paths.size());
    total_mapped_bytes = 0;
    for (size_t si = 0; si < meta.shard_paths.size(); ++si) {
        ShardMap& sm = shards_[si];
        sm.fd = ::open(meta.shard_paths[si].c_str(), O_RDONLY);
        if (sm.fd < 0) throw std::runtime_error("Gemma4: failed to open " + meta.shard_paths[si]);
        struct stat st{};
        if (::fstat(sm.fd, &st) != 0 || st.st_size <= 0) {
            throw std::runtime_error("Gemma4: failed to stat " + meta.shard_paths[si]);
        }
        const size_t raw_sz = static_cast<size_t>(st.st_size);
        sm.mapped_len = static_cast<size_t>(align_up(raw_sz, kPage16K));
        sm.addr = ::mmap(nullptr, sm.mapped_len, PROT_READ, MAP_PRIVATE, sm.fd, 0);
        if (sm.addr == MAP_FAILED) {
            sm.addr = nullptr;
            throw std::runtime_error("Gemma4: mmap failed for " + meta.shard_paths[si]);
        }
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLBuffer> mb = [dev newBufferWithBytesNoCopy:sm.addr
                                                  length:sm.mapped_len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (!mb) throw std::runtime_error("Gemma4: newBufferWithBytesNoCopy failed for " + meta.shard_paths[si]);
        sm.buf = mb;
        total_mapped_bytes += raw_sz;
    }

    auto bind_tensor = [&](const std::string& name, bool required) -> TensorRef {
        TensorRef r{};
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) {
            if (required) throw std::runtime_error("Gemma4: missing required tensor '" + name + "'");
            return r;
        }
        const GgufTensorEntry& e = meta.tensors[it->second];
        r.buf       = shards_[e.shard_idx].buf;
        r.offset    = e.file_offset;
        r.bytes     = e.nbytes;
        r.ggml_type = e.ggml_type;
        if (e.dims.size() == 1) {
            r.rows = static_cast<uint32_t>(e.dims[0]);
            r.cols = 1u;
            r.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, r.rows));
        } else if (e.dims.size() == 2) {
            r.rows = static_cast<uint32_t>(e.dims[0]);
            r.cols = static_cast<uint32_t>(e.dims[1]);
            r.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, r.cols));
        } else if (e.dims.size() == 3) {
            r.rows = static_cast<uint32_t>(e.dims[1]);
            r.cols = static_cast<uint32_t>(e.dims[2]);
            r.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, r.cols));
        }
        return r;
    };

    tok_embd_    = bind_tensor("token_embd.weight", true);
    output_norm_ = bind_tensor("output_norm.weight", true);
    lm_head_     = bind_tensor("output.weight", false);
    if (lm_head_.buf == nil) lm_head_ = tok_embd_;
    rope_freqs_  = bind_tensor("rope_freqs.weight", false);

    if (ple_dim_ > 0) {
        ple_tok_embd_   = bind_tensor("per_layer_token_embd.weight", false);
        ple_model_proj_ = bind_tensor("per_layer_model_proj.weight", false);
        ple_proj_norm_  = bind_tensor("per_layer_proj_norm.weight", false);
        if (ple_tok_embd_.buf == nil) ple_dim_ = 0;
    }

    const int n_layer_kv = n_layers_ - shared_kv_layers_;
    layers_.resize(static_cast<size_t>(n_layers_));
    for (int il = 0; il < n_layers_; ++il) {
        LayerWeights& lw = layers_[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";

        lw.is_swa = (il < static_cast<int>(meta.swa_pattern.size()))
            ? (meta.swa_pattern[static_cast<size_t>(il)] != 0)
            : ((il % 6) != 5);
        lw.has_kv = (il < n_layer_kv);
        if (lw.has_kv) {
            lw.kv_source = il;
        } else {
            int src = std::max(0, n_layer_kv - 1);
            for (int j = n_layer_kv - 1; j >= 0; --j) {
                if (layers_[static_cast<size_t>(j)].is_swa == lw.is_swa) {
                    src = j;
                    break;
                }
            }
            lw.kv_source = src;
        }
        lw.head_dim = lw.is_swa ? head_dim_swa_ : head_dim_full_;
        lw.n_head_kv = (il < static_cast<int>(meta.kv_heads_per_layer.size()))
            ? meta.kv_heads_per_layer[static_cast<size_t>(il)]
            : (lw.is_swa ? std::max(1, n_head_ / 2) : std::max(1, n_head_ / 8));

        lw.attn_norm      = bind_tensor(p + "attn_norm.weight", true);
        lw.attn_q         = bind_tensor(p + "attn_q.weight", true);
        lw.attn_k         = bind_tensor(p + "attn_k.weight", lw.has_kv);
        lw.attn_v         = bind_tensor(p + "attn_v.weight", false);
        lw.has_v          = (lw.attn_v.buf != nil);
        lw.attn_output    = bind_tensor(p + "attn_output.weight", true);
        lw.attn_q_norm    = bind_tensor(p + "attn_q_norm.weight", true);
        lw.attn_k_norm    = bind_tensor(p + "attn_k_norm.weight", lw.has_kv);
        lw.attn_post_norm = bind_tensor(p + "post_attention_norm.weight", true);

        lw.ffn_norm       = bind_tensor(p + "ffn_norm.weight", true);
        lw.ffn_gate       = bind_tensor(p + "ffn_gate.weight", true);
        lw.ffn_up         = bind_tensor(p + "ffn_up.weight", true);
        lw.ffn_down       = bind_tensor(p + "ffn_down.weight", true);
        lw.ffn_post_norm  = bind_tensor(p + "post_ffw_norm.weight", true);

        lw.router_w = bind_tensor(p + "ffn_gate_inp.weight", false);
        lw.is_moe = (lw.router_w.buf != nil);
        if (lw.is_moe) {
            lw.router_scale    = bind_tensor(p + "ffn_gate_inp.scale", true);
            lw.ffn_pre_norm_2  = bind_tensor(p + "pre_ffw_norm_2.weight", true);
            lw.ffn_post_norm_1 = bind_tensor(p + "post_ffw_norm_1.weight", true);
            lw.ffn_post_norm_2 = bind_tensor(p + "post_ffw_norm_2.weight", true);
            lw.exp_gu          = bind_tensor(p + "ffn_gate_up_exps.weight", false);
            if (lw.exp_gu.buf != nil) {
                lw.separate_up_exps = false;
                lw.exp_gu_stride = static_cast<uint64_t>(lw.exp_gu.rows) * static_cast<uint64_t>(lw.exp_gu.row_bytes);
            } else {
                lw.separate_up_exps = true;
                lw.exp_gu = bind_tensor(p + "ffn_gate_exps.weight", true);
                lw.exp_up = bind_tensor(p + "ffn_up_exps.weight", true);
                lw.exp_gu_stride = static_cast<uint64_t>(lw.exp_gu.rows) * static_cast<uint64_t>(lw.exp_gu.row_bytes);
            }
            lw.exp_down       = bind_tensor(p + "ffn_down_exps.weight", true);
            lw.exp_dn_stride  = static_cast<uint64_t>(lw.exp_down.rows) * static_cast<uint64_t>(lw.exp_down.row_bytes);
            lw.exp_down_scale = bind_tensor(p + "ffn_down_exps.scale", false);
        }

        if (ple_dim_ > 0) {
            lw.ple_inp_gate  = bind_tensor(p + "inp_gate.weight", true);
            lw.ple_proj      = bind_tensor(p + "proj.weight", true);
            lw.ple_post_norm = bind_tensor(p + "post_norm.weight", true);
        }

        lw.out_scale     = bind_tensor(p + "layer_output_scale.weight", false);
        lw.has_out_scale = (lw.out_scale.buf != nil);
    }
}

void Gemma4Model::load_mlx_safetensors(const std::string& dir, size_t& total_mapped_bytes,
                                       std::string& display_name, std::vector<int>& eos_ids) {
    Json cfg = parse_json(read_file_to_string(dir + "/config.json"));
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;

    display_name = std::filesystem::path(dir).filename().string();
    n_layers_       = static_cast<int>(tc["num_hidden_layers"].as_int(0));
    n_embd_         = static_cast<int>(tc["hidden_size"].as_int(0));
    n_ff_           = static_cast<int>(tc["intermediate_size"].as_int(0));
    is_moe_         = tc.contains("enable_moe_block")
        ? tc["enable_moe_block"].as_bool(false)
        : (tc.contains("num_experts") && tc["num_experts"].as_int(0) > 0);
    n_expert_       = is_moe_ ? static_cast<int>(tc["num_experts"].as_int(0)) : 0;
    topk_           = is_moe_ ? static_cast<int>(tc["top_k_experts"].as_int(0)) : 0;
    n_ff_exp_       = is_moe_ ? static_cast<int>(tc["moe_intermediate_size"].as_int(0)) : 0;
    n_head_         = static_cast<int>(tc["num_attention_heads"].as_int(0));
    const int n_kv_swa  = static_cast<int>(tc["num_key_value_heads"].as_int(std::max(1, n_head_ / 2)));
    const int n_kv_full = tc.contains("num_global_key_value_heads")
        ? static_cast<int>(tc["num_global_key_value_heads"].as_int(n_kv_swa))
        : n_kv_swa;
    head_dim_swa_   = static_cast<int>(tc["head_dim"].as_int(256));
    head_dim_full_  = tc.contains("global_head_dim")
        ? static_cast<int>(tc["global_head_dim"].as_int(head_dim_swa_))
        : head_dim_swa_;
    rope_dim_swa_   = head_dim_swa_;
    rope_dim_full_  = head_dim_full_;
    rope_base_swa_  = 10000.0;
    rope_base_full_ = 1000000.0;
    rope_partial_full_ = 1.0;
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const Json& rp = tc["rope_parameters"];
        if (rp.contains("sliding_attention")) {
            const Json& srp = rp["sliding_attention"];
            if (srp.contains("rope_theta")) rope_base_swa_ = srp["rope_theta"].as_double(10000.0);
        }
        if (rp.contains("full_attention")) {
            const Json& frp = rp["full_attention"];
            if (frp.contains("rope_theta")) rope_base_full_ = frp["rope_theta"].as_double(1000000.0);
            if (frp.contains("partial_rotary_factor")) rope_partial_full_ = frp["partial_rotary_factor"].as_double(1.0);
        }
    }
    sliding_window_   = static_cast<int>(tc["sliding_window"].as_int(1024));
    {
        const uint64_t ws_bytes = ctx_.recommended_max_working_set_size();
        if (is_moe_) {
            pf_max_chunk_ = (ws_bytes >= (32ull << 30)) ? PF_CHUNK
                          : (ws_bytes >= (24ull << 30)) ? 2048 : 1024;
            pf_max_chunk_ = std::min(pf_max_chunk_, 32768 / std::max(1, topk_));
        } else {
            pf_max_chunk_ = (ws_bytes >= (32ull << 30) && n_ff_ <= 16384) ? 2048 : 1024;
        }
        swa_kv_cap_ = sliding_window_ + pf_max_chunk_ + MAX_WIN + 8;
    }
    shared_kv_layers_ = static_cast<int>(tc["num_kv_shared_layers"].as_int(0));
    ple_dim_          = static_cast<int>(tc["hidden_size_per_layer_input"].as_int(0));
    vocab_size_       = static_cast<int>(tc["vocab_size"].as_int(0));
    rms_eps_          = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    softcap_          = static_cast<float>(tc["final_logit_softcapping"].as_double(30.0));

    eos_ids.clear();
    if (tc.contains("eos_token_id")) {
        const Json& ej = tc["eos_token_id"];
        if (ej.is_int()) eos_ids.push_back(static_cast<int>(ej.as_int()));
        else if (ej.is_array()) {
            for (const auto& x : ej.as_array()) eos_ids.push_back(static_cast<int>(x.as_int()));
        }
    }
    auto add_eos = [&](int id) {
        if (std::find(eos_ids.begin(), eos_ids.end(), id) == eos_ids.end()) eos_ids.push_back(id);
    };
    add_eos(1);
    add_eos(106);

    uint32_t default_group = 64u;
    const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                     : (cfg.contains("quantization_config") ? &cfg["quantization_config"] : nullptr);
    if (qcfg && qcfg->is_object() && qcfg->contains("group_size")) {
        default_group = static_cast<uint32_t>((*qcfg)["group_size"].as_int(64));
    }

    // Zero-copy mmap all language-model safetensors shards (skip vision & audio towers; 2-byte-safe packed BF16/F16 loads!)
    st_store_.load_dir(ctx_.device(), dir,
                       {"vision_tower.", "embed_vision.", "multi_modal_projector.", "audio_tower.", "embed_audio."},
                       /*prefetch_now=*/false, /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);
    total_mapped_bytes = st_store_.total_mapped_bytes();

    const std::string pfx = st_store_.has("language_model.model.norm.weight") ? "language_model.model." : "model.";
    const std::string head_pfx = st_store_.has("language_model.lm_head.weight") ? "language_model.lm_head" : "lm_head";

    // Two-pass 1D norm/scale/scalar collector -> packs all BF16/F16/F32 1D tensors into 1 contiguous F32 buffer
    struct PendingNorm {
        TensorRef* dst;
        TensorView tv;
        uint64_t f32_off;
    };
    std::vector<PendingNorm> pending_norms;
    uint64_t norm_total_bytes = 0;

    auto defer_f32_1d = [&](TensorRef& dst, const std::string& name, bool required) {
        TensorView tv = st_store_.get_optional(name);
        if (!tv.valid()) {
            if (required) throw std::runtime_error("Gemma4 MLX: missing required tensor '" + name + "'");
            return;
        }
        const uint64_t n = static_cast<uint64_t>(std::max<int64_t>(1, tv.numel()));
        dst.rows = static_cast<uint32_t>(n);
        dst.cols = 1u;
        dst.ggml_type = static_cast<uint32_t>(GgmlType::F32);
        dst.row_bytes = static_cast<uint32_t>(n * 4ull);
        dst.bytes = n * 4ull;
        dst.offset = norm_total_bytes;
        pending_norms.push_back({&dst, tv, norm_total_bytes});
        norm_total_bytes = align_up(norm_total_bytes + n * 4ull, 64ull);
    };

    auto bind_mlx_linear = [&](const std::string& base, bool required) -> TensorRef {
        LinearWeight lw = bind_safetensors_linear(st_store_, base, qcfg, default_group, required);
        TensorRef r{};
        if (!lw.valid()) return r;
        r.buf           = lw.buf;
        r.offset        = lw.offset;
        r.bytes         = lw.bytes;
        r.rows          = lw.rows;
        r.cols          = lw.cols;
        r.ggml_type     = lw.type;
        r.row_bytes     = lw.row_bytes;
        r.scales_buf    = lw.scales_buf;
        r.scales_off    = lw.scales_off;
        r.biases_buf    = lw.biases_buf;
        r.biases_off    = lw.biases_off;
        r.mlx_bits      = lw.mlx_bits;
        r.mlx_group     = lw.mlx_group;
        r.mlx_sb_f16    = lw.mlx_sb_f16;
        r.sb_row_bytes  = lw.sb_row_bytes;
        r.sb_exp_stride = lw.sb_exp_stride;
        return r;
    };

    tok_embd_ = bind_mlx_linear(pfx + "embed_tokens", true);
    defer_f32_1d(output_norm_, pfx + "norm.weight", true);
    lm_head_ = bind_mlx_linear(head_pfx, false);
    if (lm_head_.buf == nil) lm_head_ = tok_embd_;

    if (ple_dim_ > 0) {
        ple_tok_embd_   = bind_mlx_linear(pfx + "embed_tokens_per_layer", false);
        ple_model_proj_ = bind_mlx_linear(pfx + "per_layer_model_projection", false);
        defer_f32_1d(ple_proj_norm_, pfx + "per_layer_projection_norm.weight", false);
        if (ple_tok_embd_.buf == nil || ple_model_proj_.buf == nil) ple_dim_ = 0;
    }

    const bool has_layer_types = tc.contains("layer_types") && tc["layer_types"].is_array() &&
                                 static_cast<int>(tc["layer_types"].as_array().size()) == n_layers_;
    const int n_layer_kv = n_layers_ - shared_kv_layers_;
    layers_.resize(static_cast<size_t>(n_layers_));
    for (int il = 0; il < n_layers_; ++il) {
        LayerWeights& lw = layers_[static_cast<size_t>(il)];
        const std::string lp = pfx + "layers." + std::to_string(il) + ".";

        lw.is_swa = has_layer_types
            ? (tc["layer_types"][static_cast<size_t>(il)].as_string() == "sliding_attention")
            : ((il % 6) != 5);
        lw.has_kv = (il < n_layer_kv);
        if (lw.has_kv) {
            lw.kv_source = il;
        } else {
            int src = std::max(0, n_layer_kv - 1);
            for (int j = n_layer_kv - 1; j >= 0; --j) {
                if (layers_[static_cast<size_t>(j)].is_swa == lw.is_swa) {
                    src = j;
                    break;
                }
            }
            lw.kv_source = src;
        }
        lw.head_dim  = lw.is_swa ? head_dim_swa_ : head_dim_full_;
        lw.n_head_kv = lw.is_swa ? n_kv_swa : n_kv_full;

        defer_f32_1d(lw.attn_norm,      lp + "input_layernorm.weight", true);
        lw.attn_q      = bind_mlx_linear(lp + "self_attn.q_proj", true);
        lw.attn_k      = bind_mlx_linear(lp + "self_attn.k_proj", lw.has_kv);
        lw.attn_v      = bind_mlx_linear(lp + "self_attn.v_proj", false);
        lw.has_v       = (lw.attn_v.buf != nil);
        lw.attn_output = bind_mlx_linear(lp + "self_attn.o_proj", true);
        defer_f32_1d(lw.attn_q_norm,    lp + "self_attn.q_norm.weight", true);
        defer_f32_1d(lw.attn_k_norm,    lp + "self_attn.k_norm.weight", lw.has_kv);
        defer_f32_1d(lw.attn_post_norm, lp + "post_attention_layernorm.weight", true);

        defer_f32_1d(lw.ffn_norm,      lp + "pre_feedforward_layernorm.weight", true);
        lw.ffn_gate = bind_mlx_linear(lp + "mlp.gate_proj", true);
        lw.ffn_up   = bind_mlx_linear(lp + "mlp.up_proj", true);
        lw.ffn_down = bind_mlx_linear(lp + "mlp.down_proj", true);
        defer_f32_1d(lw.ffn_post_norm, lp + "post_feedforward_layernorm.weight", true);

        lw.router_w = bind_mlx_linear(lp + "router.proj", false);
        lw.is_moe   = (lw.router_w.buf != nil);
        if (lw.is_moe) {
            defer_f32_1d(lw.router_scale,    lp + "router.scale", true);
            defer_f32_1d(lw.ffn_pre_norm_2,  lp + "pre_feedforward_layernorm_2.weight", true);
            defer_f32_1d(lw.ffn_post_norm_1, lp + "post_feedforward_layernorm_1.weight", true);
            defer_f32_1d(lw.ffn_post_norm_2, lp + "post_feedforward_layernorm_2.weight", true);
            lw.separate_up_exps = true;
            lw.exp_gu   = bind_mlx_linear(lp + "experts.switch_glu.gate_proj", true);
            lw.exp_up   = bind_mlx_linear(lp + "experts.switch_glu.up_proj", true);
            lw.exp_down = bind_mlx_linear(lp + "experts.switch_glu.down_proj", true);
            lw.exp_gu_stride = static_cast<uint64_t>(lw.exp_gu.rows) * static_cast<uint64_t>(lw.exp_gu.row_bytes);
            lw.exp_dn_stride = static_cast<uint64_t>(lw.exp_down.rows) * static_cast<uint64_t>(lw.exp_down.row_bytes);
            defer_f32_1d(lw.exp_down_scale, lp + "router.per_expert_scale", false);
        }

        if (ple_dim_ > 0) {
            lw.ple_inp_gate = bind_mlx_linear(lp + "per_layer_input_gate", true);
            lw.ple_proj     = bind_mlx_linear(lp + "per_layer_projection", true);
            defer_f32_1d(lw.ple_post_norm, lp + "post_per_layer_input_norm.weight", true);
        }

        defer_f32_1d(lw.out_scale, lp + "layer_scalar", false);
        lw.has_out_scale = (lw.out_scale.rows > 0u);
    }

    // Materialize all 1D norms/scales/scalars into 1 contiguous F32 MTLBuffer
    mlx_f32_norms_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(align_up(std::max<uint64_t>(norm_total_bytes, 64ull), kPage16K)));
    uint8_t* nbase = static_cast<uint8_t*>([(id<MTLBuffer>)mlx_f32_norms_buf_ contents]);
    for (const auto& pn : pending_norms) {
        float* dst = reinterpret_cast<float*>(nbase + pn.f32_off);
        const size_t n = static_cast<size_t>(std::max<int64_t>(1, pn.tv.numel()));
        if (pn.tv.dtype == DType::F32) {
            std::memcpy(dst, pn.tv.host_ptr, n * 4u);
        } else if (pn.tv.dtype == DType::BF16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(pn.tv.host_ptr);
            for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
        } else if (pn.tv.dtype == DType::F16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(pn.tv.host_ptr);
            for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(src[i]);
        } else {
            throw std::runtime_error("Gemma4 MLX: unsupported 1D norm dtype");
        }
        pn.dst->buf = mlx_f32_norms_buf_;
    }
    ctx_.add_resident_allocations(st_store_.metal_buffers());
}

Gemma4Model::~Gemma4Model() {
    clear_ram_snapshots();
    @autoreleasepool {
        if (is_mlx_ && ctx_.supports_residency_set()) {
            ctx_.remove_resident_allocations(st_store_.metal_buffers(), /*commit_now=*/true);
        }
    }
    for (auto& sm : shards_) {
        sm.buf = nil;
        if (sm.addr) { ::munmap(sm.addr, sm.mapped_len); sm.addr = nullptr; }
        if (sm.fd >= 0) { ::close(sm.fd); sm.fd = -1; }
    }
}

void Gemma4Model::build_routers_and_rope() {
    // A. Precompute RoPE inverse frequencies (eliminates pow() inside GPU kernels!)
    const int half_swa  = rope_dim_swa_ / 2;
    const int half_full = rope_dim_full_ / 2;
    buf_inv_freq_swa_  = ctx_.alloc_shared(static_cast<size_t>(std::max(1, half_swa)) * sizeof(float));
    buf_inv_freq_full_ = ctx_.alloc_shared(static_cast<size_t>(std::max(1, half_full)) * sizeof(float));
    float* p_swa  = static_cast<float*>([(id<MTLBuffer>)buf_inv_freq_swa_ contents]);
    float* p_full = static_cast<float*>([(id<MTLBuffer>)buf_inv_freq_full_ contents]);
    for (int j = 0; j < half_swa; ++j) {
        p_swa[j] = static_cast<float>(std::pow(rope_base_swa_, -2.0 * static_cast<double>(j) / static_cast<double>(rope_dim_swa_)));
    }
    const float* rf = (rope_freqs_.buf != nil)
        ? reinterpret_cast<const float*>(static_cast<const uint8_t*>([(id<MTLBuffer>)rope_freqs_.buf contents]) + rope_freqs_.offset)
        : nullptr;
    const uint32_t rf_len = (rf != nullptr) ? rope_freqs_.rows : 0u;
    const int prop_angles = (rf == nullptr && rope_partial_full_ < 0.999)
        ? std::max(1, static_cast<int>(std::floor(rope_partial_full_ * static_cast<double>(half_full) + 1e-6)))
        : half_full;
    for (int j = 0; j < half_full; ++j) {
        if (j >= prop_angles) {
            p_full[j] = 0.0f;
            continue;
        }
        const double base_f = std::pow(rope_base_full_, -2.0 * static_cast<double>(j) / static_cast<double>(rope_dim_full_));
        const float fac = (rf && static_cast<uint32_t>(j) < rf_len) ? rf[j] : 1.0f;
        p_full[j] = (fac >= 1e20f || fac == 0.0f) ? 0.0f : static_cast<float>(base_f / static_cast<double>(fac));
    }

    // B. Compress F32 MoE routers -> BF16 (2x less BW & RAM, lossless RNE; opt-out via RAWMETAL_G4_F32_ROUTER=1)
    const char* keep_f32 = std::getenv("RAWMETAL_G4_F32_ROUTER");
    if (is_moe_ && !(keep_f32 && std::atoi(keep_f32) != 0)) {
        uint64_t total_b = 0;
        std::vector<int> r_layers;
        for (int il = 0; il < n_layers_; ++il) {
            auto& rw = layers_[static_cast<size_t>(il)].router_w;
            if (rw.buf != nil && rw.ggml_type == static_cast<uint32_t>(GgmlType::F32) && (rw.cols % 16u) == 0u) {
                r_layers.push_back(il);
                total_b = align_up(total_b + static_cast<uint64_t>(rw.rows) * rw.cols * 2ull, 256ull);
            }
        }
        if (!r_layers.empty()) {
            router_bf16_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(align_up(total_b, kPage16K)));
            uint8_t* dst_base = static_cast<uint8_t*>([(id<MTLBuffer>)router_bf16_buf_ contents]);
            uint64_t cur_off = 0;
            for (int il : r_layers) {
                auto& rw = layers_[static_cast<size_t>(il)].router_w;
                const uint8_t* src_base = static_cast<const uint8_t*>([(id<MTLBuffer>)rw.buf contents]) + rw.offset;
                const uint32_t brb = rw.cols * 2u;
                for (uint32_t r = 0; r < rw.rows; ++r) {
                    const uint32_t* srow = reinterpret_cast<const uint32_t*>(src_base + static_cast<uint64_t>(r) * rw.row_bytes);
                    uint16_t* drow = reinterpret_cast<uint16_t*>(dst_base + cur_off + static_cast<uint64_t>(r) * brb);
                    for (uint32_t c = 0; c < rw.cols; ++c) {
                        const uint32_t u = srow[c];
                        const uint32_t rnd = 0x7FFFu + ((u >> 16) & 1u);
                        drow[c] = static_cast<uint16_t>((u + rnd) >> 16);
                    }
                }
                rw.buf       = router_bf16_buf_;
                rw.offset    = cur_off;
                rw.ggml_type = static_cast<uint32_t>(GgmlType::BF16);
                rw.row_bytes = brb;
                rw.bytes     = static_cast<uint64_t>(rw.rows) * brb;
                cur_off      = align_up(cur_off + rw.bytes, 256ull);
            }
        }
    }
}

void Gemma4Model::alloc_runtime_buffers() {
    buf_dummy_f32_ = ctx_.alloc_shared(64);

    // Per-layer KV caches
    kv_.resize(static_cast<size_t>(n_layers_));
    for (int il = 0; il < n_layers_; ++il) {
        const auto& lw = layers_[static_cast<size_t>(il)];
        if (!lw.has_kv) continue;
        auto& kvl = kv_[static_cast<size_t>(il)];
        kvl.kv_cap = static_cast<uint32_t>(lw.is_swa ? std::min(max_seq_len_, swa_kv_cap_) : max_seq_len_);
        const size_t elems = static_cast<size_t>(kvl.kv_cap) * static_cast<size_t>(lw.n_head_kv) * static_cast<size_t>(lw.head_dim);
        if (kv_bits_ == 16) {
            kvl.k = ctx_.alloc_shared_uninit(elems * 2u);
            kvl.v = ctx_.alloc_shared_uninit(elems * 2u);
        } else {
            kvl.k   = ctx_.alloc_shared_uninit(elems);
            kvl.v   = ctx_.alloc_shared_uninit(elems);
            kvl.ksc = ctx_.alloc_shared_uninit((elems / 32u) * 2u);
            kvl.vsc = ctx_.alloc_shared_uninit((elems / 32u) * 2u);
        }
    }

    int max_q_dim = 0, max_kv_dim = 0, max_hd = 256;
    for (const auto& lw : layers_) {
        max_q_dim  = std::max(max_q_dim,  n_head_ * lw.head_dim);
        max_kv_dim = std::max(max_kv_dim, lw.n_head_kv * lw.head_dim);
        max_hd     = std::max(max_hd,     lw.head_dim);
    }

    const size_t W = static_cast<size_t>(MAX_WIN);
    const size_t H = static_cast<size_t>(n_embd_);
    const size_t F = static_cast<size_t>(n_ff_);

    buf_x_         = ctx_.alloc_shared(W * H * 4u);
    buf_h_         = ctx_.alloc_private(W * H * 4u);
    buf_attn_out_  = ctx_.alloc_private(W * H * 4u);
    buf_q_         = ctx_.alloc_private(W * static_cast<size_t>(max_q_dim) * 4u);
    buf_q_rot_     = ctx_.alloc_private(W * static_cast<size_t>(max_q_dim) * 4u);
    buf_k_         = ctx_.alloc_private(W * static_cast<size_t>(max_kv_dim) * 4u);
    buf_v_         = ctx_.alloc_private(W * static_cast<size_t>(max_kv_dim) * 4u);
    buf_attn_y_    = ctx_.alloc_private(W * static_cast<size_t>(max_q_dim) * 4u);
    buf_attn_po_   = ctx_.alloc_private(W * static_cast<size_t>(n_head_) * 32u * static_cast<size_t>(max_hd) * 4u);
    buf_attn_pml_  = ctx_.alloc_private(W * static_cast<size_t>(n_head_) * 32u * 2u * 4u);
    buf_attn_proj_ = ctx_.alloc_private(W * H * 4u);
    buf_ffn_gate_  = ctx_.alloc_private(W * F * 4u);
    buf_ffn_up_    = ctx_.alloc_private(W * F * 4u);
    buf_ffn_mid_   = ctx_.alloc_private(W * F * 4u);
    buf_ffn_y_     = ctx_.alloc_private(W * H * 4u);

    if (is_moe_) {
        buf_h_moe_     = ctx_.alloc_private(W * H * 4u);
        buf_r_in_      = ctx_.alloc_private(W * H * 4u);
        buf_rt_logits_ = ctx_.alloc_private(W * static_cast<size_t>(n_expert_) * 4u);
        buf_rt_ids_    = ctx_.alloc_private(W * static_cast<size_t>(topk_) * 4u);
        buf_rt_wts_    = ctx_.alloc_private(W * static_cast<size_t>(topk_) * 4u);
        buf_moe_plan_  = ctx_.alloc_private(static_cast<size_t>(G4_PLAN_UINTS) * 4u);
        buf_moe_h_     = ctx_.alloc_private(W * static_cast<size_t>(topk_) * static_cast<size_t>(n_ff_exp_) * 4u);
        buf_moe_ye_    = ctx_.alloc_private(W * static_cast<size_t>(topk_) * H * 4u);
    }

    if (ple_dim_ > 0) {
        const size_t PD = static_cast<size_t>(ple_dim_);
        const size_t NL = static_cast<size_t>(n_layers_);
        buf_ple_tok_  = ctx_.alloc_shared(W * NL * PD * 4u);
        buf_ple_proj_ = ctx_.alloc_private(W * NL * PD * 4u);
        buf_ple_all_  = ctx_.alloc_private(W * NL * PD * 4u);
        buf_ple_gate_ = ctx_.alloc_private(W * PD * 4u);
        buf_ple_y_    = ctx_.alloc_private(W * H * 4u);
    }

    buf_logits_     = ctx_.alloc_shared(W * static_cast<size_t>(vocab_size_) * 4u);
    buf_argmax_v_   = ctx_.alloc_private(W * 128u * 4u);
    buf_argmax_i_   = ctx_.alloc_private(W * 128u * 4u);
    buf_argmax_out_ = ctx_.alloc_shared(W * 4u);
}

void Gemma4Model::ensure_pf_buffers(int chunk_cap) {
    if (chunk_cap > 1024) {
        chunk_cap = ((chunk_cap + 511) / 512) * 512;
    } else {
        chunk_cap = ((chunk_cap + 63) & ~63);
    }
    if (chunk_cap > PF_CHUNK) chunk_cap = PF_CHUNK;
    if (pf_.cap >= chunk_cap) return;
    const size_t C = static_cast<size_t>(chunk_cap);
    const size_t H = static_cast<size_t>(n_embd_);
    const size_t F = static_cast<size_t>(n_ff_);
    int max_q_dim = 0, max_kv_dim = 0;
    uint64_t max_w_elems = 0;
    for (const auto& lw : layers_) {
        max_q_dim  = std::max(max_q_dim,  n_head_ * lw.head_dim);
        max_kv_dim = std::max(max_kv_dim, lw.n_head_kv * lw.head_dim);
        auto chk = [&](const TensorRef& t) {
            if (t.buf != nil) max_w_elems = std::max(max_w_elems, static_cast<uint64_t>(t.rows) * t.cols);
        };
        chk(lw.attn_q); chk(lw.attn_k); chk(lw.attn_v); chk(lw.attn_output);
        chk(lw.ffn_gate); chk(lw.ffn_up); chk(lw.ffn_down);
        chk(lw.router_w);
    }
    if (ple_dim_ > 0 && ple_model_proj_.buf != nil) {
        max_w_elems = std::max(max_w_elems, static_cast<uint64_t>(ple_model_proj_.rows) * ple_model_proj_.cols);
    }

    pf_.cap       = chunk_cap;
    pf_.x         = ctx_.alloc_shared(C * H * 4u);
    pf_.h         = ctx_.alloc_private(C * H * 4u);
    pf_.attn_out  = ctx_.alloc_private(C * H * 4u);
    pf_.q         = ctx_.alloc_private(C * static_cast<size_t>(max_q_dim) * 4u);
    pf_.q_rot     = ctx_.alloc_private(C * static_cast<size_t>(max_q_dim) * 4u);
    pf_.k         = ctx_.alloc_private(C * static_cast<size_t>(max_kv_dim) * 4u);
    pf_.v         = ctx_.alloc_private(C * static_cast<size_t>(max_kv_dim) * 4u);
    pf_.attn_y    = ctx_.alloc_private(C * static_cast<size_t>(max_q_dim) * 4u);
    pf_.attn_proj = ctx_.alloc_private(C * H * 4u);
    pf_.ffn_gate  = ctx_.alloc_private(C * F * 4u);
    pf_.ffn_up    = ctx_.alloc_private(C * F * 4u);
    pf_.ffn_mid   = ctx_.alloc_private(C * F * 4u);
    pf_.ffn_y     = ctx_.alloc_private(C * H * 4u);

    if (is_moe_) {
        pf_.h_moe     = ctx_.alloc_private(C * H * 4u);
        pf_.r_in      = ctx_.alloc_private(C * H * 4u);
        pf_.rt_logits = ctx_.alloc_private(C * static_cast<size_t>(n_expert_) * 4u);
        pf_.rt_ids    = ctx_.alloc_private(C * static_cast<size_t>(topk_) * 4u);
        pf_.rt_wts    = ctx_.alloc_private(C * static_cast<size_t>(topk_) * 4u);
        pf_.moe_h     = ctx_.alloc_private(C * static_cast<size_t>(topk_) * static_cast<size_t>(n_ff_exp_) * 4u);
        pf_.moe_ye    = ctx_.alloc_private(C * static_cast<size_t>(topk_) * H * 4u);
    }
    if (ple_dim_ > 0) {
        const size_t PD = static_cast<size_t>(ple_dim_);
        const size_t NL = static_cast<size_t>(n_layers_);
        pf_.ple_tok  = ctx_.alloc_shared(C * NL * PD * 4u);
        pf_.ple_proj = ctx_.alloc_private(C * NL * PD * 4u);
        pf_.ple_all  = ctx_.alloc_private(C * NL * PD * 4u);
        pf_.ple_gate = ctx_.alloc_private(C * PD * 4u);
        pf_.ple_y    = ctx_.alloc_private(C * H * 4u);
    }
    {
        const size_t max_in = std::max<size_t>({H, F, static_cast<size_t>(max_q_dim),
                                                static_cast<size_t>(ple_dim_ > 0 ? ple_dim_ : 0)});
        pf_.xh = ctx_.alloc_private(C * max_in * 2u);
    }
    if (m4_loaded_) {
        pf_.wh = ctx_.alloc_private(static_cast<size_t>(max_w_elems) * 2u);
    }
}

void Gemma4Model::reset() {
    pos_ = 0;
    token_history_.clear();
    suffix_cache_.begin_turn();
    pld_cursor_ = -1;
    pld_cursor_sess_ = true;
}

static void dequant_mlx_row_to_f32(const uint8_t* w_base, uint64_t w_row_bytes,
                                   const uint8_t* s_base, const uint8_t* b_base, uint64_t sb_row_bytes,
                                   uint32_t tok, uint32_t bits, uint32_t group_size, uint32_t sb_is_f16,
                                   float* dst, size_t cols) {
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w_base + static_cast<uint64_t>(tok) * w_row_bytes);
    const uint16_t* sr = reinterpret_cast<const uint16_t*>(s_base + static_cast<uint64_t>(tok) * sb_row_bytes);
    const uint16_t* br = reinterpret_cast<const uint16_t*>(b_base + static_cast<uint64_t>(tok) * sb_row_bytes);
    const uint32_t gsh = mlx_group_shift(group_size);
    const uint32_t mask = (1u << bits) - 1u;
    const size_t nc32 = cols >> 5;
    for (size_t c32 = 0; c32 < nc32; ++c32) {
        const uint32_t g = static_cast<uint32_t>((c32 << 5) >> gsh);
        const float sc = sb_is_f16 ? f16_to_f32(sr[g]) : bf16_to_f32(sr[g]);
        const float bi = sb_is_f16 ? f16_to_f32(br[g]) : bf16_to_f32(br[g]);
        const uint32_t* p = wr + c32 * bits;
        float* out = dst + (c32 << 5);
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint32_t bit = k * bits;
            const uint32_t wi  = bit >> 5;
            const uint32_t sh  = bit & 31u;
            uint32_t v = (p[wi] >> sh) & mask;
            if (sh + bits > 32u) v |= (p[wi + 1u] << (32u - sh)) & mask;
            out[k] = std::fma(sc, static_cast<float>(v), bi);
        }
    }
}

void Gemma4Model::fill_embeddings(const int* tokens, int ntok, id dst_x, id dst_ple_tok,
                                  const float* override_embd) {
    float* x_ptr = static_cast<float*>([(id<MTLBuffer>)dst_x contents]);
    const size_t H = static_cast<size_t>(n_embd_);
    if (override_embd != nullptr) {
        std::memcpy(x_ptr, override_embd, static_cast<size_t>(ntok) * H * sizeof(float));
    } else {
        const uint8_t* emb_base = static_cast<const uint8_t*>([(id<MTLBuffer>)tok_embd_.buf contents]) + tok_embd_.offset;
        const uint8_t* emb_s = tok_embd_.is_mlx()
            ? (static_cast<const uint8_t*>([(id<MTLBuffer>)tok_embd_.scales_buf contents]) + tok_embd_.scales_off) : nullptr;
        const uint8_t* emb_b = tok_embd_.is_mlx()
            ? (static_cast<const uint8_t*>([(id<MTLBuffer>)tok_embd_.biases_buf contents]) + tok_embd_.biases_off) : nullptr;
        const float emb_scale = std::sqrt(static_cast<float>(n_embd_));
        auto do_tok = [&](int t) {
            const int tok = std::clamp(tokens[t], 0, vocab_size_ - 1);
            float* row = x_ptr + static_cast<size_t>(t) * H;
            if (tok_embd_.is_mlx()) {
                dequant_mlx_row_to_f32(emb_base, tok_embd_.row_bytes, emb_s, emb_b, tok_embd_.sb_row_bytes,
                                       static_cast<uint32_t>(tok), tok_embd_.mlx_bits, tok_embd_.mlx_group,
                                       tok_embd_.mlx_sb_f16, row, H);
            } else {
                gguf_dequantize_row_to_f32(tok_embd_.ggml_type,
                                           emb_base + static_cast<uint64_t>(tok) * tok_embd_.row_bytes,
                                           row, H);
            }
            for (size_t i = 0; i < H; ++i) row[i] *= emb_scale;
        };
        if (ntok >= 64) {
            const int n_blk = (ntok + 15) / 16;
            dispatch_apply(static_cast<size_t>(n_blk), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t bi) {
                const int ta = static_cast<int>(bi) * 16;
                const int tb = std::min(ntok, ta + 16);
                for (int t = ta; t < tb; ++t) do_tok(t);
            });
        } else {
            for (int t = 0; t < ntok; ++t) do_tok(t);
        }
    }
    if (ple_dim_ > 0 && dst_ple_tok != nil && ple_tok_embd_.buf != nil) {
        const uint8_t* pbase = static_cast<const uint8_t*>([(id<MTLBuffer>)ple_tok_embd_.buf contents]) + ple_tok_embd_.offset;
        const uint8_t* ps = ple_tok_embd_.is_mlx()
            ? (static_cast<const uint8_t*>([(id<MTLBuffer>)ple_tok_embd_.scales_buf contents]) + ple_tok_embd_.scales_off) : nullptr;
        const uint8_t* pb = ple_tok_embd_.is_mlx()
            ? (static_cast<const uint8_t*>([(id<MTLBuffer>)ple_tok_embd_.biases_buf contents]) + ple_tok_embd_.biases_off) : nullptr;
        float* pdst = static_cast<float*>([(id<MTLBuffer>)dst_ple_tok contents]);
        const size_t row_elems = static_cast<size_t>(n_layers_) * static_cast<size_t>(ple_dim_);
        for (int t = 0; t < ntok; ++t) {
            const int raw_tok = tokens ? tokens[t] : 0;
            const int tok = (raw_tok >= 0 && raw_tok < static_cast<int>(ple_tok_embd_.rows)) ? raw_tok : 0;
            if (ple_tok_embd_.is_mlx()) {
                dequant_mlx_row_to_f32(pbase, ple_tok_embd_.row_bytes, ps, pb, ple_tok_embd_.sb_row_bytes,
                                       static_cast<uint32_t>(tok), ple_tok_embd_.mlx_bits, ple_tok_embd_.mlx_group,
                                       ple_tok_embd_.mlx_sb_f16, pdst + static_cast<size_t>(t) * row_elems, row_elems);
            } else {
                gguf_dequantize_row_to_f32(ple_tok_embd_.ggml_type,
                                           pbase + static_cast<uint64_t>(tok) * ple_tok_embd_.row_bytes,
                                           pdst + static_cast<size_t>(t) * row_elems,
                                           row_elems);
            }
        }
    }
}

void Gemma4Model::encode_gemv(id enc_id, const TensorRef& w, id x_buf, uint64_t x_off,
                              id y_buf, uint64_t y_off, int ntok, bool use_nr1) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (w.is_mlx()) {
        const char* suf = g4_mlx_suffix(w.mlx_bits);
        std::string fn;
        uint32_t rows_per_tg = 32u;
        NSUInteger tg_threads = 256;
        if (ntok == 1) {
            if (use_nr1) {
                fn = std::string("g4_mlx_gemv1_nr1_") + suf;
                rows_per_tg = 4u;
                tg_threads  = 128;
            } else if (w.rows <= 8192u) {
                fn = std::string("g4_mlx_gemv1_s_") + suf;
                rows_per_tg = 8u;
                tg_threads  = 128;
            } else {
                fn = std::string("g4_mlx_gemv1_") + suf;
                rows_per_tg = 32u;
                tg_threads  = 256;
            }
        } else {
            fn = std::string("g4_mlx_gemv_") + suf;
            rows_per_tg = 16u;
            tg_threads  = 256;
        }
        G4MlxArgs a{w.cols, w.rows, w.row_bytes / 4u, w.sb_row_bytes / 2u,
                    static_cast<uint32_t>(ntok), mlx_group_shift(w.mlx_group), w.mlx_sb_f16, 0u};
        [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
        [enc setBuffer:(id<MTLBuffer>)w.buf        offset:static_cast<NSUInteger>(w.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:static_cast<NSUInteger>(w.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:static_cast<NSUInteger>(w.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf        offset:static_cast<NSUInteger>(x_off)        atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf        offset:static_cast<NSUInteger>(y_off)        atIndex:4];
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        return;
    }
    const char* suf = g4_gemv_suffix(w.ggml_type);
    std::string fn;
    uint32_t rows_per_tg = 32u;
    NSUInteger tg_threads = 256;
    if (ntok == 1) {
        fn = std::string(use_nr1 ? "fnx_gemv1_" : "fnx_gemv_") + suf;
        rows_per_tg = use_nr1 ? 4u : g4_gemv_rows_per_tg(w.ggml_type);
        tg_threads = use_nr1 ? 128 : 256;
    } else {
        // Coalesced fnx_gemv2..4 (~300 GB/s) wins at M=2..4 for Q8_0/Q6_K; BK=64 MMA8 wins at M=5..8!
        const bool is_q8_q6 = (w.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0) ||
                               w.ggml_type == static_cast<uint32_t>(GgmlType::Q6_K));
        const bool is_q4_q5 = (w.ggml_type == static_cast<uint32_t>(GgmlType::Q5_K) ||
                               w.ggml_type == static_cast<uint32_t>(GgmlType::Q4_K));
        if (((is_q8_q6 && ntok >= 5 && ntok <= 8 && w.rows >= 512u) ||
             (is_q4_q5 && ntok >= 4 && ntok <= 8 && w.rows >= 512u) ||
             (ntok >= 6 && ntok <= 8 && w.rows >= 2048u)) &&
            (w.cols & 31u) == 0u) {
            fn = std::string("fnx_gemv_mma8_") + suf;
            rows_per_tg = 32u;
            tg_threads = 128;
        } else {
            fn = "fnx_gemv" + std::to_string(ntok) + "_" + suf;
            rows_per_tg = g4_gemv_rows_per_tg(w.ggml_type);
            tg_threads = 256;
        }
    }
    id<MTLComputePipelineState> pso = ctx_.pipeline("flashnext", fn);
    FnxGemvArgs a{w.cols, w.rows, w.row_bytes, w.cols, w.rows, static_cast<uint32_t>(ntok), 1u, rms_eps_};
    [enc setComputePipelineState:pso];
    [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
}

void Gemma4Model::encode_gemm_pf(id enc_id, const TensorRef& w, id x_buf, uint64_t x_off,
                                 id y_buf, uint64_t y_off, int ntok, id xh_ready, bool out_f16) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    FnxGemvArgs a{w.cols, w.rows, w.row_bytes, w.cols, w.rows, static_cast<uint32_t>(ntok), 1u, rms_eps_};

    if (w.is_mlx()) {
        if (!m4_loaded_ || ntok < 16) {
            // Fallback: chunk into batched GEMV (8 tokens at a time)
            for (int off = 0; off < ntok; off += MAX_WIN) {
                const int take = std::min(MAX_WIN, ntok - off);
                encode_gemv(enc_id, w, x_buf, x_off + static_cast<uint64_t>(off) * w.cols * 4ull,
                            y_buf, y_off + static_cast<uint64_t>(off) * w.rows * 4ull, take);
            }
            return;
        }
        id xh_use = xh_ready;
        if (xh_use == nil) {
            const uint32_t n_elems = static_cast<uint32_t>(ntok) * w.cols;
            id<MTLComputePipelineState> p_act = ctx_.pipeline("flashnext", "fnx_act_f16");
            [enc setComputePipelineState:p_act];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.xh offset:0 atIndex:1];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
            const uint32_t n4 = (n_elems + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            xh_use = pf_.xh;
        }
        const std::string dq_fn = std::string("g4_mlx_dq_f16_") + g4_mlx_suffix(w.mlx_bits);
        G4MlxArgs ma_dq{w.cols, w.rows, w.row_bytes / 4u, w.sb_row_bytes / 2u,
                        static_cast<uint32_t>(ntok), mlx_group_shift(w.mlx_group), w.mlx_sb_f16, 0u};
        const uint32_t tot_u16 = (w.rows * w.cols) >> 4;
        [enc setComputePipelineState:ctx_.pipeline("gemma4", dq_fn)];
        [enc setBuffer:(id<MTLBuffer>)w.buf        offset:static_cast<NSUInteger>(w.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:static_cast<NSUInteger>(w.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:static_cast<NSUInteger>(w.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)pf_.wh       offset:0                                     atIndex:3];
        [enc setBytes:&ma_dq length:sizeof(ma_dq) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((tot_u16 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        static const int kMpp128 = []() {
            const char* e = std::getenv("RAWMETAL_G4_MPP_128");
            return e ? std::atoi(e) : -1;
        }();
        const bool prefer_128 = (kMpp128 >= 0) ? (kMpp128 != 0) : ctx_.is_apple10_m5();
        const char* mpp_fn = "fnx_mpp_64_64_4";
        uint32_t tm = 64u, tn = 64u, sg = 4u;
        if (out_f16) {
            if (ntok <= 32) { mpp_fn = "fnx_mpp_32_64_4_f16"; tm = 32u; tn = 64u; }
            else if (prefer_128 && ntok >= 128 && w.rows >= 256u) { mpp_fn = "fnx_mpp_128_64_4_f16"; tm = 128u; tn = 64u; }
            else { mpp_fn = "fnx_mpp_64_64_4_f16"; tm = 64u; tn = 64u; }
        } else if (ntok <= 32) {
            if (w.rows <= 1024u) { mpp_fn = "fnx_mpp_16_32_4"; tm = 16u; tn = 32u; }
            else { mpp_fn = "fnx_mpp_32_64_4"; tm = 32u; tn = 64u; }
        } else if (ntok <= 64) {
            if (w.rows <= 1024u) { mpp_fn = "fnx_mpp_16_32_4"; tm = 16u; tn = 32u; }
            else { mpp_fn = "fnx_mpp_64_64_4"; tm = 64u; tn = 64u; }
        } else if (prefer_128 && ntok >= 256 && w.rows >= 256u) {
            mpp_fn = "fnx_mpp_128_64_4"; tm = 128u; tn = 64u;
        } else if (ntok <= 128 && w.rows <= 1024u) {
            mpp_fn = "fnx_mpp_32_32_4"; tm = 32u; tn = 32u;
        } else if (w.rows <= 512u) {
            mpp_fn = ctx_.is_apple10_m5() ? "fnx_mpp_64_64_4" : "fnx_mpp_64_32_4";
            tm = 64u; tn = ctx_.is_apple10_m5() ? 64u : 32u;
        } else if (prefer_128 && ntok >= 128 && w.rows >= 2048u) {
            mpp_fn = "fnx_mpp_128_64_4"; tm = 128u; tn = 64u;
        }
        const uint32_t gx = (w.rows + tn - 1u) / tn;
        const uint32_t gy = (static_cast<uint32_t>(ntok) + tm - 1u) / tm;
        const uint32_t m_pad = gy * tm;
        const uint64_t out_eb = out_f16 ? 2ull : 4ull;
        const bool can_pad_m = (m_pad > static_cast<uint32_t>(ntok)) && (y_off == 0ull) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.cols) * 2ull <=
                                static_cast<uint64_t>([(id<MTLBuffer>)xh_use length])) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.rows) * out_eb <=
                                static_cast<uint64_t>([(id<MTLBuffer>)y_buf length]));
        const int32_t eff_m = can_pad_m ? static_cast<int32_t>(m_pad) : ntok;
        const uint64_t wh_bytes = static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) * 2ull;
        const int32_t swap_xy = ctx_.is_apple10_m5()
            ? ((wh_bytes >= (32ull << 20) && gx >= 8u && gy >= 8u) ? 2 : 0)
            : ((gy >= 2u && gx >= 4u) ? 1 : 0);
        struct { int32_t M, N, K, pad; } ma{eff_m, static_cast<int32_t>(w.rows), static_cast<int32_t>(w.cols), swap_xy};
        [enc setComputePipelineState:ctx_.pipeline("fnx_m4", mpp_fn)];
        [enc setBuffer:(id<MTLBuffer>)xh_use offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf  offset:static_cast<NSUInteger>(y_off) atIndex:2];
        [enc setBytes:&ma length:sizeof(ma) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(swap_xy == 1 ? gy : gx, swap_xy == 1 ? gx : gy, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(sg * 32u), 1, 1)];
        return;
    }

    if (ntok < 16) {
        for (int off = 0; off < ntok; off += MAX_WIN) {
            const int take = std::min(MAX_WIN, ntok - off);
            encode_gemv(enc_id, w, x_buf, x_off + static_cast<uint64_t>(off) * w.cols * 4ull,
                        y_buf, y_off + static_cast<uint64_t>(off) * w.rows * 4ull, take);
        }
        return;
    }

    if (w.ggml_type == static_cast<uint32_t>(GgmlType::BF16) &&
        (w.rows <= 64u || (w.rows <= 128u && ntok <= 64)) &&
        w.row_bytes == w.cols * 2u && (w.cols & 7u) == 0u &&
        (w.offset & 1ull) == 0ull && (x_off & 15ull) == 0ull) {
        const uint32_t t4 = (static_cast<uint32_t>(ntok) + 3u) / 4u;
        const bool use_mt1 = (w.rows * t4 < 32u);
        id<MTLComputePipelineState> p_sk = ctx_.pipeline("flashnext", use_mt1 ? "fnx_gemm_skinny1_bf16" : "fnx_gemm_skinny4_bf16");
        [enc setComputePipelineState:p_sk];
        [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(w.rows),
                                              static_cast<NSUInteger>(use_mt1 ? static_cast<uint32_t>(ntok) : t4), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // Fused on-the-fly Apple7 simdgroup_half8x8 GEMM for single M-tile (ntok = 16..64):
    // dequantizes weights ONCE with ZERO intermediate FP16 Wh RAM write/read, STR=40 zero bank conflicts!
    // 2SG (BN=32, 64 thr) for N<=4096 (4x faster than MPP!), 4SG (BN=64, 128 thr) for wide N>4096 (1.55x faster!).
    // For ntok > 64 (multi M-tiles), 1x flat dequant + SLC-swizzled fnx_mpp_64_64_4 avoids re-dequantizing W!
    static const bool use_sg_gemm = []() {
        const char* e = std::getenv("RAWMETAL_G4_FUSED_GEMM");
        return !e || std::atoi(e) != 0;
    }();
    const bool can_sg_gemm = use_sg_gemm && (ntok >= 16) && (ntok <= 64) && ((w.cols & 31u) == 0u) &&
                             g4_fused_gu_supported(w.ggml_type);
    if (can_sg_gemm) {
        id xh_use = xh_ready;
        if (xh_use == nil) {
            const uint32_t n_elems = static_cast<uint32_t>(ntok) * w.cols;
            id<MTLComputePipelineState> p_act = ctx_.pipeline("flashnext", "fnx_act_f16");
            [enc setComputePipelineState:p_act];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.xh offset:0 atIndex:1];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
            const uint32_t n4 = (n_elems + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            xh_use = pf_.xh;
        }
        const uint32_t bm = (ntok <= 32) ? 32u : ((ntok <= 48) ? 48u : 64u);
        const bool use_2sg = (w.rows <= 4096u);
        const uint32_t bn  = use_2sg ? 32u : 64u;
        const uint32_t thr = use_2sg ? 64u : 128u;
        const std::string fn = "g4_sg_gemm" + std::to_string(bm) + (use_2sg ? "_2sg_" : "_4sg_") + g4_gemv_suffix(w.ggml_type);
        struct { uint32_t M, N, K, row_bytes; } fa{static_cast<uint32_t>(ntok), w.rows, w.cols, w.row_bytes};
        id<MTLComputePipelineState> p_sg = ctx_.pipeline("gemma4", fn);
        [enc setComputePipelineState:p_sg];
        [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)xh_use offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
        [enc setBytes:&fa length:sizeof(fa) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + bn - 1u) / bn, (static_cast<uint32_t>(ntok) + bm - 1u) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
        return;
    }

    if (m4_loaded_ && ntok >= 16 && g4_m4_dq_supported(w.ggml_type)) {
        id xh_use = xh_ready;
        if (xh_use == nil) {
            const uint32_t n_elems = static_cast<uint32_t>(ntok) * w.cols;
            id<MTLComputePipelineState> p_act = ctx_.pipeline("flashnext", "fnx_act_f16");
            [enc setComputePipelineState:p_act];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.xh offset:0 atIndex:1];
            [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
            const uint32_t n4 = (n_elems + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            xh_use = pf_.xh;
        }
        if (w.ggml_type == static_cast<uint32_t>(GgmlType::BF16) &&
            w.row_bytes == w.cols * 2u && ((w.rows * w.cols) & 7u) == 0u && (w.offset & 1ull) == 0ull) {
            const uint32_t n8 = (w.rows * w.cols) / 8u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_bf16_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n8 length:sizeof(n8) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n8 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (w.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0) &&
                   (w.cols & 31u) == 0u && w.row_bytes == (w.cols / 32u) * 34u && (w.offset & 1ull) == 0ull) {
            const uint32_t n4 = (w.rows * w.cols) / 4u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_q8_0_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (w.ggml_type == static_cast<uint32_t>(GgmlType::Q4_K) &&
                   (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 144u && (w.offset & 3ull) == 0ull) {
            const uint32_t n_th = ((w.rows * w.cols) / 256u) * 8u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_q4_k_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_th + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (w.ggml_type == static_cast<uint32_t>(GgmlType::Q5_K) &&
                   (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 176u && (w.offset & 3ull) == 0ull) {
            const uint32_t n_th = ((w.rows * w.cols) / 256u) * 8u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_q5_k_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_th + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (w.ggml_type == static_cast<uint32_t>(GgmlType::Q6_K) &&
                   (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 210u && (w.offset & 1ull) == 0ull) {
            const uint32_t n_th = ((w.rows * w.cols) / 256u) * 16u;
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", "fnx_dq_f16_q6_k_flat");
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_th + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const std::string dq_fn = std::string("fnx_dq_f16_") + g4_gemv_suffix(w.ggml_type);
            id<MTLComputePipelineState> p_dq = ctx_.pipeline("flashnext", dq_fn);
            [enc setComputePipelineState:p_dq];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((w.rows + 7u) / 8u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        static const int kMpp128Gguf = []() {
            const char* e = std::getenv("RAWMETAL_G4_MPP_128");
            return e ? std::atoi(e) : -1;
        }();
        const bool prefer_128 = (kMpp128Gguf >= 0) ? (kMpp128Gguf != 0) : ctx_.is_apple10_m5();
        const char* mpp_fn = "fnx_mpp_64_64_4";
        uint32_t tm = 64u, tn = 64u, sg = 4u;
        if (out_f16) {
            if (ntok <= 32) { mpp_fn = "fnx_mpp_32_64_4_f16"; tm = 32u; tn = 64u; }
            else if (prefer_128 && ntok >= 128 && w.rows >= 256u) { mpp_fn = "fnx_mpp_128_64_4_f16"; tm = 128u; tn = 64u; }
            else { mpp_fn = "fnx_mpp_64_64_4_f16"; tm = 64u; tn = 64u; }
        } else if (ntok <= 32) {
            if (w.rows <= 1024u) { mpp_fn = "fnx_mpp_16_32_4"; tm = 16u; tn = 32u; }
            else { mpp_fn = "fnx_mpp_32_64_4"; tm = 32u; tn = 64u; }
        } else if (ntok <= 64) {
            if (w.rows <= 1024u) { mpp_fn = "fnx_mpp_16_32_4"; tm = 16u; tn = 32u; }
            else { mpp_fn = "fnx_mpp_64_64_4"; tm = 64u; tn = 64u; }
        } else if (prefer_128 && ntok >= 256 && w.rows >= 256u) {
            mpp_fn = "fnx_mpp_128_64_4"; tm = 128u; tn = 64u;
        } else if (ntok <= 128 && w.rows <= 1024u) {
            mpp_fn = "fnx_mpp_32_32_4"; tm = 32u; tn = 32u;
        } else if (w.rows <= 512u) {
            mpp_fn = ctx_.is_apple10_m5() ? "fnx_mpp_64_64_4" : "fnx_mpp_64_32_4";
            tm = 64u; tn = ctx_.is_apple10_m5() ? 64u : 32u;
        } else if (prefer_128 && ntok >= 128 && w.rows >= 2048u) {
            mpp_fn = "fnx_mpp_128_64_4"; tm = 128u; tn = 64u;
        }
        const uint32_t gx = (w.rows + tn - 1u) / tn;
        const uint32_t gy = (static_cast<uint32_t>(ntok) + tm - 1u) / tm;
        const uint32_t m_pad = gy * tm;
        const uint64_t out_eb = out_f16 ? 2ull : 4ull;
        const bool can_pad_m = (m_pad > static_cast<uint32_t>(ntok)) && (y_off == 0ull) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.cols) * 2ull <=
                                static_cast<uint64_t>([(id<MTLBuffer>)xh_use length])) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.rows) * out_eb <=
                                static_cast<uint64_t>([(id<MTLBuffer>)y_buf length]));
        const int32_t eff_m = can_pad_m ? static_cast<int32_t>(m_pad) : ntok;
        // Swap tg.x/tg.y on Apple7-9; use 4-N-tile SLC swizzle (pad=2) on Apple10 for large Wh!
        const uint64_t wh_bytes = static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) * 2ull;
        const int32_t swap_xy = ctx_.is_apple10_m5()
            ? ((wh_bytes >= (32ull << 20) && gx >= 8u && gy >= 8u) ? 2 : 0)
            : ((gy >= 2u && gx >= 4u) ? 1 : 0);
        struct { int32_t M, N, K, pad; } ma{eff_m, static_cast<int32_t>(w.rows), static_cast<int32_t>(w.cols), swap_xy};
        id<MTLComputePipelineState> p_mm = ctx_.pipeline("fnx_m4", mpp_fn);
        [enc setComputePipelineState:p_mm];
        [enc setBuffer:(id<MTLBuffer>)xh_use offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.wh offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
        [enc setBytes:&ma length:sizeof(ma) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(swap_xy == 1 ? gy : gx, swap_xy == 1 ? gx : gy, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(sg * 32u), 1, 1)];
        return;
    }

    const std::string fn = std::string("fnx_gemm_pf_") + g4_gemv_suffix(w.ggml_type);
    id<MTLComputePipelineState> pso = ctx_.pipeline("flashnext", fn);
    [enc setComputePipelineState:pso];
    [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 31u) / 32u, (static_cast<uint32_t>(ntok) + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Gemma4Model::encode_ffn_gu1(id enc_id, const TensorRef& w_gate, const TensorRef& w_up,
                                 id x_buf, id out_buf) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (w_gate.is_mlx()) {
        const std::string fn = std::string("g4_mlx_ffn_gu1_") + g4_mlx_suffix(w_gate.mlx_bits);
        G4MlxArgs a{w_gate.cols, w_gate.rows, w_gate.row_bytes / 4u, w_gate.sb_row_bytes / 2u,
                    1u, mlx_group_shift(w_gate.mlx_group), w_gate.mlx_sb_f16, 0u};
        [enc setComputePipelineState:ctx_.pipeline("gemma4", fn)];
        [enc setBuffer:(id<MTLBuffer>)w_gate.buf        offset:static_cast<NSUInteger>(w_gate.offset)     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w_gate.scales_buf offset:static_cast<NSUInteger>(w_gate.scales_off) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w_gate.biases_buf offset:static_cast<NSUInteger>(w_gate.biases_off) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)w_up.buf          offset:static_cast<NSUInteger>(w_up.offset)       atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)w_up.scales_buf   offset:static_cast<NSUInteger>(w_up.scales_off)   atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)w_up.biases_buf   offset:static_cast<NSUInteger>(w_up.biases_off)   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)x_buf             offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)out_buf           offset:0 atIndex:7];
        [enc setBytes:&a length:sizeof(a) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((w_gate.rows + 15u) / 16u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    const std::string fn = std::string("g4_ffn_gu1_") + g4_gemv_suffix(w_gate.ggml_type);
    id<MTLComputePipelineState> pso = ctx_.pipeline("gemma4", fn);
    G4FfnGuArgs fa{w_gate.cols, w_gate.rows, w_gate.row_bytes, 0u};
    const uint32_t rpt = (w_gate.ggml_type == static_cast<uint32_t>(GgmlType::Q5_K)) ? 32u : 16u;
    [enc setComputePipelineState:pso];
    [enc setBuffer:(id<MTLBuffer>)w_gate.buf offset:static_cast<NSUInteger>(w_gate.offset) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)w_up.buf   offset:static_cast<NSUInteger>(w_up.offset)   atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)x_buf      offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)out_buf    offset:0 atIndex:3];
    [enc setBytes:&fa length:sizeof(fa) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((w_gate.rows + rpt - 1u) / rpt, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Gemma4Model::encode_mlx_moe_gu(id enc_id, const LayerWeights& lw, id x_buf, id moe_h_buf,
                                    int ntok, uint32_t max_act, bool prefill_m4) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const char* suf = g4_mlx_suffix(lw.exp_gu.mlx_bits);
    G4MlxMoeArgs ma{};
    ma.w_gu_stride_u32  = lw.exp_gu_stride / 4ull;
    ma.sb_gu_stride_u16 = lw.exp_gu.sb_exp_stride / 2ull;
    ma.w_dn_stride_u32  = lw.exp_dn_stride / 4ull;
    ma.sb_dn_stride_u16 = lw.exp_down.sb_exp_stride / 2ull;
    ma.w_gu_row_u32     = lw.exp_gu.row_bytes / 4u;
    ma.sb_gu_row_u16    = lw.exp_gu.sb_row_bytes / 2u;
    ma.w_dn_row_u32     = lw.exp_down.row_bytes / 4u;
    ma.sb_dn_row_u16    = lw.exp_down.sb_row_bytes / 2u;
    ma.n_embd           = static_cast<uint32_t>(n_embd_);
    ma.n_ff_exp         = static_cast<uint32_t>(n_ff_exp_);
    ma.n_tok            = static_cast<uint32_t>(ntok);
    ma.topk             = static_cast<uint32_t>(topk_);
    ma.n_expert         = static_cast<uint32_t>(n_expert_);
    ma.group_shift      = mlx_group_shift(lw.exp_gu.mlx_group);
    ma.sb_is_f16        = lw.exp_gu.mlx_sb_f16;
    ma.tile_m           = prefill_m4 ? (64u | (1u << 17)) : 0u;

    const char* lib_name = prefill_m4 ? "fnx_m4" : "gemma4";
    const std::string fn = prefill_m4
        ? (std::string("g4_m4_moe_gu_pf_mlx_") + suf)
        : (std::string(ntok == 1 ? "g4_mlx_moe_gu1_" : "g4_mlx_moe_gu_") + suf);
    [enc setComputePipelineState:ctx_.pipeline(lib_name, fn)];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_gu.buf        offset:static_cast<NSUInteger>(lw.exp_gu.offset)     atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_gu.scales_buf offset:static_cast<NSUInteger>(lw.exp_gu.scales_off) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_gu.biases_buf offset:static_cast<NSUInteger>(lw.exp_gu.biases_off) atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_up.buf        offset:static_cast<NSUInteger>(lw.exp_up.offset)     atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_up.scales_buf offset:static_cast<NSUInteger>(lw.exp_up.scales_off) atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_up.biases_buf offset:static_cast<NSUInteger>(lw.exp_up.biases_off) atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)x_buf                offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)moe_h_buf            offset:0 atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_        offset:0 atIndex:8];
    [enc setBytes:&ma length:sizeof(ma) atIndex:9];
    if (prefill_m4) {
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IGU * 4u
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (max_act > 0u) {
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(n_ff_exp_) + 15u) / 16u, max_act, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IGU * 4u
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void Gemma4Model::encode_mlx_moe_dn(id enc_id, const LayerWeights& lw, id moe_h_buf, id moe_ye_buf,
                                    int ntok, uint32_t max_act, bool prefill_m4, bool ye_f16) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const char* suf = g4_mlx_suffix(lw.exp_down.mlx_bits);
    G4MlxMoeArgs ma{};
    ma.w_gu_stride_u32  = lw.exp_gu_stride / 4ull;
    ma.sb_gu_stride_u16 = lw.exp_gu.sb_exp_stride / 2ull;
    ma.w_dn_stride_u32  = lw.exp_dn_stride / 4ull;
    ma.sb_dn_stride_u16 = lw.exp_down.sb_exp_stride / 2ull;
    ma.w_gu_row_u32     = lw.exp_gu.row_bytes / 4u;
    ma.sb_gu_row_u16    = lw.exp_gu.sb_row_bytes / 2u;
    ma.w_dn_row_u32     = lw.exp_down.row_bytes / 4u;
    ma.sb_dn_row_u16    = lw.exp_down.sb_row_bytes / 2u;
    ma.n_embd           = static_cast<uint32_t>(n_embd_);
    ma.n_ff_exp         = static_cast<uint32_t>(n_ff_exp_);
    ma.n_tok            = static_cast<uint32_t>(ntok);
    ma.topk             = static_cast<uint32_t>(topk_);
    ma.n_expert         = static_cast<uint32_t>(n_expert_);
    ma.group_shift      = mlx_group_shift(lw.exp_down.mlx_group);
    ma.sb_is_f16        = lw.exp_down.mlx_sb_f16;
    ma.tile_m           = prefill_m4 ? (64u | (1u << 17) | (ye_f16 ? (1u << 18) : 0u)) : 0u;

    const char* lib_name = prefill_m4 ? "fnx_m4" : "gemma4";
    const std::string fn = prefill_m4
        ? (std::string("g4_m4_moe_dn_pf_mlx_") + suf)
        : (std::string(ntok == 1 ? "g4_mlx_moe_dn1_" : "g4_mlx_moe_dn_") + suf);
    [enc setComputePipelineState:ctx_.pipeline(lib_name, fn)];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_down.buf        offset:static_cast<NSUInteger>(lw.exp_down.offset)     atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_down.scales_buf offset:static_cast<NSUInteger>(lw.exp_down.scales_off) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)lw.exp_down.biases_buf offset:static_cast<NSUInteger>(lw.exp_down.biases_off) atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)moe_h_buf              offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)moe_ye_buf             offset:0 atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_          offset:0 atIndex:5];
    [enc setBytes:&ma length:sizeof(ma) atIndex:6];
    if (prefill_m4) {
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IDN * 4u
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (max_act > 0u) {
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(n_embd_) + 31u) / 32u, max_act, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IDN * 4u
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void Gemma4Model::run_window(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                             bool head_last_only, int commit_n, StepStats* stats) {
    const double t0 = now_ms();
    static const bool kG4Prof = [] {
        const char* e = std::getenv("RAWMETAL_G4_PROFILE");
        return e && std::atoi(e) != 0;
    }();
    static int prof_cnt = 0;

    fill_embeddings(tokens, ntok, buf_x_, buf_ple_tok_);

    const uint32_t H = static_cast<uint32_t>(n_embd_);
    const uint32_t T = static_cast<uint32_t>(ntok);
    const float inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(n_embd_));

    auto run_body = [&](id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto bar = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        // Optional PLE pre-projection before layer 0
        if (ple_dim_ > 0 && ple_model_proj_.buf != nil) {
            encode_gemv(enc, ple_model_proj_, buf_x_, 0, buf_ple_proj_, 0, ntok);
            bar();
            G4PleArgs pa{static_cast<uint32_t>(ple_dim_), static_cast<uint32_t>(n_layers_), T, 0u,
                         rms_eps_, inv_sqrt_H, 0.70710678f, 0u};
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_ple_combine")];
            [enc setBuffer:(id<MTLBuffer>)buf_ple_proj_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_ple_tok_  offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)ple_proj_norm_.buf offset:static_cast<NSUInteger>(ple_proj_norm_.offset) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_ple_all_  offset:0 atIndex:3];
            [enc setBytes:&pa length:sizeof(pa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_layers_), T, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Initial attn_norm for layer 0
        {
            G4RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_rmsnorm")];
            [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)layers_[0].attn_norm.buf offset:static_cast<NSUInteger>(layers_[0].attn_norm.offset) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:2];
            [enc setBytes:&ra length:sizeof(ra) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();

        for (int il = 0; il < n_layers_; ++il) {
            const LayerWeights& lw = layers_[static_cast<size_t>(il)];
            const KvLayerBuf& kv   = kv_[static_cast<size_t>(lw.kv_source)];

            // 1. Q / K / V projections concurrently
            encode_gemv(enc, lw.attn_q, buf_h_, 0, buf_q_, 0, ntok);
            if (lw.has_kv) {
                encode_gemv(enc, lw.attn_k, buf_h_, 0, buf_k_, 0, ntok);
                if (lw.has_v) encode_gemv(enc, lw.attn_v, buf_h_, 0, buf_v_, 0, ntok);
            }
            bar();

            // 2. Q/K RMSNorm + NEOX/Proportional RoPE + V unit RMSNorm + KV cache write
            {
                G4QkvArgs qa{
                    static_cast<uint32_t>(pos_), T,
                    static_cast<uint32_t>(n_head_), static_cast<uint32_t>(lw.n_head_kv),
                    static_cast<uint32_t>(lw.head_dim),
                    static_cast<uint32_t>(lw.is_swa ? rope_dim_swa_ : rope_dim_full_),
                    kv.kv_cap, lw.is_swa ? 1u : 0u, lw.has_kv ? 1u : 0u,
                    lw.has_v ? 1u : 0u, static_cast<uint32_t>(kv_bits_), rms_eps_,
                    0u, 0u, 0u, 0u
                };
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_qkv_prep_kv")];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_v ? buf_v_ : buf_k_) offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_kv ? lw.attn_k_norm.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_kv ? lw.attn_k_norm.offset : 0ull) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)(lw.is_swa ? buf_inv_freq_swa_ : buf_inv_freq_full_) offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_q_rot_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:10];
                [enc setBytes:&qa length:sizeof(qa) atIndex:11];
                const uint32_t n_h_tot = static_cast<uint32_t>(n_head_ + (lw.has_kv ? 2 * lw.n_head_kv : 0));
                [enc dispatchThreadgroups:MTLSizeMake(n_h_tot, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();

            // 3. Zero-Barrier 4-SG Vectorized Split-KV FlashDecoding (scale = 1.0f)
            {
                const uint32_t eff_len = lw.is_swa
                    ? static_cast<uint32_t>(std::min(pos_ + ntok, sliding_window_))
                    : static_cast<uint32_t>(pos_ + ntok);
                uint32_t n_parts = 1u;
                if (eff_len > 128u) {
                    const uint32_t want_tgs = 64u;
                    const uint32_t base_tgs = static_cast<uint32_t>(n_head_) * T;
                    n_parts = std::clamp((want_tgs + base_tgs - 1u) / std::max(1u, base_tgs), 1u, 32u);
                    const uint32_t max_p = std::max(1u, (eff_len + 31u) / 32u);
                    n_parts = std::min(n_parts, max_p);
                }
                const uint32_t part_size = (eff_len + n_parts - 1u) / n_parts;
                G4AttnArgs aa{
                    static_cast<uint32_t>(pos_), T,
                    static_cast<uint32_t>(n_head_), static_cast<uint32_t>(lw.n_head_kv),
                    static_cast<uint32_t>(lw.head_dim), kv.kv_cap,
                    lw.is_swa ? 1u : 0u, static_cast<uint32_t>(sliding_window_),
                    static_cast<uint32_t>(kv_bits_), n_parts, part_size, 0u
                };
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_decode_part")];
                [enc setBuffer:(id<MTLBuffer>)buf_q_rot_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_po_  offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_pml_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_y_   offset:0 atIndex:7];
                [enc setBytes:&aa length:sizeof(aa) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(n_parts, static_cast<NSUInteger>(n_head_), T)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                bar();

                if (n_parts > 1u) {
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_decode_merge")];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_po_  offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_pml_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_y_   offset:0 atIndex:2];
                    [enc setBytes:&aa length:sizeof(aa) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    bar();
                }
            }

            // 4. Attention Output projection
            encode_gemv(enc, lw.attn_output, buf_attn_y_, 0, buf_attn_proj_, 0, ntok);
            bar();

            // 5. Super-fused Post-Attention norm + residual + FFN/MoE/Router pre-norms
            const TensorRef& next_norm = (il + 1 < n_layers_) ? layers_[static_cast<size_t>(il + 1)].attn_norm : output_norm_;
            const bool layer_has_ple = (ple_dim_ > 0);
            if (!lw.is_moe) {
                G4RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_attn_dense")];
                [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_proj_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_post_norm.buf offset:static_cast<NSUInteger>(lw.attn_post_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_norm.buf offset:static_cast<NSUInteger>(lw.ffn_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:5];
                [enc setBytes:&ra length:sizeof(ra) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                // Dense FFN: fused gate+up+GEGLU at M=1 (single input read!), or separate at M>=2
                const bool can_fuse_gu = (ntok == 1) &&
                    (lw.ffn_gate.ggml_type == lw.ffn_up.ggml_type) &&
                    (lw.ffn_gate.row_bytes == lw.ffn_up.row_bytes) &&
                    (!lw.ffn_gate.is_mlx() || (lw.ffn_gate.mlx_group == lw.ffn_up.mlx_group &&
                                               lw.ffn_gate.mlx_sb_f16 == lw.ffn_up.mlx_sb_f16)) &&
                    g4_fused_gu_supported(lw.ffn_gate.ggml_type);
                if (can_fuse_gu) {
                    encode_ffn_gu1(enc, lw.ffn_gate, lw.ffn_up, buf_h_, buf_ffn_mid_);
                } else {
                    encode_gemv(enc, lw.ffn_gate, buf_h_, 0, buf_ffn_gate_, 0, ntok);
                    encode_gemv(enc, lw.ffn_up,   buf_h_, 0, buf_ffn_up_,   0, ntok);
                    bar();
                    const uint32_t ne = static_cast<uint32_t>(n_ff_) * T;
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_geglu")];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_gate_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_up_   offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_mid_  offset:0 atIndex:2];
                    [enc setBytes:&ne length:sizeof(ne) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((ne + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar();
                encode_gemv(enc, lw.ffn_down, buf_ffn_mid_, 0, buf_ffn_y_, 0, ntok);
                bar();

                // Super-fused Post-FFN norm + residual + layer_output_scale + next attn_norm
                G4RmsArgs ra2{H, T, rms_eps_, 1.0f, 1u,
                              (!layer_has_ple && lw.has_out_scale) ? 1u : 0u,
                              layer_has_ple ? 0u : 1u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_ffn_dense")];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_ffn_y_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_out_scale ? lw.out_scale.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_out_scale ? lw.out_scale.offset : 0ull) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:6];
                [enc setBytes:&ra2 length:sizeof(ra2) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();
            } else {
                // MoE layer: 4-in-1 post-attn + norms (attn_out, h_mlp, h_moe, r_in)
                G4RmsArgs ra{H, T, rms_eps_, inv_sqrt_H, 1u, 0u, 0u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_attn_moe")];
                [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_proj_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_post_norm.buf offset:static_cast<NSUInteger>(lw.attn_post_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_norm.buf offset:static_cast<NSUInteger>(lw.ffn_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_pre_norm_2.buf offset:static_cast<NSUInteger>(lw.ffn_pre_norm_2.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.router_scale.buf offset:static_cast<NSUInteger>(lw.router_scale.offset) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)buf_h_moe_ offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)buf_r_in_ offset:0 atIndex:9];
                [enc setBytes:&ra length:sizeof(ra) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                // Wave 1 (CONCURRENT): Router GEMV || Shared MLP gate+up (+GEGLU when M=1)
                const bool rt_nr1 = (ntok == 1 && lw.router_w.rows <= 512u);
                encode_gemv(enc, lw.router_w, buf_r_in_, 0, buf_rt_logits_, 0, ntok, rt_nr1);
                const bool can_fuse_gu = (ntok == 1) &&
                    (lw.ffn_gate.ggml_type == lw.ffn_up.ggml_type) &&
                    (lw.ffn_gate.row_bytes == lw.ffn_up.row_bytes) &&
                    (!lw.ffn_gate.is_mlx() || (lw.ffn_gate.mlx_group == lw.ffn_up.mlx_group &&
                                               lw.ffn_gate.mlx_sb_f16 == lw.ffn_up.mlx_sb_f16)) &&
                    g4_fused_gu_supported(lw.ffn_gate.ggml_type);
                if (can_fuse_gu) {
                    encode_ffn_gu1(enc, lw.ffn_gate, lw.ffn_up, buf_h_, buf_ffn_mid_);
                } else {
                    encode_gemv(enc, lw.ffn_gate, buf_h_, 0, buf_ffn_gate_, 0, ntok);
                    encode_gemv(enc, lw.ffn_up,   buf_h_, 0, buf_ffn_up_,   0, ntok);
                }
                bar();

                // Wave 2 (CONCURRENT): g4_moe_route || (Shared MLP down [if M=1] or g4_geglu [if M>=2])
                G4MoeArgs ma{};
                ma.gate_off       = 0ull;
                ma.up_off         = lw.separate_up_exps ? 0ull : (static_cast<uint64_t>(n_ff_exp_) * static_cast<uint64_t>(lw.exp_gu.row_bytes));
                ma.gu_stride      = lw.exp_gu_stride;
                ma.d_stride       = lw.exp_dn_stride;
                ma.gu_row         = lw.exp_gu.row_bytes;
                ma.d_row          = lw.exp_down.row_bytes;
                ma.n_embd         = H;
                ma.n_ff_exp       = static_cast<uint32_t>(n_ff_exp_);
                ma.n_tok          = T;
                ma.topk           = static_cast<uint32_t>(topk_);
                ma.n_expert       = static_cast<uint32_t>(n_expert_);
                ma.gx_gu          = static_cast<uint32_t>((n_ff_exp_ + 15) / 16);
                ma.gx_dn          = static_cast<uint32_t>((n_embd_ + 31) / 32);
                ma.has_down_scale = (lw.exp_down_scale.buf != nil) ? 1u : 0u;
                ma.separate_up    = lw.separate_up_exps ? 1u : 0u;
                ma.tile_m         = 0u;

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_route_topk")];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)(lw.exp_down_scale.buf != nil ? lw.exp_down_scale.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.exp_down_scale.buf != nil ? lw.exp_down_scale.offset : 0ull) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:4];
                [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (can_fuse_gu) {
                    encode_gemv(enc, lw.ffn_down, buf_ffn_mid_, 0, buf_ffn_y_, 0, ntok);
                } else {
                    const uint32_t ne = static_cast<uint32_t>(n_ff_) * T;
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_geglu")];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_gate_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_up_   offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_mid_  offset:0 atIndex:2];
                    [enc setBytes:&ne length:sizeof(ne) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((ne + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar();

                if (ntok >= 2) {
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
                    [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:1];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (!can_fuse_gu) {
                        encode_gemv(enc, lw.ffn_down, buf_ffn_mid_, 0, buf_ffn_y_, 0, ntok);
                    }
                    bar();
                }

                // Wave 3 (CONCURRENT): MoE GU (direct grid avoids concurrent-encoder indirect-buffer hazard!)
                const uint32_t max_act = static_cast<uint32_t>(std::min(n_expert_, ntok * topk_));
                if (lw.exp_gu.is_mlx()) {
                    encode_mlx_moe_gu(enc, lw, buf_h_moe_, buf_moe_h_, ntok, max_act, /*prefill_m4=*/false);
                } else {
                    const std::string gu_fn = std::string(ntok == 1 ? "g4_moe_gu1_" : "g4_moe_gu_") + g4_gemv_suffix(lw.exp_gu.ggml_type);
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", gu_fn)];
                    [enc setBuffer:(id<MTLBuffer>)lw.exp_gu.buf offset:static_cast<NSUInteger>(lw.exp_gu.offset) atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_h_moe_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)(lw.separate_up_exps ? lw.exp_up.buf : lw.exp_gu.buf)
                            offset:static_cast<NSUInteger>(lw.separate_up_exps ? lw.exp_up.offset : lw.exp_gu.offset) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ma.gx_gu, max_act, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (ntok == 1 && !can_fuse_gu) {
                    encode_gemv(enc, lw.ffn_down, buf_ffn_mid_, 0, buf_ffn_y_, 0, ntok);
                }
                bar();

                // Wave 4: MoE Down (direct grid)
                if (lw.exp_down.is_mlx()) {
                    encode_mlx_moe_dn(enc, lw, buf_moe_h_, buf_moe_ye_, ntok, max_act, /*prefill_m4=*/false);
                } else {
                    const std::string dn_fn = std::string(ntok == 1 ? "g4_moe_dn1_" : "g4_moe_dn_") + g4_gemv_suffix(lw.exp_down.ggml_type);
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", dn_fn)];
                    [enc setBuffer:(id<MTLBuffer>)lw.exp_down.buf offset:static_cast<NSUInteger>(lw.exp_down.offset) atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(ma.gx_dn, max_act, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                bar();

                // Wave 5: Super-fused MoE combine + 3 post-norms + residual + layer_scale + next attn_norm
                G4RmsArgs ra2{H, T, rms_eps_, 1.0f, 1u,
                              (!layer_has_ple && lw.has_out_scale) ? 1u : 0u,
                              layer_has_ple ? 0u : 1u, static_cast<uint32_t>(topk_)};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_ffn_moe")];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_ffn_y_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm_1.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm_1.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm_2.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm_2.offset) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm.buf   offset:static_cast<NSUInteger>(lw.ffn_post_norm.offset)   atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_out_scale ? lw.out_scale.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_out_scale ? lw.out_scale.offset : 0ull) atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:10];
                [enc setBytes:&ra2 length:sizeof(ra2) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();
            }

            // Optional Per-Layer Embedding (E2B/E4B/12B): pe_in is in buf_x_
            if (layer_has_ple) {
                encode_gemv(enc, lw.ple_inp_gate, buf_x_, 0, buf_ple_gate_, 0, ntok);
                bar();
                G4PleArgs pa{static_cast<uint32_t>(ple_dim_), static_cast<uint32_t>(n_layers_), T,
                             static_cast<uint32_t>(il), rms_eps_, inv_sqrt_H, 0.70710678f, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_ple_gate_mul")];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_gate_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_all_  offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_gate_ offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(ple_dim_) + 15u) / 16u, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
                bar();
                encode_gemv(enc, lw.ple_proj, buf_ple_gate_, 0, buf_ple_y_, 0, ntok);
                bar();
                G4RmsArgs ra3{H, T, rms_eps_, 1.0f, 1u, lw.has_out_scale ? 1u : 0u, 1u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_ffn_dense")];
                [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_y_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.ple_post_norm.buf offset:static_cast<NSUInteger>(lw.ple_post_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_out_scale ? lw.out_scale.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_out_scale ? lw.out_scale.offset : 0ull) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:6];
                [enc setBytes:&ra3 length:sizeof(ra3) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();
            }
        }

        // 6. LM Head (buf_h_ already holds final output_norm(x)!)
        if (need_logits || need_argmax) {
            const int head_n = head_last_only ? 1 : ntok;
            const uint64_t x_off = head_last_only ? (static_cast<uint64_t>(ntok - 1) * H * 4ull) : 0ull;
            encode_gemv(enc, lm_head_, buf_h_, x_off, buf_logits_, 0, head_n);
            bar();

            G4LogitArgs la{static_cast<uint32_t>(vocab_size_), static_cast<uint32_t>(head_n), 128u, softcap_};
            if (need_logits && softcap_ > 0.0f) {
                const uint32_t tot = la.vocab_size * la.n_tok;
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_softcap")];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                [enc setBytes:&la length:sizeof(la) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();
            }
            if (need_argmax) {
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_part")];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
                [enc setBytes:&la length:sizeof(la) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(128, static_cast<NSUInteger>(head_n), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_final")];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
                [enc setBytes:&la length:sizeof(la) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, static_cast<NSUInteger>(head_n), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
    };

    if (!kG4Prof) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            run_body(cb);
            ctx_.commit_and_wait(cb, "g4_win");
        }
    } else {
        // Fine-grained per-phase GPU profiler (RAWMETAL_G4_PROFILE=1)
        double ms_qkv = 0, ms_prep = 0, ms_attn = 0, ms_ao = 0, ms_norm = 0;
        double ms_ffn_gu = 0, ms_ffn_dn = 0, ms_rt = 0, ms_moe_gu = 0, ms_moe_dn = 0, ms_head = 0;
        auto run_timed = [&](double& acc, auto&& fn) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(e);
                [e endEncoding];
                ctx_.commit_and_wait(cb, "g4_prof");
                acc += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            }
        };
        run_timed(ms_norm, [&](id<MTLComputeCommandEncoder> enc) {
            G4RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_rmsnorm")];
            [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)layers_[0].attn_norm.buf offset:static_cast<NSUInteger>(layers_[0].attn_norm.offset) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:2];
            [enc setBytes:&ra length:sizeof(ra) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        for (int il = 0; il < n_layers_; ++il) {
            const LayerWeights& lw = layers_[static_cast<size_t>(il)];
            const KvLayerBuf& kv   = kv_[static_cast<size_t>(lw.kv_source)];
            run_timed(ms_qkv, [&](id<MTLComputeCommandEncoder> enc) {
                encode_gemv(enc, lw.attn_q, buf_h_, 0, buf_q_, 0, ntok);
                if (lw.has_kv) {
                    encode_gemv(enc, lw.attn_k, buf_h_, 0, buf_k_, 0, ntok);
                    if (lw.has_v) encode_gemv(enc, lw.attn_v, buf_h_, 0, buf_v_, 0, ntok);
                }
            });
            run_timed(ms_prep, [&](id<MTLComputeCommandEncoder> enc) {
                G4QkvArgs qa{static_cast<uint32_t>(pos_), T, static_cast<uint32_t>(n_head_), static_cast<uint32_t>(lw.n_head_kv),
                             static_cast<uint32_t>(lw.head_dim), static_cast<uint32_t>(lw.is_swa ? rope_dim_swa_ : rope_dim_full_),
                             kv.kv_cap, lw.is_swa ? 1u : 0u, lw.has_kv ? 1u : 0u, lw.has_v ? 1u : 0u, static_cast<uint32_t>(kv_bits_), rms_eps_,
                             0u, 0u, 0u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_qkv_prep_kv")];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_v ? buf_v_ : buf_k_) offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_kv ? lw.attn_k_norm.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_kv ? lw.attn_k_norm.offset : 0ull) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)(lw.is_swa ? buf_inv_freq_swa_ : buf_inv_freq_full_) offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_q_rot_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:10];
                [enc setBytes:&qa length:sizeof(qa) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + (lw.has_kv ? 2 * lw.n_head_kv : 0)), T, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            run_timed(ms_attn, [&](id<MTLComputeCommandEncoder> enc) {
                const uint32_t eff_len = lw.is_swa ? static_cast<uint32_t>(std::min(pos_ + ntok, sliding_window_))
                                                   : static_cast<uint32_t>(pos_ + ntok);
                uint32_t n_parts = (eff_len > 128u) ? std::min(std::clamp((64u + static_cast<uint32_t>(n_head_) * T - 1u) / std::max(1u, static_cast<uint32_t>(n_head_) * T), 1u, 32u),
                                                               std::max(1u, (eff_len + 31u) / 32u)) : 1u;
                G4AttnArgs aa{static_cast<uint32_t>(pos_), T, static_cast<uint32_t>(n_head_), static_cast<uint32_t>(lw.n_head_kv),
                              static_cast<uint32_t>(lw.head_dim), kv.kv_cap, lw.is_swa ? 1u : 0u, static_cast<uint32_t>(sliding_window_),
                              static_cast<uint32_t>(kv_bits_), n_parts, (eff_len + n_parts - 1u) / n_parts, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_decode_part")];
                [enc setBuffer:(id<MTLBuffer>)buf_q_rot_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_po_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_pml_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_y_ offset:0 atIndex:7];
                [enc setBytes:&aa length:sizeof(aa) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(n_parts, static_cast<NSUInteger>(n_head_), T)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (n_parts > 1u) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_decode_merge")];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_po_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_pml_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_y_ offset:0 atIndex:2];
                    [enc setBytes:&aa length:sizeof(aa) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            run_timed(ms_ao, [&](id<MTLComputeCommandEncoder> enc) {
                encode_gemv(enc, lw.attn_output, buf_attn_y_, 0, buf_attn_proj_, 0, ntok);
            });
            const TensorRef& next_norm = (il + 1 < n_layers_) ? layers_[static_cast<size_t>(il + 1)].attn_norm : output_norm_;
            if (!lw.is_moe) {
                run_timed(ms_norm, [&](id<MTLComputeCommandEncoder> enc) {
                    G4RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_attn_dense")];
                    [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_proj_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)lw.attn_post_norm.buf offset:static_cast<NSUInteger>(lw.attn_post_norm.offset) atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)lw.ffn_norm.buf offset:static_cast<NSUInteger>(lw.ffn_norm.offset) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:5];
                    [enc setBytes:&ra length:sizeof(ra) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                run_timed(ms_ffn_gu, [&](id<MTLComputeCommandEncoder> enc) {
                    if (ntok == 1 && lw.ffn_gate.ggml_type == lw.ffn_up.ggml_type &&
                        (!lw.ffn_gate.is_mlx() || (lw.ffn_gate.mlx_group == lw.ffn_up.mlx_group &&
                                                   lw.ffn_gate.mlx_sb_f16 == lw.ffn_up.mlx_sb_f16)) &&
                        g4_fused_gu_supported(lw.ffn_gate.ggml_type)) {
                        encode_ffn_gu1(enc, lw.ffn_gate, lw.ffn_up, buf_h_, buf_ffn_mid_);
                    } else {
                        encode_gemv(enc, lw.ffn_gate, buf_h_, 0, buf_ffn_gate_, 0, ntok);
                        encode_gemv(enc, lw.ffn_up, buf_h_, 0, buf_ffn_up_, 0, ntok);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        const uint32_t ne = static_cast<uint32_t>(n_ff_) * T;
                        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_geglu")];
                        [enc setBuffer:(id<MTLBuffer>)buf_ffn_gate_ offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_ffn_up_ offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_ffn_mid_ offset:0 atIndex:2];
                        [enc setBytes:&ne length:sizeof(ne) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((ne + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
                run_timed(ms_ffn_dn, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_gemv(enc, lw.ffn_down, buf_ffn_mid_, 0, buf_ffn_y_, 0, ntok);
                });
                run_timed(ms_norm, [&](id<MTLComputeCommandEncoder> enc) {
                    G4RmsArgs ra2{H, T, rms_eps_, 1.0f, 1u, lw.has_out_scale ? 1u : 0u, 1u, 0u};
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_ffn_dense")];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_y_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm.offset) atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)(lw.has_out_scale ? lw.out_scale.buf : buf_dummy_f32_)
                            offset:static_cast<NSUInteger>(lw.has_out_scale ? lw.out_scale.offset : 0ull) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:6];
                    [enc setBytes:&ra2 length:sizeof(ra2) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            } else {
                run_timed(ms_norm, [&](id<MTLComputeCommandEncoder> enc) {
                    G4RmsArgs ra{H, T, rms_eps_, inv_sqrt_H, 1u, 0u, 0u, 0u};
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_attn_moe")];
                    [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_proj_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)lw.attn_post_norm.buf offset:static_cast<NSUInteger>(lw.attn_post_norm.offset) atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)lw.ffn_norm.buf offset:static_cast<NSUInteger>(lw.ffn_norm.offset) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)lw.ffn_pre_norm_2.buf offset:static_cast<NSUInteger>(lw.ffn_pre_norm_2.offset) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)lw.router_scale.buf offset:static_cast<NSUInteger>(lw.router_scale.offset) atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
                    [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)buf_h_moe_ offset:0 atIndex:8];
                    [enc setBuffer:(id<MTLBuffer>)buf_r_in_ offset:0 atIndex:9];
                    [enc setBytes:&ra length:sizeof(ra) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                G4MoeArgs ma{};
                ma.up_off = lw.separate_up_exps ? 0ull : (static_cast<uint64_t>(n_ff_exp_) * static_cast<uint64_t>(lw.exp_gu.row_bytes));
                ma.gu_stride = lw.exp_gu_stride; ma.d_stride = lw.exp_dn_stride;
                ma.gu_row = lw.exp_gu.row_bytes; ma.d_row = lw.exp_down.row_bytes;
                ma.n_embd = H; ma.n_ff_exp = static_cast<uint32_t>(n_ff_exp_); ma.n_tok = T;
                ma.topk = static_cast<uint32_t>(topk_); ma.n_expert = static_cast<uint32_t>(n_expert_);
                ma.gx_gu = static_cast<uint32_t>((n_ff_exp_ + 15) / 16); ma.gx_dn = static_cast<uint32_t>((n_embd_ + 31) / 32);
                ma.has_down_scale = (lw.exp_down_scale.buf != nil) ? 1u : 0u; ma.separate_up = lw.separate_up_exps ? 1u : 0u;
                run_timed(ms_rt, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_gemv(enc, lw.router_w, buf_r_in_, 0, buf_rt_logits_, 0, ntok, ntok == 1);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_route_topk")];
                    [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)(lw.exp_down_scale.buf != nil ? lw.exp_down_scale.buf : buf_dummy_f32_)
                            offset:static_cast<NSUInteger>(lw.exp_down_scale.buf != nil ? lw.exp_down_scale.offset : 0ull) atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_ offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:4];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (ntok >= 2) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
                        [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_ offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:1];
                        [enc setBytes:&ma length:sizeof(ma) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
                run_timed(ms_ffn_gu, [&](id<MTLComputeCommandEncoder> enc) {
                    if (ntok == 1 && lw.ffn_gate.ggml_type == lw.ffn_up.ggml_type &&
                        (!lw.ffn_gate.is_mlx() || (lw.ffn_gate.mlx_group == lw.ffn_up.mlx_group &&
                                                   lw.ffn_gate.mlx_sb_f16 == lw.ffn_up.mlx_sb_f16)) &&
                        g4_fused_gu_supported(lw.ffn_gate.ggml_type)) {
                        encode_ffn_gu1(enc, lw.ffn_gate, lw.ffn_up, buf_h_, buf_ffn_mid_);
                    } else {
                        encode_gemv(enc, lw.ffn_gate, buf_h_, 0, buf_ffn_gate_, 0, ntok);
                        encode_gemv(enc, lw.ffn_up, buf_h_, 0, buf_ffn_up_, 0, ntok);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        const uint32_t ne = static_cast<uint32_t>(n_ff_) * T;
                        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_geglu")];
                        [enc setBuffer:(id<MTLBuffer>)buf_ffn_gate_ offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_ffn_up_ offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_ffn_mid_ offset:0 atIndex:2];
                        [enc setBytes:&ne length:sizeof(ne) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((ne + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
                run_timed(ms_ffn_dn, [&](id<MTLComputeCommandEncoder> enc) {
                    encode_gemv(enc, lw.ffn_down, buf_ffn_mid_, 0, buf_ffn_y_, 0, ntok);
                });
                run_timed(ms_moe_gu, [&](id<MTLComputeCommandEncoder> enc) {
                    if (lw.exp_gu.is_mlx()) {
                        encode_mlx_moe_gu(enc, lw, buf_h_moe_, buf_moe_h_, ntok, 0u, /*prefill_m4=*/false);
                    } else {
                        const bool use_g4 = g4_fused_gu_supported(lw.exp_gu.ggml_type);
                        const std::string gu_fn = std::string(use_g4 ? (ntok == 1 ? "g4_moe_gu1_" : "g4_moe_gu_")
                                                                     : (ntok == 1 ? "fnx_g4_moe_gu1_" : "fnx_g4_moe_gu_")) +
                                                  g4_gemv_suffix(lw.exp_gu.ggml_type);
                        [enc setComputePipelineState:ctx_.pipeline(use_g4 ? "gemma4" : "flashnext", gu_fn)];
                        [enc setBuffer:(id<MTLBuffer>)lw.exp_gu.buf offset:static_cast<NSUInteger>(lw.exp_gu.offset) atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_h_moe_ offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                        [enc setBuffer:(id<MTLBuffer>)(lw.separate_up_exps ? lw.exp_up.buf : lw.exp_gu.buf)
                                offset:static_cast<NSUInteger>(lw.separate_up_exps ? lw.exp_up.offset : lw.exp_gu.offset) atIndex:5];
                        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IGU * 4u
                                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
                run_timed(ms_moe_dn, [&](id<MTLComputeCommandEncoder> enc) {
                    if (lw.exp_down.is_mlx()) {
                        encode_mlx_moe_dn(enc, lw, buf_moe_h_, buf_moe_ye_, ntok, 0u, /*prefill_m4=*/false);
                    } else {
                        const bool use_g4 = g4_fused_gu_supported(lw.exp_down.ggml_type);
                        const std::string dn_fn = std::string(use_g4 ? (ntok == 1 ? "g4_moe_dn1_" : "g4_moe_dn_")
                                                                     : (ntok == 1 ? "fnx_g4_moe_dn1_" : "fnx_g4_moe_dn_")) +
                                                  g4_gemv_suffix(lw.exp_down.ggml_type);
                        [enc setComputePipelineState:ctx_.pipeline(use_g4 ? "gemma4" : "flashnext", dn_fn)];
                        [enc setBuffer:(id<MTLBuffer>)lw.exp_down.buf offset:static_cast<NSUInteger>(lw.exp_down.offset) atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:1];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:2];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IDN * 4u
                                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
                run_timed(ms_norm, [&](id<MTLComputeCommandEncoder> enc) {
                    G4RmsArgs ra2{H, T, rms_eps_, 1.0f, 1u, lw.has_out_scale ? 1u : 0u, 1u, static_cast<uint32_t>(topk_)};
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_ffn_moe")];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_ffn_y_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm_1.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm_1.offset) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm_2.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm_2.offset) atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm.offset) atIndex:6];
                    [enc setBuffer:(id<MTLBuffer>)(lw.has_out_scale ? lw.out_scale.buf : buf_dummy_f32_)
                            offset:static_cast<NSUInteger>(lw.has_out_scale ? lw.out_scale.offset : 0ull) atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:8];
                    [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:9];
                    [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:10];
                    [enc setBytes:&ra2 length:sizeof(ra2) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
            }
        }
        if (need_logits || need_argmax) {
            run_timed(ms_head, [&](id<MTLComputeCommandEncoder> enc) {
                const int head_n = head_last_only ? 1 : ntok;
                const uint64_t x_off = head_last_only ? (static_cast<uint64_t>(ntok - 1) * H * 4ull) : 0ull;
                encode_gemv(enc, lm_head_, buf_h_, x_off, buf_logits_, 0, head_n);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                G4LogitArgs la{static_cast<uint32_t>(vocab_size_), static_cast<uint32_t>(head_n), 128u, softcap_};
                if (need_logits && softcap_ > 0.0f) {
                    const uint32_t tot = la.vocab_size * la.n_tok;
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_softcap")];
                    [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                    [enc setBytes:&la length:sizeof(la) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                if (need_argmax) {
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_part")];
                    [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
                    [enc setBytes:&la length:sizeof(la) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(128, static_cast<NSUInteger>(head_n), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_final")];
                    [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
                    [enc setBytes:&la length:sizeof(la) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, static_cast<NSUInteger>(head_n), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            });
        }
        ++prof_cnt;
        if (prof_cnt <= 8 || (prof_cnt % 16) == 0) {
            const double sum = ms_qkv + ms_prep + ms_attn + ms_ao + ms_norm + ms_ffn_gu + ms_ffn_dn + ms_rt + ms_moe_gu + ms_moe_dn + ms_head;
            std::fprintf(stderr,
                         "[g4_prof M=%d pos=%d] qkv=%.2f prep=%.2f attn=%.2f ao=%.2f norm=%.2f ffnGU=%.2f ffnDN=%.2f rt=%.2f moeGU=%.2f moeDN=%.2f head=%.2f | sum=%.2f ms\n",
                         ntok, pos_, ms_qkv, ms_prep, ms_attn, ms_ao, ms_norm, ms_ffn_gu, ms_ffn_dn, ms_rt, ms_moe_gu, ms_moe_dn, ms_head, sum);
        }
    }

    if (commit_n > 0) pos_ += commit_n;
    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += (commit_n > 0 ? commit_n : ntok);
    }
}

void Gemma4Model::run_prefill_chunk(const int* tokens, int ntok, bool need_logits, bool need_argmax, StepStats* stats,
                                    const float* override_embd, bool bidir_chunk) {
    const double t0 = now_ms();
    ensure_pf_buffers(std::min(PF_CHUNK, std::max(ntok, 64)));
    fill_embeddings(tokens, ntok, pf_.x, pf_.ple_tok, override_embd);

    const uint32_t H = static_cast<uint32_t>(n_embd_);
    const uint32_t T = static_cast<uint32_t>(ntok);
    const float inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(n_embd_));

    // Helper: cast FP32 x_buf -> FP16 pf_.xh once so Q/K/V or gate/up share pf_.xh!
    auto encode_act_f16 = [&](id<MTLComputeCommandEncoder> enc, id x_buf, uint32_t cols) {
        const uint32_t n_elems = T * cols;
        [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_act_f16")];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pf_.xh offset:0 atIndex:1];
        [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
        const uint32_t n4 = (n_elems + 3u) / 4u;
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };

    static const bool kPfProf = [] {
        const char* e = std::getenv("RAWMETAL_G4_PF_PROFILE");
        return e && std::atoi(e) != 0;
    }();
    double ms_qkv = 0, ms_prep = 0, ms_attn = 0, ms_ao = 0, ms_norm = 0;
    double ms_ffn = 0, ms_rt = 0, ms_moe_gu = 0, ms_moe_dn = 0, ms_head = 0;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        // Serial encoder cleanly protects shared pf_.wh scratch across MPP matmuls!
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        auto pf_flush = [&](double& acc) {
            if (!kPfProf) return;
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "g4_pf_p");
            acc += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            cb = ctx_.new_command_buffer();
            enc = [cb computeCommandEncoder];
        };

        if (ple_dim_ > 0 && ple_model_proj_.buf != nil) {
            encode_gemm_pf(enc, ple_model_proj_, pf_.x, 0, pf_.ple_proj, 0, ntok);
            G4PleArgs pa{static_cast<uint32_t>(ple_dim_), static_cast<uint32_t>(n_layers_), T, 0u,
                         rms_eps_, inv_sqrt_H, 0.70710678f, 0u};
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_ple_combine")];
            [enc setBuffer:(id<MTLBuffer>)pf_.ple_proj offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pf_.ple_tok  offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)ple_proj_norm_.buf offset:static_cast<NSUInteger>(ple_proj_norm_.offset) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)pf_.ple_all  offset:0 atIndex:3];
            [enc setBytes:&pa length:sizeof(pa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_layers_), T, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // Helper: true iff encode_gemm_pf consumes FP16 xh_ready directly without needing FP32 x_buf
        auto w_takes_xh = [&](const TensorRef& w) -> bool {
            if (ntok < 16) return false;
            if (w.is_mlx()) return m4_loaded_;
            if (w.ggml_type == static_cast<uint32_t>(GgmlType::BF16) &&
                (w.rows <= 64u || (w.rows <= 128u && ntok <= 64)) &&
                w.row_bytes == w.cols * 2u && (w.cols & 7u) == 0u &&
                (w.offset & 1ull) == 0ull) {
                return false;
            }
            if (m4_loaded_ && g4_m4_dq_supported(w.ggml_type)) return true;
            return false;
        };
        auto layer_qkv_takes_xh = [&](int layer_idx) -> bool {
            if (layer_idx < 0 || layer_idx >= n_layers_) return false;
            const LayerWeights& l = layers_[static_cast<size_t>(layer_idx)];
            if (!w_takes_xh(l.attn_q)) return false;
            if (l.has_kv) {
                if (!w_takes_xh(l.attn_k)) return false;
                if (l.has_v && !w_takes_xh(l.attn_v)) return false;
            }
            return true;
        };

        // Layer 0 initial attn_norm (emit FP16 pf_.h directly when layer 0 Q/K/V consumes FP16!)
        bool h_is_f16 = layer_qkv_takes_xh(0);
        {
            G4RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, h_is_f16 ? 2u : 0u, 0u};
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_rmsnorm")];
            [enc setBuffer:(id<MTLBuffer>)pf_.x offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)layers_[0].attn_norm.buf offset:static_cast<NSUInteger>(layers_[0].attn_norm.offset) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.h offset:0 atIndex:2];
            [enc setBytes:&ra length:sizeof(ra) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        for (int il = 0; il < n_layers_; ++il) {
            const LayerWeights& lw = layers_[static_cast<size_t>(il)];
            const KvLayerBuf& kv   = kv_[static_cast<size_t>(lw.kv_source)];

            // 1. Q / K / V projections (zero-copy FP16 pf_.h when emitted directly by norm!)
            id xh_h = h_is_f16 ? pf_.h : nil;
            if (!h_is_f16 && ntok >= 16) {
                encode_act_f16(enc, pf_.h, H);
                xh_h = pf_.xh;
            }
            encode_gemm_pf(enc, lw.attn_q, pf_.h, 0, pf_.q, 0, ntok, xh_h);
            if (lw.has_kv) {
                encode_gemm_pf(enc, lw.attn_k, pf_.h, 0, pf_.k, 0, ntok, xh_h);
                if (lw.has_v) encode_gemm_pf(enc, lw.attn_v, pf_.h, 0, pf_.v, 0, ntok, xh_h);
            }
            pf_flush(ms_qkv);

            // 2. Q/K RMSNorm + RoPE + V unit RMSNorm + KV cache write (FP16 transposed Q for hardware MMA FlashAttention!)
            const bool use_attn_mma = (lw.head_dim == 256 || lw.head_dim == 512);
            const uint32_t M_pad = (T + 63u) & ~63u;
            {
                G4QkvArgs qa{
                    static_cast<uint32_t>(pos_), T,
                    static_cast<uint32_t>(n_head_), static_cast<uint32_t>(lw.n_head_kv),
                    static_cast<uint32_t>(lw.head_dim),
                    static_cast<uint32_t>(lw.is_swa ? rope_dim_swa_ : rope_dim_full_),
                    kv.kv_cap, lw.is_swa ? 1u : 0u, lw.has_kv ? 1u : 0u,
                    lw.has_v ? 1u : 0u, static_cast<uint32_t>(kv_bits_), rms_eps_,
                    use_attn_mma ? 1u : 0u, M_pad, 0u, 0u
                };
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_qkv_prep_kv")];
                [enc setBuffer:(id<MTLBuffer>)pf_.q offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.k offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_v ? pf_.v : pf_.k) offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_kv ? lw.attn_k_norm.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_kv ? lw.attn_k_norm.offset : 0ull) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)(lw.is_swa ? buf_inv_freq_swa_ : buf_inv_freq_full_) offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)pf_.q_rot offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:10];
                [enc setBytes:&qa length:sizeof(qa) atIndex:11];
                const uint32_t n_h_tot = static_cast<uint32_t>(n_head_ + (lw.has_kv ? 2 * lw.n_head_kv : 0));
                [enc dispatchThreadgroups:MTLSizeMake(n_h_tot, use_attn_mma ? M_pad : T, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            pf_flush(ms_prep);

            // 3. Hardware MMA / Metal 4 NAX FlashAttention Prefill (SWA hd=256 / Full hd=512; fallback for custom dims)
            bool attn_y_f16 = false;
            {
                static const bool kDisableG4M4Fa = [] {
                    const char* e = std::getenv("RAWMETAL_G4_NO_M4_FA");
                    return e && std::atoi(e) != 0;
                }();
                static const bool kForceG4M4Fa = [] {
                    const char* e = std::getenv("RAWMETAL_G4_FORCE_M4_FA");
                    return e && std::atoi(e) != 0;
                }();
                static const int kFa512Bk32 = [] {
                    const char* e = std::getenv("RAWMETAL_G4_FA512_BK32");
                    return (e && *e) ? std::atoi(e) : 1;
                }();
                const bool use_m4_fa = m4_loaded_ && !kDisableG4M4Fa && T >= 16u &&
                                       (lw.head_dim == 256 || lw.head_dim == 512) &&
                                       (kForceG4M4Fa || ctx_.is_apple10_m5());
                attn_y_f16 = use_m4_fa && w_takes_xh(lw.attn_output);
                G4AttnArgs aa{
                    static_cast<uint32_t>(pos_), T,
                    static_cast<uint32_t>(n_head_), static_cast<uint32_t>(lw.n_head_kv),
                    static_cast<uint32_t>(lw.head_dim), kv.kv_cap,
                    lw.is_swa ? 1u : 0u, static_cast<uint32_t>(sliding_window_),
                    static_cast<uint32_t>(kv_bits_), attn_y_f16 ? 2u : 1u, bidir_chunk ? 1u : 0u, M_pad
                };
                if (use_m4_fa) {
                    const bool use_bk32_512 = (lw.head_dim == 512 && kFa512Bk32 != 0);
                    const char* fn = (lw.head_dim == 256)
                        ? "g4_attn_pf_m4_256"
                        : (use_bk32_512 ? "g4_attn_pf_m4_512_bk32" : "g4_attn_pf_m4_512");
                    [enc setComputePipelineState:ctx_.pipeline("fnx_m4", fn)];
                    [enc setBuffer:(id<MTLBuffer>)pf_.q_rot offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)pf_.attn_y offset:0 atIndex:5];
                    [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((T + 31u) / 32u, static_cast<NSUInteger>(n_head_), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (lw.head_dim == 256) {
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_prefill_mma256")];
                    [enc setBuffer:(id<MTLBuffer>)pf_.q_rot offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)pf_.attn_y offset:0 atIndex:5];
                    [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((T + 7u) / 8u, static_cast<NSUInteger>(n_head_), 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (lw.head_dim == 512) {
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_prefill_mma512")];
                    [enc setBuffer:(id<MTLBuffer>)pf_.q_rot offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)pf_.attn_y offset:0 atIndex:5];
                    [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((T + 7u) / 8u, static_cast<NSUInteger>(n_head_), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_prefill")];
                    [enc setBuffer:(id<MTLBuffer>)pf_.q_rot offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)pf_.attn_y offset:0 atIndex:5];
                    [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((T + 7u) / 8u, static_cast<NSUInteger>(n_head_), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            pf_flush(ms_attn);

            // 4. Attention output projection (reads FP16 pf_.attn_y directly when emitted by NAX FA!)
            encode_gemm_pf(enc, lw.attn_output, pf_.attn_y, 0, pf_.attn_proj, 0, ntok, attn_y_f16 ? pf_.attn_y : nil);
            pf_flush(ms_ao);

            // 5. Post-attention norm + FFN / MoE + Post-FFN norm
            const TensorRef& next_norm = (il + 1 < n_layers_) ? layers_[static_cast<size_t>(il + 1)].attn_norm : output_norm_;
            const bool layer_has_ple = (ple_dim_ > 0);
            const bool next_layer_h_f16 = (il + 1 < n_layers_) && layer_qkv_takes_xh(il + 1);
            if (!lw.is_moe) {
                const bool ffn_in_f16 = w_takes_xh(lw.ffn_gate) && w_takes_xh(lw.ffn_up);
                G4RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, ffn_in_f16 ? 2u : 0u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_attn_dense")];
                [enc setBuffer:(id<MTLBuffer>)pf_.x offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.attn_proj offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_post_norm.buf offset:static_cast<NSUInteger>(lw.attn_post_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_norm.buf offset:static_cast<NSUInteger>(lw.ffn_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)pf_.attn_out offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)pf_.h offset:0 atIndex:5];
                [enc setBytes:&ra length:sizeof(ra) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                pf_flush(ms_norm);

                id xh_f = ffn_in_f16 ? pf_.h : nil;
                if (!ffn_in_f16 && ntok >= 16) {
                    encode_act_f16(enc, pf_.h, H);
                    xh_f = pf_.xh;
                }
                auto can_ffn_mpp = [&](const TensorRef& w) {
                    return m4_loaded_ && (w.is_mlx() ? (ntok >= 16) : (ntok > 64 && g4_m4_dq_supported(w.ggml_type)));
                };
                const bool ffn_f16 = can_ffn_mpp(lw.ffn_gate) && can_ffn_mpp(lw.ffn_up) && can_ffn_mpp(lw.ffn_down);
                encode_gemm_pf(enc, lw.ffn_gate, pf_.h, 0, pf_.ffn_gate, 0, ntok, xh_f, ffn_f16);
                encode_gemm_pf(enc, lw.ffn_up,   pf_.h, 0, pf_.ffn_up,   0, ntok, xh_f, ffn_f16);
                const uint32_t ne = static_cast<uint32_t>(n_ff_) * T;
                [enc setComputePipelineState:ctx_.pipeline("gemma4", ffn_f16 ? "g4_geglu_f16" : "g4_geglu")];
                [enc setBuffer:(id<MTLBuffer>)pf_.ffn_gate offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.ffn_up   offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.ffn_mid  offset:0 atIndex:2];
                [enc setBytes:&ne length:sizeof(ne) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_gemm_pf(enc, lw.ffn_down, pf_.ffn_mid, 0, pf_.ffn_y, 0, ntok, ffn_f16 ? pf_.ffn_mid : nil);
                pf_flush(ms_ffn);

                const uint32_t next_flags = layer_has_ple ? 0u : (1u | (next_layer_h_f16 ? 2u : 0u));
                G4RmsArgs ra2{H, T, rms_eps_, 1.0f, 1u,
                              (!layer_has_ple && lw.has_out_scale) ? 1u : 0u,
                              next_flags, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_ffn_dense")];
                [enc setBuffer:(id<MTLBuffer>)pf_.attn_out offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.ffn_y offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_out_scale ? lw.out_scale.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_out_scale ? lw.out_scale.offset : 0ull) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)pf_.x offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)pf_.h offset:0 atIndex:6];
                [enc setBytes:&ra2 length:sizeof(ra2) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                pf_flush(ms_norm);
            } else {
                const bool is_mlx_moe = lw.exp_gu.is_mlx() && lw.exp_down.is_mlx();
                const bool use_m4_mlx = is_mlx_moe && m4_loaded_ && (ntok >= 16) &&
                                        ((H & 31u) == 0u) && ((static_cast<uint32_t>(n_ff_exp_) & 31u) == 0u);
                static const int kSgMoeEnv = []() {
                    const char* e = std::getenv("RAWMETAL_G4_SG_MOE");
                    return e ? std::atoi(e) : -1;
                }();
                const bool allow_sg_moe = (kSgMoeEnv >= 0) ? (kSgMoeEnv != 0) : !ctx_.is_apple10_m5();
                const bool sg_fmt_ok = !is_mlx_moe &&
                                       g4_fused_gu_supported(lw.exp_gu.ggml_type) &&
                                       g4_fused_gu_supported(lw.exp_down.ggml_type) &&
                                       ((H & 31u) == 0u) && ((static_cast<uint32_t>(n_ff_exp_) & 31u) == 0u);
                const bool m4_fmt_ok = !is_mlx_moe &&
                                       g4_m4_dq_supported(lw.exp_gu.ggml_type) &&
                                       g4_m4_dq_supported(lw.exp_down.ggml_type) &&
                                       ((H & 31u) == 0u) && ((static_cast<uint32_t>(n_ff_exp_) & 31u) == 0u);
                const bool use_sg_moe = allow_sg_moe && sg_fmt_ok && (ntok >= 16) && (ntok > 64 || !m4_loaded_);
                const bool use_m4_moe = !is_mlx_moe && !use_sg_moe && m4_loaded_ && m4_fmt_ok && (ntok >= 16);
                const bool use_moe_mma = !is_mlx_moe && !use_sg_moe && !use_m4_moe &&
                                         (lw.exp_gu.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0)) &&
                                         (lw.exp_down.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0)) &&
                                         ((H & 31u) == 0u) && ((static_cast<uint32_t>(n_ff_exp_) & 31u) == 0u) &&
                                         (ntok >= 16);
                const bool pa_h_f16   = w_takes_xh(lw.ffn_gate) && w_takes_xh(lw.ffn_up);
                const bool pa_hm_f16  = (use_m4_mlx || use_sg_moe || use_m4_moe);
                const bool pa_ri_f16  = w_takes_xh(lw.router_w);
                const uint32_t pa_flags = (pa_h_f16 ? 2u : 0u) | (pa_hm_f16 ? 4u : 0u) | (pa_ri_f16 ? 8u : 0u);

                G4RmsArgs ra{H, T, rms_eps_, inv_sqrt_H, 1u, 0u, pa_flags, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_attn_moe")];
                [enc setBuffer:(id<MTLBuffer>)pf_.x offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.attn_proj offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_post_norm.buf offset:static_cast<NSUInteger>(lw.attn_post_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_norm.buf offset:static_cast<NSUInteger>(lw.ffn_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_pre_norm_2.buf offset:static_cast<NSUInteger>(lw.ffn_pre_norm_2.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.router_scale.buf offset:static_cast<NSUInteger>(lw.router_scale.offset) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)pf_.attn_out offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)pf_.h offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)pf_.h_moe offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)pf_.r_in offset:0 atIndex:9];
                [enc setBytes:&ra length:sizeof(ra) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                pf_flush(ms_norm);

                // Shared MLP (zero-copy FP16 pf_.h when pa_h_f16!)
                id xh_f = pa_h_f16 ? pf_.h : nil;
                if (!pa_h_f16 && ntok >= 16) {
                    encode_act_f16(enc, pf_.h, H);
                    xh_f = pf_.xh;
                }
                auto can_ffn_mpp = [&](const TensorRef& w) {
                    return m4_loaded_ && (w.is_mlx() ? (ntok >= 16) : (ntok > 64 && g4_m4_dq_supported(w.ggml_type)));
                };
                const bool ffn_f16 = can_ffn_mpp(lw.ffn_gate) && can_ffn_mpp(lw.ffn_up) && can_ffn_mpp(lw.ffn_down);
                encode_gemm_pf(enc, lw.ffn_gate, pf_.h, 0, pf_.ffn_gate, 0, ntok, xh_f, ffn_f16);
                encode_gemm_pf(enc, lw.ffn_up,   pf_.h, 0, pf_.ffn_up,   0, ntok, xh_f, ffn_f16);
                const uint32_t ne = static_cast<uint32_t>(n_ff_) * T;
                [enc setComputePipelineState:ctx_.pipeline("gemma4", ffn_f16 ? "g4_geglu_f16" : "g4_geglu")];
                [enc setBuffer:(id<MTLBuffer>)pf_.ffn_gate offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.ffn_up   offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.ffn_mid  offset:0 atIndex:2];
                [enc setBytes:&ne length:sizeof(ne) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((ne + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_gemm_pf(enc, lw.ffn_down, pf_.ffn_mid, 0, pf_.ffn_y, 0, ntok, ffn_f16 ? pf_.ffn_mid : nil);
                pf_flush(ms_ffn);

                // MoE router + deduplicated grouped GU + Down
                encode_gemm_pf(enc, lw.router_w, pf_.r_in, 0, pf_.rt_logits, 0, ntok, pa_ri_f16 ? pf_.r_in : nil);
                G4MoeArgs ma{};
                ma.up_off         = lw.separate_up_exps ? 0ull : (static_cast<uint64_t>(n_ff_exp_) * static_cast<uint64_t>(lw.exp_gu.row_bytes));
                ma.gu_stride      = lw.exp_gu_stride;
                ma.d_stride       = lw.exp_dn_stride;
                ma.gu_row         = lw.exp_gu.row_bytes;
                ma.d_row          = lw.exp_down.row_bytes;
                ma.n_embd         = H;
                ma.n_ff_exp       = static_cast<uint32_t>(n_ff_exp_);
                ma.n_tok          = T;
                ma.topk           = static_cast<uint32_t>(topk_);
                ma.n_expert       = static_cast<uint32_t>(n_expert_);
                ma.gx_gu          = (use_m4_mlx || use_sg_moe || use_m4_moe || use_moe_mma)
                                        ? static_cast<uint32_t>((n_ff_exp_ + 31) / 32)
                                        : static_cast<uint32_t>((n_ff_exp_ + 15) / 16);
                ma.gx_dn          = (use_m4_mlx || use_sg_moe || use_m4_moe || use_moe_mma)
                                        ? static_cast<uint32_t>((n_embd_ + 63) / 64)
                                        : static_cast<uint32_t>((n_embd_ + 31) / 32);
                ma.has_down_scale = (lw.exp_down_scale.buf != nil) ? 1u : 0u;
                ma.separate_up    = lw.separate_up_exps ? 1u : 0u;
                static const int kG4TileMEnv = [] {
                    const char* e = std::getenv("RAWMETAL_G4_MOE_TILE_M");
                    return (e && *e) ? std::atoi(e) : -1;
                }();
                ma.tile_m         = (use_m4_mlx && kG4TileMEnv >= 0)
                                        ? static_cast<uint32_t>(kG4TileMEnv)
                                        : (use_sg_moe ? 48u : ((use_moe_mma || use_m4_mlx) ? 64u : (use_m4_moe ? 32u : 0u)));

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_route_topk")];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_logits offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)(lw.exp_down_scale.buf != nil ? lw.exp_down_scale.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.exp_down_scale.buf != nil ? lw.exp_down_scale.offset : 0ull) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_ids offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_wts offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:4];
                [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_ids offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:1];
                [enc setBytes:&ma length:sizeof(ma) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                pf_flush(ms_rt);

                static const bool kYeBf16 = [] {
                    const char* e = std::getenv("RAWMETAL_G4_YE_BF16");
                    return e && std::atoi(e) != 0;
                }();
                const bool ye_f16 = use_m4_mlx && kYeBf16;
                if (is_mlx_moe) {
                    id moe_x_in = pf_.h_moe;
                    if (use_m4_mlx && !pa_hm_f16) {
                        encode_act_f16(enc, pf_.h_moe, H);
                        moe_x_in = pf_.xh;
                    }
                    encode_mlx_moe_gu(enc, lw, moe_x_in, pf_.moe_h, ntok, 0u, use_m4_mlx);
                    pf_flush(ms_moe_gu);
                    encode_mlx_moe_dn(enc, lw, pf_.moe_h, pf_.moe_ye, ntok, 0u, use_m4_mlx, ye_f16);
                    pf_flush(ms_moe_dn);
                } else if (use_sg_moe || use_m4_moe) {
                    id moe_x_in = pf_.h_moe;
                    if (!pa_hm_f16) {
                        encode_act_f16(enc, pf_.h_moe, H);
                        moe_x_in = pf_.xh;
                    }
                    const char* lib_name = use_sg_moe ? "gemma4" : "fnx_m4";
                    const std::string gu_fn = std::string(use_sg_moe ? "g4_sg_moe_gu_pf_" : "g4_m4_moe_gu_pf_") + g4_gemv_suffix(lw.exp_gu.ggml_type);
                    [enc setComputePipelineState:ctx_.pipeline(lib_name, gu_fn)];
                    [enc setBuffer:(id<MTLBuffer>)lw.exp_gu.buf offset:static_cast<NSUInteger>(lw.exp_gu.offset) atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)moe_x_in offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)pf_.moe_h offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)(lw.separate_up_exps ? lw.exp_up.buf : lw.exp_gu.buf)
                            offset:static_cast<NSUInteger>(lw.separate_up_exps ? lw.exp_up.offset : lw.exp_gu.offset) atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IGU * 4u
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    pf_flush(ms_moe_gu);

                    const std::string dn_fn = std::string(use_sg_moe ? "g4_sg_moe_dn_pf_" : "g4_m4_moe_down_pf_") + g4_gemv_suffix(lw.exp_down.ggml_type);
                    [enc setComputePipelineState:ctx_.pipeline(lib_name, dn_fn)];
                    [enc setBuffer:(id<MTLBuffer>)lw.exp_down.buf offset:static_cast<NSUInteger>(lw.exp_down.offset) atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.moe_h offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                    [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IDN * 4u
                                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    pf_flush(ms_moe_dn);
                } else {
                    const bool use_g4_gu = use_moe_mma || g4_fused_gu_supported(lw.exp_gu.ggml_type);
                    const std::string gu_fn = use_moe_mma
                        ? std::string("g4_moe_gu_mma_q8_0")
                        : (std::string(use_g4_gu ? "g4_moe_gu_" : "fnx_g4_moe_gu_") + g4_gemv_suffix(lw.exp_gu.ggml_type));
                    [enc setComputePipelineState:ctx_.pipeline(use_g4_gu ? "gemma4" : "flashnext", gu_fn)];
                    [enc setBuffer:(id<MTLBuffer>)lw.exp_gu.buf offset:static_cast<NSUInteger>(lw.exp_gu.offset) atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.h_moe offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)pf_.moe_h offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)(lw.separate_up_exps ? lw.exp_up.buf : lw.exp_gu.buf)
                            offset:static_cast<NSUInteger>(lw.separate_up_exps ? lw.exp_up.offset : lw.exp_gu.offset) atIndex:5];
                    [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IGU * 4u
                                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    pf_flush(ms_moe_gu);

                    const bool use_g4_dn = use_moe_mma || g4_fused_gu_supported(lw.exp_down.ggml_type);
                    const std::string dn_fn = use_moe_mma
                        ? std::string("g4_moe_dn_mma_q8_0")
                        : (std::string(use_g4_dn ? "g4_moe_dn_" : "fnx_g4_moe_dn_") + g4_gemv_suffix(lw.exp_down.ggml_type));
                    [enc setComputePipelineState:ctx_.pipeline(use_g4_dn ? "gemma4" : "flashnext", dn_fn)];
                    [enc setBuffer:(id<MTLBuffer>)lw.exp_down.buf offset:static_cast<NSUInteger>(lw.exp_down.offset) atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)pf_.moe_h offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                    [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_ indirectBufferOffset:G4_P_IDN * 4u
                                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    pf_flush(ms_moe_dn);
                }

                const uint32_t next_flags = (layer_has_ple ? 0u : (1u | (next_layer_h_f16 ? 2u : 0u))) | (ye_f16 ? 4u : 0u);
                G4RmsArgs ra2{H, T, rms_eps_, 1.0f, 1u,
                              (!layer_has_ple && lw.has_out_scale) ? 1u : 0u,
                              next_flags, static_cast<uint32_t>(topk_)};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_ffn_moe")];
                [enc setBuffer:(id<MTLBuffer>)pf_.attn_out offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.ffn_y offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_wts offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm_1.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm_1.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm_2.buf offset:static_cast<NSUInteger>(lw.ffn_post_norm_2.offset) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)lw.ffn_post_norm.buf   offset:static_cast<NSUInteger>(lw.ffn_post_norm.offset)   atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_out_scale ? lw.out_scale.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_out_scale ? lw.out_scale.offset : 0ull) atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)pf_.x offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)pf_.h offset:0 atIndex:10];
                [enc setBytes:&ra2 length:sizeof(ra2) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                pf_flush(ms_norm);
            }

            if (layer_has_ple) {
                encode_gemm_pf(enc, lw.ple_inp_gate, pf_.x, 0, pf_.ple_gate, 0, ntok);
                G4PleArgs pa{static_cast<uint32_t>(ple_dim_), static_cast<uint32_t>(n_layers_), T,
                             static_cast<uint32_t>(il), rms_eps_, inv_sqrt_H, 0.70710678f, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_ple_gate_mul")];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_gate offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_all  offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_gate offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(ple_dim_) + 15u) / 16u, T, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
                encode_gemm_pf(enc, lw.ple_proj, pf_.ple_gate, 0, pf_.ple_y, 0, ntok);
                G4RmsArgs ra3{H, T, rms_eps_, 1.0f, 1u, lw.has_out_scale ? 1u : 0u, 1u | (next_layer_h_f16 ? 2u : 0u), 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_post_ffn_dense")];
                [enc setBuffer:(id<MTLBuffer>)pf_.x offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.ple_y offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.ple_post_norm.buf offset:static_cast<NSUInteger>(lw.ple_post_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_out_scale ? lw.out_scale.buf : buf_dummy_f32_)
                        offset:static_cast<NSUInteger>(lw.has_out_scale ? lw.out_scale.offset : 0ull) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)pf_.x offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)pf_.h offset:0 atIndex:6];
                [enc setBytes:&ra3 length:sizeof(ra3) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            h_is_f16 = next_layer_h_f16;
        }

        if (need_logits || need_argmax) {
            const uint64_t x_off = static_cast<uint64_t>(ntok - 1) * H * 4ull;
            encode_gemv(enc, lm_head_, pf_.h, x_off, buf_logits_, 0, 1);
            G4LogitArgs la{static_cast<uint32_t>(vocab_size_), 1u, 128u, softcap_};
            if (need_logits && softcap_ > 0.0f) {
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_softcap")];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                [enc setBytes:&la length:sizeof(la) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((la.vocab_size + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (need_argmax) {
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_part")];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
                [enc setBytes:&la length:sizeof(la) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_final")];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
                [enc setBytes:&la length:sizeof(la) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
        ctx_.commit_and_wait(cb, "g4_pf");
        if (kPfProf) {
            ms_head += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            const double sum = ms_qkv + ms_prep + ms_attn + ms_ao + ms_norm + ms_ffn + ms_rt + ms_moe_gu + ms_moe_dn + ms_head;
            std::fprintf(stderr,
                         "[g4_pf_prof T=%d pos=%d] qkv=%.1f prep=%.1f attn=%.1f ao=%.1f norm=%.1f ffn=%.1f rt=%.1f moeGU=%.1f moeDN=%.1f head=%.1f | sum=%.1f ms\n",
                         ntok, pos_, ms_qkv, ms_prep, ms_attn, ms_ao, ms_norm, ms_ffn, ms_rt, ms_moe_gu, ms_moe_dn, ms_head, sum);
        }
    }

    pos_ += ntok;
    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += ntok;
    }
}

const float* Gemma4Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    if (!tokens || n_tokens <= 0) throw std::runtime_error("Gemma4::forward: empty tokens");
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("Gemma4: sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    static const bool kNoPf = [] {
        const char* e = std::getenv("RAWMETAL_G4_NO_PF");
        return e && std::atoi(e) != 0;
    }();

    static const int kG4MaxPf = [] {
        const char* e = std::getenv("RAWMETAL_G4_MAX_PF");
        return (e && *e) ? std::clamp(std::atoi(e), 64, PF_CHUNK) : -1;
    }();
    const int swa_safe = (swa_kv_cap_ > sliding_window_) ? (swa_kv_cap_ - sliding_window_) : PF_CHUNK;
    const int pf_chunk_cap = std::min((kG4MaxPf > 0) ? kG4MaxPf : pf_max_chunk_, swa_safe);
    int off = 0;
    while (off < n_tokens) {
        const int rem = n_tokens - off;
        if (!kNoPf && rem >= 16) {
            const int take = std::min(pf_chunk_cap, rem);
            const bool is_last = (off + take == n_tokens);
            run_prefill_chunk(tokens + off, take, is_last, is_last && (out_argmax != nullptr), stats);
            token_history_.insert(token_history_.end(), tokens + off, tokens + off + take);
            if (enable_pld_) suffix_cache_.push_session_tokens(tokens + off, static_cast<size_t>(take));
            off += take;
        } else {
            const int take = std::min(MAX_WIN, rem);
            const bool is_last = (off + take == n_tokens);
            run_window(tokens + off, take, is_last, is_last && (out_argmax != nullptr),
                       /*head_last_only=*/true, /*commit_n=*/take, stats);
            token_history_.insert(token_history_.end(), tokens + off, tokens + off + take);
            if (enable_pld_) suffix_cache_.push_session_tokens(tokens + off, static_cast<size_t>(take));
            off += take;
        }
    }
    if (out_argmax) {
        *out_argmax = static_cast<int>(static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents])[0]);
    }
    return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

EncodedImage Gemma4Model::encode_image_url(const std::string& url, int max_edge) {
    if (!vision_ || !vision_->ready()) {
        throw std::runtime_error("Gemma4Model: vision tower not available (provide --mmproj <path> for GGUF or use a multimodal safetensors model)");
    }
    return vision_->encode_url(url, max_edge);
}

int Gemma4Model::count_image_tokens_url(const std::string& url, int max_edge) const {
    if (!vision_ || !vision_->ready()) {
        throw std::runtime_error("Gemma4Model: vision tower not available");
    }
    return vision_->count_image_tokens_url(url, max_edge);
}

const float* Gemma4Model::forward_multimodal(
    const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
    int* out_argmax, StepStats* stats
) {
    if (images.empty() || !vision_ || !vision_->ready()) {
        return forward(tokens, n_tokens, out_argmax, stats);
    }
    if (!tokens || n_tokens <= 0) throw std::runtime_error("Gemma4::forward_multimodal: empty tokens");
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("Gemma4: sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const int img_tok = vision_->image_token_id();
    bool has_any_img = false;
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] == img_tok) { has_any_img = true; break; }
    }
    if (!has_any_img) {
        return forward(tokens, n_tokens, out_argmax, stats);
    }

    static const bool kNoPf = [] {
        const char* e = std::getenv("RAWMETAL_G4_NO_PF");
        return e && std::atoi(e) != 0;
    }();
    static const int kG4MaxPf = [] {
        const char* e = std::getenv("RAWMETAL_G4_MAX_PF");
        return (e && *e) ? std::clamp(std::atoi(e), 64, PF_CHUNK) : -1;
    }();
    const int swa_safe = (swa_kv_cap_ > sliding_window_) ? (swa_kv_cap_ - sliding_window_) : PF_CHUNK;
    const int pf_chunk_cap = std::min((kG4MaxPf > 0) ? kG4MaxPf : pf_max_chunk_, swa_safe);
    const bool use_bidir = vision_->use_bidirectional_image_attn();

    size_t img_idx = 0;
    int img_tok_off = 0;
    int off = 0;
    while (off < n_tokens) {
        if (tokens[off] == img_tok) {
            int end = off;
            while (end < n_tokens && tokens[end] == img_tok) ++end;
            int run_rem = end - off;
            int run_pos = off;
            while (run_rem > 0) {
                while (img_idx < images.size() && img_tok_off >= images[img_idx].num_tokens()) {
                    ++img_idx;
                    img_tok_off = 0;
                }
                if (img_idx >= images.size()) {
                    throw std::runtime_error("Gemma4::forward_multimodal: more image tokens than provided EncodedImages");
                }
                const auto& img = images[img_idx];
                const int img_avail = img.num_tokens() - img_tok_off;
                const int take = std::min({run_rem, img_avail, pf_chunk_cap});
                const size_t need_floats = static_cast<size_t>(img_tok_off + take) * static_cast<size_t>(n_embd_);
                if (!img.embeddings_data() || img.embeddings_size() < need_floats) {
                    throw std::runtime_error("Gemma4::forward_multimodal: EncodedImage embedding buffer too small for hidden_size=" + std::to_string(n_embd_));
                }
                const float* emb_ptr = img.embeddings_data() + static_cast<size_t>(img_tok_off) * static_cast<size_t>(n_embd_);
                const bool is_last = (run_pos + take == n_tokens);
                run_prefill_chunk(tokens + run_pos, take, is_last, is_last && (out_argmax != nullptr),
                                  stats, emb_ptr, use_bidir);
                token_history_.insert(token_history_.end(), tokens + run_pos, tokens + run_pos + take);
                if (enable_pld_) suffix_cache_.push_session_tokens(tokens + run_pos, static_cast<size_t>(take));
                run_pos += take;
                run_rem -= take;
                img_tok_off += take;
            }
            off = end;
        } else {
            int end = off;
            while (end < n_tokens && tokens[end] != img_tok) ++end;
            int t_pos = off;
            while (t_pos < end) {
                const int rem = end - t_pos;
                if (!kNoPf && rem >= 16) {
                    const int take = std::min(pf_chunk_cap, rem);
                    const bool is_last = (t_pos + take == n_tokens);
                    run_prefill_chunk(tokens + t_pos, take, is_last, is_last && (out_argmax != nullptr), stats);
                    token_history_.insert(token_history_.end(), tokens + t_pos, tokens + t_pos + take);
                    if (enable_pld_) suffix_cache_.push_session_tokens(tokens + t_pos, static_cast<size_t>(take));
                    t_pos += take;
                } else {
                    const int take = std::min(MAX_WIN, rem);
                    const bool is_last = (t_pos + take == n_tokens);
                    run_window(tokens + t_pos, take, is_last, is_last && (out_argmax != nullptr),
                               /*head_last_only=*/true, /*commit_n=*/take, stats);
                    token_history_.insert(token_history_.end(), tokens + t_pos, tokens + t_pos + take);
                    if (enable_pld_) suffix_cache_.push_session_tokens(tokens + t_pos, static_cast<size_t>(take));
                    t_pos += take;
                }
            }
            off = end;
        }
    }
    if (out_argmax) {
        *out_argmax = static_cast<int>(static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents])[0]);
    }
    return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int Gemma4Model::forward_greedy(int token, StepStats* stats) {
    if (pos_ + 1 > max_seq_len_) {
        throw std::runtime_error("Gemma4: sequence length exceeds max_seq_len");
    }
    run_window(&token, 1, /*need_logits=*/false, /*need_argmax=*/true, /*head_last_only=*/true, /*commit_n=*/1, stats);
    token_history_.push_back(token);
    if (enable_pld_) suffix_cache_.push_session_token(token);
    return static_cast<int>(static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents])[0]);
}

void Gemma4Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    if (!enable_pld_ || pos_ + 2 > max_seq_len_) {
        out_tokens.push_back(forward_greedy(anchor_token, stats));
        return;
    }
    int cap = std::min(MAX_WIN - 1, max_seq_len_ - pos_ - 1);
    if (max_spec_tokens_ > 0) cap = std::min(cap, std::max(0, max_spec_tokens_ - 1));

    SuffixResult sr{};
    if (cap >= 2) {
        sr = suffix_cache_.lookup(token_history_, anchor_token, -1, cap, pld_cursor_, pld_cursor_sess_);
    }
    const int min_match = is_moe_ ? 4 : 3;
    const bool strong_hit = (sr.n_branches > 0 && sr.b[0].match_len >= min_match && sr.b[0].cont_len >= 2);
    if (!strong_hit) {
        pld_cursor_ = -1;
        out_tokens.push_back(forward_greedy(anchor_token, stats));
        return;
    }

    const int nd = std::min(cap, sr.b[0].cont_len);
    int win[MAX_WIN];
    win[0] = anchor_token;
    for (int i = 0; i < nd; ++i) win[1 + i] = sr.b[0].cont[i];
    const int T = 1 + nd;

    const double t0 = now_ms();
    run_window(win, T, /*need_logits=*/false, /*need_argmax=*/true, /*head_last_only=*/false, /*commit_n=*/0, nullptr);
    const int32_t* ao = static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);

    int n_acc = 0;
    for (int i = 0; i < T; ++i) {
        const int pred = static_cast<int>(ao[i]);
        out_tokens.push_back(pred);
        if (i < nd && pred == win[1 + i]) ++n_acc;
        else break;
    }
    const int n_keep = n_acc + 1;
    // SWA ring-buffer has +16 slack and Full KV is linear, so advancing pos_ by n_keep cleanly commits exact prefix!
    pos_ += n_keep;
    token_history_.insert(token_history_.end(), win, win + n_keep);
    suffix_cache_.push_session_tokens(win, static_cast<size_t>(n_keep));
    if (n_acc > 0 && sr.b[0].best_pos >= 0) {
        pld_cursor_ = sr.b[0].best_pos + n_acc;
        pld_cursor_sess_ = sr.b[0].from_session;
    } else {
        pld_cursor_ = -1;
    }
    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += n_keep;
        stats->mtp_drafted += nd;
        stats->mtp_accepted += n_acc;
        stats->pld_hits += n_acc;
    }
}

void Gemma4Model::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    if (!enable_pld_ || pos_ + 2 > max_seq_len_) {
        const float* lg = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, vocab_size_));
        return;
    }
    int cap = std::min(MAX_WIN - 1, max_seq_len_ - pos_ - 1);
    if (max_spec_tokens_ > 0) cap = std::min(cap, std::max(0, max_spec_tokens_ - 1));

    SuffixResult sr{};
    if (cap >= 2) {
        sr = suffix_cache_.lookup(token_history_, anchor_token, -1, cap, pld_cursor_, pld_cursor_sess_);
    }
    const int min_match = is_moe_ ? 5 : 4;
    if (!(sr.n_branches > 0 && sr.b[0].match_len >= min_match && sr.b[0].cont_len >= 2)) {
        pld_cursor_ = -1;
        const float* lg = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, vocab_size_));
        return;
    }

    const int nd = std::min(cap, sr.b[0].cont_len);
    int win[MAX_WIN];
    win[0] = anchor_token;
    for (int i = 0; i < nd; ++i) win[1 + i] = sr.b[0].cont[i];
    const int T = 1 + nd;

    const double t0 = now_ms();
    run_window(win, T, /*need_logits=*/true, /*need_argmax=*/false, /*head_last_only=*/false, /*commit_n=*/0, nullptr);
    const float* lg_base = static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);

    int n_acc = 0;
    for (int i = 0; i < T; ++i) {
        const float* lg = lg_base + static_cast<size_t>(i) * static_cast<size_t>(vocab_size_);
        const int tok = sampler.sample(lg, vocab_size_);
        out_tokens.push_back(tok);
        if (i < nd && tok == win[1 + i]) ++n_acc;
        else break;
    }
    const int n_keep = n_acc + 1;
    pos_ += n_keep;
    token_history_.insert(token_history_.end(), win, win + n_keep);
    suffix_cache_.push_session_tokens(win, static_cast<size_t>(n_keep));
    if (n_acc > 0 && sr.b[0].best_pos >= 0) {
        pld_cursor_ = sr.b[0].best_pos + n_acc;
        pld_cursor_sess_ = sr.b[0].from_session;
    } else {
        pld_cursor_ = -1;
    }
    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += n_keep;
        stats->mtp_drafted += nd;
        stats->mtp_accepted += n_acc;
        stats->pld_hits += n_acc;
    }
}

bool Gemma4Model::save_ram_snapshot(const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes,
                                    int pin_priority) {
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
    RamSnapshot snap;
    snap.tokens = tokens;
    snap.image_hashes = image_hashes;
    snap.pos = pos_;
    snap.pin_priority = pin_priority;
    snap.lru_tick = ++ram_snap_tick_;
    snap.k_bytes.resize(static_cast<size_t>(n_layers_));
    snap.v_bytes.resize(static_cast<size_t>(n_layers_));
    snap.ksc_bytes.resize(static_cast<size_t>(n_layers_));
    snap.vsc_bytes.resize(static_cast<size_t>(n_layers_));

    for (int il = 0; il < n_layers_; ++il) {
        const auto& lw = layers_[static_cast<size_t>(il)];
        if (!lw.has_kv) continue;
        const auto& kv = kv_[static_cast<size_t>(il)];
        const size_t pos_u = static_cast<size_t>(pos_);
        const size_t n_slots = lw.is_swa ? std::min<size_t>(static_cast<size_t>(sliding_window_), pos_u) : pos_u;
        const size_t t_start = pos_u - n_slots;
        const size_t r0 = lw.is_swa ? (t_start % kv.kv_cap) : 0u;
        const size_t len1 = lw.is_swa ? std::min<size_t>(n_slots, kv.kv_cap - r0) : n_slots;
        const size_t len2 = n_slots - len1;
        const size_t slot_elems = static_cast<size_t>(lw.n_head_kv) * static_cast<size_t>(lw.head_dim);
        const size_t slot_bsz = (kv_bits_ == 16) ? (slot_elems * 2u) : slot_elems;
        snap.k_bytes[static_cast<size_t>(il)].resize(n_slots * slot_bsz);
        snap.v_bytes[static_cast<size_t>(il)].resize(n_slots * slot_bsz);
        const uint8_t* kp = static_cast<const uint8_t*>([(id<MTLBuffer>)kv.k contents]);
        const uint8_t* vp = static_cast<const uint8_t*>([(id<MTLBuffer>)kv.v contents]);
        std::memcpy(snap.k_bytes[static_cast<size_t>(il)].data(), kp + r0 * slot_bsz, len1 * slot_bsz);
        std::memcpy(snap.v_bytes[static_cast<size_t>(il)].data(), vp + r0 * slot_bsz, len1 * slot_bsz);
        if (len2 > 0u) {
            std::memcpy(snap.k_bytes[static_cast<size_t>(il)].data() + len1 * slot_bsz, kp, len2 * slot_bsz);
            std::memcpy(snap.v_bytes[static_cast<size_t>(il)].data() + len1 * slot_bsz, vp, len2 * slot_bsz);
        }
        if (kv_bits_ == 8) {
            const size_t slot_ssz = (slot_elems / 32u) * 2u;
            snap.ksc_bytes[static_cast<size_t>(il)].resize(n_slots * slot_ssz);
            snap.vsc_bytes[static_cast<size_t>(il)].resize(n_slots * slot_ssz);
            const uint8_t* ksp = static_cast<const uint8_t*>([(id<MTLBuffer>)kv.ksc contents]);
            const uint8_t* vsp = static_cast<const uint8_t*>([(id<MTLBuffer>)kv.vsc contents]);
            std::memcpy(snap.ksc_bytes[static_cast<size_t>(il)].data(), ksp + r0 * slot_ssz, len1 * slot_ssz);
            std::memcpy(snap.vsc_bytes[static_cast<size_t>(il)].data(), vsp + r0 * slot_ssz, len1 * slot_ssz);
            if (len2 > 0u) {
                std::memcpy(snap.ksc_bytes[static_cast<size_t>(il)].data() + len1 * slot_ssz, ksp, len2 * slot_ssz);
                std::memcpy(snap.vsc_bytes[static_cast<size_t>(il)].data() + len1 * slot_ssz, vsp, len2 * slot_ssz);
            }
        }
    }

    constexpr size_t kMaxSnaps = 4;
    if (ram_snaps_.size() >= kMaxSnaps) {
        auto victim = std::min_element(ram_snaps_.begin(), ram_snaps_.end(), [](const RamSnapshot& a, const RamSnapshot& b) {
            if (a.pin_priority != b.pin_priority) return a.pin_priority < b.pin_priority;
            return a.lru_tick < b.lru_tick;
        });
        *victim = std::move(snap);
    } else {
        ram_snaps_.push_back(std::move(snap));
    }
    return true;
}

int Gemma4Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                           std::vector<int>& out_tokens,
                                           const std::vector<uint64_t>& target_image_hashes,
                                           std::vector<uint64_t>* out_image_hashes) {
    if (out_image_hashes) out_image_hashes->clear();
    if (ram_snaps_.empty()) return 0;
    int best_idx = -1;
    int best_len = 0;
    for (int i = 0; i < static_cast<int>(ram_snaps_.size()); ++i) {
        const auto& s = ram_snaps_[static_cast<size_t>(i)];
        if (s.pos > static_cast<int>(target_tokens.size())) continue;
        if (s.pos <= best_len) continue;
        if (s.image_hashes.size() > target_image_hashes.size()) continue;
        if (!std::equal(s.image_hashes.begin(), s.image_hashes.end(), target_image_hashes.begin())) continue;
        if (std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) {
            best_len = s.pos;
            best_idx = i;
        }
    }
    if (best_idx < 0) return 0;
    auto& s = ram_snaps_[static_cast<size_t>(best_idx)];
    s.lru_tick = ++ram_snap_tick_;
    if (out_image_hashes) *out_image_hashes = s.image_hashes;

    const size_t pos_u = static_cast<size_t>(s.pos);
    for (int il = 0; il < n_layers_; ++il) {
        const auto& lw = layers_[static_cast<size_t>(il)];
        if (!lw.has_kv) continue;
        const auto& kv = kv_[static_cast<size_t>(il)];
        const size_t n_slots = lw.is_swa ? std::min<size_t>(static_cast<size_t>(sliding_window_), pos_u) : pos_u;
        const size_t t_start = pos_u - n_slots;
        const size_t r0 = lw.is_swa ? (t_start % kv.kv_cap) : 0u;
        const size_t len1 = lw.is_swa ? std::min<size_t>(n_slots, kv.kv_cap - r0) : n_slots;
        const size_t len2 = n_slots - len1;
        const size_t slot_elems = static_cast<size_t>(lw.n_head_kv) * static_cast<size_t>(lw.head_dim);
        const size_t slot_bsz = (kv_bits_ == 16) ? (slot_elems * 2u) : slot_elems;
        if (!s.k_bytes[static_cast<size_t>(il)].empty()) {
            uint8_t* kp = static_cast<uint8_t*>([(id<MTLBuffer>)kv.k contents]);
            uint8_t* vp = static_cast<uint8_t*>([(id<MTLBuffer>)kv.v contents]);
            std::memcpy(kp + r0 * slot_bsz, s.k_bytes[static_cast<size_t>(il)].data(), len1 * slot_bsz);
            std::memcpy(vp + r0 * slot_bsz, s.v_bytes[static_cast<size_t>(il)].data(), len1 * slot_bsz);
            if (len2 > 0u) {
                std::memcpy(kp, s.k_bytes[static_cast<size_t>(il)].data() + len1 * slot_bsz, len2 * slot_bsz);
                std::memcpy(vp, s.v_bytes[static_cast<size_t>(il)].data() + len1 * slot_bsz, len2 * slot_bsz);
            }
        }
        if (kv_bits_ == 8 && !s.ksc_bytes[static_cast<size_t>(il)].empty()) {
            const size_t slot_ssz = (slot_elems / 32u) * 2u;
            uint8_t* ksp = static_cast<uint8_t*>([(id<MTLBuffer>)kv.ksc contents]);
            uint8_t* vsp = static_cast<uint8_t*>([(id<MTLBuffer>)kv.vsc contents]);
            std::memcpy(ksp + r0 * slot_ssz, s.ksc_bytes[static_cast<size_t>(il)].data(), len1 * slot_ssz);
            std::memcpy(vsp + r0 * slot_ssz, s.vsc_bytes[static_cast<size_t>(il)].data(), len1 * slot_ssz);
            if (len2 > 0u) {
                std::memcpy(ksp, s.ksc_bytes[static_cast<size_t>(il)].data() + len1 * slot_ssz, len2 * slot_ssz);
                std::memcpy(vsp, s.vsc_bytes[static_cast<size_t>(il)].data() + len1 * slot_ssz, len2 * slot_ssz);
            }
        }
    }
    pos_ = s.pos;
    out_tokens = s.tokens;
    token_history_ = s.tokens;
    suffix_cache_.begin_turn();
    if (enable_pld_) suffix_cache_.push_session_tokens(s.tokens.data(), s.tokens.size());
    pld_cursor_ = -1;
    return pos_;
}

void Gemma4Model::clear_ram_snapshots() {
    ram_snaps_.clear();
}

namespace {
struct Gemma4StateMeta {
    uint32_t magic;           // 0x47345354u ("G4ST")
    uint32_t ver;             // 2u (compact active-window logical SWA slabs, independent of kv_cap)
    uint32_t n_layers;        // total model layers
    uint32_t kv_bits;         // 8 or 16
    uint32_t sliding_window;  // SWA window size saved per SWA layer (last min(pos, sliding_window) tokens)
    uint32_t pos;             // sequence position == tokens.size()
};
constexpr uint32_t kGemma4StateMagic = 0x47345354u;
constexpr uint32_t kGemma4StateVer   = 2u;
} // namespace

bool Gemma4Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    return save_state_to_file(path, tokens, {});
}

bool Gemma4Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                     const std::vector<uint64_t>& image_hashes) {
    if (path.empty() || pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
    try {
        const size_t pos_u = static_cast<size_t>(pos_);
        const size_t swa_win_u = static_cast<size_t>(sliding_window_);
        size_t total_state_bytes = sizeof(Gemma4StateMeta);
        for (int il = 0; il < n_layers_; ++il) {
            const auto& lw = layers_[static_cast<size_t>(il)];
            if (!lw.has_kv) continue;
            const size_t n_slots = lw.is_swa ? std::min<size_t>(swa_win_u, pos_u) : pos_u;
            const size_t elems = n_slots * static_cast<size_t>(lw.n_head_kv) * static_cast<size_t>(lw.head_dim);
            const size_t bsz = (kv_bits_ == 16) ? (elems * 2u) : elems;
            total_state_bytes += 2u * bsz;
            if (kv_bits_ == 8) {
                const size_t ssz = (elems / 32u) * 2u;
                total_state_bytes += 2u * ssz;
            }
        }

        id stage = ctx_.alloc_shared_uninit(total_state_bytes);
        uint8_t* stage_ptr = static_cast<uint8_t*>([(id<MTLBuffer>)stage contents]);
        Gemma4StateMeta smeta{};
        smeta.magic          = kGemma4StateMagic;
        smeta.ver            = kGemma4StateVer;
        smeta.n_layers       = static_cast<uint32_t>(n_layers_);
        smeta.kv_bits        = static_cast<uint32_t>(kv_bits_);
        smeta.sliding_window = static_cast<uint32_t>(sliding_window_);
        smeta.pos            = static_cast<uint32_t>(pos_);
        std::memcpy(stage_ptr, &smeta, sizeof(smeta));

        // Copy only active KV windows (last min(pos, sliding_window) for SWA in chronological order,
        // full [0..pos-1] for Full layers) into staging buffer in a single GPU blit command buffer.
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t cur = sizeof(Gemma4StateMeta);
            auto blit_ring_to_stage = [&](id src_buf, size_t r0, size_t len1, size_t len2, size_t slot_sz) {
                if (len1 > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)src_buf sourceOffset:static_cast<NSUInteger>(r0 * slot_sz)
                                toBuffer:(id<MTLBuffer>)stage destinationOffset:static_cast<NSUInteger>(cur)
                                    size:static_cast<NSUInteger>(len1 * slot_sz)];
                    cur += len1 * slot_sz;
                }
                if (len2 > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)src_buf sourceOffset:0
                                toBuffer:(id<MTLBuffer>)stage destinationOffset:static_cast<NSUInteger>(cur)
                                    size:static_cast<NSUInteger>(len2 * slot_sz)];
                    cur += len2 * slot_sz;
                }
            };
            for (int il = 0; il < n_layers_; ++il) {
                const auto& lw = layers_[static_cast<size_t>(il)];
                if (!lw.has_kv) continue;
                const auto& kv = kv_[static_cast<size_t>(il)];
                const size_t n_slots = lw.is_swa ? std::min<size_t>(swa_win_u, pos_u) : pos_u;
                const size_t t_start = pos_u - n_slots;
                const size_t r0 = lw.is_swa ? (t_start % kv.kv_cap) : 0u;
                const size_t len1 = lw.is_swa ? std::min<size_t>(n_slots, kv.kv_cap - r0) : n_slots;
                const size_t len2 = n_slots - len1;
                const size_t slot_elems = static_cast<size_t>(lw.n_head_kv) * static_cast<size_t>(lw.head_dim);
                const size_t slot_bsz = (kv_bits_ == 16) ? (slot_elems * 2u) : slot_elems;
                blit_ring_to_stage(kv.k, r0, len1, len2, slot_bsz);
                blit_ring_to_stage(kv.v, r0, len1, len2, slot_bsz);
                if (kv_bits_ == 8) {
                    const size_t slot_ssz = (slot_elems / 32u) * 2u;
                    blit_ring_to_stage(kv.ksc, r0, len1, len2, slot_ssz);
                    blit_ring_to_stage(kv.vsc, r0, len1, len2, slot_ssz);
                }
            }
            [blit endEncoding];
            ctx_.commit_and_wait(cb, "g4_disk_save");
        }

        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash  = compute_model_hash(info_);
        hdr.pos         = static_cast<uint32_t>(tokens.size());
        hdr.reserved    = MICACHE_FLAG_ALIGNED16;
        hdr.state_bytes = static_cast<uint64_t>(total_state_bytes);

        const MultimodalCacheMeta mmeta{0, static_cast<uint32_t>(image_hashes.size())};
        const size_t tok_bytes = tokens.size() * sizeof(int);
        const size_t img_bytes = image_hashes.size() * sizeof(uint64_t);

        MicacheV3Ext v3{};
        v3.df_ring_valid_from = 0u;
        v3.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;
        v3.payload_hash = compute_micache_v3_hash(
            hdr, v3,
            tokens.data(), tok_bytes,
            mmeta, image_hashes.empty() ? nullptr : image_hashes.data(), img_bytes,
            stage_ptr, total_state_bytes);

        const std::string tmp = path + ".tmp";
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        auto wr = [&](const void* p, size_t n) {
            if (n > 0u) os.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
        };
        wr(&hdr, sizeof(hdr));
        wr(tokens.data(), tok_bytes);
        wr(&mmeta, sizeof(mmeta));
        if (!image_hashes.empty()) wr(image_hashes.data(), img_bytes);
        wr(&v3, sizeof(v3));
        const uint64_t cursor = sizeof(hdr) + tok_bytes + sizeof(mmeta) + img_bytes + sizeof(v3);
        const uint64_t aligned = micache_align16(cursor);
        if (aligned > cursor) {
            const uint8_t z[16] = {};
            wr(z, static_cast<size_t>(aligned - cursor));
        }
        wr(stage_ptr, total_state_bytes);
        os.flush();
        if (!os.good()) {
            os.close();
            std::remove(tmp.c_str());
            return false;
        }
        os.close();
        return std::rename(tmp.c_str(), path.c_str()) == 0;
    } catch (...) {
        return false;
    }
}

bool Gemma4Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
    std::vector<uint64_t> imgs;
    if (!load_state_from_file(path, out_tokens, imgs)) return false;
    return imgs.empty();
}

bool Gemma4Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                                       std::vector<uint64_t>& out_image_hashes) {
    out_image_hashes.clear();
    if (path.empty()) return false;
    try {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        is.seekg(0, std::ios::end);
        const std::streamoff end_off = is.tellg();
        if (end_off < static_cast<std::streamoff>(sizeof(PrefixCacheHeader))) return false;
        const uint64_t fsz = static_cast<uint64_t>(end_off);
        is.seekg(0, std::ios::beg);

        auto rd = [&](void* p, size_t n) -> bool {
            if (n == 0u) return true;
            is.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n));
            return is.gcount() == static_cast<std::streamsize>(n);
        };

        PrefixCacheHeader hdr{};
        if (!rd(&hdr, sizeof(hdr)) || !is_micache_v3(hdr)) return false;
        if (hdr.model_hash != compute_model_hash(info_)) return false;
        if (hdr.pos == 0u || hdr.pos > static_cast<uint32_t>(max_seq_len_)) return false;

        const uint64_t tok_bytes = static_cast<uint64_t>(hdr.pos) * sizeof(int);
        uint64_t cursor = sizeof(hdr) + tok_bytes + sizeof(MultimodalCacheMeta);
        if (cursor > fsz) return false;

        std::vector<int> toks(hdr.pos);
        if (!rd(toks.data(), static_cast<size_t>(tok_bytes))) return false;
        MultimodalCacheMeta mmeta{};
        if (!rd(&mmeta, sizeof(mmeta)) || mmeta.num_images > 1024u) return false;

        const uint64_t img_bytes = static_cast<uint64_t>(mmeta.num_images) * sizeof(uint64_t);
        cursor += img_bytes + sizeof(MicacheV3Ext);
        if (cursor > fsz) return false;
        std::vector<uint64_t> imgs(mmeta.num_images);
        if (img_bytes > 0u && !rd(imgs.data(), static_cast<size_t>(img_bytes))) return false;

        MicacheV3Ext v3{};
        if (!rd(&v3, sizeof(v3)) || (v3.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) return false;

        const uint64_t state_off = micache_align16(cursor);
        if (state_off > fsz || hdr.state_bytes != fsz - state_off) return false;
        if (hdr.state_bytes < sizeof(Gemma4StateMeta)) return false;
        is.seekg(static_cast<std::streamoff>(state_off), std::ios::beg);

        id stage = ctx_.alloc_shared_uninit(static_cast<size_t>(hdr.state_bytes));
        uint8_t* stage_ptr = static_cast<uint8_t*>([(id<MTLBuffer>)stage contents]);
        if (!rd(stage_ptr, static_cast<size_t>(hdr.state_bytes))) return false;

        const uint64_t got_hash = compute_micache_v3_hash(
            hdr, v3,
            toks.data(), static_cast<size_t>(tok_bytes),
            mmeta, imgs.empty() ? nullptr : imgs.data(), static_cast<size_t>(img_bytes),
            stage_ptr, static_cast<size_t>(hdr.state_bytes));
        if (got_hash != v3.payload_hash) {
            std::fprintf(stderr, "[gemma4] Warning: corrupt MICACHE3 checksum in %s; ignoring\n", path.c_str());
            return false;
        }

        Gemma4StateMeta smeta{};
        std::memcpy(&smeta, stage_ptr, sizeof(smeta));
        if (smeta.magic != kGemma4StateMagic || smeta.ver != kGemma4StateVer ||
            smeta.n_layers != static_cast<uint32_t>(n_layers_) ||
            smeta.kv_bits != static_cast<uint32_t>(kv_bits_) ||
            smeta.sliding_window != static_cast<uint32_t>(sliding_window_) ||
            smeta.pos != hdr.pos) {
            return false;
        }

        // Validate exact slab sizes and live KV capacity before mutating live KV
        const size_t pos_u = static_cast<size_t>(smeta.pos);
        const size_t swa_win_u = static_cast<size_t>(smeta.sliding_window);
        size_t expected_bytes = sizeof(Gemma4StateMeta);
        for (int il = 0; il < n_layers_; ++il) {
            const auto& lw = layers_[static_cast<size_t>(il)];
            if (!lw.has_kv) continue;
            const auto& kv = kv_[static_cast<size_t>(il)];
            const size_t n_slots = lw.is_swa ? std::min<size_t>(swa_win_u, pos_u) : pos_u;
            if (n_slots > kv.kv_cap) return false;
            const size_t elems = n_slots * static_cast<size_t>(lw.n_head_kv) * static_cast<size_t>(lw.head_dim);
            const size_t bsz = (kv_bits_ == 16) ? (elems * 2u) : elems;
            expected_bytes += 2u * bsz;
            if (kv_bits_ == 8) {
                const size_t ssz = (elems / 32u) * 2u;
                expected_bytes += 2u * ssz;
            }
        }
        if (expected_bytes != static_cast<size_t>(hdr.state_bytes)) return false;

        // Restore all active KV slabs into destination ring/linear slots in a single GPU blit CB
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t cur = sizeof(Gemma4StateMeta);
            auto blit_stage_to_ring = [&](id dst_buf, size_t r0, size_t len1, size_t len2, size_t slot_sz) {
                if (len1 > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)stage sourceOffset:static_cast<NSUInteger>(cur)
                                toBuffer:(id<MTLBuffer>)dst_buf destinationOffset:static_cast<NSUInteger>(r0 * slot_sz)
                                    size:static_cast<NSUInteger>(len1 * slot_sz)];
                    cur += len1 * slot_sz;
                }
                if (len2 > 0u) {
                    [blit copyFromBuffer:(id<MTLBuffer>)stage sourceOffset:static_cast<NSUInteger>(cur)
                                toBuffer:(id<MTLBuffer>)dst_buf destinationOffset:0
                                    size:static_cast<NSUInteger>(len2 * slot_sz)];
                    cur += len2 * slot_sz;
                }
            };
            for (int il = 0; il < n_layers_; ++il) {
                const auto& lw = layers_[static_cast<size_t>(il)];
                if (!lw.has_kv) continue;
                const auto& kv = kv_[static_cast<size_t>(il)];
                const size_t n_slots = lw.is_swa ? std::min<size_t>(swa_win_u, pos_u) : pos_u;
                const size_t t_start = pos_u - n_slots;
                const size_t r0 = lw.is_swa ? (t_start % kv.kv_cap) : 0u;
                const size_t len1 = lw.is_swa ? std::min<size_t>(n_slots, kv.kv_cap - r0) : n_slots;
                const size_t len2 = n_slots - len1;
                const size_t slot_elems = static_cast<size_t>(lw.n_head_kv) * static_cast<size_t>(lw.head_dim);
                const size_t slot_bsz = (kv_bits_ == 16) ? (slot_elems * 2u) : slot_elems;
                blit_stage_to_ring(kv.k, r0, len1, len2, slot_bsz);
                blit_stage_to_ring(kv.v, r0, len1, len2, slot_bsz);
                if (kv_bits_ == 8) {
                    const size_t slot_ssz = (slot_elems / 32u) * 2u;
                    blit_stage_to_ring(kv.ksc, r0, len1, len2, slot_ssz);
                    blit_stage_to_ring(kv.vsc, r0, len1, len2, slot_ssz);
                }
            }
            [blit endEncoding];
            ctx_.commit_and_wait(cb, "g4_disk_load");
        }

        pos_ = static_cast<int>(hdr.pos);
        out_tokens = std::move(toks);
        out_image_hashes = std::move(imgs);
        token_history_ = out_tokens;
        suffix_cache_.begin_turn();
        if (enable_pld_) suffix_cache_.push_session_tokens(out_tokens.data(), out_tokens.size());
        pld_cursor_ = -1;
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace mi
