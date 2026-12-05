#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen35_universal.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mi {

namespace {

constexpr uint64_t kPage16K = 16384ull;
constexpr uint32_t kG4PlanUints = 11272u; // matches G4_P_* in shaders/gemma4.metal

struct Q35RmsArgs {
    uint32_t n_embd, n_tok;
    float eps, scale;
    uint32_t use_w, has_out_scale, has_next_norm, topk;
};

struct Q35QkvArgs {
    uint32_t pos0, n_tok, n_head, n_head_kv, head_dim, n_rot, kv_cap, is_swa;
    uint32_t write_kv, has_v, kv_bits;
    float eps;
    uint32_t q_layout_pf, q_stride_pf, pad0, pad1;
};

struct Q35AttnArgs {
    uint32_t pos0, n_tok, n_head, n_head_kv, head_dim, kv_cap, is_swa, sliding_window;
    uint32_t kv_bits, n_parts, part_size, q_stride_pf;
};

struct Q35GdnArgs {
    uint32_t h_k, h_v, channels, commit;
    float eps;
    uint32_t n_tok;
};

struct Q35MoeArgs {
    uint64_t gate_off, up_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff_exp, n_tok, topk, n_expert;
    uint32_t gx_gu, gx_dn, has_down_scale, separate_up, tile_m;
};

struct Q35LogitArgs {
    uint32_t vocab_size, n_tok, n_parts;
    float softcap;
};

struct Q35uStateHeader {
    char     magic[8]; // "Q35U01\0\0"
    uint32_t n_layers;
    uint32_t n_gdn;
    uint32_t n_fa;
    uint32_t n_embd;
    uint32_t ssm_k_heads;
    uint32_t ssm_v_heads;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t kv_bits;
    uint32_t gdn_bf16;
    uint32_t pos;
    uint32_t reserved;
};

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float f16_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
}

} // namespace

UniversalQwen35Model::UniversalQwen35Model(MetalContext& ctx,
                                           const std::string& model_spec,
                                           int max_seq_len,
                                           bool enable_pld,
                                           int kv_bits,
                                           const std::string& mtp_dir,
                                           int mtp_depth)
    : ctx_(ctx),
      lin_(ctx),
      max_seq_len_(std::max(1024, max_seq_len)),
      kv_bits_((kv_bits == 8) ? 8 : 16),
      enable_pld_(enable_pld),
      ssd_arena_(ctx),
      mtp_depth_(std::clamp((mtp_depth > 0) ? mtp_depth : 3, 1, MAX_WIN - 1)) {
    const double t0 = now_ms();
    if (const char* g32 = std::getenv("RAWMETAL_Q35_GDN_FP32"); g32 && std::atoi(g32) != 0) {
        gdn_bf16_ = false;
    }

    const bool allow_m4 = !(std::getenv("RAWMETAL_DISABLE_METAL4") &&
                            std::atoi(std::getenv("RAWMETAL_DISABLE_METAL4")) != 0);
    lin_.init(allow_m4);

    const bool want_mtp = (mtp_dir != "off" && mtp_dir != "none");
    size_t total_mapped = 0;
    std::string display_name;
    std::vector<int> eos_ids;
    const bool is_gguf = is_gguf_model_spec(model_spec);
    if (is_gguf) {
        load_gguf(model_spec, total_mapped, display_name, eos_ids, want_mtp);
    } else {
        load_safetensors(model_spec, total_mapped, display_name, eos_ids, want_mtp);
        vision_ = QwenVisionTower::create_lazy(ctx_, model_spec);
    }

    build_rope_table();
    alloc_runtime_buffers();
    reset();

    info_.arch = is_moe_ ? "qwen3_5_moe" : "qwen3_5";
    info_.model_dir = model_spec;
    info_.vocab_size = vocab_size_;
    info_.hidden_size = n_embd_;
    info_.num_layers = n_layers_;
    info_.num_visits = n_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.eos_token_ids = eos_ids.empty() ? std::vector<int>{248046, 248044} : eos_ids;
    info_.mapped_weight_bytes = total_mapped;

    const size_t gdn_st = static_cast<size_t>(n_gdn_) * 128u * static_cast<size_t>(ssm_v_heads_) * 128u *
                          (gdn_bf16_ ? 2u : 4u);
    const size_t kv_elem = (kv_bits_ == 16) ? 2u : 1u;
    const size_t fa_kv = static_cast<size_t>(n_fa_) * 2u * static_cast<size_t>(max_seq_len_) *
                         static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_) * kv_elem;
    info_.kv_cache_bytes = gdn_st + fa_kv;
    info_.load_time_ms = now_ms() - t0;

    std::string fmt_desc = "Universal";
    if (!layers_.empty()) {
        const LinearWeight& attn_w = layers_[0].is_linear ? layers_[0].in_proj_qkv : layers_[0].q_proj;
        const std::string attn_l = linear_format_label(attn_w);
        if (is_moe_ && layers_[0].exp_gate.valid() && layers_[0].exp_down.valid()) {
            const std::string gu = linear_format_label(layers_[0].exp_gate);
            const std::string dn = linear_format_label(layers_[0].exp_down);
            fmt_desc = attn_l;
            if (gu != attn_l || dn != gu) {
                fmt_desc += "/GU=" + gu + "/DN=" + dn;
            }
        } else if (layers_[0].ffn_gate.valid()) {
            const std::string ffn_l = linear_format_label(layers_[0].ffn_gate);
            fmt_desc = (ffn_l == attn_l) ? ffn_l : (ffn_l + "/" + attn_l);
        } else {
            fmt_desc = attn_l;
        }
    }
    info_.quant_desc = std::string(is_moe_ ? "Qwen3.5-MoE" : "Qwen3.5-Dense") +
                       " (" + fmt_desc + ", KV=" + (kv_bits_ == 16 ? "FP16" : "Q8_0") +
                       (lin_.has_metal4() ? (ctx_.is_apple10_m5() ? ", NAX-PF" : ", MPP-PF") : ", MMA-PF") +
                       (use_ssd_moe_ ? ", SSD-MoE" : "") +
                       (mtp_.loaded ? ", MTP" : "") +
                       (enable_pld_ ? ", PLD" : "") +
                       ((vision_ && vision_->ready()) ? ", Vision" : "") + ")";

    std::fprintf(stderr,
                 "[qwen35-univ] Loaded %s (%dL: %d GDN + %d Full@%d, H=%d%s) | %s | weights=%.2f GiB | kv=%.2f GiB | load=%.1f ms\n",
                 display_name.c_str(), n_layers_, n_gdn_, n_fa_, head_dim_, n_embd_,
                 is_moe_ ? (", " + std::to_string(n_expert_) + "E top-" + std::to_string(topk_) + " x " + std::to_string(n_ff_exp_)).c_str()
                         : (", FF=" + std::to_string(n_ff_)).c_str(),
                 info_.quant_desc.c_str(),
                 static_cast<double>(total_mapped) / double(1ull << 30),
                 static_cast<double>(info_.kv_cache_bytes) / double(1ull << 30),
                 info_.load_time_ms);
}

UniversalQwen35Model::~UniversalQwen35Model() {
    clear_ram_snapshots();
    for (auto& sm : gguf_shards_) {
        sm.buf = nil;
        if (sm.addr && sm.addr != MAP_FAILED) {
            ::munmap(sm.addr, sm.mapped_len);
            sm.addr = nullptr;
        }
        if (sm.fd >= 0) {
            ::close(sm.fd);
            sm.fd = -1;
        }
    }
}

void UniversalQwen35Model::load_safetensors(const std::string& dir, size_t& total_mapped_bytes,
                                            std::string& display_name, std::vector<int>& eos_ids,
                                            bool want_mtp) {
    namespace fs = std::filesystem;
    Json cfg = parse_json(read_file_to_string(dir + "/config.json"));
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    if (cfg.contains("image_token_id")) image_token_id_ = static_cast<int>(cfg["image_token_id"].as_int(248056));

    display_name        = fs::path(dir).filename().string();
    n_embd_             = static_cast<int>(tc["hidden_size"].as_int(1024));
    n_ff_               = static_cast<int>(tc["intermediate_size"].as_int(3584));
    n_layers_           = static_cast<int>(tc["num_hidden_layers"].as_int(24));
    vocab_size_         = static_cast<int>(tc["vocab_size"].as_int(248320));
    full_attn_interval_ = static_cast<int>(tc["full_attention_interval"].as_int(4));
    n_head_             = static_cast<int>(tc["num_attention_heads"].as_int(8));
    n_head_kv_          = static_cast<int>(tc["num_key_value_heads"].as_int(2));
    head_dim_           = static_cast<int>(tc["head_dim"].as_int(256));
    rms_eps_            = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    ssm_k_heads_        = static_cast<int>(tc["linear_num_key_heads"].as_int(16));
    ssm_v_heads_        = static_cast<int>(tc["linear_num_value_heads"].as_int(16));
    ssm_head_dim_       = static_cast<int>(tc["linear_key_head_dim"].as_int(128));
    if (ssm_head_dim_ != 128) {
        throw std::runtime_error("UniversalQwen35Model: unsupported linear_key_head_dim=" + std::to_string(ssm_head_dim_));
    }

    const std::string mtype = cfg.contains("model_type") ? cfg["model_type"].as_string() : "";
    const int n_exp_cfg = tc.contains("num_experts") ? static_cast<int>(tc["num_experts"].as_int(0)) : 0;
    is_moe_ = (n_exp_cfg > 0 || mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text");
    if (is_moe_) {
        n_expert_ = (n_exp_cfg > 0) ? n_exp_cfg : 256;
        topk_     = static_cast<int>(tc["num_experts_per_tok"].as_int(8));
        n_ff_exp_ = static_cast<int>(tc.contains("moe_intermediate_size") ? tc["moe_intermediate_size"].as_int(512) : n_ff_);
        n_ff_sh_  = static_cast<int>(tc.contains("shared_expert_intermediate_size") ? tc["shared_expert_intermediate_size"].as_int(n_ff_exp_) : n_ff_exp_);
        if (n_ff_ <= 0) n_ff_ = n_ff_sh_;
    }

    rope_theta_ = 10000000.0;
    double partial_rot = tc.contains("partial_rotary_factor") ? tc["partial_rotary_factor"].as_double(0.25) : 0.25;
    if (tc.contains("rope_theta")) rope_theta_ = tc["rope_theta"].as_double(10000000.0);
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const Json& rp = tc["rope_parameters"];
        if (rp.contains("rope_theta"))            rope_theta_ = rp["rope_theta"].as_double(rope_theta_);
        if (rp.contains("partial_rotary_factor")) partial_rot = rp["partial_rotary_factor"].as_double(partial_rot);
    }
    rope_dim_ = static_cast<int>(std::llround(static_cast<double>(head_dim_) * partial_rot));
    if (rope_dim_ <= 0 || rope_dim_ > head_dim_) rope_dim_ = 64;

    eos_ids.clear();
    auto push_eos = [&](const Json& ej) {
        if (ej.is_int()) {
            int id = static_cast<int>(ej.as_int());
            if (std::find(eos_ids.begin(), eos_ids.end(), id) == eos_ids.end()) eos_ids.push_back(id);
        } else if (ej.is_array()) {
            for (const auto& x : ej.as_array()) {
                int id = static_cast<int>(x.as_int());
                if (std::find(eos_ids.begin(), eos_ids.end(), id) == eos_ids.end()) eos_ids.push_back(id);
            }
        }
    };
    if (cfg.contains("eos_token_id")) push_eos(cfg["eos_token_id"]);
    if (tc.contains("eos_token_id"))  push_eos(tc["eos_token_id"]);

    uint32_t default_group = 64u;
    const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                     : (cfg.contains("quantization_config") ? &cfg["quantization_config"] : nullptr);
    if (qcfg && qcfg->is_object() && qcfg->contains("group_size")) {
        default_group = static_cast<uint32_t>((*qcfg)["group_size"].as_int(64));
    }

    // Header-only inspect (0 bytes mapped!) for SSD MoE Streaming + bundled MTP detection
    std::unordered_map<std::string, SafetensorsLoc> st_locs;
    uint64_t st_exp_bytes = 0, st_res_bytes = 0, ssd_budget = 0;
    bool has_bundled_mtp = false;
    {
        st_locs = inspect_safetensors_dir(dir);
        for (const auto& kv : st_locs) {
            if (kv.first == "mtp.fc.weight") has_bundled_mtp = true;
            if (is_moe_ && kv.first.find(".layers.") != std::string::npos &&
                kv.first.find(".switch_mlp.") != std::string::npos) {
                st_exp_bytes += kv.second.nbytes;
            } else if (kv.first.rfind("vision_tower.", 0) != 0 && kv.first.rfind("model.visual.", 0) != 0 &&
                       kv.first.rfind("visual.", 0) != 0 && kv.first.rfind("multi_modal_projector.", 0) != 0) {
                st_res_bytes += kv.second.nbytes;
            }
        }
        if (is_moe_ && st_exp_bytes > 0) {
            use_ssd_moe_ = SsdMoeArena::should_enable_streaming(ctx_, st_exp_bytes, st_res_bytes, ssd_budget);
        }
    }

    // Zero-copy mmap all language-model safetensors shards (skip vision, optional skipped MTP & streamed switch_mlp!)
    std::vector<std::string> skip_pfx = {"vision_tower.", "model.visual.", "visual.", "multi_modal_projector."};
    if (!(want_mtp && has_bundled_mtp)) skip_pfx.push_back("mtp.");
    if (use_ssd_moe_) skip_pfx.push_back("*switch_mlp.");
    st_store_.load_dir(ctx_.device(), dir, skip_pfx,
                       /*prefetch_now=*/false, /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);
    total_mapped_bytes = st_store_.total_mapped_bytes();

    const std::string pfx = st_store_.has("language_model.model.norm.weight")
        ? "language_model.model."
        : (st_store_.has("model.language_model.norm.weight") ? "model.language_model." : "model.");
    const std::string head_base = st_store_.has("language_model.lm_head.weight")
        ? "language_model.lm_head"
        : (st_store_.has("lm_head.weight") ? "lm_head" : "");

    // Detect raw HuggingFace unsanitized checkpoint vs MLX-LM sanitized checkpoint:
    //   - Raw HF PyTorch checkpoints have conv1d.weight shape [C, 1, 4] and zero-centered norms (needs +1.0f!)
    //   - MLX-LM checkpoints have conv1d.weight shape [C, 4, 1] and +1.0f already baked into norm weights!
    bool hf_unsanitized = false;
    for (int l = 0; l < n_layers_; ++l) {
        TensorView cv = st_store_.get_optional(pfx + "layers." + std::to_string(l) + ".linear_attn.conv1d.weight");
        if (cv.valid()) {
            hf_unsanitized = (cv.shape.size() == 3 && cv.shape[1] == 1 && cv.shape[2] == 4);
            break;
        }
    }

    struct PendingF32 {
        NormRef* dst;
        TensorView tv;
        uint64_t f32_off;
        bool add_one;
        bool neg_exp;
    };
    std::vector<PendingF32> pending_f32;
    uint64_t f32_total = 0;

    auto defer_f32 = [&](NormRef& dst, const std::string& name, bool required, bool add_one = false, bool neg_exp = false) {
        TensorView tv = st_store_.get_optional(name);
        if (!tv.valid()) {
            if (required) throw std::runtime_error("UniversalQwen35: missing required tensor '" + name + "'");
            return;
        }
        const uint64_t n = static_cast<uint64_t>(std::max<int64_t>(1, tv.numel()));
        dst.count  = static_cast<uint32_t>(n);
        dst.offset = f32_total;
        pending_f32.push_back({&dst, tv, f32_total, add_one, neg_exp});
        f32_total = align_up(f32_total + n * 4ull, 64ull);
    };

    tok_embd_ = bind_safetensors_linear(st_store_, pfx + "embed_tokens", qcfg, default_group, true);
    if (tok_embd_.rows > 0u) vocab_size_ = static_cast<int>(tok_embd_.rows);
    lm_head_ = head_base.empty()
        ? tok_embd_
        : bind_safetensors_linear(st_store_, head_base, qcfg, default_group, false);
    if (!lm_head_.valid()) lm_head_ = tok_embd_;
    defer_f32(output_norm_, pfx + "norm.weight", true, /*add_one=*/hf_unsanitized);

    layers_.assign(static_cast<size_t>(n_layers_), LayerWeights{});
    moe_ssd_idx_.assign(static_cast<size_t>(n_layers_), -1);
    std::vector<SsdLayerSpec> ssd_specs;
    auto build_st_ssd_slice = [&](const std::string& base) -> SsdTensorSlice {
        auto it_w = st_locs.find(base + ".weight");
        if (it_w == st_locs.end() || it_w->second.shape.size() != 3u) return SsdTensorSlice{};
        const auto& lw_loc = it_w->second;
        const uint32_t R = static_cast<uint32_t>(lw_loc.shape[1]);
        SsdTensorSlice sl{};
        sl.fd = ssd_arena_.open_shard(lw_loc.shard_path);
        sl.base_offset = lw_loc.file_offset;
        sl.rows = R;
        auto it_s = st_locs.find(base + ".scales");
        auto it_b = st_locs.find(base + ".biases");
        if (it_s != st_locs.end() && it_b != st_locs.end()) {
            const uint32_t w_u32 = static_cast<uint32_t>(lw_loc.shape[2]);
            const uint32_t ng    = static_cast<uint32_t>(it_s->second.shape[2]);
            uint32_t grp = default_group;
            uint32_t bits = (qcfg && qcfg->is_object() && qcfg->contains("bits"))
                                ? static_cast<uint32_t>((*qcfg)["bits"].as_int(4)) : 4u;
            if (const Json* sub = find_mlx_quant_override(qcfg, base)) {
                if (sub->contains("group_size")) grp  = static_cast<uint32_t>((*sub)["group_size"].as_int(grp));
                if (sub->contains("bits"))       bits = static_cast<uint32_t>((*sub)["bits"].as_int(bits));
            }
            const uint32_t cols = ng * grp;
            if (cols > 0 && ((w_u32 * 32u) % cols) == 0u) bits = (w_u32 * 32u) / cols;
            sl.cols = cols;
            sl.row_bytes = w_u32 * 4u;
            sl.exp_stride = static_cast<uint64_t>(R) * sl.row_bytes;
            sl.type = linear_mlx_type_from_bits(bits);
            sl.mlx_bits = bits;
            sl.mlx_group = grp;
            sl.mlx_sb_f16 = (it_s->second.dtype == DType::F16) ? 1u : 0u;
            sl.scales_fd = ssd_arena_.open_shard(it_s->second.shard_path);
            sl.scales_base = it_s->second.file_offset;
            sl.biases_fd = ssd_arena_.open_shard(it_b->second.shard_path);
            sl.biases_base = it_b->second.file_offset;
            sl.sb_row_bytes = ng * 2u;
            sl.sb_exp_stride = static_cast<uint64_t>(R) * sl.sb_row_bytes;
        } else {
            const uint32_t cols = static_cast<uint32_t>(lw_loc.shape[2]);
            sl.cols = cols;
            sl.type = (lw_loc.dtype == DType::F32) ? static_cast<uint32_t>(GgmlType::F32)
                    : (lw_loc.dtype == DType::F16) ? static_cast<uint32_t>(GgmlType::F16)
                                                   : static_cast<uint32_t>(GgmlType::BF16);
            sl.row_bytes = static_cast<uint32_t>(ggml_row_bytes(sl.type, cols));
            sl.exp_stride = static_cast<uint64_t>(R) * sl.row_bytes;
        }
        return sl;
    };
    gdn_grouped_v_ = true;
    n_gdn_ = 0;
    n_fa_  = 0;

    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const std::string lp = pfx + "layers." + std::to_string(l) + ".";

        bool is_lin = ((l + 1) % full_attn_interval_) != 0;
        if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
            static_cast<size_t>(l) < tc["layer_types"].as_array().size()) {
            is_lin = (tc["layer_types"].as_array()[static_cast<size_t>(l)].as_string() == "linear_attention");
        } else if (st_store_.has(lp + "self_attn.q_proj.weight")) {
            is_lin = false;
        } else if (st_store_.has(lp + "linear_attn.in_proj_qkv.weight")) {
            is_lin = true;
        }
        lw.is_linear = is_lin;
        lw.sub_idx   = is_lin ? n_gdn_++ : n_fa_++;

        defer_f32(lw.input_norm,     lp + "input_layernorm.weight",          true, /*add_one=*/hf_unsanitized);
        defer_f32(lw.post_attn_norm, lp + "post_attention_layernorm.weight", true, /*add_one=*/hf_unsanitized);

        if (is_lin) {
            lw.in_proj_qkv = bind_safetensors_linear(st_store_, lp + "linear_attn.in_proj_qkv", qcfg, default_group, true);
            lw.in_proj_z   = bind_safetensors_linear(st_store_, lp + "linear_attn.in_proj_z",   qcfg, default_group, true);
            lw.in_proj_a   = bind_safetensors_linear(st_store_, lp + "linear_attn.in_proj_a",   qcfg, default_group, true);
            lw.in_proj_b   = bind_safetensors_linear(st_store_, lp + "linear_attn.in_proj_b",   qcfg, default_group, true);
            lw.out_proj    = bind_safetensors_linear(st_store_, lp + "linear_attn.out_proj",    qcfg, default_group, true);
            defer_f32(lw.conv1d_w, lp + "linear_attn.conv1d.weight", true, false, false);
            defer_f32(lw.dt_bias,  lp + "linear_attn.dt_bias",       true, false, false);
            defer_f32(lw.ssm_a,    lp + "linear_attn.A_log",         true, false, /*neg_exp=*/true);
            defer_f32(lw.gdn_norm, lp + "linear_attn.norm.weight",   true, /*add_one=*/false);
        } else {
            lw.q_proj = bind_safetensors_linear(st_store_, lp + "self_attn.q_proj", qcfg, default_group, true);
            lw.k_proj = bind_safetensors_linear(st_store_, lp + "self_attn.k_proj", qcfg, default_group, true);
            lw.v_proj = bind_safetensors_linear(st_store_, lp + "self_attn.v_proj", qcfg, default_group, true);
            lw.o_proj = bind_safetensors_linear(st_store_, lp + "self_attn.o_proj", qcfg, default_group, true);
            defer_f32(lw.q_norm, lp + "self_attn.q_norm.weight", true, /*add_one=*/hf_unsanitized);
            defer_f32(lw.k_norm, lp + "self_attn.k_norm.weight", true, /*add_one=*/hf_unsanitized);
        }

        if (is_moe_ && st_store_.has(lp + "mlp.gate.weight")) {
            lw.is_moe = true;
            lw.router_w = bind_safetensors_linear(st_store_, lp + "mlp.gate", qcfg, default_group, true);
            if (st_store_.has(lp + "mlp.shared_expert.gate_proj.weight")) {
                lw.has_shexp = true;
                lw.sh_gate = bind_safetensors_linear(st_store_, lp + "mlp.shared_expert.gate_proj", qcfg, default_group, true);
                lw.sh_up   = bind_safetensors_linear(st_store_, lp + "mlp.shared_expert.up_proj",   qcfg, default_group, true);
                lw.sh_down = bind_safetensors_linear(st_store_, lp + "mlp.shared_expert.down_proj", qcfg, default_group, true);
                if (st_store_.has(lp + "mlp.shared_expert_gate.weight")) {
                    lw.has_sh_gate_inp = true;
                    lw.sh_gate_inp = bind_safetensors_linear(st_store_, lp + "mlp.shared_expert_gate", qcfg, default_group, true);
                }
            }
            if (use_ssd_moe_ && st_locs.count(lp + "mlp.switch_mlp.gate_proj.weight") > 0) {
                lw.separate_up_exps = true;
                SsdLayerSpec sp{};
                sp.n_experts   = static_cast<uint32_t>(n_expert_);
                sp.separate_up = true;
                sp.gate        = build_st_ssd_slice(lp + "mlp.switch_mlp.gate_proj");
                sp.up          = build_st_ssd_slice(lp + "mlp.switch_mlp.up_proj");
                sp.down        = build_st_ssd_slice(lp + "mlp.switch_mlp.down_proj");
                // Record format metadata on lw.exp_* for quant_desc display
                lw.exp_gate.type = sp.gate.type; lw.exp_gate.mlx_bits = sp.gate.mlx_bits; lw.exp_gate.mlx_group = sp.gate.mlx_group;
                lw.exp_down.type = sp.down.type; lw.exp_down.mlx_bits = sp.down.mlx_bits; lw.exp_down.mlx_group = sp.down.mlx_group;
                moe_ssd_idx_[static_cast<size_t>(l)] = static_cast<int>(ssd_specs.size());
                ssd_specs.push_back(sp);
            } else if (st_store_.has(lp + "mlp.switch_mlp.gate_proj.weight")) {
                lw.separate_up_exps = true;
                lw.exp_gate = bind_safetensors_linear(st_store_, lp + "mlp.switch_mlp.gate_proj", qcfg, default_group, true);
                lw.exp_up   = bind_safetensors_linear(st_store_, lp + "mlp.switch_mlp.up_proj",   qcfg, default_group, true);
                lw.exp_down = bind_safetensors_linear(st_store_, lp + "mlp.switch_mlp.down_proj", qcfg, default_group, true);
            } else {
                lw.separate_up_exps = false;
                lw.exp_gate = bind_safetensors_linear(st_store_, lp + "mlp.experts.gate_up_proj", qcfg, default_group, true);
                lw.exp_down = bind_safetensors_linear(st_store_, lp + "mlp.experts.down_proj",    qcfg, default_group, true);
            }
        } else {
            lw.is_moe = false;
            lw.ffn_gate = bind_safetensors_linear(st_store_, lp + "mlp.gate_proj", qcfg, default_group, true);
            lw.ffn_up   = bind_safetensors_linear(st_store_, lp + "mlp.up_proj",   qcfg, default_group, true);
            lw.ffn_down = bind_safetensors_linear(st_store_, lp + "mlp.down_proj", qcfg, default_group, true);
            if (n_ff_ <= 0) n_ff_ = static_cast<int>(lw.ffn_gate.rows);
        }
    }

    // Optional bundled 1-layer MTP drafter (mtp.fc + mtp.layers.0.*)
    if (want_mtp && st_store_.has("mtp.fc.weight") && st_store_.has("mtp.layers.0.self_attn.q_proj.weight")) {
        mtp_.loaded = true;
        mtp_.fc = bind_safetensors_linear(st_store_, "mtp.fc", qcfg, default_group, true);
        defer_f32(mtp_.pre_fc_norm_emb, "mtp.pre_fc_norm_embedding.weight", true, /*add_one=*/hf_unsanitized);
        defer_f32(mtp_.pre_fc_norm_hid, "mtp.pre_fc_norm_hidden.weight",    true, /*add_one=*/hf_unsanitized);
        defer_f32(mtp_.norm,            "mtp.norm.weight",                  true, /*add_one=*/hf_unsanitized);
        const std::string mlp_p = "mtp.layers.0.";
        LayerWeights& ml = mtp_.layer;
        ml.is_linear = false;
        ml.sub_idx = n_fa_;
        defer_f32(ml.input_norm,     mlp_p + "input_layernorm.weight",          true, /*add_one=*/hf_unsanitized);
        defer_f32(ml.post_attn_norm, mlp_p + "post_attention_layernorm.weight", true, /*add_one=*/hf_unsanitized);
        ml.q_proj = bind_safetensors_linear(st_store_, mlp_p + "self_attn.q_proj", qcfg, default_group, true);
        ml.k_proj = bind_safetensors_linear(st_store_, mlp_p + "self_attn.k_proj", qcfg, default_group, true);
        ml.v_proj = bind_safetensors_linear(st_store_, mlp_p + "self_attn.v_proj", qcfg, default_group, true);
        ml.o_proj = bind_safetensors_linear(st_store_, mlp_p + "self_attn.o_proj", qcfg, default_group, true);
        defer_f32(ml.q_norm, mlp_p + "self_attn.q_norm.weight", true, /*add_one=*/hf_unsanitized);
        defer_f32(ml.k_norm, mlp_p + "self_attn.k_norm.weight", true, /*add_one=*/hf_unsanitized);
        if (is_moe_ && st_store_.has(mlp_p + "mlp.gate.weight")) {
            ml.is_moe = true;
            ml.router_w = bind_safetensors_linear(st_store_, mlp_p + "mlp.gate", qcfg, default_group, true);
            if (st_store_.has(mlp_p + "mlp.shared_expert.gate_proj.weight")) {
                ml.has_shexp = true;
                ml.sh_gate = bind_safetensors_linear(st_store_, mlp_p + "mlp.shared_expert.gate_proj", qcfg, default_group, true);
                ml.sh_up   = bind_safetensors_linear(st_store_, mlp_p + "mlp.shared_expert.up_proj",   qcfg, default_group, true);
                ml.sh_down = bind_safetensors_linear(st_store_, mlp_p + "mlp.shared_expert.down_proj", qcfg, default_group, true);
                if (st_store_.has(mlp_p + "mlp.shared_expert_gate.weight")) {
                    ml.has_sh_gate_inp = true;
                    ml.sh_gate_inp = bind_safetensors_linear(st_store_, mlp_p + "mlp.shared_expert_gate", qcfg, default_group, true);
                }
            }
            if (st_store_.has(mlp_p + "mlp.switch_mlp.gate_proj.weight")) {
                ml.separate_up_exps = true;
                ml.exp_gate = bind_safetensors_linear(st_store_, mlp_p + "mlp.switch_mlp.gate_proj", qcfg, default_group, true);
                ml.exp_up   = bind_safetensors_linear(st_store_, mlp_p + "mlp.switch_mlp.up_proj",   qcfg, default_group, true);
                ml.exp_down = bind_safetensors_linear(st_store_, mlp_p + "mlp.switch_mlp.down_proj", qcfg, default_group, true);
            } else {
                ml.separate_up_exps = false;
                ml.exp_gate = bind_safetensors_linear(st_store_, mlp_p + "mlp.experts.gate_up_proj", qcfg, default_group, true);
                ml.exp_down = bind_safetensors_linear(st_store_, mlp_p + "mlp.experts.down_proj",    qcfg, default_group, true);
            }
        } else {
            ml.is_moe = false;
            ml.ffn_gate = bind_safetensors_linear(st_store_, mlp_p + "mlp.gate_proj", qcfg, default_group, true);
            ml.ffn_up   = bind_safetensors_linear(st_store_, mlp_p + "mlp.up_proj",   qcfg, default_group, true);
            ml.ffn_down = bind_safetensors_linear(st_store_, mlp_p + "mlp.down_proj", qcfg, default_group, true);
        }
    }

    if (use_ssd_moe_ && !ssd_specs.empty()) {
        const uint32_t max_act = static_cast<uint32_t>(std::min(n_expert_, std::max(64, MAX_PF * topk_)));
        ssd_arena_.init(std::move(ssd_specs), ssd_budget, total_mapped_bytes, std::min<uint32_t>(max_act, static_cast<uint32_t>(n_expert_)));
        ssd_arena_.prewarm(std::min<uint32_t>(8u, static_cast<uint32_t>(n_expert_)));
    } else {
        use_ssd_moe_ = false;
    }

    // Materialize contiguous F32 norm/conv/dt_bias/ssm_a buffer
    if (f32_total > 0) {
        f32_norms_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(f32_total));
        uint8_t* base = static_cast<uint8_t*>([(id<MTLBuffer>)f32_norms_buf_ contents]);
        for (const auto& pn : pending_f32) {
            float* dst = reinterpret_cast<float*>(base + pn.f32_off);
            const size_t n = static_cast<size_t>(pn.tv.numel());
            if (pn.tv.dtype == DType::F32) {
                std::memcpy(dst, pn.tv.host_ptr, n * sizeof(float));
            } else if (pn.tv.dtype == DType::BF16) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(pn.tv.host_ptr);
                for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
            } else if (pn.tv.dtype == DType::F16) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(pn.tv.host_ptr);
                for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(src[i]);
            } else {
                throw std::runtime_error("UniversalQwen35: unsupported 1D F32-converted tensor dtype");
            }
            if (pn.add_one) {
                for (size_t i = 0; i < n; ++i) dst[i] += 1.0f;
            }
            if (pn.neg_exp) {
                for (size_t i = 0; i < n; ++i) dst[i] = -std::exp(dst[i]);
            }
            pn.dst->buf = f32_norms_buf_;
        }
        total_mapped_bytes += static_cast<size_t>(f32_total);
    }
}

void UniversalQwen35Model::load_gguf(const std::string& model_spec, size_t& total_mapped_bytes,
                                     std::string& display_name, std::vector<int>& eos_ids,
                                     bool want_mtp) {
    GgufModelMeta meta = parse_gguf_model(model_spec);
    if (meta.arch != "qwen35" && meta.arch != "qwen35moe") {
        throw std::runtime_error("UniversalQwen35Model requires GGUF arch 'qwen35'/'qwen35moe', got '" + meta.arch + "'");
    }

    display_name        = meta.display_name;
    eos_ids             = meta.eos_token_ids;
    n_layers_           = meta.num_layers;
    n_embd_             = meta.hidden_size;
    n_ff_               = meta.dense_intermediate_size > 0 ? meta.dense_intermediate_size : meta.intermediate_size;
    vocab_size_         = meta.vocab_size;
    full_attn_interval_ = meta.full_attn_interval > 0 ? meta.full_attn_interval : 4;
    n_head_             = meta.num_attn_heads;
    n_head_kv_          = meta.num_kv_heads;
    head_dim_           = meta.head_dim > 0 ? meta.head_dim : 256;
    rope_dim_           = meta.rope_dim > 0 ? meta.rope_dim : 64;
    rope_theta_         = meta.rope_freq_base > 0.0 ? meta.rope_freq_base : 10000000.0;
    rms_eps_            = static_cast<float>(meta.rms_eps > 0.0 ? meta.rms_eps : 1e-6);
    ssm_k_heads_        = meta.lin_num_k_heads > 0 ? meta.lin_num_k_heads : 16;
    ssm_v_heads_        = meta.lin_num_v_heads > 0 ? meta.lin_num_v_heads : 32;
    ssm_head_dim_       = meta.lin_head_k_dim > 0 ? meta.lin_head_k_dim : 128;
    is_moe_             = meta.is_moe || (meta.num_experts > 0);
    if (is_moe_) {
        n_expert_ = meta.num_experts;
        topk_     = meta.num_experts_per_tok;
        n_ff_exp_ = meta.moe_intermediate_size > 0 ? meta.moe_intermediate_size : n_ff_;
        n_ff_sh_  = meta.shared_expert_intermediate_size > 0 ? meta.shared_expert_intermediate_size : n_ff_exp_;
    }

    // Zero-copy mmap all GGUF shards into Metal buffers
    gguf_shards_.resize(meta.shard_paths.size());
    std::vector<id> shard_bufs(meta.shard_paths.size(), nil);
    total_mapped_bytes = 0;
    for (size_t si = 0; si < meta.shard_paths.size(); ++si) {
        ShardMap& sm = gguf_shards_[si];
        sm.fd = ::open(meta.shard_paths[si].c_str(), O_RDONLY);
        if (sm.fd < 0) throw std::runtime_error("UniversalQwen35: failed to open " + meta.shard_paths[si]);
        struct stat st{};
        if (::fstat(sm.fd, &st) != 0 || st.st_size <= 0) {
            throw std::runtime_error("UniversalQwen35: failed to stat " + meta.shard_paths[si]);
        }
        sm.mapped_len = static_cast<size_t>(align_up(static_cast<uint64_t>(st.st_size), kPage16K));
        sm.addr = ::mmap(nullptr, sm.mapped_len, PROT_READ, MAP_PRIVATE, sm.fd, 0);
        if (sm.addr == MAP_FAILED) {
            sm.addr = nullptr;
            throw std::runtime_error("UniversalQwen35: mmap failed for " + meta.shard_paths[si]);
        }
        id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
        id<MTLBuffer> mb = [dev newBufferWithBytesNoCopy:sm.addr
                                                  length:sm.mapped_len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (!mb) throw std::runtime_error("UniversalQwen35: newBufferWithBytesNoCopy failed for " + meta.shard_paths[si]);
        sm.buf = mb;
        shard_bufs[si] = mb;
        total_mapped_bytes += static_cast<size_t>(st.st_size);
    }

    struct PendingGgufF32 {
        NormRef* dst;
        const GgufTensorEntry* ent;
        uint64_t f32_off;
    };
    std::vector<PendingGgufF32> pending_f32;
    uint64_t f32_total = 0;

    auto bind_norm = [&](NormRef& dst, const std::string& name, bool required) {
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) {
            if (required) throw std::runtime_error("UniversalQwen35 GGUF: missing required tensor '" + name + "'");
            return;
        }
        const GgufTensorEntry& e = meta.tensors[it->second];
        uint64_t numel = 1;
        for (uint64_t d : e.dims) numel *= d;
        dst.count = static_cast<uint32_t>(numel);
        if (e.ggml_type == static_cast<uint32_t>(GgmlType::F32)) {
            dst.buf    = shard_bufs[e.shard_idx];
            dst.offset = e.file_offset;
        } else {
            dst.offset = f32_total;
            pending_f32.push_back({&dst, &e, f32_total});
            f32_total = align_up(f32_total + numel * 4ull, 64ull);
        }
    };

    tok_embd_ = bind_gguf_linear(meta, shard_bufs, "model.embed_tokens", true);
    lm_head_  = bind_gguf_linear(meta, shard_bufs, "lm_head", false);
    if (!lm_head_.valid()) lm_head_ = tok_embd_;
    bind_norm(output_norm_, "model.norm.weight", true);

    layers_.assign(static_cast<size_t>(n_layers_), LayerWeights{});
    moe_ssd_idx_.assign(static_cast<size_t>(n_layers_), -1);
    std::vector<SsdLayerSpec> ssd_specs;
    uint64_t gguf_exp_bytes = 0, gguf_res_bytes = 0, ssd_budget = 0;
    if (is_moe_) {
        for (const auto& t : meta.tensors) {
            if (t.canonical_name.find(".layers.") != std::string::npos &&
                t.canonical_name.find(".switch_mlp.") != std::string::npos &&
                t.canonical_name.rfind("mtp.", 0) != 0) {
                gguf_exp_bytes += t.nbytes;
            } else {
                gguf_res_bytes += t.nbytes;
            }
        }
        if (gguf_exp_bytes > 0) {
            use_ssd_moe_ = SsdMoeArena::should_enable_streaming(ctx_, gguf_exp_bytes, gguf_res_bytes, ssd_budget);
        }
    }
    auto build_gguf_ssd_slice = [&](const std::string& cname) -> SsdTensorSlice {
        auto it = meta.by_canonical.find(cname);
        if (it == meta.by_canonical.end()) return SsdTensorSlice{};
        const GgufTensorEntry& e = meta.tensors[it->second];
        SsdTensorSlice sl{};
        sl.fd = ssd_arena_.open_shard(meta.shard_paths[e.shard_idx]);
        sl.base_offset = e.file_offset;
        sl.cols = (e.dims.size() >= 1) ? static_cast<uint32_t>(e.dims[0]) : 0u;
        sl.rows = (e.dims.size() >= 2) ? static_cast<uint32_t>(e.dims[1]) : 1u;
        sl.type = e.ggml_type;
        sl.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, sl.cols));
        sl.exp_stride = static_cast<uint64_t>(sl.rows) * static_cast<uint64_t>(sl.row_bytes);
        return sl;
    };
    gdn_grouped_v_ = false; // GGUF Qwen3.5 GDN stores V-heads in modulo order (hk = h % Hk)!
    n_gdn_ = 0;
    n_fa_  = 0;

    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const std::string lp = "model.layers." + std::to_string(l) + ".";
        const bool is_lin = (meta.by_canonical.count(lp + "linear_attn.in_proj_qkv") > 0);
        lw.is_linear = is_lin;
        lw.sub_idx   = is_lin ? n_gdn_++ : n_fa_++;

        bind_norm(lw.input_norm,     lp + "input_layernorm.weight",          true);
        bind_norm(lw.post_attn_norm, lp + "post_attention_layernorm.weight", true);

        if (is_lin) {
            lw.in_proj_qkv = bind_gguf_linear(meta, shard_bufs, lp + "linear_attn.in_proj_qkv", true);
            lw.in_proj_z   = bind_gguf_linear(meta, shard_bufs, lp + "linear_attn.in_proj_z",   true);
            lw.in_proj_a   = bind_gguf_linear(meta, shard_bufs, lp + "linear_attn.in_proj_a",   true);
            lw.in_proj_b   = bind_gguf_linear(meta, shard_bufs, lp + "linear_attn.in_proj_b",   true);
            lw.out_proj    = bind_gguf_linear(meta, shard_bufs, lp + "linear_attn.out_proj",    true);
            bind_norm(lw.conv1d_w, lp + "linear_attn.conv1d.weight", true);
            bind_norm(lw.dt_bias,  lp + "linear_attn.dt_bias",       true);
            bind_norm(lw.ssm_a,    lp + "linear_attn.A_log",         true); // GGUF raw tensor is already -exp(A_log)
            bind_norm(lw.gdn_norm, lp + "linear_attn.norm.weight",   true);
        } else {
            lw.q_proj = bind_gguf_linear(meta, shard_bufs, lp + "self_attn.q_proj", true);
            lw.k_proj = bind_gguf_linear(meta, shard_bufs, lp + "self_attn.k_proj", true);
            lw.v_proj = bind_gguf_linear(meta, shard_bufs, lp + "self_attn.v_proj", true);
            lw.o_proj = bind_gguf_linear(meta, shard_bufs, lp + "self_attn.o_proj", true);
            bind_norm(lw.q_norm, lp + "self_attn.q_norm.weight", true);
            bind_norm(lw.k_norm, lp + "self_attn.k_norm.weight", true);
        }

        if (is_moe_ && meta.by_canonical.count(lp + "mlp.gate.weight") > 0) {
            lw.is_moe = true;
            lw.router_w = bind_gguf_linear(meta, shard_bufs, lp + "mlp.gate.weight", true);
            if (meta.by_canonical.count(lp + "mlp.shared_expert.gate_proj") > 0) {
                lw.has_shexp = true;
                lw.sh_gate = bind_gguf_linear(meta, shard_bufs, lp + "mlp.shared_expert.gate_proj", true);
                lw.sh_up   = bind_gguf_linear(meta, shard_bufs, lp + "mlp.shared_expert.up_proj",   true);
                lw.sh_down = bind_gguf_linear(meta, shard_bufs, lp + "mlp.shared_expert.down_proj", true);
                if (meta.by_canonical.count(lp + "mlp.shared_expert_gate.weight") > 0) {
                    lw.has_sh_gate_inp = true;
                    lw.sh_gate_inp = bind_gguf_linear(meta, shard_bufs, lp + "mlp.shared_expert_gate.weight", true);
                    if (lw.sh_gate_inp.rows == static_cast<uint32_t>(n_embd_) && lw.sh_gate_inp.cols == 1u) {
                        lw.sh_gate_inp.rows = 1u;
                        lw.sh_gate_inp.cols = static_cast<uint32_t>(n_embd_);
                        lw.sh_gate_inp.row_bytes = static_cast<uint32_t>(ggml_row_bytes(lw.sh_gate_inp.type, lw.sh_gate_inp.cols));
                    }
                }
            }
            lw.separate_up_exps = true;
            if (use_ssd_moe_) {
                SsdLayerSpec sp{};
                sp.n_experts   = static_cast<uint32_t>(n_expert_);
                sp.separate_up = true;
                sp.gate        = build_gguf_ssd_slice(lp + "mlp.switch_mlp.gate_proj");
                sp.up          = build_gguf_ssd_slice(lp + "mlp.switch_mlp.up_proj");
                sp.down        = build_gguf_ssd_slice(lp + "mlp.switch_mlp.down_proj");
                lw.exp_gate.type = sp.gate.type;
                lw.exp_down.type = sp.down.type;
                moe_ssd_idx_[static_cast<size_t>(l)] = static_cast<int>(ssd_specs.size());
                ssd_specs.push_back(sp);
            } else {
                lw.exp_gate = bind_gguf_linear(meta, shard_bufs, lp + "mlp.switch_mlp.gate_proj", true);
                lw.exp_up   = bind_gguf_linear(meta, shard_bufs, lp + "mlp.switch_mlp.up_proj",   true);
                lw.exp_down = bind_gguf_linear(meta, shard_bufs, lp + "mlp.switch_mlp.down_proj", true);
            }
        } else {
            lw.is_moe = false;
            lw.ffn_gate = bind_gguf_linear(meta, shard_bufs, lp + "mlp.gate_proj", true);
            lw.ffn_up   = bind_gguf_linear(meta, shard_bufs, lp + "mlp.up_proj",   true);
            lw.ffn_down = bind_gguf_linear(meta, shard_bufs, lp + "mlp.down_proj", true);
        }
    }

    // Optional bundled GGUF MTP drafter (blk.<L>.nextn.* mapped to mtp.* by gguf_loader)
    if (want_mtp && meta.by_canonical.count("mtp.fc") > 0 &&
        meta.by_canonical.count("mtp.layers.0.self_attn.q_proj") > 0) {
        mtp_.loaded = true;
        mtp_.fc = bind_gguf_linear(meta, shard_bufs, "mtp.fc", true);
        bind_norm(mtp_.pre_fc_norm_emb, "mtp.pre_fc_norm_embedding.weight", true);
        bind_norm(mtp_.pre_fc_norm_hid, "mtp.pre_fc_norm_hidden.weight",    true);
        bind_norm(mtp_.norm,            "mtp.norm.weight",                  true);
        const std::string mlp_p = "mtp.layers.0.";
        LayerWeights& ml = mtp_.layer;
        ml.is_linear = false;
        ml.sub_idx = n_fa_;
        bind_norm(ml.input_norm,     mlp_p + "input_layernorm.weight",          true);
        bind_norm(ml.post_attn_norm, mlp_p + "post_attention_layernorm.weight", true);
        ml.q_proj = bind_gguf_linear(meta, shard_bufs, mlp_p + "self_attn.q_proj", true);
        ml.k_proj = bind_gguf_linear(meta, shard_bufs, mlp_p + "self_attn.k_proj", true);
        ml.v_proj = bind_gguf_linear(meta, shard_bufs, mlp_p + "self_attn.v_proj", true);
        ml.o_proj = bind_gguf_linear(meta, shard_bufs, mlp_p + "self_attn.o_proj", true);
        bind_norm(ml.q_norm, mlp_p + "self_attn.q_norm.weight", true);
        bind_norm(ml.k_norm, mlp_p + "self_attn.k_norm.weight", true);
        if (is_moe_ && meta.by_canonical.count(mlp_p + "mlp.gate.weight") > 0) {
            ml.is_moe = true;
            ml.router_w = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.gate.weight", true);
            if (meta.by_canonical.count(mlp_p + "mlp.shared_expert.gate_proj") > 0) {
                ml.has_shexp = true;
                ml.sh_gate = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.shared_expert.gate_proj", true);
                ml.sh_up   = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.shared_expert.up_proj",   true);
                ml.sh_down = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.shared_expert.down_proj", true);
                if (meta.by_canonical.count(mlp_p + "mlp.shared_expert_gate.weight") > 0) {
                    ml.has_sh_gate_inp = true;
                    ml.sh_gate_inp = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.shared_expert_gate.weight", true);
                    if (ml.sh_gate_inp.rows == static_cast<uint32_t>(n_embd_) && ml.sh_gate_inp.cols == 1u) {
                        ml.sh_gate_inp.rows = 1u;
                        ml.sh_gate_inp.cols = static_cast<uint32_t>(n_embd_);
                        ml.sh_gate_inp.row_bytes = static_cast<uint32_t>(ggml_row_bytes(ml.sh_gate_inp.type, ml.sh_gate_inp.cols));
                    }
                }
            }
            ml.separate_up_exps = true;
            ml.exp_gate = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.switch_mlp.gate_proj", true);
            ml.exp_up   = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.switch_mlp.up_proj",   true);
            ml.exp_down = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.switch_mlp.down_proj", true);
        } else {
            ml.is_moe = false;
            ml.ffn_gate = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.gate_proj", true);
            ml.ffn_up   = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.up_proj",   true);
            ml.ffn_down = bind_gguf_linear(meta, shard_bufs, mlp_p + "mlp.down_proj", true);
        }
    }

    if (use_ssd_moe_ && !ssd_specs.empty()) {
        const uint32_t max_act = static_cast<uint32_t>(std::min(n_expert_, std::max(64, MAX_PF * topk_)));
        ssd_arena_.init(std::move(ssd_specs), ssd_budget, gguf_res_bytes, std::min<uint32_t>(max_act, static_cast<uint32_t>(n_expert_)));
        ssd_arena_.prewarm(std::min<uint32_t>(8u, static_cast<uint32_t>(n_expert_)));
    } else {
        use_ssd_moe_ = false;
    }

    if (f32_total > 0) {
        f32_norms_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(f32_total));
        uint8_t* base = static_cast<uint8_t*>([(id<MTLBuffer>)f32_norms_buf_ contents]);
        for (const auto& pn : pending_f32) {
            const uint8_t* src = static_cast<const uint8_t*>(gguf_shards_[pn.ent->shard_idx].addr) + pn.ent->file_offset;
            float* dst = reinterpret_cast<float*>(base + pn.f32_off);
            gguf_dequantize_row_to_f32(pn.ent->ggml_type, src, dst, pn.dst->count);
            pn.dst->buf = f32_norms_buf_;
        }
        total_mapped_bytes += static_cast<size_t>(f32_total);
    }
}

void UniversalQwen35Model::build_rope_table() {
    const int half_rot = rope_dim_ / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half_rot));
    for (int j = 0; j < half_rot; ++j) {
        inv_freq[static_cast<size_t>(j)] =
            static_cast<float>(std::pow(rope_theta_, -2.0 * static_cast<double>(j) / static_cast<double>(rope_dim_)));
    }
    buf_inv_freq_ = ctx_.alloc_shared_copy(inv_freq.data(), inv_freq.size() * sizeof(float));
}

void UniversalQwen35Model::alloc_runtime_buffers() {
    const size_t H    = static_cast<size_t>(n_embd_);
    const size_t CONV = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_head_dim_);
    const size_t ZV   = static_cast<size_t>(ssm_v_heads_ * ssm_head_dim_);
    const size_t QOUT = static_cast<size_t>(n_head_ * head_dim_);
    const size_t KV   = static_cast<size_t>(n_head_kv_ * head_dim_);
    const size_t FF   = static_cast<size_t>(std::max({n_ff_, n_ff_exp_, n_ff_sh_, 1}));

    buf_dummy_f32_ = ctx_.alloc_shared(64u);
    std::memset([(id<MTLBuffer>)buf_dummy_f32_ contents], 0, 64u);

    // Persistent GDN state
    buf_gdn_state_.resize(static_cast<size_t>(n_gdn_));
    buf_gdn_hist_[0].resize(static_cast<size_t>(n_gdn_));
    buf_gdn_hist_[1].resize(static_cast<size_t>(n_gdn_));
    const size_t gdn_eb = gdn_bf16_ ? 2u : 4u;
    for (int i = 0; i < n_gdn_; ++i) {
        buf_gdn_state_[static_cast<size_t>(i)]   = ctx_.alloc_private(128u * static_cast<size_t>(ssm_v_heads_) * 128u * gdn_eb);
        buf_gdn_hist_[0][static_cast<size_t>(i)] = ctx_.alloc_private(CONV * 3u * 4u);
        buf_gdn_hist_[1][static_cast<size_t>(i)] = ctx_.alloc_private(CONV * 3u * 4u);
    }

    // Persistent Full-Attention KV cache
    kv_.resize(static_cast<size_t>(n_fa_));
    const size_t kv_eb = (kv_bits_ == 16) ? 2u : 1u;
    for (int i = 0; i < n_fa_; ++i) {
        kv_[static_cast<size_t>(i)].k = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * KV * kv_eb);
        kv_[static_cast<size_t>(i)].v = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * KV * kv_eb);
        if (kv_bits_ == 8) {
            const size_t nblk = static_cast<size_t>(head_dim_ / 32);
            kv_[static_cast<size_t>(i)].ksc = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * nblk * 2u);
            kv_[static_cast<size_t>(i)].vsc = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * nblk * 2u);
        }
    }

    // Decode window scratch (MAX_WIN = 8)
    buf_x_     = ctx_.alloc_shared(MAX_WIN * H * 4u);
    buf_h_     = ctx_.alloc_private(MAX_WIN * H * 4u);
    buf_delta_ = ctx_.alloc_private(MAX_WIN * H * 4u);
    if (n_gdn_ > 0) {
        buf_qkv_   = ctx_.alloc_private(MAX_WIN * CONV * 4u);
        buf_z_     = ctx_.alloc_private(MAX_WIN * ZV * 4u);
        buf_alpha_ = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
        buf_beta_  = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
        buf_gdn_y_ = ctx_.alloc_private(MAX_WIN * ZV * 4u);
        if (enable_pld_ || mtp_.loaded) {
            buf_gdn_qkvL_ = ctx_.alloc_private(static_cast<size_t>(n_gdn_) * MAX_WIN * CONV * 4u);
            buf_gdn_zL_   = ctx_.alloc_private(static_cast<size_t>(n_gdn_) * MAX_WIN * ZV * 4u);
            buf_gdn_alL_  = ctx_.alloc_private(static_cast<size_t>(n_gdn_) * MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
            buf_gdn_beL_  = ctx_.alloc_private(static_cast<size_t>(n_gdn_) * MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
        }
    }
    if (n_fa_ > 0 || mtp_.loaded) {
        buf_qfull_    = ctx_.alloc_private(MAX_WIN * QOUT * 2u * 4u);
        buf_q_rot_    = ctx_.alloc_private(MAX_WIN * QOUT * 4u);
        buf_q_gate_   = ctx_.alloc_private(MAX_WIN * QOUT * 4u);
        buf_k_        = ctx_.alloc_private(MAX_WIN * KV * 4u);
        buf_v_        = ctx_.alloc_private(MAX_WIN * KV * 4u);
        buf_attn_po_  = ctx_.alloc_private(MAX_WIN * 32u * QOUT * 4u);
        buf_attn_pml_ = ctx_.alloc_private(MAX_WIN * 32u * static_cast<size_t>(n_head_) * 2u * 4u);
        buf_attn_y_   = ctx_.alloc_private(MAX_WIN * QOUT * 4u);
    }
    if (mtp_.loaded) {
        mtp_.kv.k = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * KV * kv_eb);
        mtp_.kv.v = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * KV * kv_eb);
        if (kv_bits_ == 8) {
            const size_t nblk = static_cast<size_t>(head_dim_ / 32);
            mtp_.kv.ksc = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * nblk * 2u);
            mtp_.kv.vsc = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * nblk * 2u);
        }
        mtp_.buf_last_x = ctx_.alloc_private(H * 4u);
        mtp_.buf_ver_x  = ctx_.alloc_private(MAX_WIN * H * 4u);
        mtp_.buf_emb    = ctx_.alloc_shared(H * 4u);
        mtp_.buf_concat = ctx_.alloc_private(2u * H * 4u);
        mtp_.buf_x      = ctx_.alloc_private(H * 4u);
        mtp_.buf_h      = ctx_.alloc_private(H * 4u);
    }

    if (!is_moe_) {
        buf_ffn_gate_ = ctx_.alloc_private(MAX_WIN * FF * 4u);
        buf_ffn_up_   = ctx_.alloc_private(MAX_WIN * FF * 4u);
        buf_ffn_mid_  = ctx_.alloc_private(MAX_WIN * FF * 4u);
    } else {
        buf_rt_logits_ = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_expert_) * 4u);
        buf_rt_ids_    = use_ssd_moe_
            ? ctx_.alloc_shared(MAX_WIN * static_cast<size_t>(topk_) * 4u)
            : ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * 4u);
        buf_rt_wts_    = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * 4u);
        buf_moe_plan_  = ctx_.alloc_private(static_cast<size_t>(kG4PlanUints) * 4u);
        buf_moe_h_     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * static_cast<size_t>(n_ff_exp_) * 4u);
        buf_moe_ye_    = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * H * 4u);
        buf_sh_gate_   = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(std::max(1, n_ff_sh_)) * 4u);
        buf_sh_up_     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(std::max(1, n_ff_sh_)) * 4u);
        buf_sh_mid_    = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(std::max(1, n_ff_sh_)) * 4u);
        buf_sh_y_      = ctx_.alloc_private(MAX_WIN * H * 4u);
        buf_sh_sg_     = ctx_.alloc_private(MAX_WIN * 4u);
        if (use_ssd_moe_) {
            buf_rt_ids_local_ = ctx_.alloc_shared(MAX_PF * static_cast<size_t>(topk_) * 4u);
        }
    }

    buf_logits_     = ctx_.alloc_shared(MAX_WIN * static_cast<size_t>(vocab_size_) * 4u);
    buf_argmax_v_   = ctx_.alloc_private(MAX_WIN * 128u * 4u);
    buf_argmax_i_   = ctx_.alloc_private(MAX_WIN * 128u * 4u);
    buf_argmax_out_ = ctx_.alloc_shared(MAX_WIN * 4u);
}

void UniversalQwen35Model::ensure_pf_buffers(int need_ntok) {
    int target = 32;
    while (target < need_ntok && target < MAX_PF) target <<= 1;
    if (target > MAX_PF) target = MAX_PF;
    if (pf_.cap >= target) return;

    const size_t CAP  = static_cast<size_t>(target);
    const size_t MPAD = static_cast<size_t>((target + 63) & ~63);
    const size_t H    = static_cast<size_t>(n_embd_);
    const size_t CONV = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_head_dim_);
    const size_t ZV   = static_cast<size_t>(ssm_v_heads_ * ssm_head_dim_);
    const size_t QOUT = static_cast<size_t>(n_head_ * head_dim_);
    const size_t KV   = static_cast<size_t>(n_head_kv_ * head_dim_);
    const size_t FF   = static_cast<size_t>(std::max({n_ff_, n_ff_exp_, n_ff_sh_, 1}));

    const size_t max_dq = std::max({
        CONV * H, ZV * H, (QOUT * 2u) * H, FF * H
    });
    const size_t max_xk = std::max({H, ZV, QOUT, FF});
    lin_.ensure_scratch(max_dq, CAP * max_xk);

    pf_.x     = ctx_.alloc_shared(CAP * H * 4u);
    pf_.h     = ctx_.alloc_private(CAP * H * 4u);
    pf_.delta = ctx_.alloc_private(CAP * H * 4u);
    pf_.xh    = ctx_.alloc_private(CAP * max_xk * 2u);
    if (n_gdn_ > 0) {
        pf_.qkv   = ctx_.alloc_private(CAP * CONV * 4u);
        pf_.z     = ctx_.alloc_private(CAP * ZV * 4u);
        pf_.alpha = ctx_.alloc_private(CAP * static_cast<size_t>(ssm_v_heads_) * 4u);
        pf_.beta  = ctx_.alloc_private(CAP * static_cast<size_t>(ssm_v_heads_) * 4u);
        pf_.gdn_y = ctx_.alloc_private(CAP * ZV * 4u);
    }
    if (n_fa_ > 0) {
        pf_.qfull  = ctx_.alloc_private(CAP * QOUT * 2u * 4u);
        pf_.q_rot  = ctx_.alloc_private(MPAD * QOUT * 4u);
        pf_.q_gate = ctx_.alloc_private(CAP * QOUT * 4u);
        pf_.k      = ctx_.alloc_private(CAP * KV * 4u);
        pf_.v      = ctx_.alloc_private(CAP * KV * 4u);
        pf_.attn_y = ctx_.alloc_private(CAP * QOUT * 4u);
    }
    if (!is_moe_) {
        pf_.ffn_gate = ctx_.alloc_private(CAP * FF * 4u);
        pf_.ffn_up   = ctx_.alloc_private(CAP * FF * 4u);
        pf_.ffn_mid  = ctx_.alloc_private(CAP * FF * 4u);
    } else {
        pf_.rt_logits = ctx_.alloc_private(CAP * static_cast<size_t>(n_expert_) * 4u);
        pf_.rt_ids    = use_ssd_moe_
            ? ctx_.alloc_shared(CAP * static_cast<size_t>(topk_) * 4u)
            : ctx_.alloc_private(CAP * static_cast<size_t>(topk_) * 4u);
        pf_.rt_wts    = ctx_.alloc_private(CAP * static_cast<size_t>(topk_) * 4u);
        pf_.moe_h     = ctx_.alloc_private(CAP * static_cast<size_t>(topk_) * static_cast<size_t>(n_ff_exp_) * 4u);
        pf_.moe_ye    = ctx_.alloc_private(CAP * static_cast<size_t>(topk_) * H * 4u);
        pf_.sh_gate   = ctx_.alloc_private(CAP * static_cast<size_t>(std::max(1, n_ff_sh_)) * 4u);
        pf_.sh_up     = ctx_.alloc_private(CAP * static_cast<size_t>(std::max(1, n_ff_sh_)) * 4u);
        pf_.sh_mid    = ctx_.alloc_private(CAP * static_cast<size_t>(std::max(1, n_ff_sh_)) * 4u);
        pf_.sh_y      = ctx_.alloc_private(CAP * H * 4u);
        pf_.sh_sg     = ctx_.alloc_private(CAP * 4u);
    }
    pf_.cap = target;
}

void UniversalQwen35Model::reset() {
    pos_ = 0;
    gdn_hp_ = 0;
    pld_cursor_ = -1;
    pld_cursor_sess_ = false;
    mtp_.pos = 0;
    mtp_.has_last_x = false;
    token_history_.clear();
    suffix_cache_.begin_turn();
    if (n_gdn_ > 0) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int i = 0; i < n_gdn_; ++i) {
                id<MTLBuffer> st = (id<MTLBuffer>)buf_gdn_state_[static_cast<size_t>(i)];
                id<MTLBuffer> h0 = (id<MTLBuffer>)buf_gdn_hist_[0][static_cast<size_t>(i)];
                id<MTLBuffer> h1 = (id<MTLBuffer>)buf_gdn_hist_[1][static_cast<size_t>(i)];
                [blit fillBuffer:st range:NSMakeRange(0, [st length]) value:0];
                [blit fillBuffer:h0 range:NSMakeRange(0, [h0 length]) value:0];
                [blit fillBuffer:h1 range:NSMakeRange(0, [h1 length]) value:0];
            }
            [blit endEncoding];
            ctx_.commit_and_wait(cb, "q35u_reset");
        }
    }
}

void UniversalQwen35Model::fill_embeddings(const int* tokens, int ntok, id out_buf,
                                           const float* override_embd) const {
    float* dst = static_cast<float*>([(id<MTLBuffer>)out_buf contents]);
    const size_t H = static_cast<size_t>(n_embd_);
    if (override_embd != nullptr) {
        std::memcpy(dst, override_embd, static_cast<size_t>(ntok) * H * sizeof(float));
        return;
    }
    for (int t = 0; t < ntok; ++t) {
        const uint32_t tok = static_cast<uint32_t>(std::clamp(tokens[t], 0, vocab_size_ - 1));
        dequantize_linear_row(tok_embd_, tok, dst + static_cast<size_t>(t) * H);
    }
}

void UniversalQwen35Model::encode_gdn_commit_saved(id enc_id, int n_keep) {
    if (n_gdn_ <= 0 || n_keep <= 0) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t conv_ch = static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_head_dim_);
    const uint64_t qkv_lb  = static_cast<uint64_t>(MAX_WIN) * conv_ch * 4ull;
    const uint64_t ab_lb   = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(ssm_v_heads_) * 4ull;
    const uint64_t z_lb    = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(ssm_v_heads_ * ssm_head_dim_) * 4ull;
    const uint32_t hk_flags = static_cast<uint32_t>(ssm_k_heads_) | 0x40000000u | (gdn_grouped_v_ ? 0x80000000u : 0u);
    Q35GdnArgs ga{hk_flags, static_cast<uint32_t>(ssm_v_heads_), conv_ch, 1u, rms_eps_, 0u};

    id<MTLComputePipelineState> p_gdn = ctx_.pipeline_u32_constants(
        "flashnext", "fnx_gdn_step",
        "gdn#t" + std::to_string(n_keep) + (gdn_bf16_ ? "#b16" : "#f32"),
        {{0u, static_cast<uint32_t>(n_keep)}}, {{2u, gdn_bf16_}});
    const int hp = gdn_hp_;
    [enc setComputePipelineState:p_gdn];
    for (int l = 0; l < n_layers_; ++l) {
        const LayerWeights& lw = layers_[static_cast<size_t>(l)];
        if (!lw.is_linear) continue;
        const int gi = lw.sub_idx;
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_state_[static_cast<size_t>(gi)] offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[hp][static_cast<size_t>(gi)] offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_qkvL_ offset:static_cast<NSUInteger>(gi * qkv_lb) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_alL_  offset:static_cast<NSUInteger>(gi * ab_lb)  atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_beL_  offset:static_cast<NSUInteger>(gi * ab_lb)  atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_zL_   offset:static_cast<NSUInteger>(gi * z_lb)   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buf offset:static_cast<NSUInteger>(lw.conv1d_w.offset) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buf  offset:static_cast<NSUInteger>(lw.dt_bias.offset)  atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)lw.ssm_a.buf    offset:static_cast<NSUInteger>(lw.ssm_a.offset)    atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)lw.gdn_norm.buf offset:static_cast<NSUInteger>(lw.gdn_norm.offset) atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_y_ offset:0 atIndex:10];
        [enc setBytes:&ga length:sizeof(ga) atIndex:11];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[1 - hp][static_cast<size_t>(gi)] offset:0 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
    gdn_hp_ = 1 - gdn_hp_;
}

void UniversalQwen35Model::run_window(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                                      bool head_last_only, int commit_n, bool save_gdn, StepStats* stats,
                                      const float* override_embd) {
    if (ntok < 1 || ntok > MAX_WIN) throw std::runtime_error("UniversalQwen35: invalid window size");
    if (pos_ + ntok > max_seq_len_) throw std::runtime_error("UniversalQwen35: sequence exceeded max_seq_len");
    const double t0 = now_ms();

    fill_embeddings(tokens, ntok, buf_x_, override_embd);

    const uint32_t H = static_cast<uint32_t>(n_embd_);
    const uint32_t T = static_cast<uint32_t>(ntok);
    const uint32_t conv_ch = static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_head_dim_);
    const uint64_t qkv_lb  = static_cast<uint64_t>(MAX_WIN) * conv_ch * 4ull;
    const uint64_t ab_lb   = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(ssm_v_heads_) * 4ull;
    const uint64_t z_lb    = static_cast<uint64_t>(MAX_WIN) * static_cast<uint64_t>(ssm_v_heads_ * ssm_head_dim_) * 4ull;
    const uint32_t hk_flags = static_cast<uint32_t>(ssm_k_heads_) | 0x40000000u | (gdn_grouped_v_ ? 0x80000000u : 0u);
    const uint32_t gdn_commit_flag = (commit_n <= 0) ? 0u : ((commit_n >= ntok) ? 1u : (0x100u | static_cast<uint32_t>(commit_n)));
    const int hp = gdn_hp_;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto bar = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        // Initial input_layernorm for layer 0
        {
            Q35RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_rmsnorm")];
            [enc setBuffer:(id<MTLBuffer>)buf_x_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)layers_[0].input_norm.buf offset:static_cast<NSUInteger>(layers_[0].input_norm.offset) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_h_ offset:0 atIndex:2];
            [enc setBytes:&ra length:sizeof(ra) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        bar();

        for (int il = 0; il < n_layers_; ++il) {
            const LayerWeights& lw = layers_[static_cast<size_t>(il)];

            // ---- A. Mixer: GatedDeltaNet or Full Attention ----
            if (lw.is_linear) {
                const int gi = lw.sub_idx;
                id qkv_b = save_gdn ? buf_gdn_qkvL_ : buf_qkv_;
                id z_b   = save_gdn ? buf_gdn_zL_   : buf_z_;
                id al_b  = save_gdn ? buf_gdn_alL_  : buf_alpha_;
                id be_b  = save_gdn ? buf_gdn_beL_  : buf_beta_;
                const uint64_t qkv_o = save_gdn ? (static_cast<uint64_t>(gi) * qkv_lb) : 0ull;
                const uint64_t z_o   = save_gdn ? (static_cast<uint64_t>(gi) * z_lb)   : 0ull;
                const uint64_t ab_o  = save_gdn ? (static_cast<uint64_t>(gi) * ab_lb)  : 0ull;

                lin_.encode_linear(enc, lw.in_proj_qkv, buf_h_, 0, qkv_b, qkv_o, T);
                lin_.encode_linear(enc, lw.in_proj_z,   buf_h_, 0, z_b,   z_o,   T);
                lin_.encode_linear(enc, lw.in_proj_a,   buf_h_, 0, al_b,  ab_o,  T);
                lin_.encode_linear(enc, lw.in_proj_b,   buf_h_, 0, be_b,  ab_o,  T);
                bar();

                Q35GdnArgs ga{hk_flags, static_cast<uint32_t>(ssm_v_heads_), conv_ch, gdn_commit_flag, rms_eps_, 0u};
                id<MTLComputePipelineState> p_gdn = ctx_.pipeline_u32_constants(
                    "flashnext", "fnx_gdn_step",
                    "gdn#t" + std::to_string(ntok) + (gdn_bf16_ ? "#b16" : "#f32"),
                    {{0u, T}}, {{2u, gdn_bf16_}});
                [enc setComputePipelineState:p_gdn];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_state_[static_cast<size_t>(gi)] offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[hp][static_cast<size_t>(gi)] offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)qkv_b offset:static_cast<NSUInteger>(qkv_o) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)al_b  offset:static_cast<NSUInteger>(ab_o)  atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)be_b  offset:static_cast<NSUInteger>(ab_o)  atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)z_b   offset:static_cast<NSUInteger>(z_o)   atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buf offset:static_cast<NSUInteger>(lw.conv1d_w.offset) atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buf  offset:static_cast<NSUInteger>(lw.dt_bias.offset)  atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_a.buf    offset:static_cast<NSUInteger>(lw.ssm_a.offset)    atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)lw.gdn_norm.buf offset:static_cast<NSUInteger>(lw.gdn_norm.offset) atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_y_ offset:0 atIndex:10];
                [enc setBytes:&ga length:sizeof(ga) atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[1 - hp][static_cast<size_t>(gi)] offset:0 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                bar();

                lin_.encode_linear(enc, lw.out_proj, buf_gdn_y_, 0, buf_delta_, 0, T);
                bar();
            } else {
                const int qi = lw.sub_idx;
                const KvLayerBuf& kv = kv_[static_cast<size_t>(qi)];
                lin_.encode_linear(enc, lw.q_proj, buf_h_, 0, buf_qfull_, 0, T);
                lin_.encode_linear(enc, lw.k_proj, buf_h_, 0, buf_k_,     0, T);
                lin_.encode_linear(enc, lw.v_proj, buf_h_, 0, buf_v_,     0, T);
                bar();

                Q35QkvArgs qa{
                    static_cast<uint32_t>(pos_), T,
                    static_cast<uint32_t>(n_head_), static_cast<uint32_t>(n_head_kv_),
                    static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rope_dim_),
                    static_cast<uint32_t>(max_seq_len_), 0u, 1u, 1u,
                    static_cast<uint32_t>(kv_bits_), rms_eps_, 0u, 0u, 0u, 0u
                };
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_qkv_prep_kv")];
                [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_k_     offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_v_     offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.q_norm.buf offset:static_cast<NSUInteger>(lw.q_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.k_norm.buf offset:static_cast<NSUInteger>(lw.k_norm.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_inv_freq_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_q_rot_    offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:10];
                [enc setBytes:&qa length:sizeof(qa) atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_q_gate_ offset:0 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_), T, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                const uint32_t eff_len = static_cast<uint32_t>(pos_ + ntok);
                uint32_t n_parts = 1u;
                if (eff_len > 128u) {
                    const uint32_t base_tgs = static_cast<uint32_t>(n_head_) * T;
                    n_parts = std::clamp((64u + base_tgs - 1u) / std::max(1u, base_tgs), 1u, 32u);
                    n_parts = std::min(n_parts, std::max(1u, (eff_len + 31u) / 32u));
                }
                const uint32_t part_size = (eff_len + n_parts - 1u) / n_parts;
                Q35AttnArgs aa{
                    static_cast<uint32_t>(pos_), T,
                    static_cast<uint32_t>(n_head_), static_cast<uint32_t>(n_head_kv_),
                    static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(max_seq_len_),
                    0u, 0u, static_cast<uint32_t>(kv_bits_), n_parts, part_size, 0u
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

                const uint32_t q_elems = T * static_cast<uint32_t>(n_head_ * head_dim_);
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_attn_gate_mul")];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_y_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_q_gate_ offset:0 atIndex:1];
                [enc setBytes:&q_elems length:sizeof(q_elems) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((q_elems + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                lin_.encode_linear(enc, lw.o_proj, buf_attn_y_, 0, buf_delta_, 0, T);
                bar();
            }

            // ---- B. Residual Add + Post-Attention RMSNorm -> buf_h_ ----
            {
                Q35RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_add_rmsnorm")];
                [enc setBuffer:(id<MTLBuffer>)buf_x_     offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_delta_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buf offset:static_cast<NSUInteger>(lw.post_attn_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_h_     offset:0 atIndex:3];
                [enc setBytes:&ra length:sizeof(ra) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();

            // ---- C. Dense SwiGLU MLP or Sparse MoE + Shared Expert ----
            if (!lw.is_moe) {
                if (T == 1u) {
                    lin_.encode_fused_gu1(enc, lw.ffn_gate, lw.ffn_up, buf_h_, 0, buf_ffn_mid_, 0,
                                          /*is_silu=*/true, buf_ffn_gate_, buf_ffn_up_);
                } else {
                    lin_.encode_linear(enc, lw.ffn_gate, buf_h_, 0, buf_ffn_gate_, 0, T);
                    lin_.encode_linear(enc, lw.ffn_up,   buf_h_, 0, buf_ffn_up_,   0, T);
                    bar();
                    lin_.encode_swiglu(enc, buf_ffn_gate_, 0, buf_ffn_up_, 0, buf_ffn_mid_, 0, T * lw.ffn_gate.rows);
                }
                bar();
                lin_.encode_linear(enc, lw.ffn_down, buf_ffn_mid_, 0, buf_delta_, 0, T);
                bar();
            } else {
                const uint32_t FF  = static_cast<uint32_t>(n_ff_exp_);
                const uint32_t K   = static_cast<uint32_t>(topk_);
                const uint32_t NE  = static_cast<uint32_t>(n_expert_);
                const uint32_t max_act = static_cast<uint32_t>(std::min(n_expert_, ntok * topk_));

                // Wave 1: Router || Shared expert
                lin_.encode_linear(enc, lw.router_w, buf_h_, 0, buf_rt_logits_, 0, T);
                if (lw.has_shexp) {
                    if (lw.has_sh_gate_inp) {
                        lin_.encode_linear(enc, lw.sh_gate_inp, buf_h_, 0, buf_sh_sg_, 0, T);
                    }
                    if (T == 1u) {
                        lin_.encode_fused_gu1(enc, lw.sh_gate, lw.sh_up, buf_h_, 0, buf_sh_mid_, 0,
                                              /*is_silu=*/true, buf_sh_gate_, buf_sh_up_);
                    } else {
                        lin_.encode_linear(enc, lw.sh_gate, buf_h_, 0, buf_sh_gate_, 0, T);
                        lin_.encode_linear(enc, lw.sh_up,   buf_h_, 0, buf_sh_up_,   0, T);
                    }
                }
                bar();

                // Wave 2: Route || Shared expert activation/down
                Q35MoeArgs ma{};
                ma.n_embd         = H;
                ma.n_ff_exp       = FF;
                ma.n_tok          = T;
                ma.topk           = K;
                ma.n_expert       = NE;
                ma.gx_gu          = (FF + 15u) / 16u;
                ma.gx_dn          = (H + 31u) / 32u;
                ma.has_down_scale = 0u;
                ma.separate_up    = lw.separate_up_exps ? 1u : 0u;
                ma.tile_m         = (1u << 16); // SiLU

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_route_topk")];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_dummy_f32_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_    offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_    offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_  offset:0 atIndex:4];
                [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (lw.has_shexp) {
                    if (T == 1u) {
                        lin_.encode_linear(enc, lw.sh_down, buf_sh_mid_, 0, buf_sh_y_, 0, T);
                    } else {
                        lin_.encode_swiglu(enc, buf_sh_gate_, 0, buf_sh_up_, 0, buf_sh_mid_, 0, T * lw.sh_gate.rows);
                    }
                }
                bar();

                if (use_ssd_moe_ && moe_ssd_idx_[static_cast<size_t>(il)] >= 0) {
                    if (lw.has_shexp && T >= 2u) {
                        lin_.encode_linear(enc, lw.sh_down, buf_sh_mid_, 0, buf_sh_y_, 0, T);
                    }
                    [enc endEncoding];
                    ctx_.commit_and_wait(cb, "q35u_win_rt");

                    const int32_t* raw_rids = static_cast<const int32_t*>([(id<MTLBuffer>)buf_rt_ids_ contents]);
                    int32_t* loc_rids = static_cast<int32_t*>([(id<MTLBuffer>)buf_rt_ids_local_ contents]);
                    SsdActiveWeights act = ssd_arena_.gather_layer(
                        static_cast<uint32_t>(moe_ssd_idx_[static_cast<size_t>(il)]), raw_rids, T * K, loc_rids);

                    cb = ctx_.new_command_buffer();
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

                    Q35MoeArgs ma_loc = ma;
                    ma_loc.n_expert = act.n_unique;
                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
                    [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_local_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_     offset:0 atIndex:1];
                    [enc setBytes:&ma_loc length:sizeof(ma_loc) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    bar();

                    lin_.encode_moe_gu(enc, act.gate, act.up, lw.separate_up_exps,
                                       buf_h_, 0, nil, 0, buf_moe_h_, 0, buf_moe_plan_,
                                       T, K, act.n_unique, /*is_silu=*/true, /*tile_m=*/0u, /*max_act=*/act.n_unique);
                    bar();

                    lin_.encode_moe_dn(enc, act.down, buf_moe_h_, 0, buf_moe_ye_, 0, buf_moe_plan_,
                                       T, K, act.n_unique, /*tile_m=*/0u, /*max_act=*/act.n_unique);
                    bar();
                } else {
                    if (T >= 2u) {
                        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
                        [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_   offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:1];
                        [enc setBytes:&ma length:sizeof(ma) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        if (lw.has_shexp) {
                            lin_.encode_linear(enc, lw.sh_down, buf_sh_mid_, 0, buf_sh_y_, 0, T);
                        }
                        bar();
                    }

                    // Wave 3: Routed MoE Gate + Up + SiLU
                    lin_.encode_moe_gu(enc, lw.exp_gate, lw.exp_up, lw.separate_up_exps,
                                       buf_h_, 0, nil, 0, buf_moe_h_, 0, buf_moe_plan_,
                                       T, K, NE, /*is_silu=*/true, /*tile_m=*/0u, /*max_act=*/max_act);
                    bar();

                    // Wave 4: Routed MoE Down
                    lin_.encode_moe_dn(enc, lw.exp_down, buf_moe_h_, 0, buf_moe_ye_, 0, buf_moe_plan_,
                                       T, K, NE, /*tile_m=*/0u, /*max_act=*/max_act);
                    bar();
                }

                // Wave 5: Combine routed experts + sigmoid(sh_sg) * sh_y -> buf_delta_
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_combine_shexp")];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_shexp ? buf_sh_y_ : buf_dummy_f32_) offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_shexp && lw.has_sh_gate_inp ? buf_sh_sg_ : buf_dummy_f32_) offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_delta_  offset:0 atIndex:4];
                [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((T * H + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();
            }

            // ---- D. Post-FFN Residual Add + Next Layer Input Norm (or Final Output Norm!) ----
            {
                const NormRef& next_norm = (il + 1 < n_layers_)
                    ? layers_[static_cast<size_t>(il + 1)].input_norm
                    : output_norm_;
                Q35RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_add_rmsnorm")];
                [enc setBuffer:(id<MTLBuffer>)buf_x_     offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_delta_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_h_     offset:0 atIndex:3];
                [enc setBytes:&ra length:sizeof(ra) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            bar();
        }

        // ---- E. LM Head + Optional GPU Argmax (buf_h_ already holds final rmsnorm(x)!) ----
        if (need_logits || need_argmax) {
            const uint32_t head_n = (head_last_only && T > 1u) ? 1u : T;
            const uint64_t x_off  = (head_last_only && T > 1u) ? (static_cast<uint64_t>(T - 1u) * H * 4ull) : 0ull;
            lin_.encode_linear(enc, lm_head_, buf_h_, x_off, buf_logits_, 0, head_n);
            if (need_argmax) {
                bar();
                Q35LogitArgs la{static_cast<uint32_t>(vocab_size_), head_n, 128u, 0.0f};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_part")];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_   offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
                [enc setBytes:&la length:sizeof(la) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(128, head_n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                bar();

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_final")];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_   offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_   offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
                [enc setBytes:&la length:sizeof(la) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, head_n, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        if (mtp_.loaded && commit_n == 0) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)buf_x_ sourceOffset:0
                        toBuffer:(id<MTLBuffer>)mtp_.buf_ver_x destinationOffset:0
                            size:static_cast<size_t>(ntok) * static_cast<size_t>(n_embd_) * 4u];
            [blit endEncoding];
        }
        ctx_.commit_and_wait(cb, "q35u_win");
    }

    if (commit_n > 0) {
        if (mtp_.loaded) {
            ingest_mtp_range(buf_x_, tokens, commit_n, mtp_.has_last_x);
        }
        if (n_gdn_ > 0) gdn_hp_ = 1 - gdn_hp_;
        pos_ += commit_n;
    }
    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += (commit_n > 0 ? commit_n : ntok);
    }
}

void UniversalQwen35Model::run_prefill_chunk(const int* tokens, int ntok, bool need_logits, bool need_argmax, StepStats* stats,
                                             const float* override_embd) {
    if (ntok < 1 || ntok > MAX_PF) throw std::runtime_error("UniversalQwen35: invalid prefill chunk size");
    if (pos_ + ntok > max_seq_len_) throw std::runtime_error("UniversalQwen35: sequence exceeded max_seq_len");
    const double t0 = now_ms();

    ensure_pf_buffers(ntok);
    fill_embeddings(tokens, ntok, pf_.x, override_embd);

    const uint32_t H = static_cast<uint32_t>(n_embd_);
    const uint32_t T = static_cast<uint32_t>(ntok);
    const uint32_t conv_ch = static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_head_dim_);
    const uint32_t hk_flags = static_cast<uint32_t>(ssm_k_heads_) | 0x40000000u | (gdn_grouped_v_ ? 0x80000000u : 0u);
    const int hp = gdn_hp_;
    const bool use_attn_mma = (head_dim_ == 256 || head_dim_ == 512);
    const uint32_t M_pad = (T + 63u) & ~63u;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        // Serial encoder cleanly protects LinearOps FP16 weight staging across MPP/SG matmuls
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Layer 0 input_layernorm
        {
            Q35RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_rmsnorm")];
            [enc setBuffer:(id<MTLBuffer>)pf_.x offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)layers_[0].input_norm.buf offset:static_cast<NSUInteger>(layers_[0].input_norm.offset) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)pf_.h offset:0 atIndex:2];
            [enc setBytes:&ra length:sizeof(ra) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        for (int il = 0; il < n_layers_; ++il) {
            const LayerWeights& lw = layers_[static_cast<size_t>(il)];

            // Pre-cast pf_.h -> FP16 pf_.xh once for all mixer input projections
            id xh_mix = nil;
            if (T >= 9u) {
                lin_.encode_act_f16(enc, pf_.h, 0, pf_.xh, 0, T * H);
                xh_mix = pf_.xh;
            }

            if (lw.is_linear) {
                const int gi = lw.sub_idx;
                lin_.encode_linear(enc, lw.in_proj_qkv, pf_.h, 0, pf_.qkv,   0, T, xh_mix);
                lin_.encode_linear(enc, lw.in_proj_z,   pf_.h, 0, pf_.z,     0, T, xh_mix);
                lin_.encode_linear(enc, lw.in_proj_a,   pf_.h, 0, pf_.alpha, 0, T, xh_mix);
                lin_.encode_linear(enc, lw.in_proj_b,   pf_.h, 0, pf_.beta,  0, T, xh_mix);

                Q35GdnArgs ga{hk_flags, static_cast<uint32_t>(ssm_v_heads_), conv_ch, 1u, rms_eps_, T};
                [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_gdn_conv_pf")];
                [enc setBuffer:(id<MTLBuffer>)pf_.qkv offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[hp][static_cast<size_t>(gi)]     offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[1 - hp][static_cast<size_t>(gi)] offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buf offset:static_cast<NSUInteger>(lw.conv1d_w.offset) atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((conv_ch + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_gdn_norm_pf")];
                [enc setBuffer:(id<MTLBuffer>)pf_.qkv   offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.alpha offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.beta  offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buf offset:static_cast<NSUInteger>(lw.dt_bias.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_a.buf   offset:static_cast<NSUInteger>(lw.ssm_a.offset)   atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(2 * ssm_k_heads_ + 1), T, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                id<MTLComputePipelineState> p_gr = ctx_.pipeline_u32_constants(
                    "flashnext", "fnx_gdn_rec_pf", gdn_bf16_ ? "fnx_gdn_rec_pf#b16" : "fnx_gdn_rec_pf#f32",
                    {}, {{2u, gdn_bf16_}});
                [enc setComputePipelineState:p_gr];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_state_[static_cast<size_t>(gi)] offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.qkv   offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.alpha offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.beta  offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)pf_.gdn_y offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), 4, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx_.pipeline("flashnext", "fnx_gdn_post_pf")];
                [enc setBuffer:(id<MTLBuffer>)pf_.gdn_y offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.z     offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.gdn_norm.buf offset:static_cast<NSUInteger>(lw.gdn_norm.offset) atIndex:2];
                [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), T, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                lin_.encode_linear(enc, lw.out_proj, pf_.gdn_y, 0, pf_.delta, 0, T);
            } else {
                const int qi = lw.sub_idx;
                const KvLayerBuf& kv = kv_[static_cast<size_t>(qi)];
                lin_.encode_linear(enc, lw.q_proj, pf_.h, 0, pf_.qfull, 0, T, xh_mix);
                lin_.encode_linear(enc, lw.k_proj, pf_.h, 0, pf_.k,     0, T, xh_mix);
                lin_.encode_linear(enc, lw.v_proj, pf_.h, 0, pf_.v,     0, T, xh_mix);

                Q35QkvArgs qa{
                    static_cast<uint32_t>(pos_), T,
                    static_cast<uint32_t>(n_head_), static_cast<uint32_t>(n_head_kv_),
                    static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rope_dim_),
                    static_cast<uint32_t>(max_seq_len_), 0u, 1u, 1u,
                    static_cast<uint32_t>(kv_bits_), rms_eps_,
                    use_attn_mma ? 1u : 0u, M_pad, 0u, 0u
                };
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_qkv_prep_kv")];
                [enc setBuffer:(id<MTLBuffer>)pf_.qfull offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.k     offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.v     offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.q_norm.buf offset:static_cast<NSUInteger>(lw.q_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.k_norm.buf offset:static_cast<NSUInteger>(lw.k_norm.offset) atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_inv_freq_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)pf_.q_rot     offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)kv.k offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)kv.v offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.ksc : buf_dummy_f32_) offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? kv.vsc : buf_dummy_f32_) offset:0 atIndex:10];
                [enc setBytes:&qa length:sizeof(qa) atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)pf_.q_gate offset:0 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_),
                                                      use_attn_mma ? M_pad : T, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Q35AttnArgs aa{
                    static_cast<uint32_t>(pos_), T,
                    static_cast<uint32_t>(n_head_), static_cast<uint32_t>(n_head_kv_),
                    static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(max_seq_len_),
                    0u, 0u, static_cast<uint32_t>(kv_bits_), 1u, 0u, M_pad
                };
                if (head_dim_ == 256) {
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
                } else if (head_dim_ == 512) {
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
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), T, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                const uint32_t q_elems = T * static_cast<uint32_t>(n_head_ * head_dim_);
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_attn_gate_mul")];
                [enc setBuffer:(id<MTLBuffer>)pf_.attn_y offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.q_gate offset:0 atIndex:1];
                [enc setBytes:&q_elems length:sizeof(q_elems) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((q_elems + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                lin_.encode_linear(enc, lw.o_proj, pf_.attn_y, 0, pf_.delta, 0, T);
            }

            // Residual Add + Post-Attention RMSNorm -> pf_.h
            {
                Q35RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_add_rmsnorm")];
                [enc setBuffer:(id<MTLBuffer>)pf_.x     offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.delta offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buf offset:static_cast<NSUInteger>(lw.post_attn_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.h     offset:0 atIndex:3];
                [enc setBytes:&ra length:sizeof(ra) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            id xh_ffn = nil;
            if (T >= 9u) {
                lin_.encode_act_f16(enc, pf_.h, 0, pf_.xh, 0, T * H);
                xh_ffn = pf_.xh;
            }

            if (!lw.is_moe) {
                lin_.encode_linear(enc, lw.ffn_gate, pf_.h, 0, pf_.ffn_gate, 0, T, xh_ffn);
                lin_.encode_linear(enc, lw.ffn_up,   pf_.h, 0, pf_.ffn_up,   0, T, xh_ffn);
                lin_.encode_swiglu(enc, pf_.ffn_gate, 0, pf_.ffn_up, 0, pf_.ffn_mid, 0, T * lw.ffn_gate.rows);
                lin_.encode_linear(enc, lw.ffn_down, pf_.ffn_mid, 0, pf_.delta, 0, T);
            } else {
                const uint32_t FF = static_cast<uint32_t>(n_ff_exp_);
                const uint32_t K  = static_cast<uint32_t>(topk_);
                const uint32_t NE = static_cast<uint32_t>(n_expert_);

                lin_.encode_linear(enc, lw.router_w, pf_.h, 0, pf_.rt_logits, 0, T, xh_ffn);
                if (lw.has_shexp) {
                    lin_.encode_linear(enc, lw.sh_gate, pf_.h, 0, pf_.sh_gate, 0, T, xh_ffn);
                    lin_.encode_linear(enc, lw.sh_up,   pf_.h, 0, pf_.sh_up,   0, T, xh_ffn);
                    if (lw.has_sh_gate_inp) {
                        lin_.encode_linear(enc, lw.sh_gate_inp, pf_.h, 0, pf_.sh_sg, 0, T, xh_ffn);
                    }
                    lin_.encode_swiglu(enc, pf_.sh_gate, 0, pf_.sh_up, 0, pf_.sh_mid, 0, T * lw.sh_gate.rows);
                    lin_.encode_linear(enc, lw.sh_down, pf_.sh_mid, 0, pf_.sh_y, 0, T);
                }

                const bool layer_ssd = (use_ssd_moe_ && moe_ssd_idx_[static_cast<size_t>(il)] >= 0);
                const bool use_m4_gu = !layer_ssd && lin_.use_m4_moe(T, lw.exp_gate) && (xh_ffn != nil);
                const bool use_m4_dn = !layer_ssd && lin_.use_m4_moe(T, lw.exp_down);
                const uint32_t base_tile_m = (use_m4_gu || use_m4_dn)
                    ? ((lw.exp_gate.is_mlx() && lw.exp_down.is_mlx()) ? 64u : 32u)
                    : 0u;

                Q35MoeArgs ma{};
                ma.n_embd         = H;
                ma.n_ff_exp       = FF;
                ma.n_tok          = T;
                ma.topk           = K;
                ma.n_expert       = NE;
                ma.gx_gu          = use_m4_gu ? ((FF + 31u) / 32u) : ((FF + 15u) / 16u);
                ma.gx_dn          = use_m4_dn ? ((H + 63u) / 64u)  : ((H + 31u) / 32u);
                ma.has_down_scale = 0u;
                ma.separate_up    = lw.separate_up_exps ? 1u : 0u;
                ma.tile_m         = base_tile_m | (1u << 16);

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_route_topk")];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_logits  offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_dummy_f32_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_ids     offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_wts     offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_  offset:0 atIndex:4];
                [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (layer_ssd) {
                    [enc endEncoding];
                    ctx_.commit_and_wait(cb, "q35u_pf_rt");

                    const int32_t* raw_rids = static_cast<const int32_t*>([(id<MTLBuffer>)pf_.rt_ids contents]);
                    int32_t* loc_rids = static_cast<int32_t*>([(id<MTLBuffer>)buf_rt_ids_local_ contents]);
                    SsdActiveWeights act = ssd_arena_.gather_layer(
                        static_cast<uint32_t>(moe_ssd_idx_[static_cast<size_t>(il)]), raw_rids, T * K, loc_rids);

                    cb = ctx_.new_command_buffer();
                    enc = [cb computeCommandEncoder];

                    const bool ssd_m4_gu = lin_.use_m4_moe(T, act.gate) && (xh_ffn != nil);
                    const bool ssd_m4_dn = lin_.use_m4_moe(T, act.down);
                    const uint32_t ssd_tm = (ssd_m4_gu || ssd_m4_dn)
                        ? ((act.gate.is_mlx() && act.down.is_mlx()) ? 64u : 32u)
                        : 0u;
                    Q35MoeArgs ma_loc = ma;
                    ma_loc.n_expert = act.n_unique;
                    ma_loc.gx_gu    = ssd_m4_gu ? ((FF + 31u) / 32u) : ((FF + 15u) / 16u);
                    ma_loc.gx_dn    = ssd_m4_dn ? ((H + 63u) / 64u)  : ((H + 31u) / 32u);
                    ma_loc.tile_m   = ssd_tm | (1u << 16);

                    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
                    [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_local_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_     offset:0 atIndex:1];
                    [enc setBytes:&ma_loc length:sizeof(ma_loc) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    lin_.encode_moe_gu(enc, act.gate, act.up, lw.separate_up_exps,
                                       pf_.h, 0, xh_ffn, 0, pf_.moe_h, 0, buf_moe_plan_,
                                       T, K, act.n_unique, /*is_silu=*/true, /*tile_m=*/ssd_tm, /*max_act=*/0u);
                    lin_.encode_moe_dn(enc, act.down, pf_.moe_h, 0, pf_.moe_ye, 0, buf_moe_plan_,
                                       T, K, act.n_unique, /*tile_m=*/ssd_tm, /*max_act=*/0u);
                } else {
                    if (T >= 2u) {
                        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
                        [enc setBuffer:(id<MTLBuffer>)pf_.rt_ids    offset:0 atIndex:0];
                        [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:1];
                        [enc setBytes:&ma length:sizeof(ma) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    // Re-populate pf_.xh if sh_down didn't preserve it (sh_down uses LinearOps' internal x_f16_scratch_,
                    // so pf_.xh is STILL intact, guaranteed!)
                    lin_.encode_moe_gu(enc, lw.exp_gate, lw.exp_up, lw.separate_up_exps,
                                       pf_.h, 0, xh_ffn, 0, pf_.moe_h, 0, buf_moe_plan_,
                                       T, K, NE, /*is_silu=*/true, /*tile_m=*/base_tile_m, /*max_act=*/0u);
                    lin_.encode_moe_dn(enc, lw.exp_down, pf_.moe_h, 0, pf_.moe_ye, 0, buf_moe_plan_,
                                       T, K, NE, /*tile_m=*/base_tile_m, /*max_act=*/0u);
                }

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_combine_shexp")];
                [enc setBuffer:(id<MTLBuffer>)pf_.moe_ye offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.rt_wts offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_shexp ? pf_.sh_y : buf_dummy_f32_) offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)(lw.has_shexp && lw.has_sh_gate_inp ? pf_.sh_sg : buf_dummy_f32_) offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)pf_.delta  offset:0 atIndex:4];
                [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((T * H + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Post-FFN Residual Add + Next Input Norm (or Final Output Norm)
            {
                const NormRef& next_norm = (il + 1 < n_layers_)
                    ? layers_[static_cast<size_t>(il + 1)].input_norm
                    : output_norm_;
                Q35RmsArgs ra{H, T, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_add_rmsnorm")];
                [enc setBuffer:(id<MTLBuffer>)pf_.x     offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pf_.delta offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)next_norm.buf offset:static_cast<NSUInteger>(next_norm.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)pf_.h     offset:0 atIndex:3];
                [enc setBytes:&ra length:sizeof(ra) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // LM Head on last token only
        if (need_logits || need_argmax) {
            const uint64_t x_off = static_cast<uint64_t>(T - 1u) * H * 4ull;
            lin_.encode_linear(enc, lm_head_, pf_.h, x_off, buf_logits_, 0, 1u);
            if (need_argmax) {
                Q35LogitArgs la{static_cast<uint32_t>(vocab_size_), 1u, 128u, 0.0f};
                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_part")];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_   offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
                [enc setBytes:&la length:sizeof(la) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_final")];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_   offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_   offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
                [enc setBytes:&la length:sizeof(la) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        ctx_.commit_and_wait(cb, "q35u_pf");
    }

    if (mtp_.loaded) {
        ingest_mtp_range(pf_.x, tokens, ntok, mtp_.has_last_x);
    }
    if (n_gdn_ > 0) gdn_hp_ = 1 - gdn_hp_;
    pos_ += ntok;
    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += ntok;
    }
}

const float* UniversalQwen35Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    prefill_cancelled_ = false;
    if (n_tokens <= 0) return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);

    static const bool kNoPf = [] {
        const char* e = std::getenv("RAWMETAL_Q35_NO_PF");
        return e && std::atoi(e) != 0;
    }();
    int max_chunk = kNoPf ? MAX_WIN : MAX_PF;
    if (is_moe_ && topk_ > 0) {
        max_chunk = std::min(max_chunk, 4096 / topk_);
    }

    int off = 0;
    while (off < n_tokens) {
        if (cancel_check_ && cancel_check_()) {
            prefill_cancelled_ = true;
            break;
        }
        const int rem = n_tokens - off;
        const int take = std::min(rem, max_chunk);
        const bool is_last = (off + take == n_tokens);
        const bool need_am = (is_last && out_argmax != nullptr);
        if (take <= MAX_WIN) {
            run_window(tokens + off, take, is_last, need_am, /*head_last_only=*/true,
                       /*commit_n=*/take, /*save_gdn=*/false, stats);
        } else {
            run_prefill_chunk(tokens + off, take, is_last, need_am, stats);
        }
        token_history_.insert(token_history_.end(), tokens + off, tokens + off + take);
        if (enable_pld_) suffix_cache_.push_session_tokens(tokens + off, static_cast<size_t>(take));
        off += take;
    }

    if (out_argmax && !prefill_cancelled_) {
        *out_argmax = static_cast<int>(static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents])[0]);
    }
    return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

EncodedImage UniversalQwen35Model::encode_image_url(const std::string& url, int max_edge) {
    if (!vision_ || !vision_->ready()) {
        throw std::runtime_error("UniversalQwen35Model: vision tower not available");
    }
    return vision_->encode_url(url, max_edge);
}

int UniversalQwen35Model::count_image_tokens_url(const std::string& url, int max_edge) const {
    if (!vision_ || !vision_->ready()) {
        throw std::runtime_error("UniversalQwen35Model: vision tower not available");
    }
    return vision_->count_image_tokens_url(url, max_edge);
}

const float* UniversalQwen35Model::forward_multimodal(
    const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
    int* out_argmax, StepStats* stats
) {
    if (images.empty() || !vision_ || !vision_->ready()) {
        return forward(tokens, n_tokens, out_argmax, stats);
    }
    prefill_cancelled_ = false;
    if (n_tokens <= 0) return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("UniversalQwen35: sequence exceeded max_seq_len");
    }

    bool any_img = false;
    for (int i = 0; i < n_tokens; ++i) {
        if (tokens[i] == image_token_id_) { any_img = true; break; }
    }
    if (!any_img) {
        return forward(tokens, n_tokens, out_argmax, stats);
    }

    static const bool kNoPf = [] {
        const char* e = std::getenv("RAWMETAL_Q35_NO_PF");
        return e && std::atoi(e) != 0;
    }();
    int max_chunk = kNoPf ? MAX_WIN : MAX_PF;
    if (is_moe_ && topk_ > 0) max_chunk = std::min(max_chunk, 4096 / topk_);

    const size_t H = static_cast<size_t>(n_embd_);
    std::vector<float> mm_emb;
    size_t img_idx = 0;
    int img_tok_off = 0;
    int off = 0;
    while (off < n_tokens) {
        if (cancel_check_ && cancel_check_()) {
            prefill_cancelled_ = true;
            break;
        }
        const int rem = n_tokens - off;
        const int take = std::min(rem, max_chunk);
        const bool is_last = (off + take == n_tokens);
        const bool need_am = (is_last && out_argmax != nullptr);

        bool chunk_has_img = false;
        for (int i = 0; i < take; ++i) {
            if (tokens[off + i] == image_token_id_) { chunk_has_img = true; break; }
        }
        const float* ov_ptr = nullptr;
        if (chunk_has_img) {
            mm_emb.resize(static_cast<size_t>(take) * H);
            for (int i = 0; i < take; ++i) {
                float* dst = mm_emb.data() + static_cast<size_t>(i) * H;
                if (tokens[off + i] == image_token_id_) {
                    while (img_idx < images.size() && img_tok_off >= images[img_idx].num_tokens()) {
                        ++img_idx;
                        img_tok_off = 0;
                    }
                    if (img_idx >= images.size()) {
                        throw std::runtime_error("UniversalQwen35::forward_multimodal: more image tokens than EncodedImages");
                    }
                    const auto& img = images[img_idx];
                    const size_t need = static_cast<size_t>(img_tok_off + 1) * H;
                    if (!img.embeddings_data() || img.embeddings_size() < need) {
                        throw std::runtime_error("UniversalQwen35::forward_multimodal: EncodedImage embedding buffer mismatch");
                    }
                    std::memcpy(dst, img.embeddings_data() + static_cast<size_t>(img_tok_off) * H, H * sizeof(float));
                    ++img_tok_off;
                } else {
                    const uint32_t tok = static_cast<uint32_t>(std::clamp(tokens[off + i], 0, vocab_size_ - 1));
                    dequantize_linear_row(tok_embd_, tok, dst);
                }
            }
            ov_ptr = mm_emb.data();
        }

        if (take <= MAX_WIN) {
            run_window(tokens + off, take, is_last, need_am, /*head_last_only=*/true,
                       /*commit_n=*/take, /*save_gdn=*/false, stats, ov_ptr);
        } else {
            run_prefill_chunk(tokens + off, take, is_last, need_am, stats, ov_ptr);
        }
        token_history_.insert(token_history_.end(), tokens + off, tokens + off + take);
        if (enable_pld_) suffix_cache_.push_session_tokens(tokens + off, static_cast<size_t>(take));
        off += take;
    }

    if (out_argmax && !prefill_cancelled_) {
        *out_argmax = static_cast<int>(static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents])[0]);
    }
    return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int UniversalQwen35Model::run_mtp_step(id hid_buf, uint64_t hid_off, int next_tok, int kv_pos, bool need_argmax,
                                       id out_hid_buf, uint64_t out_hid_off) {
    const uint32_t H = static_cast<uint32_t>(n_embd_);
    const uint32_t tok = static_cast<uint32_t>(std::clamp(next_tok, 0, vocab_size_ - 1));
    dequantize_linear_row(tok_embd_, tok, static_cast<float*>([(id<MTLBuffer>)mtp_.buf_emb contents]));

    const LayerWeights& lw = mtp_.layer;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Pre-FC RMSNorm on embedding & previous hidden state -> mtp_.buf_concat [2*H]
        Q35RmsArgs ra{H, 1u, rms_eps_, 1.0f, 1u, 0u, 0u, 0u};
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_rmsnorm")];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_emb offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)mtp_.pre_fc_norm_emb.buf offset:static_cast<NSUInteger>(mtp_.pre_fc_norm_emb.offset) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_concat offset:0 atIndex:2];
        [enc setBytes:&ra length:sizeof(ra) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setBuffer:(id<MTLBuffer>)hid_buf offset:static_cast<NSUInteger>(hid_off) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)mtp_.pre_fc_norm_hid.buf offset:static_cast<NSUInteger>(mtp_.pre_fc_norm_hid.offset) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_concat offset:static_cast<NSUInteger>(H * 4u) atIndex:2];
        [enc setBytes:&ra length:sizeof(ra) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. mtp.fc -> mtp_.buf_x [H], input_layernorm -> mtp_.buf_h [H]
        lin_.encode_linear(enc, mtp_.fc, mtp_.buf_concat, 0, mtp_.buf_x, 0, 1u);
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_rmsnorm")];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_x offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buf offset:static_cast<NSUInteger>(lw.input_norm.offset) atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_h offset:0 atIndex:2];
        [enc setBytes:&ra length:sizeof(ra) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 3. Full attention layer using mtp_.kv at kv_pos
        lin_.encode_linear(enc, lw.q_proj, mtp_.buf_h, 0, buf_qfull_, 0, 1u);
        lin_.encode_linear(enc, lw.k_proj, mtp_.buf_h, 0, buf_k_,     0, 1u);
        lin_.encode_linear(enc, lw.v_proj, mtp_.buf_h, 0, buf_v_,     0, 1u);

        Q35QkvArgs qa{
            static_cast<uint32_t>(kv_pos), 1u,
            static_cast<uint32_t>(n_head_), static_cast<uint32_t>(n_head_kv_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rope_dim_),
            static_cast<uint32_t>(max_seq_len_), 0u, 1u, 1u,
            static_cast<uint32_t>(kv_bits_), rms_eps_, 0u, 0u, 0u, 0u
        };
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_qkv_prep_kv")];
        [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_k_     offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_v_     offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.q_norm.buf offset:static_cast<NSUInteger>(lw.q_norm.offset) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.k_norm.buf offset:static_cast<NSUInteger>(lw.k_norm.offset) atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_inv_freq_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_q_rot_    offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)mtp_.kv.k offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)mtp_.kv.v offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? mtp_.kv.ksc : buf_dummy_f32_) offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? mtp_.kv.vsc : buf_dummy_f32_) offset:0 atIndex:10];
        [enc setBytes:&qa length:sizeof(qa) atIndex:11];
        [enc setBuffer:(id<MTLBuffer>)buf_q_gate_ offset:0 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const uint32_t eff_len = static_cast<uint32_t>(kv_pos + 1);
        uint32_t n_parts = (eff_len > 128u) ? std::clamp((64u + static_cast<uint32_t>(n_head_) - 1u) / std::max(1u, static_cast<uint32_t>(n_head_)), 1u, 32u) : 1u;
        n_parts = std::min(n_parts, std::max(1u, (eff_len + 31u) / 32u));
        const uint32_t part_size = (eff_len + n_parts - 1u) / n_parts;
        Q35AttnArgs aa{
            static_cast<uint32_t>(kv_pos), 1u,
            static_cast<uint32_t>(n_head_), static_cast<uint32_t>(n_head_kv_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(max_seq_len_),
            0u, 0u, static_cast<uint32_t>(kv_bits_), n_parts, part_size, 0u
        };
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_decode_part")];
        [enc setBuffer:(id<MTLBuffer>)buf_q_rot_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)mtp_.kv.k offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)mtp_.kv.v offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? mtp_.kv.ksc : buf_dummy_f32_) offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)(kv_bits_ == 8 ? mtp_.kv.vsc : buf_dummy_f32_) offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_attn_po_  offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_attn_pml_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_attn_y_   offset:0 atIndex:7];
        [enc setBytes:&aa length:sizeof(aa) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_parts, static_cast<NSUInteger>(n_head_), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (n_parts > 1u) {
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_attn_decode_merge")];
            [enc setBuffer:(id<MTLBuffer>)buf_attn_po_  offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_attn_pml_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_attn_y_   offset:0 atIndex:2];
            [enc setBytes:&aa length:sizeof(aa) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        const uint32_t q_elems = static_cast<uint32_t>(n_head_ * head_dim_);
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_attn_gate_mul")];
        [enc setBuffer:(id<MTLBuffer>)buf_attn_y_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_q_gate_ offset:0 atIndex:1];
        [enc setBytes:&q_elems length:sizeof(q_elems) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((q_elems + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        lin_.encode_linear(enc, lw.o_proj, buf_attn_y_, 0, buf_delta_, 0, 1u);

        // Residual + post-attention norm
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_add_rmsnorm")];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_x  offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_delta_  offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buf offset:static_cast<NSUInteger>(lw.post_attn_norm.offset) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_h  offset:0 atIndex:3];
        [enc setBytes:&ra length:sizeof(ra) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. MLP or MoE
        if (!lw.is_moe) {
            lin_.encode_fused_gu1(enc, lw.ffn_gate, lw.ffn_up, mtp_.buf_h, 0, buf_ffn_mid_, 0,
                                  /*is_silu=*/true, buf_ffn_gate_, buf_ffn_up_);
            lin_.encode_linear(enc, lw.ffn_down, buf_ffn_mid_, 0, buf_delta_, 0, 1u);
        } else {
            const uint32_t FF = static_cast<uint32_t>(n_ff_exp_);
            const uint32_t K  = static_cast<uint32_t>(topk_);
            const uint32_t NE = static_cast<uint32_t>(n_expert_);
            lin_.encode_linear(enc, lw.router_w, mtp_.buf_h, 0, buf_rt_logits_, 0, 1u);
            if (lw.has_shexp) {
                if (lw.has_sh_gate_inp) lin_.encode_linear(enc, lw.sh_gate_inp, mtp_.buf_h, 0, buf_sh_sg_, 0, 1u);
                lin_.encode_fused_gu1(enc, lw.sh_gate, lw.sh_up, mtp_.buf_h, 0, buf_sh_mid_, 0,
                                      /*is_silu=*/true, buf_sh_gate_, buf_sh_up_);
                lin_.encode_linear(enc, lw.sh_down, buf_sh_mid_, 0, buf_sh_y_, 0, 1u);
            }
            Q35MoeArgs ma{};
            ma.n_embd = H; ma.n_ff_exp = FF; ma.n_tok = 1u; ma.topk = K; ma.n_expert = NE;
            ma.gx_gu = (FF + 15u) / 16u; ma.gx_dn = (H + 31u) / 32u;
            ma.separate_up = lw.separate_up_exps ? 1u : 0u;
            ma.tile_m = (1u << 16);
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_route_topk")];
            [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_f32_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_    offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_    offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_  offset:0 atIndex:4];
            [enc setBytes:&ma length:sizeof(ma) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            lin_.encode_moe_gu(enc, lw.exp_gate, lw.exp_up, lw.separate_up_exps,
                               mtp_.buf_h, 0, nil, 0, buf_moe_h_, 0, buf_moe_plan_,
                               1u, K, NE, /*is_silu=*/true, /*tile_m=*/0u, /*max_act=*/K);
            lin_.encode_moe_dn(enc, lw.exp_down, buf_moe_h_, 0, buf_moe_ye_, 0, buf_moe_plan_,
                               1u, K, NE, /*tile_m=*/0u, /*max_act=*/K);
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_combine_shexp")];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)(lw.has_shexp ? buf_sh_y_ : buf_dummy_f32_) offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)(lw.has_shexp && lw.has_sh_gate_inp ? buf_sh_sg_ : buf_dummy_f32_) offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_delta_  offset:0 atIndex:4];
            [enc setBytes:&ma length:sizeof(ma) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((H + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 5. Post-FFN Residual + mtp.norm -> mtp_.buf_h
        [enc setComputePipelineState:ctx_.pipeline("gemma4", "q35_add_rmsnorm")];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_x  offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_delta_  offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)mtp_.norm.buf offset:static_cast<NSUInteger>(mtp_.norm.offset) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)mtp_.buf_h  offset:0 atIndex:3];
        [enc setBytes:&ra length:sizeof(ra) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (need_argmax) {
            lin_.encode_linear(enc, lm_head_, mtp_.buf_h, 0, buf_logits_, 0, 1u);
            Q35LogitArgs la{static_cast<uint32_t>(vocab_size_), 1u, 128u, 0.0f};
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_part")];
            [enc setBuffer:(id<MTLBuffer>)buf_logits_   offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
            [enc setBytes:&la length:sizeof(la) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_argmax_final")];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_   offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_   offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
            [enc setBytes:&la length:sizeof(la) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        if (out_hid_buf != nil) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)mtp_.buf_x sourceOffset:0
                        toBuffer:(id<MTLBuffer>)out_hid_buf destinationOffset:static_cast<NSUInteger>(out_hid_off)
                            size:static_cast<size_t>(H) * 4u];
            [blit endEncoding];
        }
        ctx_.commit_and_wait(cb, "q35u_mtp_step");
    }
    return need_argmax
        ? static_cast<int>(static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents])[0])
        : -1;
}

void UniversalQwen35Model::ingest_mtp_range(id x_buf, const int* tokens, int ntok, bool had_prev_last_x) {
    if (!mtp_.loaded || ntok <= 0) return;
    const uint64_t row_b = static_cast<uint64_t>(n_embd_) * 4ull;
    if (had_prev_last_x && mtp_.pos < max_seq_len_) {
        run_mtp_step(mtp_.buf_last_x, 0, tokens[0], mtp_.pos++, /*need_argmax=*/false);
    }
    for (int t = 1; t < ntok && mtp_.pos < max_seq_len_; ++t) {
        run_mtp_step(x_buf, static_cast<uint64_t>(t - 1) * row_b, tokens[t], mtp_.pos++, /*need_argmax=*/false);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:(id<MTLBuffer>)x_buf sourceOffset:static_cast<NSUInteger>(static_cast<uint64_t>(ntok - 1) * row_b)
                    toBuffer:(id<MTLBuffer>)mtp_.buf_last_x destinationOffset:0 size:static_cast<size_t>(row_b)];
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "q35u_mtp_save_last");
    }
    mtp_.has_last_x = true;
}

int UniversalQwen35Model::forward_greedy(int token, StepStats* stats) {
    int am = 0;
    (void)forward(&token, 1, &am, stats);
    return am;
}

void UniversalQwen35Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    out_tokens.clear();
    const bool can_pld = enable_pld_;
    const bool can_mtp = mtp_.loaded && mtp_.has_last_x && (mtp_.pos == pos_ - 1);
    if ((!can_pld && !can_mtp) || pos_ + 2 > max_seq_len_) {
        out_tokens.push_back(forward_greedy(anchor_token, stats));
        return;
    }
    int cap = std::min(MAX_WIN - 1, max_seq_len_ - pos_ - 1);
    if (max_spec_tokens_ > 0) cap = std::min(cap, std::max(0, max_spec_tokens_ - 1));
    if (cap < 1) {
        out_tokens.push_back(forward_greedy(anchor_token, stats));
        return;
    }

    int win_toks[MAX_WIN];
    win_toks[0] = anchor_token;
    int nd = 0;
    bool from_pld = false;
    SuffixResult sr{};
    if (can_pld && cap >= 2) {
        sr = suffix_cache_.lookup(token_history_, anchor_token, -1, cap, pld_cursor_, pld_cursor_sess_);
        const int min_match = is_moe_ ? 4 : 3;
        if (sr.n_branches > 0 && sr.b[0].match_len >= min_match && sr.b[0].cont_len >= 2) {
            nd = std::min(cap, sr.b[0].cont_len);
            for (int i = 0; i < nd; ++i) win_toks[i + 1] = sr.b[0].cont[i];
            from_pld = true;
        }
    }
    if (!from_pld && can_mtp) {
        pld_cursor_ = -1;
        nd = std::min(cap, mtp_depth_);
        int p_cur = mtp_.pos;
        id cur_h = mtp_.buf_last_x;
        int cur_t = anchor_token;
        for (int k = 0; k < nd; ++k) {
            int dt = run_mtp_step(cur_h, 0, cur_t, p_cur++, /*need_argmax=*/true);
            win_toks[k + 1] = dt;
            cur_h = mtp_.buf_x;
            cur_t = dt;
        }
    }
    if (nd <= 0) {
        pld_cursor_ = -1;
        out_tokens.push_back(forward_greedy(anchor_token, stats));
        return;
    }

    const int M = 1 + nd;
    run_window(win_toks, M, /*need_logits=*/false, /*need_argmax=*/true,
               /*head_last_only=*/false, /*commit_n=*/0, /*save_gdn=*/(n_gdn_ > 0), stats);

    const int32_t* argmaxes = static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
    int n_acc = 0;
    for (int i = 0; i < M; ++i) {
        const int pred = static_cast<int>(argmaxes[i]);
        out_tokens.push_back(pred);
        if (i < nd && pred == win_toks[i + 1]) ++n_acc;
        else break;
    }

    const int n_keep = n_acc + 1;
    if (n_gdn_ > 0) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gdn_commit_saved(enc, n_keep);
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "q35u_spec_commit");
        }
    }
    if (mtp_.loaded) {
        if (from_pld) {
            ingest_mtp_range(mtp_.buf_ver_x, win_toks, n_keep, mtp_.has_last_x);
        } else {
            // Slot mtp_.pos already holds exact (buf_last_x, anchor_token); advance +1 and re-ingest accepted tokens with exact target hidden states!
            ++mtp_.pos;
            const uint64_t row_b = static_cast<uint64_t>(n_embd_) * 4ull;
            for (int t = 1; t < n_keep && mtp_.pos < max_seq_len_; ++t) {
                run_mtp_step(mtp_.buf_ver_x, static_cast<uint64_t>(t - 1) * row_b, win_toks[t], mtp_.pos++, /*need_argmax=*/false);
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_.buf_ver_x sourceOffset:static_cast<NSUInteger>(static_cast<uint64_t>(n_keep - 1) * row_b)
                            toBuffer:(id<MTLBuffer>)mtp_.buf_last_x destinationOffset:0 size:static_cast<size_t>(row_b)];
                [blit endEncoding];
                ctx_.commit_and_wait(cb, "q35u_mtp_sync");
            }
            mtp_.has_last_x = true;
        }
    }
    pos_ += n_keep;
    token_history_.insert(token_history_.end(), win_toks, win_toks + n_keep);
    if (enable_pld_) suffix_cache_.push_session_tokens(win_toks, static_cast<size_t>(n_keep));
    if (from_pld && n_acc > 0 && sr.b[0].best_pos >= 0) {
        pld_cursor_ = sr.b[0].best_pos + n_acc;
        pld_cursor_sess_ = sr.b[0].from_session;
    } else {
        pld_cursor_ = -1;
    }
    if (stats) {
        stats->mtp_drafted += nd;
        stats->mtp_accepted += n_acc;
        if (from_pld) stats->pld_hits += n_acc;
    }
}

void UniversalQwen35Model::forward_mtp_sampled(int anchor_token, Sampler& sampler,
                                               std::vector<int>& out_tokens, StepStats* stats) {
    out_tokens.clear();
    if (sampler.is_greedy()) {
        forward_mtp_greedy(anchor_token, out_tokens, stats);
        return;
    }
    if (!enable_pld_ || pos_ + 2 > max_seq_len_) {
        const float* logits = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(logits, vocab_size_));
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
        const float* logits = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(logits, vocab_size_));
        return;
    }

    const int nd = std::min(cap, sr.b[0].cont_len);
    int win_toks[MAX_WIN];
    win_toks[0] = anchor_token;
    for (int i = 0; i < nd; ++i) win_toks[i + 1] = sr.b[0].cont[i];
    const int M = 1 + nd;

    run_window(win_toks, M, /*need_logits=*/true, /*need_argmax=*/false,
               /*head_last_only=*/false, /*commit_n=*/0, /*save_gdn=*/(n_gdn_ > 0), stats);

    const float* logits = static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    int n_acc = 0;
    for (int i = 0; i < M; ++i) {
        const float* row = logits + static_cast<size_t>(i) * static_cast<size_t>(vocab_size_);
        const int sampled = sampler.sample(row, vocab_size_);
        out_tokens.push_back(sampled);
        if (i < nd && sampled == win_toks[i + 1]) ++n_acc;
        else break;
    }

    const int n_keep = n_acc + 1;
    if (n_gdn_ > 0) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gdn_commit_saved(enc, n_keep);
            [enc endEncoding];
            ctx_.commit_and_wait(cb, "q35u_pld_commit");
        }
    }
    if (mtp_.loaded) {
        ingest_mtp_range(mtp_.buf_ver_x, win_toks, n_keep, mtp_.has_last_x);
    }
    pos_ += n_keep;
    token_history_.insert(token_history_.end(), win_toks, win_toks + n_keep);
    suffix_cache_.push_session_tokens(win_toks, static_cast<size_t>(n_keep));
    if (n_acc > 0 && sr.b[0].best_pos >= 0) {
        pld_cursor_ = sr.b[0].best_pos + n_acc;
        pld_cursor_sess_ = sr.b[0].from_session;
    } else {
        pld_cursor_ = -1;
    }
    if (stats) {
        stats->mtp_drafted += nd;
        stats->mtp_accepted += n_acc;
        stats->pld_hits += n_acc;
    }
}

size_t UniversalQwen35Model::compute_state_blob_bytes(int p) const {
    const size_t gdn_st_b = 128u * static_cast<size_t>(ssm_v_heads_) * 128u * (gdn_bf16_ ? 2u : 4u);
    const size_t conv_b   = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_head_dim_) * 3u * 4u;
    const size_t kv_row_b = static_cast<size_t>(n_head_kv_ * head_dim_) * (kv_bits_ == 16 ? 2u : 1u);
    const size_t sc_row_b = (kv_bits_ == 8) ? (static_cast<size_t>(n_head_kv_ * (head_dim_ / 32)) * 2u) : 0u;
    const size_t fa_kv_b  = static_cast<size_t>(p) * kv_row_b;
    const size_t fa_sc_b  = static_cast<size_t>(p) * sc_row_b;
    return static_cast<size_t>(n_gdn_) * (gdn_st_b + conv_b) +
           static_cast<size_t>(n_fa_) * (2u * fa_kv_b + 2u * fa_sc_b);
}

void UniversalQwen35Model::encode_state_blit(id blit_id, id flat_buf, size_t base_off, int p, bool to_flat) const {
    id<MTLBlitCommandEncoder> blit = (id<MTLBlitCommandEncoder>)blit_id;
    const size_t gdn_st_b = 128u * static_cast<size_t>(ssm_v_heads_) * 128u * (gdn_bf16_ ? 2u : 4u);
    const size_t conv_b   = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_head_dim_) * 3u * 4u;
    const size_t kv_row_b = static_cast<size_t>(n_head_kv_ * head_dim_) * (kv_bits_ == 16 ? 2u : 1u);
    const size_t sc_row_b = (kv_bits_ == 8) ? (static_cast<size_t>(n_head_kv_ * (head_dim_ / 32)) * 2u) : 0u;
    const size_t fa_kv_b  = static_cast<size_t>(p) * kv_row_b;
    const size_t fa_sc_b  = static_cast<size_t>(p) * sc_row_b;

    size_t off = base_off;
    for (int i = 0; i < n_gdn_; ++i) {
        if (to_flat) {
            [blit copyFromBuffer:(id<MTLBuffer>)buf_gdn_state_[static_cast<size_t>(i)] sourceOffset:0
                        toBuffer:(id<MTLBuffer>)flat_buf destinationOffset:off size:gdn_st_b];
            off += gdn_st_b;
            [blit copyFromBuffer:(id<MTLBuffer>)buf_gdn_hist_[gdn_hp_][static_cast<size_t>(i)] sourceOffset:0
                        toBuffer:(id<MTLBuffer>)flat_buf destinationOffset:off size:conv_b];
            off += conv_b;
        } else {
            [blit copyFromBuffer:(id<MTLBuffer>)flat_buf sourceOffset:off
                        toBuffer:(id<MTLBuffer>)buf_gdn_state_[static_cast<size_t>(i)] destinationOffset:0 size:gdn_st_b];
            off += gdn_st_b;
            [blit copyFromBuffer:(id<MTLBuffer>)flat_buf sourceOffset:off
                        toBuffer:(id<MTLBuffer>)buf_gdn_hist_[0][static_cast<size_t>(i)] destinationOffset:0 size:conv_b];
            off += conv_b;
        }
    }
    for (int i = 0; i < n_fa_; ++i) {
        const KvLayerBuf& kv = kv_[static_cast<size_t>(i)];
        if (to_flat) {
            [blit copyFromBuffer:(id<MTLBuffer>)kv.k sourceOffset:0 toBuffer:(id<MTLBuffer>)flat_buf destinationOffset:off size:fa_kv_b];
            off += fa_kv_b;
            [blit copyFromBuffer:(id<MTLBuffer>)kv.v sourceOffset:0 toBuffer:(id<MTLBuffer>)flat_buf destinationOffset:off size:fa_kv_b];
            off += fa_kv_b;
            if (fa_sc_b > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)kv.ksc sourceOffset:0 toBuffer:(id<MTLBuffer>)flat_buf destinationOffset:off size:fa_sc_b];
                off += fa_sc_b;
                [blit copyFromBuffer:(id<MTLBuffer>)kv.vsc sourceOffset:0 toBuffer:(id<MTLBuffer>)flat_buf destinationOffset:off size:fa_sc_b];
                off += fa_sc_b;
            }
        } else {
            [blit copyFromBuffer:(id<MTLBuffer>)flat_buf sourceOffset:off toBuffer:(id<MTLBuffer>)kv.k destinationOffset:0 size:fa_kv_b];
            off += fa_kv_b;
            [blit copyFromBuffer:(id<MTLBuffer>)flat_buf sourceOffset:off toBuffer:(id<MTLBuffer>)kv.v destinationOffset:0 size:fa_kv_b];
            off += fa_kv_b;
            if (fa_sc_b > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)flat_buf sourceOffset:off toBuffer:(id<MTLBuffer>)kv.ksc destinationOffset:0 size:fa_sc_b];
                off += fa_sc_b;
                [blit copyFromBuffer:(id<MTLBuffer>)flat_buf sourceOffset:off toBuffer:(id<MTLBuffer>)kv.vsc destinationOffset:0 size:fa_sc_b];
                off += fa_sc_b;
            }
        }
    }
}

bool UniversalQwen35Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
    const size_t blob_bytes = compute_state_blob_bytes(pos_);
    if (blob_bytes == 0) return false;
    const size_t payload_bytes = sizeof(Q35uStateHeader) + blob_bytes;

    id staging = ctx_.alloc_shared_uninit(payload_bytes);
    uint8_t* ptr = static_cast<uint8_t*>([(id<MTLBuffer>)staging contents]);
    Q35uStateHeader sh{};
    std::memcpy(sh.magic, "Q35U01\0\0", 8);
    sh.n_layers    = static_cast<uint32_t>(n_layers_);
    sh.n_gdn       = static_cast<uint32_t>(n_gdn_);
    sh.n_fa        = static_cast<uint32_t>(n_fa_);
    sh.n_embd      = static_cast<uint32_t>(n_embd_);
    sh.ssm_k_heads = static_cast<uint32_t>(ssm_k_heads_);
    sh.ssm_v_heads = static_cast<uint32_t>(ssm_v_heads_);
    sh.n_head_kv   = static_cast<uint32_t>(n_head_kv_);
    sh.head_dim    = static_cast<uint32_t>(head_dim_);
    sh.kv_bits     = static_cast<uint32_t>(kv_bits_);
    sh.gdn_bf16    = gdn_bf16_ ? 1u : 0u;
    sh.pos         = static_cast<uint32_t>(pos_);
    std::memcpy(ptr, &sh, sizeof(sh));

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_blit(blit, staging, sizeof(Q35uStateHeader), pos_, /*to_flat=*/true);
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "q35u_disk_save");
    }

    PrefixCacheHeader hdr{};
    std::memcpy(hdr.magic, "MICACHE3", 8);
    hdr.model_hash  = compute_model_hash(info_);
    hdr.pos         = static_cast<uint32_t>(pos_);
    hdr.reserved    = MICACHE_FLAG_ALIGNED16;
    hdr.state_bytes = static_cast<uint64_t>(payload_bytes);

    MultimodalCacheMeta meta{0, 0u};
    MicacheV3Ext v3_ext{};
    v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;
    const size_t tok_bytes = tokens.size() * sizeof(int);
    v3_ext.payload_hash = compute_micache_v3_hash(
        hdr, v3_ext, tokens.data(), tok_bytes, meta, nullptr, 0, ptr, payload_bytes);

    const uint64_t pre_pad = sizeof(hdr) + tok_bytes + sizeof(meta) + sizeof(v3_ext);
    const uint64_t pad_bytes = micache_align16(pre_pad) - pre_pad;
    static const uint8_t zeros[16] = {};

    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    std::FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(&hdr, 1, sizeof(hdr), f) == sizeof(hdr)) &&
              (std::fwrite(tokens.data(), 1, tok_bytes, f) == tok_bytes) &&
              (std::fwrite(&meta, 1, sizeof(meta), f) == sizeof(meta)) &&
              (std::fwrite(&v3_ext, 1, sizeof(v3_ext), f) == sizeof(v3_ext)) &&
              (pad_bytes == 0 || std::fwrite(zeros, 1, static_cast<size_t>(pad_bytes), f) == pad_bytes) &&
              (std::fwrite(ptr, 1, payload_bytes, f) == payload_bytes) &&
              (std::fflush(f) == 0);
    std::fclose(f);
    if (!ok || std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool UniversalQwen35Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    struct stat st{};
    if (::fstat(::fileno(f), &st) != 0 || st.st_size < static_cast<off_t>(sizeof(PrefixCacheHeader))) {
        std::fclose(f);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    PrefixCacheHeader hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) { std::fclose(f); return false; }
    if (!is_micache_v3(hdr) || hdr.model_hash != compute_model_hash(info_)) { std::fclose(f); return false; }
    if (hdr.pos == 0 || static_cast<int>(hdr.pos) > max_seq_len_) { std::fclose(f); return false; }

    const uint64_t tok_bytes = static_cast<uint64_t>(hdr.pos) * sizeof(int);
    uint64_t cursor = sizeof(hdr) + tok_bytes + sizeof(MultimodalCacheMeta) + sizeof(MicacheV3Ext);
    if (cursor > fsz) { std::fclose(f); return false; }

    std::vector<int> tokens(hdr.pos);
    MultimodalCacheMeta meta{};
    MicacheV3Ext v3_ext{};
    if (std::fread(tokens.data(), 1, static_cast<size_t>(tok_bytes), f) != tok_bytes ||
        std::fread(&meta, 1, sizeof(meta), f) != sizeof(meta) ||
        std::fread(&v3_ext, 1, sizeof(v3_ext), f) != sizeof(v3_ext)) {
        std::fclose(f);
        return false;
    }
    if (meta.num_images != 0u || (v3_ext.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) {
        std::fclose(f);
        return false;
    }
    const uint64_t aligned_off = micache_align16(cursor);
    if (aligned_off > fsz || hdr.state_bytes != fsz - aligned_off || hdr.state_bytes < sizeof(Q35uStateHeader)) {
        std::fclose(f);
        return false;
    }
    if (aligned_off > cursor && std::fseek(f, static_cast<long>(aligned_off), SEEK_SET) != 0) {
        std::fclose(f);
        return false;
    }
    const size_t payload_bytes = static_cast<size_t>(hdr.state_bytes);
    id staging = ctx_.alloc_shared_uninit(payload_bytes);
    uint8_t* ptr = static_cast<uint8_t*>([(id<MTLBuffer>)staging contents]);
    if (std::fread(ptr, 1, payload_bytes, f) != payload_bytes) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);

    const uint64_t check = compute_micache_v3_hash(
        hdr, v3_ext, tokens.data(), static_cast<size_t>(tok_bytes), meta, nullptr, 0, ptr, payload_bytes);
    if (check != v3_ext.payload_hash) return false;

    Q35uStateHeader sh{};
    std::memcpy(&sh, ptr, sizeof(sh));
    if (std::memcmp(sh.magic, "Q35U01\0\0", 8) != 0 ||
        static_cast<int>(sh.n_layers) != n_layers_ ||
        static_cast<int>(sh.n_gdn) != n_gdn_ ||
        static_cast<int>(sh.n_fa) != n_fa_ ||
        static_cast<int>(sh.n_embd) != n_embd_ ||
        static_cast<int>(sh.ssm_k_heads) != ssm_k_heads_ ||
        static_cast<int>(sh.ssm_v_heads) != ssm_v_heads_ ||
        static_cast<int>(sh.n_head_kv) != n_head_kv_ ||
        static_cast<int>(sh.head_dim) != head_dim_ ||
        static_cast<int>(sh.kv_bits) != kv_bits_ ||
        sh.gdn_bf16 != (gdn_bf16_ ? 1u : 0u) ||
        sh.pos != hdr.pos ||
        sizeof(Q35uStateHeader) + compute_state_blob_bytes(static_cast<int>(sh.pos)) != payload_bytes) {
        return false;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_blit(blit, staging, sizeof(Q35uStateHeader), static_cast<int>(sh.pos), /*to_flat=*/false);
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "q35u_disk_load");
    }

    gdn_hp_ = 0;
    pos_ = static_cast<int>(sh.pos);
    mtp_.pos = 0;
    mtp_.has_last_x = false;
    pld_cursor_ = -1;
    pld_cursor_sess_ = false;
    token_history_ = tokens;
    suffix_cache_.begin_turn();
    if (enable_pld_ && !token_history_.empty()) {
        suffix_cache_.push_session_tokens(token_history_.data(), token_history_.size());
    }
    out_tokens = std::move(tokens);
    return true;
}

bool UniversalQwen35Model::save_ram_snapshot(const std::vector<int>& tokens,
                                             const std::vector<uint64_t>& image_hashes,
                                             int pin_priority) {
    if (pos_ <= 0 || tokens.size() != static_cast<size_t>(pos_)) return false;
    const size_t total_b = compute_state_blob_bytes(pos_);
    if (total_b == 0) return false;

    int slot = -1;
    for (size_t i = 0; i < MAX_RAM_SNAPSHOTS; ++i) {
        if (ram_snaps_[i].valid && ram_snaps_[i].tokens == tokens && ram_snaps_[i].image_hashes == image_hashes) {
            slot = static_cast<int>(i);
            break;
        }
    }
    if (slot < 0) {
        for (size_t i = 0; i < MAX_RAM_SNAPSHOTS; ++i) {
            if (!ram_snaps_[i].valid) { slot = static_cast<int>(i); break; }
        }
    }
    if (slot < 0) {
        slot = 0;
        for (size_t i = 1; i < MAX_RAM_SNAPSHOTS; ++i) {
            if (ram_snaps_[i].pin_priority < ram_snaps_[slot].pin_priority ||
                (ram_snaps_[i].pin_priority == ram_snaps_[slot].pin_priority &&
                 ram_snaps_[i].last_used_seq < ram_snaps_[slot].last_used_seq)) {
                slot = static_cast<int>(i);
            }
        }
    }

    RamSnapshot& s = ram_snaps_[slot];
    if (s.save_cb != nil) {
        [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
        s.save_cb = nil;
    }
    s.state_buf = ctx_.alloc_private(total_b);
    s.tokens = tokens;
    s.image_hashes = image_hashes;
    s.position = pos_;
    s.pin_priority = pin_priority;
    s.last_used_seq = ++ram_snap_seq_;
    s.valid = true;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_blit(blit, s.state_buf, 0, pos_, /*to_flat=*/true);
        [blit endEncoding];
        [cb commit];
        s.save_cb = cb;
    }
    return true;
}

int UniversalQwen35Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                                    std::vector<int>& out_tokens,
                                                    const std::vector<uint64_t>& target_image_hashes,
                                                    std::vector<uint64_t>* out_image_hashes) {
    if (out_image_hashes) out_image_hashes->clear();
    int best = -1;
    int best_len = 0;
    for (size_t i = 0; i < MAX_RAM_SNAPSHOTS; ++i) {
        const RamSnapshot& s = ram_snaps_[i];
        if (!s.valid || s.position <= 0) continue;
        if (s.tokens.size() > target_tokens.size()) continue;
        if (s.image_hashes.size() > target_image_hashes.size()) continue;
        if (!std::equal(s.image_hashes.begin(), s.image_hashes.end(), target_image_hashes.begin())) continue;
        if (std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) {
            if (s.position > best_len) {
                best_len = s.position;
                best = static_cast<int>(i);
            }
        }
    }
    if (best < 0) return 0;

    RamSnapshot& s = ram_snaps_[best];
    if (s.save_cb != nil) {
        [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
        if ([(id<MTLCommandBuffer>)s.save_cb status] == MTLCommandBufferStatusError) {
            s.save_cb = nil;
            s.valid = false;
            return 0;
        }
        s.save_cb = nil;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        encode_state_blit(blit, s.state_buf, 0, s.position, /*to_flat=*/false);
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "q35u_restore");
    }

    gdn_hp_ = 0;
    pos_ = s.position;
    mtp_.pos = 0;
    mtp_.has_last_x = false;
    pld_cursor_ = -1;
    pld_cursor_sess_ = false;
    token_history_ = s.tokens;
    out_tokens = s.tokens;
    if (out_image_hashes) *out_image_hashes = s.image_hashes;
    s.last_used_seq = ++ram_snap_seq_;
    suffix_cache_.begin_turn();
    if (enable_pld_ && !token_history_.empty()) {
        suffix_cache_.push_session_tokens(token_history_.data(), token_history_.size());
    }
    return pos_;
}

void UniversalQwen35Model::clear_ram_snapshots() {
    for (auto& s : ram_snaps_) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
        s.state_buf = nil;
        s.tokens.clear();
        s.position = 0;
        s.valid = false;
    }
}

} // namespace mi
