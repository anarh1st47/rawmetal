#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "universal_llm.hpp"
#include "prefix_cache.hpp"
#include "json.hpp"
#include "ollama_loader.hpp"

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
#include <unistd.h>

namespace mi {

bool is_universal_llm_arch(const std::string& a) {
    return a == "llama" || a == "llama4" || a == "llama4_text" ||
           a == "qwen2" || a == "qwen2moe" || a == "qwen2_moe" ||
           a == "qwen3" || a == "qwen3moe" || a == "qwen3_moe" ||
           a == "mistral" || a == "mixtral" || a == "ministral" ||
           a == "deepseek_v2" || a == "deepseek_v3" || a == "deepseek2" ||
           a == "glm4" || a == "glm4moe" || a == "glm4_moe" ||
           a == "gemma2" || a == "gemma3" || a == "gemma3_text";
}

namespace {

constexpr uint32_t kPlanUints = 90120u; // matches G4_P_* 8192-work-item + 32768-pair plan

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}

inline uint32_t fnv1a_u32(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) { h ^= c; h *= 16777619u; }
    return h;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

void decode_tv_to_f32(const TensorView& tv, float* dst, bool add_one = false) {
    const size_t n = static_cast<size_t>(tv.numel());
    const uint8_t* p = static_cast<const uint8_t*>([(id<MTLBuffer>)tv.buffer contents]) + tv.offset;
    if (tv.dtype == DType::F32) {
        std::memcpy(dst, p, n * sizeof(float));
    } else if (tv.dtype == DType::BF16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(p);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(s[i]);
    } else if (tv.dtype == DType::F16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(p);
        for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(s[i]);
    } else {
        throw std::runtime_error("UniversalLLM: unsupported norm/bias dtype");
    }
    if (add_one) {
        for (size_t i = 0; i < n; ++i) dst[i] += 1.0f;
    }
}

void read_eos_list(const Json& obj, std::vector<int>& out) {
    if (!obj.contains("eos_token_id")) return;
    const Json& e = obj["eos_token_id"];
    if (e.is_number()) {
        int id = static_cast<int>(e.as_int());
        if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
    } else if (e.is_array()) {
        for (const auto& x : e.as_array()) {
            if (x.is_number()) {
                int id = static_cast<int>(x.as_int());
                if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
            }
        }
    }
}

void parse_rope_scaling_json(const Json& tc, RopeSpec& rs) {
    const Json* r = nullptr;
    if (tc.contains("rope_scaling") && tc["rope_scaling"].is_object()) r = &tc["rope_scaling"];
    else if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) r = &tc["rope_parameters"];
    if (!r) return;
    if (r->contains("rope_theta") && (*r)["rope_theta"].is_number()) rs.theta = (*r)["rope_theta"].as_double(rs.theta);
    std::string rt;
    if (r->contains("rope_type") && (*r)["rope_type"].is_string()) rt = (*r)["rope_type"].as_string();
    else if (r->contains("type") && (*r)["type"].is_string()) rt = (*r)["type"].as_string();
    if (r->contains("factor") && (*r)["factor"].is_number()) rs.factor = (*r)["factor"].as_double(1.0);
    if (r->contains("low_freq_factor") && (*r)["low_freq_factor"].is_number()) rs.low_freq_factor = (*r)["low_freq_factor"].as_double(1.0);
    if (r->contains("high_freq_factor") && (*r)["high_freq_factor"].is_number()) rs.high_freq_factor = (*r)["high_freq_factor"].as_double(4.0);
    if (r->contains("original_max_position_embeddings") && (*r)["original_max_position_embeddings"].is_number()) {
        rs.orig_max_pos = (*r)["original_max_position_embeddings"].as_double(8192.0);
    }
    if (r->contains("beta_fast") && (*r)["beta_fast"].is_number()) rs.beta_fast = (*r)["beta_fast"].as_double(32.0);
    if (r->contains("beta_slow") && (*r)["beta_slow"].is_number()) rs.beta_slow = (*r)["beta_slow"].as_double(1.0);
    if (r->contains("mscale") && (*r)["mscale"].is_number()) rs.mscale = static_cast<float>((*r)["mscale"].as_double(1.0));
    if (r->contains("mscale_all_dim") && (*r)["mscale_all_dim"].is_number()) {
        rs.mscale_all_dim = static_cast<float>((*r)["mscale_all_dim"].as_double(0.0));
    }
    if (rt == "llama3") rs.schedule = RopeSchedule::LLAMA3;
    else if (rt == "yarn") rs.schedule = RopeSchedule::YARN;
    else if (rt == "linear") rs.schedule = RopeSchedule::LINEAR;
}

} // namespace

UniversalLLM::UniversalLLM(MetalContext& ctx,
                           const std::string& model_spec,
                           int max_seq_len,
                           bool enable_pld,
                           int kv_bits)
    : ctx_(ctx),
      lin_(ctx),
      blk_(ctx, lin_),
      ssd_arena_(ctx),
      prefix_cache_(ctx, 4),
      max_seq_len_(std::max(512, max_seq_len)),
      kv_bits_((kv_bits == 8) ? 8 : 16),
      enable_pld_(enable_pld) {
    const double t0 = now_ms();
    const bool allow_m4 = !(std::getenv("RAWMETAL_DISABLE_METAL4") &&
                            std::atoi(std::getenv("RAWMETAL_DISABLE_METAL4")) != 0);
    lin_.init(allow_m4);
    blk_.init();

    size_t total_mapped = 0;
    std::string display_name;
    std::vector<int> eos_ids;
    RopeSpec rope_spec{};

    if (is_gguf_model_spec(model_spec)) {
        load_gguf(model_spec, total_mapped, display_name, eos_ids, rope_spec);
    } else {
        load_safetensors(model_spec, total_mapped, display_name, eos_ids, rope_spec);
    }

    rope_spec.rot_dim = static_cast<uint32_t>(rot_dim_);
    buf_inv_freq_ = blk_.build_inv_freq_buffer(rope_spec, &rope_mscale_);
    if (rope_local_theta_ > 0.0) {
        RopeSpec local_spec{};
        local_spec.rot_dim = static_cast<uint32_t>(rot_dim_);
        local_spec.theta = rope_local_theta_;
        local_spec.schedule = RopeSchedule::DEFAULT;
        buf_inv_freq_local_ = blk_.build_inv_freq_buffer(local_spec, &rope_local_mscale_);
    }
    alloc_kv_cache();
    ensure_scratch(64u);
    reset();

    arch_hash_ = fnv1a_u32(family_ + ":" + std::to_string(n_layers_) + ":" + std::to_string(n_embd_) + ":" +
                           std::to_string(n_head_) + ":" + std::to_string(n_head_kv_) + ":" +
                           std::to_string(head_dim_) + ":" + std::to_string(kv_bits_) + ":" +
                           std::to_string(max_seq_len_));

    info_.arch = family_;
    info_.model_dir = model_spec;
    info_.vocab_size = vocab_size_;
    info_.hidden_size = n_embd_;
    info_.num_layers = n_layers_;
    info_.num_visits = n_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.eos_token_ids = eos_ids.empty() ? std::vector<int>{2} : eos_ids;
    info_.mapped_weight_bytes = total_mapped;

    size_t kv_bytes = 0;
    for (const auto& kvl : kv_) {
        kv_bytes += [(id<MTLBuffer>)kvl.k length] + [(id<MTLBuffer>)kvl.v length];
        if (kvl.ksc) kv_bytes += [(id<MTLBuffer>)kvl.ksc length];
        if (kvl.vsc) kv_bytes += [(id<MTLBuffer>)kvl.vsc length];
    }
    info_.kv_cache_bytes = kv_bytes;
    info_.load_time_ms = now_ms() - t0;

    std::string fmt_lbl = "Universal";
    if (!layers_.empty()) {
        const LinearWeight& w0 = layers_[0].is_mla
                                     ? (layers_[0].kv_a_proj.valid() ? layers_[0].kv_a_proj : layers_[0].o_proj)
                                     : layers_[0].q_proj;
        fmt_lbl = linear_format_label(w0);
        for (const auto& lw : layers_) {
            if (lw.is_moe && lw.exp_gate.valid() && lw.exp_down.valid()) {
                const std::string gu = linear_format_label(lw.exp_gate);
                const std::string dn = linear_format_label(lw.exp_down);
                if (gu != fmt_lbl || dn != gu) fmt_lbl += "/GU=" + gu + "/DN=" + dn;
                break;
            }
        }
    }
    info_.quant_desc = family_ + (is_mla_ ? "-MLA" : "") + (is_moe_ ? "-MoE" : "") +
                       " (" + fmt_lbl + ", KV=" + (kv_bits_ == 16 ? "FP16" : "Q8_0") +
                       (ssd_arena_.active() ? ", SSD-MoE" : "") +
                       (lin_.has_metal4() ? (ctx_.is_apple10_m5() ? ", NAX-PF" : ", MPP-PF") : ", MMA-PF") +
                       (enable_pld_ ? ", PLD" : "") + ")";

    std::fprintf(stderr,
                 "[universal-llm] Loaded %s (%s: %dL, H=%d, Q=%d KV=%d D=%d%s%s) | %s | weights=%.2f GiB | kv=%.2f GiB | load=%.1f ms\n",
                 display_name.c_str(), family_.c_str(), n_layers_, n_embd_, n_head_, n_head_kv_, head_dim_,
                 is_mla_ ? ", MLA" : "",
                 is_moe_ ? (", " + std::to_string(n_expert_) + "E top-" + std::to_string(topk_)).c_str() : "",
                 info_.quant_desc.c_str(),
                 static_cast<double>(total_mapped) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(kv_bytes) / (1024.0 * 1024.0 * 1024.0),
                 info_.load_time_ms);
}

UniversalLLM::~UniversalLLM() {
    for (auto& sm : gguf_shards_) {
        sm.buf = nil;
        if (sm.addr && sm.addr != MAP_FAILED) ::munmap(sm.addr, sm.size);
        if (sm.fd >= 0) ::close(sm.fd);
    }
}

void UniversalLLM::load_safetensors(const std::string& dir,
                                    size_t& total_bytes,
                                    std::string& display_name,
                                    std::vector<int>& eos_ids,
                                    RopeSpec& rope_spec) {
    namespace fs = std::filesystem;
    display_name = fs::path(dir).filename().string();
    Json cfg = parse_json(read_file_to_string(dir + "/config.json"));
    const std::string mtype = cfg["model_type"].as_string();
    const Json& tc = (cfg.contains("text_config") && cfg["text_config"].is_object()) ? cfg["text_config"] : cfg;

    read_eos_list(cfg, eos_ids);
    read_eos_list(tc, eos_ids);

    family_ = mtype;
    if (family_ == "llama4_text") family_ = "llama4";
    if (family_ == "gemma3_text") family_ = "gemma3";
    if (family_ == "qwen2moe") family_ = "qwen2_moe";
    if (family_ == "qwen3moe") family_ = "qwen3_moe";
    if (family_ == "glm4moe") family_ = "glm4_moe";
    if (family_ == "deepseek2") family_ = "deepseek_v2";

    const bool is_gemma2 = (family_ == "gemma2");
    const bool is_gemma3 = (family_ == "gemma3");
    const bool is_gemma23 = is_gemma2 || is_gemma3;

    n_layers_   = static_cast<int>(tc["num_hidden_layers"].as_int(0));
    n_embd_     = static_cast<int>(tc["hidden_size"].as_int(0));
    n_ff_       = static_cast<int>(tc["intermediate_size"].as_int(0));
    vocab_size_ = static_cast<int>(tc["vocab_size"].as_int(is_gemma3 ? 262208 : 0));
    n_head_     = static_cast<int>(tc["num_attention_heads"].as_int(is_gemma3 ? 8 : 0));
    n_head_kv_  = static_cast<int>(tc["num_key_value_heads"].as_int(is_gemma3 ? 4 : n_head_));
    head_dim_   = static_cast<int>(tc["head_dim"].as_int(is_gemma3 ? 256 : (n_head_ > 0 ? (n_embd_ / n_head_) : 128)));
    v_head_dim_ = head_dim_;
    rms_eps_    = static_cast<float>(tc["rms_norm_eps"].as_double(is_gemma23 ? 1e-6 : 1e-5));
    swa_win_    = tc.contains("sliding_window") && tc["sliding_window"].is_number()
                      ? static_cast<int>(tc["sliding_window"].as_int(0))
                      : (is_gemma2 ? 4096 : (is_gemma3 ? 1024 : 0));
    tie_word_embeddings_ = tc["tie_word_embeddings"].as_bool(cfg["tie_word_embeddings"].as_bool(is_gemma23));

    // Activation function (Gemma 2 / Gemma 3 use GeGLU-tanh)
    std::string act_str;
    if (tc.contains("hidden_activation") && tc["hidden_activation"].is_string()) act_str = tc["hidden_activation"].as_string();
    else if (tc.contains("hidden_act") && tc["hidden_act"].is_string()) act_str = tc["hidden_act"].as_string();
    if (is_gemma23 || act_str == "gelu_pytorch_tanh" || act_str == "gelu_tanh") {
        ffn_act_mode_ = 1u;
    }

    // Partial RoPE (GLM-4 uses 0.5; others use 1.0)
    const double partial_rot = tc["partial_rotary_factor"].as_double(1.0);
    rot_dim_ = static_cast<int>(std::round(static_cast<double>(head_dim_) * partial_rot));
    rot_dim_ = std::max(2, (rot_dim_ / 2) * 2);
    const double default_theta = is_gemma2 ? 10000.0 : (is_gemma3 ? 1000000.0 : 500000.0);
    rope_spec.theta = tc["rope_theta"].as_double(default_theta);
    parse_rope_scaling_json(tc, rope_spec);
    if (is_gemma3) {
        rope_local_theta_ = tc["rope_local_base_freq"].as_double(10000.0);
    }

    // DeepSeek-V2 / V3 MLA detection
    if (tc.contains("kv_lora_rank") && tc["kv_lora_rank"].as_int(0) > 0) {
        is_mla_ = true;
        q_lora_rank_  = static_cast<int>(tc["q_lora_rank"].as_int(0));
        kv_lora_rank_ = static_cast<int>(tc["kv_lora_rank"].as_int(512));
        qk_nope_dim_  = static_cast<int>(tc["qk_nope_head_dim"].as_int(128));
        qk_rope_dim_  = static_cast<int>(tc["qk_rope_head_dim"].as_int(64));
        mla_v_dim_    = static_cast<int>(tc["v_head_dim"].as_int(128));
        head_dim_     = qk_nope_dim_ + qk_rope_dim_;
        v_head_dim_   = mla_v_dim_;
        n_head_kv_    = n_head_;
        rot_dim_      = qk_rope_dim_;
        const bool ds_interleave = tc["rope_interleave"].as_bool(true);
        rope_mode_    = ds_interleave ? 2u : 1u;
        attn_scale_   = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        if (rope_spec.schedule == RopeSchedule::YARN && rope_spec.factor > 1.0 && rope_spec.mscale_all_dim > 0.0f) {
            const double ms = 0.1 * static_cast<double>(rope_spec.mscale_all_dim) * std::log(rope_spec.factor) + 1.0;
            attn_scale_ *= static_cast<float>(ms * ms);
        }
    } else {
        rope_mode_ = 1u; // HF / MLX safetensors use NeoX half-split RoPE
        if (is_gemma23 && tc.contains("query_pre_attn_scalar") && tc["query_pre_attn_scalar"].is_number()) {
            const double qpas = tc["query_pre_attn_scalar"].as_double(static_cast<double>(head_dim_));
            attn_scale_ = 1.0f / std::sqrt(static_cast<float>(std::max(1.0, qpas)));
        } else {
            attn_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        }
    }

    if (is_gemma23) {
        if (tc.contains("attn_logit_softcapping") && tc["attn_logit_softcapping"].is_number()) {
            attn_softcap_ = static_cast<float>(tc["attn_logit_softcapping"].as_double(0.0));
        } else if (is_gemma2) {
            attn_softcap_ = 50.0f;
        }
        if (tc.contains("final_logit_softcapping") && tc["final_logit_softcapping"].is_number()) {
            logit_softcap_ = static_cast<float>(tc["final_logit_softcapping"].as_double(0.0));
        } else if (is_gemma2) {
            logit_softcap_ = 30.0f;
        }
        if (is_gemma3) has_qk_norm_ = true;
    }

    // Llama 4 attention temperature tuning & QK-norm
    if (family_ == "llama4") {
        has_qk_norm_ = tc["use_qk_norm"].as_bool(true);
        const bool temp_tune = tc["attn_temperature_tuning"].as_bool(true);
        attn_temp_scale_ = temp_tune ? static_cast<float>(tc["attn_scale"].as_double(0.1)) : 0.0f;
        attn_floor_scale_ = static_cast<float>(tc["floor_scale"].as_double(8192.0));
    }
    if (family_ == "qwen3" || family_ == "qwen3_moe" || family_ == "glm4_moe") {
        has_qk_norm_ = true;
    }

    // MoE detection
    int ne = static_cast<int>(tc["num_experts"].as_int(0));
    if (ne == 0) ne = static_cast<int>(tc["n_routed_experts"].as_int(0));
    if (ne == 0) ne = static_cast<int>(tc["num_local_experts"].as_int(0));
    if (ne > 0) {
        is_moe_ = true;
        n_expert_ = ne;
        topk_ = static_cast<int>(tc["num_experts_per_tok"].as_int(tc["num_experts_per_token"].as_int(2)));
        n_ff_exp_ = static_cast<int>(tc["moe_intermediate_size"].as_int(tc["intermediate_size"].as_int(n_ff_)));
        const int n_sh = static_cast<int>(tc["n_shared_experts"].as_int(0));
        n_ff_sh_ = static_cast<int>(tc["shared_expert_intermediate_size"].as_int(
            n_sh > 0 ? (n_sh * n_ff_exp_) : n_ff_exp_));
        first_k_dense_ = static_cast<int>(tc["first_k_dense_replace"].as_int(0));
        moe_step_ = std::max(1, static_cast<int>(tc["interleave_moe_layer_step"].as_int(1)));
        const std::string scoring = (tc.contains("scoring_func") && tc["scoring_func"].is_string())
                                        ? tc["scoring_func"].as_string()
                                        : std::string();
        moe_route_mode_ = (scoring == "sigmoid" || family_ == "deepseek_v3" || family_ == "glm4_moe") ? 1u : 0u;
        moe_n_group_ = static_cast<uint32_t>(std::max<int64_t>(0, tc["n_group"].as_int(0)));
        moe_topk_group_ = static_cast<uint32_t>(std::max<int64_t>(0, tc["topk_group"].as_int(0)));
        moe_norm_topk_ = tc["norm_topk_prob"].as_bool(true);
        moe_routed_scale_ = static_cast<float>(tc["routed_scaling_factor"].as_double(1.0));
    }

    // Quantization config
    const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                     : (cfg.contains("quantization_config") ? &cfg["quantization_config"] : nullptr);
    const uint32_t default_group = (qcfg && qcfg->is_object() && qcfg->contains("group_size"))
                                       ? static_cast<uint32_t>((*qcfg)["group_size"].as_int(64))
                                       : 64u;

    // Optional SSD MoE Streaming check via header-only inspect_safetensors_dir (0 bytes mapped!)
    std::unordered_map<std::string, SafetensorsLoc> st_locs;
    uint64_t st_exp_bytes = 0, st_res_bytes = 0, ssd_budget = 0;
    bool use_ssd = false;
    if (is_moe_) {
        st_locs = inspect_safetensors_dir(dir);
        for (const auto& kv : st_locs) {
            if (kv.first.find("switch_mlp.") != std::string::npos) st_exp_bytes += kv.second.nbytes;
            else                                                   st_res_bytes += kv.second.nbytes;
        }
        use_ssd = (st_exp_bytes > 0) &&
                  SsdMoeArena::should_enable_streaming(ctx_, st_exp_bytes, st_res_bytes, ssd_budget);
    }

    std::vector<std::string> skip_pfx = {"vision_tower.", "visual.", "model.visual.", "multi_modal_projector.", "audio_tower.", "mtp."};
    if (use_ssd) skip_pfx.push_back("*switch_mlp.");
    st_store_.load_dir(ctx_.device(), dir, skip_pfx, /*prefetch_now=*/true, /*allow_unaligned_q4=*/false, /*allow_unaligned_bf16=*/true);
    total_bytes = st_store_.total_mapped_bytes();

    // Detect tensor prefix ("model." vs "language_model.model." vs "model.language_model.")
    std::string pfx = "model.";
    if (st_store_.has("language_model.model.embed_tokens.weight")) pfx = "language_model.model.";
    else if (st_store_.has("model.language_model.embed_tokens.weight")) pfx = "model.language_model.";

    auto bind_lin = [&](const std::string& base, bool req = true) -> LinearWeight {
        return bind_safetensors_linear(st_store_, base, qcfg, default_group, req);
    };

    // Collect all F32 norm/bias tensors into one contiguous Metal buffer
    struct PendingNorm {
        NormVec* dst;
        std::string key;
        uint64_t off;
        bool add_one;
    };
    std::vector<PendingNorm> pnorms;
    uint64_t f32_tot = 0;
    auto defer_norm = [&](NormVec& dst, const std::string& key, bool req, bool add_one = false) {
        if (!st_store_.has(key)) {
            if (req) throw std::runtime_error("UniversalLLM: missing tensor " + key);
            return;
        }
        const TensorView& tv = st_store_.get(key);
        f32_tot = align_up_u64(f32_tot, 16ull);
        dst.offset = f32_tot;
        dst.count = static_cast<uint32_t>(tv.numel());
        pnorms.push_back({&dst, key, f32_tot, add_one});
        f32_tot += static_cast<uint64_t>(dst.count) * 4ull;
    };

    tok_embd_ = bind_lin(pfx + "embed_tokens", true);
    if (vocab_size_ <= 0) vocab_size_ = static_cast<int>(tok_embd_.rows);
    if (n_embd_ <= 0) n_embd_ = static_cast<int>(tok_embd_.cols);
    if (is_gemma23) embed_scale_ = std::sqrt(static_cast<float>(n_embd_));

    std::string head_k = "lm_head";
    if (st_store_.has("language_model.lm_head.weight")) head_k = "language_model.lm_head";
    else if (!st_store_.has("lm_head.weight") && st_store_.has(pfx + "lm_head.weight")) head_k = pfx + "lm_head";
    lm_head_ = tie_word_embeddings_ ? tok_embd_ : bind_lin(head_k, false);
    if (!lm_head_.valid()) lm_head_ = tok_embd_;
    defer_norm(output_norm_, pfx + "norm.weight", true, is_gemma23);

    // Helper: pack raw HF per-expert 2D tensors (experts.0..E-1.<subname>.weight) into one 3D LinearWeight
    auto pack_per_expert_2d = [&](const std::string& base_pfx,
                                  const std::string& subname,
                                  uint32_t n_exp,
                                  std::vector<id>& owned_bufs) -> LinearWeight {
        std::string k0 = base_pfx + "0." + subname;
        LinearWeight w0 = bind_lin(k0, false);
        if (!w0.valid()) return LinearWeight{};
        const uint64_t w_stride = static_cast<uint64_t>(w0.rows) * w0.row_bytes;
        id w_buf = ctx_.alloc_shared_uninit(static_cast<size_t>(w_stride * n_exp));
        owned_bufs.push_back(w_buf);
        uint8_t* w_dst = static_cast<uint8_t*>([(id<MTLBuffer>)w_buf contents]);

        id s_buf = nil, b_buf = nil;
        uint8_t* s_dst = nullptr;
        uint8_t* b_dst = nullptr;
        const uint64_t sb_stride = w0.is_mlx() ? (static_cast<uint64_t>(w0.rows) * w0.sb_row_bytes) : 0ull;
        if (w0.is_mlx()) {
            s_buf = ctx_.alloc_shared_uninit(static_cast<size_t>(sb_stride * n_exp));
            b_buf = ctx_.alloc_shared_uninit(static_cast<size_t>(sb_stride * n_exp));
            owned_bufs.push_back(s_buf);
            owned_bufs.push_back(b_buf);
            s_dst = static_cast<uint8_t*>([(id<MTLBuffer>)s_buf contents]);
            b_dst = static_cast<uint8_t*>([(id<MTLBuffer>)b_buf contents]);
        }
        for (uint32_t e = 0; e < n_exp; ++e) {
            LinearWeight we = bind_lin(base_pfx + std::to_string(e) + "." + subname, true);
            const uint8_t* ws = static_cast<const uint8_t*>([(id<MTLBuffer>)we.buf contents]) + we.offset;
            std::memcpy(w_dst + e * w_stride, ws, static_cast<size_t>(w_stride));
            if (w0.is_mlx()) {
                const uint8_t* ss = static_cast<const uint8_t*>([(id<MTLBuffer>)we.scales_buf contents]) + we.scales_off;
                const uint8_t* bs = static_cast<const uint8_t*>([(id<MTLBuffer>)we.biases_buf contents]) + we.biases_off;
                std::memcpy(s_dst + e * sb_stride, ss, static_cast<size_t>(sb_stride));
                std::memcpy(b_dst + e * sb_stride, bs, static_cast<size_t>(sb_stride));
            }
        }
        LinearWeight out = w0;
        out.buf = w_buf;
        out.offset = 0;
        out.n_experts = n_exp;
        out.exp_stride = w_stride;
        if (w0.is_mlx()) {
            out.scales_buf = s_buf; out.scales_off = 0;
            out.biases_buf = b_buf; out.biases_off = 0;
            out.sb_exp_stride = sb_stride;
        }
        total_bytes += static_cast<size_t>(w_stride * n_exp + 2ull * sb_stride * n_exp);
        return out;
    };

    // Optional Llama 4 NoPE layer pattern & Gemma 3 layer_types / sliding_window_pattern
    std::vector<int> nope_layers;
    if (tc.contains("no_rope_layers") && tc["no_rope_layers"].is_array()) {
        for (const auto& v : tc["no_rope_layers"].as_array()) nope_layers.push_back(static_cast<int>(v.as_int(1)));
    }
    std::vector<std::string> layer_types;
    if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
        for (const auto& v : tc["layer_types"].as_array()) {
            layer_types.push_back(v.is_string() ? v.as_string() : std::string());
        }
    }
    const int gemma3_swa_pattern = std::max(1, static_cast<int>(tc["sliding_window_pattern"].as_int(6)));

    std::vector<SsdLayerSpec> ssd_layers(static_cast<size_t>(n_layers_));
    auto build_st_ssd_slice = [&](const std::string& base) -> SsdTensorSlice {
        auto it_w = st_locs.find(base + ".weight");
        if (it_w == st_locs.end() || it_w->second.shape.size() != 3u) return SsdTensorSlice{};
        const auto& lw_loc = it_w->second;
        const uint32_t E = static_cast<uint32_t>(lw_loc.shape[0]);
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
            uint32_t bits = 4u;
            if (qcfg && qcfg->is_object()) {
                if (qcfg->contains(base) && (*qcfg)[base].is_object()) {
                    grp = static_cast<uint32_t>((*qcfg)[base]["group_size"].as_int(grp));
                    bits = static_cast<uint32_t>((*qcfg)[base]["bits"].as_int(bits));
                } else {
                    bits = static_cast<uint32_t>((*qcfg)["bits"].as_int(4));
                }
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
        (void)E;
        return sl;
    };

    layers_.assign(static_cast<size_t>(n_layers_), LayerWeights{});
    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const std::string lp = pfx + "layers." + std::to_string(l) + ".";
        lw.is_mla = is_mla_;
        if (family_ == "llama4") {
            if (l < static_cast<int>(nope_layers.size())) lw.is_nope = (nope_layers[static_cast<size_t>(l)] == 0);
            else lw.is_nope = (((l + 1) % 4) == 0);
        }
        if (is_gemma2) {
            const bool is_swa = (l < static_cast<int>(layer_types.size()))
                                    ? (layer_types[static_cast<size_t>(l)] == "sliding_attention")
                                    : ((l % 2) == 0);
            lw.swa_win = is_swa ? static_cast<uint32_t>(swa_win_) : 0u;
        } else if (is_gemma3) {
            const bool is_swa = (l < static_cast<int>(layer_types.size()))
                                    ? (layer_types[static_cast<size_t>(l)] == "sliding_attention")
                                    : (((l + 1) % gemma3_swa_pattern) != 0);
            lw.swa_win = is_swa ? static_cast<uint32_t>(swa_win_) : 0u;
            lw.use_local_rope = is_swa;
        } else {
            lw.swa_win = static_cast<uint32_t>(swa_win_);
        }

        defer_norm(lw.attn_norm, lp + "input_layernorm.weight", true, is_gemma23);
        if (st_store_.has(lp + "pre_feedforward_layernorm.weight")) {
            // Gemma 2 / Gemma 3 4-norm block: post_attention_layernorm is post-attn, pre_feedforward_layernorm is pre-FFN!
            lw.has_post_norms = true;
            defer_norm(lw.post_attn_norm, lp + "post_attention_layernorm.weight",   true, is_gemma23);
            defer_norm(lw.ffn_norm,       lp + "pre_feedforward_layernorm.weight",  true, is_gemma23);
            defer_norm(lw.post_ffn_norm,  lp + "post_feedforward_layernorm.weight", false, is_gemma23);
        } else if (st_store_.has(lp + "post_self_attn_layernorm.weight")) {
            // GLM-4 4-norm block
            lw.has_post_norms = true;
            defer_norm(lw.post_attn_norm, lp + "post_self_attn_layernorm.weight", true);
            defer_norm(lw.ffn_norm,       lp + "post_attention_layernorm.weight", true);
            defer_norm(lw.post_ffn_norm,  lp + "post_mlp_layernorm.weight", false);
        } else {
            defer_norm(lw.ffn_norm, lp + "post_attention_layernorm.weight", true, is_gemma23);
        }

        if (lw.is_mla) {
            if (st_store_.has(lp + "self_attn.q_a_proj.weight")) {
                lw.q_a_proj = bind_lin(lp + "self_attn.q_a_proj", true);
                defer_norm(lw.q_a_norm, lp + "self_attn.q_a_layernorm.weight", true);
                lw.q_b_proj = bind_lin(lp + "self_attn.q_b_proj", true);
            } else {
                lw.q_proj = bind_lin(lp + "self_attn.q_proj", true);
            }
            lw.kv_a_proj = bind_lin(lp + "self_attn.kv_a_proj_with_mqa", true);
            defer_norm(lw.kv_a_norm, lp + "self_attn.kv_a_layernorm.weight", true);
            lw.kv_b_proj = bind_lin(lp + "self_attn.kv_b_proj", true);
            lw.o_proj    = bind_lin(lp + "self_attn.o_proj", true);
        } else {
            lw.q_proj = bind_lin(lp + "self_attn.q_proj", true);
            lw.k_proj = bind_lin(lp + "self_attn.k_proj", true);
            lw.v_proj = bind_lin(lp + "self_attn.v_proj", true);
            lw.o_proj = bind_lin(lp + "self_attn.o_proj", true);
            defer_norm(lw.q_bias, lp + "self_attn.q_proj.bias", false);
            defer_norm(lw.k_bias, lp + "self_attn.k_proj.bias", false);
            defer_norm(lw.v_bias, lp + "self_attn.v_proj.bias", false);
            defer_norm(lw.o_bias, lp + "self_attn.o_proj.bias", false);
            defer_norm(lw.q_norm, lp + "self_attn.q_norm.weight", false, is_gemma23);
            defer_norm(lw.k_norm, lp + "self_attn.k_norm.weight", false, is_gemma23);
            if (lw.q_norm.valid() && lw.k_norm.valid()) has_qk_norm_ = true;
            if (l == 0) {
                // Infer omitted Gemma 3 / HF config dims directly from layer 0 weight shapes!
                if (!tc.contains("head_dim") && lw.q_norm.count > 0u) {
                    head_dim_ = v_head_dim_ = static_cast<int>(lw.q_norm.count);
                    const double pr = tc["partial_rotary_factor"].as_double(1.0);
                    rot_dim_ = std::max(2, (static_cast<int>(std::round(static_cast<double>(head_dim_) * pr)) / 2) * 2);
                }
                if (!tc.contains("num_attention_heads") && lw.q_proj.rows > 0u && head_dim_ > 0) {
                    n_head_ = static_cast<int>(lw.q_proj.rows) / head_dim_;
                }
                if (!tc.contains("num_key_value_heads") && lw.k_proj.rows > 0u && head_dim_ > 0) {
                    n_head_kv_ = static_cast<int>(lw.k_proj.rows) / head_dim_;
                }
                if (is_gemma3 && !tc.contains("query_pre_attn_scalar")) {
                    const float qpas = (n_embd_ == 5376 && n_head_ == 32) ? 168.0f : static_cast<float>(head_dim_);
                    attn_scale_ = 1.0f / std::sqrt(qpas);
                }
            }
        }

        // MoE vs Dense MLP
        std::string moe_pfx;
        if (st_store_.has(lp + "mlp.gate.weight") || st_store_.has(lp + "mlp.router.weight")) moe_pfx = lp + "mlp.";
        else if (st_store_.has(lp + "block_sparse_moe.gate.weight")) moe_pfx = lp + "block_sparse_moe.";
        else if (st_store_.has(lp + "feed_forward.router.weight")) moe_pfx = lp + "feed_forward.";

        const bool layer_is_moe = is_moe_ && (l >= first_k_dense_) && (((l + 1) % moe_step_) == 0) && !moe_pfx.empty();
        if (layer_is_moe) {
            lw.is_moe = true;
            lw.router_w = bind_lin(moe_pfx + (st_store_.has(moe_pfx + "router.weight") ? "router" : "gate"), true);
            defer_norm(lw.router_bias, moe_pfx + "gate.e_score_correction_bias", false);
            if (!lw.router_bias.valid()) defer_norm(lw.router_bias, moe_pfx + "router.e_score_correction_bias", false);

            // Optional shared expert(s)
            for (const char* shp : {"shared_expert.", "shared_experts."}) {
                if (st_store_.has(moe_pfx + shp + "gate_proj.weight")) {
                    lw.has_shexp = true;
                    lw.sh_gate = bind_lin(moe_pfx + shp + "gate_proj", true);
                    lw.sh_up   = bind_lin(moe_pfx + shp + "up_proj", true);
                    lw.sh_down = bind_lin(moe_pfx + shp + "down_proj", true);
                    if (st_store_.has(moe_pfx + "shared_expert_gate.weight")) {
                        lw.has_sh_gate = true;
                        lw.sh_gate_inp = bind_lin(moe_pfx + "shared_expert_gate", true);
                    }
                    break;
                }
            }

            // Routed experts: SSD-streamed switch_mlp, stacked 3D switch_mlp, fused gate_up, or raw HF per-expert 2D
            if (use_ssd && st_locs.count(moe_pfx + "switch_mlp.gate_proj.weight") > 0) {
                lw.separate_up_exps = true;
                lw.ssd_streamed = true;
                SsdLayerSpec& sp = ssd_layers[static_cast<size_t>(l)];
                sp.n_experts = static_cast<uint32_t>(n_expert_);
                sp.separate_up = true;
                sp.gate = build_st_ssd_slice(moe_pfx + "switch_mlp.gate_proj");
                sp.up   = build_st_ssd_slice(moe_pfx + "switch_mlp.up_proj");
                sp.down = build_st_ssd_slice(moe_pfx + "switch_mlp.down_proj");
                lw.exp_gate.type = sp.gate.type; lw.exp_gate.mlx_bits = sp.gate.mlx_bits;
                lw.exp_gate.mlx_group = sp.gate.mlx_group; lw.exp_gate.rows = sp.gate.rows; lw.exp_gate.cols = sp.gate.cols;
                lw.exp_down.type = sp.down.type; lw.exp_down.mlx_bits = sp.down.mlx_bits;
                lw.exp_down.mlx_group = sp.down.mlx_group; lw.exp_down.rows = sp.down.rows; lw.exp_down.cols = sp.down.cols;
            } else if (st_store_.has(moe_pfx + "switch_mlp.gate_proj.weight")) {
                lw.separate_up_exps = true;
                lw.exp_gate = bind_lin(moe_pfx + "switch_mlp.gate_proj", true);
                lw.exp_up   = bind_lin(moe_pfx + "switch_mlp.up_proj", true);
                lw.exp_down = bind_lin(moe_pfx + "switch_mlp.down_proj", true);
            } else if (st_store_.has(moe_pfx + "experts.gate_up_proj.weight")) {
                lw.separate_up_exps = false;
                lw.exp_gate = bind_lin(moe_pfx + "experts.gate_up_proj", true);
                lw.exp_down = bind_lin(moe_pfx + "experts.down_proj", true);
            } else if (st_store_.has(moe_pfx + "experts.0.gate_proj.weight")) {
                lw.separate_up_exps = true;
                lw.exp_gate = pack_per_expert_2d(moe_pfx + "experts.", "gate_proj", static_cast<uint32_t>(n_expert_), lw.owned_exp_bufs);
                lw.exp_up   = pack_per_expert_2d(moe_pfx + "experts.", "up_proj",   static_cast<uint32_t>(n_expert_), lw.owned_exp_bufs);
                lw.exp_down = pack_per_expert_2d(moe_pfx + "experts.", "down_proj", static_cast<uint32_t>(n_expert_), lw.owned_exp_bufs);
            } else if (st_store_.has(moe_pfx + "experts.0.w1.weight")) {
                lw.separate_up_exps = true;
                lw.exp_gate = pack_per_expert_2d(moe_pfx + "experts.", "w1", static_cast<uint32_t>(n_expert_), lw.owned_exp_bufs);
                lw.exp_up   = pack_per_expert_2d(moe_pfx + "experts.", "w3", static_cast<uint32_t>(n_expert_), lw.owned_exp_bufs);
                lw.exp_down = pack_per_expert_2d(moe_pfx + "experts.", "w2", static_cast<uint32_t>(n_expert_), lw.owned_exp_bufs);
            } else {
                throw std::runtime_error("UniversalLLM: unsupported MoE expert layout at " + moe_pfx);
            }
            if (n_ff_exp_ <= 0) n_ff_exp_ = static_cast<int>(lw.exp_down.cols);
        } else {
            lw.is_moe = false;
            const std::string fp = st_store_.has(lp + "feed_forward.gate_proj.weight") ? (lp + "feed_forward.") : (lp + "mlp.");
            lw.ffn_gate = bind_lin(fp + "gate_proj", true);
            lw.ffn_up   = bind_lin(fp + "up_proj", true);
            lw.ffn_down = bind_lin(fp + "down_proj", true);
            if (n_ff_ <= 0) n_ff_ = static_cast<int>(lw.ffn_gate.rows);
        }
    }

    if (use_ssd) {
        ssd_arena_.init(std::move(ssd_layers), ssd_budget, st_res_bytes);
        ssd_arena_.prewarm(4u);
    }

    if (f32_tot > 0) {
        f32_norms_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(f32_tot));
        uint8_t* base = static_cast<uint8_t*>([(id<MTLBuffer>)f32_norms_buf_ contents]);
        for (const auto& pn : pnorms) {
            decode_tv_to_f32(st_store_.get(pn.key), reinterpret_cast<float*>(base + pn.off), pn.add_one);
            pn.dst->buf = f32_norms_buf_;
        }
        total_bytes += static_cast<size_t>(f32_tot);
    }
}

void UniversalLLM::load_gguf(const std::string& spec,
                             size_t& total_bytes,
                             std::string& display_name,
                             std::vector<int>& eos_ids,
                             RopeSpec& rope_spec) {
    GgufModelMeta meta = parse_gguf_model(spec);
    display_name = meta.display_name;
    eos_ids = meta.eos_token_ids;

    family_ = meta.arch;
    if (family_ == "qwen2moe") family_ = "qwen2_moe";
    if (family_ == "qwen3moe") family_ = "qwen3_moe";
    if (family_ == "glm4moe") family_ = "glm4_moe";
    if (family_ == "deepseek2") family_ = "deepseek_v2";

    const bool is_gemma2 = (family_ == "gemma2");
    const bool is_gemma3 = (family_ == "gemma3");
    const bool is_gemma23 = is_gemma2 || is_gemma3;

    n_layers_   = meta.num_layers;
    n_embd_     = meta.hidden_size;
    n_ff_       = meta.intermediate_size;
    vocab_size_ = meta.vocab_size;
    n_head_     = meta.num_attn_heads;
    n_head_kv_  = meta.num_kv_heads;
    head_dim_   = meta.head_dim;
    v_head_dim_ = (meta.v_head_dim > 0) ? meta.v_head_dim : head_dim_;
    rms_eps_    = static_cast<float>(meta.rms_eps);
    swa_win_    = (meta.sliding_window > 0) ? meta.sliding_window : (is_gemma2 ? 4096 : (is_gemma3 ? 1024 : 0));
    tie_word_embeddings_ = meta.tie_word_embeddings;
    rot_dim_    = (meta.rope_dim > 0) ? meta.rope_dim : head_dim_;
    rope_spec.theta = meta.rope_freq_base;
    if (meta.rope_scaling_factor > 1.0) {
        rope_spec.factor = meta.rope_scaling_factor;
        rope_spec.schedule = (family_ == "deepseek_v2" || family_ == "deepseek_v3")
                                 ? RopeSchedule::YARN
                                 : RopeSchedule::LINEAR;
    }
    if (is_gemma23) {
        embed_scale_ = std::sqrt(static_cast<float>(n_embd_));
        ffn_act_mode_ = 1u; // GeGLU-tanh
        attn_softcap_ = (meta.attn_logit_softcapping > 0.0f) ? meta.attn_logit_softcapping : (is_gemma2 ? 50.0f : 0.0f);
        logit_softcap_ = (meta.final_logit_softcapping > 0.0f) ? meta.final_logit_softcapping : (is_gemma2 ? 30.0f : 0.0f);
        if (is_gemma3) {
            rope_local_theta_ = (meta.rope_freq_base_swa > 0.0) ? meta.rope_freq_base_swa : 10000.0;
            has_qk_norm_ = true;
        }
    }

    // GGUF RoPE layout: Llama/Mistral/Mixtral/DeepSeek use interleaved (2), Qwen2/3, GLM4 & Gemma2/3 use NeoX (1)!
    const bool gguf_neox = (family_ == "qwen2" || family_ == "qwen2_moe" ||
                            family_ == "qwen3" || family_ == "qwen3_moe" ||
                            family_ == "glm4" || family_ == "glm4_moe" ||
                            is_gemma23);
    rope_mode_ = gguf_neox ? 1u : 2u;

    if (meta.kv_lora_rank > 0) {
        is_mla_ = true;
        q_lora_rank_  = meta.q_lora_rank;
        kv_lora_rank_ = meta.kv_lora_rank;
        qk_rope_dim_  = (meta.rope_dim > 0) ? meta.rope_dim : 64;
        qk_nope_dim_  = std::max(1, head_dim_ - qk_rope_dim_);
        mla_v_dim_    = v_head_dim_;
        n_head_kv_    = n_head_;
        rot_dim_      = qk_rope_dim_;
    }
    if (is_gemma2 && n_embd_ == 4608 && n_head_ == 32) {
        attn_scale_ = 1.0f / std::sqrt(144.0f); // Gemma 2 27B query_pre_attn_scalar = 144
    } else if (is_gemma3 && n_embd_ == 5376 && n_head_ == 32) {
        attn_scale_ = 1.0f / std::sqrt(168.0f); // Gemma 3 27B query_pre_attn_scalar = 168
    } else {
        attn_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    }

    if (meta.is_moe && meta.num_experts > 0) {
        is_moe_ = true;
        n_expert_ = meta.num_experts;
        topk_ = meta.num_experts_per_tok;
        n_ff_exp_ = meta.moe_intermediate_size;
        n_ff_sh_ = (meta.shared_expert_intermediate_size > 0) ? meta.shared_expert_intermediate_size : n_ff_exp_;
        first_k_dense_ = meta.leading_dense_blocks;
        moe_route_mode_ = (meta.expert_gating_func == 2 || family_ == "deepseek_v2" || family_ == "deepseek_v3" || family_ == "glm4_moe") ? 1u : 0u;
        moe_n_group_ = static_cast<uint32_t>(std::max(0, meta.expert_group_count));
        moe_topk_group_ = static_cast<uint32_t>(std::max(0, meta.expert_group_used_count));
        moe_norm_topk_ = true;
        moe_routed_scale_ = (meta.expert_weights_scale > 0.0f) ? meta.expert_weights_scale : 1.0f;
    }

    // Decide SSD streaming vs zero-copy mmap for MoE experts
    uint64_t total_exp_bytes = 0, resident_bytes = 0;
    for (const auto& t : meta.tensors) {
        if (t.is_moe_3d) total_exp_bytes += t.nbytes;
        else             resident_bytes  += t.nbytes;
    }
    uint64_t ssd_budget = 0;
    const bool use_ssd = is_moe_ && SsdMoeArena::should_enable_streaming(ctx_, total_exp_bytes, resident_bytes, ssd_budget);

    // Zero-copy mmap all GGUF shards
    gguf_shards_.resize(meta.shard_paths.size());
    std::vector<id> shard_bufs(meta.shard_paths.size(), nil);
    const size_t ps = static_cast<size_t>(::getpagesize());
    total_bytes = 0;
    for (size_t si = 0; si < meta.shard_paths.size(); ++si) {
        int fd = ::open(meta.shard_paths[si].c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("UniversalLLM: cannot open GGUF: " + meta.shard_paths[si]);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); throw std::runtime_error("UniversalLLM: bad GGUF size"); }
        size_t fsz = static_cast<size_t>(st.st_size);
        void* addr = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) { ::close(fd); throw std::runtime_error("UniversalLLM: mmap failed"); }
        ::madvise(addr, fsz, use_ssd ? MADV_RANDOM : MADV_WILLNEED);
        size_t aligned = (fsz + ps - 1u) & ~(ps - 1u);
        id<MTLBuffer> mb = [(id<MTLDevice>)ctx_.device()
            newBufferWithBytesNoCopy:addr length:aligned
                             options:MTLResourceStorageModeShared deallocator:nil];
        if (!mb) { ::munmap(addr, fsz); ::close(fd); throw std::runtime_error("UniversalLLM: Metal mmap wrap failed"); }
        gguf_shards_[si] = GgufShardMap{fd, addr, fsz, mb};
        shard_bufs[si] = mb;
        total_bytes += use_ssd ? static_cast<size_t>(resident_bytes) : fsz;
    }

    struct PendingF32 {
        NormVec* dst;
        const GgufTensorEntry* ent;
        uint64_t off;
    };
    std::vector<PendingF32> pf32;
    uint64_t f32_tot = 0;
    auto bind_norm = [&](NormVec& dst, const std::string& name, bool req) {
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) {
            if (req) throw std::runtime_error("UniversalLLM GGUF: missing " + name);
            return;
        }
        const auto& e = meta.tensors[it->second];
        size_t n = 1;
        for (uint64_t d : e.dims) n *= static_cast<size_t>(d);
        f32_tot = align_up_u64(f32_tot, 16ull);
        dst.offset = f32_tot;
        dst.count = static_cast<uint32_t>(n);
        pf32.push_back({&dst, &e, f32_tot});
        f32_tot += static_cast<uint64_t>(n) * 4ull;
    };

    tok_embd_ = bind_gguf_linear(meta, shard_bufs, "token_embd.weight", true);
    lm_head_  = bind_gguf_linear(meta, shard_bufs, "output.weight", false);
    if (!lm_head_.valid()) lm_head_ = tok_embd_;
    bind_norm(output_norm_, "output_norm.weight", true);

    const int g3_pat = (meta.sliding_window_pattern > 0) ? meta.sliding_window_pattern : 6;
    std::vector<SsdLayerSpec> ssd_layers(static_cast<size_t>(n_layers_));
    layers_.assign(static_cast<size_t>(n_layers_), LayerWeights{});
    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        const std::string bp = "blk." + std::to_string(l) + ".";
        lw.is_mla = is_mla_;
        if (is_gemma2) {
            lw.swa_win = ((l % 2) == 0) ? static_cast<uint32_t>(swa_win_) : 0u;
        } else if (is_gemma3) {
            const bool is_swa = (l < static_cast<int>(meta.swa_pattern.size()))
                                    ? (meta.swa_pattern[static_cast<size_t>(l)] != 0u)
                                    : (((l + 1) % g3_pat) != 0);
            lw.swa_win = is_swa ? static_cast<uint32_t>(swa_win_) : 0u;
            lw.use_local_rope = is_swa;
        } else {
            lw.swa_win = static_cast<uint32_t>(swa_win_);
        }

        bind_norm(lw.attn_norm, bp + "attn_norm.weight", true);
        if (meta.by_canonical.count(bp + "post_attention_norm.weight") > 0) {
            lw.has_post_norms = true;
            bind_norm(lw.post_attn_norm, bp + "post_attention_norm.weight", true);
            bind_norm(lw.ffn_norm,       bp + "ffn_norm.weight", true);
            bind_norm(lw.post_ffn_norm,  bp + "post_ffw_norm.weight", false);
        } else {
            bind_norm(lw.ffn_norm, bp + "ffn_norm.weight", true);
        }

        if (lw.is_mla) {
            if (meta.by_canonical.count(bp + "attn_q_a.weight") > 0) {
                lw.q_a_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_q_a.weight", true);
                bind_norm(lw.q_a_norm, bp + "attn_q_a_norm.weight", true);
                lw.q_b_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_q_b.weight", true);
            } else {
                lw.q_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_q.weight", true);
            }
            lw.kv_a_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_kv_a_mqa.weight", true);
            bind_norm(lw.kv_a_norm, bp + "attn_kv_a_norm.weight", true);
            lw.kv_b_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_kv_b.weight", true);
            lw.o_proj    = bind_gguf_linear(meta, shard_bufs, bp + "attn_output.weight", true);
        } else {
            lw.q_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_q.weight", true);
            lw.k_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_k.weight", true);
            lw.v_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_v.weight", true);
            lw.o_proj = bind_gguf_linear(meta, shard_bufs, bp + "attn_output.weight", true);
            bind_norm(lw.q_bias, bp + "attn_q.bias", false);
            bind_norm(lw.k_bias, bp + "attn_k.bias", false);
            bind_norm(lw.v_bias, bp + "attn_v.bias", false);
            bind_norm(lw.o_bias, bp + "attn_output.bias", false);
            bind_norm(lw.q_norm, bp + "attn_q_norm.weight", false);
            bind_norm(lw.k_norm, bp + "attn_k_norm.weight", false);
            if (lw.q_norm.valid() && lw.k_norm.valid()) has_qk_norm_ = true;
        }

        if (is_moe_ && meta.by_canonical.count(bp + "ffn_gate_inp.weight") > 0) {
            lw.is_moe = true;
            lw.router_w = bind_gguf_linear(meta, shard_bufs, bp + "ffn_gate_inp.weight", true);
            bind_norm(lw.router_bias, bp + "exp_probs_b.bias", false);
            if (meta.by_canonical.count(bp + "ffn_gate_shexp.weight") > 0) {
                lw.has_shexp = true;
                lw.sh_gate = bind_gguf_linear(meta, shard_bufs, bp + "ffn_gate_shexp.weight", true);
                lw.sh_up   = bind_gguf_linear(meta, shard_bufs, bp + "ffn_up_shexp.weight", true);
                lw.sh_down = bind_gguf_linear(meta, shard_bufs, bp + "ffn_down_shexp.weight", true);
                if (meta.by_canonical.count(bp + "ffn_gate_inp_shexp.weight") > 0) {
                    lw.has_sh_gate = true;
                    lw.sh_gate_inp = bind_gguf_linear(meta, shard_bufs, bp + "ffn_gate_inp_shexp.weight", true);
                    if (lw.sh_gate_inp.rows == static_cast<uint32_t>(n_embd_) && lw.sh_gate_inp.cols == 1u) {
                        lw.sh_gate_inp.rows = 1u;
                        lw.sh_gate_inp.cols = static_cast<uint32_t>(n_embd_);
                        lw.sh_gate_inp.row_bytes = static_cast<uint32_t>(ggml_row_bytes(lw.sh_gate_inp.type, lw.sh_gate_inp.cols));
                    }
                }
            }
            lw.separate_up_exps = true;
            lw.exp_gate = bind_gguf_linear(meta, shard_bufs, bp + "ffn_gate_exps.weight", true);
            lw.exp_up   = bind_gguf_linear(meta, shard_bufs, bp + "ffn_up_exps.weight", true);
            lw.exp_down = bind_gguf_linear(meta, shard_bufs, bp + "ffn_down_exps.weight", true);
            if (n_ff_exp_ <= 0) n_ff_exp_ = static_cast<int>(lw.exp_down.cols);

            if (use_ssd) {
                lw.ssd_streamed = true;
                auto mk_sl = [&](const std::string& tname, const LinearWeight& w) -> SsdTensorSlice {
                    const auto& e = meta.tensors[meta.by_canonical.at(tname)];
                    SsdTensorSlice sl{};
                    sl.fd = ssd_arena_.open_shard(meta.shard_paths[e.shard_idx]);
                    sl.base_offset = e.file_offset;
                    sl.exp_stride = w.exp_stride;
                    sl.rows = w.rows;
                    sl.cols = w.cols;
                    sl.row_bytes = w.row_bytes;
                    sl.type = w.type;
                    return sl;
                };
                ssd_layers[static_cast<size_t>(l)].n_experts = static_cast<uint32_t>(n_expert_);
                ssd_layers[static_cast<size_t>(l)].separate_up = true;
                ssd_layers[static_cast<size_t>(l)].gate = mk_sl(bp + "ffn_gate_exps.weight", lw.exp_gate);
                ssd_layers[static_cast<size_t>(l)].up   = mk_sl(bp + "ffn_up_exps.weight",   lw.exp_up);
                ssd_layers[static_cast<size_t>(l)].down = mk_sl(bp + "ffn_down_exps.weight", lw.exp_down);
            }
        } else {
            lw.is_moe = false;
            lw.ffn_gate = bind_gguf_linear(meta, shard_bufs, bp + "ffn_gate.weight", true);
            lw.ffn_up   = bind_gguf_linear(meta, shard_bufs, bp + "ffn_up.weight", true);
            lw.ffn_down = bind_gguf_linear(meta, shard_bufs, bp + "ffn_down.weight", true);
            if (n_ff_ <= 0) n_ff_ = static_cast<int>(lw.ffn_gate.rows);
        }
    }

    if (use_ssd) {
        ssd_arena_.init(std::move(ssd_layers), ssd_budget, resident_bytes);
        ssd_arena_.prewarm(4u);
    }

    if (f32_tot > 0) {
        f32_norms_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(f32_tot));
        uint8_t* base = static_cast<uint8_t*>([(id<MTLBuffer>)f32_norms_buf_ contents]);
        for (const auto& pn : pf32) {
            const uint8_t* src = static_cast<const uint8_t*>(gguf_shards_[pn.ent->shard_idx].addr) + pn.ent->file_offset;
            gguf_dequantize_row_to_f32(pn.ent->ggml_type, src, reinterpret_cast<float*>(base + pn.off), pn.dst->count);
            pn.dst->buf = f32_norms_buf_;
        }
        total_bytes += static_cast<size_t>(f32_tot);
    }
}

void UniversalLLM::rebuild_state_descs() {
    state_descs_.clear();
    const size_t eb = (kv_bits_ == 16) ? 2u : 1u;
    size_t kv_tot = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const KvLayer& kvl = kv_[static_cast<size_t>(l)];
        const size_t kb = static_cast<size_t>(kvl.kv_cap) * kvl.n_head_kv * kvl.k_dim * eb;
        const size_t vb = static_cast<size_t>(kvl.kv_cap) * kvl.n_head_kv * kvl.v_dim * eb;
        state_descs_.push_back({kvl.k, kb});
        state_descs_.push_back({kvl.v, vb});
        kv_tot += kb + vb;
        if (kv_bits_ == 8) {
            const size_t ksb = static_cast<size_t>(kvl.kv_cap) * kvl.n_head_kv * (kvl.k_dim / 32u) * 2u;
            const size_t vsb = static_cast<size_t>(kvl.kv_cap) * kvl.n_head_kv * (kvl.v_dim / 32u) * 2u;
            state_descs_.push_back({kvl.ksc, ksb});
            state_descs_.push_back({kvl.vsc, vsb});
            kv_tot += ksb + vsb;
        }
    }
    info_.kv_cache_bytes = kv_tot;
}

void UniversalLLM::alloc_kv_cache() {
    kv_.resize(static_cast<size_t>(n_layers_));
    const size_t eb = (kv_bits_ == 16) ? 2u : 1u;
    const uint64_t ws_gb = ctx_.recommended_max_working_set_size() >> 30;
    const uint32_t moe_cap = (ws_gb >= 32ull) ? 4096u : ((ws_gb >= 16ull) ? 2048u : 1024u);
    const uint32_t dense_cap = (ws_gb >= 16ull || ctx_.is_apple10_m5()) ? 1024u : 512u;
    const uint32_t max_chunk = is_moe_
        ? std::min(moe_cap, std::max(32u, 32768u / static_cast<uint32_t>(std::max(1, topk_))))
        : dense_cap;
    const uint32_t swa_pad = max_chunk + 16u;
    const uint32_t init_full_cap = std::min<uint32_t>(2560u, static_cast<uint32_t>(max_seq_len_));
    for (int l = 0; l < n_layers_; ++l) {
        KvLayer& kvl = kv_[static_cast<size_t>(l)];
        // SWA layers use a bounded ring buffer; full-attention layers start lean (<=2048) and grow lazily on demand!
        kvl.kv_cap = (layers_[static_cast<size_t>(l)].swa_win > 0)
                         ? std::min<uint32_t>(layers_[static_cast<size_t>(l)].swa_win + swa_pad, static_cast<uint32_t>(max_seq_len_))
                         : init_full_cap;
        kvl.k_dim = static_cast<uint32_t>(head_dim_);
        kvl.v_dim = static_cast<uint32_t>(v_head_dim_);
        kvl.n_head_kv = static_cast<uint32_t>(n_head_kv_);

        const size_t kb = static_cast<size_t>(kvl.kv_cap) * kvl.n_head_kv * kvl.k_dim * eb;
        const size_t vb = static_cast<size_t>(kvl.kv_cap) * kvl.n_head_kv * kvl.v_dim * eb;
        kvl.k = ctx_.alloc_private(kb);
        kvl.v = ctx_.alloc_private(vb);
        if (kv_bits_ == 8) {
            const size_t ksb = static_cast<size_t>(kvl.kv_cap) * kvl.n_head_kv * (kvl.k_dim / 32u) * 2u;
            const size_t vsb = static_cast<size_t>(kvl.kv_cap) * kvl.n_head_kv * (kvl.v_dim / 32u) * 2u;
            kvl.ksc = ctx_.alloc_private(ksb);
            kvl.vsc = ctx_.alloc_private(vsb);
        }
    }
    rebuild_state_descs();
}

void UniversalLLM::ensure_kv_capacity(uint32_t need_len) {
    const uint32_t clamped = std::min<uint32_t>(need_len, static_cast<uint32_t>(max_seq_len_));
    bool need_grow = false;
    for (int l = 0; l < n_layers_; ++l) {
        if (layers_[static_cast<size_t>(l)].swa_win == 0 && kv_[static_cast<size_t>(l)].kv_cap < clamped) {
            need_grow = true;
            break;
        }
    }
    if (!need_grow) return;

    const size_t eb = (kv_bits_ == 16) ? 2u : 1u;
    const uint32_t copy_rows = static_cast<uint32_t>(std::max(0, pos_));
    std::vector<KvLayer> next_kv = kv_;
    for (int l = 0; l < n_layers_; ++l) {
        if (layers_[static_cast<size_t>(l)].swa_win != 0 || kv_[static_cast<size_t>(l)].kv_cap >= clamped) continue;
        KvLayer& dst = next_kv[static_cast<size_t>(l)];
        uint32_t nc = std::max<uint32_t>(2048u, dst.kv_cap);
        while (nc < clamped) nc = (nc <= static_cast<uint32_t>(max_seq_len_) / 2u) ? (nc * 2u) : static_cast<uint32_t>(max_seq_len_);
        nc = std::min<uint32_t>(nc, static_cast<uint32_t>(max_seq_len_));
        dst.kv_cap = nc;
        dst.k = ctx_.alloc_private(static_cast<size_t>(nc) * dst.n_head_kv * dst.k_dim * eb);
        dst.v = ctx_.alloc_private(static_cast<size_t>(nc) * dst.n_head_kv * dst.v_dim * eb);
        if (kv_bits_ == 8) {
            dst.ksc = ctx_.alloc_private(static_cast<size_t>(nc) * dst.n_head_kv * (dst.k_dim / 32u) * 2u);
            dst.vsc = ctx_.alloc_private(static_cast<size_t>(nc) * dst.n_head_kv * (dst.v_dim / 32u) * 2u);
        }
    }
    if (copy_rows > 0u) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            for (int l = 0; l < n_layers_; ++l) {
                if (next_kv[static_cast<size_t>(l)].kv_cap == kv_[static_cast<size_t>(l)].kv_cap) continue;
                const KvLayer& src = kv_[static_cast<size_t>(l)];
                const KvLayer& dst = next_kv[static_cast<size_t>(l)];
                const uint32_t rows = std::min(copy_rows, src.kv_cap);
                const size_t kb = static_cast<size_t>(rows) * src.n_head_kv * src.k_dim * eb;
                const size_t vb = static_cast<size_t>(rows) * src.n_head_kv * src.v_dim * eb;
                [bl copyFromBuffer:(id<MTLBuffer>)src.k sourceOffset:0 toBuffer:(id<MTLBuffer>)dst.k destinationOffset:0 size:kb];
                [bl copyFromBuffer:(id<MTLBuffer>)src.v sourceOffset:0 toBuffer:(id<MTLBuffer>)dst.v destinationOffset:0 size:vb];
                if (kv_bits_ == 8) {
                    const size_t ksb = static_cast<size_t>(rows) * src.n_head_kv * (src.k_dim / 32u) * 2u;
                    const size_t vsb = static_cast<size_t>(rows) * src.n_head_kv * (src.v_dim / 32u) * 2u;
                    [bl copyFromBuffer:(id<MTLBuffer>)src.ksc sourceOffset:0 toBuffer:(id<MTLBuffer>)dst.ksc destinationOffset:0 size:ksb];
                    [bl copyFromBuffer:(id<MTLBuffer>)src.vsc sourceOffset:0 toBuffer:(id<MTLBuffer>)dst.vsc destinationOffset:0 size:vsb];
                }
            }
            [bl endEncoding];
            ctx_.commit_and_wait(cb, "univ_llm_kv_grow");
        }
    }
    kv_ = std::move(next_kv);
    rebuild_state_descs();
}

void UniversalLLM::ensure_scratch(uint32_t T) {
    if (T <= scratch_cap_t_) return;
    scratch_cap_t_ = (T <= 64u) ? 64u : ((T + 255u) & ~255u);
    const size_t t   = scratch_cap_t_;
    const size_t H   = static_cast<size_t>(n_embd_);
    const size_t QO  = static_cast<size_t>(n_head_) * static_cast<size_t>(head_dim_);
    const size_t VO  = static_cast<size_t>(n_head_) * static_cast<size_t>(v_head_dim_);
    const size_t KVO = static_cast<size_t>(n_head_kv_) * static_cast<size_t>(std::max(head_dim_, v_head_dim_));
    const size_t FF  = static_cast<size_t>(std::max({n_ff_, n_ff_exp_, n_ff_sh_, 1}));

    buf_x_        = ctx_.alloc_shared(t * H * 4u);
    buf_norm_     = ctx_.alloc_private(t * H * 4u);
    buf_q_        = ctx_.alloc_private(t * QO * 4u);
    buf_k_        = ctx_.alloc_private(t * KVO * 4u);
    buf_v_        = ctx_.alloc_private(t * KVO * 4u);
    buf_q_prep_   = ctx_.alloc_private(t * QO * 4u);
    buf_attn_out_ = ctx_.alloc_private(t * VO * 4u);
    buf_proj_out_ = ctx_.alloc_private(t * H * 4u);
    buf_ffn_g_    = ctx_.alloc_private(t * FF * 4u);
    buf_ffn_u_    = ctx_.alloc_private(t * FF * 4u);
    const size_t ffn_h_t = (lin_.has_metal4() && FF >= 512u && (FF & 3u) == 0u && (H & 15u) == 0u)
                               ? std::min<size_t>(t, 32u)
                               : t;
    buf_ffn_h_    = ctx_.alloc_private(ffn_h_t * FF * 4u);
    buf_act_f16_  = ctx_.alloc_private(t * std::max({H, FF, QO}) * 2u);
    buf_logits_   = ctx_.alloc_shared(static_cast<size_t>(vocab_size_) * 4u);
    buf_argmax_   = ctx_.alloc_shared(16u);

    if (is_mla_) {
        const size_t qa = static_cast<size_t>(std::max(q_lora_rank_, 1));
        const size_t kva = static_cast<size_t>(kv_lora_rank_ + qk_rope_dim_);
        const size_t kvb = static_cast<size_t>(n_head_) * static_cast<size_t>(qk_nope_dim_ + mla_v_dim_);
        buf_qa_  = ctx_.alloc_private(t * qa * 4u);
        buf_kva_ = ctx_.alloc_private(t * kva * 4u);
        buf_kvb_ = ctx_.alloc_private(t * kvb * 4u);
    }

    if (is_moe_) {
        const size_t NE = static_cast<size_t>(std::max(n_expert_, 1));
        const size_t K  = static_cast<size_t>(std::max(topk_, 1));
        const size_t FE = static_cast<size_t>(std::max(n_ff_exp_, 1));
        const size_t FS = static_cast<size_t>(std::max(n_ff_sh_, 1));
        buf_rlog_       = ctx_.alloc_private(t * NE * 4u);
        buf_rids_       = ctx_.alloc_shared(t * K * 4u);
        buf_rids_local_ = ctx_.alloc_shared(t * K * 4u);
        buf_rwts_       = ctx_.alloc_private(t * K * 4u);
        buf_plan_       = ctx_.alloc_shared(kPlanUints * 4u);
        buf_mh_         = ctx_.alloc_private(t * K * FE * 4u);
        buf_mye_        = ctx_.alloc_private(t * K * H * 4u);
        buf_sh_g_       = ctx_.alloc_private(t * FS * 4u);
        buf_sh_u_       = ctx_.alloc_private(t * FS * 4u);
        buf_sh_y_       = ctx_.alloc_private(t * H * 4u);
        buf_sh_gate_    = ctx_.alloc_private(t * 4u);
    }

    // LM head only ever runs at M=1 (or PLD M<=8 via GEMV, never MPP dq_buf), so exclude vocab_size*H
    // from dq_scratch_ pre-allocation (saves 0.74-1.34 GiB dead private GPU memory on every UniversalLLM!).
    size_t max_w_elems = std::max({H * H, FF * H, QO * H, VO * H});
    if (is_moe_) {
        max_w_elems = std::max(max_w_elems, static_cast<size_t>(n_expert_) * H);
    }
    if (is_mla_) {
        max_w_elems = std::max(max_w_elems, static_cast<size_t>(n_head_) * static_cast<size_t>(qk_nope_dim_ + mla_v_dim_) *
                                                static_cast<size_t>(kv_lora_rank_));
    }
    lin_.ensure_scratch(max_w_elems, t * std::max({H, FF, QO}));
}

void UniversalLLM::reset() {
    pos_ = 0;
    token_history_.clear();
    pld_cursor_ = -1;
    pld_cursor_sess_ = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (const auto& d : state_descs_) {
            [bl fillBuffer:(id<MTLBuffer>)d.buf range:NSMakeRange(0, d.bytes) value:0];
        }
        [bl endEncoding];
        ctx_.commit_and_wait(cb, "univ_llm_reset");
    }
}

void UniversalLLM::fill_embeddings(const int* tokens, uint32_t T, id dst_buf) {
    float* dst = static_cast<float*>([(id<MTLBuffer>)dst_buf contents]);
    const float esc = embed_scale_;
    if (T >= 64u) {
        const int vmax = vocab_size_ - 1;
        const size_t H = static_cast<size_t>(n_embd_);
        dispatch_apply(static_cast<size_t>(T), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
            const uint32_t tid = static_cast<uint32_t>(std::clamp(tokens[t], 0, vmax));
            float* row = dst + t * H;
            dequantize_linear_row(tok_embd_, tid, row);
            if (esc != 1.0f) {
                for (size_t i = 0; i < H; ++i) row[i] *= esc;
            }
        });
        return;
    }
    const size_t H = static_cast<size_t>(n_embd_);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t tid = static_cast<uint32_t>(std::clamp(tokens[t], 0, vocab_size_ - 1));
        float* row = dst + static_cast<size_t>(t) * H;
        dequantize_linear_row(tok_embd_, tid, row);
        if (esc != 1.0f) {
            for (size_t i = 0; i < H; ++i) row[i] *= esc;
        }
    }
}

void UniversalLLM::run_batch(const int* tokens, uint32_t T, int logits_mode, int* out_argmax) {
    ensure_kv_capacity(static_cast<uint32_t>(pos_) + T);
    ensure_scratch(T);
    if (logits_mode == 2 && (T > pld_cap_b_ || buf_pld_logits_ == nil)) {
        pld_cap_b_ = std::max<uint32_t>(8u, T);
        buf_pld_logits_ = ctx_.alloc_private(static_cast<size_t>(pld_cap_b_) * static_cast<size_t>(vocab_size_) * 4u);
        buf_pld_argmax_ = ctx_.alloc_shared(static_cast<size_t>(pld_cap_b_) * 4u);
    }
    fill_embeddings(tokens, T, buf_x_);

    const uint32_t H = static_cast<uint32_t>(n_embd_);
    const uint32_t pos0 = static_cast<uint32_t>(pos_);
    const bool concurrent = (T <= 8u);
    const bool shared_f16 = (T >= 9u);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = concurrent
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder];
        auto barrier = [&]() {
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };

        auto linear_uses_f16 = [&](const LinearWeight& w) -> bool {
            if (T < 9u || !w.valid() || w.rows <= 8u || (w.cols & 15u) != 0u) return false;
            if (w.is_mlx()) return true;
            if ((T <= 64u || !lin_.has_metal4()) && ((w.cols & 31u) == 0u) && linear_g4_fused_supported(w.type)) {
                return true;
            }
            return lin_.has_metal4();
        };

        // Track deferred FFN residual from layer l-1 so it fuses directly into layer l's attn_norm (or output_norm)!
        // 0 = none, 1 = plain add (buf_x_ += buf_proj_out_), 2 = post_norm_add (buf_x_ += rmsnorm(buf_proj_out_, pending_post_norm))
        int pending_res = 0;
        NormVec pending_post_norm{};

        for (int l = 0; l < n_layers_; ++l) {
            const LayerWeights& lw = layers_[static_cast<size_t>(l)];
            const KvLayer& kvl = kv_[static_cast<size_t>(l)];

            // 1. Pre-Attention RMSNorm (fused with deferred FFN residual from l-1 + zero-copy direct FP16 on prefill & M=1 Q4 QMV!)
            const bool attn_f16 = (shared_f16 && (lw.is_mla
                ? (lw.q_a_proj.valid() ? (linear_uses_f16(lw.q_a_proj) && linear_uses_f16(lw.kv_a_proj))
                                       : (linear_uses_f16(lw.q_proj)   && linear_uses_f16(lw.kv_a_proj)))
                : (linear_uses_f16(lw.q_proj) && linear_uses_f16(lw.k_proj) && linear_uses_f16(lw.v_proj)))) ||
                (T == 1u && (lw.is_mla
                    ? (lw.q_a_proj.valid() ? (lin_.supports_qmv_q4_f16x(lw.q_a_proj) && lin_.supports_qmv_q4_f16x(lw.kv_a_proj))
                                           : (lin_.supports_qmv_q4_f16x(lw.q_proj)   && lin_.supports_qmv_q4_f16x(lw.kv_a_proj)))
                    : (lin_.supports_qmv_q4_f16x(lw.q_proj) && lin_.supports_qmv_q4_f16x(lw.k_proj) && lin_.supports_qmv_q4_f16x(lw.v_proj))));
            id norm_dst = attn_f16 ? buf_act_f16_ : buf_norm_;
            if (pending_res == 1) {
                blk_.encode_add_rmsnorm(enc, buf_x_, 0, buf_proj_out_, 0, lw.attn_norm, norm_dst, 0, H, T, rms_eps_,
                                        false, 1.0f, attn_f16);
            } else if (pending_res == 2) {
                blk_.encode_post_norm_add_rmsnorm(enc, buf_x_, 0, buf_proj_out_, 0, pending_post_norm, lw.attn_norm,
                                                  norm_dst, 0, H, T, rms_eps_, false, false, 1.0f, attn_f16);
            } else {
                blk_.encode_rmsnorm(enc, buf_x_, 0, lw.attn_norm, norm_dst, 0, H, T, rms_eps_,
                                    false, 1.0f, 0u, 0u, attn_f16);
            }
            pending_res = 0;
            barrier();
            id xh_attn = attn_f16 ? buf_act_f16_ : nil;
            if (shared_f16 && !attn_f16) {
                lin_.encode_act_f16(enc, buf_norm_, 0, buf_act_f16_, 0, T * H);
                xh_attn = buf_act_f16_;
            }

            // 2. Attention (MLA or Standard GQA/MQA/SWA)
            if (lw.is_mla) {
                const uint32_t kva_stride = static_cast<uint32_t>(kv_lora_rank_ + qk_rope_dim_);
                const bool kvb_f16 = (shared_f16 && linear_uses_f16(lw.kv_b_proj)) ||
                                     (T == 1u && lin_.supports_qmv_q4_f16x(lw.kv_b_proj));
                if (lw.q_a_proj.valid()) {
                    lin_.encode_linear(enc, lw.q_a_proj,  buf_norm_, 0, buf_qa_,  0, T, xh_attn);
                    lin_.encode_linear(enc, lw.kv_a_proj, buf_norm_, 0, buf_kva_, 0, T, xh_attn);
                    barrier();
                    blk_.encode_rmsnorm(enc, buf_qa_, 0, lw.q_a_norm, buf_qa_, 0,
                                        static_cast<uint32_t>(q_lora_rank_), T, rms_eps_);
                    blk_.encode_rmsnorm(enc, buf_kva_, 0, lw.kv_a_norm, buf_k_, 0,
                                        static_cast<uint32_t>(kv_lora_rank_), T, rms_eps_,
                                        false, 1.0f, kva_stride, static_cast<uint32_t>(kv_lora_rank_), kvb_f16);
                    barrier();
                    lin_.encode_linear(enc, lw.q_b_proj,  buf_qa_, 0, buf_q_,   0, T);
                    lin_.encode_linear(enc, lw.kv_b_proj, buf_k_,  0, buf_kvb_, 0, T, kvb_f16 ? buf_k_ : nil, 0u);
                    barrier();
                } else {
                    lin_.encode_linear(enc, lw.q_proj,    buf_norm_, 0, buf_q_,   0, T, xh_attn);
                    lin_.encode_linear(enc, lw.kv_a_proj, buf_norm_, 0, buf_kva_, 0, T, xh_attn);
                    barrier();
                    blk_.encode_rmsnorm(enc, buf_kva_, 0, lw.kv_a_norm, buf_k_, 0,
                                        static_cast<uint32_t>(kv_lora_rank_), T, rms_eps_,
                                        false, 1.0f, kva_stride, static_cast<uint32_t>(kv_lora_rank_), kvb_f16);
                    barrier();
                    lin_.encode_linear(enc, lw.kv_b_proj, buf_k_, 0, buf_kvb_, 0, T, kvb_f16 ? buf_k_ : nil, 0u);
                    barrier();
                }

                BlockMlaConfig mc{};
                mc.n_head = static_cast<uint32_t>(n_head_);
                mc.q_lora_rank = static_cast<uint32_t>(q_lora_rank_);
                mc.kv_lora_rank = static_cast<uint32_t>(kv_lora_rank_);
                mc.qk_nope_dim = static_cast<uint32_t>(qk_nope_dim_);
                mc.qk_rope_dim = static_cast<uint32_t>(qk_rope_dim_);
                mc.v_dim = static_cast<uint32_t>(mla_v_dim_);
                mc.rope_mode = rope_mode_;
                mc.kv_cap = kvl.kv_cap;
                mc.kv_bits = static_cast<uint32_t>(kv_bits_);
                mc.eps = rms_eps_;
                mc.mscale = rope_mscale_;
                blk_.encode_mla_prep(enc, buf_q_, buf_kvb_, buf_kva_, buf_inv_freq_, buf_q_prep_,
                                     kvl.k, kvl.v, kvl.ksc, kvl.vsc, T, pos0, mc);
                barrier();
            } else {
                // Concurrent Q || K || V projections (shared FP16 input on prefill!)
                lin_.encode_linear(enc, lw.q_proj, buf_norm_, 0, buf_q_, 0, T, xh_attn);
                lin_.encode_linear(enc, lw.k_proj, buf_norm_, 0, buf_k_, 0, T, xh_attn);
                lin_.encode_linear(enc, lw.v_proj, buf_norm_, 0, buf_v_, 0, T, xh_attn);
                barrier();

                BlockAttnConfig ac{};
                ac.n_head = static_cast<uint32_t>(n_head_);
                ac.n_head_kv = static_cast<uint32_t>(n_head_kv_);
                ac.head_dim = static_cast<uint32_t>(head_dim_);
                ac.v_head_dim = static_cast<uint32_t>(v_head_dim_);
                ac.rot_dim = static_cast<uint32_t>(rot_dim_);
                ac.rope_mode = lw.is_nope ? 0u : rope_mode_;
                ac.kv_cap = kvl.kv_cap;
                ac.swa_win = lw.swa_win;
                ac.kv_bits = static_cast<uint32_t>(kv_bits_);
                ac.eps = rms_eps_;
                ac.mscale = (lw.use_local_rope && buf_inv_freq_local_ != nil) ? rope_local_mscale_ : rope_mscale_;
                ac.attn_temp_scale = lw.is_nope ? attn_temp_scale_ : 0.0f;
                ac.attn_floor_scale = attn_floor_scale_;
                ac.has_qk_norm = has_qk_norm_ && ((lw.q_norm.valid() && lw.k_norm.valid()) ||
                                                  (family_ == "llama4" && !lw.is_nope));
                ac.qk_norm_add_one = qk_norm_add_one_;
                id inv_freq_use = (lw.use_local_rope && buf_inv_freq_local_ != nil) ? buf_inv_freq_local_ : buf_inv_freq_;
                blk_.encode_qkv_prep(enc, buf_q_, buf_k_, buf_v_,
                                     lw.q_bias, lw.k_bias, lw.v_bias,
                                     lw.q_norm, lw.k_norm,
                                     inv_freq_use, buf_q_prep_,
                                     kvl.k, kvl.v, kvl.ksc, kvl.vsc, T, pos0, ac);
                barrier();
            }

            BlockAttnConfig ac{};
            ac.n_head = static_cast<uint32_t>(n_head_);
            ac.n_head_kv = static_cast<uint32_t>(n_head_kv_);
            ac.head_dim = static_cast<uint32_t>(head_dim_);
            ac.v_head_dim = static_cast<uint32_t>(v_head_dim_);
            ac.kv_cap = kvl.kv_cap;
            ac.swa_win = lw.swa_win;
            ac.kv_bits = static_cast<uint32_t>(kv_bits_);
            ac.scale = attn_scale_;
            ac.softcap = attn_softcap_;
            const bool want_attn_f16 = (shared_f16 && linear_uses_f16(lw.o_proj)) ||
                                       (T == 1u && lin_.supports_qmv_q4_f16x(lw.o_proj));
            const bool attn_is_f16 = blk_.encode_attn_causal(
                enc, buf_q_prep_, kvl.k, kvl.v, kvl.ksc, kvl.vsc, buf_attn_out_, T, pos0, ac, want_attn_f16);
            barrier();

            lin_.encode_linear(enc, lw.o_proj, buf_attn_out_, 0, buf_proj_out_, 0, T,
                               attn_is_f16 ? buf_attn_out_ : nil, 0u);
            barrier();
            if (lw.o_bias.valid()) {
                blk_.encode_add_bias(enc, buf_proj_out_, 0, lw.o_bias, H, T);
                barrier();
            }

            // 3. Attention residual + Pre-FFN RMSNorm (fused post-norm+rmsnorm + direct FP16 on prefill & M=1 Q4 QMV!)
            const bool m4_moe = lw.is_moe && lin_.use_m4_moe(T, lw.exp_gate);
            const bool ffn_m1_q4_f16x = (T == 1u) && !lw.is_moe && (ffn_act_mode_ == 0u) &&
                                        lin_.supports_qmv_q4_f16x(lw.ffn_gate) &&
                                        lin_.supports_qmv_q4_f16x(lw.ffn_up) &&
                                        lin_.supports_qmv_q4_f16x(lw.ffn_down);
            const bool ffn_f16 = (shared_f16 && (!lw.is_moe
                ? (linear_uses_f16(lw.ffn_gate) && linear_uses_f16(lw.ffn_up))
                : (m4_moe && linear_uses_f16(lw.router_w) &&
                   (!lw.has_shexp || (linear_uses_f16(lw.sh_gate) && linear_uses_f16(lw.sh_up) &&
                                      (!lw.has_sh_gate || linear_uses_f16(lw.sh_gate_inp))))))) ||
                ffn_m1_q4_f16x;
            id ffn_norm_dst = ffn_f16 ? buf_act_f16_ : buf_norm_;
            if (lw.has_post_norms) {
                blk_.encode_post_norm_add_rmsnorm(enc, buf_x_, 0, buf_proj_out_, 0,
                                                  lw.post_attn_norm, lw.ffn_norm, ffn_norm_dst, 0, H, T, rms_eps_,
                                                  false, false, 1.0f, ffn_f16);
                barrier();
            } else {
                blk_.encode_add_rmsnorm(enc, buf_x_, 0, buf_proj_out_, 0, lw.ffn_norm, ffn_norm_dst, 0, H, T, rms_eps_,
                                        false, 1.0f, ffn_f16);
                barrier();
            }
            id xh_ffn = ffn_f16 ? buf_act_f16_ : nil;
            if (shared_f16 && !ffn_f16) {
                lin_.encode_act_f16(enc, buf_norm_, 0, buf_act_f16_, 0, T * H);
                xh_ffn = buf_act_f16_;
            }

            // 4. Dense FFN or MoE (with optional SSD MoE Streaming Arena!)
            if (!lw.is_moe) {
                const bool can_fused = (T == 1u) && (lw.ffn_gate.type == lw.ffn_up.type) &&
                                       (lw.ffn_gate.mlx_bits == lw.ffn_up.mlx_bits) &&
                                       (lw.ffn_gate.is_mlx() || linear_g4_fused_supported(lw.ffn_gate.type));
                const bool down_reads_f16 = lw.ffn_down.rows > 8u &&
                    (lw.ffn_down.is_mlx()
                        ? ((lw.ffn_down.cols & 15u) == 0u)
                        : ((T <= 64u)
                            ? (((lw.ffn_down.cols & 31u) == 0u) && linear_g4_fused_supported(lw.ffn_down.type))
                            : ((lw.ffn_down.cols & 15u) == 0u)));
                const bool can_f16_ffn = (T >= 32u) && lin_.has_metal4() && (xh_ffn != nil) &&
                                         down_reads_f16 &&
                                         (lw.ffn_gate.rows >= 512u) && ((lw.ffn_gate.cols & 15u) == 0u) &&
                                         (lw.ffn_up.rows == lw.ffn_gate.rows) && (lw.ffn_up.cols == lw.ffn_gate.cols) &&
                                         (((T * lw.ffn_gate.rows) & 3u) == 0u) &&
                                         (lw.ffn_gate.is_mlx() || linear_ggml_suffix(lw.ffn_gate.type) != nullptr) &&
                                         (lw.ffn_up.is_mlx()   || linear_ggml_suffix(lw.ffn_up.type)   != nullptr);
                if (ffn_m1_q4_f16x && xh_ffn != nil) {
                    lin_.encode_fused_gu1_f16x(enc, lw.ffn_gate, lw.ffn_up, xh_ffn, 0, buf_ffn_h_, 0);
                    barrier();
                    lin_.encode_linear(enc, lw.ffn_down, buf_ffn_h_, 0, buf_proj_out_, 0, 1u, buf_ffn_h_, 0);
                    barrier();
                } else if (can_fused) {
                    lin_.encode_fused_gu1(enc, lw.ffn_gate, lw.ffn_up, buf_norm_, 0, buf_ffn_h_, 0,
                                          /*is_silu=*/ffn_act_mode_ == 0u, buf_ffn_g_, buf_ffn_u_);
                    barrier();
                    lin_.encode_linear(enc, lw.ffn_down, buf_ffn_h_, 0, buf_proj_out_, 0, T);
                    barrier();
                } else if (can_f16_ffn) {
                    // Direct FP16 Gate+Up -> in-place FP16 act*mul -> FP16-input Down (3x less FFN DRAM traffic!)
                    lin_.encode_linear_f16(enc, lw.ffn_gate, xh_ffn, 0, buf_ffn_g_, 0, T);
                    lin_.encode_linear_f16(enc, lw.ffn_up,   xh_ffn, 0, buf_ffn_u_, 0, T);
                    barrier();
                    blk_.encode_ffn_act_f16(enc, buf_ffn_g_, 0, buf_ffn_u_, 0, T * lw.ffn_gate.rows, ffn_act_mode_);
                    barrier();
                    lin_.encode_linear(enc, lw.ffn_down, buf_ffn_g_, 0, buf_proj_out_, 0, T, buf_ffn_g_, 0);
                    barrier();
                } else {
                    const size_t need_h = static_cast<size_t>(T) * static_cast<size_t>(lw.ffn_gate.rows) * 4u;
                    if ([(id<MTLBuffer>)buf_ffn_h_ length] < need_h) {
                        buf_ffn_h_ = ctx_.alloc_private(need_h);
                    }
                    lin_.encode_linear(enc, lw.ffn_gate, buf_norm_, 0, buf_ffn_g_, 0, T, xh_ffn);
                    lin_.encode_linear(enc, lw.ffn_up,   buf_norm_, 0, buf_ffn_u_, 0, T, xh_ffn);
                    barrier();
                    blk_.encode_ffn_act(enc, buf_ffn_g_, 0, buf_ffn_u_, 0, buf_ffn_h_, 0, T * lw.ffn_gate.rows, ffn_act_mode_);
                    barrier();
                    lin_.encode_linear(enc, lw.ffn_down, buf_ffn_h_, 0, buf_proj_out_, 0, T);
                    barrier();
                }
                // Defer FFN residual add to fuse directly into next layer's attn_norm (or final output_norm)!
                if (lw.has_post_norms && lw.post_ffn_norm.valid()) {
                    pending_res = 2;
                    pending_post_norm = lw.post_ffn_norm;
                } else {
                    pending_res = 1;
                }
            } else {
                // Wave A: overlap router || shared-expert gate/up || shared-expert gate_inp!
                lin_.encode_linear(enc, lw.router_w, buf_norm_, 0, buf_rlog_, 0, T, xh_ffn);
                bool sh_fused = false;
                if (lw.has_shexp) {
                    sh_fused = (T == 1u) && (lw.sh_gate.type == lw.sh_up.type) &&
                               (lw.sh_gate.mlx_bits == lw.sh_up.mlx_bits) &&
                               (lw.sh_gate.is_mlx() || linear_g4_fused_supported(lw.sh_gate.type));
                    if (sh_fused) {
                        lin_.encode_fused_gu1(enc, lw.sh_gate, lw.sh_up, buf_norm_, 0, buf_sh_g_, 0,
                                              ffn_act_mode_ == 0u);
                    } else {
                        lin_.encode_linear(enc, lw.sh_gate, buf_norm_, 0, buf_sh_g_, 0, T, xh_ffn);
                        lin_.encode_linear(enc, lw.sh_up,   buf_norm_, 0, buf_sh_u_, 0, T, xh_ffn);
                    }
                    if (lw.has_sh_gate) {
                        lin_.encode_linear(enc, lw.sh_gate_inp, buf_norm_, 0, buf_sh_gate_, 0, T, xh_ffn);
                    }
                }
                barrier();

                // Wave B: overlap MoE route || shared-expert activation (or sh_down directly on T==1 fused non-SSD!)
                const bool m4 = m4_moe;
                const uint32_t tile_m = m4 ? 64u : 0u;
                const uint32_t ff_e = static_cast<uint32_t>(n_ff_exp_);
                const uint32_t gx_gu = m4 ? ((ff_e + 31u) / 32u) : ((ff_e + 15u) / 16u);
                const uint32_t gx_dn = m4 ? ((H + 63u) / 64u)    : ((H + 31u) / 32u);

                BlockMoeConfig mcfg{};
                mcfg.n_expert = static_cast<uint32_t>(n_expert_);
                mcfg.topk = static_cast<uint32_t>(topk_);
                mcfg.mode = moe_route_mode_;
                mcfg.n_group = moe_n_group_;
                mcfg.topk_group = moe_topk_group_;
                mcfg.norm_topk = moe_norm_topk_;
                mcfg.routed_scale = moe_routed_scale_;
                mcfg.is_silu = (ffn_act_mode_ == 0u);
                blk_.encode_moe_route(enc, buf_rlog_, lw.router_bias, buf_rids_, buf_rwts_, buf_plan_, T, mcfg, gx_gu, gx_dn);
                bool sh_down_done = false;
                if (lw.has_shexp) {
                    if (sh_fused && !lw.ssd_streamed) {
                        lin_.encode_linear(enc, lw.sh_down, buf_sh_g_, 0, buf_sh_y_, 0, T);
                        sh_down_done = true;
                    } else if (!sh_fused) {
                        blk_.encode_ffn_act(enc, buf_sh_g_, 0, buf_sh_u_, 0, buf_sh_g_, 0, T * lw.sh_gate.rows, ffn_act_mode_);
                    }
                }
                barrier();

                LinearWeight act_g = lw.exp_gate, act_u = lw.exp_up, act_d = lw.exp_down;
                uint32_t act_ne = static_cast<uint32_t>(n_expert_);
                id rids_for_plan = buf_rids_;

                if (lw.ssd_streamed && ssd_arena_.active()) {
                    // Flush router results -> gather only unique active experts via F_NOCACHE NVMe LRU cache!
                    [enc endEncoding];
                    ctx_.commit_and_wait(cb, "univ_llm_ssd_route");

                    const int32_t* raw_rids = static_cast<const int32_t*>([(id<MTLBuffer>)buf_rids_ contents]);
                    int32_t* loc_rids = static_cast<int32_t*>([(id<MTLBuffer>)buf_rids_local_ contents]);
                    SsdActiveWeights gathered = ssd_arena_.gather_layer(
                        static_cast<uint32_t>(l), raw_rids, T * static_cast<uint32_t>(topk_), loc_rids);
                    act_g = gathered.gate;
                    act_u = gathered.up;
                    act_d = gathered.down;
                    act_ne = gathered.n_unique;
                    rids_for_plan = buf_rids_local_;
                    if (T == 1u) {
                        uint32_t* pl = static_cast<uint32_t*>([(id<MTLBuffer>)buf_plan_ contents]);
                        for (uint32_t k = 0; k < static_cast<uint32_t>(topk_); ++k) {
                            pl[8u + k] = static_cast<uint32_t>(loc_rids[k]);
                        }
                    }

                    cb = ctx_.new_command_buffer();
                    enc = concurrent
                        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                        : [cb computeCommandEncoder];
                }

                // Wave C: overlap MoE plan build || shared-expert down projection (skipped completely on T==1 fused!)
                const bool need_wave_c = (T >= 2u) || (lw.has_shexp && !sh_down_done) || (m4 && xh_ffn == nil);
                if (need_wave_c) {
                    if (T >= 2u) {
                        blk_.encode_moe_plan_build(enc, rids_for_plan, buf_plan_, T, static_cast<uint32_t>(topk_),
                                                   act_ne, gx_gu, gx_dn, tile_m);
                    }
                    if (lw.has_shexp && !sh_down_done) {
                        lin_.encode_linear(enc, lw.sh_down, buf_sh_g_, 0, buf_sh_y_, 0, T);
                    }
                    if (m4 && xh_ffn == nil) {
                        lin_.encode_act_f16(enc, buf_norm_, 0, buf_act_f16_, 0, T * H);
                        xh_ffn = buf_act_f16_;
                    }
                    barrier();
                }

                // Wave D & E: MoE Gate/Up -> Down -> Combine (FP16 moe_h on MLX Metal 4 cuts MoE DRAM 2x!)
                const bool moe_h16 = m4 && act_g.is_mlx() && act_d.is_mlx() && ((ff_e & 7u) == 0u);
                const uint32_t moe_tile_word = tile_m | (moe_h16 ? (1u << 17) : 0u);
                lin_.encode_moe_gu(enc, act_g, act_u, lw.separate_up_exps,
                                   buf_norm_, 0, m4 ? xh_ffn : nil, 0,
                                   buf_mh_, 0, buf_plan_, T, static_cast<uint32_t>(topk_), act_ne,
                                   mcfg.is_silu, moe_tile_word);
                barrier();
                lin_.encode_moe_dn(enc, act_d, buf_mh_, 0, buf_mye_, 0, buf_plan_,
                                   T, static_cast<uint32_t>(topk_), act_ne, moe_tile_word);
                barrier();

                if (lw.has_post_norms && lw.post_ffn_norm.valid()) {
                    blk_.encode_moe_combine(enc, buf_mye_, buf_rwts_, buf_sh_y_, buf_sh_gate_, buf_proj_out_,
                                            H, T, static_cast<uint32_t>(topk_), lw.has_shexp, lw.has_sh_gate, false);
                    barrier();
                    pending_res = 2;
                    pending_post_norm = lw.post_ffn_norm;
                } else {
                    blk_.encode_moe_combine(enc, buf_mye_, buf_rwts_, buf_sh_y_, buf_sh_gate_, buf_x_,
                                            H, T, static_cast<uint32_t>(topk_), lw.has_shexp, lw.has_sh_gate, true);
                    barrier();
                }
            }
        }

        if (logits_mode == 1) {
            const uint64_t last_off = static_cast<uint64_t>(T - 1u) * static_cast<uint64_t>(H) * 4ull;
            const bool lmh_f16x = lin_.supports_qmv_q4_f16x(lm_head_);
            id out_norm_dst = lmh_f16x ? buf_act_f16_ : buf_norm_;
            if (pending_res == 1) {
                blk_.encode_add_rmsnorm(enc, buf_x_, last_off, buf_proj_out_, last_off,
                                        output_norm_, out_norm_dst, 0, H, 1u, rms_eps_, false, 1.0f, lmh_f16x);
            } else if (pending_res == 2) {
                blk_.encode_post_norm_add_rmsnorm(enc, buf_x_, last_off, buf_proj_out_, last_off,
                                                  pending_post_norm, output_norm_, out_norm_dst, 0, H, 1u, rms_eps_,
                                                  false, false, 1.0f, lmh_f16x);
            } else {
                blk_.encode_rmsnorm(enc, buf_x_, last_off, output_norm_, out_norm_dst, 0, H, 1u, rms_eps_,
                                    false, 1.0f, 0u, 0u, lmh_f16x);
            }
            barrier();
            lin_.encode_linear(enc, lm_head_, buf_norm_, 0, buf_logits_, 0, 1u, lmh_f16x ? buf_act_f16_ : nil, 0u);
            if (logit_softcap_ > 0.0f) {
                barrier();
                blk_.encode_softcap(enc, buf_logits_, 0, static_cast<uint32_t>(vocab_size_), logit_softcap_);
            }
            if (out_argmax) {
                barrier();
                blk_.encode_argmax(enc, buf_logits_, 0, buf_argmax_, static_cast<uint32_t>(vocab_size_));
            }
        } else if (logits_mode == 2) {
            // Single-CB fused PLD verification: batched RMSNorm (w/ deferred residual!) + LM head + batched GPU argmax!
            if (pending_res == 1) {
                blk_.encode_add_rmsnorm(enc, buf_x_, 0, buf_proj_out_, 0, output_norm_, buf_norm_, 0, H, T, rms_eps_);
            } else if (pending_res == 2) {
                blk_.encode_post_norm_add_rmsnorm(enc, buf_x_, 0, buf_proj_out_, 0,
                                                  pending_post_norm, output_norm_, buf_norm_, 0, H, T, rms_eps_);
            } else {
                blk_.encode_rmsnorm(enc, buf_x_, 0, output_norm_, buf_norm_, 0, H, T, rms_eps_);
            }
            barrier();
            lin_.encode_linear(enc, lm_head_, buf_norm_, 0, buf_pld_logits_, 0, T);
            barrier();
            blk_.encode_argmax_batch(enc, buf_pld_logits_, 0, buf_pld_argmax_, static_cast<uint32_t>(vocab_size_), T);
        }

        [enc endEncoding];
        const char* tag = (logits_mode == 2) ? "univ_llm_pld" : ((T == 1u) ? "univ_llm_m1" : "univ_llm_pf");
        ctx_.commit_and_wait(cb, tag);
    }

    if (logits_mode == 1 && out_argmax) {
        *out_argmax = static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_ contents])[0];
    } else if (logits_mode == 2 && out_argmax) {
        const int32_t* ids = static_cast<const int32_t*>([(id<MTLBuffer>)buf_pld_argmax_ contents]);
        for (uint32_t i = 0; i < T; ++i) out_argmax[i] = ids[i];
    }
}

const float* UniversalLLM::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    if (n_tokens <= 0) return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    const double t0 = now_ms();
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("UniversalLLM: sequence length exceeds max_seq_len=" + std::to_string(max_seq_len_));
    }
    // Pre-grow KV capacity once before prefill chunks (+256 decode headroom) so Decode token #1 never stalls!
    ensure_kv_capacity(static_cast<uint32_t>(pos_ + n_tokens) + (n_tokens > 1 ? 256u : 0u));

    const uint64_t ws_gb = ctx_.recommended_max_working_set_size() >> 30;
    // Dense models saturate 40 GPU cores by M=1024 while keeping FF activations (1024*FF*2 <= 28 MiB) SLC-resident
    // (M=2827..4096 blows SLC on FF=12288..14336 models like Qwen3-8B/Mistral-7B and bloats scratch/SWA RAM).
    // MoE models benefit from larger batches (up to 4096) to fill per-expert GEMM tiles.
    const int moe_cap = (ws_gb >= 32ull) ? 4096 : ((ws_gb >= 16ull) ? 2048 : 1024);
    const int dense_cap = (ws_gb >= 16ull || ctx_.is_apple10_m5()) ? 1024 : 512;
    const int max_chunk = is_moe_ ? std::min(moe_cap, std::max(32, 32768 / std::max(1, topk_))) : dense_cap;
    int off = 0;
    while (off < n_tokens) {
        const int chunk = std::min(n_tokens - off, max_chunk);
        const bool is_last = (off + chunk == n_tokens);
        run_batch(tokens + off, static_cast<uint32_t>(chunk), is_last ? 1 : 0, is_last ? out_argmax : nullptr);
        pos_ += chunk;
        off += chunk;
    }

    if (enable_pld_) {
        suffix_cache_.push_session_tokens(tokens, n_tokens);
        token_history_.insert(token_history_.end(), tokens, tokens + n_tokens);
    }
    if (stats) {
        stats->gpu_ms = now_ms() - t0;
        stats->tokens_processed = n_tokens;
    }
    return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int UniversalLLM::forward_greedy(int token, StepStats* stats) {
    int am = 0;
    (void)forward(&token, 1, &am, stats);
    return am;
}

void UniversalLLM::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    out_tokens.clear();
    const double t0 = now_ms();
    if (!enable_pld_ || pos_ + 8 > max_seq_len_) {
        int tok = forward_greedy(anchor_token, stats);
        out_tokens.push_back(tok);
        if (stats) { stats->mtp_drafted = 0; stats->mtp_accepted = 0; }
        return;
    }

    std::vector<int> draft;
    const auto lr = suffix_cache_.lookup(token_history_, anchor_token, -1, 6, pld_cursor_, pld_cursor_sess_);
    if (lr.n_branches > 0 && lr.b[0].cont_len > 0) {
        const int take = std::min(lr.b[0].cont_len, 6);
        draft.assign(lr.b[0].cont, lr.b[0].cont + take);
    }

    if (draft.empty()) {
        int tok = forward_greedy(anchor_token, stats);
        out_tokens.push_back(tok);
        if (stats) { stats->mtp_drafted = 0; stats->mtp_accepted = 0; }
        return;
    }

    // Verify anchor + draft in ONE single GPU command buffer (zero per-round alloc, batched GPU argmax!).
    // Standard attention has no recurrent state to roll back: incrementing pos_ by n_keep discards suffix KV!
    std::vector<int> batch;
    batch.reserve(1u + draft.size());
    batch.push_back(anchor_token);
    batch.insert(batch.end(), draft.begin(), draft.end());
    const uint32_t B = static_cast<uint32_t>(batch.size());

    int argmax_ids[8] = {};
    run_batch(batch.data(), B, 2, argmax_ids);

    int accepted = 0;
    for (uint32_t i = 0; i < B; ++i) {
        const int best = argmax_ids[i];
        out_tokens.push_back(best);
        if (i < draft.size() && best == draft[i]) {
            ++accepted;
        } else {
            break;
        }
    }

    const int n_keep = accepted + 1;
    pos_ += n_keep;
    suffix_cache_.push_session_tokens(batch.data(), n_keep);
    token_history_.insert(token_history_.end(), batch.begin(), batch.begin() + n_keep);

    if (stats) {
        stats->gpu_ms = now_ms() - t0;
        stats->tokens_processed = n_keep;
        stats->mtp_drafted = static_cast<int>(draft.size());
        stats->mtp_accepted = accepted;
        stats->pld_hits = (accepted > 0) ? 1 : 0;
    }
}

bool UniversalLLM::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    std::vector<StateBufferDesc> active;
    active.reserve(state_descs_.size());
    const size_t eb = (kv_bits_ == 16) ? 2u : 1u;
    const uint32_t cur_pos = static_cast<uint32_t>(std::max(0, pos_));
    for (int l = 0; l < n_layers_; ++l) {
        const KvLayer& kvl = kv_[static_cast<size_t>(l)];
        const uint32_t rows = std::min(cur_pos, kvl.kv_cap);
        active.push_back({kvl.k, static_cast<size_t>(rows) * kvl.n_head_kv * kvl.k_dim * eb});
        active.push_back({kvl.v, static_cast<size_t>(rows) * kvl.n_head_kv * kvl.v_dim * eb});
        if (kv_bits_ == 8) {
            active.push_back({kvl.ksc, static_cast<size_t>(rows) * kvl.n_head_kv * (kvl.k_dim / 32u) * 2u});
            active.push_back({kvl.vsc, static_cast<size_t>(rows) * kvl.n_head_kv * (kvl.v_dim / 32u) * 2u});
        }
    }
    return prefix_cache_.save_disk(path, compute_model_hash(info_), arch_hash_, tokens, active, pos_);
}

bool UniversalLLM::load_state_from_file(const std::string& path, std::vector<int>& out_tokens) {
    const uint64_t mhash = compute_model_hash(info_);
    int peek_pos = 0;
    uint32_t peek_ntok = 0;
    if (BlockPrefixCache::peek_disk_meta(path, mhash, arch_hash_, &peek_pos, &peek_ntok)) {
        const uint32_t need = static_cast<uint32_t>(std::max(peek_pos, static_cast<int>(peek_ntok)));
        if (need > 0u) ensure_kv_capacity(need);
    }
    int loaded_pos = 0;
    if (!prefix_cache_.load_disk(path, mhash, arch_hash_, out_tokens, state_descs_, &loaded_pos)) return false;
    pos_ = (loaded_pos > 0) ? loaded_pos : static_cast<int>(out_tokens.size());
    token_history_ = out_tokens;
    pld_cursor_ = -1;
    if (enable_pld_ && !out_tokens.empty()) {
        suffix_cache_.push_session_tokens(out_tokens.data(), static_cast<int>(out_tokens.size()));
    }
    return true;
}

bool UniversalLLM::save_ram_snapshot(const std::vector<int>& tokens,
                                     const std::vector<uint64_t>&,
                                     int pin_priority) {
    // Copy only the active populated prefix rows [0 .. min(pos_, kv_cap)) instead of all max_seq_len empty slots!
    std::vector<StateBufferDesc> active;
    active.reserve(state_descs_.size());
    const size_t eb = (kv_bits_ == 16) ? 2u : 1u;
    const uint32_t cur_pos = static_cast<uint32_t>(std::max(0, pos_));
    for (int l = 0; l < n_layers_; ++l) {
        const KvLayer& kvl = kv_[static_cast<size_t>(l)];
        const uint32_t rows = std::min(cur_pos, kvl.kv_cap);
        active.push_back({kvl.k, static_cast<size_t>(rows) * kvl.n_head_kv * kvl.k_dim * eb});
        active.push_back({kvl.v, static_cast<size_t>(rows) * kvl.n_head_kv * kvl.v_dim * eb});
        if (kv_bits_ == 8) {
            active.push_back({kvl.ksc, static_cast<size_t>(rows) * kvl.n_head_kv * (kvl.k_dim / 32u) * 2u});
            active.push_back({kvl.vsc, static_cast<size_t>(rows) * kvl.n_head_kv * (kvl.v_dim / 32u) * 2u});
        }
    }
    return prefix_cache_.save_ram(tokens, active, pos_, pin_priority);
}

int UniversalLLM::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                            std::vector<int>& out_tokens,
                                            const std::vector<uint64_t>&,
                                            std::vector<uint64_t>*) {
    int restored_pos = 0;
    int matched = prefix_cache_.restore_best_ram(target_tokens, out_tokens, state_descs_, &restored_pos);
    if (matched > 0) {
        pos_ = (restored_pos > 0) ? restored_pos : matched;
        token_history_ = out_tokens;
        pld_cursor_ = -1;
    }
    return matched;
}

void UniversalLLM::clear_ram_snapshots() {
    prefix_cache_.clear_ram();
}

void UniversalLLM::add_suffix_corpus(const int* tokens, int n_tokens) {
    if (enable_pld_ && tokens && n_tokens > 0) {
        suffix_cache_.add_repo_doc(tokens, n_tokens);
    }
}

} // namespace mi
