#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen38.hpp"
#include "rawmetal_abi.h"
#include "ane_builder.hpp"
#include "gguf_loader.hpp"
#include "json.hpp"
#include "ollama_loader.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cerrno>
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
#include <sys/sysctl.h>
#include <unistd.h>
#include <unordered_set>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mi {

namespace {

static inline bool rawmetal_profile_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("RAWMETAL_PROFILE");
        return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

static inline uint32_t clamp_tg_width(id pso_id, uint32_t desired) {
    const uint32_t max_tg = static_cast<uint32_t>([(id<MTLComputePipelineState>)pso_id maxTotalThreadsPerThreadgroup]);
    return std::max<uint32_t>(32u, std::min<uint32_t>(desired, max_tg & ~31u));
}

static inline uint64_t query_physical_ram_bytes() {
    if (const char* sim = std::getenv("RAWMETAL_SIMULATE_RAM_GB"); sim && sim[0] != '\0') {
        char* endp = nullptr;
        const double gb = std::strtod(sim, &endp);
        if (endp != sim && gb > 0.0 && std::isfinite(gb)) {
            return static_cast<uint64_t>(gb * 1024.0 * 1024.0 * 1024.0);
        }
    }
    uint64_t mem_bytes = 0;
    size_t len = sizeof(mem_bytes);
    if (sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 && len == sizeof(mem_bytes)) {
        return mem_bytes;
    }
    return 0;
}

static inline uint64_t estimate_model_safetensors_bytes(const std::string& model_dir) {
    if (model_dir.empty()) return 0;
    if (is_gguf_model_spec(model_dir)) {
        try {
            return parse_gguf_model(model_dir).total_bytes;
        } catch (...) {
            return 0;
        }
    }
    if (is_ollama_model_spec(model_dir)) {
        try {
            return parse_ollama_manifest(model_dir).total_tensor_bytes;
        } catch (...) {
            return 0;
        }
    }
    std::error_code ec;
    uint64_t total = 0;
    for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (entry.is_regular_file(fec) && !fec && entry.path().extension() == ".safetensors") {
            const uint64_t sz = entry.file_size(fec);
            if (!fec) total += sz;
        }
    }
    return total;
}

static inline bool can_access_aned_cache(int* out_errno = nullptr) {
    if (const char* sim = std::getenv("RAWMETAL_SIMULATE_SIP"); sim && std::strcmp(sim, "1") == 0) {
        if (out_errno) *out_errno = EPERM;
        return false;
    }
    if (access("/Library/Caches/com.apple.aned", R_OK | X_OK) == 0) {
        if (out_errno) *out_errno = 0;
        return true;
    }
    if (out_errno) *out_errno = errno;
    return false;
}

// Core cross-shader ABI structs (QmmParams, QmmSkParams, QmmSkNormParams, EmbedParams, NormParams,
// FullAttnParams, QuestParams, KvCopyPageParams, KvPagedTransferParams, VerifyCompactParams,
// DraftSampleParams, DraftBatchParams, UnifiedAttnParams, AneShareParams, BitScreenParams)
// live in shaders/rawmetal_abi.h (shared between C++20 host and Metal shaders).
struct GdnConvParams { uint32_t M, C; };
struct GdnPrepParams { uint32_t M, Hk, Dk, Hv, C; float eps; };
struct GdnRecParams { uint32_t M, Hk, Hv, Dk, Dv, C; };
struct GdnNormParams { uint32_t M, Hv, Dv; float eps; };
struct ScatterEmbedParams { uint32_t count, D; };
struct MtpConcatParams { uint32_t M, D; float eps; uint32_t V; };
struct AnePackParams { uint32_t M, block_rows, D, PW, has_inv1; float eps; };
struct AneAddParams { uint32_t M, D, num_pieces; };
struct AneAddNormParams { uint32_t M, D, num_pieces; float eps; };
struct WideTreeRoPEParams {
    uint32_t depth_base_pos;
    uint32_t node_start;
    uint32_t pad0;
    uint32_t pad1;
    uint16_t depth[192];
};
static_assert(sizeof(WideTreeRoPEParams) == 400, "WideTreeRoPEParams ABI must be 400 bytes");
struct MtpGatherParams {
    uint32_t B, D;
    float    eps;
    uint32_t V;
    uint32_t in_tok_idx[8];
    uint32_t in_hid_idx[8];
    uint32_t out_hid_idx[8];
};
static constexpr uint32_t GDN_REPLAY_FLAG_SKIP_Q_OUT      = 1u << 0;
static constexpr uint32_t GDN_REPLAY_FLAG_CONV_STATE_ONLY = 1u << 1;
struct PathReplayParams { uint32_t len, pre_pos, Hkv, D, kv_bits, pad0, pad1, pad2; uint32_t path[16]; };
struct GdnWyParams {
    uint32_t M, Hk, Hv, Dk, Dv, num_chunks, sr_salt, flags;
};
static_assert(sizeof(GdnWyParams) == 32, "GdnWyParams ABI must be 32 bytes");
struct GdnTreeWyParams {
    uint32_t M, Hk, Hv, Dk, Dv, v_stride, v_offset, slot_base, out_base, pad0, pad1, pad2;
    int32_t  parent[8];
    uint32_t mask[8];
};
static_assert(sizeof(GdnTreeWyParams) == 112, "GdnTreeWyParams ABI must be 112 bytes");
struct GdnTreeWyCommitParams {
    uint32_t len, Hk, Hv, Dk, Dv, k_slot_base, u_slot_base, sr_salt;
    uint16_t path[192];
};
static_assert(sizeof(GdnTreeWyCommitParams) == 416, "GdnTreeWyCommitParams ABI must be 416 bytes");
struct GdnTreeWy64Params {
    uint32_t M, Hk, Hv, Dk, Dv, v_stride, v_offset, slot_base, out_base, pad0, pad1, pad2;
    int16_t  parent[64];
    uint64_t mask64[64];
};
static_assert(sizeof(GdnTreeWy64Params) == 688, "GdnTreeWy64Params ABI must be 688 bytes");
struct AneBufAddNormParams {
    uint32_t M, D, num_pieces, stride_half0, stride_half1;
    float    eps;
    uint32_t tok_offset, pad0;
};
static_assert(sizeof(AneBufAddNormParams) == 32, "AneBufAddNormParams ABI must be 32 bytes");
struct AneBufPackParams {
    uint32_t M, D, PW, block_rows, stride_half, has_inv1;
    float    eps;
    uint32_t tok_offset;
};
static_assert(sizeof(AneBufPackParams) == 32, "AneBufPackParams ABI must be 32 bytes");
struct DFlashNormParams { uint32_t M, D; float eps; };
struct DFlashConvParams { uint32_t M, D, group_size, stage; };
struct DFlashConvNormParams { uint32_t M, D, group_size, stage, norm_row_start; float eps; };
struct DFlashSkNormParams { uint32_t M, D, sk; float eps; };
struct DFlashSkConvNormParams { uint32_t M, D, group_size, stage, norm_row_start, sk; float eps; };
struct DFlashKvWriteParams { uint32_t M, Hkv, D, pos_start, window; float rope_theta, eps; int32_t rope_offset; };
struct DFlashQkvPrepParams { uint32_t M, Hq, Hkv, D, pos_start; float rope_theta, eps; int32_t rope_offset; };
struct DFlashTopKParams { uint32_t M, V, K, num_chunks; };
struct DFlashCaptureParams { uint32_t M, D, num_targets, slot_idx, src_row_off, dst_row_off; };
struct DFlashHiddenProjParams { uint32_t M, R, D; };

enum UnifiedAttnFlags : uint32_t {
    UATTN_FLAG_HAS_GATE    = 1u << 0,
    UATTN_FLAG_OUT_F16     = 1u << 1,
    UATTN_FLAG_Q_HALF_H8   = 1u << 2,
    UATTN_FLAG_PAGE_COUNTS = 1u << 3,
    UATTN_FLAG_Q_F16       = 1u << 4
};

static inline uint32_t kv_bits_to_quant_mode(int bits) {
    return (bits == 16) ? 0u : ((bits == 8) ? 1u : 2u);
}

// Continuous Topkis-monotone roofline split-KV selector (0 step cliffs, 0 empty splits across 1..128k+ ctx!)
static inline uint32_t choose_split_kv(
    uint32_t effective_kv_len,
    uint32_t Q_batch,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t kv_quant_mode,
    uint32_t gpu_cores,
    double   bw_gbs,
    uint32_t max_split_slots,
    uint32_t bq_override = 0u
) {
    const uint32_t BQ  = (bq_override > 0u) ? bq_override : ((head_dim == 256u) ? 24u : 16u);
    const uint32_t BK  = (head_dim == 256u) ? 16u : 32u;
    const uint32_t gqa = std::max(1u, num_q_heads / std::max(1u, num_kv_heads));
    const uint32_t G_q = num_kv_heads * ((Q_batch * gqa + BQ - 1u) / BQ);

    const uint32_t T = (effective_kv_len + BK - 1u) / BK;
    if (T <= 4u) return 1u;

    const uint32_t S_ws_max   = std::max(1u, max_split_slots / std::max(1u, Q_batch * num_q_heads));
    const uint32_t S_tile_max = (T + 2u) / 4u;
    const uint32_t S_hard_max = std::min({128u, S_ws_max, S_tile_max});
    if (S_hard_max <= 1u) return 1u;

    // 4 TGs/core (160 slots on M4 Max -> ns=40) is empirically optimal for both BQ=24 and BQ=48
    // (live M4 Max bq48 128k sweep: ns=40 = 39.3 ms/16L vs ns=20 = 60.7 ms/16L, 1.54x faster).
    const uint32_t target_slots = 4u * std::max(1u, gpu_cores);
    if (G_q >= 2u * target_slots) return 1u;

    const double bytes_per_elem = (kv_quant_mode == 0u) ? 2.0 : ((kv_quant_mode == 1u) ? 1.0625 : 0.5625);
    const double bytes_kv_total = 2.0 * double(num_kv_heads) * double(effective_kv_len) * double(head_dim) * bytes_per_elem;
    const double flops_total    = 4.0 * double(Q_batch) * double(num_q_heads) * double(effective_kv_len) * double(head_dim);

    const double bw_bytes_per_us  = std::max(50.0, bw_gbs) * 820.0; // 1 GB/s = 1000 B/us (~82% sustained DRAM BW)
    const double alu_flops_per_us = double(std::max(1u, gpu_cores)) * 410.0e3 * 0.55;
    const double T_ideal_us       = std::max(bytes_kv_total / bw_bytes_per_us, flops_total / alu_flops_per_us);

    const double bytes_combine_per_s   = double(Q_batch) * double(num_q_heads) * (double(head_dim) * 2.0 + 4.0);
    const double bytes_q_per_s         = double(Q_batch) * double(num_q_heads) * double(head_dim) * 4.0;
    const double tau_combine_launch_us = 5.5;
    const uint32_t p2_waves            = (Q_batch * num_q_heads + target_slots - 1u) / target_slots;

    uint32_t best_S     = 1u;
    double best_cost_us = 1e30;
    double min_ratio    = 1e30;

    for (uint32_t S = 1u; S <= S_hard_max; ++S) {
        const uint32_t total_tgs = G_q * S;
        const uint32_t waves     = (total_tgs + target_slots - 1u) / target_slots;
        const double eff_waves   = double(waves) + 0.06;
        const double ratio       = eff_waves / double(S);
        if (S > 1u && ratio >= min_ratio - 1e-12) continue;
        min_ratio = ratio;

        const double eff_parallel = (double(total_tgs) / eff_waves) / double(target_slots);
        const double T_p1_us      = T_ideal_us / std::max(0.05, eff_parallel);
        const double split_dram   = double(S) * (2.0 * bytes_combine_per_s + bytes_q_per_s);
        const double T_p2_us      = (S == 1u)
            ? 0.0
            : (tau_combine_launch_us + split_dram / bw_bytes_per_us + double(S) * (0.25 + 0.50 * double(p2_waves)));
        const double total_us = T_p1_us + T_p2_us;
        if (total_us < best_cost_us) {
            best_cost_us = total_us;
            best_S = S;
        }
    }
    return best_S;
}

template<typename TreeT>
static inline void fill_dag_masks_from_tree(
    const TreeT& tp, uint32_t* dst, uint32_t& out_min_q_pos, uint32_t& out_max_kv_pos
) {
    const uint32_t n = std::min<uint32_t>(tp.n_nodes, 16u);
    uint32_t mn_qp = (n > 0u) ? UINT32_MAX : tp.mask_base_pos;
    uint32_t mx_kv = (tp.mask_base_pos > 0u) ? (tp.mask_base_pos - 1u) : 0u;
    for (uint32_t qt = 0u; qt < n; ++qt) {
        const uint32_t m = tp.mask[qt];
        uint32_t max_kv = (tp.mask_base_pos > 0u) ? (tp.mask_base_pos - 1u) : 0u;
        if (m != 0u) {
            const uint32_t highest_bit = 31u - static_cast<uint32_t>(__builtin_clz(m));
            max_kv = tp.mask_base_pos + highest_bit;
        }
        const uint32_t seq_qp = tp.mask_base_pos + tp.depth[qt];
        mn_qp = std::min(mn_qp, seq_qp);
        mx_kv = std::max(mx_kv, max_kv);
        uint32_t* row = dst + static_cast<size_t>(qt) * 8u;
        row[0] = max_kv;
        row[1] = seq_qp;
        row[2] = m;
        row[3] = 0u;
        row[4] = 0u;
        row[5] = 0u;
        row[6] = 0u;
        row[7] = 0u;
    }
    out_min_q_pos  = mn_qp;
    out_max_kv_pos = mx_kv;
}

static inline AneShareParams make_ane_share_params(const AneShareLayer& sl, uint32_t M) {
    AneShareParams ap{};
    ap.M = M;
    ap.HID = sl.hidden_size;
    ap.INTER = sl.intermediate_size;
    ap.SUB = sl.sub_size;
    ap.DK = sl.dk_size;
    ap.n_subblocks = sl.n_subblocks;
    std::memcpy(ap.lin_base_w, sl.lin_base_w, sizeof(ap.lin_base_w));
    std::memcpy(ap.lin_chunk_w, sl.lin_chunk_w, sizeof(ap.lin_chunk_w));
    std::memcpy(ap.lin_hdr_w, sl.lin_hdr_w, sizeof(ap.lin_hdr_w));
    return ap;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

static std::string resolve_auto_dflash_dir(const std::string& model_dir, int hidden_size, int vocab_size, int num_layers) {
    namespace fs = std::filesystem;

    auto is_valid_dflash_dir = [&](const fs::path& dir) -> bool {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return false;
        fs::path cfg_path = dir / "config.json";
        if (!fs::is_regular_file(cfg_path, ec)) return false;

        bool has_safetensors = false;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (entry.path().extension() == ".safetensors") {
                std::error_code e2;
                if (fs::is_regular_file(entry.path(), e2)) {
                    has_safetensors = true;
                    break;
                }
            }
        }
        if (!has_safetensors) return false;

        try {
            Json j = parse_json(read_file_to_string(cfg_path.string()));
            if (!j.is_object()) return false;
            bool saw_hidden = false, saw_vocab = false;
            auto check_dims = [&](const Json& obj) -> bool {
                if (obj.contains("hidden_size") && obj["hidden_size"].is_number()) {
                    saw_hidden = true;
                    if (static_cast<int>(obj["hidden_size"].as_int(-1)) != hidden_size) return false;
                }
                if (obj.contains("vocab_size") && obj["vocab_size"].is_number()) {
                    saw_vocab = true;
                    if (static_cast<int>(obj["vocab_size"].as_int(-1)) != vocab_size) return false;
                }
                if (obj.contains("dflash_config") && obj["dflash_config"].is_object()) {
                    const Json& dc = obj["dflash_config"];
                    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
                        for (const auto& idv : dc["target_layer_ids"].as_array()) {
                            int lid = static_cast<int>(idv.as_int(-1));
                            if (lid < 0 || lid >= num_layers) return false;
                        }
                    }
                }
                return true;
            };
            if (!check_dims(j)) return false;
            if (j.contains("text_config") && j["text_config"].is_object()) {
                if (!check_dims(j["text_config"])) return false;
            }
            return saw_hidden && saw_vocab;
        } catch (...) {
            return false;
        }
    };

    auto scan_hf_snapshots = [&](const fs::path& snaps_dir) -> std::string {
        std::error_code ec;
        if (!fs::is_directory(snaps_dir, ec)) return "";
        std::vector<std::pair<fs::file_time_type, fs::path>> snaps;
        for (const auto& entry : fs::directory_iterator(snaps_dir, ec)) {
            if (ec) break;
            std::error_code e2;
            if (!fs::is_directory(entry.path(), e2)) continue;
            auto mtime = fs::last_write_time(entry.path(), e2);
            if (e2) mtime = fs::file_time_type::min();
            snaps.emplace_back(mtime, entry.path());
        }
        std::sort(snaps.begin(), snaps.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first; // newest mtime first
            return a.second.string() > b.second.string();
        });
        for (const auto& sp : snaps) {
            if (is_valid_dflash_dir(sp.second)) return sp.second.string();
        }
        return "";
    };

    std::string base = model_dir;
    while (base.size() > 1 && base.back() == '/') base.pop_back();

    // 1. <model_dir>/dflash
    fs::path c1 = fs::path(base) / "dflash";
    if (is_valid_dflash_dir(c1)) return c1.string();

    // 2. <model_dir>-dflash
    fs::path c2(base + "-dflash");
    if (is_valid_dflash_dir(c2)) return c2.string();

    const char* home_env = std::getenv("HOME");
    if (home_env && home_env[0] != '\0') {
        fs::path home(home_env);

        // 3. $HOME/models/Qwen3.8-27B-DFlash2
        fs::path c3 = home / "models" / "Qwen3.8-27B-DFlash2";
        if (is_valid_dflash_dir(c3)) return c3.string();

        // 4. $HOME/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/
        std::string c4 = scan_hf_snapshots(
            home / ".cache" / "huggingface" / "hub" / "models--incoai--Qwen3.8-27B-DFlash2" / "snapshots");
        if (!c4.empty()) return c4;

        // 5. $HOME/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/
        std::string c5 = scan_hf_snapshots(
            home / ".cache" / "huggingface" / "hub" / "models--z-lab--Qwen3.8-27B-DFlash2" / "snapshots");
        if (!c5.empty()) return c5;
    }

    return "";
}

} // namespace

template <typename W>
static inline bool q4_is_aligned16(const W& w) {
    return ((w.w.offset & 15u) == 0u) && ((w.s.offset & 1u) == 0u) && ((w.b.offset & 1u) == 0u) &&
           ((w.in_dim & 31u) == 0u);
}

template <typename W>
static inline bool q4_pair_aligned16(const W& a, const W& b) {
    return q4_is_aligned16(a) && q4_is_aligned16(b);
}

Qwen38Model::Q4Weight Qwen38Model::load_q4(const SafetensorsStore& st, const std::string& prefix) {
    Q4Weight q;
    q.w = st.get(prefix + ".weight");
    q.s = st.get(prefix + ".scales");
    q.b = st.get(prefix + ".biases");
    q.out_dim = static_cast<uint32_t>(q.w.shape[0]);
    q.in_dim = static_cast<uint32_t>(q.w.shape[1] * 8);
    return q;
}

Qwen38Model::Q4Weight Qwen38Model::load_moe_q4(const SafetensorsStore& st, const std::string& prefix) {
    Q4Weight q;
    q.w = st.get(prefix + ".weight");
    q.s = st.get(prefix + ".scales");
    q.b = st.get(prefix + ".biases");
    if (q.w.shape.size() != 3) {
        throw std::runtime_error("Expected 3D MoE tensor [E, O, K/8] for " + prefix + ".weight");
    }
    q.out_dim = static_cast<uint32_t>(q.w.shape[1]);
    q.in_dim  = static_cast<uint32_t>(q.w.shape[2] * 8);
    return q;
}

Qwen38Model::Qwen38Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len,
                         const std::string& mtp_dir, int mtp_depth, bool enable_pld,
                         const std::string& ane_models_dir, const std::string& ane_tag,
                         int kv_bits, int ane_share_layers, int sparse_kv_budget,
                         const std::string& dflash_dir, int ane_rows,
                         bool ane_conv4d, bool ane_share_explicit)
    : ctx_(ctx), max_seq_len_(max_seq_len), kv_bits_(kv_bits), sparse_kv_budget_(sparse_kv_budget),
      pld_enabled_(enable_pld),
      mtp_depth_(std::clamp(mtp_depth, 1, MAX_VERIFY - 1)) {
    if (kv_bits_ != 16 && kv_bits_ != 8 && kv_bits_ != 4) {
        throw std::runtime_error("Unsupported --kv-bits value (expected 16, 8, or 4): " + std::to_string(kv_bits_));
    }
    auto t0 = std::chrono::steady_clock::now();

    std::string shader_dir = RAWMETAL_SHADER_DIR;
    ctx_.load_shader_file("common", shader_dir + "/common.metal");
    ctx_.load_shader_file("unified_attn", shader_dir + "/unified_attn.metal");
    ctx_.load_shader_file("qwen38", shader_dir + "/qwen38.metal");

    is_apple7_ = (ctx_.gpu_tier() == GpuTier::APPLE7);
    const bool is_apple7 = is_apple7_;

    auto pso_q4_a16 = [&](const std::string& fn, bool is_swiglu = false) -> id {
        PipelineHints h = is_swiglu ? PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true)
                                    : PipelineHints::q4_weights(/*tg_mult32=*/true);
        std::vector<std::pair<uint32_t, bool>> bc = {{30u, true}};
        if (is_apple7) bc.push_back({8u, true});
        return ctx_.pipeline_u32_constants("common", fn, fn + "_a16", {}, bc, h);
    };
    auto make_mma_q4 = [&](uint32_t nb, bool f16x, bool sk, bool a16) -> id {
        std::vector<std::pair<uint32_t, bool>> bc = {{0u, f16x}, {1u, sk}};
        if (a16) bc.push_back({30u, true});
        if (is_apple7 && nb == 1u) bc.push_back({8u, true});
        PipelineHints h = PipelineHints::q4_weights(/*tg_mult32=*/true);
        return ctx_.pipeline_u32_constants("common", "mma_qmm_q4_g64_unified", "", {{2u, nb}}, bc, h);
    };
    auto make_mma_swiglu = [&](uint32_t nb, bool a16) -> id {
        std::vector<std::pair<uint32_t, bool>> bc;
        if (a16) bc.push_back({30u, true});
        if (is_apple7 && nb == 1u) bc.push_back({8u, true});
        PipelineHints h = PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true);
        return ctx_.pipeline_u32_constants("common", "mma_qmm_q4_g64_swiglu_f16_unified", "", {{2u, nb}}, bc, h);
    };
    auto make_qmv_f16x = [&](bool sk, bool a16, uint32_t mr = 1u) -> id {
        std::vector<std::pair<uint32_t, bool>> bc = {{1u, sk}};
        std::vector<std::pair<uint32_t, uint32_t>> uc;
        if (mr > 1u) uc.push_back({7u, mr});
        if (a16) bc.push_back({30u, true});
        if (is_apple7 && a16) bc.push_back({8u, true});
        PipelineHints h = PipelineHints::q4_weights(/*tg_mult32=*/true);
        return ctx_.pipeline_u32_constants("common", "qmv_q4_g64_f16x_unified", "", uc, bc, h);
    };
    auto make_qmv_swiglu_mr = [&](uint32_t mr, bool a16 = false) -> id {
        std::vector<std::pair<uint32_t, bool>> bc;
        if (a16) bc.push_back({30u, true});
        if (is_apple7 && a16) bc.push_back({8u, true});
        PipelineHints h = PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true);
        return ctx_.pipeline_u32_constants("common", "qmv_q4_g64_swiglu_f16x", "", {{7u, mr}}, bc, h);
    };
    auto make_lmh_max = [&](const std::string& fn, bool indexed, bool a16) -> id {
        std::vector<std::pair<uint32_t, bool>> bc = {{5u, indexed}};
        if (a16) bc.push_back({30u, true});
        if (is_apple7 && (a16 || fn == "mma_qmm8_lmhead_max_f16x_unified")) bc.push_back({8u, true});
        PipelineHints h = PipelineHints::q4_weights(/*tg_mult32=*/true);
        return ctx_.pipeline_u32_constants("common", fn, "", {}, bc, h);
    };

    pso_embed_           = ctx_.pipeline("common", "embed_q4_g64_f32");
    pso_qmm_q4_          = ctx_.pipeline("common", "qmm_q4_g64_f32");
    pso_mma_qmm8_        = make_mma_q4(1u, false, false, false);
    pso_mma_sk_reduce_   = ctx_.pipeline("common", "mma_qmm8_sk_reduce");
    pso_mma_sk_reduce_norm_f16_      = ctx_.pipeline_u32_constants("common", "mma_qmm8_sk_reduce_rmsnorm_f16_unified", "", {}, {{4u, false}});
    pso_mma_sk_reduce_dual_norm_f16_ = ctx_.pipeline_u32_constants("common", "mma_qmm8_sk_reduce_rmsnorm_f16_unified", "", {}, {{4u, true}});
    pso_mma_sk_reduce_rmsnorm_mt_p1_ = ctx_.pipeline("common", "mma_sk_reduce_rmsnorm_mt_p1");
    pso_mma_sk_reduce_rmsnorm_mt_p2_ = ctx_.pipeline_u32_constants("common", "mma_sk_reduce_rmsnorm_mt_p2_unified", "", {}, {{4u, false}});
    pso_mma_sk_reduce_dual_norm_mt_p2_ = ctx_.pipeline_u32_constants("common", "mma_sk_reduce_rmsnorm_mt_p2_unified", "", {}, {{4u, true}});
    pso_mma_qmm16_       = make_mma_q4(2u, false, false, false);
    pso_qmm_q4_tiled_    = ctx_.pipeline("common", "qmm_q4_g64_tiled");
    pso_qmm_q4_smalln_f16x_    = ctx_.pipeline("common", "qmm_q4_g64_smalln_f16x");
    pso_qmm_q4_in_proj_ab16_f16x_ = ctx_.pipeline("common", "qmm_q4_g64_in_proj_ab16_f16x");
    pso_mma_in_proj_ab_f16x_   = ctx_.pipeline("common", "mma_qmm8_in_proj_ab_f16x");
    pso_rmsnorm_         = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, false}, {4u, false}});
    pso_rmsnorm_f16_     = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, true},  {4u, false}});
    pso_rmsnorm_dual_    = ctx_.pipeline_u32_constants("common", "rmsnorm_f32_bf16w_unified", "", {}, {{3u, true},  {4u, true}});
    pso_swiglu_f16_      = ctx_.pipeline_u32_constants("common", "swiglu_f32_unified", "", {}, {{3u, true}});
    pso_copy_            = ctx_.pipeline("common", "vec_copy_f32");
    pso_argmax1_         = ctx_.pipeline("common", "argmax_stage1");
    pso_argmax2_         = ctx_.pipeline("common", "argmax_stage2");
    pso_logit_max2_      = ctx_.pipeline("common", "logit_max_stage2");
    pso_logit_compact_   = ctx_.pipeline("common", "logit_compact_scan");

    pso_gdn_prework_fused_            = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_unified", "dec_f32", {}, {{5u, false}, {6u, false}});
    pso_gdn_conv_qknorm_gates_pf_     = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_unified", "pf_f32",  {}, {{5u, false}, {6u, true}});
    pso_gdn_conv_qknorm_gates_pf_f16_ = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_unified", "pf_f16",  {}, {{5u, true},  {6u, true}});
    pso_gdn_conv_upd_                 = ctx_.pipeline("qwen38", "qwen_gdn_conv_state_update");
    pso_gdn_prework_tree_             = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_tree_unified",   "narrow", {}, {{7u, false}});
    pso_gdn_prework_replay_path_      = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_replay_unified", "narrow", {}, {{7u, false}});
    pso_gdn_rec_                      = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_unified",     "f32",    {}, {{5u, false}});
    pso_gdn_rec_f16_                  = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_unified",     "f16",    {}, {{5u, true}});
    pso_gdn_rec_tree_                 = ctx_.pipeline("qwen38", "qwen_gdn_recurrence_tree");
    pso_gdn_norm_f16_                 = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_rmsnorm_gated_f16_unified", "f32_in", {}, {{5u, false}});
    pso_gdn_norm_f16_in_              = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_rmsnorm_gated_f16_unified", "f16_in", {}, {{5u, true}});
    auto make_q_prep = [&](bool hier, uint32_t pos_mode) {
        std::string key = "h" + std::to_string(hier ? 1 : 0) + "_p" + std::to_string(pos_mode);
        return ctx_.pipeline_u32_constants("qwen38", "qwen_full_attn_q_prep_unified", key,
                                           {{1u, pos_mode}}, {{3u, hier}});
    };
    auto make_kv_prep = [&](uint32_t bits, uint32_t pos_mode, bool paged) {
        std::string key = "b" + std::to_string(bits) + "_p" + std::to_string(pos_mode) + (paged ? "_pg" : "_fl");
        return ctx_.pipeline_u32_constants("qwen38", "qwen_full_attn_kv_prep_unified", key,
                                           {{0u, bits}, {1u, pos_mode}}, {{2u, paged}});
    };
    auto make_hier_prefill = [&](uint32_t bits, bool paged) {
        std::string key = "b" + std::to_string(bits) + (paged ? "_pg" : "_fl");
        return ctx_.pipeline_u32_constants("qwen38", "qwen_gqa_prefill_flash_hier_unified", key,
                                           {{0u, bits}}, {{2u, paged}});
    };
    auto make_quest_bounds = [&](uint32_t bits, bool paged) {
        std::string key = "b" + std::to_string(bits) + (paged ? "_pg" : "_fl");
        return ctx_.pipeline_u32_constants("qwen38", "qwen_quest_build_bounds_unified", key,
                                           {{0u, bits}}, {{2u, paged}});
    };

    pso_fa_q_prep_[0][0]  = make_q_prep(false, 0u);
    pso_fa_q_prep_[1][0]  = make_q_prep(true,  0u);
    pso_fa_q_prep_[0][1]  = make_q_prep(false, 1u);
    pso_fa_q_prep_[1][1]  = make_q_prep(true,  1u);
    pso_fa_q_prep_[0][2]  = make_q_prep(false, 2u);
    pso_scatter_embeds_   = ctx_.pipeline("qwen38", "qwen_scatter_embeds");
    pso_kv_copy_page_     = ctx_.pipeline("qwen38", "qwen_kv_copy_page");
    pso_kv_compact_paged_ = ctx_.pipeline_u32_constants("qwen38", "qwen_kv_compact_paged_unified", "narrow", {}, {{7u, false}});
    pso_kv_paged_transfer_ = ctx_.pipeline("qwen38", "qwen_kv_paged_transfer");
    pso_copy_hid_path_    = ctx_.pipeline("qwen38", "qwen_copy_hid_path");

    {
        const uint32_t kb = static_cast<uint32_t>(kv_bits_);
        pso_fa_kv_prep_paged_[0]   = make_kv_prep(kb, 0u, true);
        pso_fa_kv_prep_paged_[1]   = make_kv_prep(kb, 1u, true);
        pso_fa_kv_prep_paged_[2]   = make_kv_prep(kb, 2u, true);
        pso_fa_prefill_hier_paged_ = make_hier_prefill(kb, true);
        if (sparse_kv_budget_ > 0) {
            pso_quest_build_bounds_paged_ = make_quest_bounds(kb, true);
        }
    }
    if (sparse_kv_budget_ > 0) {
        pso_quest_score_pages_          = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_score_pages_unified", "s1",  {}, {{10u, false}});
        pso_quest_select_topk_          = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_select_topk_unified", "s1",  {}, {{10u, false}});
        pso_quest_score_pages_mblock8_  = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_score_pages_unified", "mb8", {}, {{10u, true}});
        pso_quest_select_topk_mblock8_  = ctx_.pipeline_u32_constants("qwen38", "qwen_quest_select_topk_unified", "mb8", {}, {{10u, true}});
    }
    // Note: Q4_a16/base, GDN-WY, Wide-DAG, ANE, MTP, flat-KV, ane_hf4/lut4_*, and BitScreen PSOs are
    // compiled lazily below ONLY for features & weight alignments actually present in the loaded model.

    std::string cfg_path = resolve_model_file(model_dir, "config.json");
    if (cfg_path.empty()) throw std::runtime_error("config.json not found for model: " + model_dir);
    Json cfg = parse_json(read_file_to_string(cfg_path));
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;

    hidden_size_        = static_cast<int>(tc["hidden_size"].as_int(5120));
    intermediate_size_  = static_cast<int>(tc["intermediate_size"].as_int(17408));
    num_layers_         = static_cast<int>(tc["num_hidden_layers"].as_int(64));
    vocab_size_         = static_cast<int>(tc["vocab_size"].as_int(248320));
    full_attn_interval_ = static_cast<int>(tc["full_attention_interval"].as_int(4));
    num_heads_          = static_cast<int>(tc["num_attention_heads"].as_int(24));
    num_kv_heads_       = static_cast<int>(tc["num_key_value_heads"].as_int(4));
    head_dim_           = static_cast<int>(tc["head_dim"].as_int(256));
    rms_eps_            = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    lin_num_k_heads_    = static_cast<int>(tc["linear_num_key_heads"].as_int(16));
    lin_num_v_heads_    = static_cast<int>(tc["linear_num_value_heads"].as_int(48));
    lin_head_k_dim_     = static_cast<int>(tc["linear_key_head_dim"].as_int(128));
    lin_head_v_dim_     = static_cast<int>(tc["linear_value_head_dim"].as_int(128));
    lin_conv_dim_       = 2 * lin_num_k_heads_ * lin_head_k_dim_ + lin_num_v_heads_ * lin_head_v_dim_;

    // Sparse MoE detection (Qwen3.5/3.6/3.8-MoE GGUF or MLX checkpoints)
    const std::string mtype_str = cfg["model_type"].as_string();
    const int n_exp_cfg = static_cast<int>(tc["num_experts"].as_int(0));
    if (n_exp_cfg > 0 || mtype_str == "qwen3_5_moe" || mtype_str == "qwen3_5_moe_text") {
        is_moe_ = true;
        moe_num_experts_ = (n_exp_cfg > 0) ? n_exp_cfg : 256;
        moe_top_k_ = static_cast<int>(tc["num_experts_per_tok"].as_int(8));
        moe_intermediate_size_ = static_cast<int>(tc["moe_intermediate_size"].as_int(intermediate_size_));
        shared_expert_intermediate_size_ = static_cast<int>(tc["shared_expert_intermediate_size"].as_int(moe_intermediate_size_));
        moe_norm_topk_ = tc.contains("norm_topk_prob") ? tc["norm_topk_prob"].as_bool(true) : true;
        if (intermediate_size_ <= 0) intermediate_size_ = moe_intermediate_size_;
    }

    double partial_rot = tc["partial_rotary_factor"].as_double(0.25);
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
        const auto& rp = tc["rope_parameters"];
        if (rp.contains("partial_rotary_factor")) partial_rot = rp["partial_rotary_factor"].as_double(0.25);
        if (rp.contains("rope_theta")) rope_theta_ = static_cast<float>(rp["rope_theta"].as_double(10000000.0));
    }
    rotary_dim_ = static_cast<int>(std::round(head_dim_ * partial_rot));
    image_token_id_ = static_cast<int>(cfg["image_token_id"].as_int(248056));

    // Hardware-adaptive ANE prefill offload threshold (base -> 64, Pro -> 96, 30-32c Max -> 128, 38-40c Max -> 176, Ultra -> 320)
    const int est_gpu_cores = ctx_.estimated_gpu_cores();
    ane_min_ = (est_gpu_cores <= 12) ? 64
             : ((est_gpu_cores <= 20) ? 96
             : ((est_gpu_cores <= 32) ? 128
             : ((est_gpu_cores >= 60) ? 320 : 176)));

    // Specialize unified bucket-free attention PSOs on (FC_HEAD_DIM=20, FC_GQA_RATIO=21, FC_KV_QUANT_MODE=22)
    {
        const uint32_t gqa = static_cast<uint32_t>(num_heads_ / std::max(1, num_kv_heads_));
        const uint32_t qm  = kv_bits_to_quant_mode(kv_bits_);
        const std::string key = "d" + std::to_string(head_dim_) + "_g" + std::to_string(gqa) + "_q" + std::to_string(qm);
        pso_unified_attn_p1_ = ctx_.pipeline_u32_constants(
            "unified_attn", "rawmetal_unified_attn_p1", key,
            {{20u, static_cast<uint32_t>(head_dim_)}, {21u, gqa}, {22u, qm}});
        if (head_dim_ == 256) {
            pso_unified_attn_p1_2d_ = ctx_.pipeline_u32_constants(
                "unified_attn", "rawmetal_unified_attn_p1_2d", key,
                {{20u, 256u}, {21u, gqa}, {22u, qm}});
            pso_unified_attn_p1_2d_bq48_ = ctx_.pipeline_u32_constants(
                "unified_attn", "rawmetal_unified_attn_p1_2d_bq48", key,
                {{20u, 256u}, {21u, gqa}, {22u, qm}});
            pso_unified_attn_p1_m1_reg_ = ctx_.pipeline_u32_constants(
                "unified_attn", "rawmetal_unified_attn_p1_m1_reg", key,
                {{20u, 256u}, {21u, gqa}, {22u, qm}});
            // Register-direct 1Q x 4D paged FlashDecoding PSOs (128 thr, 0 sKV, 1.3-3.9 KiB SRAM -> 4 TGs/core, 100% FP32 O_acc!)
            const PipelineHints reg4d_h{true, 128u, 0u};
            const uint32_t reg4d_nq8[3] = {
                1u, // [0]: M=1 (1xBQ8)
                2u, // [1]: M=2 (1xBQ16) & M=5 (2xBQ16)
                3u, // [2]: M=3..4 (1xBQ24) & M=6..8 (2xBQ24)
            };
            for (int ri = 0; ri < 3; ++ri) {
                const uint32_t nq8 = reg4d_nq8[ri];
                const std::string rkey = key + "_nq" + std::to_string(nq8);
                pso_unified_attn_p1_reg4d_[ri] = ctx_.pipeline_u32_constants(
                    "unified_attn", "rawmetal_unified_attn_p1_reg4d", rkey,
                    {{20u, 256u}, {21u, gqa}, {22u, qm}, {23u, nq8}},
                    {}, reg4d_h);
            }
        }
        pso_unified_attn_p2_ = ctx_.pipeline_u32_constants(
            "unified_attn", "rawmetal_unified_attn_combine_p2", "d" + std::to_string(head_dim_),
            {{20u, static_cast<uint32_t>(head_dim_)}});
    }

    // Metal 4 (mpp::tensor_ops::matmul2d) backend:
    //   - Apple10 / M5 NAX: 1-pass fused Q4 matmul2d (auto-enabled on Apple10; override via RAWMETAL_FORCE_METAL4=1)
    //   - Apple7-9 (macOS 26+): 2-pass Q4->FP16 + SLC-swizzled MPP GEMM (8.5-9.2 TFLOPS vs 6.3 TFLOPS fused Q4!)
    {
        const char* f_m4 = std::getenv("RAWMETAL_FORCE_METAL4");
        const char* d_m4 = std::getenv("RAWMETAL_DISABLE_METAL4");
        const bool force_m4   = (f_m4 && std::string(f_m4) == "1");
        const bool disable_m4 = (d_m4 && std::string(d_m4) == "1");
        if (!disable_m4) {
            const bool want_nax = ctx_.supports_metal4() && (ctx_.supports_apple10() || force_m4);
            const bool m4_lib_ok = ctx_.load_library_metal4("m4_matmul", std::string(RAWMETAL_SHADER_DIR) + "/m4_matmul.metal",
                                                            /*allow_all_apple_gpus=*/true);
            if (m4_lib_ok) {
                if (want_nax) {
                    metal4_nax_active_ = true;
                    const char* no_2p = std::getenv("RAWMETAL_Q38_NO_2PASS_NAX");
                    if (!no_2p || std::atoi(no_2p) == 0) {
                        metal4_mpp_2pass_active_ = true;
                    }
                } else {
                    metal4_mpp_2pass_active_ = true;
                }
            }
        }
    }

    // CoreML/IOSurface ANE MLP accelerator (+ optional single-copy model.hwx sharing when ane_share_layers > 0).
    // When ane_share_layers == 0 (--no-ane-share), load ANE via public CoreML API WITHOUT probing /Library/Caches/com.apple.aned!
    std::string resolved_ane = is_moe_ ? std::string() : ane_models_dir;
    std::string auto_fmt = resolve_ane_build_format("auto");
    std::string effective_tag = ane_tag;
    if (resolved_ane.empty() || resolved_ane == "off" || resolved_ane == "none") {
        resolved_ane.clear();
    } else if (ane_share_layers > 0) {
        int aned_err = 0;
        if (!can_access_aned_cache(&aned_err)) {
            const bool prefer_m4_gpu = metal4_nax_active_ && ctx_.supports_apple10();
            uint64_t base_bytes = estimate_model_safetensors_bytes(model_dir);
            if (base_bytes == 0) {
                base_bytes = static_cast<uint64_t>(num_layers_) *
                    (3ull * static_cast<uint64_t>(hidden_size_) * static_cast<uint64_t>(intermediate_size_) +
                     4ull * static_cast<uint64_t>(hidden_size_) * static_cast<uint64_t>(hidden_size_)) *
                    55ull / 100ull;
            }
            const uint64_t ane_extra_bytes =
                static_cast<uint64_t>(num_layers_) * 3ull * static_cast<uint64_t>(hidden_size_) *
                static_cast<uint64_t>(intermediate_size_) * 60ull / 100ull + (512ull << 20);
            const uint64_t reserve_bytes = (base_bytes >= (4ull << 30)) ? (4ull << 30) : (2ull << 30);
            const uint64_t total_ram = query_physical_ram_bytes();
            const uint64_t needed_bytes = base_bytes + ane_extra_bytes + reserve_bytes;
            const bool ram_ok = (total_ram > 0) && (needed_bytes <= (total_ram * 85ull / 100ull));
            const double extra_gib = static_cast<double>(ane_extra_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double needed_gib = static_cast<double>(needed_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double ram_gib = static_cast<double>(total_ram) / (1024.0 * 1024.0 * 1024.0);

            if (ane_share_explicit) {
                std::fprintf(stderr,
                             "[ane-share] Explicit --ane-share requires readable /Library/Caches/com.apple.aned (%s); "
                             "refusing silent 2-copy CoreML fallback (+%.1f GiB RAM) and falling back to GPU-only.\n"
                             "[ane-share] (Pass --no-ane-share to explicitly opt into 2-copy CoreML ANE.)\n",
                             std::strerror(aned_err), extra_gib);
                resolved_ane.clear();
            } else if (!prefer_m4_gpu && ram_ok) {
                // Downgrade to public SIP-safe CoreML ANE (--no-ane-share) and fall through to pack resolution / auto-build!
                ane_share_layers = 0;
                std::fprintf(stderr,
                             "[ane] SIP restricts /Library/Caches/com.apple.aned; auto-enabling SIP-safe CoreML ANE prefill (--no-ane-share, ~+%.1f GiB RAM on %.0f GiB Mac).\n"
                             "[ane] (Pass --ane-models off for GPU-only, or disable SIP + read ACL for single-copy --ane-share.)\n",
                             extra_gib, ram_gib);
            } else if (prefer_m4_gpu) {
                std::fprintf(stderr,
                             "[ane-share] SIP restricts /Library/Caches/com.apple.aned; keeping M5 Metal 4 GPU-only prefill (0 B extra RAM; pass --no-ane-share to force CoreML ANE).\n");
                resolved_ane.clear();
            } else {
                std::fprintf(stderr,
                             "[ane-share] Cannot read /Library/Caches/com.apple.aned (%s); RAM headroom tight for 2-copy CoreML ANE (~%.1f GiB needed on %.0f GiB Mac), falling back to GPU-only.\n"
                             "[ane-share] (Pass --no-ane-share to force 2-copy CoreML ANE ~+%.1f GiB RAM, or disable SIP + read ACL for single-copy --ane-share.)\n",
                             std::strerror(aned_err), needed_gib, ram_gib, extra_gib);
                resolved_ane.clear();
            }
        }
    }

    auto pack_valid = [&](const std::string& p, const std::string& tag_chk, bool require_meta,
                          int exp_rows = 0, int exp_c4d = -1, bool log_reject = false) {
        std::string reason;
        if (verify_ane_pack_matches_model(model_dir, p, tag_chk, require_meta, exp_rows, exp_c4d, &reason)) {
            return true;
        }
        std::error_code ec;
        if (log_reject && std::filesystem::is_directory(p, ec) && !ec) {
            std::fprintf(stderr, "[ane] Ignoring stale/incomplete ANE pack %s (%s)\n", p.c_str(), reason.c_str());
        }
        return false;
    };
    if (resolved_ane == "auto") {
        std::string want_fmt = (ane_tag == "lut4" || ane_tag == "hf4" || ane_tag == "nf4") ? ane_tag : auto_fmt;
        std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
        std::string c1 = model_dir + "/ane-models";
        std::string c2 = model_dir + "-ane";
        std::string c3_pref = default_ane_cache_dir(model_dir, want_fmt, ane_rows, /*conv4d=*/ane_conv4d);
        std::string c3_alt  = default_ane_cache_dir(model_dir, want_fmt, ane_rows, /*conv4d=*/!ane_conv4d);
        if (ane_share_layers == 0) {
            std::string c3_r256 = default_ane_cache_dir(model_dir, want_fmt, 256, /*conv4d=*/ane_conv4d);
            std::string c3_r64  = default_ane_cache_dir(model_dir, want_fmt, 64,  /*conv4d=*/ane_conv4d);
            if (pack_valid(c3_pref, want_tag, true, ane_rows, ane_conv4d ? 1 : 0, true)) resolved_ane = c3_pref;
            else if (pack_valid(c3_r256, want_tag, true, 256, ane_conv4d ? 1 : 0)) resolved_ane = c3_r256;
            else if (pack_valid(c3_r64, want_tag, true, 64, ane_conv4d ? 1 : 0)) resolved_ane = c3_r64;
            else if (ane_conv4d && pack_valid(c3_alt, want_tag, true, ane_rows, 0)) resolved_ane = c3_alt;
            else if (pack_valid(c1, want_tag, false, 0, -1, true)) resolved_ane = c1;
            else if (pack_valid(c2, want_tag, false, 0, -1, true)) resolved_ane = c2;
            else resolved_ane.clear();
        } else {
            if (ane_rows == 256 && pack_valid(c1, want_tag, false, 0, -1, true)) resolved_ane = c1;
            else if (ane_rows == 256 && pack_valid(c2, want_tag, false, 0, -1, true)) resolved_ane = c2;
            else if (pack_valid(c3_pref, want_tag, true, ane_rows, ane_conv4d ? 1 : 0, true)) resolved_ane = c3_pref;
            else if (ane_conv4d && pack_valid(c3_alt, want_tag, true, ane_rows, 0)) resolved_ane = c3_alt;
            else resolved_ane.clear();
        }
        if (resolved_ane.empty()) {
            // Zero-Python on-demand native C++ ANE MLP build into ~/.cache/rawmetal/ane/!
            AneBuildOptions bopt;
            bopt.model_dir = model_dir;
            bopt.out_dir = c3_pref;
            bopt.format = want_fmt;
            bopt.tag = (ane_tag == "auto" || ane_tag.empty()) ? "auto" : ane_tag;
            bopt.rows = ane_rows;
            bopt.conv4d = ane_conv4d;
            auto bres = build_ane_mlps_native(bopt);
            if (bres.ok) {
                resolved_ane = bres.out_dir;
                effective_tag = bres.tag;
            } else {
                std::fprintf(stderr, "[ane-build] Auto-build failed (%s); falling back to GPU-only\n", bres.error.c_str());
                resolved_ane.clear();
            }
        }
    } else if (!resolved_ane.empty()) {
        // Explicit --ane-models <dir>: verify fingerprint & all layer bundles before adopting; auto-build if missing/stale!
        std::string want_fmt = (ane_tag == "lut4" || ane_tag == "hf4" || ane_tag == "nf4") ? ane_tag : auto_fmt;
        std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
        if (!pack_valid(resolved_ane, want_tag, /*require_meta=*/false, 0, -1, true)) {
            AneBuildOptions bopt;
            bopt.model_dir = model_dir;
            bopt.out_dir = resolved_ane;
            bopt.format = want_fmt;
            bopt.tag = want_tag;
            bopt.rows = ane_rows;
            bopt.conv4d = ane_conv4d;
            auto bres = build_ane_mlps_native(bopt);
            if (bres.ok) {
                effective_tag = bres.tag;
            } else {
                std::fprintf(stderr, "[ane-build] Build into %s failed (%s); falling back to GPU-only\n",
                             resolved_ane.c_str(), bres.error.c_str());
                resolved_ane.clear();
            }
        }
    }
    // Always skip Vision weights in main LLM store (Vision tower lazy-loads on first image -> -859 MiB RAM on text-only!)
    // Also skip embed_tokens from main prefetched store when untied: loaded via zero-wiring CpuMmapQ4Weight when !mtp_loaded_
    // (-682 MiB wired RAM!) or dedicated un-prefetched embed_store_ when mtp_loaded_ (zero startup fault, keeps single-CB MTP!).
    const bool tie_word_embeddings = tc.contains("tie_word_embeddings")
        ? tc["tie_word_embeddings"].as_bool(false)
        : (cfg.contains("tie_word_embeddings") ? cfg["tie_word_embeddings"].as_bool(false) : false);
    std::vector<std::string> skip_prefixes = {
        "vision_tower.",
        "model.visual.",
        "visual."
    };
    if (!tie_word_embeddings) {
        skip_prefixes.push_back("language_model.model.embed_tokens.");
        skip_prefixes.push_back("model.language_model.embed_tokens.");
        skip_prefixes.push_back("model.embed_tokens.");
    }
    std::string resolved_dflash;
    if (!dflash_dir.empty() && dflash_dir != "off" && dflash_dir != "none") {
        if (dflash_dir == "auto") {
            resolved_dflash = resolve_auto_dflash_dir(model_dir, hidden_size_, vocab_size_, num_layers_);
        } else {
            resolved_dflash = dflash_dir;
        }
    }
    const bool want_dflash = !resolved_dflash.empty();
    if (want_dflash || mtp_dir == "off" || mtp_dir == "none") {
        skip_prefixes.push_back("mtp.");
    }
    if (!resolved_ane.empty()) {
        try {
            ane_ = std::make_unique<AneMlpEngine>(ctx_, resolved_ane, num_layers_, hidden_size_, effective_tag, /*defer_warmup=*/true);
            if (ane_ && ane_->ready()) {
                if (ane_->is_conv4d()) {
                    // Coalesced 32x32 SRAM-transpose 4D conv1x1 planar R16Float IOSurface pack/add kernels
                    pso_ane_prep_f16_       = ctx_.pipeline_u32_constants("qwen38", "qwen_rmsnorm_ane_prep_f16_unified", "tex", {}, {{8u, false}});
                    pso_ane_transpose_pack_ = ctx_.pipeline_u32_constants("qwen38", "qwen_ane_pack_conv4d_unified",      "tex", {}, {{8u, false}});
                    pso_ane_add_tiled32_    = ctx_.pipeline("qwen38", "qwen_ane_add_conv4d_tiled32");
                    if (ane_->has_mtl_buffers()) {
                        pso_ane_add_rmsnorm_conv4d_buf_ = ctx_.pipeline("qwen38", "qwen_ane_add_rmsnorm_conv4d_buf");
                        pso_ane_prep_buf_f16_           = ctx_.pipeline_u32_constants("qwen38", "qwen_rmsnorm_ane_prep_f16_unified", "buf", {}, {{8u, true}});
                        pso_ane_pack_conv4d_buf_        = ctx_.pipeline_u32_constants("qwen38", "qwen_ane_pack_conv4d_unified",      "buf", {}, {{8u, true}});
                    }
                } else {
                    pso_ane_pack_         = ctx_.pipeline("qwen38", "qwen_rmsnorm_ane_pack");
                    pso_ane_add_          = ctx_.pipeline("qwen38", "qwen_ane_add_output");
                    pso_ane_add_norm_f16_ = ctx_.pipeline("qwen38", "qwen_ane_add_and_rmsnorm_f16");
                }
                if (ane_share_layers <= 0) {
                    // --no-ane-share: keep CoreML ANE prefill active without single-copy model.hwx sharing
                    ane_->start_warmup_async();
                } else {
                    // Fast manifest-only check BEFORE warmup (overlaps warmup with safetensors when valid);
                    // on cold start or rows/layout switch (no manifest), ALWAYS warm up ANE first so `aned`
                    // compiles the exact active model.hwx before scanning (prevents +10.5 GiB 2-copy duplication!).
                    ane_share_ = std::make_unique<AneShareManager>(
                        ctx_, resolved_ane, ane_->tag(), num_layers_,
                        static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_),
                        /*manifest_only=*/true);
                    if (ane_share_->shared_count() < num_layers_) {
                        ane_->start_warmup_async();
                        ane_->wait_warmup();
                        ane_share_ = std::make_unique<AneShareManager>(
                            ctx_, resolved_ane, ane_->tag(), num_layers_,
                            static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_),
                            /*manifest_only=*/false);
                    } else {
                        ane_->start_warmup_async();
                    }
                    if (ane_share_->shared_count() == num_layers_ &&
                        (ane_share_->group_rows() == 8u || ane_share_->group_rows() == 32u)) {
                        const bool is_nonuniform_lut = ane_share_->is_nonuniform_lut();
                        const AneShareLayer& sl0 = ane_share_->layer(0);
                        uint32_t hdr0 = sl0.lin_hdr_w[0];
                        bool uniform_hdr = true;
                        for (int li_layer = 0; li_layer < num_layers_ && uniform_hdr; ++li_layer) {
                            const AneShareLayer& sl = ane_share_->layer(li_layer);
                            uint32_t n_lin = sl.n_subblocks * 4u;
                            for (uint32_t li = 0; li < n_lin; ++li) {
                                if (sl.lin_hdr_w[li] != hdr0) { uniform_hdr = false; break; }
                            }
                        }
                        std::vector<std::pair<uint32_t, uint32_t>> ane_fc = {
                            {0u, sl0.hidden_size},
                            {1u, sl0.intermediate_size},
                            {2u, sl0.sub_size},
                            {3u, sl0.dk_size},
                            {4u, sl0.n_subblocks}
                        };
                        std::string ane_sfx = "_h" + std::to_string(sl0.hidden_size)
                                            + "_i" + std::to_string(sl0.intermediate_size)
                                            + "_s" + std::to_string(sl0.sub_size)
                                            + "_n" + std::to_string(sl0.n_subblocks);
                        if (uniform_hdr) {
                            ane_fc.push_back({5u, hdr0});
                            ane_sfx += "_w" + std::to_string(hdr0);
                        }
                        ctx_.load_shader_file("ane_mlp", shader_dir + "/ane_mlp.metal");
                        const bool is_g32 = (ane_share_->group_rows() == 32u);
                        const std::vector<std::pair<uint32_t, bool>> ane_bool_fc = {
                            {6u, is_nonuniform_lut},
                            {7u, is_g32}
                        };
                        const std::string pfx = std::string(is_nonuniform_lut ? "lut4_" : "hf4_")
                                              + (is_g32 ? "g32_" : "g8_");
                        auto make_ane_pso = [&](const std::string& fn) {
                            return ctx_.pipeline_u32_constants("ane_mlp", "ane_mlp_" + fn,
                                                               pfx + fn + ane_sfx, ane_fc, ane_bool_fc);
                        };
                        pso_ane_hf4_swiglu_bf16_       = make_ane_pso("swiglu_bf16");
                        pso_ane_hf4_down_sk4_bf16_     = make_ane_pso("down_sk4_bf16");
                        pso_ane_hf4_swiglu_m1_         = make_ane_pso("swiglu_m1");
                        pso_ane_hf4_down_m1_sk_        = make_ane_pso("down_m1_sk");
                        pso_ane_hf4_tiled_gateup_      = make_ane_pso("tiled_gateup");
                        pso_ane_hf4_tiled_down_        = make_ane_pso("tiled_down");
                        pso_ane_hf4_swiglu_tiled32_    = make_ane_pso("swiglu_tiled32");
                        pso_ane_hf4_down_tiled32_sk_   = make_ane_pso("down_tiled32_sk");
                        pso_ane_hf4_swiglu_m16_bf16_   = make_ane_pso("swiglu_m16_bf16");
                        pso_ane_hf4_down_m16_sk4_bf16_ = make_ane_pso("down_m16_sk4_bf16");
                        pso_ane_hf4_swiglu_m24_bf16_   = make_ane_pso("swiglu_m24_bf16");
                        pso_ane_hf4_down_m24_sk4_bf16_ = make_ane_pso("down_m24_sk4_bf16");
                        for (int i = 0; i < num_layers_; ++i) {
                            std::string ls = "layers." + std::to_string(i) + ".mlp.";
                            skip_prefixes.push_back("model.language_model." + ls);
                            skip_prefixes.push_back("language_model.model." + ls);
                            skip_prefixes.push_back("model." + ls);
                        }
                    } else if (ane_share_->shared_count() == num_layers_) {
                        std::fprintf(stderr,
                                     "[ane-share] Verified %d/%d single-copy model.hwx (G=%u); "
                                     "keeping ANE (rows=%d) active with GPU Q4 decode (unsupported GPU group_rows=%u)\n",
                                     ane_share_->shared_count(), num_layers_, ane_share_->group_rows(),
                                     ane_->block_rows(), ane_share_->group_rows());
                        ane_share_.reset();
                    } else {
                        std::fprintf(stderr,
                                     "[ane-share] Only %d/%d layers verified single-copy; "
                                     "unloading ANE and falling back to GPU-only (no 2-copy duplication)\n",
                                     ane_share_->shared_count(), num_layers_);
                        ane_share_.reset();
                        ane_.reset();
                    }
                }
            } else {
                ane_.reset();
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ane-share] ANE init failed (%s); falling back to GPU-only\n", e.what());
            ane_share_.reset();
            ane_.reset();
        }
    }

    // Strata-style SSD Expert Streaming Arena policy (--expert-cache-gb auto|0|N, --expert-pack)
    double expert_cache_gb = -1.0; // -1 = auto, 0 = force 100% RAM resident, >0 = cap arena to N GiB
    if (const char* ec_env = std::getenv("RAWMETAL_EXPERT_CACHE_GB"); ec_env && ec_env[0] != '\0') {
        std::string s(ec_env);
        if (s == "auto") expert_cache_gb = -1.0;
        else if (s == "0" || s == "off" || s == "none") expert_cache_gb = 0.0;
        else expert_cache_gb = std::max(0.0, std::strtod(s.c_str(), nullptr));
    }
    bool expert_pack = false;
    if (const char* ep_env = std::getenv("RAWMETAL_EXPERT_PACK"); ep_env && std::strcmp(ep_env, "1") == 0) {
        expert_pack = true;
    }

    size_t moe_pager_budget_bytes = 0;
    if (is_moe_) {
        const MoeArenaLayout al = MoeExpertPager::compute_layout(
            static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(moe_intermediate_size_));
        const size_t total_exp_bytes = static_cast<size_t>(num_layers_) *
                                       static_cast<size_t>(moe_num_experts_) * al.slot_bytes;
        const size_t max_ws = ctx_.recommended_max_working_set_size();
        const size_t safe_ram = (max_ws > 0) ? static_cast<size_t>(static_cast<double>(max_ws) * 0.78) : (24ull << 30);
        const size_t est_dense_headroom = (3ull << 30) + static_cast<size_t>(num_layers_) * (32ull << 20);
        if (expert_cache_gb > 0.0) {
            moe_pager_budget_bytes = static_cast<size_t>(expert_cache_gb * 1024.0 * 1024.0 * 1024.0);
        } else if (expert_cache_gb < 0.0) {
            if (total_exp_bytes + est_dense_headroom > safe_ram) {
                moe_pager_budget_bytes = (safe_ram > est_dense_headroom + (1ull << 30))
                    ? (safe_ram - est_dense_headroom)
                    : (1ull << 30);
            }
        }
        if (moe_pager_budget_bytes > 0) {
            skip_prefixes.push_back("*switch_mlp.");
        }
    }

    store_.load_dir(ctx_.device(), model_dir, skip_prefixes, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);

    if (is_moe_ && moe_pager_budget_bytes > 0) {
        moe_pager_ = std::make_unique<MoeExpertPager>(
            ctx_, model_dir, num_layers_, moe_num_experts_, moe_top_k_,
            hidden_size_, moe_intermediate_size_, moe_pager_budget_bytes, expert_pack);
    }

    std::string lm_pfx = store_.has("language_model.model.norm.weight")
        ? "language_model."
        : (store_.has("model.language_model.norm.weight") ? "model.language_model." : "");
    std::string model_pfx = (lm_pfx == "language_model.") ? "language_model.model."
                          : (lm_pfx == "model.language_model.") ? "model.language_model." : "model.";

    final_norm_ = store_.get(model_pfx + "norm.weight");
    std::string head_key = store_.has("language_model.lm_head.weight") ? "language_model.lm_head"
                         : (store_.has("lm_head.weight") ? "lm_head" : "");
    if (!head_key.empty()) {
        lm_head_ = load_q4(store_, head_key);
        if (tie_word_embeddings && store_.has(model_pfx + "embed_tokens.weight")) {
            embed_tokens_ = load_q4(store_, model_pfx + "embed_tokens");
        }
    } else {
        // Weight-tied model fallback (no separate lm_head.weight): map embed_tokens in Metal and share with lm_head!
        if (store_.has(model_pfx + "embed_tokens.weight")) {
            embed_tokens_ = load_q4(store_, model_pfx + "embed_tokens");
        } else {
            embed_store_.load_dir_only(ctx_.device(), model_dir, {model_pfx + "embed_tokens."}, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
            embed_tokens_ = load_q4(embed_store_, model_pfx + "embed_tokens");
        }
        lm_head_ = embed_tokens_;
    }

    layers_.resize(num_layers_);
    states_.resize(num_layers_);
    lin_layer_index_.assign(static_cast<size_t>(num_layers_), -1);
    num_lin_layers_ = 0;
    kv_cap_ = std::min(max_seq_len_, 1024);
    size_t kv_bytes = 0;

    for (int i = 0; i < num_layers_; ++i) {
        std::string lp = model_pfx + "layers." + std::to_string(i) + ".";
        LayerWeights& lw = layers_[i];
        lw.is_linear = ((i + 1) % full_attn_interval_) != 0;
        lw.input_norm     = store_.get(lp + "input_layernorm.weight");
        lw.post_attn_norm = store_.get(lp + "post_attention_layernorm.weight");

        if (lw.is_linear) {
            lin_layer_index_[static_cast<size_t>(i)] = num_lin_layers_++;
            lw.in_proj_qkv = load_q4(store_, lp + "linear_attn.in_proj_qkv");
            lw.in_proj_z   = load_q4(store_, lp + "linear_attn.in_proj_z");
            lw.in_proj_b   = load_q4(store_, lp + "linear_attn.in_proj_b");
            lw.in_proj_a   = load_q4(store_, lp + "linear_attn.in_proj_a");
            lw.out_proj    = load_q4(store_, lp + "linear_attn.out_proj");
            lw.conv1d_w    = store_.get(lp + "linear_attn.conv1d.weight");
            lw.A_log       = store_.get(lp + "linear_attn.A_log");
            lw.dt_bias     = store_.get(lp + "linear_attn.dt_bias");
            lw.gdn_norm    = store_.get(lp + "linear_attn.norm.weight");

            size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
            size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
            states_[i].conv_state = ctx_.alloc_private(cs_bytes);
            states_[i].ssm_state  = ctx_.alloc_private(ss_bytes);
            kv_bytes += cs_bytes + ss_bytes;
        } else {
            lw.q_proj = load_q4(store_, lp + "self_attn.q_proj");
            lw.k_proj = load_q4(store_, lp + "self_attn.k_proj");
            lw.v_proj = load_q4(store_, lp + "self_attn.v_proj");
            lw.o_proj = load_q4(store_, lp + "self_attn.o_proj");
            lw.q_norm = store_.get(lp + "self_attn.q_norm.weight");
            lw.k_norm = store_.get(lp + "self_attn.k_norm.weight");

            states_[i].buf_slab_table = ctx_.alloc_shared(sizeof(KvSlabTableHost));
            std::memset([(id<MTLBuffer>)states_[i].buf_slab_table contents], 0, sizeof(KvSlabTableHost));
            if (sparse_kv_budget_ > 0) {
                size_t kb_sz = static_cast<size_t>(ceil_div(static_cast<uint32_t>(kv_cap_), QUEST_PAGE_SIZE)) * num_kv_heads_ * head_dim_ * 4ull;
                states_[i].k_bounds = ctx_.alloc_private(kb_sz);
                states_[i].quest_built_pages = 0;
                kv_bytes += kb_sz;
            }
        }

        if (is_moe_) {
            lw.is_moe = true;
            lw.moe_layer_idx = i;
            lw.router_w = store_.get(lp + "mlp.gate.weight");
            if (store_.has(lp + "mlp.shared_expert_gate.weight")) {
                lw.sh_gate_w = store_.get(lp + "mlp.shared_expert_gate.weight");
            }
            if (store_.has(lp + "mlp.shared_expert.gate_proj.weight")) {
                lw.sh_gate_proj = load_q4(store_, lp + "mlp.shared_expert.gate_proj");
                lw.sh_up_proj   = load_q4(store_, lp + "mlp.shared_expert.up_proj");
                lw.sh_down_proj = load_q4(store_, lp + "mlp.shared_expert.down_proj");
            }
            if (store_.has(lp + "mlp.switch_mlp.gate_proj.weight")) {
                lw.exps_gate = load_moe_q4(store_, lp + "mlp.switch_mlp.gate_proj");
                lw.exps_up   = load_moe_q4(store_, lp + "mlp.switch_mlp.up_proj");
                lw.exps_down = load_moe_q4(store_, lp + "mlp.switch_mlp.down_proj");
            }
        } else if (ane_share_ && ane_share_->has_layer(i)) {
            lw.ane_share_idx = i;
            id inv1_buf = ane_->inv1_buffer(i);
            if (inv1_buf != nil && lw.post_attn_norm.host_ptr != nullptr) {
                const uint16_t* nw = reinterpret_cast<const uint16_t*>(lw.post_attn_norm.host_ptr);
                const float* iv = reinterpret_cast<const float*>([(id<MTLBuffer>)inv1_buf contents]);
                id<MTLBuffer> fbuf = ctx_.alloc_shared(static_cast<size_t>(hidden_size_) * sizeof(uint16_t));
                uint16_t* dst = reinterpret_cast<uint16_t*>([fbuf contents]);
                for (int j = 0; j < hidden_size_; ++j) {
                    uint32_t u = static_cast<uint32_t>(nw[j]) << 16;
                    float w = 0.0f;
                    std::memcpy(&w, &u, 4);
                    float v = w * iv[j];
                    uint32_t vu = 0;
                    std::memcpy(&vu, &v, 4);
                    uint32_t r = vu + 0x7FFFu + ((vu >> 16) & 1u);
                    dst[j] = static_cast<uint16_t>(r >> 16);
                }
                ane_share_->layer_mut(i).buf_folded_norm = fbuf;
                lw.post_attn_norm_share = TensorView{fbuf, 0, static_cast<size_t>(hidden_size_) * 2u,
                                                     reinterpret_cast<const uint8_t*>(dst), DType::BF16,
                                                     {hidden_size_}};
            } else {
                lw.post_attn_norm_share = lw.post_attn_norm;
            }
        } else {
            lw.gate_proj = load_q4(store_, lp + "mlp.gate_proj");
            lw.up_proj   = load_q4(store_, lp + "mlp.up_proj");
            lw.down_proj = load_q4(store_, lp + "mlp.down_proj");
        }
    }

    // Guard residency registrations made during ctor (e.g., KV slab 0) so an exception later in ctor
    // cleanly removes them from ctx_.residency_set() before member buffers are destroyed.
    struct CtorResidencyGuard {
        Qwen38Model* self;
        bool committed = false;
        ~CtorResidencyGuard() {
            if (!committed && self->ctx_.supports_residency_set()) {
                std::vector<id> dead = self->resident_slab_bufs_;
                dead.insert(dead.end(), self->keep_warm_bufs_.begin(), self->keep_warm_bufs_.end());
                if (self->scratch_heap_ != nil) dead.push_back(self->scratch_heap_);
                if (!dead.empty()) {
                    self->ctx_.remove_resident_allocations(dead, /*commit_now=*/true);
                }
                self->resident_slab_bufs_.clear();
                self->keep_warm_bufs_.clear();
            }
        }
    } ctor_res_guard{this, false};

    // Initialize 32-token Paged COW Radix KV Pool (Slab 0 = 32 pages = 1,024 tokens -> identical idle footprint)
    {
        const size_t max_pt_entries = static_cast<size_t>(ceil_div(static_cast<uint32_t>(max_seq_len_), RadixKvPool::PAGE_TOK)) + 4ull;
        buf_kv_page_table_ = ctx_.alloc_shared(max_pt_entries * sizeof(uint32_t));
        std::memset([(id<MTLBuffer>)buf_kv_page_table_ contents], 0, max_pt_entries * sizeof(uint32_t));
        const uint32_t s0_pages = RadixKvPool::SLAB_SCHEDULE[0];
        if (!alloc_kv_slab(0u, s0_pages)) {
            throw std::runtime_error("Failed to allocate initial Paged COW KV Slab 0");
        }
        kv_pool_.register_slab(0u, s0_pages);
        const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
        const size_t slab0_kv = (static_cast<size_t>(s0_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
        const size_t slab0_sb = (kv_bits_ < 16)
            ? (static_cast<size_t>(s0_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
            : 0ull;
        int n_fa = 0;
        for (int i = 0; i < num_layers_; ++i) {
            if (!layers_[i].is_linear) ++n_fa;
        }
        kv_bytes += static_cast<size_t>(n_fa) * (2 * slab0_kv + 2 * slab0_sb);
    }

    // Sparse MoE and Apple10 (M5 Max NAX 2-pass Q4->FP16) both benefit strongly from M=1024 prefill chunks
    // (2x fewer full-weight DRAM dequant/expert sweeps + higher NAX TFLOPS!).
    if ((is_moe_ || ctx_.is_apple10_m5()) && !(ane_ && ane_->ready())) {
        chunk_size_ = std::min(1024, std::max(512, max_seq_len_));
    }
    // Persistent scratch sizing (computed before MTP scratch so MTP buffers are allocated ONCE at C_attn!)
    // When ANE is active, attention & MTP scratch supports up to 512+64 = 576-tok halves (1152-tok co-exec chunks!)
    // while MLP scratch stays at chunk_size_ (512) to keep peak RAM lean!
    size_t C_mlp  = static_cast<size_t>(chunk_size_);
    size_t C_attn = (ane_ && ane_->ready())
        ? std::max(std::max<size_t>(C_mlp, 512u),
                   static_cast<size_t>(ane_->active_subs() * ane_->block_rows() + 64))
        : std::max<size_t>(C_mlp, 512u);
    c_attn_ = C_attn;

    // Optional DFlash 2 block-diffusion drafter (replaces 1-layer MTP & BitScreen -> saves ~288 MiB!)
    if (want_dflash) {
        try {
            dflash_ = std::make_unique<DFlashEngine>(ctx_, resolved_dflash);
            const DFlashConfig& dcfg = dflash_->config();
            if (!dflash_->ready()) {
                throw std::runtime_error("Failed to initialize DFlash 2 engine from " + resolved_dflash);
            }
            if (dcfg.hidden_size != hidden_size_ || dcfg.vocab_size != vocab_size_) {
                throw std::runtime_error("DFlash 2 hidden_size/vocab_size mismatch with target Qwen3.8 model");
            }
            const int max_df_block = std::min(MAX_VERIFY, 8);
            if (dcfg.block_size < 2 || dcfg.block_size > max_df_block) {
                throw std::runtime_error("Unsupported DFlash 2 block_size (expected 2.." + std::to_string(max_df_block) + ")");
            }
            if (dcfg.head_dim != 128) {
                throw std::runtime_error("Unsupported DFlash 2 head_dim=" + std::to_string(dcfg.head_dim) + " (expected 128)");
            }
            if (dcfg.num_heads <= 0 || dcfg.num_kv_heads <= 0 || (dcfg.num_heads % dcfg.num_kv_heads) != 0) {
                throw std::runtime_error("Invalid DFlash 2 head counts (num_heads must be divisible by num_kv_heads)");
            }
            if (dcfg.conv_kernel_size != 2) {
                throw std::runtime_error("Unsupported DFlash 2 conv_kernel_size=" + std::to_string(dcfg.conv_kernel_size) + " (expected 2)");
            }
            const size_t target_kv_dim = static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_);
            const size_t target_q_cap = std::max<size_t>(
                static_cast<size_t>(lin_num_k_heads_) * static_cast<size_t>(lin_head_k_dim_),
                static_cast<size_t>(num_heads_) * static_cast<size_t>(head_dim_));
            if (static_cast<size_t>(dcfg.num_kv_heads) * static_cast<size_t>(dcfg.head_dim) > target_kv_dim) {
                throw std::runtime_error("DFlash 2 KV dim exceeds target scratch capacity");
            }
            if (static_cast<size_t>(dcfg.num_heads) * static_cast<size_t>(dcfg.head_dim) > target_q_cap) {
                throw std::runtime_error("DFlash 2 Q dim exceeds target scratch capacity");
            }
            if (dcfg.selector_top_k <= 0 || dcfg.selector_top_k > 256) {
                throw std::runtime_error("DFlash 2 selector_top_k out of valid range (1..256)");
            }
            // Streaming top-K reducer supports K_sel=32 at full 2-TG/core occupancy (captures ~100% bigram mass!)
            df_sel_top_k_ = std::clamp<uint32_t>(std::max<uint32_t>(32u, static_cast<uint32_t>(dcfg.selector_top_k)), 1u, 32u);
            for (int tid : dcfg.target_layer_ids) {
                if (tid < 0 || tid >= num_layers_) {
                    throw std::runtime_error("DFlash 2 target_layer_id=" + std::to_string(tid) +
                                             " out of range for target num_layers=" + std::to_string(num_layers_));
                }
            }
            if (dflash_->fc().out_dim != static_cast<uint32_t>(hidden_size_) ||
                dflash_->fc().in_dim != static_cast<uint32_t>(dcfg.target_layer_ids.size()) * static_cast<uint32_t>(hidden_size_)) {
                throw std::runtime_error("DFlash 2 fc.weight shape mismatch with target_layer_ids x hidden_size");
            }

            ctx_.load_shader_file("dflash", shader_dir + "/dflash.metal");
            pso_df_rmsnorm_f16_               = ctx_.pipeline("dflash", "dflash_rmsnorm_f16");
            pso_df_sk_reduce_rmsnorm_f16_     = ctx_.pipeline("dflash", "dflash_sk_reduce_rmsnorm_f16");
            pso_df_conv_prep_f16_             = ctx_.pipeline("dflash", "dflash_conv_prepare_f16");
            pso_df_conv_fin_norm_f16_         = ctx_.pipeline("dflash", "dflash_conv_finish_add_rmsnorm_f16");
            pso_df_sk_reduce_conv_fin_norm_f16_ = ctx_.pipeline("dflash", "dflash_sk_reduce_conv_fin_norm_f16");
            pso_df_kp_conv_prep_              = ctx_.pipeline("dflash", "dflash_kernel_proj_conv_prep_f16");
            auto make_df_mma8 = [&](const std::string& fn) -> id {
                if (!is_apple7) return ctx_.pipeline("dflash", fn);
                return ctx_.pipeline_u32_constants("dflash", fn, "", {}, {{8u, true}});
            };
            pso_df_qkv_fused_                 = make_df_mma8("dflash_qkv_fused_q4_f16x");
            pso_df_oproj_conv_fin_add_        = make_df_mma8("dflash_o_proj_conv_fin_add_f16x");
            pso_df_sk_conv_fin_add_p1_        = ctx_.pipeline("dflash", "dflash_sk_reduce_conv_fin_add_p1");
            pso_df_sk_reduce_sq_p1_           = ctx_.pipeline("dflash", "dflash_sk_reduce_sq_p1");
            pso_df_rmsnorm_apply_f16_         = ctx_.pipeline("dflash", "dflash_rmsnorm_apply_f16");
            pso_df_kv_write_                  = ctx_.pipeline("dflash", "dflash_context_kv_write");
            pso_df_qkv_prep_                  = ctx_.pipeline("dflash", "dflash_qkv_prep");
            {
                const uint32_t df_gqa = static_cast<uint32_t>(dcfg.num_heads / std::max(1, dcfg.num_kv_heads));
                const std::string df_key = "d" + std::to_string(dcfg.head_dim) + "_g" + std::to_string(df_gqa) + "_q0";
                pso_df_unified_attn_p1_ = ctx_.pipeline_u32_constants(
                    "unified_attn", "rawmetal_unified_attn_p1", df_key,
                    {{20u, static_cast<uint32_t>(dcfg.head_dim)}, {21u, df_gqa}, {22u, 0u}});
                pso_df_unified_attn_p2_ = ctx_.pipeline_u32_constants(
                    "unified_attn", "rawmetal_unified_attn_combine_p2", "d" + std::to_string(dcfg.head_dim),
                    {{20u, static_cast<uint32_t>(dcfg.head_dim)}});
            }
            pso_df_topk16_p2_          = ctx_.pipeline("dflash", "dflash_lmhead_topk16_p2");
            pso_df_lmhead_q4_          = ctx_.pipeline("dflash", "dflash_lmhead_q4_f16x");
            pso_df_lmhead_q4_topk16_p1_ = make_df_mma8("dflash_lmhead_q4_topk16_p1");
            pso_df_topk16_p1_idx_      = ctx_.pipeline("dflash", "dflash_lmhead_topk16_p1_indexed");
            pso_df_cand_select_        = ctx_.pipeline("dflash", "dflash_candidate_select");
            pso_df_capture_hidden_     = ctx_.pipeline("dflash", "dflash_capture_hidden");
            pso_df_hidden_proj_f16_    = ctx_.pipeline("dflash", "dflash_hidden_proj_f16");
            pso_df_embed_inpaint_q4_   = ctx_.pipeline("dflash", "dflash_embed_inpaint_q4");

            // 5-layer FP16 sliding-window ring KV cache ([Hkv, window, D] per layer, ~40 MiB total!)
            df_k_cache_.resize(static_cast<size_t>(dcfg.num_layers), nil);
            df_v_cache_.resize(static_cast<size_t>(dcfg.num_layers), nil);
            const size_t ring_sz = static_cast<size_t>(dcfg.num_kv_heads) * dcfg.sliding_window * dcfg.head_dim * sizeof(uint16_t);
            for (int l = 0; l < dcfg.num_layers; ++l) {
                df_k_cache_[l] = ctx_.alloc_private(ring_sz);
                df_v_cache_[l] = ctx_.alloc_private(ring_sz);
                kv_bytes += 2 * ring_sz;
            }

            // Compact target-hidden capture buffer (per-chunk, NOT 2048 rows!) + block-8 draft scratch (~0.75 MiB)
            const size_t n_tgt = dcfg.target_layer_ids.size();
            const size_t B = static_cast<size_t>(dcfg.block_size);
            const size_t P = B - 1u;
            const size_t H = static_cast<size_t>(dcfg.hidden_size);
            const size_t G_dyn = 2u * static_cast<size_t>(dcfg.conv_kernel_size) * (H / static_cast<size_t>(dcfg.conv_group_size));
            const size_t num_chunks = std::max<size_t>(256u, ceil_div(static_cast<uint32_t>(vocab_size_), 2048u));

            df_cap_rows_      = (ane_ && ane_->ready()) ? (2 * C_attn) : C_attn;
            buf_df_capture_   = ctx_.alloc_private(df_cap_rows_ * n_tgt * H * sizeof(uint16_t));
            buf_df_ids_       = ctx_.alloc_shared(B * sizeof(int));
            buf_df_h_         = ctx_.alloc_shared(B * H * sizeof(float));
            buf_df_x_         = ctx_.alloc_private(B * H * sizeof(uint16_t));
            buf_df_x2_        = ctx_.alloc_private(B * H * sizeof(uint16_t));
            buf_df_dyn_       = ctx_.alloc_private(B * G_dyn * sizeof(float));
            buf_df_o_         = ctx_.alloc_private(B * H * sizeof(float));
            buf_df_q_h_       = ctx_.alloc_private(static_cast<size_t>(dcfg.num_heads) * 8u * dcfg.head_dim * sizeof(uint16_t));
            buf_df_kn_        = ctx_.alloc_private(static_cast<size_t>(dcfg.num_kv_heads) * B * dcfg.head_dim * sizeof(uint16_t));
            buf_df_vn_        = ctx_.alloc_private(static_cast<size_t>(dcfg.num_kv_heads) * B * dcfg.head_dim * sizeof(uint16_t));
            buf_df_attn_out_  = ctx_.alloc_private(B * static_cast<size_t>(dcfg.num_heads) * dcfg.head_dim * sizeof(uint16_t));
            buf_df_topk_part_ = ctx_.alloc_private(P * num_chunks * static_cast<size_t>(df_sel_top_k_) * sizeof(LogitCand));
            buf_df_topk_out_  = ctx_.alloc_shared(P * static_cast<size_t>(df_sel_top_k_) * sizeof(LogitCand));
            buf_df_sel_h_     = ctx_.alloc_shared(P * static_cast<size_t>(dcfg.selector_rank) * sizeof(uint16_t));
            dflash_loaded_ = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[dflash] Disabling DFlash drafter (%s)\n", e.what());
            df_k_cache_.clear();
            df_v_cache_.clear();
            dflash_.reset();
            dflash_loaded_ = false;
        }
    }

    // Optional MTP drafter loading (skipped when DFlash 2 is active; check bundled store_ FIRST!)
    std::string resolved_mtp = dflash_loaded_ ? std::string() : mtp_dir;
    if (resolved_mtp == "off" || resolved_mtp == "none") {
        resolved_mtp.clear();
    } else if (resolved_mtp == "auto") {
        std::string cand_dir = model_dir + "-mtp";
        std::string cand_file = model_dir + "/model-mtp.safetensors";
        std::string cand_sibling = std::filesystem::path(model_dir).parent_path().string() + "/awq4-mtp";
        if (store_.has("mtp.fc.weight")) resolved_mtp = "__bundled__";
        else if (std::filesystem::is_directory(cand_dir)) resolved_mtp = cand_dir;
        else if (std::filesystem::is_regular_file(cand_file)) resolved_mtp = cand_file;
        else if (model_dir.find("rowq4") != std::string::npos && std::filesystem::is_directory(cand_sibling)) resolved_mtp = cand_sibling;
        else resolved_mtp.clear();
    }

    if (!resolved_mtp.empty()) {
        const SafetensorsStore* ms = &store_;
        std::string mp = "mtp.";
        if (resolved_mtp != "__bundled__") {
            if (std::filesystem::is_directory(resolved_mtp)) {
                for (const auto& entry : std::filesystem::directory_iterator(resolved_mtp)) {
                    if (entry.path().extension() == ".safetensors") {
                        mtp_store_.load_file(ctx_.device(), entry.path().string(), "", /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
                    }
                }
            } else {
                mtp_store_.load_file(ctx_.device(), resolved_mtp, "", /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
            }
            ms = &mtp_store_;
            mp = mtp_store_.has("mtp.fc.weight") ? "mtp." : "";
        }

        mtp_.fc                    = load_q4(*ms, mp + "fc");
        mtp_.pre_fc_norm_embedding = ms->get(mp + "pre_fc_norm_embedding.weight");
        mtp_.pre_fc_norm_hidden    = ms->get(mp + "pre_fc_norm_hidden.weight");
        mtp_.norm                  = ms->get(mp + "norm.weight");

        std::string lp = mp + "layers.0.";
        mtp_.layer.is_linear      = false;
        mtp_.layer.input_norm     = ms->get(lp + "input_layernorm.weight");
        mtp_.layer.post_attn_norm = ms->get(lp + "post_attention_layernorm.weight");
        mtp_.layer.q_proj         = load_q4(*ms, lp + "self_attn.q_proj");
        mtp_.layer.k_proj         = load_q4(*ms, lp + "self_attn.k_proj");
        mtp_.layer.v_proj         = load_q4(*ms, lp + "self_attn.v_proj");
        mtp_.layer.o_proj         = load_q4(*ms, lp + "self_attn.o_proj");
        mtp_.layer.q_norm         = ms->get(lp + "self_attn.q_norm.weight");
        mtp_.layer.k_norm         = ms->get(lp + "self_attn.k_norm.weight");
        if (is_moe_ && ms->has(lp + "mlp.gate.weight")) {
            mtp_.layer.is_moe = true;
            mtp_.layer.moe_layer_idx = num_layers_;
            mtp_.layer.router_w = ms->get(lp + "mlp.gate.weight");
            if (ms->has(lp + "mlp.shared_expert_gate.weight")) {
                mtp_.layer.sh_gate_w = ms->get(lp + "mlp.shared_expert_gate.weight");
            }
            if (ms->has(lp + "mlp.shared_expert.gate_proj.weight")) {
                mtp_.layer.sh_gate_proj = load_q4(*ms, lp + "mlp.shared_expert.gate_proj");
                mtp_.layer.sh_up_proj   = load_q4(*ms, lp + "mlp.shared_expert.up_proj");
                mtp_.layer.sh_down_proj = load_q4(*ms, lp + "mlp.shared_expert.down_proj");
            }
            if (ms->has(lp + "mlp.switch_mlp.gate_proj.weight")) {
                mtp_.layer.exps_gate = load_moe_q4(*ms, lp + "mlp.switch_mlp.gate_proj");
                mtp_.layer.exps_up   = load_moe_q4(*ms, lp + "mlp.switch_mlp.up_proj");
                mtp_.layer.exps_down = load_moe_q4(*ms, lp + "mlp.switch_mlp.down_proj");
            }
        } else {
            mtp_.layer.gate_proj      = load_q4(*ms, lp + "mlp.gate_proj");
            mtp_.layer.up_proj        = load_q4(*ms, lp + "mlp.up_proj");
            mtp_.layer.down_proj      = load_q4(*ms, lp + "mlp.down_proj");
        }

        // Compile MTP-only and flat-KV pipelines lazily only when MTP drafter is active
        pso_mma_lmhead_max_f16x_indexed_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", true, false);
        pso_qmv_q4_f16x_indexed_max_     = make_lmh_max("qmv_q4_g64_f16x_max_unified",      true, false);
        pso_mtp_sample_draft_            = ctx_.pipeline("common", "mtp_sample_draft_gpu");
        pso_mtp_sample_draft_batch_      = ctx_.pipeline("common", "mtp_sample_draft_batch_gpu");
        pso_mtp_embed_concat_f16_        = ctx_.pipeline_u32_constants("qwen38", "qwen_mtp_embed_concat_f16_unified", "seq",    {}, {{9u, false}});
        pso_mtp_embed_concat_gather_f16_ = ctx_.pipeline_u32_constants("qwen38", "qwen_mtp_embed_concat_f16_unified", "gather", {}, {{9u, true}});
        pso_rmsnorm_dual_scatter_f16_    = ctx_.pipeline("qwen38", "qwen_rmsnorm_dual_scatter_f16");

        // Lossless KV4 + 4k windowed attention for the 1-layer MTP drafter ONLY (independent of target kv_bits_!)
        mtp_kv_bits_ = (head_dim_ == 256) ? 4 : kv_bits_;
        const uint32_t mkb = static_cast<uint32_t>(mtp_kv_bits_);
        pso_fa_kv_prep_mtp_[0]    = make_kv_prep(mkb, 0u, false);
        pso_fa_kv_prep_mtp_[1]    = make_kv_prep(mkb, 1u, false);
        pso_fa_kv_prep_mtp_[2]    = make_kv_prep(mkb, 2u, false);
        pso_fa_prefill_hier_mtp_  = make_hier_prefill(mkb, false);
        if (mtp_kv_bits_ < 16) {
            if (mtp_kv_bits_ == kv_bits_) {
                pso_mtp_unified_attn_p1_        = pso_unified_attn_p1_;
                pso_mtp_unified_attn_p1_2d_     = pso_unified_attn_p1_2d_;
                pso_mtp_unified_attn_p1_2d_bq48_ = pso_unified_attn_p1_2d_bq48_;
                pso_mtp_unified_attn_p1_m1_reg_ = pso_unified_attn_p1_m1_reg_;
                pso_mtp_unified_attn_p2_        = pso_unified_attn_p2_;
            } else {
                const uint32_t gqa = static_cast<uint32_t>(num_heads_ / std::max(1, num_kv_heads_));
                const uint32_t mqm = kv_bits_to_quant_mode(mtp_kv_bits_);
                const std::string mkey = "d" + std::to_string(head_dim_) + "_g" + std::to_string(gqa) + "_q" + std::to_string(mqm);
                pso_mtp_unified_attn_p1_ = ctx_.pipeline_u32_constants(
                    "unified_attn", "rawmetal_unified_attn_p1", mkey,
                    {{20u, static_cast<uint32_t>(head_dim_)}, {21u, gqa}, {22u, mqm}});
                if (head_dim_ == 256 && pso_unified_attn_p1_2d_ != nil) {
                    pso_mtp_unified_attn_p1_2d_ = ctx_.pipeline_u32_constants(
                        "unified_attn", "rawmetal_unified_attn_p1_2d", mkey,
                        {{20u, 256u}, {21u, gqa}, {22u, mqm}});
                    pso_mtp_unified_attn_p1_2d_bq48_ = ctx_.pipeline_u32_constants(
                        "unified_attn", "rawmetal_unified_attn_p1_2d_bq48", mkey,
                        {{20u, 256u}, {21u, gqa}, {22u, mqm}});
                    pso_mtp_unified_attn_p1_m1_reg_ = ctx_.pipeline_u32_constants(
                        "unified_attn", "rawmetal_unified_attn_p1_m1_reg", mkey,
                        {{20u, 256u}, {21u, gqa}, {22u, mqm}});
                }
                pso_mtp_unified_attn_p2_ = pso_unified_attn_p2_;
            }
        } else {
            pso_mtp_unified_attn_p1_        = pso_unified_attn_p1_;
            pso_mtp_unified_attn_p1_2d_     = pso_unified_attn_p1_2d_;
            pso_mtp_unified_attn_p1_2d_bq48_ = pso_unified_attn_p1_2d_bq48_;
            pso_mtp_unified_attn_p1_m1_reg_ = pso_unified_attn_p1_m1_reg_;
            pso_mtp_unified_attn_p2_        = pso_unified_attn_p2_;
        }
        if (sparse_kv_budget_ > 0) {
            pso_quest_build_bounds_flat_ = make_quest_bounds(mkb, false);
        }

        size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
        size_t kv_sz = (static_cast<size_t>(kv_cap_) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / mtp_elem_div;
        mtp_k_cache_ = ctx_.alloc_private(kv_sz);
        mtp_v_cache_ = ctx_.alloc_private(kv_sz);
        kv_bytes += 2 * kv_sz;
        if (mtp_kv_bits_ < 16) {
            size_t sb_sz = static_cast<size_t>(kv_cap_) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t);
            mtp_k_sb_ = ctx_.alloc_private(sb_sz);
            mtp_v_sb_ = ctx_.alloc_private(sb_sz);
            kv_bytes += 2 * sb_sz;
        }

        buf_mtp_seed_hid_   = ctx_.alloc_private(16ull * hidden_size_ * sizeof(float));
        buf_mtp_last_hid_   = ctx_.alloc_private(hidden_size_ * sizeof(float));
        buf_mtp_verify_hid_ = ctx_.alloc_private(16ull * hidden_size_ * sizeof(float));
        buf_mtp_in_hid_     = ctx_.alloc_private((C_attn + 1) * hidden_size_ * sizeof(float));
        buf_mtp_sync_ids_   = ctx_.alloc_shared(static_cast<size_t>(MAX_VERIFY + 10) * sizeof(int));
        mtp_loaded_ = true;
    }

    // Demand-driven Q4 (aligned16 vs unaligned), SwiGLU, GDN-WY & Wide-DAG PSO compilation:
    // inspects loaded target/DFlash/MTP weight alignments & active features so zero dead PSOs
    // are instantiated (cuts ~18-24 redundant Metal PSOs & ~150-200 ms warm load latency!).
    {
        bool need_q4_a16 = false, need_q4_base = false;
        bool need_sw8_a16 = false, need_sw8_base = false;
        bool need_sw_other_a16 = false, need_sw_other_base = false;
        auto scan_q4 = [&](const Q4Weight& w) {
            if (w.w.buffer == nil) return;
            if (q4_is_aligned16(w)) need_q4_a16 = true;
            else                    need_q4_base = true;
        };
        auto scan_sw_all = [&](const Q4Weight& g, const Q4Weight& u) {
            if (g.w.buffer == nil || u.w.buffer == nil) return;
            if (q4_pair_aligned16(g, u)) { need_sw8_a16 = true;  need_sw_other_a16 = true; }
            else                         { need_sw8_base = true; need_sw_other_base = true; }
        };
        auto scan_sw8 = [&](const Q4Weight& g, const Q4Weight& u) {
            if (g.w.buffer == nil || u.w.buffer == nil) return;
            if (q4_pair_aligned16(g, u)) need_sw8_a16 = true;
            else                         need_sw8_base = true;
        };

        scan_q4(lm_head_);
        for (int i = 0; i < num_layers_; ++i) {
            const LayerWeights& lw = layers_[i];
            if (lw.is_linear) {
                scan_q4(lw.in_proj_qkv);
                scan_q4(lw.in_proj_z);
                scan_q4(lw.in_proj_a);
                scan_q4(lw.in_proj_b);
                scan_q4(lw.out_proj);
            } else {
                scan_q4(lw.q_proj);
                scan_q4(lw.k_proj);
                scan_q4(lw.v_proj);
                scan_q4(lw.o_proj);
            }
            if (lw.is_moe) {
                scan_q4(lw.sh_down_proj);
                scan_sw_all(lw.sh_gate_proj, lw.sh_up_proj);
            } else if (lw.ane_share_idx < 0) {
                scan_q4(lw.down_proj);
                scan_sw_all(lw.gate_proj, lw.up_proj);
            }
        }
        if (dflash_loaded_) {
            scan_q4(as_q4(dflash_->fc()));
            const int df_nl = dflash_->config().num_layers;
            for (int l = 0; l < df_nl; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                scan_q4(as_q4(dl.attn_kernel_proj));
                scan_q4(as_q4(dl.mlp_kernel_proj));
                scan_q4(as_q4(dl.q_proj));
                scan_q4(as_q4(dl.k_proj));
                scan_q4(as_q4(dl.v_proj));
                scan_q4(as_q4(dl.o_proj));
                scan_q4(as_q4(dl.down_proj));
                scan_sw8(as_q4(dl.gate_proj), as_q4(dl.up_proj));
            }
        }
        if (mtp_loaded_) {
            scan_q4(mtp_.fc);
            scan_q4(mtp_.layer.q_proj);
            scan_q4(mtp_.layer.k_proj);
            scan_q4(mtp_.layer.v_proj);
            scan_q4(mtp_.layer.o_proj);
            if (mtp_.layer.is_moe) {
                scan_q4(mtp_.layer.sh_down_proj);
                scan_sw_all(mtp_.layer.sh_gate_proj, mtp_.layer.sh_up_proj);
            } else {
                scan_q4(mtp_.layer.down_proj);
                scan_sw_all(mtp_.layer.gate_proj, mtp_.layer.up_proj);
            }
        }

        const bool lmh_a16 = q4_is_aligned16(lm_head_);
        auto pso_m4_a16 = [&](const std::string& fn, bool is_swiglu = false) -> id {
            PipelineHints h = is_swiglu ? PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true)
                                        : PipelineHints::q4_weights(/*tg_mult32=*/true);
            return ctx_.pipeline_u32_constants("m4_matmul", fn, fn + "_a16", {}, {{30u, true}}, h);
        };
        if (metal4_nax_active_) {
            try {
                const bool need_lmh_base = (dflash_loaded_ && pld_enabled_ && !lmh_a16);
                const bool need_lmh_a16  = (dflash_loaded_ && pld_enabled_ && lmh_a16);
                id m4_tiled_base = need_q4_base       ? ctx_.pipeline("m4_matmul", "qmm_q4_g64_tiled_f16x_m4") : nil;
                id m4_tiled_a16  = need_q4_a16        ? pso_m4_a16("qmm_q4_g64_tiled_f16x_m4") : nil;
                id m4_sw_base    = need_sw_other_base ? ctx_.pipeline("m4_matmul", "qmm_q4_g64_swiglu_f16x_m4") : nil;
                id m4_sw_a16     = need_sw_other_a16  ? pso_m4_a16("qmm_q4_g64_swiglu_f16x_m4", /*is_swiglu=*/true) : nil;
                id m4_lmh_base   = need_lmh_base      ? ctx_.pipeline("m4_matmul", "qmm_q4_g64_tiled_lmhead_max_f16x_m4") : nil;
                id m4_lmh_a16    = need_lmh_a16       ? pso_m4_a16("qmm_q4_g64_tiled_lmhead_max_f16x_m4") : nil;
                const bool ok =
                    (!need_q4_base       || m4_tiled_base != nil) &&
                    (!need_q4_a16        || m4_tiled_a16  != nil) &&
                    (!need_sw_other_base || m4_sw_base    != nil) &&
                    (!need_sw_other_a16  || m4_sw_a16     != nil) &&
                    (!need_lmh_base      || m4_lmh_base   != nil) &&
                    (!need_lmh_a16       || m4_lmh_a16    != nil);
                if (ok) {
                    if (need_q4_base)       pso_qmm_q4_tiled_f16x_                = m4_tiled_base;
                    if (need_q4_a16)        pso_qmm_q4_tiled_f16x_a16_            = m4_tiled_a16;
                    if (need_sw_other_base) pso_qmm_q4_swiglu_f16x_               = m4_sw_base;
                    if (need_sw_other_a16)  pso_qmm_q4_swiglu_f16x_a16_           = m4_sw_a16;
                    if (need_lmh_base)      pso_qmm_q4_tiled_lmhead_max_f16x_     = m4_lmh_base;
                    if (need_lmh_a16)       pso_qmm_q4_tiled_lmhead_max_f16x_a16_ = m4_lmh_a16;
                } else {
                    std::fprintf(stderr, "[metal4] Failed to resolve m4_matmul PSO(s); falling back to Metal 3.0\n");
                    metal4_nax_active_ = false;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[metal4] m4_matmul PSO init failed (%s); falling back to Metal 3.0\n", e.what());
                metal4_nax_active_ = false;
            } catch (...) {
                std::fprintf(stderr, "[metal4] m4_matmul PSO init failed; falling back to Metal 3.0\n");
                metal4_nax_active_ = false;
            }
        }

        if (metal4_mpp_2pass_active_) {
            try {
                pso_q4_g64_to_f16_     = ctx_.pipeline("m4_matmul", "qmm_q4_g64_to_f16");
                pso_q4_g64_to_f16_a16_ = pso_m4_a16("qmm_q4_g64_to_f16");
                pso_qmm_mpp_f16_       = ctx_.pipeline("m4_matmul", "qmm_mpp_f16_64_64_4");
                pso_qmm_mpp_f16_acc_   = ctx_.pipeline("m4_matmul", "qmm_mpp_f16_64_64_4_acc");
                if (ctx_.is_apple10_m5()) {
                    pso_qmm_mpp_f16_128_       = ctx_.pipeline("m4_matmul", "qmm_mpp_f16_128_64_4");
                    pso_qmm_mpp_f16_128_acc_   = ctx_.pipeline("m4_matmul", "qmm_mpp_f16_128_64_4_acc");
                    pso_qmm_mpp_f16_128_out16_ = ctx_.pipeline("m4_matmul", "qmm_mpp_f16_128_64_4_out16");
                    pso_qmm_silu_mul_f16_      = ctx_.pipeline("m4_matmul", "qmm_silu_mul_f16_inplace");
                }
                if (pso_q4_g64_to_f16_ == nil || pso_qmm_mpp_f16_ == nil || pso_qmm_mpp_f16_acc_ == nil) {
                    metal4_mpp_2pass_active_ = false;
                } else {
                    // Apple7-9: cap Wh at 32 MiB so it stays in M1 Max's 48 MB SLC.
                    // Apple10 (M5 Max NAX): allow up to 192 MiB so dense 17408x5120 MLP runs at 50+ TFLOPS!
                    const uint64_t kMaxMppWhElems = ctx_.is_apple10_m5()
                        ? (96ull * 1024ull * 1024ull)
                        : (16ull * 1024ull * 1024ull);
                    uint64_t max_nk = 0;
                    auto track_nk = [&](const Q4Weight& w) {
                        if (w.w.buffer != nil && w.out_dim >= 512u && (w.in_dim & 63u) == 0u) {
                            uint64_t nk = static_cast<uint64_t>(w.out_dim) * static_cast<uint64_t>(w.in_dim);
                            if (nk <= kMaxMppWhElems && nk > max_nk) max_nk = nk;
                        }
                    };
                    for (const auto& lw : layers_) {
                        if (lw.is_linear) {
                            track_nk(lw.in_proj_qkv); track_nk(lw.in_proj_z); track_nk(lw.out_proj);
                        } else {
                            track_nk(lw.q_proj); track_nk(lw.k_proj); track_nk(lw.v_proj); track_nk(lw.o_proj);
                        }
                        if (lw.is_moe) {
                            track_nk(lw.sh_down_proj);
                        } else {
                            track_nk(lw.gate_proj); track_nk(lw.up_proj); track_nk(lw.down_proj);
                        }
                    }
                    if (max_nk > 0) {
                        buf_mpp_wh_ = ctx_.alloc_private(static_cast<size_t>(max_nk) * sizeof(uint16_t));
                        mpp_wh_cap_elems_ = max_nk;
                        if (ctx_.is_apple10_m5() && !is_moe_ && pso_qmm_mpp_f16_128_out16_ != nil && pso_qmm_silu_mul_f16_ != nil) {
                            buf_mpp_up_f16_ = ctx_.alloc_private(static_cast<size_t>(C_mlp) * static_cast<size_t>(intermediate_size_) * sizeof(uint16_t));
                        }
                    } else {
                        metal4_mpp_2pass_active_ = false;
                    }
                }
            } catch (...) {
                metal4_mpp_2pass_active_ = false;
            }
        }
        if (need_q4_base) {
            pso_mma_qmm8_f16x_    = make_mma_q4(1u, true, false, false);
            pso_mma_qmm8_f16x_sk_ = make_mma_q4(1u, true, true,  false);
            pso_mma_qmm16_f16x_   = make_mma_q4(2u, true, false, false);
            pso_mma_qmm24_f16x_   = make_mma_q4(3u, true, false, false);
            if (!metal4_nax_active_) {
                pso_qmm_q4_tiled_f16x_ = ctx_.pipeline("common", "qmm_q4_g64_tiled_f16x");
            }
            pso_qmv_q4_f16x_      = make_qmv_f16x(false, false);
            pso_qmv_q4_f16x_sk_   = make_qmv_f16x(true,  false);
        }
        if (need_q4_a16) {
            pso_mma_qmm8_f16x_a16_    = make_mma_q4(1u, true, false, true);
            pso_mma_qmm8_f16x_sk_a16_ = make_mma_q4(1u, true, true,  true);
            pso_mma_qmm16_f16x_a16_   = make_mma_q4(2u, true, false, true);
            pso_mma_qmm24_f16x_a16_   = make_mma_q4(3u, true, false, true);
            if (!metal4_nax_active_) {
                pso_qmm_q4_tiled_f16x_a16_ = pso_q4_a16("qmm_q4_g64_tiled_f16x");
            }
            pso_qmv_q4_f16x_a16_      = make_qmv_f16x(false, true);
            pso_qmv_q4_f16x_sk_a16_   = make_qmv_f16x(true,  true);
        }
        // Multi-row QMV:
        //   - Apple8+: alignment-agnostic MR=2,3 linear & MR=2,3,4 SwiGLU.
        //   - Apple7 (M1): MR=2 lean TN=2 aligned-uint4 QMV (267 GB/s SwiGLU, 209 GB/s down_proj!),
        //     while MR=3,4 stay disabled so M=3..8 use zero-spill KS=8 streaming-t AMX (1.6x-2.4x faster!).
        if (is_apple7) {
            if (need_q4_a16) {
                pso_qmv_q4_f16x_mr_[0]    = make_qmv_f16x(false, true, 2u);
                pso_qmv_q4_f16x_sk_mr_[0] = make_qmv_f16x(true,  true, 2u);
            }
        } else if (need_q4_base || need_q4_a16) {
            pso_qmv_q4_f16x_mr_[0]    = make_qmv_f16x(false, false, 2u);
            pso_qmv_q4_f16x_mr_[1]    = make_qmv_f16x(false, false, 3u);
            pso_qmv_q4_f16x_sk_mr_[0] = make_qmv_f16x(true,  false, 2u);
            pso_qmv_q4_f16x_sk_mr_[1] = make_qmv_f16x(true,  false, 3u);
        }
        if (need_sw8_base) {
            pso_mma_qmm8_swiglu_f16_ = make_mma_swiglu(1u, false);
        }
        if (need_sw8_a16) {
            pso_mma_qmm8_swiglu_f16_a16_ = make_mma_swiglu(1u, true);
        }
        if (is_apple7) {
            if (need_sw8_a16) {
                pso_qmv_q4_swiglu_f16x_mr_[0] = make_qmv_swiglu_mr(2u, true);
            }
        } else if (need_sw8_base || need_sw8_a16) {
            pso_qmv_q4_swiglu_f16x_mr_[0] = make_qmv_swiglu_mr(2u);
            pso_qmv_q4_swiglu_f16x_mr_[1] = make_qmv_swiglu_mr(3u);
            pso_qmv_q4_swiglu_f16x_mr_[2] = make_qmv_swiglu_mr(4u);
        }
        if (need_sw_other_base) {
            pso_mma_qmm16_swiglu_f16_ = make_mma_swiglu(2u, false);
            pso_mma_qmm24_swiglu_f16_ = make_mma_swiglu(3u, false);
            if (!metal4_nax_active_) {
                pso_qmm_q4_swiglu_f16x_ = ctx_.pipeline("common", "qmm_q4_g64_swiglu_f16x");
            }
            pso_qmv_q4_swiglu_f16x_   = ctx_.pipeline("common", "qmv_q4_g64_swiglu_f16x");
        }
        if (need_sw_other_a16) {
            pso_mma_qmm16_swiglu_f16_a16_ = make_mma_swiglu(2u, true);
            pso_mma_qmm24_swiglu_f16_a16_ = make_mma_swiglu(3u, true);
            if (!metal4_nax_active_) {
                pso_qmm_q4_swiglu_f16x_a16_ = pso_q4_a16("qmm_q4_g64_swiglu_f16x", /*is_swiglu=*/true);
            }
            pso_qmv_q4_swiglu_f16x_a16_   = pso_q4_a16("qmv_q4_g64_swiglu_f16x", /*is_swiglu=*/true);
        }

        const bool spec_active = mtp_loaded_ || dflash_loaded_ || pld_enabled_;
        if (lmh_a16) {
            pso_qmv_q4_f16x_max_a16_ = make_lmh_max("qmv_q4_g64_f16x_max_unified", false, true);
            if (spec_active) {
                pso_mma_lmhead_max_f16x_a16_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", false, true);
            }
            if (dflash_loaded_ && pld_enabled_ && !metal4_nax_active_) {
                pso_qmm_q4_tiled_lmhead_max_f16x_a16_ = pso_q4_a16("qmm_q4_g64_tiled_lmhead_max_f16x");
            }
        } else {
            pso_qmv_q4_f16x_max_ = make_lmh_max("qmv_q4_g64_f16x_max_unified", false, false);
            if (spec_active) {
                pso_mma_lmhead_max_f16x_ = make_lmh_max("mma_qmm8_lmhead_max_f16x_unified", false, false);
            }
            if (dflash_loaded_ && pld_enabled_ && !metal4_nax_active_) {
                pso_qmm_q4_tiled_lmhead_max_f16x_ = ctx_.pipeline("common", "qmm_q4_g64_tiled_lmhead_max_f16x");
            }
        }

        const bool need_gdn_wy = (num_lin_layers_ > 0 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128);
        if (need_gdn_wy) {
            pso_gdn_wy_chunk_factor_     = ctx_.pipeline("qwen38", "qwen_gdn_wy_chunk_factor");
            pso_gdn_wy_chunk_recurrence_ = ctx_.pipeline("qwen38", "qwen_gdn_wy_chunk_recurrence");
            if (spec_active) {
                pso_gdn_tree_wy_verify_m8_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_verify_m8");
                pso_gdn_tree_wy_commit_    = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_commit");
            }
        }
        if (spec_active && !(need_gdn_wy && !mtp_loaded_)) {
            pso_gdn_prework_lazy_     = ctx_.pipeline("qwen38", "qwen_gdn_prework_lazy");
            pso_gdn_rec_lazy_         = ctx_.pipeline("qwen38", "qwen_gdn_recurrence_lazy");
            pso_gdn_rec_tree_lazy_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s4", {{4u, 4u}});
            pso_gdn_rec_tree_lazy_s1_ = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s1", {{4u, 1u}});
            pso_gdn_rec_tree_lazy_s2_ = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_lazy_unified", "s2", {{4u, 2u}});
        }
        if (dflash_loaded_ && pld_enabled_) {
            pso_gdn_prework_tree_wide_      = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_tree_unified", "wide", {}, {{7u, true}});
            pso_gdn_rec_tree_hl_bf16_s4_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_hl_bf16_unified", "s4", {{4u, 4u}});
            pso_gdn_rec_tree_hl_bf16_       = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_recurrence_tree_hl_bf16_unified", "s7", {{4u, 7u}});
            pso_gdn_prework_replay_wide_    = ctx_.pipeline_u32_constants("qwen38", "qwen_gdn_prework_replay_unified", "wide", {}, {{7u, true}});
            pso_fa_q_prep_[0][3]            = make_q_prep(false, 3u);
            pso_fa_kv_prep_paged_[3]        = make_kv_prep(static_cast<uint32_t>(kv_bits_), 3u, true);
            pso_kv_compact_paged_wide_      = ctx_.pipeline_u32_constants("qwen38", "qwen_kv_compact_paged_unified", "wide", {}, {{7u, true}});
            if (need_gdn_wy) {
                pso_gdn_tree_wy_factor_m64_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_factor_m64");
                pso_gdn_tree_wy_verify_m64_ = ctx_.pipeline("qwen38", "qwen_gdn_tree_wy_verify_m64");
            }
        }
    }

    // Shared speculative verification & Lazy Fused GDN Replay buffers (used by MTP, DFlash 2, and standalone PLD; sized for up to 16 tree nodes!)
    if (mtp_loaded_ || dflash_loaded_ || pld_enabled_) {
        for (int sl = 0; sl < 2; ++sl) {
            rec_qkv_[sl].resize(num_layers_, nil);
            rec_a_[sl].resize(num_layers_, nil);
            rec_b_[sl].resize(num_layers_, nil);
        }
        rec_slot_ = 0;
        rec_slot_used_wy_[0] = false;
        rec_slot_used_wy_[1] = false;
        for (int i = 0; i < num_layers_; ++i) {
            if (!layers_[i].is_linear) continue;
            for (int sl = 0; sl < 2; ++sl) {
                rec_qkv_[sl][i] = ctx_.alloc_private(16ull * lin_conv_dim_ * sizeof(float));
                rec_a_[sl][i]   = ctx_.alloc_private(16ull * lin_num_v_heads_ * sizeof(float));
                rec_b_[sl][i]   = ctx_.alloc_private(16ull * lin_num_v_heads_ * sizeof(float));
                kv_bytes += 16ull * (lin_conv_dim_ + 2 * lin_num_v_heads_) * sizeof(float);
            }
        }
        // Packed Tree-WY m8 Rank-L commit buffers across all linear layers (2 ping-pong slots, ~24 MiB total)
        if (num_lin_layers_ > 0 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) {
            auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
            rec_wy_k_stride_     = align256(8ull * static_cast<size_t>(lin_num_k_heads_) * lin_head_k_dim_ * sizeof(float));
            rec_wy_u_stride_     = align256(8ull * static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * sizeof(float));
            rec_wy_gamma_stride_ = align256(8ull * static_cast<size_t>(lin_num_v_heads_) * 2ull * sizeof(float));
            const size_t nl = static_cast<size_t>(num_lin_layers_);
            for (int sl = 0; sl < 2; ++sl) {
                buf_rec_wy_k_[sl]     = ctx_.alloc_private(nl * rec_wy_k_stride_);
                buf_rec_wy_u_[sl]     = ctx_.alloc_private(nl * rec_wy_u_stride_);
                buf_rec_wy_gamma_[sl] = ctx_.alloc_private(nl * rec_wy_gamma_stride_);
                kv_bytes += nl * (rec_wy_k_stride_ + rec_wy_u_stride_ + rec_wy_gamma_stride_);
            }
        }
        buf_mtp_logits_     = ctx_.alloc_shared(16ull * vocab_size_ * sizeof(float));
        buf_mtp_argmax_     = ctx_.alloc_shared(16ull * sizeof(uint32_t));
        buf_verify_row_max_ = ctx_.alloc_private(16ull * sizeof(float));
        buf_verify_cands_   = ctx_.alloc_shared(16ull * MAX_VERIFY_CANDS * sizeof(LogitCand));
        buf_verify_cnt_     = ctx_.alloc_shared(16ull * sizeof(uint32_t));
        buf_draft_dists_    = ctx_.alloc_shared(16ull * sizeof(DraftDist));
    }

    // Finalize embed_tokens loading now that mtp_loaded_ / dflash_loaded_ are known:
    // - When DFlash 2 GPU codebooks are available (default): load zero-copy MAP_SHARED embed_store_
    //   so draft + bounded-V_eff lm_head + GPU CandidateSelector + embed + 64L target verify all
    //   execute inside one command buffer with zero CPU round-trip.
    // - Otherwise: zero-Metal-wiring CpuMmapQ4Weight.
    const bool want_df_1cb = dflash_loaded_ && dflash_->has_gpu_codebooks();
    if (!embed_tokens_.w.valid()) {
        if (!mtp_loaded_ && !want_df_1cb && cpu_embed_.open(model_dir, model_pfx + "embed_tokens")) {
            use_cpu_embed_ = true;
            if (dflash_loaded_) {
                df_mask_embed_.resize(static_cast<size_t>(hidden_size_));
                int mask_id = dflash_->config().mask_token_id;
                cpu_embed_.gather_f32(&mask_id, 1, df_mask_embed_.data());
            }
        } else {
            embed_store_.load_dir_only(ctx_.device(), model_dir, {model_pfx + "embed_tokens."}, /*prefetch_now=*/false, /*allow_unaligned_q4=*/true);
            embed_tokens_ = load_q4(embed_store_, model_pfx + "embed_tokens");
        }
    }
    df_use_1cb_ = dflash_loaded_ && dflash_->has_gpu_codebooks() && !use_cpu_embed_;

    // Native Metal Qwen3-VL Vision Tower (lazy init: 0 B vision RAM & 0 ms vision.metal compile until first image!)
    vision_ = QwenVisionTower::create_lazy(ctx_, model_dir);

    // Persistent scratch arena — pack 13 mutually-disjoint private buffers (~225.75 MiB) into ONE
    // tracked MTLHeapTypePlacement (~83.25 MiB -> saves ~142.5 MiB private GPU RAM with 0 ms overhead!).
    size_t val_dim = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_;
    size_t q_full_dim = static_cast<size_t>(num_heads_) * head_dim_;
    size_t kv_full_dim = static_cast<size_t>(num_kv_heads_) * head_dim_;

    buf_token_ids_    = ctx_.alloc_shared(2 * C_attn * sizeof(int));
    buf_hidden_       = use_cpu_embed_
        ? ctx_.alloc_shared(C_attn * hidden_size_ * sizeof(float))
        : ctx_.alloc_private(C_attn * hidden_size_ * sizeof(float));
    if (ane_ && ane_->ready()) {
        buf_hidden_alt_ = use_cpu_embed_
            ? ctx_.alloc_shared(C_attn * hidden_size_ * sizeof(float))
            : ctx_.alloc_private(C_attn * hidden_size_ * sizeof(float));
    }
    // When GPU-only (no ANE-Share tiled_gateup), fused qmm_q4_g64_swiglu_f16x writes FP16 directly to buf_mlp_gate_
    // (17 MiB vs 34+34 MiB FP32) and never writes FP16 SwiGLU into buf_normed_, shrinking buf_normed_ to 10 MiB
    // so buf_normed_, buf_sk_part_, and buf_argmax_parts_ all fit inside scratch_heap_ at ZERO extra heap bytes!
    const bool has_ane_share_any = (ane_share_ && ane_share_->shared_count() > 0);
    const size_t sz_normed = has_ane_share_any
        ? std::max(C_attn * static_cast<size_t>(hidden_size_) * sizeof(float),
                   C_mlp  * static_cast<size_t>(intermediate_size_) * sizeof(uint16_t))
        : (C_attn * static_cast<size_t>(hidden_size_) * sizeof(float));
    buf_a_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_b_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_g_            = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));
    buf_beta_         = ctx_.alloc_private(C_attn * lin_num_v_heads_ * sizeof(float));

    const size_t sz_qkv        = C_attn * std::max<size_t>(lin_conv_dim_, 2 * q_full_dim) * sizeof(float);
    const size_t sz_qkv_conv   = C_attn * lin_conv_dim_ * sizeof(float);
    const size_t sz_z          = C_attn * std::max(val_dim, q_full_dim) * sizeof(float);
    const size_t sz_q          = C_attn * std::max<size_t>(lin_num_k_heads_ * lin_head_k_dim_, q_full_dim) * sizeof(float);
    const size_t sz_k          = C_attn * std::max<size_t>(lin_num_k_heads_ * lin_head_k_dim_, kv_full_dim) * sizeof(float);
    const size_t sz_v          = C_attn * kv_full_dim * sizeof(float);
    const size_t sz_attn_out   = C_attn * std::max(val_dim, q_full_dim) * sizeof(float);
    const size_t sz_gdn_normed = C_attn * val_dim * sizeof(float);
    const size_t sz_mlp_gate   = has_ane_share_any
        ? (C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(float))
        : std::max<size_t>(C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(uint16_t),
                           static_cast<size_t>(24u) * static_cast<size_t>(intermediate_size_) * sizeof(float));
    const size_t sz_mlp_up     = has_ane_share_any
        ? (C_mlp * static_cast<size_t>(intermediate_size_) * sizeof(float))
        : (static_cast<size_t>(24u) * static_cast<size_t>(intermediate_size_) * sizeof(float));
    max_split_slots_ = std::max<size_t>(
        16ull * static_cast<size_t>(num_heads_) * 128ull,
        dflash_loaded_ ? (static_cast<size_t>(dflash_->config().block_size) * static_cast<size_t>(dflash_->config().num_heads) * 128ull) : 0ull
    );
    const size_t split_o_half_bytes = max_split_slots_ * static_cast<size_t>(head_dim_) * sizeof(uint16_t);
    const size_t hier_o_f32_bytes   = C_attn * static_cast<size_t>(num_heads_) * head_dim_ * sizeof(float);
    const size_t sz_split_o    = std::max(split_o_half_bytes, hier_o_f32_bytes);
    const size_t sz_mtp_emb    = mtp_loaded_ ? (C_attn * hidden_size_ * sizeof(float)) : 0u;
    const size_t sz_mtp_concat = mtp_loaded_ ? (C_attn * 2 * hidden_size_ * sizeof(float)) : 0u;
    const size_t sz_sk_part    = 8ull * 16ull * hidden_size_ * sizeof(float);
    draft_row_map_cap_ = std::max<uint32_t>(static_cast<uint32_t>(vocab_size_), 1024u);
    const size_t max_am_parts  = std::max<size_t>(128u, ceil_div(static_cast<uint32_t>(vocab_size_), 32u));
    const size_t min_draft_parts = mtp_loaded_ ? ceil_div(draft_row_map_cap_, 8u) : 0u;
    const size_t m1_am_parts   = ceil_div(static_cast<uint32_t>(vocab_size_), 8u);
    const size_t sz_argmax_parts = std::max({static_cast<size_t>(16u) * max_am_parts, min_draft_parts, m1_am_parts}) * 8u;

    const MTLResourceOptions heap_buf_opts = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked;
    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    auto align_up = [](size_t v, size_t a) -> size_t {
        return (a > 1u) ? ((v + a - 1u) & ~(a - 1u)) : v;
    };
    auto sa = [&](size_t len) -> MTLSizeAndAlign {
        return (len > 0u) ? [dev heapBufferSizeAndAlignWithLength:len options:heap_buf_opts]
                          : MTLSizeAndAlign{0u, 1u};
    };

    MTLSizeAndAlign sa_qkv        = sa(sz_qkv);
    MTLSizeAndAlign sa_qkv_conv   = sa(sz_qkv_conv);
    MTLSizeAndAlign sa_z          = sa(sz_z);
    MTLSizeAndAlign sa_q          = sa(sz_q);
    MTLSizeAndAlign sa_k          = sa(sz_k);
    MTLSizeAndAlign sa_v          = sa(sz_v);
    MTLSizeAndAlign sa_attn_out   = sa(sz_attn_out);
    MTLSizeAndAlign sa_gdn_normed = sa(sz_gdn_normed);
    MTLSizeAndAlign sa_split_o    = sa(sz_split_o);
    MTLSizeAndAlign sa_mlp_gate   = sa(sz_mlp_gate);
    MTLSizeAndAlign sa_mlp_up     = sa(sz_mlp_up);
    MTLSizeAndAlign sa_normed     = sa(sz_normed);
    MTLSizeAndAlign sa_sk_part    = sa(sz_sk_part);
    MTLSizeAndAlign sa_am_parts   = sa(sz_argmax_parts);
    MTLSizeAndAlign sa_mtp_emb    = sa(sz_mtp_emb);
    MTLSizeAndAlign sa_mtp_concat = sa(sz_mtp_concat);

    // Phase A/B (Attn & GDN):
    //   Slot 0: buf_qkv_ (dead after conv1d/q_prep barrier!), aliased AFTER barrier by buf_attn_out_ + (buf_gdn_normed_ | buf_split_o_).
    //   Slot 1..2: buf_z_, buf_k_, buf_v_ (written directly from buf_normed_ -> strictly below off_normed!).
    //   Slot 3: buf_qkv_conv_ + buf_q_ (strictly dead whenever buf_normed_ is live!).
    const size_t off_qkv        = 0u;
    const size_t off_attn_out   = 0u;
    const size_t off_gdn_normed = align_up(off_attn_out + sa_attn_out.size, sa_gdn_normed.align);
    const size_t off_split_o    = align_up(off_attn_out + sa_attn_out.size, sa_split_o.align);
    const size_t slot0_end      = std::max(off_qkv + sa_qkv.size,
                                           std::max(off_gdn_normed + sa_gdn_normed.size,
                                                    off_split_o + sa_split_o.size));
    const size_t off_z          = align_up(slot0_end, sa_z.align);
    const size_t off_k          = align_up(off_z + sa_z.size, sa_k.align);
    const size_t off_v          = align_up(off_k + sa_k.size, sa_v.align);
    const size_t kv_proj_end    = off_v + sa_v.size;
    const size_t off_qkv_conv   = align_up(kv_proj_end, sa_qkv_conv.align);
    const size_t off_q          = align_up(off_qkv_conv + sa_qkv_conv.size, sa_q.align);
    const size_t attn_gdn_end   = off_q + sa_q.size;

    // Phase C (MLP): buf_mlp_gate_ and buf_mlp_up_ (also partY for tiled32_sk!) strictly disjoint from each other
    const size_t off_mlp_gate   = 0u;
    const size_t off_mlp_up     = align_up(off_mlp_gate + sa_mlp_gate.size, sa_mlp_up.align);
    const size_t mlp_end        = off_mlp_up + sa_mlp_up.size;

    // Phase D (MTP pre-FC): buf_mtp_emb_ and buf_mtp_concat_ strictly disjoint from each other
    const size_t off_mtp_emb    = 0u;
    const size_t off_mtp_concat = mtp_loaded_ ? align_up(off_mtp_emb + sa_mtp_emb.size, sa_mtp_concat.align) : 0u;
    const size_t mtp_end        = mtp_loaded_ ? (off_mtp_concat + sa_mtp_concat.size) : 0u;

    // buf_sk_part_: strictly disjoint from buf_z_/buf_k_/buf_v_ (kv_proj_end), buf_mlp_gate_, AND buf_mtp_concat_ (mtp_end)!
    // buf_normed_: strictly above kv_proj_end, mlp_end, sk_part_end, and argmax_parts!
    const size_t off_sk_part    = align_up(std::max({kv_proj_end, off_mlp_gate + sa_mlp_gate.size, mtp_end}), sa_sk_part.align);
    const size_t sk_part_end    = off_sk_part + sa_sk_part.size;
    const size_t off_am_parts   = 0u; // Phase 3 lm_head only -> strictly disjoint from buf_normed_!
    const size_t off_normed     = align_up(std::max({kv_proj_end, mlp_end, sk_part_end, off_am_parts + sa_am_parts.size}), sa_normed.align);
    const size_t normed_end     = off_normed + sa_normed.size;

    const size_t heap_bytes = align_up(std::max({attn_gdn_end, mlp_end, normed_end, mtp_end}), 16384u);
    MTLHeapDescriptor* hdesc = [[MTLHeapDescriptor alloc] init];
    hdesc.type = MTLHeapTypePlacement;
    hdesc.storageMode = MTLStorageModePrivate;
    hdesc.hazardTrackingMode = MTLHazardTrackingModeTracked;
    hdesc.size = heap_bytes;
    id<MTLHeap> sheap = [dev newHeapWithDescriptor:hdesc];
    scratch_heap_ = sheap;

    auto alloc_in_heap = [&](size_t len, size_t off) -> id {
        if (sheap) {
            id<MTLBuffer> b = [sheap newBufferWithLength:len options:heap_buf_opts offset:off];
            if (b) return b;
        }
        return ctx_.alloc_private(len);
    };

    buf_qkv_          = alloc_in_heap(sz_qkv,          off_qkv);
    buf_qkv_conv_     = alloc_in_heap(sz_qkv_conv,     off_qkv_conv);
    buf_z_            = alloc_in_heap(sz_z,            off_z);
    buf_q_            = alloc_in_heap(sz_q,            off_q);
    buf_k_            = alloc_in_heap(sz_k,            off_k);
    buf_v_            = alloc_in_heap(sz_v,            off_v);
    buf_attn_out_     = alloc_in_heap(sz_attn_out,     off_attn_out);
    buf_gdn_normed_   = alloc_in_heap(sz_gdn_normed,   off_gdn_normed);
    buf_split_o_      = alloc_in_heap(sz_split_o,      off_split_o);
    buf_mlp_gate_     = alloc_in_heap(sz_mlp_gate,     off_mlp_gate);
    buf_mlp_up_       = alloc_in_heap(sz_mlp_up,       off_mlp_up);
    buf_normed_       = alloc_in_heap(sz_normed,       off_normed);
    buf_sk_part_      = alloc_in_heap(sz_sk_part,      off_sk_part);
    buf_argmax_parts_ = alloc_in_heap(sz_argmax_parts, off_am_parts);
    if (mtp_loaded_) {
        buf_mtp_emb_    = alloc_in_heap(sz_mtp_emb,    off_mtp_emb);
        buf_mtp_concat_ = alloc_in_heap(sz_mtp_concat, off_mtp_concat);
    }
    buf_split_m_      = ctx_.alloc_private(max_split_slots_ * sizeof(float));
    buf_sk_part_sq_   = ctx_.alloc_private(16ull * std::max<size_t>(64u, ceil_div(static_cast<uint32_t>(hidden_size_), 128u)) * sizeof(float));
    buf_dummy_        = ctx_.alloc_private(256ull);
    buf_tree_params_        = ctx_.alloc_shared(sizeof(TreeParams));
    buf_gdn_tree_wy_params_ = ctx_.alloc_shared(sizeof(GdnTreeWyParams));
    buf_dag_masks_          = ctx_.alloc_shared(192ull * 8ull * sizeof(uint32_t));
    seen_tok_mask_.assign(static_cast<size_t>(vocab_size_), 0u);
    if (dflash_loaded_) {
        buf_seen_tok_mask_ = ctx_.alloc_shared(static_cast<size_t>(vocab_size_));
        std::memset([(id<MTLBuffer>)buf_seen_tok_mask_ contents], 0, static_cast<size_t>(vocab_size_));
    }
    if (sparse_kv_budget_ > 0) {
        buf_quest_scores_ = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * 7ull * QUEST_SCORE_STRIDE * sizeof(float));
        buf_quest_pages_  = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * QUEST_MAX_ACTIVE_PAGES * sizeof(uint32_t));
        buf_quest_counts_ = ctx_.alloc_private(static_cast<size_t>(num_kv_heads_) * sizeof(uint32_t));
    }
    if (is_moe_) {
        ctx_.load_shader_file("moe", shader_dir + "/moe.metal");
        pso_moe_router_gemv_f16_    = ctx_.pipeline("moe", "moe_router_gemv_f16");
        pso_moe_router_gemm_f16_    = ctx_.pipeline("moe", "moe_router_gemm_f16");
        pso_moe_router_topk_f16_    = ctx_.pipeline("moe", "moe_router_topk_only_f16");
        pso_moe_qmv_swiglu_f16_     = ctx_.pipeline("moe", "moe_qmv_q4_g64_swiglu_f16");
        pso_moe_qmv_down_acc_f16_   = ctx_.pipeline("moe", "moe_qmv_q4_g64_down_acc_f16");
        pso_moe_group_tokens_       = ctx_.pipeline("moe", "moe_group_tokens_gpu");
        pso_moe_grouped_swiglu_f16_ = ctx_.pipeline("moe", "moe_grouped_q4_swiglu_f16");
        pso_moe_grouped_down_f16_   = ctx_.pipeline("moe", "moe_grouped_q4_down_f16");
        pso_moe_scatter_add_f16_    = ctx_.pipeline("moe", "moe_scatter_add_sorted_f16");

        const size_t mk_cap = C_attn * static_cast<size_t>(moe_top_k_);
        const size_t i_exp  = static_cast<size_t>(std::max(64, moe_intermediate_size_));
        const size_t i_sh   = static_cast<size_t>(std::max(64, shared_expert_intermediate_size_));
        const size_t e_cnt  = static_cast<size_t>(std::max(1, moe_num_experts_));
        buf_moe_router_logits_  = ctx_.alloc_private(C_attn * e_cnt * sizeof(float));
        buf_moe_topk_idx_       = ctx_.alloc_shared(mk_cap * sizeof(uint32_t));
        buf_moe_topk_w_         = ctx_.alloc_private(mk_cap * sizeof(float));
        buf_moe_sh_gate_        = ctx_.alloc_private(C_attn * sizeof(float));
        buf_moe_sh_inter_       = ctx_.alloc_private(C_attn * i_sh * sizeof(uint16_t));
        buf_moe_sh_out_         = ctx_.alloc_private(C_attn * static_cast<size_t>(hidden_size_) * sizeof(float));
        buf_moe_inter_          = ctx_.alloc_private(mk_cap * i_exp * sizeof(uint16_t));
        buf_moe_out_sorted_     = ctx_.alloc_private(mk_cap * static_cast<size_t>(hidden_size_) * sizeof(uint16_t));
        buf_moe_exp_offsets_    = ctx_.alloc_private((e_cnt + 1u) * sizeof(uint32_t));
        buf_moe_sorted_tok_     = ctx_.alloc_private(mk_cap * sizeof(uint32_t));
        buf_moe_sorted_w_       = ctx_.alloc_private(mk_cap * sizeof(float));
        buf_moe_inv_perm_       = ctx_.alloc_private(mk_cap * sizeof(uint32_t));
        const size_t max_tiles  = e_cnt + (mk_cap / 32u) + 16u;
        buf_moe_tile_meta_      = ctx_.alloc_private(max_tiles * 2u * sizeof(uint32_t));
        buf_moe_indirect_args_  = ctx_.alloc_private(64u);
        buf_moe_identity_slots_ = ctx_.alloc_shared(e_cnt * sizeof(uint32_t));
        uint32_t* id_ptr = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_moe_identity_slots_ contents]);
        for (size_t e = 0; e < e_cnt; ++e) id_ptr[e] = static_cast<uint32_t>(e);
        if (moe_pager_) {
            buf_moe_slot_idx_    = ctx_.alloc_shared(mk_cap * sizeof(uint32_t));
            buf_moe_exp_to_slot_ = ctx_.alloc_shared(e_cnt * sizeof(uint32_t));
        }
        kv_bytes += mk_cap * (i_exp * 2u + static_cast<size_t>(hidden_size_) * 2u + 16u) +
                    C_attn * (i_sh * 2u + static_cast<size_t>(hidden_size_) * 4u + 4u);
    }
    buf_logits_       = ctx_.alloc_shared(static_cast<size_t>(vocab_size_) * sizeof(float));
    buf_argmax_out_   = ctx_.alloc_shared(16ull * sizeof(uint32_t));
    if (mtp_loaded_ || dflash_loaded_) {
        buf_draft_row_map_ = ctx_.alloc_shared(static_cast<size_t>(draft_row_map_cap_) * sizeof(uint32_t));
    }
    // Build BitScreen 1-bit sign(W) x 3-bitplane(X) pre-filter for MTP draft lm_head (general hidden_size via FC_BS_D).
    // Require vocab_size_ >= 4096 so R = bs_vocab_ >> 11 >= 2 (avoiding R == 1 -INF top2 slot).
    bool want_bs = mtp_loaded_ && (vocab_size_ >= 4096) &&
                   (hidden_size_ > 0 && (hidden_size_ % 64) == 0 && hidden_size_ <= 8192);
    if (want_bs) {
        const std::vector<std::pair<uint32_t, uint32_t>> bs_fc = {{10u, static_cast<uint32_t>(hidden_size_)}};
        const std::string bs_sfx = "_d" + std::to_string(hidden_size_);
        pso_lmh_build_bitscreen_ = ctx_.pipeline_u32_constants("common", "lmh_build_bitscreen", "lmh_build_bitscreen" + bs_sfx, bs_fc);
        pso_bs_quant_x_          = ctx_.pipeline_u32_constants("common", "bitscreen_quant_x",   "bitscreen_quant_x" + bs_sfx,   bs_fc);
        pso_bs_score_b1_         = ctx_.pipeline_u32_constants("common", "bitscreen_score_unified", "", {{10u, static_cast<uint32_t>(hidden_size_)}, {6u, 1u}});
        pso_bs_score_b2_         = ctx_.pipeline_u32_constants("common", "bitscreen_score_unified", "", {{10u, static_cast<uint32_t>(hidden_size_)}, {6u, 2u}});
        pso_bs_score_b3_         = ctx_.pipeline_u32_constants("common", "bitscreen_score_unified", "", {{10u, static_cast<uint32_t>(hidden_size_)}, {6u, 3u}});
        pso_bs_select_cands_     = ctx_.pipeline("common", "bitscreen_select_cands");
        pso_bs_rescore_q4_       = ctx_.pipeline("common", "bitscreen_rescore_q4");

        const uint32_t max_v = static_cast<uint32_t>(vocab_size_);
        const uint32_t min_v = std::min<uint32_t>(32768u, max_v);
        // Target ~64 MiB 1-bit sign(W) BitScreen table: covers 98K vocab at H=5120 and full 248K multilingual vocab at H<=2560!
        const uint32_t bs_kw_est = static_cast<uint32_t>(hidden_size_) / 32u;
        const uint32_t bs_target = std::max<uint32_t>(98304u, static_cast<uint32_t>((64ull << 20) / (static_cast<size_t>(bs_kw_est) * 4ull)));
        bs_vocab_ = std::clamp(bs_target, min_v, max_v);
        bs_vocab_ = (bs_vocab_ / 2048u) * 2048u; // exact multiple of 2,048 strided buckets
        const size_t bs_kw = static_cast<size_t>(hidden_size_) / 32ull;
        buf_bs_w_        = ctx_.alloc_private(static_cast<size_t>(bs_vocab_) * bs_kw * sizeof(uint32_t));
        buf_bs_meta_     = ctx_.alloc_private(static_cast<size_t>(bs_vocab_) * 2ull * sizeof(float));
        buf_bs_xbp_      = ctx_.alloc_private(8ull * 3ull * bs_kw * sizeof(uint32_t));
        buf_bs_xpc_      = ctx_.alloc_private(8ull * sizeof(float));
        buf_bs_top2_     = ctx_.alloc_private(8ull * 4096ull * 8ull); // ArgmaxOut [8, 4096]
        buf_bs_cands_    = ctx_.alloc_private(8ull * 256ull * sizeof(uint32_t));
        buf_bs_cand_cnt_ = ctx_.alloc_private(8ull * sizeof(uint32_t));
        buf_bs_extra_    = ctx_.alloc_shared(128ull * sizeof(uint32_t));
        kv_bytes += static_cast<size_t>(bs_vocab_) * (bs_kw * 4ull + 8ull);

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_lmh_build_bitscreen_];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_bs_w_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_bs_meta_ offset:0 atIndex:4];
            [enc setBytes:&bs_vocab_ length:sizeof(bs_vocab_) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(bs_vocab_, 4u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal BitScreen build error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        bs_enabled_ = true;
    }
    if (cfg.contains("eos_token_id")) {
        const auto& e = cfg["eos_token_id"];
        if (e.is_array()) {
            for (const auto& x : e.as_array()) info_.eos_token_ids.push_back(static_cast<int>(x.as_int()));
        } else if (e.is_int()) {
            info_.eos_token_ids.push_back(static_cast<int>(e.as_int()));
        }
    } else if (tc.contains("eos_token_id")) {
        const auto& e = tc["eos_token_id"];
        if (e.is_array()) {
            for (const auto& x : e.as_array()) info_.eos_token_ids.push_back(static_cast<int>(x.as_int()));
        } else if (e.is_int()) {
            info_.eos_token_ids.push_back(static_cast<int>(e.as_int()));
        }
    }
    if (info_.eos_token_ids.empty()) info_.eos_token_ids = {248046, 248044};

    // Dynamically discover special/added token IDs from config.json + tokenizer_config.json (model-agnostic!)
    auto add_special_id = [&](int64_t tid) {
        if (tid >= 0 && tid < vocab_size_) {
            special_tok_ids_.push_back(static_cast<uint32_t>(tid));
        }
    };
    for (int eid : info_.eos_token_ids) add_special_id(eid);
    add_special_id(image_token_id_);
    for (const char* k : {"bos_token_id", "pad_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"}) {
        if (cfg.contains(k) && cfg[k].is_int()) add_special_id(cfg[k].as_int());
        if (tc.contains(k) && tc[k].is_int()) add_special_id(tc[k].as_int());
    }
    std::string tok_cfg_path = resolve_model_file(model_dir, "tokenizer_config.json");
    if (!tok_cfg_path.empty() && std::filesystem::is_regular_file(tok_cfg_path)) {
        try {
            Json tcfg = parse_json(read_file_to_string(tok_cfg_path));
            if (tcfg.contains("added_tokens_decoder") && tcfg["added_tokens_decoder"].is_object()) {
                for (const auto& kv : tcfg["added_tokens_decoder"].as_object()) {
                    char* endp = nullptr;
                    long long val = std::strtoll(kv.first.c_str(), &endp, 10);
                    if (endp && *endp == '\0') add_special_id(static_cast<int64_t>(val));
                }
            }
        } catch (...) {
            // Non-fatal: fall back to config-derived IDs
        }
    }
    std::sort(special_tok_ids_.begin(), special_tok_ids_.end());
    special_tok_ids_.erase(std::unique(special_tok_ids_.begin(), special_tok_ids_.end()), special_tok_ids_.end());
    const uint32_t tail_floor = (vocab_size_ > 4096) ? static_cast<uint32_t>(vocab_size_ - 4096) : FAST_DRAFT_VOCAB;
    bool has_tail_special = false;
    for (uint32_t sid : special_tok_ids_) {
        if (sid >= tail_floor) { has_tail_special = true; break; }
    }
    if (!has_tail_special && vocab_size_ >= 248077) {
        for (uint32_t sid = 248044u; sid < 248077u; ++sid) special_tok_ids_.push_back(sid);
    }
    special_tok_lo_ = static_cast<uint32_t>(vocab_size_);
    for (uint32_t sid : special_tok_ids_) {
        if (sid >= tail_floor) {
            special_tok_lo_ = sid;
            break;
        }
    }

    if (mtp_loaded_ || dflash_loaded_) {
        init_draft_row_map();
    }

    info_.arch = "qwen38";
    info_.model_dir = model_dir;
    info_.quant_desc = metal4_nax_active_ ? "Q4_AFFINE_G64 (Metal4-NAX) + GDN-BF16"
                                          : "Q4_AFFINE_G64 (MMA) + GDN-BF16";
    if (is_moe_) {
        info_.quant_desc += " + MoE(" + std::to_string(moe_num_experts_) + "x" + std::to_string(moe_top_k_);
        if (moe_pager_) {
            char pbuf[48];
            std::snprintf(pbuf, sizeof(pbuf), ", SSD-%.1fGB",
                          static_cast<double>(moe_pager_->arena_bytes()) / (1024.0 * 1024.0 * 1024.0));
            info_.quant_desc += pbuf;
        }
        info_.quant_desc += ")";
    }
    if (kv_bits_ < 16) {
        info_.quant_desc += " + KV" + std::to_string(kv_bits_);
    }
    if (sparse_kv_budget_ > 0) {
        info_.quant_desc += " + Quest(" + std::to_string(sparse_kv_budget_) + ")";
    }
    // Join async 4-deep ANE warmup BEFORE finalizing info_.quant_desc so warmup failures
    // cleanly degrade to GPU-only instead of aborting model startup!
    if (ane_ && ane_->ready()) {
        try {
            ane_->wait_warmup();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ane] Async ANE warmup failed (%s); falling back to GPU prefill\n", e.what());
            ane_.reset();
        }
    }
    if (ane_ && ane_->ready()) {
        info_.quant_desc += " + ANE(" + ane_->tag() + ")";
        if (ane_share_ && ane_share_->shared_count() > 0) {
            info_.quant_desc += " + ANE-Share(" + std::to_string(ane_share_->shared_count()) + "/" + std::to_string(num_layers_) + ")";
        }
    } else if (ane_share_ && ane_share_->shared_count() > 0) {
        info_.quant_desc += " + ANE-Share-GPU(" + std::to_string(ane_share_->shared_count()) + "/" + std::to_string(num_layers_) + ")";
    }
    if (vision_ && vision_->ready()) {
        info_.quant_desc += " + Vision";
    }
    if (mtp_loaded_) {
        info_.quant_desc += " + MTP depth " + std::to_string(mtp_depth_) + (pld_enabled_ ? " + PLD" : "");
    }
    if (dflash_loaded_) {
        const DFlashConfig& dcfg = dflash_->config();
        char fp_buf[24];
        std::snprintf(fp_buf, sizeof(fp_buf), "%016llx",
                      static_cast<unsigned long long>(dflash_->fingerprint()));
        info_.quant_desc += " + DFlash2(b" + std::to_string(dcfg.block_size) + ", " +
                            std::to_string(dcfg.num_layers) + "L, " + fp_buf + ")";
    }
    info_.vocab_size = vocab_size_;
    info_.hidden_size = hidden_size_;
    info_.num_layers = num_layers_;
    info_.num_visits = num_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.mapped_weight_bytes = store_.total_mapped_bytes() + mtp_store_.total_mapped_bytes() + embed_store_.total_mapped_bytes()
                              + (dflash_loaded_ ? dflash_->gpu_weight_bytes() : 0ull)
                              + (moe_pager_ ? moe_pager_->arena_bytes() : 0ull);
    info_.kv_cache_bytes = kv_bytes;

    reset();

    collect_keep_warm_buffers();
    ctx_.flush_pso_cache();
    last_ane_warm_ = std::chrono::steady_clock::now();
    has_ane_warm_ = true;

    auto t1 = std::chrono::steady_clock::now();
    info_.load_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ctor_res_guard.committed = true;
}

Qwen38Model::~Qwen38Model() {
    wait_pending_save();
    // Drain all in-flight async GPU work (keep_warm pings, async RamSnapshot blits) BEFORE unmapping NoCopy buffers!
    @autoreleasepool {
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx_.queue();
        if (q) {
            id<MTLCommandBuffer> drain_cb = [q commandBuffer];
            if (drain_cb) {
                [drain_cb commit];
                [drain_cb waitUntilCompleted];
            }
        }
    }
    for (auto& s : ram_snapshots_) {
        s.save_cb = nil;
        kv_pool_.release_pages(s.page_slots);
    }
    moe_pager_.reset();
    // Release ALL Metal buffer references (including keep_warm_bufs_ retaining ANE-Share hwx_bufs
    // and tensor views retaining SafetensorsStore/DFlash NoCopy mmaps) BEFORE backing unmaps!
    @autoreleasepool {
        if (ctx_.supports_residency_set()) {
            std::vector<id> to_remove;
            to_remove.reserve(keep_warm_bufs_.size() + resident_slab_bufs_.size() + 16u);
            to_remove.insert(to_remove.end(), keep_warm_bufs_.begin(), keep_warm_bufs_.end());
            to_remove.insert(to_remove.end(), resident_slab_bufs_.begin(), resident_slab_bufs_.end());
            if (scratch_heap_ != nil) to_remove.push_back(scratch_heap_);
            ctx_.remove_resident_allocations(to_remove, /*commit_now=*/true);
        }
        resident_slab_bufs_.clear();
        ram_snapshots_.clear();
        kv_pool_.release_pages(active_kv_pages_);
        keep_warm_bufs_.clear();
        layers_.clear();
        states_.clear();
        mtp_ = MtpWeights{};
        embed_tokens_ = Q4Weight{};
        final_norm_ = TensorView{};
        lm_head_ = Q4Weight{};
        buf_gdn_wy_scratch_ = nil;
        buf_wide_wy_k_ = nil;
        buf_wide_wy_u_ = nil;
        buf_wide_wy_gamma_ = nil;
        buf_wide_wy_scratch_ = nil;
        buf_gdn_cancel_bak_ = nil;
        buf_rec_wy_k_[0] = buf_rec_wy_k_[1] = nil;
        buf_rec_wy_u_[0] = buf_rec_wy_u_[1] = nil;
        buf_rec_wy_gamma_[0] = buf_rec_wy_gamma_[1] = nil;
        ane_share_.reset();
        dflash_.reset();
        ane_.reset();
        vision_.reset();
    }
}

void Qwen38Model::wait_pending_save() {
    if (save_thread_.joinable()) save_thread_.join();
    save_in_flight_.store(false, std::memory_order_release);
}

bool Qwen38Model::alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages) {
    if (slab_idx >= RadixKvPool::MAX_SLABS || num_pages == 0u) return false;
    const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const size_t slab_kv_sz = (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
    const size_t slab_sb_sz = (kv_bits_ < 16)
        ? (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0ull;

    int cur_layer = -1;
    try {
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) continue;
            cur_layer = i;
            LayerState& st = states_[i];
            st.k_slabs[slab_idx] = ctx_.alloc_private(slab_kv_sz);
            st.v_slabs[slab_idx] = ctx_.alloc_private(slab_kv_sz);
            st.slab_table.k_slab[slab_idx] = [(id<MTLBuffer>)st.k_slabs[slab_idx] gpuAddress];
            st.slab_table.v_slab[slab_idx] = [(id<MTLBuffer>)st.v_slabs[slab_idx] gpuAddress];
            if (slab_sb_sz > 0) {
                st.ks_slabs[slab_idx] = ctx_.alloc_private(slab_sb_sz);
                st.vs_slabs[slab_idx] = ctx_.alloc_private(slab_sb_sz);
                st.slab_table.ks_slab[slab_idx] = [(id<MTLBuffer>)st.ks_slabs[slab_idx] gpuAddress];
                st.slab_table.vs_slab[slab_idx] = [(id<MTLBuffer>)st.vs_slabs[slab_idx] gpuAddress];
            } else {
                st.ks_slabs[slab_idx] = nil;
                st.vs_slabs[slab_idx] = nil;
                st.slab_table.ks_slab[slab_idx] = 0ull;
                st.slab_table.vs_slab[slab_idx] = 0ull;
            }
            std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
        }
        if (ctx_.supports_residency_set()) {
            std::vector<id> slab_allocs;
            slab_allocs.reserve(static_cast<size_t>(num_layers_));
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[i].is_linear) continue;
                const LayerState& st = states_[i];
                if (st.k_slabs[slab_idx] != nil)  slab_allocs.push_back(st.k_slabs[slab_idx]);
                if (st.v_slabs[slab_idx] != nil)  slab_allocs.push_back(st.v_slabs[slab_idx]);
                if (st.ks_slabs[slab_idx] != nil) slab_allocs.push_back(st.ks_slabs[slab_idx]);
                if (st.vs_slabs[slab_idx] != nil) slab_allocs.push_back(st.vs_slabs[slab_idx]);
            }
            ctx_.add_resident_allocations(slab_allocs, /*commit_now=*/true);
            resident_slab_bufs_.insert(resident_slab_bufs_.end(), slab_allocs.begin(), slab_allocs.end());
        }
        return true;
    } catch (...) {
        // Roll back partial slab allocations on OOM so ensure_writable_range can evict snapshots cleanly.
        for (int j = 0; j <= cur_layer; ++j) {
            if (layers_[j].is_linear) continue;
            LayerState& st = states_[j];
            st.k_slabs[slab_idx] = nil;
            st.v_slabs[slab_idx] = nil;
            st.ks_slabs[slab_idx] = nil;
            st.vs_slabs[slab_idx] = nil;
            st.slab_table.k_slab[slab_idx] = 0ull;
            st.slab_table.v_slab[slab_idx] = 0ull;
            st.slab_table.ks_slab[slab_idx] = 0ull;
            st.slab_table.vs_slab[slab_idx] = 0ull;
            if (st.buf_slab_table != nil) {
                std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
            }
        }
        return false;
    }
}

void Qwen38Model::trim_empty_kv_slabs(uint32_t min_keep_slabs) {
    const uint32_t old_slabs = kv_pool_.num_slabs();
    const uint32_t new_slabs = kv_pool_.trim_trailing_empty_slabs(min_keep_slabs);
    if (new_slabs >= old_slabs) return;
    std::vector<id> dead_allocs;
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) continue;
        LayerState& st = states_[i];
        for (uint32_t s = new_slabs; s < old_slabs; ++s) {
            if (st.k_slabs[s] != nil)  dead_allocs.push_back(st.k_slabs[s]);
            if (st.v_slabs[s] != nil)  dead_allocs.push_back(st.v_slabs[s]);
            if (st.ks_slabs[s] != nil) dead_allocs.push_back(st.ks_slabs[s]);
            if (st.vs_slabs[s] != nil) dead_allocs.push_back(st.vs_slabs[s]);
            st.k_slabs[s] = nil;
            st.v_slabs[s] = nil;
            st.ks_slabs[s] = nil;
            st.vs_slabs[s] = nil;
            st.slab_table.k_slab[s] = 0ull;
            st.slab_table.v_slab[s] = 0ull;
            st.slab_table.ks_slab[s] = 0ull;
            st.slab_table.vs_slab[s] = 0ull;
        }
        std::memcpy([(id<MTLBuffer>)st.buf_slab_table contents], &st.slab_table, sizeof(KvSlabTableHost));
    }
    if (ctx_.supports_residency_set() && !dead_allocs.empty()) {
        ctx_.remove_resident_allocations(dead_allocs, /*commit_now=*/true);
        std::unordered_set<const void*> dead_ptrs;
        dead_ptrs.reserve(dead_allocs.size());
        for (id b : dead_allocs) dead_ptrs.insert((__bridge const void*)b);
        resident_slab_bufs_.erase(
            std::remove_if(resident_slab_bufs_.begin(), resident_slab_bufs_.end(),
                           [&](id b) { return dead_ptrs.count((__bridge const void*)b) != 0u; }),
            resident_slab_bufs_.end());
    }
}

void Qwen38Model::replace_resident_buffers(const std::vector<id>& old_bufs, const std::vector<id>& new_bufs) {
    std::vector<id> dead;
    dead.reserve(old_bufs.size());
    for (id b : old_bufs) {
        if (b != nil) dead.push_back(b);
    }
    if (!dead.empty()) {
        std::unordered_set<const void*> dead_ptrs;
        dead_ptrs.reserve(dead.size());
        for (id b : dead) dead_ptrs.insert((__bridge const void*)b);
        keep_warm_bufs_.erase(
            std::remove_if(keep_warm_bufs_.begin(), keep_warm_bufs_.end(),
                           [&](id b) { return dead_ptrs.count((__bridge const void*)b) != 0u; }),
            keep_warm_bufs_.end());
    }

    std::vector<id> added;
    added.reserve(new_bufs.size());
    if (!new_bufs.empty()) {
        std::unordered_set<const void*> existing;
        existing.reserve(keep_warm_bufs_.size() + new_bufs.size());
        for (id b : keep_warm_bufs_) existing.insert((__bridge const void*)b);
        for (id b : new_bufs) {
            if (b != nil && existing.insert((__bridge const void*)b).second) {
                keep_warm_bufs_.push_back(b);
                added.push_back(b);
            }
        }
    }

    if (ctx_.supports_residency_set()) {
        if (!dead.empty()) {
            ctx_.remove_resident_allocations(dead, /*commit_now=*/added.empty());
        }
        if (!added.empty()) {
            ctx_.add_resident_allocations(added, /*commit_now=*/true);
        }
    }
}

void Qwen38Model::sync_page_table_gpu(size_t dirty_from) {
    if (buf_kv_page_table_ == nil) return;
    const size_t n = active_kv_pages_.size();
    if (n == 0u) {
        synced_page_table_.clear();
        return;
    }
    uint32_t* pt = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_kv_page_table_ contents]);
    if (synced_page_table_.size() > n) {
        synced_page_table_.resize(n);
    }
    const size_t start = std::min(dirty_from, synced_page_table_.size());
    const size_t old_sz = synced_page_table_.size();
    if (old_sz < n) synced_page_table_.resize(n, RadixKvPool::INVALID_PAGE);
    for (size_t p = start; p < n; ++p) {
        const uint32_t pid = kv_pool_.packed_id(active_kv_pages_[p]);
        if (p >= old_sz || synced_page_table_[p] != pid) {
            pt[p] = pid;
            synced_page_table_[p] = pid;
        }
    }
}

void Qwen38Model::ensure_gdn_wy_scratch(uint32_t num_chunks) {
    if (num_chunks == 0u || (buf_gdn_wy_scratch_ != nil && gdn_wy_cap_chunks_ >= num_chunks)) return;
    const uint32_t cap = std::max<uint32_t>(num_chunks, ceil_div(static_cast<uint32_t>(c_attn_), 64u));
    auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
    const size_t Hv = static_cast<size_t>(lin_num_v_heads_);
    const size_t Dk = static_cast<size_t>(lin_head_k_dim_);
    const size_t Dv = static_cast<size_t>(lin_head_v_dim_);
    const size_t sz_W      = align256(static_cast<size_t>(cap) * Hv * 64ull * Dk * sizeof(float));
    const size_t sz_Utilde = align256(static_cast<size_t>(cap) * Hv * 64ull * Dv * sizeof(float));
    const size_t sz_M      = align256(static_cast<size_t>(cap) * Hv * 64ull * 64ull * sizeof(float));
    const size_t sz_decay  = align256(static_cast<size_t>(cap) * Hv * 132ull * sizeof(float));
    gdn_wy_off_W_      = 0u;
    gdn_wy_off_Utilde_ = gdn_wy_off_W_ + sz_W;
    gdn_wy_off_M_      = gdn_wy_off_Utilde_ + sz_Utilde;
    gdn_wy_off_decay_  = gdn_wy_off_M_ + sz_M;
    buf_gdn_wy_scratch_ = ctx_.alloc_private(gdn_wy_off_decay_ + sz_decay);
    gdn_wy_cap_chunks_  = cap;
}

void Qwen38Model::ensure_wide_wy_buffers() {
    if (buf_wide_wy_k_ != nil || num_lin_layers_ <= 0 || lin_head_k_dim_ > 128 || lin_head_v_dim_ != 128) return;
    auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
    const size_t Hk = static_cast<size_t>(lin_num_k_heads_);
    const size_t Hv = static_cast<size_t>(lin_num_v_heads_);
    const size_t Dk = static_cast<size_t>(lin_head_k_dim_);
    const size_t Dv = static_cast<size_t>(lin_head_v_dim_);
    const size_t nl = static_cast<size_t>(num_lin_layers_);
    wide_wy_k_stride_     = align256(64ull * Hk * Dk * sizeof(float));
    wide_wy_u_stride_     = align256(64ull * Hv * Dv * sizeof(float));
    wide_wy_gamma_stride_ = align256(64ull * Hv * 2ull * sizeof(float));
    buf_wide_wy_k_        = ctx_.alloc_private(nl * wide_wy_k_stride_);
    buf_wide_wy_u_        = ctx_.alloc_private(nl * wide_wy_u_stride_);
    buf_wide_wy_gamma_    = ctx_.alloc_private(nl * wide_wy_gamma_stride_);
    const size_t sz_W      = align256(Hv * 64ull * Dk * sizeof(float));
    const size_t sz_Utilde = align256(Hv * 64ull * Dv * sizeof(float));
    const size_t sz_M      = align256(Hv * 64ull * 64ull * sizeof(float));
    const size_t sz_dec    = align256(Hv * 64ull * sizeof(float));
    wide_wy_off_W_      = 0u;
    wide_wy_off_Utilde_ = wide_wy_off_W_ + sz_W;
    wide_wy_off_M_      = wide_wy_off_Utilde_ + sz_Utilde;
    wide_wy_off_dec_    = wide_wy_off_M_ + sz_M;
    buf_wide_wy_scratch_ = ctx_.alloc_private(wide_wy_off_dec_ + sz_dec);
}

bool Qwen38Model::evict_lru_ram_snapshot_for_kv() {
    auto has_exclusive_page = [&](const RamSnapshot& s) -> bool {
        for (uint32_t slot : s.page_slots) {
            if (slot < kv_pool_.total_pages() && kv_pool_.page(slot).refcnt == 1u) {
                return true;
            }
        }
        return false;
    };
    size_t victim = ram_snapshots_.size();
    bool victim_reclaimable = false;
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        const auto& s = ram_snapshots_[i];
        if (!s.kv_valid || s.page_slots.empty()) continue;
        const bool excl = has_exclusive_page(s);
        if (victim == ram_snapshots_.size() ||
            (excl != victim_reclaimable && excl) ||
            (excl == victim_reclaimable &&
             (s.pin_priority < ram_snapshots_[victim].pin_priority ||
              (s.pin_priority == ram_snapshots_[victim].pin_priority &&
               s.last_used_seq < ram_snapshots_[victim].last_used_seq)))) {
            victim = i;
            victim_reclaimable = excl;
        }
    }
    if (victim == ram_snapshots_.size()) return false;
    kv_pool_.release_pages(ram_snapshots_[victim].page_slots);
    ram_snapshots_[victim].kv_valid = false;
    return true;
}

void Qwen38Model::prepare_kv_write(int start_pos, int n_tokens, std::vector<RadixKvPool::CowCopyOp>& out_cow_ops) {
    out_cow_ops.clear();
    if (n_tokens <= 0) return;
    const int needed = start_pos + n_tokens;
    if (needed > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    ensure_kv_capacity(needed);

    // Prevent multi-session 100k OOM/slab overflow: evict oldest LRU RAM snapshots to reclaim
    // RadixKvPool pages before growing slabs beyond max_seq_len_.
    const uint32_t first_p = static_cast<uint32_t>(start_pos) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t last_p  = static_cast<uint32_t>(needed - 1) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t range_pages = (last_p >= first_p) ? (last_p - first_p + 1u) : 0u;
    const uint32_t cap_limit = static_cast<uint32_t>(max_seq_len_);
    while (kv_pool_.total_token_capacity() >= cap_limit && kv_pool_.free_pages() < range_pages) {
        if (!evict_lru_ram_snapshot_for_kv()) break;
    }

    auto try_ensure = [&](bool allow_over_cap) -> bool {
        out_cow_ops.clear();
        auto slab_cb = [this, allow_over_cap, cap_limit](uint32_t s_idx, uint32_t n_pages) -> bool {
            if (!allow_over_cap &&
                kv_pool_.total_token_capacity() >= cap_limit &&
                kv_pool_.total_token_capacity() + n_pages * RadixKvPool::PAGE_TOK > cap_limit) {
                return false;
            }
            return alloc_kv_slab(s_idx, n_pages);
        };
        return kv_pool_.ensure_writable_range(active_kv_pages_, start_pos, n_tokens, out_cow_ops, slab_cb);
    };

    bool ok = try_ensure(/*allow_over_cap=*/false);
    while (!ok && evict_lru_ram_snapshot_for_kv()) {
        ok = try_ensure(/*allow_over_cap=*/false);
    }
    if (!ok) {
        ok = try_ensure(/*allow_over_cap=*/true);
    }
    if (!ok) {
        throw std::runtime_error("Paged COW Radix KV pool exhausted (needed=" + std::to_string(needed) + ")");
    }
    sync_page_table_gpu(static_cast<size_t>(first_p));
}

void Qwen38Model::use_kv_slab_resources(id enc_id, int layer_idx, bool write) const {
    if (ctx_.supports_residency_set()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LayerState& st = states_[layer_idx];
    const MTLResourceUsage u = write ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
    const uint32_t ns = kv_pool_.num_slabs();
    __unsafe_unretained id<MTLResource> res[RadixKvPool::MAX_SLABS * 4u];
    NSUInteger n = 0;
    for (uint32_t s = 0; s < ns; ++s) {
        if (st.k_slabs[s] != nil)  res[n++] = (id<MTLBuffer>)st.k_slabs[s];
        if (st.v_slabs[s] != nil)  res[n++] = (id<MTLBuffer>)st.v_slabs[s];
        if (st.ks_slabs[s] != nil) res[n++] = (id<MTLBuffer>)st.ks_slabs[s];
        if (st.vs_slabs[s] != nil) res[n++] = (id<MTLBuffer>)st.vs_slabs[s];
    }
    if (n > 0) [enc useResources:res count:n usage:u];
}

void Qwen38Model::encode_cow_page_copies(id enc_id, const std::vector<RadixKvPool::CowCopyOp>& cow_ops) {
    if (cow_ops.empty()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    for (const auto& op : cow_ops) {
        if (op.valid_tokens == 0u) continue;
        KvCopyPageParams cp{
            op.src_packed_id, op.dst_packed_id,
            static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(head_dim_),
            op.valid_tokens, static_cast<uint32_t>(kv_bits_), 0u, 0u
        };
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_copy_page_];
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) continue;
            use_kv_slab_resources(enc, i, /*write=*/true);
            [enc setBuffer:(id<MTLBuffer>)states_[i].buf_slab_table offset:0 atIndex:0];
            [enc setBytes:&cp length:sizeof(cp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), op.valid_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Qwen38Model::flush_cow_page_copies(std::vector<RadixKvPool::CowCopyOp>& cow_ops) {
    if (cow_ops.empty()) return;
    struct CowRollbackOnThrow {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        bool committed = false;
        ~CowRollbackOnThrow() {
            if (!committed && !ops.empty()) {
                self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                self->sync_page_table_gpu();
            }
        }
    } guard{this, cow_ops, false};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_cow_page_copies(enc, cow_ops);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal COW page copy error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }
    kv_pool_.finish_cow_ops(cow_ops);
    guard.committed = true;
}

void Qwen38Model::ensure_kv_capacity(int needed) {
    if (needed <= kv_cap_) return;
    if (needed > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    int new_cap = needed;
    if (needed <= 16384) {
        new_cap = std::max(needed, std::max(kv_cap_ * 2, 1024));
        new_cap = ((new_cap + 1023) / 1024) * 1024;
    } else {
        new_cap = ((needed + 16383) / 16384) * 16384;
    }
    new_cap = std::min(new_cap, max_seq_len_);

    // Target full-attention layers grow zero-blit via RadixKvPool slabs; only Quest k_bounds & flat MTP KV grow here!
    // Keep replaced buffers alive in old_res until removed from keep_warm_bufs_ and ctx_.residency_set().
    std::vector<id> old_res;
    std::vector<id> new_res;
    struct ResizeResidencyGuard {
        Qwen38Model* self;
        std::vector<id>& old_r;
        std::vector<id>& new_r;
        ~ResizeResidencyGuard() {
            if (!old_r.empty() || !new_r.empty()) {
                self->replace_resident_buffers(old_r, new_r);
            }
        }
    } resize_res_guard{this, old_res, new_res};

    if (sparse_kv_budget_ > 0) {
        const size_t new_kb_sz = static_cast<size_t>(ceil_div(static_cast<uint32_t>(new_cap), QUEST_PAGE_SIZE)) * num_kv_heads_ * head_dim_ * 4ull;
        const size_t page_kb_bytes = static_cast<size_t>(num_kv_heads_) * head_dim_ * 4ull;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) continue;
            @autoreleasepool {
                id nkb = ctx_.alloc_private(new_kb_sz);
                if (states_[i].k_bounds != nil && states_[i].quest_built_pages > 0) {
                    size_t copy_kb = static_cast<size_t>(states_[i].quest_built_pages) * page_kb_bytes;
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:(id<MTLBuffer>)states_[i].k_bounds sourceOffset:0 toBuffer:(id<MTLBuffer>)nkb destinationOffset:0 size:copy_kb];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error) {
                        throw std::runtime_error(std::string("Metal Quest k_bounds grow blit error: ") +
                                                 [[cb.error localizedDescription] UTF8String]);
                    }
                }
                if (states_[i].k_bounds != nil) old_res.push_back(states_[i].k_bounds);
                states_[i].k_bounds = nkb;
                if (nkb != nil) new_res.push_back(nkb);
            }
        }
    }

    if (mtp_loaded_) {
        const size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
        const size_t mtp_row_kv_bytes = (static_cast<size_t>(num_kv_heads_) * head_dim_ * sizeof(uint16_t)) / mtp_elem_div;
        const size_t mtp_row_sb_bytes = (mtp_kv_bits_ < 16)
            ? (static_cast<size_t>(num_kv_heads_) * (head_dim_ / 64) * 2 * sizeof(uint16_t))
            : 0;
        const size_t mtp_new_kv_sz = static_cast<size_t>(new_cap) * mtp_row_kv_bytes;
        const size_t mtp_new_sb_sz = static_cast<size_t>(new_cap) * mtp_row_sb_bytes;
        @autoreleasepool {
            id nk = ctx_.alloc_private(mtp_new_kv_sz);
            id nv = ctx_.alloc_private(mtp_new_kv_sz);
            id nksb = (mtp_row_sb_bytes > 0) ? ctx_.alloc_private(mtp_new_sb_sz) : nil;
            id nvsb = (mtp_row_sb_bytes > 0) ? ctx_.alloc_private(mtp_new_sb_sz) : nil;

            if (mtp_pos_ > 0) {
                size_t copy_mtp = static_cast<size_t>(mtp_pos_) * mtp_row_kv_bytes;
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_k_cache_ sourceOffset:0 toBuffer:(id<MTLBuffer>)nk destinationOffset:0 size:copy_mtp];
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_v_cache_ sourceOffset:0 toBuffer:(id<MTLBuffer>)nv destinationOffset:0 size:copy_mtp];
                if (mtp_row_sb_bytes > 0) {
                    size_t copy_mtp_sb = static_cast<size_t>(mtp_pos_) * mtp_row_sb_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)mtp_k_sb_ sourceOffset:0 toBuffer:(id<MTLBuffer>)nksb destinationOffset:0 size:copy_mtp_sb];
                    [blit copyFromBuffer:(id<MTLBuffer>)mtp_v_sb_ sourceOffset:0 toBuffer:(id<MTLBuffer>)nvsb destinationOffset:0 size:copy_mtp_sb];
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                    throw std::runtime_error(std::string("Metal MTP KV grow blit error: ") +
                                             [[cb.error localizedDescription] UTF8String]);
                }
            }

            if (mtp_k_cache_ != nil) old_res.push_back(mtp_k_cache_);
            if (mtp_v_cache_ != nil) old_res.push_back(mtp_v_cache_);
            mtp_k_cache_ = nk;
            mtp_v_cache_ = nv;
            if (nk != nil) new_res.push_back(nk);
            if (nv != nil) new_res.push_back(nv);
            if (mtp_row_sb_bytes > 0) {
                if (mtp_k_sb_ != nil) old_res.push_back(mtp_k_sb_);
                if (mtp_v_sb_ != nil) old_res.push_back(mtp_v_sb_);
                mtp_k_sb_ = nksb;
                mtp_v_sb_ = nvsb;
                if (nksb != nil) new_res.push_back(nksb);
                if (nvsb != nil) new_res.push_back(nvsb);
            }
        }
    }
    kv_cap_ = new_cap;
    invalidate_ram_snapshots_from(pos_, mtp_loaded_ ? mtp_pos_ : -1);
}

void Qwen38Model::shrink_kv_capacity(int target_cap) {
    int new_cap = std::min(max_seq_len_, std::max(target_cap, 1024));
    if (new_cap < kv_cap_) {
        // Preserve explicitly pinned MTP RAM snapshots (pin_priority >= 2) across reset():
        // MTP uses a flat KV cache whose contents are relied upon by snapshots up to s.mtp_pos.
        if (mtp_loaded_) {
            for (const auto& s : ram_snapshots_) {
                if (s.kv_valid && s.pin_priority >= 2 && s.mtp_pos > 0) {
                    trim_empty_kv_slabs(1u);
                    return;
                }
            }
        }
        // Invalidate unpinned MTP-dependent RAM snapshots BEFORE trimming slabs so their retained pages can be freed!
        invalidate_ram_snapshots_from(0, 0);
    }
    trim_empty_kv_slabs(1u);
    if (new_cap >= kv_cap_) return;

    // Remove old buffers from keep_warm_bufs_ and ctx_.residency_set() BEFORE releasing them, then
    // drop old memory prior to allocating smaller replacements so peak RAM stays minimal.
    {
        std::vector<id> dead_res;
        if (sparse_kv_budget_ > 0) {
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[i].is_linear) continue;
                if (states_[i].k_bounds != nil) {
                    dead_res.push_back(states_[i].k_bounds);
                    states_[i].k_bounds = nil;
                }
                states_[i].quest_built_pages = 0;
            }
        }
        if (mtp_loaded_) {
            if (mtp_k_cache_ != nil)  { dead_res.push_back(mtp_k_cache_);  mtp_k_cache_ = nil; }
            if (mtp_v_cache_ != nil)  { dead_res.push_back(mtp_v_cache_);  mtp_v_cache_ = nil; }
            if (mtp_k_sb_ != nil)     { dead_res.push_back(mtp_k_sb_);     mtp_k_sb_ = nil; }
            if (mtp_v_sb_ != nil)     { dead_res.push_back(mtp_v_sb_);     mtp_v_sb_ = nil; }
        }
        if (!dead_res.empty()) {
            replace_resident_buffers(dead_res, {});
        }
    }

    std::vector<id> new_res;
    struct ShrinkResidencyGuard {
        Qwen38Model* self;
        std::vector<id>& new_r;
        ~ShrinkResidencyGuard() {
            if (!new_r.empty()) {
                self->replace_resident_buffers({}, new_r);
            }
        }
    } shrink_res_guard{this, new_res};

    if (sparse_kv_budget_ > 0) {
        const size_t new_kb_sz = static_cast<size_t>(ceil_div(static_cast<uint32_t>(new_cap), QUEST_PAGE_SIZE)) * num_kv_heads_ * head_dim_ * 4ull;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) continue;
            @autoreleasepool {
                id nkb = ctx_.alloc_private(new_kb_sz);
                states_[i].k_bounds = nkb;
                if (nkb != nil) new_res.push_back(nkb);
                states_[i].quest_built_pages = 0;
            }
        }
    }
    if (mtp_loaded_) {
        const size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
        const size_t mtp_row_kv_bytes = (static_cast<size_t>(num_kv_heads_) * head_dim_ * sizeof(uint16_t)) / mtp_elem_div;
        const size_t mtp_row_sb_bytes = (mtp_kv_bits_ < 16)
            ? (static_cast<size_t>(num_kv_heads_) * (head_dim_ / 64) * 2 * sizeof(uint16_t))
            : 0;
        const size_t mtp_new_kv_sz = static_cast<size_t>(new_cap) * mtp_row_kv_bytes;
        const size_t mtp_new_sb_sz = static_cast<size_t>(new_cap) * mtp_row_sb_bytes;
        @autoreleasepool {
            mtp_k_cache_ = ctx_.alloc_private(mtp_new_kv_sz);
            mtp_v_cache_ = ctx_.alloc_private(mtp_new_kv_sz);
            if (mtp_k_cache_ != nil) new_res.push_back(mtp_k_cache_);
            if (mtp_v_cache_ != nil) new_res.push_back(mtp_v_cache_);
            if (mtp_row_sb_bytes > 0) {
                mtp_k_sb_ = ctx_.alloc_private(mtp_new_sb_sz);
                mtp_v_sb_ = ctx_.alloc_private(mtp_new_sb_sz);
                if (mtp_k_sb_ != nil) new_res.push_back(mtp_k_sb_);
                if (mtp_v_sb_ != nil) new_res.push_back(mtp_v_sb_);
            }
        }
    }
    kv_cap_ = new_cap;
}

void Qwen38Model::reset() {
    if (ane_ && ane_->ready()) {
        ane_->drain_all_slots();
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) {
                id<MTLBuffer> cs = states_[i].conv_state;
                id<MTLBuffer> ss = states_[i].ssm_state;
                [blit fillBuffer:cs range:NSMakeRange(0, cs.length) value:0];
                [blit fillBuffer:ss range:NSMakeRange(0, ss.length) value:0];
            } else {
                states_[i].quest_built_pages = 0;
            }
        }
        if (dflash_loaded_) {
            for (size_t l = 0; l < df_k_cache_.size(); ++l) {
                id<MTLBuffer> kc = df_k_cache_[l];
                id<MTLBuffer> vc = df_v_cache_[l];
                if (kc != nil) [blit fillBuffer:kc range:NSMakeRange(0, kc.length) value:0];
                if (vc != nil) [blit fillBuffer:vc range:NSMakeRange(0, vc.length) value:0];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal reset blit error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }
    kv_pool_.release_pages(active_kv_pages_);
    synced_page_table_.clear();
    active_img_sig_ = 0u;
    active_image_hashes_.clear();
    max_spec_tokens_ = 0;
    pos_ = 0;
    rope_delta_ = 0;
    mtp_pos_ = 0;
    gdn_sr_step_ = 0u;
    df_kv_len_ = 0;
    df_ring_valid_from_ = 0;
    df_pending_commit_ = 0;
    df_pending_pos_ = 0;
    ++df_ring_epoch_;
    df_ring_max_written_ = 0;
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_ema_acc_ = 0.25f;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    df_zero_streak_ = 0;
    df_throttle_skip_ = 0;
    last_m8_chosen_ = 0;
    last_m8_pad0_ = 1u;
    prefill_cancelled_ = false;
    ane_prefill_thermal_throttled_ = false;
    ane_thermal_over_streak_ = 0;
    ane_thermal_under_streak_ = 0;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    last_bonus_entropy_ = -1.0f;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_from_sess_ = true;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    wide_inpaint_cooldown_ = 0;
    wide_miss_cooldown_ = 0;
    if (kv_cap_ > 8192 || kv_pool_.total_token_capacity() > 8192u) {
        shrink_kv_capacity(1024);
    }
    mtp_seeded_ = false;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;
    rec_slot_ = 0;
    rec_slot_used_wy_[0] = false;
    rec_slot_used_wy_[1] = false;
    cur_tree_ = TreeParams{};
    last_t7_m_ = 0;
    last_t7_tree_ = false;
    cur_mrope_buf_ = nil;
    cur_vis_count_ = 0;
    mtp_alpha_ema_ = 0.72f;
    draft_vocab_size_ = std::min<uint32_t>(FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
    draft_miss_mask_ = 0u;
    reset_draft_row_map();
    token_history_.clear();
    if (!seen_tok_mask_.empty()) {
        std::fill(seen_tok_mask_.begin(), seen_tok_mask_.end(), uint8_t(0));
    }
    if (buf_seen_tok_mask_ != nil) {
        std::memset([(id<MTLBuffer>)buf_seen_tok_mask_ contents], 0, static_cast<size_t>(vocab_size_));
    }
    suffix_cache_.begin_turn();
}

void Qwen38Model::add_suffix_corpus(const int* tokens, int n_tokens) {
    suffix_cache_.add_repo_doc(tokens, n_tokens);
}

void Qwen38Model::init_draft_row_map() {
    if (!buf_draft_row_map_) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    const uint32_t lo = std::min<uint32_t>(1024u, hi);
    draft_vbase_ = std::clamp(32768u, lo, hi);
    draft_in_map_.assign(static_cast<size_t>(vocab_size_), 0u);
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    uint32_t n = 0u;
    for (uint32_t id = 0u; id < draft_vbase_; ++id) {
        rm[n++] = id;
        draft_in_map_[id] = 1u;
    }
    // Always include dynamically discovered special/control tokens (e.g. <|im_end|>, <think>, </think>, <tool_call>)
    for (uint32_t id : special_tok_ids_) {
        if (id < static_cast<uint32_t>(vocab_size_) && !draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_base_count_ = n;
    draft_row_count_ = n;

    if (bs_enabled_ && buf_bs_extra_) {
        bs_in_extra_.assign(static_cast<size_t>(vocab_size_), 0u);
        uint32_t* ex = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_bs_extra_ contents]);
        uint32_t ne = 0u;
        for (uint32_t id : special_tok_ids_) {
            if (id < static_cast<uint32_t>(vocab_size_) && id >= bs_vocab_ && !bs_in_extra_[id] && ne < 128u) {
                ex[ne++] = id;
                bs_in_extra_[id] = 1u;
            }
        }
        bs_extra_base_ = ne;
        bs_extra_count_ = ne;
    }
}

void Qwen38Model::reset_draft_row_map() {
    if (!buf_draft_row_map_ || draft_in_map_.empty()) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    if (draft_vbase_ != std::clamp(32768u, std::min<uint32_t>(1024u, hi), hi)) {
        init_draft_row_map();
        return;
    }
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    for (uint32_t i = draft_base_count_; i < draft_row_count_; ++i) {
        uint32_t id = rm[i];
        if (id < draft_in_map_.size()) draft_in_map_[id] = 0u;
    }
    draft_row_count_ = draft_base_count_;
    if (bs_enabled_ && buf_bs_extra_ && !bs_in_extra_.empty()) {
        uint32_t* ex = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_bs_extra_ contents]);
        for (uint32_t i = bs_extra_base_; i < bs_extra_count_; ++i) {
            uint32_t id = ex[i];
            if (id < bs_in_extra_.size()) bs_in_extra_[id] = 0u;
        }
        bs_extra_count_ = bs_extra_base_;
    }
}

void Qwen38Model::rebuild_draft_row_map_for_vocab(uint32_t new_vbase) {
    if (!buf_draft_row_map_) return;
    const uint32_t hi = std::min<uint32_t>(draft_row_map_cap_, static_cast<uint32_t>(vocab_size_));
    const uint32_t clamped = std::min(new_vbase, hi);
    if (clamped <= draft_vbase_) return;

    // Preserve any existing session extras >= clamped while expanding base contiguous range [0..clamped-1]
    uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
    std::vector<uint32_t> extras;
    extras.reserve(draft_row_count_ > draft_base_count_ ? (draft_row_count_ - draft_base_count_) : 0u);
    for (uint32_t i = draft_base_count_; i < draft_row_count_; ++i) {
        if (rm[i] >= clamped && rm[i] < static_cast<uint32_t>(vocab_size_)) {
            extras.push_back(rm[i]);
        }
    }
    draft_vbase_ = clamped;
    draft_in_map_.assign(static_cast<size_t>(vocab_size_), 0u);
    uint32_t n = 0u;
    for (uint32_t id = 0u; id < draft_vbase_; ++id) {
        rm[n++] = id;
        draft_in_map_[id] = 1u;
    }
    for (uint32_t id : special_tok_ids_) {
        if (id < static_cast<uint32_t>(vocab_size_) && !draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_base_count_ = n;
    for (uint32_t id : extras) {
        if (!draft_in_map_[id] && n < draft_row_map_cap_) {
            rm[n++] = id;
            draft_in_map_[id] = 1u;
        }
    }
    draft_row_count_ = n;
}

void Qwen38Model::add_draft_token(int tok) {
    if (tok < 0) return;
    if (buf_draft_row_map_ && static_cast<uint32_t>(tok) < draft_in_map_.size() &&
        !draft_in_map_[tok] && draft_row_count_ < draft_row_map_cap_) {
        uint32_t* rm = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]);
        draft_in_map_[tok] = 1u;
        rm[draft_row_count_++] = static_cast<uint32_t>(tok);
    }
    if (bs_enabled_ && static_cast<uint32_t>(tok) >= bs_vocab_ &&
        static_cast<uint32_t>(tok) < bs_in_extra_.size() &&
        buf_bs_extra_ && !bs_in_extra_[tok] && bs_extra_count_ < 128u) {
        uint32_t* ex = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_bs_extra_ contents]);
        bs_in_extra_[tok] = 1u;
        ex[bs_extra_count_++] = static_cast<uint32_t>(tok);
    }
}

id Qwen38Model::encode_draft_lm_head(id enc_id, uint32_t B, uint32_t& out_V, uint32_t& out_n_parts) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    // Respect draft_vocab_size_ widening: bypass BitScreen once vocab widens past bs_vocab_ (unless BitScreen covers the full regular vocab!).
    const bool bs_full_cover = (bs_vocab_ + 2048u >= static_cast<uint32_t>(vocab_size_));
    if (bs_enabled_ && B >= 1u && B <= 3u && (draft_vocab_size_ <= bs_vocab_ || bs_full_cover)) {
        // Stage 1a: Quantize FP16 buf_normed_[0..B-1] -> 3 bitplanes (<5 us)
        const uint32_t bs_kw = static_cast<uint32_t>(hidden_size_) / 32u;
        const uint32_t quant_tg = (bs_kw + 31u) & ~31u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bs_quant_x_];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_xbp_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_xpc_ offset:0 atIndex:2];
        [enc setBytes:&B length:sizeof(B) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(quant_tg, 1, 1)];
        barrier();

        // Stage 1b: 1-bit sign(W) x 3-bitplane(X) popcount screen + FUSED per-simdgroup register top-2!
        BitScreenParams bsp{bs_vocab_, B, bs_extra_count_, bs_vocab_ >> 11};
        id score_pso = (B == 1u) ? pso_bs_score_b1_ : ((B == 2u) ? pso_bs_score_b2_ : pso_bs_score_b3_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)score_pso];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_w_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_meta_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_xbp_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_xpc_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_top2_ offset:0 atIndex:4];
        [enc setBytes:&bsp length:sizeof(bsp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();

        // Stage 1c: Single-pass register-only 64-bin selector over 4,096 L2 top2 items (<8 us!)
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bs_select_cands_];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_top2_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_extra_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_cands_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_cand_cnt_ offset:0 atIndex:3];
        [enc setBytes:&bsp length:sizeof(bsp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // Stage 2: Exact Q4_g64 rescore on <=256 candidates per batch row (64 TGs)
        QmmParams qp{B, 256u, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_bs_rescore_q4_];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_cands_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_bs_cand_cnt_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:7];
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(64u, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();

        out_V = 256u;
        out_n_parts = 64u;
        return buf_bs_cands_;
    }

    if (buf_draft_row_map_ != nil && draft_vocab_size_ > draft_vbase_) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    const uint32_t V = draft_row_count_;
    out_V = V;
    if (B >= 2u) {
        uint32_t n_tg_am = ceil_div(V, 32u);
        out_n_parts = n_tg_am;
        QmmParams qp{B, V, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_lmhead_max_f16x_indexed_];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:5];
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_draft_row_map_ offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t n_tg_am = ceil_div(V, 8u);
        out_n_parts = n_tg_am;
        QmmParams qp{1u, V, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_f16x_indexed_max_];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:5];
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_draft_row_map_ offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    barrier();
    return buf_draft_row_map_;
}

void Qwen38Model::maybe_widen_draft_vocab(int tok) {
    if (draft_vocab_size_ >= static_cast<uint32_t>(vocab_size_)) return;
    if (tok < 0 || static_cast<uint32_t>(tok) >= special_tok_lo_) return; // Ignore special ChatML / control tokens
    const uint32_t utok = static_cast<uint32_t>(tok);
    bool missed = (utok >= draft_vocab_size_);
    if (missed) {
        // Do not widen for a token already covered by active BitScreen (or mapped in row_map when BitScreen is inactive).
        const bool in_rmap = (buf_draft_row_map_ != nil && utok < draft_in_map_.size() && draft_in_map_[utok] != 0u);
        const bool bs_full_cover = bs_enabled_ && (bs_vocab_ + 2048u >= static_cast<uint32_t>(vocab_size_));
        const bool bs_active = bs_enabled_ && (draft_vocab_size_ <= bs_vocab_ || bs_full_cover);
        const bool in_bs = (!bs_active) || (utok < bs_vocab_) ||
                           (utok < bs_in_extra_.size() && bs_in_extra_[utok] != 0u);
        if (bs_active ? in_bs : in_rmap) missed = false;
    }
    draft_miss_mask_ = ((draft_miss_mask_ << 1) | (missed ? 1u : 0u)) & 0xFFFFu;
    if (!missed) return;
    // Widen only when >= 2 out of the last 16 emitted bonus tokens exceeded the current draft tier
    // (prevents a single rare English word like "tokenizer" from bloating 5x draft_head from 1.0 ms -> 7.25 ms!)
    if (__builtin_popcount(draft_miss_mask_) >= 2) {
        if (draft_vocab_size_ < MED_DRAFT_VOCAB) {
            draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        } else if (draft_vocab_size_ < HI_DRAFT_VOCAB) {
            draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        } else {
            draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
        }
        draft_miss_mask_ = 0u;
    }
}

void Qwen38Model::encode_qmm_q4(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t add_flag = add_res ? 1u : 0u;

    if (M > 24u) {
        uint32_t r = M % 64u;
        uint32_t main_m = (r > 0u && r <= 24u) ? (M - r) : M;
        QmmParams p{main_m, w.out_dim, w.in_dim, add_flag};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_tiled_];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 64u), ceil_div(main_m, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (main_m < M) {
            size_t tail_x_off = x_off + static_cast<size_t>(main_m) * w.in_dim * sizeof(float);
            size_t tail_y_off = y_off + static_cast<size_t>(main_m) * w.out_dim * sizeof(float);
            encode_qmm_q4(enc_id, w, x_buf, tail_x_off, y_buf, tail_y_off, r, add_res);
        }
        return;
    }

    if (M >= 9u) {
        QmmParams p{M, w.out_dim, w.in_dim, add_flag};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_qmm16_];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    if (M >= 2u) {
        QmmParams p{M, w.out_dim, w.in_dim, add_flag};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_qmm8_];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    QmmParams p{M, w.out_dim, w.in_dim, add_flag};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_];
    [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void Qwen38Model::encode_qmm_q4_f16x(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool a16 = q4_is_aligned16(w);
    QmmParams p{M, w.out_dim, w.in_dim, add_res ? 1u : 0u};
    if (M == 1u) {
        // High-bandwidth M=1 FP16-X aligned uint4+half4 GEMV (sk=2 gives 1280 TGs + balanced 16-group waves)
        if (w.out_dim <= static_cast<uint32_t>(hidden_size_) && w.in_dim >= 6144u) {
            uint32_t sk = 2u;
            QmmSkParams sp{1u, w.out_dim, w.in_dim, add_res ? 1u : 0u, sk};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_qmv_q4_f16x_sk_a16_ : pso_qmv_q4_f16x_sk_)];
            [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 8u), 1, sk)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(w.out_dim, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            return;
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_qmv_q4_f16x_a16_ : pso_qmv_q4_f16x_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    if (M <= 8u) {
        const bool use_qmv_mr = (M == 2u || M == 3u) &&
                                ((w.in_dim & 63u) == 0u) && ((x_off & 15u) == 0u) &&
                                (!is_apple7_ || a16) &&
                                (pso_qmv_q4_f16x_mr_[M - 2u] != nil);
        const uint32_t mr_rows_per_tg = (is_apple7_ && M == 2u) ? 8u : 16u;
        if (w.out_dim == static_cast<uint32_t>(hidden_size_) && w.in_dim >= 6144u) {
            if (use_qmv_mr && pso_qmv_q4_f16x_sk_mr_[M - 2u] != nil) {
                uint32_t sk = (w.in_dim >= 12288u) ? 4u : 2u;
                QmmSkParams sp{M, w.out_dim, w.in_dim, add_res ? 1u : 0u, sk};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_f16x_sk_mr_[M - 2u]];
                [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, mr_rows_per_tg), 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * w.out_dim, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                return;
            }
            uint32_t sk = (w.in_dim >= 12288u) ? 4u : 2u;
            QmmSkParams sp{M, w.out_dim, w.in_dim, add_res ? 1u : 0u, sk};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm8_f16x_sk_a16_ : pso_mma_qmm8_f16x_sk_)];
            [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), 1, sk)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(M * w.out_dim, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            return;
        }
        if (use_qmv_mr) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_f16x_mr_[M - 2u]];
            [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, mr_rows_per_tg), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm8_f16x_a16_ : pso_mma_qmm8_f16x_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (w.out_dim <= 64u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_smalln_f16x_];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), ceil_div(M, 32u), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    // Metal 4.0 2-pass Q4_AFFINE_G64->FP16 + MPP/NAX GEMM:
    //   - Apple10 (M5 Max NAX): 128x64x4 sw=0 hits ~50 TFLOPS (1.8x faster than 1-pass TGSRAM NAX!)
    //   - Apple7-9 (M1-M4):     64x64x4 sw=1 (SLC-swizzled) hits 8.5-9.2 TFLOPS (vs 6.3 TFLOPS fused Q4!)
    // Byte-safe qmm_q4_g64_to_f16 supports ALL shards (including unaligned data_base % 4 != 0!).
    if (metal4_mpp_2pass_active_ && M >= 128u && (w.in_dim & 63u) == 0u &&
        w.out_dim >= 512u && buf_mpp_wh_ != nil &&
        static_cast<uint64_t>(w.out_dim) * static_cast<uint64_t>(w.in_dim) <= mpp_wh_cap_elems_) {
        struct Q4DeqMppParams { uint32_t N, K; };
        struct QmmMppArgs { int32_t M, N, K, swap_xy; };
        const Q4DeqMppParams dp{w.out_dim, w.in_dim};
        const bool use_128 = ctx_.is_apple10_m5() && (pso_qmm_mpp_f16_128_ != nil) && (w.out_dim >= 1024u);
        const uint32_t tm = use_128 ? 128u : 64u;
        const uint32_t gx = ceil_div(w.out_dim, 64u);
        const uint32_t gy = ceil_div(M, tm);
        const uint32_t m_pad = gy * tm;
        const bool can_pad_m = (!add_res) && (m_pad > M) && (x_off == 0u) && (y_off == 0u) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.in_dim) * 2ull <=
                                static_cast<uint64_t>([(id<MTLBuffer>)x_buf length])) &&
                               (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.out_dim) * 4ull <=
                                static_cast<uint64_t>([(id<MTLBuffer>)y_buf length]));
        const uint32_t eff_m = can_pad_m ? m_pad : M;
        const uint64_t wh_elems = static_cast<uint64_t>(w.out_dim) * static_cast<uint64_t>(w.in_dim);
        const int sw_mode = (ctx_.is_apple10_m5() && use_128 && wh_elems >= (32ull << 20) && gy >= 2u && gx >= 4u)
            ? 2
            : ((!ctx_.is_apple10_m5() && gy >= 2u && gx >= 4u) ? 1 : 0);
        const QmmMppArgs ma{static_cast<int32_t>(eff_m), static_cast<int32_t>(w.out_dim),
                            static_cast<int32_t>(w.in_dim), sw_mode};
        // Serialize shared buf_mpp_wh_ across concurrent qmm() calls (e.g. qkv+z, q+k+v, sh_down)
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        id pso_deq = (a16 && pso_q4_g64_to_f16_a16_ != nil) ? pso_q4_g64_to_f16_a16_ : pso_q4_g64_to_f16_;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_deq];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_mpp_wh_ offset:0 atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(w.in_dim >> 4, w.out_dim, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        id pso_mm = use_128
            ? (add_res ? pso_qmm_mpp_f16_128_acc_ : pso_qmm_mpp_f16_128_)
            : (add_res ? pso_qmm_mpp_f16_acc_     : pso_qmm_mpp_f16_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mm];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_mpp_wh_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:2];
        [enc setBytes:&ma length:sizeof(ma) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(sw_mode == 1 ? gy : gx, sw_mode == 1 ? gx : gy, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    // Non-64-aligned large batches (M > 64, rem in 1..48): split into concurrent BM=64 tiled body
    // (main_m = M & ~63) + register-direct micro-batch tail (rem) on disjoint rows (zero barrier!).
    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {
        const uint32_t main_m = M & ~63u;
        const uint32_t rem    = M - main_m;
        const QmmParams pm{main_m, w.out_dim, w.in_dim, add_res ? 1u : 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_qmm_q4_tiled_f16x_a16_ : pso_qmm_q4_tiled_f16x_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&pm length:sizeof(pm) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 64u), main_m / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const size_t rx_off = x_off + static_cast<size_t>(main_m) * w.in_dim * sizeof(uint16_t);
        const size_t ry_off = y_off + static_cast<size_t>(main_m) * w.out_dim * sizeof(float);
        const QmmParams pr{rem, w.out_dim, w.in_dim, add_res ? 1u : 0u};
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:rx_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:ry_off atIndex:4];
        [enc setBytes:&pr length:sizeof(pr) atIndex:5];
        if (rem <= 8u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm8_f16x_a16_ : pso_mma_qmm8_f16x_)];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (rem <= 16u || (rem >= 25u && rem <= 32u)) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm16_f16x_a16_ : pso_mma_qmm16_f16x_)];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), ceil_div(rem, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm24_f16x_a16_ : pso_mma_qmm24_f16x_)];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), ceil_div(rem, 24u), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }
    // For M in 49..64, large weight matrices (>= 16 MB Q4: lm_head, in_proj_qkv, q_proj) win on BM=64 tiled64;
    // smaller projections and M in 9..16 / 25..32 use mma_qmm16_f16x.
    const bool large_w = (static_cast<uint64_t>(w.out_dim) * static_cast<uint64_t>(w.in_dim) >= 32ull * 1024ull * 1024ull);
    if (M <= 16u || (M >= 25u && M <= 32u) || (M >= 49u && M <= 64u && !large_w)) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm16_f16x_a16_ : pso_mma_qmm16_f16x_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (M <= 48u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm24_f16x_a16_ : pso_mma_qmm24_f16x_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 16u), ceil_div(M, 24u), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_qmm_q4_tiled_f16x_a16_ : pso_qmm_q4_tiled_f16x_)];
    [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 64u), ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Qwen38Model::encode_sk_reduce_norm_mt(
    id enc_id, id part_y_buf, id hid_buf, size_t hid_off,
    const TensorView& next_norm, id dual_out_f32, id out_f16_buf,
    uint32_t M, uint32_t N, uint32_t K, uint32_t sk
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const QmmSkNormParams sp{M, N, K, 1u, sk, rms_eps_};
    const uint32_t n_tiles = ((N & 3u) == 0u) ? ceil_div(N, 512u) : ceil_div(N, 128u);
    // Gate 2-pass multi-TG reducer on M >= 2: at M == 1, single-pass 1024-thread reducer avoids
    // 64-128 extra barriers & kernel launches per token across 64 layers!
    const bool use_mt = (M >= 2u) &&
                        (pso_mma_sk_reduce_rmsnorm_mt_p1_ != nil) &&
                        (dual_out_f32 != nil ? pso_mma_sk_reduce_dual_norm_mt_p2_ != nil
                                             : pso_mma_sk_reduce_rmsnorm_mt_p2_ != nil) &&
                        (buf_sk_part_sq_ != nil) &&
                        (static_cast<size_t>(M) * n_tiles * sizeof(float) <= [(id<MTLBuffer>)buf_sk_part_sq_ length]);
    if (use_mt) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_rmsnorm_mt_p1_];
        [enc setBuffer:(id<MTLBuffer>)part_y_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)hid_buf offset:hid_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_sk_part_sq_ offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        id p2_pso = (dual_out_f32 != nil) ? pso_mma_sk_reduce_dual_norm_mt_p2_ : pso_mma_sk_reduce_rmsnorm_mt_p2_;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)p2_pso];
        [enc setBuffer:(id<MTLBuffer>)hid_buf offset:hid_off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)next_norm.buffer offset:next_norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_sk_part_sq_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)out_f16_buf offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        if (dual_out_f32 != nil) [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }

    id reduce_pso = (dual_out_f32 != nil) ? pso_mma_sk_reduce_dual_norm_f16_ : pso_mma_sk_reduce_norm_f16_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)reduce_pso];
    [enc setBuffer:(id<MTLBuffer>)part_y_buf offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)hid_buf offset:hid_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)next_norm.buffer offset:next_norm.offset atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)out_f16_buf offset:0 atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    if (dual_out_f32 != nil) [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(reduce_pso, 1024u), 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Qwen38Model::encode_qmm_q4_f16x_and_norm(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
    uint32_t M, const TensorView& next_norm, id normed_buf
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool a16 = q4_is_aligned16(w);
    const bool use_qmv_mr = (M == 2u || M == 3u) &&
                            ((w.in_dim & 63u) == 0u) && ((x_off & 15u) == 0u) &&
                            (!is_apple7_ || a16) &&
                            (pso_qmv_q4_f16x_sk_mr_[M - 2u] != nil);
    const uint32_t mr_rows_per_tg = (is_apple7_ && M == 2u) ? 8u : 16u;
    uint32_t sk = (M == 1u) ? 2u : ((w.in_dim >= 12288u) ? 4u : 2u);
    QmmSkParams sp{M, w.out_dim, w.in_dim, 1u, sk};
    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_qmv_q4_f16x_sk_a16_ : pso_qmv_q4_f16x_sk_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 8u), 1, sk)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else if (use_qmv_mr) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_f16x_sk_mr_[M - 2u]];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, mr_rows_per_tg), 1, sk)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm8_f16x_sk_a16_ : pso_mma_qmm8_f16x_sk_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), 1, sk)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_sk_reduce_norm_mt(enc, buf_sk_part_, y_buf, y_off, next_norm, nil, normed_buf, M, w.out_dim, w.in_dim, sk);
}

void Qwen38Model::encode_qmm_q4_f16x_and_dual_norm(
    id enc_id, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
    uint32_t M, const TensorView& next_norm, id out_f32_buf, id out_f16_buf
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool a16 = q4_is_aligned16(w);
    const bool use_qmv_mr = (M == 2u || M == 3u) &&
                            ((w.in_dim & 63u) == 0u) && ((x_off & 15u) == 0u) &&
                            (!is_apple7_ || a16) &&
                            (pso_qmv_q4_f16x_sk_mr_[M - 2u] != nil);
    const uint32_t mr_rows_per_tg = (is_apple7_ && M == 2u) ? 8u : 16u;
    uint32_t sk = (M == 1u) ? 2u : ((w.in_dim >= 12288u) ? 4u : 2u);
    QmmSkParams sp{M, w.out_dim, w.in_dim, 1u, sk};
    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_qmv_q4_f16x_sk_a16_ : pso_qmv_q4_f16x_sk_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 8u), 1, sk)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else if (use_qmv_mr) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_f16x_sk_mr_[M - 2u]];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, mr_rows_per_tg), 1, sk)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(a16 ? pso_mma_qmm8_f16x_sk_a16_ : pso_mma_qmm8_f16x_sk_)];
        [enc setBuffer:(id<MTLBuffer>)w.w.buffer offset:w.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.s.buffer offset:w.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.b.buffer offset:w.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(w.out_dim, 32u), 1, sk)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_sk_reduce_norm_mt(enc, buf_sk_part_, y_buf, y_off, next_norm, out_f32_buf, out_f16_buf, M, w.out_dim, w.in_dim, sk);
}

void Qwen38Model::encode_moe_q4(id enc_id, const LayerWeights& lw, uint32_t M,
                                const TensorView* next_norm, id dual_out_f32, size_t hid_off) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    const uint32_t H = static_cast<uint32_t>(hidden_size_);
    const uint32_t E = static_cast<uint32_t>(moe_num_experts_);
    const uint32_t K_top = static_cast<uint32_t>(moe_top_k_);
    const uint32_t I_exp = lw.exps_gate.out_dim > 0u ? lw.exps_gate.out_dim : static_cast<uint32_t>(moe_intermediate_size_);
    const bool has_shared = (lw.sh_gate_proj.w.buffer != nil && lw.sh_up_proj.w.buffer != nil && lw.sh_down_proj.w.buffer != nil);
    const uint32_t I_sh = has_shared ? lw.sh_gate_proj.out_dim : 0u;
    const bool has_sh_gate = (lw.sh_gate_w.buffer != nil);

    // 1a. Full-GPU Parallel Router GEMV + Shared-Expert Sigmoid Gate
    MoeRouterParams rp{};
    rp.M = M;
    rp.H = H;
    rp.E = E;
    rp.K_top = K_top;
    rp.router_is_bf16 = (lw.router_w.dtype == DType::BF16) ? 1u : 0u;
    rp.norm_topk = moe_norm_topk_ ? 1u : 0u;
    rp.has_shared_gate = has_sh_gate ? 1u : 0u;
    {
        const bool use_rtr_gemm = (M >= 16u && (H & 31u) == 0u && pso_moe_router_gemm_f16_ != nil);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_rtr_gemm ? pso_moe_router_gemm_f16_ : pso_moe_router_gemv_f16_)];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.router_w.buffer offset:lw.router_w.offset atIndex:1];
        if (has_sh_gate) {
            [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_w.buffer offset:lw.sh_gate_w.offset atIndex:2];
        } else {
            [enc setBuffer:(id<MTLBuffer>)lw.router_w.buffer offset:lw.router_w.offset atIndex:2];
        }
        [enc setBuffer:(id<MTLBuffer>)buf_moe_router_logits_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_gate_ offset:0 atIndex:4];
        [enc setBytes:&rp length:sizeof(rp) atIndex:5];
        if (use_rtr_gemm) {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(E, 32u) + 1u, ceil_div(M, 32u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(E, 8u) + 1u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
    }
    barrier();

    // 1b. Zero-Barrier Register-Resident Top-K + Renormalized Softmax
    // Paired concurrently with Shared Expert Gate+Up+SwiGLU so 1-SG topk is hidden across the other 31 cores!
    {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_router_topk_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_router_logits_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_idx_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_w_ offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // 2. Shared expert Gate+Up+SwiGLU -> buf_moe_sh_inter_ (runs concurrently with router top-K!)
    if (has_shared) {
        const bool sw_a16 = q4_pair_aligned16(lw.sh_gate_proj, lw.sh_up_proj);
        QmmParams qp{M, lw.sh_gate_proj.out_dim, lw.sh_gate_proj.in_dim, 0u};
        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_qmv_q4_swiglu_f16x_a16_ : pso_qmv_q4_swiglu_f16x_)];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.w.buffer offset:lw.sh_gate_proj.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.s.buffer offset:lw.sh_gate_proj.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.b.buffer offset:lw.sh_gate_proj.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.w.buffer offset:lw.sh_up_proj.w.offset atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.s.buffer offset:lw.sh_up_proj.s.offset atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.b.buffer offset:lw.sh_up_proj.b.offset atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_inter_ offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I_sh, 8u), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (M <= 8u) {
            const bool use_sw_mr = (M >= 2u && M <= 4u) && ((lw.sh_gate_proj.in_dim & 63u) == 0u) &&
                                   (!is_apple7_ || sw_a16) && (pso_qmv_q4_swiglu_f16x_mr_[M - 2u] != nil);
            if (use_sw_mr) {
                const uint32_t rows_per_tg = (M == 4u || (is_apple7_ && M == 2u)) ? 8u : 4u;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_swiglu_f16x_mr_[M - 2u]];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.w.buffer offset:lw.sh_gate_proj.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.s.buffer offset:lw.sh_gate_proj.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.b.buffer offset:lw.sh_gate_proj.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.w.buffer offset:lw.sh_up_proj.w.offset atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.s.buffer offset:lw.sh_up_proj.s.offset atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.b.buffer offset:lw.sh_up_proj.b.offset atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_inter_ offset:0 atIndex:7];
                [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I_sh, rows_per_tg), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_mma_qmm8_swiglu_f16_a16_ : pso_mma_qmm8_swiglu_f16_)];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.w.buffer offset:lw.sh_gate_proj.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.s.buffer offset:lw.sh_gate_proj.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.b.buffer offset:lw.sh_gate_proj.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.w.buffer offset:lw.sh_up_proj.w.offset atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.s.buffer offset:lw.sh_up_proj.s.offset atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.b.buffer offset:lw.sh_up_proj.b.offset atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_inter_ offset:0 atIndex:7];
                [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I_sh, 16u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            const bool use_sw16 = (M <= 16u || (M >= 25u && M <= 32u));
            const bool use_sw24 = (!use_sw16 && M <= 48u);
            id sw_pso = use_sw16 ? (sw_a16 ? pso_mma_qmm16_swiglu_f16_a16_ : pso_mma_qmm16_swiglu_f16_)
                      : (use_sw24 ? (sw_a16 ? pso_mma_qmm24_swiglu_f16_a16_ : pso_mma_qmm24_swiglu_f16_)
                                  : (sw_a16 ? pso_qmm_q4_swiglu_f16x_a16_ : pso_qmm_q4_swiglu_f16x_));
            [enc setComputePipelineState:(id<MTLComputePipelineState>)sw_pso];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.w.buffer offset:lw.sh_gate_proj.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.s.buffer offset:lw.sh_gate_proj.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_gate_proj.b.buffer offset:lw.sh_gate_proj.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.w.buffer offset:lw.sh_up_proj.w.offset atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.s.buffer offset:lw.sh_up_proj.s.offset atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_up_proj.b.buffer offset:lw.sh_up_proj.b.offset atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_inter_ offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            if (use_sw16) {
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I_sh, 8u), ceil_div(M, 16u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (use_sw24) {
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I_sh, 8u), ceil_div(M, 24u), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I_sh, 32u), ceil_div(M, 64u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
    }
    barrier();

    const uint32_t gu_w_stride  = I_exp * (H >> 3);
    const uint32_t gu_sb_stride = I_exp * (H >> 6);
    const uint32_t dn_w_stride  = H * (I_exp >> 3);
    const uint32_t dn_sb_stride = H * (I_exp >> 6);

    const bool use_pager = (moe_pager_ != nullptr && lw.moe_layer_idx >= 0 && paged_cb_ != nil && paged_enc_ != nil);

    if (use_pager) {
        // Strata-style SSD-Paged Execution:
        // Flush Router (+ Shared SwiGLU, and for prefill: token grouping + Shared Down),
        // resolve cold experts from SSD in parallel into pinned Metal arena, then open a new
        // command buffer that runs this layer's MoE MLP AND chains into layer L+1 Attn/Router!
        const MoeArenaLayout& al = moe_pager_->layout();
        id<MTLBuffer> arena = (id<MTLBuffer>)moe_pager_->arena_buffer();

        if (M > 8u) {
            MoeExecParams ep_grp{M, H, I_exp, K_top, E, I_sh, 0u, 0u, has_shared ? 1u : 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_group_tokens_];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_idx_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_w_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_exp_offsets_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_sorted_tok_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_sorted_w_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_inv_perm_ offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_tile_meta_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_indirect_args_ offset:0 atIndex:7];
            [enc setBytes:&ep_grp length:sizeof(ep_grp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (has_shared) {
                encode_qmm_q4_f16x(enc, lw.sh_down_proj, buf_moe_sh_inter_, 0, buf_moe_sh_out_, 0, M, /*add_res=*/false);
            }
            barrier();
        }

        // Flush router command buffer so CPU can read buf_moe_topk_idx_
        {
            id<MTLCommandBuffer> cb_cur = (id<MTLCommandBuffer>)paged_cb_;
            [enc endEncoding];
            [cb_cur commit];
            [cb_cur waitUntilCompleted];
            if (cb_cur.error) {
                throw std::runtime_error(std::string("Metal paged-MoE router error: ") +
                                         [[cb_cur.error localizedDescription] UTF8String]);
            }
        }

        const uint32_t* topk_ptr = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_moe_topk_idx_ contents]);

        if (M <= 8u) {
            uint32_t* slot_ptr = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_moe_slot_idx_ contents]);
            moe_pager_->resolve_decode(lw.moe_layer_idx, topk_ptr, M * K_top, slot_ptr);

            id<MTLCommandBuffer> cb_next = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            enc = [cb_next computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            paged_cb_ = cb_next;
            paged_enc_ = enc;

            MoeExecParams ep_gu{M, I_exp, H, K_top, E, I_sh, al.w_slot_u32, al.sb_slot_u16, has_shared ? 1u : 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_qmv_swiglu_f16_];
            [enc setBuffer:arena offset:al.off_gw atIndex:0];
            [enc setBuffer:arena offset:al.off_gs atIndex:1];
            [enc setBuffer:arena offset:al.off_gb atIndex:2];
            [enc setBuffer:arena offset:al.off_uw atIndex:3];
            [enc setBuffer:arena offset:al.off_us atIndex:4];
            [enc setBuffer:arena offset:al.off_ub atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_slot_idx_ offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_inter_ offset:0 atIndex:8];
            [enc setBytes:&ep_gu length:sizeof(ep_gu) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I_exp, 8u), K_top, M)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();

            MoeExecParams ep_dn{M, H, I_exp, K_top, E, I_sh, al.w_slot_u32, al.sb_slot_u16, has_shared ? 1u : 0u, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_qmv_down_acc_f16_];
            [enc setBuffer:arena offset:al.off_dw atIndex:0];
            [enc setBuffer:arena offset:al.off_ds atIndex:1];
            [enc setBuffer:arena offset:al.off_db atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_inter_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_slot_idx_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_w_ offset:0 atIndex:5];
            if (has_shared) {
                [enc setBuffer:(id<MTLBuffer>)lw.sh_down_proj.w.buffer offset:lw.sh_down_proj.w.offset atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_down_proj.s.buffer offset:lw.sh_down_proj.s.offset atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)lw.sh_down_proj.b.buffer offset:lw.sh_down_proj.b.offset atIndex:8];
            } else {
                [enc setBuffer:arena offset:al.off_dw atIndex:6];
                [enc setBuffer:arena offset:al.off_ds atIndex:7];
                [enc setBuffer:arena offset:al.off_db atIndex:8];
            }
            [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_inter_ offset:0 atIndex:9];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_gate_ offset:0 atIndex:10];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:11];
            [enc setBytes:&ep_dn length:sizeof(ep_dn) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 8u), M, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();
        } else {
            auto waves = moe_pager_->plan_prefill_waves(topk_ptr, M * K_top);
            uint32_t* e2s_ptr = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_moe_exp_to_slot_ contents]);
            MoeExecParams ep_gu{M, I_exp, H, K_top, E, I_sh, al.w_slot_u32, al.sb_slot_u16, has_shared ? 1u : 0u, 0u};
            MoeExecParams ep_dn{M, H, I_exp, K_top, E, I_sh, al.w_slot_u32, al.sb_slot_u16, has_shared ? 1u : 0u, 0u};

            id<MTLCommandBuffer> cb_wave = nil;
            for (size_t wi = 0; wi < waves.size(); ++wi) {
                const bool is_last_wave = (wi + 1u == waves.size());
                moe_pager_->load_prefill_wave(lw.moe_layer_idx, waves[wi], e2s_ptr, is_last_wave);

                cb_wave = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                enc = [cb_wave computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_grouped_swiglu_f16_];
                [enc setBuffer:arena offset:al.off_gw atIndex:0];
                [enc setBuffer:arena offset:al.off_gs atIndex:1];
                [enc setBuffer:arena offset:al.off_gb atIndex:2];
                [enc setBuffer:arena offset:al.off_uw atIndex:3];
                [enc setBuffer:arena offset:al.off_us atIndex:4];
                [enc setBuffer:arena offset:al.off_ub atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_exp_offsets_ offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_sorted_tok_ offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_exp_to_slot_ offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_inter_ offset:0 atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_tile_meta_ offset:0 atIndex:11];
                [enc setBytes:&ep_gu length:sizeof(ep_gu) atIndex:12];
                [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_indirect_args_
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_grouped_down_f16_];
                [enc setBuffer:arena offset:al.off_dw atIndex:0];
                [enc setBuffer:arena offset:al.off_ds atIndex:1];
                [enc setBuffer:arena offset:al.off_db atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_inter_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_exp_offsets_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_sorted_w_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_exp_to_slot_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_out_sorted_ offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)buf_moe_tile_meta_ offset:0 atIndex:8];
                [enc setBytes:&ep_dn length:sizeof(ep_dn) atIndex:9];
                [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_indirect_args_
                                       indirectBufferOffset:12
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                if (!is_last_wave) {
                    [enc endEncoding];
                    [cb_wave commit];
                    [cb_wave waitUntilCompleted];
                    if (cb_wave.error) {
                        throw std::runtime_error(std::string("Metal paged-MoE prefill wave error: ") +
                                                 [[cb_wave.error localizedDescription] UTF8String]);
                    }
                }
            }
            if (!cb_wave) {
                cb_wave = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                enc = [cb_wave computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            paged_cb_ = cb_wave;
            paged_enc_ = enc;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_scatter_add_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_out_sorted_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_inv_perm_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_out_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_gate_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:4];
            [enc setBytes:&ep_dn length:sizeof(ep_dn) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 256u), M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    } else if (M <= 8u) {
        // 3a. Decode / Verify (M <= 8): Fused Indexed Routed SwiGLU -> Fused Routed+Shared Down+ResidualAdd
        MoeExecParams ep_gu{M, I_exp, H, K_top, E, I_sh, gu_w_stride, gu_sb_stride, has_shared ? 1u : 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_qmv_swiglu_f16_];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_gate.w.buffer offset:lw.exps_gate.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_gate.s.buffer offset:lw.exps_gate.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_gate.b.buffer offset:lw.exps_gate.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_up.w.buffer   offset:lw.exps_up.w.offset   atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_up.s.buffer   offset:lw.exps_up.s.offset   atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_up.b.buffer   offset:lw.exps_up.b.offset   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_idx_ offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_inter_ offset:0 atIndex:8];
        [enc setBytes:&ep_gu length:sizeof(ep_gu) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(I_exp, 8u), K_top, M)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();

        MoeExecParams ep_dn{M, H, I_exp, K_top, E, I_sh, dn_w_stride, dn_sb_stride, has_shared ? 1u : 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_qmv_down_acc_f16_];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_down.w.buffer offset:lw.exps_down.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_down.s.buffer offset:lw.exps_down.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_down.b.buffer offset:lw.exps_down.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_inter_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_idx_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_w_ offset:0 atIndex:5];
        if (has_shared) {
            [enc setBuffer:(id<MTLBuffer>)lw.sh_down_proj.w.buffer offset:lw.sh_down_proj.w.offset atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_down_proj.s.buffer offset:lw.sh_down_proj.s.offset atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)lw.sh_down_proj.b.buffer offset:lw.sh_down_proj.b.offset atIndex:8];
        } else {
            [enc setBuffer:(id<MTLBuffer>)lw.exps_down.w.buffer offset:lw.exps_down.w.offset atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)lw.exps_down.s.buffer offset:lw.exps_down.s.offset atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)lw.exps_down.b.buffer offset:lw.exps_down.b.offset atIndex:8];
        }
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_inter_ offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_gate_ offset:0 atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:11];
        [enc setBytes:&ep_dn length:sizeof(ep_dn) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 8u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();
    } else {
        // 3b. Prefill / Wide-DAG (M >= 9): GPU 32-tok Worklist + Indirect BM32xBN32 AMX Grouped SwiGLU/Down -> Gather-Add
        MoeExecParams ep_grp{M, H, I_exp, K_top, E, I_sh, 0u, 0u, has_shared ? 1u : 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_group_tokens_];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_idx_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_topk_w_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_exp_offsets_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sorted_tok_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sorted_w_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_inv_perm_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_tile_meta_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_indirect_args_ offset:0 atIndex:7];
        [enc setBytes:&ep_grp length:sizeof(ep_grp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Shared expert down_proj runs concurrently with token grouping!
        if (has_shared) {
            encode_qmm_q4_f16x(enc, lw.sh_down_proj, buf_moe_sh_inter_, 0, buf_moe_sh_out_, 0, M, /*add_res=*/false);
        }
        barrier();

        MoeExecParams ep_gu{M, I_exp, H, K_top, E, I_sh, gu_w_stride, gu_sb_stride, has_shared ? 1u : 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_grouped_swiglu_f16_];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_gate.w.buffer offset:lw.exps_gate.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_gate.s.buffer offset:lw.exps_gate.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_gate.b.buffer offset:lw.exps_gate.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_up.w.buffer   offset:lw.exps_up.w.offset   atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_up.s.buffer   offset:lw.exps_up.s.offset   atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_up.b.buffer   offset:lw.exps_up.b.offset   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_exp_offsets_ offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sorted_tok_ offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_identity_slots_ offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_inter_ offset:0 atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_tile_meta_ offset:0 atIndex:11];
        [enc setBytes:&ep_gu length:sizeof(ep_gu) atIndex:12];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_indirect_args_
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        MoeExecParams ep_dn{M, H, I_exp, K_top, E, I_sh, dn_w_stride, dn_sb_stride, has_shared ? 1u : 0u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_grouped_down_f16_];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_down.w.buffer offset:lw.exps_down.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_down.s.buffer offset:lw.exps_down.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.exps_down.b.buffer offset:lw.exps_down.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_inter_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_exp_offsets_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sorted_w_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_identity_slots_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_out_sorted_ offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_tile_meta_ offset:0 atIndex:8];
        [enc setBytes:&ep_dn length:sizeof(ep_dn) atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_indirect_args_
                               indirectBufferOffset:12
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_moe_scatter_add_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_out_sorted_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_inv_perm_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_out_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_moe_sh_gate_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:4];
        [enc setBytes:&ep_dn length:sizeof(ep_dn) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, 256u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    if (next_norm != nullptr) {
        NormParams np{M, H, rms_eps_};
        if (dual_out_f32 != nil) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)next_norm->buffer offset:next_norm->offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:4];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)next_norm->buffer offset:next_norm->offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }
}

void Qwen38Model::encode_mlp_q4(id enc_id, const LayerWeights& lw, uint32_t M,
                                const TensorView* next_norm, id dual_out_f32, size_t hid_off) {
    if (lw.is_moe) {
        encode_moe_q4(enc_id, lw, M, next_norm, dual_out_f32, hid_off);
        return;
    }
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // Single-Copy ANE 4-bit (model.hwx: hf4 / lut4) Native BF16-AMX MLP Path (4.0 bpw, 0 duplicate GPU weight pages!)
    if (lw.ane_share_idx >= 0 && ane_share_ && ane_share_->has_layer(lw.ane_share_idx)) {
        const AneShareLayer& sl = ane_share_->layer(lw.ane_share_idx);
        const uint32_t tgx_gu_m1 = ceil_div(sl.intermediate_size / 8u, 4u);
        const uint32_t tgx_gu_m8 = (ane_share_->group_rows() == 32u)
            ? (sl.intermediate_size / 32u)
            : (sl.intermediate_size / 16u);
        const uint32_t tgx_dn_sk = 16u * ceil_div(sl.hidden_size / 128u, 4u);
        const uint32_t n_q_down  = 2u * sl.n_subblocks;
        const uint32_t sk_down   = (M == 1u) ? n_q_down : std::min<uint32_t>(n_q_down, 4u);

        if (M == 1u) {
            AneShareParams ap = make_ane_share_params(sl, 1u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_m1_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_m1_sk_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (next_norm != nullptr) {
                encode_sk_reduce_norm_mt(enc, buf_sk_part_, buf_hidden_, hid_off, *next_norm, dual_out_f32, buf_normed_,
                                         1u, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), sk_down);
                return;
            } else {
                QmmSkParams sp{1u, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:1];
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        if (M <= 8u) {
            AneShareParams ap = make_ane_share_params(sl, M);
            // AMX swiglu_bf16 + KS=4 down_sk4_bf16 beats scalar m4 by -5.16 ms even at M=4 (23.07 vs 28.23 ms)!
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_bf16_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            // KS=4 (128 thr, 4 KB SRAM): 0% SG tail waste on DK=2176!
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_sk4_bf16_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (next_norm != nullptr) {
                encode_sk_reduce_norm_mt(enc, buf_sk_part_, buf_hidden_, hid_off, *next_norm, dual_out_f32, buf_normed_,
                                         M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), sk_down);
                return;
            } else {
                QmmSkParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:1];
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        // Mid-batch (9 <= M <= 48) register-direct single-pass AMX (BM=16 / BM=24):
        // Reads single-copy model.hwx strictly ONCE without sB SRAM round-trip; M=49..160 routes to tiled32!
        if (M <= 48u && pso_ane_hf4_swiglu_m16_bf16_ != nil && pso_ane_hf4_down_m16_sk4_bf16_ != nil &&
            static_cast<size_t>(sk_down) * M * hidden_size_ * sizeof(float) <= [(id<MTLBuffer>)buf_mlp_up_ length]) {
            AneShareParams ap = make_ane_share_params(sl, M);
            const bool use_m16 = (ceil_div(M, 16u) * 403u < ceil_div(M, 24u) * 595u);
            const uint32_t bm  = use_m16 ? 16u : 24u;
            const uint32_t m_tiles = ceil_div(M, bm);
            id pso_gu = use_m16 ? pso_ane_hf4_swiglu_m16_bf16_   : pso_ane_hf4_swiglu_m24_bf16_;
            id pso_dn = use_m16 ? pso_ane_hf4_down_m16_sk4_bf16_ : pso_ane_hf4_down_m24_sk4_bf16_;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dn];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, m_tiles, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkNormParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down, rms_eps_};
            if (next_norm != nullptr) {
                if (dual_out_f32 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_dual_norm_f16_];
                    [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)next_norm->buffer offset:next_norm->offset atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_dual_norm_f16_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_norm_f16_];
                    [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)next_norm->buffer offset:next_norm->offset atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_norm_f16_, 1024u), 1, 1)];
                }
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:1];
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }

        // Mid-batch / Co-Exec (M <= 160): Single-pass fused BM=32 double-buffered SwiGLU + Split-K down_proj!
        // Reads MLP weights strictly ONCE (eliminating the 2x weight-read cliff at M=9..16) and uses buf_normed_
        // already populated in FP16 by the preceding layer/post_attn RMSNorm!
        if (M <= 160u && pso_ane_hf4_swiglu_tiled32_ != nil && pso_ane_hf4_down_tiled32_sk_ != nil) {
            AneShareParams ap = make_ane_share_params(sl, M);
            const uint32_t m_tiles  = ceil_div(M, 32u);
            const uint32_t tgx_gu32 = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 4u);
            const uint32_t tgx_dn32 = 16u * ceil_div(sl.hidden_size / 128u, 4u);
            const uint32_t n_q      = 2u * sl.n_subblocks;
            const uint32_t want_sk  = (M <= 64u) ? 4u : 2u;
            const size_t part_cap   = [(id<MTLBuffer>)buf_mlp_up_ length];
            uint32_t sk = 1u;
            for (uint32_t cand : {want_sk, 2u, 1u}) {
                if (cand <= n_q && (n_q % cand == 0u) &&
                    static_cast<size_t>(cand) * M * hidden_size_ * sizeof(float) <= part_cap) {
                    sk = cand;
                    break;
                }
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_tiled32_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu32, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_tiled32_sk_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn32, m_tiles, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkNormParams sp{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk, rms_eps_};
            if (next_norm != nullptr) {
                if (dual_out_f32 != nil) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_dual_norm_f16_];
                    [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)next_norm->buffer offset:next_norm->offset atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)dual_out_f32 offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_dual_norm_f16_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_norm_f16_];
                    [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)next_norm->buffer offset:next_norm->offset atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_mma_sk_reduce_norm_f16_, 1024u), 1, 1)];
                }
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
                [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:1];
                [enc setBytes:&sp length:sizeof(QmmSkParams) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(M * static_cast<uint32_t>(hidden_size_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            return;
        }
        // Large GPU-only chunks (M > 160): BM=64, BN=64 tiled hf4 directly from single-copy model.hwx!
        AneShareParams ap = make_ane_share_params(sl, M);
        const uint32_t m_tiles = ceil_div(M, 64u);
        const uint32_t tgx_tiled_gu = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 8u);
        const uint32_t tgx_tiled_dn = 16u * ceil_div(sl.hidden_size / 128u, 8u);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_gateup_];
        [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_gu, m_tiles, 2u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        // Write FP16 SwiGLU into dead buf_normed_ (strictly disjoint from FP32 buf_mlp_gate_ -> zero TG race!)
        uint32_t n_elem = M * static_cast<uint32_t>(intermediate_size_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_swiglu_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBytes:&n_elem length:sizeof(n_elem) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_down_];
        [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:hid_off atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_dn, m_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
        return;
    }

    const bool sw_a16 = q4_pair_aligned16(lw.gate_proj, lw.up_proj);
    if (M == 1u) {
        // End-to-end FP16-X M=1 MLP (aligned uint4 SwiGLU -> fused Split-K down_proj + next RMSNorm)
        QmmParams qp{1u, lw.gate_proj.out_dim, lw.gate_proj.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_qmv_q4_swiglu_f16x_a16_ : pso_qmv_q4_swiglu_f16x_)];
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.w.buffer offset:lw.gate_proj.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.s.buffer offset:lw.gate_proj.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.b.buffer offset:lw.gate_proj.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.w.buffer offset:lw.up_proj.w.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.s.buffer offset:lw.up_proj.s.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.b.buffer offset:lw.up_proj.b.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:7];
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        barrier();
        if (next_norm != nullptr && lw.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.down_proj.in_dim >= 6144u) {
            if (dual_out_f32 != nil) {
                encode_qmm_q4_f16x_and_dual_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u,
                                                 *next_norm, dual_out_f32, buf_normed_);
            } else {
                encode_qmm_q4_f16x_and_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u, *next_norm, buf_normed_);
            }
        } else {
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, 1u, true);
            barrier();
        }
        return;
    } else if (M <= 8u) {
        // End-to-end FP16-X decode MLP:
        //   - M = 2..4 (aligned K%64==0): register-direct coalesced QMV-MR SwiGLU (~446-487 GB/s vs ~395 GB/s mma_qmm8!)
        //   - M = 5..8 (or unaligned): mma_qmm8_swiglu_f16 -> FP16 Split-K down_proj
        QmmParams qp{M, lw.gate_proj.out_dim, lw.gate_proj.in_dim, 0u};
        const bool use_sw_mr = (M >= 2u && M <= 4u) &&
                               ((lw.gate_proj.in_dim & 63u) == 0u) &&
                               (!is_apple7_ || sw_a16) &&
                               (pso_qmv_q4_swiglu_f16x_mr_[M - 2u] != nil);
        if (use_sw_mr) {
            const uint32_t rows_per_tg = (M == 4u || (is_apple7_ && M == 2u)) ? 8u : 4u;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_swiglu_f16x_mr_[M - 2u]];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.w.buffer offset:lw.gate_proj.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.s.buffer offset:lw.gate_proj.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.b.buffer offset:lw.gate_proj.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.w.buffer offset:lw.up_proj.w.offset atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.s.buffer offset:lw.up_proj.s.offset atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.b.buffer offset:lw.up_proj.b.offset atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, rows_per_tg), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_mma_qmm8_swiglu_f16_a16_ : pso_mma_qmm8_swiglu_f16_)];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.w.buffer offset:lw.gate_proj.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.s.buffer offset:lw.gate_proj.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.b.buffer offset:lw.gate_proj.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.w.buffer offset:lw.up_proj.w.offset atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.s.buffer offset:lw.up_proj.s.offset atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.b.buffer offset:lw.up_proj.b.offset atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:7];
            [enc setBytes:&qp length:sizeof(qp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 16u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();
        if (next_norm != nullptr && lw.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.down_proj.in_dim >= 6144u) {
            if (dual_out_f32 != nil) {
                encode_qmm_q4_f16x_and_dual_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M,
                                                 *next_norm, dual_out_f32, buf_normed_);
            } else {
                encode_qmm_q4_f16x_and_norm(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, *next_norm, buf_normed_);
            }
        } else {
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, true);
            barrier();
        }
        return;
    } else {
        // Apple10 (M5 Max NAX) 2-pass Q4->FP16 + 128x64x4 device-tensor NAX SwiGLU (~50 TFLOPS vs 26 TFLOPS 1-pass!)
        const uint64_t gu_nk = static_cast<uint64_t>(lw.gate_proj.out_dim) * static_cast<uint64_t>(lw.gate_proj.in_dim);
        if (ctx_.is_apple10_m5() && metal4_mpp_2pass_active_ && M >= 128u &&
            (lw.gate_proj.in_dim & 63u) == 0u && lw.gate_proj.out_dim >= 1024u &&
            buf_mpp_wh_ != nil && buf_mpp_up_f16_ != nil && gu_nk <= mpp_wh_cap_elems_ &&
            pso_qmm_mpp_f16_128_out16_ != nil && pso_qmm_silu_mul_f16_ != nil) {
            struct Q4DeqMppParams { uint32_t N, K; };
            struct QmmMppArgs { int32_t M, N, K, swap_xy; };
            const Q4DeqMppParams dp{lw.gate_proj.out_dim, lw.gate_proj.in_dim};
            const uint32_t gx = ceil_div(lw.gate_proj.out_dim, 64u);
            const uint32_t gy = ceil_div(M, 128u);
            const uint32_t m_pad = gy * 128u;
            const uint64_t need_x = static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(lw.gate_proj.in_dim) * 2ull;
            const uint64_t need_y = static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(lw.gate_proj.out_dim) * 2ull;
            const bool can_pad_m = (m_pad > M) &&
                                   (need_x <= static_cast<uint64_t>([(id<MTLBuffer>)buf_normed_ length])) &&
                                   (need_y <= static_cast<uint64_t>([(id<MTLBuffer>)buf_mlp_gate_ length])) &&
                                   (need_y <= static_cast<uint64_t>([(id<MTLBuffer>)buf_mpp_up_f16_ length]));
            const uint32_t eff_m = can_pad_m ? m_pad : M;
            const QmmMppArgs ma{static_cast<int32_t>(eff_m), static_cast<int32_t>(lw.gate_proj.out_dim),
                                static_cast<int32_t>(lw.gate_proj.in_dim),
                                (gu_nk >= (32ull << 20) && gy >= 2u && gx >= 4u) ? 2 : 0};
            id pso_deq_g = (q4_is_aligned16(lw.gate_proj) && pso_q4_g64_to_f16_a16_ != nil) ? pso_q4_g64_to_f16_a16_ : pso_q4_g64_to_f16_;
            id pso_deq_u = (q4_is_aligned16(lw.up_proj)   && pso_q4_g64_to_f16_a16_ != nil) ? pso_q4_g64_to_f16_a16_ : pso_q4_g64_to_f16_;
            // Gate: dequant -> 128x64x4 NAX -> FP16 buf_mlp_gate_
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_deq_g];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.w.buffer offset:lw.gate_proj.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.s.buffer offset:lw.gate_proj.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.b.buffer offset:lw.gate_proj.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mpp_wh_ offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(lw.gate_proj.in_dim >> 4, lw.gate_proj.out_dim, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            barrier();
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_mpp_f16_128_out16_];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mpp_wh_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
            [enc setBytes:&ma length:sizeof(ma) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
            // Up: dequant -> 128x64x4 NAX -> FP16 buf_mpp_up_f16_
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_deq_u];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.w.buffer offset:lw.up_proj.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.s.buffer offset:lw.up_proj.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.up_proj.b.buffer offset:lw.up_proj.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mpp_wh_ offset:0 atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(lw.up_proj.in_dim >> 4, lw.up_proj.out_dim, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            barrier();
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_mpp_f16_128_out16_];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mpp_wh_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mpp_up_f16_ offset:0 atIndex:2];
            [enc setBytes:&ma length:sizeof(ma) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
            // In-place FP16 SwiGLU: buf_mlp_gate_ = silu(buf_mlp_gate_) * buf_mpp_up_f16_
            const uint32_t ne = M * lw.gate_proj.out_dim;
            const uint32_t n4 = (ne + 3u) >> 2;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_silu_mul_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mpp_up_f16_ offset:0 atIndex:1];
            [enc setBytes:&ne length:sizeof(ne) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n4, 256u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            // Down: automatically uses 2-pass 128x64x4_acc NAX!
            encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, true);
            barrier();
            return;
        }
        // Single-pass fused FP16-X Gate+Up+SwiGLU -> FP16 buf_mlp_gate_:
        //   - M = 9..16 & 25..32: mma_qmm16_q4_g64_swiglu_f16 (BM=16, KS=8, reads W strictly ONCE for M<=16!)
        //   - M = 17..24 & 33..48: mma_qmm24_q4_g64_swiglu_f16 (BM=24, KS=8, reads W strictly ONCE for M<=24!)
        //   - M >= 49: qmm_q4_g64_swiglu_f16x (BM=64, BN=32 double-buffered peak TFLOPS!)
        QmmParams qp{M, lw.gate_proj.out_dim, lw.gate_proj.in_dim, 0u};
        const bool use_sw16 = (M <= 16u || (M >= 25u && M <= 32u));
        const bool use_sw24 = (!use_sw16 && M <= 48u);
        id sw_pso = use_sw16 ? (sw_a16 ? pso_mma_qmm16_swiglu_f16_a16_ : pso_mma_qmm16_swiglu_f16_)
                  : (use_sw24 ? (sw_a16 ? pso_mma_qmm24_swiglu_f16_a16_ : pso_mma_qmm24_swiglu_f16_)
                              : (sw_a16 ? pso_qmm_q4_swiglu_f16x_a16_ : pso_qmm_q4_swiglu_f16x_));
        [enc setComputePipelineState:(id<MTLComputePipelineState>)sw_pso];
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.w.buffer offset:lw.gate_proj.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.s.buffer offset:lw.gate_proj.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.b.buffer offset:lw.gate_proj.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.w.buffer offset:lw.up_proj.w.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.s.buffer offset:lw.up_proj.s.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.b.buffer offset:lw.up_proj.b.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:7];
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        if (use_sw16) {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 8u), ceil_div(M, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (use_sw24) {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 8u), ceil_div(M, 24u), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 32u), ceil_div(M, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();

        encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, buf_hidden_, hid_off, M, true);
        barrier();
        return;
    }
}

void Qwen38Model::encode_unified_attn(
    id enc_id, id q_buf, id k_cache, id v_cache, id k_sb, id v_sb,
    id z_gate, id out_buf, uint32_t Q_batch, int start_pos, uint32_t kv_len,
    bool is_mtp, bool is_tree, bool use_tree_buf,
    bool use_quest, uint32_t quest_budget_pages,
    uint32_t win_sink, uint32_t win_size, bool out_f16,
    int paged_layer_idx
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool is_paged = (paged_layer_idx >= 0);
    const uint32_t Hq  = static_cast<uint32_t>(num_heads_);
    const uint32_t Hkv = static_cast<uint32_t>(num_kv_heads_);
    const uint32_t D   = static_cast<uint32_t>(head_dim_);
    const uint32_t gqa = Hq / std::max(1u, Hkv);
    const uint32_t q_rows = Q_batch * gqa;
    // Register-direct 1Q x 4D paged FlashDecoding (D=256, 128 thr, 0 sKV, 4 TGs/core):
    // Beats m1_reg, p1_2d, and p1_2d_bq48 across ALL decode/verify sizes M = 1..8 (q_rows <= 48)!
    const bool use_reg4d  = (!is_mtp && is_paged && D == 256u && win_size == 0u &&
                             Q_batch <= 8u && q_rows <= 48u && pso_unified_attn_p1_reg4d_[0] != nil);
    id pso_reg4d = nil;
    uint32_t bq_reg4d = 24u;
    if (use_reg4d) {
        if (q_rows <= 8u)       { pso_reg4d = pso_unified_attn_p1_reg4d_[0]; bq_reg4d = 8u;  }
        else if (q_rows <= 16u) { pso_reg4d = pso_unified_attn_p1_reg4d_[1]; bq_reg4d = 16u; }
        else if (q_rows <= 24u) { pso_reg4d = pso_unified_attn_p1_reg4d_[2]; bq_reg4d = 24u; }
        else if (q_rows <= 32u) { pso_reg4d = pso_unified_attn_p1_reg4d_[1]; bq_reg4d = 16u; } // 2x BQ=16 (23.5 ms vs 39.7 ms!)
        else                    { pso_reg4d = pso_unified_attn_p1_reg4d_[2]; bq_reg4d = 24u; } // 2x BQ=24 (M=6..8, full FP32 O_acc!)
    }
    id pso_p1_bq48   = is_mtp ? pso_mtp_unified_attn_p1_2d_bq48_ : pso_unified_attn_p1_2d_bq48_;
    id pso_p1_2d     = is_mtp ? pso_mtp_unified_attn_p1_2d_      : pso_unified_attn_p1_2d_;
    id pso_p1_m1_reg = is_mtp ? pso_mtp_unified_attn_p1_m1_reg_  : pso_unified_attn_p1_m1_reg_;
    const bool use_bq48   = (!use_reg4d && D == 256u && q_rows > 24u && pso_p1_bq48 != nil &&
                             [(id<MTLComputePipelineState>)pso_p1_bq48 maxTotalThreadsPerThreadgroup] >= 384u);
    const bool use_m1_reg = (!use_reg4d && !use_bq48 && D == 256u && Q_batch == 1u && pso_p1_m1_reg != nil);
    const bool use_2d     = (!use_reg4d && !use_bq48 && !use_m1_reg && D == 256u && q_rows > 8u && pso_p1_2d != nil);
    const uint32_t BQ     = use_reg4d ? bq_reg4d : (use_bq48 ? 48u : (use_m1_reg ? 8u : ((D == 256u) ? 24u : 16u)));
    const uint32_t tg_p1  = use_reg4d ? 128u : (use_bq48 ? 384u : (use_2d ? 192u : 128u));
    const uint32_t qm     = kv_bits_to_quant_mode(is_mtp ? mtp_kv_bits_ : kv_bits_);

    uint32_t eff_kv_for_split = use_quest
        ? std::min(kv_len, quest_budget_pages * QUEST_PAGE_SIZE)
        : ((win_size > 0u) ? std::min(kv_len, win_sink + win_size + Q_batch) : kv_len);
    const uint32_t splits = choose_split_kv(
        eff_kv_for_split, Q_batch, Hq, Hkv, D, qm,
        static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
        ctx_.estimated_bandwidth_gbs(),
        static_cast<uint32_t>(max_split_slots_),
        BQ);

    uint32_t dag_local[16 * 8] = {};
    uint32_t min_qp = static_cast<uint32_t>(start_pos);
    uint32_t max_qp = (kv_len > 0u) ? (kv_len - 1u) : 0u;
    if (is_tree) {
        if (use_tree_buf) {
            min_qp = cur_tree_.mask_base_pos;
            max_qp = (kv_len > 0u) ? (kv_len - 1u) : 0u;
        } else {
            fill_dag_masks_from_tree(cur_tree_, dag_local, min_qp, max_qp);
        }
    } else {
        min_qp = static_cast<uint32_t>(start_pos);
        max_qp = static_cast<uint32_t>(start_pos) + Q_batch - 1u;
    }

    uint32_t flags = 0u;
    if (z_gate != nil) flags |= UATTN_FLAG_HAS_GATE;
    if (out_f16)       flags |= UATTN_FLAG_OUT_F16;
    if (use_quest)     flags |= UATTN_FLAG_PAGE_COUNTS;

    UnifiedAttnParams up{};
    up.Q_batch           = Q_batch;
    up.kv_len            = kv_len;
    up.q_start_pos       = static_cast<uint32_t>(start_pos);
    up.num_splits        = splits;
    up.scale_log2        = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;
    up.window_size       = win_size;
    up.sink_tokens       = win_sink;
    up.ring_capacity     = 0u;
    up.mask_mode         = is_tree ? 1u : 0u;
    up.mask_base_pos     = is_tree ? cur_tree_.mask_base_pos : static_cast<uint32_t>(start_pos);
    up.min_q_pos         = min_qp;
    up.max_q_pos         = max_qp;
    up.use_page_table    = is_paged ? (use_quest ? 3u : 2u) : (use_quest ? 1u : 0u);
    up.num_active_pages  = use_quest ? quest_budget_pages : 0u;
    up.page_table_stride = use_quest ? QUEST_MAX_ACTIVE_PAGES : 0u;
    up.num_q_heads       = Hq;
    up.num_kv_heads      = Hkv;
    up.head_dim          = D;
    up.flags             = flags;
    up.pad0              = 0u;

    id pso_p1 = use_reg4d ? pso_reg4d
              : (use_bq48 ? pso_p1_bq48
                          : (use_m1_reg ? pso_p1_m1_reg
                                        : (use_2d ? pso_p1_2d : (is_mtp ? pso_mtp_unified_attn_p1_ : pso_unified_attn_p1_))));
    id pso_p2 = is_mtp ? pso_mtp_unified_attn_p2_ : pso_unified_attn_p2_;

    if (is_paged) {
        use_kv_slab_resources(enc, paged_layer_idx, /*write=*/false);
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_p1];
    [enc setBuffer:(id<MTLBuffer>)q_buf offset:0 atIndex:0];
    if (is_paged) {
        [enc setBuffer:(id<MTLBuffer>)states_[paged_layer_idx].buf_slab_table offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:4];
    } else {
        [enc setBuffer:(id<MTLBuffer>)k_cache offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)v_cache offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)(k_sb ? k_sb : buf_dummy_) offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)(v_sb ? v_sb : buf_dummy_) offset:0 atIndex:4];
    }
    [enc setBuffer:(id<MTLBuffer>)(z_gate ? z_gate : buf_dummy_) offset:0 atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? out_buf : buf_split_o_) offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
    [enc setBytes:&up length:sizeof(up) atIndex:8];
    if (is_tree) {
        if (use_tree_buf) {
            [enc setBuffer:(id<MTLBuffer>)buf_dag_masks_ offset:0 atIndex:9];
        } else {
            [enc setBytes:dag_local length:std::min<uint32_t>(Q_batch, 16u) * 8u * sizeof(uint32_t) atIndex:9];
        }
    } else {
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:9];
    }
    [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_quest_pages_ : buf_dummy_) offset:0 atIndex:10];
    [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_quest_counts_ : buf_dummy_) offset:0 atIndex:11];
    [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:12];
    [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:13];

    const uint32_t n_qtiles = ceil_div(Q_batch * gqa, BQ);
    [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, Hkv, splits)
        threadsPerThreadgroup:MTLSizeMake(tg_p1, 1, 1)];

    if (splits > 1u) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_p2];
        [enc setBuffer:(id<MTLBuffer>)buf_split_o_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_split_m_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)(z_gate ? z_gate : buf_dummy_) offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:3];
        [enc setBytes:&up length:sizeof(up) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Hq, Q_batch, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void Qwen38Model::encode_layer_attn_only(
    id enc_id, int layer_idx, id hid_buf, uint32_t M, int start_pos, bool record_gdn, bool skip_input_norm
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const LayerWeights& lw = layers_[layer_idx];
    const LayerState& st = states_[layer_idx];
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // Input RMSNorm: hid_buf -> buf_normed_ (FP16; skipped when fused into qwen_ane_add_and_rmsnorm_f16!)
    if (!skip_input_norm) {
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)hid_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    if (!lw.is_linear) {
        qmm(lw.q_proj, buf_normed_, 0, buf_qkv_, 0, false);
        qmm(lw.k_proj, buf_normed_, 0, buf_k_,   0, false);
        qmm(lw.v_proj, buf_normed_, 0, buf_v_,   0, false);
        barrier();

        uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
        FullAttnParams fp{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };

        const uint32_t M_pad = (M + 63u) & ~63u;
        const bool use_hier = (M >= HIER_MIN_M) &&
                              (M <= 1024u) &&
                              (head_dim_ == 256) && (start_pos >= 1024) && (num_heads_ % num_kv_heads_ == 0) &&
                              (static_cast<size_t>(M_pad) * num_heads_ * head_dim_ * 2u <= [(id<MTLBuffer>)buf_qkv_conv_ length]) &&
                              (static_cast<size_t>(M) * num_heads_ * head_dim_ * 4u <= [(id<MTLBuffer>)buf_split_o_ length]);
        use_kv_slab_resources(enc, layer_idx, /*write=*/true);
        const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : 0u;
        encode_fa_q_prep(enc, lw.q_norm, fp, use_hier, pos_mode);
        encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil, pos_mode);
        barrier();

        if (use_hier) {
            encode_fa_prefill_hier(enc, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil);
        } else {
            encode_unified_attn(enc, buf_q_, nil, nil, nil, nil,
                                buf_z_, buf_attn_out_, M, start_pos, kv_len,
                                /*is_mtp=*/false, /*is_tree=*/false, /*use_tree_buf=*/false,
                                /*use_quest=*/false, 0u, 0u, 0u, /*out_f16=*/true, /*paged_layer_idx=*/layer_idx);
        }
        barrier();

        qmm(lw.o_proj, buf_attn_out_, 0, hid_buf, 0, true);
        barrier();
        return;
    }

    // Linear attention (GatedDeltaNet) — only called during prefill (record_gdn == false)
    (void)record_gdn;
    id qkv_dst = buf_qkv_;
    id a_dst   = buf_a_;
    id b_dst   = buf_b_;

    qmm(lw.in_proj_qkv, buf_normed_, 0, qkv_dst, 0, false);
    qmm(lw.in_proj_z,   buf_normed_, 0, buf_z_,  0, false);
    if (M >= 1u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_in_proj_ab_f16x_];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.w.buffer offset:lw.in_proj_a.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.s.buffer offset:lw.in_proj_a.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.b.buffer offset:lw.in_proj_a.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.w.buffer offset:lw.in_proj_b.w.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.s.buffer offset:lw.in_proj_b.s.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.b.buffer offset:lw.in_proj_b.b.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_in_proj_ab16_f16x_];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.w.buffer offset:lw.in_proj_a.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.s.buffer offset:lw.in_proj_a.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.b.buffer offset:lw.in_proj_a.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.w.buffer offset:lw.in_proj_b.w.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.s.buffer offset:lw.in_proj_b.s.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.b.buffer offset:lw.in_proj_b.b.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        qmm(lw.in_proj_b,   buf_normed_, 0, b_dst,   0, false);
        qmm(lw.in_proj_a,   buf_normed_, 0, a_dst,   0, false);
    }
    barrier();

    const size_t val_f16_bytes = static_cast<size_t>(M) * lin_num_v_heads_ * lin_head_v_dim_ * sizeof(uint16_t);
    const size_t y_f16_off     = (val_f16_bytes + 255ull) & ~255ull;
    const bool use_gdn_f16     = (M > 8u) &&
                                 (lin_head_k_dim_ == 128 && lin_head_v_dim_ == 128) &&
                                 (y_f16_off + val_f16_bytes <= [(id<MTLBuffer>)buf_qkv_conv_ length]);

    {
        id cs_out = st.conv_state;
        GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                         static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        if (M <= 8u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_fused_];
            [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)cs_out offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
            [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
            [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:11];
            [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:12];
            [enc setBytes:&pp length:sizeof(pp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else {
            // Fused Prefill Conv1d+SiLU + QK-RMSNorm + Gates (FP16 or FP32 intermediate via qwen_gdn_prework_unified)
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_gdn_f16 ? pso_gdn_conv_qknorm_gates_pf_f16_ : pso_gdn_conv_qknorm_gates_pf_)];
            [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
            [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
            [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:11];
            [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:12];
            [enc setBytes:&pp length:sizeof(pp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, ceil_div(M, 8u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            GdnConvParams cp{M, static_cast<uint32_t>(lin_conv_dim_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_conv_upd_];
            [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)cs_out offset:0 atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(lin_conv_dim_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!use_gdn_f16) {
                // FP32 recurrence writes buf_attn_out_ (aliases buf_qkv_ at heap offset 0!)
                barrier();
            }
        }
    }

    {
        const bool use_wy_prefill = use_gdn_f16 && (M >= 128u) &&
                                    (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) &&
                                    (pso_gdn_wy_chunk_factor_ != nil && pso_gdn_wy_chunk_recurrence_ != nil);
        if (use_wy_prefill) {
            const uint32_t num_chunks = ceil_div(M, 64u);
            ensure_gdn_wy_scratch(num_chunks);
            const uint32_t sr_salt = (++gdn_sr_step_) * 0x9E3779B9u ^ (static_cast<uint32_t>(layer_idx) * 0x85EBCA6Bu);
            const GdnWyParams wp{
                M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                num_chunks, sr_salt, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_wy_chunk_factor_];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_W_ atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_Utilde_ atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_M_ atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_decay_ atIndex:8];
            [enc setBytes:&wp length:sizeof(wp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(lin_num_v_heads_), num_chunks, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_wy_chunk_recurrence_];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_W_ atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_Utilde_ atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_M_ atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_decay_ atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
            [enc setBytes:&wp length:sizeof(wp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                  static_cast<uint32_t>(lin_num_v_heads_), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else {
            id ss_out = st.ssm_state;
            GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                            static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                            static_cast<uint32_t>(lin_conv_dim_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_gdn_f16 ? pso_gdn_rec_f16_ : pso_gdn_rec_)];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:5];
            if (use_gdn_f16) [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:6];
            else             [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
            [enc setBytes:&rp length:sizeof(rp) atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)ss_out offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();
        }
    }

    {
        GdnNormParams np{M, static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_head_v_dim_), rms_eps_};
        if (use_gdn_f16) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_in_];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:0];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
        }
        [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.gdn_norm.buffer offset:lw.gdn_norm.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_normed_ offset:0 atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(lin_num_v_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();
    }

    qmm(lw.out_proj, buf_gdn_normed_, 0, hid_buf, 0, true);
    barrier();
}

void Qwen38Model::encode_final_norm_and_mtp(
    id enc_id, id hid_buf, id tok_buf, size_t tok_off, uint32_t M, int start_pos,
    bool compute_logits, bool compute_argmax
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    if (mtp_loaded_) {
        size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(float);
        size_t dst_off = (start_pos > 0) ? row_bytes : 0;
        if (start_pos > 0) {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:0 atIndex:1];
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_];
            [enc setBuffer:(id<MTLBuffer>)hid_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:dst_off atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        size_t last_hid_off = dst_off + static_cast<size_t>(M - 1u) * row_bytes;
        {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:last_hid_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ offset:0 atIndex:1];
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (compute_logits) {
            // High-bandwidth FP16-X M=1 lm_head on prefill finalize
            size_t last_off = static_cast<size_t>(M - 1u) * row_bytes;
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)hid_buf offset:last_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (compute_argmax) {
                QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
                uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_)];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:1];
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
            }
            barrier();
        }
        uint32_t mtp_total = (start_pos == 0) ? (M > 1u ? M - 1u : 0u) : M;
        size_t mtp_tok_base = tok_off + ((start_pos == 0) ? sizeof(int) : 0);
        int mtp_pos_base = (start_pos == 0) ? 0 : (start_pos - 1);
        const size_t base_mrope_off = cur_mrope_off_;
        uint32_t done = 0;
        while (done < mtp_total) {
            uint32_t sub = std::min<uint32_t>(static_cast<uint32_t>(chunk_size_), mtp_total - done);
            if (cur_mrope_buf_ != nil) {
                cur_mrope_off_ = base_mrope_off + static_cast<size_t>(done) * 3u * sizeof(int);
            }
            encode_mtp_kv_prime(enc, tok_buf, mtp_tok_base + static_cast<size_t>(done) * sizeof(int),
                                buf_mtp_in_hid_, static_cast<size_t>(done) * row_bytes,
                                static_cast<int>(sub), mtp_pos_base + static_cast<int>(done));
            barrier();
            done += sub;
        }
        cur_mrope_off_ = base_mrope_off;
        return;
    }

    if (compute_logits) {
        size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        {
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)hid_buf offset:last_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (compute_argmax) {
            QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
            uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_)];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:1];
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
        }
    }
}

void Qwen38Model::encode_ane_tail_mlp(id enc_id, const LayerWeights& lw, id hid_buf, size_t tail_hid_off, uint32_t gm) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
    NormParams np{gm, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    [enc setBuffer:(id<MTLBuffer>)hid_buf offset:tail_hid_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)pan.buffer offset:pan.offset atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(gm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    if (lw.ane_share_idx >= 0 && ane_share_ && ane_share_->has_layer(lw.ane_share_idx)) {
        const AneShareLayer& sl = ane_share_->layer(lw.ane_share_idx);
        const uint32_t tgx_gu_m1 = ceil_div(sl.intermediate_size / 8u, 4u);
        const uint32_t tgx_gu_m8 = (ane_share_->group_rows() == 32u)
            ? (sl.intermediate_size / 32u)
            : (sl.intermediate_size / 16u);
        const uint32_t tgx_dn_sk = 16u * ceil_div(sl.hidden_size / 128u, 4u);
        const uint32_t n_q_down  = 2u * sl.n_subblocks;
        const uint32_t sk_down   = (gm == 1u) ? n_q_down : std::min<uint32_t>(n_q_down, 4u);
        if (gm <= 8u) {
            // Very small tails (1..8): single-pass AMX micro-batch; 9..48 uses m16/m24_bf16; 49..160 uses swiglu_tiled32!
            AneShareParams ap = make_ane_share_params(sl, gm);
            if (gm == 1u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_m1_];
                [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_m1_sk_];
                [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_bf16_];
                [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_sk4_bf16_];
                [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, 1, sk_down)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            }
            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)hid_buf offset:tail_hid_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (gm <= 48u &&
                   pso_ane_hf4_swiglu_m16_bf16_ != nil && pso_ane_hf4_down_m16_sk4_bf16_ != nil &&
                   static_cast<size_t>(sk_down) * gm * hidden_size_ * sizeof(float) <= [(id<MTLBuffer>)buf_mlp_up_ length]) {
            AneShareParams ap = make_ane_share_params(sl, gm);
            const bool use_m16 = (ceil_div(gm, 16u) * 403u < ceil_div(gm, 24u) * 595u);
            const uint32_t bm  = use_m16 ? 16u : 24u;
            const uint32_t m_tiles = ceil_div(gm, bm);
            id pso_gu = use_m16 ? pso_ane_hf4_swiglu_m16_bf16_   : pso_ane_hf4_swiglu_m24_bf16_;
            id pso_dn = use_m16 ? pso_ane_hf4_down_m16_sk4_bf16_ : pso_ane_hf4_down_m24_sk4_bf16_;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gu];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu_m8, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_dn];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn_sk, m_tiles, sk_down)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk_down};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)hid_buf offset:tail_hid_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (gm <= 160u && pso_ane_hf4_swiglu_tiled32_ != nil && pso_ane_hf4_down_tiled32_sk_ != nil) {
            // Co-Exec / Short-Prompt Fused BM=32 double-buffered SwiGLU + Split-K down_proj!
            // Binds buf_mlp_up_ (34 MiB, unused by fused swiglu_tiled32!) as partY -> NEVER buf_sk_part_!
            AneShareParams ap = make_ane_share_params(sl, gm);
            const uint32_t m_tiles  = ceil_div(gm, 32u);
            const uint32_t tgx_gu32 = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 4u);
            const uint32_t tgx_dn32 = 16u * ceil_div(sl.hidden_size / 128u, 4u);
            const uint32_t n_q      = 2u * sl.n_subblocks;
            const uint32_t want_sk  = (gm <= 64u) ? 4u : 2u;
            const size_t part_cap   = [(id<MTLBuffer>)buf_mlp_up_ length];
            uint32_t sk = 1u;
            for (uint32_t cand : {want_sk, 2u, 1u}) {
                if (cand <= n_q && (n_q % cand == 0u) &&
                    static_cast<size_t>(cand) * gm * hidden_size_ * sizeof(float) <= part_cap) {
                    sk = cand;
                    break;
                }
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_swiglu_tiled32_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_gu32, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_down_tiled32_sk_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_dn32, m_tiles, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            QmmSkParams sp{gm, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(intermediate_size_), 1u, sk};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_sk_reduce_];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)hid_buf offset:tail_hid_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(gm * static_cast<uint32_t>(hidden_size_), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            AneShareParams ap = make_ane_share_params(sl, gm);
            const uint32_t m_tiles = ceil_div(gm, 64u);
            const uint32_t tgx_tiled_gu = sl.n_subblocks * ceil_div(sl.sub_size / 8u, 8u);
            const uint32_t tgx_tiled_dn = 16u * ceil_div(sl.hidden_size / 128u, 8u);

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_gateup_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_gu, m_tiles, 2u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            // Write FP16 SwiGLU into dead buf_normed_ (strictly disjoint from FP32 buf_mlp_gate_ -> zero TG race!)
            uint32_t n_elem = gm * static_cast<uint32_t>(intermediate_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_swiglu_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_up_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&n_elem length:sizeof(n_elem) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_elem, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_hf4_tiled_down_];
            [enc setBuffer:(id<MTLBuffer>)sl.hwx_buf offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sl.buf_scales_offs offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)hid_buf offset:tail_hid_off atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgx_tiled_dn, m_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        QmmParams qp{gm, lw.gate_proj.out_dim, lw.gate_proj.in_dim, 0u};
        const bool sw_a16 = q4_pair_aligned16(lw.gate_proj, lw.up_proj);
        const bool tail_sw16 = (gm > 8u) && (gm <= 16u || (gm >= 25u && gm <= 32u));
        const bool tail_sw24 = (gm > 8u) && (!tail_sw16 && gm <= 48u);
        if (gm == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_qmv_q4_swiglu_f16x_a16_ : pso_qmv_q4_swiglu_f16x_)];
        } else if (gm <= 8u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_mma_qmm8_swiglu_f16_a16_ : pso_mma_qmm8_swiglu_f16_)];
        } else if (tail_sw16) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_mma_qmm16_swiglu_f16_a16_ : pso_mma_qmm16_swiglu_f16_)];
        } else if (tail_sw24) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_mma_qmm24_swiglu_f16_a16_ : pso_mma_qmm24_swiglu_f16_)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sw_a16 ? pso_qmm_q4_swiglu_f16x_a16_ : pso_qmm_q4_swiglu_f16x_)];
        }
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.w.buffer offset:lw.gate_proj.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.s.buffer offset:lw.gate_proj.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.gate_proj.b.buffer offset:lw.gate_proj.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.w.buffer offset:lw.up_proj.w.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.s.buffer offset:lw.up_proj.s.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.up_proj.b.buffer offset:lw.up_proj.b.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:7];
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        if (gm == 1u) {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 8u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (gm <= 8u) {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 16u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (tail_sw16) {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 8u), ceil_div(gm, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (tail_sw24) {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 8u), ceil_div(gm, 24u), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(lw.gate_proj.out_dim, 32u), ceil_div(gm, 64u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
        encode_qmm_q4_f16x(enc, lw.down_proj, buf_mlp_gate_, 0, hid_buf, tail_hid_off, gm, true);
    }
}

void Qwen38Model::forward_ane_chunk(const int* tokens, int n_chunk, bool is_last, bool compute_argmax,
                                    const int* pos3d, const float* const* vis_ptrs, int df_capture_from_pos,
                                    const int* prev_pos3d, bool allow_mid_chunk_cancel, int end_rope_delta) {
    // Two-Half Zero-Copy GPU || ANE Pipelined Prefill:
    //   Half A (slot 0, buf_hidden_)     & Half B (slot 1, buf_hidden_alt_)
    //   While GPU runs Attention/GDN + IOSurface pack on half s, ANE runs 64-layer MLP on half (1 - s)!
    const int blk = ane_->block_rows(); // 256 or 32
    const int ane_max_half = ane_->active_subs() * blk; // 512
    const int n_pieces = ane_->num_pieces();
    const int single_tail_max = 64; // <= 64 GPU tail rows absorbed onto Half B ONLY (keeps Half A exact 256/512!)
    const int gpu_cores = ctx_.estimated_gpu_cores();
    const bool has_full_ane_share = ane_share_ && (ane_share_->shared_count() == num_layers_);
    const bool use_unified_r64 = (blk == 64) && (gpu_cores >= 16) && (has_full_ane_share || !ane_share_);
    const bool ane_coexec_r256 = (blk == 256 &&
                                  ane_->chip_profile().ane_gen > 0 &&
                                  ane_->chip_profile().ane_gen <= 15 &&
                                  gpu_cores >= 24 &&
                                  pos_ < 8192);
    int mA = 0, mB = 0;
    int ane_m[2] = { 0, 0 };
    int gpu_m[2] = { 0, 0 };
    if (use_unified_r64 && n_chunk > blk + 64) {
        // Layer-Adaptive GDN-vs-FA Unified ANE || GPU Prefill:
        // Split halves symmetrically (mA=mB=512 on chunk=1024 -> exact BM=64 alignment for QKV/O/GDN).
        // Per-layer (ane_m_L, gpu_m_L) is optimized separately for GDN layers (constant O(1) GPU slack
        // across 0k..128k) vs Full-Attention layers (offloading GPU MLP at short ctx, then cleanly g=0).
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = std::min(mA, ane_max_half);
        ane_m[1] = std::min(mB, ane_max_half);
        gpu_m[0] = mA - ane_m[0];
        gpu_m[1] = mB - ane_m[1];
    } else if (gpu_cores >= 32 && ((blk >= 256 && n_chunk <= blk + 128) || (blk < 256 && n_chunk <= blk + 64))) {
        // Balanced short-prompt asymmetric qs={1,0} split (Max/Ultra across ALL context lengths, including >16k multi-turn deltas!):
        if (n_chunk <= blk + 64) {
            mB = std::min(64, n_chunk / 2);
            mA = n_chunk - mB;
        } else {
            mA = blk;
            mB = n_chunk - blk;
        }
        ane_m[0] = mA; ane_m[1] = 0;
        gpu_m[0] = 0;  gpu_m[1] = mB;
    } else if (gpu_cores >= 16 && gpu_cores < 32 && n_chunk <= blk + 64) {
        // Pro-tier (M1 Pro 16c .. M4 Pro 20c) asymmetric qs={1,0} split across all context lengths
        mB = std::min(64, n_chunk / 2);
        mA = n_chunk - mB;
        ane_m[0] = mA; ane_m[1] = 0;
        gpu_m[0] = 0;  gpu_m[1] = mB;
    } else if (n_chunk <= 2 * blk) {
        // <= 512: qs={1,1}, zero GPU tail
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (n_chunk <= 2 * blk + single_tail_max) {
        // 513..576 (e.g. 512+chat = 528): keep Half A exact 256 (0 extra 64-row M-tile!), put 1..64 tail on Half B ONLY!
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = blk; ane_m[1] = blk;
        gpu_m[0] = 0;   gpu_m[1] = mB - blk;
    } else if (ane_coexec_r256 && n_chunk <= 2 * blk + 2 * single_tail_max) {
        // 577..640 on M1-M3 Max/Ultra r256: keep qs={1,1} (2 ANE dispatches instead of 3!) + 32..64 GPU tail per half!
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = blk; ane_m[1] = blk;
        gpu_m[0] = mA - blk;
        gpu_m[1] = mB - blk;
    } else if (2 * blk <= ane_max_half && n_chunk <= 3 * blk) {
        // 577..768 (requires active_subs >= 2 so 2*blk fits ane_max_half): asymmetric qs={1,2} split
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (ane_coexec_r256 && 2 * blk <= ane_max_half && n_chunk <= 3 * blk + 2 * single_tail_max) {
        // 769..896 on M1-M3 Max/Ultra r256 (e.g. 2048 = 1152 + 896!):
        // In the 2-half alternating pipeline, Half A's GPU overlaps Half B's 2x256 ANE (~2.1s),
        // while Half B's GPU overlaps Half A's 1x256 ANE (~1.05s). Putting the ENTIRE 1..128 GPU MLP
        // tail on Half A (mA = 256 + tail <= 384, mB = 512 + 0) hides all GPU MLP behind Half B's
        // 2x ANE while keeping Half B pure Attn+GDN! Zero extra C_attn RAM!
        const int tail = n_chunk - 3 * blk;
        mA = blk + tail;
        mB = 2 * blk;
        ane_m[0] = blk;
        ane_m[1] = 2 * blk;
        gpu_m[0] = tail;
        gpu_m[1] = 0;
    } else if (2 * blk <= ane_max_half && n_chunk <= 3 * blk + single_tail_max) {
        // 769..832 (non-coexec fallback): qs={1,2} ({256,512} on ANE) + 1..64 GPU tail on Half B ONLY
        mA = blk;
        mB = n_chunk - blk;
        ane_m[0] = blk;
        ane_m[1] = 2 * blk;
        gpu_m[0] = 0;
        gpu_m[1] = mB - 2 * blk;
    } else if (n_chunk <= 2 * ane_max_half) {
        // 833..1024: qs={2,2}, zero GPU tail
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = mA; ane_m[1] = mB;
    } else if (n_chunk <= 2 * ane_max_half + single_tail_max) {
        // 1025..1088 (e.g. 4k+chat tail = 1040): keep Half A exact 512 (0 extra 64-row M-tile & FA-2 Q-tile!),
        // put 1..64 tail on Half B ONLY (mB <= 576 fits C_attn)!
        mA = ane_max_half;
        mB = n_chunk - ane_max_half;
        ane_m[0] = ane_max_half; ane_m[1] = ane_max_half;
        gpu_m[0] = 0;            gpu_m[1] = mB - ane_max_half;
    } else {
        // 1089..1152: qs={2,2} with 512/half on ANE + split 65..128 tail across both halves (<= 64/half)
        mA = n_chunk / 2;
        mB = n_chunk - mA;
        ane_m[0] = std::min(mA, ane_max_half);
        ane_m[1] = std::min(mB, ane_max_half);
        gpu_m[0] = mA - ane_m[0];
        gpu_m[1] = mB - ane_m[1];
    }
    const int ms[2] = { mA, mB };
    const int qs_base[2] = { (ane_m[0] > 0) ? ((ane_m[0] + blk - 1) / blk) : 0,
                             (ane_m[1] > 0) ? ((ane_m[1] + blk - 1) / blk) : 0 };
    if (mA > ane_max_half + single_tail_max || mB > ane_max_half + single_tail_max ||
        qs_base[0] > ane_->active_subs() || qs_base[1] > ane_->active_subs()) {
        throw std::runtime_error("ANE chunk split exceeded buffer capacity: n_chunk=" + std::to_string(n_chunk) +
                                 " mA=" + std::to_string(mA) + " mB=" + std::to_string(mB) +
                                 " blk=" + std::to_string(blk) + " max_half=" + std::to_string(ane_max_half));
    }
    std::vector<std::array<int, 2>> ane_m_L(static_cast<size_t>(num_layers_), {ane_m[0], ane_m[1]});
    std::vector<std::array<int, 2>> gpu_m_L(static_cast<size_t>(num_layers_), {gpu_m[0], gpu_m[1]});
    std::vector<std::array<int, 2>> qs_L(static_cast<size_t>(num_layers_), {qs_base[0], qs_base[1]});
    if (use_unified_r64 && n_chunk > blk + 64) {
        // Hardware- and model-scaled Layer-Adaptive GDN-vs-FA ANE || GPU split:
        // Scales bandwidth-bound MLP/GDN terms by estimated_bandwidth_gbs(), compute-bound attention/tiled
        // terms by estimated_gpu_cores(), and layer/dim ratios from the loaded model geometry.
        const int max_q = ane_->active_subs();
        const double pos_k = static_cast<double>(pos_) * 1e-3;
        int n_gdn = 0, n_fa = 0;
        for (int L = 0; L < num_layers_; ++L) {
            if (layers_[L].is_linear) ++n_gdn; else ++n_fa;
        }
        const double gdn_frac = (num_layers_ > 0) ? (static_cast<double>(n_gdn) / static_cast<double>(num_layers_)) : 0.75;
        const double fa_frac  = (num_layers_ > 0) ? (static_cast<double>(n_fa)  / static_cast<double>(num_layers_)) : 0.25;
        const double bw_gbs    = std::max(50.0, ctx_.estimated_bandwidth_gbs());
        const double bw_ratio  = 546.0 / bw_gbs;
        const double alu_ratio = 40.0 / static_cast<double>(std::max(1, gpu_cores));
        const double mlp_dim_scale  = (static_cast<double>(hidden_size_) * static_cast<double>(intermediate_size_)) / (5120.0 * 17408.0);
        const double layer_scale    = static_cast<double>(std::max(1, num_layers_)) / 64.0;
        const double attn_dim_scale = (static_cast<double>(num_heads_) * static_cast<double>(head_dim_)) / (24.0 * 256.0);
        const double ane_tops_ratio     = 38.0 / std::max(5.0, ane_->chip_profile().estimated_ane_tops);
        const double ane_scale          = layer_scale * mlp_dim_scale * ane_tops_ratio;
        const double gpu_mlp_bw_scale   = layer_scale * mlp_dim_scale * bw_ratio;
        const double gpu_mlp_tile_scale = layer_scale * mlp_dim_scale * (0.5 * bw_ratio + 0.5 * alu_ratio);
        const double gdn_scale          = (static_cast<double>(n_gdn) / 48.0) * (static_cast<double>(hidden_size_) / 5120.0)
                                        * (0.6 * bw_ratio + 0.4 * alu_ratio);
        const double fa_lin_scale       = (static_cast<double>(n_fa) / 16.0) * attn_dim_scale * (0.6 * bw_ratio + 0.4 * alu_ratio);
        const double fa_quad_scale      = (static_cast<double>(n_fa) / 16.0) * attn_dim_scale * alu_ratio;

        auto est_tail_mlp_h = [&](int g) -> double {
            if (g <= 0) return 0.0;
            if (g <= 8) return 28.0 * gpu_mlp_bw_scale;
            if (g <= 48) {
                double t16 = static_cast<double>((g + 15) / 16) * 48.0;
                double t24 = static_cast<double>((g + 23) / 24) * 68.0;
                return (std::min(t16, t24) + 4.0) * gpu_mlp_bw_scale;
            }
            return static_cast<double>((g + 31) / 32) * 78.0 * gpu_mlp_tile_scale;
        };
        const int max_gpu_tail = std::max(128, chunk_size_);
        auto pick_best_ane = [&](int m, bool is_gdn) -> int {
            if (ane_prefill_thermal_throttled_ && m <= ane_max_half) {
                return m; // Closed-loop thermal guard: shift back to ANE when GPU throttles
            }
            const int q_max = std::min(max_q, (m + blk - 1) / blk);
            const double frac = is_gdn ? gdn_frac : fa_frac;
            const double t_nonmlp = is_gdn
                ? ((120.0 + 0.57 * static_cast<double>(m)) * gdn_scale)
                : ((15.0 + 0.29 * static_cast<double>(m)) * fa_lin_scale + 0.034 * static_cast<double>(m) * pos_k * fa_quad_scale);
            double best_wall = 1e18;
            int best_a = std::min(m, ane_max_half);
            for (int q = 0; q <= q_max; ++q) {
                const int a = std::min(m, q * blk);
                const int g = m - a;
                if (g > max_gpu_tail) continue;
                const double t_ane = frac * static_cast<double>(q) * (130.0 + 4.5 * static_cast<double>(q)) * ane_scale;
                const double t_gpu = t_nonmlp + frac * est_tail_mlp_h(g);
                const double wall  = std::max(t_ane, t_gpu);
                if (wall + 0.5 < best_wall) {
                    best_wall = wall;
                    best_a = a;
                }
            }
            return best_a;
        };
        const int a_gdn[2] = { pick_best_ane(ms[0], true),  pick_best_ane(ms[1], true)  };
        const int a_fa[2]  = { pick_best_ane(ms[0], false), pick_best_ane(ms[1], false) };
        for (int L = 0; L < num_layers_; ++L) {
            const int* a_sel = layers_[L].is_linear ? a_gdn : a_fa;
            for (int s = 0; s < 2; ++s) {
                ane_m_L[L][s] = a_sel[s];
                gpu_m_L[L][s] = ms[s] - a_sel[s];
                qs_L[L][s]    = (a_sel[s] > 0) ? ((a_sel[s] + blk - 1) / blk) : 0;
            }
        }
    }
    const int pos_off[2] = { pos_, pos_ + mA };
    const size_t tok_off[2] = { 0, static_cast<size_t>(mA) * sizeof(int) };
    id hid_bufs[2] = { buf_hidden_, buf_hidden_alt_ };

    // DFlash 2 per-half capture ranges overlapping [df_capture_from_pos, INT_MAX) (0 work on early chunks of long prefills!)
    int df_cap_src[2] = { 0, 0 };
    int df_cap_n[2]   = { 0, 0 };
    int df_cap_dst[2] = { 0, 0 };
    int df_cap_pos[2] = { 0, 0 };
    if (dflash_loaded_) {
        for (int s = 0; s < 2; ++s) {
            int c0 = std::max(pos_off[s], df_capture_from_pos);
            int c1 = pos_off[s] + ms[s];
            if (c1 > c0) {
                df_cap_src[s] = c0 - pos_off[s];
                df_cap_n[s]   = c1 - c0;
                df_cap_pos[s] = c0;
            }
        }
        df_cap_dst[0] = 0;
        df_cap_dst[1] = df_cap_n[0];
    }

    std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens, static_cast<size_t>(n_chunk) * sizeof(int));
    if (use_cpu_embed_) {
        cpu_embed_.gather_f32(tokens, ms[0], reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        if (ms[1] > 0) {
            cpu_embed_.gather_f32(tokens + mA, ms[1], reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_alt_ contents]));
        }
    }

    // Optional Multimodal 3D M-RoPE + Vision Embedding Scatter setup (slot 0 holds pos_-1 prefix for shifted MTP priming!)
    constexpr size_t kMropePrefixBytes = 3u * sizeof(int);
    size_t mrope_off[2] = { kMropePrefixBytes, kMropePrefixBytes + static_cast<size_t>(mA) * 3u * sizeof(int) };
    uint32_t vis_count[2] = { 0, 0 };
    size_t vis_emb_off[2] = { 0, 0 };
    size_t vis_rows_off[2] = { 0, 0 };
    if (pos3d != nullptr || vis_ptrs != nullptr) {
        size_t max_c = 2ull * (static_cast<size_t>(ane_max_half) + 64ull) + 1ull;
        if (!buf_mrope_pos_ || [(id<MTLBuffer>)buf_mrope_pos_ length] < max_c * 3u * sizeof(int)) {
            buf_mrope_pos_ = ctx_.alloc_shared(max_c * 3u * sizeof(int));
        }
        if (!buf_vis_embeds_) buf_vis_embeds_ = ctx_.alloc_shared(max_c * hidden_size_ * sizeof(float));
        if (!buf_vis_rows_)   buf_vis_rows_   = ctx_.alloc_shared(max_c * sizeof(uint32_t));
        if (pos3d != nullptr) {
            int* mr_dst = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mrope_pos_ contents]);
            if (prev_pos3d != nullptr) {
                mr_dst[0] = prev_pos3d[0]; mr_dst[1] = prev_pos3d[1]; mr_dst[2] = prev_pos3d[2];
            } else {
                const int prev_r = (pos_ > 0) ? (pos_ - 1 + rope_delta_) : 0;
                mr_dst[0] = prev_r; mr_dst[1] = prev_r; mr_dst[2] = prev_r;
            }
            std::memcpy(mr_dst + 3, pos3d, static_cast<size_t>(n_chunk) * 3u * sizeof(int));
        }
        if (vis_ptrs != nullptr) {
            float* dst_emb = reinterpret_cast<float*>([(id<MTLBuffer>)buf_vis_embeds_ contents]);
            uint32_t* dst_rows = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_vis_rows_ contents]);
            uint32_t k = 0;
            for (int s = 0; s < 2; ++s) {
                vis_emb_off[s]  = static_cast<size_t>(k) * hidden_size_ * sizeof(float);
                vis_rows_off[s] = static_cast<size_t>(k) * sizeof(uint32_t);
                int base = (s == 0) ? 0 : mA;
                for (int r = 0; r < ms[s]; ++r) {
                    const float* vp = vis_ptrs[base + r];
                    if (vp != nullptr) {
                        std::memcpy(dst_emb + static_cast<size_t>(k) * hidden_size_, vp,
                                    static_cast<size_t>(hidden_size_) * sizeof(float));
                        dst_rows[k] = static_cast<uint32_t>(r);
                        ++k;
                        ++vis_count[s];
                    }
                }
            }
        }
    }

    const bool is_c4d = ane_->is_conv4d();
    const bool use_buf_io = is_c4d && ane_->has_mtl_buffers() &&
                            pso_ane_add_rmsnorm_conv4d_buf_ != nil &&
                            pso_ane_prep_buf_f16_ != nil &&
                            pso_ane_pack_conv4d_buf_ != nil;
    auto encode_ane_add = [&](id<MTLComputeCommandEncoder> enc, int s) {
        const int L_last = num_layers_ - 1;
        int m_tot = ane_m_L[L_last][s];
        for (int sub = 0; sub < qs_L[L_last][s]; ++sub) {
            int row0 = sub * blk;
            uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
            size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
            AneAddParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces)};
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
            [enc setBytes:&ap length:sizeof(ap) atIndex:1];
            if (is_c4d) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_tiled32_];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(hidden_size_), 32u), ceil_div(sub_m, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, sub_m, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    };

    auto encode_ane_add_and_norm = [&](id<MTLComputeCommandEncoder> enc, int s, int L) {
        const LayerWeights& lw = layers_[L];
        const int Lp = L - 1;
        int m_tot = ane_m_L[Lp][s];
        if (use_buf_io) {
            // Direct IOSurface MTLBuffer 16B-vectorized fused add + RMSNorm (0 texture2d, 0 inter-pass barrier!)
            for (int sub = 0; sub < qs_L[Lp][s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                const int p1 = (n_pieces > 1) ? 1 : 0;
                AneBufAddNormParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces),
                    static_cast<uint32_t>(ane_->output_row_stride_elems(s, sub, 0)),
                    static_cast<uint32_t>(ane_->output_row_stride_elems(s, sub, p1)),
                    rms_eps_, 0u, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_rmsnorm_conv4d_buf_];
                [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(s, sub, 0)  offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(s, sub, p1) offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:4];
                [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(sub_m, 8u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (gpu_m_L[Lp][s] > 0) {
                size_t hid_off  = static_cast<size_t>(ane_m_L[Lp][s]) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(ane_m_L[Lp][s]) * hidden_size_ * sizeof(uint16_t);
                NormParams np{static_cast<uint32_t>(gpu_m_L[Lp][s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(gpu_m_L[Lp][s]), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return;
        }
        if (is_c4d) {
            for (int sub = 0; sub < qs_L[Lp][s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                AneAddParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_tiled32_];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBytes:&ap length:sizeof(ap) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(hidden_size_), 32u), ceil_div(sub_m, 32u), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (qs_L[Lp][s] > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            NormParams np{static_cast<uint32_t>(ms[s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(ms[s]), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        for (int sub = 0; sub < qs_L[Lp][s]; ++sub) {
            int row0 = sub * blk;
            uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
            size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
            size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
            AneAddNormParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_norm_f16_];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
            [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // Co-execution GPU tail rows already had layer (L-1) MLP added in place -> just RMSNorm them!
        if (gpu_m_L[Lp][s] > 0) {
            size_t hid_off  = static_cast<size_t>(ane_m_L[Lp][s]) * hidden_size_ * sizeof(float);
            size_t norm_off = static_cast<size_t>(ane_m_L[Lp][s]) * hidden_size_ * sizeof(uint16_t);
            NormParams np{static_cast<uint32_t>(gpu_m_L[Lp][s]), static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(gpu_m_L[Lp][s]), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    };

    const bool prof = rawmetal_profile_enabled();
    double gpu_wait_ms = 0.0, ane_wait_ms = 0.0;
    double gdn_gpu_ms = 0.0, fa_gpu_ms = 0.0, gdn_ane_ms = 0.0, fa_ane_ms = 0.0;
    bool slot_inflight[2] = { false, false };

    auto encode_step_cb = [&](int L, int s, id<MTLSharedEvent> wait_ev = nil, uint64_t wait_val = 0ull) -> id<MTLCommandBuffer> {
        const LayerWeights& lw = layers_[L];
        id inv1_buf = ane_->inv1_buffer(L);
        uint32_t has_inv1 = (inv1_buf != nil) ? 1u : 0u;
        id inv1_bind = (inv1_buf != nil) ? inv1_buf : buf_normed_;

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        if (wait_ev != nil && wait_val > 0ull) {
            [cb encodeWaitForEvent:wait_ev value:wait_val];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        bool skip_norm = false;
        if (L == 0) {
            if (!use_cpu_embed_) {
                EmbedParams ep{static_cast<uint32_t>(ms[s]), static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
                [enc setBuffer:(id<MTLBuffer>)embed_tokens_.w.buffer offset:embed_tokens_.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)embed_tokens_.s.buffer offset:embed_tokens_.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)embed_tokens_.b.buffer offset:embed_tokens_.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:tok_off[s] atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:0 atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, ms[s], 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            if (vis_count[s] > 0) {
                ScatterEmbedParams sp{vis_count[s], static_cast<uint32_t>(hidden_size_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_scatter_embeds_];
                [enc setBuffer:(id<MTLBuffer>)buf_vis_embeds_ offset:vis_emb_off[s] atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_vis_rows_ offset:vis_rows_off[s] atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, vis_count[s], 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            // Fused: add layer (L-1)'s ANE MLP output + compute layer L's input RMSNorm
            encode_ane_add_and_norm(enc, s, L);
            barrier();
            if (dflash_loaded_ && df_cap_n[s] > 0) {
                int df_slot = dflash_->target_capture_slot(L - 1);
                if (df_slot >= 0) {
                    // Runs concurrently with layer L's attention input projections (read-only on hid_bufs[s])
                    encode_dflash_capture(enc, hid_bufs[s], df_cap_src[s], df_cap_dst[s], df_cap_n[s], df_slot);
                }
            }
            skip_norm = true;
        }

        // GPU Attention / GatedDeltaNet for layer L on half s (overlapped with ANE on half 1-s!)
        cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
        cur_mrope_off_ = mrope_off[s];
        encode_layer_attn_only(enc, L, hid_bufs[s], static_cast<uint32_t>(ms[s]), pos_off[s], false, skip_norm);
        cur_mrope_buf_ = nil;
        cur_mrope_off_ = 0;

        // Post-attention RMSNorm + [x'/r | r | 0] FP16 pack into ANE input IOSurface
        int m_tot = ane_m_L[L][s];
        if (use_buf_io && qs_L[L][s] > 0) {
            for (int sub = 0; sub < qs_L[L][s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AneBufPackParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(ane_->packed_width()),
                    static_cast<uint32_t>(blk), static_cast<uint32_t>(ane_->input_row_stride_elems(s, sub)),
                    has_inv1, rms_eps_, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_prep_buf_f16_];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buffer offset:lw.post_attn_norm.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)inv1_bind offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(s, sub) offset:0 atIndex:4];
                [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            const uint32_t tgx_tp = ceil_div(static_cast<uint32_t>(ane_->packed_width()), 32u);
            const uint32_t tgy_tp = ceil_div(static_cast<uint32_t>(blk), 32u);
            for (int sub = 0; sub < qs_L[L][s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AneBufPackParams bp{
                    sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(ane_->packed_width()),
                    static_cast<uint32_t>(blk), static_cast<uint32_t>(ane_->input_row_stride_elems(s, sub)),
                    has_inv1, rms_eps_, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_conv4d_buf_];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(s, sub) offset:0 atIndex:1];
                [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_tp, tgy_tp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else if (is_c4d && qs_L[L][s] > 0) {
            for (int sub = 0; sub < qs_L[L][s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_prep_f16_];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buffer offset:lw.post_attn_norm.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)inv1_bind offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:3];
                [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
            const uint32_t tgx_tp = ceil_div(static_cast<uint32_t>(ane_->packed_width()), 32u);
            const uint32_t tgy_tp = ceil_div(static_cast<uint32_t>(blk), 32u);
            for (int sub = 0; sub < qs_L[L][s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_transpose_pack_];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:0];
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tgx_tp, tgy_tp, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            for (int sub = 0; sub < qs_L[L][s]; ++sub) {
                int row0 = sub * blk;
                uint32_t sub_m = static_cast<uint32_t>(std::min(blk, m_tot - row0));
                size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                AnePackParams pp{
                    sub_m, static_cast<uint32_t>(blk), static_cast<uint32_t>(hidden_size_),
                    static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buffer offset:lw.post_attn_norm.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)inv1_bind offset:0 atIndex:2];
                [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(blk, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // Heterogeneous GPU+ANE Co-Execution: run trailing gpu_m_L[L][s] MLP rows on GPU reading single-copy model.hwx!
        if (gpu_m_L[L][s] > 0) {
            if (qs_L[L][s] > 0) barrier();
            uint32_t gm = static_cast<uint32_t>(gpu_m_L[L][s]);
            size_t tail_hid_off = static_cast<size_t>(ane_m_L[L][s]) * hidden_size_ * sizeof(float);
            encode_ane_tail_mlp(enc, lw, hid_bufs[s], tail_hid_off, gm);
        }

        // Incremental IOGPU Residency Pre-Wiring on final prefill chunk (L = num_layers_-16 .. num_layers_-1):
        // macOS IOGPU unwires idle newBufferWithBytesNoCopy MTLBuffers after ~1.0s of non-use in Metal CBs.
        // Calling useResource: on 2 model.hwx layers/half-step during the last 16 layers (~0.35-0.8s before
        // Decode Round 1) hides all ~130 ms of re-wiring inside ANE's wait window at 0 ms prefill cost!
        if (is_last && ane_share_ && ane_share_->shared_count() > 0) {
            const int warm_start_L = std::max(0, num_layers_ - 16);
            if (L >= warm_start_L) {
                const int warm_steps = (num_layers_ - warm_start_L) * 2;
                const int step_idx   = (L - warm_start_L) * 2 + s;
                const int k_lo       = (step_idx * num_layers_) / warm_steps;
                const int k_hi       = ((step_idx + 1) * num_layers_) / warm_steps;
                for (int k = k_lo; k < k_hi; ++k) {
                    if (layers_[k].ane_share_idx >= 0 && ane_share_->has_layer(layers_[k].ane_share_idx)) {
                        id hwx_b = ane_share_->layer(layers_[k].ane_share_idx).hwx_buf;
                        if (hwx_b != nil) {
                            [enc useResource:(id<MTLBuffer>)hwx_b usage:MTLResourceUsageRead];
                        }
                    }
                }
            }
        }
        [enc endEncoding];
        return cb;
    };

    // Zero-bubble CPU/GPU/ANE pipeline with Cross-Slot Async ANE Ring Pipelining:
    //   - Encode next CB on CPU while GPU executes cur_cb (hides 100% of CPU encoding latency)
    //   - When ANE-bound, submit slot s BEFORE waiting on slot (1-s) so ANE hardware ring never drains!
    //   - When GPU-bound (slot 1-s already done), commit next GPU CB BEFORE submitting slot s!
    struct AneSlotDrainGuard {
        AneMlpEngine* ane;
        bool* inflight;
        id<MTLCommandBuffer> gpu_cb = nil;
        id<MTLCommandBuffer> ring_cbs[4] = {nil, nil, nil, nil};
        bool active = true;
        ~AneSlotDrainGuard() {
            if (active) {
                // Cancel/force-signal pending ANE MTLSharedEvent waits FIRST so any blocked GPU CB unblocks!
                if (ane && (inflight[0] || inflight[1])) {
                    ane->cancel_and_drain_slots();
                    inflight[0] = false;
                    inflight[1] = false;
                }
                if (gpu_cb != nil) {
                    if (gpu_cb.status >= MTLCommandBufferStatusCommitted &&
                        gpu_cb.status < MTLCommandBufferStatusCompleted) {
                        [gpu_cb waitUntilCompleted];
                    }
                    gpu_cb = nil;
                }
                for (int k = 0; k < 4; ++k) {
                    if (ring_cbs[k] != nil) {
                        if (ring_cbs[k].status >= MTLCommandBufferStatusCommitted &&
                            ring_cbs[k].status < MTLCommandBufferStatusCompleted) {
                            [ring_cbs[k] waitUntilCompleted];
                        }
                        ring_cbs[k] = nil;
                    }
                }
            }
        }
    } ane_drain_guard{ane_.get(), slot_inflight};

    const bool has_cancel = allow_mid_chunk_cancel && static_cast<bool>(prefill_cancel_fn_);
    id<MTLBuffer> gdn_cancel_bak = nil;
    if (has_cancel && pos_ > 0) {
        size_t tot_gdn_bytes = 0;
        for (int k = 0; k < num_layers_; ++k) {
            if (!layers_[k].is_linear) continue;
            tot_gdn_bytes += [(id<MTLBuffer>)states_[k].conv_state length];
            tot_gdn_bytes += [(id<MTLBuffer>)states_[k].ssm_state length];
        }
        if (tot_gdn_bytes > 0) {
            if (buf_gdn_cancel_bak_ == nil || [(id<MTLBuffer>)buf_gdn_cancel_bak_ length] < tot_gdn_bytes) {
                buf_gdn_cancel_bak_ = ctx_.alloc_private(tot_gdn_bytes);
            }
            gdn_cancel_bak = (id<MTLBuffer>)buf_gdn_cancel_bak_;
            @autoreleasepool {
                id<MTLCommandBuffer> bcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
                size_t boff = 0;
                for (int k = 0; k < num_layers_; ++k) {
                    if (!layers_[k].is_linear) continue;
                    size_t cs_sz = [(id<MTLBuffer>)states_[k].conv_state length];
                    size_t ss_sz = [(id<MTLBuffer>)states_[k].ssm_state length];
                    [blit copyFromBuffer:(id<MTLBuffer>)states_[k].conv_state sourceOffset:0
                                toBuffer:gdn_cancel_bak destinationOffset:boff size:cs_sz];
                    boff += cs_sz;
                    [blit copyFromBuffer:(id<MTLBuffer>)states_[k].ssm_state sourceOffset:0
                                toBuffer:gdn_cancel_bak destinationOffset:boff size:ss_sz];
                    boff += ss_sz;
                }
                [blit endEncoding];
                [bcb commit];
                [bcb waitUntilCompleted];
                if (bcb.error) {
                    throw std::runtime_error(std::string("Metal ANE GDN backup blit error: ") +
                                             [[bcb.error localizedDescription] UTF8String]);
                }
            }
        }
    }

    auto restore_gdn_from_bak = [&]() -> bool {
        if (gdn_cancel_bak == nil && pos_ > 0) return false;
        @autoreleasepool {
            id<MTLCommandBuffer> rcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [rcb blitCommandEncoder];
            size_t boff = 0;
            for (int k = 0; k < num_layers_; ++k) {
                if (!layers_[k].is_linear) continue;
                size_t cs_sz = [(id<MTLBuffer>)states_[k].conv_state length];
                size_t ss_sz = [(id<MTLBuffer>)states_[k].ssm_state length];
                if (gdn_cancel_bak != nil) {
                    [blit copyFromBuffer:gdn_cancel_bak sourceOffset:boff
                                toBuffer:(id<MTLBuffer>)states_[k].conv_state destinationOffset:0 size:cs_sz];
                    boff += cs_sz;
                    [blit copyFromBuffer:gdn_cancel_bak sourceOffset:boff
                                toBuffer:(id<MTLBuffer>)states_[k].ssm_state destinationOffset:0 size:ss_sz];
                    boff += ss_sz;
                } else {
                    [blit fillBuffer:(id<MTLBuffer>)states_[k].conv_state range:NSMakeRange(0, cs_sz) value:0];
                    [blit fillBuffer:(id<MTLBuffer>)states_[k].ssm_state range:NSMakeRange(0, ss_sz) value:0];
                }
            }
            [blit endEncoding];
            [rcb commit];
            [rcb waitUntilCompleted];
            return (rcb.error == nil);
        }
    };

    // Non-blocking GPU <-> ANE MTLSharedEvent pipelining (zero per-layer CPU waitUntilCompleted stalls!)
    const bool use_async_ev = (!prof && ane_->shared_event(0) != nil && ane_->shared_event(1) != nil);
    id<MTLSharedEvent> slot_ev[2] = {
        use_async_ev ? (id<MTLSharedEvent>)ane_->shared_event(0) : nil,
        use_async_ev ? (id<MTLSharedEvent>)ane_->shared_event(1) : nil
    };
    uint64_t slot_ev_val[2]   = { slot_ev[0] ? slot_ev[0].signaledValue : 0ull,
                                  slot_ev[1] ? slot_ev[1].signaledValue : 0ull };
    uint64_t slot_wait_val[2] = { 0ull, 0ull };

    auto drain_async_ring_and_cancel = [&]() {
        ane_->cancel_and_drain_slots();
        slot_inflight[0] = false;
        slot_inflight[1] = false;
        for (int k = 0; k < 4; ++k) {
            if (ane_drain_guard.ring_cbs[k] != nil) {
                [ane_drain_guard.ring_cbs[k] waitUntilCompleted];
                ane_drain_guard.ring_cbs[k] = nil;
            }
        }
        ane_drain_guard.active = false;
    };

    // Closed-loop thermal guard with hysteresis: require 3 consecutive chunks exceeding scaled_thermal_guard_gdn_ms
    // before engaging 100% ANE fallback (immune to single-chunk background CPU spikes), and recover back to full
    // GPU||ANE overlap once GDN GPU time stays cleanly below 0.90x threshold for 2 consecutive chunks!
    auto update_ane_thermal_guard = [&]() {
        if (!use_unified_r64 || n_chunk < 2 * ane_max_half) return;
        int L_gdn0 = 0;
        for (int L = 0; L < num_layers_; ++L) {
            if (layers_[L].is_linear) { L_gdn0 = L; break; }
        }
        const double gdn_thresh_ms = 1.08 * ane_->chip_profile().scaled_thermal_guard_gdn_ms(num_lin_layers_, hidden_size_);
        if (!ane_prefill_thermal_throttled_) {
            if ((gpu_m_L[L_gdn0][0] > 0 || gpu_m_L[L_gdn0][1] > 0) && gdn_gpu_ms > gdn_thresh_ms) {
                if (++ane_thermal_over_streak_ >= 3) {
                    ane_prefill_thermal_throttled_ = true;
                    ane_thermal_over_streak_ = 0;
                    ane_thermal_under_streak_ = 0;
                }
            } else {
                ane_thermal_over_streak_ = 0;
            }
        } else {
            if (gdn_gpu_ms > 0.0 && gdn_gpu_ms < 0.90 * gdn_thresh_ms) {
                if (++ane_thermal_under_streak_ >= 2) {
                    ane_prefill_thermal_throttled_ = false;
                    ane_thermal_over_streak_ = 0;
                    ane_thermal_under_streak_ = 0;
                }
            } else {
                ane_thermal_under_streak_ = 0;
            }
        }
    };

    if (use_async_ev) {
        @autoreleasepool {
            const int total_steps = num_layers_ * 2;
            int ring_layer[4] = {-1, -1, -1, -1};

            for (int step = 0; step < total_steps; ++step) {
                const int L = step >> 1;
                const int s = step & 1;
                const int ridx = step & 3;

                if (ane_drain_guard.ring_cbs[ridx] != nil) {
                    id<MTLCommandBuffer> old_cb = ane_drain_guard.ring_cbs[ridx];
                    [old_cb waitUntilCompleted];
                    ane_drain_guard.ring_cbs[ridx] = nil;
                    if (old_cb.error || ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                        std::string err_msg = old_cb.error
                            ? (std::string("Metal ANE-async GPU error: ") + [[old_cb.error localizedDescription] UTF8String])
                            : (std::string("ANE async slot error: ") +
                               (ane_->has_slot_error(0) ? ane_->take_slot_error(0) : ane_->take_slot_error(1)));
                        drain_async_ring_and_cancel();
                        restore_gdn_from_bak();
                        throw std::runtime_error(err_msg);
                    }
                    if (use_unified_r64 && ring_layer[ridx] >= 0 && layers_[ring_layer[ridx]].is_linear) {
                        const double dt = (old_cb.GPUEndTime - old_cb.GPUStartTime) * 1000.0;
                        if (dt > 0.0) gdn_gpu_ms += dt;
                    }
                }

                if (has_cancel && prefill_cancel_fn_()) {
                    drain_async_ring_and_cancel();
                    if (!restore_gdn_from_bak()) {
                        throw std::runtime_error("Metal ANE GDN cancel-restore blit error");
                    }
                    prefill_cancelled_ = true;
                    return;
                }

                id<MTLCommandBuffer> cb = encode_step_cb(L, s, slot_wait_val[s] > 0ull ? slot_ev[s] : nil, slot_wait_val[s]);
                if (qs_L[L][s] > 0) {
                    const uint64_t gpu_sig = ++slot_ev_val[s];
                    const uint64_t ane_sig = ++slot_ev_val[s];
                    [cb encodeSignalEvent:slot_ev[s] value:gpu_sig];
                    [cb commit];
                    ane_drain_guard.ring_cbs[ridx] = cb;
                    ring_layer[ridx] = L;
                    ane_->submit_slot_async_event(L, s, qs_L[L][s], slot_ev[s], gpu_sig, ane_sig);
                    slot_inflight[s] = true;
                    slot_wait_val[s] = ane_sig;
                } else {
                    [cb commit];
                    ane_drain_guard.ring_cbs[ridx] = cb;
                    ring_layer[ridx] = L;
                    slot_wait_val[s] = 0ull;
                }
            }

            // Encode & commit BOTH Half 0 and Half 1 finalize CBs with GPU-side event waits (0 CPU bubble!)
            id<MTLCommandBuffer> cb_fin0 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (slot_wait_val[0] > 0ull) [cb_fin0 encodeWaitForEvent:slot_ev[0] value:slot_wait_val[0]];
            {
                id<MTLComputeCommandEncoder> enc = [cb_fin0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                const int qs_fin0 = qs_L[num_layers_ - 1][0];
                if (qs_fin0 > 0) encode_ane_add(enc, 0);
                if (mtp_loaded_) {
                    if (qs_fin0 > 0) barrier();
                    cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
                    cur_mrope_off_ = (pos_ == 0) ? kMropePrefixBytes : 0;
                    encode_final_norm_and_mtp(enc, buf_hidden_, buf_token_ids_, 0,
                                              static_cast<uint32_t>(mA), pos_, false, false);
                    cur_mrope_buf_ = nil;
                    cur_mrope_off_ = 0;
                }
                if (dflash_loaded_ && df_cap_n[0] > 0) {
                    int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
                    if (slot_last >= 0) {
                        if (qs_fin0 > 0) barrier();
                        encode_dflash_capture(enc, buf_hidden_, df_cap_src[0], df_cap_dst[0], df_cap_n[0], slot_last);
                    }
                    barrier();
                    if (pos3d != nullptr) {
                        const int h0_end_delta = (mA < n_chunk)
                            ? (pos3d[static_cast<size_t>(mA) * 3 + 0] - (pos_ + mA))
                            : ((end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_);
                        encode_dflash_context_commit_mrope(
                            enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0],
                            pos3d + static_cast<size_t>(df_cap_src[0]) * 3, h0_end_delta);
                    } else {
                        encode_dflash_context_commit(enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0]);
                    }
                }
                [enc endEncoding];
            }
            [cb_fin0 commit];

            id<MTLCommandBuffer> cb_fin1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (slot_wait_val[1] > 0ull) [cb_fin1 encodeWaitForEvent:slot_ev[1] value:slot_wait_val[1]];
            {
                id<MTLComputeCommandEncoder> enc = [cb_fin1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                const int qs_fin1 = qs_L[num_layers_ - 1][1];
                if (qs_fin1 > 0) encode_ane_add(enc, 1);
                if (mtp_loaded_ || is_last) {
                    if (qs_fin1 > 0) barrier();
                    cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
                    cur_mrope_off_ = static_cast<size_t>(mA) * 3u * sizeof(int);
                    encode_final_norm_and_mtp(enc, buf_hidden_alt_, buf_token_ids_, tok_off[1],
                                              static_cast<uint32_t>(mB), pos_ + mA, is_last, is_last && compute_argmax);
                    cur_mrope_buf_ = nil;
                    cur_mrope_off_ = 0;
                }
                if (dflash_loaded_ && df_cap_n[1] > 0) {
                    barrier();
                    int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
                    if (slot_last >= 0) {
                        encode_dflash_capture(enc, buf_hidden_alt_, df_cap_src[1], df_cap_dst[1], df_cap_n[1], slot_last);
                        barrier();
                    }
                    if (pos3d != nullptr) {
                        const int h1_end_delta = (end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_;
                        encode_dflash_context_commit_mrope(
                            enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1],
                            pos3d + static_cast<size_t>(mA + df_cap_src[1]) * 3, h1_end_delta);
                    } else {
                        encode_dflash_context_commit(enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1]);
                    }
                }
                [enc endEncoding];
            }
            [cb_fin1 commit];

            // Collect remaining ring CBs + cb_fin0/cb_fin1; on ANY GPU or ANE error, cancel ANE immediately
            // BEFORE waiting on downstream CBs and skip wait_slot(s) to prevent unsignaled MTLSharedEvent deadlock!
            NSError* first_cb_err = nil;
            std::string ane_err_str;
            bool canceled_ane = false;
            auto abort_ane_early = [&]() {
                if (!canceled_ane) {
                    if (ane_err_str.empty()) {
                        if (ane_->has_slot_error(0)) ane_err_str = ane_->take_slot_error(0);
                        else if (ane_->has_slot_error(1)) ane_err_str = ane_->take_slot_error(1);
                    }
                    canceled_ane = true;
                    ane_->cancel_and_drain_slots();
                    slot_inflight[0] = false;
                    slot_inflight[1] = false;
                }
            };
            for (int k = 0; k < 4; ++k) {
                if (ane_drain_guard.ring_cbs[k] != nil) {
                    id<MTLCommandBuffer> rcb = ane_drain_guard.ring_cbs[k];
                    [rcb waitUntilCompleted];
                    ane_drain_guard.ring_cbs[k] = nil;
                    if (rcb.error) {
                        if (!first_cb_err) first_cb_err = rcb.error;
                        abort_ane_early();
                    } else if (ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                        abort_ane_early();
                    }
                    if (!first_cb_err && ane_err_str.empty() && use_unified_r64 &&
                        ring_layer[k] >= 0 && layers_[ring_layer[k]].is_linear) {
                        const double dt = (rcb.GPUEndTime - rcb.GPUStartTime) * 1000.0;
                        if (dt > 0.0) gdn_gpu_ms += dt;
                    }
                }
            }
            [cb_fin0 waitUntilCompleted];
            if (cb_fin0.error) {
                if (!first_cb_err) first_cb_err = cb_fin0.error;
                abort_ane_early();
            } else if (ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                abort_ane_early();
            }
            [cb_fin1 waitUntilCompleted];
            if (cb_fin1.error) {
                if (!first_cb_err) first_cb_err = cb_fin1.error;
                abort_ane_early();
            }

            // Drain CoreML dispatch groups & surface any ANE slot errors cleanly (skip wait_slot on GPU error!)
            if (first_cb_err || !ane_err_str.empty()) {
                abort_ane_early();
            } else {
                for (int s = 0; s < 2; ++s) {
                    if (slot_inflight[s]) {
                        try {
                            ane_->wait_slot(s);
                        } catch (const std::exception& e) {
                            if (ane_err_str.empty()) ane_err_str = e.what();
                        }
                        slot_inflight[s] = false;
                    }
                }
            }
            ane_drain_guard.active = false;
            if (first_cb_err || !ane_err_str.empty()) {
                restore_gdn_from_bak();
                mtp_seeded_ = false;
                if (dflash_loaded_ && (df_cap_n[0] > 0 || df_cap_n[1] > 0)) ++df_ring_epoch_;
                if (first_cb_err) {
                    throw std::runtime_error(std::string("Metal ANE async finalize error: ") +
                                             [[first_cb_err localizedDescription] UTF8String]);
                }
                throw std::runtime_error(ane_err_str);
            }
        }
        update_ane_thermal_guard();
        pos_ += n_chunk;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_cap_n[0] > 0 || df_cap_n[1] > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        return;
    }

    @autoreleasepool {
        const int total_steps = num_layers_ * 2;
        id<MTLCommandBuffer> cur_cb = encode_step_cb(0, 0);
        auto tg0 = std::chrono::steady_clock::now();
        [cur_cb commit];
        ane_drain_guard.gpu_cb = cur_cb;

        for (int step = 0; step < total_steps; ++step) {
            int L = step >> 1;
            int s = step & 1;
            int other = 1 - s;

            bool cancelled_now = (has_cancel && prefill_cancel_fn_());
            // Pre-encode NEXT step on CPU while GPU executes cur_cb (hides 100% of CPU encoding latency!)
            id<MTLCommandBuffer> next_cb = nil;
            if (!cancelled_now && step + 1 < total_steps) {
                next_cb = encode_step_cb((step + 1) >> 1, (step + 1) & 1);
            }

            [cur_cb waitUntilCompleted];
            ane_drain_guard.gpu_cb = nil;
            if (cur_cb.error) {
                ane_->drain_all_slots();
                slot_inflight[0] = false;
                slot_inflight[1] = false;
                ane_drain_guard.active = false;
                restore_gdn_from_bak();
                throw std::runtime_error(std::string("Metal ANE-pipeline GPU error: ") +
                                         [[cur_cb.error localizedDescription] UTF8String]);
            }
            if (cancelled_now || (has_cancel && prefill_cancel_fn_())) {
                if (slot_inflight[0] || slot_inflight[1]) {
                    ane_->drain_all_slots();
                    slot_inflight[0] = false;
                    slot_inflight[1] = false;
                }
                ane_drain_guard.active = false;
                if (!restore_gdn_from_bak()) {
                    throw std::runtime_error("Metal ANE GDN cancel-restore blit error");
                }
                prefill_cancelled_ = true;
                return;
            }
            auto tg1 = std::chrono::steady_clock::now();
            if (prof || use_unified_r64) {
                double dt = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
                gpu_wait_ms += dt;
                if (layers_[L].is_linear) gdn_gpu_ms += dt; else fa_gpu_ms += dt;
            }

            if (slot_inflight[other] && ane_->is_slot_done(other)) {
                // GPU-bound: slot `other` already finished on ANE -> acquire & resume GPU immediately, then submit slot `s`!
                ane_->wait_slot(other);
                slot_inflight[other] = false;
                if (next_cb != nil) {
                    tg0 = std::chrono::steady_clock::now();
                    [next_cb commit];
                    cur_cb = next_cb;
                    ane_drain_guard.gpu_cb = cur_cb;
                }
                if (qs_L[L][s] > 0) {
                    ane_->submit_slot(L, s, qs_L[L][s]);
                    slot_inflight[s] = true;
                }
            } else {
                // ANE-bound (or step 0): queue slot `s` into ANE ring FIRST (zero drain gap!), then wait on slot `other`!
                if (qs_L[L][s] > 0) {
                    ane_->submit_slot(L, s, qs_L[L][s]);
                    slot_inflight[s] = true;
                }
                if (slot_inflight[other]) {
                    auto ta0 = std::chrono::steady_clock::now();
                    ane_->wait_slot(other);
                    slot_inflight[other] = false;
                    if (prof) {
                        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
                        ane_wait_ms += dt;
                        if (layers_[L].is_linear) gdn_ane_ms += dt; else fa_ane_ms += dt;
                    }
                }
                if (next_cb != nil) {
                    tg0 = std::chrono::steady_clock::now();
                    [next_cb commit];
                    cur_cb = next_cb;
                    ane_drain_guard.gpu_cb = cur_cb;
                }
            }
        }
    }

    // Overlap Half 0 finalize (L63 add + Half 0 MTP priming) on GPU WHILE L63 Half 1 is still running on ANE!
    // Half 0 buffers (buf_hidden_, output_texture(0,*)) are completely disjoint from Half 1 (ANE in-flight).
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        const int qs_fin0 = qs_L[num_layers_ - 1][0];
        if (qs_fin0 > 0) {
            encode_ane_add(enc, 0);
        }
        if (mtp_loaded_) {
            if (qs_fin0 > 0) barrier();
            cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
            cur_mrope_off_ = (pos_ == 0) ? kMropePrefixBytes : 0;
            encode_final_norm_and_mtp(enc, buf_hidden_, buf_token_ids_, 0,
                                      static_cast<uint32_t>(mA), pos_, false, false);
            cur_mrope_buf_ = nil;
            cur_mrope_off_ = 0;
        }
        if (dflash_loaded_ && df_cap_n[0] > 0) {
            int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
            if (slot_last >= 0) {
                if (qs_fin0 > 0) barrier();
                encode_dflash_capture(enc, buf_hidden_, df_cap_src[0], df_cap_dst[0], df_cap_n[0], slot_last);
            }
            barrier();
            if (pos3d != nullptr) {
                const int h0_end_delta = (mA < n_chunk)
                    ? (pos3d[static_cast<size_t>(mA) * 3 + 0] - (pos_ + mA))
                    : ((end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_);
                encode_dflash_context_commit_mrope(
                    enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0],
                    pos3d + static_cast<size_t>(df_cap_src[0]) * 3, h0_end_delta);
            } else {
                encode_dflash_context_commit(enc, df_cap_dst[0], df_cap_n[0], df_cap_pos[0]);
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            ane_->drain_all_slots();
            slot_inflight[0] = false;
            slot_inflight[1] = false;
            ane_drain_guard.active = false;
            restore_gdn_from_bak();
            throw std::runtime_error(std::string("Metal ANE finalize half0 error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    if (slot_inflight[1]) {
        auto ta0 = std::chrono::steady_clock::now();
        ane_->wait_slot(1);
        slot_inflight[1] = false;
        if (prof) ane_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    }
    ane_drain_guard.active = false;
    update_ane_thermal_guard();
    if (prof) {
        int L_gdn = 0, L_fa = num_layers_ - 1;
        for (int L = 0; L < num_layers_; ++L) {
            if (layers_[L].is_linear) { L_gdn = L; break; }
        }
        for (int L = 0; L < num_layers_; ++L) {
            if (!layers_[L].is_linear) { L_fa = L; break; }
        }
        std::fprintf(stderr, "[ane_prof] chunk=%d (mA=%d[gdn:%d+%d,fa:%d+%d],mB=%d[gdn:%d+%d,fa:%d+%d]): gpu_cb=%.1f ms (gdn=%.1f fa=%.1f) | ane_extra_wait=%.1f ms (gdn=%.1f fa=%.1f)\n",
                     n_chunk,
                     mA, ane_m_L[L_gdn][0], gpu_m_L[L_gdn][0], ane_m_L[L_fa][0], gpu_m_L[L_fa][0],
                     mB, ane_m_L[L_gdn][1], gpu_m_L[L_gdn][1], ane_m_L[L_fa][1], gpu_m_L[L_fa][1],
                     gpu_wait_ms, gdn_gpu_ms, fa_gpu_ms, ane_wait_ms, gdn_ane_ms, fa_ane_ms);
    }

    // Finalize Half 1 (L63 add + final RMSNorm + lm_head + Half 1 MTP/DFlash commit)
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        const int qs_fin1 = qs_L[num_layers_ - 1][1];
        if (qs_fin1 > 0) {
            encode_ane_add(enc, 1);
        }
        if (mtp_loaded_ || is_last) {
            if (qs_fin1 > 0) barrier();
            cur_mrope_buf_ = (pos3d != nullptr) ? buf_mrope_pos_ : nil;
            cur_mrope_off_ = static_cast<size_t>(mA) * 3u * sizeof(int);
            encode_final_norm_and_mtp(enc, buf_hidden_alt_, buf_token_ids_, tok_off[1],
                                      static_cast<uint32_t>(mB), pos_ + mA, is_last, is_last && compute_argmax);
            cur_mrope_buf_ = nil;
            cur_mrope_off_ = 0;
        }
        if (dflash_loaded_ && df_cap_n[1] > 0) {
            barrier();
            int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
            if (slot_last >= 0) {
                encode_dflash_capture(enc, buf_hidden_alt_, df_cap_src[1], df_cap_dst[1], df_cap_n[1], slot_last);
                barrier();
            }
            if (pos3d != nullptr) {
                const int h1_end_delta = (end_rope_delta != INT_MIN) ? end_rope_delta : rope_delta_;
                encode_dflash_context_commit_mrope(
                    enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1],
                    pos3d + static_cast<size_t>(mA + df_cap_src[1]) * 3, h1_end_delta);
            } else {
                encode_dflash_context_commit(enc, df_cap_dst[1], df_cap_n[1], df_cap_pos[1]);
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            restore_gdn_from_bak();
            mtp_seeded_ = false;
            if (dflash_loaded_ && (df_cap_n[0] > 0 || df_cap_n[1] > 0)) ++df_ring_epoch_;
            throw std::runtime_error(std::string("Metal ANE finalize half1 error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    pos_ += n_chunk;
    if (dflash_loaded_) {
        df_kv_len_ = pos_;
        if (df_cap_n[0] > 0 || df_cap_n[1] > 0) {
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        }
    }
}

void Qwen38Model::encode_fa_q_prep(
    id enc_id, const TensorView& q_norm, const FullAttnParams& fp,
    bool is_hier, uint32_t pos_mode, bool use_tree_buf, const void* wide_rope_params
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = pso_fa_q_prep_[is_hier ? 1 : 0][pos_mode];
    const uint32_t rows = is_hier ? ((fp.M + 63u) & ~63u) : fp.M;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    [enc setBuffer:(id<MTLBuffer>)buf_qkv_ offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)q_norm.buffer offset:q_norm.offset atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)(is_hier ? buf_qkv_conv_ : buf_q_) offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    if (pos_mode == 1u) {
        [enc setBuffer:(id<MTLBuffer>)cur_mrope_buf_ offset:cur_mrope_off_ atIndex:5];
    } else if (pos_mode == 2u) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:6];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:6];
    } else if (pos_mode == 3u) {
        [enc setBytes:wide_rope_params length:sizeof(WideTreeRoPEParams) atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_heads_, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Qwen38Model::encode_fa_kv_prep(
    id enc_id, const TensorView& k_norm, const FullAttnParams& fp,
    bool is_paged, int paged_layer_idx, id k_cache, id v_cache,
    id k_sb, id v_sb, uint32_t pos_mode, bool use_tree_buf, const void* wide_rope_params
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = is_paged ? pso_fa_kv_prep_paged_[pos_mode] : pso_fa_kv_prep_mtp_[pos_mode];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_v_ offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)k_norm.buffer offset:k_norm.offset atIndex:2];
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    if (is_paged) {
        [enc setBuffer:(id<MTLBuffer>)states_[paged_layer_idx].buf_slab_table offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:9];
    } else {
        [enc setBuffer:(id<MTLBuffer>)k_cache offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)v_cache offset:0 atIndex:5];
        if (k_sb != nil) {
            [enc setBuffer:(id<MTLBuffer>)k_sb offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)v_sb offset:0 atIndex:7];
        }
    }
    if (pos_mode == 1u) {
        [enc setBuffer:(id<MTLBuffer>)cur_mrope_buf_ offset:cur_mrope_off_ atIndex:10];
    } else if (pos_mode == 2u) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:11];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:11];
    } else if (pos_mode == 3u) {
        [enc setBytes:wide_rope_params length:sizeof(WideTreeRoPEParams) atIndex:12];
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, fp.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Qwen38Model::encode_fa_prefill_hier(
    id enc_id, const FullAttnParams& fp, bool is_paged, int paged_layer_idx,
    id k_cache, id v_cache, id k_sb, id v_sb
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const uint32_t gqa = static_cast<uint32_t>(num_heads_ / num_kv_heads_);
    const uint32_t M_pad = (fp.M + 63u) & ~63u;
    id pso = is_paged ? pso_fa_prefill_hier_paged_ : pso_fa_prefill_hier_mtp_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)buf_split_o_ offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    if (is_paged) {
        [enc setBuffer:(id<MTLBuffer>)states_[paged_layer_idx].buf_slab_table offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:10];
    } else {
        [enc setBuffer:(id<MTLBuffer>)k_cache offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)v_cache offset:0 atIndex:6];
        if (k_sb != nil) {
            [enc setBuffer:(id<MTLBuffer>)k_sb offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)v_sb offset:0 atIndex:8];
        }
    }
    [enc dispatchThreadgroups:MTLSizeMake(gqa, static_cast<uint32_t>(num_kv_heads_) * (M_pad / 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_quest_build_bounds(
    id enc_id, const QuestParams& qp, bool is_paged, int paged_layer_idx,
    id k_cache, id k_sb, id k_bounds
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    id pso = is_paged ? pso_quest_build_bounds_paged_ : pso_quest_build_bounds_flat_;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    [enc setBuffer:(id<MTLBuffer>)k_bounds offset:0 atIndex:0];
    [enc setBytes:&qp length:sizeof(qp) atIndex:1];
    if (is_paged) {
        [enc setBuffer:(id<MTLBuffer>)states_[paged_layer_idx].buf_slab_table offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:5];
    } else {
        [enc setBuffer:(id<MTLBuffer>)k_cache offset:0 atIndex:2];
        if (k_sb != nil) {
            [enc setBuffer:(id<MTLBuffer>)k_sb offset:0 atIndex:3];
        }
    }
    [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, qp.end_page - qp.start_page, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_full_attn_layer(
    id enc_id, const LayerWeights& lw, id k_cache, id v_cache, uint32_t M, int start_pos,
    id k_sb, id v_sb, bool skip_input_norm, const TensorView* next_norm, id dual_out_f32,
    id k_bounds, int* quest_built_pages, bool is_mtp, bool use_tree_buf, int paged_layer_idx
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const bool is_paged = (paged_layer_idx >= 0);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // Input RMSNorm (skipped on M=2..8 when fused into previous layer's down_proj Split-K reduce!)
    if (!skip_input_norm) {
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    // Q+gate, K, V concurrent
    qmm(lw.q_proj, buf_normed_, 0, buf_qkv_, 0, false);
    qmm(lw.k_proj, buf_normed_, 0, buf_k_,   0, false);
    qmm(lw.v_proj, buf_normed_, 0, buf_v_,   0, false);
    barrier();

    uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
    bool use_vsplit = ((M <= 8u || (cur_tree_.is_tree != 0u && M <= 16u)) && kv_len >= 128u && head_dim_ == 256 && (num_heads_ % num_kv_heads_ == 0));
    bool use_gqa6 = use_vsplit && (num_heads_ == num_kv_heads_ * 6) && (kv_len >= 1024u);
    // Draft-only MTP sliding+sink window (128 sink + 2048 recent) keeps 1-layer MTP attention O(1) at 32k-128k
    // with 100% lossless target verification! Target layers ALWAYS remain full dense / user-configured Quest.
    uint32_t win_sink   = (is_mtp && kv_len > 2560u) ? 128u : 0u;
    uint32_t win_recent = (is_mtp && kv_len > 2560u) ? 2048u : 0u;
    uint32_t total_pages = ceil_div(kv_len, QUEST_PAGE_SIZE);
    uint32_t budget_pages = (sparse_kv_budget_ > 0)
        ? std::clamp<uint32_t>(static_cast<uint32_t>(sparse_kv_budget_) / QUEST_PAGE_SIZE,
                               QUEST_SINK_PAGES + QUEST_RECENT_PAGES + 16u, QUEST_MAX_ACTIVE_PAGES)
        : 0u;
    bool use_quest = (!is_mtp) && use_gqa6 && (sparse_kv_budget_ > 0) && (k_bounds != nil) && (quest_built_pages != nullptr) &&
                     (total_pages > budget_pages + 64u) && (total_pages <= QUEST_SCORE_STRIDE);
    FullAttnParams fp{
        M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
        static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
        static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
        1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
        win_sink, win_recent
    };

    const bool is_tree = (cur_tree_.is_tree != 0u);
    const uint32_t M_pad = (M + 63u) & ~63u;
    const bool use_hier = (!is_tree) &&
                          (M >= HIER_MIN_M) &&
                          (M <= 1024u) &&
                          (head_dim_ == 256) && (start_pos >= 1024) && (num_heads_ % num_kv_heads_ == 0) &&
                          (static_cast<size_t>(M_pad) * num_heads_ * head_dim_ * 2u <= [(id<MTLBuffer>)buf_qkv_conv_ length]) &&
                          (static_cast<size_t>(M) * num_heads_ * head_dim_ * 4u <= [(id<MTLBuffer>)buf_split_o_ length]);
    if (is_paged) {
        use_kv_slab_resources(enc, paged_layer_idx, /*write=*/true);
    }
    const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : (is_tree ? 2u : 0u);
    encode_fa_q_prep(enc, lw.q_norm, fp, use_hier, pos_mode, use_tree_buf);
    encode_fa_kv_prep(enc, lw.k_norm, fp, is_paged, paged_layer_idx, k_cache, v_cache, k_sb, v_sb, pos_mode, use_tree_buf);
    barrier();

    if (use_hier) {
        encode_fa_prefill_hier(enc, fp, is_paged, paged_layer_idx, k_cache, v_cache, k_sb, v_sb);
    } else {
        if (use_quest) {
            uint32_t recent_start_page = total_pages - QUEST_RECENT_PAGES;
            QuestParams qp{
                kv_len, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_), M,
                static_cast<uint32_t>(*quest_built_pages), recent_start_page, total_pages,
                QUEST_SINK_PAGES, recent_start_page, budget_pages, QUEST_MAX_ACTIVE_PAGES, QUEST_SCORE_STRIDE
            };
            if (qp.end_page > qp.start_page) {
                encode_quest_build_bounds(enc, qp, is_paged, paged_layer_idx, k_cache, k_sb, k_bounds);
                barrier();
                *quest_built_pages = static_cast<int>(qp.end_page);
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_score_pages_];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)k_bounds offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_quest_scores_ offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 16, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_select_topk_];
            [enc setBuffer:(id<MTLBuffer>)buf_quest_scores_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_quest_pages_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_quest_counts_ offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        const uint32_t win_sz = (win_recent > 0u) ? win_recent : 0u;
        encode_unified_attn(enc, buf_q_, k_cache, v_cache, k_sb, v_sb,
                            buf_z_, buf_attn_out_, M, start_pos, kv_len,
                            is_mtp, is_tree, use_tree_buf,
                            use_quest, budget_pages, win_sink, win_sz, /*out_f16=*/true, paged_layer_idx);
    }
    barrier();

    const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
    if (M >= 1u && M <= 8u && lw.o_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.o_proj.in_dim >= 6144u) {
        // Fuse o_proj Split-K reduce + residual add + post_attn_norm-F16 across M=1..8
        encode_qmm_q4_f16x_and_norm(enc, lw.o_proj, buf_attn_out_, 0, buf_hidden_, 0, M, pan, buf_normed_);
    } else {
        qmm(lw.o_proj, buf_attn_out_, 0, buf_hidden_, 0, true);
        barrier();

        // Post-attention RMSNorm
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)pan.buffer offset:pan.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    encode_mlp_q4(enc, lw, M, next_norm, dual_out_f32);
}

void Qwen38Model::encode_chunk(
    id enc_id, int M_int, int start_pos, bool compute_logits, bool compute_argmax,
    bool verify_all_logits, bool record_gdn, float compact_margin, bool use_tree_buf,
    int df_cap_src_row, int df_cap_n_rows, float repeat_penalty
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto bind_tree = [&](uint32_t idx) {
        if (use_tree_buf) [enc setBuffer:(id<MTLBuffer>)buf_tree_params_ offset:0 atIndex:idx];
        else              [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:idx];
    };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    // 1. Embedding lookup
    {
        if (!use_cpu_embed_) {
            EmbedParams ep{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
            [enc setBuffer:(id<MTLBuffer>)embed_tokens_.w.buffer offset:embed_tokens_.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)embed_tokens_.s.buffer offset:embed_tokens_.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)embed_tokens_.b.buffer offset:embed_tokens_.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        if (cur_vis_count_ > 0 && cur_vis_emb_buf_ != nil && cur_vis_rows_buf_ != nil) {
            ScatterEmbedParams sp{cur_vis_count_, static_cast<uint32_t>(hidden_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_scatter_embeds_];
            [enc setBuffer:(id<MTLBuffer>)cur_vis_emb_buf_ offset:cur_vis_emb_off_ atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)cur_vis_rows_buf_ offset:cur_vis_rows_off_ atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:2];
            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, cur_vis_count_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }

    // 2. Layers (fuse Split-K reduce + residual + next RMSNorm-F16 across dense layers for M=1..8!)
    const bool mlp_can_fuse_norm = !is_moe_ && ((ane_share_ && ane_share_->shared_count() == num_layers_) ||
                                                (intermediate_size_ >= 6144));
    const bool fuse_decode_norms = (M >= 1u && M <= 8u) && mlp_can_fuse_norm;
    const bool fuse_final_dual   = (verify_all_logits && M >= 2u && M <= 8u && fuse_decode_norms);
    const bool fuse_final_m1     = (M == 1u && !verify_all_logits && !mtp_loaded_ && compute_logits && fuse_decode_norms);
    const bool use_r7 = (M <= 8u);
    const int prev_rec_slot = rec_slot_;
    const int cur_rec_slot  = 1 - rec_slot_;
    const bool use_tree_wy_m8 = record_gdn && (M >= 1u && M <= 8u) &&
                                (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128) &&
                                (buf_rec_wy_k_[cur_rec_slot] != nil) &&
                                (!use_tree_buf || buf_gdn_tree_wy_params_ != nil) &&
                                (pso_gdn_tree_wy_verify_m8_ != nil) && (pso_gdn_tree_wy_commit_ != nil);
    PathReplayParams lazy_pr{};
    if (record_gdn && pending_replay_m_ > 0) {
        if (use_tree_wy_m8 || rec_slot_used_wy_[prev_rec_slot]) {
            // Zero-Replay Rank-L Tree-WY commit (or WY-to-non-WY transition) in ONE concurrent 48L wave + 1 barrier!
            encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
        } else {
            lazy_pr.len = static_cast<uint32_t>(pending_replay_m_);
            for (uint32_t j = 0; j < lazy_pr.len; ++j) lazy_pr.path[j] = pending_path_[j];
        }
    }
    TreeParams lin_tp{};
    GdnTreeWyParams wy_lin_p{};
    if (use_tree_wy_m8) {
        lin_tp.is_tree = 0u;
        lin_tp.n_nodes = M;
        for (uint32_t t = 0; t < 16u; ++t) lin_tp.parent[t] = static_cast<int32_t>(t) - 1;
        wy_lin_p.M        = M;
        wy_lin_p.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
        wy_lin_p.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
        wy_lin_p.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
        wy_lin_p.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
        wy_lin_p.v_stride = static_cast<uint32_t>(lin_conv_dim_);
        wy_lin_p.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
        wy_lin_p.slot_base = 0u;
        wy_lin_p.out_base  = 0u;
        for (uint32_t t = 0; t < 8u; ++t) {
            wy_lin_p.parent[t] = (cur_tree_.is_tree != 0u) ? cur_tree_.parent[t] : (static_cast<int32_t>(t) - 1);
            wy_lin_p.mask[t]   = 0u; // auto-built from parent[] inside kernel
        }
    }
    for (int i = 0; i < num_layers_; ++i) {
        const LayerWeights& lw = layers_[i];
        LayerState& st = states_[i];
        const bool skip_in_norm = fuse_decode_norms && (i > 0);
        const bool is_last_layer = (i + 1 == num_layers_);
        const TensorView* next_in_norm = fuse_decode_norms
            ? (!is_last_layer ? &layers_[i + 1].input_norm
                              : ((fuse_final_dual || fuse_final_m1) ? &final_norm_ : nullptr))
            : nullptr;
        id dual_f32 = (is_last_layer && fuse_final_dual && mtp_loaded_) ? buf_mtp_verify_hid_ : nil;

        if (!lw.is_linear) {
            encode_full_attn_layer(enc, lw, nil, nil, M, start_pos, nil, nil,
                                   skip_in_norm, next_in_norm, dual_f32, st.k_bounds, &st.quest_built_pages,
                                   /*is_mtp=*/false, use_tree_buf, /*paged_layer_idx=*/i);
            if (paged_enc_ != nil) enc = (id<MTLComputeCommandEncoder>)paged_enc_;
            if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
                int df_slot = dflash_->target_capture_slot(i);
                if (df_slot >= 0) {
                    encode_dflash_capture(enc, buf_hidden_, df_cap_src_row, 0, df_cap_n_rows, df_slot);
                    if (is_last_layer) barrier();
                }
            }
            continue;
        }

        // Input RMSNorm (skipped when fused into previous layer's down_proj Split-K reduce!)
        if (!skip_in_norm) {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        id qkv_dst = record_gdn ? rec_qkv_[cur_rec_slot][i] : buf_qkv_;
        id a_dst   = record_gdn ? rec_a_[cur_rec_slot][i]   : buf_a_;
        id b_dst   = record_gdn ? rec_b_[cur_rec_slot][i]   : buf_b_;

        qmm(lw.in_proj_qkv, buf_normed_, 0, qkv_dst, 0, false);
        qmm(lw.in_proj_z,   buf_normed_, 0, buf_z_,  0, false);
        if (M >= 1u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
            QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_in_proj_ab_f16x_];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.w.buffer offset:lw.in_proj_a.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.s.buffer offset:lw.in_proj_a.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.b.buffer offset:lw.in_proj_a.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.w.buffer offset:lw.in_proj_b.w.offset atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.s.buffer offset:lw.in_proj_b.s.offset atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.b.buffer offset:lw.in_proj_b.b.offset atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
            QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_in_proj_ab16_f16x_];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.w.buffer offset:lw.in_proj_a.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.s.buffer offset:lw.in_proj_a.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.b.buffer offset:lw.in_proj_a.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.w.buffer offset:lw.in_proj_b.w.offset atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.s.buffer offset:lw.in_proj_b.s.offset atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.b.buffer offset:lw.in_proj_b.b.offset atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            qmm(lw.in_proj_b,   buf_normed_, 0, b_dst,   0, false);
            qmm(lw.in_proj_a,   buf_normed_, 0, a_dst,   0, false);
        }
        barrier();

        const bool is_tree = (cur_tree_.is_tree != 0u);
        const size_t val_f16_bytes = static_cast<size_t>(M) * lin_num_v_heads_ * lin_head_v_dim_ * sizeof(uint16_t);
        const size_t y_f16_off     = (val_f16_bytes + 255ull) & ~255ull;
        const bool use_gdn_f16     = !record_gdn && !is_tree && !use_r7 && (M > 8u) &&
                                     (lin_head_k_dim_ == 128 && lin_head_v_dim_ == 128) &&
                                     (y_f16_off + val_f16_bytes <= [(id<MTLBuffer>)buf_qkv_conv_ length]);

        const int lin_idx = lin_layer_index_[static_cast<size_t>(i)];
        {
            GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                             static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
            if (use_tree_wy_m8) {
                // Tree-WY prework: read-only on st.conv_state, writes K directly into packed buf_rec_wy_k_[cur]!
                const size_t wy_k_off = static_cast<size_t>(lin_idx) * rec_wy_k_stride_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_tree_];
                [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_rec_wy_k_[cur_rec_slot] offset:wy_k_off atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:12];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                if (is_tree) bind_tree(14u);
                else         [enc setBytes:&lin_tp length:sizeof(lin_tp) atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (record_gdn) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_lazy_];
                [enc setBuffer:(id<MTLBuffer>)rec_qkv_[prev_rec_slot][i] offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)rec_a_[prev_rec_slot][i] offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)rec_b_[prev_rec_slot][i] offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:12];
                [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:13];
                [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:14];
                [enc setBytes:&pp length:sizeof(pp) atIndex:15];
                [enc setBytes:&lazy_pr length:sizeof(lazy_pr) atIndex:16];
                if (use_tree_buf && is_tree) bind_tree(17u);
                else                         [enc setBytes:&cur_tree_ length:sizeof(cur_tree_) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (is_tree) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_tree_];
                [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:12];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                bind_tree(14u);
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (use_r7) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_fused_];
                [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:12];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else {
                // Fused Prefill Conv1d+SiLU + QK-RMSNorm + Gates (FP16 or FP32 intermediate via qwen_gdn_prework_unified)
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(use_gdn_f16 ? pso_gdn_conv_qknorm_gates_pf_f16_ : pso_gdn_conv_qknorm_gates_pf_)];
                [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)a_dst offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)b_dst offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:12];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, ceil_div(M, 8u), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                GdnConvParams cp{M, static_cast<uint32_t>(lin_conv_dim_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_conv_upd_];
                [enc setBuffer:(id<MTLBuffer>)qkv_dst offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(lin_conv_dim_, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (!use_gdn_f16) {
                    // FP32 recurrence writes buf_attn_out_ (aliases buf_qkv_ at heap offset 0!)
                    barrier();
                }
            }
        }

        {
            const bool use_wy_prefill = (!record_gdn && !is_tree && use_gdn_f16 && M >= 128u &&
                                         lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                         pso_gdn_wy_chunk_factor_ != nil && pso_gdn_wy_chunk_recurrence_ != nil);
            if (use_tree_wy_m8) {
                const size_t wy_k_off = static_cast<size_t>(lin_idx) * rec_wy_k_stride_;
                const size_t wy_u_off = static_cast<size_t>(lin_idx) * rec_wy_u_stride_;
                const size_t wy_g_off = static_cast<size_t>(lin_idx) * rec_wy_gamma_stride_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_verify_m8_];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_rec_wy_k_[cur_rec_slot] offset:wy_k_off atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_rec_wy_u_[cur_rec_slot] offset:wy_u_off atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)buf_rec_wy_gamma_[cur_rec_slot] offset:wy_g_off atIndex:8];
                if (use_tree_buf && is_tree) {
                    [enc setBuffer:(id<MTLBuffer>)buf_gdn_tree_wy_params_ offset:0 atIndex:9];
                } else {
                    [enc setBytes:&wy_lin_p length:sizeof(wy_lin_p) atIndex:9];
                }
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                      static_cast<uint32_t>(lin_num_v_heads_), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else if (use_wy_prefill) {
                const uint32_t num_chunks = ceil_div(M, 64u);
                ensure_gdn_wy_scratch(num_chunks);
                const uint32_t sr_salt = (++gdn_sr_step_) * 0x9E3779B9u ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
                const GdnWyParams wp{
                    M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                    static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                    num_chunks, sr_salt, 0u
                };
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_wy_chunk_factor_];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_W_ atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_Utilde_ atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_M_ atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_decay_ atIndex:8];
                [enc setBytes:&wp length:sizeof(wp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(lin_num_v_heads_), num_chunks, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_wy_chunk_recurrence_];
                [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_W_ atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_Utilde_ atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_M_ atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_wy_scratch_ offset:gdn_wy_off_decay_ atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
                [enc setBytes:&wp length:sizeof(wp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                      static_cast<uint32_t>(lin_num_v_heads_), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            } else {
                GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                                static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                                static_cast<uint32_t>(lin_conv_dim_)};
                if (record_gdn) {
                    id rec_pso = is_tree
                        ? ((cur_tree_.pad0 <= 1u) ? pso_gdn_rec_tree_lazy_s1_
                                                  : ((cur_tree_.pad0 == 2u) ? pso_gdn_rec_tree_lazy_s2_ : pso_gdn_rec_tree_lazy_))
                        : pso_gdn_rec_lazy_;
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)rec_pso];
                    [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                    [enc setBytes:&lazy_pr length:sizeof(lazy_pr) atIndex:8];
                    if (is_tree) bind_tree(9u);
                } else {
                    id rec_pso = use_gdn_f16 ? pso_gdn_rec_f16_ : (is_tree ? pso_gdn_rec_tree_ : pso_gdn_rec_);
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)rec_pso];
                    [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:5];
                    if (use_gdn_f16) [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:6];
                    else             [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
                    if (is_tree) bind_tree(9u);
                }
                [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();
            }
        }

        {
            GdnNormParams np{M, static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_head_v_dim_), rms_eps_};
            if (use_gdn_f16) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_in_];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:y_f16_off atIndex:0];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_];
                [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
            }
            [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lw.gdn_norm.buffer offset:lw.gdn_norm.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_gdn_normed_ offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(lin_num_v_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier();
        }

        const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
        if (fuse_decode_norms && lw.out_proj.out_dim == static_cast<uint32_t>(hidden_size_) && lw.out_proj.in_dim >= 6144u) {
            // Fuse out_proj Split-K reduce + residual add + post_attn_norm-F16
            encode_qmm_q4_f16x_and_norm(enc, lw.out_proj, buf_gdn_normed_, 0, buf_hidden_, 0, M, pan, buf_normed_);
        } else {
            qmm(lw.out_proj, buf_gdn_normed_, 0, buf_hidden_, 0, true);
            barrier();

            // Post-attention RMSNorm
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)pan.buffer offset:pan.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        encode_mlp_q4(enc, lw, M, next_in_norm, dual_f32);
        if (paged_enc_ != nil) enc = (id<MTLComputeCommandEncoder>)paged_enc_;
        if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
            int df_slot = dflash_->target_capture_slot(i);
            if (df_slot >= 0) {
                encode_dflash_capture(enc, buf_hidden_, df_cap_src_row, 0, df_cap_n_rows, df_slot);
                if (is_last_layer) barrier();
            }
        }
    }
    if (record_gdn) {
        rec_slot_used_wy_[cur_rec_slot] = use_tree_wy_m8;
        rec_slot_ = cur_rec_slot;
        pending_replay_m_ = 0;
    }

    // 3. Final RMSNorm + LM Head (fused final-layer dual norm + fused lm_head row-max epilogue)
    if (verify_all_logits) {
        const uint32_t V = static_cast<uint32_t>(vocab_size_);
        uint32_t n_tg_am = 128u;
        bool fused_lmh_max = false;
        if (M >= 2u && M <= 8u) {
            if (!fuse_final_dual) {
                NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
                if (mtp_loaded_) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
                    [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_mtp_verify_hid_ offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                    [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
            }
            // FP16 buf_normed_ (and FP32 buf_mtp_verify_hid_ when mtp_loaded_) are now valid (fused or standalone)!
            // On Apple7 (M1), lean M=2 QMV (qmv_mr[0]) is ~1.5 ms faster on 248K lm_head than AMX BM=8!
            const bool use_fused_mma_lmh = (compute_argmax || compact_margin > 0.0f) && !(is_apple7_ && M == 2u);
            if (use_fused_mma_lmh) {
                const uint32_t skip_logits = (compute_argmax && compact_margin == 0.0f) ? 1u : 0u;
                QmmParams qp{M, lm_head_.out_dim, lm_head_.in_dim, skip_logits};
                n_tg_am = ceil_div(lm_head_.out_dim, 32u);
                const bool lmh_a16 = q4_is_aligned16(lm_head_);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(lmh_a16 ? pso_mma_lmhead_max_f16x_a16_ : pso_mma_lmhead_max_f16x_)];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                fused_lmh_max = true;
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_mtp_logits_, 0, M, false);
            }
        } else {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            if (mtp_loaded_) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
                [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_mtp_verify_hid_ offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_mtp_logits_, 0, M, false);
        }
        if (compute_argmax) {
            barrier();
            if (!fused_lmh_max) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
                [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:1];
                [enc setBytes:&V length:sizeof(V) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_argmax_ offset:0 atIndex:1];
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (compact_margin > 0.0f) {
            // GPU threshold compaction using fused lm_head row-max partials
            barrier();
            if (!fused_lmh_max) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
                [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:1];
                [enc setBytes:&V length:sizeof(V) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            VerifyCompactParams vcp{V, n_tg_am, MAX_VERIFY_CANDS, compact_margin, repeat_penalty};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_logit_max2_];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_verify_row_max_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_verify_cnt_ offset:0 atIndex:2];
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            uint32_t n_tg_comp = 128u;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_logit_compact_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_verify_row_max_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_verify_cands_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_verify_cnt_ offset:0 atIndex:3];
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_comp, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    if (mtp_loaded_) {
        // Normalize ALL M target rows into buf_mtp_in_hid_ (offset by +1 row when start_pos > 0
        // so row 0 holds previous chunk's buf_mtp_last_hid_ for exact shifted-token MTP KV priming!)
        size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(float);
        size_t dst_off = (start_pos > 0) ? row_bytes : 0;
        if (start_pos > 0) {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:0 atIndex:1];
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:dst_off atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        // Save last row into buf_mtp_last_hid_ for next chunk / first MTP seed
        size_t last_hid_off = dst_off + static_cast<size_t>(M - 1u) * row_bytes;
        {
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:last_hid_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ offset:0 atIndex:1];
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        if (compute_logits) {
            // High-bandwidth FP16-X M=1 lm_head on prefill finalize
            size_t last_off = static_cast<size_t>(M - 1u) * row_bytes;
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:last_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (compute_argmax) {
                QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
                uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)(q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_)];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:5];
                [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:1];
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
            }
            barrier();
        }

        // Prime MTP KV cache ONLY (fc + k/v_proj + kv_prep: skips dead q_proj, O(N^2) attn, o_proj & 267M MLP -> 7.2x faster!)
        if (start_pos == 0 && M > 1u) {
            encode_mtp_kv_prime(enc, buf_token_ids_, sizeof(int), buf_mtp_in_hid_, 0, static_cast<int>(M - 1u), 0);
        } else if (start_pos > 0) {
            const size_t saved_off = cur_mrope_off_;
            if (cur_mrope_buf_ != nil && cur_mrope_off_ >= 3u * sizeof(int)) {
                cur_mrope_off_ -= 3u * sizeof(int);
            }
            encode_mtp_kv_prime(enc, buf_token_ids_, 0, buf_mtp_in_hid_, 0, static_cast<int>(M), start_pos - 1);
            cur_mrope_off_ = saved_off;
        }
        return;
    }

    if (compute_logits) {
        if (!fuse_final_m1) {
            size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:last_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        if (compute_argmax) {
            QmmParams qp{1u, lm_head_.out_dim, lm_head_.in_dim, 0u};
            uint32_t n_tg = ceil_div(lm_head_.out_dim, 8u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(q4_is_aligned16(lm_head_) ? pso_qmv_q4_f16x_max_a16_ : pso_qmv_q4_f16x_max_)];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:5];
            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:1];
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, 0, buf_logits_, 0, 1u, false);
        }
    }

    if (dflash_loaded_ && df_cap_n_rows > 0 && df_cap_src_row >= 0) {
        barrier();
        if (cur_mrope_buf_ != nil) {
            const int* chunk_pos3d = reinterpret_cast<const int*>(
                static_cast<const uint8_t*>([(id<MTLBuffer>)cur_mrope_buf_ contents]) + cur_mrope_off_);
            encode_dflash_context_commit_mrope(
                enc, 0, df_cap_n_rows, start_pos + df_cap_src_row,
                chunk_pos3d + static_cast<size_t>(df_cap_src_row) * 3,
                cur_chunk_end_rope_delta_);
        } else {
            encode_dflash_context_commit(enc, 0, df_cap_n_rows, start_pos + df_cap_src_row);
        }
    }
}

void Qwen38Model::encode_mtp_kv_prime(
    id enc_id, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off, int M_int, int start_pos
) {
    // 100% Bit-Exact Prefill KV Priming for 1-Layer Causal MTP:
    // Because MTP has only 1 layer and forward() resets mtp_seeded_=false, tokens 0..N-2 ONLY need
    // mtp_k_cache_ & mtp_v_cache_ populated (fc -> input_norm -> k_proj + v_proj -> fa_kv_prep).
    // Eliminates dead q_proj, 17th O(N^2) attention, o_proj, and 267M-param MLP -> 7.2x faster & O(N) scaling!
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto qmm = [&](const Q4Weight& w, id xb, size_t xo, id yb, size_t yo, bool add_r) {
        encode_qmm_q4_f16x(enc, w, xb, xo, yb, yo, M, add_r);
    };

    {
        MtpConcatParams cp{M, static_cast<uint32_t>(hidden_size_), rms_eps_, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_f16_];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.w.buffer offset:embed_tokens_.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.s.buffer offset:embed_tokens_.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.b.buffer offset:embed_tokens_.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)tok_buf offset:tok_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)hid_buf offset:hid_off atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)mtp_.pre_fc_norm_embedding.buffer offset:mtp_.pre_fc_norm_embedding.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)mtp_.pre_fc_norm_hidden.buffer offset:mtp_.pre_fc_norm_hidden.offset atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_mtp_concat_ offset:0 atIndex:7];
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, M, false);
        barrier();
    }

    const LayerWeights& lw = mtp_.layer;
    NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
    [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();

    qmm(lw.k_proj, buf_normed_, 0, buf_k_, 0, false);
    qmm(lw.v_proj, buf_normed_, 0, buf_v_, 0, false);
    barrier();

    uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
    FullAttnParams fp{
        M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
        static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
        static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
        1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
        0u, 0u
    };
    const uint32_t pos_mode = (cur_mrope_buf_ != nil) ? 1u : 0u;
    encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/false, -1,
                      mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_, pos_mode);
    barrier();
}

void Qwen38Model::encode_mtp_steps(
    id enc_id, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off,
    int M_int, int start_pos, bool compute_argmax_last,
    id argmax_dst_buf, size_t argmax_dst_off,
    const DraftSampleSpec* sample_spec
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(M_int);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // Fused Q4 Embed + Dual Pre-FC Norm -> FP16 buf_mtp_concat_ + FP16-X mtp.fc
    {
        MtpConcatParams cp{M, static_cast<uint32_t>(hidden_size_), rms_eps_, static_cast<uint32_t>(vocab_size_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_f16_];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.w.buffer offset:embed_tokens_.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.s.buffer offset:embed_tokens_.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.b.buffer offset:embed_tokens_.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)tok_buf offset:tok_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)hid_buf offset:hid_off atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)mtp_.pre_fc_norm_embedding.buffer offset:mtp_.pre_fc_norm_embedding.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)mtp_.pre_fc_norm_hidden.buffer offset:mtp_.pre_fc_norm_hidden.offset atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_mtp_concat_ offset:0 atIndex:7];
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, M, false);
        barrier();
    }

    // 4. 1 Full-Attention Decoder Layer using MTP KV cache (clear M-RoPE binding; MTP uses scalar shifted pos)
    //    Fast-Path for M = 2..8 decode sync: rows 0..M-2 ONLY need k_proj/v_proj/kv_prep (MTP has 1 layer!),
    //    so q_proj, Attention (fa_gqa6_m1!), o_proj, and MLP run ONLY on row M-1 (4x faster attn at 32k-128k!)
    if (M >= 2u && M <= 8u && cur_tree_.is_tree == 0u) {
        const LayerWeights& lw = mtp_.layer;
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        const size_t last_norm_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(uint16_t);
        const size_t last_hid_off  = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        encode_qmm_q4_f16x(enc, lw.q_proj, buf_normed_, last_norm_off, buf_qkv_, 0, 1u, false);
        encode_qmm_q4_f16x(enc, lw.k_proj, buf_normed_, 0, buf_k_, 0, M, false);
        encode_qmm_q4_f16x(enc, lw.v_proj, buf_normed_, 0, buf_v_, 0, M, false);
        barrier();

        const uint32_t kv_len = static_cast<uint32_t>(start_pos + static_cast<int>(M));
        const uint32_t q_pos  = kv_len - 1u;

        // Concurrent: fa_kv_prep on all M rows [start_pos..q_pos] + fa_q_prep on row M-1 at q_pos!
        FullAttnParams fp_kv{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(start_pos), kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };
        encode_fa_kv_prep(enc, lw.k_norm, fp_kv, /*is_paged=*/false, -1,
                          mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_, 0u);

        FullAttnParams fp{
            1u, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            q_pos, kv_len, rope_theta_, rms_eps_,
            1.0f / std::sqrt(static_cast<float>(head_dim_)), 1u, rope_delta_,
            0u, 0u
        };
        encode_fa_q_prep(enc, lw.q_norm, fp, /*is_hier=*/false, 0u);
        barrier();

        encode_unified_attn(enc, buf_q_, mtp_k_cache_, mtp_v_cache_, mtp_k_sb_, mtp_v_sb_,
                            buf_z_, buf_attn_out_, 1u, static_cast<int>(q_pos), kv_len,
                            /*is_mtp=*/true, /*is_tree=*/false, /*use_tree_buf=*/false,
                            /*use_quest=*/false, 0u, 0u, 0u, /*out_f16=*/true);
        barrier();

        encode_qmm_q4_f16x(enc, lw.o_proj, buf_attn_out_, 0, buf_hidden_, last_hid_off, 1u, true);
        barrier();

        NormParams np1{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:last_hid_off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buffer offset:lw.post_attn_norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBytes:&np1 length:sizeof(np1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        encode_mlp_q4(enc, lw, 1u, nullptr, nil, last_hid_off);
    } else {
        id saved_mrope = cur_mrope_buf_;
        cur_mrope_buf_ = nil;
        encode_full_attn_layer(enc, mtp_.layer, mtp_k_cache_, mtp_v_cache_, M, start_pos, mtp_k_sb_, mtp_v_sb_,
                               false, nullptr, nil, nil, nullptr, /*is_mtp=*/true, /*use_tree_buf=*/false);
        cur_mrope_buf_ = saved_mrope;
    }

    // 5. Final MTP norm on last row -> dual FP32 buf_mtp_seed_hid_ + FP16 buf_normed_ for FP16-X draft_head!
    {
        size_t last_off = static_cast<size_t>(M - 1u) * hidden_size_ * sizeof(float);
        NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
        [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:last_off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)mtp_.norm.buffer offset:mtp_.norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_mtp_seed_hid_ offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
        barrier();
    }

    if (compute_argmax_last) {
        Q4Weight draft_head = lm_head_;
        uint32_t V = draft_vocab_size_;
        draft_head.out_dim = V;
        encode_qmm_q4_f16x(enc, draft_head, buf_normed_, 0, buf_logits_, 0, 1u, false);
        barrier();
        uint32_t n_tg = 128u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
        [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:1];
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        id dst_b = (argmax_dst_buf != nil) ? argmax_dst_buf : buf_argmax_out_;
        size_t dst_o = (argmax_dst_buf != nil) ? argmax_dst_off : 0;
        if (sample_spec != nullptr && sample_spec->temp > 0.0f && sample_spec->dist_buf != nil) {
            // Single-CB GPU sampled MTP drafting with exact GPU top-k + top-p truncation
            DraftSampleParams dsp{
                V, n_tg, 1.0f / sample_spec->temp, 14.0f * sample_spec->temp,
                static_cast<uint32_t>(sample_spec->seed & 0xFFFFFFFFull),
                static_cast<uint32_t>(sample_spec->seed >> 32),
                static_cast<uint32_t>(std::max(0, sample_spec->top_k)),
                sample_spec->top_p
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_];
            [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)dst_b offset:dst_o atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)sample_spec->dist_buf offset:sample_spec->dist_off atIndex:3];
            [enc setBytes:&dsp length:sizeof(dsp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)dst_b offset:dst_o atIndex:1];
            [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
    }
}

Qwen38Model::TreeParams Qwen38Model::make_tree_params(const int* parents, int n_nodes, uint32_t mask_base_pos) {
    TreeParams tp{};
    if (n_nodes <= 0 || n_nodes > 16) {
        throw std::runtime_error("make_tree_params: n_nodes out of range [1..16]");
    }
    tp.is_tree = 1u;
    tp.n_nodes = static_cast<uint32_t>(n_nodes);
    tp.mask_base_pos = mask_base_pos;
    int rem_child[16] = {};
    bool needs_save[16] = {};
    for (int t = 0; t < n_nodes; ++t) {
        tp.parent[t] = parents[t];
        tp.gdn_load[t] = -1;
        tp.gdn_save[t] = -1;
        if (parents[t] < 0) {
            tp.depth[t] = 0u;
            tp.mask[t] = (1u << t);
        } else {
            int p = parents[t];
            if (p >= t) {
                throw std::runtime_error("make_tree_params: non-topological parent index");
            }
            tp.depth[t] = tp.depth[p] + 1u;
            tp.mask[t] = tp.mask[p] | (1u << t);
            rem_child[p]++;
            // Checkpoint ANY parent that has a child not immediately following it (covers both forks and non-DFS trees!)
            if (p != t - 1) {
                needs_save[p] = true;
            }
        }
    }
    bool slot_used[4] = {};
    int slot_of[16];
    uint32_t max_slot = 0u;
    for (int t = 0; t < 16; ++t) slot_of[t] = -1;
    for (int t = 0; t < n_nodes; ++t) {
        if (t > 0) {
            int p = parents[t];
            if (p != t - 1) {
                if (slot_of[p] < 0) {
                    throw std::runtime_error("make_tree_params: missing GDN checkpoint slot for parent");
                }
                tp.gdn_load[t] = slot_of[p];
            }
            rem_child[p]--;
            if (rem_child[p] == 0 && slot_of[p] >= 0) {
                slot_used[slot_of[p]] = false;
                slot_of[p] = -1;
            }
        }
        if (needs_save[t]) {
            int s = -1;
            for (int k = 0; k < 4; ++k) {
                if (!slot_used[k]) { s = k; break; }
            }
            if (s < 0) throw std::runtime_error("Tree exceeds 4 simultaneous GDN fork checkpoints");
            slot_used[s] = true;
            slot_of[t] = s;
            tp.gdn_save[t] = s;
            max_slot = std::max(max_slot, static_cast<uint32_t>(s + 1));
        }
    }
    tp.pad0 = max_slot;
    return tp;
}

void Qwen38Model::encode_kv_compact_path(id enc_id, int pre_pos, const uint32_t* path, int len) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    PathReplayParams pr{};
    pr.len = static_cast<uint32_t>(len);
    pr.pre_pos = static_cast<uint32_t>(pre_pos);
    pr.Hkv = static_cast<uint32_t>(num_kv_heads_);
    pr.D = static_cast<uint32_t>(head_dim_);
    pr.kv_bits = static_cast<uint32_t>(kv_bits_);
    for (int j = 0; j < len; ++j) pr.path[j] = path[j];

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_compact_paged_];
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) continue;
        use_kv_slab_resources(enc, i, /*write=*/true);
        [enc setBuffer:(id<MTLBuffer>)states_[i].buf_slab_table offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:1];
        [enc setBytes:&pr length:sizeof(pr) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Qwen38Model::encode_gdn_replay_compute(id enc_id, int accepted_plus_one, const uint32_t* path) {
    if (accepted_plus_one <= 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    uint32_t M = static_cast<uint32_t>(accepted_plus_one);
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    PathReplayParams pr{};
    pr.len = M;
    for (uint32_t j = 0; j < M; ++j) pr.path[j] = (path != nullptr) ? path[j] : j;

    // Collect all data-independent linear layers and batch them concurrently
    std::vector<int> lin_layers;
    lin_layers.reserve(static_cast<size_t>(num_layers_));
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) lin_layers.push_back(i);
    }
    if (lin_layers.empty()) return;

    const GdnPrepParams pp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                           static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};

    // Zero-Replay Rank-L Tree-WY Commit fast path: 1 concurrent wave across all 48 linear layers + 1 barrier!
    if (rec_slot_used_wy_[rec_slot_] && buf_rec_wy_k_[rec_slot_] != nil && pso_gdn_tree_wy_commit_ != nil && M <= 8u) {
        pr.pad0 = GDN_REPLAY_FLAG_CONV_STATE_ONLY;
        GdnTreeWyCommitParams cp{};
        cp.len         = M;
        cp.Hk          = static_cast<uint32_t>(lin_num_k_heads_);
        cp.Hv          = static_cast<uint32_t>(lin_num_v_heads_);
        cp.Dk          = static_cast<uint32_t>(lin_head_k_dim_);
        cp.Dv          = static_cast<uint32_t>(lin_head_v_dim_);
        cp.k_slot_base = 0u;
        cp.u_slot_base = 0u;
        const uint32_t salt_base = (++gdn_sr_step_) * 0x9E3779B9u;
        for (uint32_t j = 0; j < M; ++j) cp.path[j] = static_cast<uint16_t>(pr.path[j]);

        // O(1) conv_state shift across all linear layers (reads rec_qkv_, writes st.conv_state)
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_path_];
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&pr length:sizeof(pr) atIndex:14];
        for (int i : lin_layers) {
            const LayerWeights& lw = layers_[i];
            const LayerState& st = states_[i];
            [enc setBuffer:(id<MTLBuffer>)rec_qkv_[rec_slot_][i] offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)rec_a_[rec_slot_][i] offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)rec_b_[rec_slot_][i] offset:0 atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
            [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:11];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // Concurrent Rank-L FP32 MMA + Wave-0 BF16 SR state commit (updates st.ssm_state in-place!)
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_commit_];
        const MTLSize commit_grid = MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                static_cast<uint32_t>(lin_num_v_heads_), 1);
        for (int i : lin_layers) {
            const int lin_idx = lin_layer_index_[static_cast<size_t>(i)];
            const LayerState& st = states_[i];
            cp.sr_salt = salt_base ^ (static_cast<uint32_t>(i) * 0x85EBCA6Bu);
            [enc setBuffer:(id<MTLBuffer>)buf_rec_wy_k_[rec_slot_]     offset:static_cast<size_t>(lin_idx) * rec_wy_k_stride_     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_rec_wy_u_[rec_slot_]     offset:static_cast<size_t>(lin_idx) * rec_wy_u_stride_     atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_rec_wy_gamma_[rec_slot_] offset:static_cast<size_t>(lin_idx) * rec_wy_gamma_stride_ atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            [enc dispatchThreadgroups:commit_grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
        return;
    }

    // Fallback batched serial replay (e.g. M=9..16 MTP tree): skip dead Q SiLU/RMSNorm/writes via SKIP_Q_OUT!
    pr.pad0 = GDN_REPLAY_FLAG_SKIP_Q_OUT;
    auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
    const size_t st_conv = align256(static_cast<size_t>(M) * lin_conv_dim_ * sizeof(float));
    const size_t st_q    = align256(static_cast<size_t>(M) * lin_num_k_heads_ * lin_head_k_dim_ * sizeof(float));
    const size_t st_k    = st_q;
    const size_t st_gb   = align256(static_cast<size_t>(M) * lin_num_v_heads_ * sizeof(float));
    size_t max_b = lin_layers.size();
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_qkv_conv_ length]) / std::max<size_t>(1u, st_conv));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_q_ length])        / std::max<size_t>(1u, st_q));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_k_ length])        / std::max<size_t>(1u, st_k));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_g_ length])        / std::max<size_t>(1u, st_gb));
    max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_beta_ length])     / std::max<size_t>(1u, st_gb));
    const size_t batch_n = std::max<size_t>(1u, max_b);

    // Set bit 31 on rp.C for state-only replay (skips dead buf_attn_out_ DRAM writes!)
    const GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                          static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                          static_cast<uint32_t>(lin_conv_dim_) | 0x80000000u};

    for (size_t b0 = 0; b0 < lin_layers.size(); b0 += batch_n) {
        const size_t b1 = std::min(lin_layers.size(), b0 + batch_n);

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_path_];
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&pr length:sizeof(pr) atIndex:14];
        for (size_t bi = b0; bi < b1; ++bi) {
            const int i = lin_layers[bi];
            const size_t slot = bi - b0;
            const LayerWeights& lw = layers_[i];
            const LayerState& st = states_[i];
            [enc setBuffer:(id<MTLBuffer>)rec_qkv_[rec_slot_][i] offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:slot * st_conv atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:slot * st_q atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:slot * st_k atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)rec_a_[rec_slot_][i] offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)rec_b_[rec_slot_][i] offset:0 atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
            [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
            [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:slot * st_gb atIndex:11];
            [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:slot * st_gb atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(2 * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_rec_];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        for (size_t bi = b0; bi < b1; ++bi) {
            const int i = lin_layers[bi];
            const size_t slot = bi - b0;
            const LayerState& st = states_[i];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:slot * st_q atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:slot * st_k atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:slot * st_conv atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:slot * st_gb atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:slot * st_gb atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
            [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        barrier();
    }
}

void Qwen38Model::push_history_tokens_batch(const int* tokens, size_t n, bool deduplicate_suffix) {
    if (!tokens || n == 0) return;
    token_history_.reserve(token_history_.size() + n);
    uint8_t* gpu_seen = (buf_seen_tok_mask_ != nil)
        ? reinterpret_cast<uint8_t*>([(id<MTLBuffer>)buf_seen_tok_mask_ contents]) : nullptr;
    const size_t seen_sz = seen_tok_mask_.size();
    uint32_t* rm = buf_draft_row_map_
        ? reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_draft_row_map_ contents]) : nullptr;
    const size_t rm_sz = draft_in_map_.size();
    uint32_t* ex = (bs_enabled_ && buf_bs_extra_)
        ? reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_bs_extra_ contents]) : nullptr;
    const size_t ex_sz = bs_in_extra_.size();

    for (size_t i = 0; i < n; ++i) {
        const int tok = tokens[i];
        token_history_.push_back(tok);
        if (tok < 0) continue;
        const uint32_t utok = static_cast<uint32_t>(tok);
        if (utok < seen_sz) {
            seen_tok_mask_[utok] = 1u;
            if (gpu_seen) gpu_seen[utok] = 1u;
        }
        if (rm && utok < rm_sz && !draft_in_map_[utok] && draft_row_count_ < draft_row_map_cap_) {
            draft_in_map_[utok] = 1u;
            rm[draft_row_count_++] = utok;
        }
        if (ex && utok >= bs_vocab_ && utok < ex_sz && !bs_in_extra_[utok] && bs_extra_count_ < 128u) {
            bs_in_extra_[utok] = 1u;
            ex[bs_extra_count_++] = utok;
        }
    }
    if (deduplicate_suffix) {
        suffix_cache_.ingest_restored_prefix(tokens, n);
    } else {
        suffix_cache_.push_session_tokens(tokens, n);
    }
    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }
}

void Qwen38Model::push_history_token(int tok) {
    add_draft_token(tok);
    suffix_cache_.push_session_token(tok);
    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }
    if (tok >= 0 && static_cast<size_t>(tok) < seen_tok_mask_.size()) {
        seen_tok_mask_[static_cast<size_t>(tok)] = 1u;
        if (buf_seen_tok_mask_ != nil) {
            reinterpret_cast<uint8_t*>([(id<MTLBuffer>)buf_seen_tok_mask_ contents])[tok] = 1u;
        }
    }
    token_history_.push_back(tok);
}

void Qwen38Model::update_mtp_depth_ema(int accepted, int K) {
    // Smooth EMA of geometric per-token acceptance probability; skip K<=1 shallow 3-way root rounds
    // so known-uncertain single-step trees don't distort deep-branch acceptance estimates (d >= 2).
    if (K >= 2) {
        float trials = static_cast<float>(accepted) + ((accepted < K) ? 1.0f : 0.5f);
        float obs_p  = (accepted == K)
            ? std::min(0.95f, (static_cast<float>(accepted) + 0.5f) / (static_cast<float>(K) + 1.0f))
            : (static_cast<float>(accepted) / trials);
        mtp_alpha_ema_ = 0.82f * mtp_alpha_ema_ + 0.18f * obs_p;
    }
}

const float* Qwen38Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    prefill_cancelled_ = false;
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (n_tokens <= 0) return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const int orig_pos = pos_;
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pos_, n_tokens, cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pos_, mtp_loaded_ ? std::max(0, pos_ - 1) : -1);

    auto t0 = std::chrono::steady_clock::now();
    int offset = 0;
    ane_prefill_thermal_throttled_ = false;
    ane_thermal_over_streak_ = 0;
    ane_thermal_under_streak_ = 0;
    const int ane_base_chunk = (ane_ && ane_->ready()) ? (2 * ane_->active_subs() * ane_->block_rows()) : 0;
    // On M1-M3 Max/Ultra (11-18 TOPS ANE paired with >=24 GPU cores) using r256, ANE takes ~34 ms/half
    // while GPU Attn+GDN+pack takes ~23 ms/half -> soak up that ~10 ms GPU slack by running +64 GPU tail
    // tokens per half (1152-tok co-exec chunks inside existing C_attn=576 scratch) while pos < 8k!
    const bool ane_coexec_r256 = (ane_ && ane_->ready() &&
                                  ane_->block_rows() == 256 &&
                                  ane_->chip_profile().ane_gen > 0 &&
                                  ane_->chip_profile().ane_gen <= 15 &&
                                  ctx_.estimated_gpu_cores() >= 24);
    // Mid-chunk cancellation is checked inside forward_ane_chunk() on every half-layer step (~15-30 ms latency)
    // with lossless GDN rollback, so serve keeps full chunk sizing without throughput loss.
    const bool has_cancel = static_cast<bool>(prefill_cancel_fn_);
    const int ane_min = ane_min_;
    const int df_cap_from = dflash_loaded_ ? std::max(0, (pos_ + n_tokens) - dflash_->config().sliding_window) : INT_MAX;
    bool used_ane = false;
    while (offset < n_tokens) {
        if (has_cancel && prefill_cancel_fn_()) {
            prefill_cancelled_ = true;
            break;
        }
        int rem = n_tokens - offset;
        const int ane_max_chunk = (ane_base_chunk > 0 && ane_coexec_r256)
            ? (ane_base_chunk + ((pos_ < 8192) ? 128 : ((pos_ < 16384) ? 64 : 0)))
            : ane_base_chunk;
        if (ane_max_chunk > 0 && rem >= ane_min) {
            int m = std::min(ane_max_chunk, rem);
            // Auto tail-absorption co-execution: absorb a <=128-tok tail onto GPU in the SAME ANE pass
            if (rem > ane_max_chunk && rem <= ane_base_chunk + 128) {
                m = rem;
            } else if (rem > ane_max_chunk && rem - m < ane_min && rem <= 2 * ane_max_chunk) {
                // Avoid leaving a tiny tail < ane_min when we can split evenly across two ANE chunks
                m = rem / 2;
            }
            bool is_last = (offset + m == n_tokens);
            forward_ane_chunk(tokens + offset, m, is_last, is_last && (out_argmax != nullptr), nullptr, nullptr, df_cap_from);
            if (prefill_cancelled_) break;
            used_ane = true;
            offset += m;
            continue;
        }
        (void)used_ane;

        int m = std::min(chunk_size_, rem);
        bool is_last = (offset + m == n_tokens);
        int df_src = -1, df_n = 0;
        if (dflash_loaded_) {
            int c0 = std::max(pos_, df_cap_from);
            int c1 = pos_ + m;
            if (c1 > c0) { df_src = c0 - pos_; df_n = c1 - c0; }
        }
        std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens + offset, static_cast<size_t>(m) * sizeof(int));
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tokens + offset, m, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (moe_pager_) { paged_cb_ = cb; paged_enc_ = enc; }
            try {
                encode_chunk(enc, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, 0.0f, false, df_src, df_n);
            } catch (...) {
                paged_cb_ = nil; paged_enc_ = nil;
                throw;
            }
            if (moe_pager_) { cb = (id<MTLCommandBuffer>)paged_cb_; enc = (id<MTLComputeCommandEncoder>)paged_enc_; paged_cb_ = nil; paged_enc_ = nil; }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal command buffer error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        pos_ += m;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_n > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        offset += m;
    }

    if (prefill_cancelled_) {
        kv_pool_.truncate_seq(active_kv_pages_, pos_);
        if (dflash_loaded_ && offset > 0 && df_cap_from > orig_pos) {
            df_ring_valid_from_ = std::max(df_ring_valid_from_, std::min(pos_, df_cap_from));
        }
    }
    if (offset > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, orig_pos, tokens, offset, rope_delta_, active_img_sig_);
    }
    sync_page_table_gpu();
    if (offset > 0) push_history_tokens_batch(tokens, static_cast<size_t>(offset), false);
    if (offset >= 2) {
        // Turn boundary (prompt prefill): reset sequential suffix cursor & per-turn calibration
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
        wide_last_acc_ = 0;
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
        turn_boundary_pending_ = true;
    }
    // Frequency-aware draft vocab sizing: keep 32k (1.0 ms for 5 drafts) on English/code even if prompt has
    // occasional rare identifiers (e.g. "tokenizer"=82637); widen immediately when >10% of prompt (>25% for short
    // prompts with 3..15 non-special tokens, e.g. Russian/CJK chat queries) is multilingual/CJK!
    if (draft_vocab_size_ < static_cast<uint32_t>(vocab_size_) && offset >= 4) {
        int n_reg = 0, n_gt32 = 0, n_gt64 = 0, n_gt152 = 0;
        for (int i = 0; i < offset; ++i) {
            int tk = tokens[i];
            if (tk < 0 || static_cast<uint32_t>(tk) >= special_tok_lo_) continue;
            ++n_reg;
            if (tk >= static_cast<int>(FAST_DRAFT_VOCAB)) ++n_gt32;
            if (tk >= static_cast<int>(MED_DRAFT_VOCAB))  ++n_gt64;
            if (tk >= static_cast<int>(HI_DRAFT_VOCAB))   ++n_gt152;
        }
        const int thresh_mul = (n_reg >= 16) ? 10 : 4;
        if (n_reg >= 3) {
            if (n_gt152 * thresh_mul > n_reg) {
                draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
            } else if (n_gt64 * thresh_mul > n_reg && draft_vocab_size_ < HI_DRAFT_VOCAB) {
                draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            } else if (n_gt32 * thresh_mul > n_reg && draft_vocab_size_ < MED_DRAFT_VOCAB) {
                draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            }
        }
    }

    // Invalidate MTP seed whenever standard forward() advances target directly (will seed on first MTP round)
    if (offset > 0) {
        mtp_seeded_ = false;
        mtp_pos_ = pos_ - 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = offset;
    }
    if (out_argmax && !prefill_cancelled_) {
        *out_argmax = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

EncodedImage Qwen38Model::encode_image_url(const std::string& url, int max_edge) {
    if (!has_vision()) {
        throw std::runtime_error("Model does not have vision tower weights loaded");
    }
    return vision_->encode_url(url, max_edge);
}

int Qwen38Model::count_image_tokens_url(const std::string& url, int max_edge) const {
    if (!has_vision()) {
        throw std::runtime_error("Model does not have vision tower weights loaded");
    }
    return vision_->count_image_tokens_url(url, max_edge);
}

const float* Qwen38Model::forward_multimodal(
    const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
    int* out_argmax, StepStats* stats
) {
    if (images.empty()) {
        return forward(tokens, n_tokens, out_argmax, stats);
    }
    prefill_cancelled_ = false;
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (n_tokens <= 0) return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    if (pos_ + n_tokens > max_seq_len_) {
        throw std::runtime_error("Sequence length exceeds max_seq_len (" + std::to_string(max_seq_len_) + ")");
    }
    const int orig_pos = pos_;
    const uint64_t orig_img_sig = active_img_sig_;
    auto hash_single_image = [](const EncodedImage& img) -> uint64_t {
        if (img.content_hash != 0ull) return img.content_hash;
        uint64_t h = RadixKvPool::splitmix64(
            (static_cast<uint64_t>(img.grid_h) << 32) ^ static_cast<uint64_t>(img.grid_w) ^ 0x9E3779B97F4A7C15ull);
        if (!img.embeddings_empty()) {
            uint32_t b0 = 0, b1 = 0;
            std::memcpy(&b0, img.embeddings_data(), sizeof(b0));
            std::memcpy(&b1, img.embeddings_data() + (img.embeddings_size() - 1u), sizeof(b1));
            h = RadixKvPool::splitmix64(h ^ (static_cast<uint64_t>(b0) << 32) ^ static_cast<uint64_t>(b1));
        }
        return h ? h : 1ull;
    };
    auto compute_img_sig = [&](size_t n_imgs) -> uint64_t {
        if (n_imgs == 0u) return orig_img_sig;
        std::vector<uint64_t> all_hashes = active_image_hashes_;
        all_hashes.reserve(all_hashes.size() + n_imgs);
        for (size_t k = 0; k < n_imgs; ++k) {
            all_hashes.push_back(hash_single_image(images[k]));
        }
        uint64_t h = RadixKvPool::hash_image_hashes(all_hashes);
        return h ? h : 1ull;
    };

    // 1. Validate all image spans & embeddings BEFORE mutating KV pages, and build exact Qwen3-VL 3D M-RoPE positions
    std::vector<int> all_pos3d(static_cast<size_t>(n_tokens) * 3);
    std::vector<const float*> all_vis_ptrs(static_cast<size_t>(n_tokens), nullptr);
    std::vector<int> img_end_off(images.size(), INT_MAX);
    int cur_rope = pos_ + rope_delta_;
    size_t img_idx = 0;

    for (int i = 0; i < n_tokens; ) {
        if (tokens[i] == image_token_id_) {
            if (img_idx >= images.size()) {
                throw std::runtime_error("Multimodal prompt has more image_pad spans than provided images");
            }
            const EncodedImage& img = images[img_idx++];
            if (img.grid_h <= 0 || img.grid_w <= 0 || (img.grid_h % 2) != 0 || (img.grid_w % 2) != 0) {
                throw std::runtime_error("Multimodal encoded image has invalid grid dimensions");
            }
            int llm_gh = img.grid_h / 2;
            int llm_gw = img.grid_w / 2;
            int n_img = img.num_tokens();
            if (n_img <= 0 || n_img != llm_gh * llm_gw || i + n_img > n_tokens) {
                throw std::runtime_error("Multimodal image_pad token count mismatch with encoded image");
            }
            const size_t expected_emb = static_cast<size_t>(n_img) * static_cast<size_t>(hidden_size_);
            if (img.embeddings_size() != expected_emb) {
                throw std::runtime_error("Multimodal encoded image embedding size mismatch with model hidden_size");
            }
            for (int k = 0; k < n_img; ++k) {
                if (tokens[i + k] != image_token_id_) {
                    throw std::runtime_error("Multimodal image_pad span interrupted by non-image token");
                }
            }
            for (int r = 0; r < llm_gh; ++r) {
                for (int c = 0; c < llm_gw; ++c) {
                    int k = r * llm_gw + c;
                    int idx = i + k;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 0] = cur_rope;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 1] = cur_rope + r;
                    all_pos3d[static_cast<size_t>(idx) * 3 + 2] = cur_rope + c;
                    all_vis_ptrs[static_cast<size_t>(idx)] =
                        img.embeddings_data() + static_cast<size_t>(k) * hidden_size_;
                }
            }
            cur_rope += std::max(llm_gh, llm_gw);
            i += n_img;
            img_end_off[img_idx - 1] = i;
        } else {
            all_pos3d[static_cast<size_t>(i) * 3 + 0] = cur_rope;
            all_pos3d[static_cast<size_t>(i) * 3 + 1] = cur_rope;
            all_pos3d[static_cast<size_t>(i) * 3 + 2] = cur_rope;
            cur_rope += 1;
            ++i;
        }
    }
    if (img_idx != images.size()) {
        throw std::runtime_error("Multimodal prompt has fewer image_pad spans than provided images");
    }

    active_img_sig_ = compute_img_sig(images.size());
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pos_, n_tokens, cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pos_, mtp_loaded_ ? std::max(0, pos_ - 1) : -1);

    auto t0 = std::chrono::steady_clock::now();

    // 2. Process in ANE (GPU || ANE overlap!) or GPU chunks with M-RoPE + vision embedding scatter
    int offset = 0;
    ane_prefill_thermal_throttled_ = false;
    ane_thermal_over_streak_ = 0;
    ane_thermal_under_streak_ = 0;
    const int ane_base_chunk = (ane_ && ane_->ready()) ? (2 * ane_->active_subs() * ane_->block_rows()) : 0;
    const int ane_max_chunk = ane_base_chunk;
    const bool has_cancel = static_cast<bool>(prefill_cancel_fn_);
    const size_t max_vis_c = std::max<size_t>(
        static_cast<size_t>(chunk_size_),
        ane_base_chunk > 0 ? static_cast<size_t>(ane_base_chunk + 128) : static_cast<size_t>(chunk_size_)
    );

    auto align_end_outside_image = [&](int m_cand) -> int {
        if (m_cand <= 0 || offset + m_cand >= n_tokens) return m_cand;
        if (all_vis_ptrs[offset + m_cand] == nullptr || all_vis_ptrs[offset + m_cand - 1] == nullptr) return m_cand;
        int cut = offset + m_cand - 1;
        while (cut > offset && all_vis_ptrs[cut - 1] != nullptr) --cut;
        return (cut > offset) ? (cut - offset) : m_cand;
    };

    const int ane_min = ane_min_;
    const int df_cap_from = dflash_loaded_ ? std::max(0, (pos_ + n_tokens) - dflash_->config().sliding_window) : INT_MAX;
    while (offset < n_tokens) {
        // Never cancel mid-image-span so rope_delta_ and salvaged prefix snapshots stay image-aligned!
        const bool in_image_span = (offset > 0 && all_vis_ptrs[offset] != nullptr && all_vis_ptrs[offset - 1] != nullptr);
        if (has_cancel && !in_image_span && prefill_cancel_fn_()) {
            prefill_cancelled_ = true;
            break;
        }
        int rem = n_tokens - offset;
        if (ane_max_chunk > 0 && rem >= ane_min) {
            int m = std::min(ane_max_chunk, rem);
            if (rem > ane_max_chunk && rem <= ane_base_chunk + 128) {
                m = rem;
            } else if (rem > ane_max_chunk && rem - m < ane_min && rem <= 2 * ane_max_chunk) {
                m = rem / 2;
            }
            m = align_end_outside_image(m);
            if (m >= ane_min) {
                bool is_last = (offset + m == n_tokens);
                const int* prev_p3d = (offset > 0)
                    ? (all_pos3d.data() + static_cast<size_t>(offset - 1) * 3)
                    : nullptr;
                const int chunk_end_delta = (offset + m < n_tokens)
                    ? (all_pos3d[static_cast<size_t>(offset + m) * 3 + 0] - (pos_ + m))
                    : (cur_rope - (pos_ + m));
                forward_ane_chunk(tokens + offset, m, is_last, is_last && (out_argmax != nullptr),
                                  all_pos3d.data() + static_cast<size_t>(offset) * 3,
                                  all_vis_ptrs.data() + offset, df_cap_from, prev_p3d,
                                  /*allow_mid_chunk_cancel=*/!in_image_span, chunk_end_delta);
                if (prefill_cancelled_) break;
                offset += m;
                rope_delta_ = chunk_end_delta;
                continue;
            }
        }

        int m = align_end_outside_image(std::min(chunk_size_, rem));
        bool is_last = (offset + m == n_tokens);
        int df_src = -1, df_n = 0;
        if (dflash_loaded_) {
            int c0 = std::max(pos_, df_cap_from);
            int c1 = pos_ + m;
            if (c1 > c0) { df_src = c0 - pos_; df_n = c1 - c0; }
        }
        std::memcpy([(id<MTLBuffer>)buf_token_ids_ contents], tokens + offset, static_cast<size_t>(m) * sizeof(int));
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tokens + offset, m, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }

        if (!buf_mrope_pos_ || [(id<MTLBuffer>)buf_mrope_pos_ length] < (max_vis_c + 1ull) * 3u * sizeof(int)) {
            buf_mrope_pos_ = ctx_.alloc_shared((max_vis_c + 1ull) * 3u * sizeof(int));
        }
        if (!buf_vis_embeds_) buf_vis_embeds_ = ctx_.alloc_shared(max_vis_c * hidden_size_ * sizeof(float));
        if (!buf_vis_rows_)   buf_vis_rows_   = ctx_.alloc_shared(max_vis_c * sizeof(uint32_t));

        {
            int* mr_dst = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mrope_pos_ contents]);
            if (offset > 0) {
                const int* prev_p3d = all_pos3d.data() + static_cast<size_t>(offset - 1) * 3;
                mr_dst[0] = prev_p3d[0]; mr_dst[1] = prev_p3d[1]; mr_dst[2] = prev_p3d[2];
            } else {
                const int prev_r = (pos_ > 0) ? (pos_ - 1 + rope_delta_) : 0;
                mr_dst[0] = prev_r; mr_dst[1] = prev_r; mr_dst[2] = prev_r;
            }
            std::memcpy(mr_dst + 3,
                        all_pos3d.data() + static_cast<size_t>(offset) * 3,
                        static_cast<size_t>(m) * 3u * sizeof(int));
        }

        float* dst_emb = reinterpret_cast<float*>([(id<MTLBuffer>)buf_vis_embeds_ contents]);
        uint32_t* dst_rows = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_vis_rows_ contents]);
        uint32_t vcnt = 0;
        for (int r = 0; r < m; ++r) {
            const float* vp = all_vis_ptrs[offset + r];
            if (vp != nullptr) {
                std::memcpy(dst_emb + static_cast<size_t>(vcnt) * hidden_size_, vp,
                            static_cast<size_t>(hidden_size_) * sizeof(float));
                dst_rows[vcnt] = static_cast<uint32_t>(r);
                ++vcnt;
            }
        }

        cur_mrope_buf_    = buf_mrope_pos_;
        cur_mrope_off_    = 3u * sizeof(int);
        cur_vis_emb_buf_  = (vcnt > 0) ? buf_vis_embeds_ : nil;
        cur_vis_emb_off_  = 0;
        cur_vis_rows_buf_ = (vcnt > 0) ? buf_vis_rows_ : nil;
        cur_vis_rows_off_ = 0;
        cur_vis_count_    = vcnt;
        cur_chunk_end_rope_delta_ = (offset + m < n_tokens)
            ? (all_pos3d[static_cast<size_t>(offset + m) * 3 + 0] - (pos_ + m))
            : (cur_rope - (pos_ + m));

        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (moe_pager_) { paged_cb_ = cb; paged_enc_ = enc; }
            try {
                encode_chunk(enc, m, pos_, is_last, is_last && (out_argmax != nullptr), false, false, 0.0f, false, df_src, df_n);
            } catch (...) {
                paged_cb_ = nil; paged_enc_ = nil;
                cur_mrope_buf_ = nil; cur_vis_count_ = 0;
                throw;
            }
            if (moe_pager_) { cb = (id<MTLCommandBuffer>)paged_cb_; enc = (id<MTLComputeCommandEncoder>)paged_enc_; paged_cb_ = nil; paged_enc_ = nil; }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                cur_mrope_buf_ = nil;
                cur_vis_count_ = 0;
                throw std::runtime_error(std::string("Metal multimodal command buffer error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        cur_mrope_buf_ = nil;
        cur_vis_count_ = 0;
        pos_ += m;
        if (dflash_loaded_) {
            df_kv_len_ = pos_;
            if (df_n > 0) {
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            }
        }
        offset += m;
        rope_delta_ = cur_chunk_end_rope_delta_;
    }

    // Subsequent scalar decode steps use RoPE position (pos + rope_delta_)!
    if (!prefill_cancelled_) {
        rope_delta_ = cur_rope - pos_;
        for (size_t k = 0; k < images.size(); ++k) {
            active_image_hashes_.push_back(hash_single_image(images[k]));
        }
    } else {
        size_t done_imgs = 0;
        while (done_imgs < img_end_off.size() && img_end_off[done_imgs] <= offset) ++done_imgs;
        active_img_sig_ = compute_img_sig(done_imgs);
        for (size_t k = 0; k < done_imgs; ++k) {
            active_image_hashes_.push_back(hash_single_image(images[k]));
        }
        kv_pool_.truncate_seq(active_kv_pages_, pos_);
        if (dflash_loaded_ && offset > 0 && df_cap_from > orig_pos) {
            df_ring_valid_from_ = std::max(df_ring_valid_from_, std::min(pos_, df_cap_from));
        }
    }

    if (offset > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, orig_pos, tokens, offset, rope_delta_, active_img_sig_);
    }
    sync_page_table_gpu();
    if (offset > 0) push_history_tokens_batch(tokens, static_cast<size_t>(offset), false);
    if (offset >= 2) {
        // Turn boundary (prompt prefill): reset sequential suffix cursor & per-turn calibration
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
        wide_last_acc_ = 0;
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
        turn_boundary_pending_ = true;
    }
    if (offset > 0) {
        mtp_seeded_ = false;
        mtp_pos_ = pos_ - 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = offset;
    }
    if (out_argmax && !prefill_cancelled_) {
        *out_argmax = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
    }
    return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
}

int Qwen38Model::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    forward(&token, 1, &next_tok, stats);
    return next_tok;
}

void Qwen38Model::flush_pending_mtp() {
    if (!pending_sync_ && !(dflash_loaded_ && df_pending_commit_ > 0)) return;
    if (dflash_loaded_) {
        const int orig_df_commit = df_pending_commit_;
        const int orig_df_pos = df_pending_pos_;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (pending_path_noncontig_ && pending_path_len_ > 0) {
                encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
            }
            if (pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
            }
            if (orig_df_commit > 0) {
                encode_dflash_context_commit(enc, 0, orig_df_commit, orig_df_pos);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal DFlash flush sync error: ") + [[cb.error localizedDescription] UTF8String]);
            }
        }
        pending_replay_m_ = 0;
        if (orig_df_commit > 0) {
            df_kv_len_ = orig_df_pos + orig_df_commit;
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            df_pending_commit_ = 0;
        }
        pending_sync_ = false;
        pending_path_noncontig_ = false;
        return;
    }
    if (!mtp_loaded_) {
        if (pending_replay_m_ > 0) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_gdn_replay_compute(enc, pending_replay_m_, nullptr);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                    throw std::runtime_error(std::string("Metal PLD flush sync error: ") +
                                             [[cb.error localizedDescription] UTF8String]);
                }
            }
            pending_replay_m_ = 0;
        }
        pending_sync_ = false;
        pending_path_noncontig_ = false;
        return;
    }
    int* sync_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mtp_sync_ids_ contents]);
    std::memcpy(sync_ptr, pending_feed_tokens_,
                static_cast<size_t>(pending_feed_off_ + pending_feed_count_) * sizeof(int));

    int next_mtp_pos = mtp_pos_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        if (pending_path_noncontig_ && pending_path_len_ > 0) {
            invalidate_ram_snapshots_from(pending_kv_pre_pos_);
            encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
        }
        if (pending_replay_m_ > 0) {
            encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
        }

        id feed_hid_buf = buf_mtp_verify_hid_;
        if (pending_path_noncontig_ && pending_path_len_ > 0) {
            PathReplayParams pr{};
            pr.len = pending_path_len_;
            pr.D = static_cast<uint32_t>(hidden_size_);
            for (uint32_t j = 0; j < pending_path_len_; ++j) pr.path[j] = pending_path_[j];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_hid_path_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_verify_hid_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:0 atIndex:1];
            [enc setBytes:&pr length:sizeof(pr) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, pending_path_len_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            feed_hid_buf = buf_mtp_in_hid_;
        }

        // Preserve committed MTP invariant (`mtp_pos_ == pos_ - 1`, `mtp_seeded_ == false`):
        // feed ONLY the `accepted = pending_feed_count_ - 1` committed tokens into MTP KV (NOT uncommitted bonus_tok!),
        // and store the last committed target hidden `feed_hid_buf[pending_feed_count_ - 1]` into `buf_mtp_last_hid_`.
        int cur_pos = pending_mtp_pos_;
        if (pending_seed_first_) {
            encode_mtp_steps(enc, buf_mtp_sync_ids_, 0, buf_mtp_last_hid_, 0, 1, cur_pos, false);
            cur_pos += 1;
        }
        const int commit_feed = std::max(0, pending_feed_count_ - 1);
        if (commit_feed > 0) {
            encode_mtp_steps(enc, buf_mtp_sync_ids_, static_cast<size_t>(pending_feed_off_) * sizeof(int),
                             feed_hid_buf, 0, commit_feed, cur_pos, false);
        }
        next_mtp_pos = cur_pos + commit_feed;

        // Keep buf_mtp_last_hid_ exact (last committed target final-normed hidden) for save_state / forward() / next seed
        if (pending_feed_count_ > 0) {
            size_t last_off = static_cast<size_t>(pending_feed_count_ - 1) * hidden_size_ * sizeof(float);
            uint32_t D = static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            [enc setBuffer:(id<MTLBuffer>)feed_hid_buf offset:last_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ offset:0 atIndex:1];
            [enc setBytes:&D length:sizeof(D) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            throw std::runtime_error(std::string("Metal flush sync error: ") + [[cb.error localizedDescription] UTF8String]);
        }
    }
    pending_replay_m_ = 0;
    mtp_pos_ = next_mtp_pos;
    if (pending_feed_count_ > 0 || pending_seed_first_) {
        mtp_seeded_ = false;
    }
    if (pending_path_noncontig_ && pending_path_len_ > 0) {
        kv_pool_.commit_tokens(active_kv_pages_, pending_kv_pre_pos_, pending_win_tokens_,
                               static_cast<int>(pending_path_len_), rope_delta_, active_img_sig_);
        sync_page_table_gpu();
    }
    pending_sync_ = false;
    pending_path_noncontig_ = false;
}

void Qwen38Model::encode_mtp_tree_expand(
    id enc_id, const int* parents, int n_nodes, int pre_draft_mtp_pos,
    bool is_greedy, float draft_temp, int top_k, float top_p,
    uint64_t seed_base, const int* prefilled_mask,
    int start_depth, int max_expand_depth,
    int init_kv_cursor, const int* init_kv_slot, const uint32_t* init_kv_mask,
    bool need_greedy_dist, const int* init_hid_alias
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    int depth[16] = {};
    int children[16][4];
    int n_child[16] = {};
    int max_d = 0;
    for (int t = 0; t < n_nodes; ++t) {
        if (parents[t] >= 0) {
            int p = parents[t];
            depth[t] = depth[p] + 1;
            if (depth[t] > max_d) max_d = depth[t];
            if (n_child[p] < 4) children[p][n_child[p]++] = t;
        }
    }

    int kv_slot[16];
    uint32_t kv_mask[16] = {};
    for (int t = 0; t < 16; ++t) {
        kv_slot[t] = init_kv_slot ? init_kv_slot[t] : -1;
        kv_mask[t] = init_kv_mask ? init_kv_mask[t] : 0u;
    }
    int kv_cursor = init_kv_cursor;

    Q4Weight draft_head = lm_head_;
    const uint32_t V = draft_row_count_;
    draft_head.out_dim = V;
    const float inv_t = is_greedy ? 1.0f : (1.0f / std::max(draft_temp, 1e-4f));
    const float margin = is_greedy ? 12.0f : (14.0f * std::max(draft_temp, 0.01f));

    int d_lim = std::min(max_d, max_expand_depth);
    bool expanded[16] = {};
    bool tok_known[16] = {};
    expanded[0] = true;
    tok_known[0] = true;
    for (int u = 1; u < n_nodes; ++u) {
        if (kv_slot[u] >= 0) expanded[u] = true;
    }
    for (int u = 1; u < n_nodes; ++u) {
        int p = parents[u];
        if (depth[u] == 1 || (prefilled_mask && prefilled_mask[u] != 0) || (p >= 0 && expanded[p])) {
            tok_known[u] = true;
        }
    }

    // Wavefront Tree Expansion: batch ALL ready nodes across independent branches regardless of depth!
    // Cuts CB #2 MTP steps by 33-50% on forked trees (r3w: 2->1, r43: 3->2, df: 3->2, r52: 4->3)!
    for (int wave = 0; wave < 16; ++wave) {
        int batch[8];
        int B = 0;
        for (int u = 1; u < n_nodes; ++u) {
            if (expanded[u] || depth[u] < start_depth || depth[u] >= d_lim || n_child[u] == 0) continue;
            int p = parents[u];
            if (!tok_known[u] || (p > 0 && !expanded[p])) continue;
            bool need = false;
            for (int c = 0; c < n_child[u]; ++c) {
                if (!prefilled_mask || prefilled_mask[children[u][c]] == 0) { need = true; break; }
            }
            if (need && B < 8) batch[B++] = u;
        }
        if (B == 0) break;

        int step_kv_pos = pre_draft_mtp_pos + kv_cursor;
        MtpGatherParams gp{};
        gp.B = static_cast<uint32_t>(B);
        gp.D = static_cast<uint32_t>(hidden_size_);
        gp.eps = rms_eps_;
        gp.V = static_cast<uint32_t>(vocab_size_);

        TreeParams mtp_tp{};
        mtp_tp.is_tree = 1u;
        mtp_tp.n_nodes = static_cast<uint32_t>(B);
        mtp_tp.mask_base_pos = static_cast<uint32_t>(pre_draft_mtp_pos);

        DraftBatchParams dbp{};
        dbp.B = static_cast<uint32_t>(B);
        dbp.V = V;
        dbp.inv_temp = inv_t;
        dbp.margin = margin;
        // Unique per-wave/node seed (never collides across CB #1 and CB #2a even at identical start_depth/wave!)
        const uint64_t step_seed = RadixKvPool::splitmix64(
            seed_base ^
            (static_cast<uint64_t>(wave) * 0x9E3779B97F4A7C15ull) ^
            (static_cast<uint64_t>(batch[0]) << 16) ^
            (static_cast<uint64_t>(start_depth) << 32) ^
            static_cast<uint64_t>(B));
        dbp.seed_lo = static_cast<uint32_t>(step_seed & 0xFFFFFFFFull);
        dbp.seed_hi = static_cast<uint32_t>(step_seed >> 32);
        dbp.top_k = is_greedy ? 0u : static_cast<uint32_t>(std::max(0, top_k));
        dbp.top_p = is_greedy ? 1.0f : top_p;
        dbp.greedy = is_greedy ? 1u : 0u;

        for (int r = 0; r < B; ++r) {
            int u = batch[r];
            int p = parents[u];
            gp.in_tok_idx[r] = static_cast<uint32_t>(u);
            gp.in_hid_idx[r] = (init_hid_alias && init_hid_alias[p] >= 0)
                ? static_cast<uint32_t>(init_hid_alias[p])
                : static_cast<uint32_t>(p);
            gp.out_hid_idx[r] = static_cast<uint32_t>(u);

            int slot = kv_cursor++;
            kv_slot[u] = slot;
            uint32_t m = (1u << slot);
            if (p > 0 && kv_slot[p] >= 0) m |= kv_mask[p];
            kv_mask[u] = m;

            mtp_tp.mask[r] = m;
            mtp_tp.depth[r] = static_cast<uint32_t>(depth[u] - 1);
            mtp_tp.parent[r] = -1;
            mtp_tp.gdn_load[r] = -1;
            mtp_tp.gdn_save[r] = -1;

            // Collect non-prefilled children in DFS order
            int dsts[3] = {-1, -1, -1};
            int nd = 0;
            for (int c = 0; c < n_child[u] && nd < 3; ++c) {
                int ch = children[u][c];
                if (!prefilled_mask || prefilled_mask[ch] == 0) dsts[nd++] = ch;
            }
            dbp.out_tok_idx[r] = static_cast<uint32_t>(dsts[0]);
            dbp.out_alt0_idx[r] = (nd >= 2) ? dsts[1] : -1;
            dbp.out_alt1_idx[r] = (nd >= 3) ? dsts[2] : -1;
            dbp.out_dist_idx[r] = static_cast<uint32_t>(u);
        }

        // 1. Batched gather Q4 embed + dual pre-FC norm -> FP16 buf_mtp_concat_ [B, 2*D]
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_embed_concat_gather_f16_];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.w.buffer offset:embed_tokens_.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.s.buffer offset:embed_tokens_.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)embed_tokens_.b.buffer offset:embed_tokens_.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_mtp_seed_hid_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)mtp_.pre_fc_norm_embedding.buffer offset:mtp_.pre_fc_norm_embedding.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)mtp_.pre_fc_norm_hidden.buffer offset:mtp_.pre_fc_norm_hidden.offset atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_mtp_concat_ offset:0 atIndex:7];
        [enc setBytes:&gp length:sizeof(gp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        // 2. mtp.fc -> buf_hidden_ [B, D]
        encode_qmm_q4_f16x(enc, mtp_.fc, buf_mtp_concat_, 0, buf_hidden_, 0, static_cast<uint32_t>(B), false);
        barrier();

        // 3. 1 Full-Attention MTP Layer (uses zero-overhead linear fast path when B==1 on contiguous prefix!)
        id saved_mrope = cur_mrope_buf_;
        TreeParams saved_tree = cur_tree_;
        cur_mrope_buf_ = nil;
        bool is_linear_step = (B == 1 && kv_slot[batch[0]] == depth[batch[0]] - 1 &&
                               kv_mask[batch[0]] == ((1u << depth[batch[0]]) - 1u));
        cur_tree_ = is_linear_step ? TreeParams{} : mtp_tp;
        encode_full_attn_layer(enc, mtp_.layer, mtp_k_cache_, mtp_v_cache_, static_cast<uint32_t>(B), step_kv_pos,
                               mtp_k_sb_, mtp_v_sb_, false, nullptr, nil, nil, nullptr, /*is_mtp=*/true, /*use_tree_buf=*/false);
        cur_tree_ = saved_tree;
        cur_mrope_buf_ = saved_mrope;

        for (int r = 0; r < B; ++r) {
            int u = batch[r];
            expanded[u] = true;
            for (int c = 0; c < n_child[u]; ++c) tok_known[children[u][c]] = true;
        }

        // 4. Batched dual norm -> scatter FP32 to buf_mtp_seed_hid_[out_hid_idx[r]] + contiguous FP16 buf_normed_[r]
        if (B == 1) {
            NormParams np{1u, static_cast<uint32_t>(hidden_size_), rms_eps_};
            size_t dst_off = static_cast<size_t>(gp.out_hid_idx[0]) * hidden_size_ * sizeof(float);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)mtp_.norm.buffer offset:mtp_.norm.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_seed_hid_ offset:dst_off atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(clamp_tg_width(pso_rmsnorm_dual_, 1024u), 1, 1)];
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_dual_scatter_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)mtp_.norm.buffer offset:mtp_.norm.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_seed_hid_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        // 5. Draft lm_head: BitScreen 1-bit V=98,304 + exact Q4 top-256 rescore (or Q4 row_map fallback!)
        uint32_t dV = 0u, d_nparts = 0u;
        id d_rmap = encode_draft_lm_head(enc, static_cast<uint32_t>(B), dV, d_nparts);
        dbp.V = dV;
        dbp.n_parts = d_nparts;

        // 6. Batched GPU draft sampling / top-k+top-p / alt extraction -> writes directly to buf_token_ids_!
        if (is_greedy && !need_greedy_dist && B == 1 && dbp.out_alt0_idx[0] < 0) {
            uint32_t n_tg_am = dbp.n_parts;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:static_cast<size_t>(dbp.out_tok_idx[0]) * sizeof(uint32_t) atIndex:1];
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        } else {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_batch_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_draft_dists_ offset:0 atIndex:3];
            [enc setBytes:&dbp length:sizeof(dbp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)(d_rmap ? d_rmap : buf_dummy_) offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }
}

void Qwen38Model::forward_mtp_tree_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const int pre_pos = pos_;
    const int max_emit = (max_spec_tokens_ > 0)
        ? std::min(MAX_VERIFY, std::max(2, max_spec_tokens_))
        : MAX_VERIFY;
    const int max_depth = max_emit - 1;
    if (pending_sync_ && pending_path_noncontig_ && pending_path_len_ > 0) {
        // Flush non-contiguous tree compaction, GDN replay, and hidden-state gather together BEFORE committing
        // KV pages so any subsequent CB error can never re-run encode_kv_compact_path on released tail slots!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            encode_kv_compact_path(enc, pending_kv_pre_pos_, pending_path_, static_cast<int>(pending_path_len_));
            if (pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_);
            }
            PathReplayParams pr{};
            pr.len = pending_path_len_;
            pr.D = static_cast<uint32_t>(hidden_size_);
            for (uint32_t j = 0; j < pending_path_len_; ++j) pr.path[j] = pending_path_[j];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_hid_path_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_verify_hid_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:0 atIndex:1];
            [enc setBytes:&pr length:sizeof(pr) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(hidden_size_, pending_path_len_, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            uint32_t total_f = pending_path_len_ * static_cast<uint32_t>(hidden_size_);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_in_hid_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_verify_hid_ offset:0 atIndex:1];
            [enc setBytes:&total_f length:sizeof(total_f) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(total_f, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                throw std::runtime_error(std::string("Metal paged tree compact error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        kv_pool_.commit_tokens(active_kv_pages_, pending_kv_pre_pos_, pending_win_tokens_,
                               static_cast<int>(pending_path_len_), rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        pending_replay_m_ = 0;
        pending_path_noncontig_ = false;
    }
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, std::min(16, max_seq_len_ - pre_pos), cow_ops);
    flush_cow_page_copies(cow_ops);
    invalidate_ram_snapshots_from(pre_pos, pending_sync_ ? std::min(mtp_pos_, pending_mtp_pos_) : mtp_pos_);

    auto t0 = std::chrono::steady_clock::now();
    int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
    tid_ptr[0] = anchor_token;

    const float scfg_temp = is_greedy ? 0.0f : sampler->config().temperature;
    const int   scfg_topk = is_greedy ? 0    : sampler->config().top_k;
    const float scfg_topp = is_greedy ? 1.0f : sampler->config().top_p;
    const float draft_temp = is_greedy ? 1.0f : (scfg_temp * 0.85f);
    const float draft_top_p = scfg_topp;
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const float v_rp = is_greedy ? 1.0f : sampler->config().repeat_penalty;
    const uint64_t round_seed = is_greedy ? 0x123456789ABCDEF0ull : sampler->next_seed();
    const uint64_t cb1_seed   = is_greedy ? (round_seed ^ 0x55AA55AA55AA55AAull) : sampler->next_seed();
    const uint64_t cb2a_seed  = is_greedy ? (round_seed ^ 0xA5A5A5A55A5A5A5Aull) : sampler->next_seed();

    const int saved_mtp_pos_round = mtp_pos_;
    const bool saved_mtp_seeded_round = mtp_seeded_;
    const bool saved_pending_sync_round = pending_sync_;

    // Helper to encode root sync + root draft distribution (writes buf_mtp_seed_hid_[0], buf_draft_dists_[0], and optional root children)
    auto encode_root_sync = [&](id<MTLComputeCommandEncoder> enc, int out_c0, int out_a0, int out_a1, bool run_lm_head, bool need_dist = true) {
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        if (pending_sync_) {
            // Note: non-contiguous KV/GDN/hidden path was already compacted above; contiguous GDN replay
            // (pending_replay_m_) is lazily fused into CB #2b encode_chunk().
            int cur_pos = pending_mtp_pos_;
            if (pending_seed_first_) {
                encode_mtp_steps(enc, buf_mtp_sync_ids_, 0, buf_mtp_last_hid_, 0, 1, cur_pos, false);
                cur_pos += 1;
            }
            if (pending_feed_count_ > 0) {
                encode_mtp_steps(enc, buf_mtp_sync_ids_, static_cast<size_t>(pending_feed_off_) * sizeof(int),
                                 buf_mtp_verify_hid_, 0, pending_feed_count_, cur_pos, false);
                cur_pos += pending_feed_count_;
            }
            mtp_pos_ = cur_pos;
            mtp_seeded_ = true;
            pending_sync_ = false;
            pending_path_noncontig_ = false;
        } else if (!mtp_seeded_) {
            encode_mtp_steps(enc, buf_token_ids_, 0, buf_mtp_last_hid_, 0, 1, mtp_pos_, false);
            mtp_pos_ += 1;
            mtp_seeded_ = true;
        }

        if (run_lm_head) {
            // buf_normed_ already holds FP16 normed root MTP hidden from pso_rmsnorm_dual_
            uint32_t V = 0u, n_tg = 0u;
            id rmap = encode_draft_lm_head(enc, 1u, V, n_tg);

            if (is_greedy && !need_dist && out_a0 < 0 && out_a1 < 0) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:static_cast<size_t>(out_c0) * sizeof(uint32_t) atIndex:1];
                [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
                return;
            }

            DraftBatchParams dbp{};
            dbp.B = 1u;
            dbp.V = V;
            dbp.n_parts = n_tg;
            dbp.inv_temp = is_greedy ? 1.0f : (1.0f / std::max(draft_temp, 1e-4f));
            dbp.margin = is_greedy ? 12.0f : (14.0f * std::max(draft_temp, 0.01f));
            dbp.seed_lo = static_cast<uint32_t>(round_seed & 0xFFFFFFFFull);
            dbp.seed_hi = static_cast<uint32_t>(round_seed >> 32);
            dbp.top_k = is_greedy ? 0u : static_cast<uint32_t>(std::max(0, scfg_topk));
            dbp.top_p = is_greedy ? 1.0f : draft_top_p;
            dbp.greedy = is_greedy ? 1u : 0u;
            dbp.out_tok_idx[0] = static_cast<uint32_t>(out_c0);
            dbp.out_alt0_idx[0] = out_a0;
            dbp.out_alt1_idx[0] = out_a1;
            dbp.out_dist_idx[0] = 0u;

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mtp_sample_draft_batch_];
            [enc setBuffer:(id<MTLBuffer>)buf_mtp_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_argmax_parts_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_draft_dists_ offset:0 atIndex:3];
            [enc setBytes:&dbp length:sizeof(dbp) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)rmap offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    };

    if (pending_sync_) {
        int* sync_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_mtp_sync_ids_ contents]);
        std::memcpy(sync_ptr, pending_feed_tokens_,
                    static_cast<size_t>(pending_feed_off_ + pending_feed_count_) * sizeof(int));
    }

    int parents[16] = {};
    int prefilled[16] = {};
    int M = 8;
    bool used_pld = false;
    bool linear_fast = false;
    int pre_draft_mtp_pos = mtp_pos_;

    // Pre-CB1 Suffix Fast-Path + Single-CB1 (d0+d1) + Multi-Branch SuffixCache + Bayesian Tree Solver
    SuffixResult sr0 = pld_enabled_ ? suffix_cache_.lookup(token_history_, anchor_token) : SuffixResult{};
    const int pld_min_match = is_moe_ ? 6 : 5;
    bool pre_cb1_suffix = (sr0.n_branches >= 1 && sr0.b[0].cont_len >= 5 && sr0.b[0].from_session &&
                           (is_greedy ? (sr0.b[0].match_len >= pld_min_match || (!is_moe_ && sr0.b[0].match_len >= 4 && sr0.b[0].count >= 2))
                                      : (sr0.b[0].match_len >= 6)));
    if (pre_cb1_suffix) {
        used_pld = true;
        linear_fast = true;
        M = std::min({MAX_VERIFY, max_emit, sr0.b[0].cont_len + 1});
        for (int d = 0; d < M - 1; ++d) { tid_ptr[d + 1] = sr0.b[0].cont[d]; prefilled[d + 1] = 1; }
        for (int i = 0; i < M; ++i) parents[i] = i - 1;

        @autoreleasepool {
            const int saved_rec_slot = rec_slot_;
            const int saved_pending_replay_m = pending_replay_m_;
            const bool saved_rec_wy0 = rec_slot_used_wy_[0];
            const bool saved_rec_wy1 = rec_slot_used_wy_[1];
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_root_sync(enc, 1, -1, -1, false);
            pre_draft_mtp_pos = mtp_pos_;
            if (moe_pager_) { paged_cb_ = cb; paged_enc_ = enc; }
            try {
                encode_chunk(enc, M, pre_pos, true, is_greedy, true, true, v_margin, false, -1, 0, v_rp);
            } catch (...) {
                paged_cb_ = nil; paged_enc_ = nil;
                throw;
            }
            if (moe_pager_) { cb = (id<MTLCommandBuffer>)paged_cb_; enc = (id<MTLComputeCommandEncoder>)paged_enc_; paged_cb_ = nil; paged_enc_ = nil; }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                mtp_pos_ = saved_mtp_pos_round;
                mtp_seeded_ = saved_mtp_seeded_round;
                pending_sync_ = saved_pending_sync_round;
                pending_path_noncontig_ = false;
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal MTP suffix-fast error: ") + [[cb.error localizedDescription] UTF8String]);
            }
        }
    } else {
        // Adaptive B=3 Tri-Branch Probe in CB #1 + Concurrent CB #2 Pre-Encoding
        // On sparse MoE, M=8 wide trees incur ~2.8x unique-expert cost so skip tri_probe to keep CB #1 lean!
        const bool tri_probe = !is_moe_ && (bs_enabled_ ? (mtp_alpha_ema_ < 0.78f)
                                                        : (mtp_alpha_ema_ < 0.78f && pre_pos >= 8192));
        const int probe1_p[3] = {-1, 0, 1};
        const int probe3_p[8] = {-1, 0, 1, 1, 0, 4, 0, 6};
        @autoreleasepool {
            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_root_sync(enc1, 1, tri_probe ? 4 : -1, tri_probe ? 6 : -1, true);
            pre_draft_mtp_pos = mtp_pos_;
            encode_mtp_tree_expand(enc1, tri_probe ? probe3_p : probe1_p, tri_probe ? 8 : 3,
                                   pre_draft_mtp_pos, is_greedy, draft_temp,
                                   scfg_topk, draft_top_p, cb1_seed, nullptr, 1, 2, 0, nullptr, nullptr, true);
            [enc1 endEncoding];
            [cb1 commit];

            // Speculatively pre-encode CB #2 on CPU while GPU executes CB #1
            const bool allow_pre_cb2 = (!moe_pager_) && (sparse_kv_budget_ == 0) && (max_emit >= 8);
            const int pre_M = (last_t7_m_ > 0) ? last_t7_m_ : (is_moe_ ? 2 : ((pre_pos >= 32768) ? 4 : 8));
            const bool pre_tree = (last_t7_m_ > 0) ? last_t7_tree_ : (!is_moe_);
            const int saved_rec_slot = rec_slot_;
            const int saved_pending_replay_m = pending_replay_m_;
            const bool saved_rec_wy0 = rec_slot_used_wy_[0];
            const bool saved_rec_wy1 = rec_slot_used_wy_[1];
            id<MTLCommandBuffer> cb2_pre = nil;
            if (allow_pre_cb2) {
                cb2_pre = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc_pre = [cb2_pre computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (pre_tree) {
                    TreeParams dummy_tp{};
                    dummy_tp.is_tree = 1u;
                    dummy_tp.n_nodes = static_cast<uint32_t>(pre_M);
                    dummy_tp.mask_base_pos = static_cast<uint32_t>(pre_pos);
                    dummy_tp.pad0 = 2u;
                    cur_tree_ = dummy_tp;
                }
                encode_chunk(enc_pre, pre_M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/pre_tree,
                             -1, 0, v_rp);
                cur_tree_ = TreeParams{};
                [enc_pre endEncoding];
            }

            [cb1 waitUntilCompleted];
            if (cb1.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                mtp_pos_ = saved_mtp_pos_round;
                mtp_seeded_ = saved_mtp_seeded_round;
                pending_sync_ = saved_pending_sync_round;
                pending_path_noncontig_ = false;
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal MTP cb1 error: ") + [[cb1.error localizedDescription] UTF8String]);
            }

            DraftDist* all_dd_mut = reinterpret_cast<DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);
            const DraftDist& d0 = all_dd_mut[0];
            const DraftDist& d1 = all_dd_mut[1];
            const float q0 = d0.q_top1;
            const float q1 = d1.q_top1;
            const int c0 = static_cast<int>(d0.sampled_id);
            const int c1 = static_cast<int>(d1.sampled_id);
            const int a0 = static_cast<int>(d0.alt_id[0]);
            const int a1 = static_cast<int>(d0.alt_id[1]);
            const int a2 = static_cast<int>(d0.alt_id[2]);
            const uint32_t ac0 = d0.alt_count;
            const int a1_0 = static_cast<int>(d1.alt_id[0]);
            const uint32_t ac1 = d1.alt_count;
            const float a = std::clamp(mtp_alpha_ema_, 0.25f, 0.92f);
            const float q1_a0 = (tri_probe && ac0 >= 1u) ? all_dd_mut[4].q_top1 : a;
            const int a0_c1   = (tri_probe && ac0 >= 1u) ? static_cast<int>(all_dd_mut[4].sampled_id) : -1;
            const float q1_a1 = (tri_probe && ac0 >= 2u) ? all_dd_mut[6].q_top1 : a;
            const int a1_c1   = (tri_probe && ac0 >= 2u) ? static_cast<int>(all_dd_mut[6].sampled_id) : -1;

            constexpr float fork_bias = 1.12f;
            auto lookup_prob = [](const DraftDist& dd, int tok) -> float {
                for (uint32_t i = 0; i < dd.count && i < 256u; ++i) {
                    if (static_cast<int>(dd.cands[i].id) == tok) return dd.cands[i].val;
                }
                return 0.0f;
            };
            // Under sampled decoding (!is_greedy), topology-planning probabilities MUST be strictly deterministic
            // functions of the sorted distribution `cands[]` (NEVER conditioned on random draws `c0`/`c1` via `alt_id[]`),
            // preventing optional-stopping selection bias between keeping vs discarding `c1`!
            const float p0_a0 = is_greedy ? ((ac0 >= 1u) ? lookup_prob(d0, a0) : 0.0f)
                                          : ((d0.count >= 2u) ? d0.cands[1].val : 0.0f);
            const float p0_a1 = is_greedy ? ((ac0 >= 2u) ? lookup_prob(d0, a1) : 0.0f)
                                          : ((d0.count >= 3u) ? d0.cands[2].val : 0.0f);
            const float p0_a2 = is_greedy ? ((ac0 >= 3u) ? lookup_prob(d0, a2) : 0.0f)
                                          : ((d0.count >= 4u) ? d0.cands[3].val : 0.0f);
            const float p1_a0 = is_greedy ? ((ac1 >= 1u) ? lookup_prob(d1, a1_0) : 0.0f)
                                          : ((d1.count >= 2u) ? d1.cands[1].val : 0.0f);

            SuffixResult sr = pld_enabled_ ? suffix_cache_.lookup(token_history_, anchor_token, c0) : SuffixResult{};

            int skip_expand[16] = {};
            int exp_start_d = 1;
            int exp_kv_cur = tri_probe ? 3 : 1;
            int exp_kv_slot[16];
            int exp_hid_alias[16];
            uint32_t exp_kv_mask[16] = {};
            for (int i = 0; i < 16; ++i) { exp_kv_slot[i] = -1; exp_hid_alias[i] = -1; }
            exp_kv_slot[1] = 0;
            exp_kv_mask[1] = 1u;
            skip_expand[1] = 1;
            skip_expand[2] = 1;

            bool do_hybrid_pld = false;
            // Under sampled decoding (!is_greedy), gate s1_hit strictly independent of `c1` and verify deterministic
            // suffix node 2 (`prefilled[2] = 1`, dd0 = nullptr) unconditionally so acceptance is never double-counted!
            bool s1_hit = (sr.n_branches >= 1 && sr.b[0].cont_len >= 3 && sr.b[0].cont[0] == c0 &&
                           (is_greedy
                               ? (sr.b[0].match_len >= 4 || (sr.b[0].match_len == 3 && sr.b[0].cont_len >= 4 && sr.b[0].cont[1] == c1))
                               : ((sr.b[0].from_session && sr.b[0].match_len >= 4 && q0 >= 0.85f) ||
                                  (!sr.b[0].from_session && sr.b[0].match_len >= 6 && sr.b[0].cont_len >= 4 && q0 >= 0.85f))));
            if (s1_hit && max_depth >= 4 && sr.n_branches >= 2 && sr.b[0].match_len >= 4 && sr.b[0].cont_len >= 4 &&
                sr.b[1].match_len >= 4 && sr.b[1].cont_len >= 3 && q0 < 0.88f) {
                used_pld = true;
                const int t43[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                std::memcpy(parents, t43, sizeof(t43));
                for (int j = 0; j < 4; ++j) {
                    tid_ptr[1 + j] = sr.b[0].cont[j];
                    prefilled[1 + j] = (j == 0) ? 0 : 1;
                }
                for (int j = 0; j < 3; ++j) { tid_ptr[5 + j] = sr.b[1].cont[j]; prefilled[5 + j] = 1; }
            } else if (s1_hit) {
                used_pld = true;
                linear_fast = true;
                M = std::min({MAX_VERIFY, max_emit, sr.b[0].cont_len + 1});
                for (int d = 0; d < M - 1; ++d) {
                    tid_ptr[d + 1] = sr.b[0].cont[d];
                    prefilled[d + 1] = (d == 0) ? 0 : 1;
                }
                for (int i = 0; i < M; ++i) parents[i] = i - 1;
            } else if (max_depth >= 4 && sr.n_branches >= 1 && sr.b[0].cont_len >= (is_moe_ ? 5 : 3) && sr.b[0].cont[0] != c0 &&
                       ((sr.b[0].match_len >= (is_moe_ ? 6 : 4) && q0 < 0.985f) ||
                        (!is_moe_ && sr.b[0].from_session && sr.b[0].match_len == 3 && q0 < 0.95f))) {
                const int t_hyb[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                std::memcpy(parents, t_hyb, sizeof(t_hyb));
                tid_ptr[5] = sr.b[0].cont[0]; prefilled[5] = 1; skip_expand[5] = 1;
                tid_ptr[6] = sr.b[0].cont[1]; prefilled[6] = 1; skip_expand[6] = 1;
                tid_ptr[7] = sr.b[0].cont[2]; prefilled[7] = 1; skip_expand[7] = 1;
                exp_start_d = 2;
                do_hybrid_pld = true;
                used_pld = true;
            } else {
                // Hardware-adaptive Bayesian E[accepted tokens] / ms(topo) across M in {2, 3, 4, 5, 6, 8}
                // Driven directly by estimate_verify_ms(M) (calibrated for reg4d + qmv_mr) + live ema_cb2_ms_!
                const float bw_scale = 546.0f / std::clamp(static_cast<float>(ctx_.estimated_bandwidth_gbs()), 60.0f, 1200.0f);
                const float eff_inter_f = is_moe_
                    ? (static_cast<float>(moe_top_k_) * static_cast<float>(moe_intermediate_size_) +
                       static_cast<float>(shared_expert_intermediate_size_))
                    : static_cast<float>(intermediate_size_);
                const float model_scale = std::clamp(
                    (static_cast<float>(num_layers_) / 64.0f) *
                    (static_cast<float>(hidden_size_) * eff_inter_f / (5120.0f * 17408.0f)),
                    0.05f, 4.0f);
                const int eff_kv = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_ + 2048)
                    ? sparse_kv_budget_
                    : pre_pos;
                const float ctx_frac = static_cast<float>(eff_kv) / 126976.0f;
                const float kv_scale = (kv_bits_ == 16) ? 1.75f : ((kv_bits_ == 4) ? 0.62f : 1.0f);
                const float mtp_frac = ctx_frac;
                const float mtp_kv_scale = (mtp_kv_bits_ == 4) ? 0.62f : kv_scale;
                const float mtp_h_scale = std::clamp(static_cast<float>(hidden_size_) / 5120.0f, 0.35f, 1.5f);
                const float mtp_cb1  = (1.9f * mtp_h_scale * bw_scale) + ((eff_kv >= 1024) ? ((tri_probe ? 2.4f : 2.0f) * mtp_frac * mtp_kv_scale * bw_scale) : (tri_probe ? 0.13f : 0.0f));
                const float p_b2 = is_apple7_ ? 55.3f : 34.4f;
                const float p_b3 = is_apple7_ ? 61.9f : 38.0f;
                const float p_b4 = is_apple7_ ? 61.9f : 39.9f;
                const float p_b8 = is_apple7_ ? 63.4f : 41.9f;
                const float prior_m8 = is_moe_
                    ? static_cast<float>(moe_verify_base_prior_ms(8))
                    : ((p_b8 + 1.0f) * model_scale * bw_scale);
                const float ema_ratio = (ema_cb2_ms_ > 0.0f) ? std::clamp(ema_cb2_ms_ / std::max(prior_m8, 1.0f), 0.72f, 1.38f) : 1.0f;
                const float quest_ovh = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_ + 2048) ? (0.5f * static_cast<float>(pre_pos) / 126976.0f) : 0.0f;
                auto verify_m_ms = [&](int m) -> float {
                    const float base_only = is_moe_
                        ? static_cast<float>(moe_verify_base_prior_ms(m))
                        : (((m == 2) ? p_b2 : ((m == 3) ? p_b3 : ((m <= 4) ? p_b4 : p_b8))) * model_scale * bw_scale);
                    const float prior_bm  = is_moe_
                        ? base_only
                        : (((m == 2) ? (p_b2 + 0.9f) : ((m == 3) ? (p_b3 + 0.9f) : ((m <= 4) ? (p_b4 + 0.9f) : (p_b8 + 1.0f)))) * model_scale * bw_scale);
                    const float est_tot   = static_cast<float>(estimate_verify_ms(m, /*is_wide=*/false));
                    const float est_attn  = std::max(0.0f, est_tot - base_only);
                    return prior_bm * ema_ratio + est_attn + quest_ovh + mtp_cb1;
                };
                const float verify_m1 = verify_m_ms(1);
                const float verify_m2 = verify_m_ms(2);
                const float verify_m3 = verify_m_ms(3);
                const float verify_m4 = verify_m_ms(4);
                const float verify_m5 = verify_m_ms(5);
                const float verify_m8 = verify_m_ms(8);
                const float wave_b1  = (bs_enabled_ ? 0.80f : 0.85f) * mtp_h_scale * bw_scale + ((eff_kv >= 1024) ? (1.15f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                const float wave_b2  = (bs_enabled_ ? 0.92f : 1.05f) * mtp_h_scale * bw_scale + ((eff_kv >= 1024) ? (1.35f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                const float wave_b3  = (bs_enabled_ ? 0.95f : 1.15f) * mtp_h_scale * bw_scale + ((eff_kv >= 1024) ? (1.55f * mtp_frac * mtp_kv_scale * bw_scale) : 0.0f);
                auto ovl_for = [&](int m) -> float { return (allow_pre_cb2 && m == pre_M) ? 0.05f : 0.65f; };
                auto m1_cost = [&](float w_ms) { return verify_m1 + std::max(ovl_for(1), w_ms); };
                auto m2_cost = [&](float w_ms) { return verify_m2 + std::max(ovl_for(2), w_ms); };
                auto m3_cost = [&](float w_ms) { return verify_m3 + std::max(ovl_for(3), w_ms); };
                auto m4_cost = [&](float w_ms) { return verify_m4 + std::max(ovl_for(4), w_ms); };
                auto m5_cost = [&](float w_ms) { return verify_m5 + std::max(ovl_for(5), w_ms); };
                auto m8_cost = [&](float w_ms) { return verify_m8 + std::max(ovl_for(8), w_ms); };

                // 1-layer MTP depth-1 logits come from MTP's own hidden state (slightly flatter than target),
                // so floor q1 mildly with 0.28*a on dense models (tighter 0.10*a on MoE where each extra M costs +3ms!).
                const float q1_eff = std::max(q1, (is_moe_ ? 0.10f : 0.28f) * a);
                const float p01 = q0 * q1_eff;
                // Per-hop compounding survival for 1-layer MTP autoregression (preserves M=8 on
                // high-confidence short-context streaks while downsizing to M=4..5 at 32k-128k).
                const float d2 = a * 0.88f;
                const float d3 = d2 * (a * 0.84f);
                const float d4 = d3 * (a * 0.80f);
                const float d5 = d4 * (a * 0.76f);
                const float d6 = d5 * (a * 0.72f);

                float e_lin7 = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4 + d5 + d6);
                float r_lin7 = e_lin7 / m8_cost(5.0f * wave_b1);
                float e_lin5 = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4);
                float r_lin5 = e_lin5 / m8_cost(3.0f * wave_b1);
                float e_f1   = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * q0 * p1_a0 * (1.0f + d2 + d3);
                float r_f1   = (ac1 >= 1u && p1_a0 > 0.03f) ? (e_f1 / m8_cost(2.0f * wave_b2)) : -1.0f;
                float e_r52  = 1.0f + q0 + p01 * (1.0f + d2 + d3 + d4) + fork_bias * p0_a0 * (1.0f + q1_a0);
                float c_r52  = tri_probe ? m8_cost(3.0f * wave_b1) : m8_cost(wave_b2 + 2.0f * wave_b1);
                float r_r52  = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_r52 / c_r52) : -1.0f;
                float e_r43  = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * p0_a0 * (1.0f + q1_a0 * (1.0f + d2));
                float c_r43  = tri_probe ? m8_cost(wave_b2 + wave_b1) : m8_cost(2.0f * wave_b2);
                float r_r43  = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_r43 / c_r43) : -1.0f;
                float e_df   = 1.0f + q0 + p01 * (1.0f + d2 + d3) + fork_bias * (q0 * p1_a0 + p0_a0 * (1.0f + q1_a0));
                float c_df   = tri_probe ? m8_cost(2.0f * wave_b1) : m8_cost(wave_b2 + wave_b1);
                float r_df   = (ac0 >= 1u && ac1 >= 1u && p0_a0 > 0.03f && p1_a0 > 0.03f) ? (e_df / c_df) : -1.0f;
                float e_r3w  = 1.0f + q0 + p01 * (1.0f + d2) + fork_bias * (p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1));
                float c_r3w  = tri_probe ? m8_cost(wave_b1) : m8_cost(wave_b3);
                float r_r3w  = (ac0 >= 2u && p0_a1 > 0.03f) ? (e_r3w / c_r3w) : -1.0f;
                float e_t3z  = 1.0f + q0 + p01 + fork_bias * (q0 * p1_a0 + p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1));
                float r_t3z  = (tri_probe && ac0 >= 2u && ac1 >= 1u && p0_a1 > 0.03f && p1_a0 > 0.03f) ? (e_t3z / m8_cost(0.0f)) : -1.0f;
                float e_r4w  = 1.0f + q0 + p01 + fork_bias * (p0_a0 * (1.0f + q1_a0) + p0_a1 * (1.0f + q1_a1) + p0_a2);
                float r_r4w  = (tri_probe && ac0 >= 3u && p0_a2 > 0.03f) ? (e_r4w / m8_cost(0.0f)) : -1.0f;

                // M = 4 topologies (always eligible: qmv_mr SwiGLU + 1xBQ24 reg4d is faster than M=8 at ALL contexts!)
                float e_m4_l3   = 1.0f + q0 + p01 * (1.0f + d2);
                float r_m4_l3   = e_m4_l3 / m4_cost(wave_b1);
                float e_m4_rf21 = 1.0f + q0 + p01 + fork_bias * p0_a0;
                float r_m4_rf21 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m4_rf21 / m4_cost(0.0f)) : -1.0f;
                float e_m4_df1  = 1.0f + q0 + p01 + fork_bias * q0 * p1_a0;
                float r_m4_df1  = (ac1 >= 1u && p1_a0 > 0.03f) ? (e_m4_df1 / m4_cost(0.0f)) : -1.0f;
                float e_m4_r3w  = 1.0f + q0 + fork_bias * (p0_a0 + p0_a1);
                float r_m4_r3w  = (ac0 >= 2u && p0_a1 > 0.03f) ? (e_m4_r3w / m4_cost(0.0f)) : -1.0f;
                float e_m4_rf12 = 1.0f + q0 + fork_bias * p0_a0 * (1.0f + q1_a0);
                float r_m4_rf12 = (tri_probe && ac0 >= 1u && p0_a0 > 0.03f) ? (e_m4_rf12 / m4_cost(0.0f)) : -1.0f;

                // M = 2, 3, 5 topologies (unlock qmv_mr M=2..3 full-model speedup + 2xBQ16 M=5 reg4d!)
                float e_m2_l1   = 1.0f + q0;
                float r_m2_l1   = e_m2_l1 / m2_cost(0.0f);
                float e_m3_l2   = 1.0f + q0 + p01;
                float r_m3_l2   = e_m3_l2 / m3_cost(0.0f);
                float e_m3_rf   = 1.0f + q0 + fork_bias * p0_a0;
                float r_m3_rf   = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m3_rf / m3_cost(0.0f)) : -1.0f;
                float e_m5_l4   = 1.0f + q0 + p01 * (1.0f + d2 + d3);
                float r_m5_l4   = e_m5_l4 / m5_cost(2.0f * wave_b1);
                float e_m5_rf31 = 1.0f + q0 + p01 * (1.0f + d2) + fork_bias * p0_a0;
                float r_m5_rf31 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m5_rf31 / m5_cost(wave_b1)) : -1.0f;
                float e_m5_rf22 = 1.0f + q0 + p01 + fork_bias * p0_a0 * (1.0f + q1_a0);
                float r_m5_rf22 = (ac0 >= 1u && p0_a0 > 0.03f) ? (e_m5_rf22 / m5_cost(tri_probe ? 0.0f : wave_b1)) : -1.0f;

                // M = 1 adaptive fallback (for MoE when q0 is very low so M=2 costs more per token than M=1)
                float r_m1_l0   = is_moe_ ? (1.0f / m1_cost(0.0f)) : -1.0f;

                float scores[21] = {r_lin7, r_lin5, r_f1, r_r52, r_r43, r_df, r_r3w, r_t3z, r_r4w,
                                    r_m4_l3, r_m4_rf21, r_m4_df1, r_m4_r3w, r_m4_rf12,
                                    r_m2_l1, r_m3_l2, r_m3_rf, r_m5_l4, r_m5_rf31, r_m5_rf22, r_m1_l0};
                constexpr int kTopoMaxDepth[21] = {7, 5, 4, 5, 4, 4, 3, 2, 2,
                                                   3, 2, 2, 1, 2,
                                                   1, 2, 1, 4, 3, 2, 0};
                for (int k = 0; k < 21; ++k) {
                    if (kTopoMaxDepth[k] > max_depth) scores[k] = -1.0f;
                }
                int best = 0;
                for (int k = 1; k < 21; ++k) if (scores[k] > scores[best]) best = k;

                if (scores[best] < 0.0f) {
                    // Tight max_spec_tokens_ fallback (e.g. max_spec_tokens_ == 2/3): exact depth <= max_depth!
                    if (max_depth == 1 && ac0 >= 1u) {
                        M = (ac0 >= 2u) ? 4 : 3;
                        parents[0] = -1; parents[1] = 0; parents[2] = 0; parents[3] = 0;
                        tid_ptr[2] = a0; skip_expand[2] = 1;
                        if (M == 4) { tid_ptr[3] = a1; skip_expand[3] = 1; }
                        exp_start_d = 16;
                    } else {
                        linear_fast = true;
                        M = std::clamp(max_emit, 2, 8);
                        for (int i = 0; i < M; ++i) parents[i] = i - 1;
                        exp_start_d = (M > 3) ? 2 : 16;
                    }
                } else if (best == 0) {
                    linear_fast = true; M = 8;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 1) {
                    linear_fast = true; M = 6;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 2) {
                    const int tf1[8] = {-1, 0, 1, 2, 3, 1, 5, 6};
                    std::memcpy(parents, tf1, sizeof(tf1));
                    tid_ptr[5] = a1_0; skip_expand[5] = 1;
                    exp_start_d = 2;
                } else if (best == 3) {
                    const int t52[8] = {-1, 0, 1, 2, 3, 4, 0, 6};
                    std::memcpy(parents, t52, sizeof(t52));
                    tid_ptr[6] = a0; skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[7] = a0_c1; skip_expand[7] = 1;
                        all_dd_mut[6] = all_dd_mut[4];
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 4) {
                    const int t43[8] = {-1, 0, 1, 2, 3, 0, 5, 6};
                    std::memcpy(parents, t43, sizeof(t43));
                    tid_ptr[5] = a0; skip_expand[5] = 1;
                    if (tri_probe) {
                        tid_ptr[6] = a0_c1; skip_expand[6] = 1;
                        all_dd_mut[5] = all_dd_mut[4];
                        exp_kv_slot[5] = 1;
                        exp_kv_mask[5] = 2u;
                        exp_hid_alias[5] = 4;
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 5) {
                    const int tdf[8] = {-1, 0, 1, 2, 3, 1, 0, 6};
                    std::memcpy(parents, tdf, sizeof(tdf));
                    tid_ptr[5] = a1_0; skip_expand[5] = 1;
                    tid_ptr[6] = a0;   skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[7] = a0_c1; skip_expand[7] = 1;
                        all_dd_mut[6] = all_dd_mut[4];
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 6) {
                    const int t3w[8] = {-1, 0, 1, 2, 0, 4, 0, 6};
                    std::memcpy(parents, t3w, sizeof(t3w));
                    tid_ptr[4] = a0; skip_expand[4] = 1;
                    tid_ptr[6] = a1; skip_expand[6] = 1;
                    if (tri_probe) {
                        tid_ptr[5] = a0_c1; skip_expand[5] = 1;
                        tid_ptr[7] = a1_c1; skip_expand[7] = 1;
                        exp_start_d = 2;
                    } else {
                        exp_start_d = 1;
                    }
                } else if (best == 7) {
                    std::memcpy(parents, probe3_p, sizeof(probe3_p));
                    exp_start_d = 16;
                } else if (best == 8) {
                    const int tr4w[8] = {-1, 0, 1, 0, 3, 0, 5, 0};
                    std::memcpy(parents, tr4w, sizeof(tr4w));
                    DraftDist dd_a0 = all_dd_mut[4];
                    DraftDist dd_a1 = all_dd_mut[6];
                    tid_ptr[3] = a0;    skip_expand[3] = 1;
                    tid_ptr[4] = a0_c1; skip_expand[4] = 1;
                    tid_ptr[5] = a1;    skip_expand[5] = 1;
                    tid_ptr[6] = a1_c1; skip_expand[6] = 1;
                    tid_ptr[7] = a2;    skip_expand[7] = 1;
                    all_dd_mut[3] = dd_a0;
                    all_dd_mut[5] = dd_a1;
                    exp_start_d = 16;
                } else if (best == 9) {
                    linear_fast = true; M = 4;
                    for (int i = 0; i < M; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 10) {
                    M = 4;
                    const int tm4rf[4] = {-1, 0, 1, 0};
                    std::memcpy(parents, tm4rf, sizeof(tm4rf));
                    tid_ptr[3] = a0; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 11) {
                    M = 4;
                    const int tm4df[4] = {-1, 0, 1, 1};
                    std::memcpy(parents, tm4df, sizeof(tm4df));
                    tid_ptr[3] = a1_0; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 12) {
                    M = 4;
                    const int tm4w[4] = {-1, 0, 0, 0};
                    std::memcpy(parents, tm4w, sizeof(tm4w));
                    tid_ptr[2] = a0; skip_expand[2] = 1;
                    tid_ptr[3] = a1; skip_expand[3] = 1;
                    exp_start_d = 16;
                } else if (best == 13) {
                    M = 4;
                    const int tm4rf12[4] = {-1, 0, 0, 2};
                    std::memcpy(parents, tm4rf12, sizeof(tm4rf12));
                    tid_ptr[2] = a0;    skip_expand[2] = 1;
                    tid_ptr[3] = a0_c1; skip_expand[3] = 1;
                    all_dd_mut[2] = all_dd_mut[4];
                    exp_start_d = 16;
                } else if (best == 14) {
                    linear_fast = true; M = 2;
                    parents[0] = -1; parents[1] = 0;
                    exp_start_d = 16;
                } else if (best == 15) {
                    linear_fast = true; M = 3;
                    parents[0] = -1; parents[1] = 0; parents[2] = 1;
                    exp_start_d = 16;
                } else if (best == 16) {
                    M = 3;
                    parents[0] = -1; parents[1] = 0; parents[2] = 0;
                    tid_ptr[2] = a0; skip_expand[2] = 1;
                    exp_start_d = 16;
                } else if (best == 17) {
                    linear_fast = true; M = 5;
                    for (int i = 0; i < 5; ++i) parents[i] = i - 1;
                    exp_start_d = 2;
                } else if (best == 18) {
                    M = 5;
                    const int tm5rf31[5] = {-1, 0, 1, 2, 0};
                    std::memcpy(parents, tm5rf31, sizeof(tm5rf31));
                    tid_ptr[4] = a0; skip_expand[4] = 1;
                    exp_start_d = 2;
                } else if (best == 20) {
                    linear_fast = true; M = 1;
                    parents[0] = -1;
                    exp_start_d = 16;
                } else {
                    M = 5;
                    const int tm5rf22[5] = {-1, 0, 1, 0, 3};
                    std::memcpy(parents, tm5rf22, sizeof(tm5rf22));
                    tid_ptr[3] = a0; skip_expand[3] = 1;
                    if (tri_probe) {
                        tid_ptr[4] = a0_c1; skip_expand[4] = 1;
                        all_dd_mut[3] = all_dd_mut[4];
                        exp_start_d = 16;
                    } else {
                        exp_start_d = 1;
                    }
                }
            }

            // CB #2: Pipelined split + instant commit of pre-encoded cb2_pre on (M, is_tree) hit
            double prof_cb2a_gpu = 0.0, prof_cb2b_gpu = 0.0;
            const bool need_expand = (!used_pld || do_hybrid_pld) && (exp_start_d < 16);
            id<MTLCommandBuffer> cb2a = nil;
            if (need_expand) {
                cb2a = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2a = [cb2a computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_mtp_tree_expand(enc2a, parents, M, pre_draft_mtp_pos, is_greedy, draft_temp, scfg_topk, draft_top_p,
                                       cb2a_seed, skip_expand, exp_start_d, 16, exp_kv_cur, exp_kv_slot, exp_kv_mask, false, exp_hid_alias);
                [enc2a endEncoding];
                [cb2a commit];
            }
            TreeParams final_tp{};
            if (!linear_fast) {
                final_tp = make_tree_params(parents, M, static_cast<uint32_t>(pre_pos));
            }
            const bool pre_uses_wy = (pre_M <= 8 && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                      buf_rec_wy_k_[0] != nil && buf_gdn_tree_wy_params_ != nil &&
                                      pso_gdn_tree_wy_verify_m8_ != nil && pso_gdn_tree_wy_commit_ != nil);
            const bool pre_hit = (cb2_pre != nil) && (M == pre_M) && ((!linear_fast) == pre_tree) &&
                                 (!pre_tree || pre_uses_wy || final_tp.pad0 <= 2u);
            id<MTLCommandBuffer> cb2 = nil;
            auto t_paged_verify0 = std::chrono::steady_clock::now();
            if (pre_hit) {
                if (pre_tree) {
                    std::memcpy([(id<MTLBuffer>)buf_tree_params_ contents], &final_tp, sizeof(final_tp));
                    if (pre_uses_wy && buf_gdn_tree_wy_params_ != nil) {
                        GdnTreeWyParams wy_p{};
                        wy_p.M        = static_cast<uint32_t>(M);
                        wy_p.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
                        wy_p.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
                        wy_p.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
                        wy_p.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
                        wy_p.v_stride = static_cast<uint32_t>(lin_conv_dim_);
                        wy_p.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
                        for (int t = 0; t < 8; ++t) {
                            wy_p.parent[t] = final_tp.parent[t];
                            wy_p.mask[t]   = 0u;
                        }
                        std::memcpy([(id<MTLBuffer>)buf_gdn_tree_wy_params_ contents], &wy_p, sizeof(wy_p));
                    }
                    uint32_t mn_qp = 0u, mx_kv = 0u;
                    fill_dag_masks_from_tree(final_tp, reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]), mn_qp, mx_kv);
                }
                cb2 = cb2_pre;
                [cb2 commit];
            } else {
                if (cb2_pre != nil) {
                    rec_slot_ = saved_rec_slot;
                    pending_replay_m_ = saved_pending_replay_m;
                    rec_slot_used_wy_[0] = saved_rec_wy0;
                    rec_slot_used_wy_[1] = saved_rec_wy1;
                }
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!linear_fast) cur_tree_ = final_tp;
                if (moe_pager_) { paged_cb_ = cb2; paged_enc_ = enc2; }
                try {
                    encode_chunk(enc2, M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                                 -1, 0, v_rp);
                } catch (...) {
                    paged_cb_ = nil; paged_enc_ = nil;
                    cur_tree_ = TreeParams{};
                    throw;
                }
                if (moe_pager_) { cb2 = (id<MTLCommandBuffer>)paged_cb_; enc2 = (id<MTLComputeCommandEncoder>)paged_enc_; paged_cb_ = nil; paged_enc_ = nil; }
                cur_tree_ = TreeParams{};
                [enc2 endEncoding];
                [cb2 commit];
            }
            last_t7_m_ = M;
            last_t7_tree_ = !linear_fast;
            [cb2 waitUntilCompleted];
            const double paged_verify_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_paged_verify0).count();
            if ((cb2a && cb2a.error) || cb2.error) {
                rec_slot_ = saved_rec_slot;
                pending_replay_m_ = saved_pending_replay_m;
                rec_slot_used_wy_[0] = saved_rec_wy0;
                rec_slot_used_wy_[1] = saved_rec_wy1;
                if (saved_pending_replay_m > 0) {
                    // cb1 already synced MTP KV & compacted non-contig paths; re-arm pending_sync_ ONLY for GDN replay!
                    pending_sync_ = true;
                    pending_seed_first_ = false;
                    pending_feed_count_ = 0;
                    pending_mtp_pos_ = mtp_pos_;
                    pending_path_noncontig_ = false;
                }
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                if (cb2a && cb2a.error) throw std::runtime_error(std::string("Metal MTP expand error: ") + [[cb2a.error localizedDescription] UTF8String]);
                throw std::runtime_error(std::string("Metal MTP verify error: ") + [[cb2.error localizedDescription] UTF8String]);
            }

            // Update shared CB #2 non-attention base EMA smoothly from hardware prior across ALL M in 1..8
            const double cb2_ms = moe_pager_ ? paged_verify_ms : ((cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0);
            if (cb2_ms > 2.0 && cb2_ms < 500.0 && M >= 1 && M <= 8) {
                const float bw_s = 546.0f / std::clamp(static_cast<float>(ctx_.estimated_bandwidth_gbs()), 60.0f, 1200.0f);
                const float ms_s = std::clamp(
                    (static_cast<float>(num_layers_) / 64.0f) *
                    (static_cast<float>(hidden_size_) * static_cast<float>(intermediate_size_) / (5120.0f * 17408.0f)),
                    0.05f, 4.0f);
                const float p_b2_u = is_apple7_ ? 55.3f : 34.4f;
                const float p_b3_u = is_apple7_ ? 61.9f : 38.0f;
                const float p_b4_u = is_apple7_ ? 61.9f : 39.9f;
                const float p_b8_u = is_apple7_ ? 63.4f : 41.9f;
                const float base_only = is_moe_
                    ? static_cast<float>(moe_verify_base_prior_ms(M))
                    : (((M == 2) ? p_b2_u : ((M == 3) ? p_b3_u : ((M <= 4) ? p_b4_u : p_b8_u))) * ms_s * bw_s);
                const float prior_bm  = is_moe_
                    ? base_only
                    : (((M == 2) ? (p_b2_u + 0.9f) : ((M == 3) ? (p_b3_u + 0.9f) : ((M <= 4) ? (p_b4_u + 0.9f) : (p_b8_u + 1.0f)))) * ms_s * bw_s);
                const float prior_m8  = is_moe_
                    ? static_cast<float>(moe_verify_base_prior_ms(8))
                    : ((p_b8_u + 1.0f) * ms_s * bw_s);
                const float est_tot   = static_cast<float>(estimate_verify_ms(M, /*is_wide=*/false));
                const float est_a     = std::max(0.0f, est_tot - base_only);
                const float obs_raw   = (static_cast<float>(cb2_ms) - est_a) * (prior_m8 / std::max(prior_bm, 1.0f));
                const float obs = std::clamp(obs_raw, 0.70f * prior_m8, 1.50f * prior_m8);
                const float cur = (ema_cb2_ms_ > 0.0f) ? ema_cb2_ms_ : prior_m8;
                ema_cb2_ms_ = 0.85f * cur + 0.15f * obs;
            }

            if (rawmetal_profile_enabled()) {
                const double prof_cb1_gpu = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;
                if (cb2a) prof_cb2a_gpu = (cb2a.GPUEndTime - cb2a.GPUStartTime) * 1000.0;
                prof_cb2b_gpu = cb2_ms;
                const uint32_t* pr0 = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
                int tgt0 = static_cast<int>(pr0[0]);
                int hit_rank = (tgt0 == c0) ? 0 : ((ac0 >= 1u && tgt0 == a0) ? 1 : ((ac0 >= 2u && tgt0 == a1) ? 2 : ((ac0 >= 3u && tgt0 == static_cast<int>(d0.alt_id[2])) ? 3 : -1)));
                std::fprintf(stderr, "[mtp_prof] pos=%d M=%d lin=%d pld=%d pre=%d q0=%.3f p0a0=%.3f p0a1=%.3f q1=%.3f ema=%.3f hit0=%d cb1=%.2f cb2a=%.2f cb2b=%.2f\n",
                             pre_pos, M, linear_fast ? 1 : 0, used_pld ? 1 : 0, pre_hit ? 1 : 0, q0, p0_a0, p0_a1, q1, mtp_alpha_ema_, hit_rank, prof_cb1_gpu, prof_cb2a_gpu, prof_cb2b_gpu);
            }
        }
    }

    // Exact Lossless Tree Verification (Greedy = bit-exact argmax, Sampled = SpecInfer Theorem 1!)
    int children[16][4];
    int n_child[16] = {};
    for (int t = 1; t < M; ++t) {
        int p = parents[t];
        if (p >= 0 && n_child[p] < 4) children[p][n_child[p]++] = t;
    }

    const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
    const float* all_logits = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_mtp_logits_ contents]);
    const LogitCand* all_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]);
    const uint32_t* cand_cnts = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]);
    const DraftDist* draft_dists = reinterpret_cast<const DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);

    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    uint32_t win_path[16];
    int win_len = 0;
    win_path[win_len++] = 0u;
    int cur = 0;
    int accepted = 0;
    int bonus_tok = 0;

    while (true) {
        int nc = n_child[cur];
        if (nc == 0) {
            if (is_greedy) {
                bonus_tok = static_cast<int>(preds[cur]);
            } else {
                const float* row_lg = all_logits + static_cast<size_t>(cur) * vocab_size_;
                const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
                bonus_tok = sampler->sample_from_cands(row_cands, cand_cnts[cur], MAX_VERIFY_CANDS, row_lg, vocab_size_);
            }
            out_tokens.push_back(bonus_tok);
            break;
        }

        int ch_toks[4];
        for (int b = 0; b < nc; ++b) ch_toks[b] = tid_ptr[children[cur][b]];

        if (is_greedy) {
            int target_tok = static_cast<int>(preds[cur]);
            int hit = -1;
            for (int b = 0; b < nc; ++b) {
                if (ch_toks[b] == target_tok) { hit = b; break; }
            }
            if (hit >= 0) {
                if (is_eos_token(target_tok)) {
                    // Stop cleanly at mid-batch EOS: emit EOS as final uncommitted token (zero post-EOS state!)
                    bonus_tok = target_tok;
                    out_tokens.push_back(bonus_tok);
                    break;
                }
                int nxt = children[cur][hit];
                out_tokens.push_back(target_tok);
                win_path[win_len++] = static_cast<uint32_t>(nxt);
                ++accepted;
                cur = nxt;
            } else {
                bonus_tok = target_tok;
                out_tokens.push_back(bonus_tok);
                break;
            }
        } else {
            const float* row_lg = all_logits + static_cast<size_t>(cur) * vocab_size_;
            const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
            const DraftDist* dd0 = (prefilled[children[cur][0]] == 0) ? &draft_dists[cur] : nullptr;
            int chosen_b = -1;
            int tok = sampler->verify_tree_node_dist(
                row_cands, cand_cnts[cur], MAX_VERIFY_CANDS, row_lg, vocab_size_,
                ch_toks, nc, dd0, chosen_b
            );
            if (chosen_b >= 0) {
                if (is_eos_token(ch_toks[chosen_b])) {
                    bonus_tok = ch_toks[chosen_b];
                    out_tokens.push_back(bonus_tok);
                    break;
                }
                int nxt = children[cur][chosen_b];
                out_tokens.push_back(ch_toks[chosen_b]);
                sampler->observe(ch_toks[chosen_b]);
                win_path[win_len++] = static_cast<uint32_t>(nxt);
                ++accepted;
                cur = nxt;
            } else {
                bonus_tok = tok;
                out_tokens.push_back(bonus_tok);
                break;
            }
        }
    }

    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);
    if (!used_pld && M > 1) {
        int ndepth[16] = {};
        int max_d = 1;
        for (int t = 1; t < M; ++t) {
            ndepth[t] = (parents[t] >= 0) ? (ndepth[parents[t]] + 1) : 1;
            if (ndepth[t] > max_d) max_d = ndepth[t];
        }
        update_mtp_depth_ema(accepted, max_d);
    }

    pos_ = pre_pos + win_len;
    int win_toks[16] = {};
    for (int j = 0; j < win_len; ++j) {
        win_toks[j] = tid_ptr[win_path[j]];
        push_history_token(win_toks[j]);
    }

    bool is_contig = true;
    for (int j = 0; j < win_len; ++j) {
        if (win_path[j] != static_cast<uint32_t>(j)) { is_contig = false; break; }
    }
    if (is_contig) {
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, win_toks, win_len, rope_delta_, active_img_sig_);
        sync_page_table_gpu();
    } else {
        for (int j = 0; j < win_len; ++j) pending_win_tokens_[j] = win_toks[j];
    }

    // Lazy Fused GDN Replay: always commit win_len accepted tokens inside next round's verify pass (zero speculative state writes!)
    pending_replay_m_ = win_len;

    pending_sync_ = true;
    pending_path_noncontig_ = !is_contig;
    pending_kv_pre_pos_ = pre_pos;
    pending_path_len_ = static_cast<uint32_t>(win_len);
    for (int j = 0; j < win_len; ++j) pending_path_[j] = win_path[j];
    pending_seed_first_ = false;
    pending_mtp_pos_ = pre_draft_mtp_pos;
    pending_feed_count_ = win_len;
    pending_feed_off_ = 0;
    for (int j = 0; j < accepted; ++j) pending_feed_tokens_[j] = tid_ptr[win_path[j + 1]];
    pending_feed_tokens_[accepted] = bonus_tok;

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = accepted + 1;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = M - 1;
        stats->pld_hits = used_pld ? 1 : 0;
    }
}

void Qwen38Model::encode_dflash_capture(
    id enc_id, id src_hid_buf, int src_row_off, int dst_row_off, int n_rows, int slot_idx
) {
    if (n_rows <= 0 || slot_idx < 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    const DFlashConfig& dcfg = dflash_->config();
    DFlashCaptureParams cp{
        static_cast<uint32_t>(n_rows),
        static_cast<uint32_t>(hidden_size_),
        static_cast<uint32_t>(dcfg.target_layer_ids.size()),
        static_cast<uint32_t>(slot_idx),
        static_cast<uint32_t>(src_row_off),
        static_cast<uint32_t>(dst_row_off)
    };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_capture_hidden_];
    [enc setBuffer:(id<MTLBuffer>)src_hid_buf offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_df_capture_ offset:0 atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(ceil_div(cp.D, 4u), cp.M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen38Model::encode_dflash_context_commit(id enc_id, int cap_row_off, int n_rows, int pos_start,
                                               int rope_offset_override) {
    if (n_rows <= 0) return;
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const DFlashConfig& dcfg = dflash_->config();
    const uint32_t H = static_cast<uint32_t>(dcfg.hidden_size);
    const uint32_t Hkv = static_cast<uint32_t>(dcfg.num_kv_heads);
    const uint32_t D_h = static_cast<uint32_t>(dcfg.head_dim);
    const uint32_t win = static_cast<uint32_t>(dcfg.sliding_window);
    const int eff_rope_offset = (rope_offset_override == INT_MIN) ? rope_delta_ : rope_offset_override;
    const size_t n_tgt = dcfg.target_layer_ids.size();
    const Q4Weight fc_w = as_q4(dflash_->fc());
    const TensorView& hnorm = dflash_->hidden_norm();

    int done = 0;
    while (done < n_rows) {
        const int sub = std::min(n_rows - done, static_cast<int>(c_attn_));
        const uint32_t sub_u = static_cast<uint32_t>(sub);
        const size_t cap_off = static_cast<size_t>(cap_row_off + done) * n_tgt * hidden_size_ * sizeof(uint16_t);

        // 1+2. fc([sub, 25600] FP16) + Standard Qwen3 RMSNorm (NO +1.0) -> buf_normed_ ([sub, 5120] FP16)
        //      For decode sub=1..8, use 160-TG parallel Split-K reduce + RMSNorm (dflash_sk_reduce_sq_p1 +
        //      dflash_rmsnorm_apply_f16) when available (aliases buf_qkv_ as tmp_h_f32 and buf_df_o_ as part_sq,
        //      keeping CPU pre-gathered buf_df_h_ untouched!).
        const bool can_df_sk_mt =
            (pso_df_sk_reduce_sq_p1_ != nil && pso_df_rmsnorm_apply_f16_ != nil &&
             [(id<MTLBuffer>)buf_qkv_ length] >= static_cast<size_t>(sub_u) * H * sizeof(float) &&
             [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(sub_u, H));
        if (sub_u <= 8u && fc_w.out_dim == static_cast<uint32_t>(hidden_size_) && fc_w.in_dim >= 6144u &&
            (can_df_sk_mt || pso_df_sk_reduce_rmsnorm_f16_ != nil)) {
            const uint32_t sk = (sub_u == 1u) ? 2u : ((fc_w.in_dim >= 12288u) ? 8u : 2u);
            const bool fc_a16 = q4_is_aligned16(fc_w);
            QmmSkParams sp{sub_u, fc_w.out_dim, fc_w.in_dim, 0u, sk};
            if (sub_u == 1u) {
                id sk_pso = (fc_a16 && pso_qmv_q4_f16x_sk_a16_ != nil) ? pso_qmv_q4_f16x_sk_a16_ : pso_qmv_q4_f16x_sk_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)sk_pso];
                [enc setBuffer:(id<MTLBuffer>)fc_w.w.buffer offset:fc_w.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)fc_w.s.buffer offset:fc_w.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)fc_w.b.buffer offset:fc_w.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_df_capture_ offset:cap_off atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(fc_w.out_dim, 8u), 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                id sk_pso = (fc_a16 && pso_mma_qmm8_f16x_sk_a16_ != nil) ? pso_mma_qmm8_f16x_sk_a16_ : pso_mma_qmm8_f16x_sk_;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)sk_pso];
                [enc setBuffer:(id<MTLBuffer>)fc_w.w.buffer offset:fc_w.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)fc_w.s.buffer offset:fc_w.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)fc_w.b.buffer offset:fc_w.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_df_capture_ offset:cap_off atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(fc_w.out_dim, 32u), 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            if (can_df_sk_mt) {
                dflash_->encode_sk_reduce_rmsnorm(
                    enc, pso_df_sk_reduce_sq_p1_, pso_df_rmsnorm_apply_f16_,
                    hnorm, buf_sk_part_, 0, buf_qkv_, 0, buf_df_o_, 0, buf_normed_, 0, sub_u, sk);
            } else {
                DFlashSkNormParams snp{sub_u, H, sk, dcfg.rms_eps};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_sk_reduce_rmsnorm_f16_];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)hnorm.buffer offset:hnorm.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
                [enc setBytes:&snp length:sizeof(snp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(sub_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            encode_qmm_q4_f16x(enc, fc_w, buf_df_capture_, cap_off, buf_qkv_, 0, sub_u, false);
            barrier();

            DFlashNormParams np{sub_u, H, dcfg.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_rmsnorm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)hnorm.buffer offset:hnorm.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 3. Project context K/V for all 5 DFlash layers -> k_norm + full-dim D=128 RoPE -> FP16 ring buffer!
        // Batch all layers concurrently into disjoint slices of buf_qkv_ (K) and buf_z_ (V) (1 QMM wave + 1 barrier
        // -> 1 kv_write wave + 1 barrier instead of 5 sequential waves + 10 barriers!). Both buf_qkv_ & buf_z_ are
        // strictly byte-range disjoint from buf_normed_ in scratch_heap_.
        DFlashKvWriteParams kp{
            sub_u, Hkv, D_h, static_cast<uint32_t>(pos_start + done), win, dcfg.rope_theta, dcfg.rms_eps, eff_rope_offset
        };
        const size_t kv_slice_bytes = static_cast<size_t>(sub_u) * Hkv * D_h * sizeof(float);
        const size_t total_kv_bytes = kv_slice_bytes * static_cast<size_t>(dcfg.num_layers);
        const bool can_batch_kv =
            (H < 6144u) &&
            (total_kv_bytes <= [(id<MTLBuffer>)buf_qkv_ length]) &&
            (total_kv_bytes <= [(id<MTLBuffer>)buf_z_ length]);
        if (can_batch_kv) {
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                const size_t off = static_cast<size_t>(l) * kv_slice_bytes;
                encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_normed_, 0, buf_qkv_, off, sub_u, false);
                encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_normed_, 0, buf_z_,   off, sub_u, false);
            }
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_kv_write_];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                const size_t off = static_cast<size_t>(l) * kv_slice_bytes;
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_ offset:off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_z_   offset:off atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)dl.k_norm.buffer offset:dl.k_norm.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)df_k_cache_[l] offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)df_v_cache_[l] offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub_u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            barrier();
        } else {
            for (int l = 0; l < dcfg.num_layers; ++l) {
                const DFlashLayerWeights& dl = dflash_->layer(l);
                if (sub_u <= 8u && pso_df_qkv_fused_ != nil &&
                    dl.k_proj.in_dim > 0u && (dl.k_proj.in_dim & 63u) == 0u && dl.v_proj.in_dim == dl.k_proj.in_dim) {
                    dflash_->encode_qkv_fused(enc, pso_df_qkv_fused_, nullptr, dl.k_proj, dl.v_proj,
                                              buf_normed_, 0, nil, 0, buf_k_, 0, buf_v_, 0, sub_u);
                } else {
                    encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_normed_, 0, buf_k_, 0, sub_u, false);
                    encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_normed_, 0, buf_v_, 0, sub_u, false);
                    barrier();
                }

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_kv_write_];
                [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_v_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)dl.k_norm.buffer offset:dl.k_norm.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)df_k_cache_[l] offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)df_v_cache_[l] offset:0 atIndex:4];
                [enc setBytes:&kp length:sizeof(kp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub_u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            }
        }
        done += sub;
    }
}

void Qwen38Model::encode_dflash_context_commit_mrope(
    id enc_id, int cap_row_off, int n_rows, int pos_start, const int* pos3d_cap, int end_rope_delta
) {
    if (n_rows <= 0) return;
    if (!pos3d_cap) {
        encode_dflash_context_commit(enc_id, cap_row_off, n_rows, pos_start);
        return;
    }
    // Split captured rows into contiguous runs with constant 1D rope_offset = (pos3d_t - pos) so pre-image
    // and post-image text tokens get exact M-RoPE temporal positions matching decode `pos + rope_delta_`,
    // while image spans get causal monotonically increasing positions aligned to the following text span.
    int r = 0;
    while (r < n_rows) {
        const int t_r = pos3d_cap[static_cast<size_t>(r) * 3 + 0];
        const int d_r = t_r - (pos_start + r);
        // Check if this is an image span (consecutive tokens sharing identical temporal coordinate t_r)
        if (r + 1 < n_rows && pos3d_cap[static_cast<size_t>(r + 1) * 3 + 0] == t_r) {
            int end_img = r + 1;
            while (end_img < n_rows && pos3d_cap[static_cast<size_t>(end_img) * 3 + 0] == t_r) {
                ++end_img;
            }
            const int img_delta = (end_img < n_rows)
                ? (pos3d_cap[static_cast<size_t>(end_img) * 3 + 0] - (pos_start + end_img))
                : end_rope_delta;
            // Coalesce immediately-following text run sharing `img_delta` into one commit call
            int end_run = end_img;
            while (end_run < n_rows) {
                const int tr = pos3d_cap[static_cast<size_t>(end_run) * 3 + 0];
                if (end_run + 1 < n_rows && pos3d_cap[static_cast<size_t>(end_run + 1) * 3 + 0] == tr) break;
                if (tr - (pos_start + end_run) != img_delta) break;
                ++end_run;
            }
            encode_dflash_context_commit(enc_id, cap_row_off + r, end_run - r, pos_start + r, img_delta);
            r = end_run;
        } else {
            int end_txt = r + 1;
            while (end_txt < n_rows) {
                const int tr = pos3d_cap[static_cast<size_t>(end_txt) * 3 + 0];
                if (end_txt + 1 < n_rows && pos3d_cap[static_cast<size_t>(end_txt + 1) * 3 + 0] == tr) break;
                if (tr - (pos_start + end_txt) != d_r) break;
                ++end_txt;
            }
            encode_dflash_context_commit(enc_id, cap_row_off + r, end_txt - r, pos_start + r, d_r);
            r = end_txt;
        }
    }
}

void Qwen38Model::encode_dflash_draft_step(id enc_id, int start_pos, const DFlashInpaintArgs* inpaint) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const DFlashConfig& dcfg = dflash_->config();
    const uint32_t B   = static_cast<uint32_t>(dcfg.block_size);
    const uint32_t P   = B - 1u;
    const uint32_t H   = static_cast<uint32_t>(dcfg.hidden_size);
    const uint32_t Hq  = static_cast<uint32_t>(dcfg.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(dcfg.num_kv_heads);
    const uint32_t D_h = static_cast<uint32_t>(dcfg.head_dim);
    const uint32_t gs  = static_cast<uint32_t>(dcfg.conv_group_size);
    const uint32_t win = static_cast<uint32_t>(dcfg.sliding_window);
    const float eps    = dcfg.rms_eps;

    // 0. Deferred previous-step context commit (merges prior accepted target hiddens into this single CB!)
    if (df_pending_commit_ > 0) {
        encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
        df_kv_len_ = df_pending_pos_ + df_pending_commit_;
        df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        df_pending_commit_ = 0;
    }

    // 1. Embed [anchor_id, MASK / clamped inpaint tokens] using target embed_tokens_ -> buf_df_h_ (FP32 [B, H])
    if (!use_cpu_embed_) {
        if (inpaint != nullptr && pso_df_embed_inpaint_q4_ != nil) {
            DFlashInpaintArgs ia = *inpaint;
            if (ia.out_ids_buf == nil) ia.out_ids_buf = buf_df_ids_;
            if (ia.out_h_f32_buf == nil) ia.out_h_f32_buf = buf_df_h_;
            if (ia.block_size == 0u) ia.block_size = B;
            dflash_->encode_embed_inpaint_q4(enc, pso_df_embed_inpaint_q4_,
                                             embed_tokens_.w, embed_tokens_.s, embed_tokens_.b, ia);
            // Note: encode_embed_inpaint_q4 already emits MTLBarrierScopeBuffers.
        } else {
            EmbedParams ep{B, H, static_cast<uint32_t>(vocab_size_)};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
            [enc setBuffer:(id<MTLBuffer>)embed_tokens_.w.buffer offset:embed_tokens_.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)embed_tokens_.s.buffer offset:embed_tokens_.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)embed_tokens_.b.buffer offset:embed_tokens_.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_df_ids_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_df_h_ offset:0 atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }

    const int valid_ctx    = std::max(0, df_kv_len_ - df_ring_valid_from_);
    const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, dcfg.sliding_window));
    const uint32_t df_gqa  = Hq / std::max(1u, Hkv);
    const uint32_t num_splits = choose_split_kv(
        eff_ctx + B, B, Hq, Hkv, D_h, 0u,
        static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
        ctx_.estimated_bandwidth_gbs(),
        static_cast<uint32_t>(max_split_slots_));
    const DFlashNormParams np_b{B, H, eps};
    const DFlashConvParams cp_prep{B, H, gs, 0u};
    const uint32_t conv_prep_x = ((H & 3u) == 0u && (gs & 3u) == 0u) ? (H >> 2u) : H;
    const DFlashConvNormParams cnp_mid{B, H, gs, 1u, 0u, eps};
    const DFlashConvNormParams cnp_fin{B, H, gs, 1u, 1u, eps};
    const DFlashQkvPrepParams qkvp{B, Hq, Hkv, D_h, static_cast<uint32_t>(start_pos), dcfg.rope_theta, eps, rope_delta_};
    UnifiedAttnParams df_up{};
    df_up.Q_batch       = B;
    df_up.kv_len        = static_cast<uint32_t>(df_kv_len_);
    df_up.q_start_pos   = static_cast<uint32_t>(start_pos);
    df_up.num_splits    = num_splits;
    df_up.scale_log2    = (1.0f / std::sqrt(static_cast<float>(dcfg.head_dim))) * 1.4426950408889634f;
    df_up.window_size   = win;
    // Under mask_mode == 2u, sink_tokens carries df_ring_valid_from_ so DFlash never attends over
    // zero-filled / unpopulated ring slots after a restore!
    df_up.sink_tokens   = static_cast<uint32_t>(std::max(0, df_ring_valid_from_));
    df_up.ring_capacity = win;
    df_up.mask_mode     = 2u;
    df_up.mask_base_pos = static_cast<uint32_t>(start_pos);
    df_up.min_q_pos     = static_cast<uint32_t>(start_pos);
    df_up.max_q_pos     = static_cast<uint32_t>(start_pos) + B - 1u;
    df_up.num_q_heads   = Hq;
    df_up.num_kv_heads  = Hkv;
    df_up.head_dim      = D_h;
    df_up.flags         = UATTN_FLAG_OUT_F16 | UATTN_FLAG_Q_HALF_H8;

    // 2. 5 DFlash 2 Bidirectional Sliding-Window Decoder Layers with GroupedDynamicCausalConv
    // Initial Layer-0 Input RMSNorm (all subsequent 10 norms — 5 post-attn + 4 next-input + final norm —
    // are fused directly into dflash_conv_finish_add_rmsnorm_f16, cutting 10 launches & 10 barriers/round!)
    if (dcfg.num_layers > 0) {
        const DFlashLayerWeights& dl0 = dflash_->layer(0);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_df_h_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)dl0.input_layernorm.buffer offset:dl0.input_layernorm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_df_x_ offset:0 atIndex:2];
        [enc setBytes:&np_b length:sizeof(np_b) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const uint32_t conv_G = (gs > 0u) ? (H / gs) : 0u;
    const bool can_df_kp_conv =
        (pso_df_kp_conv_prep_ != nil && B >= 1u && B <= 8u &&
         dcfg.conv_kernel_size == 2 && conv_G > 0u && (H % gs) == 0u);
    const bool can_df_qkv = (pso_df_qkv_fused_ != nil);
    const bool can_df_oproj_conv =
        (pso_df_oproj_conv_fin_add_ != nil && pso_df_rmsnorm_apply_f16_ != nil &&
         B >= 1u && B <= 8u && dcfg.conv_kernel_size == 2 &&
         [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(B, H));
    const bool can_df_sk_conv =
        (pso_df_sk_conv_fin_add_p1_ != nil && pso_df_rmsnorm_apply_f16_ != nil &&
         B >= 1u && B <= 8u && dcfg.conv_kernel_size == 2 &&
         [(id<MTLBuffer>)buf_df_o_ length] >= DFlashEngine::part_sq_bytes(B, H));

    for (int l = 0; l < dcfg.num_layers; ++l) {
        const DFlashLayerWeights& dl = dflash_->layer(l);

        // 2a. Fused attn_conv kernel_projection + conv prepare (stage=0) -> buf_df_dyn_ & buf_df_x2_
        if (can_df_kp_conv && dl.attn_kernel_proj.out_dim == 4u * conv_G && dl.attn_kernel_proj.in_dim == H) {
            dflash_->encode_kernel_proj_conv_prep(
                enc, pso_df_kp_conv_prep_, dl.attn_kernel_proj, dl.attn_base_kernel,
                buf_df_x_, 0, buf_df_dyn_, 0, buf_df_x2_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.attn_kernel_proj), buf_df_x_, 0, buf_df_dyn_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_conv_prep_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_df_x_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_df_dyn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)dl.attn_base_kernel.buffer offset:dl.attn_base_kernel.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_df_x2_ offset:0 atIndex:3];
            [enc setBytes:&cp_prep length:sizeof(cp_prep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(conv_prep_x, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2b. Unified 1-grid Q+K+V projection -> q_norm/k_norm + full-dim D=128 RoPE
        if (can_df_qkv && dl.k_proj.in_dim > 0u && (dl.k_proj.in_dim & 63u) == 0u &&
            dl.q_proj.in_dim == dl.k_proj.in_dim && dl.v_proj.in_dim == dl.k_proj.in_dim) {
            dflash_->encode_qkv_fused(
                enc, pso_df_qkv_fused_, &dl.q_proj, dl.k_proj, dl.v_proj,
                buf_df_x2_, 0, buf_q_, 0, buf_k_, 0, buf_v_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.q_proj), buf_df_x2_, 0, buf_q_, 0, B, false);
            encode_qmm_q4_f16x(enc, as_q4(dl.k_proj), buf_df_x2_, 0, buf_k_, 0, B, false);
            encode_qmm_q4_f16x(enc, as_q4(dl.v_proj), buf_df_x2_, 0, buf_v_, 0, B, false);
            barrier();
        }

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_qkv_prep_];
        [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_v_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)dl.q_norm.buffer offset:dl.q_norm.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)dl.k_norm.buffer offset:dl.k_norm.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_df_q_h_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_df_kn_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_df_vn_ offset:0 atIndex:7];
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();

        // 2c. Bidirectional Sliding-Window GQA-4 AMX Attention (ring + noise; does NOT write noise to ring!)
        {
            const uint32_t df_n_qtiles = ceil_div(B * df_gqa, 16u);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_unified_attn_p1_];
            [enc setBuffer:(id<MTLBuffer>)buf_df_q_h_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)df_k_cache_[l] offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)df_v_cache_[l] offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)((num_splits == 1u) ? buf_df_attn_out_ : buf_split_o_) offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)((num_splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
            [enc setBytes:&df_up length:sizeof(df_up) atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:9];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:10];
            [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:11];
            [enc setBuffer:(id<MTLBuffer>)buf_df_kn_ offset:0 atIndex:12];
            [enc setBuffer:(id<MTLBuffer>)buf_df_vn_ offset:0 atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(df_n_qtiles, Hkv, num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();

            if (num_splits > 1u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_unified_attn_p2_];
                [enc setBuffer:(id<MTLBuffer>)buf_split_o_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_split_m_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_df_attn_out_ offset:0 atIndex:3];
                [enc setBytes:&df_up length:sizeof(df_up) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
            }
        }

        // 2d. Fused o_proj + attn_conv finish + residual add into buf_df_h_ + 160-TG post_attention_layernorm -> buf_df_x_
        if (can_df_oproj_conv && dl.o_proj.out_dim == H && dl.o_proj.in_dim > 0u && (dl.o_proj.in_dim & 63u) == 0u) {
            dflash_->encode_o_proj_conv_fin_norm(
                enc, pso_df_oproj_conv_fin_add_, pso_df_rmsnorm_apply_f16_,
                dl.o_proj, dl.attn_base_kernel, dl.post_attention_layernorm,
                buf_df_attn_out_, 0, buf_df_dyn_, 0, buf_df_h_, 0,
                buf_df_o_, 0, buf_df_x_, 0, B, 0u);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.o_proj), buf_df_attn_out_, 0, buf_df_o_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_conv_fin_norm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_df_o_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_df_dyn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)dl.attn_base_kernel.buffer offset:dl.attn_base_kernel.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_df_h_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)dl.post_attention_layernorm.buffer offset:dl.post_attention_layernorm.offset atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_df_x_ offset:0 atIndex:5];
            [enc setBytes:&cnp_mid length:sizeof(cnp_mid) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2e. Fused mlp_conv kernel_projection + conv prepare (stage=0) -> buf_df_dyn_ & buf_df_x2_
        if (can_df_kp_conv && dl.mlp_kernel_proj.out_dim == 4u * conv_G && dl.mlp_kernel_proj.in_dim == H) {
            dflash_->encode_kernel_proj_conv_prep(
                enc, pso_df_kp_conv_prep_, dl.mlp_kernel_proj, dl.mlp_base_kernel,
                buf_df_x_, 0, buf_df_dyn_, 0, buf_df_x2_, 0, B);
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.mlp_kernel_proj), buf_df_x_, 0, buf_df_dyn_, 0, B, false);
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_conv_prep_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_df_x_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_df_dyn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)dl.mlp_base_kernel.buffer offset:dl.mlp_base_kernel.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_df_x2_ offset:0 atIndex:3];
            [enc setBytes:&cp_prep length:sizeof(cp_prep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(conv_prep_x, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 2f. Fused SwiGLU -> down_proj -> 160-TG Split-K reduce + mlp_conv finish + residual add + next norm
        QmmParams qp_mlp{B, dl.gate_proj.out_dim, dl.gate_proj.in_dim, 0u};
        id df_sw_pso = (pso_mma_qmm8_swiglu_f16_a16_ != nil &&
                        q4_pair_aligned16(as_q4(dl.gate_proj), as_q4(dl.up_proj)))
            ? pso_mma_qmm8_swiglu_f16_a16_ : pso_mma_qmm8_swiglu_f16_;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df_sw_pso];
        [enc setBuffer:(id<MTLBuffer>)dl.gate_proj.w.buffer offset:dl.gate_proj.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)dl.gate_proj.s.buffer offset:dl.gate_proj.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)dl.gate_proj.b.buffer offset:dl.gate_proj.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)dl.up_proj.w.buffer offset:dl.up_proj.w.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)dl.up_proj.s.buffer offset:dl.up_proj.s.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)dl.up_proj.b.buffer offset:dl.up_proj.b.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_df_x2_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:7];
        [enc setBytes:&qp_mlp length:sizeof(qp_mlp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(dl.gate_proj.out_dim, 16u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();

        const bool is_last_df = (l + 1 == dcfg.num_layers);
        const TensorView& next_norm_w = is_last_df ? dflash_->norm() : dflash_->layer(l + 1).input_layernorm;
        if (B >= 2u && B <= 8u && dl.down_proj.out_dim == static_cast<uint32_t>(hidden_size_) &&
            dl.down_proj.in_dim >= 6144u && (can_df_sk_conv || pso_df_sk_reduce_conv_fin_norm_f16_ != nil)) {
            const uint32_t sk = (dl.down_proj.in_dim >= 12288u) ? 8u : 2u;
            QmmSkParams sp{B, dl.down_proj.out_dim, dl.down_proj.in_dim, 0u, sk};
            id dn_sk_pso = (pso_mma_qmm8_f16x_sk_a16_ != nil && q4_is_aligned16(as_q4(dl.down_proj)))
                ? pso_mma_qmm8_f16x_sk_a16_ : pso_mma_qmm8_f16x_sk_;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)dn_sk_pso];
            [enc setBuffer:(id<MTLBuffer>)dl.down_proj.w.buffer offset:dl.down_proj.w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)dl.down_proj.s.buffer offset:dl.down_proj.s.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)dl.down_proj.b.buffer offset:dl.down_proj.b.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_mlp_gate_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(dl.down_proj.out_dim, 32u), 1, sk)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            if (can_df_sk_conv) {
                dflash_->encode_sk_reduce_conv_fin_norm(
                    enc, pso_df_sk_conv_fin_add_p1_, pso_df_rmsnorm_apply_f16_,
                    dl.mlp_base_kernel, next_norm_w,
                    buf_sk_part_, 0, buf_df_dyn_, 0, buf_df_h_, 0,
                    buf_df_o_, 0, buf_df_x_, 0, B, sk, is_last_df ? 1u : 0u);
            } else {
                DFlashSkConvNormParams scnp{B, H, gs, 1u, is_last_df ? 1u : 0u, sk, eps};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_sk_reduce_conv_fin_norm_f16_];
                [enc setBuffer:(id<MTLBuffer>)buf_sk_part_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_df_dyn_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)dl.mlp_base_kernel.buffer offset:dl.mlp_base_kernel.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_df_h_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)next_norm_w.buffer offset:next_norm_w.offset atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_df_x_ offset:0 atIndex:5];
                [enc setBytes:&scnp length:sizeof(scnp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
        } else {
            encode_qmm_q4_f16x(enc, as_q4(dl.down_proj), buf_mlp_gate_, 0, buf_df_o_, 0, B, false);
            barrier();

            const DFlashConvNormParams& cnp_use = is_last_df ? cnp_fin : cnp_mid;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_conv_fin_norm_f16_];
            [enc setBuffer:(id<MTLBuffer>)buf_df_o_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_df_dyn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)dl.mlp_base_kernel.buffer offset:dl.mlp_base_kernel.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_df_h_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)next_norm_w.buffer offset:next_norm_w.offset atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)buf_df_x_ offset:0 atIndex:5];
            [enc setBytes:&cnp_use length:sizeof(cnp_use) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
    }

    // 3. Concurrent selector hidden_proj + tiered bounded-V_eff / row_map zero-scratch fused Q4 lm_head -> exact Top-32!
    if (dcfg.num_layers == 0) {
        const TensorView& fnorm = dflash_->norm();
        DFlashNormParams np_p{P, H, eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_df_h_ offset:static_cast<size_t>(H) * sizeof(float) atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)fnorm.buffer offset:fnorm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_df_x_ offset:0 atIndex:2];
        [enc setBytes:&np_p length:sizeof(np_p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    {
        const TensorView& hp = dflash_->selector_hidden_proj();
        DFlashHiddenProjParams hpp{P, static_cast<uint32_t>(dcfg.selector_rank), H};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_df_hidden_proj_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_df_x_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)hp.buffer offset:hp.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_df_sel_h_ offset:0 atIndex:2];
        [enc setBytes:&hpp length:sizeof(hpp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(hpp.R, 4u), ceil_div(P, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Honor 32k -> 64k -> 152k (all via row_map so special/EOS/think/tool tokens >= 248k STAY draftable!) -> 248k full.
    const uint32_t v_full = static_cast<uint32_t>(vocab_size_);
    const uint32_t rmap_cap_base = std::min<uint32_t>(draft_row_map_cap_, v_full);
    if (buf_draft_row_map_ != nil && draft_vocab_size_ < v_full &&
        draft_vocab_size_ <= rmap_cap_base && draft_vocab_size_ > draft_vbase_) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    const bool use_rmap = (buf_draft_row_map_ != nil &&
                           draft_vocab_size_ < v_full &&
                           draft_vocab_size_ <= draft_vbase_ && draft_row_count_ > 0u);
    DFlashGpuLmHeadArgs lha{};
    lha.x_f16_buf       = buf_df_x_;
    lha.row_map_buf     = use_rmap ? buf_draft_row_map_ : nil;
    lha.logits_buf      = buf_mtp_logits_;
    lha.part_cands_buf  = buf_df_topk_part_;
    lha.out_cands_buf   = buf_df_topk_out_;
    lha.num_rows        = P;
    lha.v_eff           = use_rmap
        ? draft_row_count_
        : std::min<uint32_t>(draft_vocab_size_, static_cast<uint32_t>(vocab_size_));
    lha.max_part_chunks = std::max<uint32_t>(256u, ceil_div(static_cast<uint32_t>(vocab_size_), 2048u));
    lha.top_k           = df_sel_top_k_;
    if (pso_df_lmhead_q4_topk16_p1_ != nil) {
        dflash_->encode_lmhead_topk(enc, pso_df_lmhead_q4_topk16_p1_, pso_df_topk16_p2_,
                                    lm_head_.w, lm_head_.s, lm_head_.b, lha, ctx_.estimated_gpu_cores());
    } else {
        dflash_->encode_lmhead_topk_fast(enc, pso_df_lmhead_q4_, pso_df_topk16_p1_idx_, pso_df_topk16_p2_,
                                         lm_head_.w, lm_head_.s, lm_head_.b, lha);
    }
}

// ============================================================================
// Delimiter Discovery + Wide-DAG (M <= 192) GPU & 2-Sub-DAG GPU || ANE
// Co-Verification + DFlash-2 Inpaint Bridge + Per-m_block8 Quest-4k
// ============================================================================
void Qwen38Model::init_suffix_delimiters(const Tokenizer& tok) {
    // Classify pure ASCII/whitespace + code delimiter tokens (\n, {, }, (, ), [, ], ;, :, ,)
    // directly over raw ByteLevel vocab string_views (zero heap allocs across 248k vocab, <0.5 ms!).
    if (vocab_size_ <= 0) return;
    const int lim = std::min(vocab_size_, tok.vocab_size());
    if (lim <= 0) return;

    std::vector<uint8_t> delim_tbl(static_cast<size_t>(vocab_size_), DELIM_NONE);
    for (int id = 0; id < lim; ++id) {
        const std::string_view sv = tok.token_sv(id);
        if (sv.empty() || sv.size() > 16u || tok.is_special(id)) continue;
        bool has_delim = false;
        uint8_t primary_cls = DELIM_NONE;
        bool pure_delim = true;
        size_t dec_len = 0u;
        for (size_t i = 0; i < sv.size(); ) {
            unsigned char b0 = static_cast<unsigned char>(sv[i]);
            char ch = 0;
            if (b0 < 0x80u) {
                ch = static_cast<char>(b0);
                ++i;
            } else if (b0 == 0xC4u && i + 1u < sv.size()) {
                // GPT-2 ByteLevel UTF-8 mappings for ASCII whitespace:
                // Ċ (C4 8A) = '\n', Ġ (C4 A0) = ' ', ĉ (C4 89) = '\t', č (C4 8D) = '\r'
                const unsigned char b1 = static_cast<unsigned char>(sv[i + 1u]);
                if (b1 == 0x8Au) ch = '\n';
                else if (b1 == 0xA0u) ch = ' ';
                else if (b1 == 0x89u) ch = '\t';
                else if (b1 == 0x8Du) ch = '\r';
                else { pure_delim = false; break; }
                i += 2u;
            } else {
                pure_delim = false;
                break;
            }
            if (++dec_len > 8u) { pure_delim = false; break; }
            uint8_t c = DELIM_NONE;
            if (ch == '\n') c = DELIM_NEWLINE;
            else if (ch == '{' || ch == '}') c = DELIM_BRACE;
            else if (ch == '(' || ch == ')' || ch == '[' || ch == ']') c = DELIM_PAREN;
            else if (ch == ';') c = DELIM_SEMI;
            else if (ch == ':') c = DELIM_COLON;
            else if (ch == ',') c = DELIM_COMMA;
            else if (ch == ' ' || ch == '\t' || ch == '\r') continue;
            else { pure_delim = false; break; }
            has_delim = true;
            if (primary_cls == DELIM_NONE || primary_cls == DELIM_NEWLINE) primary_cls = c;
        }
        if (pure_delim && has_delim) {
            delim_tbl[static_cast<size_t>(id)] = primary_cls;
        }
    }
    suffix_cache_.set_delimiter_table(std::move(delim_tbl));
}

void Qwen38Model::ensure_wide_dag_buffers(uint32_t cap_m, bool need_cands, bool need_boundary, bool need_logits) {
    const uint32_t target_cap = (cap_m <= 64u) ? 64u : ((cap_m <= 128u) ? 128u : WIDE_DAG_MAX_NODES);
    if (wide_rec_cap_ < target_cap) {
        wide_rec_qkv_.resize(static_cast<size_t>(num_layers_), nil);
        wide_rec_a_.resize(static_cast<size_t>(num_layers_), nil);
        wide_rec_b_.resize(static_cast<size_t>(num_layers_), nil);
        for (int i = 0; i < num_layers_; ++i) {
            if (!layers_[i].is_linear) continue;
            wide_rec_qkv_[i] = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_conv_dim_ * sizeof(float));
            wide_rec_a_[i]   = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_num_v_heads_ * sizeof(float));
            wide_rec_b_[i]   = ctx_.alloc_private(static_cast<size_t>(target_cap) * lin_num_v_heads_ * sizeof(float));
        }
        wide_rec_cap_ = target_cap;
    }
    if (need_boundary && buf_wide_boundary_ == nil) {
        const size_t bnd_bytes = static_cast<size_t>(WIDE_DAG_MAX_BOUNDARY) *
            static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
        buf_wide_boundary_ = ctx_.alloc_private(bnd_bytes);
    }
    if (need_logits && buf_wide_logits_ == nil) {
        buf_wide_logits_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_LM_STRIPE) * vocab_size_ * sizeof(float));
    }
    if (buf_wide_am_parts_ == nil) {
        const size_t n_parts_max = std::max<size_t>(128u, ceil_div(static_cast<uint32_t>(vocab_size_), 64u));
        buf_wide_am_parts_ = ctx_.alloc_private(static_cast<size_t>(WIDE_DAG_MAX_NODES) * n_parts_max * 8ull);
    }
    if (buf_wide_argmax_ == nil) {
        buf_wide_argmax_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(uint32_t));
    }
    if (buf_wide_row_max_ == nil) {
        buf_wide_row_max_ = ctx_.alloc_private(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(float));
    }
    if (buf_wide_cnt_ == nil) {
        buf_wide_cnt_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * sizeof(uint32_t));
    }
    if (need_cands && buf_wide_cands_ == nil) {
        buf_wide_cands_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_DAG_MAX_NODES) * MAX_VERIFY_CANDS * sizeof(LogitCand));
    }
    if (sparse_kv_budget_ > 0 && buf_wide_quest_scores_ == nil) {
        constexpr uint32_t MAX_QB = 24u; // ceil_div(192, 8)
        buf_wide_quest_scores_ = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * 7ull * QUEST_SCORE_STRIDE * sizeof(float));
        buf_wide_quest_pages_  = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * QUEST_MAX_ACTIVE_PAGES * sizeof(uint32_t));
        buf_wide_quest_counts_ = ctx_.alloc_private(static_cast<size_t>(MAX_QB) * num_kv_heads_ * sizeof(uint32_t));
    }
}

void Qwen38Model::encode_wide_dag_attn_gdn_subdag(
    id enc_id, int layer_idx, id hid_buf, const WideDag& dag,
    const HlDfsPlan& hl_plan, uint32_t node_start, uint32_t node_count,
    int pre_pos, uint32_t sub_min_q, uint32_t sub_max_kv, bool skip_input_norm
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    const LayerWeights& lw = layers_[layer_idx];
    LayerState& st = states_[layer_idx];
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t M = node_count;

    if (!skip_input_norm) {
        NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)hid_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    if (!lw.is_linear) {
        // Full-Attention Layer: Q/K/V proj -> Wide Tree RoPE Q/KV prep -> optional Per-m_block8 Quest-4k -> Unified Attn -> O proj
        encode_qmm_q4_f16x(enc, lw.q_proj, buf_normed_, 0, buf_qkv_, 0, M, false);
        encode_qmm_q4_f16x(enc, lw.k_proj, buf_normed_, 0, buf_k_,   0, M, false);
        encode_qmm_q4_f16x(enc, lw.v_proj, buf_normed_, 0, buf_v_,   0, M, false);
        barrier();

        const uint32_t kv_len = static_cast<uint32_t>(pre_pos + static_cast<int>(node_start + M));
        FullAttnParams fp{
            M, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_),
            static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(rotary_dim_),
            static_cast<uint32_t>(pre_pos + static_cast<int>(node_start)), kv_len,
            rope_theta_, rms_eps_, 1.0f / std::sqrt(static_cast<float>(head_dim_)),
            1u, rope_delta_, 0u, 0u
        };
        WideTreeRoPEParams rp{};
        rp.depth_base_pos = static_cast<uint32_t>(pre_pos);
        rp.node_start     = node_start;
        std::memcpy(rp.depth, dag.depth, sizeof(rp.depth));

        use_kv_slab_resources(enc, layer_idx, /*write=*/true);
        encode_fa_q_prep(enc, lw.q_norm, fp, /*is_hier=*/false, 3u, /*use_tree_buf=*/false, &rp);
        encode_fa_kv_prep(enc, lw.k_norm, fp, /*is_paged=*/true, layer_idx, nil, nil, nil, nil, 3u, /*use_tree_buf=*/false, &rp);
        barrier();

        // Optional Per-m_block8 Quest-4k block-sparse scoring (eliminates RoPE smearing at M=32..192!)
        const uint32_t total_pages  = ceil_div(kv_len, QUEST_PAGE_SIZE);
        const uint32_t budget_pages = (sparse_kv_budget_ > 0)
            ? std::min<uint32_t>(QUEST_MAX_ACTIVE_PAGES,
                                 std::max<uint32_t>(QUEST_SINK_PAGES + QUEST_RECENT_PAGES + 16u,
                                                    static_cast<uint32_t>(sparse_kv_budget_) / QUEST_PAGE_SIZE))
            : 0u;
        const bool use_quest = (sparse_kv_budget_ > 0 && st.k_bounds != nil &&
                                buf_wide_quest_scores_ != nil && total_pages > budget_pages + 64u &&
                                total_pages > QUEST_SINK_PAGES + QUEST_RECENT_PAGES &&
                                total_pages <= QUEST_SCORE_STRIDE &&
                                head_dim_ == 256 && num_heads_ == num_kv_heads_ * 6);
        if (use_quest) {
            const uint32_t recent_start_page = total_pages - QUEST_RECENT_PAGES;
            const uint32_t num_qb = ceil_div(M, 8u);
            QuestParams qp{
                kv_len, static_cast<uint32_t>(num_heads_), static_cast<uint32_t>(num_kv_heads_), M,
                static_cast<uint32_t>(st.quest_built_pages), recent_start_page, total_pages,
                QUEST_SINK_PAGES, recent_start_page, budget_pages, QUEST_MAX_ACTIVE_PAGES, QUEST_SCORE_STRIDE
            };
            if (qp.end_page > qp.start_page) {
                use_kv_slab_resources(enc, layer_idx, /*write=*/false);
                encode_quest_build_bounds(enc, qp, /*is_paged=*/true, layer_idx, nil, nil, st.k_bounds);
                barrier();
                st.quest_built_pages = static_cast<int>(qp.end_page);
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_score_pages_mblock8_];
            [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)st.k_bounds offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_quest_scores_ offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 16, ceil_div(num_qb, 4u))
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_quest_select_topk_mblock8_];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_quest_scores_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_quest_pages_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_quest_counts_ offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, num_qb, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // Unified FlashAttention with 192-bit DAG mask_mode == 1 (+ Per-m_block8 Quest when active!)
        const uint32_t Hq  = static_cast<uint32_t>(num_heads_);
        const uint32_t Hkv = static_cast<uint32_t>(num_kv_heads_);
        const uint32_t D   = static_cast<uint32_t>(head_dim_);
        const uint32_t gqa = Hq / std::max(1u, Hkv);
        const bool use_bq48 = (D == 256u && M * gqa > 24u && pso_unified_attn_p1_2d_bq48_ != nil &&
                               [(id<MTLComputePipelineState>)pso_unified_attn_p1_2d_bq48_ maxTotalThreadsPerThreadgroup] >= 384u);
        const bool use_2d   = (!use_bq48 && D == 256u && M * gqa > 8u && pso_unified_attn_p1_2d_ != nil);
        const uint32_t BQ   = use_bq48 ? 48u : ((D == 256u) ? 24u : 16u);
        const uint32_t tg_p1 = use_bq48 ? 384u : (use_2d ? 192u : 128u);
        const uint32_t qm  = kv_bits_to_quant_mode(kv_bits_);
        const uint32_t eff_kv = use_quest ? std::min(kv_len, budget_pages * QUEST_PAGE_SIZE) : kv_len;
        const uint32_t splits = choose_split_kv(
            eff_kv, M, Hq, Hkv, D, qm,
            static_cast<uint32_t>(std::max(1, ctx_.estimated_gpu_cores())),
            ctx_.estimated_bandwidth_gbs(),
            static_cast<uint32_t>(max_split_slots_),
            BQ);

        UnifiedAttnParams up{};
        up.Q_batch           = M;
        up.kv_len            = kv_len;
        up.q_start_pos       = static_cast<uint32_t>(pre_pos + static_cast<int>(node_start));
        up.num_splits        = splits;
        up.scale_log2        = (1.0f / std::sqrt(static_cast<float>(D))) * 1.4426950408889634f;
        up.window_size       = 0u;
        up.sink_tokens       = 0u;
        up.ring_capacity     = 0u;
        up.mask_mode         = 1u;
        up.mask_base_pos     = static_cast<uint32_t>(pre_pos);
        up.min_q_pos         = sub_min_q;
        up.max_q_pos         = sub_max_kv;
        up.use_page_table    = use_quest ? 3u : 2u;
        up.num_active_pages  = use_quest ? budget_pages : 0u;
        up.page_table_stride = use_quest ? QUEST_MAX_ACTIVE_PAGES : 0u;
        up.num_q_heads       = Hq;
        up.num_kv_heads      = Hkv;
        up.head_dim          = D;
        up.flags             = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16 |
                               (use_quest ? (UATTN_FLAG_PAGE_COUNTS | WIDE_UATTN_FLAG_QUEST_PER_QBLOCK) : 0u);
        up.pad0              = 0u;

        use_kv_slab_resources(enc, layer_idx, /*write=*/false);
        id pso_wide_p1 = use_bq48 ? pso_unified_attn_p1_2d_bq48_
                                  : (use_2d ? pso_unified_attn_p1_2d_ : pso_unified_attn_p1_);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_wide_p1];
        [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)st.buf_slab_table offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_attn_out_ : buf_split_o_) offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)((splits == 1u) ? buf_dummy_ : buf_split_m_) offset:0 atIndex:7];
        [enc setBytes:&up length:sizeof(up) atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)buf_dag_masks_ offset:static_cast<size_t>(node_start) * 8u * sizeof(uint32_t) atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_wide_quest_pages_ : buf_dummy_) offset:0 atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)(use_quest ? buf_wide_quest_counts_ : buf_dummy_) offset:0 atIndex:11];
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:12];
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(M * gqa, BQ), Hkv, splits)
            threadsPerThreadgroup:MTLSizeMake(tg_p1, 1, 1)];

        if (splits > 1u) {
            barrier();
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_unified_attn_p2_];
            [enc setBuffer:(id<MTLBuffer>)buf_split_o_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_split_m_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:3];
            [enc setBytes:&up length:sizeof(up) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();

        encode_qmm_q4_f16x(enc, lw.o_proj, buf_attn_out_, 0, hid_buf, 0, M, true);
        barrier();
        return;
    }

    // Linear GatedDeltaNet Layer: record projections directly into wide_rec_{qkv,a,b}_[layer_idx] at node_start
    const size_t qkv_off = static_cast<size_t>(node_start) * lin_conv_dim_ * sizeof(float);
    const size_t ab_off  = static_cast<size_t>(node_start) * lin_num_v_heads_ * sizeof(float);
    id qkv_buf = wide_rec_qkv_[layer_idx];
    id a_buf   = wide_rec_a_[layer_idx];
    id b_buf   = wide_rec_b_[layer_idx];

    encode_qmm_q4_f16x(enc, lw.in_proj_qkv, buf_normed_, 0, qkv_buf, qkv_off, M, false);
    encode_qmm_q4_f16x(enc, lw.in_proj_z,   buf_normed_, 0, buf_z_,  0,       M, false);
    if (M >= 2u && M <= 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_mma_in_proj_ab_f16x_];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.w.buffer offset:lw.in_proj_a.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.s.buffer offset:lw.in_proj_a.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.b.buffer offset:lw.in_proj_a.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.w.buffer offset:lw.in_proj_b.w.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.s.buffer offset:lw.in_proj_b.s.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.b.buffer offset:lw.in_proj_b.b.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)a_buf offset:ab_off atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)b_buf offset:ab_off atIndex:8];
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M > 8u && lw.in_proj_a.out_dim == lw.in_proj_b.out_dim) {
        QmmParams qp{M, lw.in_proj_a.out_dim, lw.in_proj_a.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmm_q4_in_proj_ab16_f16x_];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.w.buffer offset:lw.in_proj_a.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.s.buffer offset:lw.in_proj_a.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_a.b.buffer offset:lw.in_proj_a.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.w.buffer offset:lw.in_proj_b.w.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.s.buffer offset:lw.in_proj_b.s.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lw.in_proj_b.b.buffer offset:lw.in_proj_b.b.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)a_buf offset:ab_off atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)b_buf offset:ab_off atIndex:8];
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(lw.in_proj_a.out_dim, 8u), ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_qmm_q4_f16x(enc, lw.in_proj_b, buf_normed_, 0, b_buf, ab_off, M, false);
        encode_qmm_q4_f16x(enc, lw.in_proj_a, buf_normed_, 0, a_buf, ab_off, M, false);
    }
    barrier();

    // Wide Tree GDN Prework (reads global parent[0..M_total-1] directly from wide_rec_qkv_[layer_idx]!)
    const bool use_wide_wy64 = (node_start == 0u && M == dag.n_nodes && M <= 64u &&
                                lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                pso_gdn_tree_wy_factor_m64_ != nil &&
                                pso_gdn_tree_wy_verify_m64_ != nil &&
                                pso_gdn_tree_wy_commit_ != nil);
    const int lin_idx = lin_layer_index_[static_cast<size_t>(layer_idx)];
    if (use_wide_wy64) ensure_wide_wy_buffers();
    const bool run_wide_wy64 = use_wide_wy64 && (buf_wide_wy_k_ != nil) && (lin_idx >= 0);
    {
        GdnPrepParams pp{dag.n_nodes, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                         static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        WideTreePreworkParams wp = dag.build_prework_params(node_start, M);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_tree_wide_];
        [enc setBuffer:(id<MTLBuffer>)qkv_buf offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:5];
        if (run_wide_wy64) {
            [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_k_ offset:static_cast<size_t>(lin_idx) * wide_wy_k_stride_ atIndex:6];
        } else {
            [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:6];
        }
        [enc setBuffer:(id<MTLBuffer>)a_buf offset:0 atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)b_buf offset:0 atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:11];
        [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:12];
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc setBytes:&wp length:sizeof(wp) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, ceil_div(M, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
    }

    if (run_wide_wy64) {
        // 100% FP32 MMA Tree-WY Wide-DAG Verify (M <= 64, 0 BF16 fork drift, feeds zero-replay Rank-L commit!)
        const size_t wy_k_off = static_cast<size_t>(lin_idx) * wide_wy_k_stride_;
        const size_t wy_u_off = static_cast<size_t>(lin_idx) * wide_wy_u_stride_;
        const size_t wy_g_off = static_cast<size_t>(lin_idx) * wide_wy_gamma_stride_;
        GdnTreeWy64Params w64{};
        w64.M        = M;
        w64.Hk       = static_cast<uint32_t>(lin_num_k_heads_);
        w64.Hv       = static_cast<uint32_t>(lin_num_v_heads_);
        w64.Dk       = static_cast<uint32_t>(lin_head_k_dim_);
        w64.Dv       = static_cast<uint32_t>(lin_head_v_dim_);
        w64.v_stride = static_cast<uint32_t>(lin_conv_dim_);
        w64.v_offset = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
        w64.slot_base = 0u;
        w64.out_base  = 0u;
        for (uint32_t t = 0u; t < M; ++t) {
            w64.parent[t] = dag.parent[t];
            w64.mask64[t] = dag.mask64[t][0];
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_factor_m64_];
        [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_k_ offset:wy_k_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_scratch_ offset:wide_wy_off_W_ atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_scratch_ offset:wide_wy_off_Utilde_ atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_scratch_ offset:wide_wy_off_M_ atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_gamma_ offset:wy_g_off atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_scratch_ offset:wide_wy_off_dec_ atIndex:9];
        [enc setBytes:&w64 length:sizeof(w64) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(lin_num_v_heads_), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_verify_m64_];
        [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_scratch_ offset:wide_wy_off_W_ atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_scratch_ offset:wide_wy_off_Utilde_ atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_scratch_ offset:wide_wy_off_M_ atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_scratch_ offset:wide_wy_off_dec_ atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_u_ offset:wy_u_off atIndex:7];
        [enc setBytes:&w64 length:sizeof(w64) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                              static_cast<uint32_t>(lin_num_v_heads_), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
    } else {
        // Heavy-Light SRAM Tree-GDN Recurrence (<= 7 slots, picks exact BF16 s4 fast path when max_slots <= 4)
        const bool use_s4 = hl_plan.fits_s4_kernel();
        id pso_hl = use_s4 ? pso_gdn_rec_tree_hl_bf16_s4_ : pso_gdn_rec_tree_hl_bf16_;
        const uint32_t tg_y = use_s4 ? 4u : 2u;
        GdnRecParams rp{M, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                        static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                        static_cast<uint32_t>(lin_conv_dim_)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_hl];
        [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc setBytes:&hl_plan.params length:sizeof(hl_plan.params) atIndex:8];
        [enc setBuffer:(id<MTLBuffer>)(buf_wide_boundary_ ? buf_wide_boundary_ : buf_dummy_) offset:0 atIndex:9];
        [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:10];
        [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
            threadsPerThreadgroup:MTLSizeMake(32, tg_y, 1)];
        barrier();
    }

    // Gated RMSNorm -> out_proj residual add into hid_buf
    {
        GdnNormParams np{M, static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_head_v_dim_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_norm_f16_];
        [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lw.gdn_norm.buffer offset:lw.gdn_norm.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_gdn_normed_ offset:0 atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(lin_num_v_heads_, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();
    }
    encode_qmm_q4_f16x(enc, lw.out_proj, buf_gdn_normed_, 0, hid_buf, 0, M, true);
    barrier();
}

void Qwen38Model::encode_wide_dag_lmhead_verify(
    id enc_id, id hid_buf_a, uint32_t mA, id hid_buf_b, uint32_t mB,
    bool is_greedy, float compact_margin, float repeat_penalty
) {
    id<MTLComputeCommandEncoder> enc = enc_id;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    const uint32_t M = mA + mB;
    const uint32_t V = static_cast<uint32_t>(vocab_size_);

    // 1. Final RMSNorm FP16 -> buf_normed_[0 .. M-1]
    if (mA > 0u) {
        NormParams np{mA, static_cast<uint32_t>(hidden_size_), rms_eps_};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)hid_buf_a offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(mA, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (mB > 0u && hid_buf_b != nil) {
        NormParams np{mB, static_cast<uint32_t>(hidden_size_), rms_eps_};
        const size_t norm_off_b = static_cast<size_t>(mA) * hidden_size_ * sizeof(uint16_t);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
        [enc setBuffer:(id<MTLBuffer>)hid_buf_b offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)final_norm_.buffer offset:final_norm_.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off_b atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(mB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    // 2. Greedy Single-Pass Fused Tiled Q4 LM-Head + Argmax (1x weight read, zero logit writeback)
    //    Active on tile-aligned batches (M = 49..64, 113..128, 177..192) where BM=64 incurs zero extra padding vs striped m16/m24.
    const uint32_t m_rem64 = M & 63u;
    const bool aligned_for_fused64 = (M >= 49u) && (m_rem64 == 0u || m_rem64 >= 49u);
    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    id lmh_tiled_pso = lmh_a16 ? pso_qmm_q4_tiled_lmhead_max_f16x_a16_ : pso_qmm_q4_tiled_lmhead_max_f16x_;
    if (is_greedy && lmh_tiled_pso != nil && aligned_for_fused64) {
        const uint32_t n_tiles = ceil_div(V, 64u);
        const uint32_t m_tiles = ceil_div(M, 64u);
        QmmParams qp{M, lm_head_.out_dim, lm_head_.in_dim, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)lmh_tiled_pso];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.w.buffer offset:lm_head_.w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.s.buffer offset:lm_head_.s.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lm_head_.b.buffer offset:lm_head_.b.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_am_parts_ offset:0 atIndex:4];
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, m_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_am_parts_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)buf_wide_argmax_ offset:0 atIndex:1];
        [enc setBytes:&n_tiles length:sizeof(n_tiles) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // 2b. Striped 64-row LM Head (sampled verification or fallback) -> argmax or compacted cands
    // If sampled with compact_margin <= 0 and M > WIDE_LM_STRIPE, buf_wide_logits_ can only hold one stripe;
    // keep buf_normed_[0..M-1] intact and let try_forward_wide_dag run exact on-demand single-row LM-head!
    if (!is_greedy && compact_margin <= 0.0f && M > WIDE_LM_STRIPE) {
        return;
    }
    // Lazy-allocate buf_wide_logits_ (60.6 MiB) only when striped LM-head actually runs
    if (buf_wide_logits_ == nil) {
        buf_wide_logits_ = ctx_.alloc_shared(static_cast<size_t>(WIDE_LM_STRIPE) * vocab_size_ * sizeof(float));
    }
    const uint32_t n_tg_am = 128u;
    for (uint32_t r0 = 0u; r0 < M; r0 += WIDE_LM_STRIPE) {
        const uint32_t rm = std::min(WIDE_LM_STRIPE, M - r0);
        const size_t x_off = static_cast<size_t>(r0) * hidden_size_ * sizeof(uint16_t);
        encode_qmm_q4_f16x(enc, lm_head_, buf_normed_, x_off, buf_wide_logits_, 0, rm, false);
        barrier();

        if (is_greedy) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_am_parts_ offset:0 atIndex:1];
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax2_];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_am_parts_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_argmax_ offset:static_cast<size_t>(r0) * sizeof(uint32_t) atIndex:1];
            [enc setBytes:&n_tg_am length:sizeof(n_tg_am) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r0 + rm < M) barrier();
        } else if (compact_margin > 0.0f) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_argmax1_];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_am_parts_ offset:0 atIndex:1];
            [enc setBytes:&V length:sizeof(V) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg_am, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            VerifyCompactParams vcp{V, n_tg_am, MAX_VERIFY_CANDS, compact_margin, repeat_penalty};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_logit_max2_];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_am_parts_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_row_max_ offset:static_cast<size_t>(r0) * sizeof(float) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_cnt_ offset:static_cast<size_t>(r0) * sizeof(uint32_t) atIndex:2];
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_logit_compact_];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_row_max_ offset:static_cast<size_t>(r0) * sizeof(float) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_cands_ offset:static_cast<size_t>(r0) * MAX_VERIFY_CANDS * sizeof(LogitCand) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_wide_cnt_ offset:static_cast<size_t>(r0) * sizeof(uint32_t) atIndex:3];
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(128, rm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r0 + rm < M) barrier();
        }
    }
}

double Qwen38Model::moe_verify_base_prior_ms(int M) const {
    const double H   = static_cast<double>(hidden_size_);
    const double E   = static_cast<double>(std::max(1, moe_num_experts_));
    const double K   = static_cast<double>(std::max(1, moe_top_k_));
    const double I_e = static_cast<double>(std::max(64, moe_intermediate_size_));
    const double I_s = static_cast<double>(std::max(0, shared_expert_intermediate_size_));
    const int n_fa   = num_layers_ / std::max(1, full_attn_interval_);
    const int n_lin  = std::max(0, num_layers_ - n_fa);
    const double val_dim = static_cast<double>(lin_num_v_heads_) * static_cast<double>(lin_head_v_dim_);
    const double q_full  = static_cast<double>(num_heads_) * static_cast<double>(head_dim_);
    const double kv_full = static_cast<double>(num_kv_heads_) * static_cast<double>(head_dim_);
    const double lin_b   = static_cast<double>(n_lin) * (static_cast<double>(lin_conv_dim_) + 2.0 * val_dim) * H * 0.5625;
    const double fa_b    = static_cast<double>(n_fa)  * (3.0 * q_full + 2.0 * kv_full) * H * 0.5625;
    const double sh_b    = static_cast<double>(num_layers_) * (3.0 * I_s * H * 0.5625 + E * H * 2.0);
    const double lm_b    = static_cast<double>(vocab_size_) * H * 0.5625;
    const double dense_b = lin_b + fa_b + sh_b + lm_b;
    const double routed_b = static_cast<double>(num_layers_) * (3.0 * K * I_e * H * 0.5625);
    const double total_b  = std::max(1.0, dense_b + routed_b);
    const double r_frac   = routed_b / total_b;
    const double eff_bw_gbs = std::clamp(ctx_.estimated_bandwidth_gbs(), 60.0, 1200.0) * (is_apple7_ ? 0.41 : 0.55);
    const double m1_ms = (total_b * 1e-9) / (eff_bw_gbs * 1e-3);
    const int m = std::clamp(M, 1, 8);
    if (moe_pager_) {
        // Strata SSD-streaming cost curve: fixed per-layer CB sync + cold SSD misses are amortized
        // across M speculative tokens (flatter growth -> favors M=3..5 to maximize tokens per SSD read!).
        static constexpr double kPagedMult[9] = {0.0, 1.00, 1.14, 1.28, 1.42, 1.56, 1.70, 1.84, 1.98};
        const double paged_m1 = m1_ms + static_cast<double>(num_layers_) * 0.75;
        return paged_m1 * kPagedMult[m];
    }
    if (m == 1) return m1_ms;
    static constexpr double kDenseA7[9] = {0.0, 1.00, 1.24, 1.46, 1.64, 1.78, 1.90, 2.00, 2.08};
    static constexpr double kDenseA8[9] = {0.0, 1.00, 1.06, 1.15, 1.22, 1.28, 1.32, 1.36, 1.40};
    const double dense_mult = is_apple7_ ? kDenseA7[m] : kDenseA8[m];
    const double p_miss = std::pow(std::max(0.0, 1.0 - K / E), static_cast<double>(m));
    const double uniq_ratio = (E * (1.0 - p_miss)) / K;
    const double routed_mult = 1.0 + 0.68 * (uniq_ratio - 1.0);
    return m1_ms * ((1.0 - r_frac) * dense_mult + r_frac * routed_mult);
}

double Qwen38Model::estimate_verify_ms(int M, bool is_wide) const {
    // Hardware-scaled & online-EMA-refined verification latency model T(M) in ms.
    // Scales analytical Apple Silicon priors by live GPU bandwidth/core count, model geometry,
    // KV precision, and ANE tier, then refines with measured Metal GPU timestamps.
    if (M <= 0) return 0.0;
    const int eff_ctx = (sparse_kv_budget_ > 0 && pos_ > sparse_kv_budget_) ? sparse_kv_budget_ : pos_;
    const double ctx_k = static_cast<double>(eff_ctx) * 1e-3;

    const double bw_scale = 546.0 / std::clamp(ctx_.estimated_bandwidth_gbs(), 60.0, 1200.0);
    const double core_scale = 40.0 / std::clamp(static_cast<double>(ctx_.estimated_gpu_cores()), 7.0, 128.0);
    const double eff_inter = is_moe_
        ? (static_cast<double>(moe_top_k_) * static_cast<double>(moe_intermediate_size_) +
           static_cast<double>(shared_expert_intermediate_size_))
        : static_cast<double>(intermediate_size_);
    const double model_scale = std::clamp(
        (static_cast<double>(num_layers_) / 64.0) *
        (static_cast<double>(hidden_size_) * eff_inter / (5120.0 * 17408.0)),
        0.05, 4.0);
    const double kv_byte_scale = (kv_bits_ == 16) ? 1.75 : ((kv_bits_ == 4) ? 0.62 : 1.0);
    const int num_fa_layers = num_layers_ / std::max(1, full_attn_interval_);
    const double fa_geom_scale =
        (static_cast<double>(num_fa_layers) / 16.0) *
        (static_cast<double>(num_kv_heads_) * static_cast<double>(head_dim_) / (4.0 * 256.0));
    const double attn_hw_scale  = fa_geom_scale * kv_byte_scale * bw_scale;
    const double mem_hw_scale   = model_scale * bw_scale;
    const double comp_hw_scale  = model_scale * core_scale;
    const double mixed_hw_scale = 0.5 * mem_hw_scale + 0.5 * comp_hw_scale;

    if (!is_wide && M <= 8) {
        const bool reg4d_on   = (head_dim_ == 256 && pso_unified_attn_p1_reg4d_[0] != nil);
        const bool attn_2d_on = (pso_unified_attn_p1_2d_ != nil);
        const int gqa_est     = num_heads_ / std::max(1, num_kv_heads_);
        const bool bq48_on    = (head_dim_ == 256 && M * gqa_est > 24 && pso_unified_attn_p1_2d_bq48_ != nil);
        // On Apple9/M4 Max, reg4d M=2..8 is MMA-bound (~16 TF/s) so KV4 ~= 0.96x KV8 rather than 0.62x.
        const double reg4d_kv_scale = (kv_bits_ == 16) ? 1.50 : ((kv_bits_ == 4) ? 0.96 : 1.0);
        const double reg4d_attn_hw  = fa_geom_scale * reg4d_kv_scale * bw_scale;
        if (is_moe_) {
            const double prior_m = moe_verify_base_prior_ms(M);
            const double prior_4 = moe_verify_base_prior_ms(4);
            const double prior_8 = moe_verify_base_prior_ms(8);
            double base_m = prior_m;
            if (M <= 4 && ema_df_base_ms_[0] > 0.1f) {
                base_m = static_cast<double>(ema_df_base_ms_[0]) * (prior_m / std::max(prior_4, 1.0));
            } else if (M > 4 && ema_df_base_ms_[1] > 0.1f) {
                base_m = static_cast<double>(ema_df_base_ms_[1]) * (prior_m / std::max(prior_8, 1.0));
            }
            if (M == 1) {
                const double m1_slope = reg4d_on ? (0.072 * reg4d_attn_hw) : (0.091 * attn_hw_scale);
                return base_m + m1_slope * ctx_k;
            }
            if (reg4d_on) {
                const double slope = (M == 2) ? 0.105
                                   : ((M <= 4) ? 0.146
                                   : ((M == 5) ? 0.184 : 0.275));
                return base_m + slope * reg4d_attn_hw * ctx_k;
            }
            if (M <= 4) return base_m + (attn_2d_on ? 0.175 : 0.193) * attn_hw_scale * ctx_k;
            const double m8_slope = bq48_on ? 0.310 : (attn_2d_on ? 0.334 : 0.365);
            return base_m + m8_slope * attn_hw_scale * ctx_k;
        }
        // Hardware-calibrated M=1..8 base priors (normalized to bw_scale = 546 / BW_GBS):
        //   - Apple8+ (M2-M5): M=1: 33.4, M=2: 34.4, M=3: 38.0, M=4: 39.9, M=5..8: 41.9 ms (qmv_mr + sk=4 Down).
        //   - Apple7  (M1):    M=1: 39.2 (53.5ms QMV), M=2: 55.3 (75.5ms lean QMV), M=3..4: 61.9 (84.5ms AMX), M=5..8: 63.4 (86.5ms AMX).
        const double p_b1 = is_apple7_ ? 39.2 : 33.4;
        const double p_b2 = is_apple7_ ? 55.3 : 34.4;
        const double p_b3 = is_apple7_ ? 61.9 : 38.0;
        const double p_b4 = is_apple7_ ? 61.9 : 39.9;
        const double p_b8 = is_apple7_ ? 63.4 : 41.9;
        if (M == 1) {
            const double base1 = (ema_df_base_ms_[0] > 0.1f)
                ? (static_cast<double>(ema_df_base_ms_[0]) * (p_b1 / p_b4))
                : ((ema_df_base_ms_[1] > 0.1f)
                    ? (static_cast<double>(ema_df_base_ms_[1]) * (p_b1 / p_b8))
                    : (p_b1 * mem_hw_scale));
            const double m1_slope = reg4d_on ? (0.072 * reg4d_attn_hw) : (0.091 * attn_hw_scale);
            return base1 + m1_slope * ctx_k;
        }
        // Keep base4 isolated from ema_df_base_ms_[1] so M=8 excess latency never leaks into M=2..4!
        const double prior_b4 = (M == 2) ? p_b2 : ((M == 3) ? p_b3 : p_b4);
        const double base4 = (ema_df_base_ms_[0] > 0.1f)
            ? (static_cast<double>(ema_df_base_ms_[0]) * (prior_b4 / p_b4))
            : (prior_b4 * mem_hw_scale);
        const double base8 = (ema_df_base_ms_[1] > 0.1f)
            ? static_cast<double>(ema_df_base_ms_[1])
            : ((ema_df_base_ms_[0] > 0.1f)
                ? (static_cast<double>(ema_df_base_ms_[0]) * (p_b8 / p_b4))
                : (p_b8 * mem_hw_scale));
        if (reg4d_on) {
            const double slope = (M == 2) ? 0.105
                               : ((M <= 4) ? 0.146
                               : ((M == 5) ? 0.184 : 0.275));
            return ((M <= 4) ? base4 : base8) + slope * reg4d_attn_hw * ctx_k;
        }
        if (M <= 4) {
            return base4 + (attn_2d_on ? 0.175 : 0.193) * attn_hw_scale * ctx_k;
        }
        const double m8_slope = bq48_on ? 0.310 : (attn_2d_on ? 0.334 : 0.365);
        return base8 + m8_slope * attn_hw_scale * ctx_k;
    }

    double ane_tier_scale = 1.0;
    switch (ctx_.gpu_tier()) {
        case GpuTier::APPLE7:  ane_tier_scale = 1.55; break;
        case GpuTier::APPLE8:  ane_tier_scale = 1.30; break;
        case GpuTier::APPLE9:  ane_tier_scale = 1.00; break;
        case GpuTier::APPLE10: ane_tier_scale = 0.85; break;
        default:               ane_tier_scale = 1.00; break;
    }
    const double ane_hw_scale = model_scale * ane_tier_scale;
    const double kv_attn_extra = (ctx_k > 1.0)
        ? (ctx_k * (0.30 + 0.008 * static_cast<double>(M)) * attn_hw_scale)
        : 0.0;

    auto gpu_mlp_ms = [&](int g) -> double {
        if (g <= 0) return 0.0;
        if (g == 1) return 18.8 * mem_hw_scale;
        if (g <= 8) return 24.0 * mem_hw_scale;
        if (g <= 56 || (g >= 65 && g <= 72)) {
            const double t16 = static_cast<double>((g + 15) / 16) * 40.3;
            const double t24 = static_cast<double>((g + 23) / 24) * 59.5;
            return (std::min(t16, t24) + 2.0) * comp_hw_scale;
        }
        return static_cast<double>((g + 31) / 32) * 84.5 * comp_hw_scale;
    };
    auto wide_nonmlp_half = [&](int m) -> double {
        if (m <= 0) return 0.0;
        if (m <= 16) return 40.0 * mem_hw_scale;
        if (m <= 32) return 58.0 * mixed_hw_scale;
        if (m <= 48) return 82.0 * mixed_hw_scale;
        if (m <= 64) return 109.0 * comp_hw_scale;
        return (109.0 + 1.60 * static_cast<double>(m - 64)) * comp_hw_scale;
    };
    auto wide_lm_commit_ms = [&](int m) -> double {
        const int full64 = m / 64;
        const int rem64  = m % 64;
        double lm = static_cast<double>(full64) * 11.5;
        if (rem64 > 0) lm += (rem64 >= 49) ? 11.5 : ((rem64 <= 16) ? 3.5 : ((rem64 <= 32) ? 6.5 : 9.0));
        return lm * mem_hw_scale + 14.0;
    };

    const bool ane_r64 = (ane_ && ane_->ready() && ane_->block_rows() == 64 && buf_hidden_alt_ != nil);
    const bool ane_r32 = (ane_ && ane_->ready() && ane_->block_rows() == 32 && buf_hidden_alt_ != nil);

    double raw_wide_ms = 0.0;
    if (is_wide && ane_r64 && M >= 64) {
        const double kAne64 = 134.5 * ane_hw_scale;
        if (M <= 96) {
            const int mB = M - 64;
            const double t_gpuA = wide_nonmlp_half(64);
            const double t_gpuB = wide_nonmlp_half(mB) + gpu_mlp_ms(mB);
            raw_wide_ms = t_gpuA + std::max(kAne64, t_gpuB) + wide_lm_commit_ms(M) + kv_attn_extra;
        } else if (M <= 128) {
            const int mB = M - 64;
            raw_wide_ms = std::max(kAne64, wide_nonmlp_half(64)) + std::max(kAne64, wide_nonmlp_half(mB))
                        + wide_lm_commit_ms(M) + kv_attn_extra;
        } else {
            const int mA = M / 2, mB = M - mA;
            const int gA = std::max(0, mA - 64), gB = std::max(0, mB - 64);
            const double t_gpuA = wide_nonmlp_half(mA) + gpu_mlp_ms(gA) + 15.0 * comp_hw_scale;
            const double t_gpuB = wide_nonmlp_half(mB) + gpu_mlp_ms(gB) + 15.0 * comp_hw_scale;
            raw_wide_ms = std::max(kAne64, t_gpuA) + std::max(kAne64, t_gpuB) + wide_lm_commit_ms(M) + kv_attn_extra;
        }
    } else if (is_wide && ane_r32 && M >= 48) {
        const double kAne32 = 132.0 * ane_hw_scale;
        if (M <= 64) {
            const int mB = M - 32;
            raw_wide_ms = wide_nonmlp_half(32) + std::max(kAne32, wide_nonmlp_half(mB) + gpu_mlp_ms(mB))
                        + wide_lm_commit_ms(M) + kv_attn_extra;
        } else {
            const int mA = M / 2, mB = M - mA;
            const int gA = std::max(0, mA - 32), gB = std::max(0, mB - 32);
            raw_wide_ms = std::max(kAne32, wide_nonmlp_half(mA) + gpu_mlp_ms(gA))
                        + std::max(kAne32, wide_nonmlp_half(mB) + gpu_mlp_ms(gB))
                        + wide_lm_commit_ms(M) + kv_attn_extra;
        }
    } else {
        const double lm_mode_a = ((M <= 32) ? 7.0 : (11.5 * static_cast<double>((M + 63) / 64))) * mem_hw_scale;
        raw_wide_ms = wide_nonmlp_half(M) + gpu_mlp_ms(M) + lm_mode_a + kv_attn_extra;
    }
    return raw_wide_ms * static_cast<double>(ema_wide_scale_);
}

// ============================================================================
// Helpers: Spine-First M<=16 DAG Reorder & ARM64 NEON 0-ms Bigram-Dot
// ============================================================================
static inline void reorder_dag_spine_first(WideDag& dag) {
    const uint32_t M = dag.n_nodes;
    if (M <= 2u || M > 16u) return;

    uint8_t placed[16]{};
    uint16_t order[16]{};
    uint32_t ord_n = 0u;

    // 1. Walk primary spine (branch_id == 0) starting at root 0 -> contiguous [0..L_spine]
    int32_t cur = 0;
    while (cur >= 0 && ord_n < M) {
        order[ord_n++] = static_cast<uint16_t>(cur);
        placed[cur] = 1u;
        int32_t next_sp = -1;
        for (uint32_t u = static_cast<uint32_t>(cur) + 1u; u < M; ++u) {
            if (dag.parent[u] == cur && dag.branch_id[u] == 0u) {
                next_sp = static_cast<int32_t>(u);
                break;
            }
        }
        cur = next_sp;
    }
    // 2. Append remaining off-spine subtrees in strict DFS pre-order so single-child continuations
    //    always immediately follow their parent (`parent == t - 1`, zero extra GDN fork checkpoints!).
    auto dfs_emit = [&](auto& self, uint32_t node) -> void {
        if (placed[node] || ord_n >= M) return;
        order[ord_n++] = static_cast<uint16_t>(node);
        placed[node] = 1u;
        for (uint32_t c = node + 1u; c < M; ++c) {
            if (!placed[c] && dag.parent[c] == static_cast<int16_t>(node)) {
                self(self, c);
            }
        }
    };
    for (uint32_t u = 0u; u < M; ++u) {
        if (!placed[u]) dfs_emit(dfs_emit, u);
    }
    if (ord_n != M) return;

    bool already_id = true;
    for (uint32_t i = 0u; i < M; ++i) {
        if (order[i] != i) { already_id = false; break; }
    }
    if (already_id) return;

    uint16_t old_to_new[16]{};
    for (uint32_t i = 0u; i < M; ++i) old_to_new[order[i]] = static_cast<uint16_t>(i);

    WideDag reordered;
    reordered.reset(dag.mask_base_pos);
    for (uint32_t i = 0u; i < M; ++i) {
        const uint16_t u = order[i];
        const int16_t np = (dag.parent[u] < 0) ? static_cast<int16_t>(-1)
                                               : static_cast<int16_t>(old_to_new[dag.parent[u]]);
        reordered.add_node(
            dag.token_id[u], np, dag.is_inpaint_branch[u] != 0u, dag.draft_dist_idx[u],
            dag.branch_id[u], dag.node_priority[u], dag.draft_node_kind[u], dag.wor_rank[u]
        );
    }
    dag = reordered;
}

static inline float df_bf16_u16_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float df_f16_u16_to_f32(uint16_t bits) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
#else
    const uint32_t sign = (bits >> 15u) & 1u;
    const uint32_t exp  = (bits >> 10u) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    uint32_t u = 0u;
    if (exp == 0u) u = (sign << 31u);
    else if (exp == 31u) u = (sign << 31u) | 0x7F800000u | (mant << 13u);
    else u = (sign << 31u) | ((exp + 112u) << 23u) | (mant << 13u);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

// Ultra-fast (~0.5 us) ARM64 NEON 0-ms bigram_dot scorer for DFlash-2 position `pos` given `pred_tok`.
// Computes score(k) = topk_cands[pos * K + k].val + dot(pred_cb[pred_tok] * sel_h[pos], succ_cb[cand_id]),
// sorting valid candidates descending into `out_sorted[0..out_n-1]`.
static inline uint32_t dflash_score_bigram_row(
    int pred_tok,
    int pos,
    uint32_t K,
    uint32_t R,
    uint32_t V,
    const LogitCand* topk_cands,
    const uint16_t* sel_h_f16,
    const uint8_t* pred_cb_bytes,
    const uint8_t* succ_cb_bytes,
    LogitCand* out_sorted
) {
    if (!topk_cands || K == 0u || K > 32u) return 0u;
    const LogitCand* row_c = topk_cands + static_cast<size_t>(pos) * K;
    const bool has_cb = (pred_cb_bytes && succ_cb_bytes && sel_h_f16 &&
                         pred_tok >= 0 && static_cast<uint32_t>(pred_tok) < V && R > 0u && R <= 1024u);

    float v_buf[1024];
    if (has_cb) {
        const uint8_t* pr_b = pred_cb_bytes + static_cast<size_t>(pred_tok) * R * 2u;
        const uint16_t* sh_p = sel_h_f16 + static_cast<size_t>(pos) * R;
        uint32_t r = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
        for (; r + 4u <= R; r += 4u) {
            uint16_t pb_raw[4];
            std::memcpy(pb_raw, pr_b + static_cast<size_t>(r) * 2u, 8u);
            float32x4_t pf = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(pb_raw), 16));
            float16x4_t sh = vld1_f16(reinterpret_cast<const __fp16*>(sh_p + r));
            vst1q_f32(v_buf + r, vmulq_f32(pf, vcvt_f32_f16(sh)));
        }
#endif
        for (; r < R; ++r) {
            uint16_t pb_u16 = 0u;
            std::memcpy(&pb_u16, pr_b + static_cast<size_t>(r) * 2u, 2u);
            v_buf[r] = df_bf16_u16_to_f32(pb_u16) * df_f16_u16_to_f32(sh_p[r]);
        }
    }

    uint32_t n_valid = 0u;
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t cid = row_c[k].id;
        const float uval = row_c[k].val;
        if (cid >= V || !std::isfinite(uval)) continue;
        float dot = 0.0f;
        if (has_cb) {
            const uint8_t* sc_b = succ_cb_bytes + static_cast<size_t>(cid) * R * 2u;
            uint32_t r = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (; r + 8u <= R; r += 8u) {
                uint16_t s_raw[8];
                std::memcpy(s_raw, sc_b + static_cast<size_t>(r) * 2u, 16u);
                float32x4_t sf0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_raw), 16));
                float32x4_t sf1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_raw + 4), 16));
                acc0 = vfmaq_f32(acc0, vld1q_f32(v_buf + r), sf0);
                acc1 = vfmaq_f32(acc1, vld1q_f32(v_buf + r + 4u), sf1);
            }
            dot = vaddvq_f32(vaddq_f32(acc0, acc1));
#endif
            for (; r < R; ++r) {
                uint16_t sc_u16 = 0u;
                std::memcpy(&sc_u16, sc_b + static_cast<size_t>(r) * 2u, 2u);
                dot += v_buf[r] * df_bf16_u16_to_f32(sc_u16);
            }
        }
        const float total = uval + dot;
        if (!std::isfinite(total)) continue;
        out_sorted[n_valid++] = LogitCand{total, cid};
    }

    std::sort(out_sorted, out_sorted + n_valid, [](const LogitCand& a, const LogitCand& b) {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    });
    return n_valid;
}

static inline void dflash_softmax_topW(const LogitCand* sorted, uint32_t n, float temp, float* out_p, int* out_id, int W) {
    for (int i = 0; i < W; ++i) { out_p[i] = 0.0f; out_id[i] = -1; }
    if (!sorted || n == 0u || W <= 0) return;
    const float inv_t = 1.0f / std::max(temp, 1e-4f);
    const float top_s = sorted[0].val;
    float w[32];
    const uint32_t m = std::min(n, 32u);
    float sum = 0.0f;
    for (uint32_t i = 0u; i < m; ++i) {
        float wi = std::exp((sorted[i].val - top_s) * inv_t);
        if (!std::isfinite(wi) || wi < 0.0f) wi = 0.0f;
        w[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0f)) {
        out_p[0] = 1.0f;
        out_id[0] = static_cast<int>(sorted[0].id);
        return;
    }
    const float inv_s = 1.0f / sum;
    for (uint32_t i = 0u; i < m && i < static_cast<uint32_t>(W); ++i) {
        out_p[i] = w[i] * inv_s;
        out_id[i] = static_cast<int>(sorted[i].id);
    }
}

void Qwen38Model::begin_decode_turn_if_needed() {
    if (!turn_boundary_pending_) return;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    last_bonus_entropy_ = -1.0f;
}

bool Qwen38Model::try_forward_wide_dag(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens,
                                       StepStats* stats, SuffixResult* out_sr) {
    const bool kWideProf = rawmetal_profile_enabled();
    if (!pld_enabled_) return false;
    if (pos_ + 16 > max_seq_len_) return false;
    if (max_spec_tokens_ > 0 && max_spec_tokens_ < 16) return false;

    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const float v_rp     = sampler ? sampler->config().repeat_penalty : 1.0f;

    if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
        last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
        if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
    }

    // 1. Probe structured drafters (<5 us total CPU):
    //    (a) Exact SuffixCache (cont[128]) with O(1) sequential cursor affinity
    //    (b) Gated Patch-Suffix Re-Anchoring
    const uint64_t sr_epoch = suffix_cache_.compact_epoch();
    SuffixResult sr = suffix_cache_.lookup(
        token_history_, anchor_token, -1, SuffixBranch::MAX_CONT,
        last_suffix_src_pos_, last_suffix_from_sess_);
    if (out_sr) *out_sr = sr;

    // Respect Mode-A breakeven cooldown after a <75% acceptance miss (keeps SuffixResult cached for narrow PLD!)
    if (wide_miss_cooldown_ > 0) {
        wide_last_acc_ = 0;
        return false;
    }

    PatchSkeletonResult pr{};
    const bool exact_short = (sr.n_branches == 0 || sr.b[0].cont_len < 16 || sr.b[0].match_len < 4);
    const bool patch_allowed = (wide_hazard_est_.hazard_mean() <= 0.045f);
    if (exact_short && patch_allowed && last_suffix_src_pos_ >= 0 && wide_inpaint_cooldown_ == 0) {
        // Only invoke Patch-Skeleton when an active suffix/edit cursor exists (zero triggers on fresh prose/code).
        // Pass hint_src_pos = -1 so lookup_patch_skeleton computes the true edit_lag >= 1.
        pr = suffix_cache_.lookup_patch_skeleton(
            token_history_, anchor_token, -1, true, 64, 48, 32);
    }

    const bool cursor_locked = (last_suffix_src_pos_ >= 0 && sr.n_branches >= 1 &&
                                sr.b[0].from_session == last_suffix_from_sess_ &&
                                sr.b[0].best_pos >= last_suffix_src_pos_ - 4 &&
                                sr.b[0].best_pos <= last_suffix_src_pos_ + 32);

    const int suffix_match_len = (sr.n_branches >= 1) ? sr.b[0].match_len : 0;
    const int suffix_cont_len  = (sr.n_branches >= 1) ? sr.b[0].cont_len  : 0;
    const bool ane_wide_ready  = (ane_ && ane_->ready() && (ane_->block_rows() == 32 || ane_->block_rows() == 64));
    const uint32_t ane_rows    = (ane_ && ane_->ready()) ? static_cast<uint32_t>(ane_->block_rows()) : 256u;

    const uint32_t max_r64_nodes = 128u;
    uint32_t M_cap = ane_wide_ready ? ((ane_rows == 64u) ? max_r64_nodes : 96u) : 128u;
    M_cap = std::min<uint32_t>(M_cap, static_cast<uint32_t>(max_seq_len_ - pos_));
    if (max_spec_tokens_ > 0) {
        M_cap = std::min<uint32_t>(M_cap, static_cast<uint32_t>(max_spec_tokens_));
    }
    if (!is_greedy && v_margin <= 0.0f) {
        M_cap = std::min<uint32_t>(M_cap, WIDE_LM_STRIPE);
    }
    if (M_cap < 16u) {
        wide_last_acc_ = 0;
        return false;
    }

    // Lower ANE Mode-B entry thresholds (12 / unlocked >= 20 / patch >= 8) are ONLY valid when M >= ane_rows
    // can actually dispatch ANE Mode B; GPU Mode-A (M < ane_rows or non-ANE) keeps strict >= 16 entry!
    const bool can_ane_mode_b = ane_wide_ready && (buf_hidden_alt_ != nil) && (M_cap >= ane_rows);

    const uint32_t patch_direct_min_suf  = std::max<uint32_t>(40u, ane_rows - 1u);
    const uint32_t patch_inpaint_min_suf = std::max<uint32_t>(48u, ane_rows - 1u);
    const bool has_direct_patch = (can_ane_mode_b && last_suffix_src_pos_ >= 0 && wide_inpaint_cooldown_ == 0 &&
                                   pr.n_cands >= 1 && pr.c[0].bridge_len == 0 &&
                                   pr.pre_edit_match_len >= 8 &&
                                   pr.c[0].suffix_len >= static_cast<int>(patch_direct_min_suf));
    const bool has_inpaint_patch = (!has_direct_patch && can_ane_mode_b && last_suffix_src_pos_ >= 0 &&
                                    wide_inpaint_cooldown_ == 0 &&
                                    pr.n_cands >= 1 && pr.c[0].bridge_len == 1 &&
                                    pr.pre_edit_match_len >= 10 &&
                                    pr.c[0].suffix_len >= static_cast<int>(patch_inpaint_min_suf));

    const bool ambiguous_unlocked = (sr.n_branches >= 1 && sr.b[0].count > 1 && !cursor_locked);
    const int gpu_min_match = (wide_last_acc_ >= 24) ? 10 : 16;
    const int ane_min_match = (wide_last_acc_ >= 24) ? 8 : 12;
    const bool gpu_exact_wide_ok = (!exact_short &&
                                    suffix_match_len >= gpu_min_match &&
                                    suffix_cont_len >= 32 &&
                                    !ambiguous_unlocked);
    const bool ane_exact_wide_ok = (can_ane_mode_b && !exact_short &&
                                    suffix_match_len >= ane_min_match &&
                                    suffix_cont_len >= static_cast<int>(ane_rows - 1u) &&
                                    !(ambiguous_unlocked && suffix_match_len < 20));
    const bool exact_wide_ok = gpu_exact_wide_ok || ane_exact_wide_ok;

    if (!exact_wide_ok && !(has_direct_patch || has_inpaint_patch)) {
        wide_last_acc_ = 0;
        return false;
    }

    const bool use_patch_src = !exact_wide_ok;

    uint32_t target_nodes = 32u;
    bool use_two_subdag_ane = false;
    bool enable_patch_inpaint = false;

    // 2. Exact Submodular PQ-DP Optimal Budget & Topology (driven by estimate_verify_ms)
    bool pq_built_dag = false;
    WideDag dag;
    int planned_spine_len = 0;

    if (use_patch_src) {
        target_nodes = std::min<uint32_t>(std::max<uint32_t>(ane_rows, 32u), M_cap);
        use_two_subdag_ane = can_ane_mode_b && (target_nodes >= ane_rows);
        enable_patch_inpaint = !has_direct_patch;
    } else {
        float T_ms[WIDE_DAG_MAX_NODES + 1] = {};
        for (uint32_t m = 1u; m <= M_cap; ++m) {
            T_ms[m] = static_cast<float>(estimate_verify_ms(static_cast<int>(m), /*is_wide=*/(m > 8u)));
        }

        // Risk-aware Beta-Geometric LCB hazard estimate blended with span confirmation
        const float p_hz = wide_hazard_est_.step_survival_prob();
        const bool clean_window = (wide_hazard_est_.hazard_mean() <= 0.032f);

        SubmodularTreeDP dp;
        dp.reset(anchor_token, 0u);

        float p_step = p_hz;
        if (wide_last_acc_ >= 30 && suffix_match_len >= 20 && suffix_cont_len >= 112 && clean_window) {
            p_step = std::max(p_step, 0.996f);
        } else if (((wide_last_acc_ >= 7 || cursor_locked) || wide_last_acc_ >= 24) &&
                   suffix_match_len >= 12 && suffix_cont_len >= 64 && clean_window) {
            p_step = std::max(p_step, can_ane_mode_b ? 0.991f : 0.986f);
        }
        const bool solo_primary = (sr.n_branches == 1) || cursor_locked ||
                                  (sr.b[0].match_len >= sr.b[1].match_len + 4 &&
                                   suffix_cont_len >= static_cast<int>(M_cap - 1u));
        DpBranchSpec b0{};
        b0.toks = sr.b[0].cont;
        b0.len = sr.b[0].cont_len;
        b0.p_first = solo_primary ? std::min(0.996f, p_step) : 0.80f;
        b0.p_step = p_step;
        b0.branch_id = 0u;
        dp.attach_branch(0, b0, static_cast<int>(M_cap - 1u));
        if (!solo_primary && sr.n_branches >= 2 && sr.b[1].cont_len > 0) {
            DpBranchSpec b1{};
            b1.toks = sr.b[1].cont;
            b1.len = sr.b[1].cont_len;
            b1.p_first = 0.18f;
            b1.p_step = std::min(p_step, 0.96f);
            b1.branch_id = 1u;
            dp.attach_branch(0, b1, static_cast<int>(M_cap - 1u));
        }

        const DpSolveResult sol = dp.solve(T_ms, M_cap, 1u);
        const bool sol_uses_mode_b = can_ane_mode_b && (sol.best_m >= ane_rows);
        if (sol.best_m < 16u || (!sol_uses_mode_b && !gpu_exact_wide_ok)) {
            // Fast narrow M=8 beats Wide-DAG, OR DP chose M < ane_rows without meeting strict GPU Mode-A gate
            wide_last_acc_ = 0;
            return false;
        }
        dp.materialize(sol, dag, static_cast<uint32_t>(pos_));
        pq_built_dag = true;
        target_nodes = dag.n_nodes;
        use_two_subdag_ane = sol_uses_mode_b;
        enable_patch_inpaint = false;
        for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
            if (dag.branch_id[u] == 0u) ++planned_spine_len;
        }
        if (planned_spine_len <= 0) planned_spine_len = static_cast<int>(dag.n_nodes - 1u);
    }

    uint32_t target_budget = std::min<uint32_t>(target_nodes, M_cap);
    if (target_budget < 12u) return false;

    auto t0 = std::chrono::steady_clock::now();

    // Flush any deferred narrow-round GDN replay / DFlash KV commit cleanly before Wide-DAG (or Inpaint)!
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) {
        flush_pending_mtp();
    }
    const int pre_pos = pos_;
    if (pq_built_dag) dag.mask_base_pos = static_cast<uint32_t>(pre_pos);

    // 2. Optional DFlash-2 Bidirectional Inpaint Bridge for PatchSkeleton candidates with bridge_len in 1..7
    int inpaint_bufs[PatchSkeletonResult::MAX_CANDS][8] = {};
    int inpaint_lens[PatchSkeletonResult::MAX_CANDS] = {};
    DraftDist inpaint_dist0{};
    bool has_inpaint_dist0 = false;
    int inpaint_first_cand = -1;

    if (enable_patch_inpaint && dflash_loaded_ && pr.n_cands > 0) {
        const DFlashConfig& dcfg = dflash_->config();
        const int B = dcfg.block_size; // 8
        for (int c = 0; c < pr.n_cands; ++c) {
            if (pr.c[c].bridge_len > 0 && pr.c[c].suffix_len >= 12) {
                inpaint_first_cand = c;
                break;
            }
        }
        if (inpaint_first_cand >= 0 && B >= 3) {
            const PatchCandidate& pc = pr.c[inpaint_first_cand];
            const int k = std::clamp(pc.bridge_len, 1, B - 2); // leave >= 1 right-context suffix token clamped!
            DFlashInpaintArgs ia{};
            ia.out_ids_buf   = buf_df_ids_;
            ia.out_h_f32_buf = buf_df_h_;
            ia.anchor_token  = anchor_token;
            ia.block_size    = static_cast<uint32_t>(B);
            ia.fixed_mask    = 1u;
            ia.fixed_tokens[0] = anchor_token;
            for (int j = 0; k + 1 + j < B && j < pc.suffix_len; ++j) {
                ia.fixed_mask |= (1u << (k + 1 + j));
                ia.fixed_tokens[k + 1 + j] = pc.suffix[j];
            }

            if (use_cpu_embed_) {
                int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
                DFlashEngine::build_inpaint_block_ids(
                    anchor_token, dcfg.mask_token_id, B, vocab_size_, ia.fixed_mask, ia.fixed_tokens, df_ids);
                cpu_embed_.gather_f32(df_ids, B, reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]));
            }

            const float sel_rp = sampler ? sampler->config().repeat_penalty : 1.0f;
            const float sel_pp = sampler ? sampler->config().presence_penalty : 0.0f;
            const bool sampled_sel = !(is_greedy || sampler->config().temperature <= 0.0f);
            // Unsharpened 1.00x effective temperature + uncut Top-16 drafter support at T > 0
            const float df_temp = sampled_sel ? (sampler->config().temperature / 0.85f) : 0.0f;
            const int   df_topk = 0;
            const float df_topp = 1.0f;

            @autoreleasepool {
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_dflash_draft_step(enc, pre_pos, &ia);
                if (df_use_1cb_ && pso_df_cand_select_ != nil) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    DFlashGpuSelectArgs sargs{};
                    sargs.topk_cands_buf      = buf_df_topk_out_;
                    sargs.sel_h_f16_buf       = buf_df_sel_h_;
                    sargs.out_token_ids_buf   = buf_df_ids_;
                    sargs.out_draft_dists_buf = sampled_sel ? buf_draft_dists_ : nil;
                    sargs.seen_mask_buf       = ((sel_rp != 1.0f || sel_pp != 0.0f) && buf_seen_tok_mask_ != nil) ? buf_seen_tok_mask_ : nil;
                    sargs.seen_mask_len       = sargs.seen_mask_buf ? static_cast<uint32_t>(vocab_size_) : 0u;
                    sargs.anchor_token        = anchor_token;
                    sargs.sampled             = sampled_sel;
                    sargs.write_anchor_at_0   = true;
                    sargs.temperature         = df_temp;
                    sargs.seed                = sampled_sel ? sampler->next_seed() : 0ull;
                    sargs.top_k               = df_topk;
                    sargs.top_p               = df_topp;
                    sargs.repeat_penalty      = sel_rp;
                    sargs.presence_penalty    = sel_pp;
                    sargs.fixed_mask          = ia.fixed_mask;
                    sargs.cand_k              = df_sel_top_k_;
                    std::memcpy(sargs.fixed_tokens, ia.fixed_tokens, sizeof(sargs.fixed_tokens));
                    dflash_->encode_candidate_select(enc, pso_df_cand_select_, sargs);
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                    throw std::runtime_error(std::string("Metal DFlash inpaint CB error: ") +
                                             [[cb.error localizedDescription] UTF8String]);
                }
            }

            if (df_use_1cb_ && pso_df_cand_select_ != nil) {
                const int* ids = reinterpret_cast<const int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
                for (int j = 0; j < k; ++j) inpaint_bufs[inpaint_first_cand][j] = ids[1 + j];
                if (sampled_sel) {
                    inpaint_dist0 = reinterpret_cast<const DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents])[0];
                    has_inpaint_dist0 = true;
                }
            } else {
                int tmp_draft[MAX_VERIFY] = {};
                DraftDist tmp_dists[MAX_VERIFY] = {};
                const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
                const uint16_t* sel_h_f16   = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
                const uint8_t* seen_ptr     = seen_tok_mask_.empty() ? nullptr : seen_tok_mask_.data();
                if (!sampled_sel) {
                    dflash_->select_greedy(anchor_token, topk_cands, sel_h_f16, tmp_draft,
                                           sel_rp, sel_pp, seen_ptr, seen_tok_mask_.size(),
                                           ia.fixed_mask, ia.fixed_tokens, static_cast<int>(df_sel_top_k_));
                } else {
                    dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                            df_temp, sampler->next_seed(),
                                            tmp_draft, tmp_dists,
                                            df_topk, df_topp,
                                            sel_rp, sel_pp, seen_ptr, seen_tok_mask_.size(),
                                            ia.fixed_mask, ia.fixed_tokens, static_cast<int>(df_sel_top_k_));
                    inpaint_dist0 = tmp_dists[0];
                    has_inpaint_dist0 = true;
                }
                for (int j = 0; j < k; ++j) inpaint_bufs[inpaint_first_cand][j] = tmp_draft[j];
            }
            inpaint_lens[inpaint_first_cand] = k;
        }
    }

    // 3. Assemble WideDag (`M <= target_budget <= M_cap <= 192`) if not already materialized by PQ-DP
    int32_t actual_inpaint_bridge_len = 0;
    if (!pq_built_dag) {
        if (enable_patch_inpaint && inpaint_first_cand >= 0 && inpaint_lens[inpaint_first_cand] > 0) {
            dag.reset(static_cast<uint32_t>(pre_pos));
            dag.add_node(anchor_token, -1, false, -1, 0, 1000.0f);
            const PatchCandidate& pc = pr.c[inpaint_first_cand];
            if (has_inpaint_dist0 && sampler != nullptr) {
                // Sampled (!is_greedy): attach ALL deterministic suffix chains FIRST so the Kantorovich
                // excluded set `det_s` is 100% independent of random draw `X_0` (zero statistical bias!).
                const uint32_t inp_res = (pc.bridge_len == 1)
                    ? std::min<uint32_t>(8u, (target_budget > 12u) ? (target_budget - 12u) : 2u)
                    : std::min<uint32_t>(static_cast<uint32_t>(inpaint_lens[inpaint_first_cand]) + 8u,
                                         (target_budget > 8u) ? (target_budget - 8u) : 2u);
                const uint32_t det_cap = (target_budget > inp_res)
                    ? (target_budget - inp_res)
                    : std::max<uint32_t>(1u, target_budget - 1u);
                const uint8_t dir_bid = (pc.bridge_len == 1) ? 1u : 2u;
                const uint8_t inp_bid = (pc.bridge_len == 1) ? 2u : 1u;
                const uint32_t dir_cap = (pc.bridge_len == 1)
                    ? det_cap
                    : std::min<uint32_t>(det_cap, std::max<uint32_t>(8u, target_budget / 3u));
                if (pc.suffix_len > 0 && dag.n_nodes < dir_cap) {
                    dag.attach_chain(0, pc.suffix, pc.suffix_len, false, dir_bid, 100.0f, dir_cap);
                }
                for (int c = 0; c < pr.n_cands && dag.n_nodes < det_cap; ++c) {
                    if (c == inpaint_first_cand) continue;
                    if (pr.c[c].suffix_len >= 8) {
                        dag.attach_chain(0, pr.c[c].suffix, pr.c[c].suffix_len, false,
                                         static_cast<uint8_t>(3 + c), 55.0f - static_cast<float>(c) * 5.0f, det_cap);
                    }
                }
                int det_s[WIDE_DAG_MAX_NODES];
                int n_det_s = 0;
                for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
                    if (dag.parent[u] == 0) det_s[n_det_s++] = dag.token_id[u];
                }
                if (n_det_s > 0) {
                    float q_cond = 0.0f;
                    const int x_kant = sampler->sample_draft_conditional(
                        inpaint_dist0, det_s, n_det_s, q_cond, /*reuse_sampled_if_disjoint=*/true);
                    if (x_kant >= 0 && dag.n_nodes < target_budget && dag.find_child(0, x_kant) < 0) {
                        int32_t b_end = dag.add_node(x_kant, 0, true, 0, inp_bid, 85.0f, DRAFT_NODE_KANT_NEG, 0u);
                        actual_inpaint_bridge_len = 1;
                        if (b_end > 0 && inpaint_lens[inpaint_first_cand] > 1 &&
                            x_kant == inpaint_bufs[inpaint_first_cand][0] && dag.n_nodes < target_budget) {
                            const uint32_t before_tail = dag.n_nodes;
                            b_end = dag.attach_chain(static_cast<int16_t>(b_end),
                                                     inpaint_bufs[inpaint_first_cand] + 1,
                                                     inpaint_lens[inpaint_first_cand] - 1,
                                                     true, inp_bid, 85.0f, target_budget);
                            actual_inpaint_bridge_len = 1 + static_cast<int32_t>(dag.n_nodes - before_tail);
                        }
                        if (b_end > 0 && pc.suffix_len > 0 && dag.n_nodes < target_budget) {
                            dag.attach_chain(static_cast<int16_t>(b_end), pc.suffix, pc.suffix_len,
                                             false, inp_bid, 80.0f, target_budget);
                        }
                    }
                } else if (dag.n_nodes < target_budget) {
                    const uint32_t before_inp = dag.n_nodes;
                    int32_t b_end = dag.attach_chain(0, inpaint_bufs[inpaint_first_cand], inpaint_lens[inpaint_first_cand],
                                                     true, inp_bid, 100.0f, target_budget);
                    actual_inpaint_bridge_len = static_cast<int32_t>(dag.n_nodes - before_inp);
                    int32_t c0 = dag.find_child(0, inpaint_bufs[inpaint_first_cand][0]);
                    if (c0 > 0) {
                        dag.draft_dist_idx[c0] = 0;
                        dag.draft_node_kind[c0] = DRAFT_NODE_DIST_STD;
                    }
                    if (b_end > 0 && pc.suffix_len > 0 && dag.n_nodes < target_budget) {
                        dag.attach_chain(static_cast<int16_t>(b_end), pc.suffix, pc.suffix_len,
                                         false, inp_bid, 95.0f, target_budget);
                    }
                }
            } else {
                // Greedy Patch-Inpaint: avoid duplicating pc.suffix under pc.suffix[0] when bridge collides.
                if (pc.bridge_len == 1) {
                    const uint32_t dir_cap = std::min<uint32_t>(
                        target_budget, std::max<uint32_t>(16u, (target_budget > 8u) ? (target_budget - 8u) : 16u));
                    dag.attach_chain(0, pc.suffix, pc.suffix_len, false, 1, 100.0f, dir_cap);
                    const bool collided = (dag.find_child(0, inpaint_bufs[inpaint_first_cand][0]) > 0);
                    if (!collided && dag.n_nodes < target_budget) {
                        int32_t b_end = dag.attach_chain(0, inpaint_bufs[inpaint_first_cand], inpaint_lens[inpaint_first_cand],
                                                         true, 2, 85.0f, target_budget);
                        if (b_end > 0 && dag.n_nodes < target_budget) {
                            dag.attach_chain(static_cast<int16_t>(b_end), pc.suffix, pc.suffix_len, false, 2, 80.0f, target_budget);
                        }
                    }
                } else {
                    const uint32_t inp_cap = std::min<uint32_t>(
                        target_budget, std::max<uint32_t>(16u, (target_budget > 10u) ? (target_budget - 10u) : 16u));
                    int32_t b_end = dag.attach_chain(0, inpaint_bufs[inpaint_first_cand], inpaint_lens[inpaint_first_cand],
                                                     true, 1, 100.0f, inp_cap);
                    if (b_end > 0 && dag.n_nodes < inp_cap) {
                        dag.attach_chain(static_cast<int16_t>(b_end), pc.suffix, pc.suffix_len, false, 1, 95.0f, inp_cap);
                    }
                    if (dag.n_nodes < target_budget) {
                        dag.attach_chain(0, pc.suffix, pc.suffix_len, false, 2, 70.0f, target_budget);
                    }
                }
                for (int c = 0; c < pr.n_cands && dag.n_nodes < target_budget; ++c) {
                    if (c == inpaint_first_cand) continue;
                    if (pr.c[c].suffix_len >= 8) {
                        dag.attach_chain(0, pr.c[c].suffix, pr.c[c].suffix_len, false,
                                         static_cast<uint8_t>(3 + c), 55.0f - static_cast<float>(c) * 5.0f, target_budget);
                    }
                }
            }
        } else {
            dag.reset(static_cast<uint32_t>(pre_pos));
            dag.add_node(anchor_token, -1, false, -1, 0, 100.0f);
            for (int c = 0; c < pr.n_cands && dag.n_nodes < target_budget; ++c) {
                if (pr.c[c].suffix_len >= 8) {
                    dag.attach_chain(0, pr.c[c].suffix, pr.c[c].suffix_len, false,
                                     static_cast<uint8_t>(c), 90.0f - static_cast<float>(c) * 15.0f, target_budget);
                }
            }
        }
        planned_spine_len = static_cast<int>(dag.n_nodes) - 1;
    }
    if (dag.n_nodes < 12u) {
        wide_last_acc_ = 0;
        return false; // stay on fast 1-CB M=8 DFlash for tiny spans
    }

    // Decide Mode B (2-Sub-DAG GPU || ANE on --ane-rows 32/64) vs Mode A (GPU-only Wide-DAG on --ane-rows 256)
    const bool want_mode_b = use_two_subdag_ane &&
                             ane_ && ane_->ready() &&
                             (ane_->block_rows() == 32 || ane_->block_rows() == 64) &&
                             buf_hidden_alt_ != nil && dag.n_nodes >= static_cast<uint32_t>(ane_->block_rows());
    TwoSubDagSplit sp{};
    HlDfsPlan full_plan{};
    bool use_mode_b = false;

    if (want_mode_b) {
        const uint32_t blk_u_s = static_cast<uint32_t>(ane_->block_rows());
        uint32_t auto_mA = 0u;
        if (blk_u_s == 64u) {
            auto_mA = (dag.n_nodes > 2u * blk_u_s) ? (dag.n_nodes / 2u)
                    : ((dag.n_nodes > blk_u_s) ? blk_u_s : (dag.n_nodes / 2u));
        } else {
            auto_mA = (dag.n_nodes > 2u * blk_u_s) ? (dag.n_nodes / 2u)
                    : ((dag.n_nodes >= blk_u_s + 16u) ? blk_u_s : (dag.n_nodes / 2u));
        }
        const uint32_t mA_clamped = std::min<uint32_t>(auto_mA, dag.n_nodes - 1u);
        sp = split_two_subdags(dag, mA_clamped);
        if (sp.valid && sp.mA >= 16u && sp.mB >= 1u) {
            dag = sp.reordered; // contiguous [SubDAG-A (0..mA-1) | SubDAG-B (mA..M-1)]
            use_mode_b = true;
        }
    }
    if (!use_mode_b) {
        if (use_patch_src || !gpu_exact_wide_ok) {
            // Never fall back to GPU Mode-A when entry relied on lowered ANE Mode-B thresholds
            wide_last_acc_ = 0;
            return false;
        }
        full_plan = compile_heavy_light_dfs(dag, 0u, dag.n_nodes);
        if (!full_plan.valid) return false;
    }

    const uint32_t M = dag.n_nodes;
    const uint32_t m_rem64 = M & 63u;
    const bool aligned_for_fused64 = (M >= 49u) && (m_rem64 == 0u || m_rem64 >= 49u);
    const bool lmh_a16 = q4_is_aligned16(lm_head_);
    id lmh_tiled_pso = lmh_a16 ? pso_qmm_q4_tiled_lmhead_max_f16x_a16_ : pso_qmm_q4_tiled_lmhead_max_f16x_;
    const bool uses_fused64_greedy = is_greedy && (lmh_tiled_pso != nil) && aligned_for_fused64;
    const bool skip_wide_logits = uses_fused64_greedy || (!is_greedy && v_margin <= 0.0f && M > WIDE_LM_STRIPE);
    ensure_wide_dag_buffers(M, (!is_greedy && v_margin > 0.0f), use_mode_b, /*need_logits=*/!skip_wide_logits);

    // Prepare COW Radix KV writable range for [pre_pos .. pre_pos + M - 1]
    // CoW page copies are fused directly into the first verify CB (zero standalone sync bubble!).
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, static_cast<int>(M), cow_ops);
    struct WideCowGuard {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        int pre_pos;
        bool committed = false;
        ~WideCowGuard() {
            if (!committed) {
                if (!ops.empty()) {
                    self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                }
                self->kv_pool_.truncate_seq(self->active_kv_pages_, pre_pos);
                self->sync_page_table_gpu();
            }
        }
    } wide_cow_guard{this, cow_ops, pre_pos, false};
    invalidate_ram_snapshots_from(pre_pos);

    // Populate shared buf_token_ids_ & 192-bit buf_dag_masks_
    {
        int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
        for (uint32_t i = 0; i < M; ++i) tid_ptr[i] = dag.token_id[i];
        if (use_cpu_embed_) {
            if (use_mode_b) {
                cpu_embed_.gather_f32(tid_ptr, static_cast<int>(sp.mA),
                                      reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
                cpu_embed_.gather_f32(tid_ptr + sp.mA, static_cast<int>(sp.mB),
                                      reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_alt_ contents]));
            } else {
                cpu_embed_.gather_f32(tid_ptr, static_cast<int>(M),
                                      reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }
        }
    }

    uint32_t* dag_masks_ptr = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]);
    uint32_t mn_all = 0u, mx_all = 0u, mn_a = 0u, mx_a = 0u, mn_b = 0u, mx_b = 0u;
    if (use_mode_b) {
        dag.fill_unified_dag_masks(dag_masks_ptr, mn_a, mx_a, 0u, sp.mA);
        dag.fill_unified_dag_masks(dag_masks_ptr + static_cast<size_t>(sp.mA) * 8u, mn_b, mx_b, sp.mA, sp.mB);
    } else {
        dag.fill_unified_dag_masks(dag_masks_ptr, mn_all, mx_all, 0u, M);
    }

    // Save Quest page counts in case of Metal error rollback
    std::vector<int> saved_quest_pages;
    if (sparse_kv_budget_ > 0) {
        saved_quest_pages.resize(static_cast<size_t>(num_layers_));
        for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
    }
    auto rollback_wide_error = [&]() {
        if (!saved_quest_pages.empty()) {
            for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
        }
        if (!wide_cow_guard.committed && !cow_ops.empty()) {
            kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
            wide_cow_guard.committed = true;
        }
        kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
        sync_page_table_gpu();
    };

    // 4. Execute 64-layer Wide-DAG Verification + Final LM Head
    if (use_mode_b) {
        // Mode B: Zero-Bubble 2-Half GPU || ANE Wide-DAG Co-Verification (--ane-rows 32):
        //   - M = 64  (mA=32, mB=32): ane_m={32, 0},  gpu_m={0, 32}  (1-slot ANE || GPU)
        //   - M = 128 (mA=64, mB=64): ane_m={32, 32}, gpu_m={32, 32} (2-slot cross-pipelined ANE || GPU tail!)
        //   Every layer overlaps ANE MLP on half (1-s) concurrently with GPU nonMLP + tail MLP on half s!
        const uint32_t ms[2]     = { sp.mA, sp.mB };
        const uint32_t starts[2] = { 0u, sp.mA };
        const uint32_t mns[2]    = { mn_a, mn_b };
        const uint32_t mxs[2]    = { mx_a, mx_b };
        const HlDfsPlan* plans[2] = { &sp.plan_a, &sp.plan_b };
        id hid_bufs[2]           = { buf_hidden_, buf_hidden_alt_ };
        const size_t tok_off[2]  = { 0u, static_cast<size_t>(sp.mA) * sizeof(int) };

        const int blk = ane_->block_rows(); // 32 or 64
        const uint32_t blk_u = static_cast<uint32_t>(blk);
        const bool use_slot1_ane = (blk_u >= 64u)
            ? (M >= 97u && ms[1] >= 33u)
            : (M > 2u * blk_u && ms[1] >= blk_u);
        const uint32_t ane_m[2] = {
            std::min(blk_u, ms[0]),
            use_slot1_ane ? std::min(blk_u, ms[1]) : 0u
        };
        const uint32_t gpu_m[2] = { ms[0] - ane_m[0], ms[1] - ane_m[1] };
        const int qs[2] = {
            (ane_m[0] > 0u) ? static_cast<int>((ane_m[0] + blk_u - 1u) / blk_u) : 0,
            (ane_m[1] > 0u) ? static_cast<int>((ane_m[1] + blk_u - 1u) / blk_u) : 0
        };
        const int n_pieces = ane_->num_pieces();

        const bool is_c4d = ane_->is_conv4d();
        const bool use_buf_io = is_c4d && ane_->has_mtl_buffers() &&
                                pso_ane_add_rmsnorm_conv4d_buf_ != nil &&
                                pso_ane_prep_buf_f16_ != nil &&
                                pso_ane_pack_conv4d_buf_ != nil;
        auto encode_ane_add_half = [&](id<MTLComputeCommandEncoder> enc, int s) {
            for (int sub = 0; sub < qs[s]; ++sub) {
                const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                const size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                AneAddParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces)};
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBytes:&ap length:sizeof(ap) atIndex:1];
                if (is_c4d) {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_tiled32_];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(hidden_size_), 32u), ceil_div(sub_m, 32u), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_];
                    [enc dispatchThreads:MTLSizeMake(hidden_size_, sub_m, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        };

        auto encode_ane_add_norm_half = [&](id<MTLComputeCommandEncoder> enc, int s, int L) {
            const LayerWeights& lw = layers_[L];
            if (use_buf_io) {
                // Direct IOSurface MTLBuffer 16B-vectorized fused add + RMSNorm (0 texture2d, 0 inter-pass barrier!)
                for (int sub = 0; sub < qs[s]; ++sub) {
                    const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                    const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                    const size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                    const size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                    const int p1 = (n_pieces > 1) ? 1 : 0;
                    AneBufAddNormParams bp{
                        sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces),
                        static_cast<uint32_t>(ane_->output_row_stride_elems(s, sub, 0)),
                        static_cast<uint32_t>(ane_->output_row_stride_elems(s, sub, p1)),
                        rms_eps_, 0u, 0u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_rmsnorm_conv4d_buf_];
                    [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(s, sub, 0)  offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)ane_->output_mtl_buffer(s, sub, p1) offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:4];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(sub_m, 8u), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (gpu_m[s] > 0u) {
                    const size_t hid_off  = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
                    const size_t norm_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(uint16_t);
                    NormParams np{gpu_m[s], static_cast<uint32_t>(hidden_size_), rms_eps_};
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                    [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(gpu_m[s], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                return;
            }
            if (is_c4d) {
                for (int sub = 0; sub < qs[s]; ++sub) {
                    const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                    const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                    const size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                    AneAddParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces)};
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_tiled32_];
                    [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
                    [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(static_cast<uint32_t>(hidden_size_), 32u), ceil_div(sub_m, 32u), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (qs[s] > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                NormParams np{ms[s], static_cast<uint32_t>(hidden_size_), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ms[s], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                return;
            }
            for (int sub = 0; sub < qs[s]; ++sub) {
                const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                const size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                const size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                AneAddNormParams ap{sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(n_pieces), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_add_norm_f16_];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, 0) atIndex:0];
                [enc setTexture:(id<MTLTexture>)ane_->output_texture(s, sub, n_pieces > 1 ? 1 : 0) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (gpu_m[s] > 0u) {
                const size_t hid_off  = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
                const size_t norm_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(uint16_t);
                NormParams np{gpu_m[s], static_cast<uint32_t>(hidden_size_), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.input_norm.buffer offset:lw.input_norm.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(gpu_m[s], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

        auto encode_half_cb = [&](int L, int s, id<MTLSharedEvent> wait_ev = nil, uint64_t wait_val = 0ull) -> id<MTLCommandBuffer> {
            const LayerWeights& lw = layers_[L];
            id inv1_buf = ane_->inv1_buffer(L);
            const uint32_t has_inv1 = (inv1_buf != nil) ? 1u : 0u;
            id inv1_bind = (inv1_buf != nil) ? inv1_buf : buf_normed_;

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (wait_ev != nil && wait_val > 0ull) {
                [cb encodeWaitForEvent:wait_ev value:wait_val];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

            if (L == 0 && s == 0 && !cow_ops.empty()) {
                encode_cow_page_copies(enc, cow_ops);
            }

            bool skip_norm = false;
            if (L == 0) {
                if (!use_cpu_embed_) {
                    EmbedParams ep{ms[s], static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
                    [enc setBuffer:(id<MTLBuffer>)embed_tokens_.w.buffer offset:embed_tokens_.w.offset atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)embed_tokens_.s.buffer offset:embed_tokens_.s.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)embed_tokens_.b.buffer offset:embed_tokens_.b.offset atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:tok_off[s] atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:0 atIndex:4];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(hidden_size_, ms[s], 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
            } else if (qs[s] > 0) {
                encode_ane_add_norm_half(enc, s, L);
                barrier();
                if (dflash_loaded_) {
                    int df_slot = dflash_->target_capture_slot(L - 1);
                    if (df_slot >= 0) {
                        encode_dflash_capture(enc, hid_bufs[s], 0, static_cast<int>(starts[s]),
                                              static_cast<int>(ms[s]), df_slot);
                    }
                }
                skip_norm = true;
            }

            encode_wide_dag_attn_gdn_subdag(enc, L, hid_bufs[s], dag, *plans[s], starts[s], ms[s],
                                            pre_pos, mns[s], mxs[s], skip_norm);

            if (use_buf_io && qs[s] > 0) {
                for (int sub = 0; sub < qs[s]; ++sub) {
                    const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                    const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                    const size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                    const size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                    AneBufPackParams bp{
                        sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(ane_->packed_width()),
                        blk_u, static_cast<uint32_t>(ane_->input_row_stride_elems(s, sub)),
                        has_inv1, rms_eps_, 0u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_prep_buf_f16_];
                    [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buffer offset:lw.post_attn_norm.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)inv1_bind offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(s, sub) offset:0 atIndex:4];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
                const uint32_t tgx_tp = ceil_div(static_cast<uint32_t>(ane_->packed_width()), 32u);
                const uint32_t tgy_tp = ceil_div(blk_u, 32u);
                for (int sub = 0; sub < qs[s]; ++sub) {
                    const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                    const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                    const size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                    AneBufPackParams bp{
                        sub_m, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(ane_->packed_width()),
                        blk_u, static_cast<uint32_t>(ane_->input_row_stride_elems(s, sub)),
                        has_inv1, rms_eps_, 0u
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_conv4d_buf_];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)ane_->input_mtl_buffer(s, sub) offset:0 atIndex:1];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(tgx_tp, tgy_tp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (is_c4d && qs[s] > 0) {
                for (int sub = 0; sub < qs[s]; ++sub) {
                    const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                    const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                    const size_t hid_off  = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                    const size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                    AnePackParams pp{
                        sub_m, blk_u, static_cast<uint32_t>(hidden_size_),
                        static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_prep_f16_];
                    [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buffer offset:lw.post_attn_norm.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)inv1_bind offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:3];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:6];
                    [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                const uint32_t tgx_tp = ceil_div(static_cast<uint32_t>(ane_->packed_width()), 32u);
                const uint32_t tgy_tp = ceil_div(blk_u, 32u);
                for (int sub = 0; sub < qs[s]; ++sub) {
                    const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                    const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                    const size_t norm_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(uint16_t);
                    AnePackParams pp{
                        sub_m, blk_u, static_cast<uint32_t>(hidden_size_),
                        static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_transpose_pack_];
                    [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:norm_off atIndex:0];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(tgx_tp, tgy_tp, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                for (int sub = 0; sub < qs[s]; ++sub) {
                    const uint32_t row0 = static_cast<uint32_t>(sub * blk);
                    const uint32_t sub_m = std::min(blk_u, ane_m[s] - row0);
                    const size_t hid_off = static_cast<size_t>(row0) * hidden_size_ * sizeof(float);
                    AnePackParams pp{
                        sub_m, blk_u, static_cast<uint32_t>(hidden_size_),
                        static_cast<uint32_t>(ane_->packed_width()), has_inv1, rms_eps_
                    };
                    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_ane_pack_];
                    [enc setBuffer:(id<MTLBuffer>)hid_bufs[s] offset:hid_off atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)lw.post_attn_norm.buffer offset:lw.post_attn_norm.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)inv1_bind offset:0 atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    [enc setTexture:(id<MTLTexture>)ane_->input_texture(s, sub) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            if (gpu_m[s] > 0u) {
                if (qs[s] > 0) barrier();
                const size_t tail_hid_off = static_cast<size_t>(ane_m[s]) * hidden_size_ * sizeof(float);
                encode_ane_tail_mlp(enc, lw, hid_bufs[s], tail_hid_off, gpu_m[s]);
                barrier();
            }

            // If half s has NO ANE part (`qs[s] == 0`), all ms[s] rows are already finalized at layer L -> capture now!
            if (qs[s] == 0 && dflash_loaded_) {
                int df_slot = dflash_->target_capture_slot(L);
                if (df_slot >= 0) {
                    encode_dflash_capture(enc, hid_bufs[s], 0, static_cast<int>(starts[s]),
                                          static_cast<int>(ms[s]), df_slot);
                }
            }
            [enc endEncoding];
            return cb;
        };

        bool slot_inflight[2] = { false, false };
        struct WideAneGuard {
            AneMlpEngine* ane;
            bool* inflight;
            id<MTLCommandBuffer> cb = nil;
            id<MTLCommandBuffer> ring_cbs[4] = { nil, nil, nil, nil };
            bool active = true;
            ~WideAneGuard() {
                if (active) {
                    if (ane && (inflight[0] || inflight[1])) {
                        ane->cancel_and_drain_slots();
                        inflight[0] = false;
                        inflight[1] = false;
                    }
                    if (cb != nil) {
                        if (cb.status >= MTLCommandBufferStatusCommitted &&
                            cb.status < MTLCommandBufferStatusCompleted) {
                            [cb waitUntilCompleted];
                        }
                        cb = nil;
                    }
                    for (int k = 0; k < 4; ++k) {
                        if (ring_cbs[k] != nil) {
                            if (ring_cbs[k].status >= MTLCommandBufferStatusCommitted &&
                                ring_cbs[k].status < MTLCommandBufferStatusCompleted) {
                                [ring_cbs[k] waitUntilCompleted];
                            }
                            ring_cbs[k] = nil;
                        }
                    }
                }
            }
        } guard{ane_.get(), slot_inflight};

        const bool use_async_ev = (!kWideProf && ane_->shared_event(0) != nil && ane_->shared_event(1) != nil);
        double wp_gpu_ms = 0.0, wp_ane_ms = 0.0, wp_fin_ms = 0.0;
        double wp_gdn_gpu = 0.0, wp_fa_gpu = 0.0;

        if (use_async_ev) {
            id<MTLSharedEvent> slot_ev[2] = {
                (id<MTLSharedEvent>)ane_->shared_event(0),
                (id<MTLSharedEvent>)ane_->shared_event(1)
            };
            uint64_t slot_ev_val[2]   = { slot_ev[0].signaledValue, slot_ev[1].signaledValue };
            uint64_t slot_wait_val[2] = { 0ull, 0ull };

            auto drain_wide_async = [&]() {
                ane_->cancel_and_drain_slots();
                slot_inflight[0] = false;
                slot_inflight[1] = false;
                for (int k = 0; k < 4; ++k) {
                    if (guard.ring_cbs[k] != nil) {
                        [guard.ring_cbs[k] waitUntilCompleted];
                        guard.ring_cbs[k] = nil;
                    }
                }
                guard.active = false;
            };

            @autoreleasepool {
                const int total_steps = num_layers_ * 2;
                for (int step = 0; step < total_steps; ++step) {
                    const int L = step >> 1;
                    const int s = step & 1;
                    const int ridx = step & 3;

                    if (guard.ring_cbs[ridx] != nil) {
                        id<MTLCommandBuffer> old_cb = guard.ring_cbs[ridx];
                        [old_cb waitUntilCompleted];
                        guard.ring_cbs[ridx] = nil;
                        if (old_cb.error || ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                            std::string err_msg = old_cb.error
                                ? (std::string("Metal Wide-DAG 2-Half async GPU error: ") + [[old_cb.error localizedDescription] UTF8String])
                                : (std::string("Wide-DAG 2-Half ANE async error: ") +
                                   (ane_->has_slot_error(0) ? ane_->take_slot_error(0) : ane_->take_slot_error(1)));
                            drain_wide_async();
                            rollback_wide_error();
                            throw std::runtime_error(err_msg);
                        }
                    }

                    id<MTLCommandBuffer> cb = encode_half_cb(
                        L, s, slot_wait_val[s] > 0ull ? slot_ev[s] : nil, slot_wait_val[s]);
                    if (qs[s] > 0) {
                        const uint64_t gpu_sig = ++slot_ev_val[s];
                        const uint64_t ane_sig = ++slot_ev_val[s];
                        [cb encodeSignalEvent:slot_ev[s] value:gpu_sig];
                        [cb commit];
                        guard.ring_cbs[ridx] = cb;
                        ane_->submit_slot_async_event(L, s, qs[s], slot_ev[s], gpu_sig, ane_sig);
                        slot_inflight[s] = true;
                        slot_wait_val[s] = ane_sig;
                    } else {
                        [cb commit];
                        guard.ring_cbs[ridx] = cb;
                        slot_wait_val[s] = 0ull;
                    }
                }

                id<MTLCommandBuffer> cb_fin = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                if (slot_wait_val[0] > 0ull) [cb_fin encodeWaitForEvent:slot_ev[0] value:slot_wait_val[0]];
                if (slot_wait_val[1] > 0ull) [cb_fin encodeWaitForEvent:slot_ev[1] value:slot_wait_val[1]];
                id<MTLComputeCommandEncoder> enc = [cb_fin computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (qs[0] > 0) encode_ane_add_half(enc, 0);
                if (qs[1] > 0) encode_ane_add_half(enc, 1);
                if (qs[0] > 0 || qs[1] > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (dflash_loaded_) {
                    int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
                    if (slot_last >= 0) {
                        if (qs[0] > 0) {
                            encode_dflash_capture(enc, buf_hidden_, 0, 0, static_cast<int>(ms[0]), slot_last);
                        }
                        if (qs[1] > 0) {
                            encode_dflash_capture(enc, buf_hidden_alt_, 0, static_cast<int>(starts[1]),
                                                  static_cast<int>(ms[1]), slot_last);
                        }
                        if (qs[0] > 0 || qs[1] > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }
                encode_wide_dag_lmhead_verify(enc, buf_hidden_, ms[0], buf_hidden_alt_, ms[1], is_greedy, v_margin, v_rp);
                [enc endEncoding];
                [cb_fin commit];
                guard.cb = cb_fin;

                // Collect remaining ring CBs + cb_fin: cancel ANE immediately on any GPU/ANE error (no 5s stall!)
                // and harvest wait_slot / take_slot_error BEFORE drain so ANE errors are NEVER silently erased!
                NSError* first_cb_err = nil;
                std::string ane_err_str;
                bool canceled_ane = false;
                auto abort_wide_ane_early = [&]() {
                    if (!canceled_ane) {
                        if (ane_err_str.empty()) {
                            if (ane_->has_slot_error(0)) ane_err_str = ane_->take_slot_error(0);
                            else if (ane_->has_slot_error(1)) ane_err_str = ane_->take_slot_error(1);
                        }
                        canceled_ane = true;
                        ane_->cancel_and_drain_slots();
                        slot_inflight[0] = false;
                        slot_inflight[1] = false;
                    }
                };
                for (int k = 0; k < 4; ++k) {
                    if (guard.ring_cbs[k] != nil) {
                        id<MTLCommandBuffer> rcb = guard.ring_cbs[k];
                        [rcb waitUntilCompleted];
                        guard.ring_cbs[k] = nil;
                        if (rcb.error) {
                            if (!first_cb_err) first_cb_err = rcb.error;
                            abort_wide_ane_early();
                        } else if (ane_->has_slot_error(0) || ane_->has_slot_error(1)) {
                            abort_wide_ane_early();
                        }
                    }
                }
                [cb_fin waitUntilCompleted];
                guard.cb = nil;
                if (cb_fin.error) {
                    if (!first_cb_err) first_cb_err = cb_fin.error;
                    abort_wide_ane_early();
                }

                if (first_cb_err || !ane_err_str.empty()) {
                    abort_wide_ane_early();
                } else {
                    for (int s = 0; s < 2; ++s) {
                        if (slot_inflight[s]) {
                            try {
                                ane_->wait_slot(s);
                            } catch (const std::exception& e) {
                                if (ane_err_str.empty()) ane_err_str = e.what();
                            }
                            if (ane_err_str.empty() && ane_->has_slot_error(s)) {
                                ane_err_str = ane_->take_slot_error(s);
                            }
                            slot_inflight[s] = false;
                        }
                    }
                }
                guard.active = false;
                if (first_cb_err || !ane_err_str.empty()) {
                    std::string err_msg = first_cb_err
                        ? (std::string("Metal Wide-DAG Mode-B async finalize error: ") + [[first_cb_err localizedDescription] UTF8String])
                        : (std::string("Wide-DAG Mode-B ANE async error: ") + ane_err_str);
                    rollback_wide_error();
                    throw std::runtime_error(err_msg);
                }
                kv_pool_.finish_cow_ops(cow_ops);
                wide_cow_guard.committed = true;
            }
        } else {
            @autoreleasepool {
                const int total_steps = num_layers_ * 2;
                id<MTLCommandBuffer> cur_cb = encode_half_cb(0, 0);
                auto twg0 = std::chrono::steady_clock::now();
                [cur_cb commit];
                guard.cb = cur_cb;

                for (int step = 0; step < total_steps; ++step) {
                    const int L = step >> 1;
                    const int s = step & 1;
                    const int other = 1 - s;

                    id<MTLCommandBuffer> next_cb = nil;
                    if (step + 1 < total_steps) {
                        next_cb = encode_half_cb((step + 1) >> 1, (step + 1) & 1);
                    }

                    [cur_cb waitUntilCompleted];
                    guard.cb = nil;
                    if (cur_cb.error) {
                        rollback_wide_error();
                        throw std::runtime_error(std::string("Metal Wide-DAG 2-Half GPU||ANE error: ") +
                                                 [[cur_cb.error localizedDescription] UTF8String]);
                    }
                    if (kWideProf) {
                        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - twg0).count();
                        wp_gpu_ms += dt;
                        if (layers_[L].is_linear) wp_gdn_gpu += dt; else wp_fa_gpu += dt;
                    }

                    if (slot_inflight[other] && ane_->is_slot_done(other)) {
                        ane_->wait_slot(other);
                        slot_inflight[other] = false;
                        if (next_cb != nil) {
                            twg0 = std::chrono::steady_clock::now();
                            [next_cb commit];
                            cur_cb = next_cb;
                            guard.cb = cur_cb;
                        }
                        if (qs[s] > 0) {
                            ane_->submit_slot(L, s, qs[s]);
                            slot_inflight[s] = true;
                        }
                    } else {
                        if (qs[s] > 0) {
                            ane_->submit_slot(L, s, qs[s]);
                            slot_inflight[s] = true;
                        }
                        if (slot_inflight[other]) {
                            auto twa0 = std::chrono::steady_clock::now();
                            ane_->wait_slot(other);
                            slot_inflight[other] = false;
                            if (kWideProf) wp_ane_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - twa0).count();
                        }
                        if (next_cb != nil) {
                            twg0 = std::chrono::steady_clock::now();
                            [next_cb commit];
                            cur_cb = next_cb;
                            guard.cb = cur_cb;
                        }
                    }
                }

                // Drain final L63 ANE slots & run final add + DFlash L63 capture + striped LM Head!
                for (int s = 0; s < 2; ++s) {
                    if (slot_inflight[s]) {
                        auto twa0 = std::chrono::steady_clock::now();
                        ane_->wait_slot(s);
                        slot_inflight[s] = false;
                        if (kWideProf) wp_ane_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - twa0).count();
                    }
                }
                auto twf0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb_fin = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb_fin computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (qs[0] > 0) encode_ane_add_half(enc, 0);
                if (qs[1] > 0) encode_ane_add_half(enc, 1);
                if (qs[0] > 0 || qs[1] > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (dflash_loaded_) {
                    int slot_last = dflash_->target_capture_slot(num_layers_ - 1);
                    if (slot_last >= 0) {
                        if (qs[0] > 0) {
                            encode_dflash_capture(enc, buf_hidden_, 0, 0, static_cast<int>(ms[0]), slot_last);
                        }
                        if (qs[1] > 0) {
                            encode_dflash_capture(enc, buf_hidden_alt_, 0, static_cast<int>(starts[1]),
                                                  static_cast<int>(ms[1]), slot_last);
                        }
                        if (qs[0] > 0 || qs[1] > 0) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }
                encode_wide_dag_lmhead_verify(enc, buf_hidden_, ms[0], buf_hidden_alt_, ms[1], is_greedy, v_margin, v_rp);
                [enc endEncoding];
                [cb_fin commit];
                guard.cb = cb_fin;
                [cb_fin waitUntilCompleted];
                guard.cb = nil;
                guard.active = false;
                if (kWideProf) {
                    wp_fin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - twf0).count();
                    std::fprintf(stderr, "  [wide_b] a={%u,%u} g={%u,%u} gpu_cb=%.1f(gdn=%.1f,fa=%.1f) ane_wait=%.1f fin_lm=%.1f\n",
                                 ane_m[0], ane_m[1], gpu_m[0], gpu_m[1], wp_gpu_ms, wp_gdn_gpu, wp_fa_gpu, wp_ane_ms, wp_fin_ms);
                }
                if (cb_fin.error) {
                    rollback_wide_error();
                    throw std::runtime_error(std::string("Metal Wide-DAG Mode-B finalize error: ") +
                                             [[cb_fin.error localizedDescription] UTF8String]);
                }
                kv_pool_.finish_cow_ops(cow_ops);
                wide_cow_guard.committed = true;
            }
        }
    } else {
        // Mode A: Single-CB GPU-Only Wide-DAG (default --ane-rows 256, keeps 720 tok/s r256 prefill untouched!)
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

            if (!cow_ops.empty()) {
                encode_cow_page_copies(enc, cow_ops);
            }

            if (!use_cpu_embed_) {
                EmbedParams ep{M, static_cast<uint32_t>(hidden_size_), static_cast<uint32_t>(vocab_size_)};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_embed_];
                [enc setBuffer:(id<MTLBuffer>)embed_tokens_.w.buffer offset:embed_tokens_.w.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)embed_tokens_.s.buffer offset:embed_tokens_.s.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)embed_tokens_.b.buffer offset:embed_tokens_.b.offset atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_token_ids_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(hidden_size_, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }

            for (int L = 0; L < num_layers_; ++L) {
                const LayerWeights& lw = layers_[L];
                encode_wide_dag_attn_gdn_subdag(enc, L, buf_hidden_, dag, full_plan, 0u, M,
                                                pre_pos, mn_all, mx_all, /*skip_input_norm=*/false);
                // Post-attention RMSNorm + MLP
                const TensorView& pan = (lw.ane_share_idx >= 0) ? lw.post_attn_norm_share : lw.post_attn_norm;
                NormParams np{M, static_cast<uint32_t>(hidden_size_), rms_eps_};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_rmsnorm_f16_];
                [enc setBuffer:(id<MTLBuffer>)buf_hidden_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)pan.buffer offset:pan.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                encode_mlp_q4(enc, lw, M);
                if (dflash_loaded_) {
                    int df_slot = dflash_->target_capture_slot(L);
                    if (df_slot >= 0) {
                        encode_dflash_capture(enc, buf_hidden_, 0, 0, static_cast<int>(M), df_slot);
                    }
                }
            }

            encode_wide_dag_lmhead_verify(enc, buf_hidden_, M, nil, 0u, is_greedy, v_margin, v_rp);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                rollback_wide_error();
                throw std::runtime_error(std::string("Metal Wide-DAG Mode-A CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            wide_cow_guard.committed = true;
        }
    }

    // 5. Exact Lossless Wide-DAG Verification (Greedy = 100% bit-exact AR; T > 0 = exact SpecInfer+Leviathan!)
    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    WideDagVerifyResult vr{};
    if (is_greedy) {
        const uint32_t* u_preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_wide_argmax_ contents]);
        int32_t i_preds[WIDE_DAG_MAX_NODES];
        for (uint32_t i = 0; i < M; ++i) i_preds[i] = static_cast<int32_t>(u_preds[i]);
        vr = verify_wide_dag_greedy_argmax(dag, i_preds);
    } else {
        const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
        const LogitCand* cands = (v_margin > 0.0f)
            ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_wide_cands_ contents]) : nullptr;
        const uint32_t* cnts = (v_margin > 0.0f)
            ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_wide_cnt_ contents]) : nullptr;
        const DraftDist* dds = has_inpaint_dist0 ? &inpaint_dist0 : nullptr;
        const int n_dds = has_inpaint_dist0 ? 1 : 0;

        // When M <= WIDE_LM_STRIPE (1 stripe), buf_wide_logits_ already holds exact full FP32 logits for all rows!
        // When M > WIDE_LM_STRIPE, use exact on-demand single-row LM-head fallback if compact_margin <= 0
        // (cands == nullptr) OR if any row overflowed MAX_VERIFY_CANDS / has 0 or non-finite cands (NEVER pass nullptr!).
        bool need_ondemand_lmhead = (M > WIDE_LM_STRIPE) && (cands == nullptr || cnts == nullptr);
        if (!need_ondemand_lmhead && M > WIDE_LM_STRIPE) {
            for (uint32_t u = 0u; u < M; ++u) {
                const uint32_t rc = cnts[u];
                if (rc == 0u || rc > MAX_VERIFY_CANDS ||
                    !std::isfinite(cands[static_cast<size_t>(u) * MAX_VERIFY_CANDS].val)) {
                    need_ondemand_lmhead = true;
                    break;
                }
            }
        }

        if (!need_ondemand_lmhead) {
            const float* full_lg = (M <= WIDE_LM_STRIPE)
                ? reinterpret_cast<const float*>([(id<MTLBuffer>)buf_wide_logits_ contents]) : nullptr;
            vr = verify_wide_dag(
                dag, *sampler, full_lg, vocab_size_, cands, cnts, MAX_VERIFY_CANDS,
                dds, n_dds, /*observe_tokens=*/has_pen, /*use_gumbel_clock=*/!has_pen,
                &info_.eos_token_ids);
        } else {
            // Exact on-demand single-row LM-head fallback for overflowed / uncompacted rows when M > WIDE_LM_STRIPE
            auto compute_row_full_logits = [&](uint16_t row) -> const float* {
                @autoreleasepool {
                    id<MTLCommandBuffer> lcb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                    id<MTLComputeCommandEncoder> lenc = [lcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    const size_t x_off = static_cast<size_t>(row) * static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
                    encode_qmm_q4_f16x(lenc, lm_head_, buf_normed_, x_off, buf_logits_, 0, 1u, false);
                    [lenc endEncoding];
                    [lcb commit];
                    [lcb waitUntilCompleted];
                    if (lcb.error) {
                        rollback_wide_error();
                        throw std::runtime_error(std::string("Metal Wide-DAG overflow row LM-head error: ") +
                                                 [[lcb.error localizedDescription] UTF8String]);
                    }
                }
                return reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            };

            std::array<std::vector<uint16_t>, WIDE_DAG_MAX_NODES> ch_map{};
            for (uint32_t u = 1u; u < M; ++u) {
                if (dag.parent[u] >= 0 && static_cast<uint32_t>(dag.parent[u]) < u) {
                    ch_map[static_cast<uint32_t>(dag.parent[u])].push_back(static_cast<uint16_t>(u));
                }
            }
            uint16_t cur = 0u;
            vr.accepted_nodes.push_back(cur);
            int child_toks[WIDE_DAG_MAX_NODES];
            uint16_t child_nodes[WIDE_DAG_MAX_NODES];
            const bool use_gc = !has_pen;

            while (true) {
                const LogitCand* row_cands = (cands != nullptr)
                    ? (cands + static_cast<size_t>(cur) * MAX_VERIFY_CANDS) : nullptr;
                const uint32_t row_cnt = (cnts != nullptr) ? cnts[cur] : 0u;
                const bool row_ovf = (row_cands == nullptr || cnts == nullptr || row_cnt == 0u ||
                                      row_cnt > MAX_VERIFY_CANDS || !std::isfinite(row_cands[0].val));
                const float* row_lg = row_ovf ? compute_row_full_logits(cur) : nullptr;
                const LogitCand* eff_cands = row_ovf ? nullptr : row_cands;
                const uint32_t eff_cnt = row_ovf ? 0u : row_cnt;
                const auto& ch = ch_map[cur];

                bool any_valid_dist = false;
                uint16_t kant_node = WIDE_DAG_MAX_NODES;
                int kant_count = 0;
                for (uint16_t c : ch) {
                    const int16_t didx = dag.draft_dist_idx[c];
                    if (dds && didx >= 0 && didx < n_dds) {
                        any_valid_dist = true;
                        if (dag.draft_node_kind[c] == DRAFT_NODE_KANT_NEG) {
                            if (kant_count == 0) kant_node = c;
                            ++kant_count;
                        }
                    }
                }
                if (!any_valid_dist && use_gc) {
                    const uint64_t seq_pos = static_cast<uint64_t>(dag.mask_base_pos) +
                                             static_cast<uint64_t>(dag.depth[cur]);
                    const int pred = sampler->sample_gumbel_clock(
                        eff_cands, eff_cnt, MAX_VERIFY_CANDS, row_lg, vocab_size_, seq_pos);
                    vr.emitted_tokens.push_back(pred);
                    int32_t match_child = -1;
                    for (uint16_t c : ch) {
                        if (dag.token_id[c] == pred) { match_child = static_cast<int32_t>(c); break; }
                    }
                    if (match_child < 0 || is_eos_token(pred)) {
                        vr.bonus_token = pred;
                        vr.last_accepted_node = cur;
                        vr.num_draft_accepted = static_cast<int>(vr.accepted_nodes.size()) - 1;
                        break;
                    }
                    if (has_pen) sampler->observe(pred);
                    cur = static_cast<uint16_t>(match_child);
                    vr.accepted_nodes.push_back(cur);
                    continue;
                }

                int n_ch = 0;
                int chosen_child = -1;
                int chosen_tok = 0;
                if (kant_node < WIDE_DAG_MAX_NODES && kant_count == 1) {
                    const DraftDist* kdist = &dds[dag.draft_dist_idx[kant_node]];
                    child_nodes[0] = kant_node;
                    child_toks[0] = dag.token_id[kant_node];
                    n_ch = 1;
                    for (uint16_t c : ch) {
                        if (c == kant_node) continue;
                        const int tok = dag.token_id[c];
                        bool dup = false;
                        for (int j = 0; j < n_ch; ++j) if (child_toks[j] == tok) { dup = true; break; }
                        if (dup) continue;
                        child_nodes[n_ch] = c;
                        child_toks[n_ch] = tok;
                        ++n_ch;
                    }
                    chosen_tok = sampler->verify_tree_node_kantorovich(
                        eff_cands, eff_cnt, MAX_VERIFY_CANDS, row_lg, vocab_size_,
                        child_toks, n_ch, kdist, chosen_child);
                } else {
                    const DraftDist* child0_dist = nullptr;
                    for (uint16_t c : ch) {
                        const int16_t didx = dag.draft_dist_idx[c];
                        if (!child0_dist && dds && didx >= 0 && didx < n_dds) {
                            child0_dist = &dds[didx];
                            child_nodes[0] = c;
                            child_toks[0] = dag.token_id[c];
                            n_ch = 1;
                            break;
                        }
                    }
                    for (uint16_t c : ch) {
                        if (child0_dist && c == child_nodes[0]) continue;
                        const int tok = dag.token_id[c];
                        bool dup = false;
                        for (int j = 0; j < n_ch; ++j) if (child_toks[j] == tok) { dup = true; break; }
                        if (dup) continue;
                        child_nodes[n_ch] = c;
                        child_toks[n_ch] = tok;
                        ++n_ch;
                    }
                    chosen_tok = sampler->verify_tree_node_dist(
                        eff_cands, eff_cnt, MAX_VERIFY_CANDS, row_lg, vocab_size_,
                        child_toks, n_ch, child0_dist, chosen_child);
                }
                vr.emitted_tokens.push_back(chosen_tok);
                if (chosen_child < 0 || chosen_child >= n_ch || is_eos_token(chosen_tok)) {
                    vr.bonus_token = chosen_tok;
                    vr.last_accepted_node = cur;
                    vr.num_draft_accepted = static_cast<int>(vr.accepted_nodes.size()) - 1;
                    break;
                }
                if (has_pen) sampler->observe(chosen_tok);
                cur = child_nodes[chosen_child];
                vr.accepted_nodes.push_back(cur);
            }
        }
    }

    // Clamp cleanly on mid-path EOS so post-EOS tokens are never committed to KV/GDN/DFlash!
    int accepted = 0;
    int bonus_tok = vr.bonus_token;
    uint16_t last_node = 0u;
    for (size_t i = 0; i < vr.emitted_tokens.size(); ++i) {
        const int tok = vr.emitted_tokens[i];
        out_tokens.push_back(tok);
        if (i + 1 < vr.accepted_nodes.size() && !is_eos_token(tok)) {
            ++accepted;
            last_node = vr.accepted_nodes[i + 1];
        } else {
            bonus_tok = tok;
            break;
        }
    }

    const uint32_t win_len = static_cast<uint32_t>(accepted + 1);
    WidePathReplayParams wpr = extract_winning_path(
        dag, last_node, static_cast<uint32_t>(pre_pos),
        static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(head_dim_),
        static_cast<uint32_t>(kv_bits_));
    bool path_noncontig = false;
    for (uint32_t j = 0; j < wpr.len; ++j) {
        if (wpr.path[j] != j) { path_noncontig = true; break; }
    }

    // 6. Exact Winning-Path Commit CB: GDN Replay (48L) + Paged KV Compaction (16L) + DFlash Context Commit!
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();

        // Gather non-contiguous winning rows of buf_df_capture_ in-place (wpr.path[j] >= j strictly increasing!)
        if (dflash_loaded_ && path_noncontig) {
            const size_t row_bytes = dflash_->config().target_layer_ids.size() *
                                     static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t j = 0; j < wpr.len; ++j) {
                if (wpr.path[j] != j) {
                    [blit copyFromBuffer:(id<MTLBuffer>)buf_df_capture_
                            sourceOffset:static_cast<size_t>(wpr.path[j]) * row_bytes
                                toBuffer:(id<MTLBuffer>)buf_df_capture_
                       destinationOffset:static_cast<size_t>(j) * row_bytes
                                    size:row_bytes];
                }
            }
            [blit endEncoding];
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        // 16 FA layers: compact non-contiguous KV pages concurrently (no barrier needed against GDN replay)
        if (path_noncontig) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_compact_paged_wide_];
            [enc setBytes:&wpr length:sizeof(wpr) atIndex:3];
            for (int L = 0; L < num_layers_; ++L) {
                if (layers_[L].is_linear) continue;
                LayerState& st = states_[L];
                use_kv_slab_resources(enc, L, /*write=*/true);
                [enc setBuffer:(id<MTLBuffer>)st.buf_slab_table offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }

        // 48 independent GDN layers: Zero-Replay Rank-L Tree-WY Commit (M <= 64 Mode-A, 1 wave + 1 barrier!),
        // or batched serial replay with GDN_REPLAY_FLAG_SKIP_Q_OUT for M > 64 / Mode-B!
        std::vector<int> wide_lin_layers;
        wide_lin_layers.reserve(static_cast<size_t>(num_layers_));
        for (int L = 0; L < num_layers_; ++L) {
            if (layers_[L].is_linear) wide_lin_layers.push_back(L);
        }

        const GdnPrepParams pp{win_len, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_head_k_dim_),
                               static_cast<uint32_t>(lin_num_v_heads_), static_cast<uint32_t>(lin_conv_dim_), rms_eps_};
        const bool wide_used_wy64 = (!use_mode_b && M <= 64u && buf_wide_wy_k_ != nil &&
                                     pso_gdn_tree_wy_factor_m64_ != nil && pso_gdn_tree_wy_verify_m64_ != nil &&
                                     pso_gdn_tree_wy_commit_ != nil && lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128);
        if (wide_used_wy64) {
            WidePathReplayParams wpr_conv = wpr;
            wpr_conv.pad0 = GDN_REPLAY_FLAG_CONV_STATE_ONLY;
            GdnTreeWyCommitParams cp{};
            cp.len         = win_len;
            cp.Hk          = static_cast<uint32_t>(lin_num_k_heads_);
            cp.Hv          = static_cast<uint32_t>(lin_num_v_heads_);
            cp.Dk          = static_cast<uint32_t>(lin_head_k_dim_);
            cp.Dv          = static_cast<uint32_t>(lin_head_v_dim_);
            cp.k_slot_base = 0u;
            cp.u_slot_base = 0u;
            const uint32_t salt_base = (++gdn_sr_step_) * 0x9E3779B9u;
            for (uint32_t j = 0u; j < win_len; ++j) cp.path[j] = wpr.path[j];

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_wide_];
            [enc setBytes:&pp length:sizeof(pp) atIndex:13];
            [enc setBytes:&wpr_conv length:sizeof(wpr_conv) atIndex:15];
            for (int L : wide_lin_layers) {
                const LayerWeights& lw = layers_[L];
                LayerState& st = states_[L];
                [enc setBuffer:(id<MTLBuffer>)wide_rec_qkv_[L] offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)wide_rec_a_[L] offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)wide_rec_b_[L] offset:0 atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_dummy_ offset:0 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_tree_wy_commit_];
            const MTLSize commit_grid = MTLSizeMake(ceil_div(static_cast<uint32_t>(lin_head_v_dim_), 32u),
                                                    static_cast<uint32_t>(lin_num_v_heads_), 1);
            for (int L : wide_lin_layers) {
                const int lin_idx = lin_layer_index_[static_cast<size_t>(L)];
                LayerState& st = states_[L];
                cp.sr_salt = salt_base ^ (static_cast<uint32_t>(L) * 0x85EBCA6Bu);
                [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_k_     offset:static_cast<size_t>(lin_idx) * wide_wy_k_stride_     atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_u_     offset:static_cast<size_t>(lin_idx) * wide_wy_u_stride_     atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_wide_wy_gamma_ offset:static_cast<size_t>(lin_idx) * wide_wy_gamma_stride_ atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:commit_grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier();
        } else {
            WidePathReplayParams wpr_skipq = wpr;
            wpr_skipq.pad0 = GDN_REPLAY_FLAG_SKIP_Q_OUT;
            auto align256 = [](size_t v) -> size_t { return (v + 255ull) & ~255ull; };
            const size_t st_conv = align256(static_cast<size_t>(win_len) * lin_conv_dim_ * sizeof(float));
            const size_t st_q    = align256(static_cast<size_t>(win_len) * lin_num_k_heads_ * lin_head_k_dim_ * sizeof(float));
            const size_t st_k    = st_q;
            const size_t st_gb   = align256(static_cast<size_t>(win_len) * lin_num_v_heads_ * sizeof(float));
            size_t max_b = wide_lin_layers.size();
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_qkv_conv_ length]) / std::max<size_t>(1u, st_conv));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_q_ length])        / std::max<size_t>(1u, st_q));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_k_ length])        / std::max<size_t>(1u, st_k));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_g_ length])        / std::max<size_t>(1u, st_gb));
            max_b = std::min(max_b, static_cast<size_t>([(id<MTLBuffer>)buf_beta_ length])     / std::max<size_t>(1u, st_gb));
            const size_t batch_n = std::max<size_t>(1u, max_b);

            const GdnRecParams rp{win_len, static_cast<uint32_t>(lin_num_k_heads_), static_cast<uint32_t>(lin_num_v_heads_),
                                  static_cast<uint32_t>(lin_head_k_dim_), static_cast<uint32_t>(lin_head_v_dim_),
                                  static_cast<uint32_t>(lin_conv_dim_) | 0x80000000u};

            for (size_t b0 = 0; b0 < wide_lin_layers.size(); b0 += batch_n) {
                const size_t b1 = std::min(wide_lin_layers.size(), b0 + batch_n);

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_prework_replay_wide_];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc setBytes:&wpr_skipq length:sizeof(wpr_skipq) atIndex:15];
                for (size_t bi = b0; bi < b1; ++bi) {
                    const int L = wide_lin_layers[bi];
                    const size_t slot = bi - b0;
                    const LayerWeights& lw = layers_[L];
                    LayerState& st = states_[L];
                    [enc setBuffer:(id<MTLBuffer>)wide_rec_qkv_[L] offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)lw.conv1d_w.buffer offset:lw.conv1d_w.offset atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)st.conv_state offset:0 atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:slot * st_conv atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:slot * st_q atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:slot * st_k atIndex:6];
                    [enc setBuffer:(id<MTLBuffer>)wide_rec_a_[L] offset:0 atIndex:7];
                    [enc setBuffer:(id<MTLBuffer>)wide_rec_b_[L] offset:0 atIndex:8];
                    [enc setBuffer:(id<MTLBuffer>)lw.A_log.buffer offset:lw.A_log.offset atIndex:9];
                    [enc setBuffer:(id<MTLBuffer>)lw.dt_bias.buffer offset:lw.dt_bias.offset atIndex:10];
                    [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:slot * st_gb atIndex:11];
                    [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:slot * st_gb atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(2u * lin_num_k_heads_ + lin_num_v_heads_, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_gdn_rec_];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                for (size_t bi = b0; bi < b1; ++bi) {
                    const int L = wide_lin_layers[bi];
                    const size_t slot = bi - b0;
                    LayerState& st = states_[L];
                    [enc setBuffer:(id<MTLBuffer>)buf_q_ offset:slot * st_q atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_k_ offset:slot * st_k atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_qkv_conv_ offset:slot * st_conv atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_g_ offset:slot * st_gb atIndex:3];
                    [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:slot * st_gb atIndex:4];
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:5];
                    [enc setBuffer:(id<MTLBuffer>)buf_attn_out_ offset:0 atIndex:6];
                    [enc setBuffer:(id<MTLBuffer>)st.ssm_state offset:0 atIndex:8];
                    [enc dispatchThreads:MTLSizeMake(32, lin_head_v_dim_ / 4, lin_num_v_heads_)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                barrier();
            }
        }

        if (dflash_loaded_) {
            encode_dflash_context_commit(enc, 0, static_cast<int>(win_len), pre_pos);
            df_kv_len_ = pre_pos + static_cast<int>(win_len);
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
            df_pending_commit_ = 0;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            rollback_wide_error();
            throw std::runtime_error(std::string("Metal Wide-DAG commit CB error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
    }

    // 7. Commit COW Radix KV pages & update host state / BetaGeomHazard
    pos_ = pre_pos + static_cast<int>(win_len);
    {
        int committed[WIDE_DAG_MAX_NODES];
        for (uint32_t j = 0; j < win_len; ++j) committed[j] = dag.token_id[wpr.path[j]];
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, committed, static_cast<int>(win_len),
                               rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        push_history_tokens_batch(committed, static_cast<size_t>(win_len), false);
    }
    wide_hazard_est_.observe(accepted, std::max(1, planned_spine_len));
    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);

    // Clear narrow suffix stream & pending sync (Wide-DAG committed synchronously)
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_throttle_skip_ = 0;
    df_zero_streak_ = 0;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;

    wide_last_acc_ = accepted;
    if (enable_patch_inpaint || use_patch_src) {
        wide_inpaint_cooldown_ = (accepted < 16) ? 6 : 0;
    } else if (wide_inpaint_cooldown_ > 0) {
        --wide_inpaint_cooldown_;
    }
    // Breakeven miss cooldown: back off to fast M=8 after a <75% acceptance miss (both Mode A and ANE Mode B)
    wide_miss_cooldown_ = (accepted * 4 < static_cast<int>(M) * 3) ? 3 : 0;
    // Maintain exact sequential cursor invariant: `last_suffix_src_pos_` == arena index of `hist.back()`,
    // so next `anchor_token` is expected at `last_suffix_src_pos_ + 1`.
    // Guard against session compaction triggered by `push_history_tokens_batch()` above!
    const bool sr_epoch_valid = (suffix_cache_.compact_epoch() == sr_epoch);
    if (!use_patch_src && sr.n_branches >= 1 && sr.b[0].best_pos >= 0) {
        int win_b = 0;
        if (accepted >= 1 && sr.n_branches >= 2 && sr.b[1].best_pos >= 0 &&
            dag.token_id[wpr.path[1]] == sr.b[1].cont[0] && dag.token_id[wpr.path[1]] != sr.b[0].cont[0]) {
            win_b = 1;
        }
        if (sr.b[win_b].from_session && !sr_epoch_valid) {
            last_suffix_src_pos_ = -1;
        } else {
            last_suffix_src_pos_ = sr.b[win_b].best_pos + static_cast<int32_t>(accepted);
            last_suffix_from_sess_ = sr.b[win_b].from_session;
        }
        last_suffix_stale_steps_ = 0;
    } else if (use_patch_src && pr.n_cands >= 1 && accepted >= 1) {
        const uint8_t win_bid = dag.branch_id[wpr.path[1]];
        int win_c = 0;
        int32_t bridge_used = 0;
        if (enable_patch_inpaint && inpaint_first_cand >= 0 && inpaint_lens[inpaint_first_cand] > 0) {
            const PatchCandidate& pc0 = pr.c[inpaint_first_cand];
            const uint8_t inp_bid = (pc0.bridge_len == 1) ? 2u : 1u;
            const uint8_t dir_bid = (pc0.bridge_len == 1) ? 1u : 2u;
            if (win_bid == inp_bid) {
                win_c = inpaint_first_cand;
                bridge_used = (actual_inpaint_bridge_len > 0) ? actual_inpaint_bridge_len : inpaint_lens[inpaint_first_cand];
            } else if (win_bid == dir_bid) {
                win_c = inpaint_first_cand;
                bridge_used = 0;
            } else if (win_bid >= 3u && static_cast<int>(win_bid - 3u) < pr.n_cands) {
                win_c = static_cast<int>(win_bid - 3u);
                bridge_used = 0;
            } else {
                win_c = inpaint_first_cand;
                bridge_used = 0;
            }
        } else if (static_cast<int>(win_bid) < pr.n_cands) {
            win_c = static_cast<int>(win_bid);
        }
        const PatchCandidate& wpc = pr.c[win_c];
        if (wpc.src_pos >= 0 && accepted > bridge_used && !(wpc.from_session && !sr_epoch_valid)) {
            // Mode 1 (bridge_len==0): suffix[0] == a[src_pos+1] -> hist.back() at src_pos + accepted.
            // Mode 2 (bridge_len>=1): suffix[0] == a[src_pos]   -> direct: src_pos + accepted - 1;
            //                                                      bridged (bridge_used tokens): src_pos + accepted - bridge_used - 1.
            const int32_t base_off = (wpc.bridge_len == 0) ? 0 : (-1 - bridge_used);
            last_suffix_src_pos_ = wpc.src_pos + static_cast<int32_t>(accepted) + base_off;
            last_suffix_from_sess_ = wpc.from_session;
        } else {
            last_suffix_src_pos_ = -1;
        }
        last_suffix_stale_steps_ = 0;
    } else {
        last_suffix_src_pos_ = -1;
        last_suffix_stale_steps_ = 0;
    }

    auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double prior_wide_ms = estimate_verify_ms(static_cast<int>(M), /*is_wide=*/true) /
                                 std::max(0.1, static_cast<double>(ema_wide_scale_));
    if (prior_wide_ms > 1.0 && total_ms > 1.0) {
        const float ratio = std::clamp(static_cast<float>(total_ms / prior_wide_ms), 0.5f, 2.5f);
        ema_wide_scale_ = 0.80f * ema_wide_scale_ + 0.20f * ratio;
    }
    if (kWideProf) {
        const char* src_tag = use_patch_src ? "PATCH" : "EXACT";
        std::fprintf(stderr, "[wide_prof] pos=%d src=%s mode=%s M=%u acc=%d/%u inpaint=%d total=%.2fms (%.1f tok/s)\n",
                     pre_pos, src_tag, use_mode_b ? "2SUB_ANE" : "GPU_WIDE", M, accepted, M - 1u,
                     (inpaint_first_cand >= 0) ? 1 : 0, total_ms,
                     (total_ms > 0.0) ? (1000.0 * static_cast<double>(win_len) / total_ms) : 0.0);
    }
    if (stats) {
        stats->gpu_ms = total_ms;
        stats->tokens_processed = static_cast<int>(win_len);
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = static_cast<int>(M - 1u);
        stats->pld_hits = 1;
    }
    return true;
}

void Qwen38Model::forward_dflash_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    // Turn-boundary reset (after prefill / snapshot restore)
    begin_decode_turn_if_needed();

    // Malleable PQ-DP Wide-DAG (M=16..128, GPU or 2-Sub-DAG GPU||ANE) on high-confidence
    // suffix/patch spans, leaving normal prose/chat on fast M=4/8 DFlash.
    SuffixResult wide_sr{};
    bool has_wide_sr = false;
    if (pld_enabled_ && pos_ + 16 <= max_seq_len_ && (max_spec_tokens_ <= 0 || max_spec_tokens_ >= 16)) {
        has_wide_sr = true;
        if (try_forward_wide_dag(anchor_token, sampler, out_tokens, stats, &wide_sr)) {
            return;
        }
    }
    const DFlashConfig& dcfg = dflash_->config();
    const int B = dcfg.block_size; // 8
    const int K = B - 1;           // 7
    const int spec_cap = (max_spec_tokens_ > 0) ? max_spec_tokens_ : B;
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const float v_rp     = sampler ? sampler->config().repeat_penalty : 1.0f;
    const int pre_pos = pos_;
    const int verify_B_cap = std::min(B, std::max(1, spec_cap));
    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, verify_B_cap, cow_ops);
    struct DFlashCowGuard {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        int pre_pos;
        bool committed = false;
        ~DFlashCowGuard() {
            if (!committed) {
                if (!ops.empty()) {
                    self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                }
                self->kv_pool_.truncate_seq(self->active_kv_pages_, pre_pos);
                self->sync_page_table_gpu();
            }
        }
    } cow_guard{this, cow_ops, pre_pos, false};
    invalidate_ram_snapshots_from(pre_pos);

    auto t0 = std::chrono::steady_clock::now();

    int draft[MAX_VERIFY] = {};
    DraftDist df_dists[MAX_VERIFY] = {};
    const DraftDist* active_df_dists = df_dists;
    bool use_sampled_q = false;
    bool used_pld = false;
    bool from_suffix_stream = false;
    int verify_K = K;
    double cb1_gpu_ms = 0.0, cb2_gpu_ms = 0.0, sel_us = 0.0;

    // Free M in {4, 8} Optimal BTV-Sequoia + 0-ms bigram_dot Tree state
    WideDag m8_dag;
    DraftDist m8_btv_dists[16]{};
    int m8_btv_num_dists = 0;
    bool ran_m8_tree = false;
    int m8_spine_len = K;
    float m8_raw_d0_pred = -1.0f;
    int m8_d0_mode1_id = -1;
    SuffixResult dflash_sr{};

    const bool kDfProf = rawmetal_profile_enabled();
    auto compute_dist_entropy = [](const double* probs, size_t n) -> float {
        double h = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double p = probs[i];
            if (p > 1e-15) h -= p * std::log(p);
        }
        return static_cast<float>(h);
    };

    // Lossless T >= 0 Zero-DFlash Deterministic Fast-Path:
    // bypasses DFlash CB #1 on active suffix streams and unambiguous SuffixCache hits.
    if (pld_enabled_ && spec_cap >= 2) {
        if (df_suffix_pos_ < df_suffix_len_ && anchor_token == df_suffix_expect_anchor_ &&
            (df_suffix_len_ - df_suffix_pos_) >= 2) {
            verify_K = std::min({K, spec_cap - 1, df_suffix_len_ - df_suffix_pos_});
            for (int d = 0; d < verify_K; ++d) draft[d] = df_suffix_buf_[df_suffix_pos_ + d];
            used_pld = true;
            from_suffix_stream = true;
        } else {
            df_suffix_pos_ = 0;
            df_suffix_len_ = 0;
            df_suffix_expect_anchor_ = -1;
            if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
                last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
                if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
            }
            const SuffixResult sr0 = has_wide_sr
                ? wide_sr
                : suffix_cache_.lookup(
                      token_history_, anchor_token, -1, SuffixBranch::MAX_CONT,
                      last_suffix_src_pos_, last_suffix_from_sess_);
            dflash_sr = sr0;
            if (sr0.n_branches >= 1) {
                const SuffixBranch& top = sr0.b[0];
                const bool cur_near = (last_suffix_src_pos_ >= 0 && top.from_session == last_suffix_from_sess_ &&
                                       top.best_pos >= last_suffix_src_pos_ - 8 && top.best_pos <= last_suffix_src_pos_ + 96);
                const bool unambiguous = (sr0.n_branches == 1) || cur_near ||
                                         (top.match_len >= 6 && top.match_len >= sr0.b[1].match_len + 2);
                const int min_match = top.from_session ? 4 : 8;
                const int min_cont = (top.match_len >= 6) ? 3 : 4;
                if (unambiguous && top.match_len >= min_match && top.cont_len >= min_cont) {
                    df_suffix_len_ = std::min(top.cont_len, SuffixBranch::MAX_CONT);
                    std::memcpy(df_suffix_buf_, top.cont, static_cast<size_t>(df_suffix_len_) * sizeof(int));
                    df_suffix_pos_ = 0;
                    df_suffix_expect_anchor_ = anchor_token;
                    // Set cursor to `top.best_pos - 1` so adding `accepted + 1` post-verify lands on `hist.back()`.
                    last_suffix_src_pos_ = top.best_pos - 1;
                    last_suffix_from_sess_ = top.from_session;
                    last_suffix_stale_steps_ = 0;
                    verify_K = std::min({K, spec_cap - 1, df_suffix_len_});
                    for (int d = 0; d < verify_K; ++d) draft[d] = df_suffix_buf_[d];
                    used_pld = true;
                    from_suffix_stream = true;
                }
            }
        }
        if (used_pld) {
            // Suffix hit immediately cancels adaptive throttle
            df_throttle_skip_ = 0;
            df_zero_streak_ = 0;
        }
    } else {
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
    }

    // Hardware-generalized M in {1, 4, 8} verify cost estimates (live GPU-timestamp EMA + hw scaling).
    const double eff_inter = is_moe_
        ? (static_cast<double>(moe_top_k_) * static_cast<double>(moe_intermediate_size_) +
           static_cast<double>(shared_expert_intermediate_size_))
        : static_cast<double>(intermediate_size_);
    const double model_scale = std::clamp(
        (static_cast<double>(num_layers_) / 64.0) *
        (static_cast<double>(hidden_size_) * eff_inter / (5120.0 * 17408.0)),
        0.05, 4.0);
    const double bw_scale = 546.0 / std::clamp(ctx_.estimated_bandwidth_gbs(), 60.0, 1200.0);
    const float mem_scale = static_cast<float>(model_scale * bw_scale);
    const float df1_prior_ms = (is_apple7_
        ? ((draft_vocab_size_ > 65536u) ? 10.6f : 8.8f)
        : ((draft_vocab_size_ > 65536u) ? 5.13f : 3.60f)) * static_cast<float>(bw_scale);
    const float df1_ms = (ema_df_cb1_ms_ > 0.1f) ? ema_df_cb1_ms_ : df1_prior_ms;
    const float gdn4_ms = 0.93f * mem_scale;
    const float gdn8_ms = 1.00f * mem_scale;
    const float t1_est = static_cast<float>(estimate_verify_ms(1, /*is_wide=*/false));
    const float t1_ms  = (df_m1_ms_ > 0.1f) ? df_m1_ms_ : std::max(t1_est, 1.0f);
    const float t2_tot = static_cast<float>(estimate_verify_ms(2, /*is_wide=*/false)) + gdn4_ms + df1_ms;
    const float t4_tot = static_cast<float>(estimate_verify_ms(4, /*is_wide=*/false)) + gdn4_ms + df1_ms;
    const float t8_tot = static_cast<float>(estimate_verify_ms(8, /*is_wide=*/false)) + gdn8_ms + df1_ms;

    // Zero-Lag Online Bayes-Risk M=1 Gate + legacy drought throttle (or exact 1-token budget clamp):
    // triggers single-CB M=1 target decode BEFORE launching CB #1 when M=1 strictly dominates M in {2, 4, 8}.
    // On Apple7, BTV-Sequoia M=8 tree yields ~1.35-1.45x over the linear geom_yield(accept_lcb) proxy used inside
    // m1_gate_, so apply a 1.40x tree-yield margin to prevent premature M=1 skips during 2.5-3.0 tok/rnd prose!
    const float m1_gate_margin = is_apple7_ ? 1.40f : 1.0f;
    const bool gate_skip_m1 = (spec_cap > 1 && df_throttle_skip_ <= 0) &&
        m1_gate_.should_skip_to_m1(t1_ms, t4_tot, t8_tot, 0.0f, last_bonus_entropy_, m1_gate_margin, t2_tot);
    if (!used_pld && (spec_cap <= 1 || df_throttle_skip_ > 0 || gate_skip_m1)) {
        if (df_throttle_skip_ > 0 && spec_cap > 1) --df_throttle_skip_;
        int next_tok = 0;
        float bonus_H = -1.0f;
        bool had_pending_work = false;
        @autoreleasepool {
            const bool saved_pending_sync = pending_sync_;
            const int saved_pending_replay_m = pending_replay_m_;
            const int saved_df_pending_commit = df_pending_commit_;
            const int saved_df_kv_len = df_kv_len_;
            const int saved_df_ring_max = df_ring_max_written_;
            std::vector<int> saved_quest_pages;
            if (sparse_kv_budget_ > 0) {
                saved_quest_pages.resize(static_cast<size_t>(num_layers_));
                for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
            }

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, 1, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            bool need_pre_barrier = false;
            if (pending_sync_ && pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, pending_path_noncontig_ ? pending_path_ : nullptr);
                pending_replay_m_ = 0;
                need_pre_barrier = true;
            }
            pending_sync_ = false;
            pending_path_noncontig_ = false;
            if (df_pending_commit_ > 0) {
                encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
                df_kv_len_ = df_pending_pos_ + df_pending_commit_;
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
                df_pending_commit_ = 0;
                need_pre_barrier = true;
            }
            had_pending_work = need_pre_barrier;
            if (need_pre_barrier) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_cow_page_copies(enc, cow_ops);
            encode_chunk(enc, 1, pre_pos, true, is_greedy, false, false, 0.0f, false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/1);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                pending_sync_ = saved_pending_sync;
                pending_replay_m_ = saved_pending_replay_m;
                df_pending_commit_ = saved_df_pending_commit;
                df_kv_len_ = saved_df_kv_len;
                df_ring_max_written_ = saved_df_ring_max;
                if (!saved_quest_pages.empty()) {
                    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
                }
                kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal DFlash-throttled M=1 CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
        if (!had_pending_work && cb2_gpu_ms > 0.1) {
            const float m1_ms = static_cast<float>(cb2_gpu_ms);
            df_m1_ms_ = (df_m1_ms_ > 0.0f) ? (0.75f * df_m1_ms_ + 0.25f * m1_ms) : m1_ms;
        }
        if (is_greedy) {
            next_tok = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
        } else {
            const float* lg = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            const size_t pn = sampler->extract_target_distribution(
                nullptr, 0u, 0u, lg, vocab_size_, cal_p_ids_, cal_p_probs_);
            next_tok = (pn > 0u) ? sampler->sample_from_dist(cal_p_ids_.data(), cal_p_probs_.data(), pn) : 0;
            if (pn > 0u) bonus_H = compute_dist_entropy(cal_p_probs_.data(), pn);
        }
        last_bonus_entropy_ = bonus_H;
        m1_gate_.observe_m1_skip(bonus_H);
        out_tokens.push_back(next_tok);
        pos_ = pre_pos + 1;
        df_kv_len_ = pos_;
        df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        df_pending_commit_ = 0;
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, &anchor_token, 1, rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        push_history_token(anchor_token);
        if (kDfProf) {
            std::fprintf(stderr, "[df_prof] pos=%d throttle_m1=1 gate=%d ema=%.3f H=%.2f m1_ms=%.2f rnd_ms=%.2f rem=%d cb2=%.2fms\n",
                         pre_pos, gate_skip_m1 ? 1 : 0, df_ema_acc_, bonus_H, df_m1_ms_, df_round_ms_, df_throttle_skip_, cb2_gpu_ms);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (stats) {
            stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stats->tokens_processed = 1;
            stats->mtp_accepted = 0;
            stats->mtp_drafted = 0;
            stats->pld_hits = 0;
        }
        return;
    }

    // Engage Free M in {4, 8} Optimal BTV-Sequoia + 0-ms bigram_dot Tree (also when spec_cap < B so
    // narrow draft depth never overruns max_tokens and wipes the prefix cache!).
    const bool use_m8_tree = (!used_pld) && (B == 8) && (df_ema_acc_ < 0.72f || spec_cap < B);

    @autoreleasepool {
        const int saved_rec_slot = rec_slot_;
        const bool saved_rec_wy[2] = { rec_slot_used_wy_[0], rec_slot_used_wy_[1] };
        const int saved_pending_replay_m = pending_replay_m_;
        const int saved_df_pending_commit = df_pending_commit_;
        const int saved_df_kv_len = df_kv_len_;
        const int saved_df_ring_max = df_ring_max_written_;
        std::vector<int> saved_quest_pages;
        if (sparse_kv_budget_ > 0) {
            saved_quest_pages.resize(static_cast<size_t>(num_layers_));
            for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
        }
        auto restore_verify_state = [&]() {
            rec_slot_ = saved_rec_slot;
            rec_slot_used_wy_[0] = saved_rec_wy[0];
            rec_slot_used_wy_[1] = saved_rec_wy[1];
            pending_replay_m_ = saved_pending_replay_m;
            if (!saved_quest_pages.empty()) {
                for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
            }
            if (!cow_ops.empty()) {
                kv_pool_.rollback_cow_ops(active_kv_pages_, cow_ops);
            }
            kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
            sync_page_table_gpu();
        };
        auto restore_all_state = [&]() {
            restore_verify_state();
            df_pending_commit_ = saved_df_pending_commit;
            df_kv_len_ = saved_df_kv_len;
            df_ring_max_written_ = saved_df_ring_max;
        };

        // Drafter calibration: unsharpened 1.00x effective temp + uncut Top-32 on BTV tree rounds
        // (keeps 0.85x sharpening on single-chain 1-CB linear Leviathan streaks).
        const float sel_rp = sampler ? sampler->config().repeat_penalty : 1.0f;
        const float sel_pp = sampler ? sampler->config().presence_penalty : 0.0f;
        const bool sampled_sel = !(is_greedy || sampler->config().temperature <= 0.0f);
        const bool kant_sel = use_m8_tree && sampled_sel;
        const float df_temp = sampled_sel ? (kant_sel ? (sampler->config().temperature / 0.85f) : sampler->config().temperature) : 0.0f;
        const int   df_topk = sampled_sel ? (kant_sel ? 0 : sampler->config().top_k) : 0;
        const float df_topp = sampled_sel ? (kant_sel ? 1.0f : sampler->config().top_p) : 1.0f;

        if (used_pld) {
            // Single-CB Suffix Verify: [anchor_token, draft[0..verify_K-1]] (lossless for all T >= 0).
            const int verify_B = verify_K + 1;
            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            for (int d = 0; d < verify_K; ++d) tid_ptr[d + 1] = draft[d];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, verify_B, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (df_pending_commit_ > 0) {
                encode_dflash_context_commit(enc, 0, df_pending_commit_, df_pending_pos_);
                df_kv_len_ = df_pending_pos_ + df_pending_commit_;
                df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
                df_pending_commit_ = 0;
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_cow_page_copies(enc, cow_ops);
            encode_chunk(enc, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, v_rp);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash-PLD verify CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        } else if (use_m8_tree) {
            // Free M=8 Optimal BTV-Sequoia + 0-ms bigram_dot Tree (0 ms extra DFlash, 0 ms extra verify tile)
            // CB #1 runs 5L DFlash; CPU speculatively pre-encodes dynamic-buf_tree_params_/buf_gdn_tree_wy_params_
            // CB #2 WHILE CB #1 runs on GPU so CB #2 commits in ~0.02 ms!
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            if (use_cpu_embed_) {
                float* df_h = reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]);
                cpu_embed_.gather_f32(&anchor_token, 1, df_h);
                const size_t row_f = static_cast<size_t>(hidden_size_);
                for (int i = 1; i < B; ++i) {
                    std::memcpy(df_h + static_cast<size_t>(i) * row_f, df_mask_embed_.data(), row_f * sizeof(float));
                }
            }

            // Skip 1-core GPU dflash_candidate_select inside CB #1 on use_m8_tree rounds:
            // CPU NEON computes exact bigram_dot selection + BTV-Sequoia tree in ~8-15 us right after CB #1!
            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_dflash_draft_step(enc1, pre_pos);
            [enc1 endEncoding];
            [cb1 commit];

            // Speculative CB #2 pre-encoding on CPU while GPU executes CB #1 (enabled for BOTH dense AND
            // --sparse-kv Quest by cleanly restoring saved_quest_pages + rec_slot_used_wy_ on rollback!).
            const int capped_B = std::min(B, spec_cap);
            const float m_ratio = t8_tot / std::max(t4_tot, 1.0f);
            const bool allow_pre_cb2 = (buf_tree_params_ != nil) && (buf_dag_masks_ != nil);
            const bool dual_pre_cb2 = allow_pre_cb2 && (capped_B == B) && (m_ratio >= 1.05f && m_ratio <= 1.80f);
            const bool pre_uses_wy = (lin_head_k_dim_ <= 128 && lin_head_v_dim_ == 128 &&
                                      buf_rec_wy_k_[0] != nil && buf_gdn_tree_wy_params_ != nil &&
                                      pso_gdn_tree_wy_verify_m8_ != nil && pso_gdn_tree_wy_commit_ != nil);
            const uint32_t pre_pad0 = (last_m8_pad0_ <= 1u) ? 1u : 2u;
            int pre_M = (capped_B < B)
                ? capped_B
                : ((last_m8_chosen_ >= 2 && last_m8_chosen_ <= B)
                      ? last_m8_chosen_
                      : (((m_ratio >= 1.25f && df_ema_acc_ < 0.55f) ||
                          (m_ratio >= 1.22f && df_ema_acc_ < 0.42f)) ? 4 : B));

            auto restore_pre_meta = [&]() {
                rec_slot_ = saved_rec_slot;
                rec_slot_used_wy_[0] = saved_rec_wy[0];
                rec_slot_used_wy_[1] = saved_rec_wy[1];
                pending_replay_m_ = saved_pending_replay_m;
                if (!saved_quest_pages.empty()) {
                    for (int i = 0; i < num_layers_; ++i) {
                        states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
                    }
                }
            };
            auto encode_pre_candidate = [&](int cand_M, int& out_rec_slot, int& out_pend_m,
                                            bool out_rec_wy[2],
                                            std::vector<int>& out_qpages) -> id<MTLCommandBuffer> {
                restore_pre_meta();
                id<MTLCommandBuffer> cb_c = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb_c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                cur_tree_ = TreeParams{};
                cur_tree_.is_tree = 1u;
                cur_tree_.n_nodes = static_cast<uint32_t>(cand_M);
                cur_tree_.mask_base_pos = static_cast<uint32_t>(pre_pos);
                cur_tree_.pad0 = pre_pad0; // binds s1 (4 KiB) when <=1 GDN fork slot, else s2 (8 KiB) (unused under Tree-WY)
                encode_chunk(enc2, cand_M, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/true,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/cand_M, v_rp);
                cur_tree_ = TreeParams{};
                [enc2 endEncoding];
                out_rec_slot = rec_slot_;
                out_pend_m = pending_replay_m_;
                out_rec_wy[0] = rec_slot_used_wy_[0];
                out_rec_wy[1] = rec_slot_used_wy_[1];
                if (!saved_quest_pages.empty()) {
                    out_qpages.resize(static_cast<size_t>(num_layers_));
                    for (int i = 0; i < num_layers_; ++i) out_qpages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
                }
                return cb_c;
            };

            id<MTLCommandBuffer> cb2_pre_a = nil, cb2_pre_b = nil;
            int pre_a_M = 0, pre_b_M = 0;
            int pre_a_rec = saved_rec_slot, pre_a_pend = saved_pending_replay_m;
            int pre_b_rec = saved_rec_slot, pre_b_pend = saved_pending_replay_m;
            bool pre_a_wy[2] = { saved_rec_wy[0], saved_rec_wy[1] };
            bool pre_b_wy[2] = { saved_rec_wy[0], saved_rec_wy[1] };
            std::vector<int> pre_a_qp, pre_b_qp;
            if (dual_pre_cb2) {
                if (last_m8_chosen_ >= 2 && last_m8_chosen_ < B) {
                    pre_a_M = last_m8_chosen_;
                    if (last_m8_chosen_ <= 3) {
                        pre_b_M = (last_m8_chosen_ == 2) ? 3 : 4;
                    } else if (last_m8_chosen_ == 4 && df_ema_acc_ < 0.35f) {
                        pre_b_M = 2;
                    } else {
                        pre_b_M = B;
                    }
                } else {
                    pre_a_M = 4;
                    pre_b_M = B;
                }
                cb2_pre_a = encode_pre_candidate(pre_a_M, pre_a_rec, pre_a_pend, pre_a_wy, pre_a_qp);
                cb2_pre_b = encode_pre_candidate(pre_b_M, pre_b_rec, pre_b_pend, pre_b_wy, pre_b_qp);
            } else if (allow_pre_cb2) {
                pre_a_M = pre_M;
                cb2_pre_a = encode_pre_candidate(pre_M, pre_a_rec, pre_a_pend, pre_a_wy, pre_a_qp);
            }

            [cb1 waitUntilCompleted];
            if (cb1.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree CB1 error: ") +
                                         [[cb1.error localizedDescription] UTF8String]);
            }
            cb1_gpu_ms = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;
            if (cb1_gpu_ms > 0.1) {
                const float c1 = static_cast<float>(cb1_gpu_ms);
                ema_df_cb1_ms_ = (ema_df_cb1_ms_ > 0.1f) ? (0.80f * ema_df_cb1_ms_ + 0.20f * c1) : c1;
            }

            // CPU (<20 us): Build Top-32 per-node DraftDists + SubmodularTreeDP::build_dflash_btv_tree!
            const auto ts0 = std::chrono::steady_clock::now();
            const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
            const uint16_t* sel_h_f16   = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
            const uint8_t* pred_cb_b    = reinterpret_cast<const uint8_t*>(dflash_->pred_codebook().host_ptr);
            const uint8_t* succ_cb_b    = reinterpret_cast<const uint8_t*>(dflash_->succ_codebook().host_ptr);
            const uint32_t df_K         = df_sel_top_k_;
            const uint32_t df_R         = static_cast<uint32_t>(dcfg.selector_rank);
            const uint32_t df_V         = static_cast<uint32_t>(vocab_size_);

            const uint8_t* seen_ptr = seen_tok_mask_.empty() ? nullptr : seen_tok_mask_.data();
            const size_t seen_len   = seen_tok_mask_.size();
            const bool apply_pen = (sel_rp != 1.0f || sel_pp != 0.0f) && seen_ptr != nullptr;
            const float rel_raw = std::clamp(df_ema_d0_hit_ / std::max(df_ema_d0_pred_, 0.15f), 0.30f, 1.0f);
            const float rel_norm = (sampled_sel && df_ema_acc_ >= 0.28f)
                ? 1.0f
                : std::clamp(rel_raw / 0.85f, 0.35f, 1.0f);
            const float gamma_cal = rel_norm * rel_norm;
            const float base_plan_t = sampled_sel ? std::max(sampler->config().temperature, 0.1f) : 0.70f;
            const float cal_temp = std::clamp(base_plan_t / std::max(gamma_cal, 0.28f), base_plan_t, 2.50f);

            auto build_row_dist = [&](int row_d, int parent_tok, float temp_use, DraftDist& out_q) -> bool {
                out_q = DraftDist{};
                if (row_d < 0 || row_d >= K) return false;
                LogitCand scored[32];
                const uint32_t nv = dflash_score_bigram_row(
                    parent_tok, row_d, df_K, df_R, df_V,
                    topk_cands, sel_h_f16, pred_cb_b, succ_cb_b, scored);
                if (nv == 0u) return false;
                if (apply_pen) {
                    for (uint32_t j = 0u; j < nv; ++j) {
                        const uint32_t cid = scored[j].id;
                        const bool is_s = (cid < seen_len && seen_ptr[cid] != 0u) ||
                                          (anchor_token >= 0 && cid == static_cast<uint32_t>(anchor_token)) ||
                                          (parent_tok >= 0 && cid == static_cast<uint32_t>(parent_tok));
                        if (is_s) {
                            float v = scored[j].val;
                            if (sel_pp != 0.0f) v -= sel_pp;
                            if (sel_rp != 1.0f) v = (v > 0.0f) ? (v / sel_rp) : (v * sel_rp);
                            scored[j].val = v;
                        }
                    }
                    std::sort(scored, scored + nv, [](const LogitCand& a, const LogitCand& b) {
                        if (a.val != b.val) return a.val > b.val;
                        return a.id < b.id;
                    });
                }
                float ps[32]{};
                int ids[32]{};
                dflash_softmax_topW(scored, nv, temp_use, ps, ids, static_cast<int>(nv));
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < nv; ++j) {
                    if (ids[j] >= 0 && std::isfinite(ps[j]) && ps[j] > 0.0f) {
                        out_q.cands[cnt++] = LogitCand{ps[j], static_cast<uint32_t>(ids[j])};
                    }
                }
                if (cnt == 0u) return false;
                out_q.count = cnt;
                out_q.q_top1 = out_q.cands[0].val;
                out_q.sampled_id = out_q.cands[0].id;
                out_q.sampled_q = out_q.cands[0].val;
                out_q.alt_count = 0u;
                for (uint32_t j = 1u; j < cnt && out_q.alt_count < 3u; ++j) {
                    out_q.alt_id[out_q.alt_count++] = out_q.cands[j].id;
                }
                return true;
            };

            if (sampled_sel) {
                dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                        df_temp, sampler->next_seed(),
                                        draft, df_dists,
                                        df_topk, df_topp,
                                        sel_rp, sel_pp, seen_ptr, seen_len,
                                        0u, nullptr, static_cast<int>(df_K));
                active_df_dists = df_dists;
                use_sampled_q = true;
                if (df_dists[0].count > 0u) {
                    m8_raw_d0_pred = df_dists[0].cands[0].val;
                    m8_d0_mode1_id = static_cast<int>(df_dists[0].cands[0].id);
                }
            } else {
                use_sampled_q = false;
                int cur_pred = anchor_token;
                for (int d = 0; d < K; ++d) {
                    if (d == 0) {
                        DraftDist ref_q{};
                        if (build_row_dist(0, cur_pred, 0.70f, ref_q)) {
                            m8_raw_d0_pred = ref_q.q_top1;
                            m8_d0_mode1_id = static_cast<int>(ref_q.cands[0].id);
                        }
                    }
                    if (build_row_dist(d, cur_pred, cal_temp, df_dists[d])) {
                        draft[d] = static_cast<int>(df_dists[d].cands[0].id);
                        cur_pred = draft[d];
                    } else {
                        draft[d] = 0;
                    }
                }
            }

            const float child_dist_t = sampled_sel ? std::max(sampler->config().temperature, 1e-3f) : cal_temp;
            auto bigram_dist_fn = [&](int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool {
                return build_row_dist(child_depth_idx, parent_tok, child_dist_t, out_q);
            };

            const uint32_t dp_m_max = static_cast<uint32_t>(capped_B);
            const bool is_m1_recovery_probe = (m1_gate_.consec_skips() > 0);
            const uint32_t dp_m_min = std::min<uint32_t>(is_m1_recovery_probe ? 4u : 2u, dp_m_max);
            float T_ms_m8[17]{};
            T_ms_m8[0] = 1.0f;
            T_ms_m8[1] = std::max(t1_ms, 1.0f);
            for (uint32_t m = 2u; m <= dp_m_max && m <= 16u; ++m) {
                const float gm = (m <= 4u) ? gdn4_ms : gdn8_ms;
                const float tm = static_cast<float>(estimate_verify_ms(static_cast<int>(m), /*is_wide=*/(m > 8u))) + gm + df1_ms;
                T_ms_m8[m] = std::max(T_ms_m8[m - 1u], tm);
            }

            int extra_det_toks[2]{};
            int num_extra_det = 0;
            if (pld_enabled_ && dflash_sr.n_branches >= 1 && dflash_sr.b[0].match_len >= 4 &&
                dflash_sr.b[0].cont_len >= 1 && dflash_sr.b[0].cont[0] >= 0) {
                extra_det_toks[num_extra_det++] = dflash_sr.b[0].cont[0];
            }

            SubmodularTreeDP dp_m8;
            const BtvTreeResult btr = dp_m8.build_dflash_btv_tree(
                m8_dag, anchor_token, static_cast<uint32_t>(pre_pos), K,
                T_ms_m8, sampled_sel, sampler,
                df_dists, m8_btv_dists, 16,
                bigram_dist_fn,
                dp_m_max, dp_m_min,
                num_extra_det > 0 ? extra_det_toks : nullptr, num_extra_det,
                pld_enabled_ ? &suffix_cache_ : nullptr,
                pld_enabled_ ? &token_history_ : nullptr,
                last_suffix_src_pos_, last_suffix_from_sess_,
                sampled_sel ? BtvTreeMode::AUTO : BtvTreeMode::GREEDY_PQ,
                sampled_sel ? &temp_cal_ : nullptr,
                m1_gate_.accept_mean()
            );
            m8_btv_num_dists = btr.num_dists;
            if (m8_dag.n_nodes < 2u && capped_B >= 2) {
                m8_dag.add_node(draft[0] >= 0 ? draft[0] : 0, 0, false, -1, 0u, 1.0f, DRAFT_NODE_DET, 0u);
            }
            reorder_dag_spine_first(m8_dag);
            sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();

            const int M8 = static_cast<int>(m8_dag.n_nodes);
            int parents_m8[16];
            bool is_linear_m8 = true;
            for (int i = 0; i < M8; ++i) {
                parents_m8[i] = static_cast<int>(m8_dag.parent[i]);
                if (parents_m8[i] != i - 1) is_linear_m8 = false;
            }
            TreeParams final_tp = make_tree_params(parents_m8, M8, static_cast<uint32_t>(pre_pos));
            last_m8_chosen_ = M8;
            last_m8_pad0_ = final_tp.pad0;

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int i = 0; i < M8; ++i) tid_ptr[i] = m8_dag.token_id[i];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, M8, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            id<MTLCommandBuffer> cb2 = nil;
            const bool hit_a = (cb2_pre_a != nil) && (M8 == pre_a_M) && (pre_uses_wy || final_tp.pad0 <= pre_pad0);
            const bool hit_b = (!hit_a) && (cb2_pre_b != nil) && (M8 == pre_b_M) && (pre_uses_wy || final_tp.pad0 <= pre_pad0);
            if (hit_a || hit_b) {
                std::memcpy([(id<MTLBuffer>)buf_tree_params_ contents], &final_tp, sizeof(final_tp));
                if (buf_gdn_tree_wy_params_ != nil) {
                    GdnTreeWyParams wyp{};
                    wyp.M         = static_cast<uint32_t>(M8);
                    wyp.Hk        = static_cast<uint32_t>(lin_num_k_heads_);
                    wyp.Hv        = static_cast<uint32_t>(lin_num_v_heads_);
                    wyp.Dk        = static_cast<uint32_t>(lin_head_k_dim_);
                    wyp.Dv        = static_cast<uint32_t>(lin_head_v_dim_);
                    wyp.v_stride  = static_cast<uint32_t>(lin_conv_dim_);
                    wyp.v_offset  = static_cast<uint32_t>(2 * lin_num_k_heads_ * lin_head_k_dim_);
                    wyp.slot_base = 0u;
                    wyp.out_base  = 0u;
                    for (int t = 0; t < M8 && t < 8; ++t) {
                        wyp.parent[t] = parents_m8[t];
                        wyp.mask[t]   = 0u;
                    }
                    std::memcpy([(id<MTLBuffer>)buf_gdn_tree_wy_params_ contents], &wyp, sizeof(wyp));
                }
                uint32_t mn_qp = 0u, mx_kv = 0u;
                fill_dag_masks_from_tree(
                    final_tp, reinterpret_cast<uint32_t*>([(id<MTLBuffer>)buf_dag_masks_ contents]), mn_qp, mx_kv);
                cb2 = hit_a ? cb2_pre_a : cb2_pre_b;
                rec_slot_ = hit_a ? pre_a_rec : pre_b_rec;
                pending_replay_m_ = hit_a ? pre_a_pend : pre_b_pend;
                rec_slot_used_wy_[0] = hit_a ? pre_a_wy[0] : pre_b_wy[0];
                rec_slot_used_wy_[1] = hit_a ? pre_a_wy[1] : pre_b_wy[1];
                const auto& win_qp = hit_a ? pre_a_qp : pre_b_qp;
                if (!win_qp.empty()) {
                    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = win_qp[static_cast<size_t>(i)];
                }
            } else {
                restore_pre_meta();
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                cur_tree_ = is_linear_m8 ? TreeParams{} : final_tp;
                encode_chunk(enc2, M8, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/M8, v_rp);
                cur_tree_ = TreeParams{};
                [enc2 endEncoding];
            }
            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (cb2.error) {
                restore_verify_state();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree CB2 error: ") +
                                         [[cb2.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
            if (cb2_gpu_ms > 0.5) {
                const int eff_ctx_ema = (sparse_kv_budget_ > 0 && pre_pos > sparse_kv_budget_) ? sparse_kv_budget_ : pre_pos;
                const double ctx_k_ema = static_cast<double>(eff_ctx_ema) * 1e-3;
                const double kv_bs = (kv_bits_ == 16) ? 1.75 : ((kv_bits_ == 4) ? 0.62 : 1.0);
                const double fa_gs = (static_cast<double>(num_layers_ / std::max(1, full_attn_interval_)) / 16.0) *
                                     (static_cast<double>(num_kv_heads_) * static_cast<double>(head_dim_) / (4.0 * 256.0));
                const bool reg4d_on   = (head_dim_ == 256 && pso_unified_attn_p1_reg4d_[0] != nil);
                const bool attn_2d_on = (pso_unified_attn_p1_2d_ != nil);
                const int gqa_ema     = num_heads_ / std::max(1, num_kv_heads_);
                const bool bq48_on    = (head_dim_ == 256 && M8 * gqa_ema > 24 && pso_unified_attn_p1_2d_bq48_ != nil);
                const double kv_bs_eff = reg4d_on
                    ? ((kv_bits_ == 16) ? 1.50 : ((kv_bits_ == 4) ? 0.96 : 1.0))
                    : kv_bs;
                const double m8_slope = reg4d_on
                    ? ((M8 == 2) ? 0.105 : ((M8 <= 4) ? 0.146 : ((M8 == 5) ? 0.184 : 0.275)))
                    : (bq48_on ? 0.310 : (attn_2d_on ? 0.334 : 0.365));
                const double attn_slope = (reg4d_on
                    ? m8_slope
                    : ((M8 <= 4) ? (attn_2d_on ? 0.175 : 0.193) : m8_slope)) * fa_gs * kv_bs_eff * bw_scale;
                const double gdn_sub = (M8 <= 4) ? static_cast<double>(gdn4_ms) : static_cast<double>(gdn8_ms);
                const double p_b2 = is_apple7_ ? 55.3 : 34.4;
                const double p_b3 = is_apple7_ ? 61.9 : 38.0;
                const double p_b4 = is_apple7_ ? 61.9 : 39.9;
                const double p_b8 = is_apple7_ ? 63.4 : 41.9;
                const double prior_m_base = (M8 == 2) ? p_b2 : ((M8 == 3) ? p_b3 : ((M8 <= 4) ? p_b4 : p_b8));
                const double canon_base   = (M8 <= 4) ? p_b4 : p_b8;
                const double prior_b      = prior_m_base * static_cast<double>(mem_scale);
                const double obs_raw      = std::clamp(cb2_gpu_ms - attn_slope * ctx_k_ema - gdn_sub, 0.4 * prior_b, 2.5 * prior_b);
                const double obs_base     = obs_raw * (canon_base / prior_m_base);
                const int bslot = (M8 <= 4) ? 0 : 1;
                ema_df_base_ms_[bslot] = (ema_df_base_ms_[bslot] > 0.1f)
                    ? (0.80f * ema_df_base_ms_[bslot] + 0.20f * static_cast<float>(obs_base))
                    : static_cast<float>(obs_base);
            }
            ran_m8_tree = true;
            verify_K = std::max(1, M8 - 1);
            m8_spine_len = 0;
            for (int i = 1; i < M8; ++i) {
                if (m8_dag.branch_id[i] == 0u) ++m8_spine_len;
            }
            if (m8_spine_len <= 0) m8_spine_len = verify_K;
        } else if (df_use_1cb_) {
            // True 1-CB GPU DFlash (ZERO CPU round-trip between draft, select, and target verify)
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            use_sampled_q = sampled_sel;

            DFlashGpuSelectArgs sargs{};
            sargs.topk_cands_buf      = buf_df_topk_out_;
            sargs.sel_h_f16_buf       = buf_df_sel_h_;
            sargs.out_token_ids_buf   = buf_token_ids_;
            sargs.out_draft_dists_buf = sampled_sel ? buf_draft_dists_ : nil;
            sargs.seen_mask_buf       = ((sel_rp != 1.0f || sel_pp != 0.0f) && buf_seen_tok_mask_ != nil) ? buf_seen_tok_mask_ : nil;
            sargs.seen_mask_len       = sargs.seen_mask_buf ? static_cast<uint32_t>(vocab_size_) : 0u;
            sargs.anchor_token        = anchor_token;
            sargs.sampled             = sampled_sel;
            sargs.write_anchor_at_0   = true;
            sargs.temperature         = df_temp;
            sargs.seed                = sampled_sel ? sampler->next_seed() : 0ull;
            sargs.top_k               = df_topk;
            sargs.top_p               = df_topp;
            sargs.repeat_penalty      = sel_rp;
            sargs.presence_penalty    = sel_pp;
            sargs.cand_k              = df_sel_top_k_;

            const int verify_B = verify_B_cap;
            verify_K = std::max(1, verify_B - 1);
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_cow_page_copies(enc, cow_ops);
            encode_dflash_draft_step(enc, pre_pos);
            dflash_->encode_candidate_select(enc, pso_df_cand_select_, sargs);
            encode_chunk(enc, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                         /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, v_rp);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal 1-CB DFlash draft+verify CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb1_gpu_ms = 0.0;
            cb2_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;

            const int* tid_ptr = reinterpret_cast<const int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            for (int d = 0; d < verify_K; ++d) draft[d] = tid_ptr[d + 1];
            if (sampled_sel) {
                active_df_dists = reinterpret_cast<const DraftDist*>([(id<MTLBuffer>)buf_draft_dists_ contents]);
            }
        } else {
            // Fallback 2-CB + CPU NEON CandidateSelector path (when CPU embedding path is active)
            const int verify_B = verify_B_cap;
            verify_K = std::max(1, verify_B - 1);
            int* df_ids = reinterpret_cast<int*>([(id<MTLBuffer>)buf_df_ids_ contents]);
            df_ids[0] = anchor_token;
            for (int i = 1; i < B; ++i) df_ids[i] = dcfg.mask_token_id;
            if (use_cpu_embed_) {
                float* df_h = reinterpret_cast<float*>([(id<MTLBuffer>)buf_df_h_ contents]);
                cpu_embed_.gather_f32(&anchor_token, 1, df_h);
                const size_t row_f = static_cast<size_t>(hidden_size_);
                for (int i = 1; i < B; ++i) {
                    std::memcpy(df_h + static_cast<size_t>(i) * row_f, df_mask_embed_.data(), row_f * sizeof(float));
                }
            }

            id<MTLCommandBuffer> cb1 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_dflash_draft_step(enc1, pre_pos);
            [enc1 endEncoding];
            [cb1 commit];

            const bool allow_pre_cb2 = true;
            id<MTLCommandBuffer> cb2 = nil;
            if (allow_pre_cb2) {
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                encode_chunk(enc2, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, v_rp);
                [enc2 endEncoding];
            }

            [cb1 waitUntilCompleted];
            if (cb1.error) {
                restore_all_state();
                throw std::runtime_error(std::string("Metal DFlash draft CB error: ") +
                                         [[cb1.error localizedDescription] UTF8String]);
            }
            cb1_gpu_ms = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;

            const auto ts0 = std::chrono::steady_clock::now();
            const LogitCand* topk_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_df_topk_out_ contents]);
            const uint16_t* sel_h_f16   = reinterpret_cast<const uint16_t*>([(id<MTLBuffer>)buf_df_sel_h_ contents]);
            const uint8_t* seen_ptr = seen_tok_mask_.empty() ? nullptr : seen_tok_mask_.data();
            const size_t seen_len   = seen_tok_mask_.size();
            if (!sampled_sel) {
                dflash_->select_greedy(anchor_token, topk_cands, sel_h_f16, draft,
                                       sel_rp, sel_pp, seen_ptr, seen_len,
                                       0u, nullptr, static_cast<int>(df_sel_top_k_));
                use_sampled_q = false;
            } else {
                dflash_->select_sampled(anchor_token, topk_cands, sel_h_f16,
                                        df_temp, sampler->next_seed(),
                                        draft, df_dists,
                                        df_topk, df_topp,
                                        sel_rp, sel_pp, seen_ptr, seen_len,
                                        0u, nullptr, static_cast<int>(df_sel_top_k_));
                use_sampled_q = true;
            }
            sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count();

            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            for (int d = 0; d < verify_K; ++d) tid_ptr[d + 1] = draft[d];
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, verify_B, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }

            if (!allow_pre_cb2) {
                cb2 = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_cow_page_copies(enc2, cow_ops);
                encode_chunk(enc2, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                             /*df_cap_src_row=*/0, /*df_cap_n_rows=*/verify_B, v_rp);
                [enc2 endEncoding];
            }

            [cb2 commit];
            [cb2 waitUntilCompleted];
            if (cb2.error) {
                restore_verify_state();
                throw std::runtime_error(std::string("Metal DFlash verify CB error: ") +
                                         [[cb2.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
            cb2_gpu_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;
        }
    }

    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    // Exact Verification (Greedy = 100% token-for-token exact AR; Sampled = exact BTV / Block-Verify / Philox-Clock!)
    int accepted = 0;
    int bonus_tok = 0;
    bool hit_eos_stop = false;
    uint32_t win_path[MAX_VERIFY] = {};
    int committed_toks[MAX_VERIFY] = {};
    bool path_noncontig = false;

    if (ran_m8_tree) {
        WideDagVerifyResult vr{};
        if (is_greedy) {
            const uint32_t* u_preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
            int32_t i_preds[MAX_VERIFY];
            for (uint32_t i = 0; i < m8_dag.n_nodes; ++i) i_preds[i] = static_cast<int32_t>(u_preds[i]);
            vr = verify_wide_dag_greedy_argmax(m8_dag, i_preds);
        } else {
            const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
            const float* all_logits    = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_mtp_logits_ contents]);
            const LogitCand* all_cands = (v_margin > 0.0f) ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]) : nullptr;
            const uint32_t* cand_cnts  = (v_margin > 0.0f) ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]) : nullptr;
            vr = verify_wide_dag_btv(
                m8_dag, *sampler, all_logits, vocab_size_, all_cands, cand_cnts, MAX_VERIFY_CANDS,
                (use_sampled_q && m8_btv_num_dists > 0) ? m8_btv_dists : nullptr,
                use_sampled_q ? m8_btv_num_dists : 0,
                /*observe_tokens=*/has_pen, /*use_gumbel_clock=*/!has_pen,
                &info_.eos_token_ids);
        }
        // Clamp cleanly on mid-path EOS & extract exact winning path
        win_path[0] = 0u;
        committed_toks[0] = anchor_token;
        for (size_t i = 0; i < vr.emitted_tokens.size(); ++i) {
            const int tok = vr.emitted_tokens[i];
            out_tokens.push_back(tok);
            if (i + 1 < vr.accepted_nodes.size() && !is_eos_token(tok)) {
                ++accepted;
                win_path[accepted] = static_cast<uint32_t>(vr.accepted_nodes[i + 1]);
                committed_toks[accepted] = m8_dag.token_id[win_path[accepted]];
            } else {
                bonus_tok = tok;
                if (is_eos_token(tok)) hit_eos_stop = true;
                break;
            }
        }
        for (int j = 0; j <= accepted; ++j) {
            if (win_path[j] != static_cast<uint32_t>(j)) { path_noncontig = true; break; }
        }
    } else if (is_greedy) {
        const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
        for (int d = 0; d < verify_K; ++d) {
            if (static_cast<int>(preds[d]) == draft[d]) {
                if (is_eos_token(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    hit_eos_stop = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                ++accepted;
            } else {
                break;
            }
        }
        if (!hit_eos_stop) {
            bonus_tok = static_cast<int>(preds[accepted]);
            out_tokens.push_back(bonus_tok);
        }
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    } else if (use_sampled_q) {
        // Exact Sun et al. (2024) Algorithm 2 Linear Block Verification (100% lossless, multi-EOS & penalty exact!)
        const float* all_logits    = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_mtp_logits_ contents]);
        const LogitCand* all_cands = (v_margin > 0.0f) ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]) : nullptr;
        const uint32_t* cand_cnts  = (v_margin > 0.0f) ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]) : nullptr;
        const float* lg_rows[MAX_VERIFY + 1]{};
        const LogitCand* gc_rows[MAX_VERIFY + 1]{};
        for (int d = 0; d <= verify_K; ++d) {
            lg_rows[d] = all_logits + static_cast<size_t>(d) * vocab_size_;
            gc_rows[d] = all_cands ? (all_cands + static_cast<size_t>(d) * MAX_VERIFY_CANDS) : nullptr;
        }
        int eos_for_call = info_.eos_token_ids.empty() ? -1 : info_.eos_token_ids[0];
        for (int d = 0; d < verify_K; ++d) {
            if (is_eos_token(draft[d])) { eos_for_call = draft[d]; break; }
        }
        const LinearBlockVerifyResult lbr = sampler->verify_linear_block(
            verify_K, draft, active_df_dists, lg_rows, vocab_size_,
            all_cands ? gc_rows : nullptr,
            cand_cnts,
            all_cands ? MAX_VERIFY_CANDS : 0u,
            /*observe_tokens=*/true, eos_for_call);
        accepted = lbr.accepted_count;
        bonus_tok = lbr.bonus_token;
        hit_eos_stop = lbr.stopped_at_eos || is_eos_token(bonus_tok);
        for (int d = 0; d < accepted; ++d) out_tokens.push_back(draft[d]);
        out_tokens.push_back(bonus_tok);
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    } else {
        const float* all_logits    = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_mtp_logits_ contents]);
        const LogitCand* all_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]);
        const uint32_t* cand_cnts  = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]);
        const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
        const bool use_clock_det = (!use_sampled_q && !has_pen);
        bool stopped = false;
        for (int d = 0; d < verify_K; ++d) {
            const float* row_lg        = all_logits + static_cast<size_t>(d) * vocab_size_;
            const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(d) * MAX_VERIFY_CANDS) : nullptr;
            bool ok = false;
            int tok = 0;
            if (use_clock_det) {
                tok = sampler->sample_gumbel_clock(
                    row_cands, cand_cnts[d], MAX_VERIFY_CANDS, row_lg, vocab_size_,
                    static_cast<uint64_t>(pre_pos + d));
                ok = (tok == draft[d]);
            } else {
                const DraftDist* dd = use_sampled_q ? &active_df_dists[d] : nullptr;
                tok = sampler->sample_or_accept_draft_dist(
                    row_cands, cand_cnts[d], MAX_VERIFY_CANDS, row_lg, vocab_size_, draft[d], dd, ok);
            }
            if (ok) {
                if (is_eos_token(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    stopped = true;
                    hit_eos_stop = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                sampler->observe(draft[d]);
                ++accepted;
            } else {
                bonus_tok = tok;
                out_tokens.push_back(bonus_tok);
                stopped = true;
                break;
            }
        }
        if (!stopped) {
            const float* last_lg        = all_logits + static_cast<size_t>(verify_K) * vocab_size_;
            const LogitCand* last_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(verify_K) * MAX_VERIFY_CANDS) : nullptr;
            bonus_tok = use_clock_det
                ? sampler->sample_gumbel_clock(
                      last_cands, cand_cnts[verify_K], MAX_VERIFY_CANDS, last_lg, vocab_size_,
                      static_cast<uint64_t>(pre_pos + verify_K))
                : sampler->sample_from_cands(last_cands, cand_cnts[verify_K], MAX_VERIFY_CANDS, last_lg, vocab_size_);
            out_tokens.push_back(bonus_tok);
        }
        committed_toks[0] = anchor_token;
        for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
        for (int j = 0; j <= accepted; ++j) win_path[j] = static_cast<uint32_t>(j);
    }

    // Advance or invalidate multi-round wide suffix/schema stream
    if (from_suffix_stream && accepted == verify_K && !hit_eos_stop && !is_eos_token(bonus_tok) &&
        (df_suffix_pos_ + verify_K) < df_suffix_len_ &&
        bonus_tok == df_suffix_buf_[df_suffix_pos_ + verify_K]) {
        df_suffix_pos_ += verify_K + 1;
        df_suffix_expect_anchor_ = bonus_tok;
    } else {
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
    }

    // Update DFlash acceptance EMA, BayesRiskM1Gate, OnlineTempCalibrator & cost-calibrated M=1 throttle
    if (!used_pld) {
        const float rnd_ms = static_cast<float>(cb1_gpu_ms + cb2_gpu_ms);
        if (rnd_ms > 0.1f) {
            df_round_ms_ = (df_round_ms_ > 0.0f) ? (0.75f * df_round_ms_ + 0.25f * rnd_ms) : rnd_ms;
        }
        // Normalize EMA acceptance rate by effective spine length (floored at 4): preserves 5..7-deep code
        // spine exit to 1-CB linear M=8 while preventing shallow depth-1 M=4 fanouts from scoring 1-tok
        // accepts as 1.00 and falsely inflating df_ema_acc_!
        const int eff_denom = ran_m8_tree ? std::max(4, m8_spine_len) : std::max(1, verify_K);
        const float acc_rate = std::min(1.0f, static_cast<float>(accepted) / static_cast<float>(eff_denom));
        df_ema_acc_ = 0.75f * df_ema_acc_ + 0.25f * acc_rate;
        if (accepted == 0) {
            ++df_zero_streak_;
        } else {
            df_zero_streak_ = 0;
        }
        if (ran_m8_tree && m8_raw_d0_pred >= 0.0f) {
            const int emitted_d0 = (accepted >= 1) ? committed_toks[1] : bonus_tok;
            const float d0_hit = (m8_d0_mode1_id >= 0 && emitted_d0 == m8_d0_mode1_id) ? 1.0f : 0.0f;
            df_ema_d0_hit_  = 0.80f * df_ema_d0_hit_  + 0.20f * d0_hit;
            df_ema_d0_pred_ = 0.80f * df_ema_d0_pred_ + 0.20f * m8_raw_d0_pred;
        }
        float bonus_H = -1.0f;
        if (!is_greedy) {
            const float* all_logits    = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_mtp_logits_ contents]);
            const LogitCand* all_cands = (v_margin > 0.0f) ? reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]) : nullptr;
            const uint32_t* cand_cnts  = (v_margin > 0.0f) ? reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]) : nullptr;
            const uint32_t b_row = win_path[accepted];
            bool b_row_extracted = false;
            if (use_sampled_q) {
                const int max_cal_d = std::min(accepted, std::min(verify_K, K) - 1);
                for (int d = 0; d <= max_cal_d; ++d) {
                    if (ran_m8_tree && d > 0 && committed_toks[d] != draft[d - 1]) break;
                    const DraftDist& q_raw = ran_m8_tree ? df_dists[d] : active_df_dists[d];
                    if (q_raw.count < 2u) continue;
                    const uint32_t r_idx = win_path[d];
                    const size_t pn = sampler->extract_target_distribution(
                        all_cands ? (all_cands + static_cast<size_t>(r_idx) * MAX_VERIFY_CANDS) : nullptr,
                        cand_cnts ? cand_cnts[r_idx] : 0u,
                        all_cands ? MAX_VERIFY_CANDS : 0u,
                        all_logits + static_cast<size_t>(r_idx) * vocab_size_,
                        vocab_size_, cal_p_ids_, cal_p_probs_);
                    if (pn > 0u) {
                        temp_cal_.update_depth(d, cal_p_ids_.data(), cal_p_probs_.data(), pn, q_raw);
                        if (r_idx == b_row) {
                            bonus_H = compute_dist_entropy(cal_p_probs_.data(), pn);
                            b_row_extracted = true;
                        }
                    }
                }
            }
            if (!b_row_extracted) {
                const size_t b_pn = sampler->extract_target_distribution(
                    all_cands ? (all_cands + static_cast<size_t>(b_row) * MAX_VERIFY_CANDS) : nullptr,
                    cand_cnts ? cand_cnts[b_row] : 0u,
                    all_cands ? MAX_VERIFY_CANDS : 0u,
                    all_logits + static_cast<size_t>(b_row) * vocab_size_,
                    vocab_size_, cal_p_ids_, cal_p_probs_);
                if (b_pn > 0u) bonus_H = compute_dist_entropy(cal_p_probs_.data(), b_pn);
            }
        }
        last_bonus_entropy_ = bonus_H;
        m1_gate_.observe(accepted, ran_m8_tree ? std::max(1, m8_spine_len) : std::max(1, verify_K), bonus_H);
        const int z_thresh = ran_m8_tree ? 6 : 4;
        if (accepted == 0 && df_zero_streak_ >= z_thresh && df_round_ms_ > 0.1f) {
            const float est_m1_ms = (df_m1_ms_ > 0.1f) ? df_m1_ms_ : (0.72f * df_round_ms_);
            const float cost_ratio = std::clamp(df_round_ms_ / est_m1_ms, 1.05f, 3.0f);
            const float expected_toks = 1.0f + static_cast<float>(verify_K) * df_ema_acc_;
            if (expected_toks < 0.94f * cost_ratio) {
                df_throttle_skip_ = 12;
            }
        }
    } else {
        wide_hazard_est_.observe(accepted, verify_K);
        if (accepted >= 2) {
            df_ema_acc_ = std::max(df_ema_acc_, 0.30f);
            df_zero_streak_ = 0;
        }
    }
    wide_last_acc_ = used_pld ? accepted : 0;
    if (wide_inpaint_cooldown_ > 0) --wide_inpaint_cooldown_;
    if (wide_miss_cooldown_ > 0) --wide_miss_cooldown_;
    if (used_pld) {
        if (last_suffix_src_pos_ >= 0) {
            last_suffix_src_pos_ += static_cast<int32_t>(accepted + 1);
            last_suffix_stale_steps_ = 0;
        }
    } else if (last_suffix_src_pos_ >= 0) {
        if (++last_suffix_stale_steps_ >= 4) {
            last_suffix_src_pos_ = -1;
            last_suffix_stale_steps_ = 0;
        }
    }

    const int win_len = accepted + 1;
    if (path_noncontig) {
        // Non-contiguous M=8 tree branch won: MUST run encode_kv_compact_path() BEFORE kv_pool_.commit_tokens()
        // so speculative source pages past `pre_pos + win_len` are NOT released prior to GPU compaction!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            if (dflash_loaded_) {
                const size_t row_bytes = dflash_->config().target_layer_ids.size() *
                                         static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (int j = 0; j < win_len; ++j) {
                    if (win_path[j] != static_cast<uint32_t>(j)) {
                        [blit copyFromBuffer:(id<MTLBuffer>)buf_df_capture_
                                sourceOffset:static_cast<size_t>(win_path[j]) * row_bytes
                                    toBuffer:(id<MTLBuffer>)buf_df_capture_
                           destinationOffset:static_cast<size_t>(j) * row_bytes
                                        size:row_bytes];
                    }
                }
                [blit endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_kv_compact_path(enc, pre_pos, win_path, win_len);
            encode_gdn_replay_compute(enc, win_len, win_path);
            if (dflash_loaded_) {
                encode_dflash_context_commit(enc, 0, win_len, pre_pos);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                kv_pool_.truncate_seq(active_kv_pages_, pre_pos);
                sync_page_table_gpu();
                throw std::runtime_error(std::string("Metal DFlash M=8 tree non-contig commit error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
        }
        if (dflash_loaded_) {
            df_kv_len_ = pre_pos + win_len;
            df_ring_max_written_ = std::max(df_ring_max_written_, df_kv_len_);
        }
        pending_sync_ = false;
        pending_replay_m_ = 0;
        pending_path_noncontig_ = false;
        pending_path_len_ = 0;
        df_pending_commit_ = 0;
    } else {
        // Contiguous path (~85-90% of rounds): 0.00 ms deferred Lazy Fused GDN Replay + DFlash Context KV Commit!
        pending_sync_ = true;
        pending_replay_m_ = win_len;
        pending_path_noncontig_ = false;
        pending_path_len_ = static_cast<uint32_t>(win_len);
        for (int j = 0; j < win_len; ++j) pending_path_[j] = static_cast<uint32_t>(j);
        df_pending_commit_ = win_len;
        df_pending_pos_ = pre_pos;
    }

    pos_ = pre_pos + win_len;
    kv_pool_.commit_tokens(active_kv_pages_, pre_pos, committed_toks, win_len, rope_delta_, active_img_sig_);
    sync_page_table_gpu();
    maybe_widen_draft_vocab(bonus_tok);
    add_draft_token(bonus_tok);
    push_history_tokens_batch(committed_toks, static_cast<size_t>(win_len), false);

    if (kDfProf) {
        std::fprintf(stderr, "[df_prof] pos=%d acc=%d/%d pld=%d tree=%d nc=%d ema=%.2f cb1=%.2fms sel=%.1fus cb2=%.2fms\n",
                     pre_pos, accepted, verify_K, used_pld ? 1 : 0, ran_m8_tree ? 1 : 0, path_noncontig ? 1 : 0,
                     df_ema_acc_, cb1_gpu_ms, sel_us, cb2_gpu_ms);
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = win_len;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = verify_K;
        stats->pld_hits = used_pld ? 1 : 0;
    }
}

void Qwen38Model::forward_pld_only_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    begin_decode_turn_if_needed();
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    const int pre_pos = pos_;
    int spec_cap = std::min(MAX_VERIFY, max_seq_len_ - pre_pos);
    if (max_spec_tokens_ > 0) spec_cap = std::min(spec_cap, max_spec_tokens_);

    int draft[MAX_VERIFY]{};
    int verify_K = 0;
    bool from_suffix_stream = false;

    if (pld_enabled_ && spec_cap >= 3) {
        const int max_k = std::min(7, spec_cap - 1);
        if (df_suffix_pos_ < df_suffix_len_ && anchor_token == df_suffix_expect_anchor_ &&
            (df_suffix_len_ - df_suffix_pos_) >= 2) {
            verify_K = std::min(max_k, df_suffix_len_ - df_suffix_pos_);
            for (int d = 0; d < verify_K; ++d) draft[d] = df_suffix_buf_[df_suffix_pos_ + d];
            from_suffix_stream = true;
        } else {
            df_suffix_pos_ = 0;
            df_suffix_len_ = 0;
            df_suffix_expect_anchor_ = -1;
            if (suffix_cache_.compact_epoch() != last_suffix_compact_epoch_) {
                last_suffix_compact_epoch_ = suffix_cache_.compact_epoch();
                if (last_suffix_from_sess_) last_suffix_src_pos_ = -1;
            }
            const SuffixResult sr = suffix_cache_.lookup(
                token_history_, anchor_token, -1, SuffixBranch::MAX_CONT,
                last_suffix_src_pos_, last_suffix_from_sess_);
            if (sr.n_branches >= 1) {
                const SuffixBranch& top = sr.b[0];
                const bool cur_near = (last_suffix_src_pos_ >= 0 && top.from_session == last_suffix_from_sess_ &&
                                       top.best_pos >= last_suffix_src_pos_ - 8 && top.best_pos <= last_suffix_src_pos_ + 96);
                const int min_match = top.from_session ? (cur_near ? 2 : 3) : 5;
                const int min_cont  = top.from_session ? 2 : 3;
                if (top.match_len >= min_match && top.cont_len >= min_cont) {
                    df_suffix_len_ = std::min(top.cont_len, SuffixBranch::MAX_CONT);
                    std::memcpy(df_suffix_buf_, top.cont, static_cast<size_t>(df_suffix_len_) * sizeof(int));
                    df_suffix_pos_ = 0;
                    df_suffix_expect_anchor_ = anchor_token;
                    last_suffix_src_pos_ = top.best_pos - 1;
                    last_suffix_from_sess_ = top.from_session;
                    last_suffix_stale_steps_ = 0;
                    const int want_k = (top.match_len >= 4 || cur_near) ? max_k : std::min(4, max_k);
                    verify_K = std::min(want_k, df_suffix_len_);
                    for (int d = 0; d < verify_K; ++d) draft[d] = df_suffix_buf_[d];
                    from_suffix_stream = true;
                }
            }
        }
    }

    if (verify_K < 2) {
        if (!pending_sync_) {
            if (is_greedy) {
                out_tokens.push_back(forward_greedy(anchor_token, stats));
            } else {
                const float* lg = forward(&anchor_token, 1, nullptr, stats);
                out_tokens.push_back(sampler->sample(lg, vocab_size_));
            }
            return;
        }
        // Fuse deferred GDN replay from previous PLD step + M=1 step into a single CB (0 extra CB!)
        auto t0 = std::chrono::steady_clock::now();
        std::vector<RadixKvPool::CowCopyOp> cow_ops;
        prepare_kv_write(pre_pos, 1, cow_ops);
        invalidate_ram_snapshots_from(pre_pos);
        struct CowRollback {
            Qwen38Model* self;
            std::vector<RadixKvPool::CowCopyOp>& ops;
            int pre_pos;
            bool committed = false;
            ~CowRollback() {
                if (!committed) {
                    if (!ops.empty()) self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                    self->kv_pool_.truncate_seq(self->active_kv_pages_, pre_pos);
                    self->sync_page_table_gpu();
                }
            }
        } cow_guard{this, cow_ops, pre_pos, false};

        const bool saved_pending_sync = pending_sync_;
        const int saved_pending_replay_m = pending_replay_m_;
        std::vector<int> saved_quest_pages;
        if (sparse_kv_budget_ > 0) {
            saved_quest_pages.resize(static_cast<size_t>(num_layers_));
            for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
        }
        @autoreleasepool {
            int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
            tid_ptr[0] = anchor_token;
            if (use_cpu_embed_) {
                cpu_embed_.gather_f32(tid_ptr, 1, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
            }
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (pending_sync_ && pending_replay_m_ > 0) {
                encode_gdn_replay_compute(enc, pending_replay_m_, nullptr);
                pending_replay_m_ = 0;
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            pending_sync_ = false;
            pending_path_noncontig_ = false;
            encode_cow_page_copies(enc, cow_ops);
            encode_chunk(enc, 1, pre_pos, true, is_greedy, false, false);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                pending_sync_ = saved_pending_sync;
                pending_replay_m_ = saved_pending_replay_m;
                if (!saved_quest_pages.empty()) {
                    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
                }
                throw std::runtime_error(std::string("Metal PLD M=1 CB error: ") +
                                         [[cb.error localizedDescription] UTF8String]);
            }
            kv_pool_.finish_cow_ops(cow_ops);
            cow_guard.committed = true;
        }
        int next_tok = 0;
        if (is_greedy) {
            next_tok = static_cast<int>(*reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]));
        } else {
            const float* lg = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
            next_tok = sampler->sample(lg, vocab_size_);
        }
        out_tokens.push_back(next_tok);
        pos_ = pre_pos + 1;
        kv_pool_.commit_tokens(active_kv_pages_, pre_pos, &anchor_token, 1, rope_delta_, active_img_sig_);
        sync_page_table_gpu();
        push_history_token(anchor_token);
        if (stats) {
            auto t1 = std::chrono::steady_clock::now();
            stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stats->tokens_processed = 1;
        }
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    const int verify_B = 1 + verify_K;
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const float v_rp     = sampler ? sampler->config().repeat_penalty : 1.0f;

    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    prepare_kv_write(pre_pos, verify_B, cow_ops);
    invalidate_ram_snapshots_from(pre_pos);
    struct CowRollbackV {
        Qwen38Model* self;
        std::vector<RadixKvPool::CowCopyOp>& ops;
        int pre_pos;
        bool committed = false;
        ~CowRollbackV() {
            if (!committed) {
                if (!ops.empty()) self->kv_pool_.rollback_cow_ops(self->active_kv_pages_, ops);
                self->kv_pool_.truncate_seq(self->active_kv_pages_, pre_pos);
                self->sync_page_table_gpu();
            }
        }
    } cow_guard{this, cow_ops, pre_pos, false};

    const bool saved_pending_sync = pending_sync_;
    const int saved_pending_replay_m = pending_replay_m_;
    const int saved_rec_slot = rec_slot_;
    const bool saved_rec_wy[2] = { rec_slot_used_wy_[0], rec_slot_used_wy_[1] };
    std::vector<int> saved_quest_pages;
    if (sparse_kv_budget_ > 0) {
        saved_quest_pages.resize(static_cast<size_t>(num_layers_));
        for (int i = 0; i < num_layers_; ++i) saved_quest_pages[static_cast<size_t>(i)] = states_[i].quest_built_pages;
    }

    @autoreleasepool {
        int* tid_ptr = reinterpret_cast<int*>([(id<MTLBuffer>)buf_token_ids_ contents]);
        tid_ptr[0] = anchor_token;
        for (int d = 0; d < verify_K; ++d) tid_ptr[d + 1] = draft[d];
        if (use_cpu_embed_) {
            cpu_embed_.gather_f32(tid_ptr, verify_B, reinterpret_cast<float*>([(id<MTLBuffer>)buf_hidden_ contents]));
        }
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_cow_page_copies(enc, cow_ops);
        encode_chunk(enc, verify_B, pre_pos, true, is_greedy, true, true, v_margin, /*use_tree_buf=*/false,
                     /*df_cap_src_row=*/-1, /*df_cap_n_rows=*/0, v_rp);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            pending_sync_ = saved_pending_sync;
            pending_replay_m_ = saved_pending_replay_m;
            rec_slot_ = saved_rec_slot;
            rec_slot_used_wy_[0] = saved_rec_wy[0];
            rec_slot_used_wy_[1] = saved_rec_wy[1];
            if (!saved_quest_pages.empty()) {
                for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = saved_quest_pages[static_cast<size_t>(i)];
            }
            throw std::runtime_error(std::string("Metal standalone PLD verify CB error: ") +
                                     [[cb.error localizedDescription] UTF8String]);
        }
        kv_pool_.finish_cow_ops(cow_ops);
        cow_guard.committed = true;
    }

    auto is_eos_token = [&](int tok) -> bool {
        for (int e : info_.eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    int accepted = 0;
    int bonus_tok = 0;
    bool hit_eos_stop = false;
    if (is_greedy) {
        const uint32_t* preds = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_mtp_argmax_ contents]);
        for (int d = 0; d < verify_K; ++d) {
            if (static_cast<int>(preds[d]) == draft[d]) {
                if (is_eos_token(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    hit_eos_stop = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                ++accepted;
            } else {
                break;
            }
        }
        if (!hit_eos_stop) {
            bonus_tok = static_cast<int>(preds[accepted]);
            out_tokens.push_back(bonus_tok);
        }
    } else {
        const float* all_logits    = reinterpret_cast<const float*>([(id<MTLBuffer>)buf_mtp_logits_ contents]);
        const LogitCand* all_cands = reinterpret_cast<const LogitCand*>([(id<MTLBuffer>)buf_verify_cands_ contents]);
        const uint32_t* cand_cnts  = reinterpret_cast<const uint32_t*>([(id<MTLBuffer>)buf_verify_cnt_ contents]);
        const bool has_pen = (sampler->config().presence_penalty != 0.0f || sampler->config().repeat_penalty != 1.0f);
        const bool use_clock_det = !has_pen;
        bool stopped = false;
        for (int d = 0; d < verify_K; ++d) {
            const float* row_lg        = all_logits + static_cast<size_t>(d) * vocab_size_;
            const LogitCand* row_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(d) * MAX_VERIFY_CANDS) : nullptr;
            bool ok = false;
            int tok = 0;
            if (use_clock_det) {
                tok = sampler->sample_gumbel_clock(
                    row_cands, cand_cnts[d], MAX_VERIFY_CANDS, row_lg, vocab_size_,
                    static_cast<uint64_t>(pre_pos + d));
                ok = (tok == draft[d]);
            } else {
                tok = sampler->sample_or_accept_draft_dist(
                    row_cands, cand_cnts[d], MAX_VERIFY_CANDS, row_lg, vocab_size_, draft[d], nullptr, ok);
            }
            if (ok) {
                if (is_eos_token(draft[d])) {
                    bonus_tok = draft[d];
                    out_tokens.push_back(bonus_tok);
                    stopped = true;
                    hit_eos_stop = true;
                    break;
                }
                out_tokens.push_back(draft[d]);
                sampler->observe(draft[d]);
                ++accepted;
            } else {
                bonus_tok = tok;
                out_tokens.push_back(bonus_tok);
                stopped = true;
                break;
            }
        }
        if (!stopped) {
            const float* last_lg        = all_logits + static_cast<size_t>(verify_K) * vocab_size_;
            const LogitCand* last_cands = (v_margin > 0.0f) ? (all_cands + static_cast<size_t>(verify_K) * MAX_VERIFY_CANDS) : nullptr;
            bonus_tok = use_clock_det
                ? sampler->sample_gumbel_clock(
                      last_cands, cand_cnts[verify_K], MAX_VERIFY_CANDS, last_lg, vocab_size_,
                      static_cast<uint64_t>(pre_pos + verify_K))
                : sampler->sample_from_cands(last_cands, cand_cnts[verify_K], MAX_VERIFY_CANDS, last_lg, vocab_size_);
            out_tokens.push_back(bonus_tok);
        }
    }

    if (from_suffix_stream && accepted == verify_K && !hit_eos_stop && !is_eos_token(bonus_tok) &&
        (df_suffix_pos_ + verify_K) < df_suffix_len_ &&
        bonus_tok == df_suffix_buf_[df_suffix_pos_ + verify_K]) {
        df_suffix_pos_ += verify_K + 1;
        df_suffix_expect_anchor_ = bonus_tok;
    } else {
        df_suffix_pos_ = 0;
        df_suffix_len_ = 0;
        df_suffix_expect_anchor_ = -1;
    }

    const int win_len = accepted + 1;
    int committed_toks[MAX_VERIFY]{};
    committed_toks[0] = anchor_token;
    for (int j = 0; j < accepted; ++j) committed_toks[j + 1] = draft[j];
    if (accepted > 0 && last_suffix_src_pos_ >= 0) {
        last_suffix_src_pos_ += win_len;
        last_suffix_stale_steps_ = 0;
    } else if (last_suffix_src_pos_ >= 0) {
        if (++last_suffix_stale_steps_ > 4) last_suffix_src_pos_ = -1;
    }

    pending_sync_ = true;
    pending_replay_m_ = win_len;
    pending_path_noncontig_ = false;
    pending_path_len_ = static_cast<uint32_t>(win_len);
    for (int j = 0; j < win_len; ++j) pending_path_[j] = static_cast<uint32_t>(j);

    pos_ = pre_pos + win_len;
    kv_pool_.commit_tokens(active_kv_pages_, pre_pos, committed_toks, win_len, rope_delta_, active_img_sig_);
    sync_page_table_gpu();
    push_history_tokens_batch(committed_toks, static_cast<size_t>(win_len), false);

    if (stats) {
        auto t1 = std::chrono::steady_clock::now();
        stats->gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->tokens_processed = win_len;
        stats->mtp_accepted = accepted;
        stats->mtp_drafted = verify_K;
        stats->pld_hits = 1;
    }
}

void Qwen38Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    if (dflash_loaded_) {
        if (pos_ + dflash_->config().block_size > max_seq_len_) {
            int nxt = forward_greedy(anchor_token, stats);
            out_tokens.push_back(nxt);
            return;
        }
        forward_dflash_impl(anchor_token, nullptr, out_tokens, stats);
        return;
    }
    if (!mtp_loaded_) {
        if (pld_enabled_ && pos_ + 3 <= max_seq_len_ && (max_spec_tokens_ <= 0 || max_spec_tokens_ > 1)) {
            forward_pld_only_impl(anchor_token, nullptr, out_tokens, stats);
            return;
        }
        int nxt = forward_greedy(anchor_token, stats);
        out_tokens.push_back(nxt);
        return;
    }
    if (pos_ + MAX_VERIFY > max_seq_len_ ||
        (max_spec_tokens_ > 0 && max_spec_tokens_ <= 1)) {
        int nxt = forward_greedy(anchor_token, stats);
        out_tokens.push_back(nxt);
        return;
    }
    forward_mtp_tree_impl(anchor_token, nullptr, out_tokens, stats);
}

void Qwen38Model::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    if (dflash_loaded_) {
        if (pos_ + dflash_->config().block_size > max_seq_len_) {
            const float* lg = forward(&anchor_token, 1, nullptr, stats);
            out_tokens.push_back(sampler.sample(lg, vocab_size_));
            return;
        }
        forward_dflash_impl(anchor_token, &sampler, out_tokens, stats);
        return;
    }
    if (!mtp_loaded_) {
        if (pld_enabled_ && pos_ + 3 <= max_seq_len_ && (max_spec_tokens_ <= 0 || max_spec_tokens_ > 1)) {
            forward_pld_only_impl(anchor_token, &sampler, out_tokens, stats);
            return;
        }
        const float* lg = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, vocab_size_));
        return;
    }
    if (pos_ + MAX_VERIFY > max_seq_len_ ||
        (max_spec_tokens_ > 0 && max_spec_tokens_ <= 1)) {
        const float* lg = forward(&anchor_token, 1, nullptr, stats);
        out_tokens.push_back(sampler.sample(lg, vocab_size_));
        return;
    }
    forward_mtp_tree_impl(anchor_token, &sampler, out_tokens, stats);
}

bool Qwen38Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                     const std::vector<uint64_t>& image_hashes) {
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
    wait_pending_save();

    size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
    size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
    size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    size_t kv_active = (static_cast<size_t>(pos_) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
    size_t sb_active = (kv_bits_ < 16)
        ? (static_cast<size_t>(pos_) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0;
    size_t mtp_elem_div = (mtp_kv_bits_ == 16) ? 1ull : ((mtp_kv_bits_ == 8) ? 2ull : 4ull);
    size_t mtp_kv_active = mtp_loaded_
        ? ((static_cast<size_t>(mtp_pos_) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / mtp_elem_div)
        : 0;
    size_t mtp_sb_active = (mtp_loaded_ && mtp_kv_bits_ < 16)
        ? (static_cast<size_t>(mtp_pos_) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0;
    size_t mtp_hid_bytes = mtp_loaded_ ? (static_cast<size_t>(hidden_size_) * sizeof(float)) : 0;
    size_t df_ring_sz = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_kv_heads) * dflash_->config().sliding_window * dflash_->config().head_dim * sizeof(uint16_t))
        : 0;

    size_t total_state = 0;
    for (int i = 0; i < num_layers_; ++i) {
        total_state += layers_[i].is_linear ? (cs_bytes + ss_bytes) : (2 * kv_active + 2 * sb_active);
    }
    if (mtp_loaded_) total_state += 2 * mtp_kv_active + 2 * mtp_sb_active + mtp_hid_bytes;
    if (dflash_loaded_) total_state += static_cast<size_t>(dflash_->config().num_layers) * 2 * df_ring_sz;

    @autoreleasepool {
        id<MTLBuffer> stage = ctx_.alloc_shared_uninit(total_state);
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        // Step 1: Compute-pack all 16 paged full-attention layers into contiguous .micache layout (100% format-compatible!)
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            KvPagedTransferParams tp{
                0u, static_cast<uint32_t>(pos_), static_cast<uint32_t>(num_kv_heads_),
                static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(kv_bits_), 0u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_paged_transfer_];
            size_t off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[i].is_linear) {
                    off += cs_bytes + ss_bytes;
                } else {
                    const size_t k_off = off;
                    const size_t v_off = k_off + kv_active;
                    const size_t ks_off = v_off + kv_active;
                    const size_t vs_off = ks_off + sb_active;
                    use_kv_slab_resources(enc, i, /*write=*/false);
                    [enc setBuffer:(id<MTLBuffer>)states_[i].buf_slab_table offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:1];
                    [enc setBuffer:stage offset:k_off atIndex:2];
                    [enc setBuffer:stage offset:v_off atIndex:3];
                    [enc setBuffer:(sb_active > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_active > 0 ? ks_off : 0u) atIndex:4];
                    [enc setBuffer:(sb_active > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_active > 0 ? vs_off : 0u) atIndex:5];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), static_cast<uint32_t>(pos_), 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    off += 2 * kv_active + 2 * sb_active;
                }
            }
            [enc endEncoding];
        }
        // Step 2: Blit 48 linear GDN layers + optional MTP / DFlash rings into same stage buffer
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t off = 0;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) {
                [blit copyFromBuffer:(id<MTLBuffer>)states_[i].conv_state sourceOffset:0 toBuffer:stage destinationOffset:off size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)states_[i].ssm_state sourceOffset:0 toBuffer:stage destinationOffset:off size:ss_bytes];
                off += ss_bytes;
            } else {
                off += 2 * kv_active + 2 * sb_active;
            }
        }
        if (mtp_loaded_) {
            if (mtp_kv_active > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_k_cache_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_kv_active];
                off += mtp_kv_active;
                [blit copyFromBuffer:(id<MTLBuffer>)mtp_v_cache_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_kv_active];
                off += mtp_kv_active;
                if (mtp_sb_active > 0) {
                    [blit copyFromBuffer:(id<MTLBuffer>)mtp_k_sb_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_sb_active];
                    off += mtp_sb_active;
                    [blit copyFromBuffer:(id<MTLBuffer>)mtp_v_sb_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_sb_active];
                    off += mtp_sb_active;
                }
            }
            [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ sourceOffset:0 toBuffer:stage destinationOffset:off size:mtp_hid_bytes];
            off += mtp_hid_bytes;
        }
        if (dflash_loaded_) {
            for (int l = 0; l < dflash_->config().num_layers; ++l) {
                [blit copyFromBuffer:(id<MTLBuffer>)df_k_cache_[l] sourceOffset:0 toBuffer:stage destinationOffset:off size:df_ring_sz];
                off += df_ring_sz;
                [blit copyFromBuffer:(id<MTLBuffer>)df_v_cache_[l] sourceOffset:0 toBuffer:stage destinationOffset:off size:df_ring_sz];
                off += df_ring_sz;
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            return false;
        }
        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = compute_model_hash(info_);
        hdr.pos = static_cast<uint32_t>(pos_);
        hdr.reserved = MICACHE_FLAG_ALIGNED16 | (mtp_loaded_
            ? (0x80000000u | (mtp_kv_bits_ < 16 ? 0x40000000u : 0u) | (mtp_kv_bits_ == 4 ? 0x20000000u : 0u) | (static_cast<uint32_t>(mtp_pos_) & 0x0FFFFFFFu))
            : (dflash_loaded_ ? (0x40000000u | (static_cast<uint32_t>(df_kv_len_) & 0x0FFFFFFFu)) : 0u));
        hdr.state_bytes = total_state;
        MultimodalCacheMeta meta{static_cast<int32_t>(rope_delta_), static_cast<uint32_t>(image_hashes.size())};
        MicacheV3Ext v3_ext{};
        v3_ext.df_ring_valid_from = dflash_loaded_ ? static_cast<uint32_t>(std::max(0, df_ring_valid_from_)) : 0u;
        v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

        std::shared_ptr<void> stage_owner((void*)CFBridgingRetain(stage), [](void* p) {
            if (p) CFRelease(p);
        });
        const void* stage_ptr = [stage contents];
        std::vector<int> toks_copy = tokens;
        std::vector<uint64_t> imgs_copy = image_hashes;
        std::string path_copy = path;
        const uint64_t tmp_seq = save_tmp_seq_.fetch_add(1ull, std::memory_order_relaxed);
        const uint64_t pre_pad_off = sizeof(hdr)
            + static_cast<uint64_t>(toks_copy.size()) * sizeof(int)
            + sizeof(meta)
            + static_cast<uint64_t>(imgs_copy.size()) * sizeof(uint64_t)
            + sizeof(v3_ext);
        const size_t pad_bytes = static_cast<size_t>(micache_align16(pre_pad_off) - pre_pad_off);

        try {
            save_in_flight_.store(true, std::memory_order_release);
            save_thread_ = std::thread([this, stage_owner = std::move(stage_owner), stage_ptr, hdr, meta, v3_ext,
                                        pad_bytes, tmp_seq, toks_copy = std::move(toks_copy),
                                        imgs_copy = std::move(imgs_copy), path_copy = std::move(path_copy),
                                        total_state]() mutable {
                struct SaveFlagGuard {
                    std::atomic<bool>& flag;
                    ~SaveFlagGuard() { flag.store(false, std::memory_order_release); }
                } flag_guard{save_in_flight_};

                // Compute fast 4-lane integrity checksum covering header + v3_ext + tokens + meta + imgs + state
                v3_ext.payload_hash = compute_micache_v3_hash(
                    hdr, v3_ext,
                    toks_copy.data(), toks_copy.size() * sizeof(int),
                    meta,
                    imgs_copy.empty() ? nullptr : imgs_copy.data(), imgs_copy.size() * sizeof(uint64_t),
                    stage_ptr, total_state);

                const std::string tmp_path = path_copy + "." + std::to_string(static_cast<long>(::getpid())) +
                                             "." + std::to_string(tmp_seq) + ".tmp";
                int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
                if (fd < 0) {
                    std::fprintf(stderr, "[prefix_cache] Failed to create temp checkpoint %s (errno=%d)\n",
                                 tmp_path.c_str(), errno);
                    return;
                }
                auto write_all = [&](const void* buf, size_t nbytes) -> bool {
                    const uint8_t* p = static_cast<const uint8_t*>(buf);
                    size_t done = 0;
                    while (done < nbytes) {
                        // macOS write(2) caps single syscall below 2 GiB; write in <= 16 MiB slices.
                        const size_t chunk = std::min<size_t>(nbytes - done, 16ull * 1024ull * 1024ull);
                        ssize_t w = ::write(fd, p + done, chunk);
                        if (w < 0) {
                            if (errno == EINTR) continue;
                            return false;
                        }
                        if (w == 0) return false;
                        done += static_cast<size_t>(w);
                    }
                    return true;
                };

                static constexpr char kZeroPad[16] = {};
                bool ok = write_all(&hdr, sizeof(hdr)) &&
                          write_all(toks_copy.data(), toks_copy.size() * sizeof(int)) &&
                          write_all(&meta, sizeof(meta)) &&
                          (imgs_copy.empty() || write_all(imgs_copy.data(), imgs_copy.size() * sizeof(uint64_t))) &&
                          write_all(&v3_ext, sizeof(v3_ext)) &&
                          (pad_bytes == 0 || write_all(kZeroPad, pad_bytes)) &&
                          write_all(stage_ptr, total_state);
                if (ok && ::fsync(fd) != 0) ok = false;
                if (::close(fd) != 0) ok = false;

                if (ok) {
                    std::error_code ec;
                    std::filesystem::rename(tmp_path, path_copy, ec);
                    if (ec) {
                        std::fprintf(stderr, "[prefix_cache] Failed to rename %s -> %s: %s\n",
                                     tmp_path.c_str(), path_copy.c_str(), ec.message().c_str());
                        std::error_code rec;
                        std::filesystem::remove(tmp_path, rec);
                    }
                } else {
                    std::fprintf(stderr, "[prefix_cache] Failed writing checkpoint %s (errno=%d)\n",
                                 tmp_path.c_str(), errno);
                    std::error_code ec;
                    std::filesystem::remove(tmp_path, ec);
                }
            });
            return true;
        } catch (const std::exception& ex) {
            save_in_flight_.store(false, std::memory_order_release);
            std::fprintf(stderr, "[prefix_cache] Failed to launch save thread: %s\n", ex.what());
            return false;
        } catch (...) {
            save_in_flight_.store(false, std::memory_order_release);
            return false;
        }
    }
}

void Qwen38Model::invalidate_ram_snapshots_from(int /*write_start_pos*/, int mtp_write_start_pos) {
    // Full-attention layers use 32-token COW Radix KV pages (refcnt++),
    // so target KV writes NEVER overwrite any snapshot's physical pages!
    // Only flat 1-layer MTP KV cache requires positional invalidation when MTP is active.
    if (!mtp_loaded_ || mtp_write_start_pos < 0) return;
    for (auto& s : ram_snapshots_) {
        if (!s.kv_valid) continue;
        if (mtp_write_start_pos < s.mtp_pos) {
            kv_pool_.release_pages(s.page_slots);
            s.save_cb = nil;
            s.kv_valid = false;
        }
    }
}

void Qwen38Model::collect_keep_warm_buffers() {
    keep_warm_bufs_.clear();
    std::unordered_set<const void*> seen;
    auto add_buf = [&](id b) {
        if (b == nil) return;
        const void* ptr = (__bridge const void*)b;
        if (seen.insert(ptr).second) {
            keep_warm_bufs_.push_back(b);
        }
    };
    auto add_tv = [&](const TensorView& tv) { add_buf(tv.buffer); };
    auto add_q4 = [&](const Q4Weight& q) {
        add_tv(q.w); add_tv(q.s); add_tv(q.b);
    };
    auto add_df_q4 = [&](const DFlashQ4Weight& q) {
        add_tv(q.w); add_tv(q.s); add_tv(q.b);
    };
    auto add_layer = [&](const LayerWeights& lw) {
        add_tv(lw.input_norm);
        add_tv(lw.post_attn_norm);
        add_tv(lw.post_attn_norm_share);
        if (lw.is_linear) {
            add_q4(lw.in_proj_qkv);
            add_q4(lw.in_proj_z);
            add_q4(lw.in_proj_b);
            add_q4(lw.in_proj_a);
            add_q4(lw.out_proj);
            add_tv(lw.conv1d_w);
            add_tv(lw.A_log);
            add_tv(lw.dt_bias);
            add_tv(lw.gdn_norm);
        } else {
            add_q4(lw.q_proj);
            add_q4(lw.k_proj);
            add_q4(lw.v_proj);
            add_q4(lw.o_proj);
            add_tv(lw.q_norm);
            add_tv(lw.k_norm);
        }
        if (lw.is_moe) {
            add_tv(lw.router_w);
            add_tv(lw.sh_gate_w);
            add_q4(lw.sh_gate_proj);
            add_q4(lw.sh_up_proj);
            add_q4(lw.sh_down_proj);
            add_q4(lw.exps_gate);
            add_q4(lw.exps_up);
            add_q4(lw.exps_down);
        } else if (lw.ane_share_idx >= 0 && ane_share_ && ane_share_->has_layer(lw.ane_share_idx)) {
            const AneShareLayer& sl = ane_share_->layer(lw.ane_share_idx);
            add_buf(sl.hwx_buf);
            add_buf(sl.buf_scales_offs);
            add_buf(sl.buf_folded_norm);
            add_buf(sl.buf_lut16);
        } else {
            add_q4(lw.gate_proj);
            add_q4(lw.up_proj);
            add_q4(lw.down_proj);
        }
    };

    for (const auto& lw : layers_) add_layer(lw);
    add_tv(final_norm_);
    add_q4(lm_head_);
    if (!use_cpu_embed_) {
        add_q4(embed_tokens_);
    }
    if (dflash_loaded_ && dflash_) {
        add_df_q4(dflash_->fc());
        add_tv(dflash_->hidden_norm());
        add_tv(dflash_->norm());
        add_tv(dflash_->selector_hidden_proj());
        if (df_use_1cb_ && dflash_->has_gpu_codebooks()) {
            add_tv(dflash_->pred_codebook());
            add_tv(dflash_->succ_codebook());
        }
        const int df_nl = dflash_->config().num_layers;
        for (int l = 0; l < df_nl; ++l) {
            const DFlashLayerWeights& dl = dflash_->layer(l);
            add_tv(dl.input_layernorm);
            add_tv(dl.post_attention_layernorm);
            add_tv(dl.q_norm);
            add_tv(dl.k_norm);
            add_tv(dl.attn_base_kernel);
            add_tv(dl.mlp_base_kernel);
            add_df_q4(dl.attn_kernel_proj);
            add_df_q4(dl.mlp_kernel_proj);
            add_df_q4(dl.q_proj);
            add_df_q4(dl.k_proj);
            add_df_q4(dl.v_proj);
            add_df_q4(dl.o_proj);
            add_df_q4(dl.gate_proj);
            add_df_q4(dl.up_proj);
            add_df_q4(dl.down_proj);
        }
    }
    if (mtp_loaded_) {
        add_q4(mtp_.fc);
        add_tv(mtp_.pre_fc_norm_embedding);
        add_tv(mtp_.pre_fc_norm_hidden);
        add_tv(mtp_.norm);
        add_layer(mtp_.layer);
        add_buf(mtp_k_cache_);
        add_buf(mtp_v_cache_);
        add_buf(mtp_k_sb_);
        add_buf(mtp_v_sb_);
    }
    if (dflash_loaded_) {
        for (id b : df_k_cache_) add_buf(b);
        for (id b : df_v_cache_) add_buf(b);
    }
    for (const auto& st : states_) {
        add_buf(st.conv_state);
        add_buf(st.ssm_state);
        add_buf(st.buf_slab_table);
        add_buf(st.k_bounds);
    }
    for (int sl = 0; sl < 2; ++sl) {
        add_buf(buf_rec_wy_k_[sl]);
        add_buf(buf_rec_wy_u_[sl]);
        add_buf(buf_rec_wy_gamma_[sl]);
    }
    add_buf(buf_hidden_);
    add_buf(buf_hidden_alt_);
    add_buf(buf_mpp_wh_);
    add_buf(buf_mpp_up_f16_);
    add_buf(buf_kv_page_table_);
    add_buf(buf_sk_part_sq_);
    if (is_moe_) {
        add_buf(buf_moe_router_logits_);
        add_buf(buf_moe_topk_idx_);
        add_buf(buf_moe_topk_w_);
        add_buf(buf_moe_sh_gate_);
        add_buf(buf_moe_sh_inter_);
        add_buf(buf_moe_sh_out_);
        add_buf(buf_moe_inter_);
        add_buf(buf_moe_out_sorted_);
        add_buf(buf_moe_exp_offsets_);
        add_buf(buf_moe_sorted_tok_);
        add_buf(buf_moe_sorted_w_);
        add_buf(buf_moe_inv_perm_);
        add_buf(buf_moe_tile_meta_);
        add_buf(buf_moe_indirect_args_);
        add_buf(buf_moe_identity_slots_);
        if (moe_pager_) {
            add_buf(moe_pager_->arena_buffer());
            add_buf(buf_moe_slot_idx_);
            add_buf(buf_moe_exp_to_slot_);
        }
    }
    if (ctx_.supports_residency_set()) {
        std::vector<id> res_allocs = keep_warm_bufs_;
        if (scratch_heap_ != nil) res_allocs.push_back(scratch_heap_);
        ctx_.add_resident_allocations(res_allocs, /*commit_now=*/true);
    }
}

bool Qwen38Model::save_ram_snapshot(const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes,
                                    int pin_priority) {
    if (pending_sync_ || (dflash_loaded_ && df_pending_commit_ > 0)) flush_pending_mtp();
    if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;

    // Exact-match deduplication: refresh priority & LRU sequence in O(1) without GPU blit
    for (auto& s : ram_snapshots_) {
        if (!s.kv_valid) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status >= MTLCommandBufferStatusCompleted) {
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    kv_pool_.release_pages(s.page_slots);
                    s.kv_valid = false;
                    continue;
                }
            }
        }
        if (s.position == pos_ && s.rope_delta == rope_delta_ &&
            s.tokens == tokens && s.image_hashes == image_hashes) {
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++ram_snap_seq_;
            s.mtp_pos = mtp_loaded_ ? mtp_pos_ : 0;
            if (!s.has_df_ring) {
                s.df_kv_len = dflash_loaded_ ? df_kv_len_ : 0;
                s.df_ring_valid_from = dflash_loaded_ ? df_ring_valid_from_ : 0;
                s.df_ring_epoch = df_ring_epoch_;
            }
            return true;
        }
    }

    const size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
    const size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
    const size_t mtp_hid_bytes = mtp_loaded_ ? (static_cast<size_t>(hidden_size_) * sizeof(float)) : 0ull;
    const size_t df_ring_sz = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_kv_heads) * dflash_->config().sliding_window * dflash_->config().head_dim * sizeof(uint16_t))
        : 0ull;
    const size_t df_ring_bytes = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_layers) * 2ull * df_ring_sz)
        : 0ull;
    size_t slot_bytes = mtp_hid_bytes + df_ring_bytes;
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) slot_bytes += cs_bytes + ss_bytes;
    }

    // Choose slot (reuse invalidated slot's gdn_buf first -> grow up to MAX_RAM_SNAPSHOTS -> evict lowest pin_priority LRU)
    size_t target_idx = ram_snapshots_.size();
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        if (!ram_snapshots_[i].kv_valid) {
            if (target_idx == ram_snapshots_.size() ||
                ram_snapshots_[i].last_used_seq < ram_snapshots_[target_idx].last_used_seq) {
                target_idx = i;
            }
        }
    }
    if (target_idx == ram_snapshots_.size()) {
        if (ram_snapshots_.size() < MAX_RAM_SNAPSHOTS) {
            ram_snapshots_.emplace_back();
            target_idx = ram_snapshots_.size() - 1;
        } else {
            target_idx = 0;
            for (size_t i = 1; i < ram_snapshots_.size(); ++i) {
                const auto& cur = ram_snapshots_[i];
                const auto& best = ram_snapshots_[target_idx];
                if (cur.pin_priority < best.pin_priority ||
                    (cur.pin_priority == best.pin_priority && cur.last_used_seq < best.last_used_seq)) {
                    target_idx = i;
                }
            }
        }
    }

    RamSnapshot& slot = ram_snapshots_[target_idx];
    slot.save_cb = nil;
    if (slot_bytes > 0) {
        if (slot.gdn_buf == nil || [(id<MTLBuffer>)slot.gdn_buf length] < slot_bytes) {
            slot.gdn_buf = ctx_.alloc_private(slot_bytes);
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (!layers_[i].is_linear) continue;
                [blit copyFromBuffer:(id<MTLBuffer>)states_[i].conv_state sourceOffset:0
                            toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)states_[i].ssm_state sourceOffset:0
                            toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:ss_bytes];
                off += ss_bytes;
            }
            if (mtp_loaded_ && mtp_hid_bytes > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ sourceOffset:0
                            toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:mtp_hid_bytes];
                off += mtp_hid_bytes;
            }
            if (dflash_loaded_ && df_ring_sz > 0) {
                for (int l = 0; l < dflash_->config().num_layers; ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)df_k_cache_[l] sourceOffset:0
                                toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:df_ring_sz];
                    off += df_ring_sz;
                    [blit copyFromBuffer:(id<MTLBuffer>)df_v_cache_[l] sourceOffset:0
                                toBuffer:(id<MTLBuffer>)slot.gdn_buf destinationOffset:off size:df_ring_sz];
                    off += df_ring_sz;
                }
            }
            [blit endEncoding];
            // Async commit on the serial Metal queue strictly orders all subsequent GPU work after this blit;
            // retain cb so restore_best_ram_snapshot verifies error/status and invalidates on any GPU blit fault.
            slot.save_cb = cb;
            [cb commit];
        }
    }

    // 0 B KV copy — retain active COW Radix KV page slots (release evicted slot's old pages first)
    kv_pool_.release_pages(slot.page_slots);
    slot.page_slots = active_kv_pages_;
    kv_pool_.retain_pages(slot.page_slots);
    slot.img_sig = active_img_sig_;
    slot.tokens = tokens;
    slot.image_hashes = image_hashes;
    slot.position = pos_;
    slot.rope_delta = rope_delta_;
    slot.mtp_pos = mtp_loaded_ ? std::min(mtp_pos_, std::max(0, pos_ - 1)) : 0;
    slot.df_kv_len = dflash_loaded_ ? df_kv_len_ : 0;
    slot.df_ring_valid_from = dflash_loaded_ ? df_ring_valid_from_ : 0;
    slot.df_ring_epoch = df_ring_epoch_;
    slot.has_df_ring = dflash_loaded_ && (df_ring_sz > 0);
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++ram_snap_seq_;
    slot.kv_valid = true;
    return true;
}

int Qwen38Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                           std::vector<int>& out_tokens,
                                           const std::vector<uint64_t>& target_image_hashes,
                                           std::vector<uint64_t>* out_image_hashes) {
    if (target_tokens.size() <= 1 || ram_snapshots_.empty()) return 0;

    int best_idx = -1;
    for (size_t i = 0; i < ram_snapshots_.size(); ++i) {
        RamSnapshot& s = ram_snapshots_[i];
        if (!s.kv_valid) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status >= MTLCommandBufferStatusCompleted) {
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    kv_pool_.release_pages(s.page_slots);
                    s.kv_valid = false;
                    continue;
                }
            }
        }
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (mtp_loaded_ && s.mtp_pos > kv_cap_) continue;
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (s.page_slots.size() < need_pages) continue;
        if (s.image_hashes.size() > target_image_hashes.size()) continue;
        if (!std::equal(s.image_hashes.begin(), s.image_hashes.end(), target_image_hashes.begin())) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        if (image_token_id_ >= 0 && (!target_image_hashes.empty() || !s.image_hashes.empty())) {
            if (target_tokens[static_cast<size_t>(s.position) - 1] == image_token_id_ &&
                target_tokens[static_cast<size_t>(s.position)] == image_token_id_) {
                continue;
            }
            size_t spans = 0;
            for (int k = 0; k < s.position; ++k) {
                if (target_tokens[static_cast<size_t>(k)] == image_token_id_ &&
                    (k == 0 || target_tokens[static_cast<size_t>(k - 1)] != image_token_id_)) {
                    ++spans;
                }
            }
            if (spans != s.image_hashes.size()) {
                continue;
            }
        }
        if (best_idx < 0 ||
            s.position > ram_snapshots_[static_cast<size_t>(best_idx)].position ||
            (s.position == ram_snapshots_[static_cast<size_t>(best_idx)].position &&
             s.last_used_seq > ram_snapshots_[static_cast<size_t>(best_idx)].last_used_seq)) {
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx < 0) return 0;

    RamSnapshot& best = ram_snapshots_[static_cast<size_t>(best_idx)];
    if (best.save_cb != nil) {
        id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)best.save_cb;
        [scb waitUntilCompleted];
        const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
        best.save_cb = nil;
        if (!ok) {
            kv_pool_.release_pages(best.page_slots);
            best.kv_valid = false;
            return 0;
        }
    }
    if (ane_ && ane_->ready()) {
        ane_->drain_all_slots();
    }

    bool df_ring_intact = false;
    if (dflash_loaded_) {
        const int win = dflash_->config().sliding_window;
        const int s_ring_lo = std::max(0, best.df_kv_len - win);
        df_ring_intact = (best.df_ring_epoch == df_ring_epoch_) && (df_ring_max_written_ <= s_ring_lo + win);
    }

    const size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
    const size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
    const size_t mtp_hid_bytes = mtp_loaded_ ? (static_cast<size_t>(hidden_size_) * sizeof(float)) : 0ull;
    const size_t df_ring_sz = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_kv_heads) * dflash_->config().sliding_window * dflash_->config().head_dim * sizeof(uint16_t))
        : 0ull;
    const size_t df_ring_bytes = dflash_loaded_
        ? (static_cast<size_t>(dflash_->config().num_layers) * 2ull * df_ring_sz)
        : 0ull;
    size_t df_ring_off = mtp_hid_bytes;
    for (int i = 0; i < num_layers_; ++i) {
        if (layers_[i].is_linear) df_ring_off += cs_bytes + ss_bytes;
    }
    const bool can_restore_df_ring = dflash_loaded_ && best.has_df_ring && (best.gdn_buf != nil) &&
                                     (df_ring_bytes > 0) &&
                                     ([(id<MTLBuffer>)best.gdn_buf length] >= df_ring_off + df_ring_bytes);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (best.gdn_buf != nil) {
            size_t off = 0;
            for (int i = 0; i < num_layers_; ++i) {
                if (!layers_[i].is_linear) continue;
                [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                            toBuffer:(id<MTLBuffer>)states_[i].conv_state destinationOffset:0 size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                            toBuffer:(id<MTLBuffer>)states_[i].ssm_state destinationOffset:0 size:ss_bytes];
                off += ss_bytes;
            }
            if (mtp_loaded_ && mtp_hid_bytes > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                            toBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ destinationOffset:0 size:mtp_hid_bytes];
                off += mtp_hid_bytes;
            }
            if (!df_ring_intact && can_restore_df_ring) {
                for (int l = 0; l < dflash_->config().num_layers; ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                                toBuffer:(id<MTLBuffer>)df_k_cache_[l] destinationOffset:0 size:df_ring_sz];
                    off += df_ring_sz;
                    [blit copyFromBuffer:(id<MTLBuffer>)best.gdn_buf sourceOffset:off
                                toBuffer:(id<MTLBuffer>)df_v_cache_[l] destinationOffset:0 size:df_ring_sz];
                    off += df_ring_sz;
                }
            }
        }
        if (dflash_loaded_ && !df_ring_intact && !can_restore_df_ring) {
            for (size_t l = 0; l < df_k_cache_.size(); ++l) {
                id<MTLBuffer> kc = df_k_cache_[l];
                id<MTLBuffer> vc = df_v_cache_[l];
                if (kc != nil) [blit fillBuffer:kc range:NSMakeRange(0, kc.length) value:0];
                if (vc != nil) [blit fillBuffer:vc range:NSMakeRange(0, vc.length) value:0];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            return 0;
        }
    }

    // Preserve Quest page min/max summaries for unchanged shared prefix pages instead of rebuilding from 0
    int preserved_quest_pages = 0;
    if (active_img_sig_ == best.img_sig && rope_delta_ == best.rope_delta) {
        size_t common_toks = 0;
        const size_t min_toks = std::min(token_history_.size(), best.tokens.size());
        while (common_toks < min_toks && token_history_[common_toks] == best.tokens[common_toks]) {
            ++common_toks;
        }
        const size_t max_full_pages = std::min({
            active_kv_pages_.size(),
            best.page_slots.size(),
            common_toks / QUEST_PAGE_SIZE,
            static_cast<size_t>(best.position) / QUEST_PAGE_SIZE
        });
        size_t p = 0;
        while (p < max_full_pages && active_kv_pages_[p] == best.page_slots[p]) {
            ++p;
        }
        preserved_quest_pages = static_cast<int>(p);
    }

    best.last_used_seq = ++ram_snap_seq_;
    out_tokens = best.tokens;
    if (out_image_hashes) {
        *out_image_hashes = best.image_hashes;
    }

    // 0 B KV copy — swap active COW Radix KV page table to snapshot's retained pages
    kv_pool_.release_pages(active_kv_pages_);
    active_kv_pages_ = best.page_slots;
    kv_pool_.retain_pages(active_kv_pages_);
    sync_page_table_gpu();
    active_img_sig_ = best.img_sig;
    active_image_hashes_ = best.image_hashes;
    max_spec_tokens_ = 0;

    pos_ = best.position;
    rope_delta_ = best.rope_delta;
    if (sparse_kv_budget_ > 0) {
        ensure_kv_capacity(pos_);
    }
    for (int i = 0; i < num_layers_; ++i) {
        if (!layers_[i].is_linear) {
            states_[i].quest_built_pages = std::min(states_[i].quest_built_pages, preserved_quest_pages);
        }
    }
    cur_mrope_buf_ = nil;
    cur_vis_count_ = 0;
    mtp_pos_ = mtp_loaded_ ? best.mtp_pos : 0;
    mtp_seeded_ = false;
    if (dflash_loaded_) {
        if (df_ring_intact) {
            df_kv_len_ = best.df_kv_len;
            df_ring_valid_from_ = best.df_ring_valid_from;
            if (best.df_kv_len < df_ring_max_written_) {
                // Rolling back inside the ring window: future writes from best.df_kv_len onward will overwrite
                // deeper sibling snapshots, so advance df_ring_epoch_ to invalidate deeper snapshots while
                // keeping `best` (and any strict prefix snapshots of `best`) eligible for zero-copy reuse!
                const uint64_t old_epoch = df_ring_epoch_;
                ++df_ring_epoch_;
                for (auto& snap : ram_snapshots_) {
                    if (snap.kv_valid && snap.df_ring_epoch == old_epoch &&
                        snap.df_kv_len <= best.df_kv_len &&
                        snap.tokens.size() <= best.tokens.size() &&
                        std::equal(snap.tokens.begin(), snap.tokens.end(), best.tokens.begin())) {
                        snap.df_ring_epoch = df_ring_epoch_;
                    }
                }
                df_ring_max_written_ = best.df_kv_len;
            }
        } else if (can_restore_df_ring) {
            df_kv_len_ = best.df_kv_len;
            df_ring_valid_from_ = best.df_ring_valid_from;
            ++df_ring_epoch_;
            best.df_ring_epoch = df_ring_epoch_;
            df_ring_max_written_ = df_kv_len_;
        } else {
            df_kv_len_ = 0;
            df_ring_valid_from_ = best.position;
            ++df_ring_epoch_;
            df_ring_max_written_ = 0;
        }
    } else {
        df_kv_len_ = 0;
        df_ring_valid_from_ = 0;
    }
    df_pending_commit_ = 0;
    df_pending_pos_ = 0;
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_ema_acc_ = 0.25f;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    df_zero_streak_ = 0;
    df_throttle_skip_ = 0;
    prefill_cancelled_ = false;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    last_bonus_entropy_ = -1.0f;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_from_sess_ = true;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    wide_inpaint_cooldown_ = 0;
    wide_miss_cooldown_ = 0;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;
    rec_slot_ = 0;
    rec_slot_used_wy_[0] = false;
    rec_slot_used_wy_[1] = false;
    cur_tree_ = TreeParams{};
    last_t7_m_ = 0;
    last_t7_tree_ = false;
    last_m8_chosen_ = 0;
    last_m8_pad0_ = 1u;

    token_history_.clear();
    if (!seen_tok_mask_.empty()) {
        std::fill(seen_tok_mask_.begin(), seen_tok_mask_.end(), uint8_t(0));
    }
    if (buf_seen_tok_mask_ != nil) {
        std::memset([(id<MTLBuffer>)buf_seen_tok_mask_ contents], 0, static_cast<size_t>(vocab_size_));
    }
    suffix_cache_.begin_turn();
    reset_draft_row_map();
    token_history_.reserve(out_tokens.size() + 256);
    push_history_tokens_batch(out_tokens.data(), out_tokens.size(), /*deduplicate_suffix=*/true);
    turn_boundary_pending_ = true;
    draft_miss_mask_ = 0u;
    draft_vocab_size_ = std::min<uint32_t>(FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
    if (out_tokens.size() >= 4) {
        int n_reg = 0, n_gt32 = 0, n_gt64 = 0, n_gt152 = 0;
        for (int tk : out_tokens) {
            if (tk < 0 || static_cast<uint32_t>(tk) >= special_tok_lo_) continue;
            ++n_reg;
            if (tk >= static_cast<int>(FAST_DRAFT_VOCAB)) ++n_gt32;
            if (tk >= static_cast<int>(MED_DRAFT_VOCAB))  ++n_gt64;
            if (tk >= static_cast<int>(HI_DRAFT_VOCAB))   ++n_gt152;
        }
        const int thresh_mul = (n_reg >= 16) ? 10 : 4;
        if (n_reg >= 3) {
            if (n_gt152 * thresh_mul > n_reg) draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
            else if (n_gt64 * thresh_mul > n_reg) draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            else if (n_gt32 * thresh_mul > n_reg) draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        }
    }
    if (draft_vocab_size_ == MED_DRAFT_VOCAB) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    return best.position;
}

void Qwen38Model::clear_ram_snapshots() {
    for (auto& s : ram_snapshots_) {
        s.save_cb = nil;
        kv_pool_.release_pages(s.page_slots);
    }
    if (moe_pager_) moe_pager_->flush_prefetch();
    ram_snapshots_.clear();
    if (kv_pool_.total_token_capacity() > 8192u) {
        trim_empty_kv_slabs(1u);
    }
}

void Qwen38Model::keep_warm() {
    // Queue-level MTLResidencySet (macOS 15+) keeps all weight/state/KV allocations wired with ZERO dummy CBs;
    // on older macOS fall back to non-blocking useResources: batch ping to defeat IOGPU 1s idle unwire.
    if (!ctx_.supports_residency_set()) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!keep_warm_bufs_.empty()) {
                std::vector<__unsafe_unretained id<MTLResource>> res;
                res.reserve(keep_warm_bufs_.size());
                for (id b : keep_warm_bufs_) res.push_back((id<MTLBuffer>)b);
                [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
            }
            uint32_t n = 1u;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_copy_];
            [enc setBuffer:(id<MTLBuffer>)buf_normed_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_qkv_ offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb commit];
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (!has_ane_warm_ || std::chrono::duration<double>(now - last_ane_warm_).count() >= 10.0) {
        if (ane_ && ane_->ready()) {
            ane_->submit(0, 0, 1);
            ane_->wait();
        }
        last_ane_warm_ = now;
        has_ane_warm_ = true;
    }
}

bool Qwen38Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                                       std::vector<uint64_t>& out_image_hashes) {
    wait_pending_save();
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(PrefixCacheHeader))) {
        ::close(fd);
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    const size_t page_sz = static_cast<size_t>(::getpagesize());
    const size_t map_len = ((file_size + page_sz - 1) / page_sz) * page_sz;
    void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return false;

    struct MmapGuard {
        void* ptr = nullptr;
        size_t len = 0;
        ~MmapGuard() {
            if (ptr && ptr != MAP_FAILED) ::munmap(ptr, len);
        }
    } map_guard{mapped, map_len};

    const uint8_t* base = reinterpret_cast<const uint8_t*>(mapped);
    PrefixCacheHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    bool is_v2 = false;
    bool is_aligned16 = false;
    if (!parse_micache_header(hdr, is_v2, is_aligned16) ||
        hdr.model_hash != compute_model_hash(info_) ||
        hdr.pos < 1u ||
        hdr.pos > static_cast<uint32_t>(max_seq_len_)) {
        return false;
    }
    const bool is_v3 = is_micache_v3(hdr);

    const size_t tok_bytes = static_cast<size_t>(hdr.pos) * sizeof(int);
    if (tok_bytes > file_size - sizeof(PrefixCacheHeader)) {
        return false;
    }
    size_t cursor = sizeof(PrefixCacheHeader) + tok_bytes;

    int loaded_rope_delta = 0;
    size_t img_off = 0;
    size_t img_count = 0;
    MultimodalCacheMeta loaded_meta{};
    if (is_v2) {
        if (sizeof(MultimodalCacheMeta) > file_size - cursor) {
            return false;
        }
        std::memcpy(&loaded_meta, base + cursor, sizeof(loaded_meta));
        cursor += sizeof(loaded_meta);
        if (static_cast<size_t>(loaded_meta.num_images) > (file_size - cursor) / sizeof(uint64_t)) {
            return false;
        }
        img_off = cursor;
        img_count = static_cast<size_t>(loaded_meta.num_images);
        cursor += img_count * sizeof(uint64_t);
        loaded_rope_delta = loaded_meta.rope_delta;
    }

    MicacheV3Ext loaded_v3{};
    if (is_v3) {
        if (sizeof(MicacheV3Ext) > file_size - cursor) {
            return false;
        }
        std::memcpy(&loaded_v3, base + cursor, sizeof(loaded_v3));
        cursor += sizeof(loaded_v3);
    }

    const uint64_t aligned_off = is_aligned16 ? micache_align16(static_cast<uint64_t>(cursor))
                                              : static_cast<uint64_t>(cursor);
    if (aligned_off > file_size) {
        return false;
    }
    const size_t data_off = static_cast<size_t>(aligned_off);
    if (hdr.state_bytes != file_size - data_off) {
        return false;
    }

    // Require and verify MICACHE3 integrity hash (header + v3_ext + tokens + meta + imgs + state)
    // BEFORE mutating any GPU/host model state!
    if (is_v3) {
        if ((loaded_v3.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) {
            std::fprintf(stderr, "[prefix_cache] Missing required MICACHE3 checksum flag in %s\n", path.c_str());
            return false;
        }
        const uint64_t ph = compute_micache_v3_hash(
            hdr, loaded_v3,
            base + sizeof(PrefixCacheHeader), tok_bytes,
            loaded_meta,
            (img_count > 0) ? (base + img_off) : nullptr, img_count * sizeof(uint64_t),
            base + data_off, static_cast<size_t>(hdr.state_bytes));
        if (ph != loaded_v3.payload_hash) {
            std::fprintf(stderr, "[prefix_cache] Checksum mismatch in %s (corrupted/truncated file)\n", path.c_str());
            return false;
        }
    }

    // Validate full payload layout & sizes BEFORE mutating out_tokens / out_image_hashes / GPU KV capacity!
    const size_t cs_bytes = 3ull * lin_conv_dim_ * sizeof(float);
    const size_t ss_bytes = static_cast<size_t>(lin_num_v_heads_) * lin_head_v_dim_ * lin_head_k_dim_ * sizeof(uint16_t);
    const size_t elem_div = (kv_bits_ == 16) ? 1ull : ((kv_bits_ == 8) ? 2ull : 4ull);
    const size_t kv_active = (static_cast<size_t>(hdr.pos) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / elem_div;
    const size_t sb_active = (kv_bits_ < 16)
        ? (static_cast<size_t>(hdr.pos) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0;
    const bool has_mtp_payload = (hdr.reserved & 0x80000000u) != 0u;
    const bool has_df_payload  = (!has_mtp_payload) && ((hdr.reserved & 0x40000000u) != 0u);
    const bool mtp_is_q        = (hdr.reserved & 0x40000000u) != 0u;
    const bool mtp_is_q4       = (hdr.reserved & 0x20000000u) != 0u;
    const uint32_t saved_mtp_pos = hdr.reserved & (is_aligned16 ? 0x0FFFFFFFu : 0x1FFFFFFFu);
    const int saved_mtp_bits   = mtp_is_q ? (mtp_is_q4 ? 4 : 8) : 16;
    if ((has_mtp_payload || has_df_payload) &&
        (saved_mtp_pos > hdr.pos || saved_mtp_pos > static_cast<uint32_t>(max_seq_len_))) {
        return false;
    }
    if (is_v3 && has_df_payload && loaded_v3.df_ring_valid_from > hdr.pos) {
        return false;
    }
    if (mtp_loaded_ != has_mtp_payload) {
        return false;
    }
    if (has_mtp_payload && (saved_mtp_bits != mtp_kv_bits_)) {
        return false;
    }
    if (dflash_loaded_ != has_df_payload) {
        return false;
    }
    const size_t mtp_elem_div = (saved_mtp_bits == 16) ? 1ull : ((saved_mtp_bits == 8) ? 2ull : 4ull);
    const size_t mtp_kv_active = has_mtp_payload
        ? ((static_cast<size_t>(saved_mtp_pos) * num_kv_heads_ * head_dim_ * sizeof(uint16_t)) / mtp_elem_div)
        : 0;
    const size_t mtp_sb_active = (has_mtp_payload && mtp_is_q)
        ? (static_cast<size_t>(saved_mtp_pos) * num_kv_heads_ * (head_dim_ / 64) * 2 * sizeof(uint16_t))
        : 0;
    const size_t mtp_hid_bytes = has_mtp_payload ? (static_cast<size_t>(hidden_size_) * sizeof(float)) : 0;
    const size_t df_ring_sz = (has_df_payload && dflash_loaded_)
        ? (static_cast<size_t>(dflash_->config().num_kv_heads) * dflash_->config().sliding_window * dflash_->config().head_dim * sizeof(uint16_t))
        : 0;
    size_t expected_state = 0;
    for (int i = 0; i < num_layers_; ++i) {
        expected_state += layers_[i].is_linear ? (cs_bytes + ss_bytes) : (2 * kv_active + 2 * sb_active);
    }
    if (has_mtp_payload) expected_state += 2 * mtp_kv_active + 2 * mtp_sb_active + mtp_hid_bytes;
    if (has_df_payload && dflash_loaded_) expected_state += static_cast<size_t>(dflash_->config().num_layers) * 2 * df_ring_sz;
    if (expected_state != hdr.state_bytes) {
        return false;
    }

    // Ensure MTP/Quest buffers + fresh exclusive paged KV slots for restored hdr.pos
    const int need_cap = std::max<int>(
        static_cast<int>(hdr.pos),
        (has_mtp_payload && mtp_loaded_) ? static_cast<int>(saved_mtp_pos) : 0
    );
    ensure_kv_capacity(need_cap);
    kv_pool_.release_pages(active_kv_pages_);
    std::vector<RadixKvPool::CowCopyOp> load_cows;
    prepare_kv_write(0, static_cast<int>(hdr.pos), load_cows);
    kv_pool_.finish_cow_ops(load_cows);
    invalidate_ram_snapshots_from(0, 0);

    bool load_cb_error = false;
    @autoreleasepool {
        // Zero-copy mmap -> MTLBuffer when 16B-aligned (for uint4 vectorized qwen_kv_paged_transfer!), else aligned shared fallback
        id<MTLBuffer> stage = (data_off % 16u == 0u)
            ? [(id<MTLDevice>)ctx_.device() newBufferWithBytesNoCopy:mapped
                                                              length:map_len
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil]
            : nil;
        size_t base_off = data_off;
        if (!stage) {
            stage = ctx_.alloc_shared_uninit(hdr.state_bytes);
            std::memcpy([stage contents], base + data_off, hdr.state_bytes);
            base_off = 0;
        }

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx_.new_command_buffer();
        // Step 1: Blit 48 linear GDN layers + MTP KV/hid + DFlash rings
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t off = base_off;
        for (int i = 0; i < num_layers_; ++i) {
            if (layers_[i].is_linear) {
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)states_[i].conv_state destinationOffset:0 size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)states_[i].ssm_state destinationOffset:0 size:ss_bytes];
                off += ss_bytes;
            } else {
                off += 2 * kv_active + 2 * sb_active;
            }
        }
        if (has_mtp_payload && mtp_loaded_) {
            if (mtp_kv_active > 0) {
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)mtp_k_cache_ destinationOffset:0 size:mtp_kv_active];
                off += mtp_kv_active;
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)mtp_v_cache_ destinationOffset:0 size:mtp_kv_active];
                off += mtp_kv_active;
                if (mtp_sb_active > 0) {
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)mtp_k_sb_ destinationOffset:0 size:mtp_sb_active];
                    off += mtp_sb_active;
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)mtp_v_sb_ destinationOffset:0 size:mtp_sb_active];
                    off += mtp_sb_active;
                }
            }
            [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)buf_mtp_last_hid_ destinationOffset:0 size:mtp_hid_bytes];
            off += mtp_hid_bytes;
        }
        if (has_df_payload && dflash_loaded_) {
            for (int l = 0; l < dflash_->config().num_layers; ++l) {
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)df_k_cache_[l] destinationOffset:0 size:df_ring_sz];
                off += df_ring_sz;
                [blit copyFromBuffer:stage sourceOffset:off toBuffer:(id<MTLBuffer>)df_v_cache_[l] destinationOffset:0 size:df_ring_sz];
                off += df_ring_sz;
            }
        }
        [blit endEncoding];

        // Step 2: Unpack all 16 full-attention layers from contiguous .micache staging into paged COW slabs
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            KvPagedTransferParams tp{
                0u, hdr.pos, static_cast<uint32_t>(num_kv_heads_),
                static_cast<uint32_t>(head_dim_), static_cast<uint32_t>(kv_bits_), 1u, 0u, 0u
            };
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_kv_paged_transfer_];
            size_t koff = base_off;
            for (int i = 0; i < num_layers_; ++i) {
                if (layers_[i].is_linear) {
                    koff += cs_bytes + ss_bytes;
                } else {
                    const size_t k_off = koff;
                    const size_t v_off = k_off + kv_active;
                    const size_t ks_off = v_off + kv_active;
                    const size_t vs_off = ks_off + sb_active;
                    use_kv_slab_resources(enc, i, /*write=*/true);
                    [enc setBuffer:(id<MTLBuffer>)states_[i].buf_slab_table offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_kv_page_table_ offset:0 atIndex:1];
                    [enc setBuffer:stage offset:k_off atIndex:2];
                    [enc setBuffer:stage offset:v_off atIndex:3];
                    [enc setBuffer:(sb_active > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_active > 0 ? ks_off : 0u) atIndex:4];
                    [enc setBuffer:(sb_active > 0 ? stage : (id<MTLBuffer>)buf_dummy_) offset:(sb_active > 0 ? vs_off : 0u) atIndex:5];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(num_kv_heads_), hdr.pos, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    koff += 2 * kv_active + 2 * sb_active;
                }
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
            load_cb_error = true;
        }
    }
    if (load_cb_error) {
        reset();
        return false;
    }

    out_tokens.resize(hdr.pos);
    std::memcpy(out_tokens.data(), base + sizeof(PrefixCacheHeader), tok_bytes);
    out_image_hashes.resize(img_count);
    if (img_count > 0) {
        std::memcpy(out_image_hashes.data(), base + img_off, img_count * sizeof(uint64_t));
    }

    active_image_hashes_ = out_image_hashes;
    active_img_sig_ = out_image_hashes.empty() ? 0ull : RadixKvPool::hash_image_hashes(out_image_hashes);
    max_spec_tokens_ = 0;
    kv_pool_.commit_tokens(active_kv_pages_, 0, out_tokens.data(), static_cast<int>(hdr.pos), loaded_rope_delta, active_img_sig_);
    sync_page_table_gpu();

    pos_ = static_cast<int>(hdr.pos);
    rope_delta_ = loaded_rope_delta;
    gdn_sr_step_ = 0u;
    for (int i = 0; i < num_layers_; ++i) states_[i].quest_built_pages = 0;
    cur_mrope_buf_ = nil;
    cur_vis_count_ = 0;
    mtp_pos_ = (has_mtp_payload && mtp_loaded_) ? static_cast<int>(saved_mtp_pos) : 0;
    mtp_seeded_ = false;
    df_kv_len_ = (has_df_payload && dflash_loaded_) ? static_cast<int>(saved_mtp_pos) : 0;
    if (has_df_payload && dflash_loaded_) {
        const int min_valid = std::max(0, df_kv_len_ - dflash_->config().sliding_window);
        df_ring_valid_from_ = is_v3
            ? std::clamp(static_cast<int>(loaded_v3.df_ring_valid_from), min_valid, static_cast<int>(hdr.pos))
            : min_valid;
    } else {
        df_ring_valid_from_ = static_cast<int>(hdr.pos);
    }
    df_pending_commit_ = 0;
    df_pending_pos_ = 0;
    ++df_ring_epoch_;
    df_ring_max_written_ = df_kv_len_;
    df_suffix_pos_ = 0;
    df_suffix_len_ = 0;
    df_suffix_expect_anchor_ = -1;
    df_ema_acc_ = 0.25f;
    df_ema_d0_hit_ = 0.65f;
    df_ema_d0_pred_ = 0.65f;
    df_zero_streak_ = 0;
    df_throttle_skip_ = 0;
    prefill_cancelled_ = false;
    wide_hazard_est_.reset();
    m1_gate_.reset();
    temp_cal_.reset();
    last_bonus_entropy_ = -1.0f;
    turn_boundary_pending_ = false;
    last_suffix_src_pos_ = -1;
    last_suffix_from_sess_ = true;
    last_suffix_stale_steps_ = 0;
    wide_last_acc_ = 0;
    wide_inpaint_cooldown_ = 0;
    wide_miss_cooldown_ = 0;
    pending_sync_ = false;
    pending_replay_m_ = 0;
    pending_path_noncontig_ = false;
    pending_path_len_ = 0;
    rec_slot_ = 0;
    rec_slot_used_wy_[0] = false;
    rec_slot_used_wy_[1] = false;
    cur_tree_ = TreeParams{};
    last_t7_m_ = 0;
    last_t7_tree_ = false;
    last_m8_chosen_ = 0;
    last_m8_pad0_ = 1u;
    token_history_.clear();
    if (!seen_tok_mask_.empty()) {
        std::fill(seen_tok_mask_.begin(), seen_tok_mask_.end(), uint8_t(0));
    }
    if (buf_seen_tok_mask_ != nil) {
        std::memset([(id<MTLBuffer>)buf_seen_tok_mask_ contents], 0, static_cast<size_t>(vocab_size_));
    }
    suffix_cache_.begin_turn();
    reset_draft_row_map();
    token_history_.reserve(out_tokens.size() + 256);
    push_history_tokens_batch(out_tokens.data(), out_tokens.size(), /*deduplicate_suffix=*/true);
    turn_boundary_pending_ = true;
    draft_miss_mask_ = 0u;
    // Apply same frequency-aware draft vocab sizing to restored tokens
    draft_vocab_size_ = std::min<uint32_t>(FAST_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
    if (out_tokens.size() >= 4) {
        int n_reg = 0, n_gt32 = 0, n_gt64 = 0, n_gt152 = 0;
        for (int tk : out_tokens) {
            if (tk < 0 || static_cast<uint32_t>(tk) >= special_tok_lo_) continue;
            ++n_reg;
            if (tk >= static_cast<int>(FAST_DRAFT_VOCAB)) ++n_gt32;
            if (tk >= static_cast<int>(MED_DRAFT_VOCAB))  ++n_gt64;
            if (tk >= static_cast<int>(HI_DRAFT_VOCAB))   ++n_gt152;
        }
        const int thresh_mul = (n_reg >= 16) ? 10 : 4;
        if (n_reg >= 3) {
            if (n_gt152 * thresh_mul > n_reg) draft_vocab_size_ = static_cast<uint32_t>(vocab_size_);
            else if (n_gt64 * thresh_mul > n_reg) draft_vocab_size_ = std::min<uint32_t>(HI_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
            else if (n_gt32 * thresh_mul > n_reg) draft_vocab_size_ = std::min<uint32_t>(MED_DRAFT_VOCAB, static_cast<uint32_t>(vocab_size_));
        }
    }
    if (draft_vocab_size_ == MED_DRAFT_VOCAB) {
        rebuild_draft_row_map_for_vocab(draft_vocab_size_);
    }
    return true;
}

} // namespace mi
