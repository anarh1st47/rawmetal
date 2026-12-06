#import <Foundation/Foundation.h>

#include "ane_builder.hpp"
#include "gguf_loader.hpp"
#include "flashnext.hpp"
#include "gemma4.hpp"
#include "qwen35_universal.hpp"
#include "universal_llm.hpp"
#include "inkling2.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "moe_pager.hpp"
#include "ollama_loader.hpp"
#include "prefix_cache.hpp"
#include "qwen38.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <malloc/malloc.h>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace mi;

#ifndef RAWMETAL_VERSION
#define RAWMETAL_VERSION "0.9.0-beta"
#endif

static void print_usage() {
    std::fprintf(stderr,
        "rawmetal " RAWMETAL_VERSION " - Zero-overhead C++20/Metal/ANE inference engine for Apple Silicon\n\n"
        "Usage:\n"
        "  rawmetal run       --model <dir> --prompt <text> [options]\n"
        "  rawmetal chat      --model <dir> [options]\n"
        "  rawmetal bench     --model <dir> [--prompt-tokens N] [--gen-tokens N] [--prompt <text> | --synthetic] [options]\n"
        "  rawmetal verify    --model <dir> --tokens 1,2,3 [--top 10]\n"
        "  rawmetal eval-ppl  --model <dir> --tokens-file <path> [--prefix-len 256] [--save-ref <file> | --eval-ref <file>]\n"
        "  rawmetal serve     [--model [alias=]<path>]... [--scan <dir>] [--lazy] [--host 127.0.0.1] [--port 8089] [options]\n"
        "  rawmetal models    [--scan <dir>]\n"
        "  rawmetal build-ane --model <dir> [--out <dir>] [--format auto|hf4|lut4|nf4] [--ane-rows 64|256|32] [--ane-layout conv4d|linear2d] [--layers all|0-63] [--workers N]\n"
        "  rawmetal --version\n\n"
        "Options:\n"
        "  --max-tokens N         Max tokens to generate (default: 256 for run, 2048 for chat)\n"
        "  --max-seq N            KV cache capacity for full-attention layers (default: 8192; serve auto: 32768 on >=32GB, 16384 on >=16GB)\n"
        "  --kv-bits N            Full-attention KV cache precision: 16|8|4 (default: 8)\n"
        "  --sparse-kv-budget N   Optional Quest query-aware block-sparse decode budget (0 = exact dense, e.g. 8192 or 12288)\n"
        "  --temp T               Sampling temperature, 0 = greedy (default: 0.0)\n"
        "  --top-k K              Top-k cutoff (default: 20)\n"
        "  --top-p P              Nucleus top-p (default: 0.95)\n"
        "  --presence-penalty P   Presence penalty (default: 0.0)\n"
        "  --seed N               RNG seed for stochastic sampling (default: 42)\n"
        "  --effort LEVEL         Reasoning effort: none|minimal|low|medium|high|xhigh (default: none)\n"
        "  --system TEXT          System prompt\n"
        "  --image PATH|URL       Attach image(s) to prompt in run mode (repeatable; Vision models)\n"
        "  --mmproj PATH          Explicit GGUF vision projector (*mmproj*.gguf; auto-detected by default)\n"
        "  --raw                  Skip chat template, tokenize prompt directly\n"
        "  --synthetic            Use uniform random token IDs in bench mode (opt-in legacy synthetic prompt)\n"
        "  --mtp MODE             MTP speculative decoding: auto|off|<path> (default: auto)\n"
        "  --mtp-depth N          Number of speculative draft tokens per round (default: auto [5 Qwen, 3 Inkling])\n"
        "  --dflash [DIR]         DFlash 2 speculative drafter: auto|off|<dir> (default: auto; falls back to MTP)\n"
        "  --no-dflash            Disable DFlash 2 speculative drafter (use built-in MTP)\n"
        "  --no-pld               Disable suffix-cache & Wide-DAG prompt-lookup speculative drafting\n"
        "  --ollama-cache         Build/use persistent zero-copy mmap Q4 cache (~/.cache/rawmetal/ollama-q4) for ollama:// models\n"
        "  --no-ollama-cache      Disable reading or writing the Ollama mmap Q4 cache\n"
        "  --expert-cache-gb X    Strata-style SSD MoE expert cache budget in GiB: auto|0|N (default: auto)\n"
        "  --expert-pack          Build/use contiguous 4KiB-aligned .rawmetal_experts file for single-pread NVMe streaming\n"
        "  --suffix-dir DIR       Index source/text directory into suffix cache for speculative drafting (repeatable)\n"
        "  --ane-models DIR       ANE MLP directory: auto|off|<dir> (default: auto; falls back to GPU-only)\n"
        "  --ane-tag TAG          ANE model tag (e.g. hf4, lut4, nf4; default: auto per chip gen)\n"
        "  --ane-rows N           ANE MLP batch rows per dispatch: 64|256|32 (default: auto-prefer unified r64-c4d when present)\n"
        "  --ane-layout MODE      ANE MLP tensor layout: conv4d|linear2d (default: conv4d for build-ane; alias: --ane-conv4d / --ane-linear2d)\n"
        "  --ane-share            Enable single-copy ANE-Share (default: on; auto-builds .mlmodelc natively in C++ if missing)\n"
        "  --no-ane-share         Disable single-copy ANE-Share and use SIP-safe CoreML ANE prefill (auto-enabled on >=36GB Macs when SIP is on; use --ane-models off for pure GPU)\n"
        "  --cache-dir DIR        Enable disk-backed prefix/state cache in DIR\n"
        "  --max-disk-cache-gb N  Disk prefix cache size cap in GiB (default: 6; 0 = unlimited)\n"
        "  --min-cache-tokens N   Minimum prompt/turn tokens before saving a .micache checkpoint to SSD (default: 1024)\n"
        "  --model-name ID        Model ID reported by HTTP server (default: basename of --model)\n"
        "  --lazy                 In serve mode, defer loading the first model until the first request arrives\n"
        "  --scan DIR             Extra directory to scan for local models (repeatable; works with models & serve)\n"
        "  --cors-origin ORIGIN   CORS Access-Control-Allow-Origin header in serve mode (default: '*'; empty to omit)\n"
        "  --no-keep-warm         Disable periodic idle GPU/ANE keep-warm pings in serve mode\n"
        "  --no-nvfp4-act         Inkling: skip NVFP4 activation rounding (faster, slight diff)\n"
    );
}

static std::string default_model_id(const std::string& model_dir) {
    return model_spec_display_name(model_dir);
}

static bool should_use_universal_qwen35(const std::string& dir, const Json& cfg) {
    if (const char* env = std::getenv("RAWMETAL_Q35_UNIVERSAL"); env && *env) {
        return std::atoi(env) != 0;
    }
    if (is_ollama_model_spec(dir)) {
        return false;
    }
    if (is_gguf_model_spec(dir)) {
        try {
            GgufModelMeta meta = parse_gguf_model(dir);
            auto is_hi_prec = [](uint32_t t) {
                switch (static_cast<GgmlType>(t)) {
                    case GgmlType::F32:
                    case GgmlType::F16:
                    case GgmlType::BF16:
                    case GgmlType::Q8_0:
                    case GgmlType::Q6_K:
                    case GgmlType::Q5_K:
                    case GgmlType::Q5_0:
                    case GgmlType::Q5_1:
                        return true;
                    default:
                        return false;
                }
            };
            // Inspect bulk FFN/MoE gate weight in layer 0 (in Q4_K_M, small norms/in_proj_a/qkv may be F32/Q6_K
            // while bulk weights are Q4_K — keep Q4-class GGUFs on tuned/ANE Qwen38Model, route Q5/Q6/Q8/F16/BF16 natively).
            for (const char* probe : {"model.layers.0.mlp.switch_mlp.gate_proj",
                                      "model.layers.0.mlp.gate_proj"}) {
                auto it = meta.by_canonical.find(probe);
                if (it != meta.by_canonical.end()) {
                    return is_hi_prec(meta.tensors[it->second].ggml_type);
                }
            }
            for (const auto& t : meta.tensors) {
                if (t.dims.size() < 2) continue;
                if (t.canonical_name.find("layers.0.") == std::string::npos) continue;
                return is_hi_prec(t.ggml_type);
            }
        } catch (...) {}
        return false;
    }
    const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                     : (cfg.contains("quantization_config") ? &cfg["quantization_config"] : nullptr);
    if (!qcfg || !qcfg->is_object()) {
        return true; // Unquantized HF/MLX BF16/F16/F32 safetensors
    }
    const int base_bits  = qcfg->contains("bits")       ? static_cast<int>((*qcfg)["bits"].as_int(4)) : 4;
    const int base_group = qcfg->contains("group_size") ? static_cast<int>((*qcfg)["group_size"].as_int(64)) : 64;
    if (base_bits != 4 || base_group != 64) {
        return true;
    }
    for (const auto& kv : qcfg->as_object()) {
        if (!kv.second.is_object()) continue;
        if (kv.first.rfind("vision_tower", 0) == 0 || kv.first.rfind("visual", 0) == 0 ||
            kv.first.rfind("model.visual", 0) == 0 || kv.first.rfind("mtp", 0) == 0) {
            continue;
        }
        const int b = kv.second.contains("bits")       ? static_cast<int>(kv.second["bits"].as_int(base_bits)) : base_bits;
        const int g = kv.second.contains("group_size") ? static_cast<int>(kv.second["group_size"].as_int(base_group)) : base_group;
        if (b != 4 || g != 64) {
            return true;
        }
    }
    return false;
}

static std::unique_ptr<Model> load_model(
    MetalContext& ctx, const std::string& dir, int max_seq, bool exact_nvfp4_act,
    const std::string& mtp_dir, int mtp_depth, bool enable_pld,
    const std::string& ane_models_dir, const std::string& ane_tag, int kv_bits, bool kv_bits_explicit,
    int ane_share_layers, bool ane_share_explicit, int sparse_kv_budget = 0,
    const std::string& dflash_dir = "", bool dflash_explicit = false, int ane_rows = 256,
    bool ane_conv4d = true
) {
    std::string cfg_path = resolve_model_file(dir, "config.json");
    if (cfg_path.empty()) throw std::runtime_error("config.json not found for model: " + dir);
    Json cfg = parse_json(read_file_to_string(cfg_path));
    std::string mtype = cfg["model_type"].as_string();
    if (mtype == "qwen3_5" || mtype == "qwen3_5_text" ||
        mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text") {
        if (should_use_universal_qwen35(dir, cfg)) {
            int q35_kv_bits = kv_bits_explicit ? kv_bits : 16;
            return std::make_unique<UniversalQwen35Model>(ctx, dir, max_seq, enable_pld, q35_kv_bits, mtp_dir, mtp_depth);
        }
        int q_depth = (mtp_depth > 0) ? mtp_depth : 5;
        return std::make_unique<Qwen38Model>(ctx, dir, max_seq, mtp_dir, q_depth, enable_pld, ane_models_dir, ane_tag,
                                             kv_bits, ane_share_layers, sparse_kv_budget, dflash_dir, ane_rows,
                                             ane_conv4d, ane_share_explicit);
    }
    if (mtype == "qwen4exp" || mtype == "qwen4_moe" || mtype == "qwen4_moe_text") {
        return std::make_unique<FlashNextModel>(ctx, dir, max_seq, dflash_dir, -1.0, enable_pld, mtp_dir, mtp_depth, ane_models_dir);
    }
    if (mtype == "gemma4" || mtype == "gemma4_text") {
        // Gemma 4 uses unscaled (1.0f) attention and 5/6 SWA ring buffers (tiny FP16 KV: 0.35-1.42 GiB);
        // default to FP16 KV when --kv-bits was not explicitly requested (matches llama.cpp & avoids Q8_0 KV drift).
        int g4_kv_bits = kv_bits_explicit ? kv_bits : 16;
        return std::make_unique<Gemma4Model>(ctx, dir, max_seq, g4_kv_bits, enable_pld);
    }
    if (mtype == "inkling2_loop" || mtype == "inkling2_loop_text") {
        std::vector<std::string> ignored;
        if (kv_bits_explicit && kv_bits != 16) ignored.push_back("--kv-bits");
        if (dflash_explicit && !dflash_dir.empty() && dflash_dir != "off" && dflash_dir != "none") ignored.push_back("--dflash");
        if (ane_share_explicit && ane_share_layers > 0) ignored.push_back("--ane-share");
        if (ane_models_dir != "auto" && ane_models_dir != "off" && ane_models_dir != "none") ignored.push_back("--ane-models");
        if (sparse_kv_budget > 0) ignored.push_back("--sparse-kv-budget");
        if (!ignored.empty()) {
            std::fprintf(stderr, "[rawmetal] Warning: Inkling2 ignores Qwen-only options:");
            for (const auto& f : ignored) std::fprintf(stderr, " %s", f.c_str());
            std::fprintf(stderr, "\n");
        }
        int i_depth = (mtp_depth > 0) ? mtp_depth : 3;
        return std::make_unique<Inkling2Model>(ctx, dir, max_seq, exact_nvfp4_act, mtp_dir, i_depth);
    }
    if (is_universal_llm_arch(mtype)) {
        int u_kv_bits = kv_bits_explicit ? kv_bits : 16;
        return std::make_unique<UniversalLLM>(ctx, dir, max_seq, enable_pld, u_kv_bits);
    }
    throw std::runtime_error(
        "Unsupported model_type '" + mtype + "' in config.json.\n"
        "Supported architectures: gemma4, gemma2/gemma3, qwen4exp/qwen4_moe, qwen3_5/qwen3_5_moe, llama/llama4, qwen2/qwen3, mistral/mixtral, deepseek_v2/v3, glm4/glm4_moe, inkling2_loop.\n"
        "Run 'rawmetal models' to discover compatible local models.");
}

static bool is_eos_token(int tok, const std::vector<int>& eos_ids) {
    for (int e : eos_ids) if (tok == e) return true;
    return false;
}

static int parse_strict_int(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("Invalid integer for " + flag + ": empty");
    size_t pos = 0;
    int v = std::stoi(s, &pos);
    if (pos != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
    return v;
}

static uint64_t parse_strict_u64(const std::string& s, const std::string& flag) {
    if (s.empty() || s[0] == '-') throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
    size_t pos = 0;
    unsigned long long v = std::stoull(s, &pos);
    if (pos != s.size()) throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
    return static_cast<uint64_t>(v);
}

static float parse_strict_float(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("Invalid float for " + flag + ": empty");
    size_t pos = 0;
    float v = std::stof(s, &pos);
    if (pos != s.size() || !std::isfinite(v)) throw std::runtime_error("Invalid float for " + flag + ": " + s);
    return v;
}

static std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        if (b > a) out.push_back(parse_strict_int(item.substr(a, b - a), "--tokens"));
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") {
        print_usage();
        return 0;
    }
    if (cmd == "-V" || cmd == "-v" || cmd == "--version" || cmd == "version") {
        std::printf("rawmetal %s (macOS arm64, Apache-2.0)\n", RAWMETAL_VERSION);
        return 0;
    }

    std::string model_dir;
    std::vector<std::string> raw_model_specs;
    bool serve_lazy = false;
    std::string prompt;
    std::string system_prompt;
    std::string effort = "none";
    std::string host = "127.0.0.1";
    std::string tokens_csv;
    std::string tokens_file;
    std::string save_ref_path;
    std::string eval_ref_path;
    std::string mtp_dir = "auto";
    std::string dflash_dir = "auto";
    bool mtp_explicit = false;
    bool dflash_explicit = false;
    std::string ane_models_dir = "auto";
    std::string ane_tag = "auto";
    std::string ane_out_dir;
    std::string ane_format = "auto";
    std::string ane_layers_spec = "all";
    float ane_alpha = 0.85f;
    int ane_rows = 256;
    bool ane_rows_explicit = false;
    bool ane_conv4d = true;
    bool ane_conv4d_explicit = false;
    int ane_workers = 0; // 0 = auto min(12, hardware_concurrency)
    bool ane_mse_clip = true;
    std::string cache_dir;
    std::string model_name;
    std::string cors_origin = "*";
    bool enable_keep_warm = true;
    int max_disk_cache_gb = 6;
    int min_disk_cache_tokens = 1024;
    std::vector<std::string> suffix_dirs;
    std::vector<std::string> scan_dirs;
    std::vector<std::string> image_paths;
    std::string mmproj_path;
    int mtp_depth = 0; // 0 = auto per arch (5 Qwen, 3 Inkling)
    int port = 8089;
    int max_tokens = 256;
    bool max_tokens_explicit = false;
    int max_seq = 8192;
    bool max_seq_explicit = false;
    int kv_bits = 8;
    bool kv_bits_explicit = false;
    int ane_share_layers = 64;
    bool ane_share_explicit = false;
    int sparse_kv_budget = 0;
    int prompt_tokens_bench = 128;
    bool prompt_tokens_bench_explicit = false;
    bool bench_synthetic = false;
    int gen_tokens_bench = 64;
    int top_verify = 10;
    int eval_prefix_len = 256;
    bool raw_prompt = false;
    bool exact_nvfp4_act = true;
    bool enable_pld = true;
    SamplerConfig sc;

    if (cmd != "run" && cmd != "chat" && cmd != "bench" && cmd != "verify" &&
        cmd != "eval-ppl" && cmd != "serve" && cmd != "build-ane" && cmd != "models") {
        std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        print_usage();
        return 1;
    }

    try {
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "--model" || a == "-m") {
                std::string v = next();
                raw_model_specs.push_back(v);
                model_dir = v;
            }
            else if (a == "--lazy") serve_lazy = true;
            else if (a == "--prompt" || a == "-p") prompt = next();
            else if (a == "--system") system_prompt = next();
            else if (a == "--max-tokens" || a == "-n") { max_tokens = parse_strict_int(next(), a); max_tokens_explicit = true; }
            else if (a == "--max-seq") { max_seq = parse_strict_int(next(), a); max_seq_explicit = true; }
            else if (a == "--kv-bits") { kv_bits = parse_strict_int(next(), a); kv_bits_explicit = true; }
            else if (a == "--temp") sc.temperature = parse_strict_float(next(), a);
            else if (a == "--top-k") sc.top_k = parse_strict_int(next(), a);
            else if (a == "--top-p") sc.top_p = parse_strict_float(next(), a);
            else if (a == "--presence-penalty") sc.presence_penalty = parse_strict_float(next(), a);
            else if (a == "--seed") sc.seed = parse_strict_u64(next(), a);
            else if (a == "--effort") effort = next();
            else if (a == "--host") host = next();
            else if (a == "--port") port = parse_strict_int(next(), a);
            else if (a == "--tokens") tokens_csv = next();
            else if (a == "--tokens-file") tokens_file = next();
            else if (a == "--prefix-len") eval_prefix_len = parse_strict_int(next(), a);
            else if (a == "--save-ref") save_ref_path = next();
            else if (a == "--eval-ref") eval_ref_path = next();
            else if (a == "--top") top_verify = parse_strict_int(next(), a);
            else if (a == "--prompt-tokens") { prompt_tokens_bench = parse_strict_int(next(), a); prompt_tokens_bench_explicit = true; }
            else if (a == "--gen-tokens") gen_tokens_bench = parse_strict_int(next(), a);
            else if (a == "--synthetic") bench_synthetic = true;
            else if (a == "--mtp") { mtp_dir = next(); mtp_explicit = true; }
            else if (a == "--mtp-depth") mtp_depth = parse_strict_int(next(), a);
            else if (a == "--dflash") {
                if (i + 1 < argc && argv[i + 1][0] != '\0' && argv[i + 1][0] != '-') {
                    dflash_dir = argv[++i];
                } else {
                    dflash_dir = "auto";
                }
                dflash_explicit = true;
            }
            else if (a == "--no-dflash") { dflash_dir = "off"; dflash_explicit = true; }
            else if (a == "--no-pld") enable_pld = false;
            else if (a == "--ollama-cache") ::setenv("RAWMETAL_OLLAMA_CACHE", "1", 1);
            else if (a == "--no-ollama-cache") ::setenv("RAWMETAL_OLLAMA_CACHE", "0", 1);
            else if (a == "--expert-cache-gb") ::setenv("RAWMETAL_EXPERT_CACHE_GB", next().c_str(), 1);
            else if (a == "--expert-pack") ::setenv("RAWMETAL_EXPERT_PACK", "1", 1);
            else if (a == "--ane-models") ane_models_dir = next();
            else if (a == "--ane-tag") ane_tag = next();
            else if (a == "--ane-rows") { ane_rows = parse_strict_int(next(), a); ane_rows_explicit = true; }
            else if (a == "--ane-layout") {
                std::string lay = next();
                if (lay == "conv4d" || lay == "4d") { ane_conv4d = true; ane_conv4d_explicit = true; }
                else if (lay == "linear2d" || lay == "2d") { ane_conv4d = false; ane_conv4d_explicit = true; }
                else throw std::runtime_error("Invalid --ane-layout (expected conv4d or linear2d): " + lay);
            }
            else if (a == "--ane-conv4d") { ane_conv4d = true; ane_conv4d_explicit = true; }
            else if (a == "--ane-linear2d") { ane_conv4d = false; ane_conv4d_explicit = true; }
            else if (a == "--out") ane_out_dir = next();
            else if (a == "--format") ane_format = next();
            else if (a == "--layers") ane_layers_spec = next();
            else if (a == "--workers") ane_workers = parse_strict_int(next(), a);
            else if (a == "--alpha") ane_alpha = parse_strict_float(next(), a);
            else if (a == "--no-mse-clip") ane_mse_clip = false;
            else if (a == "--ane-share") { ane_share_layers = 64; ane_share_explicit = true; }
            else if (a == "--no-ane-share") { ane_share_layers = 0; ane_share_explicit = true; }
            else if (a == "--sparse-kv-budget") sparse_kv_budget = parse_strict_int(next(), a);
            else if (a == "--cache-dir") cache_dir = next();
            else if (a == "--max-disk-cache-gb") max_disk_cache_gb = parse_strict_int(next(), a);
            else if (a == "--min-cache-tokens") min_disk_cache_tokens = parse_strict_int(next(), a);
            else if (a == "--model-name") model_name = next();
            else if (a == "--cors-origin") cors_origin = next();
            else if (a == "--no-keep-warm") enable_keep_warm = false;
            else if (a == "--suffix-dir") suffix_dirs.push_back(next());
            else if (a == "--scan") scan_dirs.push_back(next());
            else if (a == "--image") image_paths.push_back(next());
            else if (a == "--mmproj") { mmproj_path = next(); ::setenv("RAWMETAL_MMPROJ", mmproj_path.c_str(), 1); }
            else if (a == "--raw") raw_prompt = true;
            else if (a == "--no-nvfp4-act") exact_nvfp4_act = false;
            else {
                std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
                return 1;
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Argument error: %s\n", ex.what());
        return 1;
    }

    if (cmd == "chat" && !max_tokens_explicit) {
        max_tokens = 2048;
    }

    if (mtp_explicit && !dflash_explicit && mtp_dir != "off" && mtp_dir != "none") {
        dflash_dir = "off";
    }

    struct DiscoveredModel {
        std::string label;
        std::string spec;
        std::string format;
        std::string arch;
        double size_gb = 0.0;
        double shard0_gb = 0.0;
        bool supported = false;
        bool is_moe = false;
        bool has_mtp = false;
        bool is_mtp_sidecar = false;
        bool ane_cached = false;
        bool q4_cached = false;
        std::string status;
        std::string launch_cmd;
    };

    auto parse_model_alias_spec = [](const std::string& raw, std::string& out_alias, std::string& out_spec) -> bool {
        size_t eq = raw.find('=');
        if (eq != std::string::npos && eq > 0 && eq + 1 < raw.size()) {
            std::string left = raw.substr(0, eq);
            if (left.find('/') == std::string::npos &&
                left.find(':') == std::string::npos &&
                left.find('\\') == std::string::npos) {
                out_alias = std::move(left);
                out_spec = raw.substr(eq + 1);
                return true;
            }
        }
        out_alias.clear();
        out_spec = raw;
        return false;
    };

    auto discover_local_models = [&](MetalContext& mctx, double* out_ws_gb = nullptr, double* out_safe_gb = nullptr) {
        namespace fs = std::filesystem;
        const size_t max_ws = mctx.recommended_max_working_set_size();
        const double ws_gb = (max_ws > 0) ? (static_cast<double>(max_ws) / (1024.0 * 1024.0 * 1024.0)) : 32.0;
        const double safe_gb = (max_ws > 0) ? (ws_gb * 0.78) : 24.0;
        if (out_ws_gb) *out_ws_gb = ws_gb;
        if (out_safe_gb) *out_safe_gb = safe_gb;

        std::vector<DiscoveredModel> found;
        std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
        std::string cache_root = std::getenv("RAWMETAL_CACHE_DIR") ? std::getenv("RAWMETAL_CACHE_DIR")
                                                                  : (home.empty() ? "" : (home + "/.cache/rawmetal"));
        auto has_ane_cache = [&](const std::string& disp) -> bool {
            if (cache_root.empty()) return false;
            std::error_code ec;
            std::string ane_dir = cache_root + "/ane";
            if (!fs::is_directory(ane_dir, ec)) return false;
            for (const auto& e : fs::directory_iterator(ane_dir, ec)) {
                std::string fn = e.path().filename().string();
                if (fn.rfind(disp + "-", 0) == 0 && fs::is_directory(e.path(), ec)) return true;
            }
            return false;
        };

        auto classify_supported = [&](DiscoveredModel& dm, const std::string& disp, bool is_ollama_mlx) {
            dm.ane_cached = !dm.is_moe && has_ane_cache(disp);
            if (dm.is_mtp_sidecar) {
                dm.status = "MTP sidecar (use with --mtp)";
                return;
            }
            if (!dm.supported) {
                dm.status = "unsupported (" + (dm.arch.empty() ? "unknown" : dm.arch) + ")";
                return;
            }
            if (dm.arch == "gemma4" || dm.arch == "gemma4_text") {
                if (dm.size_gb + 2.0 <= ws_gb) {
                    dm.status = dm.is_moe ? "READY (Gemma4 MoE ZeroCopy-mmap)" : "READY (Gemma4 Dense ZeroCopy-mmap)";
                    dm.launch_cmd = "rawmetal chat --model " + dm.spec;
                } else {
                    dm.status = "TOO LARGE (> GPU working set)";
                }
            } else if (dm.arch == "qwen4exp" || dm.arch == "qwen4_moe" || dm.arch == "qwen4_moe_text") {
                const double w_gb = (dm.shard0_gb > 0.0) ? dm.shard0_gb : dm.size_gb;
                if (w_gb + 2.0 <= ws_gb) {
                    dm.status = "READY (FlashNext ZeroCopy-mmap + DFlash2)";
                    dm.launch_cmd = "rawmetal chat --model " + dm.spec + " --dflash auto";
                } else {
                    double arena_gb = std::max(2.0, safe_gb - 6.0);
                    char sb[96];
                    std::snprintf(sb, sizeof(sb), "READY (FlashNext SSD-Stream, %.0f GiB arena)", arena_gb);
                    dm.status = sb;
                    dm.launch_cmd = "rawmetal chat --model " + dm.spec + " --expert-cache-gb auto --dflash auto";
                }
            } else if (is_universal_llm_arch(dm.arch)) {
                if (dm.is_moe && dm.size_gb + 3.0 > safe_gb) {
                    double arena_gb = std::max(2.0, safe_gb - 4.0);
                    char sb[96];
                    std::snprintf(sb, sizeof(sb), "READY (UniversalLLM SSD-Stream, %.0f GiB arena)", arena_gb);
                    dm.status = sb;
                    dm.launch_cmd = "rawmetal chat --model " + dm.spec + " --expert-cache-gb auto";
                } else if (dm.size_gb + 2.0 <= ws_gb) {
                    dm.status = dm.is_moe ? "READY (UniversalLLM MoE ZeroCopy-mmap)" : "READY (UniversalLLM ZeroCopy-mmap)";
                    dm.launch_cmd = "rawmetal chat --model " + dm.spec;
                } else {
                    dm.status = "TOO LARGE (> GPU working set)";
                }
            } else if (dm.is_moe) {
                if (dm.size_gb + 3.5 <= safe_gb) {
                    dm.status = dm.has_mtp ? "READY (MoE RAM + MTP)" : "READY (MoE RAM)";
                    dm.launch_cmd = "rawmetal chat --model " + dm.spec;
                } else {
                    double arena_gb = std::max(2.0, safe_gb - 4.0);
                    char sb[64];
                    std::snprintf(sb, sizeof(sb), "READY (MoE SSD-Stream, %.0f GiB arena)", arena_gb);
                    dm.status = sb;
                    dm.launch_cmd = "rawmetal chat --model " + dm.spec + " --expert-cache-gb auto";
                }
            } else {
                if (dm.size_gb + 2.5 <= safe_gb) {
                    dm.status = dm.ane_cached ? "READY (GPU+ANE cached)" : "READY (GPU+ANE)";
                    if (dm.has_mtp) dm.status += " + MTP";
                    dm.launch_cmd = "rawmetal chat --model " + dm.spec + " --no-ane-share";
                    if (is_ollama_mlx) dm.launch_cmd += " --ollama-cache";
                } else {
                    dm.status = "TOO LARGE (dense > RAM)";
                }
            }
        };

        // 1. Scan local Ollama manifests (~/.ollama/models/manifests)
        if (!home.empty()) {
            std::string mroot = home + "/.ollama/models/manifests";
            std::error_code ec;
            if (fs::is_directory(mroot, ec)) {
                for (const auto& entry : fs::recursive_directory_iterator(mroot, ec)) {
                    if (!entry.is_regular_file(ec)) continue;
                    fs::path rel = fs::relative(entry.path(), mroot, ec);
                    std::vector<std::string> parts;
                    for (const auto& p : rel) parts.push_back(p.string());
                    if (parts.size() < 3) continue;
                    std::string tag = parts.back();
                    std::string model = parts[parts.size() - 2];
                    std::string ns = parts[parts.size() - 3];
                    std::string spec = "ollama://" + ((ns == "library") ? model : (ns + "/" + model)) + ":" + tag;

                    DiscoveredModel dm;
                    dm.label = spec;
                    dm.spec = spec;
                    if (is_gguf_model_spec(spec)) {
                        GgufQuickInfo qi = peek_gguf_model_info(spec);
                        dm.format = "Ollama-GGUF";
                        dm.arch = qi.arch;
                        dm.size_gb = static_cast<double>(qi.total_bytes) / (1024.0 * 1024.0 * 1024.0);
                        dm.shard0_gb = static_cast<double>(qi.shard0_bytes) / (1024.0 * 1024.0 * 1024.0);
                        dm.supported = qi.supported;
                        dm.is_moe = qi.is_moe;
                        dm.has_mtp = (qi.nextn_layers > 0);
                        dm.is_mtp_sidecar = qi.is_mtp_sidecar;
                        classify_supported(dm, qi.display_name, false);
                    } else if (is_ollama_model_spec(spec)) {
                        try {
                            OllamaManifest om = parse_ollama_manifest(spec);
                            dm.format = "Ollama-MLX";
                            dm.size_gb = static_cast<double>(om.total_tensor_bytes) / (1024.0 * 1024.0 * 1024.0);
                            auto cit = om.json_blobs.find("config.json");
                            if (cit != om.json_blobs.end() && !cit->second.empty()) {
                                Json cfg = parse_json(read_file_to_string(cit->second));
                                dm.arch = cfg["model_type"].as_string();
                                const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
                                dm.is_moe = (tc["num_experts"].as_int(0) > 0 || dm.arch.find("moe") != std::string::npos);
                                dm.has_mtp = (tc["mtp_num_hidden_layers"].as_int(0) > 0);
                                dm.supported = (dm.arch == "qwen3_5" || dm.arch == "qwen3_5_text" ||
                                                dm.arch == "qwen3_5_moe" || dm.arch == "qwen3_5_moe_text" ||
                                                dm.arch == "inkling2_loop" || dm.arch == "inkling2_loop_text");
                            }
                            classify_supported(dm, om.display_name, true);
                        } catch (...) {
                            dm.format = "Ollama";
                            dm.status = "unreadable manifest";
                        }
                    } else {
                        continue;
                    }
                    found.push_back(std::move(dm));
                }
            }
        }

        // 2. Scan HuggingFace cache (~/.cache/huggingface/hub) + user --scan dirs
        auto inspect_dir = [&](const fs::path& d) {
            std::error_code ec;
            if (!fs::is_directory(d, ec)) return;
            std::string cfg_p = (d / "config.json").string();
            bool has_st = false;
            uint64_t total_b = 0;
            for (const auto& f : fs::directory_iterator(d, ec)) {
                if (!f.is_regular_file(ec)) continue;
                std::string ext = f.path().extension().string();
                if (ext == ".safetensors") { has_st = true; total_b += fs::file_size(f.path(), ec); }
                else if (ext == ".gguf") {
                    const std::string stem = f.path().stem().string();
                    const size_t of_pos = stem.rfind("-of-");
                    if (of_pos != std::string::npos && of_pos >= 6 && stem.size() == of_pos + 9 &&
                        stem[of_pos - 6] == '-' && stem.substr(of_pos - 5, 5) != "00001") {
                        continue;
                    }
                    GgufQuickInfo qi = peek_gguf_model_info(f.path().string());
                    if (qi.valid) {
                        DiscoveredModel dm;
                        dm.label = f.path().filename().string();
                        dm.spec = f.path().string();
                        dm.format = "GGUF";
                        dm.arch = qi.arch;
                        dm.size_gb = static_cast<double>(qi.total_bytes) / (1024.0 * 1024.0 * 1024.0);
                        dm.shard0_gb = static_cast<double>(qi.shard0_bytes) / (1024.0 * 1024.0 * 1024.0);
                        dm.supported = qi.supported;
                        dm.is_moe = qi.is_moe;
                        dm.has_mtp = (qi.nextn_layers > 0);
                        dm.is_mtp_sidecar = qi.is_mtp_sidecar;
                        classify_supported(dm, qi.display_name, false);
                        found.push_back(std::move(dm));
                    }
                }
            }
            if (has_st && fs::is_regular_file(cfg_p, ec)) {
                try {
                    Json cfg = parse_json(read_file_to_string(cfg_p));
                    DiscoveredModel dm;
                    dm.spec = d.string();
                    dm.label = d.filename().string();
                    const std::string sp_str = d.string();
                    size_t mp = sp_str.find("models--");
                    if (mp != std::string::npos) {
                        size_t se = sp_str.find("/snapshots/", mp);
                        std::string slug = sp_str.substr(mp + 8u, (se != std::string::npos) ? (se - mp - 8u) : std::string::npos);
                        for (size_t k = slug.find("--"); k != std::string::npos; k = slug.find("--", k)) {
                            slug.replace(k, 2, "/");
                        }
                        dm.label = "hf:" + slug;
                    }
                    dm.format = "MLX/Safetensors";
                    dm.arch = cfg["model_type"].as_string();
                    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
                    dm.size_gb = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
                    dm.is_moe = (tc["num_experts"].as_int(0) > 0 || dm.arch.find("moe") != std::string::npos);
                    dm.has_mtp = (tc["mtp_num_hidden_layers"].as_int(0) > 0);
                    dm.supported = (dm.arch == "qwen3_5" || dm.arch == "qwen3_5_text" ||
                                    dm.arch == "qwen3_5_moe" || dm.arch == "qwen3_5_moe_text" ||
                                    dm.arch == "qwen4_moe" || dm.arch == "qwen4_moe_text" ||
                                    dm.arch == "gemma4" || dm.arch == "gemma4_text" ||
                                    dm.arch == "inkling2_loop" || dm.arch == "inkling2_loop_text" ||
                                    is_universal_llm_arch(dm.arch));
                    classify_supported(dm, d.filename().string(), false);
                    found.push_back(std::move(dm));
                } catch (...) {}
            }
        };

        if (!home.empty()) {
            std::string hf_root = home + "/.cache/huggingface/hub";
            std::error_code ec;
            if (fs::is_directory(hf_root, ec)) {
                for (const auto& entry : fs::directory_iterator(hf_root, ec)) {
                    if (!entry.is_directory(ec)) continue;
                    fs::path snaps = entry.path() / "snapshots";
                    if (fs::is_directory(snaps, ec)) {
                        for (const auto& sn : fs::directory_iterator(snaps, ec)) {
                            inspect_dir(sn.path());
                        }
                    }
                }
            }
        }
        std::function<void(const fs::path&, int)> scan_tree = [&](const fs::path& d, int depth) {
            inspect_dir(d);
            if (depth <= 0) return;
            std::error_code ec;
            if (!fs::is_directory(d, ec)) return;
            for (const auto& sub : fs::directory_iterator(d, ec)) {
                if (!sub.is_directory(ec)) continue;
                const std::string fn = sub.path().filename().string();
                if (!fn.empty() && fn[0] == '.') continue;
                scan_tree(sub.path(), depth - 1);
            }
        };
        for (const auto& sd : scan_dirs) {
            scan_tree(sd, 3);
        }

        std::sort(found.begin(), found.end(), [](const DiscoveredModel& a, const DiscoveredModel& b) {
            if (a.supported != b.supported) return a.supported > b.supported;
            return a.size_gb > b.size_gb;
        });
        return found;
    };

    if (cmd == "models") {
        @autoreleasepool {
            MetalContext ctx;
            double ws_gb = 0.0, safe_gb = 0.0;
            auto found = discover_local_models(ctx, &ws_gb, &safe_gb);
            std::printf("[rawmetal] Hardware: %s | max working set %.1f GiB | safe RAM budget %.1f GiB\n\n",
                        ctx.device_name().c_str(), ws_gb, safe_gb);

            std::printf("%-48s  %-15s  %7s  %-12s  %s\n", "MODEL", "FORMAT", "SIZE", "ARCH", "STATUS");
            std::printf("%s\n", std::string(118, '-').c_str());
            for (const auto& dm : found) {
                std::printf("%-48s  %-15s  %5.1fGB  %-12s  %s\n",
                            dm.label.c_str(), dm.format.c_str(), dm.size_gb,
                            dm.arch.empty() ? "?" : dm.arch.c_str(),
                            dm.status.c_str());
            }
            std::printf("\nRecommended launch commands:\n");
            for (const auto& dm : found) {
                if (!dm.launch_cmd.empty()) {
                    std::printf("  %s\n", dm.launch_cmd.c_str());
                }
            }
            return 0;
        }
    }

    const bool multi_model_serve = (cmd == "serve") &&
        (raw_model_specs.empty() || raw_model_specs.size() > 1 || !scan_dirs.empty() || serve_lazy);

    if (!multi_model_serve) {
        if (raw_model_specs.size() == 1) {
            std::string al, sp;
            if (parse_model_alias_spec(raw_model_specs[0], al, sp)) {
                model_dir = sp;
                if (model_name.empty()) model_name = al;
            }
        }
        if (model_dir.empty()) {
            std::fprintf(stderr, "Error: --model <dir> is required.\n");
            return 1;
        }
    }
    if (cmd == "serve" && !max_seq_explicit) {
        uint64_t mem_bytes = 0;
        size_t sz = sizeof(mem_bytes);
        if (sysctlbyname("hw.memsize", &mem_bytes, &sz, nullptr, 0) == 0) {
            const double mem_gib = static_cast<double>(mem_bytes) / (1024.0 * 1024.0 * 1024.0);
            if (mem_gib >= 31.5) max_seq = 32768;
            else if (mem_gib >= 15.5) max_seq = 16384;
        }
        std::fprintf(stderr, "[rawmetal] serve: auto --max-seq %d (override with --max-seq N)\n", max_seq);
    }
    if (max_seq <= 0) {
        std::fprintf(stderr, "Error: --max-seq must be > 0 (got %d).\n", max_seq);
        return 1;
    }
    if (max_tokens < 0) {
        std::fprintf(stderr, "Error: --max-tokens must be >= 0 (got %d).\n", max_tokens);
        return 1;
    }
    if (sc.temperature < 0.0f) {
        std::fprintf(stderr, "Error: --temp must be >= 0 (got %g).\n", sc.temperature);
        return 1;
    }
    if (sc.top_k < 0) {
        std::fprintf(stderr, "Error: --top-k must be >= 0 (got %d).\n", sc.top_k);
        return 1;
    }
    if (sc.top_p <= 0.0f || sc.top_p > 1.0f) {
        std::fprintf(stderr, "Error: --top-p must be in (0, 1] (got %g).\n", sc.top_p);
        return 1;
    }
    if (mtp_depth < 0) {
        std::fprintf(stderr, "Error: --mtp-depth must be >= 0 (got %d).\n", mtp_depth);
        return 1;
    }
    if (kv_bits != 16 && kv_bits != 8 && kv_bits != 4) {
        std::fprintf(stderr, "Error: --kv-bits must be 16, 8, or 4 (got %d).\n", kv_bits);
        return 1;
    }
    if (port < 1 || port > 65535) {
        std::fprintf(stderr, "Error: --port must be in 1..65535 (got %d).\n", port);
        return 1;
    }
    if (top_verify <= 0) {
        std::fprintf(stderr, "Error: --top must be > 0 (got %d).\n", top_verify);
        return 1;
    }
    if (prompt_tokens_bench <= 0 || gen_tokens_bench <= 0) {
        std::fprintf(stderr, "Error: --prompt-tokens and --gen-tokens must be > 0.\n");
        return 1;
    }
    if (eval_prefix_len <= 0) {
        std::fprintf(stderr, "Error: --prefix-len must be > 0 (got %d).\n", eval_prefix_len);
        return 1;
    }
    if (ane_workers < 0) {
        std::fprintf(stderr, "Error: --workers must be >= 0 (got %d).\n", ane_workers);
        return 1;
    }
    if (ane_rows <= 0 || (ane_rows % 16) != 0 || ane_rows > 512) {
        std::fprintf(stderr, "Error: --ane-rows must be a multiple of 16 in 16..512 (got %d).\n", ane_rows);
        return 1;
    }
    if (sparse_kv_budget < 0) {
        std::fprintf(stderr, "Error: --sparse-kv-budget must be >= 0 (got %d).\n", sparse_kv_budget);
        return 1;
    }
    if (max_disk_cache_gb < 0) {
        std::fprintf(stderr, "Error: --max-disk-cache-gb must be >= 0 (got %d).\n", max_disk_cache_gb);
        return 1;
    }
    if (min_disk_cache_tokens < 0) {
        std::fprintf(stderr, "Error: --min-cache-tokens must be >= 0 (got %d).\n", min_disk_cache_tokens);
        return 1;
    }
    if (cors_origin.find('\r') != std::string::npos || cors_origin.find('\n') != std::string::npos) {
        std::fprintf(stderr, "Error: --cors-origin must not contain CR or LF characters.\n");
        return 1;
    }
    // Canonicalize & validate --effort so uppercase values like "NONE" match tokenizer.mm's exact checks
    for (char& c : effort) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (effort == "off") effort = "none";
    if (effort != "none" && effort != "minimal" && effort != "low" &&
        effort != "medium" && effort != "high" && effort != "xhigh") {
        std::fprintf(stderr, "Error: invalid --effort \"%s\" (expected none|minimal|low|medium|high|xhigh).\n",
                     effort.c_str());
        return 1;
    }
    const uint64_t cache_max_bytes = static_cast<uint64_t>(max_disk_cache_gb) * 1024ull * 1024ull * 1024ull;

    if (multi_model_serve) {
        try {
            std::unique_ptr<MetalContext> shared_ctx;
            std::vector<ModelCatalogEntry> catalog;
            @autoreleasepool {
                shared_ctx = std::make_unique<MetalContext>();
                auto add_unique_alias = [](std::vector<std::string>& aliases, const std::string& al, const std::string& id) {
                    if (al.empty() || al == id) return;
                    if (std::find(aliases.begin(), aliases.end(), al) == aliases.end()) {
                        aliases.push_back(al);
                    }
                };
                auto canonical_gguf_id = [](const std::string& fn) -> std::string {
                    std::string s = fn;
                    if (s.size() > 5 && s.compare(s.size() - 5, 5, ".gguf") == 0) s.resize(s.size() - 5);
                    size_t of_pos = s.rfind("-of-");
                    if (of_pos != std::string::npos && of_pos >= 6 && s.size() == of_pos + 9 && s[of_pos - 6] == '-') {
                        s.resize(of_pos - 6);
                    }
                    return s;
                };
                auto make_unique_id = [&](std::string base) -> std::string {
                    if (base.empty()) base = "model";
                    auto exists = [&](const std::string& cand) {
                        for (const auto& e : catalog) if (e.id == cand) return true;
                        return false;
                    };
                    if (!exists(base)) return base;
                    for (int n = 2; ; ++n) {
                        std::string cand = base + "-" + std::to_string(n);
                        if (!exists(cand)) return cand;
                    }
                };

                // 1) Explicit --model [alias=]<spec> entries first (preserve CLI order)
                for (size_t idx = 0; idx < raw_model_specs.size(); ++idx) {
                    std::string al, sp;
                    parse_model_alias_spec(raw_model_specs[idx], al, sp);
                    ModelCatalogEntry e;
                    e.spec = sp;
                    if (!al.empty()) {
                        e.id = make_unique_id(al);
                    } else if (raw_model_specs.size() == 1 && !model_name.empty()) {
                        e.id = make_unique_id(model_name);
                    } else if (sp.rfind("ollama://", 0) == 0) {
                        e.id = make_unique_id(sp.substr(9));
                    } else {
                        std::filesystem::path p(sp);
                        std::string base = (p.extension() == ".gguf") ? canonical_gguf_id(p.filename().string()) : default_model_id(sp);
                        e.id = make_unique_id(base);
                    }
                    add_unique_alias(e.aliases, sp, e.id);
                    add_unique_alias(e.aliases, default_model_id(sp), e.id);
                    if (sp.rfind("ollama://", 0) == 0) {
                        std::string tail = sp.substr(9);
                        add_unique_alias(e.aliases, tail, e.id);
                        size_t sl = tail.rfind('/');
                        if (sl != std::string::npos) add_unique_alias(e.aliases, tail.substr(sl + 1), e.id);
                        if (tail.size() > 7 && tail.compare(tail.size() - 7, 7, ":latest") == 0) {
                            add_unique_alias(e.aliases, tail.substr(0, tail.size() - 7), e.id);
                        }
                    }
                    catalog.push_back(std::move(e));
                }

                // 2) Auto-discover local READY models when no --model was given OR --scan was passed
                if (raw_model_specs.empty() || !scan_dirs.empty()) {
                    auto discovered = discover_local_models(*shared_ctx);
                    for (const auto& dm : discovered) {
                        if (!dm.supported || dm.is_mtp_sidecar || dm.status.rfind("READY", 0) != 0) continue;
                        std::string base_id;
                        if (dm.spec.rfind("ollama://", 0) == 0) {
                            base_id = dm.spec.substr(9);
                        } else if (dm.format == "GGUF") {
                            base_id = canonical_gguf_id(dm.label);
                        } else {
                            base_id = dm.label;
                        }
                        // Merge aliases if already explicitly registered via --model
                        bool merged = false;
                        for (auto& ex : catalog) {
                            if (ex.spec == dm.spec) {
                                if (ex.arch.empty()) ex.arch = dm.arch;
                                if (ex.format.empty()) ex.format = dm.format;
                                add_unique_alias(ex.aliases, base_id, ex.id);
                                add_unique_alias(ex.aliases, dm.label, ex.id);
                                merged = true;
                                break;
                            }
                        }
                        if (merged) continue;

                        ModelCatalogEntry e;
                        e.id = make_unique_id(base_id);
                        e.spec = dm.spec;
                        e.arch = dm.arch;
                        e.format = dm.format;
                        add_unique_alias(e.aliases, dm.spec, e.id);
                        add_unique_alias(e.aliases, dm.label, e.id);
                        add_unique_alias(e.aliases, default_model_id(dm.spec), e.id);
                        if (dm.spec.rfind("ollama://", 0) == 0) {
                            std::string tail = dm.spec.substr(9);
                            size_t sl = tail.rfind('/');
                            if (sl != std::string::npos) add_unique_alias(e.aliases, tail.substr(sl + 1), e.id);
                            if (tail.size() > 7 && tail.compare(tail.size() - 7, 7, ":latest") == 0) {
                                add_unique_alias(e.aliases, tail.substr(0, tail.size() - 7), e.id);
                            }
                        }
                        catalog.push_back(std::move(e));
                    }
                }
            }

            if (catalog.empty()) {
                std::fprintf(stderr, "Error: no supported local models found. Pass --model <path> or --scan <dir>.\n");
                return 1;
            }

            std::fprintf(stderr,
                "[rawmetal] GPU: %s (Apple%d | ~%d cores | ~%.0f GB/s | max working set %.1f GB)\n",
                shared_ctx->device_name().c_str(),
                static_cast<int>(shared_ctx->gpu_tier()),
                shared_ctx->estimated_gpu_cores(),
                shared_ctx->estimated_bandwidth_gbs(),
                shared_ctx->recommended_max_working_set_size() / (1024.0 * 1024.0 * 1024.0));

            MetalContext* ctx_raw = shared_ctx.get();
            ModelLoaderFn loader_fn = [=](const ModelCatalogEntry& entry) -> LoadedModelBundle {
                std::string call_ane_dir = ane_models_dir;
                std::string call_ane_tag = ane_tag;
                int call_ane_rows = ane_rows;
                const std::string& mdir = entry.spec;

                @autoreleasepool {
                    // Release any Metal residency pins & cached malloc pages from the previously unloaded model
                    ctx_raw->clear_resident_allocations();
                    malloc_zone_pressure_relief(nullptr, 0);

                    auto tok_ptr = std::make_unique<Tokenizer>();
                    std::thread tok_thr;
                    std::exception_ptr tok_ex;
                    double tok_ms = 0.0;
                    bool tok_bg = false;
                    struct JoinGuard {
                        std::thread& t;
                        ~JoinGuard() { if (t.joinable()) t.join(); }
                    } jg{tok_thr};

                    std::string pre_arch;
                    try {
                        std::string cfg_path = resolve_model_file(mdir, "config.json");
                        if (!cfg_path.empty()) {
                            Json cfg = parse_json(read_file_to_string(cfg_path));
                            std::string mtype = cfg["model_type"].as_string();
                            if (mtype == "qwen3_5" || mtype == "qwen3_5_text" ||
                                mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text" ||
                                mtype == "qwen4exp" || mtype == "qwen4_moe" || mtype == "qwen4_moe_text") pre_arch = "qwen38";
                            else if (mtype == "gemma4" || mtype == "gemma4_text") pre_arch = "gemma4";
                            else if (mtype == "gemma3_text") pre_arch = "gemma3";
                            else if (mtype == "llama4_text") pre_arch = "llama4";
                            else if (mtype == "qwen2moe") pre_arch = "qwen2_moe";
                            else if (mtype == "qwen3moe") pre_arch = "qwen3_moe";
                            else if (mtype == "glm4moe") pre_arch = "glm4_moe";
                            else if (mtype == "deepseek2") pre_arch = "deepseek_v2";
                            else if (mtype == "inkling2_loop" || mtype == "inkling2_loop_text") pre_arch = "inkling2";
                            else if (is_universal_llm_arch(mtype)) pre_arch = mtype;
                        }
                    } catch (...) {}

                    if (!pre_arch.empty()) {
                        tok_bg = true;
                        Tokenizer* tk_raw = tok_ptr.get();
                        tok_thr = std::thread([tk_raw, &tok_ex, &tok_ms, mdir, pre_arch]() {
                            @autoreleasepool {
                                try {
                                    auto t0 = std::chrono::steady_clock::now();
                                    tk_raw->load(mdir, pre_arch);
                                    tok_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t0).count();
                                } catch (...) {
                                    tok_ex = std::current_exception();
                                }
                            }
                        });
                    }

                    auto mod_ptr = load_model(*ctx_raw, mdir, max_seq, exact_nvfp4_act, mtp_dir, mtp_depth, enable_pld,
                                              call_ane_dir, call_ane_tag, kv_bits, kv_bits_explicit,
                                              ane_share_layers, ane_share_explicit, sparse_kv_budget,
                                              dflash_dir, dflash_explicit, call_ane_rows, ane_conv4d);
                    if (tok_thr.joinable()) tok_thr.join();
                    if (tok_ex) std::rethrow_exception(tok_ex);
                    if (!tok_bg) {
                        auto t0 = std::chrono::steady_clock::now();
                        tok_ptr->load(mdir, mod_ptr->info().arch);
                        tok_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                    }
                    mod_ptr->init_suffix_delimiters(*tok_ptr);
                    const ModelInfo& mi_info = mod_ptr->info();
                    std::fprintf(stderr,
                        "[rawmetal] Model: %s (%s) | %s | layers=%d | weights=%.2f GB (mmap) | cache=%.2f GB | load=%.1f ms\n",
                        entry.id.c_str(), mi_info.arch.c_str(), mi_info.quant_desc.c_str(),
                        mi_info.num_layers,
                        mi_info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
                        mi_info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                        mi_info.load_time_ms);
                    malloc_zone_pressure_relief(nullptr, 0);
                    return LoadedModelBundle{std::move(mod_ptr), std::move(tok_ptr), entry.id};
                }
            };

            MultiModelServerConfig mm_cfg;
            mm_cfg.host = host;
            mm_cfg.port = port;
            mm_cfg.cache_dir = cache_dir;
            mm_cfg.cache_max_bytes = cache_max_bytes;
            mm_cfg.min_disk_cache_tokens = min_disk_cache_tokens;
            mm_cfg.enable_keep_warm = enable_keep_warm;
            mm_cfg.cors_origin = cors_origin;
            mm_cfg.catalog = std::move(catalog);
            mm_cfg.loader = loader_fn;

            LoadedModelBundle initial;
            // Preload first explicit --model at startup unless --lazy was specified;
            // zero-config `rawmetal serve` (no --model) starts lazy in <100ms.
            if (!serve_lazy && !raw_model_specs.empty()) {
                initial = loader_fn(mm_cfg.catalog.front());
            }
            run_multi_model_http_server(std::move(initial), mm_cfg);
            return 0;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "Fatal: %s\n", ex.what());
            return 1;
        }
    }

    if (cmd == "build-ane") {
        if (!ane_rows_explicit) ane_rows = default_ane_build_rows(); // 256 on M1-M3 (h13-h15), 64 on M4/M5+ (h16+)
        try {
            @autoreleasepool {
                AneBuildOptions bopt;
                bopt.model_dir = model_dir;
                bopt.out_dir = ane_out_dir;
                bopt.format = ane_format;
                bopt.tag = ane_tag;
                bopt.layers_spec = ane_layers_spec;
                bopt.alpha = ane_alpha;
                bopt.mse_clip = ane_mse_clip;
                bopt.rows = ane_rows;
                bopt.conv4d = ane_conv4d;
                bopt.workers = ane_workers;
                AneBuildResult r = build_ane_mlps_native(bopt);
                if (!r.ok) {
                    std::fprintf(stderr, "Error: %s\n", r.error.c_str());
                    return 1;
                }
                return 0;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "Fatal: %s\n", ex.what());
            return 1;
        }
    }

    try {
        // Unified r64-c4d auto-default & optional --ane-conv4d auto-build (inside try/catch + @autoreleasepool
        // AFTER subcommand validation so Obj-C build objects drain cleanly and invalid cmds never build ANE!)
        @autoreleasepool {
            auto is_dir_safe = [](const std::string& p) {
                std::error_code ec;
                return std::filesystem::is_directory(p, ec) && !ec;
            };
            // When an explicit --ane-models <dir> is given with --ane-tag auto, adopt an already-built
            // L0_mlp_p0_<tag>.mlmodelc pack in <dir> (nf4 -> lut4 -> hf4 -> any other tag) instead of
            // ignoring it and silently building hf4 into the user's directory.
            if (!ane_models_dir.empty() && ane_models_dir != "auto" &&
                ane_models_dir != "off" && ane_models_dir != "none" &&
                (ane_tag == "auto" || ane_tag.empty()) && is_dir_safe(ane_models_dir)) {
                auto has_p0 = [&](const std::string& t) {
                    return is_dir_safe(ane_models_dir + "/L0_mlp_p0_" + t + ".mlmodelc");
                };
                auto has_p1 = [&](const std::string& t) {
                    return is_dir_safe(ane_models_dir + "/L0_mlp_p1_" + t + ".mlmodelc");
                };
                std::string detected_tag;
                const char* preferred_tags[] = {"nf4", "lut4", "hf4"};
                for (const char* t : preferred_tags) {
                    if (has_p0(t) && has_p1(t)) { detected_tag = t; break; }
                }
                if (detected_tag.empty()) {
                    for (const char* t : preferred_tags) {
                        if (has_p0(t)) { detected_tag = t; break; }
                    }
                }
                if (detected_tag.empty()) {
                    std::vector<std::string> found_tags;
                    std::error_code ec;
                    const std::string pfx = "L0_mlp_p0_";
                    const std::string sfx = ".mlmodelc";
                    for (const auto& entry : std::filesystem::directory_iterator(ane_models_dir, ec)) {
                        if (ec) break;
                        std::error_code dec;
                        if (!entry.is_directory(dec) || dec) continue;
                        std::string fn = entry.path().filename().string();
                        if (fn.size() > pfx.size() + sfx.size() &&
                            fn.compare(0, pfx.size(), pfx) == 0 &&
                            fn.compare(fn.size() - sfx.size(), sfx.size(), sfx) == 0) {
                            found_tags.push_back(fn.substr(pfx.size(), fn.size() - pfx.size() - sfx.size()));
                        }
                    }
                    std::sort(found_tags.begin(), found_tags.end());
                    for (const auto& t : found_tags) {
                        if (has_p1(t)) { detected_tag = t; break; }
                    }
                    if (detected_tag.empty() && !found_tags.empty()) {
                        detected_tag = found_tags.front();
                    }
                }
                if (!detected_tag.empty()) {
                    ane_tag = detected_tag;
                }
            }
            bool is_qwen_model = false;
            try {
                std::string cfg_path = resolve_model_file(model_dir, "config.json");
                if (!cfg_path.empty()) {
                    Json cfg = parse_json(read_file_to_string(cfg_path));
                    std::string mtype = cfg["model_type"].as_string();
                    is_qwen_model = (mtype == "qwen3_5" || mtype == "qwen3_5_text") &&
                                    !should_use_universal_qwen35(model_dir, cfg);
                }
            } catch (...) {}

            const char* sim_sip_env = std::getenv("RAWMETAL_SIMULATE_SIP");
            const bool aned_accessible = (sim_sip_env == nullptr || std::string(sim_sip_env) != "1") &&
                                         (access("/Library/Caches/com.apple.aned", R_OK | X_OK) == 0);
            const int pref_rows = default_ane_build_rows();
            if (is_qwen_model && !ane_rows_explicit && ane_models_dir == "auto" &&
                !(ane_conv4d_explicit && !ane_conv4d)) {
                std::string want_fmt = resolve_ane_build_format((ane_tag == "auto" || ane_tag.empty()) ? "auto" : ane_tag);
                std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
                auto has_pack = [&](const std::string& dir, int exp_rows, int exp_c4d, bool req_meta) {
                    return verify_ane_pack_matches_model(model_dir, dir, want_tag, req_meta, exp_rows, exp_c4d);
                };
                if (pref_rows == 64 && ane_share_layers > 0 && aned_accessible) {
                    std::string r64_c4d = default_ane_cache_dir(model_dir, want_fmt, 64, /*conv4d=*/true);
                    if (has_pack(r64_c4d, 64, 1, true)) {
                        ane_rows = 64;
                        ane_models_dir = r64_c4d;
                    } else {
                        std::string r256_c4d = default_ane_cache_dir(model_dir, want_fmt, 256, /*conv4d=*/true);
                        std::string r256_2d  = default_ane_cache_dir(model_dir, want_fmt, 256, /*conv4d=*/false);
                        bool has_legacy_256 = has_pack(model_dir + "/ane-models", 0, -1, false) ||
                                              has_pack(model_dir + "-ane", 0, -1, false) ||
                                              has_pack(r256_c4d, 256, 1, true) ||
                                              has_pack(r256_2d, 256, 0, true);
                        if (!has_legacy_256) ane_rows = 64;
                    }
                } else if (pref_rows == 256) {
                    ane_rows = 256;
                    std::string r256_c4d = default_ane_cache_dir(model_dir, want_fmt, 256, /*conv4d=*/true);
                    if (has_pack(r256_c4d, 256, 1, true)) {
                        ane_models_dir = r256_c4d;
                    }
                }
            }

            if (is_qwen_model && ane_conv4d_explicit && ane_conv4d && ane_models_dir == "auto") {
                std::string want_fmt = resolve_ane_build_format((ane_tag == "auto" || ane_tag.empty()) ? "auto" : ane_tag);
                std::string want_tag = (ane_tag == "auto" || ane_tag.empty()) ? want_fmt : ane_tag;
                std::string c4d_dir = default_ane_cache_dir(model_dir, want_fmt, ane_rows, /*conv4d=*/true);
                if (!verify_ane_pack_matches_model(model_dir, c4d_dir, want_tag, /*require_meta=*/true, ane_rows, 1)) {
                    AneBuildOptions bopt;
                    bopt.model_dir = model_dir;
                    bopt.out_dir = c4d_dir;
                    bopt.format = want_fmt;
                    bopt.tag = want_tag;
                    bopt.rows = ane_rows;
                    bopt.conv4d = true;
                    bopt.workers = ane_workers;
                    bopt.alpha = ane_alpha;
                    bopt.mse_clip = ane_mse_clip;
                    AneBuildResult br = build_ane_mlps_native(bopt);
                    if (br.ok) {
                        ane_models_dir = br.out_dir;
                    } else {
                        std::fprintf(stderr, "[rawmetal] Warning: ANE conv4d auto-build failed: %s (continuing with fallback)\n",
                                     br.error.c_str());
                    }
                } else {
                    ane_models_dir = c4d_dir;
                }
            }
        }
        const bool need_tokenizer = (cmd == "serve" || cmd == "run" || cmd == "chat" ||
                                     (cmd == "bench" && !bench_synthetic));
        Tokenizer tok;
        std::thread tok_thread;
        std::exception_ptr tok_err;
        double tok_load_ms = 0.0;
        bool tok_started = false;
        struct TokJoinGuard {
            std::thread& t;
            ~TokJoinGuard() { if (t.joinable()) t.join(); }
        } tok_join_guard{tok_thread};

        // Overlap CPU tokenizer loading with GPU/ANE model initialization for interactive/serving commands
        if (need_tokenizer) {
            std::string pre_arch;
            try {
                std::string cfg_path = resolve_model_file(model_dir, "config.json");
                if (!cfg_path.empty()) {
                    Json cfg = parse_json(read_file_to_string(cfg_path));
                    std::string mtype = cfg["model_type"].as_string();
                    if (mtype == "qwen3_5" || mtype == "qwen3_5_text" ||
                        mtype == "qwen3_5_moe" || mtype == "qwen3_5_moe_text" ||
                        mtype == "qwen4exp" || mtype == "qwen4_moe" || mtype == "qwen4_moe_text") pre_arch = "qwen38";
                    else if (mtype == "gemma4" || mtype == "gemma4_text") pre_arch = "gemma4";
                    else if (mtype == "gemma3_text") pre_arch = "gemma3";
                    else if (mtype == "llama4_text") pre_arch = "llama4";
                    else if (mtype == "qwen2moe") pre_arch = "qwen2_moe";
                    else if (mtype == "qwen3moe") pre_arch = "qwen3_moe";
                    else if (mtype == "glm4moe") pre_arch = "glm4_moe";
                    else if (mtype == "deepseek2") pre_arch = "deepseek_v2";
                    else if (mtype == "inkling2_loop" || mtype == "inkling2_loop_text") pre_arch = "inkling2";
                    else if (is_universal_llm_arch(mtype)) pre_arch = mtype;
                }
            } catch (...) {}
            if (!pre_arch.empty()) {
                tok_started = true;
                tok_thread = std::thread([&tok, &tok_err, &tok_load_ms, model_dir, pre_arch]() {
                    @autoreleasepool {
                        try {
                            auto t0 = std::chrono::steady_clock::now();
                            tok.load(model_dir, pre_arch);
                            tok_load_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
                        } catch (...) {
                            tok_err = std::current_exception();
                        }
                    }
                });
            }
        }

        // Bounded @autoreleasepool for model initialization so all transient shader/load Obj-C objects drain before serving!
        std::unique_ptr<MetalContext> ctx_ptr;
        std::unique_ptr<Model> model;
        @autoreleasepool {
            ctx_ptr = std::make_unique<MetalContext>();
            model = load_model(*ctx_ptr, model_dir, max_seq, exact_nvfp4_act, mtp_dir, mtp_depth, enable_pld,
                               ane_models_dir, ane_tag, kv_bits, kv_bits_explicit, ane_share_layers, ane_share_explicit,
                               sparse_kv_budget, dflash_dir, dflash_explicit, ane_rows, ane_conv4d);
        }
        malloc_zone_pressure_relief(nullptr, 0);
        MetalContext& ctx = *ctx_ptr;
        const ModelInfo& info = model->info();

        std::fprintf(stderr,
            "[rawmetal] GPU: %s (Apple%d | ~%d cores | ~%.0f GB/s | max working set %.1f GB)\n"
            "[rawmetal] Model: %s | %s | layers=%d visits=%d | weights=%.2f GB (mmap) | cache=%.2f GB | load=%.1f ms\n",
            ctx.device_name().c_str(),
            static_cast<int>(ctx.gpu_tier()),
            ctx.estimated_gpu_cores(),
            ctx.estimated_bandwidth_gbs(),
            ctx.recommended_max_working_set_size() / (1024.0 * 1024.0 * 1024.0),
            info.arch.c_str(), info.quant_desc.c_str(),
            info.num_layers, info.num_visits,
            info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
            info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
            info.load_time_ms);

        if (cmd == "verify") {
            @autoreleasepool {
                std::vector<int> ids = parse_csv_ints(tokens_csv);
                if (ids.empty()) {
                    std::fprintf(stderr, "Error: --tokens 1,2,3 required for verify\n");
                    return 1;
                }
                for (int id : ids) {
                    if (id < 0 || id >= info.vocab_size) {
                        std::fprintf(stderr, "Error: token ID %d out of range [0, %d)\n", id, info.vocab_size);
                        return 1;
                    }
                }
                StepStats st{};
                int gpu_argmax = -1;
                const float* logits = model->forward(ids.data(), static_cast<int>(ids.size()), &gpu_argmax, &st);
                int V = info.vocab_size;

                std::vector<std::pair<float, int>> top;
                top.reserve(V);
                for (int i = 0; i < V; ++i) top.emplace_back(logits[i], i);
                int k = std::min(top_verify, V);
                std::partial_sort(top.begin(), top.begin() + k, top.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });

                std::printf("{\"arch\":\"%s\",\"gpu_ms\":%.3f,\"gpu_argmax\":%d,\"top\":[",
                            info.arch.c_str(), st.gpu_ms, gpu_argmax);
                for (int i = 0; i < k; ++i) {
                    if (i) std::printf(",");
                    std::printf("[%d,%.6f]", top[i].second, top[i].first);
                }
                std::printf("]}\n");
                return 0;
            }
        }

        if (cmd == "eval-ppl") {
            @autoreleasepool {
                if (tokens_file.empty()) {
                    std::fprintf(stderr, "Error: --tokens-file <path> required for eval-ppl\n");
                    return 1;
                }
                std::ifstream tf(tokens_file);
                if (!tf) throw std::runtime_error("Cannot open tokens file: " + tokens_file);
                std::vector<std::vector<int>> passages;
                std::string line;
                while (std::getline(tf, line)) {
                    auto ids = parse_csv_ints(line);
                    for (int id : ids) {
                        if (id < 0 || id >= info.vocab_size) {
                            throw std::runtime_error("Token ID " + std::to_string(id) +
                                                     " out of range [0, " + std::to_string(info.vocab_size) + ") in " + tokens_file);
                        }
                    }
                    if (static_cast<int>(ids.size()) > eval_prefix_len + 1) passages.push_back(std::move(ids));
                }
                constexpr int TOPK = 256;
                struct RefEntry {
                    int32_t top5[5];
                    float p_tail;
                    int32_t ids[TOPK];
                    float probs[TOPK];
                };
                std::ofstream ref_out;
                if (!save_ref_path.empty()) {
                    ref_out.open(save_ref_path, std::ios::binary);
                    if (!ref_out) throw std::runtime_error("Cannot open --save-ref: " + save_ref_path);
                }
                std::ifstream ref_in;
                if (!eval_ref_path.empty()) {
                    ref_in.open(eval_ref_path, std::ios::binary);
                    if (!ref_in) throw std::runtime_error("Cannot open --eval-ref: " + eval_ref_path);
                }

                const int V = info.vocab_size;
                std::vector<std::pair<float, int>> scratch(V);
                double total_nll = 0.0;
                double total_kl = 0.0;
                std::vector<double> kl_vals;
                int64_t total_scored = 0;
                int64_t top1_match = 0;
                int64_t top5_match = 0;
                int64_t argmax_in_ref5 = 0;

                auto score_logits = [&](const float* logits, int target_tok) {
                    float max_l = -std::numeric_limits<float>::infinity();
                    int argmax_id = -1;
                    for (int v = 0; v < V; ++v) {
                        if (!std::isfinite(logits[v])) {
                            throw std::runtime_error("eval-ppl: non-finite logit (NaN/Inf) at vocab index " + std::to_string(v));
                        }
                        if (logits[v] > max_l) { max_l = logits[v]; argmax_id = v; }
                    }
                    double sum_exp = 0.0;
                    for (int v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(logits[v] - max_l));
                    double lse = static_cast<double>(max_l) + std::log(sum_exp);
                    if (!std::isfinite(lse)) {
                        throw std::runtime_error("eval-ppl: non-finite log-sum-exp");
                    }
                    double nll = lse - static_cast<double>(logits[target_tok]);
                    if (!std::isfinite(nll)) {
                        throw std::runtime_error("eval-ppl: non-finite NLL");
                    }
                    total_nll += nll;
                    ++total_scored;

                    if (ref_out.is_open()) {
                        const int topk_eff = std::min(TOPK, V);
                        for (int v = 0; v < V; ++v) scratch[v] = {logits[v], v};
                        std::partial_sort(scratch.begin(), scratch.begin() + topk_eff, scratch.end(),
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
                        RefEntry e{};
                        for (int i = 0; i < std::min(5, topk_eff); ++i) e.top5[i] = scratch[i].second;
                        double p_sum = 0.0;
                        for (int i = 0; i < topk_eff; ++i) {
                            e.ids[i] = scratch[i].second;
                            double p = std::exp(static_cast<double>(scratch[i].first) - lse);
                            e.probs[i] = static_cast<float>(p);
                            p_sum += p;
                        }
                        e.p_tail = static_cast<float>(std::max(1e-12, 1.0 - p_sum));
                        ref_out.write(reinterpret_cast<const char*>(&e), sizeof(e));
                    }
                    if (ref_in.is_open()) {
                        RefEntry r{};
                        if (!ref_in.read(reinterpret_cast<char*>(&r), sizeof(r))) {
                            throw std::runtime_error("Ref file ended early");
                        }
                        for (int i = 0; i < 5; ++i) {
                            if (r.top5[i] < 0 || r.top5[i] >= V) {
                                throw std::runtime_error("Ref file top5 token ID out of range for model vocab_size");
                            }
                        }
                        for (int i = 0; i < TOPK; ++i) {
                            if (r.ids[i] < 0 || r.ids[i] >= V) {
                                throw std::runtime_error("Ref file candidate token ID out of range for model vocab_size");
                            }
                        }
                        if (argmax_id == r.top5[0]) ++top1_match;
                        for (int i = 0; i < 5; ++i) {
                            if (argmax_id == r.top5[i]) { ++argmax_in_ref5; break; }
                        }
                        int better = 0;
                        float r0_l = logits[r.top5[0]];
                        if (!std::isfinite(r0_l)) {
                            throw std::runtime_error("eval-ppl: non-finite reference top-1 logit");
                        }
                        for (int v = 0; v < V; ++v) if (logits[v] > r0_l) { if (++better >= 5) break; }
                        if (better < 5) ++top5_match;

                        double kl = 0.0;
                        double q_sum = 0.0;
                        for (int i = 0; i < TOPK; ++i) {
                            double p = static_cast<double>(r.probs[i]);
                            double log_q = static_cast<double>(logits[r.ids[i]]) - lse;
                            q_sum += std::exp(log_q);
                            if (p > 1e-12) kl += p * (std::log(p) - log_q);
                        }
                        double q_tail = std::max(1e-12, 1.0 - q_sum);
                        double p_tail = static_cast<double>(r.p_tail);
                        if (p_tail > 1e-12) kl += p_tail * (std::log(p_tail) - std::log(q_tail));
                        if (!std::isfinite(kl)) {
                            throw std::runtime_error("eval-ppl: non-finite KL divergence");
                        }
                        kl = std::max(0.0, kl);
                        total_kl += kl;
                        kl_vals.push_back(kl);
                    }
                };

                auto t0 = std::chrono::steady_clock::now();
                for (size_t pi = 0; pi < passages.size(); ++pi) {
                    @autoreleasepool {
                        const auto& ids = passages[pi];
                        model->reset();
                        const float* lg = model->forward(ids.data(), eval_prefix_len);
                        score_logits(lg, ids[eval_prefix_len]);
                        for (size_t pos = static_cast<size_t>(eval_prefix_len); pos + 1 < ids.size(); ++pos) {
                            int cur = ids[pos];
                            lg = model->forward(&cur, 1);
                            score_logits(lg, ids[pos + 1]);
                        }
                        std::fprintf(stderr, "[eval-ppl] passage %zu/%zu done | running ppl=%.4f\n",
                                     pi + 1, passages.size(), std::exp(total_nll / std::max<int64_t>(1, total_scored)));
                    }
                }
                auto t1 = std::chrono::steady_clock::now();
                double dt = std::chrono::duration<double>(t1 - t0).count();
                double ppl = std::exp(total_nll / std::max<int64_t>(1, total_scored));
                double mean_kl = kl_vals.empty() ? 0.0 : (total_kl / kl_vals.size());
                double med_kl = 0.0;
                if (!kl_vals.empty()) {
                    std::sort(kl_vals.begin(), kl_vals.end());
                    med_kl = kl_vals[kl_vals.size() / 2];
                }
                std::printf(
                    "{\"passages\":%zu,\"scored_tokens\":%lld,\"mean_nll\":%.6f,\"ppl\":%.4f,\"elapsed_s\":%.2f",
                    passages.size(), static_cast<long long>(total_scored),
                    total_nll / std::max<int64_t>(1, total_scored), ppl, dt);
                if (!kl_vals.empty()) {
                    std::printf(
                        ",\"mean_kl\":%.6f,\"median_kl\":%.6f,\"top1_agree_pct\":%.2f,\"ref_top1_in_top5_pct\":%.2f,\"argmax_in_ref_top5_pct\":%.2f",
                        mean_kl, med_kl,
                        100.0 * top1_match / total_scored,
                        100.0 * top5_match / total_scored,
                        100.0 * argmax_in_ref5 / total_scored);
                }
                std::printf("}\n");
                return 0;
            }
        }

        if (cmd == "bench") {
            @autoreleasepool {
                const int img_tok = model->image_token_id();
                auto build_synthetic_prompt = [&](int target_len) -> std::vector<int> {
                    int safe_lo = std::min(256, std::max(0, info.vocab_size - 1));
                    int safe_hi = std::min(std::max(safe_lo + 1, info.vocab_size - 256), 32768);
                    if (safe_hi <= safe_lo) {
                        safe_lo = 0;
                        safe_hi = std::max(1, info.vocab_size);
                    }
                    const uint32_t safe_span = static_cast<uint32_t>(safe_hi - safe_lo);
                    std::vector<int> out(static_cast<size_t>(target_len));
                    uint64_t rng = 0x9E3779B97F4A7C15ull;
                    for (int i = 0; i < target_len; ++i) {
                        int tid = safe_lo;
                        for (int attempt = 0; attempt < 16; ++attempt) {
                            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                            int cand = safe_lo + static_cast<int>((rng >> 33) % safe_span);
                            if (cand != img_tok && !is_eos_token(cand, info.eos_token_ids)) {
                                tid = cand;
                                break;
                            }
                        }
                        out[static_cast<size_t>(i)] = tid;
                    }
                    return out;
                };

                bool tok_ok = false;
                if (!bench_synthetic) {
                    try {
                        if (tok_thread.joinable()) tok_thread.join();
                        if (tok_err) std::rethrow_exception(tok_err);
                        if (!tok_started) {
                            tok.load(model_dir, info.arch);
                        }
                        if (tok.vocab_size() > 0) {
                            model->init_suffix_delimiters(tok);
                            tok_ok = true;
                        }
                    } catch (const std::exception& ex) {
                        std::fprintf(stderr, "[rawmetal] Warning: tokenizer unavailable for bench (%s); falling back to synthetic prompt.\n",
                                     ex.what());
                    }
                }

                // Determine chat template prefix/suffix token framing when !raw_prompt
                auto compute_chat_frame = [&](std::vector<int>& prefix_frame, std::vector<int>& suffix_frame) -> bool {
                    if (raw_prompt || !tok_ok) return false;
                    std::vector<ChatMessage> m_empty;
                    std::vector<ChatMessage> m_probe;
                    if (!system_prompt.empty()) {
                        m_empty.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
                        m_probe.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
                    }
                    m_empty.push_back(ChatMessage{"user", "", {}, {}, {}, {}, {}});
                    m_probe.push_back(ChatMessage{"user", "RAWMETAL_BENCH_FRAME_SPLIT_99173", {}, {}, {}, {}, {}});
                    std::vector<int> e_ids = tok.encode_chat_template(m_empty, true, effort);
                    std::vector<int> p_ids = tok.encode_chat_template(m_probe, true, effort);
                    size_t lcp = 0;
                    while (lcp < e_ids.size() && lcp < p_ids.size() && e_ids[lcp] == p_ids[lcp]) ++lcp;
                    size_t lcs = 0;
                    while (lcs < (e_ids.size() - lcp) && lcs < (p_ids.size() - lcp) &&
                           e_ids[e_ids.size() - 1 - lcs] == p_ids[p_ids.size() - 1 - lcs]) {
                        ++lcs;
                    }
                    if (lcp + lcs != e_ids.size()) return false;
                    prefix_frame.assign(e_ids.begin(), e_ids.begin() + static_cast<std::ptrdiff_t>(lcp));
                    suffix_frame.assign(e_ids.end() - static_cast<std::ptrdiff_t>(lcs), e_ids.end());
                    return true;
                };

                std::vector<int> bench_prompt;
                const char* prompt_mode = "synthetic";

                if (bench_synthetic) {
                    bench_prompt = build_synthetic_prompt(prompt_tokens_bench);
                    prompt_mode = "synthetic";
                } else if (tok_ok && !prompt.empty()) {
                    prompt_mode = "custom";
                    std::vector<int> prefix_frame, suffix_frame;
                    const bool use_frame = compute_chat_frame(prefix_frame, suffix_frame);
                    std::vector<int> user_ids = tok.encode(prompt, raw_prompt);
                    if (!prompt_tokens_bench_explicit) {
                        if (use_frame) {
                            bench_prompt.reserve(prefix_frame.size() + user_ids.size() + suffix_frame.size());
                            bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                            bench_prompt.insert(bench_prompt.end(), user_ids.begin(), user_ids.end());
                            bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
                        } else {
                            bench_prompt = std::move(user_ids);
                        }
                        if (!bench_prompt.empty()) {
                            prompt_tokens_bench = static_cast<int>(bench_prompt.size());
                        }
                    } else {
                        const size_t target = static_cast<size_t>(prompt_tokens_bench);
                        const size_t frame_len = use_frame ? (prefix_frame.size() + suffix_frame.size()) : 0u;
                        if (use_frame && target > frame_len) {
                            const size_t body_budget = target - frame_len;
                            std::vector<int> body_ids;
                            body_ids.reserve(body_budget + 64u);
                            if (user_ids.size() >= body_budget) {
                                body_ids.assign(user_ids.begin(), user_ids.begin() + static_cast<std::ptrdiff_t>(body_budget));
                            } else {
                                int sec = 1;
                                while (body_ids.size() + user_ids.size() < body_budget) {
                                    std::string hdr = "[Context Section " + std::to_string(sec++) + "]\n" + prompt + "\n\n";
                                    auto seg = tok.encode(hdr, false);
                                    if (seg.empty()) break;
                                    body_ids.insert(body_ids.end(), seg.begin(), seg.end());
                                }
                                if (body_ids.size() + user_ids.size() > body_budget) {
                                    body_ids.resize(body_budget - user_ids.size());
                                }
                                body_ids.insert(body_ids.end(), user_ids.begin(), user_ids.end());
                            }
                            bench_prompt.reserve(target);
                            bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                            bench_prompt.insert(bench_prompt.end(), body_ids.begin(), body_ids.end());
                            bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
                        } else {
                            int sec = 1;
                            bench_prompt = user_ids;
                            while (bench_prompt.size() < target) {
                                std::string hdr = "\n\n[Section " + std::to_string(sec++) + "]\n" + prompt;
                                auto seg = tok.encode(hdr, raw_prompt);
                                if (seg.empty()) break;
                                bench_prompt.insert(bench_prompt.end(), seg.begin(), seg.end());
                            }
                            if (bench_prompt.size() > target) bench_prompt.resize(target);
                        }
                    }
                } else if (tok_ok) {
                    prompt_mode = "realistic";
                    static const char* kTopics[] = {
                        "Metal GPU memory hierarchy relies on Apple Silicon unified memory so command buffers avoid host-to-device PCIe copies, yet threadgroup SRAM remains strictly capped at 32 KiB per core. Tiled simdgroup_matrix MMA kernels stage quantized weights and activations into registers to keep ALU pipelines saturated while minimizing SLC bandwidth pressure.",
                        "TCP congestion control has evolved from loss-based AIMD schemes like Reno and CUBIC toward bottleneck bandwidth and round-trip propagation estimators such as BBR. By pacing packet bursts against measured delivery rate and honoring ECN marks before tail drops occur, modern stacks avoid bufferbloat across high-BDP paths.",
                        "Concurrent B+ tree indexes balance read scalability against structural modification safety using optimistic lock coupling and versioned node headers. Readers validate per-node sequence numbers after binary search, falling back to latch crabbing or blink-tree right-sibling traversal only when a concurrent split invalidates their snapshot.",
                        "LLVM greedy register allocation prioritizes hot live ranges by spill weight, splitting intervals across loop boundaries and rematerializing cheap constants rather than spilling to stack slots. Coalescing eliminates redundant copies before physical register assignment while preserving ABI callee-saved constraints.",
                        "Raft consensus guarantees state-machine safety through monotonic term numbers, leader completeness, and the log-matching property across quorum majorities. Joint consensus prevents split-brain during cluster reconfiguration, while log compaction snapshots bound recovery time after prolonged node partitions.",
                        "Virtual memory subsystems translate virtual addresses through multi-level radix page tables cached inside L1/L2 TLBs, amortizing page-walk latency with superpages. Copy-on-write fork faults defer physical duplication until mutation, whereas cross-core page reclamation requires synchronized TLB shootdown IPIs.",
                        "TLS 1.3 eliminates legacy cipher suites and shrinks connection establishment to one round trip via ephemeral ECDHE key shares and HKDF-Expand-Label derivation. Authenticated encryption protects record headers and payloads, while optional 0-RTT early data requires application-level replay guards.",
                        "ARM64 NEON vectorization exploits 128-bit SIMD lanes and dual-issue load-pair instructions to unpack low-bit quantized weights into half-precision registers without branch divergence. Aligning memory strides to cache-line multiples prevents cross-line splits and maintains steady prefetch stream efficiency.",
                        "NVMe storage controllers replace single legacy command locks with lockless per-core submission and completion ring queues mapped directly over PCIe BARs. Pairing MSI-X interrupt steering with polled io_uring submission reduces syscall overhead and sustains high IOPS under mixed random workloads.",
                        "Low-pause tracing garbage collectors combine tri-color object marking with snapshot-at-the-beginning write barriers so mutator threads allocate concurrently with background sweeping. Generational card tables localize young-generation root scanning and keep tail latency within strict millisecond budgets.",
                        "Log-structured merge trees convert random key-value mutations into sequential appends across write-ahead logs and sorted memtables flushed to immutable SSTables. Leveled compaction trades background write amplification for bounded space overhead, while per-table Bloom filters eliminate needless point-lookup disk reads.",
                        "HTTP/3 runs atop QUIC over UDP to multiplex independent request streams without TCP head-of-line blocking when a single datagram is lost. Connection identifiers decouple transport sessions from source IP tuples, enabling seamless NAT rebinding and mobile network handover with integrated TLS 1.3 encryption.",
                        "Lock-free single-producer single-consumer ring buffers achieve wait-free throughput using power-of-two masking, acquire-release atomic indices, and cache-line padding to prevent false sharing. Batching index publication amortizes memory-fence cost while preserving strict FIFO ordering across cores.",
                        "Modern out-of-order CPU cores pair TAGE indirect branch predictors with deep reorder buffers to keep execution units fed past control hazards. Store-to-load forwarding bypasses L1 cache latency for matching addresses, whereas branch mispredictions flush speculative instructions and stall retirement.",
                        "Mach-O and ELF dynamic linkers resolve cross-library symbols through indirect stub tables, chained fixups, and lazy binding metadata parsed at process launch. Whole-program ThinLTO enables cross-module inlining and dead-strip elimination while keeping incremental rebuild times bounded.",
                        "Database multi-version concurrency control lets read-only transactions inspect consistent historical snapshots without blocking concurrent writers via undo chains and visibility horizons. Serializable snapshot isolation tracks anti-dependency read-write edges to abort subtle write-skew anomalies before commit.",
                        "FlashAttention fuses matrix multiplication, online softmax rescaling, and value accumulation inside SRAM tiles so intermediate attention score matrices never materialize in device DRAM. Skipping upper-triangular causal blocks halves compute on autoregressive prefills and scales linearly in memory with sequence length.",
                        "Distributed observability pipelines propagate W3C traceparent spans across RPC boundaries to reconstruct end-to-end critical paths across microservices. Tail-based sampling retains anomalous latency spikes and error traces while HDR histograms summarize sub-millisecond percentile distributions in fixed memory."
                    };
                    static const char* kFocusClauses[] = {
                        "Audit focus: evaluate worst-case p99 tail latency, contention hotspots, and cache-line coherence traffic under bursty load.",
                        "Design review: verify forward progress guarantees, deterministic failure recovery, and bounded working-set memory growth.",
                        "Profiling check: measure stall cycles from memory stalls versus compute saturation and confirm zero silent precision drift.",
                        "Operations note: validate graceful degradation under thermal throttling, partial I/O errors, and abrupt client disconnects.",
                        "Throughput analysis: compare batch-size scaling curves, DMA alignment boundaries, and amortization of synchronization barriers.",
                        "Correctness invariant: ensure atomic state transitions survive preemption, rollback, and concurrent replay without corruption.",
                        "Capacity planning: bound page-table overhead, descriptor ring utilization, and background compaction I/O bandwidth.",
                        "Verification plan: exercise boundary sizes, non-power-of-two alignments, and deterministic seed reproducibility."
                    };
                    constexpr size_t kNumTopics = sizeof(kTopics) / sizeof(kTopics[0]);
                    constexpr size_t kNumClauses = sizeof(kFocusClauses) / sizeof(kFocusClauses[0]);

                    const std::string ending_q =
                        "\n\nWrite a clean, complete C++20 SPSC ring buffer template with power-of-two capacity, "
                        "cache-line padding, acquire/release atomics, and brief inline comments explaining the memory ordering.";

                    std::vector<int> prefix_frame, suffix_frame;
                    const bool use_frame = compute_chat_frame(prefix_frame, suffix_frame);
                    std::vector<int> q_ids = tok.encode(ending_q, false);
                    const size_t target = static_cast<size_t>(prompt_tokens_bench);
                    const size_t frame_len = use_frame ? (prefix_frame.size() + suffix_frame.size()) : 0u;

                    auto make_section_text = [&](size_t sec) -> std::string {
                        const size_t t_idx = sec % kNumTopics;
                        const size_t cycle = sec / kNumTopics;
                        const size_t c_idx = (cycle + (sec * 3u)) % kNumClauses;
                        const uint32_t shard = static_cast<uint32_t>((sec * 29u + 7u) % 997u);
                        const uint32_t lat_us = static_cast<uint32_t>(45u + ((sec * 37u) % 850u));
                        const uint32_t qdepth = static_cast<uint32_t>(16u + ((sec * 13u) % 240u));
                        const uint32_t cap_kib = static_cast<uint32_t>(64u + ((sec * 53u) % 4032u));
                        std::string s = "### Systems Note " + std::to_string(sec + 1) +
                            " (rev " + std::to_string(cycle + 1) + "." + std::to_string(shard) +
                            ", target=" + std::to_string(lat_us) + "us, queue=" + std::to_string(qdepth) +
                            ", buf=" + std::to_string(cap_kib) + "KiB)\n";
                        s += kTopics[t_idx];
                        if (cycle > 0 || sec >= 4) {
                            s += " ";
                            s += kFocusClauses[c_idx];
                        }
                        s += "\n\n";
                        return s;
                    };

                    if (use_frame && target > frame_len) {
                        const size_t body_budget = target - frame_len;
                        std::vector<int> body_ids;
                        body_ids.reserve(body_budget + 128u);
                        if (body_budget <= q_ids.size()) {
                            body_ids.assign(q_ids.begin(), q_ids.begin() + static_cast<std::ptrdiff_t>(body_budget));
                        } else {
                            const size_t ctx_budget = body_budget - q_ids.size();
                            size_t sec = 0;
                            while (body_ids.size() < ctx_budget) {
                                auto seg = tok.encode(make_section_text(sec++), false);
                                if (seg.empty()) break;
                                for (int tid : seg) {
                                    if (tid != img_tok && !is_eos_token(tid, info.eos_token_ids)) {
                                        body_ids.push_back(tid);
                                        if (body_ids.size() >= ctx_budget) break;
                                    }
                                }
                            }
                            if (body_ids.size() > ctx_budget) body_ids.resize(ctx_budget);
                            body_ids.insert(body_ids.end(), q_ids.begin(), q_ids.end());
                        }
                        bench_prompt.reserve(target);
                        bench_prompt.insert(bench_prompt.end(), prefix_frame.begin(), prefix_frame.end());
                        bench_prompt.insert(bench_prompt.end(), body_ids.begin(), body_ids.end());
                        bench_prompt.insert(bench_prompt.end(), suffix_frame.begin(), suffix_frame.end());
                    } else {
                        size_t sec = 0;
                        bench_prompt.reserve(target + 128u);
                        while (bench_prompt.size() < target) {
                            auto seg = tok.encode(make_section_text(sec++), false);
                            if (seg.empty()) break;
                            for (int tid : seg) {
                                if (tid != img_tok && !is_eos_token(tid, info.eos_token_ids)) {
                                    bench_prompt.push_back(tid);
                                    if (bench_prompt.size() >= target) break;
                                }
                            }
                        }
                        if (bench_prompt.size() > target) bench_prompt.resize(target);
                    }
                }

                // Fallback to synthetic ONLY if tokenizer failed or produced < 2 tokens (when target >= 2)
                if (bench_prompt.empty() || (prompt_tokens_bench >= 2 && bench_prompt.size() < 2)) {
                    bench_prompt = build_synthetic_prompt(prompt_tokens_bench);
                    prompt_mode = "synthetic";
                }
                const int bench_prompt_len = static_cast<int>(bench_prompt.size());
                if (bench_prompt_len + gen_tokens_bench > info.max_seq_len) {
                    std::fprintf(stderr, "Error: prompt length (%d) + --gen-tokens (%d) exceeds --max-seq (%d).\n",
                                 bench_prompt_len, gen_tokens_bench, info.max_seq_len);
                    return 1;
                }
                model->forward_greedy(bench_prompt[0]);
                model->reset();

                Sampler sampler(sc);
                const bool use_greedy = sampler.is_greedy();
                if (!use_greedy) {
                    for (int id : bench_prompt) sampler.observe(id);
                }

                StepStats pf{};
                int tok_id = 0;
                if (use_greedy) {
                    model->forward(bench_prompt.data(), bench_prompt_len, &tok_id, &pf);
                } else {
                    const float* logits = model->forward(bench_prompt.data(), bench_prompt_len, nullptr, &pf);
                    tok_id = sampler.sample(logits, info.vocab_size);
                }
                double pf_tps = (pf.gpu_ms > 0.0) ? (bench_prompt.size() / (pf.gpu_ms / 1000.0)) : 0.0;

                auto t0 = std::chrono::steady_clock::now();
                double min_ms = 1e9, max_ms = 0.0;
                int emitted = 0, rounds = 0, total_acc = 0, total_dft = 0;
                if (use_greedy) {
                    if (model->has_mtp()) {
                        std::vector<int> batch;
                        while (emitted < gen_tokens_bench && model->position() < info.max_seq_len) {
                            model->set_max_spec_tokens(gen_tokens_bench - emitted);
                            batch.clear();
                            StepStats ds{};
                            model->forward_mtp_greedy(tok_id, batch, &ds);
                            if (batch.empty()) break;
                            tok_id = batch.back();
                            emitted += static_cast<int>(batch.size());
                            total_acc += ds.mtp_accepted;
                            total_dft += ds.mtp_drafted;
                            ++rounds;
                            min_ms = std::min(min_ms, ds.gpu_ms);
                            max_ms = std::max(max_ms, ds.gpu_ms);
                        }
                        model->set_max_spec_tokens(0);
                    } else {
                        for (int i = 0; i < gen_tokens_bench && model->position() < info.max_seq_len; ++i) {
                            StepStats ds{};
                            tok_id = model->forward_greedy(tok_id, &ds);
                            ++emitted;
                            ++rounds;
                            min_ms = std::min(min_ms, ds.gpu_ms);
                            max_ms = std::max(max_ms, ds.gpu_ms);
                        }
                    }
                } else if (model->supports_mtp_sampled()) {
                    std::vector<int> batch;
                    while (emitted < gen_tokens_bench && model->position() < info.max_seq_len) {
                        sampler.observe(tok_id);
                        model->set_max_spec_tokens(gen_tokens_bench - emitted);
                        batch.clear();
                        StepStats ds{};
                        model->forward_mtp_sampled(tok_id, sampler, batch, &ds);
                        if (batch.empty()) break;
                        tok_id = batch.back();
                        emitted += static_cast<int>(batch.size());
                        total_acc += ds.mtp_accepted;
                        total_dft += ds.mtp_drafted;
                        ++rounds;
                        min_ms = std::min(min_ms, ds.gpu_ms);
                        max_ms = std::max(max_ms, ds.gpu_ms);
                    }
                    model->set_max_spec_tokens(0);
                } else {
                    for (int i = 0; i < gen_tokens_bench && model->position() < info.max_seq_len; ++i) {
                        sampler.observe(tok_id);
                        StepStats ds{};
                        const float* lg = model->forward(&tok_id, 1, nullptr, &ds);
                        tok_id = sampler.sample(lg, info.vocab_size);
                        ++emitted;
                        ++rounds;
                        min_ms = std::min(min_ms, ds.gpu_ms);
                        max_ms = std::max(max_ms, ds.gpu_ms);
                    }
                }
                auto t1 = std::chrono::steady_clock::now();
                double dec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double dec_tps = (dec_ms > 0.0) ? (emitted / (dec_ms / 1000.0)) : 0.0;

                std::printf(
                    "Benchmark (%s, %s)\n"
                    "  Prompt:  %d tok (%s)\n"
                    "  Memory:  weights=%.2f GB (mmap) | cache+spec=%.2f GB\n"
                    "  Load:    %.1f ms\n"
                    "  Prefill: %d tok in %.1f ms (%.1f tok/s)\n"
                    "  Decode:  %d tok in %.1f ms (%.2f tok/s | avg %.2f ms/tok | min %.2f ms/rnd | max %.2f ms/rnd)\n",
                    info.arch.c_str(), info.quant_desc.c_str(),
                    bench_prompt_len, prompt_mode,
                    info.mapped_weight_bytes / (1024.0 * 1024.0 * 1024.0),
                    info.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                    info.load_time_ms,
                    bench_prompt_len, pf.gpu_ms, pf_tps,
                    emitted, dec_ms, dec_tps, dec_ms / std::max(1, emitted),
                    (rounds > 0 ? min_ms : 0.0), max_ms
                );
                if (total_dft > 0) {
                    std::printf(
                        "  Spec:    accepted=%d/%d (%.1f%%) | %.2f tok/round (%d rounds)\n",
                        total_acc, total_dft, 100.0 * total_acc / total_dft,
                        static_cast<double>(emitted) / std::max(1, rounds), rounds
                    );
                }
                if (!use_greedy) {
                    std::printf(
                        "  Sampler: temp=%.2f | top_k=%d | top_p=%.2f | presence=%.2f | seed=%llu\n",
                        sc.temperature, sc.top_k, sc.top_p, sc.presence_penalty,
                        static_cast<unsigned long long>(sc.seed)
                    );
                }

                if (!cache_dir.empty() && bench_prompt.size() >= 2) {
                    PrefixCacheManager pcm(cache_dir, cache_max_bytes);
                    model->reset();
                    std::vector<int> prefix(bench_prompt.begin(), bench_prompt.end() - 1);
                    model->forward(prefix.data(), static_cast<int>(prefix.size()));
                    auto ts0 = std::chrono::steady_clock::now();
                    pcm.save(*model, prefix);
                    auto ts1 = std::chrono::steady_clock::now();
                    double save_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

                    model->reset();
                    std::vector<int> restored;
                    auto tr0 = std::chrono::steady_clock::now();
                    int n_rest = pcm.try_restore(*model, bench_prompt, restored);
                    auto tr1 = std::chrono::steady_clock::now();
                    double rest_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
                    StepStats tail_st{};
                    int tail_tok = 0;
                    model->forward(bench_prompt.data() + n_rest, static_cast<int>(bench_prompt.size()) - n_rest, &tail_tok, &tail_st);
                    std::printf(
                        "  Cache:   saved %zu tok in %.1f ms | restored %d tok in %.1f ms + 1-tok %.1f ms = %.1f ms cached TTFT\n",
                        prefix.size(), save_ms, n_rest, rest_ms, tail_st.gpu_ms, rest_ms + tail_st.gpu_ms
                    );
                }
                return 0;
            }
        }

        // Commands requiring tokenizer
        @autoreleasepool {
            auto tok_t0 = std::chrono::steady_clock::now();
            if (tok_thread.joinable()) tok_thread.join();
            if (tok_err) std::rethrow_exception(tok_err);
            if (!tok_started) {
                tok.load(model_dir, info.arch);
                tok_load_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tok_t0).count();
            }
            model->init_suffix_delimiters(tok);
            double wait_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tok_t0).count();
            std::fprintf(stderr, "[rawmetal] Tokenizer loaded (%d tokens) in %.1f ms%s\n",
                         tok.vocab_size(), tok_started ? wait_ms : tok_load_ms,
                         tok_started ? " (overlapped)" : "");

            if (!suffix_dirs.empty()) {
                auto st0 = std::chrono::steady_clock::now();
                constexpr size_t kMaxSuffixTokens = 2000000u;
                size_t n_files = 0, n_toks = 0;
                auto is_code_ext = [](std::string ext) -> bool {
                    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    static const char* exts[] = {
                        ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".mm", ".m", ".metal",
                        ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".sh", ".zsh",
                        ".md", ".json", ".toml", ".yaml", ".yml", ".cmake", ".txt", ".swift", ".zig"
                    };
                    for (const char* e : exts) if (ext == e) return true;
                    return false;
                };
                auto is_noisy_file = [](const std::string& fname) -> bool {
                    if (fname == "package-lock.json" || fname == "yarn.lock" || fname == "pnpm-lock.yaml") return true;
                    if (fname.size() > 7 && fname.compare(fname.size() - 7, 7, ".min.js") == 0) return true;
                    if (fname.size() > 8 && fname.compare(fname.size() - 8, 8, ".min.css") == 0) return true;
                    return false;
                };
                auto looks_binary = [](const std::string& s) -> bool {
                    const size_t probe = std::min<size_t>(s.size(), 4096u);
                    if (probe == 0) return true;
                    size_t ctrl = 0;
                    for (size_t k = 0; k < probe; ++k) {
                        const unsigned char c = static_cast<unsigned char>(s[k]);
                        if (c == 0u) return true; // NUL byte -> binary / UTF-16
                        if (c < 0x20u && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') {
                            ++ctrl;
                        }
                    }
                    return (ctrl * 20u > probe); // > 5% non-printable control bytes
                };
                namespace fs = std::filesystem;
                for (const auto& dir : suffix_dirs) {
                    if (n_toks >= kMaxSuffixTokens) break;
                    std::error_code ec;
                    struct stat dir_st{};
                    if (::lstat(dir.c_str(), &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) continue;
                    for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
                         it != fs::recursive_directory_iterator(); it.increment(ec)) {
                        if (ec) { ec.clear(); continue; }
                        if (n_toks >= kMaxSuffixTokens) break;
                        const auto& p = it->path();
                        std::string pstr = p.string();
                        struct stat lst{};
                        if (::lstat(pstr.c_str(), &lst) != 0) continue;
                        // Strictly skip all symlinks (both directory and regular-file symlinks)
                        if (S_ISLNK(lst.st_mode)) {
                            it.disable_recursion_pending();
                            continue;
                        }
                        std::string fname = p.filename().string();
                        if (S_ISDIR(lst.st_mode)) {
                            if (fname == ".git" || fname == "build" || fname == "node_modules" ||
                                fname == ".venv" || fname == "__pycache__" || fname == "target" ||
                                fname == "dist" || fname == ".next" || fname == "vendor" ||
                                fname == "third_party" || fname == "Pods" || fname == "DerivedData") {
                                it.disable_recursion_pending();
                            }
                            continue;
                        }
                        if (!S_ISREG(lst.st_mode)) continue;
                        if (lst.st_size <= 0 || static_cast<uint64_t>(lst.st_size) > 262144u) continue;
                        if (is_noisy_file(fname)) continue;
                        if (!is_code_ext(p.extension().string()) && fname != "CMakeLists.txt" && fname != "Makefile") continue;
                        std::ifstream ifs(p, std::ios::binary);
                        if (!ifs) continue;
                        const size_t fsz = static_cast<size_t>(lst.st_size);
                        std::string content(fsz, '\0');
                        ifs.read(content.data(), static_cast<std::streamsize>(fsz));
                        const std::streamsize got = ifs.gcount();
                        if (got <= 0) continue;
                        content.resize(static_cast<size_t>(got));
                        if (looks_binary(content)) continue;
                        auto ids = tok.encode(content, false);
                        if (ids.size() >= 4) {
                            const size_t cap_rem = (kMaxSuffixTokens > n_toks) ? (kMaxSuffixTokens - n_toks) : 0u;
                            if (cap_rem < 4u) break;
                            const size_t take = std::min(ids.size(), cap_rem);
                            model->add_suffix_corpus(ids.data(), static_cast<int>(take));
                            ++n_files;
                            n_toks += take;
                            if (n_toks >= kMaxSuffixTokens) break;
                        }
                    }
                    if (n_toks >= kMaxSuffixTokens) break;
                }
                double s_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
                std::fprintf(stderr, "[rawmetal] Indexed suffix corpus: %zu files, %zu tokens in %.1f ms\n",
                             n_files, n_toks, s_ms);
            }
        }
        malloc_zone_pressure_relief(nullptr, 0);

        if (cmd == "serve") {
            ServerConfig srv_cfg;
            srv_cfg.host = host;
            srv_cfg.port = port;
            srv_cfg.model_id = model_name.empty() ? default_model_id(model_dir) : model_name;
            srv_cfg.cache_dir = cache_dir;
            srv_cfg.cache_max_bytes = cache_max_bytes;
            srv_cfg.min_disk_cache_tokens = min_disk_cache_tokens;
            srv_cfg.enable_keep_warm = enable_keep_warm;
            srv_cfg.cors_origin = cors_origin;
            run_http_server(*model, tok, srv_cfg);
            return 0;
        }

        if (cmd == "run") {
            @autoreleasepool {
                std::vector<EncodedImage> encoded_images;
                if (!image_paths.empty()) {
                    if (!model->has_vision()) {
                        std::fprintf(stderr, "Error: --image specified, but loaded model does not have a vision tower.\n");
                        return 1;
                    }
                    for (const auto& ip : image_paths) {
                        std::string url = ip;
                        if (url.rfind("data:", 0) != 0 && url.rfind("file://", 0) != 0 &&
                            url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) {
                            url = "file://" + std::filesystem::absolute(ip).string();
                        }
                        encoded_images.push_back(model->encode_image_url(url));
                    }
                }
                std::vector<int> ids;
                if (!raw_prompt) {
                    std::vector<ChatMessage> msgs;
                    if (!system_prompt.empty()) msgs.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
                    ChatMessage umsg{"user", prompt, {}, {}, {}, {}, {}};
                    if (!encoded_images.empty()) {
                        for (const auto& ei : encoded_images) {
                            ContentPart ip{};
                            ip.is_image = true;
                            ip.image_tokens = ei.num_tokens();
                            umsg.parts.push_back(std::move(ip));
                        }
                        if (!prompt.empty()) {
                            ContentPart tp{};
                            tp.is_image = false;
                            tp.text = prompt;
                            umsg.parts.push_back(std::move(tp));
                        }
                    }
                    msgs.push_back(std::move(umsg));
                    ids = tok.encode_chat_template(msgs, true, effort);
                } else {
                    ids = tok.encode(prompt, true);
                }
                if (ids.empty()) {
                    std::fprintf(stderr, "Empty prompt after tokenization.\n");
                    return 1;
                }
                if (ids.size() > static_cast<size_t>(info.max_seq_len)) {
                    std::fprintf(stderr, "Error: prompt length %zu exceeds --max-seq %d.\n",
                                 ids.size(), info.max_seq_len);
                    return 1;
                }

                PrefixCacheManager disk_cache(cache_dir, cache_max_bytes);
                int start_idx = 0;
                double restore_ms = 0.0;
                if (disk_cache.enabled() && encoded_images.empty()) {
                    auto tr0 = std::chrono::steady_clock::now();
                    std::vector<int> restored;
                    start_idx = disk_cache.try_restore(*model, ids, restored);
                    auto tr1 = std::chrono::steady_clock::now();
                    if (start_idx > 0) restore_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
                }

                Sampler sampler(sc);
                for (int id : ids) sampler.observe(id);

                StepStats pf{};
                int argmax_tok = 0;
                const float* logits = nullptr;
                const size_t min_save_toks = std::max<size_t>(32u, static_cast<size_t>(min_disk_cache_tokens));
                if (!encoded_images.empty()) {
                    logits = model->forward_multimodal(
                        ids.data(), static_cast<int>(ids.size()), encoded_images,
                        sampler.is_greedy() ? &argmax_tok : nullptr, &pf
                    );
                } else if (disk_cache.enabled() && ids.size() >= min_save_toks && start_idx < static_cast<int>(ids.size()) - 1) {
                    int save_len = static_cast<int>(ids.size()) - 1;
                    model->forward(ids.data() + start_idx, save_len - start_idx, nullptr, &pf);
                    std::vector<int> prefix_toks(ids.begin(), ids.begin() + save_len);
                    disk_cache.save(*model, prefix_toks);
                    StepStats tail{};
                    logits = model->forward(ids.data() + save_len, 1, sampler.is_greedy() ? &argmax_tok : nullptr, &tail);
                    pf.gpu_ms += tail.gpu_ms;
                } else {
                    logits = model->forward(
                        ids.data() + start_idx, static_cast<int>(ids.size()) - start_idx,
                        sampler.is_greedy() ? &argmax_tok : nullptr, &pf
                    );
                }
                int next_tok = sampler.is_greedy() ? argmax_tok : sampler.sample(logits, info.vocab_size);

                int generated = 0;
                int mtp_acc = 0, mtp_dft = 0, mtp_rounds = 0, pld_hits = 0;
                auto t_dec0 = std::chrono::steady_clock::now();

                auto emit_tok = [&](int t) -> bool {
                    if (is_eos_token(t, info.eos_token_ids)) return false;
                    std::string piece = tok.decode_token(t, true);
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                    ++generated;
                    return generated < max_tokens;
                };

                bool keep = (max_tokens > 0) ? emit_tok(next_tok) : false;
                std::vector<int> batch;
                while (keep) {
                    if (model->position() >= info.max_seq_len) break;
                    sampler.observe(next_tok);
                    const int rem_toks = max_tokens - generated;
                    const bool allow_spec = (rem_toks >= 2);
                    if (allow_spec && sampler.is_greedy() && model->has_mtp()) {
                        model->set_max_spec_tokens(rem_toks);
                        batch.clear();
                        StepStats ms{};
                        model->forward_mtp_greedy(next_tok, batch, &ms);
                        mtp_acc += ms.mtp_accepted;
                        mtp_dft += ms.mtp_drafted;
                        pld_hits += ms.pld_hits;
                        ++mtp_rounds;
                        for (size_t j = 0; j < batch.size(); ++j) {
                            if (j + 1 < batch.size()) sampler.observe(batch[j]);
                            keep = emit_tok(batch[j]);
                            if (!keep) break;
                        }
                        next_tok = batch.back();
                    } else if (allow_spec && !sampler.is_greedy() && model->supports_mtp_sampled()) {
                        model->set_max_spec_tokens(rem_toks);
                        batch.clear();
                        StepStats ms{};
                        model->forward_mtp_sampled(next_tok, sampler, batch, &ms);
                        mtp_acc += ms.mtp_accepted;
                        mtp_dft += ms.mtp_drafted;
                        pld_hits += ms.pld_hits;
                        ++mtp_rounds;
                        for (size_t j = 0; j < batch.size(); ++j) {
                            keep = emit_tok(batch[j]);
                            if (!keep) break;
                        }
                        next_tok = batch.back();
                    } else if (sampler.is_greedy()) {
                        next_tok = model->forward_greedy(next_tok);
                        keep = emit_tok(next_tok);
                    } else {
                        const float* lg = model->forward(&next_tok, 1);
                        next_tok = sampler.sample(lg, info.vocab_size);
                        keep = emit_tok(next_tok);
                    }
                }
                model->set_max_spec_tokens(0);
                auto t_dec1 = std::chrono::steady_clock::now();
                double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
                std::printf("\n");
                std::fprintf(stderr,
                    "\n[stats] prefill: %zu tok (cached=%d, rest=%.1fms) in %.1f ms (%.1f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s)",
                    ids.size(), start_idx, restore_ms, pf.gpu_ms,
                    (pf.gpu_ms > 0.0) ? ((ids.size() - start_idx) / (pf.gpu_ms / 1000.0)) : 0.0,
                    generated, dec_s * 1000.0, (generated > 1 && dec_s > 0.0) ? ((generated - 1) / dec_s) : 0.0);
                if (mtp_dft > 0) {
                    std::fprintf(stderr, " | spec: %d/%d (%.1f%%, %.2f tok/rnd, pld=%d)",
                                 mtp_acc, mtp_dft, 100.0 * mtp_acc / mtp_dft,
                                 static_cast<double>(generated - 1) / std::max(1, mtp_rounds), pld_hits);
                }
                std::fprintf(stderr, "\n");
                return 0;
            }
        }

        if (cmd == "chat") {
            std::vector<ChatMessage> history;
            if (!system_prompt.empty()) history.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
            std::vector<int> cached_ids;
            size_t sampler_observed_len = 0;
            PrefixCacheManager disk_cache(cache_dir, cache_max_bytes);
            Sampler sampler(sc);
            const bool is_inkling = (info.arch == "inkling2");
            auto is_thinking_effort = [](const std::string& eff) {
                std::string lo = eff;
                for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                return !(lo.empty() || lo == "none" || lo == "off");
            };
            const bool thinking_enabled = is_thinking_effort(effort);

            std::fprintf(stderr, "Interactive chat started. Type /reset to clear context, /quit to exit.\n");
            std::string line;
            while (true) {
                std::fprintf(stderr, "\n> ");
                if (!std::getline(std::cin, line)) break;
                if (line == "/quit" || line == "/exit") break;
                if (line == "/reset") {
                    history.clear();
                    if (!system_prompt.empty()) history.push_back(ChatMessage{"system", system_prompt, {}, {}, {}, {}, {}});
                    cached_ids.clear();
                    sampler_observed_len = 0;
                    model->reset();
                    model->clear_ram_snapshots();
                    sampler.reset(sc.seed);
                    std::fprintf(stderr, "[context cleared]\n");
                    continue;
                }
                if (line.empty()) continue;

                @autoreleasepool {
                    history.push_back(ChatMessage{"user", line, {}, {}, {}, {}, {}});
                    std::vector<int> ids = tok.encode_chat_template(history, true, effort);
                    if (ids.size() > static_cast<size_t>(info.max_seq_len)) {
                        history.pop_back();
                        std::fprintf(stderr, "[error: prompt length %zu exceeds --max-seq %d; type /reset to clear context]\n",
                                     ids.size(), info.max_seq_len);
                        continue;
                    }

                    int start_idx = 0;
                    if (!cached_ids.empty() &&
                        cached_ids.size() == static_cast<size_t>(model->position()) &&
                        ids.size() > cached_ids.size() &&
                        std::equal(cached_ids.begin(), cached_ids.end(), ids.begin())) {
                        start_idx = static_cast<int>(cached_ids.size());
                    } else {
                        // Try sub-ms RAM snapshot rollback before resetting to 0 / SSD disk cache
                        bool ram_hit = false;
                        if (ids.size() >= 2) {
                            std::vector<int> restored;
                            int n_ram = model->restore_best_ram_snapshot(ids, restored);
                            if (n_ram > 0 && static_cast<size_t>(n_ram) < ids.size() &&
                                restored.size() == static_cast<size_t>(n_ram) &&
                                n_ram == model->position()) {
                                cached_ids = std::move(restored);
                                start_idx = n_ram;
                                ram_hit = true;
                                if (disk_cache.enabled()) {
                                    disk_cache.touch_prefix(*model, cached_ids);
                                }
                            }
                        }
                        if (!ram_hit) {
                            model->reset();
                            cached_ids.clear();
                            if (disk_cache.enabled()) {
                                std::vector<int> restored;
                                int n_rest = disk_cache.try_restore(*model, ids, restored);
                                if (n_rest > 0 && static_cast<size_t>(n_rest) < ids.size() &&
                                    restored.size() == static_cast<size_t>(n_rest) &&
                                    n_rest == model->position()) {
                                    cached_ids = std::move(restored);
                                    start_idx = n_rest;
                                } else if (n_rest > 0 || model->position() != 0) {
                                    model->reset();
                                }
                            }
                        }
                    }

                    // Observe prompt/user tokens in sampler so --presence-penalty behaves consistently with run/serve
                    if (static_cast<size_t>(start_idx) < sampler_observed_len) {
                        sampler.reset(sc.seed);
                        sampler_observed_len = 0;
                    }
                    for (size_t k = sampler_observed_len; k < ids.size(); ++k) {
                        sampler.observe(ids[k]);
                    }
                    sampler_observed_len = ids.size();

                    StepStats pf{};
                    int argmax_tok = 0;
                    const float* logits = model->forward(
                        ids.data() + start_idx, static_cast<int>(ids.size()) - start_idx,
                        sampler.is_greedy() ? &argmax_tok : nullptr, &pf
                    );
                    cached_ids = ids;
                    if (cached_ids.size() >= 32 && static_cast<int>(cached_ids.size()) == model->position()) {
                        model->save_ram_snapshot(cached_ids, {}, /*pin_priority=*/1);
                    }
                    const int remaining_ctx = std::max(0, info.max_seq_len - model->position());
                    const int eff_max_tokens = std::min(max_tokens, remaining_ctx);
                    int next_tok = (eff_max_tokens > 0)
                        ? (sampler.is_greedy() ? argmax_tok : sampler.sample(logits, info.vocab_size))
                        : 0;

                    std::string reply_raw;
                    std::string inkling_reasoning;
                    std::string inkling_content;
                    bool inkling_in_think = thinking_enabled;
                    int gen = 0;
                    int mtp_acc = 0, mtp_dft = 0;
                    auto t0 = std::chrono::steady_clock::now();

                    auto emit_chat = [&](int t, bool& was_emitted) -> bool {
                        was_emitted = false;
                        if (is_eos_token(t, info.eos_token_ids)) return false;
                        if (is_inkling) {
                            std::string raw_sp = tok.decode_token(t, false);
                            if (raw_sp == "<|content_model_end_sampling|>") return false;
                            if (raw_sp == "<|content_thinking|>") { inkling_in_think = true; ++gen; was_emitted = true; return gen < eff_max_tokens; }
                            if (raw_sp == "<|content_text|>") { inkling_in_think = false; ++gen; was_emitted = true; return gen < eff_max_tokens; }
                            if (tok.is_special(t)) { ++gen; was_emitted = true; return gen < eff_max_tokens; }
                            std::string piece = tok.decode_token(t, true);
                            if (inkling_in_think) inkling_reasoning += piece;
                            else inkling_content += piece;
                            std::fwrite(piece.data(), 1, piece.size(), stdout);
                            std::fflush(stdout);
                            ++gen;
                            was_emitted = true;
                            return gen < eff_max_tokens;
                        }
                        std::string piece = tok.decode_token(t, true);
                        reply_raw += piece;
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                        ++gen;
                        was_emitted = true;
                        return gen < eff_max_tokens;
                    };

                    bool first_emitted = false;
                    bool keep = (eff_max_tokens > 0) ? emit_chat(next_tok, first_emitted) : false;
                    std::vector<int> batch;
                    const int spec_max_batch = std::max(8, model->mtp_depth() + 1);
                    while (keep) {
                        if (model->position() >= info.max_seq_len) break;
                        sampler.observe(next_tok);
                        const int rem_toks = eff_max_tokens - gen;
                        const bool allow_spec = is_inkling ? (rem_toks >= spec_max_batch) : (rem_toks >= 2);
                        if (allow_spec && sampler.is_greedy() && model->has_mtp()) {
                            model->set_max_spec_tokens(rem_toks);
                            batch.clear();
                            StepStats ms{};
                            model->forward_mtp_greedy(next_tok, batch, &ms);
                            mtp_acc += ms.mtp_accepted;
                            mtp_dft += ms.mtp_drafted;
                            cached_ids.push_back(next_tok);
                            for (size_t j = 0; j < batch.size(); ++j) {
                                if (j + 1 < batch.size()) sampler.observe(batch[j]);
                                bool emitted_j = false;
                                keep = emit_chat(batch[j], emitted_j);
                                if (emitted_j && j + 1 < batch.size()) cached_ids.push_back(batch[j]);
                                if (!keep) break;
                            }
                            next_tok = batch.back();
                        } else if (allow_spec && !sampler.is_greedy() && model->supports_mtp_sampled()) {
                            model->set_max_spec_tokens(rem_toks);
                            batch.clear();
                            StepStats ms{};
                            model->forward_mtp_sampled(next_tok, sampler, batch, &ms);
                            mtp_acc += ms.mtp_accepted;
                            mtp_dft += ms.mtp_drafted;
                            cached_ids.push_back(next_tok);
                            for (size_t j = 0; j < batch.size(); ++j) {
                                bool emitted_j = false;
                                keep = emit_chat(batch[j], emitted_j);
                                if (emitted_j && j + 1 < batch.size()) cached_ids.push_back(batch[j]);
                                if (!keep) break;
                            }
                            next_tok = batch.back();
                        } else if (sampler.is_greedy()) {
                            cached_ids.push_back(next_tok);
                            next_tok = model->forward_greedy(next_tok);
                            bool emitted_n = false;
                            keep = emit_chat(next_tok, emitted_n);
                        } else {
                            cached_ids.push_back(next_tok);
                            const float* lg = model->forward(&next_tok, 1);
                            next_tok = sampler.sample(lg, info.vocab_size);
                            bool emitted_n = false;
                            keep = emit_chat(next_tok, emitted_n);
                        }
                    }
                    model->set_max_spec_tokens(0);
                    if (static_cast<int>(cached_ids.size()) != model->position()) {
                        cached_ids.clear();
                    } else if (cached_ids.size() >= 32) {
                        model->save_ram_snapshot(cached_ids, {}, /*pin_priority=*/1);
                    }
                    const size_t min_chat_save_toks = std::max<size_t>(64u, static_cast<size_t>(min_disk_cache_tokens));
                    if (disk_cache.enabled() && cached_ids.size() >= min_chat_save_toks &&
                        static_cast<int>(cached_ids.size()) == model->position()) {
                        disk_cache.save(*model, cached_ids);
                    }
                    sampler_observed_len = cached_ids.size();

                    auto t1 = std::chrono::steady_clock::now();
                    double dt = std::chrono::duration<double>(t1 - t0).count();
                    std::printf("\n");
                    std::fprintf(stderr, "[prefill +%d tok in %.0fms | %d tok @ %.1f tok/s",
                                 static_cast<int>(ids.size()) - start_idx, pf.gpu_ms, gen,
                                 (gen > 1 && dt > 0) ? ((gen - 1) / dt) : 0.0);
                    if (mtp_dft > 0) {
                        std::fprintf(stderr, " | spec %d/%d", mtp_acc, mtp_dft);
                    }
                    std::fprintf(stderr, "]\n");

                    // Separate <think>...</think> into reasoning_content vs content so next turn's chat template
                    // never injects stray </think> into content or breaks KV prefix cache matching!
                    std::string clean_reasoning;
                    std::string clean_content;
                    if (is_inkling) {
                        clean_reasoning = std::move(inkling_reasoning);
                        clean_content = std::move(inkling_content);
                    } else if (info.arch == "gemma4") {
                        std::string s = std::move(reply_raw);
                        if (s.rfind("<|channel>thought\n", 0) == 0) {
                            s.erase(0, 18);
                        } else if (s.rfind("thought\n", 0) == 0 && thinking_enabled) {
                            s.erase(0, 8);
                        }
                        size_t close_pos = s.find("<channel|>");
                        if (close_pos != std::string::npos) {
                            clean_reasoning = s.substr(0, close_pos);
                            clean_content = s.substr(close_pos + 10);
                        } else if (thinking_enabled) {
                            clean_reasoning = std::move(s);
                        } else {
                            clean_content = std::move(s);
                        }
                    } else {
                        std::string s = std::move(reply_raw);
                        const bool chat_opens_think =
                            (info.arch == "qwen38" || info.arch == "qwen4exp" ||
                             info.arch == "qwen3_5" || info.arch == "qwen3_5_moe" ||
                             info.arch == "qwen3" || info.arch == "qwen3_moe");
                        if (s.rfind("<think>", 0) == 0) {
                            s.erase(0, 7);
                            size_t close_pos = s.find("</think>");
                            if (close_pos != std::string::npos) {
                                clean_reasoning = s.substr(0, close_pos);
                                clean_content = s.substr(close_pos + 8);
                            } else {
                                clean_reasoning = std::move(s);
                            }
                        } else if (thinking_enabled && chat_opens_think) {
                            size_t close_pos = s.find("</think>");
                            if (close_pos != std::string::npos) {
                                clean_reasoning = s.substr(0, close_pos);
                                clean_content = s.substr(close_pos + 8);
                            } else {
                                clean_reasoning = std::move(s);
                            }
                        } else {
                            clean_content = std::move(s);
                        }
                        auto trim_newlines = [](std::string& str) {
                            size_t a = 0;
                            while (a < str.size() && (str[a] == '\n' || str[a] == '\r')) ++a;
                            if (a > 0) str.erase(0, a);
                            while (!str.empty() && (str.back() == '\n' || str.back() == '\r')) str.pop_back();
                        };
                        trim_newlines(clean_reasoning);
                        size_t lead = 0;
                        while (lead < clean_content.size() && (clean_content[lead] == '\n' || clean_content[lead] == '\r')) ++lead;
                        if (lead > 0) clean_content.erase(0, lead);
                    }
                    history.push_back(ChatMessage{"assistant", std::move(clean_content), std::move(clean_reasoning), {}, {}, {}, {}});
                }
            }
            return 0;
        }

        std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal: %s\n", ex.what());
        return 1;
    }
}
