#include "gguf_loader.hpp"
#include "ggml_grids.hpp"
#include "json.hpp"
#include "ollama_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

constexpr uint32_t GGUF_TYPE_UINT8   = 0;
constexpr uint32_t GGUF_TYPE_INT8    = 1;
constexpr uint32_t GGUF_TYPE_UINT16  = 2;
constexpr uint32_t GGUF_TYPE_INT16   = 3;
constexpr uint32_t GGUF_TYPE_UINT32  = 4;
constexpr uint32_t GGUF_TYPE_INT32   = 5;
constexpr uint32_t GGUF_TYPE_FLOAT32 = 6;
constexpr uint32_t GGUF_TYPE_BOOL    = 7;
constexpr uint32_t GGUF_TYPE_STRING  = 8;
constexpr uint32_t GGUF_TYPE_ARRAY   = 9;
constexpr uint32_t GGUF_TYPE_UINT64  = 10;
constexpr uint32_t GGUF_TYPE_INT64   = 11;
constexpr uint32_t GGUF_TYPE_FLOAT64 = 12;

uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

std::string sanitize_id_gguf(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '.' || c == '_' || c == '-') out.push_back(static_cast<char>(c));
        else out.push_back('-');
    }
    while (!out.empty() && out.front() == '-') out.erase(out.begin());
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out.empty() ? std::string("gguf-model") : out;
}

bool file_starts_with_gguf(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    char magic[4] = {};
    ssize_t r = ::pread(fd, magic, 4, 0);
    ::close(fd);
    return r == 4 && std::memcmp(magic, "GGUF", 4) == 0;
}

// Buffered sequential reader over an fd (handles >4 GiB files with uint64_t offsets)
struct BufferedFdReader {
    int fd = -1;
    uint64_t file_size = 0;
    uint64_t pos = 0;
    uint64_t buf_start = 0;
    size_t buf_len = 0;
    std::vector<uint8_t> buf;

    explicit BufferedFdReader(const std::string& path) : buf(256u * 1024u) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open GGUF file: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 24) {
            ::close(fd);
            fd = -1;
            throw std::runtime_error("Invalid GGUF file: " + path);
        }
        file_size = static_cast<uint64_t>(st.st_size);
    }
    ~BufferedFdReader() {
        if (fd >= 0) ::close(fd);
    }
    BufferedFdReader(const BufferedFdReader&) = delete;
    BufferedFdReader& operator=(const BufferedFdReader&) = delete;

    void read_exact(void* dst, size_t n) {
        uint8_t* out = reinterpret_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos >= buf_start && pos < buf_start + buf_len) {
                size_t avail = static_cast<size_t>((buf_start + buf_len) - pos);
                size_t take = std::min(avail, n);
                std::memcpy(out, buf.data() + (pos - buf_start), take);
                out += take;
                pos += take;
                n -= take;
                continue;
            }
            if (n >= buf.size()) {
                ssize_t r = ::pread(fd, out, n, static_cast<off_t>(pos));
                if (r <= 0) throw std::runtime_error("Unexpected EOF reading GGUF");
                out += static_cast<size_t>(r);
                pos += static_cast<uint64_t>(r);
                n -= static_cast<size_t>(r);
                continue;
            }
            ssize_t r = ::pread(fd, buf.data(), buf.size(), static_cast<off_t>(pos));
            if (r <= 0) throw std::runtime_error("Unexpected EOF reading GGUF");
            buf_start = pos;
            buf_len = static_cast<size_t>(r);
        }
    }

    void skip(uint64_t n) {
        if (n > file_size || pos > file_size - n) {
            throw std::runtime_error("Unexpected EOF skipping in GGUF");
        }
        pos += n;
    }

    template <typename T>
    T read_pod() {
        T v{};
        read_exact(&v, sizeof(T));
        return v;
    }

    std::string read_string() {
        uint64_t len = read_pod<uint64_t>();
        if (len > (64ull << 20)) throw std::runtime_error("GGUF string too large");
        std::string s(static_cast<size_t>(len), '\0');
        if (len > 0) read_exact(s.data(), static_cast<size_t>(len));
        return s;
    }
};

size_t gguf_scalar_size(uint32_t vtype) {
    switch (vtype) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

void skip_gguf_value(BufferedFdReader& r, uint32_t vtype) {
    size_t sz = gguf_scalar_size(vtype);
    if (sz > 0) {
        r.skip(sz);
        return;
    }
    if (vtype == GGUF_TYPE_STRING) {
        uint64_t len = r.read_pod<uint64_t>();
        r.skip(len);
        return;
    }
    if (vtype == GGUF_TYPE_ARRAY) {
        uint32_t et = r.read_pod<uint32_t>();
        uint64_t cnt = r.read_pod<uint64_t>();
        size_t esz = gguf_scalar_size(et);
        if (esz > 0) {
            r.skip(cnt * esz);
            return;
        }
        for (uint64_t i = 0; i < cnt; ++i) skip_gguf_value(r, et);
        return;
    }
    throw std::runtime_error("Unknown GGUF value type: " + std::to_string(vtype));
}

int64_t read_gguf_int(BufferedFdReader& r, uint32_t vtype) {
    switch (vtype) {
        case GGUF_TYPE_UINT8:  return r.read_pod<uint8_t>();
        case GGUF_TYPE_INT8:   return r.read_pod<int8_t>();
        case GGUF_TYPE_UINT16: return r.read_pod<uint16_t>();
        case GGUF_TYPE_INT16:  return r.read_pod<int16_t>();
        case GGUF_TYPE_UINT32: return r.read_pod<uint32_t>();
        case GGUF_TYPE_INT32:  return r.read_pod<int32_t>();
        case GGUF_TYPE_UINT64: return static_cast<int64_t>(r.read_pod<uint64_t>());
        case GGUF_TYPE_INT64:  return r.read_pod<int64_t>();
        case GGUF_TYPE_BOOL:   return r.read_pod<uint8_t>() ? 1 : 0;
        default:
            skip_gguf_value(r, vtype);
            return 0;
    }
}

double read_gguf_double(BufferedFdReader& r, uint32_t vtype) {
    switch (vtype) {
        case GGUF_TYPE_FLOAT32: return static_cast<double>(r.read_pod<float>());
        case GGUF_TYPE_FLOAT64: return r.read_pod<double>();
        default:                return static_cast<double>(read_gguf_int(r, vtype));
    }
}

void write_json_escaped(std::ostream& os, const std::string& s) {
    os.put('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\b': os << "\\b";  break;
            case '\f': os << "\\f";  break;
            case '\n': os << "\\n";  break;
            case '\r': os << "\\r";  break;
            case '\t': os << "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    os << buf;
                } else {
                    os.put(static_cast<char>(c));
                }
        }
    }
    os.put('"');
}

// Discover shard paths and display name for a GGUF spec
bool resolve_gguf_shards(const std::string& spec,
                         std::vector<std::string>& out_shards,
                         std::string& out_display_name) {
    out_shards.clear();
    if (spec.empty()) return false;

    // 1. Ollama URI or manifest pointing to a GGUF model blob
    if (is_ollama_model_spec(spec)) {
        try {
            OllamaManifest om = parse_ollama_manifest(spec);
            if (om.is_gguf && !om.gguf_blob_path.empty() && file_starts_with_gguf(om.gguf_blob_path)) {
                out_shards.push_back(om.gguf_blob_path);
                out_display_name = om.display_name;
                return true;
            }
        } catch (...) {
            return false;
        }
        return false;
    }

    std::error_code ec;
    // 2. Direct .gguf file (auto-discovers split shards *-00001-of-0000N.gguf)
    if (fs::is_regular_file(spec, ec) && !ec) {
        if (!file_starts_with_gguf(spec)) return false;
        fs::path p(spec);
        std::string fname = p.filename().string();
        std::string stem = p.stem().string();

        // Check for split pattern "<base>-NNNNN-of-MMMMM.gguf"
        const size_t of_pos = stem.rfind("-of-");
        if (of_pos != std::string::npos && of_pos >= 6 && stem.size() == of_pos + 9) {
            const size_t idx_dash = of_pos - 6;
            if (stem[idx_dash] == '-') {
                bool digits_ok = true;
                for (size_t i = idx_dash + 1; i < of_pos; ++i) {
                    if (!std::isdigit(static_cast<unsigned char>(stem[i]))) digits_ok = false;
                }
                for (size_t i = of_pos + 4; i < stem.size(); ++i) {
                    if (!std::isdigit(static_cast<unsigned char>(stem[i]))) digits_ok = false;
                }
                if (digits_ok) {
                    int total = std::atoi(stem.substr(of_pos + 4).c_str());
                    std::string base = stem.substr(0, idx_dash);
                    if (total >= 2 && total <= 999) {
                        std::vector<std::string> found;
                        for (int si = 1; si <= total; ++si) {
                            char buf[32];
                            std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", si, total);
                            fs::path cand = p.parent_path() / (base + buf);
                            if (fs::is_regular_file(cand, ec) && !ec) {
                                found.push_back(cand.string());
                            }
                        }
                        if (static_cast<int>(found.size()) == total) {
                            out_shards = std::move(found);
                            out_display_name = sanitize_id_gguf(base);
                            return true;
                        }
                    }
                }
            }
        }
        out_shards.push_back(spec);
        out_display_name = sanitize_id_gguf(stem);
        return true;
    }

    // 3. Directory containing .gguf files (and no config.json)
    if (fs::is_directory(spec, ec) && !ec) {
        if (fs::is_regular_file(fs::path(spec) / "config.json", ec) && !ec) return false;
        std::vector<std::string> gfiles;
        for (auto it = fs::directory_iterator(spec, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) continue;
            if (it->path().extension() == ".gguf") {
                std::string fn = it->path().filename().string();
                if (fn.find("mmproj") != std::string::npos) continue;
                gfiles.push_back(it->path().string());
            }
        }
        if (gfiles.empty()) return false;
        std::sort(gfiles.begin(), gfiles.end());
        out_shards = std::move(gfiles);
        out_display_name = sanitize_id_gguf(fs::path(spec).filename().string());
        return true;
    }

    return false;
}

std::string default_gguf_meta_root() {
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') return std::string(home) + "/.cache/rawmetal/gguf-meta";
    return "/tmp/rawmetal-gguf-meta";
}

// Map a GGUF tensor name to canonical rawmetal key + flags for qwen35 / qwen35moe
bool map_qwen35_gguf_tensor(const std::string& gname,
                            int num_layers,
                            int nextn_layers,
                            bool is_moe,
                            std::string& out_canon,
                            bool& out_q4,
                            bool& out_moe_3d,
                            bool& out_router,
                            bool& out_ssm_a,
                            GgufVHeadPerm& out_vperm) {
    out_q4 = false;
    out_moe_3d = false;
    out_router = false;
    out_ssm_a = false;
    out_vperm = GgufVHeadPerm::NONE;

    if (gname == "token_embd.weight") {
        out_canon = "model.embed_tokens";
        out_q4 = true;
        return true;
    }
    if (gname == "output.weight") {
        out_canon = "lm_head";
        out_q4 = true;
        return true;
    }
    if (gname == "output_norm.weight") {
        out_canon = "model.norm.weight";
        return true;
    }

    if (gname.rfind("blk.", 0) != 0) return false;
    const size_t dot2 = gname.find('.', 4);
    if (dot2 == std::string::npos) return false;
    const int blk_idx = std::atoi(gname.substr(4, dot2 - 4).c_str());
    const std::string suf = gname.substr(dot2 + 1);

    // Bundled MTP layer: blk.<num_layers>.*
    const bool is_mtp = (nextn_layers > 0 && blk_idx == num_layers);
    if (blk_idx < 0 || (!is_mtp && blk_idx >= num_layers)) return false;

    if (is_mtp) {
        if (suf == "nextn.eh_proj.weight") {
            out_canon = "mtp.fc";
            out_q4 = true;
            return true;
        }
        if (suf == "nextn.enorm.weight") {
            out_canon = "mtp.pre_fc_norm_embedding.weight";
            return true;
        }
        if (suf == "nextn.hnorm.weight") {
            out_canon = "mtp.pre_fc_norm_hidden.weight";
            return true;
        }
        if (suf == "nextn.shared_head_norm.weight") {
            out_canon = "mtp.norm.weight";
            return true;
        }
    }

    const std::string lp = is_mtp
        ? std::string("mtp.layers.0.")
        : ("model.layers." + std::to_string(blk_idx) + ".");

    if (suf == "attn_norm.weight")           { out_canon = lp + "input_layernorm.weight"; return true; }
    if (suf == "post_attention_norm.weight") { out_canon = lp + "post_attention_layernorm.weight"; return true; }

    // Linear attention (GatedDeltaNet) — GGUF stores V heads in modulo order (kh = hv % Hk) while HF/rawmetal uses grouped order (kh = hv / (Hv/Hk))
    if (suf == "attn_qkv.weight")   { out_canon = lp + "linear_attn.in_proj_qkv"; out_q4 = true; out_vperm = GgufVHeadPerm::QKV_V_ROWS; return true; }
    if (suf == "attn_gate.weight")  { out_canon = lp + "linear_attn.in_proj_z";   out_q4 = true; out_vperm = GgufVHeadPerm::Z_V_ROWS;   return true; }
    if (suf == "ssm_beta.weight")   { out_canon = lp + "linear_attn.in_proj_b";   out_q4 = true; out_vperm = GgufVHeadPerm::AB_ROWS;    return true; }
    if (suf == "ssm_alpha.weight")  { out_canon = lp + "linear_attn.in_proj_a";   out_q4 = true; out_vperm = GgufVHeadPerm::AB_ROWS;    return true; }
    if (suf == "ssm_out.weight")    { out_canon = lp + "linear_attn.out_proj";    out_q4 = true; out_vperm = GgufVHeadPerm::OUT_V_COLS; return true; }
    if (suf == "ssm_conv1d.weight") { out_canon = lp + "linear_attn.conv1d.weight";              out_vperm = GgufVHeadPerm::QKV_V_ROWS; return true; }
    if (suf == "ssm_a")             { out_canon = lp + "linear_attn.A_log";       out_ssm_a = true; out_vperm = GgufVHeadPerm::VEC_ELEMS; return true; }
    if (suf == "ssm_dt.bias")       { out_canon = lp + "linear_attn.dt_bias";                    out_vperm = GgufVHeadPerm::VEC_ELEMS;  return true; }
    if (suf == "ssm_norm.weight")   { out_canon = lp + "linear_attn.norm.weight"; return true; }

    // Full attention
    if (suf == "attn_q.weight")      { out_canon = lp + "self_attn.q_proj"; out_q4 = true; return true; }
    if (suf == "attn_k.weight")      { out_canon = lp + "self_attn.k_proj"; out_q4 = true; return true; }
    if (suf == "attn_v.weight")      { out_canon = lp + "self_attn.v_proj"; out_q4 = true; return true; }
    if (suf == "attn_output.weight") { out_canon = lp + "self_attn.o_proj"; out_q4 = true; return true; }
    if (suf == "attn_q_norm.weight") { out_canon = lp + "self_attn.q_norm.weight"; return true; }
    if (suf == "attn_k_norm.weight") { out_canon = lp + "self_attn.k_norm.weight"; return true; }

    // Dense MLP
    if (!is_moe) {
        if (suf == "ffn_gate.weight") { out_canon = lp + "mlp.gate_proj"; out_q4 = true; return true; }
        if (suf == "ffn_up.weight")   { out_canon = lp + "mlp.up_proj";   out_q4 = true; return true; }
        if (suf == "ffn_down.weight") { out_canon = lp + "mlp.down_proj"; out_q4 = true; return true; }
        return false;
    }

    // Sparse MoE + Shared Expert
    if (suf == "ffn_gate_inp.weight")       { out_canon = lp + "mlp.gate.weight";               out_router = true; return true; }
    if (suf == "ffn_gate_inp_shexp.weight") { out_canon = lp + "mlp.shared_expert_gate.weight"; out_router = true; return true; }
    if (suf == "ffn_gate_shexp.weight")     { out_canon = lp + "mlp.shared_expert.gate_proj";   out_q4 = true; return true; }
    if (suf == "ffn_up_shexp.weight")       { out_canon = lp + "mlp.shared_expert.up_proj";     out_q4 = true; return true; }
    if (suf == "ffn_down_shexp.weight")     { out_canon = lp + "mlp.shared_expert.down_proj";   out_q4 = true; return true; }
    if (suf == "ffn_gate_exps.weight")      { out_canon = lp + "mlp.switch_mlp.gate_proj";      out_q4 = true; out_moe_3d = true; return true; }
    if (suf == "ffn_up_exps.weight")        { out_canon = lp + "mlp.switch_mlp.up_proj";        out_q4 = true; out_moe_3d = true; return true; }
    if (suf == "ffn_down_exps.weight")      { out_canon = lp + "mlp.switch_mlp.down_proj";      out_q4 = true; out_moe_3d = true; return true; }

    return false;
}

inline float fp16_bits_to_f32(uint16_t h) {
    _Float16 f16;
    std::memcpy(&f16, &h, 2);
    return static_cast<float>(f16);
}

inline uint16_t rd_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t rd_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

constexpr int8_t kValuesIq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

constexpr const char* kRegexQwen35 =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr const char* kRegexQwen2 =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr const char* kRegexCl100k =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

} // namespace

const char* ggml_type_name(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32:     return "F32";
        case GgmlType::F16:     return "F16";
        case GgmlType::BF16:    return "BF16";
        case GgmlType::Q4_0:    return "Q4_0";
        case GgmlType::Q4_1:    return "Q4_1";
        case GgmlType::Q5_0:    return "Q5_0";
        case GgmlType::Q5_1:    return "Q5_1";
        case GgmlType::Q8_0:    return "Q8_0";
        case GgmlType::Q2_K:    return "Q2_K";
        case GgmlType::Q3_K:    return "Q3_K";
        case GgmlType::Q4_K:    return "Q4_K";
        case GgmlType::Q5_K:    return "Q5_K";
        case GgmlType::Q6_K:    return "Q6_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS:  return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ4_NL:  return "IQ4_NL";
        case GgmlType::IQ3_S:   return "IQ3_S";
        case GgmlType::IQ2_S:   return "IQ2_S";
        case GgmlType::IQ4_XS:  return "IQ4_XS";
        case GgmlType::Q2_0:    return "Q2_0";
        default:                return "UNKNOWN";
    }
}

bool ggml_type_supported(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ4_NL:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:
        case GgmlType::Q2_0:
            return true;
        default:
            return false;
    }
}

size_t ggml_row_bytes(uint32_t t, size_t n_elems) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32:     return n_elems * 4u;
        case GgmlType::F16:
        case GgmlType::BF16:    return n_elems * 2u;
        case GgmlType::Q4_0:    return (n_elems / 32u) * 18u;
        case GgmlType::Q4_1:    return (n_elems / 32u) * 20u;
        case GgmlType::Q5_0:    return (n_elems / 32u) * 22u;
        case GgmlType::Q5_1:    return (n_elems / 32u) * 24u;
        case GgmlType::Q8_0:    return (n_elems / 32u) * 34u;
        case GgmlType::IQ4_NL:  return (n_elems / 32u) * 18u;
        case GgmlType::Q2_0:    return (n_elems / 64u) * 18u;
        case GgmlType::Q2_K:    return (n_elems / 256u) * 84u;
        case GgmlType::Q3_K:    return (n_elems / 256u) * 110u;
        case GgmlType::Q4_K:    return (n_elems / 256u) * 144u;
        case GgmlType::Q5_K:    return (n_elems / 256u) * 176u;
        case GgmlType::Q6_K:    return (n_elems / 256u) * 210u;
        case GgmlType::IQ2_XXS: return (n_elems / 256u) * 66u;
        case GgmlType::IQ2_XS:  return (n_elems / 256u) * 74u;
        case GgmlType::IQ2_S:   return (n_elems / 256u) * 82u;
        case GgmlType::IQ3_XXS: return (n_elems / 256u) * 98u;
        case GgmlType::IQ3_S:   return (n_elems / 256u) * 110u;
        case GgmlType::IQ4_XS:  return (n_elems / 256u) * 136u;
        default:
            throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

void gguf_dequantize_row_to_f32(uint32_t t, const uint8_t* src, float* dst, size_t n_elems) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32: {
            std::memcpy(dst, src, n_elems * sizeof(float));
            return;
        }
        case GgmlType::F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n_elems; ++i) dst[i] = fp16_bits_to_f32(p[i]);
            return;
        }
        case GgmlType::BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n_elems; ++i) {
                uint32_t u = static_cast<uint32_t>(p[i]) << 16;
                std::memcpy(dst + i, &u, 4);
            }
            return;
        }
        case GgmlType::Q4_0: {
            const size_t nb = n_elems / 32u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 18u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                float* y = dst + i * 32u;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = static_cast<float>(static_cast<int>(b[2 + j] & 15u) - 8) * d;
                    y[j + 16] = static_cast<float>(static_cast<int>(b[2 + j] >> 4) - 8) * d;
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            const size_t nb = n_elems / 32u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 20u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                const float m = fp16_bits_to_f32(rd_u16_le(b + 2));
                float* y = dst + i * 32u;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = static_cast<float>(b[4 + j] & 15u) * d + m;
                    y[j + 16] = static_cast<float>(b[4 + j] >> 4) * d + m;
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            const size_t nb = n_elems / 32u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 22u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                uint32_t h = 0;
                std::memcpy(&h, b + 2, 4);
                const uint8_t* qs = b + 6;
                float* y = dst + i * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>((qs[j] & 15u) | (((h >> j) & 1u) << 4));
                    const int x1 = static_cast<int>((qs[j] >> 4) | (((h >> (j + 16)) & 1u) << 4));
                    y[j]      = static_cast<float>(x0 - 16) * d;
                    y[j + 16] = static_cast<float>(x1 - 16) * d;
                }
            }
            return;
        }
        case GgmlType::Q5_1: {
            const size_t nb = n_elems / 32u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 24u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                const float m = fp16_bits_to_f32(rd_u16_le(b + 2));
                uint32_t h = 0;
                std::memcpy(&h, b + 4, 4);
                const uint8_t* qs = b + 8;
                float* y = dst + i * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>((qs[j] & 15u) | (((h >> j) & 1u) << 4));
                    const int x1 = static_cast<int>((qs[j] >> 4) | (((h >> (j + 16)) & 1u) << 4));
                    y[j]      = static_cast<float>(x0) * d + m;
                    y[j + 16] = static_cast<float>(x1) * d + m;
                }
            }
            return;
        }
        case GgmlType::Q8_0: {
            const size_t nb = n_elems / 32u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 34u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
                float* y = dst + i * 32u;
                for (int j = 0; j < 32; ++j) y[j] = static_cast<float>(qs[j]) * d;
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            const size_t nb = n_elems / 32u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 18u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                float* y = dst + i * 32u;
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * static_cast<float>(kValuesIq4nl[b[2 + j] & 15u]);
                    y[j + 16] = d * static_cast<float>(kValuesIq4nl[b[2 + j] >> 4]);
                }
            }
            return;
        }
        case GgmlType::IQ4_XS: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 136u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                const uint16_t sh = rd_u16_le(b + 2);
                const uint8_t* sl = b + 4;
                const uint8_t* qs = b + 8;
                float* y = dst + i * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 15u) |
                                                    (((sh >> (2 * ib)) & 3u) << 4));
                    const float dl = d * static_cast<float>(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j]      = dl * static_cast<float>(kValuesIq4nl[qs[j] & 15u]);
                        y[j + 16] = dl * static_cast<float>(kValuesIq4nl[qs[j] >> 4]);
                    }
                    y += 32;
                    qs += 16;
                }
            }
            return;
        }
        case GgmlType::Q2_K: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 84u;
                const float d  = fp16_bits_to_f32(rd_u16_le(b + 80));
                const float mn = fp16_bits_to_f32(rd_u16_le(b + 82));
                const uint8_t* q = b + 16;
                float* y = dst + i * 256u;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = b[is++];
                        float dl = d * static_cast<float>(sc & 0x0Fu);
                        float ml = mn * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                        sc = b[is++];
                        dl = d * static_cast<float>(sc & 0x0Fu);
                        ml = mn * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GgmlType::Q3_K: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 110u;
                const uint8_t* hm = b;
                const uint8_t* q = b + 32;
                const float d_all = fp16_bits_to_f32(rd_u16_le(b + 108));
                uint32_t aux[4] = {0, 0, 0, 0};
                std::memcpy(aux, b + 96, 12);
                const uint32_t tmp = aux[2];
                const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
                float* y = dst + i * 256u;
                int is = 0;
                uint8_t m = 1;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                        }
                        dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                        }
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                    q += 32;
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 144u;
                const float d  = fp16_bits_to_f32(rd_u16_le(b));
                const float mn = fp16_bits_to_f32(rd_u16_le(b + 2));
                const uint8_t* sc = b + 4;
                const uint8_t* q  = b + 16;
                float* y = dst + i * 256u;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t s1, m1u, s2, m2u;
                    get_scale_min_k4(is,     sc, s1, m1u);
                    get_scale_min_k4(is + 1, sc, s2, m2u);
                    const float d1 = d * static_cast<float>(s1), m1 = mn * static_cast<float>(m1u);
                    const float d2 = d * static_cast<float>(s2), m2 = mn * static_cast<float>(m2u);
                    for (int l = 0; l < 32; ++l) y[l]      = d1 * static_cast<float>(q[l] & 15u) - m1;
                    for (int l = 0; l < 32; ++l) y[l + 32] = d2 * static_cast<float>(q[l] >> 4)  - m2;
                    y += 64;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 176u;
                const float d  = fp16_bits_to_f32(rd_u16_le(b));
                const float mn = fp16_bits_to_f32(rd_u16_le(b + 2));
                const uint8_t* sc = b + 4;
                const uint8_t* qh = b + 16;
                const uint8_t* ql = b + 48;
                float* y = dst + i * 256u;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t s1, m1u, s2, m2u;
                    get_scale_min_k4(is,     sc, s1, m1u);
                    get_scale_min_k4(is + 1, sc, s2, m2u);
                    const float d1 = d * static_cast<float>(s1), m1 = mn * static_cast<float>(m1u);
                    const float d2 = d * static_cast<float>(s2), m2 = mn * static_cast<float>(m2u);
                    for (int l = 0; l < 32; ++l) {
                        y[l]      = d1 * static_cast<float>((ql[l] & 15u) + ((qh[l] & u1) ? 16u : 0u)) - m1;
                        y[l + 32] = d2 * static_cast<float>((ql[l] >> 4)  + ((qh[l] & u2) ? 16u : 0u)) - m2;
                    }
                    y += 64;
                    ql += 32;
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b  = src + i * 210u;
                const uint8_t* ql = b;
                const uint8_t* qh = b + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192);
                const float    d  = fp16_bits_to_f32(rd_u16_le(b + 208));
                float* y = dst + i * 256u;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l] & 15u)      | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 15u) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l] >> 4)       | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l]      = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        case GgmlType::Q2_0: {
            const size_t nb = n_elems / 64u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 18u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                float* y = dst + i * 64u;
                for (int ui = 0; ui < 4; ++ui) {
                    const uint16_t a = rd_u16_le(b + 2 + 4 * ui);
                    const uint16_t c = rd_u16_le(b + 4 + 4 * ui);
                    for (int j = 0; j < 8; ++j) {
                        y[16 * ui + j]     = d * (static_cast<float>((a >> (2 * j)) & 3u) - 1.0f);
                        y[16 * ui + 8 + j] = d * (static_cast<float>((c >> (2 * j)) & 3u) - 1.0f);
                    }
                }
            }
            return;
        }
        case GgmlType::IQ2_XXS: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 66u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                float* y = dst + i * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t a0 = rd_u32_le(b + 2 + 8 * ib);
                    const uint32_t a1 = rd_u32_le(b + 2 + 8 * ib + 4);
                    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx = (a0 >> (8 * l)) & 255u;
                        const uint8_t s = ggml_grids::ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
                        const uint64_t g = ggml_grids::iq2xxs_grid[idx];
                        for (int j = 0; j < 8; ++j) {
                            const float v = static_cast<float>((g >> (8 * j)) & 0xFFu);
                            y[32 * ib + 8 * l + j] = db * ((s & (1u << j)) ? -v : v);
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::IQ2_XS: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 74u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                float* y = dst + i * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t sc = b[66 + ib];
                    for (int h = 0; h < 2; ++h) {
                        const float db = d * (0.5f + static_cast<float>((sc >> (4 * h)) & 15u)) * 0.25f;
                        for (int l2 = 0; l2 < 2; ++l2) {
                            const uint16_t v = rd_u16_le(b + 2 + 2 * (4 * ib + 2 * h + l2));
                            const uint32_t idx = v & 511u;
                            const uint8_t s = ggml_grids::ksigns_iq2xs[v >> 9];
                            const uint64_t g = ggml_grids::iq2xs_grid[idx];
                            for (int j = 0; j < 8; ++j) {
                                const float gv = static_cast<float>((g >> (8 * j)) & 0xFFu);
                                y[32 * ib + 16 * h + 8 * l2 + j] = db * ((s & (1u << j)) ? -gv : gv);
                            }
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::IQ2_S: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 82u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                float* y = dst + i * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t qh = b[66 + ib];
                    const uint8_t sc = b[74 + ib];
                    for (int h = 0; h < 2; ++h) {
                        const float db = d * (0.5f + static_cast<float>((sc >> (4 * h)) & 15u)) * 0.25f;
                        for (int l2 = 0; l2 < 2; ++l2) {
                            const int l = 2 * h + l2;
                            const uint32_t idx = static_cast<uint32_t>(b[2 + 4 * ib + l]) |
                                                 ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
                            const uint8_t s = b[2 + 32 + 4 * ib + l];
                            const uint64_t g = ggml_grids::iq2s_grid[idx];
                            for (int j = 0; j < 8; ++j) {
                                const float gv = static_cast<float>((g >> (8 * j)) & 0xFFu);
                                y[32 * ib + 8 * l + j] = db * ((s & (1u << j)) ? -gv : gv);
                            }
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::IQ3_XXS: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 98u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                float* y = dst + i * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t aux = rd_u32_le(b + 2 + 64 + 4 * ib);
                    const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t s = ggml_grids::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                        const uint32_t g0 = ggml_grids::iq3xxs_grid[b[2 + 8 * ib + 2 * l]];
                        const uint32_t g1 = ggml_grids::iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]];
                        for (int j = 0; j < 4; ++j) {
                            const float v0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            y[32 * ib + 8 * l + j]     = db * ((s & (1u << j)) ? -v0 : v0);
                            y[32 * ib + 8 * l + 4 + j] = db * ((s & (1u << (j + 4))) ? -v1 : v1);
                        }
                    }
                }
            }
            return;
        }
        case GgmlType::IQ3_S: {
            const size_t nb = n_elems / 256u;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* b = src + i * 110u;
                const float d = fp16_bits_to_f32(rd_u16_le(b));
                float* y = dst + i * 256u;
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t qh = b[66 + ib];
                    const uint8_t sc = b[106 + (ib >> 1)];
                    const float db = d * static_cast<float>(1 + 2 * ((sc >> (4 * (ib & 1))) & 15u));
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t i1 = static_cast<uint32_t>(b[2 + 8 * ib + 2 * l]) |
                                            ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u);
                        const uint32_t i2 = static_cast<uint32_t>(b[2 + 8 * ib + 2 * l + 1]) |
                                            ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u);
                        const uint8_t s = b[74 + 4 * ib + l];
                        const uint32_t g0 = ggml_grids::iq3s_grid[i1];
                        const uint32_t g1 = ggml_grids::iq3s_grid[i2];
                        for (int j = 0; j < 4; ++j) {
                            const float v0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            y[32 * ib + 8 * l + j]     = db * ((s & (1u << j)) ? -v0 : v0);
                            y[32 * ib + 8 * l + 4 + j] = db * ((s & (1u << (j + 4))) ? -v1 : v1);
                        }
                    }
                }
            }
            return;
        }
        default:
            throw std::runtime_error("Unsupported GGML dequantize type: " + std::to_string(t));
    }
}

bool is_gguf_model_spec(const std::string& spec) {
    std::vector<std::string> shards;
    std::string dn;
    return resolve_gguf_shards(spec, shards, dn);
}

std::string gguf_spec_display_name(const std::string& spec) {
    std::vector<std::string> shards;
    std::string dn;
    if (resolve_gguf_shards(spec, shards, dn)) return dn;
    return sanitize_id_gguf(spec);
}

GgufModelMeta parse_gguf_model(const std::string& spec) {
    static std::mutex cache_mtx;
    static std::unordered_map<std::string, GgufModelMeta> cache;
    {
        std::lock_guard<std::mutex> lk(cache_mtx);
        auto it = cache.find(spec);
        if (it != cache.end()) return it->second;
    }

    std::vector<std::string> shards;
    std::string display_name;
    if (!resolve_gguf_shards(spec, shards, display_name) || shards.empty()) {
        throw std::runtime_error("Not a valid GGUF model spec: " + spec);
    }

    GgufModelMeta meta;
    meta.shard_paths = shards;
    meta.display_name = display_name;

    // Parsed KVs from shard 0
    std::string arch;
    std::string tok_model = "gpt2";
    std::string tok_pre = "qwen35";
    std::string chat_template;
    int64_t bos_id = -1;
    int64_t eos_id = 248046;
    int64_t pad_id = 248044;
    int64_t block_count = 0;
    int64_t nextn_layers = 0;
    int64_t embd_len = 0;
    int64_t ffn_len = 0;
    int64_t exp_ffn_len = 0;
    int64_t shexp_ffn_len = 0;
    int64_t exp_count = 0;
    int64_t exp_used = 0;
    int64_t head_count = 0;
    int64_t head_count_kv = 0;
    int64_t key_len = 256;
    bool    has_key_len = false;
    int64_t full_attn_interval = 4;
    int64_t rope_dim = 64;
    bool    has_rope_dim = false;
    double  rope_freq_base = 10000000.0;
    bool    has_rope_freq_base = false;
    double  rms_eps = 1e-6;
    int64_t ssm_group_count = 16;
    int64_t ssm_inner_size = 4096;
    int64_t ssm_state_size = 128;
    int64_t ssm_time_step_rank = 32;
    // Qwen4Exp (Qwen3.8-Flash-Next) extensions
    int64_t hc_count = 0;
    int64_t hc_low_rank = 0;
    int64_t idx_head_count = 0;
    int64_t idx_key_dim = 128;
    int64_t idx_top_k = 2048;
    int64_t ple_ngram_size = 3;
    int64_t ple_heads_per_ngram = 8;
    int64_t ple_conv_kernel = 4;
    int64_t ple_head_dim = 160;
    int64_t ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_vocab_sizes;
    std::vector<uint64_t> ple_head_offsets;
    // Gemma 4 extensions
    std::vector<int> kv_heads_per_layer;
    std::vector<uint8_t> swa_pattern;
    int64_t sliding_window = 0;
    int64_t shared_kv_layers = 0;
    int64_t key_len_swa = 256;
    int64_t rope_dim_swa = 256;
    // UniversalLLM extensions
    int64_t val_len = 0;
    int64_t q_lora_rank = 0;
    int64_t kv_lora_rank = 0;
    int64_t leading_dense_blocks = 0;
    int64_t expert_gating_func = 0;
    int64_t expert_group_count = 0;
    int64_t expert_group_used_count = 0;
    double  expert_weights_scale = 1.0;
    double  rope_scaling_factor = 1.0;
    double  rope_freq_base_swa = 10000.0;
    double  attn_logit_softcapping = 0.0;
    double  final_logit_softcapping = 0.0;
    int64_t sliding_window_pattern_int = 0;
    int64_t gemma4_ple_dim = 0;

    std::vector<std::string> vocab_tokens;
    std::vector<int32_t>     token_types;
    std::vector<std::string> merges;

    uint64_t fp_hash = 14695981039346656037ull;
    struct RawGgufTensor {
        std::string name;
        uint32_t shard_idx;
        uint64_t file_offset;
        uint32_t ggml_type;
        std::vector<uint64_t> dims; // row-major (reversed from GGML ne[])
    };
    std::vector<RawGgufTensor> raw_tensors;

    for (uint32_t si = 0; si < static_cast<uint32_t>(shards.size()); ++si) {
        BufferedFdReader r(shards[si]);
        meta.total_bytes += r.file_size;
        fp_hash = fnv1a_update(fp_hash, &r.file_size, sizeof(r.file_size));

        char magic[4] = {};
        r.read_exact(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("Bad GGUF magic in " + shards[si]);
        }
        const uint32_t ver = r.read_pod<uint32_t>();
        if (ver < 2 || ver > 3) {
            throw std::runtime_error("Unsupported GGUF version " + std::to_string(ver) + " in " + shards[si]);
        }
        const uint64_t n_tensors = r.read_pod<uint64_t>();
        const uint64_t n_kv      = r.read_pod<uint64_t>();
        fp_hash = fnv1a_update(fp_hash, &n_tensors, sizeof(n_tensors));
        fp_hash = fnv1a_update(fp_hash, &n_kv, sizeof(n_kv));

        uint64_t alignment = 32;
        for (uint64_t ki = 0; ki < n_kv; ++ki) {
            std::string k = r.read_string();
            const uint32_t vt = r.read_pod<uint32_t>();

            if (k == "general.alignment") {
                int64_t a = read_gguf_int(r, vt);
                if (a > 0) alignment = static_cast<uint64_t>(a);
                continue;
            }
            if (si > 0) {
                skip_gguf_value(r, vt);
                continue;
            }

            if (k == "general.architecture" && vt == GGUF_TYPE_STRING) {
                arch = r.read_string();
                fp_hash = fnv1a_update(fp_hash, arch.data(), arch.size());
            } else if (k == "tokenizer.ggml.model" && vt == GGUF_TYPE_STRING) {
                tok_model = r.read_string();
                fp_hash = fnv1a_update(fp_hash, tok_model.data(), tok_model.size());
            } else if (k == "tokenizer.ggml.pre" && vt == GGUF_TYPE_STRING) {
                tok_pre = r.read_string();
                fp_hash = fnv1a_update(fp_hash, tok_pre.data(), tok_pre.size());
            } else if (k == "tokenizer.chat_template" && vt == GGUF_TYPE_STRING) {
                chat_template = r.read_string();
            } else if (k == "tokenizer.ggml.bos_token_id") {
                bos_id = read_gguf_int(r, vt);
            } else if (k == "tokenizer.ggml.eos_token_id") {
                eos_id = read_gguf_int(r, vt);
            } else if (k == "tokenizer.ggml.padding_token_id") {
                pad_id = read_gguf_int(r, vt);
            } else if (k == "tokenizer.ggml.tokens" && vt == GGUF_TYPE_ARRAY) {
                uint32_t et = r.read_pod<uint32_t>();
                uint64_t cnt = r.read_pod<uint64_t>();
                if (et == GGUF_TYPE_STRING) {
                    vocab_tokens.reserve(static_cast<size_t>(cnt));
                    for (uint64_t j = 0; j < cnt; ++j) vocab_tokens.push_back(r.read_string());
                    fp_hash = fnv1a_update(fp_hash, &cnt, sizeof(cnt));
                } else {
                    for (uint64_t j = 0; j < cnt; ++j) skip_gguf_value(r, et);
                }
            } else if (k == "tokenizer.ggml.token_type" && vt == GGUF_TYPE_ARRAY) {
                uint32_t et = r.read_pod<uint32_t>();
                uint64_t cnt = r.read_pod<uint64_t>();
                token_types.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) token_types.push_back(static_cast<int32_t>(read_gguf_int(r, et)));
            } else if (k == "tokenizer.ggml.merges" && vt == GGUF_TYPE_ARRAY) {
                uint32_t et = r.read_pod<uint32_t>();
                uint64_t cnt = r.read_pod<uint64_t>();
                if (et == GGUF_TYPE_STRING) {
                    merges.reserve(static_cast<size_t>(cnt));
                    for (uint64_t j = 0; j < cnt; ++j) merges.push_back(r.read_string());
                } else {
                    for (uint64_t j = 0; j < cnt; ++j) skip_gguf_value(r, et);
                }
            } else {
                // Architecture-prefixed hyperparameters
                auto ends_with = [&](const char* suffix) {
                    const size_t sl = std::strlen(suffix);
                    return k.size() >= sl && k.compare(k.size() - sl, sl, suffix) == 0;
                };
                if (ends_with(".block_count"))                             block_count = read_gguf_int(r, vt);
                else if (ends_with(".nextn_predict_layers"))               nextn_layers = read_gguf_int(r, vt);
                else if (ends_with(".embedding_length"))                   embd_len = read_gguf_int(r, vt);
                else if (ends_with(".feed_forward_length"))                ffn_len = read_gguf_int(r, vt);
                else if (ends_with(".expert_feed_forward_length"))         exp_ffn_len = read_gguf_int(r, vt);
                else if (ends_with(".expert_shared_feed_forward_length"))  shexp_ffn_len = read_gguf_int(r, vt);
                else if (ends_with(".expert_count"))                       exp_count = read_gguf_int(r, vt);
                else if (ends_with(".expert_used_count"))                  exp_used = read_gguf_int(r, vt);
                else if (ends_with(".attention.head_count"))               head_count = read_gguf_int(r, vt);
                else if (ends_with(".attention.head_count_kv")) {
                    if (vt == GGUF_TYPE_ARRAY) {
                        uint32_t et = r.read_pod<uint32_t>();
                        uint64_t cnt = r.read_pod<uint64_t>();
                        kv_heads_per_layer.reserve(static_cast<size_t>(cnt));
                        for (uint64_t j = 0; j < cnt; ++j) {
                            kv_heads_per_layer.push_back(static_cast<int>(read_gguf_int(r, et)));
                        }
                        if (!kv_heads_per_layer.empty()) head_count_kv = kv_heads_per_layer[0];
                    } else {
                        head_count_kv = read_gguf_int(r, vt);
                    }
                }
                else if (ends_with(".attention.key_length"))               { key_len = read_gguf_int(r, vt); has_key_len = true; }
                else if (ends_with(".attention.value_length"))             val_len = read_gguf_int(r, vt);
                else if (ends_with(".attention.logit_softcapping"))        attn_logit_softcapping = read_gguf_double(r, vt);
                else if (ends_with(".attention.q_lora_rank"))              q_lora_rank = read_gguf_int(r, vt);
                else if (ends_with(".attention.kv_lora_rank"))             kv_lora_rank = read_gguf_int(r, vt);
                else if (ends_with(".leading_dense_block_count"))          leading_dense_blocks = read_gguf_int(r, vt);
                else if (ends_with(".expert_gating_func"))                 expert_gating_func = read_gguf_int(r, vt);
                else if (ends_with(".expert_group_count"))                 expert_group_count = read_gguf_int(r, vt);
                else if (ends_with(".expert_group_used_count"))            expert_group_used_count = read_gguf_int(r, vt);
                else if (ends_with(".expert_weights_scale"))               expert_weights_scale = read_gguf_double(r, vt);
                else if (ends_with(".rope.scaling.factor"))                rope_scaling_factor = read_gguf_double(r, vt);
                else if (ends_with(".attention.key_length_swa"))           key_len_swa = read_gguf_int(r, vt);
                else if (ends_with(".attention.sliding_window"))           sliding_window = read_gguf_int(r, vt);
                else if (ends_with(".attention.shared_kv_layers"))         shared_kv_layers = read_gguf_int(r, vt);
                else if (ends_with(".attention.sliding_window_pattern")) {
                    if (vt == GGUF_TYPE_ARRAY) {
                        uint32_t et = r.read_pod<uint32_t>();
                        uint64_t cnt = r.read_pod<uint64_t>();
                        swa_pattern.reserve(static_cast<size_t>(cnt));
                        for (uint64_t j = 0; j < cnt; ++j) {
                            swa_pattern.push_back(read_gguf_int(r, et) != 0 ? 1u : 0u);
                        }
                    } else {
                        sliding_window_pattern_int = read_gguf_int(r, vt);
                    }
                }
                else if (ends_with(".attention.layer_norm_rms_epsilon"))   rms_eps = read_gguf_double(r, vt);
                else if (ends_with(".full_attention_interval"))            full_attn_interval = read_gguf_int(r, vt);
                else if (ends_with(".rope.dimension_count"))               { rope_dim = read_gguf_int(r, vt); has_rope_dim = true; }
                else if (ends_with(".rope.dimension_count_swa"))           rope_dim_swa = read_gguf_int(r, vt);
                else if (ends_with(".rope.freq_base"))                     { rope_freq_base = read_gguf_double(r, vt); has_rope_freq_base = true; }
                else if (ends_with(".rope.freq_base_swa"))                 rope_freq_base_swa = read_gguf_double(r, vt);
                else if (ends_with(".final_logit_softcapping"))            final_logit_softcapping = read_gguf_double(r, vt);
                else if (ends_with(".ssm.group_count"))                    ssm_group_count = read_gguf_int(r, vt);
                else if (ends_with(".ssm.inner_size"))                     ssm_inner_size = read_gguf_int(r, vt);
                else if (ends_with(".ssm.state_size"))                     ssm_state_size = read_gguf_int(r, vt);
                else if (ends_with(".ssm.time_step_rank"))                 ssm_time_step_rank = read_gguf_int(r, vt);
                else if (ends_with(".hyper_connection.count"))             hc_count = read_gguf_int(r, vt);
                else if (ends_with(".hyper_connection.low_rank"))          hc_low_rank = read_gguf_int(r, vt);
                else if (ends_with(".attention.indexer.head_count"))       idx_head_count = read_gguf_int(r, vt);
                else if (ends_with(".attention.indexer.key_length"))       idx_key_dim = read_gguf_int(r, vt);
                else if (ends_with(".attention.indexer.top_k"))            idx_top_k = read_gguf_int(r, vt);
                else if (ends_with(".embedding_length_per_layer_input")) {
                    int64_t v = read_gguf_int(r, vt);
                    ple_head_dim = v;
                    gemma4_ple_dim = v;
                }
                else if (ends_with(".ple.ngram_size"))                     ple_ngram_size = read_gguf_int(r, vt);
                else if (ends_with(".ple.heads_per_ngram"))                ple_heads_per_ngram = read_gguf_int(r, vt);
                else if (ends_with(".ple.conv_kernel"))                    ple_conv_kernel = read_gguf_int(r, vt);
                else if (ends_with(".ple.eos_token_id"))                   ple_eos_token_id = read_gguf_int(r, vt);
                else if (vt == GGUF_TYPE_ARRAY &&
                         (ends_with(".ple.layer_multipliers") ||
                          ends_with(".ple.head_vocab_sizes") ||
                          ends_with(".ple.head_offsets"))) {
                    uint32_t et = r.read_pod<uint32_t>();
                    uint64_t cnt = r.read_pod<uint64_t>();
                    std::vector<uint64_t>* dst_arr =
                        ends_with(".ple.layer_multipliers") ? &ple_multipliers :
                        (ends_with(".ple.head_vocab_sizes") ? &ple_head_vocab_sizes : &ple_head_offsets);
                    dst_arr->reserve(static_cast<size_t>(cnt));
                    for (uint64_t j = 0; j < cnt; ++j) {
                        uint64_t val = 0;
                        if (et == GGUF_TYPE_UINT64) val = r.read_pod<uint64_t>();
                        else val = static_cast<uint64_t>(read_gguf_int(r, et));
                        dst_arr->push_back(val);
                    }
                }
                else skip_gguf_value(r, vt);
            }
        }

        // Read tensor directory for this shard
        const size_t first_idx = raw_tensors.size();
        raw_tensors.reserve(first_idx + static_cast<size_t>(n_tensors));
        for (uint64_t ti = 0; ti < n_tensors; ++ti) {
            RawGgufTensor rt;
            rt.name = r.read_string();
            rt.shard_idx = si;
            const uint32_t nd = r.read_pod<uint32_t>();
            std::vector<uint64_t> ne(nd);
            for (uint32_t d = 0; d < nd; ++d) ne[d] = r.read_pod<uint64_t>();
            // Convert GGML ne[0]=innermost -> C row-major dims
            rt.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) rt.dims[d] = ne[nd - 1u - d];
            rt.ggml_type = r.read_pod<uint32_t>();
            rt.file_offset = r.read_pod<uint64_t>();
            fp_hash = fnv1a_update(fp_hash, rt.name.data(), rt.name.size());
            fp_hash = fnv1a_update(fp_hash, &rt.ggml_type, sizeof(rt.ggml_type));
            raw_tensors.push_back(std::move(rt));
        }

        const uint64_t data_base = ((r.pos + alignment - 1ull) / alignment) * alignment;
        for (size_t ti = first_idx; ti < raw_tensors.size(); ++ti) {
            raw_tensors[ti].file_offset += data_base;
        }
    }

    const bool is_qwen4exp = (arch == "qwen4exp");
    const bool is_gemma4 = (arch == "gemma4");
    const bool is_univ_llm = (arch == "llama" || arch == "llama4" ||
                              arch == "qwen2" || arch == "qwen2moe" ||
                              arch == "qwen3" || arch == "qwen3moe" ||
                              arch == "mistral" || arch == "mixtral" || arch == "ministral" ||
                              arch == "deepseek2" || arch == "glm4" || arch == "glm4moe" ||
                              arch == "gemma2" || arch == "gemma3");
    if (arch != "qwen35" && arch != "qwen35moe" && !is_qwen4exp && !is_gemma4 && !is_univ_llm) {
        throw std::runtime_error(
            "Unsupported GGUF architecture '" + arch + "'.\n"
            "Supported GGUF architectures: gemma4, gemma2/gemma3, qwen4exp, qwen35/qwen35moe, llama/llama4, qwen2/qwen3, mistral/mixtral, deepseek2, glm4.\n"
            "Run 'rawmetal models' to discover compatible local models.");
    }

    const bool is_moe = (arch == "qwen35moe" || is_qwen4exp || exp_count > 0);
    // Check if blk.<block_count - 1>.nextn.* exists to determine actual main layer count vs MTP block
    int actual_nextn = static_cast<int>(nextn_layers);
    int actual_layers = static_cast<int>(block_count);
    if (actual_nextn > 0 && actual_layers > actual_nextn) {
        const std::string probe = "blk." + std::to_string(actual_layers - actual_nextn) + ".nextn.eh_proj.weight";
        bool has_nextn_tensor = false;
        for (const auto& rt : raw_tensors) {
            if (rt.name == probe) { has_nextn_tensor = true; break; }
        }
        if (has_nextn_tensor) {
            actual_layers -= actual_nextn;
        } else {
            actual_nextn = 0;
        }
    }

    meta.arch = arch;
    meta.is_moe = is_moe;
    meta.num_layers = actual_layers;
    meta.nextn_layers = actual_nextn;
    meta.hidden_size = static_cast<int>(embd_len);
    meta.dense_intermediate_size = static_cast<int>(ffn_len);
    meta.intermediate_size = static_cast<int>(is_moe ? exp_ffn_len : ffn_len);
    meta.moe_intermediate_size = static_cast<int>(exp_ffn_len);
    meta.shared_expert_intermediate_size = static_cast<int>(is_gemma4 ? ffn_len : (shexp_ffn_len > 0 ? shexp_ffn_len : exp_ffn_len));
    meta.num_experts = static_cast<int>(exp_count);
    meta.num_experts_per_tok = static_cast<int>(exp_used > 0 ? exp_used : 8);
    meta.bos_token_id = static_cast<int>(bos_id);
    meta.lin_num_k_heads = static_cast<int>(ssm_group_count);
    meta.lin_num_v_heads = static_cast<int>(ssm_time_step_rank);
    meta.lin_head_k_dim = static_cast<int>(ssm_state_size);
    meta.lin_head_v_dim = static_cast<int>((ssm_time_step_rank > 0) ? (ssm_inner_size / ssm_time_step_rank) : 128);
    meta.vocab_size = static_cast<int>(vocab_tokens.size());
    meta.hc_count = static_cast<int>(hc_count);
    meta.hc_low_rank = static_cast<int>(hc_low_rank);
    meta.full_attn_interval = static_cast<int>(full_attn_interval);
    meta.num_attn_heads = static_cast<int>(head_count);
    meta.num_kv_heads = static_cast<int>(head_count_kv > 0 ? head_count_kv : head_count);
    meta.head_dim = static_cast<int>(has_key_len
                                         ? key_len
                                         : (is_univ_llm && head_count > 0 ? (embd_len / head_count) : 256));
    meta.v_head_dim = static_cast<int>(val_len > 0 ? val_len : meta.head_dim);
    meta.rope_dim = static_cast<int>(has_rope_dim
                                         ? rope_dim
                                         : (is_univ_llm ? meta.head_dim : 64));
    meta.q_lora_rank = static_cast<int>(q_lora_rank);
    meta.kv_lora_rank = static_cast<int>(kv_lora_rank);
    meta.leading_dense_blocks = static_cast<int>(leading_dense_blocks);
    meta.expert_gating_func = static_cast<int>(expert_gating_func);
    meta.expert_group_count = static_cast<int>(expert_group_count);
    meta.expert_group_used_count = static_cast<int>(expert_group_used_count);
    meta.expert_weights_scale = static_cast<float>(expert_weights_scale);
    meta.rope_scaling_factor = rope_scaling_factor;
    meta.attn_logit_softcapping = static_cast<float>(attn_logit_softcapping);
    meta.sliding_window_pattern = static_cast<int>(sliding_window_pattern_int);
    meta.rope_freq_base = has_rope_freq_base
                              ? rope_freq_base
                              : ((arch == "gemma2") ? 10000.0
                                 : ((arch == "gemma3") ? 1000000.0 : 10000000.0));
    meta.rms_eps = rms_eps;
    meta.idx_head_count = static_cast<int>(idx_head_count);
    meta.idx_key_dim = static_cast<int>(idx_key_dim);
    meta.idx_top_k = static_cast<int>(idx_top_k);
    meta.ple_ngram_size = static_cast<int>(ple_ngram_size);
    meta.ple_heads_per_ngram = static_cast<int>(ple_heads_per_ngram);
    meta.ple_conv_kernel = static_cast<int>(ple_conv_kernel);
    meta.ple_head_dim = static_cast<int>(ple_head_dim);
    meta.ple_eos_token_id = static_cast<int32_t>(ple_eos_token_id);
    meta.ple_multipliers = std::move(ple_multipliers);
    meta.ple_head_vocab_sizes = std::move(ple_head_vocab_sizes);
    meta.ple_head_offsets = std::move(ple_head_offsets);
    meta.kv_heads_per_layer = std::move(kv_heads_per_layer);
    meta.swa_pattern = std::move(swa_pattern);
    meta.sliding_window = static_cast<int>(sliding_window);
    meta.shared_kv_layers = static_cast<int>(shared_kv_layers);
    meta.head_dim_swa = static_cast<int>(key_len_swa);
    meta.rope_dim_swa = static_cast<int>(rope_dim_swa);
    meta.rope_freq_base_swa = rope_freq_base_swa;
    meta.final_logit_softcapping = static_cast<float>(final_logit_softcapping);
    meta.gemma4_ple_dim = static_cast<int>(gemma4_ple_dim);
    if (eos_id >= 0) meta.eos_token_ids.push_back(static_cast<int>(eos_id));
    auto add_vocab_eos = [&](const char* tok_str) {
        for (size_t i = 0; i < vocab_tokens.size(); ++i) {
            if (vocab_tokens[i] == tok_str) {
                int tid = static_cast<int>(i);
                if (std::find(meta.eos_token_ids.begin(), meta.eos_token_ids.end(), tid) == meta.eos_token_ids.end()) {
                    meta.eos_token_ids.push_back(tid);
                }
                break;
            }
        }
    };
    if (is_gemma4) {
        add_vocab_eos("<turn|>");
    } else if (arch == "gemma2" || arch == "gemma3") {
        add_vocab_eos("<end_of_turn>");
    } else if (arch == "llama" || arch == "llama4") {
        add_vocab_eos("<|eot_id|>");
        add_vocab_eos("<|eom_id|>");
    } else if (arch == "glm4" || arch == "glm4moe") {
        add_vocab_eos("<|user|>");
        add_vocab_eos("<|observation|>");
    } else if (arch == "qwen2" || arch == "qwen2moe" || arch == "qwen3" || arch == "qwen3moe") {
        add_vocab_eos("<|im_end|>");
    } else if (pad_id >= 0 && pad_id != eos_id) {
        meta.eos_token_ids.push_back(static_cast<int>(pad_id));
    }

    bool has_output_weight = false;
    for (const auto& rt : raw_tensors) {
        if (rt.name == "output.weight") has_output_weight = true;
        if (meta.vocab_size == 0 && rt.name == "token_embd.weight" && rt.dims.size() == 2) {
            meta.vocab_size = static_cast<int>(rt.dims[0]);
        }
    }
    meta.tie_word_embeddings = !has_output_weight;

    // Map all tensors to canonical rawmetal names
    for (const auto& rt : raw_tensors) {
        std::string canon;
        bool q4 = false, moe3d = false, router = false, ssm_a = false;
        GgufVHeadPerm vperm = GgufVHeadPerm::NONE;
        if (is_qwen4exp || is_gemma4 || is_univ_llm) {
            canon = rt.name;
            moe3d = (rt.name.find("_exps.weight") != std::string::npos);
            router = (rt.name.find("ffn_gate_inp") != std::string::npos);
        } else if (!map_qwen35_gguf_tensor(rt.name, meta.num_layers, meta.nextn_layers, is_moe,
                                           canon, q4, moe3d, router, ssm_a, vperm)) {
            continue;
        }
        if (!ggml_type_supported(rt.ggml_type)) {
            throw std::runtime_error("Unsupported GGML type " + std::to_string(rt.ggml_type) +
                                     " for tensor " + rt.name);
        }
        GgufTensorEntry e;
        e.gguf_name = rt.name;
        e.canonical_name = canon;
        e.shard_idx = rt.shard_idx;
        e.file_offset = rt.file_offset;
        e.ggml_type = rt.ggml_type;
        e.dims = rt.dims;
        e.quantize_to_q4 = q4;
        e.is_moe_3d = moe3d;
        e.is_router = router;
        e.is_ssm_a = ssm_a;
        e.vhead_perm = vperm;
        const size_t inner_k = rt.dims.empty() ? 1u : static_cast<size_t>(rt.dims.back());
        size_t outer = 1u;
        for (size_t d = 0; d + 1 < rt.dims.size(); ++d) outer *= static_cast<size_t>(rt.dims[d]);
        e.nbytes = static_cast<uint64_t>(outer) * static_cast<uint64_t>(ggml_row_bytes(rt.ggml_type, inner_k));

        const size_t idx = meta.tensors.size();
        meta.tensors.push_back(std::move(e));
        meta.by_canonical[canon] = idx;
    }

    {
        char fbuf[24];
        std::snprintf(fbuf, sizeof(fbuf), "%016llx", static_cast<unsigned long long>(fp_hash));
        meta.fingerprint = fbuf;
    }

    // Lazily synthesize & cache config.json, tokenizer.json, tokenizer_config.json
    const std::string mdir = default_gguf_meta_root() + "/" + meta.display_name + "-" + meta.fingerprint;
    meta.meta_dir = mdir;
    const std::string sentinel = mdir + "/.meta_v1_ok";
    std::error_code ec;
    if (!fs::is_regular_file(sentinel, ec) || ec) {
        fs::create_directories(mdir, ec);
        if (ec) throw std::runtime_error("Cannot create GGUF metadata cache dir: " + mdir);

        const int64_t v_head_dim = (ssm_time_step_rank > 0) ? (ssm_inner_size / ssm_time_step_rank) : 128;
        const double partial_rot = (key_len > 0) ? (static_cast<double>(rope_dim) / static_cast<double>(key_len)) : 0.25;

        // 1. config.json
        {
            const std::string tmp = mdir + "/config.json.tmp." + std::to_string(::getpid());
            std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
            os << "{\n";
            os << "  \"model_type\": \"" << (is_gemma4 ? "gemma4" : (is_qwen4exp ? "qwen4exp" : (is_univ_llm ? arch : (is_moe ? "qwen3_5_moe" : "qwen3_5")))) << "\",\n";
            os << "  \"hidden_size\": " << meta.hidden_size << ",\n";
            os << "  \"intermediate_size\": " << meta.intermediate_size << ",\n";
            os << "  \"num_hidden_layers\": " << meta.num_layers << ",\n";
            os << "  \"vocab_size\": " << meta.vocab_size << ",\n";
            os << "  \"full_attention_interval\": " << full_attn_interval << ",\n";
            os << "  \"num_attention_heads\": " << head_count << ",\n";
            os << "  \"num_key_value_heads\": " << head_count_kv << ",\n";
            os << "  \"head_dim\": " << key_len << ",\n";
            os << "  \"rms_norm_eps\": " << rms_eps << ",\n";
            os << "  \"linear_num_key_heads\": " << ssm_group_count << ",\n";
            os << "  \"linear_num_value_heads\": " << ssm_time_step_rank << ",\n";
            os << "  \"linear_key_head_dim\": " << ssm_state_size << ",\n";
            os << "  \"linear_value_head_dim\": " << v_head_dim << ",\n";
            os << "  \"hidden_act\": \"silu\",\n";
            os << "  \"tie_word_embeddings\": " << (meta.tie_word_embeddings ? "true" : "false") << ",\n";
            os << "  \"eos_token_id\": [" << eos_id << ", " << pad_id << "],\n";
            if (bos_id >= 0) os << "  \"bos_token_id\": " << bos_id << ",\n";
            os << "  \"pad_token_id\": " << pad_id << ",\n";
            if (is_moe) {
                os << "  \"num_experts\": " << meta.num_experts << ",\n";
                os << "  \"num_experts_per_tok\": " << meta.num_experts_per_tok << ",\n";
                os << "  \"moe_intermediate_size\": " << meta.moe_intermediate_size << ",\n";
                os << "  \"shared_expert_intermediate_size\": " << meta.shared_expert_intermediate_size << ",\n";
                os << "  \"norm_topk_prob\": true,\n";
            }
            os << "  \"rope_parameters\": {\n";
            os << "    \"partial_rotary_factor\": " << partial_rot << ",\n";
            os << "    \"rope_theta\": " << rope_freq_base << "\n";
            os << "  }\n";
            os << "}\n";
            os.close();
            fs::rename(tmp, mdir + "/config.json", ec);
        }

        // 2. tokenizer_config.json
        {
            const std::string tmp = mdir + "/tokenizer_config.json.tmp." + std::to_string(::getpid());
            std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
            os << "{\n";
            if (eos_id >= 0 && static_cast<size_t>(eos_id) < vocab_tokens.size()) {
                os << "  \"eos_token\": "; write_json_escaped(os, vocab_tokens[static_cast<size_t>(eos_id)]); os << ",\n";
            }
            if (!chat_template.empty()) {
                os << "  \"chat_template\": "; write_json_escaped(os, chat_template); os << ",\n";
            }
            os << "  \"added_tokens_decoder\": {\n";
            bool first_at = true;
            for (size_t i = 0; i < vocab_tokens.size(); ++i) {
                int32_t tt = (i < token_types.size()) ? token_types[i] : 1;
                if (tt == 3 || tt == 4) {
                    if (!first_at) os << ",\n";
                    first_at = false;
                    os << "    \"" << i << "\": {\"content\": ";
                    write_json_escaped(os, vocab_tokens[i]);
                    os << ", \"special\": " << (tt == 3 ? "true" : "false") << "}";
                }
            }
            os << "\n  }\n}\n";
            os.close();
            fs::rename(tmp, mdir + "/tokenizer_config.json", ec);
        }

        // 3. tokenizer.json (compatible with rawmetal's zero-DOM streaming scanner)
        if (!vocab_tokens.empty()) {
            const std::string tmp = mdir + "/tokenizer.json.tmp." + std::to_string(::getpid());
            std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
            const bool is_gemma4_tok = (is_gemma4 || arch == "gemma2" || arch == "gemma3" || tok_model == "gemma4" || tok_pre == "gemma4");
            const char* pat = kRegexQwen35;
            bool use_nfc = true;
            if (is_gemma4_tok) { pat = "[^\\n]+|[\\n]+"; use_nfc = false; }
            else if (tok_pre == "qwen2") { pat = kRegexQwen2; use_nfc = true; }
            else if (tok_pre == "llama3" || tok_pre == "smaug-bpe") { pat = kRegexCl100k; use_nfc = false; }

            os << "{\n";
            if (use_nfc) os << "  \"normalizer\": {\"type\": \"NFC\"},\n";
            if (is_gemma4_tok) {
                os << "  \"pre_tokenizer\": {\"type\": \"Split\", \"pattern\": {\"Regex\": ";
                write_json_escaped(os, pat);
                os << "}, \"behavior\": \"Isolated\", \"invert\": false},\n";
            } else {
                os << "  \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Split\", \"pattern\": {\"Regex\": ";
                write_json_escaped(os, pat);
                os << "}, \"behavior\": \"Isolated\", \"invert\": false}, {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": false, \"use_regex\": false}]},\n";
            }

            os << "  \"added_tokens\": [\n";
            bool first_at = true;
            for (size_t i = 0; i < vocab_tokens.size(); ++i) {
                int32_t tt = (i < token_types.size()) ? token_types[i] : 1;
                if (tt == 3 || tt == 4) {
                    if (!first_at) os << ",\n";
                    first_at = false;
                    os << "    {\"id\": " << i << ", \"content\": ";
                    write_json_escaped(os, vocab_tokens[i]);
                    os << ", \"special\": " << (tt == 3 ? "true" : "false") << "}";
                }
            }
            os << "\n  ],\n";

            os << "  \"model\": {\n    \"type\": \"BPE\",\n";
            if (tok_pre == "qwen4") os << "    \"ignore_merges\": true,\n";
            if (is_gemma4_tok) os << "    \"byte_fallback\": true,\n    \"spm_bpe\": true,\n";
            os << "    \"vocab\": {\n";
            for (size_t i = 0; i < vocab_tokens.size(); ++i) {
                if (i > 0) os << ",\n";
                os << "      ";
                write_json_escaped(os, vocab_tokens[i]);
                os << ": " << i;
            }
            os << "\n    },\n    \"merges\": [\n";
            for (size_t i = 0; i < merges.size(); ++i) {
                if (i > 0) os << ",\n";
                os << "      ";
                write_json_escaped(os, merges[i]);
            }
            os << "\n    ]\n  }\n}\n";
            os.close();
            fs::rename(tmp, mdir + "/tokenizer.json", ec);
        }

        {
            std::ofstream ok(sentinel, std::ios::binary | std::ios::trunc);
            ok << "v1\n";
        }
    }

    {
        std::lock_guard<std::mutex> lk(cache_mtx);
        cache[spec] = meta;
    }
    return meta;
}

GgufQuickInfo peek_gguf_model_info(const std::string& spec) {
    GgufQuickInfo info{};
    try {
        std::vector<std::string> shards;
        std::string display;
        if (!resolve_gguf_shards(spec, shards, display) || shards.empty()) return info;
        info.display_name = display;
        for (size_t si = 0; si < shards.size(); ++si) {
            std::error_code ec;
            auto sz = fs::file_size(shards[si], ec);
            if (!ec) {
                info.total_bytes += static_cast<uint64_t>(sz);
                if (si == 0) info.shard0_bytes = static_cast<uint64_t>(sz);
            }
        }
        BufferedFdReader r(shards[0]);
        char magic[4] = {};
        r.read_exact(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) return info;
        const uint32_t ver = r.read_pod<uint32_t>();
        if (ver < 2 || ver > 3) return info;
        const uint64_t n_tensors = r.read_pod<uint64_t>();
        const uint64_t n_kv = r.read_pod<uint64_t>();
        std::unordered_map<std::string, int64_t> ivals;
        for (uint64_t ki = 0; ki < n_kv; ++ki) {
            std::string k = r.read_string();
            const uint32_t vt = r.read_pod<uint32_t>();
            if (k == "general.architecture" && vt == GGUF_TYPE_STRING) {
                info.arch = r.read_string();
            } else if (vt != GGUF_TYPE_ARRAY && vt != GGUF_TYPE_STRING &&
                       (k.find(".block_count") != std::string::npos ||
                        k.find(".expert_count") != std::string::npos ||
                        k.find(".expert_used_count") != std::string::npos ||
                        k.find(".nextn_predict_layers") != std::string::npos ||
                        k.find(".embedding_length") != std::string::npos ||
                        k.find(".expert_feed_forward_length") != std::string::npos)) {
                ivals[k] = read_gguf_int(r, vt);
            } else {
                skip_gguf_value(r, vt);
            }
        }
        auto get_i = [&](const std::string& suf) -> int {
            auto it = ivals.find(info.arch + "." + suf);
            return (it != ivals.end()) ? static_cast<int>(it->second) : 0;
        };
        info.num_layers = get_i("block_count");
        info.num_experts = get_i("expert_count");
        info.top_k = get_i("expert_used_count");
        info.nextn_layers = get_i("nextn_predict_layers");
        info.hidden_size = get_i("embedding_length");
        info.moe_intermediate_size = get_i("expert_feed_forward_length");
        info.is_moe = (info.num_experts > 0 || info.arch.find("moe") != std::string::npos);
        // Standalone MTP sidecar GGUFs carry full base-model metadata (block_count=41, nextn=1)
        // but only contain the MTP layer + optional embd/head (~15-40 tensors vs hundreds for full models).
        info.is_mtp_sidecar = (shards.size() == 1 && info.num_layers > 4 &&
                               n_tensors > 0 && n_tensors < static_cast<uint64_t>(info.num_layers) * 4u);
        info.supported = !info.is_mtp_sidecar &&
                         (info.arch == "qwen35" || info.arch == "qwen35moe" ||
                          info.arch == "qwen3_5" || info.arch == "qwen3_5_moe" ||
                          info.arch == "qwen4exp" || info.arch == "gemma4" ||
                          info.arch == "llama" || info.arch == "llama4" ||
                          info.arch == "qwen2" || info.arch == "qwen2moe" ||
                          info.arch == "qwen3" || info.arch == "qwen3moe" ||
                          info.arch == "mistral" || info.arch == "mixtral" || info.arch == "ministral" ||
                          info.arch == "deepseek2" || info.arch == "glm4" || info.arch == "glm4moe" ||
                          info.arch == "gemma2" || info.arch == "gemma3");
        info.valid = true;
    } catch (...) {
        info.valid = false;
    }
    return info;
}

std::string gguf_resolve_model_file(const std::string& spec, const std::string& filename) {
    if (!is_gguf_model_spec(spec)) return "";
    GgufModelMeta meta = parse_gguf_model(spec);
    std::string p = meta.meta_dir + "/" + filename;
    std::error_code ec;
    if (fs::is_regular_file(p, ec) && !ec) return p;
    return "";
}

} // namespace mi
