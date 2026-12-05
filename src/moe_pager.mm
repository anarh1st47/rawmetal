#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "moe_pager.hpp"
#include "gguf_loader.hpp"
#include "json.hpp"
#include "ollama_loader.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace mi {

namespace {

inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

void pread_all(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("MoeExpertPager pread failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("MoeExpertPager unexpected EOF during pread");
        }
        done += static_cast<size_t>(n);
    }
}

void pwrite_all(int fd, const void* src, size_t nbytes, uint64_t offset) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pwrite(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("MoeExpertPager pwrite failed: ") + std::strerror(errno));
        }
        done += static_cast<size_t>(n);
    }
}

struct PackHeaderV1 {
    char     magic[8];       // "MMEX0001"
    uint32_t version;        // 1
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t H;
    uint32_t I_exp;
    uint32_t pad0;
    uint64_t slot_bytes;
    uint64_t off_gw, off_gs, off_gb;
    uint64_t off_uw, off_us, off_ub;
    uint64_t off_dw, off_ds, off_db;
    char     fingerprint[32];
};

constexpr uint64_t kPackHeaderBytes = 4096ull;

std::string default_pack_path(const std::string& display_name, const std::string& fingerprint) {
    std::string root;
    if (const char* cd = std::getenv("RAWMETAL_CACHE_DIR"); cd && cd[0] != '\0') {
        root = std::string(cd) + "/moe-experts";
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        root = std::string(home) + "/.cache/rawmetal/moe-experts";
    } else {
        return "";
    }
    return root + "/" + display_name + "-" + fingerprint + ".rawmetal_experts";
}

bool read_st_header(const std::string& path, Json& out_hdr, uint64_t& out_data_base) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hlen = 0;
    bool ok = false;
    if (::pread(fd, &hlen, sizeof(hlen), 0) == static_cast<ssize_t>(sizeof(hlen)) &&
        hlen > 0 && hlen < (256ull << 20)) {
        std::string buf(static_cast<size_t>(hlen), '\0');
        try {
            pread_all(fd, buf.data(), static_cast<size_t>(hlen), 8ull);
            out_hdr = parse_json(buf);
            out_data_base = 8ull + hlen;
            ok = out_hdr.is_object();
        } catch (...) {
            ok = false;
        }
    }
    ::close(fd);
    return ok;
}

} // namespace

MoeArenaLayout MoeExpertPager::compute_layout(uint32_t H, uint32_t I_exp) {
    MoeArenaLayout l{};
    l.sz_gw = static_cast<size_t>(I_exp) * (H / 8u) * sizeof(uint32_t);
    l.sz_gs = static_cast<size_t>(I_exp) * (H / 64u) * sizeof(uint16_t);
    l.sz_gb = l.sz_gs;
    l.sz_uw = l.sz_gw;
    l.sz_us = l.sz_gs;
    l.sz_ub = l.sz_gb;
    l.sz_dw = static_cast<size_t>(H) * (I_exp / 8u) * sizeof(uint32_t);
    l.sz_ds = static_cast<size_t>(H) * (I_exp / 64u) * sizeof(uint16_t);
    l.sz_db = l.sz_ds;

    size_t off = 0;
    l.off_gw = off; off = align_up_sz(off + l.sz_gw, 64u);
    l.off_gs = off; off = align_up_sz(off + l.sz_gs, 64u);
    l.off_gb = off; off = align_up_sz(off + l.sz_gb, 64u);
    l.off_uw = off; off = align_up_sz(off + l.sz_uw, 64u);
    l.off_us = off; off = align_up_sz(off + l.sz_us, 64u);
    l.off_ub = off; off = align_up_sz(off + l.sz_ub, 64u);
    l.off_dw = off; off = align_up_sz(off + l.sz_dw, 64u);
    l.off_ds = off; off = align_up_sz(off + l.sz_ds, 64u);
    l.off_db = off; off = align_up_sz(off + l.sz_db, 64u);

    l.slot_bytes = align_up_sz(off, 4096u);
    l.w_slot_u32 = static_cast<uint32_t>(l.slot_bytes / sizeof(uint32_t));
    l.sb_slot_u16 = static_cast<uint32_t>(l.slot_bytes / sizeof(uint16_t));
    return l;
}

MoeExpertPager::MoeExpertPager(MetalContext& ctx,
                               const std::string& model_spec,
                               int num_layers,
                               int num_experts,
                               int top_k,
                               int hidden_size,
                               int moe_intermediate_size,
                               size_t budget_bytes,
                               bool build_pack_file_flag)
    : ctx_(ctx),
      num_layers_(num_layers),
      num_experts_(num_experts),
      top_k_(top_k),
      H_(static_cast<uint32_t>(hidden_size)),
      I_exp_(static_cast<uint32_t>(moe_intermediate_size)) {
    if (num_layers_ <= 0 || num_experts_ <= 0 || H_ == 0 || I_exp_ == 0 || (H_ % 64u) != 0u || (I_exp_ % 64u) != 0u) {
        throw std::runtime_error("MoeExpertPager: invalid MoE geometry");
    }
    layout_ = compute_layout(H_, I_exp_);

    if (is_gguf_model_spec(model_spec)) {
        init_gguf_sources(model_spec);
    } else {
        init_safetensors_sources(model_spec);
    }

    // Check / optionally build packed contiguous 4 KiB-aligned .rawmetal_experts file
    const std::string pack_path = default_pack_path(display_name_, fingerprint_);
    if (!pack_path.empty()) {
        if (try_open_pack_file(pack_path)) {
            backend_ = Backend::PACKED_FILE;
            backend_desc_ = "packed-ssd";
        } else if (build_pack_file_flag) {
            build_pack_file(pack_path);
            if (try_open_pack_file(pack_path)) {
                backend_ = Backend::PACKED_FILE;
                backend_desc_ = "packed-ssd";
            }
        }
    }

    // Size the Metal StorageModeShared arena within budget_bytes and device maxBufferLength
    const uint64_t total_experts = static_cast<uint64_t>(num_layers_) * static_cast<uint64_t>(num_experts_);
    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    const size_t max_buf_len = static_cast<size_t>([dev maxBufferLength]);
    const size_t hard_cap = (max_buf_len > (128ull << 20)) ? (max_buf_len - (128ull << 20)) : max_buf_len;
    const size_t eff_budget = std::min(budget_bytes, hard_cap);

    // Guarantee at least enough slots to hold 2x a full M=8 verify batch (prevents pin deadlock)
    const uint32_t min_slots = static_cast<uint32_t>(
        std::min<uint64_t>(total_experts, std::max<uint64_t>(64ull, 2ull * 8ull * static_cast<uint64_t>(std::max(1, top_k_)))));
    uint64_t req_slots = eff_budget / layout_.slot_bytes;
    if (req_slots < min_slots) req_slots = min_slots;
    if (req_slots > total_experts) req_slots = total_experts;
    // Also re-clamp to hard_cap in case min_slots exceeded it
    if (req_slots * layout_.slot_bytes > hard_cap) {
        req_slots = hard_cap / layout_.slot_bytes;
    }
    if (req_slots < static_cast<uint64_t>(std::max(1, top_k_))) {
        throw std::runtime_error("MoeExpertPager: expert cache budget too small for even K_top experts");
    }
    num_slots_ = static_cast<uint32_t>(req_slots);

    const size_t alloc_bytes = static_cast<size_t>(num_slots_) * layout_.slot_bytes;
    arena_buf_ = ctx_.alloc_shared(alloc_bytes);
    arena_ptr_ = reinterpret_cast<uint8_t*>([(id<MTLBuffer>)arena_buf_ contents]);

    key_to_slot_.assign(static_cast<size_t>(total_experts), -1);
    slots_.resize(num_slots_);
    layer_freq_.assign(static_cast<size_t>(total_experts), 0u);

    // Launch persistent parallel I/O + NEON repack worker pool
    unsigned hw = std::thread::hardware_concurrency();
    unsigned n_workers = std::clamp(hw > 0 ? hw : 8u, 2u, 8u);
    workers_.reserve(n_workers);
    for (unsigned t = 0; t < n_workers; ++t) {
        workers_.emplace_back([this]() { worker_loop(); });
    }

    const double pct = 100.0 * static_cast<double>(num_slots_) / static_cast<double>(total_experts);
    std::fprintf(stderr,
                 "[moe-pager] Active (%.2f GiB Metal arena, %u/%llu slots, %.1f%% resident, slot=%.2f MiB, backend=%s, %u I/O threads)\n",
                 static_cast<double>(alloc_bytes) / (1024.0 * 1024.0 * 1024.0),
                 num_slots_,
                 static_cast<unsigned long long>(total_experts),
                 pct,
                 static_cast<double>(layout_.slot_bytes) / (1024.0 * 1024.0),
                 backend_desc_.c_str(),
                 n_workers);
}

MoeExpertPager::~MoeExpertPager() {
    flush_prefetch();
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        stop_workers_ = true;
    }
    pool_cv_.notify_all();
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    if (pack_fd_ >= 0) {
        ::close(pack_fd_);
        pack_fd_ = -1;
    }
    for (int fd : shard_fds_) {
        if (fd >= 0) ::close(fd);
    }
    shard_fds_.clear();

    if (stats_.hits + stats_.misses > 0) {
        const double hr = 100.0 * static_cast<double>(stats_.hits) /
                          static_cast<double>(stats_.hits + stats_.misses);
        std::fprintf(stderr,
                     "[moe-pager] Summary: hits=%llu misses=%llu (%.1f%% hit rate, pf_hits=%llu) | evictions=%llu | ssd_read=%.2f GiB | io_wait=%.1f ms\n",
                     static_cast<unsigned long long>(stats_.hits),
                     static_cast<unsigned long long>(stats_.misses),
                     hr,
                     static_cast<unsigned long long>(stats_.prefetch_hits),
                     static_cast<unsigned long long>(stats_.evictions),
                     static_cast<double>(stats_.bytes_read) / (1024.0 * 1024.0 * 1024.0),
                     stats_.io_wait_ms);
    }
}

void MoeExpertPager::init_gguf_sources(const std::string& model_spec) {
    GgufModelMeta meta = parse_gguf_model(model_spec);
    display_name_ = meta.display_name;
    fingerprint_ = meta.fingerprint;
    backend_ = Backend::GGUF_DIRECT;
    backend_desc_ = "gguf-direct";

    shard_fds_.reserve(meta.shard_paths.size());
    for (const auto& sp : meta.shard_paths) {
        int fd = ::open(sp.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("MoeExpertPager: failed to open GGUF shard " + sp);
        }
        shard_fds_.push_back(fd);
    }

    auto find_entry = [&](const std::string& k1, const std::string& k2) -> const GgufTensorEntry& {
        auto it = meta.by_canonical.find(k1);
        if (it != meta.by_canonical.end()) return meta.tensors[it->second];
        it = meta.by_canonical.find(k2);
        if (it != meta.by_canonical.end()) return meta.tensors[it->second];
        throw std::runtime_error("MoeExpertPager: missing MoE GGUF tensor " + k1);
    };

    auto fill_slice = [&](const GgufTensorEntry& te, uint32_t exp_rows, uint32_t exp_cols) -> GgufSliceSpec {
        if (te.dims.size() != 3 ||
            te.dims[0] != static_cast<uint64_t>(num_experts_) ||
            te.dims[1] != static_cast<uint64_t>(exp_rows) ||
            te.dims[2] != static_cast<uint64_t>(exp_cols)) {
            throw std::runtime_error("MoeExpertPager: unexpected GGUF shape for " + te.canonical_name);
        }
        GgufSliceSpec s{};
        s.shard_idx = te.shard_idx;
        s.base_offset = te.file_offset;
        s.ggml_type = te.ggml_type;
        s.rows_per_expert = exp_rows;
        s.cols = exp_cols;
        s.row_bytes = ggml_row_bytes(te.ggml_type, exp_cols);
        s.expert_bytes = static_cast<uint64_t>(exp_rows) * static_cast<uint64_t>(s.row_bytes);
        return s;
    };

    layer_sources_.resize(static_cast<size_t>(num_layers_));
    for (int i = 0; i < num_layers_; ++i) {
        std::string p1 = "language_model.model.layers." + std::to_string(i) + ".mlp.switch_mlp.";
        std::string p2 = "model.layers." + std::to_string(i) + ".mlp.switch_mlp.";
        layer_sources_[i].g_gate = fill_slice(find_entry(p1 + "gate_proj", p2 + "gate_proj"), I_exp_, H_);
        layer_sources_[i].g_up   = fill_slice(find_entry(p1 + "up_proj",   p2 + "up_proj"),   I_exp_, H_);
        layer_sources_[i].g_down = fill_slice(find_entry(p1 + "down_proj", p2 + "down_proj"), H_, I_exp_);
    }
}

void MoeExpertPager::init_safetensors_sources(const std::string& model_spec) {
    backend_ = Backend::SAFETENSORS_DIRECT;
    backend_desc_ = "safetensors-direct";
    display_name_ = fs::path(model_spec).filename().string();
    if (display_name_.empty()) display_name_ = "moe-model";

    std::unordered_map<std::string, uint32_t> path_to_idx;
    std::vector<std::string> shard_paths;
    std::unordered_map<std::string, std::pair<uint32_t, std::pair<uint64_t, uint64_t>>> tensor_loc;

    auto register_shard = [&](const std::string& sp) -> uint32_t {
        auto it = path_to_idx.find(sp);
        if (it != path_to_idx.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(shard_paths.size());
        path_to_idx[sp] = idx;
        shard_paths.push_back(sp);
        Json hdr;
        uint64_t data_base = 0;
        if (!read_st_header(sp, hdr, data_base)) {
            throw std::runtime_error("MoeExpertPager: failed to parse safetensors header " + sp);
        }
        for (const auto& [k, v] : hdr.as_object()) {
            if (k == "__metadata__" || !v.is_object()) continue;
            if (k.find(".switch_mlp.") == std::string::npos) continue;
            const auto& offs = v["data_offsets"].as_array();
            uint64_t o0 = static_cast<uint64_t>(offs[0].as_int());
            uint64_t o1 = static_cast<uint64_t>(offs[1].as_int());
            tensor_loc[k] = {idx, {data_base + o0, o1 - o0}};
        }
        return idx;
    };

    const std::string idx_path = model_spec + "/model.safetensors.index.json";
    if (fs::exists(idx_path)) {
        Json idx_json = parse_json(read_file_to_string(idx_path));
        for (const auto& [k, v] : idx_json["weight_map"].as_object()) {
            if (k.find(".switch_mlp.") == std::string::npos) continue;
            register_shard(model_spec + "/" + v.as_string());
        }
    } else {
        for (const auto& entry : fs::directory_iterator(model_spec)) {
            if (entry.path().extension() == ".safetensors") {
                register_shard(entry.path().string());
            }
        }
    }

    uint64_t fh = 14695981039346656037ull;
    for (const auto& sp : shard_paths) {
        int fd = ::open(sp.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("MoeExpertPager: failed to open shard " + sp);
        shard_fds_.push_back(fd);
        struct stat st{};
        if (fstat(fd, &st) == 0) {
            uint64_t sz = static_cast<uint64_t>(st.st_size);
            fh ^= sz; fh *= 1099511628211ull;
        }
    }
    char fbuf[20];
    std::snprintf(fbuf, sizeof(fbuf), "%016llx", static_cast<unsigned long long>(fh));
    fingerprint_ = fbuf;

    auto find_sf = [&](const std::string& p1, const std::string& p2, size_t w_sz, size_t sb_sz) -> SfSliceSpec {
        auto get_one = [&](const std::string& suf) {
            auto it = tensor_loc.find(p1 + suf);
            if (it != tensor_loc.end()) return it->second;
            it = tensor_loc.find(p2 + suf);
            if (it != tensor_loc.end()) return it->second;
            throw std::runtime_error("MoeExpertPager: missing safetensors key " + p1 + suf);
        };
        auto lw = get_one(".weight");
        auto ls = get_one(".scales");
        auto lb = get_one(".biases");
        if (lw.first != ls.first || lw.first != lb.first) {
            throw std::runtime_error("MoeExpertPager: split shards within single switch_mlp tensor not supported");
        }
        SfSliceSpec s{};
        s.shard_idx = lw.first;
        s.w_base = lw.second.first; s.w_exp_bytes = w_sz;
        s.s_base = ls.second.first; s.s_exp_bytes = sb_sz;
        s.b_base = lb.second.first; s.b_exp_bytes = sb_sz;
        return s;
    };

    layer_sources_.resize(static_cast<size_t>(num_layers_));
    for (int i = 0; i < num_layers_; ++i) {
        std::string p1 = "language_model.model.layers." + std::to_string(i) + ".mlp.switch_mlp.";
        std::string p2 = "model.layers." + std::to_string(i) + ".mlp.switch_mlp.";
        layer_sources_[i].s_gate = find_sf(p1 + "gate_proj", p2 + "gate_proj", layout_.sz_gw, layout_.sz_gs);
        layer_sources_[i].s_up   = find_sf(p1 + "up_proj",   p2 + "up_proj",   layout_.sz_uw, layout_.sz_us);
        layer_sources_[i].s_down = find_sf(p1 + "down_proj", p2 + "down_proj", layout_.sz_dw, layout_.sz_ds);
    }
}

bool MoeExpertPager::try_open_pack_file(const std::string& pack_path) {
    int fd = ::open(pack_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < kPackHeaderBytes) {
        ::close(fd);
        return false;
    }
    PackHeaderV1 hdr{};
    if (::pread(fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
        ::close(fd);
        return false;
    }
    const uint64_t total_experts = static_cast<uint64_t>(num_layers_) * static_cast<uint64_t>(num_experts_);
    const uint64_t expected_size = kPackHeaderBytes + total_experts * layout_.slot_bytes;
    if (std::memcmp(hdr.magic, "MMEX0001", 8) != 0 ||
        hdr.version != 1u ||
        hdr.num_layers != static_cast<uint32_t>(num_layers_) ||
        hdr.num_experts != static_cast<uint32_t>(num_experts_) ||
        hdr.H != H_ ||
        hdr.I_exp != I_exp_ ||
        hdr.slot_bytes != layout_.slot_bytes ||
        hdr.off_gw != layout_.off_gw || hdr.off_dw != layout_.off_dw ||
        std::strncmp(hdr.fingerprint, fingerprint_.c_str(), sizeof(hdr.fingerprint)) != 0 ||
        static_cast<uint64_t>(st.st_size) < expected_size) {
        ::close(fd);
        return false;
    }
    pack_fd_ = fd;
    pack_data_offset_ = kPackHeaderBytes;
    return true;
}

void MoeExpertPager::build_pack_file(const std::string& pack_path) {
    auto t0 = std::chrono::steady_clock::now();
    fs::create_directories(fs::path(pack_path).parent_path());
    const std::string tmp_path = pack_path + ".tmp." + std::to_string(::getpid());
    int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("MoeExpertPager: failed to create pack file " + tmp_path);
    }

    const uint64_t total_experts = static_cast<uint64_t>(num_layers_) * static_cast<uint64_t>(num_experts_);
    const uint64_t total_size = kPackHeaderBytes + total_experts * layout_.slot_bytes;
    std::fprintf(stderr, "[moe-pager] Building contiguous 4KiB-aligned expert pack (%.2f GiB) at %s ...\n",
                 static_cast<double>(total_size) / (1024.0 * 1024.0 * 1024.0), pack_path.c_str());

    PackHeaderV1 hdr{};
    std::memcpy(hdr.magic, "MMEX0001", 8);
    hdr.version = 1u;
    hdr.num_layers = static_cast<uint32_t>(num_layers_);
    hdr.num_experts = static_cast<uint32_t>(num_experts_);
    hdr.H = H_;
    hdr.I_exp = I_exp_;
    hdr.slot_bytes = layout_.slot_bytes;
    hdr.off_gw = layout_.off_gw; hdr.off_gs = layout_.off_gs; hdr.off_gb = layout_.off_gb;
    hdr.off_uw = layout_.off_uw; hdr.off_us = layout_.off_us; hdr.off_ub = layout_.off_ub;
    hdr.off_dw = layout_.off_dw; hdr.off_ds = layout_.off_ds; hdr.off_db = layout_.off_db;
    std::strncpy(hdr.fingerprint, fingerprint_.c_str(), sizeof(hdr.fingerprint) - 1u);

    std::vector<uint8_t> hdr_page(kPackHeaderBytes, 0u);
    std::memcpy(hdr_page.data(), &hdr, sizeof(hdr));
    pwrite_all(fd, hdr_page.data(), hdr_page.size(), 0);

    std::atomic<uint64_t> next_k{0};
    std::mutex err_mtx;
    std::string build_err;
    unsigned n_th = std::clamp(std::thread::hardware_concurrency(), 2u, 8u);
    std::vector<std::thread> ths;
    ths.reserve(n_th);
    for (unsigned t = 0; t < n_th; ++t) {
        ths.emplace_back([&]() {
            try {
                std::vector<uint8_t> slot_buf(layout_.slot_bytes, 0u);
                while (true) {
                    uint64_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                    if (k >= total_experts) break;
                    load_expert_into_slot(static_cast<int32_t>(k), slot_buf.data());
                    pwrite_all(fd, slot_buf.data(), layout_.slot_bytes, kPackHeaderBytes + k * layout_.slot_bytes);
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (build_err.empty()) build_err = e.what();
            }
        });
    }
    for (auto& th : ths) th.join();
    ::close(fd);
    if (!build_err.empty()) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        throw std::runtime_error("MoeExpertPager pack build failed: " + build_err);
    }
    fs::rename(tmp_path, pack_path);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[moe-pager] Expert pack ready in %.2fs (%.2f GiB/s)\n",
                 dt, (static_cast<double>(total_size) / (1024.0 * 1024.0 * 1024.0)) / std::max(dt, 1e-3));
}

void MoeExpertPager::load_expert_into_slot(int32_t key, uint8_t* dst_slot, uint8_t slice_mask) {
    if (backend_ == Backend::PACKED_FILE) {
        pread_all(pack_fd_, dst_slot, layout_.slot_bytes,
                  pack_data_offset_ + static_cast<uint64_t>(key) * layout_.slot_bytes);
        return;
    }

    const int layer = key / num_experts_;
    const int exp   = key % num_experts_;
    const LayerSource& ls = layer_sources_[static_cast<size_t>(layer)];

    if (backend_ == Backend::SAFETENSORS_DIRECT) {
        auto copy_sf = [&](const SfSliceSpec& s, size_t off_w, size_t off_s, size_t off_b) {
            int fd = shard_fds_[s.shard_idx];
            pread_all(fd, dst_slot + off_w, s.w_exp_bytes, s.w_base + static_cast<uint64_t>(exp) * s.w_exp_bytes);
            pread_all(fd, dst_slot + off_s, s.s_exp_bytes, s.s_base + static_cast<uint64_t>(exp) * s.s_exp_bytes);
            pread_all(fd, dst_slot + off_b, s.b_exp_bytes, s.b_base + static_cast<uint64_t>(exp) * s.b_exp_bytes);
        };
        if (slice_mask & 0x1u) copy_sf(ls.s_gate, layout_.off_gw, layout_.off_gs, layout_.off_gb);
        if (slice_mask & 0x2u) copy_sf(ls.s_up,   layout_.off_uw, layout_.off_us, layout_.off_ub);
        if (slice_mask & 0x4u) copy_sf(ls.s_down, layout_.off_dw, layout_.off_ds, layout_.off_db);
        return;
    }

    // Backend::GGUF_DIRECT: contiguous pread() + exact NEON Q4_AFFINE_G64 repack directly into arena slot!
    // Supports sub-expert row-range splitting (bits 0..3: gate, up, down_lo, down_hi) so even 1-2 cold
    // misses saturate 4-8 CPU cores in parallel!
    thread_local std::vector<uint8_t> raw_buf;
    thread_local std::vector<float> row_f32;

    auto repack_slice_range = [&](const GgufSliceSpec& s, size_t off_w, size_t off_s, size_t off_b,
                                  uint32_t r0, uint32_t r1) {
        if (r0 >= r1) return;
        const size_t n_rows = static_cast<size_t>(r1 - r0);
        const size_t n_bytes = n_rows * s.row_bytes;
        if (raw_buf.size() < n_bytes) raw_buf.resize(n_bytes);
        if (row_f32.size() < s.cols) row_f32.resize(s.cols);
        int fd = shard_fds_[s.shard_idx];
        const uint64_t file_off = s.base_offset + static_cast<uint64_t>(exp) * s.expert_bytes +
                                  static_cast<uint64_t>(r0) * static_cast<uint64_t>(s.row_bytes);
        pread_all(fd, raw_buf.data(), n_bytes, file_off);

        uint32_t* dst_w = reinterpret_cast<uint32_t*>(dst_slot + off_w);
        uint16_t* dst_s = reinterpret_cast<uint16_t*>(dst_slot + off_s);
        uint16_t* dst_b = reinterpret_cast<uint16_t*>(dst_slot + off_b);
        const size_t ng64 = s.cols / 64u;
        const size_t dw_stride = s.cols / 8u;
        for (uint32_t ri = 0; ri < n_rows; ++ri) {
            const uint32_t r = r0 + ri;
            const uint8_t* src_r = raw_buf.data() + static_cast<size_t>(ri) * s.row_bytes;
            gguf_dequantize_row_to_f32(s.ggml_type, src_r, row_f32.data(), s.cols);
            uint32_t* dwr = dst_w + static_cast<size_t>(r) * dw_stride;
            uint16_t* dsr = dst_s + static_cast<size_t>(r) * ng64;
            uint16_t* dbr = dst_b + static_cast<size_t>(r) * ng64;
            for (size_t g = 0; g < ng64; ++g) {
                quantize_f32_group64_q4_affine(row_f32.data() + g * 64u, dwr + g * 8u, dsr + g, dbr + g);
            }
        }
    };

    if (slice_mask & 0x1u) repack_slice_range(ls.g_gate, layout_.off_gw, layout_.off_gs, layout_.off_gb, 0u, ls.g_gate.rows_per_expert);
    if (slice_mask & 0x2u) repack_slice_range(ls.g_up,   layout_.off_uw, layout_.off_us, layout_.off_ub, 0u, ls.g_up.rows_per_expert);
    const uint32_t d_mid = ls.g_down.rows_per_expert / 2u;
    if ((slice_mask & 0xCu) == 0xCu) {
        repack_slice_range(ls.g_down, layout_.off_dw, layout_.off_ds, layout_.off_db, 0u, ls.g_down.rows_per_expert);
    } else {
        if (slice_mask & 0x4u) repack_slice_range(ls.g_down, layout_.off_dw, layout_.off_ds, layout_.off_db, 0u, d_mid);
        if (slice_mask & 0x8u) repack_slice_range(ls.g_down, layout_.off_dw, layout_.off_ds, layout_.off_db, d_mid, ls.g_down.rows_per_expert);
    }
}

void MoeExpertPager::worker_loop() {
    uint64_t seen_seq = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            pool_cv_.wait(lk, [&]() { return stop_workers_ || batch_seq_ != seen_seq; });
            if (stop_workers_) return;
            seen_seq = batch_seq_;
        }

        const size_t n = cur_jobs_.size();
        while (true) {
            size_t idx = next_job_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n) break;
            const LoadJob& jb = cur_jobs_[idx];
            try {
                load_expert_into_slot(jb.key, arena_ptr_ + static_cast<size_t>(jb.slot) * layout_.slot_bytes, jb.slice_mask);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                if (worker_error_.empty()) worker_error_ = e.what();
            }
            std::lock_guard<std::mutex> lk(pool_mtx_);
            if (--jobs_remaining_ == 0) {
                done_cv_.notify_all();
            }
        }
    }
}

void MoeExpertPager::run_jobs_sync(const std::vector<LoadJob>& jobs) {
    if (jobs.empty()) return;
    auto t0 = std::chrono::steady_clock::now();
    // Sub-expert parallelism when only 1..4 cold GGUF experts miss -> saturates all 4..8 CPU cores!
    std::vector<LoadJob> expanded;
    const std::vector<LoadJob>* run_ptr = &jobs;
    if (backend_ == Backend::GGUF_DIRECT && jobs.size() <= 4u) {
        expanded.reserve(jobs.size() * 4u);
        for (const auto& jb : jobs) {
            expanded.push_back({jb.key, jb.slot, 0x1u}); // gate
            expanded.push_back({jb.key, jb.slot, 0x2u}); // up
            expanded.push_back({jb.key, jb.slot, 0x4u}); // down_lo
            expanded.push_back({jb.key, jb.slot, 0x8u}); // down_hi
        }
        run_ptr = &expanded;
    }
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        cur_jobs_ = *run_ptr;
        next_job_idx_.store(0, std::memory_order_relaxed);
        jobs_remaining_ = cur_jobs_.size();
        worker_error_.clear();
        ++batch_seq_;
    }
    pool_cv_.notify_all();

    std::unique_lock<std::mutex> lk(pool_mtx_);
    done_cv_.wait(lk, [&]() { return jobs_remaining_ == 0; });
    std::string err = worker_error_;
    lk.unlock();

    stats_.bytes_read += static_cast<uint64_t>(jobs.size()) * layout_.slot_bytes;
    stats_.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!err.empty()) {
        throw std::runtime_error("MoeExpertPager worker error: " + err);
    }
}

void MoeExpertPager::wait_prefetch_locked() {
    if (!prefetch_in_flight_) return;
    auto t0 = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lk(pool_mtx_);
        done_cv_.wait(lk, [&]() { return jobs_remaining_ == 0; });
        std::string err = worker_error_;
        lk.unlock();
        if (!err.empty()) {
            prefetch_in_flight_ = false;
            pending_pf_.clear();
            throw std::runtime_error("MoeExpertPager prefetch error: " + err);
        }
    }
    stats_.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (const auto& jb : pending_pf_) {
        key_to_slot_[static_cast<size_t>(jb.key)] = static_cast<int32_t>(jb.slot);
        SlotMeta& sm = slots_[jb.slot];
        sm.key = jb.key;
        sm.ref_bits = 1u;
        sm.from_prefetch = true;
    }
    stats_.prefetch_loads += pending_pf_.size();
    stats_.bytes_read += static_cast<uint64_t>(pending_pf_.size()) * layout_.slot_bytes;
    pending_pf_.clear();
    prefetch_in_flight_ = false;
}

void MoeExpertPager::flush_prefetch() {
    wait_prefetch_locked();
}

uint32_t MoeExpertPager::alloc_victim_slot(bool allow_fail, bool cold_only) {
    // Clock-LFU scan over unpinned slots (never evicts active_cb_gen_ slots!).
    // When cold_only == true (speculative prefetch), NEVER evicts hot slots (ref_bits > 0)!
    const uint32_t max_passes = cold_only ? 1u : 8u;
    for (uint32_t pass = 0; pass < max_passes; ++pass) {
        for (uint32_t step = 0; step < num_slots_; ++step) {
            uint32_t s = clock_hand_;
            clock_hand_ = (clock_hand_ + 1u == num_slots_) ? 0u : (clock_hand_ + 1u);
            SlotMeta& sm = slots_[s];
            if (sm.pin_gen == active_cb_gen_) continue;
            if (sm.key < 0) return s;
            if (sm.ref_bits == 0u || (!cold_only && pass + 1u == max_passes)) {
                key_to_slot_[static_cast<size_t>(sm.key)] = -1;
                sm.key = -1;
                sm.from_prefetch = false;
                stats_.evictions++;
                return s;
            }
            if (!cold_only) sm.ref_bits--;
        }
    }
    if (allow_fail) return 0xFFFFFFFFu;
    throw std::runtime_error("MoeExpertPager: all arena slots pinned (arena too small for active batch)");
}

void MoeExpertPager::start_prefetch_async(int next_layer) {
    if (next_layer < 0 || next_layer >= num_layers_) return;
    if (num_slots_ < static_cast<uint32_t>(3 * std::max(1, top_k_))) return;

    const int base_key = next_layer * num_experts_;
    // Surgical cold-only prefetch: only prefetch up to 2 genuinely hot recurring experts (freq >= 3)
    // and ONLY into empty/cold (ref_bits == 0) slots so speculative prefetch NEVER thrashes hot LFU hits!
    const size_t pf_limit = 2u;
    std::vector<std::pair<uint32_t, int32_t>> cands;
    cands.reserve(16);
    for (int e = 0; e < num_experts_; ++e) {
        int32_t k = base_key + e;
        if (key_to_slot_[static_cast<size_t>(k)] >= 0) continue;
        uint32_t f = layer_freq_[static_cast<size_t>(k)];
        if (f >= 3u) cands.push_back({f, k});
    }
    if (cands.empty()) return;
    if (cands.size() > pf_limit) {
        std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(pf_limit), cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize(pf_limit);
    }

    pending_pf_.clear();
    pending_pf_.reserve(cands.size());
    for (const auto& [freq, k] : cands) {
        (void)freq;
        uint32_t slot = alloc_victim_slot(/*allow_fail=*/true, /*cold_only=*/true);
        if (slot == 0xFFFFFFFFu) break;
        slots_[slot].pin_gen = active_cb_gen_;
        slots_[slot].key = -1;
        pending_pf_.push_back({k, slot, 0xFFu});
    }
    if (pending_pf_.empty()) return;

    std::vector<LoadJob> run_pf;
    if (backend_ == Backend::GGUF_DIRECT) {
        run_pf.reserve(pending_pf_.size() * 4u);
        for (const auto& jb : pending_pf_) {
            run_pf.push_back({jb.key, jb.slot, 0x1u});
            run_pf.push_back({jb.key, jb.slot, 0x2u});
            run_pf.push_back({jb.key, jb.slot, 0x4u});
            run_pf.push_back({jb.key, jb.slot, 0x8u});
        }
    } else {
        run_pf = pending_pf_;
    }

    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        cur_jobs_ = std::move(run_pf);
        next_job_idx_.store(0, std::memory_order_relaxed);
        jobs_remaining_ = cur_jobs_.size();
        worker_error_.clear();
        ++batch_seq_;
        prefetch_in_flight_ = true;
    }
    pool_cv_.notify_all();
}

void MoeExpertPager::resolve_decode(int layer_idx,
                                    const uint32_t* topk_idx,
                                    uint32_t count,
                                    uint32_t* out_slot_idx) {
    // 1. Finalize any background prefetch that overlapped with previous layer's GPU execution
    wait_prefetch_locked();
    // 2. Previous layer's CB has completed -> advance pin generation so old slots are safely evictable
    ++active_cb_gen_;

    const int32_t base_key = static_cast<int32_t>(layer_idx * num_experts_);
    // Deduplicate experts requested across all M * K_top entries
    std::vector<int32_t> uniq_keys;
    uniq_keys.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t e = topk_idx[i];
        if (e >= static_cast<uint32_t>(num_experts_)) e = 0u;
        int32_t k = base_key + static_cast<int32_t>(e);
        if (std::find(uniq_keys.begin(), uniq_keys.end(), k) == uniq_keys.end()) {
            uniq_keys.push_back(k);
        }
    }

    // 3. Pin ALL resident hits BEFORE evicting any victim (guarantees we never evict a hit from this layer!)
    std::vector<int32_t> miss_keys;
    miss_keys.reserve(uniq_keys.size());
    for (int32_t k : uniq_keys) {
        layer_freq_[static_cast<size_t>(k)]++;
        int32_t slot = key_to_slot_[static_cast<size_t>(k)];
        if (slot >= 0) {
            SlotMeta& sm = slots_[static_cast<size_t>(slot)];
            sm.pin_gen = active_cb_gen_;
            if (sm.ref_bits < 7u) sm.ref_bits++;
            if (sm.from_prefetch) {
                stats_.prefetch_hits++;
                sm.from_prefetch = false;
            }
            stats_.hits++;
        } else {
            miss_keys.push_back(k);
            stats_.misses++;
        }
    }

    // 4. Allocate victim slots and load misses in parallel
    if (!miss_keys.empty()) {
        std::vector<LoadJob> jobs;
        jobs.reserve(miss_keys.size());
        for (int32_t k : miss_keys) {
            uint32_t slot = alloc_victim_slot();
            SlotMeta& sm = slots_[slot];
            sm.key = k;
            sm.pin_gen = active_cb_gen_;
            sm.ref_bits = 2u;
            sm.from_prefetch = false;
            key_to_slot_[static_cast<size_t>(k)] = static_cast<int32_t>(slot);
            jobs.push_back({k, slot, 0xFFu});
        }
        run_jobs_sync(jobs);
    }

    // 5. Write resolved physical slot table for GPU SwiGLU + Down
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t e = topk_idx[i];
        if (e >= static_cast<uint32_t>(num_experts_)) e = 0u;
        int32_t k = base_key + static_cast<int32_t>(e);
        out_slot_idx[i] = static_cast<uint32_t>(key_to_slot_[static_cast<size_t>(k)]);
    }

    // 6. Start async next-layer prefetch while GPU runs layer_idx MoE + (layer_idx+1) Attn/Router!
    start_prefetch_async(layer_idx + 1);
}

std::vector<std::vector<uint32_t>> MoeExpertPager::plan_prefill_waves(const uint32_t* topk_idx, uint32_t count) const {
    std::vector<uint8_t> seen(static_cast<size_t>(num_experts_), 0u);
    std::vector<uint32_t> uniq;
    uniq.reserve(static_cast<size_t>(num_experts_));
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t e = topk_idx[i];
        if (e < static_cast<uint32_t>(num_experts_) && !seen[e]) {
            seen[e] = 1u;
            uniq.push_back(e);
        }
    }
    std::vector<std::vector<uint32_t>> waves;
    const size_t max_w = static_cast<size_t>(num_slots_);
    for (size_t off = 0; off < uniq.size(); off += max_w) {
        size_t len = std::min(max_w, uniq.size() - off);
        waves.emplace_back(uniq.begin() + static_cast<ptrdiff_t>(off),
                           uniq.begin() + static_cast<ptrdiff_t>(off + len));
    }
    return waves;
}

void MoeExpertPager::load_prefill_wave(int layer_idx,
                                       const std::vector<uint32_t>& wave_experts,
                                       uint32_t* out_exp_to_slot,
                                       bool is_last_wave) {
    wait_prefetch_locked();
    ++active_cb_gen_;

    for (int e = 0; e < num_experts_; ++e) out_exp_to_slot[e] = 0xFFFFFFFFu;

    const int32_t base_key = static_cast<int32_t>(layer_idx * num_experts_);
    std::vector<uint32_t> misses;
    misses.reserve(wave_experts.size());

    // Pin all hits first!
    for (uint32_t e : wave_experts) {
        int32_t k = base_key + static_cast<int32_t>(e);
        layer_freq_[static_cast<size_t>(k)]++;
        int32_t slot = key_to_slot_[static_cast<size_t>(k)];
        if (slot >= 0) {
            SlotMeta& sm = slots_[static_cast<size_t>(slot)];
            sm.pin_gen = active_cb_gen_;
            if (sm.ref_bits < 7u) sm.ref_bits++;
            if (sm.from_prefetch) {
                stats_.prefetch_hits++;
                sm.from_prefetch = false;
            }
            stats_.hits++;
            out_exp_to_slot[e] = static_cast<uint32_t>(slot);
        } else {
            misses.push_back(e);
            stats_.misses++;
        }
    }

    if (!misses.empty()) {
        std::vector<LoadJob> jobs;
        jobs.reserve(misses.size());
        for (uint32_t e : misses) {
            int32_t k = base_key + static_cast<int32_t>(e);
            uint32_t slot = alloc_victim_slot();
            SlotMeta& sm = slots_[slot];
            sm.key = k;
            sm.pin_gen = active_cb_gen_;
            sm.ref_bits = 2u;
            sm.from_prefetch = false;
            key_to_slot_[static_cast<size_t>(k)] = static_cast<int32_t>(slot);
            out_exp_to_slot[e] = slot;
            jobs.push_back({k, slot, 0xFFu});
        }
        run_jobs_sync(jobs);
    }

    if (is_last_wave && wave_experts.size() + static_cast<size_t>(top_k_) < static_cast<size_t>(num_slots_)) {
        start_prefetch_async(layer_idx + 1);
    }
}

} // namespace mi
