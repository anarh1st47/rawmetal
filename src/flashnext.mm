#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "flashnext.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mach/mach.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace mi {

struct FlashNextModel::DFlash2State {
    // Populated by Commit 4 (native DF2P block drafter)
    bool dummy = false;
};

namespace {

constexpr uint64_t kPage16K = 16384ull;

struct FnxGemvArgs {
    uint32_t n_in, n_out, row_bytes, x_stride, y_stride, n_tok, hc;
    float eps;
};

struct FnxGrArgs {
    uint32_t n_embd, hc, hc_lr, n_tok, apply;
    float eps;
    uint32_t has_inj, pad;
};

struct FnxGdnArgs {
    uint32_t h_k, h_v, channels, commit;
    float eps;
    uint32_t pad;
};

struct FnxQsaArgs {
    uint32_t pos0, max_cells, n_tok;
    float eps;
};

struct FnxMoeArgs {
    uint64_t gate_off, up_off, down_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff, n_tok, topk, n_expert, gx_gu, gx_dn, hc;
    float eps;
};

struct FnxPleArgs {
    uint32_t n_embd, hc;
    float eps;
    uint32_t pad;
};

struct FnxArgmaxArgs {
    uint32_t vocab_size, n_parts;
};

constexpr int P_NG     = 0;
constexpr int P_IGU    = 4;
constexpr int P_IDN    = 8;
constexpr int P_GEXP   = 16;

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return ((v + a - 1ull) / a) * a;
}

const char* gemv_kernel_suffix(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32:     return "f32";
        case GgmlType::BF16:    return "bf16";
        case GgmlType::Q8_0:    return "q8_0";
        case GgmlType::Q4_0:    return "q4_0";
        case GgmlType::Q5_0:    return "q5_0";
        case GgmlType::Q5_1:    return "q5_1";
        case GgmlType::Q2_0:    return "q2_0";
        case GgmlType::Q4_K:    return "q4_k";
        case GgmlType::Q5_K:    return "q5_k";
        case GgmlType::Q6_K:    return "q6_k";
        case GgmlType::IQ4_NL:  return "iq4_nl";
        case GgmlType::IQ4_XS:  return "iq4_xs";
        case GgmlType::IQ3_S:   return "iq3_s";
        case GgmlType::IQ3_XXS: return "iq3_xxs";
        case GgmlType::IQ2_XXS: return "iq2_xxs";
        case GgmlType::IQ2_XS:  return "iq2_xs";
        case GgmlType::IQ2_S:   return "iq2_s";
        default:
            throw std::runtime_error("FlashNext: unsupported Metal GEMV GGML type " + std::to_string(t));
    }
}

uint32_t moe_down_rows_per_tg(uint32_t t) {
    // Matches FNX_DN_INST in shaders/flashnext.metal: Q2_0 -> 32 rows/TG, IQ4_NL/Q8_0/Q4_0/Q5_0/Q5_1 -> 64 rows/TG
    if (t == static_cast<uint32_t>(GgmlType::Q2_0)) return 32u;
    return 64u;
}

bool pread_all(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        ssize_t r = ::pread(fd, p, std::min<size_t>(len, 64ull << 20), static_cast<off_t>(off));
        if (r <= 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        len -= static_cast<size_t>(r);
    }
    return true;
}

void quantize_bf16_row_to_q8_0(const uint16_t* bf16_src, uint8_t* q8_dst, uint32_t n_cols) {
    const uint32_t nb = n_cols / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            uint32_t u = static_cast<uint32_t>(bf16_src[b * 32u + j]) << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            vals[j] = v;
            amax = std::max(amax, std::fabs(v));
        }
        const float d = amax / 127.0f;
        const __fp16 dh = static_cast<__fp16>(d);
        const float df = static_cast<float>(dh);
        const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        uint8_t* out = q8_dst + b * 34u;
        uint16_t dbits = 0;
        std::memcpy(&dbits, &dh, 2);
        std::memcpy(out, &dbits, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::lrintf(vals[j] * inv));
            qs[j] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
}

uint64_t query_phys_mem_bytes() {
    uint64_t phys = 0;
    size_t sz = sizeof(phys);
    sysctlbyname("hw.memsize", &phys, &sz, nullptr, 0);
    return phys;
}

uint64_t query_available_ram_bytes() {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &cnt) != KERN_SUCCESS) {
        return query_phys_mem_bytes() / 2ull;
    }
    vm_size_t pg = 16384;
    host_page_size(mach_host_self(), &pg);
    const uint64_t free_b = static_cast<uint64_t>(vm.free_count) * pg;
    const uint64_t purge_b = static_cast<uint64_t>(vm.purgeable_count) * pg;
    const uint64_t inact_b = static_cast<uint64_t>(vm.inactive_count + vm.speculative_count) * pg;
    const uint64_t file_b = static_cast<uint64_t>(vm.external_page_count) * pg;
    return free_b + purge_b + std::min(inact_b, file_b);
}

} // namespace

// =================================================================================================
// Exact Qwen4Exp PLE n-gram row hashing (bit-identical to Strata's ngram_rows)
// =================================================================================================
void FlashNextModel::compute_ngram_rows(const int32_t* tokens, const int32_t* prev2, int n_tokens,
                                        const uint64_t mult[3], const uint64_t vocab[16],
                                        const uint64_t offset[16], int32_t eos_id, uint32_t* out_rows16) {
    int32_t p0 = prev2[0]; // oldest
    int32_t p1 = prev2[1]; // newest
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[3];
        ctx[0] = tokens[i];
        bool cut = false;
        const int32_t preds[2] = {p1, p0}; // s=1 reads newest (p1), s=2 reads oldest (p0)
        for (int s = 1; s < 3; ++s) {
            const int32_t t = cut ? -1 : preds[s - 1];
            cut = cut || (t < 0) || (t == eos_id);
            ctx[s] = cut ? eos_id : t;
        }
        // n = 2 (bigrams -> heads 0..7), n = 3 (trigrams -> heads 8..15)
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * mult[0];
            for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * mult[j];
            const int base = (n - 2) * 8;
            for (int g = 0; g < 8; ++g) {
                const int h = base + g;
                out_rows16[i * 16 + h] = static_cast<uint32_t>(mixed % vocab[h] + offset[h]);
            }
        }
        p0 = p1;
        p1 = tokens[i];
    }
}

// =================================================================================================
// Constructor / Destructor
// =================================================================================================
FlashNextModel::FlashNextModel(MetalContext& ctx,
                               const std::string& model_spec,
                               int max_seq_len,
                               const std::string& dflash_path,
                               double expert_cache_gb)
    : ctx_(ctx), max_seq_len_(std::max(1024, max_seq_len)) {
    const double t0 = now_ms();
    (void)dflash_path;

    // 1. Parse GGUF metadata (shard 0 + auto-discovered shard 1 PLE table)
    const GgufModelMeta meta = parse_gguf_model(model_spec);
    if (meta.arch != "qwen4exp") {
        throw std::runtime_error("FlashNextModel expects GGUF arch 'qwen4exp', got '" + meta.arch + "'");
    }

    n_embd_        = meta.hidden_size > 0 ? meta.hidden_size : 2560;
    n_layers_      = meta.num_layers > 0 ? meta.num_layers : 48;
    qsa_interval_  = meta.full_attn_interval > 0 ? meta.full_attn_interval : 4;
    n_qsa_         = n_layers_ / qsa_interval_;
    n_gdn_         = n_layers_ - n_qsa_;
    vocab_size_    = meta.vocab_size > 0 ? meta.vocab_size : 248320;
    hc_            = meta.hc_count > 0 ? meta.hc_count : 4;
    hc_lr_         = meta.hc_low_rank > 0 ? meta.hc_low_rank : 320;
    n_ff_          = meta.moe_intermediate_size > 0 ? meta.moe_intermediate_size : 640;
    n_expert_      = meta.num_experts > 0 ? meta.num_experts : 512;
    topk_          = meta.num_experts_per_tok > 0 ? meta.num_experts_per_tok : 10;
    n_head_        = meta.num_attn_heads > 0 ? meta.num_attn_heads : 24;
    n_head_kv_     = meta.num_kv_heads > 0 ? meta.num_kv_heads : 2;
    head_dim_      = meta.head_dim > 0 ? meta.head_dim : 256;
    rope_dim_      = meta.rope_dim > 0 ? meta.rope_dim : 64;
    rope_freq_base_= meta.rope_freq_base > 0.0 ? meta.rope_freq_base : 10000000.0;
    rms_eps_       = static_cast<float>(meta.rms_eps > 0.0 ? meta.rms_eps : 1e-6);
    ssm_state_size_= meta.lin_head_k_dim > 0 ? meta.lin_head_k_dim : 128;
    ssm_k_heads_   = meta.lin_num_k_heads > 0 ? meta.lin_num_k_heads : 16;
    ssm_v_heads_   = meta.lin_num_v_heads > 0 ? meta.lin_num_v_heads : 48;

    if (const char* e = std::getenv("MOMETAL_FNX_HC_Q8"); e && std::string(e) == "0") {
        hc_q8_ = false;
    }

    // 2. Load Metal shader library (cached in persistent MTLBinaryArchive)
    const std::string shader_path = std::string(MOMETAL_SHADER_DIR) + "/flashnext.metal";
    ctx_.load_shader_file("flashnext", shader_path);

    // 3. Open shard 0 & decide Resident Zero-Copy mmap vs Wired Streaming Arena
    shard0_fd_ = ::open(meta.shard_paths[0].c_str(), O_RDONLY);
    if (shard0_fd_ < 0) {
        throw std::runtime_error("FlashNext: cannot open shard 0: " + meta.shard_paths[0]);
    }
    struct stat st0{};
    if (fstat(shard0_fd_, &st0) != 0) {
        ::close(shard0_fd_);
        shard0_fd_ = -1;
        throw std::runtime_error("FlashNext: fstat failed on shard 0");
    }
    const uint64_t shard0_bytes = static_cast<uint64_t>(st0.st_size);

    // Resolve --expert-cache-gb (auto | 0 | N)
    double req_cache_gb = expert_cache_gb;
    if (req_cache_gb < 0.0) {
        if (const char* ec = std::getenv("MOMETAL_EXPERT_CACHE_GB"); ec && ec[0] != '\0') {
            std::string s(ec);
            if (s != "auto") req_cache_gb = std::atof(s.c_str());
        }
    }

    const uint64_t ws_bytes = ctx_.recommended_max_working_set_size();
    const uint64_t phys_bytes = query_phys_mem_bytes();
    // Estimate compact anonymous runtime overhead: ~1.5 GiB (KV8@16K ~200MB, GDN ~108MB, Q8 HC ~740MB, scratch ~150MB)
    const uint64_t est_overhead = 2ull << 30;
    const bool fits_resident = (shard0_bytes + est_overhead <= ws_bytes) &&
                               (shard0_bytes + est_overhead <= static_cast<uint64_t>(0.80 * static_cast<double>(phys_bytes)));

    if (req_cache_gb == 0.0) {
        streaming_ = false;
    } else if (req_cache_gb > 0.0) {
        streaming_ = true;
    } else {
        streaming_ = !fits_resident;
    }

    // Start 12-thread parallel NVMe I/O pool (used for both PLE reads and streaming expert misses)
    init_io_pool(12);

    layers_.resize(static_cast<size_t>(n_layers_));
    if (!streaming_) {
        load_weights_resident(meta);
    } else {
        load_weights_streaming(meta, req_cache_gb);
    }

    build_q8_hc_and_routers(meta);
    init_ple_reader(meta);
    alloc_runtime_buffers();
    build_rope_table();
    reset();

    // Populate ModelInfo
    info_.arch = "qwen4exp";
    info_.model_dir = model_spec;
    info_.vocab_size = vocab_size_;
    info_.hidden_size = n_embd_;
    info_.num_layers = n_layers_;
    info_.num_visits = n_layers_;
    info_.max_seq_len = max_seq_len_;
    info_.eos_token_ids = meta.eos_token_ids.empty() ? std::vector<int>{248046, 248044} : meta.eos_token_ids;
    info_.mapped_weight_bytes = shard0_bytes;
    // KV + GDN + PLE state bytes
    const size_t qsa_kv = static_cast<size_t>(n_qsa_) * static_cast<size_t>(max_seq_len_) *
                          static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_) * 2u;
    const size_t gdn_st = static_cast<size_t>(n_gdn_) * 128u * static_cast<size_t>(ssm_v_heads_) * 128u * 4u;
    info_.kv_cache_bytes = qsa_kv + gdn_st;
    info_.load_time_ms = now_ms() - t0;

    std::string mode_desc = streaming_ ? "SSD-Stream(12T-NVMe)" : "ZeroCopy-mmap";
    if (hc_q8_) mode_desc += " + HC-Q8";
    if (ple_on_) mode_desc += " + PLE(SSD+LRU)";
    info_.quant_desc = "FlashNext-GGUF (" + mode_desc + ")";

    std::fprintf(stderr,
                 "[flashnext] Loaded Qwen3.8-Flash-Next (%dL: %d GDN + %d QSA, %d exp top-%d, H=%d) | %s | shard0=%.2f GiB | load=%.1f ms\n",
                 n_layers_, n_gdn_, n_qsa_, n_expert_, topk_, n_embd_,
                 mode_desc.c_str(),
                 static_cast<double>(shard0_bytes) / double(1ull << 30),
                 info_.load_time_ms);
}

FlashNextModel::~FlashNextModel() {
    stop_io_pool();
    if (ple_fd_ >= 0) {
        ::close(ple_fd_);
        ple_fd_ = -1;
    }
    for (size_t i = 0; i < arena_ptrs_.size(); ++i) {
        if (arena_ptrs_[i]) {
            ::munlock(arena_ptrs_[i], arena_sizes_[i]);
            ::free(arena_ptrs_[i]);
        }
    }
    arena_chunks_.clear();
    mmap_chunks_.clear();
    if (shard0_mmap_ && shard0_mmap_ != MAP_FAILED) {
        ::munmap(shard0_mmap_, shard0_mmap_len_);
        shard0_mmap_ = nullptr;
    }
    if (shard0_fd_ >= 0) {
        ::close(shard0_fd_);
        shard0_fd_ = -1;
    }
}

// =================================================================================================
// Parallel NVMe I/O Worker Pool
// =================================================================================================
void FlashNextModel::init_io_pool(int n_threads) {
    io_stop_ = false;
    io_workers_.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        io_workers_.emplace_back([this] {
            uint64_t my_gen = 0;
            for (;;) {
                const std::function<void(int)>* fn = nullptr;
                int total = 0;
                {
                    std::unique_lock<std::mutex> lk(io_mtx_);
                    io_cv_.wait(lk, [&] { return io_stop_ || io_gen_ != my_gen; });
                    if (io_stop_) return;
                    my_gen = io_gen_;
                    fn = io_fn_;
                    total = io_total_;
                }
                for (;;) {
                    const int idx = io_next_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total) break;
                    (*fn)(idx);
                }
                {
                    std::lock_guard<std::mutex> lk(io_mtx_);
                    ++io_finished_;
                    if (io_finished_ == static_cast<int>(io_workers_.size())) {
                        io_done_cv_.notify_one();
                    }
                }
            }
        });
    }
}

void FlashNextModel::stop_io_pool() {
    if (io_workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        io_stop_ = true;
    }
    io_cv_.notify_all();
    for (auto& th : io_workers_) {
        if (th.joinable()) th.join();
    }
    io_workers_.clear();
}

void FlashNextModel::parallel_for_io(int count, const std::function<void(int)>& fn) {
    if (count <= 0) return;
    if (count == 1 || io_workers_.empty()) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        io_fn_ = &fn;
        io_total_ = count;
        io_next_.store(0, std::memory_order_relaxed);
        io_finished_ = 0;
        ++io_gen_;
    }
    io_cv_.notify_all();
    std::unique_lock<std::mutex> lk(io_mtx_);
    io_done_cv_.wait(lk, [&] { return io_finished_ == static_cast<int>(io_workers_.size()); });
}

// =================================================================================================
// Weight Loading: Resident Zero-Copy Overlapping mmap Mode
// =================================================================================================
std::pair<id, uint64_t> FlashNextModel::bind_mmap_range(uint64_t file_off, uint64_t span) const {
    for (const auto& c : mmap_chunks_) {
        if (file_off >= c.base && file_off + span <= c.base + c.len) {
            return {c.buf, file_off - c.base};
        }
    }
    throw std::runtime_error("FlashNext: tensor range [" + std::to_string(file_off) + ", +" +
                             std::to_string(span) + ") does not fit any overlapping mmap chunk");
}

FlashNextModel::TensorRef FlashNextModel::make_tensor_ref(const GgufTensorEntry& e, bool from_dense_buf) const {
    TensorRef tr;
    tr.ggml_type = e.ggml_type;
    tr.bytes = e.nbytes;
    tr.file_offset = e.file_offset;
    if (e.dims.size() >= 2) {
        tr.cols = static_cast<uint32_t>(e.dims.back());
        uint64_t outer = 1;
        for (size_t d = 0; d + 1 < e.dims.size(); ++d) outer *= e.dims[d];
        tr.rows = static_cast<uint32_t>(outer);
        tr.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, tr.cols));
    } else if (e.dims.size() == 1) {
        tr.rows = 1;
        tr.cols = static_cast<uint32_t>(e.dims[0]);
        tr.row_bytes = static_cast<uint32_t>(e.nbytes);
    }
    if (from_dense_buf) {
        auto it = dense_offs_.find(e.gguf_name);
        if (it == dense_offs_.end()) {
            throw std::runtime_error("FlashNext: missing dense buffer offset for " + e.gguf_name);
        }
        tr.buf = dense_buf_;
        tr.offset = it->second;
    } else {
        auto [b, off] = bind_mmap_range(e.file_offset, e.nbytes);
        tr.buf = b;
        tr.offset = off;
    }
    return tr;
}

void FlashNextModel::load_weights_resident(const GgufModelMeta& meta) {
    struct stat st{};
    if (fstat(shard0_fd_, &st) != 0) throw std::runtime_error("FlashNext: fstat failed");
    const uint64_t fsize = static_cast<uint64_t>(st.st_size);
    shard0_mmap_len_ = static_cast<size_t>(align_up(fsize, kPage16K));
    shard0_mmap_ = ::mmap(nullptr, shard0_mmap_len_, PROT_READ, MAP_SHARED, shard0_fd_, 0);
    if (shard0_mmap_ == MAP_FAILED) {
        shard0_mmap_ = nullptr;
        throw std::runtime_error("FlashNext: mmap shard 0 failed");
    }

    auto find_t = [&](const std::string& name) -> const GgufTensorEntry& {
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) throw std::runtime_error("FlashNext: missing tensor " + name);
        return meta.tensors[it->second];
    };

    // Determine max span of any single layer's (gate_exps, up_exps, down_exps) triple for chunk overlap
    uint64_t max_span = 2ull << 30;
    for (int l = 0; l < n_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto& g = find_t(p + "ffn_gate_exps.weight");
        const auto& u = find_t(p + "ffn_up_exps.weight");
        const auto& d = find_t(p + "ffn_down_exps.weight");
        const uint64_t lo = std::min({g.file_offset, u.file_offset, d.file_offset});
        const uint64_t hi = std::max({g.file_offset + g.nbytes, u.file_offset + u.nbytes, d.file_offset + d.nbytes});
        max_span = std::max(max_span, align_up(hi - lo + (64ull << 20), kPage16K));
    }

    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    const uint64_t max_buf = ([dev maxBufferLength] / kPage16K) * kPage16K;
    if (shard0_mmap_len_ <= max_buf) {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:shard0_mmap_
                                                 length:shard0_mmap_len_
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (!b) throw std::runtime_error("FlashNext: newBufferWithBytesNoCopy failed");
        mmap_chunks_.push_back({0ull, shard0_mmap_len_, b});
    } else {
        if (max_span >= max_buf) {
            throw std::runtime_error("FlashNext: single layer expert span exceeds maxBufferLength");
        }
        const uint64_t stride = ((max_buf - max_span) / kPage16K) * kPage16K;
        for (uint64_t base = 0; base < shard0_mmap_len_; ) {
            const uint64_t len = std::min<uint64_t>(max_buf, shard0_mmap_len_ - base);
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(static_cast<uint8_t*>(shard0_mmap_) + base)
                                                     length:static_cast<NSUInteger>(len)
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
            if (!b) throw std::runtime_error("FlashNext: overlapping chunk newBufferWithBytesNoCopy failed");
            mmap_chunks_.push_back({base, len, b});
            if (base + len >= shard0_mmap_len_) break;
            base += stride;
        }
        std::fprintf(stderr, "[flashnext] Wrapped %.2f GiB shard 0 as %zu overlapping zero-copy Metal chunks (maxBuf=%.2f GiB)\n",
                     double(shard0_mmap_len_) / double(1ull << 30), mmap_chunks_.size(),
                     double(max_buf) / double(1ull << 30));
    }

    // Advise OS to page in dense non-expert weights (~4 GB) while keeping experts demand-paged cleanly
    for (const auto& t : meta.tensors) {
        if (t.shard_idx != 0) continue;
        if (t.gguf_name.find("_exps.weight") != std::string::npos) continue;
        if (t.gguf_name == "per_layer_token_embd.weight") continue;
        const uint64_t p0 = (t.file_offset / kPage16K) * kPage16K;
        const uint64_t p1 = align_up(t.file_offset + t.nbytes, kPage16K);
        if (p1 <= shard0_mmap_len_) {
            ::madvise(static_cast<uint8_t*>(shard0_mmap_) + p0, static_cast<size_t>(p1 - p0), MADV_WILLNEED);
        }
    }

    // Bind global & layer tensors
    tok_embd_    = make_tensor_ref(find_t("token_embd.weight"), false);
    out_hc_norm_ = make_tensor_ref(find_t("output_hc_norm.weight"), false);
    out_hc_down_ = make_tensor_ref(find_t("output_hc_down.weight"), false);
    out_hc_up_   = make_tensor_ref(find_t("output_hc_up.weight"), false);
    lm_head_     = make_tensor_ref(find_t("output.weight"), false);

    int gdn_i = 0, qsa_i = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.is_qsa = ((l % qsa_interval_) == (qsa_interval_ - 1));
        lw.sub_idx = lw.is_qsa ? (qsa_i++) : (gdn_i++);

        lw.hc_attn_norm   = make_tensor_ref(find_t(p + "hc_attn_norm.weight"), false);
        lw.hc_attn_down   = make_tensor_ref(find_t(p + "hc_attn_down.weight"), false);
        lw.hc_attn_up     = make_tensor_ref(find_t(p + "hc_attn_up.weight"), false);
        lw.hc_attn_inject = make_tensor_ref(find_t(p + "hc_attn_inject.weight"), false);

        if (!lw.is_qsa) {
            lw.attn_qkv    = make_tensor_ref(find_t(p + "attn_qkv.weight"), false);
            lw.attn_gate   = make_tensor_ref(find_t(p + "attn_gate.weight"), false);
            lw.ssm_alpha   = make_tensor_ref(find_t(p + "ssm_alpha.weight"), false);
            lw.ssm_beta    = make_tensor_ref(find_t(p + "ssm_beta.weight"), false);
            lw.ssm_conv1d  = make_tensor_ref(find_t(p + "ssm_conv1d.weight"), false);
            lw.ssm_dt_bias = make_tensor_ref(find_t(p + "ssm_dt.bias"), false);
            lw.ssm_a       = make_tensor_ref(find_t(p + "ssm_a"), false);
            lw.ssm_norm    = make_tensor_ref(find_t(p + "ssm_norm.weight"), false);
            lw.ssm_out     = make_tensor_ref(find_t(p + "ssm_out.weight"), false);
        } else {
            lw.attn_q      = make_tensor_ref(find_t(p + "attn_q.weight"), false);
            lw.attn_k      = make_tensor_ref(find_t(p + "attn_k.weight"), false);
            lw.attn_v      = make_tensor_ref(find_t(p + "attn_v.weight"), false);
            lw.idx_q_proj  = make_tensor_ref(find_t(p + "indexer.q_proj.weight"), false);
            lw.idx_k_proj  = make_tensor_ref(find_t(p + "indexer.k_proj.weight"), false);
            lw.attn_q_norm = make_tensor_ref(find_t(p + "attn_q_norm.weight"), false);
            lw.attn_k_norm = make_tensor_ref(find_t(p + "attn_k_norm.weight"), false);
            lw.idx_q_norm  = make_tensor_ref(find_t(p + "indexer.q_norm.weight"), false);
            lw.idx_k_norm  = make_tensor_ref(find_t(p + "indexer.k_norm.weight"), false);
            lw.attn_output = make_tensor_ref(find_t(p + "attn_output.weight"), false);
        }

        lw.hc_ffn_norm    = make_tensor_ref(find_t(p + "hc_ffn_norm.weight"), false);
        lw.hc_ffn_down    = make_tensor_ref(find_t(p + "hc_ffn_down.weight"), false);
        lw.hc_ffn_up      = make_tensor_ref(find_t(p + "hc_ffn_up.weight"), false);
        lw.hc_ffn_inject  = make_tensor_ref(find_t(p + "hc_ffn_inject.weight"), false);

        lw.router_w       = make_tensor_ref(find_t(p + "ffn_gate_inp.weight"), false);
        lw.shexp_gate_inp = make_tensor_ref(find_t(p + "ffn_gate_inp_shexp.weight"), false);
        lw.shexp_gate     = make_tensor_ref(find_t(p + "ffn_gate_shexp.weight"), false);
        lw.shexp_up       = make_tensor_ref(find_t(p + "ffn_up_shexp.weight"), false);
        lw.shexp_down     = make_tensor_ref(find_t(p + "ffn_down_shexp.weight"), false);

        const auto& eg = find_t(p + "ffn_gate_exps.weight");
        const auto& eu = find_t(p + "ffn_up_exps.weight");
        const auto& ed = find_t(p + "ffn_down_exps.weight");
        lw.exp_gu_type      = eg.ggml_type;
        lw.exp_dn_type      = ed.ggml_type;
        lw.exp_gu_row_bytes = static_cast<uint32_t>(ggml_row_bytes(eg.ggml_type, static_cast<size_t>(n_embd_)));
        lw.exp_dn_row_bytes = static_cast<uint32_t>(ggml_row_bytes(ed.ggml_type, static_cast<size_t>(n_ff_)));
        lw.exp_gu_stride    = static_cast<uint64_t>(lw.exp_gu_row_bytes) * static_cast<uint64_t>(n_ff_);
        lw.exp_dn_stride    = static_cast<uint64_t>(lw.exp_dn_row_bytes) * static_cast<uint64_t>(n_embd_);
        lw.exp_gate_file_off = eg.file_offset;
        lw.exp_up_file_off   = eu.file_offset;
        lw.exp_down_file_off = ed.file_offset;

        const uint64_t lo = std::min({eg.file_offset, eu.file_offset, ed.file_offset});
        const uint64_t hi = std::max({eg.file_offset + eg.nbytes, eu.file_offset + eu.nbytes, ed.file_offset + ed.nbytes});
        auto [cbuf, coff] = bind_mmap_range(lo, hi - lo);
        lw.exp_chunk_buf      = cbuf;
        lw.exp_chunk_base_off = coff;
        lw.exp_gate_rel       = eg.file_offset - lo;
        lw.exp_up_rel         = eu.file_offset - lo;
        lw.exp_down_rel       = ed.file_offset - lo;
    }
}

// =================================================================================================
// Weight Loading: Wired Clock-LFU Streaming Arena + 12-Thread Concurrent NVMe pread Mode
// =================================================================================================
void FlashNextModel::load_weights_streaming(const GgufModelMeta& meta, double cache_gb) {
    // Enable F_NOCACHE so expert streaming never pollutes macOS file cache
    fcntl(shard0_fd_, F_NOCACHE, 1);
    fcntl(shard0_fd_, F_RDAHEAD, 0);

    // 1. Load ALL dense (non-expert) shard-0 tensors into one compact shared MTLBuffer in parallel
    std::vector<const GgufTensorEntry*> dense_ts;
    uint64_t dense_tot = 0;
    for (const auto& t : meta.tensors) {
        if (t.shard_idx != 0) continue;
        if (t.gguf_name.find("_exps.weight") != std::string::npos) continue;
        if (t.gguf_name == "per_layer_token_embd.weight") continue;
        dense_offs_[t.gguf_name] = dense_tot;
        dense_ts.push_back(&t);
        dense_tot = align_up(dense_tot + t.nbytes, 256ull);
    }
    dense_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(align_up(dense_tot, kPage16K)));
    uint8_t* dp = static_cast<uint8_t*>([(id<MTLBuffer>)dense_buf_ contents]);
    std::atomic<bool> read_ok{true};
    parallel_for_io(static_cast<int>(dense_ts.size()), [&](int i) {
        const GgufTensorEntry* t = dense_ts[static_cast<size_t>(i)];
        if (!pread_all(shard0_fd_, dp + dense_offs_[t->gguf_name], static_cast<size_t>(t->nbytes), t->file_offset)) {
            read_ok.store(false, std::memory_order_relaxed);
        }
    });
    if (!read_ok.load()) throw std::runtime_error("FlashNext: failed reading dense tensors from shard 0");

    auto find_t = [&](const std::string& name) -> const GgufTensorEntry& {
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) throw std::runtime_error("FlashNext: missing tensor " + name);
        return meta.tensors[it->second];
    };

    tok_embd_    = make_tensor_ref(find_t("token_embd.weight"), true);
    out_hc_norm_ = make_tensor_ref(find_t("output_hc_norm.weight"), true);
    out_hc_down_ = make_tensor_ref(find_t("output_hc_down.weight"), true);
    out_hc_up_   = make_tensor_ref(find_t("output_hc_up.weight"), true);
    lm_head_     = make_tensor_ref(find_t("output.weight"), true);

    int gdn_i = 0, qsa_i = 0;
    std::vector<uint64_t> layer_slot_pages(static_cast<size_t>(n_layers_));
    for (int l = 0; l < n_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerWeights& lw = layers_[static_cast<size_t>(l)];
        lw.is_qsa = ((l % qsa_interval_) == (qsa_interval_ - 1));
        lw.sub_idx = lw.is_qsa ? (qsa_i++) : (gdn_i++);

        lw.hc_attn_norm   = make_tensor_ref(find_t(p + "hc_attn_norm.weight"), true);
        lw.hc_attn_down   = make_tensor_ref(find_t(p + "hc_attn_down.weight"), true);
        lw.hc_attn_up     = make_tensor_ref(find_t(p + "hc_attn_up.weight"), true);
        lw.hc_attn_inject = make_tensor_ref(find_t(p + "hc_attn_inject.weight"), true);

        if (!lw.is_qsa) {
            lw.attn_qkv    = make_tensor_ref(find_t(p + "attn_qkv.weight"), true);
            lw.attn_gate   = make_tensor_ref(find_t(p + "attn_gate.weight"), true);
            lw.ssm_alpha   = make_tensor_ref(find_t(p + "ssm_alpha.weight"), true);
            lw.ssm_beta    = make_tensor_ref(find_t(p + "ssm_beta.weight"), true);
            lw.ssm_conv1d  = make_tensor_ref(find_t(p + "ssm_conv1d.weight"), true);
            lw.ssm_dt_bias = make_tensor_ref(find_t(p + "ssm_dt.bias"), true);
            lw.ssm_a       = make_tensor_ref(find_t(p + "ssm_a"), true);
            lw.ssm_norm    = make_tensor_ref(find_t(p + "ssm_norm.weight"), true);
            lw.ssm_out     = make_tensor_ref(find_t(p + "ssm_out.weight"), true);
        } else {
            lw.attn_q      = make_tensor_ref(find_t(p + "attn_q.weight"), true);
            lw.attn_k      = make_tensor_ref(find_t(p + "attn_k.weight"), true);
            lw.attn_v      = make_tensor_ref(find_t(p + "attn_v.weight"), true);
            lw.idx_q_proj  = make_tensor_ref(find_t(p + "indexer.q_proj.weight"), true);
            lw.idx_k_proj  = make_tensor_ref(find_t(p + "indexer.k_proj.weight"), true);
            lw.attn_q_norm = make_tensor_ref(find_t(p + "attn_q_norm.weight"), true);
            lw.attn_k_norm = make_tensor_ref(find_t(p + "attn_k_norm.weight"), true);
            lw.idx_q_norm  = make_tensor_ref(find_t(p + "indexer.q_norm.weight"), true);
            lw.idx_k_norm  = make_tensor_ref(find_t(p + "indexer.k_norm.weight"), true);
            lw.attn_output = make_tensor_ref(find_t(p + "attn_output.weight"), true);
        }

        lw.hc_ffn_norm    = make_tensor_ref(find_t(p + "hc_ffn_norm.weight"), true);
        lw.hc_ffn_down    = make_tensor_ref(find_t(p + "hc_ffn_down.weight"), true);
        lw.hc_ffn_up      = make_tensor_ref(find_t(p + "hc_ffn_up.weight"), true);
        lw.hc_ffn_inject  = make_tensor_ref(find_t(p + "hc_ffn_inject.weight"), true);

        lw.router_w       = make_tensor_ref(find_t(p + "ffn_gate_inp.weight"), true);
        lw.shexp_gate_inp = make_tensor_ref(find_t(p + "ffn_gate_inp_shexp.weight"), true);
        lw.shexp_gate     = make_tensor_ref(find_t(p + "ffn_gate_shexp.weight"), true);
        lw.shexp_up       = make_tensor_ref(find_t(p + "ffn_up_shexp.weight"), true);
        lw.shexp_down     = make_tensor_ref(find_t(p + "ffn_down_shexp.weight"), true);

        const auto& eg = find_t(p + "ffn_gate_exps.weight");
        const auto& eu = find_t(p + "ffn_up_exps.weight");
        const auto& ed = find_t(p + "ffn_down_exps.weight");
        lw.exp_gu_type       = eg.ggml_type;
        lw.exp_dn_type       = ed.ggml_type;
        lw.exp_gu_row_bytes  = static_cast<uint32_t>(ggml_row_bytes(eg.ggml_type, static_cast<size_t>(n_embd_)));
        lw.exp_dn_row_bytes  = static_cast<uint32_t>(ggml_row_bytes(ed.ggml_type, static_cast<size_t>(n_ff_)));
        lw.exp_gu_stride     = static_cast<uint64_t>(lw.exp_gu_row_bytes) * static_cast<uint64_t>(n_ff_);
        lw.exp_dn_stride     = static_cast<uint64_t>(lw.exp_dn_row_bytes) * static_cast<uint64_t>(n_embd_);
        lw.exp_gate_file_off = eg.file_offset;
        lw.exp_up_file_off   = eu.file_offset;
        lw.exp_down_file_off = ed.file_offset;
        lw.exp_gate_rel      = 0;
        lw.exp_up_rel        = lw.exp_gu_stride;
        lw.exp_down_rel      = 2ull * lw.exp_gu_stride;
        layer_slot_pages[static_cast<size_t>(l)] = align_up(2ull * lw.exp_gu_stride + lw.exp_dn_stride, kPage16K) / kPage16K;
    }

    // 2. Partition layers into size classes (<=15% waste per class)
    std::vector<uint64_t> uniq = layer_slot_pages;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::vector<uint64_t> tops;
    for (auto it = uniq.rbegin(); it != uniq.rend(); ++it) {
        if (tops.empty() || static_cast<double>(*it) < 0.85 * static_cast<double>(tops.back())) {
            tops.push_back(*it);
        }
    }
    arena_classes_.resize(tops.size());
    std::vector<uint64_t> cls_layer_cnt(tops.size(), 0);
    for (size_t c = 0; c < tops.size(); ++c) arena_classes_[c].slot_bytes = tops[c] * kPage16K;
    for (int l = 0; l < n_layers_; ++l) {
        int best = 0;
        for (size_t c = 0; c < tops.size(); ++c) {
            if (tops[c] >= layer_slot_pages[static_cast<size_t>(l)]) best = static_cast<int>(c);
        }
        layers_[static_cast<size_t>(l)].arena_cls = best;
        cls_layer_cnt[static_cast<size_t>(best)]++;
    }

    // 3. Budget the wired expert arena safely
    const uint64_t phys = query_phys_mem_bytes();
    const uint64_t avail = query_available_ram_bytes();
    const uint64_t ws = ctx_.recommended_max_working_set_size();
    uint64_t budget_bytes = 0;
    if (cache_gb > 0.0) {
        budget_bytes = static_cast<uint64_t>(cache_gb * double(1ull << 30));
    } else {
        const uint64_t cap_phys = static_cast<uint64_t>(0.58 * static_cast<double>(phys));
        const uint64_t cap_ws = (ws > dense_tot + (4ull << 30)) ? (ws - dense_tot - (4ull << 30)) : (2ull << 30);
        const uint64_t cap_avail = (avail > (8ull << 30)) ? (avail - (8ull << 30)) : (2ull << 30);
        budget_bytes = std::min({cap_phys, cap_ws, cap_avail});
    }
    budget_bytes = std::max<uint64_t>(budget_bytes, 2ull << 30);

    // Allocate up to 4 page-aligned wired chunks (each <= 16 GiB & <= maxBufferLength)
    id<MTLDevice> dev = (id<MTLDevice>)ctx_.device();
    const uint64_t max_chunk = std::min<uint64_t>(16ull << 30, ([dev maxBufferLength] / kPage16K) * kPage16K);
    uint64_t rem = align_up(budget_bytes, kPage16K);
    uint64_t total_alloc = 0;
    while (rem > 0 && arena_chunks_.size() < 4) {
        const uint64_t csz = std::min(rem, max_chunk);
        void* raw = nullptr;
        if (::posix_memalign(&raw, kPage16K, static_cast<size_t>(csz)) != 0 || !raw) break;
        ::mlock(raw, static_cast<size_t>(csz)); // wire to prevent macOS compression
        id<MTLBuffer> mb = [dev newBufferWithBytesNoCopy:raw
                                                  length:static_cast<NSUInteger>(csz)
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (!mb) {
            ::munlock(raw, static_cast<size_t>(csz));
            ::free(raw);
            break;
        }
        arena_chunks_.push_back(mb);
        arena_ptrs_.push_back(raw);
        arena_sizes_.push_back(static_cast<size_t>(csz));
        total_alloc += csz;
        rem -= csz;
    }
    if (arena_chunks_.empty()) throw std::runtime_error("FlashNext: failed to allocate streaming expert arena");

    // Carve arena chunks proportionally across size classes
    uint64_t total_weight = 0;
    for (size_t c = 0; c < arena_classes_.size(); ++c) total_weight += cls_layer_cnt[c] * arena_classes_[c].slot_bytes;
    size_t cur_chunk = 0;
    uint64_t cur_off = 0;
    for (size_t c = 0; c < arena_classes_.size(); ++c) {
        const uint64_t sb = arena_classes_[c].slot_bytes;
        const uint64_t target = (total_alloc * (cls_layer_cnt[c] * sb)) / std::max<uint64_t>(1ull, total_weight);
        const uint64_t n_slots = std::max<uint64_t>(static_cast<uint64_t>(topk_ * MAX_WIN), target / sb);
        for (uint64_t s = 0; s < n_slots; ++s) {
            if (cur_chunk >= arena_chunks_.size()) break;
            if (cur_off + sb > arena_sizes_[cur_chunk]) {
                ++cur_chunk;
                cur_off = 0;
                if (cur_chunk >= arena_chunks_.size()) break;
            }
            ArenaSlot slot;
            slot.smap_val = (static_cast<uint32_t>(cur_chunk) << 28) | static_cast<uint32_t>(cur_off / kPage16K);
            slot.ptr = static_cast<uint8_t*>(arena_ptrs_[cur_chunk]) + cur_off;
            arena_classes_[c].slots.push_back(slot);
            cur_off += sb;
        }
    }

    expert_slot_.assign(static_cast<size_t>(n_layers_ * n_expert_), -1);
    buf_smap_ = ctx_.alloc_shared(static_cast<size_t>(n_layers_ * n_expert_) * sizeof(uint32_t));
    std::memset([(id<MTLBuffer>)buf_smap_ contents], 0, static_cast<size_t>(n_layers_ * n_expert_) * sizeof(uint32_t));

    size_t tot_slots = 0;
    for (const auto& ac : arena_classes_) tot_slots += ac.slots.size();
    std::fprintf(stderr, "[flashnext] Wired streaming arena: %.2f GiB (%zu chunks, %zu slots across %zu size classes, %.1f%% of all %d experts)\n",
                 double(total_alloc) / double(1ull << 30), arena_chunks_.size(), tot_slots, arena_classes_.size(),
                 100.0 * double(tot_slots) / double(n_layers_ * n_expert_), n_layers_ * n_expert_);
}

// =================================================================================================
// Load-Time Q8_0 Compression of BF16 Hyper-Connections & Routers (~657 MB/token bandwidth saved!)
// =================================================================================================
void FlashNextModel::build_q8_hc_and_routers(const GgufModelMeta& /*meta*/) {
    if (!hc_q8_) return;
    struct Job { TensorRef* ref; uint64_t dst_off; uint64_t dst_bytes; };
    std::vector<Job> jobs;
    uint64_t total_q8 = 0;

    auto add_if_bf16 = [&](TensorRef& tr) {
        if (tr.ggml_type != static_cast<uint32_t>(GgmlType::BF16)) return;
        if ((tr.cols % 32u) != 0u) return;
        const uint64_t qrb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), tr.cols);
        const uint64_t qbytes = static_cast<uint64_t>(tr.rows) * qrb;
        jobs.push_back({&tr, total_q8, qbytes});
        total_q8 = align_up(total_q8 + qbytes, 256ull);
    };

    add_if_bf16(out_hc_down_);
    add_if_bf16(out_hc_up_);
    for (int l = 0; l < n_layers_; ++l) {
        auto& lw = layers_[static_cast<size_t>(l)];
        add_if_bf16(lw.hc_attn_down);
        add_if_bf16(lw.hc_attn_up);
        add_if_bf16(lw.hc_ffn_down);
        add_if_bf16(lw.hc_ffn_up);
        add_if_bf16(lw.router_w);
    }
    if (jobs.empty()) return;

    q8_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(align_up(total_q8, kPage16K)));
    uint8_t* qbase = static_cast<uint8_t*>([(id<MTLBuffer>)q8_buf_ contents]);

    parallel_for_io(static_cast<int>(jobs.size()), [&](int idx) {
        const Job& jb = jobs[static_cast<size_t>(idx)];
        TensorRef* tr = jb.ref;
        const uint8_t* src_base = static_cast<const uint8_t*>([(id<MTLBuffer>)tr->buf contents]) + tr->offset;
        uint8_t* dst_base = qbase + jb.dst_off;
        const uint32_t qrb = static_cast<uint32_t>(ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), tr->cols));
        for (uint32_t r = 0; r < tr->rows; ++r) {
            const uint16_t* srow = reinterpret_cast<const uint16_t*>(src_base + static_cast<uint64_t>(r) * tr->row_bytes);
            quantize_bf16_row_to_q8_0(srow, dst_base + static_cast<uint64_t>(r) * qrb, tr->cols);
        }
        tr->buf       = q8_buf_;
        tr->offset    = jb.dst_off;
        tr->bytes     = jb.dst_bytes;
        tr->ggml_type = static_cast<uint32_t>(GgmlType::Q8_0);
        tr->row_bytes = qrb;
    });
}

// =================================================================================================
// PLE N-Gram Table (Shard 2) Initialization & Parallel Cached Gather
// =================================================================================================
void FlashNextModel::init_ple_reader(const GgufModelMeta& meta) {
    auto it_tbl = meta.by_canonical.find("per_layer_token_embd.weight");
    auto it_key = meta.by_canonical.find("blk.1.ple_key.weight");
    if (it_tbl == meta.by_canonical.end() || it_key == meta.by_canonical.end()) {
        ple_on_ = false;
        return;
    }
    const auto& te = meta.tensors[it_tbl->second];
    const std::string& ple_path = meta.shard_paths[te.shard_idx];
    ple_fd_ = ::open(ple_path.c_str(), O_RDONLY);
    if (ple_fd_ < 0) {
        std::fprintf(stderr, "[flashnext] Warning: cannot open PLE shard %s; PLE disabled\n", ple_path.c_str());
        ple_on_ = false;
        return;
    }
    fcntl(ple_fd_, F_NOCACHE, 1);
    fcntl(ple_fd_, F_RDAHEAD, 0);

    ple_data_off_  = te.file_offset;
    ple_type_      = te.ggml_type;
    ple_row_bytes_ = static_cast<uint32_t>(ggml_row_bytes(te.ggml_type, static_cast<size_t>(meta.ple_head_dim)));
    ple_eos_id_    = meta.ple_eos_token_id;
    if (meta.ple_multipliers.size() == 3) {
        for (int i = 0; i < 3; ++i) ple_mult_[i] = meta.ple_multipliers[static_cast<size_t>(i)];
    }
    if (meta.ple_head_vocab_sizes.size() == 16 && meta.ple_head_offsets.size() == 16) {
        for (int h = 0; h < 16; ++h) {
            ple_vocab_[h]  = meta.ple_head_vocab_sizes[static_cast<size_t>(h)];
            ple_offset_[h] = meta.ple_head_offsets[static_cast<size_t>(h)];
        }
    } else {
        // Default Flash-Next artifact constants
        static constexpr uint64_t kDefVocab[16] = {
            20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
            20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171
        };
        uint64_t off = 0;
        for (int h = 0; h < 16; ++h) {
            ple_vocab_[h] = kDefVocab[h];
            ple_offset_[h] = off;
            off += kDefVocab[h];
        }
    }

    auto find_t = [&](const std::string& name) -> const GgufTensorEntry& {
        auto it = meta.by_canonical.find(name);
        if (it == meta.by_canonical.end()) throw std::runtime_error("FlashNext: missing PLE tensor " + name);
        return meta.tensors[it->second];
    };

    ple_key_        = make_tensor_ref(find_t("blk.1.ple_key.weight"), streaming_);
    ple_value_      = make_tensor_ref(find_t("blk.1.ple_value.weight"), streaming_);
    ple_norm_key_   = make_tensor_ref(find_t("blk.1.ple_norm_key.weight"), streaming_);
    ple_norm_query_ = make_tensor_ref(find_t("blk.1.ple_norm_query.weight"), streaming_);
    ple_norm_conv_  = make_tensor_ref(find_t("blk.1.ple_norm_conv.weight"), streaming_);
    ple_conv1d_     = make_tensor_ref(find_t("blk.1.ple_conv1d.weight"), streaming_);

    // Ensure ple_conv1d is F16 for fnx_ple_conv_add
    if (ple_conv1d_.ggml_type != static_cast<uint32_t>(GgmlType::F16)) {
        const size_t ne = static_cast<size_t>(hc_ * n_embd_ * 4);
        ple_conv1d_f16_buf_ = ctx_.alloc_shared_uninit(ne * 2u);
        std::vector<float> tmp(ne);
        const uint8_t* src = static_cast<const uint8_t*>([(id<MTLBuffer>)ple_conv1d_.buf contents]) + ple_conv1d_.offset;
        gguf_dequantize_row_to_f32(ple_conv1d_.ggml_type, src, tmp.data(), ne);
        __fp16* dst = static_cast<__fp16*>([(id<MTLBuffer>)ple_conv1d_f16_buf_ contents]);
        for (size_t i = 0; i < ne; ++i) dst[i] = static_cast<__fp16>(tmp[i]);
        ple_conv1d_.buf = ple_conv1d_f16_buf_;
        ple_conv1d_.offset = 0;
        ple_conv1d_.ggml_type = static_cast<uint32_t>(GgmlType::F16);
    }

    // 131,072-entry direct-mapped raw row cache (~24 MB RAM) -> eliminates redundant SSD reads for hot bigrams/trigrams
    ple_cache_.resize(131072u);
    ple_on_ = true;
}

void FlashNextModel::gather_ple_rows(const int* tokens, int ntok, float* out_emb) {
    if (!ple_on_) return;
    uint32_t row_ids[MAX_WIN * 16];
    compute_ngram_rows(tokens, ple_prev_, ntok, ple_mult_, ple_vocab_, ple_offset_, ple_eos_id_, row_ids);

    const uint32_t mask = static_cast<uint32_t>(ple_cache_.size() - 1u);
    const int total = ntok * 16;
    struct Miss { int idx; uint32_t row; };
    Miss misses[MAX_WIN * 16];
    int n_miss = 0;
    uint8_t raw_bufs[MAX_WIN * 16][180];

    // Fast path: check direct-mapped in-RAM cache
    for (int i = 0; i < total; ++i) {
        const uint32_t r = row_ids[i];
        const uint32_t slot = (r * 2654435761u) & mask;
        if (ple_cache_[slot].key == r && ple_row_bytes_ <= sizeof(ple_cache_[slot].raw)) {
            std::memcpy(raw_bufs[i], ple_cache_[slot].raw, ple_row_bytes_);
            ple_cache_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            misses[n_miss++] = {i, r};
            ple_cache_misses_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Parallel NVMe pread for all cache misses
    if (n_miss > 0) {
        parallel_for_io(n_miss, [&](int mi) {
            const Miss m = misses[mi];
            const uint64_t off = ple_data_off_ + static_cast<uint64_t>(m.row) * static_cast<uint64_t>(ple_row_bytes_);
            if (!pread_all(ple_fd_, raw_bufs[m.idx], ple_row_bytes_, off)) {
                std::memset(raw_bufs[m.idx], 0, ple_row_bytes_);
            }
        });
        if (ple_row_bytes_ <= sizeof(ple_cache_[0].raw)) {
            for (int mi = 0; mi < n_miss; ++mi) {
                const Miss m = misses[mi];
                const uint32_t slot = (m.row * 2654435761u) & mask;
                ple_cache_[slot].key = m.row;
                std::memcpy(ple_cache_[slot].raw, raw_bufs[m.idx], ple_row_bytes_);
            }
        }
    }

    // Dequantize each 160-dim head into out_emb [ntok, 2560]
    for (int i = 0; i < total; ++i) {
        gguf_dequantize_row_to_f32(ple_type_, raw_bufs[i], out_emb + i * 160, 160);
    }
}

void FlashNextModel::commit_ple_history(int n_commit, const int* tokens) {
    if (!ple_on_ || n_commit <= 0) return;
    const int hcd = hc_ * n_embd_;
    float* hist = static_cast<float*>([(id<MTLBuffer>)buf_ple_hist_ contents]);
    const float* normw = static_cast<const float*>([(id<MTLBuffer>)buf_ple_normw_ contents]);
    for (int t = 0; t < n_commit; ++t) {
        const float* nr = normw + static_cast<size_t>(t) * static_cast<size_t>(hcd);
        for (int ch = 0; ch < hcd; ++ch) {
            float* col = hist + static_cast<size_t>(ch) * 9u;
            std::memmove(col, col + 1, 8u * sizeof(float));
            col[8] = nr[ch];
        }
        ple_prev_[0] = ple_prev_[1];
        ple_prev_[1] = tokens[t];
    }
}

// =================================================================================================
// Runtime Buffers & RoPE Table
// =================================================================================================
void FlashNextModel::alloc_runtime_buffers() {
    const size_t HCD = static_cast<size_t>(hc_ * n_embd_);
    const size_t CONV = static_cast<size_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_); // 10240
    const size_t ZV = static_cast<size_t>(ssm_v_heads_ * ssm_state_size_);                        // 6144
    const size_t QFULL = static_cast<size_t>(n_head_ * head_dim_ * 2);                            // 12288
    const size_t QOUT = static_cast<size_t>(n_head_ * head_dim_);                                 // 6144
    const size_t KV = static_cast<size_t>(n_head_kv_ * head_dim_);                                // 512

    // Persistent state
    buf_gdn_state_.resize(static_cast<size_t>(n_gdn_));
    buf_gdn_hist_[0].resize(static_cast<size_t>(n_gdn_));
    buf_gdn_hist_[1].resize(static_cast<size_t>(n_gdn_));
    for (int i = 0; i < n_gdn_; ++i) {
        buf_gdn_state_[i]   = ctx_.alloc_private(128u * static_cast<size_t>(ssm_v_heads_) * 128u * 4u);
        buf_gdn_hist_[0][i] = ctx_.alloc_private(CONV * 3u * 4u);
        buf_gdn_hist_[1][i] = ctx_.alloc_private(CONV * 3u * 4u);
    }

    const size_t max_blocks = static_cast<size_t>(max_seq_len_ / 4 + 2);
    buf_qsa_kq_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_vq_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_ksc_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_vsc_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_tail_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_dead_.resize(static_cast<size_t>(n_qsa_));
    buf_qsa_pooled_.resize(static_cast<size_t>(n_qsa_));
    for (int i = 0; i < n_qsa_; ++i) {
        buf_qsa_kq_[i]     = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * KV);
        buf_qsa_vq_[i]     = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * KV);
        buf_qsa_ksc_[i]    = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * 4u * 2u);
        buf_qsa_vsc_[i]    = ctx_.alloc_private(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(n_head_kv_) * 4u * 2u);
        buf_qsa_tail_[i]   = ctx_.alloc_private(4u * 128u * 4u);
        buf_qsa_dead_[i]   = ctx_.alloc_private(128u * 4u);
        buf_qsa_pooled_[i] = ctx_.alloc_private(max_blocks * 128u * 4u);
    }

    buf_ple_hist_ = ctx_.alloc_shared(9u * HCD * 4u);

    // Per-window scratch
    buf_R_          = ctx_.alloc_shared(MAX_WIN * HCD * 4u);
    buf_xn_         = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_lo_         = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(hc_lr_) * 4u);
    buf_inj_[0]     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(hc_) * 4u);
    buf_inj_[1]     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(hc_) * 4u);
    buf_x_attn_     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_x_ffn_      = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_bo_         = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_qkv_        = ctx_.alloc_private(MAX_WIN * CONV * 4u);
    buf_z_          = ctx_.alloc_private(MAX_WIN * ZV * 4u);
    buf_alpha_      = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
    buf_beta_       = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(ssm_v_heads_) * 4u);
    buf_gdn_y_      = ctx_.alloc_private(MAX_WIN * ZV * 4u);
    buf_qfull_      = ctx_.alloc_private(MAX_WIN * QFULL * 4u);
    buf_kcur_       = ctx_.alloc_private(MAX_WIN * KV * 4u);
    buf_vcur_       = ctx_.alloc_private(MAX_WIN * KV * 4u);
    buf_iqr_        = ctx_.alloc_private(MAX_WIN * 512u * 4u);
    buf_ikr_        = ctx_.alloc_private(MAX_WIN * 128u * 4u);
    buf_qcur_       = ctx_.alloc_private(MAX_WIN * QOUT * 4u);
    buf_qidx_       = ctx_.alloc_private(MAX_WIN * 512u * 4u);
    buf_qsa_scores_ = ctx_.alloc_private(MAX_WIN * max_blocks * 4u);
    buf_qsa_ids_    = ctx_.alloc_private(MAX_WIN * 2051u * 4u);
    buf_qsa_part_   = ctx_.alloc_private(MAX_WIN * 33u * static_cast<size_t>(n_head_) * (static_cast<size_t>(head_dim_) + 2u) * 4u);
    buf_qsa_y_      = ctx_.alloc_private(MAX_WIN * QOUT * 4u);
    buf_rt_logits_  = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_expert_) * 4u);
    buf_rt_ids_     = ctx_.alloc_shared(MAX_WIN * static_cast<size_t>(topk_) * 4u);
    buf_rt_wts_     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * 4u);
    buf_moe_plan_   = ctx_.alloc_shared(768u * 4u);
    buf_moe_h_      = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * static_cast<size_t>(n_ff_) * 4u);
    buf_moe_ye_     = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(topk_) * static_cast<size_t>(n_embd_) * 4u);
    buf_sh_gate_    = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_ff_) * 4u);
    buf_sh_up_      = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_ff_) * 4u);
    buf_sh_h_       = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_ff_) * 4u);
    buf_sh_y_       = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_sh_sg_      = ctx_.alloc_private(MAX_WIN * 4u);
    buf_ple_emb_    = ctx_.alloc_shared(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_ple_pkey_   = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_ple_pval_   = ctx_.alloc_private(MAX_WIN * static_cast<size_t>(n_embd_) * 4u);
    buf_ple_kn_     = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_ple_qn_     = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_ple_gated_  = ctx_.alloc_private(MAX_WIN * HCD * 4u);
    buf_ple_normw_  = ctx_.alloc_shared(MAX_WIN * HCD * 4u);
    buf_logits_     = ctx_.alloc_shared(MAX_WIN * static_cast<size_t>(vocab_size_) * 4u);
    buf_argmax_v_   = ctx_.alloc_private(MAX_WIN * 128u * 4u);
    buf_argmax_i_   = ctx_.alloc_private(MAX_WIN * 128u * 4u);
    buf_argmax_out_ = ctx_.alloc_shared(MAX_WIN * 4u);
}

void FlashNextModel::build_rope_table() {
    const int half_rot = rope_dim_ / 2; // 32
    std::vector<float> cs(static_cast<size_t>(max_seq_len_) * static_cast<size_t>(half_rot) * 2u);
    std::vector<double> inv_freq(static_cast<size_t>(half_rot));
    for (int p = 0; p < half_rot; ++p) {
        inv_freq[static_cast<size_t>(p)] = std::pow(rope_freq_base_, -2.0 * static_cast<double>(p) / static_cast<double>(rope_dim_));
    }
    for (int pos = 0; pos < max_seq_len_; ++pos) {
        for (int p = 0; p < half_rot; ++p) {
            const double ang = static_cast<double>(pos) * inv_freq[static_cast<size_t>(p)];
            const size_t idx = (static_cast<size_t>(pos) * static_cast<size_t>(half_rot) + static_cast<size_t>(p)) * 2u;
            cs[idx]     = static_cast<float>(std::cos(ang));
            cs[idx + 1] = static_cast<float>(std::sin(ang));
        }
    }
    buf_rope_cs_ = ctx_.alloc_shared_copy(cs.data(), cs.size() * sizeof(float));
}

void FlashNextModel::reset() {
    pos_ = 0;
    gdn_hp_ = 0;
    cur_inj_ = 0;
    ple_prev_[0] = -1;
    ple_prev_[1] = -1;
    std::memset([(id<MTLBuffer>)buf_ple_hist_ contents], 0, 9u * static_cast<size_t>(hc_ * n_embd_) * 4u);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (int i = 0; i < n_gdn_; ++i) {
            [blit fillBuffer:(id<MTLBuffer>)buf_gdn_state_[i]   range:NSMakeRange(0, [(id<MTLBuffer>)buf_gdn_state_[i] length]) value:0];
            [blit fillBuffer:(id<MTLBuffer>)buf_gdn_hist_[0][i] range:NSMakeRange(0, [(id<MTLBuffer>)buf_gdn_hist_[0][i] length]) value:0];
            [blit fillBuffer:(id<MTLBuffer>)buf_gdn_hist_[1][i] range:NSMakeRange(0, [(id<MTLBuffer>)buf_gdn_hist_[1][i] length]) value:0];
        }
        for (int i = 0; i < n_qsa_; ++i) {
            [blit fillBuffer:(id<MTLBuffer>)buf_qsa_tail_[i] range:NSMakeRange(0, [(id<MTLBuffer>)buf_qsa_tail_[i] length]) value:0];
            [blit fillBuffer:(id<MTLBuffer>)buf_qsa_dead_[i] range:NSMakeRange(0, [(id<MTLBuffer>)buf_qsa_dead_[i] length]) value:0];
        }
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "fnx_reset");
    }
}

// =================================================================================================
// Streaming Arena Expert Fault-In (12-thread concurrent NVMe pread across gate, up, down)
// =================================================================================================
void FlashNextModel::ensure_layer_experts_resident(int layer, const int* plan_host) {
    const int ng = plan_host[P_NG];
    if (ng <= 0) return;

    const LayerWeights& lw = layers_[static_cast<size_t>(layer)];
    ArenaClass& cls = arena_classes_[static_cast<size_t>(lw.arena_cls)];
    uint32_t* smap = static_cast<uint32_t*>([(id<MTLBuffer>)buf_smap_ contents]) + layer * n_expert_;
    ++arena_tick_;

    // Track active experts in this layer so we never evict one we need right now
    bool pinned[512] = {};
    std::vector<int> misses;
    misses.reserve(static_cast<size_t>(ng));
    for (int g = 0; g < ng; ++g) {
        const int ex = plan_host[P_GEXP + g];
        if (ex < 0 || ex >= n_expert_) continue;
        pinned[ex] = true;
        const int32_t si = expert_slot_[static_cast<size_t>(layer * n_expert_ + ex)];
        if (si >= 0) {
            cls.slots[static_cast<size_t>(si)].last_use = arena_tick_;
            cls.slots[static_cast<size_t>(si)].freq = std::min<uint32_t>(cls.slots[static_cast<size_t>(si)].freq + 1u, 15u);
            ++stream_hits_;
        } else {
            misses.push_back(ex);
            ++stream_misses_;
        }
    }
    if (misses.empty()) return;

    // Assign Clock-LFU victim slots for all missed experts
    struct ReadTask { uint8_t* dst; uint64_t off; size_t len; };
    std::vector<ReadTask> tasks;
    tasks.reserve(misses.size() * 3u);
    const size_t nslots = cls.slots.size();

    for (int ex : misses) {
        int victim = -1;
        for (size_t probe = 0; probe < nslots * 4u; ++probe) {
            const uint32_t idx = cls.clock_hand;
            cls.clock_hand = (idx + 1u) % static_cast<uint32_t>(nslots);
            ArenaSlot& s = cls.slots[idx];
            if (s.layer == layer && s.expert >= 0 && pinned[s.expert]) continue;
            if (s.layer < 0) { victim = static_cast<int>(idx); break; }
            if (s.freq == 0) { victim = static_cast<int>(idx); break; }
            --s.freq;
        }
        if (victim < 0) {
            for (size_t i = 0; i < nslots; ++i) {
                if (!(cls.slots[i].layer == layer && cls.slots[i].expert >= 0 && pinned[cls.slots[i].expert])) {
                    victim = static_cast<int>(i);
                    break;
                }
            }
        }
        ArenaSlot& vs = cls.slots[static_cast<size_t>(victim)];
        if (vs.layer >= 0 && vs.expert >= 0) {
            expert_slot_[static_cast<size_t>(vs.layer * n_expert_ + vs.expert)] = -1;
        }
        vs.layer = layer;
        vs.expert = ex;
        vs.last_use = arena_tick_;
        vs.freq = 1;
        expert_slot_[static_cast<size_t>(layer * n_expert_ + ex)] = victim;
        smap[ex] = vs.smap_val;

        const uint64_t e64 = static_cast<uint64_t>(ex);
        tasks.push_back({vs.ptr + lw.exp_gate_rel, lw.exp_gate_file_off + e64 * lw.exp_gu_stride, static_cast<size_t>(lw.exp_gu_stride)});
        tasks.push_back({vs.ptr + lw.exp_up_rel,   lw.exp_up_file_off   + e64 * lw.exp_gu_stride, static_cast<size_t>(lw.exp_gu_stride)});
        tasks.push_back({vs.ptr + lw.exp_down_rel, lw.exp_down_file_off + e64 * lw.exp_dn_stride, static_cast<size_t>(lw.exp_dn_stride)});
    }

    // Fire ALL gate/up/down reads concurrently across 12 NVMe threads (high queue depth -> 5-6 GB/s!)
    parallel_for_io(static_cast<int>(tasks.size()), [&](int ti) {
        const ReadTask& rt = tasks[static_cast<size_t>(ti)];
        (void)pread_all(shard0_fd_, rt.dst, rt.len, rt.off);
    });
}

// =================================================================================================
// GPU Encoding Helpers
// =================================================================================================
static uint32_t gemv_batched_rows_per_tg(uint32_t ggml_type) {
    switch (static_cast<GgmlType>(ggml_type)) {
        case GgmlType::F32:
        case GgmlType::BF16:
        case GgmlType::Q2_0:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
            return 16u; // UNIT=16 -> LPR=16, RG=2, SG=8 -> 16 rows/TG
        default:
            return 32u; // UNIT=32 -> LPR=8, RG=4, SG=8 -> 32 rows/TG
    }
}

void FlashNextModel::encode_gemv(id enc_id, const TensorRef& w, id x_buf, uint64_t x_off,
                                 id y_buf, uint64_t y_off, int ntok, bool use_nr1) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const char* suf = gemv_kernel_suffix(w.ggml_type);
    std::string fn;
    uint32_t rows_per_tg = 8u;
    NSUInteger tg_threads = 128;
    if (ntok == 1) {
        fn = std::string(use_nr1 ? "fnx_gemv1_" : "fnx_gemv_") + suf;
        rows_per_tg = use_nr1 ? 4u : 8u;
        tg_threads = 128;
    } else if (ntok <= 4) {
        fn = std::string("fnx_gemv4_") + suf;
        rows_per_tg = gemv_batched_rows_per_tg(w.ggml_type);
        tg_threads = 256;
    } else {
        fn = std::string("fnx_gemv8_") + suf;
        rows_per_tg = gemv_batched_rows_per_tg(w.ggml_type);
        tg_threads = 256;
    }
    id<MTLComputePipelineState> pso = ctx_.pipeline("flashnext", fn);

    FnxGemvArgs a{
        w.cols, w.rows, w.row_bytes,
        w.cols, w.rows, static_cast<uint32_t>(ntok),
        static_cast<uint32_t>(hc_), rms_eps_
    };
    [enc setComputePipelineState:pso];
    [enc setBuffer:(id<MTLBuffer>)w.buf offset:static_cast<NSUInteger>(w.offset) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:static_cast<NSUInteger>(y_off) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
}

void FlashNextModel::encode_gr_read(id enc_id, const TensorRef& norm, const TensorRef& down,
                                    const TensorRef& up, const TensorRef* inj_w,
                                    bool apply_prev, id out_buf, int ntok, bool has_inj) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    FnxGrArgs a{
        static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), static_cast<uint32_t>(hc_lr_),
        static_cast<uint32_t>(ntok), apply_prev ? 1u : 0u, rms_eps_, has_inj ? 1u : 0u, 0u
    };

    // 1. gr_norm (batched loads, optional residual apply)
    id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gr_norm");
    [enc setComputePipelineState:p_gn];
    [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_bo_ offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_inj_[cur_inj_] offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)norm.buf offset:static_cast<NSUInteger>(norm.offset) atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 2. gr_down (w_down + optional w_inject)
    const bool dn_q8 = (down.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
    const bool inj_q8 = (inj_w != nullptr && inj_w->ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
    const std::string dn_fn = dn_q8 ? (inj_q8 ? "fnx_gr_down_q8q8" : "fnx_gr_down_q8") : "fnx_gr_down_bf16";
    id<MTLComputePipelineState> p_dn = ctx_.pipeline_u32_constants(
        "flashnext", dn_fn, dn_fn + "#t" + std::to_string(ntok), {{0u, static_cast<uint32_t>(ntok)}});
    const TensorRef& iw = (has_inj && inj_w) ? *inj_w : down;
    const uint32_t n_rows = static_cast<uint32_t>(hc_lr_ + (has_inj ? hc_ : 0));
    [enc setComputePipelineState:p_dn];
    [enc setBuffer:(id<MTLBuffer>)down.buf offset:static_cast<NSUInteger>(down.offset) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)iw.buf offset:static_cast<NSUInteger>(iw.offset) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)buf_lo_ offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)buf_inj_[1 - cur_inj_] offset:0 atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // 3. gr_up -> flat mixed[ntok, n_embd]
    const bool up_q8 = (up.ggml_type == static_cast<uint32_t>(GgmlType::Q8_0));
    const std::string up_fn = up_q8 ? "fnx_gr_up_q8" : "fnx_gr_up_bf16";
    id<MTLComputePipelineState> p_up = ctx_.pipeline_u32_constants(
        "flashnext", up_fn, up_fn + "#t" + std::to_string(ntok), {{0u, static_cast<uint32_t>(ntok)}});
    [enc setComputePipelineState:p_up];
    [enc setBuffer:(id<MTLBuffer>)up.buf offset:static_cast<NSUInteger>(up.offset) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_lo_ offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)out_buf offset:0 atIndex:3];
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_embd_ / 16), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (has_inj) cur_inj_ = 1 - cur_inj_;
}

// =================================================================================================
// Core Forward Window (M = 1..8 tokens)
// =================================================================================================
void FlashNextModel::run_window(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                                int commit_n, StepStats* stats) {
    if (ntok < 1 || ntok > MAX_WIN) throw std::runtime_error("FlashNext: invalid window size");
    if (pos_ + ntok > max_seq_len_) throw std::runtime_error("FlashNext: sequence exceeded max_seq_len");
    const double t0 = now_ms();

    // 1. CPU embedding dequantization into shared buf_R_ [ntok, 4, 2560] + PLE n-gram table gather
    {
        const uint8_t* emb_base = static_cast<const uint8_t*>([(id<MTLBuffer>)tok_embd_.buf contents]) + tok_embd_.offset;
        float* R_ptr = static_cast<float*>([(id<MTLBuffer>)buf_R_ contents]);
        for (int t = 0; t < ntok; ++t) {
            const int tok = std::clamp(tokens[t], 0, vocab_size_ - 1);
            float* r = R_ptr + static_cast<size_t>(t * hc_ * n_embd_);
            gguf_dequantize_row_to_f32(tok_embd_.ggml_type,
                                       emb_base + static_cast<uint64_t>(tok) * tok_embd_.row_bytes,
                                       r, static_cast<size_t>(n_embd_));
            for (int c = 1; c < hc_; ++c) {
                std::memcpy(r + static_cast<size_t>(c * n_embd_), r, static_cast<size_t>(n_embd_) * sizeof(float));
            }
        }
        if (ple_on_) {
            gather_ple_rows(tokens, ntok, static_cast<float*>([(id<MTLBuffer>)buf_ple_emb_ contents]));
        }
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Optional PLE key/value projections from buf_ple_emb_
        if (ple_on_) {
            encode_gemv(enc, ple_key_,   buf_ple_emb_, 0, buf_ple_pkey_, 0, ntok);
            encode_gemv(enc, ple_value_, buf_ple_emb_, 0, buf_ple_pval_, 0, ntok);
        }

        const uint32_t gdn_commit_flag =
            (commit_n <= 0) ? 0u : ((commit_n >= ntok) ? 1u : (0x100u | static_cast<uint32_t>(commit_n)));
        const int hp = gdn_hp_;
        cur_inj_ = 0;

        for (int l = 0; l < n_layers_; ++l) {
            // PLE block runs right after layer 0 FFN (before layer 1 mixer)
            if (l == 1 && ple_on_) {
                // Apply layer 0 FFN bo_ to R_ (using blk.1.hc_attn_norm as dummy norm)
                FnxGrArgs ga{
                    static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), static_cast<uint32_t>(hc_lr_),
                    static_cast<uint32_t>(ntok), 1u, rms_eps_, 0u, 0u
                };
                id<MTLComputePipelineState> p_gn = ctx_.pipeline("flashnext", "fnx_gr_norm");
                [enc setComputePipelineState:p_gn];
                [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_bo_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_inj_[cur_inj_] offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)layers_[1].hc_attn_norm.buf offset:static_cast<NSUInteger>(layers_[1].hc_attn_norm.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_xn_ offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                FnxPleArgs pa{static_cast<uint32_t>(n_embd_), static_cast<uint32_t>(hc_), rms_eps_, 0u};
                id<MTLComputePipelineState> p_pgn = ctx_.pipeline("flashnext", "fnx_ple_gnorm");
                id<MTLComputePipelineState> p_pgt = ctx_.pipeline("flashnext", "fnx_ple_gate_norm");
                id<MTLComputePipelineState> p_pcv = ctx_.pipeline("flashnext", "fnx_ple_conv_add");

                [enc setComputePipelineState:p_pgn];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_pkey_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_key_.buf offset:static_cast<NSUInteger>(ple_norm_key_.offset) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_kn_ offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_query_.buf offset:static_cast<NSUInteger>(ple_norm_query_.offset) atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_qn_ offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_pgt];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_kn_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_qn_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_pval_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)ple_norm_conv_.buf offset:static_cast<NSUInteger>(ple_norm_conv_.offset) atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_gated_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_normw_ offset:0 atIndex:5];
                [enc setBytes:&pa length:sizeof(pa) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_pcv];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_hist_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_normw_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)ple_conv1d_.buf offset:static_cast<NSUInteger>(ple_conv1d_.offset) atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_ple_gated_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_R_ offset:0 atIndex:4];
                [enc setBytes:&pa length:sizeof(pa) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((hc_ * n_embd_) / 256), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            const LayerWeights& lw = layers_[static_cast<size_t>(l)];

            // ---- A. Mixer (GDN or QSA) ----
            const bool apply_attn_prev = (l > 0) && !(l == 1 && ple_on_);
            encode_gr_read(enc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, &lw.hc_attn_inject,
                           apply_attn_prev, buf_x_attn_, ntok, true);

            if (!lw.is_qsa) {
                const int gi = lw.sub_idx;
                encode_gemv(enc, lw.attn_qkv,  buf_x_attn_, 0, buf_qkv_,   0, ntok);
                encode_gemv(enc, lw.attn_gate, buf_x_attn_, 0, buf_z_,     0, ntok);
                encode_gemv(enc, lw.ssm_alpha, buf_x_attn_, 0, buf_alpha_, 0, ntok, true);
                encode_gemv(enc, lw.ssm_beta,  buf_x_attn_, 0, buf_beta_,  0, ntok, true);

                FnxGdnArgs ga{
                    static_cast<uint32_t>(ssm_k_heads_), static_cast<uint32_t>(ssm_v_heads_),
                    static_cast<uint32_t>((2 * ssm_k_heads_ + ssm_v_heads_) * ssm_state_size_),
                    gdn_commit_flag, rms_eps_, 0u
                };
                id<MTLComputePipelineState> p_gdn = ctx_.pipeline_u32_constants(
                    "flashnext", "fnx_gdn_step", "gdn#t" + std::to_string(ntok), {{0u, static_cast<uint32_t>(ntok)}});
                [enc setComputePipelineState:p_gdn];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_state_[gi] offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[hp][gi] offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_qkv_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_alpha_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_beta_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_z_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_conv1d.buf offset:static_cast<NSUInteger>(lw.ssm_conv1d.offset) atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_dt_bias.buf offset:static_cast<NSUInteger>(lw.ssm_dt_bias.offset) atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_a.buf offset:static_cast<NSUInteger>(lw.ssm_a.offset) atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)lw.ssm_norm.buf offset:static_cast<NSUInteger>(lw.ssm_norm.offset) atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_y_ offset:0 atIndex:10];
                [enc setBytes:&ga length:sizeof(ga) atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_gdn_hist_[1 - hp][gi] offset:0 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ssm_v_heads_), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                encode_gemv(enc, lw.ssm_out, buf_gdn_y_, 0, buf_bo_, 0, ntok);
            } else {
                const int qi = lw.sub_idx;
                encode_gemv(enc, lw.attn_q,     buf_x_attn_, 0, buf_qfull_, 0, ntok);
                encode_gemv(enc, lw.attn_k,     buf_x_attn_, 0, buf_kcur_,  0, ntok);
                encode_gemv(enc, lw.attn_v,     buf_x_attn_, 0, buf_vcur_,  0, ntok);
                encode_gemv(enc, lw.idx_q_proj, buf_x_attn_, 0, buf_iqr_,   0, ntok);
                encode_gemv(enc, lw.idx_k_proj, buf_x_attn_, 0, buf_ikr_,   0, ntok, true);

                FnxQsaArgs qa{static_cast<uint32_t>(pos_), static_cast<uint32_t>(max_seq_len_), static_cast<uint32_t>(ntok), rms_eps_};
                id<MTLComputePipelineState> p_qp = ctx_.pipeline("flashnext", "fnx_qsa_prep");
                [enc setComputePipelineState:p_qp];
                [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_kcur_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_vcur_ offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_iqr_ offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_ikr_ offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_q_norm.buf offset:static_cast<NSUInteger>(lw.attn_q_norm.offset) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)lw.attn_k_norm.buf offset:static_cast<NSUInteger>(lw.attn_k_norm.offset) atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)lw.idx_q_norm.buf offset:static_cast<NSUInteger>(lw.idx_q_norm.offset) atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)lw.idx_k_norm.buf offset:static_cast<NSUInteger>(lw.idx_k_norm.offset) atIndex:8];
                [enc setBuffer:(id<MTLBuffer>)buf_rope_cs_ offset:0 atIndex:9];
                [enc setBuffer:(id<MTLBuffer>)buf_qcur_ offset:0 atIndex:10];
                [enc setBuffer:(id<MTLBuffer>)buf_qidx_ offset:0 atIndex:11];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:12];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:13];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:14];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:15];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_tail_[qi] offset:0 atIndex:16];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_dead_[qi] offset:0 atIndex:17];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_pooled_[qi] offset:0 atIndex:18];
                [enc setBytes:&qa length:sizeof(qa) atIndex:19];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_ + 2 * n_head_kv_ + 4 + 1), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (pos_ + ntok > 2051) {
                    id<MTLComputePipelineState> p_sc = ctx_.pipeline("flashnext", "fnx_qsa_score");
                    [enc setComputePipelineState:p_sc];
                    [enc setBuffer:(id<MTLBuffer>)buf_qidx_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_pooled_[qi] offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_dead_[qi] offset:0 atIndex:2];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_scores_ offset:0 atIndex:3];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:4];
                    const uint32_t n_blk_tg = static_cast<uint32_t>(((pos_ + ntok) / 4 + 1 + 7) / 8);
                    [enc dispatchThreadgroups:MTLSizeMake(n_blk_tg, static_cast<NSUInteger>(ntok), 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    id<MTLComputePipelineState> p_tk = ctx_.pipeline("flashnext", "fnx_qsa_topk");
                    [enc setComputePipelineState:p_tk];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_scores_ offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_qsa_ids_ offset:0 atIndex:1];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ntok), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                }

                id<MTLComputePipelineState> p_at = ctx_.pipeline("flashnext", "fnx_qsa_attn");
                [enc setComputePipelineState:p_at];
                [enc setBuffer:(id<MTLBuffer>)buf_qcur_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_kq_[qi] offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_vq_[qi] offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_ksc_[qi] offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_vsc_[qi] offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_ids_ offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_part_ offset:0 atIndex:6];
                [enc setBytes:&qa length:sizeof(qa) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(33, static_cast<NSUInteger>(n_head_kv_), static_cast<NSUInteger>(ntok))
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                id<MTLComputePipelineState> p_mg = ctx_.pipeline("flashnext", "fnx_qsa_merge");
                [enc setComputePipelineState:p_mg];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_part_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_qfull_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_qsa_y_ offset:0 atIndex:2];
                [enc setBytes:&qa length:sizeof(qa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head_), static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_gemv(enc, lw.attn_output, buf_qsa_y_, 0, buf_bo_, 0, ntok);
            }

            // ---- B. MoE FFN (Router + Shared Expert + Top-10 Routed Experts) ----
            encode_gr_read(enc, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, &lw.hc_ffn_inject,
                           true, buf_x_ffn_, ntok, true);

            // Router GEMV + shared expert projections
            encode_gemv(enc, lw.router_w,       buf_x_ffn_, 0, buf_rt_logits_, 0, ntok);
            encode_gemv(enc, lw.shexp_gate,     buf_x_ffn_, 0, buf_sh_gate_,   0, ntok);
            encode_gemv(enc, lw.shexp_up,       buf_x_ffn_, 0, buf_sh_up_,     0, ntok);
            encode_gemv(enc, lw.shexp_gate_inp, buf_x_ffn_, 0, buf_sh_sg_,     0, ntok, true);

            FnxMoeArgs ma{};
            ma.gate_off  = lw.exp_gate_rel;
            ma.up_off    = lw.exp_up_rel;
            ma.down_off  = lw.exp_down_rel;
            ma.gu_stride = lw.exp_gu_stride;
            ma.d_stride  = lw.exp_dn_stride;
            ma.gu_row    = lw.exp_gu_row_bytes;
            ma.d_row     = lw.exp_dn_row_bytes;
            ma.n_embd    = static_cast<uint32_t>(n_embd_);
            ma.n_ff      = static_cast<uint32_t>(n_ff_);
            ma.n_tok     = static_cast<uint32_t>(ntok);
            ma.topk      = static_cast<uint32_t>(topk_);
            ma.n_expert  = static_cast<uint32_t>(n_expert_);
            ma.gx_gu     = static_cast<uint32_t>((n_ff_ + 15) / 16);
            const uint32_t dn_rpt = moe_down_rows_per_tg(lw.exp_dn_type);
            ma.gx_dn     = static_cast<uint32_t>((n_embd_ + static_cast<int>(dn_rpt) - 1) / static_cast<int>(dn_rpt));
            ma.hc        = static_cast<uint32_t>(hc_);
            ma.eps       = rms_eps_;

            id<MTLComputePipelineState> p_rt = ctx_.pipeline("flashnext", "fnx_moe_route");
            [enc setComputePipelineState:p_rt];
            [enc setBuffer:(id<MTLBuffer>)buf_rt_logits_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_rt_ids_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_rt_wts_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            // Shared expert SwiGLU + down
            {
                const uint32_t nff_u = static_cast<uint32_t>(n_ff_);
                id<MTLComputePipelineState> p_sw = ctx_.pipeline("flashnext", "fnx_swiglu");
                [enc setComputePipelineState:p_sw];
                [enc setBuffer:(id<MTLBuffer>)buf_sh_gate_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_sh_up_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_sh_h_ offset:0 atIndex:2];
                [enc setBytes:&nff_u length:sizeof(nff_u) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((nff_u + 63u) / 64u, static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                encode_gemv(enc, lw.shexp_down, buf_sh_h_, 0, buf_sh_y_, 0, ntok);
            }

            // Streaming mode: sync here to fault in any missed experts in parallel across 12 NVMe threads
            if (streaming_) {
                [enc endEncoding];
                ctx_.commit_and_wait(cb, "fnx_stream_route");
                ensure_layer_experts_resident(l, static_cast<const int*>([(id<MTLBuffer>)buf_moe_plan_ contents]));
                cb = ctx_.new_command_buffer();
                enc = [cb computeCommandEncoder];
            }

            // Routed experts gate+up+SwiGLU & down (indirect, 256 threads/TG, dedicated M=1 vs TG-staged M>1)
            const std::string gu_fn = std::string(ntok == 1 ? "fnx_moe_gu1_" : "fnx_moe_gu_") + gemv_kernel_suffix(lw.exp_gu_type);
            const std::string dn_fn = std::string(ntok == 1 ? "fnx_moe_down1_" : "fnx_moe_down_") + gemv_kernel_suffix(lw.exp_dn_type);
            const std::string moe_tag = streaming_ ? "#a1" : "#a0";
            id<MTLComputePipelineState> p_gu = ctx_.pipeline_u32_constants(
                "flashnext", gu_fn, gu_fn + moe_tag, {}, {{1u, streaming_}});
            id<MTLComputePipelineState> p_dn = ctx_.pipeline_u32_constants(
                "flashnext", dn_fn, dn_fn + moe_tag, {}, {{1u, streaming_}});

            id<MTLBuffer> w0_buf = streaming_ ? (id<MTLBuffer>)arena_chunks_[0] : (id<MTLBuffer>)lw.exp_chunk_buf;
            const NSUInteger w0_off = streaming_ ? 0 : static_cast<NSUInteger>(lw.exp_chunk_base_off);
            auto bind_arena_extras = [&]() {
                if (!streaming_) return;
                [enc setBuffer:(id<MTLBuffer>)buf_smap_ offset:static_cast<NSUInteger>(l * n_expert_ * 4) atIndex:5];
                for (size_t ci = 1; ci <= 3; ++ci) {
                    id<MTLBuffer> cb_extra = (ci < arena_chunks_.size()) ? (id<MTLBuffer>)arena_chunks_[ci] : (id<MTLBuffer>)arena_chunks_[0];
                    [enc setBuffer:cb_extra offset:0 atIndex:(5 + ci)];
                }
            };

            [enc setComputePipelineState:p_gu];
            [enc setBuffer:w0_buf offset:w0_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_x_ffn_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            bind_arena_extras();
            [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_
                                   indirectBufferOffset:(P_IGU * 4)
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_dn];
            [enc setBuffer:w0_buf offset:w0_off atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_h_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            bind_arena_extras();
            [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buf_moe_plan_
                                   indirectBufferOffset:(P_IDN * 4)
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            id<MTLComputePipelineState> p_cb = ctx_.pipeline("flashnext", "fnx_moe_combine");
            [enc setComputePipelineState:p_cb];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_ye_ offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)buf_moe_plan_ offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)buf_sh_y_ offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)buf_sh_sg_ offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)buf_bo_ offset:0 atIndex:4];
            [enc setBytes:&ma length:sizeof(ma) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((ntok * n_embd_ + 255) / 256), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // ---- C. Final Output mHC Mix + LM Head + Optional GPU Argmax ----
        if (need_logits || need_argmax) {
            encode_gr_read(enc, out_hc_norm_, out_hc_down_, out_hc_up_, nullptr, true, buf_x_attn_, ntok, false);
            encode_gemv(enc, lm_head_, buf_x_attn_, 0, buf_logits_, 0, ntok);

            if (need_argmax) {
                FnxArgmaxArgs aa{static_cast<uint32_t>(vocab_size_), 128u};
                id<MTLComputePipelineState> p_ap = ctx_.pipeline("flashnext", "fnx_argmax_part");
                id<MTLComputePipelineState> p_af = ctx_.pipeline("flashnext", "fnx_argmax_final");
                [enc setComputePipelineState:p_ap];
                [enc setBuffer:(id<MTLBuffer>)buf_logits_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:2];
                [enc setBytes:&aa length:sizeof(aa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(128, static_cast<NSUInteger>(ntok), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_af];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_v_ offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_i_ offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_argmax_out_ offset:0 atIndex:2];
                [enc setBytes:&aa length:sizeof(aa) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(ntok), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        ctx_.commit_and_wait(cb, "fnx_window");
    }

    // Commit GDN parity, PLE history, and sequence position
    if (commit_n > 0) {
        gdn_hp_ = 1 - gdn_hp_;
        commit_ple_history(commit_n, tokens);
        pos_ += commit_n;
    }

    if (stats) {
        stats->gpu_ms += now_ms() - t0;
        stats->tokens_processed += ntok;
    }
}

// =================================================================================================
// Public Model Interface
// =================================================================================================
const float* FlashNextModel::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    prefill_cancelled_ = false;
    if (n_tokens <= 0) return static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);

    int off = 0;
    int last_chunk = 1;
    while (off < n_tokens) {
        if (cancel_check_ && cancel_check_()) {
            prefill_cancelled_ = true;
            break;
        }
        const int chunk = std::min(MAX_WIN, n_tokens - off);
        const bool is_last = (off + chunk >= n_tokens);
        run_window(tokens + off, chunk, is_last, is_last && (out_argmax != nullptr), chunk, stats);
        last_chunk = chunk;
        off += chunk;
    }

    if (out_argmax && !prefill_cancelled_) {
        const int32_t* ao = static_cast<const int32_t*>([(id<MTLBuffer>)buf_argmax_out_ contents]);
        *out_argmax = static_cast<int>(ao[last_chunk - 1]);
    }
    const float* logits_base = static_cast<const float*>([(id<MTLBuffer>)buf_logits_ contents]);
    return logits_base + static_cast<size_t>(last_chunk - 1) * static_cast<size_t>(vocab_size_);
}

int FlashNextModel::forward_greedy(int token, StepStats* stats) {
    int next_tok = 0;
    (void)forward(&token, 1, &next_tok, stats);
    return next_tok;
}

void FlashNextModel::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    out_tokens.push_back(forward_greedy(anchor_token, stats));
}

void FlashNextModel::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    const float* logits = forward(&anchor_token, 1, nullptr, stats);
    out_tokens.push_back(sampler.sample(logits, vocab_size_));
}

} // namespace mi
