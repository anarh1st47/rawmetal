#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ssd_moe_arena.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mach/mach.h>
#include <stdexcept>
#include <sys/sysctl.h>
#include <unistd.h>

namespace mi {

namespace {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}

void pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t rem = nbytes;
    uint64_t off = offset;
    while (rem > 0) {
        ssize_t r = ::pread(fd, p, rem, static_cast<off_t>(off));
        if (r <= 0) {
            throw std::runtime_error("SsdMoeArena: pread failed at offset " + std::to_string(off));
        }
        p += static_cast<size_t>(r);
        off += static_cast<uint64_t>(r);
        rem -= static_cast<size_t>(r);
    }
}

uint64_t query_safe_free_ram_bytes(MetalContext& ctx) {
    uint64_t phys = 0;
    size_t sz = sizeof(phys);
    if (::sysctlbyname("hw.memsize", &phys, &sz, nullptr, 0) != 0 || phys == 0) {
        phys = ctx.recommended_max_working_set_size();
    }
    const uint64_t ws = ctx.recommended_max_working_set_size();
    uint64_t base_budget = (ws > 0) ? std::min<uint64_t>(ws, static_cast<uint64_t>(phys * 0.78))
                                    : static_cast<uint64_t>(phys * 0.72);
    // Account for currently wired + anonymous + compressor RAM (immune to file-cache overestimation)
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &cnt) == KERN_SUCCESS) {
        const uint64_t ps = static_cast<uint64_t>(vm_page_size);
        // Subtract reclaimable purgeable pages from internal_page_count (matches macOS Activity Monitor
        // App Memory; prevents transient post-swap Metal driver purgeable buffers from falsely tripping SSD streaming).
        const uint64_t anon = (vm.internal_page_count > vm.purgeable_count)
                                  ? static_cast<uint64_t>(vm.internal_page_count - vm.purgeable_count)
                                  : 0ull;
        const uint64_t used = (static_cast<uint64_t>(vm.wire_count) +
                               anon +
                               static_cast<uint64_t>(vm.compressor_page_count)) * ps;
        const uint64_t avail = (phys > used + (4ull << 30)) ? (phys - used - (4ull << 30)) : (2ull << 30);
        base_budget = std::min(base_budget, avail);
    }
    return base_budget;
}

} // namespace

SsdMoeArena::SsdMoeArena(MetalContext& ctx) : ctx_(ctx) {}

SsdMoeArena::~SsdMoeArena() {
    for (auto& kv : shard_fds_) {
        if (kv.second >= 0) ::close(kv.second);
    }
    shard_fds_.clear();
}

int SsdMoeArena::open_shard(const std::string& path) {
    auto it = shard_fds_.find(path);
    if (it != shard_fds_.end()) return it->second;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("SsdMoeArena: failed to open shard: " + path);
    }
    ::fcntl(fd, F_NOCACHE, 1);
    ::fcntl(fd, F_RDAHEAD, 0);
    shard_fds_.emplace(path, fd);
    return fd;
}

double SsdMoeArena::parse_env_budget_gb() {
    const char* env = std::getenv("RAWMETAL_EXPERT_CACHE_GB");
    if (!env || !*env) return -1.0; // auto
    std::string s(env);
    if (s == "auto" || s == "AUTO") return -1.0;
    if (s == "0" || s == "off" || s == "none") return 0.0;
    double v = std::atof(env);
    return (v > 0.0) ? v : 0.0;
}

bool SsdMoeArena::should_enable_streaming(MetalContext& ctx,
                                          uint64_t total_expert_bytes,
                                          uint64_t resident_bytes,
                                          uint64_t& out_budget_bytes) {
    out_budget_bytes = 0;
    if (total_expert_bytes == 0) return false;
    const double env_gb = parse_env_budget_gb();
    if (env_gb == 0.0) return false; // explicitly disabled
    if (env_gb > 0.0) {
        out_budget_bytes = static_cast<uint64_t>(env_gb * 1024.0 * 1024.0 * 1024.0);
        return true; // explicit SSD streaming requested (also great for deterministic testing!)
    }
    // Auto mode: engage only when resident + experts exceed safe physical RAM budget
    const uint64_t safe_ram = query_safe_free_ram_bytes(ctx);
    const uint64_t head_room = 2ull << 30;
    if (resident_bytes + total_expert_bytes + head_room <= safe_ram) {
        return false; // fits comfortably in unified RAM -> keep zero-copy mmap!
    }
    out_budget_bytes = (safe_ram > resident_bytes + head_room)
                           ? (safe_ram - resident_bytes - head_room)
                           : (2ull << 30);
    return true;
}

void SsdMoeArena::init(std::vector<SsdLayerSpec> layers,
                       uint64_t budget_bytes,
                       uint64_t resident_bytes,
                       uint32_t max_active_experts) {
    layers_ = std::move(layers);
    layouts_.resize(layers_.size());
    max_slot_bytes_ = 0;
    total_disk_bytes_ = 0;
    max_active_ = std::max(8u, max_active_experts);

    for (size_t l = 0; l < layers_.size(); ++l) {
        const auto& sp = layers_[l];
        if (!sp.gate.valid() || !sp.down.valid()) continue;
        SlotLayout lay{};
        uint64_t cur = 0;
        auto push = [&](uint64_t bytes) -> uint64_t {
            cur = align_up_u64(cur, 64ull);
            uint64_t off = cur;
            cur += bytes;
            return off;
        };
        lay.gate_w_off = push(sp.gate.exp_stride);
        if (sp.gate.is_mlx()) {
            lay.gate_s_off = push(sp.gate.sb_exp_stride);
            lay.gate_b_off = push(sp.gate.sb_exp_stride);
        }
        if (sp.separate_up && sp.up.valid()) {
            lay.up_w_off = push(sp.up.exp_stride);
            if (sp.up.is_mlx()) {
                lay.up_s_off = push(sp.up.sb_exp_stride);
                lay.up_b_off = push(sp.up.sb_exp_stride);
            }
        }
        lay.dn_w_off = push(sp.down.exp_stride);
        if (sp.down.is_mlx()) {
            lay.dn_s_off = push(sp.down.sb_exp_stride);
            lay.dn_b_off = push(sp.down.sb_exp_stride);
        }
        lay.slot_bytes = align_up_u64(cur, 64ull);
        layouts_[l] = lay;
        max_slot_bytes_ = std::max(max_slot_bytes_, lay.slot_bytes);
        total_disk_bytes_ += static_cast<uint64_t>(sp.n_experts) * lay.slot_bytes;
    }

    if (max_slot_bytes_ == 0) {
        active_ = false;
        return;
    }

    if (budget_bytes == 0) {
        const uint64_t safe_ram = query_safe_free_ram_bytes(ctx_);
        const uint64_t head = 2ull << 30;
        budget_bytes = (safe_ram > resident_bytes + head) ? (safe_ram - resident_bytes - head) : (256ull << 20);
    }
    // Clamp to [16 slots, total experts across all layers]
    uint64_t total_exp_slots = 0;
    for (const auto& sp : layers_) {
        if (sp.gate.valid()) total_exp_slots += sp.n_experts;
    }
    uint64_t slots = std::max<uint64_t>(16ull, budget_bytes / max_slot_bytes_);
    slots = std::min<uint64_t>(slots, std::max<uint64_t>(16ull, total_exp_slots));
    n_slots_ = static_cast<uint32_t>(slots);
    cache_bytes_ = static_cast<uint64_t>(n_slots_) * max_slot_bytes_;
    cache_ram_.resize(static_cast<size_t>(cache_bytes_));
    free_slots_.clear();
    free_slots_.reserve(n_slots_);
    for (uint32_t i = n_slots_; i > 0u; --i) free_slots_.push_back(i - 1u);
    lru_.clear();
    map_.clear();
    map_.reserve(static_cast<size_t>(n_slots_) * 2u);
    hits_ = 0;
    misses_ = 0;
    active_ = true;

    std::fprintf(stderr,
                 "[ssd-moe] Arena ready: %.2f GiB LRU cache (%u slots x %.1f KiB) streaming %.2f GiB experts via F_NOCACHE NVMe\n",
                 static_cast<double>(cache_bytes_) / (1024.0 * 1024.0 * 1024.0),
                 n_slots_,
                 static_cast<double>(max_slot_bytes_) / 1024.0,
                 static_cast<double>(total_disk_bytes_) / (1024.0 * 1024.0 * 1024.0));
}

void SsdMoeArena::read_expert_into(uint32_t layer, uint32_t eid, uint8_t* dst) {
    const auto& sp = layers_[layer];
    const auto& lay = layouts_[layer];
    auto rd_slice = [&](const SsdTensorSlice& sl, uint64_t w_off, uint64_t s_off, uint64_t b_off) {
        pread_exact(sl.fd, dst + w_off, static_cast<size_t>(sl.exp_stride),
                    sl.base_offset + static_cast<uint64_t>(eid) * sl.exp_stride);
        if (sl.is_mlx()) {
            pread_exact(sl.scales_fd, dst + s_off, static_cast<size_t>(sl.sb_exp_stride),
                        sl.scales_base + static_cast<uint64_t>(eid) * sl.sb_exp_stride);
            pread_exact(sl.biases_fd, dst + b_off, static_cast<size_t>(sl.sb_exp_stride),
                        sl.biases_base + static_cast<uint64_t>(eid) * sl.sb_exp_stride);
        }
    };
    rd_slice(sp.gate, lay.gate_w_off, lay.gate_s_off, lay.gate_b_off);
    if (sp.separate_up && sp.up.valid()) {
        rd_slice(sp.up, lay.up_w_off, lay.up_s_off, lay.up_b_off);
    }
    rd_slice(sp.down, lay.dn_w_off, lay.dn_s_off, lay.dn_b_off);
}

uint32_t SsdMoeArena::ensure_cached(uint32_t layer, uint32_t eid) {
    const uint64_t key = (static_cast<uint64_t>(layer) << 32) | static_cast<uint64_t>(eid);
    auto it = map_.find(key);
    if (it != map_.end()) {
        ++hits_;
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->slot;
    }
    ++misses_;
    uint32_t slot = 0;
    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
    } else {
        const CacheEntry victim = lru_.back();
        slot = victim.slot;
        map_.erase(victim.key);
        lru_.pop_back();
    }
    uint8_t* dst = cache_ram_.data() + static_cast<size_t>(slot) * static_cast<size_t>(max_slot_bytes_);
    read_expert_into(layer, eid, dst);
    lru_.push_front(CacheEntry{key, slot});
    map_.emplace(key, lru_.begin());
    return slot;
}

void SsdMoeArena::ensure_stage_capacity(uint32_t layer, uint32_t n_unique) {
    const uint64_t need = align_up_u64(static_cast<uint64_t>(std::max(n_unique, max_active_)) *
                                           layouts_[layer].slot_bytes + 4096ull,
                                       65536ull);
    if (need > stage_bytes_) {
        stage_buf_ = ctx_.alloc_shared_uninit(static_cast<size_t>(need));
        stage_bytes_ = need;
    }
}

SsdActiveWeights SsdMoeArena::gather_layer(uint32_t layer,
                                           const int32_t* raw_rids,
                                           uint32_t n_slots_in,
                                           int32_t* out_local_rids) {
    const auto& sp = layers_[layer];
    const auto& lay = layouts_[layer];

    // 1. Deduplicate routed expert IDs for this layer batch while preserving deterministic order
    std::vector<uint32_t> unique_eids;
    unique_eids.reserve(std::min<uint32_t>(n_slots_in, sp.n_experts));
    std::unordered_map<uint32_t, uint32_t> eid_to_local;
    eid_to_local.reserve(std::min<uint32_t>(n_slots_in * 2u, sp.n_experts * 2u));

    for (uint32_t i = 0; i < n_slots_in; ++i) {
        const uint32_t e = static_cast<uint32_t>(std::max(0, raw_rids[i]));
        auto it = eid_to_local.find(e);
        if (it == eid_to_local.end()) {
            const uint32_t loc = static_cast<uint32_t>(unique_eids.size());
            unique_eids.push_back(e);
            eid_to_local.emplace(e, loc);
            out_local_rids[i] = static_cast<int32_t>(loc);
        } else {
            out_local_rids[i] = static_cast<int32_t>(it->second);
        }
    }

    const uint32_t nu = static_cast<uint32_t>(unique_eids.size());
    ensure_stage_capacity(layer, nu);
    uint8_t* stage = static_cast<uint8_t*>([(id<MTLBuffer>)stage_buf_ contents]);

    // 2. Compute contiguous per-tensor offsets inside stage_buf_ for [0..nu-1]
    uint64_t cur = 0;
    auto alloc_sub = [&](uint64_t stride) -> uint64_t {
        cur = align_up_u64(cur, 64ull);
        uint64_t off = cur;
        cur += static_cast<uint64_t>(nu) * stride;
        return off;
    };
    const uint64_t gw_off = alloc_sub(sp.gate.exp_stride);
    const uint64_t gs_off = sp.gate.is_mlx() ? alloc_sub(sp.gate.sb_exp_stride) : 0ull;
    const uint64_t gb_off = sp.gate.is_mlx() ? alloc_sub(sp.gate.sb_exp_stride) : 0ull;
    const uint64_t uw_off = (sp.separate_up && sp.up.valid()) ? alloc_sub(sp.up.exp_stride) : 0ull;
    const uint64_t us_off = (sp.separate_up && sp.up.valid() && sp.up.is_mlx()) ? alloc_sub(sp.up.sb_exp_stride) : 0ull;
    const uint64_t ub_off = (sp.separate_up && sp.up.valid() && sp.up.is_mlx()) ? alloc_sub(sp.up.sb_exp_stride) : 0ull;
    const uint64_t dw_off = alloc_sub(sp.down.exp_stride);
    const uint64_t ds_off = sp.down.is_mlx() ? alloc_sub(sp.down.sb_exp_stride) : 0ull;
    const uint64_t db_off = sp.down.is_mlx() ? alloc_sub(sp.down.sb_exp_stride) : 0ull;

    // 3. Ensure each unique expert is in the wired LRU cache and copy into contiguous stage_buf_
    for (uint32_t loc = 0; loc < nu; ++loc) {
        const uint32_t slot = ensure_cached(layer, unique_eids[loc]);
        const uint8_t* src = cache_ram_.data() + static_cast<size_t>(slot) * static_cast<size_t>(max_slot_bytes_);
        std::memcpy(stage + gw_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.gate.exp_stride),
                    src + lay.gate_w_off, static_cast<size_t>(sp.gate.exp_stride));
        if (sp.gate.is_mlx()) {
            std::memcpy(stage + gs_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.gate.sb_exp_stride),
                        src + lay.gate_s_off, static_cast<size_t>(sp.gate.sb_exp_stride));
            std::memcpy(stage + gb_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.gate.sb_exp_stride),
                        src + lay.gate_b_off, static_cast<size_t>(sp.gate.sb_exp_stride));
        }
        if (sp.separate_up && sp.up.valid()) {
            std::memcpy(stage + uw_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.up.exp_stride),
                        src + lay.up_w_off, static_cast<size_t>(sp.up.exp_stride));
            if (sp.up.is_mlx()) {
                std::memcpy(stage + us_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.up.sb_exp_stride),
                            src + lay.up_s_off, static_cast<size_t>(sp.up.sb_exp_stride));
                std::memcpy(stage + ub_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.up.sb_exp_stride),
                            src + lay.up_b_off, static_cast<size_t>(sp.up.sb_exp_stride));
            }
        }
        std::memcpy(stage + dw_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.down.exp_stride),
                    src + lay.dn_w_off, static_cast<size_t>(sp.down.exp_stride));
        if (sp.down.is_mlx()) {
            std::memcpy(stage + ds_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.down.sb_exp_stride),
                        src + lay.dn_s_off, static_cast<size_t>(sp.down.sb_exp_stride));
            std::memcpy(stage + db_off + static_cast<size_t>(loc) * static_cast<size_t>(sp.down.sb_exp_stride),
                        src + lay.dn_b_off, static_cast<size_t>(sp.down.sb_exp_stride));
        }
    }

    auto mk_lw = [&](const SsdTensorSlice& sl, uint64_t wo, uint64_t so, uint64_t bo) -> LinearWeight {
        LinearWeight w{};
        w.buf           = stage_buf_;
        w.offset        = wo;
        w.rows          = sl.rows;
        w.cols          = sl.cols;
        w.row_bytes     = sl.row_bytes;
        w.type          = sl.type;
        w.n_experts     = nu;
        w.exp_stride    = sl.exp_stride;
        w.mlx_bits      = sl.mlx_bits;
        w.mlx_group     = sl.mlx_group;
        w.mlx_sb_f16    = sl.mlx_sb_f16;
        if (sl.is_mlx()) {
            w.scales_buf    = stage_buf_;
            w.scales_off    = so;
            w.biases_buf    = stage_buf_;
            w.biases_off    = bo;
            w.sb_row_bytes  = sl.sb_row_bytes;
            w.sb_exp_stride = sl.sb_exp_stride;
        }
        return w;
    };

    SsdActiveWeights out{};
    out.n_unique = nu;
    out.gate = mk_lw(sp.gate, gw_off, gs_off, gb_off);
    if (sp.separate_up && sp.up.valid()) {
        out.up = mk_lw(sp.up, uw_off, us_off, ub_off);
    }
    out.down = mk_lw(sp.down, dw_off, ds_off, db_off);
    return out;
}

void SsdMoeArena::prewarm(uint32_t max_per_layer) {
    if (!active_ || max_per_layer == 0) return;
    for (uint32_t l = 0; l < static_cast<uint32_t>(layers_.size()); ++l) {
        if (!layers_[l].gate.valid()) continue;
        const uint32_t lim = std::min(max_per_layer, layers_[l].n_experts);
        for (uint32_t e = 0; e < lim; ++e) {
            if (free_slots_.empty()) return;
            (void)ensure_cached(l, e);
        }
    }
}

} // namespace mi
