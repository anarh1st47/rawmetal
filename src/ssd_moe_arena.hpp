#pragma once

// src/ssd_moe_arena.hpp - Format-Agnostic Wired NVMe LRU MoE Expert Streaming Arena
// Supports ANY fixed-byte-per-expert format across GGUF (all 18 GGML types),
// MLX Affine (2/3/4/5/6/8-bit, mixed per-tensor bit-widths, BF16/F16 scales & biases),
// and unquantized HF safetensors (BF16/F16/F32).
//
// Design:
//   - Keeps a bounded physical RAM LRU cache of expert slabs (auto-sized safely below
//     macOS VM compressor cliffs, or explicitly via --expert-cache-gb / RAWMETAL_EXPERT_CACHE_GB).
//   - Streams cold experts directly from raw GGUF/safetensors shard files via F_NOCACHE pread().
//   - Packs the active experts for a layer dispatch into a tiny contiguous GPU staging slab
//     (local expert IDs 0..n_unique-1), allowing LinearOps::encode_moe_gu / encode_moe_dn
//     to run 100% UNCHANGED at full Metal 4 NAX/MPP or Metal 3.2 speed with bit-exact parity!

#include "linear_ops.hpp"
#include "metal_ctx.hpp"

#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

struct SsdTensorSlice {
    int fd = -1;                 // open F_NOCACHE file descriptor (owned by arena)
    uint64_t base_offset = 0;    // file byte offset of expert 0
    uint64_t exp_stride = 0;     // bytes per expert
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t row_bytes = 0;
    uint32_t type = 0;           // GgmlType (or linear_mlx_type_from_bits)
    uint32_t mlx_bits = 0;       // 0 = GGML/float, or 2/3/4/5/6/8 = MLX Affine
    uint32_t mlx_group = 64;
    uint32_t mlx_sb_f16 = 0;
    // Optional MLX scales & biases slices (same fd or different shard fd)
    int scales_fd = -1;
    uint64_t scales_base = 0;
    uint64_t sb_exp_stride = 0;
    uint32_t sb_row_bytes = 0;
    int biases_fd = -1;
    uint64_t biases_base = 0;

    bool valid() const { return fd >= 0 && exp_stride > 0 && rows > 0 && cols > 0; }
    bool is_mlx() const { return mlx_bits != 0u; }
    uint64_t total_expert_bytes() const {
        return exp_stride + (is_mlx() ? 2ull * sb_exp_stride : 0ull);
    }
};

struct SsdLayerSpec {
    uint32_t n_experts = 0;
    bool separate_up = true;
    SsdTensorSlice gate;   // [E, ff_exp, H] (or fused [E, 2*ff_exp, H] when !separate_up)
    SsdTensorSlice up;     // [E, ff_exp, H] (unused when !separate_up)
    SsdTensorSlice down;   // [E, H, ff_exp]
};

struct SsdActiveWeights {
    LinearWeight gate;
    LinearWeight up;
    LinearWeight down;
    uint32_t n_unique = 0;
};

class SsdMoeArena {
public:
    explicit SsdMoeArena(MetalContext& ctx);
    ~SsdMoeArena();

    SsdMoeArena(const SsdMoeArena&) = delete;
    SsdMoeArena& operator=(const SsdMoeArena&) = delete;

    // Open a shard file with F_NOCACHE (deduplicated by path; owned by arena)
    int open_shard(const std::string& path);

    // Initialize the LRU cache and GPU active-staging slab for the given MoE layers.
    // budget_bytes == 0 -> auto-size safely from Metal working set & resident_bytes.
    void init(std::vector<SsdLayerSpec> layers,
              uint64_t budget_bytes,
              uint64_t resident_bytes,
              uint32_t max_active_experts = 64u);

    bool active() const { return active_; }
    uint64_t cache_bytes() const { return cache_bytes_; }
    uint32_t cache_slots() const { return n_slots_; }
    uint64_t total_expert_bytes() const { return total_disk_bytes_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

    // Given routed expert IDs [n_tok * topk] for `layer`:
    //   1. Fetches all unique experts from the wired LRU RAM cache (loading misses via pread).
    //   2. Packs them contiguously into the GPU staging slab at local IDs [0..n_unique-1].
    //   3. Writes remapped local expert IDs [n_tok * topk] to `out_local_rids`.
    //   4. Returns LinearWeight descriptors referencing the staging slab (0..n_unique-1).
    SsdActiveWeights gather_layer(uint32_t layer,
                                  const int32_t* raw_rids,
                                  uint32_t n_slots_in,
                                  int32_t* out_local_rids);

    // Pre-warm the first `max_per_layer` experts across layers (best-effort)
    void prewarm(uint32_t max_per_layer = 8u);

    // Helper: check RAWMETAL_EXPERT_CACHE_GB environment variable.
    // Returns: -1.0 = auto, 0.0 = disabled (force resident mmap), >0.0 = explicit GiB budget.
    static double parse_env_budget_gb();

    // Helper: decide whether SSD streaming should engage given total expert bytes & resident bytes.
    static bool should_enable_streaming(MetalContext& ctx,
                                        uint64_t total_expert_bytes,
                                        uint64_t resident_bytes,
                                        uint64_t& out_budget_bytes);

private:
    struct SlotLayout {
        uint64_t gate_w_off = 0, gate_s_off = 0, gate_b_off = 0;
        uint64_t up_w_off   = 0, up_s_off   = 0, up_b_off   = 0;
        uint64_t dn_w_off   = 0, dn_s_off   = 0, dn_b_off   = 0;
        uint64_t slot_bytes = 0;
    };

    struct CacheEntry {
        uint64_t key = 0;     // (uint64_t(layer) << 32) | expert_id
        uint32_t slot = 0;
    };

    MetalContext& ctx_;
    bool active_ = false;
    std::vector<SsdLayerSpec> layers_;
    std::vector<SlotLayout> layouts_;
    uint64_t max_slot_bytes_ = 0;
    uint64_t total_disk_bytes_ = 0;
    uint64_t cache_bytes_ = 0;
    uint32_t n_slots_ = 0;
    uint32_t max_active_ = 64u;

    std::unordered_map<std::string, int> shard_fds_;
    std::vector<uint8_t> cache_ram_; // CPU-side wired/pinned LRU arena
    std::list<CacheEntry> lru_;
    std::unordered_map<uint64_t, std::list<CacheEntry>::iterator> map_;
    std::vector<uint32_t> free_slots_;

    // Contiguous GPU staging buffer for active experts in the current layer step
    id stage_buf_ = nil;
    uint64_t stage_bytes_ = 0;

    uint64_t hits_ = 0;
    uint64_t misses_ = 0;

    uint32_t ensure_cached(uint32_t layer, uint32_t eid);
    void ensure_stage_capacity(uint32_t layer, uint32_t n_unique);
    void read_expert_into(uint32_t layer, uint32_t eid, uint8_t* dst);
};

} // namespace mi
