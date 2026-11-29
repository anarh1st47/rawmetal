#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace mi {

// 32-token Copy-On-Write (COW) Paged KV slab pool with O(1) free-list allocation.
//
// Shared Paged COW KV Slab Contract:
//   - Page size: 32 tokens (PAGE_TOK = 32, PAGE_SHIFT = 5).
//   - Physical page ID encoding (uint32_t):
//       slab_idx     = packed_id >> 16       (0 .. MAX_SLABS-1, MAX_SLABS = 16)
//       page_in_slab = packed_id & 0xFFFFu   (0 .. slab_pages[slab_idx]-1)
//   - Exact power-of-2 boundary slab schedule (zero overshoot at 1k/2k/4k/8k/16k/32k/64k/128k/256k):
//       {32, 32, 64, 128, 256, 512, 512, 512, 512, 512, 512, 512, 1024, 1024, 1024, 1024} pages
//       -> cumulative tokens: 1k, 2k, 4k, 8k, 16k, 32k, 48k, 64k, 80k, 96k, 112k, 128k, ..., 256k.
//   - Golden COW invariant: NO physical page with refcnt > 1 (or sealed) is EVER mutated in place.
//     Appending to a shared partial tail page (< 32 tokens, refcnt > 1) allocates a fresh private
//     page and emits a CowCopyOp{src_packed_id, dst_packed_id, valid_tokens} for the GPU copy kernel.
class RadixKvPool {
public:
    static constexpr uint32_t PAGE_TOK     = 32u;
    static constexpr uint32_t PAGE_SHIFT   = 5u;
    static constexpr uint32_t MAX_SLABS    = 16u;
    static constexpr uint32_t INVALID_SLOT = 0xFFFFFFFFu;
    static constexpr uint32_t INVALID_PAGE = 0xFFFFFFFFu;

    static constexpr uint32_t SLAB_SCHEDULE[MAX_SLABS] = {
        32u, 32u, 64u, 128u, 256u, 512u,
        512u, 512u, 512u, 512u, 512u, 512u,
        1024u, 1024u, 1024u, 1024u
    };

    struct CowCopyOp {
        uint32_t src_packed_id = INVALID_PAGE;
        uint32_t dst_packed_id = INVALID_PAGE;
        uint32_t valid_tokens  = 0u; // 1..31
        uint32_t src_slot      = INVALID_SLOT; // retained until GPU copy finishes (or restored on rollback)
        uint32_t dst_slot      = INVALID_SLOT; // newly allocated COW destination page
        uint32_t logical_page  = INVALID_SLOT; // logical index into seq_pages
    };

    struct PageMeta {
        uint32_t packed_id       = INVALID_PAGE; // (slab_idx << 16) | page_in_slab
        uint32_t slab_idx        = 0u;
        uint32_t page_in_slab    = 0u;
        uint32_t refcnt          = 0u;
        uint64_t img_sig         = 0u;
        uint64_t last_img_sig    = 0u;
        int32_t  rope_delta      = 0;
        int32_t  last_rope_delta = 0;
        uint8_t  filled          = 0u;           // 0..32 valid tokens written
        bool     sealed          = false;        // true once filled == 32
        bool     in_free         = false;
    };

    // Callback invoked when the pool needs the GPU backend to allocate slab `slab_idx`
    // containing `num_pages` physical pages. Returns true on success.
    using SlabAllocFn = std::function<bool(uint32_t slab_idx, uint32_t num_pages)>;

    RadixKvPool() = default;

    static inline uint32_t pack_page_id(uint32_t slab_idx, uint32_t page_in_slab) {
        return (slab_idx << 16) | (page_in_slab & 0xFFFFu);
    }
    static inline uint32_t unpack_slab(uint32_t packed_id) { return packed_id >> 16; }
    static inline uint32_t unpack_page_in_slab(uint32_t packed_id) { return packed_id & 0xFFFFu; }

    static inline uint64_t splitmix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    static inline uint64_t hash_image_hashes(const std::vector<uint64_t>& img_hashes) {
        uint64_t h = 0x243F6A8885A308D3ull ^ static_cast<uint64_t>(img_hashes.size());
        for (uint64_t v : img_hashes) {
            h = splitmix64(h ^ v);
        }
        return h;
    }

    uint32_t num_slabs() const { return num_slabs_; }
    uint32_t total_pages() const { return static_cast<uint32_t>(pages_.size()); }
    uint32_t total_token_capacity() const { return total_pages() * PAGE_TOK; }
    uint32_t slab_page_count(uint32_t s) const { return (s < num_slabs_) ? slab_pages_[s] : 0u; }
    uint32_t slab_live_count(uint32_t s) const { return (s < num_slabs_) ? slab_live_[s] : 0u; }
    uint32_t live_pages() const { return live_pages_; }
    uint32_t free_pages() const {
        uint32_t n = 0u;
        for (uint32_t s = 0u; s < num_slabs_; ++s) {
            n += static_cast<uint32_t>(slab_free_[s].size());
        }
        return n;
    }

    const PageMeta& page(uint32_t slot) const { return pages_[slot]; }
    uint32_t packed_id(uint32_t slot) const { return pages_[slot].packed_id; }

    // Register an already-allocated slab `slab_idx` (must be called sequentially for 0, 1, ..., MAX_SLABS-1).
    void register_slab(uint32_t slab_idx, uint32_t num_pages) {
        if (slab_idx != num_slabs_ || slab_idx >= MAX_SLABS || num_pages == 0u) return;
        const uint32_t base_slot = static_cast<uint32_t>(pages_.size());
        slab_base_slot_[slab_idx] = base_slot;
        slab_pages_[slab_idx] = num_pages;
        slab_live_[slab_idx] = 0u;
        pages_.resize(static_cast<size_t>(base_slot) + num_pages);
        // Push in reverse order so lower page indices within each slab pop first
        auto& fl = slab_free_[slab_idx];
        fl.clear();
        fl.reserve(num_pages);
        for (uint32_t i = num_pages; i > 0u; --i) {
            const uint32_t p = i - 1u;
            const uint32_t slot = base_slot + p;
            PageMeta& m = pages_[slot];
            m.packed_id = pack_page_id(slab_idx, p);
            m.slab_idx = slab_idx;
            m.page_in_slab = p;
            m.refcnt = 0u;
            m.filled = 0u;
            m.sealed = false;
            m.in_free = true;
            fl.push_back(slot);
        }
        ++num_slabs_;
    }

    void retain(uint32_t slot) {
        PageMeta& m = pages_[slot];
        if (m.refcnt == 0u) {
            ++live_pages_;
            ++slab_live_[m.slab_idx];
        }
        ++m.refcnt;
    }

    void release(uint32_t slot) {
        PageMeta& m = pages_[slot];
        if (m.refcnt == 0u) return;
        --m.refcnt;
        if (m.refcnt == 0u) {
            --live_pages_;
            --slab_live_[m.slab_idx];
            if (!m.in_free) {
                m.in_free = true;
                slab_free_[m.slab_idx].push_back(slot);
            }
        }
    }

    void retain_pages(const std::vector<uint32_t>& slots) {
        for (uint32_t s : slots) retain(s);
    }

    void release_pages(std::vector<uint32_t>& slots) {
        for (uint32_t s : slots) release(s);
        slots.clear();
    }

    // Allocate one exclusive physical page (refcnt == 1, filled == 0, unsealed) in O(1),
    // strictly preferring the lowest slab index so trailing slabs stay empty and trimmable.
    uint32_t alloc_page(const SlabAllocFn& alloc_cb) {
        for (uint32_t s = 0u; s < num_slabs_; ++s) {
            auto& fl = slab_free_[s];
            while (!fl.empty()) {
                const uint32_t slot = fl.back();
                fl.pop_back();
                if (slot >= pages_.size()) continue;
                PageMeta& m = pages_[slot];
                m.in_free = false;
                if (m.refcnt > 0u) continue;
                reset_for_alloc(slot);
                return slot;
            }
        }

        // Grow a new slab on demand (zero blits!)
        if (num_slabs_ < MAX_SLABS) {
            const uint32_t s_idx = num_slabs_;
            const uint32_t n_pages = SLAB_SCHEDULE[s_idx];
            if (alloc_cb && alloc_cb(s_idx, n_pages)) {
                register_slab(s_idx, n_pages);
                return alloc_page(alloc_cb);
            }
        }
        return INVALID_SLOT;
    }

    // Ensure `seq_pages` has exclusive (refcnt == 1, unsealed) writable physical pages covering
    // [start_pos, start_pos + n_tokens). If the partial tail page at `start_pos` (start_pos % 32 != 0)
    // is shared (refcnt > 1) or sealed, allocates a fresh private page, replaces `seq_pages[tail_pg]`,
    // and appends a CowCopyOp to `out_cow_ops`.
    // Atomic on failure: returns false without mutating `seq_pages` or `out_cow_ops` if allocation fails.
    bool ensure_writable_range(std::vector<uint32_t>& seq_pages,
                               int start_pos,
                               int n_tokens,
                               std::vector<CowCopyOp>& out_cow_ops,
                               const SlabAllocFn& alloc_cb) {
        if (start_pos < 0) return false;
        if (n_tokens <= 0) return true;
        const uint64_t start_u = static_cast<uint64_t>(start_pos);
        const uint64_t end_u = start_u + static_cast<uint64_t>(n_tokens);
        const uint64_t first_pg_u = start_u >> PAGE_SHIFT;
        const uint64_t last_pg_u = (end_u - 1ull) >> PAGE_SHIFT;
        if (last_pg_u >= static_cast<uint64_t>(UINT32_MAX)) return false;

        const uint32_t first_pg = static_cast<uint32_t>(first_pg_u);
        const uint32_t first_off = static_cast<uint32_t>(start_u) & (PAGE_TOK - 1u);
        const uint32_t need_pages = static_cast<uint32_t>(last_pg_u) + 1u;

        // Allocation phase: acquire all required new slots before mutating `seq_pages` or `out_cow_ops`.
        // RAII guard ensures zero leaked pages even if `alloc_cb` throws (e.g. Metal OOM).
        std::vector<uint32_t> newly_alloc;
        struct AllocRollbackGuard {
            RadixKvPool* pool;
            std::vector<uint32_t>& slots;
            bool armed = true;
            ~AllocRollbackGuard() {
                if (armed) {
                    for (uint32_t s : slots) pool->release(s);
                }
            }
        } alloc_guard{this, newly_alloc, true};

        uint32_t cow_first_slot = INVALID_SLOT;
        if (first_off > 0u && first_pg < seq_pages.size()) {
            const uint32_t old_slot = seq_pages[first_pg];
            if (pages_[old_slot].refcnt > 1u || pages_[old_slot].sealed) {
                cow_first_slot = alloc_page(alloc_cb);
                if (cow_first_slot == INVALID_SLOT) {
                    return false;
                }
                newly_alloc.push_back(cow_first_slot);
            }
        }

        const uint32_t excl_from = first_pg + (first_off > 0u ? 1u : 0u);
        const uint32_t orig_sz = static_cast<uint32_t>(seq_pages.size());
        const uint32_t overlap_end = std::min(orig_sz, need_pages);
        std::vector<std::pair<uint32_t, uint32_t>> replacements;
        for (uint32_t pg = excl_from; pg < overlap_end; ++pg) {
            const uint32_t old_slot = seq_pages[pg];
            if (pages_[old_slot].refcnt > 1u || pages_[old_slot].sealed) {
                const uint32_t new_slot = alloc_page(alloc_cb);
                if (new_slot == INVALID_SLOT) {
                    return false;
                }
                newly_alloc.push_back(new_slot);
                replacements.emplace_back(pg, new_slot);
            }
        }

        std::vector<uint32_t> appends;
        if (orig_sz < need_pages) {
            appends.reserve(need_pages - orig_sz);
            for (uint32_t pg = orig_sz; pg < need_pages; ++pg) {
                const uint32_t new_slot = alloc_page(alloc_cb);
                if (new_slot == INVALID_SLOT) {
                    return false;
                }
                newly_alloc.push_back(new_slot);
                appends.push_back(new_slot);
            }
        }

        // Commit phase (infallible): apply COW copy, replacements, tail trim, and appends.
        alloc_guard.armed = false;
        if (cow_first_slot != INVALID_SLOT) {
            const uint32_t old_slot = seq_pages[first_pg];
            const PageMeta src_copy = pages_[old_slot];
            PageMeta& dst_m = pages_[cow_first_slot];
            dst_m.filled = static_cast<uint8_t>(first_off);
            dst_m.rope_delta = src_copy.rope_delta;
            dst_m.img_sig = src_copy.img_sig;
            dst_m.last_rope_delta = src_copy.last_rope_delta;
            dst_m.last_img_sig = src_copy.last_img_sig;

            // Keep `old_slot` retained inside CowCopyOp until GPU copy finishes (or rollback restores it).
            out_cow_ops.push_back(CowCopyOp{
                src_copy.packed_id, dst_m.packed_id, first_off,
                old_slot, cow_first_slot, first_pg
            });
            seq_pages[first_pg] = cow_first_slot;
        } else if (first_off > 0u && first_pg < seq_pages.size()) {
            PageMeta& fm = pages_[seq_pages[first_pg]];
            if (!fm.sealed && fm.refcnt == 1u && fm.filled > first_off) {
                fm.filled = static_cast<uint8_t>(first_off);
            }
        }

        for (const auto& [pg, new_slot] : replacements) {
            const uint32_t old_slot = seq_pages[pg];
            seq_pages[pg] = new_slot;
            release(old_slot);
        }

        // Reset kept exclusive unsealed pages in [excl_from, overlap_end) and drop any excess tail past need_pages.
        for (uint32_t pg = excl_from; pg < overlap_end; ++pg) {
            PageMeta& m = pages_[seq_pages[pg]];
            if (!m.sealed && m.refcnt == 1u) {
                m.filled = 0u;
                m.rope_delta = 0;
                m.img_sig = 0ull;
                m.last_rope_delta = 0;
                m.last_img_sig = 0ull;
            }
        }
        while (seq_pages.size() > need_pages) {
            release(seq_pages.back());
            seq_pages.pop_back();
        }

        for (uint32_t new_slot : appends) {
            seq_pages.push_back(new_slot);
        }
        return true;
    }

    // Release retained COW source pages once their GPU page-copy commands have completed.
    void finish_cow_ops(std::vector<CowCopyOp>& cow_ops) {
        for (const auto& op : cow_ops) {
            if (op.src_slot != INVALID_SLOT && op.src_slot < pages_.size()) {
                release(op.src_slot);
            }
        }
        cow_ops.clear();
    }

    // Roll back pending/failed COW ops before GPU copy completion: restore original `src_slot`
    // into `seq_pages[logical_page]` and release the uncopied `dst_slot`.
    void rollback_cow_ops(std::vector<uint32_t>& seq_pages, std::vector<CowCopyOp>& cow_ops) {
        for (const auto& op : cow_ops) {
            if (op.logical_page < seq_pages.size() &&
                seq_pages[op.logical_page] == op.dst_slot &&
                op.src_slot != INVALID_SLOT && op.src_slot < pages_.size()) {
                seq_pages[op.logical_page] = op.src_slot;
                if (op.dst_slot != INVALID_SLOT && op.dst_slot < pages_.size()) {
                    release(op.dst_slot);
                }
            } else if (op.src_slot != INVALID_SLOT && op.src_slot < pages_.size()) {
                release(op.src_slot);
            }
        }
        cow_ops.clear();
    }

    // Commit `n_tokens` written at `[start_pos, start_pos + n_tokens)` into `seq_pages`.
    // Updates `filled`, seals every completed 32-token page, and releases unused speculative tail pages.
    void commit_tokens(std::vector<uint32_t>& seq_pages,
                       int start_pos,
                       const int* tokens,
                       int n_tokens,
                       int rope_delta,
                       uint64_t img_sig) {
        if (start_pos < 0 || n_tokens <= 0 || !tokens) return;
        const uint64_t end_pos_u = static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(n_tokens);
        const uint32_t keep_pages = static_cast<uint32_t>((end_pos_u + PAGE_TOK - 1ull) >> PAGE_SHIFT);

        // Release any speculative pages allocated past `end_pos` (e.g. rejected verify rows)
        while (seq_pages.size() > keep_pages) {
            release(seq_pages.back());
            seq_pages.pop_back();
        }

        uint64_t pos = static_cast<uint64_t>(start_pos);
        while (pos < end_pos_u) {
            const uint32_t pg = static_cast<uint32_t>(pos >> PAGE_SHIFT);
            if (pg >= seq_pages.size()) break;
            const uint32_t off = static_cast<uint32_t>(pos) & (PAGE_TOK - 1u);
            const uint32_t span = static_cast<uint32_t>(
                std::min<uint64_t>(PAGE_TOK - off, end_pos_u - pos));
            const uint32_t end_off = off + span;

            PageMeta& m = pages_[seq_pages[pg]];
            if (!m.sealed) {
                if (off == 0u) {
                    m.rope_delta = rope_delta;
                    m.img_sig = img_sig;
                    m.last_rope_delta = rope_delta;
                    m.last_img_sig = img_sig;
                } else if (img_sig != m.last_img_sig || rope_delta != m.last_rope_delta) {
                    const uint64_t trans_mix = splitmix64(
                        static_cast<uint64_t>(off) ^
                        (static_cast<uint64_t>(static_cast<uint32_t>(rope_delta)) << 32) ^
                        0xD1B54A32D192ED03ull);
                    m.img_sig = splitmix64(m.img_sig ^ trans_mix ^ splitmix64(img_sig));
                    m.last_rope_delta = rope_delta;
                    m.last_img_sig = img_sig;
                }
                if (end_off > m.filled) m.filled = static_cast<uint8_t>(end_off);
                if (end_off == PAGE_TOK) {
                    m.filled = PAGE_TOK;
                    m.sealed = true;
                }
            }
            pos += span;
        }
        // Clamp final tail page filled count to exact end_pos % 32 (if partial)
        const uint32_t tail_off = static_cast<uint32_t>(end_pos_u) & (PAGE_TOK - 1u);
        if (tail_off > 0u && !seq_pages.empty()) {
            PageMeta& tail = pages_[seq_pages.back()];
            if (!tail.sealed) tail.filled = static_cast<uint8_t>(tail_off);
        }
    }

    // Release any unused trailing pages beyond `ceil(valid_pos / 32)` (e.g. after error rollback).
    void truncate_seq(std::vector<uint32_t>& seq_pages, int valid_pos) {
        const uint32_t keep_pages = (valid_pos > 0)
            ? ((static_cast<uint32_t>(valid_pos) + PAGE_TOK - 1u) >> PAGE_SHIFT)
            : 0u;
        while (seq_pages.size() > keep_pages) {
            release(seq_pages.back());
            seq_pages.pop_back();
        }
        const uint32_t tail_off = (valid_pos > 0) ? (static_cast<uint32_t>(valid_pos) & (PAGE_TOK - 1u)) : 0u;
        if (tail_off > 0u && !seq_pages.empty()) {
            PageMeta& tail = pages_[seq_pages.back()];
            if (!tail.sealed && tail.refcnt == 1u) {
                tail.filled = static_cast<uint8_t>(tail_off);
            }
        }
    }

    // Pop trailing empty slabs (slab_live_[s] == 0) above `min_keep_slabs` so GPU buffers can be freed on reset().
    // Returns the new `num_slabs_` count.
    uint32_t trim_trailing_empty_slabs(uint32_t min_keep_slabs = 1u) {
        while (num_slabs_ > min_keep_slabs && slab_live_[num_slabs_ - 1u] == 0u) {
            const uint32_t s = num_slabs_ - 1u;
            const uint32_t base = slab_base_slot_[s];
            pages_.resize(base);
            slab_pages_[s] = 0u;
            slab_base_slot_[s] = 0u;
            slab_live_[s] = 0u;
            slab_free_[s].clear();
            --num_slabs_;
        }
        return num_slabs_;
    }

    // Build flat GPU page-table array of packed (slab<<16 | page_in_slab) IDs for `seq_pages`.
    void fill_packed_page_table(const std::vector<uint32_t>& seq_pages, uint32_t* dst) const {
        for (size_t i = 0; i < seq_pages.size(); ++i) {
            dst[i] = pages_[seq_pages[i]].packed_id;
        }
    }

private:
    void reset_for_alloc(uint32_t slot) {
        PageMeta& m = pages_[slot];
        m.refcnt = 1u;
        m.filled = 0u;
        m.sealed = false;
        m.in_free = false;
        m.img_sig = 0ull;
        m.rope_delta = 0;
        m.last_img_sig = 0ull;
        m.last_rope_delta = 0;
        ++live_pages_;
        ++slab_live_[m.slab_idx];
    }

    uint32_t num_slabs_ = 0u;
    uint32_t slab_base_slot_[MAX_SLABS] = {};
    uint32_t slab_pages_[MAX_SLABS] = {};
    uint32_t slab_live_[MAX_SLABS] = {};
    uint32_t live_pages_ = 0u;

    std::vector<PageMeta> pages_;
    std::vector<uint32_t> slab_free_[MAX_SLABS];
};

} // namespace mi
