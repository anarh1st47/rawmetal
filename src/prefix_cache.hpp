#pragma once

#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace mi {

struct PrefixCacheHeader {
    char magic[8];        // "MICACHE1" (text-only), "MICACHE2" (multimodal), or "MICACHE3" (multimodal + V3 ext + checksum)
    uint64_t model_hash;  // FNV-1a hash of arch + model_dir + quant_desc + layers
    uint32_t pos;         // number of cached tokens
    uint32_t reserved;    // bit 31 = has_mtp, bit 28 = 16B-aligned state_bytes, bits 0..27 = mtp_pos / df_kv_len
    uint64_t state_bytes; // payload bytes following token_ids (+ MultimodalCacheMeta, hashes, optional V3 ext, and optional 16B pad)
};

inline constexpr uint32_t MICACHE_FLAG_ALIGNED16 = 0x10000000u;
inline constexpr uint32_t MICACHE_V3_FLAG_HAS_CHECKSUM = 0x00000001u;

struct MicacheV3Ext {
    uint32_t df_ring_valid_from = 0u;
    uint32_t flags = 0u;
    uint64_t payload_hash = 0ull; // 4-lane 64-bit integrity hash over tokens + meta + image_hashes + state_bytes
};

inline bool is_micache_v3(const PrefixCacheHeader& hdr) {
    return std::memcmp(hdr.magic, "MICACHE3", 8) == 0;
}

inline uint64_t micache_fast_hash64(const void* data, size_t len, uint64_t seed = 0x243F6A8885A308D3ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h0 = seed ^ 0x9E3779B97F4A7C15ull;
    uint64_t h1 = seed ^ 0xBF58476D1CE4E5B9ull;
    uint64_t h2 = seed ^ 0x94D049BB133111EBull;
    uint64_t h3 = seed ^ 0xD1B54A32D192ED03ull;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i, 8);
        std::memcpy(&w1, p + i + 8, 8);
        std::memcpy(&w2, p + i + 16, 8);
        std::memcpy(&w3, p + i + 24, 8);
        h0 = (h0 ^ w0) * 0x9E3779B185EBCA87ull;
        h1 = (h1 ^ w1) * 0xC2B2AE3D27D4EB4Full;
        h2 = (h2 ^ w2) * 0x165667B19E3779F9ull;
        h3 = (h3 ^ w3) * 0x85EBCA77C2B2AE63ull;
    }
    uint64_t h = (h0 ^ (h0 >> 33)) ^ ((h1 ^ (h1 >> 31)) * 0x9E3779B97F4A7C15ull) ^
                 ((h2 ^ (h2 >> 29)) * 0xBF58476D1CE4E5B9ull) ^ ((h3 ^ (h3 >> 27)) * 0x94D049BB133111EBull);
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x9E3779B185EBCA87ull;
    }
    for (; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    h ^= static_cast<uint64_t>(len);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

inline bool parse_micache_header(const PrefixCacheHeader& hdr, bool& is_v2_meta, bool& is_aligned16) {
    if (std::memcmp(hdr.magic, "MICACHE1", 8) == 0) {
        is_v2_meta = false;
        is_aligned16 = (hdr.reserved & MICACHE_FLAG_ALIGNED16) != 0u;
        return true;
    }
    if (std::memcmp(hdr.magic, "MICACHE2", 8) == 0) {
        is_v2_meta = true;
        is_aligned16 = (hdr.reserved & MICACHE_FLAG_ALIGNED16) != 0u;
        return true;
    }
    if (std::memcmp(hdr.magic, "MICACHE3", 8) == 0) {
        is_v2_meta = true;
        is_aligned16 = true;
        return true;
    }
    return false;
}

inline uint64_t micache_align16(uint64_t off) {
    return (off + 15ull) & ~15ull;
}

struct MultimodalCacheMeta {
    int32_t  rope_delta;
    uint32_t num_images;
};

inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t compute_micache_v3_hash(
    const PrefixCacheHeader& hdr,
    const MicacheV3Ext& v3_ext,
    const void* tokens_ptr, size_t tok_bytes,
    const MultimodalCacheMeta& meta,
    const void* imgs_ptr, size_t img_bytes,
    const void* state_ptr, size_t state_bytes) {
    MicacheV3Ext ext_zero = v3_ext;
    ext_zero.payload_hash = 0ull;
    uint64_t ph = micache_fast_hash64(&hdr, sizeof(hdr), 0x243F6A8885A308D3ull);
    ph = micache_fast_hash64(&ext_zero, sizeof(ext_zero), ph);
    ph = micache_fast_hash64(tokens_ptr, tok_bytes, ph);
    ph = micache_fast_hash64(&meta, sizeof(meta), ph);
    if (img_bytes > 0 && imgs_ptr != nullptr) {
        ph = micache_fast_hash64(imgs_ptr, img_bytes, ph);
    }
    ph = micache_fast_hash64(state_ptr, state_bytes, ph);
    return ph;
}

inline uint64_t compute_safetensors_dir_fingerprint(const std::string& model_dir, uint64_t* out_total_bytes = nullptr) {
    uint64_t total_bytes = 0ull;
    uint64_t fp = 14695981039346656037ull;
    if (model_dir.empty()) {
        if (out_total_bytes) *out_total_bytes = 0ull;
        return 0ull;
    }
    std::error_code ec;
    std::vector<std::string> st_names;
    for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (!ec && entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
            st_names.push_back(entry.path().filename().string());
        }
    }
    std::sort(st_names.begin(), st_names.end());
    uint8_t sample_buf[4096];
    for (const auto& fn : st_names) {
        const std::filesystem::path full_p = std::filesystem::path(model_dir) / fn;
        int fd = ::open(full_p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        struct stat st{};
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0) {
            const uint64_t sz = static_cast<uint64_t>(st.st_size);
            total_bytes += sz;
            fp = fnv1a_64(fn.data(), fn.size(), fp);
            fp = fnv1a_64(&sz, sizeof(sz), fp);
            auto fold_slice = [&](uint64_t off) {
                if (off >= sz) return;
                const size_t want = static_cast<size_t>(std::min<uint64_t>(sizeof(sample_buf), sz - off));
                ssize_t nr = ::pread(fd, sample_buf, want, static_cast<off_t>(off));
                if (nr > 0) {
                    fp = micache_fast_hash64(sample_buf, static_cast<size_t>(nr), fp);
                }
            };
            // Sample header/head, middle, and tail of each shard (<0.2 ms total across multi-shard models)
            // so replacing weights with identical file sizes still invalidates caches & ANE packs.
            fold_slice(0ull);
            if (sz > 2ull * sizeof(sample_buf)) {
                fold_slice((sz / 2ull) & ~7ull);
            }
            if (sz > sizeof(sample_buf)) {
                fold_slice(sz - sizeof(sample_buf));
            }
        }
        ::close(fd);
    }
    if (out_total_bytes) *out_total_bytes = total_bytes;
    return st_names.empty() ? 0ull : fp;
}

inline uint64_t compute_model_hash(const ModelInfo& info, const std::string& ane_tag = "") {
    // Strip decode-only Quest sparse budget suffix so Dense and Quest share identical KV/GDN checkpoints
    std::string qd = info.quant_desc;
    size_t qp = qd.find(" + Quest(");
    if (qp != std::string::npos) {
        size_t qe = qd.find(')', qp);
        if (qe != std::string::npos) qd.erase(qp, qe - qp + 1);
    }
    // Extract ane_tag embedded in quant_desc (" + ANE(<tag>)") when explicit ane_tag isn't passed
    std::string eff_ane_tag = ane_tag;
    if (eff_ane_tag.empty()) {
        size_t ap = qd.find(" + ANE(");
        if (ap != std::string::npos) {
            size_t ts = ap + 7;
            size_t te = qd.find(')', ts);
            if (te != std::string::npos) eff_ane_tag = qd.substr(ts, te - ts);
        }
    }
    uint64_t scanned_bytes = 0ull;
    const uint64_t weight_fp = compute_safetensors_dir_fingerprint(info.model_dir, &scanned_bytes);
    uint64_t weight_bytes = static_cast<uint64_t>(info.mapped_weight_bytes);
    if (weight_bytes == 0) weight_bytes = scanned_bytes;
    uint64_t h = fnv1a_64(info.arch.data(), info.arch.size());
    h = fnv1a_64(info.model_dir.data(), info.model_dir.size(), h);
    h = fnv1a_64(qd.data(), qd.size(), h);
    h = fnv1a_64(&info.num_layers, sizeof(info.num_layers), h);
    h = fnv1a_64(&info.num_visits, sizeof(info.num_visits), h);
    h = fnv1a_64(&info.vocab_size, sizeof(info.vocab_size), h);
    h = fnv1a_64(&info.hidden_size, sizeof(info.hidden_size), h);
    h = fnv1a_64(&weight_bytes, sizeof(weight_bytes), h);
    h = fnv1a_64(&weight_fp, sizeof(weight_fp), h);
    if (!eff_ane_tag.empty()) {
        h = fnv1a_64(eff_ane_tag.data(), eff_ane_tag.size(), h);
    }
    return h;
}

inline std::string token_prefix_filename(uint64_t model_hash, const std::vector<int>& tokens,
                                         const std::vector<uint64_t>& image_hashes = {}) {
    uint64_t h = fnv1a_64(&model_hash, sizeof(model_hash));
    h = fnv1a_64(tokens.data(), tokens.size() * sizeof(int), h);
    if (!image_hashes.empty()) {
        h = fnv1a_64(image_hashes.data(), image_hashes.size() * sizeof(uint64_t), h);
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%016llx_%zu.micache",
                  static_cast<unsigned long long>(h), tokens.size());
    return std::string(buf);
}

class PrefixCacheManager {
public:
    static constexpr uint64_t kDefaultMaxBytes = 6ull * 1024 * 1024 * 1024;

    explicit PrefixCacheManager(std::string dir, uint64_t max_bytes = kDefaultMaxBytes)
        : dir_(std::move(dir)), max_bytes_(max_bytes) {
        if (!dir_.empty()) {
            std::filesystem::create_directories(dir_);
            reap_stale_tmp(std::chrono::seconds(60));
        }
    }

    bool enabled() const { return !dir_.empty(); }
    uint64_t max_bytes() const { return max_bytes_; }

    // Find the longest cached prefix (text or multimodal!) strictly shorter than prompt_ids.size()
    int try_restore(Model& model, const std::vector<int>& prompt_ids, std::vector<int>& restored_tokens,
                    const std::vector<uint64_t>& req_image_hashes = {},
                    std::vector<uint64_t>* restored_image_hashes = nullptr) const {
        if (restored_image_hashes) restored_image_hashes->clear();
        if (dir_.empty() || prompt_ids.size() < 2) return 0;

        // Ensure any in-flight async save finishes renaming .tmp -> .micache before scanning dir_
        model.wait_pending_save();

        uint64_t want_hash = compute_model_hash(model.info());
        const uint32_t max_seq = (model.info().max_seq_len > 0)
            ? static_cast<uint32_t>(model.info().max_seq_len) : UINT32_MAX;

        struct FileEntry {
            size_t hint_len; // parsed from _<len>.micache filename (0 if unrecognized -> still checked)
            bool has_hint;
            uint64_t fsz;
            std::filesystem::path path;
        };
        std::vector<FileEntry> files;

        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec || entry.is_symlink(ec) || !entry.is_regular_file(ec) || entry.path().extension() != ".micache") continue;
            uint64_t fsz = entry.file_size(ec);
            if (ec || fsz < sizeof(PrefixCacheHeader)) continue;

            // Pre-filter and order descending by token count embedded in "<hash>_<len>.micache"
            // so we avoid opening/reading oversized or shorter checkpoints once a longer match loads!
            size_t hint_len = 0;
            bool has_hint = parse_filename_len_hint(entry.path().filename().string(), hint_len);
            if (has_hint && (hint_len == 0 || hint_len >= prompt_ids.size() || hint_len > max_seq)) {
                continue;
            }
            files.push_back(FileEntry{hint_len, has_hint, fsz, entry.path()});
        }
        if (files.empty()) return 0;

        // Inspect unrecognized-name (unhinted) files first so their true `hdr.pos` is known before
        // hinted files in descending `hint_len` order allow safe immediate early-return on the longest match!
        std::sort(files.begin(), files.end(), [](const FileEntry& a, const FileEntry& b) {
            if (a.has_hint != b.has_hint) return !a.has_hint;
            return a.hint_len > b.hint_len;
        });

        struct Candidate {
            size_t len;
            std::string path;
        };
        std::vector<Candidate> candidates;
        std::vector<int> cached_ids;
        std::vector<uint64_t> cached_imgs;

        auto max_candidate_len = [&]() -> size_t {
            size_t best = 0;
            for (const auto& c : candidates) {
                if (c.len > best) best = c.len;
            }
            return best;
        };

        auto try_load_candidate = [&](const std::string& cand_path) -> int {
            std::vector<uint64_t> loaded_imgs;
            if (model.load_state_from_file(cand_path, restored_tokens, loaded_imgs)) {
                std::error_code tec;
                std::filesystem::last_write_time(cand_path, std::filesystem::file_time_type::clock::now(), tec);
                record_saved_ckpt(want_hash, restored_tokens, loaded_imgs, cand_path);
                if (restored_image_hashes) *restored_image_hashes = std::move(loaded_imgs);
                return static_cast<int>(restored_tokens.size());
            }
            return 0;
        };

        for (const auto& fe : files) {
            // Once we've verified all hinted files strictly longer than `fe.hint_len`, try loading
            // the longest verified candidate immediately without opening shorter files on disk!
            if (fe.has_hint && !candidates.empty()) {
                std::sort(candidates.begin(), candidates.end(),
                          [](const Candidate& a, const Candidate& b) { return a.len > b.len; });
                if (candidates.front().len >= fe.hint_len) {
                    for (const auto& cand : candidates) {
                        if (cand.len < fe.hint_len) break;
                        int n_loaded = try_load_candidate(cand.path);
                        if (n_loaded > 0) return n_loaded;
                    }
                    candidates.erase(
                        std::remove_if(candidates.begin(), candidates.end(),
                                       [&](const Candidate& c) { return c.len >= fe.hint_len; }),
                        candidates.end());
                }
            }

            std::ifstream ifs(fe.path, std::ios::binary);
            if (!ifs) continue;
            ifs.seekg(0, std::ios::end);
            const std::streamoff end_off = ifs.tellg();
            if (end_off < static_cast<std::streamoff>(sizeof(PrefixCacheHeader))) continue;
            const uint64_t fsz = static_cast<uint64_t>(end_off);
            ifs.seekg(0, std::ios::beg);
            PrefixCacheHeader hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!ifs) continue;
            bool is_v2_meta = false, is_aligned16 = false;
            if (!parse_micache_header(hdr, is_v2_meta, is_aligned16)) continue;
            const bool is_v3 = is_micache_v3(hdr);
            if (hdr.model_hash != want_hash) continue;
            if (hdr.pos == 0 || hdr.pos >= prompt_ids.size() || hdr.pos > max_seq) continue;

            uint64_t tok_bytes = static_cast<uint64_t>(hdr.pos) * sizeof(int);
            uint64_t cursor = sizeof(PrefixCacheHeader) + tok_bytes;
            if (cursor > fsz) continue;

            cached_ids.resize(hdr.pos);
            ifs.read(reinterpret_cast<char*>(cached_ids.data()), static_cast<std::streamsize>(tok_bytes));
            if (!ifs) continue;
            if (std::memcmp(cached_ids.data(), prompt_ids.data(), static_cast<size_t>(tok_bytes)) != 0) continue;

            uint32_t cached_num_imgs = 0u;
            if (is_v2_meta) {
                if (fsz - cursor < sizeof(MultimodalCacheMeta)) continue;
                MultimodalCacheMeta meta{};
                ifs.read(reinterpret_cast<char*>(&meta), sizeof(meta));
                cursor += sizeof(meta);
                if (!ifs || meta.num_images > req_image_hashes.size()) continue;
                cached_num_imgs = meta.num_images;
                uint64_t img_bytes = static_cast<uint64_t>(meta.num_images) * sizeof(uint64_t);
                if (fsz - cursor < img_bytes) continue;
                if (meta.num_images > 0) {
                    cached_imgs.resize(meta.num_images);
                    ifs.read(reinterpret_cast<char*>(cached_imgs.data()), static_cast<std::streamsize>(img_bytes));
                    if (!ifs) continue;
                    if (!std::equal(cached_imgs.begin(), cached_imgs.end(), req_image_hashes.begin())) continue;
                }
                cursor += img_bytes;
            }
            if (is_v3) {
                if (fsz - cursor < sizeof(MicacheV3Ext)) continue;
                MicacheV3Ext ext{};
                ifs.read(reinterpret_cast<char*>(&ext), sizeof(ext));
                cursor += sizeof(ext);
                if (!ifs || (ext.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) continue;
            }
            // Prevent multimodal prefix false-hits: verify prefix never splits an image span and image counts match.
            const int img_tok = model.image_token_id();
            if (img_tok >= 0 && (!req_image_hashes.empty() || cached_num_imgs > 0u)) {
                if (prompt_ids[hdr.pos - 1] == img_tok && prompt_ids[hdr.pos] == img_tok) continue;
                size_t spans_in_prefix = 0;
                for (size_t k = 0; k < hdr.pos; ++k) {
                    if (prompt_ids[k] == img_tok && (k == 0 || prompt_ids[k - 1] != img_tok)) {
                        ++spans_in_prefix;
                    }
                }
                if (spans_in_prefix != cached_num_imgs) continue;
            }
            if (is_aligned16) {
                cursor = micache_align16(cursor);
                if (cursor > fsz) continue;
            }

            // Skip truncated or trailing-garbage payloads early so a damaged file never masks shorter valid checkpoints
            if (hdr.state_bytes != fsz - cursor) continue;

            // Fast path: all unhinted files have already been inspected and all remaining hinted files
            // have `hint_len <= fe.hint_len`, so an exact-hint match >= any pending candidate is guaranteed longest!
            if (fe.has_hint && hdr.pos == fe.hint_len && hdr.pos >= max_candidate_len()) {
                int n_loaded = try_load_candidate(fe.path.string());
                if (n_loaded > 0) return n_loaded;
                continue;
            }
            candidates.push_back({static_cast<size_t>(hdr.pos), fe.path.string()});
        }

        if (candidates.empty()) return 0;
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.len > b.len; });

        for (const auto& cand : candidates) {
            int n_loaded = try_load_candidate(cand.path);
            if (n_loaded > 0) return n_loaded;
        }
        return 0;
    }

    bool save(Model& model, const std::vector<int>& tokens,
              const std::vector<uint64_t>& image_hashes = {},
              size_t min_advance_tokens = 0,
              bool skip_if_busy = false) const {
        if (dir_.empty() || tokens.empty()) return false;
        // Never block inference on an in-flight async NVMe write for non-critical post-turn saves
        if (skip_if_busy && model.has_pending_save()) return false;

        uint64_t mhash = compute_model_hash(model.info());

        // Scale advance threshold with context length (pos / 8) to avoid multi-GiB NVMe thrashing
        // every 512 tokens at 64k-128k context!
        const size_t eff_min_adv = (min_advance_tokens > 0)
            ? std::max(min_advance_tokens, tokens.size() / 8u)
            : 0u;
        if (eff_min_adv > 0) {
            size_t prev_len = longest_saved_prefix_within(mhash, tokens, image_hashes, eff_min_adv,
                                                          model.has_pending_save());
            if (prev_len > 0 && tokens.size() >= prev_len && (tokens.size() - prev_len) < eff_min_adv) {
                return false;
            }
        }

        std::string path = dir_ + "/" + token_prefix_filename(mhash, tokens, image_hashes);

        // Wait for any previous async save so its renamed .micache is visible to exists() and evict_lru()
        model.wait_pending_save();

        std::error_code ec;
        if (std::filesystem::exists(path, ec) && cache_file_matches(path, mhash, tokens, image_hashes)) {
            std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
            record_saved_ckpt(mhash, tokens, image_hashes, path);
            if (max_bytes_ > 0) evict_lru(max_bytes_, 0ull);
            return true;
        }
        if (max_bytes_ > 0) {
            const uint64_t est_new = estimate_checkpoint_bytes(model.info(), tokens.size(), image_hashes.size());
            evict_lru(max_bytes_, est_new);
        }
        bool ok = model.save_state_to_file(path, tokens, image_hashes);
        if (ok) {
            record_saved_ckpt(mhash, tokens, image_hashes, path);
        }
        return ok;
    }

    // Refresh on-disk mtime (true LRU) without scanning dir_ when a prefix is served from RAM snapshots
    bool touch_prefix(const Model& model, const std::vector<int>& tokens,
                      const std::vector<uint64_t>& image_hashes = {}) const {
        if (dir_.empty() || tokens.empty()) return false;
        const uint64_t mhash = compute_model_hash(model.info());
        const std::string path = dir_ + "/" + token_prefix_filename(mhash, tokens, image_hashes);
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) return false;
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
        if (ec) return false;
        record_saved_ckpt(mhash, tokens, image_hashes, path);
        return true;
    }

private:
    struct SavedBranchCkpt {
        uint64_t model_hash = 0;
        size_t len = 0;
        uint64_t tok_hash = 0;
        size_t num_images = 0;
        uint64_t img_hash = 0;
        std::string path;
        std::chrono::steady_clock::time_point saved_at{};
    };

    void record_saved_ckpt(uint64_t mhash, const std::vector<int>& tokens,
                           const std::vector<uint64_t>& image_hashes,
                           const std::string& path) const {
        if (tokens.empty()) return;
        const uint64_t th = fnv1a_64(tokens.data(), tokens.size() * sizeof(int));
        const uint64_t ih = image_hashes.empty()
            ? 0ull
            : fnv1a_64(image_hashes.data(), image_hashes.size() * sizeof(uint64_t));
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(ckpt_mtx_);
        saved_ckpts_.erase(
            std::remove_if(saved_ckpts_.begin(), saved_ckpts_.end(), [&](const SavedBranchCkpt& e) {
                return e.model_hash == mhash && e.len == tokens.size() && e.tok_hash == th &&
                       e.num_images == image_hashes.size() && e.img_hash == ih;
            }),
            saved_ckpts_.end());
        saved_ckpts_.push_back(SavedBranchCkpt{mhash, tokens.size(), th, image_hashes.size(), ih, path, now});
        constexpr size_t kMaxTrackedCkpts = 64;
        if (saved_ckpts_.size() > kMaxTrackedCkpts) {
            saved_ckpts_.erase(saved_ckpts_.begin(),
                               saved_ckpts_.begin() + static_cast<std::ptrdiff_t>(saved_ckpts_.size() - kMaxTrackedCkpts));
        }
    }

    size_t longest_saved_prefix_within(uint64_t mhash, const std::vector<int>& tokens,
                                       const std::vector<uint64_t>& image_hashes,
                                       size_t min_advance,
                                       bool save_in_flight = false) const {
        std::lock_guard<std::mutex> lk(ckpt_mtx_);
        if (saved_ckpts_.empty()) return 0;

        // Collect candidate indices whose length is within [tokens.size() - min_advance + 1, tokens.size()]
        std::vector<size_t> cands;
        for (size_t i = 0; i < saved_ckpts_.size(); ++i) {
            const auto& e = saved_ckpts_[i];
            if (e.model_hash != mhash) continue;
            if (e.len == 0 || e.len > tokens.size()) continue;
            if (tokens.size() - e.len >= min_advance) continue;
            if (e.num_images > image_hashes.size()) continue;
            cands.push_back(i);
        }
        if (cands.empty()) return 0;
        std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
            return saved_ckpts_[a].len > saved_ckpts_[b].len;
        });

        const auto now = std::chrono::steady_clock::now();
        std::vector<size_t> stale_indices;
        size_t best_len = 0;
        for (size_t idx : cands) {
            const auto& e = saved_ckpts_[idx];
            // Verify on-disk file still exists; allow grace ONLY while an async save is actually in flight
            std::error_code ec;
            const bool exists_on_disk = !e.path.empty() && std::filesystem::exists(e.path, ec);
            const bool recent_async = save_in_flight && (now >= e.saved_at) &&
                                      ((now - e.saved_at) < std::chrono::seconds(10));
            if (!exists_on_disk && !recent_async) {
                stale_indices.push_back(idx);
                continue;
            }
            if (e.num_images > 0) {
                uint64_t ih = fnv1a_64(image_hashes.data(), e.num_images * sizeof(uint64_t));
                if (ih != e.img_hash) continue;
            }
            uint64_t th = fnv1a_64(tokens.data(), e.len * sizeof(int));
            if (th == e.tok_hash) {
                if (exists_on_disk) {
                    std::error_code tec;
                    std::filesystem::last_write_time(e.path, std::filesystem::file_time_type::clock::now(), tec);
                }
                best_len = e.len;
                break;
            }
        }
        if (!stale_indices.empty()) {
            std::sort(stale_indices.begin(), stale_indices.end(), std::greater<size_t>());
            for (size_t idx : stale_indices) {
                saved_ckpts_.erase(saved_ckpts_.begin() + static_cast<std::ptrdiff_t>(idx));
            }
        }
        return best_len;
    }
    static bool parse_filename_len_hint(const std::string& fname, size_t& out_len) {
        // Expected format: "<16-hex>_<len>.micache"
        const std::string suffix = ".micache";
        if (fname.size() < suffix.size() + 18 ||
            fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) != 0) {
            return false;
        }
        const size_t dot = fname.size() - suffix.size();
        const size_t us = fname.rfind('_', dot);
        if (us != 16u || us + 1 >= dot) return false;
        for (size_t i = 0; i < 16u; ++i) {
            char c = fname[i];
            const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!is_hex) return false;
        }
        size_t val = 0;
        for (size_t i = us + 1; i < dot; ++i) {
            char c = fname[i];
            if (c < '0' || c > '9') return false;
            if (val > (SIZE_MAX - static_cast<size_t>(c - '0')) / 10u) return false;
            val = val * 10u + static_cast<size_t>(c - '0');
        }
        out_len = val;
        return true;
    }

    static bool cache_file_matches(const std::string& path, uint64_t want_hash,
                                   const std::vector<int>& tokens,
                                   const std::vector<uint64_t>& image_hashes) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.seekg(0, std::ios::end);
        const std::streamoff end_off = ifs.tellg();
        if (end_off < static_cast<std::streamoff>(sizeof(PrefixCacheHeader))) return false;
        const uint64_t fsz = static_cast<uint64_t>(end_off);
        ifs.seekg(0, std::ios::beg);
        PrefixCacheHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs) return false;

        bool is_v2_meta = false, is_aligned16 = false;
        if (!parse_micache_header(hdr, is_v2_meta, is_aligned16)) return false;
        const bool is_v3 = is_micache_v3(hdr);
        if (!image_hashes.empty() && !is_v2_meta) return false;
        if (hdr.model_hash != want_hash || hdr.pos != tokens.size()) return false;

        uint64_t tok_bytes = static_cast<uint64_t>(hdr.pos) * sizeof(int);
        uint64_t cursor = sizeof(PrefixCacheHeader) + tok_bytes;
        if (cursor > fsz) return false;

        std::vector<int> cached_ids(hdr.pos);
        ifs.read(reinterpret_cast<char*>(cached_ids.data()), static_cast<std::streamsize>(tok_bytes));
        if (!ifs) return false;
        if (std::memcmp(cached_ids.data(), tokens.data(), static_cast<size_t>(tok_bytes)) != 0) return false;

        if (is_v2_meta) {
            if (fsz - cursor < sizeof(MultimodalCacheMeta)) return false;
            MultimodalCacheMeta meta{};
            ifs.read(reinterpret_cast<char*>(&meta), sizeof(meta));
            cursor += sizeof(meta);
            if (!ifs || meta.num_images != image_hashes.size()) return false;
            uint64_t img_bytes = static_cast<uint64_t>(meta.num_images) * sizeof(uint64_t);
            if (fsz - cursor < img_bytes) return false;
            if (meta.num_images > 0) {
                std::vector<uint64_t> cached_imgs(meta.num_images);
                ifs.read(reinterpret_cast<char*>(cached_imgs.data()), static_cast<std::streamsize>(img_bytes));
                if (!ifs) return false;
                if (!std::equal(cached_imgs.begin(), cached_imgs.end(), image_hashes.begin())) return false;
            }
            cursor += img_bytes;
        }
        if (is_v3) {
            if (fsz - cursor < sizeof(MicacheV3Ext)) return false;
            MicacheV3Ext ext{};
            ifs.read(reinterpret_cast<char*>(&ext), sizeof(ext));
            cursor += sizeof(ext);
            if (!ifs) return false;
        }
        if (is_aligned16) {
            cursor = micache_align16(cursor);
            if (cursor > fsz) return false;
        }

        return hdr.state_bytes <= (fsz - cursor);
    }
    static uint64_t estimate_checkpoint_bytes(const ModelInfo& info, size_t n_tokens, size_t n_images) {
        // Conservative upper-bound estimate for incoming .micache size so evict_lru frees room BEFORE writing.
        uint64_t hdr_meta = sizeof(PrefixCacheHeader) + sizeof(MultimodalCacheMeta) + sizeof(MicacheV3Ext) +
                            static_cast<uint64_t>(n_tokens) * sizeof(int) +
                            static_cast<uint64_t>(n_images) * sizeof(uint64_t) + 16ull;
        // Fixed recurrent/DFlash overhead (~128 MiB for 48L GDN + 40 MiB DFlash ring) + per-token KV estimate
        uint64_t per_tok_kv = 36ull * 1024ull; // ~36 KiB/tok for Qwen3.8 27B KV8
        if (info.quant_desc.find("KV16") != std::string::npos || info.quant_desc.find("FP16 KV") != std::string::npos) {
            per_tok_kv = 68ull * 1024ull;
        } else if (info.quant_desc.find("KV4") != std::string::npos) {
            per_tok_kv = 20ull * 1024ull;
        }
        if (info.num_layers > 0 && info.num_layers != 64) {
            per_tok_kv = std::max<uint64_t>(4096ull, (per_tok_kv * static_cast<uint64_t>(info.num_layers)) / 64ull);
        }
        const uint64_t fixed_state = (info.num_layers > 0)
            ? (static_cast<uint64_t>(info.num_layers) * 2ull * 1024ull * 1024ull)
            : (128ull * 1024ull * 1024ull);
        return hdr_meta + fixed_state + static_cast<uint64_t>(n_tokens) * per_tok_kv;
    }
    static bool is_tmp_cache_file(const std::filesystem::path& p) {
        if (p.extension() == ".tmp") return true;
        const std::string fn = p.filename().string();
        return fn.find(".micache.tmp") != std::string::npos;
    }

    void reap_stale_tmp(std::chrono::seconds min_age) const {
        if (dir_.empty()) return;
        std::error_code ec;
        const auto now = std::filesystem::file_time_type::clock::now();
        for (const auto& e : std::filesystem::directory_iterator(dir_, ec)) {
            if (!e.is_regular_file(ec)) continue;
            if (!is_tmp_cache_file(e.path())) continue;
            auto mt = e.last_write_time(ec);
            if (ec) { ec.clear(); continue; }
            if (now > mt && (now - mt) >= min_age) {
                std::filesystem::remove(e.path(), ec);
                ec.clear();
            }
        }
    }

    void evict_lru(uint64_t max_bytes, uint64_t incoming_bytes = 0ull) const {
        std::error_code ec;
        const auto now = std::filesystem::file_time_type::clock::now();
        constexpr auto kStaleTmpAge = std::chrono::seconds(60);
        struct Entry { std::filesystem::path p; std::filesystem::file_time_type mtime; uint64_t sz; };
        std::vector<Entry> items;
        uint64_t total = 0;
        for (const auto& e : std::filesystem::directory_iterator(dir_, ec)) {
            if (!e.is_regular_file(ec)) continue;
            uint64_t sz = e.file_size(ec);
            if (ec) { ec.clear(); continue; }
            if (is_tmp_cache_file(e.path())) {
                // Reap stale .micache.tmp orphans (>60s) so crashed saves never leak the 6 GiB cap;
                // count fresh in-flight .tmp files toward the cap without deleting them.
                auto mt = e.last_write_time(ec);
                if (!ec && now > mt && (now - mt) >= kStaleTmpAge) {
                    std::filesystem::remove(e.path(), ec);
                    ec.clear();
                    continue;
                }
                ec.clear();
                total += sz;
                continue;
            }
            if (e.path().extension() != ".micache") continue;
            auto mt = e.last_write_time(ec);
            if (ec) { ec.clear(); continue; }
            items.push_back({e.path(), mt, sz});
            total += sz;
        }
        const uint64_t budget = (incoming_bytes >= max_bytes) ? 0ull : (max_bytes - incoming_bytes);
        // When evicting to make room for an incoming save (`incoming_bytes > 0`), allow clearing all old files
        // so disk usage stays bounded by `max_bytes`; when pruning post-hoc (`incoming_bytes == 0`), keep >= 1 newest.
        const size_t min_keep = (incoming_bytes > 0ull) ? 0u : 1u;
        if (total <= budget || items.size() <= min_keep) return;
        std::sort(items.begin(), items.end(), [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
        for (size_t i = 0; i + min_keep < items.size() && total > budget; ++i) {
            std::filesystem::remove(items[i].p, ec);
            if (!ec) {
                total = (total >= items[i].sz) ? (total - items[i].sz) : 0;
            } else {
                ec.clear();
            }
        }
    }

    std::string dir_;
    uint64_t max_bytes_ = kDefaultMaxBytes;
    mutable std::mutex ckpt_mtx_;
    mutable std::vector<SavedBranchCkpt> saved_ckpts_;
};

} // namespace mi
