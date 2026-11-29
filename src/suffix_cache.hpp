#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mi {

struct SuffixBranch {
    static constexpr int MAX_CONT = 128;
    int cont[MAX_CONT] = {};
    int cont_len = 0;
    int match_len = 0;
    int count = 0;
    bool from_session = false;
    int32_t best_pos = -1; // Arena index of matched anchor (for Patch-Suffix re-anchoring)
};

struct SuffixResult {
    SuffixBranch b[2];
    int n_branches = 0;
};

// Delimiter-Skeleton Patch-Suffix Re-Anchoring candidate.
// When an agentic Edit/Write diverges from an existing file/turn (`A + x_old + B` -> `A + x_new + B`),
// each PatchCandidate supplies:
//   - `bridge_len == 0`: exact post-delimiter re-anchor (`anchor_tok` closed the edit; `suffix` starts immediately after!)
//   - `bridge_len in 1..7`: short masked bridge slot for DFlash-2 bidirectional inpainting before `suffix` (`B`)!
struct PatchCandidate {
    static constexpr int MAX_SUFFIX = 64;
    static constexpr int MAX_BRIDGE = 7;
    int suffix[MAX_SUFFIX] = {};
    int suffix_len = 0;
    int bridge_len = 0;       // 0 = direct post-delimiter re-anchor; 1..7 = DFlash-2 inpaint bridge slots
    int32_t src_pos = -1;     // Re-anchor delimiter position in source arena
    int32_t anchor_pos = -1;  // Pre-edit matched anchor position in source arena
    int delta = 0;            // src_pos - anchor_pos (tokens skipped over x_old)
    int matched_delim = -1;   // Delimiter token at src_pos
    int score = 0;
    bool from_session = false;
};

struct PatchSkeletonResult {
    static constexpr int MAX_CANDS = 3;
    PatchCandidate c[MAX_CANDS];
    int n_cands = 0;
    int32_t pre_edit_anchor_pos = -1;
    int pre_edit_match_len = 0;
    int edit_lag = 0;         // Tokens generated since pre-edit anchor ended
    bool anchor_from_session = false;
};

// Structural delimiter classes for Patch-Suffix re-anchoring.
enum DelimClass : uint8_t {
    DELIM_NONE    = 0,
    DELIM_NEWLINE = 1, // \n, \n\n
    DELIM_BRACE   = 2, // {, }
    DELIM_PAREN   = 3, // (, ), [, ]
    DELIM_SEMI    = 4, // ;
    DELIM_COLON   = 5, // :
    DELIM_COMMA   = 6, // ,
    DELIM_GENERIC = 7, // any other registered structural delimiter
};

// Fast O(1)-insert, <0.02 ms-lookup multi-length (L=3..32) 2-branch wide Suffix Index (up to 128-tok continuations),
// plus session-scoped Delimiter-Skeleton Patch-Suffix Re-Anchoring (up to 3 parallel 32..64-tok B-suffix branches).
// Maintains dual (hash3, hash6) 8-way tables across two arenas:
//   1. Session arena (active prompt + generation + cross-turn history, bounded ring)
//   2. Static repo/corpus arena (indexed once via --suffix-dir, persists across turns, lazily allocated)
// Uses -1 sentinels between turns/files so n-grams never cross document boundaries.
class SuffixCache {
public:
    static constexpr uint32_t SESS_MASK = 262143u;
    static constexpr uint32_t REPO_MASK = 262143u;
    static constexpr size_t MAX_SESSION_TOKENS = 524288u;
    static constexpr size_t KEEP_SESSION_TOKENS = 131072u;
    static constexpr size_t MAX_REPO_TOKENS = 2000000u;

    struct Slot8 {
        int32_t p[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        inline void push(int32_t idx) {
            p[7] = p[6]; p[6] = p[5]; p[5] = p[4]; p[4] = p[3];
            p[3] = p[2]; p[2] = p[1]; p[1] = p[0]; p[0] = idx;
        }
    };

    SuffixCache() : sess_tbl3_(SESS_MASK + 1u), sess_tbl6_(SESS_MASK + 1u) {
        sess_tokens_.reserve(16384);
        sess_delim_pos_.reserve(4096);
    }

    // Register structural delimiter token IDs (e.g. \n, {, }, (, ), ;, :, ,) for Patch-Suffix re-anchoring.
    // Rebuilds the session/repo delimiter position indices so registration can happen before or after ingestion.
    void set_delimiter_tokens(const std::vector<int>& delim_ids, uint8_t cls = DELIM_GENERIC) {
        for (int id : delim_ids) {
            if (id < 0) continue;
            if (static_cast<size_t>(id) >= delim_class_.size()) {
                delim_class_.resize(static_cast<size_t>(id) + 1u, DELIM_NONE);
            }
            delim_class_[static_cast<size_t>(id)] = (cls == DELIM_NONE) ? DELIM_GENERIC : cls;
        }
        has_delims_ = true;
        rebuild_delim_indices();
    }

    void set_delimiter_token(int id, uint8_t cls) {
        if (id < 0) return;
        if (static_cast<size_t>(id) >= delim_class_.size()) {
            delim_class_.resize(static_cast<size_t>(id) + 1u, DELIM_NONE);
        }
        delim_class_[static_cast<size_t>(id)] = cls;
        if (cls != DELIM_NONE) has_delims_ = true;
    }

    // Batch-set full per-token delimiter class table (token_id -> DelimClass) and rebuild indices once.
    void set_delimiter_table(std::vector<uint8_t> table) {
        delim_class_ = std::move(table);
        has_delims_ = false;
        for (uint8_t c : delim_class_) {
            if (c != DELIM_NONE) { has_delims_ = true; break; }
        }
        rebuild_delim_indices();
    }

    void rebuild_delim_indices() {
        sess_delim_pos_.clear();
        repo_delim_pos_.clear();
        if (!has_delims_) return;
        for (int32_t i = 0; i < static_cast<int32_t>(sess_tokens_.size()); ++i) {
            if (delim_of(sess_tokens_[i]) != DELIM_NONE) sess_delim_pos_.push_back(i);
        }
        for (int32_t i = 0; i < static_cast<int32_t>(repo_tokens_.size()); ++i) {
            if (delim_of(repo_tokens_[i]) != DELIM_NONE) repo_delim_pos_.push_back(i);
        }
    }

    inline uint8_t delim_of(int tok) const {
        if (tok < 0 || static_cast<size_t>(tok) >= delim_class_.size()) return DELIM_NONE;
        return delim_class_[static_cast<size_t>(tok)];
    }

    inline bool is_delimiter(int tok) const { return delim_of(tok) != DELIM_NONE; }
    size_t session_token_count() const { return sess_tokens_.size(); }
    size_t session_delim_count() const { return sess_delim_pos_.size(); }
    uint64_t compact_epoch() const { return compact_epoch_; }
    size_t last_compact_drop() const { return last_compact_drop_; }

    static inline uint32_t hash3(int a, int b, int c) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBull;
        h ^= (h >> 33);
        return static_cast<uint32_t>(h);
    }

    static inline uint32_t hash6(int a, int b, int c, int d, int e, int f) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBull;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(e)) * 0x94D049BB133111EBull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(f)) * 0xD6E8FEB86659FD93ull;
        h ^= (h >> 33);
        return static_cast<uint32_t>(h);
    }

    void clear_session() {
        sess_tokens_.clear();
        sess_delim_pos_.clear();
        std::fill(sess_tbl3_.begin(), sess_tbl3_.end(), Slot8{});
        std::fill(sess_tbl6_.begin(), sess_tbl6_.end(), Slot8{});
        ++compact_epoch_;
        last_compact_drop_ = 0;
        indexed_prefix_count_ = 0;
    }

    // Insert turn separator so n-grams never span unrelated prompts while retaining cross-turn memory
    void begin_turn() {
        if (!sess_tokens_.empty() && sess_tokens_.back() != -1) {
            sess_tokens_.push_back(-1);
        }
        if (sess_tokens_.size() >= MAX_SESSION_TOKENS) {
            compact_session();
        }
    }

    void push_session_token(int tok) {
        if (tok < 0) { begin_turn(); return; }
        if (sess_tokens_.size() >= MAX_SESSION_TOKENS) {
            compact_session();
        }
        int32_t idx = static_cast<int32_t>(sess_tokens_.size());
        sess_tokens_.push_back(tok);
        if (has_delims_ && delim_of(tok) != DELIM_NONE) {
            sess_delim_pos_.push_back(idx);
        }
        if (idx >= 2) {
            int t0 = sess_tokens_[idx - 2];
            int t1 = sess_tokens_[idx - 1];
            if (t0 >= 0 && t1 >= 0) {
                sess_tbl3_[hash3(t0, t1, tok) & SESS_MASK].push(idx);
                if (idx >= 5) {
                    int p0 = sess_tokens_[idx - 5];
                    int p1 = sess_tokens_[idx - 4];
                    int p2 = sess_tokens_[idx - 3];
                    if (p0 >= 0 && p1 >= 0 && p2 >= 0) {
                        sess_tbl6_[hash6(p0, p1, p2, t0, t1, tok) & SESS_MASK].push(idx);
                    }
                }
            }
        }
    }

    void push_session_tokens(const int* toks, size_t n) {
        if (!toks || n == 0) return;
        const size_t want = std::min(sess_tokens_.size() + n, MAX_SESSION_TOKENS);
        if (want > sess_tokens_.capacity()) sess_tokens_.reserve(want);
        for (size_t i = 0; i < n; ++i) {
            push_session_token(toks[i]);
        }
    }

    // Deduplicated batch ingestion for restored RAM/disk snapshots: skips re-indexing identical
    // prefixes already present in the current session arena since last clear/compaction!
    bool ingest_restored_prefix(const int* toks, size_t n) {
        if (!toks || n == 0) return false;
        uint64_t h = 14695981039346656037ull ^ static_cast<uint64_t>(n);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
            h *= 1099511628211ull;
        }
        for (size_t k = 0; k < indexed_prefix_count_; ++k) {
            if (indexed_prefixes_[k].len == n && indexed_prefixes_[k].hash == h) {
                return false;
            }
        }
        begin_turn();
        const uint64_t ep_before = compact_epoch_;
        push_session_tokens(toks, n);
        if (compact_epoch_ == ep_before || n <= KEEP_SESSION_TOKENS) {
            if (indexed_prefix_count_ < MAX_INDEXED_PREFIXES) {
                indexed_prefixes_[indexed_prefix_count_++] = {n, h};
            } else {
                indexed_prefixes_[indexed_prefix_cursor_] = {n, h};
                indexed_prefix_cursor_ = (indexed_prefix_cursor_ + 1u) % MAX_INDEXED_PREFIXES;
            }
        }
        return true;
    }

    void add_repo_doc(const int* tokens, int n_tokens) {
        if (!tokens || n_tokens < 4) return;
        if (repo_tokens_.size() >= MAX_REPO_TOKENS) return;
        if (repo_tbl3_.empty()) {
            repo_tbl3_.resize(REPO_MASK + 1u);
            repo_tbl6_.resize(REPO_MASK + 1u);
        }
        if (!repo_tokens_.empty() && repo_tokens_.back() != -1) {
            repo_tokens_.push_back(-1);
        }
        size_t budget = MAX_REPO_TOKENS - repo_tokens_.size();
        int take = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_tokens), budget));
        for (int i = 0; i < take; ++i) {
            int tok = tokens[i];
            int32_t idx = static_cast<int32_t>(repo_tokens_.size());
            repo_tokens_.push_back(tok);
            if (tok >= 0 && has_delims_ && delim_of(tok) != DELIM_NONE) {
                repo_delim_pos_.push_back(idx);
            }
            if (tok >= 0 && idx >= 2) {
                int t0 = repo_tokens_[idx - 2];
                int t1 = repo_tokens_[idx - 1];
                if (t0 >= 0 && t1 >= 0) {
                    repo_tbl3_[hash3(t0, t1, tok) & REPO_MASK].push(idx);
                    if (idx >= 5) {
                        int p0 = repo_tokens_[idx - 5];
                        int p1 = repo_tokens_[idx - 4];
                        int p2 = repo_tokens_[idx - 3];
                        if (p0 >= 0 && p1 >= 0 && p2 >= 0) {
                            repo_tbl6_[hash6(p0, p1, p2, t0, t1, tok) & REPO_MASK].push(idx);
                        }
                    }
                }
            }
        }
    }

    size_t repo_token_count() const { return repo_tokens_.size(); }

    // Lookup longest matching suffixes ending with (..., hist[H-2], hist[H-1], anchor_tok).
    // Returns up to 2 distinct highest-scoring continuation branches (up to SuffixBranch::MAX_CONT tokens each).
    // Optional `cursor_hint` (last accepted arena pos before anchor_tok) directly probes [cursor_hint-8 .. cursor_hint+96]
    // in O(1) even when Slot8 evicted earlier copies of repeated boilerplate, and breaks ties in favor of sequential cursor flow!
    SuffixResult lookup(
        const std::vector<int>& hist,
        int anchor_tok,
        int prefer_first = -1,
        int max_draft = 7,
        int32_t cursor_hint = -1,
        bool cursor_from_sess = true
    ) const {
        SuffixResult res{};
        const int H = static_cast<int>(hist.size());
        if (H < 2 || anchor_tok < 0 || max_draft <= 0) return res;
        const int s1 = hist[H - 1];
        const int s2 = hist[H - 2];
        if (s1 < 0 || s2 < 0) return res;

        const uint32_t h3 = hash3(s2, s1, anchor_tok);
        const bool has_h6 = (H >= 5 && hist[H - 3] >= 0 && hist[H - 4] >= 0 && hist[H - 5] >= 0);
        const uint32_t h6 = has_h6
            ? hash6(hist[H - 5], hist[H - 4], hist[H - 3], s2, s1, anchor_tok)
            : 0u;
        const int lim_draft = std::min(max_draft, SuffixBranch::MAX_CONT);

        struct Cand {
            int next0 = -1;
            int32_t best_pos = -1;
            int cont_len = 0;
            int best_len = 0;
            int best_rank = -1000000;
            int best_cursor_bonus = 0;
            int count = 0;
            bool from_session = false;
            bool best_from_session = false;
            bool best_periodic = false;
            int best_period = 0;
            int score = -1;
        };
        Cand cands[16];
        int nc = 0;

        auto eval_pos = [&](const std::vector<int32_t>& arena, int32_t p, bool is_sess) {
            const int N = static_cast<int>(arena.size());
            const int32_t* a = arena.data();
            if (p < 2 || p >= N || (!is_sess && p + 1 >= N)) return;
            if (a[p] != anchor_tok || a[p - 1] != s1 || a[p - 2] != s2) return;

            // Measure exact longest suffix match length (3..32)
            int mlen = 3;
            int max_back = std::min({32, static_cast<int>(p) + 1, H + 1});
            while (mlen < max_back) {
                int tok_a = a[p - mlen];
                int tok_h = hist[H - mlen];
                if (tok_a < 0 || tok_a != tok_h) break;
                ++mlen;
            }

            // Compute continuation length (up to lim_draft, stopping at sentinel -1)
            int clen = 0;
            int next0 = -1;
            bool is_periodic = false;
            int period = 0;
            if (is_sess && p >= N - 16 && (N - 1 - p) < lim_draft && (mlen >= (N - p) || (N - p) <= 8)) {
                // Exact periodic tail loop (handles periods 1..16 including single-token loops!)
                period = N - p;
                bool ok = true;
                for (int j = 0; j < period; ++j) {
                    int src = p + 1 + j;
                    int nt = (src == N) ? anchor_tok : a[src];
                    if (nt < 0) { ok = false; break; }
                }
                if (ok) {
                    clen = lim_draft;
                    next0 = (p + 1 == N) ? anchor_tok : a[p + 1];
                    is_periodic = true;
                }
            }
            if (!is_periodic) {
                for (int j = 0; j < lim_draft && (p + 1 + j) < N; ++j) {
                    int nt = a[p + 1 + j];
                    if (nt < 0) break;
                    if (j == 0) next0 = nt;
                    ++clen;
                }
            }
            if (clen == 0 || next0 < 0) return;

            // Sequential cursor affinity bonus: keeps multi-function copies/edits locked in forward file order!
            int cursor_bonus = 0;
            if (cursor_hint >= 0 && is_sess == cursor_from_sess) {
                const int32_t exp_p = cursor_hint + 1;
                if (p == exp_p) {
                    cursor_bonus = 60;
                } else if (p >= cursor_hint - 8 && p <= cursor_hint + 96) {
                    const int dist = static_cast<int>(std::abs(p - exp_p));
                    cursor_bonus = std::max(12, 36 - dist / 3);
                }
            }
            const int rank = mlen * 6 + cursor_bonus + (is_sess ? 4 : 0);

            // Merge into candidate list by first continuation token next0
            int slot = -1;
            for (int i = 0; i < nc; ++i) {
                if (cands[i].next0 == next0) { slot = i; break; }
            }
            if (slot < 0 && nc < 16) {
                slot = nc++;
                cands[slot].next0 = next0;
            }
            if (slot >= 0) {
                Cand& c = cands[slot];
                c.count++;
                bool better = (rank > c.best_rank) ||
                              (rank == c.best_rank && mlen > c.best_len) ||
                              (rank == c.best_rank && mlen == c.best_len && clen > c.cont_len);
                if (better) {
                    c.best_len = mlen;
                    c.best_rank = rank;
                    c.best_cursor_bonus = cursor_bonus;
                    c.cont_len = clen;
                    c.best_pos = p;
                    c.best_from_session = is_sess;
                    c.best_periodic = is_periodic;
                    c.best_period = period;
                }
                if (is_sess) c.from_session = true;
            }
        };

        auto probe_arena = [&](const std::vector<int32_t>& arena,
                               const std::vector<Slot8>& tbl3,
                               const std::vector<Slot8>& tbl6,
                               uint32_t mask, bool is_sess) {
            if (arena.empty() || tbl3.empty()) return;
            int32_t seen_pos[32];
            int n_seen = 0;
            auto try_pos = [&](int32_t p) {
                if (p < 2) return;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_pos[s] == p) return;
                }
                if (n_seen < 32) seen_pos[n_seen++] = p;
                eval_pos(arena, p, is_sess);
            };
            // 1. Direct O(1) sequential cursor & local-window probe (immune to Slot8 eviction on repeated code!)
            if (cursor_hint >= 1 && is_sess == cursor_from_sess) {
                const int32_t N = static_cast<int32_t>(arena.size());
                const int32_t* a = arena.data();
                const int32_t exp_p = cursor_hint + 1;
                if (exp_p >= 2 && exp_p < N && a[exp_p] == anchor_tok && a[exp_p - 1] == s1 && a[exp_p - 2] == s2) {
                    try_pos(exp_p);
                }
                // Scan forward up to +96 (never crossing a -1 turn/doc sentinel!) and back -8
                const int32_t fwd_end = std::min<int32_t>(N - 1, cursor_hint + 96);
                for (int32_t p = std::max<int32_t>(2, cursor_hint + 2); p <= fwd_end; ++p) {
                    if (a[p] < 0) break;
                    if (a[p] == anchor_tok && a[p - 1] == s1 && a[p - 2] == s2) {
                        try_pos(p);
                        if (n_seen >= 8) break;
                    }
                }
                const int32_t back_beg = std::max<int32_t>(2, cursor_hint - 8);
                for (int32_t p = std::min<int32_t>(N - 1, cursor_hint); p >= back_beg; --p) {
                    if (a[p] < 0) break;
                    if (a[p] == anchor_tok && a[p - 1] == s1 && a[p - 2] == s2) {
                        try_pos(p);
                    }
                }
            }
            // 2. Global hash-table probe (6-gram + 3-gram)
            auto try_slot = [&](const Slot8& sl) {
                for (int k = 0; k < 8; ++k) {
                    try_pos(sl.p[k]);
                }
            };
            if (has_h6 && !tbl6.empty()) {
                try_slot(tbl6[h6 & mask]);
            }
            try_slot(tbl3[h3 & mask]);
        };

        probe_arena(sess_tokens_, sess_tbl3_, sess_tbl6_, SESS_MASK, true);
        if (!repo_tokens_.empty()) {
            probe_arena(repo_tokens_, repo_tbl3_, repo_tbl6_, REPO_MASK, false);
        }
        if (nc == 0) return res;

        for (int i = 0; i < nc; ++i) {
            Cand& c = cands[i];
            int sc = c.best_len * 6 + c.best_cursor_bonus + (c.from_session ? 4 : 0) + std::min(c.count, 4) * 2
                   + (c.cont_len >= 4 ? 2 : 0) + (c.cont_len >= 16 ? 2 : 0);
            if (prefer_first >= 0 && c.next0 == prefer_first) sc += 20;
            c.score = sc;
        }

        // Pick top-2 distinct branches and materialize continuations only for winners
        int best0 = 0;
        for (int i = 1; i < nc; ++i) {
            if (cands[i].score > cands[best0].score) best0 = i;
        }
        auto fill_branch = [&](SuffixBranch& dst, const Cand& src) {
            const std::vector<int32_t>& arena = src.best_from_session ? sess_tokens_ : repo_tokens_;
            const int N = static_cast<int>(arena.size());
            const int32_t* a = arena.data();
            dst.cont_len = src.cont_len;
            dst.match_len = src.best_len;
            dst.count = src.count;
            dst.from_session = src.from_session;
            dst.best_pos = src.best_pos;
            if (src.best_periodic && src.best_period > 0) {
                for (int j = 0; j < src.cont_len; ++j) {
                    int sidx = src.best_pos + 1 + (j % src.best_period);
                    dst.cont[j] = (sidx == N) ? anchor_tok : a[sidx];
                }
            } else {
                for (int j = 0; j < src.cont_len; ++j) {
                    dst.cont[j] = a[src.best_pos + 1 + j];
                }
            }
        };
        fill_branch(res.b[0], cands[best0]);
        res.n_branches = 1;

        int best1 = -1;
        for (int i = 0; i < nc; ++i) {
            if (i == best0) continue;
            if (best1 < 0 || cands[i].score > cands[best1].score) best1 = i;
        }
        if (best1 >= 0) {
            fill_branch(res.b[1], cands[best1]);
            res.n_branches = 2;
        }
        return res;
    }

    // Delimiter-Skeleton Patch-Suffix Re-Anchoring:
    // When exact suffix matching diverges during an Edit/Write (`A + x_old + B` -> `A + x_new + B`),
    // locates the pre-edit anchor `A` (via `hint_src_pos` or automatic bounded lookback in `hist`),
    // then scans forward within `max_edit_span` tokens (strictly within the same turn/file, never
    // crossing a `-1` sentinel!) using the delimiter index to emit up to 3 parallel re-anchored
    // `B` suffix continuations (`32..64` tokens each):
    //   - `bridge_len == 0`: exact post-delimiter/token re-anchor ready for direct WideDag attachment.
    //   - `bridge_len in 1..7`: short masked bridge slot ready for DFlash-2 bidirectional inpainting.
    PatchSkeletonResult lookup_patch_skeleton(
        const std::vector<int>& hist,
        int anchor_tok,
        int32_t hint_src_pos = -1,
        bool hint_from_session = true,
        int max_suffix = PatchCandidate::MAX_SUFFIX,
        int max_edit_span = 48,
        int max_lookback = 32
    ) const {
        PatchSkeletonResult res{};
        const int H = static_cast<int>(hist.size());
        if (anchor_tok < 0 || max_suffix <= 0 || max_edit_span <= 0) return res;
        const int lim_suffix = std::min(max_suffix, PatchCandidate::MAX_SUFFIX);

        struct AnchorHit {
            int32_t pos = -1;
            int match_len = 0;
            int lag = 0;
            bool is_sess = true;
            int score = -1;
        };
        AnchorHit best_anchor{};

        // 1. Validate caller-supplied pre-edit hint if available
        if (hint_src_pos >= 0) {
            const auto& arena = hint_from_session ? sess_tokens_ : repo_tokens_;
            if (hint_src_pos < static_cast<int32_t>(arena.size()) && arena[hint_src_pos] >= 0) {
                best_anchor.pos = hint_src_pos;
                best_anchor.match_len = 6;
                best_anchor.lag = 0;
                best_anchor.is_sess = hint_from_session;
                best_anchor.score = 1000;
            }
        }

        // 2. Automatic pre-edit anchor discovery by scanning back in `hist` (lag = 0..max_lookback)
        //    Note: virtual full stream is `hist[0..H-1]` followed by `anchor_tok` at index `H`.
        if (best_anchor.pos < 0 && H >= 3) {
            auto stream_at = [&](int idx) -> int {
                if (idx < 0 || idx > H) return -1;
                return (idx == H) ? anchor_tok : hist[idx];
            };

            // Stop lookback if we hit a -1 sentinel in hist
            int effective_lb = std::min(max_lookback, H - 2);
            for (int lag = 0; lag <= effective_lb; ++lag) {
                int end_idx = H - lag;
                if (end_idx < 2) break;
                int t2 = stream_at(end_idx);
                int t1 = stream_at(end_idx - 1);
                int t0 = stream_at(end_idx - 2);
                if (t2 < 0 || t1 < 0 || t0 < 0) break;

                // At lag == 0, we only look for a pre-edit match when caller explicitly asks for
                // re-anchoring right at the divergence boundary (e.g., anchor_tok is the last token of A!).
                const uint32_t h3 = hash3(t0, t1, t2);
                const bool has_h6 = (end_idx >= 5 && stream_at(end_idx - 3) >= 0 &&
                                     stream_at(end_idx - 4) >= 0 && stream_at(end_idx - 5) >= 0);
                const uint32_t h6 = has_h6
                    ? hash6(stream_at(end_idx - 5), stream_at(end_idx - 4), stream_at(end_idx - 3), t0, t1, t2)
                    : 0u;

                auto probe_anchor = [&](const std::vector<int32_t>& arena,
                                        const std::vector<Slot8>& tbl3,
                                        const std::vector<Slot8>& tbl6,
                                        uint32_t mask, bool is_sess) {
                    if (arena.empty() || tbl3.empty()) return;
                    const int N = static_cast<int>(arena.size());
                    const int32_t* a = arena.data();
                    int32_t seen[16];
                    int n_seen = 0;
                    auto eval_p = [&](int32_t p) {
                        if (p < 2 || p + 2 >= N) return;
                        // Ignore trivial self-match at the very end of the active session tail!
                        if (is_sess && p >= N - 1 - lag - 2) return;
                        if (a[p] != t2 || a[p - 1] != t1 || a[p - 2] != t0) return;
                        int mlen = 3;
                        int max_back = std::min({32, static_cast<int>(p) + 1, end_idx + 1});
                        while (mlen < max_back) {
                            int ta = a[p - mlen];
                            int th = stream_at(end_idx - mlen);
                            if (ta < 0 || th < 0 || ta != th) break;
                            ++mlen;
                        }
                        if (mlen < 4 && !(mlen == 3 && (is_delimiter(t0) || is_delimiter(t2)))) return;
                        // Ensure at least 4 non-sentinel tokens exist ahead of p for a meaningful B suffix
                        if (a[p + 1] < 0) return;
                        int sc = mlen * 10 - lag * 2 + (is_sess ? 8 : 0);
                        if (sc > best_anchor.score) {
                            best_anchor.pos = p;
                            best_anchor.match_len = mlen;
                            best_anchor.lag = lag;
                            best_anchor.is_sess = is_sess;
                            best_anchor.score = sc;
                        }
                    };
                    auto try_slot = [&](const Slot8& sl) {
                        for (int k = 0; k < 8; ++k) {
                            int32_t p = sl.p[k];
                            if (p < 2) continue;
                            bool dup = false;
                            for (int s = 0; s < n_seen; ++s) {
                                if (seen[s] == p) { dup = true; break; }
                            }
                            if (dup) continue;
                            if (n_seen < 16) seen[n_seen++] = p;
                            eval_p(p);
                        }
                    };
                    if (has_h6 && !tbl6.empty()) try_slot(tbl6[h6 & mask]);
                    try_slot(tbl3[h3 & mask]);
                };

                probe_anchor(sess_tokens_, sess_tbl3_, sess_tbl6_, SESS_MASK, true);
                if (!repo_tokens_.empty()) {
                    probe_anchor(repo_tokens_, repo_tbl3_, repo_tbl6_, REPO_MASK, false);
                }
                // Early exit once we find a strong recent pre-edit anchor (mlen >= 6 within lag <= 12)
                if (best_anchor.pos >= 0 && best_anchor.match_len >= 6 && lag >= 4) break;
            }
        }

        if (best_anchor.pos < 0) return res;

        res.pre_edit_anchor_pos = best_anchor.pos;
        res.pre_edit_match_len = best_anchor.match_len;
        res.edit_lag = best_anchor.lag;
        res.anchor_from_session = best_anchor.is_sess;

        const std::vector<int32_t>& arena = best_anchor.is_sess ? sess_tokens_ : repo_tokens_;
        const std::vector<int32_t>& dpos  = best_anchor.is_sess ? sess_delim_pos_ : repo_delim_pos_;
        const int N = static_cast<int>(arena.size());
        const int32_t* a = arena.data();

        // Bound forward scan strictly before any -1 turn/document sentinel!
        int32_t scan_end = std::min<int32_t>(best_anchor.pos + max_edit_span, N - 1);
        for (int32_t p = best_anchor.pos + 1; p <= scan_end; ++p) {
            if (a[p] < 0) {
                scan_end = p - 1;
                break;
            }
        }
        if (scan_end <= best_anchor.pos) return res;

        const uint8_t anchor_cls = delim_of(anchor_tok);
        const int prev_tok = (H >= 1) ? hist[H - 1] : -1;

        struct RawCand {
            int32_t reanchor_pos = -1;
            int32_t suffix_start = -1;
            int suffix_len = 0;
            int bridge_len = 0;
            int delta = 0;
            int matched_delim = -1;
            int score = -1000000;
        };
        RawCand raw[32];
        int n_raw = 0;

        auto measure_suffix = [&](int32_t start) -> int {
            int len = 0;
            while (len < lim_suffix && (start + len) < N && a[start + len] >= 0) {
                ++len;
            }
            return len;
        };

        auto consider_pos = [&](int32_t p, bool from_delim_idx) {
            if (p <= best_anchor.pos || p > scan_end) return;
            const int tok_p = a[p];
            if (tok_p < 0) return;
            const int delta = static_cast<int>(p - best_anchor.pos);
            const uint8_t cls_p = delim_of(tok_p);
            const bool exact_tok_match = (tok_p == anchor_tok);
            const bool same_delim_cls  = (anchor_cls != DELIM_NONE && cls_p == anchor_cls);

            auto push_raw = [&](int32_t s_start, int br_len, int sc) {
                int slen = measure_suffix(s_start);
                if (slen < 2) return;
                // Reward long suffix B (32..64 tokens)
                sc += std::min(slen, 64) / 2;
                if (slen >= 32) sc += 12;
                if (n_raw < 32) {
                    raw[n_raw++] = RawCand{p, s_start, slen, br_len, delta, tok_p, sc};
                } else {
                    int worst = 0;
                    for (int i = 1; i < n_raw; ++i) {
                        if (raw[i].score < raw[worst].score) worst = i;
                    }
                    if (sc > raw[worst].score) {
                        raw[worst] = RawCand{p, s_start, slen, br_len, delta, tok_p, sc};
                    }
                }
            };

            // Mode 1: Direct zero-bridge post-delimiter / post-token re-anchor (model already closed x_new!)
            if (best_anchor.lag > 0 && (exact_tok_match || same_delim_cls)) {
                int sc = exact_tok_match ? 120 : 80;
                if (prev_tok >= 0 && p > best_anchor.pos + 1 && a[p - 1] == prev_tok) sc += 35;
                // Prefer delta close to edit_lag (x_old and x_new typically have similar token lengths)
                int diff = std::abs(delta - best_anchor.lag);
                sc -= std::min(diff, 24) * 3;
                if (cls_p == DELIM_NEWLINE || cls_p == DELIM_SEMI || cls_p == DELIM_BRACE) sc += 10;
                push_raw(p + 1, 0, sc);
            }

            // Mode 2: Forward delimiter-skeleton re-anchor with short DFlash-2 inpaint bridge (k = 1..7)
            //         Triggered when diverging at end of A (lag == 0) OR mid-edit before closing delimiter!
            if (from_delim_idx || cls_p != DELIM_NONE) {
                // Estimate remaining bridge length before reaching delimiter `p`
                int rem_delta = delta - best_anchor.lag;
                int est_bridge = (best_anchor.lag == 0)
                    ? std::max(1, delta - 1)
                    : std::max(1, rem_delta);
                if (est_bridge <= PatchCandidate::MAX_BRIDGE + 8) {
                    int br = std::clamp(est_bridge, 1, PatchCandidate::MAX_BRIDGE);
                    int sc = 65;
                    // Favor strong statement/line/block boundaries
                    if (cls_p == DELIM_NEWLINE || cls_p == DELIM_SEMI || cls_p == DELIM_BRACE) {
                        sc += 16;
                    } else if (cls_p == DELIM_PAREN || cls_p == DELIM_COLON || cls_p == DELIM_COMMA) {
                        sc += 10;
                    }
                    // Favor compact, plausible edit spans (1..12 tokens)
                    sc -= std::min(delta, 32) * 2;
                    if (best_anchor.lag > 0 && delta > best_anchor.lag) sc += 8;
                    // Suffix B starts AT `p` (includes the closing delimiter + following code!)
                    push_raw(p, br, sc);
                }
            }
        };

        // Fast path: jump directly to registered delimiters via O(log D) binary search
        if (has_delims_ && !dpos.empty()) {
            auto it = std::upper_bound(dpos.begin(), dpos.end(), best_anchor.pos);
            for (; it != dpos.end() && *it <= scan_end; ++it) {
                consider_pos(*it, true);
            }
        }

        // Also scan forward window for exact `anchor_tok` matches (covers non-delimiter re-anchors
        // AND gracefully handles caches where delimiter tokens were not registered!)
        for (int32_t p = best_anchor.pos + 1; p <= scan_end; ++p) {
            if (a[p] == anchor_tok && delim_of(a[p]) == DELIM_NONE) {
                consider_pos(p, false);
            }
        }

        if (n_raw == 0) return res;

        // Sort descending by score (stable tie-break by smaller delta)
        std::sort(raw, raw + n_raw, [](const RawCand& x, const RawCand& y) {
            return (x.score != y.score) ? (x.score > y.score) : (x.delta < y.delta);
        });

        // Select up to 3 genuinely distinct parallel re-anchored continuations
        for (int i = 0; i < n_raw && res.n_cands < PatchSkeletonResult::MAX_CANDS; ++i) {
            const RawCand& rc = raw[i];
            const int f0 = a[rc.suffix_start];
            const int f1 = (rc.suffix_len >= 2) ? a[rc.suffix_start + 1] : -1;
            bool dup = false;
            for (int j = 0; j < res.n_cands; ++j) {
                const PatchCandidate& ex = res.c[j];
                if (ex.src_pos == rc.reanchor_pos && (ex.bridge_len == 0) == (rc.bridge_len == 0)) {
                    dup = true;
                    break;
                }
                if ((ex.bridge_len == 0) == (rc.bridge_len == 0) &&
                    ex.suffix_len >= 2 && rc.suffix_len >= 2 &&
                    ex.suffix[0] == f0 && ex.suffix[1] == f1) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            PatchCandidate& dst = res.c[res.n_cands++];
            dst.suffix_len = rc.suffix_len;
            dst.bridge_len = rc.bridge_len;
            dst.src_pos = rc.reanchor_pos;
            dst.anchor_pos = best_anchor.pos;
            dst.delta = rc.delta;
            dst.matched_delim = rc.matched_delim;
            dst.score = rc.score;
            dst.from_session = best_anchor.is_sess;
            for (int k = 0; k < rc.suffix_len; ++k) {
                dst.suffix[k] = a[rc.suffix_start + k];
            }
        }
        return res;
    }

private:
    void compact_session() {
        size_t keep = std::min(KEEP_SESSION_TOKENS, sess_tokens_.size());
        size_t drop = sess_tokens_.size() - keep;
        sess_tokens_.erase(sess_tokens_.begin(), sess_tokens_.begin() + static_cast<std::ptrdiff_t>(drop));
        std::fill(sess_tbl3_.begin(), sess_tbl3_.end(), Slot8{});
        std::fill(sess_tbl6_.begin(), sess_tbl6_.end(), Slot8{});
        sess_delim_pos_.clear();
        ++compact_epoch_;
        last_compact_drop_ = drop;
        indexed_prefix_count_ = 0;
        indexed_prefix_cursor_ = 0;
        for (int32_t i = 0; i < static_cast<int32_t>(sess_tokens_.size()); ++i) {
            int t2 = sess_tokens_[i];
            if (has_delims_ && t2 >= 0 && delim_of(t2) != DELIM_NONE) {
                sess_delim_pos_.push_back(i);
            }
            if (i >= 2) {
                int t0 = sess_tokens_[i - 2], t1 = sess_tokens_[i - 1];
                if (t0 >= 0 && t1 >= 0 && t2 >= 0) {
                    sess_tbl3_[hash3(t0, t1, t2) & SESS_MASK].push(i);
                    if (i >= 5) {
                        int p0 = sess_tokens_[i - 5], p1 = sess_tokens_[i - 4], p2 = sess_tokens_[i - 3];
                        if (p0 >= 0 && p1 >= 0 && p2 >= 0) {
                            sess_tbl6_[hash6(p0, p1, p2, t0, t1, t2) & SESS_MASK].push(i);
                        }
                    }
                }
            }
        }
    }

    struct IndexedPrefixSig {
        size_t len = 0;
        uint64_t hash = 0;
    };
    static constexpr size_t MAX_INDEXED_PREFIXES = 8u;
    IndexedPrefixSig indexed_prefixes_[MAX_INDEXED_PREFIXES]{};
    size_t indexed_prefix_count_ = 0;
    size_t indexed_prefix_cursor_ = 0;
    uint64_t compact_epoch_ = 0;
    size_t last_compact_drop_ = 0;

    std::vector<int32_t> sess_tokens_;
    std::vector<int32_t> repo_tokens_;
    std::vector<Slot8> sess_tbl3_;
    std::vector<Slot8> sess_tbl6_;
    std::vector<Slot8> repo_tbl3_;
    std::vector<Slot8> repo_tbl6_;
    std::vector<uint8_t> delim_class_;
    std::vector<int32_t> sess_delim_pos_;
    std::vector<int32_t> repo_delim_pos_;
    bool has_delims_ = false;
};

} // namespace mi
