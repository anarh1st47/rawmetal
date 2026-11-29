#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mi {

struct SuffixBranch {
    static constexpr int MAX_CONT = 128;
    int cont[MAX_CONT]; // Populated for [0..cont_len-1] only (avoids 1 KiB zero-init on misses!)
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

// Bayesian Hierarchical Pitman-Yor Process (HPYP) continuation candidate for neural+suffix fusion.
struct HpypSuffixCand {
    static constexpr int MAX_CONT = 32;
    int tok = -1;
    float prob = 0.0f;          // Pitman-Yor discounted predictive probability (sums to 1 over cands)
    int count = 0;              // Occurrence count across probed matches
    int match_len = 0;          // Longest suffix match length for this continuation
    int32_t best_pos = -1;      // Best arena index for cursor tracking
    bool from_session = false;
    int cont[MAX_CONT];         // Multi-token continuation starting at tok (`cont[0] == tok`)
    int cont_len = 0;
};

struct HpypSuffixDist {
    static constexpr int MAX_CANDS = 8;
    HpypSuffixCand cands[MAX_CANDS];
    int n_cands = 0;
    int best_match_len = 0;
    int total_count = 0;
    bool cursor_locked = false;
    bool from_session = false;
    int32_t best_pos = -1;
};

// Delimiter-Skeleton Patch-Suffix Re-Anchoring candidate.
// When an agentic Edit/Write diverges from an existing file/turn (`A + x_old + B` -> `A + x_new + B`),
// each PatchCandidate supplies:
//   - `bridge_len == 0`: exact post-delimiter re-anchor (`anchor_tok` closed the edit; `suffix` starts immediately after!)
//   - `bridge_len in 1..7`: short masked bridge slot for DFlash-2 bidirectional inpainting before `suffix` (`B`)!
struct PatchCandidate {
    static constexpr int MAX_SUFFIX = 64;
    static constexpr int MAX_BRIDGE = 7;
    int suffix[MAX_SUFFIX]; // Populated for [0..suffix_len-1] only (avoids 768 B zero-init on misses!)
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
    static constexpr size_t KEEP_SESSION_TOKENS = 262144u;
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
        bool added = false;
        for (int id : delim_ids) {
            if (id < 0) continue;
            if (static_cast<size_t>(id) >= delim_class_.size()) {
                delim_class_.resize(static_cast<size_t>(id) + 1u, DELIM_NONE);
            }
            delim_class_[static_cast<size_t>(id)] = (cls == DELIM_NONE) ? DELIM_GENERIC : cls;
            added = true;
        }
        if (added) {
            has_delims_ = true;
            rebuild_delim_indices();
        }
    }

    void set_delimiter_token(int id, uint8_t cls) {
        if (id < 0) return;
        if (static_cast<size_t>(id) >= delim_class_.size()) {
            delim_class_.resize(static_cast<size_t>(id) + 1u, DELIM_NONE);
        }
        delim_class_[static_cast<size_t>(id)] = cls;
        if (cls != DELIM_NONE) {
            has_delims_ = true;
        } else {
            has_delims_ = false;
            for (uint8_t c : delim_class_) {
                if (c != DELIM_NONE) { has_delims_ = true; break; }
            }
        }
        if (!sess_tokens_.empty() || !repo_tokens_.empty()) {
            rebuild_delim_indices();
        }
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
        indexed_prefix_cursor_ = 0;
        indexed_block_count_ = 0;
        indexed_block_cursor_ = 0;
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
        const uint64_t ep_before = compact_epoch_;
        for (size_t i = 0; i < n; ++i) {
            push_session_token(toks[i]);
        }
        // Register complete 4096-token prefix blocks from prefill so subsequent RAM/disk restores skip them!
        if (n >= DEDUP_BLOCK && (compact_epoch_ == ep_before || n <= KEEP_SESSION_TOKENS)) {
            const size_t n_blocks = n / DEDUP_BLOCK;
            for (size_t b = 0; b < n_blocks; ++b) {
                record_indexed_block(hash_block(toks + b * DEDUP_BLOCK, DEDUP_BLOCK));
            }
        }
    }

    // Deduplicated batch ingestion for restored RAM/disk snapshots:
    // Uses both whole-prefix signatures AND 4096-token block deduplication so multi-turn growing
    // prefixes (`P_1 < P_2 < P_3`) index ONLY the unindexed suffix delta (zero O(T*L) duplication!).
    bool ingest_restored_prefix(const int* toks, size_t n) {
        if (!toks || n == 0) return false;
        const uint64_t h = hash_span(toks, n);
        for (size_t k = 0; k < indexed_prefix_count_; ++k) {
            if (indexed_prefixes_[k].len == n && indexed_prefixes_[k].hash == h) {
                return false;
            }
        }

        // Skip leading 4096-token blocks already indexed in the current session epoch!
        const size_t n_blocks = n / DEDUP_BLOCK;
        size_t first_missing = 0;
        while (first_missing < n_blocks) {
            const uint64_t bh = hash_block(toks + first_missing * DEDUP_BLOCK, DEDUP_BLOCK);
            if (!has_indexed_block(bh)) break;
            ++first_missing;
        }
        const size_t start = first_missing * DEDUP_BLOCK;
        if (start >= n) {
            record_indexed_prefix(n, h);
            return false;
        }

        // Include a 6-token overlap across block boundaries so 3-grams & 6-grams stay continuous.
        const size_t push_from = (start >= 6u) ? (start - 6u) : 0u;
        const size_t push_len = n - push_from;
        begin_turn();
        const uint64_t ep_before = compact_epoch_;
        const size_t want = std::min(sess_tokens_.size() + push_len, MAX_SESSION_TOKENS);
        if (want > sess_tokens_.capacity()) sess_tokens_.reserve(want);
        for (size_t i = push_from; i < n; ++i) {
            push_session_token(toks[i]);
        }
        if (compact_epoch_ == ep_before || n <= KEEP_SESSION_TOKENS) {
            for (size_t b = first_missing; b < n_blocks; ++b) {
                record_indexed_block(hash_block(toks + b * DEDUP_BLOCK, DEDUP_BLOCK));
            }
            record_indexed_prefix(n, h);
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
        SuffixResult res; // Avoids 1 KiB cont[] zero-init on misses; scalar metadata is default-initialized.
        const int H = static_cast<int>(hist.size());
        if (H < 2 || anchor_tok < 0 || max_draft <= 0) return res;
        const int s1 = hist[H - 1];
        const int s2 = hist[H - 2];
        if (s1 < 0 || s2 < 0) return res;
        const int lim_draft = std::min(max_draft, SuffixBranch::MAX_CONT);

        // 0. O(1) Sequential Cursor Fast-Path (<0.1 us):
        //    When cursor_hint is locked on a verbatim stream (exp_p = cursor_hint + 1 matches with
        //    mlen >= 16 and >= min(lim_draft, 16) non-sentinel continuation tokens ahead), bypass
        //    all 4 cold 8 MiB hash tables completely!
        if (cursor_hint >= 1) {
            const std::vector<int32_t>& f_arena = cursor_from_sess ? sess_tokens_ : repo_tokens_;
            const int32_t fN = static_cast<int32_t>(f_arena.size());
            const int32_t exp_p = cursor_hint + 1;
            if (exp_p >= 2 && exp_p + 1 < fN) {
                const int32_t* fa = f_arena.data();
                const bool in_periodic_tail =
                    cursor_from_sess && exp_p >= fN - 16 && (fN - 1 - exp_p) < lim_draft;
                if (!in_periodic_tail && fa[cursor_hint] >= 0 &&
                    fa[exp_p] == anchor_tok && fa[exp_p - 1] == s1 && fa[exp_p - 2] == s2) {
                    const int next0 = fa[exp_p + 1];
                    if (next0 >= 0 && (prefer_first < 0 || next0 == prefer_first)) {
                        int mlen = 3;
                        const int max_back = std::min({32, static_cast<int>(exp_p) + 1, H + 1});
                        while (mlen < max_back) {
                            const int tok_a = fa[exp_p - mlen];
                            const int tok_h = hist[H - mlen];
                            if (tok_a < 0 || tok_a != tok_h) break;
                            ++mlen;
                        }
                        if (mlen >= 16) {
                            int clen = 0;
                            while (clen < lim_draft && (exp_p + 1 + clen) < fN) {
                                const int nt = fa[exp_p + 1 + clen];
                                if (nt < 0) break;
                                res.b[0].cont[clen++] = nt;
                            }
                            if (clen >= std::min(lim_draft, 16)) {
                                res.b[0].cont_len = clen;
                                res.b[0].match_len = mlen;
                                res.b[0].count = 1;
                                res.b[0].from_session = cursor_from_sess;
                                res.b[0].best_pos = exp_p;
                                res.n_branches = 1;
                                return res;
                            }
                        }
                    }
                }
            }
        }

        const uint32_t h3 = hash3(s2, s1, anchor_tok);
        const bool has_h6 = (H >= 5 && hist[H - 3] >= 0 && hist[H - 4] >= 0 && hist[H - 5] >= 0);
        const uint32_t h6 = has_h6
            ? hash6(hist[H - 5], hist[H - 4], hist[H - 3], s2, s1, anchor_tok)
            : 0u;
        const int probe_clen_lim = std::min(lim_draft, 16);

        struct Cand {
            int next0 = -1;
            int32_t best_pos = -1;
            int cont_len = 0;
            int best_len = 0;
            int best_rank = -1000000;
            int best_cursor_bonus = 0;
            int best_recency_bonus = 0;
            int count = 0;
            bool from_session = false;
            bool best_from_session = false;
            bool best_periodic = false;
            int best_period = 0;
            int score = -1;
        };
        static constexpr int MAX_CANDS = 32;
        Cand cands[MAX_CANDS];
        int nc = 0;

        auto eval_pos = [&](const std::vector<int32_t>& arena, int32_t p, bool is_sess,
                            int32_t cur_doc_beg, int32_t cur_doc_end) {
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

            // Compute bounded continuation length during probing (<=16; deferred full 128-tok scan
            // happens ONLY in fill_branch for the top-2 winners!).
            int clen = 0;
            int next0 = -1;
            bool is_periodic = false;
            int period = 0;
            // True periodic tail extrapolation: requires at least 2 full verified cycles (mlen >= 2 * period)
            // plus verified tail equivalence (never fabricates 128-tok loops from non-periodic snippets!).
            if (is_sess && p >= N - 16 && (N - 1 - p) < lim_draft) {
                period = N - p;
                if (period >= 1 && mlen >= 2 * period &&
                    a[N - 1] == s1 && (period < 2 || (N >= 2 && a[N - 2] == s2))) {
                    bool ok = true;
                    for (int j = 0; j < period; ++j) {
                        int src = p + 1 + j;
                        int nt = (src == N) ? anchor_tok : a[src];
                        if (nt < 0) { ok = false; break; }
                    }
                    // Verify tail tokens between p and N match hist[H-period..H-1]
                    for (int j = 1; ok && j < period; ++j) {
                        if (H - j < 0 || N - j < 0 || a[N - j] != hist[H - j]) ok = false;
                    }
                    if (ok) {
                        clen = (mlen >= 3 * period) ? lim_draft : std::min(lim_draft, mlen * 2);
                        next0 = (p + 1 == N) ? anchor_tok : a[p + 1];
                        is_periodic = true;
                    }
                }
            }
            if (!is_periodic) {
                for (int j = 0; j < probe_clen_lim && (p + 1 + j) < N; ++j) {
                    int nt = a[p + 1 + j];
                    if (nt < 0) break;
                    if (j == 0) next0 = nt;
                    ++clen;
                }
            }
            if (clen == 0 || next0 < 0) return;

            // Sequential cursor affinity bonus strictly within the sentinel-bounded active document!
            int cursor_bonus = 0;
            if (cur_doc_beg <= cur_doc_end && p >= cur_doc_beg && p <= cur_doc_end) {
                const int32_t exp_p = cursor_hint + 1;
                if (p == exp_p) {
                    cursor_bonus = 60;
                } else {
                    const int dist = static_cast<int>(std::abs(p - exp_p));
                    cursor_bonus = std::max(12, 36 - dist / 3);
                }
            }
            // Mild recency tie-break for fresh session matches (never overrides stronger match_len)
            int recency_bonus = 0;
            if (is_sess) {
                const int age = (N - 1) - static_cast<int>(p);
                if (age < 8192) recency_bonus = 4;
                else if (age < 32768) recency_bonus = 2;
            }
            const int rank = mlen * 6 + cursor_bonus + (is_sess ? 4 : 0) + recency_bonus;

            // Merge into candidate list by first continuation token next0 (with worst-rank eviction when full!)
            int slot = -1;
            for (int i = 0; i < nc; ++i) {
                if (cands[i].next0 == next0) { slot = i; break; }
            }
            if (slot < 0) {
                if (nc < MAX_CANDS) {
                    slot = nc++;
                    cands[slot] = Cand{};
                    cands[slot].next0 = next0;
                } else {
                    int worst = 0;
                    for (int i = 1; i < MAX_CANDS; ++i) {
                        if (cands[i].best_rank < cands[worst].best_rank) worst = i;
                    }
                    if (rank > cands[worst].best_rank) {
                        slot = worst;
                        cands[slot] = Cand{};
                        cands[slot].next0 = next0;
                    }
                }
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
                    c.best_recency_bonus = recency_bonus;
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
            const int32_t N = static_cast<int32_t>(arena.size());
            const int32_t* a = arena.data();

            // Compute sentinel-bounded cursor window [cur_doc_beg .. cur_doc_end] around cursor_hint!
            int32_t cur_doc_beg = 1;
            int32_t cur_doc_end = 0; // empty unless cursor_hint is valid and non-sentinel
            if (cursor_hint >= 1 && cursor_hint < N && is_sess == cursor_from_sess && a[cursor_hint] >= 0) {
                cur_doc_end = cursor_hint;
                const int32_t fwd_lim = std::min<int32_t>(N - 1, cursor_hint + 96);
                for (int32_t p = cursor_hint + 1; p <= fwd_lim; ++p) {
                    if (a[p] < 0) break;
                    cur_doc_end = p;
                }
                cur_doc_beg = cursor_hint;
                const int32_t back_lim = std::max<int32_t>(2, cursor_hint - 8);
                for (int32_t p = cursor_hint - 1; p >= back_lim; --p) {
                    if (a[p] < 0) break;
                    cur_doc_beg = p;
                }
                if (cur_doc_beg < 2) cur_doc_beg = 2;
            }

            static constexpr int MAX_SEEN = 48;
            int32_t seen_pos[MAX_SEEN];
            int n_seen = 0;
            auto try_pos = [&](int32_t p) {
                if (p < 2 || p >= N) return;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_pos[s] == p) return;
                }
                if (n_seen < MAX_SEEN) seen_pos[n_seen++] = p;
                eval_pos(arena, p, is_sess, cur_doc_beg, cur_doc_end);
            };
            // 1. Direct O(1) sequential cursor & local-window probe (strictly within sentinel-bounded document!)
            if (cur_doc_beg <= cur_doc_end) {
                const int32_t exp_p = cursor_hint + 1;
                if (exp_p >= cur_doc_beg && exp_p <= cur_doc_end &&
                    a[exp_p] == anchor_tok && a[exp_p - 1] == s1 && a[exp_p - 2] == s2) {
                    try_pos(exp_p);
                }
                for (int32_t p = std::max<int32_t>(cur_doc_beg, cursor_hint + 2); p <= cur_doc_end; ++p) {
                    if (a[p] == anchor_tok && a[p - 1] == s1 && a[p - 2] == s2) {
                        try_pos(p);
                        if (n_seen >= 8) break;
                    }
                }
                for (int32_t p = std::min<int32_t>(cur_doc_end, cursor_hint); p >= cur_doc_beg; --p) {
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
            int sc = c.best_len * 6 + c.best_cursor_bonus + (c.best_from_session ? 4 : 0)
                   + c.best_recency_bonus + std::min(c.count, 4) * 2
                   + (c.cont_len >= 4 ? 2 : 0) + (c.cont_len >= 16 ? 2 : 0);
            if (prefer_first >= 0 && c.next0 == prefer_first) sc += 20;
            c.score = sc;
        }

        // Pick top-2 distinct branches and defer full <=128-tok scan/copy exclusively to winners
        int best0 = 0;
        for (int i = 1; i < nc; ++i) {
            if (cands[i].score > cands[best0].score) best0 = i;
        }
        auto fill_branch = [&](SuffixBranch& dst, const Cand& src) {
            const std::vector<int32_t>& arena = src.best_from_session ? sess_tokens_ : repo_tokens_;
            const int N = static_cast<int>(arena.size());
            const int32_t* a = arena.data();
            dst.match_len = src.best_len;
            dst.count = src.count;
            dst.from_session = src.best_from_session;
            dst.best_pos = src.best_pos;
            if (src.best_periodic && src.best_period > 0) {
                dst.cont_len = src.cont_len;
                for (int j = 0; j < src.cont_len; ++j) {
                    int sidx = src.best_pos + 1 + (j % src.best_period);
                    dst.cont[j] = (sidx == N) ? anchor_tok : a[sidx];
                }
            } else {
                int actual_len = 0;
                while (actual_len < lim_draft && (src.best_pos + 1 + actual_len) < N) {
                    const int nt = a[src.best_pos + 1 + actual_len];
                    if (nt < 0) break;
                    dst.cont[actual_len++] = nt;
                }
                dst.cont_len = actual_len;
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

    // Bayesian Hierarchical Pitman-Yor Process (HPYP) predictive distribution lookup.
    // Supports BOTH root (d=0, virtual_prefix=nullptr) AND mid-block grafting (d=1..4, virtual_prefix[0..d-1])
    // with ZERO heap allocation! Returns top-K (<=8) continuation candidates with Pitman-Yor discounted
    // probabilities (discount_d = 0.75) and multi-token continuations for exact neural+suffix fusion.
    HpypSuffixDist lookup_hpyp_dist(
        const std::vector<int>& hist,
        int anchor_tok,
        const int* virtual_prefix = nullptr,
        int virtual_prefix_len = 0,
        int32_t cursor_hint = -1,
        bool cursor_from_sess = true,
        int max_cont = 16,
        float discount_d = 0.75f
    ) const {
        HpypSuffixDist res; // Scalar metadata default-initialized; avoids zeroing cont[] on misses
        const int H = static_cast<int>(hist.size());
        const int V = (virtual_prefix && virtual_prefix_len > 0) ? virtual_prefix_len : 0;
        const int L_tot = H + 1 + V;
        if (L_tot < 3 || anchor_tok < 0 || max_cont <= 0) return res;

        auto vtok = [&](int idx) -> int {
            if (idx < 0 || idx >= L_tot) return -1;
            if (idx < H) return hist[idx];
            if (idx == H) return anchor_tok;
            return virtual_prefix[idx - H - 1];
        };

        const int q0 = vtok(L_tot - 1);
        const int q1 = vtok(L_tot - 2);
        const int q2 = vtok(L_tot - 3);
        if (q0 < 0 || q1 < 0 || q2 < 0) return res;

        const int lim_cont = std::min(max_cont, HpypSuffixCand::MAX_CONT);
        const int32_t exp_cursor_p = (cursor_hint >= 1) ? (cursor_hint + 1 + V) : -1;

        // 0. O(1) Sequential Cursor Fast-Path (<0.1 us) for verbatim stream root or mid-block!
        if (cursor_hint >= 1 && exp_cursor_p >= 2) {
            const std::vector<int32_t>& f_arena = cursor_from_sess ? sess_tokens_ : repo_tokens_;
            const int32_t fN = static_cast<int32_t>(f_arena.size());
            if (exp_cursor_p + 1 < fN && cursor_hint < fN) {
                const int32_t* fa = f_arena.data();
                if (fa[cursor_hint] >= 0 && fa[exp_cursor_p] == q0 &&
                    fa[exp_cursor_p - 1] == q1 && fa[exp_cursor_p - 2] == q2) {
                    const int next0 = fa[exp_cursor_p + 1];
                    if (next0 >= 0) {
                        int mlen = 3;
                        const int max_back = std::min({32, static_cast<int>(exp_cursor_p) + 1, L_tot});
                        while (mlen < max_back) {
                            const int tok_a = fa[exp_cursor_p - mlen];
                            const int tok_q = vtok(L_tot - 1 - mlen);
                            if (tok_a < 0 || tok_q < 0 || tok_a != tok_q) break;
                            ++mlen;
                        }
                        if (mlen >= 16) {
                            int clen = 0;
                            while (clen < lim_cont && (exp_cursor_p + 1 + clen) < fN) {
                                const int nt = fa[exp_cursor_p + 1 + clen];
                                if (nt < 0) break;
                                res.cands[0].cont[clen++] = nt;
                            }
                            if (clen >= std::min(lim_cont, 4)) {
                                res.cands[0].tok = next0;
                                res.cands[0].prob = 1.0f;
                                res.cands[0].count = 1;
                                res.cands[0].match_len = mlen;
                                res.cands[0].best_pos = exp_cursor_p;
                                res.cands[0].from_session = cursor_from_sess;
                                res.cands[0].cont_len = clen;
                                res.n_cands = 1;
                                res.best_match_len = mlen;
                                res.total_count = 1;
                                res.cursor_locked = true;
                                res.from_session = cursor_from_sess;
                                res.best_pos = exp_cursor_p;
                                return res;
                            }
                        }
                    }
                }
            }
        }

        const uint32_t h3 = hash3(q2, q1, q0);
        const bool has_h6 = (L_tot >= 6 && vtok(L_tot - 4) >= 0 && vtok(L_tot - 5) >= 0 && vtok(L_tot - 6) >= 0);
        const uint32_t h6 = has_h6
            ? hash6(vtok(L_tot - 6), vtok(L_tot - 5), vtok(L_tot - 4), q2, q1, q0)
            : 0u;

        struct RawHit {
            int next0;
            int mlen;
            int32_t pos;
            bool is_sess;
            bool is_cursor_exact;
        };
        static constexpr int MAX_HITS = 48;
        RawHit hits[MAX_HITS];
        int n_hits = 0;
        int m_max = 0;

        auto probe_hpyp_arena = [&](const std::vector<int32_t>& arena,
                                    const std::vector<Slot8>& tbl3,
                                    const std::vector<Slot8>& tbl6,
                                    uint32_t mask, bool is_sess) {
            if (arena.empty() || tbl3.empty()) return;
            const int32_t N = static_cast<int32_t>(arena.size());
            const int32_t* a = arena.data();

            int32_t cur_doc_beg = 1;
            int32_t cur_doc_end = 0;
            if (cursor_hint >= 1 && cursor_hint < N && is_sess == cursor_from_sess && a[cursor_hint] >= 0) {
                cur_doc_end = cursor_hint;
                const int32_t fwd_lim = std::min<int32_t>(N - 1, cursor_hint + 96 + V);
                for (int32_t p = cursor_hint + 1; p <= fwd_lim; ++p) {
                    if (a[p] < 0) break;
                    cur_doc_end = p;
                }
                cur_doc_beg = cursor_hint;
                const int32_t back_lim = std::max<int32_t>(2, cursor_hint - 8);
                for (int32_t p = cursor_hint - 1; p >= back_lim; --p) {
                    if (a[p] < 0) break;
                    cur_doc_beg = p;
                }
                if (cur_doc_beg < 2) cur_doc_beg = 2;
            }

            static constexpr int MAX_SEEN = 40;
            int32_t seen_pos[MAX_SEEN];
            int n_seen = 0;
            auto try_pos = [&](int32_t p) {
                if (p < 2 || p + 1 >= N || n_hits >= MAX_HITS) return;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_pos[s] == p) return;
                }
                if (n_seen < MAX_SEEN) seen_pos[n_seen++] = p;
                if (a[p] != q0 || a[p - 1] != q1 || a[p - 2] != q2) return;
                const int next0 = a[p + 1];
                if (next0 < 0) return;

                int mlen = 3;
                const int max_back = std::min({32, static_cast<int>(p) + 1, L_tot});
                while (mlen < max_back) {
                    const int tok_a = a[p - mlen];
                    const int tok_q = vtok(L_tot - 1 - mlen);
                    if (tok_a < 0 || tok_q < 0 || tok_a != tok_q) break;
                    ++mlen;
                }
                const bool cur_exact = (cur_doc_beg <= cur_doc_end && p == exp_cursor_p &&
                                        p >= cur_doc_beg && p <= cur_doc_end);
                hits[n_hits++] = RawHit{next0, mlen, p, is_sess, cur_exact};
                if (mlen > m_max) m_max = mlen;
            };

            if (cur_doc_beg <= cur_doc_end && exp_cursor_p >= cur_doc_beg && exp_cursor_p <= cur_doc_end) {
                if (a[exp_cursor_p] == q0 && a[exp_cursor_p - 1] == q1 && a[exp_cursor_p - 2] == q2) {
                    try_pos(exp_cursor_p);
                }
            }
            auto try_slot = [&](const Slot8& sl) {
                for (int k = 0; k < 8; ++k) try_pos(sl.p[k]);
            };
            if (has_h6 && !tbl6.empty()) try_slot(tbl6[h6 & mask]);
            try_slot(tbl3[h3 & mask]);
        };

        probe_hpyp_arena(sess_tokens_, sess_tbl3_, sess_tbl6_, SESS_MASK, true);
        if (!repo_tokens_.empty()) {
            probe_hpyp_arena(repo_tokens_, repo_tbl3_, repo_tbl6_, REPO_MASK, false);
        }
        if (n_hits == 0) return res;

        struct Agg {
            int tok = -1;
            float w_count = 0.0f;
            int raw_count = 0;
            int best_mlen = 0;
            int best_rank = -1000000;
            int32_t best_pos = -1;
            bool best_from_sess = false;
            bool cursor_locked = false;
        };
        static constexpr int MAX_AGG = 32;
        Agg aggs[MAX_AGG];
        int n_agg = 0;

        for (int i = 0; i < n_hits; ++i) {
            const RawHit& h = hits[i];
            const float backoff = std::pow(0.5f, static_cast<float>(std::max(0, m_max - h.mlen)) / 3.0f);
            const float w_hit = ((h.is_cursor_exact && h.mlen >= 6) ? 2.0f : 1.0f) * backoff;
            const int rank = h.mlen * 6 + (h.is_cursor_exact ? 60 : 0) + (h.is_sess ? 4 : 0);

            int slot = -1;
            for (int j = 0; j < n_agg; ++j) {
                if (aggs[j].tok == h.next0) { slot = j; break; }
            }
            if (slot < 0) {
                if (n_agg < MAX_AGG) {
                    slot = n_agg++;
                    aggs[slot] = Agg{};
                    aggs[slot].tok = h.next0;
                } else {
                    continue;
                }
            }
            Agg& a = aggs[slot];
            a.w_count += w_hit;
            a.raw_count += 1;
            if (h.is_cursor_exact && h.mlen >= 6) a.cursor_locked = true;
            if (rank > a.best_rank || (rank == a.best_rank && h.mlen > a.best_mlen)) {
                a.best_rank = rank;
                a.best_mlen = h.mlen;
                a.best_pos = h.pos;
                a.best_from_sess = h.is_sess;
            }
        }

        std::sort(aggs, aggs + n_agg, [](const Agg& x, const Agg& y) {
            if (x.w_count != y.w_count) return x.w_count > y.w_count;
            if (x.best_mlen != y.best_mlen) return x.best_mlen > y.best_mlen;
            return x.raw_count > y.raw_count;
        });

        const int K = std::min(n_agg, HpypSuffixDist::MAX_CANDS);
        const float d_py = std::clamp(discount_d, 0.0f, 0.95f);
        float tot_c = 0.0f;
        float tot_disc = 0.0f;
        float base_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            tot_c += aggs[k].w_count;
            tot_disc += std::min(aggs[k].w_count, d_py);
            base_sum += 1.0f + 0.25f * static_cast<float>(aggs[k].best_mlen);
        }
        if (tot_c <= 1e-12f || base_sum <= 1e-12f) return res;

        float prob_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const Agg& ag = aggs[k];
            const float g0 = (1.0f + 0.25f * static_cast<float>(ag.best_mlen)) / base_sum;
            const float disc_k = std::min(ag.w_count, d_py);
            const float pk = ((ag.w_count - disc_k) + tot_disc * g0) / tot_c;
            HpypSuffixCand& dst = res.cands[k];
            dst.tok = ag.tok;
            dst.prob = std::max(pk, 1e-6f);
            dst.count = ag.raw_count;
            dst.match_len = ag.best_mlen;
            dst.best_pos = ag.best_pos;
            dst.from_session = ag.best_from_sess;
            prob_sum += dst.prob;

            const std::vector<int32_t>& arena = ag.best_from_sess ? sess_tokens_ : repo_tokens_;
            const int N = static_cast<int>(arena.size());
            const int32_t* a = arena.data();
            int clen = 0;
            while (clen < lim_cont && (ag.best_pos + 1 + clen) < N) {
                const int nt = a[ag.best_pos + 1 + clen];
                if (nt < 0) break;
                dst.cont[clen++] = nt;
            }
            dst.cont_len = clen;
        }
        for (int k = 0; k < K; ++k) {
            res.cands[k].prob /= prob_sum;
        }

        res.n_cands = K;
        res.best_match_len = m_max;
        res.total_count = n_hits;
        res.cursor_locked = aggs[0].cursor_locked;
        res.from_session = res.cands[0].from_session;
        res.best_pos = res.cands[0].best_pos;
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
        PatchSkeletonResult res; // Avoids 768 B suffix[] zero-init on misses; scalar metadata default-initialized.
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

        auto stream_at = [&](int idx) -> int {
            if (idx < 0 || idx > H) return -1;
            return (idx == H) ? anchor_tok : hist[idx];
        };
        const int effective_lb = (H >= 3) ? std::min(max_lookback, H - 2) : 0;

        // 1. Validate caller-supplied pre-edit hint by verifying true (lag, match_len) in a local
        //    sentinel-bounded neighborhood of hint_src_pos (never hardcode lag=0, match_len=6!).
        if (hint_src_pos >= 2 && H >= 3) {
            const auto& arena = hint_from_session ? sess_tokens_ : repo_tokens_;
            const int32_t N = static_cast<int32_t>(arena.size());
            if (hint_src_pos < N && arena[hint_src_pos] >= 0) {
                const int32_t* a = arena.data();
                int32_t win_beg = hint_src_pos;
                const int32_t min_p = std::max<int32_t>(2, hint_src_pos - effective_lb - 8);
                for (int32_t p = hint_src_pos - 1; p >= min_p; --p) {
                    if (a[p] < 0) break;
                    win_beg = p;
                }
                int32_t win_end = hint_src_pos;
                const int32_t max_p = std::min<int32_t>(N - 2, hint_src_pos + 8);
                for (int32_t p = hint_src_pos + 1; p <= max_p; ++p) {
                    if (a[p] < 0) break;
                    win_end = p;
                }

                auto check_hint_lag = [&](int lag) {
                    const int end_idx = H - lag;
                    if (end_idx < 2) return;
                    const int t2 = stream_at(end_idx);
                    const int t1 = stream_at(end_idx - 1);
                    const int t0 = stream_at(end_idx - 2);
                    if (t2 < 0 || t1 < 0 || t0 < 0) return;
                    for (int32_t p = win_end; p >= win_beg; --p) {
                        if (hint_from_session && p >= N - 1 - lag - 2) continue;
                        if (a[p] != t2 || a[p - 1] != t1 || a[p - 2] != t0 || a[p + 1] < 0) continue;
                        int mlen = 3;
                        int max_back = std::min({32, static_cast<int>(p) + 1, end_idx + 1});
                        while (mlen < max_back) {
                            int ta = a[p - mlen];
                            int th = stream_at(end_idx - mlen);
                            if (ta < 0 || th < 0 || ta != th) break;
                            ++mlen;
                        }
                        if (mlen < 4) continue;
                        int sc = mlen * 10 - lag * 2 + (hint_from_session ? 8 : 0);
                        if (sc > best_anchor.score) {
                            best_anchor = AnchorHit{p, mlen, lag, hint_from_session, sc};
                        }
                    }
                };
                for (int lag = 1; lag <= effective_lb; ++lag) {
                    if (stream_at(H - lag) < 0) break;
                    check_hint_lag(lag);
                    if (best_anchor.pos >= 0 && best_anchor.match_len >= 12 && lag >= best_anchor.lag + 4) break;
                }
                if (best_anchor.pos < 0) {
                    check_hint_lag(0);
                }
            }
        }

        // 2. Automatic pre-edit anchor discovery by scanning back in `hist`!
        //    Scan lag = 1..effective_lb FIRST so spurious lag=0 matches in x_new never hijack Mode 1;
        //    only fall back to lag = 0 if no strong lag >= 1 pre-edit anchor was found.
        if (best_anchor.pos < 0 && H >= 3) {
            auto scan_lag = [&](int lag) -> bool {
                int end_idx = H - lag;
                if (end_idx < 2) return false;
                int t2 = stream_at(end_idx);
                int t1 = stream_at(end_idx - 1);
                int t0 = stream_at(end_idx - 2);
                if (t2 < 0 || t1 < 0 || t0 < 0) return false;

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
                        // Ensure at least 1 non-sentinel token exists ahead of p for a meaningful B suffix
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
                return true;
            };

            for (int lag = 1; lag <= effective_lb; ++lag) {
                if (!scan_lag(lag)) break;
                // Only early-exit after finding a strong pre-edit anchor (mlen >= 12) and checking >= 4 extra steps!
                if (best_anchor.pos >= 0 && best_anchor.lag >= 1 && best_anchor.match_len >= 12 &&
                    lag >= best_anchor.lag + 4) {
                    break;
                }
            }
            if (best_anchor.pos < 0 || best_anchor.match_len < 6) {
                scan_lag(0);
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

            // Mode 2: Forward delimiter-skeleton re-anchor with short DFlash-2 inpaint bridge (k = 1..7).
            // Strictly requires an UPCOMING delimiter (rem_delta >= 1 when lag > 0; delta >= 2 when lag == 0)
            // and exact fit within MAX_BRIDGE (never clamps already-passed delimiters to br=1 or 8..15 to 7!).
            if (from_delim_idx || cls_p != DELIM_NONE) {
                const int est_bridge = (best_anchor.lag == 0)
                    ? (delta - 1)
                    : (delta - best_anchor.lag);
                if (est_bridge >= 1 && est_bridge <= PatchCandidate::MAX_BRIDGE) {
                    const int br = est_bridge;
                    int sc = 65;
                    // Favor strong statement/line/block boundaries
                    if (cls_p == DELIM_NEWLINE || cls_p == DELIM_SEMI || cls_p == DELIM_BRACE) {
                        sc += 16;
                    } else if (cls_p == DELIM_PAREN || cls_p == DELIM_COLON || cls_p == DELIM_COMMA) {
                        sc += 10;
                    }
                    // Score by short remaining bridge length + mild span preference
                    sc -= br * 4;
                    sc -= std::min(delta, 48) / 2;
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

        // Sort descending by score (tie-break by smaller bridge_len, closer delta to lag, then smaller delta)
        const int anchor_lag = best_anchor.lag;
        std::sort(raw, raw + n_raw, [anchor_lag](const RawCand& x, const RawCand& y) {
            if (x.score != y.score) return x.score > y.score;
            if (x.bridge_len != y.bridge_len) return x.bridge_len < y.bridge_len;
            const int dx = std::abs(x.delta - anchor_lag);
            const int dy = std::abs(y.delta - anchor_lag);
            if (dx != dy) return dx < dy;
            return x.delta < y.delta;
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
    static constexpr size_t DEDUP_BLOCK = 4096u;
    static constexpr size_t MAX_INDEXED_BLOCKS = 128u;

    static inline uint64_t hash_span(const int* toks, size_t n) {
        uint64_t h = 14695981039346656037ull ^ static_cast<uint64_t>(n);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
            h *= 1099511628211ull;
        }
        return h;
    }

    static inline uint64_t hash_block(const int* toks, size_t n) {
        uint64_t h = 0xCBF29CE484222325ull ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
            h *= 1099511628211ull;
        }
        return h;
    }

    bool has_indexed_block(uint64_t bh) const {
        for (size_t i = 0; i < indexed_block_count_; ++i) {
            if (indexed_blocks_[i] == bh) return true;
        }
        return false;
    }

    void record_indexed_block(uint64_t bh) {
        if (has_indexed_block(bh)) return;
        if (indexed_block_count_ < MAX_INDEXED_BLOCKS) {
            indexed_blocks_[indexed_block_count_++] = bh;
        } else {
            indexed_blocks_[indexed_block_cursor_] = bh;
            indexed_block_cursor_ = (indexed_block_cursor_ + 1u) % MAX_INDEXED_BLOCKS;
        }
    }

    void record_indexed_prefix(size_t len, uint64_t h) {
        if (indexed_prefix_count_ < MAX_INDEXED_PREFIXES) {
            indexed_prefixes_[indexed_prefix_count_++] = {len, h};
        } else {
            indexed_prefixes_[indexed_prefix_cursor_] = {len, h};
            indexed_prefix_cursor_ = (indexed_prefix_cursor_ + 1u) % MAX_INDEXED_PREFIXES;
        }
    }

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
        indexed_block_count_ = 0;
        indexed_block_cursor_ = 0;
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
    uint64_t indexed_blocks_[MAX_INDEXED_BLOCKS]{};
    size_t indexed_block_count_ = 0;
    size_t indexed_block_cursor_ = 0;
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
