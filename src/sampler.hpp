#pragma once

#include "rawmetal_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace mi {

// ============================================================================
// Stateless Philox-4x32-10 Per-Position Gumbel-Clock
// ============================================================================
// Returns exact 52-bit midpoint uniform double U in [2^-53, 1 - 2^-53], strictly away from 0 and 1.
inline double philox4x32_10_u53(uint32_t token_id, uint64_t seq_pos, uint64_t seed) noexcept {
    uint32_t c0 = token_id;
    uint32_t c1 = static_cast<uint32_t>(seq_pos & 0xFFFFFFFFull);
    uint32_t c2 = static_cast<uint32_t>(seq_pos >> 32u);
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);
    constexpr uint64_t M0 = 0xD2511F53ull;
    constexpr uint64_t M1 = 0xCD9E8D57ull;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = M0 * static_cast<uint64_t>(c0);
        const uint64_t p1 = M1 * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    // 52-bit uniform integer + 0.5 produces exact 53-bit binary64 midpoints in [2^-53, 1 - 2^-53]:
    // zero IEEE-754 rounding collision and strictly bounded away from 0.0 and 1.0.
    const uint64_t u52 =
        ((static_cast<uint64_t>(c0) << 20u) ^ (static_cast<uint64_t>(c1) >> 12u)) &
        ((1ull << 52u) - 1ull);
    return (static_cast<double>(u52) + 0.5) * (1.0 / 4503599627370496.0);
}

// Stateless standard Gumbel(0, 1) draw keyed by (token_id, seq_pos, seed).
inline double philox_gumbel_clock(uint32_t token_id, uint64_t seq_pos, uint64_t seed) noexcept {
    const double u = philox4x32_10_u53(token_id, seq_pos, seed);
    return -std::log(-std::log(u));
}

struct SamplerConfig {
    float temperature = 0.0f;      // 0.0 = greedy
    int   top_k = 40;
    float top_p = 0.95f;
    float presence_penalty = 0.0f;
    float repeat_penalty = 1.0f;
    uint64_t seed = 42;
};

struct DraftDist {
    uint32_t count;
    uint32_t sampled_id;
    float    sampled_q;
    float    q_top1;
    uint32_t alt_id[3];
    uint32_t alt_count;
    LogitCand cands[256];
};
static_assert(sizeof(DraftDist) == 2080u, "DraftDist ABI must remain 2080 bytes");

// Exact Canonical 2-Draft Without-Replacement Optimal Transport (CanOT-2) marginal solution.
struct CanOt2Marginal {
    static constexpr uint32_t MAX_SUPP = 256u;
    uint32_t count = 0;
    int      ids[MAX_SUPP];
    double   w[MAX_SUPP];      // Strictly positive selection weights w(u) > 0
    double   q_is[MAX_SUPP];   // Exact induced marginal q_IS(u) = sum_{v!=u} P_pair(u,v) * w(u)/(w(u)+w(v))
    double   total_q = 0.0;    // Unnormalized positive mass of q over valid support
    bool     valid = false;    // True iff >= 2 distinct positive support tokens with 1 - q(u) > 1e-12

    inline int find_index(int tok) const noexcept {
        // ids[0..count-1] are sorted ascending -> O(log K) binary search
        uint32_t lo = 0u, hi = count;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (ids[mid] < tok) lo = mid + 1u;
            else hi = mid;
        }
        return (lo < count && ids[lo] == tok) ? static_cast<int>(lo) : -1;
    }

    inline double lookup_q_is(int tok) const noexcept {
        const int idx = find_index(tok);
        return (idx >= 0) ? q_is[idx] : 0.0;
    }
};

// Result of exact Sun et al. (2024) Algorithm 2 linear Block Verification.
struct LinearBlockVerifyResult {
    int  accepted_count = 0;      // Number of accepted draft tokens in [0..K]
    int  bonus_token = 0;         // Exact target bonus token at position `accepted_count`
    bool stopped_at_eos = false;  // True iff an accepted draft token or bonus was EOS
};

// Online per-depth draft inverse-temperature calibrator beta_d^* in [0.70, 1.35].
// Performs mirror/subgradient ascent maximizing exact acceptance alpha_d(beta) = sum_v min(p_d(v), q_{d,beta}(v))
// with zero extra GPU compute (<0.5 us/depth on CPU).
struct OnlineTempCalibrator {
    static constexpr int MAX_DEPTH = 16;
    float beta[MAX_DEPTH];
    float min_beta = 0.70f;
    float max_beta = 1.35f;

    OnlineTempCalibrator() { reset(); }

    void reset(float init_beta = 1.0f) {
        const float b = std::clamp(init_beta, min_beta, max_beta);
        for (int d = 0; d < MAX_DEPTH; ++d) beta[d] = b;
    }

    inline float get(int depth) const noexcept {
        if (depth < 0) return 1.0f;
        return beta[depth < MAX_DEPTH ? depth : (MAX_DEPTH - 1)];
    }

    // Apply q_beta(v) proportional to q(v)^beta over merged positive support of `q_in`.
    // Note: if beta != 1.0, caller should resample `sampled_id` from `q_out` (or pass reuse_sampled=false).
    static void apply_beta_rescaling(const DraftDist& q_in, float b, DraftDist& q_out) {
        q_out = q_in;
        const uint32_t qn = (q_in.count <= 256u) ? q_in.count : 256u;
        if (qn == 0u || std::fabs(b - 1.0f) < 1e-4f) return;

        struct Entry { int id; double w; };
        Entry tmp[256];
        uint32_t n = 0u;
        for (uint32_t i = 0; i < qn; ++i) {
            const double v = static_cast<double>(q_in.cands[i].val);
            const int id = static_cast<int>(q_in.cands[i].id);
            if (id < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
            tmp[n++] = Entry{id, v};
        }
        if (n == 0u) return;

        std::sort(tmp, tmp + n, [](const Entry& a, const Entry& c) { return a.id < c.id; });
        uint32_t m = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
            else tmp[m++] = tmp[i];
        }

        double max_log = -1e300;
        double log_w[256];
        const double bd = static_cast<double>(b);
        for (uint32_t i = 0; i < m; ++i) {
            log_w[i] = bd * std::log(std::max(tmp[i].w, 1e-30));
            if (log_w[i] > max_log) max_log = log_w[i];
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            tmp[i].w = std::exp(log_w[i] - max_log);
            sum += tmp[i].w;
        }
        if (!(sum > 0.0)) return;
        const double inv = 1.0 / sum;
        for (uint32_t i = 0; i < m; ++i) tmp[i].w *= inv;

        std::sort(tmp, tmp + m, [](const Entry& a, const Entry& c) { return a.w > c.w; });
        q_out.count = m;
        q_out.q_top1 = static_cast<float>(tmp[0].w);
        q_out.alt_count = 0u;
        for (uint32_t i = 0; i < m; ++i) {
            q_out.cands[i] = LogitCand{static_cast<float>(tmp[i].w), static_cast<uint32_t>(tmp[i].id)};
            if (i > 0u && q_out.alt_count < 3u) {
                q_out.alt_id[q_out.alt_count++] = static_cast<uint32_t>(tmp[i].id);
            }
            if (tmp[i].id == static_cast<int>(q_out.sampled_id)) {
                q_out.sampled_q = static_cast<float>(tmp[i].w);
            }
        }
    }

    // Exact subgradient ascent step on acceptance alpha_d(beta) = sum_v min(p_d(v), q_{d,beta}(v)).
    void update_depth(
        int depth,
        const int* p_ids,
        const double* p_vals,
        size_t p_n,
        const DraftDist& q_raw,
        float lr = 0.04f
    ) {
        if (depth < 0 || depth >= MAX_DEPTH || !p_ids || !p_vals || p_n == 0u) return;
        const uint32_t qn = (q_raw.count <= 256u) ? q_raw.count : 256u;
        if (qn < 2u) return;

        struct Entry { int id; double w; };
        Entry tmp[256];
        uint32_t n = 0u;
        double q_sum = 0.0;
        for (uint32_t i = 0; i < qn; ++i) {
            const double v = static_cast<double>(q_raw.cands[i].val);
            const int id = static_cast<int>(q_raw.cands[i].id);
            if (id < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
            tmp[n++] = Entry{id, v};
            q_sum += v;
        }
        if (n < 2u || !(q_sum > 0.0)) return;
        std::sort(tmp, tmp + n, [](const Entry& a, const Entry& c) { return a.id < c.id; });
        uint32_t m = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
            else tmp[m++] = tmp[i];
        }
        if (m < 2u) return;

        const double bd = static_cast<double>(beta[depth]);
        double l_raw[256];
        double qb[256];
        double max_bl = -1e300;
        for (uint32_t i = 0; i < m; ++i) {
            l_raw[i] = std::log(std::max(tmp[i].w / q_sum, 1e-12));
            const double bl = bd * l_raw[i];
            if (bl > max_bl) max_bl = bl;
        }
        double z = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            qb[i] = std::exp(bd * l_raw[i] - max_bl);
            z += qb[i];
        }
        if (!(z > 0.0)) return;
        const double inv_z = 1.0 / z;
        double mean_l = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            qb[i] *= inv_z;
            mean_l += qb[i] * l_raw[i];
        }

        auto lookup_p = [&](int tok) -> double {
            for (size_t j = 0; j < p_n; ++j) {
                if (p_ids[j] == tok) return p_vals[j];
            }
            return 0.0;
        };

        double grad = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
            if (qb[i] < lookup_p(tmp[i].id)) {
                grad += qb[i] * (l_raw[i] - mean_l);
            }
        }
        // Clamp per-step shift for stability under stochastic target draws
        const float step = std::clamp(lr * static_cast<float>(grad), -0.05f, 0.05f);
        beta[depth] = std::clamp(beta[depth] + step, min_beta, max_beta);
    }
};

class Sampler {
public:
    explicit Sampler(SamplerConfig cfg = {});

    void reset(uint64_t seed = 42);
    void observe(int token);
    int sample(const float* logits, int vocab_size);

    // Sample from GPU-compacted candidates (fallback to full logits if cand_cnt > max_cands)
    int sample_from_cands(const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
                          const float* full_logits, int vocab_size);

    // Exact Leviathan speculative rejection sampling for a sampled draft distribution q(x).
    // Accepts `draft_tok` with probability min(1, p(draft_tok) / q(draft_tok));
    // otherwise samples from exact residual distribution norm(max(0, p(y) - q(y))).
    // Uses GPU-compacted target candidates when cand_cnt <= max_cands.
    int sample_or_accept_draft_dist(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        int draft_tok, const DraftDist* draft_dist, bool& accepted
    );

    // Exact SpecInfer Theorem 1 multi-child tree verification.
    // Tests child_toks[0] against q0 = child0_dist (or delta if nullptr), then tests distinct
    // backup children child_toks[1..num_children-1] sequentially against exact residual p'(x).
    // Returns chosen_child in [0..num_children-1] if accepted, or -1 if all rejected (bonus token returned).
    int verify_tree_node_dist(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        const int* child_toks, int num_children,
        const DraftDist* child0_dist, int& chosen_child
    );

    // Stateless Philox-4x32-10 Gumbel-Clock draw over sparse filtered support (|S| <= top_k).
    // Lossless coupled target draw keyed by seq_pos for counterfactual branch verification.
    int sample_gumbel_clock(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        uint64_t seq_pos
    );

    // Sample from conditional draft distribution q(. | not in excluded[0..num_excluded-1]).
    // Used for Kantorovich Negative Coupling (excluding deterministic siblings S).
    // If reuse_sampled_if_disjoint is true and q.sampled_id is not in excluded (and has positive mass in q),
    // retains q.sampled_id (exact rejection-resampling onto V \ excluded -> exact conditional marginal).
    // Returns sampled token id, or -1 if remaining mass in q \ excluded <= 1e-6.
    int sample_draft_conditional(
        const DraftDist& q,
        const int* excluded, int num_excluded,
        float& out_q_cond,
        bool reuse_sampled_if_disjoint = false
    );

    // Kantorovich-Hybrid KH-K proposal generator for width K >= 1 on `DraftDist q`.
    // Selects up to K-1 distinct deterministic modes S (optional extra_det_toks first, then top modes of q)
    // plus 1 residual stochastic branch X_K ~ q(. | not in S) (reusing q.sampled_id when disjoint).
    // Verified with verify_tree_node_kantorovich() -> exact acceptance
    //   sum_{s in S} p(s) + sum_{v not in S} min(p(v), q(v)/(1 - sum_{s in S} q(s))), 0.0000 bias.
    void prepare_kh_proposals(
        const DraftDist& q,
        int width_k,
        const int* extra_det_toks, int num_extra_det,
        int* out_det_toks, int& out_num_det,
        int& out_stoch_tok, float& out_stoch_q,
        bool& out_stoch_reused_sampled,
        bool reuse_sampled_if_disjoint = true
    );

    // Exact lossless Kantorovich Negative Coupling verifier.
    // Combines child_toks[0] drawn from q_{\setminus S} = q_1(. | not in S) with deterministic children
    // S = {child_toks[1..num_children-1]}.
    // Exact acceptance alpha = sum_{s in S} p(s) + sum_{v not in S} min(p(v), q_1(v)/(1 - sum_{s in S} q_1(s))),
    // strictly dominating standard SpecInfer with zero statistical bias.
    int verify_tree_node_kantorovich(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        const int* child_toks, int num_children,
        const DraftDist* draft_dist, int& chosen_child
    );

    // Canonical 2-Draft Without-Replacement Optimal Transport (CanOT-2) proposal generator.
    // Draws ordered WoR pair (X_1, X_2) from q(. | not in excluded): X_1 ~ q_{\setminus S},
    // then X_2 ~ q_{\setminus (S U {X_1})}. Reuses q.sampled_id for X_1 iff reuse_sampled_for_x1 is true
    // and q.sampled_id is valid and disjoint from excluded.
    // Returns true iff 2 distinct positive-mass proposals were drawn; returns false on degenerate support (<2).
    bool prepare_canot2_proposals(
        const DraftDist& q,
        int& out_x1,
        int& out_x2,
        float& out_q1,
        float& out_q2_cond,
        const int* excluded = nullptr,
        int num_excluded = 0,
        bool reuse_sampled_for_x1 = true
    );

    // Exact Canonical 2-Draft WoR-OT fixed-point solver (< 2 us for |S| <= 32).
    // Computes positive selection weights w(u) via 10 Sinkhorn-ratio steps and evaluates the EXACT
    // closed-form induced marginal q_IS(u) from the final w (0.0000 bias even if unconverged!).
    static void solve_canot2_marginal(
        const int* p_ids,
        const double* p_vals,
        size_t p_keep,
        const DraftDist& q,
        CanOt2Marginal& out,
        const int* excluded = nullptr,
        int num_excluded = 0,
        int max_iters = 10
    );

    // Exact lossless CanOT-2 single-node verifier.
    // Expects child_toks[0..1] to be the WoR pair (X_1, X_2) from draft_dist(. | not in S)
    // and optional child_toks[2..num_children-1] to be deterministic siblings S.
    // Returns chosen_child in [0..num_children-1] if accepted, or -1 if rejected (exact bonus returned).
    int verify_tree_node_canot2(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        const int* child_toks, int num_children,
        const DraftDist* draft_dist, int& chosen_child
    );

    // Exact Sun et al. (2024) Algorithm 2 Linear Block Verification for a depth-K chain.
    // Recovers downstream acceptance surplus whenever p_j(x_j)/q_j(x_j) > 1 rescues an earlier b_i < 1.
    // Strictly 100% lossless (0.0000 bias) and EOS/penalty-exact.
    LinearBlockVerifyResult verify_linear_block(
        int K,
        const int* draft_toks,
        const DraftDist* draft_dists,
        const float* const* logits_rows,
        int vocab_size,
        const LogitCand* const* gpu_cands_rows = nullptr,
        const uint32_t* gpu_cand_counts = nullptr,
        uint32_t max_cands = 0,
        bool observe_tokens = false,
        int eos_token_id = -1
    );

    // Extract filtered target distribution (respecting temperature, top-k, top-p, and active penalties)
    // into caller-supplied vectors (reused across calls to avoid heap allocation).
    // Returns keep count; out_probs sum identically to 1.0.
    size_t extract_target_distribution(
        const LogitCand* gpu_cands, uint32_t cand_cnt, uint32_t max_cands,
        const float* full_logits, int vocab_size,
        std::vector<int>& out_ids,
        std::vector<double>& out_probs
    );

    // Sample a token from an already-extracted normalized distribution (ids[0..n-1], probs[0..n-1]).
    int sample_from_dist(const int* ids, const double* probs, size_t n);

    // Stateless Philox-4x32-10 Gumbel-Clock sample from an already-extracted distribution.
    int sample_gumbel_clock_from_dist(
        const int* ids, const double* probs, size_t n, uint64_t seq_pos
    ) const;

    // Uniform [0, 1) draw from sampler's internal PRNG (used by verify_wide_dag_btv).
    double uniform01();

    // Reversible observation helpers for penalty-exact tree traversal (observe on descend, unobserve on reject).
    bool has_penalties() const noexcept {
        return cfg_.presence_penalty != 0.0f || cfg_.repeat_penalty != 1.0f;
    }
    bool observe_reversible(int token);
    void unobserve_reversible(int token, bool was_new);

    const SamplerConfig& config() const { return cfg_; }
    uint64_t next_seed() { return rng_(); }
    uint64_t gumbel_seed() const { return gumbel_seed_; }
    void set_gumbel_seed(uint64_t seed) { gumbel_seed_ = seed; }
    float compact_margin() const;

    bool is_greedy() const {
        return (cfg_.temperature <= 0.0f || cfg_.top_p == 0.0f) &&
               cfg_.presence_penalty == 0.0f && cfg_.repeat_penalty == 1.0f;
    }

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
    uint64_t gumbel_seed_ = 42;
    std::vector<uint64_t> seen_bits_;
    std::vector<int> seen_tokens_;
    std::vector<std::pair<float, int>> cands_;
    std::vector<float> probs_;

    inline bool is_seen(int token) const noexcept {
        if (token < 0) return false;
        const size_t word = static_cast<size_t>(token) >> 6u;
        if (word >= seen_bits_.size()) return false;
        return ((seen_bits_[word] >> (static_cast<unsigned>(token) & 63u)) & 1ull) != 0ull;
    }

    // Build filtered target distribution in cands_[0..keep-1], probs_[0..keep-1] (normalized, sum == 1)
    size_t build_distribution(const float* logits, int vocab_size);
    size_t build_distribution_from_cands(const LogitCand* gpu_cands, uint32_t cand_cnt);
    size_t finalize_candidates(float max_v);
};

} // namespace mi
