#pragma once

#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace mi {

// ============================================================================
// Stateless Philox-4x32-10 Per-Position Gumbel-Clock
// ============================================================================
// Returns exact 53-bit uniform double U in (0, 1), strictly away from 0 and 1.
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
    const uint64_t u53 =
        ((static_cast<uint64_t>(c0) << 21u) ^ (static_cast<uint64_t>(c1) >> 11u)) &
        ((1ull << 53u) - 1ull);
    return (static_cast<double>(u53) + 0.5) * (1.0 / 9007199254740992.0);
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

struct LogitCand {
    float val;
    uint32_t id;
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
        bool& out_stoch_reused_sampled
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

    const SamplerConfig& config() const { return cfg_; }
    uint64_t next_seed() { return rng_(); }
    uint64_t gumbel_seed() const { return gumbel_seed_; }
    void set_gumbel_seed(uint64_t seed) { gumbel_seed_ = seed; }
    float compact_margin() const;

    bool is_greedy() const {
        return cfg_.temperature <= 0.0f && cfg_.presence_penalty == 0.0f && cfg_.repeat_penalty == 1.0f;
    }

private:
    SamplerConfig cfg_;
    std::mt19937_64 rng_;
    uint64_t gumbel_seed_ = 42;
    std::vector<int> seen_counts_;
    std::vector<int> seen_tokens_;
    std::vector<std::pair<float, int>> cands_;
    std::vector<float> probs_;

    // Build filtered target distribution in cands_[0..keep-1], probs_[0..keep-1] (normalized, sum == 1)
    size_t build_distribution(const float* logits, int vocab_size);
    size_t build_distribution_from_cands(const LogitCand* gpu_cands, uint32_t cand_cnt);
    size_t finalize_candidates(float max_v);
};

} // namespace mi
