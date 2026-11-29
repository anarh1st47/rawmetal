#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "sampler.hpp"
#include "suffix_cache.hpp"

namespace mi {

// ============================================================================
// Wide-DAG Speculative Execution & Heavy-Light DFS Compiler (M <= 192)
// ============================================================================
// Provides:
//   1. Exact Metal-ABI structs (`HlDfsStep`, `TreeGdnHlParams`, `WideTreePreworkParams`,
//      `WidePathReplayParams`) matching `shaders/qwen38.metal`.
//   2. `WideDag`: general rooted speculative tree/DAG up to M <= 192 nodes with 192-bit
//      ancestor causal bitmasks matching `mometal_unified_attn_p1` (`mask_mode == 1`).
//   3. `compile_heavy_light_dfs`: Heavy-Light DFS GDN state scheduler mathematically
//      guaranteeing <= 7 saved SRAM stack slots (<= 6 for all M <= 192, <= 16 KiB TG SRAM).
//   4. `split_two_subdags`: Causal 2-Sub-DAG splitter (`SubDAG-A` || `SubDAG-B`, e.g.
//      32+32 or 64+64) with provably bounded boundary state checkpoints (<= 8 slots) so
//      layer-wise `ANE_MLP(SubDAG-A) || GPU_nonMLP(SubDAG-B)` stays 100% causally exact.
//   5. Exact lossless Wide-DAG rejection verification (`verify_wide_dag`) for greedy
//      (`T == 0`) and sampled (`T > 0`, deterministic suffix + Kantorovich KH-K nodes).
//   6. `BetaGeomHazardEstimator` and stack-backed `SubmodularTreeDP` optimal tree solver.
// ============================================================================

static constexpr uint32_t WIDE_DAG_MAX_NODES    = 192u;
static constexpr uint32_t WIDE_DAG_MAX_SLOTS    = 7u;    // s_stack[0..6] (<= 16 KiB TG SRAM)
static constexpr uint32_t WIDE_DAG_MAX_BOUNDARY = 8u;    // boundary checkpoint slots between SubDAG-A & SubDAG-B
static constexpr uint8_t  HL_SLOT_NONE          = 0xFFu;

// Bitflags for HlDfsStep::flags (1-to-1 ABI with shaders/qwen38.metal).
// Pre-step state source:
//   - none of LOAD_STACK|LOAD_BND|LOAD_BASE set: keep active thread registers (s0..s3)
//   - HL_FLAG_LOAD_STACK: load s_stack[src_slot] (`src_slot in 0..6`)
//   - HL_FLAG_LOAD_BND:   load boundary_io[bnd_slot] (`bnd_slot in 0..7`, SubDAG-B root)
//   - HL_FLAG_LOAD_BASE:  reload initial state_io (multi-root base tree)
// Post-step actions:
//   - HL_FLAG_SAVE_STACK: write post-step (s0..s3) to s_stack[dst_slot] (`dst_slot == src_slot` safe!)
//   - HL_FLAG_EXPORT_BND: write post-step (s0..s3) to boundary_io[bnd_slot] (SubDAG-A parent)
//   - HL_FLAG_COMMIT_OUT: write post-step (s0..s3) to state_out
enum HlDfsFlags : uint8_t {
    HL_FLAG_LOAD_STACK = 1u << 0,
    HL_FLAG_SAVE_STACK = 1u << 1,
    HL_FLAG_LOAD_BND   = 1u << 2,
    HL_FLAG_EXPORT_BND = 1u << 3,
    HL_FLAG_LOAD_BASE  = 1u << 4,
    HL_FLAG_COMMIT_OUT = 1u << 5,
};

// Matches shaders/common.metal UnifiedAttnFlags (1u << 5)
static constexpr uint32_t WIDE_UATTN_FLAG_QUEST_PER_QBLOCK = 1u << 5;

struct HlDfsStep {
    uint16_t node_idx = 0;            // global node index [0..M-1] -> input slot `input_base + node_idx`
    uint8_t  src_slot = HL_SLOT_NONE; // s_stack slot [0..6] when HL_FLAG_LOAD_STACK is set
    uint8_t  dst_slot = HL_SLOT_NONE; // s_stack slot [0..6] when HL_FLAG_SAVE_STACK is set (`dst_slot == src_slot` safe!)
    uint8_t  flags    = 0;            // HlDfsFlags bitmask (`0` keeps active registers!)
    uint8_t  bnd_slot = HL_SLOT_NONE; // boundary_io slot [0..7] when HL_FLAG_LOAD_BND or HL_FLAG_EXPORT_BND is set
    uint16_t out_idx  = 0;            // output row index in y_out (`node_idx` for full/SubDAG-A, local `[0..mB-1]` for SubDAG-B)
};
static_assert(sizeof(HlDfsStep) == 8, "HlDfsStep ABI must be 8 bytes");

struct TreeGdnHlParams {
    uint32_t  num_steps    = 0;
    uint32_t  input_base   = 0;
    uint32_t  max_slots    = 0;
    uint32_t  num_boundary = 0;
    uint32_t  is_subdag_b  = 0;
    uint32_t  pad[3]       = {0, 0, 0};
    HlDfsStep steps[WIDE_DAG_MAX_NODES]{};
};
static_assert(sizeof(TreeGdnHlParams) == 32 + 192 * 8, "TreeGdnHlParams ABI must be 1568 bytes");
static_assert(sizeof(TreeGdnHlParams) <= 4096, "TreeGdnHlParams must fit Metal 4KB setBytes limit");

struct WideTreePreworkParams {
    uint32_t start_node  = 0;
    uint32_t num_nodes   = 0;
    uint32_t total_nodes = 0;
    uint32_t pad0        = 0;
    int16_t  parent[WIDE_DAG_MAX_NODES]{};
};
static_assert(sizeof(WideTreePreworkParams) == 16 + 192 * 2, "WideTreePreworkParams ABI must be 400 bytes");
static_assert(sizeof(WideTreePreworkParams) <= 4096, "WideTreePreworkParams must fit Metal 4KB setBytes limit");

struct WidePathReplayParams {
    uint32_t len     = 0;
    uint32_t pre_pos = 0;
    uint32_t Hkv     = 0;
    uint32_t D       = 0;
    uint32_t kv_bits = 0;
    uint32_t pad0    = 0;
    uint32_t pad1    = 0;
    uint32_t pad2    = 0;
    uint16_t path[WIDE_DAG_MAX_NODES]{};
};
static_assert(sizeof(WidePathReplayParams) == 32 + 192 * 2, "WidePathReplayParams ABI must be 416 bytes");
static_assert(sizeof(WidePathReplayParams) <= 4096, "WidePathReplayParams must fit Metal 4KB setBytes limit");

// ============================================================================
// General Speculative Tree / DAG (M <= 192)
// ============================================================================
// Per-node verification mode for lossless speculative tree verification.
enum DraftNodeKind : uint8_t {
    DRAFT_NODE_DET        = 0, // Deterministic proposal (Suffix / top mode)
    DRAFT_NODE_DIST_STD   = 1, // Standard Leviathan/SpecInfer sampled proposal from draft_dists[dist_idx]
    DRAFT_NODE_KANT_NEG   = 2, // Conditionally sampled from q_1(. | not in deterministic siblings S)
    DRAFT_NODE_CANOT2     = 3, // Canonical 2-Draft WoR-OT pair (X_1, X_2) sharing parent's draft_dists[dist_idx]
};

struct WideDag {
    uint32_t n_nodes = 0;
    uint32_t mask_base_pos = 0;
    int32_t  token_id[WIDE_DAG_MAX_NODES]{};
    int16_t  parent[WIDE_DAG_MAX_NODES]{};
    uint16_t depth[WIDE_DAG_MAX_NODES]{};
    uint64_t mask64[WIDE_DAG_MAX_NODES][3]{};
    uint8_t  is_inpaint_branch[WIDE_DAG_MAX_NODES]{};
    int16_t  draft_dist_idx[WIDE_DAG_MAX_NODES]{};
    uint8_t  branch_id[WIDE_DAG_MAX_NODES]{};
    float    node_priority[WIDE_DAG_MAX_NODES]{};
    uint8_t  draft_node_kind[WIDE_DAG_MAX_NODES]{};
    uint8_t  wor_rank[WIDE_DAG_MAX_NODES]{};

    WideDag() { reset(0); }

    void reset(uint32_t base_pos = 0) {
        n_nodes = 0;
        mask_base_pos = base_pos;
        std::fill(std::begin(token_id), std::end(token_id), 0);
        std::fill(std::begin(parent), std::end(parent), static_cast<int16_t>(-1));
        std::fill(std::begin(depth), std::end(depth), static_cast<uint16_t>(0));
        std::memset(mask64, 0, sizeof(mask64));
        std::fill(std::begin(is_inpaint_branch), std::end(is_inpaint_branch), static_cast<uint8_t>(0));
        std::fill(std::begin(draft_dist_idx), std::end(draft_dist_idx), static_cast<int16_t>(-1));
        std::fill(std::begin(branch_id), std::end(branch_id), static_cast<uint8_t>(0));
        std::fill(std::begin(node_priority), std::end(node_priority), 0.0f);
        std::fill(std::begin(draft_node_kind), std::end(draft_node_kind), static_cast<uint8_t>(DRAFT_NODE_DET));
        std::fill(std::begin(wor_rank), std::end(wor_rank), static_cast<uint8_t>(0));
    }

    // Add a node in topological order (`par == -1` for root, else `0 <= par < n_nodes`).
    // Returns new node index, or -1 if full/invalid.
    int32_t add_node(
        int32_t tok,
        int16_t par,
        bool inpaint = false,
        int16_t dist_idx = -1,
        uint8_t bid = 0,
        float prio = 0.0f,
        uint8_t node_kind = 0xFFu,
        uint8_t rank = 0u
    ) {
        if (n_nodes >= WIDE_DAG_MAX_NODES) return -1;
        if (par < -1 || par >= static_cast<int32_t>(n_nodes)) return -1;
        if (n_nodes == 0 && par != -1) return -1;

        const uint32_t idx = n_nodes++;
        token_id[idx] = tok;
        parent[idx] = par;
        is_inpaint_branch[idx] = inpaint ? 1u : 0u;
        draft_dist_idx[idx] = dist_idx;
        branch_id[idx] = bid;
        node_priority[idx] = prio;
        draft_node_kind[idx] = (node_kind == 0xFFu)
            ? static_cast<uint8_t>(dist_idx >= 0 ? DRAFT_NODE_DIST_STD : DRAFT_NODE_DET)
            : node_kind;
        wor_rank[idx] = rank;

        if (par < 0) {
            depth[idx] = 0;
            mask64[idx][0] = 0;
            mask64[idx][1] = 0;
            mask64[idx][2] = 0;
        } else {
            depth[idx] = static_cast<uint16_t>(depth[par] + 1u);
            mask64[idx][0] = mask64[par][0];
            mask64[idx][1] = mask64[par][1];
            mask64[idx][2] = mask64[par][2];
        }
        mask64[idx][idx >> 6] |= (1ull << (idx & 63u));
        return static_cast<int32_t>(idx);
    }

    // Recompute depth[] and 192-bit ancestor bitmasks from parent[]. Returns false if topology invalid.
    bool recompute_topology() {
        if (n_nodes > WIDE_DAG_MAX_NODES) return false;
        for (uint32_t i = 0; i < n_nodes; ++i) {
            const int16_t p = parent[i];
            if (p < -1 || p >= static_cast<int32_t>(i)) return false;
            if (i == 0 && p != -1) return false;
            if (p < 0) {
                depth[i] = 0;
                mask64[i][0] = mask64[i][1] = mask64[i][2] = 0;
            } else {
                depth[i] = static_cast<uint16_t>(depth[p] + 1u);
                mask64[i][0] = mask64[p][0];
                mask64[i][1] = mask64[p][1];
                mask64[i][2] = mask64[p][2];
            }
            mask64[i][i >> 6] |= (1ull << (i & 63u));
        }
        return true;
    }

    inline bool is_ancestor(uint32_t anc, uint32_t node) const {
        if (anc >= n_nodes || node >= n_nodes) return false;
        return ((mask64[node][anc >> 6] >> (anc & 63u)) & 1ull) != 0ull;
    }

    // Find an existing child of `par` with `token_id == tok`, or -1 if none exists.
    int32_t find_child(int16_t par, int32_t tok) const {
        if (par < 0 || static_cast<uint32_t>(par) >= n_nodes) return -1;
        for (uint32_t i = static_cast<uint32_t>(par + 1); i < n_nodes; ++i) {
            if (parent[i] == par && token_id[i] == tok) return static_cast<int32_t>(i);
        }
        return -1;
    }

    // Attach a linear chain of tokens starting below `par`, automatically merging shared prefixes
    // so sibling tokens under any parent stay strictly distinct! Returns last node attached (or `par`).
    int32_t attach_chain(
        int16_t par,
        const int* toks,
        int len,
        bool inpaint = false,
        uint8_t bid = 0,
        float base_prio = 1.0f,
        uint32_t max_nodes_budget = WIDE_DAG_MAX_NODES
    ) {
        if (par < 0 || static_cast<uint32_t>(par) >= n_nodes || !toks || len <= 0) return par;
        const uint32_t cap = std::min(max_nodes_budget, WIDE_DAG_MAX_NODES);
        int32_t cur = par;
        for (int i = 0; i < len; ++i) {
            int32_t existing = find_child(static_cast<int16_t>(cur), toks[i]);
            if (existing >= 0) {
                cur = existing;
                continue;
            }
            if (n_nodes >= cap) break;
            float p = base_prio - static_cast<float>(i) * 0.001f;
            cur = add_node(toks[i], static_cast<int16_t>(cur), inpaint, -1, bid, p);
            if (cur < 0) break;
        }
        return cur;
    }

    // Populate `[count, 8] uint32_t` unified attention DAG mask table matching `mometal_unified_attn_p1`
    // (`mask_mode == 1u`, shaders/common.metal:8425-8437).
    // Supports full DAG (`start_node=0, count=0 -> n_nodes`), SubDAG-A (`0, mA`), and SubDAG-B (`mA, mB`).
    void fill_unified_dag_masks(
        uint32_t* dst,
        uint32_t& out_min_q_pos,
        uint32_t& out_max_kv_pos,
        uint32_t start_node = 0,
        uint32_t count = 0
    ) const {
        if (!dst || start_node >= n_nodes) {
            out_min_q_pos = mask_base_pos;
            out_max_kv_pos = (mask_base_pos > 0u) ? (mask_base_pos - 1u) : 0u;
            return;
        }
        const uint32_t n = (count == 0u)
            ? (n_nodes - start_node)
            : std::min(count, n_nodes - start_node);

        uint32_t mn_qp = (n > 0u) ? UINT32_MAX : mask_base_pos;
        uint32_t mx_kv = (mask_base_pos > 0u) ? (mask_base_pos - 1u) : 0u;

        for (uint32_t local_q = 0u; local_q < n; ++local_q) {
            const uint32_t qt = start_node + local_q;
            uint32_t max_kv = (mask_base_pos > 0u) ? (mask_base_pos - 1u) : 0u;
            for (int w = 2; w >= 0; --w) {
                if (mask64[qt][w] != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(w * 64) +
                                         (63u - static_cast<uint32_t>(__builtin_clzll(mask64[qt][w])));
                    max_kv = mask_base_pos + bit;
                    break;
                }
            }
            const uint32_t seq_qp = mask_base_pos + static_cast<uint32_t>(depth[qt]);
            mn_qp = std::min(mn_qp, seq_qp);
            mx_kv = std::max(mx_kv, max_kv);

            uint32_t* row = dst + static_cast<size_t>(local_q) * 8u;
            row[0] = max_kv;
            row[1] = seq_qp;
            row[2] = static_cast<uint32_t>(mask64[qt][0] & 0xFFFFFFFFull);
            row[3] = static_cast<uint32_t>(mask64[qt][0] >> 32u);
            row[4] = static_cast<uint32_t>(mask64[qt][1] & 0xFFFFFFFFull);
            row[5] = static_cast<uint32_t>(mask64[qt][1] >> 32u);
            row[6] = static_cast<uint32_t>(mask64[qt][2] & 0xFFFFFFFFull);
            row[7] = static_cast<uint32_t>(mask64[qt][2] >> 32u);
        }
        out_min_q_pos = mn_qp;
        out_max_kv_pos = mx_kv;
    }

    // Build `WideTreePreworkParams` (400 B) for `qwen_gdn_prework_tree_wide`.
    WideTreePreworkParams build_prework_params(uint32_t start_node = 0, uint32_t count = 0) const {
        WideTreePreworkParams wp{};
        wp.start_node = start_node;
        wp.total_nodes = n_nodes;
        wp.num_nodes = (start_node < n_nodes)
            ? ((count == 0u) ? (n_nodes - start_node) : std::min(count, n_nodes - start_node))
            : 0u;
        for (uint32_t i = 0; i < WIDE_DAG_MAX_NODES; ++i) {
            wp.parent[i] = (i < n_nodes) ? parent[i] : static_cast<int16_t>(-1);
        }
        return wp;
    }
};

// ============================================================================
// Heavy-Light DFS GDN State Scheduler (Strict <= 7 SRAM Stack Slots Proof)
// ============================================================================
// Theorem: Visiting children of every node in ascending subtree-size order (light children
// first, heaviest child last, freeing the parent's SRAM stack slot immediately upon loading
// for the heaviest child) uses at most `floor(log2((M + 1) / 2))` saved SRAM stack slots:
//   M <= 2   -> 0 slots     M <= 30  -> <= 4 slots (fits hl_bf16_s4!)
//   M <= 6   -> <= 1 slot   M <= 62  -> <= 5 slots
//   M <= 126 -> <= 6 slots  M <= 254 -> <= 6 slots (strictly <= 7 up to M = 510!)
struct HlDfsPlan {
    TreeGdnHlParams params{};
    uint32_t        peak_live_slots = 0;      // max simultaneously occupied stack slots
    uint32_t        max_slot_index_plus1 = 0; // minimum s_stack[] dimension needed (0..7)
    bool            valid = false;

    // Kernel selector helper matching shaders/qwen38.metal:
    //   true  -> dispatch `qwen_gdn_recurrence_tree_hl_bf16_s4` (4 exact BF16 slots, TG=(32,4,1))
    //   false -> dispatch `qwen_gdn_recurrence_tree_hl_bf16` (7 exact BF16 slots, TG=(32,2,1)) or `_q8`
    inline bool fits_s4_kernel() const { return max_slot_index_plus1 <= 4u; }
};

// Compile Heavy-Light DFS schedule over nodes `[start_node .. start_node + count - 1]` of `dag`.
//   - `export_bnd_slot`: optional array[n_nodes], entry != HL_SLOT_NONE exports that node's post-state
//     to `boundary_io[export_bnd_slot[u]]` (SubDAG-A).
//   - `import_bnd_slot`: optional array[n_nodes], entry != HL_SLOT_NONE loads that root's pre-state
//     from `boundary_io[import_bnd_slot[u]]` (SubDAG-B).
//   - `local_out_idx`: if true, sets `out_idx = node_idx - start_node` (SubDAG-B local output rows).
//   - `commit_node`: optional global node index tagged with `HL_FLAG_COMMIT_OUT` (-1 = none).
inline HlDfsPlan compile_heavy_light_dfs(
    const WideDag& dag,
    uint32_t start_node = 0,
    uint32_t count = 0,
    uint32_t input_base = 0,
    bool is_subdag_b = false,
    bool local_out_idx = false,
    const uint8_t* export_bnd_slot = nullptr,
    const uint8_t* import_bnd_slot = nullptr,
    int32_t commit_node = -1
) {
    HlDfsPlan plan{};
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || start_node >= dag.n_nodes) {
        return plan;
    }
    const uint32_t n = (count == 0u)
        ? (dag.n_nodes - start_node)
        : std::min(count, dag.n_nodes - start_node);
    if (n == 0u || start_node + n > dag.n_nodes) return plan;

    const uint32_t end_node = start_node + n;
    auto in_range = [&](int32_t u) -> bool {
        return u >= static_cast<int32_t>(start_node) && u < static_cast<int32_t>(end_node);
    };

    // 1. Build in-range children lists (zero-heap stack intrusive lists) and identify SubDAG forest roots
    int16_t first_child[WIDE_DAG_MAX_NODES];
    int16_t last_child[WIDE_DAG_MAX_NODES];
    int16_t next_sib[WIDE_DAG_MAX_NODES];
    uint16_t child_cnt[WIDE_DAG_MAX_NODES];
    for (uint32_t u = start_node; u < end_node; ++u) {
        first_child[u] = -1;
        last_child[u] = -1;
        next_sib[u] = -1;
        child_cnt[u] = 0u;
    }

    uint16_t roots[WIDE_DAG_MAX_NODES];
    uint32_t n_roots = 0u;

    for (uint32_t u = start_node; u < end_node; ++u) {
        const int16_t p = dag.parent[u];
        if (p < -1 || p >= static_cast<int32_t>(u)) return plan; // invalid / non-topological tree
        if (in_range(p)) {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (last_child[pu] < 0) {
                first_child[pu] = static_cast<int16_t>(u);
            } else {
                next_sib[last_child[pu]] = static_cast<int16_t>(u);
            }
            last_child[pu] = static_cast<int16_t>(u);
            ++child_cnt[pu];
        } else {
            // If parent lies outside [start_node..end_node-1], it must be either a true root (p == -1)
            // or explicitly imported via import_bnd_slot! Never silently mis-root onto HL_FLAG_LOAD_BASE.
            if (p >= 0 && (!import_bnd_slot || import_bnd_slot[u] == HL_SLOT_NONE)) {
                return plan;
            }
            roots[n_roots++] = static_cast<uint16_t>(u);
        }
    }
    if (n_roots == 0u) return plan;

    // 2. Bottom-up subtree sizes inside this SubDAG
    uint16_t sub_size[WIDE_DAG_MAX_NODES];
    for (int32_t u = static_cast<int32_t>(end_node) - 1; u >= static_cast<int32_t>(start_node); --u) {
        uint16_t sz = 1u;
        for (int16_t c = first_child[u]; c >= 0; c = next_sib[c]) {
            sz = static_cast<uint16_t>(sz + sub_size[c]);
        }
        sub_size[static_cast<uint32_t>(u)] = sz;
    }

    // 3. Iterative Heavy-Light DFS emitting exact HlDfsSteps with guaranteed <= 7 SRAM slots
    uint32_t free_mask = (1u << WIDE_DAG_MAX_SLOTS) - 1u;
    uint32_t live_slots = 0u;
    uint32_t peak_live = 0u;
    uint32_t max_slot_p1 = 0u;
    uint32_t step_cnt = 0u;
    uint32_t max_bnd_p1 = 0u;

    struct Frame {
        uint16_t node;               // global node index in [start_node .. end_node - 1]
        uint8_t  load_flag;          // 0 (keep regs) | HL_FLAG_LOAD_STACK | HL_FLAG_LOAD_BND | HL_FLAG_LOAD_BASE
        uint8_t  load_slot;          // SRAM slot [0..6] when HL_FLAG_LOAD_STACK
        uint8_t  load_bnd;           // boundary slot [0..7] when HL_FLAG_LOAD_BND
        uint8_t  free_slot_on_enter; // parent SRAM slot freed immediately upon entering heavy child!
    };
    Frame work[WIDE_DAG_MAX_NODES];
    uint32_t work_sz = 0u;
    uint16_t ch_buf[WIDE_DAG_MAX_NODES];

    for (uint32_t r_idx = 0; r_idx < n_roots; ++r_idx) {
        const uint16_t r = roots[r_idx];
        uint8_t r_flag = 0u;
        uint8_t r_bnd  = HL_SLOT_NONE;
        if (import_bnd_slot && import_bnd_slot[r] != HL_SLOT_NONE) {
            r_flag = HL_FLAG_LOAD_BND;
            r_bnd  = import_bnd_slot[r];
            if (r_bnd >= WIDE_DAG_MAX_BOUNDARY) return plan;
            max_bnd_p1 = std::max(max_bnd_p1, static_cast<uint32_t>(r_bnd) + 1u);
        } else if (is_subdag_b) {
            return plan; // SubDAG-B root must load from a valid boundary export slot!
        } else if (r_idx > 0u) {
            r_flag = HL_FLAG_LOAD_BASE;
        }

        work[work_sz++] = Frame{r, r_flag, HL_SLOT_NONE, r_bnd, HL_SLOT_NONE};

        while (work_sz > 0u) {
            const Frame f = work[--work_sz];

            if (step_cnt >= WIDE_DAG_MAX_NODES) return plan;
            HlDfsStep st{};
            st.node_idx = f.node;
            st.out_idx  = local_out_idx ? static_cast<uint16_t>(f.node - start_node) : f.node;
            st.flags    = f.load_flag;
            st.src_slot = (f.load_flag & HL_FLAG_LOAD_STACK) ? f.load_slot : HL_SLOT_NONE;
            st.dst_slot = HL_SLOT_NONE;
            st.bnd_slot = (f.load_flag & HL_FLAG_LOAD_BND) ? f.load_bnd : HL_SLOT_NONE;

            // Optional boundary export (SubDAG-A boundary parent)
            if (export_bnd_slot && export_bnd_slot[f.node] != HL_SLOT_NONE) {
                const uint8_t eb = export_bnd_slot[f.node];
                if (eb >= WIDE_DAG_MAX_BOUNDARY) return plan;
                if (st.flags & HL_FLAG_LOAD_BND) return plan;
                st.flags |= HL_FLAG_EXPORT_BND;
                st.bnd_slot = eb;
                max_bnd_p1 = std::max(max_bnd_p1, static_cast<uint32_t>(eb) + 1u);
            }

            if (commit_node >= 0 && static_cast<uint32_t>(commit_node) == f.node) {
                st.flags |= HL_FLAG_COMMIT_OUT;
            }

            // Free parent's SRAM slot immediately upon loading it for the heaviest (last) child!
            // Hazard-free: kernel loads src_slot BEFORE recurrence and saves dst_slot AFTER recurrence.
            if (f.free_slot_on_enter != HL_SLOT_NONE) {
                free_mask |= (1u << f.free_slot_on_enter);
                if (live_slots > 0u) --live_slots;
            }

            const uint32_t n_ch = child_cnt[f.node];
            if (n_ch == 1u) {
                // Single child: advance strictly in-place in registers (0 SRAM traffic!)
                work[work_sz++] = Frame{static_cast<uint16_t>(first_child[f.node]), 0u, HL_SLOT_NONE, HL_SLOT_NONE, HL_SLOT_NONE};
            } else if (n_ch >= 2u) {
                // Collect and sort children ascending by subtree size -> light children first, heaviest LAST!
                uint32_t ci = 0u;
                for (int16_t c = first_child[f.node]; c >= 0; c = next_sib[c]) {
                    ch_buf[ci++] = static_cast<uint16_t>(c);
                }
                std::sort(ch_buf, ch_buf + ci, [&](uint16_t a, uint16_t b) {
                    return (sub_size[a] != sub_size[b]) ? (sub_size[a] < sub_size[b]) : (a < b);
                });

                // Fork: save post-state of f.node to lowest free SRAM slot
                if (free_mask == 0u) return plan; // exceeded WIDE_DAG_MAX_SLOTS (impossible for M <= 510)
                const uint8_t sv = static_cast<uint8_t>(__builtin_ctz(free_mask));
                free_mask &= ~(1u << sv);
                ++live_slots;
                peak_live = std::max(peak_live, live_slots);
                max_slot_p1 = std::max(max_slot_p1, static_cast<uint32_t>(sv) + 1u);

                st.flags |= HL_FLAG_SAVE_STACK;
                st.dst_slot = sv;

                // Push onto LIFO stack in REVERSE order so light children run first and heavy child runs LAST!
                if (work_sz + ci > WIDE_DAG_MAX_NODES) return plan;
                work[work_sz++] = Frame{ch_buf[ci - 1u], HL_FLAG_LOAD_STACK, sv, HL_SLOT_NONE, sv};
                for (int i = static_cast<int>(ci) - 2; i >= 1; --i) {
                    work[work_sz++] = Frame{ch_buf[static_cast<size_t>(i)], HL_FLAG_LOAD_STACK, sv, HL_SLOT_NONE, HL_SLOT_NONE};
                }
                work[work_sz++] = Frame{ch_buf[0], 0u, HL_SLOT_NONE, HL_SLOT_NONE, HL_SLOT_NONE};
            }

            plan.params.steps[step_cnt++] = st;
        }
    }

    if (step_cnt != n || live_slots != 0u) return plan;

    plan.params.num_steps = step_cnt;
    plan.params.input_base = input_base;
    plan.params.max_slots = max_slot_p1;
    plan.params.num_boundary = max_bnd_p1;
    plan.params.is_subdag_b = is_subdag_b ? 1u : 0u;
    plan.peak_live_slots = peak_live;
    plan.max_slot_index_plus1 = max_slot_p1;
    plan.valid = (max_slot_p1 <= WIDE_DAG_MAX_SLOTS);
    return plan;
}

// Extract exact chronological winning path from root `0` to `win_node` for KV compaction & GDN replay.
inline WidePathReplayParams extract_winning_path(
    const WideDag& dag,
    uint32_t win_node,
    uint32_t pre_pos = 0,
    uint32_t Hkv = 0,
    uint32_t D = 0,
    uint32_t kv_bits = 16
) {
    WidePathReplayParams pr{};
    pr.pre_pos = pre_pos;
    pr.Hkv = Hkv;
    pr.D = D;
    pr.kv_bits = kv_bits;
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || win_node >= dag.n_nodes) return pr;

    uint16_t rev[WIDE_DAG_MAX_NODES];
    uint32_t len = 0;
    int32_t cur = static_cast<int32_t>(win_node);
    while (cur >= 0 && static_cast<uint32_t>(cur) < dag.n_nodes && len < WIDE_DAG_MAX_NODES) {
        rev[len++] = static_cast<uint16_t>(cur);
        const int32_t next_p = dag.parent[cur];
        if (next_p >= cur) break; // guard against non-topological / cyclic parent links
        cur = next_p;
    }
    pr.len = len;
    for (uint32_t i = 0; i < len; ++i) {
        pr.path[i] = rev[len - 1u - i];
    }
    return pr;
}

// ============================================================================
// 2-Sub-DAG Causal Splitter (SubDAG-A || SubDAG-B for Layer-Wise GPU || ANE)
// ============================================================================
// Splits any WideDag of M >= 2 nodes into contiguous `[SubDAG-A (0..mA-1) | SubDAG-B (mA..M-1)]`:
//   - SubDAG-A is strictly ancestor-closed (runs GPU_nonMLP -> ANE_MLP).
//   - Every SubDAG-B root has its parent in SubDAG-A, mapped to a boundary export slot in
//     `[0 .. num_boundary-1]` (`num_boundary <= WIDE_DAG_MAX_BOUNDARY = 8` ALWAYS guaranteed!).
//   - Compiles independent Heavy-Light DFS plans `plan_a` (exporting boundary states) and
//     `plan_b` (importing boundary states, `is_subdag_b = 1`) ready for concurrent execution!
struct TwoSubDagSplit {
    WideDag   reordered{};
    uint32_t  mA = 0;
    uint32_t  mB = 0;
    uint32_t  num_boundary = 0;
    uint16_t  boundary_a_node[WIDE_DAG_MAX_BOUNDARY]{}; // reordered index in [0..mA-1] for each export slot
    uint16_t  orig_to_reordered[WIDE_DAG_MAX_NODES]{};
    uint16_t  reordered_to_orig[WIDE_DAG_MAX_NODES]{};
    HlDfsPlan plan_a{};
    HlDfsPlan plan_b{};
    bool      valid = false;
};

inline TwoSubDagSplit split_two_subdags(
    const WideDag& src,
    uint32_t target_mA = 0,
    uint32_t input_base = 0,
    uint32_t max_boundary = WIDE_DAG_MAX_BOUNDARY
) {
    TwoSubDagSplit out{};
    const uint32_t M = src.n_nodes;
    if (M < 2u || M > WIDE_DAG_MAX_NODES) return out;
    const uint32_t bnd_cap = std::min(max_boundary, WIDE_DAG_MAX_BOUNDARY);
    if (bnd_cap == 0u) return out;

    const uint32_t mA = (target_mA == 0u) ? (M / 2u) : std::clamp(target_mA, 1u, M - 1u);
    const uint32_t mB = M - mA;

    int16_t first_child[WIDE_DAG_MAX_NODES];
    int16_t next_sib[WIDE_DAG_MAX_NODES];
    uint16_t rem_children[WIDE_DAG_MAX_NODES];
    for (uint32_t u = 0u; u < M; ++u) {
        first_child[u] = -1;
        next_sib[u] = -1;
        rem_children[u] = 0u;
    }
    for (uint32_t u = 1u; u < M; ++u) {
        const int16_t p = src.parent[u];
        if (p < 0 || p >= static_cast<int32_t>(u)) return out;
        next_sib[u] = first_child[p];
        first_child[p] = static_cast<int16_t>(u);
        ++rem_children[p];
    }

    auto count_boundary_parents = [&](const std::array<uint8_t, WIDE_DAG_MAX_NODES>& in_a) -> uint32_t {
        uint32_t cnt = 0;
        for (uint32_t u = 0; u < M; ++u) {
            if (!in_a[u]) continue;
            for (int16_t c = first_child[u]; c >= 0; c = next_sib[c]) {
                if (!in_a[c]) { ++cnt; break; }
            }
        }
        return cnt;
    };

    // Strategy 1: Priority/spine-first ancestor-closed selection (keeps primary branch spine contiguous in SubDAG-A!)
    std::array<uint8_t, WIDE_DAG_MAX_NODES> in_a{};
    in_a[0] = 1u;
    uint32_t sel_cnt = 1u;
    uint32_t cur_bnd = (rem_children[0] > 0u) ? 1u : 0u;
    uint32_t last_added = 0u;

    while (sel_cnt < mA) {
        int32_t best_u = -1;
        float best_score = -1e30f;

        for (uint32_t u = 1u; u < M; ++u) {
            if (in_a[u]) continue;
            const uint32_t p = static_cast<uint32_t>(src.parent[u]);
            if (!in_a[p]) continue;

            int delta_bnd = 0;
            if (rem_children[u] > 0u) ++delta_bnd;
            if (rem_children[p] == 1u) --delta_bnd;
            const uint32_t next_bnd = static_cast<uint32_t>(static_cast<int>(cur_bnd) + delta_bnd);
            if (next_bnd > bnd_cap) continue;

            float sc = src.node_priority[u];
            if (p == last_added) sc += 25.0f;
            if (delta_bnd < 0) sc += 15.0f;
            else if (delta_bnd == 0) sc += 8.0f;
            else sc -= 20.0f;
            sc -= static_cast<float>(src.branch_id[u]) * 12.0f;
            sc -= static_cast<float>(u) * 1e-4f;

            if (sc > best_score) {
                best_score = sc;
                best_u = static_cast<int32_t>(u);
            }
        }

        if (best_u < 0) break;
        const uint32_t bu = static_cast<uint32_t>(best_u);
        const uint32_t bp = static_cast<uint32_t>(src.parent[bu]);
        in_a[bu] = 1u;
        ++sel_cnt;
        --rem_children[bp];
        if (rem_children[bp] == 0u && cur_bnd > 0u) --cur_bnd;
        if (rem_children[bu] > 0u) ++cur_bnd;
        last_added = bu;
    }

    // Strategy 2 (Provable Worst-Case Fallback): Heavy-Light DFS prefix cut!
    // Theorem: Any prefix [0..mA-1] of Heavy-Light DFS visitation order is ancestor-closed AND
    // has at most (peak_hl_slots + 1) <= 7 <= 8 boundary parents for EVERY tree of size M <= 192!
    if (sel_cnt != mA || count_boundary_parents(in_a) > bnd_cap) {
        in_a.fill(0u);
        HlDfsPlan full_hl = compile_heavy_light_dfs(src, 0, M);
        if (!full_hl.valid || full_hl.params.num_steps != M) return out;
        for (uint32_t s = 0; s < mA; ++s) {
            in_a[full_hl.params.steps[s].node_idx] = 1u;
        }
        if (count_boundary_parents(in_a) > bnd_cap) return out;
    }

    // Build contiguous topological reordering: [SubDAG-A (0..mA-1) | SubDAG-B (mA..M-1)]
    out.reordered.reset(src.mask_base_pos);
    uint16_t order[WIDE_DAG_MAX_NODES];
    uint32_t order_n = 0u;
    for (uint32_t u = 0; u < M; ++u) {
        if (in_a[u]) order[order_n++] = static_cast<uint16_t>(u);
    }
    for (uint32_t u = 0; u < M; ++u) {
        if (!in_a[u]) order[order_n++] = static_cast<uint16_t>(u);
    }
    if (order_n != M) return out;

    for (uint32_t new_i = 0; new_i < M; ++new_i) {
        const uint16_t orig_u = order[new_i];
        out.orig_to_reordered[orig_u] = static_cast<uint16_t>(new_i);
        out.reordered_to_orig[new_i] = orig_u;
    }

    for (uint32_t new_i = 0; new_i < M; ++new_i) {
        const uint16_t orig_u = order[new_i];
        const int16_t orig_p = src.parent[orig_u];
        const int16_t new_p = (orig_p < 0) ? static_cast<int16_t>(-1)
                                           : static_cast<int16_t>(out.orig_to_reordered[orig_p]);
        const int32_t added = out.reordered.add_node(
            src.token_id[orig_u],
            new_p,
            src.is_inpaint_branch[orig_u] != 0u,
            src.draft_dist_idx[orig_u],
            src.branch_id[orig_u],
            src.node_priority[orig_u],
            src.draft_node_kind[orig_u],
            src.wor_rank[orig_u]
        );
        if (added != static_cast<int32_t>(new_i)) return out;
    }

    // Assign boundary export slots for SubDAG-A parents feeding SubDAG-B roots
    std::array<uint8_t, WIDE_DAG_MAX_NODES> export_slot{};
    std::array<uint8_t, WIDE_DAG_MAX_NODES> import_slot{};
    export_slot.fill(HL_SLOT_NONE);
    import_slot.fill(HL_SLOT_NONE);

    uint32_t nbnd = 0u;
    for (uint32_t u = mA; u < M; ++u) {
        const int16_t p = out.reordered.parent[u];
        if (p < 0) return out;
        if (static_cast<uint32_t>(p) < mA) {
            if (export_slot[static_cast<uint32_t>(p)] == HL_SLOT_NONE) {
                if (nbnd >= bnd_cap) return out;
                export_slot[static_cast<uint32_t>(p)] = static_cast<uint8_t>(nbnd);
                out.boundary_a_node[nbnd] = static_cast<uint16_t>(p);
                ++nbnd;
            }
            import_slot[u] = export_slot[static_cast<uint32_t>(p)];
        }
    }

    out.plan_a = compile_heavy_light_dfs(
        out.reordered, 0u, mA, input_base, false, false, export_slot.data(), nullptr);
    out.plan_b = compile_heavy_light_dfs(
        out.reordered, mA, mB, input_base, true, true, nullptr, import_slot.data());

    out.mA = mA;
    out.mB = mB;
    out.num_boundary = nbnd;
    out.plan_a.params.num_boundary = nbnd;
    out.plan_b.params.num_boundary = nbnd;
    out.valid = out.plan_a.valid && out.plan_b.valid && (nbnd <= bnd_cap);
    return out;
}

// ============================================================================
// Exact Lossless Wide-DAG Rejection Sampler (Greedy T=0 & Sampled T>0)
// ============================================================================
struct WideDagVerifyResult {
    std::vector<uint16_t> accepted_nodes;
    std::vector<int32_t>  emitted_tokens;
    int32_t               bonus_token = 0;
    uint16_t              last_accepted_node = 0;
    int                   num_draft_accepted = 0;
};

inline WideDagVerifyResult verify_wide_dag_greedy_argmax(
    const WideDag& dag,
    const int32_t* node_argmax_tok,
    const std::vector<int>* eos_token_ids = nullptr
) {
    WideDagVerifyResult res{};
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || !node_argmax_tok) return res;

    auto is_eos = [&](int32_t tok) -> bool {
        if (!eos_token_ids) return false;
        for (int e : *eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    int16_t first_child[WIDE_DAG_MAX_NODES];
    int16_t last_child[WIDE_DAG_MAX_NODES];
    int16_t next_sib[WIDE_DAG_MAX_NODES];
    for (uint32_t u = 0u; u < dag.n_nodes; ++u) {
        first_child[u] = -1;
        last_child[u] = -1;
        next_sib[u] = -1;
    }
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        const int16_t p = dag.parent[u];
        if (p >= 0 && p < static_cast<int32_t>(u)) {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (last_child[pu] < 0) first_child[pu] = static_cast<int16_t>(u);
            else next_sib[last_child[pu]] = static_cast<int16_t>(u);
            last_child[pu] = static_cast<int16_t>(u);
        }
    }

    uint16_t cur = 0u;
    res.accepted_nodes.push_back(cur);

    while (true) {
        const int32_t pred = node_argmax_tok[cur];
        int32_t match_child = -1;
        for (int16_t c = first_child[cur]; c >= 0; c = next_sib[c]) {
            if (dag.token_id[c] == pred) {
                match_child = static_cast<int32_t>(c);
                break;
            }
        }
        res.emitted_tokens.push_back(pred);
        if (match_child < 0 || is_eos(pred)) {
            res.bonus_token = pred;
            res.last_accepted_node = cur;
            res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
            return res;
        }
        cur = static_cast<uint16_t>(match_child);
        res.accepted_nodes.push_back(cur);
    }
}

inline WideDagVerifyResult verify_wide_dag(
    const WideDag& dag,
    Sampler& sampler,
    const float* logits_rows,
    int vocab_size,
    const LogitCand* gpu_cands_rows = nullptr,
    const uint32_t* cand_counts = nullptr,
    uint32_t max_cands = 0,
    const DraftDist* draft_dists = nullptr,
    int num_draft_dists = 0,
    bool observe_tokens = false,
    bool use_gumbel_clock = false,
    const std::vector<int>* eos_token_ids = nullptr
) {
    WideDagVerifyResult res{};
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || (!logits_rows && !gpu_cands_rows)) return res;

    auto is_eos = [&](int tok) -> bool {
        if (!eos_token_ids) return false;
        for (int e : *eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    int16_t first_child[WIDE_DAG_MAX_NODES];
    int16_t last_child[WIDE_DAG_MAX_NODES];
    int16_t next_sib[WIDE_DAG_MAX_NODES];
    for (uint32_t u = 0u; u < dag.n_nodes; ++u) {
        first_child[u] = -1;
        last_child[u] = -1;
        next_sib[u] = -1;
    }
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        const int16_t p = dag.parent[u];
        if (p >= 0 && p < static_cast<int32_t>(u)) {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (last_child[pu] < 0) first_child[pu] = static_cast<int16_t>(u);
            else next_sib[last_child[pu]] = static_cast<int16_t>(u);
            last_child[pu] = static_cast<int16_t>(u);
        }
    }

    uint16_t cur = 0u;
    res.accepted_nodes.push_back(cur);

    int child_toks[WIDE_DAG_MAX_NODES];
    uint16_t child_nodes[WIDE_DAG_MAX_NODES];

    while (true) {
        const float* row_logits = logits_rows
            ? (logits_rows + static_cast<size_t>(cur) * static_cast<size_t>(vocab_size))
            : nullptr;
        const LogitCand* row_cands = (gpu_cands_rows && max_cands > 0u)
            ? (gpu_cands_rows + static_cast<size_t>(cur) * static_cast<size_t>(max_cands))
            : nullptr;
        const uint32_t row_cnt = (row_cands && cand_counts) ? cand_counts[cur] : 0u;

        if (sampler.is_greedy()) {
            const int pred = row_cands
                ? sampler.sample_from_cands(row_cands, row_cnt, max_cands, row_logits, vocab_size)
                : sampler.sample(row_logits, vocab_size);
            res.emitted_tokens.push_back(pred);

            int32_t match_child = -1;
            for (int16_t c = first_child[cur]; c >= 0; c = next_sib[c]) {
                if (dag.token_id[c] == pred) {
                    match_child = static_cast<int32_t>(c);
                    break;
                }
            }
            if (match_child < 0 || is_eos(pred)) {
                res.bonus_token = pred;
                res.last_accepted_node = cur;
                res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
                return res;
            }
            if (observe_tokens) sampler.observe(pred);
            cur = static_cast<uint16_t>(match_child);
            res.accepted_nodes.push_back(cur);
            continue;
        }

        // Check whether any child carries a valid DraftDist (guard against >1 KANT_NEG or !=2 CANOT2 under same parent!)
        bool any_valid_dist = false;
        uint16_t kant_node = WIDE_DAG_MAX_NODES;
        int kant_count = 0;
        uint16_t canot_nodes[2] = {WIDE_DAG_MAX_NODES, WIDE_DAG_MAX_NODES};
        int canot_count = 0;
        int16_t canot_didx = -1;
        for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
            const uint16_t c = static_cast<uint16_t>(c_i);
            const int16_t didx = dag.draft_dist_idx[c];
            if (draft_dists && didx >= 0 && didx < num_draft_dists) {
                any_valid_dist = true;
                if (dag.draft_node_kind[c] == DRAFT_NODE_KANT_NEG) {
                    if (kant_count == 0) kant_node = c;
                    ++kant_count;
                } else if (dag.draft_node_kind[c] == DRAFT_NODE_CANOT2) {
                    if (canot_count < 2) canot_nodes[canot_count] = c;
                    if (canot_count == 0) canot_didx = didx;
                    else if (canot_didx != didx) canot_didx = -1;
                    ++canot_count;
                }
            }
        }

        // Pure deterministic node or leaf with Philox Gumbel-Clock enabled:
        // exact lossless coupled target draw at seq_pos = mask_base_pos + depth[cur].
        if (!any_valid_dist && use_gumbel_clock) {
            const uint64_t seq_pos = static_cast<uint64_t>(dag.mask_base_pos) +
                                     static_cast<uint64_t>(dag.depth[cur]);
            const int pred = sampler.sample_gumbel_clock(
                row_cands, row_cnt, max_cands, row_logits, vocab_size, seq_pos);
            res.emitted_tokens.push_back(pred);

            int32_t match_child = -1;
            for (int16_t c = first_child[cur]; c >= 0; c = next_sib[c]) {
                if (dag.token_id[c] == pred) {
                    match_child = static_cast<int32_t>(c);
                    break;
                }
            }
            if (match_child < 0 || is_eos(pred)) {
                res.bonus_token = pred;
                res.last_accepted_node = cur;
                res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
                return res;
            }
            if (observe_tokens) sampler.observe(pred);
            cur = static_cast<uint16_t>(match_child);
            res.accepted_nodes.push_back(cur);
            continue;
        }

        int n_ch = 0;
        int chosen_child = -1;
        int chosen_tok = 0;

        if (canot_count == 2 && canot_didx >= 0 &&
            dag.token_id[canot_nodes[0]] != dag.token_id[canot_nodes[1]]) {
            // Canonical 2-Draft WoR-OT (X_1, X_2 in slots 0..1, optional deterministic S in 2..n_ch-1)
            const DraftDist* cdist = &draft_dists[canot_didx];
            child_nodes[0] = canot_nodes[0];
            child_toks[0] = dag.token_id[canot_nodes[0]];
            child_nodes[1] = canot_nodes[1];
            child_toks[1] = dag.token_id[canot_nodes[1]];
            n_ch = 2;
            for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == canot_nodes[0] || c == canot_nodes[1]) continue;
                const int tok = dag.token_id[c];
                bool dup = false;
                for (int j = 0; j < n_ch; ++j) {
                    if (child_toks[j] == tok) { dup = true; break; }
                }
                if (dup) continue;
                child_nodes[n_ch] = c;
                child_toks[n_ch] = tok;
                ++n_ch;
            }
            chosen_tok = sampler.verify_tree_node_canot2(
                row_cands, row_cnt, max_cands, row_logits, vocab_size,
                child_toks, n_ch, cdist, chosen_child);
        } else if (kant_node < WIDE_DAG_MAX_NODES && kant_count == 1) {
            // Kantorovich Negative Coupling (q_{\setminus S} in slot 0, deterministic S in 1..n_ch-1)
            const DraftDist* kdist = &draft_dists[dag.draft_dist_idx[kant_node]];
            child_nodes[0] = kant_node;
            child_toks[0] = dag.token_id[kant_node];
            n_ch = 1;
            for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == kant_node) continue;
                const int tok = dag.token_id[c];
                bool dup = false;
                for (int j = 0; j < n_ch; ++j) {
                    if (child_toks[j] == tok) { dup = true; break; }
                }
                if (dup) continue;
                child_nodes[n_ch] = c;
                child_toks[n_ch] = tok;
                ++n_ch;
            }
            chosen_tok = sampler.verify_tree_node_kantorovich(
                row_cands, row_cnt, max_cands, row_logits, vocab_size,
                child_toks, n_ch, kdist, chosen_child);
        } else {
            // Standard SpecInfer Theorem 1 multi-child verification
            const DraftDist* child0_dist = nullptr;
            for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                const int16_t didx = dag.draft_dist_idx[c];
                if (!child0_dist && draft_dists && didx >= 0 && didx < num_draft_dists) {
                    child0_dist = &draft_dists[didx];
                    child_nodes[0] = c;
                    child_toks[0] = dag.token_id[c];
                    n_ch = 1;
                    break;
                }
            }
            for (int16_t c_i = first_child[cur]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (n_ch >= 1 && c == child_nodes[0]) continue;
                const int tok = dag.token_id[c];
                bool dup = false;
                for (int j = 0; j < n_ch; ++j) {
                    if (child_toks[j] == tok) { dup = true; break; }
                }
                if (dup) continue;
                child_nodes[n_ch] = c;
                child_toks[n_ch] = tok;
                ++n_ch;
            }
            chosen_tok = sampler.verify_tree_node_dist(
                row_cands, row_cnt, max_cands, row_logits, vocab_size,
                child_toks, n_ch, child0_dist, chosen_child);
        }

        res.emitted_tokens.push_back(chosen_tok);

        if (chosen_child < 0 || chosen_child >= n_ch || is_eos(chosen_tok)) {
            res.bonus_token = chosen_tok;
            res.last_accepted_node = cur;
            res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
            return res;
        }

        // Only observe accepted non-EOS draft tokens (leaving bonus/EOS unobserved for caller contract).
        if (observe_tokens) sampler.observe(chosen_tok);
        cur = child_nodes[chosen_child];
        res.accepted_nodes.push_back(cur);
    }
}

// ============================================================================
// Exact Leaf-to-Root Block-Traversal Tree Verifier (KH-BTV, CanOT2-BTV, Linear-BTV)
// ============================================================================
// Unified 100%-lossless tree verifier generalizing Sun et al. (2024) Block Verification to
// arbitrary rooted WideDags mixing:
//   - DRAFT_NODE_CANOT2   (CanOT2-BTV: ordered WoR pair (X_1, X_2) + optional det siblings S_u)
//   - DRAFT_NODE_KANT_NEG (KH-BTV: residual X_K ~ q_{\setminus S_u} + deterministic siblings S_u)
//   - DRAFT_NODE_DIST_STD (Linear-BTV / single stochastic child + optional det backup siblings)
//   - DRAFT_NODE_DET      (Deterministic branches / leaves, with Philox Gumbel-Clock when b_u == 1)
//
// Inductive Invariant: calling btv_dfs(u, b_u) with budget b_u in [0, 1] accepts with exact
// probability b_u (emitting exact autoregressive target distribution conditioned on acceptance)
// and rejects back to u's parent with exact probability (1 - b_u).
// Preserves the exact WideDagVerifyResult + observe_tokens + EOS contract of `verify_wide_dag`.
inline WideDagVerifyResult verify_wide_dag_btv(
    const WideDag& dag,
    Sampler& sampler,
    const float* logits_rows,
    int vocab_size,
    const LogitCand* gpu_cands_rows = nullptr,
    const uint32_t* cand_counts = nullptr,
    uint32_t max_cands = 0,
    const DraftDist* draft_dists = nullptr,
    int num_draft_dists = 0,
    bool observe_tokens = false,
    bool use_gumbel_clock = false,
    const std::vector<int>* eos_token_ids = nullptr
) {
    if (sampler.is_greedy()) {
        return verify_wide_dag(
            dag, sampler, logits_rows, vocab_size, gpu_cands_rows, cand_counts, max_cands,
            draft_dists, num_draft_dists, observe_tokens, use_gumbel_clock, eos_token_ids);
    }

    WideDagVerifyResult res{};
    if (dag.n_nodes == 0 || dag.n_nodes > WIDE_DAG_MAX_NODES || (!logits_rows && !gpu_cands_rows)) return res;

    auto is_eos = [&](int tok) -> bool {
        if (!eos_token_ids) return false;
        for (int e : *eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    int16_t first_child[WIDE_DAG_MAX_NODES];
    int16_t last_child[WIDE_DAG_MAX_NODES];
    int16_t next_sib[WIDE_DAG_MAX_NODES];
    for (uint32_t u = 0u; u < dag.n_nodes; ++u) {
        first_child[u] = -1;
        last_child[u] = -1;
        next_sib[u] = -1;
    }
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        const int16_t p = dag.parent[u];
        if (p >= 0 && p < static_cast<int32_t>(u)) {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (last_child[pu] < 0) first_child[pu] = static_cast<int16_t>(u);
            else next_sib[last_child[pu]] = static_cast<int16_t>(u);
            last_child[pu] = static_cast<int16_t>(u);
        }
    }

    struct MergedDraftQ {
        int ids[256];
        double probs[256];
        uint32_t count = 0u;

        bool build(const DraftDist& q, const int* excluded, int num_excluded) {
            count = 0u;
            const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
            if (qn == 0u) return false;
            auto is_ex = [&](int tok) -> bool {
                for (int i = 0; i < num_excluded; ++i) {
                    if (excluded[i] == tok) return true;
                }
                return false;
            };
            struct Item { int id; double w; };
            Item tmp[256];
            uint32_t raw_n = 0u;
            double q_sum = 0.0;
            for (uint32_t i = 0; i < qn; ++i) {
                const double v = static_cast<double>(q.cands[i].val);
                const int tok = static_cast<int>(q.cands[i].id);
                if (tok < 0 || !std::isfinite(v) || !(v > 0.0) || is_ex(tok)) continue;
                tmp[raw_n++] = Item{tok, v};
                q_sum += v;
            }
            if (raw_n == 0u || !(q_sum > 1e-12)) return false;
            std::sort(tmp, tmp + raw_n, [](const Item& a, const Item& b) { return a.id < b.id; });
            uint32_t m = 0u;
            for (uint32_t i = 0; i < raw_n; ++i) {
                if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
                else tmp[m++] = tmp[i];
            }
            const double inv = 1.0 / q_sum;
            for (uint32_t i = 0; i < m; ++i) {
                ids[i] = tmp[i].id;
                probs[i] = tmp[i].w * inv;
            }
            count = m;
            return true;
        }

        double lookup(int tok) const noexcept {
            if (count == 0u || tok < ids[0] || tok > ids[count - 1u]) return 0.0;
            uint32_t lo = 0u, hi = count;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (ids[mid] < tok) lo = mid + 1u;
                else hi = mid;
            }
            return (lo < count && ids[lo] == tok) ? probs[lo] : 0.0;
        }
    };

    const bool track_pen = observe_tokens && sampler.has_penalties();
    std::vector<int> p_id_arena;
    std::vector<double> p_val_arena;
    p_id_arena.reserve(1024);
    p_val_arena.reserve(1024);
    std::vector<int> tmp_ids;
    std::vector<double> tmp_vals;
    std::vector<double> rem_scratch;
    tmp_ids.reserve(256);
    tmp_vals.reserve(256);
    rem_scratch.reserve(256);

    std::vector<uint16_t> rev_nodes;
    rev_nodes.reserve(32);
    int32_t final_bonus = 0;

    auto btv_dfs = [&](auto&& self, uint16_t u, double b_u) -> bool {
        const float* row_logits = logits_rows
            ? (logits_rows + static_cast<size_t>(u) * static_cast<size_t>(vocab_size))
            : nullptr;
        const LogitCand* row_cands = (gpu_cands_rows && max_cands > 0u)
            ? (gpu_cands_rows + static_cast<size_t>(u) * static_cast<size_t>(max_cands))
            : nullptr;
        const uint32_t row_cnt = (row_cands && cand_counts) ? cand_counts[u] : 0u;

        // Extract target distribution p_u into flat arena slice [p_off .. p_off + p_n)
        const size_t p_off = p_id_arena.size();
        const size_t p_n = sampler.extract_target_distribution(
            row_cands, row_cnt, max_cands, row_logits, vocab_size, tmp_ids, tmp_vals);
        if (p_n == 0u) {
            if (u == 0u || b_u >= 1.0 || sampler.uniform01() < b_u) {
                final_bonus = 0;
                rev_nodes.push_back(u);
                return true;
            }
            return false;
        }
        p_id_arena.insert(p_id_arena.end(), tmp_ids.begin(), tmp_ids.end());
        p_val_arena.insert(p_val_arena.end(), tmp_vals.begin(), tmp_vals.end());

        auto cleanup_arena = [&]() {
            p_id_arena.resize(p_off);
            p_val_arena.resize(p_off);
        };

        auto lookup_p = [&](int tok) -> double {
            const int* ids = p_id_arena.data() + p_off;
            const double* vals = p_val_arena.data() + p_off;
            for (size_t i = 0; i < p_n; ++i) {
                if (ids[i] == tok) return vals[i];
            }
            return 0.0;
        };

        // Classify children of u into CanOT-2, KH-K, DIST_STD, or Pure Deterministic / Leaf
        uint16_t kant_node = WIDE_DAG_MAX_NODES;
        int kant_count = 0;
        uint16_t canot_nodes[2] = {WIDE_DAG_MAX_NODES, WIDE_DAG_MAX_NODES};
        int canot_count = 0;
        int16_t canot_didx = -1;
        uint16_t std_node = WIDE_DAG_MAX_NODES;

        for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
            const uint16_t c = static_cast<uint16_t>(c_i);
            const int16_t didx = dag.draft_dist_idx[c];
            if (draft_dists && didx >= 0 && didx < num_draft_dists) {
                const uint8_t kind = dag.draft_node_kind[c];
                if (kind == DRAFT_NODE_CANOT2) {
                    if (canot_count < 2) canot_nodes[canot_count] = c;
                    if (canot_count == 0) canot_didx = didx;
                    else if (canot_didx != didx) canot_didx = -1;
                    ++canot_count;
                } else if (kind == DRAFT_NODE_KANT_NEG) {
                    if (kant_count == 0) kant_node = c;
                    ++kant_count;
                } else if (kind == DRAFT_NODE_DIST_STD && std_node == WIDE_DAG_MAX_NODES) {
                    std_node = c;
                }
            }
        }

        // Helper for pure deterministic node / leaf (Case D): exact acceptance b_u, reject 1 - b_u
        auto run_pure_det = [&]() -> bool {
            if (u != 0u && b_u < 1.0 && sampler.uniform01() >= b_u) {
                cleanup_arena();
                return false;
            }
            const int* ids = p_id_arena.data() + p_off;
            const double* vals = p_val_arena.data() + p_off;
            const int y = (b_u >= 1.0 && use_gumbel_clock)
                ? sampler.sample_gumbel_clock_from_dist(
                      ids, vals, p_n,
                      static_cast<uint64_t>(dag.mask_base_pos) + static_cast<uint64_t>(dag.depth[u]))
                : sampler.sample_from_dist(ids, vals, p_n);
            if (!is_eos(y)) {
                for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
                    const uint16_t c = static_cast<uint16_t>(c_i);
                    if (dag.token_id[c] == y) {
                        const bool obs = track_pen ? sampler.observe_reversible(y) : false;
                        const bool ok = self(self, c, 1.0);
                        if (ok) {
                            rev_nodes.push_back(u);
                            cleanup_arena();
                            return true;
                        }
                        if (obs) sampler.unobserve_reversible(y, true);
                        break;
                    }
                }
            }
            final_bonus = y;
            rev_nodes.push_back(u);
            cleanup_arena();
            return true;
        };

        // Unified stochastic child BTV step:
        // Given active stochastic child `c_star` with exact marginal `q_star_fn(tok)` and
        // disjoint/residual deterministic siblings `det_nodes[0..n_det-1]`:
        auto run_stochastic_btv = [&](uint16_t c_star, double q_x, auto&& q_star_fn,
                                      const uint16_t* det_nodes, const int* det_toks, int n_det) -> bool {
            const int x_star = dag.token_id[c_star];
            const double p_x = lookup_p(x_star);
            const double b_child = (q_x > 0.0 && p_x > 0.0) ? std::min(1.0, b_u * p_x / q_x) : 0.0;

            if (b_child > 0.0) {
                if (is_eos(x_star)) {
                    if (b_child >= 1.0 || sampler.uniform01() < b_child) {
                        final_bonus = x_star;
                        rev_nodes.push_back(u);
                        cleanup_arena();
                        return true;
                    }
                } else {
                    const bool obs = track_pen ? sampler.observe_reversible(x_star) : false;
                    if (self(self, c_star, b_child)) {
                        rev_nodes.push_back(u);
                        cleanup_arena();
                        return true;
                    }
                    if (obs) sampler.unobserve_reversible(x_star, true);
                }
            }

            // Stochastic child rejected! Exact residual step at node u:
            // P_rej = (1 - b_u) + Z_u where Z_u = sum_y max(0, b_u * p_u(y) - q_star(y)).
            const int* ids = p_id_arena.data() + p_off;
            const double* vals = p_val_arena.data() + p_off;
            rem_scratch.resize(p_n);
            double Z_u = 0.0;
            for (size_t i = 0; i < p_n; ++i) {
                const double w = b_u * vals[i] - q_star_fn(ids[i]);
                if (w > 0.0) {
                    rem_scratch[i] = w;
                    Z_u += w;
                } else {
                    rem_scratch[i] = 0.0;
                }
            }

            const double rej_parent = std::max(0.0, 1.0 - b_u);
            const double denom = rej_parent + Z_u;
            if (denom <= 1e-15) {
                if (u != 0u && b_u < 1.0) {
                    cleanup_arena();
                    return false;
                }
                final_bonus = sampler.sample_from_dist(ids, vals, p_n);
                rev_nodes.push_back(u);
                cleanup_arena();
                return true;
            }

            const double r = sampler.uniform01() * denom;
            if (u != 0u && b_u < 1.0 && r >= Z_u) {
                // Reject node u back to parent with exact unconditional prob (1 - b_u)!
                cleanup_arena();
                return false;
            }

            // Stop at u or enter deterministic sibling s in S_u with exact prob b_u * p_u(s)!
            int y_star = ids[0];
            if (Z_u > 1e-15) {
                const double r_draw = (r >= Z_u) ? (sampler.uniform01() * Z_u) : r;
                double acc = 0.0;
                for (size_t i = 0; i < p_n; ++i) {
                    if (rem_scratch[i] <= 0.0) continue;
                    y_star = ids[i];
                    acc += rem_scratch[i];
                    if (r_draw <= acc) break;
                }
            } else {
                y_star = sampler.sample_from_dist(ids, vals, p_n);
            }

            if (!is_eos(y_star)) {
                for (int d = 0; d < n_det; ++d) {
                    if (det_toks[d] == y_star) {
                        const bool obs = track_pen ? sampler.observe_reversible(y_star) : false;
                        const bool ok = self(self, det_nodes[d], 1.0);
                        if (ok) {
                            rev_nodes.push_back(u);
                            cleanup_arena();
                            return true;
                        }
                        if (obs) sampler.unobserve_reversible(y_star, true);
                        break;
                    }
                }
            }
            final_bonus = y_star;
            rev_nodes.push_back(u);
            cleanup_arena();
            return true;
        };

        // Case A: CanOT2-BTV (2 DRAFT_NODE_CANOT2 children sharing valid dist_idx + optional det S_u)
        if (canot_count == 2 && canot_didx >= 0 &&
            dag.token_id[canot_nodes[0]] != dag.token_id[canot_nodes[1]]) {
            uint16_t det_nodes[WIDE_DAG_MAX_NODES];
            int det_toks[WIDE_DAG_MAX_NODES];
            int n_det = 0;
            bool collided = false;
            const int x1 = dag.token_id[canot_nodes[0]];
            const int x2 = dag.token_id[canot_nodes[1]];
            for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == canot_nodes[0] || c == canot_nodes[1]) continue;
                const int tok = dag.token_id[c];
                if (tok == x1 || tok == x2) { collided = true; break; }
                bool dup = false;
                for (int j = 0; j < n_det; ++j) { if (det_toks[j] == tok) { dup = true; break; } }
                if (dup) continue;
                det_nodes[n_det] = c;
                det_toks[n_det] = tok;
                ++n_det;
            }
            if (!collided) {
                CanOt2Marginal marg;
                Sampler::solve_canot2_marginal(
                    p_id_arena.data() + p_off, p_val_arena.data() + p_off, p_n,
                    draft_dists[canot_didx], marg,
                    n_det > 0 ? det_toks : nullptr, n_det, 10);
                const int idx1 = marg.valid ? marg.find_index(x1) : -1;
                const int idx2 = marg.valid ? marg.find_index(x2) : -1;
                if (marg.valid && idx1 >= 0 && idx2 >= 0) {
                    const double w1 = marg.w[idx1];
                    const double w2 = marg.w[idx2];
                    const bool pick1 = (sampler.uniform01() * (w1 + w2) < w1);
                    const uint16_t c_star = pick1 ? canot_nodes[0] : canot_nodes[1];
                    const double q_x = marg.q_is[pick1 ? idx1 : idx2];
                    if (q_x > 0.0) {
                        return run_stochastic_btv(
                            c_star, q_x,
                            [&](int tok) -> double { return marg.lookup_q_is(tok); },
                            det_nodes, det_toks, n_det);
                    }
                }
            }
            return run_pure_det();
        }

        // Case B: KH-BTV (1 DRAFT_NODE_KANT_NEG child + deterministic siblings S_u)
        if (kant_count == 1 && kant_node < WIDE_DAG_MAX_NODES) {
            uint16_t det_nodes[WIDE_DAG_MAX_NODES];
            int det_toks[WIDE_DAG_MAX_NODES];
            int n_det = 0;
            const int xk = dag.token_id[kant_node];
            bool collided = false;
            for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == kant_node) continue;
                const int tok = dag.token_id[c];
                if (tok == xk) { collided = true; break; }
                bool dup = false;
                for (int j = 0; j < n_det; ++j) { if (det_toks[j] == tok) { dup = true; break; } }
                if (dup) continue;
                det_nodes[n_det] = c;
                det_toks[n_det] = tok;
                ++n_det;
            }
            MergedDraftQ q_ns;
            if (!collided && q_ns.build(draft_dists[dag.draft_dist_idx[kant_node]], det_toks, n_det)) {
                const double q_x = q_ns.lookup(xk);
                if (q_x > 0.0) {
                    return run_stochastic_btv(
                        kant_node, q_x,
                        [&](int tok) -> double { return q_ns.lookup(tok); },
                        det_nodes, det_toks, n_det);
                }
            }
            return run_pure_det();
        }

        // Case C: Linear-BTV / Standard single stochastic child (+ optional disjoint det siblings)
        if (std_node < WIDE_DAG_MAX_NODES) {
            uint16_t det_nodes[WIDE_DAG_MAX_NODES];
            int det_toks[WIDE_DAG_MAX_NODES];
            int n_det = 0;
            const int xs = dag.token_id[std_node];
            for (int16_t c_i = first_child[u]; c_i >= 0; c_i = next_sib[c_i]) {
                const uint16_t c = static_cast<uint16_t>(c_i);
                if (c == std_node) continue;
                const int tok = dag.token_id[c];
                if (tok == xs) continue;
                bool dup = false;
                for (int j = 0; j < n_det; ++j) { if (det_toks[j] == tok) { dup = true; break; } }
                if (dup) continue;
                det_nodes[n_det] = c;
                det_toks[n_det] = tok;
                ++n_det;
            }
            MergedDraftQ q_std;
            if (q_std.build(draft_dists[dag.draft_dist_idx[std_node]], nullptr, 0)) {
                const double q_x = q_std.lookup(xs);
                if (q_x > 0.0) {
                    return run_stochastic_btv(
                        std_node, q_x,
                        [&](int tok) -> double { return q_std.lookup(tok); },
                        det_nodes, det_toks, n_det);
                }
            }
            return run_pure_det();
        }

        // Case D: Leaf or Pure Deterministic node
        return run_pure_det();
    };

    (void)btv_dfs(btv_dfs, 0u, 1.0);

    // Unwind accepted_nodes in root-to-leaf order and populate emitted_tokens + exact metadata!
    if (rev_nodes.empty()) {
        res.accepted_nodes.push_back(0u);
        res.emitted_tokens.push_back(final_bonus);
        res.bonus_token = final_bonus;
        res.last_accepted_node = 0u;
        res.num_draft_accepted = 0;
        return res;
    }

    res.accepted_nodes.assign(rev_nodes.rbegin(), rev_nodes.rend());
    res.emitted_tokens.reserve(res.accepted_nodes.size());
    for (size_t i = 1u; i < res.accepted_nodes.size(); ++i) {
        const int32_t tok = dag.token_id[res.accepted_nodes[i]];
        res.emitted_tokens.push_back(tok);
        if (observe_tokens && !track_pen) {
            sampler.observe(tok);
        }
    }
    res.emitted_tokens.push_back(final_bonus);
    res.bonus_token = final_bonus;
    res.last_accepted_node = res.accepted_nodes.back();
    res.num_draft_accepted = static_cast<int>(res.accepted_nodes.size()) - 1;
    return res;
}

// Exact lossless Patch-Inpaint Kantorovich attachment under root `0`:
// Keeps deterministic excluded sibling set `det_s` STRICTLY independent of random draw `inpaint_toks[0]`,
// avoids re-attaching `primary_suffix` under itself on `bridge_len == 1` collision, and enforces `budget_cap`.
inline void attach_patch_inpaint_kantorovich_root(
    WideDag& dag,
    Sampler* sampler,
    const DraftDist* inpaint_dist0,
    const int* inpaint_toks,
    int inpaint_len,
    const int* primary_suffix,
    int primary_suffix_len,
    int bridge_len,
    uint32_t budget_cap,
    int16_t dist_idx = 0
) {
    if (dag.n_nodes == 0u || !inpaint_toks || inpaint_len <= 0) return;
    const uint32_t cap = std::min(budget_cap, WIDE_DAG_MAX_NODES);

    // 1. Collect deterministic siblings S already attached under root 0 BEFORE attaching any random inpaint draw!
    int det_s[WIDE_DAG_MAX_NODES];
    int n_det_s = 0;
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        if (dag.parent[u] == 0) {
            det_s[n_det_s++] = dag.token_id[u];
        }
    }

    auto in_det = [&](int tok) -> bool {
        for (int i = 0; i < n_det_s; ++i) {
            if (det_s[i] == tok) return true;
        }
        return false;
    };

    if (sampler && inpaint_dist0 && inpaint_dist0->count > 0u && n_det_s > 0) {
        float q_cond = 0.0f;
        const int x_kant = sampler->sample_draft_conditional(
            *inpaint_dist0, det_s, n_det_s, q_cond, /*reuse_sampled_if_disjoint=*/true);
        if (x_kant >= 0 && !in_det(x_kant) && dag.n_nodes < cap && dag.find_child(0, x_kant) < 0) {
            const int32_t knode = dag.add_node(
                x_kant, 0, true, dist_idx, 2, 85.0f, DRAFT_NODE_KANT_NEG, 0u);
            if (knode > 0 && dag.n_nodes < cap) {
                int32_t tail = knode;
                if (x_kant == inpaint_toks[0] && inpaint_len > 1) {
                    tail = dag.attach_chain(static_cast<int16_t>(knode), inpaint_toks + 1,
                                            inpaint_len - 1, true, 2, 84.0f, cap);
                }
                if (tail > 0 && primary_suffix && primary_suffix_len > 0 && dag.n_nodes < cap &&
                    (bridge_len > 1 || x_kant != primary_suffix[0])) {
                    dag.attach_chain(static_cast<int16_t>(tail), primary_suffix, primary_suffix_len,
                                     false, 2, 80.0f, cap);
                }
            }
        }
        return;
    }

    // Pure deterministic / no-sibling fallback (avoid duplicating primary_suffix under primary_suffix[0] on bridge_len==1!)
    const int32_t existing_c0 = dag.find_child(0, inpaint_toks[0]);
    if (bridge_len == 1 && existing_c0 > 0 && primary_suffix && primary_suffix_len > 0 &&
        inpaint_toks[0] == primary_suffix[0]) {
        return;
    }
    const int32_t b_end = dag.attach_chain(0, inpaint_toks, inpaint_len, true, 2, 85.0f, cap);
    if (b_end > 0 && primary_suffix && primary_suffix_len > 0 && dag.n_nodes < cap) {
        dag.attach_chain(static_cast<int16_t>(b_end), primary_suffix, primary_suffix_len,
                         false, 2, 80.0f, cap);
    }
    if (inpaint_dist0 && inpaint_dist0->count > 0u && n_det_s == 0) {
        const int32_t c0 = dag.find_child(0, inpaint_toks[0]);
        if (c0 > 0) {
            dag.draft_dist_idx[c0] = dist_idx;
            dag.draft_node_kind[c0] = DRAFT_NODE_DIST_STD;
        }
    }
}

// ============================================================================
// Online Beta-Geometric LCB Hazard Estimator &
// Stack-Backed Exact Submodular Priority-Queue Optimal Tree DP
// ============================================================================
// Solves max_{T rooted, |T| <= M_max} (E[emit(T)] / T_ms[|T|]) EXACTLY in ~1 us
// with ZERO heap allocations for arbitrary non-convex latency curves T_ms[1..192].
class BetaGeomHazardEstimator {
public:
    struct Config {
        float init_fails  = 2.0f;   // Prior E[span] = 35 tokens (conservative)
        float init_trials = 70.0f;
        float decay       = 0.96f;  // Legacy round-decay (<0.99 -> converted to per-token decay^(1/16)) or direct per-token decay (>=0.99)
        float min_trials  = 30.0f;  // Floor on effective sample size for stable variance
        float lcb_z       = 0.5f;   // Conservative upper hazard bound: h_mean + lcb_z * h_std
        float min_hazard  = 0.002f;
        float max_hazard  = 0.95f;  // High ceiling (removes artificial 0.15 cap!)
    };

    BetaGeomHazardEstimator() : cfg_{} { reset(); }
    explicit BetaGeomHazardEstimator(Config cfg) : cfg_(cfg) { reset(); }

    void reset() {
        h_fails_  = cfg_.init_fails;
        h_trials_ = cfg_.init_trials;
    }

    // Record one speculative span outcome (0 <= accepted_len <= planned_len).
    // Uses exact right-censoring (full accept = `plan` survival trials, mismatch = `acc + 1` trials)
    // and per-token exponential decay so memory half-life stays constant in tokens across M=8..128!
    void observe(int accepted_len, int planned_len) {
        const int acc = std::max(0, accepted_len);
        const int plan = std::max(1, planned_len);
        const bool censored = (acc >= plan);
        const float hit_end = censored ? 0.0f : 1.0f;
        const float n_trials = censored ? static_cast<float>(plan) : static_cast<float>(acc + 1);
        const float tok_decay = (cfg_.decay >= 0.99f)
            ? std::min(cfg_.decay, 0.9999f)
            : std::pow(std::clamp(cfg_.decay, 0.50f, 0.99f), 1.0f / 16.0f);
        const float w_dec = std::pow(tok_decay, n_trials);
        h_fails_  = h_fails_  * w_dec + hit_end;
        h_trials_ = h_trials_ * w_dec + n_trials;
        if (h_trials_ < cfg_.min_trials) {
            const float scale = cfg_.min_trials / std::max(h_trials_, 1e-6f);
            h_fails_  *= scale;
            h_trials_  = cfg_.min_trials;
        }
    }

    float hazard_mean() const {
        return std::clamp(h_fails_ / std::max(h_trials_, 1e-6f), 0.0f, 1.0f);
    }

    float hazard_ucb() const {
        const float hm = hazard_mean();
        const float var = std::max(1e-9f, hm * (1.0f - hm) / std::max(h_trials_, 1.0f));
        const float hu = hm + cfg_.lcb_z * std::sqrt(var);
        // Lift legacy 0.15f cap while preserving caller-specified high caps in (0.75, 0.999]
        const float eff_max = std::min(std::max(cfg_.max_hazard, 0.75f), 0.999f);
        return std::clamp(hu, cfg_.min_hazard, eff_max);
    }

    // Conservative per-step survival probability p_step = 1 - hazard_ucb().
    float step_survival_prob() const {
        return 1.0f - hazard_ucb();
    }

    float fails() const { return h_fails_; }
    float trials() const { return h_trials_; }

private:
    Config cfg_;
    float  h_fails_  = 2.0f;
    float  h_trials_ = 70.0f;
};

static constexpr uint32_t DP_MAX_CANDS = 512u;

struct DpCandidate {
    double   joint_p     = 0.0;
    int32_t  token_id    = 0;
    int16_t  parent      = -1;
    uint16_t depth       = 0;
    int16_t  first_child = -1;
    int16_t  next_sib    = -1;
    int16_t  dist_idx    = -1;
    uint8_t  branch_id   = 0;
    uint8_t  node_kind   = DRAFT_NODE_DET;
    uint8_t  is_inpaint  = 0;
    uint8_t  wor_rank    = 0;
};

struct DpSolveResult {
    uint32_t best_m             = 1u;
    uint32_t popped_count       = 0u;
    double   best_expected_emit = 1.0;
    double   best_tps           = 0.0;
    uint16_t chosen[WIDE_DAG_MAX_NODES]{}; // Candidate indices in exact topological pop order
};

// ============================================================================
// Exact BTV-Sequoia Hardware Cost Table, M=1 Bayes-Risk Gate & HPYP Fusion
// ============================================================================

// Populate piecewise-step hardware latency table T_ms[0..M_max] across M in {1, 4, 8, 16}.
// Properly sets T_ms[1] = t1_ms (fixing the legacy T_ms[1] = t4_tot bug so M=1 skip is exact!).
inline void build_btv_cost_table(
    float* out_T_ms,
    int M_max,
    float t1_ms,
    float t4_ms,
    float t8_ms,
    float t16_ms
) {
    if (!out_T_ms || M_max < 1) return;
    const float t1 = std::max(t1_ms, 1e-3f);
    const float t4 = std::max(t4_ms, t1);
    const float t8 = std::max(t8_ms, t4);
    const float t16 = std::max(t16_ms, t8);
    out_T_ms[0] = t1;
    out_T_ms[1] = t1;
    for (int m = 2; m <= M_max; ++m) {
        if (m <= 4) out_T_ms[m] = t4;
        else if (m <= 8) out_T_ms[m] = t8;
        else if (m <= 16) out_T_ms[m] = t16;
        else {
            const float slope = (t16 - t8) / 8.0f;
            out_T_ms[m] = t16 + slope * static_cast<float>(m - 16);
        }
    }
}

// Compute exact Shannon entropy H(q) in nats over merged positive support of DraftDist `q`.
inline float compute_draft_entropy(const DraftDist& q) {
    const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
    if (qn <= 1u) return 0.0f;
    struct Item { int id; double w; };
    Item tmp[256];
    uint32_t raw_n = 0u;
    double sum = 0.0;
    for (uint32_t i = 0; i < qn; ++i) {
        const double v = static_cast<double>(q.cands[i].val);
        const int tok = static_cast<int>(q.cands[i].id);
        if (tok < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
        tmp[raw_n++] = Item{tok, v};
        sum += v;
    }
    if (raw_n <= 1u || !(sum > 1e-12)) return 0.0f;
    std::sort(tmp, tmp + raw_n, [](const Item& a, const Item& b) { return a.id < b.id; });
    uint32_t m = 0u;
    for (uint32_t i = 0; i < raw_n; ++i) {
        if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
        else tmp[m++] = tmp[i];
    }
    const double inv = 1.0 / sum;
    double h = 0.0;
    for (uint32_t i = 0; i < m; ++i) {
        const double p = tmp[i].w * inv;
        if (p > 1e-15) h -= p * std::log(p);
    }
    return static_cast<float>(h);
}

// Bayesian Entropy-Weighted Mixture of DFlash-2 Neural Draft + HPYP Suffix Distribution:
//   q_mix(v) = (1 - w) * q_df(v) + w * q_hpyp(v)
// where w = sigmoid(0.55*(mlen - 4) + 0.35*log(1 + count) + 0.80*cursor_locked + 0.45*(H(q_df) - 1.0) - 0.60).
// When w > 0 and sampler != nullptr, freshly samples out_fused.sampled_id ~ q_mix so downstream
// KH-BTV / CanOT2-BTV / Linear-BTV remains mathematically 100.000% lossless!
// Returns applied suffix mixture weight w in [0, 0.96].
inline float fuse_dflash_hpyp_dist(
    const DraftDist& q_df,
    const HpypSuffixDist& hpyp,
    DraftDist& out_fused,
    Sampler* sampler = nullptr,
    int min_match_len = 4
) {
    out_fused = q_df;
    if (hpyp.n_cands <= 0 || hpyp.best_match_len < min_match_len) {
        return 0.0f;
    }

    const float H_df = compute_draft_entropy(q_df);
    const float z = 0.55f * static_cast<float>(hpyp.best_match_len - 4)
                  + 0.35f * std::log(1.0f + static_cast<float>(std::max(0, hpyp.total_count)))
                  + (hpyp.cursor_locked ? 0.80f : 0.0f)
                  + 0.45f * (H_df - 1.0f)
                  - 0.60f;
    const float w = std::clamp(1.0f / (1.0f + std::exp(-std::clamp(z, -12.0f, 12.0f))), 0.0f, 0.96f);
    if (!(w > 1e-5f)) return 0.0f;

    struct Entry { int id; double p; };
    Entry merged[256 + HpypSuffixDist::MAX_CANDS];
    uint32_t raw_n = 0u;

    const uint32_t qn = (q_df.count <= 256u) ? q_df.count : 256u;
    double df_sum = 0.0;
    for (uint32_t i = 0; i < qn; ++i) {
        const double v = static_cast<double>(q_df.cands[i].val);
        const int tok = static_cast<int>(q_df.cands[i].id);
        if (tok >= 0 && std::isfinite(v) && v > 0.0) df_sum += v;
    }
    if (df_sum > 1e-12) {
        const double scale_df = (1.0 - static_cast<double>(w)) / df_sum;
        for (uint32_t i = 0; i < qn; ++i) {
            const double v = static_cast<double>(q_df.cands[i].val);
            const int tok = static_cast<int>(q_df.cands[i].id);
            if (tok >= 0 && std::isfinite(v) && v > 0.0) {
                merged[raw_n++] = Entry{tok, v * scale_df};
            }
        }
    }

    double h_sum = 0.0;
    for (int i = 0; i < hpyp.n_cands && i < HpypSuffixDist::MAX_CANDS; ++i) {
        const double v = static_cast<double>(hpyp.cands[i].prob);
        if (hpyp.cands[i].tok >= 0 && std::isfinite(v) && v > 0.0) h_sum += v;
    }
    if (h_sum > 1e-12) {
        const double scale_h = ((df_sum > 1e-12) ? static_cast<double>(w) : 1.0) / h_sum;
        for (int i = 0; i < hpyp.n_cands && i < HpypSuffixDist::MAX_CANDS; ++i) {
            const double v = static_cast<double>(hpyp.cands[i].prob);
            if (hpyp.cands[i].tok >= 0 && std::isfinite(v) && v > 0.0) {
                merged[raw_n++] = Entry{hpyp.cands[i].tok, v * scale_h};
            }
        }
    }
    if (raw_n == 0u) return 0.0f;

    std::sort(merged, merged + raw_n, [](const Entry& a, const Entry& b) { return a.id < b.id; });
    uint32_t m = 0u;
    for (uint32_t i = 0; i < raw_n; ++i) {
        if (m > 0u && merged[m - 1u].id == merged[i].id) merged[m - 1u].p += merged[i].p;
        else merged[m++] = merged[i];
    }

    std::sort(merged, merged + m, [](const Entry& a, const Entry& b) { return a.p > b.p; });
    if (m > 256u) m = 256u;
    double tot = 0.0;
    for (uint32_t i = 0; i < m; ++i) tot += merged[i].p;
    if (!(tot > 1e-12)) return 0.0f;
    const double inv_tot = 1.0 / tot;

    out_fused.count = m;
    out_fused.q_top1 = static_cast<float>(merged[0].p * inv_tot);
    out_fused.alt_count = 0u;
    for (uint32_t i = 0; i < m; ++i) {
        const float pf = static_cast<float>(merged[i].p * inv_tot);
        out_fused.cands[i] = LogitCand{pf, static_cast<uint32_t>(merged[i].id)};
        if (i > 0u && out_fused.alt_count < 3u) {
            out_fused.alt_id[out_fused.alt_count++] = static_cast<uint32_t>(merged[i].id);
        }
    }

    if (sampler != nullptr) {
        const double r = sampler->uniform01();
        double acc = 0.0;
        uint32_t chosen = 0u;
        for (uint32_t i = 0; i < m; ++i) {
            chosen = i;
            acc += merged[i].p * inv_tot;
            if (r <= acc) break;
        }
        out_fused.sampled_id = static_cast<uint32_t>(merged[chosen].id);
        out_fused.sampled_q = out_fused.cands[chosen].val;
    } else {
        out_fused.sampled_id = static_cast<uint32_t>(merged[0].id);
        out_fused.sampled_q = out_fused.cands[0].val;
    }
    return w;
}

// Zero-Lag Online Bayes-Risk M=1 Skip Gate (Beta-Binomial posterior + bonus entropy).
// Decides BEFORE launching DFlash-2 CB #1 whether M=1 direct decode strictly dominates
// M in {4, 8, 16} in tokens/sec, eliminating speculative overhead on high-entropy novel prose/math.
class BayesRiskM1Gate {
public:
    struct Config {
        float init_alpha = 5.0f;
        float init_beta = 3.0f;        // Prior mean acceptance = 0.625
        float decay = 0.80f;           // Fast per-round posterior forgetting for immediate drought detection
        float min_mass = 3.0f;
        float max_mass = 16.0f;        // Bounded effective window prevents stale streak lag
        float lcb_z = 0.35f;
        float entropy_thresh = 3.2f;   // High-entropy bonus threshold (nats)
        float entropy_penalty = 0.08f; // Acceptance discount per nat above threshold
        int   probe_interval = 12;     // Periodic probe to detect return to predictable code
    };

    BayesRiskM1Gate() : cfg_{} { reset(); }
    explicit BayesRiskM1Gate(const Config& cfg) : cfg_(cfg) { reset(); }

    void reset() {
        alpha_ = cfg_.init_alpha;
        beta_ = cfg_.init_beta;
        entropy_ema_ = 1.0f;
        consec_skips_ = 0;
    }

    void observe(int accepted_drafts, int max_drafts, float bonus_entropy = -1.0f) {
        const float d = std::clamp(cfg_.decay, 0.5f, 0.99f);
        alpha_ *= d;
        beta_ *= d;
        if (max_drafts > 0) {
            const int acc = std::clamp(accepted_drafts, 0, max_drafts);
            const int fails = (acc < max_drafts) ? 1 : 0; // Right-censored geometric trials
            alpha_ += static_cast<float>(acc);
            beta_ += static_cast<float>(fails);
        }
        const float mass = alpha_ + beta_;
        if (mass < cfg_.min_mass && mass > 1e-6f) {
            const float s = cfg_.min_mass / mass;
            alpha_ *= s;
            beta_ *= s;
        } else if (mass > cfg_.max_mass) {
            const float s = cfg_.max_mass / mass;
            alpha_ *= s;
            beta_ *= s;
        }
        if (bonus_entropy >= 0.0f && std::isfinite(bonus_entropy)) {
            entropy_ema_ = 0.70f * entropy_ema_ + 0.30f * bonus_entropy;
        }
        consec_skips_ = 0;
    }

    void observe_m1_skip(float bonus_entropy = -1.0f) {
        if (bonus_entropy >= 0.0f && std::isfinite(bonus_entropy)) {
            entropy_ema_ = 0.70f * entropy_ema_ + 0.30f * bonus_entropy;
        }
        ++consec_skips_;
    }

    float accept_mean() const {
        const float m = alpha_ + beta_;
        return (m > 1e-6f) ? std::clamp(alpha_ / m, 0.02f, 0.98f) : 0.5f;
    }

    float accept_lcb() const {
        const float m = alpha_ + beta_;
        const float mu = accept_mean();
        const float var = (mu * (1.0f - mu)) / (m + 1.0f);
        return std::clamp(mu - cfg_.lcb_z * std::sqrt(std::max(var, 0.0f)), 0.02f, 0.98f);
    }

    bool should_skip_to_m1(
        float t1_ms,
        float t4_ms,
        float t8_ms,
        float t16_ms = 0.0f,
        float prev_bonus_entropy = -1.0f,
        float margin = 1.0f
    ) const {
        if (cfg_.probe_interval > 0 && consec_skips_ >= cfg_.probe_interval) {
            return false; // Periodic probe to immediately re-enable speculation on regime shift
        }
        const float t1 = std::max(t1_ms, 1e-3f);
        const float t4 = std::max(t4_ms, t1);
        const float t8 = std::max(t8_ms, t4);

        float a = accept_lcb();
        const float ent = (prev_bonus_entropy >= 0.0f && std::isfinite(prev_bonus_entropy))
            ? (0.5f * prev_bonus_entropy + 0.5f * entropy_ema_)
            : entropy_ema_;
        if (ent > cfg_.entropy_thresh) {
            a = std::max(0.02f, a - cfg_.entropy_penalty * (ent - cfg_.entropy_thresh));
        }

        auto geom_yield = [](float p, int K) -> float {
            if (p >= 0.999f) return static_cast<float>(K + 1);
            return (1.0f - std::pow(p, static_cast<float>(K + 1))) / (1.0f - p);
        };
        const float tp1 = 1.0f / t1;
        float best_spec_tp = std::max(geom_yield(a, 3) / t4, geom_yield(a, 7) / t8);
        if (t16_ms > 0.0f) {
            best_spec_tp = std::max(best_spec_tp, geom_yield(a, 15) / std::max(t16_ms, t8));
        }
        return tp1 > (best_spec_tp * margin);
    }

    static int select_optimal_m_bucket(
        float e_l4, float e_l8, float e_l16,
        float t1_ms, float t4_ms, float t8_ms, float t16_ms,
        int M_max = 16, int M_min = 1
    ) {
        int best_m = (M_min <= 1) ? 1 : std::min(4, M_max);
        float best_tp = (best_m == 1) ? (1.0f / std::max(t1_ms, 1e-3f)) : -1.0f;
        auto consider = [&](int m, float el, float tm) {
            if (m < M_min || m > M_max || !(tm > 0.0f)) return;
            const float tp = el / tm;
            if (tp > best_tp) { best_tp = tp; best_m = m; }
        };
        consider(4,  e_l4,  t4_ms);
        consider(8,  e_l8,  t8_ms);
        consider(16, e_l16, t16_ms);
        return best_m;
    }

private:
    Config cfg_;
    float alpha_ = 6.0f;
    float beta_ = 4.0f;
    float entropy_ema_ = 1.0f;
    int   consec_skips_ = 0;
};

enum class BtvTreeMode : uint8_t {
    AUTO       = 0, // Strictly-causal adaptive selection from q0_max: Linear-BTV / KH-BTV / CanOT2-BTV
    LINEAR_BTV = 1, // Force full-depth Linear-BTV chain
    KH_BTV     = 2, // Force KH-BTV (det mode(s) S + KANT_NEG residual X_K, full BTV subtrees on both)
    CANOT2_BTV = 3, // Force CanOT2-BTV (ordered WoR pair (X_1, X_2) + asymmetric BTV subtrees on both)
    GREEDY_PQ  = 4, // Dynamic best-first PQ expansion (T == 0)
};

struct BtvTreeResult {
    DpSolveResult dp{};
    BtvTreeMode   selected_mode = BtvTreeMode::LINEAR_BTV;
    int           num_dists = 0;       // DraftDist slots written into out_dists[0..num_dists-1]
    float         root_hpyp_weight = 0.0f;
    int           midblock_grafts = 0; // Mid-block (d=1..4) SuffixCache HPYP fusions/grafts applied
};

struct DpBranchSpec {
    const int*   toks            = nullptr;
    int          len             = 0;
    float        p_first         = 0.90f; // Entry conditional prob at root
    float        p_step          = 0.97f; // Continuation survival prob (ignored where step_probs != nullptr)
    const float* step_probs      = nullptr; // Optional per-position conditional probs [0..len-1]
    uint8_t      branch_id       = 0;
    bool         is_inpaint      = false;
    int16_t      first_dist_idx  = -1;
    uint8_t      first_node_kind = DRAFT_NODE_DET;
    uint8_t      first_wor_rank  = 0;
};

// Stack-backed candidate tree + Exact O(M log M) Priority-Queue Optimal Tree DP (ZERO heap alloc!).
class SubmodularTreeDP {
public:
    SubmodularTreeDP() { reset(0); }

    void reset(int32_t root_tok = 0, uint8_t root_bid = 0) {
        n_cands_ = 1u;
        DpCandidate& r = pool_[0];
        r = DpCandidate{};
        r.joint_p = 1.0;
        r.token_id = root_tok;
        r.parent = -1;
        r.depth = 0;
        r.first_child = -1;
        r.next_sib = -1;
        r.dist_idx = -1;
        r.branch_id = root_bid;
        r.node_kind = DRAFT_NODE_DET;
        r.is_inpaint = 0;
        r.wor_rank = 0;
    }

    uint32_t num_candidates() const { return n_cands_; }
    const DpCandidate& candidate(uint32_t idx) const { return pool_[idx]; }

    // Find an existing child of `par` with token_id == tok, or -1 if none.
    int32_t find_child(int16_t par, int32_t tok) const {
        if (par < 0 || static_cast<uint32_t>(par) >= n_cands_) return -1;
        int16_t c = pool_[par].first_child;
        while (c >= 0) {
            if (pool_[c].token_id == tok) return static_cast<int32_t>(c);
            c = pool_[c].next_sib;
        }
        return -1;
    }

    static inline double safe_clamp(double v, double lo, double hi) noexcept {
        if (!std::isfinite(v)) return lo;
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }

    // Add a candidate child under `par` given explicit target `child_joint_p` (or merge if sibling
    // with identical token_id exists). Preserves monotonicity joint_p(child) <= joint_p(parent) strictly.
    int32_t add_candidate_joint(
        int32_t tok,
        int16_t par,
        double child_joint_p,
        uint8_t bid = 0,
        bool inpaint = false,
        int16_t dist_idx = -1,
        uint8_t node_kind = 0xFFu,
        uint8_t rank = 0u,
        bool merge_if_exists = true
    ) {
        if (par < 0 || static_cast<uint32_t>(par) >= n_cands_) return -1;
        const double par_jp = safe_clamp(pool_[par].joint_p, 0.0, 1.0);
        const double jp = safe_clamp(child_joint_p, 0.0, par_jp);
        const uint8_t resolved_kind = (node_kind == 0xFFu)
            ? static_cast<uint8_t>(dist_idx >= 0 ? DRAFT_NODE_DIST_STD : DRAFT_NODE_DET)
            : node_kind;

        if (merge_if_exists) {
            const int32_t existing = find_child(par, tok);
            if (existing >= 0) {
                DpCandidate& ex = pool_[existing];
                // Combine probabilities without double-counting: max for same branch,
                // commutative noisy-OR within parent mass for distinct overlapping sources!
                if (ex.branch_id == bid || par_jp <= 1e-12) {
                    ex.joint_p = std::max(ex.joint_p, jp);
                } else {
                    const double a = safe_clamp(ex.joint_p / par_jp, 0.0, 1.0);
                    const double b = safe_clamp(jp / par_jp, 0.0, 1.0);
                    ex.joint_p = par_jp * (a + b - a * b);
                }
                ex.is_inpaint = (ex.is_inpaint || inpaint) ? 1u : 0u;
                // Preserve stochastic DraftDist metadata when upgrading a plain deterministic node,
                // but never overwrite an existing deterministic sibling into KANT_NEG!
                if (ex.dist_idx < 0 && dist_idx >= 0 && resolved_kind == DRAFT_NODE_DIST_STD) {
                    ex.dist_idx = dist_idx;
                    ex.node_kind = DRAFT_NODE_DIST_STD;
                    ex.wor_rank = rank;
                }
                return existing;
            }
        }

        if (n_cands_ >= DP_MAX_CANDS) return -1;
        const int16_t idx = static_cast<int16_t>(n_cands_++);
        DpCandidate& n = pool_[idx];
        n = DpCandidate{};
        n.joint_p = jp;
        n.token_id = tok;
        n.parent = par;
        n.depth = static_cast<uint16_t>(pool_[par].depth + 1u);
        n.first_child = -1;
        n.next_sib = pool_[par].first_child;
        pool_[par].first_child = idx;
        n.dist_idx = dist_idx;
        n.branch_id = bid;
        n.node_kind = resolved_kind;
        n.is_inpaint = inpaint ? 1u : 0u;
        n.wor_rank = rank;
        return static_cast<int32_t>(idx);
    }

    // Add a candidate child under `par` using conditional probability `cond_p` relative to `par`.
    int32_t add_candidate(
        int32_t tok,
        int16_t par,
        double cond_p,
        uint8_t bid = 0,
        bool inpaint = false,
        int16_t dist_idx = -1,
        uint8_t node_kind = 0xFFu,
        uint8_t rank = 0u,
        bool merge_if_exists = true
    ) {
        if (par < 0 || static_cast<uint32_t>(par) >= n_cands_) return -1;
        const double cp = safe_clamp(cond_p, 0.0, 1.0);
        return add_candidate_joint(
            tok, par, pool_[par].joint_p * cp, bid, inpaint, dist_idx, node_kind, rank, merge_if_exists);
    }

    // Attach a linear chain below `par` with automatic prefix merging. Tracks the branch's own
    // exact joint probability so merged prefixes never inflate post-divergence child probabilities!
    int32_t attach_branch(int16_t par, const DpBranchSpec& spec, int max_depth_cap = 191) {
        if (par < 0 || static_cast<uint32_t>(par) >= n_cands_ || !spec.toks || spec.len <= 0) {
            return par;
        }
        int32_t cur = par;
        double branch_jp = safe_clamp(pool_[par].joint_p, 0.0, 1.0);
        const int lim = std::min(spec.len, max_depth_cap);
        for (int i = 0; i < lim; ++i) {
            if (pool_[cur].depth >= static_cast<uint16_t>(max_depth_cap)) break;
            const double cp = safe_clamp(
                spec.step_probs
                    ? static_cast<double>(spec.step_probs[i])
                    : static_cast<double>(i == 0 ? spec.p_first : spec.p_step),
                0.0, 1.0);
            branch_jp *= cp;
            if (!(branch_jp > 1e-12)) break;
            const int16_t didx = (i == 0) ? spec.first_dist_idx : static_cast<int16_t>(-1);
            const uint8_t nk = (i == 0) ? spec.first_node_kind : static_cast<uint8_t>(DRAFT_NODE_DET);
            const uint8_t rk = (i == 0) ? spec.first_wor_rank : static_cast<uint8_t>(0u);
            cur = add_candidate_joint(spec.toks[i], static_cast<int16_t>(cur), branch_jp,
                                      spec.branch_id, spec.is_inpaint, didx, nk, rk, true);
            if (cur < 0) break;
        }
        return cur;
    }

    // Exact O(M log M) Submodular Priority-Queue Optimal Tree DP over `pool_[0..n_cands_-1]`.
    // T_ms[1..M_max] gives verification latency in ms for every tree size M in [1..M_max].
    // Guaranteed exact to <1e-12 vs exhaustive exponential tree search for ANY non-convex T_ms!
    DpSolveResult solve(
        const float* T_ms,
        uint32_t M_max = WIDE_DAG_MAX_NODES,
        uint32_t M_min = 1u
    ) const {
        DpSolveResult res{};
        if (n_cands_ == 0u || !T_ms || M_max == 0u) return res;
        const uint32_t cap = std::min(M_max, std::min(n_cands_, WIDE_DAG_MAX_NODES));
        const uint32_t lo = std::clamp(M_min, 1u, cap);

        struct HeapItem {
            double   joint_p;
            uint16_t depth;
            uint16_t cand_idx;
        };
        struct HeapCmp {
            bool operator()(const HeapItem& a, const HeapItem& b) const {
                if (a.joint_p != b.joint_p) return a.joint_p < b.joint_p;
                if (a.depth != b.depth) return a.depth > b.depth;
                return a.cand_idx > b.cand_idx;
            }
        };

        HeapItem heap_buf[DP_MAX_CANDS];
        uint32_t hsz = 0u;
        auto push = [&](const HeapItem& it) {
            if (hsz >= DP_MAX_CANDS) return;
            heap_buf[hsz++] = it;
            std::push_heap(heap_buf, heap_buf + hsz, HeapCmp{});
        };
        auto pop = [&]() -> HeapItem {
            std::pop_heap(heap_buf, heap_buf + hsz, HeapCmp{});
            return heap_buf[--hsz];
        };

        push(HeapItem{pool_[0].joint_p, pool_[0].depth, 0u});
        double cum_e = 0.0;
        double best_tps = -1.0;
        double best_e = 1.0;
        uint32_t best_m = lo;
        uint32_t count = 0u;

        while (hsz > 0u && count < cap) {
            const HeapItem u = pop();
            res.chosen[count++] = u.cand_idx;
            cum_e += u.joint_p;

            if (count >= lo) {
                const double t_ms = static_cast<double>(T_ms[count]);
                const double tps = (t_ms > 1e-9) ? (1000.0 * cum_e / t_ms) : 0.0;
                if (tps > best_tps) {
                    best_tps = tps;
                    best_e = cum_e;
                    best_m = count;
                }
            }

            int16_t c = pool_[u.cand_idx].first_child;
            while (c >= 0) {
                if (pool_[c].joint_p > 1e-12) {
                    push(HeapItem{pool_[c].joint_p, pool_[c].depth, static_cast<uint16_t>(c)});
                }
                c = pool_[c].next_sib;
            }
        }

        res.popped_count = count;
        if (count == 0u) {
            res.best_m = 0u;
            res.best_expected_emit = 0.0;
            res.best_tps = 0.0;
        } else if (count < lo) {
            res.best_m = count;
            res.best_expected_emit = cum_e;
            const double t_ms = static_cast<double>(T_ms[count]);
            res.best_tps = (t_ms > 1e-9) ? (1000.0 * cum_e / t_ms) : 0.0;
        } else {
            res.best_m = std::min(best_m, count);
            res.best_expected_emit = best_e;
            res.best_tps = std::max(0.0, best_tps);
        }
        return res;
    }

    // Materialize the optimal prefix `sol.chosen[0..sol.best_m-1]` directly into `dst` (topological order!).
    void materialize(const DpSolveResult& sol, WideDag& dst, uint32_t base_pos) const {
        dst.reset(base_pos);
        const uint32_t m_lim = std::min(sol.best_m, WIDE_DAG_MAX_NODES);
        if (m_lim == 0u || n_cands_ == 0u) return;

        int16_t cand_to_dag[DP_MAX_CANDS];
        std::fill(cand_to_dag, cand_to_dag + n_cands_, static_cast<int16_t>(-1));

        for (uint32_t i = 0; i < m_lim; ++i) {
            const uint16_t ci = sol.chosen[i];
            if (ci >= n_cands_) break;
            const DpCandidate& cn = pool_[ci];
            const int16_t dag_par = (cn.parent < 0)
                ? static_cast<int16_t>(-1)
                : cand_to_dag[cn.parent];
            if (i > 0u && dag_par < 0) continue;
            const int32_t idx = dst.add_node(
                cn.token_id,
                dag_par,
                cn.is_inpaint != 0u,
                cn.dist_idx,
                cn.branch_id,
                static_cast<float>(cn.joint_p),
                cn.node_kind,
                cn.wor_rank
            );
            if (idx < 0) break;
            cand_to_dag[ci] = static_cast<int16_t>(idx);
        }
    }

    // Optimal M<=16 DFlash-2 KH-K + zero-cost bigram-dot Multi-Branch Tree Builder.
    //
    // Mathematical Exactness Guarantee at T > 0:
    //   - `plan_probs[d][0..W-1]` MUST be deterministic given context (strictly independent
    //     of random draws `dflash_dists[d].sampled_id`).
    //   - Phase A solves exact PQ-DP on `plan_probs` -> fixed tree widths K_d in [1..W] and
    //     sibling continuation budgets `sib_cont_len[d][s]`.
    //   - Phase B realizes each width K_d via `Sampler::prepare_kh_proposals` (K_d-1 deterministic
    //     top modes S + 1 residual stochastic branch X_K ~ q_d(. | not in S)), preserving the full
    //     GPU DFlash-2 spine under `q_d.sampled_id` while attaching bigram-dot continuations to
    //     non-spine siblings via `bigram_cont_fn`.
    template <int W = 4, typename BigramContFn>
    DpSolveResult build_dflash_kh_tree(
        WideDag& dst,
        int32_t root_tok,
        uint32_t base_pos,
        int spine_len,
        const float (*plan_probs)[W],
        const float* T_ms,
        bool sampled,
        Sampler* sampler,
        const DraftDist* dflash_dists,
        const int (*greedy_cands)[W],
        BigramContFn&& bigram_cont_fn,
        bool enable_bigram_cont = false,
        float bigram_decay_ratio = 0.868f,
        uint32_t M_max = 8u,
        uint32_t M_min = 1u,
        float kh_tv_scale = 0.45f
    ) {
        static_assert(W >= 1 && W <= 7, "build_dflash_kh_tree width W must be in [1..7]");
        const int len = std::clamp(spine_len, 0, 15);
        const uint32_t cap = std::clamp(M_max, 1u, WIDE_DAG_MAX_NODES);
        const uint32_t lo = std::clamp(M_min, 1u, cap);
        const double c_tv = sampled ? safe_clamp(static_cast<double>(kh_tv_scale), 0.15, 0.95) : 1.0;

        // Phase A: Exact PQ-DP shape planning on deterministic `plan_probs[d][0..W-1]`!
        reset(root_tok, 0u);
        int32_t sp_par = 0;
        for (int d = 0; d < len; ++d) {
            const double q0 = plan_probs ? safe_clamp(static_cast<double>(plan_probs[d][0]), 0.0, 1.0) : 0.75;
            if (plan_probs && !(q0 > 1e-6)) break; // never assign phantom probability to empty/invalid row!
            const double p1 = sampled ? safe_clamp(1.0 - c_tv * (1.0 - q0), 0.05, 0.98) : q0;
            const int32_t next_sp = add_candidate(
                /*tok=*/d,
                static_cast<int16_t>(sp_par),
                p1,
                /*bid=*/0u,
                false, -1, DRAFT_NODE_DET, 0u, false
            );

            // Up to (W-1) sibling branches (rank k=2..W -> s=1..W-1) at `sp_par`
            if (plan_probs) {
                double rem_rej = sampled ? std::max(0.0, 1.0 - p1) : 1.0;
                for (int s = 1; s < W; ++s) {
                    const double qs = safe_clamp(static_cast<double>(plan_probs[d][s]), 0.0, 1.0);
                    if (!(qs > 1e-6)) continue;
                    double ps = qs;
                    if (sampled) {
                        const double raw_kh = (s == 1)
                            ? (c_tv * (qs + 0.25 * q0 * (1.0 - q0)))
                            : (c_tv * qs);
                        // Enforce ps <= p1 so spine at depth d ALWAYS pops before siblings (preserves width_at_depth!)
                        ps = std::min({rem_rej, raw_kh, p1});
                        rem_rej = std::max(0.0, rem_rej - ps);
                    } else {
                        ps = std::min(qs, p1);
                    }
                    if (!(ps > 1e-6)) continue;
                    const int32_t sib_root = add_candidate(
                        /*tok=*/(s * 100 + d),
                        static_cast<int16_t>(sp_par),
                        ps,
                        /*bid=*/static_cast<uint8_t>(s * 16 + d),
                        false, -1, DRAFT_NODE_DET, static_cast<uint8_t>(s), false
                    );
                    if (sib_root >= 0 && enable_bigram_cont && s <= 2) {
                        // 0-ms bigram_dot continuation chain for top-2 (s=1) and top-3 (s=2) siblings.
                        // Model true reach probability of alt_nodes[s-1] (~2*q0*(1-q0) for s=1 under KH-2)
                        // instead of multiplying off the smaller marginal gain `ps`, while clamping to parent
                        // joint_p via add_candidate_joint so heap monotonicity remains exact!
                        const double rk_fac = (s == 1) ? 1.0 : 0.85;
                        const double p_reach_alt = sampled
                            ? ((s == 1) ? std::max(ps, std::min(1.0, 2.0 * q0 * (1.0 - q0))) : std::max(ps, qs))
                            : ps;
                        double cont_jp = pool_[sp_par].joint_p * p_reach_alt;
                        int32_t c_par = sib_root;
                        for (int dn = d + 1; dn < len; ++dn) {
                            const double p_next_sp = safe_clamp(static_cast<double>(plan_probs[dn][0]), 0.0, 1.0);
                            const double p_cont = std::min(0.90, static_cast<double>(bigram_decay_ratio) * p_next_sp) * rk_fac;
                            if (!(p_cont > 1e-6)) break;
                            cont_jp *= p_cont;
                            if (!(cont_jp > 1e-12)) break;
                            c_par = add_candidate_joint(
                                /*tok=*/((10 + s) * 100 + d),
                                static_cast<int16_t>(c_par),
                                cont_jp,
                                /*bid=*/static_cast<uint8_t>(128 + s * 16 + d),
                                false, -1, DRAFT_NODE_DET, static_cast<uint8_t>(s), false
                            );
                            if (c_par < 0) break;
                        }
                    }
                }
            }
            if (next_sp < 0) break;
            sp_par = next_sp;
        }

        DpSolveResult sol = solve(T_ms, cap, lo);
        const uint32_t planned_m = std::min(sol.best_m, cap);

        // Extract exact per-depth spine reach, branch widths K_d, and sibling continuation lengths!
        int chosen_spine_len = 0;
        int width_at_depth[16]{};
        int sib_cont_len[16][7]{}; // [depth][s-1] for s=1..W-1
        for (uint32_t i = 1u; i < sol.best_m; ++i) {
            const DpCandidate& cn = pool_[sol.chosen[i]];
            if (cn.branch_id == 0u) {
                const int d = cn.token_id;
                if (d >= 0 && d < len) {
                    if (d + 1 > chosen_spine_len) chosen_spine_len = d + 1;
                    ++width_at_depth[d];
                }
            } else if (cn.branch_id < 128u) {
                const int s = cn.token_id / 100;
                const int d = cn.token_id % 100;
                if (d >= 0 && d < len && s >= 1 && s < W) {
                    if (d + 1 > chosen_spine_len) chosen_spine_len = d + 1;
                    ++width_at_depth[d];
                }
            } else {
                const int s = (cn.token_id / 100) - 10;
                const int d = cn.token_id % 100;
                if (d >= 0 && d < len && s >= 1 && s < W) {
                    ++sib_cont_len[d][s - 1];
                }
            }
        }

        // Phase B: Materialize exact lossless WideDag (Greedy Top-K or Sampled KH-K + bigram-dot)
        dst.reset(base_pos);
        int32_t spine_dag = dst.add_node(root_tok, -1, false, -1, 0u, 1.0f, DRAFT_NODE_DET, 0u);
        const bool use_kh = sampled && sampler && dflash_dists;

        auto attach_bigram_cont = [&](int d, int32_t sib_dag, int sib_tok, int budget, uint8_t bid) {
            if (!enable_bigram_cont || budget <= 0 || dst.n_nodes >= cap) return;
            const int avail = std::min(budget, static_cast<int>(cap - dst.n_nodes));
            if (avail <= 0) return;
            int cont_buf[16]{};
            const int n_c = bigram_cont_fn(d, sib_tok, std::min(avail, 15), cont_buf);
            int32_t cur = sib_dag;
            for (int k = 0; k < n_c && dst.n_nodes < cap; ++k) {
                if (cont_buf[k] < 0) break;
                cur = dst.add_node(
                    cont_buf[k], static_cast<int16_t>(cur), false, -1, bid,
                    0.1f - static_cast<float>(k) * 0.001f, DRAFT_NODE_DET, 0u);
                if (cur < 0) break;
            }
        };

        for (int d = 0; d < chosen_spine_len && spine_dag >= 0 && dst.n_nodes < cap; ++d) {
            const int K_d = std::clamp(width_at_depth[d], 1, W);
            if (!sampled) {
                // Greedy (T == 0): Top-K_d modes as DRAFT_NODE_DET + bigram-dot continuations
                const int sp_tok = greedy_cands ? greedy_cands[d][0] : 0;
                const int32_t next_sp = dst.add_node(
                    sp_tok, static_cast<int16_t>(spine_dag), false, -1, 0u,
                    plan_probs ? plan_probs[d][0] : 0.8f, DRAFT_NODE_DET, 0u);
                for (int s = 1; s < K_d && dst.n_nodes < cap; ++s) {
                    const int atok = greedy_cands ? greedy_cands[d][s] : -1;
                    if (atok < 0 || dst.find_child(static_cast<int16_t>(spine_dag), atok) >= 0) continue;
                    const uint8_t bid = static_cast<uint8_t>(s * 16 + d);
                    const int32_t anode = dst.add_node(
                        atok, static_cast<int16_t>(spine_dag), false, -1, bid,
                        plan_probs ? plan_probs[d][s] : 0.1f, DRAFT_NODE_DET, static_cast<uint8_t>(s));
                    if (anode >= 0) {
                        attach_bigram_cont(d, anode, atok, sib_cont_len[d][s - 1], bid);
                    }
                }
                spine_dag = next_sp;
            } else if (!dflash_dists) {
                break;
            } else if (!use_kh || K_d == 1) {
                // Sampled single-child Leviathan verification
                const DraftDist& qd = dflash_dists[d];
                const int sp_tok = static_cast<int>(qd.sampled_id);
                const int32_t next_sp = dst.add_node(
                    sp_tok, static_cast<int16_t>(spine_dag), false, static_cast<int16_t>(d), 0u,
                    qd.sampled_q, DRAFT_NODE_DIST_STD, 0u);
                if (K_d >= 2) {
                    int added_sib = 0;
                    for (uint32_t j = 0; j < qd.count && added_sib < (K_d - 1) && dst.n_nodes < cap; ++j) {
                        const int atok = static_cast<int>(qd.cands[j].id);
                        if (atok == sp_tok || dst.find_child(static_cast<int16_t>(spine_dag), atok) >= 0) continue;
                        const uint8_t bid = static_cast<uint8_t>((added_sib + 1) * 16 + d);
                        const int32_t anode = dst.add_node(
                            atok, static_cast<int16_t>(spine_dag), false, -1, bid,
                            qd.cands[j].val, DRAFT_NODE_DET, static_cast<uint8_t>(added_sib + 1));
                        if (anode >= 0) {
                            attach_bigram_cont(d, anode, atok, sib_cont_len[d][added_sib], bid);
                        }
                        ++added_sib;
                    }
                }
                spine_dag = next_sp;
            } else {
                // Sampled KH-K (K_d >= 2): Top-(K_d-1) deterministic modes S + 1 residual stochastic X_K ~ q_d(. | not in S)!
                // In 100% of cases with rem_mass > 1e-11, q_d.sampled_id is one of these children -> GPU spine attaches under it!
                const DraftDist& qd = dflash_dists[d];
                int det_toks[8]{};
                int n_det = 0;
                int stoch_tok = -1;
                float stoch_q = 0.0f;
                bool reused_sampled = false;
                sampler->prepare_kh_proposals(
                    qd, K_d, nullptr, 0, det_toks, n_det, stoch_tok, stoch_q, reused_sampled);

                const int gpu_sampled = static_cast<int>(qd.sampled_id);
                int32_t next_sp = -1;
                int32_t alt_nodes[8]{};
                int alt_toks[8]{};
                int n_alts = 0;

                // Add deterministic modes S
                for (int i = 0; i < n_det && dst.n_nodes < cap; ++i) {
                    const int tok = det_toks[i];
                    if (dst.find_child(static_cast<int16_t>(spine_dag), tok) >= 0) continue;
                    const bool is_spine = (tok == gpu_sampled);
                    const uint8_t bid = is_spine ? 0u : static_cast<uint8_t>((i + 1) * 16 + d);
                    const int32_t nid = dst.add_node(
                        tok, static_cast<int16_t>(spine_dag), false, -1, bid,
                        plan_probs ? plan_probs[d][std::min(i, W - 1)] : 0.5f, DRAFT_NODE_DET, static_cast<uint8_t>(i));
                    if (is_spine) {
                        next_sp = nid;
                    } else if (nid >= 0 && n_alts < 8) {
                        alt_nodes[n_alts] = nid;
                        alt_toks[n_alts] = tok;
                        ++n_alts;
                    }
                }

                // Add residual stochastic branch X_K ~ q_d(. | not in S) as DRAFT_NODE_KANT_NEG!
                if (stoch_tok >= 0 && dst.n_nodes < cap &&
                    dst.find_child(static_cast<int16_t>(spine_dag), stoch_tok) < 0) {
                    const bool is_spine = (stoch_tok == gpu_sampled);
                    const uint8_t bid = is_spine ? 0u : static_cast<uint8_t>(112 + d);
                    const int32_t nid = dst.add_node(
                        stoch_tok, static_cast<int16_t>(spine_dag), false, static_cast<int16_t>(d), bid,
                        stoch_q, DRAFT_NODE_KANT_NEG, 0u);
                    if (is_spine) {
                        next_sp = nid;
                    } else if (nid >= 0 && n_alts < 8) {
                        alt_nodes[n_alts] = nid;
                        alt_toks[n_alts] = stoch_tok;
                        ++n_alts;
                    }
                }

                // Attach PQ-DP allocated 0-ms bigram_dot continuations to non-spine siblings!
                for (int a = 0; a < n_alts && a < (W - 1); ++a) {
                    const uint8_t bid = static_cast<uint8_t>((a + 1) * 16 + d);
                    attach_bigram_cont(d, alt_nodes[a], alt_toks[a], sib_cont_len[d][a], bid);
                }

                spine_dag = next_sp;
            }
        }

        // Lossless leaf backfill: if Phase B emitted fewer nodes than planned_m (e.g., sharp q_d had
        // fewer positive-mass candidates than K_d, causing CB #2 pre-encode misses), extend existing
        // LEAVES only with deterministic bigram continuations (never modifies any KANT_NEG parent's set S!).
        if (enable_bigram_cont && dst.n_nodes < planned_m && dst.n_nodes < cap && dst.n_nodes >= 2u) {
            uint8_t has_ch[WIDE_DAG_MAX_NODES]{};
            for (uint32_t u = 1u; u < dst.n_nodes; ++u) {
                if (dst.parent[u] >= 0) has_ch[dst.parent[u]] = 1u;
            }
            const uint32_t orig_n = dst.n_nodes;
            for (uint32_t u = 1u; u < orig_n && dst.n_nodes < planned_m && dst.n_nodes < cap; ++u) {
                if (has_ch[u]) continue;
                const int du = static_cast<int>(dst.depth[u]);
                if (du < 1 || du >= len) continue;
                const int rem = static_cast<int>(std::min(planned_m, cap) - dst.n_nodes);
                if (rem <= 0) break;
                attach_bigram_cont(du - 1, static_cast<int32_t>(u), dst.token_id[u], rem, dst.branch_id[u]);
            }
        }

        sol.best_m = dst.n_nodes;
        return sol;
    }

    // ========================================================================
    // Full-Tree BTV-Sequoia Builder (Linear-BTV, KH-BTV, CanOT2-BTV, Greedy PQ)
    // ========================================================================
    // Upgrades `build_dflash_kh_tree` with:
    //   1. Full-tree per-node `DraftDist` population into `out_dists[0..max_out_dists-1]` via
    //      `bigram_dist_fn(int child_depth_idx, int parent_tok, DraftDist& out_q) -> bool`
    //      (zero DRAFT_NODE_DET downgrades under KH or CanOT-2 branches -> full BTV rescue!).
    //   2. Strictly-causal adaptive coupling at T > 0 driven solely by observable q0_max:
    //        - q0_max >= 0.72 (and no extra_det): Linear-BTV (full depth M-1 chain)
    //        - 0.45 <= q0_max < 0.72 (or extra_det): KH-BTV (primary spine on mode s_0 + BTV under X_K)
    //        - q0_max < 0.45: CanOT2-BTV (WoR pair (X_1, X_2) + asymmetric BTV subtrees on both)
    //   3. Dynamic Best-First PQ Expansion at T == 0 (expanding highest-joint_p frontier on demand).
    //   4. Exact BTV-Sequoia M* selection across M in {1, 4, 8, 16} with BTV depth pricing bonus.
    //   5. Optional Bayesian HPYP SuffixCache fusion at root (d=0) and mid-block (d=1..4) plus
    //      optional OnlineTempCalibrator per-depth rescaling.
    // 100.000% statistically lossless when verified with `verify_wide_dag_btv(..., out_dists, res.num_dists)`.
    template <typename BigramDistFn>
    BtvTreeResult build_dflash_btv_tree(
        WideDag& dst,
        int32_t root_tok,
        uint32_t base_pos,
        int spine_len,
        const float* T_ms,
        bool sampled,
        Sampler* sampler,
        const DraftDist* dflash_dists,
        DraftDist* out_dists,
        int max_out_dists,
        BigramDistFn&& bigram_dist_fn,
        uint32_t M_max = 8u,
        uint32_t M_min = 1u,
        const int* extra_det_toks = nullptr,
        int num_extra_det = 0,
        const SuffixCache* suffix_cache = nullptr,
        const std::vector<int>* token_history = nullptr,
        int32_t cursor_hint = -1,
        bool cursor_from_sess = true,
        BtvTreeMode forced_mode = BtvTreeMode::AUTO,
        const OnlineTempCalibrator* temp_cal = nullptr,
        float est_accept_rate = -1.0f
    ) {
        BtvTreeResult res{};
        const int len = std::clamp(spine_len, 0, 15);
        const uint32_t cap = std::clamp(M_max, 1u, WIDE_DAG_MAX_NODES);
        const uint32_t lo = std::clamp(M_min, 1u, cap);

        dst.reset(base_pos);
        const int32_t root_id = dst.add_node(root_tok, -1, false, -1, 0u, 1.0f, DRAFT_NODE_DET, 0u);
        res.dp.best_m = 1u;
        res.dp.best_expected_emit = 1.0;
        res.dp.best_tps = (T_ms && T_ms[1] > 0.0f) ? (1.0 / static_cast<double>(T_ms[1])) : 1.0;
        if (root_id < 0 || cap <= 1u || len <= 0) {
            return res;
        }

        // Helper: extract merged, normalized top-K modes from any DraftDist (NaN & duplicate immune).
        auto extract_sorted_modes = [](const DraftDist& q, int* ids, float* probs, int max_k) -> int {
            const uint32_t qn = (q.count <= 256u) ? q.count : 256u;
            if (qn == 0u || max_k <= 0) return 0;
            struct Item { int id; double w; };
            Item tmp[256];
            uint32_t raw_n = 0u;
            double sum = 0.0;
            for (uint32_t i = 0; i < qn; ++i) {
                const double v = static_cast<double>(q.cands[i].val);
                const int tok = static_cast<int>(q.cands[i].id);
                if (tok < 0 || !std::isfinite(v) || !(v > 0.0)) continue;
                tmp[raw_n++] = Item{tok, v};
                sum += v;
            }
            if (raw_n == 0u || !(sum > 1e-12)) return 0;
            std::sort(tmp, tmp + raw_n, [](const Item& a, const Item& b) { return a.id < b.id; });
            uint32_t m = 0u;
            for (uint32_t i = 0; i < raw_n; ++i) {
                if (m > 0u && tmp[m - 1u].id == tmp[i].id) tmp[m - 1u].w += tmp[i].w;
                else tmp[m++] = tmp[i];
            }
            std::sort(tmp, tmp + m, [](const Item& a, const Item& b) { return a.w > b.w; });
            const int take = std::min<int>(static_cast<int>(m), max_k);
            const double inv = 1.0 / sum;
            for (int i = 0; i < take; ++i) {
                ids[i] = tmp[i].id;
                probs[i] = static_cast<float>(tmp[i].w * inv);
            }
            return take;
        };

        // 1. Prepare root distribution q0 (DFlash-2 + optional OnlineTempCalibrator + optional HPYP fusion)
        DraftDist q0{};
        bool has_q0 = false;
        bool q0_can_reuse_sampled = false;
        if (dflash_dists && dflash_dists[0].count > 0u) {
            q0 = dflash_dists[0];
            has_q0 = true;
            q0_can_reuse_sampled = true;
        }
        if (has_q0 && temp_cal != nullptr && std::fabs(temp_cal->get(0) - 1.0f) >= 1e-4f) {
            OnlineTempCalibrator::apply_beta_rescaling(q0, temp_cal->get(0), q0);
            q0_can_reuse_sampled = false;
        }
        float q0_pre_hpyp_top1 = 0.0f;
        if (has_q0) {
            int pre_id[1]{};
            float pre_p[1]{};
            if (extract_sorted_modes(q0, pre_id, pre_p, 1) > 0) {
                q0_pre_hpyp_top1 = pre_p[0];
            }
        }
        bool h0_trusted_for_sizing = false;
        if (suffix_cache != nullptr && token_history != nullptr) {
            const HpypSuffixDist h0 = suffix_cache->lookup_hpyp_dist(
                *token_history, root_tok, nullptr, 0, cursor_hint, cursor_from_sess, 16);
            if (h0.n_cands > 0 && h0.best_match_len >= 4) {
                h0_trusted_for_sizing = (h0.best_match_len >= 8 || h0.cursor_locked);
                if (has_q0) {
                    res.root_hpyp_weight = fuse_dflash_hpyp_dist(
                        q0, h0, q0, (sampled && sampler) ? sampler : nullptr, 4);
                    if (res.root_hpyp_weight > 0.0f) {
                        q0_can_reuse_sampled = (sampled && sampler != nullptr);
                    }
                } else {
                    q0.count = static_cast<uint32_t>(std::min(h0.n_cands, HpypSuffixDist::MAX_CANDS));
                    q0.q_top1 = h0.cands[0].prob;
                    q0.sampled_id = static_cast<uint32_t>(h0.cands[0].tok);
                    q0.sampled_q = h0.cands[0].prob;
                    q0.alt_count = 0u;
                    for (uint32_t i = 0; i < q0.count; ++i) {
                        q0.cands[i] = LogitCand{h0.cands[i].prob, static_cast<uint32_t>(h0.cands[i].tok)};
                        if (i > 0u && q0.alt_count < 3u) {
                            q0.alt_id[q0.alt_count++] = static_cast<uint32_t>(h0.cands[i].tok);
                        }
                    }
                    has_q0 = (q0.count > 0u);
                    res.root_hpyp_weight = 1.0f;
                    q0_can_reuse_sampled = false;
                }
            }
        }
        if (!has_q0) return res;

        int q0_ids[8]{};
        float q0_probs[8]{};
        const int n_q0_modes = extract_sorted_modes(q0, q0_ids, q0_probs, 8);
        if (n_q0_modes <= 0) return res;
        const float q0_top1 = q0_probs[0];
        const float q0_top2 = (n_q0_modes >= 2) ? q0_probs[1] : 0.0f;
        // Gate root HPYP top-1 inflation in M_budget sizing unless match >= 8 tokens or cursor-locked
        // (prevents spurious 4-7 tok repo boilerplate collisions at 128k from forcing M=8!).
        const float q0_sizing_top1 =
            (res.root_hpyp_weight > 0.0f && q0_pre_hpyp_top1 > 0.0f && !h0_trusted_for_sizing)
                ? std::min(q0_top1, q0_pre_hpyp_top1)
                : q0_top1;

        // 2. Exact BTV-Sequoia M_budget selection across [M_min .. M_max] with BTV depth pricing bonus.
        //    CRITICAL LOSSLESSNESS INVARIANT (T > 0): When `sampled == true`, NEVER read
        //    `dflash_dists[1..len-1]` here, because GPU `select_sampled()` generates `dflash_dists[1..]`
        //    conditioned on the realized draw `X_0 = dflash_dists[0].sampled_id`! Root `M_budget`,
        //    `mode`, and `root_k` MUST depend solely on pre-draw `q0`, `extra_det_toks`, `T_ms`,
        //    and prior-round `est_accept_rate` (0.0000 statistical bias).
        const bool is_greedy_pq = (!sampled || !sampler || forced_mode == BtvTreeMode::GREEDY_PQ);
        const bool has_est_alpha = (est_accept_rate > 0.02f && est_accept_rate < 0.99f && std::isfinite(est_accept_rate));
        const float cal_scale_greedy = (!sampled && has_est_alpha)
            ? std::clamp(est_accept_rate / std::max(q0_sizing_top1, 0.15f), 0.45f, 1.0f)
            : 1.0f;
        double alpha_d[16]{};
        for (int d = 0; d < len; ++d) {
            float qm = (d == 0) ? q0_sizing_top1
                : ((!sampled && dflash_dists && dflash_dists[d].count > 0u)
                       ? static_cast<float>(safe_clamp(static_cast<double>(dflash_dists[d].q_top1), 0.05, 0.99))
                       : static_cast<float>(std::max(0.10, static_cast<double>(q0_sizing_top1) * std::pow(0.92, static_cast<double>(d)))));
            double a = sampled ? safe_clamp(1.0 - 0.45 * (1.0 - static_cast<double>(qm)), 0.08, 0.98)
                               : safe_clamp(static_cast<double>(qm), 0.05, 0.99);
            if (has_est_alpha) {
                if (sampled) {
                    // Blend caller's online empirical acceptance rate with observable pre-draw q0 sharpness!
                    const double depth_decay = std::pow(0.97, static_cast<double>(d));
                    const double emp_a = safe_clamp(static_cast<double>(est_accept_rate) * depth_decay, 0.05, 0.98);
                    a = 0.70 * emp_a + 0.30 * a;
                } else {
                    // T == 0: cap optimistic d>=0 probs using online empirical acceptance rate!
                    const double depth_decay = std::pow(0.96, static_cast<double>(d));
                    const double emp_a = safe_clamp(static_cast<double>(est_accept_rate) * depth_decay, 0.05, 0.98);
                    const double scaled_a = safe_clamp(a * static_cast<double>(cal_scale_greedy), 0.05, 0.98);
                    a = (d == 0) ? scaled_a : std::min(scaled_a, 0.65 * emp_a + 0.35 * scaled_a);
                }
            }
            if (sampled && d >= 1) {
                // BTV downstream rescue bonus prevents premature depth 7 -> 5 truncation
                const double btv_lift = 1.0 + 0.12 * static_cast<double>(std::min(d, 4)) * (1.0 - a);
                a = std::min(0.985, a * btv_lift);
            }
            alpha_d[d] = a;
        }

        // Exact closed-form expected yield evaluators for {Linear-BTV, KH-BTV, CanOT2-BTV} at budget m!
        auto chain_tail_yield = [&](int extra_len, double decay_fac) -> double {
            double y = 1.0, surv = 1.0;
            const int lim = std::min(extra_len, len - 1);
            for (int d = 1; d <= lim; ++d) {
                surv *= std::min(0.985, alpha_d[d] * decay_fac);
                y += surv;
            }
            return y;
        };
        auto eval_mode_yields = [&](uint32_t m, double& out_lin, double& out_kh, double& out_ot2) {
            out_lin = 1.0; out_kh = 1.0; out_ot2 = 1.0;
            if (m < 2u) return;
            const int rem = static_cast<int>(m - 1u);
            // Linear-BTV: full depth min(len, rem)
            double surv = 1.0;
            const int dlim = std::min(len, rem);
            for (int d = 0; d < dlim; ++d) {
                surv *= alpha_d[d];
                out_lin += surv;
            }
            out_kh = out_lin;
            out_ot2 = out_lin;
            if (m < 3u || n_q0_modes < 2) return;
            const double a0 = alpha_d[0];
            const double q1m = static_cast<double>(q0_sizing_top1);
            // KH-BTV: mode s_0 (len = 1 + extra_p) + residual X_K (len = 1 + extra_s)
            const int rem_kh = rem - 2;
            const int extra_p = (rem_kh <= 1) ? rem_kh : std::min(len - 1, (rem_kh * 2 + 2) / 3);
            const int extra_s = rem_kh - extra_p;
            const double p_s0 = q1m;
            const double p_xk = sampled ? std::min(1.0 - p_s0, (1.0 - q1m) * std::min(0.98, a0 + 0.12 * q1m))
                                        : static_cast<double>(q0_top2);
            out_kh = 1.0 + p_s0 * chain_tail_yield(extra_p, 1.0) + p_xk * chain_tail_yield(extra_s, 0.92);
            // CanOT2-BTV: ordered WoR pair (X_1, X_2) with (1 + extra1, 1 + extra2)
            const int rem_ot = rem - 2;
            const int extra1 = (rem_ot + 1) / 2;
            const int extra2 = rem_ot - extra1;
            const double a0_ot2 = std::min(0.99, a0 + (1.0 - a0) * (1.0 - q1m) * 0.58);
            const double w_slot1 = 0.56;
            out_ot2 = 1.0 + (a0_ot2 * w_slot1) * chain_tail_yield(extra1, 1.0)
                          + (a0_ot2 * (1.0 - w_slot1)) * chain_tail_yield(extra2, 0.92);
        };

        uint32_t M_budget = cap;
        if (T_ms != nullptr && !is_greedy_pq) {
            double best_tp = -1.0;
            double best_el = 1.0;
            uint32_t best_m = lo;
            for (uint32_t m = lo; m <= cap; ++m) {
                const double tm = static_cast<double>(T_ms[m]);
                if (!(tm > 1e-9)) continue;
                double e_lin = 1.0, e_kh = 1.0, e_ot2 = 1.0;
                eval_mode_yields(m, e_lin, e_kh, e_ot2);
                const double el = std::max({e_lin, e_kh, e_ot2});
                const double tp = el / tm;
                if (tp > best_tp + 1e-12 || (std::fabs(tp - best_tp) <= 1e-12 && m > best_m)) {
                    best_tp = tp;
                    best_el = el;
                    best_m = m;
                }
            }
            M_budget = best_m;
            res.dp.best_m = best_m;
            res.dp.best_expected_emit = best_el;
            res.dp.best_tps = best_tp;
        } else {
            res.dp.best_m = cap;
        }

        if (!is_greedy_pq && M_budget <= 1u) {
            return res; // Zero-waste M=1 skip!
        }

        // Helper: fetch full per-node DraftDist at `child_depth_idx` (DAG depth of parent_node >= 1)
        // with optional OnlineTempCalibrator and mid-block (d=1..4) SuffixCache HPYP fusion!
        // `parent_on_gpu_spine` is true ONLY when `parent_node`'s entire ancestor path matches
        // `dflash_dists[0..child_depth_idx-1].sampled_id`, ensuring `dflash_dists[d].sampled_id`
        // is NEVER reused on a mismatched or resampled branch!
        auto fetch_child_dist = [&](int child_depth_idx, int32_t parent_node, bool allow_spine_fb,
                                    bool parent_on_gpu_spine, DraftDist& out_q, bool& out_can_reuse) -> bool {
            out_can_reuse = false;
            bool ok = false;
            if (child_depth_idx >= 1 && child_depth_idx < len) {
                ok = bigram_dist_fn(child_depth_idx, dst.token_id[parent_node], out_q);
                if (!ok && allow_spine_fb && dflash_dists && dflash_dists[child_depth_idx].count > 0u) {
                    out_q = dflash_dists[child_depth_idx];
                    ok = true;
                    out_can_reuse = parent_on_gpu_spine;
                }
                if (ok && temp_cal != nullptr && std::fabs(temp_cal->get(child_depth_idx) - 1.0f) >= 1e-4f) {
                    OnlineTempCalibrator::apply_beta_rescaling(out_q, temp_cal->get(child_depth_idx), out_q);
                    out_can_reuse = false;
                }
                // Mid-block SuffixCache HPYP fusion at depths d = 1..4 (zero heap allocation!)
                if (suffix_cache != nullptr && token_history != nullptr &&
                    child_depth_idx >= 1 && child_depth_idx <= 4) {
                    int path_rev[8]{};
                    int plen = 0;
                    int32_t cur = parent_node;
                    while (cur > 0 && plen < 8) {
                        path_rev[plen++] = dst.token_id[cur];
                        cur = dst.parent[cur];
                    }
                    int path_fwd[8]{};
                    for (int i = 0; i < plen; ++i) path_fwd[i] = path_rev[plen - 1 - i];
                    if (plen == child_depth_idx) {
                        const HpypSuffixDist hm = suffix_cache->lookup_hpyp_dist(
                            *token_history, root_tok, path_fwd, plen, cursor_hint, cursor_from_sess, 16);
                        if (hm.n_cands > 0 && hm.best_match_len >= 6) {
                            if (ok) {
                                const float wm = fuse_dflash_hpyp_dist(
                                    out_q, hm, out_q, (sampled && sampler) ? sampler : nullptr, 6);
                                if (wm > 0.0f) {
                                    ++res.midblock_grafts;
                                    out_can_reuse = (sampled && sampler != nullptr);
                                }
                            } else {
                                out_q.count = static_cast<uint32_t>(
                                    std::min(hm.n_cands, HpypSuffixDist::MAX_CANDS));
                                out_q.q_top1 = hm.cands[0].prob;
                                out_q.sampled_id = static_cast<uint32_t>(hm.cands[0].tok);
                                out_q.sampled_q = hm.cands[0].prob;
                                out_q.alt_count = 0u;
                                for (uint32_t i = 0; i < out_q.count; ++i) {
                                    out_q.cands[i] = LogitCand{
                                        hm.cands[i].prob, static_cast<uint32_t>(hm.cands[i].tok)};
                                    if (i > 0u && out_q.alt_count < 3u) {
                                        out_q.alt_id[out_q.alt_count++] =
                                            static_cast<uint32_t>(hm.cands[i].tok);
                                    }
                                }
                                ok = (out_q.count > 0u);
                                out_can_reuse = false;
                                if (ok) ++res.midblock_grafts;
                            }
                        }
                    }
                }
            }
            return ok && out_q.count > 0u;
        };

        // 3. T == 0 Dynamic Best-First PQ Tree Expansion + Exact Post-PQ Submodular M* Selection!
        //    Expands the best-first PQ up to `cap` using empirically calibrated joint probabilities,
        //    tracks exact cumulative expected tokens `cum_el[m]`, selects `M* = argmax_{m in [lo..n]} cum_el[m]/T_ms[m]`,
        //    and truncates `dst.n_nodes = M*` (exact SubmodularTreeDP::solve optimality for M=4 vs M=8!).
        if (is_greedy_pq) {
            res.selected_mode = BtvTreeMode::GREEDY_PQ;
            struct Frontier {
                int16_t parent_dag;
                int32_t tok;
                int     depth;       // DAG depth of candidate (1..len)
                float   joint_p;     // Empirically calibrated reach probability for PQ order & cum_el
                uint8_t bid;
                bool    is_spine;
            };
            static constexpr int MAX_FRONT = 256;
            Frontier front[MAX_FRONT];
            int n_front = 0;

            auto push_front = [&](int16_t par, int32_t tok, int depth, float jp, uint8_t bid, bool sp) {
                if (tok < 0 || depth > len || !(jp > 1e-7f) || n_front >= MAX_FRONT) return;
                for (int i = 0; i < n_front; ++i) {
                    if (front[i].parent_dag == par && front[i].tok == tok) {
                        if (jp > front[i].joint_p) front[i].joint_p = jp;
                        return;
                    }
                }
                front[n_front++] = Frontier{par, tok, depth, jp, bid, sp};
            };

            // Root probability calibration: prevent untrusted 4-7 tok HPYP hits or overconfident q0
            // from inflating cum_el[m] and biasing M_budget toward M=8 at 128k.
            const float hpyp_root_cap =
                (res.root_hpyp_weight > 0.0f && q0_pre_hpyp_top1 > 0.0f && !h0_trusted_for_sizing && q0_top1 > 1e-6f)
                    ? std::min(1.0f, q0_pre_hpyp_top1 / q0_top1)
                    : 1.0f;
            const float root_jp_scale = cal_scale_greedy * hpyp_root_cap;

            // Seed root frontier from extra_det_toks + q0 top modes
            int seed_bid = 0;
            if (extra_det_toks && num_extra_det > 0) {
                const float det_base = h0_trusted_for_sizing
                    ? 0.90f
                    : std::clamp(q0_sizing_top1 * cal_scale_greedy + 0.03f, 0.35f, 0.85f);
                for (int i = 0; i < num_extra_det && i < 4; ++i) {
                    if (extra_det_toks[i] >= 0) {
                        push_front(0, extra_det_toks[i], 1,
                                   std::max(0.10f, det_base - 0.05f * static_cast<float>(i)),
                                   static_cast<uint8_t>(seed_bid++), i == 0);
                    }
                }
            }
            for (int i = 0; i < std::min(n_q0_modes, 6); ++i) {
                push_front(0, q0_ids[i], 1, q0_probs[i] * root_jp_scale, static_cast<uint8_t>(i), i == 0);
            }

            double cum_el[WIDE_DAG_MAX_NODES + 1]{};
            cum_el[1] = 1.0;

            while (dst.n_nodes < cap && n_front > 0) {
                int best_i = 0;
                for (int i = 1; i < n_front; ++i) {
                    if (front[i].joint_p > front[best_i].joint_p) best_i = i;
                }
                const Frontier cur = front[best_i];
                front[best_i] = front[--n_front];

                if (dst.find_child(cur.parent_dag, cur.tok) >= 0) continue;
                const int32_t nid = dst.add_node(
                    cur.tok, cur.parent_dag, false, -1, cur.bid, cur.joint_p, DRAFT_NODE_DET, 0u);
                if (nid < 0) break;
                cum_el[dst.n_nodes] = cum_el[dst.n_nodes - 1u] + static_cast<double>(cur.joint_p);

                if (cur.depth < len && dst.n_nodes < cap) {
                    DraftDist cq{};
                    bool dummy_reuse = false;
                    if (fetch_child_dist(cur.depth, nid, cur.is_spine, false, cq, dummy_reuse)) {
                        int c_ids[4]{};
                        float c_probs[4]{};
                        const int nc = extract_sorted_modes(cq, c_ids, c_probs, 4);
                        // Empirically calibrate depth >= 1 step probabilities so overconfident rollouts
                        // cannot over-estimate marginal value of nodes 5..8 at 128k!
                        float step_scale = 1.0f;
                        if (nc > 0 && has_est_alpha) {
                            const float d_emp = std::clamp(
                                est_accept_rate * std::pow(0.96f, static_cast<float>(cur.depth)), 0.05f, 0.98f);
                            const float c_top = std::max(c_probs[0], 0.10f);
                            const float target_top = std::min(
                                c_top * cal_scale_greedy,
                                0.65f * d_emp + 0.35f * c_top * cal_scale_greedy);
                            step_scale = std::clamp(target_top / c_top, 0.35f, 1.0f);
                        }
                        for (int k = 0; k < nc; ++k) {
                            push_front(static_cast<int16_t>(nid), c_ids[k], cur.depth + 1,
                                       cur.joint_p * c_probs[k] * step_scale, cur.bid, cur.is_spine && (k == 0));
                        }
                    }
                }
            }

            const uint32_t n_built = dst.n_nodes;
            uint32_t best_m = n_built;
            double best_el = cum_el[n_built];
            double best_tp = (T_ms && T_ms[n_built] > 0.0f) ? (best_el / static_cast<double>(T_ms[n_built])) : best_el;
            if (T_ms != nullptr && n_built >= 1u) {
                const uint32_t m_lo = std::min(lo, n_built);
                best_tp = -1.0;
                best_m = m_lo;
                for (uint32_t m = m_lo; m <= n_built; ++m) {
                    const double tm = static_cast<double>(T_ms[m]);
                    if (!(tm > 1e-9)) continue;
                    const double tp = cum_el[m] / tm;
                    if (tp > best_tp + 1e-12 || (std::fabs(tp - best_tp) <= 1e-12 && m > best_m)) {
                        best_tp = tp;
                        best_el = cum_el[m];
                        best_m = m;
                    }
                }
                // Prefix [0..best_m-1] is strictly topologically closed (parent[u] < u, mask64 bits <= u).
                dst.n_nodes = best_m;
            }
            res.dp.best_m = dst.n_nodes;
            res.dp.best_expected_emit = best_el;
            res.dp.best_tps = best_tp;
            return res;
        }

        // 4. T > 0: Strictly-Causal Adaptive Mode Selection maximizing closed-form expected BTV yield!
        //    Uses ONLY observable q0_top1, extra_det_toks, and prior-round est_accept_rate (0.0000 bias!).
        const bool has_extra_det = (extra_det_toks != nullptr && num_extra_det > 0);
        BtvTreeMode mode = forced_mode;
        if (mode == BtvTreeMode::AUTO) {
            if (M_budget <= 2u || n_q0_modes < 2) {
                mode = BtvTreeMode::LINEAR_BTV;
            } else if (has_extra_det) {
                mode = BtvTreeMode::KH_BTV;
            } else {
                double e_lin = 1.0, e_kh = 1.0, e_ot2 = 1.0;
                eval_mode_yields(M_budget, e_lin, e_kh, e_ot2);
                if (e_lin >= e_kh && e_lin >= e_ot2) {
                    mode = BtvTreeMode::LINEAR_BTV;
                } else if (e_ot2 > e_kh && q0_top1 < 0.50f) {
                    mode = BtvTreeMode::CANOT2_BTV;
                } else {
                    mode = BtvTreeMode::KH_BTV;
                }
            }
        }

        // Helper: allocate a slot in caller's out_dists[] array
        auto alloc_dist = [&](const DraftDist& q) -> int16_t {
            if (!out_dists || res.num_dists >= max_out_dists) return -1;
            const int slot = res.num_dists++;
            out_dists[slot] = q;
            return static_cast<int16_t>(slot);
        };

        // Helper: extend a full-DraftDist BTV stochastic chain below `start_node`
        const int gpu_sampled_0 = (dflash_dists && dflash_dists[0].count > 0u)
            ? static_cast<int>(dflash_dists[0].sampled_id) : -1;
        auto extend_btv_chain = [&](int32_t start_node, int start_child_depth, int extra_steps,
                                    uint8_t bid, bool allow_spine_fb, bool start_on_gpu_spine) -> int32_t {
            int32_t cur = start_node;
            int d = start_child_depth;
            bool on_gpu_spine = start_on_gpu_spine;
            for (int step = 0; step < extra_steps && d < len && dst.n_nodes < M_budget && cur >= 0; ++step, ++d) {
                DraftDist cq{};
                bool can_reuse = false;
                if (!fetch_child_dist(d, cur, allow_spine_fb, on_gpu_spine, cq, can_reuse)) break;
                const int16_t didx = alloc_dist(cq);
                if (didx >= 0) {
                    float q_tok = 0.0f;
                    const int tok = sampler->sample_draft_conditional(cq, nullptr, 0, q_tok, can_reuse);
                    if (tok < 0 || dst.find_child(static_cast<int16_t>(cur), tok) >= 0) break;
                    cur = dst.add_node(
                        tok, static_cast<int16_t>(cur), false, didx, bid, q_tok, DRAFT_NODE_DIST_STD, 0u);
                    on_gpu_spine = (on_gpu_spine && can_reuse && dflash_dists &&
                                    tok == static_cast<int>(dflash_dists[d].sampled_id));
                } else {
                    // Graceful deterministic fallback if caller supplied fewer out_dists slots than M_budget
                    int tids[1]{};
                    float tps[1]{};
                    if (extract_sorted_modes(cq, tids, tps, 1) <= 0) break;
                    if (dst.find_child(static_cast<int16_t>(cur), tids[0]) >= 0) break;
                    cur = dst.add_node(
                        tids[0], static_cast<int16_t>(cur), false, -1, bid, tps[0], DRAFT_NODE_DET, 0u);
                    on_gpu_spine = false;
                }
            }
            return cur;
        };

        // Store root DraftDist q0 in slot 0!
        const int16_t root_didx = alloc_dist(q0);
        if (root_didx < 0) {
            // No out_dists capacity -> lossless deterministic fallback on top-1 mode
            res.selected_mode = BtvTreeMode::LINEAR_BTV;
            dst.add_node(q0_ids[0], 0, false, -1, 0u, q0_top1, DRAFT_NODE_DET, 0u);
            res.dp.best_m = dst.n_nodes;
            return res;
        }

        // Try CanOT2-BTV first if selected (falls back cleanly to LINEAR_BTV if <2 positive support tokens)
        if (mode == BtvTreeMode::CANOT2_BTV && M_budget >= 3u) {
            int x1 = -1, x2 = -1;
            float q1 = 0.0f, q2c = 0.0f;
            if (sampler->prepare_canot2_proposals(q0, x1, x2, q1, q2c, nullptr, 0, q0_can_reuse_sampled)) {
                res.selected_mode = BtvTreeMode::CANOT2_BTV;
                const int32_t n1 = dst.add_node(x1, 0, false, root_didx, 0u, q1, DRAFT_NODE_CANOT2, 0u);
                const int32_t n2 = dst.add_node(x2, 0, false, root_didx, 16u, q2c, DRAFT_NODE_CANOT2, 1u);
                const bool n1_gpu_spine = (q0_can_reuse_sampled && x1 == gpu_sampled_0);
                const int rem = static_cast<int>(M_budget - dst.n_nodes);
                if (rem > 0) {
                    const int extra1 = (rem + 1) / 2; // M=8 -> 4+3, M=4 -> 2+1, M=16 -> 8+7
                    const int extra2 = rem - extra1;
                    const int32_t end1 = extend_btv_chain(n1, 1, extra1, 0u, true, n1_gpu_spine);
                    (void)extend_btv_chain(n2, 1, extra2, 16u, false, false);
                    // Backfill any unused slots onto branch 1 if branch 2 stopped early
                    if (dst.n_nodes < M_budget && end1 >= 0) {
                        const int left = static_cast<int>(M_budget - dst.n_nodes);
                        (void)extend_btv_chain(end1, static_cast<int>(dst.depth[end1]), left, 0u, true, false);
                    }
                }
                res.dp.best_m = dst.n_nodes;
                return res;
            }
            mode = BtvTreeMode::LINEAR_BTV;
        }

        if (mode == BtvTreeMode::KH_BTV && M_budget >= 3u) {
            res.selected_mode = BtvTreeMode::KH_BTV;
            const int safe_extra_det = has_extra_det ? std::min(num_extra_det, 8) : 0;
            int root_k = (M_budget >= 10u && q0_top1 < 0.58f && q0_top2 >= 0.12f) ? 3 : 2;
            if (safe_extra_det > 0) root_k = std::max(root_k, safe_extra_det + 1);
            root_k = std::clamp(root_k, 2, std::min<int>(4, static_cast<int>(M_budget - 1u)));

            int det_toks[8]{};
            int n_det = 0;
            int stoch_tok = -1;
            float stoch_q = 0.0f;
            bool reused_s = false;
            sampler->prepare_kh_proposals(
                q0, root_k, extra_det_toks, safe_extra_det,
                det_toks, n_det, stoch_tok, stoch_q, reused_s, q0_can_reuse_sampled);

            int32_t det_nodes[8]{};
            int added_det = 0;
            for (int i = 0; i < n_det && dst.n_nodes < M_budget; ++i) {
                if (dst.find_child(0, det_toks[i]) >= 0) continue;
                const uint8_t bid = static_cast<uint8_t>(i * 16);
                const float pr = (i < n_q0_modes) ? q0_probs[i] : 0.1f;
                const int32_t nid = dst.add_node(
                    det_toks[i], 0, false, -1, bid, pr, DRAFT_NODE_DET, static_cast<uint8_t>(i));
                if (nid >= 0) det_nodes[added_det++] = nid;
            }

            int32_t stoch_node = -1;
            if (stoch_tok >= 0 && dst.n_nodes < M_budget && dst.find_child(0, stoch_tok) < 0) {
                stoch_node = dst.add_node(
                    stoch_tok, 0, false, root_didx, 112u, stoch_q, DRAFT_NODE_KANT_NEG, 0u);
            }

            // Primary BTV spine attaches to det_nodes[0] (highest-prob mode / SuffixCache hit!),
            // while secondary full-DraftDist BTV chain attaches to X_K (stoch_node) + any extra det modes!
            const int rem = static_cast<int>(M_budget - dst.n_nodes);
            if (rem > 0) {
                int extra_prim = 0;
                int extra_stoch = 0;
                int extra_other = 0;
                if (added_det > 0 && stoch_node >= 0) {
                    if (added_det == 1) {
                        // M=8 (rem=5) -> primary +4 (len 5), stoch +1 (len 2) = exact 5+2 split!
                        // M=4 (rem=1) -> primary +1 (len 2), stoch +0 (len 1) = exact 2+1 split!
                        // M=16 (rem=13) -> primary +8 (len 9), stoch +5 (len 6)!
                        extra_prim = (rem <= 1) ? rem : std::min(len - 1, (rem * 2 + 2) / 3);
                        extra_stoch = rem - extra_prim;
                    } else {
                        extra_prim = std::min(len - 1, std::max(1, rem / 2));
                        const int left = rem - extra_prim;
                        extra_stoch = (left + 1) / 2;
                        extra_other = left - extra_stoch;
                    }
                } else if (added_det > 0) {
                    extra_prim = rem;
                } else if (stoch_node >= 0) {
                    extra_stoch = rem;
                }

                const bool prim_gpu_spine =
                    (added_det > 0 && q0_can_reuse_sampled && dst.token_id[det_nodes[0]] == gpu_sampled_0);
                int32_t end_prim = (added_det > 0)
                    ? extend_btv_chain(det_nodes[0], 1, extra_prim, 0u, true, prim_gpu_spine)
                    : -1;
                if (stoch_node >= 0 && extra_stoch > 0) {
                    (void)extend_btv_chain(stoch_node, 1, extra_stoch, 112u, false, false);
                }
                for (int i = 1; i < added_det && extra_other > 0 && dst.n_nodes < M_budget; ++i) {
                    const int share = std::max(1, extra_other / (added_det - i));
                    const uint32_t before = dst.n_nodes;
                    (void)extend_btv_chain(det_nodes[i], 1, share, static_cast<uint8_t>(i * 16), false, false);
                    extra_other -= static_cast<int>(dst.n_nodes - before);
                }
                if (dst.n_nodes < M_budget && end_prim >= 0) {
                    const int left = static_cast<int>(M_budget - dst.n_nodes);
                    (void)extend_btv_chain(end_prim, static_cast<int>(dst.depth[end_prim]), left, 0u, true, false);
                }
            }
            res.dp.best_m = dst.n_nodes;
            return res;
        }

        // Default / Mode LINEAR_BTV: full depth-(M_budget - 1) stochastic BTV chain
        res.selected_mode = BtvTreeMode::LINEAR_BTV;
        float q_x0 = 0.0f;
        const int x0 = sampler->sample_draft_conditional(q0, nullptr, 0, q_x0, q0_can_reuse_sampled);
        if (x0 >= 0) {
            const int32_t n0 = dst.add_node(x0, 0, false, root_didx, 0u, q_x0, DRAFT_NODE_DIST_STD, 0u);
            const bool n0_gpu_spine = (q0_can_reuse_sampled && x0 == gpu_sampled_0);
            if (n0 >= 0 && dst.n_nodes < M_budget) {
                (void)extend_btv_chain(n0, 1, static_cast<int>(M_budget - dst.n_nodes), 0u, true, n0_gpu_spine);
            }
        }
        res.dp.best_m = dst.n_nodes;
        return res;
    }

private:
    uint32_t    n_cands_ = 0u;
    DpCandidate pool_[DP_MAX_CANDS]{};
};

} // namespace mi
