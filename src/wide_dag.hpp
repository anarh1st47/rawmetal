#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "sampler.hpp"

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

    // 1. Build in-range children lists and identify roots of this SubDAG forest
    std::array<std::vector<uint16_t>, WIDE_DAG_MAX_NODES> children{};
    std::vector<uint16_t> roots;
    roots.reserve(16);

    for (uint32_t u = start_node; u < end_node; ++u) {
        const int16_t p = dag.parent[u];
        if (p >= static_cast<int32_t>(u)) return plan; // non-topological invalid tree
        if (in_range(p)) {
            children[static_cast<uint32_t>(p)].push_back(static_cast<uint16_t>(u));
        } else {
            roots.push_back(static_cast<uint16_t>(u));
        }
    }
    if (roots.empty()) return plan;

    // 2. Bottom-up subtree sizes inside this SubDAG
    std::array<uint16_t, WIDE_DAG_MAX_NODES> sub_size{};
    for (int32_t u = static_cast<int32_t>(end_node) - 1; u >= static_cast<int32_t>(start_node); --u) {
        uint16_t sz = 1u;
        for (uint16_t c : children[static_cast<uint32_t>(u)]) {
            sz = static_cast<uint16_t>(sz + sub_size[c]);
        }
        sub_size[static_cast<uint32_t>(u)] = sz;
    }

    // 3. Sort children ascending by subtree size -> light children first, heaviest child LAST!
    for (uint32_t u = start_node; u < end_node; ++u) {
        auto& ch = children[u];
        if (ch.size() >= 2u) {
            std::sort(ch.begin(), ch.end(), [&](uint16_t a, uint16_t b) {
                return (sub_size[a] != sub_size[b]) ? (sub_size[a] < sub_size[b]) : (a < b);
            });
        }
    }

    // 4. Iterative Heavy-Light DFS emitting exact HlDfsSteps with guaranteed <= 7 SRAM slots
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
    std::vector<Frame> work;
    work.reserve(n);

    for (size_t r_idx = 0; r_idx < roots.size(); ++r_idx) {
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

        work.push_back(Frame{r, r_flag, HL_SLOT_NONE, r_bnd, HL_SLOT_NONE});

        while (!work.empty()) {
            const Frame f = work.back();
            work.pop_back();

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

            const auto& ch = children[f.node];
            if (ch.size() == 1u) {
                // Single child: advance strictly in-place in registers (0 SRAM traffic!)
                work.push_back(Frame{ch[0], 0u, HL_SLOT_NONE, HL_SLOT_NONE, HL_SLOT_NONE});
            } else if (ch.size() >= 2u) {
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
                // Heavy child (ch.back()): loads sv and frees sv immediately on entry!
                work.push_back(Frame{ch.back(), HL_FLAG_LOAD_STACK, sv, HL_SLOT_NONE, sv});
                // Middle light children: load sv (keeping sv live)
                for (int i = static_cast<int>(ch.size()) - 2; i >= 1; --i) {
                    work.push_back(Frame{ch[static_cast<size_t>(i)], HL_FLAG_LOAD_STACK, sv, HL_SLOT_NONE, HL_SLOT_NONE});
                }
                // Lightest child (ch[0]): executes IMMEDIATELY next while registers already hold f.node's state!
                work.push_back(Frame{ch[0], 0u, HL_SLOT_NONE, HL_SLOT_NONE, HL_SLOT_NONE});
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
    if (dag.n_nodes == 0 || win_node >= dag.n_nodes) return pr;

    uint16_t rev[WIDE_DAG_MAX_NODES];
    uint32_t len = 0;
    int32_t cur = static_cast<int32_t>(win_node);
    while (cur >= 0 && len < WIDE_DAG_MAX_NODES) {
        rev[len++] = static_cast<uint16_t>(cur);
        cur = dag.parent[cur];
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

    std::array<std::vector<uint16_t>, WIDE_DAG_MAX_NODES> children{};
    for (uint32_t u = 1u; u < M; ++u) {
        const int16_t p = src.parent[u];
        if (p < 0 || p >= static_cast<int32_t>(u)) return out;
        children[static_cast<uint32_t>(p)].push_back(static_cast<uint16_t>(u));
    }

    auto count_boundary_parents = [&](const std::array<uint8_t, WIDE_DAG_MAX_NODES>& in_a) -> uint32_t {
        uint32_t cnt = 0;
        for (uint32_t u = 0; u < M; ++u) {
            if (!in_a[u]) continue;
            for (uint16_t c : children[u]) {
                if (!in_a[c]) { ++cnt; break; }
            }
        }
        return cnt;
    };

    // Strategy 1: Priority/spine-first ancestor-closed selection (keeps primary branch spine contiguous in SubDAG-A!)
    std::array<uint8_t, WIDE_DAG_MAX_NODES> in_a{};
    in_a[0] = 1u;
    uint32_t sel_cnt = 1u;
    std::array<uint16_t, WIDE_DAG_MAX_NODES> rem_children{};
    for (uint32_t u = 0; u < M; ++u) rem_children[u] = static_cast<uint16_t>(children[u].size());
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
    std::vector<uint16_t> order;
    order.reserve(M);
    for (uint32_t u = 0; u < M; ++u) {
        if (in_a[u]) order.push_back(static_cast<uint16_t>(u));
    }
    for (uint32_t u = 0; u < M; ++u) {
        if (!in_a[u]) order.push_back(static_cast<uint16_t>(u));
    }
    if (order.size() != M) return out;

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
    if (dag.n_nodes == 0 || !node_argmax_tok) return res;

    auto is_eos = [&](int32_t tok) -> bool {
        if (!eos_token_ids) return false;
        for (int e : *eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    std::array<std::vector<uint16_t>, WIDE_DAG_MAX_NODES> children{};
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        if (dag.parent[u] >= 0) {
            children[static_cast<uint32_t>(dag.parent[u])].push_back(static_cast<uint16_t>(u));
        }
    }

    uint16_t cur = 0u;
    res.accepted_nodes.push_back(cur);

    while (true) {
        const int32_t pred = node_argmax_tok[cur];
        int32_t match_child = -1;
        for (uint16_t c : children[cur]) {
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
    if (dag.n_nodes == 0 || (!logits_rows && !gpu_cands_rows)) return res;

    auto is_eos = [&](int tok) -> bool {
        if (!eos_token_ids) return false;
        for (int e : *eos_token_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    std::array<std::vector<uint16_t>, WIDE_DAG_MAX_NODES> children{};
    for (uint32_t u = 1u; u < dag.n_nodes; ++u) {
        if (dag.parent[u] >= 0) {
            children[static_cast<uint32_t>(dag.parent[u])].push_back(static_cast<uint16_t>(u));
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

        const auto& ch = children[cur];

        if (sampler.is_greedy()) {
            const int pred = row_cands
                ? sampler.sample_from_cands(row_cands, row_cnt, max_cands, row_logits, vocab_size)
                : sampler.sample(row_logits, vocab_size);
            res.emitted_tokens.push_back(pred);

            int32_t match_child = -1;
            for (uint16_t c : ch) {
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

        // Check whether any child carries a valid DraftDist
        bool any_valid_dist = false;
        uint16_t kant_node = WIDE_DAG_MAX_NODES;
        for (uint16_t c : ch) {
            const int16_t didx = dag.draft_dist_idx[c];
            if (draft_dists && didx >= 0 && didx < num_draft_dists) {
                any_valid_dist = true;
                if (dag.draft_node_kind[c] == DRAFT_NODE_KANT_NEG && kant_node == WIDE_DAG_MAX_NODES) {
                    kant_node = c;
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
            for (uint16_t c : ch) {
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

        if (kant_node < WIDE_DAG_MAX_NODES) {
            // Kantorovich Negative Coupling (q_{\setminus S} in slot 0, deterministic S in 1..n_ch-1)
            const DraftDist* kdist = &draft_dists[dag.draft_dist_idx[kant_node]];
            child_nodes[0] = kant_node;
            child_toks[0] = dag.token_id[kant_node];
            n_ch = 1;
            for (uint16_t c : ch) {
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
            for (uint16_t c : ch) {
                const int16_t didx = dag.draft_dist_idx[c];
                if (!child0_dist && draft_dists && didx >= 0 && didx < num_draft_dists) {
                    child0_dist = &draft_dists[didx];
                    child_nodes[0] = c;
                    child_toks[0] = dag.token_id[c];
                    n_ch = 1;
                    break;
                }
            }
            for (uint16_t c : ch) {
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
        float decay       = 0.96f;  // Exponential window half-life ~250 tokens
        float min_trials  = 30.0f;  // Floor on effective sample size for stable variance
        float lcb_z       = 0.5f;   // Conservative upper hazard bound: h_mean + lcb_z * h_std
        float min_hazard  = 0.002f;
        float max_hazard  = 0.15f;
    };

    BetaGeomHazardEstimator() : cfg_{} { reset(); }
    explicit BetaGeomHazardEstimator(Config cfg) : cfg_(cfg) { reset(); }

    void reset() {
        h_fails_  = cfg_.init_fails;
        h_trials_ = cfg_.init_trials;
    }

    // Record one speculative span outcome (0 <= accepted_len <= planned_len).
    void observe(int accepted_len, int planned_len) {
        const int acc = std::max(0, accepted_len);
        const int plan = std::max(1, planned_len);
        const float hit_end = (acc < plan) ? 1.0f : 0.0f;
        h_fails_  = h_fails_  * cfg_.decay + hit_end;
        h_trials_ = h_trials_ * cfg_.decay + static_cast<float>(acc + 1);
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
        return std::clamp(hu, cfg_.min_hazard, cfg_.max_hazard);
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
        const double jp = std::clamp(child_joint_p, 0.0, pool_[par].joint_p);

        if (merge_if_exists) {
            const int32_t existing = find_child(par, tok);
            if (existing >= 0) {
                // Combine disjoint branch mass while keeping joint_p <= parent's joint_p!
                pool_[existing].joint_p = std::min(pool_[par].joint_p, pool_[existing].joint_p + jp);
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
        n.node_kind = (node_kind == 0xFFu)
            ? static_cast<uint8_t>(dist_idx >= 0 ? DRAFT_NODE_DIST_STD : DRAFT_NODE_DET)
            : node_kind;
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
        const double cp = std::clamp(cond_p, 0.0, 1.0);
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
        double branch_jp = pool_[par].joint_p;
        const int lim = std::min(spec.len, max_depth_cap);
        for (int i = 0; i < lim; ++i) {
            if (pool_[cur].depth >= static_cast<uint16_t>(max_depth_cap)) break;
            const double cp = std::clamp(
                spec.step_probs
                    ? static_cast<double>(spec.step_probs[i])
                    : static_cast<double>(i == 0 ? spec.p_first : spec.p_step),
                0.0, 1.0);
            branch_jp *= cp;
            if (branch_jp <= 1e-12) break;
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
        res.best_m = std::min(best_m, count);
        res.best_expected_emit = best_e;
        res.best_tps = std::max(0.0, best_tps);
        return res;
    }

    // Materialize the optimal prefix `sol.chosen[0..sol.best_m-1]` directly into `dst` (topological order!).
    void materialize(const DpSolveResult& sol, WideDag& dst, uint32_t base_pos) const {
        dst.reset(base_pos);
        if (sol.best_m == 0u || n_cands_ == 0u) return;

        int16_t cand_to_dag[DP_MAX_CANDS];
        std::fill(cand_to_dag, cand_to_dag + n_cands_, static_cast<int16_t>(-1));

        for (uint32_t i = 0; i < sol.best_m; ++i) {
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
        const double c_tv = sampled ? std::clamp(static_cast<double>(kh_tv_scale), 0.15, 0.95) : 1.0;

        // Phase A: Exact PQ-DP shape planning on deterministic `plan_probs[d][0..W-1]`!
        // Encode virtual shape roles in token_id:
        //   spine node at depth d:       role = 0,          meta = d
        //   sibling root r in [1..W-1]:  role = r,          meta = d
        //   bigram cont for (d, r, step):role = 10 + r,     meta = d
        // When `sampled == true`, model Kantorovich-Hybrid KH-K marginal acceptance directly:
        //   - K_d = 1 (Leviathan stochastic child) accepts with ~1 - c_tv * (1 - q_0) (NOT raw q_0).
        //   - K_d = 2 (top-1 det + residual X_2) captures residual coupling boost + c_tv * q_1.
        //   - K_d >= 3 adds diminishing c_tv * q_s bounded by remaining rejection mass (sum <= 1.0).
        // Strictly deterministic from `plan_probs` and causal `kh_tv_scale` -> 0.0000 bias!
        reset(root_tok, 0u);
        int32_t sp_par = 0;
        for (int d = 0; d < len; ++d) {
            const double q0 = plan_probs ? std::clamp(static_cast<double>(plan_probs[d][0]), 0.0, 1.0) : 0.75;
            const double p1 = sampled ? std::clamp(1.0 - c_tv * (1.0 - q0), 0.05, 0.98) : q0;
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
                    const double qs = std::clamp(static_cast<double>(plan_probs[d][s]), 0.0, 1.0);
                    if (qs <= 1e-6) continue;
                    double ps = qs;
                    if (sampled) {
                        const double raw_kh = (s == 1)
                            ? (c_tv * (qs + 0.25 * q0 * (1.0 - q0)))
                            : (c_tv * qs);
                        ps = std::min(rem_rej, raw_kh);
                        rem_rej = std::max(0.0, rem_rej - ps);
                    }
                    if (ps <= 1e-6) continue;
                    const int32_t sib_root = add_candidate(
                        /*tok=*/(s * 100 + d),
                        static_cast<int16_t>(sp_par),
                        ps,
                        /*bid=*/static_cast<uint8_t>(s * 16 + d),
                        false, -1, DRAFT_NODE_DET, static_cast<uint8_t>(s), false
                    );
                    if (sib_root >= 0 && enable_bigram_cont && s <= 2) {
                        // 0-ms bigram_dot continuation chain for top-2 (s=1) and top-3 (s=2) siblings!
                        const double rk_fac = (s == 1) ? 1.0 : 0.85;
                        int32_t c_par = sib_root;
                        for (int dn = d + 1; dn < len; ++dn) {
                            const double p_next_sp = std::clamp(static_cast<double>(plan_probs[dn][0]), 0.0, 1.0);
                            const double p_cont = std::min(0.90, static_cast<double>(bigram_decay_ratio) * p_next_sp) * rk_fac;
                            if (p_cont <= 1e-6) break;
                            c_par = add_candidate(
                                /*tok=*/((10 + s) * 100 + d),
                                static_cast<int16_t>(c_par),
                                p_cont,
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

        const DpSolveResult sol = solve(T_ms, cap, lo);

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
                    if (width_at_depth[d] < 1) width_at_depth[d] = 1;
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
                // In 100% of cases, q_d.sampled_id is one of these children -> GPU spine attaches right under it!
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

        return sol;
    }

private:
    uint32_t    n_cands_ = 0u;
    DpCandidate pool_[DP_MAX_CANDS]{};
};

} // namespace mi
