#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mi {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // JSON object string
};

struct ContentPart {
    bool is_image = false;
    std::string text;     // untrusted text when !is_image (encoded with parse_special=false)
    int image_tokens = 0; // exact <|image_pad|> count when is_image
    bool cache_breakpoint = false; // explicit Anthropic cache_control breakpoint after this part
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string name;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
    std::vector<ContentPart> parts; // optional structured multimodal parts; if empty, uses `content`
    bool cache_breakpoint = false;  // explicit Anthropic cache_control breakpoint after this message
};

class Tokenizer {
public:
    Tokenizer() = default;
    ~Tokenizer();

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    void load(const std::string& model_dir, const std::string& arch);

    std::vector<int> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int>& ids, bool skip_special = false) const;
    std::string decode_token(int id, bool skip_special = false) const;

    // Format messages using native Qwen3.8 or Inkling 2 Mini chat template (with full tool + reasoning support)
    std::string apply_chat_template(
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt = true,
        const std::string& reasoning_effort = "none",
        const std::vector<std::string>& tools_json = {},
        bool system_before_tools = false
    ) const;

    // Safe piecewise chat-template tokenization:
    // - template control tags use parse_special=true
    // - untrusted message/tool/reasoning text uses parse_special=false (blocks <|im_end|>/<|image_pad|> injection)
    // - ContentPart{is_image=true} inserts exact <|vision_start|> + N*<|image_pad|> + <|vision_end|> token IDs
    // - Optional out_system_prefix_len receives the exact token count of the leading pure-text system+tools block
    // - When system_before_tools is true (e.g. Anthropic /v1/messages or cache_control), static system precedes <tools>
    // - Optional out_cache_breakpoints receives exact token offsets for explicit cache_control breakpoints
    std::vector<int> encode_chat_template(
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt = true,
        const std::string& reasoning_effort = "none",
        const std::vector<std::string>& tools_json = {},
        size_t* out_system_prefix_len = nullptr,
        bool system_before_tools = false,
        std::vector<size_t>* out_cache_breakpoints = nullptr,
        const std::vector<size_t>& tool_breakpoint_indices = {}
    ) const;

    int vocab_size() const { return static_cast<int>(id_to_span_.size()); }
    bool is_special(int id) const;
    std::string_view token_sv(int id) const;

    // Prefix-cached chat-template tokenization: reuses exact token slices & breakpoints across
    // unchanged leading messages in multi-turn conversations (100% bit-exact with encode_chat_template).
    struct PrefixCacheEntry {
        uint64_t header_h1 = 0, header_h2 = 0;
        size_t header_bytes = 0;
        size_t header_tok_len = 0;
        size_t sys_prefix_len = 0;
        std::vector<size_t> header_bps;
        // Breakpoint-independent header span map so moving cache_control never thrashes token cache
        bool sys_has_img = false;
        size_t sys_before_tools_bp = 0;
        size_t tools_block_end_bp = 0;
        std::vector<size_t> sys_seg_tok_ends;
        std::vector<std::vector<size_t>> sys_part_tok_ends;
        std::vector<size_t> tool_tok_ends;

        struct MsgBoundary {
            uint64_t cum_h1 = 0, cum_h2 = 0;
            size_t cum_bytes = 0;
            size_t tok_end = 0;
            size_t bp_end = 0;
            bool emitted = true;
            std::vector<size_t> part_tok_ends;
        };
        std::vector<MsgBoundary> boundaries; // indexed by (msg_idx - lead_sys_end)
        std::vector<int> tokens;             // tokens up through last message (excludes generation prompt)
        std::vector<size_t> breakpoints;
        uint64_t lru_tick = 0;
    };

    std::vector<int> encode_chat_template_cached(
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt,
        const std::string& reasoning_effort,
        const std::vector<std::string>& tools_json,
        size_t* out_system_prefix_len,
        bool system_before_tools,
        std::vector<size_t>* out_cache_breakpoints,
        const std::vector<size_t>& tool_breakpoint_indices,
        std::vector<PrefixCacheEntry>& cache_entries,
        uint64_t& cache_tick,
        size_t max_entries = 4
    ) const;

private:
    enum class FastPreTok : uint8_t {
        NONE = 0,
        QWEN35, // Qwen3.5 / Qwen3.8 regex ([\p{L}\p{M}]+, \p{N})
        QWEN2,  // Qwen2 / Qwen2.5 regex (\p{L}+, \p{N})
        CL100K, // cl100k_base / Llama-3 regex (\p{L}+, \p{N}{1,3})
        O200K,  // Inkling 2 / o200k_base regex
        GEMMA4  // Gemma 4 SPM-style BPE (space->▁, split on \n runs, raw UTF-8 + <0xXX> fallback)
    };

    struct TokenSpan {
        uint32_t off = UINT32_MAX;
        uint32_t len = 0;
    };

    struct MergeSlot {
        uint64_t key = UINT64_MAX;
        int32_t rank = -1;
        int32_t merged_id = -1;
    };

    std::string arch_;
    bool use_nfc_ = false;
    bool ignore_merges_ = false;
    bool is_tiktoken_ = false;
    int tiktoken_num_base_ = 0;
    bool is_spm_bpe_ = false;
    bool spm_prepend_space_ = false;
    bool qwen_has_reasoning_effort_ = true;
    bool qwen_preserve_thinking_ = true;
    bool qwen4_tool_role_ = false;
    FastPreTok fast_pretok_ = FastPreTok::NONE;
    uint64_t instance_id_ = 0;
    void* regex_handle_ = nullptr; // NSRegularExpression* fallback for unknown regexes (retained via CFBridgingRetain)
    std::vector<void*> extra_regex_handles_; // Additional sequential Split(Regex) steps in Sequence pre_tokenizer (e.g. DeepSeek-V2)
    bool split_individual_digits_ = false;   // HF Digits(individual_digits=true) pre_tokenizer step

    // Compact flat contiguous vocab & merge tables (~14 MiB vs ~81.5 MiB unordered_map)
    std::vector<char> vocab_arena_;
    std::vector<TokenSpan> id_to_span_;
    std::vector<int32_t> tok_ht_ids_; // open-addressed token string -> id (-1 = empty)
    size_t tok_ht_mask_ = 0;
    std::vector<MergeSlot> merge_ht_; // open-addressed (id_a<<32)|id_b -> {rank, merged_id} in one 16B slot
    size_t merge_ht_mask_ = 0;

    // All added_tokens (both special:true and special:false) matched during encode(..., parse_special=true)
    std::unordered_map<std::string, int> added_to_id_;
    std::vector<std::string> added_tokens_sorted_; // longest first
    std::vector<std::pair<std::string, int>> added_by_first_byte_[256]; // longest first per leading byte
    bool added_first_byte_[256] = {};
    // Only added_tokens with "special": true (stripped when skip_special=true; reported by is_special())
    std::unordered_set<int> special_ids_;
    // All added_tokens IDs (for O(1) lookup in decode_token without allocating std::string!)
    std::unordered_set<int> added_ids_;

    // ByteLevel GPT-2 byte <-> unicode char tables
    std::string byte_to_utf8_[256];
    int byte_to_id_[256] = {};
    int spm_byte_to_id_[256] = {};
    int16_t cp_to_byte_[512] = {};

    int find_token_id(std::string_view sv) const;
    uint64_t find_merge(uint64_t key) const;

    void init_byte_level_tables();
    struct BpeScratch;
    BpeScratch& acquire_tls_scratch() const;
    void bpe_encode_piece_into(std::string_view raw_bytes, std::vector<int>& out, BpeScratch& scratch) const;
    void bpe_encode_spm_piece_into(std::string_view raw_piece, std::vector<int>& out, BpeScratch& scratch,
                                   bool prepend_space = false) const;
    std::vector<int> bpe_encode_piece(const std::string& raw_bytes) const;
    void encode_ordinary(const std::string& text, std::vector<int>& out) const;
    void encode_ordinary_with_scratch(
        std::string_view text,
        std::vector<int>& out,
        BpeScratch& scratch,
        const std::vector<size_t>* mark_byte_offsets = nullptr,
        std::vector<size_t>* out_mark_tok_offsets = nullptr
    ) const;
};

} // namespace mi
