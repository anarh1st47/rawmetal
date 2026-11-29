#import <Foundation/Foundation.h>

#include "tokenizer.hpp"
#include "json.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <malloc/malloc.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mi {

namespace {

inline uint64_t hash_sv_fnv1a(std::string_view sv) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : sv) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t hash_u64_mix(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ull;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebull;
    k ^= k >> 31;
    return k;
}

inline size_t next_pow2(size_t n) {
    size_t p = 64;
    while (p < n) p <<= 1;
    return p;
}

// Lightweight zero-DOM streaming JSON scanner for tokenizer.json (~15 MiB):
// avoids allocating ~1.5M transient Json/unordered_map nodes (~150 MiB Malloc Small fragmentation).
struct StreamCursor {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    uint32_t parse_hex4() {
        if (end - p < 4) throw std::runtime_error("tokenizer.json: truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("tokenizer.json: invalid \\u hex");
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    void parse_string_into(std::string& out) {
        out.clear();
        if (p >= end || *p != '"') throw std::runtime_error("tokenizer.json: expected '\"'");
        ++p;
        const char* seg = p;
        while (p < end) {
            unsigned char c = static_cast<unsigned char>(*p);
            if (c == '"') {
                if (p > seg) out.append(seg, static_cast<size_t>(p - seg));
                ++p;
                return;
            }
            if (c == '\\') {
                if (p > seg) out.append(seg, static_cast<size_t>(p - seg));
                ++p;
                if (p >= end) throw std::runtime_error("tokenizer.json: truncated escape");
                char esc = *p++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                                const char* saved_p = p;
                                p += 2;
                                uint32_t lo = parse_hex4();
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                } else {
                                    // Lone high surrogate followed by non-low \uXXXX: rewind so next escape isn't dropped
                                    p = saved_p;
                                    cp = 0xFFFDu;
                                }
                            } else {
                                cp = 0xFFFDu;
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            cp = 0xFFFDu;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("tokenizer.json: bad escape");
                }
                seg = p;
            } else {
                ++p;
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }

    void skip_string() {
        if (p >= end || *p != '"') throw std::runtime_error("tokenizer.json: expected '\"'");
        ++p;
        while (p < end) {
            char c = *p++;
            if (c == '"') return;
            if (c == '\\') {
                if (p >= end) throw std::runtime_error("tokenizer.json: truncated escape");
                ++p;
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }

    int64_t parse_int64() {
        skip_ws();
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        if (p >= end || *p < '0' || *p > '9') throw std::runtime_error("tokenizer.json: expected integer");
        uint64_t v = 0;
        const uint64_t limit = neg ? (static_cast<uint64_t>(INT64_MAX) + 1ull)
                                   : static_cast<uint64_t>(INT64_MAX);
        while (p < end && *p >= '0' && *p <= '9') {
            const uint64_t d = static_cast<uint64_t>(*p - '0');
            if (v > (limit - d) / 10ull) {
                throw std::runtime_error("tokenizer.json: integer overflow");
            }
            v = v * 10ull + d;
            ++p;
        }
        if (neg) {
            if (v == static_cast<uint64_t>(INT64_MAX) + 1ull) return INT64_MIN;
            return -static_cast<int64_t>(v);
        }
        return static_cast<int64_t>(v);
    }

    std::string_view skip_value(int depth = 0) {
        if (depth > 128) throw std::runtime_error("tokenizer.json: max nesting depth exceeded");
        skip_ws();
        if (p >= end) throw std::runtime_error("tokenizer.json: unexpected EOF");
        const char* start = p;
        char c = *p;
        if (c == '"') {
            skip_string();
        } else if (c == '{' || c == '[') {
            char close_ch = (c == '{') ? '}' : ']';
            ++p;
            int nest = 1;
            while (p < end && nest > 0) {
                char ch = *p;
                if (ch == '"') {
                    skip_string();
                } else if (ch == '{' || ch == '[') {
                    if (++nest > 128) throw std::runtime_error("tokenizer.json: max nesting depth exceeded");
                    ++p;
                } else if (ch == '}' || ch == ']') {
                    --nest;
                    ++p;
                } else {
                    ++p;
                }
            }
            if (nest != 0 || *(p - 1) != close_ch) {
                throw std::runtime_error("tokenizer.json: unmatched bracket");
            }
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' &&
                   *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
                ++p;
            }
            if (p == start) {
                throw std::runtime_error("tokenizer.json: unexpected token");
            }
        }
        return std::string_view(start, static_cast<size_t>(p - start));
    }
};

struct TokMmapFile {
    void* ptr = MAP_FAILED;
    size_t len = 0;
    explicit TokMmapFile(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open tokenizer: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error("Invalid tokenizer file: " + path);
        }
        len = static_cast<size_t>(st.st_size);
        ptr = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) ptr = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);
    }
    ~TokMmapFile() {
        if (ptr && ptr != MAP_FAILED && len > 0) munmap(ptr, len);
    }
    std::string_view view() const { return std::string_view(static_cast<const char*>(ptr), len); }
};

} // namespace

static void append_cp_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

Tokenizer::~Tokenizer() {
    if (regex_handle_) {
        CFRelease(regex_handle_);
        regex_handle_ = nullptr;
    }
}

void Tokenizer::init_byte_level_tables() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    for (int i = 0; i < 512; ++i) cp_to_byte_[i] = -1;
    for (int i = 0; i < 256; ++i) byte_to_id_[i] = -1;

    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : (256u + n++);
        std::string u8;
        append_cp_utf8(u8, cp);
        byte_to_utf8_[b] = std::move(u8);
        if (cp < 512u) cp_to_byte_[cp] = static_cast<int16_t>(b);
    }
}

std::string_view Tokenizer::token_sv(int id) const {
    if (id < 0 || id >= static_cast<int>(id_to_span_.size())) return {};
    const TokenSpan s = id_to_span_[static_cast<size_t>(id)];
    if (s.off == UINT32_MAX || s.len == 0) return {};
    return std::string_view(vocab_arena_.data() + s.off, s.len);
}

int Tokenizer::find_token_id(std::string_view sv) const {
    if (tok_ht_ids_.empty()) return -1;
    size_t slot = static_cast<size_t>(hash_sv_fnv1a(sv)) & tok_ht_mask_;
    while (true) {
        int32_t id = tok_ht_ids_[slot];
        if (id < 0) return -1;
        if (token_sv(id) == sv) return id;
        slot = (slot + 1u) & tok_ht_mask_;
    }
}

int Tokenizer::find_merge_rank(uint64_t key) const {
    if (merge_keys_.empty()) return -1;
    size_t slot = static_cast<size_t>(hash_u64_mix(key)) & merge_ht_mask_;
    while (true) {
        uint64_t k = merge_keys_[slot];
        if (k == UINT64_MAX) return -1;
        if (k == key) return merge_vals_[slot];
        slot = (slot + 1u) & merge_ht_mask_;
    }
}

void Tokenizer::load(const std::string& model_dir, const std::string& arch) {
    if (regex_handle_) {
        CFRelease(regex_handle_);
        regex_handle_ = nullptr;
    }
    arch_ = arch;
    use_nfc_ = false;
    vocab_arena_.clear();
    id_to_span_.clear();
    tok_ht_ids_.clear();
    tok_ht_mask_ = 0;
    merge_keys_.clear();
    merge_vals_.clear();
    merge_ht_mask_ = 0;
    added_to_id_.clear();
    added_tokens_sorted_.clear();
    std::memset(added_first_byte_, 0, sizeof(added_first_byte_));
    special_ids_.clear();
    added_ids_.clear();
    init_byte_level_tables();

    std::string tok_path = model_dir + "/tokenizer.json";
    TokMmapFile mm(tok_path);
    std::string_view src = mm.view();

    // 1. Zero-DOM top-level scan: locate tiny metadata slices + huge vocab/merges slices in-place
    std::string_view norm_sv, pretok_sv, added_sv, vocab_sv, merges_sv;
    {
        StreamCursor cur{src.data(), src.data() + src.size()};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '{') {
            throw std::runtime_error("tokenizer.json: root must be a JSON object");
        }
        ++cur.p;
        std::string key;
        while (true) {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in root object");
            if (*cur.p == '}') { ++cur.p; break; }
            cur.parse_string_into(key);
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json: expected ':'");
            ++cur.p;
            cur.skip_ws();
            if (key == "normalizer") {
                norm_sv = cur.skip_value();
            } else if (key == "pre_tokenizer") {
                pretok_sv = cur.skip_value();
            } else if (key == "added_tokens") {
                added_sv = cur.skip_value();
            } else if (key == "model") {
                if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json: model must be an object");
                ++cur.p;
                std::string mkey;
                while (true) {
                    cur.skip_ws();
                    if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in model");
                    if (*cur.p == '}') { ++cur.p; break; }
                    cur.parse_string_into(mkey);
                    cur.skip_ws();
                    if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json: expected ':' in model");
                    ++cur.p;
                    cur.skip_ws();
                    if (mkey == "vocab") vocab_sv = cur.skip_value();
                    else if (mkey == "merges") merges_sv = cur.skip_value();
                    else (void)cur.skip_value();
                    cur.skip_ws();
                    if (cur.p < cur.end && *cur.p == ',') ++cur.p;
                }
            } else {
                (void)cur.skip_value();
            }
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') ++cur.p;
        }
    }

    // 2. Parse tiny metadata slices only (< 16 KiB total -> near-zero Malloc Small footprint!)
    if (!norm_sv.empty()) {
        Json nj = parse_json(norm_sv);
        if (nj.is_object() && nj["type"].as_string() == "NFC") {
            use_nfc_ = true;
        }
    }

    std::string pattern;
    if (!pretok_sv.empty()) {
        Json pt = parse_json(pretok_sv);
        if (pt.is_object()) {
            if (pt["type"].as_string() == "Sequence" && pt.contains("pretokenizers")) {
                for (const auto& sub : pt["pretokenizers"].as_array()) {
                    if (sub["type"].as_string() == "Split" && sub["pattern"].contains("Regex")) {
                        pattern = sub["pattern"]["Regex"].as_string();
                        break;
                    }
                }
            } else if (pt["type"].as_string() == "Split" && pt["pattern"].contains("Regex")) {
                pattern = pt["pattern"]["Regex"].as_string();
            }
        }
    }
    if (!pattern.empty()) {
        @autoreleasepool {
            NSString* ns_pat = [[NSString alloc] initWithBytes:pattern.data()
                                                        length:pattern.size()
                                                      encoding:NSUTF8StringEncoding];
            if (!ns_pat) {
                throw std::runtime_error("Tokenizer regex pattern is not valid UTF-8");
            }
            NSError* err = nil;
            NSRegularExpression* re = [NSRegularExpression regularExpressionWithPattern:ns_pat
                                                                                options:0
                                                                                  error:&err];
            if (!re) {
                throw std::runtime_error("Failed to compile tokenizer regex: " + pattern);
            }
            regex_handle_ = (void*)CFBridgingRetain(re);
        }
    }

    constexpr int64_t kMaxVocabId = 16 * 1024 * 1024;
    struct AddedRec {
        int id = -1;
        std::string content;
        bool is_sp = false;
    };
    std::vector<AddedRec> added_recs;
    int max_id = -1;
    size_t added_str_bytes = 0;
    if (!added_sv.empty()) {
        Json aj = parse_json(added_sv);
        if (aj.is_array()) {
            added_recs.reserve(aj.as_array().size());
            for (const auto& at : aj.as_array()) {
                if (!at.is_object() || !at.contains("id") || !at["id"].is_int()) {
                    throw std::runtime_error("tokenizer.json: added_tokens entry missing integer id");
                }
                const int64_t raw_id = at["id"].as_int();
                if (raw_id < 0 || raw_id > kMaxVocabId) {
                    throw std::runtime_error("tokenizer.json: added_tokens id out of range: " + std::to_string(raw_id));
                }
                int id = static_cast<int>(raw_id);
                if (id > max_id) max_id = id;
                std::string content = at.contains("content") ? at["content"].as_string() : "";
                added_str_bytes += content.size();
                bool is_sp = at.contains("special") && at["special"].as_bool(false);
                added_recs.push_back(AddedRec{id, std::move(content), is_sp});
            }
        }
    }

    // 3. Stream-parse model.vocab directly into flat vocab_arena_ + id_to_span_ (0 DOM nodes!)
    size_t vocab_count = 0;
    size_t vocab_str_bytes = 0;
    if (!vocab_sv.empty()) {
        StreamCursor cur{vocab_sv.data(), vocab_sv.data() + vocab_sv.size()};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json: vocab must be an object");
        ++cur.p;
        std::string tmp_tok;
        tmp_tok.reserve(128);
        while (true) {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in vocab");
            if (*cur.p == '}') break;
            cur.parse_string_into(tmp_tok);
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json: expected ':' in vocab");
            ++cur.p;
            const int64_t raw_id = cur.parse_int64();
            if (raw_id < 0 || raw_id > kMaxVocabId) {
                throw std::runtime_error("tokenizer.json: vocab id out of range: " + std::to_string(raw_id));
            }
            int id = static_cast<int>(raw_id);
            if (id > max_id) max_id = id;
            vocab_str_bytes += tmp_tok.size();
            ++vocab_count;
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') ++cur.p;
        }
    }

    vocab_arena_.reserve(vocab_str_bytes + added_str_bytes);
    id_to_span_.assign(static_cast<size_t>(max_id + 1), TokenSpan{});

    auto append_arena = [&](std::string_view sv) -> TokenSpan {
        if (vocab_arena_.size() + sv.size() > static_cast<size_t>(UINT32_MAX - 1u)) {
            throw std::runtime_error("tokenizer.json: vocab arena exceeds 4 GiB limit");
        }
        uint32_t off = static_cast<uint32_t>(vocab_arena_.size());
        vocab_arena_.insert(vocab_arena_.end(), sv.begin(), sv.end());
        return TokenSpan{off, static_cast<uint32_t>(sv.size())};
    };

    if (!vocab_sv.empty()) {
        StreamCursor cur{vocab_sv.data(), vocab_sv.data() + vocab_sv.size()};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json: vocab must be an object");
        ++cur.p; // '{'
        std::string tmp_tok;
        tmp_tok.reserve(128);
        while (cur.p < cur.end) {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in vocab");
            if (*cur.p == '}') break;
            cur.parse_string_into(tmp_tok);
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json: expected ':' in vocab");
            ++cur.p; // ':'
            const int64_t raw_id = cur.parse_int64();
            if (raw_id >= 0 && raw_id < static_cast<int64_t>(id_to_span_.size())) {
                id_to_span_[static_cast<size_t>(raw_id)] = append_arena(tmp_tok);
            }
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') ++cur.p;
        }
    }

    // 4. Integrate added_tokens
    for (const auto& rec : added_recs) {
        if (!rec.content.empty()) {
            if (added_to_id_.find(rec.content) == added_to_id_.end()) {
                added_tokens_sorted_.push_back(rec.content);
            }
            added_to_id_[rec.content] = rec.id;
            added_ids_.insert(rec.id);
            added_first_byte_[static_cast<unsigned char>(rec.content[0])] = true;
        }
        if (rec.is_sp) {
            special_ids_.insert(rec.id);
        }
        if (rec.id >= 0 && rec.id < static_cast<int>(id_to_span_.size())) {
            if (id_to_span_[static_cast<size_t>(rec.id)].off == UINT32_MAX ||
                token_sv(rec.id) != rec.content) {
                id_to_span_[static_cast<size_t>(rec.id)] = append_arena(rec.content);
            }
        }
    }
    std::sort(added_tokens_sorted_.begin(), added_tokens_sorted_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    // 5. Build flat open-addressed token_to_id table (load factor <= 0.5)
    size_t tcap = next_pow2((vocab_count + added_recs.size() + 1u) * 2u);
    tok_ht_ids_.assign(tcap, -1);
    tok_ht_mask_ = tcap - 1u;
    auto insert_tok = [&](std::string_view sv, int id) {
        size_t slot = static_cast<size_t>(hash_sv_fnv1a(sv)) & tok_ht_mask_;
        while (true) {
            int32_t cur_id = tok_ht_ids_[slot];
            if (cur_id < 0 || token_sv(cur_id) == sv) {
                tok_ht_ids_[slot] = id;
                return;
            }
            slot = (slot + 1u) & tok_ht_mask_;
        }
    };
    for (int id = 0; id < static_cast<int>(id_to_span_.size()); ++id) {
        if (id_to_span_[static_cast<size_t>(id)].off != UINT32_MAX) {
            insert_tok(token_sv(id), id);
        }
    }
    for (const auto& rec : added_recs) {
        if (!rec.content.empty() && rec.id >= 0 && rec.id < static_cast<int>(id_to_span_.size())) {
            insert_tok(rec.content, rec.id);
        }
    }

    // 6. Stream-parse model.merges directly into flat merge_keys_/merge_vals_ (0 DOM nodes!)
    if (!merges_sv.empty()) {
        size_t merge_count = 0;
        {
            StreamCursor cur{merges_sv.data(), merges_sv.data() + merges_sv.size()};
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != '[') throw std::runtime_error("tokenizer.json: merges must be an array");
            ++cur.p;
            while (true) {
                cur.skip_ws();
                if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in merges");
                if (*cur.p == ']') break;
                (void)cur.skip_value();
                ++merge_count;
                cur.skip_ws();
                if (cur.p < cur.end && *cur.p == ',') ++cur.p;
            }
        }

        size_t mcap = next_pow2(merge_count * 2u + 1u);
        merge_keys_.assign(mcap, UINT64_MAX);
        merge_vals_.assign(mcap, -1);
        merge_ht_mask_ = mcap - 1u;

        StreamCursor cur{merges_sv.data(), merges_sv.data() + merges_sv.size()};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '[') throw std::runtime_error("tokenizer.json: merges must be an array");
        ++cur.p; // '['
        std::string a_buf, b_buf, line_buf;
        a_buf.reserve(64);
        b_buf.reserve(64);
        line_buf.reserve(128);
        int rank = 0;
        while (cur.p < cur.end) {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in merges");
            if (*cur.p == ']') break;
            std::string_view a, b;
            bool ok_pair = false;
            if (*cur.p == '[') {
                ++cur.p;
                cur.skip_ws();
                cur.parse_string_into(a_buf);
                cur.skip_ws();
                if (cur.p >= cur.end || *cur.p != ',') throw std::runtime_error("tokenizer.json: expected ',' in merge pair");
                ++cur.p;
                cur.skip_ws();
                cur.parse_string_into(b_buf);
                cur.skip_ws();
                if (cur.p >= cur.end || *cur.p != ']') throw std::runtime_error("tokenizer.json: expected ']' in merge pair");
                ++cur.p;
                a = a_buf;
                b = b_buf;
                ok_pair = true;
            } else if (*cur.p == '"') {
                cur.parse_string_into(line_buf);
                size_t sp = line_buf.find(' ');
                if (sp != std::string::npos) {
                    a = std::string_view(line_buf.data(), sp);
                    b = std::string_view(line_buf.data() + sp + 1, line_buf.size() - sp - 1);
                    ok_pair = true;
                }
            } else {
                (void)cur.skip_value();
            }

            if (ok_pair) {
                int ia = find_token_id(a);
                int ib = find_token_id(b);
                if (ia >= 0 && ib >= 0) {
                    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia)) << 32) |
                                   static_cast<uint32_t>(ib);
                    size_t slot = static_cast<size_t>(hash_u64_mix(key)) & merge_ht_mask_;
                    while (true) {
                        uint64_t k = merge_keys_[slot];
                        if (k == UINT64_MAX) {
                            merge_keys_[slot] = key;
                            merge_vals_[slot] = rank;
                            break;
                        }
                        if (k == key) break; // keep earliest (lowest) rank like emplace()
                        slot = (slot + 1u) & merge_ht_mask_;
                    }
                }
            }
            ++rank;
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') ++cur.p;
        }
    }

    for (int b = 0; b < 256; ++b) {
        byte_to_id_[b] = find_token_id(byte_to_utf8_[b]);
    }
    malloc_zone_pressure_relief(nullptr, 0);
}

bool Tokenizer::is_special(int id) const {
    if (id < 0 || id >= static_cast<int>(id_to_span_.size())) return false;
    return special_ids_.find(id) != special_ids_.end();
}

struct Tokenizer::BpeScratch {
    static constexpr size_t kCacheSize = 4096;
    static constexpr size_t kCacheMask = kCacheSize - 1u;
    static constexpr size_t kMaxPieceBytes = 32;
    static constexpr size_t kMaxPieceIds = 8;

    struct PieceCacheSlot {
        uint64_t hash = 0;
        uint8_t byte_len = 0;
        uint8_t id_count = 0;
        int32_t ids[kMaxPieceIds];
        char bytes[kMaxPieceBytes];
    };

    std::vector<int> tok;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<uint64_t> heap;
    std::string merged;
    std::vector<int32_t> touched;
    std::vector<PieceCacheSlot> cache;
    size_t pieces_seen = 0;

    BpeScratch() {
        tok.reserve(128);
        prev.reserve(128);
        next.reserve(128);
        heap.reserve(128);
        merged.reserve(64);
        touched.reserve(32);
    }

    void ensure_cache() {
        if (cache.empty()) {
            cache.resize(kCacheSize);
        }
    }
};

void Tokenizer::bpe_encode_piece_into(std::string_view raw_bytes, std::vector<int>& out, BpeScratch& scratch) const {
    if (raw_bytes.empty()) return;
    if (raw_bytes.size() == 1) {
        int id = byte_to_id_[static_cast<unsigned char>(raw_bytes[0])];
        if (id >= 0) out.push_back(id);
        return;
    }

    ++scratch.pieces_seen;
    const bool use_cache = (raw_bytes.size() <= BpeScratch::kMaxPieceBytes) &&
                           (!scratch.cache.empty() || scratch.pieces_seen >= 16u);
    uint64_t piece_hash = 0;
    size_t cache_slot = 0;
    if (use_cache) {
        scratch.ensure_cache();
        piece_hash = hash_sv_fnv1a(raw_bytes);
        cache_slot = static_cast<size_t>(hash_u64_mix(piece_hash)) & BpeScratch::kCacheMask;
        const auto& slot = scratch.cache[cache_slot];
        if (slot.byte_len == raw_bytes.size() &&
            slot.hash == piece_hash &&
            std::memcmp(slot.bytes, raw_bytes.data(), raw_bytes.size()) == 0) {
            out.insert(out.end(), slot.ids, slot.ids + slot.id_count);
            return;
        }
    }

    // Convert raw bytes to initial ByteLevel token IDs via O(1) table
    auto& tok = scratch.tok;
    tok.clear();
    tok.reserve(raw_bytes.size());
    for (unsigned char b : raw_bytes) {
        int id = byte_to_id_[b];
        if (id >= 0) tok.push_back(id);
    }

    auto store_cache = [&](size_t out_start) {
        if (!use_cache) return;
        const size_t n_ids = out.size() - out_start;
        if (n_ids > BpeScratch::kMaxPieceIds) return;
        auto& slot = scratch.cache[cache_slot];
        slot.hash = piece_hash;
        slot.byte_len = static_cast<uint8_t>(raw_bytes.size());
        slot.id_count = static_cast<uint8_t>(n_ids);
        std::memcpy(slot.bytes, raw_bytes.data(), raw_bytes.size());
        for (size_t k = 0; k < n_ids; ++k) {
            slot.ids[k] = out[out_start + k];
        }
    };

    const size_t out_start = out.size();
    const size_t n = tok.size();
    if (n <= 1) {
        if (n == 1) out.push_back(tok[0]);
        store_cache(out_start);
        return;
    }

    // O(N log N) BPE merge using doubly-linked array + min-heap over (rank, left_pos),
    // preserving exact leftmost non-overlapping round semantics!
    auto& prev = scratch.prev;
    auto& next = scratch.next;
    prev.resize(n);
    next.resize(n);
    for (size_t i = 0; i < n; ++i) {
        prev[i] = static_cast<int32_t>(i) - 1;
        next[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
    }

    auto make_pair_key = [](int a, int b) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint32_t>(b);
    };
    auto make_heap_item = [](int rank, int32_t pos) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(rank)) << 32) |
               static_cast<uint32_t>(pos);
    };

    auto& heap = scratch.heap;
    heap.clear();
    heap.reserve(n);
    for (size_t i = 0; i + 1 < n; ++i) {
        int r = find_merge_rank(make_pair_key(tok[i], tok[i + 1]));
        if (r >= 0) {
            heap.push_back(make_heap_item(r, static_cast<int32_t>(i)));
        }
    }
    if (heap.empty()) {
        out.insert(out.end(), tok.begin(), tok.end());
        store_cache(out_start);
        return;
    }
    std::make_heap(heap.begin(), heap.end(), std::greater<uint64_t>{});

    auto heap_pop = [&]() -> uint64_t {
        std::pop_heap(heap.begin(), heap.end(), std::greater<uint64_t>{});
        uint64_t top = heap.back();
        heap.pop_back();
        return top;
    };
    auto heap_push = [&](uint64_t item) {
        heap.push_back(item);
        std::push_heap(heap.begin(), heap.end(), std::greater<uint64_t>{});
    };

    auto& merged = scratch.merged;
    auto& touched = scratch.touched;

    while (!heap.empty()) {
        uint64_t item = heap_pop();
        int best_rank = static_cast<int>(static_cast<uint32_t>(item >> 32));
        int32_t u0 = static_cast<int32_t>(static_cast<uint32_t>(item));
        int32_t v0 = next[u0];
        if (v0 < 0) continue;
        int left_id = tok[u0];
        int right_id = tok[v0];
        if (find_merge_rank(make_pair_key(left_id, right_id)) != best_rank) continue;

        std::string_view sv_l = token_sv(left_id);
        std::string_view sv_r = token_sv(right_id);
        merged.clear();
        merged.append(sv_l.data(), sv_l.size());
        merged.append(sv_r.data(), sv_r.size());
        int merged_id = find_token_id(merged);
        if (merged_id < 0) continue;

        touched.clear();
        auto merge_at = [&](int32_t u) {
            int32_t r = next[u];
            if (r < 0 || tok[u] != left_id || tok[r] != right_id) return;
            tok[u] = merged_id;
            int32_t rn = next[r];
            next[u] = rn;
            if (rn >= 0) prev[rn] = u;
            next[r] = -2; // mark consumed right node dead (handles X X X non-overlapping left-to-right!)
            touched.push_back(u);
        };
        merge_at(u0);

        // Drain all remaining equal-rank occurrences in left-to-right position order
        while (!heap.empty() && static_cast<int>(static_cast<uint32_t>(heap.front() >> 32)) == best_rank) {
            uint64_t eq = heap_pop();
            int32_t u = static_cast<int32_t>(static_cast<uint32_t>(eq));
            merge_at(u);
        }

        int32_t prev_touched = -1;
        for (int32_t u : touched) {
            if (next[u] == -2) continue;
            int32_t p = prev[u];
            if (p >= 0 && p != prev_touched) {
                int rp = find_merge_rank(make_pair_key(tok[p], tok[u]));
                if (rp >= 0) heap_push(make_heap_item(rp, p));
            }
            int32_t nx = next[u];
            if (nx >= 0) {
                int rn = find_merge_rank(make_pair_key(tok[u], tok[nx]));
                if (rn >= 0) heap_push(make_heap_item(rn, u));
            }
            prev_touched = u;
        }
    }

    for (int32_t cur = 0; cur >= 0; cur = next[cur]) {
        out.push_back(tok[cur]);
    }
    store_cache(out_start);
}

std::vector<int> Tokenizer::bpe_encode_piece(const std::string& raw_bytes) const {
    BpeScratch scratch;
    std::vector<int> out;
    out.reserve(raw_bytes.size());
    bpe_encode_piece_into(raw_bytes, out, scratch);
    return out;
}

static std::string nsstring_to_utf8(NSString* s) {
    if (!s || s.length == 0) return {};
    NSData* d = [s dataUsingEncoding:NSUTF8StringEncoding];
    if (!d || d.length == 0) return {};
    return std::string(static_cast<const char*>(d.bytes), d.length);
}

// Length of valid RFC 3629 UTF-8 sequence starting at ptr[0], or 0 if invalid.
static size_t valid_utf8_seq_len(const unsigned char* p, size_t avail) {
    if (avail == 0) return 0;
    unsigned char b0 = p[0];
    if (b0 < 0x80u) return 1;
    size_t need = 0;
    unsigned char b1_lo = 0x80u, b1_hi = 0xBFu;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        need = 2;
    } else if (b0 == 0xE0u) {
        need = 3; b1_lo = 0xA0u; b1_hi = 0xBFu;
    } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
        need = 3;
    } else if (b0 == 0xEDu) {
        need = 3; b1_lo = 0x80u; b1_hi = 0x9Fu;
    } else if (b0 == 0xF0u) {
        need = 4; b1_lo = 0x90u; b1_hi = 0xBFu;
    } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
        need = 4;
    } else if (b0 == 0xF4u) {
        need = 4; b1_lo = 0x80u; b1_hi = 0x8Fu;
    } else {
        return 0;
    }
    if (avail < need) return 0;
    for (size_t k = 1; k < need; ++k) {
        unsigned char bk = p[k];
        unsigned char lo = (k == 1) ? b1_lo : 0x80u;
        unsigned char hi = (k == 1) ? b1_hi : 0xBFu;
        if (bk < lo || bk > hi) return 0;
    }
    return need;
}

void Tokenizer::encode_ordinary_with_scratch(std::string_view text, std::vector<int>& out, BpeScratch& scratch) const {
    if (text.empty()) return;

    bool all_ascii = true;
    for (unsigned char c : text) {
        if (c >= 0x80u) {
            all_ascii = false;
            break;
        }
    }

    if (all_ascii && !regex_handle_) {
        bpe_encode_piece_into(text, out, scratch);
        return;
    }

    std::vector<int>* out_p = &out;
    BpeScratch* scratch_p = &scratch;
    const Tokenizer* self = this;

    auto encode_ns_general = [&](NSString* ns) {
        if (use_nfc_) {
            ns = [ns precomposedStringWithCanonicalMapping];
        }
        if (!regex_handle_) {
            std::string norm = nsstring_to_utf8(ns);
            if (!norm.empty()) {
                bpe_encode_piece_into(norm, out, scratch);
            }
            return;
        }

        NSRegularExpression* re = (__bridge NSRegularExpression*)regex_handle_;
        auto encode_range = [ns, out_p, scratch_p, self](NSRange r) {
            if (r.length == 0) return;
            if (r.length <= 64) {
                char stack_u8[256];
                NSUInteger used = 0;
                NSRange rem = NSMakeRange(0, 0);
                if ([ns getBytes:stack_u8
                       maxLength:sizeof(stack_u8)
                      usedLength:&used
                        encoding:NSUTF8StringEncoding
                         options:0
                           range:r
                  remainingRange:&rem] &&
                    rem.length == 0) {
                    if (used > 0) {
                        self->bpe_encode_piece_into(std::string_view(stack_u8, used), *out_p, *scratch_p);
                    }
                    return;
                }
            }
            std::string u8 = nsstring_to_utf8([ns substringWithRange:r]);
            if (!u8.empty()) {
                self->bpe_encode_piece_into(u8, *out_p, *scratch_p);
            }
        };

        __block NSUInteger cursor = 0;
        [re enumerateMatchesInString:ns
                             options:0
                               range:NSMakeRange(0, ns.length)
                          usingBlock:^(NSTextCheckingResult* m, NSMatchingFlags flags, BOOL* stop) {
            (void)flags;
            (void)stop;
            if (!m) return;
            const NSRange mr = m.range;
            if (mr.location > cursor) {
                encode_range(NSMakeRange(cursor, mr.location - cursor));
            }
            if (mr.length > 0) {
                encode_range(mr);
            }
            cursor = mr.location + mr.length;
        }];
        if (cursor < ns.length) {
            encode_range(NSMakeRange(cursor, ns.length - cursor));
        }
    };

    @autoreleasepool {
        if (all_ascii) {
            // Pure ASCII is already NFC and maps 1:1 between UTF-8 byte offsets and UTF-16 code units.
            // Slice `text` directly with zero NSString/NSData/std::string allocations per regex match!
            NSString* ns = [[NSString alloc] initWithBytesNoCopy:const_cast<char*>(text.data())
                                                          length:text.size()
                                                        encoding:NSASCIIStringEncoding
                                                    freeWhenDone:NO];
            if (ns && ns.length == text.size()) {
                NSRegularExpression* re = (__bridge NSRegularExpression*)regex_handle_;
                const char* base = text.data();
                __block NSUInteger cursor = 0;
                [re enumerateMatchesInString:ns
                                     options:0
                                       range:NSMakeRange(0, ns.length)
                                  usingBlock:^(NSTextCheckingResult* m, NSMatchingFlags flags, BOOL* stop) {
                    (void)flags;
                    (void)stop;
                    if (!m) return;
                    const NSRange mr = m.range;
                    if (mr.location > cursor) {
                        self->bpe_encode_piece_into(std::string_view(base + cursor, mr.location - cursor), *out_p, *scratch_p);
                    }
                    if (mr.length > 0) {
                        self->bpe_encode_piece_into(std::string_view(base + mr.location, mr.length), *out_p, *scratch_p);
                    }
                    cursor = mr.location + mr.length;
                }];
                if (cursor < ns.length) {
                    bpe_encode_piece_into(std::string_view(base + cursor, ns.length - cursor), out, scratch);
                }
                return;
            }
        }

        NSString* ns = [[NSString alloc] initWithBytes:text.data()
                                                length:text.size()
                                              encoding:NSUTF8StringEncoding];
        if (ns) {
            encode_ns_general(ns);
            return;
        }

        // Input contains invalid UTF-8 bytes: split into maximal valid UTF-8 runs (with full NFC+regex)
        // and invalid raw byte runs (direct ByteLevel BPE) so surrounding valid text is never corrupted.
        const unsigned char* raw = reinterpret_cast<const unsigned char*>(text.data());
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t run_start = i;
            while (i < n) {
                size_t sl = valid_utf8_seq_len(raw + i, n - i);
                if (sl == 0) break;
                i += sl;
            }
            if (i > run_start) {
                NSString* sub_ns = [[NSString alloc] initWithBytes:text.data() + run_start
                                                            length:i - run_start
                                                          encoding:NSUTF8StringEncoding];
                if (sub_ns) {
                    encode_ns_general(sub_ns);
                } else {
                    constexpr size_t kMaxRawPieceBytes = 4096;
                    for (size_t off = run_start; off < i; off += kMaxRawPieceBytes) {
                        size_t chunk_len = std::min(kMaxRawPieceBytes, i - off);
                        bpe_encode_piece_into(text.substr(off, chunk_len), out, scratch);
                    }
                }
            }
            size_t bad_start = i;
            while (i < n && valid_utf8_seq_len(raw + i, n - i) == 0) {
                ++i;
            }
            if (i > bad_start) {
                constexpr size_t kMaxRawPieceBytes = 4096;
                for (size_t off = bad_start; off < i; off += kMaxRawPieceBytes) {
                    size_t chunk_len = std::min(kMaxRawPieceBytes, i - off);
                    bpe_encode_piece_into(text.substr(off, chunk_len), out, scratch);
                }
            }
        }
    }
}

void Tokenizer::encode_ordinary(const std::string& text, std::vector<int>& out) const {
    if (text.empty()) return;
    BpeScratch scratch;
    encode_ordinary_with_scratch(text, out, scratch);
}

std::vector<int> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int> out;
    out.reserve(text.size() / 4u + 8u);
    BpeScratch scratch;
    if (!parse_special || added_tokens_sorted_.empty()) {
        encode_ordinary_with_scratch(text, out, scratch);
        return out;
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        if (added_first_byte_[static_cast<unsigned char>(text[pos])]) {
            for (const auto& sp : added_tokens_sorted_) {
                if (pos + sp.size() <= text.size() &&
                    text.compare(pos, sp.size(), sp) == 0) {
                    if (pos > plain_start) {
                        encode_ordinary_with_scratch(
                            std::string_view(text.data() + plain_start, pos - plain_start), out, scratch);
                    }
                    out.push_back(added_to_id_.at(sp));
                    pos += sp.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++pos;
    }
    if (plain_start < text.size()) {
        encode_ordinary_with_scratch(
            std::string_view(text.data() + plain_start, text.size() - plain_start), out, scratch);
    }
    return out;
}

std::string Tokenizer::decode_token(int id, bool skip_special) const {
    if (id < 0 || id >= static_cast<int>(id_to_span_.size())) return "";
    std::string_view tok = token_sv(id);
    if (special_ids_.find(id) != special_ids_.end()) {
        return skip_special ? "" : std::string(tok);
    }
    if (added_ids_.find(id) != added_ids_.end()) {
        // Non-special added token (e.g. <think>, <tool_call>, <|fim_prefix|>): keep verbatim even when skip_special=true
        return std::string(tok);
    }

    // Reverse ByteLevel UTF-8 chars back to raw bytes via O(1) cp_to_byte_ LUT
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    const size_t n = tok.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(tok[i]);
        size_t len = 1;
        uint32_t cp = c;
        bool valid = (c < 0x80u);
        if ((c & 0xE0u) == 0xC0u && i + 2 <= n) {
            unsigned char b1 = static_cast<unsigned char>(tok[i + 1]);
            len = 2;
            if ((b1 & 0xC0u) == 0x80u) {
                cp = ((static_cast<uint32_t>(c & 0x1Fu) << 6) | (b1 & 0x3Fu));
                valid = (cp >= 0x80u);
            }
        } else if ((c & 0xF0u) == 0xE0u && i + 3 <= n) {
            len = 3;
            valid = false; // GPT-2 ByteLevel never maps >= U+0800
        } else if ((c & 0xF8u) == 0xF0u && i + 4 <= n) {
            len = 4;
            valid = false;
        }
        if (valid && cp < 512u && cp_to_byte_[cp] >= 0) {
            out.push_back(static_cast<char>(cp_to_byte_[cp]));
        } else {
            out.append(tok.data() + i, len);
        }
        i += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string out;
    for (int id : ids) out += decode_token(id, skip_special);
    return out;
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static std::string trim_leading_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    return s.substr(a);
}

static std::string trim_trailing_ws(const std::string& s) {
    size_t b = s.size();
    while (b > 0 && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(0, b);
}

static std::vector<ContentPart> trimmed_message_parts(const ChatMessage& m) {
    if (m.parts.empty()) {
        std::string t = trim_ws(m.content);
        if (t.empty()) return {};
        return {ContentPart{false, std::move(t), 0}};
    }
    std::vector<ContentPart> out = m.parts;
    // Trim leading whitespace up to the first image or non-empty text part
    for (auto& p : out) {
        if (p.is_image) break;
        p.text = trim_leading_ws(p.text);
        if (!p.text.empty()) break;
    }
    // Trim trailing whitespace back to the last image or non-empty text part
    for (auto it = out.rbegin(); it != out.rend(); ++it) {
        if (it->is_image) break;
        it->text = trim_trailing_ws(it->text);
        if (!it->text.empty()) break;
    }
    std::vector<ContentPart> filtered;
    filtered.reserve(out.size());
    for (auto& p : out) {
        if (p.is_image || !p.text.empty()) filtered.push_back(std::move(p));
    }
    return filtered;
}

static std::string flatten_message_parts_str(const ChatMessage& m) {
    if (m.parts.empty()) return trim_ws(m.content);
    auto parts = trimmed_message_parts(m);
    std::string s;
    for (const auto& p : parts) {
        if (p.is_image) {
            s += "<|vision_start|>";
            for (int k = 0; k < p.image_tokens; ++k) s += "<|image_pad|>";
            s += "<|vision_end|>";
        } else {
            s += p.text;
        }
    }
    return s;
}

std::string Tokenizer::apply_chat_template(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    const std::string& reasoning_effort,
    const std::vector<std::string>& tools_json,
    bool system_before_tools
) const {
    std::string out;
    if (arch_ == "inkling2") {
        // Inkling 2 Mini native chat template (matches chat_template.jinja)
        static const std::unordered_map<std::string, std::string> eff_map = {
            {"none", "0"}, {"off", "0"}, {"minimal", "0.1"}, {"low", "0.2"},
            {"medium", "0.7"}, {"high", "0.9"}, {"xhigh", "0.99"}, {"max", "0.99"}
        };
        std::string eff_val = "0";
        auto eit = eff_map.find(reasoning_effort);
        if (eit != eff_map.end()) eff_val = eit->second;
        else if (!reasoning_effort.empty()) eff_val = reasoning_effort;

        // 1. Optional tool declarations
        if (!tools_json.empty()) {
            Json::Array specs;
            for (const auto& tj : tools_json) {
                try {
                    Json t = parse_json(tj);
                    const Json& fn = t.contains("function") ? t["function"] : t;
                    Json::Object spec;
                    spec["description"] = fn.contains("description") && fn["description"].is_string()
                        ? fn["description"].as_string() : "";
                    spec["name"] = fn.contains("name") ? fn["name"].as_string() : "";
                    spec["parameters"] = fn.contains("parameters") ? fn["parameters"] : Json(Json::Object{});
                    spec["type"] = t.contains("type") && t["type"].is_string() ? t["type"].as_string() : "function";
                    specs.push_back(Json(std::move(spec)));
                } catch (...) {}
            }
            out += "<|message_system|>tool_declare<|content_xml|>" + Json(std::move(specs)).dump() + "<|end_message|>";
        }

        auto emit_effort = [&]() {
            out += "<|message_system|><|content_text|>Thinking effort level: " + eff_val + "<|end_message|>";
        };

        bool effort_emitted = false;
        for (size_t idx = 0; idx < messages.size(); ++idx) {
            const auto& m = messages[idx];
            if (!effort_emitted && m.role != "system") {
                emit_effort();
                effort_emitted = true;
            }
            std::string role_tok = "<|message_user|>";
            if (m.role == "system") role_tok = "<|message_system|>";
            else if (m.role == "assistant") role_tok = "<|message_model|>";
            else if (m.role == "tool") role_tok = "<|message_tool|>";

            std::string hdr = role_tok;
            if (m.role == "tool") {
                if (!m.name.empty()) {
                    hdr += m.name;
                } else if (!m.tool_call_id.empty()) {
                    bool found_tc = false;
                    for (const auto& prev : messages) {
                        if (prev.role == "assistant") {
                            for (const auto& tc : prev.tool_calls) {
                                if (tc.id == m.tool_call_id && !tc.name.empty()) {
                                    hdr += tc.name;
                                    found_tc = true;
                                    break;
                                }
                            }
                            if (found_tc) break;
                        }
                    }
                }
            } else if (m.role == "assistant" && !m.name.empty()) {
                hdr += m.name;
            }

            if (m.role == "assistant" && !m.reasoning_content.empty()) {
                out += hdr + "<|content_thinking|>" + m.reasoning_content + "<|end_message|>";
            }
            std::string content_str = m.parts.empty() ? m.content : flatten_message_parts_str(m);
            if (!content_str.empty() || !(m.role == "assistant" && (!m.tool_calls.empty() || !m.reasoning_content.empty()))) {
                out += hdr + "<|content_text|>" + content_str + "<|end_message|>";
            }
            if (m.role == "assistant" && !m.tool_calls.empty()) {
                for (const auto& tc : m.tool_calls) {
                    std::string args_str = "{}";
                    if (!tc.arguments_json.empty()) {
                        try {
                            args_str = parse_json(tc.arguments_json).dump(/*sort_keys=*/true);
                        } catch (...) {
                            args_str = "{}";
                        }
                    }
                    // Inkling2 chat_template.jinja mandates {"name":...,"args":...} key order (inner args sorted)
                    std::string invoke_json = "{\"name\":" + Json::escape_string(tc.name) +
                                              ",\"args\":" + args_str + "}";
                    out += "<|message_model|>" + tc.name + "<|content_invoke_tool_json|>" +
                           invoke_json + "<|end_message|>";
                }
            }
            if (m.role == "assistant") {
                out += "<|content_model_end_sampling|>";
            }
        }
        if (!effort_emitted) emit_effort();

        if (add_generation_prompt) {
            out += "<|message_model|>";
            if (eff_val == "0") {
                out += "<|content_text|>";
            } else {
                out += "<|content_thinking|>";
            }
        }
        return out;
    }

    // Qwen 3.5 / 3.8 ChatML template (exact match to chat_template.jinja including XML tool calls + reasoning!)
    bool enable_thinking = !(reasoning_effort == "none" || reasoning_effort == "off");
    std::string reasoning_instr;
    if (enable_thinking) {
        if (reasoning_effort == "xhigh" || reasoning_effort == "high" || reasoning_effort == "max" || reasoning_effort.empty()) {
            reasoning_instr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
        } else if (reasoning_effort == "low" || reasoning_effort == "minimal") {
            reasoning_instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
        }
        // "medium": thinking enabled with no extra instruction
    }

    // Merge consecutive leading system/developer messages (e.g. [system, developer, user]) into the opening system block;
    // preserve any mid-conversation system/developer messages in place instead of dropping them!
    size_t lead_sys_end = 0;
    std::string sys_lead;
    while (lead_sys_end < messages.size() && messages[lead_sys_end].role == "system") {
        std::string sc = flatten_message_parts_str(messages[lead_sys_end]);
        if (!sc.empty()) {
            if (!sys_lead.empty()) sys_lead += "\n\n";
            sys_lead += sc;
        }
        ++lead_sys_end;
    }
    bool has_sys0 = (lead_sys_end > 0);

    if (!tools_json.empty()) {
        out += "<|im_start|>system\n";
        if (!reasoning_instr.empty()) out += reasoning_instr + "\n\n";
        if (system_before_tools && !sys_lead.empty()) {
            out += sys_lead + "\n\n";
        }
        out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& tj : tools_json) {
            out += "\n" + tj;
        }
        out += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
               "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
               "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
               "</IMPORTANT>";
        if (!system_before_tools && !sys_lead.empty()) out += "\n\n" + sys_lead;
        out += "<|im_end|>\n";
    } else if (has_sys0) {
        if (!sys_lead.empty()) {
            out += "<|im_start|>system\n";
            if (!reasoning_instr.empty()) out += reasoning_instr + "\n\n";
            out += sys_lead + "<|im_end|>\n";
        } else if (!reasoning_instr.empty()) {
            out += "<|im_start|>system\n" + reasoning_instr + "<|im_end|>\n";
        }
    } else if (!reasoning_instr.empty()) {
        out += "<|im_start|>system\n" + reasoning_instr + "<|im_end|>\n";
    }

    for (size_t i = lead_sys_end; i < messages.size(); ++i) {
        const auto& m = messages[i];
        std::string content = flatten_message_parts_str(m);
        if (m.role == "system") {
            if (!content.empty()) {
                out += "<|im_start|>system\n" + content + "<|im_end|>\n";
            }
        } else if (m.role == "user") {
            out += "<|im_start|>user\n" + content + "<|im_end|>\n";
        } else if (m.role == "assistant") {
            std::string rc = trim_ws(m.reasoning_content);
            out += "<|im_start|>assistant\n";
            out += "<think>\n" + rc + "\n</think>\n\n" + content;
            if (!m.tool_calls.empty()) {
                for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                    const auto& tc = m.tool_calls[j];
                    if (j == 0) {
                        out += content.empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=";
                    } else {
                        out += "\n<tool_call>\n<function=";
                    }
                    out += tc.name + ">\n";
                    if (!tc.arguments_json.empty()) {
                        try {
                            Json args = parse_json(tc.arguments_json);
                            if (args.is_object()) {
                                for (const auto& [k, v] : args.as_object()) {
                                    out += "<parameter=" + k + ">\n";
                                    out += v.is_string() ? v.as_string() : v.dump();
                                    out += "\n</parameter>\n";
                                }
                            }
                        } catch (...) {}
                    }
                    out += "</function>\n</tool_call>";
                }
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            bool prev_is_tool = (i > lead_sys_end && messages[i - 1].role == "tool");
            bool next_is_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
            if (!prev_is_tool) out += "<|im_start|>user";
            out += "\n<tool_response>\n" + content + "\n</tool_response>";
            if (!next_is_tool) out += "<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) {
            out += "<think>\n\n</think>\n\n";
        } else {
            out += "<think>\n";
        }
    }
    return out;
}

std::vector<int> Tokenizer::encode_chat_template(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    const std::string& reasoning_effort,
    const std::vector<std::string>& tools_json,
    size_t* out_system_prefix_len,
    bool system_before_tools,
    std::vector<size_t>* out_cache_breakpoints,
    const std::vector<size_t>& tool_breakpoint_indices
) const {
    std::vector<PrefixCacheEntry> no_cache;
    uint64_t no_tick = 0;
    return encode_chat_template_cached(
        messages, add_generation_prompt, reasoning_effort, tools_json,
        out_system_prefix_len, system_before_tools, out_cache_breakpoints,
        tool_breakpoint_indices, no_cache, no_tick, /*max_entries=*/0);
}

std::vector<int> Tokenizer::encode_chat_template_cached(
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
    size_t max_entries
) const {
    if (out_system_prefix_len) *out_system_prefix_len = 0;
    if (out_cache_breakpoints) out_cache_breakpoints->clear();

    constexpr size_t kMaxCachedTokens = 262144u;
    const bool track_bps = (out_cache_breakpoints != nullptr);
    const bool use_cache = (max_entries > 0 || !cache_entries.empty());
    const bool is_inkling = (arch_ == "inkling2");

    size_t lead_sys_end = 0;
    while (lead_sys_end < messages.size() && messages[lead_sys_end].role == "system") {
        ++lead_sys_end;
    }
    const size_t n_body = messages.size() - lead_sys_end;

    auto resolve_inkling_role_suffix = [&](size_t idx) -> std::string {
        const auto& m = messages[idx];
        if (m.role == "tool") {
            if (!m.name.empty()) return m.name;
            if (!m.tool_call_id.empty()) {
                for (const auto& prev : messages) {
                    if (prev.role == "assistant") {
                        for (const auto& tc : prev.tool_calls) {
                            if (tc.id == m.tool_call_id && !tc.name.empty()) {
                                return tc.name;
                            }
                        }
                    }
                }
            }
            return {};
        }
        if (m.role == "assistant" && !m.name.empty()) return m.name;
        return {};
    };

    struct Hash128 {
        uint64_t h1 = 0xcbf29ce484222325ull;
        uint64_t h2 = 0x84222325cbf29ce4ull;
        size_t bytes = 0;

        void mix_u64(uint64_t v) {
            h1 = hash_u64_mix(h1 ^ (v + 0x9e3779b97f4a7c15ull));
            h2 = hash_u64_mix(h2 ^ ((v * 0xbf58476d1ce4e5b9ull) + 0x517cc1b727220a95ull));
        }

        void mix_bytes(std::string_view sv) {
            mix_u64(static_cast<uint64_t>(sv.size()));
            bytes += sv.size();
            const unsigned char* p = reinterpret_cast<const unsigned char*>(sv.data());
            const size_t n = sv.size();
            size_t i = 0;
            while (i + 8 <= n) {
                uint64_t w = 0;
                std::memcpy(&w, p + i, 8);
                h1 ^= w;
                h1 *= 0x100000001b3ull;
                h1 ^= h1 >> 29;
                h2 ^= w + 0x9e3779b97f4a7c15ull;
                h2 *= 0x94d049bb133111ebull;
                h2 ^= h2 >> 31;
                i += 8;
            }
            if (i < n) {
                uint64_t tail = 0;
                std::memcpy(&tail, p + i, n - i);
                mix_u64(tail ^ (static_cast<uint64_t>(n - i) << 56));
            }
        }
    };

    auto hash_chat_message = [](Hash128& h, const ChatMessage& m) {
        h.mix_bytes(m.role);
        h.mix_bytes(m.content);
        h.mix_bytes(m.reasoning_content);
        h.mix_bytes(m.name);
        h.mix_bytes(m.tool_call_id);
        h.mix_u64(m.cache_breakpoint ? 1ull : 0ull);
        h.mix_u64(static_cast<uint64_t>(m.tool_calls.size()));
        for (const auto& tc : m.tool_calls) {
            h.mix_bytes(tc.id);
            h.mix_bytes(tc.name);
            h.mix_bytes(tc.arguments_json);
        }
        h.mix_u64(static_cast<uint64_t>(m.parts.size()));
        for (const auto& p : m.parts) {
            uint64_t flags = (p.is_image ? 1ull : 0ull) |
                             (p.cache_breakpoint ? 2ull : 0ull) |
                             (static_cast<uint64_t>(static_cast<uint32_t>(p.image_tokens)) << 32);
            h.mix_u64(flags);
            h.mix_bytes(p.text);
        }
    };

    Hash128 hdr_hash;
    std::vector<uint64_t> msg_h1, msg_h2;
    std::vector<size_t> msg_bytes;
    int best_idx = -1;
    size_t best_matched = 0;

    if (use_cache) {
        hdr_hash.mix_bytes(arch_);
        hdr_hash.mix_bytes(reasoning_effort);
        hdr_hash.mix_u64((system_before_tools ? 1ull : 0ull) | (track_bps ? 2ull : 0ull));
        hdr_hash.mix_u64(static_cast<uint64_t>(tools_json.size()));
        for (const auto& tj : tools_json) hdr_hash.mix_bytes(tj);
        hdr_hash.mix_u64(static_cast<uint64_t>(tool_breakpoint_indices.size()));
        for (size_t bi : tool_breakpoint_indices) hdr_hash.mix_u64(static_cast<uint64_t>(bi));
        hdr_hash.mix_u64(static_cast<uint64_t>(lead_sys_end));
        for (size_t i = 0; i < lead_sys_end; ++i) {
            hash_chat_message(hdr_hash, messages[i]);
        }

        msg_h1.resize(n_body);
        msg_h2.resize(n_body);
        msg_bytes.resize(n_body);
        Hash128 cum = hdr_hash;
        for (size_t k = 0; k < n_body; ++k) {
            const size_t i = lead_sys_end + k;
            hash_chat_message(cum, messages[i]);
            if (is_inkling) {
                cum.mix_bytes(resolve_inkling_role_suffix(i));
            } else {
                const bool prev_is_tool = (i > lead_sys_end && messages[i - 1].role == "tool");
                const bool next_is_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
                cum.mix_u64((prev_is_tool ? 1ull : 0ull) | (next_is_tool ? 2ull : 0ull));
            }
            msg_h1[k] = cum.h1;
            msg_h2[k] = cum.h2;
            msg_bytes[k] = cum.bytes;
        }

        size_t best_tok_end = 0;
        uint64_t best_tick = 0;
        for (size_t ei = 0; ei < cache_entries.size(); ++ei) {
            const auto& e = cache_entries[ei];
            if (e.header_h1 != hdr_hash.h1 || e.header_h2 != hdr_hash.h2 || e.header_bytes != hdr_hash.bytes) {
                continue;
            }
            size_t m = 0;
            const size_t lim = std::min(n_body, e.boundaries.size());
            while (m < lim &&
                   e.boundaries[m].cum_h1 == msg_h1[m] &&
                   e.boundaries[m].cum_h2 == msg_h2[m] &&
                   e.boundaries[m].cum_bytes == msg_bytes[m]) {
                ++m;
            }
            const size_t tok_end = (m > 0) ? e.boundaries[m - 1].tok_end : e.header_tok_len;
            if (best_idx < 0 ||
                tok_end > best_tok_end ||
                (tok_end == best_tok_end && m > best_matched) ||
                (tok_end == best_tok_end && m == best_matched && e.lru_tick > best_tick)) {
                best_idx = static_cast<int>(ei);
                best_matched = m;
                best_tok_end = tok_end;
                best_tick = e.lru_tick;
            }
        }
    }

    std::vector<int> out;
    std::vector<size_t> bps;
    std::vector<PrefixCacheEntry::MsgBoundary> boundaries;
    std::vector<size_t> header_bps;
    size_t header_tok_len = 0;
    size_t sys_prefix_len = 0;
    size_t start_body = 0;

    if (best_idx >= 0) {
        const auto& hit = cache_entries[static_cast<size_t>(best_idx)];
        sys_prefix_len = hit.sys_prefix_len;
        header_tok_len = hit.header_tok_len;
        if (max_entries > 0 && track_bps) header_bps = hit.header_bps;
        if (best_matched > 0) {
            const auto& b = hit.boundaries[best_matched - 1];
            out.reserve(b.tok_end + 64u);
            out.assign(hit.tokens.begin(), hit.tokens.begin() + static_cast<std::ptrdiff_t>(b.tok_end));
            if (track_bps) {
                bps.assign(hit.breakpoints.begin(), hit.breakpoints.begin() + static_cast<std::ptrdiff_t>(b.bp_end));
            }
            if (max_entries > 0) {
                boundaries.reserve(n_body);
                boundaries.assign(hit.boundaries.begin(), hit.boundaries.begin() + static_cast<std::ptrdiff_t>(best_matched));
            }
        } else {
            out.reserve(hit.header_tok_len + 64u);
            out.assign(hit.tokens.begin(), hit.tokens.begin() + static_cast<std::ptrdiff_t>(hit.header_tok_len));
            if (track_bps) bps = hit.header_bps;
            if (max_entries > 0) boundaries.reserve(n_body);
        }
        start_body = best_matched;
    } else if (max_entries > 0) {
        boundaries.reserve(n_body);
    }

    // Shared tokenization helpers (BpeScratch reused across header + all uncached body messages + gen prompt)
    BpeScratch scratch;
    std::string ord_buf;

    auto flush_ord = [&]() {
        if (!ord_buf.empty()) {
            encode_ordinary_with_scratch(ord_buf, out, scratch);
            ord_buf.clear();
        }
    };
    auto record_bp = [&]() {
        if (!track_bps) return;
        flush_ord();
        if (!out.empty() && (bps.empty() || bps.back() != out.size())) {
            bps.push_back(out.size());
        }
    };
    auto msg_has_bp = [](const ChatMessage& m) -> bool {
        if (m.cache_breakpoint) return true;
        for (const auto& p : m.parts) {
            if (p.cache_breakpoint) return true;
        }
        return false;
    };
    auto push_ord = [&](std::string_view sv) {
        if (!sv.empty()) ord_buf.append(sv.data(), sv.size());
    };
    auto push_added = [&](const std::string& tag) {
        flush_ord();
        auto it = added_to_id_.find(tag);
        if (it != added_to_id_.end()) {
            out.push_back(it->second);
        } else {
            auto ids = encode(tag, true);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    };
    auto push_image = [&](int n_tokens) {
        flush_ord();
        push_added("<|vision_start|>");
        auto pit = added_to_id_.find("<|image_pad|>");
        if (pit != added_to_id_.end()) {
            out.insert(out.end(), static_cast<size_t>(std::max(0, n_tokens)), pit->second);
        } else {
            for (int k = 0; k < n_tokens; ++k) push_added("<|image_pad|>");
        }
        push_added("<|vision_end|>");
    };
    auto push_parts = [&](const std::vector<ContentPart>& parts) {
        for (const auto& p : parts) {
            if (p.is_image) push_image(p.image_tokens);
            else push_ord(p.text);
        }
    };

    if (is_inkling) {
        static const std::unordered_map<std::string, std::string> eff_map = {
            {"none", "0"}, {"off", "0"}, {"minimal", "0.1"}, {"low", "0.2"},
            {"medium", "0.7"}, {"high", "0.9"}, {"xhigh", "0.99"}, {"max", "0.99"}
        };
        std::string eff_val = "0";
        auto eit = eff_map.find(reasoning_effort);
        if (eit != eff_map.end()) eff_val = eit->second;
        else if (!reasoning_effort.empty()) eff_val = reasoning_effort;

        auto emit_inkling_msg = [&](size_t idx, bool is_leading_sys, bool& sys_has_img) {
            const auto& m = messages[idx];
            const char* role_tok = "<|message_user|>";
            if (m.role == "system") role_tok = "<|message_system|>";
            else if (m.role == "assistant") role_tok = "<|message_model|>";
            else if (m.role == "tool") role_tok = "<|message_tool|>";

            std::string role_suffix = resolve_inkling_role_suffix(idx);

            if (m.role == "assistant" && !m.reasoning_content.empty()) {
                push_added(role_tok);
                push_ord(role_suffix);
                push_added("<|content_thinking|>");
                push_ord(m.reasoning_content);
                push_added("<|end_message|>");
            }

            bool has_content = !m.parts.empty() || !m.content.empty();
            if (has_content || !(m.role == "assistant" && (!m.tool_calls.empty() || !m.reasoning_content.empty()))) {
                push_added(role_tok);
                push_ord(role_suffix);
                push_added("<|content_text|>");
                if (!m.parts.empty()) {
                    for (const auto& p : m.parts) {
                        if (p.is_image) {
                            if (is_leading_sys) sys_has_img = true;
                            push_image(p.image_tokens);
                        } else {
                            push_ord(p.text);
                        }
                    }
                } else {
                    push_ord(m.content);
                }
                push_added("<|end_message|>");
            }

            if (m.role == "assistant" && !m.tool_calls.empty()) {
                for (const auto& tc : m.tool_calls) {
                    std::string args_str = "{}";
                    if (!tc.arguments_json.empty()) {
                        try {
                            args_str = parse_json(tc.arguments_json).dump(/*sort_keys=*/true);
                        } catch (...) {
                            args_str = "{}";
                        }
                    }
                    // Inkling2 chat_template.jinja mandates {"name":...,"args":...} key order (inner args sorted)
                    std::string invoke_json = "{\"name\":" + Json::escape_string(tc.name) +
                                              ",\"args\":" + args_str + "}";
                    push_added("<|message_model|>");
                    push_ord(tc.name);
                    push_added("<|content_invoke_tool_json|>");
                    push_ord(invoke_json);
                    push_added("<|end_message|>");
                }
            }
            if (m.role == "assistant") {
                push_added("<|content_model_end_sampling|>");
            }
            if (msg_has_bp(m)) record_bp();
        };

        if (best_idx < 0) {
            bool has_leading_sys = (!tools_json.empty() || lead_sys_end > 0);
            bool sys_has_img = false;

            if (!tools_json.empty()) {
                Json::Array specs;
                for (const auto& tj : tools_json) {
                    try {
                        Json t = parse_json(tj);
                        const Json& fn = t.contains("function") ? t["function"] : t;
                        Json::Object spec;
                        spec["description"] = fn.contains("description") && fn["description"].is_string()
                            ? fn["description"].as_string() : "";
                        spec["name"] = fn.contains("name") ? fn["name"].as_string() : "";
                        spec["parameters"] = fn.contains("parameters") ? fn["parameters"] : Json(Json::Object{});
                        spec["type"] = t.contains("type") && t["type"].is_string() ? t["type"].as_string() : "function";
                        specs.push_back(Json(std::move(spec)));
                    } catch (...) {}
                }
                push_added("<|message_system|>");
                push_ord("tool_declare");
                push_added("<|content_xml|>");
                push_ord(Json(std::move(specs)).dump());
                push_added("<|end_message|>");
            }

            for (size_t idx = 0; idx < lead_sys_end; ++idx) {
                emit_inkling_msg(idx, /*is_leading_sys=*/true, sys_has_img);
            }

            // Emit thinking effort block right after leading system messages (before first non-system message or EOF)
            push_added("<|message_system|>");
            push_added("<|content_text|>");
            push_ord("Thinking effort level: ");
            push_ord(eff_val);
            push_added("<|end_message|>");
            flush_ord();

            if (has_leading_sys && !sys_has_img) {
                sys_prefix_len = out.size();
            }
            header_tok_len = out.size();
            if (max_entries > 0 && track_bps) header_bps = bps;
        }

        bool dummy_sys_img = false;
        for (size_t k = start_body; k < n_body; ++k) {
            emit_inkling_msg(lead_sys_end + k, /*is_leading_sys=*/false, dummy_sys_img);
            flush_ord();
            if (max_entries > 0) {
                boundaries.push_back(PrefixCacheEntry::MsgBoundary{
                    msg_h1[k], msg_h2[k], msg_bytes[k], out.size(), bps.size()
                });
            }
        }

        if (max_entries > 0 && out.size() <= kMaxCachedTokens) {
            const uint64_t tick = ++cache_tick;
            if (best_idx >= 0) {
                auto& existing = cache_entries[static_cast<size_t>(best_idx)];
                existing.lru_tick = tick;
                if (n_body > best_matched) {
                    if (best_matched == existing.boundaries.size()) {
                        existing.tokens = out;
                        existing.breakpoints = bps;
                        existing.boundaries = std::move(boundaries);
                    } else {
                        PrefixCacheEntry entry;
                        entry.header_h1 = hdr_hash.h1;
                        entry.header_h2 = hdr_hash.h2;
                        entry.header_bytes = hdr_hash.bytes;
                        entry.header_tok_len = header_tok_len;
                        entry.sys_prefix_len = sys_prefix_len;
                        entry.header_bps = std::move(header_bps);
                        entry.boundaries = std::move(boundaries);
                        entry.tokens = out;
                        entry.breakpoints = bps;
                        entry.lru_tick = tick;
                        if (cache_entries.size() >= max_entries) {
                            auto victim = std::min_element(cache_entries.begin(), cache_entries.end(),
                                                           [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
                                                               return a.lru_tick < b.lru_tick;
                                                           });
                            *victim = std::move(entry);
                        } else {
                            cache_entries.push_back(std::move(entry));
                        }
                    }
                }
            } else {
                PrefixCacheEntry entry;
                entry.header_h1 = hdr_hash.h1;
                entry.header_h2 = hdr_hash.h2;
                entry.header_bytes = hdr_hash.bytes;
                entry.header_tok_len = header_tok_len;
                entry.sys_prefix_len = sys_prefix_len;
                entry.header_bps = std::move(header_bps);
                entry.boundaries = std::move(boundaries);
                entry.tokens = out;
                entry.breakpoints = bps;
                entry.lru_tick = tick;
                if (cache_entries.size() >= max_entries) {
                    auto victim = std::min_element(cache_entries.begin(), cache_entries.end(),
                                                   [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
                                                       return a.lru_tick < b.lru_tick;
                                                   });
                    *victim = std::move(entry);
                } else {
                    cache_entries.push_back(std::move(entry));
                }
            }
        }

        if (add_generation_prompt) {
            push_added("<|message_model|>");
            push_added(eff_val == "0" ? "<|content_text|>" : "<|content_thinking|>");
        }
        flush_ord();
        if (out_system_prefix_len) *out_system_prefix_len = sys_prefix_len;
        if (out_cache_breakpoints) *out_cache_breakpoints = std::move(bps);
        return out;
    }

    // Qwen 3.5 / 3.8 ChatML piecewise tokenization
    bool enable_thinking = !(reasoning_effort == "none" || reasoning_effort == "off");

    if (best_idx < 0) {
        std::string reasoning_instr;
        if (enable_thinking) {
            if (reasoning_effort == "xhigh" || reasoning_effort == "high" || reasoning_effort == "max" || reasoning_effort.empty()) {
                reasoning_instr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
            } else if (reasoning_effort == "low" || reasoning_effort == "minimal") {
                reasoning_instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
            }
        }

        struct SysSegment {
            std::vector<ContentPart> parts;
            bool has_bp = false;
        };
        std::vector<SysSegment> sys_segments;
        bool sys_has_img = false;
        for (size_t i = 0; i < lead_sys_end; ++i) {
            auto mp = trimmed_message_parts(messages[i]);
            if (!mp.empty()) {
                SysSegment seg;
                seg.has_bp = msg_has_bp(messages[i]);
                for (auto& p : mp) {
                    if (p.is_image) sys_has_img = true;
                    seg.parts.push_back(std::move(p));
                }
                sys_segments.push_back(std::move(seg));
            }
        }
        bool has_sys0 = (lead_sys_end > 0);
        bool emitted_lead_sys = false;

        auto emit_sys_lead = [&](bool followed_by_tools) {
            for (size_t si = 0; si < sys_segments.size(); ++si) {
                push_parts(sys_segments[si].parts);
                const bool is_last_seg = (si + 1 == sys_segments.size());
                if (!is_last_seg) {
                    push_ord("\n\n");
                    if (sys_segments[si].has_bp && !sys_has_img) record_bp();
                } else if (followed_by_tools) {
                    push_ord("\n\n");
                    // Record static system prefix breakpoint right before "# Tools" (token-invariant after "\n\n" before '#')
                    if (!sys_has_img) record_bp();
                }
            }
        };

        auto tool_has_bp = [&](size_t idx) -> bool {
            for (size_t bi : tool_breakpoint_indices) {
                if (bi == idx) return true;
            }
            return false;
        };

        if (!tools_json.empty()) {
            emitted_lead_sys = true;
            push_added("<|im_start|>");
            push_ord("system\n");
            if (!reasoning_instr.empty()) {
                push_ord(reasoning_instr);
                push_ord("\n\n");
            }
            if (system_before_tools && !sys_segments.empty()) {
                emit_sys_lead(/*followed_by_tools=*/true);
            }
            push_ord("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
            for (size_t ti = 0; ti < tools_json.size(); ++ti) {
                push_ord(tools_json[ti]);
                push_ord("\n");
                // Explicit tool-level cache_control breakpoint (token-invariant after "\n" before '{' or '<')
                if (ti + 1 < tools_json.size() && tool_has_bp(ti) && !sys_has_img) {
                    record_bp();
                }
            }
            push_ord("</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
            push_added("<tool_call>");
            push_ord("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                     "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
                     "</parameter>\n</function>\n");
            push_added("</tool_call>");
            push_ord("\n\n<IMPORTANT>\nReminder:\n"
                     "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ");
            push_added("<tool_call>");
            push_added("</tool_call>");
            push_ord(" XML tags\n"
                     "- Required parameters MUST be specified\n"
                     "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                     "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                     "</IMPORTANT>");
            if (!system_before_tools && !sys_segments.empty()) {
                push_ord("\n\n");
                emit_sys_lead(/*followed_by_tools=*/false);
            }
            push_added("<|im_end|>");
            push_ord("\n");
        } else if (has_sys0) {
            if (!sys_segments.empty()) {
                emitted_lead_sys = true;
                push_added("<|im_start|>");
                push_ord("system\n");
                if (!reasoning_instr.empty()) {
                    push_ord(reasoning_instr);
                    push_ord("\n\n");
                }
                emit_sys_lead(/*followed_by_tools=*/false);
                push_added("<|im_end|>");
                push_ord("\n");
            } else if (!reasoning_instr.empty()) {
                emitted_lead_sys = true;
                push_added("<|im_start|>");
                push_ord("system\n");
                push_ord(reasoning_instr);
                push_added("<|im_end|>");
                push_ord("\n");
            }
        } else if (!reasoning_instr.empty()) {
            emitted_lead_sys = true;
            push_added("<|im_start|>");
            push_ord("system\n");
            push_ord(reasoning_instr);
            push_added("<|im_end|>");
            push_ord("\n");
        }

        flush_ord();
        if (emitted_lead_sys && !sys_has_img) {
            sys_prefix_len = out.size();
        }
        header_tok_len = out.size();
        if (max_entries > 0 && track_bps) header_bps = bps;
    }

    for (size_t k = start_body; k < n_body; ++k) {
        const size_t i = lead_sys_end + k;
        const auto& m = messages[i];
        auto parts = trimmed_message_parts(m);
        if (m.role == "system") {
            if (!parts.empty()) {
                push_added("<|im_start|>");
                push_ord("system\n");
                push_parts(parts);
                push_added("<|im_end|>");
                push_ord("\n");
                if (msg_has_bp(m)) record_bp();
            }
        } else if (m.role == "user") {
            push_added("<|im_start|>");
            push_ord("user\n");
            push_parts(parts);
            push_added("<|im_end|>");
            push_ord("\n");
            if (msg_has_bp(m)) record_bp();
        } else if (m.role == "assistant") {
            std::string rc = trim_ws(m.reasoning_content);
            push_added("<|im_start|>");
            push_ord("assistant\n");
            push_added("<think>");
            if (rc.empty()) {
                push_ord("\n\n");
            } else {
                push_ord("\n");
                push_ord(rc);
                push_ord("\n");
            }
            push_added("</think>");
            push_ord("\n\n");
            push_parts(parts);
            if (!m.tool_calls.empty()) {
                for (size_t j = 0; j < m.tool_calls.size(); ++j) {
                    const auto& tc = m.tool_calls[j];
                    if (j == 0) {
                        if (!parts.empty()) push_ord("\n\n");
                    } else {
                        push_ord("\n");
                    }
                    push_added("<tool_call>");
                    push_ord("\n<function=");
                    push_ord(tc.name);
                    push_ord(">\n");
                    if (!tc.arguments_json.empty()) {
                        try {
                            Json args = parse_json(tc.arguments_json);
                            if (args.is_object()) {
                                for (const auto& [ak, av] : args.as_object()) {
                                    push_ord("<parameter=");
                                    push_ord(ak);
                                    push_ord(">\n");
                                    push_ord(av.is_string() ? av.as_string() : av.dump());
                                    push_ord("\n</parameter>\n");
                                }
                            }
                        } catch (...) {}
                    }
                    push_ord("</function>\n");
                    push_added("</tool_call>");
                }
            }
            push_added("<|im_end|>");
            push_ord("\n");
            if (msg_has_bp(m)) record_bp();
        } else if (m.role == "tool") {
            bool prev_is_tool = (i > lead_sys_end && messages[i - 1].role == "tool");
            bool next_is_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
            if (!prev_is_tool) {
                push_added("<|im_start|>");
                push_ord("user");
            }
            push_ord("\n");
            push_added("<tool_response>");
            push_ord("\n");
            push_parts(parts);
            push_ord("\n");
            push_added("</tool_response>");
            if (!next_is_tool) {
                push_added("<|im_end|>");
                push_ord("\n");
                if (msg_has_bp(m)) record_bp();
            } else if (msg_has_bp(m)) {
                record_bp();
            }
        }
        flush_ord();
        if (max_entries > 0) {
            boundaries.push_back(PrefixCacheEntry::MsgBoundary{
                msg_h1[k], msg_h2[k], msg_bytes[k], out.size(), bps.size()
            });
        }
    }

    if (max_entries > 0 && out.size() <= kMaxCachedTokens) {
        const uint64_t tick = ++cache_tick;
        if (best_idx >= 0) {
            auto& existing = cache_entries[static_cast<size_t>(best_idx)];
            existing.lru_tick = tick;
            if (n_body > best_matched) {
                if (best_matched == existing.boundaries.size()) {
                    existing.tokens = out;
                    existing.breakpoints = bps;
                    existing.boundaries = std::move(boundaries);
                } else {
                    PrefixCacheEntry entry;
                    entry.header_h1 = hdr_hash.h1;
                    entry.header_h2 = hdr_hash.h2;
                    entry.header_bytes = hdr_hash.bytes;
                    entry.header_tok_len = header_tok_len;
                    entry.sys_prefix_len = sys_prefix_len;
                    entry.header_bps = std::move(header_bps);
                    entry.boundaries = std::move(boundaries);
                    entry.tokens = out;
                    entry.breakpoints = bps;
                    entry.lru_tick = tick;
                    if (cache_entries.size() >= max_entries) {
                        auto victim = std::min_element(cache_entries.begin(), cache_entries.end(),
                                                       [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
                                                           return a.lru_tick < b.lru_tick;
                                                       });
                        *victim = std::move(entry);
                    } else {
                        cache_entries.push_back(std::move(entry));
                    }
                }
            }
        } else {
            PrefixCacheEntry entry;
            entry.header_h1 = hdr_hash.h1;
            entry.header_h2 = hdr_hash.h2;
            entry.header_bytes = hdr_hash.bytes;
            entry.header_tok_len = header_tok_len;
            entry.sys_prefix_len = sys_prefix_len;
            entry.header_bps = std::move(header_bps);
            entry.boundaries = std::move(boundaries);
            entry.tokens = out;
            entry.breakpoints = bps;
            entry.lru_tick = tick;
            if (cache_entries.size() >= max_entries) {
                auto victim = std::min_element(cache_entries.begin(), cache_entries.end(),
                                               [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
                                                   return a.lru_tick < b.lru_tick;
                                               });
                *victim = std::move(entry);
            } else {
                cache_entries.push_back(std::move(entry));
            }
        }
    }

    if (add_generation_prompt) {
        push_added("<|im_start|>");
        push_ord("assistant\n");
        push_added("<think>");
        if (!enable_thinking) {
            push_ord("\n\n");
            push_added("</think>");
            push_ord("\n\n");
        } else {
            push_ord("\n");
        }
    }

    flush_ord();
    if (out_system_prefix_len) *out_system_prefix_len = sys_prefix_len;
    if (out_cache_breakpoints) *out_cache_breakpoints = std::move(bps);
    return out;
}

} // namespace mi
