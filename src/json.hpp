#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace mi {

struct Json {
    class Object {
    public:
        using Entry = std::pair<std::string, Json>;
        using iterator = std::vector<Entry>::iterator;
        using const_iterator = std::vector<Entry>::const_iterator;

        Object();
        ~Object();
        Object(const Object& other);
        Object(Object&& other) noexcept;
        Object& operator=(const Object& other);
        Object& operator=(Object&& other) noexcept;

        size_t size() const noexcept;
        bool empty() const noexcept;
        void clear() noexcept;
        void reserve(size_t n);

        iterator begin() noexcept;
        iterator end() noexcept;
        const_iterator begin() const noexcept;
        const_iterator end() const noexcept;
        const_iterator cbegin() const noexcept;
        const_iterator cend() const noexcept;

        iterator find(const std::string& k);
        const_iterator find(const std::string& k) const;
        size_t count(const std::string& k) const;
        bool contains(const std::string& k) const;

        Json& at(const std::string& k);
        const Json& at(const std::string& k) const;
        Json& operator[](const std::string& k);
        Json& operator[](std::string&& k);
        std::pair<iterator, bool> insert_or_assign(const std::string& k, Json v);
        std::pair<iterator, bool> insert_or_assign(std::string&& k, Json v);

    private:
        static constexpr size_t kIndexThreshold = 16;
        std::vector<Entry> items_;
        std::unordered_map<std::string, size_t> index_;

        void maybe_build_index();
    };

    using Array = std::vector<Json>;
    using Value = std::variant<std::nullptr_t, bool, double, int64_t, std::string, Array, Object>;

    Value val = nullptr;

    Json() = default;
    Json(std::nullptr_t) : val(nullptr) {}
    Json(bool b) : val(b) {}
    Json(int64_t i) : val(i) {}
    Json(int i) : val(int64_t(i)) {}
    Json(double d) : val(d) {}
    Json(std::string s) : val(std::move(s)) {}
    Json(const char* s) : val(std::string(s)) {}
    Json(Array a) : val(std::move(a)) {}
    Json(Object o) : val(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(val); }
    bool is_bool() const { return std::holds_alternative<bool>(val); }
    bool is_int() const { return std::holds_alternative<int64_t>(val); }
    bool is_double() const { return std::holds_alternative<double>(val); }
    bool is_number() const { return is_int() || is_double(); }
    bool is_string() const { return std::holds_alternative<std::string>(val); }
    bool is_array() const { return std::holds_alternative<Array>(val); }
    bool is_object() const { return std::holds_alternative<Object>(val); }

    bool as_bool(bool def = false) const {
        if (auto* p = std::get_if<bool>(&val)) return *p;
        return def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (auto* p = std::get_if<int64_t>(&val)) return *p;
        if (auto* p = std::get_if<double>(&val)) {
            if (!std::isfinite(*p) || *p < -9223372036854775808.0 || *p >= 9223372036854775808.0) return def;
            return static_cast<int64_t>(*p);
        }
        return def;
    }
    double as_double(double def = 0.0) const {
        if (auto* p = std::get_if<double>(&val)) return *p;
        if (auto* p = std::get_if<int64_t>(&val)) return static_cast<double>(*p);
        return def;
    }
    const std::string& as_string() const {
        static const std::string empty;
        if (auto* p = std::get_if<std::string>(&val)) return *p;
        return empty;
    }
    const Array& as_array() const {
        static const Array empty;
        if (auto* p = std::get_if<Array>(&val)) return *p;
        return empty;
    }
    const Object& as_object() const {
        static const Object empty;
        if (auto* p = std::get_if<Object>(&val)) return *p;
        return empty;
    }

    bool contains(const std::string& k) const {
        if (auto* o = std::get_if<Object>(&val)) return o->find(k) != o->end();
        return false;
    }
    const Json& operator[](const std::string& k) const {
        static const Json null_json;
        if (auto* o = std::get_if<Object>(&val)) {
            auto it = o->find(k);
            if (it != o->end()) return it->second;
        }
        return null_json;
    }
    const Json& operator[](size_t idx) const {
        static const Json null_json;
        if (auto* a = std::get_if<Array>(&val)) {
            if (idx < a->size()) return (*a)[idx];
        }
        return null_json;
    }

    static void escape_string_into(std::string& out, std::string_view s) {
        out.push_back('"');
        const char* data = s.data();
        const size_t n = s.size();
        size_t seg = 0;
        for (size_t i = 0; i < n; ++i) {
            const unsigned char c = static_cast<unsigned char>(data[i]);
            if (c >= 0x20u && c != '"' && c != '\\') continue;
            if (i > seg) out.append(data + seg, i - seg);
            switch (c) {
                case '"': out.append("\\\"", 2); break;
                case '\\': out.append("\\\\", 2); break;
                case '\b': out.append("\\b", 2); break;
                case '\f': out.append("\\f", 2); break;
                case '\n': out.append("\\n", 2); break;
                case '\r': out.append("\\r", 2); break;
                case '\t': out.append("\\t", 2); break;
                default: {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out.append(buf, 6);
                    break;
                }
            }
            seg = i + 1;
        }
        if (n > seg) out.append(data + seg, n - seg);
        out.push_back('"');
    }

    static std::string escape_string(std::string_view s) {
        std::string out;
        out.reserve(s.size() + 2);
        escape_string_into(out, s);
        return out;
    }

    void dump_into(std::string& out, bool sort_keys = false, bool spaced = false) const {
        if (is_null()) { out.append("null", 4); return; }
        if (is_bool()) {
            if (as_bool()) out.append("true", 4);
            else out.append("false", 5);
            return;
        }
        if (is_int()) {
            char buf[32];
            int len = std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(as_int()));
            if (len > 0) out.append(buf, static_cast<size_t>(len));
            return;
        }
        if (is_double()) {
            double d = as_double();
            if (!std::isfinite(d)) { out.append("null", 4); return; }
            char buf[64];
            int len = std::snprintf(buf, sizeof(buf), "%.17g", d);
            if (len > 0) out.append(buf, static_cast<size_t>(len));
            return;
        }
        if (is_string()) { escape_string_into(out, as_string()); return; }
        if (is_array()) {
            out.push_back('[');
            const auto& a = as_array();
            for (size_t i = 0; i < a.size(); ++i) {
                if (i) {
                    out.push_back(',');
                    if (spaced) out.push_back(' ');
                }
                a[i].dump_into(out, sort_keys, spaced);
            }
            out.push_back(']');
            return;
        }
        out.push_back('{');
        const auto& o = as_object();
        if (sort_keys) {
            std::vector<const std::pair<std::string, Json>*> entries;
            entries.reserve(o.size());
            for (const auto& kv : o) entries.push_back(&kv);
            std::sort(entries.begin(), entries.end(),
                      [](const auto* a, const auto* b) { return a->first < b->first; });
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i) {
                    out.push_back(',');
                    if (spaced) out.push_back(' ');
                }
                escape_string_into(out, entries[i]->first);
                out.push_back(':');
                if (spaced) out.push_back(' ');
                entries[i]->second.dump_into(out, true, spaced);
            }
        } else {
            size_t i = 0;
            for (const auto& [k, v] : o) {
                if (i++) {
                    out.push_back(',');
                    if (spaced) out.push_back(' ');
                }
                escape_string_into(out, k);
                out.push_back(':');
                if (spaced) out.push_back(' ');
                v.dump_into(out, false, spaced);
            }
        }
        out.push_back('}');
    }

    std::string dump(bool sort_keys = false, bool spaced = false) const {
        std::string out;
        out.reserve(64);
        dump_into(out, sort_keys, spaced);
        return out;
    }
};

inline Json::Object::Object() = default;
inline Json::Object::~Object() = default;
inline Json::Object::Object(const Object& other) = default;
inline Json::Object::Object(Object&& other) noexcept = default;
inline Json::Object& Json::Object::operator=(const Object& other) = default;
inline Json::Object& Json::Object::operator=(Object&& other) noexcept = default;

inline size_t Json::Object::size() const noexcept { return items_.size(); }
inline bool Json::Object::empty() const noexcept { return items_.empty(); }
inline void Json::Object::clear() noexcept { items_.clear(); index_.clear(); }
inline void Json::Object::reserve(size_t n) {
    items_.reserve(n);
    if (n > kIndexThreshold) index_.reserve(n);
}

inline Json::Object::iterator Json::Object::begin() noexcept { return items_.begin(); }
inline Json::Object::iterator Json::Object::end() noexcept { return items_.end(); }
inline Json::Object::const_iterator Json::Object::begin() const noexcept { return items_.begin(); }
inline Json::Object::const_iterator Json::Object::end() const noexcept { return items_.end(); }
inline Json::Object::const_iterator Json::Object::cbegin() const noexcept { return items_.cbegin(); }
inline Json::Object::const_iterator Json::Object::cend() const noexcept { return items_.cend(); }

inline void Json::Object::maybe_build_index() {
    if (index_.empty() && items_.size() > kIndexThreshold) {
        index_.reserve(items_.size() * 2);
        for (size_t i = 0; i < items_.size(); ++i) {
            index_[items_[i].first] = i;
        }
    }
}

inline Json::Object::iterator Json::Object::find(const std::string& k) {
    if (!index_.empty()) {
        auto it = index_.find(k);
        return (it == index_.end()) ? items_.end()
                                    : (items_.begin() + static_cast<std::ptrdiff_t>(it->second));
    }
    for (auto it = items_.begin(); it != items_.end(); ++it) {
        if (it->first == k) return it;
    }
    return items_.end();
}

inline Json::Object::const_iterator Json::Object::find(const std::string& k) const {
    if (!index_.empty()) {
        auto it = index_.find(k);
        return (it == index_.end()) ? items_.end()
                                    : (items_.begin() + static_cast<std::ptrdiff_t>(it->second));
    }
    for (auto it = items_.begin(); it != items_.end(); ++it) {
        if (it->first == k) return it;
    }
    return items_.end();
}

inline size_t Json::Object::count(const std::string& k) const {
    return find(k) != items_.end() ? 1u : 0u;
}

inline bool Json::Object::contains(const std::string& k) const {
    return find(k) != items_.end();
}

inline Json& Json::Object::at(const std::string& k) {
    auto it = find(k);
    if (it == items_.end()) throw std::out_of_range("Json::Object::at: key not found: " + k);
    return it->second;
}

inline const Json& Json::Object::at(const std::string& k) const {
    auto it = find(k);
    if (it == items_.end()) throw std::out_of_range("Json::Object::at: key not found: " + k);
    return it->second;
}

inline Json& Json::Object::operator[](const std::string& k) {
    auto it = find(k);
    if (it != items_.end()) return it->second;
    const size_t idx = items_.size();
    items_.emplace_back(k, Json(nullptr));
    if (!index_.empty()) index_[items_.back().first] = idx;
    else maybe_build_index();
    return items_.back().second;
}

inline Json& Json::Object::operator[](std::string&& k) {
    auto it = find(k);
    if (it != items_.end()) return it->second;
    const size_t idx = items_.size();
    items_.emplace_back(std::move(k), Json(nullptr));
    if (!index_.empty()) index_[items_.back().first] = idx;
    else maybe_build_index();
    return items_.back().second;
}

inline std::pair<Json::Object::iterator, bool> Json::Object::insert_or_assign(const std::string& k, Json v) {
    auto it = find(k);
    if (it != items_.end()) {
        it->second = std::move(v);
        return {it, false};
    }
    const size_t idx = items_.size();
    items_.emplace_back(k, std::move(v));
    if (!index_.empty()) index_[items_.back().first] = idx;
    else maybe_build_index();
    return {items_.begin() + static_cast<std::ptrdiff_t>(idx), true};
}

inline std::pair<Json::Object::iterator, bool> Json::Object::insert_or_assign(std::string&& k, Json v) {
    auto it = find(k);
    if (it != items_.end()) {
        it->second = std::move(v);
        return {it, false};
    }
    const size_t idx = items_.size();
    items_.emplace_back(std::move(k), std::move(v));
    if (!index_.empty()) index_[items_.back().first] = idx;
    else maybe_build_index();
    return {items_.begin() + static_cast<std::ptrdiff_t>(idx), true};
}

class JsonParser {
public:
    static constexpr int MAX_DEPTH = 128;
    static constexpr size_t DEFAULT_MAX_VALUES = 2000000u;

    explicit JsonParser(std::string_view src, size_t max_values = DEFAULT_MAX_VALUES)
        : data_(src.data()), end_(src.data() + src.size()), p_(src.data()), max_values_(max_values) {}

    Json parse() {
        skip_ws();
        Json r = parse_value();
        skip_ws();
        if (p_ != end_) throw std::runtime_error("JSON: trailing characters after value");
        return r;
    }

private:
    const char* data_;
    const char* end_;
    const char* p_;
    int depth_ = 0;
    size_t value_count_ = 0;
    size_t max_values_ = DEFAULT_MAX_VALUES;

    struct DepthGuard {
        int& depth;
        explicit DepthGuard(int& d) : depth(d) {
            if (++depth > MAX_DEPTH) throw std::runtime_error("JSON: maximum nesting depth exceeded");
        }
        ~DepthGuard() { --depth; }
    };

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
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

    uint32_t parse_hex4() {
        if (end_ - p_ < 4) throw std::runtime_error("JSON: truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
            else throw std::runtime_error("JSON: bad hex escape");
        }
        return v;
    }

    static void check_no_unescaped_ctl(const char* a, const char* b) {
        for (const char* s = a; s < b; ++s) {
            if (static_cast<unsigned char>(*s) < 0x20u) {
                throw std::runtime_error("JSON: unescaped control character in string");
            }
        }
    }

    std::string parse_string() {
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("JSON: expected '\"'");
        ++p_;
        const char* seg_start = p_;
        // Fast path: scan to first '"' or '\\' using memchr so unescaped strings allocate exactly once!
        const char* q = static_cast<const char*>(std::memchr(p_, '"', static_cast<size_t>(end_ - p_)));
        if (!q) throw std::runtime_error("JSON: unterminated string");
        const char* bs = static_cast<const char*>(std::memchr(p_, '\\', static_cast<size_t>(q - p_)));
        if (!bs) {
            check_no_unescaped_ctl(seg_start, q);
            p_ = q + 1;
            return std::string(seg_start, static_cast<size_t>(q - seg_start));
        }

        std::string out;
        out.reserve(static_cast<size_t>(q - seg_start) + 16u);
        p_ = bs;
        while (p_ < end_) {
            unsigned char c = static_cast<unsigned char>(*p_);
            if (c == '"') {
                if (p_ > seg_start) {
                    check_no_unescaped_ctl(seg_start, p_);
                    out.append(seg_start, static_cast<size_t>(p_ - seg_start));
                }
                ++p_;
                return out;
            }
            if (c == '\\') {
                if (p_ > seg_start) {
                    check_no_unescaped_ctl(seg_start, p_);
                    out.append(seg_start, static_cast<size_t>(p_ - seg_start));
                }
                ++p_;
                if (p_ >= end_) throw std::runtime_error("JSON: truncated escape");
                char esc = *p_++;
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
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                                const char* saved_p = p_;
                                p_ += 2;
                                uint32_t low = parse_hex4();
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                } else {
                                    // Lone high surrogate followed by non-low \uXXXX: rewind so next escape isn't dropped
                                    p_ = saved_p;
                                    cp = 0xFFFD;
                                }
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("JSON: invalid escape character");
                }
                seg_start = p_;
                // Re-scan for next '"' ONLY when p_ has advanced past cached `q` (i.e. after an escaped `\"`);
                // otherwise `q` is still the exact next quote, keeping scanning strictly O(N) instead of O(N^2)!
                if (p_ > q) {
                    q = static_cast<const char*>(std::memchr(p_, '"', static_cast<size_t>(end_ - p_)));
                    if (!q) throw std::runtime_error("JSON: unterminated string");
                }
                const char* nbs = static_cast<const char*>(std::memchr(p_, '\\', static_cast<size_t>(q - p_)));
                p_ = nbs ? nbs : q;
            } else {
                ++p_;
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }

    Json parse_number() {
        const char* start = p_;
        bool is_float = false;
        if (p_ < end_ && *p_ == '-') ++p_;
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
            throw std::runtime_error("JSON: invalid number");
        }
        if (*p_ == '0') {
            ++p_;
            if (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
                throw std::runtime_error("JSON: leading zero in number");
            }
        } else {
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                throw std::runtime_error("JSON: invalid fractional number");
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                throw std::runtime_error("JSON: invalid exponent in number");
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        std::string tmp(start, static_cast<size_t>(p_ - start));
        if (is_float) {
            double d = std::strtod(tmp.c_str(), nullptr);
            if (!std::isfinite(d)) throw std::runtime_error("JSON: number out of range");
            return Json(d);
        }
        errno = 0;
        char* ep = nullptr;
        long long v = std::strtoll(tmp.c_str(), &ep, 10);
        if (errno == ERANGE || ep != tmp.c_str() + tmp.size()) {
            double d = std::strtod(tmp.c_str(), nullptr);
            if (!std::isfinite(d)) throw std::runtime_error("JSON: number out of range");
            return Json(d);
        }
        return Json(static_cast<int64_t>(v));
    }

    Json parse_array() {
        DepthGuard guard(depth_);
        ++p_; // '['
        Json::Array arr;
        skip_ws();
        if (p_ < end_ && *p_ == ']') { ++p_; return Json(std::move(arr)); }
        while (p_ < end_) {
            skip_ws();
            arr.push_back(parse_value());
            skip_ws();
            if (p_ < end_ && *p_ == ',') { ++p_; continue; }
            if (p_ < end_ && *p_ == ']') { ++p_; return Json(std::move(arr)); }
            throw std::runtime_error("JSON: expected ',' or ']'");
        }
        throw std::runtime_error("JSON: unterminated array");
    }

    Json parse_object() {
        DepthGuard guard(depth_);
        ++p_; // '{'
        Json::Object obj;
        skip_ws();
        if (p_ < end_ && *p_ == '}') { ++p_; return Json(std::move(obj)); }
        while (p_ < end_) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (p_ >= end_ || *p_ != ':') throw std::runtime_error("JSON: expected ':'");
            ++p_;
            skip_ws();
            obj.insert_or_assign(std::move(key), parse_value());
            skip_ws();
            if (p_ < end_ && *p_ == ',') { ++p_; continue; }
            if (p_ < end_ && *p_ == '}') { ++p_; return Json(std::move(obj)); }
            throw std::runtime_error("JSON: expected ',' or '}'");
        }
        throw std::runtime_error("JSON: unterminated object");
    }

    Json parse_value() {
        if (++value_count_ > max_values_) {
            throw std::runtime_error("JSON: maximum value count exceeded");
        }
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("JSON: unexpected EOF");
        char c = *p_;
        if (c == '"') return Json(parse_string());
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) { p_ += 4; return Json(true); }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return Json(false); }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) { p_ += 4; return Json(nullptr); }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JSON: unexpected char '") + c + "'");
    }
};

inline Json parse_json(std::string_view src, size_t max_values = JsonParser::DEFAULT_MAX_VALUES) {
    return JsonParser(src, max_values).parse();
}

} // namespace mi
