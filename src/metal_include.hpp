#pragma once

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace mi {

// Recursively expands local `#include "relative.h"` directives in a Metal source file
// so runtime `[MTLDevice newLibraryWithSource:]` matches offline `xcrun metal -I shaders`.
// Tracks `#pragma once` via canonical visited paths and optionally records the newest
// mtime across the root file and all transitively included headers (for .metallib freshness).
inline std::string expand_metal_includes_impl(
    const std::string& path,
    std::unordered_set<std::string>& included,
    std::filesystem::file_time_type* newest_mtime,
    int depth
) {
    namespace fs = std::filesystem;
    if (depth > 16) {
        throw std::runtime_error("Metal shader #include nesting depth > 16 at: " + path);
    }
    std::error_code ec_c;
    const std::string canon = fs::weakly_canonical(path, ec_c).string();
    const std::string key = ec_c ? path : canon;
    if (depth > 0 && !included.insert(key).second) {
        return {};
    }
    if (newest_mtime) {
        std::error_code ec_t;
        auto mt = fs::last_write_time(path, ec_t);
        if (!ec_t && mt > *newest_mtime) {
            *newest_mtime = mt;
        }
    }

    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open Metal shader/header: " + path);
    }

    const fs::path base_dir = fs::path(path).parent_path();
    std::string out;
    std::string line;
    while (std::getline(ifs, line)) {
        size_t pos = 0;
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (line.compare(pos, 8, "#include") == 0) {
            size_t p = pos + 8;
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
            if (p < line.size() && line[p] == '"') {
                size_t q = line.find('"', p + 1);
                if (q != std::string::npos) {
                    const std::string rel = line.substr(p + 1, q - (p + 1));
                    const std::string inc_path = (base_dir / rel).string();
                    out += expand_metal_includes_impl(inc_path, included, newest_mtime, depth + 1);
                    out.push_back('\n');
                    continue;
                }
            }
        }
        // Strip `#pragma once` inside inlined headers so Metal never warns on the root TU
        if (depth > 0 && line.compare(pos, 12, "#pragma once") == 0) {
            out.push_back('\n');
            continue;
        }
        out += line;
        out.push_back('\n');
    }
    return out;
}

inline std::string read_metal_source_with_includes(
    const std::string& path,
    std::filesystem::file_time_type* newest_mtime = nullptr
) {
    if (newest_mtime) {
        std::error_code ec;
        auto mt = std::filesystem::last_write_time(path, ec);
        if (!ec) *newest_mtime = mt;
    }
    std::unordered_set<std::string> included;
    return expand_metal_includes_impl(path, included, newest_mtime, 0);
}

} // namespace mi
