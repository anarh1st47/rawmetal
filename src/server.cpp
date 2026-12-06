#include "server.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <shared_mutex>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace mi {

namespace {

constexpr size_t MAX_HEADER_BYTES = 256ull * 1024ull;
constexpr size_t MAX_BODY_BYTES   = 64ull * 1024ull * 1024ull;
constexpr size_t MAX_TRAILER_BYTES = 64ull * 1024ull;
constexpr int    MAX_ACTIVE_CONNS = 32;

std::atomic<bool> g_shutdown_requested{false};

void handle_shutdown_signal(int) {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

using SteadyClock = std::chrono::steady_clock;

ssize_t recv_some_interruptible(int fd, char* buf, size_t cap,
                                SteadyClock::time_point deadline,
                                bool& timed_out) {
    timed_out = false;
    while (true) {
        if (g_shutdown_requested.load(std::memory_order_relaxed)) {
            errno = EINTR;
            return -1;
        }
        auto now = SteadyClock::now();
        if (now >= deadline) {
            timed_out = true;
            errno = ETIMEDOUT;
            return -1;
        }
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 250));
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, slice_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        ssize_t n = recv(fd, buf, cap, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
        }
        return n;
    }
}

bool is_client_disconnected(int fd, bool detect_fin = false) {
    if (fd < 0) return true;
    // Always poll POLLOUT + SO_ERROR so write-side RST / EPIPE / ECONNRESET is detected immediately
    // without misclassifying valid TCP half-close (SHUT_WR -> read-side FIN) on Connection: close sockets.
    // When detect_fin is true (non-streaming HTTP/1.1 Connection: keep-alive requests where the client
    // will never half-close before receiving a response), also check POLLIN + recv(MSG_PEEK) == 0 so
    // a normal client close() (TCP FIN) is detected immediately during prefill/decode.
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = detect_fin ? static_cast<short>(POLLOUT | POLLIN) : static_cast<short>(POLLOUT);
    pfd.revents = 0;
    int pr = poll(&pfd, 1, 0);
    if (pr < 0) {
        return (errno != EINTR && errno != EAGAIN);
    }
    if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return true;
    }
    int so_err = 0;
    socklen_t err_len = sizeof(so_err);
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &err_len) == 0 && so_err != 0) {
        return true;
    }
    if (detect_fin && pr > 0 && (pfd.revents & POLLIN)) {
        char peek_byte = 0;
        ssize_t n = recv(fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

bool send_all_timeout(int fd, const char* data, size_t len, int max_wait_ms) {
    size_t sent = 0;
    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(max_wait_ms);
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, MSG_DONTWAIT);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;

        // Socket send buffer full: wait in short interruptible slices so SIGINT/SIGTERM never hangs 30s
        if (g_shutdown_requested.load(std::memory_order_relaxed)) return false;
        auto now = SteadyClock::now();
        if (now >= deadline) return false;
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 250));
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, slice_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
    }
    return true;
}

bool send_all(int fd, const char* data, size_t len) {
    return send_all_timeout(fd, data, len, 30000);
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

// Lock-decoupled bounded asynchronous SSE socket writer:
// Enqueueing SSE deltas under infer_mtx NEVER blocks on TCP send(); a stalled/trickle client
// hits either the 5s background write timeout or the 4 MiB queue cap and aborts cleanly without
// stalling global infer_mtx for other requests.
struct AsyncSseWriter {
    static constexpr size_t MAX_QUEUED_BYTES = 4ull * 1024ull * 1024ull;
    int fd = -1;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::string> queue;
    size_t queued_bytes = 0;
    bool closing = false;
    std::atomic<bool> broken{false};
    std::thread worker;

    void start(int client_fd) {
        if (worker.joinable() || client_fd < 0) return;
        fd = client_fd;
        worker = std::thread([this]() {
            while (true) {
                std::string chunk;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]() {
                        return !queue.empty() || closing || broken.load(std::memory_order_relaxed);
                    });
                    if (broken.load(std::memory_order_relaxed)) break;
                    if (queue.empty()) {
                        if (closing) break;
                        continue;
                    }
                    chunk = std::move(queue.front());
                    queue.pop_front();
                    while (!queue.empty() && chunk.size() < 65536u) {
                        chunk += queue.front();
                        queue.pop_front();
                    }
                    queued_bytes = (queued_bytes >= chunk.size()) ? (queued_bytes - chunk.size()) : 0u;
                }
                if (!chunk.empty() && !send_all_timeout(fd, chunk.data(), chunk.size(), 5000)) {
                    broken.store(true, std::memory_order_release);
                    break;
                }
            }
        });
    }

    bool enqueue(std::string data) {
        if (broken.load(std::memory_order_acquire)) return false;
        if (data.empty()) return true;
        if (!worker.joinable()) return false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (closing || queued_bytes + data.size() > MAX_QUEUED_BYTES) {
                broken.store(true, std::memory_order_release);
                cv.notify_one();
                return false;
            }
            queued_bytes += data.size();
            queue.push_back(std::move(data));
        }
        cv.notify_one();
        return true;
    }

    bool ok() const noexcept { return !broken.load(std::memory_order_acquire); }

    void finish() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            closing = true;
        }
        cv.notify_one();
        worker.join();
    }

    ~AsyncSseWriter() { finish(); }
};

void drain_and_halfclose_on_error(int fd) {
    if (fd < 0) return;
    // Send TCP FIN and drain already-buffered unread request bytes so macOS doesn't emit TCP RST
    // that would discard the 400/413/431 error body before the client reads it.
    shutdown(fd, SHUT_WR);
    char sink[4096];
    size_t drained = 0;
    while (drained < 65536) {
        ssize_t n = recv(fd, sink, sizeof(sink), MSG_DONTWAIT);
        if (n <= 0) break;
        drained += static_cast<size_t>(n);
    }
}

std::string make_openai_error_json(const std::string& msg, const char* type = "invalid_request_error",
                                   const char* code = nullptr) {
    Json::Object inner;
    inner["message"] = msg;
    inner["type"] = type;
    if (code && *code) inner["code"] = code;
    else inner["code"] = nullptr;
    Json::Object wrap;
    wrap["error"] = std::move(inner);
    return Json(std::move(wrap)).dump();
}

std::string make_context_exceeded_msg(size_t prompt_len, int max_seq_len) {
    return "Prompt length (" + std::to_string(prompt_len) +
           ") exceeds maximum context length (max_seq_len=" + std::to_string(max_seq_len) +
           "). Pass --max-seq <N> to rawmetal serve to increase context capacity.";
}

bool send_json_response(int fd, int status, const std::string& status_text, const std::string& body,
                        const std::string& cors_origin = "*", bool head_only = false, int timeout_ms = 30000) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n";
    if (!cors_origin.empty()) {
        oss << "Access-Control-Allow-Origin: " << cors_origin << "\r\n";
    }
    oss << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    if (!head_only) {
        oss << body;
    }
    std::string wire = oss.str();
    return send_all_timeout(fd, wire.data(), wire.size(), timeout_ms);
}

std::string trim_ows(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t')) --b;
    return std::string(sv.substr(a, b - a));
}

bool is_valid_http_token_char(unsigned char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return true;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool parse_strict_u64_dec(const std::string& s, size_t& out) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char* ep = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &ep, 10);
    if (errno == ERANGE || ep != s.c_str() + s.size()) return false;
    out = static_cast<size_t>(v);
    return true;
}

bool parse_strict_chunk_hex(std::string_view line, size_t& out) {
    // Reject leading OWS before chunk-size and any bare CR/LF/CTL anywhere in line (including chunk extensions)
    // per RFC 9112 §7.1.1 (blocks chunk-extension request smuggling).
    if (line.empty() || line[0] == ' ' || line[0] == '\t') return false;
    for (unsigned char c : line) {
        if ((c < 0x20u && c != '\t') || c == 0x7Fu) return false;
    }
    // Strip optional chunk extension ";..." (BWS allowed ONLY immediately before ';', not on bare chunk-size!)
    size_t semi = line.find(';');
    if (semi != std::string_view::npos) {
        line = line.substr(0, semi);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
    }
    if (line.empty()) return false;
    std::string s(line);
    for (unsigned char c : s) {
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    errno = 0;
    char* ep = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &ep, 16);
    if (errno == ERANGE || ep != s.c_str() + s.size()) return false;
    out = static_cast<size_t>(v);
    return true;
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body,
                       int& err_status, std::string& err_msg, bool& client_keep_alive) {
    err_status = 0;
    err_msg.clear();
    method.clear();
    path.clear();
    body.clear();
    client_keep_alive = false;

    const auto hdr_deadline = SteadyClock::now() + std::chrono::seconds(15);
    const auto body_deadline = SteadyClock::now() + std::chrono::seconds(120);
    bool timed_out = false;

    std::string buf;
    std::vector<char> tmp(65536);
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), hdr_deadline, timed_out);
        if (n <= 0) {
            if (timed_out) {
                err_status = 408;
                err_msg = "Request header timeout";
            }
            return false;
        }
        const size_t prev_len = buf.size();
        const size_t search_from = (prev_len >= 3) ? (prev_len - 3) : 0;
        buf.append(tmp.data(), static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n", search_from);
        if (hdr_end == std::string::npos) {
            // Still inside request-line/headers: immediately reject bare LF (incl. \n\n smuggling)
            // and non-trailing bare CR without waiting for \r\n\r\n, EOF, or the 15s header timeout.
            const size_t scan_start = (prev_len > 0) ? (prev_len - 1) : 0;
            for (size_t k = scan_start; k < buf.size(); ++k) {
                if (buf[k] == '\n' && (k == 0 || buf[k - 1] != '\r')) {
                    err_status = 400;
                    err_msg = "Bare LF in HTTP request header";
                    return false;
                }
                if (buf[k] == '\r' && k + 1 < buf.size() && buf[k + 1] != '\n') {
                    err_status = 400;
                    err_msg = "Bare CR in HTTP request header";
                    return false;
                }
            }
            if (buf.size() > MAX_HEADER_BYTES) {
                err_status = 431;
                err_msg = "Request header fields too large";
                return false;
            }
        }
    }
    if (hdr_end > MAX_HEADER_BYTES) {
        err_status = 431;
        err_msg = "Request header fields too large";
        return false;
    }

    std::string_view hdrs(buf.data(), hdr_end);
    size_t first_nl = hdrs.find("\r\n");
    std::string_view req_line = (first_nl == std::string_view::npos) ? hdrs : hdrs.substr(0, first_nl);
    if (req_line.find('\r') != std::string_view::npos || req_line.find('\n') != std::string_view::npos) {
        err_status = 400;
        err_msg = "Malformed HTTP request line";
        return false;
    }
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
    if (sp1 == std::string_view::npos || sp1 == 0 || sp2 == std::string_view::npos || sp2 == sp1 + 1 ||
        req_line.find(' ', sp2 + 1) != std::string_view::npos) {
        err_status = 400;
        err_msg = "Malformed HTTP request line";
        return false;
    }
    std::string_view method_sv = req_line.substr(0, sp1);
    std::string_view path_sv   = req_line.substr(sp1 + 1, sp2 - (sp1 + 1));
    std::string_view ver_sv    = req_line.substr(sp2 + 1);
    for (unsigned char c : method_sv) {
        if (!is_valid_http_token_char(c)) {
            err_status = 400;
            err_msg = "Invalid HTTP method";
            return false;
        }
    }
    for (unsigned char c : path_sv) {
        if (c <= 0x20u || c == 0x7Fu) {
            err_status = 400;
            err_msg = "Invalid HTTP request target";
            return false;
        }
    }
    if (ver_sv != "HTTP/1.1" && ver_sv != "HTTP/1.0") {
        err_status = 400;
        err_msg = "Unsupported or invalid HTTP version";
        return false;
    }
    const bool is_http11 = (ver_sv == "HTTP/1.1");
    method.assign(method_sv.data(), method_sv.size());
    path.assign(path_sv.data(), path_sv.size());

    bool has_content_len = false;
    bool has_transfer_enc = false;
    size_t content_len = 0;
    bool chunked = false;
    bool expect_100 = false;
    bool saw_conn_close = false;
    bool saw_conn_keep_alive = false;

    if (first_nl != std::string_view::npos) {
        size_t pos = first_nl + 2;
        while (pos < hdrs.size()) {
            size_t nl = hdrs.find("\r\n", pos);
            std::string_view line = (nl == std::string_view::npos)
                ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
            // Reject bare CR or bare LF inside header lines (blocks HTTP request smuggling!)
            if (line.find('\r') != std::string_view::npos || line.find('\n') != std::string_view::npos) {
                err_status = 400;
                err_msg = "Bare CR or LF in HTTP header";
                return false;
            }
            size_t colon = line.find(':');
            if (colon == std::string_view::npos || colon == 0) {
                err_status = 400;
                err_msg = "Malformed HTTP header line";
                return false;
            }
            // Reject OWS or invalid token characters in header field-name (RFC 9110 §5.1 / §5.6.2)
            std::string_view raw_name = line.substr(0, colon);
            for (unsigned char c : raw_name) {
                if (!is_valid_http_token_char(c)) {
                    err_status = 400;
                    err_msg = "Invalid HTTP header name";
                    return false;
                }
            }
            std::string name = to_lower_ascii(std::string(raw_name));
            std::string val  = trim_ows(line.substr(colon + 1));
            if (name == "content-length") {
                size_t parsed_cl = 0;
                if (!parse_strict_u64_dec(val, parsed_cl)) {
                    err_status = 400;
                    err_msg = "Invalid Content-Length header";
                    return false;
                }
                if (has_content_len && parsed_cl != content_len) {
                    err_status = 400;
                    err_msg = "Conflicting Content-Length headers";
                    return false;
                }
                if (parsed_cl > MAX_BODY_BYTES) {
                    err_status = 413;
                    err_msg = "Request body too large";
                    return false;
                }
                has_content_len = true;
                content_len = parsed_cl;
            } else if (name == "transfer-encoding") {
                if (!is_http11) {
                    err_status = 400;
                    err_msg = "Transfer-Encoding is not permitted in HTTP/1.0";
                    return false;
                }
                if (has_transfer_enc || to_lower_ascii(val) != "chunked") {
                    err_status = 400;
                    err_msg = "Unsupported or invalid Transfer-Encoding header";
                    return false;
                }
                has_transfer_enc = true;
                chunked = true;
            } else if (name == "expect") {
                if (to_lower_ascii(val) == "100-continue") {
                    expect_100 = true;
                } else {
                    err_status = 417;
                    err_msg = "Unsupported Expect header";
                    return false;
                }
            } else if (name == "connection") {
                std::string lv = to_lower_ascii(val);
                size_t tok_start = 0;
                while (tok_start <= lv.size()) {
                    size_t comma = lv.find(',', tok_start);
                    std::string_view part = (comma == std::string::npos)
                        ? std::string_view(lv).substr(tok_start)
                        : std::string_view(lv).substr(tok_start, comma - tok_start);
                    std::string tok = trim_ows(part);
                    if (tok == "close") saw_conn_close = true;
                    else if (tok == "keep-alive") saw_conn_keep_alive = true;
                    if (comma == std::string::npos) break;
                    tok_start = comma + 1;
                }
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 2;
        }
        if (has_transfer_enc && has_content_len) {
            err_status = 400;
            err_msg = "Conflicting Transfer-Encoding and Content-Length headers";
            return false;
        }
    }
    client_keep_alive = is_http11 ? !saw_conn_close : (saw_conn_keep_alive && !saw_conn_close);

    const size_t body_start = hdr_end + 4;
    const size_t initial_body = buf.size() - body_start;
    if (expect_100 && is_http11) {
        const bool need_more = chunked ? (initial_body == 0) : (initial_body < content_len);
        if (need_more && !send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }

    if (chunked) {
        std::string raw(buf.data() + body_start, initial_body);
        buf.clear();
        buf.shrink_to_fit();
        body.clear();
        size_t pos = 0;
        while (true) {
            size_t line_end = std::string::npos;
            while ((line_end = raw.find("\r\n", pos)) == std::string::npos) {
                if (raw.size() - pos > 4096) {
                    err_status = 400;
                    err_msg = "Malformed chunk header";
                    return false;
                }
                ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_deadline, timed_out);
                if (n <= 0) {
                    if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                    return false;
                }
                raw.append(tmp.data(), static_cast<size_t>(n));
            }
            size_t chunk_sz = 0;
            if (!parse_strict_chunk_hex(std::string_view(raw.data() + pos, line_end - pos), chunk_sz)) {
                err_status = 400;
                err_msg = "Invalid chunk size";
                return false;
            }
            pos = line_end + 2;
            if (chunk_sz == 0) {
                // Drain optional trailer headers and terminating CRLF so macOS closes with clean TCP FIN (not RST)
                size_t trailer_bytes = 0;
                while (true) {
                    size_t tl_end = std::string::npos;
                    while ((tl_end = raw.find("\r\n", pos)) == std::string::npos) {
                        if (trailer_bytes + (raw.size() - pos) > MAX_TRAILER_BYTES) {
                            err_status = 400;
                            err_msg = "Chunked trailer too large";
                            return false;
                        }
                        ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_deadline, timed_out);
                        if (n <= 0) {
                            if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                            return false;
                        }
                        raw.append(tmp.data(), static_cast<size_t>(n));
                    }
                    if (tl_end == pos) {
                        pos += 2; // Final empty line "\r\n"
                        break;
                    }
                    // Strictly validate chunked trailer field syntax (reject bare CR/LF/CTLs & malformed headers)
                    std::string_view tline(raw.data() + pos, tl_end - pos);
                    size_t tcolon = tline.find(':');
                    if (tcolon == std::string_view::npos || tcolon == 0) {
                        err_status = 400;
                        err_msg = "Malformed chunked trailer header";
                        return false;
                    }
                    for (unsigned char c : tline.substr(0, tcolon)) {
                        if (!is_valid_http_token_char(c)) {
                            err_status = 400;
                            err_msg = "Invalid chunked trailer header name";
                            return false;
                        }
                    }
                    for (unsigned char c : tline.substr(tcolon + 1)) {
                        if ((c < 0x20u && c != '\t') || c == 0x7Fu) {
                            err_status = 400;
                            err_msg = "Invalid control character in chunked trailer";
                            return false;
                        }
                    }
                    trailer_bytes += (tl_end - pos) + 2;
                    if (trailer_bytes > MAX_TRAILER_BYTES) {
                        err_status = 400;
                        err_msg = "Chunked trailer too large";
                        return false;
                    }
                    pos = tl_end + 2;
                }
                return true;
            }
            if (chunk_sz > MAX_BODY_BYTES || body.size() > MAX_BODY_BYTES - chunk_sz) {
                err_status = 413;
                err_msg = "Chunked request body too large";
                return false;
            }
            // Stream chunk payload directly into `body` so `raw` never duplicates up to 64 MiB!
            const size_t avail_data = std::min(chunk_sz, raw.size() - pos);
            if (avail_data > 0) {
                body.append(raw, pos, avail_data);
                pos += avail_data;
            }
            size_t rem_data = chunk_sz - avail_data;
            if (rem_data > 0) {
                raw.clear();
                pos = 0;
                while (rem_data > 0) {
                    const size_t want = std::min(tmp.size(), rem_data);
                    ssize_t n = recv_some_interruptible(fd, tmp.data(), want, body_deadline, timed_out);
                    if (n <= 0) {
                        if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                        return false;
                    }
                    body.append(tmp.data(), static_cast<size_t>(n));
                    rem_data -= static_cast<size_t>(n);
                }
            }
            while (raw.size() - pos < 2) {
                ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_deadline, timed_out);
                if (n <= 0) {
                    if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                    return false;
                }
                raw.append(tmp.data(), static_cast<size_t>(n));
            }
            if (raw[pos] != '\r' || raw[pos + 1] != '\n') {
                err_status = 400;
                err_msg = "Missing CRLF after chunk payload";
                return false;
            }
            pos += 2;
            if (pos >= 65536) {
                raw.erase(0, pos);
                pos = 0;
            }
        }
    }

    if (content_len > MAX_BODY_BYTES) {
        err_status = 413;
        err_msg = "Request body too large";
        return false;
    }
    if (content_len > 0) {
        // Cap upfront reservation to 256 KiB before bytes arrive (prevents 32x64 MiB header-only RAM DoS!)
        body.reserve(std::min<size_t>(content_len, 262144u));
        const size_t copy_n = std::min(initial_body, content_len);
        body.assign(buf.data() + body_start, copy_n);
    }
    buf.clear();
    buf.shrink_to_fit();
    while (body.size() < content_len) {
        const size_t want = std::min(tmp.size(), content_len - body.size());
        ssize_t n = recv_some_interruptible(fd, tmp.data(), want, body_deadline, timed_out);
        if (n <= 0) {
            if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
            return false;
        }
        body.append(tmp.data(), static_cast<size_t>(n));
    }
    if (body.size() > content_len) body.resize(content_len);
    return true;
}

bool is_eos(int tok, const std::vector<int>& eos_ids) {
    for (int e : eos_ids) if (tok == e) return true;
    return false;
}

// Tool parameter schema type map: tool_name -> (param_name -> "string" | "nullable_string" | "any" | concrete JSON type)
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

std::string classify_schema_param_type(const Json& pv) {
    if (!pv.is_object()) return "any";
    if (pv.contains("type")) {
        const Json& jt = pv["type"];
        if (jt.is_string()) return jt.as_string();
        if (jt.is_array()) {
            bool has_str = false, has_null = false, has_other = false;
            for (const auto& el : jt.as_array()) {
                if (!el.is_string()) { has_other = true; continue; }
                const auto& ts = el.as_string();
                if (ts == "string") has_str = true;
                else if (ts == "null") has_null = true;
                else has_other = true;
            }
            if (!has_other) {
                if (has_str && has_null) return "nullable_string";
                if (has_str) return "string";
                if (has_null) return "null";
            }
            return "any";
        }
    }
    auto inspect_union = [&](const char* key, bool& found) -> std::string {
        if (!pv.contains(key) || !pv[key].is_array()) return "";
        found = true;
        bool has_str = false, has_null = false, has_other = false;
        for (const auto& sub : pv[key].as_array()) {
            std::string st = classify_schema_param_type(sub);
            if (st == "string") has_str = true;
            else if (st == "nullable_string") { has_str = true; has_null = true; }
            else if (st == "null") has_null = true;
            else has_other = true;
        }
        if (!has_other) {
            if (has_str && has_null) return "nullable_string";
            if (has_str) return "string";
            if (has_null) return "null";
        }
        return "any";
    };
    bool found_union = false;
    std::string u = inspect_union("anyOf", found_union);
    if (found_union) return u;
    u = inspect_union("oneOf", found_union);
    if (found_union) return u;
    if (pv.contains("allOf") || pv.contains("$ref")) return "any";
    if (pv.contains("enum") && pv["enum"].is_array()) {
        bool has_str = false, has_null = false, has_other = false;
        for (const auto& ev : pv["enum"].as_array()) {
            if (ev.is_string()) has_str = true;
            else if (ev.is_null()) has_null = true;
            else has_other = true;
        }
        if (!has_other) {
            if (has_str && has_null) return "nullable_string";
            if (has_str) return "string";
            if (has_null) return "null";
        }
        return "any";
    }
    if (pv.contains("const")) {
        if (pv["const"].is_string()) return "string";
        if (pv["const"].is_null()) return "null";
        return "any";
    }
    // Untyped JSON Schema property (no type/anyOf/oneOf/$ref/enum) -> parse valid JSON literals instead of forcing string
    return "any";
}

ToolSchemaMap extract_tool_schemas(const Json& req) {
    ToolSchemaMap out;
    if (!req.contains("tools") || !req["tools"].is_array()) return out;
    for (const auto& t : req["tools"].as_array()) {
        if (!t.is_object()) continue;
        const Json& fn = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
        if (!fn.contains("name") || !fn["name"].is_string()) continue;
        std::string name = fn["name"].as_string();
        const Json& params = fn.contains("parameters") ? fn["parameters"]
                           : (fn.contains("input_schema") ? fn["input_schema"] : fn);
        if (params.is_object() && params.contains("properties") && params["properties"].is_object()) {
            for (const auto& [pk, pv] : params["properties"].as_object()) {
                out[name][pk] = classify_schema_param_type(pv);
            }
        }
    }
    return out;
}

// Find the real closing </parameter> tag within [from, limit) (avoiding premature match if value contains literal "</parameter>")
size_t find_parameter_close(const std::string& body, size_t from, size_t limit) {
    size_t first_hit = std::string::npos;
    size_t search = from;
    while (search < limit) {
        size_t pos = body.find("</parameter>", search);
        if (pos == std::string::npos || pos + 12 > limit) return first_hit;
        if (first_hit == std::string::npos) first_hit = pos;
        size_t after = pos + 12;
        while (after < limit && (body[after] == ' ' || body[after] == '\t' || body[after] == '\n' || body[after] == '\r')) {
            ++after;
        }
        if (after >= limit ||
            (after + 11 <= limit && body.compare(after, 11, "<parameter=") == 0) ||
            (after + 11 <= body.size() && body.compare(after, 11, "</function>") == 0)) {
            return pos;
        }
        search = pos + 12;
    }
    return first_hit;
}

// Parse Qwen XML tool call block:
//   <function=NAME>\n<parameter=K1>\nV1\n</parameter>\n...</function>
// Also accepts JSON fallback: {"name": "...", "arguments": {...}}
// Strictly rejects truncated/unclosed <function> or <parameter> tags so partial tool calls are never emitted as valid!
bool parse_qwen_tool_call(const std::string& body, const ToolSchemaMap& schemas,
                          std::string& out_name, std::string& out_args_json) {
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t fn_end = body.find('>', fn_pos + 10);
        if (fn_end == std::string::npos) return false;
        size_t fn_close = body.rfind("</function>");
        if (fn_close == std::string::npos || fn_close <= fn_end) return false;

        out_name = body.substr(fn_pos + 10, fn_end - (fn_pos + 10));
        while (!out_name.empty() && std::isspace(static_cast<unsigned char>(out_name.back()))) out_name.pop_back();
        while (!out_name.empty() && std::isspace(static_cast<unsigned char>(out_name.front()))) out_name.erase(out_name.begin());
        if (out_name.empty()) return false;

        Json::Object args_obj;
        auto sit = schemas.find(out_name);
        size_t p = fn_end + 1;
        while (p < fn_close) {
            size_t ps = body.find("<parameter=", p);
            if (ps == std::string::npos || ps >= fn_close) break;
            size_t pe = body.find('>', ps + 11);
            if (pe == std::string::npos || pe >= fn_close) return false;
            std::string pname = body.substr(ps + 11, pe - (ps + 11));
            while (!pname.empty() && std::isspace(static_cast<unsigned char>(pname.back()))) pname.pop_back();
            while (!pname.empty() && std::isspace(static_cast<unsigned char>(pname.front()))) pname.erase(pname.begin());
            if (pname.empty()) return false;

            size_t vend = find_parameter_close(body, pe + 1, fn_close);
            if (vend == std::string::npos || vend >= fn_close) return false;
            std::string raw_val = body.substr(pe + 1, vend - (pe + 1));
            if (!raw_val.empty() && raw_val.front() == '\r') raw_val.erase(raw_val.begin());
            if (!raw_val.empty() && raw_val.front() == '\n') raw_val.erase(raw_val.begin());
            if (!raw_val.empty() && raw_val.back() == '\n') raw_val.pop_back();
            if (!raw_val.empty() && raw_val.back() == '\r') raw_val.pop_back();

            std::string expected_type = "string";
            if (sit != schemas.end()) {
                auto pit = sit->second.find(pname);
                if (pit != sit->second.end()) expected_type = pit->second;
            }

            if (expected_type == "nullable_string") {
                if (raw_val == "null") args_obj[pname] = nullptr;
                else args_obj[pname] = raw_val;
            } else if (expected_type != "string") {
                try {
                    args_obj[pname] = parse_json(raw_val);
                } catch (...) {
                    args_obj[pname] = raw_val;
                }
            } else {
                args_obj[pname] = raw_val;
            }
            p = vend + 12;
        }
        out_args_json = Json(std::move(args_obj)).dump();
        return true;
    }

    // JSON fallback: {"name": "...", "arguments": {...}}
    try {
        Json j = parse_json(body);
        if (j.is_object() && j.contains("name") && j["name"].is_string() && !j["name"].as_string().empty()) {
            out_name = j["name"].as_string();
            const Json* arg_field = nullptr;
            if (j.contains("arguments")) arg_field = &j["arguments"];
            else if (j.contains("args")) arg_field = &j["args"];
            if (!arg_field || arg_field->is_null()) {
                out_args_json = "{}";
                return true;
            }
            if (arg_field->is_object()) {
                out_args_json = arg_field->dump();
                return true;
            }
            if (arg_field->is_string()) {
                const std::string& s = arg_field->as_string();
                if (s.empty()) {
                    out_args_json = "{}";
                    return true;
                }
                Json parsed_args = parse_json(s);
                if (!parsed_args.is_object()) return false;
                out_args_json = parsed_args.dump();
                return true;
            }
            return false;
        }
    } catch (...) {}
    return false;
}

// Parse native Gemma 4 tool call payload inside <|tool_call>...<tool_call|>:
//   call:FN_NAME{arg1:<|"|>str value<|"|>,arg2:42,arg3:true,arg4:[<|"|>a<|"|>,1],arg5:{k:<|"|>v<|"|>}}
// Also falls back to parse_qwen_tool_call() for JSON-style tool payloads.
bool parse_gemma4_tool_call(const std::string& body, const ToolSchemaMap& schemas,
                            std::string& out_name, std::string& out_args_json) {
    const std::string& s = body;
    size_t i = 0;
    const size_t n = s.size();
    auto skip_ws = [&]() {
        while (i < n && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    };
    skip_ws();
    if (s.compare(i, 5, "call:") == 0) {
        i += 5;
        skip_ws();
    }
    size_t brace = s.find('{', i);
    if (brace == std::string::npos) {
        return parse_qwen_tool_call(body, schemas, out_name, out_args_json);
    }
    std::string name = s.substr(i, brace - i);
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back()))) name.pop_back();
    if (name.empty() || name.find_first_of("\"{}[]<>\n\r") != std::string::npos) {
        return parse_qwen_tool_call(body, schemas, out_name, out_args_json);
    }
    i = brace;

    static constexpr const char* kG4Q = "<|\"|>";
    static constexpr size_t kG4QLen = 5;

    auto parse_g4_string = [&](std::string& out) -> bool {
        if (i + kG4QLen <= n && s.compare(i, kG4QLen, kG4Q) == 0) {
            i += kG4QLen;
            size_t end = s.find(kG4Q, i);
            if (end == std::string::npos) return false;
            out = s.substr(i, end - i);
            i = end + kG4QLen;
            return true;
        }
        if (i < n && s[i] == '"') {
            ++i;
            out.clear();
            while (i < n) {
                char c = s[i++];
                if (c == '"') return true;
                if (c == '\\' && i < n) {
                    char esc = s[i++];
                    switch (esc) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        default: out.push_back(esc); break;
                    }
                } else {
                    out.push_back(c);
                }
            }
            return false;
        }
        return false;
    };

    std::function<bool(Json&, int)> parse_val = [&](Json& out_v, int depth) -> bool {
        if (depth > 32) return false;
        skip_ws();
        if (i >= n) return false;
        if ((i + kG4QLen <= n && s.compare(i, kG4QLen, kG4Q) == 0) || s[i] == '"') {
            std::string sv;
            if (!parse_g4_string(sv)) return false;
            out_v = Json(std::move(sv));
            return true;
        }
        if (s[i] == '{') {
            ++i;
            Json::Object obj;
            skip_ws();
            if (i < n && s[i] == '}') {
                ++i;
                out_v = Json(std::move(obj));
                return true;
            }
            while (i < n) {
                skip_ws();
                std::string key;
                if ((i + kG4QLen <= n && s.compare(i, kG4QLen, kG4Q) == 0) || s[i] == '"') {
                    if (!parse_g4_string(key)) return false;
                } else {
                    size_t ks = i;
                    while (i < n && s[i] != ':' && s[i] != '}' && s[i] != ',' &&
                           !std::isspace(static_cast<unsigned char>(s[i]))) {
                        ++i;
                    }
                    key = s.substr(ks, i - ks);
                    if (key.empty()) return false;
                }
                skip_ws();
                if (i >= n || s[i] != ':') return false;
                ++i;
                Json val;
                if (!parse_val(val, depth + 1)) return false;
                obj[std::move(key)] = std::move(val);
                skip_ws();
                if (i < n && s[i] == ',') {
                    ++i;
                    skip_ws();
                    if (i < n && s[i] == '}') {
                        ++i;
                        out_v = Json(std::move(obj));
                        return true;
                    }
                    continue;
                }
                if (i < n && s[i] == '}') {
                    ++i;
                    out_v = Json(std::move(obj));
                    return true;
                }
                return false;
            }
            return false;
        }
        if (s[i] == '[') {
            ++i;
            Json::Array arr;
            skip_ws();
            if (i < n && s[i] == ']') {
                ++i;
                out_v = Json(std::move(arr));
                return true;
            }
            while (i < n) {
                Json elem;
                if (!parse_val(elem, depth + 1)) return false;
                arr.push_back(std::move(elem));
                skip_ws();
                if (i < n && s[i] == ',') {
                    ++i;
                    skip_ws();
                    if (i < n && s[i] == ']') {
                        ++i;
                        out_v = Json(std::move(arr));
                        return true;
                    }
                    continue;
                }
                if (i < n && s[i] == ']') {
                    ++i;
                    out_v = Json(std::move(arr));
                    return true;
                }
                return false;
            }
            return false;
        }
        if (s.compare(i, 4, "true") == 0 && (i + 4 == n || s[i + 4] == ',' || s[i + 4] == '}' || s[i + 4] == ']' || std::isspace(static_cast<unsigned char>(s[i + 4])))) {
            i += 4;
            out_v = Json(true);
            return true;
        }
        if (s.compare(i, 5, "false") == 0 && (i + 5 == n || s[i + 5] == ',' || s[i + 5] == '}' || s[i + 5] == ']' || std::isspace(static_cast<unsigned char>(s[i + 5])))) {
            i += 5;
            out_v = Json(false);
            return true;
        }
        if (s.compare(i, 4, "null") == 0 && (i + 4 == n || s[i + 4] == ',' || s[i + 4] == '}' || s[i + 4] == ']' || std::isspace(static_cast<unsigned char>(s[i + 4])))) {
            i += 4;
            out_v = Json(nullptr);
            return true;
        }
        size_t ns = i;
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' && !std::isspace(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
        std::string tok = s.substr(ns, i - ns);
        if (tok.empty()) return false;
        try {
            out_v = parse_json(tok);
            return true;
        } catch (...) {
            out_v = Json(std::move(tok));
            return true;
        }
    };

    Json parsed_args;
    if (!parse_val(parsed_args, 0) || !parsed_args.is_object()) {
        return parse_qwen_tool_call(body, schemas, out_name, out_args_json);
    }
    out_name = std::move(name);
    out_args_json = parsed_args.dump();
    return true;
}

// Check longest suffix of `s` that is a prefix of `tag` (so we never leak partial XML tags / stop seqs while streaming)
size_t partial_tag_overlap(const std::string& s, std::string_view tag) {
    size_t tlen = tag.size();
    if (tlen <= 1 || s.empty()) return 0;
    size_t max_k = std::min(s.size(), tlen - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (s.compare(s.size() - k, k, tag.data(), k) == 0) return k;
    }
    return 0;
}

// Drain all complete, RFC 3629-valid UTF-8 code points from `buf` into `out`.
void drain_valid_utf8(std::string& buf, std::string& out, bool flush_all) {
    static constexpr const char kRepl[4] = "\xEF\xBF\xBD";
    const size_t n = buf.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(buf[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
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
            out.append(kRepl, 3);
            ++i;
            continue;
        }

        const size_t avail = std::min(need, n - i);
        size_t bad_at = 0;
        for (size_t k = 1; k < avail; ++k) {
            const unsigned char bk = static_cast<unsigned char>(buf[i + k]);
            const unsigned char lo = (k == 1) ? b1_lo : 0x80u;
            const unsigned char hi = (k == 1) ? b1_hi : 0xBFu;
            if (bk < lo || bk > hi) {
                bad_at = k;
                break;
            }
        }
        if (bad_at > 0) {
            out.append(kRepl, 3);
            i += bad_at;
            continue;
        }
        if (avail < need) {
            if (flush_all) {
                out.append(kRepl, 3);
                i = n;
            }
            break;
        }
        out.append(buf, i, need);
        i += need;
    }
    if (i == n) buf.clear();
    else if (i > 0) buf.erase(0, i);
}

std::string sanitize_utf8(const std::string& s) {
    std::string copy = s;
    std::string out;
    out.reserve(s.size());
    drain_valid_utf8(copy, out, true);
    return out;
}

struct ImageUrlKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    size_t len = 0;
    bool cacheable = false;
};

ImageUrlKey compute_image_url_key(const std::string& url) {
    ImageUrlKey k{};
    // Only cache immutable data: URIs (never cache local file paths which may change on disk!)
    if (url.rfind("data:", 0) != 0) return k;
    k.cacheable = true;
    k.len = url.size();
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(url.size());
    const unsigned char* p = reinterpret_cast<const unsigned char*>(url.data());
    const size_t n = url.size();
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h1 ^= w;
        h1 *= 1099511628211ull;
        h1 ^= (h1 >> 29);
        h2 ^= (w + 0x9E3779B97F4A7C15ull);
        h2 *= 0x94D049BB133111EBull;
        h2 ^= (h2 >> 31);
        i += 8;
    }
    while (i < n) {
        h1 ^= p[i];
        h1 *= 1099511628211ull;
        h2 ^= static_cast<uint64_t>(p[i]) + 0x517CC1B727220A95ull;
        h2 *= 0xBF58476D1CE4E5B9ull;
        ++i;
    }
    k.h1 = h1;
    k.h2 = h2;
    return k;
}

struct ServerState {
    struct ImageMetaEntry {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        size_t url_len = 0;
        uint64_t content_hash = 0;
        int num_tokens = 0;
        uint64_t lru_tick = 0;
    };
    struct ImageEmbedEntry {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        size_t url_len = 0;
        EncodedImage img;
        size_t est_bytes = 0;
        uint64_t lru_tick = 0;
    };

    Model* model_ptr = nullptr;
    const Tokenizer* tok_ptr = nullptr;
    std::unique_ptr<Model> owned_model;
    std::unique_ptr<Tokenizer> owned_tok;
    const ServerConfig& cfg;
    bool multi_model = false;
    std::vector<ModelCatalogEntry> catalog;
    ModelLoaderFn model_loader;
    mutable std::shared_mutex model_rw_mtx; // Strict lock order: ALWAYS infer_mtx -> model_rw_mtx (never reverse!)
    std::string model_id;
    std::string active_arch;
    int active_max_seq = 0;
    PrefixCacheManager disk_cache;
    std::mutex infer_mtx;
    std::mutex tok_cache_mtx;
    std::vector<Tokenizer::PrefixCacheEntry> tok_cache;
    uint64_t tok_cache_tick = 0;
    std::mutex img_cache_mtx;
    std::vector<ImageMetaEntry> img_meta_cache;
    std::vector<ImageEmbedEntry> img_embed_cache;
    size_t img_embed_cache_bytes = 0;
    uint64_t img_cache_tick = 0;
    std::vector<int> state_tokens;
    std::vector<uint64_t> state_image_hashes;
    std::atomic<int> active_conns{0};
    std::atomic<int> urgent_requests{0};
    std::atomic<int> cached_position{0};
    std::atomic<int64_t> last_req_ns{0};
    std::atomic<int64_t> last_req_end_ns{0};
    std::atomic<uint64_t> req_seq{0};
    uint64_t server_epoch = 0;

    Model& m() { return *model_ptr; }
    const Model& m() const { return *model_ptr; }
    const Tokenizer& t() const { return *tok_ptr; }

    ServerState(Model& mod, const Tokenizer& tk, const ServerConfig& c, std::string mid)
        : model_ptr(&mod), tok_ptr(&tk), cfg(c), multi_model(false), model_id(std::move(mid)),
          active_arch(mod.info().arch), active_max_seq(mod.info().max_seq_len),
          disk_cache(c.cache_dir, c.cache_max_bytes) {
        int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        last_req_ns.store(now_ns, std::memory_order_relaxed);
        last_req_end_ns.store(now_ns, std::memory_order_relaxed);
        server_epoch = static_cast<uint64_t>(now_ns) & 0xFFFFFu;
    }

    ServerState(LoadedModelBundle init, const MultiModelServerConfig& c)
        : cfg(c), multi_model(true), catalog(c.catalog), model_loader(c.loader),
          disk_cache(c.cache_dir, c.cache_max_bytes) {
        if (init.model && init.tok) {
            owned_model = std::move(init.model);
            owned_tok = std::move(init.tok);
            model_ptr = owned_model.get();
            tok_ptr = owned_tok.get();
            model_id = !init.model_id.empty() ? std::move(init.model_id)
                                              : (!catalog.empty() ? catalog.front().id : model_ptr->info().model_dir);
            active_arch = model_ptr->info().arch;
            active_max_seq = model_ptr->info().max_seq_len;
        }
        int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        last_req_ns.store(now_ns, std::memory_order_relaxed);
        last_req_end_ns.store(now_ns, std::memory_order_relaxed);
        server_epoch = static_cast<uint64_t>(now_ns) & 0xFFFFFu;
    }

    void clear_model_caches_locked() {
        state_tokens.clear();
        state_image_hashes.clear();
        cached_position.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(tok_cache_mtx);
            tok_cache.clear();
            tok_cache_tick = 0;
        }
        {
            std::lock_guard<std::mutex> lk(img_cache_mtx);
            img_meta_cache.clear();
            img_embed_cache.clear();
            img_embed_cache_bytes = 0;
            img_cache_tick = 0;
        }
    }

    bool resolve_catalog_entry(const std::string& raw_requested, const ModelCatalogEntry*& out_entry) const {
        out_entry = nullptr;
        if (!multi_model) return true;
        if (catalog.empty()) return false;
        std::string q = trim_ows(raw_requested);
        if (q.empty()) {
            std::shared_lock<std::shared_mutex> rlk(model_rw_mtx);
            if (!model_id.empty()) {
                for (const auto& e : catalog) {
                    if (e.id == model_id) { out_entry = &e; return true; }
                }
            }
            out_entry = &catalog.front();
            return true;
        }
        // Strip optional leading provider namespace like "rawmetal/<model-id>"
        std::string q_stripped = q;
        if (to_lower_ascii(q_stripped).rfind("rawmetal/", 0) == 0) {
            q_stripped = q_stripped.substr(9);
        }
        // 1) Exact match on id or alias
        for (const auto& e : catalog) {
            if (e.id == q || e.id == q_stripped) { out_entry = &e; return true; }
            for (const auto& al : e.aliases) {
                if (al == q || al == q_stripped) { out_entry = &e; return true; }
            }
        }
        // 2) Case-insensitive match on id, alias, or spec
        const std::string ql = to_lower_ascii(q);
        const std::string qsl = to_lower_ascii(q_stripped);
        for (const auto& e : catalog) {
            const std::string el = to_lower_ascii(e.id);
            if (el == ql || el == qsl || to_lower_ascii(e.spec) == ql) {
                out_entry = &e;
                return true;
            }
            for (const auto& al : e.aliases) {
                const std::string all = to_lower_ascii(al);
                if (all == ql || all == qsl) { out_entry = &e; return true; }
            }
        }
        // 3) Single-entry catalog preserves single-model fallback behavior
        if (catalog.size() == 1) {
            out_entry = &catalog.front();
            return true;
        }
        return false;
    }

    std::string available_models_hint() const {
        std::string s;
        for (size_t i = 0; i < catalog.size(); ++i) {
            if (i) s += ", ";
            s += catalog[i].id;
        }
        return s;
    }

    bool lookup_image_meta(const ImageUrlKey& k, uint64_t& out_hash, int& out_num_tokens) {
        if (!k.cacheable) return false;
        std::lock_guard<std::mutex> lk(img_cache_mtx);
        for (auto& e : img_meta_cache) {
            if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                e.lru_tick = ++img_cache_tick;
                out_hash = e.content_hash;
                out_num_tokens = e.num_tokens;
                return true;
            }
        }
        return false;
    }

    bool lookup_image_embed(const ImageUrlKey& k, EncodedImage& out_img) {
        if (!k.cacheable) return false;
        std::lock_guard<std::mutex> lk(img_cache_mtx);
        for (auto& e : img_embed_cache) {
            if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                e.lru_tick = ++img_cache_tick;
                out_img = e.img;
                return true;
            }
        }
        return false;
    }

    void store_image_cache(const ImageUrlKey& k, const EncodedImage& img) {
        if (!k.cacheable) return;
        constexpr size_t kMaxMetaEntries = 256;
        constexpr size_t kMaxEmbedEntries = 4;
        constexpr size_t kMaxEmbedBytes = 64ull * 1024ull * 1024ull;
        const size_t est_bytes = img.embeddings_size() * sizeof(float);

        std::lock_guard<std::mutex> lk(img_cache_mtx);
        const uint64_t tick = ++img_cache_tick;

        // 1) Lightweight metadata entry (always cached so multi-turn followups never re-run GPU ViT!)
        bool found_meta = false;
        for (auto& e : img_meta_cache) {
            if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                e.content_hash = img.content_hash;
                e.num_tokens = img.num_tokens();
                e.lru_tick = tick;
                found_meta = true;
                break;
            }
        }
        if (!found_meta) {
            ImageMetaEntry me{k.h1, k.h2, k.len, img.content_hash, img.num_tokens(), tick};
            if (img_meta_cache.size() >= kMaxMetaEntries) {
                auto victim = std::min_element(img_meta_cache.begin(), img_meta_cache.end(),
                                               [](const ImageMetaEntry& a, const ImageMetaEntry& b) {
                                                   return a.lru_tick < b.lru_tick;
                                               });
                *victim = me;
            } else {
                img_meta_cache.push_back(me);
            }
        }

        // 2) Bounded embedding cache (accelerates count_tokens -> /v1/messages & branch forks without OOM)
        if (est_bytes > 0 && est_bytes <= kMaxEmbedBytes) {
            for (auto& e : img_embed_cache) {
                if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                    e.lru_tick = tick;
                    return;
                }
            }
            while (!img_embed_cache.empty() &&
                   (img_embed_cache.size() >= kMaxEmbedEntries ||
                    img_embed_cache_bytes + est_bytes > kMaxEmbedBytes)) {
                auto victim = std::min_element(img_embed_cache.begin(), img_embed_cache.end(),
                                               [](const ImageEmbedEntry& a, const ImageEmbedEntry& b) {
                                                   return a.lru_tick < b.lru_tick;
                                               });
                img_embed_cache_bytes = (img_embed_cache_bytes >= victim->est_bytes)
                    ? (img_embed_cache_bytes - victim->est_bytes) : 0;
                img_embed_cache.erase(victim);
            }
            img_embed_cache.push_back(ImageEmbedEntry{k.h1, k.h2, k.len, img, est_bytes, tick});
            img_embed_cache_bytes += est_bytes;
        }
    }
};

std::string normalize_effort_string(std::string s) {
    s = to_lower_ascii(trim_ows(s));
    if (s.empty() || s == "off") return "none";
    return s;
}

std::vector<int> encode_chat_cached(
    ServerState& st,
    const std::vector<ChatMessage>& msgs,
    bool add_gen_prompt,
    const std::string& effort,
    const std::vector<std::string>& tools_json,
    size_t* out_sys_prefix_len,
    bool system_before_tools,
    std::vector<size_t>* out_cache_breakpoints,
    const std::vector<size_t>& tool_breakpoint_indices
) {
    std::lock_guard<std::mutex> lk(st.tok_cache_mtx);
    return st.t().encode_chat_template_cached(
        msgs, add_gen_prompt, effort, tools_json,
        out_sys_prefix_len, system_before_tools,
        out_cache_breakpoints, tool_breakpoint_indices,
        st.tok_cache, st.tok_cache_tick);
}

// Precondition: caller MUST already hold st.infer_mtx!
// Strict lock order: infer_mtx -> unique_lock(model_rw_mtx).
bool swap_model_under_infer_lock(ServerState& st, const ModelCatalogEntry& target, std::string& err_msg) {
    if (!st.multi_model) return true;
    if (st.model_ptr != nullptr && st.model_id == target.id) return true;
    if (!st.model_loader) {
        err_msg = "Server has no model loader configured";
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();
    // Persist current model's prefix state to SSD cache before unloading so switching back is near-instant!
    if (st.model_ptr != nullptr && st.disk_cache.enabled() &&
        static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens &&
        static_cast<int>(st.state_tokens.size()) == st.m().position()) {
        try {
            st.disk_cache.save(st.m(), st.state_tokens, st.state_image_hashes,
                               /*min_advance_tokens=*/512, /*skip_if_busy=*/false);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[rawmetal] swap-out disk cache save failed: %s\n", ex.what());
        } catch (...) {}
    }

    std::unique_lock<std::shared_mutex> wlk(st.model_rw_mtx);
    if (st.model_ptr != nullptr && st.model_id == target.id) return true;

    const std::string prev_id = st.model_id;
    if (st.model_ptr != nullptr) {
        try { st.m().wait_pending_save(); } catch (...) {}
        st.clear_model_caches_locked();
        st.model_ptr = nullptr;
        st.tok_ptr = nullptr;
        st.owned_model.reset();
        st.owned_tok.reset();
        st.model_id.clear();
        st.active_arch.clear();
        st.active_max_seq = 0;
    }

    if (prev_id.empty()) {
        std::fprintf(stderr, "[rawmetal] Loading model on demand: %s (%s)...\n",
                     target.id.c_str(), target.spec.c_str());
    } else {
        std::fprintf(stderr, "[rawmetal] Switching model: %s -> %s (%s)...\n",
                     prev_id.c_str(), target.id.c_str(), target.spec.c_str());
    }
    std::fflush(stderr);

    try {
        LoadedModelBundle bundle = st.model_loader(target);
        if (!bundle.model || !bundle.tok) {
            err_msg = "Model loader returned empty model or tokenizer for " + target.id;
            return false;
        }
        // Pre-fault & wire mmap GPU weights once so first request TTFT is crisp
        bundle.model->forward_greedy(100);
        bundle.model->reset();

        st.owned_model = std::move(bundle.model);
        st.owned_tok = std::move(bundle.tok);
        st.model_ptr = st.owned_model.get();
        st.tok_ptr = st.owned_tok.get();
        st.model_id = target.id;
        st.active_arch = st.model_ptr->info().arch;
        st.active_max_seq = st.model_ptr->info().max_seq_len;

        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[rawmetal] Active model: %s (%s, max_seq=%d) ready in %.1f ms\n",
                     st.model_id.c_str(), st.active_arch.c_str(), st.active_max_seq, ms);
        std::fflush(stderr);
        return true;
    } catch (const std::exception& ex) {
        err_msg = "Failed to load model \"" + target.id + "\": " + ex.what();
        std::fprintf(stderr, "[rawmetal] %s\n", err_msg.c_str());
        std::fflush(stderr);
        return false;
    }
}

bool ensure_model_loaded_before_lock(ServerState& st, const ModelCatalogEntry* target, std::string& err_msg) {
    if (!st.multi_model || target == nullptr) return true;
    {
        std::shared_lock<std::shared_mutex> rlk(st.model_rw_mtx);
        if (st.model_ptr != nullptr && st.model_id == target->id) {
            return true;
        }
    }
    std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
    return swap_model_under_infer_lock(st, *target, err_msg);
}

struct PendingImageRef {
    size_t msg_idx = 0;
    size_t part_idx = 0;
    std::string url;
};

enum class ApiMode { OPENAI_CHAT, OPENAI_COMPLETION, ANTHROPIC_MESSAGES, OPENAI_RESPONSES };

std::string extract_image_url_from_block(const Json& part) {
    if (!part.is_object()) return "";
    std::string ptype = (part.contains("type") && part["type"].is_string())
        ? part["type"].as_string() : "";
    if ((ptype == "image_url" || ptype == "input_image") && part.contains("image_url")) {
        if (part["image_url"].is_string()) return part["image_url"].as_string();
        if (part["image_url"].is_object() &&
            part["image_url"].contains("url") &&
            part["image_url"]["url"].is_string()) {
            return part["image_url"]["url"].as_string();
        }
    } else if (ptype == "image") {
        if (part.contains("source") && part["source"].is_object()) {
            const auto& src = part["source"];
            if (src.contains("type") && src["type"].is_string() &&
                src["type"].as_string() == "base64" &&
                src.contains("data") && src["data"].is_string()) {
                std::string mt = (src.contains("media_type") && src["media_type"].is_string())
                    ? src["media_type"].as_string() : "image/png";
                return "data:" + mt + ";base64," + src["data"].as_string();
            }
            if (src.contains("url") && src["url"].is_string()) {
                return src["url"].as_string();
            }
        } else if (part.contains("data") && part["data"].is_string()) {
            std::string mt = (part.contains("mimeType") && part["mimeType"].is_string())
                ? part["mimeType"].as_string() : "image/png";
            return "data:" + mt + ";base64," + part["data"].as_string();
        } else if (part.contains("image_url") && part["image_url"].is_string()) {
            return part["image_url"].as_string();
        }
    }
    return "";
}

bool has_cache_control_field(const Json& obj) {
    return obj.is_object() && obj.contains("cache_control") && !obj["cache_control"].is_null();
}

// Parse Anthropic /v1/messages (and /v1/messages/count_tokens, /v1/messages/prewarm) request body into canonical ChatMessages + tools.
bool parse_anthropic_messages_payload(
    const Json& req,
    std::vector<ChatMessage>& msgs,
    std::vector<PendingImageRef>& pending_images,
    std::vector<std::string>& tools_json,
    std::vector<size_t>& tool_breakpoint_indices,
    std::string& effort,
    bool& suppress_tools,
    std::string& err_msg,
    bool allow_empty_messages = false
) {
    msgs.clear();
    pending_images.clear();
    tools_json.clear();
    tool_breakpoint_indices.clear();
    effort = "none";
    suppress_tools = false;

    // Thinking / effort config
    bool thinking_explicitly_disabled = false;
    bool thinking_enabled_or_adaptive = false;
    if (req.contains("thinking") && req["thinking"].is_object()) {
        const auto& th = req["thinking"];
        std::string ttype = (th.contains("type") && th["type"].is_string())
            ? to_lower_ascii(trim_ows(th["type"].as_string())) : "";
        if (ttype == "disabled") {
            effort = "none";
            thinking_explicitly_disabled = true;
        } else if (ttype == "enabled") {
            effort = "medium";
            thinking_enabled_or_adaptive = true;
            if (th.contains("budget_tokens") && th["budget_tokens"].is_number()) {
                int64_t bt = th["budget_tokens"].as_int(4096);
                if (bt < 2048) effort = "low";
                else if (bt > 8192) effort = "high";
            }
        } else if (ttype == "adaptive") {
            effort = "medium";
            thinking_enabled_or_adaptive = true;
        }
    }
    if (!thinking_explicitly_disabled) {
        if (thinking_enabled_or_adaptive &&
            req.contains("output_config") && req["output_config"].is_object() &&
            req["output_config"].contains("effort") && req["output_config"]["effort"].is_string()) {
            std::string oc_eff = normalize_effort_string(req["output_config"]["effort"].as_string());
            if (oc_eff != "none") effort = oc_eff;
        } else if (req.contains("effort") && req["effort"].is_string()) {
            effort = normalize_effort_string(req["effort"].as_string());
        } else if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            effort = normalize_effort_string(req["reasoning_effort"].as_string());
        }
    }
    effort = normalize_effort_string(effort);

    // System prompt (string or array of content blocks with optional cache_control)
    if (req.contains("system") && !req["system"].is_null()) {
        const auto& sys = req["system"];
        if (sys.is_string()) {
            if (!sys.as_string().empty()) {
                ChatMessage sm;
                sm.role = "system";
                sm.content = sys.as_string();
                msgs.push_back(std::move(sm));
            }
        } else if (sys.is_array()) {
            for (const auto& blk : sys.as_array()) {
                if (blk.is_string()) {
                    if (!blk.as_string().empty()) {
                        ChatMessage sm;
                        sm.role = "system";
                        sm.content = blk.as_string();
                        msgs.push_back(std::move(sm));
                    }
                } else if (blk.is_object()) {
                    std::string btype = (blk.contains("type") && blk["type"].is_string())
                        ? blk["type"].as_string() : "text";
                    if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                        ChatMessage sm;
                        sm.role = "system";
                        sm.content = blk["text"].as_string();
                        sm.cache_breakpoint = has_cache_control_field(blk);
                        msgs.push_back(std::move(sm));
                    }
                }
            }
        } else {
            err_msg = "system must be a string or array of content blocks";
            return false;
        }
    }

    // tool_choice ("none", "auto", "any", or {"type": "tool", "name": "..."})
    std::string forced_tool_name;
    if (req.contains("tool_choice") && req["tool_choice"].is_object()) {
        const auto& tc = req["tool_choice"];
        std::string ttype = (tc.contains("type") && tc["type"].is_string()) ? tc["type"].as_string() : "";
        if (ttype == "none") {
            suppress_tools = true;
        } else if (ttype == "tool" && tc.contains("name") && tc["name"].is_string()) {
            forced_tool_name = tc["name"].as_string();
        }
    }

    // Tools (preserve wire key insertion order inside input_schema; strip cache_control from serialized JSON)
    if (!suppress_tools && req.contains("tools") && req["tools"].is_array()) {
        struct ParsedTool {
            std::string name;
            std::string json_str;
            bool cc = false;
        };
        std::vector<ParsedTool> parsed_tools;
        for (const auto& t : req["tools"].as_array()) {
            if (!t.is_object()) continue;
            bool t_cc = has_cache_control_field(t);
            if (t.contains("function") && t["function"].is_object()) {
                std::string tname = (t["function"].contains("name") && t["function"]["name"].is_string())
                    ? t["function"]["name"].as_string() : "";
                Json::Object cleaned;
                for (const auto& [k, v] : t.as_object()) {
                    if (k != "cache_control") cleaned[k] = v;
                }
                parsed_tools.push_back(ParsedTool{std::move(tname), Json(std::move(cleaned)).dump(), t_cc});
            } else if (t.contains("name") && t["name"].is_string()) {
                std::string tname = t["name"].as_string();
                Json::Object fn;
                fn["name"] = tname;
                if (t.contains("description") && t["description"].is_string()) {
                    fn["description"] = t["description"].as_string();
                }
                if (t.contains("input_schema")) {
                    fn["parameters"] = t["input_schema"];
                } else if (t.contains("parameters")) {
                    fn["parameters"] = t["parameters"];
                } else {
                    fn["parameters"] = Json::Object{};
                }
                Json::Object wrapped;
                wrapped["type"] = "function";
                wrapped["function"] = std::move(fn);
                parsed_tools.push_back(ParsedTool{std::move(tname), Json(std::move(wrapped)).dump(), t_cc});
            }
        }
        bool filter_forced = false;
        if (!forced_tool_name.empty()) {
            for (const auto& pt : parsed_tools) {
                if (pt.name == forced_tool_name) { filter_forced = true; break; }
            }
        }
        for (auto& pt : parsed_tools) {
            if (filter_forced && pt.name != forced_tool_name) continue;
            tools_json.push_back(std::move(pt.json_str));
            if (pt.cc) tool_breakpoint_indices.push_back(tools_json.size() - 1);
        }
    }

    // Messages
    if (!req.contains("messages") || req["messages"].is_null()) {
        if (allow_empty_messages && (!msgs.empty() || !tools_json.empty())) {
            return true;
        }
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (!req["messages"].is_array()) {
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (req["messages"].as_array().empty()) {
        if (allow_empty_messages && (!msgs.empty() || !tools_json.empty())) {
            return true;
        }
        err_msg = "messages must be a non-empty array";
        return false;
    }

    for (const auto& jm : req["messages"].as_array()) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            err_msg = "each message must be an object with string role";
            return false;
        }
        std::string role = jm["role"].as_string();
        if (role == "developer") role = "system";
        if (role != "user" && role != "assistant" && role != "system") {
            err_msg = "Unsupported message role: " + role;
            return false;
        }
        const bool msg_cc = has_cache_control_field(jm);

        if (!jm.contains("content") || jm["content"].is_null()) {
            ChatMessage cm;
            cm.role = role;
            cm.cache_breakpoint = msg_cc;
            msgs.push_back(std::move(cm));
            continue;
        }
        if (jm["content"].is_string()) {
            ChatMessage cm;
            cm.role = role;
            cm.content = jm["content"].as_string();
            cm.cache_breakpoint = msg_cc;
            msgs.push_back(std::move(cm));
            continue;
        }
        if (!jm["content"].is_array()) {
            err_msg = "message content must be a string or array of content blocks";
            return false;
        }

        if (role == "assistant") {
            ChatMessage cm;
            cm.role = "assistant";
            cm.cache_breakpoint = msg_cc;
            for (const auto& blk : jm["content"].as_array()) {
                if (blk.is_string()) {
                    cm.parts.push_back(ContentPart{false, blk.as_string(), 0, false});
                    continue;
                }
                if (!blk.is_object()) continue;
                const bool b_cc = has_cache_control_field(blk);
                if (b_cc) cm.cache_breakpoint = true;
                std::string btype = (blk.contains("type") && blk["type"].is_string())
                    ? blk["type"].as_string() : "";
                if (btype == "thinking") {
                    std::string th_txt;
                    if (blk.contains("thinking") && blk["thinking"].is_string()) {
                        th_txt = blk["thinking"].as_string();
                    } else if (blk.contains("text") && blk["text"].is_string()) {
                        th_txt = blk["text"].as_string();
                    }
                    if (!th_txt.empty()) {
                        if (!cm.reasoning_content.empty()) cm.reasoning_content += "\n\n";
                        cm.reasoning_content += th_txt;
                    }
                } else if (btype == "redacted_thinking") {
                    continue;
                } else if (btype == "tool_use") {
                    ToolCall tc;
                    if (blk.contains("id") && blk["id"].is_string()) tc.id = blk["id"].as_string();
                    if (blk.contains("name") && blk["name"].is_string()) tc.name = blk["name"].as_string();
                    if (blk.contains("input")) {
                        tc.arguments_json = blk["input"].is_string()
                            ? blk["input"].as_string() : blk["input"].dump();
                    } else {
                        tc.arguments_json = "{}";
                    }
                    cm.tool_calls.push_back(std::move(tc));
                } else if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                    cm.parts.push_back(ContentPart{false, blk["text"].as_string(), 0, b_cc});
                } else {
                    std::string img_url = extract_image_url_from_block(blk);
                    if (!img_url.empty()) {
                        size_t pidx = cm.parts.size();
                        cm.parts.push_back(ContentPart{true, {}, 0, b_cc});
                        pending_images.push_back(PendingImageRef{msgs.size(), pidx, std::move(img_url)});
                    }
                }
            }
            msgs.push_back(std::move(cm));
        } else {
            // User (or mid-conversation system) message: preserve chronological ordering across tool_result & text/image blocks
            ChatMessage user_cm;
            user_cm.role = role;
            std::vector<std::pair<size_t, std::string>> user_imgs;
            bool emitted_any = false;

            auto flush_user_cm = [&]() {
                if (user_cm.parts.empty()) return;
                const size_t u_idx = msgs.size();
                msgs.push_back(std::move(user_cm));
                for (auto& [pidx, url] : user_imgs) {
                    pending_images.push_back(PendingImageRef{u_idx, pidx, std::move(url)});
                }
                user_cm = ChatMessage{};
                user_cm.role = role;
                user_imgs.clear();
                emitted_any = true;
            };

            for (const auto& blk : jm["content"].as_array()) {
                if (blk.is_string()) {
                    user_cm.parts.push_back(ContentPart{false, blk.as_string(), 0, false});
                    continue;
                }
                if (!blk.is_object()) continue;
                const bool b_cc = has_cache_control_field(blk);
                std::string btype = (blk.contains("type") && blk["type"].is_string())
                    ? blk["type"].as_string() : "";
                if (btype == "tool_result") {
                    flush_user_cm();
                    emitted_any = true;
                    ChatMessage tm;
                    tm.role = "tool";
                    tm.cache_breakpoint = b_cc;
                    if (blk.contains("tool_use_id") && blk["tool_use_id"].is_string()) {
                        tm.tool_call_id = blk["tool_use_id"].as_string();
                    }
                    const bool is_err = blk.contains("is_error") && blk["is_error"].is_bool() && blk["is_error"].as_bool(false);
                    const size_t tm_idx = msgs.size();
                    if (blk.contains("content")) {
                        const auto& rc = blk["content"];
                        if (rc.is_string()) {
                            tm.content = rc.as_string();
                        } else if (rc.is_array()) {
                            if (is_err) {
                                tm.parts.push_back(ContentPart{false, "[Tool Error]\n", 0, false});
                            }
                            for (const auto& sub : rc.as_array()) {
                                if (sub.is_string()) {
                                    tm.parts.push_back(ContentPart{false, sub.as_string(), 0, false});
                                } else if (sub.is_object()) {
                                    const bool sub_cc = has_cache_control_field(sub);
                                    if (sub_cc) tm.cache_breakpoint = true;
                                    std::string img_url = extract_image_url_from_block(sub);
                                    if (!img_url.empty()) {
                                        size_t pidx = tm.parts.size();
                                        tm.parts.push_back(ContentPart{true, {}, 0, sub_cc});
                                        pending_images.push_back(PendingImageRef{tm_idx, pidx, std::move(img_url)});
                                    } else if (sub.contains("text") && sub["text"].is_string()) {
                                        if (!tm.parts.empty() && !tm.parts.back().is_image &&
                                            tm.parts.back().text != "[Tool Error]\n") {
                                            tm.parts.push_back(ContentPart{false, "\n", 0, false});
                                        }
                                        tm.parts.push_back(ContentPart{false, sub["text"].as_string(), 0, sub_cc});
                                    }
                                }
                            }
                        } else if (!rc.is_null()) {
                            tm.content = rc.dump();
                        }
                    }
                    if (is_err && tm.parts.empty()) {
                        tm.content = tm.content.empty() ? "[Tool Error]" : ("[Tool Error]\n" + tm.content);
                    }
                    msgs.push_back(std::move(tm));
                } else {
                    if (b_cc) user_cm.cache_breakpoint = true;
                    std::string img_url = extract_image_url_from_block(blk);
                    if (!img_url.empty()) {
                        size_t pidx = user_cm.parts.size();
                        user_cm.parts.push_back(ContentPart{true, {}, 0, b_cc});
                        user_imgs.emplace_back(pidx, std::move(img_url));
                    } else if (blk.contains("text") && blk["text"].is_string()) {
                        if (!user_cm.parts.empty() && !user_cm.parts.back().is_image) {
                            user_cm.parts.push_back(ContentPart{false, "\n", 0, false});
                        }
                        user_cm.parts.push_back(ContentPart{false, blk["text"].as_string(), 0, b_cc});
                    }
                }
            }
            if (!user_cm.parts.empty() || !emitted_any) {
                if (msg_cc) user_cm.cache_breakpoint = true;
                const size_t u_idx = msgs.size();
                msgs.push_back(std::move(user_cm));
                for (auto& [pidx, url] : user_imgs) {
                    pending_images.push_back(PendingImageRef{u_idx, pidx, std::move(url)});
                }
            } else if (msg_cc && !msgs.empty()) {
                msgs.back().cache_breakpoint = true;
            }
        }
    }
    return true;
}

// Parse OpenAI /v1/chat/completions (and /v1/prewarm) request body into canonical ChatMessages + tools.
bool parse_openai_chat_payload(
    const Json& req,
    std::vector<ChatMessage>& msgs,
    std::vector<PendingImageRef>& pending_images,
    std::vector<std::string>& tools_json,
    std::vector<size_t>& tool_breakpoint_indices,
    std::string& effort,
    bool& system_before_tools,
    bool& suppress_tools,
    std::string& err_msg,
    bool allow_empty_messages = false
) {
    msgs.clear();
    pending_images.clear();
    tools_json.clear();
    tool_breakpoint_indices.clear();
    effort = "none";
    system_before_tools = false;
    suppress_tools = false;
    if (req.contains("system_before_tools") && req["system_before_tools"].is_bool()) {
        system_before_tools = req["system_before_tools"].as_bool();
    }

    // Resolve reasoning / thinking configuration across OpenAI / Qwen / OpenRouter / Baseten formats
    if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
        effort = normalize_effort_string(req["reasoning_effort"].as_string());
    } else if (req.contains("reasoning") && req["reasoning"].is_object() &&
               req["reasoning"].contains("effort") && req["reasoning"]["effort"].is_string()) {
        effort = normalize_effort_string(req["reasoning"]["effort"].as_string());
    }
    if (req.contains("enable_thinking") && req["enable_thinking"].is_bool()) {
        bool et = req["enable_thinking"].as_bool();
        if (!et) effort = "none";
        else if (effort == "none") effort = "medium";
    }
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
        const auto& ctk = req["chat_template_kwargs"];
        if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_bool()) {
            if (!ctk["enable_thinking"].as_bool()) effort = "none";
            else if (effort == "none") effort = "medium";
        }
        if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
            effort = normalize_effort_string(ctk["reasoning_effort"].as_string());
        }
    }
    effort = normalize_effort_string(effort);

    // Honor OpenAI tool_choice: "none" | "auto" | "required" | {"type": "function", "function": {"name": "..."}}
    std::string forced_tool_name;
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        const Json& tc = req["tool_choice"];
        if (tc.is_string()) {
            if (to_lower_ascii(trim_ows(tc.as_string())) == "none") {
                suppress_tools = true;
            }
        } else if (tc.is_object()) {
            std::string ttype = (tc.contains("type") && tc["type"].is_string())
                ? to_lower_ascii(trim_ows(tc["type"].as_string())) : "";
            if (ttype == "none") {
                suppress_tools = true;
            } else if (ttype == "function" && tc.contains("function") && tc["function"].is_object() &&
                       tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                forced_tool_name = tc["function"]["name"].as_string();
            } else if (ttype == "tool" && tc.contains("name") && tc["name"].is_string()) {
                forced_tool_name = tc["name"].as_string();
            }
        }
    }

    // Keep system/tool layout stable even when OpenAI clients toggle cache_control between turns
    if (!suppress_tools && req.contains("tools") && req["tools"].is_array()) {
        struct ParsedTool {
            std::string name;
            std::string json_str;
            bool cc = false;
        };
        std::vector<ParsedTool> parsed_tools;
        for (const auto& t : req["tools"].as_array()) {
            if (!t.is_object()) continue;
            std::string tname;
            if (t.contains("function") && t["function"].is_object() &&
                t["function"].contains("name") && t["function"]["name"].is_string()) {
                tname = t["function"]["name"].as_string();
            } else if (t.contains("name") && t["name"].is_string()) {
                tname = t["name"].as_string();
            }
            bool t_cc = has_cache_control_field(t);
            if (t_cc) {
                Json::Object cleaned;
                for (const auto& [k, v] : t.as_object()) {
                    if (k != "cache_control") cleaned[k] = v;
                }
                parsed_tools.push_back(ParsedTool{std::move(tname), Json(std::move(cleaned)).dump(), true});
            } else {
                parsed_tools.push_back(ParsedTool{std::move(tname), t.dump(), false});
            }
        }
        bool filter_forced = false;
        if (!forced_tool_name.empty()) {
            for (const auto& pt : parsed_tools) {
                if (pt.name == forced_tool_name) { filter_forced = true; break; }
            }
        }
        for (auto& pt : parsed_tools) {
            if (filter_forced && pt.name != forced_tool_name) continue;
            tools_json.push_back(std::move(pt.json_str));
            if (pt.cc) tool_breakpoint_indices.push_back(tools_json.size() - 1);
        }
    }

    if (!req.contains("messages") || req["messages"].is_null()) {
        if (allow_empty_messages && !tools_json.empty()) return true;
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (!req["messages"].is_array()) {
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (req["messages"].as_array().empty()) {
        if (allow_empty_messages && !tools_json.empty()) return true;
        err_msg = "messages must be a non-empty array";
        return false;
    }
    for (const auto& jm : req["messages"].as_array()) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            err_msg = "each message must be an object with string role";
            return false;
        }
        ChatMessage cm;
        cm.role = jm["role"].as_string();
        if (cm.role == "developer") cm.role = "system";
        if (cm.role != "system" && cm.role != "user" && cm.role != "assistant" && cm.role != "tool") {
            err_msg = "Unsupported message role: " + cm.role;
            return false;
        }
        if (has_cache_control_field(jm)) {
            cm.cache_breakpoint = true;
        }
        if (jm.contains("name") && jm["name"].is_string()) cm.name = jm["name"].as_string();
        if (jm.contains("tool_call_id") && jm["tool_call_id"].is_string()) cm.tool_call_id = jm["tool_call_id"].as_string();
        if (jm.contains("reasoning_content") && jm["reasoning_content"].is_string()) {
            cm.reasoning_content = jm["reasoning_content"].as_string();
        } else if (jm.contains("reasoning") && jm["reasoning"].is_string()) {
            cm.reasoning_content = jm["reasoning"].as_string();
        }
        if (jm.contains("content") && jm["content"].is_string()) {
            cm.content = jm["content"].as_string();
        } else if (jm.contains("content") && jm["content"].is_array()) {
            for (const auto& part : jm["content"].as_array()) {
                if (part.is_string()) {
                    cm.parts.push_back(ContentPart{false, part.as_string(), 0, false});
                } else if (part.is_object()) {
                    const bool p_cc = has_cache_control_field(part);
                    if (p_cc) {
                        cm.cache_breakpoint = true;
                    }
                    std::string img_url = extract_image_url_from_block(part);
                    if (!img_url.empty()) {
                        size_t pidx = cm.parts.size();
                        cm.parts.push_back(ContentPart{true, {}, 0, p_cc});
                        pending_images.push_back(PendingImageRef{msgs.size(), pidx, std::move(img_url)});
                    } else if (part.contains("text") && part["text"].is_string()) {
                        cm.parts.push_back(ContentPart{false, part["text"].as_string(), 0, p_cc});
                    }
                }
            }
        }
        if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
            for (const auto& jtc : jm["tool_calls"].as_array()) {
                if (!jtc.is_object()) continue;
                ToolCall tc;
                if (jtc.contains("id") && jtc["id"].is_string()) tc.id = jtc["id"].as_string();
                const Json& fn = (jtc.contains("function") && jtc["function"].is_object()) ? jtc["function"] : jtc;
                if (fn.contains("name") && fn["name"].is_string()) tc.name = fn["name"].as_string();
                if (fn.contains("arguments")) {
                    tc.arguments_json = fn["arguments"].is_string()
                        ? fn["arguments"].as_string()
                        : fn["arguments"].dump();
                }
                cm.tool_calls.push_back(std::move(tc));
            }
        }
        msgs.push_back(std::move(cm));
    }
    return true;
}

// Parse OpenAI Responses API (/v1/responses) request body into canonical ChatMessages + normalized tools.
// Supports `instructions`, string or item-array `input` (`message`, `reasoning`, `function_call`,
// `function_call_output`, `custom_tool_call`, `custom_tool_call_output`, `configuration_update`,
// `additional_tools`), flat & nested function `tools`, `tool_choice`, and `reasoning.effort`.
bool parse_openai_responses_payload(
    const Json& req,
    std::vector<ChatMessage>& msgs,
    std::vector<PendingImageRef>& pending_images,
    std::vector<std::string>& tools_json,
    std::vector<size_t>& tool_breakpoint_indices,
    std::string& effort,
    bool& system_before_tools,
    bool& suppress_tools,
    std::string& err_msg
) {
    msgs.clear();
    pending_images.clear();
    tools_json.clear();
    tool_breakpoint_indices.clear();
    effort = "none";
    system_before_tools = false;
    suppress_tools = false;

    if (req.contains("reasoning") && req["reasoning"].is_object()) {
        const auto& r = req["reasoning"];
        if (r.contains("effort") && r["effort"].is_string()) {
            effort = normalize_effort_string(r["effort"].as_string());
        }
    } else if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
        effort = normalize_effort_string(req["reasoning_effort"].as_string());
    }
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
        const auto& ctk = req["chat_template_kwargs"];
        if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_bool()) {
            if (!ctk["enable_thinking"].as_bool()) effort = "none";
            else if (effort == "none") effort = "medium";
        }
        if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
            effort = normalize_effort_string(ctk["reasoning_effort"].as_string());
        }
    }
    effort = normalize_effort_string(effort);

    // Honor Responses API tool_choice: "none" | "auto" | "required" | {"type": "function", "name": "..."}
    std::string forced_tool_name;
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        const Json& tc = req["tool_choice"];
        if (tc.is_string()) {
            if (to_lower_ascii(trim_ows(tc.as_string())) == "none") {
                suppress_tools = true;
            }
        } else if (tc.is_object()) {
            std::string ttype = (tc.contains("type") && tc["type"].is_string())
                ? to_lower_ascii(trim_ows(tc["type"].as_string())) : "";
            if (ttype == "none") {
                suppress_tools = true;
            } else if (ttype == "function" && tc.contains("name") && tc["name"].is_string()) {
                forced_tool_name = tc["name"].as_string();
            } else if (ttype == "function" && tc.contains("function") && tc["function"].is_object() &&
                       tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                forced_tool_name = tc["function"]["name"].as_string();
            } else if ((ttype == "tool" || ttype == "custom") && tc.contains("name") && tc["name"].is_string()) {
                forced_tool_name = tc["name"].as_string();
            }
        }
    }

    struct ParsedRespTool {
        std::string name;
        std::string json_str;
        bool cc = false;
    };
    std::vector<ParsedRespTool> parsed_tools;
    auto append_tools_array = [&](const Json& arr) {
        if (suppress_tools || !arr.is_array()) return;
        for (const auto& t : arr.as_array()) {
            if (!t.is_object()) continue;
            bool t_cc = has_cache_control_field(t);
            if (t.contains("function") && t["function"].is_object() &&
                t["function"].contains("name") && t["function"]["name"].is_string()) {
                std::string tname = t["function"]["name"].as_string();
                std::string serialized;
                if (t_cc) {
                    Json::Object cleaned;
                    for (const auto& [k, v] : t.as_object()) {
                        if (k != "cache_control") cleaned[k] = v;
                    }
                    serialized = Json(std::move(cleaned)).dump();
                } else {
                    serialized = t.dump();
                }
                parsed_tools.push_back(ParsedRespTool{std::move(tname), std::move(serialized), t_cc});
            } else if (t.contains("name") && t["name"].is_string()) {
                std::string tname = t["name"].as_string();
                Json::Object fn;
                fn["name"] = tname;
                if (t.contains("description") && t["description"].is_string()) {
                    fn["description"] = t["description"];
                }
                if (t.contains("parameters") && t["parameters"].is_object()) {
                    fn["parameters"] = t["parameters"];
                } else if (t.contains("input_schema") && t["input_schema"].is_object()) {
                    fn["parameters"] = t["input_schema"];
                } else {
                    Json::Object empty_p;
                    empty_p["type"] = "object";
                    empty_p["properties"] = Json::Object{};
                    fn["parameters"] = std::move(empty_p);
                }
                Json::Object wrap;
                wrap["type"] = "function";
                wrap["function"] = std::move(fn);
                parsed_tools.push_back(ParsedRespTool{std::move(tname), Json(std::move(wrap)).dump(), t_cc});
            }
        }
    };

    if (req.contains("tools")) {
        append_tools_array(req["tools"]);
    }

    if (req.contains("instructions") && req["instructions"].is_string() && !req["instructions"].as_string().empty()) {
        ChatMessage sys;
        sys.role = "system";
        sys.content = req["instructions"].as_string();
        msgs.push_back(std::move(sys));
    }

    if (!req.contains("input") || req["input"].is_null()) {
        err_msg = "input is required";
        return false;
    }

    auto append_content_value = [&](size_t msg_idx, const Json& cval) {
        ChatMessage& cm = msgs[msg_idx];
        if (cval.is_string()) {
            const std::string& s = cval.as_string();
            if (cm.parts.empty()) {
                if (cm.content.empty()) cm.content = s;
                else if (!s.empty()) cm.content += "\n" + s;
            } else if (!s.empty()) {
                cm.parts.push_back(ContentPart{false, s, 0, false});
            }
            return;
        }
        if (cval.is_array()) {
            // Migrate existing plain string content into parts if we now receive structured content
            if (!cm.content.empty()) {
                cm.parts.push_back(ContentPart{false, std::move(cm.content), 0, false});
                cm.content.clear();
            }
            for (const auto& part : cval.as_array()) {
                if (part.is_string()) {
                    cm.parts.push_back(ContentPart{false, part.as_string(), 0, false});
                } else if (part.is_object()) {
                    const bool p_cc = has_cache_control_field(part);
                    if (p_cc) cm.cache_breakpoint = true;
                    std::string img_url = extract_image_url_from_block(part);
                    if (!img_url.empty()) {
                        size_t pidx = cm.parts.size();
                        cm.parts.push_back(ContentPart{true, {}, 0, p_cc});
                        pending_images.push_back(PendingImageRef{msg_idx, pidx, std::move(img_url)});
                    } else if (part.contains("text") && part["text"].is_string()) {
                        cm.parts.push_back(ContentPart{false, part["text"].as_string(), 0, p_cc});
                    } else if (part.contains("refusal") && part["refusal"].is_string()) {
                        cm.parts.push_back(ContentPart{false, part["refusal"].as_string(), 0, p_cc});
                    }
                }
            }
            return;
        }
        if (!cval.is_null()) {
            std::string dumped = cval.dump();
            if (cm.parts.empty()) {
                if (cm.content.empty()) cm.content = std::move(dumped);
                else cm.content += "\n" + dumped;
            } else {
                cm.parts.push_back(ContentPart{false, std::move(dumped), 0, false});
            }
        }
    };

    const Json& jin = req["input"];
    if (jin.is_string()) {
        ChatMessage um;
        um.role = "user";
        um.content = jin.as_string();
        msgs.push_back(std::move(um));
    } else if (jin.is_array()) {
        for (const auto& item : jin.as_array()) {
            if (item.is_string()) {
                ChatMessage um;
                um.role = "user";
                um.content = item.as_string();
                msgs.push_back(std::move(um));
                continue;
            }
            if (!item.is_object()) {
                err_msg = "each input item must be a string or object";
                return false;
            }
            const std::string itype = (item.contains("type") && item["type"].is_string())
                ? item["type"].as_string() : "";

            if (itype == "reasoning") {
                std::string rtext;
                auto gather_text_arr = [&](const char* key) {
                    if (!item.contains(key) || !item[key].is_array()) return;
                    for (const auto& el : item[key].as_array()) {
                        if (el.is_object() && el.contains("text") && el["text"].is_string() && !el["text"].as_string().empty()) {
                            if (!rtext.empty()) rtext += "\n\n";
                            rtext += el["text"].as_string();
                        }
                    }
                };
                gather_text_arr("summary");
                if (rtext.empty()) gather_text_arr("content");
                if (rtext.empty() && item.contains("text") && item["text"].is_string()) {
                    rtext = item["text"].as_string();
                }
                if (!rtext.empty()) {
                    if (!msgs.empty() && msgs.back().role == "assistant" &&
                        msgs.back().content.empty() && msgs.back().parts.empty() && msgs.back().tool_calls.empty()) {
                        if (!msgs.back().reasoning_content.empty()) msgs.back().reasoning_content += "\n\n";
                        msgs.back().reasoning_content += rtext;
                    } else {
                        ChatMessage am;
                        am.role = "assistant";
                        am.reasoning_content = std::move(rtext);
                        msgs.push_back(std::move(am));
                    }
                }
                continue;
            }

            if (itype == "function_call" || itype == "custom_tool_call") {
                ToolCall tc;
                if (item.contains("call_id") && item["call_id"].is_string()) tc.id = item["call_id"].as_string();
                else if (item.contains("id") && item["id"].is_string()) tc.id = item["id"].as_string();
                if (item.contains("name") && item["name"].is_string()) tc.name = item["name"].as_string();
                if (itype == "custom_tool_call" && item.contains("input")) {
                    if (item["input"].is_string()) {
                        Json::Object wrap;
                        wrap["input"] = item["input"];
                        tc.arguments_json = Json(std::move(wrap)).dump();
                    } else {
                        tc.arguments_json = item["input"].dump();
                    }
                } else if (item.contains("arguments")) {
                    tc.arguments_json = item["arguments"].is_string()
                        ? item["arguments"].as_string()
                        : item["arguments"].dump();
                } else {
                    tc.arguments_json = "{}";
                }
                if (!msgs.empty() && msgs.back().role == "assistant") {
                    msgs.back().tool_calls.push_back(std::move(tc));
                } else {
                    ChatMessage am;
                    am.role = "assistant";
                    am.tool_calls.push_back(std::move(tc));
                    msgs.push_back(std::move(am));
                }
                continue;
            }

            if (itype == "function_call_output" || itype == "custom_tool_call_output") {
                ChatMessage tm;
                tm.role = "tool";
                if (item.contains("call_id") && item["call_id"].is_string()) tm.tool_call_id = item["call_id"].as_string();
                else if (item.contains("id") && item["id"].is_string()) tm.tool_call_id = item["id"].as_string();
                msgs.push_back(std::move(tm));
                if (item.contains("output")) {
                    append_content_value(msgs.size() - 1, item["output"]);
                }
                continue;
            }

            if (itype == "configuration_update") {
                if (item.contains("reasoning") && item["reasoning"].is_object() &&
                    item["reasoning"].contains("effort") && item["reasoning"]["effort"].is_string()) {
                    effort = normalize_effort_string(item["reasoning"]["effort"].as_string());
                }
                continue;
            }

            if (itype == "additional_tools") {
                if (item.contains("tools")) {
                    append_tools_array(item["tools"]);
                }
                continue;
            }

            if (itype == "message" || itype.empty()) {
                if (!item.contains("role") || !item["role"].is_string()) {
                    err_msg = "message input item must have string role";
                    return false;
                }
                std::string role = item["role"].as_string();
                if (role == "developer") role = "system";
                if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
                    err_msg = "Unsupported message role: " + role;
                    return false;
                }
                // Merge a preceding assistant reasoning item with its corresponding assistant message item
                const bool merge_prev_assistant = (role == "assistant" && !msgs.empty() &&
                                                   msgs.back().role == "assistant" &&
                                                   msgs.back().content.empty() &&
                                                   msgs.back().parts.empty() &&
                                                   msgs.back().tool_calls.empty());
                if (!merge_prev_assistant) {
                    ChatMessage cm;
                    cm.role = std::move(role);
                    if (has_cache_control_field(item)) cm.cache_breakpoint = true;
                    if (item.contains("name") && item["name"].is_string()) cm.name = item["name"].as_string();
                    msgs.push_back(std::move(cm));
                } else if (has_cache_control_field(item)) {
                    msgs.back().cache_breakpoint = true;
                }
                if (item.contains("content")) {
                    append_content_value(msgs.size() - 1, item["content"]);
                }
                continue;
            }
            // Gracefully skip unrecognized metadata-only input item types (e.g. item_reference)
        }
    } else {
        err_msg = "input must be a string or array";
        return false;
    }

    if (!parsed_tools.empty()) {
        bool filter_forced = false;
        if (!forced_tool_name.empty()) {
            for (const auto& pt : parsed_tools) {
                if (pt.name == forced_tool_name) { filter_forced = true; break; }
            }
        }
        for (auto& pt : parsed_tools) {
            if (filter_forced && pt.name != forced_tool_name) continue;
            tools_json.push_back(std::move(pt.json_str));
            if (pt.cc) tool_breakpoint_indices.push_back(tools_json.size() - 1);
        }
    }

    if (msgs.empty()) {
        err_msg = "input must contain at least one message";
        return false;
    }
    return true;
}

struct PrefixRestoreResult {
    int start_idx = 0;
    size_t reused_images = 0;
    double restore_ms = 0.0;
    const char* src = "none";
    bool exact_live = false;
};

struct ResolvedImagesState {
    std::vector<ImageUrlKey> keys;
    std::vector<uint64_t> hashes;
    std::vector<bool> meta_known;
    std::vector<EncodedImage> encoded;
    std::vector<bool> has_encoded;
    bool all_meta_known = true;
};

// Fast lock-free (against infer_mtx) lookup of cached image metadata so multi-turn multimodal
// conversations skip GPU ViT completely for historical images reused from KV/RAM prefix cache!
void pre_resolve_cached_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs
) {
    const size_t n = pending_images.size();
    rs.keys.resize(n);
    rs.hashes.assign(n, 0);
    rs.meta_known.assign(n, false);
    rs.encoded.resize(n);
    rs.has_encoded.assign(n, false);
    rs.all_meta_known = true;
    for (size_t i = 0; i < n; ++i) {
        rs.keys[i] = compute_image_url_key(pending_images[i].url);
        uint64_t ch = 0;
        int ntoks = 0;
        if (st.lookup_image_meta(rs.keys[i], ch, ntoks)) {
            rs.hashes[i] = ch;
            rs.meta_known[i] = true;
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = ntoks;
        } else {
            rs.all_meta_known = false;
        }
    }
}

// Encode ONLY images whose metadata was not already cached (must hold infer_mtx when !rs.all_meta_known).
bool encode_missing_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    if (pending_images.empty() || rs.all_meta_known) return true;
    if (!st.m().has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    for (size_t i = 0; i < pending_images.size(); ++i) {
        if (rs.meta_known[i]) continue;
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.m().encode_image_url(pending_images[i].url, 1280);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            st.store_image_cache(rs.keys[i], enc_img);
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = enc_img.num_tokens();
            rs.hashes[i] = enc_img.content_hash;
            rs.meta_known[i] = true;
            rs.encoded[i] = std::move(enc_img);
            rs.has_encoded[i] = true;
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    rs.all_meta_known = true;
    return true;
}

// Materialize EncodedImages ONLY for uncached tail images [reused_images .. N-1] (0 GPU ViT calls for reused prefix images!).
bool materialize_uncached_images(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    ResolvedImagesState& rs,
    size_t reused_images,
    std::vector<EncodedImage>& new_images,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    new_images.clear();
    if (reused_images >= pending_images.size()) return true;
    if (!st.m().has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    new_images.reserve(pending_images.size() - reused_images);
    for (size_t i = reused_images; i < pending_images.size(); ++i) {
        if (rs.has_encoded[i]) {
            new_images.push_back(std::move(rs.encoded[i]));
            rs.has_encoded[i] = false;
            continue;
        }
        EncodedImage cached_img;
        if (st.lookup_image_embed(rs.keys[i], cached_img)) {
            new_images.push_back(std::move(cached_img));
            continue;
        }
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.m().encode_image_url(pending_images[i].url, 1280);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            st.store_image_cache(rs.keys[i], enc_img);
            new_images.push_back(std::move(enc_img));
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    return true;
}

// Shared helper: restore longest matching prefix from live GPU state -> RAM snapshot ring -> SSD prefix cache.
// When `allow_exact_match` is true (/prewarm), exact length-N matches are reused directly.
PrefixRestoreResult restore_prefix_state(
    ServerState& st,
    const std::vector<int>& prompt_ids,
    const std::vector<uint64_t>& req_image_hashes,
    bool allow_exact_match,
    bool& model_dirty
) {
    PrefixRestoreResult out{};
    const bool live_synced = !st.state_tokens.empty() &&
                             st.state_tokens.size() == static_cast<size_t>(st.m().position());

    if (allow_exact_match && live_synced &&
        st.state_tokens.size() == prompt_ids.size() &&
        std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
        req_image_hashes == st.state_image_hashes) {
        out.start_idx = static_cast<int>(prompt_ids.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        out.exact_live = true;
        return out;
    }

    auto live_img_spans_valid = [&](size_t prefix_len) -> bool {
        const int img_tok = st.m().image_token_id();
        if (img_tok < 0 || (req_image_hashes.empty() && st.state_image_hashes.empty())) return true;
        if (prefix_len > 0 && prefix_len < prompt_ids.size() &&
            prompt_ids[prefix_len - 1] == img_tok && prompt_ids[prefix_len] == img_tok) {
            return false; // Never split an <|image_pad|> span!
        }
        size_t spans = 0;
        for (size_t k = 0; k < prefix_len; ++k) {
            if (prompt_ids[k] == img_tok && (k == 0 || prompt_ids[k - 1] != img_tok)) ++spans;
        }
        return spans == st.state_image_hashes.size();
    };

    const bool can_reuse = live_synced &&
                           prompt_ids.size() > st.state_tokens.size() &&
                           std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
                           req_image_hashes.size() >= st.state_image_hashes.size() &&
                           std::equal(st.state_image_hashes.begin(), st.state_image_hashes.end(),
                                      req_image_hashes.begin()) &&
                           live_img_spans_valid(st.state_tokens.size());

    model_dirty = true;
    if (can_reuse) {
        out.start_idx = static_cast<int>(st.state_tokens.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        return out;
    }

    // Append -1 sentinel when exact-length snapshots should also match (restore APIs match strictly `< probe.size()`)
    std::vector<int> sentinel_probe;
    const std::vector<int>* probe_ids = &prompt_ids;
    if (allow_exact_match) {
        sentinel_probe = prompt_ids;
        sentinel_probe.push_back(-1);
        probe_ids = &sentinel_probe;
    }

    // 1) Try fast in-RAM GDN snapshot ring BEFORE reset + SSD (sub-ms rollback/fork)
    bool ram_hit = false;
    if (probe_ids->size() >= 2) {
        auto tr0 = std::chrono::steady_clock::now();
        std::vector<int> restored;
        std::vector<uint64_t> restored_imgs;
        int n_ram = st.m().restore_best_ram_snapshot(*probe_ids, restored,
                                                       req_image_hashes, &restored_imgs);
        const bool len_ok = allow_exact_match
            ? (static_cast<size_t>(n_ram) <= prompt_ids.size())
            : (static_cast<size_t>(n_ram) < prompt_ids.size());
        if (n_ram > 0 && len_ok &&
            restored.size() == static_cast<size_t>(n_ram) &&
            static_cast<int>(restored.size()) == st.m().position()) {
            out.restore_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tr0).count();
            st.state_tokens = std::move(restored);
            st.state_image_hashes = std::move(restored_imgs);
            out.reused_images = st.state_image_hashes.size();
            out.start_idx = n_ram;
            out.src = "ram";
            ram_hit = true;
            st.cached_position.store(st.m().position(), std::memory_order_relaxed);
            if (st.disk_cache.enabled()) {
                st.disk_cache.touch_prefix(st.m(), st.state_tokens, st.state_image_hashes);
            }
        }
    }

    // 2) Fallback: reset + optional SSD disk prefix cache
    if (!ram_hit) {
        st.m().reset();
        st.state_tokens.clear();
        st.state_image_hashes.clear();
        st.cached_position.store(0, std::memory_order_relaxed);
        if (st.disk_cache.enabled()) {
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int> restored;
            std::vector<uint64_t> restored_imgs;
            int n_rest = st.disk_cache.try_restore(st.m(), *probe_ids, restored,
                                                   req_image_hashes, &restored_imgs);
            const bool len_ok = allow_exact_match
                ? (static_cast<size_t>(n_rest) <= prompt_ids.size())
                : (static_cast<size_t>(n_rest) < prompt_ids.size());
            if (n_rest > 0 && len_ok &&
                restored.size() == static_cast<size_t>(n_rest) &&
                static_cast<int>(restored.size()) == st.m().position()) {
                out.restore_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count();
                st.state_tokens = std::move(restored);
                st.state_image_hashes = std::move(restored_imgs);
                out.reused_images = st.state_image_hashes.size();
                out.start_idx = n_rest;
                out.src = "disk";
                st.cached_position.store(st.m().position(), std::memory_order_relaxed);
            } else if (n_rest > 0 || st.m().position() != 0) {
                st.m().reset();
                st.cached_position.store(0, std::memory_order_relaxed);
            }
        }
    }
    return out;
}

bool is_mid_image_cut(const std::vector<int>& prompt_ids, int img_tok, int pos) {
    return img_tok >= 0 && pos > 0 && pos < static_cast<int>(prompt_ids.size()) &&
           prompt_ids[static_cast<size_t>(pos - 1)] == img_tok &&
           prompt_ids[static_cast<size_t>(pos)] == img_tok;
}

size_t count_images_in_span(const std::vector<int>& prompt_ids,
                            const std::vector<uint64_t>& req_image_hashes,
                            int img_tok, int from, int to) {
    if (req_image_hashes.empty() || img_tok < 0) return 0;
    size_t cnt = 0;
    for (int k = from; k < to; ++k) {
        if (prompt_ids[static_cast<size_t>(k)] == img_tok &&
            (k == from || prompt_ids[static_cast<size_t>(k - 1)] != img_tok)) {
            ++cnt;
        }
    }
    return cnt;
}

const float* run_prefill_segment(Model& model, const int* toks, int n,
                                 std::vector<EncodedImage>& new_images,
                                 size_t img_off, size_t img_cnt,
                                 int* out_am, StepStats* stats) {
    if (img_cnt > 0 && img_off < new_images.size()) {
        size_t avail = std::min(img_cnt, new_images.size() - img_off);
        std::vector<EncodedImage> seg_imgs;
        seg_imgs.reserve(avail);
        for (size_t k = 0; k < avail; ++k) seg_imgs.push_back(std::move(new_images[img_off + k]));
        return model.forward_multimodal(toks, n, seg_imgs, out_am, stats);
    }
    return model.forward(toks, n, out_am, stats);
}

// Preemptible shadow pre-prefill handler for POST /v1/messages/prewarm (Anthropic) and POST /v1/prewarm (OpenAI).
// Prefills in preemptible 256-token chunks while yielding immediately to any urgent inference request or disconnect,
// saving the resulting (full or partial) prefix into the 6-slot RAM snapshot ring without evicting pinned system prefixes.
void handle_prewarm_request(ServerState& st, int fd, const std::string& body, bool is_anthropic,
                            bool client_keep_alive = false) {
    auto send_err = [&](int status, const char* status_text, const char* anth_type, const std::string& msg,
                        const char* oai_code = nullptr) {
        if (is_anthropic) {
            Json::Object eo;
            eo["type"] = anth_type;
            eo["message"] = msg;
            Json::Object wrap;
            wrap["type"] = "error";
            wrap["error"] = std::move(eo);
            send_json_response(fd, status, status_text, Json(std::move(wrap)).dump(), st.cfg.cors_origin);
        } else {
            const char* oai_type = (status >= 500) ? "server_error" : "invalid_request_error";
            send_json_response(fd, status, status_text, make_openai_error_json(msg, oai_type, oai_code), st.cfg.cors_origin);
        }
    };

    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_err(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return;
    }
    if (!req.is_object()) {
        send_err(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return;
    }

    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    std::string effort = "none";
    bool system_before_tools = is_anthropic;
    bool suppress_tools = false;
    std::string parse_err;

    if (is_anthropic) {
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err, /*allow_empty_messages=*/true)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    } else {
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err, /*allow_empty_messages=*/true)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    }

    // Default add_generation_prompt=false so the prewarmed KV/GDN prefix is a strict prefix of both
    // the immediate generation request AND any appended follow-up/tool-result messages.
    bool add_gen_prompt = false;
    if (req.contains("add_generation_prompt") && req["add_generation_prompt"].is_bool()) {
        add_gen_prompt = req["add_generation_prompt"].as_bool();
    }

    auto send_prewarm_ok = [&](const char* status, int prefilled_tokens, int cached_tokens, int position) {
        Json::Object resp;
        resp["status"] = status;
        resp["prefilled_tokens"] = static_cast<int64_t>(prefilled_tokens);
        resp["cached_tokens"] = static_cast<int64_t>(cached_tokens);
        resp["position"] = static_cast<int64_t>(position);
        send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), st.cfg.cors_origin);
    };

    auto should_cancel = [&]() -> bool {
        return st.urgent_requests.load(std::memory_order_acquire) > 0 ||
               is_client_disconnected(fd, client_keep_alive) ||
               g_shutdown_requested.load(std::memory_order_relaxed);
    };

    // Yield immediately BEFORE taking infer_mtx if an urgent request is already waiting
    if (should_cancel()) {
        send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
        return;
    }

    // In multi-model mode, speculative /prewarm NEVER triggers a model swap — only prewarm when
    // the requested model is already resident in GPU/RAM.
    const std::string req_model_str = (req.contains("model") && req["model"].is_string()) ? req["model"].as_string() : "";
    const ModelCatalogEntry* prewarm_target = nullptr;
    if (st.multi_model) {
        if (!st.resolve_catalog_entry(req_model_str, prewarm_target)) {
            send_err(404, "Not Found", "not_found_error",
                     "Model \"" + req_model_str + "\" not found. Available: " + st.available_models_hint(),
                     "model_not_found");
            return;
        }
    }

    std::string prewarm_model_id;
    ResolvedImagesState img_state;
    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    bool pre_tokenized = false;
    {
        std::shared_lock<std::shared_mutex> rlk(st.model_rw_mtx);
        if (st.model_ptr == nullptr ||
            (st.multi_model && prewarm_target != nullptr && st.model_id != prewarm_target->id)) {
            send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
            return;
        }
        prewarm_model_id = st.model_id;
        // Pre-resolve cached image metadata outside infer_mtx so tokenization overlaps with in-flight GPU work
        pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);
        pre_tokenized = pending_images.empty() || img_state.all_meta_known;
        if (pre_tokenized) {
            pre_prompt_ids = encode_chat_cached(
                st, msgs, add_gen_prompt, effort, tools_json, &pre_sys_prefix_len,
                system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
            if (pre_prompt_ids.empty()) {
                send_err(400, "Bad Request", "invalid_request_error", "empty prewarm prompt");
                return;
            }
            if (pre_prompt_ids.size() > static_cast<size_t>(st.m().info().max_seq_len)) {
                send_err(400, "Bad Request", "invalid_request_error",
                         make_context_exceeded_msg(pre_prompt_ids.size(), st.m().info().max_seq_len),
                         "context_length_exceeded");
                return;
            }
            if (should_cancel()) {
                send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
                return;
            }
        }
    }

    // Outcome populated strictly under infer_mtx, then serialized & sent AFTER releasing infer_mtx!
    struct PrewarmOutcome {
        bool is_error = false;
        int err_status = 500;
        const char* err_status_text = "Internal Server Error";
        const char* err_anth_type = "api_error";
        const char* err_oai_code = nullptr;
        std::string err_msg;
        const char* status = "preempted";
        int prefilled = 0;
        int cached = 0;
        int position = 0;
    } outcome;

    {
        std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
        struct PrewarmGuards {
            ServerState& st;
            ~PrewarmGuards() {
                if (st.model_ptr) st.m().set_prefill_cancel_check({});
                st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                         std::memory_order_relaxed);
            }
        } guards{st};

        // Re-check immediately after acquiring lock so an urgent request waiting on infer_mtx never waits on us
        if (should_cancel() || st.model_ptr == nullptr ||
            (st.multi_model && st.model_id != prewarm_model_id)) {
            outcome.status = "preempted";
            outcome.position = st.model_ptr ? st.m().position() : 0;
        } else {
            bool model_dirty = false;
            try {
                double vis_ms = 0.0;
                std::string img_err;
                bool img_cancelled = false;
                if (!encode_missing_image_meta(st, pending_images, msgs, img_state,
                                               vis_ms, img_err, should_cancel, &img_cancelled)) {
                    if (img_cancelled) {
                        outcome.status = "preempted";
                        outcome.position = st.m().position();
                    } else {
                        outcome.is_error = true;
                        outcome.err_status = 400;
                        outcome.err_status_text = "Bad Request";
                        outcome.err_anth_type = "invalid_request_error";
                        outcome.err_msg = std::move(img_err);
                    }
                } else {
                    size_t sys_prefix_len = pre_sys_prefix_len;
                    std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
                    std::vector<int> prompt_ids;
                    bool prompt_ok = true;
                    if (pre_tokenized) {
                        prompt_ids = std::move(pre_prompt_ids);
                    } else {
                        prompt_ids = encode_chat_cached(
                            st, msgs, add_gen_prompt, effort, tools_json, &sys_prefix_len,
                            system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
                        if (prompt_ids.empty()) {
                            outcome.is_error = true;
                            outcome.err_status = 400;
                            outcome.err_status_text = "Bad Request";
                            outcome.err_anth_type = "invalid_request_error";
                            outcome.err_msg = "empty prewarm prompt";
                            prompt_ok = false;
                        } else if (prompt_ids.size() > static_cast<size_t>(st.m().info().max_seq_len)) {
                            outcome.is_error = true;
                            outcome.err_status = 400;
                            outcome.err_status_text = "Bad Request";
                            outcome.err_anth_type = "invalid_request_error";
                            outcome.err_oai_code = "context_length_exceeded";
                            outcome.err_msg = make_context_exceeded_msg(prompt_ids.size(), st.m().info().max_seq_len);
                            prompt_ok = false;
                        }
                    }

                    if (prompt_ok) {
                        const auto& req_image_hashes = img_state.hashes;
                        const bool live_synced = !st.state_tokens.empty() &&
                                                 st.state_tokens.size() == static_cast<size_t>(st.m().position());

                        // Protect longer live GPU state from stale /prewarm rollback:
                        // if prompt_ids is already an exact match or strict prefix of live state, do NOT clobber live state!
                        if (live_synced &&
                            prompt_ids.size() <= st.state_tokens.size() &&
                            std::equal(prompt_ids.begin(), prompt_ids.end(), st.state_tokens.begin()) &&
                            req_image_hashes.size() <= st.state_image_hashes.size() &&
                            std::equal(req_image_hashes.begin(), req_image_hashes.end(), st.state_image_hashes.begin())) {
                            if (prompt_ids.size() == st.state_tokens.size() && st.state_tokens.size() >= 16) {
                                st.m().save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            outcome.status = "prewarmed";
                            outcome.prefilled = 0;
                            outcome.cached = static_cast<int>(prompt_ids.size());
                            outcome.position = st.m().position();
                        } else {
                            // Preserve active live session in RAM snapshot ring (pin_priority=1) before switching branches
                            if (live_synced && st.state_tokens.size() >= 32) {
                                st.m().save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }

                            auto t0 = std::chrono::steady_clock::now();
                            PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                                          /*allow_exact_match=*/true, model_dirty);
                            const int start_idx = pr.start_idx;
                            const size_t reused_images = pr.reused_images;
                            const char* restore_src = pr.src;

                            if (start_idx == static_cast<int>(prompt_ids.size())) {
                                if (st.state_tokens.size() >= 16 &&
                                    static_cast<int>(st.state_tokens.size()) == st.m().position()) {
                                    st.m().save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                                }
                                model_dirty = false;
                                outcome.status = "prewarmed";
                                outcome.prefilled = 0;
                                outcome.cached = start_idx;
                                outcome.position = start_idx;
                            } else {
                                std::vector<EncodedImage> new_images;
                                if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                                                 new_images, vis_ms, img_err, should_cancel, &img_cancelled)) {
                                    // restore_prefix_state left st.model/state_tokens consistent at start_idx
                                    model_dirty = false;
                                    if (img_cancelled) {
                                        outcome.status = "preempted";
                                        outcome.prefilled = 0;
                                        outcome.cached = start_idx;
                                        outcome.position = st.m().position();
                                    } else {
                                        outcome.is_error = true;
                                        outcome.err_status = 400;
                                        outcome.err_status_text = "Bad Request";
                                        outcome.err_anth_type = "invalid_request_error";
                                        outcome.err_msg = std::move(img_err);
                                    }
                                } else {
                                    const int img_tok = st.m().image_token_id();

                                    // Build capped & merged snapshot cut targets so /prewarm never evicts all 6 RAM snapshot slots:
                                    // static sys_prefix_len gets pin_priority=2; all other prewarm cuts get pin_priority=1!
                                    struct PrewarmCut {
                                        int pos = 0;
                                        int pin_priority = 1;
                                    };
                                    std::vector<PrewarmCut> raw_cuts;
                                    if (sys_prefix_len >= 128 && sys_prefix_len < prompt_ids.size() &&
                                        static_cast<int>(sys_prefix_len) > start_idx) {
                                        raw_cuts.push_back(PrewarmCut{static_cast<int>(sys_prefix_len), 2});
                                    }
                                    for (size_t bp : cache_breakpoints) {
                                        if (bp >= 16 && bp < prompt_ids.size() && static_cast<int>(bp) > start_idx) {
                                            raw_cuts.push_back(PrewarmCut{static_cast<int>(bp), 1});
                                        }
                                    }
                                    std::sort(raw_cuts.begin(), raw_cuts.end(),
                                              [](const PrewarmCut& a, const PrewarmCut& b) { return a.pos < b.pos; });
                                    std::vector<PrewarmCut> cut_positions;
                                    for (const auto& c : raw_cuts) {
                                        if (!cut_positions.empty() && c.pos == cut_positions.back().pos) {
                                            cut_positions.back().pin_priority = std::max(cut_positions.back().pin_priority, c.pin_priority);
                                        } else if (!cut_positions.empty() && (c.pos - cut_positions.back().pos) < 64) {
                                            if (c.pin_priority > cut_positions.back().pin_priority) cut_positions.back() = c;
                                        } else {
                                            cut_positions.push_back(c);
                                        }
                                    }
                                    if (cut_positions.size() > 3) {
                                        std::vector<PrewarmCut> trimmed;
                                        trimmed.push_back(cut_positions.front());
                                        trimmed.push_back(cut_positions[cut_positions.size() - 2]);
                                        trimmed.push_back(cut_positions.back());
                                        cut_positions = std::move(trimmed);
                                    }

                                    // Install preemptible cancel hook into Model + chunk at 256-token cadence
                                    st.m().set_prefill_cancel_check(should_cancel);

                                    constexpr int PREWARM_CHUNK_TOKS = 256;
                                    const int target_end = static_cast<int>(prompt_ids.size());
                                    int cur_pos = start_idx;
                                    size_t img_cursor = 0;
                                    size_t next_cut_idx = 0;
                                    bool preempted = false;

                                    while (cur_pos < target_end) {
                                        if (should_cancel()) {
                                            preempted = true;
                                            break;
                                        }
                                        while (next_cut_idx < cut_positions.size() && cut_positions[next_cut_idx].pos <= cur_pos) {
                                            ++next_cut_idx;
                                        }
                                        int seg_limit = (next_cut_idx < cut_positions.size()) ? cut_positions[next_cut_idx].pos : target_end;
                                        int chunk_end = std::min(seg_limit, cur_pos + PREWARM_CHUNK_TOKS);
                                        // Never split inside a contiguous multimodal image token span
                                        if (img_tok >= 0 && chunk_end < target_end &&
                                            prompt_ids[static_cast<size_t>(chunk_end)] == img_tok &&
                                            prompt_ids[static_cast<size_t>(chunk_end - 1)] == img_tok) {
                                            while (chunk_end < target_end && prompt_ids[static_cast<size_t>(chunk_end)] == img_tok) {
                                                ++chunk_end;
                                            }
                                        }

                                        StepStats seg_stats{};
                                        const size_t chunk_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, chunk_end);
                                        run_prefill_segment(st.m(), prompt_ids.data() + cur_pos, chunk_end - cur_pos,
                                                            new_images, img_cursor, chunk_imgs, nullptr, &seg_stats);

                                        const int actual_pos = std::clamp(st.m().position(), cur_pos, chunk_end);
                                        if (st.m().was_prefill_cancelled() || actual_pos < chunk_end) {
                                            cur_pos = actual_pos;
                                            preempted = true;
                                            break;
                                        }
                                        cur_pos = chunk_end;
                                        img_cursor += chunk_imgs;

                                        if (next_cut_idx < cut_positions.size() && cur_pos == cut_positions[next_cut_idx].pos) {
                                            std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                                            const size_t n_hashes = std::min(req_image_hashes.size(),
                                                                             reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, cur_pos));
                                            std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                                            if (cur_pos == st.m().position()) {
                                                st.m().save_ram_snapshot(seg_toks, seg_hashes, cut_positions[next_cut_idx].pin_priority);
                                            }
                                            ++next_cut_idx;
                                        }
                                    }

                                    // Salvage full or partial prewarmed prefix into live state + pin in RAM snapshot ring (pin_priority=1).
                                    // Never pin or keep a mid-image cut (rope_delta/image count would be misaligned); reset live state instead.
                                    const int final_pos = std::clamp(cur_pos, 0, target_end);
                                    int saved_pos = 0;
                                    int reported_cached = start_idx;
                                    if (is_mid_image_cut(prompt_ids, img_tok, final_pos)) {
                                        st.m().reset();
                                        st.state_tokens.clear();
                                        st.state_image_hashes.clear();
                                        st.cached_position.store(0, std::memory_order_relaxed);
                                        model_dirty = false;
                                        reported_cached = 0;
                                    } else {
                                        const size_t final_imgs = std::min(req_image_hashes.size(),
                                                                           reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, final_pos));
                                        st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + final_pos);
                                        st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + final_imgs);
                                        st.cached_position.store(st.m().position(), std::memory_order_relaxed);
                                        if (final_pos >= 16 && final_pos == st.m().position()) {
                                            st.m().save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                                        }
                                        model_dirty = false;
                                        saved_pos = final_pos;
                                    }

                                    const int prefilled = std::max(0, saved_pos - reported_cached);
                                    const double ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t0).count();
                                    std::fprintf(stderr, "[prewarm] %s prompt=%zu (cached=%d[%s], prefilled=%d, pos=%d, api=%s, %.1f ms)\n",
                                                 preempted ? "preempted" : "prewarmed",
                                                 prompt_ids.size(), reported_cached, restore_src, prefilled, saved_pos,
                                                 is_anthropic ? "anthropic" : "openai", ms);
                                    std::fflush(stderr);

                                    outcome.status = preempted ? "preempted" : "prewarmed";
                                    outcome.prefilled = prefilled;
                                    outcome.cached = reported_cached;
                                    outcome.position = saved_pos;
                                }
                            }
                        }
                    }
                }
            } catch (const std::exception& ex) {
                if (model_dirty) {
                    st.m().reset();
                    st.m().clear_ram_snapshots();
                    st.state_tokens.clear();
                    st.state_image_hashes.clear();
                    st.cached_position.store(0, std::memory_order_relaxed);
                }
                outcome.is_error = true;
                outcome.err_status = 500;
                outcome.err_status_text = "Internal Server Error";
                outcome.err_anth_type = "api_error";
                outcome.err_msg = ex.what();
            }
        }
    } // infer_lk RELEASED BEFORE JSON serialization & blocking TCP send()!

    if (outcome.is_error) {
        send_err(outcome.err_status, outcome.err_status_text, outcome.err_anth_type, outcome.err_msg, outcome.err_oai_code);
    } else {
        send_prewarm_ok(outcome.status, outcome.prefilled, outcome.cached, outcome.position);
    }
}

void handle_connection(ServerState& st, int fd) {
    struct ConnGuard {
        ServerState& st;
        int& fd;
        ~ConnGuard() {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            st.active_conns.fetch_sub(1, std::memory_order_acq_rel);
        }
    } conn_guard{st, fd};

    std::string method, path, body, err_msg;
    int err_status = 0;
    bool client_keep_alive = false;
    if (!read_http_request(fd, method, path, body, err_status, err_msg, client_keep_alive)) {
        if (err_status != 0) {
            const char* stxt = (err_status == 413) ? "Payload Too Large"
                             : (err_status == 431) ? "Request Header Fields Too Large"
                             : (err_status == 417) ? "Expectation Failed"
                             : (err_status == 408) ? "Request Timeout"
                             : "Bad Request";
            send_json_response(fd, err_status, stxt, make_openai_error_json(err_msg), st.cfg.cors_origin);
            drain_and_halfclose_on_error(fd);
        }
        return;
    }

    st.last_req_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                         std::memory_order_relaxed);

    // Strip optional ?query string from route path
    std::string route = path;
    size_t qm = route.find('?');
    if (qm != std::string::npos) route.resize(qm);

    if (method == "OPTIONS") {
        std::string resp = "HTTP/1.1 204 No Content\r\n";
        if (!st.cfg.cors_origin.empty()) {
            resp += "Access-Control-Allow-Origin: " + st.cfg.cors_origin + "\r\n";
            resp += "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, anthropic-version, anthropic-beta, Accept, HTTP-Referer, X-Title\r\n";
            resp += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
        }
        resp += "Connection: close\r\n\r\n";
        send_str(fd, resp);
        return;
    }

    if (route == "/health") {
        if (method != "GET" && method != "HEAD") {
            send_json_response(fd, 405, "Method Not Allowed",
                               make_openai_error_json("method not allowed"), st.cfg.cors_origin);
            return;
        }
        Json::Object obj;
        {
            std::shared_lock<std::shared_mutex> rlk(st.model_rw_mtx);
            obj["status"] = "ok";
            obj["loaded"] = (st.model_ptr != nullptr);
            obj["arch"] = st.active_arch;
            obj["model"] = st.model_id;
            obj["position"] = st.cached_position.load(std::memory_order_relaxed);
            if (st.multi_model) {
                obj["models"] = static_cast<int64_t>(st.catalog.size());
            }
        }
        send_json_response(fd, 200, "OK", Json(std::move(obj)).dump(), st.cfg.cors_origin,
                           /*head_only=*/(method == "HEAD"));
        return;
    }

    if (route == "/v1/models") {
        if (method != "GET" && method != "HEAD") {
            send_json_response(fd, 405, "Method Not Allowed",
                               make_openai_error_json("method not allowed"), st.cfg.cors_origin);
            return;
        }
        Json::Array data;
        {
            std::shared_lock<std::shared_mutex> rlk(st.model_rw_mtx);
            if (st.multi_model) {
                for (const auto& entry : st.catalog) {
                    Json::Object m;
                    m["id"] = entry.id;
                    m["object"] = "model";
                    m["owned_by"] = "rawmetal";
                    m["active"] = (st.model_ptr != nullptr && entry.id == st.model_id);
                    data.push_back(Json(std::move(m)));
                }
            } else {
                Json::Object m;
                m["id"] = st.model_id;
                m["object"] = "model";
                m["owned_by"] = "rawmetal";
                data.push_back(Json(std::move(m)));
            }
        }
        Json::Object resp;
        resp["object"] = "list";
        resp["data"] = std::move(data);
        send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), st.cfg.cors_origin,
                           /*head_only=*/(method == "HEAD"));
        return;
    }

    // Exact Anthropic token counting endpoint (zero GPU lock & header-only image dimensions!)
    if (method == "POST" && route == "/v1/messages/count_tokens") {
        Json req;
        try {
            req = parse_json(body, 200000u);
        } catch (const std::exception& ex) {
            Json::Object eo; eo["type"] = "invalid_request_error"; eo["message"] = std::string("Invalid JSON: ") + ex.what();
            Json::Object wrap; wrap["type"] = "error"; wrap["error"] = std::move(eo);
            send_json_response(fd, 400, "Bad Request", Json(std::move(wrap)).dump(), st.cfg.cors_origin);
            return;
        }
        body.clear();
        body.shrink_to_fit();
        if (!req.is_object()) {
            send_json_response(fd, 400, "Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"JSON body must be an object\"}}", st.cfg.cors_origin);
            return;
        }
        const std::string cnt_model_str = (req.contains("model") && req["model"].is_string()) ? req["model"].as_string() : "";
        const ModelCatalogEntry* cnt_target = nullptr;
        if (st.multi_model) {
            if (!st.resolve_catalog_entry(cnt_model_str, cnt_target)) {
                Json::Object eo;
                eo["type"] = "not_found_error";
                eo["message"] = "Model \"" + cnt_model_str + "\" not found. Available: " + st.available_models_hint();
                Json::Object wrap; wrap["type"] = "error"; wrap["error"] = std::move(eo);
                send_json_response(fd, 404, "Not Found", Json(std::move(wrap)).dump(), st.cfg.cors_origin);
                return;
            }
            std::string swap_err;
            if (!ensure_model_loaded_before_lock(st, cnt_target, swap_err)) {
                Json::Object eo; eo["type"] = "api_error"; eo["message"] = swap_err;
                Json::Object wrap; wrap["type"] = "error"; wrap["error"] = std::move(eo);
                send_json_response(fd, 500, "Internal Server Error", Json(std::move(wrap)).dump(), st.cfg.cors_origin);
                return;
            }
        }
        std::vector<ChatMessage> cnt_msgs;
        std::vector<PendingImageRef> cnt_imgs;
        std::vector<std::string> cnt_tools;
        std::vector<size_t> cnt_tool_bps;
        std::string cnt_effort;
        bool cnt_suppress_tools = false;
        std::string cnt_err;
        if (!parse_anthropic_messages_payload(req, cnt_msgs, cnt_imgs, cnt_tools, cnt_tool_bps, cnt_effort, cnt_suppress_tools, cnt_err)) {
            Json::Object eo; eo["type"] = "invalid_request_error"; eo["message"] = cnt_err;
            Json::Object wrap; wrap["type"] = "error"; wrap["error"] = std::move(eo);
            send_json_response(fd, 400, "Bad Request", Json(std::move(wrap)).dump(), st.cfg.cors_origin);
            return;
        }
        std::vector<int> ids;
        {
            std::shared_lock<std::shared_mutex> rlk(st.model_rw_mtx);
            if (st.model_ptr == nullptr) {
                send_json_response(fd, 503, "Service Unavailable", "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"No model loaded\"}}", st.cfg.cors_origin);
                return;
            }
            if (!cnt_imgs.empty()) {
                if (!st.m().has_vision()) {
                    send_json_response(fd, 400, "Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Model does not support image inputs\"}}", st.cfg.cors_origin);
                    return;
                }
                ResolvedImagesState cnt_img_state;
                pre_resolve_cached_image_meta(st, cnt_imgs, cnt_msgs, cnt_img_state);
                if (!cnt_img_state.all_meta_known) {
                    // Header-only image token counting completely OUTSIDE infer_mtx (0 GPU dispatch, 0 ViT weight load!)
                    for (size_t i = 0; i < cnt_imgs.size(); ++i) {
                        if (cnt_img_state.meta_known[i]) continue;
                        try {
                            int n_toks = st.m().count_image_tokens_url(cnt_imgs[i].url, 1280);
                            cnt_msgs[cnt_imgs[i].msg_idx].parts[cnt_imgs[i].part_idx].image_tokens = n_toks;
                        } catch (const std::exception& ex) {
                            Json::Object eo; eo["type"] = "invalid_request_error";
                            eo["message"] = std::string("Image decode failed: ") + ex.what();
                            Json::Object wrap; wrap["type"] = "error"; wrap["error"] = std::move(eo);
                            send_json_response(fd, 400, "Bad Request", Json(std::move(wrap)).dump(), st.cfg.cors_origin);
                            return;
                        }
                    }
                }
            }
            std::vector<size_t> cnt_bps;
            ids = encode_chat_cached(st, cnt_msgs, true, cnt_effort, cnt_tools, nullptr,
                                     /*system_before_tools=*/true, &cnt_bps, cnt_tool_bps);
        }
        Json::Object resp;
        resp["input_tokens"] = static_cast<int64_t>(ids.size());
        send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), st.cfg.cors_origin);
        return;
    }

    // Preemptible shadow pre-prefill endpoints (Anthropic + OpenAI schemas)
    if (method == "POST" && (route == "/v1/messages/prewarm" || route == "/v1/prewarm")) {
        handle_prewarm_request(st, fd, body, route == "/v1/messages/prewarm", client_keep_alive);
        return;
    }

    if (method != "POST" || (route != "/v1/chat/completions" && route != "/v1/completions" &&
                             route != "/v1/messages" && route != "/v1/responses")) {
        send_json_response(fd, 404, "Not Found", make_openai_error_json("not found", "invalid_request_error"), st.cfg.cors_origin);
        return;
    }

    const ApiMode api_mode = (route == "/v1/messages") ? ApiMode::ANTHROPIC_MESSAGES
                           : ((route == "/v1/responses") ? ApiMode::OPENAI_RESPONSES
                           : ((route == "/v1/chat/completions") ? ApiMode::OPENAI_CHAT
                                                                : ApiMode::OPENAI_COMPLETION));
    const bool is_chat = (api_mode != ApiMode::OPENAI_COMPLETION);
    const bool is_anthropic = (api_mode == ApiMode::ANTHROPIC_MESSAGES);
    const bool is_responses = (api_mode == ApiMode::OPENAI_RESPONSES);

    auto send_api_error = [&](int status, const char* status_text, const char* anth_type, const std::string& msg,
                              const char* oai_code = nullptr) {
        if (is_anthropic) {
            Json::Object eo;
            eo["type"] = anth_type;
            eo["message"] = msg;
            Json::Object wrap;
            wrap["type"] = "error";
            wrap["error"] = std::move(eo);
            send_json_response(fd, status, status_text, Json(std::move(wrap)).dump(), st.cfg.cors_origin);
        } else {
            const char* oai_type = (status >= 500) ? "server_error" : "invalid_request_error";
            send_json_response(fd, status, status_text, make_openai_error_json(msg, oai_type, oai_code), st.cfg.cors_origin);
        }
    };

    // Parse and validate request JSON OUTSIDE infer_mtx so malformed requests fail fast with 400
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_api_error(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return;
    }
    // Release raw HTTP request body immediately after parsing (prevents pinning up to 64 MiB during inference!)
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        send_api_error(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return;
    }

    const std::string req_model_str = (req.contains("model") && req["model"].is_string()) ? req["model"].as_string() : "";
    const ModelCatalogEntry* target_entry = nullptr;
    if (st.multi_model && !st.resolve_catalog_entry(req_model_str, target_entry)) {
        send_api_error(404, "Not Found", "not_found_error",
                       "Model \"" + req_model_str + "\" not found. Available: " + st.available_models_hint(),
                       "model_not_found");
        return;
    }

    const bool stream = req["stream"].as_bool(false);
    bool include_usage = false;
    if (req.contains("stream_options") && req["stream_options"].is_object() &&
        req["stream_options"].contains("include_usage")) {
        include_usage = req["stream_options"]["include_usage"].as_bool(false);
    }

    int64_t raw_max_tokens = 4096;
    if (req.contains("max_output_tokens") && req["max_output_tokens"].is_number()) {
        raw_max_tokens = req["max_output_tokens"].as_int(4096);
    } else if (req.contains("max_tokens") && req["max_tokens"].is_number()) {
        raw_max_tokens = req["max_tokens"].as_int(4096);
    } else if (req.contains("max_completion_tokens") && req["max_completion_tokens"].is_number()) {
        raw_max_tokens = req["max_completion_tokens"].as_int(4096);
    }
    if (raw_max_tokens < 0) {
        send_api_error(400, "Bad Request", "invalid_request_error", "max_tokens must be >= 0");
        return;
    }
    const int max_tokens = static_cast<int>(std::min<int64_t>(raw_max_tokens, std::numeric_limits<int>::max()));

    SamplerConfig sc;
    const double raw_temp = req["temperature"].as_double(0.7);
    const int64_t raw_top_k = req["top_k"].as_int(20);
    const double raw_top_p = req["top_p"].as_double(0.95);
    const double raw_pres = req["presence_penalty"].as_double(0.0);
    const double raw_rep  = req["repetition_penalty"].as_double(1.0);
    sc.temperature      = static_cast<float>(std::clamp(raw_temp, 0.0, 100.0));
    sc.top_k            = static_cast<int>(std::clamp<int64_t>(raw_top_k, 0, std::numeric_limits<int>::max()));
    sc.top_p            = static_cast<float>(std::clamp(raw_top_p, 0.0, 1.0));
    sc.presence_penalty = static_cast<float>(std::clamp(raw_pres, -100.0, 100.0));
    sc.repeat_penalty   = static_cast<float>(std::clamp(raw_rep, 0.01, 100.0));
    if (req.contains("seed") && req["seed"].is_number()) {
        sc.seed = static_cast<uint64_t>(req["seed"].as_int());
    } else {
        sc.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }

    // Parse stop sequences (`stop_sequences` for Anthropic, `stop` for OpenAI)
    std::vector<std::string> stop_seqs;
    const char* stop_key = is_anthropic ? "stop_sequences" : "stop";
    if (req.contains(stop_key) && !req[stop_key].is_null()) {
        const Json& sv_root = req[stop_key];
        if (!is_anthropic && sv_root.is_string()) {
            const auto& s = sv_root.as_string();
            if (!s.empty()) stop_seqs.push_back(s);
        } else if (sv_root.is_array()) {
            for (const auto& sv : sv_root.as_array()) {
                if (!sv.is_string()) {
                    send_api_error(400, "Bad Request", "invalid_request_error",
                                   std::string(stop_key) + " array elements must be strings");
                    return;
                }
                if (!sv.as_string().empty() && stop_seqs.size() < 32) {
                    stop_seqs.push_back(sv.as_string());
                }
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           is_anthropic ? "stop_sequences must be an array of strings"
                                        : "stop must be a string or array of strings");
            return;
        }
    }

    std::string effort = "none";
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    bool system_before_tools = is_anthropic;
    bool suppress_tools = false;
    ToolSchemaMap tool_schemas = extract_tool_schemas(req);

    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<int> completion_prompt_ids;
    std::string completion_raw_text;
    bool completion_is_token_ids = false;

    if (is_anthropic) {
        std::string parse_err;
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
        if (suppress_tools) tool_schemas.clear();
    } else if (is_responses) {
        std::string parse_err;
        if (!parse_openai_responses_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                            effort, system_before_tools, suppress_tools, parse_err)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
        if (suppress_tools) tool_schemas.clear();
    } else if (is_chat) {
        std::string parse_err;
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
        if (suppress_tools) tool_schemas.clear();
    } else {
        if (!req.contains("prompt")) {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt is required");
            return;
        }
        const Json& jp = req["prompt"];
        if (jp.is_string()) {
            completion_raw_text = jp.as_string();
        } else if (jp.is_array() && !jp.as_array().empty()) {
            const auto& arr = jp.as_array();
            if (arr[0].is_string()) {
                for (const auto& el : arr) {
                    if (!el.is_string()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return;
                    }
                    completion_raw_text += el.as_string();
                }
            } else if (arr[0].is_int()) {
                completion_is_token_ids = true;
                completion_prompt_ids.reserve(arr.size());
                for (const auto& el : arr) {
                    if (!el.is_int()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return;
                    }
                    completion_prompt_ids.push_back(static_cast<int>(el.as_int()));
                }
            } else {
                send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a string or array");
                return;
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a non-empty string or array");
            return;
        }
    }
    effort = normalize_effort_string(effort);
    const bool thinking_enabled = (effort != "none");
    const bool allow_tool_parsing = is_chat && !tools_json.empty() && !suppress_tools;

    // Release parsed JSON DOM BEFORE any model swap or GPU lock!
    req = Json(nullptr);

    // Signal waiting urgent request BEFORE model swap / infer_mtx so keep-warm & /prewarm yield immediately
    struct UrgentWaitGuard {
        std::atomic<int>& counter;
        bool active = true;
        explicit UrgentWaitGuard(std::atomic<int>& c) : counter(c) {
            counter.fetch_add(1, std::memory_order_acq_rel);
        }
        void release() {
            if (active) {
                counter.fetch_sub(1, std::memory_order_acq_rel);
                active = false;
            }
        }
        ~UrgentWaitGuard() { release(); }
    } urgent_guard(st.urgent_requests);

    // In multi-model mode, load or swap to the requested model BEFORE pre-tokenization
    if (st.multi_model && target_entry != nullptr) {
        std::string swap_err;
        if (!ensure_model_loaded_before_lock(st, target_entry, swap_err)) {
            send_api_error(500, "Internal Server Error", "api_error", swap_err);
            return;
        }
    }

    // Tokenize text-only & cached-image chat/completion prompts OUTSIDE infer_mtx under shared_lock
    // so tokenization overlaps with in-flight GPU work and invalid/overlong requests fail fast.
    ResolvedImagesState img_state;
    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    bool pre_tokenized = false;
    std::string active_model_id_out;
    {
        std::shared_lock<std::shared_mutex> rlk(st.model_rw_mtx);
        if (st.model_ptr != nullptr && (!st.multi_model || target_entry == nullptr || st.model_id == target_entry->id)) {
            active_model_id_out = st.model_id;
            if (is_chat) {
                if (!pending_images.empty()) {
                    pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);
                }
                if (pending_images.empty() || img_state.all_meta_known) {
                    pre_prompt_ids = encode_chat_cached(
                        st, msgs, true, effort, tools_json, &pre_sys_prefix_len,
                        system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
                    pre_tokenized = true;
                }
            } else {
                if (completion_is_token_ids) {
                    const int V = st.m().info().vocab_size;
                    for (int tid : completion_prompt_ids) {
                        if (tid < 0 || tid >= V) {
                            send_api_error(400, "Bad Request", "invalid_request_error", "prompt token ID out of range");
                            return;
                        }
                    }
                    pre_prompt_ids = completion_prompt_ids;
                } else {
                    pre_prompt_ids = st.t().encode(completion_raw_text, true);
                }
                pre_tokenized = true;
            }
            if (pre_tokenized) {
                if (pre_prompt_ids.empty()) {
                    send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
                    return;
                }
                if (pre_prompt_ids.size() > static_cast<size_t>(st.m().info().max_seq_len)) {
                    send_api_error(400, "Bad Request", "invalid_request_error",
                                   make_context_exceeded_msg(pre_prompt_ids.size(), st.m().info().max_seq_len),
                                   "context_length_exceeded");
                    return;
                }
            }
        }
    }

    std::string resp_model_id = ((is_anthropic || is_responses) && !req_model_str.empty())
        ? req_model_str : active_model_id_out;

    // Ordered output block record (shared by Anthropic /v1/messages & OpenAI /v1/responses)
    struct AnthOutBlock {
        enum class Kind { THINKING, TEXT, TOOL_USE } kind;
        std::string text;
        ToolCall tool;
        std::string item_id;
    };

    // Outputs materialized under infer_mtx and serialized/sent AFTER releasing infer_mtx!
    bool has_deferred_error = false;
    int deferred_err_status = 500;
    const char* deferred_err_status_text = "Internal Server Error";
    const char* deferred_err_anth_type = "api_error";
    const char* deferred_err_oai_code = nullptr;
    std::string deferred_err_msg;
    bool headers_sent = false;
    bool conn_ok = true;
    bool completed_ok = false;
    bool want_disk_save = false;
    // Declared before infer_lk and after ConnGuard so background SSE socket writes never block infer_mtx
    // and always drain/join cleanly before ConnGuard closes fd!
    AsyncSseWriter sse_writer;

    size_t prompt_len_out = 0;
    int start_idx_out = 0;
    int max_cache_created_pos_out = 0;
    int gen_count_out = 0;
    int reasoning_gen_count_out = 0;
    std::string req_id_out;
    int64_t created_out = 0;
    std::string finish_reason_out = "length";
    bool hit_stop_out = false;
    std::string matched_stop_seq_out;
    std::string full_reasoning_out;
    std::string full_content_out;
    std::vector<ToolCall> emitted_tools_out;
    std::vector<AnthOutBlock> anth_blocks_out;
    std::string deferred_final_sse;

    // Anthropic SSE block tracking shared across decode & unlocked final framing
    enum class AnthBlock { NONE, THINKING, TEXT };
    AnthBlock anth_open_out = AnthBlock::NONE;
    int anth_block_idx_out = 0;

    // OpenAI /v1/responses SSE item tracking shared across decode & unlocked final framing
    enum class RespItemKind { NONE, REASONING, MESSAGE };
    RespItemKind resp_open_out = RespItemKind::NONE;
    int resp_output_idx_out = 0;
    int resp_seq_out = 0;
    std::string resp_open_item_id_out;
    std::string resp_open_text_out;

    const bool detect_fin = (!stream && client_keep_alive);

    {
        // Serialize all GPU/Metal/vision/state access across concurrent HTTP connections
        std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
        urgent_guard.release();
        struct ReqEndGuard {
            ServerState& st;
            ~ReqEndGuard() {
                if (st.model_ptr) {
                    st.m().set_prefill_cancel_check({});
                    st.m().set_max_spec_tokens(0);
                }
                st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                         std::memory_order_relaxed);
            }
        } req_end_guard{st};
        if (is_client_disconnected(fd, detect_fin) || g_shutdown_requested.load(std::memory_order_relaxed)) {
            return;
        }
        bool model_dirty = false;

        try {
            // Re-verify active model under infer_mtx in case another concurrent request swapped models
            // between pre-tokenization and acquiring infer_mtx!
            if (st.multi_model && target_entry != nullptr &&
                (st.model_ptr == nullptr || st.model_id != target_entry->id)) {
                std::string swap_err;
                if (!swap_model_under_infer_lock(st, *target_entry, swap_err)) {
                    has_deferred_error = true;
                    deferred_err_status = 500;
                    deferred_err_status_text = "Internal Server Error";
                    deferred_err_anth_type = "api_error";
                    deferred_err_msg = std::move(swap_err);
                } else {
                    pre_tokenized = false;
                    if (is_chat && !pending_images.empty()) {
                        pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);
                    }
                }
            }
            if (!has_deferred_error) {
                active_model_id_out = st.model_id;
                if (resp_model_id.empty()) resp_model_id = active_model_id_out;
            }

            double vis_ms = 0.0;
            if (!has_deferred_error) {
                std::string img_err;
                if (!encode_missing_image_meta(st, pending_images, msgs, img_state, vis_ms, img_err)) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = std::move(img_err);
                }
            }

            if (!has_deferred_error) {
                const size_t total_req_images = pending_images.size();
                size_t sys_prefix_len = pre_sys_prefix_len;
                std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
                std::vector<int> prompt_ids;
                if (pre_tokenized) {
                    prompt_ids = std::move(pre_prompt_ids);
                } else {
                    if (is_chat) {
                        prompt_ids = encode_chat_cached(
                            st, msgs, true, effort, tools_json, &sys_prefix_len,
                            system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
                    } else if (completion_is_token_ids) {
                        const int V = st.m().info().vocab_size;
                        bool bad_tid = false;
                        for (int tid : completion_prompt_ids) {
                            if (tid < 0 || tid >= V) { bad_tid = true; break; }
                        }
                        if (bad_tid) {
                            has_deferred_error = true;
                            deferred_err_status = 400;
                            deferred_err_status_text = "Bad Request";
                            deferred_err_anth_type = "invalid_request_error";
                            deferred_err_msg = "prompt token ID out of range";
                        } else {
                            prompt_ids = completion_prompt_ids;
                        }
                    } else {
                        prompt_ids = st.t().encode(completion_raw_text, true);
                    }
                    if (!has_deferred_error && prompt_ids.empty()) {
                        has_deferred_error = true;
                        deferred_err_status = 400;
                        deferred_err_status_text = "Bad Request";
                        deferred_err_anth_type = "invalid_request_error";
                        deferred_err_msg = "empty prompt";
                    } else if (!has_deferred_error && prompt_ids.size() > static_cast<size_t>(st.m().info().max_seq_len)) {
                        has_deferred_error = true;
                        deferred_err_status = 400;
                        deferred_err_status_text = "Bad Request";
                        deferred_err_anth_type = "invalid_request_error";
                        deferred_err_oai_code = "context_length_exceeded";
                        deferred_err_msg = make_context_exceeded_msg(prompt_ids.size(), st.m().info().max_seq_len);
                    }
                }

                if (!has_deferred_error) {
                    const auto& req_image_hashes = img_state.hashes;
                    // Restore longest matching prefix from live GPU state -> RAM snapshot ring -> SSD prefix cache
                    PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                                  /*allow_exact_match=*/false, model_dirty);
                    const int start_idx = pr.start_idx;
                    const size_t reused_images = pr.reused_images;
                    const double restore_ms = pr.restore_ms;
                    const char* restore_src = pr.src;

                    // Materialize EncodedImages ONLY for uncached tail images >= reused_images (0 GPU ViT on cached history!)
                    std::vector<EncodedImage> new_images;
                    {
                        std::string img_err;
                        if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                                         new_images, vis_ms, img_err)) {
                            model_dirty = false;
                            has_deferred_error = true;
                            deferred_err_status = 400;
                            deferred_err_status_text = "Bad Request";
                            deferred_err_anth_type = "invalid_request_error";
                            deferred_err_msg = std::move(img_err);
                        }
                    }

                    if (!has_deferred_error) {
                        Sampler sampler(sc);
                        for (int id : prompt_ids) sampler.observe(id);

                        auto t_req = std::chrono::steady_clock::now();
                        StepStats pf_stats{};
                        int argmax_tok = 0;
                        const float* logits = nullptr;

                        // Collect mid-prefill snapshot cut points:
                        // (a) leading system+tools prefix (pin_priority=3, + optional disk cache)
                        // (b) explicit cache_control breakpoints (pin_priority=3)
                        // Tier turn snapshots so long agentic sessions (tools>0, >=1024 tok) keep priority=2
                        // while short background utility calls (tools=0, <512 tok, e.g. title generation) get priority=0
                        // and never evict active agentic session snapshots from the RAM ring.
                        const int turn_pin_prio = ((!tools_json.empty() && prompt_ids.size() >= 1024) || prompt_ids.size() >= 4096)
                            ? 2
                            : ((tools_json.empty() && prompt_ids.size() < 512) ? 0 : 1);
                        struct PrefillCut {
                            int pos = 0;
                            bool save_disk = false;
                            int pin_priority = 3;
                            bool explicit_cache_control = false;
                        };
                        std::vector<PrefillCut> cuts;
                        if (is_chat && sys_prefix_len >= 128 && sys_prefix_len < prompt_ids.size() &&
                            static_cast<int>(sys_prefix_len) > start_idx) {
                            bool save_sys_disk = st.disk_cache.enabled() &&
                                                 static_cast<int>(sys_prefix_len) >= st.cfg.min_disk_cache_tokens;
                            cuts.push_back(PrefillCut{static_cast<int>(sys_prefix_len), save_sys_disk, 3, false});
                        }
                        for (size_t bp : cache_breakpoints) {
                            if (bp >= 16 && bp < prompt_ids.size() && static_cast<int>(bp) > start_idx) {
                                cuts.push_back(PrefillCut{static_cast<int>(bp), false, 3, true});
                            }
                        }
                        std::sort(cuts.begin(), cuts.end(), [](const PrefillCut& a, const PrefillCut& b) { return a.pos < b.pos; });
                        std::vector<PrefillCut> merged_cuts;
                        for (const auto& c : cuts) {
                            if (!merged_cuts.empty() && c.pos == merged_cuts.back().pos) {
                                merged_cuts.back().save_disk = merged_cuts.back().save_disk || c.save_disk;
                                merged_cuts.back().pin_priority = std::max(merged_cuts.back().pin_priority, c.pin_priority);
                                merged_cuts.back().explicit_cache_control =
                                    merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                            } else if (!merged_cuts.empty() && (c.pos - merged_cuts.back().pos) < 64) {
                                const bool merge_cc = merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                                if (c.save_disk && !merged_cuts.back().save_disk) merged_cuts.back() = c;
                                merged_cuts.back().explicit_cache_control = merge_cc;
                            } else {
                                merged_cuts.push_back(c);
                            }
                        }
                        if (merged_cuts.size() > 4) {
                            // Keep first (static system / sys+tools) + latest 3 breakpoints so we stay within the 6-slot ring
                            std::vector<PrefillCut> trimmed;
                            trimmed.push_back(merged_cuts.front());
                            for (size_t k = merged_cuts.size() - 3; k < merged_cuts.size(); ++k) {
                                trimmed.push_back(merged_cuts[k]);
                            }
                            merged_cuts = std::move(trimmed);
                        }

                        const int img_tok = st.m().image_token_id();

                        auto salvage_prefill_prefix = [&](int done_pos) {
                            done_pos = std::clamp(done_pos, 0, static_cast<int>(prompt_ids.size()));
                            int salvaged_toks = 0;
                            // Never pin or keep a mid-image cut (rope_delta/image count would be misaligned); reset live state cleanly
                            if (is_mid_image_cut(prompt_ids, img_tok, done_pos)) {
                                st.m().reset();
                                st.state_tokens.clear();
                                st.state_image_hashes.clear();
                                st.cached_position.store(0, std::memory_order_relaxed);
                            } else {
                                const size_t done_imgs = std::min(req_image_hashes.size(),
                                                                  reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, done_pos));
                                st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + done_pos);
                                st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + done_imgs);
                                st.cached_position.store(st.m().position(), std::memory_order_relaxed);
                                if (done_pos >= 32 && done_pos == st.m().position()) {
                                    st.m().save_ram_snapshot(st.state_tokens, st.state_image_hashes, turn_pin_prio);
                                }
                                salvaged_toks = done_pos;
                            }
                            model_dirty = false;
                            std::fprintf(stderr, "[req] prefill cancelled salvaged=%d tok (prompt=%zu, cached=%d[%s], api=%s)\n",
                                         salvaged_toks, prompt_ids.size(), start_idx, restore_src,
                                         is_anthropic ? "anthropic" : (is_responses ? "responses" : (is_chat ? "openai" : "completions")));
                            std::fflush(stderr);
                        };

                        // Flush HTTP 200 SSE headers BEFORE prefill starts (all validation/tokenization/images
                        // have already succeeded) so periodic `: keep-alive\n\n` pings during long prefills
                        // immediately elicit TCP RST/EPIPE on normal client close() (TCP FIN) while keeping
                        // valid SHUT_WR half-closed streaming clients and reverse proxies alive.
                        auto last_sse_send = SteadyClock::now();
                        bool prefill_aborted = false;
                        if (is_client_disconnected(fd, detect_fin) || g_shutdown_requested.load(std::memory_order_relaxed)) {
                            conn_ok = false;
                            salvage_prefill_prefix(start_idx);
                            prefill_aborted = true;
                        } else if (stream && !headers_sent) {
                            std::string sse_hdr =
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: text/event-stream\r\n"
                                "Cache-Control: no-cache\r\n";
                            if (!st.cfg.cors_origin.empty()) {
                                sse_hdr += "Access-Control-Allow-Origin: " + st.cfg.cors_origin + "\r\n";
                            }
                            sse_hdr += "Connection: close\r\n\r\n";
                            sse_writer.start(fd);
                            if (!sse_writer.enqueue(std::move(sse_hdr))) {
                                conn_ok = false;
                                salvage_prefill_prefix(start_idx);
                                prefill_aborted = true;
                            } else {
                                headers_sent = true;
                                last_sse_send = SteadyClock::now();
                            }
                        }

                        // Register mid-prefill disconnect/shutdown cancel hook so long prefills abort cleanly
                        // on both TCP RST and normal client close() (TCP FIN) without breaking SHUT_WR.
                        auto check_prefill_cancel = [&]() -> bool {
                            if (g_shutdown_requested.load(std::memory_order_relaxed)) return true;
                            if (is_client_disconnected(fd, detect_fin)) {
                                conn_ok = false;
                                return true;
                            }
                            if (stream && headers_sent) {
                                if (!sse_writer.ok()) {
                                    conn_ok = false;
                                    return true;
                                }
                                auto now = SteadyClock::now();
                                if (now - last_sse_send >= std::chrono::milliseconds(200)) {
                                    if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                        conn_ok = false;
                                        return true;
                                    }
                                    last_sse_send = now;
                                }
                            }
                            return false;
                        };
                        st.m().set_prefill_cancel_check(check_prefill_cancel);

                        int cur_pos = start_idx;
                        int max_cache_created_pos = start_idx;
                        size_t img_cursor = 0;
                        if (!prefill_aborted) {
                            const size_t new_pf_toks = prompt_ids.size() - static_cast<size_t>(start_idx);
                            std::fprintf(stderr, "[req] prefill prompt=%zu (cached=%d[%s], new=%zu, tools=%zu, stream=%d, api=%s)...\n",
                                         prompt_ids.size(), start_idx, restore_src, new_pf_toks, tools_json.size(),
                                         stream ? 1 : 0, is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                            std::fflush(stderr);
                        }
                        for (const auto& cut : merged_cuts) {
                            if (prefill_aborted) break;
                            if (check_prefill_cancel()) {
                                salvage_prefill_prefix(cur_pos);
                                prefill_aborted = true;
                                break;
                            }
                            StepStats seg_stats{};
                            const size_t seg_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, cut.pos);
                            run_prefill_segment(st.m(), prompt_ids.data() + cur_pos, cut.pos - cur_pos,
                                                new_images, img_cursor, seg_imgs, nullptr, &seg_stats);
                            pf_stats.gpu_ms += seg_stats.gpu_ms;
                            if (st.m().was_prefill_cancelled()) {
                                salvage_prefill_prefix(st.m().position());
                                prefill_aborted = true;
                                break;
                            }
                            img_cursor += seg_imgs;
                            cur_pos = cut.pos;

                            std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                            const size_t n_hashes = std::min(req_image_hashes.size(), reused_images + img_cursor);
                            std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                            bool cut_ram_saved = st.m().save_ram_snapshot(seg_toks, seg_hashes, cut.pin_priority);
                            bool cut_disk_saved = false;
                            if (cut.save_disk) {
                                cut_disk_saved = st.disk_cache.save(st.m(), seg_toks, seg_hashes,
                                                                    /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                            }
                            if (cut.explicit_cache_control && (cut_ram_saved || cut_disk_saved)) {
                                max_cache_created_pos = std::max(max_cache_created_pos, cur_pos);
                            }
                        }

                        if (!prefill_aborted && check_prefill_cancel()) {
                            salvage_prefill_prefix(cur_pos);
                            prefill_aborted = true;
                        }

                        bool saved_n_minus_1 = false;
                        if (!prefill_aborted) {
                            const int tail_len = static_cast<int>(prompt_ids.size()) - cur_pos;
                            const bool last_tok_is_img = (img_tok >= 0 && !prompt_ids.empty() && prompt_ids.back() == img_tok);
                            const size_t rem_imgs = (img_cursor < new_images.size()) ? (new_images.size() - img_cursor) : 0;
                            if (tail_len >= 256 && prompt_ids.size() >= 256 && !last_tok_is_img) {
                                // Split long tail into [cur_pos .. split_pos-1] + trailing [split_pos .. N-1] so we pin a
                                // snapshot strictly before prompt_ids.size(). On chat models whose generation prompt appends
                                // `<think>...` (Qwen 3/3.5/3.8/4) or `<|channel>thought` (Gemma 4), pinning right BEFORE
                                // `<think>` / `<|channel>` guarantees ~99% RAM/disk prefix cache hits on follow-up user turns
                                // (where Qwen strips `<think>` from earlier assistant messages) AND on effort toggles!
                                int split_pos = static_cast<int>(prompt_ids.size()) - 1;
                                if (is_chat) {
                                    const int scan_from = std::max(cur_pos + 1, static_cast<int>(prompt_ids.size()) - 12);
                                    for (int k = static_cast<int>(prompt_ids.size()) - 1; k >= scan_from; --k) {
                                        std::string piece = st.t().decode_token(prompt_ids[static_cast<size_t>(k)], false);
                                        if (piece == "<think>" || piece == "<|channel>") {
                                            if (!is_mid_image_cut(prompt_ids, img_tok, k) &&
                                                count_images_in_span(prompt_ids, req_image_hashes, img_tok, k, static_cast<int>(prompt_ids.size())) == 0) {
                                                split_pos = k;
                                            }
                                            break;
                                        }
                                    }
                                }
                                const int head_len = split_pos - cur_pos;
                                const int rem_tail = static_cast<int>(prompt_ids.size()) - split_pos;
                                StepStats tail_stats{};
                                run_prefill_segment(
                                    st.m(),
                                    prompt_ids.data() + cur_pos,
                                    head_len,
                                    new_images,
                                    img_cursor, rem_imgs,
                                    nullptr,
                                    &tail_stats
                                );
                                pf_stats.gpu_ms += tail_stats.gpu_ms;
                                if (st.m().was_prefill_cancelled() || check_prefill_cancel()) {
                                    salvage_prefill_prefix(st.m().position());
                                    prefill_aborted = true;
                                } else {
                                    if (split_pos == st.m().position()) {
                                        std::vector<int> pre_toks(prompt_ids.begin(), prompt_ids.begin() + split_pos);
                                        (void)st.m().save_ram_snapshot(pre_toks, req_image_hashes, turn_pin_prio);
                                        if (st.disk_cache.enabled() && tail_len >= st.cfg.min_disk_cache_tokens) {
                                            (void)st.disk_cache.save(st.m(), pre_toks, req_image_hashes,
                                                                     /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                                        }
                                        saved_n_minus_1 = true;
                                    }
                                    StepStats last_stats{};
                                    logits = run_prefill_segment(
                                        st.m(),
                                        prompt_ids.data() + split_pos,
                                        rem_tail,
                                        new_images,
                                        new_images.size(), 0,
                                        sampler.is_greedy() ? &argmax_tok : nullptr,
                                        &last_stats
                                    );
                                    pf_stats.gpu_ms += last_stats.gpu_ms;
                                    if (st.m().was_prefill_cancelled()) {
                                        salvage_prefill_prefix(st.m().position());
                                        prefill_aborted = true;
                                    }
                                }
                            } else {
                                StepStats tail_stats{};
                                logits = run_prefill_segment(
                                    st.m(),
                                    prompt_ids.data() + cur_pos,
                                    tail_len,
                                    new_images,
                                    img_cursor, rem_imgs,
                                    sampler.is_greedy() ? &argmax_tok : nullptr,
                                    &tail_stats
                                );
                                pf_stats.gpu_ms += tail_stats.gpu_ms;
                                if (st.m().was_prefill_cancelled()) {
                                    salvage_prefill_prefix(st.m().position());
                                    prefill_aborted = true;
                                }
                            }
                        }

                        if (!prefill_aborted) {
                            st.m().set_prefill_cancel_check({});
                            st.state_tokens = prompt_ids;
                            st.state_image_hashes = req_image_hashes;
                            st.cached_position.store(st.m().position(), std::memory_order_relaxed);

                            // (c) Pin RAM snapshot right after prefill / before assistant generation
                            // so 1-token assistant re-tokenization drift rolls back in ~0.18 ms!
                            // Skip when we already pinned N-1 above (1 token earlier) to save a ring slot.
                            if (!saved_n_minus_1 && st.state_tokens.size() >= 32 &&
                                static_cast<int>(st.state_tokens.size()) == st.m().position()) {
                                st.m().save_ram_snapshot(st.state_tokens, st.state_image_hashes, turn_pin_prio);
                            }

                            // Clamp max_tokens to remaining KV capacity so decode never overflows max_seq_len mid-stream
                            const int remaining_ctx = std::max(0, st.m().info().max_seq_len - st.m().position());
                            const int eff_max_tokens = std::min(max_tokens, remaining_ctx);

                            int next_tok = 0;
                            if (eff_max_tokens > 0) {
                                next_tok = sampler.is_greedy() ? argmax_tok : sampler.sample(logits, st.m().info().vocab_size);
                            }
                            auto t_first = std::chrono::steady_clock::now();
                            double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_req).count() + restore_ms + vis_ms;

                            const uint64_t rseq = st.req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
                            const std::string rseq_tag = std::to_string(st.server_epoch) + "_" + std::to_string(rseq);
                            std::string req_id = (is_anthropic ? "msg_" : (is_responses ? "resp_" : (is_chat ? "chatcmpl-" : "cmpl-"))) +
                                                 rseq_tag;
                            int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count();

                            conn_ok = true;
                            if (stream && !headers_sent) {
                                std::string sse_hdr =
                                    "HTTP/1.1 200 OK\r\n"
                                    "Content-Type: text/event-stream\r\n"
                                    "Cache-Control: no-cache\r\n";
                                if (!st.cfg.cors_origin.empty()) {
                                    sse_hdr += "Access-Control-Allow-Origin: " + st.cfg.cors_origin + "\r\n";
                                }
                                sse_hdr += "Connection: close\r\n\r\n";
                                sse_writer.start(fd);
                                if (!sse_writer.enqueue(std::move(sse_hdr))) {
                                    conn_ok = false;
                                } else {
                                    headers_sent = true;
                                    last_sse_send = SteadyClock::now();
                                }
                            }

                            // Streaming & non-streaming state machine for reasoning_content + content + tool_calls + stop sequences!
                            enum class OutMode { THINKING, CONTENT, TOOL_CALL };
                            const std::string& m_arch = st.m().info().arch;
                            const bool is_inkling = (m_arch == "inkling2");
                            const bool is_gemma4  = (m_arch == "gemma4");
                            // Only Qwen 3/3.5/3.8/4 templates pre-open `<think>\n` in the prompt when thinking is enabled.
                            // All other families (Gemma 2/3/4, Llama 3/4, Mistral, Qwen 2, DeepSeek, GLM-4) start in CONTENT
                            // and dynamically enter THINKING if the model emits `<think>` (or `<|channel>thought\n` on Gemma 4).
                            const bool prompt_opens_think =
                                (m_arch == "qwen38" || m_arch == "qwen4exp" ||
                                 m_arch == "qwen3_5" || m_arch == "qwen3_5_moe" ||
                                 m_arch == "qwen3" || m_arch == "qwen3_moe");
                            OutMode mode = (is_chat && thinking_enabled && prompt_opens_think) ? OutMode::THINKING : OutMode::CONTENT;
                            std::string pending;
                            std::string tool_buf;
                            std::string utf8_reasoning_buf;
                            std::string utf8_content_buf;
                            std::string stop_buf;
                            std::string full_reasoning;
                            std::string full_content;
                            std::vector<ToolCall> emitted_tools;
                            std::vector<AnthOutBlock> anth_blocks;
                            bool strip_post_think_nl = false;
                            bool hit_stop = false;
                            std::string matched_stop_seq;
                            std::string finish_reason = "length";

                            // Anthropic SSE state (strict sequential content_block indices + thinking/text/tool_use events)
                            AnthBlock anth_open = AnthBlock::NONE;
                            int anth_block_idx = 0;

                            // OpenAI /v1/responses SSE state (strict sequential output_index & sequence_number)
                            RespItemKind resp_open = RespItemKind::NONE;
                            int resp_output_idx = 0;
                            int resp_seq = 0;
                            std::string resp_open_item_id;
                            std::string resp_open_text;

                            // Reusable SSE output buffer: coalesces all frames emitted in a speculative batch into one send()
                            // and formats per-token text/thinking deltas directly without intermediate Json::Object allocations.
                            std::string sse_buf;
                            if (stream) sse_buf.reserve(4096);
                            bool defer_sse_flush = false;

                            std::string oai_prefix;
                            std::string oai_suffix;
                            if (stream && !is_anthropic && !is_responses) {
                                oai_prefix.reserve(64);
                                oai_prefix += "data: {\"choices\":[{\"";
                                oai_prefix += is_chat ? "delta\":" : "text\":";
                                oai_suffix.reserve(192);
                                oai_suffix += ",\"finish_reason\":null,\"index\":0}],\"created\":";
                                oai_suffix += std::to_string(created);
                                oai_suffix += ",\"id\":";
                                Json::escape_string_into(oai_suffix, req_id);
                                oai_suffix += ",\"model\":";
                                Json::escape_string_into(oai_suffix, active_model_id_out);
                                oai_suffix += ",\"object\":\"";
                                oai_suffix += is_chat ? "chat.completion.chunk" : "text_completion";
                                oai_suffix += "\"}\n\n";
                            }

                            auto flush_sse = [&]() -> bool {
                                if (!stream || sse_buf.empty()) return conn_ok;
                                if (!conn_ok) {
                                    sse_buf.clear();
                                    return false;
                                }
                                // Non-blocking handoff to AsyncSseWriter (0 ms TCP wait while holding infer_mtx!)
                                std::string payload;
                                payload.swap(sse_buf);
                                sse_buf.reserve(4096);
                                if (!sse_writer.enqueue(std::move(payload))) {
                                    conn_ok = false;
                                    return false;
                                }
                                last_sse_send = SteadyClock::now();
                                return true;
                            };

                            auto send_anth_event = [&](const char* event_name, Json::Object payload) -> bool {
                                if (!conn_ok) return false;
                                if (!stream) {
                                    if (is_client_disconnected(fd, detect_fin)) {
                                        conn_ok = false;
                                        return false;
                                    }
                                    return true;
                                }
                                sse_buf += "event: ";
                                sse_buf += event_name;
                                sse_buf += "\ndata: ";
                                Json(std::move(payload)).dump_into(sse_buf);
                                sse_buf += "\n\n";
                                return defer_sse_flush ? true : flush_sse();
                            };

                            auto send_resp_event = [&](const char* event_name, Json::Object payload) -> bool {
                                if (!conn_ok) return false;
                                if (!stream) {
                                    if (is_client_disconnected(fd, detect_fin)) {
                                        conn_ok = false;
                                        return false;
                                    }
                                    return true;
                                }
                                payload["type"] = event_name;
                                payload["sequence_number"] = static_cast<int64_t>(resp_seq++);
                                sse_buf += "event: ";
                                sse_buf += event_name;
                                sse_buf += "\ndata: ";
                                Json(std::move(payload)).dump_into(sse_buf);
                                sse_buf += "\n\n";
                                return defer_sse_flush ? true : flush_sse();
                            };

                            auto close_resp_item = [&]() {
                                if (!is_responses || !stream || !conn_ok || resp_open == RespItemKind::NONE) return;
                                if (resp_open == RespItemKind::REASONING) {
                                    Json::Object td;
                                    td["item_id"] = resp_open_item_id;
                                    td["output_index"] = resp_output_idx;
                                    td["summary_index"] = 0;
                                    td["text"] = resp_open_text;
                                    send_resp_event("response.reasoning_summary_text.done", std::move(td));

                                    Json::Object part;
                                    part["type"] = "summary_text";
                                    part["text"] = resp_open_text;
                                    Json::Object pd;
                                    pd["item_id"] = resp_open_item_id;
                                    pd["output_index"] = resp_output_idx;
                                    pd["summary_index"] = 0;
                                    pd["part"] = part;
                                    send_resp_event("response.reasoning_summary_part.done", std::move(pd));

                                    Json::Array summary;
                                    summary.push_back(Json(std::move(part)));
                                    Json::Object item;
                                    item["id"] = resp_open_item_id;
                                    item["type"] = "reasoning";
                                    item["status"] = "completed";
                                    item["summary"] = std::move(summary);
                                    Json::Object od;
                                    od["output_index"] = resp_output_idx;
                                    od["item"] = std::move(item);
                                    send_resp_event("response.output_item.done", std::move(od));
                                } else if (resp_open == RespItemKind::MESSAGE) {
                                    Json::Object td;
                                    td["item_id"] = resp_open_item_id;
                                    td["output_index"] = resp_output_idx;
                                    td["content_index"] = 0;
                                    td["text"] = resp_open_text;
                                    send_resp_event("response.output_text.done", std::move(td));

                                    Json::Object part;
                                    part["type"] = "output_text";
                                    part["text"] = resp_open_text;
                                    part["annotations"] = Json::Array{};
                                    Json::Object pd;
                                    pd["item_id"] = resp_open_item_id;
                                    pd["output_index"] = resp_output_idx;
                                    pd["content_index"] = 0;
                                    pd["part"] = part;
                                    send_resp_event("response.content_part.done", std::move(pd));

                                    Json::Array content;
                                    content.push_back(Json(std::move(part)));
                                    Json::Object item;
                                    item["id"] = resp_open_item_id;
                                    item["type"] = "message";
                                    item["status"] = "completed";
                                    item["role"] = "assistant";
                                    item["content"] = std::move(content);
                                    Json::Object od;
                                    od["output_index"] = resp_output_idx;
                                    od["item"] = std::move(item);
                                    send_resp_event("response.output_item.done", std::move(od));
                                }
                                ++resp_output_idx;
                                resp_open = RespItemKind::NONE;
                                resp_open_item_id.clear();
                                resp_open_text.clear();
                            };

                            auto close_anth_block = [&]() {
                                if (!is_anthropic || !stream || !conn_ok || anth_open == AnthBlock::NONE) return;
                                if (anth_open == AnthBlock::THINKING) {
                                    Json::Object sd;
                                    sd["type"] = "signature_delta";
                                    sd["signature"] = "rawmetal";
                                    Json::Object ev;
                                    ev["type"] = "content_block_delta";
                                    ev["index"] = anth_block_idx;
                                    ev["delta"] = std::move(sd);
                                    send_anth_event("content_block_delta", std::move(ev));
                                }
                                Json::Object stop_ev;
                                stop_ev["type"] = "content_block_stop";
                                stop_ev["index"] = anth_block_idx;
                                send_anth_event("content_block_stop", std::move(stop_ev));
                                ++anth_block_idx;
                                anth_open = AnthBlock::NONE;
                            };

                            auto send_sse_delta = [&](Json::Object delta) -> bool {
                                if (!conn_ok) return false;
                                if (!stream) {
                                    if (is_client_disconnected(fd, detect_fin)) {
                                        conn_ok = false;
                                        return false;
                                    }
                                    return true;
                                }
                                Json::Object ch;
                                ch["index"] = 0;
                                if (is_chat) ch["delta"] = std::move(delta);
                                else ch["text"] = delta.count("content") ? delta["content"].as_string() : "";
                                ch["finish_reason"] = nullptr;
                                Json::Array choices;
                                choices.push_back(Json(std::move(ch)));
                                Json::Object chunk;
                                chunk["id"] = req_id;
                                chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                                chunk["created"] = created;
                                chunk["model"] = active_model_id_out;
                                chunk["choices"] = std::move(choices);
                                sse_buf += "data: ";
                                Json(std::move(chunk)).dump_into(sse_buf);
                                sse_buf += "\n\n";
                                return defer_sse_flush ? true : flush_sse();
                            };

                            // Accurate Anthropic prompt caching accounting (conserves input + cache_creation + cache_read == prompt_ids.size())
                            const int64_t anth_cache_read = static_cast<int64_t>(start_idx);
                            const int64_t anth_cache_create = std::max<int64_t>(
                                0, static_cast<int64_t>(max_cache_created_pos) - static_cast<int64_t>(start_idx));
                            const int64_t anth_uncached_in = std::max<int64_t>(
                                0, static_cast<int64_t>(prompt_ids.size()) - anth_cache_read - anth_cache_create);

                            // Emit initial SSE framing
                            if (stream && conn_ok) {
                                if (is_anthropic) {
                                    Json::Object u;
                                    u["input_tokens"] = anth_uncached_in;
                                    u["cache_creation_input_tokens"] = anth_cache_create;
                                    u["cache_read_input_tokens"] = anth_cache_read;
                                    u["output_tokens"] = static_cast<int64_t>(0);
                                    Json::Object msg;
                                    msg["id"] = req_id;
                                    msg["type"] = "message";
                                    msg["role"] = "assistant";
                                    msg["model"] = resp_model_id;
                                    msg["content"] = Json::Array{};
                                    msg["stop_reason"] = nullptr;
                                    msg["stop_sequence"] = nullptr;
                                    msg["usage"] = std::move(u);
                                    Json::Object start_ev;
                                    start_ev["type"] = "message_start";
                                    start_ev["message"] = std::move(msg);
                                    send_anth_event("message_start", std::move(start_ev));
                                } else if (is_responses) {
                                    auto make_init_resp = [&]() {
                                        Json::Object r;
                                        r["id"] = req_id;
                                        r["object"] = "response";
                                        r["created_at"] = created;
                                        r["status"] = "in_progress";
                                        r["error"] = nullptr;
                                        r["incomplete_details"] = nullptr;
                                        r["model"] = resp_model_id;
                                        r["output"] = Json::Array{};
                                        r["output_text"] = "";
                                        r["parallel_tool_calls"] = true;
                                        r["usage"] = nullptr;
                                        return r;
                                    };
                                    Json::Object ev_c;
                                    ev_c["response"] = make_init_resp();
                                    send_resp_event("response.created", std::move(ev_c));
                                    Json::Object ev_p;
                                    ev_p["response"] = make_init_resp();
                                    send_resp_event("response.in_progress", std::move(ev_p));
                                } else if (is_chat) {
                                    Json::Object init_d;
                                    init_d["role"] = "assistant";
                                    send_sse_delta(std::move(init_d));
                                }
                            }

                            auto emit_reasoning_final = [&](const std::string& r) {
                                if (!conn_ok || r.empty()) return;
                                full_reasoning += r;
                                if (is_responses || (!stream && is_anthropic)) {
                                    if (!anth_blocks.empty() && anth_blocks.back().kind == AnthOutBlock::Kind::THINKING) {
                                        anth_blocks.back().text += r;
                                    } else {
                                        std::string iid = "rs_" + rseq_tag + "_" + std::to_string(anth_blocks.size());
                                        anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::THINKING, r, {}, std::move(iid)});
                                    }
                                }
                                if (!stream) {
                                    return;
                                }
                                if (is_anthropic) {
                                    if (anth_open != AnthBlock::THINKING) {
                                        close_anth_block();
                                        Json::Object cb;
                                        cb["type"] = "thinking";
                                        cb["thinking"] = "";
                                        Json::Object ev;
                                        ev["type"] = "content_block_start";
                                        ev["index"] = anth_block_idx;
                                        ev["content_block"] = std::move(cb);
                                        send_anth_event("content_block_start", std::move(ev));
                                        anth_open = AnthBlock::THINKING;
                                    }
                                    if (!conn_ok) return;
                                    sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"thinking\":";
                                    Json::escape_string_into(sse_buf, r);
                                    sse_buf += ",\"type\":\"thinking_delta\"},\"index\":";
                                    sse_buf += std::to_string(anth_block_idx);
                                    sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                                    if (!defer_sse_flush) flush_sse();
                                    return;
                                }
                                if (is_responses) {
                                    if (resp_open != RespItemKind::REASONING) {
                                        close_resp_item();
                                        resp_open_item_id = anth_blocks.back().item_id;
                                        resp_open_text.clear();
                                        Json::Object item;
                                        item["id"] = resp_open_item_id;
                                        item["type"] = "reasoning";
                                        item["status"] = "in_progress";
                                        item["summary"] = Json::Array{};
                                        Json::Object oa;
                                        oa["output_index"] = resp_output_idx;
                                        oa["item"] = std::move(item);
                                        send_resp_event("response.output_item.added", std::move(oa));

                                        Json::Object part;
                                        part["type"] = "summary_text";
                                        part["text"] = "";
                                        Json::Object pa;
                                        pa["item_id"] = resp_open_item_id;
                                        pa["output_index"] = resp_output_idx;
                                        pa["summary_index"] = 0;
                                        pa["part"] = std::move(part);
                                        send_resp_event("response.reasoning_summary_part.added", std::move(pa));
                                        resp_open = RespItemKind::REASONING;
                                    }
                                    if (!conn_ok) return;
                                    resp_open_text += r;
                                    sse_buf += "event: response.reasoning_summary_text.delta\ndata: {\"delta\":";
                                    Json::escape_string_into(sse_buf, r);
                                    sse_buf += ",\"item_id\":";
                                    Json::escape_string_into(sse_buf, resp_open_item_id);
                                    sse_buf += ",\"output_index\":";
                                    sse_buf += std::to_string(resp_output_idx);
                                    sse_buf += ",\"sequence_number\":";
                                    sse_buf += std::to_string(resp_seq++);
                                    sse_buf += ",\"summary_index\":0,\"type\":\"response.reasoning_summary_text.delta\"}\n\n";
                                    if (!defer_sse_flush) flush_sse();
                                    return;
                                }
                                sse_buf += oai_prefix;
                                if (is_chat) {
                                    sse_buf += "{\"reasoning_content\":";
                                    Json::escape_string_into(sse_buf, r);
                                    sse_buf += '}';
                                } else {
                                    sse_buf += "\"\"";
                                }
                                sse_buf += oai_suffix;
                                if (!defer_sse_flush) flush_sse();
                            };

                            // Do NOT trigger user stop_sequences inside internal <think> scratchpad!
                            auto emit_reasoning = [&](const std::string& s, bool flush_utf8 = false) {
                                if (!conn_ok || hit_stop) return;
                                if (!s.empty()) utf8_reasoning_buf += s;
                                std::string ready;
                                if (!utf8_reasoning_buf.empty()) {
                                    ready.reserve(utf8_reasoning_buf.size());
                                    drain_valid_utf8(utf8_reasoning_buf, ready, flush_utf8);
                                }
                                emit_reasoning_final(ready);
                            };

                            auto emit_content_final = [&](const std::string& s) {
                                if (!conn_ok || s.empty()) return;
                                full_content += s;
                                if (is_responses || (!stream && is_anthropic)) {
                                    if (!anth_blocks.empty() && anth_blocks.back().kind == AnthOutBlock::Kind::TEXT) {
                                        anth_blocks.back().text += s;
                                    } else {
                                        std::string iid = "msg_" + rseq_tag + "_" + std::to_string(anth_blocks.size());
                                        anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TEXT, s, {}, std::move(iid)});
                                    }
                                }
                                if (!stream) {
                                    return;
                                }
                                if (is_anthropic) {
                                    if (anth_open != AnthBlock::TEXT) {
                                        close_anth_block();
                                        Json::Object cb;
                                        cb["type"] = "text";
                                        cb["text"] = "";
                                        Json::Object ev;
                                        ev["type"] = "content_block_start";
                                        ev["index"] = anth_block_idx;
                                        ev["content_block"] = std::move(cb);
                                        send_anth_event("content_block_start", std::move(ev));
                                        anth_open = AnthBlock::TEXT;
                                    }
                                    if (!conn_ok) return;
                                    sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"text\":";
                                    Json::escape_string_into(sse_buf, s);
                                    sse_buf += ",\"type\":\"text_delta\"},\"index\":";
                                    sse_buf += std::to_string(anth_block_idx);
                                    sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                                    if (!defer_sse_flush) flush_sse();
                                    return;
                                }
                                if (is_responses) {
                                    if (resp_open != RespItemKind::MESSAGE) {
                                        close_resp_item();
                                        resp_open_item_id = anth_blocks.back().item_id;
                                        resp_open_text.clear();
                                        Json::Object item;
                                        item["id"] = resp_open_item_id;
                                        item["type"] = "message";
                                        item["status"] = "in_progress";
                                        item["role"] = "assistant";
                                        item["content"] = Json::Array{};
                                        Json::Object oa;
                                        oa["output_index"] = resp_output_idx;
                                        oa["item"] = std::move(item);
                                        send_resp_event("response.output_item.added", std::move(oa));

                                        Json::Object part;
                                        part["type"] = "output_text";
                                        part["text"] = "";
                                        part["annotations"] = Json::Array{};
                                        Json::Object pa;
                                        pa["item_id"] = resp_open_item_id;
                                        pa["output_index"] = resp_output_idx;
                                        pa["content_index"] = 0;
                                        pa["part"] = std::move(part);
                                        send_resp_event("response.content_part.added", std::move(pa));
                                        resp_open = RespItemKind::MESSAGE;
                                    }
                                    if (!conn_ok) return;
                                    resp_open_text += s;
                                    sse_buf += "event: response.output_text.delta\ndata: {\"content_index\":0,\"delta\":";
                                    Json::escape_string_into(sse_buf, s);
                                    sse_buf += ",\"item_id\":";
                                    Json::escape_string_into(sse_buf, resp_open_item_id);
                                    sse_buf += ",\"output_index\":";
                                    sse_buf += std::to_string(resp_output_idx);
                                    sse_buf += ",\"sequence_number\":";
                                    sse_buf += std::to_string(resp_seq++);
                                    sse_buf += ",\"type\":\"response.output_text.delta\"}\n\n";
                                    if (!defer_sse_flush) flush_sse();
                                    return;
                                }
                                sse_buf += oai_prefix;
                                if (is_chat) {
                                    sse_buf += "{\"content\":";
                                    Json::escape_string_into(sse_buf, s);
                                    sse_buf += '}';
                                } else {
                                    Json::escape_string_into(sse_buf, s);
                                }
                                sse_buf += oai_suffix;
                                if (!defer_sse_flush) flush_sse();
                            };

                            auto emit_content = [&](std::string s, bool flush_utf8 = false) {
                                if (!conn_ok || hit_stop) return;
                                if (!s.empty()) {
                                    if (strip_post_think_nl) {
                                        size_t p = 0;
                                        while (p < s.size() && (s[p] == '\n' || s[p] == '\r')) ++p;
                                        if (p < s.size()) {
                                            s.erase(0, p);
                                            strip_post_think_nl = false;
                                        } else {
                                            s.clear();
                                        }
                                    }
                                    utf8_content_buf += s;
                                }
                                std::string ready;
                                if (!utf8_content_buf.empty()) {
                                    ready.reserve(utf8_content_buf.size());
                                    drain_valid_utf8(utf8_content_buf, ready, flush_utf8);
                                }
                                if (stop_seqs.empty()) {
                                    emit_content_final(ready);
                                    return;
                                }

                                if (!ready.empty()) stop_buf += ready;
                                if (stop_buf.empty()) return;

                                size_t earliest = std::string::npos;
                                const std::string* matched = nullptr;
                                for (const auto& seq : stop_seqs) {
                                    size_t p = stop_buf.find(seq);
                                    if (p != std::string::npos && p < earliest) {
                                        earliest = p;
                                        matched = &seq;
                                    }
                                }
                                if (earliest != std::string::npos) {
                                    if (earliest > 0) emit_content_final(stop_buf.substr(0, earliest));
                                    stop_buf.clear();
                                    hit_stop = true;
                                    if (matched) matched_stop_seq = *matched;
                                    finish_reason = "stop";
                                    return;
                                }
                                if (flush_utf8) {
                                    emit_content_final(stop_buf);
                                    stop_buf.clear();
                                    return;
                                }
                                size_t hold = 0;
                                for (const auto& seq : stop_seqs) {
                                    hold = std::max(hold, partial_tag_overlap(stop_buf, seq));
                                }
                                if (stop_buf.size() > hold) {
                                    size_t emit_len = stop_buf.size() - hold;
                                    emit_content_final(stop_buf.substr(0, emit_len));
                                    stop_buf.erase(0, emit_len);
                                }
                            };

                            auto emit_tool_call = [&](const std::string& raw_name, const std::string& raw_args_json) {
                                if (!conn_ok) return;
                                std::string name = sanitize_utf8(raw_name);
                                std::string args_json = sanitize_utf8(raw_args_json);
                                int tc_idx = static_cast<int>(emitted_tools.size());
                                std::string tc_id = (is_anthropic ? "toolu_" : "call_") + rseq_tag + "_" + std::to_string(tc_idx);
                                emitted_tools.push_back(ToolCall{tc_id, name, args_json});
                                std::string fc_item_id;
                                if (is_responses || (!stream && is_anthropic)) {
                                    fc_item_id = "fc_" + rseq_tag + "_" + std::to_string(anth_blocks.size());
                                    anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TOOL_USE, {}, emitted_tools.back(), fc_item_id});
                                }
                                if (!stream) {
                                    return;
                                }
                                if (is_anthropic) {
                                    close_anth_block();
                                    Json::Object cb;
                                    cb["type"] = "tool_use";
                                    cb["id"] = tc_id;
                                    cb["name"] = name;
                                    cb["input"] = Json::Object{};
                                    Json::Object start_ev;
                                    start_ev["type"] = "content_block_start";
                                    start_ev["index"] = anth_block_idx;
                                    start_ev["content_block"] = std::move(cb);
                                    send_anth_event("content_block_start", std::move(start_ev));

                                    if (!args_json.empty()) {
                                        Json::Object d;
                                        d["type"] = "input_json_delta";
                                        d["partial_json"] = args_json;
                                        Json::Object delta_ev;
                                        delta_ev["type"] = "content_block_delta";
                                        delta_ev["index"] = anth_block_idx;
                                        delta_ev["delta"] = std::move(d);
                                        send_anth_event("content_block_delta", std::move(delta_ev));
                                    }

                                    Json::Object stop_ev;
                                    stop_ev["type"] = "content_block_stop";
                                    stop_ev["index"] = anth_block_idx;
                                    send_anth_event("content_block_stop", std::move(stop_ev));
                                    ++anth_block_idx;
                                } else if (is_responses) {
                                    close_resp_item();
                                    Json::Object item_start;
                                    item_start["id"] = fc_item_id;
                                    item_start["type"] = "function_call";
                                    item_start["status"] = "in_progress";
                                    item_start["call_id"] = tc_id;
                                    item_start["name"] = name;
                                    item_start["arguments"] = "";
                                    Json::Object oa;
                                    oa["output_index"] = resp_output_idx;
                                    oa["item"] = std::move(item_start);
                                    send_resp_event("response.output_item.added", std::move(oa));

                                    if (!args_json.empty()) {
                                        Json::Object ad;
                                        ad["item_id"] = fc_item_id;
                                        ad["output_index"] = resp_output_idx;
                                        ad["delta"] = args_json;
                                        send_resp_event("response.function_call_arguments.delta", std::move(ad));
                                    }

                                    Json::Object done_args;
                                    done_args["item_id"] = fc_item_id;
                                    done_args["output_index"] = resp_output_idx;
                                    done_args["name"] = name;
                                    done_args["arguments"] = args_json;
                                    send_resp_event("response.function_call_arguments.done", std::move(done_args));

                                    Json::Object item_done;
                                    item_done["id"] = fc_item_id;
                                    item_done["type"] = "function_call";
                                    item_done["status"] = "completed";
                                    item_done["call_id"] = tc_id;
                                    item_done["name"] = name;
                                    item_done["arguments"] = args_json;
                                    Json::Object od;
                                    od["output_index"] = resp_output_idx;
                                    od["item"] = std::move(item_done);
                                    send_resp_event("response.output_item.done", std::move(od));
                                    ++resp_output_idx;
                                } else {
                                    Json::Object fn;
                                    fn["name"] = name;
                                    fn["arguments"] = args_json;
                                    Json::Object tc;
                                    tc["index"] = tc_idx;
                                    tc["id"] = tc_id;
                                    tc["type"] = "function";
                                    tc["function"] = std::move(fn);
                                    Json::Array arr;
                                    arr.push_back(Json(std::move(tc)));
                                    Json::Object d;
                                    d["tool_calls"] = std::move(arr);
                                    send_sse_delta(std::move(d));
                                }
                            };

                            auto pump_qwen_pending = [&](bool flush_all) {
                                const char* open_tool_tag  = is_gemma4 ? "<|tool_call>" : "<tool_call>";
                                const size_t open_tool_len = is_gemma4 ? 13u : 11u;
                                const char* close_tool_tag  = is_gemma4 ? "<tool_call|>" : "</tool_call>";
                                const size_t close_tool_len = 12u;
                                auto parse_tc = [&](const std::string& tb, std::string& fn, std::string& aj) -> bool {
                                    return is_gemma4 ? parse_gemma4_tool_call(tb, tool_schemas, fn, aj)
                                                     : parse_qwen_tool_call(tb, tool_schemas, fn, aj);
                                };

                                while (!pending.empty() && conn_ok && !hit_stop) {
                                    if (mode == OutMode::THINKING) {
                                        const char* close_tag = is_gemma4 ? "<channel|>" : "</think>";
                                        const size_t close_len = is_gemma4 ? 10u : 8u;
                                        size_t pos = pending.find(close_tag);
                                        if (pos != std::string::npos) {
                                            emit_reasoning(pending.substr(0, pos), true);
                                            if (hit_stop) break;
                                            pending.erase(0, pos + close_len);
                                            mode = OutMode::CONTENT;
                                            strip_post_think_nl = !is_gemma4;
                                            continue;
                                        }
                                        size_t hold = flush_all ? 0 : partial_tag_overlap(pending, close_tag);
                                        if (pending.size() > hold) {
                                            emit_reasoning(pending.substr(0, pending.size() - hold), flush_all);
                                            pending.erase(0, pending.size() - hold);
                                        } else if (flush_all) {
                                            emit_reasoning("", true);
                                        }
                                        break;
                                    } else if (mode == OutMode::CONTENT) {
                                        if (is_gemma4) {
                                            static constexpr const char* kG4Think = "<|channel>thought\n";
                                            static constexpr size_t kG4ThinkLen = 18u;
                                            size_t pos_th = pending.find(kG4Think);
                                            size_t pos_tc = allow_tool_parsing ? pending.find(open_tool_tag) : std::string::npos;
                                            if (pos_th != std::string::npos && (pos_tc == std::string::npos || pos_th < pos_tc)) {
                                                if (pos_th > 0) emit_content(pending.substr(0, pos_th), true);
                                                if (hit_stop) break;
                                                pending.erase(0, pos_th + kG4ThinkLen);
                                                mode = OutMode::THINKING;
                                                continue;
                                            }
                                            if (pos_tc != std::string::npos) {
                                                if (pos_tc > 0) emit_content(pending.substr(0, pos_tc), true);
                                                if (hit_stop) break;
                                                pending.erase(0, pos_tc + open_tool_len);
                                                tool_buf.clear();
                                                mode = OutMode::TOOL_CALL;
                                                continue;
                                            }
                                            size_t hold = 0;
                                            if (!flush_all) {
                                                hold = partial_tag_overlap(pending, kG4Think);
                                                if (allow_tool_parsing) {
                                                    hold = std::max(hold, partial_tag_overlap(pending, open_tool_tag));
                                                }
                                            }
                                            if (pending.size() > hold) {
                                                emit_content(pending.substr(0, pending.size() - hold), flush_all);
                                                pending.erase(0, pending.size() - hold);
                                            } else if (flush_all) {
                                                emit_content("", true);
                                            }
                                            break;
                                        }
                                        static constexpr const char* kOpenThink = "<think>";
                                        static constexpr size_t kOpenThinkLen = 7u;
                                        const bool detect_open_think = !prompt_opens_think && thinking_enabled;
                                        if (!allow_tool_parsing && !detect_open_think) {
                                            emit_content(std::move(pending), flush_all);
                                            pending.clear();
                                            break;
                                        }
                                        size_t pos_th = detect_open_think ? pending.find(kOpenThink) : std::string::npos;
                                        size_t pos_tc = allow_tool_parsing ? pending.find(open_tool_tag) : std::string::npos;
                                        if (pos_th != std::string::npos && (pos_tc == std::string::npos || pos_th < pos_tc)) {
                                            if (pos_th > 0) emit_content(pending.substr(0, pos_th), true);
                                            if (hit_stop) break;
                                            pending.erase(0, pos_th + kOpenThinkLen);
                                            if (!pending.empty() && pending[0] == '\n') pending.erase(0, 1);
                                            mode = OutMode::THINKING;
                                            continue;
                                        }
                                        if (pos_tc != std::string::npos) {
                                            emit_content(pending.substr(0, pos_tc), true);
                                            if (hit_stop) break;
                                            pending.erase(0, pos_tc + open_tool_len);
                                            tool_buf.clear();
                                            mode = OutMode::TOOL_CALL;
                                            continue;
                                        }
                                        size_t hold = 0;
                                        if (!flush_all) {
                                            if (detect_open_think) hold = std::max(hold, partial_tag_overlap(pending, kOpenThink));
                                            if (allow_tool_parsing) hold = std::max(hold, partial_tag_overlap(pending, open_tool_tag));
                                        }
                                        if (pending.size() > hold) {
                                            emit_content(pending.substr(0, pending.size() - hold), flush_all);
                                            pending.erase(0, pending.size() - hold);
                                        } else if (flush_all) {
                                            emit_content("", true);
                                        }
                                        break;
                                    } else { // TOOL_CALL
                                        size_t pos = pending.find(close_tool_tag);
                                        if (pos != std::string::npos) {
                                            tool_buf += pending.substr(0, pos);
                                            pending.erase(0, pos + close_tool_len);
                                            std::string fn_name, args_json;
                                            if (allow_tool_parsing && parse_tc(tool_buf, fn_name, args_json)) {
                                                emit_tool_call(fn_name, args_json);
                                            } else {
                                                emit_content(std::string(open_tool_tag) + tool_buf + close_tool_tag);
                                            }
                                            tool_buf.clear();
                                            mode = OutMode::CONTENT;
                                            continue;
                                        }
                                        size_t hold = flush_all ? 0 : partial_tag_overlap(pending, close_tool_tag);
                                        if (pending.size() > hold) {
                                            tool_buf += pending.substr(0, pending.size() - hold);
                                            pending.erase(0, pending.size() - hold);
                                        }
                                        break;
                                    }
                                }
                                // Flush buffered incomplete tool call at EOS / max_tokens even when `pending` was already drained!
                                if (flush_all && mode == OutMode::TOOL_CALL && !tool_buf.empty() && conn_ok && !hit_stop) {
                                    std::string fn_name, args_json;
                                    if (allow_tool_parsing && parse_tc(tool_buf, fn_name, args_json)) {
                                        emit_tool_call(fn_name, args_json);
                                    } else {
                                        emit_content(std::string(open_tool_tag) + tool_buf, true);
                                    }
                                    tool_buf.clear();
                                    mode = OutMode::CONTENT;
                                }
                            };

                            int gen_count = 0;
                            int reasoning_gen_count = 0;
                            int mtp_acc = 0, mtp_dft = 0, pld_hits = 0;
                            auto t_dec0 = std::chrono::steady_clock::now();

                            auto emit_tok = [&](int tok_id, bool& was_emitted) -> bool {
                                was_emitted = false;
                                if (is_eos(tok_id, st.m().info().eos_token_ids)) {
                                    finish_reason = "stop";
                                    return false;
                                }
                                ++gen_count;
                                if (mode == OutMode::THINKING) ++reasoning_gen_count;
                                was_emitted = true;

                                if (is_inkling && is_chat) {
                                    std::string raw_sp = st.t().decode_token(tok_id, false);
                                    if (raw_sp == "<|content_model_end_sampling|>") {
                                        --gen_count;
                                        was_emitted = false;
                                        finish_reason = "stop";
                                        return false;
                                    }
                                    if (raw_sp == "<|content_thinking|>") { emit_content("", true); mode = OutMode::THINKING; return conn_ok && !hit_stop && (gen_count < eff_max_tokens); }
                                    if (raw_sp == "<|content_text|>") { emit_reasoning("", true); mode = OutMode::CONTENT; return conn_ok && !hit_stop && (gen_count < eff_max_tokens); }
                                    if (raw_sp == "<|content_invoke_tool_json|>") {
                                        emit_reasoning("", true);
                                        emit_content("", true);
                                        tool_buf.clear();
                                        mode = allow_tool_parsing ? OutMode::TOOL_CALL : OutMode::CONTENT;
                                        return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                    }
                                    if (raw_sp == "<|end_message|>") {
                                        if (mode == OutMode::TOOL_CALL && !tool_buf.empty()) {
                                            std::string fn_name, args_json;
                                            if (allow_tool_parsing && parse_qwen_tool_call(tool_buf, tool_schemas, fn_name, args_json)) {
                                                emit_tool_call(fn_name, args_json);
                                            } else {
                                                emit_content(tool_buf);
                                            }
                                            tool_buf.clear();
                                        }
                                        mode = OutMode::CONTENT;
                                        return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                    }
                                    if (st.t().is_special(tok_id)) return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                    std::string piece = st.t().decode_token(tok_id, true);
                                    if (mode == OutMode::THINKING) emit_reasoning(piece);
                                    else if (mode == OutMode::TOOL_CALL) tool_buf += piece;
                                    else emit_content(piece);
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }

                                // Keep structural XML added tokens (</think>, <tool_call>, </tool_call>) for Qwen's state machine!
                                std::string piece = st.t().decode_token(tok_id, !is_chat);
                                if (!piece.empty()) {
                                    if (!is_chat) {
                                        emit_content(piece);
                                    } else {
                                        // Stop cleanly on family end-of-turn tokens even if a checkpoint omitted them from eos_token_id
                                        if ((is_gemma4 && allow_tool_parsing && piece == "<|tool_response>") ||
                                            piece == "<|eot_id|>" || piece == "<|eom_id|>" ||
                                            piece == "<end_of_turn>" || piece == "<|user|>" || piece == "<|observation|>" ||
                                            piece == "<\xef\xbd\x9c""end\xe2\x96\x81""of\xe2\x96\x81""sentence\xef\xbd\x9c>") {
                                            --gen_count;
                                            was_emitted = false;
                                            finish_reason = "stop";
                                            return false;
                                        }
                                        if (piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>" ||
                                            piece == "<|begin_of_text|>" || piece == "<start_of_turn>" ||
                                            piece == "<bos>" || piece == "<eos>" || piece == "<s>" || piece == "</s>" ||
                                            (is_gemma4 && (piece == "<|turn>" || piece == "<turn|>"))) {
                                            return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                        }
                                        pending += piece;
                                        pump_qwen_pending(false);
                                    }
                                }
                                return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                            };

                            bool first_emitted = false;
                            if (conn_ok && is_client_disconnected(fd, detect_fin)) {
                                conn_ok = false;
                            }
                            bool keep_going = (conn_ok && eff_max_tokens > 0) ? emit_tok(next_tok, first_emitted) : false;
                            std::vector<int> mtp_batch;
                            const int spec_max_batch = std::max(8, st.m().mtp_depth() + 1);
                            bool aborted_by_shutdown = false;
                            while (keep_going) {
                                if (g_shutdown_requested.load(std::memory_order_relaxed)) {
                                    aborted_by_shutdown = true;
                                    break;
                                }
                                if (is_client_disconnected(fd, detect_fin) || (stream && !sse_writer.ok())) {
                                    conn_ok = false;
                                    break;
                                }
                                // Detect dead streaming clients during long buffered <tool_call> / stop_buf holdbacks
                                if (stream && (mode == OutMode::TOOL_CALL || !stop_buf.empty() || !pending.empty())) {
                                    auto now = SteadyClock::now();
                                    if (now - last_sse_send >= std::chrono::seconds(1)) {
                                        if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                            conn_ok = false;
                                            break;
                                        }
                                        last_sse_send = now;
                                    }
                                }
                                if (st.m().position() >= st.m().info().max_seq_len) {
                                    finish_reason = "length";
                                    break;
                                }
                                sampler.observe(next_tok);
                                const int rem_toks = eff_max_tokens - gen_count;
                                // Bound speculative draft bursts to remaining max_tokens so wide speculative steps never
                                // advance model.position() past max_tokens and invalidate the prefix cache!
                                const bool allow_spec = is_inkling ? (rem_toks >= spec_max_batch) : (rem_toks >= 2);
                                if (allow_spec && sampler.is_greedy() && st.m().has_mtp()) {
                                    st.m().set_max_spec_tokens(rem_toks);
                                    mtp_batch.clear();
                                    StepStats ms{};
                                    st.m().forward_mtp_greedy(next_tok, mtp_batch, &ms);
                                    mtp_acc += ms.mtp_accepted;
                                    mtp_dft += ms.mtp_drafted;
                                    pld_hits += ms.pld_hits;
                                    st.state_tokens.push_back(next_tok);
                                    defer_sse_flush = stream;
                                    for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                        int t = mtp_batch[j];
                                        if (j + 1 < mtp_batch.size()) sampler.observe(t);
                                        bool emitted_j = false;
                                        keep_going = emit_tok(t, emitted_j);
                                        if (emitted_j && !hit_stop && j + 1 < mtp_batch.size()) {
                                            st.state_tokens.push_back(t);
                                        }
                                        if (!keep_going) break;
                                    }
                                    defer_sse_flush = false;
                                    if (!flush_sse()) keep_going = false;
                                    next_tok = mtp_batch.back();
                                } else if (allow_spec && !sampler.is_greedy() && st.m().supports_mtp_sampled()) {
                                    st.m().set_max_spec_tokens(rem_toks);
                                    mtp_batch.clear();
                                    StepStats ms{};
                                    st.m().forward_mtp_sampled(next_tok, sampler, mtp_batch, &ms);
                                    mtp_acc += ms.mtp_accepted;
                                    mtp_dft += ms.mtp_drafted;
                                    pld_hits += ms.pld_hits;
                                    st.state_tokens.push_back(next_tok);
                                    defer_sse_flush = stream;
                                    for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                        bool emitted_j = false;
                                        keep_going = emit_tok(mtp_batch[j], emitted_j);
                                        if (emitted_j && !hit_stop && j + 1 < mtp_batch.size()) {
                                            st.state_tokens.push_back(mtp_batch[j]);
                                        }
                                        if (!keep_going) break;
                                    }
                                    defer_sse_flush = false;
                                    if (!flush_sse()) keep_going = false;
                                    next_tok = mtp_batch.back();
                                } else if (sampler.is_greedy()) {
                                    st.state_tokens.push_back(next_tok);
                                    next_tok = st.m().forward_greedy(next_tok);
                                    bool emitted_n = false;
                                    keep_going = emit_tok(next_tok, emitted_n);
                                } else {
                                    st.state_tokens.push_back(next_tok);
                                    const float* lg = st.m().forward(&next_tok, 1);
                                    next_tok = sampler.sample(lg, st.m().info().vocab_size);
                                    bool emitted_n = false;
                                    keep_going = emit_tok(next_tok, emitted_n);
                                }
                            }
                            st.m().set_max_spec_tokens(0);

                            // If a speculative batch advanced model.position() past the emitted tokens (e.g. mid-batch EOS/stop/max_tokens),
                            // invalidate state_tokens so we neither reuse nor persist mismatched cache state.
                            if (static_cast<int>(st.state_tokens.size()) != st.m().position()) {
                                st.state_tokens.clear();
                                st.state_image_hashes.clear();
                            }
                            st.cached_position.store(static_cast<int>(st.state_tokens.size()), std::memory_order_relaxed);

                            // Buffer any final token flush into sse_buf without doing blocking socket send() under infer_mtx!
                            defer_sse_flush = stream;
                            if (!hit_stop) {
                                if (is_chat && !is_inkling) {
                                    pump_qwen_pending(true);
                                } else if (is_chat && is_inkling && mode == OutMode::TOOL_CALL && !tool_buf.empty() && conn_ok) {
                                    std::string fn_name, args_json;
                                    if (allow_tool_parsing && parse_qwen_tool_call(tool_buf, tool_schemas, fn_name, args_json)) {
                                        emit_tool_call(fn_name, args_json);
                                    } else {
                                        emit_content(tool_buf, true);
                                    }
                                    tool_buf.clear();
                                    mode = OutMode::CONTENT;
                                }
                                emit_reasoning("", true);
                                emit_content("", true);
                            }
                            defer_sse_flush = false;

                            if (!emitted_tools.empty() && finish_reason == "stop") {
                                finish_reason = "tool_calls";
                            }

                            auto t_dec1 = std::chrono::steady_clock::now();
                            double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
                            double dec_tps = (gen_count > 1 && dec_s > 0.0) ? ((gen_count - 1) / dec_s) : 0.0;
                            std::fprintf(stderr, "[req] prompt=%zu (cached=%d[%s], rest=%.1fms, vis=%.1fms, imgs=%zu) gen=%d tools=%zu ttft=%.1fms decode=%.1f tok/s",
                                         prompt_ids.size(), start_idx, restore_src, restore_ms, vis_ms, total_req_images,
                                         gen_count, emitted_tools.size(), ttft_ms, dec_tps);
                            if (mtp_dft > 0) {
                                std::fprintf(stderr, " spec=%d/%d(%.0f%%,pld=%d)", mtp_acc, mtp_dft, 100.0 * mtp_acc / mtp_dft, pld_hits);
                            }
                            std::fprintf(stderr, "\n");

                            // (d) Pin post-generation end-of-turn RAM snapshot (~0.18ms async blit) BEFORE releasing infer_mtx
                            if (conn_ok && static_cast<int>(st.state_tokens.size()) == st.m().position()) {
                                if (st.state_tokens.size() >= 32) {
                                    const int end_pin_prio = ((!tools_json.empty() && st.state_tokens.size() >= 1024) || st.state_tokens.size() >= 4096)
                                        ? 2
                                        : ((tools_json.empty() && st.state_tokens.size() < 512) ? 0 : 1);
                                    st.m().save_ram_snapshot(st.state_tokens, st.state_image_hashes, end_pin_prio);
                                }
                                want_disk_save = st.disk_cache.enabled() &&
                                                 static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens;
                            }

                            model_dirty = false;
                            if (aborted_by_shutdown) {
                                // Never emit a truncated 200 OK / finish_reason="length" on SIGTERM mid-decode!
                                has_deferred_error = true;
                                deferred_err_status = 503;
                                deferred_err_status_text = "Service Unavailable";
                                deferred_err_anth_type = "overloaded_error";
                                deferred_err_msg = "Server shutting down";
                            } else {
                                completed_ok = true;
                                prompt_len_out = prompt_ids.size();
                                start_idx_out = start_idx;
                                max_cache_created_pos_out = max_cache_created_pos;
                                gen_count_out = gen_count;
                                reasoning_gen_count_out = std::min(reasoning_gen_count, gen_count);
                                req_id_out = std::move(req_id);
                                created_out = created;
                                finish_reason_out = std::move(finish_reason);
                                hit_stop_out = hit_stop;
                                matched_stop_seq_out = std::move(matched_stop_seq);
                                full_reasoning_out = std::move(full_reasoning);
                                full_content_out = std::move(full_content);
                                emitted_tools_out = std::move(emitted_tools);
                                anth_blocks_out = std::move(anth_blocks);
                                deferred_final_sse = std::move(sse_buf);
                                anth_open_out = anth_open;
                                anth_block_idx_out = anth_block_idx;
                                resp_open_out = resp_open;
                                resp_output_idx_out = resp_output_idx;
                                resp_seq_out = resp_seq;
                                resp_open_item_id_out = std::move(resp_open_item_id);
                                resp_open_text_out = std::move(resp_open_text);
                            }
                        }
                    }
                }
            }
        } catch (const std::exception& ex) {
            if (model_dirty) {
                st.m().reset();
                st.m().clear_ram_snapshots();
                st.state_tokens.clear();
                st.state_image_hashes.clear();
                st.cached_position.store(0, std::memory_order_relaxed);
            }
            has_deferred_error = true;
            deferred_err_status = 500;
            deferred_err_status_text = "Internal Server Error";
            deferred_err_anth_type = "api_error";
            deferred_err_msg = ex.what();
        }
    } // infer_lk RELEASED BEFORE JSON serialization & blocking TCP send()!

    // Drain & join AsyncSseWriter OUTSIDE infer_mtx before sending final frames or errors on fd!
    if (stream && headers_sent) {
        if (!deferred_final_sse.empty() && sse_writer.ok()) {
            sse_writer.enqueue(std::move(deferred_final_sse));
        }
        deferred_final_sse.clear();
        sse_writer.finish();
        if (!sse_writer.ok()) conn_ok = false;
    } else {
        sse_writer.finish();
    }

    if (has_deferred_error) {
        if (headers_sent) {
            if (is_anthropic) {
                Json::Object err_obj;
                err_obj["type"] = deferred_err_anth_type;
                err_obj["message"] = deferred_err_msg;
                Json::Object evt;
                evt["type"] = "error";
                evt["error"] = std::move(err_obj);
                send_str(fd, "event: error\ndata: " + Json(std::move(evt)).dump() + "\n\n");
            } else if (is_responses) {
                Json::Object err_obj;
                err_obj["code"] = (deferred_err_oai_code && *deferred_err_oai_code) ? deferred_err_oai_code : "server_error";
                err_obj["message"] = deferred_err_msg;
                Json::Object robj;
                robj["id"] = req_id_out;
                robj["object"] = "response";
                robj["status"] = "failed";
                robj["error"] = std::move(err_obj);
                Json::Object evt;
                evt["type"] = "response.failed";
                evt["sequence_number"] = static_cast<int64_t>(resp_seq_out++);
                evt["response"] = std::move(robj);
                send_str(fd, "event: response.failed\ndata: " + Json(std::move(evt)).dump() + "\n\n");
            } else {
                Json::Object err_obj;
                err_obj["message"] = deferred_err_msg;
                err_obj["type"] = "server_error";
                Json::Object evt;
                evt["error"] = std::move(err_obj);
                send_str(fd, "data: " + Json(std::move(evt)).dump() + "\n\n");
                send_str(fd, "data: [DONE]\n\n");
            }
        } else {
            send_api_error(deferred_err_status, deferred_err_status_text, deferred_err_anth_type, deferred_err_msg, deferred_err_oai_code);
        }
        return;
    }

    if (!completed_ok) {
        return;
    }

    // Serialize & transmit final response completely OUTSIDE infer_mtx!
    const int64_t anth_cache_read = static_cast<int64_t>(start_idx_out);
    const int64_t anth_cache_create = std::max<int64_t>(
        0, static_cast<int64_t>(max_cache_created_pos_out) - static_cast<int64_t>(start_idx_out));
    const int64_t anth_uncached_in = std::max<int64_t>(
        0, static_cast<int64_t>(prompt_len_out) - anth_cache_read - anth_cache_create);

    if (is_anthropic) {
        std::string anth_stop_reason = "end_turn";
        if (!emitted_tools_out.empty() && finish_reason_out != "length") {
            anth_stop_reason = "tool_use";
        } else if (hit_stop_out) {
            anth_stop_reason = "stop_sequence";
        } else if (finish_reason_out == "length") {
            anth_stop_reason = "max_tokens";
        }

        if (stream) {
            if (conn_ok) {
                if (anth_open_out != AnthBlock::NONE) {
                    if (anth_open_out == AnthBlock::THINKING) {
                        Json::Object sd;
                        sd["type"] = "signature_delta";
                        sd["signature"] = "rawmetal";
                        Json::Object ev;
                        ev["type"] = "content_block_delta";
                        ev["index"] = anth_block_idx_out;
                        ev["delta"] = std::move(sd);
                        deferred_final_sse += "event: content_block_delta\ndata: ";
                        Json(std::move(ev)).dump_into(deferred_final_sse);
                        deferred_final_sse += "\n\n";
                    }
                    Json::Object stop_ev;
                    stop_ev["type"] = "content_block_stop";
                    stop_ev["index"] = anth_block_idx_out;
                    deferred_final_sse += "event: content_block_stop\ndata: ";
                    Json(std::move(stop_ev)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                    ++anth_block_idx_out;
                    anth_open_out = AnthBlock::NONE;
                }
                Json::Object d;
                d["stop_reason"] = anth_stop_reason;
                if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                    d["stop_sequence"] = matched_stop_seq_out;
                } else {
                    d["stop_sequence"] = nullptr;
                }
                Json::Object u;
                u["output_tokens"] = static_cast<int64_t>(gen_count_out);
                Json::Object md;
                md["type"] = "message_delta";
                md["delta"] = std::move(d);
                md["usage"] = std::move(u);
                deferred_final_sse += "event: message_delta\ndata: ";
                Json(std::move(md)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                Json::Object ms;
                ms["type"] = "message_stop";
                deferred_final_sse += "event: message_stop\ndata: ";
                Json(std::move(ms)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Array content_blocks;
            for (const auto& blk : anth_blocks_out) {
                if (blk.kind == AnthOutBlock::Kind::THINKING) {
                    if (blk.text.empty()) continue;
                    Json::Object tb;
                    tb["type"] = "thinking";
                    tb["thinking"] = blk.text;
                    tb["signature"] = "rawmetal";
                    content_blocks.push_back(Json(std::move(tb)));
                } else if (blk.kind == AnthOutBlock::Kind::TEXT) {
                    if (blk.text.empty()) continue;
                    Json::Object tx;
                    tx["type"] = "text";
                    tx["text"] = blk.text;
                    content_blocks.push_back(Json(std::move(tx)));
                } else {
                    Json input_obj = Json(Json::Object{});
                    if (!blk.tool.arguments_json.empty()) {
                        try {
                            Json parsed = parse_json(blk.tool.arguments_json);
                            if (parsed.is_object()) input_obj = std::move(parsed);
                        } catch (...) {}
                    }
                    Json::Object tu;
                    tu["type"] = "tool_use";
                    tu["id"] = blk.tool.id;
                    tu["name"] = blk.tool.name;
                    tu["input"] = std::move(input_obj);
                    content_blocks.push_back(Json(std::move(tu)));
                }
            }
            Json::Object u;
            u["input_tokens"] = anth_uncached_in;
            u["cache_creation_input_tokens"] = anth_cache_create;
            u["cache_read_input_tokens"] = anth_cache_read;
            u["output_tokens"] = static_cast<int64_t>(gen_count_out);

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["type"] = "message";
            resp["role"] = "assistant";
            resp["model"] = resp_model_id;
            resp["content"] = std::move(content_blocks);
            resp["stop_reason"] = anth_stop_reason;
            if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                resp["stop_sequence"] = matched_stop_seq_out;
            } else {
                resp["stop_sequence"] = nullptr;
            }
            resp["usage"] = std::move(u);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), st.cfg.cors_origin);
        } else {
            conn_ok = false;
        }
    } else if (is_responses) {
        const bool is_incomplete = (finish_reason_out == "length");
        auto build_final_responses_obj = [&]() -> Json::Object {
            Json::Array out_items;
            for (const auto& blk : anth_blocks_out) {
                if (blk.kind == AnthOutBlock::Kind::THINKING) {
                    if (blk.text.empty()) continue;
                    Json::Object sp;
                    sp["type"] = "summary_text";
                    sp["text"] = blk.text;
                    Json::Array summary;
                    summary.push_back(Json(std::move(sp)));
                    Json::Object item;
                    item["id"] = blk.item_id;
                    item["type"] = "reasoning";
                    item["status"] = "completed";
                    item["summary"] = std::move(summary);
                    out_items.push_back(Json(std::move(item)));
                } else if (blk.kind == AnthOutBlock::Kind::TEXT) {
                    if (blk.text.empty()) continue;
                    Json::Object cp;
                    cp["type"] = "output_text";
                    cp["text"] = blk.text;
                    cp["annotations"] = Json::Array{};
                    Json::Array content;
                    content.push_back(Json(std::move(cp)));
                    Json::Object item;
                    item["id"] = blk.item_id;
                    item["type"] = "message";
                    item["status"] = "completed";
                    item["role"] = "assistant";
                    item["content"] = std::move(content);
                    out_items.push_back(Json(std::move(item)));
                } else {
                    Json::Object item;
                    item["id"] = blk.item_id;
                    item["type"] = "function_call";
                    item["status"] = "completed";
                    item["call_id"] = blk.tool.id;
                    item["name"] = blk.tool.name;
                    item["arguments"] = blk.tool.arguments_json;
                    out_items.push_back(Json(std::move(item)));
                }
            }

            Json::Object in_details;
            in_details["cached_tokens"] = static_cast<int64_t>(start_idx_out);
            Json::Object out_details;
            out_details["reasoning_tokens"] = static_cast<int64_t>(reasoning_gen_count_out);
            Json::Object usage;
            usage["input_tokens"] = static_cast<int64_t>(prompt_len_out);
            usage["input_tokens_details"] = std::move(in_details);
            usage["output_tokens"] = static_cast<int64_t>(gen_count_out);
            usage["output_tokens_details"] = std::move(out_details);
            usage["total_tokens"] = static_cast<int64_t>(prompt_len_out + static_cast<size_t>(gen_count_out));

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["object"] = "response";
            resp["created_at"] = created_out;
            resp["status"] = is_incomplete ? "incomplete" : "completed";
            resp["error"] = nullptr;
            if (is_incomplete) {
                Json::Object inc;
                inc["reason"] = "max_output_tokens";
                resp["incomplete_details"] = std::move(inc);
            } else {
                resp["incomplete_details"] = nullptr;
            }
            resp["model"] = resp_model_id;
            resp["output"] = std::move(out_items);
            resp["output_text"] = full_content_out;
            resp["parallel_tool_calls"] = true;
            resp["usage"] = std::move(usage);
            return resp;
        };

        if (stream) {
            if (conn_ok) {
                auto append_resp_evt = [&](const char* ev_name, Json::Object payload) {
                    payload["type"] = ev_name;
                    payload["sequence_number"] = static_cast<int64_t>(resp_seq_out++);
                    deferred_final_sse += "event: ";
                    deferred_final_sse += ev_name;
                    deferred_final_sse += "\ndata: ";
                    Json(std::move(payload)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                };
                if (resp_open_out == RespItemKind::REASONING) {
                    Json::Object td;
                    td["item_id"] = resp_open_item_id_out;
                    td["output_index"] = resp_output_idx_out;
                    td["summary_index"] = 0;
                    td["text"] = resp_open_text_out;
                    append_resp_evt("response.reasoning_summary_text.done", std::move(td));

                    Json::Object part;
                    part["type"] = "summary_text";
                    part["text"] = resp_open_text_out;
                    Json::Object pd;
                    pd["item_id"] = resp_open_item_id_out;
                    pd["output_index"] = resp_output_idx_out;
                    pd["summary_index"] = 0;
                    pd["part"] = part;
                    append_resp_evt("response.reasoning_summary_part.done", std::move(pd));

                    Json::Array summary;
                    summary.push_back(Json(std::move(part)));
                    Json::Object item;
                    item["id"] = resp_open_item_id_out;
                    item["type"] = "reasoning";
                    item["status"] = "completed";
                    item["summary"] = std::move(summary);
                    Json::Object od;
                    od["output_index"] = resp_output_idx_out;
                    od["item"] = std::move(item);
                    append_resp_evt("response.output_item.done", std::move(od));
                    ++resp_output_idx_out;
                    resp_open_out = RespItemKind::NONE;
                } else if (resp_open_out == RespItemKind::MESSAGE) {
                    Json::Object td;
                    td["item_id"] = resp_open_item_id_out;
                    td["output_index"] = resp_output_idx_out;
                    td["content_index"] = 0;
                    td["text"] = resp_open_text_out;
                    append_resp_evt("response.output_text.done", std::move(td));

                    Json::Object part;
                    part["type"] = "output_text";
                    part["text"] = resp_open_text_out;
                    part["annotations"] = Json::Array{};
                    Json::Object pd;
                    pd["item_id"] = resp_open_item_id_out;
                    pd["output_index"] = resp_output_idx_out;
                    pd["content_index"] = 0;
                    pd["part"] = part;
                    append_resp_evt("response.content_part.done", std::move(pd));

                    Json::Array content;
                    content.push_back(Json(std::move(part)));
                    Json::Object item;
                    item["id"] = resp_open_item_id_out;
                    item["type"] = "message";
                    item["status"] = "completed";
                    item["role"] = "assistant";
                    item["content"] = std::move(content);
                    Json::Object od;
                    od["output_index"] = resp_output_idx_out;
                    od["item"] = std::move(item);
                    append_resp_evt("response.output_item.done", std::move(od));
                    ++resp_output_idx_out;
                    resp_open_out = RespItemKind::NONE;
                }
                const char* term_evt = is_incomplete ? "response.incomplete" : "response.completed";
                Json::Object done_ev;
                done_ev["response"] = build_final_responses_obj();
                append_resp_evt(term_evt, std::move(done_ev));
                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            conn_ok = send_json_response(fd, 200, "OK", Json(build_final_responses_obj()).dump(), st.cfg.cors_origin);
        } else {
            conn_ok = false;
        }
    } else {
        Json::Object usage;
        usage["prompt_tokens"] = static_cast<int64_t>(prompt_len_out);
        usage["completion_tokens"] = static_cast<int64_t>(gen_count_out);
        usage["total_tokens"] = static_cast<int64_t>(prompt_len_out + static_cast<size_t>(gen_count_out));
        if (is_chat || start_idx_out > 0) {
            Json::Object pd;
            pd["cached_tokens"] = static_cast<int64_t>(start_idx_out);
            usage["prompt_tokens_details"] = std::move(pd);
        }

        if (stream) {
            if (conn_ok) {
                Json::Object ch;
                ch["index"] = 0;
                if (is_chat) ch["delta"] = Json::Object{};
                else ch["text"] = "";
                ch["finish_reason"] = finish_reason_out;
                Json::Array choices;
                choices.push_back(Json(std::move(ch)));
                Json::Object end_chunk;
                end_chunk["id"] = req_id_out;
                end_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                end_chunk["created"] = created_out;
                end_chunk["model"] = active_model_id_out;
                end_chunk["choices"] = std::move(choices);
                deferred_final_sse += "data: ";
                Json(std::move(end_chunk)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                if (include_usage) {
                    Json::Object usage_chunk;
                    usage_chunk["id"] = req_id_out;
                    usage_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                    usage_chunk["created"] = created_out;
                    usage_chunk["model"] = active_model_id_out;
                    usage_chunk["choices"] = Json::Array{};
                    usage_chunk["usage"] = std::move(usage);
                    deferred_final_sse += "data: ";
                    Json(std::move(usage_chunk)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                }
                deferred_final_sse += "data: [DONE]\n\n";
                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Object ch;
            ch["index"] = 0;
            ch["finish_reason"] = finish_reason_out;
            if (is_chat) {
                Json::Object msg;
                msg["role"] = "assistant";
                msg["content"] = (full_content_out.empty() && !emitted_tools_out.empty()) ? Json(nullptr) : Json(full_content_out);
                if (!full_reasoning_out.empty()) msg["reasoning_content"] = full_reasoning_out;
                if (!emitted_tools_out.empty()) {
                    Json::Array tcs;
                    for (const auto& tc : emitted_tools_out) {
                        Json::Object fn;
                        fn["name"] = tc.name;
                        fn["arguments"] = tc.arguments_json;
                        Json::Object jtc;
                        jtc["id"] = tc.id;
                        jtc["type"] = "function";
                        jtc["function"] = std::move(fn);
                        tcs.push_back(Json(std::move(jtc)));
                    }
                    msg["tool_calls"] = std::move(tcs);
                }
                ch["message"] = std::move(msg);
            } else {
                ch["text"] = full_content_out;
            }
            Json::Array choices;
            choices.push_back(Json(std::move(ch)));

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["object"] = is_chat ? "chat.completion" : "text_completion";
            resp["created"] = created_out;
            resp["model"] = active_model_id_out;
            resp["choices"] = std::move(choices);
            resp["usage"] = std::move(usage);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), st.cfg.cors_origin);
        } else {
            conn_ok = false;
        }
    }

    // Close client socket BEFORE opportunistic background disk checkpoint serialization
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
    if (want_disk_save && conn_ok &&
        st.urgent_requests.load(std::memory_order_acquire) == 0 &&
        !g_shutdown_requested.load(std::memory_order_relaxed)) {
        std::unique_lock<std::mutex> dlk(st.infer_mtx, std::try_to_lock);
        if (dlk.owns_lock() &&
            st.model_ptr != nullptr &&
            st.model_id == active_model_id_out &&
            st.urgent_requests.load(std::memory_order_acquire) == 0 &&
            !g_shutdown_requested.load(std::memory_order_relaxed) &&
            static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens &&
            static_cast<int>(st.state_tokens.size()) == st.m().position()) {
            try {
                st.disk_cache.save(st.m(), st.state_tokens, st.state_image_hashes,
                                   /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[rawmetal] disk cache save failed: %s\n", ex.what());
            } catch (...) {}
        }
    }
}

void run_http_server_impl(std::shared_ptr<ServerState> st, const ServerConfig& cfg) {
    if (cfg.cors_origin.find('\r') != std::string::npos || cfg.cors_origin.find('\n') != std::string::npos) {
        throw std::runtime_error("cors_origin must not contain CR or LF characters");
    }
    signal(SIGPIPE, SIG_IGN);
    g_shutdown_requested.store(false, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // No SA_RESTART so poll() wakes immediately on SIGINT/SIGTERM
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) throw std::runtime_error("socket() failed");

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
        close(srv);
        throw std::runtime_error("Invalid host IP: " + cfg.host);
    }
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(srv);
        throw std::runtime_error("bind() failed on " + cfg.host + ":" + std::to_string(cfg.port));
    }
    if (listen(srv, 64) < 0) {
        close(srv);
        throw std::runtime_error("listen() failed");
    }

    // Pre-fault & wire all mmap GPU weights once at startup if an initial model is loaded
    if (st->model_ptr != nullptr) {
        auto tw0 = std::chrono::steady_clock::now();
        st->m().forward_greedy(100);
        st->m().reset();
        double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::fprintf(stderr, "[rawmetal] GPU warmup complete in %.1f ms\n", w_ms);
    }

    if (st->multi_model) {
        std::fprintf(stderr, "[rawmetal] Multi-model router (%zu models, active=%s) on http://%s:%d (/v1/chat/completions, /v1/responses, /v1/messages)\n",
                     st->catalog.size(),
                     st->model_ptr ? st->model_id.c_str() : "lazy",
                     cfg.host.c_str(), cfg.port);
        for (const auto& entry : st->catalog) {
            std::fprintf(stderr, "  - %s%s (%s)\n",
                         entry.id.c_str(),
                         (st->model_ptr && entry.id == st->model_id) ? " [loaded]" : "",
                         entry.arch.empty() ? entry.spec.c_str() : entry.arch.c_str());
        }
    } else {
        std::fprintf(stderr, "[rawmetal] Serving %s (%s, max_seq=%d) on http://%s:%d (/v1/chat/completions, /v1/responses, /v1/messages)\n",
                     st->model_id.c_str(), st->m().info().arch.c_str(), st->m().info().max_seq_len, cfg.host.c_str(), cfg.port);
    }

    struct WorkerGate {
        std::mutex mtx;
        std::condition_variable cv;
        int live_threads = 0;
    };
    auto worker_gate = std::make_shared<WorkerGate>();
    if (st->disk_cache.enabled()) {
        std::fprintf(stderr, "[rawmetal] Disk prefix cache enabled: %s (min %d tokens)\n",
                     cfg.cache_dir.c_str(), cfg.min_disk_cache_tokens);
    }

    struct KeepWarmControl {
        std::mutex mtx;
        std::condition_variable cv;
        bool stop = false;
    };
    auto kw_ctrl = std::make_shared<KeepWarmControl>();
    std::thread keep_warm_thread;

    // RAII join guard guarantees keep-warm & all detached worker threads exit before `st` / model go out of scope,
    // even if an unexpected exception unwinds out of the accept/poll loop.
    struct ServerShutdownGuard {
        int& srv_fd;
        std::shared_ptr<WorkerGate>& gate;
        std::shared_ptr<KeepWarmControl>& kw;
        std::thread& kw_thr;
        std::shared_ptr<ServerState>& state;
        bool completed = false;
        ~ServerShutdownGuard() {
            if (completed) return;
            g_shutdown_requested.store(true, std::memory_order_relaxed);
            if (srv_fd >= 0) { close(srv_fd); srv_fd = -1; }
            {
                std::lock_guard<std::mutex> lk(kw->mtx);
                kw->stop = true;
            }
            kw->cv.notify_all();
            if (kw_thr.joinable()) kw_thr.join();
            {
                std::unique_lock<std::mutex> lk(gate->mtx);
                gate->cv.wait(lk, [&]() { return gate->live_threads == 0; });
            }
            if (state && state->model_ptr) {
                try { state->m().wait_pending_save(); } catch (...) {}
            }
            state.reset();
        }
    } shutdown_guard{srv, worker_gate, kw_ctrl, keep_warm_thread, st};

    // Run periodic idle keep-warm pings on a dedicated timer thread so the accept() loop never blocks on Metal/ANE
    if (cfg.enable_keep_warm) {
        keep_warm_thread = std::thread([st, kw_ctrl]() {
            int64_t last_keep_warm_ns = std::chrono::steady_clock::now().time_since_epoch().count();
            std::unique_lock<std::mutex> kw_lk(kw_ctrl->mtx);
            while (!kw_ctrl->stop && !g_shutdown_requested.load(std::memory_order_relaxed)) {
                const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t idle_ms = std::max<int64_t>(0, (now_ns - end_ns) / 1000000ll);
                // For 60s after the last completed request, wake at ~0.75s cadence (beating macOS IOGPU's ~1.0s unwire cliff),
                // then relax back to 15s idle cadence so idle battery isn't wasted. Disable via --no-keep-warm.
                const int sleep_ms = (idle_ms < 60000ll) ? 200 : 1000;
                kw_ctrl->cv.wait_for(kw_lk, std::chrono::milliseconds(sleep_ms), [&]() {
                    return kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed);
                });
                if (kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed)) break;
                if (st->urgent_requests.load(std::memory_order_acquire) > 0) continue;

                const int64_t wake_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t wake_end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t wake_idle_ms = (wake_ns - wake_end_ns) / 1000000ll;
                if (wake_idle_ms >= 0 && wake_idle_ms < 900000ll) {
                    const int64_t kw_period_ms = (wake_idle_ms < 60000ll) ? 750ll : 15000ll;
                    const int64_t since_kw_ms = (wake_ns - last_keep_warm_ns) / 1000000ll;
                    if (since_kw_ms >= kw_period_ms && wake_idle_ms >= kw_period_ms) {
                        kw_lk.unlock();
                        {
                            std::unique_lock<std::mutex> lk(st->infer_mtx, std::try_to_lock);
                            if (lk.owns_lock() &&
                                st->model_ptr != nullptr &&
                                !g_shutdown_requested.load(std::memory_order_relaxed) &&
                                st->urgent_requests.load(std::memory_order_acquire) == 0) {
                                last_keep_warm_ns = wake_ns;
                                try {
                                    st->m().keep_warm();
                                } catch (const std::exception& ex) {
                                    std::fprintf(stderr, "[rawmetal] keep_warm failed: %s\n", ex.what());
                                } catch (...) {
                                    std::fprintf(stderr, "[rawmetal] keep_warm failed with unknown error\n");
                                }
                            }
                        }
                        kw_lk.lock();
                    }
                }
            }
        });
    }

    while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
        pollfd pfd{};
        pfd.fd = srv;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, 250);
        if (g_shutdown_requested.load(std::memory_order_relaxed)) break;
        if (pr <= 0) continue;

        sockaddr_in cli{};
        socklen_t cli_len = sizeof(cli);
        int fd = accept(srv, reinterpret_cast<sockaddr*>(&cli), &cli_len);
        if (fd < 0) continue;

        int nodelay = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif

        // Reject excess connections with a bounded 200ms send timeout so accept() & shutdown never stall 30s!
        if (st->active_conns.fetch_add(1, std::memory_order_acq_rel) >= MAX_ACTIVE_CONNS) {
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            send_json_response(fd, 503, "Service Unavailable",
                               make_openai_error_json("too many active connections", "server_error"),
                               cfg.cors_origin, /*head_only=*/false, /*timeout_ms=*/200);
            close(fd);
            continue;
        }

        timeval rtv{15, 0};
        timeval stv{30, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

        {
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            ++worker_gate->live_threads;
        }
        try {
            std::thread([st, worker_gate, fd]() mutable {
                struct WorkerExitGuard {
                    std::shared_ptr<ServerState>& state;
                    std::shared_ptr<WorkerGate>& gate;
                    ~WorkerExitGuard() {
                        // Release ServerState BEFORE signaling exit so run_http_server never returns
                        // while any detached thread still holds a reference to model/tok/disk_cache.
                        state.reset();
                        std::lock_guard<std::mutex> lk(gate->mtx);
                        if (--gate->live_threads == 0) {
                            gate->cv.notify_all();
                        }
                    }
                } exit_guard{st, worker_gate};

                try {
                    handle_connection(*st, fd);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[rawmetal] Unhandled connection exception: %s\n", ex.what());
                } catch (...) {
                    std::fprintf(stderr, "[rawmetal] Unhandled unknown connection exception\n");
                }
            }).detach();
        } catch (...) {
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            close(fd);
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            if (--worker_gate->live_threads == 0) {
                worker_gate->cv.notify_all();
            }
        }
    }

    close(srv);
    srv = -1;
    {
        std::lock_guard<std::mutex> lk(kw_ctrl->mtx);
        kw_ctrl->stop = true;
    }
    kw_ctrl->cv.notify_all();
    if (keep_warm_thread.joinable()) keep_warm_thread.join();
    int pending = st->active_conns.load(std::memory_order_acquire);
    std::fprintf(stderr, "\n[rawmetal] Shutting down gracefully (%d active connection(s))...\n", pending);
    {
        std::unique_lock<std::mutex> lk(worker_gate->mtx);
        worker_gate->cv.wait(lk, [&]() { return worker_gate->live_threads == 0; });
    }
    if (st->model_ptr != nullptr) {
        st->m().wait_pending_save();
    }
    st.reset();
    shutdown_guard.completed = true;
    std::fprintf(stderr, "[rawmetal] Shutdown complete.\n");
}

} // namespace

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg) {
    std::string model_id = cfg.model_id.empty() ? model.info().model_dir : cfg.model_id;
    auto st = std::make_shared<ServerState>(model, tok, cfg, std::move(model_id));
    run_http_server_impl(std::move(st), cfg);
}

void run_multi_model_http_server(LoadedModelBundle initial, const MultiModelServerConfig& cfg) {
    auto st = std::make_shared<ServerState>(std::move(initial), cfg);
    run_http_server_impl(std::move(st), cfg);
}

void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg, int client_fd) {
    if (client_fd < 0) return;
#ifdef SO_NOSIGPIPE
    int nosig = 1;
    setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
    std::string model_id = cfg.model_id.empty() ? "rawmetal" : cfg.model_id;
    ServerState st(model, tok, cfg, model_id);
    st.active_conns.fetch_add(1, std::memory_order_acq_rel);
    handle_connection(st, client_fd);
    model.wait_pending_save();
}

} // namespace mi
