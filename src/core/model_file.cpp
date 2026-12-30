// src/core/model_file.cpp - the .basalt reader, the byte ranges the loaders share, a small JSON parser and the
// hc8 table.  Host only.  See the header.
#include "basalt/core/model_file.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>

namespace basalt::core {

// ================================ byte ranges ================================

bool FileRange::exists() const {
    uint64_t sz = 0;
    if (path.empty() || !platform::file_size(path, sz)) return false;
    return offset <= sz && (bytes == 0 || bytes <= sz - offset);
}

uint64_t FileRange::size() const {
    uint64_t sz = 0;
    if (path.empty() || !platform::file_size(path, sz) || offset > sz) return 0;
    return bytes != 0 ? bytes : sz - offset;
}

namespace {

// A large read without the file cache: block-aligned unbuffered reads into an aligned bounce buffer, copied out.
// False when the file system, the platform or the allocation refuses, and the caller takes the ordinary read.
bool pread_direct(const std::string& path, void* dst, uint64_t n, uint64_t off) {
    constexpr uint64_t kAlign = 4096, kChunk = 16ull << 20;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (n > kMaxU64 - off || off + n > kMaxU64 - (kAlign - 1)) return false;
    const int fd = platform::open_unbuffered(path);
    if (fd < 0) return false;
    void* bounce = basalt::platform::alloc_aligned((size_t) (std::min<uint64_t>(n, kChunk) + 2 * kAlign), kAlign);
    if (bounce == nullptr) { platform::close_fd(fd); return false; }
    bool ok = true;
    for (uint64_t done = 0; ok && done < n;) {
        const uint64_t pos = off + done, len = std::min<uint64_t>(kChunk, n - done);
        const uint64_t a0 = pos - pos % kAlign, a1 = (pos + len + kAlign - 1) / kAlign * kAlign;
        uint64_t got = 0;
        while (got < pos + len - a0) {
            const int64_t r = platform::pread(fd, (uint8_t*) bounce + got, (size_t) (a1 - a0 - got), a0 + got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += (uint64_t) r;
        }
        ok = got >= pos + len - a0;
        if (ok) std::memcpy((uint8_t*) dst + done, (uint8_t*) bounce + (pos - a0), (size_t) len);
        done += len;
    }
    basalt::platform::free_aligned(bounce);
    platform::close_fd(fd);
    return ok;
}

}  // namespace

bool read_range_at(const FileRange& r, uint64_t off, void* dst, uint64_t n, std::string& err) {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (r.bytes != 0 && (off > r.bytes || n > r.bytes - off)) { err = "read past the end of a section of " + r.path; return false; }
    if (off > kMaxU64 - r.offset || n > kMaxU64 - (r.offset + off)) { err = "read offset overflows in " + r.path; return false; }
    constexpr uint64_t kDirectMin = 256ull << 10;
    if (n >= kDirectMin && pread_direct(r.path, dst, n, r.offset + off)) return true;
    const int fd = platform::open_fd_utf8(r.path);
    if (fd < 0) { err = "cannot open " + r.path; return false; }
    const bool ok = platform::pread_all(fd, dst, n, r.offset + off);
    platform::close_fd(fd);
    if (!ok) err = "short read from " + r.path;
    return ok;
}

bool read_range(const FileRange& r, std::vector<uint8_t>& out, std::string& err) {
    uint64_t sz = 0;
    if (r.path.empty() || !platform::file_size(r.path, sz)) { err = "cannot open " + r.path; return false; }
    if (r.offset > sz || (r.bytes != 0 && r.bytes > sz - r.offset)) {
        err = r.path + ": the section runs past the end of the file";
        return false;
    }
    const uint64_t n = r.bytes != 0 ? r.bytes : sz - r.offset;
    out.resize((size_t) n);
    return n == 0 || read_range_at(r, 0, out.data(), n, err);
}

// ================================ JSON ================================

const Json* Json::get(const std::string& key) const {
    const auto it = members.find(key);
    return it == members.end() ? nullptr : &it->second;
}

double Json::num() const {
    if (type == Type::Float) return f;
    if (type == Type::Int) return neg ? -(double) u : (double) u;
    return 0.0;
}

int64_t Json::i64() const {
    if (type == Type::Float) return (int64_t) f;
    return neg ? (int64_t) (uint64_t(0) - u) : (int64_t) u;
}

namespace {

struct JsonParser {
    const char* p;
    const char* end;
    const char* begin;
    std::string err;

    bool fail(const char* what) {
        if (err.empty()) err = std::string(what) + " at byte " + std::to_string((size_t) (p - begin));
        return false;
    }
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }

    static void utf8(std::string& s, uint32_t c) {
        if (c < 0x80) s += (char) c;
        else if (c < 0x800) { s += (char) (0xC0 | (c >> 6)); s += (char) (0x80 | (c & 0x3F)); }
        else if (c < 0x10000) {
            s += (char) (0xE0 | (c >> 12)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F));
        } else {
            s += (char) (0xF0 | (c >> 18)); s += (char) (0x80 | ((c >> 12) & 0x3F));
            s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F));
        }
    }
    bool hex4(uint32_t& v) {
        if (end - p < 4) return fail("bad \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool str(std::string& out) {
        ++p;   // the opening quote
        out.clear();
        while (p < end) {
            const char c = *p++;
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (p >= end) break;
            const char e = *p++;
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t c1 = 0;
                    if (!hex4(c1)) return false;
                    if (c1 >= 0xD800 && c1 < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t c2 = 0;
                        if (!hex4(c2)) return false;
                        if (c2 >= 0xDC00 && c2 < 0xE000) c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                        else { utf8(out, c1); c1 = c2; }
                    }
                    utf8(out, c1);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool number(Json& v) {
        const char* a = p;
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        const char* digits = p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p == digits) return fail("bad number");
        bool is_float = false;
        if (p < end && *p == '.') { is_float = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_float = true;
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        const std::string tok(a, (size_t) (p - a));
        if (!is_float) {
            constexpr uint64_t kMaxNeg = uint64_t(1) << 63;
            constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            const uint64_t limit = neg ? kMaxNeg : kMaxU64;
            uint64_t val = 0;
            bool fits = true;
            for (const char* q = digits; q < p; ++q) {
                const uint64_t d = (uint64_t) (*q - '0');
                if (val > (limit - d) / 10) {
                    fits = false;
                    break;
                }
                val = val * 10 + d;
            }
            if (fits) {
                v.type = Json::Type::Int;
                v.neg = neg && val != 0;
                v.u = val;
                return true;
            }
        }
        v.type = Json::Type::Float;
        v.f = std::strtod(tok.c_str(), nullptr);
        return true;
    }
    bool value(Json& v, int depth) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (p >= end) return fail("unexpected end");
        const char c = *p;
        if (c == '{') {
            ++p;
            v.type = Json::Type::Object;
            ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                ws();
                if (p >= end || *p != '"') return fail("expected a key");
                std::string key;
                if (!str(key)) return false;
                ws();
                if (p >= end || *p != ':') return fail("expected ':'");
                ++p;
                Json child;
                if (!value(child, depth + 1)) return false;
                if (!v.members.emplace(std::move(key), std::move(child)).second) return fail("duplicate object key");
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p;
            v.type = Json::Type::Array;
            ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                Json child;
                if (!value(child, depth + 1)) return false;
                if (v.items.size() < Json::kJsonArrayKeep) v.items.push_back(std::move(child));
                ++v.count;
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.type = Json::Type::String; return str(v.s); }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; v.type = Json::Type::Bool; v.b = true; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; v.type = Json::Type::Bool; v.b = false; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; v.type = Json::Type::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return number(v);
        return fail("unexpected character");
    }
};

}  // namespace

bool parse_json(const char* text, size_t n, Json& out, std::string& err) {
    JsonParser ps{text, text + n, text, {}};
    out = Json{};
    if (!ps.value(out, 0)) { err = "json: " + ps.err; return false; }
    ps.ws();
    if (ps.p != ps.end) { err = "json: trailing data at byte " + std::to_string((size_t) (ps.p - ps.begin)); return false; }
    return true;
}

// ================================ the model file ================================

namespace {

struct Sha256 {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t* blk) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) blk[4 * i] << 24) | ((uint32_t) blk[4 * i + 1] << 16) |
                   ((uint32_t) blk[4 * i + 2] << 8) | (uint32_t) blk[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total += len;
        if (buf_len > 0) {
            const size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf, p, len);
            buf_len = len;
        }
    }

    std::array<uint8_t, 32> finish() {
        uint8_t tail[128] = {};
        if (buf_len) std::memcpy(tail, buf, buf_len);
        tail[buf_len] = 0x80;
        const size_t total_blk = (buf_len < 56) ? 64 : 128;
        const uint64_t bits = total * 8u;
        for (int i = 0; i < 8; ++i) tail[total_blk - 1 - i] = static_cast<uint8_t>(bits >> (8 * i));
        compress(tail);
        if (total_blk == 128) compress(tail + 64);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i] = static_cast<uint8_t>(h[i] >> 24);
            out[4 * i + 1] = static_cast<uint8_t>(h[i] >> 16);
            out[4 * i + 2] = static_cast<uint8_t>(h[i] >> 8);
            out[4 * i + 3] = static_cast<uint8_t>(h[i]);
        }
        return out;
    }
};

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return s.finish();
}

bool parse_hex32(const std::string& s, std::array<uint8_t, 32>& out) {
    if (s.size() != 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nib(s[2 * i]), lo = nib(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool all_zero(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (p[i] != 0) return false;
    return true;
}

bool read_file_header(const std::string& path, uint64_t& actual_size, std::vector<uint8_t>& head, std::string& err) {
    if (!platform::file_size(path, actual_size)) { err = "cannot open " + path; return false; }
    if (actual_size < kHeaderBytes) { err = path + ": not a .basalt model file (too short)"; return false; }
    head.resize((size_t) kHeaderBytes);
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) { err = "cannot open " + path; return false; }
    const bool ok = platform::pread_all(fd, head.data(), kHeaderBytes, 0);
    platform::close_fd(fd);
    if (!ok) { err = "cannot read the header of " + path; return false; }
    return true;
}

bool parse_section_name(const SectionEntry& e, std::string& name) {
    const size_t n = strnlen(e.name, sizeof e.name);
    if (n == 0 || n == sizeof e.name) return false;
    for (size_t i = n; i < sizeof e.name; ++i)
        if (e.name[i] != 0) return false;
    name.assign(e.name, n);
    return true;
}

std::filesystem::path path_from_utf8(const std::string& s) {
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

std::string path_to_utf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

// Parse part-1 sibling filename pattern `-(0*1).basalt` (case-insensitive extension, digit width >= 2).
bool parse_part1_filename(const std::string& path, std::filesystem::path& dir, std::string& prefix,
                          std::string& ext, int& width) {
    namespace fs = std::filesystem;
    const fs::path p = path_from_utf8(path);
    dir = p.parent_path();
    const std::string fname = path_to_utf8(p.filename());
    const size_t dot = fname.rfind('.');
    if (dot == std::string::npos) return false;
    ext = fname.substr(dot);
    std::string ext_l = ext;
    std::transform(ext_l.begin(), ext_l.end(), ext_l.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (ext_l != ".basalt") return false;
    const std::string stem = fname.substr(0, dot);
    const size_t dash = stem.rfind('-');
    if (dash == std::string::npos) return false;
    const std::string digits = stem.substr(dash + 1);
    if (digits.size() < 2 || digits.back() != '1') return false;
    for (size_t i = 0; i + 1 < digits.size(); ++i)
        if (digits[i] != '0') return false;
    prefix = stem.substr(0, dash + 1);
    width = (int) digits.size();
    return true;
}

bool is_within_dir(const std::filesystem::path& child, const std::filesystem::path& dir) {
    auto ci = child.begin();
    auto di = dir.begin();
    for (; di != dir.end(); ++di, ++ci) {
        if (ci == child.end() || *ci != *di) return false;
    }
    return true;
}

struct TargetSection {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    std::array<uint8_t, 32> sha256{};
};

bool parse_target_header_sections(const std::string& target_path, uint64_t actual_size,
                                  const std::vector<uint8_t>& head, FileHeader& th,
                                  std::vector<TargetSection>& out, std::string& err) {
    out.clear();
    std::memcpy(&th, head.data(), sizeof th);
    if (std::memcmp(th.magic, kModelMagic, sizeof kModelMagic) != 0) {
        err = target_path + ": not a .basalt model file (bad magic)";
        return false;
    }
    if (th.version != kModelVersion && th.version != kModelVersionV3) {
        err = target_path + ": unsupported referenced .basalt version " + std::to_string(th.version);
        return false;
    }
    if (th.n_sections > kMaxSections || th.file_bytes < kHeaderBytes || actual_size < th.file_bytes) {
        err = target_path + ": invalid or truncated referenced .basalt header";
        return false;
    }
    for (uint32_t i = 0; i < th.n_sections; ++i) {
        SectionEntry e;
        std::memcpy(&e, head.data() + sizeof(FileHeader) + (size_t) i * sizeof(SectionEntry), sizeof e);
        std::string nm;
        if (!parse_section_name(e, nm)) {
            err = target_path + ": invalid section name in referenced .basalt";
            return false;
        }
        // An external offset is meaningful only in the file whose header we just verified.
        if (th.version == kModelVersionV3 && e.part_index > 1) continue;
        TargetSection ts;
        ts.name = std::move(nm);
        ts.offset = e.offset;
        ts.bytes = e.bytes;
        std::memcpy(ts.sha256.data(), e.sha256, 32);
        out.push_back(std::move(ts));
    }
    return true;
}

}  // namespace

bool ModelFile::open(const std::string& path, std::string& err) {
    path_ = path;
    version_ = 0;
    file_bytes_ = 0;
    part_paths_.clear();
    sections_.clear();
    meta_ = Json{};
    meta_loaded_ = false;
    uint64_t actual = 0;
    std::vector<uint8_t> head;
    if (!read_file_header(path, actual, head, err)) return false;
    FileHeader h;
    std::memcpy(&h, head.data(), sizeof h);
    if (std::memcmp(h.magic, kModelMagic, sizeof kModelMagic) != 0) {
        err = path + ": not a .basalt model file (bad magic)";
        return false;
    }
    if (h.version != kModelVersion && h.version != kModelVersionV3) {
        err = path + ": .basalt version " + std::to_string(h.version) + ", this build reads versions 2 and 3" +
              (h.version < kModelVersion ? "; upgrade it with tools/migrations/basalt_v1_to_v2.py" : "");
        return false;
    }
    if (h.n_sections > kMaxSections) { err = path + ": the section table is too long"; return false; }
    if (actual < h.file_bytes) {
        err = path + ": truncated (" + std::to_string(actual) + " of " + std::to_string(h.file_bytes) + " bytes)";
        return false;
    }
    if (h.file_bytes < kHeaderBytes) { err = path + ": invalid declared file size"; return false; }
    version_ = h.version;
    file_bytes_ = h.file_bytes;

    std::vector<SectionEntry> raw_entries(h.n_sections);
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        std::memcpy(&raw_entries[i], head.data() + sizeof(FileHeader) + (size_t) i * sizeof(SectionEntry),
                    sizeof(SectionEntry));
    }

    if (h.version == kModelVersion) {
        part_paths_.push_back(path_);
        for (const SectionEntry& e : raw_entries) {
            Section s;
            if (!parse_section_name(e, s.name) || find(s.name)) {
                err = path + ": invalid or duplicate section name";
                return false;
            }
            s.path = path_;
            s.offset = e.offset;
            s.bytes = e.bytes;
            s.part = 1;
            std::memcpy(s.sha256, e.sha256, 32);
            if (s.offset % kSectionAlign != 0 || s.offset < kHeaderBytes || s.offset > file_bytes_ ||
                s.bytes > file_bytes_ - s.offset) {
                err = path + ": section '" + s.name + "' lies outside the file or is misaligned";
                return false;
            }
            if (s.name == "meta" && (!s.bytes || s.bytes > (64ull << 20))) {
                err = path + ": invalid metadata size";
                return false;
            }
            for (const auto& prev : sections_) {
                if (s.bytes && prev.bytes && prev.offset < s.offset + s.bytes && s.offset < prev.offset + prev.bytes) {
                    err = path + ": overlapping .basalt sections";
                    return false;
                }
            }
            sections_.push_back(std::move(s));
        }
        return true;
    }

    // ---- version 3: composite manifest sidecar or sibling multi-part pack
    if (h.part_index < 1 || h.part_count < 1 || h.part_count > kMaxSections || h.part_index > h.part_count) {
        err = path + ": invalid v3 part_index/part_count (" + std::to_string(h.part_index) + "/" +
              std::to_string(h.part_count) + ")";
        return false;
    }
    if (h.part_index != 1) {
        err = path + ": part " + std::to_string(h.part_index) + " of " + std::to_string(h.part_count) +
              "; open part 1";
        return false;
    }
    if ((h.flags & ~kV3FlagPartsManifest) != 0 || !all_zero(h.reserved, sizeof h.reserved)) {
        err = path + ": unsupported v3 header flags or non-zero reserved bytes";
        return false;
    }

    std::vector<uint64_t> part_sizes(h.part_count, 0);
    std::vector<std::vector<TargetSection>> ext_tables(h.part_count);
    part_paths_.assign(h.part_count, std::string());
    part_paths_[0] = path_;
    part_sizes[0] = h.file_bytes;
    const bool has_manifest = (h.flags & kV3FlagPartsManifest) != 0;

    if (has_manifest) {
        const SectionEntry* parts_entry = nullptr;
        for (const SectionEntry& e : raw_entries) {
            std::string nm;
            if (!parse_section_name(e, nm)) { err = path + ": invalid section name"; return false; }
            if (nm == "parts") {
                if (parts_entry != nullptr) { err = path + ": duplicate 'parts' manifest section"; return false; }
                parts_entry = &e;
            }
        }
        if (parts_entry == nullptr || parts_entry->part_index > 1 || parts_entry->offset < kHeaderBytes ||
            parts_entry->offset % kSectionAlign != 0 || parts_entry->bytes == 0 ||
            parts_entry->bytes > (1ull << 20) || parts_entry->offset > file_bytes_ ||
            parts_entry->bytes > file_bytes_ - parts_entry->offset) {
            err = path + ": missing or invalid local 'parts' manifest section";
            return false;
        }
        std::vector<uint8_t> raw_manifest((size_t) parts_entry->bytes);
        if (!read_range_at(FileRange(path_, parts_entry->offset, parts_entry->bytes), 0, raw_manifest.data(),
                           parts_entry->bytes, err)) {
            return false;
        }
        const auto msum = sha256_bytes(raw_manifest.data(), raw_manifest.size());
        if (std::memcmp(msum.data(), parts_entry->sha256, 32) != 0) {
            err = path + ": 'parts' manifest SHA-256 mismatch";
            return false;
        }
        Json mj;
        if (!parse_json((const char*) raw_manifest.data(), raw_manifest.size(), mj, err) || !mj.is_object()) {
            err = path + ": invalid 'parts' manifest JSON";
            return false;
        }
        const Json* ver = mj.get("version");
        const Json* parr = mj.get("parts");
        if (!ver || ver->type != Json::Type::Int || ver->neg || ver->u64() != 1 || !parr || !parr->is_array() ||
            parr->count != parr->items.size() || parr->count != h.part_count - 1) {
            err = path + ": unsupported 'parts' manifest schema";
            return false;
        }
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path base_dir = fs::weakly_canonical(fs::absolute(path_from_utf8(path_), ec).parent_path(), ec);
        if (ec || base_dir.empty()) { err = path + ": cannot resolve parent directory"; return false; }
        for (const Json& item : parr->items) {
            if (!item.is_object()) { err = path + ": invalid entry in 'parts' manifest"; return false; }
            const Json* jp = item.get("part");
            const Json* jpath = item.get("path");
            const Json* jbytes = item.get("file_bytes");
            const Json* jsha = item.get("header_sha256");
            if (!jp || jp->type != Json::Type::Int || jp->neg || jp->u64() < 2 || jp->u64() > h.part_count ||
                !jpath || !jpath->is_string() || jpath->s.empty() || jpath->s.find('\0') != std::string::npos ||
                !jbytes || jbytes->type != Json::Type::Int || jbytes->neg || jbytes->u64() < kHeaderBytes ||
                !jsha || !jsha->is_string()) {
                err = path + ": malformed part descriptor in 'parts' manifest";
                return false;
            }
            const uint32_t pnum = (uint32_t) jp->u64();
            if (!part_paths_[pnum - 1].empty()) {
                err = path + ": duplicate part " + std::to_string(pnum) + " in 'parts' manifest";
                return false;
            }
            std::array<uint8_t, 32> want_sha{};
            if (!parse_hex32(jsha->s, want_sha)) {
                err = path + ": invalid header_sha256 for part " + std::to_string(pnum);
                return false;
            }
            const fs::path ref_p = path_from_utf8(jpath->s);
            if (std::find(ref_p.begin(), ref_p.end(), "..") != ref_p.end()) {
                err = path + ": path traversal rejected in 'parts' manifest";
                return false;
            }
            const fs::path candidate = ref_p.is_relative() ? base_dir / ref_p : ref_p;
            const fs::path resolved = fs::canonical(candidate, ec);
            if (ec || !fs::is_regular_file(resolved, ec) || (ref_p.is_relative() && !is_within_dir(resolved, base_dir))) {
                err = path + ": part path escapes directory or is missing: " + jpath->s;
                return false;
            }
            if (resolved != candidate.lexically_normal()) {
                err = path + ": symlink in 'parts' manifest: " + jpath->s;
                return false;
            }
            const std::string resolved_str = path_to_utf8(resolved);
            uint64_t t_actual = 0;
            std::vector<uint8_t> t_head;
            if (!read_file_header(resolved_str, t_actual, t_head, err)) return false;
            if (t_actual < jbytes->u64()) {
                err = resolved_str + ": truncated referenced part";
                return false;
            }
            const auto got_sha = sha256_bytes(t_head.data(), t_head.size());
            if (got_sha != want_sha) {
                err = resolved_str + ": referenced source header SHA-256 mismatch (source changed)";
                return false;
            }
            FileHeader th{};
            if (!parse_target_header_sections(resolved_str, t_actual, t_head, th, ext_tables[pnum - 1], err)) {
                return false;
            }
            if (th.file_bytes != jbytes->u64()) {
                err = resolved_str + ": referenced part file_bytes mismatch";
                return false;
            }
            part_paths_[pnum - 1] = resolved_str;
            part_sizes[pnum - 1] = th.file_bytes;
        }
    } else if (h.part_count > 1) {
        std::filesystem::path dir;
        std::string prefix, ext;
        int width = 0;
        if (!parse_part1_filename(path_, dir, prefix, ext, width)) {
            err = path + ": multi-part v3 part 1 filename must end in -01.basalt (or -001.basalt, ...)";
            return false;
        }
        for (uint32_t p = 2; p <= h.part_count; ++p) {
            char numbuf[32];
            std::snprintf(numbuf, sizeof numbuf, "%0*u", width, p);
            const std::string sib = path_to_utf8(dir / path_from_utf8(prefix + numbuf + ext));
            uint64_t s_actual = 0;
            if (!platform::file_size(sib, s_actual)) {
                err = sib + ": missing";
                return false;
            }
            std::vector<uint8_t> s_head;
            if (!read_file_header(sib, s_actual, s_head, err)) return false;
            FileHeader sh{};
            std::memcpy(&sh, s_head.data(), sizeof sh);
            if (std::memcmp(sh.magic, kModelMagic, sizeof kModelMagic) != 0 || sh.version != kModelVersionV3 ||
                sh.part_index != p || sh.part_count != h.part_count ||
                std::memcmp(sh.pack_id, h.pack_id, sizeof h.pack_id) != 0) {
                err = sib + ": not this pack";
                return false;
            }
            if (sh.file_bytes < kHeaderBytes || s_actual < sh.file_bytes) {
                err = sib + ": truncated";
                return false;
            }
            if (sh.flags != 0 || !all_zero(sh.reserved, sizeof sh.reserved)) {
                err = sib + ": unsupported v3 sibling flags or non-zero reserved bytes";
                return false;
            }
            if (sh.n_sections > kMaxSections) {
                err = sib + ": invalid section table in part " + std::to_string(p);
                return false;
            }
            for (uint32_t i = 0; i < sh.n_sections; ++i) {
                SectionEntry se;
                std::memcpy(&se, s_head.data() + sizeof(FileHeader) + (size_t) i * sizeof(SectionEntry), sizeof se);
                TargetSection ts;
                if (!parse_section_name(se, ts.name)) {
                    err = sib + ": invalid section name";
                    return false;
                }
                ts.offset = se.offset;
                ts.bytes = se.bytes;
                std::memcpy(ts.sha256.data(), se.sha256, 32);
                ext_tables[p - 1].push_back(std::move(ts));
            }
            part_paths_[p - 1] = sib;
            part_sizes[p - 1] = sh.file_bytes;
        }
    }

    for (const SectionEntry& e : raw_entries) {
        Section s;
        if (!parse_section_name(e, s.name) || find(s.name)) {
            err = path + ": invalid or duplicate section name";
            return false;
        }
        if (e.flags != 0 || !all_zero(e.reserved, sizeof e.reserved)) {
            err = path + ": unsupported flags or non-zero reserved bytes in section '" + s.name + "'";
            return false;
        }
        const uint32_t sec_part = (e.part_index == 0) ? 1u : e.part_index;
        if (sec_part < 1 || sec_part > h.part_count || part_paths_[sec_part - 1].empty()) {
            err = path + ": section '" + s.name + "' references undeclared part " + std::to_string(sec_part);
            return false;
        }
        const uint64_t pbytes = part_sizes[sec_part - 1];
        s.path = part_paths_[sec_part - 1];
        s.offset = e.offset;
        s.bytes = e.bytes;
        s.part = sec_part;
        std::memcpy(s.sha256, e.sha256, 32);
        if (s.offset % kSectionAlign != 0 || s.offset < kHeaderBytes || s.offset > pbytes ||
            s.bytes > pbytes - s.offset) {
            err = path + ": section '" + s.name + "' lies outside part " + std::to_string(sec_part) +
                  " or is misaligned";
            return false;
        }
        if (sec_part >= 2) {
            const auto& table = ext_tables[sec_part - 1];
            if (has_manifest) {
                const auto it = std::find_if(table.begin(), table.end(), [&](const TargetSection& ts) {
                    return ts.name == s.name && ts.offset == s.offset && ts.bytes == s.bytes &&
                           std::memcmp(ts.sha256.data(), s.sha256, 32) == 0;
                });
                if (it == table.end()) {
                    err = path + ": external section '" + s.name + "' does not match any section in " + s.path;
                    return false;
                }
            } else if (!table.empty()) {
                const auto it = std::find_if(table.begin(), table.end(), [&](const TargetSection& ts) {
                    return ts.name == s.name && ts.offset == s.offset && ts.bytes == s.bytes &&
                           std::memcmp(ts.sha256.data(), s.sha256, 32) == 0;
                });
                if (it == table.end()) {
                    err = path + ": section '" + s.name + "' disagrees with part " + std::to_string(sec_part);
                    return false;
                }
            }
        }
        if (s.name == "meta" && (!s.bytes || s.bytes > (64ull << 20))) {
            err = path + ": invalid metadata size";
            return false;
        }
        for (const auto& prev : sections_) {
            if (prev.part == s.part && s.bytes && prev.bytes &&
                prev.offset < s.offset + s.bytes && s.offset < prev.offset + prev.bytes) {
                err = path + ": overlapping .basalt sections in part " + std::to_string(s.part);
                return false;
            }
        }
        sections_.push_back(std::move(s));
    }
    return true;
}

const ModelFile::Section* ModelFile::find(const std::string& name) const {
    for (const Section& s : sections_)
        if (s.name == name) return &s;
    return nullptr;
}

FileRange ModelFile::range(const std::string& name) const {
    const Section* s = find(name);
    // an empty section reads as absent (a zero size would mean "to the end of the file")
    if (s == nullptr || s->bytes == 0) return {};
    return FileRange(s->path, s->offset, s->bytes);
}

bool ModelFile::read(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
    const Section* s = find(name);
    if (s == nullptr) { err = path_ + " has no '" + name + "' section"; return false; }
    out.resize((size_t) s->bytes);
    if (s->bytes == 0) return true;
    return read_range_at(FileRange(s->path, s->offset, s->bytes), 0, out.data(), s->bytes, err);
}

bool ModelFile::verify_section(const std::string& name, std::string& err) const {
    const Section* s = find(name);
    if (s == nullptr) { err = path_ + " has no '" + name + "' section"; return false; }
    const int fd = platform::open_fd_utf8(s->path);
    if (fd < 0) { err = "cannot open " + s->path; return false; }
    constexpr uint64_t kChunk = 16ull << 20;
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(s->bytes, kChunk));
    Sha256 h;
    uint64_t done = 0;
    bool ok = true;
    while (done < s->bytes) {
        const uint64_t len = std::min<uint64_t>(buf.size(), s->bytes - done);
        if (!platform::pread_all(fd, buf.data(), len, s->offset + done)) {
            err = "short read verifying section '" + name + "' of " + s->path;
            ok = false;
            break;
        }
        h.update(buf.data(), (size_t) len);
        done += len;
    }
    platform::close_fd(fd);
    if (!ok) return false;
    const auto sum = h.finish();
    if (std::memcmp(sum.data(), s->sha256, 32) != 0) {
        err = path_ + ": section '" + name + "' SHA-256 mismatch";
        return false;
    }
    return true;
}

bool ModelFile::load_meta(std::string& err) {
    if (meta_loaded_) return true;
    std::vector<uint8_t> raw;
    if (!read("meta", raw, err)) return false;
    if (version_ == kModelVersionV3) {
        const auto digest = sha256_bytes(raw.data(), raw.size());
        if (std::memcmp(digest.data(), find("meta")->sha256, digest.size()) != 0) {
            err = path_ + ": meta section SHA-256 mismatch";
            return false;
        }
    }
    if (!parse_json((const char*) raw.data(), raw.size(), meta_, err)) { err = path_ + ": meta: " + err; return false; }
    if (!meta_.is_object()) { err = path_ + ": meta is not a JSON object"; return false; }
    meta_loaded_ = true;
    return true;
}

namespace {

MetaValue meta_value(const Json& j) {
    MetaValue v;
    switch (j.type) {
        case Json::Type::Bool: v.type = MetaType::BOOL; v.u = j.b ? 1 : 0; break;
        case Json::Type::Int:
            v.type = j.neg ? MetaType::I64 : MetaType::U64;
            v.u = j.neg ? (uint64_t(0) - j.u) : j.u;
            if (j.neg) v.f = -(double) j.u;
            break;
        case Json::Type::Float: v.type = MetaType::F64; v.f = j.f; break;
        case Json::Type::String: v.type = MetaType::STRING; v.s = j.s; break;
        case Json::Type::Array:
            v.type = MetaType::ARRAY;
            v.count = j.count;
            for (const Json& x : j.items) v.items.push_back(meta_value(x));
            v.elem = v.items.empty() ? MetaType::U32 : v.items[0].type;
            break;
        default: v.type = MetaType::U32; break;
    }
    return v;
}

}  // namespace

bool ModelFile::register_gguf_view(std::string& err) const {
    const Json* kv = meta_.get("gguf_kv");
    const Json* tensors = meta_.get("tensors");
    const Section* gg = find("gguf");
    if (kv == nullptr || !kv->is_object() || tensors == nullptr || !tensors->is_object()) {
        err = path_ + ": meta has no gguf_kv / tensors";
        return false;
    }
    auto view = std::make_shared<VirtualGguf>();
    view->part_paths.push_back(path_);
    auto part_for_path = [&](const std::string& p) -> uint32_t {
        for (size_t i = 0; i < view->part_paths.size(); ++i)
            if (view->part_paths[i] == p) return (uint32_t) i;
        view->part_paths.push_back(p);
        return (uint32_t) (view->part_paths.size() - 1);
    };
    for (const auto& [k, v] : kv->members) view->meta.emplace(k, meta_value(v));
    auto is_nonneg_int = [](const Json* j) { return j != nullptr && j->type == Json::Type::Int && !j->neg; };
    for (const auto& [name, t] : tensors->members) {
        const Json* type_id = t.get("type_id");
        const Json* shape = t.get("shape");
        const Json* off = t.get("offset");
        if (!is_nonneg_int(type_id) || type_id->u64() > std::numeric_limits<uint32_t>::max() ||
            shape == nullptr || !shape->is_array() || !is_nonneg_int(off) ||
            shape->items.empty() || shape->items.size() > 4 || shape->count != shape->items.size()) {
            err = path_ + ": meta.tensors['" + name + "'] is malformed";
            return false;
        }
        // a tensor may name another section (the Engram table or gguf_ampere); its offset is relative to that section
        const Section* sec = gg;
        if (const Json* sn = t.get("section")) {
            if (!sn->is_string()) { err = path_ + ": invalid tensor section"; return false; }
            sec = find(sn->s);
            if (sec == nullptr) {
                err = path_ + ": tensor " + name + " names a missing section " + sn->s;
                return false;
            }
        }
        if (sec == nullptr) {
            err = path_ + ": meta.tensors['" + name + "'] has no backing section (missing gguf)";
            return false;
        }
        TensorInfo ti;
        ti.name = name;
        for (const Json& d : shape->items) {
            if (!is_nonneg_int(&d) || !d.u) {
                err = path_ + ": meta.tensors['" + name + "'] has a non-integer or negative dimension";
                return false;
            }
            ti.shape.push_back(d.u64());
        }
        ti.type = (uint32_t) type_id->u64();
        int be = 0, bb = 0;
        const bool known = tensor_block_geometry(ti, be, bb);
        const uint64_t expected = known ? tensor_payload_bytes(ti) : 0;
        if (off->u64() >= sec->bytes || (known && (!expected || expected > sec->bytes - off->u64()))) {
            err = path_ + ": tensor " + name + " runs past the end of its section";
            return false;
        }
        if (const Json* nb = t.get("bytes")) {
            if (!is_nonneg_int(nb) || !nb->u || nb->u64() > sec->bytes - off->u64() || (known && nb->u64() < expected)) {
                err = path_ + ": tensor " + name + " runs past the end of its section";
                return false;
            }
        }
        ti.part = part_for_path(sec->path);
        ti.offset = sec->offset + off->u64();
        view->tensors.push_back(std::move(ti));
    }
    gguf_register_virtual(path_, std::move(view));
    return true;
}

// ================================ the sources ================================

void model_sources(const ModelFile& m, ModelSources& s) {
    s.dense = m.range("dense");
    s.dense_index = m.range("dense.index");
    s.experts = m.range("experts");
    s.experts_layout = m.range("experts.layout");
    s.hc8 = m.range("hc8");
    s.mtp_dense = m.range("mtp/dense");
    s.mtp_dense_index = m.range("mtp/dense.index");
    s.mtp_experts = m.range("mtp/experts");
    s.mtp_draft_vocab = m.range("mtp/draft_vocab");
    s.dflash2 = m.range("dflash2");
    s.vision = m.range("vision/mmproj");
    s.model_path = m.path();
}

// ================================ the hc8 table ================================

namespace {
std::map<std::string, Hc8Copy>& hc8_table() {
    static std::map<std::string, Hc8Copy> t;
    return t;
}
}  // namespace

void hc8_set_table(std::map<std::string, Hc8Copy> table) { hc8_table() = std::move(table); }

const Hc8Copy* hc8_find(const std::string& name, int rows, int cols) {
    const auto it = hc8_table().find(name);
    if (it == hc8_table().end() || (int) it->second.rows != rows || (int) it->second.cols != cols) return nullptr;
    return &it->second;
}

bool hc8_read(const FileRange& r, std::map<std::string, Hc8Copy>& out, std::string& err) {
    out.clear();
    Hc8Header h{};
    if (!read_range_at(r, 0, &h, sizeof h, err)) return false;
    if (std::memcmp(h.magic, "BASALTH8", 8) != 0 || h.version != 1) { err = "hc8: bad magic or version in " + r.path; return false; }
    const uint64_t total = r.size();
    if (h.n_entries > 4096) { err = "hc8: implausible entry count"; return false; }
    std::vector<Hc8Entry> entries(h.n_entries);
    if (h.n_entries && !read_range_at(r, sizeof h, entries.data(), entries.size() * sizeof(Hc8Entry), err)) return false;
    for (const Hc8Entry& e : entries) {
        Hc8Copy c;
        c.name.assign(e.name, strnlen(e.name, sizeof e.name));
        c.rows = e.rows;
        c.cols = e.cols;
        c.srow = e.srow;
        const auto mul_u64 = [](uint64_t a, uint64_t b, uint64_t& prod) {
            if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
            prod = a * b;
            return true;
        };
        uint64_t q_bytes = 0, s_elems = 0, s_bytes = 0;
        const bool ok_size = mul_u64(e.rows, e.cols, q_bytes) && mul_u64(e.rows, e.srow, s_elems) &&
                             mul_u64(s_elems, 2, s_bytes) &&
                             q_bytes <= std::numeric_limits<uint64_t>::max() - s_bytes;
        const uint64_t want = ok_size ? q_bytes + s_bytes : 0;
        if (!ok_size || !want || c.name.empty() || out.count(c.name) || e.bytes != want ||
            e.offset < sizeof h + entries.size() * sizeof(Hc8Entry) || e.offset > total || want > total - e.offset ||
            e.cols % 32 != 0 || e.srow != ((e.cols / 32 + 7) & ~7u)) {
            err = "hc8: entry " + c.name + " is malformed";
            return false;
        }
        c.data.resize((size_t) want);
        if (!read_range_at(r, e.offset, c.data.data(), want, err)) return false;
        out[c.name] = std::move(c);
    }
    return true;
}

}  // namespace basalt::core
