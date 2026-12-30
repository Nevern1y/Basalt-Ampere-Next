// tests/core/model_file_test.cpp - the .basalt reader (basalt/core/model_file.hpp) on a synthetic file: the table and
// its refusals, the JSON of `meta`, the GGUF view of the `gguf` section, the expert layout read from its section's
// text, and the hc8 table round trip.  No model, no GPU.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("basalt-model-file-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ignored; fs::remove_all(path, ignored); }
};

struct Sec { std::string name; std::string data; };

/// Minimal FIPS 180-4 SHA-256 for synthetic v3 container tests.
std::array<uint8_t, 32> test_sha256(const void* data, size_t len) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    auto compress = [&](const uint8_t* blk) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t) blk[4 * i] << 24) | ((uint32_t) blk[4 * i + 1] << 16) |
                   ((uint32_t) blk[4 * i + 2] << 8) | (uint32_t) blk[4 * i + 3];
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
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = len;
    while (rem >= 64) { compress(p); p += 64; rem -= 64; }
    uint8_t tail[128] = {};
    if (rem) std::memcpy(tail, p, rem);
    tail[rem] = 0x80;
    const size_t total_blk = (rem < 56) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(len) * 8u;
    for (int i = 0; i < 8; ++i) tail[total_blk - 1 - i] = static_cast<uint8_t>(bits >> (8 * i));
    compress(tail);
    if (total_blk == 128) compress(tail + 64);
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = (uint8_t) (h[i] >> 24);
        out[4 * i + 1] = (uint8_t) (h[i] >> 16);
        out[4 * i + 2] = (uint8_t) (h[i] >> 8);
        out[4 * i + 3] = (uint8_t) h[i];
    }
    return out;
}

std::string hex32(const std::array<uint8_t, 32>& d) {
    static const char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) { s[2 * i] = kHex[d[i] >> 4]; s[2 * i + 1] = kHex[d[i] & 15]; }
    return s;
}

std::string read_head_bytes(const fs::path& p) {
    std::string s((size_t) kHeaderBytes, '\0');
    std::ifstream(p, std::ios::binary).read(s.data(), (std::streamsize) kHeaderBytes);
    return s;
}

struct ExtSec { std::string name; uint32_t part; uint64_t off, bytes; std::array<uint8_t, 32> sha; };

void write_v3_file(const fs::path& path, const std::vector<Sec>& local_secs, const std::vector<ExtSec>& ext_secs,
                   uint32_t part_index, uint32_t part_count, const std::array<uint8_t, 16>& pack_id, uint32_t flags = 0,
                   bool truncate = false) {
    std::vector<char> file((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, 8);
    h.version = kModelVersionV3;
    h.n_sections = (uint32_t) (local_secs.size() + ext_secs.size());
    h.part_index = part_index;
    h.part_count = part_count;
    std::memcpy(h.pack_id, pack_id.data(), 16);
    h.flags = flags;
    size_t idx = 0;
    for (const auto& sec : local_secs) {
        const uint64_t off = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), sec.data.begin(), sec.data.end());
        SectionEntry e{};
        std::memcpy(e.name, sec.name.data(), sec.name.size());
        e.offset = off;
        e.bytes = sec.data.size();
        const auto sha = test_sha256(sec.data.data(), sec.data.size());
        std::memcpy(e.sha256, sha.data(), 32);
        e.part_index = part_index;
        std::memcpy(file.data() + sizeof h + idx++ * sizeof e, &e, sizeof e);
    }
    for (const auto& ex : ext_secs) {
        SectionEntry e{};
        std::memcpy(e.name, ex.name.data(), ex.name.size());
        e.offset = ex.off;
        e.bytes = ex.bytes;
        std::memcpy(e.sha256, ex.sha.data(), 32);
        e.part_index = ex.part;
        std::memcpy(file.data() + sizeof h + idx++ * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    if (truncate) file.resize(file.size() - 10);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
}

/// Writes a model file with the given sections, each at a multiple of kSectionAlign.
std::string write_model(const fs::path& path, const std::vector<Sec>& secs, bool truncate = false,
                        uint32_t version = kModelVersion) {
    std::vector<char> file((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, 8);
    h.version = version;
    h.n_sections = (uint32_t) secs.size();
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        SectionEntry e{};
        std::memcpy(e.name, secs[i].name.data(), secs[i].name.size());
        e.offset = off;
        e.bytes = secs[i].data.size();
        const auto sha = test_sha256(secs[i].data.data(), secs[i].data.size());
        std::memcpy(e.sha256, sha.data(), 32);
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    if (truncate) file.resize(file.size() - 10);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

/// An hc8 section holding one copy (the layout model_file.hpp describes).
std::string hc8_section(const Hc8Copy& c) {
    Hc8Header h{};
    std::memcpy(h.magic, "BASALTH8", 8);
    h.version = 1;
    h.n_entries = 1;
    Hc8Entry e{};
    std::memcpy(e.name, c.name.data(), c.name.size());
    e.rows = c.rows;
    e.cols = c.cols;
    e.srow = c.srow;
    e.offset = 256;
    e.bytes = c.data.size();
    std::string out(256, '\0');
    std::memcpy(out.data(), &h, sizeof h);
    std::memcpy(out.data() + sizeof h, &e, sizeof e);
    out.append(c.data.begin(), c.data.end());
    return out;
}
}  // namespace

int main() {
    TempDir d;
    // the gguf section: two tensors at kTensorAlign
    std::string gg(2 * kTensorAlign, '\0');
    for (size_t i = 0; i < 100; ++i) gg[i] = (char) i;
    for (size_t i = 0; i < 40; ++i) gg[kTensorAlign + i] = (char) (200 + i);
    const std::string meta =
        R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.expert_count":512,)"
        R"("qwen4exp.rope.freq_base":10000000.0,"tok":["a","b","c"],"neg":-3,"name":"hé"},)"
        R"("tensors":{"a.weight":{"type":"F32","type_id":0,"shape":[25],"bytes":100,"offset":0},)"
        R"("b.weight":{"type":"F32","type_id":0,"shape":[5,2],"bytes":40,"offset":4096}}})";
    basalt::core::Hc8Copy c;
    c.name = "blk.0.hc_attn_down.weight";
    c.rows = 3; c.cols = 64; c.srow = 8;
    c.data.resize(3 * 64 + 3 * 8 * 2);
    for (size_t i = 0; i < c.data.size(); ++i) c.data[i] = (uint8_t) (i * 7);
    std::string err;
    const std::string hc8_bytes = hc8_section(c);
    const std::string layout =
        "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 2, total 0)\n";

    const std::string path = write_model(d.path / "m.basalt", {{"meta", meta}, {"gguf", gg}, {"hc8", hc8_bytes},
                                                                {"experts.layout", layout}});
    std::printf("1. the table\n");
    ModelFile m;
    check(m.open(path, err), "open: " + err);
    check(m.find("gguf") != nullptr && m.find("nothing") == nullptr, "find");
    check(m.range("gguf").offset % kSectionAlign == 0 && m.range("gguf").bytes == gg.size(), "a section is aligned and sized");
    check(m.range("nothing").empty(), "an absent section is an empty range");
    std::vector<uint8_t> raw;
    check(m.read("gguf", raw, err) && raw.size() == gg.size() && raw[5] == 5, "read a section");
    {
        ModelFile bad;
        std::string e2;
        const std::string trunc = write_model(d.path / "t.basalt", {{"meta", meta}}, true);
        check(!bad.open(trunc, e2) && e2.find("truncated") != std::string::npos, "a truncated file is refused: " + e2);
        std::ofstream(d.path / "n.basalt") << std::string(70000, 'x');
        check(!bad.open((d.path / "n.basalt").string(), e2), "a file without the magic is refused");
        const std::string v1 = write_model(d.path / "v1.basalt", {{"meta", meta}}, false, 1);
        check(!bad.open(v1, e2) && e2.find("version 1") != std::string::npos &&
                  e2.find("tools/migrations/basalt_v1_to_v2.py") != std::string::npos,
              "a version 1 file is refused with the migration's name: " + e2);
    }

    std::printf("2. meta and the GGUF view\n");
    check(m.load_meta(err), "load_meta: " + err);
    check(m.register_gguf_view(err), "register_gguf_view: " + err);
    {
        const basalt::GgufModel g(std::vector<std::string>{path});
        const basalt::MetaValue* ec = g.meta().get("qwen4exp.expert_count");
        const basalt::MetaValue* fb = g.meta().get("qwen4exp.rope.freq_base");
        const basalt::MetaValue* nm = g.meta().get("name");
        const basalt::MetaValue* tk = g.meta().get("tok");
        check(ec && ec->u == 512 && fb && fb->num() == 1e7 && nm && nm->s == "h\xc3\xa9" && tk && tk->count == 3,
              "kv: integer, float, escaped string, array");
        size_t shard = 9;
        const basalt::TensorInfo* t = g.find("b.weight", &shard);
        check(t && shard == 0 && t->shape.size() == 2 && t->shape[1] == 2 && t->type == 0 &&
                  g.shard(0).data_start() + t->offset == m.range("gguf").offset + 4096 &&
                  g.shard(0).tensor_data(*t)[0] == (uint8_t) 200,
              "a tensor is at the section offset + its own, and its bytes are in the mapping");
        check(g.in_bounds(*t, 0), "in_bounds");
    }

    std::printf("3. the expert layout text and the hc8 table\n");
    {
        std::vector<uint8_t> text;
        check(m.read("experts.layout", text, err), "read the layout section");
        // a header of the .basalt spelling with no rows is refused as incomplete, not for its header
        const bool ok = basalt::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 2, 2, err, 2560, 640);
        check(!ok && err.find("missing or not contiguous") != std::string::npos,
              "\"# experts v5\" is read as a layout header: " + err);
        check(!basalt::kernels::cpu::expert_layout_load_text(std::string(), 2, 2, err, 2560, 640), "empty text is refused");
    }
    {
        std::map<std::string, Hc8Copy> back;
        check(hc8_read(m.range("hc8"), back, err) && back.count(c.name) && back[c.name].data == c.data &&
                  back[c.name].rows == 3 && back[c.name].srow == 8,
              "the hc8 section reads back byte for byte: " + err);
        hc8_set_table(back);
        check(hc8_find(c.name, 3, 64) != nullptr && hc8_find(c.name, 3, 32) == nullptr && hc8_find("x", 3, 64) == nullptr,
              "hc8_find matches name and shape");
    }

    std::printf("4. integer bounds, malformed GGUF view, range and hc8 overflow guards\n");
    {
        Json j;
        std::string jerr;
        const std::string jtxt =
            R"({"u64_max":18446744073709551615,"u64_over":18446744073709551616,)"
            R"("i64_min":-9223372036854775808,"i64_under":-9223372036854775809,"neg_zero":-0})";
        check(parse_json(jtxt.data(), jtxt.size(), j, jerr), "parse boundary integers: " + jerr);
        const Json* umax = j.get("u64_max");
        const Json* uover = j.get("u64_over");
        const Json* imin = j.get("i64_min");
        const Json* iunder = j.get("i64_under");
        const Json* nzero = j.get("neg_zero");
        check(umax && umax->type == Json::Type::Int && !umax->neg &&
                  umax->u64() == std::numeric_limits<uint64_t>::max(),
              "20-digit UINT64_MAX parses as exact Int");
        check(uover && uover->type == Json::Type::Float, "UINT64_MAX + 1 falls back to Float");
        check(imin && imin->type == Json::Type::Int && imin->neg &&
                  imin->i64() == std::numeric_limits<int64_t>::min(),
              "INT64_MIN parses as exact signed Int without UB");
        check(iunder && iunder->type == Json::Type::Float, "INT64_MIN - 1 falls back to Float");
        check(nzero && nzero->type == Json::Type::Int && !nzero->neg && nzero->u64() == 0,
              "-0 normalizes to non-negative zero");
    }
    {
        uint8_t buf[4] = {};
        std::string rerr;
        FileRange overflow_range(path, std::numeric_limits<uint64_t>::max() - 10, 0);
        check(!read_range_at(overflow_range, 20, buf, sizeof buf, rerr) &&
                  rerr.find("overflow") != std::string::npos,
              "read_range_at rejects uint64 offset overflow: " + rerr);
    }
    {
        const std::vector<std::string> bad_metas = {
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":-1,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":4294967296,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[-4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":-1}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":999999}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":0,"bytes":-8}}})",
        };
        for (size_t idx = 0; idx < bad_metas.size(); ++idx) {
            const std::string bp = write_model(d.path / ("bad_meta_" + std::to_string(idx) + ".basalt"),
                                               {{"meta", bad_metas[idx]}, {"gguf", gg}});
            ModelFile bm;
            std::string berr;
            check(bm.open(bp, berr) && bm.load_meta(berr) && !bm.register_gguf_view(berr),
                  "malformed tensor metadata #" + std::to_string(idx) + " refused: " + berr);
        }
    }
    {
        Hc8Header hh{};
        std::memcpy(hh.magic, "BASALTH8", 8);
        hh.version = 1;
        hh.n_entries = 1;
        Hc8Entry he{};
        std::memcpy(he.name, "blk.0.overflow", 14);
        he.rows = 0x80000000u;
        he.cols = 0x80000000u;   // rows*cols (2^62) + rows*srow*2 (3*2^62) wraps to 0 mod 2^64, while cols % 32 == 0
        he.srow = 0xC0000000u;
        he.offset = 256;
        he.bytes = 0;
        std::string bad_hc8(256, '\0');
        std::memcpy(bad_hc8.data(), &hh, sizeof hh);
        std::memcpy(bad_hc8.data() + sizeof hh, &he, sizeof he);
        const std::string hp = write_model(d.path / "bad_hc8.basalt", {{"hc8", bad_hc8}});
        ModelFile hm;
        std::string herr;
        std::map<std::string, Hc8Copy> out_hc8;
        check(hm.open(hp, herr) && !hc8_read(hm.range("hc8"), out_hc8, herr),
              "hc8_read rejects rows*cols uint64 overflow: " + herr);
    }
    std::printf("5. Basalt v3 multi-part sibling pack and composite sidecar\n");
    {
        std::array<uint8_t, 16> pid = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        std::string g1(4096, '\0'), g2(4096, '\0');
        g1[0] = 42; g2[0] = 99;
        const std::string mp_meta =
            R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp"},)"
            R"("tensors":{"t1.weight":{"type":"F32","type_id":0,"shape":[4],"bytes":16,"offset":0},)"
            R"("t2.weight":{"type":"F32","type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf2"}}})";
        const fs::path p1 = d.path / "split-01.basalt";
        const fs::path p2 = d.path / "split-02.basalt";
        write_v3_file(p2, {{"gguf2", g2}}, {}, 2, 2, pid);
        ExtSec ex{"gguf2", 2, kSectionAlign, g2.size(), test_sha256(g2.data(), g2.size())};
        write_v3_file(p1, {{"meta", mp_meta}, {"gguf", g1}}, {ex}, 1, 2, pid);
        ModelFile mv3;
        std::string verr;
        check(mv3.open(p1.string(), verr) && mv3.version() == 3 && mv3.part_paths().size() == 2,
              "v3 sibling multi-part opens: " + verr);
        check(mv3.load_meta(verr) && mv3.register_gguf_view(verr), "v3 multi-part registers virtual GGUF: " + verr);
        {
            const basalt::GgufFile gf(p1.string());
            const auto* t1 = gf.find("t1.weight");
            const auto* t2 = gf.find("t2.weight");
            check(t1 && t2 && gf.tensor_data(*t1)[0] == 42 && gf.tensor_data(*t2)[0] == 99 &&
                      gf.tensor_path(*t2) == p2.string() && t1->part == 0 && t2->part == 1,
                  "v3 multi-part reads tensors across both part files");
        }
        ModelFile bad;
        std::string berr;
        check(!bad.open(p2.string(), berr) && berr.find("open part 1") != std::string::npos,
              "v3 refuses opening part 2 directly: " + berr);
        // Wrong pack_id refused
        std::array<uint8_t, 16> pid2 = pid; pid2[0] ^= 0xff;
        write_v3_file(p2, {{"gguf2", g2}}, {}, 2, 2, pid2);
        check(!bad.open(p1.string(), berr) && berr.find("not this pack") != std::string::npos,
              "v3 refuses mismatched pack_id: " + berr);
        // Truncated part 2 refused
        write_v3_file(p2, {{"gguf2", g2}}, {}, 2, 2, pid, 0, true);
        check(!bad.open(p1.string(), berr) && berr.find("truncated") != std::string::npos,
              "v3 refuses truncated part 2: " + berr);
        // Missing part 2 refused
        fs::remove(p2);
        check(!bad.open(p1.string(), berr) && berr.find("missing") != std::string::npos,
              "v3 refuses missing part 2: " + berr);

        // Composite sidecar referencing v2 pack (zero-copy)
        const std::string src_v2 = path;
        const std::string src_head = read_head_bytes(src_v2);
        const std::string src_hsha = hex32(test_sha256(src_head.data(), src_head.size()));
        const uint64_t src_bytes = fs::file_size(src_v2);
        ModelFile orig;
        orig.open(src_v2, verr);
        const auto* orig_gg = orig.find("gguf");
        const std::string local_gg_amp(4096, 7);
        const std::string sc_meta =
            R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp"},)"
            R"("tensors":{"a.weight":{"type":"F32","type_id":0,"shape":[25],"bytes":100,"offset":0},)"
            R"("amp.weight":{"type":"F32","type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf_ampere"}}})";
        const std::string manifest = std::string(R"({"version":1,"parts":[{"part":2,"path":"m.basalt","file_bytes":)") +
                                     std::to_string(src_bytes) + R"(,"header_sha256":")" + src_hsha + R"("}]})";
        std::array<uint8_t, 32> orig_gg_sha{};
        std::memcpy(orig_gg_sha.data(), orig_gg->sha256, 32);
        ExtSec ex_gg{"gguf", 2, orig_gg->offset, orig_gg->bytes, orig_gg_sha};
        const fs::path sc = d.path / "sidecar.basalt";
        write_v3_file(sc, {{"parts", manifest}, {"gguf_ampere", local_gg_amp}, {"meta", sc_meta}}, {ex_gg},
                      1, 2, pid, kV3FlagPartsManifest);
        ModelFile sm;
        check(sm.open(sc.string(), verr) && sm.load_meta(verr) && sm.register_gguf_view(verr),
              "v3 composite sidecar opens and registers virtual GGUF: " + verr);
        {
            const basalt::GgufFile sg(sc.string());
            const auto* ta = sg.find("a.weight");
            const auto* tamp = sg.find("amp.weight");
            check(ta && tamp && sg.tensor_data(*ta)[5] == 5 && sg.tensor_data(*tamp)[0] == 7 &&
                      ta->part != tamp->part,
                  "v3 composite sidecar reads external gguf and local gguf_ampere without overlap");
        }
        check(sm.verify_section("gguf", verr) && sm.verify_section("gguf_ampere", verr),
              "section verification follows the backing part, not just the local file");
        {
            std::fstream f(sc, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp((std::streamoff) sm.find("gguf_ampere")->offset + 63);
            f.put('X');
        }
        check(!sm.verify_section("gguf_ampere", berr) && berr.find("SHA-256") != std::string::npos,
              "verification rejects a modified slab boundary byte");
        {
            std::fstream f(sc, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp((std::streamoff) sm.find("meta")->offset + 2);
            f.put('X');
        }
        check(bad.open(sc.string(), berr) && !bad.load_meta(berr) && berr.find("SHA-256") != std::string::npos,
              "a structurally valid but modified sidecar metadata section is refused");
        ExtSec alias = ex_gg;
        alias.name = "dflash";
        write_v3_file(sc, {{"parts", manifest}, {"meta", sc_meta}}, {alias}, 1, 2, pid, kV3FlagPartsManifest);
        check(!bad.open(sc.string(), berr) && berr.find("does not match") != std::string::npos,
              "the correct bytes under the wrong external section role are refused");
        // Negative: path traversal rejected
        const std::string bad_trav = std::string(R"({"version":1,"parts":[{"part":2,"path":"../m.basalt","file_bytes":)") +
                                     std::to_string(src_bytes) + R"(,"header_sha256":")" + src_hsha + R"("}]})";
        write_v3_file(d.path / "sc_trav.basalt", {{"parts", bad_trav}, {"meta", sc_meta}}, {ex_gg}, 1, 2, pid,
                      kV3FlagPartsManifest);
        check(!bad.open((d.path / "sc_trav.basalt").string(), berr) && berr.find("traversal") != std::string::npos,
              "v3 sidecar rejects relative path traversal: " + berr);
        // Negative: bad header_sha256 rejected
        const std::string bad_sha = std::string(R"({"version":1,"parts":[{"part":2,"path":"m.basalt","file_bytes":)") +
                                    std::to_string(src_bytes) + R"(,"header_sha256":")" + std::string(64, '0') + R"("}]})";
        write_v3_file(d.path / "sc_sha.basalt", {{"parts", bad_sha}, {"meta", sc_meta}}, {ex_gg}, 1, 2, pid,
                      kV3FlagPartsManifest);
        check(!bad.open((d.path / "sc_sha.basalt").string(), berr) && berr.find("SHA-256") != std::string::npos,
              "v3 sidecar rejects mismatched source header SHA-256: " + berr);
        // Negative: fabricated external offset not in source header rejected
        ExtSec ex_fake{"gguf", 2, orig_gg->offset + kSectionAlign, orig_gg->bytes, orig_gg_sha};
        write_v3_file(d.path / "sc_fake.basalt", {{"parts", manifest}, {"meta", sc_meta}}, {ex_fake}, 1, 2, pid,
                      kV3FlagPartsManifest);
        check(!bad.open((d.path / "sc_fake.basalt").string(), berr) &&
                  berr.find("does not match any section") != std::string::npos,
              "v3 sidecar rejects fabricated external section slice: " + berr);
    }
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
