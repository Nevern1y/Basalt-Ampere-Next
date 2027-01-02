#include <algorithm>
#include <cstring>
#include <limits>
#include <tuple>
// src/models/museglimmer/pack.cpp - reads the Muse Glimmer pack's meta section.
#include "models/museglimmer/pack.hpp"

#include "models/museglimmer/model.hpp"

#include "basalt/model/pack_json.hpp"

namespace basalt::models::museglimmer {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

bool natural(const Json* j) { return j && j->type == Json::Type::Int && !j->neg; }

bool equals(const Json* j, const char* value) { return j && j->is_string() && j->s == value; }

bool sha256_text(const Json* j) {
    return j && j->is_string() && j->s.size() == 64 && j->s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// Json retains only a sample of large arrays. Compare complete tokenizer sections separately.
bool same_field(const Json& a, const Json* b) {
    if (!b || a.type != b->type || a.b != b->b || a.neg != b->neg || a.u != b->u || a.f != b->f || a.s != b->s ||
        a.count != b->count || a.members.size() != b->members.size() || a.items.size() != b->items.size()) return false;
    for (size_t i = 0; i < a.items.size(); ++i)
        if (!same_field(a.items[i], &b->items[i])) return false;
    for (const auto& [key, field] : a.members)
        if (!same_field(field, b->get(key))) return false;
    return true;
}

bool companion(const Pack& p, std::string& err) {
    const auto& file = p.file;
    const auto& meta = file.meta();
    const auto* ref = meta.get("sections_from");
    const auto* gg = file.find("gguf");
    const auto* df = file.find("dflash");
    err = file.path() + ": invalid Muse companion reference";
    if (!ref || !gg || gg->part != 1 || !df || df->part != 0 || file.part_paths().size() != 2 ||
        !file.find("parts") || !file.find("meta") || file.find("meta")->part != 0 || !natural(ref->get("size")) ||
        !sha256_text(ref->get("header_sha256")) || !sha256_text(ref->get("fingerprint_sha256_first_last_64mib_and_size")))
        return false;
    std::vector<uint8_t> raw;
    Json manifest;
    if (!file.read("parts", raw, err) || !core::parse_json((const char*) raw.data(), raw.size(), manifest, err)) return false;
    const Json* parts = manifest.get("parts");
    if (!parts || parts->items.size() != 1 || !same_field(*ref->get("header_sha256"), parts->items[0].get("header_sha256")))
        return false;
    const auto* filename = parts->items[0].get("path");
    if (!filename || !filename->is_string() || !equals(ref->get("path"), filename->s.substr(filename->s.find_last_of("/\\") + 1).c_str()))
        return false;
    core::ModelFile base;
    if (!base.open(gg->path, err) || base.part_paths().size() != 1 || base.file_bytes() != ref->get("size")->u64() ||
        !base.verify_section("meta", err) || !base.load_meta(err)) return false;
    const auto* source = base.meta().get("sources");
    const auto* paired = meta.get("sources");
    const auto* kv = base.meta().get("gguf_kv");
    const auto* tensors = base.meta().get("tensors");
    if (!equals(base.meta().get("arch"), "museglimmer") || !kv || !kv->is_object() || !tensors || !tensors->is_object() ||
        !source || source->items.size() != 1 || !paired || paired->items.size() != 2 || !base.find("gguf") ||
        base.find("dflash") || kv->get("museglimmer.dflash.block_count")) return false;
    for (const auto& [key, field] : source->items[0].members)
        if (!same_field(field, paired->items[0].get(key))) return false;
    for (const auto& [key, field] : kv->members)
        if (key != "general.name" && !same_field(field, meta.get("gguf_kv")->get(key))) return false;
    for (const auto& [name, field] : tensors->members)
        if (!same_field(field, meta.get("tensors")->get(name))) return false;
    for (const auto& [name, t] : p.tensors)
        if (t.section == "gguf" && !tensors->get(name)) return false;
    for (const auto& s : base.sections()) {
        if (!s.name.starts_with("tokenizer/")) continue;
        const auto* local = file.find(s.name);
        if (!local || local->part != 0 || local->bytes != s.bytes || std::memcmp(local->sha256, s.sha256, 32) ||
            !file.verify_section(s.name, err)) return false;
    }
    for (const auto& s : file.sections())
        if (s.name.starts_with("tokenizer/") && !base.find(s.name)) return false;
    err.clear();
    return true;
}

bool atx_drafter(const Pack& p, const Json& kv, size_t n_draft, std::string& err) {
    const auto& g = p.geo;
    const auto& d = g.draft;
    const auto* section = p.file.find("dflash");
    const auto* sources = p.file.meta().get("sources");
    const auto* causal = kv.get("museglimmer.dflash.attention.causal");
    const auto* pattern = kv.get("museglimmer.dflash.attention.sliding_window_pattern");
    const auto* taps = kv.get("museglimmer.dflash.target_layers");
    err = p.file.path() + ": invalid ATX DFlash geometry or source binding";
    if (!g.atx || !g.channel_norm || !section || section->part != 0 || d.layers != kTaps || d.block != kRows ||
        d.top_k != 16 || d.mask_id != 201818 || d.rope_base != g.rope_base || d.eps != g.rms_eps ||
        !causal || causal->type != Json::Type::Bool || causal->b || !pattern || pattern->count != (uint64_t) d.layers ||
        !sources || sources->count != (kv.get("museglimmer.vision.block_count") ? 3u : 2u) || !taps) return false;
    for (const auto& s : sources->items) {
        if (!natural(s.get("size")) || !s.get("size")->u64() || !s.get("path") || !s.get("path")->is_string() ||
            s.get("path")->s.empty() || !sha256_text(s.get("fingerprint_sha256_first_last_64mib_and_size")) ||
            (s.get("sha256") && !sha256_text(s.get("sha256")))) return false;
    }
    for (const auto& x : pattern->items)
        if (x.type != Json::Type::Bool || !x.b) return false;
    for (const auto& x : taps->items)
        if (!natural(&x)) return false;
    for (int i = 0; i < g.n_layers; ++i)
        if (g.swa[(size_t) i] != ((i + 1) % 4 != 0)) return false;
    for (const char* key : {"context_length", "embedding_length", "attention.value_length", "attention.sliding_window",
                            "rope.freq_base", "attention.layer_norm_rms_epsilon"}) {
        const auto* value = kv.get(std::string("museglimmer.") + key);
        if (!value || !same_field(*value, kv.get(std::string("museglimmer.dflash.") + key))) return false;
    }
    const auto matches = [&](const char* key, int expected) {
        const auto* j = kv.get(std::string("museglimmer.dflash.") + key);
        return natural(j) && j->u64() == (uint64_t) expected;
    };
    if (!matches("attention.value_length", d.hd) || !matches("conv_kernel_size", d.conv_kernel) ||
        !matches("conv_group_size", d.conv_group)) return false;
    // The draft has a closed role set. Require canonical offsets as well as non-overlap: swapping two
    // same-sized FC cuts or K and V must not silently change which matrix a role consumes.
    uint64_t end = 0;
    size_t count = 0;
    const auto want = [&](const std::string& name, int type, std::initializer_list<uint64_t> dims, const char* how) {
        const auto* t = p.find(name);
        const auto* desc = p.file.meta().get("tensors")->get(name);
        const char* label = type == atx::ait2 ? atx::name(type) : type == atx::s4g64 ? atx::s4g64_name() : type == 2 ? "Q4_0" : "BF16";
        const uint64_t start = (end + core::kTensorAlign - 1) & ~(core::kTensorAlign - 1);
        uint64_t elements = 1;
        for (auto dim : dims) elements *= dim;
        const uint64_t bytes = type == 2 ? elements / 32 * 18 : type == 30 ? elements * 2 :
                               type == atx::ait2 ? elements / 512 * 130 : elements / 64 * 34;
        if (!t || t->section != "dflash" || t->offset != section->offset + start || t->type != type || t->bytes != bytes ||
            !std::equal(t->shape.begin(), t->shape.end(), dims.begin(), dims.end()) || !equals(desc->get("type"), label) ||
            !equals(desc->get("how"), how)) {
            err = p.file.path() + ": invalid ATX DFlash tensor, layout or role: " + name;
            return false;
        }
        end = start + bytes;
        ++count;
        return true;
    };
    const uint64_t e = g.n_embd, f = g.n_ff, q = d.n_head * d.hd, k = d.n_kv * d.hd, hd = d.hd, r = d.rank, v = g.n_vocab;
    for (int j = 0; j < kTaps; ++j)
        if (!want("dflash.fc." + std::to_string(j) + ".weight", atx::ait2, {e, e}, "fc_slab_slice")) return false;
    if (!want("dflash.hidden_norm.weight", 30, {e}, "to_bf16") || !want("dflash.norm.weight", 30, {e}, "to_bf16") ||
        !want("dflash.selector.hidden.weight", 30, {e, r}, "to_bf16") || !want("dflash.selector.pred", 2, {r, v}, "as_stored") ||
        !want("dflash.selector.succ", 2, {r, v}, "as_stored")) return false;
    for (int l = 0; l < d.layers; ++l) {
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        for (const auto& [key, cols, rows] : {std::tuple{"attn_q", e, q}, {"attn_k", e, k}, {"attn_v", e, k}, {"attn_output", q, e},
                                             {"ffn_gate", e, f}, {"ffn_up", e, f}, {"ffn_down", f, e}})
            if (!want(b + key + ".weight", atx::ait2, {cols, rows}, "as_stored")) return false;
        for (const char* block : {"attn", "ffn"}) {
            if (!want(b + block + "_conv.weight", atx::s4g64, {e, 4 * e / d.conv_group}, "as_stored") ||
                !want(b + block + "_conv.base", 30, {e, 2, 2}, "to_bf16") ||
                !want(b + (block[0] == 'a' ? "attn_norm.weight" : "post_attention_norm.weight"), 30, {e}, "to_bf16")) return false;
        }
        if (!want(b + "attn_q_norm.weight", 30, {hd}, "to_bf16") || !want(b + "attn_k_norm.weight", 30, {hd}, "to_bf16")) return false;
    }
    if (count != n_draft || end != section->bytes) {
        err = p.file.path() + ": unexpected DFlash tensor count or section length";
        return false;
    }
    err.clear();
    return true;
}

/// The key=value tokens of an stq.layout header: line 0 "# stq dense pair1 v1" (its suffix may carry tokens) and the
/// '#' comment lines that follow it; the first non-# non-empty line ends the header, so a data row cannot spoof one.
/// False with `err` when line 0 is not the header or `codebook=` appears twice.
bool stq_layout_header(const std::string& text, std::string& codebook, bool& codebook_seen, std::string& tile_order,
                       std::string& digest, std::string& hadamard, std::string& err) {
    std::vector<std::string> lines;
    size_t b = 0;
    for (;;) {
        const size_t nl = text.find('\n', b);
        std::string ln = nl == std::string::npos ? text.substr(b) : text.substr(b, nl - b);
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        lines.push_back(std::move(ln));
        if (nl == std::string::npos) break;
        b = nl + 1;
    }
    const std::string kHeader = "# stq dense pair1 v1";
    if (lines[0] != kHeader && !lines[0].starts_with(kHeader + " ")) {
        err = "stq.layout line 0 is not \"" + kHeader + "\"";
        return false;
    }
    std::string tokens;
    if (lines[0].size() > kHeader.size()) tokens = lines[0].substr(kHeader.size() + 1);
    bool dup = false;
    const auto scan = [&](const std::string& s) {
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
            const size_t j = i;
            while (i < s.size() && s[i] != ' ' && s[i] != '\t') ++i;
            if (i == j) continue;
            const std::string tok = s.substr(j, i - j);
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
            if (key == "codebook") {
                if (codebook_seen)
                    dup = true;
                else {
                    codebook_seen = true;
                    codebook = val;
                }
            } else if (key == "tile_order")
                tile_order = val;
            else if (key == "digest")
                digest = val;
            else if (key == "hadamard")
                hadamard = val;
        }
    };
    scan(tokens);
    for (size_t li = 1; li < lines.size(); ++li) {
        if (lines[li].empty()) continue;
        if (lines[li].front() != '#') break;
        scan(lines[li].substr(1));
    }
    if (dup) {
        err = "stq.layout header carries codebook= twice";
        return false;
    }
    return true;
}

}  // namespace

bool text_table(Pack& p, std::string& err) {
    const Geometry& g = p.geo;
    const TensorRef* embd = p.find("token_embd.weight");
    p.mx8 = embd && embd->type == kTypeMxfp8;
    if (g.exl3) {
        if (!embd || embd->type != 30 || embd->shape.size() != 2 || embd->shape[0] != (uint64_t) g.n_embd ||
            embd->shape[1] != (uint64_t) g.n_vocab || embd->bytes != 2ull * g.n_embd * g.n_vocab) {
            err = "EXL3 needs a BF16 token table";
            return false;
        }
        const auto projection = [&](const std::string& name, int k, int rows) {
            const auto* t = p.find(name);
            if (t && exl3_type(t->type) && t->shape.size() == 2 && t->shape[0] == (uint64_t) k &&
                t->shape[1] == (uint64_t) rows && t->bytes == exl3_bytes(t->type, k, rows)) return true;
            err = "invalid EXL3 matrix: " + name;
            return false;
        };
        const int e = g.n_embd, f = g.n_ff, q = g.n_head * g.hd, k = g.n_kv * g.hd;
        const auto standard = [&](const std::string& name, int type, std::initializer_list<uint64_t> dims) {
            const auto* t = p.find(name);
            uint64_t bytes = type == 30 ? 2 : 4;
            for (auto dim : dims) bytes *= dim;
            if (t && t->type == type && t->bytes == bytes &&
                std::equal(t->shape.begin(), t->shape.end(), dims.begin(), dims.end())) return true;
            err = "invalid tensor in Dense EXL3 pack: " + name;
            return false;
        };
        const auto block = [&](const std::string& b, int qd, int kd, int ff, bool target) {
            return projection(b + "attn_q.weight", e, qd) && (!target || projection(b + "attn_gate.weight", e, qd)) &&
                   projection(b + "attn_k.weight", e, kd) && projection(b + "attn_v.weight", e, kd) &&
                   projection(b + "attn_output.weight", qd, e) && projection(b + "ffn_gate.weight", e, ff) &&
                   projection(b + "ffn_up.weight", e, ff) && projection(b + "ffn_down.weight", ff, e);
        };
        const uint64_t width = e;
        if (!projection("output.weight", e, g.n_vocab) || !standard("output_norm.weight", 0, {width})) return false;
        for (int l = 0; l < g.n_layers; ++l) {
            const auto b = "blk." + std::to_string(l) + ".";
            if (!block(b, q, k, f, true)) return false;
            for (const char* norm : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
                if (!standard(b + norm + ".weight", 0, {width})) return false;
        }
        const auto& d = g.draft;
        if (!d.layers) return true;
        // The same tensors drive CPU admission and device placement. Do not let
        // --spec 0 hide an invalid assistant or price a missing selector as free.
        const uint64_t rank = d.rank, vocab = g.n_vocab, dim = d.hd;
        for (int j = 0; j < kTaps; ++j)
            if (!projection("dflash.fc." + std::to_string(j) + ".weight", e, e)) return false;
        if (!standard("dflash.hidden_norm.weight", 30, {width}) || !standard("dflash.norm.weight", 30, {width}) ||
            !standard("dflash.selector.hidden.weight", 30, {width, rank}) ||
            !standard("dflash.selector.pred", 30, {rank, vocab}) || !standard("dflash.selector.succ", 30, {rank, vocab})) return false;
        const int dyn = 4 * e / d.conv_group;
        for (int l = 0; l < d.layers; ++l) {
            const auto b = "dflash.blk." + std::to_string(l) + ".";
            if (!block(b, d.n_head * d.hd, d.n_kv * d.hd, d.n_ff, false) ||
                !standard(b + "attn_norm.weight", 30, {width}) || !standard(b + "post_attention_norm.weight", 30, {width}) ||
                !standard(b + "attn_q_norm.weight", 30, {dim}) || !standard(b + "attn_k_norm.weight", 30, {dim})) return false;
            for (const char* kind : {"attn_conv", "ffn_conv"}) {
                if (!standard(b + kind + ".base", 30, {width, 2, 2})) return false;
                const auto name = b + kind + ".weight";
                const auto* t = p.find(name);
                if (t && t->type == 30) {
                    if (!standard(name, 30, {width, uint64_t(dyn)})) return false;
                } else if (!projection(name, e, dyn)) return false;
            }
        }
        return true;
    }
    if (!p.mx8) return true;
    const int64_t E = g.n_embd, F = g.n_ff, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const auto want = [&](const std::string& name, int64_t rows, int64_t K) {
        const TensorRef* t = p.find(name + ".weight");
        if (t && t->type == kTypeMxfp8 && K % 128 == 0 && rows % 16 == 0 && t->shape.size() == 2 && (int64_t) t->shape[0] == K &&
            (int64_t) t->shape[1] == rows && t->bytes == mx8_bytes(rows, K))
            return true;
        err = "an 8-bit pack's " + name + ".weight" +
              (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    };
    if (!want("token_embd", g.vocab_rows(), E) || !want("output", g.vocab_rows(), E)) return false;
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!want(b + "attn_qgkv", 2 * qd + 2 * kd, E) || !want(b + "attn_output", E, qd) || !want(b + "ffn_gate_up", 2 * F, E) ||
            !want(b + "ffn_down", E, F))
            return false;
    }
    for (const auto& [name, t] : p.tensors) {   // the tower's (v.) and the drafter's (dflash.) tensors are an NVFP4 pack's
        if (name.starts_with("v.") || name.starts_with("dflash.")) continue;
        int n = 0;
        if (name.ends_with(".scale") || name.ends_with(".input_scale") || name.find(".ffn_gate.") != std::string::npos ||
            name.find(".ffn_up.") != std::string::npos || stq_pair_type(t.type, n)) {
            err = "an 8-bit pack holds no " + name;
            return false;
        }
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err, true) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "museglimmer") {
        err = path + ": not a museglimmer pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("museglimmer." + s);
        if (!j && missing.empty()) missing = "museglimmer." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    if (const Json* native = kv->get("museglimmer.native_gguf")) g.native = native->b;
    if (const Json* exl3 = kv->get("museglimmer.native_exl3")) g.exl3 = exl3->b;
    if (g.exl3 && !g.native) {
        err = path + ": EXL3 requires separate projections";
        return false;
    }
    if (const Json* channels = kv->get("museglimmer.attention.channel_norm")) g.channel_norm = channels->b;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.hd = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window");
    g.swa = bools(k("attention.sliding_window_pattern"));
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.post_eps = (float) num("attention.post_norm_epsilon");
    g.q_scale = (float) num("attention.q_scale");
    g.rope_base = (float) num("rope.freq_base");
    g.out_mult = (float) num("output_multiplier");
    g.softcap = (float) num("final_logit_softcapping");
    g.image_token = (int) num("image_token_id");
    g.context_length = (int64_t) num("context_length");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd % 256 || g.n_ff % 256 || g.window <= 0 ||
        g.softcap <= 0.f || g.rms_eps <= 0.f || g.post_eps <= 0.f || g.q_scale <= 0.f || g.out_mult <= 0.f) {
        err = path + ": meta.gguf_kv's museglimmer geometry is incomplete";
        return false;
    }
    if (g.native && (g.n_layers != 52 || g.n_embd != 6656 || g.n_ff != 19968 || g.n_vocab != 202048 ||
                     g.n_head != 32 || g.n_kv != 2 || g.window != 2048)) {
        err = path + ": expected Glimmer 1.5 30B GGUF geometry";
        return false;
    }
    if (g.hd != kHeadDim || g.n_kv < 1 || g.n_head % g.n_kv || g.n_head > kMaxHeads || g.n_head / g.n_kv > kMaxGroup ||
        (g.n_head / g.n_kv & (g.n_head / g.n_kv - 1)) || (g.n_head * g.hd) % 256) {
        err = path + ": a Muse Glimmer attention layout this engine does not run (heads of 128, at most " +
              std::to_string(kMaxHeads) + " query heads, a power of two up to " + std::to_string(kMaxGroup) + " per key head)";
        return false;
    }
    if (kv->get("museglimmer.dflash.block_count")) {   // the drafter (tools/convert/checkpoint_museglimmer_drafter.py)
        DraftGeometry& d = g.draft;
        d.layers = (int) num("dflash.block_count");
        d.block = (int) num("dflash.block_size");
        d.mask_id = (int) num("dflash.mask_token_id");
        d.targets = ints(k("dflash.target_layers"));
        d.conv_kernel = (int) num("dflash.conv_kernel");
        d.conv_group = (int) num("dflash.conv_group");
        d.rank = (int) num("dflash.selector_rank");
        d.top_k = (int) num("dflash.selector_top_k");
        d.window = (int) num("dflash.sliding_window");
        d.n_head = (int) num("dflash.attention.head_count");
        d.n_kv = (int) num("dflash.attention.head_count_kv");
        d.hd = (int) num("dflash.attention.key_length");
        d.n_ff = (int) num("dflash.feed_forward_length");
        d.rope_base = (float) num("dflash.rope.freq_base");
        d.eps = (float) num("dflash.attention.layer_norm_rms_epsilon");
        if (!missing.empty()) {
            err = path + ": meta.gguf_kv lacks " + missing;
            return false;
        }
        bool targets_ok = (int) d.targets.size() == kTaps;
        for (int j = 0; targets_ok && j < kTaps; ++j) targets_ok = d.targets[(size_t) j] == kTapLayers[j];
        if (d.layers < 1 || d.block < 2 || d.block > kRows || d.mask_id < 0 || d.mask_id >= g.n_vocab || !targets_ok ||
            d.conv_kernel != 2 || d.conv_group < 1 || g.n_embd % d.conv_group || d.hd != 128 || d.n_kv < 1 || d.n_head % d.n_kv ||
            d.rank % 32 || d.rank < 32 || d.top_k < 1 || d.top_k > 64 || d.window < 1 || d.rope_base <= 0.f || d.eps <= 0.f) {
            err = path + ": a Muse Glimmer drafter this engine does not run (target layers 1, 13, 25, 37, 49, heads of 128, two-tap "
                  "convolutions, blocks of at most " + std::to_string(kRows) + " rows)";
            return false;
        }
        if (g.native && (d.layers != 5 || d.n_head != 32 || d.n_kv != 8 || d.n_ff != g.n_ff || d.rank != 256 ||
                         d.conv_group != 16 || d.window != 2048 || (g.exl3 && d.top_k != 16))) {
            err = path + ": expected Glimmer 1.5 DFlash GGUF geometry";
            return false;
        }
    }
    bool has_stq_w16 = false, has_stq_w18 = false;
    size_t n_draft = 0, n_atx = 0;
    const bool split_draft = p.file.find("dflash") != nullptr;
    std::vector<std::tuple<uint32_t, uint64_t, uint64_t>> spans;
    if (g.native) spans.reserve(tj->members.size());
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        const auto* ty = t.get("type_id");
        const auto* sh = t.get("shape");
        const auto* bytes = t.get("bytes");
        if (!natural(ty) || ty->u64() > (uint64_t) std::numeric_limits<int>::max() || !natural(bytes) || !bytes->u64() ||
            !sh || !sh->is_array() || sh->count < 1 || sh->count > 4 || !natural(t.get("offset")) ||
            (t.get("section") && !t.get("section")->is_string())) {
            err = path + ": invalid tensor descriptor for " + name;
            return false;
        }
        r.type = (int) ty->u64();
        if ((exl3_type(r.type) && !g.exl3) || (g.exl3 && !exl3_type(r.type) && r.type != 30 && r.type != 0)) {
            err = path + ": incompatible Dense EXL3 type for " + name;
            return false;
        }
        r.bytes = bytes->u64();
        for (const Json& dd : sh->items) {
            if (!natural(&dd) || !dd.u64()) {
                err = path + ": invalid dimension for " + name;
                return false;
            }
            r.shape.push_back(dd.u64());
        }
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        r.section = section;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        const Json* off = t.get("offset");
        if (!off || off->u64() > sec->bytes || r.bytes > sec->bytes - off->u64()) {
            err = path + ": tensor " + name + " extends past section " + section;
            return false;
        }
        const bool draft = name.starts_with("dflash.");
        if (draft) ++n_draft;
        if (g.native) {
            if (section != (draft && split_draft ? "dflash" : "gguf") || off->u64() % core::kTensorAlign) {
                err = path + ": invalid native tensor placement for " + name;
                return false;
            }
            const uint64_t start = sec->offset + off->u64();
            spans.emplace_back(sec->part, start, start + r.bytes);
        }
        if (atx::supported(r.type) || atx::is_s4g64(r.type)) {
            const bool conv = atx::is_s4g64(r.type);
            if (!g.native || (conv && !draft) || (draft && (!split_draft || !g.draft.layers)) ||
                r.shape.size() != 2 || r.shape[0] > (uint64_t) g.n_ff || r.shape[1] > (uint64_t) g.n_vocab ||
                r.shape[1] % 16 || r.bytes != (conv ? atx::s4g64_bytes((int64_t) r.shape[1], (int64_t) r.shape[0]) :
                                               r.shape[1] * atx::row_bytes(r.type, (int) r.shape[0]))) {
                err = path + ": invalid ATX slab or section extent for " + name;
                return false;
            }
            if (draft) g.draft.atx = true;
            else ++n_atx;
        }
        int n = 0;
        if (stq_pair_type(r.type, n)) {
            if (section != "stq") {
                err = path + ": STQ_PAIR1 tensor " + name + " must live in section stq, got " + section;
                return false;
            }
            if (r.shape.size() != 2) {
                err = path + ": STQ_PAIR1 tensor " + name + " needs a 2-D shape [K, rows]";
                return false;
            }
            const int64_t K = (int64_t) r.shape[0], rows = (int64_t) r.shape[1];
            if (K <= 0 || rows <= 0 || K % 128 != 0 || rows % 128 != 0) {
                err = path + ": STQ_PAIR1 tensor " + name + " geometry " + std::to_string(rows) + "x" + std::to_string(K) +
                      " is not divisible by 128";
                return false;
            }
            const uint64_t want = stq_pair_blob_bytes(rows, K, n);
            if (r.bytes != want) {
                err = path + ": STQ_PAIR1 tensor " + name + " has " + std::to_string(r.bytes) + " bytes, expected " +
                      std::to_string(want) + " for rate n=" + std::to_string(n);
                return false;
            }
            if (const Json* rn = t.get("rate_n"); rn && rn->is_number() && (int) rn->num() != n) {
                err = path + ": STQ_PAIR1 tensor " + name + " rate_n " + std::to_string((int) rn->num()) +
                      " does not match type_id rate " + std::to_string(n);
                return false;
            }
            if (off->u64() % 256 != 0) {
                err = path + ": STQ_PAIR1 tensor " + name + " offset is not 256-byte aligned";
                return false;
            } else if (off->u64() > sec->bytes || r.bytes > sec->bytes - off->u64()) {
                err = path + ": STQ_PAIR1 tensor " + name + " extends past section stq";
                return false;
            }
            r.rate_n = n;
            p.has_stq = true;
            if (name.starts_with("dflash."))
                p.has_stq_drafter = true;
            else
                p.has_stq_trunk = true;
            if (r.type >= 217)
                has_stq_w18 = true;
            else
                has_stq_w16 = true;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    p.drafter_blas = !g.exl3;
    if (p.has_stq_drafter && p.geo.draft.layers > 0) {
        bool all_ctx_stq = true;
        int n_tmp = 0;
        for (int j = 0; all_ctx_stq && j < kTaps; ++j) {
            const TensorRef* t = p.find("dflash.fc." + std::to_string(j) + ".weight");
            all_ctx_stq = t && stq_pair_type(t->type, n_tmp);
        }
        for (int l = 0; all_ctx_stq && l < p.geo.draft.layers; ++l) {
            const std::string b = "dflash.blk." + std::to_string(l) + ".";
            const TensorRef* tk = p.find(b + "attn_k.weight");
            const TensorRef* tv = p.find(b + "attn_v.weight");
            all_ctx_stq = tk && stq_pair_type(tk->type, n_tmp) && tv && stq_pair_type(tv->type, n_tmp);
        }
        p.drafter_blas = !all_ctx_stq;
    }
    if (g.native) {
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i) {
            if (std::get<0>(spans[i - 1]) == std::get<0>(spans[i]) && std::get<2>(spans[i - 1]) > std::get<1>(spans[i])) {
                err = path + ": overlapping Muse tensor payloads";
                return false;
            }
        }
        if ((n_draft > 0) != (g.draft.layers > 0) || (split_draft && !n_draft)) {
            err = path + ": DFlash section and metadata disagree";
            return false;
        }
        if ((p.file.find("parts") || meta.get("sections_from")) && !companion(p, err)) return false;
        if (split_draft && !p.file.verify_section("meta", err)) return false;
    }
    if (g.channel_norm) {
        for (int l = 0; l < g.n_layers; ++l) {
            for (const char* gain : {"attn_q_norm.weight", "attn_k_norm.weight"}) {
                const auto key = "blk." + std::to_string(l) + "." + gain;
                const auto* t = p.find(key);
                if (!t || t->type != 0 || t->shape.size() != 1 || t->shape[0] != (uint64_t) g.hd ||
                    t->bytes != sizeof(float) * g.hd || t->section != "gguf") {
                    err = "missing or invalid per-channel attention gain: " + key;
                    return false;
                }
            }
        }
    }
    if (!text_table(p, err)) {
        err = path + ": " + err;
        return false;
    }
    if (n_atx) {
        const uint64_t e = g.n_embd, q = g.n_head * g.hd, kv_rows = g.n_kv * g.hd, f = g.n_ff;
        size_t found = 0;
        const auto projection = [&](const std::string& name, uint64_t cols, uint64_t rows) {
            const auto* t = p.find(name);
            if (!t || t->shape.size() != 2 || t->shape[0] != cols || t->shape[1] != rows) {
                err = path + ": missing or malformed target projection " + name;
                return false;
            }
            if (atx::supported(t->type)) ++found;
            return true;
        };
        if (!projection("output.weight", e, g.n_vocab)) return false;
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            for (const auto& [key, cols, rows] : {std::tuple{"attn_q", e, q}, {"attn_gate", e, q}, {"attn_k", e, kv_rows}, {"attn_v", e, kv_rows},
                                                  {"attn_output", q, e}, {"ffn_gate", e, f}, {"ffn_up", e, f}, {"ffn_down", f, e}})
                if (!projection(b + key + ".weight", cols, rows)) return false;
        }
        if (found != n_atx) {
            err = path + ": ATX tensor in a non-projection role";
            return false;
        }
        g.atx = true;
        g.atx_only = found == 1 + 8 * (size_t) g.n_layers;
    }
    if (g.draft.atx && !atx_drafter(p, *kv, n_draft, err)) return false;
    if (p.has_stq) {
        const Json* sm = meta.get("stq");
        if (!sm || !sm->is_object()) {
            err = path + ": STQ pack has no meta.stq";
            return false;
        }
        auto eq = [&](const char* k, const char* want) {
            const Json* j = sm->get(k);
            return j && j->is_string() && j->s == want;
        };
        if (!eq("format", "stq dense pair1 v1") || !eq("codebook_digest", "c089b4eb") ||
            !eq("tile_order", "pair_major")) {
            err = path + ": meta.stq does not name dense pair1 / pair_major / c089b4eb";
            return false;
        }
        // The codebook name stamps the pack's window mix, and must name exactly the windows its STQ tensors hold:
        // W16 only, W18 only, or both (a W18 tensor's type id says which).
        const Json* cb = sm->get("codebook");
        if (!cb || !cb->is_string() || (cb->s != "pair1-w16-v1" && cb->s != "pair1-w18-v1" &&
                                        cb->s != "pair1-w16+w18-v1")) {
            err = path + ": meta.stq codebook is not pair1-w16-v1 / pair1-w18-v1 / pair1-w16+w18-v1";
            return false;
        }
        const char* want_cb =
            has_stq_w16 && has_stq_w18 ? "pair1-w16+w18-v1" : has_stq_w16 ? "pair1-w16-v1" : "pair1-w18-v1";
        if (cb->s != want_cb) {
            err = path + ": meta.stq codebook " + cb->s + " does not match the pack's STQ tensor windows, expected " +
                  want_cb;
            return false;
        }
        if (const Json* h = sm->get("hadamard"); !h || !h->is_number() || (int) h->num() != 128) {
            err = path + ": meta.stq.hadamard must be 128";
            return false;
        }
        if (!p.file.find("stq.layout")) {
            err = path + ": STQ pack has no stq.layout section";
            return false;
        }
        std::vector<uint8_t> layout;
        if (!p.file.read("stq.layout", layout, err)) return false;
        const std::string text((const char*) layout.data(), layout.size());
        std::string l_codebook, l_tile_order, l_digest, l_hadamard;
        bool l_codebook_seen = false;
        if (!stq_layout_header(text, l_codebook, l_codebook_seen, l_tile_order, l_digest, l_hadamard, err)) {
            err = path + ": " + err;
            return false;
        }
        if (!l_codebook_seen) {
            err = path + ": stq.layout header has no codebook=";
            return false;
        }
        if (l_codebook != cb->s) {
            err = path + ": stq.layout codebook " + l_codebook + " does not match meta.stq codebook " + cb->s;
            return false;
        }
        if (l_tile_order != "pair_major") {
            err = path + ": stq.layout header tile_order is not pair_major";
            return false;
        }
        if (l_digest != "c089b4eb") {
            err = path + ": stq.layout header digest is not c089b4eb";
            return false;
        }
        if (!l_hadamard.empty() && l_hadamard != "128") {
            err = path + ": stq.layout header hadamard is not 128";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::museglimmer
