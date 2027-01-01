#include "basalt/models/builtin.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/build_archs.hpp"
#include "basalt/core/phase_budget.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/program/options.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/museglimmer/atx.hpp"

#ifdef BASALT_MODEL_QWEN4EXP
#include "basalt/models/qwen4exp/options.hpp"
#endif
#if defined(BASALT_MODEL_QWEN35) || defined(BASALT_MODEL_QWEN35MOE)
#include "qwen35/meta.hpp"
#endif
#ifdef BASALT_MODEL_HY4FLASH
#include "hy4flash/pack.hpp"
#endif
#ifdef BASALT_MODEL_ERNIE55
#include "ernie55/pack.hpp"
#endif
#ifdef BASALT_MODEL_INKLING2
#include "inkling2/pack.hpp"
#endif
#ifdef BASALT_MODEL_GEMMA4
#include "gemma4/pack.hpp"
#endif
#ifdef BASALT_MODEL_GLM5NEXT
#include "glm5next/pack.hpp"
#include "glm5next/kernels/kda_front.hpp"
#include "glm5next/kernels/expert_sum.hpp"
#endif
#ifdef BASALT_MODEL_DEEPSEEK41
#include "deepseek41/pack.hpp"
#endif
#ifdef BASALT_MODEL_MUSEGLIMMER
#include "museglimmer/pack.hpp"
#include "museglimmer/prompt.hpp"
#endif

#include <algorithm>
#include <memory>
#include <set>
#include <sstream>
#include <string_view>

namespace basalt::models {
#define BASALT_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL

void register_builtin_models() {
    register_model_table();
#define BASALT_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL
}

namespace {
using program::json_quote;
using core::Json;

bool compiled(std::string_view id) {
#define BASALT_BUILT_MODEL(arch) if (id == #arch) return true;
#include "builtin_models.inc"
#undef BASALT_BUILT_MODEL
    return false;
}

// Source-level properties, including in a selective build. Quant names here denote components, not arbitrary
// combinations. The runtime kernels decide the actual per-layer pairs at the artifact's own widths below.
struct Policy {
    const char* arch;
    const char* kv;
    const char* dense;
    bool vision;
    bool grouped;
};
constexpr Policy policies[] = {
    {"qwen4exp", "fp16 int8 q4_0 nvfp4 k8v4 k8v5", "F16 BF16 F32 Q8_0 Q5_K Q6_K I8_F32", true, true},
    {"qwen35", "fp16 int8 nvfp4 k8v5 rotated rotated-lsa hybrid-kvarn4 hybrid-kvarn7v6", "Q8_0 NVFP4_PLANES F8_E4M3", true, false},
    {"qwen35moe", "fp16 int8 nvfp4 k8v5", "Q8_0 NVFP4_PLANES F8_E4M3", true, false},
    {"deepseek41", "fp8 fp16", "Q5_K Q6_K Q8_0 BF16 F32", true, true},
    {"hy4flash", "fp16 fp8 f32", "BF16 Q8_0 F32 Q4_K Q5_K Q6_K", true, true},
    {"inkling2", "fp16 fp8 int8 nvfp4", "Q8_0 BF16 F32", true, true},
    {"ernie55", "fp8 fp16", "Q8_0 BF16 F32", false, false},
    {"gemma4", "fp16 fp8", "F8_E4M3 NVFP4_PLANES", true, false},
    {"glm5next", "", "F32", false, true},
    {"museglimmer", "fp16 fp8 int8 nvfp4 rotated rotated-lsa fp16-lsa hybrid-kvarn4 hybrid-kvarn4-lsa hybrid-kvarn3-qjl hybrid-kvarn7v6", "NVFP4_PLANES F8_E4M3 MXFP8 BF16 F32 STQ_PAIR1 Q8_0", true, false},
};

const Policy* policy(std::string_view id) {
    for (const auto& p : policies) if (id == p.arch) return &p;
    return nullptr;
}

std::string array(const std::string& words) {
    std::istringstream in(words);
    std::string s = "[";
    for (std::string word; in >> word;) {
        if (s.size() > 1) s += ',';
        s += json_quote(word);
    }
    return s + ']';
}

std::string expert_formats(const Policy& p) {
    const std::string_view arch = p.arch;
    if (arch == "gemma4") return "NVFP4 MXFP8";
    if (arch == "ernie55") return "MXFP4";
    if (arch == "qwen35moe") return "NVFP4";
    if (!p.grouped) return {};
    std::string formats;
    // Representative whole-block widths: include asymmetric formats too. This is the union of gate and down types.
    for (int i = 0; i <= 207; ++i) {
        if (kernels::native_expert_supported(i, 8, 2048, 2048) || kernels::native_expert_supported(8, i, 2048, 2048) ||
            (arch == "qwen4exp" && (kernels::exl3_expert_supported(i, i, 2048, 2048) ||
                                    kernels::fitq_expert_supported(i, i, 2048, 2048))))
            formats += std::string(" ") + ggml_type_name((uint32_t) i);
    }
    return formats;
}

const char* yes(bool b) { return b ? "true" : "false"; }

std::string model_json(const program::ModelShape& shape, const program::ModelShape* shapes, size_t count) {
    const std::string id = shape.arch;
    const auto* adapter = model::find_adapter(id);
    const auto* p = policy(id);
    auto m = adapter ? adapter->gpu_modes() : program::GpuModes{};
    std::string modes = adapter ? "one" : "";
    if (m.peer) modes += " peer";
    if (m.split) modes += " split";
    if (m.tensor) modes += " tensor";
    std::string dense = p ? p->dense : "";
    if (id == "glm5next" || id == "qwen4exp") {
        dense = id == "qwen4exp" ? "F16 BF16 F32 I8_F32" : "F32";
        for (int t = 1; t <= 46; ++t)
            if (kernels::native_mmvq_supported(t)) dense += std::string(" ") + ggml_type_name((uint32_t) t);
    }
    if (id == "museglimmer") {
        for (int t = museglimmer::atx::ait2; t <= museglimmer::atx::aif35; ++t)
            if (const auto* name = museglimmer::atx::name(t)) dense += std::string(" ") + name;
    }
    const std::string experts = p ? expert_formats(*p) : "";
    std::string rows;
    for (size_t i = 0; i < count; ++i) {
        const auto& s = shapes[i];
        if (id != s.arch) continue;
        if (!rows.empty()) rows += ',';
        rows += "{\"model\":" + json_quote(s.model) + ",\"prefix\":" + json_quote(s.prefix) +
                ",\"layers\":" + std::to_string(s.layers) + ",\"width\":" + std::to_string(s.width) +
                ",\"experts\":" + std::to_string(s.experts) + "}";
    }
    return "{\"arch\":" + json_quote(id) + ",\"aliases\":" + array(shape.alt_arch ? shape.alt_arch : "") +
           ",\"compiled\":" + yes(compiled(id)) + ",\"registered\":" + yes(adapter != nullptr) +
           ",\"implemented\":" + yes(p != nullptr) + ",\"evidence\":\"source\",\"shapes\":[" + rows +
           "],\"gpu_modes\":" + array(modes) + ",\"max_cards\":{\"peer\":" + std::to_string(m.peer) +
           ",\"split\":" + std::to_string(m.split) + ",\"tensor\":" + std::to_string(m.tensor) +
           "},\"quants\":" + array(experts.empty() ? dense : experts) + ",\"dense_quants\":" + array(dense) +
           ",\"expert_quants\":" + array(experts) + ",\"kv\":" + array(p ? p->kv : "") +
           ",\"vision\":" + yes(p && p->vision) + ",\"max_slots\":" + std::to_string(adapter ? adapter->max_slots() : 0) +
           ",\"chat_format\":" + json_quote(adapter ? adapter->tokenizer_spec().chat_format : "") + "}";
}

}  // namespace

std::string capabilities_json(const PackCheck* pack) {
    size_t count = 0;
    const auto* shapes = program::model_shapes(count);
    std::string s = "{\"schema\":1,\"format\":\"basalt\",\"version\":" + json_quote(BASALT_VERSION) +
                    ",\"build_archs\":" + json_quote(build_archs()) + ",\"models\":[";
    for (size_t i = 0; i < count; ++i) {
        const auto first = std::find_if(shapes, shapes + i, [&](const auto& other) {
            return std::string_view(other.arch) == shapes[i].arch;
        });
        if (first != shapes + i) continue;
        if (i) s += ',';
        s += model_json(shapes[i], shapes, count);
    }
    s += "],\"code\":" + json_quote(pack ? pack->code : "") + ",\"error\":" + json_quote(pack ? pack->error : "");
    s += std::string(",\"ok\":") + yes(!pack || pack->code.empty());
    if (pack) {
        s += ",\"pack\":{\"arch\":" + json_quote(pack->arch) + ",\"model\":" + json_quote(pack->identity.model) +
             ",\"quant\":" + json_quote(pack->identity.quant) + ",\"prefix\":" + json_quote(pack->prefix) +
             ",\"layers\":" + std::to_string(pack->layers) + ",\"width\":" + std::to_string(pack->width) +
             ",\"experts\":" + std::to_string(pack->experts) + ",\"single_gpu\":" + yes(pack->single_gpu) +
             ",\"mtp\":" + yes(pack->mtp) + ",\"dflash2\":" + yes(pack->dflash2) +
             ",\"vision\":" + yes(pack->vision) + ",\"drafter\":" + json_quote(pack->drafter) +
             (pack->atx ? ",\"atx_activations\":[\"fp16\",\"int8\"]" : "") +
             (pack->idle_stage_cells ? ",\"dense_prefill\":[\"fp16\",\"int8\"],\"inline_int8_kv\":true,\"idle_stage_cells\":" +
                                       std::to_string(pack->idle_stage_cells) : "") + "}";
    }
    return s + '}';
}

namespace {

bool refuse(PackCheck& p, const std::string& message, const char* code = "incompatible_layout") {
    p.code = code;
    p.error = message;
    return false;
}

// Validate the complete layout, not just the type winning the benchmark label. All offsets are relative to
// the experts section. The stored size is for one expert, not one layer. v7 has a separate up type; v8 adds
// per-expert `e layer expert gu_type d_type up_type blob_bytes` lines with running-sum offsets.
bool experts(PackCheck& p, const std::string& text, uint64_t size, int64_t first, int64_t end, int64_t hidden, int64_t ff) {
    if (first < 0 || end <= first || end > p.layers + 1 || hidden <= 0 || ff <= 0 || p.experts <= 0)
        return refuse(p, "invalid routed expert dimensions");
    auto check_one_format = [&](int64_t layer, int gate, int up, int down, uint64_t& expected) -> bool {
        if (gate < 0 || gate > 255 || up < 0 || up > 255 || down < 0 || down > 255)
            return refuse(p, "invalid expert type at layer " + std::to_string(layer), "unsupported_quant");
        const bool q4 = p.arch == "qwen4exp";
        const bool exl = q4 && kernels::exl3_expert_supported(gate, down, hidden, ff);
        const bool fit = q4 && kernels::fitq_expert_supported(gate, down, hidden, ff);
        const bool valid = (up == gate || (q4 && !exl && !fit)) &&
            (p.arch != "ernie55" || (gate == 39 && down == 39)) &&
            (p.arch != "qwen35moe" || (gate == 40 && down == 40)) &&
            (p.arch != "gemma4" || (gate == down && (gate == 40 || gate == 46))) &&
            (exl || fit || (p.arch == "gemma4" && gate == 46 && hidden % 128 == 0 && ff % 64 == 0) ||
             kernels::native_expert_supported(gate, down, hidden, ff, up));
        if (!valid) return refuse(p, "no expert kernels for layer " + std::to_string(layer) + " gate/up/down " +
            std::to_string(gate) + "/" + std::to_string(up) + "/" + std::to_string(down), "unsupported_quant");
        if (q4 && (exl || gate == 46 || up == 46 || down == 46)) p.single_gpu = true;
#if defined(BASALT_MODEL_QWEN4EXP) || defined(BASALT_MODEL_DEEPSEEK41) || defined(BASALT_MODEL_GLM5NEXT) || \
    defined(BASALT_MODEL_INKLING2) || defined(BASALT_MODEL_ERNIE55) || defined(BASALT_MODEL_HY4FLASH) || defined(BASALT_MODEL_GEMMA4)
        if (p.arch != "qwen35moe") {
            kernels::cpu::NativeFmt cpu;
            std::string err;
            if (!kernels::cpu::native_fmt(gate, down, hidden, ff, cpu, err, 0, up)) return refuse(p, err, "unsupported_quant");
        }
#endif
        expected = p.arch == "qwen35moe" ? kernels::moe::blob_bytes((int) hidden, (int) ff)
            : kernels::native_expert_layout(gate, down, hidden, ff, 0, up).bytes;
        return true;
    };
    struct LayerRec {
        bool seen = false;
        int gate = 0, up = 0, down = 0;
        uint64_t offset = 0, max_blob = 0;
        uint64_t expected_uniform = 0;
        std::vector<uint8_t> e_seen;
        std::vector<uint64_t> e_bytes;
        uint64_t e_max = 0;
        uint64_t e_total = 0;
        bool has_e = false;
    };
    const size_t n_span = (size_t) (end - first);
    std::vector<LayerRec> layers(n_span);
    std::istringstream in(text);
    int version = 0;
    int64_t seen_layers = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        if (line.front() == '#') {
            if (line.starts_with("# experts v")) {
                std::istringstream h(line.substr(11));
                if (!(h >> version) || version < 1 || version > 8 || seen_layers != 0)
                    return refuse(p, "unknown experts.layout version; update the engine or convert the pack again");
                const auto pos = line.find("(n_expert ");
                if (pos != std::string::npos) {
                    int64_t count;
                    std::istringstream count_text(line.substr(pos + 10));
                    if (!(count_text >> count) || count != p.experts) return refuse(p, "experts.layout disagrees with expert_count");
                }
            }
            continue;
        }
        std::istringstream row(line);
        if (line.size() > 1 && line[0] == 'e' && (line[1] == ' ' || line[1] == '\t')) {
            if (version < 8)
                return refuse(p, "experts.layout: per-expert line requires '# experts v8'");
            char tag = 0;
            int64_t layer = -1, expert = -1;
            int gate = -1, down = -1, up = -1;
            uint64_t bytes = 0;
            if (!(row >> tag >> layer >> expert >> gate >> down >> up >> bytes) || !(row >> std::ws).eof() ||
                tag != 'e' || layer < first || layer >= end || expert < 0 || expert >= p.experts)
                return refuse(p, "experts.layout: malformed per-expert line");
            LayerRec& lr = layers[(size_t) (layer - first)];
            if (!lr.seen) return refuse(p, "experts.layout: per-expert line before its layer line");
            if (!lr.has_e) {
                lr.has_e = true;
                lr.e_seen.assign((size_t) p.experts, 0);
                lr.e_bytes.assign((size_t) p.experts, 0);
            }
            if (lr.e_seen[(size_t) expert])
                return refuse(p, "experts.layout: duplicate expert " + std::to_string(expert) + " in layer " + std::to_string(layer));
            uint64_t expected = 0;
            if (!check_one_format(layer, gate, up, down, expected)) return false;
            if (bytes == 0 || bytes != expected || bytes > lr.max_blob)
                return refuse(p, "experts.layout: wrong expert size at layer " + std::to_string(layer) + " expert " + std::to_string(expert));
            if (bytes > UINT64_MAX - lr.e_total) return refuse(p, "experts.layout: layer size overflow");
            lr.e_seen[(size_t) expert] = 1;
            lr.e_bytes[(size_t) expert] = bytes;
            lr.e_total += bytes;
            if (bytes > lr.e_max) lr.e_max = bytes;
            continue;
        }
        int64_t layer = -1;
        int gate = -1, down = -1, up = -1;
        uint64_t offset = 0, bytes = 0;
        if (!(row >> layer >> gate >> down >> offset >> bytes) || (version >= 7 && !(row >> up)) ||
            !(row >> std::ws).eof() || layer < first || layer >= end)
            return refuse(p, "experts.layout: malformed layer line");
        if (version < 7) up = gate;
        LayerRec& lr = layers[(size_t) (layer - first)];
        if (lr.seen) return refuse(p, "experts.layout: duplicate layer " + std::to_string(layer));
        uint64_t expected = 0;
        if (!check_one_format(layer, gate, up, down, expected)) return false;
        lr.seen = true;
        lr.gate = gate;
        lr.up = up;
        lr.down = down;
        lr.offset = offset;
        lr.max_blob = bytes;
        lr.expected_uniform = expected;
        ++seen_layers;
    }
    if (seen_layers != (int64_t) n_span) return refuse(p, "experts.layout does not cover the expected layers and bytes");
    uint64_t at = 0;
    for (size_t i = 0; i < n_span; ++i) {
        const int64_t layer = first + (int64_t) i;
        const LayerRec& lr = layers[i];
        if (!lr.seen || lr.offset != at)
            return refuse(p, "experts.layout: expected contiguous layer " + std::to_string(layer));
        uint64_t layer_bytes = 0;
        if (lr.has_e) {
            for (int64_t e = 0; e < p.experts; ++e)
                if (!lr.e_seen[(size_t) e])
                    return refuse(p, "experts.layout: missing expert " + std::to_string(e) + " in layer " + std::to_string(layer));
            if (lr.e_max != lr.max_blob)
                return refuse(p, "experts.layout: layer max_blob mismatch at layer " + std::to_string(layer));
            layer_bytes = lr.e_total;
            if (p.arch == "qwen4exp") p.single_gpu = true;
        } else {
            if (lr.max_blob == 0 || lr.max_blob != lr.expected_uniform ||
                lr.max_blob > (size - at) / (uint64_t) p.experts)
                return refuse(p, "experts.layout: wrong expert size or truncated layer " + std::to_string(layer));
            layer_bytes = lr.max_blob * (uint64_t) p.experts;
        }
        if (layer_bytes > size - at)
            return refuse(p, "experts.layout: truncated layer " + std::to_string(layer));
        at += layer_bytes;
    }
    if (at != size) return refuse(p, "experts.layout does not cover the expected layers and bytes");
    return true;
}

bool tensors(PackCheck& p, const GgufFile& g, const Json& table) {
    const auto* emb = g.find("token_embd.weight");
    if (!emb || emb->shape.size() != 2 || emb->shape[0] != (uint64_t) p.width)
        return refuse(p, "missing or incompatible token_embd.weight");
    const auto* vocab = g.get("tokenizer.ggml.tokens");
    if (vocab && (vocab->count == 0 || vocab->count > emb->shape[1])) return refuse(p, "tokenizer and token embedding disagree");
    const bool q35 = p.arch == "qwen35" || p.arch == "qwen35moe";
    const bool gemma = p.arch == "gemma4";
    const bool muse = p.arch == "museglimmer";
    const auto* kv_m = g.get("museglimmer.native_gguf");
    const bool muse_native = muse && kv_m && kv_m->u != 0;
    if ((p.arch == "qwen4exp" && !kernels::embed_type_supported((int) emb->type)) ||
        ((q35 || gemma || p.arch == "inkling2" || p.arch == "ernie55") && emb->type != 30) ||
        (muse && emb->type != 30 && emb->type != 45 && emb->type != 46 && !(muse_native && kernels::embed_type_supported((int) emb->type))) ||
        (p.arch == "hy4flash" && emb->type != 30 && emb->type != 8) ||
        (p.arch == "deepseek41" && emb->type != 8 && emb->type != 13 && emb->type != 14))
        return refuse(p, "unsupported token_embd.weight type", "unsupported_quant");
    const auto* head = g.find("output.weight");
    if (!head && p.arch != "qwen4exp") return refuse(p, "missing output.weight");
    if (head && (head->shape.size() != 2 || head->shape[0] != (uint64_t) p.width || head->shape[1] != emb->shape[1]))
        return refuse(p, "output.weight and token_embd.weight disagree");
    if (head && ((p.arch == "qwen4exp" && !kernels::native_mmvq_supported((int) head->type)) ||
                 ((p.arch == "inkling2" || p.arch == "hy4flash") && head->type != 30) || (gemma && head->type != 44) ||
                 (muse && head->type != 30 && head->type != 45 && head->type != 46 &&
                  !(muse_native && (kernels::native_mmvq_supported((int) head->type) || museglimmer::atx::supported((int) head->type))))))
        return refuse(p, "unsupported output.weight type", "unsupported_quant");
    std::vector<std::tuple<uint32_t, uint64_t, uint64_t>> ranges, stq_ranges;
    ranges.reserve(g.tensors().size());
    for (const auto& t : g.tensors()) {
        const Json& item = *table.get(t.name);
        const Json* nb = item.get("bytes");
        const Json* label = item.get("type");
        const bool raw = (p.arch == "hy4flash" || p.arch == "deepseek41") && t.type == 43 && t.name == "per_layer_token_embd.weight";
        const bool muse_stq = muse && t.type >= 192 && t.type <= 212;
        const bool muse_s4 = muse_native && museglimmer::atx::is_s4g64((int) t.type);
        const char* atx = muse_native ? museglimmer::atx::name((int) t.type) : nullptr;
        const std::string_view type = raw ? "F8_E4M3_RAW" : muse_stq ? "STQ_PAIR1" : muse_s4 ? museglimmer::atx::s4g64_name()
                                          : atx ? atx : ggml_type_name(t.type);
        if (type == "?" || (label && (!label->is_string() || label->s != type)))
            return refuse(p, "unknown or conflicting tensor type for " + t.name, "unsupported_quant");
        uint64_t bytes = tensor_payload_bytes(t);
        if (atx) {
            const bool draft_atx = (int) t.type == museglimmer::atx::ait2 &&
                                   (t.name.starts_with("dflash.fc.") || t.name.starts_with("dflash.blk."));
            if ((&t != head && !t.name.starts_with("blk.") && !draft_atx) || t.shape.size() != 2 || t.shape[0] > (1u << 20) ||
                t.shape[1] > (1u << 20) || t.shape[1] % 16)
                return refuse(p, "invalid ATX projection for " + t.name);
            bytes = t.shape[1] * museglimmer::atx::row_bytes((int) t.type, (int) t.shape[0]);
        } else if (muse_s4) {
            const bool conv_role = t.name.starts_with("dflash.blk.") &&
                                   (t.name.ends_with(".attn_conv.weight") || t.name.ends_with(".ffn_conv.weight"));
            if (!conv_role || t.shape.size() != 2 || t.shape[0] > (1u << 20) || t.shape[1] > (1u << 20))
                return refuse(p, "invalid S4G64 projection for " + t.name);
            bytes = museglimmer::atx::s4g64_bytes((int64_t) t.shape[1], (int64_t) t.shape[0]);
        } else if (raw && t.shape.size() == 2 && t.shape[0] && t.shape[1] <= UINT64_MAX / t.shape[0]) {
            // The same historical id denotes bare E4M3 codes for one Engram reader and scaled 32-value blocks for the other.
            bytes = t.shape[0] * t.shape[1];
            if (p.arch == "deepseek41") bytes = t.shape[0] % 32 || bytes / 32 > UINT64_MAX / 33 ? 0 : bytes / 32 * 33;
        } else if (muse_stq) {
            const Json* sec = item.get("section");
            if (!sec || !sec->is_string() || sec->s != "stq" || t.shape.size() != 2 || t.shape[0] == 0 ||
                t.shape[1] == 0 || t.shape[0] % 128 != 0 || t.shape[1] % 128 != 0)
                return refuse(p, "invalid STQ_PAIR1 tensor metadata for " + t.name);
            const uint64_t n = 24u + 2u * (t.type - 192u);
            if (const Json* rn = item.get("rate_n"); rn && (!rn->is_number() || rn->u64() != n))
                return refuse(p, "invalid STQ_PAIR1 rate_n for " + t.name);
            if (t.shape[0] > UINT64_MAX / t.shape[1] || (t.shape[0] * t.shape[1]) / 128 > UINT64_MAX / n)
                return refuse(p, "invalid shape or payload byte count for " + t.name);
            const uint64_t trellis = (t.shape[0] * t.shape[1]) / 128 * n;
            const uint64_t scales = 2u * (t.shape[0] + t.shape[1]);
            bytes = scales <= UINT64_MAX - trellis ? trellis + scales : 0;
        }
        if (!nb || !bytes || nb->u64() != bytes) return refuse(p, "invalid shape or payload byte count for " + t.name);
        (muse_stq ? stq_ranges : ranges).emplace_back(t.part, t.offset, t.offset + bytes);
        if ((p.arch == "glm5next" && &t != emb && t.type && !kernels::native_mmvq_supported((int) t.type)) ||
            ((p.arch == "inkling2" || p.arch == "ernie55") && t.type != 0 && t.type != 30 && t.type != 8) ||
            ((p.arch == "deepseek41" || p.arch == "hy4flash") && &t != emb && t.name != "per_layer_token_embd.weight" &&
             t.type != 0 && t.type != 30 && t.type != 1 && !kernels::native_mmvq_supported((int) t.type)))
            return refuse(p, "no dense product kernel for " + t.name, "unsupported_quant");
        if (q35 || gemma) {
            if (t.type != 0 && t.type != 30 && t.type != 44 && t.type != 45 && !(q35 && (t.type == 8 || t.type == 1)))
                return refuse(p, "unsupported dense tensor type for " + t.name, "unsupported_quant");
            if ((t.type == 44 || t.type == 45) && t.name.ends_with(".weight")) {
                if (t.shape.size() != 2) return refuse(p, "expected a projection matrix: " + t.name);
                if (t.type == 45 && !kernels::nvfp4p::fits((int64_t) t.shape[1], (int64_t) t.shape[0]))
                    return refuse(p, "invalid NVFP4 plane geometry: " + t.name);
                const auto* scale = table.get(t.name.substr(0, t.name.size() - 7) + ".scale");
                // Gemma's target and assistant output projections both use one scale per row.
                // The dense stack also accepts an older scalar scale on its F8 output projection.
                const bool row_head = t.type == 44 && (t.name == "output.weight" || (gemma && t.name == "assistant.head.weight"));
                const auto* bytes = scale ? scale->get("bytes") : nullptr;
                if (!bytes || !scale->get("type_id") || scale->get("type_id")->u64() != 0 ||
                    !((row_head && bytes->u64() == 4 * t.shape[1]) || ((!row_head || q35) && bytes->u64() == 4)))
                    return refuse(p, "missing or incompatible projection scale for " + t.name);
            }
        }
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (std::get<0>(ranges[i]) == std::get<0>(ranges[i - 1]) &&
            std::get<1>(ranges[i]) < std::get<2>(ranges[i - 1]))
            return refuse(p, "overlapping tensor payloads");
    return true;
}

// Reuse the actual model-specific, CPU-only pack parsers. These also check dimensions not in the public name
// fingerprint (sliding-window patterns, constrained recurrent layers, indexers, latent widths, drafter geometry).
bool loader_check(PackCheck& p, const GgufFile& g) {
    std::string err;
    const auto& path = g.path();
    (void) path;
    (void) p;
#ifdef BASALT_MODEL_QWEN4EXP
    if (p.arch == "qwen4exp") {
        const auto d = p.adapter->describe(g);
        if (g.find("token_embd.weight")->shape[1] != (uint64_t) d.n_vocab) return refuse(p, "unsupported embedding vocabulary size");
    }
#endif
#if defined(BASALT_MODEL_QWEN35) || defined(BASALT_MODEL_QWEN35MOE)
    if (p.arch == "qwen35" || p.arch == "qwen35moe") {
        const auto geo = qwen35::geometry(g, err);
        if (!err.empty()) return refuse(p, err);
        const bool moe = geo.moe_experts > 0;
        p.single_gpu = moe;
        p.mtp = g.find("mtp.fc.weight") != nullptr;
        p.dflash2 = g.find("dflash.fc.0.weight") != nullptr;
        const auto* head = g.find("output.weight");
        if (head->shape.size() != 2 || head->shape[0] != (uint64_t) geo.n_embd || head->shape[1] != (uint64_t) geo.n_vocab)
            return refuse(p, "incompatible output.weight dimensions");
        for (const auto& t : g.tensors()) {
            if (!t.name.ends_with(".weight") || t.shape.size() != 2) continue;
            const auto base = t.name.substr(0, t.name.size() - 7);
            if (base == "output" || base.ends_with(".ffn_gate") || base.ends_with(".ffn_up") || base.ends_with(".ffn_down") ||
                base.ends_with(".ffn_gate_shexp") || base.ends_with(".ffn_down_shexp") || base.ends_with(".ffn_up_shexp") ||
                base.ends_with(".attn_q") || base.ends_with(".attn_k") || base.ends_with(".attn_v") || base.ends_with(".attn_output") ||
                base.ends_with(".attn_gate") || base.ends_with(".attn_qkv") || base.ends_with(".ssm_out")) {
                err = qwen35::linear_type_error(base, t.type, (int64_t) t.shape[1], (int64_t) t.shape[0]);
                if (!err.empty()) return refuse(p, err, "unsupported_quant");
            }
        }
    }
#endif
#ifdef BASALT_MODEL_GLM5NEXT
    if (p.arch == "glm5next") {
        glm5next::Pack pack;
        if (!glm5next::open_pack(path, pack, err)) return refuse(p, err);
        const auto& x = pack.geo;
        if (x.n_used > glm5next::kMaxExpertsPerToken || x.kv_lora != 512 || x.n_head <= 0 || x.n_head % 8 ||
            x.kda_head_dim <= 0 || x.kda_head_dim > 256 ||
            x.kda_head_dim % 4 || x.idx_dim % 4 || x.v_dim % 4 || x.kpool <= 0 || x.idx_top_k <= 0 ||
            x.idx_top_k / x.kpool > 2048 || x.conv < 2 || x.gate_lower_bound != glm5next::kGateLowerBound)
            return refuse(p, "unsupported sparse MLA or KDA geometry");
    }
#endif
#define CHECK_READER(id) if (p.arch == #id) { id::Pack pack; if (!id::open_pack(path, pack, err)) return refuse(p, err); }
#ifdef BASALT_MODEL_DEEPSEEK41
    CHECK_READER(deepseek41)
#endif
#ifdef BASALT_MODEL_HY4FLASH
    CHECK_READER(hy4flash)
#endif
#ifdef BASALT_MODEL_GEMMA4
    CHECK_READER(gemma4)
#endif
#ifdef BASALT_MODEL_ERNIE55
    CHECK_READER(ernie55)
#endif
#ifdef BASALT_MODEL_INKLING2
    CHECK_READER(inkling2)
#endif
#ifdef BASALT_MODEL_MUSEGLIMMER
    if (p.arch == "museglimmer") {
        museglimmer::Pack pack;
        if (!museglimmer::open_pack(path, pack, err)) return refuse(p, err);
        p.atx = pack.geo.atx;
        if (pack.geo.atx_only) p.idle_stage_cells = museglimmer::PromptPath::idle_stage_cells(pack.geo);
    }
#endif
#undef CHECK_READER
    return true;
}

// Pool rows are stored separately from meta.tensors; native matrices (kind 0) refer back to that table or to
// the modern row-scaled section. The bounded index is sufficient to check that the loader can address them.
bool dense_index(PackCheck& p, const core::ModelFile& file) {
    std::string err;
    const auto r = file.range("dense.index");
    std::string text((size_t) r.bytes, '\0');
    if (!core::read_range_at(r, 0, text.data(), r.bytes, err)) return refuse(p, err, "invalid_artifact");
    std::istringstream in(std::move(text));
    const auto size = file.range("dense").bytes;
    const auto* matrices = file.meta().get("tensors");
    const auto* i8 = file.meta().get("dense_i8");
    const auto* packed = i8 ? i8->get("tensors") : nullptr;
    uint64_t pool = 0, count = 0;
    std::set<std::string> names;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        if (line.starts_with("# align ")) {
            std::istringstream header(line.substr(8));
            std::string a, b;
            int alignment;
            if (!(header >> alignment >> a >> pool >> b >> count) || a != "pool" || b != "tensors" || alignment <= 0 ||
                alignment > 4096 || (alignment & (alignment - 1)) || pool > size || !count)
                return refuse(p, "invalid dense.index header");
            continue;
        }
        if (line[0] == '#') continue;
        std::istringstream row(line);
        std::string name;
        uint64_t source, kind, off, bytes, dst, used, cols, rows;
        if (!(row >> name >> source >> kind >> off >> bytes >> dst >> used >> cols >> rows) || name.size() >= 256 ||
            source || kind > 5 || !cols || cols > INT32_MAX || rows > INT32_MAX || !names.insert(name).second ||
            off > size || bytes > size - off || dst > pool || used > pool - dst)
            return refuse(p, "invalid dense.index row for " + name);
        int64_t value;
        for (int i = 0; i < 10; ++i) if (!(row >> value)) return refuse(p, "short dense.index row for " + name);
        if (kind) {
            const auto n = cols * (rows ? rows : 1);
            if (bytes != n * (kind >= 4 ? 2 : 4) || used != n * (kind == 2 ? 4 : 2))
                return refuse(p, "wrong dense pool size for " + name);
        } else if (!bytes && !used) {
            const auto* compressed = name == "output.weight" ? file.meta().get("head_i8") : packed ? packed->get(name) : nullptr;
            if (compressed) {
                if (file.range(name == "output.weight" ? "head_i8" : "dense_i8").empty() ||
                    !compressed->get("in") || !compressed->get("out") || compressed->get("in")->u64() != cols || compressed->get("out")->u64() != rows)
                    return refuse(p, "incompatible row-scaled projection " + name);
                continue;
            }
            const auto* tensor = matrices->get(name);
            const auto* shape = tensor ? tensor->get("shape") : nullptr;
            if (!shape || shape->count != 2 || shape->items[0].u64() != cols || shape->items[1].u64() != rows)
                return refuse(p, "missing or incompatible projection " + name);
            if (name != "token_embd.weight" && !kernels::native_mmvq_supported((int) tensor->get("type_id")->u64()))
                return refuse(p, "no native projection kernel for " + name, "unsupported_quant");
        }
    }
    if (!pool || count != names.size() || !names.contains("output.weight")) return refuse(p, "incomplete dense.index");
    return true;
}

bool inspect(const std::string& path, PackCheck& p) {
    core::ModelFile file;
    std::string err;
    if (!file.open(path, err)) return refuse(p, err, "invalid_artifact");
    for (const auto& s : file.sections()) {
        if ((s.name == "meta" && s.bytes > (128ull << 20)) ||
            (s.name.ends_with(".layout") && s.bytes > (1ull << 20)) ||
            (s.name.ends_with(".index") && s.bytes > (16ull << 20)))
            return refuse(p, "metadata section exceeds the probe limit", "invalid_artifact");
    }
    if (!file.load_meta(err)) return refuse(p, err, "invalid_artifact");
    const auto* kv = file.meta().get("gguf_kv");
    const auto* arch = kv ? kv->get("general.architecture") : nullptr;
    if (!arch || !arch->is_string() || arch->s.empty()) return refuse(p, "missing general.architecture", "invalid_artifact");
    size_t count = 0;
    const auto* table = program::model_shapes(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& s = table[i];
        if (arch->s != s.arch && (!s.alt_arch || arch->s != s.alt_arch)) continue;
        p.arch = s.arch;
        p.prefix = s.prefix;
        break;
    }
    if (p.arch.empty() || !policy(p.arch)) return refuse(p, "unknown native architecture: " + arch->s, "unsupported_arch");
    std::string layout;
    if (auto r = file.range("experts.layout"); !r.empty()) {
        layout.resize((size_t) r.bytes);
        if (!core::read_range_at(r, 0, layout.data(), r.bytes, err)) return refuse(p, err, "invalid_artifact");
    }
    p.identity = program::identify_pack_meta(file.meta(), layout);
    const auto field = [&](const char* name) -> int64_t {
        const auto* v = kv->get(p.prefix + '.' + name);
        if (!v) return 0;
        if (v->type != Json::Type::Int || v->neg || v->u64() > INT32_MAX) return -1;
        return (int64_t) v->u64();
    };
    p.layers = field("block_count");
    p.width = field("embedding_length");
    p.experts = field("expert_count");
    p.adapter = model::find_adapter(arch->s);
    if (!p.adapter) return refuse(p, model::unavailable_architecture(p.arch), "not_built");
    // Release labels are not a whitelist for the parameterised paths: their actual kernel checks run below.
    if (!p.identity.known && p.arch != "qwen4exp" && p.arch != "qwen35" && p.arch != "qwen35moe" && p.arch != "gemma4")
        return refuse(p, "no supported geometry for this architecture and block_count/embedding_length/expert_count");
    if (p.layers < 1 || p.layers > 4096 || p.width < 1 || p.width > 65536 || p.experts < 0 || p.experts > 65536 ||
        field("nextn_predict_layers") < 0 || field("nextn_predict_layers") >= p.layers ||
        (p.experts && (field("expert_used_count") < 1 || field("expert_used_count") > p.experts)) ||
        (p.arch == "qwen35" && p.experts)) return refuse(p, "invalid layer, width, expert, top-k or drafter count");
    const auto* geometry = file.meta().get("geometry");
    for (const auto* key : {"block_count", "embedding_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
                            "expert_latent_length", "nextn_predict_layers", "leading_dense_block_count"}) {
        const auto* v = geometry ? geometry->get(key) : nullptr;
        if (v && (v->type != Json::Type::Int || v->neg || v->u64() != (uint64_t) field(key)))
            return refuse(p, std::string("meta.geometry disagrees with gguf_kv: ") + key);
    }
    for (const auto* key : {"ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "full_attention_interval",
                            "attention.indexer.top_k", "embedding_length_per_layer_input", "expert_feed_forward_length",
                            "expert_latent_length", "feed_forward_length", "expert_shared_feed_forward_length"}) {
        if (kv->get(p.prefix + '.' + key) && (field(key) < 0 || field(key) > (1 << 20)))
            return refuse(p, std::string("invalid dimension: ") + key);
    }
    // Inkling constructs a cache record per loop visit, not per physical layer.
    if (p.arch == "inkling2" && (field("loop.count") < 1 || field("loop.count") > 4096 / p.layers))
        return refuse(p, "invalid or excessive loop visit count");
    if (kv->get(p.prefix + ".full_attention_interval") && !field("full_attention_interval"))
        return refuse(p, "full_attention_interval must be positive");
    if (!file.register_gguf_view(err)) return refuse(p, err, "invalid_artifact");
    const GgufFile g(path);
    gguf_virtual_registry().erase(path);
    err = p.adapter->validate(g);
    if (!err.empty()) return refuse(p, err);
    if (!tensors(p, g, *file.meta().get("tensors"))) return false;
    const auto has = [&](const char* name) { return !file.range(name).empty(); };
    p.mtp = has("mtp/dense") && has("mtp/dense.index") && has("mtp/experts");
    p.dflash2 = has("dflash2");
    p.vision = policy(p.arch)->vision && (p.arch == "museglimmer" ? kv->get("museglimmer.vision.block_count") != nullptr : has("vision/mmproj"));
    const auto* tensors_meta = file.meta().get("tensors");
    if (p.arch == "qwen4exp") {
        p.drafter = p.dflash2 ? "dflash2" : p.mtp ? "mtp" : "";
    } else if (p.arch == "qwen35" || p.arch == "qwen35moe") {
        if (tensors_meta->get("dflash.fc.0.weight")) p.drafter = "dflash2";
        else if (tensors_meta->get("mtp.fc.weight")) p.drafter = "mtp";
    } else if (p.arch == "inkling2" && (kv->get("inkling2.dspark.block_count") || kv->get("inkling2.dflash2.block_count"))) {
        p.drafter = "dspark";
    } else if (p.arch == "gemma4" && kv->get("gemma4.assistant.draft_tokens")) {
        p.drafter = "assistant";
    } else if (p.arch == "deepseek41" || p.arch == "ernie55") {
        p.drafter = has(p.arch == "deepseek41" ? "dspark/gguf" : "dspark") ? "dspark" : "";
    } else if (p.arch == "hy4flash") {
        p.drafter = has("dfly") ? "dfly" : "";
    } else if (p.arch == "glm5next" && has("mtp/experts")) {
        p.drafter = "next-n";
    } else if (p.arch == "museglimmer" && kv->get("museglimmer.dflash.block_count")) {
        p.drafter = "dflash2";
        p.dflash2 = true;
    }
    if (p.arch == "qwen4exp") {
        p.single_gpu = !p.experts;
        const auto* hc = file.meta().get("ampere_hc");
        const bool converted = hc && hc->is_string() && hc->s == "bf16";
        if (!has("dense") || !has("dense.index") || !(has("hc8") || has("hc_fp8") || converted))
            return refuse(p, "requires dense, dense.index and hc8, hc_fp8 or a converted BF16 HC pool");
        if (!dense_index(p, file)) return false;
        if ((has("mtp/dense") || has("mtp/dense.index") || has("mtp/experts")) && !p.mtp)
            return refuse(p, "incomplete MTP weight sections");
    }
    if (!p.experts && (has("experts") || has("experts.layout"))) return refuse(p, "dense pack has an expert section");
    if (p.experts) {
        const auto first = field(p.arch == "ernie55" ? "first_k_dense_replace" : "leading_dense_block_count");
        const bool nextn = p.arch == "glm5next" || p.arch == "hy4flash";
        const auto end = p.layers - (nextn ? field("nextn_predict_layers") : 0);
        const auto hidden = (p.arch == "hy4flash" || p.arch == "ernie55") ? field("expert_latent_length") : p.width;
        const auto ff = field("expert_feed_forward_length");
        if (!experts(p, layout, file.range("experts").bytes, first, end, hidden, ff)) return false;
        if (has("mtp/experts.layout")) {
            const auto r = file.range("mtp/experts.layout");
            layout.resize((size_t) r.bytes);
            if (!core::read_range_at(r, 0, layout.data(), r.bytes, err)) return refuse(p, err, "invalid_artifact");
            if (!experts(p, layout, file.range("mtp/experts").bytes, end, end + 1, hidden, ff)) return false;
        }
    }
    return loader_check(p, g);
}
}  // namespace

PackCheck check_pack(const std::string& path) {
    PackCheck p;
    try {
        inspect(path, p);
    } catch (const std::runtime_error& e) {
        gguf_virtual_registry().erase(path);
        refuse(p, e.what(), "invalid_artifact");
    }
    if (!path.empty() && p.error.starts_with(path)) p.error.erase(0, path.size());
    return p;
}

std::string check_pack_flags(const PackCheck& pack, program::CommonOptions& options) {
    if (!pack.experts && (pack.arch == "museglimmer" || pack.arch == "qwen35" || pack.arch == "gemma4")) {
        const auto reserve = core::DenseVramReserve::current(options.vram_reserve_given, options.vram_reserve_mib);
        if (!reserve.valid()) return reserve.error();
        options.vram_reserve_mib = reserve.mib;
        options.dense_vram_min_mib = reserve.minimum;
    }
    if (options.vision && !policy(pack.arch)->vision) return "this adapter has no vision path";
    if (options.vision && !pack.vision) return "this pack has no vision projector";
    if (!options.dense_prefill.empty() && !pack.idle_stage_cells) return "--dense-prefill requires an all-ATX dense target";
    if (!pack.atx && !options.atx_activations.empty()) return "--atx-activations requires an ATX target";
    if (pack.atx && options.atx_activations.empty()) options.atx_activations = "fp16";
    // Adapters with a different default (DeepSeek and ERNIE) resolve it in finish_flags.
    if (options.kv.empty() && *policy(pack.arch)->kv) options.kv = "fp16";
#ifdef BASALT_MODEL_QWEN4EXP
    if (pack.arch == "qwen4exp") {
        const auto& o = static_cast<const qwen4exp::Options&>(options);
        program::GpuMode mode;
        std::string err;
        if (!program::parse_gpu_mode(o.gpu_mode, mode, err)) return {};   // diagnosed by select_gpus
        const bool one_card = mode == program::GpuMode::One;
        const bool block = pack.dflash2 && mode != program::GpuMode::Split &&
                           (o.drafter == "dflash2" || (o.drafter.empty() && (one_card || !pack.mtp)));
        if (o.drafter == "dflash2" && !block) return "DFlash2 requires its section and cannot use a layer split";
        if (o.drafter == "mtp" && !pack.mtp) return "the pack has no MTP drafter";
        if (!block && !pack.mtp) {
            if (o.spec_given && o.spec >= 2) return "no compatible drafter; use --spec 0";
            options.plan_spec = 0;
        }
        options.plan_drafter = options.plan_spec < 2 ? "" : block ? "dflash2" : pack.mtp ? "mtp" : "";
        return {};
    }
#endif
    if (options.plan_spec >= 2)
        options.plan_drafter = options.lookup_only ? "lookup" : !pack.drafter.empty() ? pack.drafter : (options.suffix_draft > 0 ? "lookup" : "");
    else
        options.plan_drafter.clear();
    return {};
}
}  // namespace basalt::models
