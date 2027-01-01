// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;
    check(std::strcmp(a->arch(), mg::kArch) == 0, "the adapter answers for museglimmer");
    check(std::strcmp(a->pretokenizer().name, "museglimmer") == 0 && a->pretokenizer().ignore_merges,
          "its own split, ignoring merges as the release's tokenizer.json sets it");
    const program::GpuModes m = a->gpu_modes();
    check(m.peer == 0 && m.split == 8 && m.tensor == 0, "a split over up to 8 cards");
    const model::TokenNames n = a->token_names();
    check(n.eos.size() == 2 && n.eos[0] == "<|eot|>" && n.eos[1] == "<|end_of_text|>", "a reply ends on <|eot|>, not <|eom|>");
    check(n.turn == "<|start|>" && n.reply_role == "assistant" && n.system_role == "system", "the Atem turn and roles");
    check(n.image_pad == "<|patch|>" && n.video_pad == "<|video|>", "the media placeholders");
    const program::grammar::ToolForm tf = a->tool_form();
    check(tf.trigger == "<atem:function_calls>" && tf.text_end == "</atem:parameter>",
          "the Atem call form names its trigger and raw-value close");
    check(tf.call_head == " to=" && tf.call_join == "<|eom|><|start|>assistant to=" && tf.call_join_end == "<|message|>",
          "a later call is a message of its own, after <|eom|>");
    check(a->reply_form().answer_header == " to=user<|message|>", "a JSON answer is held from the answer's message on");
    check(a->max_slots() > 1, "slots");
    {
        program::CommonOptions o;   // no pack: no drafter, so --spec falls back to plain decode
        o.spec = 16, o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 0 && o.kv == "fp16",
              "--spec 16 without a drafter turns off and empty --kv defaults to fp16");
        for (const char* fmt : {"fp16", "fp8", "int8", "nvfp4", "rotated", "rotated-lsa", "fp16-lsa", "hybrid-kvarn4",
                                "hybrid-kvarn4-lsa", "hybrid-kvarn3-qjl", "hybrid-kvarn7v6"}) {
            o.kv = fmt;
            check(!a->finish_flags(o).has_value() && o.kv == fmt, "accepted --kv format");
            if (o.kv == "rotated" || o.kv.ends_with("-lsa") || o.kv.starts_with("hybrid-"))
                check(!o.lossy.empty() && o.lossy.back().flag == "--kv=" + o.kv, "identify approximate attention on the wire");
        }
        o.kv = "compressed";
        check(!a->finish_flags(o) && o.kv == "hybrid-kvarn7v6" && !o.lossy.empty() &&
              o.lossy.back().flag == "--kv=hybrid-kvarn7v6", "default compression reports actual precision, never K4");
        o.kv = "hybrid-kvarn4-lsa"; o.kv_resident = 4097;
        check(a->finish_flags(o).has_value(), "reject a partial group quota");
        o.kv_resident = 4096;
        check(!a->finish_flags(o), "admit complete groups");
        o.kv = "fp16";
        check(a->finish_flags(o).has_value(), "do not silently stream the reference");
        o.kv_resident = 0;
        o.lookup_only = true;
        check(a->finish_flags(o).has_value(), "do not override explicit spec=0 for a history request");
        o.spec = 16;
        check(!a->finish_flags(o) && o.spec == 16, "history requires no companion");
        o.lookup_only = false;
        o.require_dflash = true;
        check(a->finish_flags(o).has_value(), "do not substitute history for an explicit neural source");
        o.require_dflash = false;
        o.dense_prefill = "int8";
        check(!a->finish_flags(o) && o.lossy.back().flag == "--dense-prefill=int8", "prefill-only rounding is explicit");
        o.atx_activations = "int8";
        check(a->finish_flags(o).has_value(), "reject a prefill-only request combined with lossy decode");
        o.dense_prefill.clear(); o.atx_activations.clear();
        o.kv = "k8v5";
        check(a->finish_flags(o).has_value(), "an unknown --kv is refused");
        o.kv = "int8", o.spec = 99;
        check(a->finish_flags(o).has_value(), "--spec past the widest window is refused");
    }
    {
        mg::Pack p;
        p.geo.draft.block = mg::kRows;
        check(mg::verify_rows(p, 1, mg::kRows, false, false) == mg::kLookupRows,
              "resident NVFP4 pack keeps lookup verify_rows width");
        check(mg::verify_rows(p, 1, mg::kRows, false, true) == mg::kRows,
              "offloaded NVFP4 pack clamps verify_rows to kRows");
        p.has_stq = true;
        check(mg::verify_rows(p, 1, 32, false, true) == 32 && mg::verify_rows(p, 2, 17, false, true) == 17,
              "a wider PAIR1 verification has independent space for every target node");
        check(mg::verify_rows(p, 1, 32, true) == mg::kRows,
              "a split does not advertise a wider tree than it can back");
        mg::LayerWeights layer;
        using Precision = mg::atx::Activations;
        layer.q.type = mg::atx::ait2;
        layer.k.type = mg::atx::ait4;
        layer.v.type = mg::atx::ai65;
        layer.attn_gate.type = mg::atx::aif25;
        layer.o.activations = layer.down.activations = Precision::Int8;
        for (bool enabled : {true, false}) {
            for (int window : {2048, 0, 2048}) {
                layer.sh.window = window;
                layer.attention_activations(enabled);
                for (const auto* input : {&layer.q, &layer.attn_gate, &layer.k, &layer.v})
                    check(input->activations == (enabled && window ? Precision::Int8 : Precision::Fp16),
                          "mixed ATX Q/gate/K/V must share the global or sliding precision");
                check(layer.o.activations == Precision::Int8 && layer.down.activations == Precision::Int8,
                      "attention input precision must not change independent products");
            }
        }
        mg::Mat sm;
        check(!sm.present(), "empty Mat is not present");
        sm.stream_id = 0;
        check(sm.present(), "streamed Mat with null device ptr is present");
        mg::StqMat attention;
        attention.stream_id = 1;
        check(attention.present(), "a streamed PAIR1 projection is not an NVFP4 matrix while its DMA slot is unbound");
    }
    {
        mg::Geometry g;
        g.n_vocab = 4096;
        g.n_layers = 2;
        g.swa = {true, false};
        g.window = 2048;
        g.n_kv = 2;
        g.hd = 128;
        constexpr uint64_t page = 65536;
        const auto bytes = [&](int positions, mg::KvType type, int first = 0) {
            return mg::pool_bytes(g, type, positions, false, mg::kRows, page, first, g.n_layers);
        };
        // A 16-row logit buffer spans four pages plus a tail. Each K/V range maps its own pages.
        check(bytes(1, mg::KvType::I8) == 7 * page, "first token maps only the first SWA and global pages beside logits");
        check(bytes(120, mg::KvType::I8) == 7 * page && bytes(121, mg::KvType::I8) == 9 * page,
              "the two 544-byte INT8 strides cross a page independently");
        check(bytes(32768, mg::KvType::N4, 1) == 144 * page, "later card: only global NVFP4, no logits or window");
        for (const auto type : {mg::KvType::Rotated, mg::KvType::RotatedLSA}) {
            check(bytes(32768, type) == (5 + 256 + 65) * page && bytes(128, type, 1) == page &&
                  bytes(129, type, 1) == 2 * page && !mg::prompt_stage_cells(g, type, 32768),
                  "rotated globals grow in 128-position pages without expanding a staging copy; FP16 rings");
        }
        check(bytes(32768, mg::KvType::F16LSA) == bytes(32768, mg::KvType::F16), "selection alone saves no KV storage");
        check(bytes(32768, mg::KvType::N4) == (5 + 144 + 65) * page, "NVFP4 keeps the window in FP16 and caps it at the ring");
        check(bytes(8192, mg::KvType::I8) - bytes(4096 + 32, mg::KvType::I8) == 33 * page,
              "only global cells grow after the sliding ring fills");
        g.native = true;
        const int cap = (int) mg::ring_cells(g);
        check(cap % 32 == 0 && cap % 48 == 0 && cap - g.window >= mg::prompt_chunk(g),
              "one in-flight chunk must not overwrite the previous window before its snapshot");
        check(bytes(cap + 1, mg::KvType::F16) - bytes(cap, mg::KvType::F16) == page,
              "the next cell maps only the global layer beyond a native ring");
        g.n_head = 32;
        constexpr int context = 262144;
        const auto journal = mg::journal_config(g, mg::KvType::Hybrid4LSA, context, 4096);
        const auto rounded = [](uint64_t n) { return (n + page - 1) / page * page; };
        const auto refined = mg::pool_bytes(g, mg::KvType::Hybrid7V6, context, false, mg::kRows, page, 0, g.n_layers);
        check(refined == 5 * page + rounded(cap * 1024) + rounded(128 * 1024) + rounded(4608 * 544) +
                         rounded(2013ull * 2 * 28160), "charge the INT8 ring, FP16 sink and all refinement bits independently");
        const auto quota = mg::pool_bytes(g, mg::KvType::Hybrid4LSA, context, false, mg::kRows, page, 0, g.n_layers, 4096);
        check(journal.tier().host_bytes() > 0 && journal.body_bytes() == 32 * 2 * 17920 &&
              quota == 5 * page + rounded(cap * 1024) + rounded(journal.warm_bytes()) + rounded(journal.body_bytes()) +
                       rounded(journal.tier().workspace()) + rounded(journal.tier().cache_bytes()),
              "host journal is not charged as local pages beside the staging workspace");
    }
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        core::ModelFile file;
        std::string err;
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
            std::printf("FAIL: %s: %s\n", pack.c_str(), err.c_str());
            ++g_failures;
        } else {
            const GgufFile gg(pack);
            check(mg::validate_meta(gg).empty(), "the pack's metadata validates");
            const model::ModelDesc d = mg::describe_meta(gg);
            check(d.arch == "museglimmer" && d.n_layers == 52 && d.n_embd == 6656 && d.n_vocab == 202048,
                  "the pack's geometry: 52 layers, 6656 wide, 202048 tokens");
            const int block = gg.get("museglimmer.dflash.block_size") ? 16 : 0;
            program::CommonOptions o;
            o.model = pack;
            const auto* fc = gg.find("dflash.fc.0.weight");
            const int by_default = fc && fc->type == mg::atx::ait2 ? 0 : block;
            check(!a->finish_flags(o).has_value() && o.spec == by_default && a->planned_spec(o) == by_default,
                  "a packed ATX drafter is opt-in, older drafters keep their default");
            o.spec_given = true;
            const auto* native = gg.get("museglimmer.native_gguf");
            const int limit = native && native->u ? mg::kRows : mg::kTreeNodes;
            o.spec = limit;
            check(!a->finish_flags(o).has_value() && o.spec == (block ? limit : 0), "maximum target width with a drafter");
            o.spec = limit + 1;
            check(a->finish_flags(o).has_value(), "refuse an extra node before filling the tree arrays");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
