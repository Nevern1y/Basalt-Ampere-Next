// Muse Glimmer adapter: registers the architecture, validates and describes the file from its `museglimmer.*` metadata, and
// loads the pack into a MuseGlimmerModel.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/program/options.hpp"
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split.hpp"
#include "pretok_cased.hpp"

#include <charconv>
#include <string_view>

namespace basalt::models::museglimmer {
namespace {

// The release's tokenizer.json splits with OpenAI's o200k expression (llama.cpp's GPT4O pre-type): the shared cased split
// with its contractions and digits in groups of three from the left (program/tokenizer/pretok_cased.hpp); it sets
// ignore_merges (a piece that is a vocabulary entry is that one token).
void pretok_museglimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MuseGlimmerModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }
    // A call is a message to the tool: <|start|>assistant to=NAME<|message|>, then
    // <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="KEY">VALUE</atem:parameter>\n...
    // </atem:invoke>\n</atem:function_calls>, a string value as its text, any other as JSON. A later call opens a message
    // of its own after <|eom|>.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.trigger = "<atem:function_calls>";
        // several calls are messages of one reply: <|eom|>, then the next to the tool (the last ends on <|eot|>)
        f.call_head = " to=";
        f.call_join = "<|eom|><|start|>assistant to=";
        f.call_join_end = "<|message|>";
        return f;
    }
    // The reply's messages: " to=self<|message|>" the thinking, " to=user<|message|>" the answer, to=NAME a call.
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.answer_header = " to=user<|message|>";
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"museglimmer", pretok_museglimmer, true}; }
    // gpu-mode split over up to 8 cards (split.hpp); no peer: a dense model has no experts to lend
    program::GpuModes gpu_modes() const override { return {0, kSplitCards, 0}; }
    // the slots back their caches from the KV pool and pack into batch windows of kBatchRows rows
    int max_slots() const override { return kMaxSlots; }
    int pool_slots(const program::CommonOptions& o) const override { return o.kv_pool ? kMaxSlots : 1; }
    // --kv chooses the attention profile. --spec, --suffix-draft, --draft-log control proposal windows.
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (a == "--kv") {
            o.kv = args.next("--kv");
        } else if (a == "--drafter") {
            const std::string_view mode = args.next("--drafter");
            if (mode != "lookup" && mode != "dflash2") {
                basalt::log::error("basalt museglimmer", "--drafter: lookup or dflash2");
                code = 2;
            } else {
                o.lookup_only = mode == "lookup";
                o.require_dflash = !o.lookup_only;
            }
        } else if (a == "--dense-prefill") {
            o.dense_prefill = args.next("--dense-prefill");
            if (o.dense_prefill != "int8" && o.dense_prefill != "fp16") {
                basalt::log::error("basalt museglimmer", "--dense-prefill: fp16 or int8");
                code = 2;
            }
        } else if (a == "--atx-activations") {
            o.atx_activations = args.next("--atx-activations");
            if (o.atx_activations != "fp16" && o.atx_activations != "int8") {
                basalt::log::error("basalt museglimmer", "--atx-activations: fp16 or int8");
                code = 2;
            }
        } else if (a == "--spec" || a == "--suffix-draft" || a == "--kv-resident") {
            const std::string_view raw = args.next(a.c_str());
            int n = 0;
            const auto end = raw.data() + raw.size();
            const auto parsed = std::from_chars(raw.data(), end, n);
            if (parsed.ec != std::errc{} || parsed.ptr != end || n < 0) {
                basalt::log::error("basalt museglimmer", "%s needs a non-negative integer", a.c_str());
                code = 2;
            } else if (a == "--kv-resident") {
                o.kv_resident = n;
            } else if (a == "--spec") {
                o.spec = n;
                o.spec_given = true;
            } else {
                o.suffix_draft = n;
                o.suffix_draft_given = true;
            }
        } else if (a == "--profile") {
            core::diagnostics().profile = true;
        } else if (a == "--draft-log") {
            core::diagnostics().draft_log = args.next("--draft-log");
        } else {
            return false;
        }
        return true;
    }
    int planned_spec(const program::CommonOptions& o) const override { return o.spec >= 2 ? o.spec : 0; }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.kv.empty()) o.kv = "fp16";
        if (o.kv == "compressed") o.kv = "hybrid-kvarn7v6";
        const bool tiered = o.kv == "hybrid-kvarn4-lsa";
        const bool hybrid = o.kv == "hybrid-kvarn4" || o.kv == "hybrid-kvarn7v6" || o.kv == "hybrid-kvarn3-qjl" || tiered;
        if (hybrid) o.single_gpu_pack = true;
        if ((tiered && o.max_running > 1) || (o.kv_resident && (!tiered || o.kv_resident < 4096 || o.kv_resident % 128 ||
                o.kv_resident > (o.max_context ? o.max_context : kDefaultContext)))) {
            basalt::log::error("basalt museglimmer", "--kv-resident requires hybrid-kvarn4-lsa, one slot and 4096..context in groups of 128");
            return 2;
        }
        if (tiered && !o.max_running && o.batch > 1) o.batch = 1;
        if (hybrid || o.kv == "rotated" || o.kv == "rotated-lsa" || o.kv == "fp16-lsa") {
            o.lossy.push_back({"--kv=" + o.kv, "experimental " + o.kv + " attention; logits and tokens may change"});
        } else if (o.kv != "fp16" && o.kv != "fp8" && o.kv != "int8" && o.kv != "nvfp4") {
            basalt::log::error("basalt museglimmer", "--kv %s: fp16 (default), fp8, int8, nvfp4, rotated, rotated-lsa, fp16-lsa, hybrid-kvarn4, hybrid-kvarn7v6, hybrid-kvarn4-lsa or hybrid-kvarn3-qjl", o.kv.c_str());
            return 2;
        }
        if (!o.dense_prefill.empty() && o.atx_activations == "int8") {
            basalt::log::error("basalt museglimmer", "--dense-prefill requires A16 decode; remove --atx-activations int8");
            return 2;
        }
        if (o.dense_prefill == "int8")
            o.lossy.push_back({"--dense-prefill=int8", "prompt gate/up only: INT8 may change the prefix and generated tokens"});
        if (o.atx_activations == "int8")
            o.lossy.push_back({"--atx-activations=int8", "quantizes rotated activations except global Q/gate/K/V; logits and tokens may change"});
        core::ModelFile file;
        std::string err;
        const auto* kv = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const auto* size = kv ? kv->get("museglimmer.dflash.block_size") : nullptr;
        const auto* native = kv ? kv->get("museglimmer.native_gguf") : nullptr;
        const int block = size ? std::min(kRows, (int) size->num()) : 0;
        if (o.require_dflash && (!block || !o.spec_oracle.empty() || (o.spec_given && o.spec < 2))) {
            basalt::log::error("basalt museglimmer", "--drafter dflash2 requires a neural companion and --spec >= 2");
            return 2;
        }
        if (o.lookup_only && (!o.suffix_draft || (o.spec_given && o.spec < 2))) {
            basalt::log::error("basalt museglimmer", "--drafter lookup needs suffix lookup and a verification window of at least 2");
            return 2;
        }
        const bool lookup_only = o.lookup_only || (!block && o.suffix_draft_given && o.suffix_draft > 0);
        const int limit = lookup_only || (native && native->b) ? kRows : kTreeNodes;
        if (o.spec_given && (o.spec < 0 || o.spec > limit)) {
            basalt::log::error("basalt museglimmer", "--spec %d: 0 (off) to %d for this target", o.spec, limit);
            return 2;
        }
        if (!o.spec_given) {
            const auto* tensors = kv ? file.meta().get("tensors") : nullptr;
            const auto* fc = tensors ? tensors->get("dflash.fc.0.weight") : nullptr;
            const auto* type = fc ? fc->get("type_id") : nullptr;
            // An ATX drafter competes with the target for resident pages. Never enable it implicitly.
            o.spec = lookup_only ? kRows : !o.require_dflash && type && type->num() == atx::ait2 ? 0 : block;
        }
        if (o.spec >= 2 && !block && !lookup_only && o.spec_oracle.empty()) {
            basalt::log::warn("basalt museglimmer", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
    // <|eot|> ends a reply and <|end_of_text|> the text; <|eom|> only ends one message of a reply (its reasoning to
    // "self", an update to "commentary"), which goes on with the next <|start|>assistant. <|start|> opens a message, the
    // role word after it; <|patch|> holds a picture's rows.
    model::TokenNames token_names() const override {
        return {{"<|eot|>", "<|end_of_text|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant", "system"};
    }

private:
    static constexpr int kMaxSlots = 64;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::museglimmer
