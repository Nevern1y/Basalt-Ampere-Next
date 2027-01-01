// tests/model/adapter_builtin_test.cpp - the program's own registration: every adapter the build holds, once each, DeepSeek's
// load error and the flags each model reports as lossy. Linking the models needs the CUDA runtime, so this runs where
// that is installed; no GPU work.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/phase_budget.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/grammar/tool_form.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include "../platform/sparse_file.hpp"
#include <memory>
#include <string>
#include <utility>
#include <vector>

int main() {
    using namespace basalt;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    // BASALT_MODELS decides which adapters exist: each built model is registered once, each left out is refused by name
    size_t built = 0;
    const auto expect = [&](const char* arch, bool is_built) {
        built += is_built ? 1 : 0;
        check((model::find_adapter(arch) != nullptr) == is_built, is_built ? "a built model is registered" : "a model left out is not registered");
        if (!is_built) {
            const std::string why = model::unavailable_architecture(arch);
            check(why.find("left out") != std::string::npos && why.find("BASALT_MODELS=") != std::string::npos &&
                      why.find(std::string("-DBASALT_MODELS=\"")) != std::string::npos && why.find(arch) != std::string::npos,
                  "a model left out is refused with the option that adds it");
        }
    };
#ifdef BASALT_MODEL_QWEN4EXP
    expect("qwen4exp", true);
#else
    expect("qwen4exp", false);
#endif
#ifdef BASALT_MODEL_DEEPSEEK41
    expect("deepseek41", true);
#else
    expect("deepseek41", false);
#endif
#ifdef BASALT_MODEL_QWEN35
    expect("qwen35", true);
#else
    expect("qwen35", false);
#endif
#ifdef BASALT_MODEL_QWEN35MOE
    expect("qwen35moe", true);
#else
    expect("qwen35moe", false);
#endif
#ifdef BASALT_MODEL_HY4FLASH
    expect("hy4flash", true);
    // and under the architecture its test pack (made from the AngelSlim GGUF) carries
    check(model::find_adapter("hy_v4_flash") != nullptr, "hy4flash also answers to hy_v4_flash");
    ++built;
#else
    expect("hy4flash", false);
#endif
#ifdef BASALT_MODEL_INKLING2
    expect("inkling2", true);
#else
    expect("inkling2", false);
#endif
#ifdef BASALT_MODEL_ERNIE55
    expect("ernie55", true);
#else
    expect("ernie55", false);
#endif
#ifdef BASALT_MODEL_GEMMA4
    expect("gemma4", true);
#else
    expect("gemma4", false);
#endif
#ifdef BASALT_MODEL_GLM5NEXT
    expect("glm5next", true);
    // and under the architecture a pack converted from the release's GGUF keeps in its gguf_kv
    check(model::find_adapter("glm5-next") != nullptr, "glm5next also answers to glm5-next");
    ++built;
#else
    expect("glm5next", false);
#endif
#ifdef BASALT_MODEL_MUSEGLIMMER
    expect("museglimmer", true);
    if (const char* path = std::getenv("BASALT_MUSEGLIMMER_PACK")) {
        const auto actual = models::check_pack(path);
        check(actual.code.empty() && actual.arch == "museglimmer" && !actual.single_gpu,
              ("the native launcher admits the Muse pack for a layer split: " + actual.error).c_str());
    }
#else
    expect("museglimmer", false);
#endif
    check(model::adapter_names().size() == built, "registering twice keeps one adapter per name");
    for (bool paging : {false, true}) {
        const int floor = paging ? 256 : 128;
        const auto implicit = core::DenseVramReserve::resolve(false, 700, paging);
        check(implicit.minimum == floor && implicit.mib == (paging ? 384 : 256), "Dense resolves the platform reserve, not the expert default");
        for (const int request : {-1, 0, floor - 1, floor, 300, 384, 1152}) {
            const auto policy = core::DenseVramReserve::resolve(true, request, paging);
            check(policy.valid() == (request >= floor) && policy.mib == request, "explicit reserve is either exact or rejected");
        }
    }
    for (const char* arch : {"museglimmer", "qwen35", "gemma4", "qwen35moe"}) {
        if (!model::find_adapter(arch)) continue;
        models::PackCheck p;
        p.arch = arch;
        for (const int experts : {0, 128}) {
            if (experts && p.arch != "gemma4" && p.arch != "qwen35moe") continue;
            if (!experts && p.arch == "qwen35moe") continue;
            p.experts = experts;
            const int floor = platform::gpu_memory_pages() ? 256 : 128;
            for (const int request : {-1, 0, floor - 1, floor, 300, 4096}) {
                program::CommonOptions o;
                o.vram_reserve_given = request >= 0;
                if (o.vram_reserve_given) o.vram_reserve_mib = request;
                const int before = o.vram_reserve_mib;
                const auto why = models::check_pack_flags(p, o);
                if (!experts && request >= 0 && request < floor)
                    check(why.find("--vram-reserve-mib") != std::string::npos, "Dense refuses a short reserve before touching CUDA");
                else check(why.empty() && o.dense_vram_min_mib == (experts ? 0 : floor) &&
                           o.vram_reserve_mib == (experts || request >= 0 ? before : floor + 128),
                           "Dense and expert packs with a shared adapter retain distinct budgets");
            }
        }
    }
    {
        const auto report = models::capabilities_json(nullptr);
        core::Json root;
        std::string err;
        const bool parsed = core::parse_json(report.data(), report.size(), root, err);
        const auto* entries = parsed ? root.get("models") : nullptr;
        check(entries && entries->is_array(), "the capability report parses as a model inventory");
        size_t names = 0;
        if (entries) for (const auto& item : entries->items) {
            const auto* arch = item.get("arch");
            const auto* registered = item.get("registered");
            const auto* compiled = item.get("compiled");
            const auto* aliases = item.get("aliases");
            const bool present = arch && model::find_adapter(arch->s);
            check(arch && compiled && registered && aliases && compiled->b == present && registered->b == present,
                  "compiled and registered reflect the installed binary, not the source inventory");
            if (present) ++names;
            if (aliases) for (const auto& alias : aliases->items) {
                check((model::find_adapter(alias.s) != nullptr) == present, "aliases share the build status of their adapter");
                if (present) ++names;
            }
        }
        check(names == built, "no registered architecture or alias is lost from the reported inventory");
    }
    if (const model::ModelAdapter* ds = model::find_adapter("deepseek41")) {
        model::Started started;
        check(ds->start({}, started).status == model::Status::Error, "deepseek41 start without a path is an error");
        const auto o = ds->make_options();
        check(!ds->finish_flags(*o) && o->lossy.empty(), "deepseek41 with no flag is not lossy");
    }
    // the flags as the command line gives them, through the model's own parser and finish_flags
    const auto lossy_of = [](const model::ModelAdapter& a, std::vector<std::string> words) {
        const auto o = a.make_options();
        words.insert(words.begin(), "basalt");
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        for (int i = 1; i < (int) argv.size(); ++i) {
            int code = 0;
            model::FlagArgs args((int) argv.size(), argv.data(), i);
            if (!a.parse_flag(argv[i], args, *o, code) || code != 0) return std::vector<program::CommonOptions::LossyFlag>{{"?", argv[i]}};
        }
        (void) a.finish_flags(*o);
        return o->lossy;
    };
    if (const model::ModelAdapter* q = model::find_adapter("qwen4exp")) {
        check(lossy_of(*q, {}).empty(), "qwen4exp with no flag is not lossy");
        check(lossy_of(*q, {"--short-read", "auto"}).empty() && lossy_of(*q, {"--short-read", "0"}).empty(),
              "automatic and disabled short reads do not change the sampling policy");
        for (const char* invalid : {"-1", "64junk", "2147483648", ""})
            check(!lossy_of(*q, {"--short-read", invalid}).empty(), "malformed short read bounds must not silently disable windows");
        const auto one = lossy_of(*q, {"--route-tail-skip", "7"});
        check(one.size() == 1 && one[0].flag == "--route-tail-skip" &&
                  one[0].effect == "--route-tail-skip 7 drops low-ranked missed experts",
              "qwen4exp --route-tail-skip 7 is lossy, with its warning");
        const auto all = lossy_of(*q, {"--relaxed-drafting", "--route-prior", "1.5", "--route-tail-skip"});
        check(all.size() == 3 && all[0].flag == "--relaxed-drafting" && all[1].effect == "--route-prior 1.5 changes expert routing" &&
                  all[2].effect == "--route-tail-skip 9 drops low-ranked missed experts",
              "qwen4exp: every lossy flag, bare ones at their defaults, in the warning order");
        {
            const auto o_def = q->make_options();
            check(!q->finish_flags(*o_def) && o_def->kv == "fp16", "qwen4exp defaults empty --kv to fp16");
            const auto o_q4 = q->make_options();
            o_q4->kv = "q4";
            check(!q->finish_flags(*o_q4) && o_q4->kv == "q4_0", "qwen4exp normalizes --kv q4 to q4_0");
            const auto o_bad = q->make_options();
            o_bad->kv = "bogus";
            check(q->finish_flags(*o_bad).value_or(0) == 2, "qwen4exp rejects unknown --kv");
            const auto o_sneg = q->make_options();
            o_sneg->spec_given = true;
            o_sneg->spec = -1;
            check(q->finish_flags(*o_sneg).value_or(0) == 2, "qwen4exp rejects negative --spec");
            const auto o_sbig = q->make_options();
            o_sbig->spec_given = true;
            o_sbig->spec = 9;
            check(q->finish_flags(*o_sbig).value_or(0) == 2, "qwen4exp rejects --spec > 8");
        }
    }
    if (const model::ModelAdapter* gl = model::find_adapter("glm5next")) {
        const auto o_neg = gl->make_options();
        o_neg->spec_given = true;
        o_neg->spec = -1;
        check(gl->finish_flags(*o_neg).value_or(0) == 2, "glm5next rejects negative --spec");
        const auto o_nomtp = gl->make_options();
        o_nomtp->spec_given = true;
        o_nomtp->spec = 4;
        check(!gl->finish_flags(*o_nomtp) && o_nomtp->spec == 0 && gl->planned_spec(*o_nomtp) == 0,
              "glm5next disables --spec without mtp/experts");
        const auto o_oracle = gl->make_options();
        o_oracle->spec_given = true;
        o_oracle->spec = 4;
        o_oracle->spec_oracle = "oracle.ids";
        check(!gl->finish_flags(*o_oracle) && o_oracle->spec == 2 && gl->planned_spec(*o_oracle) == 2,
              "glm5next clamps --spec > 2 with oracle to 2");
    }
    // the routing flags of every mixture-of-experts model: the bare prior is the model's own; the tail skip needs the pack's
    // experts per token, so without a pack it is refused
    for (const auto& [arch, bare] : {std::pair<const char*, const char*>{"deepseek41", "0.1"}, {"hy4flash", "0.01"}}) {
        const model::ModelAdapter* m = model::find_adapter(arch);
        if (m == nullptr) continue;
        const auto p = lossy_of(*m, {"--route-prior"});
        check(p.size() == 1 && p[0].effect == std::string("--route-prior ") + bare + " changes expert routing", "the bare --route-prior is the model's");
        const auto o = m->make_options();
        std::vector<std::string> words = {"basalt", "--route-tail-skip", "3"};
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        int i = 1, code = 0;
        model::FlagArgs args((int) argv.size(), argv.data(), i);
        check(m->parse_flag(argv[1], args, *o, code) && code == 0 && o->route.tail_skip == 3, "--route-tail-skip 3 is taken");
        check(m->finish_flags(*o).value_or(0) == 2, "--route-tail-skip without the pack's experts per token is refused");
    }
    if (const model::ModelAdapter* d = model::find_adapter("qwen35")) {
        const auto o = d->make_options();
        std::vector<std::string> words = {"basalt", "--route-prior"};
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        int i = 1, code = 0;
        model::FlagArgs args((int) argv.size(), argv.data(), i);
        check(!d->parse_flag(argv[1], args, *o, code), "a dense model does not take the routing flags");
    }
    if (const model::ModelAdapter* m = model::find_adapter("qwen35moe")) {
        const auto modes = m->gpu_modes();
        check(modes.peer == 0 && modes.split == 0 && modes.tensor == 0,
              "qwen35moe reports no multi-GPU modes directly from its adapter");
        for (const char* kv : {"compressed", "hybrid-kvarn4", "hybrid-kvarn7v6", "hybrid-kvarn4-lsa", "rotated"}) {
            auto o = m->make_options();
            o->kv = kv;
            check(m->finish_flags(*o).value_or(0) == 2 && o->kv == kv, "Qwen35MoE rejects dense-only KV without substitution");
        }
    }
    if (const model::ModelAdapter* e = model::find_adapter("ernie55")) {
        const auto tf = e->tool_form();
        check(tf.call_open == "<ernie:tool_call>\n" && tf.call_close == "\n</ernie:tool_call>" &&
                  tf.fn_open == "<invoke name=\"" && tf.fn_mid == "\">" && tf.fn_close == "</invoke>" &&
                  tf.param_open == "<parameter name=\"" && tf.param_mid_text == "\">" &&
                  tf.param_mid_value == "\">" && tf.param_close == "</parameter>" &&
                  tf.text_end == "</parameter>" && tf.calls_share_block && tf.trigger == "<ernie:tool_call>",
              "ernie55 tool_form matches compact <invoke><parameter> wire format");
        const auto rf = e->reply_form();
        check(rf.think_open == "<ernie:think>" && rf.think_close == "</ernie:think>" &&
                  rf.header.empty() && rf.answer_open.empty(),
              "ernie55 reply_form uses <ernie:think> / </ernie:think>");
    }
    if (const model::ModelAdapter* k = model::find_adapter("inkling2")) {
        namespace gr = program::grammar;
        const gr::ToolForm saved = gr::tool_form();
        gr::set_tool_form(k->tool_form());
        std::string err;
        const auto g = gr::Grammar::parse(gr::tool_call_gbnf(
            R"([{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},"num_results":{"type":"integer"}},"required":["query"]}}])",
            gr::ToolGrammarOptions{}, err), err);
        bool takes = false;
        if (g) {
            gr::GrammarState s(g);
            takes = s.accept("<|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":"
                             "{\"num_results\":3,\"query\":\"x\"}}<|end_message|>") && s.accepting();
        }
        check(takes, "inkling2: a call with its argument keys sorted, as the template writes them, passes the tool grammar");
        gr::set_tool_form(saved);
    }
    if (model::find_adapter("qwen4exp") != nullptr) {
        namespace fs = std::filesystem;
        struct Sec {
            std::string name;
            std::string data;
            uint64_t logical_bytes;
        };
        const auto write_v2 = [](const fs::path& p, const std::vector<Sec>& secs) {
            using namespace core;
            std::vector<char> file((size_t) kHeaderBytes, 0);
            FileHeader h{};
            std::memcpy(h.magic, kModelMagic, 8);
            h.version = kModelVersion;
            h.n_sections = (uint32_t) secs.size();
            uint64_t cursor = kHeaderBytes;
            bool seen_sparse = false;
            for (size_t i = 0; i < secs.size(); ++i) {
                const uint64_t off = (cursor + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
                const uint64_t logical = std::max<uint64_t>(secs[i].logical_bytes, secs[i].data.size());
                if (!secs[i].data.empty() && !seen_sparse) {
                    file.resize((size_t) off, 0);
                    file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
                } else if (logical > secs[i].data.size()) {
                    seen_sparse = true;
                }
                SectionEntry e{};
                std::memcpy(e.name, secs[i].name.data(), secs[i].name.size());
                e.offset = off;
                e.bytes = logical;
                std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
                cursor = off + logical;
            }
            h.file_bytes = cursor;
            std::memcpy(file.data(), &h, sizeof h);
            return test::write_sparse(p, file, h.file_bytes);
        };
        const fs::path td = fs::temp_directory_path() /
            ("basalt-v8-inspect-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(td);
        const uint64_t n_vocab = 248320;
        const uint64_t embd_bytes = 2048ull * n_vocab * 2ull;
        const uint64_t head_bytes = (2048ull / 32ull) * 34ull * n_vocab;
        const uint64_t b_q6 = 512 * (2048 / 256 * 210) * 2 + 2048 * (512 / 32 * 34);
        const uint64_t b_q4 = 512 * (2048 / 256 * 144) * 2 + 2048 * (512 / 32 * 24);
        const uint64_t layer_exp = b_q6 + b_q4;
        const uint64_t total_exp = 4 * layer_exp;
        const std::string meta =
            R"({"format":"basalt","name":"v8-synth","gguf_kv":{"general.architecture":"qwen4exp",)"
            R"("qwen4exp.block_count":4,"qwen4exp.embedding_length":2048,"qwen4exp.attention.head_count":16,)"
            R"("qwen4exp.attention.head_count_kv":2,"qwen4exp.ssm.time_step_rank":32,)"
            R"("qwen4exp.attention.indexer.key_length":128,"qwen4exp.hyper_connection.low_rank":256,)"
            R"("qwen4exp.expert_count":2,"qwen4exp.expert_used_count":2,)"
            R"("qwen4exp.expert_feed_forward_length":512,"qwen4exp.context_length":4096},)"
            R"("tensors":{"token_embd.weight":{"type":"BF16","type_id":30,"shape":[2048,248320],"bytes":)" +
            std::to_string(embd_bytes) + R"(,"offset":0},)"
            R"("output.weight":{"type":"Q8_0","type_id":8,"shape":[2048,248320],"bytes":)" +
            std::to_string(head_bytes) + R"(,"offset":)" + std::to_string(embd_bytes) + R"(}}})";
        const std::string dense(16, '\0');
        const std::string dense_idx =
            "# align 16 pool 16 tensors 1\n"
            "output.weight 0 0 0 0 0 0 2048 248320 0 0 0 0 0 0 0 0 0 0\n";
        const std::string hc8(16, '\0');
        const std::string exps((size_t) total_exp, '\0');
        std::string lay_ok =
            "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 2, total " +
            std::to_string(total_exp) + ")\n";
        std::string lay_bad = lay_ok;
        for (int l = 0; l < 4; ++l) {
            const std::string hdr = std::to_string(l) + " 14 8 " + std::to_string((uint64_t) l * layer_exp) + " " +
                                    std::to_string(b_q6) + " 14\n";
            lay_ok += hdr + "e " + std::to_string(l) + " 1 12 7 12 " + std::to_string(b_q4) + "\n" +
                      "e " + std::to_string(l) + " 0 14 8 14 " + std::to_string(b_q6) + "\n";
            lay_bad += hdr + "e " + std::to_string(l) + " 0 14 8 14 " + std::to_string(b_q6) + "\n";
        }
        const fs::path ok_p = td / u8"v8_проверка_入口.basalt";
        const fs::path bad_p = td / "v8_bad.basalt";
        const uint64_t gg_bytes = embd_bytes + head_bytes;
        check(write_v2(ok_p, {{"meta", meta, meta.size()}, {"dense", dense, dense.size()},
                              {"dense.index", dense_idx, dense_idx.size()}, {"hc8", hc8, hc8.size()},
                              {"experts", exps, exps.size()}, {"experts.layout", lay_ok, lay_ok.size()},
                              {"gguf", "", gg_bytes}}),
              "write sparse synthetic v8 pack under a Unicode path");
        check(write_v2(bad_p, {{"meta", meta, meta.size()}, {"dense", dense, dense.size()},
                               {"dense.index", dense_idx, dense_idx.size()}, {"hc8", hc8, hc8.size()},
                               {"experts", exps, exps.size()}, {"experts.layout", lay_bad, lay_bad.size()},
                               {"gguf", "", gg_bytes}}),
              "write sparse synthetic v8_bad.basalt");
        const auto ok_res = models::check_pack(test::utf8(ok_p));
        const auto bad_res = models::check_pack(test::utf8(bad_p));
        check(ok_res.code.empty() && ok_res.single_gpu,
              ("builtin::check_pack accepts valid v8 mixed-quant pack: " + ok_res.error).c_str());
        check(!bad_res.code.empty(),
              "builtin::check_pack rejects v8 pack missing an expert line");
        // Verify qwen4exp describe_meta/check_pack reads n_vocab from token_embd.weight instead of hardcoding 248320.
        const uint64_t small_v = 128;
        const uint64_t s_embd = 2048ull * small_v * 2ull;
        const uint64_t s_head = (2048ull / 32ull) * 34ull * small_v;
        const std::string s_meta =
            R"({"format":"basalt","name":"v8-custom-vocab","gguf_kv":{"general.architecture":"qwen4exp",)"
            R"("qwen4exp.block_count":4,"qwen4exp.embedding_length":2048,"qwen4exp.attention.head_count":16,)"
            R"("qwen4exp.attention.head_count_kv":2,"qwen4exp.ssm.time_step_rank":32,)"
            R"("qwen4exp.attention.indexer.key_length":128,"qwen4exp.hyper_connection.low_rank":256,)"
            R"("qwen4exp.expert_count":2,"qwen4exp.expert_used_count":2,)"
            R"("qwen4exp.expert_feed_forward_length":512,"qwen4exp.context_length":4096},)"
            R"("tensors":{"token_embd.weight":{"type":"BF16","type_id":30,"shape":[2048,128],"bytes":)" +
            std::to_string(s_embd) + R"(,"offset":0},)"
            R"("output.weight":{"type":"Q8_0","type_id":8,"shape":[2048,128],"bytes":)" +
            std::to_string(s_head) + R"(,"offset":)" + std::to_string(s_embd) + R"(}}})";
        const std::string s_dense_idx =
            "# align 16 pool 16 tensors 1\n"
            "output.weight 0 0 0 0 0 0 2048 128 0 0 0 0 0 0 0 0 0 0\n";
        const fs::path custom_p = td / "v8_custom_vocab.basalt";
        check(write_v2(custom_p, {{"meta", s_meta, s_meta.size()}, {"dense", dense, dense.size()},
                                  {"dense.index", s_dense_idx, s_dense_idx.size()}, {"hc8", hc8, hc8.size()},
                                  {"experts", exps, exps.size()}, {"experts.layout", lay_ok, lay_ok.size()},
                                  {"gguf", "", s_embd + s_head}}),
              "write synthetic v8_custom_vocab.basalt");
        const auto custom_res = models::check_pack(test::utf8(custom_p));
        check(custom_res.code.empty() && custom_res.single_gpu,
              ("builtin::check_pack accepts v8 pack with custom n_vocab=128: " + custom_res.error).c_str());
        check(core::gpu_budget_cap(4000, 3000) == 3000 && core::gpu_budget_cap(2000, 3000) == 2000 &&
                  core::gpu_budget_cap(2000, UINT64_MAX) == 2000,
              "gpu_budget_cap enforces minimum of CUDA free and WDDM local budget");
        check(core::gpu_budget_cap(9095, 9095, 8247) == 8247 && core::gpu_budget_cap(1024, 2048, 4096) == 1024 &&
                  core::gpu_budget_cap(4096, 1024, 2048) == 1024 && core::gpu_budget_cap(4096, 2048, 0) == 0,
              "a desktop's physical usage can only reduce placement room, including to zero");
        std::error_code ignored;
        fs::remove_all(td, ignored);
    }
    return failures ? 1 : 0;
}
