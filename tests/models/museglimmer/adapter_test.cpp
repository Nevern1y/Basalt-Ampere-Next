// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/exl3_placement.hpp"
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/session_internal.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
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
    {
        mg::Geometry g;
        g.native = true;
        g.n_embd = 6656; g.n_ff = 19968; g.n_vocab = 202048;
        g.n_head = 32; g.n_kv = 2; g.hd = 128;
        g.n_layers = 2; g.swa = {false, false};
        for (int format : {0, 1, 2}) {
            g.exl3 = format == 0;
            g.atx = g.atx_only = format == 1;
            for (bool draft : {false, true}) {
                if (draft) g.draft = {g.atx, 5, 16, 201818, 32, 8, 128, g.n_ff, 2048, 2, 16, 256, 16, 1e-5f, 5e5f, {1,13,25,37,49}};
                else g.draft = {};
                for (int rows : {16, 17, 29, 30, 31, 32, 33, 64}) {
                    size_t floats, tickets;
                    mg::window_workspace(g, rows, draft, floats, tickets, false);
                    const size_t rotated = g.exl3 && rows <= 16 ? 6656 : format == 2 ? 6656 + 208 * 9 : 3328;
                    const size_t end = rows * (2 * 19968 + rotated);
                    check(end <= floats, "native gate/up + input must fit the full batch, not only its first segment");
                    if (!draft && rows == 64) check(floats == end, "64-row workspace is sized in floats, not bytes");
                }
            }
            check((mg::beside_rows(g, false) > mg::kChunk) == g.exl3, "shared token staging forbids prompt/decode overlap");
            check(mg::beside_rows(g, true) > mg::kChunk, "DMA ring cannot serve two concurrent launches");
        }
        check(mg::prompt_plane_bytes(g, 32768, 0) == 16u << 20, "native host staging plane holds one FP16 context");
        check(!mg::prompt_aliases_two(g, 32768, mg::KvType::F16), "K1 must not alias V0");
        check(mg::prompt_aliases_two(g, 32768, mg::KvType::I8), "I8 reserves the two-slot minimum");
        for (int n : {16383, 16384, 32767}) {
            check(mg::host_dma_prefix(n) == (n < 16384 ? 0 : 16384), "prefix crosses a physical DMA tile");
            check(!mg::prompt_aliases_two(g, n, mg::KvType::F16), "an aligned second plane must fit in full");
        }
        g.swa[0] = true;
        check(mg::global_layers(g) == 1 && !mg::prompt_aliases_two(g, 32768, mg::KvType::F16), "one host layer cannot enlarge a plane");
        for (const auto kv : {mg::KvType::Hybrid4, mg::KvType::Hybrid7V6}) {
            const auto cfg = mg::journal_config(g, kv, 8192);
            check(cfg.slot(128) == cfg.slot(4736) && cfg.groups(4351) == 0, "first native seal wraps the old prefix");
            check(cfg.checkpoint_lag() == 256 && cfg.retains(4352, 4608) && !cfg.retains(4352, 4864),
                  "reject an overwritten checkpoint even when no sealed page exists");
            for (int pos = 128; pos <= 8192; ++pos)
                check(cfg.retains(pos, pos + cfg.checkpoint_lag()), "advertised lag must preserve all recent slots");
        }
        g.journal_resident = 4096;
        check(mg::journal_config(g, mg::KvType::Hybrid4LSA, 32768).checkpoint_lag() == 0, "tiered history has no snapshot lag");
    }
    {
        kernels::DraftTree tree{};
        for (int i = 1; i < 16; ++i) tree.parent[i] = i - 1, tree.edge_p[i] = .5f;
        check(mg::exl3_tree_rows(tree, 16) == 8, "weak paths drop only the second MMA group");
        check(mg::exl3_tree_rows(tree, 15) == 15, "do not truncate an already bounded tree");
        for (int i = 1; i < 16; ++i) tree.edge_p[i] = 1.f;
        check(mg::exl3_tree_rows(tree, 16) == 16, "certain chain uses both groups");
        tree.parent[10] = 10;
        check(mg::exl3_tree_rows(tree, 16) == 1, "cyclic candidate tree cannot verify a draft");
    }
    {
        mg::Pack p;
        auto& g = p.geo;
        g.exl3 = g.native = true;
        g.n_embd = 256;
        g.n_vocab = 300;
        auto& emb = p.tensors["token_embd.weight"];
        emb.type = 30;
        emb.shape = {256, 300};
        emb.bytes = 256 * 300 * 2;
        auto& head = p.tensors["output.weight"];
        head.type = 165;
        head.shape = emb.shape;
        head.bytes = 256 * 384 * 5 / 16 + 2 * (256 + 384);
        auto& norm = p.tensors["output_norm.weight"];
        norm.type = 0;
        norm.shape = {256};
        norm.bytes = 4 * 256;
        std::string err;
        check(mg::text_table(p, err), "EXL3 head pads payload, not logical vocabulary");
        --head.bytes;
        check(!mg::text_table(p, err), "truncated EXL3 head rejected");
        ++head.bytes;
        emb.type = 1;
        check(!mg::text_table(p, err), "wrong mmap element type rejected");
    }
    {
        // At K2=3, 6656 x 19968 has 53248 bytes of scales but only 39936 bytes
        // per row pair. A second synthetic page catches a write past those scales.
        constexpr int k = 6656, n = 19968, inputs = k / 16, pairs = n / 32;
        constexpr size_t tile = 32 * 3, pair = tile * inputs, payload = pairs * pair;
        constexpr size_t bytes = mg::exl3_bytes(163, k, n);
        static_assert(bytes > payload + pair);
        std::vector<uint8_t> file(bytes + pair, 0xa3), out(bytes + pair, 0x7b);
        for (int j = 0; j < inputs; ++j) file[(j * pairs + pairs - 1) * tile] = uint8_t(j);
        std::fill(file.begin() + payload, file.begin() + bytes, 0x8e);
        const size_t cut = (pairs - 1) * pair;
        check(mg::exl3_pack_prefix(out.data(), file.data(), cut, tile, inputs, pairs) == pairs - 1 &&
              out[cut - 1] == 0xa3 && out[cut] == 0x7b, "a partial upload stops at the resident boundary");
        check(mg::exl3_pack_prefix(out.data(), file.data(), bytes, tile, inputs, pairs) == pairs &&
              out[cut + tile] == 4 && out[cut + inputs / 4 * tile] == 1 &&
              !std::memcmp(out.data() + payload, file.data() + payload, bytes - payload) && out[bytes] == 0x7b,
              "a full gate upload never treats the two scale vectors as a row pair");
    }
    {
        // Input tile 4 follows 0, not 1, in warp 0's paired row. Make both
        // the pair and byte index observable to catch a transpose of either axis.
        uint8_t file[8 * 3 * 2], pair[8 * 2];
        for (size_t i = 0; i < sizeof file; ++i) file[i] = (uint8_t) i;
        mg::exl3_pack_pair(pair, file, 2, 8, 3, 2);
        const uint8_t expected[] = {4, 5, 28, 29, 10, 11, 34, 35, 16, 17, 40, 41, 22, 23, 46, 47};
        check(!std::memcmp(pair, expected, sizeof expected), "streamed tile order matches the resident kernel");
    }
    {
        constexpr uint64_t mib = 1ull << 20;
        std::vector<core::DenseTensorDesc> desc;
        std::vector<mg::Exl3Transfer> down;
        uint64_t total = 0;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint64_t pair = (3 + i % 2) * 32768;
            const uint64_t bytes = pair * 128 + 32768;
            desc.push_back({i, bytes, 0, 1, false, false, true});
            down.push_back({i, pair, 128});
            total += bytes;
        }
        core::DenseOffloadBudget budget;
        budget.host_budget = total;
        budget.vram_free = total - 6 * mib;
        std::vector<std::pair<uint32_t, uint64_t>> prefixes;
        auto plan = mg::exl3_layout(desc, down, budget, prefixes);
        check(plan.fits && plan.ring_slots == 2 && plan.vram_weights_bytes + plan.ring_vram_bytes <= budget.vram_free,
              "mixed EXL3 prefixes include the double-buffered DMA charge");
        uint64_t streamed = 0;
        for (auto [id, n] : prefixes) {
            check(n && n < desc[id].bytes && !(n % down[id].pair), "only whole pairs cross PCIe");
            streamed += n;
        }
        check(streamed && streamed + plan.arena_bytes == total, "each suffix retains both scale vectors");
        budget.host_budget = mib;
        check(!mg::exl3_layout(desc, down, budget, prefixes).fits && prefixes.empty(), "reject incomplete host homes");
    }
    {
        constexpr uint64_t mib = 1ull << 20, cap = 9400 * mib, charge = 6850 * mib;
        check(!mg::contracted_cap(cap, charge, cap - charge), "unchanged local budget cannot cause a second load");
        check(mg::contracted_cap(cap, charge, cap - charge - 700 * mib) == cap - 700 * mib,
              "returning the original allocations must not recover a 700 MiB desktop contraction");
        check(!mg::contracted_cap(cap, cap + 1, 0), "overcharged counter cannot wrap into a larger cap");
    }
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;
    check(std::strcmp(a->arch(), mg::kArch) == 0, "the adapter answers for museglimmer");
    check(std::strcmp(a->pretokenizer().name, "museglimmer") == 0 && a->pretokenizer().ignore_merges,
          "its own split, ignoring merges as the release's tokenizer.json sets it");
    const program::GpuModes m = a->gpu_modes();
    check(m.peer == 0 && m.split == 8 && m.tensor == 0 && m.split_main_first, "a split over up to 8 cards, the main card first");
    const model::KvFormats kf = a->kv_formats();
    check(model::kv_accepts(kf, "compressed") && model::kv_accepts(kf, "hybrid-kvarn7v6") && std::strcmp(kf[0].name, "fp16") == 0 && std::strcmp(kf[1].name, "fp8") == 0 &&
              std::strcmp(kf[2].name, "int8") == 0 && std::strcmp(kf[3].name, "nvfp4") == 0 &&
              std::strcmp(kf[4].name, "zha") == 0,
          "fp16 by default, fp8, int8, nvfp4 or the experimental zha on --kv");
    const model::TokenNames token_names = a->token_names();
    check(token_names.eos.size() == 2 && token_names.eos[0] == "<|eot|>" && token_names.eos[1] == "<|end_of_text|>", "a reply ends on <|eot|>, not <|eom|>");
    check(token_names.turn == "<|start|>" && token_names.reply_role == "assistant" && token_names.system_role == "system", "the Atem turn and roles");
    check(token_names.image_pad == "<|patch|>" && token_names.video_pad == "<|video|>", "the media placeholders");
    const program::grammar::ToolForm tf = a->tool_form();
    check(tf.trigger == "<atem:function_calls>" &&
              tf.trigger_pattern == "<\\|message\\|>\\n?(<atem:function_calls>)" &&
              tf.text_end == "</atem:parameter>",
          "the Atem call form names its trigger, anchored trigger pattern and raw-value close");
    check(tf.call_head == " to=" && tf.call_join == "<|eom|><|start|>assistant to=" && tf.call_join_end == "<|message|>",
          "a later call is a message of its own, after <|eom|>");
    check(tf.call_start == "<atem" && tf.call_open.starts_with(tf.call_start) && tf.trigger.starts_with(tf.call_start),
          "a call is held from its opening tag's first characters");
    check(tf.think_to == "self", "a message to self holds the thinking");
    check(a->reply_form().answer_header == " to=user<|message|>", "a JSON answer is held from the answer's message on");
    check(a->max_slots() > 1, "slots");
    {
        program::CommonOptions o;   // no pack: no drafter, so a lookup window opens when either lookup is on
        o.spec = 16, o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 16 && a->planned_spec(o) == 16,
              "--spec 16 without a drafter keeps a prompt-lookup window (suffix lookup on by default)");
        program::CommonOptions p;   // --suffix-draft 0 and --ngram-draft 0: no lookup, so --spec off
        p.spec = 16, p.spec_given = true, p.suffix_draft = 0, p.ngram_draft = 0;
        check(!a->finish_flags(p).has_value() && p.spec == 0 && a->planned_spec(p) == 0,
              "--spec 16 without a drafter and both lookups 0 turns off");
        program::CommonOptions n;   // --ngram-draft 24 --spec 8: the n-gram lookup opens the window without --suffix-draft
        n.spec = 8, n.spec_given = true, n.suffix_draft = 0, n.ngram_draft = 24, n.serve = true;
        check(!a->finish_flags(n).has_value() && n.spec == 8 && a->planned_spec(n) == 8,
              "--spec 8 with --ngram-draft 24 and no drafter keeps the lookup window without --suffix-draft");
        program::CommonOptions q;
        q.spec = 1, q.spec_given = true;
        check(!a->finish_flags(q).has_value() && q.spec == 1 && a->planned_spec(q) == 0,
              "--spec 1 stays plain decode");
        o.kv = "nvfp4";
        check(!a->finish_flags(o).has_value() && o.kv == "nvfp4", "--kv nvfp4 is taken");
        program::CommonOptions packed;
        packed.kv = "compressed";
        check(!a->finish_flags(packed) && packed.kv == "hybrid-kvarn7v6" && !packed.lossy.empty(),
              "compressed names the opt-in K7/V6 cache");
        packed.kv = "hybrid-kvarn4-lsa";
        packed.kv_resident = 4097;
        check(a->finish_flags(packed).has_value(), "an LSA quota cannot split a sealed page");
        packed.kv_resident = 4096;
        packed.max_running = 2;
        check(a->finish_flags(packed).has_value(), "two running slots cannot own one LSA directory");
        o.kv = "k8v5";
        check(a->finish_flags(o).has_value(), "an unknown --kv is refused");
        o.kv = "int8", o.spec = 99;
        check(a->finish_flags(o).has_value(), "--spec past the widest window is refused");
    }
    {
        program::CommonOptions d;   // an explicit lookup flag runs lookup-only: the drafter the pack carries is not loaded
        d.spec = 16, d.spec_given = true;
        check(a->loads_drafter(d), "--spec 16 alone keeps the pack's drafter");
        d.ngram_draft = 24;
        check(!a->loads_drafter(d), "--ngram-draft 24 runs lookup-only, no drafter loaded");
        program::CommonOptions d2;
        d2.spec = 16, d2.spec_given = true, d2.suffix_draft_given = true, d2.suffix_draft = 3;
        check(!a->loads_drafter(d2), "--suffix-draft 3 given explicitly runs lookup-only");
        program::CommonOptions d3;
        d3.spec = 16, d3.spec_given = true, d3.suffix_draft_given = true, d3.suffix_draft = 0;
        check(a->loads_drafter(d3), "--suffix-draft 0 keeps the pack's drafter");
    }
    {
        // direct generation has no lookup producer: the lookup-only flags are refused without --serve
        program::CommonOptions g;
        g.spec = 16, g.spec_given = true, g.ngram_draft = 24;
        check(a->finish_flags(g).value_or(0) == 2, "--ngram-draft without --serve is refused");
        program::CommonOptions g2;
        g2.spec = 16, g2.spec_given = true, g2.suffix_draft_given = true, g2.suffix_draft = 3;
        check(a->finish_flags(g2).value_or(0) == 2, "an explicit --suffix-draft without --serve is refused");
        program::CommonOptions g3;
        g3.spec = 16, g3.spec_given = true, g3.ngram_draft = 24, g3.gpu_plan = true;
        check(!a->finish_flags(g3).has_value(), "a --gpu-plan dry run takes the lookup flags without --serve");
        program::CommonOptions g4;
        g4.spec = 16, g4.spec_given = true, g4.ngram_draft = 24, g4.serve = true;
        check(!a->finish_flags(g4).has_value() && g4.spec == 16, "--ngram-draft 24 with --serve is accepted");
    }
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    // single-card placement (shared by plan_memory and live load), host-memory cutoff, failed VRAM query, and split slab accounting
    {
        namespace nvfp4p = basalt::kernels::nvfp4p;
        constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeNvfp4Planes = 45, kTypeStqMin = 192;
        mg::Pack p;
        mg::Geometry& g = p.geo;
        g.n_layers = 4;
        g.n_embd = 6656;
        g.n_vocab = 202048;
        g.n_ff = 19968;
        g.n_head = 32;
        g.n_kv = 4;
        g.hd = 128;
        g.window = 4096;
        g.context_length = 262144;
        g.swa = {true, true, true, false};

        const int64_t E = g.n_embd, Vr = g.vocab_rows();
        const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
        auto add_t = [&](const std::string& name, int type, uint64_t bytes) {
            mg::TensorRef t;
            t.name = name;
            t.type = type;
            t.bytes = bytes;
            p.tensors[name] = t;
        };
        const uint64_t te_bytes = (uint64_t) nvfp4p::bytes(Vr, E);
        add_t("token_embd.weight", kTypeNvfp4Planes, te_bytes);
        add_t("token_embd.scale", kTypeF32, 4);
        add_t("output.weight", kTypeNvfp4Planes, te_bytes);
        add_t("output.scale", kTypeF32, 4);
        add_t("output_norm.weight", kTypeBF16, (uint64_t) E * 2);

        const uint64_t b_qgkv = (uint64_t) nvfp4p::bytes(2 * qd + 2 * kd, E);
        const uint64_t b_o    = (uint64_t) nvfp4p::bytes(E, qd);
        const uint64_t b_gate = (uint64_t) nvfp4p::bytes(g.n_ff, E);
        const uint64_t b_up   = (uint64_t) nvfp4p::bytes(g.n_ff, E);
        const uint64_t b_down = (uint64_t) nvfp4p::bytes(E, g.n_ff);
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            add_t(b + "attn_qgkv.weight", kTypeNvfp4Planes, b_qgkv);
            add_t(b + "attn_qgkv.scale", kTypeF32, 4);
            add_t(b + "attn_output.weight", kTypeNvfp4Planes, b_o);
            add_t(b + "attn_output.scale", kTypeF32, 4);
            add_t(b + "ffn_gate.weight", kTypeNvfp4Planes, b_gate);
            add_t(b + "ffn_gate.scale", kTypeF32, 4);
            add_t(b + "ffn_up.weight", kTypeNvfp4Planes, b_up);
            add_t(b + "ffn_up.scale", kTypeF32, 4);
            add_t(b + "ffn_down.weight", kTypeNvfp4Planes, b_down);
            add_t(b + "ffn_down.scale", kTypeF32, 4);
            add_t(b + "attn_norm.weight", kTypeBF16, (uint64_t) E * 2);
            add_t(b + "post_attention_norm.weight", kTypeBF16, (uint64_t) E * 2);
            add_t(b + "ffn_norm.weight", kTypeBF16, (uint64_t) E * 2);
            add_t(b + "post_ffw_norm.weight", kTypeBF16, (uint64_t) E * 2);
            add_t(b + "ffn_gate.input_scale", kTypeF32, 4);
            add_t(b + "ffn_up.input_scale", kTypeF32, 4);
            add_t(b + "ffn_down.input_scale", kTypeF32, 4);
        }

        mg::LayerSlab slab;
        check(mg::make_layer_slab(p, 0, slab), "all-NVFP4 layer builds a device slab");
        const std::vector<uint64_t> packed_layers = mg::packed_layer_weight_bytes(p);
        check(packed_layers.size() == (size_t) g.n_layers, "packed_layer_weight_bytes has one entry per layer");
        const uint64_t unpacked_proj = core::cuda_malloc_bytes(b_qgkv) + core::cuda_malloc_bytes(b_o) +
                                       core::cuda_malloc_bytes(b_gate) + core::cuda_malloc_bytes(b_up) +
                                       core::cuda_malloc_bytes(b_down);
        const uint64_t packed_proj = core::cuda_malloc_bytes(slab.slab_bytes);
        check(packed_proj < unpacked_proj, "a packed layer slab saves cudaMalloc rounding over five separate matrices");
        const uint64_t layer_misc = 7 * core::cuda_malloc_bytes(4) + 4 * core::cuda_malloc_bytes((uint64_t) E * 4);
        for (int l = 0; l < g.n_layers; ++l) {
            mg::LayerSlab lslab;
            check(mg::make_layer_slab(p, l, lslab) && lslab.slab_bytes == slab.slab_bytes, "all-NVFP4 layer is packable");
            check(packed_layers[(size_t) l] == packed_proj + layer_misc, "packed layer bytes match slab plus scales and norms");
        }

        // split accounting uses packed slab sizes for packable layers
        {
            model::GpuCards cards;
            cards.mode = program::GpuMode::Split;
            for (int c = 0; c < 2; ++c) {
                model::GpuCards::Card card;
                card.device = c;
                card.index = c;
                card.label = "GPU" + std::to_string(c);
                card.free = 16ull << 30;
                cards.cards.push_back(card);
            }
            const int64_t ctx = 8192;
            const model::SplitSpec sp = mg::split_spec_of(p, ctx, mg::KvType::I8, cards, 0, 0, 0);
            check(sp.layer.size() == (size_t) g.n_layers, "split_spec_of sizes every layer");
            for (int l = 0; l < g.n_layers; ++l) {
                const bool ring = g.swa[(size_t) l];
                const uint64_t cell = ((uint64_t) mg::kv_cell_bytes(mg::layer_kv(mg::KvType::I8, ring), g.n_kv, g.hd) + 15) & ~(uint64_t) 15;
                const uint64_t kv_b = 2 * cell * (ring ? (uint64_t) mg::ring_cells(g) : (uint64_t) ctx);
                check(sp.layer[(size_t) l] == packed_layers[(size_t) l] + kv_b,
                      "split_spec_of layer bytes match packed slab weights plus KV cells");
            }
        }

        // single-card placement using precomputed byte budgets (CPU-safe, no CUDA occupancy query):
        // fitting card, tight card on both sides of the pinnable cutoff, known-zero vs unknown pinnable, failed VRAM query
        model::LoadRequest req;
        req.sessions = 1;
        req.draft = false;
        const int64_t want = 8192;
        const uint64_t all_weights = mg::packed_card_weight_bytes(p, req, want);
        const uint64_t embd_vram = core::cuda_malloc_bytes(te_bytes);
        const uint64_t ws_bytes = 512ull << 20;
        const uint64_t res_bytes = 1024ull << 20;
        const uint64_t conv_bytes = 256ull << 20;
        const uint64_t full_need = all_weights + ws_bytes + res_bytes + conv_bytes;

        // The late check measures free VRAM with just the input table and its device scale still to allocate.
        const uint64_t mapped_need = ws_bytes + res_bytes + conv_bytes + core::cuda_malloc_bytes(sizeof(float));
        const uint64_t resident_need = mapped_need + embd_vram;
        const auto spill = [&](uint64_t free) {
            return mg::embedding_spill_fits(te_bytes, ws_bytes + res_bytes + conv_bytes, free, /*has_scale=*/true);
        };
        check(!spill(resident_need) && spill(resident_need - 1), "only spill a table that no longer fits on the card");
        check(spill(mapped_need) && !spill(mapped_need - 1), "a mapped table still needs its device scale");

        const mg::SingleCardPlacement fitting =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, full_need + (1ull << 30), true, 64ull << 30);
        check(!fitting.map_embd_host && fitting.host_embedding == 0 && fitting.gpu_weights == all_weights,
              "fitting card keeps token_embd on GPU");

        const mg::SingleCardPlacement exact_fit =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, full_need, true, te_bytes * 2);
        check(!exact_fit.map_embd_host && exact_fit.host_embedding == 0 && exact_fit.gpu_weights == all_weights,
              "card at exact fit keeps token_embd on GPU");

        const uint64_t tight_vram = full_need - 1;
        const mg::SingleCardPlacement host_at_cutoff =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, te_bytes);
        check(host_at_cutoff.map_embd_host && host_at_cutoff.host_embedding == te_bytes &&
                  host_at_cutoff.gpu_weights == all_weights - embd_vram,
              "tight card at exact host-memory cutoff maps token_embd to host");

        const mg::SingleCardPlacement host_above_cutoff =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, te_bytes + (64ull << 20));
        check(host_above_cutoff.map_embd_host && host_above_cutoff.host_embedding == te_bytes &&
                  host_above_cutoff.gpu_weights == all_weights - embd_vram,
              "tight card above host-memory cutoff maps token_embd to host");

        const mg::SingleCardPlacement host_below_cutoff =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, te_bytes - 1);
        check(!host_below_cutoff.map_embd_host && host_below_cutoff.host_embedding == 0 &&
                  host_below_cutoff.gpu_weights == all_weights,
              "tight card below host-memory cutoff keeps token_embd on GPU");

        const mg::SingleCardPlacement host_known_zero =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, uint64_t{0});
        check(!host_known_zero.map_embd_host && host_known_zero.host_embedding == 0 &&
                  host_known_zero.gpu_weights == all_weights,
              "tight card with known zero pinnable RAM (e.g. CMA) keeps token_embd on GPU");

        const mg::SingleCardPlacement host_unknown =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, tight_vram, true, std::nullopt);
        check(host_unknown.map_embd_host && host_unknown.host_embedding == te_bytes &&
                  host_unknown.gpu_weights == all_weights - embd_vram,
              "tight card with unknown host pinnable budget (nullopt) allows host embedding mapping");

        const mg::SingleCardPlacement vram_failed =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, 0, false, te_bytes * 4);
        check(!vram_failed.map_embd_host && vram_failed.host_embedding == 0 && vram_failed.gpu_weights == all_weights,
              "failed gpu_mem_info query (vram_known=false) does not spill token_embd to host");

        // malformed STQ tensor (wrong section/size) falls back to unpacked per-tensor accounting
        p.tensors["blk.0.ffn_gate.weight"].type = kTypeStqMin;
        mg::LayerSlab bad_slab;
        check(!mg::make_layer_slab(p, 0, bad_slab) && mg::make_layer_slab(p, 1, bad_slab),
              "malformed STQ tensor (section != stq / mismatched size) refuses slab packing");
        check(mg::packed_layer_weight_bytes(p)[0] == unpacked_proj + layer_misc,
              "non-packable layer falls back to per-tensor cudaMalloc accounting");

        // --adapter's rule for an STQ pack: each layer's MLP in one format, the layers and the attention in any
        check(mg::mlp_formats_mixed(p), "an STQ gate beside NVFP4 up and down is a mixed MLP");
        p.tensors["blk.0.ffn_up.weight"].type = kTypeStqMin;
        check(mg::mlp_formats_mixed(p), "an STQ gate and up beside an NVFP4 down is a mixed MLP");
        p.tensors["blk.0.ffn_down.weight"].type = kTypeStqMin;
        check(!mg::mlp_formats_mixed(p), "an all-STQ MLP is not mixed, other layers' NVFP4 ones notwithstanding");
        p.tensors["blk.1.attn_output.weight"].type = kTypeStqMin;
        check(!mg::mlp_formats_mixed(p), "an STQ attention projection does not mix the MLP");

        // valid STQ and mixed NVFP4+STQ layers (W16 and W18 rates) pack into per-layer 4 KiB-aligned slabs
        auto set_stq = [&](const std::string& name, int type_id, int64_t rows, int64_t K) {
            int rate_n = 0;
            check(mg::stq_pair_type(type_id, rate_n), "valid STQ type id");
            auto& t = p.tensors[name];
            t.type = type_id;
            t.section = "stq";
            t.rate_n = rate_n;
            t.bytes = mg::stq_pair_blob_bytes(rows, K, rate_n);
            return t.bytes;
        };
        // Layer 0: NVFP4 attention + W16 STQ MLP (rate n=48 -> 3.00 bpw, type 204)
        const uint64_t l0_gate = set_stq("blk.0.ffn_gate.weight", 204, g.n_ff, E);
        const uint64_t l0_up   = set_stq("blk.0.ffn_up.weight",   204, g.n_ff, E);
        const uint64_t l0_down = set_stq("blk.0.ffn_down.weight", 204, E, g.n_ff);
        mg::LayerSlab mix_slab;
        check(mg::make_layer_slab(p, 0, mix_slab), "mixed NVFP4 attention + STQ MLP layer is slab-packable");
        check((mix_slab.off_o & 4095) == 0 && (mix_slab.off_gate & 4095) == 0 && (mix_slab.off_up & 4095) == 0 &&
                  (mix_slab.off_down & 4095) == 0 && (mix_slab.slab_bytes & 4095) == 0,
              "mixed STQ layer slab offsets and size are 4 KiB aligned");
        check(mix_slab.off_o >= b_qgkv && mix_slab.off_gate - mix_slab.off_o >= b_o &&
                  mix_slab.off_up - mix_slab.off_gate >= l0_gate && mix_slab.off_down - mix_slab.off_up >= l0_up &&
                  mix_slab.slab_bytes - mix_slab.off_down >= l0_down,
              "mixed STQ layer slab regions do not overlap");
        const uint64_t l0_unpacked = core::cuda_malloc_bytes(b_qgkv) + core::cuda_malloc_bytes(b_o) +
                                     core::cuda_malloc_bytes(l0_gate) + core::cuda_malloc_bytes(l0_up) +
                                     core::cuda_malloc_bytes(l0_down);
        check(core::cuda_malloc_bytes(mix_slab.slab_bytes) < l0_unpacked,
              "mixed STQ layer slab saves 2 MiB cudaMalloc rounding");
        check(mg::packed_layer_weight_bytes(p)[0] == core::cuda_malloc_bytes(mix_slab.slab_bytes) + layer_misc,
              "packed_layer_weight_bytes uses packed slab for mixed STQ layer");

        // Layer 1: all-STQ with mixed W16 (n=48, type 204) and W18 (n=56, type 223) rates
        const uint64_t l1_qgkv = set_stq("blk.1.attn_qgkv.weight",   223, 2 * qd + 2 * kd, E);
        const uint64_t l1_o    = set_stq("blk.1.attn_output.weight", 223, E, qd);
        const uint64_t l1_gate = set_stq("blk.1.ffn_gate.weight",    204, g.n_ff, E);
        const uint64_t l1_up   = set_stq("blk.1.ffn_up.weight",      204, g.n_ff, E);
        const uint64_t l1_down = set_stq("blk.1.ffn_down.weight",    204, E, g.n_ff);
        mg::LayerSlab stq_slab;
        check(mg::make_layer_slab(p, 1, stq_slab), "all-STQ W16/W18 layer is slab-packable");
        const uint64_t l1_unpacked = core::cuda_malloc_bytes(l1_qgkv) + core::cuda_malloc_bytes(l1_o) +
                                     core::cuda_malloc_bytes(l1_gate) + core::cuda_malloc_bytes(l1_up) +
                                     core::cuda_malloc_bytes(l1_down);
        check(core::cuda_malloc_bytes(stq_slab.slab_bytes) < l1_unpacked,
              "all-STQ layer slab saves 2 MiB cudaMalloc rounding");
        check(mg::packed_layer_weight_bytes(p)[1] == core::cuda_malloc_bytes(stq_slab.slab_bytes) + layer_misc,
              "packed_layer_weight_bytes uses packed slab for all-STQ layer");

        p.mx8 = true;
        mg::LayerSlab mx_slab;
        check(!mg::make_layer_slab(p, 1, mx_slab), "MXFP8 pack does not use NVFP4/STQ layer slabs");
        const mg::SingleCardPlacement mx8_tight =
            mg::decide_single_card_placement(p, all_weights, ws_bytes, res_bytes, conv_bytes, 1, true, te_bytes * 4);
        check(!mx8_tight.map_embd_host && mx8_tight.host_embedding == 0,
              "an MXFP8 pack cannot map a mismatched NVFP4 token_embd");
    }
    if (!pack.empty()) {
        mg::Pack real;
        std::string load_error;
        if (!mg::open_pack(pack, real, load_error)) {
            std::printf("FAIL: %s\n", load_error.c_str());
            return 1;
        }
        if (!real.mx8) {
            uint64_t separate = 0, packed = 0;
            for (int l = 0; l < real.geo.n_layers; ++l) {
                mg::LayerSlab slab;
                if (!mg::make_layer_slab(real, l, slab)) {
                    std::printf("FAIL: cannot pack layer %d\n", l);
                    return 1;
                }
                const uint64_t offsets[] = {slab.off_qgkv, slab.off_o, slab.off_gate, slab.off_up, slab.off_down, slab.slab_bytes};
                const char* names[] = {"attn_qgkv", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
                for (int j = 0; j < 5; ++j) {
                    const auto* t = real.find("blk." + std::to_string(l) + "." + names[j] + ".weight");
                    check(t && offsets[j] % 4096 == 0 && offsets[j] + t->bytes <= offsets[j + 1],
                          "each real projection fits its aligned slab slice");
                    if (t) separate += core::cuda_malloc_bytes(t->bytes);
                }
                packed += core::cuda_malloc_bytes(slab.slab_bytes);
            }
            std::printf("%d layers, rounded projection bytes: %llu separate, %llu packed\n", real.geo.n_layers,
                        (unsigned long long) separate, (unsigned long long) packed);
        }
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
            check(!a->finish_flags(o).has_value() && o.spec == block && a->planned_spec(o) == block,
                  "a pack with the drafter runs windows of its block (16) by default, one without plain decode");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
