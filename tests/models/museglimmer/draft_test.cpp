// tests/models/museglimmer/draft_test.cpp - the DFlash 2 drafter on a pack against a float32 reference of the same
// weights, after "The capital of France is" and its pick (Paris). A block drafted in a shared pass (draft_batch, two
// sessions on the same prompt) offers the path through its candidates: the reference's 15 draft ids exactly, their
// confidences within 0.018, and the same block for both sessions bit for bit. A block drafted alone (draft_begin) offers
// the candidates' best-first tree for a solo window instead: 15 nodes marked by the chance 2, the first the path's first
// draft, and the same tree when drafted again. Needs a Muse Glimmer pack with its drafter (argument or
// BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. The oracle follows PierpaoloPernici's community port (its
// reference's first draft after this anchor).
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/drafter.hpp"

#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

// The chosen child is not first, and a rejected sibling has a child with the very same ID. Force the
// target's pick, not its logits. The fourth history edge must reject, across the attention group boundary.
void check_hybrid(model::ModelSession& s, int vocab, std::vector<float>& ref) {
    auto* source = dynamic_cast<model::TreeDraftSession*>(&s);
    if (!source || !source->draft_proposal()) {
        check(false, "the drafter exposes a typed session proposal");
        return;
    }
    constexpr int32_t anchor = 13796, chosen = 373;
    const int32_t lead[] = {954, 7963, 323, 11698, anchor};
    std::vector<int32_t> doc(std::begin(lead), std::end(lead));
    doc.insert(doc.end(), 18, chosen);
    doc.insert(doc.end(), 16, 290);
    doc.insert(doc.end(), std::begin(lead), std::end(lead));
    const int pos = (int) doc.size() - 1;
    model::DecodeRequest prefix;
    prefix.tokens = doc.data();
    prefix.n_tokens = pos;
    need(s.decode_window(prefix), "read the hybrid's causal prefix");
    spec::SuffixDrafter history(3, 64);
    history.append(doc.data(), doc.size());
    spec::DraftPolicy policy(32, .03, false, 0, spec::DraftPolicy::Cost::Streamed);
    int32_t ids[32] = {anchor}, out[32]{};
    float conf[32]{};
    int n = 0;
    need(s.draft_begin(anchor, pos, 31), "start the hybrid's block");
    need(s.draft_end(ids + 1, conf, 31, n, {}), "read the hybrid's block");
    auto& tr = *source->draft_proposal();
    if (!tr.tree() || tr.pos != pos || tr.tokens[0] != anchor) {
        check(false, "the hybrid starts on the committed anchor");
        return;
    }
    tr.n_nodes = tr.neural_nodes = tr.max_path = 1;
    tr.append(0, 323, .1f);
    tr.append(1, chosen, 1.f);
    tr.append(0, chosen, .9f);
    for (int depth = 2; depth <= 15; ++depth) tr.append(tr.n_nodes - 1, chosen, 1.f);
    n = tr.n_nodes - 1;
    std::copy_n(tr.tokens + 1, n, ids + 1);
    if (!policy.graft(tr, history, ids + 1, conf, n, 32) || n != 31 || tr.depth[31] != 29) {
        check(false, "an indexed history tail extends the second branch beyond 15 neural positions");
        return;
    }
    std::vector<float> bias((size_t) vocab, -std::numeric_limits<float>::infinity());
    bias[chosen] = 0;
    need(s.set_logit_bias(bias.data()), "force repeated picks");
    int accepted = -1;
    model::DecodeRequest r;
    r.pos = pos, r.tokens = ids, r.n_tokens = n + 1, r.row_tokens = out, r.tree_accepted = &accepted;
    need(s.decode_window(r), "verify a deterministic hybrid tree");
    need(s.set_logit_bias(nullptr), "release forced picks");
    if (accepted != 18 || !std::all_of(out, out + 19, [](int32_t id) { return id == chosen; })) {
        check(false, "sampler keeps the chosen branch then rejects the fourth lookup edge");
        return;
    }
    const int kept = accepted + 1;
    for (int i = 0; i < kept; ++i) need(s.copy_logits(i, ref.data() + (size_t) i * vocab), "read hybrid path");
    r = {};
    r.pos = pos + kept, r.tokens = out + accepted, r.n_tokens = 1;
    int32_t bonus = -1;
    r.next_token = &bonus;
    need(s.decode_window(r), "verify the first token after rejection");
    need(s.copy_logits(0, ref.data() + (size_t) kept * vocab), "read the next logits");
    const auto next_tree = [&] {
        int32_t candidates[31];
        int k = 0;
        need(s.draft_begin(bonus, pos + kept + 1, 31), "draft after history rejection");
        need(s.draft_end(candidates, conf, 31, k, {}), "read drafts after history rejection");
        return *source->draft_proposal();
    };
    const auto branch = next_tree();
    std::copy_n(out, kept, ids + 1);
    r = {};
    r.pos = pos, r.tokens = ids, r.n_tokens = kept + 1, r.row_tokens = out;
    need(s.decode_window(r), "replay just the compacted branch linearly");
    bool exact = out[kept] == bonus;
    for (int i = 0; i <= kept; ++i) {
        need(s.copy_logits(i, bias.data()), "read linear path");
        exact &= !std::memcmp(bias.data(), ref.data() + (size_t) i * vocab, (size_t) vocab * sizeof(float));
    }
    check(exact, "all hybrid path logits and first post-rejection logits equal the linear target");
    const auto replay = next_tree();
    check(branch.tree() && branch.n_nodes == replay.n_nodes && replay.matches(branch.pos, branch.tokens, branch.n_nodes) &&
              std::equal(branch.parent, branch.parent + branch.n_nodes, replay.parent) &&
              std::equal(branch.edge_p, branch.edge_p + branch.n_nodes, replay.edge_p),
          "the next neural block sees only compacted target taps, never a rejected sibling");
}

// With the same causal prefix each row must have exactly the same logits in either width, across the attention groups.
void check_lookup(model::ModelAdapter& adapter, model::LoadRequest req, bool stq) {
    namespace mg = models::museglimmer;
    req.sessions = 1;
    req.kv = "int8";
    if (stq) req.spec = mg::kTreeNodes;
    model::Started solo;
    need(adapter.start(req, solo), "start solo");
    model::ModelSession& s = *solo.sessions.front();
    need(s.prepare(), "prepare solo");
    for (int pos = 0; pos < 256; pos += 16) {
        const int limit = s.window_limit(pos);
        need(s.kv_back(pos + 16), "back one neural block");
        check(s.window_limit(pos) == limit, "backing a neural block leaves the lookup decision unchanged");
    }
    const auto& loaded = static_cast<const mg::MuseGlimmerModel&>(*solo.model);
    check(s.max_window() == req.spec && s.max_neural_path() == loaded.drafter().g.block && s.max_neural_path() == mg::kRows,
          "verify capacity does not change the trained DFlash block");
    if (loaded.host_selector_bytes()) {
        uint64_t host = 0;
        for (const auto* table : {loaded.drafter().pred, loaded.drafter().succ}) {
            cudaPointerAttributes attrs{};
            check(cudaPointerGetAttributes(&attrs, table) == cudaSuccess, "selector address is CUDA accessible");
            if (attrs.type == cudaMemoryTypeHost) {
                const auto elements = (uint64_t) loaded.geo().n_vocab * loaded.drafter().g.rank;
                host += loaded.drafter().q4_selector ? elements / 32 * 18 : elements * 2;
            }
        }
        check(loaded.host_selector_bytes() == host, "only the mapped selector's stored payload is charged to host RAM");
    }
    const int vocab = loaded.geo().n_vocab;
    std::vector<float> ref((size_t) vocab * 64), row(vocab);
    int32_t tokens[64], picks[64];
    for (int i = 0; i < 64; ++i) tokens[i] = 1 + (i * 3967) % vocab;
    const auto read = [&](int pos, int n) {
        model::DecodeRequest r;
        r.tokens = tokens + pos, r.n_tokens = n, r.pos = pos, r.row_tokens = picks + pos;
        need(s.decode_window(r), "verify lookup");
    };
    for (int pos = 0; pos < 64; pos += 16) {
        read(pos, 16);
        for (int i = 0; i < 16; ++i) need(s.copy_logits(i, ref.data() + (size_t) (pos + i) * vocab), "copy block logits");
    }
    if (loaded.geo().draft.atx) {
        check(loaded.drafter().q4_selector && s.max_verify_window() == mg::kRows, "ATX keeps packed selectors and trained block width");
        for (int n : {1, 2, 4, 7, 8, 9, 15, 16}) {
            read(0, n);
            for (int i = 0; i < n; ++i) {
                need(s.copy_logits(i, row.data()), "copy prefix logits");
                check(!std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)),
                      "ATX target does not depend on rejected suffix rows");
            }
        }
        return;
    }
    const int widths[] = {17, 31, 32, 33, 48, 63, 64, 64};
    for (int n : widths) {
        if (stq && n > mg::kTreeNodes) break;
        const auto before = loaded.streamer().stats().passes;
        read(0, n);
        if (loaded.streamer().active())
            check(loaded.streamer().stats().passes == before + 1, "one DMA pass covers every row of a wide lookup");
        bool exact = true;
        for (int i = 0; i < n; ++i) {
            need(s.copy_logits(i, row.data()), "copy lookup logits");
            exact &= std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float)) == 0;
        }
        check(exact, "every logit matches the regular blocks at lookup width " + std::to_string(n));
    }
    if (stq) {
        // Compare a real branched tree to a linear replay of its accepted path, including
        // every logit and the next position. A rejected sister cell must never survive.
        read(0, 16);
        int32_t tree[mg::kTreeNodes] = {picks[15]}, out[mg::kTreeNodes] = {};
        float chances[mg::kTreeNodes] = {};
        int n = 0;
        need(s.draft_begin(tree[0], 16, mg::kTreeNodes - 1), "wider draft");
        need(s.draft_end(tree + 1, chances, mg::kTreeNodes - 1, n, {}), "wider draft end");
        check(n == mg::kTreeNodes - 1, "a wider target can check alternatives beyond the first block");
        int accepted = -1;
        model::DecodeRequest r;
        r.tokens = tree, r.n_tokens = n + 1, r.pos = 16, r.row_tokens = out, r.tree_accepted = &accepted;
        const auto before = loaded.streamer().stats().passes;
        need(s.decode_window(r), "wide tree");
        check(accepted >= 0 && accepted < mg::kRows, "a tree compacts a path bounded by the trained depth");
        if (loaded.streamer().active()) check(loaded.streamer().stats().passes == before + 1, "wide tree takes one pass");
        if (accepted < 0 || accepted >= mg::kRows) return;
        for (int i = 0; i <= accepted; ++i)
            need(s.copy_logits(i, ref.data() + (size_t) i * vocab), "copy path logits");
        const int next = 16 + accepted + 1;
        tokens[next] = out[accepted];
        read(next, 1);
        need(s.copy_logits(0, ref.data() + (size_t) (accepted + 1) * vocab), "copy next logits");
        tokens[16] = tree[0];
        std::copy(out, out + accepted + 1, tokens + 17);
        read(16, accepted + 2);
        bool exact = true;
        for (int i = 0; i <= accepted + 1; ++i) {
            need(s.copy_logits(i, row.data()), "read replay logits");
            exact &= !std::memcmp(row.data(), ref.data() + (size_t) i * vocab, row.size() * sizeof(float));
        }
        check(exact, "wide tree and post-rejection logits match the linear target bit for bit");
        check_hybrid(s, vocab, ref);
        // A short remaining suffix permits a partial tree, not writes past the final cell.
        const int near_end = (int) req.max_context - 17;
        std::vector<int32_t> prefix(near_end - 1, 954);
        model::PrefillRequest pre;
        pre.tokens = prefix.data(), pre.n_tokens = near_end - 1, pre.total_tokens = near_end - 1;
        need(s.prefill_chunk(pre), "fill the context before a partial tree");
        r = {};
        r.pos = near_end - 1, r.n_tokens = 1, r.tokens = tokens, r.next_token = &tree[0];
        need(s.decode_window(r), "last block anchor");
        need(s.draft_begin(tree[0], near_end, mg::kTreeNodes - 1), "partial draft");
        need(s.draft_end(tree + 1, chances, mg::kTreeNodes - 1, n, {}), "partial draft end");
        check(n == 16, "a 17-row remaining context caps the wider tree");
        r = {};
        r.pos = near_end, r.n_tokens = n + 1, r.tokens = tree, r.row_tokens = out, r.tree_accepted = &accepted;
        need(s.decode_window(r), "partial tree at capacity");
        ++r.n_tokens;
        check(s.decode_window(r).status == model::Status::Refused, "one more row cannot overwrite the ring past capacity");
        // Vary the penalty history, including a shrink after allocation growth.
        std::vector<int32_t> history((size_t) mg::kTreeNodes * 29, 1);
        r = {};
        r.pos = 0, r.n_tokens = mg::kTreeNodes, r.tokens = tokens, r.row_tokens = out, r.history = history.data();
        for (int len : {3, 29, 7}) {
            r.history_len = len;
            need(s.decode_window(r), "wide penalty history");
            need(s.copy_logits(0, row.data()), "history first logit row");
            check(std::isfinite(row.front()) && out[0] == picks[0], "a history resize keeps the unpenalized first pick");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    bool own_rounding = false, stq = false, atx = false;
    {
        models::museglimmer::Pack pk;
        std::string perr;
        if (models::museglimmer::open_pack(pack, pk, perr)) {
            atx = pk.geo.draft.atx;
            own_rounding = pk.has_stq || pk.mx8 || atx;
            stq = pk.has_stq && !pk.mx8 && !pk.geo.native;
        }
    }
    {
        program::CommonOptions o;
        o.model = pack;
        o.spec_given = true;
        o.spec = 16;
        if (a->finish_flags(o)) return 1;
        if (a->planned_spec(o) == 0) {
            std::printf("skip: %s carries no drafter\n", pack.c_str());
            return 77;
        }
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 2;
    req.draft = true;
    req.spec = 16;
    req.vram_reserve_given = true;
    req.vram_reserve_mib = 1024;
    if (!own_rounding || stq || atx) check_lookup(*a, req, stq);
    model::Started started;
    need(a->start(req, started), "start");
    check(started.sessions.size() == 2, "two sessions start");
    model::ModelSession* ss[2] = {started.sessions[0].get(), started.sessions[1].get()};
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    int32_t next[2] = {-1, -1};
    for (int k = 0; k < 2; ++k) {
        need(ss[k]->prepare(), "prepare");
        need(ss[k]->kv_back(256), "kv_back");
        model::DecodeRequest r;
        r.tokens = prompt, r.n_tokens = 5, r.pos = 0, r.next_token = &next[k];
        need(ss[k]->decode_window(r), "decode");
    }
    check(next[0] == 13796 && next[1] == 13796, "the prompt's last row picks 13796 (Paris)");
    const int32_t want_ids[15] = {26, 589, 3168, 373, 702, 1574, 954, 6996, 323, 290, 6996, 373, 310, 290, 3721};
    const float want_conf[15] = {0.359553f, 0.236964f, 0.736939f, 0.376204f, 0.388987f, 0.524322f, 0.934370f, 0.925524f,
                                 0.533260f, 0.912279f, 0.541244f, 0.341303f, 0.300127f, 0.447202f, 0.380739f};
    // the path: both sessions' blocks in one shared pass
    int32_t ids[2][16] = {};
    float conf[2][16] = {};
    int n[2] = {};
    const int64_t pos[2] = {5, 5};
    const int want_n[2] = {15, 15};
    need(ss[0]->draft_batch(ss, next, pos, want_n, 2), "draft_batch");
    for (int k = 0; k < 2; ++k) need(ss[k]->draft_end(ids[k], conf[k], 15, n[k], {}), "draft_end");
    check(n[0] == 15, "the shared pass offers 15 drafts");
    if (!own_rounding) {
        bool ids_ok = n[0] == 15;
        double max_d = 0;
        for (int i = 0; i < n[0]; ++i) {
            ids_ok = ids_ok && ids[0][i] == want_ids[i];
            max_d = std::max(max_d, (double) std::fabs(conf[0][i] - want_conf[i]));
            std::printf("  %2d: %6d %.4f  (reference %6d %.4f)\n", i, ids[0][i], conf[0][i], want_ids[i], want_conf[i]);
        }
        check(ids_ok, "the path's draft ids are the reference's");
        std::printf("confidences: max abs difference %.4g\n", max_d);
        check(max_d < 0.018, "the path's confidences are within 0.018 of the reference's");
    } else {
        bool valid_stq = n[0] == 15;
        for (int i = 0; i < n[0]; ++i)
            valid_stq = valid_stq && ids[0][i] >= 0 && std::isfinite(conf[0][i]) && conf[0][i] >= 0.f && conf[0][i] <= 1.f;
        check(valid_stq, "an STQ or 8-bit pack's drafter offers 15 valid draft ids and finite confidences");
    }
    check(n[1] == n[0] && std::memcmp(ids[0], ids[1], sizeof ids[0]) == 0 && std::memcmp(conf[0], conf[1], sizeof conf[0]) == 0,
          "both sessions' paths are the same bit for bit");
    if (atx) {
        int32_t solo[16] = {};
        float probabilities[16] = {};
        int offered = 0;
        need(ss[0]->draft_begin(next[0], 5, 15), "ATX solo block");
        need(ss[0]->draft_end(solo, probabilities, 15, offered, {}), "ATX linear proposal");
        check(offered == n[0] && std::memcmp(solo, ids[0], sizeof solo) == 0 &&
                  std::memcmp(probabilities, conf[0], sizeof probabilities) == 0,
              "ATX proposal and confidences match the corresponding batch without an extra tree");
        return g_failures ? 1 : 0;
    }
    // the tree: one session's block alone, twice
    int32_t tids[2][16] = {};
    float tconf[2][16] = {};
    int tn[2] = {};
    auto* source = dynamic_cast<model::TreeDraftSession*>(ss[0]);
    uint64_t generation = 0;
    for (int k = 0; k < 2; ++k) {
        need(ss[0]->draft_begin(next[0], 5, 15), "draft_begin");
        need(ss[0]->draft_end(tids[k], tconf[k], 15, tn[k], {}), "draft_end");
        const auto* tr = source ? source->draft_proposal() : nullptr;
        bool valid = tr && tr->tree() && tr->generation != generation && tr->pos == 5 && tr->n_nodes == tn[k] + 1 &&
                     tr->tokens[0] == next[0] && tr->max_path <= tr->trained_path && tr->mask[0] == 1;
        for (int i = 1; valid && i <= tn[k]; ++i) {
            const int p = tr->parent[i];
            valid = p >= 0 && p < i && tr->tokens[i] == tids[k][i - 1] && tr->depth[i] == tr->depth[p] + 1 &&
                    tr->mask[i] == (tr->mask[p] | (1u << i)) && tr->edge_p[i] >= 0 && tr->edge_p[i] <= 1;
        }
        check(valid, "typed edges are actual probabilities and belong to this launch");
        if (tr) generation = tr->generation;
    }
    bool marked = tn[0] == 15;
    for (int i = 0; i < tn[0]; ++i) marked = marked && tconf[0][i] == 2.0f;
    std::printf("  tree: %d nodes after the root, first %d\n", tn[0], tids[0][0]);
    check(marked, "a lone block offers 15 tree nodes, each marked by the chance 2");
    check(tn[0] > 0 && tids[0][0] == (own_rounding ? ids[0][0] : want_ids[0]), "the tree's first node is the path's first draft");
    check(tn[1] == tn[0] && std::memcmp(tids[0], tids[1], sizeof tids[0]) == 0, "the same anchor drafts the same tree bit for bit");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
