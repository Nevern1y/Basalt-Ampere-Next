// tests/models/museglimmer/kv_state_test.cpp - a session's KV through a conversation checkpoint after the prompt has
// wrapped the window layers' rings, at --kv int8, fp16 and nvfp4: the drafter still offers its block on the wrapped cache, the
// saved state is running_bytes() long, restored it saves to the same bytes and decodes the same greedy tokens; filled to
// within 12 positions of the context end, fewer than a drafter block, the drafter offers nothing and the last positions
// still decode. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either; the
// drafter's checks need a pack that carries it. The cases follow PierpaoloPernici's community port (its kv_state_test).
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/phase_budget.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

std::vector<int32_t> greedy(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos + i, r.next_token = &next;
        need(s.decode_window(r), "decode");
        out.push_back(next);
        tok = next;
    }
    return out;
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs), "running_state");
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}

int32_t token_at(int64_t i) { return 1000 + (int32_t) ((i * 7919) % 100000); }

void run(const std::string& pack, const char* kv, bool drafter, bool atx_int8 = false) {
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    const bool hybrid = std::string(kv).starts_with("hybrid-");
    const bool tiered = std::string(kv) == "hybrid-kvarn4-lsa";
    const int kContext = tiered ? 16384 : 8192, kPrompt = tiered ? 12410 : 6600;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = kv;
    req.kv_resident = tiered ? 4096 : 0;
    req.atx_int8 = atx_int8;
    req.draft = drafter;
    req.spec = drafter ? 16 : 0;
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    const auto& loaded = static_cast<const models::museglimmer::MuseGlimmerModel&>(*started.model);
    const auto& tier = loaded.kv_pool().pool;
    check(loaded.card_spare() == (uint64_t(platform::gpu_memory_pages() ? 384 : 256) << 20),
          "default Dense reserve survives placement on every KV format");
    if (loaded.streamer().active()) {
        const auto before = greedy(s, 954, 0, 1);
        const auto free = loaded.kv_pool().pool.free();
        // Replay the observed desktop growth against real cached projections, without
        // allocating a competing CUDA context or dipping into the desktop reserve.
        auto& dma = loaded.streamer();
        const auto initial = dma.loan_bytes();
        if (loaded.geo().atx_only && !loaded.graph_bytes()) {
            const auto scratch = models::museglimmer::PromptPath::bytes(loaded.geo(), drafter, loaded.pack().has_stq,
                models::museglimmer::prompt_stage_cells(loaded.geo(), loaded.kv_type(), kContext), loaded.pack().mx8);
            check(!dma.all_cached() && dma.host_bytes() > free + scratch,
                  "a streamed slot without a graph charge cannot fit all DMA weights");
        }
        if (hybrid && initial) {
            const uint64_t change = std::min<uint64_t>(initial, 715ull << 20);
            const auto room = [&] { return core::PhaseBudget{initial - dma.loan_bytes(), change}; };
            uint64_t missing = 0;
            const auto epoch = dma.generation();
            check(dma.reclaim_for_growth(free, 0, room, missing) == cudaSuccess && !missing &&
                  dma.loan_bytes() <= initial - change && dma.generation() != epoch, "reclaim on a short conversation");
            std::printf("desktop charge %llu MiB, loan %llu -> %llu MiB\n", (unsigned long long) (change >> 20),
                        (unsigned long long) (initial >> 20), (unsigned long long) (dma.loan_bytes() >> 20));
        }
        need(s.kv_back(kContext), "grow through the borrowed pages");
        check(loaded.streamer().loan_bytes() <= loaded.kv_pool().pool.free(), "mandatory KV has priority over the loan");
        check(greedy(s, 954, 0, 1) == before, "KV growth does not change the previous pick");
        int64_t slots = 0;
        need(s.set_low_memory(true, slots), "release spare copies");
        check(!loaded.streamer().loan_bytes(), "low memory returns revocable weight copies");
        need(s.set_low_memory(false, slots), "wake");
        s.kv_trim(0);
        check(loaded.kv_pool().pool.free() >= free, "park returns the KV quota from before growth");
    }
    need(s.kv_back(kContext), "kv_back");
    const std::string at_kv = std::string(" (--kv ") + kv + ")";
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = kPrompt - 1;
    p.total_tokens = kPrompt - 1;
    std::vector<std::pair<int64_t, std::vector<uint8_t>>> cuts;
    if (loaded.geo().atx_only) {
        p.spare_checkpoints = 2;
        p.checkpoint = [&](int64_t pos) {
            cuts.emplace_back(pos, save(s, pos));
            return true;
        };
    }
    need(s.prefill_chunk(p), "prefill");
    const std::vector<int32_t> lead = greedy(s, prompt.back(), kPrompt - 1, 8);
    if (loaded.geo().atx_only) {
        const auto end = kPrompt - 1 + (int64_t) lead.size();
        check(!s.rewind_reply(end + 1) && !s.rewind_reply(end - models::museglimmer::prompt_chunk(loaded.geo()) - 1),
              "a live retry never exposes an unread or overwritten cell");
        check(s.rewind_reply(kPrompt - 1) && greedy(s, prompt.back(), kPrompt - 1, 8) == lead,
              "a live retry after a wrapped ring and no host snapshot is exact");
        p.checkpoint = {};
        const int grid = models::museglimmer::prompt_chunk(loaded.geo());
        check(cuts.size() == 2 && cuts[0].first <= kPrompt / 2 && cuts[1].first < p.n_tokens &&
              cuts[1].first > cuts[0].first && cuts[0].first % grid == 0 && cuts[1].first % grid == 0,
              "two spare snapshots bracket the document and never capture the tail" + at_kv);
        for (const auto& [pos, state] : cuts) {
            check(restore(s, state, pos), "restore inside the prompt" + at_kv);
            auto rest = p;
            rest.pos = pos;
            rest.tokens += pos;
            rest.n_tokens = rest.total_tokens = p.n_tokens - (int) pos;
            need(s.prefill_chunk(rest), "continue at the saved absolute grid");
            check(greedy(s, prompt.back(), kPrompt - 1, 8) == lead, "branch replay after ring wrap" + at_kv);
        }
    }
    if (loaded.geo().atx_only && loaded.streamer().active()) {
        // Re-enter the last grid just before SWA wraps. Use the ordinary prefix
        // and tail as oracle, including the checkpoint held before the anchor.
        auto& mixed = dynamic_cast<model::PromptTailSession&>(s);
        std::vector<float> reference((size_t) started.model->desc().n_vocab), actual(reference.size());
        const int grid = models::museglimmer::prompt_chunk(loaded.geo());
        const int start = (int) models::museglimmer::ring_cells(loaded.geo()) - grid;
        model::PrefillRequest pre;
        pre.tokens = prompt.data(); pre.n_tokens = pre.total_tokens = start;
        need(s.prefill_chunk(pre), "back the first ATX ring");
        pre.pos = start;
        pre.tokens += start;
        for (int n : {grid - 1, grid}) {
            pre.n_tokens = pre.total_tokens = n;
            need(s.prefill_chunk(pre), "read separate ATX prefix");
            const auto before = save(s, start + n);
            model::DecodeRequest row;
            row.tokens = pre.tokens + n; row.pos = start + n; row.n_tokens = 1; row.logits = reference.data();
            need(s.decode_window(row), "decode separate ATX tail");
            bool ready = false;
            const bool needs_dma = !loaded.streamer().all_cached();
            need(mixed.prefill_tail(pre, *row.tokens, ready), "read ATX prefix at wrap");
            check(ready == needs_dma && save(s, start + n) == before, "the wrapped checkpoint excludes the anchor" + at_kv);
            row.logits = actual.data();
            need(ready ? mixed.decode_tail(row) : s.decode_window(row), "decode ATX row at wrap");
            check(!std::memcmp(reference.data(), actual.data(), reference.size() * sizeof(float)), "all logits at ATX wrap" + at_kv);
        }
        need(s.prefill_chunk(p), "refill ATX after wrap");
        check(greedy(s, prompt.back(), kPrompt - 1, 8) == lead, "ATX fork preserved the original replay" + at_kv);
    }
    if (loaded.mixed_prompt()) {
        auto& mixed = dynamic_cast<model::PromptTailSession&>(s);
        // Read one grid once, branch across both sides of the boundary and compare every logit,
        // not just the argmax. At exactly a full grid the decode row is the next grid's first.
        std::vector<float> reference((size_t) started.model->desc().n_vocab), actual(reference.size());
        for (int end : {2047, 2048, 2049, 4095, 4096, 4097}) {
            const int pos = end - 1;
            const int first = (pos - 1) / models::museglimmer::kChunk * models::museglimmer::kChunk;
            model::PrefillRequest pre;
            pre.tokens = prompt.data() + first; pre.n_tokens = pre.total_tokens = pos - first; pre.pos = first;
            if (first) {
                model::PrefillRequest head;
                head.tokens = prompt.data(); head.n_tokens = head.total_tokens = first;
                need(s.prefill_chunk(head), "back first grid");
            }
            need(s.prefill_chunk(pre), "reference grid");
            int32_t id = -1, got = -2;
            model::DecodeRequest row;
            row.tokens = prompt.data() + pos; row.pos = pos; row.n_tokens = 1; row.logits = reference.data(); row.next_token = &id;
            need(s.decode_window(row), "reference tail");
            bool ready = false;
            need(mixed.prefill_tail(pre, *row.tokens, ready), "mixed grid");
            check(ready, "a final prompt chunk using prompt arithmetic can share the weights");
            row.logits = actual.data(); row.next_token = &got;
            need(mixed.decode_tail(row), "mixed tail");
            check(id == got && std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)) == 0,
                  "whole logits at grid/SWA boundary " + std::to_string(end));
        }
        need(s.prefill_chunk(p), "refill original prompt");
        check(greedy(s, prompt.back(), kPrompt - 1, 8) == lead, "grid forks do not poison a subsequent prompt");
    }
    const int64_t at = kPrompt - 1 + 8;
    int32_t ids[32] = {};
    float conf[32] = {};
    int nd = 0;
    if (drafter) {
        need(s.draft_begin(lead.back(), at, 15), "draft_begin");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end");
        check(nd == 15, "the drafter offers 15 drafts past the ring wrap" + at_kv);
    }
    if (loaded.geo().atx_only) {
        const int lag = models::museglimmer::prompt_chunk(loaded.geo());
        core::RunningState delayed;
        need(s.running_state(at - lag, true, delayed), "checkpoint at oldest undamaged position");
        check(!s.running_state(at - lag - 1, true, delayed).ok(), "a snapshot one row beyond the retained window is refused");
    }
    const std::vector<uint8_t> state = save(s, at);
    check(state.size() == s.running_bytes_at(at) && state.size() <= s.running_bytes(), "the snapshot fits the preflight bound" + at_kv);
    const std::vector<int32_t> first = greedy(s, lead.back(), at, 24);
    check(restore(s, state, at), "the wrapped state goes back" + at_kv);
    check(save(s, at) == state, "saved again it has the same bytes" + at_kv);
    if (drafter) {
        int32_t replay[32] = {};
        float prob[32] = {};
        int n = 0;
        need(s.draft_begin(lead.back(), at, 15), "draft after short rewind");
        need(s.draft_end(replay, prob, 15, n, {}), "read drafts after short rewind");
        check(n == nd && !std::memcmp(ids, replay, nd * sizeof(*ids)) && !std::memcmp(conf, prob, nd * sizeof(*conf)),
              "a rewind inside the ring margin reproduces the draft tree" + at_kv);
    }
    check(greedy(s, lead.back(), at, 24) == first, "the same greedy tokens after restoring the wrapped rings" + at_kv);
    // the 13 global layers' cells parked and put back: their bytes are the format's cells, and the tokens do not change
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, at), "save_cells");
    if (tiered) {
        const auto before = tier.taken();
        int64_t slots = 0;
        need(s.set_low_memory(true, slots), "release sealed body while live");
        need(s.set_low_memory(false, slots), "resume with mapped body");
        std::vector<core::ConversationKv> recovered;
        need(s.save_cells(recovered, at), "save host-backed cells");
        check(recovered[0].k == cells[0].k && recovered[0].v == cells[0].v && tier.taken() <= before,
              "pressure evacuation preserves all heads, pages and checksums");
    }
    const std::string name = kv;
    const size_t cell = name == "nvfp4" ? 144 : name == "int8" ? 272 : name.starts_with("rotated") ? 256 : 512;
    if (hybrid) {
        check(cells.size() == 1 && cells.front().k.size() + cells.front().v.size() == s.cells_bytes(at), "parked hybrid budget");
        const auto flip = [&] { return cells.front().k.visit(17, 1, [](uint8_t* b, size_t, size_t) { *b ^= 1; return true; }); };
        check(flip() && !s.restore_cells(cells, at).ok() && flip(), "payload damage rejected before modifying the live session");
    } else check(cells.size() == 13 && cells[0].k.size() == (size_t) at * cell && cells[0].v.size() == (size_t) at * cell,
                 "a parked conversation holds " + std::to_string(cell) + " bytes a position and layer" + at_kv);
    const int format = cells.back().format;
    // G32 and G64 both use 272 bytes. Reject an incompatible snapshot even though the length matches.
    cells.back().format = atx_int8 ? 4 : format + 1;
    check(!s.restore_cells(cells, at).ok(), "reject the last layer in a different cache format before copying");
    cells.back().format = format;
    if (drafter && s.streamed_verification()) {
        need(s.draft_begin(lead.back(), at, 15), "launch a tree before preemption");
        need(s.draft_end(ids, conf, 15, nd, {}), "read pending tree before preemption");
        auto* proposal = dynamic_cast<model::TreeDraftSession&>(s).draft_proposal();
        check(nd > 0 && proposal && proposal->tree() == !loaded.geo().draft.atx && proposal->n_nodes == nd + 1,
              "preemption starts with a complete proposal of the selected kind" + at_kv);
        const auto generation = proposal->generation;
        s.kv_trim(0);
        check(!proposal->tree() && !proposal->n_nodes && proposal->generation != generation,
              "parking invalidates the outstanding proposal before its cells are restored" + at_kv);
    }
    need(s.restore_cells(cells, at), "restore_cells");
    check(restore(s, state, at), "restore the parked running state" + at_kv);
    if (drafter) {
        need(s.draft_begin(lead.back(), at, 15), "draft after replacing the positional prefix");
        need(s.draft_end(ids, conf, 15, nd, {}), "read drafts after replacing the prefix");
        check(nd == 0, "a parked branch cannot use another conversation's draft cells" + at_kv);
    }
    check(greedy(s, lead.back(), at, 24) == first, "the same greedy tokens after parking and restoring the global cells" + at_kv);
    // within 12 positions of the context end: fewer than a drafter block remain
    const int64_t next = at + 24, end = kContext - 12;
    std::vector<int32_t> more((size_t) (end - next));
    for (size_t i = 0; i < more.size(); ++i) more[i] = token_at(next + (int64_t) i);
    model::PrefillRequest q;
    q.tokens = more.data();
    q.n_tokens = (int) more.size();
    q.pos = next;
    q.total_tokens = (int) more.size();
    need(s.prefill_chunk(q), "prefill to the end");
    if (drafter) {
        nd = -1;
        need(s.draft_begin(prompt[0], end, 15), "draft_begin near the end");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end near the end");
        check(nd == 0, "12 positions from the context end the drafter offers nothing" + at_kv);
    }
    const std::vector<int32_t> last = greedy(s, prompt[0], end, 4);
    check(last.size() == 4 && last[0] >= 0, "the last positions still decode" + at_kv);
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
    program::CommonOptions o;
    o.model = pack;
    o.spec_given = true;
    o.spec = 16;
    if (models::museglimmer::make_adapter()->finish_flags(o)) return 1;
    const bool drafter = o.spec >= 2;
    if (!drafter) std::printf("note: %s carries no drafter; its checks are left out\n", pack.c_str());
    bool selected = false;
    for (const char* kv : {"int8", "fp16", "nvfp4", "rotated-lsa", "hybrid-kvarn4", "hybrid-kvarn4-lsa", "hybrid-kvarn3-qjl", "hybrid-kvarn7v6"}) {
        if (argc > 2 && std::string_view(argv[2]) != kv) continue;
        selected = true;
        run(pack, kv, drafter);
    }
    if (!selected) return 2;
    models::museglimmer::Pack source;
    std::string error;
    if (!models::museglimmer::open_pack(pack, source, error)) return 1;
    if (source.geo.atx && argc < 3) run(pack, "int8", drafter, true);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
