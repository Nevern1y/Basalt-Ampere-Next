// Compare serial chunks to one pipelined read at the same cut, including a cancelled run and a cached follow-up.
// BASALT_MUSEGLIMMER_PACK uses real CUDA 0,1. --same-device PACK uses two streams and a forced cut on one GPU.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {
void require(bool ok, const std::string& why) {
    if (!ok) {
        std::fprintf(stderr, "split parity: %s\n", why.c_str());
        std::exit(1);
    }
}
void need(const model::Result& r) { require(r.ok(), r.message); }

struct Output {
    std::vector<float> logits;
    std::vector<int32_t> tokens, drafts;
};

void compare(const mg::Pack& pack, const std::string& path, bool same, bool draft) {
    const int chunk = mg::prompt_chunk(pack.geo), n = 2 * chunk + mg::kRows + 1;
    model::LoadRequest req;
    req.paths = {path};
    req.draft = draft;
    req.spec = draft ? 4 : 0;
    req.kv = "int8";
    req.max_context = std::max(1024, n + chunk + 64);
    req.gpus.mode = program::GpuMode::Split;
    req.gpus.diag_same = same;
    if (same) req.gpus.diag_cut = pack.geo.n_layers / 2;
    for (int i = 0; i < 2; ++i) {
        model::GpuCards::Card card;
        card.index = i;
        card.device = same ? 0 : i;
        card.label = "CUDA" + std::to_string(card.device);
        const core::OnDevice on(card.device);
        size_t free = 0, total = 0;
        core::gpu_spendable_mem_info(&free, &total);
        card.free = free;
        req.gpus.cards.push_back(card);
    }
    model::Started run;
    need(mg::make_adapter()->start(req, run));
    const auto& loaded = static_cast<const mg::MuseGlimmerModel&>(*run.model);
    require(loaded.cut().cards() == 2 && loaded.has_drafter() == draft, "wrong device or drafter plan");
    require(!loaded.split_peer_ok(), "this test requires two devices without peer access");
    auto& s = *run.sessions.front();
    need(s.prepare());
    std::vector<int32_t> input((size_t) (n + chunk + 16));
    for (int i = 0; i < (int) input.size(); ++i) input[(size_t) i] = (37 * i + i / 7) % pack.geo.n_vocab;
    const auto prefill = [&](int pos, int rows, int stop_after) {
        model::PrefillRequest r;
        r.tokens = input.data() + pos;
        r.pos = pos;
        r.n_tokens = r.total_tokens = rows;
        int calls = 0;
        if (stop_after) r.stop = [&] { return calls++ == stop_after; };
        need(s.prefill_chunk(r));
        if (stop_after) require(calls == stop_after + 1, "did not cancel with a pending chunk");
    };
    const auto replay = [&](bool serial) {
        s.kv_trim(0);
        if (serial) {
            for (int pos = 0; pos < n; pos += chunk) prefill(pos, std::min(chunk, n - pos), 0);
        } else prefill(0, n, 0);
        Output out;
        const int vocab = pack.geo.n_vocab;
        out.logits.resize((size_t) vocab * 2);
        int pos = n;
        for (int turn = 0; turn < 2; ++turn) {
            if (turn) {
                // A second request keeps the first turn's KV, starting inside a chunk.
                const int first = chunk - pos % chunk;
                if (serial) {
                    prefill(pos, first, 0);
                    prefill(pos + first, chunk - first, 0);
                } else prefill(pos, chunk, 0);
                pos += chunk;
            }
            int32_t tok = input[(size_t) pos];
            for (int i = 0; i < 3; ++i) {
                int32_t next = -1;
                model::DecodeRequest r;
                r.tokens = &tok;
                r.pos = pos++;
                r.n_tokens = 1;
                r.next_token = &next;
                if (!i) r.logits = out.logits.data() + (size_t) turn * vocab;
                need(s.decode_window(r));
                require(next >= 0 && next < vocab, "greedy pick out of range");
                tok = next;
                out.tokens.push_back(tok);
            }
            if (draft) {
                int count = 0;
                int32_t ids[3]{};
                float conf[3]{};
                need(s.draft_begin(tok, pos, 3));
                need(s.draft_end(ids, conf, 3, count, {}));
                require(count == 3, "incomplete draft block");
                out.drafts.insert(out.drafts.end(), ids, ids + count);
            }
        }
        return out;
    };
    const Output ref = replay(true);
    s.kv_trim(0);
    prefill(0, n, 2);  // no progress callback to accidentally fence a cancelled H2D position copy
    const Output got = replay(false);
    require(std::all_of(got.logits.begin(), got.logits.end(), [](float v) { return std::isfinite(v); }), "non-finite logits");
    require(ref.tokens == got.tokens && ref.drafts == got.drafts, "greedy or draft IDs diverged");
    require(!std::memcmp(ref.logits.data(), got.logits.data(), ref.logits.size() * sizeof(float)), "logits changed across the split");
    std::printf("PASS: %s, cut %d, %d rows, spec %d, cancel + replay + cached follow-up\n",
                same ? "two logical parts on CUDA0" : "two devices", loaded.cut().begin(1), n, req.spec);
}
}  // namespace

int main(int argc, char** argv) {
    const bool same = argc == 3 && std::string(argv[1]) == "--same-device";
    const char* path = same ? argv[2] : argc == 2 ? argv[1] : std::getenv("BASALT_MUSEGLIMMER_PACK");
    int count = 0;
    if (!path || !*path || cudaGetDeviceCount(&count) != cudaSuccess || count < (same ? 1 : 2)) {
        std::puts("skip: requires a Muse pack and two GPUs (or --same-device PACK)");
        return 77;
    }
    if (!same) {
        int a = 0, b = 0;
        require(cudaDeviceCanAccessPeer(&a, 0, 1) == cudaSuccess && cudaDeviceCanAccessPeer(&b, 1, 0) == cudaSuccess,
                "cannot query peer access");
        if (a && b) {
            std::puts("skip: the two cards have P2P; the no-peer pipeline is not selected");
            return 77;
        }
    }
    mg::Pack pack;
    std::string err;
    require(mg::open_pack(path, pack, err), err);
    compare(pack, path, same, false);
    if (pack.geo.draft.layers) compare(pack, path, same, true);
    else std::puts("No drafter in this pack; only spec 0 exercised");
    return 0;
}
