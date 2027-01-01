// tests/models/museglimmer/forward_test.cpp - the text model end to end on a pack: the greedy tokens of a short prompt
// as Meta's weights in float pick them, and the same logits bits when the window is run again or the prompt is read in
// two calls cut inside a chunk. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77
// without either. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cmath>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    // A pool may have logical room even when another application has taken the
    // physical headroom. Reject the new extent, not the already committed prefix.
    if (core::vmm::supported()) {
        core::SharedKvPool shared;
        core::PooledKv kv;
        std::string err;
        bool refused = false;
        const auto page = core::vmm::granularity();
        shared.pool.set_budget(2 * page);
        auto* base = static_cast<uint8_t*>(kv.add(page, 2, err));
        if (!base || !kv.back(1, shared, nullptr, refused, err)) return 1;
        const uint8_t marker = 93;
        check(cudaMemcpy(base, &marker, 1, cudaMemcpyHostToDevice) == cudaSuccess, "seed committed KV prefix");
        check(!kv.back(2, shared, nullptr, refused, err, UINT64_MAX) && refused && err.find("reserve") != std::string::npos &&
                  shared.pool.taken() == page && kv.backed() == 1 && kv.usable(), "a physical reserve refusal does not leak quota");
        uint8_t result = 0;
        check(kv.back(2, shared, nullptr, refused, err) && shared.pool.taken() == 2 * page &&
                  cudaMemcpy(&result, base, 1, cudaMemcpyDeviceToHost) == cudaSuccess && result == marker,
              "retry after pressure retains the previous KV cells");
    }
    // Counting the shared workspace queries the device's window GEMM occupancy.
    {
        mg::Pack synthetic;
        mg::Geometry& g = synthetic.geo;
        g.n_layers = 52, g.n_embd = 6656, g.n_vocab = 202048, g.n_ff = 19968;
        g.n_head = 32, g.n_kv = 2, g.hd = 256, g.window = 2048;
        g.draft.layers = 5, g.draft.block = 16, g.draft.n_head = 32, g.draft.n_kv = 2, g.draft.hd = 256;
        g.draft.n_ff = 19968, g.draft.window = 2048, g.draft.conv_group = 64, g.draft.rank = 64, g.draft.top_k = 16;
        const int wide = mg::verify_rows(synthetic, 1, mg::kRows, false);
        check(wide == mg::kBatchRows && mg::verify_rows(synthetic, 1, mg::kRows, true) == mg::kRows, "only a single card expands lookup");
        check(mg::pool_fixed_bytes(g, true, wide) - mg::pool_fixed_bytes(g, true) ==
                  (uint64_t) (wide - mg::kRows) * g.n_vocab * sizeof(float), "extra lookup logits fit beside the same draft rings");
        check(mg::verify_rows(synthetic, 2, mg::kRows, false) == mg::kRows, "batch slots keep the block width");
        check(mg::verify_rows(synthetic, 1, 8, false) == mg::kRows, "a shorter draft keeps the block width");
        synthetic.has_stq = true;
        check(mg::verify_rows(synthetic, 1, mg::kRows, false) == mg::kRows, "STQ keeps the block width");
        synthetic.has_stq = false, synthetic.mx8 = true;
        check(mg::verify_rows(synthetic, 1, mg::kRows, false) == mg::kRows, "an 8-bit pack keeps the block width");
        synthetic.mx8 = false;
        const uint64_t pp_off = mg::PromptPath::bytes(g, false);
        const uint64_t pp_on = mg::PromptPath::bytes(g, true);
        const uint64_t att_off = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, false);
        const uint64_t att_on = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true, wide);
        const uint64_t att_short = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true);
        std::printf("attach MiB, plain %.2f, short %.2f, full %.2f\n", att_off / 1048576., att_short / 1048576., att_on / 1048576.);
        check(att_on > att_short && att_short - att_off > pp_on - pp_off && att_short > att_off,
              "the drafter has scratch beyond its prompt buffers and wide lookup reserves more rows");
        const uint64_t lat_off = mg::later_card_bytes(g, 1, false);
        const uint64_t lat_on = mg::later_card_bytes(g, 1, true);
        const uint64_t tap_sum = (uint64_t) mg::prompt_chunk(g) * g.n_embd * sizeof(float);
        check(pp_on >= pp_off + tap_sum && pp_on <= pp_off + tap_sum + 512,
              "a wide attention workspace holds every temporary draft product, but never aliases the live tap sum");
        check(att_on - att_off > pp_on - pp_off,
              "the decode drafter has disjoint storage for its live rows");
        check(lat_off < lat_on, "later_card_bytes skips drafter prompt buffers when drafting is off");
        // The same GPU budget must fit Auto when it fits one streamed session. Explicit batching is priced
        // separately. These are dry plans: the workspace query needs CUDA, not a 30B allocation.
        g.swa.assign(g.n_layers, true);
        for (int l = 3; l < g.n_layers; l += 4) g.swa[(size_t) l] = false;
        synthetic.has_stq = true;
        model::LoadRequest request;
        request.draft = true;
        request.spec = mg::kRows;
        core::DenseOffloadBudget budget;
        constexpr uint64_t mib = 1ull << 20;
        budget.vram_free = 4096 * mib;
        budget.vram_required = 640 * mib;
        budget.host_budget = 8192 * mib;
        budget.min_ring_slots = 3;
        std::vector<core::DenseTensorDesc> projections;
        for (uint32_t i = 0; i < 64; ++i) projections.push_back({i, 64 * mib, 64 * mib});
        const auto place = [&](int slots, bool automatic) {
            request.sessions = slots;
            request.auto_sessions = automatic;
            return mg::plan_placement(synthetic, request, 32768, mg::KvType::I8, 2 * mib, projections, budget);
        };
        const auto solo = place(1, false), automatic = place(64, true), parallel = place(4, false);
        check(solo.weights.fits && !solo.weights.streamed_ids.empty() && automatic.weights.fits && automatic.slots == 1 &&
                  automatic.weights.streamed_ids == solo.weights.streamed_ids && automatic.pool == solo.pool,
              "Auto does not spill extra projections for idle slots");
        check(parallel.weights.fits && parallel.slots == 4 && parallel.pool == solo.pool && parallel.scratch > solo.scratch,
              "a full conversation already covers four short windows, only the batch scratch grows");
        const auto first = mg::pool_bytes(g, mg::KvType::I8, mg::kRows, true, mg::kRows, 2 * mib, 0, g.n_layers);
        const int beyond = (int) (solo.pool / first) + 1;
        const auto many = place(beyond, false);
        check(many.weights.fits && many.pool == beyond * first && many.pool > solo.pool,
              "all first windows fit together without also reserving a separate full conversation");
        request.kv_pool = false;
        const auto fixed = place(2, false);
        check(fixed.weights.fits && fixed.pool == 2 * solo.pool, "fixed sessions never share the single-context floor");
        request.kv_pool = true;
        // Keep the same DMA concurrency: the solver can otherwise trade its fourth slot for one resident matrix.
        budget.min_ring_slots = solo.weights.ring_slots;
        budget.host_budget = solo.weights.host_streamed_bytes - 1;
        const auto short_host = place(64, true);
        check(!short_host.weights.fits && short_host.weights.host_shortfall > 0, "one byte short on pinned memory fails before load");
        budget.host_budget = 0;
        budget.vram_free = 32768 * mib;
        const auto roomy = place(64, true);
        check(roomy.weights.fits && roomy.slots == 64 && roomy.weights.streamed_ids.empty(), "Auto preserves fully resident batching");
        const auto four = place(4, false);
        budget.vram_free = budget.vram_required + four.scratch + four.pool + four.weights.vram_weights_bytes +
                           mg::kCardSlack + 4 * mg::kSessionOwn;
        const auto bounded = place(64, true);
        check(bounded.weights.fits && bounded.slots == 4 && bounded.weights.streamed_ids.empty() &&
                  !place(bounded.slots + 1, false).weights.fits, "Auto finds the resident slot boundary without host space");
        synthetic.has_stq = false;
        g.draft.layers = 0;
        check(mg::PromptPath::bytes(g, false) == mg::PromptPath::bytes(g, true) &&
                  mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, false) ==
                      mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true),
              "packs without a drafter match regardless of the drafter flag");
        // A single mandatory head cannot be streamed to make room for lazy driver
        // allocations. A plan short by one byte must fail before the model is loaded.
        g.native = true;
        g.atx = true;
        request.draft = false;
        projections.resize(1);
        projections[0].must_resident = true;
        const auto native = place(1, false);
        budget.vram_free = budget.vram_required + native.pool + native.scratch + projections[0].vram_bytes +
                           mg::kCardSlack + mg::kSessionOwn;
        check(place(1, false).weights.fits, "native solo fits at the complete working-set boundary");
        --budget.vram_free;
        check(!place(1, false).weights.fits, "native solo never pays loader overhead out of the user's VRAM reserve");
        g.atx_only = true;
        g.hd = 128;
        const auto short_read = mg::PromptPath::bytes(g, false);
        const auto fixed_bytes = mg::attach_bytes(synthetic, 65536, mg::KvType::F16, 1, false);
        for (auto fmt : {mg::KvType::I8, mg::KvType::I8G32}) {
            check(mg::attach_bytes(synthetic, 1048576, fmt, 1, false) == fixed_bytes &&
                      mg::attach_bytes(synthetic, 65536, fmt, 1, false) == fixed_bytes,
                  "INT8 tiles use no per-position scratch beyond the actual K/V cells");
        }
        const auto attention = mg::attn_scratch_floats(mg::kRows, g.n_head, g.hd) * sizeof(float);
        const auto head = (uint64_t) mg::kRows * g.n_vocab * sizeof(float);
        check(fixed_bytes < short_read + attention + head, "ATX attention and head share one decode workspace");
        const auto compact = [&](int cells) { return mg::PromptPath::bytes(g, false, false, cells); };
        check(compact(32768) == short_read, "compact K/V overlap dead ATX scratch at 32K");
        g.context_length = 65536;
        const int boundary = (int) mg::PromptPath::idle_stage_cells(g);
        check(boundary > 32768 && boundary < g.context_length && compact(boundary) == short_read &&
                  compact(boundary + 1) == short_read + 1024,
              "registration reports exactly the last compact cell that fits the existing workspace");
        const auto live = 2ull * mg::kChunk * sizeof(int32_t) + 256ull * (6656 + 4 * 4096 + 2 * 256) * sizeof(float);
        check(compact(65536) == live + (64ull << 20) && compact(65537) == compact(65536) + 1024,
              "the final cell extends both live staging planes without overwriting the last projection");
        g.draft.layers = 5;
        g.draft.atx = true;
        check(mg::PromptPath::bytes(g, true, false, 65536) == compact(65536) + 256ull * g.n_embd * sizeof(float),
              "the draft sum survives attention on compact long prefixes");
    }
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    bool own_rounding = false;   // an STQ or 8-bit pack: its own rounding, not the frozen tokens' NVFP4
    {
        mg::Pack pk;
        std::string perr;
        if (mg::open_pack(pack, pk, perr)) own_rounding = pk.has_stq || pk.mx8;
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    req.vram_reserve_given = true;
    req.vram_reserve_mib = 1024;
    if (argc > 2) {
        req.vision = true;
        req.max_context = 65536;
        req.kv = argc > 3 ? argv[3] : "int8";
    }
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    model::ModelSession& s = *started.sessions.front();
    if (const model::Result e = s.prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        return 1;
    }
    const auto& loaded = static_cast<const mg::MuseGlimmerModel&>(*started.model);
    const auto backed = s.kv_back(req.max_context);
    check(backed.ok(), backed.ok() ? "the full requested context can be backed" : backed.message);
    if (!backed.ok()) return 1;
    const int64_t nv = started.model->desc().n_vocab;
    // "The capital of France is": the float reference picks " Paris", then ".", " The", " capital"
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    const auto window = [&](const int32_t* tokens, int n, int64_t pos, int32_t& next, std::vector<float>* logits) {
        model::DecodeRequest r;
        r.tokens = tokens, r.n_tokens = n, r.pos = pos, r.next_token = &next;
        if (logits) logits->resize((size_t) nv), r.logits = logits->data();
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    int32_t next = -1;
    std::vector<float> first, again;
    window(prompt, 5, 0, next, &first);
    check(next == 13796, "the prompt's last row picks 13796 (Paris)");
    bool finite = !first.empty();
    for (float v : first)
        if (!std::isfinite(v)) { finite = false; break; }
    check(finite, "every logit is finite");
    const int32_t want[3] = {26, 589, 7963};
    int32_t tok = next;
    for (int i = 0; i < 3; ++i) {
        int32_t n2 = -1;
        window(&tok, 1, 5 + i, n2, nullptr);
        if (!own_rounding) check(n2 == want[i], "token " + std::to_string(i + 2) + " is " + std::to_string(want[i]));
        else check(n2 >= 0 && n2 < nv, "STQ or 8-bit token " + std::to_string(i + 2) + " is valid (" + std::to_string(n2) + ")");
        tok = n2;
    }
    int32_t n3 = -1;
    window(prompt, 5, 0, n3, &again);
    check(n3 == next && std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
          "the window again from position 0: the same logits bits");
    if (loaded.streamer().active()) {
        const auto& stats = loaded.streamer().stats();
        check(stats.passes == 5 && stats.on_demand_copies == 0 &&
                  stats.acquires == stats.passes * loaded.streamer().streamed_count(),
              "every streamed projection acquired exactly once per window with no demand copy");
        const uint64_t cached = loaded.streamer().cached_bytes();
        if (cached && loaded.streamer().streamed_count() > (size_t) loaded.streamer().ring_slots())
            check(stats.bytes_transferred <= stats.passes * loaded.streamer().host_bytes() - (stats.passes - 1) * cached,
                  "repeated windows reuse projections in the prompt allocation");
    }
    if (req.vision) {
        std::printf("vision workspace: %s\n", loaded.shared_region() ? "shared with GGUF weights" : "ordinary dynamic allocation");
        std::ifstream image(argv[2], std::ios::binary);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(image)), std::istreambuf_iterator<char>());
        if (data.empty()) return 1;
        std::vector<float> rows;
        int n = 0;
        model::ImageGrid grid{};
        const auto result = s.encode_image(data.data(), data.size(), rows, n, grid);
        s.images_done();
        check(result.ok() && n > 0, result.ok() ? "encode a picture" : result.message);
        window(prompt, 5, 0, n3, &again);
        check(n3 == next && std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
              "replay the captured window after vision with bit-identical logits");
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total) == cudaSuccess && free >= loaded.card_spare(),
              "VRAM reserve survives full KV allocation, graph capture and vision");
        if (!result.ok() || n <= 0) return 1;
        // Run the same text + image + decode twice. First with the entire KV mapped, then
        // with only a short prefix backed when the encoder takes the prompt workspace.
        const auto& pool = loaded.kv_pool().pool;
        const auto full = pool.taken();
        std::vector<int32_t> prefix(2 * mg::kChunk - 5, 954);
        const auto picture = [&](std::vector<float>& scores) {
            model::PrefillRequest pre;
            pre.pos = 5;
            pre.tokens = prefix.data();
            pre.n_tokens = pre.total_tokens = (int) prefix.size();
            if (!s.prefill_chunk(pre).ok() || !s.prefill_embeddings(rows.data(), n, pre.pos + pre.n_tokens, grid).ok()) return false;
            window(prompt, 1, pre.pos + pre.n_tokens + n, n3, &scores);
            return true;
        };
        std::vector<float> with_image;
        if (!picture(with_image)) return 1;
        s.kv_trim(0);
        window(prompt, 5, 0, n3, nullptr);
        const auto small = pool.taken();
        const auto encoded = s.encode_image(data.data(), data.size(), rows, n, grid);
        s.images_done();
        check(encoded.ok() && n > 0 && !loaded.streamer().loan_bytes(), "the encoder reclaims projections without losing the text prefix");
        if (!encoded.ok() || !picture(again)) return 1;
        check((small == full || pool.taken() > small) && pool.taken() <= full,
              "image and prompt regrow elastic pages within the original KV budget");
        check(with_image.size() == again.size() && std::memcmp(with_image.data(), again.data(), again.size() * sizeof(float)) == 0,
              "the full and regrown image prompts give bit-identical next logits");
    }
    // a prompt read in one call, or cut inside a chunk with a call for the rest (the server's turn checkpoint): the
    // same logits bits for the window after it
    std::vector<int32_t> text(40);
    for (size_t i = 0; i < text.size(); ++i) text[i] = prompt[i % 5];
    const auto read = [&](int64_t pos, int n) {
        model::PrefillRequest r;
        r.tokens = text.data() + pos, r.n_tokens = n, r.pos = pos;
        if (const model::Result e = s.prefill_chunk(r); !e.ok()) {
            std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    const auto save_state = [&](int64_t pos) {
        core::RunningState rs;
        if (const model::Result e = s.running_state(pos, true, rs); !e.ok()) {
            std::fprintf(stderr, "running_state: %s\n", e.message.c_str());
            std::exit(1);
        }
        std::vector<uint8_t> bytes(rs.bytes());
        std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
        std::string e;
        if (!core::running_copy_out(rs, bytes.data(), e)) {
            std::fprintf(stderr, "copy out: %s\n", e.c_str());
            std::exit(1);
        }
        return bytes;
    };
    std::vector<float> whole, cut;
    const auto& streamer = loaded.streamer();
    const auto retained = streamer.loan_payload();
    const auto before_read = streamer.stats().bytes_transferred;
    read(0, 39);
    const std::vector<uint8_t> at_whole = save_state(38);
    if (streamer.active() && loaded.mixed_prompt() && mg::stq_prompt_mode() == mg::StqPromptMode::Fp16 &&
        streamer.streamed_count() > (size_t) streamer.ring_slots() && streamer.host_bytes() > retained + streamer.slot_bytes()) {
        check(streamer.cached_bytes() > streamer.loan_payload() &&
                  streamer.stats().bytes_transferred - before_read < streamer.host_bytes() - retained,
              "a short prompt preserves resident weights outside its live carve and avoids a second upload");
    }
    check(at_whole.size() == s.running_bytes_at(38) && at_whole.size() < s.running_bytes(),
          "a short parked prefix needs only its backed rows");
    window(text.data() + 39, 1, 39, n3, &whole);
    read(0, 38);
    const std::vector<uint8_t> at_cut = save_state(38);
    check(at_whole == at_cut,
          "a checkpoint saved one row behind a one-call read has the bytes of the one at the cut");
    read(38, 1);
    check(save_state(38) == at_cut,
          "a checkpoint saved one row behind the read end has the bytes of the one at the cut");
    window(text.data() + 39, 1, 39, n3, &cut);
    check(std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
          "a prompt cut one row before its end: the same logits bits as in one call");
    if (loaded.mixed_prompt()) {
        auto& mixed = dynamic_cast<model::PromptTailSession&>(s);
        for (const int size : {15, 16, 17, 18, 31, 32, 33, 63, 64, 65, 127, 128, 129, 130, 513, 33}) {
            text.resize((size_t) size);
            for (int i = 0; i < size; ++i) text[(size_t) i] = 1000 + (7919 * i) % 30000;
            read(0, size - 1);
            const auto checkpoint = save_state(size - 1);
            int32_t normal = -1, fused = -2;
            window(&text.back(), 1, size - 1, normal, &whole);
            model::PrefillRequest pre;
            pre.n_tokens = pre.total_tokens = size - 1;
            pre.tokens = text.data();
            bool prepared = false;
            const auto before = loaded.streamer().stats().passes;
            check(mixed.prefill_tail(pre, text.back(), prepared).ok() &&
                      prepared == (size - 1 > mg::kRows || size - 1 < loaded.verify_rows()),
                  "canonical row class at prompt size " + std::to_string(size));
            check(save_state(size - 1) == checkpoint, "mixed tail does not enter the prefix checkpoint");
            model::DecodeRequest row;
            row.tokens = &text.back(); row.pos = size - 1; row.n_tokens = 1; row.next_token = &fused; row.logits = cut.data();
            if (prepared) {
                auto wrong = row;
                ++wrong.pos;
                check(mixed.decode_tail(wrong).status == model::Status::Refused, "a prepared tail cannot advance a different position");
            }
            const auto r = prepared ? mixed.decode_tail(row) : s.decode_window(row);
            check(r.ok() && normal == fused && std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
                  "mixed tail has all the ordinary logits bits at " + std::to_string(size));
            check(loaded.streamer().stats().passes == before + (prepared ? 1 : 2), "only eligible rows save a target pass");
            check(mixed.decode_tail(row).status == model::Status::Refused, "consuming the prepared row twice is refused");
        }
    }
    if (loaded.geo().atx_only) {
        auto& paired = dynamic_cast<model::PromptTailSession&>(s);
        for (int count : {1, 14, 15, 16, 17, 33, 63, 64, 65, 127, 128, 129, 254, 255, 256, 257}) {
            text.resize((size_t) count + 1);
            for (int i = 0; i <= count; ++i) text[i] = 1000 + i * 71;
            read(0, count);
            const auto prefix = save_state(count);
            int32_t normal = -1, got = -1;
            window(&text.back(), 1, count, normal, &whole);
            model::PrefillRequest pre;
            pre.tokens = text.data(); pre.n_tokens = pre.total_tokens = count;
            bool prepared = false;
            const bool share = count > mg::kRows && count <= mg::prompt_chunk(loaded.geo()) && streamer.active() && !streamer.all_cached();
            const auto passes = streamer.stats().passes;
            check(paired.prefill_tail(pre, text.back(), prepared).ok() && prepared == (count < mg::kRows || count == 257 || share),
                  "ATX tail uses the arithmetic of its own row class");
            check(prefix == save_state(count), "ATX prepared tail changed a checkpoint");
            model::DecodeRequest row;
            row.tokens = &text.back(); row.pos = count; row.n_tokens = 1; row.next_token = &got; row.logits = cut.data();
            if (share) {
                int32_t wrong = text.back() + 1;
                auto changed = row;
                changed.tokens = &wrong;
                check(paired.decode_tail(changed).status == model::Status::Refused, "a different ATX anchor cannot consume a prepared row");
            }
            const auto result = prepared ? paired.decode_tail(row) : s.decode_window(row);
            check(result.ok() && normal == got && !std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)),
                  "ATX last token: all logits agree with unfused execution");
            if (share) check(streamer.stats().passes == passes + 1, "a streamed FP32 prefix and BF16 anchor use one weight pass");
            check(paired.decode_tail(row).status == model::Status::Refused, "ATX prepared row is consumed exactly once");
        }
    }
    if (req.kv == "zha") {
        text.resize(1281);
        for (size_t i = 0; i < text.size(); ++i) text[i] = 1000 + int32_t((i * 7919) % 30000);
        read(0, 1280);
        std::vector<core::ConversationKv> saved;
        core::RunningState state;
        std::string why;
        check(s.running_state(1280, true, state).ok(), "snapshot ZHA rings");
        std::vector<uint8_t> bytes(state.bytes());
        check(core::running_copy_out(state, bytes.data(), why), "copy ZHA rings");
        check(s.save_cells(saved, 1280).ok(), "save ZHA leaves");
        window(text.data() + 1280, 1, 1280, n3, &whole);
        std::swap(text[0], text[5]);
        read(0, 97);
        std::swap(text[0], text[5]);
        check(s.restore_cells(saved, 1280).ok(), "restore ZHA leaves");
        core::RunningState restored;
        check(s.running_state(1280, false, restored).ok() && restored.bytes() == bytes.size() &&
                  core::running_copy_in(restored, bytes.data(), why) &&
                  s.running_restored(1280, bytes.data()).ok(), "restore ZHA rings and summaries");
        window(text.data() + 1280, 1, 1280, n3, &cut);
        check(std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
              "ZHA logits after restoring a different conversation");
        read(0, 1100);
        read(1100, 180);
        window(text.data() + 1280, 1, 1280, n3, &cut);
        float delta = 0.f;
        for (size_t i = 0; i < whole.size(); ++i) delta = std::max(delta, std::abs(whole[i] - cut[i]));
        std::printf("split max logit diff %.8g\n", delta);
        std::vector<core::ConversationKv> other;
        if (s.save_cells(other, 1280).ok()) {
            for (size_t i = 0; i < saved.size(); ++i) {
                if (saved[i].k != other[i].k || saved[i].v != other[i].v) {
                    std::printf("first differing global layer %zu\n", i);
                    break;
                }
            }
        }
        check(std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
              "logits match across a split through a far chunk");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
