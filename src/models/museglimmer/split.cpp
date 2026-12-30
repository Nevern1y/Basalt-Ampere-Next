// src/models/museglimmer/split.cpp - see split.hpp.
#include "models/museglimmer/split.hpp"

#include "models/museglimmer/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace basalt::models::museglimmer {


int CardCut::card_of(int l) const {
    int c = 0;
    while (c + 1 < cards() && l >= first[(size_t) c + 1]) ++c;
    return c;
}

model::SplitSpec split_spec_of(const Pack& pack, int64_t context, KvType kv, const model::GpuCards& cards, uint64_t main_fixed,
                               uint64_t card_fixed, uint64_t reserve) {
    const Geometry& g = pack.geo;
    model::SplitSpec s;
    s.layer.assign((size_t) g.n_layers, 0);
    for (const auto& [name, t] : pack.tensors) {
        if (name.rfind("blk.", 0) != 0) continue;
        const int l = std::atoi(name.c_str() + 4);
        if (l >= 0 && l < g.n_layers) s.layer[(size_t) l] += t.bytes;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const bool ring = g.swa[(size_t) l];
        s.layer[(size_t) l] += 2 * (uint64_t) kv_cell_bytes(layer_kv(kv, ring), g.n_kv, g.hd) * (ring ? (uint64_t) ring_cells(g) : (uint64_t) context);
    }
    for (size_t i = 0; i < cards.cards.size(); ++i) {
        s.fixed.push_back(card_fixed + (i == 0 ? main_fixed : 0));
        const uint64_t keep = kSplitMargin + (i == 0 ? reserve : 0);
        const uint64_t free = cards.cards[i].free;
        s.room.push_back(free > keep ? free - keep : 0);
    }
    return s;
}

// ---- the model's side of the split (model.hpp): the hooks, each card's fit and its pool

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr int64_t kStageCells = 0;   // Split inference never expands the prompt's K and V buffers.

// The main card's own part: the embedding, the head, the final norm and the drafter when it runs (the image encoder's
// weights are not on the card: the tower is staged in RAM), the head's scratch and the side scratch beyond a later
// card's, every session's own buffers and fixed region, and the image encoder's room beyond the prompt path's buffers it
// borrows.
uint64_t main_fixed_bytes(const Pack& pack, KvType kv, int sessions, bool vision, bool draft) {
    const Geometry& g = pack.geo;
    uint64_t n = 0;
    for (const char* t : {"token_embd.weight", "token_embd.scale", "output.weight", "output.scale"})
        if (const TensorRef* r = pack.find(t)) n += r->bytes;
    if (draft) n += drafter_card_bytes(pack);
    n += (uint64_t) g.n_embd * 4;   // the final norm's factors
    const uint64_t all = attach_bytes(pack, kStageCells, kv, sessions, draft);
    const uint64_t later = later_card_bytes(g, sessions, draft, pack.has_stq, pack.mx8);
    n += all > later ? all - later : 0;
    n += (uint64_t) std::max(sessions, 1) * (kSessionOwn + pool_fixed_bytes(g, draft));
    return n + vision_room(pack, vision, draft);
}

// What every card holds whatever its layers: its scratch, prompt path, rotary tables, cuBLAS and each slot's graphs.
uint64_t card_fixed_bytes(const Geometry& g, int64_t context, int sessions, bool draft, bool has_stq, bool mx8) {
    return later_card_bytes(g, sessions, draft, has_stq, mx8) + (uint64_t) (rope_lo_floats(g.hd) + rope_hi_floats(g.hd, context)) * 4 +
           kCardSlack + (uint64_t) std::max(sessions, 1) * kSessionGraphs;
}

constexpr uint64_t kDefaultReserveMiB = 640;

uint64_t main_reserve(const model::LoadRequest& req) {
    const int mib = req.vram_reserve_given ? std::max(req.vram_reserve_mib, 0) : (int) kDefaultReserveMiB;
    return (uint64_t) mib * kMiB;
}

}  // namespace

model::SplitSpec MuseGlimmerModel::split_spec(const model::GpuCards& c) const {
    const int n = std::max(flags_.sessions, 1);
    const bool draft = flags_.draft && pack_.geo.draft.layers > 0;
    const Geometry& g = pack_.geo;
    const uint64_t extra = pipeline_acc_bytes((int) c.cards.size(), split_peer_ok_, draft, prompt_chunk(g), g.n_embd);
    auto spec = split_spec_of(pack_, split_want_, kv_, c, main_fixed_bytes(pack_, kv_, n, flags_.vision, draft),
                              card_fixed_bytes(g, split_want_, n, draft, pack_.has_stq, pack_.mx8), main_reserve(flags_));
    if (extra) spec.fixed[0] += core::cuda_malloc_bytes(extra);
    if (g.native && !g.atx_only)
        for (size_t i = 1; i < c.cards.size(); ++i)
            spec.fixed[i] += native_prompt_bytes(c.diag_same ? c.cards.front().device : c.cards[i].device);
    return spec;
}

bool MuseGlimmerModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    cut_.first = cut.first;
    cut_.devices = devices;
    cut_.n_layers = pack_.geo.n_layers;
    // every card divides its products' work as the main card does, so a row's bits are the main card's (the window
    // products' K slices, any kernel planned by the SM count)
    kernels::wgemm::plan_device(devices[0]);
    core::plan_sms_device(devices[0]);
    // Allocated before split_fit measures the remaining room; never charge this to a serial prompt or a later card.
    const auto& g = pack_.geo;
    const uint64_t bytes = pipeline_acc_bytes(cut_.cards(), split_peer_ok_, flags_.draft && g.draft.layers > 0,
                                              prompt_chunk(g), g.n_embd);
    if (bytes && !(split_accumulator_ = static_cast<float*>(device_buf(bytes)))) {
        err = "insufficient VRAM for the split prompt's second draft accumulator";
        return false;
    }
    return true;
}

std::string MuseGlimmerModel::split_part(size_t card) const {
    if (card != 0) return {};
    return "embedding, head" + std::string(vis_.staged() ? ", image encoder's room" : "");
}

// Each card's fit at the context once the weights are on: what it still allocates (the main card its shared scratch, the
// sessions' own buffers and the encoder's room; a later card its scratch and prompt path) and one conversation's cells
// of its layers, past its spare (the main card's reserve, less what staging the encoder left on it; a later card's
// margin).
model::Result MuseGlimmerModel::split_fit(int64_t want, uint64_t vision_extra, uint64_t vision_modules) {
    const Geometry& g = pack_.geo;
    const int n_sess = std::max(flags_.sessions, 1);
    const uint64_t asked = main_reserve(flags_);
    const uint64_t reserve = asked > vision_modules ? asked - vision_modules : 0;   // [vision]
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    card_spare_ = reserve;
    pool_spares_.clear();
    const auto conv_for = [&](int card) {
        return pool_bytes(g, kv_, want, has_drafter(), kRows, gran, cut_.begin(card), cut_.end(card));
    };
    const auto scratch = [&](int card) {
        if (!card) return shared_bytes(pack_, kStageCells, kv_, n_sess, has_drafter()) + kSessionOwn;
        return later_card_bytes(g, n_sess, has_drafter(), pack_.has_stq, pack_.mx8) + kCardSlack +
               (g.native && !g.atx_only ? native_prompt_bytes(device_of(card)) : 0);
    };
    for (int c = 0; c < cut_.cards(); ++c) {
        size_t free_b = 0, total_b = 0;
        {
            const core::OnDevice on(device_of(c));
            core::gpu_spendable_mem_info(&free_b, &total_b);
        }
        const uint64_t spare = c == 0 ? reserve + vision_extra : kSplitMargin;
        uint64_t taken = 0;
        for (int k = 0; k < c; ++k)
            if (device_of(k) == device_of(c)) taken += conv_for(k) + scratch(k);
        const uint64_t need = scratch(c) + spare + conv_for(c) + taken;
        if (need > free_b) {
            const std::string& label = flags_.gpus.cards[(size_t) c].label;
            return {model::Status::Error,
                    "gpu-mode split: --max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                        " MiB on " + label + " (layers " + std::to_string(cut_.begin(c)) + "-" + std::to_string(cut_.end(c) - 1) +
                        "), " + std::to_string(free_b >> 20) + " MiB available; lower --max-context or set gpu-share"};
        }
        pool_spares_.push_back(spare);
    }
    ctx_ = want;
    basalt::log::info("basalt museglimmer", "weights: %.2f GiB of %s over %d cards; context %lld x %d sessions",
                      (double) weight_bytes_ / (double) (1ull << 30),
                      g.atx ? "ATX GGUF" : g.native ? "GGUF" : pack_.has_stq ? "STQ_PAIR1 + NVFP4" : pack_.mx8 ? "MXFP8" : "NVFP4",
                      cut_.cards(),
                      (long long) ctx_, n_sess);
    return {};
}

}  // namespace basalt::models::museglimmer
