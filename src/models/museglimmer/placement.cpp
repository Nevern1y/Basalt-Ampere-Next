// Single-card placement: price the same page ranges and scratch that a session actually opens.
#include "models/museglimmer/model.hpp"

#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::museglimmer {

uint64_t pool_bytes(const Geometry& g, KvType kv, int64_t context, bool drafter, int rows, uint64_t gran, int l0, int l1,
                    int resident) {
    // PooledKv::add_cells aligns each K and V separately; ElasticArray maps each of the three ranges separately.
    // Without VMM the entire capacity is allocated at open, even for a very short conversation.
    uint64_t full = 0, ring = 0;
    for (int l = l0; l < l1; ++l) {
        const bool window = g.swa[(size_t) l];
        const uint64_t cell = kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd);
        (window ? ring : full) += 2 * ((cell + 15) & ~uint64_t(15));
    }
    const auto pages = [gran](uint64_t bytes) {
        return gran ? (bytes + gran - 1) / gran * gran : core::cuda_malloc_bytes(bytes);
    };
    const int64_t cap = ring_cells(g);
    uint64_t global = pages(full * context);
    if (hybrid_kv(kv)) {
        const auto journal = journal_config(g, kv, context, resident);
        global = pages(journal.fp16_bytes()) + pages(journal.int8_bytes()) + pages(journal.body_bytes()) + pages(journal.projection_bytes()) +
                 pages(journal.tier().workspace()) + pages(journal.tier().cache_bytes());
    }
    return (l0 == 0 ? pages(pool_fixed_bytes(g, drafter, rows)) : 0) + global +
           pages(ring * (gran ? std::min(context, cap) : cap));
}

Placement plan_placement(const Pack& pack, const model::LoadRequest& req, int64_t context, KvType kv, uint64_t gran,
                         const std::vector<core::DenseTensorDesc>& descs, core::DenseOffloadBudget budget) {
    const Geometry& g = pack.geo;
    const bool draft = req.draft && g.draft.layers > 0;
    const uint64_t fixed = budget.vram_required;
    const auto price = [&](int slots, bool streamed, int resident) {
        Placement p;
        p.resident = resident;
        p.slots = slots;
        p.rows = verify_rows(pack, slots, draft ? req.spec : 0, false, streamed);
        const uint64_t graphs = streamed && !g.atx_only ? 0 : kSessionGraphs;
        const auto backing = [&](int64_t positions) {
            return pool_bytes(g, kv, positions, draft, p.rows, gran, 0, g.n_layers, resident) + graphs;
        };
        // The scheduler can park other requests. One full conversation and all first windows are
        // alternative uses of the same pages, not simultaneous reservations. Fixed caches cannot share.
        p.pool = backing(context);
        if (slots > 1) {
            uint64_t each = gran && req.kv_pool ? backing(p.rows) : p.pool;
            if (gran && req.kv_pool && hybrid_kv(kv)) {
                const auto journal = journal_config(g, kv, context);
                const auto align = [gran](uint64_t n) { return (n + gran - 1) / gran * gran; };
                each += align(std::min(journal.body_bytes(), p.rows * journal.body_row())) + align(journal.projection_bytes()) +
                        align(std::min<uint64_t>(journal.int8_bytes(), p.rows * journal.recent_row()));
            }
            p.pool = std::max(p.pool, slots * each);
        }
        p.scratch = attach_bytes(pack, context, kv, slots, draft, p.rows, streamed);
        // Native solo sessions also load CUDA modules and create streams. The WDDM
        // working-set probe touches one allocation, not those lazy driver costs.
        budget.vram_required = fixed + p.pool + p.scratch + kCardSlack + slots * kSessionOwn;
        auto bounds = budget;
        if (resident) {
            const auto pinned = journal_config(g, kv, context, resident).tier().host_bytes();
            if (pinned > bounds.host_budget) {
                p.weights.host_shortfall = pinned - bounds.host_budget;
                return p;
            }
            bounds.host_budget -= pinned;
        }
        p.weights = core::plan_dense_offload(descs, bounds);
        // A whole staging slot bounds the largest promotion. Reclaim at approximately this
        // granularity instead of evicting all temporary weights on the first KV growth.
        if (streamed) p.weights.loan_region_bytes = p.weights.ring_slot_bytes;
        return p;
    };
    const auto choose = [&](int slots, int resident = 0) {
        Placement p = price(slots, false, resident);
        if (!p.weights.fits || !p.weights.streamed_ids.empty()) {
            // A DMA pass cannot be graph-captured or run beside a second pass through the same staging ring.
            // Use the smaller layout only when it actually streams; otherwise attach would allocate the larger one.
            Placement direct = price(slots, true, resident);
            if (!direct.weights.streamed_ids.empty()) return direct;
        }
        return p;
    };
    const int cap = std::max(1, req.sessions);
    if (kv == KvType::Hybrid4LSA) {
        if (req.kv_resident) return choose(1, (int) req.kv_resident);
        Placement best = choose(1);
        if (best.weights.fits && !best.weights.host_streamed_bytes) return best;
        const auto c = journal_config(g, kv, context);
        // Prefer the largest working set which eliminates target streaming.
        // If streaming is unavoidable, price the protected first layer and the
        // 25% minimum page budget. Diffuse queries can still read all host pages.
        uint64_t cost = best.weights.host_streamed_bytes;
        for (int64_t pages = c.tier().pages / 2; pages >= 32; pages /= 2) {
            const int keep = (int) pages * c.group;
            auto t = choose(1, keep);
            if (!t.weights.fits) continue;
            const auto candidate = journal_config(g, kv, context, keep).tier();
            const uint64_t archive = candidate.far() * candidate.layers * candidate.layer_bytes();
            const uint64_t expected = t.weights.host_streamed_bytes + archive / c.layers + (archive - archive / c.layers) / 4;
            if (!best.weights.fits || expected < cost) {
                best = std::move(t);
                cost = expected;
                if (!best.weights.host_streamed_bytes) break;
            }
        }
        return best;
    }
    if (!req.auto_sessions || cap == 1) return choose(cap);

    // Auto must not stream projections on every forward just to provision idle slots. Keep the largest
    // resident batch that fits. --max-running explicitly requests the concurrency/traffic trade-off instead.
    Placement best = choose(1);
    if (!best.weights.fits || !best.weights.streamed_ids.empty()) return best;
    int hi = cap;
    while (best.slots < hi) {
        const int mid = best.slots + (hi - best.slots + 1) / 2;
        Placement more = price(mid, false, 0);
        if (more.weights.fits && more.weights.streamed_ids.empty()) best = std::move(more);
        else hi = mid - 1;
    }
    return best;
}

}  // namespace basalt::models::museglimmer
