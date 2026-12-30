// Single-card placement: price the same page ranges and scratch that a session actually opens.
#include "models/museglimmer/model.hpp"

#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::museglimmer {

uint64_t pool_bytes(const Geometry& g, KvType kv, int64_t context, bool drafter, int rows, uint64_t gran, int l0, int l1) {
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
    return (l0 == 0 ? pages(pool_fixed_bytes(g, drafter, rows)) : 0) + pages(full * context) +
           pages(ring * (gran ? std::min(context, cap) : cap));
}

Placement plan_placement(const Pack& pack, const model::LoadRequest& req, int64_t context, KvType kv, uint64_t gran,
                         const std::vector<core::DenseTensorDesc>& descs, core::DenseOffloadBudget budget) {
    const Geometry& g = pack.geo;
    const bool draft = req.draft && g.draft.layers > 0;
    const uint64_t fixed = budget.vram_required;
    const auto price = [&](int slots, bool streamed) {
        Placement p;
        p.slots = slots;
        p.rows = verify_rows(pack, slots, draft ? req.spec : 0, false, streamed);
        const uint64_t graphs = streamed && !g.atx_only ? 0 : kSessionGraphs;
        const auto backing = [&](int64_t positions) {
            return pool_bytes(g, kv, positions, draft, p.rows, gran, 0, g.n_layers) + graphs;
        };
        // The scheduler can park other requests. One full conversation and all first windows are
        // alternative uses of the same pages, not simultaneous reservations. Fixed caches cannot share.
        p.pool = backing(context);
        if (slots > 1) {
            const uint64_t each = gran && req.kv_pool ? backing(p.rows) : p.pool;
            p.pool = std::max(p.pool, slots * each);
        }
        p.scratch = attach_bytes(pack, context, kv, slots, draft, p.rows, streamed);
        // Native solo sessions also load CUDA modules and create streams. The WDDM
        // working-set probe touches one allocation, not those lazy driver costs.
        budget.vram_required = fixed + p.pool + p.scratch + kCardSlack + slots * kSessionOwn;
        p.weights = core::plan_dense_offload(descs, budget);
        // A whole staging slot bounds the largest promotion. Reclaim at approximately this
        // granularity instead of evicting all temporary weights on the first KV growth.
        if (streamed) p.weights.loan_region_bytes = p.weights.ring_slot_bytes;
        return p;
    };
    const auto choose = [&](int slots) {
        Placement p = price(slots, false);
        if (!p.weights.fits || !p.weights.streamed_ids.empty()) {
            // A DMA pass cannot be graph-captured or run beside a second pass through the same staging ring.
            // Use the smaller layout only when it actually streams; otherwise attach would allocate the larger one.
            Placement direct = price(slots, true);
            if (!direct.weights.streamed_ids.empty()) return direct;
        }
        return p;
    };
    const int cap = std::max(1, req.sessions);
    if (!req.auto_sessions || cap == 1) return choose(cap);

    // Auto must not stream projections on every forward just to provision idle slots. Keep the largest
    // resident batch that fits. --max-running explicitly requests the concurrency/traffic trade-off instead.
    Placement best = choose(1);
    if (!best.weights.fits || !best.weights.streamed_ids.empty()) return best;
    int hi = cap;
    while (best.slots < hi) {
        const int mid = best.slots + (hi - best.slots + 1) / 2;
        Placement more = price(mid, false);
        if (more.weights.fits && more.weights.streamed_ids.empty()) best = std::move(more);
        else hi = mid - 1;
    }
    return best;
}

}  // namespace basalt::models::museglimmer
