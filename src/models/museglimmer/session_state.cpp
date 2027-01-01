// src/models/museglimmer/session_state.cpp - a Muse Glimmer session's state out of the forward: the rings' checkpoints, the
// global layers' cells, the KV pool's growth and trim.
#include "models/museglimmer/session_internal.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/phase_budget.hpp"
#include "basalt/core/diag.hpp"

namespace basalt::models::museglimmer {

size_t Session::running_bytes_at(int64_t pos) const {
    size_t n = journal_.active() ? journal_.config().checkpoint(pos) : 0;
    for (int c = 0; c < m_.cut().cards(); ++c)   // a card's rings in one range
        for (int l = m_.cut().begin(c); l < m_.cut().end(c); ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) std::min<int64_t>(pos, g_.window) * (size_t) caches_[(size_t) l].cs;
                break;
            }
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "museglimmer: checkpoint outside the context"};
    const int64_t margin = prompt_chunk(g_);
    const int64_t written = std::max<int64_t>((int64_t) hist_.size(), tail_pos_ + 1);
    if (save && written - pos > margin)
        return {model::Status::Error, "museglimmer: the rings have moved on more than " + std::to_string(margin) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "museglimmer: a checkpoint past the session's position"};
    st.head.clear();
    st.regions.clear();
    st.peer_regions.clear();
    st.further.clear();
    if (journal_.active()) journal_.checkpoint(pos, st);
    for (int card = 0; card < m_.cut().cards(); ++card) {
        // a later card's rings: the first one's in peer_regions, the rest's in further
        std::vector<core::DeviceRegion> regions;
        bool rings_done = false;
        for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l)
            if (g_.swa[(size_t) l]) {
                // cells pos - window .. pos - 1 in ring order: a run to the ring's end, then its start (two pieces at every
                // position; the second is empty when the run does not wrap). Before the window fills, the cells of the
                // negative positions are ones a later row writes before it reads them. Rings side by side in one range (the
                // KV pool): the same two runs hold every window layer's cells.
                const SegKv& c = caches_[(size_t) l];
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
                if (pos < g_.window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                    regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                regions.push_back({base, (size_t) (w - run) * c.cs});
            }
        if (card == 0) {
            st.regions.insert(st.regions.end(), regions.begin(), regions.end());
        } else if (card == 1) {
            st.peer_regions = std::move(regions);
            st.peer_stream = sh_->split->cards[1].stream;
            st.peer_device = m_.device_of(1);
        } else {
            core::RunningState::LaterCard later;
            later.regions = std::move(regions);
            later.stream = sh_->split->cards[(size_t) card].stream;
            later.device = m_.device_of(card);
            st.further.push_back(std::move(later));
        }
    }
    st.stream = stream_;
    return {};
}

bool Session::rewind_reply(int64_t prefix) {
    // A linear verification can have written more cells than the batch returned to the
    // client. Count *all* those writes against the ring margin, not just accepted rows.
    if (!g_.atx_only || stale_ || tail_pos_ >= 0 || prefix < 1 || prefix > (int64_t) hist_.size() ||
        (int64_t) hist_.size() - prefix > prompt_chunk(g_)) return false;
    head_rows_ = 0;
    return running_restored(prefix, nullptr).ok();
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (journal_.active()) journal_.truncate(pos);
    tail_pos_ = -1;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    // The positional prefix is still this session's on a rewind. Keep its surviving DFlash
    // cells as well. A park/restore or a released slot has already invalidated them.
    if (ds_) {
        const int64_t from = ds_->from;
        const bool live = !stale_ && from < pos && pos <= ds_->end;
        draft_reset(pos);
        if (live) ds_->from = from;
    }
    stale_ = false;
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    if (journal_.active()) return journal_.parked_bytes(positions);
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += 2 * (size_t) positions * cell_bytes();
    return n;
}

// A global layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !split_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    kv.clear();
    if (journal_.active()) {
        if (!journal_.save(kv.emplace_back(), positions)) return {model::Status::Error, "museglimmer: cannot park hybrid KV"};
        return {};
    }
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        k.v.resize_for_overwrite(run);
        const core::OnDevice on(m_.device_of(m_.card_of(l)));   // [split] the cells' card: its pool maps them for it alone
        if (!down(caches_[(size_t) l].k, k.k) || !down(caches_[(size_t) l].v, k.v))
            return {model::Status::Error, "museglimmer: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (journal_.active()) {
        if (model::Result b = kv_back(positions); !b.ok()) return b;
        if (kv.size() != 1 || cudaStreamSynchronize(stream_) != cudaSuccess || !journal_.restore(kv.front(), positions))
            return {model::Status::Error, "museglimmer: invalid hybrid KV snapshot"};
        tail_pos_ = -1;
        draft_reset(positions);
        return {};
    }
    // Reject an incompatible last layer before touching even the first live cell.
    const size_t run = (size_t) positions * cell_bytes();
    const size_t global = (size_t) std::count(g_.swa.begin(), g_.swa.end(), false);
    if (kv.size() != global || std::any_of(kv.begin(), kv.end(), [&](const auto& layer) {
            return layer.format != cell_format() || layer.cells != positions || layer.heads != g_.n_kv ||
                   layer.head_dim != g_.hd || layer.page_size != 1 || layer.k.size() != run || layer.v.size() != run;
        })) return {model::Status::Error, "museglimmer: a parked conversation has other caches"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !split_sync())
        return {model::Status::Error, "museglimmer: a card's stream failed"};
    tail_pos_ = -1;
    draft_reset(positions);
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        const core::OnDevice on(m_.device_of(m_.card_of(l)));
        if (!up(caches_[(size_t) l].k, kv[i].k) || !up(caches_[(size_t) l].v, kv[i].v))
            return {model::Status::Error, "museglimmer: writing a cache back failed"};
        ++i;
    }
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    positions = std::min(positions, m_.context());
    auto* trace = core::window_trace::active;
    const auto t = trace ? core::window_trace::Clock::now() : core::window_trace::Clock::time_point{};
    auto& sm = m_.streamer();
    for (int c = 0; c < m_.cut().cards(); ++c) {
        const core::OnDevice on(m_.device_of(c));
        auto& pool = pooled_[(size_t) c];
        const uint64_t reserve = c == 0 ? m_.card_spare() : 0;
        const auto measure = [reserve] { return core::PhaseBudget{core::gpu_placement_budget().spendable, reserve}; };
        uint64_t late = 0;
        for (;;) {
            const uint64_t growth = pool.growth(positions);
            const bool tier = journal_.tiers().host() && !journal_.tiers().archived() && pool.backed();
            // A competing WDDM allocation can arrive in the middle of an already
            // backed prompt, or between two decode windows in the same granule.
            if (growth || (reserve && platform::gpu_memory_pages() && (tier || sm.loan_bytes()))) {
                const uint64_t budget = sm.loan_bytes() ? m_.projection_room(growth) : 0;
                uint64_t missing = 0;
                const auto rc = sm.reclaim_for_growth(budget, growth, measure, missing, late);
                if (rc != cudaSuccess) return {model::Status::Error, "museglimmer: cannot return projection memory to KV"};
                if (tier && (missing || late)) {
                    if (auto r = release_body(); !r.ok()) return r;
                    late = 0;
                    continue;  // remeasure physical room and the smaller growth, not a predicted refund
                }
                if (missing)
                    return {model::Status::Refused, "museglimmer: insufficient VRAM for KV growth (" +
                            std::to_string(1 + ((missing - 1) >> 20)) + " MiB short beside the " +
                            std::to_string(reserve >> 20) + " MiB reserve)"};
            }
            bool refused = false;
            std::string err;
            if (pool.back(positions, m_.kv_pool(c), m_.clear_stream(c), refused, err, reserve, &late, true)) break;
            if (!late || (!sm.loan_bytes() && !tier))
                return {refused ? model::Status::Refused : model::Status::Error, "museglimmer: " + err};
        }
    }
    if (trace && sm.active()) trace->w.dense.kv_us += core::window_trace::us(t, core::window_trace::Clock::now());
    return {};
}

model::Result Session::release_body() {
    uint64_t released = 0;
    if (!journal_.reclaim_if_needed(pooled_.front(), m_.kv_pool(), stream_, released))
        return {model::Status::Error, "museglimmer: cannot safely move sealed KV to the host archive"};
    if (released) basalt::log::info("basalt dense", "KV reclaim: released_B=%llu; sealed pages in pinned RAM",
                                     (unsigned long long) released);
    return {};
}

void Session::report_lsa() {
    core::LsaCounters counts{};
    if (!journal_.tiers().host() || !pooled_[0].backed()) return;
    if (!journal_.tiers().stats(counts)) {
        kv_metrics_valid_ = false;
        basalt::log::warn("basalt dense", "cannot read KV transfer counters");
        return;
    }
    kv_fills_ += counts.transfers;
    if (counts.probes)
        basalt::log::info("basalt dense", "LSA: %llu/%llu page visits; %llu queries, %llu entropy and %llu mass fallbacks; %llu cache hits, %llu fills, %llu mapped, %llu stride reuses",
                          counts.selected, counts.considered, counts.probes, counts.diffuse, counts.expanded,
                          counts.hits, counts.transfers, counts.mapped, counts.reused);
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    // A single-slot request releases its predecessor's room before prefill.
    // Sample cumulative totals here, not in the timed decode or graph capture.
    if (core::diagnostics().profile && pooled_.size() == 1 && pooled_[0].backed()) {
        core::LsaCounters stats{};
        if (!journal_.tiers().host() || journal_.tiers().stats(stats)) {
            basalt::log::info("basalt profile", "dense_totals replays=%llu probes=%llu entropy=%llu mass=%llu",
                              (unsigned long long) replays_, stats.probes, stats.diffuse, stats.expanded);
        } else basalt::log::warn("basalt profile", "cannot read dense totals");
    }
    if (journal_.active() && positions < pooled_[0].backed()) journal_.truncate(positions);
    if (positions <= tail_pos_) tail_pos_ = -1;
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        report_lsa();
        split_sync();
        graphs_.clear();
        direct_.clear();
        split_graphs_.clear();
        draft_reset(0);   // the drafter's rings go with the fixed region
    }
    for (int c = 0; c < m_.cut().cards(); ++c) {
        const core::OnDevice on(m_.device_of(c));
        pooled_[(size_t) c].trim(positions, m_.kv_pool(c));
    }
    if (positions <= 0) journal_.parked();
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty() || pooled_[0].empty()) return {};
    uint64_t free = 0, budget = 0, backing = 0;
    for (int c = 0; c < m_.cut().cards(); ++c) {
        free += m_.kv_pool(c).pool.free();
        budget += m_.kv_pool(c).pool.budget();
        backing += pooled_[(size_t) c].backing();
    }
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)", (double) free / 1048576.0,
                  (double) budget / 1048576.0, (long long) pooled_[0].backed(), (double) backing / 1048576.0);
    return line;
}

}  // namespace basalt::models::museglimmer
