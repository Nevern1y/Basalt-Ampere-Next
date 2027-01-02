// src/core/dense_weight_streamer.cpp - see include/basalt/core/dense_weight_streamer.hpp.
#include "basalt/core/dense_weight_streamer.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/phase_budget.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core {
namespace {

uint64_t align256(uint64_t n) noexcept { return n > UINT64_MAX - 255 ? UINT64_MAX : (n + 255u) & ~uint64_t(255u); }

uint64_t effective_vram_bytes(const DenseTensorDesc& d) noexcept {
    return d.vram_bytes != 0 ? d.vram_bytes : align256(d.bytes);
}

uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b;
}

// A packed tensor has no independent page cost. Removing one may free zero pages, or
// cross a page boundary shared with the next tensor. The allocation uses the same stride.
struct ResidentCost {
    uint64_t separate = 0, arena = 0;

    uint64_t bytes() const noexcept {
        return arena > UINT64_MAX - (2ull << 20) ? UINT64_MAX : sat_add(separate, cuda_malloc_bytes(arena));
    }
    void add(const DenseTensorDesc& d) noexcept {
        if (d.packed) arena = sat_add(arena, align256(d.bytes));
        else separate = sat_add(separate, effective_vram_bytes(d));
    }
    uint64_t spill(const DenseTensorDesc& d) noexcept {
        if (d.packed) arena -= align256(d.bytes);
        else separate -= effective_vram_bytes(d);
        return bytes();
    }
};

// Coalesce only when it saves physical pages. Small slots already share pages in CUDA's allocator.
uint64_t ring_charge(uint64_t stride, int slots) noexcept {
    if (!stride || stride > UINT64_MAX / (uint64_t) slots - (2ull << 20)) return UINT64_MAX;
    return std::min(cuda_malloc_bytes(stride * (uint64_t) slots), cuda_malloc_bytes(stride) * (uint64_t) slots);
}

struct RingSpec {
    int slots = 0;
    uint64_t slot_bytes = 0;
    uint64_t vram_bytes = 0;
};

RingSpec compute_ring_spec(size_t count, uint64_t max_payload, const DenseOffloadBudget& budget) noexcept {
    RingSpec rs;
    if (count == 0 || max_payload == 0) return rs;
    rs.slot_bytes = align256(max_payload);
    const int min_s = std::clamp(budget.min_ring_slots, 1, DenseWeightStreamer::kMaxSlots);
    const int max_s = std::clamp(budget.max_ring_slots, min_s, DenseWeightStreamer::kMaxSlots);
    const int cap_by_count = static_cast<int>(std::min<size_t>(count, static_cast<size_t>(max_s)));
    int slots = (count == 1) ? 1 : cap_by_count;
    const int floor_s = std::min(cap_by_count, min_s);
    while (slots > floor_s && ring_charge(rs.slot_bytes, slots) > budget.ring_vram_cap) {
        --slots;
    }
    rs.slots = slots;
    rs.vram_bytes = ring_charge(rs.slot_bytes, slots);
    return rs;
}

bool by_spill_order(const DenseTensorDesc* a, const DenseTensorDesc* b) noexcept {
    if (a->priority != b->priority) return a->priority < b->priority;
    if (a->bytes != b->bytes) return a->bytes < b->bytes;
    return a->id < b->id;
}

// Only the last, partially spilled equivalence class can be rearranged for free.
// Equal payload alone is insufficient: a different allocator charge/arena changes
// feasibility. Space transfers by intervening work (resident projections included).
void space_transfers(const std::vector<DenseTensorDesc>& descs, const std::vector<const DenseTensorDesc*>& order,
                     std::span<uint32_t> ids) {
    if (ids.empty() || ids.size() == order.size()) return;
    const size_t count = ids.size();
    const auto& last = *order[count - 1];
    const auto same = [&](const DenseTensorDesc* d) {
        return d->priority == last.priority && d->bytes == last.bytes && d->packed == last.packed &&
               effective_vram_bytes(*d) == effective_vram_bytes(last);
    };
    size_t lo = count - 1, hi = count;
    while (lo && same(order[lo - 1])) --lo;
    while (hi < order.size() && same(order[hi])) ++hi;
    if (hi == count || hi - lo < 2) return;
    std::vector<uint64_t> centers;
    centers.reserve(hi - lo);
    uint64_t work = 0;
    for (const auto& d : descs) {
        if (&d == order[lo + centers.size()]) {
            centers.push_back(sat_add(work, d.bytes / 2));
            if (centers.size() == hi - lo) break;
        }
        if (!d.allow_mapped && d.id >= order[lo]->id) work = sat_add(work, d.bytes);
    }
    if (centers.size() != hi - lo || centers.back() == UINT64_MAX) return;
    const size_t selected = count - lo;
    const double span = double(centers.back()) + double(last.bytes) * .5;
    size_t j = 0;
    for (size_t i = 0; i < selected; ++i, ++j) {
        const double target = (double(i) + .5) * span / double(selected);
        const size_t limit = centers.size() - (selected - i);
        while (j < limit && double(centers[j]) + double(centers[j + 1]) < 2 * target) ++j;
        ids[lo + i] = order[lo + j]->id;
    }
}

}  // namespace

uint64_t DenseOffloadPlan::make_revocable(const std::vector<DenseTensorDesc>& descs, uint64_t host_budget, uint64_t target) {
    // A one-reader ring need not support two concurrent holds. Never introduce a new
    // execution mode, change concurrency, or trade mandatory host space for a loan.
    if (!fits || !target || !loan_region_bytes || ring_slots < 2) return 0;
    const uint64_t used = host_mapped_bytes + host_streamed_bytes;
    if (used >= host_budget) return 0;
    uint64_t left = host_budget - used;
    std::vector<const DenseTensorDesc*> candidates;
    auto sid = streamed_ids.begin();
    for (const auto& d : descs) {
        if (sid != streamed_ids.end() && *sid == d.id) {
            ++sid;
        } else if (!d.must_resident && !d.allow_mapped && d.bytes && d.bytes <= left) {
            candidates.push_back(&d);
        }
    }
    std::sort(candidates.begin(), candidates.end(), by_spill_order);
    // A larger projection can initially cost more in staging than it frees. Evaluate
    // complete prefixes, retaining the best feasible one even if the target is too high.
    const uint64_t before = vram_weights_bytes + ring_vram_bytes;
    ResidentCost resident{vram_weights_bytes - cuda_malloc_bytes(arena_bytes), arena_bytes};
    uint64_t slot = ring_slot_bytes, saved = 0;
    size_t count = 0, best = 0;
    bool skipped = false;
    for (const auto* d : candidates) {
        if (d->bytes > left) {
            skipped = true;
            continue;
        }
        left -= d->bytes;
        candidates[count++] = d;
        slot = std::max(slot, align256(d->bytes));
        const uint64_t ring = ring_charge(slot, ring_slots);
        const uint64_t weights = resident.spill(*d);
        const uint64_t charge = sat_add(weights, ring);
        if (charge >= before - saved) continue;
        saved = before - charge;
        best = count;
        vram_weights_bytes = weights;
        arena_bytes = resident.arena;
        ring_vram_bytes = ring;
        ring_slot_bytes = loan_region_bytes = slot;
        host_streamed_bytes = host_budget - left - host_mapped_bytes;
        if (saved >= target) break;
    }
    if (best) {
        const auto mandatory = streamed_ids.size();
        streamed_ids.reserve(mandatory + best);
        for (size_t i = 0; i < best; ++i) streamed_ids.push_back(candidates[i]->id);
        if (!skipped) space_transfers(descs, candidates, std::span<uint32_t>(streamed_ids).subspan(mandatory));
        std::sort(streamed_ids.begin(), streamed_ids.end());
    }
    return saved;
}

uint64_t compute_dense_host_budget(uint64_t ram_budget, bool ram_known, uint64_t pin_budget, bool pin_known,
                                   uint64_t user_limit) noexcept {
    // Fail closed when neither OS probe succeeded: without telemetry, allow only an explicit user limit.
    if (!ram_known && !pin_known) return user_limit;
    uint64_t limit = std::numeric_limits<uint64_t>::max();
    if (ram_known) limit = std::min(limit, ram_budget);
    if (pin_known) limit = std::min(limit, pin_budget);
    if (user_limit > 0) limit = std::min(limit, user_limit);
    return limit;
}

uint64_t safe_dense_host_budget(int device, uint64_t user_limit) {
    bool ram_known = false;
    const uint64_t ram_lim = platform::ram_budget(&ram_known, /*pinned=*/true);
    bool pin_known = false;
    uint64_t pin_lim = 0;
    if constexpr (platform::kBoundHostRegistration) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            std::string why;
            pin_known = platform::pin_budget(pin_lim, why, prop.luid, prop.luidDeviceNodeMask, platform::PinMapping::Shared);
        } else {
            (void) cudaGetLastError();
        }
    }
    return compute_dense_host_budget(ram_lim, ram_known, pin_lim, pin_known, user_limit);
}

namespace {
uint64_t available_for_dense() {
    size_t free = 0, total = 0;
    return gpu_mem_info(&free, &total) == cudaSuccess ? free : 0;
}
}  // namespace

bool measure_dense_room(uint64_t working_set, uint64_t& room, std::string& err) {
    if constexpr (!platform::kBoundHostRegistration) return true;
    if (!working_set) return true;
    // An untouched cudaMalloc is charged to the process but not necessarily resident. A one-byte write
    // makes the allocation resident without transferring the weight payload or filling the whole buffer.
    if (working_set > room || cuda_malloc_bytes(working_set) > room) {
        err = "insufficient VRAM for the planned resident working set";
        return false;
    }
    void* probe = nullptr;
    cudaError_t status = cudaMalloc(&probe, (size_t) working_set);
    if (status == cudaSuccess) status = cudaMemset(probe, 0, 1);
    if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
    size_t free = 0, total = 0;
    if (status == cudaSuccess) status = gpu_mem_info(&free, &total);
    if (probe) {
        const auto released = cudaFree(probe);
        if (status == cudaSuccess) status = released;
    }
    if (status != cudaSuccess || !total) {
        err = "cannot measure resident VRAM";
        if (status != cudaSuccess) err += std::string(": ") + cudaGetErrorString(status);
        return false;
    }
    room = std::min(room, sat_add(working_set, free));
    return true;
}

DenseOffloadPlan plan_dense_offload(const std::vector<DenseTensorDesc>& descs, const DenseOffloadBudget& budget) {
    DenseOffloadPlan plan;
    ResidentCost resident;
    for (const auto& d : descs) resident.add(d);
    const uint64_t total_vram = resident.bytes();
    if (sat_add(total_vram, budget.vram_required) == UINT64_MAX) {
        plan.vram_shortfall = UINT64_MAX;
        return plan;
    }
    plan.arena_bytes = resident.arena;

    // Zero-overhead fast path: every weight fits alongside non-weight VRAM requirements.
    if (sat_add(budget.vram_required, total_vram) <= budget.vram_free) {
        plan.fits = true;
        plan.vram_weights_bytes = total_vram;
        return plan;
    }

    std::vector<const DenseTensorDesc*> mapped_cands;
    std::vector<const DenseTensorDesc*> stream_cands;
    for (const DenseTensorDesc& d : descs) {
        if (d.must_resident || d.bytes == 0) continue;
        if (d.allow_mapped) mapped_cands.push_back(&d);
        else stream_cands.push_back(&d);
    }
    std::sort(mapped_cands.begin(), mapped_cands.end(), by_spill_order);
    std::sort(stream_cands.begin(), stream_cands.end(), by_spill_order);

    uint64_t remaining_vram = total_vram;
    uint64_t host_used = 0;
    bool host_blocked = false;
    std::vector<const DenseTensorDesc*> skipped_for_host;

    // Pass 1: zero-copy mapped tables (e.g. sparse row-indexed embeddings).
    for (const DenseTensorDesc* d : mapped_cands) {
        if (sat_add(budget.vram_required, remaining_vram) <= budget.vram_free) break;
        if (d->bytes > budget.host_budget - std::min(host_used, budget.host_budget)) {
            host_blocked = true;
            skipped_for_host.push_back(d);
            continue;
        }
        plan.mapped_ids.push_back(d->id);
        remaining_vram = resident.spill(*d);
        plan.arena_bytes = resident.arena;
        plan.host_mapped_bytes = sat_add(plan.host_mapped_bytes, d->bytes);
        host_used = sat_add(host_used, d->bytes);
    }

    if (sat_add(budget.vram_required, remaining_vram) <= budget.vram_free) {
        plan.fits = true;
        plan.vram_weights_bytes = remaining_vram;
        return plan;
    }

    // Pass 2: DMA-streamed projections, smallest lowest-priority first to minimize staging-slot bytes.
    uint64_t max_payload = 0;
    RingSpec rs;
    for (const DenseTensorDesc* d : stream_cands) {
        if (sat_add(sat_add(budget.vram_required, remaining_vram), rs.vram_bytes) <= budget.vram_free) break;
        if (d->bytes > budget.host_budget - std::min(host_used, budget.host_budget)) {
            host_blocked = true;
            skipped_for_host.push_back(d);
            continue;
        }
        plan.streamed_ids.push_back(d->id);
        remaining_vram = resident.spill(*d);
        plan.arena_bytes = resident.arena;
        plan.host_streamed_bytes = sat_add(plan.host_streamed_bytes, d->bytes);
        host_used = sat_add(host_used, d->bytes);
        max_payload = std::max(max_payload, d->bytes);
        rs = compute_ring_spec(plan.streamed_ids.size(), max_payload, budget);
    }

    // Keep the preferred overlap whenever it fits. At a hard resource boundary, try the
    // remaining legal depths before refusing a plan that could serve every simultaneous reader.
    const int floor = std::min(rs.slots, std::max(1, budget.min_ring_slots));
    while (rs.slots > floor && sat_add(sat_add(budget.vram_required, remaining_vram), rs.vram_bytes) > budget.vram_free) {
        --rs.slots;
        rs.vram_bytes = ring_charge(rs.slot_bytes, rs.slots);
    }
    if (!host_blocked) space_transfers(descs, stream_cands, plan.streamed_ids);
    std::sort(plan.streamed_ids.begin(), plan.streamed_ids.end());
    plan.vram_weights_bytes = remaining_vram;
    plan.ring_slots = rs.slots;
    plan.ring_slot_bytes = rs.slot_bytes;
    plan.ring_vram_bytes = rs.vram_bytes;

    const uint64_t need_total = sat_add(sat_add(budget.vram_required, remaining_vram), rs.vram_bytes);
    if (need_total <= budget.vram_free) {
        plan.fits = true;
        return plan;
    }

    plan.fits = false;
    plan.vram_shortfall = need_total - budget.vram_free;

    if (host_blocked) {
        // Compute how much extra host RAM would have satisfied VRAM if the host cap had not blocked candidates.
        std::sort(skipped_for_host.begin(), skipped_for_host.end(), by_spill_order);
        uint64_t sim_rem_vram = remaining_vram;
        uint64_t sim_host = host_used;
        size_t sim_stream_count = plan.streamed_ids.size();
        uint64_t sim_max_payload = max_payload;
        RingSpec sim_rs = rs;
        for (const DenseTensorDesc* d : skipped_for_host) {
            if (sat_add(sat_add(budget.vram_required, sim_rem_vram), sim_rs.vram_bytes) <= budget.vram_free) break;
            sim_rem_vram = resident.spill(*d);
            sim_host = sat_add(sim_host, d->bytes);
            if (!d->allow_mapped) {
                ++sim_stream_count;
                sim_max_payload = std::max(sim_max_payload, d->bytes);
                sim_rs = compute_ring_spec(sim_stream_count, sim_max_payload, budget);
            }
        }
        const uint64_t sim_need = sat_add(sat_add(budget.vram_required, sim_rem_vram), sim_rs.vram_bytes);
        if (sim_need <= budget.vram_free) {
            plan.host_shortfall = sim_host > budget.host_budget ? sim_host - budget.host_budget : 1;
        } else {
            plan.vram_shortfall = std::min(plan.vram_shortfall, sim_need - budget.vram_free);
            plan.host_shortfall = sim_host > budget.host_budget ? sim_host - budget.host_budget : 0;
        }
    }

    return plan;
}

// Event storage belongs to the ring, never to a captured graph. Read timestamps only at
// existing completion points. The drafter's lookahead belongs to the following target pass.
struct DenseWeightStreamer::Profile {
    struct Span {
        cudaEvent_t begin = nullptr, end = nullptr;
        DenseStage stage = DenseStage::idle;
        float start = 0, stop = 0;
    };
    struct Tail final : window_trace::Deferred {
        Span spans[2]{};   // optional compaction, then commit
        void collect(window_trace::Dense& d) noexcept override {
            for (const Span& s : spans) {
                if (s.stage == DenseStage::idle) continue;
                float ms = 0;
                const auto rc = cudaEventElapsedTime(&ms, s.begin, s.end);
                if (rc == cudaSuccess) d.ms[(size_t) s.stage] += ms;
                else {
                    // A terminal request need not have a later synchronization point.
                    // Do not stall its reply or report a missing interval as zero.
                    d.ms[(size_t) s.stage] = -1;
                    if (rc == cudaErrorNotReady) ++d.pending;
                    else ++d.dropped;
                }
            }
        }
        ~Tail() override {
            for (const auto& s : spans) {
                if (s.begin) cudaEventDestroy(s.begin);
                if (s.end) cudaEventDestroy(s.end);
            }
        }
    };
    std::vector<Span> spans;
    size_t count = 0;
    Span* current = nullptr;
    window_trace::Dense data;
    explicit Profile(size_t n) : spans(std::min<size_t>(8192, 256 + n * 8)) {}
    ~Profile() {
        for (auto& s : spans) {
            if (s.begin) cudaEventDestroy(s.begin);
            if (s.end) cudaEventDestroy(s.end);
        }
    }
    Span* start(DenseStage stage, cudaStream_t st) noexcept {
        if (count == spans.size()) { ++data.dropped; return nullptr; }
        auto& s = spans[count];
        if ((!s.begin && cudaEventCreate(&s.begin) != cudaSuccess) || (!s.end && cudaEventCreate(&s.end) != cudaSuccess) ||
            cudaEventRecord(s.begin, st) != cudaSuccess) {
            ++data.dropped;
            return nullptr;
        }
        s.stage = stage;
        ++count;
        return &s;
    }
    void stop(Span* s, cudaStream_t st) noexcept {
        if (s && cudaEventRecord(s->end, st) != cudaSuccess) { s->stage = DenseStage::idle; ++data.dropped; }
    }
    void transfer(uint64_t bytes, bool refill, window_trace::Clock::time_point begin) noexcept {
        data.h2d += bytes;
        data.refill += refill ? bytes : 0;
        ++data.transfers;
        data.enqueue_us += window_trace::us(begin, window_trace::Clock::now());
    }
    void collect() noexcept {
        if (current) { ++data.dropped; current = nullptr; }
        // A single DMA producer and serialized compute yield two time-ordered lists. Their
        // intersection, not a sum of overlapping timers, is the useful overlap.
        size_t compute = 0;
        bool first = true;
        for (size_t i = 0; i < count; ++i) {
            auto& s = spans[i];
            if (s.stage == DenseStage::idle) continue;
            if (cudaEventQuery(s.end) != cudaSuccess ||
                cudaEventElapsedTime(&s.start, spans[0].begin, s.begin) != cudaSuccess ||
                cudaEventElapsedTime(&s.stop, spans[0].begin, s.end) != cudaSuccess) {
                ++data.dropped;
                s.stage = DenseStage::idle;
                continue;
            }
            data.ms[(size_t) s.stage] += s.stop - s.start;
            if (s.stage == DenseStage::h2d || s.stage == DenseStage::refill) {
                if (first) data.first_ms = s.start;
                first = false;
                data.last_ms = s.stop;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const auto& s = spans[i];
            if (s.stage != DenseStage::h2d) continue;
            while (compute < count) {
                const auto& c = spans[compute];
                if (c.stage <= DenseStage::ready || c.stop <= s.start) { ++compute; continue; }
                if (c.start >= s.stop) break;
                data.overlap_ms += std::max(0.f, std::min(c.stop, s.stop) - std::max(c.start, s.start));
                if (c.stop > s.stop) break;
                ++compute;
            }
        }
        if (auto* w = window_trace::active) {
            auto& d = w->w.dense;
            for (size_t i = 0; i < data.ms.size(); ++i) d.ms[i] += data.ms[i];
            d.transfers += data.transfers;
            d.h2d += data.h2d;
            d.refill += data.refill;
            d.wasted += data.wasted;
            d.cached += data.cached;
            d.resident += data.resident;
            d.enqueue_us += data.enqueue_us;
            d.reclaim_us += data.reclaim_us;
            d.overlap_ms += data.overlap_ms;
            d.first_ms = data.first_ms;
            d.last_ms = data.last_ms;
            d.dropped += data.dropped;
        }
        data = {};
        count = 0;
    }
};

DenseWeightStreamer::DenseWeightStreamer() = default;

void DenseWeightStreamer::mark(DenseStage stage, cudaStream_t st) noexcept {
    profile_->stop(profile_->current, st);
    profile_->current = stage != DenseStage::idle ? profile_->start(stage, st) : nullptr;
}

void DenseWeightStreamer::resident_read(uint64_t bytes) noexcept { profile_->data.resident += bytes; }

void DenseWeightStreamer::profile_collect() noexcept {
    if (!profile_ || (!profile_->count && !profile_->data.dropped && !profile_->data.cached && !profile_->data.reclaim_us)) return;
    if (auto* w = window_trace::active) {
        w->w.dense.generation = generation_;
        w->w.dense.loan = loan_charge_;
    }
    profile_->collect();
}

void DenseWeightStreamer::profile_defer_tail() noexcept {
    if (!profile_) return;
    auto& p = *profile_;
    if (auto* entry = window_trace::active) {
        auto& d = entry->w.dense;
        d.dropped += p.data.dropped;
        if (p.count && p.count <= 2 && !p.current && !entry->tail) {
            auto* tail = new (std::nothrow) Profile::Tail;
            if (tail) {
                for (size_t i = 0; i < p.count; ++i) std::swap(p.spans[i], tail->spans[i]);
                entry->tail.reset(tail);
            } else d.dropped += (unsigned) p.count;
        } else d.dropped += (unsigned) p.count;
    }
    p.count = 0;
    p.current = nullptr;
    p.data = {};
}

DenseWeightStreamer::~DenseWeightStreamer() { release(); }

bool DenseWeightStreamer::init(int device, const DenseOffloadPlan& plan, const std::vector<DenseTensorDesc>& all_descs,
                               std::string& err) {
    release();
    if (plan.streamed_ids.empty()) {
        if (diagnostics().profile) {
            device_ = device;
            profile_ = std::make_unique<Profile>(all_descs.size());
        }
        return true;
    }
    if (device < 0) {
        err = "dense weight streamer: invalid CUDA device ordinal";
        return false;
    }
    if (plan.ring_slots < 1 || plan.ring_slots > kMaxSlots || plan.ring_slot_bytes == 0) {
        err = "dense weight streamer: invalid staging ring configuration";
        return false;
    }

    std::unordered_map<uint32_t, uint64_t> desc_bytes;
    desc_bytes.reserve(all_descs.size());
    for (const DenseTensorDesc& d : all_descs) desc_bytes[d.id] = d.bytes;

    std::vector<uint32_t> sorted_ids = plan.streamed_ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());
    for (size_t i = 0; i < sorted_ids.size(); ++i) {
        if (i > 0 && sorted_ids[i] == sorted_ids[i - 1]) {
            err = "dense weight streamer: duplicate tensor id in offload plan";
            return false;
        }
        const auto it = desc_bytes.find(sorted_ids[i]);
        if (it == desc_bytes.end() || it->second == 0) {
            err = "dense weight streamer: missing or empty tensor descriptor for id " + std::to_string(sorted_ids[i]);
            return false;
        }
        if (it->second > plan.ring_slot_bytes) {
            err = "dense weight streamer: tensor id " + std::to_string(sorted_ids[i]) + " exceeds staging slot bytes";
            return false;
        }
    }

    const OnDevice on(device);
    const uint64_t expected_ring_vram = ring_charge(plan.ring_slot_bytes, plan.ring_slots);
    if (expected_ring_vram == UINT64_MAX || plan.ring_slot_bytes % 256 || expected_ring_vram > available_for_dense()) {
        err = "dense weight streamer: insufficient spendable VRAM for " +
              std::to_string(static_cast<unsigned long long>(expected_ring_vram >> 20)) + " MiB staging ring";
        return false;
    }

    device_ = device;
    n_slots_ = plan.ring_slots;
    slot_bytes_ = plan.ring_slot_bytes;
    ring_vram_bytes_ = expected_ring_vram;

    const auto fail = [&](const std::string& msg) {
        (void) cudaGetLastError();
        release();
        err = msg;
        return false;
    };

    if (cudaStreamCreateWithFlags(&dma_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        return fail("dense weight streamer: cannot create async DMA stream");
    }
    if (cudaEventCreateWithFlags(&promoted_, cudaEventDisableTiming) != cudaSuccess)
        return fail("dense weight streamer: cannot create cache publication event");

    const bool packed = ring_vram_bytes_ < cuda_malloc_bytes(slot_bytes_) * n_slots_;
    for (int s = 0; s < n_slots_; ++s) {
        Slot& sl = slots_[s];
        if (packed && s) sl.dev = slots_[0].dev + s * slot_bytes_;
        else if (cudaMalloc(&sl.dev, static_cast<size_t>(packed ? slot_bytes_ * n_slots_ : slot_bytes_)) != cudaSuccess)
            return fail("dense weight streamer: out of device memory for DMA ring (" + std::to_string(expected_ring_vram >> 20) + " MiB)");
        if (cudaEventCreateWithFlags(&sl.ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&sl.consumed, cudaEventDisableTiming) != cudaSuccess) {
            return fail("dense weight streamer: cannot create staging slot events");
        }
    }

    region_bytes_ = plan.loan_region_bytes;
    pending_.reserve(sorted_ids.size());
    loans_.reserve(sorted_ids.size());
    selected_.reserve(sorted_ids.size());
    if (diagnostics().profile) profile_ = std::make_unique<Profile>(all_descs.size());
    entries_.reserve(sorted_ids.size());
    id_to_idx_.reserve(sorted_ids.size());
    for (uint32_t id : sorted_ids) {
        const uint64_t bytes = desc_bytes[id];
        void* h = nullptr;
        // cudaHostAllocDefault avoids portable-registration multiplication across WDDM adapters.
        if (host_alloc(&h, static_cast<size_t>(bytes), cudaHostAllocDefault) != cudaSuccess || h == nullptr) {
            return fail("dense weight streamer: out of pinned host RAM for streamed tensor id " + std::to_string(id) +
                        " (" + std::to_string(static_cast<unsigned long long>(bytes >> 20)) + " MiB)");
        }
        id_to_idx_.emplace(id, entries_.size());
        host_bytes_ = sat_add(host_bytes_, bytes);
        entries_.push_back(Entry{id, static_cast<uint8_t*>(h), bytes});
    }
    if (plan.arena_bytes && region_bytes_) rank_promotions(all_descs);
    schedule();

    return true;
}

void DenseWeightStreamer::release() {
    dma_error_ = cudaSuccess;
    if (device_ < 0) profile_.reset();
    if (device_ >= 0) {
        const OnDevice on(device_);
        profile_.reset();
        if (promoted_) {
            if (publishing_) (void) cudaEventSynchronize(promoted_);
            (void) cudaEventDestroy(promoted_);
            promoted_ = nullptr;
            publisher_ = nullptr;
            publishing_ = false;
        }
        if (dma_stream_ != nullptr) {
            (void) cudaStreamSynchronize(dma_stream_);
            (void) cudaStreamDestroy(dma_stream_);
            dma_stream_ = nullptr;
        }
        const bool packed = ring_vram_bytes_ < cuda_malloc_bytes(slot_bytes_) * n_slots_;
        for (int s = 0; s < kMaxSlots; ++s) {
            Slot& sl = slots_[s];
            if (sl.dev && (!packed || !s)) (void) cudaFree(sl.dev);
            if (sl.ready != nullptr) (void) cudaEventDestroy(sl.ready);
            if (sl.consumed != nullptr) (void) cudaEventDestroy(sl.consumed);
            sl = Slot{};
        }
    }
    readers_ = 0;
    (void) reclaim();
    scratch_ = nullptr;
    scratch_limit_ = scratch_end_ = 0;
    cached_bytes_ = 0;
    pending_.clear();
    selected_.clear();
    promotion_order_.clear();
    for (Entry& e : entries_) {
        if (e.host != nullptr) (void) cudaFreeHost(e.host);
    }
    entries_.clear();
    id_to_idx_.clear();
    device_ = -1;
    n_slots_ = 0;
    slot_bytes_ = 0;
    ring_vram_bytes_ = 0;
    host_bytes_ = 0;
    next_prefetch_idx_ = 0;
    evict_cursor_ = 0;
}

uint8_t* DenseWeightStreamer::host_ptr(uint32_t id) const noexcept {
    const auto it = id_to_idx_.find(id);
    return it == id_to_idx_.end() ? nullptr : entries_[it->second].host;
}

bool DenseWeightStreamer::contains(uint32_t id) const noexcept {
    return id_to_idx_.find(id) != id_to_idx_.end();
}

int DenseWeightStreamer::find_slot(uint32_t id) const noexcept {
    for (int s = 0; s < n_slots_; ++s) {
        if (slots_[s].resident_id == id) return s;
    }
    return -1;
}

void DenseWeightStreamer::schedule() noexcept {
    pending_.clear();
    for (size_t i = 0; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (e.cached) continue;
        e.order = pending_.size();
        pending_.push_back(i);
    }
    next_prefetch_idx_ = pending_.size();  // a changed plan requires a new begin_pass
    ++generation_;
}

void DenseWeightStreamer::prefetch_into(int slot, size_t entry_idx) {
    if (dma_error_ != cudaSuccess) return;
    Slot& sl = slots_[slot];
    const Entry& e = entries_[entry_idx];
    if (sl.unread) {
        const auto wasted = entries_[id_to_idx_.at(sl.resident_id)].bytes;
        stats_.wasted_prefetch_bytes += wasted;
        if (profile_) profile_->data.wasted += wasted;
    }
    const auto start = profile_ ? window_trace::Clock::now() : window_trace::Clock::time_point{};
    if (sl.has_consumed) {
        auto* wait = profile_ ? profile_->start(DenseStage::consumed, dma_stream_) : nullptr;
        dma_error_ = cudaStreamWaitEvent(dma_stream_, sl.consumed, 0);
        if (profile_) profile_->stop(wait, dma_stream_);
        if (dma_error_ != cudaSuccess) return;
        sl.has_consumed = false;
    }
    auto* copy = profile_ ? profile_->start(DenseStage::h2d, dma_stream_) : nullptr;
    dma_error_ = cudaMemcpyAsync(sl.dev, e.host, static_cast<size_t>(e.bytes), cudaMemcpyHostToDevice, dma_stream_);
    if (dma_error_ != cudaSuccess) return;
    if (profile_) {
        profile_->stop(copy, dma_stream_);
        profile_->transfer(e.bytes, false, start);
    }
    dma_error_ = cudaEventRecord(sl.ready, dma_stream_);
    if (dma_error_ != cudaSuccess) return;
    sl.resident_id = e.id;
    sl.unread = true;
    stats_.bytes_transferred += e.bytes;
}

// Wait on the previous reader only when changing compute streams. A non-final release
// also needs a fence: the final reader may be running on a different stream.
cudaError_t DenseWeightStreamer::consumed(Slot& sl, cudaStream_t st) {
    if (sl.has_consumed && sl.last_consumer != st) {
        const auto wait = cudaStreamWaitEvent(st, sl.consumed, 0);
        if (wait != cudaSuccess) return wait;
    }
    const auto rc = cudaEventRecord(sl.consumed, st);
    if (rc == cudaSuccess) {
        sl.has_consumed = true;
        sl.last_consumer = st;
    }
    return rc;
}

// Caching a contiguous prefix leaves a burst of transfers at the end of every pass. For a packed
// sequential plan, rank copies once by bytes to transfer / work since the slot became reusable.
// Use intervening projection payload as a proxy for work, including resident projections. Removing
// one transfer from the ring gives every subsequent transfer in its lookahead a longer runway.
void DenseWeightStreamer::rank_promotions(const std::vector<DenseTensorDesc>& descs) {
    std::vector<uint64_t> start(entries_.size());
    uint64_t work = 0;
    size_t seen = 0;
    for (const auto& d : descs) {
        if (d.id < entries_.front().id) continue;
        if (d.id == entries_[seen].id) {
            start[seen] = work;
            if (++seen == entries_.size()) break;
        }
        work = sat_add(work, d.bytes);
    }
    if (seen != entries_.size()) return;  // no execution order for a manually assembled plan
    promotion_order_.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) pending_.push_back(i);
    const size_t slots = (size_t) n_slots_;
    while (pending_.size() > slots) {
        size_t best = 0;
        double pressure = -1.0;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const auto idx = pending_[i];
            const auto older = i >= slots ? pending_[i - slots] : 0;
            const uint64_t release = i >= slots ? sat_add(start[older], entries_[older].bytes) : 0;
            const auto bytes = entries_[idx].bytes;
            // Even with a free ring slot the single copy stream serializes adjacent DMA.
            // Prefer caching bursts over equally expensive but isolated transfers.
            const auto prev = i ? pending_[i - 1] : 0;
            const uint64_t prev_end = i ? sat_add(start[prev], entries_[prev].bytes) : 0;
            const auto gap = sat_add(start[idx] - release, start[idx] - prev_end);
            const double score = (double) bytes / ((double) gap + (double) bytes);
            if (score > pressure || (score == pressure && bytes > entries_[pending_[best]].bytes)) {
                best = i;
                pressure = score;
            }
        }
        promotion_order_.push_back(pending_[best]);
        pending_.erase(pending_.begin() + (std::ptrdiff_t) best);
    }
    promotion_order_.insert(promotion_order_.end(), pending_.begin(), pending_.end());
}

// Only the start of each matrix is aligned, so an unaligned last payload may end at the boundary.
uint64_t DenseWeightStreamer::select(uint64_t bytes, bool charged) {
    selected_.clear();
    uint64_t end = 0;
    for (const auto i : promotion_order_.empty() ? pending_ : promotion_order_) {
        if (entries_[i].cached) continue;
        const uint64_t offset = align256(end);
        if (offset > bytes) break;
        if (entries_[i].bytes > bytes - offset) continue;
        const uint64_t next = offset + entries_[i].bytes;
        if (charged && cuda_malloc_bytes(next) > bytes) continue;
        selected_.push_back(i);
        end = next;
    }
    return end;
}

cudaError_t DenseWeightStreamer::await_promotions(cudaStream_t st) {
    if (!publishing_ || publisher_ == st) return cudaSuccess;
    const auto rc = cudaEventQuery(promoted_);
    if (rc == cudaSuccess) publishing_ = false;
    return rc == cudaErrorNotReady ? cudaStreamWaitEvent(st, promoted_, 0) : rc;
}

cudaError_t DenseWeightStreamer::promote(uint8_t* dst, size_t region, cudaStream_t st) {
    if (const auto wait = await_promotions(st); wait != cudaSuccess) return wait;
    uint64_t offset = 0;
    for (const auto i : selected_) {
        const auto& e = entries_[i];
        const int s = find_slot(e.id);
        if (s < 0) {
            const auto start = profile_ ? window_trace::Clock::now() : window_trace::Clock::time_point{};
            auto* copy = profile_ ? profile_->start(DenseStage::refill, st) : nullptr;
            const auto rc = cudaMemcpyAsync(dst + offset, e.host, e.bytes, cudaMemcpyHostToDevice, st);
            if (profile_) profile_->stop(copy, st);
            if (rc != cudaSuccess) return rc;
            if (profile_) profile_->transfer(e.bytes, true, start);
            stats_.bytes_transferred += e.bytes;
            stats_.refill_bytes += e.bytes;
        } else {
            Slot& sl = slots_[s];
            auto rc = cudaStreamWaitEvent(st, sl.ready, 0);
            if (rc == cudaSuccess) rc = cudaMemcpyAsync(dst + offset, sl.dev, e.bytes, cudaMemcpyDeviceToDevice, st);
            if (rc == cudaSuccess) rc = consumed(sl, st);
            if (rc != cudaSuccess) return rc;
            sl.unread = false;
            stats_.reused_device_bytes += e.bytes;
        }
        offset += align256(e.bytes);
    }
    // A second slot can consume this loan on a different stream before any host synchronization.
    if (const auto rc = cudaEventRecord(promoted_, st); rc != cudaSuccess) return rc;
    publisher_ = st;
    publishing_ = true;
    offset = 0;
    for (const auto i : selected_) {
        Entry& e = entries_[i];
        e.region = region;
        e.cached = dst + offset;
        offset += align256(e.bytes);
        cached_bytes_ += e.bytes;
    }
    stats_.peak_cached = std::max(stats_.peak_cached, cached_bytes_);
    schedule();
    return cudaSuccess;
}

cudaError_t DenseWeightStreamer::reclaim_if_needed(uint64_t budget, uint64_t reserve) {
    if (loans_.empty()) return cudaSuccess;
    if (platform::gpu_memory_pages()) {
        const auto free = available_for_dense();
        budget = std::min(budget, PhaseBudget{free, reserve}.keep(loan_charge_));
    }
    if (loan_charge_ <= budget) return cudaSuccess;
    ++stats_.pressure_returns;
    return trim(budget);
}

cudaError_t DenseWeightStreamer::borrow(uint64_t budget, uint64_t reserve, uint64_t headroom, cudaStream_t st) {
    if (budget <= loan_charge_ || pending_.size() <= (size_t) n_slots_ || (loan_charge_ && !region_bytes_))
        return reclaim_if_needed(budget, reserve);
    const PhaseBudget device{available_for_dense(), reserve};
    if (loan_charge_ && platform::gpu_memory_pages() && device.shortfall()) {
        ++stats_.pressure_returns;
        return trim(device.keep(loan_charge_));
    }
    // A live loan may grow again when the desktop or a parked slot releases a useful
    // region. Do not scan the schedule at every token while room merely fluctuates.
    const uint64_t room = std::min(budget - loan_charge_, device.available());
    const uint64_t extra = PhaseBudget{room, headroom}.available();
    if (loan_charge_ && extra <= std::max(region_bytes_, headroom)) return cudaSuccess;
    if (readers_) return cudaErrorNotReady;
    uint64_t need = 0;
    for (const auto i : pending_) need = sat_add(need, align256(entries_[i].bytes));
    need = need > UINT64_MAX - (2ull << 20) ? UINT64_MAX : cuda_malloc_bytes(need);
    // 'need' is the minimum price of ONE packed allocation. Each separately revocable
    // region rounds up independently. Bound the region size by payload, but charge the
    // actual regions against the available room, or the last few tensors churn on pass 2.
    const uint64_t allowance = !loan_charge_ && need <= room ? room : extra;
    if (!allowance) return cudaSuccess;
    budget = loan_charge_ + allowance;
    const uint64_t part = region_bytes_ ? cuda_malloc_bytes(std::max(region_bytes_, std::min(allowance, need) / 16)) : budget;
    while (loan_charge_ < budget && !pending_.empty()) {
        const auto left = budget - loan_charge_;
        const auto bytes = select(left <= part + part / 2 ? left : part, true);
        if (!bytes) break;
        uint8_t* base = nullptr;
        const auto rc = cudaMalloc(&base, (size_t) bytes);
        if (rc == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();   // optional: earlier regions and the ring are still valid
            break;
        }
        if (rc != cudaSuccess) return rc;
        const auto prior = cached_bytes_;
        const auto copy = promote(base, 2 + loans_.size(), st);
        if (copy != cudaSuccess) {
            (void) cudaFree(base);
            return copy;
        }
        loans_.push_back({base, cuda_malloc_bytes(bytes), cached_bytes_ - prior});
        loan_charge_ += loans_.back().charge;
        loan_payload_ += loans_.back().payload;
        stats_.peak_loan = std::max(stats_.peak_loan, loan_charge_);
    }
    // Charged bytes are not a guarantee of the WDDM working-set delta.
    return reclaim_if_needed(budget, reserve);
}

cudaError_t DenseWeightStreamer::trim(uint64_t budget) {
    if (loan_charge_ <= budget) return cudaSuccess;
    if (readers_) return cudaErrorNotReady;
    const auto start = profile_ ? window_trace::Clock::now() : window_trace::Clock::time_point{};
    const OnDevice on(device_);
    cudaError_t rc = cudaSuccess;
    while (loan_charge_ > budget) {
        const auto& part = loans_.back();
        rc = cudaFree(part.base);   // joins queued uses of this allocation on every stream
        if (rc != cudaSuccess) break;
        loan_charge_ -= part.charge;
        cached_bytes_ -= part.payload;
        loan_payload_ -= part.payload;
        loans_.pop_back();
    }
    for (auto& e : entries_)
        if (e.region >= 2 + loans_.size()) e.region = 0, e.cached = nullptr;
    // A loan can return while the prompt workspace has not moved or resized. Its
    // unused tail now has new candidates. Keep the valid prefix and reprice only once.
    scratch_limit_ = 0;
    schedule();
    ++stats_.loan_returns;
    if (profile_) profile_->data.reclaim_us += window_trace::us(start, window_trace::Clock::now());
    return rc;
}

cudaError_t DenseWeightStreamer::reclaim() { return trim(0); }

cudaError_t DenseWeightStreamer::drop_cache() noexcept {
    if (!scratch_) return cudaSuccess;
    if (readers_) return cudaErrorNotReady;
    for (auto& e : entries_)
        if (e.region == 1) e.cached = nullptr, e.region = 0;
    scratch_ = nullptr;
    scratch_limit_ = scratch_end_ = 0;
    cached_bytes_ = loan_payload_;
    schedule();
    return cudaSuccess;
}

cudaError_t DenseWeightStreamer::cache_region(void* scratch, uint64_t bytes, cudaStream_t st) {
    if (!scratch || !bytes) return drop_cache();
    if (scratch == scratch_ && bytes == scratch_limit_) return cudaSuccess;
    if (readers_) return cudaErrorNotReady;
    if (scratch != scratch_) {
        const auto rc = drop_cache();
        if (rc != cudaSuccess) return rc;
    }
    if (scratch_end_ > bytes) {
        scratch_limit_ = 0;
        // Keep complete matrices whose addresses survive. Never re-copy a retained prefix.
        scratch_end_ = 0;
        for (auto& e : entries_) {
            if (e.region != 1) continue;
            const uint64_t end = (uint64_t) (e.cached - scratch_) + e.bytes;
            if (end <= bytes) scratch_end_ = std::max(scratch_end_, end);
            else {
                cached_bytes_ -= e.bytes;
                e.region = 0;
                e.cached = nullptr;
            }
        }
        schedule();
    }
    const uint64_t offset = align256(scratch_end_);
    if (offset < bytes && !pending_.empty()) {
        if (const auto used = select(bytes - offset, false)) {
            const auto rc = promote(static_cast<uint8_t*>(scratch) + offset, 1, st);
            if (rc != cudaSuccess) return rc;
            scratch_ = static_cast<uint8_t*>(scratch);
            scratch_end_ = offset + used;
        }
    }
    scratch_limit_ = bytes;
    return cudaSuccess;
}

void DenseWeightStreamer::begin_pass(uint32_t start_id) {
    if (!active()) return;
    ++stats_.passes;
    prefetch_pass(start_id);
}

void DenseWeightStreamer::prefetch_pass(uint32_t start_id) {
    if (!active()) return;

    const auto it = std::lower_bound(pending_.begin(), pending_.end(), start_id,
                                     [&](size_t i, uint32_t sid) { return entries_[i].id < sid; });
    const size_t idx0 = (size_t) (it - pending_.begin());
    const size_t want = std::min((size_t) n_slots_, pending_.size() - idx0);
    next_prefetch_idx_ = idx0 + want;

    const auto in_targets = [&](uint32_t rid) noexcept {
        for (size_t k = 0; k < want; ++k) {
            if (entries_[pending_[idx0 + k]].id == rid) return true;
        }
        return false;
    };

    for (size_t k = 0; k < want; ++k) {
        const size_t ti = pending_[idx0 + k];
        if (find_slot(entries_[ti].id) >= 0) continue;
        int chosen = -1;
        for (int off = 0; off < n_slots_; ++off) {
            const int s = (evict_cursor_ + off) % n_slots_;
            if (slots_[s].active_uses == 0 && !in_targets(slots_[s].resident_id)) {
                chosen = s;
                break;
            }
        }
        if (chosen < 0) break;
        evict_cursor_ = (chosen + 1) % n_slots_;
        prefetch_into(chosen, ti);
    }
}

const uint8_t* DenseWeightStreamer::acquire(uint32_t id, const uint8_t* fallback_dev, cudaStream_t compute_stream) {
    if (id == kNoStreamId || !active()) return fallback_dev;
    const auto it = id_to_idx_.find(id);
    if (it == id_to_idx_.end()) return fallback_dev;
    const size_t entry_idx = it->second;

    ++stats_.acquires;
    auto& entry = entries_[entry_idx];
    if (entry.cached) {
        if (const auto rc = await_promotions(compute_stream); rc != cudaSuccess)
            throw CudaError(std::string("dense weight publication: ") + cudaGetErrorString(rc), rc);
        ++readers_;
        ++entry.readers;
        ++stats_.prefetch_hits;
        stats_.bytes_from_cache += entry.bytes;
        if (profile_) profile_->data.cached += entry.bytes;
        return entry.cached;
    }
    int s = find_slot(id);
    if (s >= 0) {
        ++stats_.prefetch_hits;
    } else {
        ++stats_.on_demand_copies;
        for (int off = 0; off < n_slots_; ++off) {
            const int cand = (evict_cursor_ + off) % n_slots_;
            if (slots_[cand].active_uses == 0) {
                s = cand;
                break;
            }
        }
        if (s < 0) {
            basalt::log::error("basalt core", "dense weight streamer: all %d staging slots busy acquiring tensor %u",
                               n_slots_, id);
            return nullptr;
        }
        evict_cursor_ = (s + 1) % n_slots_;
        prefetch_into(s, entry_idx);
        next_prefetch_idx_ = std::max(next_prefetch_idx_, entry.order + 1);
    }

    const auto previous = profile_ && profile_->current ? profile_->current->stage : DenseStage::idle;
    profile_stage(DenseStage::ready, compute_stream);
    if (dma_error_ == cudaSuccess) dma_error_ = cudaStreamWaitEvent(compute_stream, slots_[s].ready, 0);
    if (dma_error_ != cudaSuccess) throw CudaError(std::string("dense weight DMA: ") + cudaGetErrorString(dma_error_), dma_error_);
    profile_stage(previous, compute_stream);
    slots_[s].unread = false;
    ++readers_;
    ++slots_[s].active_uses;
    return slots_[s].dev;
}

void DenseWeightStreamer::release_tensor(uint32_t id, cudaStream_t compute_stream) {
    if (id == kNoStreamId || !active()) return;
    const int s = find_slot(id);
    if (s < 0 || slots_[s].active_uses <= 0) {
        const auto it = id_to_idx_.find(id);
        if (it != id_to_idx_.end() && entries_[it->second].readers > 0) {
            --entries_[it->second].readers;
            --readers_;
        }
        return;
    }
    --readers_;
    --slots_[s].active_uses;
    if (dma_error_ == cudaSuccess) dma_error_ = consumed(slots_[s], compute_stream);
    if (dma_error_ != cudaSuccess || slots_[s].active_uses) return;
    while (next_prefetch_idx_ < pending_.size() && find_slot(entries_[pending_[next_prefetch_idx_]].id) >= 0)
        ++next_prefetch_idx_;
    if (next_prefetch_idx_ < pending_.size()) prefetch_into(s, pending_[next_prefetch_idx_++]);
}

bool DenseWeightStreamer::sync() {
    if (device_ < 0 || dma_stream_ == nullptr) return true;
    const OnDevice on(device_);
    return cudaStreamSynchronize(dma_stream_) == cudaSuccess && dma_error_ == cudaSuccess;
}

void DenseProjectionPlan::add(const std::string& name, uint64_t bytes, uint64_t charge, bool packed) {
    const auto id = (uint32_t) tensors.size();
    ids.emplace(name, id);
    tensors.push_back({id, bytes, charge, 1, false, false, packed});
}

bool DenseProjectionPlan::fit(uint64_t free, uint64_t required, uint64_t weights, uint64_t host, std::string& err) {
    uint64_t candidates = 0;
    for (const auto& d : tensors) candidates = sat_add(candidates, d.vram_bytes);
    const uint64_t fixed = weights > candidates ? weights - candidates : 0;
    placement = plan_dense_offload(tensors, {free, sat_add(required, fixed), host, 3, 3});
    if (!placement.fits) {
        err = "dense projections: short by " + std::to_string((placement.vram_shortfall + 1048575) >> 20) +
              " MiB VRAM and " + std::to_string((placement.host_shortfall + 1048575) >> 20) + " MiB pinned RAM";
        return false;
    }
    placement.vram_weights_bytes += fixed;
    placement.loan_region_bytes = placement.ring_slot_bytes;
    for (auto it = ids.begin(); it != ids.end();) {
        if (!std::binary_search(placement.streamed_ids.begin(), placement.streamed_ids.end(), it->second)) it = ids.erase(it);
        else ++it;
    }
    return true;
}

}  // namespace basalt::core
