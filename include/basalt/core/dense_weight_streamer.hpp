// include/basalt/core/dense_weight_streamer.hpp - async DMA staging ring for dense weights split between VRAM and pinned host RAM.
//
// Generic core primitive with no model names or hard-coded shapes: callers describe each projection in forward
// execution order, ask `plan_dense_offload` which tensors fit in VRAM versus mapped or DMA-streamed host RAM,
// and bracket each projection launch with `ScopedStreamWeight`.
//
// Zero-overhead fast path: when all weights fit in VRAM, `plan_dense_offload` returns empty `mapped_ids` and
// `streamed_ids` with `ring_slots == 0`; `DenseWeightStreamer::active()` stays false so callers keep their
// captured CUDA graphs untouched.
#pragma once

#include "basalt/core/window_trace.hpp"
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core {

inline constexpr uint32_t kNoStreamId = ~0u;
using DenseStage = window_trace::Stage;

/// One dense weight tensor described to the offload planner in forward execution order.
struct DenseTensorDesc {
    uint32_t id = 0;            ///< Strictly monotonic along the forward pass.
    uint64_t bytes = 0;         ///< Raw payload bytes.
    uint64_t vram_bytes = 0;    ///< VRAM bytes if resident (0 defaults to 256-byte aligned `bytes`).
    int priority = 0;           ///< Lower spills first (e.g. 0=embedding, 1=mixer/attn, 2=secondary, 3=MLP).
    bool allow_mapped = false;  ///< Sparse row-indexed table suited to zero-copy mapped host memory.
    bool must_resident = false; ///< Must remain in VRAM (norms, head, drafter, small scalars).
    bool packed = false;        ///< Resident payload shares a single 256-aligned DeviceArena; ignore individual charge.
};

/// Resource bounds passed to `plan_dense_offload`.
struct DenseOffloadBudget {
    uint64_t vram_free = 0;
    uint64_t vram_required = 0;   ///< Non-weight VRAM: reserve + KV + scratch + vision + drafter + overhead.
    uint64_t host_budget = 0;     ///< Safe pinned host RAM budget.
    int min_ring_slots = 2;       ///< Minimum concurrent staging slots when streaming >= 2 tensors.
    int max_ring_slots = 4;       ///< Preferred async DMA ring depth (clamped to [1, kMaxSlots]).
    uint64_t ring_vram_cap = 256ull << 20; ///< Soft cap on total staging-ring VRAM (never drops below min_ring_slots).
};

/// Output of `plan_dense_offload`.
struct DenseOffloadPlan {
    bool fits = false;
    std::vector<uint32_t> mapped_ids;
    std::vector<uint32_t> streamed_ids;   ///< Sorted ascending by execution `id`.
    uint64_t vram_weights_bytes = 0;      ///< Resident weights VRAM.
    uint64_t ring_slot_bytes = 0;         ///< 256-byte aligned max payload among `streamed_ids`.
    int ring_slots = 0;                   ///< 0 when `streamed_ids` is empty; otherwise 1..kMaxSlots.
    uint64_t ring_vram_bytes = 0;         ///< Total VRAM reserved by the staging ring.
    uint64_t host_mapped_bytes = 0;
    uint64_t host_streamed_bytes = 0;
    uint64_t vram_shortfall = 0;
    uint64_t host_shortfall = 0;
    // Only participating adapters borrow separately revocable regions. Zero keeps a single allocation.
    uint64_t loan_region_bytes = 0;
    uint64_t arena_bytes = 0;    ///< Capacity before allocator rounding, included once in vram_weights_bytes.

    /// Give more projections pinned homes on an already streamed plan. Return the reduction in
    /// permanent device charge, net of the enlarged ring. `host_budget` includes existing homes.
    uint64_t make_revocable(const std::vector<DenseTensorDesc>& descs, uint64_t host_budget, uint64_t target);
};

/// Pure CPU helper combining RAM, OS pin/non-local, and optional user limits without underflow.
uint64_t compute_dense_host_budget(uint64_t ram_budget, bool ram_known, uint64_t pin_budget, bool pin_known,
                                   uint64_t user_limit) noexcept;

/// Queries the OS/driver for the safe pinned host budget available to `device`, bounded by `user_limit` (0 = none).
uint64_t safe_dense_host_budget(int device, uint64_t user_limit);

/// On WDDM the local budget can contract only after a first device access. Before binding a streamed plan,
/// measure the price of its resident working set, without touching the context/desktop reserve. Never raise room.
bool measure_dense_room(uint64_t working_set, uint64_t& room, std::string& err);

/// Deterministic offload planner: keeps everything in VRAM if it fits, spills `allow_mapped` tables first,
/// then streams smallest lowest-priority projections through a bounded async DMA ring.
DenseOffloadPlan plan_dense_offload(const std::vector<DenseTensorDesc>& descs, const DenseOffloadBudget& budget);

/// Multi-slot asynchronous H2D DMA staging ring backed by `cudaHostAllocDefault` pinned host tensors.
class DenseWeightStreamer {
public:
    static constexpr int kMaxSlots = 4;

    struct Stats {
        uint64_t passes = 0;
        uint64_t acquires = 0;
        uint64_t prefetch_hits = 0;
        uint64_t on_demand_copies = 0;
        uint64_t bytes_transferred = 0;
        uint64_t bytes_from_cache = 0;   ///< payload read from the loan, including its first use
        uint64_t peak_loan = 0, peak_cached = 0;
        uint64_t loan_returns = 0, pressure_returns = 0;
        uint64_t wasted_prefetch_bytes = 0, refill_bytes = 0, reused_device_bytes = 0;
    };

    DenseWeightStreamer();
    ~DenseWeightStreamer();
    DenseWeightStreamer(const DenseWeightStreamer&) = delete;
    DenseWeightStreamer& operator=(const DenseWeightStreamer&) = delete;

    /// Allocates device staging slots and pinned host backing for `plan.streamed_ids`. Rolls back cleanly on failure.
    bool init(int device, const DenseOffloadPlan& plan, const std::vector<DenseTensorDesc>& all_descs,
              std::string& err);
    /// Synchronizes the DMA stream and releases all device and pinned host allocations.
    void release();

    bool active() const noexcept { return n_slots_ > 0 && !entries_.empty(); }
    bool all_cached() const noexcept { return active() && pending_.empty(); }
    int device() const noexcept { return device_; }
    int ring_slots() const noexcept { return n_slots_; }
    uint64_t slot_bytes() const noexcept { return slot_bytes_; }
    uint64_t ring_vram_bytes() const noexcept { return ring_vram_bytes_; }
    uint64_t host_bytes() const noexcept { return host_bytes_; }
    size_t streamed_count() const noexcept { return entries_.size(); }
    const Stats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = Stats{}; }
    /// A graph replay over stable cache addresses bypasses the host-side leases in body().
    void record_cached_pass() noexcept {
        ++stats_.passes;
        stats_.acquires += entries_.size();
        stats_.prefetch_hits += entries_.size();
        stats_.bytes_from_cache += cached_bytes_;
    }
    uint64_t generation() const noexcept { return generation_; }
    void profile_stage(DenseStage stage, cudaStream_t st) noexcept {
        if (profile_) mark(stage, st);
    }
    void profile_collect() noexcept;
    /// Detach asynchronous post-pick intervals after collecting the synchronized verification.
    void profile_defer_tail() noexcept;
    bool profiling() const noexcept { return profile_ != nullptr; }
    void profile_resident(uint64_t bytes) noexcept {
        if (profile_) resident_read(bytes);
    }

    /// Host pointer to fill with tensor bytes during `LoadPlan` execution (nullptr if `id` is not streamed).
    uint8_t* host_ptr(uint32_t id) const noexcept;
    bool contains(uint32_t id) const noexcept;

    /// Between passes, borrow unused device budget for whole projections. The caller may reclaim
    /// it before growing mandatory allocations. The ring and host backing always remain intact.
    /// Recheck an existing loan at a pass boundary too: other processes can consume the
    /// reserve without any KV growth. Headroom applies only when acquiring a new loan.
    cudaError_t borrow(uint64_t budget, uint64_t reserve, uint64_t headroom, cudaStream_t stream);
    cudaError_t reclaim_if_needed(uint64_t budget, uint64_t reserve);
    /// Mandatory mappings must fit both the shared quota and the current working set.
    /// A released allocation need not yield its charged bytes to the next DXGI query.
    /// On success, missing is the *measured* deficit after all possible returns.
    /// A later per-map check may see less room than the preflight. Honour that deficit
    /// even if the next snapshot bounces back, so each new attempt retires a region.
    template <class Measure>
    cudaError_t reclaim_for_growth(uint64_t budget, uint64_t growth, Measure measure, uint64_t& missing,
                                   uint64_t map_shortfall = 0) {
        if (map_shortfall) {
            const uint64_t keep = loan_charge_ > map_shortfall ? loan_charge_ - map_shortfall : 0;
            if (keep < budget) budget = keep;
        }
        for (;;) {
            const auto room = measure();
            missing = room.shortfall(growth);
            if (!loan_charge_ || (!missing && loan_charge_ <= budget)) return cudaSuccess;
            // Each successful trim removes at least one whole allocation. Never spin
            // waiting for a driver counter, or count an expected refund as available.
            const uint64_t keep = room.keep(loan_charge_, growth);
            if (const auto rc = trim(keep < budget ? keep : budget); rc != cudaSuccess) return rc;
            ++stats_.pressure_returns;
        }
    }
    cudaError_t reclaim();
    uint64_t loan_bytes() const noexcept { return loan_charge_; }
    /// Lend the idle prefix of a workspace. Resize at a phase boundary before overwriting its tail.
    /// All producers and consumers use the same stream or have joined it before a resize.
    cudaError_t cache_region(void* scratch, uint64_t bytes, cudaStream_t compute_stream);
    cudaError_t drop_cache() noexcept;
    uint64_t cached_bytes() const noexcept { return cached_bytes_; }
    uint64_t loan_payload() const noexcept { return loan_payload_; }

    /// Overlap the first DMA copies with independent work (e.g. drafting). Idempotent before a matching
    /// begin_pass; a different next pass can replace the prefetched slots. Single host producer only.
    void prefetch_pass(uint32_t start_id = 0);
    /// Prime the ring if needed and begin consuming weights from `start_id` in execution order.
    void begin_pass(uint32_t start_id = 0);

    /// Ensures tensor `id` is resident in a staging slot and orders `compute_stream` after its DMA copy.
    /// Returns `fallback_dev` untouched when `id == kNoStreamId`, the streamer is inactive, or `id` is not streamed.
    /// Returns nullptr only if no idle slot exists (caller exceeded `min_ring_slots`).
    const uint8_t* acquire(uint32_t id, const uint8_t* fallback_dev, cudaStream_t compute_stream);

    /// Marks `compute_stream` done consuming `id` (decrementing its refcount) and queues the next prefetch into the slot.
    void release_tensor(uint32_t id, cudaStream_t compute_stream);

    /// Waits for all queued DMA copies to finish.
    bool sync();

private:
    struct Slot {
        uint8_t* dev = nullptr;
        cudaEvent_t ready = nullptr;
        cudaEvent_t consumed = nullptr;
        uint32_t resident_id = kNoStreamId;
        int active_uses = 0;
        bool has_consumed = false;
        bool unread = false;
        cudaStream_t last_consumer = nullptr;
    };
    struct Entry {
        uint32_t id = kNoStreamId;
        uint8_t* host = nullptr;
        uint64_t bytes = 0;
        uint8_t* cached = nullptr;
        size_t order = 0;       ///< index in the compact transfer schedule when uncached
        size_t region = 0;      ///< 0 = ring, 1 = prompt scratch, 2+ = loan region
        int readers = 0;
    };

    struct Region { uint8_t* base; uint64_t charge, payload; };
    struct Profile;
    void mark(DenseStage stage, cudaStream_t st) noexcept;
    void resident_read(uint64_t bytes) noexcept;
    void schedule() noexcept;
    void rank_promotions(const std::vector<DenseTensorDesc>& descs);
    cudaError_t await_promotions(cudaStream_t stream);
    uint64_t select(uint64_t bytes, bool charged);
    cudaError_t promote(uint8_t* dst, size_t region, cudaStream_t st);
    cudaError_t trim(uint64_t budget);
    cudaError_t consumed(Slot& slot, cudaStream_t st);
    std::unique_ptr<Profile> profile_;
    int find_slot(uint32_t id) const noexcept;
    void prefetch_into(int slot, size_t entry_idx);

    int device_ = -1;
    int n_slots_ = 0;
    uint64_t slot_bytes_ = 0;
    uint64_t ring_vram_bytes_ = 0;
    uint64_t host_bytes_ = 0;
    cudaStream_t dma_stream_ = nullptr;
    cudaError_t dma_error_ = cudaSuccess;   // a failed release cannot throw; never recycle its slot
    Slot slots_[kMaxSlots];
    std::vector<Entry> entries_;
    std::unordered_map<uint32_t, size_t> id_to_idx_;
    std::vector<size_t> pending_, selected_, promotion_order_;
    cudaEvent_t promoted_ = nullptr;   // publications on different streams are chained through this event
    cudaStream_t publisher_ = nullptr;
    bool publishing_ = false;
    std::vector<Region> loans_;
    uint64_t loan_charge_ = 0, loan_payload_ = 0, region_bytes_ = 0;
    uint64_t generation_ = 0;
    int readers_ = 0;
    uint8_t* scratch_ = nullptr;
    uint64_t scratch_limit_ = 0, scratch_end_ = 0;
    uint64_t cached_bytes_ = 0;     ///< payload without inter-matrix alignment
    size_t next_prefetch_idx_ = 0;
    int evict_cursor_ = 0;
    Stats stats_;
};

/// Exception-safe RAII guard holding one streamed weight tensor alive across one or more kernel launches.
class ScopedStreamWeight {
public:
    ScopedStreamWeight() = default;
    ScopedStreamWeight(DenseWeightStreamer* streamer, uint32_t id, const uint8_t* fallback_dev,
                       cudaStream_t compute_stream)
        : streamer_(streamer), id_(id), stream_(compute_stream) {
        if (streamer_ != nullptr && id_ != kNoStreamId && streamer_->active()) {
            ptr_ = streamer_->acquire(id_, fallback_dev, compute_stream);
            held_ = (ptr_ != nullptr && ptr_ != fallback_dev);
        } else {
            ptr_ = fallback_dev;
        }
    }
    ~ScopedStreamWeight() { reset(); }

    ScopedStreamWeight(const ScopedStreamWeight&) = delete;
    ScopedStreamWeight& operator=(const ScopedStreamWeight&) = delete;

    ScopedStreamWeight(ScopedStreamWeight&& other) noexcept
        : streamer_(other.streamer_), id_(other.id_), stream_(other.stream_), ptr_(other.ptr_), held_(other.held_) {
        other.streamer_ = nullptr;
        other.id_ = kNoStreamId;
        other.ptr_ = nullptr;
        other.held_ = false;
    }
    ScopedStreamWeight& operator=(ScopedStreamWeight&& other) noexcept {
        if (this != &other) {
            reset();
            streamer_ = other.streamer_;
            id_ = other.id_;
            stream_ = other.stream_;
            ptr_ = other.ptr_;
            held_ = other.held_;
            other.streamer_ = nullptr;
            other.id_ = kNoStreamId;
            other.ptr_ = nullptr;
            other.held_ = false;
        }
        return *this;
    }

    const uint8_t* get() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    void reset() {
        if (held_ && streamer_ != nullptr) {
            streamer_->release_tensor(id_, stream_);
            held_ = false;
        }
        streamer_ = nullptr;
        id_ = kNoStreamId;
        ptr_ = nullptr;
    }

private:
    DenseWeightStreamer* streamer_ = nullptr;
    uint32_t id_ = kNoStreamId;
    cudaStream_t stream_ = nullptr;
    const uint8_t* ptr_ = nullptr;
    bool held_ = false;
};

// Only the target feed-forward matrices participate. IDs follow execution order, never file order.
// A grouped launch can retain gate, up and down at once, even on the smallest ring.
struct DenseProjectionPlan {
    std::vector<DenseTensorDesc> tensors;
    std::unordered_map<std::string, uint32_t> ids;
    DenseOffloadPlan placement;
    void add(const std::string& name, uint64_t bytes, uint64_t charge, bool packed);
    bool fit(uint64_t free, uint64_t required, uint64_t weights, uint64_t host, std::string& err);
    uint32_t id(const std::string& name) const {
        const auto it = ids.find(name);
        return it == ids.end() ? kNoStreamId : it->second;
    }
};

template<class Matrix>
class DenseLease {
    ScopedStreamWeight lease_;
    Matrix view_;
public:
    DenseLease(const Matrix& m, DenseWeightStreamer* stream, cudaStream_t st)
        : lease_(stream, m.stream_id, static_cast<const uint8_t*>(m.w), st), view_(m) {
        if (m.stream_id != kNoStreamId && !lease_) throw std::runtime_error("no dense DMA slot available");
        view_.w = lease_.get();
    }
    const Matrix& get() const { return view_; }
};

}  // namespace basalt::core
