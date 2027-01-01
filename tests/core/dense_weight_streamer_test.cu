// tests/core/dense_weight_streamer_test.cu - GPU adversarial test for core::DenseWeightStreamer.
// Verifies bit-exact H2D DMA ring parity (2/3/4 slots, 2-way & 3-way concurrent holds, unaligned tails),
// steady-state prefetch efficiency, out-of-order / mid-pass abort recovery, partial-range begin_pass,
// forced OOM rollback, and multi-cycle lifecycle leak freedom.
#include "basalt/core/dense_weight_streamer.hpp"
#include "basalt/core/phase_budget.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kVramLeakTol = 16 * kMiB;
int g_failures = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    }
}

__global__ void verify_bytes_kernel(const uint8_t* ptr, uint64_t n, uint32_t seed, uint32_t* bad_count) {
    const uint64_t idx = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t) blockDim.x * gridDim.x;
    uint32_t local_bad = 0;
    for (uint64_t i = idx; i < n; i += stride) {
        const uint8_t expect = static_cast<uint8_t>((i * 1315423911ull + (uint64_t) seed * 2654435761ull) >> 24);
        if (ptr[i] != expect) ++local_bad;
    }
    if (local_bad) atomicAdd(bad_count, local_bad);
}

uint8_t expected_byte(uint64_t i, uint32_t seed) {
    return static_cast<uint8_t>((i * 1315423911ull + (uint64_t) seed * 2654435761ull) >> 24);
}

void fill_pattern(uint8_t* dst, uint64_t n, uint32_t seed) {
    for (uint64_t i = 0; i < n; ++i) dst[i] = expected_byte(i, seed);
}

std::vector<DenseTensorDesc> make_descs(int count) {
    std::vector<DenseTensorDesc> descs;
    descs.reserve((size_t) count);
    // Mix of 1..3 MiB tensors with intentionally unaligned tail byte counts (+1, +13, +255, +0).
    static constexpr uint64_t kTails[4] = {1, 13, 255, 0};
    for (int i = 0; i < count; ++i) {
        DenseTensorDesc d;
        d.id = (uint32_t) i;
        d.bytes = (uint64_t) (1 + (i % 3)) * kMiB + kTails[i % 4];
        d.vram_bytes = (d.bytes + 255) & ~(uint64_t) 255;
        d.priority = (i % 4 == 0) ? 1 : 3;
        descs.push_back(d);
    }
    return descs;
}

DenseOffloadPlan make_manual_plan(const std::vector<DenseTensorDesc>& descs, int slots) {
    DenseOffloadPlan p;
    p.fits = true;
    uint64_t max_b = 0;
    for (const auto& d : descs) {
        p.streamed_ids.push_back(d.id);
        const uint64_t aligned = (d.bytes + 255) & ~(uint64_t) 255;
        max_b = std::max(max_b, aligned);
        p.host_streamed_bytes += d.bytes;
    }
    p.ring_slot_bytes = max_b;
    p.ring_slots = slots;
    p.ring_vram_bytes = max_b * (uint64_t) slots;
    return p;
}

bool launch_verify(const uint8_t* dev_ptr, uint64_t bytes, uint32_t seed, uint32_t* d_bad, cudaStream_t s) {
    if (!dev_ptr) return false;
    verify_bytes_kernel<<<128, 256, 0, s>>>(dev_ptr, bytes, seed, d_bad);
    return cudaGetLastError() == cudaSuccess;
}

uint32_t read_bad(uint32_t* d_bad, cudaStream_t s) {
    uint32_t h = 0;
    cudaMemcpyAsync(&h, d_bad, sizeof(h), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    return h;
}

bool init_and_fill(DenseWeightStreamer& sm, int dev, const DenseOffloadPlan& plan,
                   const std::vector<DenseTensorDesc>& descs, std::string& err) {
    if (!sm.init(dev, plan, descs, err)) return false;
    for (uint32_t id : plan.streamed_ids) {
        uint8_t* hp = sm.host_ptr(id);
        if (!hp) {
            err = "null host_ptr";
            return false;
        }
        fill_pattern(hp, descs[id].bytes, id + 7);
    }
    return true;
}

// A: Bit-exact parity under 4-, 3-, and 2-slot rings with concurrent 2-way & 3-way holds (when slots >= 3).
void test_ring_parity_and_prefetch(int dev, cudaStream_t s, uint32_t* d_bad) {
    const auto descs = make_descs(24);
    for (int slots : {4, 3, 2}) {
        const DenseOffloadPlan plan = make_manual_plan(descs, slots);
        DenseWeightStreamer sm;
        std::string err;
        check(init_and_fill(sm, dev, plan, descs, err), "parity init succeeds");
        if (!sm.active()) continue;

        cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), s);
        // Warm one pass first, then reset stats to inspect steady-state hits.
        for (int pass = 0; pass < 8; ++pass) {
            if (pass == 1) sm.reset_stats();
            const auto before = sm.stats().bytes_transferred;
            if (pass % 2) sm.prefetch_pass();   // neural round, alternating with a skipped launch
            sm.begin_pass();
            int i = 0;
            while (i < 24) {
                if (slots >= 3 && i + 2 < 24 && (i % 6 == 0)) {
                    ScopedStreamWeight g0(&sm, (uint32_t) i, nullptr, s);
                    ScopedStreamWeight g1(&sm, (uint32_t) (i + 1), nullptr, s);
                    ScopedStreamWeight g2(&sm, (uint32_t) (i + 2), nullptr, s);
                    check(launch_verify(g0.get(), descs[i].bytes, (uint32_t) (i + 7), d_bad, s), "3-way g0");
                    check(launch_verify(g1.get(), descs[i + 1].bytes, (uint32_t) (i + 8), d_bad, s), "3-way g1");
                    check(launch_verify(g2.get(), descs[i + 2].bytes, (uint32_t) (i + 9), d_bad, s), "3-way g2");
                    i += 3;
                } else if (i + 1 < 24 && (i % 4 == 0)) {
                    ScopedStreamWeight g0(&sm, (uint32_t) i, nullptr, s);
                    ScopedStreamWeight g1(&sm, (uint32_t) (i + 1), nullptr, s);
                    check(launch_verify(g0.get(), descs[i].bytes, (uint32_t) (i + 7), d_bad, s), "2-way g0");
                    check(launch_verify(g1.get(), descs[i + 1].bytes, (uint32_t) (i + 8), d_bad, s), "2-way g1");
                    i += 2;
                } else {
                    ScopedStreamWeight g0(&sm, (uint32_t) i, nullptr, s);
                    check(launch_verify(g0.get(), descs[i].bytes, (uint32_t) (i + 7), d_bad, s), "1-way g0");
                    ++i;
                }
            }
            check(sm.stats().bytes_transferred - before == plan.host_streamed_bytes && !sm.stats().wasted_prefetch_bytes,
                  "a pass after either a neural prefetch or a pause transfers each weight exactly once");
        }
        const uint32_t bad = read_bad(d_bad, s);
        const auto st = sm.stats();
        char label[128];
        std::snprintf(label, sizeof(label), "slots=%d bit-exact (bad=%u)", slots, bad);
        check(bad == 0, label);
        std::snprintf(label, sizeof(label), "slots=%d steady prefetch_hits==acquires (%llu/%llu, on_demand=%llu)",
                      slots, (unsigned long long) st.prefetch_hits, (unsigned long long) st.acquires,
                      (unsigned long long) st.on_demand_copies);
        check(st.acquires == 7ull * 24ull && st.prefetch_hits == st.acquires && st.on_demand_copies == 0, label);
        check(sm.sync(), "ring sync succeeds");
        sm.release();
    }
}

// B & C: Out-of-order / skipped / mid-pass abort + restart, plus partial-range begin_pass.
void test_out_of_order_abort_and_partial_range(int dev, cudaStream_t s, uint32_t* d_bad) {
    const auto descs = make_descs(24);
    const DenseOffloadPlan plan = make_manual_plan(descs, 4);
    DenseWeightStreamer sm;
    std::string err;
    check(init_and_fill(sm, dev, plan, descs, err), "ooo init succeeds");
    if (!sm.active()) return;

    cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), s);
    // Out-of-order & abrupt mid-pass abort.
    sm.begin_pass();
    for (int id : {0, 1, 2, 3, 10, 11, 12, 5, 23, 7}) {
        ScopedStreamWeight g(&sm, (uint32_t) id, nullptr, s);
        check(launch_verify(g.get(), descs[id].bytes, (uint32_t) (id + 7), d_bad, s), "ooo acquire verify");
    }
    // Restart full pass immediately without explicit sync.
    sm.prefetch_pass(10);  // a cancelled request primed a different range
    sm.begin_pass();
    for (int id = 0; id < 24; ++id) {
        ScopedStreamWeight g(&sm, (uint32_t) id, nullptr, s);
        check(launch_verify(g.get(), descs[id].bytes, (uint32_t) (id + 7), d_bad, s), "restart full pass");
    }
    // Partial range begin_pass (mirrors chunked prompt layers l0..l1).
    sm.reset_stats();
    sm.prefetch_pass(12);
    const uint64_t primed = sm.stats().bytes_transferred;
    sm.prefetch_pass(12);
    sm.begin_pass(12);
    check(primed > 0 && sm.stats().bytes_transferred == primed && sm.stats().passes == 1,
          "draft lookahead and the matching forward share the same DMA copies");
    for (int id = 12; id < 24; ++id) {
        ScopedStreamWeight g(&sm, (uint32_t) id, nullptr, s);
        check(launch_verify(g.get(), descs[id].bytes, (uint32_t) (id + 7), d_bad, s), "partial range pass");
    }
    const uint32_t bad = read_bad(d_bad, s);
    check(bad == 0, "ooo/abort/partial range bit-exact");
    check(sm.stats().prefetch_hits == 12 && sm.stats().on_demand_copies == 0,
          "partial range begin_pass prefetches cleanly");
    // Unstreamed fallback passes pointer through untouched.
    const uint8_t* sentinel = reinterpret_cast<const uint8_t*>(0x12345678ull);
    ScopedStreamWeight gf(&sm, kNoStreamId, sentinel, s);
    check(gf.get() == sentinel, "kNoStreamId passes fallback pointer through");
    check(sm.sync(), "ooo sync ok");
    sm.release();
}

// A cancelled draft can leave the prefix in flight. Borrow unaligned payloads up to the
// exact last byte, use them on two passes, then let a prompt overwrite the whole loan.
void test_borrowed_cache(int dev, cudaStream_t s, uint32_t* bad) {
    const auto descs = make_descs(12);
    const auto plan = make_manual_plan(descs, 3);
    DenseWeightStreamer sm;
    std::string err;
    check(init_and_fill(sm, dev, plan, descs, err), "cache init");
    if (!sm.active()) return;
    uint64_t room = descs[4].bytes, payload = descs[4].bytes;
    for (int i = 0; i < 4; ++i) {
        room += descs[i].vram_bytes;
        payload += descs[i].bytes;
    }
    uint8_t* scratch = nullptr;
    check(cudaMalloc(&scratch, room) == cudaSuccess, "prompt scratch allocation");
    if (!scratch) return;
    const auto pass = [&] {
        sm.begin_pass();
        for (const auto& d : descs) {
            ScopedStreamWeight w(&sm, d.id, nullptr, s);
            check(launch_verify(w.get(), d.bytes, d.id + 7, bad, s), "cached and streamed weights are accessible");
        }
    };
    cudaMemsetAsync(bad, 0, sizeof(*bad), s);
    sm.prefetch_pass();
    check(sm.cache_region(scratch, room, s) == cudaSuccess && sm.cached_bytes() == payload, "cache exact fit including padding");
    pass();
    check(sm.stats().bytes_transferred == sm.host_bytes(), "primed projections are not copied twice from the host");
    sm.reset_stats();
    check(sm.cache_region(scratch, room, s) == cudaSuccess, "decode retains the same loan");
    sm.prefetch_pass();
    pass();
    check(sm.stats().bytes_transferred == sm.host_bytes() - payload && sm.stats().bytes_from_cache == payload &&
              !sm.stats().on_demand_copies, "the next pass skips the cached prefix without a lookahead miss");
    sm.drop_cache();
    cudaMemsetAsync(scratch, 0, room, s);
    sm.reset_stats();
    pass();
    check(!sm.cached_bytes() && sm.stats().bytes_transferred == sm.host_bytes(), "prompt pass reloads the discarded prefix");
    check(sm.cache_region(scratch, room - 1, s) == cudaSuccess &&
              sm.cached_bytes() == payload - descs[4].bytes + descs[6].bytes,
          "one byte short skips an oversized matrix but admits a later small one");
    pass();
    check(read_bad(bad, s) == 0, "cache, overwrite and smaller reloan are bit-exact");
    sm.drop_cache();
    check(sm.borrow(6 * kMiB, UINT64_MAX, 0, s) == cudaSuccess && !sm.loan_bytes(), "an optional cache never consumes the reserve");
    check(sm.borrow(6 * kMiB, 0, 6 * kMiB, s) == cudaSuccess && !sm.loan_bytes(), "growth headroom is not a cache budget");
    check(sm.borrow(6 * kMiB, 0, 0, s) == cudaSuccess && sm.loan_bytes() <= 6 * kMiB &&
              sm.loan_payload() == descs[0].bytes + descs[1].bytes + descs[3].bytes + descs[6].bytes,  // next 2 MiB do not fit
          "charge allocation pages but count only complete packed payloads");
    const auto loan = sm.loan_payload();
    check(sm.cache_region(scratch, room, s) == cudaSuccess && sm.cached_bytes() > loan, "decode adds prompt scratch after the loan");
    pass();
    sm.drop_cache();
    cudaMemsetAsync(scratch, 0, room, s);
    sm.reset_stats();
    pass();
    check(sm.stats().bytes_transferred == sm.host_bytes() - loan && sm.stats().on_demand_copies == 0,
          "a prompt retains precisely the loan and skips its PCIe traffic");
    sm.prefetch_pass();
    check(sm.borrow(sm.loan_bytes() - 1, 0, 0, s) == cudaSuccess && sm.stats().pressure_returns == 1 &&
              sm.reclaim() == cudaSuccess && !sm.cached_bytes() && !sm.loan_bytes(),
          "one byte of pressure revokes the loan even with an outstanding lookahead");
    pass();
    check(read_bad(bad, s) == 0 && !sm.stats().on_demand_copies, "first pass after KV eviction has no stale addresses or misses");
    check(sm.borrow(6 * kMiB, 0, 0, s) == cudaSuccess && sm.loan_bytes(), "capacity released by KV is reusable");
    check(sm.borrow(6 * kMiB, 0, 6 * kMiB, s) == cudaSuccess && sm.loan_bytes(), "growth margin does not churn a live loan");
    check(sm.reclaim() == cudaSuccess, "final loan returned");
    cudaFree(scratch);
}

// Five 3 MiB payloads take 16 MiB in a single arena but 20 MiB in 4 MiB regions.
// The first pass must use the available headroom for rounding, not fetch the tail twice.
void test_fragmented_loan(int dev, cudaStream_t st, uint32_t* bad) {
    auto descs = make_descs(5);
    for (auto& d : descs) d.bytes = 3 * kMiB;
    auto plan = make_manual_plan(descs, 2);
    plan.loan_region_bytes = 4 * kMiB;
    DenseWeightStreamer sm;
    std::string err;
    check(init_and_fill(sm, dev, plan, descs, err), "fragmented loan init");
    if (!sm.active()) return;
    check(sm.borrow(20 * kMiB, 0, 0, st) == cudaSuccess && sm.all_cached() && sm.loan_bytes() == 20 * kMiB,
          "each independent region charges its own pages on the first pass");
    const auto generation = sm.generation();
    sm.reset_stats();
    cudaMemsetAsync(bad, 0, sizeof(*bad), st);
    for (int pass = 0; pass < 2; ++pass) {
        check(sm.borrow(20 * kMiB, 0, 0, st) == cudaSuccess, "steady-state fragmented budget");
        sm.begin_pass();
        for (const auto& d : descs) {
            ScopedStreamWeight w(&sm, d.id, nullptr, st);
            check(launch_verify(w.get(), d.bytes, d.id + 7, bad, st), "fragmented cached payload");
        }
    }
    check(read_bad(bad, st) == 0 && !sm.stats().bytes_transferred && sm.generation() == generation,
          "no extra transfer or graph invalidation on the second window");
    check(sm.reclaim_if_needed(20 * kMiB - 1, 0) == cudaSuccess && sm.loan_bytes() == 16 * kMiB,
          "one byte of pressure releases the last rounded allocation only");
    // The working set contracts as the first pages are given back. The second
    // reading is still short, although the charged bytes suggested a fit.
    uint64_t missing = 0;
    const auto moving = [&] {
        const uint64_t free = sm.loan_bytes() == 16 * kMiB ? 10 : sm.loan_bytes() == 12 * kMiB ? 11 : 12;
        return PhaseBudget{free * kMiB, 8 * kMiB};
    };
    {
        ScopedStreamWeight first(&sm, 0, nullptr, st);
        check(sm.reclaim_for_growth(16 * kMiB, 4 * kMiB, moving, missing) == cudaErrorNotReady &&
                  sm.loan_bytes() == 16 * kMiB, "a live consumer prevents partial returns");
    }
    check(sm.reclaim_for_growth(16 * kMiB, 4 * kMiB, moving, missing) == cudaSuccess && !missing &&
              sm.loan_bytes() == 8 * kMiB, "KV remeasures actual room and keeps the unneeded loan prefix");
    // A per-map reserve refusal survives a stale, optimistic preflight. Release exactly
    // one rounded region, remeasure, and invalidate the captured addresses only once.
    const auto epoch = sm.generation();
    int samples = 0;
    const auto fits = [&] { ++samples; return PhaseBudget{12 * kMiB, 8 * kMiB}; };
    {
        ScopedStreamWeight held(&sm, 0, nullptr, st);
        check(sm.reclaim_for_growth(16 * kMiB, 4 * kMiB, fits, missing, 1) == cudaErrorNotReady &&
                  sm.loan_bytes() == 8 * kMiB && sm.generation() == epoch, "late reserve miss cannot revoke an active lease");
    }
    samples = 0;
    check(sm.reclaim_for_growth(16 * kMiB, 4 * kMiB, fits, missing, 1) == cudaSuccess && !missing && samples == 2 &&
              sm.loan_bytes() == 4 * kMiB && sm.generation() == epoch + 1, "one-byte late reserve miss retires one region before remap");
    const auto stuck = [] { return PhaseBudget{12 * kMiB - 1, 8 * kMiB}; };
    check(sm.reclaim_for_growth(16 * kMiB, 4 * kMiB, stuck, missing) == cudaSuccess && missing == 1 && !sm.loan_bytes(),
          "persistent one-byte shortage refuses only after all revocable regions are gone");
    sm.begin_pass();
    for (const auto& d : descs) {
        ScopedStreamWeight w(&sm, d.id, nullptr, st);
        check(launch_verify(w.get(), d.bytes, d.id + 7, bad, st), "ring access after a refused growth");
    }
    check(read_bad(bad, st) == 0, "refused growth leaves the DMA ring and every weight usable");
}

void test_sparse_leases(int dev, cudaStream_t st, uint32_t* bad) {
    auto descs = make_descs(9);
    for (auto& d : descs) d.bytes = d.id == 0 ? 3 * kMiB : kMiB;
    auto plan = make_manual_plan(descs, 3);
    plan.loan_region_bytes = 4 * kMiB;
    DenseWeightStreamer sm;
    std::string err;
    check(init_and_fill(sm, dev, plan, descs, err), "sparse ring init");
    if (!sm.active()) return;
    uint8_t* buffer = nullptr;
    check(cudaMalloc(&buffer, sm.host_bytes() + 1) == cudaSuccess, "scratch capacity");
    if (!buffer) return;
    cudaMemsetAsync(bad, 0, sizeof(*bad), st);
    const auto pass = [&](int from) {
        sm.begin_pass((uint32_t) from);
        for (const auto& d : descs) if (d.id >= (uint32_t) from) {
            ScopedStreamWeight w(&sm, d.id, nullptr, st);
            check(launch_verify(w.get(), d.bytes, d.id + 7, bad, st), "mixed placement bytes");
        }
    };
    for (int cycle = 0; cycle < 12; ++cycle) {
        const uint64_t budget = (cycle % 2 ? 2 * kMiB : sm.host_bytes()) + (cycle % 3) - 1;
        const uint64_t before = sm.generation();
        sm.prefetch_pass(2);
        check(sm.cache_region(buffer, budget, st) == cudaSuccess && sm.generation() > before &&
                  sm.cached_bytes() == std::min(sm.host_bytes(), budget / kMiB * kMiB), "exact, -1, +1, sparse and full promotions");
        const auto gen = sm.generation();
        pass(0);
        sm.reset_stats();
        pass(0);
        if (budget >= sm.host_bytes() - 1) check(sm.stats().bytes_transferred == 0, "zero or one remaining matrix stays resident");
        check(sm.stats().on_demand_copies == 0 && sm.generation() == gen, "repeated access reuses sparse plan");
        const auto* p = sm.acquire(1, nullptr, st);
        check(p && sm.drop_cache() == cudaErrorNotReady && sm.generation() == gen, "a held reader blocks scratch reuse");
        sm.release_tensor(1, st);
        check(sm.drop_cache() == cudaSuccess, "release enables scratch reuse");
        cudaMemsetAsync(buffer, 0, sm.host_bytes(), st);
        pass(3);
    }
    cudaStream_t alt = nullptr;
    check(cudaStreamCreateWithFlags(&alt, cudaStreamNonBlocking) == cudaSuccess, "second reader stream");
    sm.prefetch_pass();
    auto* shared = sm.acquire(0, nullptr, alt);
    check(shared && sm.acquire(0, nullptr, st) == shared, "two readers see the same payload");
    check(launch_verify(shared, descs[0].bytes, 7, bad, alt), "other-stream reader");
    sm.release_tensor(0, alt);
    sm.prefetch_pass(4);
    check(sm.borrow(10 * kMiB, 0, 0, st) == cudaErrorNotReady, "cannot replace a live ring slot");
    check(launch_verify(shared, descs[0].bytes, 7, bad, st), "surviving reader after cancelled lookahead");
    sm.release_tensor(0, st);
    pass(0);
    check(sm.borrow(10 * kMiB, 0, 0, st) == cudaSuccess && sm.loan_bytes() == 10 * kMiB, "regional loan charge");
    sm.prefetch_pass();
    const auto gen = sm.generation();
    check(sm.reclaim_if_needed(8 * kMiB, 0) == cudaSuccess && sm.loan_bytes() > 0 && sm.loan_bytes() <= 8 * kMiB &&
              sm.generation() > gen, "one page of growth retains the unneeded region");
    const auto smaller = sm.generation();
    check(sm.borrow(10 * kMiB, 0, 2 * kMiB, st) == cudaSuccess && smaller == sm.generation(), "hysteresis after growth");
    check(sm.reclaim_if_needed(4 * kMiB, 0) == cudaSuccess && sm.loan_bytes() == 4 * kMiB, "keep the first live region");
    pass(0);
    const auto retained = sm.acquire(0, nullptr, st);
    sm.release_tensor(0, st);
    const auto partial = sm.generation();
    check(sm.borrow(10 * kMiB - 1, 0, 2 * kMiB, st) == cudaSuccess && sm.generation() == partial,
          "one byte below a whole region plus headroom must not churn the plan");
    check(sm.borrow(10 * kMiB + 1, 0, 2 * kMiB, st) == cudaSuccess && sm.loan_bytes() == 8 * kMiB && sm.generation() > partial,
          "a recovered budget refills without first revoking every region");
    check(sm.acquire(0, nullptr, st) == retained, "partial refill keeps existing projection addresses");
    sm.release_tensor(0, st);
    const auto restored = sm.generation();
    pass(0);
    sm.reset_stats();
    for (int i = 0; i < 4; ++i) {
        check(sm.borrow(10 * kMiB, 0, 2 * kMiB, st) == cudaSuccess && sm.generation() == restored,
              "no repeated refill at a stable budget");
        pass(0);
    }
    check(sm.stats().bytes_transferred == 0, "the remaining three projections stay in the ring");
    check(sm.reclaim_if_needed(10 * kMiB, UINT64_MAX) == cudaSuccess, "external pressure without KV growth");
    check(sm.reclaim() == cudaSuccess, "return the remaining loan");
    pass(0);
    cudaStreamSynchronize(alt);
    check(read_bad(bad, st) == 0, "sparse, D2D, partial reclaim and cancellation byte parity");
    cudaStreamDestroy(alt);
    cudaFree(buffer);
}

// A new consumer is free to use another stream immediately after a promotion. Keep the
// original writer pending until the reader is enqueued, so missing dependencies are observable.
void test_async_promotion(int dev, cudaStream_t st, uint32_t* bad) {
    auto descs = make_descs(12);
    for (auto& d : descs) d.bytes = kMiB, d.packed = true;
    auto plan = make_manual_plan(descs, 2);
    plan.arena_bytes = 8 * kMiB;
    plan.loan_region_bytes = 4 * kMiB;
    DenseWeightStreamer sm;
    std::string err;
    check(init_and_fill(sm, dev, plan, descs, err), "promotion ring init");
    if (!sm.active()) return;
    uint8_t* scratch = nullptr;
    cudaStream_t other = nullptr;
    check(cudaMalloc(&scratch, 8 * kMiB) == cudaSuccess, "promotion storage");
    if (!scratch) return;
    check(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking) == cudaSuccess, "promotion reader");
    cudaMemsetAsync(scratch, 0, 8 * kMiB, st);
    cudaMemsetAsync(bad, 0, sizeof(*bad), st);
    cudaStreamSynchronize(st);
    std::atomic<bool> release{false};
    auto hold = [](void* p) {
        auto& done = *static_cast<std::atomic<bool>*>(p);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!done.load() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    };
    check(cudaLaunchHostFunc(st, hold, &release) == cudaSuccess, "pause refill stream");
    check(sm.cache_region(scratch, 8 * kMiB, st) == cudaSuccess, "publish eight complete matrices");
    const auto* first = sm.acquire(0, nullptr, other);
    check(first == scratch && cudaStreamQuery(other) == cudaErrorNotReady, "a cache hit waits for the publishing stream");
    release = true;
    check(launch_verify(first, kMiB, 7, bad, other), "first promoted pattern");
    sm.release_tensor(0, other);
    sm.begin_pass();
    int last_miss = -1;
    for (const auto& d : descs) {
        const auto total = sm.stats().bytes_from_cache;
        ScopedStreamWeight w(&sm, d.id, nullptr, other);
        if (total == sm.stats().bytes_from_cache) {
            check(last_miss < 0 || (int) d.id > last_miss + 1, "promotion must not leave a consecutive DMA burst");
            last_miss = (int) d.id;
        }
        check(launch_verify(w.get(), d.bytes, d.id + 7, bad, other), "non-contiguous cached matrices");
    }
    check(!read_bad(bad, other) && sm.stats().bytes_transferred == sm.host_bytes(), "one upload per ID across streams");
    check(sm.drop_cache() == cudaSuccess && sm.sync(), "drain both streams before returning storage");
    cudaStreamSynchronize(st);
    cudaStreamDestroy(other);
    cudaFree(scratch);
}

// The workspace fits one remaining matrix, then a loan gives back four more.
// Its address and size stay constant; the old selection is no longer complete.
void test_reprice_after_trim(int dev, cudaStream_t st, uint32_t* bad) {
    auto descs = make_descs(9);
    for (auto& d : descs) d.bytes = kMiB;
    auto plan = make_manual_plan(descs, 2);
    plan.loan_region_bytes = 4 * kMiB;
    DenseWeightStreamer sm;
    std::string err;
    check(init_and_fill(sm, dev, plan, descs, err), "reprice ring init");
    if (!sm.active()) return;
    uint8_t* scratch = nullptr;
    constexpr uint64_t room = 5 * kMiB;
    check(cudaMalloc(&scratch, room) == cudaSuccess, "reprice scratch");
    if (!scratch) return;
    cudaMemsetAsync(bad, 0, sizeof(*bad), st);
    check(sm.borrow(8 * kMiB, 0, 0, st) == cudaSuccess && sm.loan_payload() == 8 * kMiB &&
              sm.cache_region(scratch, room, st) == cudaSuccess && sm.all_cached(), "fill the last matrix from prompt scratch");
    const auto* tail = sm.acquire(8, nullptr, st);
    sm.release_tensor(8, st);
    check(tail == scratch && sm.reclaim_if_needed(8 * kMiB - 1, 0) == cudaSuccess && !sm.all_cached(),
          "one byte of KV growth revokes a complete region");
    sm.reset_stats();
    check(sm.cache_region(scratch, room, st) == cudaSuccess && sm.all_cached() && sm.loan_bytes() == 4 * kMiB &&
              sm.stats().refill_bytes == 4 * kMiB, "revoked matrices fit the untouched idle tail without a new allocation");
    const auto generation = sm.generation();
    for (int i = 0; i < 3; ++i) {
        check(sm.cache_region(scratch, room, st) == cudaSuccess, "retain idle workspace");
        sm.begin_pass();
        for (const auto& d : descs) {
            ScopedStreamWeight w(&sm, d.id, nullptr, st);
            check((d.id != 8 || w.get() == tail) && launch_verify(w.get(), d.bytes, d.id + 7, bad, st),
                  "retained pointer and evicted payloads after partial return");
        }
    }
    check(!read_bad(bad, st) && sm.stats().bytes_transferred == 4 * kMiB && sm.generation() == generation,
          "steady decode neither recopies the revoked page nor invalidates graphs");
    check(sm.drop_cache() == cudaSuccess, "return scratch after reprice");
    cudaFree(scratch);
}

// A live prompt grows across a cache boundary by one byte, then gives the region back.
void test_phase_resize(int dev, cudaStream_t st, uint32_t* bad) {
    auto descs = make_descs(9);
    for (auto& d : descs) d.bytes = 3 * kMiB;
    DenseWeightStreamer sm;
    std::string err;
    check(init_and_fill(sm, dev, make_manual_plan(descs, 4), descs, err), "packed ring opens");
    if (!sm.active()) return;
    check(sm.ring_vram_bytes() == 12 * kMiB, "the live ring pays for just three pages per two slots");
    uint8_t* arena = nullptr;
    const uint64_t bytes = 12 * kMiB;
    check(cudaMalloc(&arena, bytes) == cudaSuccess, "shared prompt arena");
    if (!arena) return;
    cudaMemsetAsync(bad, 0, sizeof(*bad), st);
    check(sm.cache_region(arena, bytes, st) == cudaSuccess, "warm scratch loan");
    const auto old = sm.generation();
    {
        ScopedStreamWeight w(&sm, 3, nullptr, st);
        check(sm.cache_region(arena, bytes - 1, st) == cudaErrorNotReady && sm.generation() == old,
              "a resize cannot displace a live reader");
    }
    sm.reset_stats();
    check(sm.cache_region(arena, bytes - 1, st) == cudaSuccess && sm.cached_bytes() == 9 * kMiB &&
              sm.stats().refill_bytes == 0, "partial eviction preserves the entire valid prefix");
    cudaMemsetAsync(arena + bytes - 1, 0, 1, st);
    for (int step = 0; step < 3; ++step) {
        if (step == 1) {
            check(sm.cache_region(arena, bytes, st) == cudaSuccess && sm.cached_bytes() == bytes &&
                      sm.stats().refill_bytes + sm.stats().reused_device_bytes == 3 * kMiB,
                  "growth reuses the previous nine MiB, not another full upload");
        } else if (step == 2) {
            check(sm.cache_region(arena, 0, st) == cudaSuccess && !sm.cached_bytes(), "full prompt takes every byte back");
            cudaMemsetAsync(arena, 0, bytes, st);
        }
        sm.begin_pass();
        for (const auto& d : descs) {
            ScopedStreamWeight w(&sm, d.id, nullptr, st);
            check(launch_verify(w.get(), d.bytes, d.id + 7, bad, st), "ring pointer after prompt transition");
        }
    }
    check(!read_bad(bad, st) && !sm.stats().on_demand_copies, "no stale cached pointer or stalled prefetch after resize");
    cudaFree(arena);
}

// Finishing a verification can queue more work after the pick. Its events must not
// follow the ring into another request or disappear when the next pass reuses it.
void test_deferred_timing(int dev, cudaStream_t st) {
    const auto descs = make_descs(2);
    DenseWeightStreamer sm;
    std::string err;
    diagnostics().profile = true;
    diagnostics().draft_log = "dense-stream-timing";
    const bool ok = init_and_fill(sm, dev, make_manual_plan(descs, 2), descs, err);
    diagnostics().draft_log.clear();
    diagnostics().profile = false;
    check(ok, "profiled ring initialization");
    if (!ok) return;
    window_trace::Entry previous{}, next{};
    window_trace::active = &previous;
    sm.profile_stage(DenseStage::compact, st);
    sm.begin_pass();
    for (const auto& d : descs) {
        ScopedStreamWeight w(&sm, d.id, nullptr, st);
        check(w.get() != nullptr, "profiled read");
    }
    sm.profile_stage(DenseStage::idle, st);
    cudaStreamSynchronize(st);
    sm.profile_collect();
    sm.profile_stage(DenseStage::commit, st);
    const auto* src = sm.host_ptr(descs.front().id);
    uint8_t* dst = nullptr;
    check(cudaMalloc(&dst, descs.front().bytes) == cudaSuccess, "commit destination");
    if (dst) cudaMemcpyAsync(dst, src, descs.front().bytes, cudaMemcpyHostToDevice, st);
    sm.profile_stage(DenseStage::idle, st);
    sm.profile_defer_tail();
    window_trace::active = &next;
    sm.profile_stage(DenseStage::sample, st);
    if (dst) cudaMemsetAsync(dst, 0, descs.front().bytes, st);
    sm.profile_stage(DenseStage::idle, st);
    cudaStreamSynchronize(st);
    sm.profile_collect();
    window_trace::active = nullptr;
    if (previous.tail) previous.tail->collect(previous.w.dense);
    check(previous.w.dense.ms[(size_t) DenseStage::commit] > 0 && next.w.dense.ms[(size_t) DenseStage::commit] == 0 &&
              previous.w.dense.h2d == sm.host_bytes() && !next.w.dense.h2d && !previous.w.dense.dropped &&
              !previous.w.dense.pending, "post-pick GPU work belongs only to its originating window");
    cudaFree(dst);
}

// D: Forced OOM rollback returns false, non-empty error, active()==false, and frees VRAM.
void test_forced_oom_rollback(int dev) {
    size_t free_before = 0, total_before = 0;
    cudaMemGetInfo(&free_before, &total_before);
    const auto descs = make_descs(4);
    DenseOffloadPlan bad_plan = make_manual_plan(descs, 4);
    bad_plan.ring_slot_bytes = 1024ull * kMiB * 1024ull;  // 1 TiB per slot
    bad_plan.ring_vram_bytes = bad_plan.ring_slot_bytes * 4;
    DenseWeightStreamer sm;
    std::string err;
    const bool ok = sm.init(dev, bad_plan, descs, err);
    check(!ok, "forced OOM init returns false");
    check(!err.empty(), "forced OOM populates error message");
    check(!sm.active(), "forced OOM leaves streamer inactive");
    check(cudaGetLastError() == cudaSuccess, "forced OOM leaves no sticky CUDA error");
    size_t free_after = 0, total_after = 0;
    cudaMemGetInfo(&free_after, &total_after);
    const int64_t diff = (int64_t) free_before - (int64_t) free_after;
    check(diff <= (int64_t) kVramLeakTol, "forced OOM returns VRAM within tolerance");
}

// E: 20x lifecycle soak (init -> multi-pass -> sync -> release) with VRAM leak check.
void test_lifecycle_soak(int dev, cudaStream_t s, uint32_t* d_bad) {
    const auto descs = make_descs(12);
    const DenseOffloadPlan plan = make_manual_plan(descs, 3);
    size_t free_before = 0, total_before = 0;
    cudaMemGetInfo(&free_before, &total_before);
    for (int iter = 0; iter < 20; ++iter) {
        DenseWeightStreamer sm;
        std::string err;
        check(init_and_fill(sm, dev, plan, descs, err), "soak init");
        if (!sm.active()) return;
        cudaMemsetAsync(d_bad, 0, sizeof(uint32_t), s);
        for (int pass = 0; pass < 3; ++pass) {
            sm.begin_pass();
            for (int id = 0; id < 12; ++id) {
                ScopedStreamWeight g(&sm, (uint32_t) id, nullptr, s);
                check(launch_verify(g.get(), descs[id].bytes, (uint32_t) (id + 7), d_bad, s), "soak verify");
            }
        }
        check(read_bad(d_bad, s) == 0, "soak pass bit-exact");
        check(sm.sync(), "soak sync");
        sm.release();
        check(!sm.active(), "soak release clears active()");
    }
    size_t free_after = 0, total_after = 0;
    cudaMemGetInfo(&free_after, &total_after);
    const int64_t diff = (int64_t) free_before - (int64_t) free_after;
    check(diff <= (int64_t) kVramLeakTol, "20x lifecycle soak leaks no VRAM");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        std::printf("SKIP: no CUDA device available\n");
        return 77;
    }
    const int dev = 0;
    cudaSetDevice(dev);
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL: cudaStreamCreateWithFlags failed\n");
        return 1;
    }
    uint32_t* d_bad = nullptr;
    if (cudaMalloc(&d_bad, sizeof(uint32_t)) != cudaSuccess) {
        cudaStreamDestroy(s);
        std::printf("FAIL: cudaMalloc d_bad failed\n");
        return 1;
    }
    {
        size_t before = 0, after = 0, total = 0;
        cudaMemGetInfo(&before, &total);
        uint64_t room = std::min<uint64_t>(before, 128 * kMiB);
        const uint64_t cap = room;
        std::string err;
        check(measure_dense_room(31 * kMiB + 1, room, err) && room > 0 && room <= cap,
              "a residency measurement never expands the original physical limit");
        cudaMemGetInfo(&after, &total);
        check(after + kVramLeakTol >= before, "measurement frees its whole allocation before placement");
    }
    test_ring_parity_and_prefetch(dev, s, d_bad);
    test_out_of_order_abort_and_partial_range(dev, s, d_bad);
    test_borrowed_cache(dev, s, d_bad);
    test_fragmented_loan(dev, s, d_bad);
    test_sparse_leases(dev, s, d_bad);
    test_async_promotion(dev, s, d_bad);
    test_reprice_after_trim(dev, s, d_bad);
    test_phase_resize(dev, s, d_bad);
    test_deferred_timing(dev, s);
    // A plan with fewer tensors than slots needs no replacement or speculative wrap-around.
    for (int n : {0, 1, 2}) {
        auto descs = make_descs(n);
        DenseWeightStreamer tiny;
        std::string err;
        check(init_and_fill(tiny, dev, make_manual_plan(descs, 4), descs, err), "tiny plan");
        cudaMemsetAsync(d_bad, 0, sizeof(*d_bad), s);
        for (int pass = 0; pass < 3; ++pass) {
            tiny.begin_pass();
            for (const auto& d : descs) {
                ScopedStreamWeight w(&tiny, d.id, nullptr, s);
                check(launch_verify(w.get(), d.bytes, d.id + 7, d_bad, s), "tiny ring reader");
            }
        }
        check(read_bad(d_bad, s) == 0 && tiny.stats().bytes_transferred == tiny.host_bytes(), "tiny plan never retransmits");
    }
    test_forced_oom_rollback(dev);
    test_lifecycle_soak(dev, s, d_bad);
    cudaFree(d_bad);
    cudaStreamDestroy(s);
    std::printf("dense_weight_streamer_test: %s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
