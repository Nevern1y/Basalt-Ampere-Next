// tests/core/dense_weight_plan_test.cpp - CPU tests for dense weight offload planning and host budget math.
#include "basalt/core/dense_weight_streamer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace basalt::core;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

int g_failures = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    }
}

bool contains(const std::vector<uint32_t>& v, uint32_t id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

bool strictly_sorted(const std::vector<uint32_t>& v) {
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] <= v[i - 1]) return false;
    return true;
}

DenseTensorDesc make_desc(uint32_t id, uint64_t bytes, int prio, bool allow_mapped = false, bool must_resident = false) {
    DenseTensorDesc d;
    d.id = id;
    d.bytes = bytes;
    d.vram_bytes = (bytes + 255) & ~(uint64_t) 255;
    d.priority = prio;
    d.allow_mapped = allow_mapped;
    d.must_resident = must_resident;
    return d;
}

// 1. Zero-overhead fast path: when all weights + required VRAM fit, nothing spills and ring_slots == 0.
void test_fast_path_all_fit() {
    std::vector<DenseTensorDesc> descs;
    descs.push_back(make_desc(0, 661 * kMiB, 0, true, false));
    descs.push_back(make_desc(1, 661 * kMiB, 3, false, true));
    for (uint32_t l = 0; l < 4; ++l) {
        const uint32_t base = 2 + l * 3;
        descs.push_back(make_desc(base + 0, 12 * kMiB, 1));
        descs.push_back(make_desc(base + 1, 64 * kMiB, 3));
        descs.push_back(make_desc(base + 2, 64 * kMiB, 3));
    }
    DenseOffloadBudget b;
    b.vram_free = 16 * kGiB;
    b.vram_required = 2 * kGiB;
    b.host_budget = 0;  // Must still succeed on fast path even with zero host budget.
    const DenseOffloadPlan p = plan_dense_offload(descs, b);
    check(p.fits, "fast path fits");
    check(p.mapped_ids.empty(), "fast path maps nothing");
    check(p.streamed_ids.empty(), "fast path streams nothing");
    check(p.ring_slots == 0 && p.ring_vram_bytes == 0 && p.ring_slot_bytes == 0, "fast path allocates zero ring VRAM");
    check(p.host_mapped_bytes == 0 && p.host_streamed_bytes == 0, "fast path uses zero host RAM");
    check(p.vram_shortfall == 0 && p.host_shortfall == 0, "fast path has zero shortfall");
}

// 2. Realistic 30B dense NVFP4 layout on 12 GiB and 10 GiB VRAM + 16 GiB RAM budget.
void test_dense_30b_spill_priority() {
    std::vector<DenseTensorDesc> descs;
    uint32_t next_id = 0;
    const uint32_t embd_id = next_id++;
    descs.push_back(make_desc(embd_id, 661 * kMiB, 0, true, false));
    const uint32_t head_id = next_id++;
    descs.push_back(make_desc(head_id, 661 * kMiB, 3, false, true));

    std::vector<uint32_t> attn_o_ids, attn_qgkv_ids, mlp_ids;
    for (int l = 0; l < 52; ++l) {
        const uint32_t qgkv = next_id++;
        const uint32_t o = next_id++;
        const uint32_t g = next_id++;
        const uint32_t u = next_id++;
        const uint32_t d = next_id++;
        descs.push_back(make_desc(qgkv, 22 * kMiB, 1));
        descs.push_back(make_desc(o, 12 * kMiB, 1));
        descs.push_back(make_desc(g, 74 * kMiB, 3));
        descs.push_back(make_desc(u, 74 * kMiB, 3));
        descs.push_back(make_desc(d, 74 * kMiB, 3));
        attn_qgkv_ids.push_back(qgkv);
        attn_o_ids.push_back(o);
        mlp_ids.push_back(g);
        mlp_ids.push_back(u);
        mlp_ids.push_back(d);
    }

    // Total weights ~ 14.3 GiB. On 12 GiB free with 1.5 GiB non-weight VRAM -> 10.5 GiB available for weights+ring.
    DenseOffloadBudget b12;
    b12.vram_free = 12 * kGiB;
    b12.vram_required = 1536 * kMiB;
    b12.host_budget = 16 * kGiB;
    b12.min_ring_slots = 3;
    b12.max_ring_slots = 4;
    b12.ring_vram_cap = 256 * kMiB;
    const DenseOffloadPlan p12 = plan_dense_offload(descs, b12);
    check(p12.fits, "30B 12GiB plan fits");
    check(contains(p12.mapped_ids, embd_id), "30B 12GiB maps token embedding first");
    check(!contains(p12.streamed_ids, head_id) && !contains(p12.mapped_ids, head_id), "30B 12GiB keeps output head resident");
    check(strictly_sorted(p12.streamed_ids), "30B 12GiB streamed_ids strictly ascending");
    check(p12.ring_slots >= 3 && p12.ring_slots <= 4, "30B 12GiB ring_slots in [3,4]");
    check(p12.vram_weights_bytes + p12.ring_vram_bytes + b12.vram_required <= b12.vram_free,
          "30B 12GiB respects VRAM bound including ring");
    check(p12.host_mapped_bytes + p12.host_streamed_bytes <= b12.host_budget, "30B 12GiB respects host budget");

    // Verify attn_o (12 MiB, prio 1) spills before attn_qgkv (22 MiB, prio 1), and attn spills before MLP (prio 3).
    size_t spilled_o = 0, spilled_qgkv = 0, spilled_mlp = 0;
    for (uint32_t id : attn_o_ids) spilled_o += contains(p12.streamed_ids, id) ? 1 : 0;
    for (uint32_t id : attn_qgkv_ids) spilled_qgkv += contains(p12.streamed_ids, id) ? 1 : 0;
    for (uint32_t id : mlp_ids) spilled_mlp += contains(p12.streamed_ids, id) ? 1 : 0;
    check(spilled_o == attn_o_ids.size(), "30B 12GiB spills all smaller attn_o before larger attn_qgkv/MLP");
    check(spilled_qgkv > 0, "30B 12GiB spills attn_qgkv after attn_o");
    if (spilled_mlp > 0) check(spilled_qgkv == attn_qgkv_ids.size(), "30B 12GiB never spills MLP before all attn");

    // On 10 GiB free with 2.0 GiB non-weight VRAM -> spills into MLP and still fits cleanly.
    DenseOffloadBudget b10 = b12;
    b10.vram_free = 10 * kGiB;
    b10.vram_required = 2 * kGiB;
    const DenseOffloadPlan p10 = plan_dense_offload(descs, b10);
    check(p10.fits, "30B 10GiB plan fits");
    check(strictly_sorted(p10.streamed_ids), "30B 10GiB streamed_ids strictly ascending");
    check(p10.vram_weights_bytes + p10.ring_vram_bytes + b10.vram_required <= b10.vram_free,
          "30B 10GiB respects VRAM bound");
    check(p10.ring_slots >= 3, "30B 10GiB keeps at least min_ring_slots");
    check(p10.host_streamed_bytes > p12.host_streamed_bytes, "30B 10GiB spills more than 12GiB");
}

// 3. Hybrid mixer + attention + MLP (27B class) on 10 GiB VRAM: mixer/attn (prio 1) spills before MLP (prio 3).
void test_hybrid_27b_10gb() {
    std::vector<DenseTensorDesc> descs;
    uint32_t next_id = 0;
    descs.push_back(make_desc(next_id++, 700 * kMiB, 3, false, true));  // output.weight
    std::vector<uint32_t> mixer_ids, mlp_ids;
    for (int l = 0; l < 64; ++l) {
        if (l % 4 == 3) {
            mixer_ids.push_back(next_id);
            descs.push_back(make_desc(next_id++, 36 * kMiB, 1));
            mixer_ids.push_back(next_id);
            descs.push_back(make_desc(next_id++, 9 * kMiB, 1));
            mixer_ids.push_back(next_id);
            descs.push_back(make_desc(next_id++, 9 * kMiB, 1));
            mixer_ids.push_back(next_id);
            descs.push_back(make_desc(next_id++, 18 * kMiB, 1));
        } else {
            mixer_ids.push_back(next_id);
            descs.push_back(make_desc(next_id++, 28 * kMiB, 1));
            mixer_ids.push_back(next_id);
            descs.push_back(make_desc(next_id++, 18 * kMiB, 1));
            mixer_ids.push_back(next_id);
            descs.push_back(make_desc(next_id++, 18 * kMiB, 1));
        }
        for (int m = 0; m < 3; ++m) {
            mlp_ids.push_back(next_id);
            descs.push_back(make_desc(next_id++, 58 * kMiB, 3));
        }
    }
    DenseOffloadBudget b;
    b.vram_free = 10 * kGiB;
    b.vram_required = 2 * kGiB;
    b.host_budget = 16 * kGiB;
    b.min_ring_slots = 3;
    b.max_ring_slots = 4;
    b.ring_vram_cap = 256 * kMiB;
    const DenseOffloadPlan p = plan_dense_offload(descs, b);
    check(p.fits, "hybrid 27B 10GiB fits");
    check(p.ring_slots >= 3 && p.ring_slots <= 4, "hybrid 27B ring_slots >= 3");
    check(strictly_sorted(p.streamed_ids), "hybrid 27B streamed_ids sorted");
    size_t spilled_mixer = 0, spilled_mlp = 0;
    for (uint32_t id : mixer_ids) spilled_mixer += contains(p.streamed_ids, id) ? 1 : 0;
    for (uint32_t id : mlp_ids) spilled_mlp += contains(p.streamed_ids, id) ? 1 : 0;
    check(spilled_mixer == mixer_ids.size(), "hybrid 27B spills all mixer/attn before MLP");
    check(spilled_mlp > 0, "hybrid 27B spills some MLP once mixer/attn is exhausted");
}

// 4. Tight host RAM / WDDM cap must refuse cleanly with positive host_shortfall.
void test_host_budget_refusal() {
    std::vector<DenseTensorDesc> descs;
    descs.push_back(make_desc(0, 512 * kMiB, 0, true, false));
    descs.push_back(make_desc(1, 512 * kMiB, 1));
    descs.push_back(make_desc(2, 512 * kMiB, 1));
    descs.push_back(make_desc(3, 512 * kMiB, 3));
    DenseOffloadBudget b;
    b.vram_free = 1500 * kMiB;
    b.vram_required = 500 * kMiB;
    b.host_budget = 600 * kMiB;  // Not enough for > 1.5 GiB needed spill.
    b.min_ring_slots = 2;
    b.max_ring_slots = 4;
    const DenseOffloadPlan p = plan_dense_offload(descs, b);
    check(!p.fits, "tight host RAM refused");
    check(p.host_shortfall > 0, "tight host RAM reports positive host_shortfall");
}

// 5. Impossible VRAM budget (even spilling everything / all must_resident) reports positive vram_shortfall.
void test_vram_refusal() {
    std::vector<DenseTensorDesc> descs;
    descs.push_back(make_desc(0, 2 * kGiB, 0, false, true));
    descs.push_back(make_desc(1, 2 * kGiB, 1, false, true));
    DenseOffloadBudget b;
    b.vram_free = 3 * kGiB;
    b.vram_required = 1 * kGiB;
    b.host_budget = 32 * kGiB;
    const DenseOffloadPlan p = plan_dense_offload(descs, b);
    check(!p.fits, "all must_resident over VRAM refused");
    check(p.vram_shortfall > 0, "must_resident refusal reports positive vram_shortfall");

    // Non-weight VRAM alone exceeds vram_free (even with empty descs).
    DenseOffloadBudget b2;
    b2.vram_free = 2 * kGiB;
    b2.vram_required = 3 * kGiB;
    b2.host_budget = 32 * kGiB;
    const DenseOffloadPlan p2 = plan_dense_offload({}, b2);
    check(!p2.fits && p2.vram_shortfall == kGiB, "required > free reports exact shortfall");
}

// 6. ring_vram_cap shrinks slot count without violating min_ring_slots.
void test_ring_vram_cap_floor() {
    std::vector<DenseTensorDesc> descs;
    for (uint32_t i = 0; i < 6; ++i) descs.push_back(make_desc(i, 100 * kMiB, 1));
    DenseOffloadBudget b;
    b.vram_free = 550 * kMiB;
    b.vram_required = 50 * kMiB;
    b.host_budget = 8 * kGiB;
    b.min_ring_slots = 3;
    b.max_ring_slots = 4;
    b.ring_vram_cap = 220 * kMiB;  // 4 * 100 MiB exceeds 220 MiB; floor is 3 slots.
    const DenseOffloadPlan p = plan_dense_offload(descs, b);
    check(p.fits, "ring_vram_cap plan fits");
    check(p.ring_slots == 3, "ring_vram_cap shrinks 4 -> 3 respecting min_ring_slots floor");
    check(p.ring_vram_bytes == 300 * kMiB, "ring_vram_bytes matches 3 * 100 MiB");
}

void test_dma_spacing() {
    std::vector<DenseTensorDesc> d;
    for (uint32_t i = 0; i < 16; ++i) {
        d.push_back(make_desc(i * 2, 4 * kMiB, 1));
        d.push_back(make_desc(i * 2 + 1, 12 * kMiB, 3, false, true));
    }
    DenseOffloadBudget b;
    b.vram_free = 248 * kMiB;
    b.min_ring_slots = b.max_ring_slots = 2;
    b.host_budget = 16 * kMiB;
    const auto p = plan_dense_offload(d, b);
    check(p.fits && p.host_streamed_bytes == b.host_budget && p.vram_weights_bytes + p.ring_vram_bytes == b.vram_free,
          "spacing cannot overrun the exact host or device budget");
    check(p.streamed_ids.size() == 4 && p.streamed_ids.front() < 8 && p.streamed_ids.back() >= 24,
          "four transfers must not cluster at the start of sixteen layers");
    for (size_t i = 1; i < p.streamed_ids.size(); ++i)
        check(!(p.streamed_ids[i] % 2) && p.streamed_ids[i] >= p.streamed_ids[i - 1] + 6, "resident work between uploads");
    --b.host_budget;
    check(!plan_dense_offload(d, b).fits, "spreading equal transfers cannot make a missing host byte available");
}

void test_staging_charge() {
    // Six independently rounded weights. Four 3 MiB slots fit in a single 12 MiB allocation.
    std::vector<DenseTensorDesc> descs;
    for (uint32_t i = 0; i < 6; ++i) descs.push_back({i, 3 * kMiB, 4 * kMiB});
    DenseOffloadBudget b;
    b.vram_free = 12 * kMiB;
    b.host_budget = 18 * kMiB;
    b.min_ring_slots = 3;
    const auto four = plan_dense_offload(descs, b);
    check(four.fits && four.ring_slots == 4 && four.ring_vram_bytes == b.vram_free,
          "one shared allocation pays for staging, no charge per subrange");
    b.vram_free = 10 * kMiB;
    const auto three = plan_dense_offload(descs, b);
    check(three.fits && three.ring_slots == 3 && three.host_streamed_bytes == b.host_budget &&
              three.ring_vram_bytes == b.vram_free, "a legal three-reader ring avoids an unnecessary refusal");
    --b.vram_free;
    const auto denied = plan_dense_offload(descs, b);
    check(!denied.fits && denied.vram_shortfall == 1, "concurrency floor never traded for an apparent fit");
}

void test_exact_small_budget() {
    const auto fixed = make_desc(7, 1024, 3, false, true);
    const auto table = make_desc(12, 512, 0, true);
    DenseOffloadBudget b;
    b.vram_required = 257;
    b.vram_free = 1281;
    for (int delta : {-1, 0, 1}) {
        b.host_budget = (uint64_t) (512 + delta);
        const auto p = plan_dense_offload({fixed, table}, b);
        check(p.fits == (delta >= 0) && p.streamed_ids.empty() && p.ring_slots == 0,
              "mapped-only placement on the exact host boundary");
        if (p.fits) check(p.mapped_ids == std::vector<uint32_t>{12} && p.vram_weights_bytes == 1024,
                          "the fixed tensor cannot be charged to both budgets");
    }
    b.host_budget = 512;
    for (int delta : {-1, 0, 1}) {
        b.vram_free = (uint64_t) (1281 + delta);
        auto p = plan_dense_offload({fixed, table}, b);
        check(p.fits == (delta >= 0) && p.vram_shortfall == (uint64_t) (delta < 0), "exact VRAM boundary");
    }
}

// 7. compute_dense_host_budget edge cases (Windows WDDM pin < RAM, Linux unknown pin, user cap, zero).
void test_packed_cost() {
    // Two allocations would cost 4 MiB. A one-byte overrun of their shared page must
    // not slip through, and removing a mapped peer must reprice the remaining arena.
    std::vector<DenseTensorDesc> d{make_desc(0, kMiB + 1, 0, true), make_desc(1, kMiB - 256, 1, false, true)};
    for (auto& t : d) t.packed = true;
    DenseOffloadBudget b;
    b.vram_required = 257;
    b.vram_free = 2 * kMiB + b.vram_required;
    const auto p = plan_dense_offload(d, b);
    check(p.fits && p.arena_bytes == 2 * kMiB && p.vram_weights_bytes == p.arena_bytes, "last 256-byte slice fits in shared page");
    --b.vram_free;
    auto q = plan_dense_offload(d, b);
    check(!q.fits && q.vram_shortfall == 1 && q.host_shortfall == d.front().bytes, "one byte short with no host pin");
    b.host_budget = d.front().bytes;
    q = plan_dense_offload(d, b);
    check(q.fits && q.mapped_ids == std::vector<uint32_t>{0} && q.arena_bytes == kMiB - 256 &&
          q.vram_weights_bytes == kMiB, "spill recalculates small allocation charge");
    b.host_budget = 0;
    b.vram_free += 2;
    ++d[1].bytes;
    q = plan_dense_offload(d, b);
    check(!q.fits && q.vram_shortfall == 2 * kMiB - 1, "alignment crosses shared page by one byte");
    d[0].bytes = UINT64_MAX - 1;
    check(!plan_dense_offload(d, b).fits, "arena overflow must refuse before allocation");
}

void test_revocable_placement() {
    // A small streamed attention ring and larger MLP projections, plus mandatory
    // device data and a mapped table. The host cap already excludes the KV archive.
    std::vector<DenseTensorDesc> d{make_desc(0, 16 * kMiB, 0, true), make_desc(1, 32 * kMiB, 3, false, true)};
    for (uint32_t i = 2; i < 6; ++i) d.push_back(make_desc(i, 4 * kMiB, 1));
    for (uint32_t i = 6; i < 14; ++i) d.push_back(make_desc(i, 32 * kMiB, 3));
    for (auto& t : d) t.packed = true;
    DenseOffloadBudget b;
    b.vram_free = 296 * kMiB;
    b.host_budget = 320 * kMiB;
    b.max_ring_slots = 2;
    auto plan = plan_dense_offload(d, b);
    plan.loan_region_bytes = plan.ring_slot_bytes;
    check(plan.fits && plan.ring_vram_bytes == 8 * kMiB && plan.host_mapped_bytes == 16 * kMiB &&
          plan.host_streamed_bytes == 16 * kMiB, "mandatory homes at exact device limit");
    const auto original = plan.streamed_ids;
    auto single = plan;
    single.ring_slots = 1;
    check(!single.make_revocable(d, b.host_budget, kMiB) && single.streamed_ids == original,
          "a one-reader ring cannot back additional simultaneous leases");
    check(!plan.make_revocable(d, 96 * kMiB - 1, 128 * kMiB) && plan.streamed_ids == original &&
          plan.arena_bytes == 288 * kMiB && plan.ring_vram_bytes == 8 * kMiB && plan.host_streamed_bytes == 16 * kMiB,
          "one extra matrix costs more staging than it releases; keep mandatory placement intact");
    auto limited = plan;
    check(limited.make_revocable(d, 96 * kMiB, 128 * kMiB) == 8 * kMiB && limited.host_streamed_bytes == 80 * kMiB &&
          limited.ring_vram_bytes == 64 * kMiB && limited.loan_region_bytes == 32 * kMiB && limited.arena_bytes == 224 * kMiB,
          "two extra matrices fit exactly: accept partial protection net of the larger ring");
    auto spaced = plan;
    check(spaced.make_revocable(d, b.host_budget, 64 * kMiB) == 72 * kMiB && spaced.streamed_ids.size() == 8 &&
          spaced.streamed_ids.back() >= 12 && std::includes(spaced.streamed_ids.begin(), spaced.streamed_ids.end(),
                                                          original.begin(), original.end()),
          "additional transfers span the layers without reassigning the mandatory DMA weights");
    const auto saved = plan.make_revocable(d, b.host_budget, 128 * kMiB);
    check(saved >= 128 * kMiB && saved < 160 * kMiB && plan.ring_slots == 2 && plan.mapped_ids == std::vector<uint32_t>{0} &&
          !contains(plan.streamed_ids, 1) && strictly_sorted(plan.streamed_ids) && plan.arena_bytes == plan.vram_weights_bytes &&
          saved + plan.vram_weights_bytes + plan.ring_vram_bytes == b.vram_free,
          "a short cache does not cap protection; preserve the head, table and DMA concurrency");
    b.vram_free = 320 * kMiB;
    auto direct = plan_dense_offload(d, b);
    check(direct.fits && !direct.make_revocable(d, b.host_budget, UINT64_MAX) && direct.streamed_ids.empty() &&
          !direct.ring_slots, "fully resident models never start streaming to prepare for pressure");
}

void test_host_budget_math() {
    check(compute_dense_host_budget(20 * kGiB, true, 12 * kGiB, true, 0) == 12 * kGiB,
          "Windows pin_budget < ram_budget selects pin_budget");
    check(compute_dense_host_budget(8 * kGiB, true, 16 * kGiB, true, 0) == 8 * kGiB,
          "ram_budget < pin_budget selects ram_budget");
    check(compute_dense_host_budget(16 * kGiB, true, 0, false, 0) == 16 * kGiB,
          "unknown pin_budget uses ram_budget");
    check(compute_dense_host_budget(0, false, 10 * kGiB, true, 0) == 10 * kGiB,
          "unknown ram_budget uses pin_budget");
    check(compute_dense_host_budget(20 * kGiB, true, 12 * kGiB, true, 6 * kGiB) == 6 * kGiB,
          "user_limit caps combined budget");
    check(compute_dense_host_budget(20 * kGiB, true, 12 * kGiB, true, 50 * kGiB) == 12 * kGiB,
          "user_limit above safe budget does not raise it");
    check(compute_dense_host_budget(0, false, 0, false, 4 * kGiB) == 4 * kGiB,
          "neither probe known falls back to user_limit");
    check(compute_dense_host_budget(0, false, 0, false, 0) == 0,
          "all unknown returns 0");
    check(compute_dense_host_budget(0, true, 12 * kGiB, true, 0) == 0,
          "known zero ram_budget returns 0");
}

}  // namespace

int main() {
    // Six equal projections plus the non-streamable head. Keeping three simultaneous leases must
    // not spend the caller's reserve or charge the head a second time.
    for (uint64_t extra : {0ull, 1ull}) {
        DenseProjectionPlan plan;
        for (int i = 0; i < 6; ++i) plan.add(std::to_string(i), 2 * kMiB, 2 * kMiB, false);
        std::string err;
        const bool fits = plan.fit(12 * kMiB - extra, 2 * kMiB, 16 * kMiB, 12 * kMiB, err);
        check(fits == !extra, "a three-input launch cannot consume the last byte of the reserve");
        if (fits) check(plan.placement.ring_slots == 3 && plan.ids.size() == 6 &&
                        plan.placement.vram_weights_bytes == 4 * kMiB, "the resident head is not a staging slot");
    }
    test_fast_path_all_fit();
    test_dense_30b_spill_priority();
    test_hybrid_27b_10gb();
    test_host_budget_refusal();
    test_vram_refusal();
    test_ring_vram_cap_floor();
    test_host_budget_math();
    test_packed_cost();
    test_staging_charge();
    test_dma_spacing();
    test_revocable_placement();
    test_exact_small_budget();
    std::printf("dense_weight_plan_test: %s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
