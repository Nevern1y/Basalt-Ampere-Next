// tests/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (src/program/serve): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim;
//   6. a pool shared by every chain: sized by its bytes, never past what the chains can hold, and its victim the least
//      recently used checkpoint across the chains, preserving roots only while a new turn can fit beside them.
#include "basalt/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::conv_cache::plan_pool;
using basalt::program::conv_cache::pool_checkpoints;
using basalt::program::conv_cache::pool_victim;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int run_conv_cache_test() {
    std::printf("conv_cache_test\n");
    {
        using basalt::program::conv_cache::park_branch;
        check(!park_branch(32000, 31800, 31800, 4096), "a short replay of a tool call keeps the parked parent");
        check(park_branch(32000, 26000, 26000, 4096), "an expensive alternate answer can be parked");
        check(park_branch(32000, 31000, 31800, 4096), "branch below the turn checkpoint still parks");
        check(!park_branch(4095, 0, 0, 4096) && park_branch(4096, 0, 0, 4096), "agent switch respects the minimum");
        check(park_branch(32000, 31800, 31800, 0), "zero minimum keeps unconditional parking");
    }
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {
        const uint64_t mib = 1ull << 20;
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 64) == 31, "a 4 GiB pool of 128 MiB checkpoints: 32 fit, one for the save");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 0) == 6, "one chain: never past --prompt-cache");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 2) == 16, "two slots: two chains of --prompt-cache, two per slot");
        check(pool_checkpoints(200 * mib, 128 * mib, 6, 8) == 0, "a pool of fewer than two checkpoints: 0");
        check(pool_checkpoints(0, 0, 6, 4) == 20, "checkpoints of no bytes: the chains' own limit");
        check(pool_checkpoints(4096 * mib, 128 * mib, 0, 4) == 0, "--prompt-cache 0: none");
    }
    {
        const std::vector<std::vector<uint64_t>> chains = {{1, 9, 12}, {}, {2, 5}, {3}};
        const auto v = pool_victim(chains, 5);
        check(v.first == 2 && v.second == 1, "across chains: the least recently used checkpoint that is no root");
        const std::vector<std::vector<uint64_t>> roots = {{4}, {}, {2}, {3}};
        const auto r = pool_victim(roots, 2);
        check(r.first == 2 && r.second == 0, "only roots left: the least recently used root");
        const auto e = pool_victim({{}, {}}, 0);
        check(e.first == 2, "every chain empty: none");
    }
    {
        constexpr uint64_t mib = 1ull << 20, base = 512 * mib, state = 200 * mib;
        const auto automatic = plan_pool(base, true, state, 3, 1, 4 * state, 0);
        check(automatic.keep == 3 && automatic.add == 4, "three 200 MiB states plus the save fit exactly in 800 MiB");
        const auto capped = plan_pool(base, false, state, 3, 1, 4 * state, 0);
        check(capped.keep == 1 && capped.add == 2, "an explicit 512 MiB cap fits one retained state and a save");
        check(pool_victim({{4, 7}}, capped.keep).second == 0, "a one-state pool replaces the old root, not the new turn");
        // The sibling's sole checkpoint is older than the root mounted on retry after an interrupted prefill.
        const auto retry = pool_victim({{4, 7}, {}, {1}}, 2);
        check(retry.first == 0 && retry.second == 0, "two occupied slots: retain the completed retry and the sibling");
        const auto roomy = pool_victim({{4, 7, 8}, {}, {1}}, 3);
        check(roomy.first == 0 && roomy.second == 1, "one spare turn beyond the roots: rotate leaves again");
        const auto crowded = pool_victim({{6}, {2, 9}, {4}, {}}, 3);
        check(crowded.first == 1 && crowded.second == 0, "three active chains: do not discard their only fresh leaf");
        check(!plan_pool(2 * state - 1, false, state, 3, 1, 4 * state, 0).target,
              "a numeric cap a byte short of two blocks is invalid even with ample RAM");
        check(plan_pool(384 * mib, true, 186 * mib, 2, 1, 558 * mib, 0).keep == 2,
              "low RAM profile can pay for two 186 MiB states and the outstanding save");
        check(plan_pool(384 * mib, false, 186 * mib, 2, 1, 558 * mib, 0).keep == 1,
              "an explicit 384 MiB stays a cap");
        check(plan_pool(base, true, state, 3, 3, 4 * state - 1, 0).keep == 2,
              "a single byte of pressure removes a whole block");
        const auto shortfall = plan_pool(base, true, state, 3, 1, 2 * state - 1, 0);
        check(shortfall.target == 3 && !shortfall.keep && !shortfall.add, "pressure: never reserve a stranded save block");
        check(plan_pool(base, true, state, 3, 64, UINT64_MAX, 0).keep == 3, "automatic growth is for one chain, not 64");
        check(plan_pool(base, true, state, 1, 0, UINT64_MAX, 0).keep == 1, "one requested checkpoint is useful");
        check(plan_pool(base, true, state, 3, 1, std::nullopt, 0).keep == 1, "unknown RAM does not fund growth");
        check(!plan_pool(base, true, 300 * mib, 3, 1, std::nullopt, 0).keep, "unknown RAM and an inadequate base: no pool");
        const auto paid = plan_pool(base, true, state, 3, 1, 0, 4);
        check(paid.keep == 3 && !paid.add, "the paid pool stays usable even at zero new headroom");
        const auto partial = plan_pool(base, true, state, 3, 1, state, 2);
        check(partial.keep == 2 && partial.add == 1, "count the early allocation exactly once");
        check(plan_pool(base, true, state, 3, 1, 0, 2).keep == 1, "no later growth past a constrained early reservation");
        check(plan_pool(base, true, 74 * mib, 3, 1, UINT64_MAX, 0).keep == 5, "smaller states keep the old batch capacity");
        check(plan_pool(base, true, mib, 3, 3, UINT64_MAX, 0).keep == 12, "all three slots share the chain limit");
        check(!plan_pool(base, true, state, 0, 1, UINT64_MAX, 0).add && !plan_pool(base, true, 0, 3, 1, UINT64_MAX, 0).add,
              "disabled and stateless sessions need no blocks");
        check(!plan_pool(base, true, UINT64_MAX, INT32_MAX, 64, UINT64_MAX, 0).add, "oversized state cannot wrap into a small request");
        check(plan_pool(base, true, mib, INT32_MAX, 64, UINT64_MAX, 0).add == 4096,
              "a huge prompt count cannot spend all available memory");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
