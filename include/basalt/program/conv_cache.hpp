// include/basalt/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in src/program/serve/state.hpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it;
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace basalt::program::conv_cache {

/// A continuation that re-renders the last reply still holds its entire prompt.
/// Keep other conversations in RAM instead of copying the whole live KV for a
/// short discarded reply. A real branch below the last checkpoint still parks.
inline bool park_branch(int64_t live, int64_t kept, int64_t deepest, int64_t minimum) {
    if (live < minimum) return false;
    return kept == 0 || kept < deepest || live - kept >= minimum;
}

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// The most checkpoints the chains can hold together: `prompt_cache` in the solo chain and in a batch slot's request, two
/// in every other slot (`slots` 0: the solo chain alone).
inline size_t pool_most(int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    return (size_t) (slots > 0 ? 2 * (uint64_t) prompt_cache + 2 * (uint64_t) slots : (uint64_t) prompt_cache);
}

/// Retained states, excluding the block a save fills before eviction. Two blocks suffice for one retained state.
inline size_t pool_checkpoints(uint64_t pool_bytes, uint64_t checkpoint_bytes, int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    const uint64_t most = pool_most(prompt_cache, slots);
    if (checkpoint_bytes == 0) return (size_t) most;
    const uint64_t fit = pool_bytes / checkpoint_bytes;
    return fit < 2 ? 0 : (size_t) std::min(fit - 1, most);
}

inline constexpr int64_t kDefaultPoolMiB = 4096;

struct PoolPlan {
    size_t target = 0;   // before host pressure; zero for an unusable numeric limit
    size_t keep = 0;     // full-sized states, excluding the save
    size_t add = 0;      // new blocks to reserve, including the save if not already paid for
};

/// `room` is pinnable RAM after the OS reserve and startup headroom. Already reserved whole blocks
/// have reduced it. Work in blocks so a very large state or request cannot overflow a byte product.
inline PoolPlan plan_pool(uint64_t base, bool automatic, uint64_t bytes, int prompt_cache, int slots,
                          std::optional<uint64_t> room, size_t held) {
    if (prompt_cache <= 0 || !bytes) return {};
    const size_t fit = pool_checkpoints(base, bytes, prompt_cache, slots);
    size_t target = fit;
    if (automatic) {
        // Grow for one conversation, not for every possible slot. Preserve a larger base's capacity
        // for small states, but never grow a profile beyond the unprofiled engine's pool.
        const size_t limit = pool_checkpoints(uint64_t(kDefaultPoolMiB) << 20, bytes, prompt_cache, 0);
        target = std::max(fit, limit);
    }
    if (!target) return {};
    const size_t paid = std::min(held, target + 1);
    const size_t available = room ? (size_t) (*room / bytes) : (fit + 1 > paid ? fit + 1 - paid : 0);
    const size_t add = std::min(target + 1 - paid, available);
    if (paid + add < 2) return {target, 0, 0};
    return {target, paid + add - 1, add};
}

/// The checkpoint to drop once the chains hold more than the pool: `chains[c]` are chain c's stamps, its root first.
/// Pin roots while there is room for a turn beside them. Otherwise protect each chain's last remaining
/// state instead: always dropping the only leaf would make every repeat read that turn from its root.
/// {chains.size(), 0} when every chain is empty.
inline std::pair<size_t, size_t> pool_victim(const std::vector<std::vector<uint64_t>>& chains, size_t capacity) {
    const size_t roots = (size_t) std::count_if(chains.begin(), chains.end(), [](const auto& chain) { return !chain.empty(); });
    size_t vc = chains.size(), vi = 0;
    bool v_pinned = true;
    for (size_t c = 0; c < chains.size(); ++c)
        for (size_t i = 0; i < chains[c].size(); ++i) {
            const bool pinned = roots < capacity ? i == 0 : chains[c].size() == 1;
            if (vc == chains.size() || (v_pinned && !pinned) || (v_pinned == pinned && chains[c][i] < chains[vc][vi])) {
                vc = c;
                vi = i;
                v_pinned = pinned;
            }
        }
    return {vc, vi};
}

}  // namespace basalt::program::conv_cache
