// Only whole 32-output pairs may move across the DMA boundary. Scales stay with the suffix.
#pragma once

#include "basalt/core/dense_weight_streamer.hpp"
#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace basalt::models::museglimmer {

// The file is [input tile][output pair]; both the DMA ring and resident tails
// use [output pair][warp][input step]. Never materialize a second matrix.
inline void exl3_pack_pair(uint8_t* dst, const uint8_t* data, size_t tile, int inputs, int pairs, int p) {
    for (int j = 0; j < inputs; ++j) {
        const int at = (j % 4) * (inputs / 4) + j / 4;
        std::memcpy(dst + at * tile, data + (j * pairs + p) * tile, tile);
    }
}

// A whole-tensor transfer includes suh and svh. Their combined size can exceed
// one pair (e.g. a 6656 x 19968 gate), but those bytes are never tile input.
inline int exl3_pack_prefix(uint8_t* dst, const uint8_t* data, size_t bytes, size_t tile, int inputs, int pairs) {
    const size_t pair = tile * inputs;
    const int count = std::min(pairs, int(bytes / pair));
    for (int p = 0; p < count; ++p) exl3_pack_pair(dst + p * pair, data, tile, inputs, pairs, p);
    const size_t payload = count * pair;
    if (bytes > payload) std::memcpy(dst + payload, data + payload, bytes - payload);
    return count;
}


// A fresh probe may see a briefly empty desktop. Credit only the allocations
// being released, never more than the cap measured when the weights landed.
constexpr uint64_t contracted_cap(uint64_t original, uint64_t charged, uint64_t free) {
    return charged < original && free < original - charged ? charged + free : 0;
}

struct Exl3Transfer {
    uint32_t id;
    uint64_t pair;
    int pairs;
};

// Price the smallest per-layer DMA slot that fits. Include the resident tails as a
// single arena contribution: every pair is already a multiple of the arena alignment.
// The common planner still owns selector placement, page rounding and ring pricing.
inline core::DenseOffloadPlan exl3_layout(const std::vector<core::DenseTensorDesc>& descs,
                                         const std::vector<Exl3Transfer>& down, core::DenseOffloadBudget budget,
                                         std::vector<std::pair<uint32_t, uint64_t>>& prefixes) {
    prefixes.clear();
    if (down.size() <= 2) return {};
    auto trial = descs;
    std::vector<uint64_t> limits;
    for (auto& d : trial) if (!d.allow_mapped) d.must_resident = true;
    for (const auto& m : down) {
        if (!m.pair || m.pair % 256 || m.pairs < 1 || m.id >= descs.size() || !descs[m.id].packed ||
            (uint64_t) m.pairs > descs[m.id].bytes / m.pair) return {};
        for (int i = 1; i <= m.pairs; ++i) limits.push_back(i * m.pair);
    }
    std::sort(limits.begin(), limits.end());
    limits.erase(std::unique(limits.begin(), limits.end()), limits.end());
    budget.min_ring_slots = budget.max_ring_slots = 2;
    auto& tail = trial.emplace_back();
    tail.id = (uint32_t) descs.size();
    tail.must_resident = tail.packed = true;
    for (const auto slot : limits) {
        tail.bytes = 0;
        for (const auto& m : down) {
            auto& d = trial[m.id];
            d.bytes = std::min((uint64_t) m.pairs, slot / m.pair) * m.pair;
            d.must_resident = false;
            tail.bytes += descs[m.id].bytes - d.bytes;
        }
        auto plan = core::plan_dense_offload(trial, budget);
        if (!plan.fits) continue;
        for (auto id : plan.streamed_ids) prefixes.emplace_back(id, trial[id].bytes);
        return plan;
    }
    return {};
}
}  // namespace basalt::models::museglimmer
