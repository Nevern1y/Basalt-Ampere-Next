// Byte accounting at a phase boundary. The adapter owns the mappings, reader fences and eviction order.
#pragma once

#include "basalt/platform/system.hpp"

#include <cstdint>

namespace basalt::core {

// A paging GPU shares its local budget with the desktop, including under WSL2.
// A small explicit value is an error, not permission to substitute another value.
struct DenseVramReserve {
    int mib;
    int minimum;

    static constexpr DenseVramReserve resolve(bool given, int requested, bool paging) {
        return {given ? requested : (paging ? 384 : 256), paging ? 256 : 128};
    }
    static DenseVramReserve current(bool given, int requested) {
        return resolve(given, requested, platform::gpu_memory_pages());
    }
    bool valid() const { return mib >= minimum; }
    std::string error() const { return "--vram-reserve-mib must be at least " + std::to_string(minimum) + " MiB"; }
    uint64_t bytes() const { return uint64_t(mib) << 20; }
};

struct PhaseBudget {
    uint64_t free;       // already limited by the device/OS; excludes all live allocations
    uint64_t reserve;    // must survive the transition, even when free was already below it

    constexpr uint64_t available() const noexcept { return free > reserve ? free - reserve : 0; }

    // Required release before committing `growth`. Saturate instead of wrapping a refused request.
    constexpr uint64_t shortfall(uint64_t growth = 0) const noexcept {
        if (free >= reserve) return growth > available() ? growth - available() : 0;
        const uint64_t debt = reserve - free;
        return growth > UINT64_MAX - debt ? UINT64_MAX : growth + debt;
    }

    // Cap existing optional storage, without granting new bytes. Its owner rounds down to a legal boundary.
    constexpr uint64_t keep(uint64_t mapped, uint64_t growth = 0) const noexcept {
        const uint64_t need = shortfall(growth);
        return mapped > need ? mapped - need : 0;
    }

    // Restoring an existing phase is distinct from starting a new loan. An entire previous
    // placement can come back above its floor; a partial refill also keeps growth headroom.
    constexpr uint64_t restore(uint64_t wanted, uint64_t headroom) const noexcept {
        const uint64_t room = available();
        return room >= wanted ? wanted : PhaseBudget{room, headroom}.available();
    }
};

}  // namespace basalt::core
