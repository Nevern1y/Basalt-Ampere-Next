#pragma once
#include "basalt/core/diag.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>

namespace basalt::core::window_trace {
using Clock = std::chrono::steady_clock;
inline long long us(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}
// Disjoint intervals on one stream. Transfer and compute timelines may overlap.
enum class Stage : uint8_t { idle, h2d, refill, consumed, ready, projection, attention, gate_up, down, head,
                             draft, selector, sample, compact, commit, count };
struct Dense {
    std::array<double, (size_t) Stage::count> ms{};
    uint64_t h2d = 0, refill = 0, cached = 0, resident = 0, wasted = 0, generation = 0, scratch = 0, loan = 0;
    long long enqueue_us = 0, kv_us = 0, reclaim_us = 0, workspace_us = 0;
    unsigned transfers = 0, dropped = 0, pending = 0;
    uint64_t local = 0, shared = 0, local_budget = 0, shared_budget = 0;
    double first_ms = 0, last_ms = 0, overlap_ms = 0;
};
struct WindowTrace { Dense dense; };
struct Deferred {
    virtual void collect(Dense&) noexcept = 0;
    virtual ~Deferred() = default;
};
struct Entry {
    WindowTrace w;
    std::unique_ptr<Deferred> tail;
};
inline thread_local Entry* active = nullptr;
}  // namespace basalt::core::window_trace
