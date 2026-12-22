#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace basalt::models::qwen4exp::serve {

// Compare completed short text reads, not queue time or the cost of an entire long prompt.
// Keep the baseline until both paths are measured. At most one minimum-size prefill chunk
// may switch; no extrapolation of a short prefill's rate beyond its measured length.
struct ShortReadCosts {
    static constexpr int baseline = 64, limit = 256;
    struct Band {
        double batch_row_ms = 0, refill_ms = 0, forced_row_ms = 0;
        int max_rows = 0;
        bool blocked = false;
    } bands[5];
    double anchor_ms = 0, window_ms = 0;
    int last_batch = -1;
    bool refill_pending = false;
    static int band(int rows) { return rows <= 32 ? 0 : rows <= 64 ? 1 : rows <= 96 ? 2 : rows <= 128 ? 3 : 4; }
    static void learn(double& value, double sample) {
        if (value <= 0) value = sample;
        else value += .35 * (std::clamp(sample, .5 * value, 2 * value) - value);
    }
    void observe_batch(double ms, int rows, bool lent) {
        last_batch = band(rows);
        auto& b = bands[last_batch];
        learn(b.batch_row_ms, ms / rows);
        b.max_rows = std::max(b.max_rows, rows);
        b.blocked = false;
        if (!lent) b.refill_ms = 0;
        refill_pending = lent;
    }
    void observe_refill(double ms) { learn(bands[last_batch].refill_ms, ms); }

    // Decode often offers fewer rows than a prompt window. Measure the common
    // fixed work with one-row rounds instead of charging it again per missing row.
    void observe_window(double ms, int rows, int width) {
        if (rows == 1) {
            learn(anchor_ms, ms);
            return;
        }
        if (rows * 2 < width || rows > width) return;
        const double slope = std::clamp((ms - anchor_ms) / (rows - 1), 0.0, ms / rows);
        const double full = ms + slope * (width - rows);
        if (window_ms <= 0) window_ms = full;
        else window_ms += (full - window_ms) * (full < window_ms ? 0.75 : 0.5);
    }
    double prefill_ms(int rows) const {
        const int key = band(rows);
        if (bands[key].blocked) return 0;
        int nearest = last_batch;
        for (int i = 0; i < 5; ++i)
            if (bands[i].max_rows && !bands[i].blocked &&
                (nearest < 0 || bands[nearest].blocked || std::abs(key - i) < std::abs(key - nearest))) nearest = i;
        if (nearest < 0 || bands[nearest].blocked) return 0;
        const auto& b = bands[nearest];
        return b.refill_ms + b.batch_row_ms * std::min(rows, b.max_rows);
    }
    bool windows(int rows, int width) const {
        if (rows <= baseline) return true;
        if (rows > limit || width <= 1 || window_ms <= 0) return false;
        const double forced = bands[band(rows)].forced_row_ms * rows;
        return std::max(forced, ((rows + width - 1) / width) * window_ms) < 0.85 * prefill_ms(rows);
    }
    // A completed forced read includes commits and any tail. If the predicted
    // saving failed to materialize, remeasure prefill before extending again.
    void observe_read(double ms, int rows, int width) {
        if (rows < width) return;
        auto& b = bands[band(rows)];
        learn(b.forced_row_ms, ms / rows);
        window_ms = b.forced_row_ms * width;
        if (rows > baseline && ms >= prefill_ms(rows)) b.blocked = true;
    }
};

// One spare checkpoint at the last completed natural boundary before a short edit. Preserve the
// original MMQ grid, including a possibly shorter first chunk. Zero means no extra save.
inline int64_t branch_checkpoint(int64_t start, int64_t end, int64_t chunk, int64_t head, int64_t every) {
    constexpr int64_t edit_rows = 128;
    if (every <= 0 || chunk <= 0 || end - start <= chunk) return 0;
    const int64_t first = head > 0 && head < chunk ? head : chunk;
    const int64_t room = end - start - edit_rows;
    if (room < first) return 0;
    const int64_t fresh = first + (room - first) / chunk * chunk;
    return fresh >= every ? start + fresh : 0;
}

// A full branch that cannot fit can still park one complete chunk prefix. The
// loader prices its actual KV layout; never interpolate a recurrent state.
template<class Fits>
int64_t parkable_boundary(int64_t start, int64_t candidate, int64_t chunk, int64_t every, Fits fits) {
    if (!candidate || fits(candidate)) return candidate;
    int64_t lo = 1, hi = (candidate - start - every) / chunk;
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (fits(candidate - mid * chunk)) hi = mid - 1;
        else lo = mid + 1;
    }
    const int64_t boundary = candidate - lo * chunk;
    return boundary >= start + every ? boundary : 0;
}

// Verify windows stage offset + cell and capture the base table. Only prompt reads
// index by the raw cell and need the table itself moved to the slot's rows.
template <class SetSlotTable, class WindowRead, class PromptRead>
bool slot_read_with_mrope(bool window, bool own_table, SetSlotTable set_slot_table,
                          WindowRead read_window, PromptRead read_prompt) {
    if (window) return read_window();
    if (!own_table) return read_prompt();
    set_slot_table(true);
    struct Restore {
        SetSlotTable& set;
        ~Restore() { set(false); }
    } restore{set_slot_table};
    return read_prompt();
}

}  // namespace basalt::models::qwen4exp::serve
