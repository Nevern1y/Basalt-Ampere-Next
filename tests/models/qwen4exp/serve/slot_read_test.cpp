#include "models/qwen4exp/serve/slot_read.hpp"

#include <cstdio>
#include <initializer_list>

// Model the row address at capture time, not the contents of the position table.
// A window supplies the slot offset in its index; prompt kernels supply only the cell.
int main() {
    using basalt::models::qwen4exp::serve::branch_checkpoint;
    basalt::models::qwen4exp::serve::ShortReadCosts cost;
    if (cost.windows(96, 8)) return 1;
    cost.observe_batch(800, 160, false);
    cost.observe_window(1, 1, 8);
    if (cost.windows(96, 8)) return 1;
    cost.observe_window(15, 6, 8);
    if (!cost.windows(96, 8) || cost.windows(96, 1) || cost.windows(96, 2) || cost.windows(257, 8)) return 1;
    cost.observe_window(300, 8, 8);
    if (cost.windows(96, 8)) return 1;
    // The header is not a full window. A slow read must not keep selecting
    // windows on the strength of optimistic partial decode timings alone.
    cost.observe_read(1, 4, 8);
    if (cost.windows(96, 8)) return 1;
    cost.observe_read(240, 64, 8);
    if (!cost.windows(96, 8) || cost.windows(192, 8)) return 1;
    cost.observe_read(500, 96, 8);
    cost.observe_window(4, 8, 8);
    if (cost.windows(96, 8) || !cost.windows(64, 8)) return 1;
    cost = {};
    cost.observe_batch(600, 96, true);
    cost.observe_window(25, 1, 8);
    cost.observe_window(40, 6, 8);
    if (cost.windows(96, 8)) return 1;
    cost.observe_refill(60);
    if (!cost.windows(96, 8) || cost.windows(97, 8)) return 1;
    cost.observe_batch(100, 192, false);
    if (!cost.windows(96, 8) || cost.windows(192, 8)) return 1;
    cost.observe_read(750, 96, 8);
    if (cost.prefill_ms(96) != 0 || cost.prefill_ms(192) != 100) return 1;
    cost.observe_batch(640, 96, false);
    if (cost.prefill_ms(96) <= 600 || cost.prefill_ms(96) >= 640) return 1;
    // A single 128K user turn, with a different last line after a continuation. Only its last usable
    // completed chunk can survive alongside the system root and turn in a three-entry chain.
    if (branch_checkpoint(0, 130555, 5888, 0, 16384) != 129536 ||
        branch_checkpoint(0, 130555, 5888, 0, 0) || branch_checkpoint(0, 8192, 8192, 0, 1024) ||
        branch_checkpoint(0, 8199, 4096, 0, 1024) != 4096 || branch_checkpoint(4096, 9216, 4096, 0, 16384) ||
        branch_checkpoint(4096, 9216, 4096, 0, 4096) != 8192 ||
        branch_checkpoint(100, 11364, 4096, 1024, 4096) != 9316 ||
        branch_checkpoint(0, 4223, 4096, 0, 4096) || branch_checkpoint(0, 4224, 4096, 0, 4096) != 4096)
        return 1;
    using basalt::models::qwen4exp::serve::parkable_boundary;
    // An irregular first chunk, then 4096 rows per chunk. The cache may hold
    // the whole candidate, exactly the first eligible chunk, or neither.
    for (int limit : {0, 9216, 9315, 9316, 13411, 13412, 17507, 17508, 20000}) {
        auto fits = [=](int64_t n) { return n <= limit; };
        const int expected = limit >= 17508 ? 17508 : limit >= 13412 ? 13412 : limit >= 9316 ? 9316 : 0;
        if (parkable_boundary(100, 17508, 4096, 8192, fits) != expected ||
            parkable_boundary(100, 0, 4096, 0, fits) != 0) return 1;
    }
    constexpr int offset = 64, cell = 7;
    for (int window : {0, 1}) for (int own : {0, 1}) for (int success : {0, 1}) {
        int base = 0, selections = 0, windows = 0, prompts = 0, row = -1;
        const bool ok = basalt::models::qwen4exp::serve::slot_read_with_mrope(window, own,
            [&](bool select) { ++selections; base = select ? offset : 0; },
            [&] { ++windows; row = base + (own ? offset : 0) + cell; return success != 0; },
            [&] { ++prompts; row = base + cell; return success != 0; });
        if (row != cell + (own ? offset : 0) || base != 0 || selections != (own && !window ? 2 : 0) ||
            windows != window || prompts != 1 - window || ok != (success != 0)) {
            std::fprintf(stderr, "window=%d own=%d success=%d: row=%d base=%d selections=%d\n",
                         window, own, success, row, base, selections);
            return 1;
        }
    }
    return 0;
}
