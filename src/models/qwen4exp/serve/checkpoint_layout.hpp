#pragma once

#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

namespace basalt::models::qwen4exp::serve {

struct VisImg {   ///< a picture's rows [start, start + n) and their grid
    int32_t start = 0, n = 0, nx = 0, ny = 0;
    bool grid() const { return nx > 0 && ny > 0 && (int64_t) nx * ny == n; }
};
inline constexpr int kVisMaxImages = 256;
inline constexpr size_t kHeadBytes = 3 * sizeof(int32_t) + (size_t) kVisMaxImages * sizeof(VisImg);

// The early RAM reservation, late VRAM allowance and serving slot must agree on the packed size.
inline size_t slot_checkpoint_bytes(const core::SessionState& slot, const core::ModelGeometry& g,
                                    const core::Dflash2Drafter& draft) {
    const size_t state = core::conversation_checkpoint_bytes(slot, g);
    return state ? kHeadBytes + state + draft.checkpoint_bytes() : 0;
}

}  // namespace basalt::models::qwen4exp::serve
