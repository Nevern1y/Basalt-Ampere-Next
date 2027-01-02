#pragma once
#include <cstdint>

namespace basalt::models::museglimmer {
constexpr bool exl3_type(int t) { return t >= 163 && t <= 168; }
constexpr int exl3_padded(int rows) { return (rows + 127) / 128 * 128; }
constexpr uint64_t exl3_bytes(int t, int k, int rows) {
    return uint64_t(k) * exl3_padded(rows) * (t - 160) / 16 + 2ull * (k + exl3_padded(rows));
}

// Rearrange the packed input tiles once. Each of four warps owns a contiguous
// range of tile pairs. Both scale vectors retain their original ordering.
void exl3_pair_tiles(int type, const void* src, void* dst, int k, int rows, void* stream);

// Permute a wide trellis in place. The temporary need only hold one
// 8-byte lane of every input-tile / output-pair combination.
void exl3_reorder_bounded(int type, void* data, int k, int rows, void* scratch, uint64_t scratch_bytes, void* stream);

struct Exl3Projection {
    int type;
    const void* weight;
};

// Combine the separate Q, gate, K and V products or the two MLP inputs.
// Each matrix keeps its own bitrate and input transform. Buffers for the four attention
// outputs are consecutive. The MLP writes the BF16 SwiGLU result directly.
void exl3_qgkv(Exl3Projection q, Exl3Projection gate, Exl3Projection key, Exl3Projection value,
               const void* input, float* output, int tokens, int k, int qd, int kd, void* scratch, void* stream);
void exl3_swiglu(Exl3Projection gate, Exl3Projection up, const void* input, void* output, int tokens,
                 int k, int width, void* scratch, void* stream);

// An output-pair boundary in a reordered trellis. A staged prefix
// supplies the first rows and the resident suffix includes both scales.
struct Exl3Tail {
    const void* data = nullptr;
    int first_row = 0;
    uint64_t prefix_bytes(int type, int k) const { return uint64_t(first_row) * k * (type - 160) / 16; }
};

// DFlash only. The optional second matrix fuses SwiGLU and writes
// BF16 activations. Allocate rows * tokens floats per matrix for the
// output and tokens * (k + sizeof(float)) bytes per matrix for scratch.
void exl3_draft_product(int type, const void* weight, const void* input, float* output, int tokens,
                        int k, int rows, void* scratch, void* stream,
                        const void* up = nullptr, void* activated = nullptr);

// Scratch holds tokens * k halves, then tokens * (padded - rows) floats. Input is contiguous BF16 or float, output is strided float.
void exl3_dense(int type, const void* weight, const void* input, bool bf16, float* output, int ld, int tokens,
                int k, int rows, void* scratch, void* stream, float multiplier = 1.f, float softcap = 0.f,
                Exl3Tail resident = {});
}  // namespace basalt::models::museglimmer
