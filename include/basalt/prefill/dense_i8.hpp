// include/basalt/prefill/dense_i8.hpp - the prompt path's dense attention projections on int8 tensor cores
// (mma m16n8k32 s8) reading the Q8_0 blocks the pack carries IN PLACE: no planes copy, no load-time pass, every
// supported weight is covered from the first call. cp.async moves the raw 34 B-block rows into smem slots and the
// mma fragments undo the 2-byte scale offset with one PRMT; the B side is the block_q8_1_mmq activation buffer
// read in place. Each 32-value block scales its int32 dot by d_x * d_y and the fp32 sums follow MMQ's per-block
// order, so the products are bit for bit MMQ's (measured on real layer weights). Shapes: K % 256 == 0 (the Q8_0
// row stride K * 17 / 16 is then a multiple of 16 and the block drift is warp-uniform) and N % 128 == 0.
// Gated by BASALT_DENSE_I8=1, read once: off costs nothing and allocates nothing.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::dense_i8 {

/// Whether this ggml type is a Q8_0 weight the kernel can read (the DS4.1 dense attention tensors).
bool supported(int ggml_type);

/// BASALT_DENSE_I8=1, read once: the gate the prefill path checks per call.
bool active();

/// Whether `gemm` takes this shape: Q8_0, K % 256 == 0, N % 128 == 0, and the current device's opt-in shared
/// memory holds the tile. Anything else (a smaller-tile card included) stays on MMQ.
bool usable(int ggml_type, int64_t N, int64_t K, int groups);

/// For every group g, `M` output rows into dst + g * N with row stride `ld_dst` (floats): the g-th Q8_0 matrix
/// of [N][K] (`groups` of them, N * K * 34 / 32 bytes apart) times rows [g * M, (g + 1) * M) of `xq` - the q8_1
/// activations `mmq::quantize` wrote for weights of this type (the block_q8_1_mmq layout, D4 scales, R = groups
/// * M rows of K values). `M` up to the grid's 65535 tiles.
/// False when this card cannot run the kernel (its shared-memory opt-in, or the launch failed): nothing was
/// written, the caller must take the product on MMQ instead.
bool gemm(const void* w, int64_t N, int64_t K, int groups, float* dst, const void* xq, int64_t M, int64_t ld_dst,
          void* stream);

}  // namespace basalt::prefill::dense_i8
