// include/basalt/prefill/dense_f16.hpp - the prompt path's dense products below sm_89: FP16 tensor cores over rows scaled by
// powers of two, FP16 sums of 64 products added up in FP32.
#pragma once

#include <cstdint>

namespace basalt::prefill::dense16 {

/// The columns every matrix here must be a multiple of: the products one FP16 sum takes.
constexpr int kSum = 64;

/// x [rows][K] as FP16 rows below one in magnitude, each with its power of two: x = h * s.
void scale_rows(const float* x, int64_t rows, int64_t K, uint16_t* h, float* s, void* stream);
/// The same of a block_mxfp8 matrix (K a multiple of 128).
void scale_weights(const uint8_t* w, int64_t rows, int64_t K, uint16_t* h, float* s, void* stream);
/// y [rows][ld_y] = x [rows][K] . w [n][K]^T, both from the functions above.
void product(const uint16_t* w, const float* sw, int64_t n, int64_t K, const uint16_t* x, const float* sx, int rows, float* y,
             int64_t ld_y, void* stream);

}  // namespace basalt::prefill::dense16
