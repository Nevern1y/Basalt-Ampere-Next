// include/basalt/kernels/fitq_kernels.hpp - FITQ 1.0 native GPU kernels (Ampere sm_86 / Ada sm_89).
//
// Implements:
//   * Grouped MoE decode (fitq_expert_grouped) using A8 integer __dp4a inner loops, lookup-free SWAR trellis
//     decoding for all 7 code types (t2..t6) + plain8, and variable Hadamard rotations (rot_in 1..4096, rot_out 1..128).
//   * Batched original-basis FP16 dequantizers (fitq_dequant_gu_f16_multi, fitq_dequant_down_f16_multi) for prefill.
//   * Standalone single-matrix A8 GEMV / dequant helpers for unit and parity testing.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Whether (gu_type, d_type) are valid FITQ routed-expert types for (n_embd, n_ff).
bool fitq_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

/// Build NativeExpertLayout for a FITQ routed-expert layer.
NativeExpertLayout fitq_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);

/// Scratch bytes required by `fitq_expert_grouped` for `cap_entries` active (token, expert) pairs.
size_t fitq_expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff);

/// Grouped MoE routed-expert forward pass matching `native_expert_grouped`'s contract.
/// `x` holds raw FP32 token rows [*, n_embd]; each expert blob begins with `cpu::FitqExpertHeader`.
void fitq_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups);

/// Dequantize up to `n` FITQ expert blobs' gate_up matrices into original-basis FP16 (interleaved rows:
/// row 2r = gate row r, row 2r+1 = up row r, each `n_embd` values) for cuBLAS prefill GEMM.
void fitq_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream);

/// Dequantize up to `n` FITQ expert blobs' down matrices into original-basis FP16 ([n_embd, n_ff]).
void fitq_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream);

/// Single-matrix GPU A8 matvec (for parity tests and dense FITQ layers):
/// computes y[t] = R_out^-1(W_rot * quant_a8(R_in(x[t]))) for `nt` tokens.
void fitq_matvec_a8_gpu(int code_idx, const void* d_streams, const uint16_t* d_srow, float unit,
                        int N, int K, int rot_in, int rot_out,
                        const uint32_t* d_sign_in, const uint32_t* d_sign_out,
                        const float* d_x, int nt, float* d_y, void* stream);

/// Activation buffer bytes required by `fitq_prefill_group` for `rows` rows of `width` values (int8 + inv_s + sum_a).
size_t fitq_prefill_act_bytes(int64_t rows, int64_t width) noexcept;

/// Native INT8 Tensor Core (`sm_86` `mma.sync.m16n8k32`) prefill forward pass for up to 16 FITQ routed experts
/// sharing an contiguous row range [0, nr) in `bounds_dev`:
///   - `blobs[0..n_experts-1]` are host-passed device pointers to FITQ expert blobs;
///   - `bounds_dev[0..n_experts]` defines expert `q`'s relative rows [bounds_dev[q]-b0, bounds_dev[q+1]-b0);
///   - `tok_dev[0..nr-1]` maps each relative row to a token row in `x_dev` (`x_is_f16`: FP16 else FP32);
///   - `xq_buf` (>= fitq_prefill_act_bytes(nr, n_embd)), `gu_buf` (>= nr * 2 * n_ff floats),
///     `hq_buf` (>= fitq_prefill_act_bytes(nr, n_ff)), `dm_out` (>= nr * n_embd floats).
void fitq_prefill_group(const NativeExpertLayout& L, const uint8_t* const* blobs, int n_experts,
                        const int32_t* bounds_dev, const int32_t* tok_dev, int64_t nr, int64_t max_rows,
                        const void* x_dev, bool x_is_f16, void* xq_buf, float* gu_buf, void* hq_buf,
                        float* dm_out, void* stream);

}  // namespace basalt::kernels
