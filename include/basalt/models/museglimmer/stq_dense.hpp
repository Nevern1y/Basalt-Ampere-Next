// include/basalt/models/museglimmer/stq_dense.hpp - dense STQ-Trellis (PAIR1) CUDA kernels for Muse Glimmer:
// decode (T = 1..64, per-128-block scaled FP16 activations, bit-identical across T and position, CUDA-graph-capturable)
// and prompt (M = 1..kChunk, row-invariant tensor-core GEMMs with zero persistent weight dequant buffer).
#pragma once

#include "basalt/prefill/q8_gemm.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

/// A dense STQ-Trellis (PAIR1) matrix in device memory: pair-major trellis [rows/32][K/16][2][rate_n] u16,
/// followed by suh[K] fp16 and svh[rows] fp16. Both rows and K are multiples of 128; rate_n is even in 24..64.
struct StqDenseMat {
    const uint8_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
};

/// Carved device scratch for dense STQ decode calls of up to R rows.
struct StqDecodeScratch {
    uint16_t* act_hi = nullptr;   ///< tile-major [2][K/16][R][16] fp16 (mma B-fragment order per 16-input tile)
    float* act_inv = nullptr;     ///< coalesced [2][K/128][R] fp32 per-128-block inverse scales
    float* inner_u = nullptr;     ///< [2][R][max(F, QG)] fp32 pre-Hadamard inner product
    int max_rows = 0;
    int64_t max_k = 0;
    int64_t max_out = 0;
};

/// Only an explicit BASALT_STQ_PROMPT_Q8=1 enables approximate PAIR1 prompt products.
bool stq_prompt_q8_enabled();

/// Carved device scratch for dense STQ prompt calls of up to C rows (kChunk).
struct StqPromptScratch {
    static constexpr int kStripRows = 2048;   ///< FFN gate/up strip width (multiple of 128, L2-friendly)
    static constexpr int kQ8StripRows = 4096;
    uint16_t* hi_in = nullptr;     ///< [2][C][max(E, qd)] fp16 (also base of MXFP8 aliased pool)
    float* inv_in = nullptr;       ///< [2][C][max(E, qd) / 128] fp32
    uint16_t* hi_down = nullptr;   ///< [C][F] fp16 (SwiGLU transformed down activations)
    float* inv_down = nullptr;     ///< [C][F / 128] fp32
    float* u_gu = nullptr;         ///< two fp32 gate/up outputs per strip
    struct Q8 {
        void* act0 = nullptr;
        void* act1 = nullptr;
        void* act_down = nullptr;
        int8_t* w = nullptr;
        uint16_t* ws = nullptr;
    } q8;
    int max_rows = 0;
    int64_t max_e = 0;
    int64_t max_f = 0;
    size_t attn_pool_bytes = 0;    ///< contiguous bytes available at hi_in during single-matrix attention calls
    size_t mlp_pool_bytes = 0;     ///< contiguous bytes available at hi_in during MLP (gate+up+down) calls

    // Shared by the attention-alias and standalone layouts, for both the size pass and the live carve.
    template<class Carve>
    void carve_products(Carve& c) {
        const bool use_q8 = stq_prompt_q8_enabled();
        u_gu = c.template take<float>(2u * (size_t) max_rows * (use_q8 ? kQ8StripRows : kStripRows));
        if (!use_q8) return;
        q8.act0 = c.template take<uint8_t>(prefill::q8::act_bytes(max_rows, max_e));
        q8.act1 = c.template take<uint8_t>(prefill::q8::act_bytes(max_rows, max_e));
        q8.act_down = c.template take<uint8_t>(prefill::q8::act_bytes(max_rows, max_f));
        q8.w = c.template take<int8_t>((size_t) max_e * (size_t) max_f);
        // K and output rows are multiples of 128, so neither orientation needs scale-plane padding.
        q8.ws = c.template take<uint16_t>(prefill::q8::scale_plane_bytes(max_f, max_e) / sizeof(uint16_t));
    }
};

/// Prompt precision mode for dense STQ-Trellis projections (decode T = 1..64 is always FP16).
enum class StqPromptMode {
    Hybrid = 0,     ///< Attention in FP16 (f16 block accum + f32 outer), MLP in MXFP8 (mxf8f6f4, f32 accum)
    Fp16 = 1,       ///< Exact FP16->FP32 path for both Attention and MLP (reference baseline)
    Mxfp8All = 2,   ///< MXFP8 (mxf8f6f4, f32 accum) for both Attention and MLP
};

/// Base prompt mode. Ampere/Ada default to Fp16; Q8 overrides only explicitly opted-in STQ products.
StqPromptMode stq_prompt_mode();
/// Overrides the active prompt mode (for parity tests).
void stq_set_prompt_mode(StqPromptMode mode);

/// Bytes of StqDecodeScratch for up to `rows` rows and projection limits (`max_k` = max(2*max(E, qd), F),
/// `max_out` = max(F, QG)).
size_t stq_decode_scratch_bytes(int rows, int64_t max_k, int64_t max_out);
/// Carves `s` out of a 256-byte-aligned device buffer `base` of at least stq_decode_scratch_bytes().
void stq_decode_scratch_init(StqDecodeScratch& s, void* base, int rows, int64_t max_k, int64_t max_out);

/// Bytes of StqPromptScratch for up to `rows` rows, `max_e` = max(E, qd), and `max_f` = F.
size_t stq_prompt_scratch_bytes(int rows, int64_t max_e, int64_t max_f);
/// Carves `s` out of a 256-byte-aligned device buffer `base` of at least stq_prompt_scratch_bytes().
void stq_prompt_scratch_init(StqPromptScratch& s, void* base, int rows, int64_t max_e, int64_t max_f);

/// Configures kernel attributes on the current CUDA device ahead of any CUDA graph capture. Safe to call repeatedly.
void stq_dense_prepare_device();

// ---- Decode kernels (T = 1..64, per-128-block scaled FP16 activations, bit-identical across T and position) ----------

/// y[t * ld_y + r] = (W * x[t])_r for T in 1..64. `x` is [T][m.K] in BF16 (`x_bf16` true) or FP32 (`x_bf16` false).
void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream);

/// Fused gate + up + SwiGLU for T in 1..64: h = silu(gate * x) * (up * x). Writes BF16 [T][rows] into `act_h` (when
/// non-null) and/or FP32 [T][rows] into `y_f32` (when non-null).
void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream);

/// Launch the two input products into sc.inner_u. No dependency on the down projection yet.
void stq_dense_gate_up(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, int T,
                       const StqDecodeScratch& sc, void* stream);
/// Consume the products and the three scale vectors, leaving down's input in sc.act_hi/sc.act_inv.
/// Gate and up can be recycled after this launch, before stq_dense_gemm_prepped(down, ...).
void stq_dense_prepare_down(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, int T,
                            const StqDecodeScratch& sc, void* stream);

/// Fused dense STQ MLP for T in 1..64: y = down * (silu(gate * x) * (up * x)), fusing SwiGLU output Hadamard directly
/// with down's input Hadamard + hi/lo split in FP32 without a BF16 round-trip.
void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream);

/// Same as stq_dense_gemm, skipping input Hadamard+scale when sc.act_hi/sc.act_inv were populated by a fused producer.
void stq_dense_gemm_prepped(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc,
                            void* stream);

// ---- Prompt kernels (M = 1..kChunk, fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM) -------------

/// Row-wise RMS norm in FP32 (same 1024-thread reduction order as ffn_end): out[r][i] = rms(x[r]) * w[i].
void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream);

/// y[t * ld_y + r] = (W * x[t])_r for M in 1..kChunk. Row-invariant across M, chunk splits, and GPU splits.
/// `x` is [M][m.K] in FP32 (`x_bf16` false) or BF16 (`x_bf16` true).
void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream);

/// Fused gate + up + SwiGLU for M in 1..kChunk, writing FP32 [M][rows] into `y_f32` and/or BF16 [M][rows] into `act_h`.
void stq_prompt_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                       uint16_t* act_h, int M, const StqPromptScratch& sc, void* stream);

/// Fused dense STQ prompt MLP for M in 1..kChunk: strips gate+up in L2-friendly chunks of kStripRows, fuses SwiGLU
/// with down's input Hadamard + scaling, then runs down into y[M][ld_y].
void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream);

/// FP16 or opt-in Q8. Once the last strip has consumed both output scales, gate and up can
/// be recycled. The down product then needs only its matrix and the prepared activations.
void stq_prompt_prepare_down(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                             const float* norm_w, float eps, int M, const StqPromptScratch& sc, void* stream);
void stq_prompt_down(const StqDenseMat& down, float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream);

/// Fused RMS norm + dense STQ prompt MLP for M in 1..kChunk: avoids materializing the [M][E] normed FP32 buffer
/// between add_norm and gate/up input Hadamard/quantization.
void stq_prompt_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                         const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                         void* stream);

}  // namespace basalt::models::museglimmer
