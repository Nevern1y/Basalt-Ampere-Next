// src/models/museglimmer/kernels/stq_prompt_internal.cuh - internal declarations shared between stq_prompt.cu
// (FP16->FP32 / FP16->FP16 prompt GEMMs and mode dispatch) and stq_prompt_mxfp8.cu (Blackwell mxf8f6f4 MXFP8 prompt).
#pragma once

#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_pair_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

/// Configures dynamic shared memory attributes for MXFP8 prompt kernels on the current device (before graph capture).
void stq_prompt_mxfp8_prepare_device();

/// Single-matrix MXFP8 prompt GEMM: y[M][ld_y] = (W * x)^T with fused output Hadamard-128 * svh epilogue.
void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st);

/// Fused gate + up + SwiGLU using MXFP8 (mxf8f6f4) in L2-friendly kStripRows strips.
void stq_prompt_mxfp8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                             uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st);

/// Fused dense STQ prompt MLP using MXFP8 (mxf8f6f4). When `norm_w` is non-null, fuses FP32 RMS norm directly into
/// gate+up input Hadamard + MXFP8 quantization without materializing [M][E] normed FP32 activations.
void stq_prompt_mxfp8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st);

/// INT8 prefill uses the same reduction order as the FP16 path.
constexpr int kNormThreads = 1024;
constexpr int kNormHeld = 8;

__device__ __forceinline__ float block_sum_1024(float v) {
    __shared__ float part[kNormThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kNormThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

void stq_prompt_q8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                        const StqPromptScratch& sc, cudaStream_t st);
void stq_prompt_q8_prepare_down(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                                const void* x, bool x_bf16, const float* norm_w, float eps, int M,
                                const StqPromptScratch& sc, cudaStream_t st);
void stq_prompt_q8_down(const StqDenseMat& down, float* y, int64_t ld_y, int M,
                        const StqPromptScratch& sc, cudaStream_t st);

}  // namespace basalt::models::museglimmer::stq_detail
