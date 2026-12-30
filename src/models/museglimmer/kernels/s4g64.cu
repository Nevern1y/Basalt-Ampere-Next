// src/models/museglimmer/kernels/s4g64.cu - S4G64_TEST (type 152) convolution projection kernel for ATX DFlash-2.
//
// Format (16 rows x 64 K unit = 544 B):
//   [0..31]   uint16_t d[16]     : IEEE FP16 scale per row r = 0..15
//   [32..287] uint8_t q0[16][16] : plane 0 (k = 0..31): byte [r][c] low nib = k=c, high nib = k=c+16
//   [288..543]uint8_t q1[16][16] : plane 1 (k = 32..63): byte [r][c] low nib = k=c+32, high nib = k=c+48
// Each 4-bit nibble is two's complement signed INT4 in [-8, 7].
// Orthogonal transform per K64 group: R = (1/8) * H64 * diag(D), D = 0xb81d1d478421de84ULL (seed 0).
#include "basalt/models/museglimmer/atx.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <climits>
#include <stdexcept>

namespace basalt::models::museglimmer::atx {
namespace {

constexpr uint64_t kDefaultD64 = 0xb81d1d478421de84ULL;
constexpr int kSpan = 64;
constexpr int kUnitBytes = 544;

template <bool Bf16>
__global__ void s4g64_rotate_kernel(const void* __restrict__ input, float* __restrict__ out, int k, int tokens) {
    const int nu = k >> 6;
    const int warp_id = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int total_warps = tokens * nu;
    if (warp_id >= total_warps) return;
    const int t = warp_id / nu;
    const int u = warp_id - t * nu;
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t) t * k + (size_t) u * kSpan;

    float v0, v1;
    if constexpr (Bf16) {
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(input) + base;
        v0 = __bfloat162float(src[lane]);
        v1 = __bfloat162float(src[lane + 32]);
    } else {
        const auto* src = reinterpret_cast<const float*>(input) + base;
        v0 = src[lane];
        v1 = src[lane + 32];
    }
    if ((kDefaultD64 >> lane) & 1ULL) v0 = -v0;
    if ((kDefaultD64 >> (lane + 32)) & 1ULL) v1 = -v1;

#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, h);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, h);
        const bool hi = (lane & h) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }

    float* dst = out + base;
    dst[lane] = (v0 + v1) * 0.125f;
    dst[lane + 32] = (v0 - v1) * 0.125f;
}

__device__ __forceinline__ float s4_to_f(uint32_t nib) {
    return (float) ((int) ((nib & 0xFu) ^ 8u) - 8);
}

__global__ void __launch_bounds__(256)
s4g64_gemm_kernel(const uint8_t* __restrict__ weights, const float* __restrict__ x_rot, int k, int outputs, int tokens,
                  float* __restrict__ dst, int stride) {
    __shared__ float sx[16][64];
    __shared__ float sd[16];

    const int slab = (int) blockIdx.x;
    const int t0 = (int) blockIdx.y * 16;
    const int nt = min(16, tokens - t0);
    if (slab * 16 >= outputs || nt <= 0) return;

    const int nu = k >> 6;
    const int tid = (int) threadIdx.x;
    const int row = tid >> 4;
    const int col = tid & 15;
    const uint8_t* slab_ptr = weights + (size_t) slab * (size_t) nu * kUnitBytes;

    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    for (int u = 0; u < nu; ++u) {
        const uint8_t* unit = slab_ptr + (size_t) u * kUnitBytes;
        const int total_x = nt * 64;
        for (int idx = tid; idx < total_x; idx += 256) {
            const int lt = idx >> 6;
            const int lk = idx & 63;
            sx[lt][lk] = x_rot[(size_t) (t0 + lt) * k + (size_t) u * 64 + lk];
        }
        if (tid < 16) {
            const uint16_t dh = reinterpret_cast<const uint16_t*>(unit)[tid];
            sd[tid] = __half2float(__ushort_as_half(dh));
        }
        __syncthreads();

        const uint8_t b0 = unit[32 + row * 16 + col];
        const uint8_t b1 = unit[288 + row * 16 + col];
        const float d = sd[row];
        const float w0 = d * s4_to_f(b0);
        const float w1 = d * s4_to_f(b0 >> 4);
        const float w2 = d * s4_to_f(b1);
        const float w3 = d * s4_to_f(b1 >> 4);

        if (nt == 16) {
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                acc[t] = fmaf(w0, sx[t][col], acc[t]);
                acc[t] = fmaf(w1, sx[t][col + 16], acc[t]);
                acc[t] = fmaf(w2, sx[t][col + 32], acc[t]);
                acc[t] = fmaf(w3, sx[t][col + 48], acc[t]);
            }
        } else {
            for (int t = 0; t < nt; ++t) {
                acc[t] = fmaf(w0, sx[t][col], acc[t]);
                acc[t] = fmaf(w1, sx[t][col + 16], acc[t]);
                acc[t] = fmaf(w2, sx[t][col + 32], acc[t]);
                acc[t] = fmaf(w3, sx[t][col + 48], acc[t]);
            }
        }
        __syncthreads();
    }

    const int out_row = slab * 16 + row;
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (col == 0) dst[(size_t) (t0 + t) * stride + out_row] = v;
    }
}

}  // namespace

void s4g64_product(const void* weights, const void* input, bool bf16, int k, int outputs, int tokens,
                   float* dst, int stride, void* scratch, void* stream) {
    if (!s4g64_bytes(outputs, k) || tokens <= 0 || stride < outputs || tokens > INT_MAX / k || tokens > INT_MAX / stride)
        throw std::invalid_argument("museglimmer: invalid S4G64 projection geometry");
    auto st = static_cast<cudaStream_t>(stream);
    auto* x_rot = static_cast<float*>(scratch);
    const int total_warps = tokens * (k >> 6);
    const int rot_blocks = (total_warps + 3) / 4;
    if (bf16) s4g64_rotate_kernel<true><<<rot_blocks, 128, 0, st>>>(input, x_rot, k, tokens);
    else s4g64_rotate_kernel<false><<<rot_blocks, 128, 0, st>>>(input, x_rot, k, tokens);

    const dim3 grid((unsigned) (outputs / 16), (unsigned) ((tokens + 15) / 16));
    s4g64_gemm_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(weights), x_rot, k, outputs, tokens, dst, stride);
}

}  // namespace basalt::models::museglimmer::atx
