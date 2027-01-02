// src/kernels/cuda/stq_prompt_q8.cu - Ampere/Ada: dense STQ-Trellis (PAIR1) prompt
// projections through block-32 int8 tensor cores (mma m16n8k32 s8, prefill::q8).
//
// The FP16 prompt kernel decodes the trellis in registers for every 128-token M tile; a prompt chunk of 2048 tokens
// decodes every weight 16 times and mixes trellis ALU instructions into the MMA loop. Here each weight strip is
// decoded once into Q8_0-style int8 codes + fp16 block-32 scales, the activations are quantised per 32-block after
// the same Hadamard-128 and suh scaling, and the products run through prefill::q8::gemm. Opt-in: BASALT_STQ_PROMPT_Q8=1.
#include "basalt/kernels/stq_dense.hpp"

#include "basalt/prefill/q8_gemm.hpp"
#include "stq_prompt_internal.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace stq_detail {
namespace {

namespace q8 = basalt::prefill::q8;

void check_cuda_q8(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer q8 prompt: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max_q8(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// ---- Weight dequant: one row-tile (16 rows) x up to eight K blocks of 32 values per CTA. -------------------
// Trellis: pair-major [rows/32][K/16][2][n] u16. A 16x16 tile's 256 fp16 values are in tile order row*16+column,
// where row is the K offset inside the tile and column the output row offset (tools/convert/stq.py weight()).
struct Q8DqArgs {
    const uint16_t* trellis;
    int8_t* codes;       // [strip_rows][K] row-major (q8::gemm w)
    uint16_t* scales;    // fp16 bits [K/32][scale_ld]
    uint32_t mult, mask0, mask1r, cw_mask;   // PAIR1 row constants (mask1 rotated for the 3-bit funnel shift)
    int n;               // rate_n
    int kt_n;            // K / 16
    int K;
    int row0;            // first matrix row of the strip (multiple of 16)
    int scale_ld;
};

// Each warp handles one output row (16 warps = the 16 rows of a tile pair); lane = K index inside a 32-value block.
// The trellis pair for every (row, k) is computed once per lane, no shared staging or barriers.
__global__ void __launch_bounds__(512) stq_q8_dequant_kernel(Q8DqArgs a) {
    const int row_tile = (int) blockIdx.x;
    const int ot = (a.row0 >> 4) + row_tile;
    const int pair = ot >> 1, grp = ot & 1;
    const int nw = a.n >> 1;
    const int nb = a.K >> 5;
    const int b = (int) threadIdx.x >> 5;
    const int col = (int) threadIdx.x & 31;
    const int tile = col >> 4;
    const int a0 = (col & 15) & ~1;
    const bool second = (col & 1) != 0;
    const int t4 = 2 * (b >> 3) + (a0 >> 3);
    const int c0 = b & 7;
    const int t = 4 * c0 + ((a0 & 7) >> 1);
    const int j = 4 * t + t4;
    const int e = ((2 * j + 2) * a.n) >> 4;
    const int hi = (e - 1) >> 5;
    int lo = hi - 1;
    if (lo < 0) lo += nw;
    const int sh = ((hi + 1) << 5) - e;
    const int row_local = row_tile * 16 + b;
    const size_t out_base = (size_t) row_local * (size_t) a.K + (size_t) col;
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(a.trellis) +
                           (((size_t) pair * (size_t) a.kt_n + (size_t) tile) * 2 + grp) * (size_t) nw;
    const size_t wstep = (size_t) 4 * (size_t) nw;
    const int kb0 = (int) blockIdx.y * 8;
    wptr += (size_t) kb0 * wstep;
    for (int kb = kb0; kb < nb && kb < kb0 + 8; ++kb, wptr += wstep) {
        const uint64_t v = ((uint64_t) wptr[lo] << 32) | (uint64_t) wptr[hi];
        const uint32_t cw = (uint32_t) ((v >> sh) & a.cw_mask);
        const uint32_t bits = pair_bits_rot3(cw, a.mult, a.mask0, a.mask1r);
        const __half2 hh = *reinterpret_cast<const __half2*>(&bits);
        const float2 f = __half22float2(hh);
        const float val = second ? f.y : f.x;
        const float amax = warp_max_q8(fabsf(val));
        const __half dh = __float2half_rn(amax * (1.0f / 127.0f));
        const float id = amax > 0.f ? __fdividef(127.0f, amax) : 0.f;
        int q = __float2int_rn(val * id);
        q = max(-127, min(127, q));
        a.codes[out_base + (size_t) kb * 32] = (int8_t) q;
        if (col == 0)
            a.scales[(size_t) kb * (size_t) a.scale_ld + (size_t) row_local] = __half_as_ushort(dh);
    }
}

// ---- Activation transforms: Hadamard-128 * suh, then block-32 int8 quantisation into q8::gemm's act layout. -----
__device__ __forceinline__ void q8_store(int8_t* codes, float* scales, int t, int64_t code_idx, int k_in_row,
                                         int sc_ld, float v, int lane) {
    const float amax = warp_max_q8(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float id = amax > 0.f ? (127.0f / amax) : 0.f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    codes[code_idx] = (int8_t) q;
    if ((lane & 31) == 0) scales[(size_t) (k_in_row >> 5) * (size_t) sc_ld + (size_t) t] = d;
}

__global__ void __launch_bounds__(kHad) stq_q8_in_kernel(const void* x, bool x_bf16, const uint16_t* suh,
                                                         int8_t* codes, float* scales, int K, int M, int sc_ld) {
    __shared__ float sm[kHad];
    const int b = (int) blockIdx.x, t = (int) blockIdx.y, i = (int) threadIdx.x;
    const int k = b * kHad + i;
    const size_t idx = (size_t) t * (size_t) K + (size_t) k;
    const float xv = x_bf16 ? __bfloat162float(__ushort_as_bfloat16(((const uint16_t*) x)[idx]))
                            : ((const float*) x)[idx];
    const float sv = __half2float(__ushort_as_half(suh[k]));
    const float v = fwht128(xv * sv, sm, i);
    q8_store(codes, scales, t, (int64_t) idx, k, sc_ld, v, i);
}

// Fused FP32 RMS norm + suh + Hadamard-128 + block-32 int8 quantisation (one 128-value block per thread group).
__global__ void __launch_bounds__(kNormThreads) stq_q8_norm_in_kernel(const float* x, const float* norm_w, float eps,
                                                                        const uint16_t* suh, int8_t* codes,
                                                                        float* scales, int K, int M, int sc_ld) {
    __shared__ float sm[8][kHad];
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = 1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps);
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.f;
        const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
        const float vh = fwht128(xn * sv, sm[grp], i128);
        if (live) q8_store(codes, scales, t, (int64_t) t * K + idx, idx, sc_ld, vh, i128);
        __syncthreads();
    }
}

// Fused gate/up strip SwiGLU + down input Hadamard-128 + block-32 int8 quantisation.
__global__ void __launch_bounds__(kHad) stq_q8_swiglu_strip_kernel(
    const float* ug, const float* uu, const uint16_t* svh_g, const uint16_t* svh_u, int row0, int strip_rows,
    const uint16_t* down_suh, int8_t* codes, float* scales, int F, int sc_ld) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
    q8_store(codes, scales, t, (int64_t) t * F + r, r, sc_ld, dv, threadIdx.x);
}

__global__ void __launch_bounds__(kHad) stq_q8_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y, i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[i]));
}

void q8_dequant_strip(const StqDenseMat& m, int row0, int strip_rows, const StqPromptScratch::Q8& b, cudaStream_t st) {
    Q8DqArgs a{};
    a.trellis = reinterpret_cast<const uint16_t*>(m.trellis);
    a.codes = b.w;
    a.scales = b.ws;
    const PairRow pr = pair_row(m.rate_n);
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1r = pair_mask1_rot3(pr);
    a.cw_mask = pair_cw_mask(m.window);
    a.n = m.rate_n;
    a.kt_n = (int) (m.K / 16);
    a.K = (int) m.K;
    a.row0 = row0;
    a.scale_ld = (int) basalt::prefill::q8::scale_plane_ld(strip_rows);
    stq_q8_dequant_kernel<<<dim3((unsigned) (strip_rows / 16), (unsigned) ((m.K / 32 + 7) / 8)), 512, 0, st>>>(a);
    check_cuda_q8("stq_q8_dequant");
}

void q8_product(const StqDenseMat& m, const void* act, float* y, int64_t ld_y, int M,
                const StqPromptScratch& sc, cudaStream_t st) {
    const auto& b = sc.q8;
    const int strip_max = (int) std::min<int64_t>(m.rows, ((sc.max_e * sc.max_f) / m.K) & ~int64_t(127));
    if (!strip_max || ld_y < m.rows || (ld_y & 1) || (reinterpret_cast<uintptr_t>(y) & 7))
        throw std::invalid_argument("stq_prompt_q8: insufficient scratch or invalid output stride/alignment");
    for (int row0 = 0; row0 < (int) m.rows; row0 += strip_max) {
        const int strip = std::min(strip_max, (int) m.rows - row0);
        q8_dequant_strip(m, row0, strip, b, st);
        q8::gemm(b.w, b.ws, strip, m.K, act, M, y + row0, ld_y, q8::Epilogue::Store, st);
        check_cuda_q8("q8::gemm");
    }
    stq_q8_out_inplace_kernel<<<dim3((unsigned) (m.rows / kHad), (unsigned) M), kHad, 0, st>>>(
        y, m.svh, ld_y);
    check_cuda_q8("stq_q8_out_inplace");
}

}  // namespace

void stq_prompt_q8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                        const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) m.K;
    void* act = K > sc.max_e ? sc.q8.act_down : sc.q8.act0;
    stq_q8_in_kernel<<<dim3((unsigned) (K / kHad), (unsigned) M), kHad, 0, st>>>(
        x, x_bf16, m.suh, static_cast<int8_t*>(act), q8::act_scales(act, M, K), K, M, (int) q8::act_scale_ld(M));
    check_cuda_q8("stq_q8_in");
    q8_product(m, act, y, ld_y, M, sc, st);
}

void stq_prompt_q8_prepare_down(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                                const void* x, bool x_bf16, const float* norm_w, float eps, int M,
                                const StqPromptScratch& sc, cudaStream_t st) {
    const auto& b = sc.q8;
    const int E = (int) gate.K;
    const int F = (int) gate.rows;
    const int sc_ld_f = (int) q8::act_scale_ld(M);
    if (norm_w && E > kNormThreads * kNormHeld)
        throw std::invalid_argument("stq_prompt_q8: RMS width exceeds the fused kernel capacity");
    const auto prepare = [&](const uint16_t* suh, void* act) {
        auto* codes = static_cast<int8_t*>(act);
        auto* scales = q8::act_scales(act, M, E);
        if (norm_w) {
            stq_q8_norm_in_kernel<<<(unsigned) M, kNormThreads, 0, st>>>(
                static_cast<const float*>(x), norm_w, eps, suh, codes, scales, E, M, sc_ld_f);
        } else {
            stq_q8_in_kernel<<<dim3((unsigned) (E / kHad), (unsigned) M), kHad, 0, st>>>(
                x, x_bf16, suh, codes, scales, E, M, sc_ld_f);
        }
        check_cuda_q8("stq_q8_gate_up_in");
    };
    prepare(gate.suh, b.act0);
    prepare(up.suh, b.act1);
    const int strip_max = StqPromptScratch::kQ8StripRows;
    int8_t* down_codes = static_cast<int8_t*>(b.act_down);
    float* down_scales = q8::act_scales(b.act_down, M, (int) down.K);
    for (int f0 = 0; f0 < F; f0 += strip_max) {
        const int strip = std::min(strip_max, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        q8_dequant_strip(gate, f0, strip, b, st);
        q8::gemm(b.w, b.ws, strip, E, b.act0, M, ug, strip, q8::Epilogue::Store, st);
        check_cuda_q8("q8::gemm gate");
        q8_dequant_strip(up, f0, strip, b, st);
        q8::gemm(b.w, b.ws, strip, E, b.act1, M, uu, strip, q8::Epilogue::Store, st);
        check_cuda_q8("q8::gemm up");
        stq_q8_swiglu_strip_kernel<<<dim3((unsigned) (strip / kHad), (unsigned) M), kHad, 0, st>>>(
            ug, uu, gate.svh, up.svh, f0, strip, down.suh, down_codes, down_scales, F, sc_ld_f);
        check_cuda_q8("stq_q8_swiglu_strip");
    }
}

void stq_prompt_q8_down(const StqDenseMat& down, float* y, int64_t ld_y, int M,
                        const StqPromptScratch& sc, cudaStream_t st) {
    q8_product(down, sc.q8.act_down, y, ld_y, M, sc, st);
}

}  // namespace stq_detail

bool stq_prompt_q8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_STQ_PROMPT_Q8");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

}  // namespace basalt::kernels
