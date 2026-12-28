// src/models/museglimmer/kernels/stq_prompt_q8.cu - Ampere-path prototype: dense STQ-Trellis (PAIR1) prompt
// projections through block-32 int8 tensor cores (mma m16n8k32 s8, prefill::q8).
//
// The FP16 prompt kernel decodes the trellis in registers for every 128-token M tile; a prompt chunk of 2048 tokens
// decodes every weight 16 times and mixes trellis ALU instructions into the MMA loop. Here each weight strip is
// decoded once into Q8_0-style int8 codes + fp16 block-32 scales, the activations are quantised per 32-block after
// the same Hadamard-128 and suh scaling, and the products run through prefill::q8::gemm. Opt-in: BASALT_STQ_PROMPT_Q8=1.
#include "basalt/models/museglimmer/stq_dense.hpp"

#include "basalt/prefill/q8_gemm.hpp"
#include "stq_pair_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace stq_detail {
namespace {

constexpr int kNormThreadsQ8 = 1024;
constexpr int kNormHeldQ8 = 8;

void check_cuda_q8(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer q8 prompt: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float block_sum_1024_q8(float v) {
    __shared__ float part[kNormThreadsQ8 / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kNormThreadsQ8 / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float warp_max_q8(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// ---- Weight dequant: one row-tile (16 rows) x one K block of 32 values per CTA. -------------------------------
// Trellis: pair-major [rows/32][K/16][2][n] u16. A 16x16 tile's 256 fp16 values are in tile order row*16+column,
// where row is the K offset inside the tile and column the output row offset (tools/convert/stq.py weight()).
struct Q8DqArgs {
    const uint16_t* trellis;
    int8_t* codes;       // [strip_rows][K] row-major (q8::gemm w)
    uint16_t* scales;    // fp16 bits [K/32][scale_ld]
    uint32_t mult, mask0, mask1r;   // PAIR1 row constants (mask1 rotated for the 3-bit funnel shift)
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
        const uint32_t cw = (uint32_t) ((v >> sh) & 0xFFFFull);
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
__global__ void __launch_bounds__(kNormThreadsQ8) stq_q8_norm_in_kernel(const float* x, const float* norm_w, float eps,
                                                                        const uint16_t* suh, int8_t* codes,
                                                                        float* scales, int K, int M, int sc_ld) {
    __shared__ float sm[8][kHad];
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[kNormHeldQ8];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeldQ8; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = 1.0f / sqrtf(block_sum_1024_q8(ss) / (float) K + eps);
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.f;
        const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
        const float vh = fwht128(xn * sv, sm[grp], i128);
        if (live) {
            const float amax = warp_max_q8(fabsf(vh));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.f ? (127.0f / amax) : 0.f;
            int q = __float2int_rn(vh * id);
            q = max(-127, min(127, q));
            const size_t k = (size_t) t * (size_t) K + (size_t) idx;
            codes[k] = (int8_t) q;
            if ((i128 & 31) == 0)
                scales[(size_t) (blk * 4 + (i128 >> 5)) * (size_t) sc_ld + (size_t) t] = d;
        }
        __syncthreads();
    }
}

// Fused gate/up strip SwiGLU + down input Hadamard-128 + block-32 int8 quantisation.
__global__ void __launch_bounds__(kHad) stq_q8_swiglu_strip_kernel(
    const float* ug, const float* uu, const uint16_t* svh_g, const uint16_t* svh_u, int row0, int strip_rows,
    int total_rows, int M, const uint16_t* down_suh, int8_t* codes, float* scales, int F, int sc_ld) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
    const float amax = warp_max_q8(fabsf(dv));
    const float d = amax * (1.0f / 127.0f);
    const float id = amax > 0.f ? (127.0f / amax) : 0.f;
    int q = __float2int_rn(dv * id);
    q = max(-127, min(127, q));
    codes[(size_t) t * (size_t) F + (size_t) r] = (int8_t) q;
    if ((threadIdx.x & 31) == 0)
        scales[(size_t) (r >> 5) * (size_t) sc_ld + (size_t) t] = d;
    (void) total_rows;
    (void) M;
}

__global__ void __launch_bounds__(kHad) stq_q8_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y) {
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y, i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[i]));
}

struct Q8Bufs {
    void* act0 = nullptr;
    void* act1 = nullptr;
    void* act_down = nullptr;
    int8_t* w = nullptr;
    uint16_t* ws = nullptr;
};

size_t align_up_256(size_t v) { return (v + 255) & ~size_t(255); }

Q8Bufs q8_carve(void* base, int rows, int64_t max_e, int64_t max_f) {
    namespace q8ns = basalt::prefill::q8;
    uint8_t* p = static_cast<uint8_t*>(base);
    size_t at = 0;
    const auto take = [&](size_t n) -> void* {
        at = align_up_256(at);
        void* r = p ? p + at : nullptr;
        at += n;
        return r;
    };
    Q8Bufs b;
    b.act0 = take(q8ns::act_bytes(rows, max_e));
    b.act1 = take(q8ns::act_bytes(rows, max_e));
    b.act_down = take(q8ns::act_bytes(rows, max_f));
    b.w = static_cast<int8_t*>(take((size_t) max_e * (size_t) max_f));
    b.ws = static_cast<uint16_t*>(
        take(std::max(q8ns::scale_plane_bytes(max_f, max_e), q8ns::scale_plane_bytes(max_e, max_f))));
    return b;
}

void q8_dequant_strip(const StqDenseMat& m, int row0, int strip_rows, const Q8Bufs& b, cudaStream_t st) {
    Q8DqArgs a{};
    a.trellis = reinterpret_cast<const uint16_t*>(m.trellis);
    a.codes = b.w;
    a.scales = b.ws;
    const PairRow pr = pair_row(m.rate_n);
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1r = pair_mask1_rot3(pr);
    a.n = m.rate_n;
    a.kt_n = (int) (m.K / 16);
    a.K = (int) m.K;
    a.row0 = row0;
    a.scale_ld = (int) basalt::prefill::q8::scale_plane_ld(strip_rows);
    stq_q8_dequant_kernel<<<dim3((unsigned) (strip_rows / 16), (unsigned) ((m.K / 32 + 7) / 8)), 512, 0, st>>>(a);
    check_cuda_q8("stq_q8_dequant");
}

void q8_out_inplace(const StqDenseMat& m, float* y, int64_t ld_y, int M, cudaStream_t st) {
    stq_q8_out_inplace_kernel<<<dim3((unsigned) (m.rows / kHad), (unsigned) M), kHad, 0, st>>>(
        y, m.svh, ld_y);
    check_cuda_q8("stq_q8_out_inplace");
}

}  // namespace

void stq_prompt_q8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                        const StqPromptScratch& sc, cudaStream_t st) {
    const Q8Bufs b = q8_carve(sc.q8_scratch, sc.max_rows, sc.max_e, sc.max_f);
    if (!b.act0) throw std::runtime_error("stq_prompt_q8_gemm: no q8 scratch");
    const int K = (int) m.K;
    const int sc_ld = (int) basalt::prefill::q8::act_scale_ld(M);
    float* act_scales = basalt::prefill::q8::act_scales(b.act0, M, K);
    stq_q8_in_kernel<<<dim3((unsigned) (K / kHad), (unsigned) M), kHad, 0, st>>>(
        x, x_bf16, m.suh, static_cast<int8_t*>(b.act0), act_scales, K, M, sc_ld);
    check_cuda_q8("stq_q8_in");
    const int strip_max = (int) std::min<int64_t>(
        m.rows, ((sc.max_e * sc.max_f) / m.K) & ~int64_t(127));
    if (strip_max <= 0) throw std::runtime_error("stq_prompt_q8_gemm: weight buffer smaller than 128 rows");
    for (int row0 = 0; row0 < (int) m.rows; row0 += strip_max) {
        const int strip = std::min(strip_max, (int) m.rows - row0);
        q8_dequant_strip(m, row0, strip, b, st);
        basalt::prefill::q8::gemm(b.w, b.ws, strip, K, b.act0, M, y + row0, ld_y,
                                  basalt::prefill::q8::Epilogue::Store, st);
        check_cuda_q8("q8::gemm");
    }
    q8_out_inplace(m, y, ld_y, M, st);
}

void stq_prompt_q8_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                            const float* x, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                            const StqPromptScratch& sc, cudaStream_t st) {
    namespace q8 = basalt::prefill::q8;
    const Q8Bufs b = q8_carve(sc.q8_scratch, sc.max_rows, sc.max_e, sc.max_f);
    if (!b.act0) throw std::runtime_error("stq_prompt_q8_norm_mlp: no q8 scratch");
    const int E = (int) gate.K;
    const int F = (int) gate.rows;
    const int sc_ld_e = (int) q8::act_scale_ld(M);
    // gate and up activations (normalised once, two suh vectors)
    stq_q8_norm_in_kernel<<<dim3((unsigned) M), kNormThreadsQ8, 0, st>>>(
        x, norm_w, eps, gate.suh, static_cast<int8_t*>(b.act0), q8::act_scales(b.act0, M, E), E, M, sc_ld_e);
    check_cuda_q8("stq_q8_norm_in gate");
    stq_q8_norm_in_kernel<<<dim3((unsigned) M), kNormThreadsQ8, 0, st>>>(
        x, norm_w, eps, up.suh, static_cast<int8_t*>(b.act1), q8::act_scales(b.act1, M, E), E, M, sc_ld_e);
    check_cuda_q8("stq_q8_norm_in up");
    const int strip_max = StqPromptScratch::kQ8StripRows;
    const int sc_ld_f = (int) q8::act_scale_ld(M);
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
            ug, uu, gate.svh, up.svh, f0, strip, F, M, down.suh, down_codes, down_scales, F, sc_ld_f);
        check_cuda_q8("stq_q8_swiglu_strip");
    }
    const int down_rows = (int) down.rows;
    const int down_strip = (int) std::min<int64_t>(
        down_rows, ((sc.max_e * sc.max_f) / down.K) & ~int64_t(127));
    for (int row0 = 0; row0 < down_rows; row0 += down_strip) {
        const int strip = std::min(down_strip, down_rows - row0);
        q8_dequant_strip(down, row0, strip, b, st);
        q8::gemm(b.w, b.ws, strip, (int) down.K, b.act_down, M, y + row0, ld_y, q8::Epilogue::Store, st);
        check_cuda_q8("q8::gemm down");
    }
    q8_out_inplace(down, y, ld_y, M, st);
}

}  // namespace stq_detail

bool stq_prompt_q8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_STQ_PROMPT_Q8");
        return e && *e && e[0] != '0';
    }();
    return on;
}

size_t stq_prompt_q8_scratch_bytes(int rows, int64_t max_e, int64_t max_f) {
    namespace q8ns = basalt::prefill::q8;
    size_t at = 0;
    const auto add = [&](size_t n) { at = (at + 255) & ~size_t(255); at += n; };
    add(q8ns::act_bytes(rows, max_e));
    add(q8ns::act_bytes(rows, max_e));
    add(q8ns::act_bytes(rows, max_f));
    add((size_t) max_e * (size_t) max_f);
    add(std::max(q8ns::scale_plane_bytes(max_f, max_e), q8ns::scale_plane_bytes(max_e, max_f)));
    return at;
}

}  // namespace basalt::models::museglimmer
