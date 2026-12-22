// src/kernels/cuda/fitq_kernels.cu - FITQ 1.0 CUDA kernels optimized for Ampere (sm_86) and Ada (sm_89).
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fitq %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __constant__ uint32_t c_syav_k[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
__device__ __constant__ uint32_t c_fitq_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ __constant__ uint32_t c_fitq_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// Exact unsigned centre256 per code (FORMAT.md §9.2): plain8 is centred at 128 -> 32768
__device__ __constant__ int32_t c_fitq_c256[8] = {32347, 32347, 32347, 5376, 7296, 29312, 28800, 32768};
__device__ __constant__ int c_fitq_W[8] = {16, 20, 24, 28, 32, 40, 48, 64};

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u32x2(const uint32_t* p) {
    uint2 v;
    asm("ld.global.cs.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t u_w, uint32_t s_a, int32_t acc) {
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u_w), "r"(s_a), "r"(acc));
    return out;
}

__device__ __forceinline__ uint32_t pack_s8x4(int q0, int q1, int q2, int q3) {
    return ((uint32_t) (uint8_t) (int8_t) q0) |
           (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
           (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
           (((uint32_t) (uint8_t) (int8_t) q3) << 24);
}

__device__ __forceinline__ float dev_sign(const uint32_t* bits, int i) {
    return ((__ldg(bits + (i >> 5)) >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

// Single-instruction tail-biting MSB-first window extraction for any 256-value FITQ tile (B = 32 * W_c).
__device__ __forceinline__ uint32_t tile_window(const uint32_t* __restrict__ w, int W_c, int step_bits, int L, int t) {
    const int B = W_c << 5;
    int s0 = (t + 1) * step_bits - L;
    if (s0 < 0) s0 += B;
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const uint32_t w0 = __ldg(w + j);
    const uint32_t w1 = __ldg(w + (j + 1 == W_c ? 0 : j + 1));
    uint32_t x = __funnelshift_l(w1, w0, off);
    return L == 24 ? (x >> 8) : x;
}

// Lookup-free branchless FITQ step decoder -> 4 packed uint8 weights in a uint32_t (used by prefill dequant pass 1).
__device__ __forceinline__ uint32_t decode_step_u8x4(int code, const uint32_t* __restrict__ tile, int t) {
    const int ph = t & 3;
    if (code <= 2) {
        const int kS = 8 + 2 * code;
        const int W = 16 + 4 * code;
        const uint32_t x = tile_window(tile, W, kS, 32, t);
        const uint32_t r1 = x * c_syav_k[ph];
        const uint32_t y = r1 & 0x87878787u;
        return (y + (y << 4)) + r1;
    }
    if (code == 3) {
        const uint32_t x = tile_window(tile, 12, 6, 24, t);
        const uint32_t A = x * c_fitq_k0[ph];
        const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        const uint32_t f = (__ldg(tile + 12 + (t >> 2)) >> (2 * (t & 3))) & 0x03030303u;
        return c + (f << 2);
    }
    const uint32_t x = tile_window(tile, 16, 8, 32, t);
    const uint32_t A = x * c_fitq_k0[ph];
    const uint32_t B = x * c_fitq_k1[ph];
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t* wf = tile + 16;
    if (code == 4) {
        const uint32_t f = (__ldg(wf + (t >> 2)) >> (2 * (t & 3))) & 0x03030303u;
        return c + (f << 2);
    }
    if (code == 5) {
        const int g = t >> 3, s = t & 7;
        uint32_t f;
        if (s < 6) {
            const uint32_t u = __ldg(wf + 3 * g + (s >> 1));
            f = (s & 1) ? ((u >> 3) & 0x07070707u) : (u & 0x07070707u);
        } else if (s == 6) {
            f = ((__ldg(wf + 3 * g + 0) >> 6) & 0x03030303u) | ((__ldg(wf + 3 * g + 1) >> 4) & 0x04040404u);
        } else {
            f = ((__ldg(wf + 3 * g + 1) >> 7) & 0x01010101u) | ((__ldg(wf + 3 * g + 2) >> 5) & 0x06060606u);
        }
        return (c << 2) + ((f << 3) - f);
    }
    const uint32_t u = __ldg(wf + (t >> 1));
    const uint32_t f = (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    return (c << 2) + (f << 1) + f;
}

// Warp-level in-place FWHT over 32 consecutive lanes (`v` = lane element).
__device__ __forceinline__ float warp_fwht_32(float v) {
    const int lane = (int) threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, mask);
        v = (lane & mask) ? (other - v) : (v + other);
    }
    return v;
}

// Universal 100%-register warp FWHT over 128 elements (v0..v3 across 32 lanes) for any power-of-2 `rot` in [1, 128].
template <bool SCALE>
__device__ __forceinline__ void warp_fwht_128_reg(float& v0, float& v1, float& v2, float& v3, int rot, int lane) {
    if (rot <= 1) return;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        if (mask < rot) {
            const float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
            const float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
            const float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
            const float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
            const bool hi = (lane & mask) != 0;
            v0 = hi ? (o0 - v0) : (v0 + o0);
            v1 = hi ? (o1 - v1) : (v1 + o1);
            v2 = hi ? (o2 - v2) : (v2 + o2);
            v3 = hi ? (o3 - v3) : (v3 + o3);
        }
    }
    if (rot >= 64) {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        if (rot == 64) {
            v0 = a0; v1 = b0; v2 = a1; v3 = b1;
        } else {
            v0 = a0 + a1;
            v1 = b0 + b1;
            v2 = a0 - a1;
            v3 = b0 - b1;
        }
    }
    if constexpr (SCALE) {
        const float inv = rsqrtf((float) rot);
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
    }
}

// Block-cooperative in-place normalized (or unscaled) FWHT over `sm[0..block-1]` for `block` in [1, 4096].
template <bool SCALE = true>
__device__ __forceinline__ void block_fwht(float* sm, int block, int tid, int nthreads) {
    if (block <= 1) return;
    int len_start = 1, shift_start = 0;
    if (block >= 32 && (nthreads & 31) == 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nwarps = nthreads >> 5;
        const int nchunks = block >> 5;
        for (int c = warp; c < nchunks; c += nwarps) {
            const int idx = (c << 5) + lane;
            sm[idx] = warp_fwht_32(sm[idx]);
        }
        __syncthreads();
        len_start = 32;
        shift_start = 5;
    }
    const int half = block >> 1;
    const float inv_sqrt = SCALE ? rsqrtf((float) block) : 1.0f;
    for (int len = len_start, shift = shift_start; len < block; len <<= 1, ++shift) {
        const int mask = len - 1;
        const bool last = SCALE && ((len << 1) == block);
        for (int p = tid; p < half; p += nthreads) {
            const int grp = p >> shift;
            const int j = p & mask;
            const int i0 = (grp << (shift + 1)) + j;
            const int i1 = i0 + len;
            const float a = sm[i0];
            const float b = sm[i1];
            float s = a + b;
            float d = a - b;
            if (last) { s *= inv_sqrt; d *= inv_sqrt; }
            sm[i0] = s;
            sm[i1] = d;
        }
        __syncthreads();
    }
    if constexpr (SCALE) {
        if (block < 32 && len_start == 1) {
            // already scaled on last iteration of loop above
        } else if (len_start >= block) {
            // block == 32 was done inside warp_fwht_32 without scaling
            for (int i = tid; i < block; i += nthreads) sm[i] *= inv_sqrt;
            __syncthreads();
        }
    }
}

// Faster SMEM FWHT when n >= 128 and n % 128 == 0: stages 1..128 (or 1..rot) run in registers!
__device__ __forceinline__ void fast_smem_fwht_blocks(float* sm, int n, int rot, int tid, int nthreads) {
    if (rot <= 1) return;
    if ((n & 127) == 0 && (nthreads & 31) == 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nwarps = nthreads >> 5;
        const int nchunks = n >> 7;
        const int r_reg = min(rot, 128);
        if (rot <= 128) {
            for (int c = warp; c < nchunks; c += nwarps) {
                const int base = c << 7;
                float v0 = sm[base + 0 + lane];
                float v1 = sm[base + 32 + lane];
                float v2 = sm[base + 64 + lane];
                float v3 = sm[base + 96 + lane];
                warp_fwht_128_reg<true>(v0, v1, v2, v3, r_reg, lane);
                sm[base + 0 + lane] = v0;
                sm[base + 32 + lane] = v1;
                sm[base + 64 + lane] = v2;
                sm[base + 96 + lane] = v3;
            }
            __syncthreads();
            return;
        }
        // rot >= 256: do stages 1..128 in registers (0 SMEM barriers), then remaining stages >= 128 in SMEM
        for (int c = warp; c < nchunks; c += nwarps) {
            const int base = c << 7;
            float v0 = sm[base + 0 + lane];
            float v1 = sm[base + 32 + lane];
            float v2 = sm[base + 64 + lane];
            float v3 = sm[base + 96 + lane];
            warp_fwht_128_reg<false>(v0, v1, v2, v3, 128, lane);
            sm[base + 0 + lane] = v0;
            sm[base + 32 + lane] = v1;
            sm[base + 64 + lane] = v2;
            sm[base + 96 + lane] = v3;
        }
        __syncthreads();
        const float inv_sqrt = rsqrtf((float) rot);
        const int bhalf = rot >> 1;
        for (int bbase = 0; bbase < n; bbase += rot) {
            float* bp = sm + bbase;
            for (int len = 128, shift = 7; len < rot; len <<= 1, ++shift) {
                const int mask = len - 1;
                const bool last = (len << 1) == rot;
                for (int p = tid; p < bhalf; p += nthreads) {
                    const int grp = p >> shift;
                    const int j = p & mask;
                    const int i0 = (grp << (shift + 1)) + j;
                    const int i1 = i0 + len;
                    const float a = bp[i0];
                    const float b = bp[i1];
                    float s = a + b;
                    float d = a - b;
                    if (last) { s *= inv_sqrt; d *= inv_sqrt; }
                    bp[i0] = s;
                    bp[i1] = d;
                }
                __syncthreads();
            }
        }
        return;
    }
    for (int base = 0; base < n; base += rot) block_fwht<true>(sm + base, rot, tid, nthreads);
}

__device__ __forceinline__ float block_reduce_max(float v, float* sm_red, int tid, int nthreads) {
    const int warp = tid >> 5, lane = tid & 31, nwarps = nthreads >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) sm_red[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = lane < nwarps ? sm_red[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) out = fmaxf(out, __shfl_xor_sync(0xffffffffu, out, o));
        if (lane == 0) sm_red[0] = out;
    }
    __syncthreads();
    return sm_red[0];
}

__device__ __forceinline__ int32_t block_reduce_sum_i32(int32_t v, int32_t* sm_red, int tid, int nthreads) {
    const int warp = tid >> 5, lane = tid & 31, nwarps = nthreads >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) sm_red[warp] = v;
    __syncthreads();
    int32_t out = 0;
    if (warp == 0) {
        out = lane < nwarps ? sm_red[lane] : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) out += __shfl_xor_sync(0xffffffffu, out, o);
        if (lane == 0) sm_red[0] = out;
    }
    __syncthreads();
    return sm_red[0];
}

__device__ __forceinline__ int group_of(const int32_t* __restrict__ grp_start, int ng, int e) {
    if (ng <= 0 || e < grp_start[0] || e >= grp_start[ng]) return -1;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (grp_start[mid] <= e) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ float apply_glu(float g, float u, float limit, float g_cap, float u_cap, bool gelu) {
    if (g_cap > 0.0f) g = g_cap * tanhf(g / g_cap);
    if (u_cap > 0.0f) u = u_cap * tanhf(u / u_cap);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(fminf(u, limit), -limit);
    }
    if (gelu) {
        constexpr float kC = 0.7978845608028654f;
        const float act = 0.5f * g * (1.0f + tanhf(kC * (g + 0.044715f * g * g * g)));
        return act * u;
    }
    return (g / (1.0f + expf(-g))) * u;
}

// ------------------------------------------------------------------------------------------
// Stage 1: Rotate input x[ent_tok[e]] by R_in(gu) and quantize to A8 (int8[n_embd], inv_s, sum_a).
// ------------------------------------------------------------------------------------------
__global__ void fitq_in_kernel(const unsigned long long* __restrict__ grp_ptr,
                               const int32_t* __restrict__ grp_start,
                               const int32_t* __restrict__ n_groups,
                               const int32_t* __restrict__ ent_tok,
                               const float* __restrict__ x,
                               int8_t* __restrict__ a_out,
                               float* __restrict__ inv_s_out,
                               int32_t* __restrict__ sum_a_out,
                               int n_embd, int cap_entries) {
    const int e = (int) blockIdx.x;
    const int ng = *n_groups;
    if (e >= cap_entries || ng <= 0 || e >= grp_start[ng]) return;
    const int g = group_of(grp_start, ng, e);
    if (g < 0) return;

    extern __shared__ float sm[];
    __shared__ float sm_red[16];
    __shared__ int32_t sm_sum[16];

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int rot = (int) hdr->rot_in_gu;
    const uint32_t* sbits = (hdr->flags & 1u) ? reinterpret_cast<const uint32_t*>(blob + hdr->gu_sin_off) : nullptr;
    const float* xrow = x + (size_t) ent_tok[e] * (size_t) n_embd;

    const int tid = (int) threadIdx.x;
    const int nt = (int) blockDim.x;
    int8_t* arow = a_out + (size_t) e * (size_t) n_embd;

    if (n_embd <= 4096) {
        if ((n_embd & 3) == 0 && reinterpret_cast<uintptr_t>(xrow) % 16 == 0) {
            const float4* x4 = reinterpret_cast<const float4*>(xrow);
            const int n4 = n_embd >> 2;
            for (int i4 = tid; i4 < n4; i4 += nt) {
                float4 v = x4[i4];
                if (rot > 1 && sbits) {
                    const uint32_t sw = (__ldg(sbits + (i4 >> 3)) >> ((i4 & 7) << 2));
                    if (sw & 1u) v.x = -v.x;
                    if (sw & 2u) v.y = -v.y;
                    if (sw & 4u) v.z = -v.z;
                    if (sw & 8u) v.w = -v.w;
                }
                reinterpret_cast<float4*>(sm)[i4] = v;
            }
        } else {
            for (int i = tid; i < n_embd; i += nt) {
                float v = xrow[i];
                if (rot > 1 && sbits) v *= dev_sign(sbits, i);
                sm[i] = v;
            }
        }
        __syncthreads();
        if (rot > 1) fast_smem_fwht_blocks(sm, n_embd, rot, tid, nt);

        float lmax = 1e-8f;
        for (int i = tid; i < n_embd; i += nt) lmax = fmaxf(lmax, fabsf(sm[i]));
        const float amax = block_reduce_max(lmax, sm_red, tid, nt);
        const float scale = 127.0f / amax;
        int32_t lsum = 0;
        if ((n_embd & 3) == 0) {
            int32_t* a4 = reinterpret_cast<int32_t*>(arow);
            const int n4 = n_embd >> 2;
            for (int i4 = tid; i4 < n4; i4 += nt) {
                const float4 v = reinterpret_cast<const float4*>(sm)[i4];
                const int q0 = max(-127, min(127, __float2int_rn(v.x * scale)));
                const int q1 = max(-127, min(127, __float2int_rn(v.y * scale)));
                const int q2 = max(-127, min(127, __float2int_rn(v.z * scale)));
                const int q3 = max(-127, min(127, __float2int_rn(v.w * scale)));
                a4[i4] = (int32_t) pack_s8x4(q0, q1, q2, q3);
                lsum += q0 + q1 + q2 + q3;
            }
        } else {
            for (int i = tid; i < n_embd; i += nt) {
                const int q = max(-127, min(127, __float2int_rn(sm[i] * scale)));
                arow[i] = (int8_t) q;
                lsum += q;
            }
        }
        const int32_t total_sum = block_reduce_sum_i32(lsum, sm_sum, tid, nt);
        if (tid == 0) {
            inv_s_out[e] = amax / 127.0f;
            sum_a_out[e] = total_sum;
        }
    } else {
        float lmax = 1e-8f;
        const int rb = max(rot, 256);
        for (int base = 0; base < n_embd; base += rb) {
            const int len = min(rb, n_embd - base);
            for (int i = tid; i < len; i += nt) {
                float v = xrow[base + i];
                if (rot > 1 && sbits) v *= dev_sign(sbits, base + i);
                sm[i] = v;
            }
            __syncthreads();
            if (rot > 1) fast_smem_fwht_blocks(sm, len, rot, tid, nt);
            for (int i = tid; i < len; i += nt) lmax = fmaxf(lmax, fabsf(sm[i]));
            __syncthreads();
        }
        const float amax = block_reduce_max(lmax, sm_red, tid, nt);
        const float scale = 127.0f / amax;
        int32_t lsum = 0;
        for (int base = 0; base < n_embd; base += rb) {
            const int len = min(rb, n_embd - base);
            for (int i = tid; i < len; i += nt) {
                float v = xrow[base + i];
                if (rot > 1 && sbits) v *= dev_sign(sbits, base + i);
                sm[i] = v;
            }
            __syncthreads();
            if (rot > 1) fast_smem_fwht_blocks(sm, len, rot, tid, nt);
            for (int i = tid; i < len; i += nt) {
                const int q = max(-127, min(127, __float2int_rn(sm[i] * scale)));
                arow[base + i] = (int8_t) q;
                lsum += q;
            }
            __syncthreads();
        }
        const int32_t total_sum = block_reduce_sum_i32(lsum, sm_sum, tid, nt);
        if (tid == 0) {
            inv_s_out[e] = amax / 127.0f;
            sum_a_out[e] = total_sum;
        }
    }
}

// ------------------------------------------------------------------------------------------
// All-7-code warp-coalesced streaming tile loader + dp4a.u32.s32 accumulator
// ------------------------------------------------------------------------------------------
template <int CODE>
struct TileReg {
    uint32_t a, b;
};

template <int CODE>
__device__ __forceinline__ TileReg<CODE> load_tile_ldg(const uint32_t* __restrict__ tw, int lane) {
    TileReg<CODE> r{};
    if constexpr (CODE == 6) {
        if (lane < 24) {
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(tw) + lane);
            r.a = u.x; r.b = u.y;
        }
    } else if constexpr (CODE == 5) {
        if (lane < 20) {
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(tw) + lane);
            r.a = u.x; r.b = u.y;
        }
    } else if constexpr (CODE == 4) {
        r.a = __ldg(tw + lane);
    } else if constexpr (CODE == 3) {
        if (lane < 28) r.a = __ldg(tw + lane);
    } else if constexpr (CODE == 2) {
        if (lane < 24) r.a = __ldg(tw + lane);
    } else if constexpr (CODE == 1) {
        if (lane < 20) r.a = __ldg(tw + lane);
    } else {
        if (lane < 16) r.a = __ldg(tw + lane);
    }
    return r;
}

template <int CODE>
__device__ __forceinline__ TileReg<CODE> load_tile_cs(const uint32_t* __restrict__ tw, int lane) {
    TileReg<CODE> r{};
    if constexpr (CODE == 6) {
        if (lane < 24) {
            const uint2 u = ld_cs_u32x2(tw + 2 * lane);
            r.a = u.x; r.b = u.y;
        }
    } else if constexpr (CODE == 5) {
        if (lane < 20) {
            const uint2 u = ld_cs_u32x2(tw + 2 * lane);
            r.a = u.x; r.b = u.y;
        }
    } else if constexpr (CODE == 4) {
        r.a = ld_cs_u32(tw + lane);
    } else if constexpr (CODE == 3) {
        if (lane < 28) r.a = ld_cs_u32(tw + lane);
    } else if constexpr (CODE == 2) {
        if (lane < 24) r.a = ld_cs_u32(tw + lane);
    } else if constexpr (CODE == 1) {
        if (lane < 20) r.a = ld_cs_u32(tw + lane);
    } else {
        if (lane < 16) r.a = ld_cs_u32(tw + lane);
    }
    return r;
}

template <int CODE>
__device__ __forceinline__ void decode_tile_reg_u8x4(
    const TileReg<CODE>& r, int lane, int row_in_tile, int half_col,
    uint32_t& q0, uint32_t& q1) {
    const uint32_t k0_0 = half_col ? 0x67BC822Du : 0xA4B0A0D3u;
    const uint32_t k0_1 = half_col ? 0xED744423u : 0x56A38BFBu;
    const uint32_t k1_0 = half_col ? 0x30541CA5u : 0xCA260199u;
    const uint32_t k1_1 = half_col ? 0x6764AA37u : 0xE0A3BAE7u;

    if constexpr (CODE == 5 || CODE == 6) {
        const uint2 w2 = make_uint2(r.a, r.b);
        const int rprev = (row_in_tile - 1) & 15;
        const uint2 p0 = make_uint2(__shfl_sync(0xffffffffu, w2.x, rprev >> 1),
                                    __shfl_sync(0xffffffffu, w2.y, rprev >> 1));
        const uint2 p1 = make_uint2(__shfl_sync(0xffffffffu, w2.x, row_in_tile >> 1),
                                    __shfl_sync(0xffffffffu, w2.y, row_in_tile >> 1));
        const uint32_t w_prev = (rprev & 1) ? p0.y : p0.x;
        const uint32_t w_curr = (row_in_tile & 1) ? p1.y : p1.x;
        const uint32_t x0 = half_col ? __funnelshift_l(w_curr, w_prev, 24) : __funnelshift_l(w_curr, w_prev, 8);
        const uint32_t x1 = half_col ? w_curr : __funnelshift_l(w_curr, w_prev, 16);

        const uint32_t A0 = x0 * k0_0, B0 = x0 * k1_0;
        const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
        const uint32_t A1 = x1 * k0_1, B1 = x1 * k1_1;
        const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);

        if constexpr (CODE == 6) {
            const int fl = 8 + (lane >> 1);
            const uint32_t fx = __shfl_sync(0xffffffffu, w2.x, fl);
            const uint32_t fy = __shfl_sync(0xffffffffu, w2.y, fl);
            const uint32_t fw = half_col ? fy : fx;
            const uint32_t f0 = fw & 0x0F0F0F0Fu;
            const uint32_t f1 = (fw >> 4) & 0x0F0F0F0Fu;
            q0 = (c0 << 2) + (f0 << 1) + f0;
            q1 = (c1 << 2) + (f1 << 1) + f1;
        } else {
            const int g = row_in_tile >> 1;
            const int la = 8 + ((3 * g) >> 1);
            const int lb = 8 + ((3 * g + 2) >> 1);
            const uint32_t ax = __shfl_sync(0xffffffffu, w2.x, la);
            const uint32_t ay = __shfl_sync(0xffffffffu, w2.y, la);
            const uint32_t bx = __shfl_sync(0xffffffffu, w2.x, lb);
            const uint32_t by = __shfl_sync(0xffffffffu, w2.y, lb);
            const bool odd_g = (g & 1) != 0;
            const uint32_t w0 = odd_g ? ay : ax;
            const uint32_t w1 = odd_g ? bx : ay;
            const uint32_t w2w = odd_g ? by : bx;
            uint32_t f0, f1;
            if ((row_in_tile & 1) == 0) {
                const uint32_t u = half_col ? w1 : w0;
                f0 = u & 0x07070707u;
                f1 = (u >> 3) & 0x07070707u;
            } else if (half_col == 0) {
                f0 = w2w & 0x07070707u;
                f1 = (w2w >> 3) & 0x07070707u;
            } else {
                f0 = ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
                f1 = ((w1 >> 7) & 0x01010101u) | ((w2w >> 5) & 0x06060606u);
            }
            q0 = (c0 << 2) + ((f0 << 3) - f0);
            q1 = (c1 << 2) + ((f1 << 3) - f1);
        }
    } else if constexpr (CODE == 4) {
        const uint32_t w_prev = __shfl_sync(0xffffffffu, r.a, (row_in_tile - 1) & 15);
        const uint32_t w_curr = __shfl_sync(0xffffffffu, r.a, row_in_tile);
        const uint32_t fw = __shfl_sync(0xffffffffu, r.a, 16 + row_in_tile);
        const uint32_t x0 = half_col ? __funnelshift_l(w_curr, w_prev, 24) : __funnelshift_l(w_curr, w_prev, 8);
        const uint32_t x1 = half_col ? w_curr : __funnelshift_l(w_curr, w_prev, 16);
        const uint32_t A0 = x0 * k0_0, B0 = x0 * k1_0;
        const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
        const uint32_t A1 = x1 * k0_1, B1 = x1 * k1_1;
        const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
        const uint32_t f0 = (fw >> (half_col ? 4 : 0)) & 0x03030303u;
        const uint32_t f1 = (fw >> (half_col ? 6 : 2)) & 0x03030303u;
        q0 = c0 + (f0 << 2);
        q1 = c1 + (f1 << 2);
    } else if constexpr (CODE == 3) {
        // t3p5: W_c=12, B_c=384, kS_c=6, L=24, W_f=16 at offset 12
        const int t0 = lane * 2;
        int s0 = (t0 + 1) * 6 - 24; if (s0 < 0) s0 += 384;
        const int j0 = s0 >> 5, off0 = s0 & 31;
        int s1 = (t0 + 2) * 6 - 24; if (s1 < 0) s1 += 384;
        const int j1 = s1 >> 5, off1 = s1 & 31;
        const uint32_t x0 = __funnelshift_l(__shfl_sync(0xffffffffu, r.a, j0 + 1 == 12 ? 0 : j0 + 1),
                                            __shfl_sync(0xffffffffu, r.a, j0), off0) >> 8;
        const uint32_t x1 = __funnelshift_l(__shfl_sync(0xffffffffu, r.a, j1 + 1 == 12 ? 0 : j1 + 1),
                                            __shfl_sync(0xffffffffu, r.a, j1), off1) >> 8;
        const uint32_t A0 = x0 * k0_0, A1 = x1 * k0_1;
        const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu);
        const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu);
        const uint32_t fw = __shfl_sync(0xffffffffu, r.a, 12 + row_in_tile);
        const uint32_t f0 = (fw >> (half_col ? 4 : 0)) & 0x03030303u;
        const uint32_t f1 = (fw >> (half_col ? 6 : 2)) & 0x03030303u;
        q0 = c0 + (f0 << 2);
        q1 = c1 + (f1 << 2);
    } else if constexpr (CODE == 0) {
        const uint32_t w_prev = __shfl_sync(0xffffffffu, r.a, (row_in_tile - 1) & 15);
        const uint32_t w_curr = __shfl_sync(0xffffffffu, r.a, row_in_tile);
        const uint32_t x0 = half_col ? __funnelshift_l(w_curr, w_prev, 24) : __funnelshift_l(w_curr, w_prev, 8);
        const uint32_t x1 = half_col ? w_curr : __funnelshift_l(w_curr, w_prev, 16);
        const uint32_t ks0 = half_col ? 0x1CBE79B1u : 0x229C08B7u;
        const uint32_t ks1 = half_col ? 0xEF93FDEDu : 0x1721C301u;
        const uint32_t r0 = x0 * ks0, r1 = x1 * ks1;
        const uint32_t y0 = r0 & 0x87878787u, y1 = r1 & 0x87878787u;
        q0 = (y0 + (y0 << 4)) + r0;
        q1 = (y1 + (y1 << 4)) + r1;
    } else {
        // CODE == 1 (t2p5: W=20, kS=10) or CODE == 2 (t3: W=24, kS=12)
        constexpr int kS = (CODE == 1) ? 10 : 12;
        constexpr int W = (CODE == 1) ? 20 : 24;
        constexpr int B = W * 32;
        const int t0 = lane * 2;
        int s0 = (t0 + 1) * kS - 32; if (s0 < 0) s0 += B;
        const int j0 = s0 >> 5, off0 = s0 & 31;
        int s1 = (t0 + 2) * kS - 32; if (s1 < 0) s1 += B;
        const int j1 = s1 >> 5, off1 = s1 & 31;
        const uint32_t x0 = __funnelshift_l(__shfl_sync(0xffffffffu, r.a, j0 + 1 == W ? 0 : j0 + 1),
                                            __shfl_sync(0xffffffffu, r.a, j0), off0);
        const uint32_t x1 = __funnelshift_l(__shfl_sync(0xffffffffu, r.a, j1 + 1 == W ? 0 : j1 + 1),
                                            __shfl_sync(0xffffffffu, r.a, j1), off1);
        const uint32_t ks0 = half_col ? 0x1CBE79B1u : 0x229C08B7u;
        const uint32_t ks1 = half_col ? 0xEF93FDEDu : 0x1721C301u;
        const uint32_t r0 = x0 * ks0, r1 = x1 * ks1;
        const uint32_t y0 = r0 & 0x87878787u, y1 = r1 & 0x87878787u;
        q0 = (y0 + (y0 << 4)) + r0;
        q1 = (y1 + (y1 << 4)) + r1;
    }
}

template <int CODE, int NE, bool USE_SMEM>
__device__ __forceinline__ void run_code_kt_loop(
    const uint32_t* __restrict__ tbase, int kt_count, int lane, int row_in_tile, int half_col,
    const uint32_t* __restrict__ sm_a, const int8_t* __restrict__ a_eb, int K, int32_t (&acc)[NE]) {
    constexpr int W = (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24 :
                      (CODE == 3) ? 28 : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
    const int k_words = K >> 2;
    TileReg<CODE> cur = load_tile_cs<CODE>(tbase, lane);
    for (int kt = 0; kt < kt_count; ++kt) {
        TileReg<CODE> nxt{};
        if (kt + 1 < kt_count) nxt = load_tile_cs<CODE>(tbase + (size_t) (kt + 1) * (size_t) W, lane);
        uint32_t q0, q1;
        decode_tile_reg_u8x4<CODE>(cur, lane, row_in_tile, half_col, q0, q1);
        const int widx = kt * 4 + half_col * 2;
#pragma unroll
        for (int ti = 0; ti < NE; ++ti) {
            uint2 a2;
            if constexpr (USE_SMEM) {
                a2 = *reinterpret_cast<const uint2*>(sm_a + ti * k_words + widx);
            } else {
                a2 = *reinterpret_cast<const uint2*>(a_eb + (size_t) ti * (size_t) K + (size_t) widx * 4u);
            }
            acc[ti] = dp4a_u8s8(q0, a2.x, acc[ti]);
            acc[ti] = dp4a_u8s8(q1, a2.y, acc[ti]);
        }
        cur = nxt;
    }
}

template <int NE, bool USE_SMEM>
__device__ __forceinline__ void run_plain8_kt_loop(
    const uint32_t* __restrict__ urow, int kt_count, int half_col,
    const uint32_t* __restrict__ sm_a, const int8_t* __restrict__ a_eb, int K, int32_t (&acc)[NE]) {
    const int k_words = K >> 2;
    for (int kt = 0; kt < kt_count; ++kt) {
        const int widx = kt * 4 + half_col * 2;
        const uint2 q2 = ld_cs_u32x2(urow + widx);
#pragma unroll
        for (int ti = 0; ti < NE; ++ti) {
            uint2 a2;
            if constexpr (USE_SMEM) {
                a2 = *reinterpret_cast<const uint2*>(sm_a + ti * k_words + widx);
            } else {
                a2 = *reinterpret_cast<const uint2*>(a_eb + (size_t) ti * (size_t) K + (size_t) widx * 4u);
            }
            acc[ti] = dp4a_u8s8(q2.x, a2.x, acc[ti]);
            acc[ti] = dp4a_u8s8(q2.y, a2.y, acc[ti]);
        }
    }
}

template <int NE, bool USE_SMEM>
__device__ __forceinline__ void dispatch_code_matvec(
    int code, const void* __restrict__ streams, int tile_row, int row, int kt_count,
    int lane, int row_in_tile, int half_col,
    const uint32_t* __restrict__ sm_a, const int8_t* __restrict__ a_eb, int K, int32_t (&acc)[NE]) {
    switch (code) {
        case 6: {
            const uint32_t* tbase = static_cast<const uint32_t*>(streams) + (size_t) tile_row * (size_t) kt_count * 48u;
            run_code_kt_loop<6, NE, USE_SMEM>(tbase, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
            break;
        }
        case 5: {
            const uint32_t* tbase = static_cast<const uint32_t*>(streams) + (size_t) tile_row * (size_t) kt_count * 40u;
            run_code_kt_loop<5, NE, USE_SMEM>(tbase, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
            break;
        }
        case 4: {
            const uint32_t* tbase = static_cast<const uint32_t*>(streams) + (size_t) tile_row * (size_t) kt_count * 32u;
            run_code_kt_loop<4, NE, USE_SMEM>(tbase, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
            break;
        }
        case 3: {
            const uint32_t* tbase = static_cast<const uint32_t*>(streams) + (size_t) tile_row * (size_t) kt_count * 28u;
            run_code_kt_loop<3, NE, USE_SMEM>(tbase, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
            break;
        }
        case 2: {
            const uint32_t* tbase = static_cast<const uint32_t*>(streams) + (size_t) tile_row * (size_t) kt_count * 24u;
            run_code_kt_loop<2, NE, USE_SMEM>(tbase, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
            break;
        }
        case 1: {
            const uint32_t* tbase = static_cast<const uint32_t*>(streams) + (size_t) tile_row * (size_t) kt_count * 20u;
            run_code_kt_loop<1, NE, USE_SMEM>(tbase, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
            break;
        }
        case 0: {
            const uint32_t* tbase = static_cast<const uint32_t*>(streams) + (size_t) tile_row * (size_t) kt_count * 16u;
            run_code_kt_loop<0, NE, USE_SMEM>(tbase, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
            break;
        }
        default: {
            const uint32_t* urow = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(streams) +
                                                                     (size_t) row * (size_t) K);
            run_plain8_kt_loop<NE, USE_SMEM>(urow, kt_count, half_col, sm_a, a_eb, K, acc);
            break;
        }
    }
}

__device__ __forceinline__ void stage_a_smem(const int8_t* __restrict__ a_eb, int ne, int K, uint32_t* __restrict__ sm_a) {
    const int n4 = (ne * K) >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(a_eb);
    uint4* dst4 = reinterpret_cast<uint4*>(sm_a);
    for (int i = (int) threadIdx.x; i < n4; i += (int) blockDim.x) {
        dst4[i] = __ldg(src4 + i);
    }
    __syncthreads();
}

// ------------------------------------------------------------------------------------------
// Stage 2 (and fallback Stage 4): Grouped FITQ matvec kernel (4 warps = 64 rows/CTA) with SMEM a_in cache.
// ------------------------------------------------------------------------------------------
template <bool IS_DOWN, bool USE_SMEM>
__global__ void __launch_bounds__(128, 4) fitq_matvec_grouped_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int8_t* __restrict__ a_in,
    const float* __restrict__ inv_s_in,
    const int32_t* __restrict__ sum_a_in,
    float* __restrict__ y_out,
    int n_out, int K) {
    extern __shared__ uint32_t sm_a[];
    const int ng = *n_groups;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row_in_tile = lane >> 1;
    const int half_col = lane & 1;
    const int tile_row = (int) blockIdx.x * 4 + warp;
    const int row = tile_row * 16 + row_in_tile;
    const int kt_count = K >> 4;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
        const int code = IS_DOWN ? (int) hdr->d_code : (int) hdr->gu_code;
        const float unit = IS_DOWN ? hdr->unit_d : hdr->unit_gu;
        const uint16_t* srow = reinterpret_cast<const uint16_t*>(blob + (IS_DOWN ? hdr->d_srow_off : hdr->gu_srow_off));
        const void* streams = blob + (IS_DOWN ? hdr->d_streams_off : hdr->gu_streams_off);
        const float sr = row < n_out ? __half2float(__ushort_as_half(__ldg(srow + row))) : 0.0f;
        const int32_t c256 = c_fitq_c256[code];
        const float row_scale = unit * sr * (1.0f / 256.0f);

        for (int eb = e0; eb < e1; eb += 4) {
            const int ne = min(4, e1 - eb);
            const int8_t* a_eb = a_in + (size_t) eb * (size_t) K;
            if constexpr (USE_SMEM) stage_a_smem(a_eb, ne, K, sm_a);

            if (row < n_out) {
                auto finish = [&]<int NE>(int32_t (&acc)[NE]) {
#pragma unroll
                    for (int ti = 0; ti < NE; ++ti) {
                        acc[ti] += __shfl_xor_sync(0xffffffffu, acc[ti], 1);
                        if (half_col == 0) {
                            const int e = eb + ti;
                            const int64_t centered = 256LL * (int64_t) acc[ti] - (int64_t) c256 * (int64_t) sum_a_in[e];
                            y_out[(size_t) e * (size_t) n_out + (size_t) row] = (float) centered * inv_s_in[e] * row_scale;
                        }
                    }
                };
                if (ne == 1) {
                    int32_t acc[1] = {0};
                    dispatch_code_matvec<1, USE_SMEM>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
                    finish(acc);
                } else if (ne == 2) {
                    int32_t acc[2] = {0, 0};
                    dispatch_code_matvec<2, USE_SMEM>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
                    finish(acc);
                } else if (ne == 3) {
                    int32_t acc[3] = {0, 0, 0};
                    dispatch_code_matvec<3, USE_SMEM>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
                    finish(acc);
                } else {
                    int32_t acc[4] = {0, 0, 0, 0};
                    dispatch_code_matvec<4, USE_SMEM>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, sm_a, a_eb, K, acc);
                    finish(acc);
                }
            }
            if constexpr (USE_SMEM) __syncthreads();
        }
    }
}

// ------------------------------------------------------------------------------------------
// Fused Stage 4 + Stage 5: Down Matvec + In-Register rot_out_d^-1 + Scatter to `out`
// Grid: (n_embd / 128, gg), 256 threads (8 warps = 128 output rows/CTA).
// Dynamic SMEM: max(4 * n_ff, 2048) bytes, reused between Phase A (sm_a) and Phase B (sm_out[4][128]).
// ------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 3) fitq_down_out_fused_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const int8_t* __restrict__ a_in,
    const float* __restrict__ inv_s_in,
    const int32_t* __restrict__ sum_a_in,
    float* __restrict__ out,
    int n_embd, int n_ff) {
    extern __shared__ uint32_t sm_raw[];
    const int ng = *n_groups;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row_in_tile = lane >> 1;
    const int half_col = lane & 1;
    const int tile_row = (int) blockIdx.x * 8 + warp;
    const int local_row = warp * 16 + row_in_tile;
    const int block_row0 = (int) blockIdx.x * 128;
    const int row = block_row0 + local_row;
    const int kt_count = n_ff >> 4;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
        const int code = (int) hdr->d_code;
        const int rot_out = (int) hdr->rot_out_d;
        const float unit = hdr->unit_d;
        const uint16_t* srow = reinterpret_cast<const uint16_t*>(blob + hdr->d_srow_off);
        const uint32_t* d_sout = (hdr->flags & 8u) ? reinterpret_cast<const uint32_t*>(blob + hdr->d_sout_off) : nullptr;
        const void* streams = blob + hdr->d_streams_off;
        const float sr = __half2float(__ushort_as_half(__ldg(srow + row)));
        const int32_t c256 = c_fitq_c256[code];
        const float row_scale = unit * sr * (1.0f / 256.0f);

        for (int eb = e0; eb < e1; eb += 4) {
            const int ne = min(4, e1 - eb);
            const int8_t* a_eb = a_in + (size_t) eb * (size_t) n_ff;
            stage_a_smem(a_eb, ne, n_ff, sm_raw);

            // Reduce acc[ti] via warp xor, store into sm_out[ti * 128 + local_row] after barrier
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (ne == 1) {
                int32_t acc[1] = {0};
                dispatch_code_matvec<1, true>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, sm_raw, a_eb, n_ff, acc);
                a0 = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
            } else if (ne == 2) {
                int32_t acc[2] = {0, 0};
                dispatch_code_matvec<2, true>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, sm_raw, a_eb, n_ff, acc);
                a0 = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
                a1 = acc[1] + __shfl_xor_sync(0xffffffffu, acc[1], 1);
            } else if (ne == 3) {
                int32_t acc[3] = {0, 0, 0};
                dispatch_code_matvec<3, true>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, sm_raw, a_eb, n_ff, acc);
                a0 = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
                a1 = acc[1] + __shfl_xor_sync(0xffffffffu, acc[1], 1);
                a2 = acc[2] + __shfl_xor_sync(0xffffffffu, acc[2], 1);
            } else {
                int32_t acc[4] = {0, 0, 0, 0};
                dispatch_code_matvec<4, true>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, sm_raw, a_eb, n_ff, acc);
                a0 = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
                a1 = acc[1] + __shfl_xor_sync(0xffffffffu, acc[1], 1);
                a2 = acc[2] + __shfl_xor_sync(0xffffffffu, acc[2], 1);
                a3 = acc[3] + __shfl_xor_sync(0xffffffffu, acc[3], 1);
            }
            __syncthreads();

            float* sm_out = reinterpret_cast<float*>(sm_raw);
            if (half_col == 0) {
                const int32_t av[4] = {a0, a1, a2, a3};
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (ti < ne) {
                        const int e = eb + ti;
                        const int64_t centered = 256LL * (int64_t) av[ti] - (int64_t) c256 * (int64_t) sum_a_in[e];
                        sm_out[ti * 128 + local_row] = (float) centered * inv_s_in[e] * row_scale;
                    }
                }
            }
            __syncthreads();

            if (warp < ne) {
                const int e = eb + warp;
                float v0 = sm_out[warp * 128 + 0 + lane];
                float v1 = sm_out[warp * 128 + 32 + lane];
                float v2 = sm_out[warp * 128 + 64 + lane];
                float v3 = sm_out[warp * 128 + 96 + lane];
                if (rot_out > 1) {
                    warp_fwht_128_reg<true>(v0, v1, v2, v3, rot_out, lane);
                    if (d_sout) {
                        v0 *= dev_sign(d_sout, block_row0 + 0 + lane);
                        v1 *= dev_sign(d_sout, block_row0 + 32 + lane);
                        v2 *= dev_sign(d_sout, block_row0 + 64 + lane);
                        v3 *= dev_sign(d_sout, block_row0 + 96 + lane);
                    }
                }
                float* dst = out + (size_t) ent_dst[e] * (size_t) n_embd + (size_t) block_row0;
                dst[0 + lane] = v0;
                dst[32 + lane] = v1;
                dst[64 + lane] = v2;
                dst[96 + lane] = v3;
            }
            __syncthreads();
        }
    }
}

// ------------------------------------------------------------------------------------------
// Stage 3: Inverse output rotation R_out^-1 on gate/up -> SwiGLU/GELU -> forward rotation R_in(down) -> A8 quantize.
// Zero-barrier register-only rot_out_gu pass when n_ff % 128 == 0!
// ------------------------------------------------------------------------------------------
__global__ void fitq_mid_kernel(const unsigned long long* __restrict__ grp_ptr,
                                const int32_t* __restrict__ grp_start,
                                const int32_t* __restrict__ n_groups,
                                const float* __restrict__ gu_rot,
                                int8_t* __restrict__ h_a_out,
                                float* __restrict__ h_inv_s_out,
                                int32_t* __restrict__ h_sum_a_out,
                                int n_ff, int cap_entries,
                                float swiglu_limit, float gate_softcap, float up_softcap, bool gelu) {
    const int e = (int) blockIdx.x;
    const int ng = *n_groups;
    if (e >= cap_entries || ng <= 0 || e >= grp_start[ng]) return;
    const int g = group_of(grp_start, ng, e);
    if (g < 0) return;

    extern __shared__ float sm[];
    __shared__ float sm_red[16];
    __shared__ int32_t sm_sum[16];

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int rot_out = (int) hdr->rot_out_gu;   // <= 128
    const int rot_in = (int) hdr->rot_in_d;      // <= 4096
    const uint32_t* gu_sout = (hdr->flags & 2u) ? reinterpret_cast<const uint32_t*>(blob + hdr->gu_sout_off) : nullptr;
    const uint32_t* d_sin = (hdr->flags & 4u) ? reinterpret_cast<const uint32_t*>(blob + hdr->d_sin_off) : nullptr;

    const float* g_in = gu_rot + (size_t) e * (size_t) (2 * n_ff);
    const float* u_in = g_in + n_ff;
    int8_t* h_arow = h_a_out + (size_t) e * (size_t) n_ff;

    const int tid = (int) threadIdx.x;
    const int nt = (int) blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nt >> 5;

    if (n_ff <= 4096) {
        if ((n_ff & 127) == 0 && (nt & 31) == 0) {
            const int nchunks = n_ff >> 7;
            for (int c = warp; c < nchunks; c += nwarps) {
                const int base = c << 7;
                float g0 = g_in[base + 0 + lane], g1 = g_in[base + 32 + lane];
                float g2 = g_in[base + 64 + lane], g3 = g_in[base + 96 + lane];
                float u0 = u_in[base + 0 + lane], u1 = u_in[base + 32 + lane];
                float u2 = u_in[base + 64 + lane], u3 = u_in[base + 96 + lane];
                if (rot_out > 1) {
                    warp_fwht_128_reg<true>(g0, g1, g2, g3, rot_out, lane);
                    warp_fwht_128_reg<true>(u0, u1, u2, u3, rot_out, lane);
                    if (gu_sout) {
                        g0 *= dev_sign(gu_sout, base + 0 + lane);
                        g1 *= dev_sign(gu_sout, base + 32 + lane);
                        g2 *= dev_sign(gu_sout, base + 64 + lane);
                        g3 *= dev_sign(gu_sout, base + 96 + lane);
                        u0 *= dev_sign(gu_sout, n_ff + base + 0 + lane);
                        u1 *= dev_sign(gu_sout, n_ff + base + 32 + lane);
                        u2 *= dev_sign(gu_sout, n_ff + base + 64 + lane);
                        u3 *= dev_sign(gu_sout, n_ff + base + 96 + lane);
                    }
                }
                float h0 = apply_glu(g0, u0, swiglu_limit, gate_softcap, up_softcap, gelu);
                float h1 = apply_glu(g1, u1, swiglu_limit, gate_softcap, up_softcap, gelu);
                float h2 = apply_glu(g2, u2, swiglu_limit, gate_softcap, up_softcap, gelu);
                float h3 = apply_glu(g3, u3, swiglu_limit, gate_softcap, up_softcap, gelu);
                if (rot_in > 1 && d_sin) {
                    h0 *= dev_sign(d_sin, base + 0 + lane);
                    h1 *= dev_sign(d_sin, base + 32 + lane);
                    h2 *= dev_sign(d_sin, base + 64 + lane);
                    h3 *= dev_sign(d_sin, base + 96 + lane);
                }
                sm[base + 0 + lane] = h0;
                sm[base + 32 + lane] = h1;
                sm[base + 64 + lane] = h2;
                sm[base + 96 + lane] = h3;
            }
            __syncthreads();
        } else {
            const int h_cap = min(n_ff, 4096);
            float* sm_g = sm + h_cap;
            float* sm_u = sm_g + 128;
            const int step_b = max(rot_out, 128);
            for (int base = 0; base < n_ff; base += step_b) {
                const int len = min(step_b, n_ff - base);
                for (int i = tid; i < len; i += nt) {
                    sm_g[i] = g_in[base + i];
                    sm_u[i] = u_in[base + i];
                }
                __syncthreads();
                if (rot_out > 1) {
                    for (int b0 = 0; b0 < len; b0 += rot_out) {
                        block_fwht<true>(sm_g + b0, rot_out, tid, nt);
                        block_fwht<true>(sm_u + b0, rot_out, tid, nt);
                    }
                }
                for (int i = tid; i < len; i += nt) {
                    float gv = sm_g[i], uv = sm_u[i];
                    if (rot_out > 1 && gu_sout) {
                        gv *= dev_sign(gu_sout, base + i);
                        uv *= dev_sign(gu_sout, n_ff + base + i);
                    }
                    float hv = apply_glu(gv, uv, swiglu_limit, gate_softcap, up_softcap, gelu);
                    if (rot_in > 1 && d_sin) hv *= dev_sign(d_sin, base + i);
                    sm[base + i] = hv;
                }
                __syncthreads();
            }
        }
        if (rot_in > 1) fast_smem_fwht_blocks(sm, n_ff, rot_in, tid, nt);

        float lmax = 1e-8f;
        for (int i = tid; i < n_ff; i += nt) lmax = fmaxf(lmax, fabsf(sm[i]));
        const float amax = block_reduce_max(lmax, sm_red, tid, nt);
        const float scale = 127.0f / amax;
        int32_t lsum = 0;
        if ((n_ff & 3) == 0) {
            int32_t* ha4 = reinterpret_cast<int32_t*>(h_arow);
            const int n4 = n_ff >> 2;
            for (int i4 = tid; i4 < n4; i4 += nt) {
                const float4 v = reinterpret_cast<const float4*>(sm)[i4];
                const int q0 = max(-127, min(127, __float2int_rn(v.x * scale)));
                const int q1 = max(-127, min(127, __float2int_rn(v.y * scale)));
                const int q2 = max(-127, min(127, __float2int_rn(v.z * scale)));
                const int q3 = max(-127, min(127, __float2int_rn(v.w * scale)));
                ha4[i4] = (int32_t) pack_s8x4(q0, q1, q2, q3);
                lsum += q0 + q1 + q2 + q3;
            }
        } else {
            for (int i = tid; i < n_ff; i += nt) {
                const int q = max(-127, min(127, __float2int_rn(sm[i] * scale)));
                h_arow[i] = (int8_t) q;
                lsum += q;
            }
        }
        const int32_t total_sum = block_reduce_sum_i32(lsum, sm_sum, tid, nt);
        if (tid == 0) {
            h_inv_s_out[e] = amax / 127.0f;
            h_sum_a_out[e] = total_sum;
        }
    }
}

// ------------------------------------------------------------------------------------------
// Fallback Stage 5 (only if n_embd % 128 != 0 or n_ff > 4096).
// ------------------------------------------------------------------------------------------
__global__ void fitq_out_kernel(const unsigned long long* __restrict__ grp_ptr,
                                const int32_t* __restrict__ grp_start,
                                const int32_t* __restrict__ n_groups,
                                const int32_t* __restrict__ ent_dst,
                                const float* __restrict__ dn_rot,
                                float* __restrict__ out,
                                int n_embd, int cap_entries) {
    const int e = (int) blockIdx.x;
    const int ng = *n_groups;
    if (e >= cap_entries || ng <= 0 || e >= grp_start[ng]) return;
    const int g = group_of(grp_start, ng, e);
    if (g < 0) return;

    __shared__ float sm[128];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int rot_out = (int) hdr->rot_out_d;
    const uint32_t* d_sout = (hdr->flags & 8u) ? reinterpret_cast<const uint32_t*>(blob + hdr->d_sout_off) : nullptr;

    const float* src = dn_rot + (size_t) e * (size_t) n_embd;
    float* dst = out + (size_t) ent_dst[e] * (size_t) n_embd;
    const int tid = (int) threadIdx.x;
    const int nt = (int) blockDim.x;

    if (rot_out <= 1) {
        for (int i = tid; i < n_embd; i += nt) dst[i] = src[i];
        return;
    }
    const int step_b = max(rot_out, 128);
    for (int base = 0; base < n_embd; base += step_b) {
        const int len = min(step_b, n_embd - base);
        for (int i = tid; i < len; i += nt) sm[i] = src[base + i];
        __syncthreads();
        for (int b0 = 0; b0 < len; b0 += rot_out) block_fwht<true>(sm + b0, rot_out, tid, nt);
        for (int i = tid; i < len; i += nt) {
            float v = sm[i];
            if (d_sout) v *= dev_sign(d_sout, base + i);
            dst[base + i] = v;
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------
// Prefill original-basis FP16 dequantizers (multi-expert batched, zero cudaMallocAsync via DqPtrBuf!)
// ------------------------------------------------------------------------------------------
constexpr int kFitqDqMaxBatch = 8;
struct DqPtrBuf {
    const void* blobs[kFitqDqMaxBatch];
    uint16_t* dsts[kFitqDqMaxBatch];
};

__global__ void fitq_dequant_pass1_kernel(DqPtrBuf ptrs,
                                          int n_experts, int N, int K, bool is_down, bool interleave_gu) {
    const int r = (int) blockIdx.x;
    const int bi = (int) blockIdx.y;
    if (r >= N || bi >= n_experts) return;

    extern __shared__ float sm[];
    const uint8_t* blob = static_cast<const uint8_t*>(ptrs.blobs[bi]);
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int code = is_down ? (int) hdr->d_code : (int) hdr->gu_code;
    const int rot_in = is_down ? (int) hdr->rot_in_d : (int) hdr->rot_in_gu;
    const float unit = is_down ? hdr->unit_d : hdr->unit_gu;
    const uint16_t* srow = reinterpret_cast<const uint16_t*>(blob + (is_down ? hdr->d_srow_off : hdr->gu_srow_off));
    const uint32_t* sin_bits = (hdr->flags & (is_down ? 4u : 1u))
                                   ? reinterpret_cast<const uint32_t*>(blob + (is_down ? hdr->d_sin_off : hdr->gu_sin_off))
                                   : nullptr;
    const void* streams = blob + (is_down ? hdr->d_streams_off : hdr->gu_streams_off);

    const float sr = __half2float(__ushort_as_half(__ldg(srow + r)));
    const float centre = (float) ((double) c_fitq_c256[code] / 256.0);
    const int tid = (int) threadIdx.x;
    const int nt = (int) blockDim.x;

    int dst_r = r;
    if (interleave_gu) {
        const int n_ff = N >> 1;
        dst_r = (r < n_ff) ? (2 * r) : (2 * (r - n_ff) + 1);
    }
    __half* dst = reinterpret_cast<__half*>(ptrs.dsts[bi]) + (size_t) dst_r * (size_t) K;

    const int tile_row = r >> 4;
    const int lr = r & 15;
    const int kt_count = K >> 4;
    const int rb = max(rot_in, 256);

    for (int base = 0; base < K; base += rb) {
        const int len = min(rb, K - base);
        if (code == 7) {
            const uint8_t* urow = static_cast<const uint8_t*>(streams) + (size_t) r * (size_t) K + (size_t) base;
            for (int i = tid; i < len; i += nt) sm[i] = sr * (float) ((int) __ldg(urow + i) - 128);
        } else {
            const int W = c_fitq_W[code];
            const uint32_t* tbase = static_cast<const uint32_t*>(streams) +
                                    (size_t) tile_row * (size_t) kt_count * (size_t) W;
            for (int step_idx = tid; step_idx < (len >> 2); step_idx += nt) {
                const int col = base + (step_idx << 2);
                const int kt = col >> 4;
                const int sub = (col & 15) >> 2;
                const uint32_t w4 = decode_step_u8x4(code, tbase + (size_t) kt * (size_t) W, lr * 4 + sub);
                const int o = step_idx << 2;
                sm[o + 0] = (((float) (w4 & 255u) - centre) * unit) * sr;
                sm[o + 1] = (((float) ((w4 >> 8) & 255u) - centre) * unit) * sr;
                sm[o + 2] = (((float) ((w4 >> 16) & 255u) - centre) * unit) * sr;
                sm[o + 3] = (((float) ((w4 >> 24) & 255u) - centre) * unit) * sr;
            }
        }
        __syncthreads();
        if (rot_in > 1) fast_smem_fwht_blocks(sm, len, rot_in, tid, nt);
        for (int i = tid; i < len; i += nt) {
            float v = sm[i];
            if (rot_in > 1 && sin_bits) v *= dev_sign(sin_bits, base + i);
            dst[base + i] = __float2half_rn(v);
        }
        __syncthreads();
    }
}

__global__ void fitq_dequant_pass2_kernel(DqPtrBuf ptrs,
                                          int n_experts, int N, int K, bool is_down, bool interleave_gu) {
    const int bi = (int) blockIdx.z;
    if (bi >= n_experts) return;
    const uint8_t* blob = static_cast<const uint8_t*>(ptrs.blobs[bi]);
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int rot_out = is_down ? (int) hdr->rot_out_d : (int) hdr->rot_out_gu;
    if (rot_out <= 1) return;

    const int blk_rows = max(rot_out, 16);
    const int stride_bx = blk_rows >> 4;
    if ((int) blockIdx.x % stride_bx != 0) return;

    const int r0 = (int) blockIdx.x * 16;
    const int c0 = (int) blockIdx.y * 32;
    if (r0 >= N || c0 >= K) return;

    const uint32_t* sout_bits = (hdr->flags & (is_down ? 8u : 2u))
                                    ? reinterpret_cast<const uint32_t*>(blob + (is_down ? hdr->d_sout_off : hdr->gu_sout_off))
                                    : nullptr;
    __half* dst = reinterpret_cast<__half*>(ptrs.dsts[bi]);
    const int n_ff = N >> 1;

    __shared__ float sm[128][33];
    const int col = (int) threadIdx.x & 31;
    const int g = (int) threadIdx.x >> 5;
    const int c = c0 + col;
    if (c < K) {
        for (int i = g; i < rot_out; i += 4) {
            const int r = r0 + i;
            const int dst_r = interleave_gu ? ((r < n_ff) ? (2 * r) : (2 * (r - n_ff) + 1)) : r;
            sm[i][col] = __half2float(dst[(size_t) dst_r * (size_t) K + (size_t) c]);
        }
    }
    __syncthreads();

    if (c < K) {
        const float inv_sqrt = rsqrtf((float) rot_out);
        for (int len = 1, shift = 0; len < rot_out; len <<= 1, ++shift) {
            const int half = rot_out >> 1;
            const int mask = len - 1;
            for (int p = g; p < half; p += 4) {
                const int grp = p >> shift;
                const int j = p & mask;
                const int i0 = (grp << (shift + 1)) + j;
                const int i1 = i0 + len;
                const float a = sm[i0][col];
                const float b = sm[i1][col];
                sm[i0][col] = a + b;
                sm[i1][col] = a - b;
            }
            __syncthreads();
        }
        for (int i = g; i < rot_out; i += 4) {
            const int r = r0 + i;
            float v = sm[i][col] * inv_sqrt;
            if (sout_bits) v *= dev_sign(sout_bits, r);
            const int dst_r = interleave_gu ? ((r < n_ff) ? (2 * r) : (2 * (r - n_ff) + 1)) : r;
            dst[(size_t) dst_r * (size_t) K + (size_t) c] = __float2half_rn(v);
        }
    }
}

// ------------------------------------------------------------------------------------------
// Standalone single-matrix A8 GPU kernels (for unit/parity tests and dense FITQ layers)
// ------------------------------------------------------------------------------------------
__global__ void fitq_single_in_kernel(const float* __restrict__ x, int8_t* __restrict__ a_out,
                                      float* __restrict__ inv_s_out, int32_t* __restrict__ sum_a_out,
                                      int K, int rot_in, const uint32_t* __restrict__ sign_in, int nt) {
    const int t = (int) blockIdx.x;
    if (t >= nt) return;
    extern __shared__ float sm[];
    __shared__ float sm_red[16];
    __shared__ int32_t sm_sum[16];
    const int tid = (int) threadIdx.x, nthr = (int) blockDim.x;
    const float* xrow = x + (size_t) t * (size_t) K;
    int8_t* arow = a_out + (size_t) t * (size_t) K;

    if (K <= 4096) {
        for (int i = tid; i < K; i += nthr) {
            float v = xrow[i];
            if (rot_in > 1 && sign_in) v *= dev_sign(sign_in, i);
            sm[i] = v;
        }
        __syncthreads();
        if (rot_in > 1) fast_smem_fwht_blocks(sm, K, rot_in, tid, nthr);
        float lmax = 1e-8f;
        for (int i = tid; i < K; i += nthr) lmax = fmaxf(lmax, fabsf(sm[i]));
        const float amax = block_reduce_max(lmax, sm_red, tid, nthr);
        const float scale = 127.0f / amax;
        int32_t lsum = 0;
        for (int i = tid; i < K; i += nthr) {
            const int q = max(-127, min(127, __float2int_rn(sm[i] * scale)));
            arow[i] = (int8_t) q;
            lsum += q;
        }
        const int32_t total = block_reduce_sum_i32(lsum, sm_sum, tid, nthr);
        if (tid == 0) {
            inv_s_out[t] = amax / 127.0f;
            sum_a_out[t] = total;
        }
    }
}

__global__ void __launch_bounds__(128) fitq_single_matvec_kernel(
    int code, const void* __restrict__ streams, const uint16_t* __restrict__ srow, float unit,
    int N, int K, const int8_t* __restrict__ a_in, const float* __restrict__ inv_s_in,
    const int32_t* __restrict__ sum_a_in, int nt, float* __restrict__ y_out) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row_in_tile = lane >> 1;
    const int half_col = lane & 1;
    const int tile_row = (int) blockIdx.x * 4 + warp;
    const int row = tile_row * 16 + row_in_tile;
    if (row >= N) return;

    const float sr = __half2float(__ushort_as_half(__ldg(srow + row)));
    const int32_t c256 = c_fitq_c256[code];
    const float row_scale = unit * sr * (1.0f / 256.0f);
    const int kt_count = K >> 4;

    for (int t = 0; t < nt; ++t) {
        int32_t acc[1] = {0};
        const int8_t* a_t = a_in + (size_t) t * (size_t) K;
        dispatch_code_matvec<1, false>(code, streams, tile_row, row, kt_count, lane, row_in_tile, half_col, nullptr, a_t, K, acc);
        acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 1);
        if (half_col == 0) {
            const int64_t centered = 256LL * (int64_t) acc[0] - (int64_t) c256 * (int64_t) sum_a_in[t];
            y_out[(size_t) t * (size_t) N + (size_t) row] = (float) centered * inv_s_in[t] * row_scale;
        }
    }
}

__global__ void fitq_single_out_kernel(float* __restrict__ y, int N, int rot_out,
                                       const uint32_t* __restrict__ sign_out, int nt) {
    if (rot_out <= 1) return;
    const int t = (int) blockIdx.x;
    if (t >= nt) return;
    __shared__ float sm[128];
    const int tid = (int) threadIdx.x, nthr = (int) blockDim.x;
    float* row = y + (size_t) t * (size_t) N;
    for (int base = 0; base < N; base += rot_out) {
        for (int i = tid; i < rot_out; i += nthr) sm[i] = row[base + i];
        __syncthreads();
        block_fwht<true>(sm, rot_out, tid, nthr);
        for (int i = tid; i < rot_out; i += nthr) {
            float v = sm[i];
            if (sign_out) v *= dev_sign(sign_out, base + i);
            row[base + i] = v;
        }
        __syncthreads();
    }
}

constexpr size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

// ------------------------------------------------------------------------------------------
// FITQ-MMQ: Zero-Loss Rotation-Preserving INT8 Tensor Core Prefill (sm_86 mma.sync.m16n8k32)
// ------------------------------------------------------------------------------------------
constexpr int kFitqPrefillMaxGroup = 16;
struct FitqGroupBlobs {
    const uint8_t* blob[kFitqPrefillMaxGroup];
};

__device__ __forceinline__ int find_group_expert(const int32_t* __restrict__ bounds_dev, int n_experts, int abs_r) {
    int lo = 0, hi = n_experts - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (bounds_dev[mid] <= abs_r) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

template <int W_C, int STEP_BITS, int L>
__device__ __forceinline__ uint32_t tile_window_smem(const uint32_t* __restrict__ w, int t) {
    constexpr int B = W_C << 5;
    int s0 = (t + 1) * STEP_BITS - L;
    if (s0 < 0) s0 += B;
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const uint32_t w0 = w[j];
    const uint32_t w1 = w[(j + 1 == W_C) ? 0 : (j + 1)];
    uint32_t x = __funnelshift_l(w1, w0, off);
    return L == 24 ? (x >> 8) : x;
}

template <int CODE>
__device__ __forceinline__ uint32_t decode_step_u8x4_smem(const uint32_t* __restrict__ tile, int t) {
    const int ph = t & 3;
    if constexpr (CODE <= 2) {
        constexpr int kS = 8 + 2 * CODE;
        constexpr int W = 16 + 4 * CODE;
        const uint32_t x = tile_window_smem<W, kS, 32>(tile, t);
        const uint32_t r1 = x * c_syav_k[ph];
        const uint32_t y = r1 & 0x87878787u;
        return (y + (y << 4)) + r1;
    } else if constexpr (CODE == 3) {
        const uint32_t x = tile_window_smem<12, 6, 24>(tile, t);
        const uint32_t A = x * c_fitq_k0[ph];
        const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        const uint32_t f = (tile[12 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        return c + (f << 2);
    } else {
        const uint32_t x = tile_window_smem<16, 8, 32>(tile, t);
        const uint32_t A = x * c_fitq_k0[ph];
        const uint32_t B = x * c_fitq_k1[ph];
        const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
        const uint32_t* wf = tile + 16;
        if constexpr (CODE == 4) {
            const uint32_t f = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
            return c + (f << 2);
        } else if constexpr (CODE == 5) {
            const int g = t >> 3, s = t & 7;
            uint32_t f;
            if (s < 6) {
                const uint32_t u = wf[3 * g + (s >> 1)];
                f = (s & 1) ? ((u >> 3) & 0x07070707u) : (u & 0x07070707u);
            } else if (s == 6) {
                f = ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            } else {
                f = ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
            }
            return (c << 2) + ((f << 3) - f);
        } else {
            const uint32_t u = wf[t >> 1];
            const uint32_t f = (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
            return (c << 2) + (f << 1) + f;
        }
    }
}

template <bool X_F16>
__global__ void fitq_prefill_in_kernel(FitqGroupBlobs blobs, int n_experts,
                                       const int32_t* __restrict__ bounds_dev,
                                       const int32_t* __restrict__ tok_dev,
                                       const void* __restrict__ x_dev,
                                       int8_t* __restrict__ a_out,
                                       float* __restrict__ inv_s_out,
                                       int32_t* __restrict__ sum_a_out,
                                       int n_embd, int nr) {
    const int r = (int) blockIdx.x;
    if (r >= nr) return;
    const int b0 = bounds_dev[0];
    const int q = find_group_expert(bounds_dev, n_experts, b0 + r);
    const uint8_t* blob = blobs.blob[q];
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int rot = (int) hdr->rot_in_gu;
    const uint32_t* sbits = (hdr->flags & 1u) ? reinterpret_cast<const uint32_t*>(blob + hdr->gu_sin_off) : nullptr;
    const int tok = tok_dev[r];
    const int tid = (int) threadIdx.x;
    const int nt = (int) blockDim.x;

    extern __shared__ float sm[];
    __shared__ float sm_red[16];
    __shared__ int32_t sm_sum[16];
    int8_t* arow = a_out + (size_t) r * (size_t) n_embd;

    auto load_elem = [&](int idx) -> float {
        if constexpr (X_F16) {
            const uint16_t* xh = reinterpret_cast<const uint16_t*>(x_dev) + (size_t) tok * (size_t) n_embd;
            return __half2float(__ushort_as_half(__ldg(xh + idx)));
        } else {
            const float* xf = reinterpret_cast<const float*>(x_dev) + (size_t) tok * (size_t) n_embd;
            return __ldg(xf + idx);
        }
    };

    if (n_embd <= 4096) {
        if constexpr (!X_F16) {
            const float* xf = reinterpret_cast<const float*>(x_dev) + (size_t) tok * (size_t) n_embd;
            if ((n_embd & 3) == 0 && reinterpret_cast<uintptr_t>(xf) % 16 == 0) {
                const float4* x4 = reinterpret_cast<const float4*>(xf);
                const int n4 = n_embd >> 2;
                for (int i4 = tid; i4 < n4; i4 += nt) {
                    float4 v = x4[i4];
                    if (rot > 1 && sbits) {
                        const uint32_t sw = (__ldg(sbits + (i4 >> 3)) >> ((i4 & 7) << 2));
                        if (sw & 1u) v.x = -v.x;
                        if (sw & 2u) v.y = -v.y;
                        if (sw & 4u) v.z = -v.z;
                        if (sw & 8u) v.w = -v.w;
                    }
                    reinterpret_cast<float4*>(sm)[i4] = v;
                }
            } else {
                for (int i = tid; i < n_embd; i += nt) {
                    float v = xf[i];
                    if (rot > 1 && sbits) v *= dev_sign(sbits, i);
                    sm[i] = v;
                }
            }
        } else {
            for (int i = tid; i < n_embd; i += nt) {
                float v = load_elem(i);
                if (rot > 1 && sbits) v *= dev_sign(sbits, i);
                sm[i] = v;
            }
        }
        __syncthreads();
        if (rot > 1) fast_smem_fwht_blocks(sm, n_embd, rot, tid, nt);

        float lmax = 1e-8f;
        for (int i = tid; i < n_embd; i += nt) lmax = fmaxf(lmax, fabsf(sm[i]));
        const float amax = block_reduce_max(lmax, sm_red, tid, nt);
        const float scale = 127.0f / amax;
        int32_t lsum = 0;
        if ((n_embd & 3) == 0) {
            int32_t* a4 = reinterpret_cast<int32_t*>(arow);
            const int n4 = n_embd >> 2;
            for (int i4 = tid; i4 < n4; i4 += nt) {
                const float4 v = reinterpret_cast<const float4*>(sm)[i4];
                const int q0 = max(-127, min(127, __float2int_rn(v.x * scale)));
                const int q1 = max(-127, min(127, __float2int_rn(v.y * scale)));
                const int q2 = max(-127, min(127, __float2int_rn(v.z * scale)));
                const int q3 = max(-127, min(127, __float2int_rn(v.w * scale)));
                a4[i4] = (int32_t) pack_s8x4(q0, q1, q2, q3);
                lsum += q0 + q1 + q2 + q3;
            }
        } else {
            for (int i = tid; i < n_embd; i += nt) {
                const int q = max(-127, min(127, __float2int_rn(sm[i] * scale)));
                arow[i] = (int8_t) q;
                lsum += q;
            }
        }
        const int32_t total_sum = block_reduce_sum_i32(lsum, sm_sum, tid, nt);
        if (tid == 0) {
            inv_s_out[r] = amax / 127.0f;
            sum_a_out[r] = total_sum;
        }
    } else {
        float lmax = 1e-8f;
        const int rb = max(rot, 256);
        for (int base = 0; base < n_embd; base += rb) {
            const int len = min(rb, n_embd - base);
            for (int i = tid; i < len; i += nt) {
                float v = load_elem(base + i);
                if (rot > 1 && sbits) v *= dev_sign(sbits, base + i);
                sm[i] = v;
            }
            __syncthreads();
            if (rot > 1) fast_smem_fwht_blocks(sm, len, rot, tid, nt);
            for (int i = tid; i < len; i += nt) lmax = fmaxf(lmax, fabsf(sm[i]));
            __syncthreads();
        }
        const float amax = block_reduce_max(lmax, sm_red, tid, nt);
        const float scale = 127.0f / amax;
        int32_t lsum = 0;
        for (int base = 0; base < n_embd; base += rb) {
            const int len = min(rb, n_embd - base);
            for (int i = tid; i < len; i += nt) {
                float v = load_elem(base + i);
                if (rot > 1 && sbits) v *= dev_sign(sbits, base + i);
                sm[i] = v;
            }
            __syncthreads();
            if (rot > 1) fast_smem_fwht_blocks(sm, len, rot, tid, nt);
            for (int i = tid; i < len; i += nt) {
                const int q = max(-127, min(127, __float2int_rn(sm[i] * scale)));
                arow[base + i] = (int8_t) q;
                lsum += q;
            }
            __syncthreads();
        }
        const int32_t total_sum = block_reduce_sum_i32(lsum, sm_sum, tid, nt);
        if (tid == 0) {
            inv_s_out[r] = amax / 127.0f;
            sum_a_out[r] = total_sum;
        }
    }
}

template <int CODE, int BN>
__device__ __forceinline__ void fitq_mmq_kloop(
    const void* __restrict__ streams,
    const int8_t* __restrict__ a_base,
    int N, int K, int ne, int n0, int r_warp0,
    int warp, int lane,
    uint32_t (&sm_b)[2][BN][12],
    uint32_t (&sm_tile)[4][2][48],
    int32_t (&acc)[BN / 8][4]) {
    const int tid = (int) threadIdx.x;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int kt_count = K >> 4;
    const int b_tok = tid >> 1;
    const int b_half = tid & 1;
    const int tr = r_warp0 >> 4;
    const bool row_valid = r_warp0 < N;

    auto load_b = [&](int kt_step) -> uint4 {
        if constexpr (BN == 32) {
            if (tid >= 64) return make_uint4(0u, 0u, 0u, 0u);
        }
        if ((n0 + b_tok) < ne && (kt_step + b_half) < kt_count) {
            const uint4* src = reinterpret_cast<const uint4*>(
                a_base + (size_t) (n0 + b_tok) * (size_t) K + (size_t) (kt_step + b_half) * 16u);
            return __ldg(src);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_b = [&](int buf, uint4 v) {
        if constexpr (BN == 32) {
            if (tid >= 64) return;
        }
        *reinterpret_cast<uint4*>(&sm_b[buf][b_tok][b_half * 4]) = v;
    };

    int cur = 0;
    store_b(cur, load_b(0));
    __syncthreads();

    const int k_words = K >> 2;
    const int t_lo = (gid << 2) | tig;
    const int t_hi = ((gid + 8) << 2) | tig;

    for (int kt = 0; kt < kt_count; kt += 2) {
        uint4 next_b{};
        if (kt + 2 < kt_count) next_b = load_b(kt + 2);

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (row_valid) {
            if constexpr (CODE == 7) {
                const uint32_t* u32 = reinterpret_cast<const uint32_t*>(streams);
                const int kw0 = kt * 4 + tig;
                const int r0 = r_warp0 + gid;
                const int r1 = r0 + 8;
                a0 = __ldg(u32 + (size_t) r0 * (size_t) k_words + (size_t) kw0);
                a1 = __ldg(u32 + (size_t) r1 * (size_t) k_words + (size_t) kw0);
                if (kt + 1 < kt_count) {
                    const int kw1 = (kt + 1) * 4 + tig;
                    a2 = __ldg(u32 + (size_t) r0 * (size_t) k_words + (size_t) kw1);
                    a3 = __ldg(u32 + (size_t) r1 * (size_t) k_words + (size_t) kw1);
                }
            } else {
                constexpr int W = (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24 :
                                  (CODE == 3) ? 28 : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
                const uint32_t* tw0 = static_cast<const uint32_t*>(streams) +
                                      ((size_t) tr * (size_t) kt_count + (size_t) kt) * (size_t) W;
                if (lane < W) sm_tile[warp][0][lane] = __ldg(tw0 + lane);
                if constexpr (W > 32) {
                    if (lane + 32 < W) sm_tile[warp][0][lane + 32] = __ldg(tw0 + lane + 32);
                }
                if (kt + 1 < kt_count) {
                    const uint32_t* tw1 = tw0 + W;
                    if (lane < W) sm_tile[warp][1][lane] = __ldg(tw1 + lane);
                    if constexpr (W > 32) {
                        if (lane + 32 < W) sm_tile[warp][1][lane + 32] = __ldg(tw1 + lane + 32);
                    }
                }
                __syncwarp();
                a0 = decode_step_u8x4_smem<CODE>(sm_tile[warp][0], t_lo);
                a1 = decode_step_u8x4_smem<CODE>(sm_tile[warp][0], t_hi);
                if (kt + 1 < kt_count) {
                    a2 = decode_step_u8x4_smem<CODE>(sm_tile[warp][1], t_lo);
                    a3 = decode_step_u8x4_smem<CODE>(sm_tile[warp][1], t_hi);
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < BN / 8; ++nt) {
            const uint32_t b0 = sm_b[cur][nt * 8 + gid][tig];
            const uint32_t b1 = sm_b[cur][nt * 8 + gid][4 + tig];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(acc[nt][0]), "+r"(acc[nt][1]), "+r"(acc[nt][2]), "+r"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        if (kt + 2 < kt_count) {
            store_b(cur ^ 1, next_b);
            __syncthreads();
            cur ^= 1;
        }
    }
}

template <bool IS_DOWN, int BN>
__global__ void __launch_bounds__(128, 4) fitq_mmq_gemm_kernel(
    FitqGroupBlobs blobs,
    const int32_t* __restrict__ bounds_dev,
    const int8_t* __restrict__ a_in,
    const float* __restrict__ inv_s_in,
    const int32_t* __restrict__ sum_a_in,
    float* __restrict__ y_out,
    int N, int K) {
    const int q = (int) blockIdx.z;
    const int row0_q = bounds_dev[q] - bounds_dev[0];
    const int ne = bounds_dev[q + 1] - bounds_dev[q];
    const int n0 = (int) blockIdx.y * BN;
    if (n0 >= ne) return;

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int r_warp0 = (int) blockIdx.x * 64 + warp * 16;

    const uint8_t* blob = blobs.blob[q];
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int code = IS_DOWN ? (int) hdr->d_code : (int) hdr->gu_code;
    const float unit = IS_DOWN ? hdr->unit_d : hdr->unit_gu;
    const uint16_t* srow = reinterpret_cast<const uint16_t*>(blob + (IS_DOWN ? hdr->d_srow_off : hdr->gu_srow_off));
    const void* streams = blob + (IS_DOWN ? hdr->d_streams_off : hdr->gu_streams_off);

    __shared__ uint32_t sm_b[2][BN][12];
    __shared__ uint32_t sm_tile[4][2][48];

    int32_t acc[BN / 8][4];
#pragma unroll
    for (int nt = 0; nt < BN / 8; ++nt) {
        acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0;
    }

    const int8_t* a_base = a_in + (size_t) row0_q * (size_t) K;
    switch (code) {
        case 6: fitq_mmq_kloop<6, BN>(streams, a_base, N, K, ne, n0, r_warp0, warp, lane, sm_b, sm_tile, acc); break;
        case 5: fitq_mmq_kloop<5, BN>(streams, a_base, N, K, ne, n0, r_warp0, warp, lane, sm_b, sm_tile, acc); break;
        case 4: fitq_mmq_kloop<4, BN>(streams, a_base, N, K, ne, n0, r_warp0, warp, lane, sm_b, sm_tile, acc); break;
        case 3: fitq_mmq_kloop<3, BN>(streams, a_base, N, K, ne, n0, r_warp0, warp, lane, sm_b, sm_tile, acc); break;
        case 2: fitq_mmq_kloop<2, BN>(streams, a_base, N, K, ne, n0, r_warp0, warp, lane, sm_b, sm_tile, acc); break;
        case 1: fitq_mmq_kloop<1, BN>(streams, a_base, N, K, ne, n0, r_warp0, warp, lane, sm_b, sm_tile, acc); break;
        case 0: fitq_mmq_kloop<0, BN>(streams, a_base, N, K, ne, n0, r_warp0, warp, lane, sm_b, sm_tile, acc); break;
        default: fitq_mmq_kloop<7, BN>(streams, a_base, N, K, ne, n0, r_warp0, warp, lane, sm_b, sm_tile, acc); break;
    }

    if (r_warp0 >= N) return;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int row_lo = r_warp0 + gid;
    const int row_hi = row_lo + 8;
    const float rs_lo = row_lo < N ? unit * __half2float(__ushort_as_half(__ldg(srow + row_lo))) * (1.0f / 256.0f) : 0.0f;
    const float rs_hi = row_hi < N ? unit * __half2float(__ushort_as_half(__ldg(srow + row_hi))) * (1.0f / 256.0f) : 0.0f;
    const int64_t c256 = (int64_t) c_fitq_c256[code];

#pragma unroll
    for (int nt = 0; nt < BN / 8; ++nt) {
        const int col0 = n0 + nt * 8 + tig * 2;
        if (col0 < ne) {
            const int g0 = row0_q + col0;
            const float inv0 = inv_s_in[g0];
            const int64_t csa0 = c256 * (int64_t) sum_a_in[g0];
            float* dst0 = y_out + (size_t) g0 * (size_t) N;
            if (row_lo < N) dst0[row_lo] = (float) (256LL * (int64_t) acc[nt][0] - csa0) * inv0 * rs_lo;
            if (row_hi < N) dst0[row_hi] = (float) (256LL * (int64_t) acc[nt][2] - csa0) * inv0 * rs_hi;
        }
        const int col1 = col0 + 1;
        if (col1 < ne) {
            const int g1 = row0_q + col1;
            const float inv1 = inv_s_in[g1];
            const int64_t csa1 = c256 * (int64_t) sum_a_in[g1];
            float* dst1 = y_out + (size_t) g1 * (size_t) N;
            if (row_lo < N) dst1[row_lo] = (float) (256LL * (int64_t) acc[nt][1] - csa1) * inv1 * rs_lo;
            if (row_hi < N) dst1[row_hi] = (float) (256LL * (int64_t) acc[nt][3] - csa1) * inv1 * rs_hi;
        }
    }
}

// ------------------------------------------------------------------------------------------
// 2nd-Gen FITQ-MMQ Kernels:
//   1. fitq_mmq_gu_64x128_kernel (BM=64, BN=128, 8 warps): collaborative kt/kt+1 branchless decode
//   2. fitq_mmq_down_128x64_fused_kernel (BM=128, BN=64, 8 warps): fused rot_out_d^-1 epilogue
// ------------------------------------------------------------------------------------------
template <int CODE>
__device__ __forceinline__ void fitq_mmq_kloop_64x128(
    const void* __restrict__ streams,
    const int8_t* __restrict__ a_base,
    int N, int K, int ne, int n0, int r_warp0,
    int mw, int nw, int lane,
    uint32_t (&sm_b)[2][128][12],
    uint32_t (&sm_a)[4][2][16][5],
    int32_t (&acc)[8][4]) {
    const int tid = (int) threadIdx.x;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int kt_count = K >> 4;
    const int b_tok = tid >> 1;
    const int b_half = tid & 1;
    const int tr = r_warp0 >> 4;
    const bool row_valid = r_warp0 < N;
    const int k_words = K >> 2;

    auto load_b = [&](int kt_step) -> uint4 {
        if ((n0 + b_tok) < ne && (kt_step + b_half) < kt_count) {
            return __ldg(reinterpret_cast<const uint4*>(
                a_base + (size_t) (n0 + b_tok) * (size_t) K + (size_t) (kt_step + b_half) * 16u));
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    int cur = 0;
    *reinterpret_cast<uint4*>(&sm_b[cur][b_tok][b_half * 4]) = load_b(0);
    __syncthreads();

    const int d_row = lane >> 1;
    const int d_hc = lane & 1;

    for (int kt = 0; kt < kt_count; kt += 2) {
        uint4 next_b{};
        if (kt + 2 < kt_count) next_b = load_b(kt + 2);

        const int kt_mine = kt + nw;
        uint32_t q0 = 0u, q1 = 0u;
        if (row_valid && kt_mine < kt_count) {
            if constexpr (CODE == 7) {
                const uint32_t* u32 = reinterpret_cast<const uint32_t*>(streams);
                const int kw = kt_mine * 4 + d_hc * 2;
                const uint32_t* rp = u32 + (size_t) (r_warp0 + d_row) * (size_t) k_words + (size_t) kw;
                q0 = __ldg(rp);
                q1 = __ldg(rp + 1);
            } else {
                constexpr int W = (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24 :
                                  (CODE == 3) ? 28 : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
                const uint32_t* tw = static_cast<const uint32_t*>(streams) +
                                     ((size_t) tr * (size_t) kt_count + (size_t) kt_mine) * (size_t) W;
                const TileReg<CODE> tr_reg = load_tile_ldg<CODE>(tw, lane);
                decode_tile_reg_u8x4<CODE>(tr_reg, lane, d_row, d_hc, q0, q1);
            }
        }
        sm_a[mw][nw][d_row][d_hc * 2 + 0] = q0;
        sm_a[mw][nw][d_row][d_hc * 2 + 1] = q1;
        __syncthreads();

        const uint32_t a0 = sm_a[mw][0][gid][tig];
        const uint32_t a1 = sm_a[mw][0][gid + 8][tig];
        const uint32_t a2 = sm_a[mw][1][gid][tig];
        const uint32_t a3 = sm_a[mw][1][gid + 8][tig];
        const int tok_off = nw * 64 + gid;

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint32_t b0 = sm_b[cur][tok_off + nt * 8][tig];
            const uint32_t b1 = sm_b[cur][tok_off + nt * 8][4 + tig];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(acc[nt][0]), "+r"(acc[nt][1]), "+r"(acc[nt][2]), "+r"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        if (kt + 2 < kt_count) {
            *reinterpret_cast<uint4*>(&sm_b[cur ^ 1][b_tok][b_half * 4]) = next_b;
            __syncthreads();
            cur ^= 1;
        }
    }
}

__global__ void __launch_bounds__(256, 2) fitq_mmq_gu_64x128_kernel(
    FitqGroupBlobs blobs,
    const int32_t* __restrict__ bounds_dev,
    const int8_t* __restrict__ a_in,
    const float* __restrict__ inv_s_in,
    const int32_t* __restrict__ sum_a_in,
    float* __restrict__ y_out,
    int N, int K) {
    const int q = (int) blockIdx.z;
    const int row0_q = bounds_dev[q] - bounds_dev[0];
    const int ne = bounds_dev[q + 1] - bounds_dev[q];
    const int n0 = (int) blockIdx.y * 128;
    if (n0 >= ne) return;

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int mw = warp >> 1;
    const int nw = warp & 1;
    const int r_warp0 = (int) blockIdx.x * 64 + mw * 16;
    const int n_warp0 = n0 + nw * 64;

    const uint8_t* blob = blobs.blob[q];
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int code = (int) hdr->gu_code;
    const float unit = hdr->unit_gu;
    const uint16_t* srow = reinterpret_cast<const uint16_t*>(blob + hdr->gu_srow_off);
    const void* streams = blob + hdr->gu_streams_off;

    __shared__ uint32_t sm_b[2][128][12];
    __shared__ uint32_t sm_a[4][2][16][5];

    int32_t acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0;
    }

    const int8_t* a_base = a_in + (size_t) row0_q * (size_t) K;
    switch (code) {
        case 6: fitq_mmq_kloop_64x128<6>(streams, a_base, N, K, ne, n0, r_warp0, mw, nw, lane, sm_b, sm_a, acc); break;
        case 5: fitq_mmq_kloop_64x128<5>(streams, a_base, N, K, ne, n0, r_warp0, mw, nw, lane, sm_b, sm_a, acc); break;
        case 4: fitq_mmq_kloop_64x128<4>(streams, a_base, N, K, ne, n0, r_warp0, mw, nw, lane, sm_b, sm_a, acc); break;
        case 3: fitq_mmq_kloop_64x128<3>(streams, a_base, N, K, ne, n0, r_warp0, mw, nw, lane, sm_b, sm_a, acc); break;
        case 2: fitq_mmq_kloop_64x128<2>(streams, a_base, N, K, ne, n0, r_warp0, mw, nw, lane, sm_b, sm_a, acc); break;
        case 1: fitq_mmq_kloop_64x128<1>(streams, a_base, N, K, ne, n0, r_warp0, mw, nw, lane, sm_b, sm_a, acc); break;
        case 0: fitq_mmq_kloop_64x128<0>(streams, a_base, N, K, ne, n0, r_warp0, mw, nw, lane, sm_b, sm_a, acc); break;
        default: fitq_mmq_kloop_64x128<7>(streams, a_base, N, K, ne, n0, r_warp0, mw, nw, lane, sm_b, sm_a, acc); break;
    }

    if (r_warp0 >= N) return;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int row_lo = r_warp0 + gid;
    const int row_hi = row_lo + 8;
    const float rs_lo = row_lo < N ? unit * __half2float(__ushort_as_half(__ldg(srow + row_lo))) * (1.0f / 256.0f) : 0.0f;
    const float rs_hi = row_hi < N ? unit * __half2float(__ushort_as_half(__ldg(srow + row_hi))) * (1.0f / 256.0f) : 0.0f;
    const int64_t c256 = (int64_t) c_fitq_c256[code];

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col0 = n_warp0 + nt * 8 + tig * 2;
        if (col0 < ne) {
            const int g0 = row0_q + col0;
            const float inv0 = inv_s_in[g0];
            const int64_t csa0 = c256 * (int64_t) sum_a_in[g0];
            float* dst0 = y_out + (size_t) g0 * (size_t) N;
            if (row_lo < N) dst0[row_lo] = (float) (256LL * (int64_t) acc[nt][0] - csa0) * inv0 * rs_lo;
            if (row_hi < N) dst0[row_hi] = (float) (256LL * (int64_t) acc[nt][2] - csa0) * inv0 * rs_hi;
        }
        const int col1 = col0 + 1;
        if (col1 < ne) {
            const int g1 = row0_q + col1;
            const float inv1 = inv_s_in[g1];
            const int64_t csa1 = c256 * (int64_t) sum_a_in[g1];
            float* dst1 = y_out + (size_t) g1 * (size_t) N;
            if (row_lo < N) dst1[row_lo] = (float) (256LL * (int64_t) acc[nt][1] - csa1) * inv1 * rs_lo;
            if (row_hi < N) dst1[row_hi] = (float) (256LL * (int64_t) acc[nt][3] - csa1) * inv1 * rs_hi;
        }
    }
}

template <int CODE>
__device__ __forceinline__ void fitq_mmq_kloop_down_128x64(
    const void* __restrict__ streams,
    const int8_t* __restrict__ a_base,
    int K, int ne, int n0, int r_warp0,
    int warp, int lane,
    uint32_t (&sm_b)[2][64][12],
    uint32_t (&sm_a)[8][16][5],
    int32_t (&acc)[8][4]) {
    const int tid = (int) threadIdx.x;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int kt_count = K >> 4;
    const int b_tok = tid >> 1;
    const int b_half = tid & 1;
    const int tr = r_warp0 >> 4;
    const int k_words = K >> 2;
    const int d_row = lane >> 1;
    const int d_hc = lane & 1;

    auto load_b = [&](int kt_step) -> uint4 {
        if (tid < 128 && (n0 + b_tok) < ne && (kt_step + b_half) < kt_count) {
            return __ldg(reinterpret_cast<const uint4*>(
                a_base + (size_t) (n0 + b_tok) * (size_t) K + (size_t) (kt_step + b_half) * 16u));
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    int cur = 0;
    if (tid < 128) *reinterpret_cast<uint4*>(&sm_b[cur][b_tok][b_half * 4]) = load_b(0);
    __syncthreads();

    for (int kt = 0; kt < kt_count; kt += 2) {
        uint4 next_b{};
        if (kt + 2 < kt_count) next_b = load_b(kt + 2);

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if constexpr (CODE == 7) {
            const uint32_t* u32 = reinterpret_cast<const uint32_t*>(streams);
            const int kw0 = kt * 4 + tig;
            const int r0 = r_warp0 + gid;
            const int r1 = r0 + 8;
            a0 = __ldg(u32 + (size_t) r0 * (size_t) k_words + (size_t) kw0);
            a1 = __ldg(u32 + (size_t) r1 * (size_t) k_words + (size_t) kw0);
            if (kt + 1 < kt_count) {
                const int kw1 = (kt + 1) * 4 + tig;
                a2 = __ldg(u32 + (size_t) r0 * (size_t) k_words + (size_t) kw1);
                a3 = __ldg(u32 + (size_t) r1 * (size_t) k_words + (size_t) kw1);
            }
        } else {
            constexpr int W = (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24 :
                              (CODE == 3) ? 28 : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
            const uint32_t* tw0 = static_cast<const uint32_t*>(streams) +
                                  ((size_t) tr * (size_t) kt_count + (size_t) kt) * (size_t) W;
            {
                const TileReg<CODE> tr0 = load_tile_ldg<CODE>(tw0, lane);
                uint32_t q0, q1;
                decode_tile_reg_u8x4<CODE>(tr0, lane, d_row, d_hc, q0, q1);
                sm_a[warp][d_row][d_hc * 2 + 0] = q0;
                sm_a[warp][d_row][d_hc * 2 + 1] = q1;
                __syncwarp();
                a0 = sm_a[warp][gid][tig];
                a1 = sm_a[warp][gid + 8][tig];
            }
            if (kt + 1 < kt_count) {
                __syncwarp();
                const TileReg<CODE> tr1 = load_tile_ldg<CODE>(tw0 + W, lane);
                uint32_t q0, q1;
                decode_tile_reg_u8x4<CODE>(tr1, lane, d_row, d_hc, q0, q1);
                sm_a[warp][d_row][d_hc * 2 + 0] = q0;
                sm_a[warp][d_row][d_hc * 2 + 1] = q1;
                __syncwarp();
                a2 = sm_a[warp][gid][tig];
                a3 = sm_a[warp][gid + 8][tig];
            }
        }

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint32_t b0 = sm_b[cur][nt * 8 + gid][tig];
            const uint32_t b1 = sm_b[cur][nt * 8 + gid][4 + tig];
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(acc[nt][0]), "+r"(acc[nt][1]), "+r"(acc[nt][2]), "+r"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        if (kt + 2 < kt_count) {
            if (tid < 128) *reinterpret_cast<uint4*>(&sm_b[cur ^ 1][b_tok][b_half * 4]) = next_b;
            __syncthreads();
            cur ^= 1;
        }
    }
}

__global__ void __launch_bounds__(256, 2) fitq_mmq_down_128x64_fused_kernel(
    FitqGroupBlobs blobs,
    const int32_t* __restrict__ bounds_dev,
    const int8_t* __restrict__ a_in,
    const float* __restrict__ inv_s_in,
    const int32_t* __restrict__ sum_a_in,
    float* __restrict__ dm_out,
    int N, int K) {
    const int q = (int) blockIdx.z;
    const int row0_q = bounds_dev[q] - bounds_dev[0];
    const int ne = bounds_dev[q + 1] - bounds_dev[q];
    const int n0 = (int) blockIdx.y * 64;
    if (n0 >= ne) return;

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int block_row0 = (int) blockIdx.x * 128;
    const int r_warp0 = block_row0 + warp * 16;

    const uint8_t* blob = blobs.blob[q];
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int code = (int) hdr->d_code;
    const int rot_out = (int) hdr->rot_out_d;
    const float unit = hdr->unit_d;
    const uint16_t* srow = reinterpret_cast<const uint16_t*>(blob + hdr->d_srow_off);
    const uint32_t* d_sout = (hdr->flags & 8u) ? reinterpret_cast<const uint32_t*>(blob + hdr->d_sout_off) : nullptr;
    const void* streams = blob + hdr->d_streams_off;

    __shared__ union {
        uint32_t b[2][64][12];
        float ep[16][128];
    } sm;
    __shared__ uint32_t sm_a[8][16][5];

    int32_t acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0;
    }

    const int8_t* a_base = a_in + (size_t) row0_q * (size_t) K;
    switch (code) {
        case 6: fitq_mmq_kloop_down_128x64<6>(streams, a_base, K, ne, n0, r_warp0, warp, lane, sm.b, sm_a, acc); break;
        case 5: fitq_mmq_kloop_down_128x64<5>(streams, a_base, K, ne, n0, r_warp0, warp, lane, sm.b, sm_a, acc); break;
        case 4: fitq_mmq_kloop_down_128x64<4>(streams, a_base, K, ne, n0, r_warp0, warp, lane, sm.b, sm_a, acc); break;
        case 3: fitq_mmq_kloop_down_128x64<3>(streams, a_base, K, ne, n0, r_warp0, warp, lane, sm.b, sm_a, acc); break;
        case 2: fitq_mmq_kloop_down_128x64<2>(streams, a_base, K, ne, n0, r_warp0, warp, lane, sm.b, sm_a, acc); break;
        case 1: fitq_mmq_kloop_down_128x64<1>(streams, a_base, K, ne, n0, r_warp0, warp, lane, sm.b, sm_a, acc); break;
        case 0: fitq_mmq_kloop_down_128x64<0>(streams, a_base, K, ne, n0, r_warp0, warp, lane, sm.b, sm_a, acc); break;
        default: fitq_mmq_kloop_down_128x64<7>(streams, a_base, K, ne, n0, r_warp0, warp, lane, sm.b, sm_a, acc); break;
    }
    __syncthreads();

    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int local_lo = warp * 16 + gid;
    const int local_hi = local_lo + 8;
    const float rs_lo = unit * __half2float(__ushort_as_half(__ldg(srow + block_row0 + local_lo))) * (1.0f / 256.0f);
    const float rs_hi = unit * __half2float(__ushort_as_half(__ldg(srow + block_row0 + local_hi))) * (1.0f / 256.0f);
    const int64_t c256 = (int64_t) c_fitq_c256[code];

    for (int nt0 = 0; nt0 < 8; nt0 += 2) {
        const int n_base = n0 + nt0 * 8;
        if (n_base >= ne) break;
#pragma unroll
        for (int dnt = 0; dnt < 2; ++dnt) {
            const int nt = nt0 + dnt;
            const int tl0 = dnt * 8 + tig * 2;
            if (n_base + tl0 < ne) {
                const int g0 = row0_q + n_base + tl0;
                const float inv0 = inv_s_in[g0];
                const int64_t csa0 = c256 * (int64_t) sum_a_in[g0];
                sm.ep[tl0][local_lo] = (float) (256LL * (int64_t) acc[nt][0] - csa0) * inv0 * rs_lo;
                sm.ep[tl0][local_hi] = (float) (256LL * (int64_t) acc[nt][2] - csa0) * inv0 * rs_hi;
            }
            const int tl1 = tl0 + 1;
            if (n_base + tl1 < ne) {
                const int g1 = row0_q + n_base + tl1;
                const float inv1 = inv_s_in[g1];
                const int64_t csa1 = c256 * (int64_t) sum_a_in[g1];
                sm.ep[tl1][local_lo] = (float) (256LL * (int64_t) acc[nt][1] - csa1) * inv1 * rs_lo;
                sm.ep[tl1][local_hi] = (float) (256LL * (int64_t) acc[nt][3] - csa1) * inv1 * rs_hi;
            }
        }
        __syncthreads();

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tl = warp + pass * 8;
            if (n_base + tl < ne) {
                float v0 = sm.ep[tl][0 + lane];
                float v1 = sm.ep[tl][32 + lane];
                float v2 = sm.ep[tl][64 + lane];
                float v3 = sm.ep[tl][96 + lane];
                if (rot_out > 1) {
                    warp_fwht_128_reg<true>(v0, v1, v2, v3, rot_out, lane);
                    if (d_sout) {
                        v0 *= dev_sign(d_sout, block_row0 + 0 + lane);
                        v1 *= dev_sign(d_sout, block_row0 + 32 + lane);
                        v2 *= dev_sign(d_sout, block_row0 + 64 + lane);
                        v3 *= dev_sign(d_sout, block_row0 + 96 + lane);
                    }
                }
                float* dst = dm_out + (size_t) (row0_q + n_base + tl) * (size_t) N + (size_t) block_row0;
                dst[0 + lane] = v0;
                dst[32 + lane] = v1;
                dst[64 + lane] = v2;
                dst[96 + lane] = v3;
            }
        }
        __syncthreads();
    }
}

__global__ void fitq_prefill_mid_kernel(FitqGroupBlobs blobs, int n_experts,
                                        const int32_t* __restrict__ bounds_dev,
                                        const float* __restrict__ gu_rot,
                                        int8_t* __restrict__ h_a_out,
                                        float* __restrict__ h_inv_s_out,
                                        int32_t* __restrict__ h_sum_a_out,
                                        int n_ff, int nr,
                                        float swiglu_limit, float gate_softcap, float up_softcap, bool gelu) {
    const int e = (int) blockIdx.x;
    if (e >= nr) return;
    const int q = find_group_expert(bounds_dev, n_experts, bounds_dev[0] + e);
    const uint8_t* blob = blobs.blob[q];
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int rot_out = (int) hdr->rot_out_gu;
    const int rot_in = (int) hdr->rot_in_d;
    const uint32_t* gu_sout = (hdr->flags & 2u) ? reinterpret_cast<const uint32_t*>(blob + hdr->gu_sout_off) : nullptr;
    const uint32_t* d_sin = (hdr->flags & 4u) ? reinterpret_cast<const uint32_t*>(blob + hdr->d_sin_off) : nullptr;

    extern __shared__ float sm[];
    __shared__ float sm_red[16];
    __shared__ int32_t sm_sum[16];

    const float* g_in = gu_rot + (size_t) e * (size_t) (2 * n_ff);
    const float* u_in = g_in + n_ff;
    int8_t* h_arow = h_a_out + (size_t) e * (size_t) n_ff;

    const int tid = (int) threadIdx.x;
    const int nt = (int) blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nt >> 5;

    if (n_ff <= 4096) {
        if ((n_ff & 127) == 0 && (nt & 31) == 0) {
            const int nchunks = n_ff >> 7;
            for (int c = warp; c < nchunks; c += nwarps) {
                const int base = c << 7;
                float g0 = g_in[base + 0 + lane], g1 = g_in[base + 32 + lane];
                float g2 = g_in[base + 64 + lane], g3 = g_in[base + 96 + lane];
                float u0 = u_in[base + 0 + lane], u1 = u_in[base + 32 + lane];
                float u2 = u_in[base + 64 + lane], u3 = u_in[base + 96 + lane];
                if (rot_out > 1) {
                    warp_fwht_128_reg<true>(g0, g1, g2, g3, rot_out, lane);
                    warp_fwht_128_reg<true>(u0, u1, u2, u3, rot_out, lane);
                    if (gu_sout) {
                        g0 *= dev_sign(gu_sout, base + 0 + lane);
                        g1 *= dev_sign(gu_sout, base + 32 + lane);
                        g2 *= dev_sign(gu_sout, base + 64 + lane);
                        g3 *= dev_sign(gu_sout, base + 96 + lane);
                        u0 *= dev_sign(gu_sout, n_ff + base + 0 + lane);
                        u1 *= dev_sign(gu_sout, n_ff + base + 32 + lane);
                        u2 *= dev_sign(gu_sout, n_ff + base + 64 + lane);
                        u3 *= dev_sign(gu_sout, n_ff + base + 96 + lane);
                    }
                }
                float h0 = apply_glu(g0, u0, swiglu_limit, gate_softcap, up_softcap, gelu);
                float h1 = apply_glu(g1, u1, swiglu_limit, gate_softcap, up_softcap, gelu);
                float h2 = apply_glu(g2, u2, swiglu_limit, gate_softcap, up_softcap, gelu);
                float h3 = apply_glu(g3, u3, swiglu_limit, gate_softcap, up_softcap, gelu);
                if (rot_in > 1 && d_sin) {
                    h0 *= dev_sign(d_sin, base + 0 + lane);
                    h1 *= dev_sign(d_sin, base + 32 + lane);
                    h2 *= dev_sign(d_sin, base + 64 + lane);
                    h3 *= dev_sign(d_sin, base + 96 + lane);
                }
                sm[base + 0 + lane] = h0;
                sm[base + 32 + lane] = h1;
                sm[base + 64 + lane] = h2;
                sm[base + 96 + lane] = h3;
            }
            __syncthreads();
        } else {
            const int h_cap = min(n_ff, 4096);
            float* sm_g = sm + h_cap;
            float* sm_u = sm_g + 128;
            const int step_b = max(rot_out, 128);
            for (int base = 0; base < n_ff; base += step_b) {
                const int len = min(step_b, n_ff - base);
                for (int i = tid; i < len; i += nt) {
                    sm_g[i] = g_in[base + i];
                    sm_u[i] = u_in[base + i];
                }
                __syncthreads();
                if (rot_out > 1) {
                    for (int b0 = 0; b0 < len; b0 += rot_out) {
                        block_fwht<true>(sm_g + b0, rot_out, tid, nt);
                        block_fwht<true>(sm_u + b0, rot_out, tid, nt);
                    }
                }
                for (int i = tid; i < len; i += nt) {
                    float gv = sm_g[i], uv = sm_u[i];
                    if (rot_out > 1 && gu_sout) {
                        gv *= dev_sign(gu_sout, base + i);
                        uv *= dev_sign(gu_sout, n_ff + base + i);
                    }
                    float hv = apply_glu(gv, uv, swiglu_limit, gate_softcap, up_softcap, gelu);
                    if (rot_in > 1 && d_sin) hv *= dev_sign(d_sin, base + i);
                    sm[base + i] = hv;
                }
                __syncthreads();
            }
        }
        if (rot_in > 1) fast_smem_fwht_blocks(sm, n_ff, rot_in, tid, nt);

        float lmax = 1e-8f;
        for (int i = tid; i < n_ff; i += nt) lmax = fmaxf(lmax, fabsf(sm[i]));
        const float amax = block_reduce_max(lmax, sm_red, tid, nt);
        const float scale = 127.0f / amax;
        int32_t lsum = 0;
        if ((n_ff & 3) == 0) {
            int32_t* ha4 = reinterpret_cast<int32_t*>(h_arow);
            const int n4 = n_ff >> 2;
            for (int i4 = tid; i4 < n4; i4 += nt) {
                const float4 v = reinterpret_cast<const float4*>(sm)[i4];
                const int q0 = max(-127, min(127, __float2int_rn(v.x * scale)));
                const int q1 = max(-127, min(127, __float2int_rn(v.y * scale)));
                const int q2 = max(-127, min(127, __float2int_rn(v.z * scale)));
                const int q3 = max(-127, min(127, __float2int_rn(v.w * scale)));
                ha4[i4] = (int32_t) pack_s8x4(q0, q1, q2, q3);
                lsum += q0 + q1 + q2 + q3;
            }
        } else {
            for (int i = tid; i < n_ff; i += nt) {
                const int q = max(-127, min(127, __float2int_rn(sm[i] * scale)));
                h_arow[i] = (int8_t) q;
                lsum += q;
            }
        }
        const int32_t total_sum = block_reduce_sum_i32(lsum, sm_sum, tid, nt);
        if (tid == 0) {
            h_inv_s_out[e] = amax / 127.0f;
            h_sum_a_out[e] = total_sum;
        }
    }
}

__global__ void fitq_prefill_out_kernel(FitqGroupBlobs blobs, int n_experts,
                                        const int32_t* __restrict__ bounds_dev,
                                        float* __restrict__ dm_out,
                                        int n_embd, int nr) {
    const int e = (int) blockIdx.x;
    if (e >= nr) return;
    const int q = find_group_expert(bounds_dev, n_experts, bounds_dev[0] + e);
    const uint8_t* blob = blobs.blob[q];
    const auto* hdr = reinterpret_cast<const cpu::FitqExpertHeader*>(blob);
    const int rot_out = (int) hdr->rot_out_d;
    if (rot_out <= 1) return;
    const uint32_t* d_sout = (hdr->flags & 8u) ? reinterpret_cast<const uint32_t*>(blob + hdr->d_sout_off) : nullptr;
    float* row = dm_out + (size_t) e * (size_t) n_embd;

    const int tid = (int) threadIdx.x;
    const int nt = (int) blockDim.x;
    if ((n_embd & 127) == 0 && (nt & 31) == 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nwarps = nt >> 5;
        const int nchunks = n_embd >> 7;
        for (int c = warp; c < nchunks; c += nwarps) {
            const int base = c << 7;
            float v0 = row[base + 0 + lane];
            float v1 = row[base + 32 + lane];
            float v2 = row[base + 64 + lane];
            float v3 = row[base + 96 + lane];
            warp_fwht_128_reg<true>(v0, v1, v2, v3, rot_out, lane);
            if (d_sout) {
                v0 *= dev_sign(d_sout, base + 0 + lane);
                v1 *= dev_sign(d_sout, base + 32 + lane);
                v2 *= dev_sign(d_sout, base + 64 + lane);
                v3 *= dev_sign(d_sout, base + 96 + lane);
            }
            row[base + 0 + lane] = v0;
            row[base + 32 + lane] = v1;
            row[base + 64 + lane] = v2;
            row[base + 96 + lane] = v3;
        }
        return;
    }

    __shared__ float sm[128];
    const int step_b = max(rot_out, 128);
    for (int base = 0; base < n_embd; base += step_b) {
        const int len = min(step_b, n_embd - base);
        for (int i = tid; i < len; i += nt) sm[i] = row[base + i];
        __syncthreads();
        for (int b0 = 0; b0 < len; b0 += rot_out) block_fwht<true>(sm + b0, rot_out, tid, nt);
        for (int i = tid; i < len; i += nt) {
            float v = sm[i];
            if (d_sout) v *= dev_sign(d_sout, base + i);
            row[base + i] = v;
        }
        __syncthreads();
    }
}

}  // namespace

size_t fitq_prefill_act_bytes(int64_t rows, int64_t width) noexcept {
    const size_t r = (size_t) std::max<int64_t>(rows, 1);
    return align256(r * (size_t) width) + align256(r * sizeof(float)) + align256(r * sizeof(int32_t));
}

void fitq_prefill_group(const NativeExpertLayout& L, const uint8_t* const* blobs, int n_experts,
                        const int32_t* bounds_dev, const int32_t* tok_dev, int64_t nr, int64_t max_rows,
                        const void* x_dev, bool x_is_f16, void* xq_buf, float* gu_buf, void* hq_buf,
                        float* dm_out, void* stream) {
    if (n_experts <= 0 || nr <= 0) return;
    if (n_experts > kFitqPrefillMaxGroup) {
        basalt::log::error("basalt", "fitq_prefill_group: n_experts=%d > %d", n_experts, kFitqPrefillMaxGroup);
        std::exit(1);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const int n_embd = (int) L.n_embd;
    const int n_ff = (int) L.n_ff;
    const size_t nrs = (size_t) nr;

    uint8_t* xp = static_cast<uint8_t*>(xq_buf);
    int8_t* a_x = reinterpret_cast<int8_t*>(xp); xp += align256(nrs * (size_t) n_embd);
    float* inv_x = reinterpret_cast<float*>(xp); xp += align256(nrs * sizeof(float));
    int32_t* sum_x = reinterpret_cast<int32_t*>(xp);

    uint8_t* hp = static_cast<uint8_t*>(hq_buf);
    int8_t* a_h = reinterpret_cast<int8_t*>(hp); hp += align256(nrs * (size_t) n_ff);
    float* inv_h = reinterpret_cast<float*>(hp); hp += align256(nrs * sizeof(float));
    int32_t* sum_h = reinterpret_cast<int32_t*>(hp);

    FitqGroupBlobs gb{};
    for (int i = 0; i < n_experts; ++i) gb.blob[i] = blobs[i];

    const size_t sm_in = (size_t) std::min(n_embd, 4096) * sizeof(float);
    if (x_is_f16) {
        fitq_prefill_in_kernel<true><<<(unsigned) nr, 256, sm_in, cs>>>(
            gb, n_experts, bounds_dev, tok_dev, x_dev, a_x, inv_x, sum_x, n_embd, (int) nr);
    } else {
        fitq_prefill_in_kernel<false><<<(unsigned) nr, 256, sm_in, cs>>>(
            gb, n_experts, bounds_dev, tok_dev, x_dev, a_x, inv_x, sum_x, n_embd, (int) nr);
    }
    check("prefill_in");

    const int mr = (int) std::max<int64_t>(max_rows, 1);
    if (mr <= 32) {
        const dim3 grid_gu((unsigned) ((2 * n_ff + 63) / 64), (unsigned) ((mr + 31) / 32), (unsigned) n_experts);
        fitq_mmq_gemm_kernel<false, 32><<<grid_gu, 128, 0, cs>>>(
            gb, bounds_dev, a_x, inv_x, sum_x, gu_buf, 2 * n_ff, n_embd);
    } else if (mr <= 64) {
        const dim3 grid_gu((unsigned) ((2 * n_ff + 63) / 64), 1u, (unsigned) n_experts);
        fitq_mmq_gemm_kernel<false, 64><<<grid_gu, 128, 0, cs>>>(
            gb, bounds_dev, a_x, inv_x, sum_x, gu_buf, 2 * n_ff, n_embd);
    } else {
        const dim3 grid_gu((unsigned) ((2 * n_ff + 63) / 64), (unsigned) ((mr + 127) / 128), (unsigned) n_experts);
        fitq_mmq_gu_64x128_kernel<<<grid_gu, 256, 0, cs>>>(
            gb, bounds_dev, a_x, inv_x, sum_x, gu_buf, 2 * n_ff, n_embd);
    }
    check("prefill_gu_mmq");

    const size_t sm_mid = ((n_ff <= 4096 && (n_ff & 127) == 0) ? (size_t) n_ff
                                                                : ((size_t) std::min(n_ff, 4096) + 256u)) * sizeof(float);
    fitq_prefill_mid_kernel<<<(unsigned) nr, 256, sm_mid, cs>>>(
        gb, n_experts, bounds_dev, gu_buf, a_h, inv_h, sum_h, n_ff, (int) nr,
        L.swiglu_limit, L.gate_softcap, L.up_softcap, L.gelu);
    check("prefill_mid");

    if (mr > 32 && (n_embd & 127) == 0) {
        const dim3 grid_dn((unsigned) (n_embd / 128), (unsigned) ((mr + 63) / 64), (unsigned) n_experts);
        fitq_mmq_down_128x64_fused_kernel<<<grid_dn, 256, 0, cs>>>(
            gb, bounds_dev, a_h, inv_h, sum_h, dm_out, n_embd, n_ff);
        check("prefill_down_mmq_fused");
    } else {
        if (mr <= 32) {
            const dim3 grid_dn((unsigned) ((n_embd + 63) / 64), (unsigned) ((mr + 31) / 32), (unsigned) n_experts);
            fitq_mmq_gemm_kernel<true, 32><<<grid_dn, 128, 0, cs>>>(
                gb, bounds_dev, a_h, inv_h, sum_h, dm_out, n_embd, n_ff);
        } else {
            const dim3 grid_dn((unsigned) ((n_embd + 63) / 64), (unsigned) ((mr + 63) / 64), (unsigned) n_experts);
            fitq_mmq_gemm_kernel<true, 64><<<grid_dn, 128, 0, cs>>>(
                gb, bounds_dev, a_h, inv_h, sum_h, dm_out, n_embd, n_ff);
        }
        check("prefill_down_mmq");

        fitq_prefill_out_kernel<<<(unsigned) nr, 256, 0, cs>>>(
            gb, n_experts, bounds_dev, dm_out, n_embd, (int) nr);
        check("prefill_out");
    }
}

bool fitq_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return cpu::fitq_supported(gu_type) && cpu::fitq_supported(d_type) &&
           n_embd > 0 && n_ff > 0 && (n_embd % 16) == 0 && (n_ff % 16) == 0 &&
           n_embd <= cpu::kFitqMaxWidth && n_ff <= 4096;
}

NativeExpertLayout fitq_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.up_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    size_t total = 0;
    const auto h = cpu::fitq_expert_blob_plan(gu_type, d_type, n_embd, n_ff, &total);
    L.up_off = h.gu_streams_off;
    L.down_off = h.d_streams_off;
    L.bytes = total;
    return L;
}

size_t fitq_expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff) {
    const size_t ce = (size_t) std::max<int64_t>(cap_entries, 1);
    size_t off = 0;
    off += align256(ce * (size_t) n_embd);                       // a_x   (int8)
    off += align256(ce * sizeof(float));                         // inv_x (fp32)
    off += align256(ce * sizeof(int32_t));                       // sum_x (i32)
    off += align256(ce * (size_t) (2 * n_ff) * sizeof(float));   // gu_rot (fp32)
    off += align256(ce * (size_t) n_ff);                         // a_h   (int8)
    off += align256(ce * sizeof(float));                         // inv_h (fp32)
    off += align256(ce * sizeof(int32_t));                       // sum_h (i32)
    if ((n_embd & 127) != 0 || n_ff > 4096) {
        off += align256(ce * (size_t) n_embd * sizeof(float));   // dn_rot fallback only
    }
    return off;
}

void fitq_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups) {
    if (cap_entries <= 0 || cap_groups <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t ce = (size_t) cap_entries;
    const int n_embd = (int) L.n_embd;
    const int n_ff = (int) L.n_ff;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    int8_t* a_x = reinterpret_cast<int8_t*>(p); p += align256(ce * (size_t) n_embd);
    float* inv_x = reinterpret_cast<float*>(p); p += align256(ce * sizeof(float));
    int32_t* sum_x = reinterpret_cast<int32_t*>(p); p += align256(ce * sizeof(int32_t));
    float* gu_rot = reinterpret_cast<float*>(p); p += align256(ce * (size_t) (2 * n_ff) * sizeof(float));
    int8_t* a_h = reinterpret_cast<int8_t*>(p); p += align256(ce * (size_t) n_ff);
    float* inv_h = reinterpret_cast<float*>(p); p += align256(ce * sizeof(float));
    int32_t* sum_h = reinterpret_cast<int32_t*>(p); p += align256(ce * sizeof(int32_t));
    float* dn_rot = reinterpret_cast<float*>(p);

    const int gg = (int) std::max<int64_t>(1, grid_groups > 0 ? grid_groups : cap_groups);
    const size_t sm_in = (size_t) std::min(n_embd, 4096) * sizeof(float);
    fitq_in_kernel<<<(unsigned) cap_entries, 256, sm_in, cs>>>(
        grp_ptr, grp_start, n_groups, ent_tok, x, a_x, inv_x, sum_x, n_embd, (int) cap_entries);
    check("in_kernel");

    const dim3 gu_grid((unsigned) ((2 * n_ff + 63) / 64), (unsigned) gg);
    if (n_embd <= 4096) {
        const size_t sm_gu = (size_t) (4 * n_embd);
        fitq_matvec_grouped_kernel<false, true><<<gu_grid, 128, sm_gu, cs>>>(
            grp_ptr, grp_start, n_groups, a_x, inv_x, sum_x, gu_rot, 2 * n_ff, n_embd);
    } else {
        fitq_matvec_grouped_kernel<false, false><<<gu_grid, 128, 0, cs>>>(
            grp_ptr, grp_start, n_groups, a_x, inv_x, sum_x, gu_rot, 2 * n_ff, n_embd);
    }
    check("gu_matvec");

    const size_t sm_mid = ((n_ff <= 4096 && (n_ff & 127) == 0) ? (size_t) n_ff
                                                                : ((size_t) std::min(n_ff, 4096) + 256u)) * sizeof(float);
    fitq_mid_kernel<<<(unsigned) cap_entries, 256, sm_mid, cs>>>(
        grp_ptr, grp_start, n_groups, gu_rot, a_h, inv_h, sum_h, n_ff, (int) cap_entries,
        L.swiglu_limit, L.gate_softcap, L.up_softcap, L.gelu);
    check("mid_kernel");

    if ((n_embd & 127) == 0 && n_ff <= 4096) {
        const dim3 dn_grid((unsigned) (n_embd / 128), (unsigned) gg);
        const size_t sm_dn = std::max<size_t>((size_t) 4 * (size_t) n_ff, 4u * 128u * sizeof(float));
        fitq_down_out_fused_kernel<<<dn_grid, 256, sm_dn, cs>>>(
            grp_ptr, grp_start, n_groups, ent_dst, a_h, inv_h, sum_h, out, n_embd, n_ff);
        check("down_out_fused");
    } else {
        const dim3 dn_grid((unsigned) ((n_embd + 63) / 64), (unsigned) gg);
        if (n_ff <= 4096) {
            fitq_matvec_grouped_kernel<true, true><<<dn_grid, 128, (size_t) (4 * n_ff), cs>>>(
                grp_ptr, grp_start, n_groups, a_h, inv_h, sum_h, dn_rot, n_embd, n_ff);
        } else {
            fitq_matvec_grouped_kernel<true, false><<<dn_grid, 128, 0, cs>>>(
                grp_ptr, grp_start, n_groups, a_h, inv_h, sum_h, dn_rot, n_embd, n_ff);
        }
        check("down_matvec");
        fitq_out_kernel<<<(unsigned) cap_entries, 256, 0, cs>>>(
            grp_ptr, grp_start, n_groups, ent_dst, dn_rot, out, n_embd, (int) cap_entries);
        check("out_kernel");
    }
}

void fitq_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream) {
    if (n <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    const int N = (int) (2 * L.n_ff);
    const int K = (int) L.n_embd;
    const size_t sm1 = (size_t) std::min(K, 4096) * sizeof(float);

    for (int off = 0; off < n; off += kFitqDqMaxBatch) {
        const int batch = std::min(kFitqDqMaxBatch, n - off);
        DqPtrBuf ptrs{};
        for (int i = 0; i < batch; ++i) {
            ptrs.blobs[i] = blobs[off + i];
            ptrs.dsts[i] = dst[off + i];
        }
        fitq_dequant_pass1_kernel<<<dim3((unsigned) N, (unsigned) batch), 256, sm1, cs>>>(
            ptrs, batch, N, K, false, true);
        check("dequant_gu_pass1");
        fitq_dequant_pass2_kernel<<<dim3((unsigned) (N / 16), (unsigned) ((K + 31) / 32), (unsigned) batch), 128, 0, cs>>>(
            ptrs, batch, N, K, false, true);
        check("dequant_gu_pass2");
    }
}

void fitq_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream) {
    if (n <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    const int N = (int) L.n_embd;
    const int K = (int) L.n_ff;
    const size_t sm1 = (size_t) std::min(K, 4096) * sizeof(float);

    for (int off = 0; off < n; off += kFitqDqMaxBatch) {
        const int batch = std::min(kFitqDqMaxBatch, n - off);
        DqPtrBuf ptrs{};
        for (int i = 0; i < batch; ++i) {
            ptrs.blobs[i] = blobs[off + i];
            ptrs.dsts[i] = dst[off + i];
        }
        fitq_dequant_pass1_kernel<<<dim3((unsigned) N, (unsigned) batch), 256, sm1, cs>>>(
            ptrs, batch, N, K, true, false);
        check("dequant_down_pass1");
        fitq_dequant_pass2_kernel<<<dim3((unsigned) (N / 16), (unsigned) ((K + 31) / 32), (unsigned) batch), 128, 0, cs>>>(
            ptrs, batch, N, K, true, false);
        check("dequant_down_pass2");
    }
}

void fitq_matvec_a8_gpu(int code_idx, const void* d_streams, const uint16_t* d_srow, float unit,
                        int N, int K, int rot_in, int rot_out,
                        const uint32_t* d_sign_in, const uint32_t* d_sign_out,
                        const float* d_x, int nt, float* d_y, void* stream) {
    if (nt <= 0 || N <= 0 || K <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    int8_t* d_a = nullptr;
    float* d_inv = nullptr;
    int32_t* d_sum = nullptr;
    cudaMallocAsync(&d_a, (size_t) nt * (size_t) K, cs);
    cudaMallocAsync(&d_inv, (size_t) nt * sizeof(float), cs);
    cudaMallocAsync(&d_sum, (size_t) nt * sizeof(int32_t), cs);

    const size_t sm_in = (size_t) std::min(K, 4096) * sizeof(float);
    fitq_single_in_kernel<<<(unsigned) nt, 256, sm_in, cs>>>(d_x, d_a, d_inv, d_sum, K, rot_in, d_sign_in, nt);
    check("single_in");
    fitq_single_matvec_kernel<<<(unsigned) ((N + 63) / 64), 128, 0, cs>>>(
        code_idx, d_streams, d_srow, unit, N, K, d_a, d_inv, d_sum, nt, d_y);
    check("single_matvec");
    if (rot_out > 1) {
        fitq_single_out_kernel<<<(unsigned) nt, 128, 0, cs>>>(d_y, N, rot_out, d_sign_out, nt);
        check("single_out");
    }

    cudaFreeAsync(d_a, cs);
    cudaFreeAsync(d_inv, cs);
    cudaFreeAsync(d_sum, cs);
}

}  // namespace basalt::kernels
