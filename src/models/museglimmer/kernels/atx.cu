// AmpInteger wire formats: JakeATX/llamAmpere v0.9.4, ggml-ai4.h, ggml-ai65nl.h,
// ggml-aif{25,35}v3.h. Both the FP16 and opt-in INT8 paths decode the original slabs in place.
#include "basalt/models/museglimmer/atx.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <stdexcept>

namespace basalt::models::museglimmer::atx {
namespace {

__device__ __constant__ unsigned signs[8] = {
    0x9e3779b9, 0x7f4a7c15, 0xf39cc060, 0x5ced2a1b, 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a};

// Signed H256 rotation + per-128 symmetric INT8 quantization + per-128 int32 sums for bias-free SWAR AIF decode.
// Layout inside `rotated` (caller provides >= tokens * k * 2 bytes):
//   [0 .. tokens*k)                         int8_t  q[tokens][k]
//   [tokens*k .. +tokens*(k/128)*4)         float   xs[tokens][k/128]
//   [+tokens*(k/128)*4 .. +tokens*(k/128)*8) int32_t xsum[tokens][k/128]
template <class T, bool Int8>
__global__ void rotate_kernel(const T* __restrict__ x, void* __restrict__ dst, int groups, int k, int rows) {
    const int lane = threadIdx.x & 31, g = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (g >= groups) return;
    const int offset = g * 256 + lane;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = float(x[offset + j * 32]);
        v[j] = ((signs[j] >> lane) & 1u) ? -a : a;
    }
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[j], d);
            v[j] = peer + ((lane & d) ? -v[j] : v[j]);
        }
    }
#pragma unroll
    for (int d = 1; d < 8; d *= 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) if (!(j & d)) {
            const float a = v[j], b = v[j + d];
            v[j] = a + b;
            v[j + d] = a - b;
        }
    }
    if constexpr (!Int8) {
        // One uint2 per lane of an MMA B fragment: [k/16][row][lane%4][two pairs].
        // Adjacent lanes consume adjacent words even when the prompt is wide.
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int tile = ((offset % k) >> 4) + 2 * j;
            const int i = (tile * rows + offset / k) * 16 + (lane & 6) * 2 + ((lane & 8) >> 2) + (lane & 1);
            static_cast<half*>(dst)[i] = __float2half_rn(v[j] * 0.0625f);
        }
        return;
    }
    auto* q_out = static_cast<int8_t*>(dst);
    auto* xs_out = reinterpret_cast<float*>(q_out + size_t(groups) * 256);
    auto* xsum_out = reinterpret_cast<int32_t*>(xs_out + size_t(groups) * 2);
    float amax0 = 0.f, amax1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] *= 0.0625f;
        amax0 = fmaxf(amax0, fabsf(v[j]));
    }
#pragma unroll
    for (int j = 4; j < 8; ++j) {
        v[j] *= 0.0625f;
        amax1 = fmaxf(amax1, fabsf(v[j]));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, d));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, d));
    }
    const float sc0 = amax0 * (1.0f / 127.0f);
    const float sc1 = amax1 * (1.0f / 127.0f);
    const float inv0 = amax0 > 0.f ? (127.0f / amax0) : 0.f;
    const float inv1 = amax1 > 0.f ? (127.0f / amax1) : 0.f;
    int sum0 = 0, sum1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int qi = max(-127, min(127, __float2int_rn(v[j] * inv0)));
        q_out[offset + j * 32] = static_cast<int8_t>(qi);
        sum0 += qi;
    }
#pragma unroll
    for (int j = 4; j < 8; ++j) {
        const int qi = max(-127, min(127, __float2int_rn(v[j] * inv1)));
        q_out[offset + j * 32] = static_cast<int8_t>(qi);
        sum1 += qi;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, d);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, d);
    }
    if (lane == 0) {
        xs_out[2 * g + 0] = sc0;
        xs_out[2 * g + 1] = sc1;
        xsum_out[2 * g + 0] = sum0;
        xsum_out[2 * g + 1] = sum1;
    }
}

// Compile-time 4 KB read-only LUT for AI65NL (2048 entries: low byte = a, high byte = b).
struct Ai65Lut {
    uint16_t v[2048]{};
    constexpr Ai65Lut() {
        constexpr unsigned char mag[45] = {
            1,3,5,7,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,47,49,51,54,56,59,61,
            64,67,70,73,76,79,82,86,90,94,98,103,108,114,121};
        constexpr unsigned char out[11] = {4,11,19,27,35,43,55,62,75,88,105};
        for (int u = 0; u < 2048; ++u) {
            int a = 127, b = 127;
            if (u < 2025) {
                a = mag[u % 45];
                b = mag[u / 45];
            } else {
                a = (u >= 2036 && u < 2047) ? out[u - 2036] : 127;
                b = (u < 2036) ? out[u - 2025] : 127;
            }
            v[u] = uint16_t(a | (b << 8));
        }
    }
};
__device__ constexpr Ai65Lut kAi65Lut{};

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void cp_async16_cg_ef256(void* smem, const void* gmem, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem), "l"(policy) : "memory");
#else
    (void) policy;
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void cp_async16_cg_ef(void* smem, const void* gmem, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem), "l"(policy) : "memory");
#else
    (void) policy;
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void cp_async16_cg_pred(void* smem, const void* gmem, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem), "r"(n) : "memory");
#else
    *reinterpret_cast<uint4*>(smem) = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Non-volatile IMMA so the scheduler freely overlaps LDS, decode, IMMA, and epilogue FFMAs.
__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap(); (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// Exact int32 -> float conversion for |x| <= 2^22 without using the XU I2F pipe.
constexpr int kMagicI2fBias = 0x4B400000;
__device__ __forceinline__ float magic_i2f(int x) {
    return __int_as_float(x + kMagicI2fBias) - 12582912.0f;
}
__device__ __forceinline__ float magic_i2f_biased(int x_plus_bias) {
    return __int_as_float(x_plus_bias) - 12582912.0f;
}

// Byte 1 of the returned uint32_t holds the exact signed int8 level in [-128, 127].
__device__ __forceinline__ unsigned ait_lv1_b1(unsigned st, unsigned mul) {
    return __dp4a(st * mul, 0x40404040u, 128u - 32768u);
}

__device__ __forceinline__ unsigned pack4_b1(unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051u), __byte_perm(r2, r3, 0x0051u), 0x5410u);
}

__device__ __forceinline__ unsigned pack4_b0(int l0, int l1, int l2, int l3) {
    return __byte_perm(__byte_perm(unsigned(l0), unsigned(l1), 0x0040u),
                       __byte_perm(unsigned(l2), unsigned(l3), 0x0040u), 0x5410u);
}

// 10-op 4-way SWAR decoder for AIF25_V3: returns 4 unsigned levels in [0..45] (exact int8!).
// True level = S - 22.5, so centered dot = 2*acc - 45*xsum, scaled by 0.5*sc*xs!
__device__ __forceinline__ unsigned aif25_swar4_u(unsigned st0, unsigned st1) {
    const unsigned u0 = st0 * 0x87d8d12du;
    const unsigned u1 = st1 * 0x87d8d12du;
    const unsigned P = __byte_perm(u0, u1, 0x6723u);
    const unsigned Q = __byte_perm(u0, u1, 0x5511u);
    const unsigned A = P & 0x0F0F0F0Fu;
    const unsigned B = (P >> 4) & 0x0F0F0F0Fu;
    const unsigned C = (Q & 0x000F000Fu) | ((Q >> 4) & 0x0F000F00u);
    return A + B + C;
}

// 17-op 4-way SWAR decoder for AIF35_V3: returns 4 unsigned levels in [0..60] (exact int8!).
// True level = S - 30, so centered dot = acc - 30*xsum, scaled by sc*xs!
__device__ __forceinline__ unsigned aif35_swar4_u(unsigned st0, unsigned st1) {
    const unsigned u0 = st0 * 0xaa73876bu;
    const unsigned u1 = st0 * 0xc3ccd12du;
    const unsigned u2 = st1 * 0xaa73876bu;
    const unsigned u3 = st1 * 0xc3ccd12du;
    const unsigned P = __byte_perm(u0, u1, 0x7632u);
    const unsigned Q = __byte_perm(u2, u3, 0x7632u);
    const unsigned SP = (P & 0x0F0F0F0Fu) + ((P >> 4) & 0x0F0F0F0Fu);
    const unsigned SQ = (Q & 0x0F0F0F0Fu) + ((Q >> 4) & 0x0F0F0F0Fu);
    return __byte_perm(SP, SQ, 0x6420u) + __byte_perm(SP, SQ, 0x7531u);
}

__device__ __forceinline__ int rotary_row(int y, bool rotary) {
    return rotary ? ((y & ~127) + ((y & 127) >> 1) + ((y & 1) << 6)) : y;
}

#include "atx_fp16.cuh"

// Zero-modulo circular bit offset for AIT2/3/4 at (row, col_in_tile in {0, 4}).
template <int Type>
__device__ __forceinline__ int ait_bit_pos(int row, int col4_in_tile) {
    if constexpr (Type == ait2) {
        return ((row * 8 + col4_in_tile + 1) * 2 + 240) & 255;
    } else if constexpr (Type == ait4) {
        return ((row * 8 + col4_in_tile + 1) * 4 + 496) & 511;
    } else {
        return row == 0 ? (col4_in_tile ? 383 : 371) : ((row * 8 + col4_in_tile + 1) * 3 - 16);
    }
}

// Whole-row 8-weight decoders for AIT2/AIT3/AIT4 (for PERM IMMA mapping: tile 4*j + t4 -> lo = cols 0..3, hi = cols 4..7).
__device__ __forceinline__ void ait2_levels8(unsigned tw0, unsigned tw1, int sh, unsigned& lo, unsigned& hi) {
    constexpr unsigned mul = 0xc3ccd12du;
    const unsigned W0 = __funnelshift_l(tw1, tw0, sh);
    const unsigned W2 = W0 >> 2;
    const unsigned W4 = W0 >> 4;
    const unsigned W6 = W0 >> 6;
    lo = pack4_b1(
        ait_lv1_b1(W0 >> 16, mul),
        ait_lv1_b1(__byte_perm(W6, 0u, 0x4421u), mul),
        ait_lv1_b1(__byte_perm(W4, 0u, 0x4421u), mul),
        ait_lv1_b1(__byte_perm(W2, 0u, 0x4421u), mul));
    hi = pack4_b1(
        ait_lv1_b1(__byte_perm(W0, 0u, 0x4421u), mul),
        ait_lv1_b1(__byte_perm(W6, 0u, 0x4410u), mul),
        ait_lv1_b1(__byte_perm(W4, 0u, 0x4410u), mul),
        ait_lv1_b1(__byte_perm(W2, 0u, 0x4410u), mul));
}

__device__ __forceinline__ void ait3_levels8(unsigned tw0, unsigned tw1, unsigned tw2, int sh, unsigned& lo, unsigned& hi) {
    constexpr unsigned mul = 0x87d8d12du;
    const unsigned W0 = __funnelshift_l(tw1, tw0, sh);
    const unsigned W1 = __funnelshift_l(tw2, tw1, sh);
    const unsigned Wh = __funnelshift_l(W1, W0, 18);
    lo = pack4_b1(
        ait_lv1_b1(W0 >> 16, mul),
        ait_lv1_b1((W0 >> 13) & 65535u, mul),
        ait_lv1_b1((W0 >> 10) & 65535u, mul),
        ait_lv1_b1((W0 >>  7) & 65535u, mul));
    hi = pack4_b1(
        ait_lv1_b1((W0 >>  4) & 65535u, mul),
        ait_lv1_b1((W0 >>  1) & 65535u, mul),
        ait_lv1_b1(Wh >> 16, mul),
        ait_lv1_b1((Wh >> 13) & 65535u, mul));
}

__device__ __forceinline__ void ait4_levels8(unsigned wp, unsigned w, unsigned& lo, unsigned& hi) {
    constexpr unsigned mul = 0xaa73876bu;
    const unsigned W0 = __funnelshift_l(w, wp, 20);
    const unsigned w4 = w >> 4;
    lo = pack4_b1(
        ait_lv1_b1(W0 >> 16, mul),
        ait_lv1_b1(__byte_perm(w, wp, 0x0043u) & 65535u, mul),
        ait_lv1_b1(__byte_perm(W0, 0u, 0x4421u), mul),
        ait_lv1_b1(w >> 16, mul));
    hi = pack4_b1(
        ait_lv1_b1(__byte_perm(w4, 0u, 0x4421u), mul),
        ait_lv1_b1(__byte_perm(w,  0u, 0x4421u), mul),
        ait_lv1_b1(w4 & 65535u, mul),
        ait_lv1_b1(w  & 65535u, mul));
}

// Decode 4 contiguous int8 weights at (row, col4..col4+3) from SMEM unit codes (column 0..127 of one 128-col unit).
// For AIF25/AIF35, returns unsigned levels [0..45] / [0..60]; caller subtracts bias * xsum!
template <int Type>
__device__ __forceinline__ unsigned decode_unit_s8x4(const unsigned* __restrict__ codes, int row, int col4) {
    if constexpr (Type == ai65) {
        const unsigned* h = codes + (col4 >> 6) * (13 * 16) + row;
        const int p0 = (col4 & 63) >> 1;
        const int b0 = p0 * 13, i0 = b0 >> 5;
        const int b1 = b0 + 13, i1 = b1 >> 5;
        const unsigned c0 = __funnelshift_r(h[i0 * 16], h[(i0 == 12 ? 0 : i0 + 1) * 16], b0 & 31);
        const unsigned c1 = __funnelshift_r(h[i1 * 16], h[(i1 == 12 ? 0 : i1 + 1) * 16], b1 & 31);
        const uint16_t ab0 = __ldg(&kAi65Lut.v[c0 & 2047u]);
        const uint16_t ab1 = __ldg(&kAi65Lut.v[c1 & 2047u]);
        const int a0 = int(ab0 & 0xFFu), d0 = int(ab0 >> 8);
        const int a1 = int(ab1 & 0xFFu), d1 = int(ab1 >> 8);
        return pack4_b0((c0 & 2048u) ? -a0 : a0, (c0 & 4096u) ? -d0 : d0,
                        (c1 & 2048u) ? -a1 : a1, (c1 & 4096u) ? -d1 : d1);
    } else {
        constexpr int bits = Type == aif25 ? 5 : 7, words = 2 * bits;
        const unsigned* stream = codes + row * words;
        const int p0 = ((col4 & 12) << 2) | ((col4 & 96) >> 3) | ((col4 & 16) >> 3);  // always even
        const int bit0 = p0 * bits, i = bit0 >> 5;
        const unsigned v = __funnelshift_r(stream[i], stream[i + 1 == words ? 0 : i + 1], bit0 & 31);
        const unsigned st0 = v & 65535u;
        const unsigned st1 = (v >> bits) & 65535u;
        if constexpr (Type == aif35) return aif35_swar4_u(st0, st1);
        else return aif25_swar4_u(st0, st1);
    }
}

__global__ void zero_dst_kernel(float* __restrict__ dst, int n, int ld, int tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * tokens;
    if (idx < total) {
        const int t = idx / n, c = idx - t * n;
        dst[size_t(t) * ld + c] = 0.f;
    }
}

// AIT decode and narrow projections: one 128-column unit per warp, two stages per warp.
template <int Type, int Groups, bool SplitK>
__global__ void __launch_bounds__(128, Groups == 1 ? 6 : 4)
imma_ait_narrow(const uint8_t* __restrict__ weight, const int8_t* __restrict__ q, const float* __restrict__ xs,
                int k, int tokens, float* __restrict__ dst, int ld, bool rotary) {
    constexpr int bits = Type - ait2 + 2;
    constexpr int words = 4 * bits;            // 8, 12, 16
    constexpr int unit_bytes = bits * 256;     // 512, 768, 1024
    constexpr int unit_chunks = unit_bytes / 16;  // 32, 48, 64
    constexpr int blk_bytes = 32 + bits * 1024;   // 2080, 3104, 4128
    constexpr int stage_bytes = unit_bytes + 32;  // 544, 800, 1056 (16-B aligned!)
    constexpr int BN = Groups * 8;

    __shared__ __align__(16) union {
        uint8_t ring[4][2][stage_bytes];
        float red[3][Groups][4][32];
    } smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, t4 = lane & 3;
    const int first = blockIdx.y * BN;
    const int blocks = k >> 9;
    const int n_xs = k >> 7;
    const uint8_t* slab = weight + size_t(blockIdx.x) * blocks * blk_bytes;

    const int b_start = SplitK ? (blockIdx.z ? (blocks >> 1) : 0) : 0;
    const int b_end   = SplitK ? (blockIdx.z ? blocks : (blocks >> 1)) : blocks;

    // Precompute hoisted SMEM word offsets for stage 0 (stage 1 = +stage_bytes/4).
    const int pa = ait_bit_pos<Type>(r, 0);
    const int pb = ait_bit_pos<Type>(r + 8, 0);
    const int wa0 = (Type == ait4) ? ((r + 15) & 15) : (pa >> 5);
    const int wa1 = (Type == ait4) ? r : ((wa0 + 1 == words) ? 0 : (wa0 + 1));
    const int wa2 = (Type == ait3) ? ((wa1 + 1 == words) ? 0 : (wa1 + 1)) : 0;
    const int wb0 = (Type == ait4) ? (r + 7) : (pb >> 5);
    const int wb1 = (Type == ait4) ? (r + 8) : ((wb0 + 1 == words) ? 0 : (wb0 + 1));
    const int wb2 = (Type == ait3) ? ((wb1 + 1 == words) ? 0 : (wb1 + 1)) : 0;
    const int sha = pa & 31, shb = pb & 31;

    const unsigned* tl_base = reinterpret_cast<const unsigned*>(smem.ring[warp][0]) + t4 * words;
    const unsigned* pa0_s0 = tl_base + wa0;
    const unsigned* pa1_s0 = tl_base + wa1;
    const unsigned* pa2_s0 = tl_base + wa2;
    const unsigned* pb0_s0 = tl_base + wb0;
    const unsigned* pb1_s0 = tl_base + wb1;
    const unsigned* pb2_s0 = tl_base + wb2;

    const uint64_t l2_pol = l2_evict_first_policy();

    auto load_unit = [&](int b, int st) {
        const uint8_t* blk = slab + size_t(b) * blk_bytes;
        const uint8_t* src_u = blk + 32 + warp * unit_bytes;
        uint8_t* dst_s = smem.ring[warp][st];
#pragma unroll
        for (int i = lane; i < unit_chunks; i += 32) {
            if constexpr (unit_bytes >= 512) {
                cp_async16_cg_ef256(dst_s + i * 16, src_u + i * 16, l2_pol);
            } else {
                cp_async16_cg_ef(dst_s + i * 16, src_u + i * 16, l2_pol);
            }
        }
        if (lane < 2) {
            cp_async16_cg_ef(dst_s + unit_bytes + lane * 16, blk + lane * 16, l2_pol);
        }
        cp_async_commit();
    };

    float sums[Groups][4] = {};

    if (b_start < b_end) load_unit(b_start, 0);
    int stage = 0;
    for (int b = b_start; b < b_end; ++b) {
        cp_async_wait<0>();
        __syncwarp();
        if (b + 1 < b_end) load_unit(b + 1, stage ^ 1);

        const int soff = stage * (stage_bytes / 4);
        const half* sc_ptr = reinterpret_cast<const half*>(smem.ring[warp][stage] + unit_bytes);
        const float lo = __half2float(sc_ptr[r]);
        const float hi = __half2float(sc_ptr[r + 8]);

        int p[Groups][4];
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            p[grp][0] = kMagicI2fBias;
            p[grp][1] = kMagicI2fBias;
            p[grp][2] = kMagicI2fBias;
            p[grp][3] = kMagicI2fBias;
        }

        const int g_col = b * 512 + warp * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int joff = soff + 4 * j * words;
            unsigned a0, a1, a2, a3;
            if constexpr (Type == ait2) {
                ait2_levels8(pa0_s0[joff], pa1_s0[joff], sha, a0, a2);
                ait2_levels8(pb0_s0[joff], pb1_s0[joff], shb, a1, a3);
            } else if constexpr (Type == ait4) {
                ait4_levels8(pa0_s0[joff], pa1_s0[joff], a0, a2);
                ait4_levels8(pb0_s0[joff], pb1_s0[joff], a1, a3);
            } else {
                ait3_levels8(pa0_s0[joff], pa1_s0[joff], pa2_s0[joff], sha, a0, a2);
                ait3_levels8(pb0_s0[joff], pb1_s0[joff], pb2_s0[joff], shb, a1, a3);
            }
#pragma unroll
            for (int grp = 0; grp < Groups; ++grp) {
                const int tok = first + 8 * grp + r;
                uint2 xv = make_uint2(0u, 0u);
                if (tok < tokens) {
                    xv = __ldg(reinterpret_cast<const uint2*>(q + size_t(tok) * k + g_col + j * 32 + t4 * 8));
                }
                mma_s8(p[grp], a0, a1, a2, a3, xv.x, xv.y);
            }
        }

        const int u_idx = b * 4 + warp;
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            const int tok0 = first + 8 * grp + 2 * t4;
            const float s0 = tok0 < tokens ? __ldg(&xs[size_t(tok0) * n_xs + u_idx]) : 0.f;
            const float s1 = (tok0 + 1) < tokens ? __ldg(&xs[size_t(tok0 + 1) * n_xs + u_idx]) : 0.f;
            sums[grp][0] = fmaf(magic_i2f_biased(p[grp][0]), lo * s0, sums[grp][0]);
            sums[grp][1] = fmaf(magic_i2f_biased(p[grp][1]), lo * s1, sums[grp][1]);
            sums[grp][2] = fmaf(magic_i2f_biased(p[grp][2]), hi * s0, sums[grp][2]);
            sums[grp][3] = fmaf(magic_i2f_biased(p[grp][3]), hi * s1, sums[grp][3]);
        }
        stage ^= 1;
    }

    __syncthreads();
    if (warp > 0) {
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
#pragma unroll
            for (int qv = 0; qv < 4; ++qv) smem.red[warp - 1][grp][qv][lane] = sums[grp][qv];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int y0 = rotary_row(blockIdx.x * 16 + r, rotary);
        const int y1 = rotary_row(blockIdx.x * 16 + r + 8, rotary);
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            const float v0 = (sums[grp][0] + smem.red[0][grp][0][lane]) + (smem.red[1][grp][0][lane] + smem.red[2][grp][0][lane]);
            const float v1 = (sums[grp][1] + smem.red[0][grp][1][lane]) + (smem.red[1][grp][1][lane] + smem.red[2][grp][1][lane]);
            const float v2 = (sums[grp][2] + smem.red[0][grp][2][lane]) + (smem.red[1][grp][2][lane] + smem.red[2][grp][2][lane]);
            const float v3 = (sums[grp][3] + smem.red[0][grp][3][lane]) + (smem.red[1][grp][3][lane] + smem.red[2][grp][3][lane]);
            const int tok0 = first + 8 * grp + 2 * t4;
            if (tok0 < tokens) {
                if constexpr (SplitK) {
                    atomicAdd(&dst[size_t(tok0) * ld + y0], v0);
                    atomicAdd(&dst[size_t(tok0) * ld + y1], v2);
                } else {
                    dst[size_t(tok0) * ld + y0] = v0;
                    dst[size_t(tok0) * ld + y1] = v2;
                }
            }
            if (tok0 + 1 < tokens) {
                if constexpr (SplitK) {
                    atomicAdd(&dst[size_t(tok0 + 1) * ld + y0], v1);
                    atomicAdd(&dst[size_t(tok0 + 1) * ld + y1], v3);
                } else {
                    dst[size_t(tok0 + 1) * ld + y0] = v1;
                    dst[size_t(tok0 + 1) * ld + y1] = v3;
                }
            }
        }
    }
}

// One to four decode rows: packed dot products, two lanes per output row.
template <int Type, int M, bool SplitK>
__global__ void __launch_bounds__(128, 5)
gemv_aif_q8(const uint8_t* __restrict__ weight, const int8_t* __restrict__ q, const float* __restrict__ xs,
            const int32_t* __restrict__ xsum, int k, int tokens, float* __restrict__ dst, int ld, bool rotary) {
    constexpr int bits = Type == aif25 ? 5 : 7;
    constexpr int words = 2 * bits;  // 10 or 14
    constexpr int blk_bytes = Type == aif25 ? 1312 : 1824;
    constexpr int blk_chunks = blk_bytes / 16;

    __shared__ __align__(16) uint8_t smem_blk[2][4][blk_bytes];
    __shared__ float smem_red[4][M][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int half_idx = lane >> 4;
    const int r = lane & 15;
    const int blocks = k >> 8;
    const int n_xs = k >> 7;
    const uint8_t* slab = weight + size_t(blockIdx.x) * blocks * blk_bytes;

    const int b_start = SplitK ? (blockIdx.y ? (blocks >> 1) : 0) : 0;
    const int b_end   = SplitK ? (blockIdx.y ? blocks : (blocks >> 1)) : blocks;
    const uint64_t l2_pol = l2_evict_first_policy();

    auto load_blk = [&](int b, int st) {
        const uint8_t* src = slab + size_t(b) * blk_bytes;
        uint8_t* dst_s = smem_blk[st][warp];
#pragma unroll
        for (int i = lane; i < blk_chunks; i += 32) {
            cp_async16_cg_ef256(dst_s + i * 16, src + i * 16, l2_pol);
        }
        cp_async_commit();
    };

    float total[M];
#pragma unroll
    for (int m = 0; m < M; ++m) total[m] = 0.f;

    if (b_start + warp < b_end) load_blk(b_start + warp, 0);
    int stage = 0;
    for (int b = b_start + warp; b < b_end; b += 4) {
        if (b + 4 < b_end) load_blk(b + 4, stage ^ 1);
        else cp_async_commit();
        cp_async_wait<1>();
        __syncwarp();

        const half* sc_ptr = reinterpret_cast<const half*>(smem_blk[stage][warp]);
        const unsigned* codes = reinterpret_cast<const unsigned*>(smem_blk[stage][warp] + 32);
        const unsigned* stream = codes + (half_idx * 16 + r) * words;

        unsigned rw[words];
#pragma unroll
        for (int w = 0; w < words; ++w) rw[w] = stream[w];

        int acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0;

        const int k_base = b * 256 + half_idx * 128;
#pragma unroll
        for (int g = 0; g < 32; ++g) {
            constexpr int p0_stride = 2 * bits;
            const int bit0 = g * p0_stride;
            const int i = bit0 >> 5;
            const int i1 = (i + 1 == words) ? 0 : (i + 1);
            const unsigned v = __funnelshift_r(rw[i], rw[i1], bit0 & 31);
            const unsigned st0 = v & 65535u;
            const unsigned st1 = (v >> bits) & 65535u;
            const unsigned pk = (Type == aif35) ? aif35_swar4_u(st0, st1) : aif25_swar4_u(st0, st1);
            const int col4 = ((g & 24) >> 1) | ((g & 6) << 4) | ((g & 1) << 4);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < tokens) {
                    const int xv = __ldg(reinterpret_cast<const int*>(q + size_t(m) * k + k_base + col4));
                    acc[m] = __dp4a(int(pk), xv, acc[m]);
                }
            }
        }
        const float sc = __half2float(sc_ptr[r]) * (Type == aif25 ? 0.5f : 1.0f);
        const int u_idx = b * 2 + half_idx;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < tokens) {
                const int32_t xsm = __ldg(&xsum[size_t(m) * n_xs + u_idx]);
                const int32_t centered = (Type == aif25) ? (2 * acc[m] - 45 * xsm) : (acc[m] - 30 * xsm);
                const float val = __fmul_rn(magic_i2f(centered), sc * __ldg(&xs[size_t(m) * n_xs + u_idx]));
                const float both = val + __shfl_xor_sync(0xffffffffu, val, 16);
                if (!half_idx) total[m] += both;
            }
        }
        __syncwarp();
        stage ^= 1;
    }
    cp_async_wait<0>();

    if (!half_idx) {
#pragma unroll
        for (int m = 0; m < M; ++m) smem_red[warp][m][r] = total[m];
    }
    __syncthreads();
    if (tid < 16) {
        const int y = rotary_row(blockIdx.x * 16 + tid, rotary);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < tokens) {
                const float val = (smem_red[0][m][tid] + smem_red[1][m][tid]) +
                                  (smem_red[2][m][tid] + smem_red[3][m][tid]);
                if constexpr (SplitK) atomicAdd(&dst[size_t(m) * ld + y], val);
                else dst[size_t(m) * ld + y] = val;
            }
        }
    }
}

template <int M, bool SplitK>
__global__ void __launch_bounds__(128, 6)
gemv_ai65_q8(const uint8_t* __restrict__ weight, const int8_t* __restrict__ q, const float* __restrict__ xs,
             int k, int tokens, float* __restrict__ dst, int ld, bool rotary) {
    constexpr int blk_bytes = 1696;
    __shared__ float smem_red[4][M][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int half_idx = lane >> 4;
    const int r = lane & 15;
    const int blocks = k >> 7;
    const uint8_t* slab = weight + size_t(blockIdx.x) * blocks * blk_bytes;

    const int b_start = SplitK ? (blockIdx.y ? (blocks >> 1) : 0) : 0;
    const int b_end   = SplitK ? (blockIdx.y ? blocks : (blocks >> 1)) : blocks;

    float total[M];
#pragma unroll
    for (int m = 0; m < M; ++m) total[m] = 0.f;

    for (int b = b_start + warp; b < b_end; b += 4) {
        const uint8_t* block = slab + size_t(b) * blk_bytes;
        const bool reverse = !(b & 1);
        const half* sc_ptr = reinterpret_cast<const half*>(block + (reverse ? 1664 : 0));
        const unsigned* codes = reinterpret_cast<const unsigned*>(block + (reverse ? 0 : 32));
        const unsigned* h_ptr = codes + half_idx * (13 * 16) + r;

        unsigned rw[13];
#pragma unroll
        for (int i = 0; i < 13; ++i) rw[i] = __ldg(h_ptr + i * 16);

        int acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0;

        const int k_base = b * 128 + half_idx * 64;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const int b0 = (2 * g) * 13, i0 = b0 >> 5;
            const int b1 = b0 + 13, i1 = b1 >> 5;
            const unsigned c0 = __funnelshift_r(rw[i0], rw[i0 == 12 ? 0 : i0 + 1], b0 & 31);
            const unsigned c1 = __funnelshift_r(rw[i1], rw[i1 == 12 ? 0 : i1 + 1], b1 & 31);
            const uint16_t ab0 = __ldg(&kAi65Lut.v[c0 & 2047u]);
            const uint16_t ab1 = __ldg(&kAi65Lut.v[c1 & 2047u]);
            const int a0 = int(ab0 & 0xFFu), d0 = int(ab0 >> 8);
            const int a1 = int(ab1 & 0xFFu), d1 = int(ab1 >> 8);
            const unsigned pk = pack4_b0((c0 & 2048u) ? -a0 : a0, (c0 & 4096u) ? -d0 : d0,
                                         (c1 & 2048u) ? -a1 : a1, (c1 & 4096u) ? -d1 : d1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < tokens) {
                    const int xv = __ldg(reinterpret_cast<const int*>(q + size_t(m) * k + k_base + 4 * g));
                    acc[m] = __dp4a(int(pk), xv, acc[m]);
                }
            }
        }
        const float sc = __half2float(__ldg(sc_ptr + r));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < tokens) {
                const int both = acc[m] + __shfl_xor_sync(0xffffffffu, acc[m], 16);
                if (!half_idx) total[m] = fmaf(magic_i2f(both), sc * __ldg(&xs[size_t(m) * blocks + b]), total[m]);
            }
        }
    }

    if (!half_idx) {
#pragma unroll
        for (int m = 0; m < M; ++m) smem_red[warp][m][r] = total[m];
    }
    __syncthreads();
    if (tid < 16) {
        const int y = rotary_row(blockIdx.x * 16 + tid, rotary);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < tokens) {
                const float val = (smem_red[0][m][tid] + smem_red[1][m][tid]) +
                                  (smem_red[2][m][tid] + smem_red[3][m][tid]);
                if constexpr (SplitK) atomicAdd(&dst[size_t(m) * ld + y], val);
                else dst[size_t(m) * ld + y] = val;
            }
        }
    }
}

// Wider verification tiles preserve the GEMV partition and reduction order.
template <int Type, int Groups, bool SplitK>
__global__ void __launch_bounds__(128, Groups == 4 ? 3 : 4)
verify_aif_ai65_imma(const uint8_t* __restrict__ weight, const int8_t* __restrict__ q, const float* __restrict__ xs,
                     const int32_t* __restrict__ xsum, int k, int tokens, float* __restrict__ dst, int ld, bool rotary) {
    constexpr int span = Type == ai65 ? 128 : 256;
    constexpr int units_per_blk = span / 128;
    constexpr int blk_bytes = Type == ai65 ? 1696 : Type == aif25 ? 1312 : 1824;
    constexpr int unit_code_bytes = (blk_bytes - 32) / units_per_blk;
    constexpr int blk_chunks = blk_bytes / 16;
    constexpr int BN = Groups * 8;

    __shared__ __align__(16) union {
        uint8_t w[2][4][blk_bytes];
        float red[3][Groups][4][32];
    } smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, t4 = lane & 3;
    const int first = blockIdx.y * BN;
    const int blocks = k / span;
    const int n_xs = k >> 7;
    const uint8_t* slab = weight + size_t(blockIdx.x) * blocks * blk_bytes;

    const int b_start = SplitK ? (blockIdx.z ? (blocks >> 1) : 0) : 0;
    const int b_end   = SplitK ? (blockIdx.z ? blocks : (blocks >> 1)) : blocks;
    const uint64_t l2_pol = l2_evict_first_policy();

    auto load_warp = [&](int b, int st) {
        const uint8_t* src = slab + size_t(b) * blk_bytes;
        uint8_t* dst_s = smem.w[st][warp];
#pragma unroll
        for (int i = lane; i < blk_chunks; i += 32) {
            cp_async16_cg_ef256(dst_s + i * 16, src + i * 16, l2_pol);
        }
        cp_async_commit();
    };

    float sums[Groups][4] = {};

    if (b_start + warp < b_end) load_warp(b_start + warp, 0);
    int stage = 0;
    for (int b = b_start + warp; b < b_end; b += 4) {
        cp_async_wait<0>();
        __syncwarp();
        if (b + 4 < b_end) load_warp(b + 4, stage ^ 1);

        const uint8_t* block = smem.w[stage][warp];
        const bool reverse = (Type == ai65) && !(b & 1);
        const half* scale = reinterpret_cast<const half*>(block + (reverse ? blk_bytes - 32 : 0));
        const uint8_t* codes_base = block + (reverse ? 0 : 32);
        const float lo = __half2float(scale[r]) * (Type == aif25 ? 0.5f : 1.0f);
        const float hi = __half2float(scale[r + 8]) * (Type == aif25 ? 0.5f : 1.0f);

        // Mirror GEMV: round each AIF half-block, add the two halves, then add that
        // block to the warp total. A different FMA sequence changes target logits.
        float first_half[Groups][4];
#pragma unroll
        for (int u = 0; u < units_per_blk; ++u) {
            const unsigned* u_codes = reinterpret_cast<const unsigned*>(codes_base + u * unit_code_bytes);
            int c[Groups][4];
#pragma unroll
            for (int grp = 0; grp < Groups; ++grp) {
                const int init = (Type == ai65) ? kMagicI2fBias : 0;
                c[grp][0] = init; c[grp][1] = init; c[grp][2] = init; c[grp][3] = init;
            }
            const int g_col = b * span + u * 128;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int col4 = ks * 32 + t4 * 4;
                const unsigned a0 = decode_unit_s8x4<Type>(u_codes, r, col4);
                const unsigned a1 = decode_unit_s8x4<Type>(u_codes, r + 8, col4);
                const unsigned a2 = decode_unit_s8x4<Type>(u_codes, r, col4 + 16);
                const unsigned a3 = decode_unit_s8x4<Type>(u_codes, r + 8, col4 + 16);
#pragma unroll
                for (int grp = 0; grp < Groups; ++grp) {
                    const int tok = first + 8 * grp + r;
                    unsigned b0 = 0, b1 = 0;
                    if (tok < tokens) {
                        const int8_t* xp = q + size_t(tok) * k + g_col + col4;
                        b0 = __ldg(reinterpret_cast<const unsigned*>(xp));
                        b1 = __ldg(reinterpret_cast<const unsigned*>(xp + 16));
                    }
                    mma_s8(c[grp], a0, a1, a2, a3, b0, b1);
                }
            }
            const int u_idx = b * units_per_blk + u;
#pragma unroll
            for (int grp = 0; grp < Groups; ++grp) {
                const int tok0 = first + 8 * grp + 2 * t4;
                const float s0 = tok0 < tokens ? __ldg(&xs[size_t(tok0) * n_xs + u_idx]) : 0.f;
                const float s1 = (tok0 + 1) < tokens ? __ldg(&xs[size_t(tok0 + 1) * n_xs + u_idx]) : 0.f;
                if constexpr (Type != ai65) {
                    const int32_t m0 = tok0 < tokens ? __ldg(&xsum[size_t(tok0) * n_xs + u_idx]) : 0;
                    const int32_t m1 = tok0 + 1 < tokens ? __ldg(&xsum[size_t(tok0 + 1) * n_xs + u_idx]) : 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int m = (i & 1) ? m1 : m0;
                        const int dot = c[grp][i];
                        const int value = Type == aif25 ? 2 * dot - 45 * m : dot - 30 * m;
                        const float part = __fmul_rn(magic_i2f(value), (i < 2 ? lo : hi) * ((i & 1) ? s1 : s0));
                        if (u == 0) first_half[grp][i] = part;
                        else sums[grp][i] += first_half[grp][i] + part;
                    }
                } else {
                    sums[grp][0] = fmaf(magic_i2f_biased(c[grp][0]), lo * s0, sums[grp][0]);
                    sums[grp][1] = fmaf(magic_i2f_biased(c[grp][1]), lo * s1, sums[grp][1]);
                    sums[grp][2] = fmaf(magic_i2f_biased(c[grp][2]), hi * s0, sums[grp][2]);
                    sums[grp][3] = fmaf(magic_i2f_biased(c[grp][3]), hi * s1, sums[grp][3]);
                }
            }
        }
        stage ^= 1;
    }

    __syncthreads();
    if (warp > 0) {
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
#pragma unroll
            for (int qv = 0; qv < 4; ++qv) smem.red[warp - 1][grp][qv][lane] = sums[grp][qv];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int y0 = rotary_row(blockIdx.x * 16 + r, rotary);
        const int y1 = rotary_row(blockIdx.x * 16 + r + 8, rotary);
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            const float v0 = (sums[grp][0] + smem.red[0][grp][0][lane]) + (smem.red[1][grp][0][lane] + smem.red[2][grp][0][lane]);
            const float v1 = (sums[grp][1] + smem.red[0][grp][1][lane]) + (smem.red[1][grp][1][lane] + smem.red[2][grp][1][lane]);
            const float v2 = (sums[grp][2] + smem.red[0][grp][2][lane]) + (smem.red[1][grp][2][lane] + smem.red[2][grp][2][lane]);
            const float v3 = (sums[grp][3] + smem.red[0][grp][3][lane]) + (smem.red[1][grp][3][lane] + smem.red[2][grp][3][lane]);
            const int tok0 = first + 8 * grp + 2 * t4;
            if (tok0 < tokens) {
                if constexpr (SplitK) {
                    atomicAdd(&dst[size_t(tok0) * ld + y0], v0);
                    atomicAdd(&dst[size_t(tok0) * ld + y1], v2);
                } else {
                    dst[size_t(tok0) * ld + y0] = v0;
                    dst[size_t(tok0) * ld + y1] = v2;
                }
            }
            if (tok0 + 1 < tokens) {
                if constexpr (SplitK) {
                    atomicAdd(&dst[size_t(tok0 + 1) * ld + y0], v1);
                    atomicAdd(&dst[size_t(tok0 + 1) * ld + y1], v3);
                } else {
                    dst[size_t(tok0 + 1) * ld + y0] = v1;
                    dst[size_t(tok0 + 1) * ld + y1] = v3;
                }
            }
        }
    }
}

// Prompt: each warp decodes one slab. All warps stage the next weights, scales and activations.

template <int Type, int SLABS, int BN>
__host__ __device__ constexpr int prefill_stage_bytes() {
    constexpr int span = Type <= ait4 ? 512 : Type == ai65 ? 128 : 256;
    constexpr int units_per_blk = span / 128;
    constexpr int blk_bytes = Type <= ait4 ? 32 + (Type - ait2 + 2) * 1024
                              : Type == ai65 ? 1696 : Type == aif25 ? 1312 : 1824;
    constexpr int unit_code_bytes = (blk_bytes - 32) / units_per_blk;
    return SLABS * unit_code_bytes + SLABS * 32 + BN * 128;
}

template <int Type, int SLABS, int BN>
__global__ void __launch_bounds__(SLABS * 32, 2)
prefill_imma_v4(const uint8_t* __restrict__ weight, const int8_t* __restrict__ q, const float* __restrict__ xs,
                const int32_t* __restrict__ xsum, int k, int n, int tokens, float* __restrict__ dst, int ld, bool rotary) {
    constexpr int span = Type <= ait4 ? 512 : Type == ai65 ? 128 : 256;
    constexpr int units_per_blk = span / 128;
    constexpr int blk_bytes = Type <= ait4 ? 32 + (Type - ait2 + 2) * 1024
                              : Type == ai65 ? 1696 : Type == aif25 ? 1312 : 1824;
    constexpr int unit_code_bytes = (blk_bytes - 32) / units_per_blk;
    constexpr int unit_code_chunks = unit_code_bytes / 16;
    constexpr int NT = SLABS * 32;
    constexpr int SB = prefill_stage_bytes<Type, SLABS, BN>();
    constexpr int W_BYTES = SLABS * unit_code_bytes;
    constexpr int SC_BYTES = SLABS * 32;
    constexpr int NTI = BN / 8;         // 8 or 16
    constexpr int PAIRS = NTI / 2;
    constexpr bool is_ait = (Type <= ait4);
    constexpr int ait_words = is_ait ? 4 * (Type - ait2 + 2) : 1;

    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, t4 = lane & 3;
    const int slab0 = blockIdx.x * SLABS;
    const int n_slabs = n >> 4;
    const int first = blockIdx.y * BN;
    const int blocks = k / span;
    const int total_units = k >> 7;
    const int n_xs = total_units;

    // Precompute AIT whole-row word indices once outside the K-loop.
    const int pa = is_ait ? ait_bit_pos<Type>(r, 0) : 0;
    const int pb = is_ait ? ait_bit_pos<Type>(r + 8, 0) : 0;
    const int wa0 = (Type == ait4) ? ((r + 15) & 15) : (pa >> 5);
    const int wa1 = (Type == ait4) ? r : ((wa0 + 1 == ait_words) ? 0 : (wa0 + 1));
    const int wa2 = (Type == ait3) ? ((wa1 + 1 == ait_words) ? 0 : (wa1 + 1)) : 0;
    const int wb0 = (Type == ait4) ? (r + 7) : (pb >> 5);
    const int wb1 = (Type == ait4) ? (r + 8) : ((wb0 + 1 == ait_words) ? 0 : (wb0 + 1));
    const int wb2 = (Type == ait3) ? ((wb1 + 1 == ait_words) ? 0 : (wb1 + 1)) : 0;
    const int sha = pa & 31, shb = pb & 31;

    auto load_stage = [&](int ug, int st_idx) {
        uint8_t* st = smem + st_idx * SB;
        const int b = (units_per_blk == 4) ? (ug >> 2) : (units_per_blk == 2) ? (ug >> 1) : ug;
        const int u = (units_per_blk == 4) ? (ug & 3)  : (units_per_blk == 2) ? (ug & 1)  : 0;
        const bool reverse = (Type == ai65) && !(b & 1);

        // 1. Load compressed 128-col unit codes for SLABS slabs.
        constexpr int total_w_chunks = SLABS * unit_code_chunks;
#pragma unroll
        for (int i = tid; i < total_w_chunks; i += NT) {
            const int s = i / unit_code_chunks;
            const int p = i - s * unit_code_chunks;
            const int sl = slab0 + s;
            const bool ok = sl < n_slabs;
            const uint8_t* blk = weight + (size_t(sl) * blocks + b) * blk_bytes;
            const uint8_t* src = ok ? (blk + (reverse ? 0 : 32) + u * unit_code_bytes + p * 16) : weight;
            cp_async16_cg_pred(st + s * unit_code_bytes + p * 16, src, ok);
        }
        // 2. Load FP16 scale headers (SLABS * 2 x 16 B).
        if (tid < SLABS * 2) {
            const int s = tid >> 1, p = tid & 1;
            const int sl = slab0 + s;
            const bool ok = sl < n_slabs;
            const uint8_t* blk = weight + (size_t(sl) * blocks + b) * blk_bytes;
            const uint8_t* src = ok ? (blk + (reverse ? blk_bytes - 32 : 0) + p * 16) : weight;
            cp_async16_cg_pred(st + W_BYTES + s * 32 + p * 16, src, ok);
        }
        // 3. Load BN x 128 activations with 16-B XOR-swizzle (zero bank conflicts!).
        uint8_t* sx = st + W_BYTES + SC_BYTES;
        constexpr int total_x_chunks = BN * 8;
        const int g_col = ug * 128;
#pragma unroll
        for (int i = tid; i < total_x_chunks; i += NT) {
            const int c = i >> 3;
            const int p = i & 7;
            const int tok = first + c;
            const bool ok = tok < tokens;
            const int xp = p ^ (c & 7);
            cp_async16_cg_pred(sx + c * 128 + xp * 16, ok ? (q + size_t(tok) * k + g_col + p * 16) : q, ok);
        }
        cp_async_commit();
    };

    float sums[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        sums[nt][0] = 0.f; sums[nt][1] = 0.f; sums[nt][2] = 0.f; sums[nt][3] = 0.f;
    }

    if (total_units > 0) load_stage(0, 0);
    int stage = 0;

    for (int ug = 0; ug < total_units; ++ug) {
        cp_async_wait<0>();
        __syncthreads();
        if (ug + 1 < total_units) load_stage(ug + 1, stage ^ 1);

        const uint8_t* st = smem + stage * SB;
        const unsigned* codes = reinterpret_cast<const unsigned*>(st + warp * unit_code_bytes);
        const half* sc_ptr = reinterpret_cast<const half*>(st + W_BYTES + warp * 32);
        const uint8_t* sx = st + W_BYTES + SC_BYTES;

        const float lo = __half2float(sc_ptr[r]) * (Type == aif25 ? 0.5f : 1.0f);
        const float hi = __half2float(sc_ptr[r + 8]) * (Type == aif25 ? 0.5f : 1.0f);

        // Decode this warp's entire 16x128 slab unit ONCE into 16 registers (reused across all BN tokens!).
        unsigned a[4][4];
        if constexpr (is_ait) {
            const unsigned* tl = codes + t4 * ait_words;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned* tile = tl + 4 * j * ait_words;
                if constexpr (Type == ait2) {
                    ait2_levels8(tile[wa0], tile[wa1], sha, a[j][0], a[j][2]);
                    ait2_levels8(tile[wb0], tile[wb1], shb, a[j][1], a[j][3]);
                } else if constexpr (Type == ait4) {
                    ait4_levels8(tile[wa0], tile[wa1], a[j][0], a[j][2]);
                    ait4_levels8(tile[wb0], tile[wb1], a[j][1], a[j][3]);
                } else {
                    ait3_levels8(tile[wa0], tile[wa1], tile[wa2], sha, a[j][0], a[j][2]);
                    ait3_levels8(tile[wb0], tile[wb1], tile[wb2], shb, a[j][1], a[j][3]);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col4 = j * 32 + t4 * 4;
                a[j][0] = decode_unit_s8x4<Type>(codes, r, col4);
                a[j][1] = decode_unit_s8x4<Type>(codes, r + 8, col4);
                a[j][2] = decode_unit_s8x4<Type>(codes, r, col4 + 16);
                a[j][3] = decode_unit_s8x4<Type>(codes, r + 8, col4 + 16);
            }
        }

        // Two tiles at a time keep only eight integer accumulators live.
#pragma unroll
        for (int pr = 0; pr < PAIRS; ++pr) {
            constexpr int init = (Type == aif25 || Type == aif35) ? 0 : kMagicI2fBias;
            int p[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                p[nt][0] = init; p[nt][1] = init; p[nt][2] = init; p[nt][3] = init;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int xp_perm = (2 * j + (t4 >> 1)) ^ r;
                const int xp_b0 = (2 * j) ^ r;
                const int xp_b1 = (2 * j + 1) ^ r;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c = (pr * 2 + nt) * 8 + r;
                    if constexpr (is_ait) {
                        const uint2 xv = *reinterpret_cast<const uint2*>(sx + c * 128 + xp_perm * 16 + (t4 & 1) * 8);
                        mma_s8(p[nt], a[j][0], a[j][1], a[j][2], a[j][3], xv.x, xv.y);
                    } else {
                        const unsigned b0 = *reinterpret_cast<const unsigned*>(sx + c * 128 + xp_b0 * 16 + t4 * 4);
                        const unsigned b1 = *reinterpret_cast<const unsigned*>(sx + c * 128 + xp_b1 * 16 + t4 * 4);
                        mma_s8(p[nt], a[j][0], a[j][1], a[j][2], a[j][3], b0, b1);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int idx = pr * 2 + nt;
                const int tok0 = first + idx * 8 + 2 * t4;
                const float s0 = tok0 < tokens ? __ldg(&xs[size_t(tok0) * n_xs + ug]) : 0.f;
                const float s1 = (tok0 + 1) < tokens ? __ldg(&xs[size_t(tok0 + 1) * n_xs + ug]) : 0.f;
                if constexpr (Type == aif25) {
                    const int32_t m0 = tok0 < tokens ? __ldg(&xsum[size_t(tok0) * n_xs + ug]) : 0;
                    const int32_t m1 = (tok0 + 1) < tokens ? __ldg(&xsum[size_t(tok0 + 1) * n_xs + ug]) : 0;
                    sums[idx][0] = fmaf(magic_i2f(2 * p[nt][0] - 45 * m0), lo * s0, sums[idx][0]);
                    sums[idx][1] = fmaf(magic_i2f(2 * p[nt][1] - 45 * m1), lo * s1, sums[idx][1]);
                    sums[idx][2] = fmaf(magic_i2f(2 * p[nt][2] - 45 * m0), hi * s0, sums[idx][2]);
                    sums[idx][3] = fmaf(magic_i2f(2 * p[nt][3] - 45 * m1), hi * s1, sums[idx][3]);
                } else if constexpr (Type == aif35) {
                    const int32_t m0 = tok0 < tokens ? __ldg(&xsum[size_t(tok0) * n_xs + ug]) : 0;
                    const int32_t m1 = (tok0 + 1) < tokens ? __ldg(&xsum[size_t(tok0 + 1) * n_xs + ug]) : 0;
                    sums[idx][0] = fmaf(magic_i2f(p[nt][0] - 30 * m0), lo * s0, sums[idx][0]);
                    sums[idx][1] = fmaf(magic_i2f(p[nt][1] - 30 * m1), lo * s1, sums[idx][1]);
                    sums[idx][2] = fmaf(magic_i2f(p[nt][2] - 30 * m0), hi * s0, sums[idx][2]);
                    sums[idx][3] = fmaf(magic_i2f(p[nt][3] - 30 * m1), hi * s1, sums[idx][3]);
                } else {
                    sums[idx][0] = fmaf(magic_i2f_biased(p[nt][0]), lo * s0, sums[idx][0]);
                    sums[idx][1] = fmaf(magic_i2f_biased(p[nt][1]), lo * s1, sums[idx][1]);
                    sums[idx][2] = fmaf(magic_i2f_biased(p[nt][2]), hi * s0, sums[idx][2]);
                    sums[idx][3] = fmaf(magic_i2f_biased(p[nt][3]), hi * s1, sums[idx][3]);
                }
            }
        }
        stage ^= 1;
    }

    const int sl = slab0 + warp;
    if (sl >= n_slabs) return;
    const int y0 = rotary_row(sl * 16 + r, rotary);
    const int y1 = rotary_row(sl * 16 + r + 8, rotary);
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        const int tok0 = first + nt * 8 + 2 * t4;
        if (tok0 < tokens) {
            dst[size_t(tok0) * ld + y0] = sums[nt][0];
            dst[size_t(tok0) * ld + y1] = sums[nt][2];
        }
        if (tok0 + 1 < tokens) {
            dst[size_t(tok0 + 1) * ld + y0] = sums[nt][1];
            dst[size_t(tok0 + 1) * ld + y1] = sums[nt][3];
        }
    }
}

template <int Type, int SLABS, int BN>
void launch_prefill(const uint8_t* w, const int8_t* q, const float* xs, const int32_t* xsum,
                    int k, int n, int t, float* y, int ld, bool rotary, cudaStream_t s) {
    constexpr int smem_bytes = 2 * prefill_stage_bytes<Type, SLABS, BN>();
    // Opt-in shared memory is a per-device attribute, not a process-wide one-time setting.
    if constexpr (smem_bytes > 48 * 1024) {
        const auto rc = cudaFuncSetAttribute(prefill_imma_v4<Type, SLABS, BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    const dim3 grid((n / 16 + SLABS - 1) / SLABS, (t + BN - 1) / BN);
    prefill_imma_v4<Type, SLABS, BN><<<grid, SLABS * 32, smem_bytes, s>>>(w, q, xs, xsum, k, n, t, y, ld, rotary);
}

template <int Type>
void dispatch(const void* weights, const void* rotated, int k, int n, int t, float* y, int ld, bool rotary, cudaStream_t s, bool bf16) {
    constexpr int span = Type <= ait4 ? 512 : Type == ai65 ? 128 : 256;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* q = static_cast<const int8_t*>(rotated);
    const auto* xs = reinterpret_cast<const float*>(q + size_t(t) * k);
    const auto* xsum = reinterpret_cast<const int32_t*>(xs + size_t(t) * (k >> 7));
    const int blocks = k / span;
    // Never switch reduction order at a token-count boundary. A prompt may be split
    // anywhere, while a decode can share the next pass with other verification rows.
    if (!bf16 && n > 512) {
        if (t <= 32) launch_prefill<Type, 4, 32>(w, q, xs, xsum, k, n, t, y, ld, rotary, s);
        else if (t <= 64) launch_prefill<Type, 4, 64>(w, q, xs, xsum, k, n, t, y, ld, rotary, s);
        else launch_prefill<Type, Type == ait3 || Type >= aif25 ? 8 : 4, 128>(w, q, xs, xsum, k, n, t, y, ld, rotary, s);
        return;
    }
    // Exactly two finite addends per element, starting at +0; never a multi-way unordered reduction.
    const bool split_k = n <= 512 && blocks >= 8;
    if (split_k) {
        const int total = n * t;
        zero_dst_kernel<<<(total + 255) / 256, 256, 0, s>>>(y, n, ld, t);
    }
    if constexpr (Type <= ait4) {
        const auto run_ait = [&](auto kernel, int width) {
            const dim3 grid(n / 16, (t + width - 1) / width, split_k ? 2 : 1);
            kernel<<<grid, 128, 0, s>>>(w, q, xs, k, t, y, ld, rotary);
        };
        if (split_k) {
            if (t <= 8) run_ait(imma_ait_narrow<Type, 1, true>, 8);
            else if (t <= 16) run_ait(imma_ait_narrow<Type, 2, true>, 16);
            else run_ait(imma_ait_narrow<Type, 4, true>, 32);
        } else {
            if (t <= 8) run_ait(imma_ait_narrow<Type, 1, false>, 8);
            else if (t <= 16) run_ait(imma_ait_narrow<Type, 2, false>, 16);
            else run_ait(imma_ait_narrow<Type, 4, false>, 32);
        }
    } else {
        if (t <= 4) {
            const dim3 grid(n / 16, split_k ? 2 : 1);
            if constexpr (Type == ai65) {
                const auto run_ai65 = [&](auto kernel) { kernel<<<grid, 128, 0, s>>>(w, q, xs, k, t, y, ld, rotary); };
                if (split_k) {
                    if (t == 1) run_ai65(gemv_ai65_q8<1, true>);
                    else if (t == 2) run_ai65(gemv_ai65_q8<2, true>);
                    else run_ai65(gemv_ai65_q8<4, true>);
                } else {
                    if (t == 1) run_ai65(gemv_ai65_q8<1, false>);
                    else if (t == 2) run_ai65(gemv_ai65_q8<2, false>);
                    else run_ai65(gemv_ai65_q8<4, false>);
                }
            } else {
                const auto run_aif = [&](auto kernel) { kernel<<<grid, 128, 0, s>>>(w, q, xs, xsum, k, t, y, ld, rotary); };
                if (split_k) {
                    if (t == 1) run_aif(gemv_aif_q8<Type, 1, true>);
                    else if (t == 2) run_aif(gemv_aif_q8<Type, 2, true>);
                    else run_aif(gemv_aif_q8<Type, 4, true>);
                } else {
                    if (t == 1) run_aif(gemv_aif_q8<Type, 1, false>);
                    else if (t == 2) run_aif(gemv_aif_q8<Type, 2, false>);
                    else run_aif(gemv_aif_q8<Type, 4, false>);
                }
            }
            return;
        }
        const auto run_v = [&](auto kernel, int width) {
            const dim3 grid(n / 16, (t + width - 1) / width, split_k ? 2 : 1);
            kernel<<<grid, 128, 0, s>>>(w, q, xs, xsum, k, t, y, ld, rotary);
        };
        if (split_k) {
            if (t <= 8) run_v(verify_aif_ai65_imma<Type, 1, true>, 8);
            else if (t <= 16) run_v(verify_aif_ai65_imma<Type, 2, true>, 16);
            else run_v(verify_aif_ai65_imma<Type, 4, true>, 32);
        } else {
            if (t <= 8) run_v(verify_aif_ai65_imma<Type, 1, false>, 8);
            else if (t <= 16) run_v(verify_aif_ai65_imma<Type, 2, false>, 16);
            else run_v(verify_aif_ai65_imma<Type, 4, false>, 32);
        }
    }
}

}  // namespace

Rotated rotate_input(const void* input, bool bf16, int k, int t, void* scratch, void* stream, Activations format) {
    if (k <= 0 || k % 256 || t <= 0 || t > INT_MAX / k)
        throw std::invalid_argument("museglimmer: invalid ATX rotation geometry");
    const auto s = static_cast<cudaStream_t>(stream);
    const int groups = t * (k / 256), grid = (groups + 3) / 4;
    const auto run = [&]<class T>(const T* x) {
        if (format == Activations::Int8) rotate_kernel<T, true><<<grid, 128, 0, s>>>(x, scratch, groups, k, t);
        else rotate_kernel<T, false><<<grid, 128, 0, s>>>(x, scratch, groups, k, t);
    };
    if (bf16) run(static_cast<const __nv_bfloat16*>(input));
    else run(static_cast<const float*>(input));
    return {scratch, k, t, format, bf16};
}

void product_rotated(int type, const void* weights, Rotated x, int n, float* y, int ld, bool rotary, void* stream) {
    if (!row_bytes(type, x.k) || n <= 0 || n % (rotary ? 128 : 16) || ld < n || x.tokens <= 0 || x.tokens > INT_MAX / ld)
        throw std::invalid_argument("museglimmer: invalid ATX projection geometry");
    const auto s = static_cast<cudaStream_t>(stream);
    const auto run = [&]<int Type>() {
        if (x.format == Activations::Int8) dispatch<Type>(weights, x.data, x.k, n, x.tokens, y, ld, rotary, s, x.bf16);
        else fp16::dispatch<Type>(weights, x.data, x.k, n, x.tokens, y, ld, rotary, s);
    };
    switch (type) {
    case ait2: run.template operator()<ait2>(); break;
    case ait3: run.template operator()<ait3>(); break;
    case ait4: run.template operator()<ait4>(); break;
    case ai65: run.template operator()<ai65>(); break;
    case aif25: run.template operator()<aif25>(); break;
    case aif35: run.template operator()<aif35>(); break;
    }
}

void product(int type, const void* weights, const void* input, bool bf16, int k, int n, int t, float* y, int ld,
             bool rotary, void* scratch, void* stream, Activations format) {
    if (!row_bytes(type, k) || n <= 0 || n % (rotary ? 128 : 16) || ld < n || t <= 0 || t > INT_MAX / ld)
        throw std::invalid_argument("museglimmer: invalid ATX projection geometry");
    product_rotated(type, weights, rotate_input(input, bf16, k, t, scratch, stream, format), n, y, ld, rotary, stream);
}

}  // namespace basalt::models::museglimmer::atx
