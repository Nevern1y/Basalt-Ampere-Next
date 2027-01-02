// include/basalt/kernels/kv_fp4.cuh - NVFP4 K/V rows (KvInt8::fp4): an E4M3 scale per 16 values and E2M1 codes, and the
// normalized 256-point Hadamard transform the keys are turned by.  Device inlines only.
#pragma once

#include "basalt/kernels/e2m1.cuh"
#include "basalt/kernels/e4m3.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::kernels {

// the nearest E4M3 code, ties to even, saturated at +-448
__device__ __forceinline__ uint32_t kv4_e4m3_code(float v) {
    return (uint32_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float kv4_e4m3_value(uint32_t q) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) q, __NV_E4M3)));
}

// the nearest E2M1 code (magnitudes 0 .5 1 1.5 2 3 4 6 as 0..7, bit 3 the sign), ties to even
__device__ __forceinline__ uint32_t kv4_e2m1_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

// an E2M1 code's value times 2^-14: sign, exponent and mantissa bit land on an fp16's bits 15 and 11..9 (exact)
__device__ __forceinline__ float kv4_e2m1_value14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}

// The largest magnitude over the 16 consecutive lanes that hold v (lane groups of 16).
__device__ __forceinline__ float kv4_amax16(float v) {
    float a = fabsf(v);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o, 16));
    return a;
}

// The E4M3 scale byte of a group whose largest |value| is amax (the floor keeps an all-zero group's scale finite).
__device__ __forceinline__ uint32_t kv4_group_scale(float amax) {
    return kv4_e4m3_code(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f);
}

// The code v rounds to against a decoded group scale s.
__device__ __forceinline__ uint32_t kv4_group_code(float v, float s) {
    return kv4_e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f));
}

// The squared error of v read back from its code against scale s: the code is the nearest, so it is the square of the least
// distance to a code's value. The products are exact, so this has the bits of kv4_group_code's own error without its
// division; the square is rounded on its own (never fused into a sum), so every lane of a group adds the same numbers.
__device__ __forceinline__ float kv4_sq_error(float v, float s) {
    const float a = fabsf(v);
    const float lo = fminf(fminf(a, fabsf(fmaf(-0.5f, s, a))), fminf(fabsf(fmaf(-1.0f, s, a)), fabsf(fmaf(-1.5f, s, a))));
    const float hi = fminf(fminf(fabsf(fmaf(-2.0f, s, a)), fabsf(fmaf(-3.0f, s, a))),
                           fminf(fabsf(fmaf(-4.0f, s, a)), fabsf(fmaf(-6.0f, s, a))));
    const float r = fminf(lo, hi);
    return __fmul_rn(r, r);
}

// The E4M3 scale byte with the least squared error for a group of 16 whose largest |value| is amax: the codes from one
// below kv4_group_scale's to six above it (clamped to 1..0x7E), a tie to the smaller. kv4_group_scale's own code is
// among them, so no group reads back worse than with it. The group is 16 / D consecutive lanes holding D consecutive
// values each; the errors are summed pairwise from neighbours up, so the byte does not depend on D and every lane gets
// the same one.
template <int D>
__device__ __forceinline__ uint32_t kv4_best_scale(const float (&v)[D], float amax) {
    static_assert(D == 1 || D == 2 || D == 4 || D == 8 || D == 16, "a group is 16 values");
    const uint32_t base = kv4_group_scale(amax);
    uint32_t best = base;
    float least = INFINITY;
#pragma unroll 1
    for (int k = -1; k <= 6; ++k) {
        // clamped, not skipped: a warp's groups differ in base, and all of them must reach the shuffles together
        const uint32_t c = (uint32_t) min(max((int) base + k, 1), 0x7E);
        const float s = kv4_e4m3_value(c);
        float e[D];
#pragma unroll
        for (int i = 0; i < D; ++i) e[i] = kv4_sq_error(v[i], s);
#pragma unroll
        for (int n = D / 2; n > 0; n >>= 1)
#pragma unroll
            for (int i = 0; i < n; ++i) e[i] = __fadd_rn(e[2 * i], e[2 * i + 1]);
#pragma unroll
        for (int o = 1; o < 16 / D; o <<= 1) e[0] = __fadd_rn(e[0], __shfl_xor_sync(0xffffffffu, e[0], o));
        if (e[0] < least) {
            least = e[0];
            best = c;
        }
    }
    return best;
}

// Eight values from four code bytes (value 2i in byte i's low nibble) and their group's scale byte, as fp16: each code
// times its E4M3 scale is exact in fp16 (no rounding).
__device__ __forceinline__ uint4 kv4_decode8(uint32_t codes, uint32_t scale_byte) {
    __half sc = __low2half(e4m3x2_f16x2(scale_byte));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // e4m3x2_f16x2 gives the two NaN codes a finite value here: a NaN scale stays a NaN in every value of its group
    if ((scale_byte & 0x7Fu) == 0x7Fu) sc = __ushort_as_half(0x7FFF);
#endif
    return e2m1x8_scaled(codes, sc);
}

// The normalized Hadamard transform of 256 values: orthonormal and its own inverse. Both forms add the same pairs in the
// same order, so they give the same bits.
//
// Of a block, one value a thread, through shared memory `xs` (256 floats): every thread d of the block (lane d % 32) calls
// it and gets its transformed value. xs may be read until the block's next barrier.
__device__ __forceinline__ float kv4_hadamard256(float y, float* xs, int d) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, y, o);
        y = (d & o) ? other - y : y + other;
    }
    __syncthreads();   // xs may still be read by the caller's previous step
    xs[d] = y;
    __syncthreads();
    // the eight warps' values of this lane: a thread adds up its own sum of them
    const int w = d >> 5;
    float t[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) t[j] = xs[(d & 31) + 32 * j];
#pragma unroll
    for (int n = 4, bit = 1; n > 0; n >>= 1, bit <<= 1)
#pragma unroll
        for (int j = 0; j < n; ++j) t[j] = (w & bit) ? t[2 * j] - t[2 * j + 1] : t[2 * j] + t[2 * j + 1];
    return t[0] * 0.0625f;
}

// Of a warp, without a barrier: lane l holds values 8 l .. 8 l + 7.
__device__ __forceinline__ void kv4_hadamard256_warp(float (&v)[8], int lane) {
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & h)) {
                const float a = v[i], b = v[i | h];
                v[i] = a + b;
                v[i | h] = a - b;
            }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], o);
            v[i] = (lane & o) ? other - v[i] : v[i] + other;
        }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

}  // namespace basalt::kernels
