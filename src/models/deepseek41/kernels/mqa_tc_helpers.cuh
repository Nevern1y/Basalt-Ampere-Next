// Shared FP16 tensor-core MMA and FP8/FP4 cache-row unpack helpers for DeepSeek-V4.1 sparse MQA kernels.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include "kernels/cuda/fp4_cvt.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::deepseek41::mqa_tc {

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void mma16816_hacc(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t codes, __half2 scale) {
    const __half2 h = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) codes, __NV_E4M3)), scale);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 e4m3x8_to_h8(uint32_t w0, uint32_t w1, __half2 scale) {
    uint32_t d0, d1, d2, d3;
    kernels::e4m3x4_f16x2(w0, d0, d1);
    kernels::e4m3x4_f16x2(w1, d2, d3);
    const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&d0), scale);
    const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&d1), scale);
    const __half2 v2 = __hmul2(*reinterpret_cast<const __half2*>(&d2), scale);
    const __half2 v3 = __hmul2(*reinterpret_cast<const __half2*>(&d3), scale);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&v0), *reinterpret_cast<const uint32_t*>(&v1),
                      *reinterpret_cast<const uint32_t*>(&v2), *reinterpret_cast<const uint32_t*>(&v3));
}

__device__ __forceinline__ uint4 fp4x8_to_h8(uint32_t codes, __half2 scale) {
    uint32_t d[4];
    kernels::e2m1x8_f16x2(codes, d);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&d[p]), scale);
        d[p] = *reinterpret_cast<const uint32_t*>(&v);
    }
    return make_uint4(d[0], d[1], d[2], d[3]);
}

// ---- t4: table-free PRMT/shift decoders, bit-exact vs the paths above on every value the writers can store --------
//
// E4M3 -> FP16 by shifting the code's bits into the wider format (as kernels/e4m3.cuh does, but two codes per word
// with one PRMT and two LOP3s): the half bits of value * 2^-8 are ((c & 0x80) << 8) | ((c & 0x7F) << 7), so the 2^8
// rides along into the scale (HMUL2 by 2^(sb-119) instead of 2^(sb-127)). Bit-identical to __nv_cvt_fp8x2_to_halfraw2
// + HMUL2 for every code but the NaN pair (0x7F/0xFF, which E4M3 writers clamp away with SATFINITE) and for every
// UE8M0 scale byte but [95,102] and [135,142], where the old path flushes the scale to zero or overflows it to inf
// before the multiply; put_fp8's scale is 2^ceil(log2(max(amax,1e-4)/448)), so its byte is >= 105 and >= 135 needs
// amax > 57344.
// E2M1 -> FP16 by PRMT byte tables: the eight magnitudes 0,.5,1,1.5,2,3,4,6 are 0x0000,0x3800,0x3C00,0x3E00,
// 0x4000,0x4200,0x4400,0x4600, whose low bytes are all zero, so one PRMT picks the high byte per nibble, the code's
// sign XORs into it, and the half is the byte pair (high, 0). Exact for all 16 codes including -0, times the E4M3
// scale exact too (at most 6 significant bits, between 2^-10 and 2688).

__device__ __forceinline__ uint32_t hmul2u(uint32_t a, __half2 b) {
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&a), b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// two E4M3 codes (bytes 0,1 of w under sel 0x4140, bytes 2,3 under 0x4342) -> the half2 of value * 2^-8
__device__ __forceinline__ uint32_t e4m3x2_raw(uint32_t w, uint32_t sel) {
    const uint32_t t = __byte_perm(w, 0u, sel);   // one code in each half's low byte
    return (((t << 1) & 0x01000100u) | (t & 0x007F007Fu)) << 7;
}

// 16 E4M3 codes as a uint4 with the row's UE8M0 scale byte -> 16 halves; pass 2^(sb-119) (the 2^8 folded in).
__device__ __forceinline__ uint4 e4m3x16_to_h16(uint4 w, __half2 s8) {
    return make_uint4(hmul2u(e4m3x2_raw(w.x, 0x4140u), s8), hmul2u(e4m3x2_raw(w.x, 0x4342u), s8),
                      hmul2u(e4m3x2_raw(w.y, 0x4140u), s8), hmul2u(e4m3x2_raw(w.y, 0x4342u), s8));
}
__device__ __forceinline__ uint4 e4m3x16_to_h16_b(uint4 w, __half2 s8) {   // the uint4's second half
    return make_uint4(hmul2u(e4m3x2_raw(w.z, 0x4140u), s8), hmul2u(e4m3x2_raw(w.z, 0x4342u), s8),
                      hmul2u(e4m3x2_raw(w.w, 0x4140u), s8), hmul2u(e4m3x2_raw(w.w, 0x4342u), s8));
}

// the two E4M3 scale bytes of an FP4 row word as the FP16 pair {s_lo, s_hi} (exact but the NaN codes, see above)
__device__ __forceinline__ __half2 e4m3x2_scale(uint32_t sc16) {
    const uint32_t raw = e4m3x2_raw(sc16, 0x4140u);
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&raw), __float2half2_rn(256.0f));
    return h;
}

// 8 E2M1 codes in the 8 nibbles of codes -> 4 half2 words of value * scale, 20 instructions.
__device__ __forceinline__ uint4 e2m1x8_to_h8(uint32_t codes, __half2 scale) {
    const uint32_t TH_L = 0x3E3C3800u, TH_H = 0x46444240u;   // high bytes of the eight magnitudes
    const uint32_t hi = codes >> 16;                          // codes 4..7 in nibbles 0..3
    const uint32_t s0 = __byte_perm(0x80808080u, 0u, ((~(codes >> 3)) & 0x1111u) << 2);   // 0x80 per negative code
    const uint32_t s1 = __byte_perm(0x80808080u, 0u, ((~(hi >> 3)) & 0x1111u) << 2);
    const uint32_t h0 = __byte_perm(TH_L, TH_H, codes) ^ s0;
    const uint32_t h1 = __byte_perm(TH_L, TH_H, hi) ^ s1;
    return make_uint4(hmul2u(__byte_perm(h0, 0u, 0x1504u), scale), hmul2u(__byte_perm(h0, 0u, 0x3726u), scale),
                      hmul2u(__byte_perm(h1, 0u, 0x1504u), scale), hmul2u(__byte_perm(h1, 0u, 0x3726u), scale));
}

}  // namespace basalt::models::deepseek41::mqa_tc
