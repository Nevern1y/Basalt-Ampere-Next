// include/basalt/kernels/e2m1.cuh - E2M1 codes to FP16, exactly. Device inlines only.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j]
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    // the conversions (only on the arch- and family-specific targets) read the bytes in place, no shifts
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#else
    // no table in memory: an E2M1 value as f16 has a zero low byte, so a byte permute looks up the high ones (four codes a
    // permute, three bits each) and a second one spreads them; the signs come from the codes' top bits
    const uint32_t m0 = __byte_perm(0x3e3c3800u, 0x46444240u, w & 0x7777u), m1 = __byte_perm(0x3e3c3800u, 0x46444240u, (w >> 16) & 0x7777u);
    const uint32_t v = w << 4;
    d[0] = __byte_perm(m0, 0u, 0x1404u) | (__byte_perm(v, w, 0x4000u) & 0x80008000u);
    d[1] = __byte_perm(m0, 0u, 0x3424u) | (__byte_perm(v, w, 0x5010u) & 0x80008000u);
    d[2] = __byte_perm(m1, 0u, 0x1404u) | (__byte_perm(v, w, 0x6020u) & 0x80008000u);
    d[3] = __byte_perm(m1, 0u, 0x3424u) | (__byte_perm(v, w, 0x7030u) & 0x80008000u);
#endif
}

// Eight E2M1 codes as above times one fp16 scale. A code times an E4M3 scale has at most six significant bits, so the
// product is exact.
__device__ __forceinline__ uint4 e2m1x8_scaled(uint32_t w, __half scale) {
    uint32_t d[4];
    e2m1x8_f16x2(w, d);
    const __half2 s = __half2half2(scale);
    __half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __hmul2(*reinterpret_cast<const __half2*>(&d[j]), s);
    return *reinterpret_cast<const uint4*>(h);
}

}  // namespace basalt::kernels
