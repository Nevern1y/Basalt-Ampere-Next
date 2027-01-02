#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels::e4m3 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
// For finite E4M3, moving the sign and shifting the other seven bits gives
// exactly value * 2^-8 in FP16, including subnormals (bias 7 vs 15).
template <unsigned Perm>
__device__ __forceinline__ unsigned half_pair(unsigned w) {
    const unsigned u = __byte_perm(w, 0u, Perm);
    return ((u & 0x00800080u) << 8) | ((u & 0x007f007fu) << 7);
}

__device__ __forceinline__ void mma_k16(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                        unsigned b) {
    // Splitting low/high pairs permutes K identically for both operands.
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(half_pair<0x4140>(a0)), "r"(half_pair<0x4140>(a1)),
                   "r"(half_pair<0x4342>(a0)), "r"(half_pair<0x4342>(a1)),
                   "r"(half_pair<0x4140>(b)), "r"(half_pair<0x4342>(b)));
}
inline constexpr float kProductScale = 65536.0f;
#else
inline constexpr float kProductScale = 1.0f;
#endif

// Keep zero-initialized prefill tiles scaled throughout the K loop; fold
// kProductScale into the activation scale once in the epilogue.
__device__ __forceinline__ void mma_scaled(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                           unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mma_k16(c0, c1, c2, c3, a0, a1, b0);
    mma_k16(c0, c1, c2, c3, a2, a3, b1);
#else
    __trap();
#endif
}

}  // namespace basalt::kernels::e4m3
