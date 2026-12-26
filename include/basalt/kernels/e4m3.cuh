#pragma once
// E4M3 codes to FP16 and FP32, exactly.  From sm_89 on the conversion is one instruction; below it cuda_fp8.h normalises
// each code in a loop, which costs more than the product the code goes into.  Here the code's bits are shifted into the
// wider format's exponent and mantissa and a power of two moves the exponent bias, which also normalises subnormals.
// Every code but the two NaNs (0x7F, 0xFF: 480 and -480 here) has the value cuda_fp8.h gives it.  Not for a file built
// with --use_fast_math below sm_89: it flushes the subnormals.

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::kernels {

/// Two codes (the low 16 bits, the lower byte the lower half) as an FP16 pair.
__device__ __forceinline__ __half2 e4m3x2_f16x2(uint32_t codes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    return __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (codes & 0xFFFFu), __NV_E4M3));
#else
    const uint32_t t = __byte_perm(codes, 0u, 0x4140u);   // a code in each half
    const uint32_t bits = (t & 0x00800080u) << 8 | (t & 0x007F007Fu) << 7;
    return __hmul2(*reinterpret_cast<const __half2*>(&bits), __half2half2(__ushort_as_half(0x5C00)));   // 2^(15 - 7)
#endif
}

/// One code as FP32.
__device__ __forceinline__ float e4m3_f32(uint32_t code) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3)));
#else
    return __uint_as_float((code & 0x80u) << 24 | (code & 0x7Fu) << 20) * 0x1p120f;   // 2^(127 - 7)
#endif
}

}  // namespace basalt::kernels
