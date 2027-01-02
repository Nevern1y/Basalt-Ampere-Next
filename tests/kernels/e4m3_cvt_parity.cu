// tests/kernels/e4m3_cvt_parity.cu - the FP8 E4M3 conversions to FP16 and FP32 (basalt/kernels/e4m3.cuh, and the four-code
// form of kernels/cuda/fp4_cvt.cuh) against cuda_fp8.h's and against the host's values: every pair of codes, in each half
// of the word, bit for bit.  The two NaN codes are left out: e4m3.cuh does not keep them.  Exit 77 without a GPU.
#include "basalt/kernels/e4m3.cuh"
#include "kernels/cuda/fp4_cvt.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr int kN = 1 << 16;
constexpr int kOut = 6;

__device__ uint32_t bits(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

// i: two codes; the other half of the word holds different ones, which must not matter
__global__ void convert(uint32_t* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t* o = out + kOut * i;
    uint32_t unused;
    o[0] = bits(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) i, __NV_E4M3)));
    o[1] = bits(bk::e4m3x2_f16x2(i | ~i << 16));
    bk::e4m3x4_f16x2(i | ~i << 16, o[2], unused);
    bk::e4m3x4_f16x2(i << 16 | (~i & 0xFFFFu), unused, o[3]);
    o[4] = __float_as_uint(bk::e4m3_f32(i & 0xFFu));
    o[5] = __float_as_uint(bk::e4m3_f32(i >> 8));
}

float value(uint32_t code) {
    const int e = (code >> 3) & 15, m = code & 7;
    const float v = std::ldexp((float) (e ? 8 + m : m), (e ? e : 1) - 10);
    return code & 0x80u ? -v : v;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    uint32_t* d;
    std::vector<uint32_t> o((size_t) kOut * kN);
    if (cudaMalloc(&d, o.size() * 4) != cudaSuccess) return 77;
    convert<<<kN / 256, 256>>>(d);
    if (cudaMemcpy(o.data(), d, o.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    int fails = 0, checked = 0;
    for (uint32_t i = 0; i < (uint32_t) kN; ++i)
        for (int half = 0; half < 2; ++half) {
            const uint32_t code = (i >> (8 * half)) & 0xFFu;
            if ((code & 0x7Fu) == 0x7Fu) continue;
            const uint32_t* r = &o[(size_t) kOut * i];
            const float f = value(code);
            uint32_t f32;
            std::memcpy(&f32, &f, 4);
            // every code but 0 is a normal FP16 number: the exponent moves by 127 - 15
            const uint32_t f16 = (f32 >> 16 & 0x8000u) | (f == 0.0f ? 0u : ((f32 & 0x7FFFFFFFu) - (112u << 23)) >> 13);
            bool ok = r[4 + half] == f32;
            for (int k = 0; k < 4; ++k) ok &= ((r[k] >> (16 * half)) & 0xFFFFu) == f16;
            ++checked;
            if (!ok && fails++ < 8)
                std::printf("FAIL code 0x%02x half %d: toolkit %08x, pair %08x, four %08x %08x, f32 %08x, host %04x %08x\n",
                            code, half, r[0], r[1], r[2], r[3], r[4 + half], f16, f32);
        }
    std::printf("%s: %d of %d codes differ\n", fails ? "FAIL" : "OK", fails, checked);
    return fails ? 1 : 0;
}
