// AmpInteger wire formats: JakeATX/llamAmpere v0.9.4, ggml-ai4.h, ggml-ai65nl.h,
// ggml-aif{25,35}v3.h. Decode only into the MMA fragments; no expanded weight cache.
#include "basalt/models/museglimmer/atx.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::models::museglimmer::atx {
namespace {

__device__ __constant__ unsigned signs[8] = {
    0x9e3779b9, 0x7f4a7c15, 0xf39cc060, 0x5ced2a1b, 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a};

// Eight registers per lane, one warp per group. The signs precede the butterfly
// on the input, equivalent to applying the inverse transform to every weight row.
template <class T>
__global__ void rotate(const T* x, half* dst, int groups) {
    const int lane = threadIdx.x % 32, g = blockIdx.x * 4 + threadIdx.x / 32;
    if (g >= groups) return;
    const int offset = g * 256 + lane;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = float(x[offset + j * 32]);
        v[j] = (signs[j] >> lane) & 1 ? -a : a;
    }
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(0xffffffff, v[j], d);
            v[j] = peer + (lane & d ? -v[j] : v[j]);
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
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[offset + j * 32] = __float2half_rn(v[j] * 0.0625f);
}

__device__ __forceinline__ unsigned pair(float x, float y) {
    const half2 h = __floats2half2_rn(x, y);
    return __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
}

__device__ __forceinline__ int level(unsigned u) {
    return int(__dp4a(u, 0x01010101u, 2u) >> 2) - 128;
}

__device__ __forceinline__ int nibbles(unsigned x) {
    return int((x >> 28) + ((x >> 24) & 15) + ((x >> 20) & 15) + ((x >> 16) & 15)) - 30;
}

__device__ __constant__ unsigned char magnitudes[45] = {
    1,3,5,7,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,47,49,51,54,56,59,61,
    64,67,70,73,76,79,82,86,90,94,98,103,108,114,121};
__device__ __constant__ unsigned char outliers[11] = {4,11,19,27,35,43,55,62,75,88,105};

// One pair in the rotated basis. Scales are applied after accumulation in FP32,
// so even the largest integer levels and the half-integer AIF25 levels are exact.
template <int Type>
__device__ __forceinline__ unsigned levels(const unsigned* codes, int row, int col) {
    if constexpr (Type <= ait4) {
        // An independent circular MSB-first stream per 16 x 8 tile. The 16-bit
        // state ends with the new bits, including for the first pair in a tile.
        constexpr int bits = Type - ait2 + 2, words = 4 * bits;
        constexpr unsigned mul = Type == ait2 ? 0xc3ccd12du : Type == ait3 ? 0x87d8d12du : 0xaa73876bu;
        const unsigned* tile = codes + (col / 8) * words;
        const int p = ((row * 8 + col % 8 + 1) * bits + 128 * bits - 16) % (128 * bits);
        const int w = p / 32;
        const unsigned v = __funnelshift_l(tile[w + 1 == words ? 0 : w + 1], tile[w], p & 31);
        return pair(level((v >> 16) * mul), level(((v >> (16 - bits)) & 65535) * mul));
    } else if constexpr (Type == ai65) {
        // Two 416-bit streams per row. The last pair ends exactly at the
        // boundary; never speculatively fetch a fourteenth word.
        const unsigned* h = codes + col / 64 * 13 * 16 + row;
        const int bit = (col % 64 / 2) * 13, i = bit / 32;
        const unsigned code = __funnelshift_r(h[i * 16], h[(i == 12 ? 0 : i + 1) * 16], bit & 31);
        const int u = code & 2047;
        int a, b;
        if (u < 2025) {
            a = magnitudes[u % 45]; b = magnitudes[u / 45];
        } else {
            a = u >= 2036 && u < 2047 ? outliers[u - 2036] : 127;
            b = u < 2036 ? outliers[u - 2025] : 127;
        }
        return pair(code & 2048 ? -a : a, code & 4096 ? -b : b);
    } else {
        // AIF V3 uses the opposite bit order and permutes pairs within 128 columns.
        constexpr int bits = Type == aif25 ? 5 : 7, words = 2 * bits;
        const unsigned* stream = codes + (col / 128 * 16 + row) * words;
        const int p = ((col & 12) << 2) | ((col & 96) >> 3) | ((col & 16) >> 3) | ((col & 2) >> 1);
        const int i = p * bits / 32;
        const unsigned state = __funnelshift_r(stream[i], stream[i + 1 == words ? 0 : i + 1], p * bits & 31) & 65535;
        if constexpr (Type == aif35) return pair(nibbles(state * 0xaa73876bu), nibbles(state * 0xc3ccd12du));
        const unsigned u = state * 0x87d8d12du;
        return pair(float((u >> 28) + ((u >> 24) & 15) + ((u >> 8) & 15)) - 22.5f,
                    float(((u >> 20) & 15) + ((u >> 16) & 15) + ((u >> 12) & 15)) - 22.5f);
    }
}

// m16n8k16 A=decoded levels, B=rotated activations. One CTA owns a slab and a
// tile of tokens. The same K partition and reduction order apply to a lone token,
// a prompt cut, and a replay, regardless of how many other columns are live.
constexpr int warps = 8;
template <int Type, int Groups>
__global__ void __launch_bounds__(32 * warps) multiply(const uint8_t* weight, const unsigned* x, int k, int tokens,
                                                       float* dst, int ld, bool rotary) {
    constexpr int span = Type <= ait4 ? 512 : Type == ai65 ? 128 : 256;
    constexpr int bytes = Type <= ait4 ? 32 + (Type - ait2 + 2) * 1024 : Type == ai65 ? 1696 : Type == aif25 ? 1312 : 1824;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = lane / 4, c = 2 * (lane % 4);
    const int first = blockIdx.y * Groups * 8;
    const int blocks = k / span;
    const uint8_t* slab = weight + size_t(blockIdx.x) * blocks * bytes;
    float sums[Groups][4] = {};
    for (int b = warp; b < blocks; b += warps) {
        const uint8_t* block = slab + b * bytes;
        const bool reverse = Type == ai65 && !(b & 1);
        const half* scale = reinterpret_cast<const half*>(block + (reverse ? bytes - 32 : 0));
        const unsigned* codes = reinterpret_cast<const unsigned*>(block + (reverse ? 0 : 32));
        const float lo = __half2float(scale[r]), hi = __half2float(scale[r + 8]);
        float part[Groups][4] = {};
#pragma unroll 2
        for (int start = 0; start < span; start += 16) {
            const int col = start + c;
            const unsigned a0 = levels<Type>(codes, r, col), a1 = levels<Type>(codes, r + 8, col);
            const unsigned a2 = levels<Type>(codes, r, col + 8), a3 = levels<Type>(codes, r + 8, col + 8);
#pragma unroll
            for (int j = 0; j < Groups; ++j) {
                const int t = first + 8 * j + r;
                const int i = (t * k + b * span + col) / 2;
                const unsigned x0 = t < tokens ? x[i] : 0, x1 = t < tokens ? x[i + 4] : 0;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+f"(part[j][0]), "+f"(part[j][1]), "+f"(part[j][2]), "+f"(part[j][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x0), "r"(x1));
            }
        }
#pragma unroll
        for (int j = 0; j < Groups; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) sums[j][q] += part[j][q] * (q < 2 ? lo : hi);
        }
    }
    __shared__ float partial[warps][Groups][4][32];
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) partial[warp][j][q][lane] = sums[j][q];
    }
    __syncthreads();
    if (warp >= Groups) return;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int t = first + warp * 8 + c + q % 2;
        int y = blockIdx.x * 16 + r + 8 * (q / 2);
        if (rotary) y = (y & ~127) + ((y & 127) >> 1) + ((y & 1) << 6);
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < warps; ++w) sum += partial[w][warp][q][lane];
        if (t < tokens) dst[t * ld + y] = sum;
    }
}

template <int Type>
void dispatch(const void* weights, const void* rotated, int k, int n, int t, float* y, int ld, bool rotary, cudaStream_t s) {
    const auto run = [&](auto kernel, int width) {
        const dim3 grid(n / 16, (t + width - 1) / width);
        kernel<<<grid, warps * 32, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const unsigned*>(rotated),
                                           k, t, y, ld, rotary);
    };
    if (t <= 8) run(multiply<Type, 1>, 8);
    else if (t <= 16) run(multiply<Type, 2>, 16);
    else if (t <= 32) run(multiply<Type, 4>, 32);
    else run(multiply<Type, 8>, 64);
}
}  // namespace

void product(int type, const void* weights, const void* input, bool bf16, int k, int n, int t, float* y, int ld,
             bool rotary, void* scratch, void* stream) {
    if (!row_bytes(type, k) || n <= 0 || n % (rotary ? 128 : 16) || ld < n || t <= 0)
        throw std::invalid_argument("museglimmer: invalid ATX projection geometry");
    const auto s = static_cast<cudaStream_t>(stream);
    const int groups = t * (k / 256), grid = (groups + 3) / 4;
    if (bf16) rotate<<<grid, 128, 0, s>>>(static_cast<const __nv_bfloat16*>(input), static_cast<half*>(scratch), groups);
    else rotate<<<grid, 128, 0, s>>>(static_cast<const float*>(input), static_cast<half*>(scratch), groups);
    switch (type) {
    case ait2: dispatch<ait2>(weights, scratch, k, n, t, y, ld, rotary, s); break;
    case ait3: dispatch<ait3>(weights, scratch, k, n, t, y, ld, rotary, s); break;
    case ait4: dispatch<ait4>(weights, scratch, k, n, t, y, ld, rotary, s); break;
    case ai65: dispatch<ai65>(weights, scratch, k, n, t, y, ld, rotary, s); break;
    case aif25: dispatch<aif25>(weights, scratch, k, n, t, y, ld, rotary, s); break;
    case aif35: dispatch<aif35>(weights, scratch, k, n, t, y, ld, rotary, s); break;
    }
}
}  // namespace basalt::models::museglimmer::atx
