// Fixed-size, independently decodable groups in the orthonormal attention basis.
// No inter-token error state: a rejected branch can never change a surviving cell.
#pragma once

#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace basalt::kernels::rotated {

// The first absolute maximum escapes to FP16 (code -8). In each quartet,
// keep the least costly INT4 round and compensate the three larger errors
// with signed INT8 refinements. The peak also supplies the common scale.
struct alignas(16) Block {
    uint16_t peak, coarse_at;
    uint32_t coarse;
    int8_t fine[3][8];
};
static_assert(sizeof(Block) == 32);

#if defined(__CUDACC__)
__device__ __forceinline__ float maximum(float x) {
#pragma unroll
    for (int s = 16; s; s >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, s));
    return x;
}

// One warp writes one group. Strict ties go to the first channel, including on zero blocks.
__device__ __forceinline__ void store(Block* dst, float x, int lane) {
    constexpr unsigned all = 0xffffffffu;
    const float a = fabsf(x);
    const float largest = maximum(a);
    const int first = max(0, __ffs(__ballot_sync(all, a == largest)) - 1);
    const __half peak = __float2half_rn(__shfl_sync(all, x, first));
    const float scale = fabsf(__half2float(peak));
    const float u = scale > 0 ? __fdiv_rn(126.f * x, scale) : 0.f;
    const int base = 18 * max(-7, min(7, __float2int_rn(u / 18.f)));
    const float residual = u - base;
    const float error = lane == first ? -1.f : fabsf(residual);
    float best = error;
#pragma unroll
    for (int s = 1; s < 4; s <<= 1) best = fminf(best, __shfl_xor_sync(all, best, s));
    const int i = lane & 3, group = lane / 4;
    const unsigned winners = __ballot_sync(all, error == best);
    const int chosen = max(0, __ffs((winners >> (4 * group)) & 15u) - 1);
    const int refined = max(-126, min(126, base + __float2int_rn(residual)));
    if (i != chosen) dst->fine[i - (i > chosen)][group] = (int8_t) refined;
    const unsigned code = lane == first ? 8u : (unsigned) (base / 18) & 15u;
    unsigned word = i == chosen ? (code | ((unsigned) chosen << 4)) : 0;
    word = __shfl_sync(all, word, chosen, 4);
    unsigned indices = (word >> 4) << (2 * group), codes = (word & 15u) << (4 * group);
#pragma unroll
    for (int s = 4; s < 32; s <<= 1) {
        indices |= __shfl_xor_sync(all, indices, s);
        codes |= __shfl_xor_sync(all, codes, s);
    }
    if (!lane) {
        dst->peak = __half_as_ushort(peak);
        dst->coarse_at = (uint16_t) indices;
        dst->coarse = codes;
    }
}

__device__ __forceinline__ uint4 load8(const Block& b, int octet) {
    const __half peak = __ushort_as_half(b.peak);
    const float d = fabsf(__half2float(peak)) * (1.f / 126);
    uint4 out;
    auto* h = reinterpret_cast<__half*>(&out);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int g = 2 * octet + j;
        const unsigned at = (b.coarse_at >> (2 * g)) & 3u;
        const int c = (int) ((b.coarse >> (4 * g)) & 15u);
        const __half low = c == 8 ? peak : __float2half_rn((float) (((c ^ 8) - 8) * 18) * d);
        const __half a = __float2half_rn(b.fine[0][g] * d), m = __float2half_rn(b.fine[1][g] * d);
        const __half z = __float2half_rn(b.fine[2][g] * d);
        h[4 * j] = at == 0 ? low : a;
        h[4 * j + 1] = at == 1 ? low : at == 0 ? a : m;
        h[4 * j + 2] = at == 2 ? low : at == 3 ? z : m;
        h[4 * j + 3] = at == 3 ? low : z;
    }
    return out;
}

// Scores and the online softmax maximum are in log2 units. Skip only complete
// historical tiles. Each dropped term is < 2^-10 / n times an already retained
// term. Summing over the whole row (even across splits) bounds omitted mass
// relative to the *stored* keys, not to an unquantized model. Never evict keys.
__device__ __forceinline__ bool negligible(int64_t start, int width, int64_t n, float tile_max, float prior) {
    return start >= 128 && start + width <= n - 256 && isfinite(prior) && isfinite(tile_max) &&
           tile_max < prior - (float) (10 + 32 - __clz((unsigned) (n - 1)));
}
#endif
}  // namespace basalt::kernels::rotated
