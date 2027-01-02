// Dense EXL3. In memory, one output pair spans all its input tiles. The original FP16 scales follow the trellis.
#include "basalt/models/museglimmer/exl3.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "../../../kernels/cuda/stq_pair_common.cuh"
#include <stdexcept>
#include <cuda_bf16.h>
#include <algorithm>

namespace basalt::models::museglimmer {
namespace {
namespace bk = basalt::kernels;
namespace sq = bk::stq_detail;

// Half-bit rates alternate floor and ceil bits per step.
__device__ constexpr int step_end(int k2, int t) { return (t + 1) * k2 / 2; }

template<class Input>
__global__ void input_rows(const Input* x, const half* suh, half* scratch, int k) {
    __shared__ float sm[128];
    const int i = threadIdx.x, col = blockIdx.x * 128 + i, at = blockIdx.y * k + col;
    // Each MMA input operand spans eight features of eight tokens. Make the 32 lane loads contiguous.
    const int packed = (col / 16 * gridDim.y + blockIdx.y) * 16 + sq::frag_pos(i & 15);
    scratch[packed] = __float2half_rn(sq::fwht128(float(x[at]) * __half2float(suh[col]), sm, i));
}

__device__ __forceinline__ uint32_t values(uint32_t s0, uint32_t s1) {
    // The byte sums are the mantissas of 1024 + sum in half precision.
    const auto a = __dp4a(s0 * bk::cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    const auto b = __dp4a(s1 * bk::cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    const uint32_t v = __byte_perm(a, b, 0x5410);
    uint32_t h;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(h) : "r"(v), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    return h;
}

__device__ __forceinline__ uint32_t extract16(uint32_t v, int shift) {
    if (shift < 8) return (v >> shift) & 0xffffu;
    return __byte_perm(v >> (shift - 8), 0, 0x4421);
}

// Each warp sees the original sequence of input tiles j = warp, warp + 4, ...
// The separate weight layout makes that sequence contiguous. Issue the next
// copy into alternate shared storage while the current one is being decoded.
template<int K2>
__device__ __forceinline__ void decode_states(const uint32_t* tile, int lane, uint32_t (&state)[8]) {
    constexpr int words = 4 * K2;
    if constexpr (K2 <= 4) {
        constexpr int length = step_end(K2, 7);
        const int hi = ((lane + 1) * length - 1) >> 5;
        const int lo = hi ? hi - 1 : words - 1;
        const auto v = __funnelshift_r(tile[hi], tile[lo], (hi + 1) * 32 - (lane + 1) * length);
#pragma unroll
        for (int i = 0; i < 8; ++i) state[i] = extract16(v, length - step_end(K2, i));
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int pos = step_end(K2, 8 * lane + 4 * g + 3);
            const int hi = (pos - 1) >> 5;
            const auto v = __funnelshift_r(tile[hi], tile[hi ? hi - 1 : words - 1], (hi + 1) * 32 - pos);
#pragma unroll
            for (int i = g * 4; i < g * 4 + 4; ++i)
                state[i] = extract16(v, step_end(K2, 4 * g + 3) - step_end(K2, i));
        }
    }
}

template<int K2>
__device__ __forceinline__ void unpack(const uint32_t* tile, int lane, uint32_t (&a)[4]) {
    uint32_t state[8];
    decode_states<K2>(tile, lane, state);
    a[0] = values(state[0], state[1]);
    a[1] = values(state[4], state[5]);
    a[2] = values(state[2], state[3]);
    a[3] = values(state[6], state[7]);
}

// A block decodes a single rate. All specializations reuse the same
// double buffer, then overlay the four warp partials for reduction.
template<int Words>
union __align__(16) DenseCache {
    uint32_t slab[4][2][Words];
    float part[4][2][4][32];
};
static_assert(sizeof(DenseCache<128>) == 4096);

template<int K2, int Groups, int Tiles, int Words>
__device__ __forceinline__ void dense_block(DenseCache<Words>& cache, int block, const uint32_t* w, const uint2* x,
                                            float* y, float* tail, int ld, int tokens, int k, int rows, int padded,
                                            int origin = 0) {
    constexpr int warps = 4, tile_words = 4 * K2, tiles = Tiles;
    static_assert(tiles * tile_words * 2 <= Words && Words <= 128);
    auto& slab = cache.slab;
    auto& part = cache.part;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tok = Groups * 8 * blockIdx.y + (lane >> 2);
    const int count = k / (16 * warps);
    const auto* base = reinterpret_cast<const uint4*>(w) + (size_t(block - origin) * warps + warp) * count * 2 * K2;
    const auto fetch = [&](int slot, int j) {
        auto* dst = reinterpret_cast<uint4*>(slab[warp][slot]);
        if (lane < tiles * 2 * K2) sq::cp_async_cg_16(dst + lane, base + j * 2 * K2 + lane);
    };

    fetch(0, 0);
    sq::cp_async_commit();
    float v[Groups][2][4] = {};
    int slot = 0;
#pragma unroll 1
    for (int start = 0; start < count; start += tiles) {
        if (start + tiles < count) fetch(slot ^ 1, start + tiles);
        // An empty final group lets the same wait retire the preceding loads.
        sq::cp_async_commit();
        sq::cp_async_wait<1>();
        __syncwarp();
#pragma unroll
        for (int i = 0; i < tiles; ++i) {
            const int j = (start + i) * warps + warp;
            uint2 xin[Groups];
#pragma unroll
            for (int h = 0; h < Groups; ++h) {
                const int idx = min(tok + 8 * h, tokens - 1);
                xin[h] = __ldg(x + (j * tokens + idx) * 4 + (lane & 3));
            }
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                uint32_t a[4];
                unpack<K2>(slab[warp][slot] + (i * 2 + z) * tile_words, lane, a);
#pragma unroll
                for (int h = 0; h < Groups; ++h) sq::mma16816(v[h][z], a, xin[h].x, xin[h].y);
            }
        }
        __syncwarp();
        slot ^= 1;
    }
    sq::cp_async_wait<0>();
    // All copies have retired. Reuse their space for one reduction at a
    // time, keeping the same pairwise FP32 summation order for every width.
#pragma unroll
    for (int h = 0; h < Groups; ++h) {
        __syncthreads();
#pragma unroll
        for (int z = 0; z < 2; ++z)
#pragma unroll
            for (int j = 0; j < 4; ++j) part[warp][z][j][lane] = v[h][z][j];
        __syncthreads();
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int row = Groups * 8 * blockIdx.y + 8 * h + 2 * (lane & 3) + (warp & 1);
            if (row >= tokens) continue;
            const int n = 32 * block + 16 * z + (lane >> 2) + (warp / 2) * 8;
            const float total = (part[0][z][warp][lane] + part[1][z][warp][lane]) +
                                (part[2][z][warp][lane] + part[3][z][warp][lane]);
            if (n < rows) y[row * ld + n] = total;
            else tail[row * (padded - rows) + n - rows] = total;
        }
    }
}

template<int K2, int Groups, int Tiles = 2>
__global__ void __launch_bounds__(128, 4) dense(const uint32_t* w, const uint2* x, float* y, float* tail, int ld, int tokens, int k, int rows, int padded, Exl3Tail resident) {
    const int first = resident.first_row / 32;
    const bool cached = resident.data && int(blockIdx.x) >= first;
    const auto* part = cached ? static_cast<const uint32_t*>(resident.data) : w;
    __shared__ DenseCache<8 * K2 * Tiles> cache;
    dense_block<K2, Groups, Tiles>(cache, blockIdx.x, part, x, y, tail, ld, tokens, k, rows, padded, cached ? first : 0);
}

// INT8 block-pair layout and trellis conversion adapted from Ember Engine,
// Copyright (c) 2026 Kryzern, MIT. See THIRD_PARTY_LICENSES.
template<class T> struct alignas(8) Four { T a[4]; };

__device__ __forceinline__ void draft_fwht(float (&v)[4], int lane) {
#pragma unroll
    for (int delta = 1; delta < 4; delta *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j & delta) continue;
            const float a = v[j], b = v[j + delta];
            v[j] = a + b;
            v[j + delta] = a - b;
        }
    }
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[j], b = __shfl_xor_sync(0xffffffffu, a, delta);
            v[j] = (lane & delta) ? b - a : a + b;
        }
    }
}

__device__ __forceinline__ float draft_warp_max(float a) {
#pragma unroll
    for (int d = 16; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d));
    return a;
}

// The pairs in the loader's layout are four input tiles apart. Keep both
// words of one lane's MMA operand together, with token rows contiguous.
template<int K, int Warps, class Scalar>
__global__ void rotate_i8(const Four<Scalar>* x, const half* sa, const half* sb,
                             int8_t* codes, float* scales, int tokens) {
    constexpr int groups = K / 128, iters = (groups + Warps - 1) / Warps;
    const int row = blockIdx.x, w = threadIdx.x / 32, lane = threadIdx.x & 31;
    const auto* s = reinterpret_cast<const Four<half>*>(blockIdx.y ? sb : sa);
    float v[iters][4], amax = 0.f;
#pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int group = it * Warps + w;
        if (group >= groups) continue;
        const int i = group * 32 + lane;
        const auto scale = s[i];
        const auto value = x[row * (K / 4) + i];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[it][j] = float(value.a[j]) * __half2float(scale.a[j]);
        draft_fwht(v[it], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[it][j]));
    }
    __shared__ float maxima[Warps];
    amax = draft_warp_max(amax);
    if (!lane) maxima[w] = amax;
    __syncthreads();
    amax = draft_warp_max(lane < Warps ? maxima[lane] : 0.f);
    // Keep only an activation scale per row. The first 1/sqrt(128)
    // from the transform and the weight codebook scale are applied
    // once to the integral result, before the output transform.
    const float d = amax > 0.f ? amax / 127.f : 1.f;
    if (!threadIdx.x)
        scales[blockIdx.y * tokens + row] = d * (0.08838834764831845f * 4.f * 0x1.bb8p-8f);
    const float inv = 1.f / d;
    auto* out = reinterpret_cast<uint16_t*>(codes + blockIdx.y * tokens * K);
#pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int group = it * Warps + w;
        if (group >= groups) continue;
        const int tile = lane / 4, side = tile / 4;
        const int pk = group * 4 + (tile & 3);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int x0 = __float2int_rn(v[it][2 * j] * inv);
            const int x1 = __float2int_rn(v[it][2 * j + 1] * inv);
            const int pos = (lane & 3) * 4 + 2 * j;
            out[(pk * tokens + row) * 16 + (pos & 7) * 2 + side * 2 + (pos >> 3)] =
                uint16_t((x0 & 255) | ((x1 & 255) << 8));
        }
    }
}

__device__ __forceinline__ uint32_t draft_codes4(const uint32_t* states) {
    // 0x8100 + 64 * byte_sum gives (byte_sum / 4 - 127) in byte
    // one, as signed INT8. Across all 65536 states this is in [-127, 124].
    uint32_t v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = __dp4a(states[i] * bk::cpu::kExl3Mul1, 0x40404040u, 0x8100u);
    return __byte_perm(__byte_perm(v[0], v[1], 0x0051), __byte_perm(v[2], v[3], 0x0051), 0x5410);
}

__device__ __forceinline__ void dot32(int (&d)[4], const uint32_t (&a)[4], const uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// One CTA writes two adjacent output tiles of the current row group.
// All four partial sums are integral until their final reduction.
template<int K2, int Groups>
__device__ __forceinline__ void i8_tile_product(int block, const uint4* weights, const uint2* x, const float* scales,
                                          float* y, int k, int ld, int tokens) {
    constexpr int words = 4 * K2, warps = 4;
    union __align__(16) Storage {
        uint32_t tile[warps][2][4 * words];
        int sums[warps][2][4][32];
    };
    __shared__ Storage s;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, n = k / 128;
    const uint4* src = weights + (size_t(block) * warps + warp) * n * 4 * K2;
    const auto load = [&](int slot, int j) {
        if (lane < 4 * K2) sq::cp_async_cg_16(reinterpret_cast<uint4*>(s.tile[warp][slot]) + lane, src + j * 4 * K2 + lane);
    };
    int acc[Groups][2][4] = {};
    load(0, 0);
    sq::cp_async_commit();
#pragma unroll 1
    for (int j = 0; j < n; ++j) {
        const int slot = j & 1;
        if (j + 1 < n) load(slot ^ 1, j + 1);
        sq::cp_async_commit();
        sq::cp_async_wait<1>();
        __syncwarp();
        uint2 input[Groups];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int row = min(tokens - 1, g * 8 + (lane >> 2));
            input[g] = __ldg(x + ((j * warps + warp) * tokens + row) * 4 + (lane & 3));
        }
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            uint32_t a[4];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t q[8];
                decode_states<K2>(s.tile[warp][slot] + (2 * t + z) * words, lane, q);
                a[2 * t] = draft_codes4(q);
                a[2 * t + 1] = draft_codes4(q + 4);
            }
#pragma unroll
            for (int g = 0; g < Groups; ++g) dot32(acc[g][z], a, input[g]);
        }
        __syncwarp();
    }
    sq::cp_async_wait<0>();
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        __syncthreads();
#pragma unroll
        for (int z = 0; z < 2; ++z)
#pragma unroll
            for (int d = 0; d < 4; ++d) s.sums[warp][z][d][lane] = acc[g][z][d];
        __syncthreads();
        const int row = 8 * g + 2 * (lane & 3) + (warp & 1);
        if (row >= tokens) continue;
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            int v = 0;
#pragma unroll
            for (int j = 0; j < warps; ++j) v += s.sums[j][z][warp][lane];
            const int out = 32 * block + 16 * z + (lane >> 2) + (warp / 2) * 8;
            y[row * ld + out] = float(v) * scales[row];
        }
    }
}

template<int K2, int Groups>
__global__ void __launch_bounds__(128, 4) draft_dense(const void* a, const void* b, const uint2* x, const float* scales,
                                                     float* y, int k, int rows, int tokens) {
    const int z = blockIdx.y;
    i8_tile_product<K2, Groups>(blockIdx.x, static_cast<const uint4*>(z ? b : a), x + z * tokens * k / 8,
                         scales + z * tokens, y + z * rows * tokens, k, rows, tokens);
}

template<class Scalar>
void prepare_i8(const void* input, const half* a, const half* b, int8_t* q, float* scales, int k, int tokens, cudaStream_t st) {
    const int matrices = b ? 2 : 1;
    const auto pre = [&]<int K, int Warps>() {
        rotate_i8<K, Warps><<<dim3(tokens, matrices), Warps * 32, 0, st>>>(
            static_cast<const Four<Scalar>*>(input), a, b, q, scales, tokens);
    };
    switch (k) {
    case 256: pre.template operator()<256, 2>(); break;
    case 4096: pre.template operator()<4096, 8>(); break;
    case 6656: pre.template operator()<6656, 13>(); break;
    case 19968: pre.template operator()<19968, 13>(); break;
    default: throw std::invalid_argument("museglimmer: unsupported INT8 projection width");
    }
}

template<class Launch>
void dispatch_rate(int rate, const Launch& run) {
    switch (rate) {
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    case 8: run.template operator()<8>(); break;
    }
}

template<bool Head>
__global__ void output_rows(float* y, const float* tail, const half* svh, int ld, int rows, int padded,
                            float multiplier, float softcap) {
    __shared__ float sm[128];
    const int i = threadIdx.x, n = blockIdx.x * 128 + i, r = blockIdx.y;
    const float z = n < rows ? y[r*ld + n] : tail[r*(padded-rows) + n-rows];
    const float result = sq::fwht128(z, sm, i) * __half2float(svh[n]);
    if (n < rows) {
        if constexpr (Head) y[r*ld + n] = softcap * tanhf(result * multiplier * (1.0f / softcap));
        else y[r*ld + n] = result;
    }
}
// Two equal-width projections, optionally followed by the two narrower KV projections.
// The switch keeps all pointers in kernel parameters, with one choice per CTA.
struct Bundle {
    const uint32_t *a, *b, *c, *d;
    int k, width, kv, tokens, rate[4];

    __host__ __device__ const uint32_t* weight(int z) const {
        return z < 2 ? (z ? b : a) : (z == 2 ? c : d);
    }
    __device__ const half* suh(int z) const {
        const int rows = z < 2 ? width : kv;
        return reinterpret_cast<const half*>(weight(z) + size_t(k / 64) * (rows * rate[z]));
    }
    __device__ int base(int z) const {
        return z < 2 ? z * width : 2 * width + (z - 2) * kv;
    }
    __device__ int index(int off) const {
        return off < width ? 0 : off < 2 * width ? 1 : off < 2 * width + kv ? 2 : 3;
    }
};

__global__ void group_inputs(const __grid_constant__ Bundle b, const __nv_bfloat16* input, half* x) {
    __shared__ float sm[128];
    const int z = blockIdx.z, i = threadIdx.x, col = blockIdx.x * 128 + i;
    const int packed = (z * b.k / 16 * b.tokens + (col / 16 * b.tokens + blockIdx.y)) * 16 + sq::frag_pos(i & 15);
    const float v = float(input[blockIdx.y * b.k + col]) * __half2float(b.suh(z)[col]);
    x[packed] = __float2half_rn(sq::fwht128(v, sm, i));
}

template<int K2, int Groups, int Tiles, int Words>
__device__ __forceinline__ void group_block(DenseCache<Words>& cache, const Bundle& b, int z, const uint2* x, float* out) {
    const int cols = z < 2 ? b.width : b.kv;
    dense_block<K2, Groups, Tiles>(cache, blockIdx.x - b.base(z) / 32, b.weight(z), x + z * b.k * b.tokens / 4,
                                  out + b.base(z) * b.tokens, nullptr, cols, b.tokens, b.k, cols, cols);
}

template<int K2, int Groups, int Tiles = 2>
__global__ void __launch_bounds__(128, 4) group_dense(Bundle b, const uint2* x, float* out) {
    __shared__ DenseCache<8 * K2 * Tiles> cache;
    group_block<K2, Groups, Tiles>(cache, b, b.index(32 * blockIdx.x), x, out);
}

__global__ void group_output(const __grid_constant__ Bundle b, float* y) {
    __shared__ float sm[128];
    const int i = threadIdx.x, off = blockIdx.x * 128 + i, z = b.index(off);
    const int cols = z < 2 ? b.width : b.kv, col = off - b.base(z);
    const int idx = b.base(z) * b.tokens + blockIdx.y * cols + col;
    const float scale = __half2float(b.suh(z)[b.k + col]);
    y[idx] = sq::fwht128(y[idx], sm, i) * scale;
}

__global__ void group_swiglu(Bundle b, const float* y, __nv_bfloat16* out) {
    __shared__ float sm[128];
    const int i = threadIdx.x, col = blockIdx.x * 128 + i, idx = blockIdx.y * b.width + col;
    const float g = sq::fwht128(y[idx], sm, i) * __half2float(b.suh(0)[b.k + col]);
    const float u = sq::fwht128(y[idx + b.width * b.tokens], sm, i) * __half2float(b.suh(1)[b.k + col]);
    out[idx] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
}

// Four consecutive tile pairs keep the copy pipeline busy at low bit
// rates. Use two for wider encodings or a final partial group.
template<class Launch>
void dispatch_decode(int rate, int k, const Launch& launch) {
    dispatch_rate(rate, [&]<int N>() {
        if constexpr (N <= 4) {
            if (k % 256 == 0) return launch.template operator()<N, 4>();
        }
        launch.template operator()<N, 2>();
    });
}

template<int Groups>
__global__ void __launch_bounds__(128, 4) group_dense_mixed(const __grid_constant__ Bundle b, const uint2* x, float* out) {
    __shared__ DenseCache<128> cache;
    const int z = b.index(32 * blockIdx.x);
    const auto run = [&]<int N>() {
        if constexpr (N <= 4) {
            if (b.k % 256 == 0) return group_block<N, Groups, 4>(cache, b, z, x, out);
        }
        group_block<N, Groups, 2>(cache, b, z, x, out);
    };
    switch (b.rate[z]) {
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    case 8: run.template operator()<8>(); break;
    }
}

void grouped(Bundle b, const void* input, float* y, void* scratch, cudaStream_t st) {
    if (b.k <= 0 || b.k % 128 || b.width <= 0 || b.width % 128 || b.kv < 0 || b.kv % 128 ||
        b.tokens < 1 || b.tokens > 16)
        throw std::invalid_argument("museglimmer: invalid grouped EXL3 product");
    const int groups = b.kv ? 4 : 2;
    bool uniform = true;
    for (int z = 0; z < groups; ++z) {
        if (b.rate[z] < 3 || b.rate[z] > 8) throw std::invalid_argument("museglimmer: invalid grouped EXL3 rate");
        uniform &= b.rate[z] == b.rate[0];
    }
    group_inputs<<<dim3(b.k / 128, b.tokens, groups), 128, 0, st>>>(
        b, static_cast<const __nv_bfloat16*>(input), static_cast<half*>(scratch));
    const auto* x = static_cast<const uint2*>(scratch);
    const int blocks = (b.width + b.kv) / 16;
    const auto launch = [&]<int Groups>() {
        if (uniform) {
            dispatch_decode(b.rate[0], b.k, [&]<int N, int Tiles>() {
                group_dense<N, Groups, Tiles><<<blocks, 128, 0, st>>>(b, x, y);
            });
        } else if (b.kv) {
            group_dense_mixed<Groups><<<blocks, 128, 0, st>>>(b, x, y);
        } else {
            // Wide MLP projections fill the grid independently. Keep the packed
            // input and raw output slices identical to those used by group_block.
            for (int z = 0; z < 2; ++z) {
                const auto* in = x + z * b.k * b.tokens / 4;
                auto* out = y + z * b.width * b.tokens;
                dispatch_decode(b.rate[z], b.k, [&]<int N, int Tiles>() {
                    dense<N, Groups, Tiles><<<b.width / 32, 128, 0, st>>>(
                        b.weight(z), in, out, nullptr, b.width, b.tokens, b.k, b.width, b.width, {});
                });
            }
        }
    };
    if (b.tokens > 8) launch.template operator()<2>();
    else launch.template operator()<1>();
}

// [input tile, output pair, band, words] to [output pair, warp, input step, band, words].
__global__ void pair_tiles(const uint4* src, uint4* dst, int it, int pairs, int rate) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = v / (2 * rate), piece = v % (2 * rate);
    if (q < it * pairs) {
        const int j = q / pairs;
        const int to = ((q % pairs) * 4 + (j & 3)) * (it / 4) + j / 4;
        dst[to * (2 * rate) + piece] = src[v];
    }
}
// Permuting tiles never mixes the words within a pair. A complete
// stripe can therefore be scattered over the source before the next
// stripe is read. No full-size duplicate of a wide matrix is needed.
__global__ void stripe_read(const uint2* src, uint2* dst, int it, int pairs, int stride, int step, int off) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = v / step, lane = v % step;
    if (q < it * pairs) {
        const int j = q / pairs;
        const int to = ((q % pairs) * 4 + (j & 3)) * (it / 4) + j / 4;
        dst[to * step + lane] = src[size_t(q) * stride + off + lane];
    }
}

__global__ void stripe_write(const uint2* src, uint2* dst, int n, int stride, int step, int off) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) dst[size_t(v / step) * stride + off + v % step] = src[v];
}
}  // namespace

void exl3_qgkv(Exl3Projection q, Exl3Projection gate, Exl3Projection key, Exl3Projection value,
               const void* input, float* output, int tokens, int k, int qd, int kd, void* scratch, void* stream) {
    const Bundle b{static_cast<const uint32_t*>(q.weight), static_cast<const uint32_t*>(gate.weight),
                   static_cast<const uint32_t*>(key.weight), static_cast<const uint32_t*>(value.weight),
                   k, qd, kd, tokens, {q.type - 160, gate.type - 160, key.type - 160, value.type - 160}};
    auto st = static_cast<cudaStream_t>(stream);
    grouped(b, input, output, scratch, st);
    group_output<<<dim3((qd + kd) / 64, tokens), 128, 0, st>>>(b, output);
}

void exl3_swiglu(Exl3Projection gate, Exl3Projection up, const void* input, void* output, int tokens,
                 int k, int width, void* scratch, void* stream) {
    const Bundle b{static_cast<const uint32_t*>(gate.weight), static_cast<const uint32_t*>(up.weight),
                   nullptr, nullptr, k, width, 0, tokens, {gate.type - 160, up.type - 160}};
    auto st = static_cast<cudaStream_t>(stream);
    auto* y = static_cast<float*>(scratch);
    grouped(b, input, y, y + 2 * width * tokens, st);
    group_swiglu<<<dim3(width / 128, tokens), 128, 0, st>>>(b, y, static_cast<__nv_bfloat16*>(output));
}

void exl3_pair_tiles(int type, const void* src, void* dst, int k, int rows, void* stream) {
    if (!exl3_type(type) || k <= 0 || k % 128 || rows <= 0)
        throw std::invalid_argument("museglimmer: invalid EXL3 tile shape");
    const int it = k / 16, pairs = exl3_padded(rows) / 32, rate = type - 160;
    const int vectors = it * pairs * 2 * rate;
    pair_tiles<<<(vectors + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(src), static_cast<uint4*>(dst), it, pairs, rate);
}

void exl3_reorder_bounded(int type, void* data, int k, int rows, void* scratch, uint64_t scratch_bytes, void* stream) {
    if (!exl3_type(type) || k <= 0 || k % 128 || rows <= 0)
        throw std::invalid_argument("museglimmer: invalid EXL3 tile shape");
    const int it = k / 16, pairs = exl3_padded(rows) / 32, stride = (type - 160) * 4;
    const int width = int(std::min<uint64_t>(stride, scratch_bytes / (sizeof(uint2) * it * pairs)));
    if (!width) throw std::invalid_argument("museglimmer: EXL3 tile scratch too small");
    auto st = static_cast<cudaStream_t>(stream);
    auto* a = static_cast<uint2*>(data);
    auto* b = static_cast<uint2*>(scratch);
    for (int off = 0; off < stride; off += width) {
        const int step = std::min(width, stride - off), n = it * pairs * step;
        stripe_read<<<(n + 255) / 256, 256, 0, st>>>(a, b, it, pairs, stride, step, off);
        stripe_write<<<(n + 255) / 256, 256, 0, st>>>(b, a, n, stride, step, off);
    }
}

void exl3_dense(int type, const void* weight, const void* input, bool bf16, float* output, int ld, int tokens,
                int k, int rows, void* scratch, void* stream, float multiplier, float softcap, Exl3Tail resident) {
    if (!exl3_type(type) || k <= 0 || k % 128 || rows <= 0 || tokens <= 0 || ld < rows)
        throw std::invalid_argument("museglimmer: invalid EXL3 product");
    const int padded = exl3_padded(rows);
    const auto* w = static_cast<const uint32_t*>(weight);
    if (resident.first_row < 0 || resident.first_row > padded || resident.first_row % 32 ||
        bool(resident.data) != (resident.first_row > 0))
        throw std::invalid_argument("museglimmer: invalid EXL3 suffix boundary");
    const auto* last = resident.data ? static_cast<const uint32_t*>(resident.data) : w;
    const auto* suh = reinterpret_cast<const half*>(last + size_t(k) * (padded - resident.first_row) * (type - 160) / 64);
    auto st = static_cast<cudaStream_t>(stream);
    const dim3 pre(k / 128, tokens);
    if (bf16)
        input_rows<<<pre, 128, 0, st>>>(static_cast<const __nv_bfloat16*>(input), suh, static_cast<half*>(scratch), k);
    else
        input_rows<<<pre, 128, 0, st>>>(static_cast<const float*>(input), suh, static_cast<half*>(scratch), k);
    const auto* x = static_cast<const uint2*>(scratch);
    float* tail = reinterpret_cast<float*>(static_cast<half*>(scratch) + tokens * k);
    // Larger groups use a single trellis decode for every 64 prompt rows.
    const bool wide = tokens > 32 && (tokens % 64 == 0 || tokens % 64 > 32);
    const int width = wide ? 64 : tokens > 16 ? 32 : tokens > 8 ? 16 : 8;
    const dim3 grid(padded / 32, (tokens + width - 1) / width);
    const auto run = [&]<int N, int Tiles>() {
        if (wide)
            dense<N, 8><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded, resident);
        else if (tokens > 16)
            dense<N, 4><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded, resident);
        else if (tokens > 8)
            dense<N, 2, Tiles><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded, resident);
        else
            dense<N, 1, Tiles><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded, resident);
    };
    dispatch_decode(type - 160, k, run);
    const dim3 post(padded / 128, tokens);
    if (softcap > 0.f)
        output_rows<true><<<post, 128, 0, st>>>(output, tail, suh + k, ld, rows, padded, multiplier, softcap);
    else
        output_rows<false><<<post, 128, 0, st>>>(output, tail, suh + k, ld, rows, padded, multiplier, softcap);
}

void exl3_draft_product(int type, const void* weight, const void* input, float* output, int tokens,
                        int k, int rows, void* scratch, void* stream, const void* up, void* activated) {
    if (tokens == 0) return;
    if (!exl3_type(type) || !weight || !input || !output || !scratch || tokens < 1 || tokens > 16 ||
        k <= 0 || rows <= 0 || rows % 128 ||
        (up != nullptr) != (activated != nullptr))
        throw std::invalid_argument("museglimmer: invalid INT8 draft projection");
    const int matrices = up ? 2 : 1;
    auto* q = static_cast<int8_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(q + matrices * k * tokens);
    auto st = static_cast<cudaStream_t>(stream);
    const auto suh = [&](const void* w) {
        return reinterpret_cast<const half*>(static_cast<const uint8_t*>(w) + size_t(k) * rows * (type - 160) / 16);
    };
    prepare_i8<__nv_bfloat16>(input, suh(weight), up ? suh(up) : nullptr, q, scales, k, tokens, st);
    const auto mm = [&]<int N>() {
        const dim3 grid(rows / 32, matrices);
        const auto* x = reinterpret_cast<const uint2*>(q);
        if (tokens > 8)
            draft_dense<N, 2><<<grid, 128, 0, st>>>(weight, up, x, scales, output, k, rows, tokens);
        else
            draft_dense<N, 1><<<grid, 128, 0, st>>>(weight, up, x, scales, output, k, rows, tokens);
    };
    dispatch_rate(type - 160, mm);
    if (up) {
        Bundle b{static_cast<const uint32_t*>(weight), static_cast<const uint32_t*>(up), nullptr, nullptr,
                 k, rows, 0, tokens, {type - 160, type - 160}};
        group_swiglu<<<dim3(rows / 128, tokens), 128, 0, st>>>(b, output, static_cast<__nv_bfloat16*>(activated));
    } else {
        output_rows<false><<<dim3(rows / 128, tokens), 128, 0, st>>>(output, nullptr, suh(weight) + k, rows, rows, rows, 1.f, 0.f);
    }
}

}  // namespace basalt::models::museglimmer
