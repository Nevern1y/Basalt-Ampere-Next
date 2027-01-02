// src/prefill/dense_f16.cu - see the header.
// A product of two values below one is below one, so 64 of them sum in FP16 without overflow, and the tensor cores run FP16
// sums at twice the rate of FP32 ones.  Every tile takes all of K and all of its rows, so a value does not depend on the
// rows beside it.
#include "basalt/prefill/dense_f16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::prefill::dense16 {
namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kStageK = 32;     // columns a stage holds; two stages a sum
constexpr int kTileN = 128;     // weight rows a tile
constexpr int kGroup = 512;     // token rows taken through all weight rows before the next ones, so they stay in L2
constexpr int64_t kLargeFrom = 4ll << 20;   // outputs from which the large tile fills the card

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("prefill dense_f16 ") + what + ": " + cudaGetErrorString(e));
}

struct FloatRows {
    const float* x;
    __device__ float4 operator()(int64_t r, int K, int i) const { return *reinterpret_cast<const float4*>(x + r * K + i); }
};
struct Mxfp8Rows {
    const uint8_t* w;
    __device__ float4 operator()(int64_t r, int K, int i) const {
        const uint8_t* block = w + (r * (K / 128) + i / 128) * 132;
        const uint32_t c = *reinterpret_cast<const uint32_t*>(block + 4 + i % 128);
        // A pack holds no NaN codes.  E4M3's bits at FP32's exponent and mantissa are the value times 2^-120, subnormals too.
        const float s = exp2f((float) ((int) block[i % 128 / 32] - 127));
        const auto value = [&](uint32_t b) {
            return __uint_as_float((b & 0x80u) << 24 | (b & 0x7Fu) << 20) * 0x1p120f * s;
        };
        return make_float4(value(c & 255u), value(c >> 8 & 255u), value(c >> 16 & 255u), value(c >> 24));
    }
};

// A row a block.
template <class Rows>
__global__ void __launch_bounds__(kThreads) scale_kernel(const Rows in, int K, uint16_t* __restrict__ h, float* __restrict__ s) {
    __shared__ float top[kWarps];
    const int64_t r = blockIdx.x;
    float m = 0.0f;
    for (int i = threadIdx.x * 4; i < K; i += kThreads * 4) {
        const float4 v = in(r, K, i);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (threadIdx.x % 32 == 0) top[threadIdx.x / 32] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kWarps; ++w) m = fmaxf(m, top[w]);
    int e = 0;
    if (isfinite(m)) frexpf(m, &e);
    e = min(max(e, -120), 127);   // both powers of two stay finite
    const float inv = ldexpf(1.0f, -e);
    if (threadIdx.x == 0) s[r] = ldexpf(1.0f, e);
    for (int i = threadIdx.x * 4; i < K; i += kThreads * 4) {
        const float4 v = in(r, K, i);
        const __half2 lo = __floats2half2_rn(v.x * inv, v.y * inv), hi = __floats2half2_rn(v.z * inv, v.w * inv);
        *reinterpret_cast<uint2*>(h + r * K + i) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}

__device__ __forceinline__ void load_tile(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned) __cvta_generic_to_shared(p)));
}
// 16 bytes on their way to shared memory; zeros past the matrix.
__device__ __forceinline__ void fetch(void* to, const void* from, bool inside) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"((unsigned) __cvta_generic_to_shared(to)), "l"(from),
                 "r"(inside ? 16 : 0) : "memory");
}
__device__ __forceinline__ void mma(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Args {
    const uint16_t *x, *w;
    const float *sx, *sw;
    float* y;
    int rows, n, K;
    int64_t ld;
};

template <int TileT, int Stages>
constexpr int kShared = Stages * (TileT + kTileN) * kStageK * 2;

// TileT token rows against kTileN weight rows: four warps along the tokens, two along the weights.
template <int TileT, int Stages>
__global__ void __launch_bounds__(kThreads, 1) product_kernel(const Args p) {
    constexpr int WarpT = TileT / 4, WarpN = kTileN / 2, MT = WarpT / 16, MN = WarpN / 8, Chunks = kStageK / 8;
    extern __shared__ __align__(128) uint16_t shared[];
    uint16_t *xs = shared, *ws = shared + Stages * TileT * kStageK;
    const int tid = threadIdx.x, lane = tid & 31, warp_t = (tid >> 5) >> 1, warp_n = (tid >> 5) & 1;
    // the tiles in order: a group's token tiles against weight tile 0, then against weight tile 1 ..
    const int across = (p.n + kTileN - 1) / kTileN, down = (p.rows + TileT - 1) / TileT, per = kGroup / TileT;
    const int group = blockIdx.x / (per * across), in = blockIdx.x - group * per * across, wide = min(per, down - group * per);
    const int t0 = (group * per + in % wide) * TileT, n0 = in / wide * kTileN;
    // a row's 16-byte chunks turn with the row, so a warp's rows leave different banks
    const auto at = [](int row, int chunk) { return row * kStageK + ((chunk ^ ((row >> 1) & 3)) << 3); };
    const auto load = [&](int k) {
        const int st = k % Stages;
#pragma unroll
        for (int id = 0; id < TileT * Chunks; id += kThreads) {
            const int r = (id + tid) / Chunks, c = (id + tid) % Chunks;
            const bool inside = t0 + r < p.rows;
            fetch(xs + st * TileT * kStageK + at(r, c), p.x + (int64_t) (inside ? t0 + r : 0) * p.K + k * kStageK + c * 8, inside);
        }
#pragma unroll
        for (int id = 0; id < kTileN * Chunks; id += kThreads) {
            const int r = (id + tid) / Chunks, c = (id + tid) % Chunks;
            const bool inside = n0 + r < p.n;
            fetch(ws + st * kTileN * kStageK + at(r, c), p.w + (int64_t) (inside ? n0 + r : 0) * p.K + k * kStageK + c * 8, inside);
        }
    };
    const int steps = p.K / kStageK;
    float acc[MT][MN][4] = {};
    uint32_t sum[MT][MN][2];
#pragma unroll
    for (int k = 0; k < Stages - 1; ++k) {
        if (k < steps) load(k);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
#pragma unroll 1
    for (int k = 0; k < steps; ++k) {
        asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
        __syncthreads();   // this stage has landed, and every warp is done with the last one, which the next load overwrites
        if (k + Stages - 1 < steps) load(k + Stages - 1);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const uint16_t *xk = xs + (k % Stages) * TileT * kStageK, *wk = ws + (k % Stages) * kTileN * kStageK;
        if (k % 2 == 0) {
#pragma unroll
            for (int i = 0; i < MT * MN * 2; ++i) sum[i / (MN * 2)][i / 2 % MN][i % 2] = 0u;
        }
#pragma unroll
        for (int kk = 0; kk < kStageK / 16; ++kk) {
            uint32_t a[MT][4], b[MN / 2][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) load_tile(a[m], xk + at(warp_t * WarpT + m * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int n = 0; n < MN / 2; ++n)
                load_tile(b[n], wk + at(warp_n * WarpN + n * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int m = 0; m < MT; ++m) {
#pragma unroll
                for (int n = 0; n < MN; ++n) mma(sum[m][n], a[m], b[n / 2][n % 2 * 2], b[n / 2][n % 2 * 2 + 1]);
            }
        }
        if (k % 2 == 1) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
#pragma unroll
                for (int n = 0; n < MN; ++n) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&sum[m][n][j]));
                        acc[m][n][2 * j] += f.x;
                        acc[m][n][2 * j + 1] += f.y;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = t0 + warp_t * WarpT + m * 16 + j * 8 + (lane >> 2);
            if (t >= p.rows) continue;
            const float sx = p.sx[t];
#pragma unroll
            for (int n = 0; n < MN; ++n) {
                const int c = n0 + warp_n * WarpN + n * 8 + 2 * (lane & 3);
#pragma unroll
                for (int q = 0; q < 2; ++q)
                    if (c + q < p.n) p.y[t * p.ld + c + q] = acc[m][n][2 * j + q] * sx * p.sw[c + q];
            }
        }
    }
}

template <int TileT, int Stages>
void launch(const Args& a, cudaStream_t st) {
    // the shared memory limit is the kernel's, per device
    if (cudaFuncSetAttribute(product_kernel<TileT, Stages>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kShared<TileT, Stages>) != cudaSuccess)
        check("shared memory");
    const unsigned tiles = (unsigned) ((a.rows + TileT - 1) / TileT) * (unsigned) ((a.n + kTileN - 1) / kTileN);
    product_kernel<TileT, Stages><<<tiles, kThreads, kShared<TileT, Stages>, st>>>(a);
}

}  // namespace

void scale_rows(const float* x, int64_t rows, int64_t K, uint16_t* h, float* s, void* stream) {
    if (rows <= 0) return;
    if (K % kSum != 0) throw std::runtime_error("prefill dense_f16 scale_rows: a multiple of 64 columns");
    scale_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(FloatRows{x}, (int) K, h, s);
    check("scale_rows");
}

void scale_weights(const uint8_t* w, int64_t rows, int64_t K, uint16_t* h, float* s, void* stream) {
    if (rows <= 0) return;
    if (K % 128 != 0) throw std::runtime_error("prefill dense_f16 scale_weights: a multiple of 128 columns");
    scale_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(Mxfp8Rows{w}, (int) K, h, s);
    check("scale_weights");
}

void product(const uint16_t* w, const float* sw, int64_t n, int64_t K, const uint16_t* x, const float* sx, int rows, float* y,
             int64_t ld_y, void* stream) {
    if (rows <= 0 || n <= 0) return;
    if (K % kSum != 0) throw std::runtime_error("prefill dense_f16 product: a multiple of 64 columns");
    const Args a{x, w, sx, sw, y, rows, (int) n, (int) K, ld_y};
    // a larger tile reads less, a smaller one spreads a small product over the card
    if (rows <= 64)
        launch<64, 4>(a, (cudaStream_t) stream);
    else if ((int64_t) rows * n >= kLargeFrom)
        launch<256, 4>(a, (cudaStream_t) stream);
    else
        launch<128, 3>(a, (cudaStream_t) stream);
    check("product");
}

}  // namespace basalt::prefill::dense16
