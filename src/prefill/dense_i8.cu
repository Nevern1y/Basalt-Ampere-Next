// src/prefill/dense_i8.cu - the dense attention projections on int8 tensor cores reading the Q8_0 blocks in
// place: no planes copy, no load-time pass, every supported weight covered from the first call. A 128x128 tile,
// BK=128, three cp.async stages, 16 warps (4x4, a 32x32 warp tile), mma m16n8k32 s8s8s32. The A side cp.asyncs
// the raw Q8_0 rows (136 B per stage) into a 176 B smem slot, each row from its own 16 B floor, so every cp.async
// is aligned and the drift is a slot-local offset; the drift is a multiple of 4 and the row stride K * 17 / 16 a
// multiple of 16 (K % 256 == 0), which lets the mma fragments read the slot directly: after two scales (odd k32
// blocks) the codes are word aligned, after one (even blocks) a single PRMT per fragment word skips the scale.
// The B operand is the block_q8_1_mmq activation buffer read in place. Each k32 step scales its int32 sum by
// d_x * d_y and accumulates in K order - MMQ's per-block arithmetic and fp32 tree, so the products are bit for
// bit MMQ's; the epilog chain is what keeps that order.
#include "basalt/prefill/dense_i8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

namespace basalt::prefill::dense_i8 {
namespace {

constexpr int kMB = 144;
constexpr int BR = 128, BC = 128, BK = 128, PAD = 16, ROW = BK + PAD, NST = 3, NTHR = 512;
constexpr int SA_B = BR * 176, SB_B = BC * ROW, SX_B = 4 * BC * 4;
constexpr int STAGE = SA_B + SB_B + SX_B;
constexpr int kSmem = NST * STAGE;
constexpr int kBiasBits = 0x4B400000;
constexpr float kBias = 12582912.0f;

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p cp.async.cg.shared.global [%0], [%1], 16;\n@!p cp.async.cg.shared.global [%0], [%1], 16, 0;\n}\n"
                 ::"r"(su(dst)), "l"(src), "r"((int)pred) : "memory");
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool pred) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p cp.async.ca.shared.global [%0], [%1], 4;\n@!p cp.async.ca.shared.global [%0], [%1], 4, 0;\n}\n"
                 ::"r"(su(dst)), "l"(src), "r"((int)pred) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void mma_bias(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kBiasBits));
}
__device__ __forceinline__ float bsum(int c) { return __int_as_float(c) - kBias; }

__global__ void __launch_bounds__(NTHR, 1)
gemm_i8(const uint8_t* __restrict__ Wq, long long wgs, const uint8_t* __restrict__ X,
        float* __restrict__ Y, int N, int M, int K, int R, long long ld_dst) {
    extern __shared__ __align__(16) unsigned char sm[];
    const int n0 = blockIdx.x * BR;
    const int m0 = blockIdx.z * M + blockIdx.y * BC;
    const int mend = (blockIdx.z + 1) * M;
    float* Yg = Y + (size_t)blockIdx.z * N;
    Wq += (size_t)blockIdx.z * wgs;
    const int rs = K * 17 / 16;                       // Q8_0 bytes per row, a multiple of 16 (K % 256 == 0)
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, tg = lane & 3;

    auto load = [&](int kt) {                         // the raw Q8_0 rows, the activation codes and the x scales
        unsigned char* const sg = sm + (kt % NST) * STAGE;
        const long long kbase = (long long)kt * 136;
        unsigned char* const sr = sg;
#pragma unroll
        for (int i = 0; i < 3; ++i) {                 // 128 rows x 10 aligned 16 B chunks = 1280 cp16 (drift <= 12)
            const int idx = tid + i * NTHR;
            if (idx >= 1280) break;
            const int r = idx / 10, c = idx - r * 10;
            const long long rb = (long long)(n0 + r) * rs + kbase;
            const int d = (int)(rb & 15);
            cp16(sr + r * 176 + c * 16, Wq + ((rb & ~15ll) + c * 16), c * 16 < d + 136 && n0 + r < N);
        }
        int8_t* const sb = (int8_t*)(sg + SA_B);
        float* const sx = (float*)(sg + SA_B + SB_B);
        const int k0 = kt * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {                 // 128 rows x 8 chunks of 16 codes
            const int idx = tid + i * NTHR;
            const int r = idx >> 3, c = (idx & 7) * 16;
            const int rr = m0 + r;
            cp16(sb + r * ROW + c, X + ((size_t)(k0 >> 7) * R + rr) * kMB + 16 + (k0 & 127) + c, rr < mend);
        }
        {
            const int j = tid >> 7, r = tid & 127;
            const int kb = kt * 4 + j, rr = m0 + r;
            cp4(sx + j * BC + r, X + ((size_t)(kb >> 2) * R + rr) * kMB + (kb & 3) * 4, rr < mend);
        }
        cp_commit();
    };

    const int nkt = K / BK;
#pragma unroll
    for (int i = 0; i < NST - 1; ++i) load(i);

    float acc[2][4][4] = {};
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<NST - 2>();
        __syncthreads();
        const unsigned char* const sg = sm + (kt % NST) * STAGE;
        const unsigned* const w = (const unsigned*)sg;
        const int8_t* const sb = (const int8_t*)(sg + SA_B);
        const float* const sx = (const float*)(sg + SA_B + SB_B);
        const int d = (int)(((long long)n0 * rs + (long long)kt * 136) & 15);  // the slot drift, warp-uniform
#pragma unroll
        for (int ks = 0; ks < BK / 32; ++ks) {
            unsigned fa[2][4]; float wd[2][2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int r = wn * 32 + a * 16 + g;
                const int rowoff = r * 176 + d + 34 * ks;
                if (ks & 1) {                         // after two scales the codes are word aligned
                    const int wb = (rowoff + 4 * tg + 2) >> 2;
                    fa[a][0] = w[wb];
                    fa[a][1] = w[wb + 352];
                    fa[a][2] = w[wb + 4];
                    fa[a][3] = w[wb + 356];
                } else {                              // one scale skipped: the codes sit at word byte 2
                    const int wb = (rowoff + 4 * tg) >> 2;
                    fa[a][0] = __byte_perm(w[wb], w[wb + 1], 0x5432);
                    fa[a][1] = __byte_perm(w[wb + 352], w[wb + 353], 0x5432);
                    fa[a][2] = __byte_perm(w[wb + 4], w[wb + 5], 0x5432);
                    fa[a][3] = __byte_perm(w[wb + 356], w[wb + 357], 0x5432);
                }
                wd[a][0] = __half2float(*(const __half*)(sg + r * 176 + d + 34 * ks));
                wd[a][1] = __half2float(*(const __half*)(sg + (r + 8) * 176 + d + 34 * ks));
            }
            unsigned fb[4][2]; float xd[4][2];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int r = wm * 32 + b * 8 + g, cc = ks * 32 + tg * 4;
                fb[b][0] = *(const unsigned*)(sb + r * ROW + cc);
                fb[b][1] = *(const unsigned*)(sb + r * ROW + cc + 16);
                xd[b][0] = sx[ks * BC + wm * 32 + b * 8 + tg * 2];
                xd[b][1] = sx[ks * BC + wm * 32 + b * 8 + tg * 2 + 1];
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    int c[4];
                    mma_bias(c, fa[a], fb[b][0], fb[b][1]);
                    acc[a][b][0] = __fmaf_rn(__fmul_rn(bsum(c[0]), wd[a][0]), xd[b][0], acc[a][b][0]);
                    acc[a][b][1] = __fmaf_rn(__fmul_rn(bsum(c[1]), wd[a][0]), xd[b][1], acc[a][b][1]);
                    acc[a][b][2] = __fmaf_rn(__fmul_rn(bsum(c[2]), wd[a][1]), xd[b][0], acc[a][b][2]);
                    acc[a][b][3] = __fmaf_rn(__fmul_rn(bsum(c[3]), wd[a][1]), xd[b][1], acc[a][b][3]);
                }
        }
        const int nx = kt + NST - 1;
        if (nx < nkt) load(nx);
        else cp_commit();
    }
    cp_wait<0>();

    const int ml0 = blockIdx.y * BC;
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int rn = n0 + wn * 32 + a * 16 + g;
            const int ml = ml0 + wm * 32 + b * 8 + tg * 2;
            if (ml < M) {
                Yg[(size_t)ml * ld_dst + rn] = acc[a][b][0];
                Yg[(size_t)ml * ld_dst + rn + 8] = acc[a][b][2];
            }
            if (ml + 1 < M) {
                Yg[(size_t)(ml + 1) * ld_dst + rn] = acc[a][b][1];
                Yg[(size_t)(ml + 1) * ld_dst + rn + 8] = acc[a][b][3];
            }
        }
}

}  // namespace

bool supported(int ggml_type) { return ggml_type == 8; }  // Q8_0

// The opt-in dynamic shared memory limit of the device the launch runs on, cached per device: the attribute is
// per-device, and a two-card split must not let the upper card run a tile its hardware cannot hold. 0 when the
// device or the query is unknown - the caller then stays on MMQ.
int optin_limit() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    static std::atomic<int> lim[64];   // 0: not queried yet; a lost race only queries twice
    int v = lim[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int q = 0;
        if (cudaDeviceGetAttribute(&q, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || q < 0) q = -1;
        v = q;
        lim[dev].store(q, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

bool active() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_DENSE_I8");
        return e && e[0] == '1';
    }();
    return on;
}

bool usable(int ggml_type, int64_t N, int64_t K, int groups) {
    // the tile needs kSmem bytes of dynamic smem on the card the launch runs on: a card whose opt-in limit is
    // lower (99 KiB against this 126 KiB tile) stays on MMQ, decided here, before any launch
    return supported(ggml_type) && groups >= 1 && N > 0 && K > 0 && (K % 256) == 0 && (N % 128) == 0 &&
           optin_limit() >= kSmem;
}

bool gemm(const void* w, int64_t N, int64_t K, int groups, float* dst, const void* xq, int64_t M, int64_t ld_dst,
          void* stream) {
    // the smem opt-in belongs to the device the launch runs on: raise it on every card, as prefill/moe_mxfp8.cu does
    // A refusal must leave the thread's last error cleared: the caller runs the product on MMQ, which checks
    // cudaGetLastError() after its own launch and would abort on an error that stands ours.
    static std::atomic<bool> raised[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();   // consume: the refusal leaves no error for the fallback's checks
        return false;
    }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_i8, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) != cudaSuccess) {
            (void)cudaGetLastError();   // the failed attribute stays as the last error: consume it here
            return false;               // this card cannot hold the tile: the caller keeps the product on MMQ
        }
        raised[dev].store(true, std::memory_order_release);
    }
    const long long wgs = (long long)N * (K * 17 / 16);
    const dim3 grid((unsigned)(N / BR), (unsigned)((M + BC - 1) / BC), (unsigned)groups);
    gemm_i8<<<grid, NTHR, kSmem, (cudaStream_t)stream>>>((const uint8_t*)w, wgs, (const uint8_t*)xq, dst, (int)N,
                                                         (int)M, (int)K, (int)(groups * M), (long long)ld_dst);
    // cudaGetLastError() consumes: a failed launch returns false and leaves the error cleared, so the caller's
    // MMQ fallback does not abort on ours
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace basalt::prefill::dense_i8
