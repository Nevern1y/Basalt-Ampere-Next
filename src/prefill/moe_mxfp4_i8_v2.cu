// src/prefill/moe_mxfp4_i8_v2.cu - INT8 tensor-core MXFP4 experts GEMM, second-generation pipeline.
// Same math as moe_mxfp4_i8.cu (int32 dots per 32 columns, FP32 rescale and accumulation), different schedule:
//   * three cp.async stages; the nibble decode runs after the compute of a step so it overlaps the MMA of the next;
//   * int32 -> float uses the 2^23 magic (full-rate IADD+FADD) instead of I2F (quarter rate);
//   * fragment loads are LDS.32 off precomputed bases (every row a warp reads shares row & 7);
//   * weight nibbles come straight from global in 8-byte aligned windows: the MXFP4 row stride is a multiple of 8
//     because mxfp4_fits() promises cols % 256 == 0, so a step's 68-byte window is misaligned by 0 or 4 only.
// Row-major MXFP4 only, no squared-ReLU epilogue; everything else stays on moe_mxfp4_i8.cu.
#include "moe_mxfp4_i8_v2.hpp"

#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>
#include <atomic>

#include <algorithm>
#include <stdexcept>

namespace basalt::prefill::mmq {
namespace {

constexpr int kThreads = 512;
constexpr int kNBUF = 3;
constexpr int kTokens = 128, kRows = 128, kCols = 128;   // the tile: tokens x weight rows x columns of one step
constexpr int kActBlock = 144;                           // block_q8_1_mmq: four FP32 scales, 128 codes
constexpr int kActBytes = kTokens * kActBlock;
constexpr int kRawRow = 72;                              // four 17-byte MXFP4 blocks from an address rounded down to 8
constexpr int kRawBytes = kRows * kRawRow;
constexpr int kCodeBytes = kRows * kCols;                // decoded int8 codes
constexpr int kSbBytes = 4 * kRows * 4;                  // four FP32 scales per row, k32-major
constexpr int kStage = kActBytes + kRawBytes + kCodeBytes + kSbBytes;
constexpr int kShared = kNBUF * kStage;

struct Args {
    const uint8_t* const* ptrs;   // per-expert matrices, or null: base + e * stride
    const uint8_t* base;
    size_t stride;
    const uint8_t* act;           // block_q8_1_mmq rows: block k of row r at (k * act_rows + r)
    const int32_t *bounds, *ids;
    float* dst;
    int64_t ld_dst, act_rows;
    int n, cols;                  // experts in the group, weight columns
    uint8_t* dbg;                 // debug: block (0,0,0) dumps its step-0 codes and scales here, or null
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void mma_s8(int4& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Four E2M1 codes, one a byte's high nibble, as twice their values: both signs looked up, one kept.
// (The same decoder as moe_mxfp4_i8.cu; the low nibbles are reached as values(word << 4).)
__device__ __forceinline__ uint32_t values(uint32_t q) {
    const uint32_t c = q >> 4 & 0x07070707u;
    const uint32_t pick = __byte_perm(c | c >> 4, 0u, 0x4420u);   // the four picks, a nibble each
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, pick), neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, pick);
    uint32_t sign;                                                // each byte's top bit, eight times (not in __byte_perm)
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(sign) : "r"(q));
    return (pos & ~sign) | (neg & sign);
}

// codes smem swizzle: 16-byte chunks turn with the row so a warp's rows leave different banks
__device__ __forceinline__ int swz(int r, int c16) { return r * kCols + ((c16 ^ (r & 7)) << 4); }

__global__ void __launch_bounds__(kThreads, 1) experts_v2_kernel(const Args p) {
    extern __shared__ __align__(128) uint8_t shared[];
    uint8_t* sAct = shared;
    uint8_t* sRaw = sAct + kNBUF * kActBytes;
    uint8_t* sCodes = sRaw + kNBUF * kRawBytes;
    float* sSb = reinterpret_cast<float*>(sCodes + kNBUF * kCodeBytes);

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;          // 4x4 warp grid: warp tile 32 tokens x 32 rows
    const int g = lane >> 2, tig = lane & 3, xg = g & 7;
    const int tile = blockIdx.x;                      // weight rows tile*128 .. +127
    const int e = blockIdx.z;
    const int begin = p.bounds[e], finish = p.bounds[e + 1];
    const int tok0 = begin + (int) blockIdx.y * kTokens;
    const int tokens = min(kTokens, finish - tok0);
    if (tokens <= 0) return;
    const size_t wstride = (size_t) p.cols / 32 * 17;
    const uint8_t* w = (p.ptrs ? p.ptrs[e] : p.base + (size_t) e * p.stride) + (size_t) tile * kRows * wstride;
    const int steps = p.cols / kCols;

    const auto issue = [&](int step) {                // activations of column block k = step, and the raw weight window
        const int st = step % kNBUF;
        const uint8_t* from = p.act + ((size_t) step * p.act_rows + tok0) * kActBlock;
        uint8_t* to = sAct + st * kActBytes;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int id = tid + i * kThreads;
            if (id < kTokens * kActBlock / 16) {
                const int t = id / (kActBlock / 16), c = id % (kActBlock / 16);
                cp_async16(to + t * kActBlock + c * 16, from + (size_t) (t < tokens ? t : 0) * kActBlock + c * 16);
            }
        }
        // the row stride is a multiple of 8 (cols % 256 == 0), so a step's 68-byte window is misaligned by 0 or 4 only;
        // nine 8-byte cp.async chunks per row land in 72-byte raw rows, coalesced along each row
        const size_t woff = (size_t) step * 68;
        const uint8_t* wfrom = w + woff - (woff & 7);
        uint8_t* rto = sRaw + st * kRawBytes;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int id = tid + i * kThreads;
            if (id < kRawBytes / 8) {
                const int r = id / 9, c = id % 9;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(su(rto + r * kRawRow + c * 8)),
                             "l"(wfrom + (size_t) r * wstride + c * 8) : "memory");
            }
        }
        cp_commit();
    };

    // nibbles -> int8 codes + FP32 scales: thread (r, g) decodes weight row r's group g of the step: one E8M0
    // scale and 16 code bytes. Five words from the group's 4-byte-aligned base cover the payload for any phase.
    const auto decode = [&](int step) {
        const int st = step % kNBUF;
        const int r = tid >> 2, gp = tid & 3;
        // the 8-byte chunks are floor-aligned, so the window starts adj bytes before the payload: raw[i] holds
        // weight byte (woff - adj + i). adj = (step*68) & 7, i.e. 4 on odd steps. Index the payload from there.
        const int adj = (step & 1) << 2;
        const uint8_t* raw = sRaw + st * kRawBytes + r * kRawRow + adj;
        const int sh = (gp + 1) & 3;                                // the group's first code byte's phase in its word
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(raw + 16 * gp + (gp + 1 - sh));
        uint32_t H[5];                                              // named registers: every index below is static
#pragma unroll
        for (int i = 0; i < 5; ++i) H[i] = q32[i];
        uint8_t* codes = sCodes + st * kCodeBytes;
        float* sb = sSb + st * 4 * kRows;
        uint32_t vlo[4], vhi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {                               // code bytes 4j..4j+3: low nibbles values 4j.., high +16
            const uint32_t word = __funnelshift_r(H[j], H[j + 1], sh * 8);
            vlo[j] = values(word << 4);
            vhi[j] = values(word);
        }
        *reinterpret_cast<uint4*>(codes + swz(r, gp * 2)) = make_uint4(vlo[0], vlo[1], vlo[2], vlo[3]);
        *reinterpret_cast<uint4*>(codes + swz(r, gp * 2 + 1)) = make_uint4(vhi[0], vhi[1], vhi[2], vhi[3]);
        sb[r * 4 + gp] = mxfp4_scale(raw[17 * gp]);                 // row-major: conflict-free on both sides
    };


    int4 acc_i[2][4];
    float acc_f[2][4][4];
#pragma unroll
    for (int rt = 0; rt < 2; ++rt)
#pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
            acc_i[rt][ct] = make_int4(0, 0, 0, 0);
#pragma unroll
            for (int l = 0; l < 4; ++l) acc_f[rt][ct][l] = 0.f;
        }

    issue(0);
    if (steps > 1) issue(1);
    if (steps > 1) cp_wait<1>(); else cp_wait<0>();
    __syncthreads();
    decode(0);
    __syncthreads();
    if (p.dbg && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
        for (int i = tid; i < kCodeBytes; i += kThreads) p.dbg[i] = sCodes[i];
        for (int i = tid; i < kSbBytes / 4; i += kThreads) reinterpret_cast<float*>(p.dbg + kCodeBytes)[i] = sSb[i];
    }
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) cp_wait<1>(); else cp_wait<0>();
        __syncthreads();
        const int buf = step % kNBUF;
        const uint8_t* aAct = sAct + buf * kActBytes;
        const uint8_t* aCodes = sCodes + buf * kCodeBytes;
        const float* sb = sSb + buf * 4 * kRows;

        float sar[2][4], sar8[2][4], sbr[4][4], sbr1[4][4];
#pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            const float4 s0 = *reinterpret_cast<const float4*>(aAct + (wm * 32 + rt * 16 + g) * kActBlock);
            const float4 s1 = *reinterpret_cast<const float4*>(aAct + (wm * 32 + rt * 16 + g + 8) * kActBlock);
            sar[rt][0] = s0.x; sar[rt][1] = s0.y; sar[rt][2] = s0.z; sar[rt][3] = s0.w;
            sar8[rt][0] = s1.x; sar8[rt][1] = s1.y; sar8[rt][2] = s1.z; sar8[rt][3] = s1.w;
        }
#pragma unroll
        for (int ct = 0; ct < 4; ++ct)
#pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                sbr[ct][k32] = sb[(wn * 32 + ct * 8 + tig * 2) * 4 + k32];
                sbr1[ct][k32] = sb[(wn * 32 + ct * 8 + tig * 2 + 1) * 4 + k32];
            }

        const uint8_t* pB0 = aCodes + (wn * 32 + g) * kCols + tig * 4;
        const uint8_t* pB1 = pB0 + 16 * kCols;

#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t af[2][4], bf[2][4];
            const int oe = ((2 * k32) ^ xg) << 4;
            const int oo = oe ^ 16;
#pragma unroll
            for (int rt = 0; rt < 2; ++rt) {
                const uint8_t* pa = aAct + (wm * 32 + rt * 16 + g) * kActBlock + 16 + k32 * 32 + tig * 4;
                af[rt][0] = *reinterpret_cast<const uint32_t*>(pa);
                af[rt][1] = *reinterpret_cast<const uint32_t*>(pa + 8 * kActBlock);
                af[rt][2] = *reinterpret_cast<const uint32_t*>(pa + 16);
                af[rt][3] = *reinterpret_cast<const uint32_t*>(pa + 8 * kActBlock + 16);
            }
#pragma unroll
            for (int ct2 = 0; ct2 < 2; ++ct2) {
                const uint8_t* pb = ct2 ? pB1 : pB0;
                bf[ct2][0] = *reinterpret_cast<const uint32_t*>(pb + oe);
                bf[ct2][1] = *reinterpret_cast<const uint32_t*>(pb + oo);
                bf[ct2][2] = *reinterpret_cast<const uint32_t*>(pb + oe + 1024);
                bf[ct2][3] = *reinterpret_cast<const uint32_t*>(pb + oo + 1024);
            }
#pragma unroll
            for (int rt = 0; rt < 2; ++rt)
#pragma unroll
                for (int ct = 0; ct < 4; ++ct)
                    mma_s8(acc_i[rt][ct], af[rt][0], af[rt][1], af[rt][2], af[rt][3],
                           bf[ct >> 1][(ct & 1) * 2], bf[ct >> 1][(ct & 1) * 2 + 1]);
#pragma unroll
            for (int rt = 0; rt < 2; ++rt)
#pragma unroll
                for (int ct = 0; ct < 4; ++ct) {
                    int4* d = &acc_i[rt][ct];
                    float* o = acc_f[rt][ct];
                    const float s0 = sar[rt][k32] * sbr[ct][k32], s1 = sar[rt][k32] * sbr1[ct][k32];
                    const float s2 = sar8[rt][k32] * sbr[ct][k32], s3 = sar8[rt][k32] * sbr1[ct][k32];
                    const float f0 = __int_as_float(0x4B400000 + d->x) - 12582912.0f;
                    const float f1 = __int_as_float(0x4B400000 + d->y) - 12582912.0f;
                    const float f2 = __int_as_float(0x4B400000 + d->z) - 12582912.0f;
                    const float f3 = __int_as_float(0x4B400000 + d->w) - 12582912.0f;
                    o[0] = fmaf(s0, f0, o[0]); o[1] = fmaf(s1, f1, o[1]);
                    o[2] = fmaf(s2, f2, o[2]); o[3] = fmaf(s3, f3, o[3]);
                    *d = make_int4(0, 0, 0, 0);
                }
        }
        if (step + 1 < steps) {
            // decode(step+1) consumes the group committed by issue(step+1) a iteration ago: after committing
            // issue(step+2) one wait<1> proves it landed; when there is nothing left to issue, wait for everything.
            // The barrier is what makes the wait of EVERY thread visible to ALL: wait_group alone only orders the
            // issuing thread, and a thread reads raw rows staged by others. Without it the decode races when the
            // weights exceed L2 (DRAM latency), and the products turn to inf.
            if (step + 2 < steps) { issue(step + 2); cp_wait<1>(); } else cp_wait<0>();
            __syncthreads();
            decode(step + 1);
        }
    }
#pragma unroll
    for (int rt = 0; rt < 2; ++rt)
#pragma unroll
        for (int ct = 0; ct < 4; ++ct) {
            const int t = wm * 32 + rt * 16 + g;
            if (t < tokens) {
                float* out = p.dst + (int64_t) p.ids[tok0 + t] * p.ld_dst + (int64_t) tile * kRows + wn * 32 + ct * 8 + tig * 2;
                *reinterpret_cast<float2*>(out) = make_float2(acc_f[rt][ct][0], acc_f[rt][ct][1]);
            }
            if (t + 8 < tokens) {
                float* out = p.dst + (int64_t) p.ids[tok0 + t + 8] * p.ld_dst + (int64_t) tile * kRows + wn * 32 + ct * 8 + tig * 2;
                *reinterpret_cast<float2*>(out) = make_float2(acc_f[rt][ct][2], acc_f[rt][ct][3]);
            }
        }
}

}  // namespace

// kShared is 138,240 bytes: past the 101,376-byte per-block limit of sm_86 and sm_89. A card that cannot opt into it
// keeps the products on the mxfp4_run/MMQ path. Cached per device: a card that refuses the allocation refuses it
// every time, and the eligibility check runs on every layer.
static bool v2_smem_ok() {
    static std::atomic<int> cache[16];   // 0: unknown, 1: fits, -1: refused
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    if (dev < 16) {
        const int s = cache[dev].load(std::memory_order_acquire);
        if (s != 0) return s > 0;
    }
    int smem_max = 0;
    const bool ok = cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                    smem_max >= kShared;
    if (dev < 16) cache[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

bool mxfp4_v2_fits(const Product& p) {
    return p.w_rows % kRows == 0 && p.w_cols % kCols == 0 && p.w_cols % 256 == 0 && p.bounds != nullptr && v2_smem_ok();
}

// the 138 KB dynamic smem must be opted into on every device the product may run on (peer mode: one engine, two GPUs)
static bool ensure_cfg() {
    static std::atomic<int> done[16];   // 0: not yet, 1: the opt-in succeeded
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && done[dev].load(std::memory_order_acquire) != 1) {
        if (cudaFuncSetAttribute(experts_v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared) != cudaSuccess) {
            (void) cudaGetLastError();   // a refused opt-in must not be blamed on the next CUDA call
            return false;
        }
        done[dev].store(1, std::memory_order_release);
    }
    return true;
}

void mxfp4_v2_run(const Product& p, void* stream) {
    if (!ensure_cfg())
        throw std::runtime_error("mxfp4 int8 v2: the device cannot opt into the kernel's shared memory");
    Args a;
    a.ptrs = reinterpret_cast<const uint8_t* const*>(p.w_ptrs);
    a.base = reinterpret_cast<const uint8_t*>(p.w);
    a.stride = p.expert_bytes;
    a.act = reinterpret_cast<const uint8_t*>(p.xq);
    a.bounds = p.bounds;
    a.ids = p.ids;
    a.dst = p.dst;
    a.ld_dst = p.ld_dst;
    a.act_rows = p.total_rows;
    a.n = p.n;
    a.cols = (int) p.w_cols;
    a.dbg = nullptr;
    const dim3 grid((unsigned) (p.w_rows / kRows), (unsigned) ((p.max_rows + kTokens - 1) / kTokens), (unsigned) p.n);
    experts_v2_kernel<<<grid, kThreads, kShared, (cudaStream_t) stream>>>(a);
}

void mxfp4_v2_dbg(const Product& p, void* stream, uint8_t* dbg) {
    if (!ensure_cfg())
        throw std::runtime_error("mxfp4 int8 v2: the device cannot opt into the kernel's shared memory");
    Args a;
    a.ptrs = reinterpret_cast<const uint8_t* const*>(p.w_ptrs);
    a.base = reinterpret_cast<const uint8_t*>(p.w);
    a.stride = p.expert_bytes;
    a.act = reinterpret_cast<const uint8_t*>(p.xq);
    a.bounds = p.bounds;
    a.ids = p.ids;
    a.dst = p.dst;
    a.ld_dst = p.ld_dst;
    a.act_rows = p.total_rows;
    a.n = p.n;
    a.cols = (int) p.w_cols;
    a.dbg = dbg;
    const dim3 grid(1, 1, 1);
    experts_v2_kernel<<<grid, kThreads, kShared, (cudaStream_t) stream>>>(a);
}

}  // namespace basalt::prefill::mmq
