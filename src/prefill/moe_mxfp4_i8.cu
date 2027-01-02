// src/prefill/moe_mxfp4_i8.cu - see the header.
// The arithmetic is MMQ's (mmq/mmq_vec_dot.cuh), value for value: the int32 dot of 32 products, times the weights' scale,
// times the activations', added up over the columns in order in FP32.  The next stage's bytes are on their way while a
// stage is multiplied, where MMQ's tile loads wait for them.
#include "moe_mxfp4_i8.hpp"

#include "basalt/kernels/mxfp4_scale.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::prefill::mmq {
namespace {

constexpr int kThreads = 256, kStages = 2;
constexpr int kRows = 128, kTokens = 128, kCols = 128;   // a block's weight rows and tokens, a stage's columns
constexpr int kSteps = 24;                                // steps a block aims at, over one or more row tiles
constexpr int kActBlock = 144;                            // block_q8_1_mmq: four FP32 scales, 128 codes
constexpr int kRawRow = 72;                               // four 17-byte MXFP4 blocks from an address rounded down to 8 bytes
constexpr int kRawCm = 76;                                // four scales, 64 code bytes and 8 bytes of padding
constexpr int kActBytes = kTokens * kActBlock;
constexpr int kRawRowBytes = kRows * kRawRow, kRawBytes = kRows * kRawCm;
constexpr int kShared = kStages * (kActBytes + kRawBytes) + kRows * kCols + kRows * 4 * 4;

struct ActBlock {   // mmq's block_q8_1_mmq for a format of one scale a 32 values
    float d[4];
    int8_t qs[128];
};
static_assert(sizeof(ActBlock) == kActBlock);

struct Args {
    const uint8_t* const* ptrs;   // the experts' matrices, or null: `base` and `stride`
    const uint8_t* base;
    size_t stride;
    const uint8_t* act;
    const int32_t *bounds, *ids;
    float* dst;
    int64_t ld, act_rows;
    int n, rows, cols;
    int run;                      // the row tiles a block takes one after the other
    uint8_t* relu2;               // activation blocks for the squared ReLU of the outputs instead of dst, or null
    float cap;
    bool colmajor;                // the down matrix uses mxfp4_permute_down_colmajor's layout
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void load_tile(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
__device__ __forceinline__ void mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Four E2M1 codes, one a byte's high nibble, as twice their values: both signs looked up, one kept.
__device__ __forceinline__ uint32_t values(uint32_t q) {
    const uint32_t c = q >> 4 & 0x07070707u;
    const uint32_t pick = __byte_perm(c | c >> 4, 0u, 0x4420u);   // the four picks, a nibble each
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, pick), neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, pick);
    uint32_t sign;                                                // each byte's top bit, eight times (not in __byte_perm)
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(sign) : "r"(q));
    return (pos & ~sign) | (neg & sign);
}

// Column-major MXFP4 W_down, produced by mxfp4_permute_down_colmajor. A group has w_rows scales followed by 32
// columns of w_rows/2 bytes; each byte holds two rows' codes in its low and high nibbles. The int8 decoder reads
// this stage directly, independently of the block-scaled operand layout.
struct CmRegs { uint4 a, b, sc; };

__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 r;
    if ((reinterpret_cast<uintptr_t>(p) & 15) == 0) {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    } else {
        // Product only promises 8-byte matrix alignment. All CM offsets are multiples of 16, so this fallback is
        // needed precisely when the matrix itself is 8-byte but not 16-byte aligned.
        const uint32_t* q = static_cast<const uint32_t*>(p);
        r.x = q[0], r.y = q[1], r.z = q[2], r.w = q[3];
    }
    return r;
}

__device__ __forceinline__ void cm_load(CmRegs& r, const uint8_t* w, int w_rows, int kt, int row_tile) {
    const int t = threadIdx.x, gi = t >> 6, m = (t >> 2) & 15, part = t & 3;
    const size_t gbytes = (size_t) w_rows * 17, cstride = (size_t) w_rows / 2;
    const size_t chunk = (size_t) row_tile * 64;   // two 64-row chunks per 128-row tile, 32 bytes per chunk/column
    const uint8_t* col = w + (size_t) (kt * 4 + gi) * gbytes + (size_t) w_rows + chunk + (size_t) part * 16;
    r.a = ld_cg_u4(col + (size_t) m * cstride);
    r.b = ld_cg_u4(col + (size_t) (m + 16) * cstride);
    if (t < 32)
        r.sc = ld_cg_u4(w + (size_t) (kt * 4 + (t >> 3)) * gbytes + (size_t) row_tile * kRows + (size_t) (t & 7) * 16);
}

// Byte row_in_4 of the word held by lanes base_lane + {0, 1, 2, 3} * stride, gathered into one word.
__device__ __forceinline__ uint32_t cm_xpose4(uint32_t v, int base_lane, int stride, int row_in_4) {
    const uint32_t v0 = __shfl_sync(0xffffffffu, v, base_lane);
    const uint32_t v1 = __shfl_sync(0xffffffffu, v, base_lane + stride);
    const uint32_t v2 = __shfl_sync(0xffffffffu, v, base_lane + 2 * stride);
    const uint32_t v3 = __shfl_sync(0xffffffffu, v, base_lane + 3 * stride);
    const uint32_t sel = 0x0040u + (uint32_t) row_in_4 * 0x0011u;
    return __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410u);
}

// Every thread participates in the warp shuffles. bs is one 128-row CM stage with kRawCm-byte rows.
__device__ __forceinline__ void cm_store(const CmRegs& r, uint8_t* bs) {
    const int t = threadIdx.x, lane = t & 31;
    const int gi = t >> 6, m = (t >> 2) & 15, mg = m >> 2, m2 = m & 3, part = t & 3;
    const int row0 = (part >> 1) * 64 + (part & 1) * 16 + m2;
    const int col_off = 4 + gi * 16 + mg * 4;
    const int base_lane = lane & ~12;
    const uint32_t A[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, B[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t lo = (A[w] & 0x0F0F0F0Fu) | ((B[w] & 0x0F0F0F0Fu) << 4);
        const uint32_t hi = ((A[w] >> 4) & 0x0F0F0F0Fu) | (B[w] & 0xF0F0F0F0u);
        *reinterpret_cast<uint32_t*>(bs + (row0 + 4 * w) * kRawCm + col_off) = cm_xpose4(lo, base_lane, 4, m2);
        *reinterpret_cast<uint32_t*>(bs + (row0 + 32 + 4 * w) * kRawCm + col_off) = cm_xpose4(hi, base_lane, 4, m2);
    }
    if (t < 32) {
        const uint32_t S[4] = {r.sc.x, r.sc.y, r.sc.z, r.sc.w};
        const int gi_s = t >> 3, blk_s = t & 7;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            *reinterpret_cast<uint32_t*>(bs + (blk_s * 16 + 4 * w + gi_s) * kRawCm) = cm_xpose4(S[w], blk_s, 8, gi_s);
    }
}

__device__ __forceinline__ void store_codes(uint8_t* codes, int r, int b, const uint32_t v[4]) {
    const int byte = b * 32;
    *reinterpret_cast<uint4*>(codes + r * kCols + (byte ^ ((r & 7) << 4))) =
        make_uint4(values(v[0] << 4), values(v[1] << 4), values(v[2] << 4), values(v[3] << 4));
    *reinterpret_cast<uint4*>(codes + r * kCols + ((byte + 16) ^ ((r & 7) << 4))) =
        make_uint4(values(v[0]), values(v[1]), values(v[2]), values(v[3]));
}

// The squared ReLU (cap tanh(v / cap), its positive part squared) of 32 rows' outputs of one token, eight a lane of four,
// rounded as mmq's quantizer does.
__device__ __forceinline__ void store_relu2(float (&v)[4][2], ActBlock* to, int part, int lane, float cap, bool keep) {
    const float inv_cap = 1.0f / cap;
    float top = 0.0f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        float u = v[n / 2][n % 2] * inv_cap;
        asm("tanh.approx.f32 %0, %0;" : "+f"(u));
        u = fmaxf(cap * u, 0.0f);
        v[n / 2][n % 2] = u * u;
        top = fmaxf(top, u * u);
    }
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
    if (!keep) return;
    const float inv = top > 0.0f ? __fdividef(127.0f, top) : 0.0f;
    if ((lane & 3) == 0) to->d[part] = top > 0.0f ? __fdividef(1.0f, inv) : 0.0f;
#pragma unroll
    for (int n = 0; n < 4; ++n)
        *reinterpret_cast<uint16_t*>(to->qs + part * 32 + n * 8 + (lane & 3) * 2) =
            (uint16_t) ((uint32_t) fminf(roundf(v[n][0] * inv), 127.0f) | (uint32_t) fminf(roundf(v[n][1] * inv), 127.0f) << 8);
}

__global__ void __launch_bounds__(kThreads, 1) experts_kernel(const Args p) {
    extern __shared__ __align__(128) uint8_t shared[];
    uint8_t *act = shared, *raw = act + kStages * kActBytes, *codes = raw + kStages * kRawBytes;
    float* scales = reinterpret_cast<float*>(codes + kRows * kCols);
    const int tid = threadIdx.x, lane = tid & 31, warp_t = tid >> 7, warp_r = (tid >> 5) & 3;

    // A slot's row tiles are launched one after the other, so its activations come from memory once.
    const int tiles = p.rows / kRows, blocks = (tiles + p.run - 1) / p.run;
    const int slot = blockIdx.x / blocks, tile0 = blockIdx.x % blocks * p.run;
    // Expert e's token tiles are the slots from bounds[e] / kTokens + e on: at least as many as it needs.  Its last slot is
    // bounds[e + 1] / kTokens + e; a vote over the last experts of the groups of 32, then one inside the group.
    const int last = lane * 32 + 31;
    const int group = __popc(__ballot_sync(0xffffffffu, last < p.n && slot > last + p.bounds[min(last + 1, p.n)] / kTokens)) * 32;
    const int in = group + lane;
    const int e = group + __popc(__ballot_sync(0xffffffffu, in < p.n && slot > in + p.bounds[min(in + 1, p.n)] / kTokens));
    if (e >= p.n) return;
    const int begin = p.bounds[e], tok0 = begin + (slot - e - begin / kTokens) * kTokens;
    const int tokens = min(kTokens, p.bounds[e + 1] - tok0);
    if (tok0 < begin || tokens <= 0) return;   // the slots before the first expert, and an expert's spare one
    const uint8_t* w = (p.ptrs ? p.ptrs[e] : p.base + e * p.stride);
    const int stride = p.cols / 32 * 17, steps = p.cols / kCols, end = min(p.run, tiles - tile0) * steps;

    // step i: columns i % steps of row tile i / steps
    const auto load = [&](int i) {
        const int st = i % kStages, k = i % steps;
        const uint8_t* from = p.act + (k * p.act_rows + tok0) * kActBlock;
        uint8_t* to = act + st * kActBytes;
#pragma unroll
        for (int id = 0; id < kActBytes / 16; id += kThreads) {
            const int o = (id + tid) * 16;
            if (o < tokens * kActBlock)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su(to + o)), "l"(from + o) : "memory");
        }
        if (p.colmajor) {
            CmRegs cm;
            cm_load(cm, w, p.rows, k, tile0 + i / steps);
            cm_store(cm, raw + st * kRawBytes);
        } else {
            const uint8_t* wk = w + (size_t) (tile0 + i / steps) * kRows * stride + (k * 68 & ~7);
#pragma unroll
            for (int id = 0; id < kRawRowBytes / 8; id += kThreads) {
                const int r = (id + tid) / 9, c = (id + tid) % 9 * 8;
                if (id + tid < kRawRowBytes / 8)
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(su(raw + st * kRawBytes + r * kRawRow + c)),
                                 "l"(wk + (size_t) r * stride + c) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // a row's 16-byte chunks turn with the row, so a warp's rows leave different banks
    const auto at = [](int row, int byte) { return row * kCols + (byte ^ ((row & 7) << 4)); };

    float sum[4][4][4] = {};
    load(0);
    for (int i = 0; i < end; ++i) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // this stage has landed, and every warp is done with the last one, which the next load overwrites
        if (i + 1 < end) load(i + 1);
        const uint8_t *act_k = act + i % kStages * kActBytes;
        const uint8_t* raw_k = raw + i % kStages * kRawBytes + (p.colmajor ? 0 : i % steps % 2 * 4);
#pragma unroll
        for (int id = 0; id < kRows * 4; id += kThreads) {
            const int r = (id + tid) / 4, b = (id + tid) % 4;
            uint32_t v[4];
            if (p.colmajor) {
                // CM stage: four scales followed by four contiguous 16-byte code groups. The code bytes are already
                // packed in the row-major nibble order, so no funnel shift or scale-byte alignment is needed here.
                const uint8_t* row = raw_k + r * kRawCm;
                scales[b * kRows + r] = mxfp4_scale(row[b]);
                const uint32_t* q = reinterpret_cast<const uint32_t*>(row + 4 + b * 16);
                v[0] = q[0], v[1] = q[1], v[2] = q[2], v[3] = q[3];
            } else {
                const uint8_t* block = raw_k + r * kRawRow + b * 17;
                scales[b * kRows + r] = mxfp4_scale(*block);
                const uint32_t* q = reinterpret_cast<const uint32_t*>(block + 1 - (b + 1) % 4);
                const uint32_t q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = b == 3 ? 0u : q[4];
                const int shift = (b + 1) % 4 * 8;
                v[0] = __funnelshift_r(q0, q1, shift), v[1] = __funnelshift_r(q1, q2, shift);
                v[2] = __funnelshift_r(q2, q3, shift), v[3] = __funnelshift_r(q3, q4, shift);
            }
            store_codes(codes, r, b, v);
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t wt[2][4];
            float2 ws[4];
#pragma unroll
            for (int n = 0; n < 2; ++n)
                load_tile(wt[n], codes + at(warp_r * 32 + n * 16 + (lane & 7) + (lane >> 4) * 8, b * 32 + (lane >> 3 & 1) * 16));
#pragma unroll
            for (int n = 0; n < 4; ++n)
                ws[n] = *reinterpret_cast<const float2*>(scales + b * kRows + warp_r * 32 + n * 8 + (lane & 3) * 2);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int t = (m * 2 + warp_t) * 16;
                if (t >= tokens) break;
                const uint8_t* at0 = act_k + t * kActBlock;
                uint32_t a[4];
                load_tile(a, at0 + ((lane & 7) + (lane >> 3 & 1) * 8) * kActBlock + 16 + b * 32 + (lane >> 4) * 16);
                const float s0 = *reinterpret_cast<const float*>(at0 + (lane >> 2) * kActBlock + b * 4);
                const float s1 = *reinterpret_cast<const float*>(at0 + ((lane >> 2) + 8) * kActBlock + b * 4);
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int d[4] = {};
                    mma(d, a, wt[n / 2][n % 2 * 2], wt[n / 2][n % 2 * 2 + 1]);
                    sum[m][n][0] = __fmaf_rn((float) d[0] * ws[n].x, s0, sum[m][n][0]);
                    sum[m][n][1] = __fmaf_rn((float) d[1] * ws[n].y, s0, sum[m][n][1]);
                    sum[m][n][2] = __fmaf_rn((float) d[2] * ws[n].x, s1, sum[m][n][2]);
                    sum[m][n][3] = __fmaf_rn((float) d[3] * ws[n].y, s1, sum[m][n][3]);
                }
            }
        }
        if (i % steps == steps - 1) {
            const int tile = tile0 + i / steps;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if ((m * 2 + warp_t) * 16 >= tokens) break;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int t = (m * 2 + warp_t) * 16 + h * 8 + (lane >> 2);
                    float v[4][2];
#pragma unroll
                    for (int n = 0; n < 8; ++n) v[n / 2][n % 2] = sum[m][n / 2][h * 2 + n % 2], sum[m][n / 2][h * 2 + n % 2] = 0.0f;
                    if (p.relu2) {
                        store_relu2(v, reinterpret_cast<ActBlock*>(p.relu2) + tile * p.act_rows + tok0 + t, warp_r, lane, p.cap,
                                    t < tokens);
                    } else if (t < tokens) {
                        float* out = p.dst + (int64_t) p.ids[tok0 + t] * p.ld + tile * kRows + warp_r * 32 + (lane & 3) * 2;
#pragma unroll
                        for (int n = 0; n < 4; ++n) *reinterpret_cast<float2*>(out + n * 8) = make_float2(v[n][0], v[n][1]);
                    }
                }
            }
        }
    }
}

}  // namespace

bool mxfp4_fits(const Product& p) {
    return p.w_rows % kRows == 0 && p.w_cols % (2 * kCols) == 0 && p.n <= 1024;
}

void mxfp4_load() { cudaFuncSetAttribute(experts_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared); }

void mxfp4_run(const Product& p, void* stream) {
    mxfp4_load();
    // enough steps a block to pay for its start
    const int run = std::max<int>(1, kSteps * kCols / (int) p.w_cols), blocks = ((int) p.w_rows / kRows + run - 1) / run;
    const Args a{reinterpret_cast<const uint8_t* const*>(p.w_ptrs), static_cast<const uint8_t*>(p.w), p.expert_bytes,
                 static_cast<const uint8_t*>(p.xq), p.bounds, p.ids, p.dst, p.ld_dst, p.total_rows, p.n, (int) p.w_rows,
                 (int) p.w_cols, run, static_cast<uint8_t*>(p.relu2_q8), p.relu2_cap, p.colmajor_w4};
    experts_kernel<<<(unsigned) ((p.total_rows / kTokens + p.n) * blocks), kThreads, kShared,
                     (cudaStream_t) stream>>>(a);
}

}  // namespace basalt::prefill::mmq
