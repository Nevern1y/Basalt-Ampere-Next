// DeepSeek-V4.1 prompt-chunk sparse MQA on tensor cores: one block per (chunk of 64 keys, group of 16 heads, token).
// The key rows are gathered once into shared memory and serve as both K and V. The chunk statistics and the merge with
// the sink follow the layout of the scalar kernel in attn_mqa.cu.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/throw.hpp"
#include "cache_rows.cuh"
#include "mqa_tc_helpers.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>

namespace basalt::models::deepseek41 {
namespace {

using mqa_tc::e2m1x8_to_h8;
using mqa_tc::e4m3x16_to_h16;
using mqa_tc::e4m3x16_to_h16_b;
using mqa_tc::e4m3x2_scale;
using mqa_tc::ldsm4;
using mqa_tc::ldsm4t;
using mqa_tc::mma16816_hacc;

// Keys per MMA tile. A wider tile gives each warp a longer key span in QK^T, so one ldmatrix.x4 of a Q fragment
// feeds more MMA and the tile spends fewer shared-memory wavefronts per key.
#ifndef R3D_MMA_CELLS
#define R3D_MMA_CELLS 64
#endif
constexpr int kMmaCells = R3D_MMA_CELLS;
constexpr int kLd = kAttnHeadDim + 8;   // 520 halves (zero bank conflicts for ldmatrix)
constexpr int kBlockHeads = 32;         // 2 blocks of 32 heads = 64 heads total
constexpr int kThreads = 512;           // 16 warps/block (4 warps/sub-core)

// Warp layout of QK^T: 16 warps = 2 head-row groups x kDimGroups head-dim groups x kKeyGroups key groups.
// The tile-bound layout (kPLd, kKeysPerWarp, kKeysPerLane, kRowSub) follows from the tile and lives in the kernel,
// which is instantiated once per tile.
constexpr int kWarps = kThreads / 32;                    // 16
#ifndef R3D_DIM_GROUPS
#define R3D_DIM_GROUPS 4
#endif
constexpr int kDimGroups = R3D_DIM_GROUPS;                            // head-dim groups of QK^T across the warps
constexpr int kKeyGroups = kWarps / (2 * kDimGroups);    // key groups of QK^T (the 2 is the head-row groups)
constexpr int kKeysPerWarp = kMmaCells / kKeyGroups;     // keys one warp owns with the default tile (asserts)
constexpr int kDimsPerWarp = kAttnHeadDim / kDimGroups;  // head dims one warp reduces in QK^T
constexpr int kKkIters = kDimsPerWarp / 32;              // MMA k-steps of 32 dims per warp

// The dynamic smem one tile needs. The wide default is 139,776 B, past the 101,376-B per-block opt-in of sm_86 and
// sm_89, so launch_fused() gives such cards the 32-key tile (87,936 B): the key tile the kernel shipped with.
constexpr size_t smem_bytes(int cells) {
    return (size_t) (kBlockHeads * kLd + cells * kLd + kBlockHeads * (cells + 8)) * 2 +
           ((size_t) kDimGroups * kBlockHeads * (cells + 4) + 2 * kBlockHeads) * sizeof(float) +   // sp rows padded by 4
           (size_t) cells * sizeof(int);
}
constexpr int kNarrowCells = 32;
constexpr size_t kSmemBytes = smem_bytes(kMmaCells);
constexpr size_t kSmemNarrow = smem_bytes(kNarrowCells);

static_assert(kWarps % (2 * kDimGroups) == 0, "QK^T warp layout must cover all warps");
static_assert(kMmaCells % kKeyGroups == 0 && kKeysPerWarp % 8 == 0, "keys per warp must split the tile into n-tiles");
static_assert(kMmaCells % 32 == 0 && kAttnHeadDim % kDimGroups == 0, "tile/softmax layout");
static_assert(kSmemBytes <= 163u * 1024u, "dynamic shared memory exceeds the sm_80 per-block limit");
static_assert(kSmemNarrow <= 99u * 1024u, "the narrow tile must fit the sm_86 per-block limit");

__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// Single-pass fused Flash-MLA kernel for DeepSeek-V4.1 prompt chunks:
// - 2 blocks per token (32 heads/block, 16 warps = 512 threads): eliminates o_part global write/read, mqa_tc_merge,
//   and redundant Q reloads (1x Q load instead of 10x).
// - 16 threads/key coalesced 128-bit loads directly from FP8 window (528 B) and FP4 compressed (288 B) rows.
// - 2x-rate FP16-accumulate MMA (mma.m16n8k16.f16.f16.f16.f16) flushed to FP32 per 32-dim pair (QK^T) and per 16-key
//   group (PV), hardware __expf softmax, and fused in-register inverse RoPE on dims 448..511.
template <bool kPacked, int Cells>
__global__ void __launch_bounds__(kThreads, 1) mqa_tc_fused_kernel(MqaArgs a, bool sparse) {
    extern __shared__ __align__(128) unsigned char smraw[];
    // the tile this instantiation runs: the wide default, or the narrow one for cards whose smem cannot hold it
    constexpr int kMmaCells = Cells;
    constexpr int kPLd = kMmaCells + 8;
    constexpr int kKeysPerWarp = kMmaCells / kKeyGroups;
    constexpr int kKeyTiles = kKeysPerWarp / 8;
    constexpr int kKeysPerLane = kMmaCells / 32;
    constexpr int kRowSub = kMmaCells / 32;
    static_assert(kMmaCells % kKeyGroups == 0 && kKeysPerWarp % 8 == 0, "keys per warp must split the tile into n-tiles");
    static_assert(kMmaCells % 32 == 0, "tile/softmax layout");
    constexpr int M = kBlockHeads;
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + M * kPLd);   // [kDimGroups][M][kSPLd], padded 4 so a warp's row writes miss the 8-way bank aliasing of stride 64
    constexpr int kSPLd = kMmaCells + 4;
    float* alpha_s = sp + kDimGroups * M * kSPLd;   // sp is [kDimGroups][M][kSPLd]
    float* l_s = alpha_s + M;
    int* row_ok = reinterpret_cast<int*>(l_s + M);

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * M, t = (int) blockIdx.y;
    const int id = lane >> 3, r8 = lane & 7;
    const int rg = w & 1;
    const int kh = (w >> 1) % kDimGroups;   // head-dim group of QK^T
    const int cp = (w >> 1) / kDimGroups;   // key group of QK^T
    const int dq = w >> 1;   // 0..7 (64 dims/warp)
    const int c_load = tid >> 4, l16 = tid & 15;

    // Load scaled Q (32 x 512 floats = 4096 float4 = 8 float4/thread) -> FP16 in smem.
    const float4* qg4 = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + h0) * kAttnHeadDim);
    const float sc_q = a.scale;
#pragma unroll
    for (int i = tid; i < M * (kAttnHeadDim / 4); i += kThreads) {
        const float4 v = qg4[i];
        const __half2 h01 = __floats2half2_rn(v.x * sc_q, v.y * sc_q);
        const __half2 h23 = __floats2half2_rn(v.z * sc_q, v.w * sc_q);
        const int h = i >> 7, e4 = i & 127;
        *reinterpret_cast<uint2*>(qh + h * kLd + e4 * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }

    float m[2], l[2];
    m[0] = a.sinks[h0 + w * 2];
    m[1] = a.sinks[h0 + w * 2 + 1];
    l[0] = 1.f;
    l[1] = 1.f;
    if (tid < M) l_s[tid] = 1.f;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int wn = a.win_n[t];
    const int64_t wstart = a.win_start[t];
    const int wcap = a.win_cap;
    const int n_sel = sparse ? a.n_sel : 0;
    const int comp_lim = sparse ? a.comp_limit[t] : 0;
    const int32_t* sel_row = sparse ? (a.sel + (size_t) t * n_sel) : nullptr;
    const uint8_t* win_base = static_cast<const uint8_t*>(a.win);
    const uint8_t* comp_base = static_cast<const uint8_t*>(a.comp);

    auto run_mma_tile = [&]() {
        // S = Q K^T (2x-rate FP16 MMA per 32-dim pair, flushed to FP32 every kk for <3e-4 accuracy).
        {
            float cf[kKeyTiles][4];
#pragma unroll
            for (int g = 0; g < kKeyTiles; ++g) cf[g][0] = cf[g][1] = cf[g][2] = cf[g][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < kKkIters; ++kk) {
                const int kb = kh * kDimsPerWarp + kk * 32;
                uint32_t ah0[4], ah1[4];
                ldsm4(ah0, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(ah1, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                uint32_t ch[kKeyTiles][2];
#pragma unroll
                for (int g = 0; g < kKeyTiles; ++g) ch[g][0] = ch[g][1] = 0u;
#pragma unroll
                for (int g = 0; g < kKeyTiles; ++g) {
                    uint32_t b[4];
                    ldsm4(b, ks + (cp * kKeysPerWarp + g * 8 + r8) * kLd + kb + id * 8);
                    mma16816_hacc(ch[g], ah0, b[0], b[1]);
                    mma16816_hacc(ch[g], ah1, b[2], b[3]);
                }
#pragma unroll
                for (int g = 0; g < kKeyTiles; ++g) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ch[g][0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ch[g][1]));
                    cf[g][0] += f0.x; cf[g][1] += f0.y; cf[g][2] += f1.x; cf[g][3] += f1.y;
                }
            }
            const int row = rg * 16 + (lane >> 2);
            const int col0 = cp * kKeysPerWarp + (lane & 3) * 2;
#pragma unroll
            for (int g = 0; g < kKeyTiles; ++g) {
                const int col = col0 + g * 8;
                sp[(kh * M + row) * kSPLd + col] = cf[g][0];
                sp[(kh * M + row) * kSPLd + col + 1] = cf[g][1];
                sp[(kh * M + row + 8) * kSPLd + col] = cf[g][2];
                sp[(kh * M + row + 8) * kSPLd + col + 1] = cf[g][3];
            }
        }
        __syncthreads();

        // Online softmax: 2 heads/warp, kKeysPerLane keys/lane (lane owns keys lane and 32+lane).
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = w * 2 + hh;
            float sc[kKeysPerLane], p[kKeysPerLane];
            float mx = -INFINITY, sum = 0.f;
#pragma unroll
            for (int q = 0; q < kKeysPerLane; ++q) {
                const int key = q * 32 + lane;
                float v = 0.f;
#pragma unroll
                for (int g = 0; g < kDimGroups; ++g) v += sp[(g * M + h) * kSPLd + key];
                sc[q] = row_ok[key] ? v : -INFINITY;
                mx = fmaxf(mx, sc[q]);
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m[hh], mx);
            const float alpha = __expf(m[hh] - nm);
#pragma unroll
            for (int q = 0; q < kKeysPerLane; ++q) {
                p[q] = row_ok[q * 32 + lane] ? __expf(sc[q] - nm) : 0.f;
                sum += p[q];
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
#pragma unroll
            for (int q = 0; q < kKeysPerLane; ++q)
                ph[h * kPLd + q * 32 + lane] = __half_as_ushort(__float2half_rn(p[q]));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h] = l[hh];
            }
        }
        __syncthreads();

        // O = O * alpha + P V (2x-rate FP16 MMA per 16-key group -> FP32 acc[]).
        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
            uint32_t d[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) d[j][0] = d[j][1] = 0u;
            // 16-key groups across the whole tile; unchanged apart from the tile width.
#pragma unroll
            for (int s2 = 0; s2 < kMmaCells / 16; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 + jj * 16 + (id >> 1) * 8);
                    mma16816_hacc(d[2 * jj], ah, b[0], b[1]);
                    mma16816_hacc(d[2 * jj + 1], ah, b[2], b[3]);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[j][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[j][1]));
                acc[j][0] += f0.x; acc[j][1] += f0.y;
                acc[j][2] += f1.x; acc[j][3] += f1.y;
            }
        }
    };

    // Phase 1: Window rows (FP8 packed or FP16).
    for (int j0 = 0; j0 < wn; j0 += kMmaCells) {
        __syncthreads();
        // A tile is kRowSub groups of 32 key rows; the 512 threads fill one group per pass (16 threads/row).
        for (int sub = 0; sub < kRowSub; ++sub) {
            const int slot = sub * 32 + c_load;
            const int j = j0 + slot;
            const bool vc = j < wn;
            int r = -1;
            if (vc) {
                r = (int) ((wstart + j) % wcap);
                if (r < 0) r += wcap;
            }
            if (l16 == 0) row_ok[slot] = vc ? 1 : 0;
            uint16_t* dst = ks + slot * kLd + l16 * 32;
            if constexpr (kPacked) {
                if (vc) {
                    const uint8_t* row = win_base + (size_t) r * kWinRowBytes;
                    const uint4 u0 = reinterpret_cast<const uint4*>(row)[l16 * 2];
                    const uint4 u1 = reinterpret_cast<const uint4*>(row)[l16 * 2 + 1];
                    // PRMT/shift decode, 24 instructions per 8 codes: the 2^8 rides in the scale (2^(sb-119)).
                    const __half2 hs = __float2half2_rn(rows::ue8m0_value(row[kLatent + l16]) * 256.0f);
                    *reinterpret_cast<uint4*>(dst) = e4m3x16_to_h16(u0, hs);
                    *reinterpret_cast<uint4*>(dst + 8) = e4m3x16_to_h16_b(u0, hs);
                    *reinterpret_cast<uint4*>(dst + 16) = e4m3x16_to_h16(u1, hs);
                    *reinterpret_cast<uint4*>(dst + 24) = e4m3x16_to_h16_b(u1, hs);
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst) = z;
                    *reinterpret_cast<uint4*>(dst + 8) = z;
                    *reinterpret_cast<uint4*>(dst + 16) = z;
                    *reinterpret_cast<uint4*>(dst + 24) = z;
                }
            } else {
                if (vc) {
                    const uint4* src = reinterpret_cast<const uint4*>(win_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                    *reinterpret_cast<uint4*>(dst) = src[0];
                    *reinterpret_cast<uint4*>(dst + 8) = src[1];
                    *reinterpret_cast<uint4*>(dst + 16) = src[2];
                    *reinterpret_cast<uint4*>(dst + 24) = src[3];
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst) = z;
                    *reinterpret_cast<uint4*>(dst + 8) = z;
                    *reinterpret_cast<uint4*>(dst + 16) = z;
                    *reinterpret_cast<uint4*>(dst + 24) = z;
                }
            }
        }
        __syncthreads();
        run_mma_tile();
    }

    // Phase 2: Selected compressed rows (FP4 packed or FP16).
    for (int j0 = 0; j0 < n_sel; j0 += kMmaCells) {
        int r[kRowSub];
        bool mine = false;
        for (int sub = 0; sub < kRowSub; ++sub) {
            r[sub] = -1;
            const int j = j0 + sub * 32 + c_load;
            if (j < n_sel) {
                const int id_c = sel_row[j];
                if (id_c >= 0 && id_c < comp_lim) r[sub] = id_c;
            }
            mine |= (r[sub] >= 0);
        }
        const bool any = __syncthreads_or(mine);
        if (!any) continue;
        for (int sub = 0; sub < kRowSub; ++sub) {
            const int slot = sub * 32 + c_load;
            if (l16 == 0) row_ok[slot] = r[sub] >= 0 ? 1 : 0;
            uint16_t* dst = ks + slot * kLd + l16 * 32;
            if constexpr (kPacked) {
                if (r[sub] >= 0) {
                    const uint8_t* row = comp_base + (size_t) r[sub] * kCompRowBytes;
                    const uint4 q = reinterpret_cast<const uint4*>(row)[l16];
                    const uint32_t sc16 = reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
                    // PRMT-table decode, 20 instructions per 8 codes; the two E4M3 scale bytes decode once.
                    const __half2 sh = e4m3x2_scale(sc16);
                    const __half2 hs0 = __half2half2(__low2half(sh)), hs1 = __half2half2(__high2half(sh));
                    *reinterpret_cast<uint4*>(dst) = e2m1x8_to_h8(q.x, hs0);
                    *reinterpret_cast<uint4*>(dst + 8) = e2m1x8_to_h8(q.y, hs0);
                    *reinterpret_cast<uint4*>(dst + 16) = e2m1x8_to_h8(q.z, hs1);
                    *reinterpret_cast<uint4*>(dst + 24) = e2m1x8_to_h8(q.w, hs1);
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst) = z;
                    *reinterpret_cast<uint4*>(dst + 8) = z;
                    *reinterpret_cast<uint4*>(dst + 16) = z;
                    *reinterpret_cast<uint4*>(dst + 24) = z;
                }
            } else {
                if (r[sub] >= 0) {
                    const uint4* src = reinterpret_cast<const uint4*>(comp_base + (size_t) r[sub] * kAttnHeadDim * 2) + l16 * 4;
                    *reinterpret_cast<uint4*>(dst) = src[0];
                    *reinterpret_cast<uint4*>(dst + 8) = src[1];
                    *reinterpret_cast<uint4*>(dst + 16) = src[2];
                    *reinterpret_cast<uint4*>(dst + 24) = src[3];
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst) = z;
                    *reinterpret_cast<uint4*>(dst + 8) = z;
                    *reinterpret_cast<uint4*>(dst + 16) = z;
                    *reinterpret_cast<uint4*>(dst + 24) = z;
                }
            }
        }
        __syncthreads();
        run_mma_tile();
    }

    __syncthreads();
    // Normalize, apply fused inverse RoPE on dims 448..511 (dq == 7), and store float2 to a.out.
    const int row = rg * 16 + (lane >> 2);
    const float i0 = 1.f / l_s[row], i1 = 1.f / l_s[row + 8];
    const float pos_f = (float) a.pos[t];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dd = dq * 64 + j * 8 + (lane & 3) * 2;
        float x0 = acc[j][0] * i0, x1 = acc[j][1] * i0;
        float y0 = acc[j][2] * i1, y1 = acc[j][3] * i1;
        if (dq == 7) {
            const float step = a.rope.step[(dd - kAttnNopeDim) >> 1];
            rotate_pair(x0, x1, pos_f, step, a.rope.mscale, true);
            rotate_pair(y0, y1, pos_f, step, a.rope.mscale, true);
        }
        *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row) * kAttnHeadDim + dd) = make_float2(x0, x1);
        *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row + 8) * kAttnHeadDim + dd) = make_float2(y0, y1);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

template <bool kPacked, int Cells>
void launch_tile(const MqaArgs& a, bool sparse, cudaStream_t s, size_t smem, std::atomic<bool>& opt_in) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !opt_in.load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(mqa_tc_fused_kernel<kPacked, Cells>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        if (dev >= 0 && dev < 64) opt_in.store(true, std::memory_order_release);
    }
    mqa_tc_fused_kernel<kPacked, Cells><<<dim3(kAttnHeads / kBlockHeads, a.n_tokens), kThreads, smem, s>>>(a, sparse);
    check("mqa_tc_fused");
}

template <bool kPacked>
void launch_fused(const MqaArgs& a, bool sparse, cudaStream_t s) {
    static std::atomic<bool> attr[64];        // the shared-memory opt-in is per device and per tile
    static std::atomic<bool> attr_narrow[64];
    static std::atomic<int> tile[64];         // 0: not asked yet, 1: the wide tile, 2: the narrow one
    int dev = 0;
    cudaGetDevice(&dev);
    const int slot = dev >= 0 && dev < 64 ? dev : 0;
    int t = dev >= 0 && dev < 64 ? tile[slot].load(std::memory_order_acquire) : 0;
    if (t == 0) {
        int smem_max = 0;
        // the narrow tile only on a card that says it holds the narrow one but not the wide one; a card that cannot
        // answer keeps the wide path, where the launch itself reports what it could not take
        t = dev >= 0 &&
                    cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                    smem_max < (int) kSmemBytes && smem_max >= (int) kSmemNarrow
                ? 2 : 1;
        if (dev >= 0 && dev < 64) tile[slot].store(t, std::memory_order_release);
    }
    if (t == 2) launch_tile<kPacked, kNarrowCells>(a, sparse, s, kSmemNarrow, attr_narrow[slot]);
    else launch_tile<kPacked, kMmaCells>(a, sparse, s, kSmemBytes, attr[slot]);
}

}  // namespace

void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream) {
    (void) workspace;
    const bool packed = a.win_type == LatentType::Fp8;
    if (a.n_tokens < 1 || a.n_sel > 512 || a.n_sel < 0 || (a.win_type != LatentType::Fp8 && a.win_type != LatentType::F16) ||
        (a.sel && a.n_sel > 0 && a.comp_type != (packed ? LatentType::Fp4 : LatentType::F16)))
        basalt::throw_invalid("sparse_mqa_tc: arguments");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    if (packed) launch_fused<true>(a, sparse, s);
    else launch_fused<false>(a, sparse, s);
}

}  // namespace basalt::models::deepseek41
