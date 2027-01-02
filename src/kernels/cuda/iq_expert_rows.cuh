// src/kernels/cuda/iq_expert_rows.cuh - a gateless expert's rows in a grid format (IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S), a tile of weight
// rows a block: the up rows (latent 768) with their squared ReLU and q8_1 blocks in one kernel, and the down rows.
//
// The arithmetic is row_dot_multi's (gu2's form of it) and relu2_q8_1_entries_kernel's in the same order, so the bits are those of
// native_gu_multi_kernel, relu2_q8_1_entries_kernel and native_down_multi_kernel. What changes is where the operands come from: a row is a
// few calls a lane, too few to hide the waits for the plan, the weights and the grid, so a tile's bytes are fetched together into shared
// memory beside the grid and read there.
#pragma once

#include "gu2.cuh"
#include "iq_kernels_quant.cuh"
#include "iq_kernels_vecdot.cuh"
#include "mxfp4_cpasync.cuh"
#include "warp_halve.cuh"

namespace basalt::kernels {
namespace {

template<int T> inline constexpr int kIqSuper = 0;   // bytes of 256 values
template<> inline constexpr int kIqSuper<16> = 66;
template<> inline constexpr int kIqSuper<18> = 98;
template<> inline constexpr int kIqSuper<21> = 110;
template<> inline constexpr int kIqSuper<22> = 82;
#define IQ_ROWS_FMTS(X) X(16) X(18) X(21) X(22)

constexpr int kIqEnt = 4;   // entries of a group taken together

inline bool iq_rows_format(int t) { return t == 16 || t == 18 || t == 21 || t == 22; }
inline int iq_super_bytes(int t) { return t == 16 ? 66 : t == 18 ? 98 : t == 21 ? 110 : 82; }

// whether both kernels take the expert's rows: they go together, since only this down reads this up's activations (IqActs)
inline bool iq_rows_usable(const NativeExpertLayout& L) {
    return iq_rows_format(L.gu_type) && L.up_type == L.gu_type && L.n_embd == 768 && L.n_ff == 4096 &&
           L.up_row == (size_t) 3 * iq_super_bytes(L.gu_type) && L.up_off % 16 == 0 && L.bytes % 16 == 0 &&
           iq_rows_format(L.d_type) && L.d_row == (size_t) 16 * iq_super_bytes(L.d_type) && L.down_off % 16 == 0;
}
// Group rows of the grid: a block goes on to the group this many further, so its grid is staged once for several tiles and a captured
// launch padded to its caps starts few blocks with nothing to do.
constexpr int kIqGridGroups = 16;

// The decode below makes Fmt2<T>::load's integers from staged words in fewer instructions: signs, indices and parities by byte
// permutes and three-input bitwise operations, and offsets instead of masked pointers, which keep the loads shared ones.

// the 32-bit value at the even byte offset o of the words s
__device__ __forceinline__ uint32_t iq_at(const uint32_t* s, uint32_t o) { return __funnelshift_r(s[o >> 2], s[(o >> 2) + 1], o << 3); }

template<unsigned kSel>
__device__ __forceinline__ uint32_t iq_prmt(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(kSel));
    return r;
}
template<unsigned kLut>
__device__ __forceinline__ uint32_t iq_lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(kLut));
    return r;
}
__device__ __forceinline__ uint32_t iq_select(uint32_t a, uint32_t b, uint32_t mask) { return iq_lop3<0xe4>(a, b, mask); }   // a where mask is set, else b
// byte I of q under byte I of hi (each of hi's bytes below 128: its sign fills the two bytes above)
template<int I>
__device__ __forceinline__ uint32_t iq_index(uint32_t q, uint32_t hi) { return iq_prmt<(I | (4 + I) << 4 | (12 + I) << 8 | (12 + I) << 12)>(q, hi); }

// bits 8 P + 4 H, + 4 of sg: byte j all ones where bit j is set
template<int P, int H>
__device__ __forceinline__ uint32_t iq_mask(uint32_t sg) {
    const uint32_t s = sg >> 8 * P;
    return gu2::prmt_sign(H ? (s & 0xf0u) * 0x01020408u : (s & 0x0fu) * 0x10204080u);
}

// four fields of seven sign bits, each with its parity as the eighth (kmasks' signs)
__device__ __forceinline__ uint32_t iq_signs7(uint32_t a) {
    const uint32_t v = iq_select(iq_select(iq_select(a, a << 1, 0x7fu), a << 2, 0x7fffu), a << 3, 0x7fffffu) & 0x7f7f7f7fu;
    uint32_t p = v ^ v >> 4;
    p ^= p >> 2;
    p ^= p >> 1;
    return v | (p << 7 & 0x80808080u);
}

// A grid word as the block stages it, and its bytes negated where m is all ones. The IQ3_S bytes g are odd, so -g is ~g with bit 0 set.
// The IQ3_XXS bytes are 8 n + 4 and 62: 8 n + 4 and its negation differ in the bits from 3 up, and 62 in bit 2 too, so the staged bit 2
// says which of the two a byte is.
template<int T>
__device__ __forceinline__ uint32_t iq_grid_word(uint32_t g) { return T == 18 ? g ^ (~g & 0x02020202u) << 1 : g; }
template<int T>
__device__ __forceinline__ int iq_neg(uint32_t g, uint32_t m) {
    if constexpr (T == 21) return (int) iq_lop3<0xbe>(g, m, 0x01010101u);
    else if constexpr (T == 18) {
        return (int) iq_lop3<0x7a>(iq_lop3<0x78>(g, m, 0xf8f8f8f8u), m, 0x04040404u);   // g ^ (m & f8), then in bit 2 ~(it & m)
    } else return gu2::neg(g, m);
}

// part j (32 values) of the 256 values at byte offset b of the staged words s
template<int T>
__device__ __forceinline__ typename gu2::Fmt2<T>::W iq_part(const uint32_t* s, uint32_t b, int j, const uint32_t* grid) {
    typename gu2::Fmt2<T>::W r;
    const uint8_t* bytes = (const uint8_t*) s;
    r.dw = __half2float(*(const __half*) (bytes + b));
    uint32_t sg;
    if constexpr (T == 18 || T == 21) {
        const uint32_t o = b + 2 + 8 * j, w0 = s[o >> 2], w1 = s[(o >> 2) + 1], w2 = s[(o >> 2) + 2];
        const uint32_t q0 = __funnelshift_r(w0, w1, o << 3), q1 = __funnelshift_r(w1, w2, o << 3);
        uint32_t h0 = 0, h1 = 0;
        if constexpr (T == 21) {
            const uint32_t qh = bytes[b + 66 + j];
            h0 = (qh & 0xfu) * 0x00204081u & 0x01010101u;
            h1 = (qh >> 4) * 0x00204081u & 0x01010101u;
            sg = iq_at(s, b + 74 + 4 * j);
            r.ls = 1 + 2 * (int) (bytes[b + 106 + (j >> 1)] >> 4 * (j & 1) & 0x0Fu);
        } else {
            const uint32_t aux = iq_at(s, b + 66 + 4 * j);
            sg = iq_signs7(aux);
            r.ls = (int) (aux >> 28);
        }
        const auto part = [&]<int P>() {
            const uint32_t q = P < 2 ? q0 : q1, h = P < 2 ? h0 : h1;
            r.g[2 * P + 0] = iq_neg<T>(grid[iq_index<2 * (P & 1)>(q, h)], iq_mask<P, 0>(sg));
            r.g[2 * P + 1] = iq_neg<T>(grid[iq_index<2 * (P & 1) + 1>(q, h)], iq_mask<P, 1>(sg));
        };
        part.template operator()<0>(), part.template operator()<1>(), part.template operator()<2>(), part.template operator()<3>();
    } else {
        uint32_t q, h = 0;
        if constexpr (T == 16) {
            const uint32_t o = b + 2 + 8 * j, w0 = s[o >> 2], w1 = s[(o >> 2) + 1], w2 = s[(o >> 2) + 2];
            q = __funnelshift_r(w0, w1, o << 3);
            const uint32_t aux = __funnelshift_r(w1, w2, o << 3);
            sg = iq_signs7(aux);
            r.ls = aux >> 27 | 1;
        } else {
            q = iq_at(s, b + 2 + 4 * j);
            sg = iq_at(s, b + 34 + 4 * j);
            const uint32_t qh = bytes[b + 66 + j], sc = bytes[b + 74 + j], t = qh | qh << 12;
            h = (t | t << 6) & 0x03030303u;
            r.ls0 = (int) (sc & 0x0Fu);
            r.ls1 = (int) (sc >> 4);
        }
        const auto part = [&]<int P>() {
            const uint2 g = ((const uint2*) grid)[iq_index<P>(q, h)];
            r.g[2 * P + 0] = iq_neg<T>(g.x, iq_mask<P, 0>(sg));
            r.g[2 * P + 1] = iq_neg<T>(g.y, iq_mask<P, 1>(sg));
        };
        part.template operator()<0>(), part.template operator()<1>(), part.template operator()<2>(), part.template operator()<3>();
    }
    return r;
}

// Fmt2<T>::apply's integer over an activation block's eight words
template<int T>
__device__ __forceinline__ int iq_dot(const typename gu2::Fmt2<T>::W& w, const int (&x)[8]) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) s0 = ggml_cuda_dp4a(w.g[i], x[i], s0);
    if constexpr (T == 22) {
#pragma unroll
        for (int i = 4; i < 8; ++i) s1 = ggml_cuda_dp4a(w.g[i], x[i], s1);
        return (s0 * w.ls0 + s1 * w.ls1 + (s0 + s1) / 2) / 4;
    } else {
#pragma unroll
        for (int i = 4; i < 8; ++i) s0 = ggml_cuda_dp4a(w.g[i], x[i], s0);
        return T == 16 ? s0 * w.ls / 8 : T == 18 ? (w.ls * s0 + s0 / 2) / 2 : s0 * w.ls;
    }
}

// An entry's squared activations between the two kernels: the q8_1 blocks' codes together, then their (scale, sum) pairs, in the bytes
// the blocks would take. A block of 36 bytes is nine narrow loads, this is three.
struct IqActs {
    int8_t* codes;
    ggml_half2* ds;
    __device__ __forceinline__ IqActs(void* hq, int e, long long n_ff)
        : codes((int8_t*) hq + (size_t) e * (n_ff / 32) * sizeof(block_q8_1)), ds((ggml_half2*) (codes + n_ff)) {}
};

template<int T>
__device__ __forceinline__ void iq_stage_grid(uint32_t* s, int tid) {
    const uint32_t* table = gu2::table_grid<T>();
#pragma unroll
    for (int i = tid; i < gu2::Fmt2<T>::kGridWords; i += 256) s[i] = iq_grid_word<T>(__ldg(table + i));
}

__device__ __forceinline__ void iq_stage_rows(uint32_t* s, const uint8_t* rows, int bytes, int tid) {
    for (int o = tid * 16; o < bytes; o += 256 * 16) mxfp4_cp_async_ca_16((uint8_t*) s + o, rows + o);
    mxfp4_cp_async_commit();
}

// Up rows [32 bx, + 32) of the groups by, by + ny, ... on 256 threads: a warp's four rows for NC entries, then warp c squares and packs
// entry c's 32 values, one q8_1 block.
template<int T>
__device__ __forceinline__ void iq_up_relu2_stage(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                  const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                  const block_q8_1* __restrict__ xq, const NativeExpertLayout& L,
                                                  block_q8_1* __restrict__ hq, int bx, int by, int ny, int tid) {
    using F = gu2::Fmt2<T>;
    constexpr int kRow = 3 * kIqSuper<T>, kTile = 32 * kRow;
    static_assert(kTile % 16 == 0);
    const int ng = *n_groups;
    if (by >= ng) return;
    __shared__ alignas(16) uint32_t stage[kTile / 4 + 4];   // an unaligned read of the last word loads the next too
    __shared__ alignas(16) uint32_t grid[F::kGridWords];
    __shared__ float tile[kIqEnt * 32];
    const int warp = tid >> 5, lane = tid & 31, j = lane & 7;
    const uint32_t row = (uint32_t) (warp * 4 + (lane >> 3)) * kRow;
    iq_stage_grid<T>(grid, tid);
    for (int g = by; g < ng; g += ny) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (g != by) __syncthreads();
        iq_stage_rows(stage, (const uint8_t*) grp_ptr[g] + L.up_off + (size_t) bx * kTile, kTile, tid);
        mxfp4_cp_async_wait<0>();
        __syncthreads();
        for (int e = e0; e < e1; e += kIqEnt) {
            const int n = min(kIqEnt, e1 - e);
            const auto rows = [&]<int NC>() {
                const block_q8_1* x[NC];
                float s[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) x[c] = xq + (size_t) ent_tok[e + min(c, n - 1)] * 24 + j;
                // the warp_sum of 24 calls and eight zeros: calls j, j + 16, then j + 8, then the lanes
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int b = p == 0 ? 0 : 3 - p;
                    const typename F::W w = iq_part<T>(stage, row + b * kIqSuper<T>, j, grid);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        float d, f;
                        F::apply(w, x[c] + 8 * b, d, f);
                        s[c] = p == 0 ? __fmul_rn(d, f) : __fadd_rn(s[c], __fmul_rn(d, f));
                    }
                }
                warp_halve<NC / 2, 4>(s, lane);
                constexpr int kLanes = 8 / NC;
                if (j % kLanes == 0) tile[j / kLanes * 32 + warp * 4 + (lane >> 3)] = s[0];
            };
            if (e != e0) __syncthreads();
            if (n == 1) rows.template operator()<1>();
            else if (n == 2) rows.template operator()<2>();
            else rows.template operator()<kIqEnt>();
            __syncthreads();
            if (warp < n) {
                const float u = tile[warp * 32 + lane];
                const float r = u <= 0.0f ? 0.0f : fmaxf(L.relu2_cap * tanhf(u / L.relu2_cap), 0.0f);
                const float v = __fmul_rn(r, r);   // and q8_1_store's arithmetic
                float amax = v, sum = v;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float q = q8_1_finite(amax / 127.0f);
                const IqActs y(hq, e + warp, L.n_ff);
                y.codes[32 * bx + lane] = q8_1_quant(v, q, amax);
                if (lane == 0) y.ds[bx] = q8_1_ds(q, sum);
            }
        }
    }
}

// Down rows [8 bx, + 8) of the groups by, by + ny, ... on 256 threads, a row a warp in four passes.
template<int T>
__device__ __forceinline__ void iq_down_stage(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                              const block_q8_1* __restrict__ hq, const NativeExpertLayout& L,
                                              float* __restrict__ out, int bx, int by, int ny, int tid) {
    using F = gu2::Fmt2<T>;
    constexpr int kRow = 16 * kIqSuper<T>, kTile = 8 * kRow;
    static_assert(kTile % 16 == 0);
    const int ng = *n_groups;
    if (by >= ng) return;
    __shared__ alignas(16) uint32_t stage[kTile / 4 + 4];   // an unaligned read of the last word loads the next too
    __shared__ alignas(16) uint32_t grid[F::kGridWords];
    const int warp = tid >> 5, lane = tid & 31;
    const int r = bx * 8 + warp;
    const uint32_t row = (uint32_t) warp * kRow + (uint32_t) (lane >> 3) * kIqSuper<T>;
    iq_stage_grid<T>(grid, tid);
    for (int g = by; g < ng; g += ny) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (g != by) __syncthreads();
        iq_stage_rows(stage, (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) bx * kTile, kTile, tid);
        mxfp4_cp_async_wait<0>();
        __syncthreads();
        for (int e = e0; e < e1; e += kIqEnt) {
            const int n = min(kIqEnt, e1 - e);
            const auto rows = [&]<int NC>() {
                const int8_t* x[NC];   // this lane's codes; its scale is to_ds further
                float s[NC] = {};
#pragma unroll
                for (int c = 0; c < NC; ++c) x[c] = IqActs((void*) hq, e + min(c, n - 1), L.n_ff).codes + 32 * lane;
                const int to_ds = (int) L.n_ff - 32 * lane + (int) sizeof(ggml_half2) * lane;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const typename F::W w = iq_part<T>(stage, row + p * 4 * kIqSuper<T>, lane & 7, grid);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int4 *codes = (const int4*) x[c] + 64 * p, a = __ldg(codes), b = __ldg(codes + 1);
                        const int v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                        const uint32_t h = __ldg((const unsigned int*) (x[c] + to_ds) + 32 * p);
                        s[c] = __fmaf_rn(w.dw * __half2float(*(const __half*) &h), (float) iq_dot<T>(w, v), s[c]);
                    }
                }
                warp_halve<NC / 2, 16>(s, lane);
                constexpr int kLanes = 32 / NC;
                const int c = lane / kLanes;
                if (lane % kLanes == 0 && c < n) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[0];
            };
            if (n == 1) rows.template operator()<1>();
            else if (n == 2) rows.template operator()<2>();
            else rows.template operator()<kIqEnt>();
        }
    }
}

template<int T>
__global__ void __launch_bounds__(256, 4)
native_gu_relu2_iq_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                          const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                          const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    iq_up_relu2_stage<T>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, blockIdx.x, blockIdx.y, gridDim.y, threadIdx.x);
#endif
}

template<int T>
__global__ void __launch_bounds__(256, 4)
native_down_iq_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                      const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    iq_down_stage<T>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, blockIdx.x, blockIdx.y, gridDim.y, threadIdx.x);
#endif
}

}  // namespace
}  // namespace basalt::kernels
