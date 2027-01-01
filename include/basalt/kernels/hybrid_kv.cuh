#pragma once
#include "basalt/core/hybrid_kv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels::hybrid {
constexpr int G = core::HybridKvConfig::group;

// Consecutive channels per lane. Prep owns four, journal readers own eight.
// The two half warps can read unrelated rows (including a masked final row).
template<int N>
__device__ __forceinline__ void rotate128(float (&x)[N]) {
    static_assert(N == 4 || N == 8);
    constexpr int width = 128 / N;
    const int lane = threadIdx.x % width;
    const unsigned mask = N == 4 ? 0xffffffffu : 0xffffu << (threadIdx.x & 16);
#pragma unroll
    for (int step = 1; step < N; step *= 2) {
#pragma unroll
        for (int j = 0; j < N; ++j) if (!(j & step)) {
            const float u = x[j], v = x[j + step];
            x[j] = u + v;
            x[j + step] = u - v;
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
#pragma unroll
        for (int step = 1; step < width; step *= 2) {
            const float v = __shfl_xor_sync(mask, x[i], step, width);
            x[i] = lane & step ? v - x[i] : x[i] + v;
        }
        x[i] *= 0.08838834764831845f;
    }
}

__device__ __forceinline__ uint4 rotate_octet(uint4 data) {
    auto* y = reinterpret_cast<__half*>(&data);
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = __half2float(y[i]);
    rotate128(x);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = __float2half_rn(x[i]);
    return data;
}

__device__ __forceinline__ float* projected(const core::HybridKvView& view, int64_t cell, int heads, int h) {
    return view.projection + G * G + ((cell % view.tile) * heads + h) * G;
}

// Tiles of 16 x 16, each half-row an independent octet. K and V payloads
// precede [Kscale,Kzero,Ktok,Vscale,Vzero,Vch] and (for compact) ||r||.
template<int D, bool Compact>
struct Record {
    static constexpr int vbytes = Compact ? 3 : 4;
    static constexpr int payload = G * D * (4 + vbytes) / 8;
    static constexpr int bytes = payload + 6 * (G + D) + (Compact ? 2 * G : 0);
    static constexpr int kt = 2 * D, vs = kt + G, vz = vs + G, vc = vz + G, norm = vc + D;
    __device__ static int octet(int r, int d) {
        return ((r / 16) * (D / 16) + d / 16) * 32 + (r & 15) * 2 + (d / 8 & 1);
    }
    __device__ static __half* scales(uint8_t* p) { return reinterpret_cast<__half*>(p + payload); }
    __device__ static uint8_t* address(const core::HybridKvView& view, int h, int page) {
        if (view.archive && page >= view.resident) {
            const int slot = view.slots ? view.slots[page] : 0;
            if (slot) return view.cache + (int64_t(slot - 1) * view.layer_heads + h) * bytes;
            return view.archive + (int64_t(page - view.resident) * view.archive_heads + h) * bytes;
        }
        return view.body + (int64_t(page) * view.page_heads + h) * bytes;
    }
    __device__ static float dequant(const __half* sc, bool value, int t, int d, int code) {
        const float a = __half2float(sc[value ? vs + t : d]);
        const float b = __half2float(sc[value ? vz + t : D + d]);
        return fmaf(float(code), a, b) * __half2float(sc[value ? vc + d : kt + t]);
    }
    __device__ static uint4 load(const core::HybridKvView& view, int h, int cell, int d, bool value, bool residual = false) {
        auto* p = address(view, h, cell / G - 1);
        const auto* sc = scales(p);
        const int r = cell % G, i = octet(r, d);
        const uint8_t* src = p + (value ? G * D / 2 + i * vbytes : i * 4);
        const unsigned codes = Compact && value ? unsigned(src[0]) | unsigned(src[1]) << 8 | unsigned(src[2]) << 16
                                               : *reinterpret_cast<const unsigned*>(src);
        uint4 result;
        auto* y = reinterpret_cast<__half*>(&result);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = (codes >> (j * (Compact && value ? 3 : 4))) & (Compact ? 7 : 15);
            const float x = Compact && residual ? __half2float(sc[norm + r]) * ((codes >> (4 * j + 3)) & 1 ? 1.f : -1.f)
                                                : dequant(sc, value, r, d + j, q);
            y[j] = __float2half_rn(x);
        }
        return result;
    }
};

template<int D, bool Compact = false>
__device__ __forceinline__ uint4 load8(const core::HybridKvView& v, const void* warm, int64_t stride,
                                       int h, int cell, int d, int boundary, bool value) {
    if (cell >= G && cell < boundary) return Record<D, Compact>::load(v, h, cell, d, value);
    const auto* src = static_cast<const uint8_t*>(warm) + v.shape(D).slot(cell) * stride + (h * D + d) * 2;
    return *reinterpret_cast<const uint4*>(src);
}

// A tree's physical cell may cross the first seal before its logical key.
// Rotate only native warm rows read by a query which also sees sealed pages.
template<bool Compact>
__device__ __forceinline__ uint4 read128(const core::HybridKvView& v, const void* warm, int64_t stride, int h,
                                         int key, int cell, int d, int boundary, bool value) {
    const uint4 data = load8<128, Compact>(v, warm, stride, h, cell, d, boundary, value);
    if (boundary > G && (key < G || (key >= boundary && key < v.shape(128).native_rows()))) return rotate_octet(data);
    return data;
}
}  // namespace basalt::kernels::hybrid
