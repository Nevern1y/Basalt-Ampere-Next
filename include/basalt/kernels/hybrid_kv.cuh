#pragma once
#include "basalt/core/hybrid_kv.hpp"
#include "basalt/kernels/kv_k8v5.cuh"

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

// Sealing and attention must see precisely the same rounded Q8_0 values.
__device__ __forceinline__ __half recent_value(const block_q8_0_kv* blocks, int d) {
    // A finite FP16 maximum can round its Q8 scale up to 516; 127*516
    // would overflow when converted back to the FP16 attention operand.
    const float x = kv8_q8_value(blocks[d / K8V5_BLOCK], d % K8V5_BLOCK);
    return __float2half_rn(fminf(65504.f, fmaxf(-65504.f, x)));
}

template<int D>
__device__ __forceinline__ block_q8_0_kv* recent_head(const core::HybridKvView& v, int slot, int h, bool value) {
    const int64_t index = int64_t(slot - G) * (2 * v.page_heads) + (value ? v.layer_heads : 0) + h;
    return reinterpret_cast<block_q8_0_kv*>(v.recent) + index * (D / K8V5_BLOCK);
}

// K7/V6 keeps four high bits per value and separate 3- and 2-bit low
// planes. Quantize on the full grid, including both endpoints, only once.
// Tiles of 16 x 16, each half-row an independent octet. K and V payloads
// precede [Kscale,Kzero,Ktok,Vscale,Vzero,Vch] and (for compact) ||r||.
template<int D, bool Compact, bool Refined = false>
struct Record {
    static constexpr int vbytes = Compact ? 3 : 4;
    static constexpr int payload = G * D * (Refined ? 13 : 4 + vbytes) / 8;
    static constexpr int bytes = payload + 6 * (G + D) + (Compact ? 2 * G : 0);
    static constexpr int kt = 2 * D, vs = kt + G, vz = vs + G, vc = vz + G, norm = vc + D;
    __device__ static int octet(int r, int d) {
        return ((r / 16) * (D / 16) + d / 16) * 32 + (r & 15) * 2 + (d / 8 & 1);
    }
    __device__ static __half* scales(uint8_t* p) { return reinterpret_cast<__half*>(p + payload); }
    __device__ static uint8_t* low(uint8_t* p, bool value, int i) {
        return p + G * D + (value ? 3 * G * D / 8 + 2 * i : 3 * i);
    }
    __device__ static uint8_t* address(const core::HybridKvView& view, int h, int page) {
        if (view.slots) {
            const int slot = view.slots[page];
            if (slot > 0) return view.cache + (int64_t(slot - 1) * view.layer_heads + h) * bytes;
            if (!slot) return view.archive + (int64_t(page) * view.archive_heads + h) * bytes;
        } else if (view.archive && page >= view.resident) {
            // Prompt staging is a single layer starting at the first off-card page.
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
        unsigned tail = 0;
        if constexpr (Refined) {
            const auto* b = low(p, value, i);
            tail = value ? *reinterpret_cast<const uint16_t*>(b) : unsigned(b[0]) | unsigned(b[1]) << 8 | unsigned(b[2]) << 16;
        }
        uint4 result;
        auto* y = reinterpret_cast<__half*>(&result);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (codes >> (j * (Compact && value ? 3 : 4))) & (Compact ? 7 : 15);
            if constexpr (Refined) {
                const int n = value ? 2 : 3;
                q = (q << n) | int((tail >> (j * n)) & ((1u << n) - 1));
            }
            const float x = Compact && residual ? __half2float(sc[norm + r]) * ((codes >> (4 * j + 3)) & 1 ? 1.f : -1.f)
                                                : dequant(sc, value, r, d + j, q);
            y[j] = __float2half_rn(Refined ? fminf(65504.f, fmaxf(-65504.f, x)) : x);
        }
        return result;
    }
};

template<int D, bool Compact = false>
__device__ __forceinline__ uint4 load8(const core::HybridKvView& v, const void* warm, int64_t stride,
                                       int h, int cell, int d, int boundary, bool value) {
    if constexpr (!Compact) {
        if (v.bits == 7 && cell >= G) {
            if (cell < boundary) return Record<D, false, true>::load(v, h, cell, d, value);
            const auto* blocks = recent_head<D>(v, v.shape(D).slot(cell), h, value);
            uint4 out;
#pragma unroll
            for (int j = 0; j < 8; ++j) reinterpret_cast<__half*>(&out)[j] = recent_value(blocks, d + j);
            return out;
        }
    }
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
    if (boundary > G && key < v.shape(128).native_rows() && (key < G || key >= boundary)) return rotate_octet(data);
    return data;
}
}  // namespace basalt::kernels::hybrid
