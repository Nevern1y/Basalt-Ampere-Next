// Exact ATX: keep one warp per K block modulo eight, and the original m16n8k16
// reduction order. Quantized and exact projections share the H256 transform.
#pragma once

namespace fp16 {

// Half values [1024, 1280] have unit spacing. Subtracting the offset and bias
// in half2 converts a pair of integer levels without scalar int-to-float converts.
template <int Bias>
__device__ __forceinline__ unsigned pair(unsigned a, unsigned b) {
    const unsigned u = 0x64006400u | a | (b << 16);
    const half2 h = __hsub2(__halves2half2(__ushort_as_half(u), __ushort_as_half(u >> 16)),
                            __float2half2_rn(1024.f + Bias));
    return __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
}

__device__ __forceinline__ unsigned nibbles(unsigned x) {
    return (x >> 28) + ((x >> 24) & 15) + ((x >> 20) & 15) + ((x >> 16) & 15);
}

template <int Type>
__device__ __forceinline__ unsigned levels(const unsigned* codes, int row, int col) {
    if constexpr (Type <= ait4) {
        // The 16-bit state wraps inside one 16x8 tile, MSB first.
        constexpr int bits = Type - ait2 + 2, words = 4 * bits;
        constexpr unsigned mul = Type == ait2 ? 0xc3ccd12du : Type == ait3 ? 0x87d8d12du : 0xaa73876bu;
        const unsigned* tile = codes + (col / 8) * words;
        const int p = ((row * 8 + col % 8 + 1) * bits + 128 * bits - 16) % (128 * bits);
        const int w = p / 32;
        const unsigned v = __funnelshift_l(tile[w + 1 == words ? 0 : w + 1], tile[w], p & 31);
        // The rounded sum of four bytes fits in byte 1 (at most 255). Byte 2 remains
        // 0x64, so a single PRMT builds two half values biased by 1024 + 128.
        const unsigned a = __dp4a((v >> 16) * mul, 0x40404040u, 0x640080u);
        const unsigned b = __dp4a(((v >> (16 - bits)) & 65535) * mul, 0x40404040u, 0x640080u);
        const unsigned u = __byte_perm(a, b, 0x6521u);
        const half2 h = __hsub2(__halves2half2(__ushort_as_half(u), __ushort_as_half(u >> 16)), __float2half2_rn(1152.f));
        return __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
    } else if constexpr (Type == ai65) {
        // Two 416-bit streams per row. The last pair never loads a fourteenth word.
        const unsigned* h = codes + col / 64 * 13 * 16 + row;
        const int bit = (col % 64 / 2) * 13, i = bit / 32;
        const unsigned code = __funnelshift_r(h[i * 16], h[(i == 12 ? 0 : i + 1) * 16], bit & 31);
        const unsigned ab = __ldg(&kAi65Lut.v[code & 2047]);
        const int a = ab & 255, b = ab >> 8;
        return pair<128>(128 + (code & 2048 ? -a : a), 128 + (code & 4096 ? -b : b));
    } else {
        // AIF V3 has an independent, permuted LSB-first stream per 128 columns.
        constexpr int bits = Type == aif25 ? 5 : 7, words = 2 * bits;
        const unsigned* stream = codes + (col / 128 * 16 + row) * words;
        const int p = ((col & 12) << 2) | ((col & 96) >> 3) | ((col & 16) >> 3) | ((col & 2) >> 1);
        const int i = p * bits / 32;
        const unsigned state = __funnelshift_r(stream[i], stream[i + 1 == words ? 0 : i + 1], p * bits & 31) & 65535;
        if constexpr (Type == aif35) return pair<30>(nibbles(state * 0xaa73876bu), nibbles(state * 0xc3ccd12du));
        const unsigned u = state * 0x87d8d12du;
        // AIF25 needs half steps. Half precision in [512, 1024) has that exact spacing.
        const unsigned lo = (u >> 28) + ((u >> 24) & 15) + ((u >> 8) & 15);
        const unsigned hi = ((u >> 20) & 15) + ((u >> 16) & 15) + ((u >> 12) & 15);
        const half2 h = __hsub2(__halves2half2(__ushort_as_half(0x6000 | (lo << 1)), __ushort_as_half(0x6000 | (hi << 1))),
                                __float2half2_rn(534.5f));
        return __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
    }
}

// Both halves of the MMA A fragment have the same bit position eight rows apart.
// Decode four levels together, preserving AIF25's half steps and AIF35's unit steps.
template <int Type>
__device__ __forceinline__ void aif_rows(const unsigned* codes, int row, int col, unsigned& lo, unsigned& hi) {
    constexpr int bits = Type == aif25 ? 5 : 7, words = 2 * bits;
    const unsigned* stream = codes + (col / 128 * 16 + row) * words;
    const int p = ((col & 12) << 2) | ((col & 112) >> 3) | ((col & 2) >> 1);
    const int i = p * bits / 32, next = i + 1 == words ? 0 : i + 1;
    const auto state = [&](int off) {
        return __funnelshift_r(stream[off + i], stream[off + next], p * bits & 31) & 65535;
    };
    const unsigned a = state(0), b = state(8 * words);
    const unsigned packed = Type == aif25 ? aif25_swar4_u(a, b) * 2 : aif35_swar4_u(a, b);
    constexpr unsigned tag = Type == aif25 ? 0x60606060u : 0x64646464u;
    const auto centered = [](unsigned v) {
        const half2 h = __hsub2(__halves2half2(__ushort_as_half(v), __ushort_as_half(v >> 16)),
                                __float2half2_rn(Type == aif25 ? 534.5f : 1054.f));
        return __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
    };
    lo = centered(__byte_perm(packed, tag, 0x5140u));
    hi = centered(__byte_perm(packed, tag, 0x7362u));
}

constexpr int warps = 8;
template <int Type, int Groups>
__global__ void __launch_bounds__(32 * warps) multiply(const uint8_t* weight, const unsigned* x, int k, int tokens,
                                                       float* dst, int ld, bool rotary) {
    constexpr int span = Type <= ait4 ? 512 : Type == ai65 ? 128 : 256;
    constexpr int bytes = Type <= ait4 ? 32 + (Type - ait2 + 2) * 1024 : Type == ai65 ? 1696 : Type == aif25 ? 1312 : 1824;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = lane / 4, c = 2 * (lane % 4);
    const int first = blockIdx.y * Groups * 8;
    const int blocks = k / span;
    const uint8_t* slab = weight + size_t(blockIdx.x) * blocks * bytes;
    float sums[Groups][4] = {};
    // A trellis word feeds several adjacent lanes. Stage each block once per warp
    // and reuse that storage for reduction. Wide tiles already occupy 32 KiB.
    constexpr bool staged = Groups <= 4 && Type <= ait4;
    constexpr int words = (bytes - 32) / 4;
    __shared__ __align__(16) union {
        unsigned tile[staged ? warps * words : 1];
        float partial[warps][Groups][4][32];
    } sm;
    for (int b = warp; b < blocks; b += warps) {
        const uint8_t* block = slab + b * bytes;
        const bool reverse = Type == ai65 && !(b & 1);
        const half* scale = reinterpret_cast<const half*>(block + (reverse ? bytes - 32 : 0));
        const unsigned* codes = reinterpret_cast<const unsigned*>(block + (reverse ? 0 : 32));
        const float lo = __half2float(scale[r]), hi = __half2float(scale[r + 8]);
        if constexpr (staged) {
            unsigned* dst = sm.tile + warp * words;
            const auto policy = l2_evict_first_policy();
#pragma unroll
            for (int i = lane * 4; i < words; i += 128) cp_async16_cg_ef256(dst + i, codes + i, policy);
            cp_async_commit();
            cp_async_wait<0>();
            __syncwarp();
            codes = dst;
        }
        float part[Groups][4] = {};
        // More independent bit extracts hide decode latency until wider groups exhaust the register file.
#pragma unroll (staged ? (Groups <= 2 ? 4 : 1) : (Groups == 4 && Type <= ai65) || (Type >= ai65 && Groups == 1) ? 8 : 2)
        for (int start = 0; start < span; start += 16) {
            const int col = start + c;
            unsigned a0, a1, a2, a3;
            if constexpr (Type >= aif25 && Groups <= 4) {
                aif_rows<Type>(codes, r, col, a0, a1);
                aif_rows<Type>(codes, r, col + 8, a2, a3);
            } else {
                a0 = levels<Type>(codes, r, col);
                a1 = levels<Type>(codes, r + 8, col);
                a2 = levels<Type>(codes, r, col + 8);
                a3 = levels<Type>(codes, r + 8, col + 8);
            }
#pragma unroll
            for (int j = 0; j < Groups; ++j) {
                const int t = first + 8 * j + r;
                const int i = (((b * span + start) / 16) * tokens + t) * 4 + lane % 4;
                const uint2 pair = t < tokens ? reinterpret_cast<const uint2*>(x)[i] : make_uint2(0u, 0u);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(part[j][0]), "+f"(part[j][1]), "+f"(part[j][2]), "+f"(part[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pair.x), "r"(pair.y));
            }
        }
#pragma unroll
        for (int j = 0; j < Groups; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) sums[j][q] += part[j][q] * (q < 2 ? lo : hi);
        }
        if constexpr (staged) __syncwarp();
    }
    if constexpr (staged) __syncthreads();   // the reduction may overwrite another warp's tile
    auto& partial = sm.partial;
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) partial[warp][j][q][lane] = sums[j][q];
    }
    __syncthreads();
    if (warp >= Groups) return;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int t = first + warp * 8 + c + q % 2;
        const int y = rotary_row(blockIdx.x * 16 + r + 8 * (q / 2), rotary);
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < warps; ++w) sum += partial[w][warp][q][lane];
        if (t < tokens) dst[t * ld + y] = sum;
    }
}

template <int Type>
void dispatch(const void* weights, const void* rotated, int k, int n, int t, float* y, int ld, bool rotary, cudaStream_t s) {
    const auto run = [&](auto kernel, int width) {
        const dim3 grid(n / 16, (t + width - 1) / width);
        kernel<<<grid, warps * 32, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const unsigned*>(rotated),
                                           k, t, y, ld, rotary);
    };
    if (t <= 8) run(multiply<Type, 1>, 8);
    else if (t <= 16) run(multiply<Type, 2>, 16);
    else if (t <= 32 || Type == ai65) run(multiply<Type, 4>, 32);
    else run(multiply<Type, 8>, 64);
}
}  // namespace fp16
