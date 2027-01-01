// Exact ATX: keep the eight K partitions and the original m16n8k16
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
    } else {
        static_assert(Type == ai65);
        // Two 416-bit streams per row. The last pair never loads a fourteenth word.
        const unsigned* h = codes + col / 64 * 13 * 16 + row;
        const int bit = (col % 64 / 2) * 13, i = bit / 32;
        const unsigned code = __funnelshift_r(h[i * 16], h[(i == 12 ? 0 : i + 1) * 16], bit & 31);
        const unsigned ab = __ldg(&kAi65Lut.v[code & 2047]);
        const int a = ab & 255, b = ab >> 8;
        return pair<128>(128 + (code & 2048 ? -a : a), 128 + (code & 4096 ? -b : b));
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

template <int Type>
struct Slab {
    static constexpr int span = Type <= ait4 ? 512 : Type == ai65 ? 128 : 256;
    static constexpr int bytes = Type <= ait4 ? 32 + (Type - ait2 + 2) * 1024 : Type == ai65 ? 1696 : Type == aif25 ? 1312 : 1824;
    static constexpr int words = (bytes - 32) / 4;
};

struct Fragment {
    unsigned a0, a1, a2, a3;

    __device__ __forceinline__ void accumulate(float (&sum)[4], uint2 x) const {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x.x), "r"(x.y));
    }
};

template <int Type>
__device__ __forceinline__ Fragment fragment(const unsigned* codes, int r, int col) {
    Fragment a;
    if constexpr (Type >= aif25) {
        aif_rows<Type>(codes, r, col, a.a0, a.a1);
        aif_rows<Type>(codes, r, col + 8, a.a2, a.a3);
    } else {
        a.a0 = levels<Type>(codes, r, col);
        a.a1 = levels<Type>(codes, r + 8, col);
        a.a2 = levels<Type>(codes, r, col + 8);
        a.a3 = levels<Type>(codes, r + 8, col + 8);
    }
    return a;
}

// Four independent output slabs share the same 64 rotated input rows. A warp
// visits the eight former split-K partials in order, including the short last
// one. Never fold a scale into the operands or add a partial to the next MMA.
template <int Type>
__global__ void wide(const uint8_t* __restrict__ weight, const uint4* __restrict__ x, int k, int tokens,
                     float* dst, int ld, bool rotary) {
    constexpr int span = Slab<Type>::span, bytes = Slab<Type>::bytes, words = Slab<Type>::words;
    constexpr int steps = 4, groups = 8, width = groups * 8, slabs = 4;
    static_assert((span / 16) % (2 * steps) == 0 && Type != ai65);  // each block finishes on page 1
    __shared__ uint4 tile[2][steps * width * 2];
    __shared__ __align__(16) unsigned packed[slabs][words];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int r = lane / 4, c = 2 * (lane % 4);
    const int slab_id = blockIdx.x * slabs + warp, first = blockIdx.y * width;
    const int blocks = k / span;
    const uint8_t* slab = weight + size_t(slab_id) * blocks * bytes;
    const auto stage = [&](int b, int i, int page) {
#pragma unroll
        for (int q = tid; q < steps * width * 2; q += slabs * 32) {
            const int row = first + q / 2 % width;
            const int idx = ((b * (span / 16) + i + q / (width * 2)) * tokens + row) * 2 + (q & 1);
            cp_async16_cg_pred(tile[page] + q, row < tokens ? x + idx : x, row < tokens);
        }
        cp_async_commit();
    };
    const auto policy = l2_evict_first_policy();
    float total[groups][4] = {};
    for (int p = 0; p < warps; ++p) {
        float sum[groups][4] = {};
        for (int b = p; b < blocks; b += warps) {
            const uint8_t* block = slab + b * bytes;
            const half* scale = reinterpret_cast<const half*>(block);
            const unsigned* codes = reinterpret_cast<const unsigned*>(block + 32);
#pragma unroll
            for (int q = lane * 4; q < words; q += 128) cp_async16_cg_ef(packed[warp] + q, codes + q, policy);
            stage(b, 0, 0);
            const float lo = __half2float(scale[r]), hi = __half2float(scale[r + 8]);
            float part[groups][4] = {};
#pragma unroll 1
            for (int i = 0; i < span / 16; i += steps) {
                const int page = (i / steps) & 1;
                cp_async_wait<0>();
                // The other page is writable only AFTER every warp has finished reading it.
                __syncthreads();
                if (i + steps < span / 16) stage(b, i + steps, page ^ 1);
#pragma unroll
                for (int h = 0; h < steps; ++h) {
                    const auto a = fragment<Type>(packed[warp], r, (i + h) * 16 + c);
#pragma unroll
                    for (int j = 0; j < groups; ++j)
                        a.accumulate(part[j], reinterpret_cast<const uint2*>(tile[page])[(h * groups + j) * 32 + lane]);
                }
            }
#pragma unroll
            for (int j = 0; j < groups; ++j) {
#pragma unroll
                for (int q = 0; q < 4; ++q) sum[j][q] += part[j][q] * (q < 2 ? lo : hi);
            }
            __syncwarp();  // only this warp reuses its packed weight block
        }
#pragma unroll
        for (int j = 0; j < groups; ++j) {
#pragma unroll
            for (int q = 0; q < 4; ++q) total[j][q] += sum[j][q];
        }
    }
#pragma unroll
    for (int j = 0; j < groups; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int t = first + j * 8 + c + q % 2;
            const int y = rotary_row(slab_id * 16 + r + 8 * (q / 2), rotary);
            if (t < tokens) dst[t * ld + y] = total[j][q];
        }
    }
}

template <int Type, int Groups>
__global__ void __launch_bounds__(32 * warps) multiply(const uint8_t* weight, const unsigned* x, int k, int tokens,
                                                       float* dst, int ld, bool rotary) {
    constexpr int span = Slab<Type>::span, bytes = Slab<Type>::bytes, words = Slab<Type>::words;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = lane / 4, c = 2 * (lane % 4);
    const int first = blockIdx.y * Groups * 8;
    const int blocks = k / span;
    const uint8_t* slab = weight + size_t(blockIdx.x) * blocks * bytes;
    float sums[Groups][4] = {};
    // A trellis word feeds several adjacent lanes. Stage each block once per warp
    // and reuse that storage for reduction.
    constexpr bool staged = Type <= ait4;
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
            const auto a = fragment<Type>(codes, r, start + c);
#pragma unroll
            for (int j = 0; j < Groups; ++j) {
                const int t = first + 8 * j + r;
                const int i = (((b * span + start) / 16) * tokens + t) * 4 + lane % 4;
                a.accumulate(part[j], t < tokens ? reinterpret_cast<const uint2*>(x)[i] : make_uint2(0u, 0u));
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
    if constexpr (Type != ai65) {
        if (t > 32 && n > 512 && n % 64 == 0 && (reinterpret_cast<uintptr_t>(rotated) & 15) == 0) {
            wide<Type><<<dim3(n / 64, (t + 63) / 64), 128, 0, s>>>(static_cast<const uint8_t*>(weights),
                static_cast<const uint4*>(rotated), k, t, y, ld, rotary);
            return;
        }
    }
    if (t <= 8) run(multiply<Type, 1>, 8);
    else if (t <= 16) run(multiply<Type, 2>, 16);
    else run(multiply<Type, 4>, 32);
}
}  // namespace fp16
