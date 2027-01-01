#include "basalt/kernels/hybrid_kv.cuh"

namespace basalt::core {
namespace {
using kernels::hybrid::G;
using kernels::hybrid::Record;

// One CTA per (page, attention layer, KV head, plane). The decoded FP16
// journal remains read-only across the two axes and every balance iteration.
template<int D, bool Compact, bool Refined = false>
__global__ void seal(HybridKvConfig c, const uint8_t* warm, uint8_t* body, int first) {
    using R = Record<D, Compact, Refined>;
    const int page = first + blockIdx.x, h = blockIdx.y, plane = blockIdx.z;
    const int index = (h / c.heads * 2 + plane) * c.heads + h % c.heads;
    const int i = threadIdx.x;
    uint8_t* p = body + (int64_t(page) * gridDim.y + h) * R::bytes;
    auto* sc = R::scales(p);
    __shared__ float row[G], col[D];
    __shared__ const __half* journal[G];
    if (i < G) {
        const int slot = c.slot((int64_t(page) + 1) * G + i);
        const int64_t plane_index = int64_t(slot - (Refined ? G : 0)) * 2 * gridDim.y + index;
        journal[i] = reinterpret_cast<const __half*>(warm + plane_index * (Refined ? kernels::kv8_key_bytes(D) : D * 2));
    }
    if (i < D) col[i] = 1.f;
    __syncthreads();
    const auto recent = [&](int t, int d) {
        if constexpr (Refined) return kernels::hybrid::recent_value(reinterpret_cast<const kernels::block_q8_0_kv*>(journal[t]), d);
        else return journal[t][d];
    };
    // Keep the 128-wide page in shared memory across all 16 reductions.
    // One extra bank per row makes either traversal consecutive in banks.
    __shared__ __align__(4) __half page16[D == G ? G * (G + 2) : 1];
    if constexpr (D == G) {
        const bool native = (page + 1) * G < c.native_rows();
        for (int k = i; k < G * D / 8; k += blockDim.x) {
            const int t = k / (D / 8), d = k % (D / 8) * 8;
            uint4 data;
            if constexpr (Refined) {
#pragma unroll
                for (int j = 0; j < 8; ++j) reinterpret_cast<__half*>(&data)[j] = recent(t, d + j);
            } else {
                data = *reinterpret_cast<const uint4*>(journal[t] + d);
                if (native) data = kernels::hybrid::rotate_octet(data);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                reinterpret_cast<__half2*>(page16 + t * (D + 2) + d)[j] = reinterpret_cast<const __half2*>(&data)[j];
        }
        __syncthreads();
    }
    const auto element = [&](int t, int d) {
        if constexpr (D == G) return __half2float(page16[t * (D + 2) + d]);
        else return __half2float(recent(t, d));
    };
    // RMS(x/other_scale) is the absolute update. FP16 inputs and bounded
    // scales keep even the largest sum inside FP32. Zero axes are neutral.
    const auto rms = [](float mean) {
        return mean > 0.f ? fminf(65504.f, fmaxf(0x1p-14f, sqrtf(mean))) : 1.f;
    };
    for (int it = 0; it < 8; ++it) {
        if (i < G) {
            float sum = 0;
#pragma unroll 4
            for (int d = 0; d < D; ++d) {
                const float x = element(i, d) / col[d];
                sum = fmaf(x, x, sum);
            }
            row[i] = rms(sum / D);
        }
        __syncthreads();
        if (i < D) {
            float sum = 0;
#pragma unroll 4
            for (int t = 0; t < G; ++t) {
                const float x = element(t, i) / row[t];
                sum = fmaf(x, x, sum);
            }
            col[i] = rms(sum / G);
        }
        __syncthreads();
    }
    const bool v = plane != 0;
    if (i < (v ? D : G)) sc[(v ? R::vc : R::kt) + i] = __float2half_rn(v ? col[i] : row[i]);
    __syncthreads();
    const int extra = Refined ? (v ? 2 : 3) : 0;
    const int levels = Compact ? 7 : (16 << extra) - 1;
    const auto normalized = [&](int t, int d) {
        return element(t, d) / __half2float(sc[v ? R::vc + d : R::kt + t]);
    };
    if (i < (v ? G : D)) {
        float lo = INFINITY, hi = -INFINITY;
        for (int j = 0; j < (v ? D : G); ++j) {
            const float x = normalized(v ? i : j, v ? j : i);
            lo = fminf(lo, x); hi = fmaxf(hi, x);
        }
        // The opposite RMS bounds each normalized entry by sqrt(axis length).
        // Scaling zeros separately avoids an undefined reciprocal for flat axes.
        sc[(v ? R::vs : 0) + i] = __float2half_rn((hi - lo) / levels);
        sc[(v ? R::vz : D) + i] = __float2half_rn(lo);
    }
    __syncthreads();
    for (int k = i; k < G * D / 8; k += blockDim.x) {
        const int t = k / (D / 8), d = k % (D / 8) * 8;
        unsigned w = 0, low = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = __half2float(sc[v ? R::vs + t : d + j]);
            const float b = __half2float(sc[v ? R::vz + t : D + d + j]);
            const int q = a > 0 ? min(levels, max(0, __float2int_rn((normalized(t, d + j) - b) / a))) : 0;
            w |= unsigned(q >> extra) << (j * (v && Compact ? 3 : 4));
            if constexpr (Refined) low |= unsigned(q & ((1 << extra) - 1)) << (j * extra);
        }
        const int at = R::octet(t, d);
        if constexpr (Refined) {
            auto* dst = R::low(p, v, at);
            if (v) *reinterpret_cast<uint16_t*>(dst) = uint16_t(low);
            else { dst[0] = uint8_t(low); dst[1] = uint8_t(low >> 8); dst[2] = uint8_t(low >> 16); }
        }
        auto* dst = p + (v ? G * D / 2 + at * R::vbytes : at * 4);
        if (v && Compact) {
            dst[0] = uint8_t(w); dst[1] = uint8_t(w >> 8); dst[2] = uint8_t(w >> 16);
        } else *reinterpret_cast<unsigned*>(dst) = w;
    }
}

// Box-Muller over a counter-indexed sequence. The same standard normal matrix
// is used by the residual encoder and every projected query of this session.
__global__ void gaussian(float* matrix) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto uniform = [](unsigned x) {
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return float((x >> 9) + 1u) * (1.f / 8388609.f);
    };
    matrix[i] = sqrtf(-2.f * logf(uniform(2 * i + 1))) * cosf(6.283185307179586f * uniform(2 * i + 2));
}

__global__ void sketch(HybridKvConfig c, const uint8_t* warm, uint8_t* body, int first, const float* matrix) {
    using R = Record<G, true>;
    const int page = first + blockIdx.x, h = blockIdx.y, t = blockIdx.z;
    const int d = threadIdx.x;
    auto* p = body + (int64_t(page) * gridDim.y + h) * R::bytes;
    auto* sc = R::scales(p);
    const int slot = c.slot((int64_t(page) + 1) * G + t);
    const auto* src = reinterpret_cast<const __half*>(warm) + (int64_t(slot) * 2 * gridDim.y + h / c.heads * 2 * c.heads + h % c.heads) * G;
    __shared__ float residual[G], sum[G];
    auto* word = reinterpret_cast<unsigned*>(p) + R::octet(t, d);
    const int code = (*word >> (4 * (d % 8))) & 7;
    float input;
    if ((page + 1) * G < c.native_rows()) {
        if (d < G / 8) {
            const uint4 data = kernels::hybrid::rotate_octet(reinterpret_cast<const uint4*>(src)[d]);
#pragma unroll
            for (int j = 0; j < 8; ++j) residual[d * 8 + j] = __half2float(reinterpret_cast<const __half*>(&data)[j]);
        }
        __syncthreads();
        input = residual[d];
    } else input = __half2float(src[d]);
    const float r = input - __half2float(__float2half_rn(R::dequant(sc, false, t, d, code)));
    residual[d] = r; sum[d] = r * r;
    __syncthreads();
    for (int s = G / 2; s; s /= 2) {
        if (d < s) sum[d] += sum[d + s];
        __syncthreads();
    }
    if (!d) sc[R::norm + t] = __float2half_rn(sqrtf(sum[0]));
    float y = 0;
#pragma unroll 8
    for (int k = 0; k < G; ++k) y = fmaf(matrix[k * G + d], residual[k], y);
    const unsigned signs = __ballot_sync(0xffffffffu, y >= 0) >> (d & 24);
    if (!(d & 7)) {
        unsigned s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s |= ((signs >> i) & 1u) << (4 * i + 3);
        *word |= s;
    }
}
}  // namespace

bool seal_hybrid(HybridKvConfig c, const uint8_t* warm, HybridKvView view, int first, int count, void* stream, std::string& error) {
    auto* body = view.body;
    const dim3 grid(count, c.layers * c.heads, 2);
    const auto st = static_cast<cudaStream_t>(stream);
    if (c.bits == 3) {
        if (!first) gaussian<<<G, G, 0, st>>>(view.projection);
        if (count) {
            seal<G, true><<<grid, 256, 0, st>>>(c, warm, body, first);
            sketch<<<dim3(grid.x, grid.y, G), G, 0, st>>>(c, warm, body, first, view.projection);
        }
    } else if (c.refined()) {
        if (c.dim == G) seal<G, false, true><<<grid, 256, 0, st>>>(c, view.recent, body, first);
        else seal<256, false, true><<<grid, 256, 0, st>>>(c, view.recent, body, first);
    } else if (c.dim == G) {
        const int local = std::clamp(view.resident - first, 0, count);
        if (local) seal<G, false><<<dim3(local, grid.y, 2), 256, 0, st>>>(c, warm, body, first);
        if (local < count) seal<G, false><<<dim3(count - local, grid.y, 2), 256, 0, st>>>(c, warm, view.archive, first + local);
    } else seal<256, false><<<grid, 256, 0, st>>>(c, warm, body, first);
    const auto e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    error = cudaGetErrorString(e);
    return false;
}
}  // namespace basalt::core
