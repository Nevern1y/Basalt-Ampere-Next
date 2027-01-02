// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read of a verify window at the 2048-wide shape (hc_lr 256)
// as NInfer's FP8 gated-residual mix chain (Apache-2.0, see THIRD_PARTY_LICENSES), ported verbatim from ninfer
// src/ops/gated_residual/mix/fp8/rtx5090/{fused_prefill.cuh (combine_stream_encode), small.cuh (down_small,
// finish_small_down, grouped_up_kernel), shapes/fused_h2048.cu} and
// mix/fp8/kernel/output.cuh.  The stream route of a few tokens is Basalt's: NInfer's (small_mix.cuh) computes in BF16 on
// CUDA cores, so a token's bits would depend on its window's size.
//
// The matrices are the pack's hc_fp8 copies (E4M3 codes, one BF16 scale a row, rounded once from the checkpoint's BF16).
// The chain at m tokens:
//   m <= 2:   combine_stream_down (the encoded route's combine, codes, down product and SiLU in one kernel) +
//             grouped_up_kernel quantizing the rank vector itself: the same bits as the route below
//   m > 2:    combine_stream_encode (R', the norms, E4M3 codes per K segment, injection dots) + down_small (TMA) +
//             finish_small_down (silu, E4M3 rank vector) + the up product with the fused gate/mix epilogue:
//             grouped_up_kernel in tiles of 16 columns
// Every width takes the same K segments (16 a stream row) and the same up kernel: a token's bits do not depend on its
// window.
//
// Where Basalt's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "basalt/kernels/e4m3.cuh"
#include "basalt/log.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "hc_fp8_mix_internal.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#if BASALT_CUDA_CC >= 89
#include "hc_fp8_mix_io.cuh"
#include "hc_fp8_mix_encoded.cuh"
#include "hc_fp8_mix_up.cuh"
#include "hc_fp8_mix_stream.cuh"

namespace basalt::kernels {
namespace {

// ---- scratch, registry, dispatch ----------------------------------------------------------------------------------

struct Scratch {
    std::uint8_t* codes;   // [m][4H] down activations, then (aliased) [m][R] up activations
    float* controls;       // segment scales, injection partials, then the up scales
    float* partials;
    Bf* normalized;        // [m][4H]
    float* staged;         // [m][4H] (stream route)
};
constexpr std::size_t kCodesBytes = (std::size_t) kMaxColumns * G::kTotal;
constexpr std::size_t kControlBytes = (std::size_t) kMaxColumns * (16 * 5 + 1) * 4;
constexpr std::size_t kPartialBytes = (std::size_t) G::kRank * 16 * kMaxColumns * sizeof(float);   // 16 K segments
constexpr std::size_t kNormalizedBytes = (std::size_t) kMaxColumns * G::kTotal * 2;
constexpr std::size_t kStagedBytes = (std::size_t) 4 * G::kTotal * 4;
constexpr std::size_t kSlotBytes = kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes + kStagedBytes;
constexpr int kSlots = 2;

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};
std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;   // by device
int g_slot = 0;

// the current device's scratch, allocated with its first copy (the reads may run inside a graph capture)
char* try_scratch_base(bool allocate, int* dev_out = nullptr) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (dev_out != nullptr) *dev_out = dev;
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate && cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess) {
        (void) cudaGetLastError();
        base = nullptr;
    }
    return base;
}

char* scratch_base() {
    int dev = 0;
    char* base = try_scratch_base(false, &dev);
    if (base == nullptr) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return base;
}

Scratch scratch_at(int slot) {
    char* p = scratch_base() + (std::size_t) slot * kSlotBytes;
    Scratch s;
    s.codes = reinterpret_cast<std::uint8_t*>(p);
    s.controls = reinterpret_cast<float*>(p + kCodesBytes);
    s.partials = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes);
    s.normalized = reinterpret_cast<Bf*>(p + kCodesBytes + kControlBytes + kPartialBytes);
    s.staged = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes);
    return s;
}

Scratch scratch() {
    const Scratch s = scratch_at(g_slot);
    g_slot = (g_slot + 1) % kSlots;
    return s;
}

// every window width takes the same K segments (an E4M3 scale per 512 values of a stream row): a token's rounding does
// not depend on the window it is in
template <class F>
decltype(auto) with_segments(int m, F f) {
    if (m <= 80) return f.template operator()<Segment<16, 16>, 16, 4>();
    return f.template operator()<Segment<16, 32>, 64, 2>();
}

template <class F>
decltype(auto) with_mode(Mode m, F&& f) {
    switch (m) {
    case Mode::None: return f.template operator()<Mode::None>();
    case Mode::Block: return f.template operator()<Mode::Block>();
    default: return f.template operator()<Mode::Parts>();
    }
}

struct Read {
    Inputs in;
    Fp8Copy down, up;
    const Bf* inject;    // [4][4H] or null
    float* inject_out;   // [m][4] raw dots
    float* mixed;        // [m][H]
};

// whether the stream route stages R' for the up kernel to copy to R_out
bool stream_stages(const Read& r, Mode mode) { return mode != Mode::None || r.in.R_out != r.in.R; }

void launch_stream_down(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    float* values = s.partials;   // [m][R] the SiLU outputs
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<int Columns, bool Inject>() {
            constexpr auto kernel = combine_stream_down<Columns, M, Inject>;
            const int bytes = prepare_shared<stream_down_shared_bytes<Columns>(), kernel, true>();
            // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
            launch_pdl(kernel, dim3(G::kRank / kDownRowsPerCta), dim3(1024), (std::size_t) bytes, stream, r.in,
                       (const std::uint8_t*) r.down.codes, reinterpret_cast<const Bf*>(r.down.scales), r.inject,
                       stage ? s.staged : nullptr, s.normalized, values, r.inject_out);
            FP8_TMA_CUDA_CHECK(cudaGetLastError());
        };
        const auto columns = [&]<bool Inject>() {
            switch (m) {
            case 1: return submit.template operator()<1, Inject>();
            default: return submit.template operator()<2, Inject>();
            }
        };
        if (r.inject != nullptr)
            columns.template operator()<true>();
        else
            columns.template operator()<false>();
    });
}

// a programmatic dependent of the down kernel, or (`plain`) a plain launch
void launch_stream_up(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool plain) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    const float* values = s.partials;
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr auto kernel = grouped_up_kernel<Sg, 16, true>;
    const int bytes = prepare_shared<S::kSharedBytes, kernel>();
    const dim3 grid(G::kTotal / S::kBlockRows);
    const UpOutput output{s.normalized, r.mixed, m};
    const float* staged = stage ? s.staged : nullptr;
    if (plain)
        kernel<<<grid, S::kThreads, bytes, stream>>>((const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                                     reinterpret_cast<const Bf*>(r.up.scales), output, values, staged,
                                                     r.in.R_out);
    else
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(S::kThreads), std::size_t(bytes), stream}, kernel,
                                            (const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                            reinterpret_cast<const Bf*>(r.up.scales), output, values, staged, r.in.R_out));
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_stream(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    launch_stream_down(r, mode, s, stream);
    launch_stream_up(r, mode, s, stream, false);
}

// `dependent`: down_small starts during the combine (its weight tiles load while the combine runs); otherwise it is a
// plain launch after it
template <class Sg, int T, int Stages, bool Inject>
void launch_encoded_segments(const Read& r, Scratch s, cudaStream_t stream, bool dependent) {
    const int m = r.in.columns;
    using D = SmallDownSchedule<Sg, T, Stages>;
    constexpr auto kernel = down_small<Sg, T, Stages>;
    const int bytes = prepare_shared<D::kSharedBytes, kernel, true>();
    const dim3 grid(G::kRank / D::kBlockRows * Sg::kSegmentPartitions, div_up(m, T));
#if BASALT_CUDA_CC >= 90
    const Fp8TmaDescriptors maps{fp8_tma_map(s.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(r.down.codes, G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
    if (dependent)
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(D::kThreads), std::size_t(bytes), stream}, kernel, maps, s.partials, m));
    else
        kernel<<<grid, D::kThreads, bytes, stream>>>(maps, s.partials, m);
#else
    (void) dependent;
    kernel<<<grid, D::kThreads, bytes, stream>>>(s.codes, r.down.codes, s.partials, m);
#endif
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    // The reduction consumes only partials and controls: its output replaces down's codes.
    const int controls = down_control_elements<Sg>(m, Inject);
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kRank / Sg::kUpGroup, m), dim3(Sg::kUpGroup), 0, stream},
                                   finish_small_down<Sg, Inject, T>, (const float*) s.partials,
                                   reinterpret_cast<const Bf*>(r.down.scales), (const float*) s.controls, s.codes,
                                   s.controls + controls, r.inject_out, m));
}

void launch_encoded(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool dependent_down) {
    const int m = r.in.columns;
    const bool inject = r.inject != nullptr;
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<bool Inject>() {
            with_segments(m, [&]<class Sg, int T, int Stages>() {
                // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
                launch_pdl(combine_stream_encode<Sg, M, Inject>, dim3(m * G::kStreams), dim3(256), 0, stream, r.in,
                           r.inject, s.codes, s.controls, s.normalized);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
                launch_encoded_segments<Sg, T, Stages, Inject>(r, s, stream, dependent_down);
            });
        };
        if (inject)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
    const int controls = with_segments(m, [&]<class Sg, int, int>() { return down_control_elements<Sg>(m, inject); });
    const std::uint8_t* ucodes = s.codes;
    const float* uscales = s.controls + controls;
    const UpOutput output{s.normalized, r.mixed, m};
    // the up product in tiles of 16 columns (or 4x16 weight-cached for m > 16), for every window width the same bits a column
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    if (m <= 80) {
        constexpr auto kernel = grouped_up_kernel<Sg, 16, false>;
        const int bytes = prepare_shared<S::kSharedBytes, kernel>();
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16)), dim3(S::kThreads),
                                             std::size_t(bytes), stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output,
                                            (const float*) nullptr, (const float*) nullptr, (float*) nullptr));
    } else if (m <= 160) {
        constexpr int kChunks = 2;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    } else {
        constexpr int kChunks = 4;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    }
}

// The read's copies and inputs (false: w_down or w_up has no copy); an invalid read aborts.
bool prepare_read(const HcFusedArgs& a, Read& r, Mode& mode) {
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        r.down = d->second;
        r.up = u->second;
    }
    if ((a.tap_bf16 != nullptr && a.tap_ld < a.n_embd) ||
        a.T < 1 || a.T > kMaxColumns || a.n_embd != G::kWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kMaxParts)) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    r.in = Inputs{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    r.inject = reinterpret_cast<const Bf*>(a.w_inject);
    r.inject_out = a.w_inject != nullptr ? a.inject_out : nullptr;
    r.mixed = a.mixed;
    mode = !a.apply ? Mode::None : a.c_parts != nullptr ? Mode::Parts : Mode::Block;
    return true;
}

}  // namespace

bool hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    if (try_scratch_base(true) == nullptr) return false;
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
    return true;
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (a.T <= kStreamColumns)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, true);
    if (a.tap_bf16 != nullptr) copy_2d_f32_to_bf16(a.tap_bf16, a.tap_ld, a.mixed, a.n_embd, a.T, stream);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace hc_fp8_mix_internal {

bool read_on(const HcFusedArgs& a, Route route, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (route == Route::Stream)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, route == Route::Encoded);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

bool stream_kernel(const HcFusedArgs& a, bool up, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch_at(0);
    if (up)
        launch_stream_up(r, mode, s, stream, true);
    else
        launch_stream_down(r, mode, s, stream);
    return true;
}

}  // namespace hc_fp8_mix_internal

std::uint64_t hc_fp8_mix_scratch_bytes() { return (std::uint64_t) (kSlots * kSlotBytes); }

}  // namespace basalt::kernels
#else
// sm_86 (Ampere): no FP8 tensor cores and no cvt.rn.f16x2.e4m3x2, so the read runs the BF16 chain this fork carried
// before the v0.8.0 rebase dropped it: the pack's E4M3 copies decode in software (cuda_fp8.h falls back to exact
// rounding below sm_89), and the combine, the down product and the up mix run on CUDA cores in BF16/FP32.
namespace basalt::kernels {
namespace {
using Bf = __nv_bfloat16;

constexpr int kAdaWidth = 2048;
constexpr int kAdaStreams = 4;
constexpr int kAdaTotal = kAdaWidth * kAdaStreams;
constexpr int kAdaRank = 256;
constexpr int kAdaMaxColumns = 512;

enum class AdaMode { None, Block, Parts };

struct AdaInputs {
    const float* R;
    float* R_out;
    const float* bo;
    const float* c_parts;
    const float* c_w;
    const float* c_shared;
    int c_k;
    const float* inj_prev;
    const float* w_norm;
    float epsilon;
    int columns;
};

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};

struct AdaScratch {
    Bf* normalized;  // [kAdaMaxColumns][kAdaTotal]
    float* lo;       // [kAdaMaxColumns][kAdaRank]
};

std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, AdaScratch> g_ada_scratch;

AdaScratch ada_scratch(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    AdaScratch& s = g_ada_scratch[dev];
    if (s.normalized == nullptr && allocate) {
        const std::size_t norm_bytes = (std::size_t) kAdaMaxColumns * kAdaTotal * sizeof(Bf);
        const std::size_t lo_bytes = (std::size_t) kAdaMaxColumns * kAdaRank * sizeof(float);
        char* base = nullptr;
        if (cudaMalloc(&base, norm_bytes + lo_bytes) == cudaSuccess) {
            s.normalized = reinterpret_cast<Bf*>(base);
            s.lo = reinterpret_cast<float*>(base + norm_bytes);
        } else {
            (void) cudaGetLastError();
        }
    }
    if (s.normalized == nullptr && !allocate) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return s;
}

__device__ __forceinline__ float ada_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float ada_silu(float x) { return x / (1.0f + expf(-x)); }
// Code pair p of 16 codes, as FP32
__device__ __forceinline__ float2 ada_fp8_pair(const uint4& w, int p) {
    const std::uint32_t v = p < 2 ? w.x : p < 4 ? w.y : p < 6 ? w.z : w.w;
    return __half22float2(basalt::kernels::e4m3x2_f16x2((p & 1) ? v >> 16 : v));
}

__device__ __forceinline__ float ada_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <AdaMode M, bool Inject>
__global__ void ada_combine_norm_inject_kernel(AdaInputs o, const Bf* w_inject, Bf* normalized, float* inject_out) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int d = tid * 8;
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ float smem_sum[kAdaStreams][8];
    __shared__ float smem_inv[kAdaStreams];
    __shared__ float smem_inj[kAdaStreams][8];

    float b[8]{};
    if constexpr (M == AdaMode::Block) {
        const float4 lo = *reinterpret_cast<const float4*>(o.bo + (std::int64_t) t * kAdaWidth + d);
        const float4 hi = *reinterpret_cast<const float4*>(o.bo + (std::int64_t) t * kAdaWidth + d + 4);
        b[0] = lo.x; b[1] = lo.y; b[2] = lo.z; b[3] = lo.w;
        b[4] = hi.x; b[5] = hi.y; b[6] = hi.z; b[7] = hi.w;
    } else if constexpr (M == AdaMode::Parts) {
        const float* p = o.c_parts + (std::int64_t) t * o.c_k * kAdaWidth + d;
        const float* w = o.c_w + t * o.c_k;
        float4 lo = *reinterpret_cast<const float4*>(p), hi = *reinterpret_cast<const float4*>(p + 4);
        const float w0 = w[0];
        b[0] = lo.x * w0; b[1] = lo.y * w0; b[2] = lo.z * w0; b[3] = lo.w * w0;
        b[4] = hi.x * w0; b[5] = hi.y * w0; b[6] = hi.z * w0; b[7] = hi.w * w0;
        for (int j = 1; j < o.c_k; ++j) {
            lo = *reinterpret_cast<const float4*>(p + (std::int64_t) j * kAdaWidth);
            hi = *reinterpret_cast<const float4*>(p + (std::int64_t) j * kAdaWidth + 4);
            const float wj = w[j];
            b[0] = fmaf(lo.x, wj, b[0]); b[1] = fmaf(lo.y, wj, b[1]); b[2] = fmaf(lo.z, wj, b[2]); b[3] = fmaf(lo.w, wj, b[3]);
            b[4] = fmaf(hi.x, wj, b[4]); b[5] = fmaf(hi.y, wj, b[5]); b[6] = fmaf(hi.z, wj, b[6]); b[7] = fmaf(hi.w, wj, b[7]);
        }
        if (o.c_shared != nullptr) {
            lo = *reinterpret_cast<const float4*>(o.c_shared + (std::int64_t) t * kAdaWidth + d);
            hi = *reinterpret_cast<const float4*>(o.c_shared + (std::int64_t) t * kAdaWidth + d + 4);
            b[0] += lo.x; b[1] += lo.y; b[2] += lo.z; b[3] += lo.w;
            b[4] += hi.x; b[5] += hi.y; b[6] += hi.z; b[7] += hi.w;
        }
    }

    // Every load goes out ahead of the first store and the first wait: a block a token leaves the card idle, so the time is
    // the memory's latency, once instead of once a stream.
    float4 r_lo[kAdaStreams], r_hi[kAdaStreams], g_lo[kAdaStreams], g_hi[kAdaStreams];
    float prev[kAdaStreams];
    uint4 iw[kAdaStreams][kAdaStreams];
#pragma unroll
    for (int s = 0; s < kAdaStreams; ++s) {
        const std::int64_t row = (std::int64_t) t * kAdaStreams + s;
        const float* in = o.R + row * kAdaWidth + d;
        r_lo[s] = *reinterpret_cast<const float4*>(in);
        r_hi[s] = *reinterpret_cast<const float4*>(in + 4);
        if constexpr (M != AdaMode::None) prev[s] = o.inj_prev[row];
        const float* gain = o.w_norm + s * kAdaWidth + d;
        g_lo[s] = *reinterpret_cast<const float4*>(gain);
        g_hi[s] = *reinterpret_cast<const float4*>(gain + 4);
        if constexpr (Inject)
#pragma unroll
            for (int j = 0; j < kAdaStreams; ++j)
                iw[j][s] = *reinterpret_cast<const uint4*>(w_inject + (j * kAdaStreams + s) * kAdaWidth + d);
    }

    float vals[kAdaStreams][8];
    float sq_sum[kAdaStreams]{};
#pragma unroll
    for (int s = 0; s < kAdaStreams; ++s) {
        const std::int64_t row = (std::int64_t) t * kAdaStreams + s;
        const float4 lo = r_lo[s], hi = r_hi[s];
        vals[s][0] = lo.x; vals[s][1] = lo.y; vals[s][2] = lo.z; vals[s][3] = lo.w;
        vals[s][4] = hi.x; vals[s][5] = hi.y; vals[s][6] = hi.z; vals[s][7] = hi.w;
        if constexpr (M != AdaMode::None) {
            const float gate = 2.0f * ada_sigmoid(prev[s] * 0.25f);
#pragma unroll
            for (int i = 0; i < 8; ++i) vals[s][i] = fmaf(b[i], gate, vals[s][i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sq_sum[s] += vals[s][i] * vals[s][i];
        if (o.R_out != nullptr && (M != AdaMode::None || o.R_out != o.R)) {
            *reinterpret_cast<float4*>(o.R_out + row * kAdaWidth + d) =
                make_float4(vals[s][0], vals[s][1], vals[s][2], vals[s][3]);
            *reinterpret_cast<float4*>(o.R_out + row * kAdaWidth + d + 4) =
                make_float4(vals[s][4], vals[s][5], vals[s][6], vals[s][7]);
        }
    }

#pragma unroll
    for (int s = 0; s < kAdaStreams; ++s) {
        const float ws = ada_warp_sum(sq_sum[s]);
        if (lane == 0) smem_sum[s][warp] = ws;
    }
    __syncthreads();
    if (warp == 0 && lane < kAdaStreams) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem_sum[lane][w];
        smem_inv[lane] = rsqrtf(tot / (float) kAdaWidth + o.epsilon);
    }
    __syncthreads();

    float inj_acc[kAdaStreams]{};
#pragma unroll
    for (int s = 0; s < kAdaStreams; ++s) {
        const float inv = smem_inv[s];
        const float4 g0 = g_lo[s], g1 = g_hi[s];
        const float gw[8]{g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        __nv_bfloat162 np[4];
#pragma unroll
        for (int p = 0; p < 4; ++p)
            np[p] = __floats2bfloat162_rn(vals[s][2 * p] * inv * gw[2 * p],
                                           vals[s][2 * p + 1] * inv * gw[2 * p + 1]);
        *reinterpret_cast<uint4*>(normalized + (std::int64_t) t * kAdaTotal + s * kAdaWidth + d) =
            *reinterpret_cast<const uint4*>(np);
        if constexpr (Inject) {
            float nf[8];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f2 = __bfloat1622float2(np[p]);
                nf[2 * p] = f2.x;
                nf[2 * p + 1] = f2.y;
            }
#pragma unroll
            for (int j = 0; j < kAdaStreams; ++j) {
                const auto* ip = reinterpret_cast<const __nv_bfloat162*>(&iw[j][s]);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 wf = __bfloat1622float2(ip[p]);
                    inj_acc[j] = fmaf(nf[2 * p], wf.x, inj_acc[j]);
                    inj_acc[j] = fmaf(nf[2 * p + 1], wf.y, inj_acc[j]);
                }
            }
        }
    }
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < kAdaStreams; ++j) {
            const float ws = ada_warp_sum(inj_acc[j]);
            if (lane == 0) smem_inj[j][warp] = ws;
        }
        __syncthreads();
        if (warp == 0 && lane < kAdaStreams) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem_inj[lane][w];
            inject_out[t * kAdaStreams + lane] = sum;
        }
    }
}

__global__ void ada_down_fp8_kernel(const Bf* normalized, const std::uint8_t* down_codes,
                                    const std::uint16_t* down_scales, float* lo) {
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const Bf* xn = normalized + (std::int64_t) t * kAdaTotal;
    const std::uint8_t* w = down_codes + (std::int64_t) r * kAdaTotal;

    // The loads of kAhead steps go out together: a window's rows leave most of the card idle, so the time is the
    // memory's latency, once a batch instead of once a step.
    constexpr int kStep = 32 * 16, kAhead = 8;
    static_assert(kAdaTotal % (kStep * kAhead) == 0);
    float acc = 0.0f;
    for (int d0 = lane * 16; d0 < kAdaTotal; d0 += kStep * kAhead) {
        uint4 w4[kAhead], x0[kAhead], x1[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const int d = d0 + i * kStep;
            w4[i] = *reinterpret_cast<const uint4*>(w + d);
            x0[i] = *reinterpret_cast<const uint4*>(xn + d);
            x1[i] = *reinterpret_cast<const uint4*>(xn + d + 8);
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0[i]);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1[i]);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf0 = __bfloat1622float2(xp0[p]);
                const float2 xf1 = __bfloat1622float2(xp1[p]);
                const float2 w0 = ada_fp8_pair(w4[i], p), w1 = ada_fp8_pair(w4[i], p + 4);
                acc = fmaf(xf0.x, w0.x, acc);
                acc = fmaf(xf0.y, w0.y, acc);
                acc = fmaf(xf1.x, w1.x, acc);
                acc = fmaf(xf1.y, w1.y, acc);
            }
        }
    }
    acc = ada_warp_sum(acc);
    if (lane == 0) {
        const float sc = __bfloat162float(*reinterpret_cast<const Bf*>(down_scales + r));
        lo[t * kAdaRank + r] = ada_silu(acc * sc * 0.25f);
    }
}

// A warp a feature, a lane a (stream, span of 32 rank values): lane = 8 stream + span. The weights are read once for all of
// the block's tokens, [kAdaTile blockIdx.y, + T), and every load goes out ahead of the first wait.
constexpr int kAdaTile = 4, kAdaUpWarps = 8;
template <int T>
__global__ void __launch_bounds__(32 * kAdaUpWarps) ada_up_mix_fp8_kernel(const Bf* normalized, const float* lo, const std::uint8_t* up_codes,
                                      const std::uint16_t* up_scales, float* mixed, int columns) {
    // [token][quarter of a span][span]: the lanes' reads of one quarter fall in distinct banks
    __shared__ float4 s_lo[T][8][8];
    const int t0 = blockIdx.y * kAdaTile, nt = min(T, columns - t0);
    const int tid = threadIdx.x, lane = tid & 31, k = lane & 7, s = lane >> 3;
    const int j = blockIdx.x * kAdaUpWarps + (tid >> 5);
    const int row = s * kAdaWidth + j;
    const uint4* w = reinterpret_cast<const uint4*>(up_codes + (std::int64_t) row * kAdaRank) + 2 * k;
    const uint4 w0 = w[0], w1 = w[1];
    Bf scale{}, norm[T];
    if (k == 0) {
        scale = *reinterpret_cast<const Bf*>(up_scales + row);
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t < nt) norm[t] = normalized[(std::int64_t) (t0 + t) * kAdaTotal + row];
    }
    static_assert(kAdaRank == 256 && kAdaStreams * 8 == 32);
    if (tid < kAdaRank / 4) {
        float4 v[T];
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t < nt) v[t] = reinterpret_cast<const float4*>(lo + (t0 + t) * kAdaRank)[tid];
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t < nt) s_lo[t][tid & 7][tid >> 3] = v[t];
    }
    __syncthreads();

    float dot[T]{};
#pragma unroll
    for (int q = 0; q < 4; ++q) {   // the span's values 4 q .. and 16 + 4 q .. in turn
        const float2 a0 = ada_fp8_pair(w0, 2 * q), a1 = ada_fp8_pair(w1, 2 * q);
        const float2 a2 = ada_fp8_pair(w0, 2 * q + 1), a3 = ada_fp8_pair(w1, 2 * q + 1);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 x0 = s_lo[t][q][k];
            const float4 x1 = s_lo[t][q + 4][k];
            float v = dot[t];
            v = fmaf(x0.x, a0.x, v); v = fmaf(x1.x, a1.x, v);
            v = fmaf(x0.y, a0.y, v); v = fmaf(x1.y, a1.y, v);
            v = fmaf(x0.z, a2.x, v); v = fmaf(x1.z, a3.x, v);
            v = fmaf(x0.w, a2.y, v); v = fmaf(x1.w, a3.y, v);
            dot[t] = v;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t >= nt) break;
        float v = dot[t];
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        const float g = k == 0 ? ada_sigmoid(v * __bfloat162float(scale)) : 0.0f, n = k == 0 ? __bfloat162float(norm[t]) : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kAdaStreams; ++i) sum = fmaf(__shfl_sync(0xffffffffu, g, 8 * i), __shfl_sync(0xffffffffu, n, 8 * i), sum);
        if (lane == 0) mixed[(std::int64_t) (t0 + t) * kAdaWidth + j] = sum * 0.25f;
    }
}

__global__ void ada_tap_bf16_kernel(const float* __restrict__ src, std::uint16_t* __restrict__ dst,
                                    int width, std::int64_t ld) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d < width)
        dst[(std::int64_t) t * ld + d] = __bfloat16_as_ushort(__float2bfloat16_rn(src[(std::int64_t) t * width + d]));
}
}  // namespace

std::uint64_t hc_fp8_mix_scratch_bytes() {
    return (std::size_t) kAdaMaxColumns * kAdaTotal * sizeof(Bf) +
           (std::size_t) kAdaMaxColumns * kAdaRank * sizeof(float);
}

bool hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    if (ada_scratch(true).normalized == nullptr) return false;
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
    return true;
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    Fp8Copy down{}, up{};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        down = d->second;
        up = u->second;
    }
    if (a.T < 1 || a.T > kAdaMaxColumns || a.n_embd != kAdaWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    const cudaStream_t stream = (cudaStream_t) stream_;
    const AdaScratch s = ada_scratch(false);
    const AdaInputs in{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    const Bf* w_inj = reinterpret_cast<const Bf*>(a.w_inject);
    const AdaMode mode = !a.apply ? AdaMode::None : a.c_parts != nullptr ? AdaMode::Parts : AdaMode::Block;
    const auto launch_combine = [&]<AdaMode M>() {
        if (w_inj != nullptr)
            ada_combine_norm_inject_kernel<M, true><<<a.T, 256, 0, stream>>>(in, w_inj, s.normalized, a.inject_out);
        else
            ada_combine_norm_inject_kernel<M, false><<<a.T, 256, 0, stream>>>(in, nullptr, s.normalized, nullptr);
    };
    switch (mode) {
    case AdaMode::None: launch_combine.template operator()<AdaMode::None>(); break;
    case AdaMode::Block: launch_combine.template operator()<AdaMode::Block>(); break;
    case AdaMode::Parts: launch_combine.template operator()<AdaMode::Parts>(); break;
    }
    ada_down_fp8_kernel<<<dim3(kAdaRank / 8, a.T), 256, 0, stream>>>(s.normalized, down.codes, down.scales, s.lo);
    const auto launch_up = [&]<int T>() {
        ada_up_mix_fp8_kernel<T><<<dim3(kAdaWidth / kAdaUpWarps, (a.T + kAdaTile - 1) / kAdaTile), 32 * kAdaUpWarps, 0, stream>>>(
            s.normalized, s.lo, up.codes, up.scales, a.mixed, a.T);
    };
    switch (a.T) {
    case 1: launch_up.template operator()<1>(); break;
    case 2: launch_up.template operator()<2>(); break;
    case 3: launch_up.template operator()<3>(); break;
    default: launch_up.template operator()<kAdaTile>(); break;
    }
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    if (a.tap_bf16 != nullptr) {
        const std::int64_t ld = a.tap_ld > 0 ? a.tap_ld : a.n_embd;
        ada_tap_bf16_kernel<<<dim3((a.n_embd + 255) / 256, a.T), 256, 0, stream>>>(a.mixed, a.tap_bf16, a.n_embd, ld);
    }
    return cudaGetLastError() == cudaSuccess;
}

namespace hc_fp8_mix_internal {

// The BF16 chain has no routes past the dispatch and no separate stream kernels: the tests that force one skip on
// builds below sm_89.
bool read_on(const HcFusedArgs& a, Route route, void* stream_) {
    (void) a; (void) route; (void) stream_;
    return false;
}

bool stream_kernel(const HcFusedArgs& a, bool up, void* stream_) {
    (void) a; (void) up; (void) stream_;
    return false;
}

}  // namespace hc_fp8_mix_internal

}  // namespace basalt::kernels
#endif  // BASALT_CUDA_CC >= 89
