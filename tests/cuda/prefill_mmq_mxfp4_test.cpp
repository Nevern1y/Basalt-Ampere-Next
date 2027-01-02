// prefill_mmq_mxfp4_test - the prompt path's MXFP4 experts through MMQ (moe_mmq.hpp): the MXFP4 tile loader with the
// E8M0-scaled int8 dot and the IQ4_NL-layout Q8_0 tile, at the real deepseek41 geometry (gate/up 4608 x 5120,
// down 5120 x 2304, top 6) on synthetic experts (IQ2 random codes with small fp16 scales; MXFP4 random codes with
// E8M0 scale bytes 118..123), in expert_mmq.cpp's sequence (16-expert groups, q8_1 of the activations, gate/up,
// SwiGLU, q8_1 of H, down).  The parity runs once per gate/up format of the UD file's MXFP4 layers: IQ2_XXS,
// IQ2_XS and IQ2_S.  Checked against two CPU references:
//   - `same`: double-precision math on MMQ's own roundings. Check x's emitted scales and codes against nearest
//     int8 rounding, then use those exact values so the gate/up product isolates the loader and the dot.
//     Tolerance: RMS 1e-5, worst row 1e-4.  After the down product an H value whose x/d lands within fp32 rounding
//     of a .5 tie takes the neighbouring int8 code, so the tolerance there is RMS 2e-4, worst row 1e-2.
//   - `double`: the unrounded activations - the int8 activation rounding every MMQ format has.  Tolerance: RMS 2.5e-2.
// The per-expert gather and the grouped gather must give bitwise equal outputs, and a token's output rows must be
// bitwise equal when run in a half-width chunk with the tokens at different positions.  An all-zero token stays
// exactly 0.  Every error line reports the max absolute error and the max absolute reference next to the rms and
// the worst-row relative error.
// Column-major fixtures also compare plain output with an independent double-precision reference.
// Then a microbench line: one layer at a 512-token chunk (128 experts, top 6) - gathers plus products - in us and
// TFLOP/s.  --no-bench.  Exit 77 without a CUDA device.
#include "basalt/prefill/moe_mmq.hpp"

#include "basalt/ggml/ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace mmq = basalt::prefill::mmq;

constexpr int N = 5120, FF = 2304, K = 6, GROUP = 16;
const size_t D_ROW = ggml_row_size(GGML_TYPE_MXFP4, FF);

// One parity/bench run's gate/up format and its blob layout: the expert is [gate | up | down] with gate/up rows of
// `type` (an IQ2 format) and MXFP4 down rows.
struct Gate {
    int type;
    size_t row, up_off, down_off, bytes;
    explicit Gate(int t) : type(t), row(ggml_row_size((ggml_type) t, N)) {
        const size_t gu = row * FF;
        up_off = gu, down_off = 2 * gu, bytes = down_off + D_ROW * N;
    }
    const char* name() const { return ggml_type_name((ggml_type) type); }
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

template <typename F> void parallel(int n, F f) {
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

// one [gate | up | down] expert blob: gate/up rows in the gate's IQ2 format (random code bytes, fp16 block scales
// in 2^-13 .. 2^-6) and MXFP4 down rows (random codes, E8M0 scale bytes 118..123)
// A unit-variance Irwin-Hall draw from raw words, as in gqa_window_parity. Twelve uniforms give
// a near-normal shape without depending on a library's distribution or transcendental functions.
float activation(std::mt19937& rng) {
    int sum = 0;
    for (int i = 0; i < 12; ++i) sum += (int) (rng() >> 8);
    return (float) (sum - 6 * 16777215) / 16777216.0f;
}

std::vector<uint8_t> make_blob(const Gate& g, std::mt19937& rng) {
    std::vector<uint8_t> b(g.bytes);
    for (auto& v : b) v = (uint8_t) rng();
    // Draw all three fields from disjoint bits of one word, with no operand evaluation order dependency.
    for (size_t o = 0; o < g.down_off; o += g.row / (N / 256)) {   // IQ2: the fp16 d at the head of every block
        const uint32_t bits = rng();
        const uint16_t h = (uint16_t) (((bits >> 30) == 0 ? 0x8000 : 0) | ((3 + ((bits >> 10) & 7)) << 10) | (bits & 1023));
        std::memcpy(b.data() + o, &h, 2);
    }
    for (size_t o = g.down_off; o < g.bytes; o += 17) b[o] = (uint8_t) (118 + rng() % 6);
    return b;
}

// The canonical mxfp4_permute_down_colmajor mapping, for an independent row-major/CM parity check.
std::vector<uint8_t> to_colmajor(const uint8_t* rm, int rows, int cols) {
    const int groups = cols / 32;
    std::vector<uint8_t> cm((size_t) rows * groups * 17, 0);
    for (int cg = 0; cg < groups; ++cg) {
        uint8_t* g = cm.data() + (size_t) cg * rows * 17;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* b = rm + (size_t) r * groups * 17 + (size_t) cg * 17;
            g[r] = b[0];
            for (int c = 0; c < 32; ++c) {
                const unsigned code = c < 16 ? b[1 + c] & 15 : b[1 + c - 16] >> 4;
                g[rows + (size_t) c * (rows / 2) + (r / 64) * 32 + (r % 32)] |=
                    (uint8_t) (code << ((r % 64) < 32 ? 0 : 4));
            }
        }
    }
    return cm;
}

// MMQ's activation rounding (quantize.cu): per 32 values d = 1 / (127 / amax), q = round(x * 127 / amax)
void q8_round(const float* x, float* y, int n) {
    for (int b = 0; b < n; b += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
        const float d_inv = 127.0f / amax, d = 1.0f / d_inv;
        for (int j = 0; j < 32; ++j) y[b + j] = amax == 0.0f ? 0.0f : std::round(x[b + j] * d_inv) * d;
    }
}

// IQ2 uses MMQ's D4 layout: four float scales followed by 128 int8 codes. Read the actual gate/up
// activation blocks, checking both the scale and the nearest integer before using them in the dot reference.
// An approximate fp32 reciprocal on the GPU can move a value across a half-integer tie.
bool check_xq(const Dev& d, const std::vector<float>& x, const std::vector<int32_t>& src,
              std::vector<float>& rounded) {
    const size_t rows = src.size();
    std::vector<uint8_t> raw(mmq::q8_bytes((int64_t) rows, N));
    ck(cudaMemcpy(raw.data(), d.p, raw.size(), cudaMemcpyDeviceToHost), "activation download");
    rounded.resize(rows * N);
    double max_scale_rel = 0.0, max_round_error = 0.0;
    int host_round_disagree = 0;
    bool ok = true;
    for (size_t r = 0; r < rows; ++r) {
        const float* xt = x.data() + (size_t) src[r] * N;
        for (int b = 0; b < N / 128; ++b) {
            const uint8_t* block = raw.data() + ((size_t) b * rows + r) * (16 + 128);
            for (int g = 0; g < 4; ++g) {
                const int at = b * 128 + g * 32;
                float scale;
                std::memcpy(&scale, block + g * 4, 4);
                double amax = 0.0;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, (double) std::fabs(xt[at + j]));
                const double expected = amax / 127.0;
                if (amax == 0.0) ok &= scale == 0.0f;
                else {
                    const double rel = std::fabs((double) scale - expected) / expected;
                    ok &= std::isfinite(rel) && rel <= 1e-6;
                    max_scale_rel = std::max(max_scale_rel, rel);
                }
                for (int j = 0; j < 32; ++j) {
                    const int q = (int8_t) block[16 + g * 32 + j];
                    if (amax == 0.0) ok &= q == 0;
                    else {
                        const double err = std::fabs(q - xt[at + j] / expected);
                        // Allow either neighbouring code at a tie, with slack for fp32 division and multiplication.
                        ok &= q >= -127 && q <= 127 && err <= 0.5001;
                        max_round_error = std::max(max_round_error, err);
                        host_round_disagree += q != (int) std::round(xt[at + j] * (127.0f / (float) amax));
                    }
                    rounded[r * N + at + j] = (float) q * scale;
                }
            }
        }
    }
    std::printf("  activation quantization: max relative scale error %.3e, max code error %.6f, "
                "%d different from host rounding: %s\n",
                max_scale_rel, max_round_error, host_round_disagree, ok ? "PASS" : "FAIL");
    return ok;
}

struct Err {
    double rms = 0, worst = 0, maxabs = 0, maxref = 0;
};
Err compare(const std::vector<float>& a, const std::vector<float>& ref, size_t rows) {
    double e2 = 0, r2 = 0;
    Err out;
    for (size_t i = 0; i < rows; ++i) {
        double me = 0, mr = 0;
        for (int o = 0; o < N; ++o) {
            const float va = a[i * N + o], vr = ref[i * N + o];
            if (!std::isfinite(va)) throw std::runtime_error("a non-finite output");
            const double d = (double) va - vr;
            e2 += d * d;
            r2 += (double) vr * vr;
            me = std::max(me, std::fabs(d));
            mr = std::max(mr, (double) std::fabs(vr));
        }
        if (mr > 0) out.worst = std::max(out.worst, me / mr);
        else if (me > 0) out.worst = 1e30;
        out.maxabs = std::max(out.maxabs, me);
        out.maxref = std::max(out.maxref, mr);
    }
    out.rms = r2 > 0 ? std::sqrt(e2 / r2) : 0;
    return out;
}

struct Layer {
    int T, E;
    std::vector<int32_t> ids;                    // token x top-k expert id
    std::vector<int32_t> cnt, off, src, order;   // per expert; sorted row -> token; experts with rows
    std::vector<int32_t> bh;                     // bounds: absolute per expert in order, then per group relative
};
Layer route_ids(int T, int E, const std::vector<int32_t>& ids) {
    Layer L{T, E, ids, {}, {}, {}, {}, {}};
    L.cnt.assign((size_t) E, 0);
    for (int32_t e : ids) ++L.cnt[(size_t) e];
    L.off.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) L.off[(size_t) e + 1] = L.off[(size_t) e] + L.cnt[(size_t) e];
    std::vector<int32_t> fill(L.off.begin(), L.off.end() - 1);
    L.src.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) L.src[(size_t) fill[(size_t) ids[i]]++] = (int32_t) (i / K);
    for (int e = 0; e < E; ++e) if (L.cnt[(size_t) e] > 0) L.order.push_back(e);
    const size_t n = L.order.size(), ng = (n + GROUP - 1) / GROUP;
    L.bh.assign(n + 1 + ng * (GROUP + 1), 0);
    for (size_t j = 0; j < n; ++j) L.bh[j] = L.off[(size_t) L.order[j]];
    L.bh[n] = (int32_t) ids.size();
    for (size_t g = 0; g < ng; ++g)
        for (size_t i = 0; i <= GROUP; ++i)
            L.bh[n + 1 + g * (GROUP + 1) + i] = L.bh[std::min(n, g * GROUP + i)] - L.bh[g * GROUP];
    return L;
}
Layer route(int T, int E, std::mt19937& rng, int hot) {
    std::vector<int32_t> ids((size_t) T * K);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            int e;
            bool dup;
            do {
                e = (hot > 0 && k < 2 && rng() % 4 != 0) ? (int) (rng() % (unsigned) hot) : (int) (rng() % (unsigned) E);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * K + j] == e;
            } while (dup);
            ids[(size_t) t * K + k] = e;
        }
    return route_ids(T, E, ids);
}
// row of every assignment index (token x k) in a layer: rows fill each expert block in ascending assignment order
std::vector<int32_t> assign_rows(const Layer& L) {
    std::vector<int32_t> fill(L.off.begin(), L.off.end() - 1), r(L.ids.size());
    for (size_t i = 0; i < L.ids.size(); ++i) r[i] = fill[(size_t) L.ids[i]]++;
    return r;
}

struct Bufs {
    Dev xq, gu, h, hq, dm, ident, bounds, grp_gu, grp_d;
    Bufs(int64_t rows, size_t nb, const Gate& gate)
        : xq(mmq::q8_bytes(rows, N)), gu((size_t) rows * 2 * FF * 4), h((size_t) rows * FF * 4),
          hq(mmq::q8_bytes(rows, FF)), dm((size_t) rows * N * 4), ident((size_t) rows * 4), bounds(nb * 4),
          grp_gu(GROUP * mmq::matrix_bytes(gate.type, 2 * FF, N)),
          grp_d(GROUP * mmq::matrix_bytes(GGML_TYPE_MXFP4, N, FF)) {}
};

// expert_mmq.cpp's sequence for one layer; `grouped`: one gather launch per group, else one per expert
void run_mmq(mmq::Context& ctx, Bufs& b, const Gate& gate, const Layer& L, const float* x_dev,
             const int32_t* src_dev, const std::vector<const uint8_t*>& blob, bool grouped, cudaStream_t s) {
    const size_t gub = mmq::matrix_bytes(gate.type, 2 * FF, N), db = mmq::matrix_bytes(GGML_TYPE_MXFP4, N, FF);
    const int64_t rows = (int64_t) L.T * K;
    const size_t n = L.order.size();
    ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    mmq::iota(b.ident.as<int32_t>(), rows, s);
    mmq::quantize(x_dev, src_dev, b.xq.p, gate.type, N, N, rows, s);
    mmq::GatherGroup gg;
    for (size_t j = 0; j < n; ++j) {
        const size_t q = j % GROUP;
        const uint8_t* bl = blob[(size_t) L.order[j]];
        if (grouped) {
            gg.blob[q] = bl;
            gg.n = (int) q + 1;
        } else {
            mmq::gather_native(bl, bl + gate.up_off, gub / 2, bl + gate.down_off, db,
                               b.grp_gu.as<uint8_t>() + q * gub, b.grp_d.as<uint8_t>() + q * db, s);
        }
        if (q + 1 < GROUP && j + 1 < n) continue;
        if (grouped) {
            if (!mmq::gather_native_group(gg, gate.up_off, gub / 2, gate.down_off, db, b.grp_gu.p, gub, b.grp_d.p, db, s))
                throw std::runtime_error("gather_native_group refused aligned blobs");
            gg = mmq::GatherGroup{};
        }
        const size_t j0 = j - q, g = j0 / GROUP;
        const int ngx = (int) (q + 1);
        const int64_t r0 = L.bh[j0], nr = L.bh[j + 1] - r0;
        int64_t maxr = 0;
        for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, L.cnt[(size_t) L.order[i]]);
        const int32_t* rel = b.bounds.as<int32_t>() + n + 1 + g * (GROUP + 1);
        mmq::Product gu;
        gu.w = b.grp_gu.p; gu.type = gate.type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = gub;
        gu.n = ngx; gu.xq = b.xq.p; gu.bounds = b.bounds.as<int32_t>() + j0; gu.ids = b.ident.as<int32_t>();
        gu.total_rows = rows; gu.max_rows = maxr; gu.dst = b.gu.as<float>(); gu.ld_dst = 2 * FF;
        ctx.run(gu, s);
        mmq::swiglu(b.gu.as<float>() + r0 * 2 * FF, b.h.as<float>() + r0 * FF, nr, FF, false, s);
        mmq::quantize(b.h.as<float>() + r0 * FF, nullptr, b.hq.p, GGML_TYPE_MXFP4, FF, FF, nr, s);
        mmq::Product dn;
        dn.w = b.grp_d.p; dn.type = GGML_TYPE_MXFP4; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = db;
        dn.n = ngx; dn.xq = b.hq.p; dn.bounds = rel; dn.ids = b.ident.as<int32_t>(); dn.total_rows = nr;
        dn.max_rows = maxr; dn.dst = b.dm.as<float>() + r0 * N; dn.ld_dst = N;
        ctx.run(dn, s);
    }
}

std::vector<float> download(const Dev& d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}

int parity(cudaStream_t s, const Gate& gate) {
    constexpr int T = 96, E = 32, ZERO = 33;
    std::mt19937 rng(4041);
    std::vector<std::vector<uint8_t>> host((size_t) E);
    for (int e = 0; e < E; ++e) host[(size_t) e] = make_blob(gate, rng);
    std::vector<std::unique_ptr<Dev>> dev;
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) {
        dev.push_back(std::make_unique<Dev>(gate.bytes));
        ck(cudaMemcpy(dev.back()->p, host[(size_t) e].data(), gate.bytes, cudaMemcpyHostToDevice), "blob");
        blob[(size_t) e] = dev.back()->as<uint8_t>();
    }
    std::vector<float> x((size_t) T * N);
    for (float& v : x) {
        v = activation(rng);
        if (rng() % 200 == 0) v *= 12.0f;
    }
    // Include half-integer boundaries in addition to the random activation blocks.
    x[0] = 1.3f;
    for (int j = 1; j < 32; ++j)
        x[j] = std::nextafter((j + 0.5f) * (x[0] / 127.0f), j % 2 ? 0.0f : x[0]);
    std::fill(x.begin() + (size_t) ZERO * N, x.begin() + (size_t) (ZERO + 1) * N, 0.0f);
    const Layer L = route(T, E, rng, 2);   // experts 0, 1 hot: several 64-row tiles
    const int64_t rows = (int64_t) L.T * K;
    std::printf("parity (%s gate/up, MXFP4 down): %d tokens, %d experts, %zu with rows, max rows per expert %d\n",
                gate.name(), T, E, L.order.size(), *std::max_element(L.cnt.begin(), L.cnt.end()));

    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, L.src.data(), L.src.size() * 4, cudaMemcpyHostToDevice), "src");
    ck(cudaDeviceSynchronize(), "uploads");
    mmq::Context ctx;
    Bufs b(rows, L.bh.size(), gate);
    run_mmq(ctx, b, gate, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, false, s);
    ck(cudaStreamSynchronize(s), "sync");
    const std::vector<float> y1 = download(b.dm, (size_t) rows * N);
    ck(cudaMemset(b.dm.p, 0xff, (size_t) rows * N * 4), "sentinel");
    ck(cudaDeviceSynchronize(), "sentinel");
    run_mmq(ctx, b, gate, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, true, s);
    ck(cudaStreamSynchronize(s), "sync");
    const std::vector<float> y = download(b.dm, (size_t) rows * N), ygu = download(b.gu, (size_t) rows * 2 * FF);
    const bool same_gather = std::memcmp(y.data(), y1.data(), y.size() * 4) == 0;
    std::vector<float> x_rounded;
    const bool quant_ok = check_xq(b.xq, x, L.src, x_rounded);

    // batch-width and position invariance: the last half of the tokens as a half-width chunk, every token now at
    // new row positions; each token's rows must come out bitwise identical to the full run
    constexpr int T2 = T / 2;
    std::vector<int32_t> ids2((size_t) T2 * K);
    for (int t = 0; t < T2; ++t)
        for (int k = 0; k < K; ++k) ids2[(size_t) t * K + k] = L.ids[(size_t) (T - T2 + t) * K + k];
    const Layer L2 = route_ids(T2, E, ids2);
    const int64_t rows2 = (int64_t) T2 * K;
    Dev x2_dev((size_t) T2 * N * 4), src2_dev((size_t) rows2 * 4);
    ck(cudaMemcpy(x2_dev.p, x.data() + (size_t) (T - T2) * N, (size_t) T2 * N * 4, cudaMemcpyHostToDevice), "x2");
    ck(cudaMemcpy(src2_dev.p, L2.src.data(), L2.src.size() * 4, cudaMemcpyHostToDevice), "src2");
    ck(cudaDeviceSynchronize(), "uploads2");
    Bufs b2(rows2, L2.bh.size(), gate);
    run_mmq(ctx, b2, gate, L2, x2_dev.as<float>(), src2_dev.as<int32_t>(), blob, true, s);
    ck(cudaStreamSynchronize(s), "sync2");
    const std::vector<float> y2 = download(b2.dm, (size_t) rows2 * N);
    const std::vector<int32_t> pos = assign_rows(L), pos2 = assign_rows(L2);
    bool width_ok = true;
    for (int t = T - T2; t < T && width_ok; ++t)
        for (int k = 0; k < K; ++k) {
            const size_t ia = (size_t) t * K + k, ib = (size_t) (t - (T - T2)) * K + k;
            width_ok &= std::memcmp(y.data() + (size_t) pos[ia] * N, y2.data() + (size_t) pos2[ib] * N,
                                    (size_t) N * 4) == 0;
        }

    // the references, an expert at a time on all cores
    std::vector<float> r_same((size_t) rows * N), r_dbl((size_t) rows * N), r_gu((size_t) rows * 2 * FF);
    const auto* tr_gu = ggml_get_type_traits((ggml_type) gate.type);
    const auto* tr_d = ggml_get_type_traits(GGML_TYPE_MXFP4);
    parallel(E, [&](int e) {
        if (L.cnt[(size_t) e] == 0) return;
        std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF);
        for (int r = 0; r < 2 * FF; ++r)
            tr_gu->to_float(host[(size_t) e].data() + (size_t) r * gate.row, wgu.data() + (size_t) r * N, N);
        for (int r = 0; r < N; ++r)
            tr_d->to_float(host[(size_t) e].data() + gate.down_off + (size_t) r * D_ROW,
                           wd.data() + (size_t) r * FF, FF);
        std::vector<float> h(FF), hr(FF), hd(FF);
        for (int32_t p = L.off[(size_t) e]; p < L.off[(size_t) e + 1]; ++p) {
            const float* xt = x.data() + (size_t) L.src[(size_t) p] * N;
            const float* xr = x_rounded.data() + (size_t) p * N;
            for (int k = 0; k < FF; ++k) {
                const float* wg = wgu.data() + (size_t) k * N;
                const float* wu = wgu.data() + (size_t) (FF + k) * N;
                double g = 0, u = 0, gd = 0, ud = 0;
                for (int c = 0; c < N; ++c) {
                    g += (double) wg[c] * xr[(size_t) c];
                    u += (double) wu[c] * xr[(size_t) c];
                    gd += (double) wg[c] * xt[c];
                    ud += (double) wu[c] * xt[c];
                }
                r_gu[(size_t) p * 2 * FF + k] = (float) g;
                r_gu[(size_t) p * 2 * FF + FF + k] = (float) u;
                h[(size_t) k] = (float) (g / (1.0 + std::exp(-g)) * u);    // H on MMQ's rounded x
                hd[(size_t) k] = (float) (gd / (1.0 + std::exp(-gd)) * ud);   // H on the unrounded x
            }
            q8_round(h.data(), hr.data(), FF);   // MMQ rounds H itself before the down product
            float* ys = r_same.data() + (size_t) p * N;
            float* yd = r_dbl.data() + (size_t) p * N;
            for (int o = 0; o < N; ++o) {
                const float* w = wd.data() + (size_t) o * FF;
                double a = 0, ad = 0;
                for (int kk = 0; kk < FF; ++kk) {
                    a += (double) w[kk] * hr[(size_t) kk];
                    ad += (double) w[kk] * hd[(size_t) kk];
                }
                ys[o] = (float) a;
                yd[o] = (float) ad;
            }
        }
    });
    const Err es = compare(y, r_same, (size_t) rows), ed = compare(y, r_dbl, (size_t) rows);
    double ge2 = 0, gr2 = 0, gworst = 0, gmax = 0, gmaxref = 0;
    for (int64_t p = 0; p < rows; ++p) {
        double me = 0, mr = 0;
        for (int c = 0; c < 2 * FF; ++c) {
            const double d = (double) ygu[(size_t) p * 2 * FF + c] - r_gu[(size_t) p * 2 * FF + c];
            ge2 += d * d;
            gr2 += (double) r_gu[(size_t) p * 2 * FF + c] * r_gu[(size_t) p * 2 * FF + c];
            me = std::max(me, std::fabs(d));
            mr = std::max(mr, (double) std::fabs(r_gu[(size_t) p * 2 * FF + c]));
        }
        if (mr > 0) gworst = std::max(gworst, me / mr);
        gmax = std::max(gmax, me);
        gmaxref = std::max(gmaxref, mr);
    }
    const double grms = gr2 > 0 ? std::sqrt(ge2 / gr2) : 0;
    bool zero_ok = true;
    for (int64_t p = 0; p < rows; ++p)
        if (L.src[(size_t) p] == ZERO)
            for (int o = 0; o < N; ++o) zero_ok &= y[(size_t) p * N + o] == 0.0f;
    std::printf("  gate/up vs same-rounding reference: max abs %.3e (max |ref| %.3e)  "
                "rms %.3e  worst row %.3e   (tol 1e-5, 1e-4)\n",
                gmax, gmaxref, grms, gworst);
    std::printf("  MMQ vs same-rounding reference: max abs %.3e (max |ref| %.3e)  "
                "rms %.3e  worst row %.3e   (tol 2e-4, 1e-2)\n",
                es.maxabs, es.maxref, es.rms, es.worst);
    std::printf("  MMQ vs double reference:        max abs %.3e (max |ref| %.3e)  "
                "rms %.3e  worst row %.3e   (tol rms 2.5e-2)\n",
                ed.maxabs, ed.maxref, ed.rms, ed.worst);
    std::printf("  grouped gather == per-expert gather (bitwise): %s; zero token exactly 0: %s\n",
                same_gather ? "yes" : "NO", zero_ok ? "yes" : "NO");
    std::printf("  width/position invariance (bitwise): %s\n", width_ok ? "yes" : "NO");
    const bool ok = quant_ok && grms <= 1e-5 && gworst <= 1e-4 && es.rms <= 2e-4 && es.worst <= 1e-2 &&
                    ed.rms <= 2.5e-2 && same_gather && zero_ok && width_ok;
    std::printf("parity (%s): %s\n", gate.name(), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

void bench(cudaStream_t s, const Gate& gate) {
    constexpr int T = 512, E = 128;
    std::mt19937 rng(78);
    // one synthetic blob copied to every slot (timing only)
    const std::vector<uint8_t> h = make_blob(gate, rng);
    const size_t stride = (gate.bytes + 255) / 256 * 256;
    Dev all(stride * E);
    for (int e = 0; e < E; ++e)
        ck(cudaMemcpy(all.as<uint8_t>() + stride * e, h.data(), gate.bytes, cudaMemcpyHostToDevice), "blob");
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) blob[(size_t) e] = all.as<uint8_t>() + stride * e;
    std::vector<float> x((size_t) T * N);
    for (float& v : x) v = activation(rng);
    const Layer L = route(T, E, rng, 0);
    const int64_t rows = (int64_t) T * K;
    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, L.src.data(), L.src.size() * 4, cudaMemcpyHostToDevice), "src");
    ck(cudaDeviceSynchronize(), "uploads");
    mmq::Context ctx;
    Bufs b(rows, L.bh.size(), gate);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int w = 0; w < 2; ++w) run_mmq(ctx, b, gate, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, true, s);
    constexpr int R = 10;
    cudaEventRecord(e0, s);
    for (int r = 0; r < R; ++r) run_mmq(ctx, b, gate, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, true, s);
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / R, flop = 2.0 * (double) rows * (2.0 * FF * N + (double) N * FF);
    std::printf("bench: %s/MXFP4 MMQ layer, %d tokens x top %d over %d experts (%zu with rows): %.1f us, "
                "%.1f TFLOP/s (gathers + q8_1 + gate/up + SwiGLU + down)\n", gate.name(), T, K, E, L.order.size(), us,
                flop / us * 1e-6);
}

// A product whose squared ReLU goes straight to activation rows (Product::relu2_q8), against the same product's plain
// outputs squared and rounded here: experts of one row, no row, two token tiles.
bool relu2_epilogue(cudaStream_t s) {
    constexpr int E = 3, F = 512, C = 768, MX = GGML_TYPE_MXFP4;
    constexpr float CAP = 16.0f;
    const std::vector<int32_t> bounds = {0, 1, 1, 151};
    const int R = bounds.back();
    std::mt19937 rng(5);
    const size_t matrix = mmq::matrix_bytes(MX, F, C), used = (size_t) R * (F / 128) * 144;
    std::vector<uint8_t> w(E * matrix), q(used);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) (i % 17 == 0 ? 118 + rng() % 6 : rng());
    std::vector<float> x((size_t) R * C), y((size_t) R * F);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> ids((size_t) R);
    for (int i = 0; i < R; ++i) ids[(size_t) i] = i;
    Dev dw(w.size()), dx(x.size() * 4), db(bounds.size() * 4), di(ids.size() * 4), dy(y.size() * 4), xq(mmq::q8_bytes(R, C)),
        hq(mmq::q8_bytes(R, F));
    ck(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice), "weights");
    ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(db.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "bounds");
    ck(cudaMemcpy(di.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    mmq::quantize(dx.as<float>(), nullptr, xq.p, MX, C, C, R, s);
    mmq::Context ctx;
    mmq::Product p;
    p.w = dw.p, p.type = MX, p.w_rows = F, p.w_cols = C, p.expert_bytes = matrix, p.n = E;
    p.xq = xq.p, p.bounds = db.as<int32_t>(), p.ids = di.as<int32_t>(), p.total_rows = R, p.max_rows = 150;
    p.dst = dy.as<float>(), p.ld_dst = F;
    ctx.run(p, s);
    p.relu2_q8 = hq.p, p.relu2_cap = CAP;
    ctx.run(p, s);
    ck(cudaStreamSynchronize(s), "epilogue");
    ck(cudaMemcpy(y.data(), dy.p, y.size() * 4, cudaMemcpyDeviceToHost), "y");
    ck(cudaMemcpy(q.data(), hq.p, used, cudaMemcpyDeviceToHost), "rows");
    double scale_err = 0, code_err = 0;
    bool finite = true;
    long nonzero = 0;
    for (int r = 0; r < R; ++r)
        for (int g = 0; g < F / 32; ++g) {
            double h[32], top = 0;
            for (int j = 0; j < 32; ++j) {
                const double u = std::max(0.0, CAP * std::tanh((double) y[(size_t) r * F + g * 32 + j] / CAP));
                h[j] = u * u, top = std::max(top, h[j]);
            }
            const uint8_t* block = q.data() + ((size_t) (g / 4) * R + r) * 144;
            float d;
            std::memcpy(&d, block + g % 4 * 4, 4);
            finite &= std::isfinite(d);
            scale_err = std::max(scale_err, std::fabs(top > 0 ? d * 127.0 / top - 1.0 : (double) d));
            for (int j = 0; j < 32; ++j) {
                const int c = (int8_t) block[16 + g % 4 * 32 + j];
                code_err = std::max(code_err, std::fabs(c - (top > 0 ? h[j] * 127.0 / top : 0.0)));
                nonzero += c != 0;
            }
        }
    // half a code from the rounding, the rest from the card's approximate tanh, squared
    const bool ok = finite && scale_err < 2e-3 && code_err < 0.75 && nonzero > (long) R * F / 4;
    std::printf("squared ReLU epilogue: scale off by at most %.2e, a code by %.3f, %ld of %d codes nonzero: %s\n", scale_err,
                code_err, nonzero, R * F, ok ? "PASS" : "FAIL");
    return ok;
}

// The experts of a layer in two launches, the second from a row past the first token tiles: the rows of one launch.
bool split_launch(cudaStream_t s) {
    constexpr int E = 4, SPLIT = 2, F = 512, C = 768, MX = GGML_TYPE_MXFP4;
    const std::vector<int32_t> bounds = {0, 150, 300, 301, 450};
    const int R = bounds.back();
    std::mt19937 rng(6);
    const size_t matrix = mmq::matrix_bytes(MX, F, C);
    std::vector<uint8_t> w(E * matrix);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) (i % 17 == 0 ? 118 + rng() % 6 : rng());
    std::vector<float> x((size_t) R * C), whole((size_t) R * F), split(whole.size());
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> ids((size_t) R);
    for (int i = 0; i < R; ++i) ids[(size_t) i] = i;
    Dev dw(w.size()), dx(x.size() * 4), db(bounds.size() * 4), di(ids.size() * 4), dy(whole.size() * 4), xq(mmq::q8_bytes(R, C));
    ck(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice), "weights");
    ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(db.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "bounds");
    ck(cudaMemcpy(di.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    mmq::quantize(dx.as<float>(), nullptr, xq.p, MX, C, C, R, s);
    mmq::Context ctx;
    const auto run = [&](int first, int n) {
        mmq::Product p;
        p.w = dw.as<uint8_t>() + first * matrix, p.type = MX, p.w_rows = F, p.w_cols = C, p.expert_bytes = matrix, p.n = n;
        p.xq = xq.p, p.bounds = db.as<int32_t>() + first, p.ids = di.as<int32_t>(), p.total_rows = R, p.max_rows = 150;
        p.dst = dy.as<float>(), p.ld_dst = F;
        ctx.run(p, s);
        ck(cudaStreamSynchronize(s), "split");
    };
    run(0, E);
    ck(cudaMemcpy(whole.data(), dy.p, whole.size() * 4, cudaMemcpyDeviceToHost), "whole");
    ck(cudaMemset(dy.p, 0, whole.size() * 4), "clear");
    run(0, SPLIT);
    run(SPLIT, E - SPLIT);
    ck(cudaMemcpy(split.data(), dy.p, split.size() * 4, cudaMemcpyDeviceToHost), "split rows");
    const bool ok = std::memcmp(whole.data(), split.data(), whole.size() * 4) == 0;
    std::printf("a layer's experts in two launches: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Row-major and column-major W_down through the same int8 kernel. The fixtures cover both matrix alignments,
// several row tiles/column stages, and bounds crossing 127/128/129 rows, including an empty expert where useful.
bool colmajor_parity_shape(cudaStream_t s, int R, int C, const std::vector<int32_t>& counts, int seed, size_t offset,
                           bool independent = false) {
    constexpr int MX = GGML_TYPE_MXFP4;
    const int E = (int) counts.size();
    std::vector<int32_t> bounds((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) bounds[(size_t) e + 1] = bounds[(size_t) e] + counts[(size_t) e];
    const int total = bounds.back(), max_rows = *std::max_element(counts.begin(), counts.end());
    std::mt19937 rng(seed);
    const size_t matrix = mmq::matrix_bytes(MX, R, C), slot = matrix + 32;
    std::vector<uint8_t> hrm((size_t) E * slot, 0), hcm(hrm.size(), 0);
    for (int e = 0; e < E; ++e) {
        uint8_t* rm = hrm.data() + (size_t) e * slot + offset;
        for (size_t i = 0; i < matrix; ++i) rm[i] = (uint8_t) rng();
        for (size_t b = 0; b < matrix; b += 17) rm[b] = (uint8_t) (118 + rng() % 6);
        const std::vector<uint8_t> cm = to_colmajor(rm, R, C);
        std::memcpy(hcm.data() + (size_t) e * slot + offset, cm.data(), matrix);
    }
    std::vector<float> x((size_t) total * C);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> ids((size_t) total);
    for (int i = 0; i < total; ++i) ids[(size_t) i] = i;

    Dev dw_rm(hrm.size()), dw_cm(hcm.size()), ptr_rm((size_t) E * sizeof(void*)), ptr_cm((size_t) E * sizeof(void*)),
        dx(x.size() * 4), db(bounds.size() * 4), di(ids.size() * 4), xq(mmq::q8_bytes(total, C)),
        dy((size_t) total * R * 4), hq(mmq::q8_bytes(total, R));
    ck(cudaMemcpy(dw_rm.p, hrm.data(), hrm.size(), cudaMemcpyHostToDevice), "row-major weights");
    ck(cudaMemcpy(dw_cm.p, hcm.data(), hcm.size(), cudaMemcpyHostToDevice), "column-major weights");
    ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "activations");
    ck(cudaMemcpy(db.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "bounds");
    ck(cudaMemcpy(di.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    std::vector<const uint8_t*> pr((size_t) E), pc((size_t) E);
    for (int e = 0; e < E; ++e) {
        pr[(size_t) e] = dw_rm.as<uint8_t>() + (size_t) e * slot + offset;
        pc[(size_t) e] = dw_cm.as<uint8_t>() + (size_t) e * slot + offset;
    }
    ck(cudaMemcpy(ptr_rm.p, pr.data(), pr.size() * sizeof(void*), cudaMemcpyHostToDevice), "row-major pointers");
    ck(cudaMemcpy(ptr_cm.p, pc.data(), pc.size() * sizeof(void*), cudaMemcpyHostToDevice), "column-major pointers");
    mmq::quantize(dx.as<float>(), nullptr, xq.p, MX, C, C, total, s);
    ck(cudaStreamSynchronize(s), "column-major quantize");

    mmq::Context ctx;
    mmq::Product base;
    base.type = MX;
    base.w_rows = R;
    base.w_cols = C;
    base.expert_bytes = slot;
    base.n = E;
    base.xq = xq.p;
    base.bounds = db.as<int32_t>();
    base.ids = di.as<int32_t>();
    base.total_rows = total;
    base.max_rows = max_rows;
    base.ld_dst = R;
    const size_t out_bytes = (size_t) total * R * 4, act_bytes = mmq::q8_bytes(total, R);
    auto run = [&](bool cm, bool ptr, bool relu2) {
        mmq::Product p = base;
        p.colmajor_w4 = cm;
        if (ptr)
            p.w_ptrs = cm ? ptr_cm.as<const void*>() : ptr_rm.as<const void*>();
        else
            p.w = (cm ? dw_cm.as<uint8_t>() : dw_rm.as<uint8_t>()) + offset;
        if (relu2) {
            ck(cudaMemsetAsync(hq.p, 0xa5, act_bytes, s), "column-major relu2 clear");
            p.relu2_q8 = hq.p;
            p.relu2_cap = 16.0f;
        } else {
            ck(cudaMemsetAsync(dy.p, 0xff, out_bytes, s), "column-major output clear");
            p.dst = dy.as<float>();
        }
        ctx.run(p, s);
        ck(cudaStreamSynchronize(s), "column-major product");
        std::vector<uint8_t> out(relu2 ? act_bytes : out_bytes);
        ck(cudaMemcpy(out.data(), relu2 ? hq.p : dy.p, out.size(), cudaMemcpyDeviceToHost), "column-major download");
        return out;
    };
    auto check = [](const char* what, const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got) {
        const bool ok = ref.size() == got.size() && std::memcmp(ref.data(), got.data(), ref.size()) == 0;
        if (!ok) {
            size_t i = 0;
            while (i < ref.size() && i < got.size() && ref[i] == got[i]) ++i;
            std::printf("  %s: DIFFERS at byte %zu (%02x vs %02x), sizes %zu/%zu\n", what, i,
                        i < ref.size() ? ref[i] : 0, i < got.size() ? got[i] : 0, ref.size(), got.size());
        }
        return ok;
    };

    std::vector<float> reference;
    if (independent) {
        std::vector<uint8_t> xq_raw(mmq::q8_bytes(total, C));
        ck(cudaMemcpy(xq_raw.data(), xq.p, xq_raw.size(), cudaMemcpyDeviceToHost), "reference activations");
        const size_t act_block = 16 + 128;
        std::vector<float> act((size_t) total * C);
        for (int p = 0; p < total; ++p) {
            for (int b = 0; b < C / 128; ++b) {
                const uint8_t* block = xq_raw.data() + ((size_t) b * total + p) * act_block;
                for (int g = 0; g < 4; ++g) {
                    float scale;
                    std::memcpy(&scale, block + g * 4, 4);
                    for (int j = 0; j < 32; ++j) {
                        const int c = b * 128 + g * 32 + j;
                        act[(size_t) p * C + c] = (float) (int8_t) block[16 + g * 32 + j] * scale;
                    }
                }
            }
        }
        const auto* tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
        const size_t row_bytes = (size_t) C / 32 * 17;
        std::vector<float> w((size_t) R * C);
        reference.assign((size_t) total * R, 0.0f);
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < R; ++r)
                tr->to_float(hrm.data() + (size_t) e * slot + offset + (size_t) r * row_bytes,
                             w.data() + (size_t) r * C, C);
            for (int p = bounds[(size_t) e]; p < bounds[(size_t) e + 1]; ++p) {
                for (int r = 0; r < R; ++r) {
                    double sum = 0.0;
                    for (int c = 0; c < C; ++c)
                        sum += (double) w[(size_t) r * C + c] * act[(size_t) p * C + c];
                    reference[(size_t) ids[(size_t) p] * R + r] = (float) sum;
                }
            }
        }
    }
    auto check_reference = [&](const char* what, const std::vector<uint8_t>& got) {
        std::vector<float> actual(got.size() / 4);
        std::memcpy(actual.data(), got.data(), got.size());
        double e2 = 0.0, r2 = 0.0, max_abs = 0.0;
        bool ok = actual.size() == reference.size();
        for (size_t i = 0; ok && i < actual.size(); ++i) {
            if (!std::isfinite(actual[i]) || !std::isfinite(reference[i])) {
                ok = false;
                break;
            }
            const double d = (double) actual[i] - reference[i];
            e2 += d * d;
            r2 += (double) reference[i] * reference[i];
            max_abs = std::max(max_abs, std::fabs(d));
        }
        const double rms = r2 > 0.0 ? std::sqrt(e2 / r2) : (e2 > 0.0 ? 1e30 : 0.0);
        ok &= rms <= 2.5e-2;
        std::printf("  %s vs double reference: max abs %.3e, rms %.3e: %s\n", what, max_abs, rms, ok ? "PASS" : "FAIL");
        return ok;
    };

    bool plain_ok = true, relu_ok = true;
    if (independent) {
        plain_ok &= check_reference("column-major w", run(true, false, false));
        plain_ok &= check_reference("column-major w_ptrs", run(true, true, false));
    }
    if (BASALT_CUDA_CC < 89) {
        const std::vector<uint8_t> rm = run(false, false, false);
        plain_ok &= check("row-major w_ptrs", rm, run(false, true, false));
        plain_ok &= check("column-major w", rm, run(true, false, false));
        plain_ok &= check("column-major w_ptrs", rm, run(true, true, false));
    } else {
        // A row-major plain product can use a different reduction order from the int8 kernel.
        const std::vector<uint8_t> cm = run(true, false, false);
        plain_ok &= check("column-major w_ptrs", cm, run(true, true, false));
        std::printf("  row-major plain reference: skipped on sm_89+ (different MMQ kernel)\n");
    }
    const std::vector<uint8_t> rm_relu = run(false, false, true);
    relu_ok &= check("row-major relu2 w_ptrs", rm_relu, run(false, true, true));
    relu_ok &= check("column-major relu2 w", rm_relu, run(true, false, true));
    relu_ok &= check("column-major relu2 w_ptrs", rm_relu, run(true, true, true));
    std::printf("  column-major %dx%d, %d experts, %d rows: plain %s, relu2 %s\n", R, C, E, total,
                plain_ok ? "PASS" : "FAIL", relu_ok ? "PASS" : "FAIL");
    return plain_ok && relu_ok;
}

bool colmajor_parity(cudaStream_t s) {
    // Multiple row tiles and column stages, then a 768 x 4096 down shape.
    bool ok = true;
    for (const size_t offset : {size_t{0}, size_t{8}}) {
        ok &= colmajor_parity_shape(s, 2048, 512, std::vector<int32_t>{1, 0, 127, 128, 129, 300}, 9182, offset);
        ok &= colmajor_parity_shape(s, 768, 4096, std::vector<int32_t>{1, 129}, 9183, offset);
    }
    // Independent double-precision reference on a small shape with an empty expert.
    ok &= colmajor_parity_shape(s, 128, 256, std::vector<int32_t>{1, 0, 2, 3}, 9184, 0, true);
    ok &= colmajor_parity_shape(s, 128, 256, std::vector<int32_t>{1, 0, 2, 3}, 9184, 8, true);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    bool do_bench = true, colmajor_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
        if (std::strcmp(argv[i], "--colmajor-only") == 0) colmajor_only = true;
    }
    try {
        if (!mmq::fits(GGML_TYPE_IQ2_XXS, 2 * FF) || !mmq::fits(GGML_TYPE_MXFP4, N)) {
            std::printf("MMQ has no IQ2_XXS / MXFP4 tile on this device\n");
            return 1;
        }
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        int rc = 0;
        if (colmajor_only) {
            rc |= !colmajor_parity(s);
        } else {
            // the three IQ2 gate/up formats the UD file's MXFP4 layers pair with MXFP4 down
            for (const ggml_type gt : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S}) {
                const Gate gate(gt);
                if (!mmq::fits(gate.type, 2 * FF)) {   // IQ2_XXS failed above; a card without the other tiles skips them
                    std::printf("%s gate/up: MMQ has no tile on this device: skipped\n", gate.name());
                    continue;
                }
                rc |= parity(s, gate);
            }
            rc |= !relu2_epilogue(s);
            // from sm_89 on these products run on MMQ, whose sums depend on where a launch is cut
            if (BASALT_CUDA_CC < 89) rc |= !split_launch(s);
            if (do_bench) bench(s, Gate(GGML_TYPE_IQ2_XXS));
            rc |= !colmajor_parity(s);
        }
        cudaStreamDestroy(s);
        return rc;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "prefill_mmq_mxfp4_test: %s\n", ex.what());
        return 1;
    }
}
