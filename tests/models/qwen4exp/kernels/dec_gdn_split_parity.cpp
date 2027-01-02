// tests/models/qwen4exp/kernels/dec_gdn_split_parity.cpp - the split recall path
// (dec_gdn_rec_split + dec_gdn_rec_norm) checked on cards without thread-block
// clusters, where dec_gdn_parity and gdn_seg_split_parity both return 77.
//
// What is asserted, and what is not.
//
// ASSERTED (these break when the guard, the row staging or the state update of
// the split kernel is wrong):
//   * prefix stability, bitwise: the rows a T-row run writes do not move when
//     the window grows, so a shorter window equals the long run's first T rows.
//   * a chain-shaped tree (parent[t] = t - 1) reproduces the sequential rows,
//     which is the shape the decode path hands the kernel. This is a *tolerance*
//     check (1e-5 relative), not a bitwise one - see the note on the offset.
//   * the norm's q8_1 rows (a.yq) equal native_quantize_q8_1 over the normed
//     output, so dec_gdn_rec_norm is checked for content, not only for survival.
//   * repeated runs are bitwise identical.
//
// NOT ASSERTED - and no test here can assert it on this hardware: a *uniform*
// error, i.e. a wrong constant or formula that shifts every row the same way.
// Prefix stability, chain equality and repeatability all still hold under such
// an error, and the independent reference the two parities compare against is
// dec_gdn_rec, a cluster kernel that refuses to run below sm_90. There is
// therefore no cross-check against an independently computed value on this
// card; this test bounds T-dependent and non-finite breakage, nothing else.
//
// Why the chain check needs a tolerance at all: the tree walk accumulates the
// decay in the log domain (__expf(gp - sm.part[0][u][0]), gdn_window.cu) while
// the sequential path exponentiates directly (__expf(gm[t])), so the prefix
// subtraction rounds differently. That shows up as a *constant* per-element
// offset - the same 3.34e-06 at y[1] for every T, not a growing sum error.
// 1e-5 sits ~17x above it. dec_gdn_parity allows 1e-3 for the same comparison;
// that is too wide here: an audit mutation that scaled the last row's output by
// 1.0001 slipped through 1e-3 unnoticed, and 1e-5 catches it.
//
// Exit 77 without a GPU. Exits 0 on PASS.
#include "dec_gdn_parity.hpp"

#include <cstring>
#include <limits>

namespace dec_gdn_split_parity_test {

using namespace dec_gdn_parity_test;

// The largest |got - ref| with the first index that reached it. A non-finite
// value on either side is reported as infinity and flagged: comparing NaN with
// > is always false, so a plain max() silently reports 0 and lets a kernel that
// emits NaN pass (this test did exactly that before the fix).
struct Diff {
    double worst = 0.0;
    size_t at = 0;
    double scale = 0.0;
    bool finite = true;
};

Diff diff_of(const std::vector<float>& got, const std::vector<float>& ref) {
    Diff d;
    for (size_t i = 0; i < got.size(); ++i) {
        const double r = (double) ref[i];
        d.scale = std::max(d.scale, std::fabs(r));
        if (!std::isfinite((double) got[i]) || !std::isfinite(r)) {
            d.finite = false;
            d.worst = std::numeric_limits<double>::infinity();
            d.at = i;
            return d;
        }
        const double delta = std::fabs((double) got[i] - r);
        if (delta > d.worst) { d.worst = delta; d.at = i; }
    }
    return d;
}

bool run(cudaStream_t s) {
    std::mt19937 rng(0xC0FFEE);
    constexpr int StorageW = 32;          // the kernel's largest window
    Layer L = make_layer(14, 23, 14, rng);

    const std::vector<float> qkv = randn((size_t) StorageW * C, 1.0f, rng);
    const std::vector<float> z = randn((size_t) StorageW * ZV, 1.0f, rng);
    const std::vector<float> x = randn((size_t) StorageW * N, 1.0f, rng);
    float* d_qkv = upload(qkv);
    float* d_z = upload(z);
    float* d_x = upload(x);

    auto fbuf = [&](size_t n) {
        float* p = nullptr;
        CK(cudaMalloc(&p, n * sizeof(float) + 64));
        CK(cudaMemset(p, 0xff, n * sizeof(float)));
        return p;
    };
    float* h = fbuf((size_t) StorageW * C);
    float* g = fbuf((size_t) StorageW * HV);
    float* b = fbuf((size_t) StorageW * HV);
    float* y = fbuf((size_t) StorageW * ZV);
    // (ZV / 32) q8_1 blocks of 36 bytes per row
    const size_t yq_row = (size_t) (ZV / 32) * 36;
    void* yq = nullptr;
    void* yq_ref = nullptr;
    CK(cudaMalloc(&yq, (size_t) StorageW * yq_row));
    CK(cudaMalloc(&yq_ref, (size_t) StorageW * yq_row));
    CK(cudaDeviceSynchronize());

    bool ok = true;

    auto rec = [&](int T, int32_t* tree) {
        DecRecArgs a = {};
        a.state = L.state;
        a.qkv = d_qkv;
        a.conv_w = L.conv_w;
        a.x = d_x;
        a.w_alpha = L.wa;
        a.w_beta = L.wb;
        a.dt = L.dt;
        a.ssm_a = L.ssm_a;
        a.z = d_z;
        a.gamma = L.gamma;
        a.h = h;
        a.gate = g;
        a.beta = b;
        a.y = y;
        a.o = y;              // the raw output in place: exercises a.o == a.y
        a.yq = yq;
        a.C = C;
        a.n_embd = N;
        a.h_k = HK;
        a.h_v = HV;
        a.eps = EPS;
        a.tree_parent = tree;
        dec_gdn_rec_split(a, T, s);
        dec_gdn_rec_norm(a, T, s);
    };

    // The norm's q8_1 rows must be the quantisation of the normed output. This is
    // what turns "the norm ran" into "the norm produced the right bytes".
    auto check_q8 = [&](const char* where, int T) {
        CK(cudaMemsetAsync(yq_ref, 0, (size_t) T * yq_row, s));
        native_quantize_q8_1(y, yq_ref, ZV, T, s);
        CK(cudaStreamSynchronize(s));
        std::vector<uint8_t> got((size_t) T * yq_row), want((size_t) T * yq_row);
        CK(cudaMemcpy(got.data(), yq, got.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(want.data(), yq_ref, want.size(), cudaMemcpyDeviceToHost));
        if (!std::equal(got.begin(), got.end(), want.begin())) {
            size_t at = 0;
            while (at < got.size() && got.at(at) == want.at(at)) ++at;
            std::printf("  %s T=%2d: yq differs at byte %zu (0x%02x vs 0x%02x)\n", where, T, at,
                        at < got.size() ? got.at(at) : 0, at < want.size() ? want.at(at) : 0);
            ok = false;
        }
    };

    // The long window is the reference; every shorter window must match its prefix.
    constexpr int W = kSegMaxT;
    rec(W, nullptr);
    CK(cudaStreamSynchronize(s));
    const std::vector<float> full = down(y, (size_t) W * ZV);
    std::printf("split window: W=%d rows, n_embd=%d, heads=%d/%d\n", W, N, HK, HK);

    const Diff full_diff = diff_of(full, full);
    if (!full_diff.finite) std::printf("  non-finite values in the full-window output\n");
    ok = ok && full_diff.finite;
    check_q8("full", W);

    for (int T = 1; T <= W; ++T) {
        rec(T, nullptr);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> part = down(y, (size_t) T * ZV);
        const Diff d = diff_of(part, full);
        if (!d.finite) {
            std::printf("  prefix T=%2d: non-finite output at y[%zu] (%.9g vs %.9g)\n",
                        T, d.at / ZV, part.at(d.at), full.at(d.at));
            ok = false;
        }
        if (!std::equal(part.begin(), part.end(), full.begin())) {
            std::printf("  prefix T=%2d differs at y[%zu]: %.9g vs %.9g (max |d| %.9g)\n",
                        T, d.at / ZV, part.at(d.at), full.at(d.at), d.worst);
            ok = false;
        }
        check_q8("prefix", T);
    }

    // A chain tree must reproduce the sequential rows.
    std::vector<int32_t> chain(W);
    chain[0] = -1;
    for (int t = 1; t < W; ++t) chain[t] = t - 1;
    int32_t* d_chain = nullptr;
    CK(cudaMalloc(&d_chain, chain.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_chain, chain.data(), chain.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int T = 2; T <= W; ++T) {
        rec(T, d_chain);
        CK(cudaStreamSynchronize(s));
        const std::vector<float> part = down(y, (size_t) T * ZV);
        const Diff d = diff_of(part, full);
        if (!d.finite) {
            std::printf("  chain tree T=%2d: non-finite output at y[%zu] (%.9g vs %.9g)\n",
                        T, d.at / ZV, part.at(d.at), full.at(d.at));
            ok = false;
            continue;
        }
        if (!std::equal(part.begin(), part.end(), full.begin())) {
            std::printf("  chain tree T=%2d: max |d| %.3g at y[%zu] (%.9g vs %.9g), scale %.3g\n",
                        T, d.worst, d.at / ZV, part.at(d.at), full.at(d.at), d.scale);
            // 1e-5, not the 1e-3 dec_gdn_parity uses: the offset this path really
            // shows is ~5.8e-7 relative, so 1e-5 keeps ~17x of headroom while still
            // catching a T-dependent error of 1e-4, which 1e-3 let through.
            ok = ok && d.worst <= 1e-5 * std::max(1.0, d.scale);
        }
        check_q8("chain", T);
    }

    // A repeat is bitwise identical.
    rec(W, nullptr);
    CK(cudaStreamSynchronize(s));
    const std::vector<float> again = down(y, (size_t) W * ZV);
    const Diff repeat = diff_of(again, full);
    if (!std::equal(again.begin(), again.end(), full.begin())) {
        std::printf("  a repeated run is not bitwise identical (max |d| %.3g at y[%zu])\n",
                    repeat.worst, repeat.at / ZV);
        ok = false;
    }

    CK(cudaFree(d_chain));
    CK(cudaFree(yq_ref));
    return ok;
}

}  // namespace dec_gdn_split_parity_test

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs == 0) return 77;
    cudaDeviceProp p = {};
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s: %d SMs, cc %d.%d\n", p.name, p.multiProcessorCount, p.major, p.minor);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const bool ok = dec_gdn_split_parity_test::run(s);
    std::printf("dec_gdn_split_parity: %s\n",
                ok ? "PASS (prefix-stable, chain-equal within 1e-5, q8 rows match, repeatable)"
                   : "FAIL");
    return ok ? 0 : 1;
}
