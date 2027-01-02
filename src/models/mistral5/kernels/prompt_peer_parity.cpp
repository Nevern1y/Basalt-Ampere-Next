// src/models/mistral5/kernels/prompt_peer_parity.cpp - GPU parity of the prompt pass's second-card kernels
// (prompt_split, prompt_partial, prompt_join in basalt/models/mistral5/kernels.hpp) at the model's routing geometry
// (512 experts, 10 slots, 768 latent values): against FP64 host references, a row's bits the same alone as in a chunk,
// and the two cards' joined rows against the normed sum of every pair, in FP64 and by latent_combine; one microbench line
// each at a 16,384-row chunk.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

constexpr int NE = 512, K = 10, W = 768;
int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

// The larger of two errors; one that is not finite stays, so a NaN fails the bound.
double worst(double max, double err) { return std::isfinite(err) ? std::max(max, err) : INFINITY; }

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

struct Case {
    int rows;
    std::vector<int32_t> ids;   // [rows][K]: distinct experts a row, some rows with no pair on the second card
    std::vector<float> rw, e;
    std::vector<uint8_t> map;
};

Case make(int rows, unsigned seed) {
    std::mt19937 g(seed);
    Case c{rows, std::vector<int32_t>((size_t) rows * K), std::vector<float>((size_t) rows * K),
           std::vector<float>((size_t) rows * K * W), std::vector<uint8_t>(NE)};
    for (int e = 0; e < NE; ++e) c.map[e] = (g() % 10) < 6;   // about 60% on the second card
    std::vector<int> all(NE);
    for (int e = 0; e < NE; ++e) all[e] = e;
    std::uniform_real_distribution<float> w(0.01f, 1.f), x(-4.f, 4.f);
    for (int r = 0; r < rows; ++r) {
        std::shuffle(all.begin(), all.end(), g);
        int j = 0;
        for (int e : all) {   // every 7th row only main-card experts
            if (r % 7 == 3 && c.map[e]) continue;
            c.ids[(size_t) r * K + j] = e;
            c.rw[(size_t) r * K + j] = (g() & 1) ? w(g) : -w(g);
            if (++j == K) break;
        }
    }
    for (float& v : c.e) v = x(g);
    return c;
}

void test(int rows) {
    const Case c = make(rows, 1234u + rows);
    const size_t P = (size_t) rows * K;
    int32_t *d_ids = dev(c.ids), *d_mine = dev(std::vector<int32_t>(P)), *d_theirs = dev(std::vector<int32_t>(P));
    uint8_t* d_map = dev(c.map);
    float *d_rw = dev(c.rw), *d_e = dev(c.e), *d_part = dev(std::vector<float>((size_t) rows * W));
    // split: exact
    prompt_split(d_ids, (int) P, d_map, d_mine, d_theirs, nullptr);
    const std::vector<int32_t> mine = host(d_mine, P), theirs = host(d_theirs, P);
    bool split_ok = true;
    for (size_t i = 0; i < P; ++i) {
        const bool p = c.map[c.ids[i]];
        split_ok &= mine[i] == (p ? -1 : c.ids[i]) && theirs[i] == (p ? c.ids[i] : -1);
    }
    expect(split_ok, "prompt_split");
    // partial: against FP64, and a row alone the same bits as in the chunk
    prompt_partial(d_e, d_theirs, d_rw, rows, K, W, d_part, nullptr);
    const std::vector<float> part = host(d_part, (size_t) rows * W);
    double max_abs = 0, max_rel = 0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < W; ++i) {
            double ref = 0, mag = 0;
            for (int j = 0; j < K; ++j)
                if (theirs[(size_t) r * K + j] >= 0) {
                    const double t = (double) c.rw[(size_t) r * K + j] * c.e[((size_t) r * K + j) * W + i];
                    ref += t, mag += std::fabs(t);
                }
            const double d = std::fabs(part[(size_t) r * W + i] - ref);
            max_abs = worst(max_abs, d);
            if (mag > 0) max_rel = worst(max_rel, d / mag);
        }
    expect(std::isfinite(max_abs) && max_rel < 2.0 * K * 6e-8, "prompt_partial vs FP64 (error over the terms' magnitudes)");
    bool alone_ok = true;
    for (int r : {0, rows / 2, rows - 1}) {
        float* one = nullptr;
        cudaMalloc(&one, (size_t) W * 4);
        prompt_partial(d_e + (size_t) r * K * W, d_theirs + (size_t) r * K, d_rw + (size_t) r * K, 1, K, W, one, nullptr);
        const std::vector<float> h = host(one, W);
        for (int i = 0; i < W; ++i) alone_ok &= h[i] == part[(size_t) r * W + i];
        cudaFree(one);
    }
    expect(alone_ok, "prompt_partial row alone bitwise");
    // join: both cards' partial rows, normed, against the FP64 norm of the sum over every pair, and a row alone the same bits
    constexpr float kEps = 1e-6f;
    std::vector<float> norm(W);
    for (int i = 0; i < W; ++i) norm[i] = 0.5f + (float) (i % 7) * 0.25f;
    float *d_own = dev(std::vector<float>((size_t) rows * W)), *d_norm = dev(norm);
    prompt_partial(d_e, d_mine, d_rw, rows, K, W, d_own, nullptr);
    const std::vector<float> own = host(d_own, (size_t) rows * W);
    prompt_join(d_own, d_part, rows, W, d_norm, kEps, nullptr);
    const std::vector<float> joined = host(d_own, (size_t) rows * W);
    float* d_whole = dev(std::vector<float>((size_t) rows * W));
    latent_combine(d_e, d_rw, rows, K, W, d_norm, kEps, d_whole, nullptr);
    const std::vector<float> whole = host(d_whole, (size_t) rows * W);
    cudaFree(d_whole);
    double j_abs = 0, j_rel = 0, w_abs = 0, w_rel = 0;   // against FP64, and against latent_combine
    std::vector<double> sum(W), mag(W);
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int i = 0; i < W; ++i) {
            sum[i] = mag[i] = 0;
            for (int j = 0; j < K; ++j) {
                const double t = (double) c.rw[(size_t) r * K + j] * c.e[((size_t) r * K + j) * W + i];
                sum[i] += t, mag[i] += std::fabs(t);
            }
            ss += sum[i] * sum[i];
        }
        const double inv = 1.0 / std::sqrt(ss / W + kEps);
        for (int i = 0; i < W; ++i) {
            const double got = joined[(size_t) r * W + i], d = std::fabs(got - sum[i] * inv * norm[i]);
            const double dw = std::fabs(got - whole[(size_t) r * W + i]), terms = mag[i] * inv * norm[i];
            j_abs = worst(j_abs, d), j_rel = worst(j_rel, d / terms);
            w_abs = worst(w_abs, dw), w_rel = worst(w_rel, dw / terms);
        }
    }
    constexpr double kUlps = 4.0 * K * 6e-8;
    expect(j_abs < kUlps * 2.0 * std::sqrt((double) K) && j_rel < kUlps, "prompt_join vs FP64");
    expect(w_abs < kUlps * 2.0 * std::sqrt((double) K) && w_rel < kUlps, "prompt_join vs latent_combine");
    alone_ok = true;
    for (int r : {0, rows / 2, rows - 1}) {
        float *a = dev(std::vector<float>(own.begin() + (size_t) r * W, own.begin() + (size_t) (r + 1) * W));
        prompt_join(a, d_part + (size_t) r * W, 1, W, d_norm, kEps, nullptr);
        const std::vector<float> h = host(a, W);
        for (int i = 0; i < W; ++i) alone_ok &= h[i] == joined[(size_t) r * W + i];
        cudaFree(a);
    }
    expect(alone_ok, "prompt_join row alone bitwise");
    std::printf("rows %5d: max abs, and over the terms' magnitudes: partial vs FP64 %.3g, %.3g; joined vs FP64 %.3g, %.3g; "
                "joined vs latent_combine %.3g, %.3g\n", rows, max_abs, max_rel, j_abs, j_rel, w_abs, w_rel);
    cudaFree(d_own), cudaFree(d_norm);
    for (void* p : {(void*) d_ids, (void*) d_mine, (void*) d_theirs, (void*) d_map, (void*) d_rw, (void*) d_e, (void*) d_part})
        cudaFree(p);
}

void bench() {
    const int rows = 16384;
    const Case c = make(rows, 99u);
    const size_t P = (size_t) rows * K;
    int32_t *d_ids = dev(c.ids), *d_mine = dev(std::vector<int32_t>(P)), *d_theirs = dev(std::vector<int32_t>(P));
    uint8_t* d_map = dev(c.map);
    float *d_rw = dev(c.rw), *d_e = dev(c.e), *d_part = dev(std::vector<float>((size_t) rows * W));
    prompt_split(d_ids, (int) P, d_map, d_mine, d_theirs, nullptr);
    const auto time = [&](const char* name, double bytes, auto&& f) {
        f();
        cudaDeviceSynchronize();
        const int n = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) f();
        cudaDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        std::printf("bench %-14s %8.1f us  %7.1f GB/s (%.0f MB moved)\n", name, us, bytes / us / 1e3, bytes / 1e6);
    };
    const std::vector<int32_t> theirs = host(d_theirs, P);
    double pairs = 0;
    for (int32_t v : theirs) pairs += v >= 0;
    time("prompt_split", (double) P * 9 + NE, [&] { prompt_split(d_ids, (int) P, d_map, d_mine, d_theirs, nullptr); });
    time("prompt_partial", pairs * W * 4 + (double) rows * W * 4 + P * 8,
         [&] { prompt_partial(d_e, d_theirs, d_rw, rows, K, W, d_part, nullptr); });
    float *d_own = dev(std::vector<float>((size_t) rows * W)), *d_norm = dev(std::vector<float>(W, 1.f));
    time("prompt_join", 3.0 * rows * W * 4, [&] { prompt_join(d_own, d_part, rows, W, d_norm, 1e-6f, nullptr); });
    cudaFree(d_own), cudaFree(d_norm);
    for (void* p : {(void*) d_ids, (void*) d_mine, (void*) d_theirs, (void*) d_map, (void*) d_rw, (void*) d_e, (void*) d_part})
        cudaFree(p);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    for (int rows : {1, 63, 64, 65, 1000, 4096, 4097}) test(rows);
    bench();
    if (cudaGetLastError() != cudaSuccess) ++g_fail;
    std::printf(g_fail ? "%d failed\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
