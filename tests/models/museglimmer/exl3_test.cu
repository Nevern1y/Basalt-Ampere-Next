#include "basalt/models/museglimmer/exl3.hpp"
#include "basalt/kernels/dense_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;
#define CHECK(call) do { if (auto err = (call); err != cudaSuccess) { std::printf("%s failed: %s\n", #call, cudaGetErrorString(err)); return false; } } while (0)

static void transform(double* v, int width) {
    for (int i = 0; i < width; i += 128) {
        for (int step = 1; step < 128; step *= 2) {
            for (int j = 0; j < 128; ++j) if (!(j & step)) {
                const double a = v[i+j], b = v[i+j+step];
                v[i+j] = a+b;
                v[i+j+step] = a-b;
            }
        }
        for (int j = 0; j < 128; ++j) v[i+j] /= std::sqrt(128.);
    }
}

// Decode the circular bitstream one bit at a time, independently of the GPU window helpers.
static bool trial(int rate, int k, int n) {
    constexpr int tokens = 256;
    const int stride = n + 4, padded = mg::exl3_padded(n);
    const size_t bytes = mg::exl3_bytes(160 + rate, k, n);
    std::mt19937 rng(rate);
    std::vector<uint32_t> weights(bytes / 4);
    for (auto& i : weights) i = rng();
    auto* a = reinterpret_cast<half*>(weights.data() + k * padded * rate / 64);
    auto* b = a + k;
    for (int i = 0; i < k + padded; ++i) a[i] = __float2half(float(int(rng() % 101) - 50) / (i < k ? 2048.f : 48.f));
    std::vector<float> input(tokens * k);
    std::vector<__nv_bfloat16> bf(input.size());
    for (int i = 0; i < k; ++i) input[i] = float(int(rng() % 127) - 63) / 32.f;
    for (int i = 0; i < tokens * k; ++i) {
        input[i] = (i / k == 0 || i / k == 7 || i / k == 16 || i / k == 31 || i / k == 63 || i / k == 64 || i / k == 129 || i / k == 224 || i / k == 255) ? input[i % k] : 0.f;
        bf[i] = __float2bfloat16(input[i]);
    }
    std::vector<double> x(k), y(padded, 0);
    for (int i = 0; i < k; ++i) x[i] = double(input[i]) * __half2float(a[i]);
    transform(x.data(), k);
    std::vector<double> y8(padded, 0), x8(k);
    double max_x = 0.0;
    for (const double f : x) max_x = std::max(max_x, std::abs(f));
    const double factor = max_x > 0 ? max_x / 127.0 : 1.;
    for (int i = 0; i < k; ++i) x8[i] = std::nearbyint(x[i] / factor);
    for (int it = 0; it < k / 16; ++it) for (int ot = 0; ot < padded / 16; ++ot) {
        const uint32_t* w = weights.data() + (it * padded / 16 + ot) * rate * 4;
        uint32_t state = w[rate*4-1] & 65535;
        int pos = 0;
        for (int t = 0; t < 256; ++t) {
            for (int j = 0; j < (rate + (t & 1)) / 2; ++j, ++pos)
                state = (state * 2 + ((w[pos/32] >> (31-pos%32)) & 1u)) & 65535;
            const uint32_t h = state * 0x83dcd12du;
            const int s = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24);
            const float m = __half2float(__float2half((1024.f + s) * 0x1.bb8p-8f - 0x1.4c4p+3f));
            const int row = it*16 + 2*((t/8)%4) + (t&1) + 4*(t&2);
            const int col = ot*16 + t/32 + 2*(t&4);
            y[col] += m*x[row];
            y8[col] += ((s >> 2) - 127) * x8[row];
        }
    }
    transform(y8.data(), padded);
    for (int j = 0; j < n; ++j) y8[j] *= factor * double(4.f * 0x1.bb8p-8f) * __half2float(b[j]);
    transform(y.data(), padded);
    for (int i = 0; i < n; ++i) y[i] *= __half2float(b[i]);
    void *dw, *dx, *ds;
    float* dy;
    CHECK(cudaMalloc(&dw, bytes));
    CHECK(cudaMalloc(&dx, input.size() * 4));
    CHECK(cudaMalloc(&ds, tokens*(k*2 + 4*(padded-n))));
    CHECK(cudaMalloc(&dy, tokens*stride*4));
    CHECK(cudaMemcpy(dw, weights.data(), bytes, cudaMemcpyHostToDevice));
    {
        const size_t payload = size_t(k) * padded * rate / 16;
        void* staged;
        CHECK(cudaMalloc(&staged, payload));
        mg::exl3_pair_tiles(160 + rate, dw, staged, k, n, nullptr);
        std::vector<uint32_t> paired(payload / 4), striped(payload / 4);
        CHECK(cudaMemcpy(paired.data(), staged, payload, cudaMemcpyDeviceToHost));
        for (int lanes : {1, 5}) {
            CHECK(cudaMemcpy(dw, weights.data(), bytes, cudaMemcpyHostToDevice));
            const size_t temp = size_t(k / 16) * (padded / 32) * 8 * lanes;
            mg::exl3_reorder_bounded(160 + rate, dw, k, n, staged, temp, nullptr);
            CHECK(cudaMemcpy(striped.data(), dw, payload, cudaMemcpyDeviceToHost));
            if (striped != paired) return false;
        }
        CHECK(cudaFree(staged));
    }
    std::vector<float> z(tokens*stride);
    if (n == padded && (k == 256 || k == 4096 || k == 6656 || k == 19968)) {
        CHECK(cudaMemcpy(dx, bf.data(), input.size() * 2, cudaMemcpyHostToDevice));
        std::vector<float> baseline;
        double max_abs = 0., max_ref = 0.;
        for (int r : {1, 7, 8, 9, 15, 16}) {
            mg::exl3_draft_product(160 + rate, dw, dx, dy, r, k, n, ds, nullptr);
            CHECK(cudaMemcpy(z.data(), dy, n * r * sizeof(float), cudaMemcpyDeviceToHost));
            if (baseline.empty()) baseline.assign(z.begin(), z.begin() + n);
            for (int i = 0; i < n * r; ++i) {
                const int m = i / n, j = i % n;
                const double expected = (m == 0 || m == 7) ? y8[j] : 0.;
                if (z[i] != ((m == 0 || m == 7) ? baseline[j] : 0.f)) return false;
                max_ref = std::max(max_ref, std::abs(expected));
                max_abs = std::max(max_abs, std::abs(z[i] - expected));
            }
        }
        std::printf("draft INT8 bits %.1f K=%d N=%d max abs %.7g / max ref %.7g = %.7g\n",
                    rate * 0.5, k, n, max_abs, max_ref, max_abs / max_ref);
        if (max_abs > 0.001 * max_ref + 0.00001) return false;
    }
    std::vector<float> first;
    double worst = 0, scale = 0;
    for (bool use_bf : {false,true}) for (int r : {1,8,16,17,32,64,65}) {
        if (use_bf) { CHECK(cudaMemcpy(dx, bf.data(), input.size()*2, cudaMemcpyHostToDevice)); }
        else { CHECK(cudaMemcpy(dx, input.data(), input.size()*4, cudaMemcpyHostToDevice)); }
        CHECK(cudaMemset(dy, 0, z.size()*4));
        mg::exl3_dense(160+rate, dw, dx, use_bf, dy, stride, r, k, n, ds, nullptr);
        CHECK(cudaMemcpy(z.data(), dy, z.size()*4, cudaMemcpyDeviceToHost));
        // Exercise both independently allocated ranges, including an
        // all-staged trellis with only the scale vectors resident.
        for (int split : {32, padded}) {
            const size_t offset = size_t(split) * k * rate / 16;
            void *prefix, *suffix;
            CHECK(cudaMalloc(&prefix, offset));
            CHECK(cudaMalloc(&suffix, bytes - offset));
            CHECK(cudaMemcpy(prefix, dw, offset, cudaMemcpyDeviceToDevice));
            CHECK(cudaMemcpy(suffix, static_cast<const unsigned char*>(dw) + offset, bytes - offset, cudaMemcpyDeviceToDevice));
            CHECK(cudaMemset(dy, 0, z.size()*4));
            mg::exl3_dense(160 + rate, prefix, dx, use_bf, dy, stride, r, k, n, ds, nullptr, 1.f, 0.f, {suffix, split});
            std::vector<float> split_result(z.size());
            CHECK(cudaMemcpy(split_result.data(), dy, z.size()*4, cudaMemcpyDeviceToHost));
            CHECK(cudaFree(prefix));
            CHECK(cudaFree(suffix));
            if (split_result != z) return false;
        }
        if (first.empty()) first.assign(z.begin(), z.begin()+n);
        for (int j = 0; j < tokens; ++j) for (int i = 0; i < stride; ++i) {
            const bool active = j < r && (j == 0 || j == 7 || j == 16 || j == 31 || j == 63 || j == 64) && i < n;
            const float got = z[j*stride+i];
            if (!std::isfinite(got) || got != (active ? first[i] : 0.f)) return false;
            if (active) {
                worst = std::max(worst, std::abs(y[i]-got));
                scale = std::max(scale, std::abs(y[i]));
            }
        }
    }
    // Empty draft windows must neither launch a zero grid nor overwrite the prior output.
    mg::exl3_dense(160 + rate, dw, dx, true, dy, stride, 1, k, n, ds, nullptr, 1.25f, 2.f);
    mg::exl3_draft_product(160 + rate, dw, dx, dy, 0, k, n, ds, nullptr);
    CHECK(cudaMemcpy(z.data(), dy, stride * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(z[i]) || std::abs(z[i] - 2.f * std::tanh(first[i] * 0.625f)) > 2e-6f) return false;
    CHECK(cudaFree(dw)); CHECK(cudaFree(dx)); CHECK(cudaFree(ds)); CHECK(cudaFree(dy));
    std::printf("EXL3 %g bpw %dx%d max abs %.7g / max ref %.7g = %.7g\n", rate*0.5, k, n, worst, scale, worst / scale);
    return scale > 0 && worst / scale < 0.001;
}
// Compare the grouped kernels to independent calls with different input and
// output scales. Include partial final rows and two narrower KV projections.
static bool group_trial(std::array<int, 4> rate, int k, int q, int kv) {
    constexpr int max_t = 16;
    const int width = 2 * q + 2 * kv, count = kv ? 4 : 2;
    std::mt19937 rand(142 + rate[0]);
    void* weight[4];
    mg::Exl3Projection proj[4];
    for (int j = 0; j < count; ++j) {
        const int n = j < 2 ? q : kv;
        const size_t bytes = mg::exl3_bytes(160 + rate[j], k, n);
        std::vector<uint32_t> data(bytes / 4);
        for (auto& i : data) i = rand();
        auto* scale = reinterpret_cast<half*>(data.data() + size_t(k) * n * rate[j] / 64);
        for (int i = 0; i < k + n; ++i) scale[i] = __float2half(float(rand() % 128 + 1) / (i < k ? 2048.f : 96.f));
        CHECK(cudaMalloc(&weight[j], bytes));
        proj[j] = {160 + rate[j], weight[j]};
        CHECK(cudaMemcpy(weight[j], data.data(), bytes, cudaMemcpyHostToDevice));
    }
    std::vector<__nv_bfloat16> input(max_t * k);
    for (auto& v : input) v = __float2bfloat16(float(int(rand() % 257) - 128) / 64.f);
    // The first row must also be identical in the second MMA token group.
    std::copy_n(input.begin(), k, input.begin() + 8 * k);
    std::vector<uint32_t> first_qgkv, first_swiglu;
    __nv_bfloat16 *x, *h, *ref;
    float *out, *one, *work;
    CHECK(cudaMalloc(&x, input.size() * 2));
    CHECK(cudaMemcpy(x, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&h, max_t * q * 2));
    CHECK(cudaMalloc(&ref, max_t * q * 2));
    CHECK(cudaMalloc(&one, max_t * width * 4));
    CHECK(cudaMalloc(&out, max_t * width * 4));
    // QGKV needs four half inputs, SwiGLU two float outputs plus two half inputs.
    CHECK(cudaMalloc(&work, max_t * std::max(2 * k, 2 * q + k) * sizeof(float)));
    for (int t : {1, 7, 8, 9, 15, 16}) {
        int base = 0;
        for (int j = 0; j < count; ++j) {
            const int n = j < 2 ? q : kv;
            mg::exl3_dense(proj[j].type, weight[j], x, true, one + base, n, t, k, n, work, nullptr);
            base += n * t;
        }
        std::vector<uint32_t> have(t * width), want(t * width);
        if (kv) {
            mg::exl3_qgkv(proj[0], proj[1], proj[2], proj[3], x, out, t, k, q, kv, work, nullptr);
            CHECK(cudaMemcpy(have.data(), out, have.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(want.data(), one, want.size() * 4, cudaMemcpyDeviceToHost));
            if (have != want) {
                std::printf("QGKV mismatch at rates %d/%d/%d/%d, tokens %d\n", rate[0], rate[1], rate[2], rate[3], t);
                return false;
            }
            if (t == 1) first_qgkv = have;
            for (int j = 0, offset = 0; j < count; ++j) {
                const int n = j < 2 ? q : kv;
                for (int row = 0; row < t; row += 8)
                    if (!std::equal(first_qgkv.begin() + offset, first_qgkv.begin() + offset + n,
                                    have.begin() + offset * t + row * n)) return false;
                offset += n;
            }
        }
        basalt::kernels::swiglu_bf16(one, one + t * q, ref, t, q, q, nullptr);
        mg::exl3_swiglu(proj[0], proj[1], x, h, t, k, q, work, nullptr);
        have.resize(t * q / 2);
        want.resize(have.size());
        CHECK(cudaMemcpy(have.data(), h, have.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(want.data(), ref, want.size() * 4, cudaMemcpyDeviceToHost));
        if (have != want) {
            std::printf("SwiGLU mismatch at rates %d/%d, tokens %d\n", rate[0], rate[1], t);
            return false;
        }
        if (t == 1) first_swiglu = have;
        for (int row = 0; row < t; row += 8)
            if (!std::equal(first_swiglu.begin(), first_swiglu.end(), have.begin() + row * q / 2)) return false;
        if (k == 6656 && rate[0] == rate[1]) {
            // Check both draft matrices against separate calls.
            for (int j = 0; j < 2; ++j)
                mg::exl3_draft_product(proj[j].type, weight[j], x, one + j * t * q, t, k, q, work, nullptr);
            basalt::kernels::swiglu_bf16(one, one + t * q, ref, t, q, q, nullptr);
            mg::exl3_draft_product(proj[0].type, weight[0], x, out, t, k, q, work, nullptr, weight[1], h);
            CHECK(cudaMemcpy(have.data(), h, have.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(want.data(), ref, want.size() * 4, cudaMemcpyDeviceToHost));
            if (have != want) return false;
        }
    }
    for (int j = 0; j < count; ++j) CHECK(cudaFree(weight[j]));
    CHECK(cudaFree(x)); CHECK(cudaFree(h)); CHECK(cudaFree(ref));
    CHECK(cudaFree(out)); CHECK(cudaFree(one)); CHECK(cudaFree(work));
    return true;
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int rate = 3; rate <= 8; ++rate)
        if (!group_trial({rate, rate, rate, rate}, rate == 4 ? 6656 : 512, 384, 128) ||
            !trial(rate, rate == 4 ? 6656 : 256, rate == 8 ? 192 : 256)) return 1;
    constexpr std::array<int, 4> attention[] = {{3, 3, 3, 6}, {3, 3, 4, 6}, {3, 3, 4, 7}, {4, 4, 5, 8}, {4, 4, 6, 8}};
    for (auto rates : attention)
        if (!group_trial(rates, 6656, 4096, 256)) return 1;
    for (int up : {4, 5})
        if (!group_trial({3, up}, 6656, 19968, 0)) return 1;
    // Distinct Q and gate rates and a K that requires two-tile loads.
    if (!group_trial({4, 3, 8, 5}, 384, 384, 128)) return 1;
    if (!trial(3, 19968, 256) || !trial(6, 4096, 256) || !trial(8, 6656, 256)) return 1;
    if (!trial(5, 6656, 384) || !trial(7, 6656, 256)) return 1;
    if (!trial(3, 384, 128) || !trial(8, 128, 192)) return 1;
    return 0;
}
