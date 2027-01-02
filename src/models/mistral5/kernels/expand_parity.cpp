// mxfp8_to_bf16 against the CPU decoder bit for bit, and the prompt path's dense products below sm_89 (prefill/dense_f16):
// the scaled weights against the CPU decoder, the product against FP64 and the MXFP8 product, and a row's independence of the
// rows beside it.  --bench adds the rates.
#include "basalt/artifact/dequant.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/dense_f16.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mk = basalt::models::mistral5;
namespace mx = basalt::prefill::mxfp8;
namespace d16 = basalt::prefill::dense16;

#define CK(e)                                                                              \
    do {                                                                                   \
        if ((e) != cudaSuccess) { std::printf("CUDA error at line %d\n", __LINE__); std::exit(1); } \
    } while (0)

namespace {

template <class F>
double median_s(F f) {
    for (int i = 0; i < 20; ++i) f();
    CK(cudaDeviceSynchronize());
    std::vector<double> t;
    for (int i = 0; i < 7; ++i) {
        const auto a = std::chrono::steady_clock::now();
        f();
        CK(cudaDeviceSynchronize());
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[3];
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    std::mt19937 rng(0);
    std::normal_distribution<float> nd;
    int fails = 0;

    {   // every code byte and every scale byte, then random blocks
        const int blocks = 4096;
        std::vector<uint8_t> w((size_t) blocks * 132);
        for (auto& v : w) v = (uint8_t) rng();
        for (int b = 0; b < 256; ++b) {
            for (int i = 0; i < 128; ++i) w[(size_t) b * 132 + 4 + i] = (uint8_t) (i + (b % 2) * 128);
            for (int s = 0; s < 4; ++s) w[(size_t) (b + 256) * 132 + s] = (uint8_t) b;
        }
        uint8_t* dw;
        uint16_t* dy;
        CK(cudaMalloc(&dw, w.size()));
        CK(cudaMalloc(&dy, (size_t) blocks * 256));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        mk::mxfp8_to_bf16(dw, dy, blocks, nullptr);
        std::vector<uint16_t> y((size_t) blocks * 128);
        CK(cudaMemcpy(y.data(), dy, y.size() * 2, cudaMemcpyDeviceToHost));
        long bad = 0;
        for (int b = 0; b < blocks; ++b) {
            float ref[128];
            basalt::dequantize_mxfp8(w.data() + (size_t) b * 132, ref);
            for (int i = 0; i < 128; ++i) {
                const __nv_bfloat16 h = __float2bfloat16(ref[i]);
                uint16_t r;
                std::memcpy(&r, &h, 2);
                bad += r != y[(size_t) b * 128 + i];
            }
        }
        std::printf("expansion against the CPU decoder: %ld of %d values differ\n", bad, blocks * 128);
        fails += bad != 0;
        cudaFree(dw);
        cudaFree(dy);
    }
    {   // scale_weights: every code under scales up to 2^8 apart in a row, a row count that is no whole tile
        const int rows = 257, cols = 384, gpr = cols / 128;
        std::vector<uint8_t> w((size_t) rows * gpr * 132);
        for (int b = 0; b < rows * gpr; ++b) {
            for (int q = 0; q < 4; ++q) w[(size_t) b * 132 + q] = (uint8_t) (20 + b % 200 + rng() % 9);
            for (int i = 0; i < 128; ++i) {
                const uint8_t c = (uint8_t) (b % 2 ? rng() : i + (b % 4) / 2 * 128);
                w[(size_t) b * 132 + 4 + i] = (c & 127) == 127 ? 0 : c;   // no NaN code
            }
        }
        for (int i = 0; i < gpr * 132; ++i) w[i] = i % 132 < 4 ? 127 : 0;   // a row of zeros
        uint8_t* dw;
        uint16_t* dh;
        float* ds;
        CK(cudaMalloc(&dw, w.size()));
        CK(cudaMalloc(&dh, (size_t) rows * cols * 2));
        CK(cudaMalloc(&ds, (size_t) rows * 4));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        d16::scale_weights(dw, rows, cols, dh, ds, nullptr);
        std::vector<uint16_t> y((size_t) rows * cols);
        std::vector<float> sc(rows);
        CK(cudaMemcpy(y.data(), dh, y.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sc.data(), ds, sc.size() * 4, cudaMemcpyDeviceToHost));
        long bad = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<float> ref(cols);
            float top = 0;
            for (int g = 0; g < gpr; ++g) basalt::dequantize_mxfp8(w.data() + ((size_t) r * gpr + g) * 132, ref.data() + g * 128);
            for (const float v : ref) top = std::max(top, std::fabs(v));
            int e = 0;
            std::frexp(top, &e);
            bad += sc[r] != std::ldexp(1.0f, std::max(e, -120));
            for (int i = 0; i < cols; ++i) {
                const __half h = __float2half(ref[i] / sc[r]);
                bad += std::memcmp(&h, &y[(size_t) r * cols + i], 2) != 0;
            }
        }
        std::printf("scale_weights against the CPU decoder: %ld of %d values differ\n", bad, rows * cols);
        fails += bad != 0;
        cudaFree(dw);
        cudaFree(dh);
        cudaFree(ds);
    }

    // the dense shapes of the model's prompt path: [n][K], K a multiple of 128
    const int shapes[][2] = {{18432, 3072}, {4096, 3072}, {3072, 12288}, {512, 3072}};
    for (const auto& s : shapes) {
        const int n = s[0], K = s[1], rows = 2048, blocks = K / 128, check = 4;
        std::vector<uint8_t> w((size_t) n * blocks * 132);
        std::vector<float> wf((size_t) n * K), x((size_t) rows * K);
        for (int r = 0; r < n; ++r)
            for (int b = 0; b < blocks; ++b) {
                uint8_t* p = w.data() + ((size_t) r * blocks + b) * 132;
                for (int q = 0; q < 4; ++q) p[q] = (uint8_t) (123 + rng() % 4);
                for (int i = 0; i < 128; ++i) {
                    const __nv_fp8_e4m3 c(std::min(4.0f, std::max(-4.0f, nd(rng))));
                    std::memcpy(p + 4 + i, &c, 1);
                }
                basalt::dequantize_mxfp8(p, wf.data() + (size_t) r * K + b * 128);
            }
        for (float& v : x) v = nd(rng);
        uint8_t* dw;
        float *dx, *dy, *sw, *sx;
        uint16_t *hw, *hx;
        void* act;
        int32_t *bounds, *blk;
        const int32_t b2[2] = {0, rows};
        CK(cudaMalloc(&dw, w.size()));
        CK(cudaMalloc(&dx, x.size() * 4));
        CK(cudaMalloc(&dy, (size_t) rows * n * 4));
        CK(cudaMalloc(&hw, (size_t) n * K * 2));
        CK(cudaMalloc(&sw, (size_t) n * 4));
        CK(cudaMalloc(&sx, (size_t) rows * 4));
        CK(cudaMalloc(&hx, x.size() * 2));
        CK(cudaMalloc(&act, mx::act_bytes(rows, K)));
        CK(cudaMalloc(&bounds, 8));
        CK(cudaMalloc(&blk, 8));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(bounds, b2, 8, cudaMemcpyHostToDevice));
        std::vector<double> ref((size_t) check * n);
        for (int r = 0; r < check; ++r)
            for (int c = 0; c < n; ++c) {
                double a = 0;
                for (int i = 0; i < K; ++i) a += (double) x[(size_t) r * K + i] * wf[(size_t) c * K + i];
                ref[(size_t) r * n + c] = a;
            }
        std::vector<float> y((size_t) check * n), y1((size_t) check * n);
        const auto errors = [&](const char* what) {
            double num = 0, den = 0, abs = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = y[i] - ref[i];
                num += d * d, den += ref[i] * ref[i], abs = std::max(abs, std::fabs(d));
            }
            std::printf("  %-28s max abs %.3e  rel %.3e\n", what, abs, std::sqrt(num / den));
            return std::sqrt(num / den);
        };
        std::printf("%d x %d, %d rows, against FP64:\n", n, K, rows);

        mx::plan_blocks(bounds, 1, blk, nullptr);
        mx::Product p;
        p.base = dw, p.w_rows = n, p.w_cols = K, p.n = 1, p.act = act, p.act_rows = rows;
        p.bounds = bounds, p.blk_off = blk, p.blocks = mx::max_blocks(rows, 1), p.dst = dy, p.ld_dst = n;
        double old_err = -1;
#if BASALT_CUDA_CC < 89
        mx::quantize_tokens(dx, rows, K, K, act, nullptr);
        mx::run(p, nullptr);
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        old_err = errors("MXFP8 product (replaced)");
#endif
        const auto scale = [&] { d16::scale_weights(dw, n, K, hw, sw, nullptr); };
        const auto product = [&](int first, int count) {
            d16::product(hw, sw, n, K, hx + (size_t) first * K, sx + first, count, dy, n, nullptr);
        };
        scale();
        d16::scale_rows(dx, rows, K, hx, sx, nullptr);
        product(0, rows);
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        const double err = errors("FP16 rows and sums");
        fails += !(err < 5e-3) || (old_err >= 0 && !(err <= old_err));

        // a row alone, and the same rows as the tail of a shorter launch
        long differ = 0;
        double worst = 0;
        const auto against = [&](int first, int count) {
            product(first, count);
            const int m = std::min(count, check - first);
            CK(cudaMemcpy(y1.data(), dy, (size_t) m * n * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < (size_t) m * n; ++i) {
                const float was = y[(size_t) first * n + i];
                differ += std::memcmp(&was, &y1[i], 4) != 0;
                worst = std::max(worst, std::fabs((double) was - y1[i]));
            }
        };
        for (int r = 0; r < check; ++r) against(r, 1);
        against(1, 33);
        against(0, 1000);
        std::printf("  rows alone or in shorter launches: %ld values differ, max abs %.3e\n", differ, worst);
        fails += differ != 0;

        if (bench) {
            const double te = median_s(scale), tg = median_s([&] { product(0, rows); });
            std::printf("  scale %.0f us, %.0f GB/s read + written; product %.0f us, %.1f TMAC/s\n", te * 1e6,
                        (double) n * blocks * (132 + 256) / te / 1e9, tg * 1e6, 1.0 * rows * n * K / tg / 1e12);
        }
        cudaFree(dw), cudaFree(dx), cudaFree(dy), cudaFree(hw), cudaFree(hx), cudaFree(sw), cudaFree(sx),
            cudaFree(act), cudaFree(bounds), cudaFree(blk);
    }
    std::printf(fails ? "FAIL\n" : "PASS\n");
    return fails ? 1 : 0;
}
