// Compare native projection stores and the GDN closing norm to the two-pass results.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, sizeof(T) * n)); }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        check(cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    std::vector<T> read(size_t n) {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, sizeof(T) * n, cudaMemcpyDeviceToHost));
        return v;
    }
};
uint16_t bf(float f) {
    const auto b = std::bit_cast<uint32_t>(f);
    return uint16_t((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}
uint16_t half_bits(float f) { return std::bit_cast<uint16_t>(__float2half_rn(f)); }
std::mt19937 rng(1512);
float sample() { return (int(rng() % 2001) - 1000) * .001f; }

float from_bf(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
float from_half(uint16_t x) { return __half2float(std::bit_cast<__half>(x)); }

// One Q6_K block has two 128-element halves. Each scale covers 16 values.
double cpu_weight(const unsigned char* block, int i) {
    const int half_idx = i / 128, lane = i % 32, pair = (i / 32) % 4;
    const int lo = (block[64 * half_idx + lane + 32 * (pair % 2)] >> (4 * (pair / 2))) & 15;
    const int hi = (block[128 + 32 * half_idx + lane] >> (2 * pair)) & 3;
    const auto scale = std::bit_cast<int8_t>(block[192 + i / 16]);
    const float d = from_half(uint16_t(block[208] | (block[209] << 8)));
    return from_half(half_bits(d * scale * (lo + 16 * hi - 32)));
}

struct Errors {
    double absolute = 0, relative = 0;
    void add(double got, double ref) {
        const auto err = std::abs(got - ref);
        absolute = std::max(absolute, err);
        if (ref != 0)
            relative = std::max(relative, err / std::abs(ref));
    }
};

template <class F> double elapsed_us(F call) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    call();
    check(cudaEventRecord(start));
    constexpr int iterations = 12;
    for (int i = 0; i < iterations; i++)
        call();
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop));
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
    return ms * 1000. / iterations;
}
bool projection(int k, int n, bool bench) {
    constexpr int t = 257;
    const int ld = n + 8;
    std::vector<uint16_t> x(t * k);
    for (auto& el : x)
        el = half_bits(sample());
    std::vector<unsigned char> w(size_t(k / 256) * n * 210);
    for (auto& v : w)
        v = (unsigned char)rng();
    for (size_t j = 208; j < w.size(); j += 210) {
        const auto h = half_bits(.00001f * sample());
        w[j] = (unsigned char)h;
        w[j + 1] = (unsigned char)(h >> 8);
    }
    Buffer<uint16_t> dx(x), y(t * ld);
    Buffer<unsigned char> dw(w);
    Buffer<float> fp(t * n);
    basalt::prefill::Gemm g;
    std::string error;
    if (!g.init(nullptr, int64_t(k) * n, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }
    g.bind_native(fp.p, t * n);
    g.native(dx.p, 14, dw.p, fp.p, t, n, k);
    const auto expected = fp.read(t * n);
    int bad = 0;
    Errors cpu, prior;
    std::vector<uint16_t> full;
    for (int len : {t, 17, 1}) {
        check(cudaMemset(y.p, 0x55, t * ld * 2));
        g.native_bf16(dx.p, 14, dw.p, y.p, len, n, k, ld);
        const auto v = y.read(t * ld);
        if (len == t)
            full = v;
        for (int i = 0; i < t; ++i)
            for (int j = 0; j < ld; ++j)
                bad += v[i * ld + j] != (i < len && j < n ? bf(expected[i * n + j]) : 0x5555);
    }
    // Move the last row to slot zero to check position as well as batch width.
    g.native_bf16(dx.p + (t - 1) * k, 14, dw.p, y.p, 1, n, k, ld);
    auto single = y.read(n);
    for (int j = 0; j < n; ++j)
        bad += single[j] != full[(t - 1) * ld + j];
    for (int i = 0; i < t; ++i)
        for (int j = 0; j < n; ++j) {
            double got = from_bf(full[i * ld + j]);
            bad += !std::isfinite(got);
            prior.add(got, from_bf(bf(expected[i * n + j])));
            if ((i == 0 || i == 16 || i == 127 || i == 128 || i == t - 1) && (j % 31 == 0 || j == n - 1)) {
                double dot = 0;
                for (int col = 0; col < k; ++col) {
                    const auto* block = w.data() + ((j * k + col) / 256) * 210;
                    dot += from_half(x[i * k + col]) * cpu_weight(block, col % 256);
                }
                cpu.add(got, dot);
            }
        }
    std::printf("Q6_K K=%d N=%d mismatches=%d prior abs/rel %.6g/%.6g sampled FP64 abs/rel %.6g/%.6g\n", k, n, bad, prior.absolute,
                prior.relative, cpu.absolute, cpu.relative);
    if (bench) {
        const double us = elapsed_us([&] { g.native_bf16(dx.p, 14, dw.p, y.p, t, n, k, ld); });
        std::printf("projection including dequant %.2f us %.2f TFLOP/s\n", us, 2. * t * n * k / (us * 1.e6));
    }
    return bad == 0 && cpu.absolute < .01;
}

bool norm(int hv, bool bench) {
    namespace k = basalt::kernels;
    const int t = 33, c = 4096 + hv * 128, v = hv * 128;
    std::vector<uint16_t> x(t * c), z(t * v);
    for (auto& el : x)
        el = bf(sample());
    for (auto& el : z)
        el = bf(sample());
    std::vector<float> g(128, 1.f);
    g[0] = 1.e7f;
    Buffer<uint16_t> q(x), dz(z), y(t * v), out(t * v);
    Buffer<float> s(128 * v), hist(3 * c), cw(std::vector<float>(4 * c, .25f)), gamma(g);
    Buffer<float> gate(std::vector<float>(t * hv, -.1f)), beta(std::vector<float>(t * hv, .6f));
    Buffer<unsigned char> work(k::gdn_work_bytes(t, hv));
    auto reset = [&] {
        check(cudaMemset(s.p, 0, 128 * v * 4));
        check(cudaMemset(hist.p, 0, 3 * c * 4));
    };
    reset();
    k::gdn_recurrence_bf16(s.p, hist.p, q.p, cw.p, gate.p, beta.p, dz.p, gamma.p, 1.e-6f, work.p, y.p, t, nullptr, k::GdnGate::Silu,
                           nullptr, nullptr, out.p, nullptr, hv);
    const auto ref = out.read(t * v);
    reset();
    k::gdn_recurrence_bf16_to_f16(s.p, hist.p, q.p, cw.p, gate.p, beta.p, dz.p, gamma.p, 1.e-6f, work.p, y.p, out.p, t, nullptr,
                                  k::GdnGate::Silu, hv);
    const auto val = out.read(t * v);
    const auto pre = y.read(t * v);
    Errors cpu, prior;
    int bad = 0, saturated = 0;
    for (int i = 0; i < t * v; ++i) {
        const auto f = std::bit_cast<float>(uint32_t(ref[i]) << 16);
        saturated += std::fabs(f) > 65504.f;
        bad += !std::isfinite(f) || val[i] != half_bits(std::clamp(f, -65504.f, 65504.f));
    }
    int outside = 0;
    double worst_ref = 0, worst_got = 0;
    // The changed operation is the closing norm and store, given BF16 recurrent output.
    for (int i = 0; i < t * v; i += 128) {
        double ss = 0;
        for (int j = 0; j < 128; ++j) {
            const double qv = from_bf(pre[i + j]);
            ss += qv * qv;
        }
        const double inv = 1. / std::sqrt(ss / 128. + 1.e-6);
        for (int j = 0; j < 128; ++j) {
            double zv = from_bf(z[i + j]);
            double u = from_bf(pre[i + j]) * inv * g[j] * zv / (1. + std::exp(-zv));
            const float got = from_half(val[i + j]);
            const double target = std::clamp(u, -65504., 65504.);
            // Half an FP16 subnormal step is an absolute bound near zero.
            // A relative-only test cannot cover the rounding of those values.
            if (std::abs(got - target) > .005 * std::abs(target) + 0x1p-25)
                ++outside;
            const auto previous = cpu.relative;
            cpu.add(got, target);
            if (cpu.relative > previous) {
                worst_ref = target;
                worst_got = got;
            }
            prior.add(got, from_half(half_bits(std::clamp(from_bf(ref[i + j]), -65504.f, 65504.f))));
        }
    }
    std::printf("GDN heads=%d saturated=%d mismatches=%d prior abs/rel %.6g/%.6g FP64 abs/rel %.6g/%.6g\n", hv, saturated, bad,
                prior.absolute, prior.relative, cpu.absolute, cpu.relative);
    if (bench) {
        const double us = elapsed_us([&] {
            k::gdn_recurrence_bf16_to_f16(s.p, hist.p, q.p, cw.p, gate.p, beta.p, dz.p, gamma.p, 1.e-6f, work.p, y.p, out.p, t,
                                          nullptr, k::GdnGate::Silu, hv);
        });
        std::printf("GDN recurrence including norm %.2f us\n", us);
    }
    std::printf("GDN outside bound=%d max relative at FP64 %.10g, FP16 %.10g\n", outside, worst_ref, worst_got);
    return bad == 0 && saturated > 0 && outside == 0;
}
} // namespace
int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    bool ok = projection(2048, 8192, bench);
    ok &= projection(2048, 4096, bench);
    ok &= projection(4096, 2048, bench);
    ok &= norm(32, bench);
    ok &= norm(48, bench);
    return ok ? 0 : 1;
}
