// Use signed Walsh rows as activations to recover every decoded weight exactly.
// The digests are from the scalar slab decoders in JakeATX/llamAmpere v0.9.4
// (rotated basis, 32 rows x 512 columns, each level multiplied by its FP16 scale).
#include "basalt/models/museglimmer/atx.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace atx = mg::atx;

static void need(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

template <class T> static T* shared(int n) {
    T* p = nullptr;
    need(cudaMallocManaged(&p, n * sizeof(T)) == cudaSuccess, "allocate test vector");
    return p;
}

static void check_gains() {
    constexpr int k = mg::kHeadDim;
    auto* x = shared<float>(4 * k);
    auto* kv = shared<half>(2 * k);
    auto* pos = shared<int>(1);
    *pos = 0;
    for (int i = 0; i < k; ++i) {
        x[i] = 1;
        x[k + i] = float(1 + i) / k;
        x[2 * k + i] = float(k - i) / k;
    }
    mg::Prep p;
    p.sh.n_head = p.sh.n_kv = 1;
    p.q = p.k = p.v = x;
    p.q_norm = x + k; p.k_norm = x + 2 * k; p.pos = pos; p.q_scale = .5f; p.eps = 0;
    p.kv.c[0] = {kv, kv + k, 1};
    p.q_out = x + 3 * k;
    mg::attn_prep(p, 1, nullptr);
    need(cudaDeviceSynchronize() == cudaSuccess, "Q/K normalization");
    for (int i = 0; i < k; ++i) {
        need(p.q_out[i] == x[k + i] * .5f, "Q gains or softmax scale");
        need(__half2float(kv[i]) == x[2 * k + i] && __half2float(kv[k + i]) == 1.f, "K gain must not affect V");
    }
    cudaFree(pos); cudaFree(kv); cudaFree(x);
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    constexpr int k = 512, n = 128, ld = n + 16;
    constexpr uint32_t signs[] = {0x9e3779b9,0x7f4a7c15,0xf39cc060,0x5ced2a1b,0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a};
    auto* x = shared<float>(k * k);
    auto* bf = shared<__nv_bfloat16>(k * k);
    auto* y = shared<float>(k * ld);
    auto* tmp = shared<half>(k * k);
    for (int j = 0; j < k; ++j) for (int i = 0; i < k; ++i) {
        int parity = (signs[(i / 32) % 8] >> (i % 32)) & 1;
        for (int v = (i & j) & 255; v; v &= v - 1) parity ^= 1;
        const int idx = j * k + i;
        x[idx] = (i / 256 != j / 256) ? 0.f : (parity ? -0.0625f : 0.0625f);
        bf[idx] = __float2bfloat16(x[idx]);
    }
    struct Case { int type, units; uint64_t hash; };
    constexpr Case cases[] = {{128, 1, 0xb504a04305082769ULL}, {129, 1, 0x95fcf0106d6c96f1ULL},
                              {130, 1, 0x324574a57f15c1d7ULL}, {131, 4, 0x098ece4171d9e2efULL},
                              {155, 2, 0x7e1be884e175172fULL}, {157, 2, 0x1dce777ea6a53aa7ULL}};
    for (const auto& test : cases) {
        const int slab = atx::row_bytes(test.type, k) * 16;
        auto* w = shared<uint8_t>(slab * (n / 16));
        uint32_t r = 314159;
        for (int i = 0; i < slab * (n / 16); ++i) {
            r = r * 1664525u + 1013904223u;
            w[i] = uint8_t(r >> 24);
        }
        for (int b = 0; b < n / 16; ++b) for (int j = 0; j < test.units; ++j) {
            const int off = b * slab + j * (slab / test.units) + (test.type == 131 && !(j & 1) ? 1664 : 0);
            auto* scale = reinterpret_cast<uint16_t*>(w + off);
            for (int a = 0; a < 16; ++a) scale[a] = uint16_t(0x3400 + (a + j + b) % 4 * 0x400);
        }
        atx::product(test.type, w, x, false, k, n, k, y, ld, false, tmp, nullptr);
        need(cudaDeviceSynchronize() == cudaSuccess, "ATX basis projection");
        uint64_t h = 14695981039346656037ULL;
        for (int j = 0; j < k; ++j) for (int i = 0; i < 32; ++i) {
            const float v = y[j * ld + i] * 8;
            need(std::isfinite(v) && std::round(v) == v, "fractional weight");
            h = (h ^ uint32_t(int(v))) * 1099511628211ULL;
        }
        std::printf("ATX type %d: %016llx\n", test.type, (unsigned long long) h);
        need(h == test.hash, "reference slab mismatch");
        std::vector<float> ref(y, y + ld * k);
        for (int t : {1, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256}) {
            const int start = k - t;
            for (int i = 0; i < t * ld; ++i) y[i] = 2718.f;
            atx::product(test.type, w, bf + start * k, true, k, n, t, y, ld, true, tmp, nullptr);
            need(cudaDeviceSynchronize() == cudaSuccess, "ATX partial tile");
            for (int j = 0; j < t; ++j) {
                for (int i = 0; i < n; ++i)
                    need(y[j * ld + (i % 2) * 64 + i / 2] == ref[(start + j) * ld + i], "BF16 replay / rotary");
                for (int i = n; i < ld; ++i) need(y[j * ld + i] == 2718.f, "overwrote adjacent attention rows");
            }
        }
        cudaFree(w);
    }
    cudaFree(tmp); cudaFree(y); cudaFree(bf); cudaFree(x);
    check_gains();
    std::puts("All six ATX slab formats, rotate-half and learned Q/K gains passed");
}
