// tests/kernels/kv_fp4_parity.cu - the shared pieces of the NVFP4 K/V caches (basalt/kernels/kv_fp4.cuh) against the host:
//   1. kv4_hadamard256 (a block, a value a thread) and kv4_hadamard256_warp (a warp, eight a lane): the host's bits
//   2. kv4_best_scale for 1, 2, 4, 8 and 16 values a lane: the reference's scale byte, no group's squared error above that
//      of the plain scale (the largest magnitude / 6), and over normal values a clearly lower sum
//   3. kv4_decode8 over all 65,536 pairs of a code byte and a scale byte, in each byte of the word
// Exit 77 without a GPU.
#include "basalt/kernels/kv_fp4.cuh"

#include "../common/kv4_scale_ref.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr int kRow = 256;

__global__ void turn_block(const float* x, float* out) {
    __shared__ float xs[kRow];
    const int d = threadIdx.x;
    out[blockIdx.x * kRow + d] = bk::kv4_hadamard256(x[blockIdx.x * kRow + d], xs, d);
}
__global__ void turn_warp(const float* x, float* out) {
    const int lane = threadIdx.x;
    float v[8];
    for (int i = 0; i < 8; ++i) v[i] = x[blockIdx.x * kRow + 8 * lane + i];
    bk::kv4_hadamard256_warp(v, lane);
    for (int i = 0; i < 8; ++i) out[blockIdx.x * kRow + 8 * lane + i] = v[i];
}
// a warp holds 2 D groups of 16, D consecutive values a lane
template <int D>
__global__ void scales(const float* x, uint8_t* out) {
    const int lane = threadIdx.x;
    const float* w = x + (size_t) blockIdx.x * 32 * D + lane * D;
    float v[D], a = 0.f;
    for (int i = 0; i < D; ++i) {
        v[i] = w[i];
        a = fmaxf(a, fabsf(v[i]));
    }
    for (int o = 1; o < 16 / D; o <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint32_t s = bk::kv4_best_scale(v, a);
    out[(size_t) blockIdx.x * 32 * D + lane * D] = (uint8_t) s;   // each lane's byte: a group's lanes must agree
}
// i: a code byte and a scale byte; byte k of the word holds the code, the others different ones
__global__ void decode(uint4* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, code = i & 0xFFu;
    for (int k = 0; k < 4; ++k) out[4 * i + k] = bk::kv4_decode8((code * 0x01010101u) ^ ~(0xFFu << (8 * k)), i >> 8);
}

double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double a = e ? std::ldexp(8.0 + m, e - 10) : std::ldexp((double) m, -9);
    return c & 0x80 ? -a : a;
}
uint8_t e4m3_code(float v) {
    int best = 0;
    for (int c = 1; c <= 0x7E; ++c) {
        const double d = std::fabs(e4m3((uint8_t) c) - v), b = std::fabs(e4m3((uint8_t) best) - v);
        if (d < b || (d == b && !(c & 1))) best = c;
    }
    return (uint8_t) best;
}
constexpr double kMag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
double e2m1_round(float v) {
    const double a = std::fabs(v);
    int best = 0;
    for (int c = 1; c < 8; ++c)
        if (std::fabs(kMag[c] - a) < std::fabs(kMag[best] - a) || (std::fabs(kMag[c] - a) == std::fabs(kMag[best] - a) && !(c & 1)))
            best = c;
    return std::copysign(kMag[best], v);
}
double group_error(const float* x, double s) {
    double e = 0;
    for (int i = 0; i < 16; ++i) {
        const double r = x[i] - s * e2m1_round((float) std::min(std::max(x[i] / s, -6.0), 6.0));
        e += r * r;
    }
    return e;
}

int g_fail = 0;
/// Equal as bits: zeros of different signs differ.
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void expect(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "OK" : "FAIL", what);
    g_fail += !ok;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

template <int D>
void check_scales(const std::vector<float>& x, const float* dx, uint8_t* out, size_t normal) {
    scales<D><<<(unsigned) (x.size() / (32 * D)), 32>>>(dx, out);
    const auto got = host(out, x.size());
    size_t differ = 0, disagree = 0, worse = 0;
    double sum = 0, plain_sum = 0;
    for (size_t g = 0; g < x.size(); g += 16) {
        const uint8_t want = basalt::testing::kv4_best_scale_ref(&x[g], e4m3_code, e4m3, e2m1_round);
        differ += got[g] != want;
        for (int i = 0; i < 16; i += D) disagree += got[g + i] != got[g];
        float a = 0;
        for (int i = 0; i < 16; ++i) a = std::max(a, std::fabs(x[g + i]));
        const double e = group_error(&x[g], e4m3(got[g])), p = group_error(&x[g], e4m3(e4m3_code(std::max(a, 6.0f / 512) / 6)));
        worse += e > p * (1 + 1e-6);
        if (g < normal) sum += e, plain_sum += p;
    }
    char msg[200];
    std::snprintf(msg, sizeof msg, "kv4_best_scale, %d values a lane: %zu bytes differ, %zu lanes disagree, %zu groups worse, error %.3f of the plain scale's",
                  D, differ, disagree, worse, sum / plain_sum);
    expect(!differ && !disagree && !worse && sum < 0.8 * plain_sum, msg);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    const size_t rows = 256, count = rows * kRow, normal = count / 2;
    std::vector<float> x(count);
    for (size_t i = 0; i < count; ++i) {
        const size_t g = i / 16;
        x[i] = nd(rng);
        if (i >= normal) switch (g % 6) {   // the ends of the range, ties and outliers
            case 0: x[i] = 0.f; break;
            case 1: x[i] *= 1e-3f; break;                    // below the smallest scale
            case 2: x[i] *= 4000.f; break;                   // above the largest
            case 3: x[i] = i % 16 == 5 ? 60.f : x[i]; break;
            case 4: x[i] = 0.25f * (float) ((int) (rng() % 49) - 24); break;
            case 5: x[i] = std::ldexp(x[i], (int) (rng() % 9) - 4); break;
        }
    }
    float *dx, *df;
    uint8_t* db;
    uint4* d4;
    ck(cudaMalloc(&dx, count * 4));
    ck(cudaMalloc(&df, count * 4));
    ck(cudaMalloc(&db, count));
    ck(cudaMalloc(&d4, (size_t) 4 * 65536 * sizeof(uint4)));
    ck(cudaMemcpy(dx, x.data(), count * 4, cudaMemcpyHostToDevice));

    std::vector<float> want = x;
    for (size_t r = 0; r < rows; ++r) {
        float* v = &want[r * kRow];
        for (int h = 1; h < kRow; h <<= 1)
            for (int i = 0; i < kRow; ++i)
                if (!(i & h)) {
                    const float a = v[i], b = v[i | h];
                    v[i] = a + b;
                    v[i | h] = a - b;
                }
        for (int i = 0; i < kRow; ++i) v[i] *= 0.0625f;
    }
    turn_block<<<(unsigned) rows, kRow>>>(dx, df);
    expect(same_bits(host(df, count), want), "kv4_hadamard256: the host's bits");
    turn_warp<<<(unsigned) rows, 32>>>(dx, df);
    expect(same_bits(host(df, count), want), "kv4_hadamard256_warp: the host's bits");

    check_scales<1>(x, dx, db, normal);
    check_scales<2>(x, dx, db, normal);
    check_scales<4>(x, dx, db, normal);
    check_scales<8>(x, dx, db, normal);
    check_scales<16>(x, dx, db, normal);

    decode<<<256, 256>>>(d4);
    const auto got = host(reinterpret_cast<const uint16_t*>(d4), (size_t) 4 * 65536 * 8);
    size_t bad = 0;
    for (uint32_t i = 0; i < 65536; ++i)
        for (int k = 0; k < 4; ++k)
            for (int half = 0; half < 2; ++half) {
                const uint32_t c = ((i & 0xFFu) >> (4 * half)) & 15u, sb = i >> 8;
                const uint16_t h = got[((size_t) 4 * i + k) * 8 + 2 * k + half];
                if ((sb & 0x7Fu) == 0x7Fu) {
                    bad += (h & 0x7FFFu) <= 0x7C00u;   // a NaN scale: every value a NaN
                    continue;
                }
                const double v = kMag[c & 7] * std::fabs(e4m3((uint8_t) sb));
                const uint32_t sign = (c >> 3) ^ (sb >> 7);
                int e = 0;
                const double m = v == 0 ? 0 : std::frexp(v, &e);   // v = m 2^e, m in [0.5, 1)
                const uint32_t mag = v == 0 ? 0u : e > -14 ? ((uint32_t) (e + 14) << 10) + (uint32_t) (m * 2048 - 1024)
                                                           : (uint32_t) std::ldexp(v, 24);
                bad += h != (uint16_t) (sign << 15 | mag);
            }
    char msg[96];
    std::snprintf(msg, sizeof msg, "kv4_decode8 over every code byte and scale byte: %zu values differ", bad);
    expect(bad == 0, msg);
    std::printf("kv_fp4_parity: %s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
