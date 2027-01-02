// Use signed Walsh rows as activations to recover every decoded weight exactly.
// The digests are from the scalar slab decoders in JakeATX/llamAmpere v0.9.4
// (rotated basis, 32 rows x 512 columns, each level multiplied by its FP16 scale).
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/models/museglimmer/atx.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>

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

// A Walsh basis alone cannot tell FP16 rotation from INT8: its result has a single
// nonzero coefficient. Add a second, sub-quantum Walsh component in the same group.
static void check_rotation() {
    constexpr unsigned signs[] = {0x9e3779b9,0x7f4a7c15,0xf39cc060,0x5ced2a1b,0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a};
    auto* x = shared<float>(256);
    auto* out = shared<half>(256);
    for (int i = 0; i < 256; ++i) {
        const float v = (1.f + ((i & 1) ? -1.f : 1.f) / 512.f) / 16.f;
        x[i] = (signs[i / 32] >> (i % 32)) & 1 ? -v : v;
    }
    (void) atx::rotate_input(x, false, 256, 1, out, nullptr, atx::Activations::Fp16);
    need(cudaDeviceSynchronize() == cudaSuccess && __half2float(out[0]) == 1.f && __half2float(out[1]) == 1.f / 512,
         "FP16 must preserve the second Walsh component");
    (void) atx::rotate_input(x, false, 256, 1, out, nullptr, atx::Activations::Int8);
    need(cudaDeviceSynchronize() == cudaSuccess, "INT8 rotation");
    const auto* q = reinterpret_cast<const int8_t*>(out);
    need(q[0] == 127 && q[1] == 0 && q[128] == 0 && reinterpret_cast<const float*>(q + 256)[1] == 0.f,
         "INT8 group scale and zero group");
    const auto refused = [](auto call) {
        try { call(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    need(refused([] { atx::product(atx::ait2, nullptr, nullptr, false, 256, 16, 1, nullptr, 16, false, nullptr, nullptr); }),
         "reject half a trellis before rotating an input");
    need(refused([] { atx::product(atx::ai65, nullptr, nullptr, false, 256, 16, 1, nullptr, 16, true, nullptr, nullptr); }),
         "reject partial rotary heads");
    need(refused([] { atx::s4g64_product(nullptr, nullptr, false, 64, 16, 2, nullptr, 15, nullptr, nullptr); }),
         "reject an overlapping convolution stride before a device launch");
    cudaFree(x);
    cudaFree(out);
}

static void check_s4g64() {
    need(atx::s4g64_bytes(15, 64) == 0 && atx::s4g64_bytes(16, 48) == 0 && atx::s4g64_bytes(0, 64) == 0,
         "S4G64 rejects partial slabs and groups");
    need(atx::s4g64_bytes(1664, 6656) == 5883904ULL, "S4G64 conv matrix byte count");
    constexpr uint64_t kD64 = 0xb81d1d478421de84ULL;
    auto pack_slot = [](int r, int k_log, int& plane, int& lane, int& nib) {
        const int kp = (k_log & 32) | ((k_log & 15) << 1) | ((k_log & 16) >> 4);
        plane = ((kp >> 5) << 1) | (r >> 3);
        lane = ((r & 7) << 2) | ((kp >> 3) & 3);
        nib = kp & 7;
    };
    constexpr int K = 192, N = 48, LD = N + 16, Tmax = 33;
    const size_t wbytes = (size_t) atx::s4g64_bytes(N, K);
    auto* w = shared<uint8_t>((int) wbytes);
    auto* xf = shared<float>(Tmax * K);
    auto* xb = shared<__nv_bfloat16>(Tmax * K);
    auto* y = shared<float>(Tmax * LD);
    auto* scr = shared<float>(Tmax * K);
    std::memset(w, 0, wbytes);

    std::vector<float> w_rot((size_t) N * K, 0.f);
    uint32_t rng = 424242u;
    auto next_u = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (int s = 0; s < N / 16; ++s) {
        for (int u = 0; u < K / 64; ++u) {
            uint8_t* unit = w + ((size_t) s * (K / 64) + u) * 544;
            auto* dh = reinterpret_cast<uint16_t*>(unit);
            auto* qw = reinterpret_cast<uint32_t*>(unit + 32);
            for (int r = 0; r < 16; ++r) {
                const float sc = (r == 7 && u == 1) ? 0.0f : (0.01f * (float) ((r + u + s) % 9 + 1) * ((r & 1) ? -1.f : 1.f));
                const half hh = __float2half(sc);
                dh[r] = __half_as_ushort(hh);
                const float ds = __half2float(hh);
                for (int k = 0; k < 64; ++k) {
                    int q = (int) ((next_u() >> 28) & 15u) - 8;  // [-8, 7]
                    if (r == 0 && k == 0) q = -8;
                    if (r == 15 && k == 63) q = 7;
                    int plane, lane, nib;
                    pack_slot(r, k, plane, lane, nib);
                    qw[plane * 32 + lane] |= (((uint32_t) q & 0xFu) << (4 * nib));
                    w_rot[(size_t) (s * 16 + r) * K + u * 64 + k] = ds * (float) q;
                }
            }
        }
    }
    for (int t = 0; t < Tmax; ++t) {
        for (int i = 0; i < K; ++i) {
            const float v = (float) (((37 * (i + t * 13) + 11) % 251) - 125) / 127.0f;
            xf[t * K + i] = v;
            xb[t * K + i] = __float2bfloat16(v);
        }
    }
    auto cpu_ref = [&](const float* in, int tokens, std::vector<float>& out) {
        out.assign((size_t) tokens * N, 0.f);
        for (int t = 0; t < tokens; ++t) {
            std::vector<float> xr(K);
            for (int u = 0; u < K / 64; ++u) {
                double a[64];
                for (int i = 0; i < 64; ++i) {
                    const double v = (double) in[t * K + u * 64 + i];
                    a[i] = ((kD64 >> i) & 1ULL) ? -v : v;
                }
                for (int h = 1; h < 64; h <<= 1)
                    for (int i = 0; i < 64; i += 2 * h)
                        for (int j = i; j < i + h; ++j) {
                            const double p = a[j], q = a[j + h];
                            a[j] = p + q; a[j + h] = p - q;
                        }
                for (int i = 0; i < 64; ++i) xr[u * 64 + i] = (float) (a[i] * 0.125);
            }
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int i = 0; i < K; ++i) s += (double) w_rot[(size_t) n * K + i] * (double) xr[i];
                out[(size_t) t * N + n] = (float) s;
            }
        }
    };
    for (int t : {1, 2, 7, 15, 16, 17, 33}) {
        for (int i = 0; i < t * LD; ++i) y[i] = 2718.f;
        atx::s4g64_product(w, xf, false, K, N, t, y, LD, scr, nullptr);
        need(cudaDeviceSynchronize() == cudaSuccess, "S4G64 FP32 sync");
        std::vector<float> ref;
        cpu_ref(xf, t, ref);
        for (int r = 0; r < t; ++r) {
            for (int n = 0; n < N; ++n)
                need(std::fabs(y[r * LD + n] - ref[(size_t) r * N + n]) < 1e-4f, "S4G64 FP32 parity");
            for (int n = N; n < LD; ++n) need(y[r * LD + n] == 2718.f, "S4G64 FP32 stride guard");
        }
        std::vector<float> xbf_f((size_t) t * K);
        for (int i = 0; i < t * K; ++i) xbf_f[i] = __bfloat162float(xb[i]);
        cpu_ref(xbf_f.data(), t, ref);
        for (int i = 0; i < t * LD; ++i) y[i] = 2718.f;
        atx::s4g64_product(w, xb, true, K, N, t, y, LD, scr, nullptr);
        need(cudaDeviceSynchronize() == cudaSuccess, "S4G64 BF16 sync");
        for (int r = 0; r < t; ++r) {
            for (int n = 0; n < N; ++n)
                need(std::fabs(y[r * LD + n] - ref[(size_t) r * N + n]) < 1e-4f, "S4G64 BF16 parity");
            for (int n = N; n < LD; ++n) need(y[r * LD + n] == 2718.f, "S4G64 BF16 stride guard");
        }
    }
    cudaFree(scr); cudaFree(y); cudaFree(xb); cudaFree(xf); cudaFree(w);
}

static void check_q4_selector() {
    namespace bk = basalt::kernels;
    constexpr int V = 32, R = 256, TOP = 8, N = 6, B = R / 32;
    auto* pred_q4 = shared<uint8_t>(V * B * 18);
    auto* succ_q4 = shared<uint8_t>(V * B * 18);
    auto* pred_bf = shared<uint16_t>(V * R);
    auto* succ_bf = shared<uint16_t>(V * R);
    auto* h = shared<float>(N * R);
    auto* lp = shared<float>(N * bk::kLogprobStride);
    auto* anchor = shared<int32_t>(1);
    auto* ids_q4 = shared<int32_t>(N);
    auto* ids_bf = shared<int32_t>(N);
    auto* conf_q4 = shared<float>(N);
    auto* conf_bf = shared<float>(N);
    auto* pairs_q4 = shared<float>((int) bk::candidate_path_pair_floats(N, TOP));
    auto* pairs_bf = shared<float>((int) bk::candidate_path_pair_floats(N, TOP));
    auto* tree_q4 = shared<bk::DraftTree>(1);
    auto* tree_bf = shared<bk::DraftTree>(1);
    *anchor = 3;

    uint32_t rng = 1337u;
    auto next_u = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto fill_table = [&](uint8_t* q4, uint16_t* bf) {
        for (int v = 0; v < V; ++v) {
            for (int b = 0; b < B; ++b) {
                uint8_t* blk = q4 + ((size_t) v * B + b) * 18;
                // Choose exact power-of-two FP16 scale so dequantized Q4_0 values are exact in BF16 too!
                const half dh = __float2half(0.0625f * (float) (1 + ((v + b) & 3)));
                const uint16_t u16 = __half_as_ushort(dh);
                blk[0] = (uint8_t) (u16 & 0xFFu);
                blk[1] = (uint8_t) (u16 >> 8);
                const float ds = __half2float(dh);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t lo = (uint8_t) ((next_u() >> 28) & 15u);
                    const uint8_t hi = (uint8_t) ((next_u() >> 28) & 15u);
                    blk[2 + j] = (uint8_t) (lo | (hi << 4));
                    const float f0 = ds * (float) ((int) lo - 8);
                    const float f1 = ds * (float) ((int) hi - 8);
                    uint32_t u0, u1;
                    std::memcpy(&u0, &f0, 4); std::memcpy(&u1, &f1, 4);
                    bf[v * R + b * 32 + j] = (uint16_t) (u0 >> 16);
                    bf[v * R + b * 32 + j + 16] = (uint16_t) (u1 >> 16);
                }
            }
        }
    };
    fill_table(pred_q4, pred_bf);
    fill_table(succ_q4, succ_bf);
    for (int i = 0; i < N * R; ++i) h[i] = (float) ((int) ((next_u() >> 24) & 31) - 16) * 0.03125f;
    for (int p = 0; p < N; ++p) {
        float* row = lp + (size_t) p * bk::kLogprobStride;
        row[0] = 0.f; row[1] = 0.f;
        for (int k = 0; k < TOP; ++k) {
            const int32_t cand = (p * 3 + k * 5 + 1) % V;
            std::memcpy(&row[2 + 2 * k], &cand, 4);
            row[3 + 2 * k] = -0.25f * (float) k;
        }
    }
    bk::candidate_path(lp, bk::kLogprobStride, TOP, h, pred_q4, succ_q4, R, anchor, N, ids_q4, conf_q4,
                       bk::CandidateDraw{}, nullptr, nullptr, nullptr, pairs_q4, {}, nullptr, true);
    bk::candidate_path(lp, bk::kLogprobStride, TOP, h, pred_bf, succ_bf, R, anchor, N, ids_bf, conf_bf,
                       bk::CandidateDraw{}, nullptr, nullptr, nullptr, pairs_bf, {}, nullptr, false);
    bk::candidate_tree(lp, bk::kLogprobStride, TOP, h, pred_q4, succ_q4, R, anchor, N, 12, tree_q4, nullptr,
                       nullptr, nullptr, nullptr, true);
    bk::candidate_tree(lp, bk::kLogprobStride, TOP, h, pred_bf, succ_bf, R, anchor, N, 12, tree_bf, nullptr,
                       nullptr, nullptr, nullptr, false);
    need(cudaDeviceSynchronize() == cudaSuccess, "Q4_0 selector sync");
    for (int p = 0; p < N; ++p) {
        need(ids_q4[p] == ids_bf[p], "Q4_0 candidate_path id mismatch");
        need(std::fabs(conf_q4[p] - conf_bf[p]) < 1e-5f, "Q4_0 candidate_path conf mismatch");
    }
    need(tree_q4->n_nodes == tree_bf->n_nodes, "Q4_0 candidate_tree n_nodes mismatch");
    for (int i = 0; i < tree_q4->n_nodes; ++i) {
        need(tree_q4->tokens[i] == tree_bf->tokens[i] && tree_q4->parent[i] == tree_bf->parent[i] &&
             tree_q4->depth[i] == tree_bf->depth[i] && tree_q4->mask[i] == tree_bf->mask[i] &&
             std::fabs(tree_q4->edge_p[i] - tree_bf->edge_p[i]) < 1e-5f, "Q4_0 candidate_tree mismatch");
    }
    cudaFree(tree_bf); cudaFree(tree_q4); cudaFree(pairs_bf); cudaFree(pairs_q4);
    cudaFree(conf_bf); cudaFree(conf_q4); cudaFree(ids_bf); cudaFree(ids_q4);
    cudaFree(anchor); cudaFree(lp); cudaFree(h);
    cudaFree(succ_bf); cudaFree(pred_bf); cudaFree(succ_q4); cudaFree(pred_q4);
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    constexpr int k = 512, n = 128, ld = n + 16;
    constexpr uint32_t signs[] = {0x9e3779b9,0x7f4a7c15,0xf39cc060,0x5ced2a1b,0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a};
    auto* x = shared<float>(k * k);
    auto* bf = shared<__nv_bfloat16>(k * k);
    auto* y = shared<float>(k * ld);
    auto* tmp = shared<half>(std::max(k * k, 65 * 4096));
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
        for (const auto fmt : {atx::Activations::Fp16, atx::Activations::Int8}) {
          for (int t : {1, 2, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256}) {
            const int start = k - t;
            for (int i = 0; i < t * ld; ++i) y[i] = 2718.f;
            atx::product(test.type, w, bf + start * k, true, k, n, t, y, ld, true, tmp, nullptr, fmt);
            need(cudaDeviceSynchronize() == cudaSuccess, "ATX partial tile");
            for (int j = 0; j < t; ++j) {
                for (int i = 0; i < n; ++i)
                    need(y[j * ld + (i % 2) * 64 + i / 2] == ref[(start + j) * ld + i], "BF16 replay / rotary");
                for (int i = n; i < ld; ++i) need(y[j * ld + i] == 2718.f, "overwrote adjacent attention rows");
            }
          }
        }
        // Different H256 maxima and half scales expose GEMV-vs-IMMA sum order,
        // including across split K, which the single-bit basis cannot detect.
        constexpr int K = 4096, T = 65;
        auto* slabs = shared<uint8_t>(slab * (n / 16) * (K / k));
        for (int i = 0; i < n / 16; ++i) for (int j = 0; j < K / k; ++j) {
            auto* block = slabs + (i * (K / k) + j) * slab;
            std::memcpy(block, w + (i + j) % (n / 16) * slab, slab);
            for (int u = 0; u < test.units; ++u) {
                const int off = u * (slab / test.units) + (test.type == 131 && !(u & 1) ? 1664 : 0);
                for (int a = 0; a < 16; ++a)
                    reinterpret_cast<uint16_t*>(block + off)[a] = uint16_t(0x2100 + (a * 77 + j * 37 + i * 61 + u * 491) % 2048);
            }
        }
        auto* mixed = shared<__nv_bfloat16>(T * K);
        for (int i = 0; i < T * K; ++i) {
            r = r * 1664525u + 1013904223u;
            mixed[i] = __float2bfloat16(float(int(r >> 13) - 262144) * (1.f / 262144.f));
        }
        for (const auto fmt : {atx::Activations::Fp16, atx::Activations::Int8}) {
            atx::product(test.type, slabs, mixed, true, K, n, T, y, ld, true, tmp, nullptr, fmt);
            need(cudaDeviceSynchronize() == cudaSuccess, "65 rows across the narrow tile boundary");
            std::vector<float> batch(y, y + T * ld);
            for (int t : {1, 2, 4, 8, 16, 17, 32, 64}) {
                const auto rot = atx::rotate_input(mixed + (T - t) * K, true, K, t, tmp, nullptr, fmt);
                atx::product_rotated(test.type, slabs, rot, n, y, ld, true, nullptr);
                need(cudaDeviceSynchronize() == cudaSuccess, "shared rotation verify");
                for (int i = 0; i < t; ++i)
                    need(!std::memcmp(y + i * ld, batch.data() + (T - t + i) * ld, n * sizeof(float)),
                         "a target ID cannot depend on other verified rows or batch slots");
            }
        }
        // Full prompt tiles and a short final piece must agree even when they use
        // different numbers of slabs and different numbers of live columns.
        constexpr int N = 528, Width = 129;
        auto* weights = shared<uint8_t>(N / 16 * slab * (K / k));
        for (int i = 0; i < N / 16; ++i)
            std::memcpy(weights + i * slab * (K / k), slabs + i % (n / 16) * slab * (K / k), slab * (K / k));
        auto* in = shared<float>(K * Width);
        for (int i = 0; i < K * Width; ++i) in[i] = __bfloat162float(mixed[i % (T * K)]);
        auto* output = shared<float>(N * Width);
        auto* rot = shared<half>(K * Width);
        for (auto fmt : {atx::Activations::Fp16, atx::Activations::Int8}) {
            atx::product(test.type, weights, in, false, K, N, Width, output, N, false, rot, nullptr, fmt);
            need(cudaDeviceSynchronize() == cudaSuccess, "wide prompt");
            std::vector<float> snapshot(output, output + N * Width);
            for (int t : {1, 16, 17, 32, 33, 64, 65, 128}) {
                atx::product(test.type, weights, in + (Width - t) * K, false, K, N, t, output, N, false, rot, nullptr, fmt);
                need(cudaDeviceSynchronize() == cudaSuccess &&
                     !std::memcmp(output, snapshot.data() + (Width - t) * N, t * N * sizeof(float)),
                     "a resumed prompt must not change its projection at 32/33, 64/65 or 128/129");
            }
        }
        cudaFree(rot); cudaFree(output); cudaFree(in); cudaFree(weights);
        // Thirteen 512-column blocks force both one- and two-block K partitions.
        // Distinct weights in each slab catch stale reads of either shared page.
        if (test.type != atx::ai65) {
            constexpr int cols = 6656, wide = 640, pitch = wide + 16, count = 255;
            const int blocks = cols / k;
            auto* data = shared<uint8_t>(wide / 16 * blocks * slab);
            for (int b = 0; b < wide / 16 * blocks; ++b)
                std::memcpy(data + b * slab, slabs + (b * 13 % (n / 16 * (K / k))) * slab, slab);
            auto* a = shared<float>(count * cols);
            for (int i = 0; i < cols * count; ++i) {
                r = r * 1664525u + 1013904223u;
                a[i] = (int(r >> 13) - 262144) / 262144.f;
            }
            auto* buf = shared<half>(count * cols);
            auto* dst = shared<float>(count * pitch);
            std::fill_n(dst, count * pitch, -12345.f);
            atx::product(test.type, data, a, false, cols, wide, count, dst, pitch, true, buf, nullptr);
            need(cudaDeviceSynchronize() == cudaSuccess, "ATX alternating pages");
            std::vector<float> expected(dst, dst + count * pitch);
            for (int first = 0; first < count; first += 16) {
                const int t = std::min(16, count - first);
                atx::product(test.type, data, a + first * cols, false, cols, wide, t, dst + first * pitch, pitch, true, buf, nullptr);
            }
            need(cudaDeviceSynchronize() == cudaSuccess && !std::memcmp(dst, expected.data(), count * pitch * sizeof(float)),
                 "wide FP16 tiles and split-K replay must have identical bits");
            for (int i = 0; i < count; ++i)
                for (int j = wide; j < pitch; ++j) need(dst[i * pitch + j] == -12345.f, "wide projection overwrote a neighbour");
            cudaFree(dst); cudaFree(buf); cudaFree(a); cudaFree(data);
        }
        cudaFree(mixed);
        cudaFree(slabs);
        cudaFree(w);
    }
    cudaFree(tmp); cudaFree(y); cudaFree(bf); cudaFree(x);
    check_rotation();
    check_gains();
    check_s4g64();
    check_q4_selector();
    std::puts("All six ATX slab formats, rotate-half, learned Q/K gains, S4G64 and Q4_0 selector passed");
}
