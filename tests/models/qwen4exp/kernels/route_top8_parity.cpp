// Compare live Qwen4 prefill/decode entry points with and without Ampere REDUX, including tied logits.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); }
}

template<class Run>
static void time_graph(Run run, double& flag, cudaStream_t s, bool prompt, int t) {
    cudaGraphExec_t graph[2];
    constexpr int calls = 64;
    for (int fast : {0, 1}) {
        flag = fast;
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < calls; ++i) run(true);
        ck(cudaStreamEndCapture(s, &g));
        ck(cudaGraphInstantiate(&graph[fast], g, 0));
        ck(cudaGraphDestroy(g));
        ck(cudaGraphLaunch(graph[fast], s));
        ck(cudaStreamSynchronize(s));
    }
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    double us[2] = {};
    const int repeats = t > 256 ? 2 : 12;
    for (int pass : {0, 1, 1, 0, 0, 1, 1, 0}) {
        ck(cudaEventRecord(a, s));
        for (int i = 0; i < repeats; ++i) ck(cudaGraphLaunch(graph[pass], s));
        ck(cudaEventRecord(b, s)); ck(cudaEventSynchronize(b));
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, b));
        us[pass] += 1000. * ms / (4 * calls * repeats);
    }
    std::printf("%s T=%d shuffle_us=%.4f redux_us=%.4f ratio=%.3f\n", prompt ? "prefill" : "decode", t, us[0], us[1], us[0] / us[1]);
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    for (auto g : graph) ck(cudaGraphExecDestroy(g));
}

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    using namespace basalt::models::qwen4exp;
    active_shape_index_ref() = kA3bShape;
    constexpr int rows = 8192, E = 256, K = 8;
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    float *logits, *weights;
    int32_t* ids;
    ck(cudaMalloc(&logits, rows * E * sizeof(float)));
    ck(cudaMalloc(&weights, rows * K * sizeof(float)));
    ck(cudaMalloc(&ids, rows * K * sizeof(int32_t)));
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0, 4);
    std::vector<float> x(rows * E);
    for (float& f : x) f = normal(rng);
    std::fill_n(x.data(), 4 * E, 0.f);
    x[E + 32] = x[E + 31] = x[E + 65] = 10.f;
    for (int i = 0; i < K; ++i) x[2 * E + 32 * i + 7] = 2.f + i;
    x[3 * E + 255] = 1000.f;
    ck(cudaMemcpy(logits, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto& flag = basalt::core::diagnostics().exp["ampere_top8"];
    for (bool prompt : {false, true}) for (int t : {1, 2, 4, 7, 8, 12, 64, 257, 5888, 8192}) {
        if (!prompt && t > 64) continue;
        auto run = [&](bool norm) {
            if (prompt) basalt::prefill::route(logits, ids, weights, t, E, K, stream, norm);
            else if (t == 1 && norm) basalt::kernels::native_router(logits, ids, weights, E, K, stream);
            else basalt::kernels::native_router_multi(logits, ids, weights, t, E, K, stream, norm);
        };
        for (bool norm : {false, true}) {
            std::vector<int32_t> ref(t * K), got(t * K);
            std::vector<float> wr(t * K), wg(t * K);
            for (int fast : {0, 1}) {
                flag = fast;
                ck(cudaMemsetAsync(ids, 0xff, t * K * 4, stream));
                ck(cudaMemsetAsync(weights, 0xff, t * K * 4, stream));
                run(norm);
                ck(cudaStreamSynchronize(stream));
                ck(cudaMemcpy(fast ? got.data() : ref.data(), ids, t * K * 4, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(fast ? wg.data() : wr.data(), weights, t * K * 4, cudaMemcpyDeviceToHost));
            }
            if (got != ref || std::memcmp(wg.data(), wr.data(), t * K * 4)) {
                std::fprintf(stderr, "route mismatch: prompt=%d T=%d norm=%d\n", prompt, t, norm);
                return 1;
            }
            if (t >= 2 && (got[K] != 31 || got[K + 1] != 32 || got[K + 2] != 65)) return 1;
            for (int i = 0; i < K; ++i) {
                if (got[i] != i || wg[i] != (norm ? 1.f / K : 1.f / E)) return 1;
                if (t >= 3 && got[2 * K + i] != 7 + 32 * (7 - i)) return 1;
                if (t >= 4 && got[3 * K + i] != (i ? i - 1 : 255)) return 1;
            }
        }
        if (bench) time_graph(run, flag, stream, prompt, t);
    }
    ck(cudaFree(logits)); ck(cudaFree(ids)); ck(cudaFree(weights)); ck(cudaStreamDestroy(stream));
    std::puts("route_top8_parity: IDs and FP32 weights bitwise equal");
    return 0;
}
