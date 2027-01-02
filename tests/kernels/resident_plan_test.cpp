// Check the resident block offsets and pointer table against the original planner and a CPU scan.
#include "basalt/prefill/moe_fp4.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace fp4 = basalt::prefill::fp4;

static void check(cudaError_t err) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
    std::exit(1);
}

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    constexpr int cap = fp4::ResidentBlobs::capacity;
    constexpr int bytes = (cap + 1) * sizeof(int32_t);
    int32_t *bounds, *tiles, *base, *offsets;
    unsigned long long* ptrs;
    check(cudaMalloc(&bounds, bytes));
    check(cudaMalloc(&tiles, bytes));
    check(cudaMalloc(&base, bytes));
    check(cudaMalloc(&offsets, bytes));
    check(cudaMalloc(&ptrs, (cap + 1) * sizeof(*ptrs)));
    fp4::ResidentBlobs table;
    std::mt19937 rng(1512);
    for (int n : {1, 7, 32, 127, 255, cap}) {
        std::vector<int32_t> in(n + 1), ref(n + 1), prior(n + 1), result(n + 1);
        std::vector<unsigned long long> got(n + 1);
        for (int j = 0; j < n; ++j) {
            const int count = j % 5 == 0 ? 0 : j % 5 == 1 ? 128 : int(rng() % 2048);
            in[j + 1] = in[j] + count;
            ref[j + 1] = ref[j] + (count + 127) / 128;
            table.ptr[j] = reinterpret_cast<const uint8_t*>(bounds + j);
        }
        std::shuffle(table.ptr, table.ptr + n, rng);
        const size_t size = in.size() * sizeof(int32_t);
        check(cudaMemcpy(bounds, in.data(), size, cudaMemcpyHostToDevice));
        check(cudaMemset(ptrs, 0, got.size() * sizeof(*ptrs)));
        auto plan = [&] { fp4::plan_resident(bounds, n, offsets, table, ptrs, nullptr); };
        fp4::plan_blocks(bounds, n, tiles, base, nullptr);
        plan();
        check(cudaMemcpy(prior.data(), base, size, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(result.data(), offsets, size, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got.data(), ptrs, got.size() * sizeof(*ptrs), cudaMemcpyDeviceToHost));
        if (prior != ref || result != ref || got[n] != 0) {
            std::fprintf(stderr, "bad block offsets or pointer guard at n=%d\n", n);
            return 1;
        }
        for (int j = 0; j < n; ++j) {
            if (got[j] == reinterpret_cast<unsigned long long>(table.ptr[j])) continue;
            std::fprintf(stderr, "bad pointer at n=%d j=%d\n", n, j);
            return 1;
        }
        if (bench && n == cap) {
            cudaEvent_t start, end;
            check(cudaEventCreate(&start));
            check(cudaEventCreate(&end));
            check(cudaEventRecord(start));
            for (int i = 0; i < 1000; ++i) plan();
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            std::printf("resident plan: %d experts, %.3f us per call\n", n, ms);
            check(cudaEventDestroy(start));
            check(cudaEventDestroy(end));
        }
    }
    check(cudaFree(ptrs));
    check(cudaFree(offsets));
    check(cudaFree(base));
    check(cudaFree(tiles));
    check(cudaFree(bounds));
    std::puts("resident offsets and pointers match");
    return 0;
}
