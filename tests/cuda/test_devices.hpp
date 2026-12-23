#pragma once

#include "basalt/build_archs.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace basalt::test {

// Keep CUDA's visible order. Missing hardware is a CTest skip, not a pass;
// failure to query or select an otherwise present device is a test failure.
inline std::vector<int> devices() {
    const auto check = [](cudaError_t e) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "CUDA device discovery: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    };
    int n = 0;
    const cudaError_t status = cudaGetDeviceCount(&n);
    if (status != cudaErrorNoDevice && status != cudaErrorInsufficientDriver) check(status);
    std::vector<int> found;
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp p{};
        check(cudaGetDeviceProperties(&p, d));
        if (build_has_arch(p.major, p.minor)) found.push_back(d);
        else std::printf("device %d (sm_%d%d) not in this build (%s), skipped\n", d, p.major, p.minor, build_archs());
    }
    if (found.empty()) {
        std::printf("SKIP: no CUDA device for build %s (%s)\n", build_archs(), cudaGetErrorString(status));
        std::exit(77);
    }
    check(cudaSetDevice(found.front()));
    return found;
}

}  // namespace basalt::test
