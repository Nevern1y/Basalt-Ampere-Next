// A streaming weight load requires a real evict-first policy even on small-L2 Ampere cards.
#include "basalt/kernels/ptx_async.cuh"
#include <cuda_runtime.h>
#include <cstdio>

__global__ void read_policy_kernel(uint64_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = basalt::kernels::ptx::evict_first_policy();
}

bool test_evict_first_policy(int major) {
    uint64_t* d_pol = nullptr;
    if (cudaMalloc(&d_pol, sizeof(uint64_t)) != cudaSuccess) {
        std::printf("FAIL policy: cudaMalloc\n");
        return false;
    }
    read_policy_kernel<<<1, 1>>>(d_pol);
    uint64_t h_pol = 0;
    const cudaError_t sync = cudaDeviceSynchronize();
    const cudaError_t copy = sync == cudaSuccess ? cudaMemcpy(&h_pol, d_pol, sizeof(uint64_t), cudaMemcpyDeviceToHost)
                                                  : sync;
    cudaFree(d_pol);
    if (sync != cudaSuccess || copy != cudaSuccess) {
        std::printf("FAIL policy: kernel %s / %s\n", cudaGetErrorString(sync), cudaGetErrorString(copy));
        return false;
    }
    if (major >= 8 && h_pol == 0ull) {
        std::printf("FAIL policy: evict_first_policy() is 0 on compute capability %d.x\n", major);
        return false;
    }
    std::printf("evict_first_policy on CC %d.x: 0x%llx\n", major, (unsigned long long) h_pol);
    return true;
}

int main() {
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess) return 77;
    return test_evict_first_policy(major) ? 0 : 1;
}
