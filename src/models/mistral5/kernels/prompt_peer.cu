// src/models/mistral5/kernels/prompt_peer.cu - a prompt pass's routed pairs split between the main card and a second card
// that computes some of them: the split of the choices, each card's weighted partial row a token, and the two joined as
// latent_combine does all of a row's slots.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSlots = 16;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

// The sum of v over the block's threads, on each of them.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(~0u, v, s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) sum += part[i];
    return sum;
}

__device__ void split_stage(int i, const int32_t* __restrict__ ids, int n, const uint8_t* __restrict__ map,
                            int32_t* __restrict__ mine, int32_t* __restrict__ theirs) {
    if (i >= n) return;
    const int32_t id = ids[i];
    const bool p = id >= 0 && map[id];
    mine[i] = p ? -1 : id;
    theirs[i] = p ? id : -1;
}

// part[r] = the sum, in slot order, of rw * e over the row's slots with an id (e's row of pair r * k + slot)
__device__ void partial_stage(int r, const float* __restrict__ e, const int32_t* __restrict__ ids, const float* __restrict__ rw,
                              int k, int width, float* __restrict__ part) {
    float w[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) w[j] = (j < k && ids[(size_t) r * k + j] >= 0) ? rw[(size_t) r * k + j] : 0.f;
    float* o = part + (size_t) r * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (w[j] != 0.f) v += w[j] * e[((size_t) r * k + j) * width + i];
        o[i] = v;
    }
}

// own[r] = rms(own[r] + part[r]) * norm
__device__ void join_stage(int r, float* __restrict__ own, const float* __restrict__ part, int width, const float* __restrict__ norm,
                           float eps) {
    float* o = own + (size_t) r * width;
    const float* p = part + (size_t) r * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        o[i] += p[i];
        ss += o[i] * o[i];
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) o[i] *= inv * norm[i];
}

__global__ void split_kernel(const int32_t* ids, int n, const uint8_t* map, int32_t* mine, int32_t* theirs) {
    split_stage(blockIdx.x * blockDim.x + threadIdx.x, ids, n, map, mine, theirs);
}

__global__ void partial_kernel(const float* e, const int32_t* ids, const float* rw, int k, int width, float* part) {
    partial_stage(blockIdx.x, e, ids, rw, k, width, part);
}

__global__ void join_kernel(float* own, const float* part, int width, const float* norm, float eps) {
    join_stage(blockIdx.x, own, part, width, norm, eps);
}

}  // namespace

void prompt_split(const int32_t* ids, int n, const uint8_t* map, int32_t* mine, int32_t* theirs, void* stream) {
    if (n <= 0) return;
    split_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, (cudaStream_t) stream>>>(ids, n, map, mine, theirs);
    check("prompt_split");
}

void prompt_partial(const float* e, const int32_t* ids, const float* rw, int rows, int k, int width, float* part, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 prompt_partial: more than 16 slots a row");
    partial_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, ids, rw, k, width, part);
    check("prompt_partial");
}

void prompt_join(float* own, const float* part, int rows, int width, const float* norm, float eps, void* stream) {
    if (rows <= 0) return;
    join_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(own, part, width, norm, eps);
    check("prompt_join");
}

}  // namespace basalt::models::mistral5
