#include "basalt/models/qwen4exp/kernels/draft_index.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels::draft_index {
namespace {
struct Block { __half scale; int8_t code[32]; };
static_assert(sizeof(Block) == 34);
constexpr int warps = 8;

__global__ void claim(const int32_t* ids, int n, int32_t* owner) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ids[i] >= 0) atomicMin(owner + ids[i], i);
}

// Read one adjacent block per warp. Increasing IDs in each warp, then a
// reduction with an explicit tie-break: no dependence on GPU arrival order.
__global__ void invert(const Block* head, int vocab, const int32_t* owner, int32_t* index) {
    __shared__ float scores[2][warps][32];
    __shared__ int ids[2][warps][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int block = blockIdx.x, shard = blockIdx.y;
    float best[2] = {};
    int id[2] = {-1, -1};
    for (int t = shard + shards * warp; t < vocab; t += shards * warps) {
        if (owner[t] < vocab) continue;
        const Block& b = head[(size_t) t * (width / 32) + block];
        const float v = __half2float(b.scale) * (float) b.code[lane];
        if (v > best[0]) { best[0] = v; id[0] = t; }
        if (-v > best[1]) { best[1] = -v; id[1] = t; }
    }
    for (int sign = 0; sign < 2; ++sign) {
        scores[sign][warp][lane] = best[sign];
        ids[sign][warp][lane] = id[sign];
    }
    __syncthreads();
    if (warp >= 2) return;
    float score = 0;
    int token = -1;
    for (int w = 0; w < warps; ++w) {
        const float v = scores[warp][w][lane];
        const int t = ids[warp][w][lane];
        if (v > score || (v == score && t < token)) { score = v; token = t; }
    }
    index[(warp * width + block * 32 + lane) * shards + shard] = token;
}

// One warp per contiguous stripe, one posting list per winning dimension.
__global__ void probe(const float* hidden, const int32_t* index, int32_t* out) {
    const int i = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x & 31;
    const float* h = hidden + (i / probes) * width;
    constexpr int stripe = width / probes;
    const int begin = (i % probes) * stripe;
    float best = 0;
    int dim = width;
    for (int j = begin + lane; j < begin + stripe; j += 32) {
        const float v = h[j];
        if (fabsf(v) > best) { best = fabsf(v); dim = j; }
    }
    for (int off = 16; off; off >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, best, off);
        const int j = __shfl_xor_sync(0xffffffffu, dim, off);
        if (v > best || (v == best && j < dim)) { best = v; dim = j; }
    }
    if (lane < shards) {
        int token = -1;
        if (best > 0) token = index[(dim + (h[dim] < 0 ? width : 0)) * shards + lane];
        out[i * shards + lane] = token;
    }
}

__global__ void prune(int32_t* ids, int first, int n, const int32_t* owner) {
    const int i = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ids[i] >= 0 && owner[ids[i]] != i) ids[i] = -1;
}
}  // namespace

bool build(const void* head, int vocab, const int32_t* base, int nbase, int32_t* index, int32_t* owner, void* stream) {
    const auto s = (cudaStream_t) stream;
    if (cudaMemsetAsync(owner, 0x7f, vocab * sizeof(int32_t), s) != cudaSuccess) return false;
    claim<<<(nbase + 255) / 256, 256, 0, s>>>(base, nbase, owner);
    invert<<<dim3(width / 32, shards), 256, 0, s>>>((const Block*) head, vocab, owner, index);
    return cudaGetLastError() == cudaSuccess;
}

bool query(const float* hidden, int columns, const int32_t* index, int32_t* owner, int vocab,
           int32_t* tail, int context, void* stream) {
    const auto s = (cudaStream_t) stream;
    const int n = context + extra_rows(columns);
    if (cudaMemsetAsync(owner, 0x7f, vocab * sizeof(int32_t), s) != cudaSuccess) return false;
    probe<<<columns * probes / warps, 256, 0, s>>>(hidden, index, tail + context);
    claim<<<(n + 255) / 256, 256, 0, s>>>(tail, n, owner);
    prune<<<(extra_rows(columns) + 255) / 256, 256, 0, s>>>(tail, context, n, owner);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace basalt::kernels::draft_index
