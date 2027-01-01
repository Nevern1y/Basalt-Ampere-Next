#include "basalt/kernels/hybrid_kv.cuh"
#include "basalt/core/tiered_lsa.hpp"

#include <climits>
#include <cmath>
#include <stdexcept>

namespace basalt::core {
namespace {
constexpr int D = 128;
using Page = kernels::hybrid::Record<D, false>;
constexpr unsigned all = 0xffffffffu;
__device__ int groups(const TieredKvView& v, int pos) {
    return HybridKvConfig{D, 1, 1, v.tile}.groups(pos);
}

__global__ void build_index(TieredKvView v, uint8_t* body, int first) {
    const int g = first + blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    uint8_t* p = (g < v.local ? body : v.host) + (int64_t(g) * v.page_heads + h) * Page::bytes;
    auto* sc = Page::scales(p);
    float lo = INFINITY, hi = -INFINITY, a = 0, b = 0;
    for (int r = 0; r < D; ++r) {
        const auto w = reinterpret_cast<unsigned*>(p)[Page::octet(r, d)];
        const int code = (w >> (4 * (d & 7))) & 15;
        const float x = __half2float(__float2half_rn(Page::dequant(sc, false, r, d, code)));
        lo = fminf(lo, x); hi = fmaxf(hi, x);
        if (r < D / 2) a += x; else b += x;
    }
    auto* index = reinterpret_cast<__half*>(v.index) + (int64_t(h) * v.pages + g) * 4 * D + d;
    index[0] = __float2half_rn(lo); index[D] = __float2half_rn(hi);
    index[2 * D] = __float2half_rn(a / 64); index[3 * D] = __float2half_rn(b / 64);
}

__device__ float sum_warp(float x) {
#pragma unroll
    for (int step = 16; step; step >>= 1) x += __shfl_xor_sync(all, x, step);
    return x;
}

// Queries have already absorbed the scale. Union over GQA heads rather than
// averaging cancelling queries. Each verification row owns its own causal mask.
__global__ void score_pages(TieredKvView v, const float* q, const int32_t* pos, int heads) {
    const int row = blockIdx.y, lane = threadIdx.x & 31, g = blockIdx.x * 4 + threadIdx.x / 32;
    const int count = groups(v, pos[row]);
    if (count <= v.resident || !v.layer || g >= count) return;
    float best = -INFINITY;
    for (int head = 0; head < heads; ++head) {
        const auto* index = reinterpret_cast<const __half*>(v.index) + (int64_t(head / (heads / v.heads)) * v.pages + g) * 4 * D;
        const auto* src = q + (row * heads + head) * D;
        float upper = 0, a = 0, b = 0;
#pragma unroll
        for (int d = lane; d < D; d += 32) {
            const float x = src[d];
            upper += x * __half2float(index[x < 0 ? d : D + d]);
            a += x * __half2float(index[2 * D + d]);
            b += x * __half2float(index[3 * D + d]);
        }
        upper = sum_warp(upper); a = sum_warp(a); b = sum_warp(b);
        const float score = (upper + fmaxf(a, b)) * .5f;
        best = isfinite(score) ? fmaxf(best, score) : INFINITY;
    }
    if (!lane) v.scores[row * v.pages + g] = best;
}

// A histogram over log scores. Retain the entire cutoff bin, including ties.
// The mass and entropy here refer to *block scores*, not actual attention mass.
__global__ void choose(TieredKvView v, const int32_t* pos) {
    __shared__ float maxima[256], sum[256], weighted[256];
    __shared__ int histogram[256], threshold;
    const int row = blockIdx.x, i = threadIdx.x;
    const int n = groups(v, pos[row]);
    if (n <= v.resident) return;
    const float* scores = v.scores + row * v.pages;
    const int words = (v.pages + 31) / 32;
    auto* mask = v.masks + row * words;
    float hi = -INFINITY;
    if (v.layer) for (int j = i; j < n; j += 256) hi = fmaxf(hi, scores[j]);
    maxima[i] = hi;
    histogram[i] = 0;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (i < step) maxima[i] = fmaxf(maxima[i], maxima[i + step]);
        __syncthreads();
    }
    const bool valid = v.layer && isfinite(maxima[0]);
    const auto bin = [&](int j) { return min(255, int(fminf(255.f, (maxima[0] - scores[j]) * 8))); };
    float z = 0, log_z = 0;
    if (valid) for (int j = i; j < n; j += 256) {
        const float delta = scores[j] - maxima[0], p = expf(delta);
        z += p; log_z += p * delta;
        atomicAdd(histogram + bin(j), 1);
    }
    sum[i] = z; weighted[i] = log_z;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (i < step) { sum[i] += sum[i + step]; weighted[i] += weighted[i + step]; }
        __syncthreads();
    }
    const float total = sum[0];
    if (!i) {
        atomicAdd(&v.counters->considered, (unsigned long long) n);
        atomicAdd(&v.counters->probes, 1ull);
        int keep = max(v.resident, (n + 3) / 4);
        threshold = 0;
        if (!valid || !(logf(total) - weighted[0] / total <= .80f * logf(float(n)))) {
            threshold = 255;
            if (v.layer) atomicAdd(&v.counters->diffuse, 1ull);
        } else {
            while (threshold < 255 && keep > histogram[threshold]) keep -= histogram[threshold++];
        }
    }
    __syncthreads();
    float mass = 0;
    if (threshold < 255) for (int j = i; j < n; j += 256)
        if (bin(j) <= threshold) mass += expf(scores[j] - maxima[0]);
    __syncthreads();
    sum[i] = mass;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (i < step) sum[i] += sum[i + step];
        __syncthreads();
    }
    // The cutoff is immutable once published. All warps see the same two
    // completed reductions; no lane rewrites a cutoff that peers still read.
    const bool expand = threshold < 255 && sum[0] < .90f * total;
    if (expand && !i) atomicAdd(&v.counters->expanded, 1ull);
    for (int j = i; j < ((n + 31) & ~31); j += 256) {
        const bool keep = j < n && (expand || threshold == 255 || bin(j) <= threshold || v.heavy[j]);
        const unsigned word = __ballot_sync(all, keep);
        if (!(i & 31)) {
            mask[j / 32] = word;
            atomicAdd(&v.counters->selected, (unsigned long long) __popc(word));
        }
        if (keep && j >= v.resident) atomicMax(v.wanted + j, pos[row] + 1);
    }
}

// The last row's four tile masses per sealed page, one array per query head.
// Pool over neighbouring pages so an important span can straddle a boundary.
__global__ void pool_observation(TieredKvView v, int n, int heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0;
    for (int h = 0; h < heads; ++h) {
        const float* mass = v.scores + h * v.pages * 4;
        for (int j = max(0, i - 1); j <= min(n - 1, i + 1); ++j)
            for (int t = 0; t < 4; ++t) sum += mass[j * 4 + t];
    }
    v.wanted[i] = __float_as_int(sum);
}
__global__ void mark_heavy(TieredKvView v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int own = v.wanted[i], keep = (n + 19) / 20;
    int above = 0;
    for (int j = 0; j < n && above < keep; ++j) above += v.wanted[j] > own || (v.wanted[j] == own && j < i);
    v.heavy[i] = above < keep;
}

// Stride is a transport optimization only. Recompute row masks even on a hit:
// selected misses can always be read in place, and the same target row sees
// the same pages in a one-row step, a verification window or after a rewind.
__global__ void stride(TieredKvView v, const float* q, const int32_t* pos, int heads, int rows) {
    const int i = threadIdx.x;
    __shared__ float xy[D], xx[D], yy[D];
    if (rows > 1 || groups(v, pos[0]) <= v.resident) {
        if (!i) v.anchor[0] = v.anchor[1] = 0;
        return;
    }
    auto* prior = reinterpret_cast<float*>(v.anchor + 2);
    const bool next = v.anchor[0] == pos[0];
    float dot = 0, norm = 0, base = 0;
    for (int j = i; j < heads * D; j += D) {
        const float x = q[j], y = next ? prior[j] : 0.f;
        dot += x * y; norm += x * x; base += y * y;
    }
    xy[i] = dot; xx[i] = norm; yy[i] = base;
    __syncthreads();
    for (int k = D / 2; k; k >>= 1) {
        if (i < k) { xy[i] += xy[i+k]; xx[i] += xx[i+k]; yy[i] += yy[i+k]; }
        __syncthreads();
    }
    const bool reuse = next && xy[0] > .95f * sqrtf(xx[0] * yy[0]);
    if (!i) {
        v.anchor[0] = reuse ? 0 : pos[0] + 1;
        v.anchor[1] = reuse;
        if (reuse) ++v.counters->reused;
    }
    if (!reuse) for (int j = i; j < heads * D; j += D) prior[j] = q[j];
}

// One four-way set per block. One retrieval for the union of the verification
// rows. Cache conflicts fall back to the immutable mapped record, never eviction
// from the history. A retained page outside this request is the LRU victim.
__global__ void retrieve(TieredKvView v, int rows, const int32_t* pos) {
    const int set = blockIdx.x, i = threadIdx.x, sets = gridDim.x;
    // Slot zero belongs to the protected prefix and cannot be an LRU entry.
    // Read the device directory even on graph replay after physical retirement.
    if (v.anchor[1] || !v.slots[0]) return;
    int n = 0;
    for (int r = 0; r < rows; ++r) n = max(n, groups(v, pos[r]));
    __shared__ int chosen;
    for (int g = v.resident + set; g < n; g += sets) {
        const int age = v.wanted[g];
        if (!age) continue;
        if (!i) {
            int found = v.slots[g] - 1;
            chosen = -1;
            if (found >= 0) {
                v.ages[found] = age;
                atomicAdd(&v.counters->hits, 1ull);
            } else {
                int oldest = INT_MAX;
                for (int k = set; k < v.capacity; k += sets) {
                    const int page = v.owners[k] - 1;
                    if (page < 0) { chosen = k; break; }
                    if (v.wanted[page] || v.heavy[page]) continue;
                    if (v.ages[k] < oldest) { oldest = v.ages[k]; chosen = k; }
                }
                if (chosen >= 0) {
                    if (v.owners[chosen]) v.slots[v.owners[chosen] - 1] = 0;
                    v.slots[g] = chosen + 1; v.owners[chosen] = g + 1; v.ages[chosen] = age;
                    atomicAdd(&v.counters->transfers, 1ull);
                } else atomicAdd(&v.counters->mapped, 1ull);
            }
        }
        __syncthreads();
        if (chosen >= 0) {
            const auto* src = reinterpret_cast<const uint4*>(v.host + (int64_t(g) * v.page_heads + v.layer * v.heads) * Page::bytes);
            auto* dst = reinterpret_cast<uint4*>(v.cache + int64_t(chosen) * v.heads * Page::bytes);
            for (int j = i; j < v.heads * Page::bytes / 16; j += blockDim.x) dst[j] = src[j];
        }
        __syncthreads();
    }
}
}  // namespace

TieredKvManager::~TieredKvManager() { if (archive_) cudaFreeHost(archive_); }

bool TieredKvManager::open(TieredKvConfig c, uint8_t* workspace, uint8_t* cache, std::string& error) {
    if (cudaHostAlloc(&archive_, c.host_bytes(), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&mapped_, archive_, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        error = "cannot register the hybrid KV archive in pinned RAM";
        return false;
    }
    cfg_ = c;
    work_ = workspace;
    uint8_t* index = work_ + c.stage_bytes();
    auto* counters = reinterpret_cast<LsaCounters*>(index + c.index_bytes());
    auto* slots = reinterpret_cast<int*>(index + c.index_bytes() + 256);
    auto* heavy = slots + c.map_bytes() / sizeof(int);
    auto* scores = reinterpret_cast<float*>(heavy + c.layers * c.pages);
    auto* masks = reinterpret_cast<uint32_t*>(scores + c.pages * c.score_rows);
    for (int l = 0; l < c.layers; ++l) {
        auto& v = layers_.emplace_back();
        v.host = mapped_; v.stage = work_; v.cache = cache + l * c.cache() * c.layer_bytes();
        v.index = reinterpret_cast<uint16_t*>(index + l * c.index_bytes() / c.layers);
        v.slots = slots; v.owners = slots + c.pages; v.ages = v.owners + c.cache();
        v.wanted = v.ages + c.cache(); v.anchor = v.wanted + c.pages;
        slots = v.anchor + 2 + 32 * c.width; v.heavy = heavy + l * c.pages;
        v.scores = scores; v.masks = masks; v.counters = counters;
        v.pages = c.pages; v.local = v.resident = c.resident; v.capacity = c.cache(); v.heads = c.heads;
        v.layer = l; v.page_heads = c.layers * c.heads;
        v.tile = c.tile;
    }
    return true;
}

bool TieredKvManager::reset(void* stream, bool clear_history) {
    const auto& v = layers_.front();
    const auto st = static_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(v.slots, 0, cfg_.map_bytes() + (clear_history ? cfg_.heavy_bytes() : 0), st) != cudaSuccess) return false;
    // -1 = primary, 0 = mapped archive, positive = one-based LRU slot.
    return !v.local || cudaMemset2DAsync(v.slots, cfg_.map_bytes() / cfg_.layers, 0xff,
                                         v.local * sizeof(int), cfg_.layers, st) == cudaSuccess;
}

bool TieredKvManager::stats(LsaCounters& result) const {
    return mapped_ && cudaMemcpy(&result, layers_.front().counters, sizeof result, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool index_sealed(const TieredKvView& v, uint8_t* body, int first, int count, void* stream) {
    build_index<<<dim3(count, v.page_heads), D, 0, (cudaStream_t) stream>>>(v, body, first);
    return cudaGetLastError() == cudaSuccess;
}

void protect_pages(const TieredKvView& v, int count, int heads, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    pool_observation<<<(count + 127) / 128, 128, 0, st>>>(v, count, heads);
    mark_heavy<<<(count + 127) / 128, 128, 0, st>>>(v, count);
}

void select_pages(const TieredKvView& v, const float* q, const int32_t* pos, int heads, int rows, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    if (auto e = cudaMemsetAsync(v.wanted, 0, v.pages * sizeof(int), st); e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
    stride<<<1, D, 0, st>>>(v, q, pos, heads, rows);
    if (v.layer) score_pages<<<dim3((v.pages + 3) / 4, rows), 128, 0, st>>>(v, q, pos, heads);
    choose<<<rows, 256, 0, st>>>(v, pos);
    retrieve<<<(v.capacity + 3) / 4, 128, 0, st>>>(v, rows, pos);
}
}  // namespace basalt::core
