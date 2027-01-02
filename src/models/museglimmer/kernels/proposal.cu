// Stochastic sibling proposals inspired by Ember Engine (MIT, Copyright
// (c) 2026 Kryzern). See THIRD_PARTY_LICENSES. Basalt's fixed tree decides
// the topology before any random draws, including the width and all prefixes.
#include "basalt/models/museglimmer/proposal.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/logprobs.hpp"
#include <stdexcept>
#include "../../../kernels/cuda/philox.cuh"

#include <cuda_runtime.h>

namespace basalt::models::museglimmer {
namespace {
namespace bk = basalt::kernels;
constexpr int top = bk::kProposalTop;

// Each parent's scores are conditioned on its actual sampled predecessor.
// Drawing a prefix without replacement gives the same law regardless of
// the number of children that later fit in the verification window.
__device__ __forceinline__ void build_proposals(const bk::DraftTree& tree, const float* lp, const float* pairs,
                                               uint64_t seed, uint64_t start, float beta, SampledTree& out) {
    const int lane = threadIdx.x;
    __shared__ int rank[kSampleRows];
    __shared__ float weight[top];
    __shared__ int id[top];
    if (tree.n_nodes < 1 || tree.n_nodes > kSampleRows) {
        if (!lane) out.tokens[0] = -1;
        return;
    }
    if (lane < kSampleRows) {
        rank[lane] = 0;
        out.first[lane] = -1;
        out.tokens[lane] = lane < tree.n_nodes ? tree.tokens[lane] : -1;
    }
    __syncwarp();
    const int n = tree.n_nodes;
    for (int u = 0; u < n; ++u) {
        auto& order = out.order[u];
        if (lane < top) {
            order.node[lane] = 0;
            order.rank[lane] = 0;
            out.ids[u][lane] = -1;
            out.weights[u][lane] = 0.f;
        }
        unsigned kids = __ballot_sync(0xffffffffu, lane > u && lane < n && tree.parent[lane] == u);
        if (!kids) continue;
        const int depth = tree.depth[u];
        const float* row = lp + depth * bk::kLogprobStride;
        const int token = lane < top ? __float_as_int(row[2 + 2 * lane]) : -1;
        const float score = token >= 0 ? pairs[(depth * top + rank[u]) * top + lane] : -INFINITY;
        float best = score;
#pragma unroll
        for (int b = 16; b; b /= 2) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, b));
        if (lane < top) {
            const float p = isfinite(score) ? expf(fmaxf(-30.f, (score - best) * beta)) : 0.f;
            id[lane] = out.ids[u][lane] = token;
            weight[lane] = out.weights[u][lane] = p;
        }
        __syncwarp();
        if (!lane) {
            int step = 0;
            while (kids) {
                const int child = __ffs(kids) - 1;
                kids &= kids - 1;
                double total = 0.;
                for (int j = 0; j < top; ++j) total += weight[j];
                double threshold = bk::philox_uniform(seed, start + child, bk::kPhiloxDraft) * total;
                int pick = -1;
                for (int j = 0; j < top; ++j) {
                    if (!(weight[j] > 0.f)) continue;
                    pick = j;
                    if (threshold < weight[j]) break;
                    threshold -= weight[j];
                }
                if (pick < 0) { out.tokens[0] = -1; break; }
                if (!step) out.first[u] = id[pick];
                order.node[step] = uint8_t(child);
                order.rank[step++] = uint8_t(pick);
                out.tokens[child] = id[pick];
                rank[child] = pick;
                weight[pick] = 0.f;
            }
        }
        __syncwarp();
    }
}

__global__ void propose(const bk::DraftTree* tree, const float* lp, const float* pairs, uint64_t seed,
                        uint64_t start, float beta, SampledTree* out) {
    build_proposals(*tree, lp, pairs, seed, start, beta, *out);
}
}  // namespace

void sample_tree(const kernels::DraftTree* tree, const float* logprobs, const float* pairs, uint64_t seed,
                 int64_t pos, float temperature, SampledTree* out, void* stream) {
    if (!tree || !logprobs || !pairs || !out || pos < 0 || !(temperature > 0.f))
        throw std::invalid_argument("museglimmer: invalid stochastic tree");
    // Sharpen only the proposal, not the target.
    const float beta = 2.f / fmaxf(0.1f, temperature);
    propose<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(tree, logprobs, pairs, seed, uint64_t(pos) * kSampleRows, beta, out);
}
}  // namespace basalt::models::museglimmer
