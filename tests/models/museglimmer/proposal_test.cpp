// Verify the distribution after drawing siblings without replacement.
// The direct draws must cover the target even when it puts mass outside q.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/museglimmer/proposal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;
namespace mg = basalt::models::museglimmer;

namespace {
void check(bool ok, const char* message) {
    if (!ok) {
        std::printf("FAIL %s\n", message);
        std::exit(1);
    }
}
void gpu(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }

template<class T> struct Buffer {
    std::vector<T> host;
    T* dev = nullptr;
    explicit Buffer(int n) : host(n) { gpu(cudaMalloc(&dev, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(dev); }
    T& operator[](int i) { return host[i]; }
    void put() { gpu(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    void get() { gpu(cudaMemcpy(host.data(), dev, host.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
};

void tree_test() {
    constexpr int top = bk::kProposalTop, samples = 2048;
    Buffer<bk::DraftTree> shape(1);
    shape[0].n_nodes = 8;
    shape[0].tokens[0] = 100;
    const int parents[8] = {-1, 0, 0, 1, 1, 2, 0, 4};
    for (int i = 1; i < 8; ++i) {
        shape[0].parent[i] = parents[i];
        shape[0].depth[i] = shape[0].depth[parents[i]] + 1;
    }
    shape.put();
    Buffer<float> lp(3 * bk::kLogprobStride), scores(3 * top * top);
    for (int d = 0; d < 3; ++d) for (int j = 0; j < top; ++j) {
        int32_t id = d * top + j;
        std::memcpy(&lp[d * bk::kLogprobStride + 2 + 2 * j], &id, sizeof(id));
        for (int prior = 0; prior < top; ++prior)
            scores[(d * top + prior) * top + j] = d == 0 || j == prior ? 0.f : -10.f;
    }
    lp.put(); scores.put();
    Buffer<mg::SampledTree> result(samples);
    for (int i = 0; i < samples; ++i)
        mg::sample_tree(shape.dev, lp.dev, scores.dev, 7816, 90 + i, 0.7f, result.dev + i, nullptr);
    result.get();
    int hist[top]{};
    for (const auto& bank : result.host) {
        check(bank.tokens[0] == 100, "anchor changed");
        for (int u = 0; u < 8; ++u) {
            unsigned used = 0;
            int child = 0;
            for (int m = u + 1; m < 8; ++m) {
                if (parents[m] != u) continue;
                const int j = bank.order[u].rank[child];
                check(j < top && bank.order[u].node[child] == m, "wrong topology");
                check(!(used & (1u << j)), "repeated a sibling");
                used |= 1u << j;
                check(bank.tokens[m] == bank.ids[u][j], "draw and stored distribution disagree");
                if (!child) check(bank.first[u] == bank.tokens[m], "wrong first proposal");
                if (u) check(bank.weights[u][bank.tokens[u] % top] == 1.f, "wrong predecessor");
                ++child;
            }
            check(bank.order[u].node[child] == 0, "missing list terminator");
        }
        check(bank.tokens[1] >= 0 && bank.tokens[1] < top, "invalid root draw");
        ++hist[bank.tokens[1]];
    }
    for (int n : hist) check(std::abs(n - samples / top) < 70, "nonuniform root");
    std::printf("sampled trees %d, topology and conditional weights passed\n", samples);
}

void distribution(int top_k, int children) {
    constexpr int vocab = 128, r = 32, k = 6, rounds = 1536;
    const double target[] = {0.45, 0.28, 0.17, 0.10};
    const int ids[k] = {0, 1, 2, 4, 5, 6};
    const float weight[k] = {.16f, .22f, .05f, .11f, .16f, .30f};
    Buffer<float> logits(vocab * r), q(k * r);
    Buffer<int> qi(k * r), draft(r), picks(r);
    Buffer<bk::DraftChildren> order(r);
    std::fill(logits.host.begin(), logits.host.end(), -100.f);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < 4; ++j) logits[i * vocab + j] = float(std::log(target[j]));
        for (int j = 0; j < k; ++j) {
            qi[i * k + j] = ids[j];
            q[i * k + j] = weight[j];
        }
    }
    logits.put(); qi.put(); q.put();
    bk::SamplerParams p;
    p.top_k = top_k;
    p.top_p = 1.f;
    p.temperature = 1.f;
    p.seed = 4139;
    p.n_drawn = r;
    p.q_n = k;
    p.drafts = draft.dev;
    p.q_ids = qi.dev;
    p.q_p = q.dev;
    p.q_order = order.dev;
    p.q_tree_rows = children + 1;
    std::mt19937 rng(4811);
    int hist[4]{}, matched = 0;
    double direct = 0.;
    for (int trial = 0; trial < rounds; ++trial) {
        for (int i = 0; i < r; ++i) {
            std::array<double, k> w;
            std::copy(weight, weight + k, w.begin());
            // Draw more than the chosen prefix to test truncation.
            for (int c = 0; c < 4; ++c) {
                const int pick = std::discrete_distribution<int>(w.begin(), w.end())(rng);
                w[pick] = 0.;
                order[i].rank[c] = uint8_t(pick);
                order[i].node[c] = uint8_t(c + 1);
                if (c == 0) draft[i] = ids[pick];
                if (c < children && ids[pick] < 4) direct += target[ids[pick]];
            }
        }
        draft.put(); order.put();
        p.counter = uint64_t(trial) * r;
        bk::sample_tokens(logits.dev, r, vocab, nullptr, 0, p, picks.dev, nullptr);
        picks.get();
        for (int t = 0; t < r; ++t) {
            const int v = picks[t];
            check(0 <= v && v < 4, "token beyond target support");
            ++hist[v];
            for (int j = 0; j < children; ++j) matched += v == ids[order[t].rank[j]];
        }
    }
    const double n = rounds * r;
    double z = 0.;
    for (int j = 0; j < 4; ++j) {
        const double a = target[j];
        z = std::max(z, std::abs(hist[j] - n * a) / std::sqrt(n * a * (1. - a)));
    }
    std::printf("top_k %2d children %d N %.0f max_z %.3f matched %.4f independent %.4f\n",
                top_k, children, n, z, matched / n, direct / n);
    check(z < 6., "sample distribution differs from target");
    check(matched > direct + 0.04 * n, "speculation did not couple the proposals");
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    check(bk::sampler_wide_reserve(128, nullptr), "wide sampler allocation failed");
    tree_test();
    for (int k : {8, 64, 0}) for (int children : {1, 3}) distribution(k, children);
    return 0;
}
