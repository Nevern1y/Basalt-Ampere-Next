// Check the proposal-independent residual multiplier against a full
// probability vector, including mass outside the draft vocabulary.
#include "basalt/kernels/draft_rejection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

namespace {
constexpr int kTop = basalt::kernels::kProposalTop;
using Draft = basalt::kernels::DraftChildren;
using Scores = std::array<double, kTop + 1>;
using Weights = std::array<float, kTop>;

bool check_rejection(const Draft& order, int width, int n, const Weights& weights, const Scores& p, const Scores& u) {
    // Reference stores the residual of each token separately.
    auto left = p;
    auto active = weights;
    int want = -1;
    for (int i = 0; i < n && order.node[i] && order.node[i] < width; ++i) {
        const int chosen = order.rank[i];
        const double total = std::accumulate(active.begin(), active.end(), 0.);
        const double remain = std::accumulate(left.begin(), left.end(), 0.);
        if (chosen >= n || active[chosen] <= 0.) break;
        const double debit = active[chosen] * remain / total;
        if (left[chosen] >= debit || u[i] * debit < left[chosen]) {
            want = chosen;
            break;
        }
        for (int j = 0; j < n; ++j) left[j] = std::max(0., left[j] - active[j] * remain / total);
        active[chosen] = 0.f;
    }
    double offset = 0.;
    const int got = basalt::kernels::accept_child(order, width, weights.data(), n,
        [&](int rank) { return p[rank]; }, [&](int i) { return u[i]; }, offset);
    if (got != want) return false;
    for (int j = 0; j < n; ++j) {
        const auto actual = std::max(0., p[j] - offset * weights[j]);
        if (std::abs(left[j] - actual) > 2e-13) return false;
    }
    return true;
}
}  // namespace

int main() {
    std::mt19937 rng(217135);
    int checks = 0;
    for (int n = 1; n <= kTop; ++n) {
        for (int trial = 0; trial < 400; ++trial) {
            Draft order{};
            Weights w{};
            Scores p{}, uniforms{};
            for (int j = 0; j < n; ++j) {
                w[j] = trial % 11 == 0 ? 1.f : float(1 + rng() % 8192);
                p[j] = trial % 17 ? double(rng() % 131) : 0.;
                uniforms[j] = trial % 3 ? std::generate_canonical<double, 32>(rng) : .999999999;
                order.rank[j] = static_cast<uint8_t>(j);
                order.node[j] = static_cast<uint8_t>(j + 1);
            }
            p[n] = trial % 7 == 0 ? 0. : double(rng() % 151);
            double sum = std::accumulate(p.begin(), p.end(), 0.);
            if (sum == 0.) p[n] = sum = 1.;
            for (auto& x : p) x /= sum;
            std::shuffle(order.rank, order.rank + n, rng);
            for (int width = 1; width <= n + 1; ++width) {
                if (!check_rejection(order, width, n, w, p, uniforms)) {
                    std::printf("FAIL residual n=%d trial=%d width=%d\n", n, trial, width);
                    return 1;
                }
                ++checks;
            }
        }
    }
    std::printf("%d sibling rejection and residual checks passed\n", checks);
    return 0;
}
