// Conditional draws from a sparse proposal. All probabilities of tokens
// outside the proposal remain untouched until the final normalization.
#pragma once

#include <cstdint>

namespace basalt::kernels {

constexpr int kProposalTop = 16;

struct DraftChildren {
    // Children in draw order. A zero node ends the row. Shrinking a
    // verification window drops a suffix of the list.
    uint8_t node[kProposalTop];
    uint8_t rank[kProposalTop];
};

#ifdef __CUDACC__
#define BASALT_REJECT_HD __host__ __device__
#else
#define BASALT_REJECT_HD
#endif

// Sample siblings without replacement. After each rejected proposal
// subtract q scaled to the current residual mass and clamp at zero.
// Each rejected token has zero probability at that point. Removing it
// from later proposals therefore changes only their normalizer.
//
// Consequently the remaining mass of token j is max(0, p[j] - s*w[j])
// for a single running scale s, even for the removed tokens. No per-lane
// arrays or full-vocabulary renormalizations are needed.
template<class Target, class Keep>
BASALT_REJECT_HD inline int accept_child(const DraftChildren& list, int width, const float* weights, int count,
                                         Target target, Keep keep, double& scale) {
    double mass = 1.;
    scale = 0.;
    if (count < 1 || count > kProposalTop) return -1;
    unsigned used = 0;
    for (int i = 0; i < count && list.node[i] && list.node[i] < width; ++i) {
        const int chosen = list.rank[i];
        double sum = 0.;
        for (int j = 0; j < count; ++j)
            if (!(used & (1u << j))) sum += weights[j];
        if (chosen >= count || (used & (1u << chosen)) || !(sum > 0.) || !(weights[chosen] > 0.)) break;
        const double factor = mass / sum;
        const double q = weights[chosen] * factor;
        const double left = target(chosen) - scale * weights[chosen];
        if (left >= q || keep(i) * q < left) return chosen;
        used |= 1u << chosen;
        scale += factor;
        double overlap = 0.;
        for (int j = 0; j < count; ++j) {
            const double p = target(j), take = weights[j] * scale;
            overlap += take < p ? take : p;
        }
        mass = 1. - overlap;
        if (!(mass > 0.)) break;
    }
    return -1;
}

#undef BASALT_REJECT_HD

}  // namespace basalt::kernels
