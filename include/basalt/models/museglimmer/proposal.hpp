// Device proposal bank for one verified DFlash tree. The rank list and
// weights belong to the parent of each group of sibling proposals.
#pragma once

#include "basalt/kernels/draft_rejection.hpp"
#include <cstdint>

namespace basalt::kernels { struct DraftTree; }

namespace basalt::models::museglimmer {

constexpr int kSampleRows = 16;

struct SampledTree {
    int32_t tokens[kSampleRows];
    int32_t first[kSampleRows];
    int32_t ids[kSampleRows][kernels::kProposalTop];
    float weights[kSampleRows][kernels::kProposalTop];
    kernels::DraftChildren order[kSampleRows];
};

void sample_tree(const kernels::DraftTree* tree, const float* logprobs, const float* pairs, uint64_t seed,
                 int64_t pos, float temperature, SampledTree* out, void* stream);

}  // namespace basalt::models::museglimmer
