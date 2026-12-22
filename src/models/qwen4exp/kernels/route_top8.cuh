#pragma once
#include "basalt/core/diag.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace basalt::kernels {

// The 256-expert top-8 has eight nonnegative softmax probabilities per lane. At least one
// is live before each pick. Signed MAX orders their bits, and MIN resolves ties by full ID.
__device__ __forceinline__ void route_top8(float (&v)[8], int lane, int* ids, float& selected, float& sum) {
    constexpr unsigned mask = 0xffffffffu;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = v[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) best = fmaxf(best, v[i]);
        best = __int_as_float(__reduce_max_sync(mask, __float_as_int(best)));
        int winner = 256;
#pragma unroll
        for (int i = 7; i >= 0; --i) if (v[i] == best) winner = i * 32 + lane;
        winner = __reduce_min_sync(mask, winner);
#pragma unroll
        for (int i = 0; i < 8; ++i) if (winner == i * 32 + lane) v[i] = -CUDART_INF_F;
        if ((winner & 31) == lane) sum += best;  // preserve the original winning-lane sum
        if (rank == lane) { ids[rank] = winner; selected = best; }
    }
}

}  // namespace basalt::kernels
