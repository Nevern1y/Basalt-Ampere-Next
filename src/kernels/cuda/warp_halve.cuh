// src/kernels/cuda/warp_halve.cuh - several values a lane summed over the warp, the lanes sharing the sums out.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// The lanes Off apart swap halves of their 2 N values and add what comes back, then the same for N / 2 at Off / 2, down to v[0]; the
// distances left over sum v[0] alone. The pairs are those of a warp_sum of each value, so the bits are too, for about one shuffle a value
// instead of five. N is a template argument so that every index into v is a constant and v stays in registers.
template<int N, int Off>
__device__ __forceinline__ void warp_halve(float* v, int lane) {
    if constexpr (N > 0) {
        const bool upper = (lane & Off) != 0;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const float send = upper ? v[i] : v[i + N], keep = upper ? v[i + N] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, Off);
        }
        warp_halve<N / 2, Off / 2>(v, lane);
    } else {
#pragma unroll
        for (int o = Off; o > 0; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
    }
}

}  // namespace
}  // namespace basalt::kernels
