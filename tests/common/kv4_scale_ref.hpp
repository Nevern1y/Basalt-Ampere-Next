// tests/common/kv4_scale_ref.hpp - the CPU reference of kv4_best_scale (basalt/kernels/kv_fp4.cuh), for the parity tests of
// every NVFP4 KV writer. A test passes its own E4M3 and E2M1 conversions.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace basalt::testing {

/// The scale byte of the 16 values at `x`. `code(float)` is the nearest E4M3 code of a positive value, `value(code)` its
/// value, `round(float)` the nearest E2M1 value. The kernel rounds each square and each sum to FP32; going through FP64
/// gives the same bits and cannot be contracted.
template <class Code, class Value, class Round>
inline uint8_t kv4_best_scale_ref(const float* x, Code code, Value value, Round round) {
    float amax = 0.f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[i]));
    const int base = (int) code(std::max(amax, 6.0f * 0.001953125f) / 6.0f);
    int best = base;
    float least = std::numeric_limits<float>::infinity();
    for (int k = -1; k <= 6; ++k) {
        const int c = std::min(std::max(base + k, 1), 0x7E);
        const float s = (float) value((uint8_t) c);
        float e[16];
        for (int i = 0; i < 16; ++i) {
            const double back = (double) round(std::min(std::max(x[i] / s, -6.0f), 6.0f)) * (double) s;
            const float r = (float) ((double) x[i] - back);
            e[i] = (float) ((double) r * (double) r);
        }
        for (int n = 8; n > 0; n >>= 1)
            for (int i = 0; i < n; ++i) e[i] = (float) ((double) e[2 * i] + (double) e[2 * i + 1]);
        if (e[0] < least) {
            least = e[0];
            best = c;
        }
    }
    return (uint8_t) best;
}

}  // namespace basalt::testing
