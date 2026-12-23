#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <random>

namespace basalt::test {

// Frozen hashes were measured with GCC 13 on Ubuntu x86-64. std::normal_distribution
// does not specify its algorithm or sample order. Even a different logf changes
// individual K/V half codes and hundreds of query bits before the first CUDA call.
// Keep the original polar draw and rounding here, not new hashes per host library.
class FrozenNormal {
    std::mt19937 rng{99};
    float uniform() { return 2.f * std::min(0x1p-32f * static_cast<float>(rng()), 0x1.fffffep-1f) - 1.f; }

    // Positive normal inputs only. Adapted from musl src/math/logf.c and logf_data.c.
    // Copyright (c) 2017-2018, Arm Limited. MIT License:
    // Permission is hereby granted, free of charge, to any person obtaining a copy
    // of this software and associated documentation files (the "Software"), to deal
    // in the Software without restriction, including without limitation the rights
    // to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    // copies of the Software, and to permit persons to whom the Software is
    // furnished to do so, subject to the following conditions:
    // The above copyright notice and this permission notice shall be included in all
    // copies or substantial portions of the Software.
    // THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    // IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    // FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    // AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    // LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    // OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    // SOFTWARE.
    static float log_radius(float radius) {
        static constexpr double table[][2] = {
            {0x1.661ec79f8f3bep+0, -0x1.57bf7808caadep-2}, {0x1.571ed4aaf883dp+0, -0x1.2bef0a7c06ddbp-2},
            {0x1.49539f0f010bp+0, -0x1.01eae7f513a67p-2}, {0x1.3c995b0b80385p+0, -0x1.b31d8a68224e9p-3},
            {0x1.30d190c8864a5p+0, -0x1.6574f0ac07758p-3}, {0x1.25e227b0b8eap+0, -0x1.1aa2bc79c81p-3},
            {0x1.1bb4a4a1a343fp+0, -0x1.a4e76ce8c0e5ep-4}, {0x1.12358f08ae5bap+0, -0x1.1973c5a611cccp-4},
            {0x1.0953f419900a7p+0, -0x1.252f438e10c1ep-5}, {1, 0},
            {0x1.e608cfd9a47acp-1, 0x1.aa5aa5df25984p-5}, {0x1.ca4b31f026aap-1, 0x1.c5e53aa362eb4p-4},
            {0x1.b2036576afce6p-1, 0x1.526e57720db08p-3}, {0x1.9c2d163a1aa2dp-1, 0x1.bc2860d22477p-3},
            {0x1.886e6037841edp-1, 0x1.1058bc8a07ee1p-2}, {0x1.767dcf5534862p-1, 0x1.4043057b6ee09p-2}};
        const auto bits = std::bit_cast<uint32_t>(radius);
        const uint32_t offset = bits - 0x3f330000u;
        const auto& row = table[(offset >> 19) & 15];
        const int exponent = static_cast<int32_t>(offset) >> 23;
        const double z = std::bit_cast<float>(bits - (offset & 0xff800000u));
        const double r = z * row[0] - 1, r2 = r * r;
        const double base = row[1] + exponent * 0x1.62e42fefa39efp-1;
        const double p = -0x1.00ea348b88334p-2 * r2 + (0x1.5575b0be00b6ap-2 * r - 0x1.ffffef20a4123p-2);
        return static_cast<float>(p * r2 + (base + r));
    }

public:
    void pair(float& a, float& b) {
        float x, y, radius;
        do {
            x = uniform();
            y = uniform();
            radius = x * x + y * y;
        } while (radius > 1 || radius == 0);
        const float scale = std::sqrt(-2.f * log_radius(radius) / radius);
        a = y * scale;
        b = x * scale;
    }
};

}  // namespace basalt::test
