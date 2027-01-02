// src/models/mistral5/kernels/kv_reference.hpp - the host reference of the sparse attention's cache rows (KvFmt), for its two
// parity tests: every format read back in FP64, and the bytes the store writes for a part held as NVFP4.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include "../../../../tests/common/kv4_scale_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::models::mistral5::kvref {

inline double e4m3_value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double a = e ? std::ldexp(8.0 + m, e - 10) : std::ldexp((double) m, -9);
    return c & 0x80 ? -a : a;
}
/// The nearest E4M3 code of a value >= 0, a tie to the even one, at most 448.
inline uint8_t e4m3_code(float v) {
    int best = 0;
    for (int c = 1; c <= 0x7E; ++c) {
        const double d = std::fabs(e4m3_value((uint8_t) c) - v), b = std::fabs(e4m3_value((uint8_t) best) - v);
        if (d < b || (d == b && !(c & 1))) best = c;
    }
    return (uint8_t) best;
}
inline double e2m1_value(uint8_t c) {
    constexpr double mag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -mag[c & 7] : mag[c & 7];
}
/// The nearest E2M1 code, a tie to the even one, bit 3 the sign.
inline uint8_t e2m1_code(float v) {
    const double a = std::fabs(v);
    int best = 0;
    for (int c = 1; c < 8; ++c) {
        const double d = std::fabs(e2m1_value((uint8_t) c) - a), b = std::fabs(e2m1_value((uint8_t) best) - a);
        if (d < b || (d == b && !(c & 1))) best = c;
    }
    return (uint8_t) (best | (std::signbit(v) ? 8 : 0));
}

/// The normalized 256-point Hadamard transform, the kernel's pairs in the kernel's order (its bits, in FP32).
template <class T>
inline void hadamard256(T* v) {
    for (int h = 1; h < kSdsaHeadDim; h <<= 1)
        for (int i = 0; i < kSdsaHeadDim; ++i)
            if (!(i & h)) {
                const T a = v[i], b = v[i | h];
                v[i] = a + b;
                v[i | h] = a - b;
            }
    for (int i = 0; i < kSdsaHeadDim; ++i) v[i] *= (T) 0.0625;
}

inline KvFmt part_fmt(KvFmt f, int part) { return part ? value_fmt(f) : key_fmt(f); }

/// The 256 values of part 0 (key) or 1 (value) of a row as stored: NVFP4 ones still turned.
template <class T>
inline void stored_part(const uint8_t* row, int part, KvFmt fmt, T* out) {
    const uint8_t *codes = row + kv_codes_at(fmt, part), *scales = row + kv_scales_at(fmt, part);
    for (int i = 0; i < kSdsaHeadDim; ++i) switch (part_fmt(fmt, part)) {
        case KvFmt::Bf16: {
            uint16_t b;
            std::memcpy(&b, codes + 2 * i, 2);
            const uint32_t u = (uint32_t) b << 16;
            float f;
            std::memcpy(&f, &u, 4);
            out[i] = f;
            break;
        }
        case KvFmt::Nvfp4:
            out[i] = (T) (e2m1_value((codes[i / 2] >> (4 * (i & 1))) & 15) * e4m3_value(scales[i / 16]));
            break;
        default: {
            float s;
            std::memcpy(&s, scales + 4 * (i >> 7), 4);
            out[i] = (T) ((part_fmt(fmt, part) == KvFmt::Fp8 ? e4m3_value(codes[i]) : (double) (int8_t) codes[i]) * (double) s);
        }
    }
}
/// The same in the model's own channels.
inline void read_part(const uint8_t* row, int part, KvFmt fmt, double out[kSdsaHeadDim]) {
    stored_part(row, part, fmt, out);
    if (part_fmt(fmt, part) == KvFmt::Nvfp4) hadamard256(out);
}

/// Whether part `part` of `row` holds exactly the bytes of the values x (a part stored as NVFP4), and in *worse_than_max6
/// the groups whose squared error exceeds that of the plain scale, the largest magnitude / 6.
inline bool nvfp4_bytes_match(const uint8_t* row, int part, KvFmt fmt, const float* x, int* worse_than_max6) {
    float v[kSdsaHeadDim];
    std::copy(x, x + kSdsaHeadDim, v);
    hadamard256(v);
    const uint8_t *codes = row + kv_codes_at(fmt, part), *scales = row + kv_scales_at(fmt, part);
    const auto round = [](float a) { return e2m1_value(e2m1_code(a)); };
    const auto error = [&](const float* g, uint8_t scale) {
        const double s = e4m3_value(scale);
        double e = 0;
        for (int i = 0; i < 16; ++i) {
            const double r = g[i] - s * round((float) std::min(std::max(g[i] / s, -6.0), 6.0));
            e += r * r;
        }
        return e;
    };
    bool same = true;
    for (int g = 0; g < kSdsaHeadDim / 16; ++g) {
        const float* w = v + 16 * g;
        const uint8_t sb = testing::kv4_best_scale_ref(w, e4m3_code, e4m3_value, round);
        same = same && scales[g] == sb;
        const float s = (float) e4m3_value(sb);
        for (int i = 0; i < 16; ++i) {
            const uint8_t want = e2m1_code(std::min(std::max(w[i] / s, -6.0f), 6.0f));
            same = same && ((codes[8 * g + i / 2] >> (4 * (i & 1))) & 15) == want;
        }
        float amax = 0;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(w[i]));
        const uint8_t plain = e4m3_code(std::max(amax, 6.0f / 512) / 6);
        if (error(w, scales[g]) > error(w, plain) * (1 + 1e-6)) ++*worse_than_max6;
    }
    return same;
}

}  // namespace basalt::models::mistral5::kvref
