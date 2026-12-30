// Muse Glimmer GGUF AmpInteger projections. The source blocks stay in 16-row slabs.
#pragma once

#include <cstdint>

namespace basalt::models::museglimmer::atx {

inline constexpr int ait2 = 128, ait3 = 129, ait4 = 130, ai65 = 131, s4g64 = 152, aif25 = 155, aif35 = 157;

constexpr const char* name(int type) {
    switch (type) {
    case ait2: return "AIT2_U2_512";
    case ait3: return "AIT3_U2_512";
    case ait4: return "AIT4_U2_512";
    case ai65: return "AI65NL";
    case aif25: return "AIF25_V3";
    case aif35: return "AIF35_V3";
    default: return nullptr;
    }
}

constexpr bool supported(int type) { return name(type) != nullptr; }
constexpr bool is_s4g64(int type) { return type == s4g64; }
constexpr const char* s4g64_name() { return "S4G64_TEST"; }

constexpr uint64_t s4g64_bytes(int64_t rows, int64_t k) {
    if (rows <= 0 || k <= 0 || (rows % 16) != 0 || (k % 64) != 0) return 0;
    const uint64_t units = (uint64_t) (k / 64);
    if ((uint64_t) (rows / 16) > UINT64_MAX / 544 / units) return 0;
    return (uint64_t) (rows / 16) * units * 544;
}

// Logical bytes per row, not a byte stride: every block shares a scale header across 16 rows.
constexpr int row_bytes(int type, int k) {
    if (k <= 0 || k % 256) return 0;
    if (type >= ait2 && type <= ait4) return k % 512 ? 0 : (k / 512) * (130 + 64 * (type - ait2));
    if (type == ai65) return (k / 128) * 106;
    return (k / 256) * (type == aif25 ? 82 : type == aif35 ? 114 : 0);
}

enum class Activations : uint8_t { Fp16, Int8 };

// The normalized signed H256 is shared by projections that consume the very same input.
// Both layouts fit tokens*k half values. Keep the type and shape with the borrowed storage.
struct Rotated {
    const void* data;
    int k, tokens;
    Activations format;
    bool bf16;  // keep decode and prompt reductions independent of the number of neighbouring rows
};
[[nodiscard]] Rotated rotate_input(const void* input, bool bf16, int k, int tokens, void* scratch, void* stream,
                                   Activations format);

// `rotary` scatters the product, not the circular bitstream, into rotate-half order.
void product_rotated(int type, const void* weights, Rotated x, int outputs, float* dst, int stride, bool rotary, void* stream);
void product(int type, const void* weights, const void* input, bool bf16, int k, int outputs, int tokens,
             float* dst, int stride, bool rotary, void* scratch, void* stream, Activations format = Activations::Fp16);

// Signed INT4 convolution projection with FP32 accumulation (type 152, S4G64_TEST, 16x64 units of 544 B,
// seed=0 bent Rademacher D = 0xb81d1d478421de84 + 64-pt normalized FWHT).
// `scratch` holds tokens*k floats (rotated activations).
void s4g64_product(const void* weights, const void* input, bool bf16, int k, int outputs, int tokens,
                   float* dst, int stride, void* scratch, void* stream);

}  // namespace basalt::models::museglimmer::atx
