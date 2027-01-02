// include/basalt/core/q8_bf16.hpp - GGML Q8_0 blocks as nearest-even BF16, for kernels that read BF16 directly.
#pragma once

#include "basalt/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>

namespace basalt::core {

/// `blocks` blocks of ggml's block_q8_0 (a fp16 scale then 32 int8 values, 34 bytes each) -> their values as BF16,
/// rounded to nearest even (64 bytes per block). NaN payloads stay NaNs.
inline void q8_0_to_bf16(const uint8_t* src, uint64_t blocks, uint8_t* dst) {
    for (uint64_t b = 0; b < blocks; ++b) {
        uint16_t scale_bits;
        std::memcpy(&scale_bits, src + b * 34, 2);
        const float scale = kernels::f32_from_f16(scale_bits);
        for (int i = 0; i < 32; ++i) {
            const int8_t q = static_cast<int8_t>(src[b * 34 + 2 + i]);
            const float v = scale * static_cast<float>(q);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            const uint16_t h = (bits & 0x7fffffffu) > 0x7f800000u
                ? static_cast<uint16_t>((bits >> 16) | 0x0040u)
                : static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            std::memcpy(dst + b * 64 + i * 2, &h, 2);
        }
    }
}

}  // namespace basalt::core
