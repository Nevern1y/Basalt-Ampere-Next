// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// Ada fork: that capability is 8.9. Upstream reads 12.0 (discrete Blackwell) or 12.1 (the integrated Blackwell
// of a system-on-chip); here the build sets BASALT_CUDA_CC to 89 (cmake/target_arch.cmake) and every "is this card
// ours" check reads these names, so no file spells the number.
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 86
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 86 on Ampere RTX 30-series (89 on Ada)
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) {
    return (major == kCudaCCMajor && minor == kCudaCCMinor) ||
           (major == 8 && (minor == 6 || minor == 9));
}

/// "sm_89", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "8.9", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

}  // namespace basalt::core
