// Capabilities of this build, shared by device checks, GPU selection and prompt splitting.
#pragma once

#include "basalt/build_archs.hpp"
#include <string>

namespace basalt::core {

inline bool cuda_cc_is_ours(int major, int minor) { return build_has_arch(major, minor); }

inline std::string cuda_cc_name() {
    if (!build_has_arch(8, 6)) return "sm_89";
    return build_has_arch(8, 9) ? "sm_86 and sm_89" : "sm_86";
}

}  // namespace basalt::core
