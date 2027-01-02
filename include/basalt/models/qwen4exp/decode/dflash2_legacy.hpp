// include/basalt/models/qwen4exp/decode/dflash2_legacy.hpp - telling an older Flash-Next pack's DFlash 2 record apart (host only).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

namespace basalt::core {

/// Before mean_layers, the non-causal Flash-Next drafter listed its stream means as ordinary targets.
/// Match its ordered projection inputs so other non-causal drafters keep their block-input taps.
inline bool dflash2_legacy_flash_mean(int64_t width, int64_t layers, const Json& causal, const std::vector<int>& targets) {
    constexpr int taps[] = {5, 15, 25, 35, 45};
    return width == models::qwen4exp::kFlash.embd && layers == 48 && causal.type == Json::Type::Bool && !causal.b &&
           std::equal(targets.begin(), targets.end(), std::begin(taps), std::end(taps));
}

}  // namespace basalt::core
