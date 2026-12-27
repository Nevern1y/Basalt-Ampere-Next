#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/expert_balance.hpp"

#include <cstdio>
#include <string>

namespace basalt::models::qwen4exp::serve {

struct RuntimePolicyInput {
    bool local = false;
    bool reproducible = false;
    bool xq_across = false;
    bool batch_adapt = false;
    bool df_on = false;
    bool adapt_swaps_given = false;
    bool adapt_every_given = false;
    bool pool_workers_given = false;
    bool no_pool = false;
    bool dense = false;
    bool complement_ready = false;
    int batch = 1;
    int sm_count = 0;
};

/// Single typed snapshot of qwen4exp's runtime/serving policy flags resolved once at startup.
struct RuntimePolicy {
    int sm_count = 0;
    bool pool_auto = false;
    bool completion_planner = false;
    bool queue_shadow = false;
    bool swap_auto = false;
    bool vram_value = false;
    bool own_prefill = false;
    bool host_stage_overlap = true;
    int host_stage_blocks = 8;

    template <typename FlagFn = double (*)(const char*, double)>
    static RuntimePolicy resolve(const RuntimePolicyInput& in, FlagFn flag_fn = &basalt::core::exp_flag) {
        RuntimePolicy p;
        p.sm_count = in.sm_count;
        p.pool_auto = in.local && !in.reproducible && !in.pool_workers_given && !in.no_pool && !in.dense &&
                      in.complement_ready && flag_fn("pool_auto", 0.0) != 0.0;
        p.queue_shadow = in.local && flag_fn("queue_shadow", 0.0) != 0.0;
        p.own_prefill = in.local && !in.dense && !in.reproducible && in.batch <= 1 && flag_fn("own_prefill", 0.0) != 0.0;
        p.swap_auto = in.local && in.batch_adapt && !in.reproducible && !in.adapt_swaps_given &&
                      !in.adapt_every_given && in.batch == 1 && in.df_on && flag_fn("swap_auto", 0.0) != 0.0;
        p.completion_planner = in.local && !in.reproducible && flag_fn("queue_cost", 0.0) != 0.0;
        p.vram_value = in.local && !in.reproducible && in.xq_across && flag_fn("vram_value", 0.0) != 0.0;
        p.host_stage_overlap = flag_fn("host_stage_overlap", 1.0) != 0.0;
        const int blocks_override = (int) flag_fn("host_stage_blocks", 0.0);
        p.host_stage_blocks = blocks_override > 0
                                  ? blocks_override
                                  : basalt::core::balance::default_stage_blocks(in.sm_count);
        return p;
    }

    std::string summary() const {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "policy: sm=%d stage_overlap=%d(%dblk) completion=%d shadow=%d swap_auto=%d vram_value=%d pool_auto=%d",
                      sm_count, (int) host_stage_overlap, host_stage_blocks, (int) completion_planner,
                      (int) queue_shadow, (int) swap_auto, (int) vram_value, (int) pool_auto);
        return buf;
    }
};

}  // namespace basalt::models::qwen4exp::serve
