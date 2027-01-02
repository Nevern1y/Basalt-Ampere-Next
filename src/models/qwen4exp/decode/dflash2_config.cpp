// Host-only admission shared by planning and loading, before any device allocation.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_legacy.hpp"
#include "basalt/spec/dflash2_checks.hpp"

namespace basalt::core {
bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c,
                              std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = dflash2_int(*d, "layers", ok, "n_layers");
    c.block = dflash2_int(*d, "block", ok, "block_size");
    c.mask_id = dflash2_int(*d, "mask_token_id", ok);
    c.window = dflash2_int(*d, "window", ok, "sliding_window");
    c.n_head = dflash2_int(*d, "heads", ok, "n_head");
    c.n_kv = dflash2_int(*d, "kv_heads", ok, "n_head_kv");
    c.head_dim = dflash2_int(*d, "head_dim", ok);
    c.ff = dflash2_int(*d, "ff", ok, "intermediate_size");
    c.conv_group = dflash2_int(*d, "conv_group", ok, "conv_group_size");
    c.rank = dflash2_int(*d, "rank", ok, "selector_rank");
    c.top_k = dflash2_int(*d, "top_k", ok, "selector_top_k");
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps") ? d->get("eps") : d->get("rms_norm_eps");
    const Json* causal = d->get("causal") ? d->get("causal") : d->get("is_causal");
    const Json* t = d->get("mean_layers");
    c.hc_mean = t != nullptr;
    if (!t) t = d->get("target_layers");
    if (!t) t = d->get("target_layer_ids");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        // the windows add the n-gram rows to layer 0's streams before the tap, the prompt chunks after it
        if (c.hc_mean && x.u == 0) { err = "dflash2: layer 0 has no hc_mean"; return false; }
        c.targets.push_back((int) x.u);
    }
    if (!c.hc_mean && dflash2_legacy_flash_mean(g.n_embd, g.n_layers, *causal, c.targets)) c.hc_mean = true;
    if (c.block < 2 || c.block > Dflash2Config::kMaxBlock || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    if (!dflash2_shapes_bounded(g.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                                c.rank, c.window)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(g.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                            section_bytes)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

}  // namespace basalt::core
