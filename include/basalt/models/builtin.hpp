// include/basalt/models/builtin.hpp - the composition root: registers every model adapter that ships.
// Programs call it once at startup; shared libraries never do.
#pragma once

#include "basalt/program/model_registry.hpp"

namespace basalt::model { class ModelAdapter; }
namespace basalt::program { struct CommonOptions; }

namespace basalt::models {
void register_builtin_models();
/// Registers the table of supported models with the model registry (register_builtin_models does it too); data only, so it
/// needs none of the models built.
void register_model_table();

/// Header-only inspection outcome. No CUDA context, weight reads or session construction.
struct PackCheck {
    const model::ModelAdapter* adapter = nullptr;
    program::PackIdentity identity;
    std::string arch, prefix, code, error;
    int64_t layers = 0, width = 0, experts = 0;
    bool single_gpu = false;
    bool mtp = false, dflash2 = false, vision = false;
    bool atx = false;
    uint64_t idle_stage_cells = 0;
    std::string drafter;
};
PackCheck check_pack(const std::string& path);
std::string capabilities_json(const PackCheck* pack);
/// Reconcile the requested flags with the pack, before device selection.
std::string check_pack_flags(const PackCheck& pack, program::CommonOptions& options);
}
