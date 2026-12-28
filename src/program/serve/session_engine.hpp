// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::program::serve {

/// Reserve before placing experts or at session startup. The server reuses an early reservation without
/// buying it again. A numeric limit too small for a save and one retained state is a configuration error.
std::optional<size_t> reserve_checkpoint_pool(const CommonOptions& o, size_t bytes, std::string& error);

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter,
                basalt::model::Started& started);

}  // namespace basalt::program::serve
