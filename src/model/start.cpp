// src/model/start.cpp - ModelAdapter::start, the start every session model runs (adapter.hpp).  Its own translation unit:
// only a program that starts a model (and links core, which places the bytes) pulls it in.
#include "basalt/core/load_progress.hpp"
#include "basalt/core/window_trace.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace basalt::model {

Result ModelAdapter::start(const LoadRequest& req, Started& out) const {
    std::unique_ptr<LoadedModel> m = make_model();
    if (!m) return {Status::NotImplemented, std::string(arch()) + ": this model runs its own start"};
    std::string err;
    core::Loader loader;
    // its copy streams on the main card (the current device) before the plan sizes anything there; a tier card's come with
    // its experts, after its slots are sized
    if (!loader.prepare({-1}, err)) return {Status::Error, std::string(arch()) + ": " + err};
    core::LoadPlan reads;
    std::vector<std::unique_ptr<ModelSession>> sessions;
    // destroyed before the model and the sessions: a start that left GPU work unconfirmed ends here, before their CUDA
    // teardown waits for that work
    const core::GpuLeftRunningExit left_running;
    core::LoadProgress::planning();
    using Timer = core::window_trace::Clock;
    const bool profile = core::diagnostics().profile;
    const auto t0 = profile ? Timer::now() : Timer::time_point{};
    if (Result r = m->plan(req, reads, sessions); !r.ok()) return r;
    const auto t1 = profile ? Timer::now() : Timer::time_point{};
    if (!core::place_start(loader, reads, err)) return {Status::Error, std::string(arch()) + ": reading the model failed: " + err};
    const auto t2 = profile ? Timer::now() : Timer::time_point{};
    if (Result r = m->attach(req, sessions); !r.ok()) return r;
    if (profile) basalt::log::info("basalt profile", "start: plan_us=%lld load_us=%lld attach_us=%lld",
                                   core::window_trace::us(t0, t1), core::window_trace::us(t1, t2), core::window_trace::us(t2, Timer::now()));
    // a model whose slots fill the memory left may make fewer than asked, never none or more
    if (sessions.empty() || sessions.size() > (size_t) std::max(req.sessions, 1))
        return {Status::Error, std::string(arch()) + ": the start made " + std::to_string(sessions.size()) + " sessions"};
    core::LoadProgress::complete();
    out.model = std::move(m);
    out.sessions = std::move(sessions);
    return {};
}

}  // namespace basalt::model
