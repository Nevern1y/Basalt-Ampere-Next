#pragma once
#include "basalt/core/diag.hpp"
#include "basalt/platform/file.hpp"
#include <chrono>
#include <cstdio>
#include <memory>

namespace basalt::core::window_trace {
using Clock = std::chrono::steady_clock;
inline long long us(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}
struct Layer {
    int cpu = 0, gpu = 0, bus = 0, peer = 0, jobs = 0, unique = 0, fetches = 0;
    long long ram = 0, file = 0, staged = 0, plan = 0, run = 0, wait = 0;
    long long activation = 0, dispatch = 0, route = 0, shared = 0, combine = 0;
    int workers = 0;
    long long shadow_cpu_us = 0, shadow_pcie_us = 0, shadow_delta_us = 0;
    int base_groups = 0, cost_groups = 0, cost_live = 0;
    long long attention = 0, hits = 0, pcie = 0, cpu_wait = 0;
    long long plan_wait = 0, stage_wait = 0;
    int job_width[8] = {};
    bool qsa = false, profiled = false;
};
struct WindowTrace {
    long long pos = 0, wall = 0, verify = 0, commit = 0, draft = 0, ple = 0;
    long long head_ns = 0;
    long long ple_prefetch = -1;   // distinguishes no call from a sub-microsecond submission
    int width = 0, offered = 0, accepted = 0, emitted = 0, kept = 0, slots = 0;
    int requests = 0, cache_hits = 0, layers = 0;
    bool device = false;
    const char* result = "error";
};
static_assert(sizeof(WindowTrace) < 1024);
struct Entry {
    WindowTrace w;
    Layer rows[64];
};
inline thread_local Entry* active = nullptr;
inline Layer* layer(long long index) {
    if (!active || index < 0 || index >= 64) return nullptr;
    if (active->w.layers <= index) active->w.layers = int(index + 1);
    return &active->rows[index];
}
// The command thread owns one bounded capture. No stream access or I/O inside a window.
class TraceSink {
    static constexpr int capacity = 256;
    std::unique_ptr<Entry[]> entries;
    std::FILE* file = nullptr;
    int used = 0, dropped = 0;
public:
    TraceSink() {
        const auto& d = diagnostics();
        if (!d.profile || d.draft_log.empty()) return;
        file = basalt::platform::open_file_utf8(d.draft_log + ".jsonl", "a");
        if (file) entries.reset(new Entry[capacity]);
    }
    WindowTrace* begin(long long pos, int width) {
        active = nullptr;
        if (!file) return nullptr;
        if (used == capacity) { ++dropped; return nullptr; }
        active = &entries[used++];
        active->w.pos = pos;
        active->w.width = width;
        return &active->w;
    }
    void continue_in_slot() {
        if (used) entries[used - 1].w.result = "admit";
    }
    static void emit(std::FILE* f, int ordinal, const Entry& entry) {
        const auto& w = entry.w;
        std::fprintf(f, "{\"window\":%d,\"pos\":%lld,\"width\":%d,\"offered\":%d,\"accepted\":%d,\"emitted\":%d,"
                     "\"kept\":%d,\"discarded\":%d,\"result\":\"%s\",\"slots\":%d,\"dm\":%d,\"wall_us\":%lld,"
                     "\"verify_us\":%lld,\"commit_call_us\":%lld,\"draft_call_us\":%lld,\"ple_gather_us\":%lld,"
                     "\"ple_prefetch_us\":%lld,\"ple_issued\":%d,\"ple_hits\":%d,\"head_pick_ns\":%lld,\"layers\":[",
                     ordinal, w.pos, w.width, w.offered, w.accepted, w.emitted, w.kept, w.width - w.kept, w.result,
                     w.slots, int(w.device), w.wall, w.verify, w.commit, w.draft, w.ple, w.ple_prefetch, w.requests, w.cache_hits, w.head_ns);
        for (int j = 0; j < w.layers; ++j) {
            const auto& l = entry.rows[j];
            std::fprintf(f, "%s{\"layer\":%d,\"cpu\":%d,\"gpu\":%d,\"pcie\":%d,\"peer\":%d,\"jobs\":%d,\"unique\":%d,"
                         "\"stage_groups\":%d,\"file_lookup_B\":%lld,\"ram_lookup_B\":%lld,\"staged_B\":%lld,"
                         "\"plan_us\":%lld,\"pool_us\":%lld,\"doorbell_us\":%lld,\"shadow_cpu_us\":%lld,\"shadow_pcie_us\":%lld,\"shadow_delta_us\":%lld,\"profiled\":%d,\"qsa\":%d,"
                         "\"base_groups\":%d,\"cost_groups\":%d,\"cost_live\":%d,"
                         "\"activation_us\":%lld,\"dispatch_us\":%lld,\"workers\":%d,\"hc_router_ns\":%lld,\"shared_quant_ns\":%lld,\"combine_ns\":%lld,"
                         "\"attention_ns\":%lld,\"gpu_hits_ns\":%lld,\"pcie_group_ns\":%lld,\"wait_cpu_ns\":%lld,"
                         "\"plan_wait_ns\":%lld,\"stage_wait_ns\":%lld,\"cpu_job_widths\":[%d,%d,%d,%d,%d,%d,%d,%d]}",
                         j ? "," : "", j, l.cpu, l.gpu, l.bus, l.peer, l.jobs, l.unique, l.fetches, l.file, l.ram,
                         l.staged, l.plan, l.run, l.wait, l.shadow_cpu_us, l.shadow_pcie_us, l.shadow_delta_us,
                         int(l.profiled), int(l.qsa), l.base_groups, l.cost_groups, l.cost_live, l.activation, l.dispatch, l.workers,
                         l.route, l.shared, l.combine, l.attention, l.hits, l.pcie, l.cpu_wait, l.plan_wait, l.stage_wait,
                         l.job_width[0], l.job_width[1], l.job_width[2], l.job_width[3],
                         l.job_width[4], l.job_width[5], l.job_width[6], l.job_width[7]);
        }
        std::fputs("]}\n", f);
    }
    ~TraceSink() {
        active = nullptr;
        if (!file) return;
        for (int i = 0; i < used; ++i) emit(file, i, entries[i]);
        std::fprintf(file, "{\"end_request\":true,\"windows\":%d,\"dropped\":%d}\n", used, dropped);
        std::fclose(file);
    }
};
} // namespace basalt::core::window_trace
