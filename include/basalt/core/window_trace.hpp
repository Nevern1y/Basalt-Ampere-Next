#pragma once
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include <cerrno>
#include <system_error>
#include "basalt/platform/file.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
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
// Disjoint intervals on one stream. Transfer and compute timelines may overlap.
enum class Stage : uint8_t { idle, h2d, refill, consumed, ready, projection, attention, gate_up, down, head,
                             draft, selector, sample, compact, commit, count };
struct Dense {
    std::array<double, (size_t) Stage::count> ms{};
    uint64_t h2d = 0, refill = 0, cached = 0, resident = 0, wasted = 0, generation = 0, scratch = 0, loan = 0;
    long long enqueue_us = 0, kv_us = 0, reclaim_us = 0, workspace_us = 0;
    unsigned transfers = 0, dropped = 0, pending = 0;
    uint64_t local = 0, shared = 0, local_budget = 0, shared_budget = 0;
    double first_ms = 0, last_ms = 0, overlap_ms = 0;
};
struct WindowTrace {
    long long pos = 0, wall = 0, verify = 0, commit = 0, draft = 0, ple = 0;
    long long head_ns = 0;
    long long ple_prefetch = -1;   // distinguishes no call from a sub-microsecond submission
    int width = 0, offered = 0, accepted = 0, emitted = 0, kept = 0, slots = 0;
    int requests = 0, cache_hits = 0, layers = 0;
    int used = 0, dropped_layers = 0;
    long long emit_us = 0;
    const char* phase = "decode";
    const char* proposal = "linear";
    int shadow = 0, depth = 0;
    double expected[3]{-1, -1, -1}, prices[3]{-1, -1, -1};
    Dense dense;
    bool device = false;
    const char* result = "error";
};
static_assert(sizeof(WindowTrace) < 1024);
// Post-pick work can still be in flight when the sampler returns. Keep the stamps with
// their own entry until block flush, never with the next caller of the shared ring.
struct Deferred {
    virtual void collect(Dense&) noexcept = 0;
    virtual ~Deferred() = default;
};
struct Entry {
    WindowTrace w;
    Layer rows[128];
    std::unique_ptr<Deferred> tail;
};
inline thread_local Entry* active = nullptr;
inline Layer* layer(long long index) {
    if (!active || index < 0) return nullptr;
    if ((uint64_t) index >= std::size(active->rows)) { ++active->w.dropped_layers; return nullptr; }
    if (active->w.layers <= index) active->w.layers = int(index + 1);
    return &active->rows[index];
}
// The command thread drains full blocks between windows. Keep an explicit footer even on a short final block.
class TraceSink {
    static constexpr int capacity = 32;
    std::unique_ptr<Entry[]> entries;
    std::FILE* file = nullptr;
    int used = 0, written = 0, dropped = 0, lost_layers = 0;
    void flush() {
        for (int i = 0; i < used; ++i) {
            if (auto& tail = entries[i].tail) {
                tail->collect(entries[i].w.dense);
                tail.reset();
            }
            lost_layers += entries[i].w.dropped_layers;
            emit(file, written, entries[i]);
            if (std::ferror(file)) ++dropped;
            else ++written;
        }
        used = 0;
    }
public:
    TraceSink() {
        const auto& d = diagnostics();
        if (!d.profile || d.draft_log.empty()) return;
        file = basalt::platform::open_file_utf8(d.draft_log + ".jsonl", "a");
        if (file) entries.reset(new Entry[capacity]);
        else log::warn("basalt", "opening window trace: %s", std::generic_category().message(errno).c_str());
    }
    WindowTrace* begin(long long pos, int width) {
        active = nullptr;
        if (!file) return nullptr;
        if (used == capacity) flush();
        active = &entries[used++];
        if (written || dropped) *active = Entry{};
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
                     "\"ple_prefetch_us\":%lld,\"ple_issued\":%d,\"ple_hits\":%d,\"head_pick_ns\":%lld,",
                     ordinal, w.pos, w.width, w.offered, w.accepted, w.emitted, w.kept, w.width - w.kept, w.result,
                     w.slots, int(w.device), w.wall, w.verify, w.commit, w.draft, w.ple, w.ple_prefetch, w.requests, w.cache_hits, w.head_ns);
        std::fprintf(f, "\"phase\":\"%s\",\"used_matches\":%d,\"retained_path_length\":%d,\"rejected_rows\":%d,"
                        "\"emit_us\":%lld,\"dropped_layers\":%d,", w.phase, w.used, w.kept, w.width - w.kept, w.emit_us, w.dropped_layers);
        std::fprintf(f, "\"proposal\":\"%s\",\"path_cap\":%d,\"shadow_width\":%d,\"useful_8_16_32\":[%.5f,%.5f,%.5f],"
                        "\"cost_ms_8_16_32\":[%.5f,%.5f,%.5f],", w.proposal, w.depth, w.shadow, w.expected[0], w.expected[1],
                     w.expected[2], w.prices[0], w.prices[1], w.prices[2]);
        const auto& d = w.dense;
        if (d.generation || d.dropped || d.transfers) {
            const double dma = d.ms[(size_t) Stage::h2d] + d.ms[(size_t) Stage::refill];
            if (d.local_budget || d.shared_budget)
                std::fprintf(f, "\"dxgi_local_B\":%llu,\"dxgi_nonlocal_B\":%llu,\"dxgi_local_budget_B\":%llu,\"dxgi_nonlocal_budget_B\":%llu,",
                             (unsigned long long) d.local, (unsigned long long) d.shared, (unsigned long long) d.local_budget,
                             (unsigned long long) d.shared_budget);
            std::fprintf(f, "\"dense\":{\"generation\":%llu,\"transfers\":%u,\"dropped\":%u,\"h2d_B\":%llu,\"phase_refill_B\":%llu,"
                            "\"cached_read_B\":%llu,\"resident_read_B\":%llu,\"wasted_prefetch_B\":%llu,\"scratch_B\":%llu,\"loan_B\":%llu,"
                            "\"enqueue_us\":%lld,\"kv_us\":%lld,\"reclaim_us\":%lld,\"workspace_us\":%lld,\"first_ms\":%.6f,\"last_ms\":%.6f,"
                            "\"overlap_ms\":%.6f,\"effective_H2D_GBps\":%.5f,\"B_per_kept\":%.2f,\"B_per_emitted\":%.2f,",
                         (unsigned long long) d.generation, d.transfers, d.dropped, (unsigned long long) d.h2d, (unsigned long long) d.refill,
                         (unsigned long long) d.cached, (unsigned long long) d.resident, (unsigned long long) d.wasted,
                         (unsigned long long) d.scratch, (unsigned long long) d.loan, d.enqueue_us, d.kv_us, d.reclaim_us, d.workspace_us,
                         d.first_ms, d.last_ms, d.overlap_ms, dma > 0 ? (double) d.h2d / (dma * 1e6) : 0.,
                         w.kept ? (double) d.h2d / w.kept : 0., w.emitted ? (double) d.h2d / w.emitted : 0.);
            constexpr const char* names[] = {"idle", "h2d", "refill", "consumed_wait", "exposed_DMA_wait", "projection", "attention",
                                             "gate_up", "down", "head", "draft", "selector", "sampling", "compact", "commit"};
            static_assert(std::size(names) == (size_t) Stage::count);
            std::fprintf(f, "\"pending\":%u,", d.pending);
            for (size_t j = 1; j < std::size(names); ++j) {
                std::fprintf(f, "\"%s_ms\":", names[j]);
                if (d.ms[j] < 0) std::fputs("null", f);
                else std::fprintf(f, "%.6f", d.ms[j]);
                std::fputs(j + 1 == std::size(names) ? "}," : ",", f);
            }
        }
        std::fputs("\"layers\":[", f);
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
        flush();
        std::fprintf(file, "{\"end_request\":true,\"windows\":%d,\"dropped\":%d,\"dropped_layers\":%d}\n", written, dropped, lost_layers);
        const bool error = std::ferror(file) != 0;
        if (std::fclose(file)) log::warn("basalt", "closing window trace: %s", std::generic_category().message(errno).c_str());
        else if (error) log::warn("basalt", "writing window trace failed; output is incomplete");
    }
};
} // namespace basalt::core::window_trace
