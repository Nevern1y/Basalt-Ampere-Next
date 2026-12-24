// src/models/qwen4exp/decode/expert_dispatch.cpp - the pool's side of a layer: which routed experts go where.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/window_trace.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

// ================================ THE ADAPTER ================================

// Read-ahead for what the CPU tier may read from the file: every routed id that no GPU holds.
static void advise_routed(ExpertDispatch& d, const int32_t* ids, int64_t n) {
    int32_t want[128];
    int64_t m = 0;
    for (int64_t i = 0; i < n && m < 128; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= d.n_expert) continue;
        if (d.host_res != nullptr && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;
        if (d.peer != nullptr && d.peer->has(d.layers, e)) continue;
        bool seen = false;
        for (int64_t j = 0; j < m && !seen; ++j) seen = want[j] == e;
        if (!seen) want[m++] = e;
    }
    if (m > 0) d.src->advise_cpu(d.layers, want, m);
}

void expert_pool_dispatch(void* user, const float*, const int32_t*, const float*, int64_t n_embd, int64_t, float*) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    using namespace basalt::kernels::cpu;
    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    // a native pack runs its experts in verify windows only (the driver guarantees it)
    d.failed = true;
    d.fail = "the single-token expert path does not take a native (IQ) pack";
    d.fail_layer = d.layers;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `next_row`)
// are fixed arrays of this many entries: kMaxWindowRows tokens of the model's 10 routed experts must fit, and a larger k
// is refused at run time rather than written past them.
constexpr int64_t kMaxWindowRows = 64;
constexpr int64_t kMaxWindowEntries = kMaxWindowRows * 10;
// entries of one group the grouped GPU kernels take (s2_expert_grouped.cu's GMAX)
constexpr int kGroupMaxEntries = 8;
}  // namespace

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out) {
    using namespace basalt::kernels::cpu;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > kMaxWindowRows) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if (k < 1 || k > kMaxWindowEntries / n_tok) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) std::max<int64_t>(n_tok, MAXT));
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    const size_t act_stride = native ? native_act_stride() : 0;   // an EXL3 layer's activation is its floats
    const int64_t H = (int64_t) lay.fmt[(size_t) d.layers].n_embd;   // the model's width: x_f's and out's row stride
    if (native && d.nact_multi.size() < (size_t) std::max<int64_t>(n_tok, MAXT) * act_stride)
        d.nact_multi.resize((size_t) std::max<int64_t>(n_tok, MAXT) * act_stride);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (n_tok * k));
    if ((int64_t) d.fetch_groups.size() <= d.layers) d.fetch_groups.resize((size_t) d.layers + 1, 0);
    d.fetch_groups[(size_t) d.layers] = 0;
    const bool per_expert = lay.has_per_expert(d.layers);
    const auto same_fmt = [](const NativeFmt& a, const NativeFmt& b) {
        return a.gu_type == b.gu_type && a.d_type == b.d_type && a.up_type == b.up_type &&
               a.swiglu_limit == b.swiglu_limit && a.gate_softcap == b.gate_softcap &&
               a.up_softcap == b.up_softcap && a.gelu == b.gelu;
    };
    const auto gpu_fmt_ok = [&](int32_t e) {
        return !per_expert || e < 0 || e >= d.n_expert ||
               same_fmt(lay.fmt_of(d.layers, e), lay.fmt[(size_t) d.layers]);
    };
    const auto c0 = std::chrono::steady_clock::now();
    auto* cost = d.costs.empty() ? nullptr : &d.costs[(size_t) d.layers];
    const auto entry_start = d.multi_entries;
    if (cost) cost->select_pool(d.pool->active_workers());
    if (!d.usage.empty())
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    // Publish the resident and mapped groups first so CUDA can start while the CPU pool runs.
    const int64_t n = n_tok * k;
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe
    // the device planned the layer; only its CPU entries are the pool's
    const bool ext = d.plan != nullptr && d.plan->ext_kind != nullptr && n <= kMaxWindowEntries;
    const bool host_plan = !ext && d.plan && n <= d.plan->cap;
    if (!host_plan) advise_routed(d, ids, n);
    if (ext) {
        for (int64_t i = 0; i < n; ++i) kind[i] = d.plan->ext_kind[i];
        for (int64_t i = 0; i < n; ++i)   // the device's staged share: its distinct experts read over PCIe
            if (kind[i] == 1) {
                bool first = true;
                for (int64_t j = 0; first && j < i; ++j) first = !(kind[j] == 1 && ids[j] == ids[i]);
                d.pcie_experts += first;
            }
    } else if (host_plan) {
        // Borrow the expert-indexed CPU job table until the CPU jobs are formed.
        // Only row indices are bounded by kMaxWindowEntries, not expert IDs.
        int16_t distinct[kMaxWindowEntries], last[kMaxWindowEntries], next_row[kMaxWindowEntries];
        int16_t group_count[kMaxWindowEntries];
        int nd = 0;
        for (int16_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            next_row[i] = -1;
            if (e < 0 || e >= d.n_expert) {
                kind[i] = -1;   // existing out-of-range error after plan publication
                continue;
            }
            int16_t& group = d.job_of[(size_t) e];
            if (group < 0) {
                group = (int16_t) nd++;
                distinct[group] = i;
                group_count[group] = 0;
            } else {
                next_row[last[group]] = i;
            }
            last[group] = i;
            ++group_count[group];
        }
        // The distinct table is already in router order. Do not deduplicate it a second time in advise_routed.
        int32_t wanted[128];
        int nw = 0, resident_rows = 0;
        bool short_groups = n_tok <= kGroupMaxEntries;
        for (int q = 0; q < nd; ++q) {
            const int32_t e = ids[distinct[q]];
            d.job_of[(size_t) e] = -1;
            const size_t ix = (size_t) d.layers * d.n_expert + e;
            if (!d.repeats.empty()) d.repeats[ix] += (float) (group_count[q] - 1);
            if (d.host_res[ix] >= 0) resident_rows += group_count[q];
            else if (nw < 128 && (!d.peer || !d.peer->has(d.layers, e))) wanted[nw++] = e;
            short_groups = short_groups && group_count[q] <= kGroupMaxEntries;
        }
        if (nw) d.src->advise_cpu(d.layers, wanted, nw);
        const bool pcie_ok = d.pcie_num > 0 && d.src->pcie_layer(d.layers);
        int groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        int16_t pcie_q[64];
        // ---- the bus's share (core::ExpertTier::bus_by_rows): the experts with the most rows go over the bus, the pool keeps the thin ones
        uint8_t to_bus[kMaxWindowEntries] = {};
        if (pcie_ok) {
            int mq[kMaxWindowEntries], mrows[kMaxWindowEntries], nm = 0, disk_misses = 0;
            uint8_t mcopy[kMaxWindowEntries];
            for (int q = 0; q < nd; ++q) {
                const int64_t i0 = distinct[q];
                const int32_t e = ids[i0];
                if (e < 0 || e >= d.n_expert || !gpu_fmt_ok(e) ||
                    d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0 ||
                    (d.peer != nullptr && d.peer->has(d.layers, e)))
                    continue;
                mq[nm] = q;
                mrows[nm] = (int) group_count[q];
                mcopy[nm] = d.src->pinned(d.layers, e) && d.src->device_alias(d.layers, e) != nullptr;
                if (d.src->resident_blob(d.layers, e) == nullptr) ++disk_misses;
                ++nm;
            }
            const double bus_us = (double) expert_layout().blob_bytes(d.layers) / ((d.bus_gbps > 0 ? d.bus_gbps : 25.0) * 1e3);
            uint8_t sel[kMaxWindowEntries];
            const int groups_cap = (int) std::min<int64_t>(P.staging_cap, 64);
            const bool eligible = cost && short_groups && d.bus_gbps > 0 && d.pcie_num < 256 && nm > 0;
            const auto* prediction = eligible ? &cost->prediction((int) n_tok, nm) : nullptr;
            const bool calibrated = prediction && prediction->stable();
            const bool live = calibrated && d.completion;
            const bool trace = eligible && window_trace::active && (d.shadow || d.completion);
            const int baseline = ExpertTier::bus_by_rows(mrows, mcopy, nm, d.cpu_us_expert, bus_us, d.pcie_num >= 256,
                                                kGroupMaxEntries, groups_cap, sel);
            if (live || trace) {
                uint8_t alternate[kMaxWindowEntries];
                const double pool_us = calibrated ? prediction->us : d.cpu_us_expert;
                const double extra_cpu_us = (cost->disk.stable() && disk_misses > 0) ? (double) disk_misses * cost->disk.us : 0.0;
                const auto f = balance::choose(mrows, mcopy, nm, groups_cap, pool_us, bus_us,
                                               14.0 + 2.5 * resident_rows, alternate, cost->prep((int) n_tok).us,
                                               baseline, calibrated ? std::clamp(prediction->deviation / pool_us, .04, .16) : 0,
                                               extra_cpu_us);
                if (live && f.transfers != baseline) std::copy_n(alternate, nm, sel);
                if (trace) {
                    if (auto* row = window_trace::layer(d.layers)) {
                        row->shadow_cpu_us = std::llround(f.cpu);
                        row->shadow_pcie_us = std::llround(f.gpu);
                        row->shadow_delta_us = row->shadow_cpu_us - row->shadow_pcie_us;
                        row->base_groups = baseline;
                        row->cost_groups = f.transfers;
                        row->cost_live = live;
                    }
                }
            }
            for (int j = 0; j < nm; ++j) to_bus[mq[j]] = sel[j];
        }
        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = distinct[q];
            const int32_t e = ids[i0];
            int kd = -1;
            unsigned long long ptr = 0;
            if (e >= 0 && e < d.n_expert && gpu_fmt_ok(e)) {
                const int32_t slot = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e];
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                 : (size_t) slot * (size_t) d.cache_blob));
                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {
                    kd = 2;                        // multi-GPU: the second GPU computes it
                } else if (to_bus[q]) {
                    kd = 1;
                    ++d.pcie_experts;
                }
            }
            int part = 0;
            for (int i = (int) i0; i >= 0; i = next_row[i]) {
                kind[i] = kd;
                if (kd == 0) {
                    if (part == 0) {
                        P.ptr[groups] = ptr;
                        P.start[groups++] = entries;
                    }
                    P.dst[entries] = i;
                    P.tok[entries++] = (int32_t) (i / k);
                } else if (kd == 1 && part == 0) {
                    pcie_q[fetches++] = (int16_t) i;
                }
                part = (part + 1) % kGroupMaxEntries;
            }
        }
        P.start[groups] = entries;
        for (int q = 0; q < fetches; ++q) {
            int i = pcie_q[q];
            P.ptr2[q] = (unsigned long long) d.src->device_alias(d.layers, ids[i]);
            P.start2[q] = entries;
            for (int j = 0; j < kGroupMaxEntries && i >= 0; ++j, i = next_row[i]) {
                P.dst[entries] = i;
                P.tok[entries++] = (int32_t) (i / k);
            }
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;
        d.fetch_groups[(size_t) d.layers] = fetches;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (P.publish) P.publish(P.ctx);
        if (P.staged) P.staged(P.ctx);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && gpu_fmt_ok(e) && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && gpu_fmt_ok(e) && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }
    }
    const bool peer_ok = d.peer != nullptr && n <= basalt::core::PeerExperts::capacity();
    if (d.peer != nullptr && !ext && !peer_ok)   // a wide window: the peer's entries run on the CPU, from the host's blob
        for (int64_t i = 0; i < n; ++i)
            if (kind[i] == 2) kind[i] = -1;
    if (peer_ok && !ext) {         // multi-GPU: start the second GPU's share before the CPU's own work
        std::string perr;
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, out)) {
            basalt::log::error("basalt", "%s (layer %lld)", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    // the GPU's copy_rows_from_mapped zeroes the rows it computed itself
    const bool gpu_zeroes_hits = (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap);
    bool any_cpu = false;
    for (int64_t i = 0; i < n; ++i)
        if (kind[i] < 0) { any_cpu = true; break; }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {
        // a token whose experts all run on a GPU (CUDA0 or the peer) needs no CPU activation
        for (int64_t t = 0; t < n_tok; ++t) {
            bool cpu = false;   // an id of -1 (dropped by the route tail skip) needs no activation
            for (int64_t j = t * k; j < (t + 1) * k; ++j) cpu |= kind[j] < 0 && ids[j] >= 0;
            if (!cpu) continue;
            if (native && basalt::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))   // a native Q2_0 pack: the Q2_0 kernels' activations
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * H, d.nact_multi.data() + (size_t) t * act_stride);
            else
                act_quant_q8_1(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();
    int njobs = 0, disk_jobs = 0;
    std::vector<int32_t> job_expert;
    if (per_expert) job_expert.reserve((size_t) n);
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * H;
            if (e < 0 && ext) {             // dropped by the route tail skip: no work, no contribution
                std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                d.fail = "a routed expert id is out of range";
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            d.map.note((int) d.layers, (int) e);
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a peer result staged into this row below
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;   // PCIe or another GPU
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;
                // multi-GPU: a direct peer launch is writing this row right now - zeroing it would race it;
                // dec_batch: copy_rows_from_mapped_kernel already zeroes kind 0/1 rows on the GPU;
                // ext: the GPU reads only the CPU rows
                if (!(ext || (kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo >= 0 && d.jobs_multi[(size_t) jo].nt == MAXT) jo = -1;   // a full job: the next entries of the expert start another
            if (jo < 0) {
                if (d.src->resident_blob(d.layers, e) == nullptr) ++disk_jobs;
                const uint8_t* b = d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                if (per_expert) job_expert.push_back((int32_t) e);
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? d.nact_multi.data() + (size_t) t * act_stride : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    const auto c3 = std::chrono::steady_clock::now();
    // the pool takes at most kMaxSplitMulti jobs a batch; v8 per-expert layers run each distinct format with its own
    // activation encoding so mixed quant experts always compute exact results.
    if (!per_expert) {
        for (int j0 = 0; j0 < njobs; j0 += ExpertPool::kMaxSplitMulti)
            d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data() + j0,
                                           std::min(ExpertPool::kMaxSplitMulti, njobs - j0));
    } else if (njobs > 0) {
        struct JobGroup {
            NativeFmt fmt;
            std::vector<ExpertJobMulti> jobs;
            std::vector<uint8_t> act_buf;
            std::vector<ActQ> q2_buf;
        };
        std::vector<JobGroup> groups_cpu;
        for (int j = 0; j < njobs; ++j) {
            const NativeFmt& jf = lay.fmt_of(d.layers, job_expert[(size_t) j]);
            size_t gi = 0;
            while (gi < groups_cpu.size() && !same_fmt(groups_cpu[gi].fmt, jf)) ++gi;
            if (gi == groups_cpu.size()) {
                JobGroup g;
                g.fmt = jf;
                g.act_buf.resize((size_t) n_tok * act_stride);
                g.q2_buf.resize((size_t) n_tok);
                const bool is_q2 = basalt::kernels::cpu::q2_native_kernels(jf.gu_type);
                for (int64_t t = 0; t < n_tok; ++t) {
                    if (is_q2) act_quant_any(x_f + (size_t) t * H, H, g.q2_buf[(size_t) t]);
                    else native_quant_act(jf, x_f + (size_t) t * H, g.act_buf.data() + (size_t) t * act_stride);
                }
                groups_cpu.push_back(std::move(g));
            }
            ExpertJobMulti copy = d.jobs_multi[(size_t) j];
            auto& grp = groups_cpu[gi];
            const bool is_q2 = basalt::kernels::cpu::q2_native_kernels(grp.fmt.gu_type);
            for (int ti = 0; ti < copy.nt; ++ti) {
                const ptrdiff_t t_idx = (const uint8_t*) copy.nact[ti] - d.nact_multi.data();
                const int64_t t = act_stride ? (int64_t) (t_idx / (ptrdiff_t) act_stride) : 0;
                if (is_q2) copy.act[ti] = &grp.q2_buf[(size_t) t];
                else copy.nact[ti] = grp.act_buf.data() + (size_t) t * act_stride;
            }
            grp.jobs.push_back(copy);
        }
        for (auto& grp : groups_cpu) {
            for (size_t j0 = 0; j0 < grp.jobs.size(); j0 += ExpertPool::kMaxSplitMulti)
                d.pool->run_split_multi_native(grp.fmt, grp.jobs.data() + j0,
                                               (int) std::min<size_t>(ExpertPool::kMaxSplitMulti, grp.jobs.size() - j0));
        }
    }
    if (peer_ok && !ext) {         // multi-GPU: the second GPU's rows, into the same mapped rows
        std::string perr;
        if (!d.peer->finish(out, perr)) {
            basalt::log::error("basalt", "%s (layer %lld)", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (auto* row = window_trace::layer(d.layers)) {
        row->jobs = njobs;
        for (int j = 0; j < njobs; ++j) {
            const int width = d.jobs_multi[(size_t) j].nt;
            if (width >= 1 && width <= 8) ++row->job_width[width - 1];
        }
        row->run = window_trace::us(c3, c4);
        row->activation = window_trace::us(c1, c2);
        row->dispatch = window_trace::us(c2, c3);
        row->workers = d.pool->active_workers();
        row->plan = window_trace::us(c0, c1);
        row->fetches = d.fetch_groups[(size_t) d.layers];
        for (int64_t i = 0; i < n; ++i) {
            if (ids[i] < 0) continue;
            if (kind[i] < 0) ++row->cpu;
            else if (kind[i] == 0) ++row->gpu;
            else if (kind[i] == 1) ++row->bus;
            else ++row->peer;
            int64_t j = 0;
            while (j < i && ids[j] != ids[i]) ++j;
            if (j == i) {
                ++row->unique;
                if (ext && kind[i] == 1) ++row->fetches;
            }
        }
        row->staged = row->fetches * (long long) lay.blob_bytes(d.layers);
    }
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int64_t e = ids[i];
        if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
    }
    if (cost && host_plan && n_tok <= kGroupMaxEntries && d.bus_gbps > 0) {
        if (njobs) cost->prep((int) n_tok).update(1e3 * ms(c1, c3));
        cost->observe((int) n_tok, njobs, (int) (d.multi_entries - entry_start), 1e3 * ms(c3, c4),
                      d.fetch_groups[(size_t) d.layers], lay.blob_bytes(d.layers) / (d.bus_gbps * 1e3), disk_jobs);
    }
    if (njobs > 0 && n_tok > 12 && !d.fixed_costs) d.cpu_us_expert += 0.02 * (1e3 * ms(c3, c4) / (double) njobs - d.cpu_us_expert);
    if (njobs > 0 && !d.layer_misses.empty() && (size_t) d.layers < d.layer_misses.size())
        d.layer_misses[(size_t) d.layers] += (uint64_t) njobs;
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) basalt::kernels::cpu::expert_layout().blob_size(d.layers, e))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, which differs by up to 2^-11 relative per chunk.  `quantize_q8_0_scaled` adopts
        // the CPU's rule and scale, and the kernel takes the fp32 array.  Falling back to fp16 `d` would
        // reintroduce the divergence, so the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales";
            return;
        }
        // the layer's width: its activation row, the q8_0 blocks and the scales are sized by it (token_path.cpp)
        basalt::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale,
                                              (int64_t) basalt::kernels::cpu::expert_layout().fmt[(size_t) d.layers].n_embd, cs);
        basalt::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) {
            cudaEventRecord((cudaEvent_t) d.hit_done, cs);
            // ONE driver entry here: if the work was waiting for the host to enter the driver, this is what lets it
            // start while the pool runs.
            (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        }
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    basalt::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

// ================================ THE RESIDENT ARENA ================================

}  // namespace basalt::core
