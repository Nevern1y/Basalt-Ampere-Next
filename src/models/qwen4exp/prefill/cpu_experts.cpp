#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::cpu_download(int64_t rows) {
    const size_t want = (size_t) rows * N;
    if (m.cpu_x_n < want) {
        core::progress_at("reading the prompt (batched): the CPU share's activations, page-locked at layer", l, p0);
        if (m.cpu_s != nullptr) cudaStreamSynchronize(m.cpu_s);
        if (m.cpu_x) cudaFreeHost(m.cpu_x);
        m.cpu_x = nullptr;
        m.cpu_x_n = 0;
        // The number of selected rows changes by layer. Grow geometrically, never
        // pin more than the full input would have required.
        const size_t cap = std::min((size_t) T * N, 2 * want);
        if (cudaHostAlloc((void**) &m.cpu_x, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "prefill: cannot allocate the CPU experts' activations";
            return false;
        }
        m.cpu_x_n = cap;
    }
    if ((!m.cpu_s && cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess) ||
        (!m.cpu_ev_x && cudaEventCreateWithFlags(&m.cpu_ev_x, cudaEventDisableTiming) != cudaSuccess)) {
        err = "prefill: cannot create the CPU experts' stream or event";
        return false;
    }
    // The router is synchronized. The CPU owns Dm's tail until finish() uploads
    // the results. Its mapped input IDs remain live through the copy event.
    const float* src = m.mixed;
    if (rows < T) {
        float* packed = m.Dm + (T * K - rows_cpu) * N;
        basalt::kernels::gather_rows(reinterpret_cast<const uint8_t*>(src), N * sizeof(float),
                                     m.grp_dev + 2 * m.grp_tk + T * K - rows_cpu, rows,
                                     reinterpret_cast<uint8_t*>(packed), m.cpu_s);
        src = packed;
    }
    if (cudaMemcpyAsync(m.cpu_x, src, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_s) != cudaSuccess ||
        cudaEventRecord(m.cpu_ev_x, m.cpu_s) != cudaSuccess) {
        err = "prefill: the CPU experts' activation transfer failed";
        return false;
    }
    core::progress_at("reading the prompt (batched): layer", l, p0);
    return true;
}

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    if (cpu_maybe) {
        // Experts outside the VRAM cache with a host copy and few rows go to the CPU, fewest rows first, up to the
        // share at which the CPU and the GPU's streaming end together.  "Outside" is the cache's own table, not
        // the residency of this read: the slots a read lends, and which lent experts keep a RAM copy, follow its
        // loan (its chunk, the K/V mode's staging), and the CPU rounds an expert differently from the GPU.
        std::vector<std::pair<int32_t, int32_t>> cand;   // (rows, expert)
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (m.cache && m.cache->slot_of(l, e) >= 0) || (!on_peer.empty() && on_peer[(size_t) e]) ||
                (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
                continue;
            ++n_stream;
            int fd = -1;
            uint64_t fo = 0;
            if (c <= basalt::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)))
                cand.emplace_back(c, e);
        }
        std::sort(cand.begin(), cand.end());
        const size_t take = std::min(cand.size(), (size_t) std::llround(m.cpu_share_now * (double) n_stream));
        if (take > 0) {
            on_cpu.assign((size_t) m.g->n_expert, 0);
            for (size_t i = 0; i < take; ++i) {
                on_cpu[(size_t) cand[i].second] = 1;
                rows_cpu += cand[i].first;
            }
            n_cpu = (int64_t) take;
            rows_local -= rows_cpu;
        }
    }
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            // same as the activations above: the name goes on the page-locked allocation, not on the layer
            core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
            if (m.cs != nullptr) cudaStreamSynchronize(m.cs);
            if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
            m.cpu_rows = nullptr;
            m.cpu_rows_n = 0;
            const size_t cap = want * 2;   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' rows";
                return false;
            }
            m.cpu_rows_n = cap;
            core::progress_at("reading the prompt (batched): layer", l, p0);
        }
        const int64_t r0c = T * K - rows_cpu;
        const basalt::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = basalt::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        // Sparse CPU share: pack only its rows, including the occasional repeated
        // token. Otherwise copy the input once and quantize shared tokens only once.
        const bool packed = grp_mapped && rows_cpu * 2 <= T;
        const size_t inputs = (size_t) (packed ? rows_cpu : T);
        if (q2 && m.cpu_actq.size() < inputs) m.cpu_actq.resize(inputs);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (!q2 && m.cpu_nact.size() < inputs * act_stride) m.cpu_nact.resize(inputs * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        if (!packed) m.cpu_need.assign(inputs, 0);
        m.cpu_jobs.clear();
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            kc::ExpertJobMulti j;
            j.blob = m.src->blob(l, e);
            if (j.blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            j.nt = m.cnt[(size_t) e];
            for (int r = 0; r < j.nt; ++r) {
                const int64_t pr = (int64_t) m.off[(size_t) e] + r;
                const int64_t tk = packed ? pr - r0c : src_h[(size_t) pr];
                if (!packed) m.cpu_need[(size_t) tk] = 1;
                if (q2) j.act[r] = &m.cpu_actq[(size_t) tk];
                else j.nact[r] = m.cpu_nact.data() + (size_t) tk * act_stride;
                j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
            }
            m.cpu_jobs.push_back(j);
        }
        if (!cpu_download(inputs)) return false;
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, q2, inputs, packed, &owner = owner, act_stride]() -> bool {
            const core::OnDevice od(m.device);
            if (cudaEventSynchronize(m.cpu_ev_x) != cudaSuccess) return false;
            for (size_t t = 0; t < inputs; ++t) {
                if (!packed && !m.cpu_need[t]) continue;
                if (q2) kc::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                else kc::native_quant_act(cf, m.cpu_x + (size_t) t * N, m.cpu_nact.data() + (size_t) t * act_stride);
            }
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            return true;
        });
    }
    return true;
}

}  // namespace basalt::prefill
