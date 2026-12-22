#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cstring>

namespace basalt::prefill {
using namespace detail;

void Prefill::Run::Chunk::Experts::Group::prepare_products() {
    if (use_mmq) {
        if (!fp4_l && !fitq_l && rows_local > 0) {
            // Quantize each token once, then gather its packed bytes in expert order.
            // GU is still idle here and the first product follows the gather on m.cs.
            if (rows_local > T && mmq::q8_bytes(T, N) <= (size_t) (T * K * 2 * FF) * sizeof(float)) {
                mmq::quantize(m.mixed, nullptr, m.GU, mmq_gt, N, N, T, m.cs);
                mmq::gather_q8(m.GU, T, m.src_dev, m.Xq, rows_local, N, m.cs);
            } else {
                mmq::quantize(m.mixed, m.src_dev, m.Xq, mmq_gt, N, N, rows_local, m.cs);
            }
        }
        // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
        // reads the group's own quantized H)
        const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
        m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
        for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
        m.bounds_host[n] = (int32_t) rows_local;
        for (size_t g = 0; g < ng; ++g)
            for (size_t i = 0; i <= MMQ_GROUP; ++i)
                m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                    m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
        if (grp_mapped) {
            int32_t* bh = m.grp_host + 3 * m.grp_tk;
            std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
            copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
        } else {
            cudaMemcpyAsync(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4,
                            cudaMemcpyHostToDevice, m.cs);
        }
        if (fp4_l) {   // the activations as FP4, once per token: the gate/up product reads a row's token
            const Fp4Ptrs fp = fp4_ptrs(m.Xq, m.Hq, m.T, m.g->n_expert);
            fp4::quantize_tokens(m.mixed, T, N, N, fp.a4x, fp.gsx, m.cs);
        }
    } else {
        gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
    }
    // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
}

void Prefill::Run::Chunk::Experts::Group::wait_copies() {
    if (!gg_nslots) return;
    // The copy stream issues regular slots in walk order. Lookahead slots (>= STAGE)
    // were copied before those, in predicted rather than routed order.
    int last = gg_nslots - 1;
    if (!stream_all) {
        while (last >= 0 && gg_slots[last] >= STAGE) --last;
        if (last < 0) last = (int) (std::max_element(gg_slots, gg_slots + gg_nslots) - gg_slots);
    }
    cudaStreamWaitEvent(m.cs, m.copied[gg_slots[last]], 0);
}

void Prefill::Run::Chunk::Experts::Group::release_copies() {
    if (!gg_nslots) return;
    const int rel = gg_slots[gg_nslots - 1];
    cudaEventRecord(m.used[rel], m.cs);
    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
    gg_nslots = 0;
}

void Prefill::Run::Chunk::Experts::Group::flush() {
    if (fp4_l) { fp4_flush(); return; }
    if (fitq_l) { fitq_flush(); return; }
    if (gg.n <= gg.first) return;
    const auto& f = lay.fmt[(size_t) l];
    wait_copies();
    float* sc = f.tail ? grp_scales(m.grp_d) : nullptr;
    if (!mmq::gather_native_group(gg, f.up_off, mmq_gb, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                  m.grp_d, mmq_db, m.cs, sc ? f.bytes - f.tail : 0, sc, mmq_ub)) {
        for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
            const uint8_t* b = gg.blob[i];
            mmq::gather_native(b, b + f.up_off, mmq_gb, b + f.down_off, mmq_db,
                               m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                               sc ? b + f.bytes - f.tail : nullptr, sc ? sc + 4 * i : nullptr, mmq_ub);
        }
    }
    release_copies();
    gg.first = gg.n;
}

bool Prefill::Run::Chunk::Experts::Group::compute_mmq(size_t j, const uint8_t* blob_dev, int slot) {
    // gather the expert into its group slot (GGUF blocks, unchanged or converted)
    const size_t q = j % MMQ_GROUP;
    auto** gu_ptrs = reinterpret_cast<const void**>(m.grp_gu);
    auto** dn_ptrs = reinterpret_cast<const void**>(m.grp_d);
    if (group_gather) {
        gg.blob[q] = blob_dev;
        gg.n = (int) q + 1;
        if (slot >= 0) gg_slots[gg_nslots++] = slot;
        if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
        if (direct) {
            // Reuse the gathered-weight buffers as tiny pointer tables. They are
            // overwritten only after down consumes the previous group on this stream.
            mmq::group_pointers(gg, lay.fmt[(size_t) l].down_off, gu_ptrs, dn_ptrs, m.cs);
            wait_copies();
        } else {
            flush();
        }
        gg = mmq::GatherGroup{};
    } else if (lay.native) {
        const auto& f = lay.fmt[(size_t) l];
        mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gb, blob_dev + f.down_off,
                           mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                           f.tail ? blob_dev + f.bytes - f.tail : nullptr,
                           grp_scales(m.grp_d) + 4 * q, mmq_ub);
    } else {
        mmq::gather_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
    }
    if (slot >= 0 && !group_gather) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
    // the group's products: gate/up, swiglu, the group's H to q8_1, down
    const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
    const int ngx = (int) (q + 1);
    const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
    int64_t maxr = 0;
    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
    if (!direct) {
        cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
        cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
    }
    mmq::Product gu;
    if (direct) gu.w_ptrs = gu_ptrs;
    gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub;
    gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
    gu.total_rows = rows_local; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = 2 * FF;
    if (mmq_ut != mmq_gt) {   // gate rows and up rows of two types: a product each, into the two halves of GU
        gu.w_rows = FF;
        m.mmq_ctx->run(gu, m.cs);
        gu.w = m.grp_gu + mmq_gb; gu.type = mmq_ut; gu.dst = m.GU + FF;
    }
    m.mmq_ctx->run(gu, m.cs);
    const bool scaled = lay.native && lay.fmt[(size_t) l].tail != 0;
    mmq::swiglu(m.GU + r0 * 2 * FF, m.H + r0 * FF, nr, FF, !lay.native, m.cs,
                scaled ? grp_scales(m.grp_d) : nullptr,
                m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1), ngx);
    mmq::quantize(m.H + r0 * FF, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs);
    mmq::Product dn;
    if (direct) dn.w_ptrs = dn_ptrs;
    dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
    dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
    dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
    dn.ld_dst = N;
    m.mmq_ctx->run(dn, m.cs);
    if (direct) release_copies();
    return true;

}

void Prefill::Run::Chunk::Experts::Group::fitq_flush() {
    if (fitq_n == 0) return;
    wait_copies();
    const size_t j0 = fitq_j0;
    const size_t j1 = j0 + (size_t) fitq_n;
    const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j1] - r0;
    int64_t maxr = 0;
    for (size_t i = j0; i < j1; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
    const auto& f = lay.fmt[(size_t) l];
    const auto L = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
    basalt::kernels::fitq_prefill_group(L, fitq_blob, fitq_n, m.bounds_dev + j0, m.src_dev + r0, nr, maxr,
                                          m.mixed, false, m.Xq, m.GU, m.Hq, m.Dm + (size_t) r0 * N, m.cs);
    release_copies();
    fitq_n = 0;
}

bool Prefill::Run::Chunk::Experts::Group::compute_fitq_mmq(size_t j, const uint8_t* blob_dev, int slot) {
    if (fitq_n == 0) fitq_j0 = j;
    fitq_blob[fitq_n++] = blob_dev;
    if (slot >= 0) gg_slots[gg_nslots++] = slot;
    if (fitq_n < MMQ_GROUP && j + 1 < order.size()) return true;
    fitq_flush();
    return true;
}

}  // namespace basalt::prefill
