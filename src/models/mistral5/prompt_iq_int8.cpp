// src/models/mistral5/prompt_iq_int8.cpp - a prompt chunk's routed experts in the GGUF formats, below sm_89 where whole layers
// are copied in: the pairs sorted by expert, so that MMQ unpacks an expert's weights once for all of its rows.
#include "models/mistral5/prompt.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {
void iq_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 prompt experts: ") + cudaGetErrorString(e));
}
}  // namespace

// Whether MMQ has products for the experts of every text layer, all of them GGUF ones.
bool PromptPath::int8_reads_experts() const {
    const Geometry& g = m_.geo();
    const auto& layers = m_.pack().experts;
    return kPreSm89 && none_mxfp4(layers, g.n_moe) && std::all_of(layers.begin(), layers.begin() + g.n_moe, [&](const ExpertLayer& e) {
        return e.gu_type != kTypeMxfp4 && e.d_type != kTypeMxfp4 && mmq::fits(e.gu_type, g.n_ff_exp) && mmq::fits(e.d_type, g.n_latent);
    });
}

// The kernels of the pack's expert formats onto the current card, before a read's first launch waits for them.
void PromptPath::load_products() const {
    const auto& layers = m_.pack().experts;
    for (int l = 0; l < m_.geo().n_moe; ++l) {
        if (l > 0 && layers[(size_t) l].gu_type == layers[(size_t) l - 1].gu_type && layers[(size_t) l].d_type == layers[(size_t) l - 1].d_type)
            continue;
        mmq::load(layers[(size_t) l].gu_type, m_.geo().n_ff_exp), mmq::load(layers[(size_t) l].d_type, m_.geo().n_latent);
    }
}

void PromptPath::iq_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const int NE = m_.geo().n_expert;
    bk::moe_sort(ids, rows, m_.geo().n_used, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    iq_check(cudaMemcpyAsync(iq_host_, eb_.bounds, (size_t) (NE + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    iq_check(cudaStreamSynchronize(st));   // the copies of the previous call's segments have left iq_host_ too
    IqCard c;
    c.mmq = mmq_.get();
    c.xq_lat = xq_int8_, c.xq_h = xq_h_, c.h = h_, c.pairs = iq_pairs_;
    c.rows = iq_rows_, c.bounds = eb_.blk, c.tok = eb_.tok, c.dst = eb_.dst;
    c.up = up_ptrs_ + (size_t) l * NE, c.dn = dn_ptrs_ + (size_t) l * NE;
    iq_products(c, l, lat, iq_host_, out, st);
}

// Sorted pairs whose experts are all on the current card, in segments of at most c.pairs (an expert may span two). MMQ's
// compact grid counts its tiles from bounds that start at 0 over exactly total_rows rows, so every segment has activation rows
// and bounds of its own.
void PromptPath::iq_products(const IqCard& c, int l, const float* lat, int32_t* host, float* out, cudaStream_t st) const {
    const Geometry& g = m_.geo();
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp, pairs = host[NE];
    const int32_t* bounds = host;
    int32_t* seg = host + NE + 1;
    // Every segment adds its end and repeats at most one expert.
    if (NE + 2 * ((pairs + c.pairs - 1) / c.pairs) > iq_host_ints() - NE - 1)
        throw std::runtime_error("mistral5 prompt experts: too many segments");
    for (int p0 = 0, e0 = 0; p0 < pairs;) {
        const int p1 = (int) std::min<int64_t>(pairs, p0 + c.pairs), n = p1 - p0;
        while (bounds[e0 + 1] <= p0) ++e0;
        int e1 = e0, most = 0;
        seg[0] = 0;
        for (; e1 < NE && bounds[e1] < p1; ++e1) {
            seg[e1 - e0 + 1] = std::min(bounds[e1 + 1], p1) - p0;
            most = std::max(most, seg[e1 - e0 + 1] - seg[e1 - e0]);
        }
        const int ne = e1 - e0;
        iq_check(cudaMemcpyAsync(c.bounds, seg, (size_t) (ne + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        seg += ne + 1;
        mmq::quantize(lat, c.tok + p0, c.xq_lat, layer.gu_type, LT, LT, n, st);
        mmq::Product up;
        up.type = layer.gu_type;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = ne;
        up.w_ptrs = c.up + e0;
        up.xq = c.xq_lat;
        up.bounds = c.bounds;
        up.ids = c.rows;
        up.total_rows = n;
        up.max_rows = most;
        up.dst = c.h;
        up.ld_dst = F;
        c.mmq->run(up, st);
        relu2(c.h, c.h, (int64_t) n * F, g.clamp, st);
        mmq::quantize(c.h, nullptr, c.xq_h, layer.d_type, F, F, n, st);
        mmq::Product dn = up;
        dn.type = layer.d_type;
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.w_ptrs = c.dn + e0;
        dn.xq = c.xq_h;
        dn.ids = c.dst + p0;
        dn.dst = out;
        dn.ld_dst = LT;
        c.mmq->run(dn, st);
        p0 = p1;
    }
}

}  // namespace basalt::models::mistral5
