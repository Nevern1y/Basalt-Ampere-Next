// src/models/mistral5/prompt_peer.cpp - a prompt pass of GGUF or MXFP4 experts with one second card: it computes its homes'
// pairs where they live, stages part of each layer's page-locked RAM experts over its own link and computes theirs too, and
// sends back one weighted partial row a token. Its experts then cross no link, and the RAM experts' copies are split
// between the two cards' links.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/log.hpp"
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
void peer_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 prompt, second card: ") + cudaGetErrorString(e));
}

constexpr uint64_t kPeerKeep = 384ull << 20;   // left free on the second card beside its staging, for its other programs
}  // namespace

void PromptPath::close_peer_run() {
    if (pr_.dev >= 0) {
        const core::OnDevice on(pr_.dev);
        for (cudaStream_t s : {pr_.st, pr_.copy})
            if (s) {
                cudaStreamSynchronize(s);
                cudaStreamDestroy(s);
            }
        for (void* p : pr_.there) cudaFree(p);
        pr_.mmq.reset();
        if (pr_.staging) cudaFree(pr_.staging);
        for (cudaEvent_t e : {pr_.done, pr_.copied[0], pr_.copied[1], pr_.freed[0], pr_.freed[1]})
            if (e) cudaEventDestroy(e);
    }
    if (pr_.link) {
        cudaStreamSynchronize(pr_.link);
        cudaStreamDestroy(pr_.link);
    }
    for (cudaEvent_t e : {pr_.ready, pr_.sent, pr_.back})
        if (e) cudaEventDestroy(e);
    if (pr_.map) cudaFree(pr_.map);
    for (void* h : {(void*) pr_.h_lat, (void*) pr_.h_ids, (void*) pr_.h_rw, (void*) pr_.h_part, (void*) pr_.h_bounds})
        if (h) cudaFreeHost(h);
    pr_ = PeerRun{};
}

// One second card that holds expert homes: its pairs run there. The buffers are held for the session (a chunk's rows, the
// second card's product blocks and the host hand-off).
void PromptPath::open_peer_run() {
    core::ExpertTier* tier = m_.tier();
    const Geometry& g = m_.geo();
    const bool mxfp4_pack = kPreSm89 && std::all_of(m_.pack().experts.begin(), m_.pack().experts.begin() + g.n_moe,
                                                    [](const ExpertLayer& e) { return e.mxfp4(); });
    if (tier->peers().size() != 1 || !(gguf_int8_ || mxfp4_pack)) return;
    const int NE = g.n_expert, NL = g.n_moe, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    constexpr int B = PeerRun::kBlock;
    const int64_t P = (int64_t) B * k, Q = PeerRun::kPairs;
    // an MXFP4 product takes a whole block's pairs at once; the GGUF ones work in segments of Q pairs at a time
    const int64_t Qx = std::max(Q, gguf_int8_ ? 0 : P);
    const int dev = tier->peers()[0]->device();
    // the products are compiled for this build's own architecture only, which a later minor version of the same major runs too
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        major != core::kCudaCCMajor || minor < core::kCudaCCMinor) {
        cudaGetLastError();
        basalt::log::info("basalt mistral5", "prompt: the second card (sm_%d%d) does not run this build's prompt kernels; its experts "
                          "are copied in", major, minor);
        return;
    }
    pr_.dev = dev;
    bool ok = true;
    size_t left = 0;
    const auto event = [&](cudaEvent_t& e) { ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
    const auto stream = [&](cudaStream_t& s) { ok = ok && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess; };
    {
        const core::OnDevice on(dev);
        stream(pr_.st), stream(pr_.copy);
        event(pr_.done);
        for (int b = 0; b < 2; ++b) event(pr_.copied[b]), event(pr_.freed[b]);
        const auto a = [&](size_t bytes) { return core::device_take(pr_.there, bytes, ok); };
        pr_.lat = (float*) a((size_t) kMaxChunk * LT * 4);
        pr_.part = (float*) a((size_t) kMaxChunk * LT * 4);
        pr_.ids = (int32_t*) a((size_t) kMaxChunk * k * 4);
        pr_.rw = (float*) a((size_t) kMaxChunk * k * 4);
        pr_.out = (float*) a((size_t) P * LT * 4);
        pr_.sort_scr = a(bk::moe_sort_scratch((int) P, NE));
        pr_.bounds = (int32_t*) a((size_t) (NE + 1) * 4);
        pr_.tok = (int32_t*) a((size_t) P * 4), pr_.dst = (int32_t*) a((size_t) P * 4);
        int32_t* rows = (int32_t*) a((size_t) Q * 4);
        pr_.card.rows = rows, pr_.card.tok = pr_.tok, pr_.card.dst = pr_.dst;
        pr_.card.pairs = Q;
        pr_.card.xq_lat = a(mmq::q8_bytes(Qx, LT)), pr_.card.xq_h = a(mmq::q8_bytes(Qx, F));
        pr_.card.h = gguf_int8_ ? (float*) a((size_t) Q * F * 4) : nullptr;
        pr_.card.bounds = (int32_t*) a((size_t) (NE + 1) * 4);
        pr_.up = (const void**) a((size_t) NL * NE * sizeof(void*));
        pr_.dn = (const void**) a((size_t) NL * NE * sizeof(void*));
        if (ok) {
            pr_.mmq = std::make_unique<mmq::Context>();
            ok = pr_.mmq->reserve_fixup();
            pr_.card.mmq = pr_.mmq.get();
        }
        if (ok) {
            load_products();
            mmq::iota(rows, Q, pr_.st);
            size_t total = 0;
            core::gpu_mem_info(&left, &total);
        }
    }
    stream(pr_.link);
    event(pr_.ready), event(pr_.sent), event(pr_.back);
    if (ok && cudaMalloc((void**) &pr_.map, (size_t) NL * NE) != cudaSuccess) pr_.map = nullptr, ok = false;
    const auto host = [&](auto*& p, size_t bytes) {
        if (ok && cudaHostAlloc((void**) &p, bytes, cudaHostAllocPortable) != cudaSuccess) p = nullptr, ok = false;
    };
    host(pr_.h_lat, (size_t) kMaxChunk * LT * 4);
    host(pr_.h_part, (size_t) kMaxChunk * LT * 4);
    host(pr_.h_ids, (size_t) kMaxChunk * k * 4);
    host(pr_.h_rw, (size_t) kMaxChunk * k * 4);
    host(pr_.h_bounds, (size_t) (kMaxChunk / B) * iq_host_ints() * 4);
    if (!ok) {
        cudaGetLastError();
        close_peer_run();
        basalt::log::warn("basalt mistral5", "prompt: no room for the second card to compute its experts; they are copied in");
        return;
    }
    pr_.enabled = true;
    basalt::log::info("basalt mistral5", "prompt: the second card computes its experts' pairs and part of the RAM experts' "
                      "(blocks of %d rows, %zu MiB free on it)", B, left >> 20);
}

// The second card's staging for a read: two layers of as many slots as its free memory holds beside kPeerKeep, at most
// half a layer's experts.
void PromptPath::open_peer_staging() {
    const uint64_t slot = m_.stage_slot();
    const core::OnDevice on(pr_.dev);
    size_t left = 0, total = 0;
    if (core::gpu_mem_info(&left, &total) != cudaSuccess || left <= kPeerKeep) return;
    const int n = (int) std::min<uint64_t>((uint64_t) m_.geo().n_expert / 2, (left - kPeerKeep) / (2 * slot));
    if (n <= 0) return;
    if (cudaMalloc((void**) &pr_.staging, 2 * (size_t) n * slot) != cudaSuccess) {
        cudaGetLastError();
        pr_.staging = nullptr;
        return;
    }
    pr_.slots = n;
}

// Layer l's RAM experts the second card computes, into its staging half l & 1 over its own link, once its products of
// the layer two before are done.
void PromptPath::issue_peer(int l) {
    if (!pr_.staging || l >= m_.geo().n_moe) return;
    const int b = l & 1;
    const core::OnDevice on(pr_.dev);
    cudaStreamWaitEvent(pr_.copy, pr_.freed[b], 0);
    for (const Staged& x : pr_.ram[(size_t) l]) {
        batch_dst_.push_back(pr_.staging + ((size_t) b * pr_.slots + x.k) * m_.stage_slot());
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, pr_.copy);
    cudaEventRecord(pr_.copied[b], pr_.copy);
}

// A pass's first two layers of the second card's staging, after the pass before's last reads of it.
void PromptPath::start_peer() {
    if (!pr_.active || !pr_.staging) return;
    {
        const core::OnDevice on(pr_.dev);
        cudaEventRecord(pr_.freed[0], pr_.st);
        cudaEventRecord(pr_.freed[1], pr_.st);
    }
    issue_peer(0);
    issue_peer(1);
}

void PromptPath::end_peer() {
    if (!pr_.active) return;
    cudaStreamSynchronize(pr_.link);
    const core::OnDevice on(pr_.dev);
    cudaStreamSynchronize(pr_.st);
    cudaStreamSynchronize(pr_.copy);
    if (pr_.staging) cudaFree(pr_.staging);
    pr_.staging = nullptr;
    pr_.slots = 0;
    pr_.ram.clear();
    pr_.active = false;
}

// The second card's tables of a read, and the main card's map of the experts it computes.
bool PromptPath::write_peer_tables(const std::vector<const void*>& up, const std::vector<const void*>& dn, const std::vector<uint8_t>& map) {
    if (cudaMemcpy(pr_.map, map.data(), map.size(), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    const core::OnDevice on(pr_.dev);
    return cudaMemcpy((void*) pr_.up, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy((void*) pr_.dn, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess;
}

// A block of layer l's pairs on the second card, the layer's weights MXFP4: the block's rows sorted by expert (pr_.bounds,
// pr_.tok, pr_.dst), the latent rows quantized to q8_1 and gathered by token, the up product with the squared ReLU into the
// hidden q8_1 rows, the down product into pr_.out.
void PromptPath::mxfp4_products(int l, const float* lat, int rows, cudaStream_t st) const {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    const int64_t P = (int64_t) rows * k;
    mmq::quantize(lat, pr_.tok, pr_.card.xq_lat, kTypeMxfp4, LT, LT, P, st);
    mmq::Product up;
    up.type = kTypeMxfp4;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.w_ptrs = pr_.card.up;
    up.xq = pr_.card.xq_lat;
    up.bounds = pr_.bounds;
    up.total_rows = P;
    up.max_rows = rows;
    up.relu2_q8 = pr_.card.xq_h;
    up.relu2_cap = g.clamp;
    pr_.mmq->run(up, st);
    mmq::Product dn = up;
    dn.relu2_q8 = nullptr;
    dn.colmajor_w4 = m_.tier() && m_.tier()->fmt(l).sparse_down;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.w_ptrs = pr_.card.dn;
    dn.xq = pr_.card.xq_h;
    dn.ids = pr_.dst;
    dn.dst = pr_.out;
    dn.ld_dst = LT;
    pr_.mmq->run(dn, st);
}

// The second card's pairs of layer l: the rows, choices and weights out to it through the host, its products in blocks of kBlock
// rows (the MMQ products for a GGUF layer, the int8 ones for an MXFP4 layer), the weighted partial rows back to the host. The
// main card's products take the choices returned.
const int32_t* PromptPath::experts_peer(int l, const float* lat, const int32_t* ids, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent;
    constexpr int B = PeerRun::kBlock;
    const bool iq = m_.pack().experts[(size_t) l].gu_type != kTypeMxfp4;
    const size_t lat_bytes = (size_t) rows * LT * 4, pair_bytes = (size_t) rows * k * 4;
    const auto bounds = [&](int r0) { return pr_.h_bounds + (size_t) (r0 / B) * iq_host_ints(); };
    prompt_split(ids, rows * k, pr_.map + (size_t) l * NE, pr_.mine, pr_.theirs, st);
    peer_check(cudaEventRecord(pr_.ready, st));
    peer_check(cudaStreamWaitEvent(pr_.link, pr_.ready, 0));
    peer_check(cudaMemcpyAsync(pr_.h_lat, lat, lat_bytes, cudaMemcpyDeviceToHost, pr_.link));
    peer_check(cudaMemcpyAsync(pr_.h_ids, pr_.theirs, pair_bytes, cudaMemcpyDeviceToHost, pr_.link));
    peer_check(cudaMemcpyAsync(pr_.h_rw, pr_.weights, pair_bytes, cudaMemcpyDeviceToHost, pr_.link));
    peer_check(cudaEventRecord(pr_.sent, pr_.link));
    if (iq) {
        // iq_products needs a block's bounds on the host. The main card counts them, so the host does not wait for the second one.
        for (int r0 = 0; r0 < rows; r0 += B) {
            bk::moe_sort(pr_.theirs + (size_t) r0 * k, std::min(B, rows - r0), k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
            peer_check(cudaMemcpyAsync(bounds(r0), eb_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st));
        }
        peer_check(cudaStreamSynchronize(st));
    }
    {
        const core::OnDevice on(pr_.dev);
        peer_check(cudaStreamWaitEvent(pr_.st, pr_.sent, 0));
        peer_check(cudaMemcpyAsync(pr_.lat, pr_.h_lat, lat_bytes, cudaMemcpyHostToDevice, pr_.st));
        peer_check(cudaMemcpyAsync(pr_.ids, pr_.h_ids, pair_bytes, cudaMemcpyHostToDevice, pr_.st));
        peer_check(cudaMemcpyAsync(pr_.rw, pr_.h_rw, pair_bytes, cudaMemcpyHostToDevice, pr_.st));
        if (pr_.staging) peer_check(cudaStreamWaitEvent(pr_.st, pr_.copied[l & 1], 0));
        pr_.card.up = pr_.up + (size_t) l * NE, pr_.card.dn = pr_.dn + (size_t) l * NE;
        for (int r0 = 0; r0 < rows; r0 += B) {
            const int n = std::min(B, rows - r0);
            const int32_t* own = pr_.ids + (size_t) r0 * k;
            // the pairs the main card computes keep a token that reads the block's first row: their outputs are never read
            if (!iq) peer_check(cudaMemsetAsync(pr_.tok, 0, (size_t) n * k * 4, pr_.st));
            bk::moe_sort(own, n, k, NE, pr_.sort_scr, pr_.bounds, pr_.tok, pr_.dst, nullptr, pr_.st);
            if (iq)
                iq_products(pr_.card, l, pr_.lat + (size_t) r0 * LT, bounds(r0), pr_.out, pr_.st);
            else
                mxfp4_products(l, pr_.lat + (size_t) r0 * LT, n, pr_.st);
            prompt_partial(pr_.out, own, pr_.rw + (size_t) r0 * k, n, k, LT, pr_.part + (size_t) r0 * LT, pr_.st);
        }
        peer_check(cudaMemcpyAsync(pr_.h_part, pr_.part, lat_bytes, cudaMemcpyDeviceToHost, pr_.st));
        peer_check(cudaEventRecord(pr_.done, pr_.st));
        if (pr_.staging && !hold_) peer_check(cudaEventRecord(pr_.freed[l & 1], pr_.st));   // the layer's staging is free for l + 2
    }
    if (!hold_) issue_peer(l + 2);
    return pr_.mine;
}

const float* PromptPath::experts_finish(int rows, const float* norm, float eps, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    peer_check(cudaStreamWaitEvent(pr_.link, pr_.done, 0));
    peer_check(cudaMemcpyAsync(pr_.parts, pr_.h_part, (size_t) rows * LT * 4, cudaMemcpyHostToDevice, pr_.link));
    peer_check(cudaEventRecord(pr_.back, pr_.link));
    peer_check(cudaStreamWaitEvent(st, pr_.back, 0));
    prompt_join(pr_.own, pr_.parts, rows, LT, norm, eps, st);
    return pr_.own;
}

}  // namespace basalt::models::mistral5
