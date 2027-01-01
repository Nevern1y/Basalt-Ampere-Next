// src/models/museglimmer/session.cpp - a Muse Glimmer session's setup: the forward scratch its sessions share, the session's
// own buffers, and make_session.
#include "models/museglimmer/session_internal.hpp"
#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::museglimmer {

Shared::~Shared() {
    if (draft_done) cudaEventDestroy(draft_done);
    for (void* p : bufs) cudaFree(p);
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what attach_bytes counts. `blog`: the batch windows' logits; `head`: the head's rows (a split's
// later card runs no head).
template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t R, bool blog, A&& a, bool head = true, bool drafter = false, bool has_stq = false,
                bool mx8 = false) {
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, QG = 2 * qd + 2 * (int64_t) g.n_kv * g.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xn = f(R * E);
    s.qg = f(R * QG), s.qp = f(R * qd);
    s.act = a(std::max<size_t>(wg::act_bytes(std::max<int64_t>(E, qd)),
                               (size_t) std::max<int64_t>(R, kRows) * std::max<int64_t>(E, qd) * 2));
    if (mx8) {
        s.mx_in = f(R * std::max<int64_t>(E, qd));
        s.mx_q = a(bk::native_q8_1_bytes((int) std::max<int64_t>({E, qd, (int64_t) g.n_ff}), (int) R));
        s.mx_gu = f(2 * R * g.n_ff);
    } else {
        s.act_h = a(std::max<size_t>(wg::act_bytes(g.n_ff), (size_t) std::max<int64_t>(R, kRows) * g.n_ff * 2));
    }
    const int64_t attn_scratch = (int64_t) attn_scratch_floats(kRows, g.n_head, g.hd);
    // The raw head runs after the last attention merge. Its input workspace and output
    // must be disjoint, but both may reuse attention scratch in a plain ATX forward.
    const bool share = g.atx_only && !drafter;
    const int64_t head_floats = head ? R * g.vocab_rows() : 0;
    s.blog = blog ? f(R * g.n_vocab) : nullptr;
    s.io = (int32_t*) a(2 * R * 4);
    s.tree = (int32_t*) a((size_t) R * (kTreeSlots + 1) * 4);
    if (head && drafter && g.draft.layers > 0) lay_draft(s.draft, g, R, blog ? R : kRows, a);   // (the drafter runs on the main card)
    window_workspace(g, s.ws.partial_floats, s.ws.tickets_n, mx8, drafter, (int) R);
    const int64_t groups = (R + wg::kRows - 1) / wg::kRows;   // a call's groups each take their own part
    // The native workspace already includes every row. Only window_gemm's per-group
    // partial sums/tickets must be multiplied for a shared batch.
    if (!share) s.ws.partial_floats *= (size_t) groups;
    s.ws.tickets_n *= (size_t) groups;
    if (share) {
        const auto partial = (int64_t) s.ws.partial_floats;
        s.attn_scr = f(std::max(attn_scratch, head_floats + partial));
        s.hraw = head ? s.attn_scr : nullptr;
        s.ws.partial = a.base ? s.attn_scr + head_floats : nullptr;  // dry run has no backing
    } else {
        s.attn_scr = f(attn_scratch);
        s.hraw = head ? f(head_floats) : nullptr;
        if (s.ws.partial_floats) s.ws.partial = f((int64_t) s.ws.partial_floats);
    }
    if (s.ws.tickets_n) {
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
    if (has_stq) {
        const int64_t max_k = std::max<int64_t>(2 * std::max(E, qd), g.n_ff);
        const int64_t max_out = std::max<int64_t>(E, std::max<int64_t>(g.n_ff, QG));
        void* p = a(stq_decode_scratch_bytes((int) R, max_k, max_out));
        stq_decode_scratch_init(s.stq, p, (int) R, max_k, max_out);
    }
}

// A session's own buffers beside the pool: the picks and the logprobs' rows; with a drafter, its drafts (its rings are in
// the session's fixed region of the pool).
template <class A>
void lay_own(int32_t*& pick, float*& lp, DraftState* ds, const Geometry& g, int rows, A&& a) {
    pick = (int32_t*) a(4 * kBatchRows);   // the leader can draw the whole batch
    lp = (float*) a((bk::row_logprobs_scratch_floats(rows, g.n_vocab) + (size_t) rows * bk::kLogprobStride) * 4);
    const DraftGeometry& d = g.draft;
    if (!ds || d.layers == 0) return;
    ds->cells = draft_ring_cells(d);
    ds->anchor = (int32_t*) a(4);
    ds->ids = (int32_t*) a(kRows * 4);
    ds->conf = (float*) a(kRows * 4);
    ds->tree = (bk::DraftTree*) a(sizeof(bk::DraftTree));
    ds->tree_scale = (float*) a(2 * kTreeNodes * 4);
}

// Carve buffers from one 256-byte-aligned allocation so Shared::init and attach_bytes agree without per-buffer rounding.
struct SharedCarve {
    uint8_t* base = nullptr;
    size_t at = 0;
    void* operator()(size_t bytes) {
        alignas(16) static uint8_t mark[16];
        at = (at + 255) & ~(size_t) 255;
        void* p = base ? static_cast<void*>(base + at) : static_cast<void*>(mark);
        at += std::max<size_t>(bytes, 16);
        return p;
    }
};

}  // namespace

uint64_t native_prompt_bytes(int device) {
    return core::cuda_malloc_bytes(prefill::mmq::Context::fixup_bytes(device)) + core::cuda_malloc_bytes(4100);
}

uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows, bool streamed) {
    const Geometry& g = pack.geo;
    const bool use_draft = drafter && g.draft.layers > 0;
    const bool stq_scr = pack.has_stq;  // open_pack includes STQ drafter tensors
    uint64_t sum = 0;
    {
        Shared s;
        SharedCarve main;
        lay_shared(s, g, std::max(rows, window_rows(sessions)), sessions > 1, main, true, use_draft, stq_scr, pack.mx8);
        sum += core::cuda_malloc_bytes(std::max<size_t>(main.at, 256));
        if (sessions > 1 && !streamed) {
            SharedCarve side;
            lay_shared(s, g, kRows, false, side, true, use_draft, stq_scr, pack.mx8);
            sum += core::cuda_malloc_bytes(std::max<size_t>(side.at, 256));
        }
    }
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g, use_draft, pack.has_stq, prompt_stage_cells(g, kv, context), pack.mx8));
    if (g.native && !g.atx_only) sum += native_prompt_bytes(-1);
    int32_t* pick = nullptr;
    float* lp = nullptr;
    DraftState ds;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(pick, lp, use_draft ? &ds : nullptr, g, rows, count);
    return sum;
}

uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq, bool mx8) {
    Shared s;
    SharedCarve carve;
    lay_shared(s, g, window_rows(sessions), false, carve, false, false, has_stq, mx8);
    return core::cuda_malloc_bytes(std::max<size_t>(carve.at, 256)) +
           core::cuda_malloc_bytes(PromptPath::bytes(g, drafter && g.draft.layers > 0, has_stq, 0, mx8));
}

bool Shared::init(const MuseGlimmerModel& m, int rows, bool main, std::string& err, bool head) {
    R = rows;
    const bool batch_logits = main && m.sessions() > 1;
    const bool stq_scr = m.pack().has_stq || m.drafter_has_stq();
    SharedCarve dry;
    lay_shared(*this, m.geo(), R, batch_logits, dry, head, m.has_drafter(), stq_scr, m.pack().mx8);
    void* base = nullptr;
    bool ok = cudaMalloc(&base, std::max<size_t>(dry.at, 256)) == cudaSuccess;
    if (ok) {
        bufs.push_back(base);
        SharedCarve bind{static_cast<uint8_t*>(base)};
        lay_shared(*this, m.geo(), R, batch_logits, bind, head, m.has_drafter(), stq_scr, m.pack().mx8);
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the shared forward arena";
        return false;
    }
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (ok && m.has_drafter() && cudaEventCreateWithFlags(&draft_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    if (m.beside()) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, err)) return false;
    }
    return true;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    report_lsa();
    if (!m_.cut().split()) {
        const auto& tiers = journal_.tiers();
        const uint64_t staging = tiers.host() ? tiers.staged_bytes() : 0;
        const uint64_t fills = kv_fills_ ? kv_fills_ * journal_.config().tier().layer_bytes() : 0;
        basalt::log::info("basalt dense", "target: cuda_graph_captures=%llu cuda_graph_replays=%llu h2d_kv_mib=%.6f "
                          "kv_stage_B=%llu kv_fill_B=%llu (explicit page copies, excluding mapped reads)",
                          (unsigned long long) captures_, (unsigned long long) replays_, kv_metrics_valid_ ? double(staging + fills) / 1048576. : -1.,
                          (unsigned long long) staging, (unsigned long long) fills);
    }
    split_sync();
    graphs_.clear();
    split_graphs_.clear();
    if (d_hist_) cudaFree(d_hist_);
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    // the caches come from the KV pool as the conversation grows: the global layers' cells side by side in one range of
    // the context, the window layers' rings side by side in one range of the ring; the logits are a fixed region, mapped
    // while the session holds a conversation. On a split each card's layers from its own pool.
    pooled_.clear();
    pooled_.resize((size_t) m_.cut().cards());
    uint8_t* fixed = (uint8_t*) pooled_[0].add_fixed(pool_fixed_bytes(g_, m_.has_drafter(), m_.verify_rows()), err);
    if (!fixed) return false;
    if (hybrid_kv(m_.kv_type()) && !journal_.open(journal_config(g_, m_.kv_type(), m_.context(), (int) m_.flags().kv_resident),
                                                 &pooled_[0], nullptr, err))
        return false;
    for (int card = 0; card < m_.cut().cards(); ++card) {
        const core::OnDevice on(m_.device_of(card));
        core::PooledKv& pooled = pooled_[(size_t) card];
        std::vector<void*> full_at, ring_at;
        int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
        {
            std::vector<uint64_t> full, ring;
            pool_cells(g_, m_.kv_type(), full, ring, ring_cap, m_.cut().begin(card), m_.cut().end(card));
            if (!full.empty() && (full_cs = pooled.add_cells(full, m_.context(), full_at, err)) == 0) return false;
            if (!ring.empty() && (ring_cs = pooled.add_cells(ring, ring_cap, ring_at, err)) == 0) return false;
        }
        global_stride_ += journal_.active() ? journal_.config().body_row() : (uint64_t) full_cs;
        size_t full_next = 0, ring_next = 0;
        for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l) {
            SegKv& c = caches_[(size_t) l];
            if (g_.swa[(size_t) l]) {
                c.cap = ring_cap;
                c.k = ring_at[ring_next++];
                c.v = ring_at[ring_next++];
                c.cs = c.vcs = ring_cs;
            } else if (journal_.active()) {
                const int index = int(full_next++);
                c = {journal_.keys(index), journal_.values(index), m_.context(), (int64_t) journal_.config().warm_row(),
                     (int64_t) journal_.config().warm_row(), journal_.view(index), journal_.tiers().view(index)};
            } else {
                c.cap = m_.context();
                c.k = full_at[full_next++];
                c.v = full_at[full_next++];
                c.cs = c.vcs = full_cs;
            }
        }
        pooled.set_unmapped(m_.graph_bytes());
    }
    logits_ = (float*) fixed;
    m_.set_least(pooled_[0].least_backing());
    if (m_.has_drafter()) ds_ = std::make_unique<DraftState>();
    lay_own(pick_, lp_, ds_.get(), g_, m_.verify_rows(), [&](size_t bytes) { return alloc(bytes, ok); });
    if (ds_ && ok) {
        float sc[2 * kTreeNodes];
        std::fill(sc, sc + 2 * kTreeNodes, 1.0f / kTreeTemp);
        if (cudaMemcpy(ds_->tree_scale, sc, sizeof sc, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    if (ds_ && ok) {   // the rings in the fixed region (new pages come cleared); the drafts' and the commits' pinned staging
        pool_draft_rings(g_, m_.verify_rows(), fixed, ds_->dk, ds_->dv);
        for (auto [p, n] : {std::pair<void**, size_t>{(void**) &ds_->ids_h, kRows * 4}, {(void**) &ds_->conf_h, kRows * 4},
                            {(void**) &ds_->tok_h, kRows * 4}, {(void**) &ds_->pos_h, kRows * 12}, {(void**) &ds_->cpos_h, kBatchRows * 12},
                            {(void**) &ds_->tree_h, sizeof(bk::DraftTree)}}) {
            if (ok && cudaMallocHost(p, n) != cudaSuccess) ok = false;
            else if (ok) pinned_.push_back(*p);
        }
    }
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * kBatchRows) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    if (ok && ds_ && cudaMallocHost((void**) &tree_h_, (size_t) m_.verify_rows() * (kTreeSlots + 1) * 4) != cudaSuccess) ok = false;
    else if (ok && ds_) pinned_.push_back(tree_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err)) return false;
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    return !m_.cut().split() || split_init(err);
}

std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::museglimmer
