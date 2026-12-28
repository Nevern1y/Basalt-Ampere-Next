// src/models/museglimmer/split_forward.cpp - a split's run over the cards (split_run.hpp): the later cards' scratch and the
// hand-off, a window's graphs, a prompt chunk's or a picture's rows card by card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::museglimmer {

SplitShared::~SplitShared() {
    sync();
    batch.clear();
    for (Card& c : cards) {
        const core::OnDevice on(c.dev);
        c.sh.reset();
        if (c.done) cudaEventDestroy(c.done);
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    for (void* p : host) cudaFreeHost(p);
}

bool SplitShared::sync() const {
    bool ok = true;
    for (const Card& c : cards)
        if (c.stream) {
            const core::OnDevice on(c.dev);
            ok &= cudaStreamSynchronize(c.stream) == cudaSuccess;
        }
    return ok;
}

bool SplitShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    const int n = m.cut().cards();
    const size_t E = (size_t) m.geo().n_embd;
    cards.resize((size_t) n);
    peer = m.split_peer_ok();
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.device_of(c);
        const core::OnDevice on(cd.dev);
        if (cudaEventCreateWithFlags(&cd.done, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        if (c == 0) continue;
        if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(cd.dev);
            return false;
        }
        cd.sh = std::make_unique<Shared>();
        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err, true)) {
            err = "CUDA" + std::to_string(cd.dev) + ": " + err;
            return false;
        }
    }
    // the hand-off: each later card's input (x fp32, act bf16), then the rows back
    const size_t x = (size_t) rows * E * 4, act = (size_t) rows * E * 2;
    int taps = 0;
    for (int j = 0; j < kTaps; ++j) taps += m.has_drafter() && m.card_of(kTapLayers[j]) > 0;
    const size_t bytes = (size_t) (n - 1) * (x + act) + x + (size_t) taps * x;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for the split's hand-off";
        return false;
    }
    host.push_back(p);
    std::memset(p, 0, bytes);
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "the split's hand-off is not mapped";
        return false;
    }
    uint8_t* at = static_cast<uint8_t*>(d);
    into.assign((size_t) n, Hand{});
    for (int c = 1; c < n; ++c) {
        Hand& h = into[(size_t) c];
        h.x = reinterpret_cast<float*>(at);
        h.act = reinterpret_cast<float*>(at + x);
        at += x + act;
    }
    ret = reinterpret_cast<float*>(at);
    at += x;
    tap.assign(kTaps, nullptr);
    for (int j = 0; j < kTaps; ++j)
        if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
            tap[(size_t) j] = reinterpret_cast<float*>(at);
            at += x;
        }
    const auto staging = prompt_staging(n, peer, taps, prompt_chunk(m.geo()), m.geo().n_embd);
    if (!staging.slots) return true;
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, staging.bytes(), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for the split's prompt staging";
        return false;
    }
    host.push_back(hp);
    void* hd = nullptr;
    if (cudaHostGetDevicePointer(&hd, hp, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "the split's prompt staging is not mapped";
        return false;
    }
    auto* q = static_cast<uint8_t*>(hd);
    for (size_t i = 0; i < staging.slots; ++i) {
        host_x[i] = reinterpret_cast<float*>(q);   q += staging.plane;
        host_aux[i] = reinterpret_cast<float*>(q); q += staging.plane;
        host_gs[i] = reinterpret_cast<float*>(q);  q += staging.scales;
        if (i == 0 && taps) host_tap = reinterpret_cast<float*>(q);
        if (staging.slots == 2)
            for (int j = 0; j < kTaps; ++j)
                if (tap[(size_t) j]) {
                    deferred[i][j].host = reinterpret_cast<float*>(q);
                    q += staging.tap_bytes;
                }
    }
    return true;
}

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, sh_->R, err)) return false;
    sh_->split = std::move(sp);
    return true;
}

bool Session::split_sync() const {
    return !sh_ || !sh_->split || sh_->split->sync();
}

// The main card sends its layers' rows to the next card.
void Session::split_main_body(int rows, int64_t full_keys) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    {
        bk::PdlScope pdl(true, true);
        embed_tokens(m_, x.io, rows, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        layers(x, 0, m_.cut().end(0), rows, full_keys, stream_);
    }
    const SplitShared::Hand& h = sp.into[1];
    bk::copy_from_mapped(h.x, x.x, n, stream_);
    bk::copy_from_mapped(h.act, static_cast<const float*>(x.act), n / 2, stream_);
}

void Session::split_head_body(int rows, int head, float* logits) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    for (int j = 0; j < kTaps; ++j)   // the later cards' taps, in j order after the main card's
        if (sp.tap[(size_t) j]) {
            bk::copy_from_mapped(x.mlp, sp.tap[(size_t) j], n, stream_);
            drafter_tap(j, x.mlp, rows);
        }
    if (head <= 0) return;
    bk::copy_from_mapped(x.xn + (size_t) (rows - head) * E, sp.ret + (size_t) (rows - head) * E, (int64_t) head * E, stream_);
    bk::PdlScope pdl(true, true);
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// A later card: the rows of the card before it, its layers, the rows on to the next card or (the last) back to the main one.
void Session::split_card_body(int card, int rows, int64_t full_keys) {
    SplitShared& sp = *sh_->split;
    SplitShared::Card& cd = sp.cards[(size_t) card];
    Shared& x = *cd.sh;
    const cudaStream_t st = cd.stream;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    const SplitShared::Hand& in = sp.into[(size_t) card];
    bk::copy_from_mapped(x.x, in.x, n, st);
    bk::copy_from_mapped(static_cast<float*>(x.act), in.act, n / 2, st);
    {
        bk::PdlScope pdl(true, true);
        layers(x, m_.cut().begin(card), m_.cut().end(card), rows, full_keys, st);
    }
    if (card + 1 < m_.cut().cards()) {
        const SplitShared::Hand& out = sp.into[(size_t) card + 1];
        bk::copy_from_mapped(out.x, x.x, n, st);
        bk::copy_from_mapped(out.act, static_cast<const float*>(x.act), n / 2, st);
    } else {
        bk::copy_from_mapped(sp.ret, x.xn, n, st);
    }
}

// Capture the entire window before submitting its first graph. A failed submission leaves
// only a finite prefix of the chain in flight, with no waits on unsubmitted work.
bool Session::split_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err) {
    SplitShared& sp = *sh_->split;
    const int n = m_.cut().cards();
    if (!drain_split([&] { return sp.sync(); }, [&] { return cudaStreamSynchronize(stream_) == cudaSuccess; })) {
        err = "a card's stream failed";
        return false;
    }
    for (int c = 1; c < n; ++c) {   // the rows' tokens and positions, as the main card staged them
        SplitShared::Card& cd = sp.cards[(size_t) c];
        const core::OnDevice on(cd.dev);
        const auto e = cudaMemcpyAsync(cd.sh->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, cd.stream);
        if (e != cudaSuccess) {
            err = std::string("split input copy: ") + cudaGetErrorString(e);
            return false;
        }
    }
    std::vector<core::CapturedGraph>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) full_keys, (uint64_t) rows};
        for (int i = 0; i < view_->n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
        gs = sp.batch.find(key);
    } else if (auto it = split_graphs_.find(shape); it != split_graphs_.end()) {
        gs = &it->second;
    }
    if (!gs) {
        std::vector<core::CapturedGraph> fresh((size_t) n + 1);
        for (int c = 0; c < n; ++c) {
            const core::OnDevice on(m_.device_of(c));
            const cudaStream_t st = c > 0 ? sp.cards[(size_t) c].stream : stream_;
            if (!fresh[(size_t) c].begin(st, err)) return false;
            if (c > 0) split_card_body(c, rows, full_keys);
            else split_main_body(rows, full_keys);
            if (!fresh[(size_t) c].end(st, err)) return false;
        }
        if (head > 0 || std::any_of(sp.tap.begin(), sp.tap.end(), [](const float* p) { return p != nullptr; })) {
            if (!fresh.back().begin(stream_, err)) return false;
            split_head_body(rows, head, logits);
            if (!fresh.back().end(stream_, err)) return false;
        }
        gs = view_ ? &sp.batch.insert(std::move(key), std::move(fresh)) : &(split_graphs_[shape] = std::move(fresh));
    }
    auto stream = [&](int c) { return c == 0 ? stream_ : sp.cards[(size_t) c].stream; };
    auto launch = [&](int c) {
        if (c == n) return !gs->back().valid() || gs->back().launch(stream_, err);
        const core::OnDevice on(m_.device_of(c));
        if (!(*gs)[(size_t) c].launch(stream(c), err)) return false;
        const auto e = cudaEventRecord(sp.cards[(size_t) c].done, stream(c));
        if (e == cudaSuccess) return true;
        err = std::string("split event record: ") + cudaGetErrorString(e);
        return false;
    };
    auto wait = [&](int from, int to) {
        const core::OnDevice on(m_.device_of(to));
        const auto e = cudaStreamWaitEvent(stream(to), sp.cards[(size_t) from].done, 0);
        if (e == cudaSuccess) return true;
        err = std::string("split stream wait: ") + cudaGetErrorString(e);
        return false;
    };
    return launch_split(n, launch, wait);
}

// One chunk in flight on each card. The return wait for k follows submission of k+1, before the main card
// consumes k's draft taps or touches slot k again. Cancellation has no k+1, so it needs the explicit final wait.
model::Result Session::split_prefill(const model::PrefillRequest& r) {
    const int chunk = prompt_chunk(g_);
    int submitted = 0, pending = 0, slot = 0;
    const auto finish = [&] {
        split_drain_taps(slot ^ 1, pending, r.pos + submitted - pending);
        if (r.progress) {
            split_check(cudaStreamSynchronize(stream_), "completing a split chunk");
            r.progress(submitted);
        }
    };
    std::string err;
    try {
        while (submitted < r.n_tokens && !(r.stop && r.stop())) {
            const int64_t pos = r.pos + submitted;
            const int rows = (int) std::min<int64_t>(r.n_tokens - submitted, chunk - pos % chunk);
            split_prompt(r.tokens + submitted, nullptr, rows, pos, slot);
            if (pending) finish();
            submitted += rows;
            pending = rows;
            slot ^= 1;
        }
        if (pending) {
            split_check(cudaStreamWaitEvent(stream_, sh_->split->cards.back().done, 0), "waiting for the final split chunk");
            finish();
        }
    } catch (const std::exception& e) {
        err = e.what();
    }
    const bool drained = drain_split([&] { return split_sync(); }, [&] { return cudaStreamSynchronize(stream_) == cudaSuccess; });
    if (!err.empty() || !check(err)) return {model::Status::Error, "museglimmer: split prompt: " + err};
    if (!drained) return {model::Status::Error, "museglimmer: a split prompt stream failed"};
    hist_.insert(hist_.end(), r.tokens, r.tokens + submitted);
    head_rows_ = 0;
    stale_ = false;
    return {};
}

// ---- a prompt chunk or a picture's rows: each card's prompt path in turn, the residual and the next layer's input
// copied to the next card (no rounding at the cut). A pipeline delays the return wait by exactly one hand-off.
void Session::split_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0, int slot) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const bool pipe = slot >= 0;
    const int s = pipe ? slot : 0;
    sh_->prompt.set_tap_slot(s);
    if (tokens) sh_->prompt.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0));
    else sh_->prompt.picture(pic, n, pos0, caches_, stream_, m_.cut().end(0));
    const PromptPath* prev = &sh_->prompt;
    cudaStream_t prev_st = stream_;
    for (int c = 1; c < m_.cut().cards(); ++c) {
        const SplitShared::Card& before = sp.cards[(size_t) c - 1];
        SplitShared::Card& cd = sp.cards[(size_t) c];
        const bool xn = m_.pack().mx8 || g_.native || m_.layer(m_.cut().begin(c)).stq_qgkv.blob;   // the next layer's input as fp32 normed rows
        const size_t xb = (size_t) n * E * 4;
        const size_t a4b = xn ? 0 : basalt::prefill::fp4_dense::act_bytes(n, E);
        // Both activation buffers have whole-chunk capacity. Mapped copies require whole float4s even on odd tails.
        const int scales = (n + 3) & ~3;
        if (!sp.peer) {
            const core::OnDevice on(before.dev);
            bk::copy_from_mapped(sp.host_x[s], prev->x_rows(), (int64_t) n * E, prev_st);
            if (xn) bk::copy_from_mapped(sp.host_aux[s], prev->xn_rows(), (int64_t) n * E, prev_st);
            else {
                bk::copy_from_mapped(sp.host_aux[s], static_cast<const float*>(prev->a4_rows()), (int64_t) (a4b / 4), prev_st);
                bk::copy_from_mapped(sp.host_gs[s], prev->gs_rows(), scales, prev_st);
            }
        }
        {
            const core::OnDevice on(before.dev);
            split_check(cudaEventRecord(before.done, prev_st), "publishing prompt rows");
            // Wait snapshots the *previous* record of cd.done. Chunk k+1 can cross while k finishes;
            // k's taps are consumed on this stream before k+2 can overwrite either slot.
            if (pipe) split_check(cudaStreamWaitEvent(prev_st, cd.done, 0), "waiting for the previous prompt chunk");
        }
        const core::OnDevice on(cd.dev);
        PromptPath& p = cd.sh->prompt;
        p.taps_to(&sh_->prompt, stream_, sp.host_tap, pipe ? sp.deferred[s] : nullptr);
        split_check(cudaStreamWaitEvent(cd.stream, before.done, 0), "cudaStreamWaitEvent");
        const int32_t* pos = p.positions(n, pos0, cd.stream);
        if (sp.peer) {
            split_check(cudaMemcpyPeerAsync(p.x_rows(), cd.dev, prev->x_rows(), before.dev, xb, cd.stream), "cudaMemcpyPeerAsync");
            if (xn) {
                split_check(cudaMemcpyPeerAsync(p.xn_rows(), cd.dev, prev->xn_rows(), before.dev, xb, cd.stream), "cudaMemcpyPeerAsync");
            } else {
                split_check(cudaMemcpyPeerAsync(p.a4_rows(), cd.dev, prev->a4_rows(), before.dev, a4b, cd.stream), "cudaMemcpyPeerAsync");
                split_check(cudaMemcpyPeerAsync(p.gs_rows(), cd.dev, prev->gs_rows(), before.dev, (size_t) n * 4, cd.stream), "cudaMemcpyPeerAsync");
            }
        } else {
            bk::copy_from_mapped(p.x_rows(), sp.host_x[s], (int64_t) n * E, cd.stream);
            if (xn) bk::copy_from_mapped(p.xn_rows(), sp.host_aux[s], (int64_t) n * E, cd.stream);
            else {
                bk::copy_from_mapped(static_cast<float*>(p.a4_rows()), sp.host_aux[s], (int64_t) (a4b / 4), cd.stream);
                bk::copy_from_mapped(p.gs_rows(), sp.host_gs[s], scales, cd.stream);
            }
        }
        p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false);
        prev = &p;
        prev_st = cd.stream;
    }
    const SplitShared::Card& lastc = sp.cards.back();
    {
        const core::OnDevice on(lastc.dev);
        split_check(cudaEventRecord(lastc.done, prev_st), "cudaEventRecord");
    }
    if (!pipe) split_check(cudaStreamWaitEvent(stream_, lastc.done, 0), "cudaStreamWaitEvent");
}

// The main stream already waits on the last card's completion record for this slot.
void Session::split_drain_taps(int slot, int rows, int64_t pos) {
    if (!ds_) return;
    PromptPath& main = sh_->prompt;
    const auto& taps = sh_->split->deferred[slot];
    for (int j = 0; j < kTaps; ++j)
        if (taps[j].host) main.consume_tap(taps[j], j, rows, stream_, slot);
    main.draft_commit(*ds_, rows, pos, stream_, slot);
}

}  // namespace basalt::models::museglimmer
