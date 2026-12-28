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
    for (int i = 0; i < 2; ++i) {
        if (pipe_done[i]) cudaEventDestroy(pipe_done[i]);
        if (pipe_free[i]) cudaEventDestroy(pipe_free[i]);
    }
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
        if (c == 0 && !peer) {   // pipe_done lives on the main card: recorded on its stream
            for (int i = 0; i < 2; ++i)
                if (cudaEventCreateWithFlags(&pipe_done[i], cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    err = "cannot create the split's pipeline events";
                    return false;
                }
        }
        if (c == 1 && !peer) {   // pipe_free lives on the last card: recorded on its stream
            for (int i = 0; i < 2; ++i)
                if (cudaEventCreateWithFlags(&pipe_free[i], cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    err = "cannot create the split's pipeline events";
                    return false;
                }
        }
        if (c == 0) continue;
        if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(cd.dev);
            return false;
        }
        cd.sh = std::make_unique<Shared>();
        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err)) {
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
    if (!peer) {
        // the prompt hand-off stages through page-locked host memory (a prompt chunk is prompt_chunk() rows); two slots
        // for the chunk pipeline: card 0 fills one while the last card reads the other
        const size_t chunk = (size_t) prompt_chunk(m.geo());
        const size_t pxb = chunk * E * 4;
        const size_t slotb = 2 * pxb + chunk * 4;
        const size_t tapb = (size_t) kTaps * chunk * E * 2;   // one chunk parity's pipelined tap slots
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, 2 * slotb + chunk * E * 2 + 2 * tapb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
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
        uint8_t* q = static_cast<uint8_t*>(hd);
        for (int i = 0; i < 2; ++i) {
            host_x[i] = reinterpret_cast<float*>(q);   q += pxb;
            host_aux[i] = reinterpret_cast<float*>(q); q += pxb;
            host_gs[i] = reinterpret_cast<float*>(q);  q += chunk * 4;
        }
        host_tap = reinterpret_cast<float*>(q); q += chunk * E * 2;
        host_tap_pipe = reinterpret_cast<float*>(q);
        host_tap_tap_elems = (int64_t) (chunk * E / 2);
        host_tap_slot_elems = (int64_t) kTaps * host_tap_tap_elems;
    }
    return true;
}

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, sh_->R, err)) return false;
    for (size_t c = 1; c < sp->cards.size(); ++c) sp->cards[c].sh->prompt.stage_tap_host(sp->host_tap);
    if (sp->cards.size() > 1 && sp->host_tap_pipe)
        sp->cards[1].sh->prompt.stage_tap_pipe(sp->host_tap_pipe, sp->host_tap_slot_elems, sp->host_tap_tap_elems);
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
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !sp.sync()) {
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

// ---- a prompt chunk or a picture's rows: each card's prompt path in turn, the residual and the next layer's input
// copied to the next card (no rounding at the cut); the main card's stream waits for the last card.
void Session::split_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0, int slot, bool last) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const bool pipe = slot >= 0 && !sp.peer && m_.cut().cards() == 2;
    const int s = pipe ? (slot & 1) : 0;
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
        const size_t a4b = basalt::prefill::fp4_dense::act_bytes(n, E);
        if (!sp.peer) {   // no peer access: the previous card writes the rows to page-locked host memory
            if (pipe && sp.pipe_used[s])   // the last card has yet to read this slot (the chunk two back)
                split_check(cudaStreamWaitEvent(stream_, sp.pipe_free[s], 0), "cudaStreamWaitEvent");
            const core::OnDevice on(before.dev);
            bk::copy_from_mapped(sp.host_x[s], prev->x_rows(), (int64_t) n * E, prev_st);
            if (xn) bk::copy_from_mapped(sp.host_aux[s], prev->xn_rows(), (int64_t) n * E, prev_st);
            else {
                bk::copy_from_mapped(sp.host_aux[s], static_cast<const float*>(prev->a4_rows()), (int64_t) (a4b / 4), prev_st);
                bk::copy_from_mapped(sp.host_gs[s], prev->gs_rows(), n, prev_st);
            }
        }
        if (pipe) {
            const core::OnDevice on(before.dev);
            split_check(cudaEventRecord(sp.pipe_done[s], prev_st), "cudaEventRecord");
        } else {
            const core::OnDevice on(before.dev);
            split_check(cudaEventRecord(before.done, prev_st), "cudaEventRecord");
        }
        const core::OnDevice on(cd.dev);
        PromptPath& p = cd.sh->prompt;
        p.taps_to(&sh_->prompt, stream_);
        p.set_tap_slot(s);
        p.set_tap_pipe(pipe && m_.has_drafter());
        split_check(cudaStreamWaitEvent(cd.stream, pipe ? sp.pipe_done[s] : before.done, 0), "cudaStreamWaitEvent");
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
                bk::copy_from_mapped(p.gs_rows(), sp.host_gs[s], n, cd.stream);
            }
            if (pipe) {   // the slot is free for card 0's write of the chunk two ahead
                split_check(cudaEventRecord(sp.pipe_free[s], cd.stream), "cudaEventRecord");
                sp.pipe_used[s] = true;
            }
        }
        p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false);
        prev = &p;
        prev_st = cd.stream;
    }
    if (pipe && !last) return;   // the last card is still on this chunk: the main card moves on to the next one
    const SplitShared::Card& lastc = sp.cards.back();
    {
        const core::OnDevice on(lastc.dev);
        split_check(cudaEventRecord(lastc.done, prev_st), "cudaEventRecord");
    }
    split_check(cudaStreamWaitEvent(stream_, lastc.done, 0), "cudaStreamWaitEvent");
}

// [split] A pipelined chunk's deferred drafter work on the main card: the last card's taps are in the host slots (their
// events on its stream); project them into the chunk's tap sum and commit the chunk, in j order. Called after the next
// chunk is queued, so it falls in the gap the main card has before the one after it.
void Session::split_drain_taps(int slot, int rows, int64_t pos) {
    SplitShared& sp = *sh_->split;
    if (m_.cut().cards() < 2 || !m_.has_drafter()) return;
    const int E = g_.n_embd;
    PromptPath& mainp = sh_->prompt;
    PromptPath& cp = sp.cards[1].sh->prompt;
    const int l0 = m_.cut().begin(1);
    const core::OnDevice on(m_.device());
    for (int j = 0; j < kTaps; ++j) {
        if (kTapLayers[j] < l0) continue;   // that tap ran on the main card: already in the chunk's sum
        const int64_t half = (int64_t) rows * E / 2;
        split_check(cudaStreamWaitEvent(stream_, cp.ptap_sent_ev(slot, j), 0), "cudaStreamWaitEvent");
        bk::copy_from_mapped(reinterpret_cast<float*>(mainp.tap_act()), cp.ptap_slot(slot, j), half, stream_);
        mainp.tap_project(j, rows, stream_, slot);
        split_check(cudaEventRecord(cp.ptap_used_ev(slot, j), stream_), "cudaEventRecord");
    }
    if (ds_) mainp.draft_commit(*ds_, rows, pos, stream_, slot);
}

}  // namespace basalt::models::museglimmer
