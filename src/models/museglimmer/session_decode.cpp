// src/models/museglimmer/session_decode.cpp - a Muse Glimmer session's decode windows (its own and a batch's) and the sampling
// calls on a window's rows.
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

model::Result Session::decode_window(const model::DecodeRequest& r) { return decode(r, false); }

model::Result Session::decode_tail(const model::DecodeRequest& r) {
    if (r.n_tokens != 1 || tail_pos_ < 0 || r.pos != tail_pos_ || *r.tokens != tail_token_)
        return {model::Status::Refused, "museglimmer: prepared prompt row does not match the next decode"};
    return decode(r, true);
}

model::Result Session::decode(const model::DecodeRequest& r, bool prepared) {
    tail_pos_ = -1;
    if (r.n_tokens < 1) return {model::Status::Error, "museglimmer: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    if (!prepared) {
        if (journal_.active() && !journal_.prepare(r.pos, std::min(r.n_tokens, m_.verify_rows()), stream_, err))
            return {model::Status::Error, "museglimmer: " + err};
        if (model::Result t; tree_window(r, t)) return t;
    }
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    const int cap = m_.verify_rows();
    for (int t0 = 0; t0 < r.n_tokens; t0 += cap) {
        const int n = std::min(cap, r.n_tokens - t0);
        if (t0 && journal_.active() && !journal_.prepare(r.pos + t0, n, stream_, err))
            return {model::Status::Error, "museglimmer: " + err};
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (prepared) {
            // The prefix checkpoint covers neither this cell nor this row's draft taps.
            bk::PdlScope pdl(true, true);
            project_head(tail_row_ + 1, 1, logits_);
        } else if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "museglimmer: " + err};
        m_.streamer().profile_stage(core::DenseStage::commit, stream_);
        const float* taps = x_->draft.dacc;
        if (prepared && ds_) taps += (size_t) tail_row_ * g_.n_embd;
        draft_commit(taps, n, r.pos + t0, stream_);
        m_.streamer().profile_stage(core::DenseStage::idle, stream_);
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the pick failed"};
        m_.streamer().profile_collect();
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "museglimmer: copying the logits failed"};
    }
    if (!alone() && core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the window failed"};
    return {};
}

// A solo window over the drafter's tree: the request's drafts are the tree's first nodes (draft_end; best-first, so a
// prefix is a tree), row t node t at position pos + depth(t), its k and v in the cell of pos + t, its keys the cells of its
// ancestors (attention.hpp's key table), so each row gets the bits of a path window of its own path. Row t draws at its
// depth, as that window's row would; the kept path runs from the root through the nodes whose token is their parent's
// pick. Its cells, tap sums and logits then move to rows 0 .. L - 1: the session is where a path window of the kept drafts
// leaves it, and the output is the plain decode's. History nodes, if any, have explicit parents.
// A split's windows run on several cards, which hold no tree: they verify the path.
bool Session::tree_window(const model::DecodeRequest& r, model::Result& res) {
    if (!ds_ || !ds_->tree_ready) return false;
    ds_->tree_ready = false;
    const auto& tr = ds_->proposal;
    const int N = r.n_tokens;
    if (view_ || m_.cut().split() || !r.tree_accepted || !r.row_tokens || r.history_len > 0 || N < 2 ||
        !tr.tree() || !tr.matches(r.pos, r.tokens, N)) return false;
    // A chain (including one extended from history) is a plain verification window.
    bool chain = true;
    for (int i = 1; i < N && chain; ++i) chain = tr.parent[i] == i - 1;
    if (chain) return false;
    const int32_t* tok = tr.tokens;
    const int32_t* par = tr.parent;
    const int32_t* dep = tr.depth;
    const int E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    int32_t pos[kTreeNodes];
    int32_t* tab = tree_h_;
    int32_t* depth = tree_h_ + (size_t) N * kTreeSlots;
    for (int t = 0; t < N; ++t) {
        depth[t] = dep[t];
        pos[t] = (int32_t) (r.pos + dep[t]);
        int32_t* row = tab + (size_t) t * kTreeSlots;
        row[0] = (int32_t) r.pos;
        for (int u = t; u >= 0; u = par[u]) row[1 + dep[u]] = (int32_t) (r.pos + u);
    }
    std::string err;
    if (!forward(tok, N, r.pos, N, err, pos, true)) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    const int32_t* p = draw(r, 0, N, err, stream_, x_->tree + (size_t) N * kTreeSlots);
    if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: the pick failed"};
        return true;
    }
    // the kept path: path[k] the node at depth k, out[k] the pick after it
    TreeCompact tc;
    int32_t out[kTreeNodes];
    int L = 0;
    for (int cur = 0;;) {
        tc.path[L] = cur;
        out[L++] = p[cur];
        int next = -1;
        for (int c = cur + 1; c < N && next < 0; ++c)
            if (par[c] == cur && tok[c] == p[cur]) next = c;
        if (next < 0) break;
        cur = next;
    }
    m_.streamer().profile_collect();
    tc.len = L;
    head_rows_ = L;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int k = 0; k < L; ++k) hist_.push_back(tok[tc.path[k]]);
    if (tc.path[L - 1] != L - 1) {   // the path's cells, tap sums and logits to rows 0 .. L - 1, in order
        tc.n = g_.n_layers;
        for (int l = 0; l < g_.n_layers; ++l) {
            tc.c[l] = caches_[(size_t) l];
            tc.cell_bytes[l] = (int32_t) kv_cell_bytes(m_.layer_kv_type(l), g_.n_kv, g_.hd);
        }
        tc.w0 = r.pos;
        m_.streamer().profile_stage(core::DenseStage::compact, stream_);
        tree_compact(tc, stream_);
        float* dacc = x_->draft.dacc;
        for (int k = 1; k < L; ++k)
            if (tc.path[k] != k) {
                cudaMemcpyAsync(dacc + (size_t) k * E, dacc + (size_t) tc.path[k] * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(logits_ + (size_t) k * V, logits_ + (size_t) tc.path[k] * V, (size_t) V * 4, cudaMemcpyDeviceToDevice,
                                stream_);
            }
    }
    m_.streamer().profile_stage(core::DenseStage::commit, stream_);
    draft_commit(x_->draft.dacc, L, r.pos, stream_);
    m_.streamer().profile_stage(core::DenseStage::idle, stream_);
    m_.streamer().profile_defer_tail();
    std::copy(out, out + L, r.row_tokens);
    *r.tree_accepted = L - 1;
    if (r.next_token) *r.next_token = out[L - 1];
    if (r.logits && core::device_copy(r.logits, logits_ + (size_t) (L - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: copying the logits failed"};
        return true;
    }
    if (!alone() && core::window_sync::host_sync(stream_) != cudaSuccess)
        res = {model::Status::Error, "museglimmer: the window failed"};
    else res = {};
    return true;
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_) {
        err = stale().message;
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (journal_.active()) {
        for (int i = 0; i < v.n; ++i) {
            auto& cache = static_cast<Session*>(v.ss[i])->journal_;
            if (!cache.prepare(v.reqs[i].pos, v.reqs[i].n_tokens, v.stream, err)) return false;
        }
    }
    key.push_back((uint64_t) stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data()));
    if (ds_ && !no_context(v)) {   // the drafter context's positions (batch_commit, in the graph)
        int32_t* h = ds_->cpos_h;
        for (int r = 0; r < v.w.rows; ++r) h[r * 3] = h[r * 3 + 1] = h[r * 3 + 2] = v.w.positions[(size_t) r];
        cudaMemcpyAsync(sh_->draft.cpos, h, (size_t) v.w.rows * 3 * 4, cudaMemcpyHostToDevice, stream_);
    }
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    if (m_.streamer().active() && !sh_->prompt.lend_to_decode(v.stream, err)) return false;
    view_ = &v;
    bool ok = true;
    if (m_.cut().split()) ok = split_window(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog, 0, err);
    else body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog);
    if (ok && ds_ && !no_context(v)) {
        m_.streamer().profile_stage(core::DenseStage::commit, v.stream);
        batch_commit(v);
        m_.streamer().profile_stage(core::DenseStage::idle, v.stream);
    }
    view_ = nullptr;
    return ok;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    if (ds_) {
        if (no_context(v)) draft_reset(r.pos + r.n_tokens);
        else note_commit(*ds_, r.pos, r.n_tokens);   // batch_commit wrote them
    }
    head_rows_ = h;
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "museglimmer: " + e};
    return {};
}

model::Result Session::resample_row(int row, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, bias, false, pick_, &t, e))
        return {model::Status::Error, "museglimmer: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "museglimmer: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "museglimmer: the log probabilities failed"};
    return {};
}

// identity_words supplies the validated global KV mode. Report the window layers separately.
std::string Session::info_words() const {
    const auto mode = m_.flags().atx_int8 ? "int8" : "fp16";
    return std::string("swa_kv=") + kv_name(layer_kv(m_.kv_type(), true)) +
           " vram_reserve_mib=" + std::to_string(m_.card_spare() >> 20) +
           (m_.kv_type() == KvType::Hybrid4LSA ? " attention=adaptive-lsa kv_resident=" + std::to_string(m_.flags().kv_resident) +
                " lsa_first_full=1 host_kv_bytes=" + std::to_string(journal_.config().tier().host_bytes()) :
                sparse_kv(m_.kv_type()) ? " attention=bounded-lsa" : " attention=full") +
           (journal_.active() ? " kv_sink=128 kv_tail=" + std::to_string(journal_.config().tail()) +
                (journal_.config().refined() ? " kv_recent=int8" : " kv_recent=fp16") + " kv_group=128" : "") +
           (g_.atx ? std::string(" atx_activations=") + mode : "") +
           (g_.atx_only ? std::string(" dense_prefill=") + (m_.flags().prefill_int8 ? "int8" : mode) : "") +
           (scaled_i8(m_.kv_type()) ? " kv_group=" + std::to_string(i8_group(m_.kv_type())) : "") +
           " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) +
           " host_weight_bytes=" + std::to_string(m_.host_weight_bytes()) +
           " host_embedding_bytes=" + std::to_string(m_.host_embd_bytes()) +
           " host_selector_bytes=" + std::to_string(m_.host_selector_bytes()) +
           " verify_rows=" + std::to_string(m_.verify_rows()) + " " + program::spill_words({});
}

// Dense model: no routed experts.
bool Session::expert_map(int64_t&, std::vector<uint8_t>&, std::vector<uint32_t>&) { return false; }

// SLEEP / WAKE: keep the journal and all host backing, return revocable GPU copies.
model::Result Session::set_low_memory(bool down, int64_t&) {
    tail_pos_ = -1;
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.streamer().sync())
        return {model::Status::Error, "museglimmer: the session stream failed"};
    if (down && m_.streamer().reclaim() != cudaSuccess)
        return {model::Status::Error, "museglimmer: cannot release projection memory"};
    return down ? release_body() : model::Result{};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "museglimmer: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    tail_pos_ = -1;
    hist_.assign(tokens, tokens + n);
    return {};
}

}  // namespace basalt::models::museglimmer
