// src/models/museglimmer/session_forward.cpp - a Muse Glimmer session's forward: a call's staging, the window's graph, the
// layers' body and the draw.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"

namespace basalt::models::museglimmer {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// The global layers' launch bound: a power of two at least the keys of the call's last position.
int64_t Session::full_keys_of(int64_t last) {
    int64_t k = 256;
    while (k < last + 1) k <<= 1;
    return k;
}

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`); returns the global layers'
// launch bound.
int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[R + i]);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
    staged_h_ = io;
    return full_keys_of(last);
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const int32_t* positions,
                      bool tree) {
    capturing_ = false;
    const int64_t keys = stage(tokens, rows, pos0, positions);
    if (tree)
        cudaMemcpyAsync(x_->tree, tree_h_, (size_t) rows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, stream_);
    const uint64_t key = ((uint64_t) tree << 62) | ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    if (m_.cut().split()) return split_window(rows, head, keys, logits_, key, err) && check(err);
    const bool streamed = m_.streamer().active();
    if (streamed && head > 0 && !sh_->prompt.lend_to_decode(stream_, err)) return false;
    const uint64_t gen = m_.streamer().generation();
    if (graph_gen_ != gen) {
        graphs_.clear();
        direct_.clear();
        graph_gen_ = gen;
    }
    const bool can_graph = !m_.streamer().profiling() && (!streamed || (m_.graph_bytes() && m_.streamer().all_cached()));
    if (!can_graph) {
        body(rows, head, keys, logits_, tree);
        return check(err);
    }
    auto it = graphs_.find(key);
    if (it != graphs_.end()) {
        if (!it->second.launch(stream_, err) || !check(err)) return false;
        ++replays_;
        if (streamed) m_.streamer().record_cached_pass();
        return true;
    }
    if (direct_.insert(key).second || (streamed && graphs_.size() >= 4)) {   // a shape's first window runs direct
        body(rows, head, keys, logits_, tree);
        return check(err);
    }
    capturing_ = true;
    core::CapturedGraph gr;
    if (!gr.begin(stream_, err)) return false;
    body(rows, head, keys, logits_, tree);
    if (!gr.end(stream_, err)) return false;
    if (!gr.launch(stream_, err)) return false;
    ++captures_;
    graphs_.emplace(key, std::move(gr));
    return check(err);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of layer l for the rows of the call: the batch window's segments, or this session's own.
KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) l];
    return s;
}

// The attention of `rows` rows in groups of up to kRows (its split scratch holds kRows rows), each group's segments
// those of its rows: a row's arithmetic does not depend on the rows beside it.
void Session::attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.gate = a.gate + (size_t) r0 * a.ld_gate;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.stq_suh) g.stq_r0 = a.stq_r0 + r0;
        if (a.tree) g.tree = a.tree + (size_t) r0 * kTreeSlots;
        if (a.kv.at.n > 0) {   // the segments that hold rows r0 .. r0 + n - 1, their first rows from r0
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, st);
    }
}

// y [rows][m.rows], its rows `ld_y` apart, = m times the bf16 rows of `act` (window_gemm.hpp's). An 8-bit pack's matrix
// (`ld_y` is m.rows): the rows widened to fp32 (exact), rounded to Q8_1 and multiplied on the MXFP8 decode kernel, W8A8.
void Session::product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st) {
    if (m_.pack().mx8) {
        bk::to_f32(static_cast<const uint16_t*>(act), x.mx_in, (int64_t) rows * m.K, st);
        bk::native_quantize_q8_1(x.mx_in, x.mx_q, (int) m.K, rows, st);
        bk::native_mxfp8_mmvq(m.w, x.mx_q, y, (int) m.K, (int) m.rows, rows, st);
        return;
    }
    if (m.native()) return native_product(m, act, y, rows, x.ws, st);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    wg::gemm(c, act, rows, x.ws, st);
}

// An 8-bit pack's MLP over the bf16 rows in x.act into x.mlp: gate and up (the two halves of ffn_gate_up) in one launch on
// one Q8_1 input, their SwiGLU rounded to Q8_1, then down.
void Session::mx8_mlp(const Shared& x, const LayerWeights& w, int rows, cudaStream_t st) {
    const int E = g_.n_embd, F = g_.n_ff;
    float *gate = x.mx_gu, *up = x.mx_gu + (size_t) x.R * F;
    bk::to_f32(static_cast<const uint16_t*>(x.act), x.mx_in, (int64_t) rows * E, st);
    bk::native_quantize_q8_1(x.mx_in, x.mx_q, E, rows, st);
    bk::native_mxfp8_mmvq_pair(w.gate_up.w, w.gate_up.w + mx8_bytes(F, E), x.mx_q, gate, up, E, F, rows, st);
    bk::native_swiglu_quantize_q8_1(gate, up, x.mx_q, F, rows, st);
    bk::native_mxfp8_mmvq(w.down.w, x.mx_q, x.mlp, F, E, rows, st);
}

// The layers and the head over `rows` rows (tokens and positions staged): every row's final normed state into x.xn, the
// head over the last `head` rows into `logits` ([head][V], scaled and softcapped). Every product is the release's NVFP4
// weights against bf16 activations (A16); an 8-bit pack's are its MXFP8 weights against those rows rounded to Q8_1.
void Session::body(int rows, int head, int64_t full_keys, float* logits, bool tree, const PromptPath::Prefix* prefix) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int32_t* tok = x.io;
    if (m_.streamer().active()) m_.streamer().begin_pass();
    bk::PdlScope pdl(true, true);
    embed_tokens(m_, tok, rows, x.x, stream_);
    wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    layers(x, 0, g_.n_layers, rows, full_keys, stream_, tree, prefix);
    if (head > 0) project_head(rows, head, logits);
    else m_.streamer().profile_stage(core::DenseStage::idle, stream_);
}

void Session::project_head(int rows, int head, float* logits) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    m_.streamer().profile_stage(core::DenseStage::head, stream_);
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
    if (m_.streamer().profiling() && hm.bytes) m_.streamer().profile_resident(hm.bytes);
    m_.streamer().profile_stage(core::DenseStage::idle, stream_);
}

void Session::layers(Shared& x, int l0, int l1, int rows, int64_t full_keys, cudaStream_t st, bool tree,
                     const PromptPath::Prefix* prefix) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.hd, kd = (int64_t) g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    core::DenseWeightStreamer* sm = m_.streamer().active() ? &m_.streamer() : nullptr;
    core::DenseWeightStreamer* prof = m_.streamer().profiling() ? &m_.streamer() : nullptr;
    const auto bind_m = [&](const Mat& src, core::ScopedStreamWeight& guard) {
        if (prof && src.w && src.stream_id == core::kNoStreamId && src.bytes) prof->profile_resident(src.bytes);
        guard = core::ScopedStreamWeight(sm, src.stream_id, src.w, st);
        Mat out = src;
        out.w = guard.get();
        return out;
    };
    const auto bind_s = [&](const StqMat& src, core::ScopedStreamWeight& guard) {
        if (prof && src.blob) prof->profile_resident(src.bytes);
        guard = core::ScopedStreamWeight(sm, src.stream_id, src.blob, st);
        StqMat out = src;
        out.blob = guard.get();
        return out;
    };
    for (int l = l0; l < l1; ++l) {   // a layer starts with its attention's input in x.act
        if (prof) prof->profile_stage(core::DenseStage::projection, st);
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        Prep p;
        p.q = x.qg;
        float* gate = x.qg + qd;
        if (g_.native) {
            gate = x.qg + qd * rows;
            float* k = gate + qd * rows;
            float* v = k + kd * rows;
            const bool shared_atx = atx::supported(w.q.type) && atx::supported(w.attn_gate.type) &&
                                    atx::supported(w.k.type) && atx::supported(w.v.type);
            if (prefix) {
                const auto rotated = atx::rotate_input(x.act, true, E, rows, x.ws.partial, st, w.q.activations);
                sh_->prompt.atx_qgkv(l, prefix->rows, st, &rotated, x.qg);
                // The prefix must finish reading its oldest sliding cell before the tail can replace it.
                sh_->prompt.prefix_attention(l, *prefix, caches_[(size_t) l], st);
            } else if (shared_atx) {
                const auto rotated = atx::rotate_input(x.act, true, E, rows, x.ws.partial, st, w.q.activations);
                const auto run_rot = [&](const Mat& src, float* out) {
                    core::ScopedStreamWeight g;
                    const Mat m = bind_m(src, g);
                    atx::product_rotated(m.type, m.w, rotated, (int) m.rows, out, (int) m.rows, m.rotary_rows, st);
                };
                run_rot(w.q, x.qg);
                run_rot(w.attn_gate, gate);
                run_rot(w.k, k);
                run_rot(w.v, v);
            } else {
                {
                    core::ScopedStreamWeight gq;
                    native_product(bind_m(w.q, gq), x.act, x.qg, rows, x.ws, st);
                }
                {
                    core::ScopedStreamWeight gg;
                    native_product(bind_m(w.attn_gate, gg), x.act, gate, rows, x.ws, st);
                }
                {
                    core::ScopedStreamWeight gk;
                    native_product(bind_m(w.k, gk), x.act, k, rows, x.ws, st);
                }
                {
                    core::ScopedStreamWeight gv;
                    native_product(bind_m(w.v, gv), x.act, v, rows, x.ws, st);
                }
            }
            p.k = k, p.v = v, p.ldq = qd, p.ldk = p.ldv = kd;
        } else {
            if (w.stq_qgkv.present()) {
                core::ScopedStreamWeight gqg;
                const auto q = dense_of(bind_s(w.stq_qgkv, gqg));
                stq_dense_gemm(q, x.act, true, x.qg, QG, rows, x.stq, st);
                // Finish the prefix's causal read before writing the tail's cell, including at SWA wrap.
                if (prefix) sh_->prompt.prefix_query(q, l, *prefix, caches_[(size_t) l], st);
            } else {
                core::ScopedStreamWeight gqg;
                product(x, bind_m(w.qgkv, gqg), x.qg, QG, rows, x.act, st);
            }
            p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        }
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm;
        p.sh = s;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        p.tree = tree ? x.tree : nullptr;
        if (prof) prof->profile_stage(core::DenseStage::attention, st);
        attn_prep(p, rows, st);
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = gate, a.ld_gate = p.ldq, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.max_keys = full_keys;   // attn_chunks also applies the SWA bound
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        if (w.stq_o.present()) {
            // Acquire stq_o before reading .suh() so streamed blobs are never dereferenced while null.
            core::ScopedStreamWeight go;
            const StqMat stq_o = bind_s(w.stq_o, go);
            a.stq_suh = stq_o.suh();
            a.stq_hi = x.stq.act_hi;
            a.stq_inv = x.stq.act_inv;
            a.stq_r0 = 0;
            a.stq_T = rows;
            attn_rows(a, qd, rows, st);
            if (prof) prof->profile_stage(core::DenseStage::projection, st);
            if (prefix) sh_->prompt.prefix_output(dense_of(stq_o), l, prefix->rows, st);
            stq_dense_gemm_prepped(dense_of(stq_o), x.tmp, E, rows, x.stq, st);
        } else {
            attn_rows(a, qd, rows, st);
            if (prof) prof->profile_stage(core::DenseStage::projection, st);
            core::ScopedStreamWeight go;
            const Mat o = bind_m(w.o, go);
            if (prefix) sh_->prompt.prefix_output(o, l, prefix->rows, st);
            product(x, o, x.tmp, E, rows, x.act, st);
        }
        // the post-attention norm and residual, then the MLP's input
        add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, st);
        // the MLP: gate and up in one call, their SwiGLU out fused into down (or bf16 rows for NVFP4 down)
        if (prof) prof->profile_stage(core::DenseStage::gate_up, st);
        if (m_.pack().mx8) {
            core::ScopedStreamWeight ggu, gd;
            LayerWeights lw = w;
            lw.gate_up = bind_m(w.gate_up, ggu);
            lw.down = bind_m(w.down, gd);
            mx8_mlp(x, lw, rows, st);
        } else if (w.stq_gate.present()) {   // the loader requires all three STQ projections together
            if (!sm) {
                stq_dense_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x.act, true, x.mlp, E, rows, x.stq, st);
            } else {
                core::ScopedStreamWeight gd;
                StqDenseMat down;
                {
                    core::ScopedStreamWeight gg, gu;
                    const auto gate_mat = dense_of(bind_s(w.stq_gate, gg));
                    const auto up_mat = dense_of(bind_s(w.stq_up, gu));
                    stq_dense_gate_up(gate_mat, up_mat, x.act, true, rows, x.stq, st);
                    // Down's first consumer is the fused SwiGLU, not the gate/up products. The two slots
                    // are free for next-layer DMA as soon as SwiGLU has read their output scales.
                    down = dense_of(bind_s(w.stq_down, gd));
                    stq_dense_prepare_down(gate_mat, up_mat, down, rows, x.stq, st);
                    if (prefix) sh_->prompt.streamed_mlp(gate_mat, up_mat, down, l, prefix->rows, st, gg, gu);
                }
                sm->profile_stage(core::DenseStage::down, st);
                stq_dense_gemm_prepped(down, x.mlp, E, rows, x.stq, st);
                if (prefix) sh_->prompt.finish_layer(l, prefix->rows, st);
            }
        } else if (g_.native) {
            {
                core::ScopedStreamWeight gg, gu;
                const Mat mg = bind_m(w.gate, gg);
                const Mat mu = bind_m(w.up, gu);
                native_swiglu(mg, mu, x.act, x.act_h, nullptr, rows, x.ws, st);
                if (prefix) sh_->prompt.prefix_gate_up(mg, mu, l, prefix->rows, st);
            }
            if (prof) prof->profile_stage(core::DenseStage::down, st);
            core::ScopedStreamWeight gd;
            const Mat down = bind_m(w.down, gd);
            product(x, down, x.mlp, E, rows, x.act_h, st);
            if (prefix) sh_->prompt.prefix_down(down, l, prefix->rows, st);
        } else {
            {
                core::ScopedStreamWeight gg, gu;
                const Mat mg = bind_m(w.gate, gg);
                const Mat mu = bind_m(w.up, gu);
                wg::Call c;
                c.fmt = wg::Format::Nvfp4;
                c.K = E;
                c.m[0] = {mg.w, mg.rows, mg.scale, nullptr, g_.n_ff};
                c.m[1] = {mu.w, mu.rows, mu.scale, nullptr, g_.n_ff};
                c.n = 2;
                c.epi = wg::Epilogue::SwiGLU;
                c.act_out = x.act_h;
                wg::gemm(c, x.act, rows, x.ws, st);
            }
            core::ScopedStreamWeight gd;
            product(x, bind_m(w.down, gd), x.mlp, E, rows, x.act_h, st);
        }
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
        if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm
            fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;
        } else {
            fe.next_w = m_.output_norm(), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, st);
        for (int j = 0; j < kTaps; ++j) {
            if (kTapLayers[j] != l) continue;
            if (m_.card_of(l) == 0) drafter_tap(j, x.x, rows);
            else if (sh_->split->tap[(size_t) j]) bk::copy_from_mapped(sh_->split->tap[(size_t) j], x.x, (int64_t) rows * E, st);   // [split]
        }
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st,
                             const int32_t* offsets) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) m_.verify_rows() * history_len_;
        if (d_hist_len_ < n) {
            int32_t* next = nullptr;
            if (cudaMalloc(&next, n * sizeof(*next)) != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            if (d_hist_) cudaFree(d_hist_);
            d_hist_ = next;
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    sp.row_offsets = offsets;
    m_.streamer().profile_stage(core::DenseStage::sample, st);
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    m_.streamer().profile_stage(core::DenseStage::idle, st);
    return pick_h_;
}

}  // namespace basalt::models::museglimmer
