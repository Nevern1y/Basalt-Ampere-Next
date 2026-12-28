// src/models/museglimmer/session_prompt.cpp - a Muse Glimmer session's prompt: the chunks of the canonical grid.
#include "basalt/core/gpu_mem_info.hpp"
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// piece that reaches past its chunk's first decode window of rows runs the prompt path, one within them decode windows,
// so a prompt's rows take the same arithmetic in one call, one call a piece, or calls cut past a chunk's first window
// (the server's turn checkpoint). A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    bool unused = false;
    return prefill(r, nullptr, unused);
}

model::Result Session::prefill_tail(const model::PrefillRequest& r, int32_t token, bool& prepared) {
    prepared = false;
    // The last row retains ordinary one-row decode arithmetic. Only a fully PAIR1 target
    // supports co-scheduling all five projections; a mixed-format pack stays on its old path.
    const bool eligible = alone() && m_.streamer().active() && !m_.cut().split() && !r.beside && !r.others &&
                          !r.more && !r.yield && r.n_tokens > 0 && r.pos + r.n_tokens < m_.context() &&
                          m_.mixed_prompt();
    return prefill(r, eligible ? &token : nullptr, prepared);
}

model::Result Session::prefill(const model::PrefillRequest& r, const int32_t* tail, bool& prepared) {
    tail_pos_ = -1;
    tail_row_ = 0;
    std::optional<core::OnDevice> on;
    if (r.beside) {
        if (!m_.beside()) return {model::Status::Refused, "museglimmer: this placement reads prompts between decode rounds"};
        on.emplace(m_.device());
    }
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens + (tail ? 1 : 0)); !b.ok()) return b;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) cudaStreamSynchronize(stream_);   // after the session's own work
    int windows = 0;
    int pipe_slot = 0;   // the chunk pipeline's staging slot
    int pend_n = 0, pend_slot = 0;   // a pipelined chunk whose drafter taps and commit are still to be drained
    int64_t pend_pos = 0;
    bool pend_valid = false;
    // The chunk pipeline needs two cards without peer access (the staging slots double-buffer through host memory) and
    // every chunk of this prompt on the prompt path: a decode-window chunk or the tail's 1-row body would run beside
    // the last card's chunk.
    bool pipe_all = m_.cut().split() && m_.cut().cards() == 2 && !sh_->split->peer && !r.beside && !m_.streamer().active();
    if (pipe_all)
        for (int t0 = 0; t0 < r.n_tokens;) {
            const int64_t at = r.pos + t0;
            const int n = (int) std::min<int64_t>(r.n_tokens - t0, prompt_chunk(g_) - at % prompt_chunk(g_));
            if ((at + n - 1) % prompt_chunk(g_) < kRows || (tail && t0 + n == r.n_tokens)) { pipe_all = false; break; }
            t0 += n;
        }
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, prompt_chunk(g_) - at % prompt_chunk(g_));
        if ((at + n - 1) % prompt_chunk(g_) >= kRows) {   // the prompt path
            bool deferred = false;   // a pipelined chunk: the last card is still running, no sync here
            try {
                if (tail && t0 + n == r.n_tokens) {
                    const PromptPath::Prefix prefix{n, at};
                    sh_->prompt.begin_prefix(r.tokens + t0, prefix, ps);
                    const int64_t keys = stage(tail, 1, at + n, nullptr);
                    body(1, 0, keys, logits_, false, &prefix);
                    tail_pos_ = at + n;
                    tail_token_ = *tail;
                    prepared = true;
                } else if (m_.cut().split()) {
                    // the chunk pipeline (decided above for the whole prompt): card 0 reads chunk k+1 while the last card
                    // finishes chunk k
                    const bool last_chunk = t0 + n == r.n_tokens;
                    split_prompt(r.tokens + t0, nullptr, n, at, pipe_all ? pipe_slot : -1, last_chunk);
                    if (pipe_all) {
                        if (m_.has_drafter()) {
                            // the previous chunk's taps and commit, after this chunk is queued on the main stream
                            if (pend_valid) split_drain_taps(pend_slot, pend_n, pend_pos);
                            pend_valid = true, pend_slot = pipe_slot, pend_n = n, pend_pos = at;
                        }
                        pipe_slot ^= 1;
                        deferred = !last_chunk;
                    }
                } else sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("museglimmer: the prompt: ") + e.what()};
            }
            m_.streamer().profile_stage(core::DenseStage::commit, ps);
            if (ds_ && !(pipe_all && m_.has_drafter()))   // pipelined: drained after the next chunk is queued
                sh_->prompt.draft_commit(*ds_, n, at, ps);
            m_.streamer().profile_stage(core::DenseStage::idle, ps);
            if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
            if (!deferred && cudaStreamSynchronize(ps) != cudaSuccess)
                return {model::Status::Error, "museglimmer: the prompt failed"};
            m_.streamer().profile_collect();
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            head_rows_ = 0;     // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            x_ = sh_->side.get();
            const int64_t keys = stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, keys, logits_);
            draft_commit(x_->draft.dacc, n, at, stream_);
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else {
            // A short prefix already uses decode arithmetic. Keep the same per-row kernels,
            // but leave its final tap sum and normed state out of the prefix commit.
            if (tail && t0 + n == r.n_tokens && n < m_.verify_rows()) {
                int32_t tokens[kRows + 1];
                std::copy_n(r.tokens + t0, n, tokens);
                tokens[n] = *tail;
                if (!forward(tokens, n + 1, at, 0, err)) return {model::Status::Error, "museglimmer: " + err};
                tail_pos_ = at + n;
                tail_token_ = *tail;
                tail_row_ = n;
                prepared = true;
            } else if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "museglimmer: " + err};
            draft_commit(x_->draft.dacc, n, at, stream_);
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    if (pend_valid) split_drain_taps(pend_slot, pend_n, pend_pos);   // the last pipelined chunk's commit
    (void) split_sync();   // a pipelined prompt: the last card may still be on its chunk (cancel, or the final one)
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
    m_.streamer().profile_collect();
    stale_ = false;
    return {};
}

// ---- [vision] pictures (vision/encoder.hpp): each <|patch|> run's rows are the projector's, read in place of the tokens'
// embeddings after their norm, at plain sequential positions and under the causal mask, as a prompt's chunks are.
namespace {
// A failed or cancelled image must also return the projections before any decode graph can run.
struct ReturnWorkspace {
    vision::ImageEncoder* encoder;
    ~ReturnWorkspace() { if (encoder) encoder->release(); }
};
}  // namespace

model::Result Session::lend_encoder() {
    vision::ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "museglimmer: started without --vision"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.streamer().sync())
        return {model::Status::Error, "museglimmer: the session stream failed"};
    if (m_.streamer().reclaim() != cudaSuccess) return {model::Status::Error, "museglimmer: cannot return projection memory to vision"};
    if (m_.shared_region()) {
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "museglimmer: prompt buffers still in use"};
        enc.set_lender({[](uint64_t, std::string&) { return true; }, [model = &m_] {
            if (!model->restore_projections()) {
                basalt::log::error("basalt museglimmer", "cannot restore GGUF projections after vision, stopping before decode");
                std::abort();
            }
        }});
        return {};
    }
    // ENC runs between calls, each of which syncs its stream: nothing reads the prompt path's buffers until they come back
    Shared* sh = sh_.get();
    const uint64_t spare = m_.card_spare();
    enc.set_lender({[sh, spare](uint64_t want, std::string& e) {
                        sh->prompt.park();
                        size_t free_b = 0, total_b = 0;
                        core::gpu_spendable_mem_info(&free_b, &total_b);
                        if (free_b >= want + spare) return true;
                        std::string ue;
                        if (!sh->prompt.unpark(ue)) basalt::log::error("basalt museglimmer", "the prompt path's buffers: %s", ue.c_str());
                        e = "no device memory for the image encoder (" + std::to_string((unsigned long long) (want >> 20)) +
                            " MiB beside the card's " + std::to_string((unsigned long long) (spare >> 20)) + " MiB spare; " +
                            std::to_string((unsigned long long) (free_b >> 20)) + " MiB free with the prompt path's buffers lent)";
                        return false;
                    },
                    [sh] {
                        std::string e;
                        if (!sh->prompt.unpark(e)) {   // no prompt may run without them: the card is out of memory it just had
                            basalt::log::error("basalt museglimmer",
                                               "the prompt path's buffers lent to the image encoder cannot come back: %s", e.c_str());
                            std::abort();
                        }
                    }});
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    ReturnWorkspace guard{m_.shared_region() ? &m_.encoder() : nullptr};
    std::string err;
    grid = {};
    if (!m_.encoder().encode(data, bytes, rows, n_rows, grid.nx, grid.ny, err)) return {model::Status::Error, "museglimmer: " + err};
    return {};
}

void Session::images_done() { m_.encoder().release(); }

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    tail_pos_ = -1;
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "museglimmer: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    m_.encoder().release();   // the prompt path's buffers back, should a request read rows without images_done
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    std::string err;
    const int E = g_.n_embd;
    for (int t0 = 0; t0 < n_rows;) {   // pieces of the canonical grid, as prefill_chunk reads a prompt
        const int64_t at = pos + t0;
        const int n = (int) std::min<int64_t>(n_rows - t0, prompt_chunk(g_) - at % prompt_chunk(g_));
        try {
            if (m_.cut().split()) split_prompt(nullptr, rows + (size_t) t0 * E, n, at);
            else sh_->prompt.picture(rows + (size_t) t0 * E, n, at, caches_, stream_);
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("museglimmer: the picture: ") + e.what()};
        }
        if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.image_token);
        t0 += n;
    }
    head_rows_ = 0;   // no logits for these rows
    draft_reset(pos + n_rows);   // pictures supply no DFlash context
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::museglimmer
