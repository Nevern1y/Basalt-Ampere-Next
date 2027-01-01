// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace mx = basalt::prefill::mxfp8;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout_live(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8, int capacity) {
    const size_t C = (size_t) capacity, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * kChunk);
    const size_t plane = std::max(C * E, ((size_t) stage_cells * kd + 1) / 2);
    stage_bytes_ = plane * sizeof(float);
    x_ = c.take<float>(C * E);
    if (!g.atx_only) {
        tmp_ = c.take<float>(plane);
        mlp_ = c.take<float>(plane);
        stage_k_ = tmp_;
        stage_v_ = mlp_;
    }
    ids_ = bounds_ = nullptr;
    if (g.native && !g.atx_only) {   // initialized once per forward and read again after each tap
        ids_ = c.take<int32_t>(C + 1), bounds_ = c.take<int32_t>(2);
    }
    // Lay out qp_, qg_, att_ contiguously with qp_ first: during attn_qgkv (writes qg_) and attn_output (reads att_)
    // qp_ is dead and holds STQ's single-matrix hi_in[0]; during the MLP all three (qp_ + qg_ + att_) are dead and hold
    // both hi_in[0..1] and hi_down, saving ~130 MiB per card without touching attention/MLP lifetimes.
    const size_t qp_at = (c.at + 255) & ~(size_t) 255;
    qp_ = c.take<float>(C * qd);
    const size_t qp_bytes = c.at - qp_at;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd));
    att_ = c.take<float>(C * qd);
    const size_t attn_pool_bytes = c.at - qp_at;
    a4_ = a4d_ = mxa_ = mxh_ = nullptr, gs_ = gsd_ = nullptr, h16_ = nullptr;
    if (mx8) {
        mxa_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        mxh_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) F));
        h16_ = c.take<uint16_t>(C * F);
    } else if (g.native) {
        if (g.atx_only) {
            // While attention runs, only x, io and the Q/gate/attention planes above are live.
            // Stage K/V over the unused tail of gate/up, rotated input, tmp and MLP output. The
            // same stream finishes the read before the output projection can reuse those bytes.
            Carve stage = c;
            stage_k_ = stage.take<float>(plane);
            stage_v_ = stage.take<float>(plane);
            Carve mlp{c.base, qp_at};
            gate_ = mlp.take<float>(C * F);
            up_ = mlp.take<float>(C * F);
            c.at = std::max(c.at, mlp.at);
            hidden_ = gate_;
            const size_t max_k = std::max({F, E, qd});
            q8_ = c.take<uint8_t>(C * max_k * sizeof(uint16_t));
            tmp_ = c.take<float>(C * E);
            mlp_ = c.take<float>(C * E);
            c.at = std::max(c.at, stage.at);   // persistent tap sums must follow both lifetimes
        } else {
            gate_ = c.take<float>(C * F), up_ = c.take<float>(C * F), hidden_ = gate_;
            const size_t max_k = std::max({F, E, qd});
            q8_ = c.take<uint8_t>(std::max(prefill::mmq::q8_bytes(C, max_k), g.atx ? C * max_k * sizeof(uint16_t) : 0));
        }
    } else {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            stq_.carve_products(c);
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    if (use_draft) {
        // Taps run after the MLP, before the next attention input. Only x/tmp/mlp, the
        // token positions and the running tap sum survive. Split hand-offs use the same fences.
        // Pure ATX target + ATX drafter executes fc and draft k/v via atx::product without cuBLAS or wb_.
        const bool need_blas = !(g.atx_only && g.draft.atx);
        Carve tap{c.base, qp_at};
        wb_ = need_blas ? tap.take<uint16_t>(E * E) : nullptr;
        blas_ws_ = need_blas ? tap.take<uint8_t>(kBlasWorkspace) : nullptr;
        dact_ = tap.take<uint16_t>(C * E);
        cpos_ = tap.take<int32_t>(C * 3);
        c.at = std::max(c.at, tap.at);
        dacc_ = c.take<float>(C * E);
    }
}

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8) {
    layout_live(c, g, drafter, has_stq, stage_cells, mx8, prompt_chunk(g));
    // Both the plan and the cuBLAS scalars have stable addresses even when the live carve moves.
    loan_bytes_ = c.at;
    if (mx8) {
        plan_ = c.take<int32_t>(4);
        plan_rows_ = 0;
    }
    if (drafter && g.draft.layers > 0 && !(g.atx_only && g.draft.atx)) zero_ = c.take<float>(2);
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq, stage_cells, mx8);
    return c.at;
}

uint64_t PromptPath::idle_stage_cells(const Geometry& g) {
    // Both calls only count offsets. With a full context the two expanded planes dominate;
    // subtract the bytes they add, including neither Q/gates nor the persistent tap sum.
    const auto full = bytes(g, false, false, g.context_length);
    const auto plain = bytes(g, false);
    const auto pair = uint64_t{4} * g.n_kv * g.hd;
    return (uint64_t) g.context_length - (full - plain) / pair;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_ && !m_->shared_region()) {
        m_->streamer().drop_cache();
        cudaFree(base_);
    }
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err, bool later) {
    m_ = &m;
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (m.geo().native && !m.geo().atx_only) {
        mmq_ = std::make_unique<prefill::mmq::Context>();
        if (!mmq_->reserve_fixup()) {
            err = "cannot reserve GGUF prompt MMQ workspace";
            return false;
        }
    }
    if (use_draft) {
        const bool need_blas = !(m.geo().atx_only && m.geo().draft.atx);
        if (need_blas) {
            cublasHandle_t h = nullptr;
            if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
                err = "cannot open cuBLAS for the prompt path";
                return false;
            }
            blas_ = h;
            cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
            cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
        }
        if (later) {   // also for two logical parts on one device (--diag-gpu-same)
            if (need_blas) {
                main_bits_ = std::make_unique<MainCardBlas>();
                if (!main_bits_->init(m.device(), err)) return false;
            }
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
    }
    return unpark(err);
}

cudaError_t PromptPath::borrow_idle(cudaStream_t st) {
    // A large request can claim the next pages before we begin its forward. Leave a 32 MiB
    // growth margin on acquisition so routine KV page growth never churns the loan.
    constexpr uint64_t kLoanHeadroom = 32ull << 20;
    return m_->streamer().borrow(m_->projection_room(), m_->card_spare(), kLoanHeadroom, st);
}

bool PromptPath::lend_to_decode(cudaStream_t st, std::string& err) {
    auto* trace = core::window_trace::active;
    const auto t = trace ? core::window_trace::Clock::now() : core::window_trace::Clock::time_point{};
    // Fill already-owned prompt scratch first so borrow_idle sees the smaller remaining set.
    auto e = m_->streamer().cache_region(base_, loan_bytes_, st);
    if (e == cudaSuccess) e = borrow_idle(st);
    if (trace) {
        trace->w.dense.workspace_us += core::window_trace::us(t, core::window_trace::Clock::now());
        trace->w.dense.scratch = loan_bytes_;
    }
    if (e == cudaSuccess) return true;
    err = std::string("caching streamed projections: ") + cudaGetErrorString(e);
    return false;
}

void PromptPath::park() {
    if (!base_ || m_->shared_region()) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    m_->streamer().drop_cache();
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    const bool has_stq = m_->pack().has_stq, mx8 = m_->pack().mx8;
    Carve c;
    const int64_t cells = m_->cut().split() ? 0 : prompt_stage_cells(m_->geo(), m_->kv_type(), m_->context());
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8);
    base_ = m_->shared_region();
    if (!base_ && cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8);
    if (zero_) {
        // beta is zero; native draft products read alpha from the adjacent word.
        constexpr float scalars[] = {0.f, 1.f};
        if (core::device_copy(zero_, scalars, sizeof scalars, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot initialize the prompt path's cuBLAS scalars";
            return false;
        }
    }
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::prepare_chunk(int rows, int64_t pos0, cudaStream_t st) {
    auto& sm = m_->streamer();
    if (!sm.active()) return;   // captured graphs, peer buffers and simultaneous reads have a fixed layout
    const auto& g = m_->geo();
    const auto& pack = m_->pack();
    // Preserve the exact execution grid. Only the storage is right-sized. MX strips in
    // the alternative STQ modes use all remaining space for the dequantized weights.
    const bool fixed = pack.has_stq && stq_prompt_mode() != StqPromptMode::Fp16;
    const int capacity = fixed ? prompt_chunk(g) : std::min(prompt_chunk(g), (rows + 127) / 128 * 128);
    const int64_t cells = prompt_stage_cells(g, m_->kv_type(), pos0 + rows);
    Carve live;
    layout_live(live, g, m_->has_drafter(), pack.has_stq, cells, pack.mx8, capacity);
    if (live.at > loan_bytes_) throw std::runtime_error("prompt buffers exceed the planned workspace");
    const size_t idle = (loan_bytes_ - live.at) & ~size_t(255);
    if (auto* trace = core::window_trace::active) trace->w.dense.scratch = live.at;
    // Shrink the loan before io_ or any activation can overwrite it. No CUDA allocation
    // and no pointer move for cached weights shared with the preceding window.
    auto rc = borrow_idle(st);
    if (rc == cudaSuccess) rc = sm.cache_region(base_, idle, st);
    if (rc != cudaSuccess) throw std::runtime_error(std::string("prompt workspace: ") + cudaGetErrorString(rc));
    Carve bound{static_cast<uint8_t*>(base_) + idle};
    layout_live(bound, g, m_->has_drafter(), pack.has_stq, cells, pack.mx8, capacity);
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    prepare_chunk(n, pos0, st);
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    embed(tokens, rows, pos0, st);
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, rows, pos0, io_ + kChunk, caches, st, paced);
}

void PromptPath::embed(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    prepare_chunk(rows, pos0, st);
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    embed_tokens(*m_, io_, rows, x_, st);
}

void PromptPath::begin_prefix(const int32_t* tokens, Prefix p, cudaStream_t st) {
    embed(tokens, p.rows, p.pos, st);
    const auto& g = m_->geo();
    if (!g.atx_only) stq_rms_norm_f32(x_, m_->layer(0).attn_norm, g.rms_eps, p.rows, g.n_embd, tmp_, st);
}

void PromptPath::prefix_query(const StqDenseMat& q, int l, Prefix p, const SegKv& kv, cudaStream_t st) {
    stq_prompt_gemm(q, tmp_, false, qg_, q.rows, p.rows, stq_, st);
    prefix_attention(l, p, kv, st);
}

void PromptPath::prefix_attention(int l, Prefix p, const SegKv& kv, cudaStream_t st) {
    attend(l, p.rows, p.pos, io_ + kChunk, kv, st);
}

void PromptPath::atx_qgkv(int l, int rows, cudaStream_t st, const atx::Rotated* tail, float* tail_out) {
    const auto& w = m_->layer(l);
    const auto& g = m_->geo();
    if (tail) bk::rms_norm_rows(x_, w.attn_norm, tmp_, rows, g.n_embd, g.rms_eps, st);
    const auto input = atx::rotate_input(tmp_, false, g.n_embd, rows, q8_, st, w.q.activations);
    const int qd = (int) w.q.rows, kd = (int) w.k.rows, stride = 2 * (qd + kd);
    auto& sm = m_->streamer();
    const auto run = [&](const Mat& m, int offset) {
        if (sm.profiling() && m.stream_id == core::kNoStreamId) sm.profile_resident(m.bytes);
        core::ScopedStreamWeight guard(&sm, m.stream_id, m.w, st);
        atx::product_rotated(m.type, guard.get(), input, (int) m.rows, qg_ + offset, stride, m.rotary_rows, st);
        if (tail) atx::product_rotated(m.type, guard.get(), *tail, (int) m.rows, tail_out + offset, (int) m.rows, m.rotary_rows, st);
    };
    run(w.q, 0);
    run(w.attn_gate, qd);
    run(w.k, 2 * qd);
    run(w.v, 2 * qd + kd);
}

void PromptPath::prefix_output(const Mat& o, int l, int n, cudaStream_t st) {
    const auto& g = m_->geo();
    atx::product(o.type, o.w, att_, false, (int) o.K, g.n_embd, n, tmp_, g.n_embd, false, q8_, st, o.activations);
    add_norm(x_, tmp_, m_->layer(l).post_attn, g.post_eps, n, g.n_embd, st);
}

void PromptPath::prefix_gate_up(const Mat& gate, const Mat& up, int l, int n, cudaStream_t st) {
    const auto& g = m_->geo();
    bk::rms_norm_rows(x_, m_->layer(l).ffn_norm, tmp_, n, g.n_embd, g.rms_eps, st);
    const auto type = m_->flags().prefill_int8 ? atx::Activations::Int8 : gate.activations;
    const auto input = atx::rotate_input(tmp_, false, g.n_embd, n, q8_, st, type);
    atx::product_rotated(gate.type, gate.w, input, g.n_ff, gate_, g.n_ff, false, st);
    atx::product_rotated(up.type, up.w, input, g.n_ff, up_, g.n_ff, false, st);
    bk::swiglu_scaled(gate_, up_, nullptr, nullptr, hidden_, n, g.n_ff, g.n_ff, st);
}

void PromptPath::prefix_down(const Mat& down, int l, int n, cudaStream_t st) {
    const auto& g = m_->geo();
    atx::product(down.type, down.w, hidden_, false, g.n_ff, g.n_embd, n, mlp_, g.n_embd, false, q8_, st, down.activations);
    finish_layer(l, n, st);
}

void PromptPath::prefix_output(const StqDenseMat& o, int l, int n, cudaStream_t st) {
    const auto& w = m_->layer(l);
    stq_prompt_gemm(o, att_, false, tmp_, o.rows, n, stq_, st);
    add_norm(x_, tmp_, w.post_attn, m_->geo().post_eps, n, m_->geo().n_embd, st);
}

void PromptPath::streamed_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, int l, int n,
                              cudaStream_t st, core::ScopedStreamWeight& gg, core::ScopedStreamWeight& gu) {
    const auto& g = m_->geo();
    const auto* norm = m_->layer(l).ffn_norm;
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_norm_mlp(gate, up, down, x_, norm, g.rms_eps, mlp_, g.n_embd, n, stq_, st);
        return;
    }
    stq_prompt_prepare_down(gate, up, down, x_, norm, g.rms_eps, n, stq_, st);
    gg.reset();
    gu.reset();
    m_->streamer().profile_stage(core::DenseStage::down, st);
    stq_prompt_down(down, mlp_, g.n_embd, n, stq_, st);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    if (atx::supported(w.type)) {
        atx::product(w.type, w.w, act, true, (int) w.K, (int) w.rows, rows, y, (int) ld, w.rotary_rows, q8_, st, w.activations);
        return;
    }
    const uint16_t* wb = wb_;
    if (w.type == 30) wb = reinterpret_cast<const uint16_t*>(w.w);
    else if (w.native()) bk::dequant_bf16(w.type, w.w, 0, w.rows, w.K, wb_, st);
    else bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.native() ? zero_ + 1 : w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const bool mx8 = m.pack().mx8;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    core::DenseWeightStreamer* sm = m.streamer().active() ? &m.streamer() : nullptr;
    core::DenseWeightStreamer* prof = m.streamer().profiling() ? &m.streamer() : nullptr;
    if (sm) sm->begin_pass(m.layer_first_stream_id(l0));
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
    bk::PdlScope pdl(m.pack().has_stq, true);
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (g.native) bk::rms_norm_rows(x_, m.layer(l).attn_norm, tmp_, rows, E, g.rms_eps, st);
        else if (mx8 || m.layer(l).stq_qgkv.present()) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    if (l0 == 0) attn_input(0);
    // an 8-bit pack: the rows of this call as the one dense matrix of the block-scaled product, its plan written when
    // the rows change
    if (mx8 && rows != plan_rows_) {
        const int32_t bounds[2] = {0, rows};
        cudaMemcpyAsync(plan_, bounds, sizeof bounds, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
        mx::plan_blocks(plan_, 1, plan_ + 2, st);
        plan_rows_ = rows;
    }
    const auto one = [&](const Mat& w, const void* act) {   // w times the MXFP8 planes of `rows` rows in `act`
        mx::Product p;
        p.base = w.w, p.w_rows = w.rows, p.w_cols = w.K, p.n = 1;
        p.act = act, p.act_rows = rows, p.bounds = plan_, p.blk_off = plan_ + 2, p.blocks = mx::max_blocks(rows, 1);
        return p;
    };
    const int grid = (rows + 7) & ~7;
    int32_t* ids = ids_;
    if (g.native && !g.atx_only) {
        prefill::mmq::iota(ids_, grid + 1, st);
        cudaMemsetAsync(bounds_, 0, sizeof(int32_t), st);
        cudaMemcpyAsync(bounds_ + 1, ids_ + grid, sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    }
    const auto mul_rot = [&](atx::Rotated x, const Mat& mat, float* y, int64_t ld) {
        core::ScopedStreamWeight gm;
        const Mat am = bind_m(mat, gm);
        atx::product_rotated(am.type, am.w, x, (int) am.rows, y, (int) ld, am.rotary_rows, st);
    };
    const auto mul = [&](const Mat& mat, float* x, float* y, int64_t ld) {
        core::ScopedStreamWeight gm;
        const Mat am = bind_m(mat, gm);
        if (atx::supported(am.type))
            return atx::product(am.type, am.w, x, false, (int) am.K, (int) am.rows, rows, y, (int) ld, am.rotary_rows, q8_, st, am.activations);
        // BF16 and scaled NVFP4 need packed rows. Q/G/K/V share a wider row before the MLP uses gate_.
        const bool packed = am.type == 30 || am.gguf_scale != 1.0f;
        float* dst = packed && ld != am.rows ? gate_ : y;
        if (am.type == 30) {
            bk::bf16_rows_dot(x, reinterpret_cast<const uint16_t*>(am.w), dst, rows, am.rows, am.K, st);
        } else {
            namespace mmq = prefill::mmq;
            if (grid > rows) cudaMemsetAsync(x + rows * am.K, 0, (grid - rows) * am.K * sizeof(float), st);
            mmq::quantize(x, ids == ids_ ? nullptr : ids, q8_, am.type, am.K, am.K, grid, st);
            mmq::Product p;
            p.w = am.w, p.type = am.type, p.w_rows = am.rows, p.w_cols = am.K;
            p.expert_bytes = mmq::matrix_bytes(am.type, am.rows, am.K);
            p.n = 1, p.xq = q8_, p.bounds = bounds_, p.ids = ids, p.total_rows = p.max_rows = grid;
            p.dst = dst, p.ld_dst = packed ? am.rows : ld;
            mmq_->run(p, st);
            if (am.gguf_scale != 1.0f) bk::scale_inplace(dst, rows * am.rows, am.gguf_scale, st);
        }
        if (dst != y) {
            const size_t width = am.rows * sizeof(float);
            if (cudaMemcpy2DAsync(y, ld * sizeof(float), dst, width, width, rows, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                throw std::runtime_error("museglimmer prompt: failed to interleave attention rows");
        }
    };
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        if (prof) prof->profile_stage(core::DenseStage::projection, st);
        if (g.native) {
            if (atx::supported(w.q.type) && atx::supported(w.attn_gate.type) &&
                atx::supported(w.k.type) && atx::supported(w.v.type)) {
                atx_qgkv(l, rows, st);
            } else {
                mul(w.q, tmp_, qg_, QG);
                mul(w.attn_gate, tmp_, qg_ + qd, QG);
                mul(w.k, tmp_, qg_ + 2 * qd, QG);
                mul(w.v, tmp_, qg_ + 2 * qd + kd, QG);
            }
        } else if (mx8) {
            core::ScopedStreamWeight gqg;
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product p = one(bind_m(w.qgkv, gqg), mxa_);
            p.dst = qg_, p.ld_dst = QG;
            mx::run(p, st);
        } else if (w.stq_qgkv.present()) {
            core::ScopedStreamWeight gqg;
            stq_prompt_gemm(dense_of(bind_s(w.stq_qgkv, gqg)), tmp_, false, qg_, QG, rows, stq_, st);
        } else {
            core::ScopedStreamWeight gqg;
            const Mat am = bind_m(w.qgkv, gqg);
            fp4d::product(am.w, am.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        }
        attend(l, rows, pos0, pos, caches[(size_t) l], st);
        if (prof) prof->profile_stage(core::DenseStage::projection, st);
        if (mx8) {
            core::ScopedStreamWeight go;
            mx::quantize_tokens(att_, rows, qd, qd, mxa_, st);
            mx::Product output = one(bind_m(w.o, go), mxa_);
            output.dst = tmp_, output.ld_dst = E;
            mx::run(output, st);
        } else if (g.native) {
            mul(w.o, att_, tmp_, E);
        } else if (w.stq_o.present()) {
            core::ScopedStreamWeight go;
            stq_prompt_gemm(dense_of(bind_s(w.stq_o, go)), att_, false, tmp_, E, rows, stq_, st);
        } else {
            core::ScopedStreamWeight go;
            const Mat am = bind_m(w.o, go);
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(am.w, am.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        }
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        if (prof) prof->profile_stage(core::DenseStage::gate_up, st);
        if (g.native) {
            bk::rms_norm_rows(x_, w.ffn_norm, tmp_, rows, E, g.rms_eps, st);
            if (atx::supported(w.gate.type) && atx::supported(w.up.type)) {
                const auto type = m.flags().prefill_int8 ? atx::Activations::Int8 : w.gate.activations;
                const auto x = atx::rotate_input(tmp_, false, E, rows, q8_, st, type);
                mul_rot(x, w.gate, gate_, F);
                mul_rot(x, w.up, up_, F);
            } else {
                mul(w.gate, tmp_, gate_, F);
                mul(w.up, tmp_, up_, F);
            }
            bk::swiglu_scaled(gate_, up_, nullptr, nullptr, hidden_, rows, F, F, st);
            if (prof) prof->profile_stage(core::DenseStage::down, st);
            mul(w.down, hidden_, mlp_, E);
        } else if (mx8) {   // the SwiGLU of gate and up fused into their product, its fp16 rows rounded again for down
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            {
                core::ScopedStreamWeight ggu;
                mx::Product gu = one(bind_m(w.gate_up, ggu), mxa_);
                gu.dst_f16 = h16_, gu.ld_dst = F, gu.swiglu = true;
                mx::run(gu, st);
            }
            mx::quantize_f16(h16_, rows, F, F, mxh_, st);
            core::ScopedStreamWeight gd;
            mx::Product dn = one(bind_m(w.down, gd), mxh_);
            dn.dst = mlp_, dn.ld_dst = E;
            mx::run(dn, st);
        } else if (w.stq_gate.present() && w.stq_up.present() && w.stq_down.present()) {
            core::ScopedStreamWeight gg, gu, gd;
            const StqMat sg = bind_s(w.stq_gate, gg);
            const StqMat su = bind_s(w.stq_up, gu);
            const StqMat sd = bind_s(w.stq_down, gd);
            if (sm) streamed_mlp(dense_of(sg), dense_of(su), dense_of(sd), l, rows, st, gg, gu);
            else stq_prompt_norm_mlp(dense_of(sg), dense_of(su), dense_of(sd), x_, w.ffn_norm,
                                     g.rms_eps, mlp_, E, rows, stq_, st);
        } else if (!w.stq_gate.present() && !w.stq_up.present() && !w.stq_down.present()) {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            {
                core::ScopedStreamWeight gg, gu;
                const Mat mg = bind_m(w.gate, gg);
                const Mat mu = bind_m(w.up, gu);
                fp4d::swiglu_quantize_static(mg.w, mu.w, mg.scale, mu.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            }
            core::ScopedStreamWeight gd;
            const Mat md = bind_m(w.down, gd);
            fp4d::product(md.w, md.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        finish_layer(l, rows, st);
        if (l + 1 < g.n_layers && !mx8 && !m.layer(l + 1).stq_qgkv.present()) attn_input(l + 1);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
    if (prof) prof->profile_stage(core::DenseStage::idle, st);
}

void PromptPath::attend(int l, int rows, int64_t pos0, const int32_t* pos, const SegKv& kv, cudaStream_t st) {
    const auto& m = *m_;
    const auto& g = m.geo();
    const auto& w = m.layer(l);
    const auto& s = w.sh;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd;
    m.streamer().profile_stage(core::DenseStage::attention, st);
    Prep p;
    p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
    p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
    p.q_norm = w.q_norm, p.k_norm = w.k_norm;
    p.q_out = qp_;
    p.kv.c[0] = kv;
    attn_prep(p, rows, st);
    AttnPrompt a;
    a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = kv;
    a.out = att_;
    if (a.kv_type != KvType::F16 && !m.cut().split() && rows >= 128 && pos0 + rows >= 4096) {
        a.stage_k = stage_k_;
        a.stage_v = stage_v_;
        a.stage_bytes = stage_bytes_;
    }
    attn_prompt(a, rows, st);
}

void PromptPath::finish_layer(int l, int rows, cudaStream_t st) {
    const auto& g = m_->geo();
    FfnEnd fe;
    fe.x = x_, fe.mlp = mlp_, fe.n_post = m_->layer(l).post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
    if (l + 1 < g.n_layers && (m_->pack().mx8 || m_->layer(l + 1).stq_qgkv.present()))
        fe.next_w = m_->layer(l + 1).attn_norm, fe.xn = tmp_;
    ffn_end(fe, rows, g.n_embd, st);
    for (int j = 0; j < kTaps; ++j)
        if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
}

}  // namespace basalt::models::museglimmer
