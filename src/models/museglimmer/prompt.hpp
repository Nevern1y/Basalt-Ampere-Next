// src/models/museglimmer/prompt.hpp - the prompt path of Muse Glimmer: a read of more rows than a decode window runs in
// chunks of up to kChunk rows, each one forward over chunk-wide row buffers. Every product is W4A4 on the FP4 block-scaled
// tensor cores (prefill/fp4_dense.hpp) against the release's NVFP4 weights: the attention's activations rounded to NVFP4
// with per-token scales, the MLP's with the release's static input scales as the release's recipe runs it (decode stays
// A16); the attention runs flash style over the caches (attn_prompt); the rest are the decode forward's kernels over all
// the rows. A chunk leaves the caches as decode windows of the same tokens would: a window layer's ring holds the
// window and a chunk, so the chunk's keys go straight to their cells. An 8-bit pack's products (Pack::mx8) are W8A8 on
// the FP8 block-scaled tensor cores (prefill/moe_mxfp8.hpp, a chunk's rows as one dense matrix's): every input rounded to
// MXFP8 per 32 values, the SwiGLU fused into the gate and up product.
#pragma once

#include "basalt/core/dense_weight_streamer.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
struct Geometry;
struct DraftState;
struct Mat;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    // A mixed pass keeps the canonical prompt buffers and the decode row disjoint.
    struct Prefix { int rows; int64_t pos; };
    void begin_prefix(const int32_t* tokens, Prefix p, cudaStream_t st);
    void finish_layer(int l, int rows, cudaStream_t st);
    void prefix_query(const StqDenseMat& q, int layer, Prefix p, const SegKv& kv, cudaStream_t st);
    void prefix_output(const StqDenseMat& o, int layer, int n, cudaStream_t st);
    void streamed_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, int layer, int n,
                      cudaStream_t st, core::ScopedStreamWeight& gg, core::ScopedStreamWeight& gu);
    bool init(const MuseGlimmerModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g` (with `drafter` when the drafter runs, plus STQ prompt scratch
    /// when `has_stq`; with `mx8` an 8-bit pack's MXFP8 planes in place of the FP4 ones).
    static uint64_t bytes(const Geometry& g, bool drafter, bool has_stq = false, int64_t stage_cells = 0, bool mx8 = false);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight. `l1` (>= 0): only layers 0 .. l1 - 1 (a split's main card).
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false,
               int l1 = -1);
    /// [vision] A picture's rows in place of embedded tokens: `rows` fp32 [n][n_embd] (host memory, staged before the call
    /// returns; the projector's rows enter the residual stream as they are) at positions pos0.., at most kChunk and not past
    /// the next multiple of kChunk, through every layer as chunk() runs them (`l1` >= 0: layers 0 .. l1 - 1).
    void picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1 = -1);
    /// The positions pos0 .. pos0 + rows - 1 on the card for forward() (staged before the call returns), queued on `st`.
    const int32_t* positions(int rows, int64_t pos0, cudaStream_t st);
    /// During decode there is no simultaneous prompt producer on a streamed placement.
    bool lend_to_decode(cudaStream_t st, std::string& err);
    /// [vision] The buffers go back to the driver while a request's pictures are encoded (park) and come back after
    /// (unpark: false when the card no longer has their room). Nothing may run a chunk between the two.
    void park();
    bool unpark(std::string& err);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// The drafter's view of a chunk: tap j is the residual after layer kTapLayers[j] (Session::drafter_tap), through its
    /// block of fc into the chunk's tap sum (drafter.cpp). A no-op without a drafter.
    /// On a split's later card the tap's packed rows go to the main card's path (taps_to) and its block runs there, in j order.
    void drafter_tap(int j, const float* x, int rows, cudaStream_t st);
    /// [split] A later card's taps: into the main card's activation buffer on `main_st`.
    void taps_to(PromptPath* main, cudaStream_t main_st) { main_ = main, main_st_ = main_st; }
    /// [split] Stage a later card's tap through page-locked host memory instead of a peer copy (no peer access).
    void stage_tap_host(float* p) { tap_host_ = p; }
    /// [split] Pipelined taps: host slots per chunk parity and tap j (the last card fills, the main card drains).
    void stage_tap_pipe(float* base, int64_t slot_elems, int64_t tap_elems) {
        ptap_host_ = base, ptap_slot_elems_ = slot_elems, ptap_tap_elems_ = tap_elems;
    }
    void set_tap_pipe(bool on) { tap_pipe_ = on; }
    void set_tap_slot(int s) { tap_slot_ = s; }
    float* ptap_slot(int s, int j) const {
        return ptap_host_ + (size_t) s * (size_t) ptap_slot_elems_ + (size_t) j * (size_t) ptap_tap_elems_;
    }
    cudaEvent_t ptap_sent_ev(int s, int j) const { return ptap_sent_[s][j]; }
    cudaEvent_t ptap_used_ev(int s, int j) const { return ptap_used_[s][j]; }
    void* tap_act() const { return dact_; }
    void tap_project(int j, int rows, cudaStream_t st, int slot) { project_tap(j, rows, st, slot); }
    /// The last chunk's rows (its tap sum) into a session's drafter rings at pos0 .. (drafter.cpp).
    void draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st, int slot = -1);
    /// Layers l0 .. l1 - 1 of a chunk of `rows` rows at positions `pos` (device, pos0..). l0 == 0: from the embedded rows
    /// in x_rows(); l0 > 0: the caller has written x_rows() (the residual) and a4_rows(), gs_rows() (layer l0's attention
    /// input). After it, x_rows() holds the residual and, l1 < n_layers, a4_rows(), gs_rows() layer l1's attention input
    /// (an STQ layer's and an 8-bit pack's: xn_rows(), the normed fp32 rows, in place of both).
    void forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                 bool paced);
    float* x_rows() const { return x_; }       ///< the residual rows [kChunk][E] (fp32)
    float* xn_rows() const { return tmp_; }    ///< the next STQ or 8-bit layer's normed input rows [kChunk][E] (fp32)
    void* a4_rows() const { return a4_; }      ///< a product's input rows as NVFP4 (fp4_dense::act_bytes(rows, cols))
    float* gs_rows() const { return gs_; }     ///< and their token scales [kChunk]

private:
    cudaError_t borrow_idle(cudaStream_t st);
    void prepare_chunk(int rows, int64_t pos0, cudaStream_t st);
    void embed(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    void attend(int l, int rows, int64_t pos0, const int32_t* pos, const SegKv& kv, cudaStream_t st);
    /// Project the packed rows in dact_ and add them to the tap sum, in layer order.
    void project_tap(int j, int rows, cudaStream_t st, int slot = -1);
    float* dacc_at(int slot) const { return dacc_ + (size_t) (slot < 0 ? tap_slot_ : slot) * (size_t) dacc_stride_; }
    size_t stage_bytes_ = 0;
    size_t loan_bytes_ = 0;   // ephemeral buffers only: the cached MX plan and cuBLAS scalars stay intact
    struct Carve;
    void layout_live(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8, int capacity);
    void layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8);
    /// [drafter] y [rows][ld] = act (bf16 [rows][w.K]) times w (NVFP4, its values written out as bf16), on the BF16 tensor
    /// cores.
    void product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st);

    std::unique_ptr<prefill::mmq::Context> mmq_;
    float *gate_ = nullptr, *up_ = nullptr, *hidden_ = nullptr;
    void* q8_ = nullptr;
    int32_t *ids_ = nullptr, *bounds_ = nullptr;
    const MuseGlimmerModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr;     // [C][E]
    float *qg_ = nullptr, *qp_ = nullptr, *att_ = nullptr;      // [C][qgkv rows], [C][n_head hd] x 2
    void* a4_ = nullptr;                                        // a product's FP4 input [C][max(n_embd, qd)]
    float* gs_ = nullptr;                                       // and its token scales [C]
    void* a4d_ = nullptr;                                       // the SwiGLU as the down product's FP4 input [C][n_ff]
    float* gsd_ = nullptr;                                      // and its token scales [C]
    void* mxa_ = nullptr;                                       // an 8-bit pack's, for the four above: a product's MXFP8 input [C][max(n_embd, qd)]
    uint16_t* h16_ = nullptr;                                   // the SwiGLU's fp16 rows [C][n_ff]
    void* mxh_ = nullptr;                                       // and those rows as the down product's MXFP8 input
    int32_t* plan_ = nullptr;                                   // the rows as one matrix: bounds {0, rows}, then its block offsets [2]
    int plan_rows_ = 0;                                         // the rows plan_ holds (0: not written since the carve)
    StqPromptScratch stq_;                                      // dense STQ prompt scratch (carved from base_ when has_stq)
    uint16_t* wb_ = nullptr;                                    // product's (the drafter's matrices)
    static constexpr size_t kBlasWorkspace = 32u << 20;
    void* blas_ = nullptr;                                      // cublasHandle_t
    std::unique_ptr<MainCardBlas> main_bits_;                   // [split] on a later card: the main card's algorithms
    PromptPath* main_ = nullptr;                                // [split] on a later card: the main card's path, its taps' home
    cudaStream_t main_st_ = nullptr;
    float* tap_host_ = nullptr;                                 // [split] host staging for the tap's bf16 rows
    cudaEvent_t tap_sent_ = nullptr, tap_used_ = nullptr;       // a tap's rows on the main card, and taken there
    float* ptap_host_ = nullptr;                                // [split] pipelined taps: host slots [2][kTaps]
    int64_t ptap_slot_elems_ = 0, ptap_tap_elems_ = 0;
    cudaEvent_t ptap_sent_[2][5] = {};                          // this card: the slot holds the tap's rows
    cudaEvent_t ptap_used_[2][5] = {};                          // the main card: the tap is projected, the slot free
    bool ptap_used_flag_[2][5] = {};
    bool tap_pipe_ = false;
    int tap_slot_ = 0;
    void* blas_ws_ = nullptr;
    float* zero_ = nullptr;                                     // [beta=0, native alpha=1] outside the loan
    float* dacc_ = nullptr;                                     // with a drafter: the chunk's tap sum [2][C][E] (parity)
    int64_t dacc_stride_ = 0;                                   // one chunk's [C][E] floats
    void* dact_ = nullptr;                                      // and its bf16 rows [C][E] (a tap's, then the context's)
    int32_t* cpos_ = nullptr;                                   // and the rows' positions [C][3]
    int32_t* cpos_h_ = nullptr;                                 // (pinned staging)
    cudaEvent_t pace_[2] = {};         // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
};

}  // namespace basalt::models::museglimmer
