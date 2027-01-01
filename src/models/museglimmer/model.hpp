// src/models/museglimmer/model.hpp - a loaded Muse Glimmer pack: resident or DMA-staged weights in their stored format
// (NVFP4 planes: the attention's stacked [q; gate; k; v] and output projections, the MLP, the token embedding and the
// head), the norms as fp32 factors made from their BF16 weights at load. An 8-bit pack holds the same matrices as MXFP8
// blocks (Pack::mx8), the MLP's gate and up stacked.
#pragma once

#include "basalt/core/dense_weight_streamer.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/models/museglimmer/atx.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace basalt::models::museglimmer {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;
inline int prompt_chunk(const Geometry& g) { return g.native ? 256 : kChunk; }
inline core::HybridKvConfig journal_config(const Geometry& g, KvType kv, int64_t context, int resident = 0) {
    return {g.hd, g.n_kv, (int) std::count(g.swa.begin(), g.swa.end(), false), prompt_chunk(g),
            kv == KvType::Hybrid3Qjl ? 3 : kv == KvType::Hybrid7V6 ? 7 : 4, context, g.n_head, resident};
}

// Only formats requiring a full conversion pass reserve expanded prompt planes. The INT8
// tile path can still use dead activation buffers opportunistically for a short tail.
inline int64_t prompt_stage_cells(const Geometry& g, KvType kv, int64_t context) {
    return kv == KvType::F16 || rotated_kv(kv) || sparse_kv(kv) || (g.atx_only && scaled_i8(kv)) ? 0 : context;
}

/// Tree width is independent of the neural block's depth. Attention still works in kRows groups.
constexpr int kTreeNodes = (int) std::extent_v<decltype(kernels::DraftTree::tokens)>;
static_assert(kTreeNodes <= kBatchRows);
constexpr int kLookupRows = kBatchRows;
inline int verify_rows(const Pack& pack, int slots, int spec, bool split, bool offloaded = false) {
    if (spec > kRows && !split && !pack.mx8 && !pack.geo.native) return std::min(spec, kTreeNodes);
    const bool nvfp4 = !pack.has_stq && !pack.mx8 && !pack.geo.native;
    return slots <= 1 && spec == kRows && pack.geo.draft.block == kRows && nvfp4 && !split && !offloaded
               ? kLookupRows : kRows;
}
/// The layers whose residual outputs the DFlash 2 drafter reads (its target_layer_ids), tap j after layer kTapLayers[j].
constexpr int kTaps = 5;
constexpr int kTapLayers[kTaps] = {1, 13, 25, 37, 49};

/// An NVFP4 matrix [rows][K] in planes (kernels/nvfp4_planes.hpp) and its device FP32 tensor scale; in an 8-bit pack an
/// MXFP8 matrix (type 46 blocks, a row's K / 128 blocks of 132 bytes) with no tensor scale; or in native GGUF blocks.
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    uint32_t stream_id = core::kNoStreamId;
    int64_t rows = 0, K = 0;
    uint64_t bytes = 0;
    int type = 45;
    float gguf_scale = 1.0f;  // GGUF NVFP4 per-matrix multiplier, in addition to block scales
    atx::Activations activations = atx::Activations::Fp16;
    bool rotary_rows = false;  // ATX Q and K retain the source's interleaved row order
    bool native() const { return type != 45; }
    bool present() const noexcept { return w != nullptr || stream_id != core::kNoStreamId; }
};

// A fixed address for each cached projection, including across replays of captured graphs.
struct VisionCopy {
    Mat* mat;
    const void* host;
    uint64_t bytes, offset = 0;
};
uint64_t place_vision_copies(std::vector<VisionCopy>& copies, uint64_t prompt, uint64_t region);

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm = true);
void native_product(const Mat& m, const void* act, float* y, int rows, const kernels::wgemm::Workspace& ws, cudaStream_t st);
void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const kernels::wgemm::Workspace& ws, cudaStream_t st);

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables (a global layer's rotate nothing)
    /// the norms' factors: 1 + w of the release's centered BF16 weights, in fp32 (on a split attn_norm sits on the card
    /// of the layer before, whose ffn_end applies it)
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    const float *q_norm = nullptr, *k_norm = nullptr;  // learned head gains in rotate-half order
    Mat q, attn_gate, k, v;               ///< separate projections in a native pack
    // These four products share one H256 rotation in both prefill and decode. Global keys
    // and values survive for the whole sequence and may be rounded again by the KV codec.
    void attention_activations(bool int8) {
        q.activations = attn_gate.activations = k.activations = v.activations =
            int8 && sh.window ? atx::Activations::Int8 : atx::Activations::Fp16;
    }
    Mat qgkv, o, gate, up, down;          ///< qgkv: rows q [n_head hd], gate [n_head hd], k [n_kv hd], v [n_kv hd]
    Mat gate_up;                          ///< an 8-bit pack's MLP input matrices as one: gate's n_ff rows, then up's
    StqMat stq_qgkv, stq_o, stq_gate, stq_up, stq_down;   ///< non-null blob when that projection is STQ_PAIR1
    /// the release's static activation scales of the MLP (device fp32 scalars), for the prompt path's W4A4 MLP: gate's
    /// (the release gives up the same one) and down's
    const float *in_gate_up = nullptr, *in_down = nullptr;
};

inline StqDenseMat dense_of(const StqMat& m) { return {m.trellis(), m.suh(), m.svh(), m.rows, m.K, m.rate_n}; }

constexpr uint64_t kCardSlack = 256ull << 20;     // cuBLAS handle and modules loaded on first use
constexpr uint64_t kSessionOwn = 16ull << 20;     // sampling buffers and staging
constexpr uint64_t kSessionGraphs = 48ull << 20;  // captured window graphs, charged to the KV pool

class PromptPath;
struct DraftWeights;

class MuseGlimmerModel final : public model::LoadedModel, public model::SplitHooks {
public:
    MuseGlimmerModel();
    ~MuseGlimmerModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    std::string gpu_report(int card) const override { return card < 0 ? std::string() : split_report((size_t) card); }

    const Pack& pack() const { return pack_; }
    bool mixed_prompt() const { return mixed_prompt_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const Mat& embedding() const { return embd_; }            ///< [vocab_rows][n_embd], NVFP4 or MXFP8 (Pack::mx8)
    const Mat& head() const { return head_; }                 ///< [vocab_rows][n_embd], the same
    const float* output_norm() const { return output_norm_; }
    KvType kv_type() const { return kv_; }
    /// The format layer `l`'s cells take (kernels.hpp layer_kv: --kv nvfp4 keeps the window layers fp16).
    KvType layer_kv_type(int l) const {
        const auto kind = layer_kv(kv_, pack_.geo.swa[(size_t) l]);
        if (l != first_global_ || !sparse_kv(kind)) return kind;
        return kind == KvType::Hybrid4LSA ? KvType::Hybrid4 : kind == KvType::RotatedLSA ? KvType::Rotated : KvType::F16;
    }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The pack holds a drafter (its dflash.* tensors) and it is loaded (drafter.hpp; --spec 2 or more).
    bool has_drafter() const { return draft_ != nullptr; }
    bool drafter_has_stq() const;
    const DraftWeights& drafter() const { return *draft_; }
    /// Async DMA weight streamer (inactive when every matrix fits in VRAM).
    core::DenseWeightStreamer& streamer() const { return streamer_; }
    uint32_t layer_first_stream_id(int l) const;
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// Each layer's projection bytes on the card (the server's weight map).
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the card's weight bytes (the load log's figure)
    uint64_t host_weight_bytes() const { return host_weight_bytes_; }
    uint64_t host_embd_bytes() const { return host_embd_bytes_; }
    uint64_t host_selector_bytes() const { return host_selector_bytes_; }
    int verify_rows() const { return verify_rows_; }
    bool beside() const { return sessions() > 1 && !streamer_.active() && !cut_.split(); }
    uint64_t graph_bytes() const { return streamer_.active() && !streamed_graphs_ ? 0 : kSessionGraphs; }
    int window_rows() const { return std::max(verify_rows(), museglimmer::window_rows(sessions())); }
    /// [split] Where the layers run (split.hpp): one card unless gpu-mode split.
    const CardCut& cut() const { return cut_; }
    int card_of(int l) const { return cut_.card_of(l); }
    int device_of(int card) const { return cut_.device_of(card); }
    /// [split] Peer access between the cards is enabled (P2P); without it the hand-offs go through host RAM.
    bool split_peer_ok() const { return split_peer_ok_; }
    float* split_accumulator() const { return split_accumulator_; }
    /// Card `card`'s KV pool: the cells of its layers (and on the main card the sessions' fixed regions).
    core::SharedKvPool& kv_pool(int card = 0) { return *pools_[(size_t) card]; }
    const core::SharedKvPool& kv_pool(int card = 0) const { return *pools_[(size_t) card]; }
    /// New pool pages of card `card` are cleared here (the greatest priority).
    cudaStream_t clear_stream(int card = 0) const { return clear_streams_[(size_t) card]; }
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    /// [vision] The image encoder (staged with --vision, else empty) and the card's spare its region's room is lent beside.
    vision::ImageEncoder& encoder() const { return vis_; }
    uint64_t card_spare() const { return card_spare_; }
    /// Reclaimable budget between image calls, after any impending KV growth.
    uint64_t projection_room(uint64_t growth = 0) const;
    uint8_t* shared_region() const { return shared_region_; }
    bool restore_projections() const;
    /// The global layers' bytes of one position (on card `card`; -1: every card).
    uint64_t position_bytes(int card = -1) const;

private:
    float* norm(const std::string& name, bool centered, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    bool proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& nv, StqMat& stq, std::string& err);
    bool mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    float* small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err, int count = 1);
    // drafter_load.cpp
    bool load_drafter(core::LoadPlan& reads, int file, std::string& err);
    float* f32_of_bf16(const std::string& name, int64_t n, std::string& err);
    const uint16_t* bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, std::string& err);
    const void* selector_table(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, bool& is_q4, std::string& err);
    bool load_conv(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, const uint16_t*& bf16, const uint8_t*& s4, std::string& err);
    int fd_of(const TensorRef& t) const {
        return t.part >= 1 && t.part <= part_fds_.size() ? part_fds_[(size_t) t.part - 1] : fd_;
    }
    int file_of(const TensorRef& t, int fallback) const {
        return t.part >= 1 && t.part <= part_files_.size() ? part_files_[(size_t) t.part - 1] : fallback;
    }
    /// Schedule one unchanged table into its planned home. Return the CUDA address in either case.
    void* load_table(const TensorRef& t, core::LoadPlan& reads, int file, void*& host, std::string& err);
    void* device_buf(uint64_t bytes);
    void* fixed_buf(uint64_t bytes);
    // Single-card streamed projections and resident drafter matrices have the same lifetime.
    // Plan conservatively as individual allocations, lend only the measured surplus to KV.
    std::unique_ptr<core::DeviceArena> packed_weights_;
    std::unique_ptr<core::DeviceArena> fixed_arena_;
    std::set<std::string> packed_names_;
    void reserve_packed_weights();
    bool packable(const TensorRef& t) const;
    uint64_t pool_room(int card = 0) const;   ///< the device memory card `card`'s pool may take now
    // [split] split.cpp: the hooks (model/split_hooks.hpp), each card's fit at the context and its pool's budget
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;
    model::Result split_fit(int64_t want, uint64_t vision_extra);
    model::Result split_pools();
    std::vector<uint64_t> split_free_;      ///< each card's free bytes before the load
    int64_t split_want_ = 0;
    uint64_t split_vision_ = 0;
    bool split_peer_ok_ = false;
    float* split_accumulator_ = nullptr;  // the main card's second tap sum, only with a pipelined drafter

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::set<std::string> mapped_;
    std::unordered_map<std::string, uint32_t> stream_ids_;
    std::vector<uint32_t> layer_first_sid_;
    mutable core::DenseWeightStreamer streamer_;
    uint64_t host_weight_bytes_ = 0;
    uint64_t host_embd_bytes_ = 0;
    uint64_t host_selector_bytes_ = 0;
    int verify_rows_ = kRows;
    bool mixed_prompt_ = false;
    bool streamed_graphs_ = false;
    int first_global_ = -1;
    std::vector<void*> pinned_;
    std::vector<VisionCopy> mapped_copies_, vision_copies_;
    uint8_t* shared_region_ = nullptr;   // prompt scratch followed by projection copies, reused for pictures
    std::vector<std::pair<int, void*>> dev_; ///< every device allocation and its device, freed with the model
    int load_dev_ = 0;                       ///< the device mat()/norm()/device_buf() allocate on (the layer's card)
    Mat embd_, head_;
    std::unique_ptr<DraftWeights> draft_;
    float* output_norm_ = nullptr;
    std::vector<RopeTab> rope_swa_;          ///< per card
    RopeTab rope_full_;
    uint64_t weight_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    int device_ = 0, fd_ = -1;
    std::vector<int> part_fds_;
    std::vector<int> part_files_;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
    CardCut cut_;
    std::vector<std::unique_ptr<core::SharedKvPool>> pools_;   // per card
    std::vector<cudaStream_t> clear_streams_;                  // per card
    std::vector<uint64_t> pool_spares_;                        // per card: what its pool leaves free
    uint64_t pool_floor_ = 0;             // single-card minimum backing checked again after session allocation
    uint64_t least_ = 0;
    mutable vision::ImageEncoder vis_;       ///< [vision]
    uint64_t card_spare_ = 0;
};

/// The embedding's rows of `tokens` (device) into `out` [rows][n_embd], normed without a weight unless `norm` is false
/// (the drafter's anchor and mask rows): embed_rows, or embed_rows_mx8 over an 8-bit pack's table.
inline void embed_tokens(const MuseGlimmerModel& m, const int32_t* tokens, int rows, float* out, void* stream, bool norm = true) {
    const Geometry& g = m.geo();
    const Mat& em = m.embedding();
    if (em.native()) embedding_rows(em, tokens, rows, g.rms_eps, out, static_cast<cudaStream_t>(stream), norm);
    else if (m.pack().mx8) embed_rows_mx8(em.w, tokens, rows, g.n_embd, g.rms_eps, out, stream, norm);
    else embed_rows(em.w, em.scale, em.rows, tokens, rows, g.n_embd, g.rms_eps, out, stream, norm);
}

/// [vision] The device bytes a request's pictures take beyond the prompt path's buffers they borrow (0 without --vision or
/// with a pack without the tower).
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells = 0);

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err);

/// The device bytes the KV pool must back across a layer range, before any window graphs.
uint64_t pool_bytes(const Geometry& g, KvType kv, int64_t context, bool drafter, int rows, uint64_t gran, int l0, int l1,
                    int resident = 0);

struct Placement {
    core::DenseOffloadPlan weights;
    int slots = 1, rows = kRows;
    int resident = 0;
    uint64_t pool = 0, scratch = 0;
};
Placement plan_placement(const Pack& pack, const model::LoadRequest& req, int64_t context, KvType kv, uint64_t gran,
                         const std::vector<core::DenseTensorDesc>& descs, core::DenseOffloadBudget budget);
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's.
uint64_t shared_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter);
/// A window layer's ring: the window and a prompt chunk, rounded up to whole tiles of the prompt attention's keys (32 and 48), so
/// a tile's cells never wrap.
inline int64_t ring_cells(const Geometry& g) { return ((int64_t) g.window + prompt_chunk(g) + 95) / 96 * 96; }
/// A session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's bytes a position:
/// the global layers' K and V in `full` (over the context), the window layers' in `ring` (over `ring_cap` positions,
/// ring_cells). Layers [l0, l1) (l1 -1: to the last), the cells a card of a split holds.
void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap,
                int l0 = 0, int l1 = -1);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool: the forward's scratch and the
/// prompt path's buffers the first session makes, and every session's own buffers.
uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows = kRows,
                      bool streamed = false);
/// A session's fixed region of the pool, mapped while it holds a conversation: its logits and the head's padded rows, then
/// with the drafter (`drafter`) its rings (pool_draft_rings).
uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows = kRows);
/// The drafter's rings in a fixed region at `at` (its bytes past the logits): layer l's keys at [2 l], values at [2 l + 1].
void pool_draft_rings(const Geometry& g, int rows, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv);
/// MMQ scratch belongs to the device whose prompt path launches the products.
uint64_t native_prompt_bytes(int device);
/// [split] A later card's device bytes beside its layers and pool: its forward scratch (no head) and its prompt path's
/// buffers (session.cpp).
uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq = false, bool mx8 = false);
/// The drafter's weights on the main card when it runs: its BF16 vectors as fp32, the rest as stored (model.cpp).
uint64_t drafter_card_bytes(const Pack& pack);
/// The split-K workspace of the decode window's products (floats of partial sums, tickets): the text model's NVFP4
/// products (an 8-bit pack's, `mx8`, take none) and the drafter's.
void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8, bool drafter, int rows);

}  // namespace basalt::models::museglimmer
