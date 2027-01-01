// src/models/museglimmer/model.cpp - load the pack into its planned GPU, mapped and streamed homes; share the KV pool.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/phase_budget.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeQ2_0 = 42;
constexpr int kTypeNvfp4Planes = 45;

KvType kv_type_of(const std::string& kv) {
    if (kv == "hybrid-kvarn4") return KvType::Hybrid4;
    if (kv == "hybrid-kvarn7v6") return KvType::Hybrid7V6;
    if (kv == "hybrid-kvarn4-lsa") return KvType::Hybrid4LSA;
    if (kv == "hybrid-kvarn3-qjl") return KvType::Hybrid3Qjl;
    if (kv == "rotated") return KvType::Rotated;
    if (kv == "rotated-lsa") return KvType::RotatedLSA;
    if (kv == "fp16-lsa") return KvType::F16LSA;
    return kv == "fp8" ? KvType::F8 : kv == "int8" ? KvType::I8 : kv == "nvfp4" ? KvType::N4 : KvType::F16;
}

// A cell of a window layer (`window`) or a global one under --kv `kv`
uint64_t cell_bytes(const Geometry& g, KvType kv, bool window) {
    return (uint64_t) kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd);
}

}  // namespace

void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap, int l0, int l1) {
    full.clear();
    ring.clear();
    ring_cap = ring_cells(g);
    for (int l = l0; l < (l1 < 0 ? g.n_layers : l1); ++l) {
        if (hybrid_kv(kv) && !g.swa[(size_t) l]) continue;
        std::vector<uint64_t>& to = g.swa[(size_t) l] ? ring : full;
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
    }
}

namespace {
uint64_t logits_bytes(const Geometry& g, int rows) { return (uint64_t) rows * g.n_vocab * 4 + 1024; }
uint64_t ring_stride(const DraftGeometry& d) { return ((uint64_t) draft_ring_cells(d) * d.n_kv * d.hd * 2 + 255) & ~(uint64_t) 255; }
}  // namespace

uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows) {
    return logits_bytes(g, rows) + (drafter && g.draft.layers > 0 ? 2 * (uint64_t) g.draft.layers * ring_stride(g.draft) : 0);
}

void pool_draft_rings(const Geometry& g, int rows, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv) {
    const uint64_t st = ring_stride(g.draft);
    uint8_t* p = at + logits_bytes(g, rows);
    dk.assign((size_t) g.draft.layers, nullptr);
    dv.assign((size_t) g.draft.layers, nullptr);
    for (int l = 0; l < g.draft.layers; ++l) {
        dk[(size_t) l] = (uint16_t*) (p + 2 * (uint64_t) l * st);
        dv[(size_t) l] = (uint16_t*) (p + (2 * (uint64_t) l + 1) * st);
    }
}

void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8, bool drafter, int rows) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    if (g.native) {
        if (g.atx_only && !drafter) {
            // FP32 gate and up stay live through the shared H256 rotation of E half values.
            // Outside SwiGLU the largest rotated input alone needs F halves per row.
            const int64_t max_k = std::max({E, qd, (int64_t) g.n_ff});
            partial = (size_t) rows * std::max(2 * (int64_t) g.n_ff + E / 2, max_k / 2);
            return;
        }
        // The shared batch can submit more than kRows at once. Native SwiGLU keeps two
        // output matrices live while rotating (or packing) the same input once.
        const auto width = std::max({E, qd, (int64_t) g.n_ff, drafter ? (int64_t) g.draft.n_ff : 0});
        partial = (size_t) rows * 4 * width;
        if (!drafter || g.draft.layers == 0) return;
        if (g.atx_only && g.draft.atx) {
            wg::Call sel;
            sel.fmt = wg::Format::Bf16;
            sel.K = E;
            sel.m[0].rows = g.draft.rank;
            size_t p = 0, t = 0;
            wg::workspace_need(sel, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
            return;
        }
    }
    wg::Call c[5];
    for (wg::Call& x : c) x.fmt = wg::Format::Nvfp4;
    c[0].K = E, c[0].m[0].rows = 2 * qd + 2 * kd;                               // the stacked attention projections
    c[1].K = qd, c[1].m[0].rows = E;                                            // the output projection
    c[2].K = E, c[2].m[0].rows = c[2].m[1].rows = g.n_ff, c[2].n = 2, c[2].epi = wg::Epilogue::SwiGLU;   // gate and up
    c[3].K = g.n_ff, c[3].m[0].rows = E;                                        // down
    c[4].K = E, c[4].m[0].rows = g.vocab_rows();                                // the head
    size_t p = 0, t = 0;
    if (!mx8) {   // an 8-bit pack's text products are not window_gemm's
        for (const wg::Call& x : c) {
            wg::workspace_need(x, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
        }
    }
    const DraftGeometry& d = g.draft;
    if (!drafter || d.layers == 0) return;
    // the drafter's products (drafter.cpp): a tap's block of fc, q k v, o, gate and up, down, k v of the context, the
    // convolutions' kernel projections and the selector's (BF16)
    const int64_t dq = (int64_t) d.n_head * d.hd, dk = (int64_t) d.n_kv * d.hd;
    wg::Call dc[7];
    for (wg::Call& x : dc) x.fmt = wg::Format::Nvfp4;
    dc[0].K = E, dc[0].m[0].rows = E;
    dc[1].K = E, dc[1].m[0].rows = dq, dc[1].m[1].rows = dc[1].m[2].rows = dk, dc[1].n = 3;
    dc[2].K = dq, dc[2].m[0].rows = E;
    dc[3].K = E, dc[3].m[0].rows = dc[3].m[1].rows = d.n_ff, dc[3].n = 2, dc[3].epi = wg::Epilogue::SwiGLU;
    dc[4].K = d.n_ff, dc[4].m[0].rows = E;
    dc[5].fmt = wg::Format::Bf16, dc[5].K = E, dc[5].m[0].rows = 4 * E / d.conv_group;
    dc[6].fmt = wg::Format::Bf16, dc[6].K = E, dc[6].m[0].rows = d.rank;
    for (const wg::Call& x : dc) {
        wg::workspace_need(x, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
}

MuseGlimmerModel::MuseGlimmerModel() = default;

MuseGlimmerModel::~MuseGlimmerModel() {
    const auto& dma = streamer_.stats();
    if (!cut_.split())
        basalt::log::info("basalt dense", "target: h2d_weight_mib=%.6f (streamed projections including refills)",
                          double(dma.bytes_transferred) / 1048576.);
    if (dma.passes)
        basalt::log::info("basalt museglimmer", "DMA: %llu passes, %llu MiB copied, %llu on demand of %llu acquisitions, "
                          "%llu MiB served from cache, peak %llu MiB (%llu MiB borrowed, %llu returns, %llu under pressure)",
                          (unsigned long long) dma.passes, (unsigned long long) (dma.bytes_transferred >> 20),
                          (unsigned long long) dma.on_demand_copies, (unsigned long long) dma.acquires,
                          (unsigned long long) (dma.bytes_from_cache >> 20), (unsigned long long) (dma.peak_cached >> 20),
                          (unsigned long long) (dma.peak_loan >> 20), (unsigned long long) dma.loan_returns,
                          (unsigned long long) dma.pressure_returns);
    if (dma.passes && core::diagnostics().profile)
        basalt::log::info("basalt profile", "weight_h2d_B=%llu refill_B=%llu reused_device_B=%llu wasted_prefetch_B=%llu",
                          (unsigned long long) dma.bytes_transferred, (unsigned long long) dma.refill_bytes,
                          (unsigned long long) dma.reused_device_bytes, (unsigned long long) dma.wasted_prefetch_bytes);
    for (cudaStream_t s : clear_streams_)
        if (s) cudaStreamDestroy(s);
    for (const auto& [d, p] : dev_) {
        const core::OnDevice on(d);
        cudaFree(p);
    }
    for (void* host : pinned_) cudaFreeHost(host);
    if (!part_fds_.empty()) {
        for (int pfd : part_fds_)
            if (pfd >= 0) platform::close_fd(pfd);
    } else if (fd_ >= 0) {
        platform::close_fd(fd_);
    }
}

void* MuseGlimmerModel::device_buf(uint64_t bytes) {
    const core::OnDevice on(load_dev_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({load_dev_, p});
    return p;
}

void* MuseGlimmerModel::fixed_buf(uint64_t bytes) {
    if (fixed_arena_ && load_dev_ == device_) return fixed_arena_->alloc(bytes);
    return device_buf(bytes);
}

bool MuseGlimmerModel::packable(const TensorRef& t) const {
    if (!packed_names_.empty()) return packed_names_.contains(t.name);
    if (t.name.starts_with("dflash.")) return flags_.draft && geo().draft.layers && t.type == kTypeNvfp4Planes;
    return t.section == "stq" && t.rate_n && t.name.starts_with("blk.") && !stream_ids_.contains(t.name);
}

void MuseGlimmerModel::reserve_packed_weights() {
    uint64_t aligned = 0, separate = 0;
    for (const auto& [name, t] : pack_.tensors) {
        if (!packable(t)) continue;
        aligned += (t.bytes + 255) & ~uint64_t(255);
        separate += core::cuda_malloc_bytes(t.bytes);
    }
    if (core::cuda_malloc_bytes(aligned) >= separate) return;
    try {
        packed_weights_ = std::make_unique<core::DeviceArena>(aligned, device_);
    } catch (const core::CudaError& e) {
        if (e.code() != cudaErrorMemoryAllocation) throw;
        (void) cudaGetLastError();   // fragmented address space: the original, fully priced homes still apply
        return;
    }
    if (core::diagnostics().profile)
        basalt::log::info("basalt profile", "immutable region: aligned_B=%llu charge_B=%llu separate_B=%llu",
                          (unsigned long long) aligned, (unsigned long long) core::cuda_malloc_bytes(aligned),
                          (unsigned long long) separate);
}

// A norm's BF16 weights as the fp32 factors the kernels read: 1 + w for a layer's centered norms, w for the final one.
float* MuseGlimmerModel::norm(const std::string& name, bool centered, std::string& err) {
    const int64_t E = pack_.geo.n_embd;
    const TensorRef* t = pack_.find(name);
    if (pack_.geo.native) {
        if (!t || t->type != kTypeF32 || t->bytes != (uint64_t) E * 4) {
            err = name + " must contain folded F32 norm factors";
            return nullptr;
        }
        std::vector<float> factors((size_t) E);
        float* p = (float*) fixed_buf(t->bytes);
        if (!p || !platform::pread_all(fd_of(*t), factors.data(), t->bytes, t->offset) ||
            core::device_copy(p, factors.data(), t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot load " + name;
            return nullptr;
        }
        return p;
    }
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) E * 2) {
        err = name + (t ? " is not BF16 [n_embd]" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) E);
    if (!platform::pread_all(fd_of(*t), raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) E);
    for (int64_t i = 0; i < E; ++i) {
        uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        float w;
        std::memcpy(&w, &u, 4);
        f[(size_t) i] = centered ? 1.0f + w : w;
    }
    float* p = (float*) fixed_buf((uint64_t) E * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

float* MuseGlimmerModel::small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err, int count) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != sizeof(float) * count ||
        (count > 1 && (t->shape.size() != 1 || t->shape[0] != (uint64_t) count))) {
        err = name + (t ? " has invalid F32 geometry" : " is missing");
        return nullptr;
    }
    void* p = fixed_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file_of(*t, file);
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool MuseGlimmerModel::drafter_has_stq() const { return draft_ != nullptr && draft_->has_stq; }

uint32_t MuseGlimmerModel::layer_first_stream_id(int l) const {
    if (l < 0 || static_cast<size_t>(l) >= layer_first_sid_.size()) return 0;
    const uint32_t sid = layer_first_sid_[static_cast<size_t>(l)];
    return sid == core::kNoStreamId ? 0 : sid;
}

bool MuseGlimmerModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (pack_.geo.native) {
        namespace bk = basalt::kernels;
        const int ty = t ? t->type : -1;
        const bool draft = name.compare(0, 7, "dflash.") == 0;
        const bool draft_ffn = draft && name.find(".ffn_") != std::string::npos;
        const bool embed = name == "token_embd";
        if (ty == 40) {
            const auto* s = pack_.find(name + ".scale");
            if (embed || !s || s->type != kTypeF32 || s->bytes != sizeof(float) ||
                !platform::pread_all(fd_of(*s), &m.gguf_scale, sizeof(float), s->offset) ||
                !std::isfinite(m.gguf_scale) || m.gguf_scale <= 0) {
                err = "unsupported NVFP4 embedding or invalid scale for " + name;
                return false;
            }
        }
        const bool slab = atx::supported(ty);
        m.activations = flags_.atx_int8 ? atx::Activations::Int8 : atx::Activations::Fp16;
        m.rotary_rows = slab && !draft && (name.ends_with(".attn_q") || name.ends_with(".attn_k"));
        const bool ok = draft_ffn ? (ty == 2 || bk::native_mmvq_supported(ty) || bk::iq_supported(ty) || ty == kTypeBF16 || ty == atx::ait2)
                        : draft   ? (ty == kTypeBF16 || bk::dequant_bf16_supported(ty) || ty == atx::ait2)
                                  : ((ty >= 6 && ty <= 8) || (ty >= 10 && ty <= 14) || (ty >= 16 && ty <= 23) ||
                                     ty == 29 || ty == kTypeBF16 || ty == 40 || ty == kTypeQ2_0 || (slab && !embed));
        const uint64_t rb = slab ? atx::row_bytes(ty, (int) K) :
                            ty == 2 ? bk::native_mmvq_weight_bytes(ty, (int) K, 1) : bk::iq_row_bytes(ty, K);
        if (!ok || K <= 0 || K % 256 || rows <= 0 || !rb || t->bytes != rb * rows || t->shape.size() != 2 ||
            t->shape[0] != (uint64_t) K || t->shape[1] != (uint64_t) rows ||
            (!slab && !draft && !embed && name != "output" && ty != kTypeBF16 && !prefill::mmq::fits(ty, rows))) {
            err = "missing, invalid or unsupported GGUF matrix " + name;
            return false;
        }
    } else if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    if (const auto sit = stream_ids_.find(t->name); sit != stream_ids_.end()) {
        uint8_t* h = streamer_.host_ptr(sit->second);
        if (!h) {
            err = "missing DMA staging host buffer for " + name;
            return false;
        }
        core::LoadItem it;
        it.file = file_of(*t, file);
        it.off = t->offset;
        it.bytes = t->bytes;
        it.host = h;
        it.device = load_dev_;
        reads.add(it);
        m.w = nullptr;
        m.stream_id = sit->second;
        m.rows = rows;
        m.K = K;
        m.bytes = t->bytes;
        m.type = t->type;
        host_weight_bytes_ += t->bytes;
        if (m.native()) return true;
        m.scale = small_f32(name + ".scale", reads, file, err);
        return m.scale != nullptr;
    }
    void* host = nullptr;
    m.w = static_cast<const uint8_t*>(load_table(*t, reads, file, host, err));
    if (!m.w) return false;
    if (host) {
        mapped_copies_.push_back({&m, host, t->bytes});
        host_embd_bytes_ += t->bytes;
    }
    m.stream_id = core::kNoStreamId;
    m.rows = rows;
    m.K = K;
    m.bytes = t->bytes;
    m.type = t->type;
    if (m.native()) return true;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

void* MuseGlimmerModel::load_table(const TensorRef& t, core::LoadPlan& reads, int file, void*& host, std::string& err) {
    void* p = nullptr;
    core::LoadItem it;
    it.file = file_of(t, file);
    it.off = t.offset;
    it.bytes = t.bytes;
    it.device = load_dev_;
    if (mapped_.contains(t.name)) {
        if (cudaHostAlloc(&host, t.bytes, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&p, host, 0) != cudaSuccess) {
            if (host) cudaFreeHost(host);
            cudaGetLastError();
            err = "cannot map host memory for " + t.name;
            return nullptr;
        }
        pinned_.push_back(host);
        it.host = static_cast<uint8_t*>(host);
    } else {
        p = packed_weights_ && packable(t) ? packed_weights_->alloc(t.bytes) : device_buf(t.bytes);
        if (!p) {
            err = "out of device memory loading " + t.name;
            return nullptr;
        }
        it.dev = p;
        weight_bytes_ += t.bytes;
    }
    reads.add(it);
    return p;
}

// An 8-bit pack's matrix: its MXFP8 blocks as stored, one read; no tensor scale.
bool MuseGlimmerModel::mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                               std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows) {
        err = name + ".weight" + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    if (const auto sit = stream_ids_.find(t->name); sit != stream_ids_.end()) {
        uint8_t* h = streamer_.host_ptr(sit->second);
        if (!h) {
            err = "missing DMA staging host buffer for " + name;
            return false;
        }
        core::LoadItem it;
        it.file = file_of(*t, file);
        it.off = t->offset;
        it.bytes = t->bytes;
        it.host = h;
        it.device = load_dev_;
        reads.add(it);
        m.w = nullptr;
        m.stream_id = sit->second;
        m.scale = nullptr;
        m.rows = rows;
        m.K = K;
        m.bytes = t->bytes;
        host_weight_bytes_ += t->bytes;
        return true;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file_of(*t, file);
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.stream_id = core::kNoStreamId;
    m.scale = nullptr;
    m.rows = rows;
    m.K = K;
    m.bytes = t->bytes;
    weight_bytes_ += t->bytes;
    return true;
}

bool MuseGlimmerModel::proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                Mat& nv, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {
        if (t->section != "stq" || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != stq_pair_blob_bytes(rows, K, rate_n)) {
            err = name + ".weight: malformed STQ_PAIR1 tensor";
            return false;
        }
        if (const auto sit = stream_ids_.find(t->name); sit != stream_ids_.end()) {
            uint8_t* h = streamer_.host_ptr(sit->second);
            if (!h) {
                err = "missing DMA staging host buffer for " + name;
                return false;
            }
            core::LoadItem it;
            it.file = file_of(*t, file);
            it.off = t->offset;
            it.bytes = t->bytes;
            it.host = h;
            it.device = load_dev_;
            reads.add(it);
            stq.blob = nullptr;
            stq.stream_id = sit->second;
            stq.rows = rows;
            stq.K = K;
            stq.rate_n = rate_n;
            stq.bytes = t->bytes;
            host_weight_bytes_ += t->bytes;
            return true;
        }
        void* p = packed_weights_ && packable(*t) ? packed_weights_->alloc(t->bytes) : device_buf(t->bytes);
        if (!p) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = file_of(*t, file);
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = p;
        it.device = load_dev_;
        reads.add(it);
        stq.blob = static_cast<const uint8_t*>(p);
        stq.stream_id = core::kNoStreamId;
        stq.rows = rows;
        stq.K = K;
        stq.rate_n = rate_n;
        stq.bytes = t->bytes;
        weight_bytes_ += t->bytes;
        return true;
    }
    return mat(name, rows, K, reads, file, nv, err);
}

uint64_t shared_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter) {
    return attach_bytes(pack, context, kv, sessions, drafter) + kCardSlack;
}

model::Result MuseGlimmerModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
    const auto reserve = core::DenseVramReserve::current(req.vram_reserve_given, req.vram_reserve_mib);
    if (!reserve.valid()) return {model::Status::Refused, "museglimmer: " + reserve.error()};
    card_spare_ = reserve.bytes();
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "museglimmer: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    load_dev_ = device_;
    kv_ = kv_type_of(req.kv);
    if (!req.kv.empty() && req.kv != kv_name(kv_)) return {model::Status::Refused, "museglimmer: unsupported KV format " + req.kv};
    const Geometry& g = pack_.geo;
    if (req.atx_int8 && !g.atx) return {model::Status::Refused, "museglimmer: INT8 activations require an ATX target"};
    if (req.prefill_int8 && (!g.atx_only || req.atx_int8))
        return {model::Status::Refused, "museglimmer: --dense-prefill int8 needs all-ATX layers with A16 decode"};
    // Preserve existing I8 sessions. With quantized ATX inputs, two 128-wide heads can
    // store eight scales in the same 272-byte cell and avoid sharing an outlier across 64 channels.
    if (req.atx_int8 && kv_ == KvType::I8) kv_ = KvType::I8G32;
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    const bool split = req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1;
    first_global_ = int(std::find(g.swa.begin(), g.swa.end(), false) - g.swa.begin());
    if (hybrid_kv(kv_) && (split || first_global_ == g.n_layers))
        return {model::Status::Refused, "museglimmer: hybrid KV needs global attention on one GPU"};
    if (kv_ == KvType::Hybrid4LSA && !req.auto_sessions && req.sessions > 1)
        return {model::Status::Refused, "museglimmer: tiered KV needs one running slot"};
    if (req.kv_resident && (kv_ != KvType::Hybrid4LSA || req.kv_resident < 4096 || req.kv_resident % 128 || req.kv_resident > want))
        return {model::Status::Refused, "museglimmer: --kv-resident needs hybrid-kvarn4-lsa and 4096..context in groups of 128"};
    if (req.draft && req.spec > museglimmer::verify_rows(pack_, 1, req.spec, split))
        return {model::Status::Refused, "museglimmer: --spec above " + std::to_string(kRows) +
                                       " requires a single-card PAIR1 or NVFP4 target (up to " + std::to_string(kTreeNodes) + " rows)"};
    // [split] the cut before the weights: each layer's weights and cells on its card
    cut_ = CardCut{};
    cut_.n_layers = g.n_layers;
    cut_.devices = {device_};
    if (split) {
        const int cards = (int) req.gpus.cards.size();
        int tried = 0;
        split_peer_ok_ = !req.gpus.diag_same && core::enable_peer_access(cards, tried) == cards * (cards - 1);
        split_want_ = want;
        split_vision_ = vision_room(pack_, req.vision, req.draft && g.draft.layers > 0);
        if (!split_open(req.gpus, err)) return {model::Status::Error, err};
    }
    desc_.arch = "museglimmer";
    desc_.dense_input = req.prefill_int8 ? "int8-gate-up" : req.atx_int8 ? "atx-int8" : g.atx_only ? "fp16" :
                        pack_.has_stq && stq_prompt_q8_enabled() ? "stq-int8" : pack_.mx8 ? "mxfp8" :
                        pack_.has_stq ? "stq-fp16" : g.native ? "native" : "nvfp4";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;
    part_fds_.clear();
    part_files_.clear();
    for (const std::string& pp : pack_.file.part_paths()) {
        const int pfd = platform::open_fd_utf8(pp);
        if (pfd < 0) return {model::Status::Error, "museglimmer: cannot open " + pp};
        part_fds_.push_back(pfd);
        part_files_.push_back(reads.file_fd(pfd));
    }
    fd_ = part_fds_.empty() ? -1 : part_fds_[0];
    const int file = part_files_.empty() ? -1 : part_files_[0];
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "museglimmer: " + e}; };
    const int64_t E = g.n_embd, Vr = g.vocab_rows();
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;

    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    mapped_.clear();
    stream_ids_.clear();
    packed_names_.clear();
    packed_weights_.reset();
    fixed_arena_.reset();
    layer_first_sid_.assign((size_t) g.n_layers, core::kNoStreamId);
    host_weight_bytes_ = 0;
    host_embd_bytes_ = host_selector_bytes_ = 0;
    const bool draft = req.draft && g.draft.layers > 0;
    if (draft && pack_.file.find("dflash") && !pack_.file.verify_section("dflash", err))
        return fail(err);
    const uint64_t asked = card_spare_;
    basalt::log::info("basalt museglimmer", "VRAM reserve: %d MiB (%s)", reserve.mib, req.vram_reserve_given ? "given" : "default");
    const int64_t stage_cells = cut_.split() ? 0 : prompt_stage_cells(g, kv_, want);
    vision::Geometry vg;
    uint64_t vision_extra = 0, vision_host = 0;
    if (req.vision) {
        const core::Json* kv = pack_.file.meta().get("gguf_kv");
        if (!kv || !vision::read_geometry(*kv, g.n_embd, g.rms_eps, vg, err)) return fail("--vision: the pack has no image encoder: " + err);
        vision_extra = vision_room(pack_, true, draft, stage_cells);
        vision_host = vision::staging_bytes(vg);
    }
    uint64_t scratch = 0;
    if (!cut_.split()) {
        const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
        std::vector<core::DenseTensorDesc> descs;
        std::vector<std::string> desc_names;
        std::set<std::string> planned_names;
        auto push_desc = [&](const std::string& tname, int prio, bool allow_mapped, bool must_res, bool pack = false) -> uint32_t {
            const TensorRef* t = pack_.find(tname);
            if (!t) return core::kNoStreamId;
            const uint32_t id = static_cast<uint32_t>(descs.size());
            core::DenseTensorDesc d;
            d.id = id;
            d.bytes = t->bytes;
            d.vram_bytes = core::cuda_malloc_bytes(t->bytes);
            d.priority = prio;
            d.allow_mapped = allow_mapped;
            d.must_resident = must_res;
            d.packed = pack;
            descs.push_back(d);
            desc_names.push_back(tname);
            planned_names.insert(tname);
            return id;
        };
        const bool pack_native = g.native && !pack_.mx8;
        push_desc("token_embd.weight", 0, !pack_.mx8, pack_.mx8, pack_native);
        push_desc("output.weight", 3, false, true, pack_native);
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            uint32_t first = core::kNoStreamId;
            auto add_l = [&](const std::string& suffix, int prio) {
                const uint32_t sid = push_desc(b + suffix + ".weight", prio, false, false, pack_native);
                if (first == core::kNoStreamId) first = sid;
            };
            if (g.native) {
                add_l("attn_q", 1);
                add_l("attn_gate", 1);
                add_l("attn_k", 1);
                add_l("attn_v", 1);
                add_l("attn_output", 1);
                add_l("ffn_gate", 3);
                add_l("ffn_up", 3);
                add_l("ffn_down", 3);
            } else if (pack_.mx8) {
                add_l("attn_qgkv", 1);
                add_l("attn_output", 1);
                add_l("ffn_gate_up", 3);
                add_l("ffn_down", 3);
            } else {
                add_l("attn_qgkv", 1);
                add_l("attn_output", 1);
                add_l("ffn_gate", 3);
                add_l("ffn_up", 3);
                add_l("ffn_down", 3);
            }
            layer_first_sid_[(size_t) l] = first;
        }
        uint64_t fixed_separate = 0, fixed_aligned = 0;
        auto add_fixed = [&](uint64_t bytes) {
            fixed_separate += core::cuda_malloc_bytes(bytes);
            fixed_aligned += (bytes + 255) & ~uint64_t(255);
        };
        for (const auto& [name, t] : pack_.tensors) {
            if (name.starts_with("dflash.") || name.starts_with("v.") || planned_names.count(name)) continue;
            if (g.native && name.ends_with(".scale")) continue;
            if (name.ends_with(".ffn_up.input_scale")) continue;
            add_fixed(!g.native && t.type == kTypeBF16 ? t.bytes * 2 : t.bytes);
        }
        add_fixed((uint64_t) rope_lo_floats(g.hd) * 4);
        add_fixed((uint64_t) rope_hi_floats(g.hd, want) * 4);
        uint64_t draft_fixed = 0;
        if (draft && g.draft.atx) {
            for (int j = 0; j < kTaps; ++j)
                push_desc("dflash.fc." + std::to_string(j) + ".weight", 3, false, true, pack_native);
            push_desc("dflash.selector.hidden.weight", 3, false, true, pack_native);
            for (int l = 0; l < g.draft.layers; ++l) {
                const std::string b = "dflash.blk." + std::to_string(l) + ".";
                for (const char* s : {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
                                      "attn_conv", "ffn_conv"})
                    push_desc(b + s + ".weight", 3, false, true, pack_native);
            }
            for (const char* name : {"dflash.selector.pred", "dflash.selector.succ"})
                push_desc(name, 1, true, false, pack_native);
            for (const auto& [name, t] : pack_.tensors) {
                if (!name.starts_with("dflash.") || planned_names.count(name)) continue;
                add_fixed(t.type == kTypeBF16 ? t.bytes * 2 : t.bytes);
            }
        } else if (draft) {
            draft_fixed = drafter_card_bytes(pack_);
            // The selector gathers just the anchor and top-k rows. Price each table once, after
            // the embedding and before any full-matrix transfer. Split keeps its resident selector.
            for (const char* name : {"dflash.selector.pred", "dflash.selector.succ"}) {
                const auto id = push_desc(name, 1, true, false);
                if (id != core::kNoStreamId) draft_fixed -= descs[id].vram_bytes;
            }
        }
        // Non-native scales and a legacy drafter's vectors have a separate budget.
        const bool pack_fixed = pack_native && (!draft || g.draft.atx) && fixed_aligned > 0 &&
                                core::cuda_malloc_bytes(fixed_aligned) < fixed_separate;
        uint64_t fixed_tensors = (pack_fixed ? core::cuda_malloc_bytes(fixed_aligned) : fixed_separate) + draft_fixed;
        const auto gpu = core::gpu_placement_budget();
        if (!gpu.total) return fail("cannot measure available GPU memory");
        const uint64_t host_limit = req.resident_budget ? std::min(req.resident_budget, UINT64_MAX - vision_host) + vision_host : 0;
        const uint64_t host = core::safe_dense_host_budget(device_, host_limit);
        if (vision_host > host) return fail("insufficient pinned RAM for --vision (needs " + std::to_string(vision_host >> 20) + " MiB)");
        core::DenseOffloadBudget ob;
        ob.vram_free = gpu.spendable;
        ob.vram_required = fixed_tensors + asked + vision_extra;
        ob.host_budget = host - vision_host;
        ob.min_ring_slots = pack_.has_stq ? 3 : 2;
        // ATX releases both SwiGLU readers before taking down. On a large streamed FFN,
        // the page cost of an extra full-sized slot competes with persistent copies.
        if (g.atx_only) ob.max_ring_slots = ob.min_ring_slots;
        const auto fit = [&] {
            Placement p = plan_placement(pack_, req, want, kv_, gran, descs, ob);
            if (p.weights.fits || !p.weights.host_shortfall || !draft) return p;
            // A whole selector table can crowd out the last projection on a tight host limit.
            // Try the two resident alternatives only on that boundary, independently for each budget.
            const auto selector = [&](uint32_t id) { return desc_names[id].starts_with("dflash."); };
            const auto& mapped = p.weights.mapped_ids;
            if (std::none_of(mapped.begin(), mapped.end(), selector)) return p;
            auto alternatives = descs;
            for (const auto id : mapped) {
                if (!selector(id)) continue;
                alternatives[id].must_resident = true;
                Placement resident = plan_placement(pack_, req, want, kv_, gran, alternatives, ob);
                if (resident.weights.fits) return resident;
            }
            return p;
        };
        Placement placement = fit();
        if (placement.weights.fits && (!placement.weights.streamed_ids.empty() || placement.weights.arena_bytes > 0)) {
            const uint64_t working_set = fixed_tensors + placement.weights.vram_weights_bytes +
                                         placement.weights.ring_vram_bytes + placement.scratch;
            if (!core::measure_dense_room(working_set, ob.vram_free, err)) return fail(err);
            if (ob.vram_free < gpu.spendable) placement = fit();
        }
        // Desktop allocations compete even with a tiny KV. Size their protection independently
        // of context, after fixing the slots and KV tier. Do not rerun tier selection on a soft goal.
        const auto protect = [&](Placement& p) -> uint64_t {
            if (!gran || !p.weights.fits || p.weights.ring_slots < ob.min_ring_slots || !platform::gpu_memory_pages()) return 0;
            const auto archive = p.resident ? journal_config(g, kv_, want, p.resident).tier().host_bytes() : 0;
            // A smaller free-space target must not cap the insurance against the
            // observed CUDA/local-budget gap. Copies remain usable until reclaimed.
            const uint64_t protection = std::max<uint64_t>(asked, gpu.cuda_free - gpu.spendable);
            return p.weights.make_revocable(descs, ob.host_budget - archive, protection);
        };
        uint64_t revocable = protect(placement);
        if (placement.weights.fits && pack_fixed) {
            try {
                fixed_arena_ = std::make_unique<core::DeviceArena>(fixed_aligned, device_);
            } catch (const core::CudaError& e) {
                if (e.code() != cudaErrorMemoryAllocation) throw;
                (void) cudaGetLastError();
                ob.vram_required += (fixed_separate - core::cuda_malloc_bytes(fixed_aligned));
                placement = fit();
                revocable = protect(placement);
            }
        }
        if (placement.weights.fits && placement.weights.arena_bytes > 0) {
            try {
                packed_weights_ = std::make_unique<core::DeviceArena>(placement.weights.arena_bytes, device_);
                if (core::diagnostics().profile)
                    basalt::log::info("basalt profile", "immutable region: aligned_B=%llu charge_B=%llu",
                                      (unsigned long long) placement.weights.arena_bytes,
                                      (unsigned long long) core::cuda_malloc_bytes(placement.weights.arena_bytes));
            } catch (const core::CudaError& e) {
                if (e.code() != cudaErrorMemoryAllocation) throw;
                (void) cudaGetLastError();
                for (auto& d : descs) d.packed = false;
                placement = fit();
                revocable = protect(placement);
            }
        }
        if (revocable)
            basalt::log::info("basalt museglimmer", "elastic placement: %llu MiB less permanent VRAM after DMA staging (reserve %d MiB)",
                              (unsigned long long) (revocable >> 20), reserve.mib);
        flags_.sessions = placement.slots;
        flags_.kv_resident = placement.resident;
        desc_.sealed_resident = placement.resident;
        if (hybrid_kv(kv_)) {
            const auto cfg = journal_config(g, kv_, want, placement.resident);
            const auto tier = cfg.tier();
            desc_.native_kv_rows = cfg.native_rows();
            desc_.host_kv_bytes = tier.host_bytes();
            basalt::log::info("basalt museglimmer", "hybrid KV: sink=128 fp16 tail=%d %s group=128, device=%llu MiB pinned=%llu MiB, %d/%d body pages resident",
                              cfg.tail(), cfg.refined() ? "int8" : "fp16",
                              (unsigned long long) ((cfg.warm_bytes() + cfg.body_bytes() + tier.workspace() + tier.cache_bytes() + cfg.projection_bytes()) >> 20),
                              (unsigned long long) (tier.host_bytes() >> 20), tier.resident, tier.pages);
        }
        verify_rows_ = placement.rows;
        scratch = placement.scratch;
        pool_floor_ = placement.pool;
        const auto& offload = placement.weights;
        if (core::diagnostics().profile)
            basalt::log::info("basalt profile", "placement_B cuda_free=%llu wddm_local=%llu physical_free=%llu spendable=%llu "
                              "measured=%llu asked=%llu card_slack=%llu pool_floor=%llu scratch=%llu fixed=%llu "
                              "ring_vram_bytes=%llu vram_weights_bytes=%llu stage_cells=%lld",
                              (unsigned long long) gpu.cuda_free, (unsigned long long) gpu.wddm_local,
                              (unsigned long long) gpu.physical_free, (unsigned long long) gpu.spendable,
                              (unsigned long long) ob.vram_free, (unsigned long long) asked, (unsigned long long) kCardSlack,
                              (unsigned long long) pool_floor_, (unsigned long long) scratch, (unsigned long long) fixed_tensors,
                              (unsigned long long) offload.ring_vram_bytes, (unsigned long long) offload.vram_weights_bytes,
                              (long long) stage_cells);
        basalt::log::info("basalt museglimmer", "placement: %s %d/%d slots, CUDA %llu MiB, initial %llu MiB, spendable %llu MiB, "
                          "scratch %llu MiB, KV floor %llu MiB, pinned weight budget %llu MiB",
                          req.auto_sessions ? "auto" : "requested", placement.slots, req.sessions,
                          (unsigned long long) (gpu.cuda_free >> 20), (unsigned long long) (gpu.spendable >> 20),
                          (unsigned long long) (ob.vram_free >> 20),
                          (unsigned long long) (scratch >> 20), (unsigned long long) (pool_floor_ >> 20),
                          (unsigned long long) (ob.host_budget >> 20));
        if (!offload.fits) {
            packed_weights_.reset();
            fixed_arena_.reset();
            const bool pinned = offload.host_shortfall > 0;
            const uint64_t shortfall = pinned ? offload.host_shortfall : offload.vram_shortfall;
            std::string msg = "insufficient " + std::string(pinned ? "pinned RAM" : "VRAM") +
                              " for weights and context (" + std::to_string(shortfall / kMiB + (shortfall % kMiB != 0)) +
                              " MiB short); lower --max-context";
            if (placement.slots > 1) msg += " or --max-running";
            if (draft) msg += ", or use --spec 0";
            return fail(msg);
        }
        for (uint32_t id : offload.mapped_ids) mapped_.insert(desc_names[id]);
        for (uint32_t id : offload.streamed_ids) stream_ids_.emplace(desc_names[id], id);
        if (packed_weights_) {
            for (const auto& d : descs) {
                const auto& name = desc_names[d.id];
                if (d.packed && !mapped_.count(name) && !stream_ids_.count(name)) packed_names_.insert(name);
            }
        }
        if (core::diagnostics().profile) {
            for (const auto& d : descs) {
                const auto& name = desc_names[d.id];
                const char* home = mapped_.count(name) ? "mapped" : stream_ids_.count(name) ? "dma" : "resident";
                basalt::log::info("basalt profile", "weight id=%u name=%s type=%d payload=%llu charge=%llu home=%s",
                                  d.id, name.c_str(), pack_.find(name)->type, (unsigned long long) d.bytes,
                                  (unsigned long long) d.vram_bytes, home);
            }
        }
        if (!streamer_.init(device_, offload, descs, err)) return fail(err);
        if (streamer_.active()) {
            if (!packed_weights_ && pack_.has_stq && !g.native && !pack_.mx8) reserve_packed_weights();
            basalt::log::info("basalt museglimmer",
                              "dense streamer: %.2f GiB in pinned host RAM (%zu tensors), %d-slot DMA ring (%.0f MiB VRAM)",
                              (double) streamer_.host_bytes() / (double) kGiB, streamer_.streamed_count(),
                              streamer_.ring_slots(), (double) streamer_.ring_vram_bytes() / (double) kMiB);
        }
        if (!mapped_.empty())
            basalt::log::info("basalt museglimmer", "mapped host RAM: %.0f MiB (%zu table%s)",
                              (double) offload.host_mapped_bytes / (double) kMiB, mapped_.size(),
                              mapped_.size() == 1 ? "" : "s");
    }
    if (pack_.mx8 ? !mx8_mat("token_embd", Vr, E, reads, file, embd_, err) || !mx8_mat("output", Vr, E, reads, file, head_, err)
                  : !mat("token_embd", Vr, E, reads, file, embd_, err) || !mat("output", Vr, E, reads, file, head_, err))
        return fail(err);
    // [split] the final norm runs in the last layer's ffn_end: on that layer's card
    load_dev_ = device_of(card_of(g.n_layers - 1));
    if (!(output_norm_ = norm("output_norm.weight", false, err))) return fail(err);
    load_dev_ = device_;
    if (req.draft && g.draft.layers > 0 && !load_drafter(reads, file, err)) return fail(err);
    // the window layers' rotary tables for the longest context the model takes (a global layer rotates nothing), on
    // every card
    {
        std::vector<float> lo(rope_lo_floats(g.hd)), hi(rope_hi_floats(g.hd, want));
        rope_tables(g.hd, g.hd / 2, g.rope_base, want, lo.data(), hi.data());
        rope_swa_.clear();
        for (int c = 0; c < cut_.cards(); ++c) {
            load_dev_ = device_of(c);
            float* dl = (float*) fixed_buf(lo.size() * 4);
            float* dh = (float*) fixed_buf(hi.size() * 4);
            if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory for the rotary tables");
            rope_swa_.push_back({dl, dh});
        }
    }
    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.clear();
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        load_dev_ = device_of(card_of(l));
        w.rope = w.sh.window > 0 ? rope_swa_[(size_t) card_of(l)] : rope_full_;
        const uint64_t before = weight_bytes_;
        if (g.native) {
            if (g.channel_norm && (!(w.q_norm = small_f32(b + "attn_q_norm.weight", reads, file, err, g.hd)) ||
                                   !(w.k_norm = small_f32(b + "attn_k_norm.weight", reads, file, err, g.hd))))
                return fail(err);
            if (!mat(b + "attn_q", qd, E, reads, file, w.q, err) || !mat(b + "attn_gate", qd, E, reads, file, w.attn_gate, err) ||
                !mat(b + "attn_k", kd, E, reads, file, w.k, err) || !mat(b + "attn_v", kd, E, reads, file, w.v, err))
                return fail(err);
            w.attention_activations(flags_.atx_int8);
            if (!proj_mat(b + "attn_output", E, qd, reads, file, w.o, w.stq_o, err) ||
                !proj_mat(b + "ffn_gate", g.n_ff, E, reads, file, w.gate, w.stq_gate, err) ||
                !proj_mat(b + "ffn_up", g.n_ff, E, reads, file, w.up, w.stq_up, err) ||
                !proj_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, w.stq_down, err))
                return fail(err);
        } else if (pack_.mx8) {
            if (!mx8_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, w.qgkv, err) ||
                !mx8_mat(b + "attn_output", E, qd, reads, file, w.o, err) ||
                !mx8_mat(b + "ffn_gate_up", 2 * (int64_t) g.n_ff, E, reads, file, w.gate_up, err) ||
                !mx8_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return fail(err);
        } else if (!proj_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, w.qgkv, w.stq_qgkv, err) ||
            !proj_mat(b + "attn_output", E, qd, reads, file, w.o, w.stq_o, err) ||
            !proj_mat(b + "ffn_gate", g.n_ff, E, reads, file, w.gate, w.stq_gate, err) ||
            !proj_mat(b + "ffn_up", g.n_ff, E, reads, file, w.up, w.stq_up, err) ||
            !proj_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, w.stq_down, err))
            return fail(err);
        const bool g_stq = w.stq_gate.present(), u_stq = w.stq_up.present(), d_stq = w.stq_down.present();
        if (g_stq != u_stq || g_stq != d_stq)
            return fail(b + "ffn: mixed STQ_PAIR1 and NVFP4 within one layer's MLP is not supported");
        layer_bytes_.push_back(weight_bytes_ - before);
        if (streamer_.active()) {
            const bool pair = w.stq_qgkv.present() && w.stq_o.present() && g_stq;
            mixed_prompt_ = (l == 0 || mixed_prompt_) && pair;
        }
        // [split] a layer's attention norm runs in the layer before's ffn_end (layer 0's in the embedding's step): on that
        // layer's card
        load_dev_ = device_of(card_of(std::max(l - 1, 0)));
        w.attn_norm = norm(b + "attn_norm.weight", true, err);
        load_dev_ = device_of(card_of(l));
        if (!w.attn_norm || !(w.post_attn = norm(b + "post_attention_norm.weight", true, err)) ||
            !(w.ffn_norm = norm(b + "ffn_norm.weight", true, err)) || !(w.post_ffw = norm(b + "post_ffw_norm.weight", true, err)))
            return fail(err);
        if (g.native || pack_.mx8) continue;   // no static activation scales: GGUF / MXFP8 packs round per block
        const bool need_gu_scale = !w.stq_gate.present() || !w.stq_up.present();
        const bool need_down_scale = !w.stq_down.present();
        if (need_gu_scale || pack_.find(b + "ffn_gate.input_scale")) {
            if (!(w.in_gate_up = small_f32(b + "ffn_gate.input_scale", reads, file, err))) return fail(err);
        }
        if (need_down_scale || pack_.find(b + "ffn_down.input_scale")) {
            if (!(w.in_down = small_f32(b + "ffn_down.input_scale", reads, file, err))) return fail(err);
        }
    }
    if (pack_.has_stq || drafter_has_stq()) {
        for (int c = 0; c < cut_.cards(); ++c) {
            const core::OnDevice on(device_of(c));
            stq_dense_prepare_device();
        }
    }
    load_dev_ = device_;

    // [vision] the tower's weights staged in page-locked RAM; it keeps none of the card: a request's pictures borrow their
    // region from the prompt path's buffers (Session::encode_image) and give it back; only what those do not cover of the
    // region stays free beside the caches. What staging leaves on the card (the encoder's kernels, streams and product
    // handle) comes out of the card's spare, which is there for the kernels' modules: at most half of it, so the graphs
    // and scratch allocated after the plan keep the other half.
    if (req.vision) {
        const vision::TensorFind find = [this](const std::string& n, int& type, uint64_t& off, uint64_t& bytes) {
            const TensorRef* t = pack_.find(n);
            if (!t) return false;
            type = t->type, off = t->offset, bytes = t->bytes;
            return true;
        };
        size_t before = 0, after = 0, total = 0;
        basalt::core::gpu_spendable_mem_info(&before, &total);
        const TensorRef* vp = pack_.find("v.patch_embd");
        const int vfd = vp ? fd_of(*vp) : fd_;
        if (!vis_.stage(vg, vfd, find, err)) return fail("vision: " + err);
        basalt::core::gpu_spendable_mem_info(&after, &total);
        const uint64_t vision_modules = before > after ? before - after : 0;
        basalt::log::info("basalt museglimmer", "image encoder: %.2f GiB staged in page-locked RAM (%.0f MiB device delta), "
                          "a request's pictures take %.2f GiB of the card while they are read, %.2f GiB of it lent by "
                          "the prompt path's buffers",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                          (double) vis_.region_bytes() / (double) kGiB,
                          (double) PromptPath::bytes(g, has_drafter(), pack_.has_stq, stage_cells, pack_.mx8) / (double) kGiB);
    }

    pools_.clear();
    for (int c = 0; c < cut_.cards(); ++c) pools_.push_back(std::make_unique<core::SharedKvPool>());
    if (cut_.split()) return split_fit(want, vision_extra);
    const uint64_t free_b = core::gpu_placement_budget().spendable;
    pool_spares_ = {asked + vision_extra};
    // Module costs already charged during placement may have materialised. Check the remaining allocations,
    // then check the actual KV budget again after the forward buffers and cuBLAS handle are live.
    const uint64_t need = scratch + pool_spares_.front() + pool_floor_;
    if (need > free_b)
        return fail("insufficient VRAM after placement: scratch, KV and reserve need " + std::to_string(need >> 20) +
                    " MiB, " + std::to_string(free_b >> 20) + " MiB available");
    // A streamed graph requires every DMA weight at a stable device address. Even
    // with all KV parked, only the idle prompt arena and uncommitted room can hold
    // them. Don't charge every active slot for a graph we will never capture.
    if (streamer_.active() && g.atx_only) {
        const uint64_t prompt = PromptPath::bytes(g, draft, pack_.has_stq, stage_cells, pack_.mx8);
        streamed_graphs_ = !streamer_.profiling() && streamer_.host_bytes() <= free_b - asked - scratch + prompt;
        if (!streamed_graphs_) pool_floor_ -= kSessionGraphs;
    }
    ctx_ = want;
    if (pack_.has_stq && stq_prompt_q8_enabled())
        basalt::log::info("basalt museglimmer", "STQ prefill: experimental INT8 (BASALT_STQ_PROMPT_Q8=1); decode unchanged");
    basalt::log::info("basalt museglimmer", "weights: %.2f GiB of %s on the card (%.2f GiB host streamed, %.2f GiB mapped embd); context %lld x %llu sessions, %s KV",
                      (double) weight_bytes_ / (double) kGiB,
                      g.atx ? "ATX GGUF" : g.native ? "GGUF" : pack_.has_stq ? "STQ_PAIR1 + NVFP4" : pack_.mx8 ? "MXFP8" : "NVFP4 as the release stores them",
                      (double) host_weight_bytes_ / (double) kGiB, (double) host_embd_bytes_ / (double) kGiB,
                      (long long) ctx_, (unsigned long long) sessions(), kv_name(kv_));
    return {};
}

uint64_t place_vision_copies(std::vector<VisionCopy>& copies, uint64_t prompt, uint64_t region) {
    uint64_t used = 0, end = prompt;
    size_t kept = 0;
    for (auto copy : copies) {
        const uint64_t padding = (256 - end % 256) % 256;
        if (end > region || padding > region - end) break;
        copy.offset = end + padding;
        if (copy.bytes > region - copy.offset) continue;
        end = copy.offset + copy.bytes;
        used += copy.bytes;
        copies[kept++] = copy;
    }
    copies.resize(kept);
    return used;
}

bool MuseGlimmerModel::restore_projections() const {
    for (const auto& c : vision_copies_)
        if (core::device_copy(shared_region_ + c.offset, c.host, c.bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

model::Result MuseGlimmerModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int cards = cut_.cards();
    const int slots = this->sessions();
    const bool cache = cards == 1 && !streamer_.active() && geo().native && slots == 1 && !has_drafter() && !mapped_copies_.empty();
    if (cache && mapped_copies_.front().mat == &embd_)
        std::rotate(mapped_copies_.begin(), mapped_copies_.begin() + 1, mapped_copies_.end());
    if (cache && vis_.staged()) {
        vision_copies_ = mapped_copies_;
        const uint64_t region = vis_.region_bytes();
        const int64_t stage_cells = prompt_stage_cells(geo(), kv_, ctx_);
        const uint64_t cached =
            place_vision_copies(vision_copies_, PromptPath::bytes(geo(), false, pack_.has_stq, stage_cells, pack_.mx8), region);
        if (cached) {
            shared_region_ = static_cast<uint8_t*>(device_buf(region));
            if (shared_region_) {
                if (!restore_projections()) return {model::Status::Error, "museglimmer: cannot populate vision workspace"};
                for (const auto& c : vision_copies_) c.mat->w = shared_region_ + c.offset;
                vis_.set_workspace(shared_region_);
                pool_spares_[0] = card_spare_;
                basalt::log::info("basalt museglimmer", "GGUF: %llu MiB (%zu mapped matrices) cached in vision workspace",
                                  (unsigned long long) (cached >> 20), vision_copies_.size());
            } else {
                cudaGetLastError();
                basalt::log::warn("basalt museglimmer", "cannot share the vision workspace, keeping weights mapped");
            }
        }
    }
    clear_streams_.assign((size_t) cards, nullptr);
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_streams_[(size_t) c], cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "museglimmer: cannot create a stream"};
    }
    // what one conversation of the whole context maps on card c, its window graphs counted
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const auto one_conv = [&](int c) {
        return pool_bytes(geo(), kv_, ctx_, has_drafter(), verify_rows(), gran, cut_.begin(c), cut_.end(c), (int) flags_.kv_resident) + graph_bytes();
    };
    for (int i = 0; i < slots; ++i) {
        // a slot costs only its own small buffers idle: slots past the first are made while every card's pool keeps one
        // conversation of the whole context
        bool short_of = false;
        for (int c = 0; c < cards && i > 0; ++c) {
            const core::OnDevice on(device_of(c));
            short_of |= pool_room(c) < one_conv(c) + (c == 0 ? kSessionOwn : 0);
        }
        if (short_of) {
            basalt::log::info("basalt museglimmer", "%d slots of %d: the next would leave the KV pool short of one conversation of the "
                              "whole context", i, slots);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "museglimmer: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    if (cache) {
        const uint64_t keep = one_conv(0);
        uint64_t room = pool_room(), remaining = 0, cached = 0;
        size_t count = 0;
        struct ExtraCached {
            Mat* mat;
            const void* host;
            void* dst;
            uint64_t bytes;
        };
        std::vector<ExtraCached> extra_cached;
        auto shared = vision_copies_.begin();   // place_vision_copies preserves the load order
        for (const auto& c : mapped_copies_) {
            if (shared_region_ && shared != vision_copies_.end() && shared->mat == c.mat) {
                ++shared;
                cached += c.bytes;
                continue;
            }
            if (room >= keep && core::cuda_malloc_bytes(c.bytes) <= room - keep) {
                auto* dst = static_cast<uint8_t*>(device_buf(c.bytes));
                if (dst) {
                    room = pool_room();
                    if (room >= keep) {
                        if (core::device_copy(dst, c.host, c.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                            return {model::Status::Error, "museglimmer: cannot cache a mapped weight"};
                        c.mat->w = dst;
                        cached += c.bytes;
                        extra_cached.push_back({c.mat, c.host, dst, c.bytes});
                        room = pool_room();
                        continue;
                    }
                    cudaFree(dst);
                    dev_.pop_back();
                } else {
                    cudaGetLastError();
                }
                room = pool_room();
            }
            remaining += c.bytes;
            ++count;
        }
        // Roll back optional cached matrices if allocator rounding or driver allocation drift
        // left pool_room() below what one full-context conversation needs.
        size_t evicted = 0;
        while (!extra_cached.empty() && pool_room(0) < keep && !dev_.empty() && dev_.back().second == extra_cached.back().dst) {
            const ExtraCached back = extra_cached.back();
            extra_cached.pop_back();
            back.mat->w = static_cast<uint8_t*>(const_cast<void*>(back.host));
            cudaFree(back.dst);
            dev_.pop_back();
            cached -= back.bytes;
            remaining += back.bytes;
            ++count;
            ++evicted;
        }
        if (evicted)
            basalt::log::info("basalt museglimmer", "GGUF: released %zu cached %s back to mapped RAM to preserve KV room",
                              evicted, evicted == 1 ? "matrix" : "matrices");
        basalt::log::info("basalt museglimmer", "GGUF text: %.2f GiB on device including %llu MiB cached, %llu MiB (%zu %s) over PCIe",
                          (double) (weight_bytes_ + cached) / (double) kGiB, (unsigned long long) (cached >> 20),
                          (unsigned long long) (remaining >> 20), count, count == 1 ? "matrix" : "matrices");
    }
    uint64_t all = 0;
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        const uint64_t budget = pool_room(c);
        if (cards == 1) {
            // Without VMM the cells have already been allocated by make_session, not by the pool.
            const uint64_t required = gran ? pool_floor_ : sessions.size() * graph_bytes();
            if (budget < required)
                return {model::Status::Error, "museglimmer: insufficient VRAM: KV pool needs " + std::to_string(required >> 20) +
                        " MiB after attach, " + std::to_string(budget >> 20) + " MiB available beside the reserve"};
        }
        kv_pool(c).pool.set_budget(budget);
        all += budget;
    }
    if (hybrid_kv(kv_)) {
        basalt::log::info("basalt museglimmer", "KV pool: %.2f GiB for logits, graphs, rings and journal; context %lld per slot",
                          (double) all / (double) kGiB, (long long) ctx_);
        return {};
    }
    int64_t positions = INT64_MAX;   // the card that fills first
    for (int c = 0; c < cards; ++c)
        if (const uint64_t pb = position_bytes(c)) positions = std::min(positions, (int64_t) (kv_pool(c).pool.budget() / pb));
    basalt::log::info("basalt museglimmer", "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least), rings and cells, "
                      "%lld positions in all (%.1f KiB each)", (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                      (double) least_ / (double) kMiB, (long long) (positions == INT64_MAX ? 0 : positions), (double) position_bytes() / 1024.0);
    return {};
}

uint64_t MuseGlimmerModel::position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && (card < 0 || card_of(l) == card)) n += 2 * cell_bytes(g, kv_, false);
    return n;
}

uint64_t MuseGlimmerModel::projection_room(uint64_t growth) const {
    // The streamed single-card path has one producer, including the prompt path. The
    // scheduler sees all reclaimable bytes as free; kv_back evicts before mapping them.
    const uint64_t free = kv_pool().pool.free();
    const uint64_t vision = pool_spares_.front() - card_spare_;
    return vision + core::PhaseBudget{free, growth}.available();
}

uint64_t MuseGlimmerModel::pool_room(int card) const {
    const core::OnDevice on(device_of(card));
    const uint64_t free_b = core::gpu_placement_budget().spendable;
    const uint64_t spare = pool_spares_[(size_t) card];
    return core::PhaseBudget{free_b, spare}.available();
}

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table and its context check against
// what they leave.
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells) {
    if (!vision) return 0;
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 0;
    const uint64_t region = vision::region_bytes(vg);
    const uint64_t lent = PromptPath::bytes(pack.geo, drafter, pack.has_stq, stage_cells, pack.mx8);
    return region > lent ? region - lent : 0;
}

uint64_t drafter_card_bytes(const Pack& pack) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with("dflash.")) n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    return n;
}

}  // namespace basalt::models::museglimmer
