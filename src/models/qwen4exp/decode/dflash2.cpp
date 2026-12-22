// src/models/qwen4exp/decode/dflash2.cpp - see the header.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/draft_index.hpp"
#include "basalt/models/qwen4exp/kernels/q5k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <numeric>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;
namespace di = basalt::kernels::draft_index;

namespace {

constexpr int kGgmlQ8_0 = 8;

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

uint64_t q8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 32) * 34; }

// The layers' projections as (rows, K), the big ones (q, k, v, o, gate, up, down) first.
struct Shape { int64_t rows, K; };
std::vector<Shape> layer_shapes(const Dflash2Config& c, int64_t N) {
    const int64_t AQ = (int64_t) c.n_head * c.head_dim, KV = (int64_t) c.n_kv * c.head_dim, conv = 4 * (N / c.conv_group);
    return {{AQ, N}, {KV, N}, {KV, N}, {N, AQ}, {c.ff, N}, {c.ff, N}, {N, c.ff}, {conv, N}, {conv, N}};
}
constexpr size_t kBigMats = 7;

// The device bytes of a BF16 matrix in format f.
uint64_t mat_bytes(wg::Format f, int64_t rows, int64_t K) {
    return f == wg::Format::Nvfp4 ? kernels::nvfp4p::bytes(rows, K) : f == wg::Format::Q8 ? q8_bytes(rows, K)
                                                                      : (uint64_t) rows * K * 2;
}

// The window gemm's workspace a lane holds: every call shape of the drafter, for the most rows a call takes.
void lane_workspace(const Dflash2Config& c, int64_t N, wg::Format big, wg::Format small, size_t& need_p, size_t& need_t) {
    const int64_t AQ = (int64_t) c.n_head * c.head_dim, KV = (int64_t) c.n_kv * c.head_dim;
    const int64_t NT = (int64_t) c.targets.size(), groups = N / c.conv_group;
    const int B = c.block, R = Dflash2Drafter::kTapRows;
    need_p = need_t = 0;
    auto need = [&](wg::Format f, int64_t K, std::initializer_list<int64_t> rows, int T,
                    wg::Epilogue epi = wg::Epilogue::Store) {
        wg::Call cl;
        cl.fmt = f;
        cl.epi = epi;
        cl.K = K;
        cl.n = 0;
        for (int64_t r : rows) cl.m[cl.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(cl, p, t);
        const size_t gr = (size_t) (T + wg::kRows - 1) / wg::kRows;
        need_p = std::max(need_p, p * gr);
        need_t = std::max(need_t, t * gr);
    };
    need(small, N * NT, {N}, R);
    need(big, N, {KV, KV}, R);
    need(small, N, {4 * groups}, B);
    need(big, N, {AQ, KV, KV}, B);
    need(big, AQ, {N}, B);
    need(big, N, {c.ff, c.ff}, B, big == wg::Format::Nvfp4 ? wg::Epilogue::SwiGLU : wg::Epilogue::Store);
    need(big, c.ff, {N}, B);
    need(wg::Format::Bf16, N, {c.rank}, B);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

Dflash2Scratch Dflash2Scratch::of(const Dflash2Config& c, int64_t N, Dflash2Weights wf, uint64_t ws_partial,
                                  uint64_t ws_tickets) {
    const uint64_t AQ = (uint64_t) c.n_head * c.head_dim, KV = (uint64_t) c.n_kv * c.head_dim, NT = c.targets.size();
    const uint64_t B = (uint64_t) c.block, R = Dflash2Drafter::kTapRows, n = (uint64_t) N, groups = n / (uint64_t) c.conv_group;
    Dflash2Scratch s;
    s.taps = R * NT * n * 4;
    s.act = R * NT * n * 2;
    s.ctx = R * n * 4;
    s.kv = R * KV * 4;
    s.pos3 = R * 3 * 4;
    s.ws_partial = ws_partial;
    s.ws_tickets = ws_tickets;
    s.row = B * n * 4;
    s.attn = B * AQ * 4;
    s.ff = B * (uint64_t) c.ff * 4;
    s.pos3_block = B * 3 * 4;
    s.dyn = B * 4 * groups * 4;
    const int64_t att_cells = (int64_t) c.window + 64 + 64;   // the ring's cells and a block past them
    s.att = kernels::gqa_decode_scratch_floats(att_cells + c.block, c.block, c.n_head, c.head_dim) * 4;
    s.selh = B * (uint64_t) c.rank * 4;
    s.pairs = kernels::candidate_path_pair_floats((int) B - 1, c.top_k) * 4;
    s.mask_x = (B - 1) * n * 4;
    s.hq = B * n * 2 + 4096;
    s.lp = B * kernels::kLogprobStride * 4;
    s.act_h = wf == Dflash2Weights::Nvfp4 ? wg::act_bytes(c.ff) : 0;
    s.ids = 64 * 4;
    s.f32 = (2 * n + (uint64_t) c.layers * (2 * n + 2 * (uint64_t) c.head_dim + 8 * n)) * 4;
    if (wf != Dflash2Weights::Bf16) {
        s.scales = (uint64_t) c.layers * kBigMats * 16;
        s.staging = q8_bytes(N, N * (int64_t) NT);
        for (const Shape& sh : layer_shapes(c, N)) s.staging = std::max(s.staging, q8_bytes(sh.rows, sh.K));
    }
    return s;
}

Dflash2HeadBuffers Dflash2HeadBuffers::of(int head_type, int64_t n_vocab, int64_t n_embd, int block,
                                          uint64_t list_bytes) {
    Dflash2HeadBuffers h;
    const bool q80 = head_type == kGgmlQ8_0;
    const Dflash2Head mode = Dflash2Drafter::head_mode(list_bytes, q80, n_embd);
    const bool indexed = q80 && n_embd == di::width && block <= 9 && n_vocab > di::prefix + di::suffix &&
                         exp_flag("q8_index") != 0 && kernels::native_mmvq_mma_available();
    h.screened = !indexed && mode == Dflash2Head::Screen;
    if (h.screened) {
        h.rows = kernels::q80_screen_bytes((int) n_embd, n_vocab);
        h.scratch = kernels::q80_screen_topk_scratch_bytes(n_vocab, block);
    } else {
        int64_t cols = n_vocab;
        if (indexed || mode == Dflash2Head::Listed) {
            // A second tier can follow the pack's base list; budget both, bind only the first.
            cols = (list_bytes ? std::min<int64_t>(n_vocab, (int64_t) (list_bytes / 4)) : di::prefix + di::suffix)
                   + Dflash2CtxRows::kRows;
            if (indexed) {
                cols += di::extra_rows(block - 1);
                h.index_bytes = (n_vocab + di::postings) * sizeof(int32_t);
            }
            h.map_bytes = cols * sizeof(int32_t);
        }
        h.rows = (uint64_t) block * cols * 4;
        h.scratch = kernels::row_logprobs_scratch_floats(block, (int) cols) * 4;
    }
    return h;
}

Dflash2Scratch Dflash2Drafter::scratch(const Dflash2Config& c, int64_t n_embd, Dflash2Weights wf) {
    const wg::Format big = wf == Dflash2Weights::Nvfp4 ? wg::Format::Nvfp4 : wg::Format::Bf16;
    const wg::Format small = wf == Dflash2Weights::Nvfp4 ? wg::Format::Q8 : wg::Format::Bf16;
    size_t p = 0, t = 0;
    lane_workspace(c, n_embd, big, small, p, t);
    return Dflash2Scratch::of(c, n_embd, wf, p, t);
}

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c,
                              std::string& err) {
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) { err = "dflash2: the pack has no meta.dflash2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.window = num(*d, "window", ok);
    c.n_head = num(*d, "heads", ok);
    c.n_kv = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_group = num(*d, "conv_group", ok);
    c.rank = num(*d, "rank", ok);
    c.top_k = num(*d, "top_k", ok);
    const Json* th = d->get("rope_theta");
    const Json* eps = d->get("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (!ok || th == nullptr || eps == nullptr || causal == nullptr || t == nullptr || !t->is_array()) {
        err = "dflash2: meta.dflash2 lacks a setting";
        return false;
    }
    c.theta = (float) th->num();
    c.eps = (float) eps->num();
    c.causal = causal->b;
    c.targets.clear();
    if (t->count != t->items.size()) { err = "dflash2: more target layers than the engine reads"; return false; }
    for (const Json& x : t->items) {
        if (!dflash2_target_ok(x, g.n_layers)) { err = "dflash2: a target layer outside the model"; return false; }
        c.targets.push_back((int) x.u);
    }
    if (c.block < 2 || c.block > 16 || c.layers < 1 || c.head_dim != 128 || c.n_kv < 1 || c.n_head % c.n_kv != 0 ||
        c.conv_group < 1 || g.n_embd % c.conv_group != 0 || c.top_k < 1 || c.top_k > kernels::kLogprobMaxTop ||
        c.rank < 1 || c.window < 1 || c.targets.empty()) {
        err = "dflash2: a drafter shape the engine does not run";
        return false;
    }
    if (!dflash2_shapes_bounded(g.n_embd, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                                c.rank, c.window)) {
        err = "dflash2: a drafter shape past the engine's limits";
        return false;
    }
    if (!dflash2_shapes_fit(g.n_embd, c.layers, c.n_head, c.n_kv, c.head_dim, c.ff, c.conv_group, (int64_t) c.targets.size(),
                            section_bytes)) {
        err = "dflash2: the drafter's shapes do not fit its section";
        return false;
    }
    return true;
}

void Dflash2Drafter::clear_draft_graphs() {
    for (cudaGraphExec_t& ex : draft_exec_) {
        if (ex != nullptr) {
            cudaGraphExecDestroy(ex);
            ex = nullptr;
        }
    }
}

Dflash2Drafter::~Dflash2Drafter() {
    clear_draft_graphs();
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (stage_pending_) cudaEventSynchronize(stage_done_);   // the staging's last copies, before it is freed
    if (stage_done_) cudaEventDestroy(stage_done_);
    if (h_stage_) cudaFreeHost(h_stage_);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    held_ += std::max<size_t>(bytes, 16);
    return p;
}

Dflash2Head Dflash2Drafter::head_mode(uint64_t list_bytes, bool q80, int64_t n_embd) {
    // native_q8_0_mmvq_rows' widths: rows of at least 1024 values, on the int8 tensor cores
    const bool rows = n_embd >= 1024 && n_embd % 32 == 0 && kernels::native_mmvq_mma_available();
    return dflash2_head_mode(list_bytes, q80, rows, kernels::q80_screen_supported((int) n_embd));
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                                    Dflash2Weights wf, const Dflash2Scratch& s, const Dflash2HeadBuffers& head) {
    if (wf != Dflash2Weights::Bf16) {   // the rounded projections in place of their BF16, s.f32 in place of its BF16
        const wg::Format big = wg::Format::Nvfp4, small = wg::Format::Q8;
        const int64_t N = g.n_embd, K = N * (int64_t) c.targets.size();
        uint64_t bf = (uint64_t) N * K * 2, rounded = mat_bytes(small, N, K);
        const std::vector<Shape> sh = layer_shapes(c, N);
        for (size_t i = 0; i < sh.size(); ++i) {
            bf += (uint64_t) c.layers * sh[i].rows * sh[i].K * 2;
            rounded += (uint64_t) c.layers * mat_bytes(i < kBigMats ? big : small, sh[i].rows, sh[i].K);
        }
        bf += s.f32 / 2;
        section_bytes = section_bytes - std::min(section_bytes, bf) + rounded;
    }
    const uint64_t rings = (uint64_t) sessions * c.ring_bytes();
    return section_bytes + rings + s.total() + head.total() + kPlanMargin;
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g,
                          int sessions, Dflash2Weights wf, std::string& err) {
    if (!Dflash2Config::from_meta(meta, g, section.bytes, c_, err)) return false;
    vocab_ = vocab;
    const Json* tens = meta.get("dflash2")->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dflash2: meta.dflash2 has no tensor table"; return false; }
    n_embd_ = g.n_embd;
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int NT = (int) c_.targets.size();
    big_ = wf == Dflash2Weights::Nvfp4 ? wg::Format::Nvfp4 : wg::Format::Bf16;
    small_ = wf == Dflash2Weights::Nvfp4 ? wg::Format::Q8 : wg::Format::Bf16;
    const Dflash2Scratch sz = scratch(c_, N, wf);
    planned_ = plan_bytes(c_, g, sessions, section.bytes, wf, sz, Dflash2HeadBuffers{});
    // BF16: the section's bytes, as they are, to the device; rounded: each tensor on its own
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    bool ok = true;
    if (wf == Dflash2Weights::Bf16) {
        w_ = (uint8_t*) dev(section.bytes, ok);
        if (!ok || cudaMemcpy(w_, host.data(), section.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: the weights do not fit on the device";
            return false;
        }
    }
    auto find = [&](const std::string& name, int64_t elems, uint64_t& off) {
        if (!dflash2_span(tens->get(name), (uint64_t) elems * 2, section.bytes, off)) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size";
            return false;
        }
        return true;
    };
    auto bf = [&](const std::string& name, int64_t elems) -> const uint16_t* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        if (w_ != nullptr) return (const uint16_t*) (w_ + off);
        void* d = dev((size_t) elems * 2, ok);
        if (!ok || cudaMemcpy(d, host.data() + off, (size_t) elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: the weights do not fit on the device";
            return nullptr;
        }
        return (const uint16_t*) d;
    };
    // a projection in format f: BF16 as stored, else its Q8_0 (rounded here), as Q8 planes or rounded on to NVFP4 planes
    std::vector<uint8_t> q8h;
    void* q8d = nullptr;   // the Q8_0 blocks on the device while they convert
    struct Free {
        void*& p;
        ~Free() { if (p) cudaFree(p); }
    } free_q8d{q8d};
    auto mat = [&](wg::Format f, const std::string& name, int64_t rows, int64_t K) -> Mat {
        Mat m;
        uint64_t off = 0;
        if (!find(name, rows * K, off)) return m;
        if (f == wg::Format::Bf16) {
            m.w = (const uint8_t*) bf(name, rows * K);
            return m;
        }
        if (!dflash2_roundable(rows, K, wg::k_chunk(f), f == wg::Format::Nvfp4)) {
            err = "dflash2: " + name + " has a shape --dflash2-weights cannot round; use bf16";
            return m;
        }
        const uint64_t qb = q8_bytes(rows, K);
        if (q8d == nullptr) {   // sized for the largest projection
            if (cudaMalloc(&q8d, sz.staging) != cudaSuccess) {
                q8d = nullptr;
                (void) cudaGetLastError();
                ok = false;
            }
        }
        void* d = dev(mat_bytes(f, rows, K), ok);
        float* sc = f == wg::Format::Nvfp4 ? (float*) dev(16, ok) : nullptr;
        if (!ok) { err = "dflash2: the weights do not fit on the device"; return m; }
        q8h.resize(qb);
        quantize_bf16_q8_0((const uint16_t*) (host.data() + off), qb / 34 * 32, q8h.data());
        if (cudaMemcpy(q8d, q8h.data(), qb, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: rounding " + name + " failed on the device";
            return m;
        }
        if (f == wg::Format::Q8) wg::q8_planes(q8d, rows, K, d, nullptr);
        else kernels::nvfp4p::from_q8(q8d, rows, K, d, sc, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "dflash2: rounding " + name + " failed on the device";
            return m;
        }
        m.w = (const uint8_t*) d;
        m.scale = sc;
        return m;
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        uint64_t off = 0;
        if (!find(name, elems, off)) return nullptr;
        std::vector<float> v((size_t) elems);
        const uint16_t* src = (const uint16_t*) (host.data() + off);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(src[i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    const int groups = (int) (N / c_.conv_group);
    fc_ = mat(small_, "fc.weight", N, N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = bf("candidate_selector.hidden_projection.weight", (int64_t) c_.rank * N);
    {   // the codebooks: [vocab][rank] each, the vocabulary checked at bind
        const Json* t = tens->get("candidate_selector.predecessor_codebook");
        const Json* b = t ? t->get("bytes") : nullptr;
        sel_rows_ = b ? (int64_t) (b->u64() / 2 / (uint64_t) c_.rank) : 0;
        pred_ = bf("candidate_selector.predecessor_codebook", sel_rows_ * c_.rank);
        succ_ = bf("candidate_selector.successor_codebook", sel_rows_ * c_.rank);
    }
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        D.q = mat(big_, p + "self_attn.q_proj.weight", AQ, N);
        D.k = mat(big_, p + "self_attn.k_proj.weight", KV, N);
        D.v = mat(big_, p + "self_attn.v_proj.weight", KV, N);
        D.o = mat(big_, p + "self_attn.o_proj.weight", N, AQ);
        D.gate = mat(big_, p + "mlp.gate_proj.weight", c_.ff, N);
        D.up = mat(big_, p + "mlp.up_proj.weight", c_.ff, N);
        D.down = mat(big_, p + "mlp.down_proj.weight", N, c_.ff);
        D.conv_a = mat(small_, p + "attention_conv.kernel_projection.weight", 4LL * groups, N);
        D.conv_f = mat(small_, p + "mlp_conv.kernel_projection.weight", 4LL * groups, N);
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
    }
    if (!err.empty()) return false;
    host.clear();
    host.shrink_to_fit();
    if (q8d != nullptr) {
        cudaFree(q8d);
        q8d = nullptr;
    }
    // the rings: a window and a block past it, so a block's own cells never cover a position the window still reads
    cap_ = c_.ring_cells();
    rings_.assign((size_t) sessions, std::vector<Ring>((size_t) c_.layers));
    for (auto& rs : rings_) {
        auto* next = (uint16_t*) dev(c_.ring_bytes(), ok);
        if (!ok) break;
        for (Ring& ring : rs) {
            ring.k = next;
            ring.v = next + cap_ * KV;
            next += 2 * cap_ * KV;
        }
    }
    const int B = c_.block, R = kTapRows;
    for (Lane& ln : lane_) {
        ln.taps = (float*) dev(sz.taps, ok);
        ln.act = dev(sz.act, ok);
        ln.ctx = (float*) dev(sz.ctx, ok);
        ln.kb = (float*) dev(sz.kv, ok);
        ln.vb = (float*) dev(sz.kv, ok);
        ln.pos3 = (int32_t*) dev(sz.pos3, ok);
        if (ok && cudaHostAlloc((void**) &ln.h_pos, (size_t) kStages * R * 3 * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
    }
    act_ = lane_[0].act;
    if (big_ == wg::Format::Nvfp4) act_h_ = dev(sz.act_h, ok);
    kb_ = lane_[0].kb;
    vb_ = lane_[0].vb;
    xn_ = (float*) dev(sz.row, ok);
    // The anchor follows the position triples. Keep mask token IDs beyond the transfer.
    pos3_ = (int32_t*) dev(sz.pos3_block + sz.ids, ok);
    tok_ = pos3_ ? pos3_ + 3 * B : nullptr;
    if (ok && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    x_ = (float*) dev(sz.row, ok);
    bh_ = (float*) dev(sz.row, ok);
    dyn_ = (float*) dev(sz.dyn, ok);
    q_ = (float*) dev(sz.attn, ok);
    qo_ = (float*) dev(sz.attn, ok);
    ao_ = (float*) dev(sz.attn, ok);
    tmp_ = (float*) dev(sz.row, ok);
    g_ = (float*) dev(sz.ff, ok);
    u_ = (float*) dev(sz.ff, ok);
    h_ = (float*) dev(sz.ff, ok);
    att_cells_ = cap_ + 64;
    att_scr_ = (float*) dev(sz.att, ok);
    selh_ = (float*) dev(sz.selh, ok);
    mask_x_ = (float*) dev(sz.mask_x, ok);
    mask_x_set_ = false;
    pairs_ = (float*) dev(sz.pairs, ok);
    hq_ = dev(sz.hq, ok);
    lp_ = (float*) dev(sz.lp, ok);
    picks_ = (int32_t*) dev(sz.ids, ok);
    ids_ = (int32_t*) dev(2 * sz.ids, ok);
    conf_ = ids_ ? reinterpret_cast<float*>(ids_ + B) : nullptr;
    if (!ok || cudaHostAlloc((void**) &h_meta_, 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, 2 * B * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    h_conf_ = reinterpret_cast<float*>(h_ids_ + B);
    std::fill_n(h_meta_, 3 * B, 0);
    cudaMemset(picks_, 0, 64 * 4);
    for (Lane& ln : lane_) {
        ln.ws.partial = (float*) dev(sz.ws_partial * 4, ok);
        ln.ws.tickets = (int32_t*) dev(sz.ws_tickets * 4, ok);
        ln.ws.partial_floats = sz.ws_partial;
        ln.ws.tickets_n = sz.ws_tickets;
        if (ok) cudaMemset(ln.ws.tickets, 0, sz.ws_tickets * 4);
    }
    if (!ok) { err = "dflash2: out of device memory for its workspace"; return false; }
    // the block's input rows: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) B, c_.mask_id);
    cudaMemcpy(tok_, tk.data(), (size_t) B * 4, cudaMemcpyHostToDevice);
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    if (wf == Dflash2Weights::Nvfp4)
        basalt::log::info("basalt generate", "dflash2: projections rounded at load to NVFP4 (fc and convolutions Q8)");
    draft_exec_.assign((size_t) sessions, nullptr);
    draft_graph_disabled_ = false;
    loaded_ = true;
    return true;
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, int window, std::string& err) {
    clear_draft_graphs();
    if (head == nullptr || !head->loaded() || head->planes() || !kernels::native_mmvq_supported(head->type())) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    n_cols_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    const Dflash2HeadBuffers hb = Dflash2HeadBuffers::of(head->type(), n_vocab, n_embd_, B,
                                                         vocab_.empty() ? 0 : vocab_.size());
    const bool indexed = hb.index_bytes != 0;
    max_drafts_ = B - 1;
    adaptive_ = !indexed && c_.causal && rings_.size() == 1 && head->type() == 14 && B > 4 &&
                exp_flag("draft_auto") != 0;
    if (adaptive_) draft_exec_.resize(2 * rings_.size(), nullptr);
    if (indexed && c_.causal) {
        max_drafts_ = std::min(max_drafts_, window - 1);
        if (max_drafts_ > 3) {
            spans_.resize(rings_.size());
            draft_exec_.resize(2 * rings_.size(), nullptr);
        }
    }
    if (hb.map_bytes) {
        std::vector<int32_t> base;
        if (vocab_.empty()) {
            base.resize(di::prefix + di::suffix);
            std::iota(base.begin(), base.begin() + di::prefix, 0);
            std::iota(base.begin() + di::prefix, base.end(), (int32_t) n_vocab - di::suffix);
        } else if (!dflash2_read_list(vocab_, n_vocab, c_.top_k, base, err)) return false;
        n_base_ = (int64_t) base.size();
        n_cols_ = n_base_ + Dflash2CtxRows::kRows + (indexed ? di::extra_rows(max_drafts_) : 0);
        map_ = (int32_t*) dev((size_t) n_cols_ * 4, ok);
        if (indexed) {
            index_postings_ = (int32_t*) dev(di::postings * sizeof(int32_t), ok);
            index_owner_ = (int32_t*) dev((size_t) n_vocab * sizeof(int32_t), ok);
        }
        if (ok && cudaHostAlloc((void**) &h_stage_, Dflash2CtxRows::kRows * 4, cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok && cudaEventCreateWithFlags(&stage_done_, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (!ok) { (void) cudaGetLastError(); err = "dflash2: out of device memory for the draft vocabulary"; return false; }
        ctx_.resize(indexed ? rings_.size() : 1);
        for (auto& ctx : ctx_) ctx.reset(n_vocab, base.data(), n_base_);
        if (cudaMemcpy(map_, base.data(), (size_t) n_base_ * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(map_ + n_base_, 0xff, Dflash2CtxRows::kRows * 4) != cudaSuccess) {
            err = "dflash2: the draft vocabulary's map did not reach the device";
            return false;
        }
        if (indexed) {
            if (!di::build(head->weights(), (int) n_vocab, map_, (int) n_base_, index_postings_, index_owner_, nullptr) ||
                cudaDeviceSynchronize() != cudaSuccess) {
                err = "dflash2: Q8_0 candidate index construction failed";
                return false;
            }
            basalt::log::info("basalt dflash2", "Q8_0 index: %lld base + %lld context + up to %d retrieved, draft cap %d",
                              (long long) n_base_, (long long) Dflash2CtxRows::kRows, di::extra_rows(max_drafts_), max_drafts_);
        } else {
            basalt::log::info("basalt dflash2", "draft head over %lld listed tokens and %lld context rows",
                              (long long) n_base_, (long long) Dflash2CtxRows::kRows);
        }
    }
    if (hb.screened) {   // screened through a 2-bit copy
        screen_ = dev(hb.rows, ok);
        screen_scr_ = dev(hb.scratch, ok);
        if (!ok) { err = "dflash2: out of device memory for the head's 2-bit copy"; return false; }
        kernels::q80_screen_pack(head->weights(), (int) n_embd_, n_vocab, screen_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: the head's 2-bit copy failed"; return false; }
        log_held(hb);
        return true;
    }
    logits_ = (float*) dev((size_t) B * n_cols_ * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_cols_) * 4, ok);
    if (!ok || cudaGetLastError() != cudaSuccess) { err = "dflash2: out of device memory for the head's rows"; return false; }
    log_held(hb);
    return true;
}

void Dflash2Drafter::note_prompt(int sess, const int32_t* ids, int64_t n) {
    if (map_ == nullptr || ids == nullptr) return;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    ctx_[index_postings_ ? (size_t) sess : 0].note_prompt(ids, n);
    if (!spans_.empty()) spans_[(size_t) sess] = {};
}

// the anchor's row, then the rows noted since the last upload into the map, ahead of the draft on `s`
bool Dflash2Drafter::ctx_send(int sess, int32_t anchor, cudaStream_t s, std::string& err) {
    const int slot = index_postings_ ? sess : 0;
    auto& ctx = ctx_[(size_t) slot];
    if (stage_pending_) {   // the last upload's copies read the staging until the stream passes its event
        if (cudaEventSynchronize(stage_done_) != cudaSuccess) { err = "dflash2: the context rows' upload failed"; return false; }
        stage_pending_ = false;
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        ctx_[(size_t) staged_slot_].released();
    }
    Dflash2CtxRows::Upload u;
    {
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        ctx.note(anchor);
        u = ctx.stage(h_stage_, slot != staged_slot_);
        if (u.spans == 0 && ctx.busy()) { err = "dflash2: the context rows' staging is lost"; return false; }
    }
    if (u.spans == 0) return true;
    bool ok = true;
    for (int k = 0; k < u.spans; ++k)
        ok = ok && cudaMemcpyAsync(map_ + n_base_ + u.first[k], h_stage_ + u.first[k], (size_t) u.n[k] * 4,
                                   cudaMemcpyHostToDevice, s) == cudaSuccess;
    if (!ok || cudaEventRecord(stage_done_, s) != cudaSuccess) {
        // a queued copy may still read the staging: it is free again only once the stream has drained
        (void) cudaGetLastError();
        if (cudaStreamSynchronize(s) == cudaSuccess) {
            const std::lock_guard<std::mutex> lock(ctx_mu_);
            ctx.released();
            staged_slot_ = -1;
        }
        err = "dflash2: the context rows' upload failed";
        return false;
    }
    stage_pending_ = true;
    const std::lock_guard<std::mutex> lock(ctx_mu_);
    staged_slot_ = slot;
    ctx.sent(u);
    return true;
}

void Dflash2Drafter::log_held(const Dflash2HeadBuffers& head) const {
    basalt::log::info("basalt generate", "dflash2: %.1f MiB on the device, %.1f MiB planned", (double) held_ / 1048576.0,
                      (double) (planned_ + head.total()) / 1048576.0);
}

void Dflash2Drafter::gemm(const uint16_t* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    Mat m[wg::kMaxMatrices];
    for (int i = 0; i < n; ++i) m[i].w = (const uint8_t*) w[i];
    gemm(wg::Format::Bf16, m, rows, y, n, K, act, T, ws, s);
}

void Dflash2Drafter::gemm(wg::Format fmt, const Mat* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s) const {
    wg::Call cl;
    cl.fmt = fmt;
    cl.K = K;
    cl.n = n;
    for (int i = 0; i < n; ++i) cl.m[i] = {w[i].w, rows[i], w[i].scale, y[i], rows[i]};
    wg::gemm(cl, act, T, ws, s);
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > kTapRows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const Mat w[1] = {fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(small_, w, r, y, 1, K, ln.act, n, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Mat w[2] = {D.k, D.v};
        const int64_t r[2] = {KV, KV};
        float* y[2] = {ln.kb, ln.vb};
        gemm(big_, w, r, y, 2, N, ln.act, n, ln.ws, s);
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(nullptr, ln.kb, ln.vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k,
                                 rg.v, pos, s, c_.head_dim, false, cap_);
    }
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > kTapRows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * kTapRows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s);
    wg::pack(ln.taps, K, K, T, ln.act, s);
    {
        const Mat w[1] = {fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(small_, w, r, y, 1, K, ln.act, T, ln.ws, s);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const Mat w[2] = {D.k, D.v};
        const int64_t r[2] = {KV, KV};
        float* y[2] = {ln.kb, ln.vb};
        gemm(big_, w, r, y, 2, N, ln.act, T, ln.ws, s);
        for (int i = 0; i < count; ++i) {
            if (n[i] <= 0) continue;
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) row0[i] * KV, ln.vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                     c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, c_.n_kv, nullptr, rg.k, rg.v,
                                     pos[i], s, c_.head_dim, false, cap_);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err, bool shortened) {
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int D1 = adaptive_ && shortened ? 3 : spans_.empty() ? max_drafts_ : spans_[(size_t) sess].next(max_drafts_);
    const int B = D1 + 1;
    const int cols = (int) n_cols_ - (index_postings_ ? di::extra_rows(max_drafts_ - D1) : 0);
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    h_meta_[3 * c_.block] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[3 * t] = h_meta_[3 * t + 1] = h_meta_[3 * t + 2] = (int32_t) (pos + t);
    if (!mask_x_set_) {   // the mask rows once (tok_[1 ..] hold the mask token): a draft gathers only its anchor
        native_embed()->gather_dev(tok_ + 1, max_drafts_, mask_x_, s);
        mask_x_set_ = true;
    }
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (map_ != nullptr && !ctx_send(sess, anchor, s, err)) return false;

    auto record_body = [&](bool captured) -> bool {
        cudaMemcpyAsync(pos3_, h_meta_, (size_t) (3 * c_.block + 1) * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s);
        native_embed()->gather_dev(tok_, 1, x_, s);
        kernels::WindowSegs segs;
        segs.n = 1;
        segs.row0[1] = B;
        kernels::RopeSpec rope;
        rope.rot = c_.head_dim;
        rope.theta = c_.theta;
        for (int l = 0; l < c_.layers; ++l) {
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            // attention, between the convolution's two halves
            wg::norm_pack(x_, D.attn_norm, c_.eps, N, B, act_, xn_, s);
            {
                const Mat w[1] = {D.conv_a};
                const int64_t r[1] = {4LL * groups};
                float* y[1] = {dyn_};
                gemm(small_, w, r, y, 1, N, act_, B, lane_[0].ws, s);
            }
            kernels::dyn_conv2(xn_, dyn_, 4LL * groups, D.base_a, bh_, B, N, c_.conv_group, s, &segs);
            wg::pack(bh_, N, N, B, act_, s);
            {
                const Mat w[3] = {D.q, D.k, D.v};
                const int64_t r[3] = {AQ, KV, KV};
                float* y[3] = {q_, kb_, vb_};
                gemm(big_, w, r, y, 3, N, act_, B, lane_[0].ws, s);
            }
            kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3_, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                     captured ? 0 : pos, s, c_.head_dim, false, cap_, captured ? pos3_ : nullptr);
            kernels::GqaWindowSeg gs;
            gs.k_cache = rg.k;
            gs.v_cache = rg.v;
            gs.pos0 = captured ? 0 : pos;
            gs.T = B;
            gs.hi = captured ? B : pos + B;
            gs.window = c_.window;
            gs.cap = cap_;
            gs.pos_dev = captured ? pos3_ : nullptr;
            gs.causal = c_.causal;
            gs.min_pos = 0;
            kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, ao_, s, true);
            wg::pack(ao_, AQ, AQ, B, act_, s);
            {
                const Mat w[1] = {D.o};
                const int64_t r[1] = {N};
                float* y[1] = {tmp_};
                gemm(big_, w, r, y, 1, AQ, act_, B, lane_[0].ws, s);
            }
            kernels::dyn_conv2(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_a + 2 * N, bh_, B, N, c_.conv_group, s, &segs);
            kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);
            // the MLP, likewise
            wg::norm_pack(x_, D.post_norm, c_.eps, N, B, act_, xn_, s);
            {
                const Mat w[1] = {D.conv_f};
                const int64_t r[1] = {4LL * groups};
                float* y[1] = {dyn_};
                gemm(small_, w, r, y, 1, N, act_, B, lane_[0].ws, s);
            }
            kernels::dyn_conv2(xn_, dyn_, 4LL * groups, D.base_f, bh_, B, N, c_.conv_group, s, &segs);
            wg::pack(bh_, N, N, B, act_, s);
            const void* act_down = act_;
            if (big_ == wg::Format::Nvfp4) {   // the pair's epilogue writes h as down's bf16 rows
                wg::Call cl;
                cl.fmt = big_;
                cl.K = N;
                cl.n = 2;
                cl.epi = wg::Epilogue::SwiGLU;
                cl.m[0] = {D.gate.w, c_.ff, D.gate.scale, nullptr, c_.ff};
                cl.m[1] = {D.up.w, c_.ff, D.up.scale, nullptr, c_.ff};
                cl.act_out = act_h_;
                wg::gemm(cl, act_, B, lane_[0].ws, s);
                act_down = act_h_;
            } else {
                const Mat w[2] = {D.gate, D.up};
                const int64_t r[2] = {c_.ff, c_.ff};
                float* y[2] = {g_, u_};
                gemm(big_, w, r, y, 2, N, act_, B, lane_[0].ws, s);
                kernels::swiglu_scaled(g_, u_, nullptr, nullptr, h_, B, c_.ff, c_.ff, s);
                wg::pack(h_, c_.ff, c_.ff, B, act_, s);
            }
            {
                const Mat w[1] = {D.down};
                const int64_t r[1] = {N};
                float* y[1] = {tmp_};
                gemm(big_, w, r, y, 1, c_.ff, act_down, B, lane_[0].ws, s);
            }
            kernels::dyn_conv2(tmp_, dyn_ + 2 * groups, 4LL * groups, D.base_f + 2 * N, bh_, B, N, c_.conv_group, s, &segs);
            kernels::add_scaled(x_, bh_, nullptr, (int64_t) B * N, s);
        }
        // rows 1 .. B - 1: the head's candidates, the selector's projection, one path through them
        wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
        // MMVQ may read IDs before waiting on its immediate PDL predecessor (quantize).
        if (index_postings_ && !di::query(xn_, D1, index_postings_, index_owner_, (int) n_vocab_,
                                          map_ + n_base_, (int) Dflash2CtxRows::kRows, s)) {
            err = "dflash2: Q8_0 candidate index query failed";
            return false;
        }
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        if (map_ != nullptr) {
            if (!kernels::native_q8_0_mmvq_rows(head_->weights(), map_, hq_, logits_, (int) N, cols, D1, s)) {
                err = "dflash2: the draft head's rows did not launch";
                return false;
            }
            kernels::row_logprobs(logits_, D1, cols, picks_, c_.top_k, lp_, lp_scr_, s, map_);
        } else if (screen_ != nullptr) {
            kernels::q80_screen_topk(screen_, head_->weights(), hq_, (int) N, n_vocab_, D1, c_.top_k, screen_scr_, lp_,
                                     kernels::kLogprobStride, s);
        } else {
            // The same exact projection as verification, without the verifier's approximate screen.
            if (head_->type() == 14 && kernels::q6k_head_preferred((int) N, D1))
                kernels::q6k_head_mmvq(head_->weights(), hq_, logits_, (int) N, (int) n_vocab_, D1, s);
            else if (head_->type() == 13 && D1 >= 3 && kernels::q5k_head_supported((int) N, D1))
                kernels::q5k_head_mmvq(head_->weights(), hq_, logits_, (int) N, (int) n_vocab_, D1, s);
            else
                kernels::native_mmvq(head_->type(), head_->weights(), hq_, logits_, (int) N, (int) n_vocab_, D1, s);
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
        }
        {
            const uint16_t* w[1] = {sel_h_};
            const int64_t r[1] = {c_.rank};
            float* y[1] = {selh_};
            gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
        }
        kernels::CandidateDraw draw;
        kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, draw, s,
                                nullptr, nullptr, pairs_);
        cudaMemcpyAsync(h_ids_, ids_, (size_t) (c_.block + D1) * 4, cudaMemcpyDeviceToHost, s);
        return true;
    };

    static const bool use_graph = exp_flag("dflash2_graph", 1) != 0;
    bool launched = false;
    if (use_graph && !draft_graph_disabled_) {
        const size_t key = (size_t) sess + (D1 < max_drafts_ ? rings_.size() : 0);
        cudaGraphExec_t& ex = draft_exec_[key];
        if (ex == nullptr) {
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                cudaGraph_t graph = nullptr;
                const bool body_ok = record_body(true);
                const cudaError_t ce = cudaStreamEndCapture(s, &graph);
                if (body_ok && ce == cudaSuccess && graph != nullptr) {
                    if (cudaGraphInstantiate(&ex, graph, 0) == cudaSuccess) {
                        cudaGraphUpload(ex, s);
                    } else {
                        ex = nullptr;
                    }
                }
                if (graph != nullptr) cudaGraphDestroy(graph);
                if (ex == nullptr) {
                    basalt::log::warn("basalt dflash2", "draft CUDA graph capture failed (%s); falling back to stream launch",
                                      err.empty() ? cudaGetErrorString(cudaGetLastError()) : err.c_str());
                    err.clear();
                    (void) cudaGetLastError();
                    draft_graph_disabled_ = true;
                }
            } else {
                (void) cudaGetLastError();
                draft_graph_disabled_ = true;
            }
        }
        if (ex != nullptr) {
            if (cudaGraphLaunch(ex, s) != cudaSuccess) {
                err = "dflash2: graph launch failed";
                return false;
            }
            launched = true;
        }
    }
    if (!launched) {
        if (!record_body(false)) return false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    short_rounds += D1 < max_drafts_;
    last_drafts_ = D1;
    return true;
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
    const int n = std::min(last_drafts_, max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    return n;
}

}  // namespace basalt::core
