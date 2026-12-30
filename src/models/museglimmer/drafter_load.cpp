// DFlash: unchanged NVFP4 projections and BF16 convolutions, exact FP32 norms and base kernels.
// Sparse selector rows may be read directly from a mapped table on a single card.
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstring>

namespace basalt::models::museglimmer {
namespace {
constexpr int kTypeQ4_0 = 2;
constexpr int kTypeBF16 = 30;
}  // namespace

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_of(*t), raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) fixed_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* host = nullptr;
    const auto* p = static_cast<const uint16_t*>(load_table(*t, reads, file, host, err));
    if (p && host) host_selector_bytes_ += t->bytes;
    return p;
}

const void* MuseGlimmerModel::selector_table(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                             bool& is_q4, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->shape.size() != 2 || (int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows) {
        err = name + (t ? " has invalid selector shape" : " is missing");
        return nullptr;
    }
    if (t->type == kTypeBF16 && t->bytes == (uint64_t) rows * cols * 2) {
        is_q4 = false;
    } else if (t->type == kTypeQ4_0 && (cols % 32) == 0 && t->bytes == (uint64_t) rows * (uint64_t) (cols / 32) * 18ull) {
        is_q4 = true;
    } else {
        err = name + " must be BF16 or Q4_0 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]";
        return nullptr;
    }
    void* host = nullptr;
    const void* p = load_table(*t, reads, file, host, err);
    if (p && host) host_selector_bytes_ += t->bytes;
    return p;
}

bool MuseGlimmerModel::load_conv(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                 const uint16_t*& bf16, const uint8_t*& s4, std::string& err) {
    bf16 = nullptr;
    s4 = nullptr;
    const TensorRef* t = pack_.find(name);
    if (!t || t->shape.size() != 2 || (int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows) {
        err = name + (t ? " has invalid convolution projection shape" : " is missing");
        return false;
    }
    if (atx::is_s4g64(t->type)) {
        if (t->bytes != atx::s4g64_bytes(rows, cols)) {
            err = name + ": invalid S4G64 byte count";
            return false;
        }
        void* host = nullptr;
        s4 = static_cast<const uint8_t*>(load_table(*t, reads, file, host, err));
        return s4 != nullptr;
    }
    bf16 = bf16_as_stored(name, rows, cols, reads, file, err);
    return bf16 != nullptr;
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    for (int j = 0; j < kTaps; ++j)
        if (!mat("dflash.fc." + std::to_string(j), E, E, reads, file, w->fc[j], err)) return false;
    bool pred_q4 = false, succ_q4 = false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !(w->sel_h = bf16_as_stored("dflash.selector.hidden.weight", d.rank, E, reads, file, err)) ||
        !(w->pred = selector_table("dflash.selector.pred", g.n_vocab, d.rank, reads, file, pred_q4, err)) ||
        !(w->succ = selector_table("dflash.selector.succ", g.n_vocab, d.rank, reads, file, succ_q4, err)))
        return false;
    if (pred_q4 != succ_q4) {
        err = "dflash.selector.pred and dflash.selector.succ must have the same storage format";
        return false;
    }
    w->q4_selector = pred_q4;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (!mat(b + "attn_q", qd, E, reads, file, L.q, err) || !mat(b + "attn_k", kd, E, reads, file, L.k, err) ||
            !mat(b + "attn_v", kd, E, reads, file, L.v, err) || !mat(b + "attn_output", E, qd, reads, file, L.o, err) ||
            !proj_mat(b + "ffn_gate", d.n_ff, E, reads, file, L.gate, L.stq_gate, err) ||
            !proj_mat(b + "ffn_up", d.n_ff, E, reads, file, L.up, L.stq_up, err) ||
            !proj_mat(b + "ffn_down", E, d.n_ff, reads, file, L.down, L.stq_down, err))
            return false;
        const bool g_stq = L.stq_gate.present(), u_stq = L.stq_up.present(), d_stq = L.stq_down.present();
        if (g_stq != u_stq || g_stq != d_stq) {
            err = b + "ffn: mixed STQ_PAIR1 and non-STQ within one drafter layer's MLP is not supported";
            return false;
        }
        w->has_stq |= g_stq;
        if (!load_conv(b + "attn_conv.weight", dyn, E, reads, file, L.conv_a, L.conv_a_s4, err) ||
            !load_conv(b + "ffn_conv.weight", dyn, E, reads, file, L.conv_f, L.conv_f_s4, err) ||
            !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
            !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
            !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
            return false;
    }
    w->bytes = weight_bytes_ - before;
    basalt::log::info("basalt museglimmer", "drafter: DFlash 2%s, %d layers, blocks of %d, %.2f GiB on the card, %.2f MiB mapped selector%s",
                      d.atx ? " ATX" : "", d.layers, d.block, (double) w->bytes / (double) (1ull << 30),
                      (double) host_selector_bytes_ / (double) (1ull << 20), w->q4_selector ? " (Q4_0)" : "");
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
