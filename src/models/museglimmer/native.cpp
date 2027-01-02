// Native GGUF projections share the engine's Q8_1 activation and matrix-vector paths.
#include "models/museglimmer/model.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/core/device_copy.hpp"

#include <cstring>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

bool MuseGlimmerModel::open_token_rows(std::string& err) {
    const auto* t = pack_.find("token_embd.weight");
    const auto& g = geo();
    const auto path = pack_.file.range(t->section).path;
    platform::MapOptions opt;
    opt.offset = t->offset;
    opt.bytes = t->bytes;
    opt.shared = true;
    auto mapping = platform::MappedFile::open_ro(path, &err, opt);
    if (!mapping) return false;
    token_map_ = std::move(*mapping);
    const size_t row = sizeof(uint16_t) * g.n_embd;
    const size_t bytes = row * prompt_chunk(g);
    token_input_ = static_cast<uint16_t*>(device_buf(bytes));
    if (!token_input_) {
        err = "cannot allocate the EXL3 token input";
        return false;
    }
    for (auto& stage : token_stages_) {
        if (cudaHostAlloc(reinterpret_cast<void**>(&stage.pinned), bytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the EXL3 token staging buffer";
            return false;
        }
        host_bufs_.push_back(stage.pinned);
        if (cudaEventCreateWithFlags(&stage.copied, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the EXL3 input event";
            return false;
        }
    }
    if (flags_.draft && g.draft.layers > 0) {
        draft_input_ = static_cast<uint16_t*>(device_buf(row * kRows));
        const auto* mask = token_map_.data() + row * g.draft.mask_id;
        auto* tmp = token_stages_[0].pinned;
        for (int i = 0; i < kRows; ++i) std::memcpy(tmp + i * g.n_embd, mask, row);
        if (!draft_input_ || core::device_copy(draft_input_, tmp, row * kRows, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot prepare the EXL3 draft mask";
            return false;
        }
    }
    embd_.K = g.n_embd;
    embd_.rows = g.n_vocab;
    embd_.type = 30;
    return true;
}

void MuseGlimmerModel::stage_token_rows(const int32_t* ids, int rows, cudaStream_t st, bool draft) const {
    if (!ids || rows < 1 || rows > (draft ? kRows : prompt_chunk(geo())) || (draft && !draft_input_))
        throw std::invalid_argument("invalid EXL3 token batch");
    const auto& buf = token_stages_[next_token_stage_++ % kTokenSlots];
    if (cudaEventSynchronize(buf.copied) != cudaSuccess)
        throw std::runtime_error("cannot reuse EXL3 input buffer");
    const size_t stride = geo().n_embd;
    const int n = draft ? 1 : rows;
    for (int i = 0; i < n; ++i) {
        uint16_t* dst = buf.pinned + i * stride;
        if (ids[i] >= 0 && ids[i] < geo().n_vocab)
            std::memcpy(dst, token_map_.data() + size_t(ids[i]) * stride * 2, stride * 2);
        else std::memset(dst, 0, stride * 2);
    }
    if (cudaMemcpyAsync(draft ? draft_input_ : token_input_, buf.pinned, n * stride * 2,
                        cudaMemcpyHostToDevice, st) != cudaSuccess || cudaEventRecord(buf.copied, st) != cudaSuccess) {
        cudaStreamSynchronize(st);
        throw std::runtime_error("cannot upload EXL3 token rows");
    }
}

void MuseGlimmerModel::token_rows(int rows, float* out, cudaStream_t st, bool norm, bool draft) const {
    bk::to_f32(draft ? draft_input_ : token_input_, out, rows * geo().n_embd, st);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, geo().n_embd, geo().rms_eps, st);
}

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm) {
    if (!m.native()) return embed_rows(m.w, m.scale, m.rows, ids, rows, (int) m.K, eps, out, st, norm);
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), ids, rows, m.K, out, st);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

namespace {
const void* pack(const void* act, int64_t K, int rows, float* tmp, cudaStream_t st) {
    bk::to_f32(static_cast<const uint16_t*>(act), tmp, K * rows, st);
    void* q = tmp + K * rows;
    bk::quantize_q8_1_rows(tmp, rows, K, q, st);
    return q;
}

void product(const Mat& m, const void* q, float* y, int rows, cudaStream_t st) {
    if (bk::native_mmvq_supported(m.type))
        bk::native_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    else
        bk::iq_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    if (m.gguf_scale != 1.0f) bk::scale_inplace(y, m.rows * rows, m.gguf_scale, st);
}
}  // namespace

void native_product(const Mat& m, const void* act, float* y, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st) {
    if (m.exl3())
        return exl3_dense(m.type, m.w, act, true, y, (int) m.rows, rows, (int) m.K, (int) m.rows, ws.partial, st, 1.f, 0.f, m.resident);
    if (atx::supported(m.type))
        return atx::product(m.type, m.w, act, true, (int) m.K, (int) m.rows, rows, y, (int) m.rows, m.rotary_rows, ws.partial, st, m.activations);
    product(m, pack(act, m.K, rows, ws.partial, st), y, rows, st);
}

void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const bk::wgemm::Workspace& ws, cudaStream_t st) {
    float* g = ws.partial;
    float* u = g + gate.rows * rows;
    auto scratch = ws;
    scratch.partial = u + gate.rows * rows;
    if (gate.exl3()) {
        if (bf16 && rows <= kRows)
            return exl3_swiglu({gate.type, gate.w}, {up.type, up.w}, act, bf16, rows, (int) gate.K, (int) gate.rows, g, st);
        native_product(gate, act, g, rows, scratch, st);
        native_product(up, act, u, rows, scratch, st);
    } else if (atx::supported(gate.type) && atx::supported(up.type)) {
        const auto x = atx::rotate_input(act, true, (int) gate.K, rows, scratch.partial, st, gate.activations);
        atx::product_rotated(gate.type, gate.w, x, (int) gate.rows, g, (int) gate.rows, gate.rotary_rows, st);
        atx::product_rotated(up.type, up.w, x, (int) up.rows, u, (int) up.rows, up.rotary_rows, st);
    } else if (atx::supported(gate.type) || atx::supported(up.type)) {
        native_product(gate, act, g, rows, scratch, st);
        native_product(up, act, u, rows, scratch, st);
    } else {
        const void* q = pack(act, gate.K, rows, scratch.partial, st);
        product(gate, q, g, rows, st);
        product(up, q, u, rows, st);
    }
    if (bf16) bk::swiglu_bf16(g, u, bf16, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(g, u, nullptr, nullptr, y, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
