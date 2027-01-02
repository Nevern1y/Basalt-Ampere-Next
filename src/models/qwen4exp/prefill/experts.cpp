#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::execute() {
#if BASALT_CUDA_CC >= 80 && BASALT_CUDA_CC < 100
    if (fp4_l && !fp4_fused_l && !ppc && guess_for != l + 1 && fused::built() && chunk.layer_resident(l) && resident_fp4())
        return finish();
#endif
    if (fused_l) {
        if (!fused()) return false;
    } else if (fp4_fused_l) {
        if (!fp4_fused()) return false;
    } else if (mx8_flat_l) {
        if (!mx8_flat()) return false;
    } else {
        Group group(*this);
        if (!group.execute()) {
            if (cpu_fut.valid()) (void) cpu_fut.get();
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            return false;
        }
    }
    return finish();
}

#if BASALT_CUDA_CC >= 80 && BASALT_CUDA_CC < 100
// All weights are local. No submission or change to workspace contents until
// we know this layout holds the quantized activations, FP16 intermediate, and both device tables.
bool Prefill::Run::Chunk::Experts::resident_fp4() {
    const int E = (int) g.n_expert;
    const int64_t rows = T * K;
    const auto& f = lay.fmt[(size_t) l];
    const auto& mp = mmq_plan();
    if (E < 1 || E > fp4::ResidentBlobs::capacity || mmq_ut != mmq_gt ||
        N % 128 || FF % 64 ||
        fused::group_bytes(rows, E) > MMQ_GROUP * mp.gu_max ||
        E * sizeof(unsigned long long) > MMQ_GROUP * mp.d_max) return false;
    // Per-row symmetric int8 activations + scales for gate/up and down live in m.GU (m.hidden_bytes)
    // in sequence; the intermediate FP16 H rows live in m.Dm while gate/up and quantize_f16 run,
    // before down writes the FP32 output into m.Dm.
    const size_t a4x_b = al256(fp4::token_bytes(T, N));
    const size_t gsx_b = al256(size_t(T) * sizeof(float));
    const size_t a4h_b = al256(fp4::a4_bytes(rows, FF, E));
    const size_t gsh_b = al256(size_t(rows) * sizeof(float));
    const size_t dm_cap_f = dm_floats((size_t) m.T, fp4_fused_layout((size_t) m.T, m.src != nullptr));
    if (std::max(a4x_b + gsx_b, a4h_b + gsh_b) > m.hidden_bytes ||
        size_t(rows) * N > dm_cap_f ||
        size_t(rows) * FF * sizeof(uint16_t) > dm_cap_f * sizeof(float)) return false;

    fp4::ResidentBlobs table;
    for (int e = 0; e < E; ++e)
        table.ptr[e] = m.cache->device_slot(m.host_res[l * E + e]);
    // The GPU sort writes slot[token,k] and src[sorted row] as inverse maps.
    // The combine below continues to sum in the router's original top-k order.
    fused::group(m.ids, rows, (int) K, E, m.grp_gu, m.slot_dev, m.src_dev, m.cs);
    const auto* off = reinterpret_cast<const int32_t*>(m.grp_gu) + E;
    auto* blobs = reinterpret_cast<unsigned long long*>(m.grp_d);
    fp4::plan_resident(off, E, m.bounds_dev, table, blobs, m.cs);

    auto* x_i8 = reinterpret_cast<uint8_t*>(m.GU);
    auto* x_gs = reinterpret_cast<float*>(x_i8 + a4x_b);
    if (m.mixed32_ok) fp4::quantize_tokens(m.mixed, T, N, N, x_i8, x_gs, m.cs);
    else fp4::quantize_tokens_f16(m.mixed_h, T, N, N, x_i8, x_gs, m.cs);

    auto* h16 = reinterpret_cast<uint16_t*>(m.Dm);
    fp4::Product gu;
    gu.blobs = blobs;
    gu.n = E;
    gu.bounds = off;
    gu.blk_off = m.bounds_dev;
    gu.blocks = fp4::max_blocks(rows, E);
    gu.w_rows = 2 * FF;
    gu.w_cols = N;
    gu.ids = m.src_dev;
    gu.tokens = T;
    gu.a4 = x_i8;
    gu.gs = x_gs;
    gu.swiglu = true;
    gu.tail_off = f.bytes - f.tail;
    gu.dst_f16 = h16;
    gu.ld_dst = FF;
    fp4::run(gu, m.cs);

    auto* h_i8 = reinterpret_cast<uint8_t*>(m.GU);
    auto* h_gs = reinterpret_cast<float*>(h_i8 + a4h_b);
    fp4::quantize_f16(h16, off, nullptr, E, h_i8, h_gs, FF, FF, rows, m.cs);

    fp4::Product dn;
    dn.blobs = blobs;
    dn.n = E;
    dn.bounds = off;
    dn.blk_off = gu.blk_off;
    dn.blocks = gu.blocks;
    dn.w_off = f.down_off;
    dn.w_rows = N;
    dn.w_cols = FF;
    dn.a4 = h_i8;
    dn.gs = h_gs;
    dn.dst = m.Dm;
    dn.ld_dst = N;
    fp4::run(dn, m.cs);
    owner.stats_.experts_resident += E;
    if (l == LB && T >= 4096)
        basalt::log::info("basalt", "resident NVFP4: GPU routing, %d experts, %lld tokens, int8 gate/up + down", E, (long long) T);
    return true;
}
#endif

bool Prefill::Run::Chunk::Experts::Group::execute() {
    if (!group()) return false;
    if (!cpu_start()) return false;
    if (!prepare_products()) return false;
    if (!peer_experts()) return false;   // enqueue the peer's share before the primary's own experts
    if (!start_staging()) return false;
    return walk();
}

// one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
// expert) is released once the blob is read
bool Prefill::Run::Chunk::Experts::Group::compute(size_t j, const uint8_t* blob_dev, int slot) {
    core::progress_beat();   // a layer is its experts: one landing is progress, so a drive-bound layer is not a stall
    if (blob_dev == nullptr && slot < 0) {   // a resolved expert with no place: the streamed walk refuses with these words
        err = "prefill: an expert is neither resident, streamed nor on the peer";
        return false;
    }
    if (mx8_l) return compute_mx8(j, blob_dev, slot);
    if (fp4_l) return compute_fp4(j, blob_dev, slot);
    if (use_mmq) return compute_mmq(j, blob_dev, slot);
    return compute_fp16(j, blob_dev, slot);
}

}  // namespace basalt::prefill
