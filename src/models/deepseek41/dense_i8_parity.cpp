// src/models/deepseek41/dense_i8_parity.cpp - the int8 tensor-core dense projections (prefill/dense_i8.cu) against
// MMQ and a double-precision CPU reference at the real attention projection geometries: one Q8_0 weight and one
// q8_1 activation buffer through both kernels - bit for bit between them, both within fp32 rounding of the CPU
// product of the dequantized operands - and the same token independent of the batch width. The grouped
// (block-diagonal attn_output_a) coverage and frozen hashes are a follow-up.
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/prefill/dense_i8.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/kernels/test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace dstest;
using namespace basalt::models::deepseek41;
namespace di8 = basalt::prefill::dense_i8;
namespace mmq = basalt::prefill::mmq;

constexpr int kQ8 = 8;   // ggml's Q8_0: 32 values, an fp16 scale and their int8

// The host Q8_0 of a weight, as the pack carries it.
std::vector<uint8_t> q8_0(const std::vector<float>& w) {
    std::vector<uint8_t> out(w.size() / 32 * 34);
    for (size_t i = 0; i < w.size() / 32; ++i) {
        float top = 0;
        for (int j = 0; j < 32; ++j) top = std::max(top, std::fabs(w[i * 32 + j]));
        const __half d = __float2half(top / 127.f);
        std::memcpy(&out[i * 34], &d, 2);
        for (int j = 0; j < 32; ++j)
            out[i * 34 + 2 + j] = (uint8_t) (int8_t) std::clamp(std::lround(w[i * 32 + j] / __half2float(d)), -127l, 127l);
    }
    return out;
}

struct Shape { const char* name; int n; int k; };   // the weight's [n][k], as attn_batch.cpp multiplies it

int run() {
    Verdict v;
    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st), "stream");
    mmq::Context ctx;
    // the DS4.1 dense attention projections (attn_kv, attn_q_a, attn_q_b, attn_output_b)
    const Shape shapes[] = {
        {"attn_kv", kLatent, kAttnEmbd},
        {"attn_q_a", kAttnQRank, kAttnEmbd},
        {"attn_q_b", kAttnHeads * kAttnHeadDim, kAttnQRank},
        {"attn_output_b", kAttnEmbd, kAttnGroups * kAttnOutRank},
    };
    bool any_i8 = false;
    for (const Shape& sh : shapes) {
        const int N = sh.n, K = sh.k;
        if (!mmq::fits(kQ8, N)) {
            std::printf("%-14s: MMQ has no tile for %d rows, the shape is skipped\n", sh.name, N);
            continue;
        }
        const auto w = randn((size_t) N * K, 700 + N, 1.f);
        const std::vector<uint8_t> wb = q8_0(w);
        const size_t past = mmq::read_past_bytes(kQ8, K);   // MMQ reads the last row on to a 256 multiple
        std::vector<uint8_t> wbuf(wb.size() + past, 0);
        std::copy(wb.begin(), wb.end(), wbuf.begin());
        Dev<uint8_t> dw(wbuf);
        std::vector<double> wdeq((size_t) N * K);          // the reference's weights: the blocks dequantized
        for (size_t b = 0; b < wb.size() / 34; ++b) {
            __half d;
            std::memcpy(&d, &wb[b * 34], 2);
            const double s = __half2float(d);
            for (int j = 0; j < 32; ++j) wdeq[b * 32 + j] = s * (int8_t) wb[b * 34 + 2 + j];
        }
        // one row, a partial BC tile (rows 128..129 ride the second tile) and, where the CPU reference stays
        // quick, a full one; the same seed: row 0 is the same token at every width
        std::vector<int> ms = {1, 130};
        if ((int64_t) N * K <= (int64_t) 4 << 20) ms.push_back(512);
        std::vector<float> row0_mmq, row0_i8;
        for (const int M : ms) {
            const auto x = randn((size_t) M * K, 900, 1.f);
            Dev<float> dx(x);
            Dev<uint8_t> dxq(mmq::q8_bytes(M, K));
            mmq::quantize(dx.p, nullptr, dxq.p, kQ8, K, K, M, st);
            const std::vector<int32_t> bounds = {0, M};
            std::vector<int32_t> ident(M);
            for (int i = 0; i < M; ++i) ident[i] = i;
            Dev<int32_t> db(bounds), di(ident);
            Dev<float> ym((size_t) N * M), y8((size_t) N * M);
            mmq::Product p;
            p.w = dw.p; p.type = kQ8; p.w_rows = N; p.w_cols = K;
            p.expert_bytes = wb.size(); p.n = 1; p.xq = dxq.p;
            p.bounds = db.p; p.ids = di.p; p.total_rows = M; p.max_rows = M;
            p.dst = ym.p; p.ld_dst = N;
            ctx.run(p, st);
            check(cudaStreamSynchronize(st), "MMQ");
            const bool eligible = di8::usable(kQ8, N, K, 1);   // the card's eligibility, apart from the launch
            const bool i8 = eligible && di8::gemm(dw.p, N, K, 1, y8.p, dxq.p, M, N, st);
            check(cudaStreamSynchronize(st), "dense_i8");
            v.expect(!eligible || i8, "dense_i8 launches on an eligible card");
            const auto gm = ym.down(), g8 = y8.down();
            const auto gxq = dxq.down();
            // the reference: the product in double of the dequantized operands as the kernels read them (the
            // block_q8_1_mmq cells: four fp32 scales and 128 int8 codes per 128 values, block k of row r at cell
            // k * M + r), so only the fp32 accumulation order can differ
            std::vector<double> ref((size_t) N * M, 0.0);
            std::vector<double> xdeq((size_t) K);
            for (int t = 0; t < M; ++t) {
                for (int kb = 0; kb < K / 128; ++kb) {
                    const uint8_t* cell = &gxq[((size_t) kb * M + t) * 144];
                    for (int j = 0; j < 4; ++j) {
                        float s;
                        std::memcpy(&s, cell + 4 * j, 4);
                        for (int u = 0; u < 32; ++u)
                            xdeq[(size_t) kb * 128 + j * 32 + u] = (double) s * (int8_t) cell[16 + j * 32 + u];
                    }
                }
                for (int o = 0; o < N; ++o) {
                    double a = 0;
                    const double* wr = &wdeq[(size_t) o * K];
                    for (int kk = 0; kk < K; ++kk) a += wr[kk] * xdeq[kk];
                    ref[(size_t) t * N + o] = a;
                }
            }
            const Err em = compare(gm, ref);
            const Err e8 = i8 ? compare(g8, ref) : Err{};
            const bool bits = i8 && std::memcmp(g8.data(), gm.data(), gm.size() * 4) == 0;
            std::printf("%-14s M=%-4d %5dx%-5d: MMQ vs CPU rms_rel %.2e max_rel %.2e", sh.name, M, N, K, em.rms_rel, em.max_rel);
            if (i8)
                std::printf(", int8 vs CPU rms_rel %.2e max_rel %.2e, int8 vs MMQ %s", e8.rms_rel, e8.max_rel,
                            bits ? "bit for bit" : "DIFFERS");
            else if (eligible)
                std::printf(", the int8 launch FAILED on an eligible card");
            else
                std::printf(", the int8 kernel is unsupported on this card (its shared-memory limit): MMQ only");
            std::printf("\n");
            any_i8 = any_i8 || i8;
            v.expect(em.rms_rel < 1e-4, "MMQ against the CPU reference");
            if (i8) {
                v.expect(e8.rms_rel < 1e-4, "dense_i8 against the CPU reference");
                v.expect(bits, "dense_i8 bit for bit with MMQ");
            }
            // the same token at another batch width: row 0 stands bit for bit when dense_i8 runs, or within fp32
            // rounding when only the MMQ fallback runs and changes tile width between M=1 and batched calls
            if (M == 1) {
                row0_mmq.assign(gm.begin(), gm.begin() + N);
                if (i8) row0_i8.assign(g8.begin(), g8.begin() + N);
            } else {
                const bool mmq_same = i8
                    ? std::equal(row0_mmq.begin(), row0_mmq.end(), gm.begin())
                    : compare(std::vector<float>(gm.begin(), gm.begin() + N),
                              std::vector<double>(row0_mmq.begin(), row0_mmq.end())).rms_rel < 1e-6;
                v.expect(mmq_same, "MMQ row 0 independent of the batch width");
                if (i8 && !row0_i8.empty())
                    v.expect(std::equal(row0_i8.begin(), row0_i8.end(), g8.begin()),
                             "dense_i8 row 0 independent of the batch width");
            }
        }
    }
    if (!any_i8)
        std::printf("note: this card's opt-in shared memory holds no 126 KiB tile - only MMQ ran (the shapes stay on it)\n");
    std::printf(v.failures ? "FAILED (%d)\n" : "PASS\n", v.failures);
    return v.failures ? 1 : 0;
}

}  // namespace

int main() { return run(); }
