// src/kernels/cpu/fitq_cpu.cpp - FITQ 1.0 CPU decoder, Hadamard rotation, and A8 routed-expert kernels.
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

constexpr uint32_t kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr uint32_t kFitqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kFitqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline bool use_avx2() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool ok = cpu_avx2_ok();
    return ok;
#else
    return false;
#endif
}

struct FitqScratch {
    std::vector<float> rot;
    std::vector<int8_t> a;
    std::vector<int8_t> a_abs;
    std::vector<float> g;
    std::vector<float> u;
    std::vector<float> inv_s;
    std::vector<int32_t> sum_a;
    std::vector<const int8_t*> a_ptr;
    std::vector<const int8_t*> aa_ptr;
    std::vector<float*> g_ptr;
    std::vector<float*> u_ptr;

    void ensure(int nt, int in_dim, int span, bool need_u) {
        const size_t nts = (size_t) nt;
        const size_t a_need = nts * (size_t) in_dim;
        const size_t out_need = nts * (size_t) span;
        if (rot.size() < (size_t) in_dim) rot.resize((size_t) in_dim);
        if (a.size() < a_need) a.resize(a_need);
        if (a_abs.size() < a_need) a_abs.resize(a_need);
        if (a_ptr.size() < nts) a_ptr.resize(nts);
        if (aa_ptr.size() < nts) aa_ptr.resize(nts);
        if (inv_s.size() < nts) inv_s.resize(nts);
        if (sum_a.size() < nts) sum_a.resize(nts);
        if (g_ptr.size() < nts) g_ptr.resize(nts);
        if (g.size() < out_need) g.resize(out_need);
        if (need_u) {
            if (u_ptr.size() < nts) u_ptr.resize(nts);
            if (u.size() < out_need) u.resize(out_need);
        }
    }
};

inline FitqScratch& fitq_scratch() {
    thread_local FitqScratch s;
    return s;
}

inline uint32_t extract_window_fast(const uint32_t* w, int nw, int B, int e, int L) noexcept {
    int s0 = e - L;
    if (s0 < 0) s0 += B;
    const int j = s0 >> 5;
    const int off = s0 & 31;
    const uint64_t w0 = (uint64_t) w[j];
    const uint64_t w1 = (uint64_t) w[(j + 1 == nw) ? 0 : (j + 1)];
    const uint64_t comb = (w0 << 32) | w1;
    const uint32_t v = (uint32_t) (comb >> (64 - off - L));
    return L == 32 ? v : (v & ((1u << L) - 1u));
}

inline uint32_t stream_bit(const uint32_t* w, int64_t B, int64_t x) noexcept {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

inline uint32_t extract_window(const uint32_t* w, int64_t B, int64_t e, int L) noexcept {
    // Fast word-aligned extraction when B is a multiple of 32 (all 256-value tiles and most rings)
    if ((B & 31) == 0) {
        const int64_t nw = B >> 5;
        int64_t s0 = (e - L) % B;
        if (s0 < 0) s0 += B;
        const int64_t j = s0 >> 5;
        const int off = (int) (s0 & 31);
        const uint64_t w0 = (uint64_t) w[j];
        const uint64_t w1 = (uint64_t) w[(j + 1 == nw) ? 0 : (j + 1)];
        const uint64_t comb = (w0 << 32) | w1;
        const uint32_t v = (uint32_t) (comb >> (64 - off - L));
        return L == 32 ? v : (v & ((1u << L) - 1u));
    }
    uint32_t s = 0;
    for (int i = 0; i < L; ++i) s = (s << 1) | stream_bit(w, B, e - L + i);
    return s;
}

inline uint32_t word_syav(uint32_t x, int phase) noexcept {
    const uint32_t r1 = x * kSyAvK[phase & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

inline uint32_t coarse_q2(uint32_t x, int phase) noexcept {
    const uint32_t A = x * kFitqK0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t coarse_q3(uint32_t x, int phase) noexcept {
    const uint32_t A = x * kFitqK0[phase & 3];
    const uint32_t B = x * kFitqK1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint32_t fine_word(const uint32_t* wf, int t, int f_bits) noexcept {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 4) {
        const uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    if (f_bits == 3) {
        const int g = t >> 3, s = t & 7;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    return 0u;
}

inline float sign_of(const uint32_t* bits, int i) noexcept {
    return ((bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

inline double sign_of_f64(const uint32_t* bits, int i) noexcept {
    return ((bits[i >> 5] >> (i & 31)) & 1u) ? -1.0 : 1.0;
}

void fwht_f64_inplace(double* v, int n, int block) noexcept {
    if (block <= 1) return;
    const double inv_sqrt = 1.0 / std::sqrt((double) block);
    for (int base = 0; base < n; base += block) {
        double* p = v + base;
        for (int len = 1; len < block; len <<= 1) {
            for (int i = 0; i < block; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const double a = p[i + j];
                    const double b = p[i + j + len];
                    p[i + j] = a + b;
                    p[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < block; ++i) p[i] *= inv_sqrt;
    }
}

// Compute rotated matrix-vector products for rows [r0, r1) (multiples of 16) for `nt` A8-quantized tokens.
void fitq_matvec_a8_rows(int code_idx, const void* streams, const uint16_t* s_row, float unit,
                         int K, const int8_t* const* a_tok, const int8_t* const* a_abs_tok,
                         const float* inv_s_tok, const int32_t* sum_a_tok,
                         int nt, float* const* out, int r0, int r1) {
    if (r0 >= r1 || nt <= 0) return;
    if (use_avx2()) {
        fitq_detail::matvec_a8_rows_avx2(code_idx, streams, s_row, unit, K, a_tok, a_abs_tok, inv_s_tok, sum_a_tok, nt, out, r0, r1);
        return;
    }
    const auto& spec = kFitqCodes[code_idx];
    const int64_t c256 = spec.centre256;
    const int kt_count = K / 16;

    if (code_idx == 7) {
        // plain8: row-major uint8 [N, K], q = u - 128
        const uint8_t* u8 = static_cast<const uint8_t*>(streams);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = u8 + (size_t) r * (size_t) K;
            const float sr = kernels::f32_from_f16(s_row[r]);
            for (int t = 0; t < nt; ++t) {
                const int8_t* a = a_tok[t];
                int32_t acc = 0;
                for (int k = 0; k < K; ++k) acc += (int32_t) a[k] * ((int32_t) row[k] - 128);
                out[t][r] = (float) acc * inv_s_tok[t] * sr;
            }
        }
        return;
    }

    const uint32_t* base_w = static_cast<const uint32_t*>(streams);
    const size_t tile_words = (size_t) spec.W;
    uint8_t q[256];

    for (int tr = r0 / 16; tr < r1 / 16; ++tr) {
        const int row0 = tr * 16;
        // Accumulate 16 rows across all K/16 tiles per token
        int64_t acc[16][16];  // up to 16 tokens per batch chunk
        for (int t0 = 0; t0 < nt; t0 += 16) {
            const int m = std::min(16, nt - t0);
            std::memset(acc, 0, sizeof(acc));
            for (int kt = 0; kt < kt_count; ++kt) {
                const uint32_t* tw = base_w + ((size_t) tr * (size_t) kt_count + (size_t) kt) * tile_words;
                fitq_decode_tile(code_idx, tw, q);
                const int k0 = kt * 16;
                for (int ti = 0; ti < m; ++ti) {
                    const int8_t* ak = a_tok[t0 + ti] + k0;
                    for (int lr = 0; lr < 16; ++lr) {
                        const uint8_t* qr = q + lr * 16;
                        int32_t s = 0;
                        for (int c = 0; c < 16; ++c) s += (int32_t) ak[c] * (int32_t) qr[c];
                        acc[ti][lr] += s;
                    }
                }
            }
            for (int lr = 0; lr < 16; ++lr) {
                const int r = row0 + lr;
                const float sr = kernels::f32_from_f16(s_row[r]);
                const float row_scale = unit * sr * (1.0f / 256.0f);
                for (int ti = 0; ti < m; ++ti) {
                    const int64_t centered = 256LL * acc[ti][lr] - c256 * (int64_t) sum_a_tok[t0 + ti];
                    out[t0 + ti][r] = (float) centered * inv_s_tok[t0 + ti] * row_scale;
                }
            }
        }
    }
}

}  // namespace

int fitq_check_pad_bits(int code_idx, const uint32_t* w, int nvals) noexcept {
    if (code_idx < 0 || code_idx > 6 || nvals <= 0 || (nvals & 31) != 0) return 3;
    const auto& c = kFitqCodes[code_idx];
    const int n_steps = nvals / c.V;
    if (c.f_bits) {
        const int64_t B_c = (int64_t) n_steps * c.kS_c;
        const int W_c = (int) ((B_c + 31) / 32);
        const int cpad = (int) (32LL * W_c - B_c);
        return (cpad && (w[W_c - 1] & ((1u << cpad) - 1u))) ? 1 : 0;
    }
    const int64_t B = (int64_t) n_steps * c.kS;
    const int nw = (int) ((B + 31) / 32);
    const int pad = (int) (32LL * nw - B);
    return (pad && (w[nw - 1] & ((1u << pad) - 1u))) ? 1 : 0;
}

void fitq_decode_ring(int code_idx, const uint32_t* w, int nvals, uint8_t* q) noexcept {
    if (code_idx < 0 || code_idx > 6) return;
    const auto& c = kFitqCodes[code_idx];
    const int n_steps = nvals / c.V;
    if (c.f_bits) {
        const int64_t B_c = (int64_t) n_steps * c.kS_c;
        const int W_c = (int) ((B_c + 31) / 32);
        const uint32_t* wf = w + W_c;
        const bool fast = (B_c & 31) == 0 && B_c <= (int64_t) (1 << 30);
        const int Bi = (int) B_c;
        for (int t = 0; t < n_steps; ++t) {
            const int e = (t + 1) * c.kS_c;
            const uint32_t x = fast && e <= Bi ? extract_window_fast(w, W_c, Bi, e, c.L)
                                               : extract_window(w, B_c, (int64_t) e, c.L);
            const uint32_t cv = c.is_q2 ? coarse_q2(x, t) : coarse_q3(x, t);
            const uint32_t fv = fine_word(wf, t, c.f_bits);
            const uint32_t r = c.sc * cv + c.delta * fv;
            q[4 * t + 0] = (uint8_t) (r & 255u);
            q[4 * t + 1] = (uint8_t) ((r >> 8) & 255u);
            q[4 * t + 2] = (uint8_t) ((r >> 16) & 255u);
            q[4 * t + 3] = (uint8_t) ((r >> 24) & 255u);
        }
        return;
    }
    const int64_t B = (int64_t) n_steps * c.kS;
    const bool fast = (B & 31) == 0 && B <= (int64_t) (1 << 30);
    const int nw = (int) (B >> 5);
    const int Bi = (int) B;
    for (int t = 0; t < n_steps; ++t) {
        const int e = (t + 1) * c.kS;
        const uint32_t x = fast && e <= Bi ? extract_window_fast(w, nw, Bi, e, c.L)
                                           : extract_window(w, B, (int64_t) e, c.L);
        const uint32_t r = word_syav(x, t);
        q[4 * t + 0] = (uint8_t) (r & 255u);
        q[4 * t + 1] = (uint8_t) ((r >> 8) & 255u);
        q[4 * t + 2] = (uint8_t) ((r >> 16) & 255u);
        q[4 * t + 3] = (uint8_t) ((r >> 24) & 255u);
    }
}

float fitq_packed_weight(int code_idx, uint8_t q, float unit, uint16_t s_row) noexcept {
    const float c = (float) ((double) kFitqCodes[code_idx].centre256 / 256.0);
    const float v = ((float) q - c) * unit;
    return v * kernels::f32_from_f16(s_row);
}

void fitq_dequant_table_row(int row_type, const uint8_t* row, int d, float unit, float* out) noexcept {
    uint16_t sbits = 0;
    std::memcpy(&sbits, row, 2);
    const float scale = kernels::f32_from_f16(sbits);
    const int idx = row_type - kFitqRowTypeBase;
    if (idx == 7) {
        // int8row: u8 values, q = u - 128
        const uint8_t* u8 = row + 2;
        for (int j = 0; j < d; ++j) out[j] = scale * (float) ((int) u8[j] - 128);
        return;
    }
    if (idx < 0 || idx > 6) {
        std::memset(out, 0, (size_t) d * sizeof(float));
        return;
    }
    const auto& spec = kFitqCodes[idx];
    const float centre = (float) ((double) spec.centre256 / 256.0);
    const int nfull = d / 256;
    const int rem = d % 256;
    const size_t total_words = fitq_packedrow_words(idx, d);
    // Row bytes may be only 2-byte aligned inside a packed table; copy into aligned u32 stack buffer.
    uint32_t wbuf[512];
    std::vector<uint32_t> heap_w;
    uint32_t* wp = wbuf;
    if (total_words > 512) {
        heap_w.resize(total_words);
        wp = heap_w.data();
    }
    std::memcpy(wp, row + 2, total_words * 4u);

    uint8_t q[256];
    int pos = 0;
    for (int p = 0; p < nfull; ++p) {
        fitq_decode_ring(idx, wp + (size_t) p * (size_t) spec.W, 256, q);
        for (int j = 0; j < 256; ++j) out[pos + j] = (((float) q[j] - centre) * unit) * scale;
        pos += 256;
    }
    if (rem > 0) {
        fitq_decode_ring(idx, wp + (size_t) nfull * (size_t) spec.W, rem, q);
        for (int j = 0; j < rem; ++j) out[pos + j] = (((float) q[j] - centre) * unit) * scale;
    }
}

void fitq_hadamard_inplace(float* v, int n, int block) noexcept {
    if (block <= 1) return;
    if (use_avx2()) {
        fitq_detail::hadamard_inplace_avx2(v, n, block);
        return;
    }
    const float inv_sqrt = 1.0f / std::sqrt((float) block);
    for (int base = 0; base < n; base += block) {
        float* p = v + base;
        for (int len = 1; len < block; len <<= 1) {
            for (int i = 0; i < block; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float a = p[i + j];
                    const float b = p[i + j + len];
                    p[i + j] = a + b;
                    p[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < block; ++i) p[i] *= inv_sqrt;
    }
}

void fitq_rotate_in(const float* src, float* dst, int n, int block, const uint32_t* sign_bits) noexcept {
    if (use_avx2()) {
        fitq_detail::rotate_in_avx2(src, dst, n, block, sign_bits);
        return;
    }
    if (block > 1 && sign_bits != nullptr) {
        for (int i = 0; i < n; ++i) dst[i] = src[i] * sign_of(sign_bits, i);
        fitq_hadamard_inplace(dst, n, block);
    } else if (dst != src) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
    }
}

void fitq_rotate_out_inplace(float* v, int n, int block, const uint32_t* sign_bits) noexcept {
    if (use_avx2()) {
        fitq_detail::rotate_out_inplace_avx2(v, n, block, sign_bits);
        return;
    }
    if (block > 1) {
        fitq_hadamard_inplace(v, n, block);
        if (sign_bits != nullptr) {
            for (int i = 0; i < n; ++i) v[i] *= sign_of(sign_bits, i);
        }
    }
}

float fitq_quant_act_a8(const float* x_rot, int n, int8_t* a, int32_t* sum_a) noexcept {
    if (use_avx2()) return fitq_detail::quant_act_a8_avx2(x_rot, n, a, nullptr, sum_a);
    float amax = 1e-8f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x_rot[i]));
    const float scale = 127.0f / amax;
    int32_t s = 0;
    for (int i = 0; i < n; ++i) {
        const float qf = std::nearbyint(x_rot[i] * scale);
        const int qi = std::max(-127, std::min(127, (int) qf));
        a[i] = (int8_t) qi;
        s += qi;
    }
    if (sum_a) *sum_a = s;
    return amax / 127.0f;
}

void fitq_dequant_matrix_orig(int code_idx, const void* streams, const uint16_t* s_row, float unit,
                              int N, int K, int rot_in, int rot_out,
                              const uint32_t* sign_in, const uint32_t* sign_out, float* out) {
    // §7.4: compute W_rot in fp32, then apply inverse rotations in fp64 and round once to fp32.
    std::vector<double> buf((size_t) N * (size_t) K);
    if (code_idx == 7) {
        const uint8_t* u8 = static_cast<const uint8_t*>(streams);
        for (int r = 0; r < N; ++r) {
            const float sr = kernels::f32_from_f16(s_row[r]);
            for (int c = 0; c < K; ++c) {
                const float w = sr * (float) ((int) u8[(size_t) r * (size_t) K + (size_t) c] - 128);
                buf[(size_t) r * (size_t) K + (size_t) c] = (double) w;
            }
        }
    } else {
        const auto& spec = kFitqCodes[code_idx];
        const uint32_t* base_w = static_cast<const uint32_t*>(streams);
        const int kt_count = K / 16;
        uint8_t q[256];
        for (int tr = 0; tr < N / 16; ++tr) {
            for (int kt = 0; kt < kt_count; ++kt) {
                fitq_decode_tile(code_idx, base_w + ((size_t) tr * (size_t) kt_count + (size_t) kt) * (size_t) spec.W, q);
                for (int lr = 0; lr < 16; ++lr) {
                    const int r = tr * 16 + lr;
                    const uint16_t sr = s_row[r];
                    for (int lc = 0; lc < 16; ++lc) {
                        const float w = fitq_packed_weight(code_idx, q[lr * 16 + lc], unit, sr);
                        buf[(size_t) r * (size_t) K + (size_t) (kt * 16 + lc)] = (double) w;
                    }
                }
            }
        }
    }

    // Undo input rotation on each row: row = (had_in(row)) * sign_in
    if (rot_in > 1) {
        for (int r = 0; r < N; ++r) {
            double* row = buf.data() + (size_t) r * (size_t) K;
            fwht_f64_inplace(row, K, rot_in);
            if (sign_in) {
                for (int c = 0; c < K; ++c) row[c] *= sign_of_f64(sign_in, c);
            }
        }
    }
    // Undo output rotation on each column: col = (had_out(col)) * sign_out
    if (rot_out > 1) {
        std::vector<double> col((size_t) N);
        for (int c = 0; c < K; ++c) {
            for (int r = 0; r < N; ++r) col[(size_t) r] = buf[(size_t) r * (size_t) K + (size_t) c];
            fwht_f64_inplace(col.data(), N, rot_out);
            if (sign_out) {
                for (int r = 0; r < N; ++r) col[(size_t) r] *= sign_of_f64(sign_out, r);
            }
            for (int r = 0; r < N; ++r) buf[(size_t) r * (size_t) K + (size_t) c] = col[(size_t) r];
        }
    }
    for (size_t i = 0; i < (size_t) N * (size_t) K; ++i) out[i] = (float) buf[i];
}

namespace {

float quant_act_a8_with_abs(const float* x_rot, int n, int8_t* a, int8_t* a_abs, int32_t* sum_a) noexcept {
    if (use_avx2()) return fitq_detail::quant_act_a8_avx2(x_rot, n, a, a_abs, sum_a);
    float amax = 1e-8f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x_rot[i]));
    const float scale = 127.0f / amax;
    int32_t s = 0;
    for (int i = 0; i < n; ++i) {
        const float qf = std::nearbyint(x_rot[i] * scale);
        const int qi = std::max(-127, std::min(127, (int) qf));
        a[i] = (int8_t) qi;
        if (a_abs) a_abs[i] = (int8_t) (qi < 0 ? -qi : qi);
        s += qi;
    }
    if (sum_a) *sum_a = s;
    return amax / 127.0f;
}

}  // namespace

void fitq_prep_gu_act_range(const NativeFmt& f, const uint8_t* blob, const float* const* x, int t0, int t1,
                            FitqActA8* dst) {
    if (t0 >= t1) return;
    FitqExpertHeader hdr;
    std::memcpy(&hdr, blob, sizeof(hdr));
    const int n_embd = (int) f.n_embd;
    const uint32_t* gu_sin = (hdr.flags & 1u) ? reinterpret_cast<const uint32_t*>(blob + hdr.gu_sin_off) : nullptr;
    FitqScratch& sc = fitq_scratch();
    if (sc.rot.size() < (size_t) n_embd) sc.rot.resize((size_t) n_embd);
    for (int t = t0; t < t1; ++t) {
        fitq_rotate_in(x[t], sc.rot.data(), n_embd, (int) hdr.rot_in_gu, gu_sin);
        dst[t].inv_s = quant_act_a8_with_abs(sc.rot.data(), n_embd, dst[t].a, dst[t].a_abs, &dst[t].sum_a);
    }
}

void fitq_prep_gu_act(const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, FitqActA8* dst) {
    fitq_prep_gu_act_range(f, blob, x, 0, nt, dst);
}

void fitq_gu_rows_raw(const NativeFmt& f, const uint8_t* blob, const FitqActA8* ax, int nt,
                      float* const* g_out, float* const* u_out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const int br0 = ((r0 + 15) / 16) * 16;
    const int br1 = ((r1 + 15) / 16) * 16;
    if (br0 >= br1) return;

    FitqExpertHeader hdr;
    std::memcpy(&hdr, blob, sizeof(hdr));
    const int n_embd = (int) f.n_embd;
    const int n_ff = (int) f.n_ff;
    const uint16_t* gu_srow = reinterpret_cast<const uint16_t*>(blob + hdr.gu_srow_off);
    const void* gu_streams = blob + hdr.gu_streams_off;

    const int8_t* a_ptr[MAXT];
    const int8_t* a_abs_ptr[MAXT];
    float inv_s[MAXT];
    int32_t sum_a[MAXT];
    float* u_off[MAXT];
    std::vector<const int8_t*> a_v, aa_v;
    std::vector<float> inv_v;
    std::vector<int32_t> sum_v;
    std::vector<float*> uo_v;
    const int8_t** ap = a_ptr;
    const int8_t** aap = a_abs_ptr;
    float* isp = inv_s;
    int32_t* sap = sum_a;
    float** uop = u_off;
    if (nt > MAXT) {
        a_v.resize((size_t) nt);
        aa_v.resize((size_t) nt);
        inv_v.resize((size_t) nt);
        sum_v.resize((size_t) nt);
        uo_v.resize((size_t) nt);
        ap = a_v.data();
        aap = aa_v.data();
        isp = inv_v.data();
        sap = sum_v.data();
        uop = uo_v.data();
    }
    for (int t = 0; t < nt; ++t) {
        ap[t] = ax[t].a;
        aap[t] = ax[t].a_abs;
        isp[t] = ax[t].inv_s;
        sap[t] = ax[t].sum_a;
        uop[t] = u_out[t] - n_ff;
    }

    fitq_matvec_a8_rows((int) hdr.gu_code, gu_streams, gu_srow, hdr.unit_gu, n_embd,
                        ap, aap, isp, sap, nt, g_out, br0, br1);
    fitq_matvec_a8_rows((int) hdr.gu_code, gu_streams, gu_srow, hdr.unit_gu, n_embd,
                        ap, aap, isp, sap, nt, uop, n_ff + br0, n_ff + br1);
}

void fitq_gu_finish_swiglu_quant_h(const NativeFmt& f, const uint8_t* blob, int nt,
                                   float* const* g, float* const* u, uint8_t* const* hq) {
    if (nt <= 0) return;
    FitqExpertHeader hdr;
    std::memcpy(&hdr, blob, sizeof(hdr));
    const int n_ff = (int) f.n_ff;
    const SwiGlu glu = {f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    const uint32_t* gu_sout = (hdr.flags & 2u) ? reinterpret_cast<const uint32_t*>(blob + hdr.gu_sout_off) : nullptr;
    const uint32_t* d_sin = (hdr.flags & 4u) ? reinterpret_cast<const uint32_t*>(blob + hdr.d_sin_off) : nullptr;
    const size_t n_ff_a16 = fitq_align16((size_t) n_ff);
    FitqScratch& sc = fitq_scratch();
    if (sc.rot.size() < (size_t) n_ff) sc.rot.resize((size_t) n_ff);

    for (int t = 0; t < nt; ++t) {
        float* gp = g[t];
        float* up = u[t];
        if (hdr.rot_out_gu > 1) {
            fitq_rotate_out_inplace(gp, n_ff, (int) hdr.rot_out_gu, gu_sout);
            const bool aligned_u = gu_sout != nullptr && (n_ff & 31) == 0;
            fitq_rotate_out_inplace(up, n_ff, (int) hdr.rot_out_gu, aligned_u ? (gu_sout + (size_t) n_ff / 32u) : nullptr);
            if (gu_sout && !aligned_u) {
                for (int i = 0; i < n_ff; ++i) up[i] *= sign_of(gu_sout, n_ff + i);
            }
        }
        for (int r = 0; r < n_ff; ++r) gp[r] = swiglu(glu, gp[r], up[r]);

        fitq_rotate_in(gp, sc.rot.data(), n_ff, (int) hdr.rot_in_d, d_sin);
        FitqDownActHdr dah{};
        int8_t* a_dst = reinterpret_cast<int8_t*>(hq[t] + sizeof(FitqDownActHdr));
        int8_t* aa_dst = a_dst + n_ff_a16;
        dah.inv_s = quant_act_a8_with_abs(sc.rot.data(), n_ff, a_dst, aa_dst, &dah.sum_a);
        std::memcpy(hq[t], &dah, sizeof(dah));
    }
}

void fitq_down_rows_a8(const NativeFmt& f, const uint8_t* blob, const uint8_t* const* hq, int nt,
                       float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    FitqExpertHeader hdr;
    std::memcpy(&hdr, blob, sizeof(hdr));
    const int rb = std::max(16, (int) hdr.rot_out_d);
    const int br0 = ((r0 + rb - 1) / rb) * rb;
    const int br1 = ((r1 + rb - 1) / rb) * rb;
    if (br0 >= br1) return;

    const int n_ff = (int) f.n_ff;
    const size_t n_ff_a16 = fitq_align16((size_t) n_ff);
    const uint32_t* d_sout = (hdr.flags & 8u) ? reinterpret_cast<const uint32_t*>(blob + hdr.d_sout_off) : nullptr;
    const uint16_t* d_srow = reinterpret_cast<const uint16_t*>(blob + hdr.d_srow_off);
    const void* d_streams = blob + hdr.d_streams_off;

    const int span = br1 - br0;
    FitqScratch& sc = fitq_scratch();
    sc.ensure(nt, n_ff, span, false);

    const int8_t* a_ptr[MAXT];
    const int8_t* a_abs_ptr[MAXT];
    float inv_s[MAXT];
    int32_t sum_a[MAXT];
    std::vector<const int8_t*> a_v, aa_v;
    std::vector<float> inv_v;
    std::vector<int32_t> sum_v;
    const int8_t** ap = a_ptr;
    const int8_t** aap = a_abs_ptr;
    float* isp = inv_s;
    int32_t* sap = sum_a;
    if (nt > MAXT) {
        a_v.resize((size_t) nt);
        aa_v.resize((size_t) nt);
        inv_v.resize((size_t) nt);
        sum_v.resize((size_t) nt);
        ap = a_v.data();
        aap = aa_v.data();
        isp = inv_v.data();
        sap = sum_v.data();
    }

    for (int t = 0; t < nt; ++t) {
        FitqDownActHdr dah;
        std::memcpy(&dah, hq[t], sizeof(dah));
        const int8_t* a_src = reinterpret_cast<const int8_t*>(hq[t] + sizeof(FitqDownActHdr));
        ap[t] = a_src;
        aap[t] = a_src + n_ff_a16;
        isp[t] = dah.inv_s;
        sap[t] = dah.sum_a;
        sc.g_ptr[(size_t) t] = sc.g.data() + (size_t) t * (size_t) span - br0;
    }

    fitq_matvec_a8_rows((int) hdr.d_code, d_streams, d_srow, hdr.unit_d, n_ff,
                        ap, aap, isp, sap, nt, sc.g_ptr.data(), br0, br1);

    for (int t = 0; t < nt; ++t) {
        float* yp = sc.g.data() + (size_t) t * (size_t) span;
        if (hdr.rot_out_d > 1) {
            fitq_hadamard_inplace(yp, span, (int) hdr.rot_out_d);
            if (d_sout) {
                for (int i = 0; i < span; ++i) yp[i] *= sign_of(d_sout, br0 + i);
            }
        }
        std::memcpy(out[t] + br0, yp, (size_t) span * sizeof(float));
    }
}

void fitq_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                  float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    FitqExpertHeader hdr;
    std::memcpy(&hdr, blob, sizeof(hdr));
    // Align [r0, r1) disjointly to rot_out_gu blocks so parallel workers never repeat the same block.
    const int rb = std::max(16, (int) hdr.rot_out_gu);
    const int br0 = ((r0 + rb - 1) / rb) * rb;
    const int br1 = ((r1 + rb - 1) / rb) * rb;
    if (br0 >= br1) return;

    const int n_embd = (int) f.n_embd;
    const int n_ff = (int) f.n_ff;
    const SwiGlu glu = {f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};

    const uint32_t* gu_sin = (hdr.flags & 1u) ? reinterpret_cast<const uint32_t*>(blob + hdr.gu_sin_off) : nullptr;
    const uint32_t* gu_sout = (hdr.flags & 2u) ? reinterpret_cast<const uint32_t*>(blob + hdr.gu_sout_off) : nullptr;
    const uint16_t* gu_srow = reinterpret_cast<const uint16_t*>(blob + hdr.gu_srow_off);
    const void* gu_streams = blob + hdr.gu_streams_off;

    FitqScratch& sc = fitq_scratch();
    const int span = br1 - br0;
    sc.ensure(nt, n_embd, span, true);

    for (int t = 0; t < nt; ++t) {
        fitq_rotate_in(x[t], sc.rot.data(), n_embd, (int) hdr.rot_in_gu, gu_sin);
        int8_t* dst = sc.a.data() + (size_t) t * (size_t) n_embd;
        int8_t* dst_abs = sc.a_abs.data() + (size_t) t * (size_t) n_embd;
        sc.inv_s[(size_t) t] = quant_act_a8_with_abs(sc.rot.data(), n_embd, dst, dst_abs, &sc.sum_a[(size_t) t]);
        sc.a_ptr[(size_t) t] = dst;
        sc.aa_ptr[(size_t) t] = dst_abs;
        sc.g_ptr[(size_t) t] = sc.g.data() + (size_t) t * (size_t) span - br0;
        sc.u_ptr[(size_t) t] = sc.u.data() + (size_t) t * (size_t) span - (n_ff + br0);
    }

    // gate rows [br0, br1) and up rows [n_ff + br0, n_ff + br1)
    fitq_matvec_a8_rows((int) hdr.gu_code, gu_streams, gu_srow, hdr.unit_gu, n_embd,
                        sc.a_ptr.data(), sc.aa_ptr.data(), sc.inv_s.data(), sc.sum_a.data(), nt, sc.g_ptr.data(), br0, br1);
    fitq_matvec_a8_rows((int) hdr.gu_code, gu_streams, gu_srow, hdr.unit_gu, n_embd,
                        sc.a_ptr.data(), sc.aa_ptr.data(), sc.inv_s.data(), sc.sum_a.data(), nt, sc.u_ptr.data(), n_ff + br0, n_ff + br1);

    for (int t = 0; t < nt; ++t) {
        float* gp = sc.g.data() + (size_t) t * (size_t) span;
        float* up = sc.u.data() + (size_t) t * (size_t) span;
        if (hdr.rot_out_gu > 1) {
            fitq_hadamard_inplace(gp, span, (int) hdr.rot_out_gu);
            fitq_hadamard_inplace(up, span, (int) hdr.rot_out_gu);
            if (gu_sout) {
                for (int i = 0; i < span; ++i) {
                    gp[i] *= sign_of(gu_sout, br0 + i);
                    up[i] *= sign_of(gu_sout, n_ff + br0 + i);
                }
            }
        }
        for (int r = br0; r < br1; ++r) {
            ff[t][r] = swiglu(glu, gp[r - br0], up[r - br0]);
        }
    }
}

void fitq_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                    float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    FitqExpertHeader hdr;
    std::memcpy(&hdr, blob, sizeof(hdr));
    const int rb = std::max(16, (int) hdr.rot_out_d);
    const int br0 = ((r0 + rb - 1) / rb) * rb;
    const int br1 = ((r1 + rb - 1) / rb) * rb;
    if (br0 >= br1) return;

    const int n_ff = (int) f.n_ff;
    const uint32_t* d_sin = (hdr.flags & 4u) ? reinterpret_cast<const uint32_t*>(blob + hdr.d_sin_off) : nullptr;
    const uint32_t* d_sout = (hdr.flags & 8u) ? reinterpret_cast<const uint32_t*>(blob + hdr.d_sout_off) : nullptr;
    const uint16_t* d_srow = reinterpret_cast<const uint16_t*>(blob + hdr.d_srow_off);
    const void* d_streams = blob + hdr.d_streams_off;

    FitqScratch& sc = fitq_scratch();
    const int span = br1 - br0;
    sc.ensure(nt, n_ff, span, false);

    for (int t = 0; t < nt; ++t) {
        fitq_rotate_in(h[t], sc.rot.data(), n_ff, (int) hdr.rot_in_d, d_sin);
        int8_t* dst = sc.a.data() + (size_t) t * (size_t) n_ff;
        int8_t* dst_abs = sc.a_abs.data() + (size_t) t * (size_t) n_ff;
        sc.inv_s[(size_t) t] = quant_act_a8_with_abs(sc.rot.data(), n_ff, dst, dst_abs, &sc.sum_a[(size_t) t]);
        sc.a_ptr[(size_t) t] = dst;
        sc.aa_ptr[(size_t) t] = dst_abs;
        sc.g_ptr[(size_t) t] = sc.g.data() + (size_t) t * (size_t) span - br0;
    }

    fitq_matvec_a8_rows((int) hdr.d_code, d_streams, d_srow, hdr.unit_d, n_ff,
                        sc.a_ptr.data(), sc.aa_ptr.data(), sc.inv_s.data(), sc.sum_a.data(), nt, sc.g_ptr.data(), br0, br1);

    for (int t = 0; t < nt; ++t) {
        float* yp = sc.g.data() + (size_t) t * (size_t) span;
        if (hdr.rot_out_d > 1) {
            fitq_hadamard_inplace(yp, span, (int) hdr.rot_out_d);
            if (d_sout) {
                for (int i = 0; i < span; ++i) yp[i] *= sign_of(d_sout, br0 + i);
            }
        }
        for (int r = br0; r < br1; ++r) out[t][r] = yp[r - br0];
    }
}

}  // namespace basalt::kernels::cpu
