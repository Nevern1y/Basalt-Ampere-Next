// src/kernels/cpu/fitq_avx2.cpp - AVX2 + F16C kernels for FITQ 1.0 CPU execution.
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), computing bit-exact int64/fp32
// outputs matching the scalar reference in fitq_cpu.cpp.
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace basalt::kernels::cpu::fitq_detail {
namespace {

inline int32_t hsum_epi32_128(__m128i v) noexcept {
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    return _mm_cvtsi128_si32(v);
}

inline int64_t hsum_epi32(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    __m128i s64 = _mm_add_epi64(_mm_cvtepi32_epi64(s), _mm_cvtepi32_epi64(_mm_srli_si128(s, 8)));
    return (int64_t) _mm_cvtsi128_si64(s64) + (int64_t) _mm_extract_epi64(s64, 1);
}

inline float hmax_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

inline void fwht_8(__m256& v, const __m256 neg1, const __m256 neg2, const __m256 neg4) noexcept {
    // len = 1
    __m256 p1 = _mm256_permute_ps(v, 0xB1);
    v = _mm256_add_ps(_mm256_xor_ps(v, neg1), p1);
    // len = 2
    __m256 p2 = _mm256_permute_ps(v, 0x4E);
    v = _mm256_add_ps(_mm256_xor_ps(v, neg2), p2);
    // len = 4
    __m256 p4 = _mm256_permute2f128_ps(v, v, 0x01);
    v = _mm256_add_ps(_mm256_xor_ps(v, neg4), p4);
}

inline __m256 sign_mask8(uint32_t byte_bits) noexcept {
    const __m256i idx = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    const __m256i b = _mm256_set1_epi32((int) byte_bits);
    const __m256i bit = _mm256_and_si256(_mm256_srlv_epi32(b, idx), _mm256_set1_epi32(1));
    return _mm256_castsi256_ps(_mm256_slli_epi32(bit, 31));
}

inline uint32_t tile_window_fast(const uint32_t* w, int nw, int B, int e, int L) noexcept {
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

// 8-wide AVX2 decoder returning 32 uint8 weights for 2 consecutive tile rows (`2*rp` in lo 128b, `2*rp+1` in hi 128b).
template <int CODE>
inline __m256i decode_2rows_avx2(const uint32_t* tw, int rp) noexcept {
    const __m256i vK0 = _mm256_set_epi32((int) 0xED744423u, (int) 0x67BC822Du, (int) 0x56A38BFBu, (int) 0xA4B0A0D3u,
                                         (int) 0xED744423u, (int) 0x67BC822Du, (int) 0x56A38BFBu, (int) 0xA4B0A0D3u);
    const __m256i vK1 = _mm256_set_epi32((int) 0x6764AA37u, (int) 0x30541CA5u, (int) 0xE0A3BAE7u, (int) 0xCA260199u,
                                         (int) 0x6764AA37u, (int) 0x30541CA5u, (int) 0xE0A3BAE7u, (int) 0xCA260199u);
    const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);

    if constexpr (CODE == 0 || CODE == 4 || CODE == 5 || CODE == 6) {
        // kS = 8, L = 32, W_c = 16: extract all 8 windows from {w[(2*rp-1)&15], w[2*rp], w[2*rp+1], 0}
        __m128i wsrc;
        if (rp > 0) {
            wsrc = _mm_loadu_si128((const __m128i*) (tw + 2 * rp - 1));
        } else {
            wsrc = _mm_set_epi32(0, (int) tw[1], (int) tw[0], (int) tw[15]);
        }
        const __m256i wb = _mm256_broadcastsi128_si256(wsrc);
        const __m256i shuf = _mm256_set_epi8(
            11, 10, 9, 8, 4, 11, 10, 9, 5, 4, 11, 10, 6, 5, 4, 11,
            7, 6, 5, 4, 0, 7, 6, 5, 1, 0, 7, 6, 2, 1, 0, 7);
        const __m256i x = _mm256_shuffle_epi8(wb, shuf);

        if constexpr (CODE == 0) {
            const __m256i vSyAvK = _mm256_set_epi32((int) 0xEF93FDEDu, (int) 0x1CBE79B1u, (int) 0x1721C301u, (int) 0x229C08B7u,
                                                    (int) 0xEF93FDEDu, (int) 0x1CBE79B1u, (int) 0x1721C301u, (int) 0x229C08B7u);
            const __m256i r1 = _mm256_mullo_epi32(x, vSyAvK);
            const __m256i y = _mm256_and_si256(r1, _mm256_set1_epi32((int) 0x87878787u));
            return _mm256_add_epi32(r1, _mm256_add_epi32(y, _mm256_slli_epi32(y, 4)));
        } else {
            const __m256i A = _mm256_mullo_epi32(x, vK0);
            const __m256i B = _mm256_mullo_epi32(x, vK1);
            const __m256i c = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_and_si256(A, m0f), _mm256_and_si256(_mm256_srli_epi32(A, 4), m0f)),
                _mm256_and_si256(B, m0f));
            const uint32_t* wf = tw + 16;

            if constexpr (CODE == 6) {
                const __m128i u = _mm_loadu_si128((const __m128i*) (wf + 4 * rp));
                const __m128i m128 = _mm_set1_epi32(0x0F0F0F0F);
                const __m128i lo = _mm_and_si128(u, m128);
                const __m128i hi = _mm_and_si128(_mm_srli_epi32(u, 4), m128);
                const __m128i f0 = _mm_unpacklo_epi32(lo, hi);
                const __m128i f1 = _mm_unpackhi_epi32(lo, hi);
                const __m256i f = _mm256_set_m128i(f1, f0);
                const __m256i c4 = _mm256_slli_epi32(c, 2);
                const __m256i f2 = _mm256_add_epi8(f, f);
                return _mm256_add_epi8(_mm256_add_epi8(c4, f), f2);
            } else if constexpr (CODE == 4) {
                const __m256i u = _mm256_set_m128i(_mm_set1_epi32((int) wf[2 * rp + 1]),
                                                   _mm_set1_epi32((int) wf[2 * rp + 0]));
                const __m256i sh = _mm256_set_epi32(6, 4, 2, 0, 6, 4, 2, 0);
                const __m256i f = _mm256_and_si256(_mm256_srlv_epi32(u, sh), _mm256_set1_epi32(0x03030303));
                return _mm256_add_epi8(c, _mm256_slli_epi32(f, 2));
            } else {
                // CODE == 5 (t5): 3 words per group of 8 steps (1 group = 2 tile rows)
                const uint32_t w0 = wf[3 * rp + 0];
                const uint32_t w1 = wf[3 * rp + 1];
                const uint32_t w2 = wf[3 * rp + 2];
                const __m256i uA = _mm256_set_epi32((int) w1, (int) w0, (int) w2, (int) w2, (int) w1, (int) w1, (int) w0, (int) w0);
                const __m256i shA = _mm256_set_epi32(7, 6, 3, 0, 3, 0, 3, 0);
                const __m256i mA = _mm256_set_epi32(0x01010101, 0x03030303, 0x07070707, 0x07070707,
                                                    0x07070707, 0x07070707, 0x07070707, 0x07070707);
                const __m256i fA = _mm256_and_si256(_mm256_srlv_epi32(uA, shA), mA);

                const __m256i uB = _mm256_set_epi32((int) w2, (int) w1, 0, 0, 0, 0, 0, 0);
                const __m256i shB = _mm256_set_epi32(5, 4, 0, 0, 0, 0, 0, 0);
                const __m256i mB = _mm256_set_epi32(0x06060606, 0x04040404, 0, 0, 0, 0, 0, 0);
                const __m256i fB = _mm256_and_si256(_mm256_srlv_epi32(uB, shB), mB);

                const __m256i f = _mm256_or_si256(fA, fB);
                const __m256i c4 = _mm256_slli_epi32(c, 2);
                const __m256i f7 = _mm256_sub_epi8(_mm256_slli_epi32(f, 3), f);
                return _mm256_add_epi8(c4, f7);
            }
        }
    } else if constexpr (CODE == 3) {
        // t3p5: L=24, kS_c=6, W_c=12, B_c=384
        const int t0 = rp * 8;
        const __m256i x = _mm256_set_epi32(
            (int) tile_window_fast(tw, 12, 384, (t0 + 8) * 6, 24),
            (int) tile_window_fast(tw, 12, 384, (t0 + 7) * 6, 24),
            (int) tile_window_fast(tw, 12, 384, (t0 + 6) * 6, 24),
            (int) tile_window_fast(tw, 12, 384, (t0 + 5) * 6, 24),
            (int) tile_window_fast(tw, 12, 384, (t0 + 4) * 6, 24),
            (int) tile_window_fast(tw, 12, 384, (t0 + 3) * 6, 24),
            (int) tile_window_fast(tw, 12, 384, (t0 + 2) * 6, 24),
            (int) tile_window_fast(tw, 12, 384, (t0 + 1) * 6, 24));
        const __m256i A = _mm256_mullo_epi32(x, vK0);
        const __m256i c = _mm256_add_epi32(_mm256_and_si256(A, m0f), _mm256_and_si256(_mm256_srli_epi32(A, 4), m0f));
        const uint32_t* wf = tw + 12;
        const __m256i u = _mm256_set_m128i(_mm_set1_epi32((int) wf[2 * rp + 1]),
                                           _mm_set1_epi32((int) wf[2 * rp + 0]));
        const __m256i sh = _mm256_set_epi32(6, 4, 2, 0, 6, 4, 2, 0);
        const __m256i f = _mm256_and_si256(_mm256_srlv_epi32(u, sh), _mm256_set1_epi32(0x03030303));
        return _mm256_add_epi8(c, _mm256_slli_epi32(f, 2));
    } else {
        // t2p5 (CODE=1, kS=10, W=20, B=640) or t3 (CODE=2, kS=12, W=24, B=768)
        constexpr int kS = (CODE == 1) ? 10 : 12;
        constexpr int nw = (CODE == 1) ? 20 : 24;
        constexpr int B = nw * 32;
        const int t0 = rp * 8;
        const __m256i x = _mm256_set_epi32(
            (int) tile_window_fast(tw, nw, B, (t0 + 8) * kS, 32),
            (int) tile_window_fast(tw, nw, B, (t0 + 7) * kS, 32),
            (int) tile_window_fast(tw, nw, B, (t0 + 6) * kS, 32),
            (int) tile_window_fast(tw, nw, B, (t0 + 5) * kS, 32),
            (int) tile_window_fast(tw, nw, B, (t0 + 4) * kS, 32),
            (int) tile_window_fast(tw, nw, B, (t0 + 3) * kS, 32),
            (int) tile_window_fast(tw, nw, B, (t0 + 2) * kS, 32),
            (int) tile_window_fast(tw, nw, B, (t0 + 1) * kS, 32));
        const __m256i vSyAvK = _mm256_set_epi32((int) 0xEF93FDEDu, (int) 0x1CBE79B1u, (int) 0x1721C301u, (int) 0x229C08B7u,
                                                (int) 0xEF93FDEDu, (int) 0x1CBE79B1u, (int) 0x1721C301u, (int) 0x229C08B7u);
        const __m256i r1 = _mm256_mullo_epi32(x, vSyAvK);
        const __m256i y = _mm256_and_si256(r1, _mm256_set1_epi32((int) 0x87878787u));
        return _mm256_add_epi32(r1, _mm256_add_epi32(y, _mm256_slli_epi32(y, 4)));
    }
}

template <int CODE>
inline __m256i dot_2rows_m1(__m256i vq, __m256i va_bcast, __m256i va_abs_bcast, __m256i vacc) noexcept {
    if constexpr (CODE == 3 || CODE == 4) {
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i p16 = _mm256_maddubs_epi16(vq, va_bcast);
        return _mm256_add_epi32(vacc, _mm256_madd_epi16(p16, ones16));
    } else if constexpr (CODE == 5 || CODE == 6) {
        constexpr int8_t bias = (CODE == 5) ? 114 : 113;
        const __m256i vbias = _mm256_set1_epi8(bias);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i vq_s = _mm256_sub_epi8(vq, vbias);
        const __m256i p16 = _mm256_maddubs_epi16(va_abs_bcast, _mm256_sign_epi8(vq_s, va_bcast));
        return _mm256_add_epi32(vacc, _mm256_madd_epi16(p16, ones16));
    } else {
        // CODE == 0, 1, 2: exact 16-bit signed×unsigned dot (both halves of 128-bit lanes)
        const __m256i vzero = _mm256_setzero_si256();
        const __m256i vq_lo = _mm256_unpacklo_epi8(vq, vzero);
        const __m256i vq_hi = _mm256_unpackhi_epi8(vq, vzero);
        const __m256i sign_a = _mm256_cmpgt_epi8(vzero, va_bcast);
        const __m256i va_lo = _mm256_unpacklo_epi8(va_bcast, sign_a);
        const __m256i va_hi = _mm256_unpackhi_epi8(va_bcast, sign_a);
        return _mm256_add_epi32(vacc, _mm256_add_epi32(_mm256_madd_epi16(vq_lo, va_lo), _mm256_madd_epi16(vq_hi, va_hi)));
    }
}

template <int CODE>
void matvec_a8_rows_avx2_t(const void* streams, const uint16_t* s_row, float unit,
                           int K, const int8_t* const* a_tok, const int8_t* const* a_abs_tok,
                           const float* inv_s_tok, const int32_t* sum_a_tok,
                           int nt, float* const* out, int r0, int r1) {
    const auto& spec = kFitqCodes[CODE];
    const int64_t c256_orig = spec.centre256;
    const int64_t bias = (CODE == 5) ? 114LL : (CODE == 6 ? 113LL : 0LL);
    const int64_t c256 = c256_orig - 256LL * bias;
    const int kt_count = K / 16;
    const uint32_t* base_w = static_cast<const uint32_t*>(streams);
    const size_t tile_words = (size_t) spec.W;

    for (int tr = r0 / 16; tr < r1 / 16; ++tr) {
        const int row0 = tr * 16;
        const uint32_t* tr_base = base_w + (size_t) tr * (size_t) kt_count * tile_words;

        // Specialized zero-spill 1-token chunks when nt is small/odd or process 4-token batches in L1
        int t0 = 0;
        while (t0 < nt) {
            const int rem = nt - t0;
            if (rem == 1) {
                const int8_t* a0 = a_tok[t0];
                const int8_t* aa0 = a_abs_tok ? a_abs_tok[t0] : nullptr;
                __m256i vacc0 = _mm256_setzero_si256(), vacc1 = _mm256_setzero_si256();
                __m256i vacc2 = _mm256_setzero_si256(), vacc3 = _mm256_setzero_si256();
                __m256i vacc4 = _mm256_setzero_si256(), vacc5 = _mm256_setzero_si256();
                __m256i vacc6 = _mm256_setzero_si256(), vacc7 = _mm256_setzero_si256();

                for (int kt = 0; kt < kt_count; ++kt) {
                    const uint32_t* tw = tr_base + (size_t) kt * tile_words;
                    if (kt + 2 < kt_count) _mm_prefetch((const char*) (tw + 2 * tile_words), _MM_HINT_T0);
                    const int k0 = kt * 16;
                    const __m256i va_bcast = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (a0 + k0)));
                    __m256i va_abs_bcast = _mm256_setzero_si256();
                    if constexpr (CODE == 5 || CODE == 6) {
                        va_abs_bcast = aa0
                            ? _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (aa0 + k0)))
                            : _mm256_abs_epi8(va_bcast);
                    }
                    vacc0 = dot_2rows_m1<CODE>(decode_2rows_avx2<CODE>(tw, 0), va_bcast, va_abs_bcast, vacc0);
                    vacc1 = dot_2rows_m1<CODE>(decode_2rows_avx2<CODE>(tw, 1), va_bcast, va_abs_bcast, vacc1);
                    vacc2 = dot_2rows_m1<CODE>(decode_2rows_avx2<CODE>(tw, 2), va_bcast, va_abs_bcast, vacc2);
                    vacc3 = dot_2rows_m1<CODE>(decode_2rows_avx2<CODE>(tw, 3), va_bcast, va_abs_bcast, vacc3);
                    vacc4 = dot_2rows_m1<CODE>(decode_2rows_avx2<CODE>(tw, 4), va_bcast, va_abs_bcast, vacc4);
                    vacc5 = dot_2rows_m1<CODE>(decode_2rows_avx2<CODE>(tw, 5), va_bcast, va_abs_bcast, vacc5);
                    vacc6 = dot_2rows_m1<CODE>(decode_2rows_avx2<CODE>(tw, 6), va_bcast, va_abs_bcast, vacc6);
                    vacc7 = dot_2rows_m1<CODE>(decode_2rows_avx2<CODE>(tw, 7), va_bcast, va_abs_bcast, vacc7);
                }

                const float inv_s = inv_s_tok[t0];
                const int64_t csa = c256 * (int64_t) sum_a_tok[t0];
                const __m256i vaccs[8] = {vacc0, vacc1, vacc2, vacc3, vacc4, vacc5, vacc6, vacc7};
                for (int rp = 0; rp < 8; ++rp) {
                    const int r_lo = row0 + 2 * rp;
                    const int r_hi = r_lo + 1;
                    const int32_t d_lo = hsum_epi32_128(_mm256_castsi256_si128(vaccs[rp]));
                    const int32_t d_hi = hsum_epi32_128(_mm256_extracti128_si256(vaccs[rp], 1));
                    const float rs_lo = unit * kernels::f32_from_f16(s_row[r_lo]) * (1.0f / 256.0f);
                    const float rs_hi = unit * kernels::f32_from_f16(s_row[r_hi]) * (1.0f / 256.0f);
                    out[t0][r_lo] = (float) (256LL * (int64_t) d_lo - csa) * inv_s * rs_lo;
                    out[t0][r_hi] = (float) (256LL * (int64_t) d_hi - csa) * inv_s * rs_hi;
                }
                t0 += 1;
            } else {
                // Zero-spill multi-token path: decode each tile in blocks of 32 once into L1 (8 KB),
                // then accumulate 2 tokens x 4 row-pairs (8 YMM accumulators) at a time.
                const int m = std::min(64, rem);
                alignas(32) int32_t acc[16][64];
                for (int lr = 0; lr < 16; ++lr) {
                    std::memset(acc[lr], 0, (size_t) m * sizeof(int32_t));
                }
                constexpr int kKtBlk = 32;
                alignas(32) __m256i qblk[kKtBlk][8];

                for (int kt0 = 0; kt0 < kt_count; kt0 += kKtBlk) {
                    const int kb = std::min(kKtBlk, kt_count - kt0);
                    for (int k = 0; k < kb; ++k) {
                        const uint32_t* tw = tr_base + (size_t) (kt0 + k) * tile_words;
                        if (k + 2 < kb) _mm_prefetch((const char*) (tw + 2 * tile_words), _MM_HINT_T0);
                        for (int rp = 0; rp < 8; ++rp) qblk[k][rp] = decode_2rows_avx2<CODE>(tw, rp);
                    }

                    for (int rp0 = 0; rp0 < 8; rp0 += 4) {
                        int ti = 0;
                        for (; ti + 1 < m; ti += 2) {
                            const int tg0 = t0 + ti, tg1 = t0 + ti + 1;
                            const int8_t* const a0 = a_tok[tg0];
                            const int8_t* const a1 = a_tok[tg1];
                            const int8_t* const aa0 = a_abs_tok ? a_abs_tok[tg0] : nullptr;
                            const int8_t* const aa1 = a_abs_tok ? a_abs_tok[tg1] : nullptr;
                            __m256i v00 = _mm256_setzero_si256(), v01 = _mm256_setzero_si256();
                            __m256i v02 = _mm256_setzero_si256(), v03 = _mm256_setzero_si256();
                            __m256i v10 = _mm256_setzero_si256(), v11 = _mm256_setzero_si256();
                            __m256i v12 = _mm256_setzero_si256(), v13 = _mm256_setzero_si256();

                            for (int k = 0; k < kb; ++k) {
                                const int k0 = (kt0 + k) * 16;
                                const __m256i* qp = qblk[k] + rp0;

                                const __m256i va0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (a0 + k0)));
                                __m256i vaa0 = _mm256_setzero_si256();
                                if constexpr (CODE == 5 || CODE == 6) {
                                    vaa0 = aa0
                                        ? _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (aa0 + k0)))
                                        : _mm256_abs_epi8(va0);
                                }
                                v00 = dot_2rows_m1<CODE>(qp[0], va0, vaa0, v00);
                                v01 = dot_2rows_m1<CODE>(qp[1], va0, vaa0, v01);
                                v02 = dot_2rows_m1<CODE>(qp[2], va0, vaa0, v02);
                                v03 = dot_2rows_m1<CODE>(qp[3], va0, vaa0, v03);

                                const __m256i va1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (a1 + k0)));
                                __m256i vaa1 = _mm256_setzero_si256();
                                if constexpr (CODE == 5 || CODE == 6) {
                                    vaa1 = aa1
                                        ? _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (aa1 + k0)))
                                        : _mm256_abs_epi8(va1);
                                }
                                v10 = dot_2rows_m1<CODE>(qp[0], va1, vaa1, v10);
                                v11 = dot_2rows_m1<CODE>(qp[1], va1, vaa1, v11);
                                v12 = dot_2rows_m1<CODE>(qp[2], va1, vaa1, v12);
                                v13 = dot_2rows_m1<CODE>(qp[3], va1, vaa1, v13);
                            }

                            const __m256i v0s[4] = {v00, v01, v02, v03};
                            const __m256i v1s[4] = {v10, v11, v12, v13};
                            for (int r = 0; r < 4; ++r) {
                                const int lr = 2 * (rp0 + r);
                                acc[lr + 0][ti + 0] += hsum_epi32_128(_mm256_castsi256_si128(v0s[r]));
                                acc[lr + 1][ti + 0] += hsum_epi32_128(_mm256_extracti128_si256(v0s[r], 1));
                                acc[lr + 0][ti + 1] += hsum_epi32_128(_mm256_castsi256_si128(v1s[r]));
                                acc[lr + 1][ti + 1] += hsum_epi32_128(_mm256_extracti128_si256(v1s[r], 1));
                            }
                        }
                        if (ti < m) {
                            const int tg = t0 + ti;
                            const int8_t* const a0 = a_tok[tg];
                            const int8_t* const aa0 = a_abs_tok ? a_abs_tok[tg] : nullptr;
                            __m256i v0 = _mm256_setzero_si256(), v1 = _mm256_setzero_si256();
                            __m256i v2 = _mm256_setzero_si256(), v3 = _mm256_setzero_si256();
                            for (int k = 0; k < kb; ++k) {
                                const int k0 = (kt0 + k) * 16;
                                const __m256i* qp = qblk[k] + rp0;
                                const __m256i va0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (a0 + k0)));
                                __m256i vaa0 = _mm256_setzero_si256();
                                if constexpr (CODE == 5 || CODE == 6) {
                                    vaa0 = aa0
                                        ? _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (aa0 + k0)))
                                        : _mm256_abs_epi8(va0);
                                }
                                v0 = dot_2rows_m1<CODE>(qp[0], va0, vaa0, v0);
                                v1 = dot_2rows_m1<CODE>(qp[1], va0, vaa0, v1);
                                v2 = dot_2rows_m1<CODE>(qp[2], va0, vaa0, v2);
                                v3 = dot_2rows_m1<CODE>(qp[3], va0, vaa0, v3);
                            }
                            const __m256i vs[4] = {v0, v1, v2, v3};
                            for (int r = 0; r < 4; ++r) {
                                const int lr = 2 * (rp0 + r);
                                acc[lr + 0][ti] += hsum_epi32_128(_mm256_castsi256_si128(vs[r]));
                                acc[lr + 1][ti] += hsum_epi32_128(_mm256_extracti128_si256(vs[r], 1));
                            }
                        }
                    }
                }

                for (int lr = 0; lr < 16; ++lr) {
                    const int row = row0 + lr;
                    const float rs = unit * kernels::f32_from_f16(s_row[row]) * (1.0f / 256.0f);
                    for (int ti = 0; ti < m; ++ti) {
                        const int tg = t0 + ti;
                        const int64_t centered = 256LL * (int64_t) acc[lr][ti] - c256 * (int64_t) sum_a_tok[tg];
                        out[tg][row] = (float) centered * inv_s_tok[tg] * rs;
                    }
                }
                t0 += m;
            }
        }
    }
}

}  // namespace

void hadamard_inplace_avx2(float* v, int n, int block) noexcept {
    if (block <= 1) return;
    const float inv_sqrt = 1.0f / std::sqrt((float) block);
    const __m256 vscale = _mm256_set1_ps(inv_sqrt);
    const __m256 neg1 = _mm256_set_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f);
    const __m256 neg2 = _mm256_set_ps(-0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f);
    const __m256 neg4 = _mm256_set_ps(-0.0f, -0.0f, -0.0f, -0.0f, 0.0f, 0.0f, 0.0f, 0.0f);

    for (int base = 0; base < n; base += block) {
        float* p = v + base;
        if (block < 8) {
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
            continue;
        }
        // Fast AVX2 pass for stages len = 1, 2, 4 in YMM registers
        for (int i = 0; i < block; i += 8) {
            __m256 r = _mm256_loadu_ps(p + i);
            fwht_8(r, neg1, neg2, neg4);
            if (block == 8) r = _mm256_mul_ps(r, vscale);
            _mm256_storeu_ps(p + i, r);
        }
        if (block == 8) continue;

        for (int len = 8; len < block; len <<= 1) {
            const bool last = (len << 1) == block;
            for (int i = 0; i < block; i += (len << 1)) {
                for (int j = 0; j < len; j += 8) {
                    const __m256 va = _mm256_loadu_ps(p + i + j);
                    const __m256 vb = _mm256_loadu_ps(p + i + j + len);
                    __m256 s = _mm256_add_ps(va, vb);
                    __m256 d = _mm256_sub_ps(va, vb);
                    if (last) {
                        s = _mm256_mul_ps(s, vscale);
                        d = _mm256_mul_ps(d, vscale);
                    }
                    _mm256_storeu_ps(p + i + j, s);
                    _mm256_storeu_ps(p + i + j + len, d);
                }
            }
        }
    }
}

void rotate_in_avx2(const float* src, float* dst, int n, int block, const uint32_t* sign_bits) noexcept {
    if (block <= 1 || sign_bits == nullptr) {
        if (dst != src) std::memcpy(dst, src, (size_t) n * sizeof(float));
        return;
    }
    const uint8_t* sbytes = reinterpret_cast<const uint8_t*>(sign_bits);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m256 sm = sign_mask8(sbytes[i >> 3]);
        _mm256_storeu_ps(dst + i, _mm256_xor_ps(v, sm));
    }
    for (; i < n; ++i) {
        const float sg = ((sign_bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
        dst[i] = src[i] * sg;
    }
    hadamard_inplace_avx2(dst, n, block);
}

void rotate_out_inplace_avx2(float* v, int n, int block, const uint32_t* sign_bits) noexcept {
    if (block <= 1) return;
    hadamard_inplace_avx2(v, n, block);
    if (sign_bits == nullptr) return;
    const uint8_t* sbytes = reinterpret_cast<const uint8_t*>(sign_bits);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 cur = _mm256_loadu_ps(v + i);
        const __m256 sm = sign_mask8(sbytes[i >> 3]);
        _mm256_storeu_ps(v + i, _mm256_xor_ps(cur, sm));
    }
    for (; i < n; ++i) {
        if ((sign_bits[i >> 5] >> (i & 31)) & 1u) v[i] = -v[i];
    }
}

float quant_act_a8_avx2(const float* x_rot, int n, int8_t* a, int8_t* a_abs, int32_t* sum_a) noexcept {
    const __m256 sign_clear = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_set1_ps(1e-8f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 abs_v = _mm256_andnot_ps(sign_clear, _mm256_loadu_ps(x_rot + i));
        vmax = _mm256_max_ps(vmax, abs_v);
    }
    float amax = std::max(1e-8f, hmax_ps(vmax));
    for (; i < n; ++i) amax = std::max(amax, std::fabs(x_rot[i]));

    const float scale = 127.0f / amax;
    const __m256 vscale = _mm256_set1_ps(scale);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax_i = _mm256_set1_epi32(127);
    __m256i vsum = _mm256_setzero_si256();
    int32_t s_tail = 0;

    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i + 0), vscale));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i + 8), vscale));
        q0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax_i, q0));
        q1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax_i, q1));
        vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(q0, q1));
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        const __m128i lo = _mm256_castsi256_si128(p16);
        const __m128i hi = _mm256_extracti128_si256(p16, 1);
        const __m128i p8 = _mm_packs_epi16(lo, hi);
        _mm_storeu_si128((__m128i*) (a + i), p8);
        if (a_abs) _mm_storeu_si128((__m128i*) (a_abs + i), _mm_abs_epi8(p8));
    }
    int32_t sum_total = (int32_t) hsum_epi32(vsum) + s_tail;
    for (; i < n; ++i) {
        const int qi = std::max(-127, std::min(127, (int) std::nearbyint(x_rot[i] * scale)));
        a[i] = (int8_t) qi;
        if (a_abs) a_abs[i] = (int8_t) (qi < 0 ? -qi : qi);
        sum_total += qi;
    }
    if (sum_a) *sum_a = sum_total;
    return amax / 127.0f;
}

void matvec_a8_rows_avx2(int code_idx, const void* streams, const uint16_t* s_row, float unit,
                         int K, const int8_t* const* a_tok, const int8_t* const* a_abs_tok,
                         const float* inv_s_tok, const int32_t* sum_a_tok,
                         int nt, float* const* out, int r0, int r1) {
    if (r0 >= r1 || nt <= 0) return;
    switch (code_idx) {
        case 0: matvec_a8_rows_avx2_t<0>(streams, s_row, unit, K, a_tok, a_abs_tok, inv_s_tok, sum_a_tok, nt, out, r0, r1); return;
        case 1: matvec_a8_rows_avx2_t<1>(streams, s_row, unit, K, a_tok, a_abs_tok, inv_s_tok, sum_a_tok, nt, out, r0, r1); return;
        case 2: matvec_a8_rows_avx2_t<2>(streams, s_row, unit, K, a_tok, a_abs_tok, inv_s_tok, sum_a_tok, nt, out, r0, r1); return;
        case 3: matvec_a8_rows_avx2_t<3>(streams, s_row, unit, K, a_tok, a_abs_tok, inv_s_tok, sum_a_tok, nt, out, r0, r1); return;
        case 4: matvec_a8_rows_avx2_t<4>(streams, s_row, unit, K, a_tok, a_abs_tok, inv_s_tok, sum_a_tok, nt, out, r0, r1); return;
        case 5: matvec_a8_rows_avx2_t<5>(streams, s_row, unit, K, a_tok, a_abs_tok, inv_s_tok, sum_a_tok, nt, out, r0, r1); return;
        case 6: matvec_a8_rows_avx2_t<6>(streams, s_row, unit, K, a_tok, a_abs_tok, inv_s_tok, sum_a_tok, nt, out, r0, r1); return;
        default: {
            const uint8_t* u8 = static_cast<const uint8_t*>(streams);
            for (int r = r0; r < r1; ++r) {
                const uint8_t* row = u8 + (size_t) r * (size_t) K;
                const float sr = kernels::f32_from_f16(s_row[r]);
                for (int t = 0; t < nt; ++t) {
                    const int8_t* a = a_tok[t];
                    __m256i vacc = _mm256_setzero_si256();
                    int k = 0;
                    for (; k + 16 <= K; k += 16) {
                        const __m256i va16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (a + k)));
                        const __m256i vq16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (row + k)));
                        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(vq16, va16));
                    }
                    int64_t acc = hsum_epi32(vacc);
                    for (; k < K; ++k) acc += (int64_t) a[k] * (int64_t) row[k];
                    acc -= 128LL * (int64_t) sum_a_tok[t];
                    out[t][r] = (float) acc * inv_s_tok[t] * sr;
                }
            }
            return;
        }
    }
}

}  // namespace basalt::kernels::cpu::fitq_detail
