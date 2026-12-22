// include/basalt/kernels/cpu/fitq_cpu.hpp - FITQ (Fewest-Instruction Trellis Quantization, format 1.0) on the CPU.
//
// Normative specification: FORMAT.md (container version 1, snapshot "1.0").
// Supports all 7 FITQ trellis code types (t2, t2p5, t3, t3p5, t4, t5, t6), plain8 rotated matrices,
// packedrow / int8row lookup tables, variable Hadamard block rotations (rot_in 1..4096, rot_out 1..128),
// and self-contained routed expert blobs (including per-expert mixed code types inside a layer).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

struct NativeFmt;

inline constexpr int kFitqTypeBase = 200;       ///< matrix/expert type ids: 200..207 (t2..t6, plain8)
inline constexpr int kFitqRowTypeBase = 210;    ///< lookup-table row type ids: 210..217 (packedrow t2..t6, int8row)
inline constexpr int kFitqMaxRotIn = 4096;      ///< §7.2 must-support input rotation block limit
inline constexpr int kFitqMaxRotOut = 128;      ///< §7.2 must-support output rotation block limit
inline constexpr int kFitqMaxWidth = 8192;      ///< widest supported activation vector on CPU
inline constexpr uint32_t kFitqBlobMagic = 0x51544946u;  ///< 'FITQ'

enum class FitqCode : uint16_t {
    T2     = 0,
    T2P5   = 1,
    T3     = 2,
    T3P5   = 3,
    T4     = 4,
    T5     = 5,
    T6     = 6,
    Plain8 = 7,
};

struct FitqCodeSpec {
    const char* name;
    int bits_x2;        ///< 4, 5, 6, 7, 8, 10, 12, 16 (2 * bpw)
    int V;              ///< values per step (4 for all trellis codes)
    int L;              ///< coarse state window bits (24 or 32)
    int kS;             ///< total stream bits per step
    int W;              ///< u32 words per 16x16 (256-value) tile
    int32_t centre256;  ///< centre = centre256 / 256.0
    int kS_c;           ///< split-trellis coarse bits per step (0 for monolithic)
    int f_bits;         ///< split-trellis fine bits per value (0 for monolithic)
    int is_q2;          ///< 1 for Q2 (t3p5), 0 for Q3 (t4, t5, t6)
    uint32_t sc;        ///< coarse multiplier
    uint32_t delta;     ///< fine multiplier
};

inline constexpr FitqCodeSpec kFitqCodes[8] = {
    {"t2",     4,  4, 32,  8, 16, 32347, 0, 0, 0, 0u, 0u},
    {"t2p5",   5,  4, 32, 10, 20, 32347, 0, 0, 0, 0u, 0u},
    {"t3",     6,  4, 32, 12, 24, 32347, 0, 0, 0, 0u, 0u},
    {"t3p5",   7,  4, 24, 14, 28,  5376, 6, 2, 1, 1u, 4u},
    {"t4",     8,  4, 32, 16, 32,  7296, 8, 2, 0, 1u, 4u},
    {"t5",    10,  4, 32, 20, 40, 29312, 8, 3, 0, 4u, 7u},
    {"t6",    12,  4, 32, 24, 48, 28800, 8, 4, 0, 4u, 3u},
    {"plain8", 16, 4,  0, 32, 64, 32768, 0, 0, 0, 0u, 0u},
};

/// Whether `type` is a FITQ matrix / routed-expert type id (200..207).
inline constexpr bool fitq_supported(int type) noexcept {
    return type >= kFitqTypeBase && type <= kFitqTypeBase + 7;
}
/// Whether `type` is a FITQ lookup-table row type id (210..217).
inline constexpr bool fitq_row_supported(int type) noexcept {
    return type >= kFitqRowTypeBase && type <= kFitqRowTypeBase + 7;
}
inline constexpr int fitq_code_index(int type) noexcept {
    return fitq_supported(type) ? (type - kFitqTypeBase) : (fitq_row_supported(type) ? (type - kFitqRowTypeBase) : -1);
}
inline constexpr bool fitq_valid_rot(int b, int dim, int max_b) noexcept {
    return b >= 1 && b <= max_b && (b & (b - 1)) == 0 && dim > 0 && (dim % b) == 0;
}

/// Bytes of a [N, K] matrix's `streams` (or `u8` for plain8) payload. N and K must be multiples of 16.
inline constexpr size_t fitq_matrix_stream_bytes(int code_idx, int64_t N, int64_t K) noexcept {
    if (code_idx < 0 || code_idx > 7) return 0;
    if (code_idx == 7) return (size_t) N * (size_t) K;
    return (size_t) (N / 16) * (size_t) (K / 16) * (size_t) kFitqCodes[code_idx].W * 4u;
}

/// u32 words per `packedrow` table row of `d` values (`d` multiple of 32).
inline constexpr size_t fitq_packedrow_words(int code_idx, int d) noexcept {
    if (code_idx < 0 || code_idx > 6 || d <= 0 || (d & 31) != 0) return 0;
    const auto& c = kFitqCodes[code_idx];
    const size_t nfull = (size_t) (d / 256);
    const size_t r = (size_t) (d % 256);
    const size_t w_tail = r ? ((r / 4u) * (size_t) c.kS + 31u) / 32u : 0u;
    return nfull * (size_t) c.W + w_tail;
}

/// Bytes per stored FITQ table row in `.basalt`: `[fp16 scale (2 B) | payload]`.
/// For `packedrow` (210..216): 2 + 4 * fitq_packedrow_words(code_idx, d).
/// For `int8row` (217): 2 + d.
inline constexpr size_t fitq_table_row_bytes(int row_type, int d) noexcept {
    if (!fitq_row_supported(row_type) || d <= 0) return 0;
    const int idx = row_type - kFitqRowTypeBase;
    if (idx == 7) return 2u + (size_t) d;
    return 2u + 4u * fitq_packedrow_words(idx, d);
}

inline constexpr size_t fitq_align16(size_t n) noexcept { return (n + 15u) & ~(size_t) 15u; }

/// 64-byte self-describing header at offset 0 of every FITQ routed-expert blob.
/// Allows mixed per-expert code types, units, and rotation blocks inside a uniform-slot layer.
struct alignas(16) FitqExpertHeader {
    uint32_t magic;          ///< kFitqBlobMagic ('FITQ')
    uint16_t gu_code;        ///< actual FitqCode (0..7) for gate_up [2*n_ff, n_embd]
    uint16_t d_code;         ///< actual FitqCode (0..7) for down    [n_embd, n_ff]
    uint16_t rot_in_gu;      ///< power of two dividing n_embd, 1..4096
    uint16_t rot_out_gu;     ///< power of two dividing 2*n_ff, 1..128
    uint16_t rot_in_d;       ///< power of two dividing n_ff,   1..4096
    uint16_t rot_out_d;      ///< power of two dividing n_embd, 1..128
    float unit_gu;           ///< exact fp32 unit for gate_up (1.0f for plain8)
    float unit_d;            ///< exact fp32 unit for down    (1.0f for plain8)
    uint32_t gu_streams_off;
    uint32_t d_streams_off;
    uint32_t gu_srow_off;    ///< fp16 [2 * n_ff]
    uint32_t d_srow_off;     ///< fp16 [n_embd]
    uint32_t gu_sin_off;     ///< u32 [ceil(n_embd / 32)]
    uint32_t gu_sout_off;    ///< u32 [ceil(2 * n_ff / 32)]
    uint32_t d_sin_off;      ///< u32 [ceil(n_ff / 32)]
    uint32_t d_sout_off;     ///< u32 [ceil(n_embd / 32)]
    uint32_t flags;          ///< bit 0: has gu_sin, bit 1: has gu_sout, bit 2: has d_sin, bit 3: has d_sout
    uint32_t reserved;
};
static_assert(sizeof(FitqExpertHeader) == 64);

/// Compute the deterministic layout offsets and total byte size of a FITQ routed-expert blob.
/// `gu_type` and `d_type` are the layer's slot-sizing FITQ types (max bitrate in the layer).
inline FitqExpertHeader fitq_expert_blob_plan(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                                              size_t* total_bytes) noexcept {
    FitqExpertHeader h{};
    h.magic = kFitqBlobMagic;
    const int gidx = fitq_code_index(gu_type);
    const int didx = fitq_code_index(d_type);
    h.gu_code = (uint16_t) (gidx >= 0 ? gidx : 0);
    h.d_code = (uint16_t) (didx >= 0 ? didx : 0);
    h.rot_in_gu = 1;
    h.rot_out_gu = 1;
    h.rot_in_d = 1;
    h.rot_out_d = 1;
    h.unit_gu = 1.0f;
    h.unit_d = 1.0f;

    size_t off = sizeof(FitqExpertHeader);
    h.gu_streams_off = (uint32_t) off;
    off += fitq_align16(fitq_matrix_stream_bytes(h.gu_code, 2 * n_ff, n_embd));
    h.d_streams_off = (uint32_t) off;
    off += fitq_align16(fitq_matrix_stream_bytes(h.d_code, n_embd, n_ff));
    h.gu_srow_off = (uint32_t) off;
    off += fitq_align16((size_t) (2 * n_ff) * 2u);
    h.d_srow_off = (uint32_t) off;
    off += fitq_align16((size_t) n_embd * 2u);
    h.gu_sin_off = (uint32_t) off;
    off += fitq_align16((size_t) ((n_embd + 31) / 32) * 4u);
    h.gu_sout_off = (uint32_t) off;
    off += fitq_align16((size_t) ((2 * n_ff + 31) / 32) * 4u);
    h.d_sin_off = (uint32_t) off;
    off += fitq_align16((size_t) ((n_ff + 31) / 32) * 4u);
    h.d_sout_off = (uint32_t) off;
    off += fitq_align16((size_t) ((n_embd + 31) / 32) * 4u);

    if (total_bytes) *total_bytes = off;
    return h;
}
inline size_t fitq_expert_blob_bytes(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    size_t total = 0;
    (void) fitq_expert_blob_plan(gu_type, d_type, n_embd, n_ff, &total);
    return total;
}

/// §6.6 reference pad-bit check: returns 0 iff nvals > 0, nvals % 32 == 0, and all pad bits are 0.
int fitq_check_pad_bits(int code_idx, const uint32_t* w, int nvals) noexcept;

/// §6.6 reference ring decoder: decode one ring of `nvals` values (32*m; 256 for a 16x16 tile) into `q[nvals]`.
void fitq_decode_ring(int code_idx, const uint32_t* w, int nvals, uint8_t* q) noexcept;

/// Decode a single 16x16 tile (256 values in row-major tile order) into `q[256]`.
inline void fitq_decode_tile(int code_idx, const uint32_t* w, uint8_t q[256]) noexcept {
    fitq_decode_ring(code_idx, w, 256, q);
}

/// §6.7 exact rotated weight from decoded `q`, `unit` (fp32), and `s_row` (fp16 bits).
float fitq_packed_weight(int code_idx, uint8_t q, float unit, uint16_t s_row) noexcept;

/// §5.3 / §5.6 lookup-table row decoder (`FITQR_T2..T6` or `FITQR_INT8ROW`):
/// `row` is `[fp16 scale (2 B) | payload]`, `unit` is the tensor's fp32 unit (ignored for int8row).
void fitq_dequant_table_row(int row_type, const uint8_t* row, int d, float unit, float* out) noexcept;

/// §7.1 Sylvester-Hadamard transform on consecutive blocks of size `block` (power of 2 dividing `n`).
/// In place; multiplies each block by H_block (1 / sqrt(block)).
void fitq_hadamard_inplace(float* v, int n, int block) noexcept;

/// §7.1 forward rotation R(x) = had_b(sigma * x) into `dst` (may alias `src`).
void fitq_rotate_in(const float* src, float* dst, int n, int block, const uint32_t* sign_bits) noexcept;

/// §7.1 inverse rotation R^-1(y) = sigma * had_b(y) in place.
void fitq_rotate_out_inplace(float* v, int n, int block, const uint32_t* sign_bits) noexcept;

/// §9.2 / §9.3 A8 activation quantization of an already-rotated vector `x_rot[n]` into int8 `a[n]`.
/// Returns `amax / 127.0f` and writes `sum_a = sum_j a[j]`.
float fitq_quant_act_a8(const float* x_rot, int n, int8_t* a, int32_t* sum_a) noexcept;

/// Exact original-basis dequantization of a FITQ matrix [N, K] into row-major fp32 `out[N * K]`.
/// Uses fp64 for the Hadamard un-rotation per §7.4.
void fitq_dequant_matrix_orig(int code_idx, const void* streams, const uint16_t* s_row, float unit,
                              int N, int K, int rot_in, int rot_out,
                              const uint32_t* sign_in, const uint32_t* sign_out, float* out);

/// Pre-rotated, A8-quantized input activation for one token in an expert gate/up projection.
struct alignas(64) FitqActA8 {
    float inv_s = 0.0f;
    int32_t sum_a = 0;
    int8_t a[kFitqMaxWidth];
    int8_t a_abs[kFitqMaxWidth];
};

/// Header stored at offset 0 of SplitBufMulti::hq[t] for FITQ down activations:
/// [FitqDownActHdr (16B) | int8 a[align16(n_ff)] | int8 a_abs[align16(n_ff)]].
struct alignas(16) FitqDownActHdr {
    float inv_s = 0.0f;
    int32_t sum_a = 0;
    uint32_t reserved0 = 0;
    uint32_t reserved1 = 0;
};

/// Routed-expert CPU execution matching Basalt's NativeFmt / ExpertPool contract:
/// computes SwiGLU/GELU(gate(x), up(x)) over rows [r0, r1) (multiples of 16) for `nt` tokens.
void fitq_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                  float* const* ff, int r0, int r1);

/// Computes down(h) over rows [r0, r1) (multiples of 16) for `nt` tokens.
void fitq_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                    float* const* out, int r0, int r1);

/// Hoisted per-expert gate/up input rotation + A8 quantization (called once per expert per batch or slice).
void fitq_prep_gu_act_range(const NativeFmt& f, const uint8_t* blob, const float* const* x, int t0, int t1,
                            FitqActA8* dst);
void fitq_prep_gu_act(const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, FitqActA8* dst);

/// Parallel worker gate/up slice on 16-row multiples using pre-quantized `ax[0..nt-1]`, writing pre-rot_out g and u.
void fitq_gu_rows_raw(const NativeFmt& f, const uint8_t* blob, const FitqActA8* ax, int nt,
                      float* const* g_out, float* const* u_out, int r0, int r1);

/// Once-per-expert epilogue in ExpertPool::native_quantize: rot_out_gu^-1 + SwiGLU/GELU + rot_in_d + A8 quant into `hq`.
void fitq_gu_finish_swiglu_quant_h(const NativeFmt& f, const uint8_t* blob, int nt,
                                   float* const* g, float* const* u, uint8_t* const* hq);

/// Parallel worker down slice using pre-quantized `hq[0..nt-1]` (FitqDownActHdr layout).
void fitq_down_rows_a8(const NativeFmt& f, const uint8_t* blob, const uint8_t* const* hq, int nt,
                       float* const* out, int r0, int r1);

namespace fitq_detail {
void hadamard_inplace_avx2(float* v, int n, int block) noexcept;
void rotate_in_avx2(const float* src, float* dst, int n, int block, const uint32_t* sign_bits) noexcept;
void rotate_out_inplace_avx2(float* v, int n, int block, const uint32_t* sign_bits) noexcept;
float quant_act_a8_avx2(const float* x_rot, int n, int8_t* a, int8_t* a_abs, int32_t* sum_a) noexcept;
void matvec_a8_rows_avx2(int code_idx, const void* streams, const uint16_t* s_row, float unit,
                         int K, const int8_t* const* a_tok, const int8_t* const* a_abs_tok,
                         const float* inv_s_tok, const int32_t* sum_a_tok,
                         int nt, float* const* out, int r0, int r1);
}  // namespace fitq_detail

}  // namespace basalt::kernels::cpu
