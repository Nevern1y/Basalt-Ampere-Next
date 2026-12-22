// tests/kernels/fitq_parity.cu - FITQ 1.0 conformance (FORMAT.md §6.8) and GPU vs CPU parity test on sm_86/sm_89.
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace bk = basalt::kernels;

namespace {

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

int test_spec_vectors() {
    struct Vec {
        int code;
        const char* name;
        uint32_t unit_bits;
        int want_sum;
        uint32_t want_check;
        uint32_t w0_bits;
        uint32_t w1_bits;
    };
    const Vec vecs[7] = {
        {0, "t2",   0x3C99E99Bu, 32953, 0x0043D88Eu, 0xBF2DADD8u, 0x3E824B99u},
        {1, "t2p5", 0x3CA84241u, 31815, 0x003F11F1u, 0x3E17B545u, 0xBE8D6D5Du},
        {2, "t3",   0x3CAB35F1u, 33981, 0x0040FF36u, 0x3F5553CDu, 0x3EA2C4EEu},
        {3, "t3p5", 0x3E14F4B8u,  5395, 0x000A6906u, 0xBF3A2642u, 0xBEADBD4Fu},
        {4, "t4",   0x3DF62ACFu,  7444, 0x000E8E63u, 0x3E0F8FFFu, 0x3DCD16DAu},
        {5, "t5",   0x3D073D59u, 29464, 0x00395CEAu, 0xBD4ACF58u, 0x3E5BB5F4u},
        {6, "t6",   0x3D16A4F8u, 29236, 0x0038D490u, 0xBE03C81Cu, 0xBCFB0341u},
    };
    uint32_t words[48];
    uint32_t seed = 0x12345678u;
    for (int i = 0; i < 48; ++i) words[i] = xorshift32(seed);

    for (const Vec& v : vecs) {
        uint8_t q[256];
        cpu::fitq_decode_tile(v.code, words, q);
        int sum = 0;
        uint32_t chk = 0;
        for (int p = 0; p < 256; ++p) {
            sum += q[p];
            chk += (uint32_t) (p + 1) * (uint32_t) q[p];
        }
        if (sum != v.want_sum || chk != v.want_check) {
            std::fprintf(stderr, "FAIL spec vector %s: sum=%d (want %d), chk=%08X (want %08X)\n",
                         v.name, sum, v.want_sum, chk, v.want_check);
            return 1;
        }
        float unit = 0.0f;
        std::memcpy(&unit, &v.unit_bits, 4);
        const float w0 = cpu::fitq_packed_weight(v.code, q[0], unit, 0x3555u);
        const float w1 = cpu::fitq_packed_weight(v.code, q[1], unit, 0x3555u);
        uint32_t b0 = 0, b1 = 0;
        std::memcpy(&b0, &w0, 4);
        std::memcpy(&b1, &w1, 4);
        if (b0 != v.w0_bits || b1 != v.w1_bits) {
            std::fprintf(stderr, "FAIL spec weights %s: w0=%08X (want %08X), w1=%08X (want %08X)\n",
                         v.name, b0, v.w0_bits, b1, v.w1_bits);
            return 1;
        }
        // All-zero invariant
        uint32_t zeros[48] = {};
        cpu::fitq_decode_tile(v.code, zeros, q);
        for (int p = 0; p < 256; ++p) {
            if (q[p] != 0) {
                std::fprintf(stderr, "FAIL all-zero invariant %s at p=%d (q=%u)\n", v.name, p, q[p]);
                return 1;
            }
        }
    }

    // Short ring pad-bit checks (t2p5 ring 32, t3p5 ring 32)
    uint32_t r25[3] = {0x87985AA5u, 0x155B24A3u, 0x48200000u};
    if (cpu::fitq_check_pad_bits(1, r25, 32) != 0) { std::fprintf(stderr, "FAIL t2p5 pad ok\n"); return 1; }
    uint8_t q32[32];
    cpu::fitq_decode_ring(1, r25, 32, q32);
    int s32 = 0;
    for (int i = 0; i < 32; ++i) s32 += q32[i];
    if (s32 != 3584) { std::fprintf(stderr, "FAIL t2p5 ring 32 sum=%d\n", s32); return 1; }
    r25[2] |= 1u;
    if (cpu::fitq_check_pad_bits(1, r25, 32) == 0) { std::fprintf(stderr, "FAIL t2p5 pad bad\n"); return 1; }

    uint32_t r35[4] = {0x87985AA5u, 0x155B0000u, 0x4820F4C4u, 0x81B3AC98u};
    if (cpu::fitq_check_pad_bits(3, r35, 32) != 0) { std::fprintf(stderr, "FAIL t3p5 pad ok\n"); return 1; }
    cpu::fitq_decode_ring(3, r35, 32, q32);
    s32 = 0;
    for (int i = 0; i < 32; ++i) s32 += q32[i];
    if (s32 != 633) { std::fprintf(stderr, "FAIL t3p5 ring 32 sum=%d\n", s32); return 1; }
    r35[1] |= 1u;
    if (cpu::fitq_check_pad_bits(3, r35, 32) == 0) { std::fprintf(stderr, "FAIL t3p5 pad bad\n"); return 1; }

    std::printf("PASS FORMAT.md §6.8 spec vectors (7 code types + all-zero + short rings)\n");
    return 0;
}

int test_single_matrix_gpu_parity() {
    const int N = 128, K = 256, nt = 3;
    const int rots_in[4] = {1, 64, 128, 256};
    const int rots_out[4] = {1, 16, 64, 128};
    uint32_t rng = 0xCAFEBABEu;

    std::vector<float> h_x((size_t) nt * K);
    for (float& v : h_x) v = ((float) (xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;

    float* d_x = nullptr;
    float* d_y = nullptr;
    check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    check_cuda(cudaMalloc(&d_y, (size_t) nt * N * sizeof(float)), "malloc d_y");
    check_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy x");

    for (int code = 0; code <= 7; ++code) {
        const int rot_in = rots_in[code & 3];
        const int rot_out = rots_out[(code >> 1) & 3];
        const float unit = code == 7 ? 1.0f : 0.05f + 0.01f * code;
        const size_t sbytes = cpu::fitq_matrix_stream_bytes(code, N, K);

        std::vector<uint8_t> h_streams(sbytes);
        for (size_t i = 0; i < sbytes; i += 4) {
            const uint32_t w = xorshift32(rng);
            std::memcpy(h_streams.data() + i, &w, std::min<size_t>(4, sbytes - i));
        }
        std::vector<uint16_t> h_srow(N);
        for (int r = 0; r < N; ++r) h_srow[r] = f32_to_f16_bits(0.15f + 0.002f * (r % 31));
        std::vector<uint32_t> h_sin((K + 31) / 32);
        std::vector<uint32_t> h_sout((N + 31) / 32);
        for (uint32_t& w : h_sin) w = xorshift32(rng);
        for (uint32_t& w : h_sout) w = xorshift32(rng);

        // CPU reference via exact original-basis matrix vs A8 rotated path
        std::vector<float> y_cpu((size_t) nt * N, 0.0f);
        std::vector<float> W_orig((size_t) N * K);
        cpu::fitq_dequant_matrix_orig(code, h_streams.data(), h_srow.data(), unit, N, K, rot_in, rot_out,
                                      rot_in > 1 ? h_sin.data() : nullptr,
                                      rot_out > 1 ? h_sout.data() : nullptr, W_orig.data());
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int c = 0; c < K; ++c) acc += (double) W_orig[(size_t) r * K + c] * (double) h_x[(size_t) t * K + c];
                y_cpu[(size_t) t * N + r] = (float) acc;
            }
        }

        void* d_streams = nullptr;
        uint16_t* d_srow = nullptr;
        uint32_t* d_sin = nullptr;
        uint32_t* d_sout = nullptr;
        check_cuda(cudaMalloc(&d_streams, sbytes), "malloc streams");
        check_cuda(cudaMalloc(&d_srow, N * sizeof(uint16_t)), "malloc srow");
        check_cuda(cudaMalloc(&d_sin, h_sin.size() * 4), "malloc sin");
        check_cuda(cudaMalloc(&d_sout, h_sout.size() * 4), "malloc sout");
        check_cuda(cudaMemcpy(d_streams, h_streams.data(), sbytes, cudaMemcpyHostToDevice), "copy streams");
        check_cuda(cudaMemcpy(d_srow, h_srow.data(), N * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy srow");
        check_cuda(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice), "copy sin");
        check_cuda(cudaMemcpy(d_sout, h_sout.data(), h_sout.size() * 4, cudaMemcpyHostToDevice), "copy sout");

        bk::fitq_matvec_a8_gpu(code, d_streams, d_srow, unit, N, K, rot_in, rot_out,
                               rot_in > 1 ? d_sin : nullptr, rot_out > 1 ? d_sout : nullptr,
                               d_x, nt, d_y, nullptr);
        check_cuda(cudaDeviceSynchronize(), "sync single matvec");

        std::vector<float> y_gpu((size_t) nt * N);
        check_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy y");

        // Compare A8 GPU vs FP64 A16 original-basis reference (A8 quantization error <= ~1.5% RMS)
        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < y_gpu.size(); ++i) {
            const double d = (double) y_gpu[i] - (double) y_cpu[i];
            err2 += d * d;
            ref2 += (double) y_cpu[i] * (double) y_cpu[i];
        }
        const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-12));
        if (rel_rms > 0.025) {
            std::fprintf(stderr, "FAIL GPU A8 vs FP64 ref code=%s (rot=%d/%d): rel_rms=%.5f\n",
                         cpu::kFitqCodes[code].name, rot_in, rot_out, rel_rms);
            return 1;
        }
        std::printf("  code=%-6s rot=(%3d,%3d) A8-GPU vs FP64-A16 rel_rms=%.5f OK\n",
                    cpu::kFitqCodes[code].name, rot_in, rot_out, rel_rms);

        cudaFree(d_streams);
        cudaFree(d_srow);
        cudaFree(d_sin);
        cudaFree(d_sout);
    }
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}

int test_grouped_moe_and_prefill_parity() {
    const int64_t n_embd = 256, n_ff = 128;
    const int n_experts = 4;  // heterogeneous mixed code types inside one grouped launch!
    const int gu_codes[4] = {0, 3, 5, 7};   // t2, t3p5, t5, plain8
    const int d_codes[4]  = {2, 4, 6, 1};   // t3, t4, t6, t2p5
    const int layer_gu_type = cpu::kFitqTypeBase + 7;  // max slot size (plain8)
    const int layer_d_type = cpu::kFitqTypeBase + 6;   // max slot size (t6)

    cpu::NativeFmt fmt{};
    std::string err;
    if (!cpu::native_fmt(layer_gu_type, layer_d_type, n_embd, n_ff, fmt, err)) {
        std::fprintf(stderr, "FAIL native_fmt(FITQ): %s\n", err.c_str());
        return 1;
    }
    const auto L = bk::fitq_expert_layout(layer_gu_type, layer_d_type, n_embd, n_ff);
    if (L.bytes != fmt.bytes) {
        std::fprintf(stderr, "FAIL blob size mismatch: GPU=%zu CPU=%zu\n", L.bytes, fmt.bytes);
        return 1;
    }

    uint32_t rng = 0x13572468u;
    std::vector<std::vector<uint8_t>> h_blobs(n_experts, std::vector<uint8_t>(L.bytes, 0));
    std::vector<void*> d_blobs(n_experts, nullptr);
    for (int e = 0; e < n_experts; ++e) {
        size_t tot = 0;
        cpu::FitqExpertHeader h = cpu::fitq_expert_blob_plan(layer_gu_type, layer_d_type, n_embd, n_ff, &tot);
        h.gu_code = (uint16_t) gu_codes[e];
        h.d_code = (uint16_t) d_codes[e];
        h.rot_in_gu = 256;
        h.rot_out_gu = 64;
        h.rot_in_d = 128;
        h.rot_out_d = 128;
        h.unit_gu = gu_codes[e] == 7 ? 1.0f : 0.04f;
        h.unit_d = d_codes[e] == 7 ? 1.0f : 0.04f;
        h.flags = 0xFu;

        uint8_t* b = h_blobs[e].data();
        std::memcpy(b, &h, sizeof(h));
        auto fill_rand = [&](uint32_t off, size_t bytes) {
            for (size_t i = 0; i < bytes; i += 4) {
                const uint32_t w = xorshift32(rng);
                std::memcpy(b + off + i, &w, std::min<size_t>(4, bytes - i));
            }
        };
        fill_rand(h.gu_streams_off, cpu::fitq_matrix_stream_bytes(h.gu_code, 2 * n_ff, n_embd));
        fill_rand(h.d_streams_off, cpu::fitq_matrix_stream_bytes(h.d_code, n_embd, n_ff));
        for (int r = 0; r < 2 * n_ff; ++r) {
            const uint16_t s = f32_to_f16_bits(0.05f + 0.001f * (r % 17));
            std::memcpy(b + h.gu_srow_off + 2 * r, &s, 2);
        }
        for (int r = 0; r < n_embd; ++r) {
            const uint16_t s = f32_to_f16_bits(0.05f + 0.001f * (r % 19));
            std::memcpy(b + h.d_srow_off + 2 * r, &s, 2);
        }
        fill_rand(h.gu_sin_off, (size_t) ((n_embd + 31) / 32) * 4);
        fill_rand(h.gu_sout_off, (size_t) ((2 * n_ff + 31) / 32) * 4);
        fill_rand(h.d_sin_off, (size_t) ((n_ff + 31) / 32) * 4);
        fill_rand(h.d_sout_off, (size_t) ((n_embd + 31) / 32) * 4);

        check_cuda(cudaMalloc(&d_blobs[e], L.bytes), "malloc blob");
        check_cuda(cudaMemcpy(d_blobs[e], b, L.bytes, cudaMemcpyHostToDevice), "copy blob");
    }

    // 4 tokens, 6 active (token, expert) entries across the 4 heterogeneous experts
    const int n_tok = 4, n_ent = 6;
    std::vector<float> h_x((size_t) n_tok * n_embd);
    for (float& v : h_x) v = ((float) (xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f);

    const unsigned long long h_grp_ptr[4] = {
        (unsigned long long) d_blobs[0], (unsigned long long) d_blobs[1],
        (unsigned long long) d_blobs[2], (unsigned long long) d_blobs[3]
    };
    const int32_t h_grp_start[5] = {0, 2, 3, 5, 6};
    const int32_t h_ng = 4;
    const int32_t h_ent_tok[6] = {0, 2, 1, 0, 3, 2};
    const int32_t h_ent_dst[6] = {0, 1, 2, 3, 4, 5};

    // CPU reference (exact A8 path in fitq_cpu.cpp)
    std::vector<float> h_out_cpu((size_t) n_ent * n_embd, 0.0f);
    for (int g = 0; g < n_experts; ++g) {
        const int e0 = h_grp_start[g], e1 = h_grp_start[g + 1], m = e1 - e0;
        std::vector<const float*> xp(m);
        std::vector<std::vector<float>> ff_buf(m, std::vector<float>(n_ff));
        std::vector<float*> ffp(m);
        std::vector<const float*> hhp(m);
        std::vector<float*> op(m);
        for (int i = 0; i < m; ++i) {
            xp[i] = h_x.data() + (size_t) h_ent_tok[e0 + i] * n_embd;
            ffp[i] = ff_buf[i].data();
            hhp[i] = ff_buf[i].data();
            op[i] = h_out_cpu.data() + (size_t) h_ent_dst[e0 + i] * n_embd;
        }
        cpu::fitq_gu_rows(fmt, h_blobs[g].data(), xp.data(), m, ffp.data(), 0, (int) n_ff);
        cpu::fitq_down_rows(fmt, h_blobs[g].data(), hhp.data(), m, op.data(), 0, (int) n_embd);
    }

    // GPU grouped launch
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_ng = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    const size_t scr_bytes = bk::fitq_expert_scratch_bytes(n_ent, n_embd, n_ff);
    check_cuda(cudaMalloc(&d_grp_ptr, sizeof(h_grp_ptr)), "malloc grp_ptr");
    check_cuda(cudaMalloc(&d_grp_start, sizeof(h_grp_start)), "malloc grp_start");
    check_cuda(cudaMalloc(&d_ng, sizeof(int32_t)), "malloc ng");
    check_cuda(cudaMalloc(&d_ent_dst, sizeof(h_ent_dst)), "malloc dst");
    check_cuda(cudaMalloc(&d_ent_tok, sizeof(h_ent_tok)), "malloc tok");
    check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    check_cuda(cudaMalloc(&d_out, h_out_cpu.size() * sizeof(float)), "malloc out");
    check_cuda(cudaMalloc(&d_scr, scr_bytes), "malloc scr");
    check_cuda(cudaMemcpy(d_grp_ptr, h_grp_ptr, sizeof(h_grp_ptr), cudaMemcpyHostToDevice), "cp ptr");
    check_cuda(cudaMemcpy(d_grp_start, h_grp_start, sizeof(h_grp_start), cudaMemcpyHostToDevice), "cp start");
    check_cuda(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice), "cp ng");
    check_cuda(cudaMemcpy(d_ent_dst, h_ent_dst, sizeof(h_ent_dst), cudaMemcpyHostToDevice), "cp dst");
    check_cuda(cudaMemcpy(d_ent_tok, h_ent_tok, sizeof(h_ent_tok), cudaMemcpyHostToDevice), "cp tok");
    check_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cp x");

    bk::fitq_expert_grouped(L, d_grp_ptr, d_grp_start, d_ng, d_ent_dst, d_ent_tok,
                            n_experts, n_ent, d_x, d_scr, d_out, nullptr, n_experts);
    check_cuda(cudaDeviceSynchronize(), "sync grouped");

    std::vector<float> h_out_gpu(h_out_cpu.size());
    check_cuda(cudaMemcpy(h_out_gpu.data(), d_out, h_out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp out");

    float max_abs = 0.0f;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < h_out_gpu.size(); ++i) {
        const float d = std::fabs(h_out_gpu[i] - h_out_cpu[i]);
        max_abs = std::max(max_abs, d);
        err2 += (double) d * (double) d;
        ref2 += (double) h_out_cpu[i] * (double) h_out_cpu[i];
    }
    const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-12));
    if (rel_rms > 1e-4) {
        std::fprintf(stderr, "FAIL grouped MoE GPU vs CPU parity: max_abs=%.6g rel_rms=%.6g\n", max_abs, rel_rms);
        return 1;
    }
    std::printf("PASS grouped heterogeneous FITQ MoE GPU vs CPU parity: max_abs=%.3e rel_rms=%.3e\n", max_abs, rel_rms);

    // Prefill FP16 original-basis multi-expert dequant parity
    uint16_t* d_dq_gu[4] = {};
    uint16_t* d_dq_dn[4] = {};
    const void* bd[4] = {d_blobs[0], d_blobs[1], d_blobs[2], d_blobs[3]};
    for (int e = 0; e < 4; ++e) {
        check_cuda(cudaMalloc(&d_dq_gu[e], (size_t) (2 * n_ff) * n_embd * sizeof(uint16_t)), "malloc dq_gu");
        check_cuda(cudaMalloc(&d_dq_dn[e], (size_t) n_embd * n_ff * sizeof(uint16_t)), "malloc dq_dn");
    }
    bk::fitq_dequant_gu_f16_multi(L, bd, d_dq_gu, 4, nullptr);
    bk::fitq_dequant_down_f16_multi(L, bd, d_dq_dn, 4, nullptr);
    check_cuda(cudaDeviceSynchronize(), "sync dequant");

    for (int e = 0; e < 4; ++e) {
        cpu::FitqExpertHeader h;
        std::memcpy(&h, h_blobs[e].data(), sizeof(h));
        std::vector<float> ref_gu((size_t) (2 * n_ff) * n_embd);
        cpu::fitq_dequant_matrix_orig(h.gu_code, h_blobs[e].data() + h.gu_streams_off,
                                      reinterpret_cast<const uint16_t*>(h_blobs[e].data() + h.gu_srow_off),
                                      h.unit_gu, (int) (2 * n_ff), (int) n_embd, h.rot_in_gu, h.rot_out_gu,
                                      reinterpret_cast<const uint32_t*>(h_blobs[e].data() + h.gu_sin_off),
                                      reinterpret_cast<const uint32_t*>(h_blobs[e].data() + h.gu_sout_off),
                                      ref_gu.data());
        std::vector<uint16_t> got_gu((size_t) (2 * n_ff) * n_embd);
        check_cuda(cudaMemcpy(got_gu.data(), d_dq_gu[e], got_gu.size() * 2, cudaMemcpyDeviceToHost), "cp dq_gu");

        double de2 = 0.0, dr2 = 0.0;
        for (int r = 0; r < n_ff; ++r) {
            for (int c = 0; c < n_embd; ++c) {
                const float g_got = bk::f32_from_f16(got_gu[(size_t) (2 * r) * n_embd + c]);
                const float u_got = bk::f32_from_f16(got_gu[(size_t) (2 * r + 1) * n_embd + c]);
                const float g_ref = ref_gu[(size_t) r * n_embd + c];
                const float u_ref = ref_gu[(size_t) (n_ff + r) * n_embd + c];
                de2 += (double) (g_got - g_ref) * (g_got - g_ref) + (double) (u_got - u_ref) * (u_got - u_ref);
                dr2 += (double) g_ref * g_ref + (double) u_ref * u_ref;
            }
        }
        const double dq_rms = std::sqrt(de2 / std::max(dr2, 1e-12));
        if (dq_rms > 2e-3) {
            std::fprintf(stderr, "FAIL prefill fp16 dequant gu expert %d: rel_rms=%.5f\n", e, dq_rms);
            return 1;
        }
        cudaFree(d_dq_gu[e]);
        cudaFree(d_dq_dn[e]);
        cudaFree(d_blobs[e]);
    }
    std::printf("PASS prefill multi-expert FITQ fp16 dequant parity (4 heterogeneous experts)\n");

    cudaFree(d_grp_ptr);
    cudaFree(d_grp_start);
    cudaFree(d_ng);
    cudaFree(d_ent_dst);
    cudaFree(d_ent_tok);
    cudaFree(d_x);
    cudaFree(d_out);
    cudaFree(d_scr);
    return 0;
}

int test_qwen4_a3b_moe_and_pool_parity() {
    // Full Qwen4-35B-A3B geometry (n_embd=2048, n_ff=512), 5 heterogeneous experts with ne = 1, 2, 3, 4, 5!
    const int64_t n_embd = 2048, n_ff = 512;
    const int n_experts = 5;
    const int gu_codes[5] = {6, 5, 4, 3, 2};    // t6, t5, t4, t3p5, t3
    const int d_codes[5]  = {5, 6, 4, 7, 3};    // t5, t6, t4, plain8, t3p5
    const int rin_gu[5]   = {2048, 1024, 512, 256, 128};
    const int rout_gu[5]  = {128, 64, 32, 16, 1};
    const int rin_d[5]    = {512, 256, 128, 64, 1};
    const int rout_d[5]   = {128, 64, 32, 16, 1};
    const int layer_gu_type = cpu::kFitqTypeBase + 6;
    const int layer_d_type = cpu::kFitqTypeBase + 7;

    cpu::NativeFmt fmt{};
    std::string err;
    if (!cpu::native_fmt(layer_gu_type, layer_d_type, n_embd, n_ff, fmt, err)) {
        std::fprintf(stderr, "FAIL native_fmt(a3b): %s\n", err.c_str());
        return 1;
    }
    const auto L = bk::fitq_expert_layout(layer_gu_type, layer_d_type, n_embd, n_ff);

    uint32_t rng = 0x2468ACE1u;
    std::vector<std::vector<uint8_t>> h_blobs(n_experts, std::vector<uint8_t>(L.bytes, 0));
    std::vector<void*> d_blobs(n_experts, nullptr);
    for (int e = 0; e < n_experts; ++e) {
        size_t tot = 0;
        cpu::FitqExpertHeader h = cpu::fitq_expert_blob_plan(layer_gu_type, layer_d_type, n_embd, n_ff, &tot);
        h.gu_code = (uint16_t) gu_codes[e];
        h.d_code = (uint16_t) d_codes[e];
        h.rot_in_gu = (uint16_t) rin_gu[e];
        h.rot_out_gu = (uint16_t) rout_gu[e];
        h.rot_in_d = (uint16_t) rin_d[e];
        h.rot_out_d = (uint16_t) rout_d[e];
        h.unit_gu = h.gu_code == 7 ? 1.0f : 0.03f;
        h.unit_d = h.d_code == 7 ? 1.0f : 0.03f;
        h.flags = 0xFu;

        uint8_t* b = h_blobs[e].data();
        std::memcpy(b, &h, sizeof(h));
        auto fill_rand = [&](uint32_t off, size_t bytes) {
            for (size_t i = 0; i < bytes; i += 4) {
                const uint32_t w = xorshift32(rng);
                std::memcpy(b + off + i, &w, std::min<size_t>(4, bytes - i));
            }
        };
        fill_rand(h.gu_streams_off, cpu::fitq_matrix_stream_bytes(h.gu_code, 2 * n_ff, n_embd));
        fill_rand(h.d_streams_off, cpu::fitq_matrix_stream_bytes(h.d_code, n_embd, n_ff));
        for (int r = 0; r < 2 * n_ff; ++r) {
            const uint16_t s = f32_to_f16_bits(0.05f + 0.001f * (r % 23));
            std::memcpy(b + h.gu_srow_off + 2 * r, &s, 2);
        }
        for (int r = 0; r < n_embd; ++r) {
            const uint16_t s = f32_to_f16_bits(0.05f + 0.001f * (r % 29));
            std::memcpy(b + h.d_srow_off + 2 * r, &s, 2);
        }
        fill_rand(h.gu_sin_off, (size_t) ((n_embd + 31) / 32) * 4);
        fill_rand(h.gu_sout_off, (size_t) ((2 * n_ff + 31) / 32) * 4);
        fill_rand(h.d_sin_off, (size_t) ((n_ff + 31) / 32) * 4);
        fill_rand(h.d_sout_off, (size_t) ((n_embd + 31) / 32) * 4);

        check_cuda(cudaMalloc(&d_blobs[e], L.bytes), "malloc a3b blob");
        check_cuda(cudaMemcpy(d_blobs[e], b, L.bytes, cudaMemcpyHostToDevice), "copy a3b blob");
    }

    const int n_tok = 6, n_ent = 15;   // group sizes: 1, 2, 3, 4, 5
    std::vector<float> h_x((size_t) n_tok * n_embd);
    for (float& v : h_x) v = ((float) (xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f);

    const unsigned long long h_grp_ptr[5] = {
        (unsigned long long) d_blobs[0], (unsigned long long) d_blobs[1],
        (unsigned long long) d_blobs[2], (unsigned long long) d_blobs[3],
        (unsigned long long) d_blobs[4]
    };
    const int32_t h_grp_start[6] = {0, 1, 3, 6, 10, 15};
    const int32_t h_ng = 5;
    const int32_t h_ent_tok[15] = {0, 1, 2, 0, 3, 4, 1, 2, 4, 5, 0, 2, 3, 4, 5};
    const int32_t h_ent_dst[15] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};

    // (a) Single-slice CPU reference
    std::vector<float> h_out_cpu((size_t) n_ent * n_embd, 0.0f);
    for (int g = 0; g < n_experts; ++g) {
        const int e0 = h_grp_start[g], e1 = h_grp_start[g + 1], m = e1 - e0;
        std::vector<const float*> xp(m);
        std::vector<std::vector<float>> ff_buf(m, std::vector<float>(n_ff));
        std::vector<float*> ffp(m);
        std::vector<const float*> hhp(m);
        std::vector<float*> op(m);
        for (int i = 0; i < m; ++i) {
            xp[i] = h_x.data() + (size_t) h_ent_tok[e0 + i] * n_embd;
            ffp[i] = ff_buf[i].data();
            hhp[i] = ff_buf[i].data();
            op[i] = h_out_cpu.data() + (size_t) h_ent_dst[e0 + i] * n_embd;
        }
        cpu::fitq_gu_rows(fmt, h_blobs[g].data(), xp.data(), m, ffp.data(), 0, (int) n_ff);
        cpu::fitq_down_rows(fmt, h_blobs[g].data(), hhp.data(), m, op.data(), 0, (int) n_embd);
    }

    // (b) ExpertPool multi-thread hoisted path (verifies 8-core GU/down splitting + hoisted A8 quant)
    std::vector<float> h_out_pool((size_t) n_ent * n_embd, 0.0f);
    {
        cpu::ExpertPool pool(7);
        cpu::ExpertJobMulti jobs[5] = {};
        for (int g = 0; g < n_experts; ++g) {
            const int e0 = h_grp_start[g], e1 = h_grp_start[g + 1], m = e1 - e0;
            jobs[g].blob = h_blobs[g].data();
            jobs[g].nt = m;
            for (int i = 0; i < m; ++i) {
                jobs[g].nact[i] = h_x.data() + (size_t) h_ent_tok[e0 + i] * n_embd;
                jobs[g].out[i] = h_out_pool.data() + (size_t) h_ent_dst[e0 + i] * n_embd;
            }
        }
        pool.run_split_multi_native(fmt, jobs, n_experts);
    }
    float pool_max_abs = 0.0f;
    for (size_t i = 0; i < h_out_cpu.size(); ++i) {
        pool_max_abs = std::max(pool_max_abs, std::fabs(h_out_pool[i] - h_out_cpu[i]));
    }
    if (pool_max_abs > 1e-5f) {
        std::fprintf(stderr, "FAIL ExpertPool FITQ vs direct CPU: max_abs=%.6g\n", pool_max_abs);
        return 1;
    }

    // (c) GPU grouped launch (exercises SMEM sm_a, ne=1/2/3/4/5, fused down+out)
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_ng = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    const size_t scr_bytes = bk::fitq_expert_scratch_bytes(n_ent, n_embd, n_ff);
    check_cuda(cudaMalloc(&d_grp_ptr, sizeof(h_grp_ptr)), "malloc a3b ptr");
    check_cuda(cudaMalloc(&d_grp_start, sizeof(h_grp_start)), "malloc a3b start");
    check_cuda(cudaMalloc(&d_ng, sizeof(int32_t)), "malloc a3b ng");
    check_cuda(cudaMalloc(&d_ent_dst, sizeof(h_ent_dst)), "malloc a3b dst");
    check_cuda(cudaMalloc(&d_ent_tok, sizeof(h_ent_tok)), "malloc a3b tok");
    check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc a3b x");
    check_cuda(cudaMalloc(&d_out, h_out_cpu.size() * sizeof(float)), "malloc a3b out");
    check_cuda(cudaMalloc(&d_scr, scr_bytes), "malloc a3b scr");
    check_cuda(cudaMemcpy(d_grp_ptr, h_grp_ptr, sizeof(h_grp_ptr), cudaMemcpyHostToDevice), "cp a3b ptr");
    check_cuda(cudaMemcpy(d_grp_start, h_grp_start, sizeof(h_grp_start), cudaMemcpyHostToDevice), "cp a3b start");
    check_cuda(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice), "cp a3b ng");
    check_cuda(cudaMemcpy(d_ent_dst, h_ent_dst, sizeof(h_ent_dst), cudaMemcpyHostToDevice), "cp a3b dst");
    check_cuda(cudaMemcpy(d_ent_tok, h_ent_tok, sizeof(h_ent_tok), cudaMemcpyHostToDevice), "cp a3b tok");
    check_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cp a3b x");

    bk::fitq_expert_grouped(L, d_grp_ptr, d_grp_start, d_ng, d_ent_dst, d_ent_tok,
                            n_experts, n_ent, d_x, d_scr, d_out, nullptr, n_experts);
    check_cuda(cudaDeviceSynchronize(), "sync a3b grouped");

    std::vector<float> h_out_gpu(h_out_cpu.size());
    check_cuda(cudaMemcpy(h_out_gpu.data(), d_out, h_out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp a3b out");

    float gpu_max_abs = 0.0f;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < h_out_gpu.size(); ++i) {
        const float d = std::fabs(h_out_gpu[i] - h_out_cpu[i]);
        gpu_max_abs = std::max(gpu_max_abs, d);
        err2 += (double) d * (double) d;
        ref2 += (double) h_out_cpu[i] * (double) h_out_cpu[i];
    }
    const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-12));
    if (rel_rms > 1e-4) {
        std::fprintf(stderr, "FAIL Qwen4-A3B FITQ GPU vs CPU parity: max_abs=%.6g rel_rms=%.6g\n", gpu_max_abs, rel_rms);
        return 1;
    }
    std::printf("PASS Qwen4-35B-A3B (2048x512, ne=1..5) ExpertPool (max_abs=%.2e) & GPU fused down+out (rel_rms=%.3e)\n",
                pool_max_abs, rel_rms);

    for (int e = 0; e < n_experts; ++e) cudaFree(d_blobs[e]);
    cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_ng); cudaFree(d_ent_dst); cudaFree(d_ent_tok);
    cudaFree(d_x); cudaFree(d_out); cudaFree(d_scr);
    return 0;
}

int test_fitq_prefill_mmq_parity() {
    // Verify both FITQ-MMQ CUDA (BN=32 & BN=64, x_is_f16=false & true, non-zero bounds[0], all 8 codes)
    // and multi-token ExpertPool CPU prefill fix (nt=1,7,16,32,64) against exact single-slice CPU ref.
    const int64_t n_embd = 2048, n_ff = 512;
    const int layer_gu_type = cpu::kFitqTypeBase + 6;
    const int layer_d_type = cpu::kFitqTypeBase + 7;

    cpu::NativeFmt fmt{};
    std::string err;
    if (!cpu::native_fmt(layer_gu_type, layer_d_type, n_embd, n_ff, fmt, err)) {
        std::fprintf(stderr, "FAIL native_fmt(mmq): %s\n", err.c_str());
        return 1;
    }
    const auto L = bk::fitq_expert_layout(layer_gu_type, layer_d_type, n_embd, n_ff);

    constexpr int n_experts = 8;
    const int gu_codes[n_experts] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int d_codes[n_experts]  = {7, 6, 5, 4, 3, 2, 1, 0};
    const int rots[n_experts]     = {128, 64, 32, 16, 128, 64, 16, 1};

    uint32_t rng = 0x9E3779B9u;
    std::vector<std::vector<uint8_t>> h_blobs(n_experts, std::vector<uint8_t>(L.bytes, 0));
    std::vector<const uint8_t*> d_blobs_ptr(n_experts, nullptr);
    std::vector<void*> d_blobs(n_experts, nullptr);
    for (int e = 0; e < n_experts; ++e) {
        size_t tot = 0;
        cpu::FitqExpertHeader h = cpu::fitq_expert_blob_plan(layer_gu_type, layer_d_type, n_embd, n_ff, &tot);
        h.gu_code = (uint16_t) gu_codes[e];
        h.d_code = (uint16_t) d_codes[e];
        h.rot_in_gu = (uint16_t) (e < 4 ? 2048 : 512);
        h.rot_out_gu = (uint16_t) rots[e];
        h.rot_in_d = (uint16_t) (e < 4 ? 512 : 256);
        h.rot_out_d = (uint16_t) rots[e];
        h.unit_gu = h.gu_code == 7 ? 1.0f : 0.03f;
        h.unit_d = h.d_code == 7 ? 1.0f : 0.03f;
        h.flags = 0xFu;

        uint8_t* b = h_blobs[e].data();
        std::memcpy(b, &h, sizeof(h));
        auto fill_rand = [&](uint32_t off, size_t bytes) {
            for (size_t i = 0; i < bytes; i += 4) {
                const uint32_t w = xorshift32(rng);
                std::memcpy(b + off + i, &w, std::min<size_t>(4, bytes - i));
            }
        };
        fill_rand(h.gu_streams_off, cpu::fitq_matrix_stream_bytes(h.gu_code, 2 * n_ff, n_embd));
        fill_rand(h.d_streams_off, cpu::fitq_matrix_stream_bytes(h.d_code, n_embd, n_ff));
        for (int r = 0; r < 2 * n_ff; ++r) {
            const uint16_t s = f32_to_f16_bits(0.05f + 0.001f * (r % 19));
            std::memcpy(b + h.gu_srow_off + 2 * r, &s, 2);
        }
        for (int r = 0; r < n_embd; ++r) {
            const uint16_t s = f32_to_f16_bits(0.05f + 0.001f * (r % 23));
            std::memcpy(b + h.d_srow_off + 2 * r, &s, 2);
        }
        fill_rand(h.gu_sin_off, (size_t) ((n_embd + 31) / 32) * 4);
        fill_rand(h.gu_sout_off, (size_t) ((2 * n_ff + 31) / 32) * 4);
        fill_rand(h.d_sin_off, (size_t) ((n_ff + 31) / 32) * 4);
        fill_rand(h.d_sout_off, (size_t) ((n_embd + 31) / 32) * 4);

        check_cuda(cudaMalloc(&d_blobs[e], L.bytes), "malloc mmq blob");
        check_cuda(cudaMemcpy(d_blobs[e], b, L.bytes, cudaMemcpyHostToDevice), "copy mmq blob");
        d_blobs_ptr[e] = static_cast<const uint8_t*>(d_blobs[e]);
    }

    // (1) ExpertPool multi-token CPU prefill parity (nt = 1, 2, 3, 5, 8 <= MAXT) across codes 7..3
    constexpr int pool_tok = 64;
    std::vector<float> h_x((size_t) pool_tok * n_embd);
    for (float& v : h_x) v = ((float) (xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f);
    std::vector<uint16_t> h_x16((size_t) pool_tok * n_embd);
    std::vector<float> h_x16_f32((size_t) pool_tok * n_embd);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x16[i] = f32_to_f16_bits(h_x[i]);
        h_x16_f32[i] = bk::f32_from_f16(h_x16[i]);
    }

    const int pool_nt[5] = {1, 2, 3, 5, 8};
    int pool_rows = 0;
    for (int i = 0; i < 5; ++i) pool_rows += pool_nt[i];
    std::vector<float> h_pool_ref((size_t) pool_rows * n_embd, 0.0f);
    std::vector<float> h_pool_got((size_t) pool_rows * n_embd, 0.0f);
    {
        int roff = 0;
        for (int g = 0; g < 5; ++g) {
            const int eidx = 7 - g;   // codes 7..3 and 0..4 mixed
            const int nt = pool_nt[g];
            std::vector<const float*> xp(nt);
            std::vector<std::vector<float>> ff(nt, std::vector<float>(n_ff));
            std::vector<float*> ffp(nt);
            std::vector<const float*> hhp(nt);
            std::vector<float*> op(nt);
            for (int t = 0; t < nt; ++t) {
                xp[t] = h_x.data() + (size_t) ((t * 5 + g) % pool_tok) * n_embd;
                ffp[t] = ff[t].data();
                hhp[t] = ff[t].data();
                op[t] = h_pool_ref.data() + (size_t) (roff + t) * n_embd;
            }
            cpu::fitq_gu_rows(fmt, h_blobs[eidx].data(), xp.data(), nt, ffp.data(), 0, (int) n_ff);
            cpu::fitq_down_rows(fmt, h_blobs[eidx].data(), hhp.data(), nt, op.data(), 0, (int) n_embd);
            roff += nt;
        }
        cpu::ExpertPool pool(7);
        cpu::ExpertJobMulti jobs[5] = {};
        roff = 0;
        for (int g = 0; g < 5; ++g) {
            const int eidx = 7 - g;
            const int nt = pool_nt[g];
            jobs[g].blob = h_blobs[eidx].data();
            jobs[g].nt = nt;
            for (int t = 0; t < nt; ++t) {
                jobs[g].nact[t] = h_x.data() + (size_t) ((t * 5 + g) % pool_tok) * n_embd;
                jobs[g].out[t] = h_pool_got.data() + (size_t) (roff + t) * n_embd;
            }
            roff += nt;
        }
        const auto t0 = std::chrono::steady_clock::now();
        pool.run_split_multi_native(fmt, jobs, 5);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        float max_abs = 0.0f;
        for (size_t i = 0; i < h_pool_ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(h_pool_got[i] - h_pool_ref[i]));
        }
        if (max_abs > 1e-5f) {
            std::fprintf(stderr, "FAIL ExpertPool prefill multi-token FITQ parity: max_abs=%.6g\n", max_abs);
            return 1;
        }
        std::printf("PASS ExpertPool prefill multi-token (nt=1,2,3,5,8): max_abs=%.2e (%.2f ms)\n", max_abs, ms);
    }

    // (2) FITQ-MMQ CUDA parity: Case 1 = BN=32, Case 2 = BN=64+FusedDown, Cases 3-4 = BN=128+FusedDown (codes 0..7)
    float *d_xf = nullptr, *d_gu = nullptr, *d_dm = nullptr;
    uint16_t* d_xh = nullptr;
    void *d_xq = nullptr, *d_hq = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr;
    const int64_t max_nr = 430;
    check_cuda(cudaMalloc(&d_xf, h_x.size() * sizeof(float)), "malloc mmq xf");
    check_cuda(cudaMalloc(&d_xh, h_x16.size() * sizeof(uint16_t)), "malloc mmq xh");
    check_cuda(cudaMalloc(&d_xq, bk::fitq_prefill_act_bytes(max_nr, n_embd)), "malloc mmq xq");
    check_cuda(cudaMalloc(&d_gu, (size_t) max_nr * (size_t) (2 * n_ff) * sizeof(float)), "malloc mmq gu");
    check_cuda(cudaMalloc(&d_hq, bk::fitq_prefill_act_bytes(max_nr, n_ff)), "malloc mmq hq");
    check_cuda(cudaMalloc(&d_dm, (size_t) max_nr * (size_t) n_embd * sizeof(float)), "malloc mmq dm");
    check_cuda(cudaMalloc(&d_bounds, 16 * sizeof(int32_t)), "malloc mmq bounds");
    check_cuda(cudaMalloc(&d_tok, (size_t) max_nr * sizeof(int32_t)), "malloc mmq tok");
    check_cuda(cudaMemcpy(d_xf, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cp mmq xf");
    check_cuda(cudaMemcpy(d_xh, h_x16.data(), h_x16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp mmq xh");

    struct Case {
        const char* name;
        int e0;
        int ne_list[4];
        int base_off;
    } cases[4] = {
        {"BN=32 codes 0..3",          0, {1, 5, 16, 32},    5},
        {"BN=64+FusedDown codes 4..7", 4, {33, 48, 57, 64},  7},
        {"BN=128+FusedDown codes 4..7", 4, {65, 128, 97, 137}, 3},
        {"BN=128+FusedDown codes 0..3", 0, {66, 71, 128, 130}, 9},
    };

    for (const Case& c : cases) {
        std::vector<int32_t> h_bounds(5, c.base_off);
        std::vector<int32_t> h_tok;
        int64_t maxr = 0;
        for (int q = 0; q < 4; ++q) {
            const int cnt = c.ne_list[q];
            maxr = std::max<int64_t>(maxr, cnt);
            h_bounds[q + 1] = h_bounds[q] + cnt;
            for (int r = 0; r < cnt; ++r) h_tok.push_back((int32_t) ((r * 7 + q * 3) % pool_tok));
        }
        const int64_t nr = h_bounds[4] - h_bounds[0];
        check_cuda(cudaMemcpy(d_bounds, h_bounds.data(), 5 * sizeof(int32_t), cudaMemcpyHostToDevice), "cp mmq b");
        check_cuda(cudaMemcpy(d_tok, h_tok.data(), (size_t) nr * sizeof(int32_t), cudaMemcpyHostToDevice), "cp mmq tok");

        for (bool is_f16 : {false, true}) {
            const float* ref_x_src = is_f16 ? h_x16_f32.data() : h_x.data();
            std::vector<float> h_cpu_ref((size_t) nr * n_embd, 0.0f);
            for (int q = 0; q < 4; ++q) {
                const int r0 = h_bounds[q] - h_bounds[0], cnt = c.ne_list[q];
                std::vector<const float*> xp(cnt);
                std::vector<std::vector<float>> ff(cnt, std::vector<float>(n_ff));
                std::vector<float*> ffp(cnt);
                std::vector<const float*> hhp(cnt);
                std::vector<float*> op(cnt);
                for (int r = 0; r < cnt; ++r) {
                    xp[r] = ref_x_src + (size_t) h_tok[r0 + r] * n_embd;
                    ffp[r] = ff[r].data();
                    hhp[r] = ff[r].data();
                    op[r] = h_cpu_ref.data() + (size_t) (r0 + r) * n_embd;
                }
                cpu::fitq_gu_rows(fmt, h_blobs[c.e0 + q].data(), xp.data(), cnt, ffp.data(), 0, (int) n_ff);
                cpu::fitq_down_rows(fmt, h_blobs[c.e0 + q].data(), hhp.data(), cnt, op.data(), 0, (int) n_embd);
            }

            bk::fitq_prefill_group(L, &d_blobs_ptr[c.e0], 4, d_bounds, d_tok, nr, maxr,
                                   is_f16 ? (const void*) d_xh : (const void*) d_xf, is_f16,
                                   d_xq, d_gu, d_hq, d_dm, nullptr);
            check_cuda(cudaDeviceSynchronize(), "sync fitq mmq");
            std::vector<float> h_gpu((size_t) nr * n_embd);
            check_cuda(cudaMemcpy(h_gpu.data(), d_dm, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp mmq dm");

            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < h_gpu.size(); ++i) {
                const double d = (double) h_gpu[i] - (double) h_cpu_ref[i];
                err2 += d * d;
                ref2 += (double) h_cpu_ref[i] * (double) h_cpu_ref[i];
            }
            const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-12));
            const double tol = 1e-4;
            if (rel_rms > tol || std::isnan(rel_rms)) {
                std::fprintf(stderr, "FAIL FITQ-MMQ (%s, f16=%d): rel_rms=%.6g > %.6g\n",
                             c.name, (int) is_f16, rel_rms, tol);
                return 1;
            }
            std::printf("PASS FITQ-MMQ (%s, f16=%d, nr=%lld): rel_rms=%.3e\n",
                        c.name, (int) is_f16, (long long) nr, rel_rms);
        }
    }

    for (int e = 0; e < n_experts; ++e) cudaFree(d_blobs[e]);
    cudaFree(d_xf); cudaFree(d_xh); cudaFree(d_xq); cudaFree(d_gu); cudaFree(d_hq); cudaFree(d_dm);
    cudaFree(d_bounds); cudaFree(d_tok);
    return 0;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (test_spec_vectors() != 0) return 1;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP GPU FITQ parity (no CUDA device)\n");
        return 77;
    }
    if (test_single_matrix_gpu_parity() != 0) return 1;
    if (test_grouped_moe_and_prefill_parity() != 0) return 1;
    if (test_qwen4_a3b_moe_and_pool_parity() != 0) return 1;
    if (test_fitq_prefill_mmq_parity() != 0) return 1;
    std::printf("ALL FITQ CONFORMANCE & GPU/CPU PARITY TESTS PASSED!\n");
    return 0;
}
