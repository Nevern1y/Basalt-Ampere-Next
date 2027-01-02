// tests/prefill/moe_mxfp4_i8_v2.cu - standalone gate for src/prefill/moe_mxfp4_i8_v2.cu: random products through the
// real Product interface.  Every correctness run compares three things: the v2 kernel against a CPU reference built
// from the same operands, the production kernel it replaces (`mxfp4_run', src/prefill/moe_mxfp4_i8.cu) against that
// same reference, and v2 against the production kernel.  Scales are powers of two and every 32-column dot is an
// int32 sum, so all three agree bit for bit: the gate is exact equality, and a non-finite result, a moved bit, or a
// value that drifted where the reference is near zero all fail.  Exit 77 without an sm_80 or newer GPU.
// Build and run: tests/prefill/moe_mxfp4_i8_v2.md.
//   moe_mxfp4_i8_v2_test M N K E seed [u [hexBn] | d | b [iters]]
//     u [hexBn]: uniform probe (A=1, SA=1, SB=128, Bn=hexBn), prints C[0][0..7] (expect K * value)
//     d: dump block (0,0,0) step-0 codes/scales and compare against Bn/SB (requires M=N=128, E=1)
//     b [iters]: timing only, against the production kernel (no reference, no gate)
//   moe_mxfp4_i8_v2_test r file.bin: replay a product captured from the live engine (cap_*.bin, any path): runs prod
//     and v2, compares both against the CPU reference decoded from the captured xq/W. ids are remapped to identity.
// A run with no mode is the registered ctest path: it gates two geometries, the default and the narrowest tile the
// kernel's own contract allows (its row stride must stay 8-byte aligned, so K=256), one multi-step pipeline and one
// single-step one.
#include "moe_mxfp4_i8_v2.hpp"
#include "moe_mxfp4_i8.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

using namespace basalt::prefill::mmq;

static const int kE2M1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static void gpu_err(const char* w) {
    cudaError_t e = cudaGetLastError();
    if (e) { printf("CUDA %s: %s\n", w, cudaGetErrorString(e)); exit(1); }
}

// replay a captured engine product: real activations (arbitrary FP32 scales) and real weights (full E8M0 range)
static int replay(const char* fname) {
    FILE* f = fopen(fname, "rb");
    if (!f) { printf("replay: cannot open %s\n", fname); return 2; }
    long long hdr[10];
    if (fread(hdr, 8, 10, f) != 10) { printf("replay: bad header\n"); return 2; }
    const int N = (int) hdr[0], K = (int) hdr[1], E = (int) hdr[2], M = (int) hdr[3];
    const long long ld = hdr[5], wtot = hdr[6], xtot = hdr[7];
    const int KB = K / 32, KS = K / 128;
    std::vector<int32_t> bounds(E + 1), ids(M);
    std::vector<uint8_t> w((size_t) wtot), xq((size_t) xtot);
    if (fread(bounds.data(), 4, E + 1, f) != (size_t) E + 1 || fread(ids.data(), 4, M, f) != (size_t) M ||
        fread(w.data(), 1, w.size(), f) != w.size() || fread(xq.data(), 1, xq.size(), f) != xq.size()) {
        printf("replay: truncated capture\n"); return 2;
    }
    fclose(f);
    printf("replay %s: %dx%dx%d E=%d total=%d ld=%lld\n", fname, M, N, K, E, M, ld);
    // bisection knobs: replace one side with benign synthetic data to localize the divergence
    if (const char* side = getenv("REPLAY_SYN")) {
        srand(7);
        if (strchr(side, 'a')) {   // synthetic activations: A=1, SA=1
            for (size_t i = 0; i < xq.size(); ++i) xq[i] = 0;
            for (int kb = 0; kb < KS; ++kb)
                for (int r = 0; r < M; ++r) {
                    uint8_t* blk = xq.data() + ((size_t) kb * M + r) * 144;
                    for (int q = 0; q < 4; ++q) reinterpret_cast<float*>(blk)[q] = 1.f;
                    for (int j = 0; j < 128; ++j) blk[16 + j] = 1;
                }
        }
        if (strchr(side, 'w')) {   // synthetic weights: codes 0x11, SB=128 for every 17-byte block of the row
            for (size_t i = 0; i < w.size(); ++i) {
                const int m = (int) (i % (KB * 17));
                w[i] = m % 17 == 0 ? (uint8_t) 128 : (uint8_t) 0x11;   // byte 17b is the block's E8M0 scale
            }
        }
        printf("  REPLAY_SYN=%s applied\n", side);
    }
    // CPU reference straight off the captured tensors; ids remapped to identity (dst row = gathered row)
    std::vector<float> Cref((size_t) M * N, 0.f);
    for (int e = 0; e < E; ++e)
        for (int r = bounds[e]; r < bounds[e + 1]; ++r)
            for (int n = 0; n < N; ++n) {
                const uint8_t* wrow = w.data() + ((size_t) e * N + n) * KB * 17;
                float acc = 0.f;
                for (int kb = 0; kb < KB; ++kb) {
                    const size_t blk = ((size_t) (kb / 4) * M + r) * 144;   // the 128-col block holding this 32-col one
                    const float* sa = reinterpret_cast<const float*>(xq.data() + blk) + (kb % 4);
                    const int8_t* aq = (const int8_t*) (xq.data() + blk + 16 + (kb % 4) * 32);
                    const uint8_t* codes = wrow + kb * 17 + 1;
                    int32_t sum = 0;
                    for (int k = 0; k < 32; ++k)
                        sum += (int) aq[k] * kE2M1[(codes[k & 15] >> ((k >= 16) * 4)) & 15];
                    acc += *sa * ldexpf(1.f, (int) wrow[kb * 17] - 128) * (float) sum;
                }
                Cref[(size_t) r * N + n] = acc;
            }
    // GPU: identity ids, two dst buffers
    std::vector<int32_t> idmap(M);
    for (int r = 0; r < M; ++r) idmap[r] = r;
    uint8_t *dxq, *dW; int32_t *dBounds, *dIds; float *dP, *dV;
    cudaMalloc(&dxq, xq.size()); cudaMalloc(&dW, w.size());
    cudaMalloc(&dBounds, (E + 1) * 4); cudaMalloc(&dIds, M * 4);
    cudaMalloc(&dP, (size_t) M * ld * 4); cudaMalloc(&dV, (size_t) M * ld * 4);
    cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dW, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dBounds, bounds.data(), (E + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dIds, idmap.data(), M * 4, cudaMemcpyHostToDevice);
    cudaMemset(dP, 0x7F, (size_t) M * ld * 4);
    cudaMemset(dV, 0x7F, (size_t) M * ld * 4);
    gpu_err("replay upload");
    Product p;
    p.w = dW;
    p.w_ptrs = nullptr;
    p.type = 39;
    p.w_rows = N;
    p.w_cols = K;
    p.expert_bytes = (size_t) N * KB * 17;
    p.n = E;
    p.xq = dxq;
    p.bounds = dBounds;
    p.ids = dIds;
    p.total_rows = M;
    p.max_rows = 0;
    for (int e = 0; e < E; ++e) p.max_rows = std::max(p.max_rows, (int64_t) bounds[e + 1] - bounds[e]);
    p.ld_dst = ld;
    p.colmajor_w4 = false;
    p.relu2_q8 = nullptr;
    p.relu2_cap = 0.f;
    p.opt_rows = 0;
    p.dst = dP;
    mxfp4_run(p, 0);
    cudaDeviceSynchronize(); gpu_err("replay prod");
    p.dst = dV;
    mxfp4_v2_run(p, 0);
    cudaDeviceSynchronize(); gpu_err("replay v2");
    std::vector<float> Cp((size_t) M * ld), Cv((size_t) M * ld);
    cudaMemcpy(Cp.data(), dP, Cp.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(Cv.data(), dV, Cv.size() * 4, cudaMemcpyDeviceToHost);
    double wp = 0, wv = 0, wpp = 0;
    size_t ip = 0, iv = 0, ipp = 0;
    for (int r = 0; r < M; ++r)
        for (int n = 0; n < N; ++n) {
            const double ref = Cref[(size_t) r * N + n];
            const double dp = fabs((double) Cp[(size_t) r * ld + n] - ref);
            const double dv = fabs((double) Cv[(size_t) r * ld + n] - ref);
            const double dpp = fabs((double) Cp[(size_t) r * ld + n] - Cv[(size_t) r * ld + n]);
            if (dp > wp) { wp = dp; ip = (size_t) r * N + n; }
            if (dv > wv) { wv = dv; iv = (size_t) r * N + n; }
            if (dpp > wpp) { wpp = dpp; ipp = (size_t) r * N + n; }
        }
    const size_t rp = ip / N, ivr = iv / N, ir = ipp / N;
    printf("  prod vs ref: worst %.4e at r=%zu n=%zu (prod %.6e ref %.6e)\n", wp, rp, ip % N,
           Cp[rp * ld + ip % N], Cref[ip]);
    printf("  v2   vs ref: worst %.4e at r=%zu n=%zu (v2 %.6e ref %.6e)\n", wv, ivr, iv % N,
           Cv[ivr * ld + iv % N], Cref[iv]);
    printf("  v2   vs prod: worst %.4e at r=%zu n=%zu\n", wpp, ir, ipp % N);
    return 0;
}

// One product of the gate: the operands, the CPU reference, the v2 kernel, the production kernel it replaces, and the
// agreement between all three.  Returns 0 when every check agrees and 1 when one of them does not.
static int run_case(int M, int N, int K, int E, int seed, bool uni, char iso, bool bench, bool dump, int bnb,
                    int iters) {
    printf("case %dx%dx%d E=%d seed=%d\n", M, N, K, E, seed);
    srand(seed);

    std::vector<int32_t> bounds(E + 1);
    bounds[0] = 0;
    for (int e = 0; e < E; ++e) bounds[e + 1] = (int) ((int64_t) (e + 1) * M / E);  // unaligned: the engine gives arbitrary bounds
    bounds[E] = M;

    const int KB = K / 32, KS = K / 128;
    std::vector<int8_t> A((size_t) M * K);
    std::vector<float> SA((size_t) M * KB);
    for (auto& x : A) x = (uni || iso == 's' || iso == 't') ? 1 : (int8_t) (rand() % 255 - 127);
    for (auto& x : SA) x = (uni || iso == 'a' || iso == 't') ? 1.f : ldexpf(1.f, rand() % 9 - 4);
    std::vector<uint8_t> Bn((size_t) N * (K / 2)), SB((size_t) N * KB);
    for (auto& x : Bn) x = (uni || iso) ? (uint8_t) (uni ? bnb : 0x11) : (uint8_t) (rand() & 0xFF);
    for (auto& x : SB) x = (uni || iso == 'a' || iso == 's') ? 128 : (uint8_t) (121 + rand() % 15);
    std::vector<int32_t> ids(M);
    if (uni || dump || iso || bench) {
        for (int i = 0; i < M; ++i) ids[i] = i;
    } else {
        std::vector<int32_t> pool(2 * M);
        for (int i = 0; i < 2 * M; ++i) pool[i] = i;
        for (int i = 0; i < M; ++i) { int j = i + rand() % (2 * M - i); std::swap(pool[i], pool[j]); ids[i] = pool[i]; }   // distinct: colliding ids make the epilogue order-dependent
    }

    std::vector<float> Cref((size_t) (uni || dump || bench ? M : 2 * M) * N, 0.f);
    if (!bench)   // the CPU reference at bench sizes would take hours; the GPU bench needs no reference
    for (int e = 0; e < E; ++e)
        for (int r = bounds[e]; r < bounds[e + 1]; ++r)
            for (int n = 0; n < N; ++n) {
                float acc = 0.f;
                for (int kb = 0; kb < KB; ++kb) {
                    int32_t sum = 0;
                    for (int k = kb * 32; k < kb * 32 + 32; ++k)
                        sum += (int) A[(size_t) r * K + k] *
                               kE2M1[(Bn[(size_t) n * (K / 2) + kb * 16 + (k & 15)] >> ((k >= kb * 32 + 16) * 4)) & 15];
                    acc += SA[(size_t) r * KB + kb] * ldexpf(1.f, (int) SB[(size_t) n * KB + kb] - 128) * (float) sum;
                }
                Cref[(size_t) ids[r] * N + n] = acc;
            }

    std::vector<uint8_t> xq((size_t) KS * M * 144);
    for (int k = 0; k < KS; ++k)
        for (int r = 0; r < M; ++r) {
            uint8_t* blk = xq.data() + ((size_t) k * M + r) * 144;
            memcpy(blk, &SA[(size_t) r * KB + k * 4], 16);
            memcpy(blk + 16, &A[(size_t) r * K + k * 128], 128);
        }
    std::vector<uint8_t> W((size_t) E * N * KB * 17);
    for (int e = 0; e < E; ++e)
        for (int n = 0; n < N; ++n)
            for (int kb = 0; kb < KB; ++kb) {
                uint8_t* row = W.data() + ((size_t) e * N + n) * KB * 17;
                row[kb * 17] = SB[(size_t) n * KB + kb];
                memcpy(row + kb * 17 + 1, &Bn[(size_t) n * (K / 2) + kb * 16], 16);
            }

    uint8_t *dxq, *dW; int32_t *dBounds, *dIds; float* dC;
    cudaMalloc(&dxq, xq.size()); cudaMalloc(&dW, W.size()); cudaMalloc(&dC, Cref.size() * 4);
    cudaMalloc(&dBounds, (E + 1) * 4); cudaMalloc(&dIds, M * 4);
    cudaMemcpy(dxq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dBounds, bounds.data(), (E + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dIds, ids.data(), M * 4, cudaMemcpyHostToDevice);
    cudaMemset(dC, 0x7F, Cref.size() * 4);
    gpu_err("upload");

    Product p;
    p.w = dW;
    p.type = 39;   // GGML_TYPE_MXFP4
    p.w_rows = N;
    p.w_cols = K;
    p.expert_bytes = (size_t) N * KB * 17;
    p.n = E;
    p.xq = dxq;
    p.bounds = dBounds;
    p.ids = dIds;
    p.total_rows = M;
    p.max_rows = 0;
    for (int e = 0; e < E; ++e) p.max_rows = std::max(p.max_rows, (int64_t) bounds[e + 1] - bounds[e]);
    p.dst = dC;
    p.ld_dst = N;

    if (dump) {
        // the kernel's step-0 dump is exactly its decoded codes and its weight scales: 128x128 int8 codes, then the
        // 4x128 FP32 scales row-major, row r's four 32-column scales at r * 4 + k (src/prefill/moe_mxfp4_i8_v2.cu).
        const size_t kCodes = 128 * 128, kScales = 4 * 128 * 4;
        const size_t dbsz = kCodes + kScales;
        uint8_t* ddbg; cudaMalloc(&ddbg, dbsz);
        mxfp4_v2_dbg(p, 0, ddbg);
        cudaDeviceSynchronize(); gpu_err("dbg");
        std::vector<uint8_t> db(dbsz);
        cudaMemcpy(db.data(), ddbg, dbsz, cudaMemcpyDeviceToHost);
        int bad = 0, shown = 0;
        int badr[8] = {}, badc[8] = {};
        for (int r = 0; r < 128; ++r)
            for (int col = 0; col < 128; ++col) {
                const int kb = col / 32, j = col % 32;
                const int8_t want = kE2M1[(Bn[(size_t) r * (K / 2) + kb * 16 + (j & 15)] >> ((j >= 16) * 4)) & 15];
                const int off = r * 128 + (((col / 16) ^ (r & 7)) << 4) + (col & 15);
                const int8_t got = (int8_t) db[off];
                if (got != want) { ++bad; ++badr[r & 7]; ++badc[col / 16]; if (shown++ < 4) printf("codes r=%d col=%d got %d want %d\n", r, col, got, want); }
            }
        int bad_sb = 0;
        for (int r = 0; r < 128; ++r)
            for (int k = 0; k < 4; ++k) {
                const float want = ldexpf(1.f, (int) SB[(size_t) r * KB + k] - 128);
                const float got = reinterpret_cast<const float*>(db.data() + kCodes)[r * 4 + k];
                if (got != want) { ++bad_sb; if (shown++ < 24) printf("sb r=%d k=%d got %g want %g\n", r, k, got, want); }
            }
        printf("bad by r%%8:"); for (int i = 0; i < 8; ++i) printf(" %d", badr[i]); printf("\nbad by chunk:"); for (int i = 0; i < 8; ++i) printf(" %d", badc[i]); printf("\n");
        for (int rr = 0; rr < 6; ++rr) {
            printf("r=%d got: ", rr);
            for (int c = 0; c < 32; ++c) printf("%4d", (int8_t) db[rr * 128 + (((c / 16) ^ (rr & 7)) << 4) + (c & 15)]);
            printf("\nr=%d want:", rr);
            for (int c = 0; c < 32; ++c)
                printf("%4d", kE2M1[(Bn[(size_t) rr * (K / 2) + (c / 32) * 16 + (c & 15)] >> ((c >= 16 && c < 32) * 4)) & 15]);
            printf("\nBn[0][0..15]: ");
            for (int c = 0; c < 16; ++c) printf("%02x ", Bn[c]);
            printf("\n");
        }
        printf("codes mismatches: %d / %d\nscales mismatches: %d / %d\n", bad, 128 * 128, bad_sb, 4 * 128);
        cudaFree(ddbg);
        return (bad || bad_sb) ? 1 : 0;
    }

    if (bench) {   // bench: v2 vs production mxfp4_run
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 3; ++i) mxfp4_v2_run(p, 0);
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) mxfp4_v2_run(p, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1); gpu_err("bench v2");
        float ms_v2; cudaEventElapsedTime(&ms_v2, e0, e1); ms_v2 /= iters;
        for (int i = 0; i < 3; ++i) mxfp4_run(p, 0);
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) mxfp4_run(p, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1); gpu_err("bench prod");
        float ms_pr; cudaEventElapsedTime(&ms_pr, e0, e1); ms_pr /= iters;
        const double fl = 2.0 * M * N * K;
        printf("bench %dx%dx%d E=%d: v2 %8.1f us (%6.1f TOPS)  prod %8.1f us (%6.1f TOPS)  speedup %.2fx\n",
               M, N, K, E, ms_v2 * 1e3, fl / (ms_v2 * 1e-3) / 1e12, ms_pr * 1e3, fl / (ms_pr * 1e-3) / 1e12, ms_pr / ms_v2);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return 0;
    }
    mxfp4_v2_run(p, 0);
    cudaDeviceSynchronize();
    gpu_err("run");

    std::vector<float> C(Cref.size());
    cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
    if (uni || iso) {
        printf("C[0][0..7] =");
        for (int i = 0; i < 8; ++i) printf(" %.1f", C[i]);
        double ex = 0;
        for (int kb = 0; kb < KB; ++kb)
            ex += (double) SA[kb] * ldexpf(1.f, (int) SB[kb] - 128) * 32.0 * kE2M1[(Bn[kb * 16] & 15)];
        printf("   row0 expect %.1f\n", ex);
        for (int mm = 1; mm < 4; ++mm) {
            double ex2 = 0;
            for (int kb = 0; kb < KB; ++kb)
                ex2 += (double) SA[(size_t) mm * KB + kb] * ldexpf(1.f, (int) SB[kb] - 128) * 32.0 * kE2M1[(Bn[kb * 16] & 15)];
            printf("C[%d][0..3] = %.1f %.1f %.1f %.1f  expect %.1f\n", mm, C[(size_t) mm * N], C[(size_t) mm * N + 1], C[(size_t) mm * N + 2], C[(size_t) mm * N + 3], ex2);
        }
    }

    // the production kernel on the same operands, into a buffer of its own: the parity v2 claims with the path it replaces
    float* dC1 = nullptr;
    cudaMalloc(&dC1, Cref.size() * 4);
    cudaMemset(dC1, 0x7F, Cref.size() * 4);
    gpu_err("parity alloc");
    p.dst = dC1;
    mxfp4_run(p, 0);
    cudaDeviceSynchronize();
    gpu_err("run prod");
    std::vector<float> C1(Cref.size());
    cudaMemcpy(C1.data(), dC1, C1.size() * 4, cudaMemcpyDeviceToHost);

    std::vector<char> touched(Cref.size() / N, 0);
    for (int r = 0; r < M; ++r) touched[ids[r]] = 1;

    // One kernel's rows against the CPU reference.  A non-finite row fails on its own: NaN is neither above nor
    // below a bound, so it has to be named.  The bound is absolute while the reference sits near zero, where a
    // ratio says nothing, and relative everywhere else.
    int rc = 0;
    size_t ntouched = 0;
    for (char t : touched) ntouched += t != 0;
    auto against_ref = [&](const char* name, const std::vector<float>& G) {
        double maxa = 0, maxr = 0;
        size_t am = 0, bad = 0, nonfinite = 0;
        for (size_t i = 0; i < G.size(); ++i) {
            if (!touched[i / N]) continue;
            const double ref = Cref[i];
            if (!std::isfinite(G[i]) || !std::isfinite(ref)) {
                if (nonfinite++ < 4)
                    printf("  %s non-finite at m=%zu n=%zu: got %.6e ref %.6e\n", name, i / N, i % N, G[i], ref);
                continue;
            }
            const double a = fabs((double) G[i] - ref);
            if (G[i] != Cref[i]) ++bad;
            if (a > maxa) { maxa = a; am = i; }
            maxr = std::max(maxr, a / std::max(1.0, fabs(ref)));
        }
        printf("int8_%s %dx%dx%d E=%d: max abs %.3e  max rel %.3e  exact %zu/%zu  %s", name, M, N, K, E, maxa, maxr,
               ntouched - bad, ntouched, nonfinite ? "FAIL" : (bad ? "FAIL" : "PASS"));
        if (nonfinite) printf("   non-finite rows: %zu", nonfinite);
        else if (bad) printf("   argmax m=%zu n=%zu C=%.6e Cref=%.6e", am / N, am % N, G[am], Cref[am]);
        printf("\n");
        return (nonfinite || bad) ? 1 : 0;
    };
    rc |= against_ref("v2", C);
    rc |= against_ref("prod", C1);

    // v2 against the production kernel: the same sums in the same order, so the same bits.
    double maxd = 0;
    size_t diff = 0;
    for (size_t i = 0; i < C.size(); ++i) {
        if (!touched[i / N]) continue;
        if (!std::isfinite(C[i]) || !std::isfinite(C1[i]) || C[i] != C1[i]) {
            if (diff++ < 4)
                printf("  v2 vs prod at m=%zu n=%zu: v2 %.6e prod %.6e\n", i / N, i % N, C[i], C1[i]);
        }
        maxd = std::max(maxd, fabs((double) C[i] - (double) C1[i]));
    }
    printf("int8_parity v2 vs prod %dx%dx%d E=%d: max abs %.3e  exact %zu/%zu  %s\n", M, N, K, E, maxd,
           ntouched - diff, ntouched, diff ? "FAIL" : "PASS");
    return rc | (diff ? 1 : 0);
}

int main(int argc, char** argv) {
    setvbuf(stdout, 0, _IONBF, 0);
    int n_dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
        prop.major < 8) {   // the kernel stages with cp.async and drives the int8 tensor cores: sm_80 and newer only
        printf("moe_mxfp4_i8_v2: needs an sm_80 or newer GPU, skipped\n");
        return 77;
    }
    int smem_optin = 0;   // the kernel asks for 138 KB of dynamic smem: cards that cannot opt that high skip too
    if (cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) != cudaSuccess ||
        smem_optin < 138240) {
        printf("moe_mxfp4_i8_v2: the device cannot opt into the kernel's shared memory, skipped\n");
        return 77;
    }
    if (argc > 2 && !strcmp(argv[1], "r")) return replay(argv[2]);   // a capture, on its own: no dimensions
    const int M = argc > 1 ? atoi(argv[1]) : 256;     // gathered token rows (multiple of 128)
    const int N = argc > 2 ? atoi(argv[2]) : 512;     // weight rows
    const int K = argc > 3 ? atoi(argv[3]) : 1024;    // weight columns
    const int E = argc > 4 ? atoi(argv[4]) : 2;       // experts
    const bool uni = argc > 6 && !strcmp(argv[6], "u");
    const char iso = argc > 6 && strlen(argv[6]) == 1 && strchr("ast", argv[6][0]) ? argv[6][0] : 0;  // a: rand A; s: rand SA; t: rand SB
    const bool bench = argc > 6 && !strcmp(argv[6], "b");
    const bool dump = argc > 6 && !strcmp(argv[6], "d");
    const int bnb = uni && argc > 7 ? (int) strtol(argv[7], 0, 16) : 0x11;
    const int seed = argc > 5 ? atoi(argv[5]) : 7;
    const int iters = argc > 7 ? atoi(argv[7]) : 50;

    // a named mode, or an explicit geometry, is one product the caller asked for
    if (argc > 1)
        return run_case(M, N, K, E, seed, uni, iso, bench, dump, bnb, iters);

    // the registered path: the wide pipeline and the narrowest tile the kernel's contract allows.  K must stay a
    // multiple of 256 - an expert row is KB*17 bytes and the kernel's stage windows assume that stride is 8-aligned.
    int rc = run_case(M, N, K, E, seed, false, 0, false, false, 0x11, iters);
    rc |= run_case(256, 512, 256, 2, seed + 1, false, 0, false, false, 0x11, iters);
    return rc;
}
