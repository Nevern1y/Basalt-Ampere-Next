void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Geo {
    size_t gu_row = ggml_row_size(kGu, N), d_row = ggml_row_size(kDown, FF);
    size_t down_off = gu_row * 2 * FF, bytes = down_off + d_row * N, stride = 0;
    Geo() {
        const size_t a = ggml_type_size(kGu), b = ggml_type_size(kDown);
        size_t unit = a;
        while (unit % b != 0) unit += a;
        stride = (bytes + unit - 1) / unit * unit;
    }
};

// gate rows, then up rows, then down: N(0, 0.02) weights quantized by ggml's reference quantizers
std::vector<uint8_t> make_blob(const Geo& g, std::mt19937& rng, std::vector<float>& gu, std::vector<float>& dn) {
    std::normal_distribution<float> nd(0.0f, 0.02f);
    std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF);
    for (float& v : wgu) v = nd(rng);
    for (float& v : wd) v = nd(rng);
    std::vector<uint8_t> b(g.stride, 0);
    ggml_quantize_chunk(kGu, wgu.data(), b.data(), 0, 2 * FF, N);
    ggml_quantize_chunk(kDown, wd.data(), b.data() + g.down_off, 0, N, FF);
    gu.resize(wgu.size());
    dn.resize(wd.size());
    const auto* tg = ggml_get_type_traits(kGu);
    const auto* td = ggml_get_type_traits(kDown);
    for (int r = 0; r < 2 * FF; ++r) tg->to_float(b.data() + (size_t) r * g.gu_row, gu.data() + (size_t) r * N, N);
    for (int r = 0; r < N; ++r) td->to_float(b.data() + g.down_off + (size_t) r * g.d_row, dn.data() + (size_t) r * FF, FF);
    return b;
}

// silu(gate) * up of split rows
__global__ void k_swiglu(const float* gu, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / FF, k = i - r * FF;
    const float g = gu[r * 2 * FF + k], u = gu[r * 2 * FF + FF + k];
    h[i] = g / (1.f + __expf(-g)) * u;
}
void swiglu(const float* gu, float* h, int64_t rows, void* stream) {
    const int64_t n = rows * FF;
    if (n > 0) k_swiglu<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gu, h, n);
}

struct Routed {
    std::vector<std::vector<int32_t>> pairs;   // [expert] pair = t * K + j
};
Routed route(std::mt19937& rng) {
    Routed r;
    r.pairs.resize(E);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while ((int) pick.size() < K) {
            // skewed: low ids are hot, so some experts span several launches
            const int e = (rng() % 3 == 0) ? (int) (rng() % 4) : (int) (rng() % E);
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int j = 0; j < K; ++j) r.pairs[(size_t) pick[(size_t) j]].push_back(t * K + j);
    }
    return r;
}

// The main card's rows, the experts in launches of `group` experts; `ms` the products' time.
std::vector<float> main_rows(const Geo& g, const std::vector<std::vector<uint8_t>>& blobs, const Routed& rt, const float* dx,
                             double& ms, int64_t& rows_out, int group) {
    std::vector<int32_t> tok, pair, bounds{0};
    for (int e = 0; e < E; ++e) {
        for (int32_t p : rt.pairs[(size_t) e]) {
            tok.push_back(p / K);
            pair.push_back(p);
        }
        bounds.push_back((int32_t) tok.size());
    }
    const int64_t R = (int64_t) tok.size();
    rows_out = R;
    void *w, *xq, *hq, *dtok, *dpair, *dbnd, *ident;
    float *gu, *h, *rows;
    ck(cudaMalloc(&w, g.stride * E), "w");
    for (int e = 0; e < E; ++e) ck(cudaMemcpy((uint8_t*) w + g.stride * e, blobs[(size_t) e].data(), g.bytes, cudaMemcpyHostToDevice), "w up");
    ck(cudaMalloc(&xq, mmq::q8_bytes(R, N)), "xq");
    ck(cudaMalloc(&hq, mmq::q8_bytes(R, FF)), "hq");
    ck(cudaMalloc(&gu, (size_t) R * 2 * FF * 4), "gu");
    ck(cudaMalloc(&h, (size_t) R * FF * 4), "h");
    ck(cudaMalloc(&rows, (size_t) T * K * N * 4), "rows");
    ck(cudaMalloc(&dtok, (size_t) R * 4), "tok");
    ck(cudaMalloc(&dpair, (size_t) R * 4), "pair");
    ck(cudaMalloc(&dbnd, (size_t) (E + 1) * 4), "bounds");
    ck(cudaMalloc(&ident, (size_t) R * 4), "ident");
    cudaMemcpy(dtok, tok.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dpair, pair.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbnd, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice);
    mmq::iota((int32_t*) ident, R, nullptr);
    mmq::Context ctx;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int rep = 0; rep < 3; ++rep) {   // the last one timed
        mmq::quantize(dx, (const int32_t*) dtok, xq, kGu, N, N, R, nullptr);
        cudaEventRecord(a, nullptr);
        mmq::Product p;
        p.type = kGu;
        p.w_rows = 2 * FF;
        p.w_cols = N;
        p.expert_bytes = g.stride;
        p.xq = xq;
        p.ids = (const int32_t*) ident;
        p.total_rows = R;
        p.dst = gu;
        p.ld_dst = 2 * FF;
        auto launches = [&](mmq::Product q) {
            for (int e0 = 0; e0 < E; e0 += group) {
                q.n = std::min(group, E - e0);
                q.bounds = (const int32_t*) dbnd + e0;
                int64_t mr = 0;
                for (int e = e0; e < e0 + q.n; ++e) mr = std::max<int64_t>(mr, (int64_t) rt.pairs[(size_t) e].size());
                q.max_rows = mr;
                mmq::Product r = q;
                r.w = (const uint8_t*) q.w + g.stride * (size_t) e0;
                ctx.run(r, nullptr);
            }
        };
        p.w = w;
        launches(p);
        swiglu(gu, h, R, nullptr);
        mmq::quantize(h, nullptr, hq, kDown, FF, FF, R, nullptr);
        mmq::Product d = p;
        d.w = (uint8_t*) w + g.down_off;
        d.type = kDown;
        d.w_rows = N;
        d.w_cols = FF;
        d.xq = hq;
        d.ids = (const int32_t*) dpair;
        d.dst = rows;
        d.ld_dst = N;
        launches(d);
        cudaEventRecord(b, nullptr);
    }
    ck(cudaDeviceSynchronize(), "main products");
    float t = 0;
    cudaEventElapsedTime(&t, a, b);
    ms = t;
    std::vector<float> out((size_t) T * K * N);
    cudaMemcpy(out.data(), rows, out.size() * 4, cudaMemcpyDeviceToHost);
    for (void* p : {w, xq, hq, (void*) gu, (void*) h, (void*) rows, dtok, dpair, dbnd, ident}) cudaFree(p);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return out;
}

struct Err {
    double max_abs = 0, max_rel = 0;
    int64_t same = 0, n = 0;
};
Err compare(const std::vector<float>& a, const std::vector<float>& b, const Routed& rt) {
    Err r;
    for (int e = 0; e < E; ++e)
        for (int32_t p : rt.pairs[(size_t) e]) {
            const float* x = a.data() + (size_t) p * N;
            const float* y = b.data() + (size_t) p * N;
            double nrm = 0;
            for (int i = 0; i < N; ++i) nrm = std::max(nrm, (double) std::fabs(y[i]));
            for (int i = 0; i < N; ++i) {
                const double d = std::fabs((double) x[i] - (double) y[i]);
                r.max_abs = std::max(r.max_abs, d);
                r.max_rel = std::max(r.max_rel, d / std::max(nrm, 1e-30));
            }
            r.same += std::memcmp(x, y, (size_t) N * 4) == 0;
            ++r.n;
        }
    return r;
}

void check_prepare_recovery(const basalt::prefill::PeerShare::Dims& base_d, const basalt::prefill::PeerShare::Layer& Lz,
                            const std::vector<basalt::prefill::PeerShare::Expert>& ex,
                            const std::vector<std::vector<uint8_t>>& blobs, size_t blob_bytes, size_t blob_stride,
                            const float* dx, const float* dw, float* ddst, float* dacc,
                            const std::vector<float>& got_acc, cudaStream_t st, int& fail) {
    basalt::prefill::PeerShare::Dims dd = base_d;
    dd.stage_bufs = 3;
    basalt::prefill::PeerShare rec;
    std::string err;
    if (!rec.open(0, 1, dd, err)) throw std::runtime_error(err);
    auto check_acc = [&](const char* label) {
        std::vector<float> got_r((size_t) T * N);
        ck(cudaStreamSynchronize(st), label);
        cudaMemcpy(got_r.data(), dacc, got_r.size() * 4, cudaMemcpyDeviceToHost);
        double rmax = 0;
        for (int t = 0; t < T; ++t) {
            double nrm = 0;
            for (int c = 0; c < N; ++c) nrm = std::max(nrm, (double) std::fabs(got_acc[(size_t) t * N + c]));
            for (int c = 0; c < N; ++c)
                rmax = std::max(rmax, std::fabs((double) got_r[(size_t) t * N + c] - (double) got_acc[(size_t) t * N + c]) /
                                          std::max(nrm, 1e-30));
        }
        std::printf("peer share %s: max rel %.3g\n", label, rmax);
        if (rmax > 1e-5) ++fail;
    };
    auto run_full = [&](const char* label) {
        cudaMemsetAsync(dacc, 0, (size_t) T * N * 4, st);
        basalt::prefill::PeerShare::Reduce red_r{dw, (int64_t) T * K, dacc, false};
        if (!rec.run(Lz, dx, T, ex, ddst, st, err, &red_r)) throw std::runtime_error(err);
        if (!rec.join(st, err)) throw std::runtime_error(err);
        check_acc(label);
    };
    // 1. Stale prepare with reversed expert order followed by run().
    std::vector<basalt::prefill::PeerShare::Expert> ex_rev(ex.rbegin(), ex.rend());
    rec.prepare(Lz, ex_rev);
    run_full("stale-prepare");
    // 2. Partial per-group mismatch: flip one expert in group 1 from peer to pinned host copy.
    std::vector<basalt::prefill::PeerShare::Expert> ex_diff = ex;
    const size_t flip = std::min<size_t>((size_t) dd.launch_experts, ex_diff.size() - 1);
    uint8_t* h_flip = nullptr;
    ck(cudaHostAlloc((void**) &h_flip, blob_stride, cudaHostAllocPortable), "h_flip");
    std::memcpy(h_flip, blobs[flip].data(), blob_bytes);
    ex_diff[flip].blob = h_flip;
    ex_diff[flip].on_peer = false;
    rec.prepare(Lz, ex_diff);
    run_full("partial-diff");
    cudaFreeHost(h_flip);
    // 3. Explicit discard_prepared() before run().
    rec.prepare(Lz, ex_rev);
    rec.discard_prepared();
    run_full("discard-prepared");
    // 4. Fewer groups in run() than prepare(), followed by a full run().
    rec.prepare(Lz, ex);
    std::vector<basalt::prefill::PeerShare::Expert> ex_one(
        ex.begin(), ex.begin() + std::min<size_t>((size_t) dd.launch_experts, ex.size()));
    if (!rec.run(Lz, dx, T, ex_one, ddst, st, err)) throw std::runtime_error(err);
    if (!rec.join(st, err)) throw std::runtime_error(err);
    run_full("short-then-full");
    rec.release_reduce();
}
