// Below SM90 the whole block loads swizzled K/V tiles. FP16 (also the staged compact formats) overlaps
// the next tile's copy with the current tile's MMA. INT8 stages the next compressed tile
// while computing from the current FP16 tile, with no context-sized allocation.

template <int KF, int kKeys>
struct CfgAda {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr bool kInt8 = scaled_i8((KvType) KF);
    static constexpr bool kAdaptive = rotated_kv((KvType) KF) || sparse_kv((KvType) KF);
    static constexpr int kWarps = kConsumers + 1;  // no dedicated producer on Ampere
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr int kRaw = kInt8 ? 2 * kKeys * (HD + 16) : 0;
    static constexpr size_t smem() { return (kDirect ? 2 : 1) * (size_t) kStage + kRaw; }
};

template <int KF, int kKeys>
__global__ void __launch_bounds__(CfgAda<KF, kKeys>::kThreads, 1)
    attn_prompt_kernel_ada(const PromptArgs a, int rows, int64_t cells, int64_t scale_at) {
    using C = CfgAda<KF, kKeys>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;
    extern __shared__ __align__(1024) uint8_t sm[];
    __half* const tile_kv = reinterpret_cast<__half*>(sm);
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], as the sm_90+ kernel splits them (shape())
    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * C::kWarps / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const int active = (P * G + 15) / 16;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    const auto copy16 = [](void* dst, const void* src, bool ok) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(su32(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
    };
    uint8_t* raw = sm + C::kStage;
    const auto prefetch_i8 = [&](int tile) {
        constexpr int vecs = HD / 16;
        const int start = cell0(tile);
        for (int i = tid; i < 2 * kKeys * vecs; i += C::kThreads) {
            const int row = i / vecs, c = i % vecs;
            const bool value = row >= kKeys;
            const auto* base = static_cast<const uint8_t*>(value ? cache.v : cache.k);
            const int64_t cell = start + row % kKeys, stride = value ? cache.vcs : cache.cs;
            const auto* from = base + (cell < cells ? cell * stride : 0);
            copy16(raw + 16 * i, from + h * HD + c * 16, cell < cells);
            if (!c) copy16(raw + 2 * kKeys * HD + row * 16, from + scale_at, cell < cells);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // tile `tile` into the stage: keys then values, every thread a share
    constexpr bool compact = KF == (int) KvType::Hybrid3Qjl;
    const int boundary = hybrid_kv((KvType) KF) ? cache.journal.shape(HD).boundary(a.pos0) : 0;
    const auto load = [&](int tile, int buf, int plane = -1) {
        constexpr int per_row = HD / 8, stride = kKeys * per_row;
        const int c0 = cell0(tile);
        const int begin = plane == 1 ? stride : 0, end = plane == 0 || plane == 2 ? stride : 2 * stride;
        for (int x = begin + tid; x < end; x += C::kThreads) {
            const int row = x / per_row, c = x - row * per_row;
            const int part = row >= kKeys, rr = row - part * kKeys;
            const int64_t cell = (int64_t) c0 + rr;
            const uint8_t* base = static_cast<const uint8_t*>(part ? cache.v : cache.k);
            const int64_t cs = part ? cache.vcs : cache.cs;
            if constexpr (C::kDirect) {
                // Zero-fill a partial tile. Never construct a pointer past the backed cells.
                const bool ok = cell < cells;
                const auto* src = base + (ok ? cell * cs : 0) + ((int64_t) h * HD + 8 * c) * 2;
                auto* dst = tile_kv + (2 * buf + part) * kKeys * HD + sw<kKeys>(rr, 8 * c);
                copy16(dst, src, ok);
                continue;
            }
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (hybrid_kv((KvType) KF)) {
                if (cell < cells) {
                    if (plane == 2) out = bk::hybrid::Record<HD, true>::load(cache.journal, h, (int) cell, c * 8, false, true);
                    else out = bk::hybrid::read128<compact>(cache.journal, base, cs, h, (int) cell, (int) cell, c * 8, boundary, part != 0);
                }
            } else if (cell < cells) {
                const uint8_t* crow = base + cell * cs;
                if constexpr (rotated_kv((KvType) KF)) {
                    const auto* groups = reinterpret_cast<const bk::rotated::Block*>(crow + h * HD);
                    out = bk::rotated::load8(groups[c / 4], c % 4);
                } else if constexpr (KF == (int) KvType::F16LSA) {
                    out = *reinterpret_cast<const uint4*>(crow + 2 * (h * HD + c * 8));
                } else if constexpr (KF == (int) KvType::N4) {
                    const uint8_t* codes = crow + (int64_t) h * C::kRowB;
                    const uint8_t* scales = crow + scale_at;
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(codes + 4 * c), scales[h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(crow + (int64_t) h * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                }
            }
            *reinterpret_cast<uint4*>(tile_kv + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
        }
    };
    const bool computes = wp < active;
    int rlo[2] = {0, 0}, rhi[2] = {0, 0}, rrow[2] = {0, 0}, rhead[2] = {0, 0};
    bool rok[2] = {false, false};
    unsigned qf[KS][4] = {};
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    if (computes) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = wp * 16 + g + 8 * e;
            rok[e] = rr < P * G;
            rrow[e] = rok[e] ? first + rr % P : last;
            rhead[e] = h * G + (rok[e] ? rr / P : 0);
            const int p = (int) a.pos0 + rrow[e];
            rhi[e] = p;
            rlo[e] = W > 0 ? p - W + 1 : 0;
        }
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
                qf[ks][r] = h2(v.x, v.y);
            }
    }
    if constexpr (C::kDirect) {
        load(t0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if constexpr (C::kInt8) prefetch_i8(t0);
    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = C::kDirect ? (tile - t0) & 1 : 0;
        if constexpr (C::kDirect) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();   // all copies complete; no warp still reads the other stage
            if (tile < t1) {
                load(tile + 1, buf ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        } else if constexpr (C::kInt8) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();  // raw is ready and every consumer is done with the previous expanded tile
            for (int i = tid; i < 2 * kKeys * (HD / 8); i += C::kThreads) {
                const int row = i / (HD / 8), c = i % (HD / 8);
                const auto* scales = reinterpret_cast<const __half*>(raw + 2 * kKeys * HD + row * 16);
                const auto w = reinterpret_cast<const uint2*>(raw)[i];
                auto* dst = tile_kv + (row / kKeys) * kKeys * HD + sw<kKeys>(row % kKeys, c * 8);
                *reinterpret_cast<uint4*>(dst) = decode_i8<KF>(w, scales, h, c);
            }
            __syncthreads();  // no pending readers of raw, including the inactive query warps
            if (tile < t1) prefetch_i8(tile + 1);
        } else {
            __syncthreads();
            load(tile, 0, C::kAdaptive && a.sparse ? 0 : -1);
            __syncthreads();
        }
        // Inactive warps still participate in the conditional value load.
        if (!C::kAdaptive && !computes) continue;
        const __half* Kt = tile_kv + 2 * buf * kKeys * HD;
        const __half* Vt = Kt + kKeys * HD;
        float s[NK][4] = {};
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
        if constexpr (compact) {
            if (tile * kKeys >= bk::hybrid::G && tile * kKeys < boundary) {
                __syncthreads();
                load(tile, 0, 2);
                __syncthreads();
#pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    unsigned z[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int e = j & 1, d = ks * 16 + 2 * t + (j >> 1) * 8;
                        const float* v = bk::hybrid::projected(cache.journal, a.pos0 + rrow[e], sh.n_head, rhead[e]) + d;
                        z[j] = computes ? h2(v[0], v[1]) : 0u;
                    }
#pragma unroll
                    for (int kb = 0; kb < kKeys / 16; ++kb) {
                        unsigned b0, b1, b2, b3;
                        ldsm4(b0, b1, b2, b3,
                              Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                        mma(s[2 * kb], z, b0, b1);
                        mma(s[2 * kb + 1], z, b2, b3);
                    }
                }
            }
        }
        if constexpr (C::kAdaptive) {
            if (a.sparse) {
                bool need = false;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float mx = -INFINITY;
#pragma unroll
                    for (int n = 0; n < NK; ++n) mx = fmaxf(mx, fmaxf(s[n][2 * e], s[n][2 * e + 1]));
                    const bool drop = bk::rotated::negligible(tile * kKeys, kKeys, (int64_t) rhi[e] + 1, qmax(mx) * kLog2e, m[e]);
                    need |= rok[e] && !drop;
                    if (drop) {
#pragma unroll
                        for (int n = 0; n < NK; ++n) s[n][2 * e] = s[n][2 * e + 1] = -INFINITY;
                    }
                }
                if (!__syncthreads_or(need)) continue;
                load(tile, 0, 1);
                __syncthreads();
                if (!__any_sync(0xffffffffu, need)) continue;
            }
            if (!computes) continue;
        }
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            if constexpr (KF == (int) KvType::Hybrid4) {
                if (a.observations && tile >= 4 && tile * kKeys < boundary) {
                    const float mass = qsum(sum);
                    if (t == 0 && rok[e] && rrow[e] == rows - 1)
                        a.observations[rhead[e] * a.observation_stride + tile - 4] = log2f(mass) + mn;
                }
            }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    }
    if (!computes) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        if constexpr (KF == (int) KvType::Hybrid4) {
            if (a.observations && t == 0 && rrow[e] == rows - 1) {
                float* p = a.observations + rhead[e] * a.observation_stride;
                for (int k = 0; k < boundary / kKeys - 4; ++k) p[k] = exp2f(p[k] - m[e]) * inv;
            }
        }
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            if constexpr (rotated_kv((KvType) KF)) {
                // Gating does not commute with rotation. Invert the whole head first.
                *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv, o[dt][2 * e + 1] * inv);
                continue;
            }
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

template <int KF, int kKeys>
void launch_ada(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = CfgAda<KF, kKeys>;
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const int64_t cells = std::min<int64_t>(kv.cap, a.pos0 + rows);
    const int64_t scale_at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes (int8, NVFP4)
    const dim3 grid((unsigned) shape(a, rows, G, C::kWarps));
    const auto kernel = attn_prompt_kernel_ada<KF, kKeys>;
    static_assert(C::smem() <= 48 * 1024, "the Ampere tile needs no opt-in shared memory");
    kernel<<<grid, C::kThreads, C::smem(), st>>>(a, rows, cells, scale_at);
}
