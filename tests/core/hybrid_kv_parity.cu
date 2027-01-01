// Independent scalar reference for the journal format, including both scale
// directions, the compact residual estimator and failure-atomic page restore.
#include "basalt/core/hybrid_kv.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/kernels/hybrid_kv.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace basalt;
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void ck(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
float half_round(float x) { return __half2float(__float2half_rn(x)); }

template<int D, bool Compact, bool Refined = false>
__global__ void read_page(core::HybridKvView view, int page, __half* result) {
    const int d = threadIdx.x * 8, t = blockIdx.x, plane = blockIdx.y;
    const auto bytes = kernels::hybrid::Record<D, Compact, Refined>::load(view, 0, (page + 1) * 128 + t, d, plane == 1, plane == 2);
    *reinterpret_cast<uint4*>(result + (plane * 128 + t) * D + d) = bytes;
}

template<int D, bool Compact, bool Refined = false>
void exercise() {
    using C = core::HybridKvConfig;
    constexpr int W = 256, K = Compact ? 3 : Refined ? 7 : 4, V = Refined ? 6 : K;
    constexpr C c{D, 1, 1, W, K, 16384, 1};
    static_assert(c.record() == (Compact ? 16128 : Refined ? (D == 128 ? 28160 : 55552) : D == 128 ? 17920 : 35072));
    if constexpr (Refined) {
        static_assert(c.tree_width(121, 16) == 7 && c.tree_width(128, 16) == 16);
        static_assert(c.checkpoint(127) == 127 * 4 * D && c.checkpoint(129) == 128 * 4 * D + 2 * (D / 32) * 34);
        static_assert(c.native_rows() == 0);
    }
    const int first = c.tail() + W;
    require(!c.groups(first - 1) && c.groups(first) == 1 && c.groups(first + W) == 3, "seal boundary");
    require(c.slot(127) == 127 && c.slot(128 + c.ring()) == 128 && c.slot(127 + c.ring()) != 127, "sink aliases journal");
    core::PooledKv pool;
    core::SharedKvPool budget;
    core::HybridKvPolicy journal;
    std::string err;
    require(journal.open(c, &pool, nullptr, err), "open journal");
    bool refused = false;
    if (pool.growth(c.context)) {
        budget.pool.set_budget(pool.growth(c.context) - 1);
        require(!pool.back(c.context, budget, nullptr, refused, err) && refused && !pool.backed(), "partial journal after shortfall");
    }
    budget.pool.set_budget(256ull << 20);
    require(pool.back(c.context, budget, nullptr, refused, err), "back journal");
    const auto v = journal.view(0);
    std::vector<__half> input((size_t) c.warm_cells() * 2 * D);
    for (int t = 0; t < c.warm_cells(); ++t) for (int p = 0; p < 2; ++p) for (int d = 0; d < D; ++d) {
        const int i = (t * 2 + p) * D + d;
        // Exactly balanced binary rows exercise every code without depending
        // on libm's last bit at a grid boundary. The third page has outliers.
        const int u = (t + d + p * 5) % 16;
        const float x = t < 128 ? .25f : t < 256 ? (2 * u - 15) * .0625f : t < 384 ? 0.f :
            sinf(.018f * i) * (1 + (t % 7)) * (d == 37 ? 13.f : 1.f);
        input[i] = __float2half_rn(x);
    }
    ck(cudaMemcpy(journal.keys(0), input.data(), c.fp16_bytes(), cudaMemcpyHostToDevice));
    if constexpr (Refined) {
        // Independent byte writer. Replace every input by the rounded value
        // seen during attention, so sealing from the wrong source is visible.
        std::vector<uint8_t> tail(c.int8_bytes());
        for (size_t g = 0; g < tail.size() / 34; ++g) {
            auto* x = input.data() + 128 * 2 * D + 32 * g;
            float peak = 0;
            for (int i = 0; i < 32; ++i) peak = std::max(peak, std::abs(__half2float(x[i])));
            const auto s = __float2half_rn(peak / 127.f);
            std::memcpy(tail.data() + g * 34, &s, 2);
            const float scale = __half2float(s);
            for (int i = 0; i < 32; ++i) {
                const int q = scale ? std::clamp(int(std::nearbyint(__half2float(x[i]) / scale)), -127, 127) : 0;
                tail[g * 34 + 2 + i] = uint8_t(q);
                x[i] = __float2half_rn(scale * q);
            }
        }
        ck(cudaMemcpy(v.recent, tail.data(), tail.size(), cudaMemcpyHostToDevice));
    }
    // The oracle observes the original FP16 input, not a pre-rotated device buffer.
    // Independent scalar butterflies use the same channel order and rounding point.
    if constexpr (D == 128 && !Refined) {
        require(c.native_rows() == first, "native basis must end at the first seal");
        for (int t = 128; t < 512; ++t) for (int plane = 0; plane < 2; ++plane) {
            auto* src = input.data() + (2 * t + plane) * D;
            float x[D];
            for (int i = 0; i < D; ++i) x[i] = __half2float(src[i]);
            for (int step = 1; step < D; step *= 2) for (int i = 0; i < D; ++i) if (!(i & step)) {
                const float u = x[i], w = x[i + step];
                x[i] = u + w;
                x[i + step] = u - w;
            }
            for (int i = 0; i < D; ++i) src[i] = __float2half_rn(x[i] * float(1.0 / std::sqrt(double(D))));
        }
    } else require(c.native_rows() == 0, "a pre-rotated producer must not rotate the prefix twice");
    require(!journal.prepare(0, 0, nullptr, err) && !journal.prepare(-1, 1, nullptr, err), "empty or negative write");
    for (const int rows : {1, 15, 16, 17, 255, 256, 257})
        require(journal.prepare(0, rows, nullptr, err), "valid short or mixed prefix refused");
    require(!journal.prepare(0, W + 2, nullptr, err), "oversized prepared tail");
    require(journal.prepare(first - 1, 2, nullptr, err), "window crossing first seal");
    std::vector<uint8_t> immutable(c.record());
    ck(cudaMemcpy(immutable.data(), v.body, immutable.size(), cudaMemcpyDeviceToHost));
    require(journal.prepare(first + W, 1, nullptr, err), "second seal");
    constexpr int M = 128 * D;
    std::vector<__half> actual((Compact ? 3 : 2) * M);
    __half* device = nullptr;
    ck(cudaMalloc(&device, actual.size() * 2));
    std::vector<float> matrix(Compact ? D * D : 0);
    if (Compact) ck(cudaMemcpy(matrix.data(), v.projection, matrix.size() * 4, cudaMemcpyDeviceToHost));
    double max_error = 0, energy = 0, noise = 0;
    for (int page = 0; page < 3; ++page) {
        read_page<D, Compact, Refined><<<dim3(128, Compact ? 3 : 2), D / 8>>>(v, page, device);
        ck(cudaMemcpy(actual.data(), device, actual.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> bytes(c.record());
        ck(cudaMemcpy(bytes.data(), v.body + page * c.record(), bytes.size(), cudaMemcpyDeviceToHost));
        if (page == 0) require(bytes == immutable, "neighbouring seal changed old bytes");
        const int payload = M * (Refined ? 13 : 4 + K) / 8;
        const auto scalar = [&](int i) {
            uint16_t x;
            std::memcpy(&x, bytes.data() + payload + 2 * i, sizeof x);
            return __half2float(__ushort_as_half(x));
        };
        for (int p = 0; p < 2; ++p) {
            const auto x = [&](int r, int d) { return __half2float(input[((128 * (page + 1) + r) * 2 + p) * D + d]); };
            float row[128], col[D];
            std::fill_n(col, D, 1.f);
            for (int it = 0; it < 8; ++it) {
                for (int r = 0; r < 128; ++r) {
                    float sum = 0;
                    for (int d = 0; d < D; ++d) { const float u = x(r,d) / col[d]; sum = std::fma(u,u,sum); }
                    row[r] = sum > 0 ? std::sqrt(sum / D) : 1.f;
                }
                for (int d = 0; d < D; ++d) {
                    float sum = 0;
                    for (int r = 0; r < 128; ++r) { const float u = x(r,d) / row[r]; sum = std::fma(u,u,sum); }
                    col[d] = sum > 0 ? std::sqrt(sum / 128) : 1.f;
                }
            }
            for (int i = 0; i < (p ? D : 128); ++i) {
                const float f = half_round(p ? col[i] : row[i]);
                require(f == scalar(p ? 2 * D + 384 + i : 2 * D + i), "unabsorbed scale or wrong axis");
            }
            const int levels = (1 << (p ? V : K)) - 1;
            for (int i = 0; i < (p ? 128 : D); ++i) {
                float lo = INFINITY, hi = -INFINITY;
                const auto scaled = [&](int j) { return (p ? x(i,j) : x(j,i)) / half_round(p ? col[j] : row[j]); };
                for (int j = 0; j < (p ? D : 128); ++j) { lo = std::min(lo, scaled(j)); hi = std::max(hi, scaled(j)); }
                float scale = half_round((hi - lo) / levels);
                lo = half_round(lo);
                require(scalar(p ? 2 * D + 128 + i : i) == scale && scalar(p ? 2 * D + 256 + i : D + i) == lo,
                        "wrong affine scale or zero");
                for (int j = 0; j < (p ? D : 128); ++j) {
                    const int r = p ? i : j, d = p ? j : i;
                    const int code = scale == 0 ? 0 : std::clamp(int(std::nearbyint((scaled(j) - lo) / scale)), 0, levels);
                    const int at = (r / 16 * (D / 16) + d / 16) * 256 + (r % 16) * 16 + d % 16;
                    const auto unpack = [&](int bit, int n) {
                        return ((bytes[bit / 8] | (bytes[bit / 8 + 1] << 8)) >> (bit & 7)) & ((1 << n) - 1);
                    };
                    const int high = p && Compact ? 3 : 4;
                    int stored = unpack(at * high + p * M * 4, high);
                    if constexpr (Refined) {
                        const int low = p ? 2 : 3;
                        stored = (stored << low) | unpack(M * (p ? 11 : 8) + at * low, low);
                    }
                    require((stored & levels) == code, "fragment permutation, level or rounding");
                    const float want = half_round(std::fma(float(code), scale, lo) * half_round(p ? col[d] : row[r]));
                    const float got = __half2float(actual[(p * 128 + r) * D + d]);
                    require(got == want && std::isfinite(got), "decoded value differs from scalar oracle");
                    energy += x(r,d) * x(r,d); noise += (want - x(r,d)) * (want - x(r,d));
                    max_error = std::max(max_error, std::abs(double(got) - want));
                }
            }
        }
        if (Compact) for (int t = 0; t < 128; ++t) {
            float residual[D]; double ss = 0;
            for (int d = 0; d < D; ++d) {
                residual[d] = __half2float(input[(128 * (page + 1) + t) * 2 * D + d]) - __half2float(actual[t * D + d]);
                ss += double(residual[d]) * residual[d];
            }
            for (int d = 0; d < D; ++d) {
                float dot = 0;
                for (int k = 0; k < D; ++k) dot = std::fma(matrix[k * D + d], residual[k], dot);
                require(__half2float(actual[2 * M + t * D + d]) == std::copysign(half_round(float(std::sqrt(ss))), dot),
                        "residual norm or projection orientation");
            }
        }
    }
    ck(cudaFree(device));
    core::RunningState state;
    journal.checkpoint(first + W + 1, state);
    require(state.bytes() == c.checkpoint(first + W + 1) && state.bytes() <= c.max_checkpoint(), "journal budget");
    core::ConversationKv snap;
    require(journal.save(snap, first + W + 1), "park");
    if constexpr (D == 128) {
        const auto version = snap.format;
        snap.format = 0x4b560100 | K;
        require(!journal.restore(snap, first + W + 1), "accepted an incompatible all-rotated prefix");
        snap.format = version;
    }
    const auto flip = [&] { return snap.k.visit(2 * c.record() + 3, 1, [](uint8_t* p, size_t, size_t) { *p ^= 1; return true; }); };
    ck(cudaMemset(v.body, 0xda, immutable.size()));
    require(flip() && !journal.restore(snap, first + W + 1), "accepted damaged final record");
    uint8_t first_byte = 0;
    ck(cudaMemcpy(&first_byte, v.body, 1, cudaMemcpyDeviceToHost));
    require(first_byte == 0xda && flip() && journal.restore(snap, first + W + 1), "non-atomic restore");
    journal.truncate(first + 1);
    require(journal.prepare(first + W, 1, nullptr, err), "reseal after rewind");
    core::ConversationKv replay;
    require(journal.save(replay, first + W + 1) && replay.k == snap.k && replay.v == snap.v, "journal drift after rewind");
    require(!journal.prepare(c.context, 1, nullptr, err), "write past maximum context");
    std::printf("D=%d K%d/V%d bytes=%d decode_max=%g source_nrmse=%g\n", D, K, V, c.record(), max_error, std::sqrt(noise/energy));
}

__global__ void recent_edges(const kernels::block_q8_0_kv* in, __half* out) {
    out[threadIdx.x] = kernels::hybrid::recent_value(in, threadIdx.x);
}

void recent_limits() {
    kernels::block_q8_0_kv values[2]{};
    values[0].d = __half_as_ushort(__float2half_rn(65504.f / 127.f));
    values[0].qs[0] = 127;
    values[0].qs[31] = -127;
    values[1].d = 1;
    values[1].qs[0] = 1;
    kernels::block_q8_0_kv* src;
    __half* dst;
    ck(cudaMalloc(&src, sizeof values)); ck(cudaMalloc(&dst, 64 * sizeof(__half)));
    ck(cudaMemcpy(src, values, sizeof values, cudaMemcpyHostToDevice));
    recent_edges<<<1,64>>>(src,dst);
    __half row[64];
    ck(cudaMemcpy(row, dst, sizeof row, cudaMemcpyDeviceToHost));
    ck(cudaFree(dst)); ck(cudaFree(src));
    require(__half2float(row[0]) == 65504.f && __half2float(row[31]) == -65504.f &&
            __half_as_ushort(row[32]) == 1 && __half2float(row[63]) == 0.f, "Q8 tail overflow or scale bleed");
}

// Reuse an already captured kernel after its original physical pages are
// unmapped. The first and last pages straddle the resident/archive boundary.
void pressure_replay() {
    constexpr core::HybridKvConfig c{128, 1, 2, 256, 4, 12545, 1, 4096};
    core::PooledKv pool;
    core::SharedKvPool shared;
    core::HybridKvPolicy journal;
    shared.pool.set_budget(128ull << 20);
    bool refused = false;
    std::string err;
    require(journal.open(c, &pool, nullptr, err) && pool.back(12289, shared, nullptr, refused, err), "pressure backing");
    std::vector<__half> data(c.warm_bytes() / 2);
    for (size_t i = 0; i < data.size(); ++i) data[i] = __float2half_rn(sinf(float(i % 431) * .025f));
    ck(cudaMemcpy(journal.keys(0), data.data(), c.warm_bytes(), cudaMemcpyHostToDevice));
    for (int p = 0; p <= 12288; p += 256) require(journal.prepare(p, 1, nullptr, err), "prepare pressure journal");
    core::ConversationKv saved, after;
    require(journal.save(saved, 12289), "save pressure journal");
    const auto view = journal.view(1);
    constexpr int count = 2 * 128 * 128;
    __half* out = nullptr;
    ck(cudaMalloc(&out, 2 * count * sizeof(__half)));
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    core::CapturedGraph graph;
    require(graph.begin(st, err), "begin pressure capture");
    for (int i = 0; i < 2; ++i)
        read_page<128, false><<<dim3(128, 2), 16, 0, st>>>(view, i ? 62 : 0, out + i * count);
    require(graph.end(st, err), "end pressure capture");
    const auto read = [&] {
        std::vector<uint16_t> result(2 * count);
        require(graph.launch(st, err), "launch pressure graph");
        ck(cudaStreamSynchronize(st));
        ck(cudaMemcpy(result.data(), out, result.size() * 2, cudaMemcpyDeviceToHost));
        return result;
    };
    const auto ref = read();
    require(std::any_of(ref.begin(), ref.begin() + count, [](auto b) { return b != 0; }) &&
            std::any_of(ref.begin() + count, ref.end(), [](auto b) { return b != 0; }), "non-empty pressure fixture");
    const auto before = shared.pool.taken();
    uint64_t released = 0;
    require(journal.reclaim_if_needed(pool, shared, st, released) && journal.tiers().archived(), "host transfer failed");
    require(shared.pool.taken() + released == before && (!core::vmm::supported() || released >= c.body_bytes() + c.tier().cache_bytes()),
            "retired KV did not return its physical pages and quota");
    std::printf("pressure: released=%llu bytes, quota=%llu\n", (unsigned long long) released, (unsigned long long) shared.pool.taken());
    require(read() == ref && journal.save(after, 12289) && saved.k == after.k && saved.v == after.v,
            "captured address, bytes or checksum changed under pressure");
    const auto low = shared.pool.taken();
    require(journal.reclaim_if_needed(pool, shared, st, released) && !released && pool.back(c.context, shared, st, refused, err) &&
            shared.pool.taken() == low, "double return or involuntary refill");
    journal.truncate(4352);
    require(journal.prepare(4352, 1, st, err), "seal after pressure rewind");
    ck(cudaStreamSynchronize(st));
    require(journal.restore(saved, 12289) && read() == ref, "restore into archived tier");
    pool.trim(0, shared);
    journal.truncate(0); journal.parked();
    require(!shared.pool.taken() && pool.back(12289, shared, st, refused, err) && shared.pool.taken() == before &&
            journal.restore(saved, 12289) && read() == ref, "park must rearm physical backing and the same graph");
    ck(cudaStreamDestroy(st)); ck(cudaFree(out));
}

void selector() {
    // 63 sealed groups, 32 permanently resident. A remote key wins, a
    // different remote page is protected by the prefill observation.
    constexpr int n = 64, d = 128;
    constexpr core::HybridKvConfig c{d, 1, 2, 256, 4, 12545, 1, 4096};
    const auto layout = c.tier();
    require(layout.pages == 65 && layout.resident == 32 && layout.far() == 33, "tier layout");
    core::PooledKv pool;
    core::SharedKvPool budget;
    core::HybridKvPolicy policy;
    std::string err;
    require(policy.open(c, &pool, nullptr, err), "tier allocation");
    budget.pool.set_budget(128ull << 20);
    bool refused = false;
    require(pool.back(c.context, budget, nullptr, refused, err), "back tiers");
    const auto v = *policy.tiers().view(1);
    ck(cudaMemset(v.counters, 0, sizeof(core::LsaCounters)));
    std::memset(policy.tiers().archive(), 0, layout.host_bytes());
    require(policy.prepare(0, 1, nullptr, err), "reset tiers at new prefix");
    std::vector<__half> index(size_t(v.pages) * 4 * d, __float2half(0));
    // Distinct bins, one high key at page 48, resident and non-resident ties.
    for (int j = 0; j < v.pages; ++j) for (int axis = 0; axis < 4; ++axis)
        index[(j * 4 + axis) * d] = __float2half(j == 48 ? 25.f : -float(j) / 8);
    ck(cudaMemcpy(v.index, index.data(), index.size() * 2, cudaMemcpyHostToDevice));
    std::vector<float> masses(v.pages * 4);
    masses[61 * 4] = 1.f;
    ck(cudaMemcpy(v.scores, masses.data(), masses.size() * 4, cudaMemcpyHostToDevice));
    core::protect_pages(v, n - 1, 1, nullptr);
    int* pos = nullptr; float* q = nullptr;
    ck(cudaMalloc(&q, 2 * d * 4)); ck(cudaMalloc(&pos, 8));
    const int positions[] = {12288, 12289};
    ck(cudaMemcpy(pos, positions, 8, cudaMemcpyHostToDevice));
    std::vector<float> query(2 * d); query[0] = 1.f;
    ck(cudaMemcpy(q, query.data(), 2 * d * 4, cudaMemcpyHostToDevice));
    core::select_pages(v, q, pos, 1, 2, nullptr);
    unsigned mask[6] = {};
    ck(cudaMemcpy(mask, v.masks, sizeof mask, cudaMemcpyDeviceToHost));
    const auto keep = [&](int i) { return (mask[i / 32] >> (i % 32)) & 1u; };
    require(keep(48) && keep(61) && !keep(50) && !keep(63), "rare or protected page missing, or future group leaked");
    require(mask[3] == 0xffffffffu && mask[4] == 0x7fffffffu, "neighbouring diffuse query inherited a mask");
    core::select_pages(v, q, pos, 1, 1, nullptr);
    core::select_pages(v, q, pos + 1, 1, 1, nullptr);
    core::select_pages(v, q + d, pos, 1, 1, nullptr);
    core::LsaCounters counts{};
    require(policy.tiers().stats(counts) && counts.probes == 5 && counts.reused == 1 && counts.diffuse == 2 &&
            counts.selected < counts.considered && counts.mapped && counts.transfers, "stride/drift or full fallback not observed");
    // Two modes separated by a small logit gap: peaked enough for the
    // entropy test, but the initial budget accounts for less than 90%.
    for (int j = 0; j < v.pages; ++j) for (int axis = 0; axis < 4; ++axis)
        index[(j * 4 + axis) * d] = __float2half(j == 0 ? 5.f : j < 32 ? 0.f : -.25f);
    ck(cudaMemcpy(v.index, index.data(), index.size() * 2, cudaMemcpyHostToDevice));
    core::select_pages(v, q, pos, 1, 1, nullptr);
    ck(cudaMemcpy(mask, v.masks, 8, cudaMemcpyDeviceToHost));
    require(policy.tiers().stats(counts) && counts.expanded && mask[0] == 0xffffffffu && mask[1] == 0x7fffffffu,
            "low retained score mass did not return to all pages");
    // Cross a warp and a mask-word boundary on every iteration. The first
    // row expands for mass; the second must independently expand for entropy.
    for (int pass = 0; pass < 8; ++pass) {
        ck(cudaMemset(v.masks, 0, sizeof mask));
        core::select_pages(v, q, pos, 1, 2, nullptr);
        ck(cudaMemcpy(mask, v.masks, sizeof mask, cudaMemcpyDeviceToHost));
        require(mask[0] == 0xffffffffu && mask[1] == 0x7fffffffu && mask[3] == mask[0] && mask[4] == mask[1],
                "inconsistent mass/entropy decision across warps");
    }
    require(policy.tiers().stats(counts) && counts.expanded == 9 && counts.diffuse == 10, "fallback decisions were conflated");
    const auto first = *policy.tiers().view(0);
    core::select_pages(first, q, pos, 1, 1, nullptr);
    ck(cudaMemcpy(mask, first.masks, 8, cudaMemcpyDeviceToHost));
    require(mask[0] == 0xffffffffu && mask[1] == 0x7fffffffu, "early global layer pruned");
    ck(cudaFree(q)); ck(cudaFree(pos));
    std::printf("selector selected=%llu considered=%llu expanded=%llu entropy=%llu reused=%llu mapped=%llu\n",
                counts.selected, counts.considered, counts.expanded, counts.diffuse, counts.reused, counts.mapped);
}
}  // namespace
int main() try {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    exercise<128, false>(); exercise<256, false>(); exercise<128, true>();
    exercise<128, false, true>(); exercise<256, false, true>();
    recent_limits();
    selector();
    pressure_replay();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "hybrid_kv_parity: %s\n", e.what());
    return 1;
}
