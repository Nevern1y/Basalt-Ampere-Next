// Independent layout and attention oracle. A NaN in an omitted V tile detects
// implementations that merely set its probabilities to zero but still read it.
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/hybrid_kv.cuh"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/rotated_kv.cuh"
#include "basalt/models/museglimmer/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace rk = basalt::kernels::rotated;
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void ck(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
template<class T> struct Device {
    T* p;
    size_t n;
    explicit Device(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    void put(const std::vector<T>& a) { require(a.size() == n, "fixture size"); ck(cudaMemcpy(p, a.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const { std::vector<T> a(n); ck(cudaMemcpy(a.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return a; }
};
__global__ void roundtrip(float* in, rk::Block* packed, __half* out) {
    const int lane = threadIdx.x, b = blockIdx.x;
    rk::store(packed + b, in[b * 32 + lane], lane);
    __syncwarp();
    if (lane < 4) reinterpret_cast<uint4*>(out)[b * 4 + lane] = rk::load8(packed[b], lane);
}
void codec() {
    constexpr int groups = 66;
    std::vector<float> input(32 * groups);
    for (int i = 1; i < groups; ++i) {
        for (int d = 0; d < 32; ++d) input[i * 32 + d] = ((d * 41 + i * 13) % 231 - 115) * .03125f;
        input[i * 32 + (i & 31)] = (i & 1 ? -126.f : 126.f) * .03125f;
    }
    std::fill(input.end() - 32, input.end(), -1.f);
    Device<float> x(input.size()); Device<rk::Block> blocks(groups); Device<__half> y(input.size());
    x.put(input); roundtrip<<<groups, 32>>>(x.p, blocks.p, y.p); ck(cudaGetLastError());
    const auto actual = blocks.get(); const auto decoded = y.get();
    double coarse_loss = 0, mixed_loss = 0;
    for (int i = 0; i < groups; ++i) {
        const auto* row = input.data() + i * 32;
        int first = 0;
        for (int d = 1; d < 32; ++d) if (fabsf(row[d]) > fabsf(row[first])) first = d;
        const float scale = fabsf(row[first]) / 126;
        uint8_t bytes[32]{};
        const uint16_t peak = __half_as_ushort(__float2half_rn(row[first]));
        std::memcpy(bytes, &peak, 2);
        for (int g = 0; g < 8; ++g) {
            int low = 0, coarse[4];
            float best = INFINITY;
            for (int j = 0; j < 4; ++j) {
                const int d = 4 * g + j;
                coarse[j] = scale ? (int) std::nearbyint(row[d] / (18 * scale)) : 0;
                const float error = d == first ? -1.f : fabsf(row[d] - scale * 18 * coarse[j]);
                if (error < best) low = j, best = error;
            }
            bytes[2 + g / 4] |= (uint8_t) (low << (2 * (g % 4)));
            int fine = 0;
            for (int j = 0; j < 4; ++j) {
                const int d = 4 * g + j;
                float want = row[d];
                if (j == low) {
                    bytes[4 + g / 2] |= (uint8_t) ((d == first ? 8 : coarse[j] & 15) << (4 * (g % 2)));
                    if (d != first) want = coarse[j] * 18 * scale;
                } else {
                    const int code = scale ? (int) std::nearbyint(row[d] / scale) : 0;
                    bytes[8 + (fine++) * 8 + g] = (uint8_t) code;
                    want = code * scale;
                }
                const float got = __half2float(decoded[32 * i + d]);
                require(got == __half2float(__float2half_rn(want)), "mixed octet, sign or refinement order");
                coarse_loss += std::pow(row[d] - coarse[j] * 18 * scale, 2);
                mixed_loss += std::pow(row[d] - got, 2);
            }
        }
        require(!std::memcmp(&actual[i], bytes, 32), "mixed group byte layout or tie breaking");
    }
    require(mixed_loss < coarse_loss / 4, "residual promotions did not reduce squared error");
    std::printf("64 peak positions/signs + zero + tie, squared error %.6f -> %.6f\n", coarse_loss, mixed_loss);
}

void hadamard(double* x) {
    for (int step = 1; step < 128; step *= 2)
        for (int i = 0; i < 128; ++i) if (!(i & step)) {
            const double u = x[i], v = x[i + step]; x[i] = u + v; x[i + step] = u - v;
        }
    for (int i = 0; i < 128; ++i) x[i] /= std::sqrt(128.0);
}
void hybrid() {
    constexpr int N = 67, H = 4, D = 128, K = 2, W = D * H, S = D * K;
    constexpr int ks = S + 16, vs = S + 48;
    std::vector<float> q(N * W), gate(q.size()), k(N * S), v(k.size());
    std::vector<int> pos(N);
    for (int i = 0; i < N; ++i) pos[i] = i;
    for (int i = 0; i < N * W; ++i) q[i] = sinf(i * 1.7f), gate[i] = cosf(i * .29f);
    for (int i = 0; i < N * S; ++i) k[i] = cosf(i * .73f), v[i] = sinf(i * .17f) * .25f;
    Device<float> dq(q.size()), dg(gate.size()), dk(k.size()), dv(v.size()), query(q.size()), out(q.size());
    Device<int> dp(N); Device<uint8_t> kc(N * ks), vc(N * vs);
    dq.put(q); dg.put(gate); dk.put(k); dv.put(v); dp.put(pos);
    ck(cudaMemset(kc.p, 0x5a, kc.n)); ck(cudaMemset(vc.p, 0x5a, vc.n));
    mg::Prep p;
    p.sh = {H, K, D, 0, 0}; p.q_scale = .0625f; p.kv_type = mg::KvType::Rotated;
    p.q = dq.p; p.k = dk.p; p.v = dv.p; p.ldq = W; p.ldk = p.ldv = S; p.pos = dp.p; p.q_out = query.p;
    p.kv.c[0] = {kc.p, vc.p, N, ks, vs};
    mg::attn_prep(p, N, nullptr);
    const auto qp = query.get();
    const auto decode = [&](const std::vector<uint8_t>& b, int stride) {
        std::vector<double> values(N * S);
        for (int r = 0; r < N; ++r) {
            for (int j = S; j < stride; ++j) require(b[r * stride + j] == 0x5a, "neighbouring cell overwritten");
            for (int i = 0; i < S; ++i) {
                const uint8_t* data = b.data() + r * stride + i / 32 * 32;
                const int g = i / 4 % 8, at = data[2 + g / 4] >> (2 * (g % 4)) & 3;
                const float peak = __half2float(__ushort_as_half(data[0] | data[1] << 8));
                const int low = data[4 + g / 2] >> (4 * (g % 2)) & 15;
                const int j = i % 4;
                const int code = at == j ? ((low ^ 8) - 8) * 18 : (int8_t) data[8 + 8 * (j - (j > at)) + g];
                const float f = j == at && low == 8 ? peak : code * (fabsf(peak) * (1.f / 126));
                values[r * S + i] = __half2float(__float2half_rn(f));
            }
        }
        return values;
    };
    const auto keys = decode(kc.get(), ks), values = decode(vc.get(), vs);
    mg::AttnPrompt a;
    a.sh = p.sh; a.kv = p.kv.c[0]; a.gate = dg.p; a.ld_gate = W; a.out = out.p; a.q = query.p;
    Device<uint16_t> bits(q.size()); Device<float> scratch(mg::attn_scratch_floats(N, H, D));
    mg::Attn d;
    d.sh = p.sh; d.kv = p.kv; d.q = query.p; d.pos = dp.p; d.gate = dg.p; d.ld_gate = W;
    d.max_keys = N; d.scratch = scratch.p; d.act = bits.p;
    auto run_decode = [&]() {
        for (int off = 0; off < N; off += mg::kBatchRows) {
            const int n = std::min(mg::kBatchRows, N - off);
            mg::Attn sub = d;
            sub.q = query.p + (size_t) off * W;
            sub.pos = dp.p + off;
            sub.gate = dg.p + (size_t) off * W;
            sub.act = bits.p + (size_t) off * W;
            mg::attn_decode(sub, n, nullptr);
        }
    };
    a.kv_type = d.kv_type = mg::KvType::Rotated;
    mg::attn_prompt(a, N, nullptr); run_decode();
    const auto full = out.get(); const auto full_d = bits.get();
    a.kv_type = d.kv_type = mg::KvType::RotatedLSA;
    mg::attn_prompt(a, N, nullptr); run_decode();
    require(full == out.get() && full_d == bits.get(), "short history must take full attention");
    for (int r : {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 66}) for (int h = 0; h < H; ++h) {
        const int ix = r * W + h * D;
        double raw[D], norm = p.eps;
        for (int i = 0; i < D; ++i) norm += double(q[ix+i]) * q[ix+i] / D;
        for (int i = 0; i < D; ++i) raw[i] = q[ix+i] * p.q_scale / std::sqrt(norm);
        hadamard(raw);
        for (int i = 0; i < D; ++i) require(fabs(qp[ix+i] - raw[i]) < 1e-5, "rotation crosses a head");
        double val[D]{}, sum = 0;
        for (int t = 0; t <= r; ++t) {
            const int off = t * S + (h / (H / K)) * D;
            double dot = 0;
            for (int i = 0; i < D; ++i) dot += raw[i] * keys[off+i];
            const double w = std::exp(dot); sum += w;
            for (int i = 0; i < D; ++i) val[i] += values[off+i] * w;
        }
        hadamard(val);
        for (int i = 0; i < D; ++i) {
            const double want = val[i] / sum / (1. + std::exp(-double(gate[ix+i])));
            require(fabs(full[ix+i] - want) < .002, "prompt: inverse rotation must precede gating");
            require(fabs(basalt::kernels::f32_from_bf16(full_d[ix+i]) - want) < .002, "decode: mixed KV / causal prefix");
        }
    }
}
// Independently unpack the physical record. Contract the sign sketch on the CPU
// rather than using the device query projection or the device's indexing helpers.
void scalar_attention(const basalt::core::HybridKvPolicy& journal, int pos, const float* query, double* result) {
    using basalt::kernels::f32_from_f16;
    using basalt::kernels::f16_from_f32;
    const auto& cfg = journal.config();
    const int bits = cfg.bits, cut = cfg.boundary(pos);
    constexpr int D = 128;
    const auto view = journal.view(0);
    std::vector<uint16_t> warm(cfg.warm_cells() * 2 * D);
    std::vector<uint8_t> cold(cfg.groups(pos) * cfg.record());
    ck(cudaMemcpy(warm.data(), journal.keys(0), cfg.fp16_bytes(), cudaMemcpyDeviceToHost));
    if (cfg.refined()) {
        std::vector<uint8_t> ring(cfg.int8_bytes());
        ck(cudaMemcpy(ring.data(), view.recent, ring.size(), cudaMemcpyDeviceToHost));
        for (size_t g = 0; g < ring.size() / 34; ++g) {
            uint16_t scale;
            std::memcpy(&scale, ring.data() + g * 34, 2);
            for (int j = 0; j < 32; ++j)
                warm[128 * 2 * D + g * 32 + j] = f16_from_f32(f32_from_f16(scale) * int8_t(ring[g * 34 + 2 + j]));
        }
    }
    ck(cudaMemcpy(cold.data(), view.body, cold.size(), cudaMemcpyDeviceToHost));
    double sketch[D]{};
    if (bits == 3) {
        std::vector<float> matrix(D * D);
        ck(cudaMemcpy(matrix.data(), view.projection, matrix.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int j = 0; j < D; ++j) for (int d = 0; d < D; ++d)
            sketch[j] += matrix[d * D + j] * double(query[d]) * std::sqrt(acos(-1.) / 2) / D;
    }
    double total = 0;
    for (int t = 0; t <= pos; ++t) {
        const int row = t % D;
        const bool native = t < cfg.native_rows() && (t < D || t >= cut);
        double original_k[D], original_v[D];
        if (native) {
            for (int d = 0; d < D; ++d) {
                original_k[d] = f32_from_f16(warm[(2 * t) * D + d]);
                original_v[d] = f32_from_f16(warm[(2 * t + 1) * D + d]);
            }
            hadamard(original_k);
            hadamard(original_v);
        }
        const auto* page = t >= D && t < cut ? cold.data() + (t / D - 1) * cfg.record() : nullptr;
        const auto scale = [&](int i) {
            uint16_t b;
            std::memcpy(&b, page + D * D * (bits == 7 ? 13 : 4 + bits) / 8 + 2 * i, sizeof b);
            return f32_from_f16(b);
        };
        float value[D];
        double dot = 0;
        for (int d = 0; d < D; ++d) {
            if (page) {
                const int index = ((row / 16 * 8 + d / 16) * 16 + row % 16) * 16 + d % 16;
                const auto field = [&](int offset, int width) {
                    const int b = offset + index * width / 8;
                    return ((page[b] | (page[b + 1] << 8)) >> (index * width % 8)) & ((1 << width) - 1);
                };
                int k = field(0, 4), v = field(D * D / 2, bits == 3 ? 3 : 4);
                if (bits == 7) {
                    k = 8 * k + field(D * D, 3);
                    v = 4 * v + field(D * D * 11 / 8, 2);
                }
                const float key = std::fma(float(bits == 3 ? k & 7 : k), scale(d), scale(D + d)) * scale(2 * D + row);
                dot += double(query[d]) * f32_from_f16(f16_from_f32(key));
                if (bits == 3) dot += (k & 8 ? 1 : -1) * sketch[d] * scale(6 * D + row);
                const float x = std::fma(float(v), scale(3 * D + row), scale(4 * D + row)) * scale(5 * D + d);
                value[d] = f32_from_f16(f16_from_f32(x));
            } else if (native) {
                dot += double(query[d]) * f32_from_f16(f16_from_f32(float(original_k[d])));
                value[d] = f32_from_f16(f16_from_f32(float(original_v[d])));
            } else {
                const int at = t < D ? t : D + (t - D) % (cfg.tail() + 512);
                dot += double(query[d]) * f32_from_f16(warm[2 * at * D + d]);
                value[d] = f32_from_f16(warm[(2 * at + 1) * D + d]);
            }
        }
        const double p = std::exp(dot);
        total += p;
        for (int d = 0; d < D; ++d) result[d] += p * value[d];
    }
    hadamard(result);
    for (int d = 0; d < D; ++d) result[d] /= 2 * total;  // zero sigmoid gate
}

// The final native query and the first sealed query can share a speculative pass.
// Neither a future sibling nor the launch bound may change an earlier row's bits.
void first_seal(mg::KvType type) {
    namespace core = basalt::core;
    constexpr int D = 128, N = 4608, W = 256;
    const bool compact = type == mg::KvType::Hybrid3Qjl;
    const core::HybridKvConfig cfg{D, 1, 1, W, compact ? 3 : 4, N, 1};
    const int cut = cfg.tail() + W;
    core::PooledKv pool;
    core::SharedKvPool budget;
    core::HybridKvPolicy journal;
    std::string error;
    bool refused = false;
    budget.pool.set_budget(32u << 20);
    require(journal.open(cfg, &pool, nullptr, error) && pool.back(N, budget, nullptr, refused, error), "first seal backing");
    const mg::SegKv kv{journal.keys(0), journal.values(0), N, 512, 512, journal.view(0)};
    Device<float> q(W * D), k(W * D), v(W * D), gate(W * D), query(W * D), output(W * D);
    Device<int> pos(W); Device<uint16_t> result(2 * D); Device<float> scratch(mg::attn_scratch_floats(2, 1, D));
    ck(cudaMemset(result.p, 0, result.n * sizeof(uint16_t)));
    std::vector<int> ids(W);
    std::vector<float> q0(W * D), k0(W * D), v0(W * D);
    gate.put(q0);
    mg::Prep p;
    p.q = q.p; p.k = k.p; p.v = v.p; p.q_out = query.p; p.pos = pos.p; p.q_scale = .125f;
    p.ldq = p.ldk = p.ldv = D; p.sh = {1,1,D,0,0}; p.kv.c[0] = kv; p.kv_type = type;
    mg::Attn a;
    a.q = query.p; a.kv = p.kv; a.sh = p.sh; a.pos = pos.p; a.max_keys = N;
    a.scratch = scratch.p; a.gate = gate.p; a.ld_gate = D; a.act = result.p;
    mg::AttnPrompt prompt;
    prompt.q = query.p; prompt.kv = kv; prompt.sh = p.sh; prompt.out = output.p; prompt.gate = gate.p; prompt.ld_gate = D;
    auto prepare = [&](int start, int n) {
        for (int t = 0; t < n; ++t) {
            ids[t] = start + t;
            for (int j = 0; j < D; ++j) {
                int i = t * D + j, x = ids[t] * D + j;
                q0[i] = sinf(.91f * (x % 4093)); k0[i] = cosf(.17f * (x % 181)); v0[i] = sinf(.33f * (x % 4091));
            }
        }
        q.put(q0); k.put(k0); v.put(v0); pos.put(ids);
        require(journal.prepare(start, n, nullptr, error), "seal frontier");
        mg::attn_prep(p, n, nullptr);
    };
    for (int t = 0; t < cut; t += W) prepare(t, W);
    prompt.pos0 = cut - W;
    prompt.kv_type = type;
    mg::attn_prompt(prompt, W, nullptr);
    const auto native = output.get();
    p.kv_type = prompt.kv_type = mg::KvType::F16;
    const auto native_q = query.get();
    mg::attn_prep(p, W, nullptr); mg::attn_prompt(prompt, W, nullptr);
    require(native_q == query.get() && native == output.get(), "native prompt changed before seal");
    prepare(cut - 1, 1);
    a.kv_type = mg::KvType::F16;
    mg::attn_decode(a, 1, nullptr);
    const auto exact = result.get();
    p.kv_type = a.kv_type = type;
    prepare(cut - 1, 2);
    mg::attn_decode(a, 2, nullptr);
    const auto joined = result.get();
    require(std::equal(exact.begin(), exact.begin() + D, joined.begin()), "future seal changed native decode");
    double ref[D]{};
    scalar_attention(journal, cut, query.get().data() + D, ref);
    for (int j = 0; j < D; ++j)
        require(std::abs(ref[j] - basalt::kernels::f32_from_bf16(joined[D + j])) < .002, "mixed native and sealed bases");
    journal.truncate(cut - 1);
    prepare(cut - 1, 1);
    mg::attn_decode(a, 1, nullptr);
    auto replay = result.get();
    require(std::equal(exact.begin(), exact.begin() + D, replay.begin()), "rollback changed the prefix basis");
    prepare(cut, 1);
    mg::attn_decode(a, 1, nullptr);
    replay = result.get();
    require(std::equal(joined.begin() + D, joined.end(), replay.begin()), "first compressed row depends on window width");
}

// Across two ring wraps each step feeds back the preceding attention result.
// Check agreement of the two independent MMA readers over the same journal.
void recurrence(mg::KvType type) {
    namespace core = basalt::core;
    constexpr int N = 9857, D = 128;
    const bool compact = type == mg::KvType::Hybrid3Qjl;
    const core::HybridKvConfig c{D, 1, 1, 256, compact ? 3 : type == mg::KvType::Hybrid7V6 ? 7 : 4, N, 1};
    core::HybridKvPolicy journal;
    core::PooledKv pool;
    core::SharedKvPool budget;
    bool refused = false;
    std::string error;
    require(journal.open(c, &pool, nullptr, error), "recurrence journal");
    budget.pool.set_budget(128u << 20);
    require(pool.back(N, budget, nullptr, refused, error), "recurrence backing");
    const mg::SegKv kv{journal.keys(0), journal.values(0), N, 512, 512, journal.view(0)};
    std::vector<float> data(256 * D), keys(data.size()), values(data.size()), zeros(data.size());
    std::vector<int> positions(256);
    Device<float> q(data.size()), k(data.size()), v(data.size()), gate(data.size()), query(data.size()), out(data.size());
    Device<int> pos(256);
    Device<uint16_t> bits(256 * D);
    Device<float> scratch(mg::attn_scratch_floats(16, 1, D));
    gate.put(zeros);
    mg::Prep p;
    p.q = q.p; p.k = k.p; p.v = v.p; p.ldq = p.ldk = p.ldv = D; p.sh = {1,1,D,0,0};
    p.kv_type = type; p.kv.c[0] = kv; p.pos = pos.p; p.q_out = query.p; p.q_scale = .125f;
    mg::Attn a;
    a.q = query.p; a.kv_type = type; a.kv = p.kv; a.sh = p.sh; a.pos = pos.p; a.max_keys = N;
    a.scratch = scratch.p; a.gate = gate.p; a.ld_gate = D; a.act = bits.p;
    mg::AttnPrompt prompt;
    prompt.q = query.p; prompt.kv_type = type; prompt.kv = kv; prompt.sh = p.sh;
    prompt.gate = gate.p; prompt.ld_gate = D; prompt.out = out.p;
    std::vector<float> last(D);
    double peak = 0, oracle = 0;
    for (int start = 0; start < N;) {
        const int rows = start < N - 129 ? 256 : 1;
        for (int t = 0; t < rows; ++t) {
            positions[t] = start + t;
            for (int i = 0; i < D; ++i) {
                const int at = t * D + i, j = (start + t) * D + i;
                data[at] = cosf(float(j % 257) * 1.03f) + last[i];
                keys[at] = sinf(float(j % 541) * .747f);
                values[at] = cosf(float(j % 223) * 2.02f) * .5f + last[i];
            }
        }
        require(journal.prepare(start, rows, nullptr, error), "invalid seal frontier");
        pos.put(positions); q.put(data); k.put(keys); v.put(values);
        mg::attn_prep(p, rows, nullptr);
        if (rows == 1) {
            prompt.pos0 = start;
            mg::attn_prompt(prompt, 1, nullptr);
            mg::attn_decode(a, 1, nullptr);
            const auto pp = out.get(); const auto tg = bits.get();
            const bool sample = (start - (N - 129)) % 32 == 0;
            double ref[D]{};
            if (sample) scalar_attention(journal, start, query.get().data(), ref);
            for (int i = 0; i < D; ++i) {
                const float next = basalt::kernels::f32_from_bf16(tg[i]);
                require(std::isfinite(pp[i]) && std::isfinite(next), "non-finite pseudo decode");
                peak = std::max(peak, std::abs(double(next) - pp[i]));
                if (sample) {
                    require(std::isfinite(ref[i]), "nonfinite scalar attention");
                    oracle = std::max({oracle, std::abs(ref[i] - pp[i]), std::abs(ref[i] - next)});
                }
                last[i] = next;
            }
        }
        start += rows;
    }
    require(peak < .002, "recurrence: prompt and decode disagree past a seal");
    std::printf("journal bits=%d pseudo_steps=129 max_prompt_decode=%g max_oracle=%g\n", c.bits, peak, oracle);
    require(oracle < .002, "sealed attention differs from scalar softmax");
}

// Nonconstant learned gains do not commute with H128. Check the positions on
// both sides of the precision transition and move a sibling across ring wrap.
void gains_and_compact() {
    constexpr int D = 128, heads = 2, W = 2 * D;
    constexpr basalt::core::HybridKvConfig cfg{D, heads, 2, 256, 7, 8192, heads};
    Device<uint8_t> mem(cfg.warm_bytes() + cfg.body_bytes());
    ck(cudaMemset(mem.p, 0x5a, mem.n));
    basalt::core::HybridKvPolicy journal;
    std::string error;
    require(journal.open(cfg, nullptr, mem.p, error), "open refined journal");
    const auto view = journal.view(1);
    const mg::SegKv kv{journal.keys(1), journal.values(1), cfg.context, int64_t(cfg.warm_row()), int64_t(cfg.warm_row()), view};
    std::vector<float> gain(D), x(W);
    for (int i = 0; i < D; ++i) gain[i] = .5f + (i % 13) * .125f;
    for (int i = 0; i < W; ++i) x[i] = float(i % 23 - 11) / 8;
    Device<float> input(W), scale(D), q(W); Device<int> pos(1);
    input.put(x); scale.put(gain);
    mg::Prep p;
    p.sh = {heads,heads,D,0,0}; p.kv.c[0] = kv; p.kv_type = mg::KvType::Hybrid7V6;
    p.q = p.k = p.v = input.p; p.q_norm = p.k_norm = scale.p; p.q_out = q.p;
    p.pos = pos.p; p.q_scale = .25f; p.ldq = p.ldk = p.ldv = W;
    double ref[D], norm = p.eps;
    for (int i = 0; i < D; ++i) norm += x[D+i] * x[D+i] / D;
    for (int i = 0; i < D; ++i) ref[i] = x[D+i] * gain[i] / std::sqrt(norm);
    hadamard(ref);
    const int end = cfg.sink + cfg.ring();
    for (int at : {127, 128, end - 1, end + 1}) {
        pos.put({at}); mg::attn_prep(p, 1, nullptr);
        const auto qp = q.get();
        for (int i = 0; i < D; ++i) require(std::abs(qp[D+i] - ref[i] * p.q_scale) < 1e-5, "Q gain or scale applied after rotation");
        if (at < cfg.sink) {
            uint16_t row[D];
            ck(cudaMemcpy(row, journal.keys(1) + at * cfg.warm_row() + D * 2, sizeof row, cudaMemcpyDeviceToHost));
            for (int i = 0; i < D; ++i) require(std::abs(basalt::kernels::f32_from_f16(row[i]) - ref[i]) < .004, "sink K gain order");
        } else {
            uint8_t row[136];
            ck(cudaMemcpy(row, view.recent + (cfg.slot(at)-128) * cfg.recent_row() + sizeof row, sizeof row, cudaMemcpyDeviceToHost));
            for (int i = 0; i < D; ++i) {
                auto* block = row + i / 32 * 34;
                const auto step = basalt::kernels::f32_from_f16(uint16_t(block[0] | block[1] << 8));
                require(std::abs(int8_t(block[2+i%32]) * step - ref[i]) < step * .51 + 1e-5, "wrong K scale group, rotation or stride");
            }
        }
    }
    mg::TreeCompact t;
    t.c[0] = kv; t.n = 1; t.len = 2; t.w0 = end - 2; t.path[1] = 3; t.cell_bytes[0] = W * 2;
    // Poison the destination only. Both K and V, including their scales,
    // must move. The neighbouring layer must not be touched.
    constexpr int bytes = 2 * heads * 136;
    ck(cudaMemset(view.recent + (cfg.ring()-1) * cfg.recent_row(), 0x11, bytes));
    mg::tree_compact(t, nullptr);
    const auto raw = mem.get();
    const auto* first = raw.data() + cfg.fp16_bytes();
    const auto* last = first + (cfg.ring()-1) * cfg.recent_row();
    require(!std::memcmp(last + bytes, first + cfg.recent_row() + bytes, bytes), "tree dropped an INT8 head or scale");
    require(std::all_of(last, last + bytes, [](uint8_t b) { return b == 0x5a; }), "tree overwrote neighbouring layer");
}

void sparse() {
    // At 16K the 64 independent reductions have 256 keys each. Both
    // poisoned 48-key tiles follow the peak in the same reduction. The
    // neighbouring reduction must discover its own peak without pruning.
    constexpr int n = 16384, hd = 128, width = 16 * hd;
    std::vector<__half> k(n * hd, __float2half(0.f)), v(k);
    std::vector<float> q(width, 0.f);
    Device<float> gate(width), query(width), out(width), scratch(mg::attn_scratch_floats(1, 16, hd));
    Device<__half> keys(k.size()), values(v.size()); Device<int> pos(1); Device<uint16_t> bits(width);
    gate.put(q); for (int i = 0; i < width; i += hd) q[i] = 1.f;
    query.put(q); pos.put({n - 1});
    mg::AttnPrompt a;
    a.pos0 = n - 1; a.sh = {16,1,hd,0,0}; a.kv = {keys.p, values.p, n};
    a.gate = gate.p; a.ld_gate = width; a.q = query.p; a.out = out.p;
    mg::Attn d;
    d.sh = a.sh; d.pos = pos.p; d.kv.c[0] = a.kv; d.q = a.q; d.gate = a.gate; d.ld_gate = width;
    d.scratch = scratch.p; d.act = bits.p; d.max_keys = n;
    const auto run = [&](mg::KvType type) {
        a.kv_type = d.kv_type = type;
        mg::attn_prompt(a, 1, nullptr); mg::attn_decode(d, 1, nullptr);
        return std::make_pair(out.get(), bits.get());
    };
    v[1792 * hd] = 2.f; keys.put(k); values.put(v);
    const auto dense = run(mg::KvType::F16);
    require(dense == run(mg::KvType::F16LSA) && dense.first[0] == 1.f / n, "diffuse scores must fall back to full attention");
    k[1536 * hd] = 24.f; k[1792 * hd] = 25.f;
    // Consecutive omitted tiles must finish all K readers before the next
    // producer, even though neither tile reaches the V barrier.
    for (int j = 1584; j < 1680; ++j) v[j * hd] = __float2half(NAN);
    keys.put(k); values.put(v);
    const auto filtered = run(mg::KvType::F16LSA);
    require(std::abs(filtered.first[0] - .7310586f) < .001 &&
            std::abs(basalt::kernels::f32_from_bf16(filtered.second[0]) - .7310586f) < .003,
            "skip poisoned history V but keep the later, rare old key");
    const auto poison = run(mg::KvType::F16);
    require(!std::isfinite(poison.first[0]) && !std::isfinite(basalt::kernels::f32_from_bf16(poison.second[0])),
            "dense positive control must see the poison");
}
}  // namespace
int main() try {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    codec(); hybrid(); sparse();
    first_seal(mg::KvType::Hybrid4); first_seal(mg::KvType::Hybrid3Qjl);
    recurrence(mg::KvType::Hybrid4); recurrence(mg::KvType::Hybrid3Qjl);
    recurrence(mg::KvType::Hybrid7V6);
    gains_and_compact();
    std::puts("rotated KV and bounded sparse prompt/decode PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "rotated KV: %s\n", e.what());
    return 1;
}
