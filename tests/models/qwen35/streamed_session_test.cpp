// Two protected layers and one eligible layer. Compare all logits through
// scratch loan -> conflicting admission -> prompt -> swapped batch leaders.
#include "basalt/core/device.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/dense/model.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace basalt;
namespace {
void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
void need(model::Result result) { check(result.ok(), result.message); }
void upload(void* p, const void* data, size_t bytes) {
    check(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice) == cudaSuccess, "upload fixture");
}
constexpr int H = 512, F = 1024, V = 512, D = 256;
using Scores = std::vector<float>;

void exercise(bool offload, std::vector<Scores>& reference, dense::Options::Rotated mode) {
    dense::Geometry g;
    g.n_layers = 3; g.n_embd = H; g.n_ff = F; g.n_vocab = V;
    g.n_head = 2; g.n_kv = 1; g.head_dim = D; g.rope.rot = 64; g.rope.theta = 10000.f;
    g.kinds.assign(g.n_layers, dense::Mixer::Attention);
    dense::Options o;
    o.arch = "dense"; o.max_context = 17000; o.sessions = 2;
    o.rotated = mode;
    core::DeviceArena arena(12ull << 20);
    std::vector<float> norm(H, 1.f);
    auto* scale = static_cast<float*>(arena.alloc(H * 4));
    upload(scale, norm.data(), H * 4);
    dense::Weights w;
    w.out_norm = scale;
    std::vector<uint16_t> embedding(H * V);
    uint32_t seed = 127;
    const auto random = [&] { seed = 1664525u * seed + 1013904223u; return seed; };
    for (auto& v : embedding) v = (uint16_t) (0x3e00u + (random() >> 24) + (random() & 0x8000u));
    auto* emb = static_cast<uint16_t*>(arena.alloc(embedding.size() * 2));
    upload(emb, embedding.data(), embedding.size() * 2);
    w.embd = emb;
    std::vector<core::DenseTensorDesc> desc;
    std::vector<std::vector<uint8_t>> payload;
    const auto matrix = [&](int rows, int cols, bool head = false) {
        dense::Linear l;
        l.type = 8; l.rows = rows; l.cols = cols;
        const size_t size = size_t(rows) * cols / 32 * 34;
        auto& data = payload.emplace_back(size);
        for (size_t j = 0; j < size; j += 34) {
            data[j] = 0; data[j + 1] = 0x10;
            for (int k = 2; k < 34; ++k) data[j + k] = uint8_t(random() >> 24);
        }
        if (offload && !head) {
            l.stream_id = (uint32_t) desc.size();
            desc.push_back({l.stream_id, size});
        } else {
            void* p = arena.alloc(size);
            upload(p, data.data(), size);
            l.w = p;
        }
        return l;
    };
    for (int i = 0; i < g.n_layers; ++i) {
        auto& l = w.layers.emplace_back();
        l.kind = dense::Mixer::Attention;
        l.attn_norm = l.ffn_norm = l.q_norm = l.k_norm = scale;
        l.q = matrix(2 * H, H); l.k = matrix(D, H); l.v = matrix(D, H); l.o = matrix(H, H);
        l.gate = matrix(F, H); l.up = matrix(F, H); l.down = matrix(H, F);
    }
    w.head = matrix(V, H, true);
    std::string error;
    if (offload) {
        core::DenseOffloadPlan plan;
        plan.fits = true; plan.ring_slots = 3;
        for (const auto& d : desc) {
            plan.streamed_ids.push_back(d.id);
            plan.ring_slot_bytes = std::max(plan.ring_slot_bytes, d.bytes);
            plan.host_streamed_bytes += d.bytes;
        }
        w.streamer = std::make_shared<core::DenseWeightStreamer>();
        check(w.streamer->init(0, plan, desc, error), error);
        for (const auto& d : desc) std::memcpy(w.streamer->host_ptr(d.id), payload[d.id].data(), d.bytes);
    }
    auto m = dense::make_model(g, w, o, error);
    check(bool(m), error);
    auto a = dense::make_session(*m, error), b = dense::make_session(*m, error);
    check(a && b, error);
    std::vector<int32_t> text(137);
    for (auto& id : text) id = int32_t(random() % V);
    model::PrefillRequest pre;
    pre.tokens = text.data(); pre.n_tokens = pre.total_tokens = 127;
    need(a->prefill_chunk(pre));
    model::DecodeRequest d;
    d.tokens = text.data() + 127; d.pos = 127; d.n_tokens = 1;
    Scores left(V), right(V);
    size_t row = 0;
    const auto compare = [&](const Scores& scores) {
        check(std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x); }) &&
              *std::max_element(scores.begin(), scores.end()) > 0.f, "invalid head");
        if (!offload) reference.push_back(scores);
        else check(!std::memcmp(reference.at(row).data(), scores.data(), V * 4), "changed logits at row " + std::to_string(row));
        ++row;
    };
    d.logits = left.data();
    need(a->decode_window(d)); compare(left);
    if (offload) {
        check(w.streamer->all_cached(), "prompt scratch did not cache the streamed matrices");
        pre.beside = true;
        check(b->prefill_beside_rows() > b->prefill_window_rows() && b->prefill_chunk(pre).status == model::Status::Refused,
              "a second producer was allowed to reuse the ring");
        pre.beside = false;
        w.streamer->reset_stats();
    }
    ++d.tokens; ++d.pos;
    need(a->decode_window(d)); compare(left);
    if (offload) check(w.streamer->stats().bytes_transferred == 0, "warm window repeated an upload");
    pre.tokens += 3; pre.n_tokens = pre.total_tokens = 129;
    need(b->prefill_chunk(pre));
    if (offload) check(!w.streamer->cached_bytes(), "a new prompt left pointers to overwritten weights");
    model::ModelSession* slots[] = {a.get(), b.get()};
    model::DecodeRequest req[] = {d, d};
    req[1].logits = right.data();
    for (int i = 0; i < 2; ++i) {
        req[0].tokens = text.data() + 129 + i; req[1].tokens = text.data() + 132 + i;
        req[0].pos = req[1].pos = 129 + i;
        if (offload) w.streamer->reset_stats();
        need(slots[0]->decode_batch(slots, req, 2));
        compare(left); compare(right);
        if (offload) check(w.streamer->all_cached() && (!i || !w.streamer->stats().bytes_transferred), "batch lost its loan");
        std::swap(slots[0], slots[1]);
        std::swap(req[0], req[1]);
    }
    if (offload) std::printf("identical %zu logits, warm pass %llu -> %llu H2D bytes\n", row * V,
        (unsigned long long) w.streamer->host_bytes(), (unsigned long long) w.streamer->stats().bytes_transferred);
    // With space for just one extra save, keep the late boundary. A failed save
    // must stop the read before another chunk enters the ring.
    text.resize(16385, 42);
    pre.pos = 131; pre.tokens = text.data(); pre.n_tokens = pre.total_tokens = (int) text.size();
    int64_t saved = 0;
    if (offload) {
        pre.spare_checkpoints = 1;
        pre.checkpoint = [&](int64_t done) { saved = done; return false; };
        const auto stopped = a->prefill_chunk(pre);
        check(stopped.status == model::Status::Error && saved > pre.pos + pre.n_tokens / 2 &&
              saved < pre.pos + pre.n_tokens && saved % 512 == 0, "failed branch save did not stop at a late absolute boundary");
        pre.checkpoint = {};
        pre.tokens += saved - pre.pos;
        pre.n_tokens = pre.total_tokens = (int) (pre.pos + pre.n_tokens - saved);
        pre.pos = saved;
    }
    need(a->prefill_chunk(pre));
    d.pos = pre.pos + pre.n_tokens; d.tokens = text.data();
    need(a->decode_window(d)); compare(left);
    if (mode == dense::Options::Rotated::KVarN4) {
        std::vector<core::ConversationKv> cells;
        need(a->save_cells(cells, d.pos + 1));
        check(cells.size() == 1 && cells[0].heads == g.n_layers && cells[0].head_dim == D &&
              cells[0].k.size() < size_t(d.pos) * D * g.n_layers * 2, "journal persisted expanded K/V");
        need(a->restore_cells(cells, d.pos + 1));
        cells[0].k.pop_back();
        check(!a->restore_cells(cells, d.pos + 1).ok(), "truncated sealed page accepted");
    }
}
}  // namespace

int main() try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    using Mode = dense::Options::Rotated;
    std::vector<Scores> first;
    for (const auto mode : {Mode::Off, Mode::Full, Mode::Sparse, Mode::KVarN4}) {
        std::vector<Scores> reference;
        exercise(false, reference, mode);
        exercise(true, reference, mode);
        if (mode == Mode::Full) first = reference;
        if (mode == Mode::Sparse) check(first.front() == reference.front(), "short prefix pruning changed target scores");
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "dense session: %s\n", error.what());
    return 1;
}
