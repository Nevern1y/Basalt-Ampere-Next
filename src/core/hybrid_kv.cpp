#include "basalt/core/hybrid_kv.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/pinned.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {

bool HybridKvPolicy::open(HybridKvConfig c, PooledKv* pool, void* arena, std::string& error) {
    if ((c.dim != 128 && c.dim != 256) || c.heads < 1 || c.layers < 1 || c.layers > 65535 / c.heads ||
        (c.bits != 3 && c.bits != 4 && !c.refined()) || (c.bits == 3 && (c.dim != 128 || c.queries < c.heads || !pool)) ||
        c.tile < c.group || c.tile % c.group || c.tile > c.tail() || c.context < 1 || c.context > INT32_MAX) {
        error = "unsupported hybrid KV geometry";
        return false;
    }
    if (c.resident && (!pool || c.resident < 4096 || c.resident > c.context || c.resident % c.group ||
                       c.dim != 128 || c.bits != 4 || c.heads > 2 || c.queries < c.heads || c.queries > 32)) {
        error = "invalid hybrid KV residency quota";
        return false;
    }
    cfg_ = c;
    warm_ = pool ? static_cast<uint8_t*>(pool->add(c.warm_row(), c.fp16_cells(), error)) : static_cast<uint8_t*>(arena);
    if (!warm_) return false;
    if (c.int8_cells()) {
        recent_ = pool ? static_cast<uint8_t*>(pool->add(c.recent_row(), c.int8_cells(), error))
                       : warm_ + c.fp16_bytes();
        if (!recent_) return false;
    }
    if (c.body_cells()) {
        body_ = pool ? static_cast<uint8_t*>(pool->add(c.body_row(), c.tier().resident * c.group, error)) : warm_ + c.warm_bytes();
        if (!body_) return false;
        if (c.tier().far()) {
            auto* work = static_cast<uint8_t*>(pool->add_fixed(c.tier().workspace(), error));
            if (!work) return false;
            auto* cache = static_cast<uint8_t*>(pool->add_fixed(c.tier().cache_bytes(), error));
            if (!cache || !tiers_.open(c.tier(), work, cache, error)) return false;
        }
        if (c.projection_bytes()) {
            projection_ = static_cast<float*>(pool->add_fixed(c.projection_bytes(), error));
            if (!projection_) return false;
        }
    }
    return true;
}

bool HybridKvPolicy::reclaim_if_needed(PooledKv& pool, SharedKvPool& budget, void* stream, uint64_t& released) {
    released = 0;
    if (!tiers_.host() || tiers_.archived() || !pool.backed()) return true;
    // One slot only. Copy every live local record before publishing the host directory.
    // The hot journal, scores, heavy bits and logical selection threshold never move.
    const auto st = static_cast<cudaStream_t>(stream);
    const size_t bytes = std::min<uint64_t>(cfg_.body_bytes(), uint64_t(sealed_) * cfg_.group * cfg_.body_row());
    if (bytes && cudaMemcpyAsync(tiers_.archive(), body_, bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    tiers_.set_archived(true);
    if (!tiers_.reset(st) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    return pool.retire(tiers_.view(0)->cache, budget, released) && pool.retire(body_, budget, released);
}

bool HybridKvPolicy::prepare(int64_t pos, int rows, void* stream, std::string& error) {
    if (pos < 0 || rows <= 0 || pos > cfg_.context - rows || rows > cfg_.tile + 1) {
        error = "hybrid KV write outside the journal";
        return false;
    }
    // A rejected tree may have caused an early seal. It is still valid: every
    // contributing row precedes *all* nodes. A real rewind invalidates only its suffix.
    const int pending = cfg_.groups(pos + rows - 1);
    if (sealed_ > pending) {
        sealed_ = pending;
        reset_ = true;
    }
    if ((reset_ || !pos) && tiers_.host() && !tiers_.reset(stream, !pos)) {
        error = "cannot reset the hybrid page directory";
        return false;
    }
    reset_ = false;
    written_ = pos ? std::max(written_, pos + rows) : rows;
    if (sealed_ == pending) return true;
    if (cfg_.sink + int64_t(sealed_) * cfg_.group < pos - cfg_.ring() ||
        cfg_.sink + int64_t(pending) * cfg_.group > pos) {
        error = "hybrid KV seal outside the committed prefix";
        return false;
    }
    auto dst = view(0);
    if (tiers_.archived()) dst.resident = 0;
    if (!seal_hybrid(cfg_, warm_, dst, sealed_, pending - sealed_, stream, error)) return false;
    if (tiers_.host() && !index_sealed(*tiers_.view(0), body_, sealed_, pending - sealed_, stream)) {
        error = "cannot index newly sealed KV pages";
        return false;
    }
    sealed_ = pending;
    return true;
}

void HybridKvPolicy::checkpoint(int64_t pos, RunningState& state) const {
    const int64_t sink = std::min<int64_t>(pos, cfg_.sink);
    const int64_t recent = cfg_.live(pos) - sink;
    const auto row = cfg_.warm_row();
    if (sink) state.regions.push_back({warm_, row * sink});
    if (pos && tiers_.host()) state.regions.push_back({tiers_.view(0)->heavy, cfg_.tier().heavy_bytes()});
    if (!recent) return;
    const int64_t first = cfg_.slot(pos - recent);
    const auto count = std::min<int64_t>(recent, cfg_.sink + cfg_.ring() - first);
    auto* ring = recent_ ? recent_ : warm_ + row * cfg_.sink;
    const uint64_t stride = cfg_.recent_row();
    state.regions.push_back({ring + stride * (first - cfg_.sink), stride * count});
    if (recent > count) state.regions.push_back({ring, stride * (recent - count)});
}

namespace {
// The disk store can return a shorter prefix. Check each immutable 128-row page
// independently; keep constant bytes per logical position for its block directory.
bool checksums(const ConversationKv& in, size_t groups, size_t page, ConversationBuffer* output) {
    for (size_t g = 0; g < groups; ++g) {
        uint64_t sum = 14695981039346656037ull ^ g;
        if (!in.k.visit(g * page, page, [&](const uint8_t* p, size_t n, size_t) {
            sum = fnv1a64(p, n, sum);
            return true;
        })) return false;
        const size_t offset = g * HybridKvConfig::group;
        if (output) {
            if (!output->visit(offset, sizeof sum, [&](uint8_t* p, size_t n, size_t at) {
                std::memcpy(p, reinterpret_cast<const uint8_t*>(&sum) + at - offset, n);
                return true;
            })) return false;
        } else {
            uint64_t expected;
            if (!in.v.read(&expected, offset, sizeof expected) || sum != expected) return false;
        }
    }
    return true;
}
}  // namespace

bool HybridKvPolicy::save(ConversationKv& out, int64_t pos) const {
    if (pos < 0 || pos > cfg_.context || cfg_.groups(pos - 1) > sealed_) return false;
    out.format = cfg_.format();
    out.heads = cfg_.heads * cfg_.layers;
    out.head_dim = cfg_.dim;
    out.idx_dim = cfg_.resident;
    out.cells = pos;
    out.page_size = 1;
    const size_t page = cfg_.group * cfg_.body_row();
    const int groups = cfg_.groups(pos - 1);
    const size_t used = page * groups;
    out.k.resize_for_overwrite(cfg_.body_row() * pos);
    out.v.resize((size_t) pos);
    const size_t split = tiers_.archived() ? 0 : std::min(used, cfg_.body_bytes());
    return out.k.visit(0, split, [&](uint8_t* p, size_t n, size_t at) {
        return device_copy(p, body_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
    }) && out.k.visit(split, used - split, [&](uint8_t* p, size_t n, size_t at) {
        std::memcpy(p, tiers_.archive() + at, n);
        return true;
    }) && out.k.visit(used, out.k.size() - used, [](uint8_t* p, size_t n, size_t) {
        std::memset(p, 0, n);
        return true;
    }) && checksums(out, groups, page, &out.v);
}

bool HybridKvPolicy::restore(const ConversationKv& in, int64_t pos) {
    if (pos < 0 || pos > cfg_.context || in.format != cfg_.format() || in.cells != pos || in.page_size != 1 ||
        in.heads != cfg_.heads * cfg_.layers || in.head_dim != cfg_.dim || in.idx_dim != cfg_.resident ||
        in.k.size() != cfg_.body_row() * pos || in.v.size() != (size_t) pos) return false;
    const size_t page = cfg_.group * cfg_.body_row();
    const int groups = cfg_.groups(pos - 1);
    if (!checksums(in, groups, page, nullptr)) return false;
    const size_t split = tiers_.archived() ? 0 : std::min(page * groups, cfg_.body_bytes());
    if (!in.k.visit(0, split, [&](const uint8_t* p, size_t n, size_t at) {
        return device_copy(body_ + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
    }) || !in.k.visit(split, page * groups - split, [&](const uint8_t* p, size_t n, size_t at) {
        std::memcpy(tiers_.archive() + at, p, n);
        return true;
    })) return false;
    if (tiers_.host()) {
        if (!tiers_.reset(nullptr)) return false;
        if (groups && !index_sealed(*tiers_.view(0), body_, 0, groups, nullptr)) return false;
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) return false;
    }
    sealed_ = groups;
    written_ = pos;
    if (projection_ && groups) {
        std::string err;
        return seal_hybrid(cfg_, warm_, view(0), 0, 0, nullptr, err) && cudaStreamSynchronize(nullptr) == cudaSuccess;
    }
    return true;
}
}  // namespace basalt::core
