// One journal for all full-attention layers of one sequence. No model or CUDA headers.
#pragma once

#include "basalt/core/tiered_lsa.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define BASALT_KV_HD __host__ __device__
#else
#define BASALT_KV_HD
#endif

namespace basalt::core {
struct ConversationKv;
struct RunningState;
class PooledKv;
struct SharedKvPool;

struct HybridKvConfig {
    static constexpr int group = 128, sink = 128;
    int dim = 0, heads = 0, layers = 0, tile = 0;
    int bits = 4;  // 3 + QJL / 3, 4 / 4, or 7 / 6 with a rotated INT8 journal
    int64_t context = 0;
    int queries = 0;
    int resident = 0;  // optional sealed-body quota in tokens, in whole groups
    // A group becomes readable by a query at an absolute position, not by the
    // number of rows in a call. Even the widest chunk can only seal its past.
    BASALT_KV_HD constexpr bool refined() const { return bits == 7; }
    BASALT_KV_HD constexpr int tail() const { return bits == 3 ? 2048 : 4096; }
    // The 128-wide FP16 journals preserve the exact prefix. Q8 journals
    // and the 256-wide producer always write in the rotated basis.
    BASALT_KV_HD constexpr int native_rows() const {
        return dim == 128 && !refined() ? (sink + tail() + group + tile - 1) / tile * tile : 0;
    }
    BASALT_KV_HD constexpr int groups(int64_t query) const {
        const int64_t start = query / tile * tile;
        return start > sink + tail() ? int((start - sink - tail()) / group) : 0;
    }
    BASALT_KV_HD constexpr int boundary(int64_t query) const { return sink + groups(query) * group; }
    BASALT_KV_HD constexpr int ring() const { return tail() + 2 * tile; }
    BASALT_KV_HD constexpr int slot(int64_t pos) const {
        return pos < sink ? int(pos) : sink + int((pos - sink) % ring());
    }
    BASALT_KV_HD constexpr int record() const {
        return group * dim * (refined() ? 13 : 4 + bits) / 8 + 6 * (group + dim) + (bits == 3 ? 2 * group : 0);
    }
    // A tree writes its nodes at physical indices, not at their depths. Do not
    // let siblings straddle the change in cell representation at the sink.
    constexpr int tree_width(int64_t pos, int width) const {
        return refined() && pos < sink && pos + width > sink ? int(sink - pos) : width;
    }
    constexpr uint64_t projection_bytes() const {
        return bits == 3 && body_cells() ? (uint64_t(dim) + uint64_t(queries) * tile) * dim * sizeof(float) : 0;
    }
    constexpr uint64_t body_row() const { return uint64_t(record() / group) * heads * layers; }
    constexpr uint64_t warm_row() const { return uint64_t(dim) * heads * layers * 4; }
    constexpr int64_t warm_cells() const { return context < sink + ring() ? context : sink + ring(); }
    constexpr int64_t body_cells() const { return int64_t(groups(context - 1)) * group; }
    constexpr int64_t fp16_cells() const { return refined() && context > sink ? sink : warm_cells(); }
    constexpr uint64_t fp16_bytes() const { return warm_row() * fp16_cells(); }
    constexpr uint64_t int8_bytes() const { return recent_row() * int8_cells(); }
    constexpr int64_t int8_cells() const { return warm_cells() - fp16_cells(); }
    BASALT_KV_HD constexpr int64_t recent_row() const {
        return int64_t(dim) * heads * layers * (refined() ? 34 : 64) / 16;
    }
    constexpr uint64_t warm_bytes() const { return fp16_bytes() + int8_bytes(); }
    uint64_t pool_bytes(int64_t positions, uint64_t granule) const {
        if (positions <= 0) return 0;
        auto pages = [&](uint64_t row, int64_t length) {
            const uint64_t n = row * (positions < length ? positions : length);
            return granule ? (n + granule - 1) / granule * granule : n;
        };
        return pages(warm_row(), fp16_cells()) + pages(recent_row(), int8_cells()) +
               pages(body_row(), int64_t(tier().resident) * group) + pages(projection_bytes(), 1) +
               pages(tier().workspace(), 1) + pages(tier().cache_bytes(), 1);
    }
    constexpr uint64_t live_bytes(int64_t pos) const {
        const auto prefix = pos < sink ? pos : sink;
        return warm_row() * prefix + recent_row() * (live(pos) - prefix);
    }
    constexpr TieredKvConfig tier() const {
        const int pages = groups(context - 1);
        return {pages, resident && resident / group < pages ? resident / group : pages, layers, heads, dim, record(), tile};
    }
    constexpr uint64_t body_bytes() const { return body_row() * tier().resident * group; }
    constexpr int64_t live(int64_t pos) const { return pos - int64_t(groups(pos - 1)) * group; }
    // At a tile boundary the oldest live journal still spans tail + tile.
    // The tiered heavy-hitter counters have no historical copy.
    constexpr int checkpoint_lag() const { return tier().far() ? 0 : tile; }
    constexpr bool retains(int64_t pos, int64_t written) const {
        return pos <= sink || written <= pos - (live(pos) - sink) + ring();
    }
    constexpr uint64_t checkpoint(int64_t pos) const {
        return live_bytes(pos) + (pos && tier().far() ? uint64_t(tier().pages) * layers * sizeof(int) : 0);
    }
    constexpr uint64_t max_checkpoint() const {
        const int64_t n = context < sink + tail() + tile ? context : sink + tail() + tile;
        const int64_t prefix = n < sink ? n : sink;
        return warm_row() * prefix + recent_row() * (n - prefix) +
               (tier().far() ? uint64_t(tier().pages) * layers * sizeof(int) : 0);
    }
    constexpr int format() const { return (dim == 128 ? 0x4b560200 : 0x4b560100) | bits | (resident ? 16 : 0); }
};

// A head's body is group-major, then layer, then head. The journal is time-major.
// The addresses never move, including when a captured window crosses a seal.
struct HybridKvView {
    uint8_t* body = nullptr;
    int page_heads = 0;
    int tile = 0;
    int bits = 0;
    float* projection = nullptr;
    uint8_t* archive = nullptr;
    int resident = 0;
    const int* slots = nullptr;
    uint8_t* cache = nullptr;
    int layer_heads = 0, archive_heads = 0;
    uint8_t* recent = nullptr;  // first key of this layer's INT8 ring; excludes the FP16 sink
    BASALT_KV_HD constexpr HybridKvConfig shape(int dim) const { return {dim, page_heads, 1, tile, bits}; }
};

class HybridKvPolicy {
public:
    bool open(HybridKvConfig cfg, PooledKv* pool, void* arena, std::string& error);
    bool active() const { return warm_ != nullptr; }
    bool retains(int64_t pos) const { return cfg_.retains(pos, written_); }
    void restored(int64_t pos) { truncate(pos); written_ = pos; }
    const HybridKvConfig& config() const { return cfg_; }
    uint8_t* keys(int layer) const { return warm_ + size_t(layer) * cfg_.heads * cfg_.dim * 4; }
    uint8_t* values(int layer) const { return keys(layer) + size_t(cfg_.heads) * cfg_.dim * 2; }
    HybridKvView view(int layer) const {
        const size_t offset = size_t(layer) * cfg_.heads * cfg_.record();
        HybridKvView v{body_ ? body_ + offset : nullptr, cfg_.heads * cfg_.layers, cfg_.tile, cfg_.bits,
                       projection_, nullptr, cfg_.tier().resident};
        v.layer_heads = cfg_.heads;
        v.recent = recent(layer);
        if (const auto* t = tiers_.view(layer)) {
            v.archive = tiers_.host() + offset; v.archive_heads = v.page_heads;
            v.slots = t->slots; v.cache = t->cache;
        }
        return v;
    }
    uint8_t* recent(int layer) const {
        return recent_ ? recent_ + size_t(layer) * (cfg_.recent_row() / cfg_.layers) : nullptr;
    }
    const TieredKvManager& tiers() const { return tiers_; }
    bool prepare(int64_t pos, int rows, void* stream, std::string& error);
    bool reclaim_if_needed(PooledKv& pool, SharedKvPool& budget, void* stream, uint64_t& released);
    void parked() { tiers_.set_archived(false); }
    void truncate(int64_t pos) {
        if (!pos) written_ = 0;
        if (sealed_ > cfg_.groups(pos - 1)) sealed_ = cfg_.groups(pos - 1);
        if (!pos || tiers_.host()) reset_ = true;
    }
    void checkpoint(int64_t pos, RunningState& state) const;
    uint64_t parked_bytes(int64_t pos) const { return (cfg_.body_row() + 1) * pos; }
    bool save(ConversationKv& out, int64_t pos) const;
    bool restore(const ConversationKv& in, int64_t pos);
private:
    HybridKvConfig cfg_;
    uint8_t *warm_ = nullptr, *recent_ = nullptr, *body_ = nullptr;
    float* projection_ = nullptr;
    int sealed_ = 0;
    int64_t written_ = 0;   // includes rejected speculative writes, unlike the accepted history
    TieredKvManager tiers_;
    bool reset_ = true;
};

// Called on the sequence's stream before any overwrite of the input ring. No host
// readback, atomics or device allocation on the steady-state decode path.
bool seal_hybrid(HybridKvConfig cfg, const uint8_t* warm, HybridKvView view, int first, int count, void* stream, std::string& error);
}  // namespace basalt::core
#undef BASALT_KV_HD
