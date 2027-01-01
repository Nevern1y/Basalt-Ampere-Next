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

struct HybridKvConfig {
    static constexpr int group = 128, sink = 128;
    int dim = 0, heads = 0, layers = 0, tile = 0;
    int bits = 4;
    int64_t context = 0;
    int queries = 0;
    int resident = 0;  // optional sealed-body quota in tokens, in whole groups
    // A group becomes readable by a query at an absolute position, not by the
    // number of rows in a call. Even the widest chunk can only seal its past.
    BASALT_KV_HD constexpr int tail() const { return bits == 4 ? 4096 : 2048; }
    // The 128-wide codec keeps the initial journal in native FP16. Its basis is
    // a function of absolute position, never of how far a speculative call went.
    // The 256-wide codec receives already rotated rows from its producer.
    BASALT_KV_HD constexpr int native_rows() const {
        return dim == 128 ? (sink + tail() + group + tile - 1) / tile * tile : 0;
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
    BASALT_KV_HD constexpr int record() const { return group * dim * (4 + bits) / 8 + 6 * (group + dim) + (bits == 3 ? 2 * group : 0); }
    constexpr uint64_t projection_bytes() const {
        return bits == 3 && body_cells() ? (uint64_t(dim) + uint64_t(queries) * tile) * dim * sizeof(float) : 0;
    }
    constexpr uint64_t body_row() const { return uint64_t(record() / group) * heads * layers; }
    constexpr uint64_t warm_row() const { return uint64_t(dim) * heads * layers * 4; }
    constexpr int64_t warm_cells() const { return context < sink + ring() ? context : sink + ring(); }
    constexpr int64_t body_cells() const { return int64_t(groups(context - 1)) * group; }
    constexpr uint64_t warm_bytes() const { return warm_row() * warm_cells(); }
    constexpr TieredKvConfig tier() const {
        const int pages = groups(context - 1);
        return {pages, resident && resident / group < pages ? resident / group : pages, layers, heads, dim, record(), tile};
    }
    constexpr uint64_t body_bytes() const { return body_row() * tier().resident * group; }
    constexpr int64_t live(int64_t pos) const { return pos - int64_t(groups(pos - 1)) * group; }
    constexpr uint64_t checkpoint(int64_t pos) const {
        return warm_row() * live(pos) + (pos && tier().far() ? uint64_t(tier().pages) * layers * sizeof(int) : 0);
    }
    constexpr uint64_t max_checkpoint() const {
        return warm_row() * (context < sink + tail() + tile ? context : sink + tail() + tile) +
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
    BASALT_KV_HD constexpr HybridKvConfig shape(int dim) const { return {dim, page_heads, 1, tile, bits}; }
};

class HybridKvPolicy {
public:
    bool open(HybridKvConfig cfg, PooledKv* pool, void* arena, std::string& error);
    bool active() const { return warm_ != nullptr; }
    const HybridKvConfig& config() const { return cfg_; }
    uint8_t* keys(int layer) const { return warm_ + size_t(layer) * cfg_.heads * cfg_.dim * 4; }
    uint8_t* values(int layer) const { return keys(layer) + size_t(cfg_.heads) * cfg_.dim * 2; }
    HybridKvView view(int layer) const {
        const size_t offset = size_t(layer) * cfg_.heads * cfg_.record();
        HybridKvView v{body_ ? body_ + offset : nullptr, cfg_.heads * cfg_.layers, cfg_.tile, cfg_.bits,
                       projection_, nullptr, cfg_.tier().resident};
        if (const auto* t = tiers_.view(layer)) {
            v.archive = tiers_.host() + offset; v.archive_heads = v.page_heads;
            v.layer_heads = cfg_.heads; v.slots = t->slots; v.cache = t->cache;
        }
        return v;
    }
    const TieredKvManager& tiers() const { return tiers_; }
    bool prepare(int64_t pos, int rows, void* stream, std::string& error);
    void truncate(int64_t pos) {
        if (sealed_ > cfg_.groups(pos - 1)) sealed_ = cfg_.groups(pos - 1);
        if (!pos || tiers_.host()) reset_ = true;
    }
    void checkpoint(int64_t pos, RunningState& state) const;
    uint64_t parked_bytes(int64_t pos) const { return (cfg_.body_row() + 1) * pos; }
    bool save(ConversationKv& out, int64_t pos) const;
    bool restore(const ConversationKv& in, int64_t pos);
private:
    HybridKvConfig cfg_;
    uint8_t *warm_ = nullptr, *body_ = nullptr;
    float* projection_ = nullptr;
    int sealed_ = 0;
    TieredKvManager tiers_;
    bool reset_ = true;
};

// Called on the sequence's stream before any overwrite of the input ring. No host
// readback, atomics or device allocation on the steady-state decode path.
bool seal_hybrid(HybridKvConfig cfg, const uint8_t* warm, HybridKvView view, int first, int count, void* stream, std::string& error);
}  // namespace basalt::core
#undef BASALT_KV_HD
