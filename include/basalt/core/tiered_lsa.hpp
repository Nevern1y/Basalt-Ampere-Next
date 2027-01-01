#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {
// The cap is in sealed positions. The prefill copy holds only one layer; a
// decode cache is partitioned by layer and replaces only host-backed pages.
struct TieredKvConfig {
    int pages = 0, resident = 0, layers = 0, heads = 0, width = 0, record = 0, tile = 0;
    static constexpr int max_rows = 64;
    static constexpr int score_rows = 128;  // 32 query heads x four tiles per page in the observation row
    constexpr int far() const { return pages - resident; }
    int cache() const { return std::min(far(), std::max(1, resident / 4)); }
    uint64_t layer_bytes() const { return uint64_t(heads) * record; }
    // Pre-admit the worst case: pressure must never need a new host allocation.
    uint64_t host_bytes() const { return far() ? uint64_t(pages) * layers * layer_bytes() : 0; }
    uint64_t stage_bytes() const { return far() ? uint64_t(pages) * layer_bytes() : 0; }
    uint64_t cache_bytes() const { return cache() * layers * layer_bytes(); }
    uint64_t index_bytes() const { return uint64_t(pages) * layers * heads * width * 4 * sizeof(uint16_t); }
    uint64_t map_bytes() const { return uint64_t(layers) * (pages * 2 + cache() * 2 + 2 + 32 * width) * sizeof(int); }
    uint64_t heavy_bytes() const { return uint64_t(pages) * layers * sizeof(int); }
    uint64_t mask_bytes() const { return uint64_t(max_rows) * ((pages + 31) / 32) * sizeof(uint32_t); }
    uint64_t workspace() const {
        return far() ? stage_bytes() + index_bytes() + map_bytes() + heavy_bytes() +
                       uint64_t(pages) * score_rows * sizeof(float) + mask_bytes() + 256 : 0;
    }
};

struct LsaCounters {
    unsigned long long selected, considered, diffuse, expanded, transfers, hits, mapped, probes, reused;
};
struct TieredKvView {
    uint8_t* host = nullptr;
    uint8_t* stage = nullptr;
    uint8_t* cache = nullptr;
    uint16_t* index = nullptr;
    int *slots = nullptr, *owners = nullptr, *ages = nullptr, *wanted = nullptr, *heavy = nullptr;
    float* scores = nullptr;
    int* anchor = nullptr;
    uint32_t* masks = nullptr;
    LsaCounters* counters = nullptr;
    int resident = 0, pages = 0, capacity = 0, heads = 0;
    int local = 0;  // physical prefix for seal/prefill; resident is the immutable selection threshold
    mutable uint64_t staged = 0;  // host-side prefill submissions, not mapped loads
    int layer = 0, page_heads = 0, tile = 0;
};

class TieredKvManager {
public:
    TieredKvManager() = default;
    TieredKvManager(const TieredKvManager&) = delete;
    TieredKvManager& operator=(const TieredKvManager&) = delete;
    ~TieredKvManager();
    bool open(TieredKvConfig config, uint8_t* workspace, uint8_t* cache, std::string& error);
    bool archived() const { return mapped_ && !layers_.front().local; }
    uint64_t staged_bytes() const {
        uint64_t n = 0;
        for (const auto& v : layers_) n += v.staged;
        return n;
    }
    void set_archived(bool down) { for (auto& v : layers_) v.local = down ? 0 : v.resident; }
    uint8_t* host() const { return mapped_; }
    uint8_t* archive() const { return archive_; }
    const TieredKvView* view(int layer) const { return mapped_ ? &layers_[(size_t) layer] : nullptr; }
    bool reset(void* stream, bool clear_history = false);
    bool stats(LsaCounters& result) const;
private:
    TieredKvConfig cfg_;
    uint8_t *archive_ = nullptr, *mapped_ = nullptr, *work_ = nullptr;
    std::vector<TieredKvView> layers_;
};

bool index_sealed(const TieredKvView& v, uint8_t* body, int first, int count, void* stream);
void select_pages(const TieredKvView& v, const float* queries, const int32_t* pos, int heads, int rows, void* stream);
void protect_pages(const TieredKvView& v, int count, int heads, void* stream);
}  // namespace basalt::core
