// include/basalt/core/tier_policy.hpp - the admission and placement rules of the expert tiers, free of CUDA so a
// CPU test can drive them with synthetic id streams.
#pragma once

#include "basalt/core/phase_budget.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

namespace basalt::core::policy {

constexpr int kPromoteWindow = 64;              // tokens within which a repeat miss earns a VRAM slot
constexpr uint64_t kPieceBytes = 1ull << 20;    // largest single promotion copy
constexpr int kPeerGapPieces = 3;               // second card exchange pieces per layer: about what one head leaves its bus
constexpr uint64_t kPeerMoveAge = 1280;         // lookups (~32 windows) the second card's victim must be older than the main card's
constexpr int kPromoteUses = 12;                // CPU uses that earn a VRAM slot when the RAM tier caches the file
constexpr int kUseHalfLife = 128;               // tokens after which those counts halve

/// One more CPU use of an expert: true, and the count starts over, when it reaches `threshold` (1: every use admits).
inline bool count_use(uint16_t& uses, int threshold = kPromoteUses) {
    if (++uses < threshold) return false;
    uses = 0;
    return true;
}

/// Whether the tokens from `token` to `token + n` cross a multiple of `period` (0: never).
inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
    return period > 0 && token / period != (token + n) / period;
}

/// Whether the tokens from `token` to `token + n` cross a kUseHalfLife boundary.
inline bool use_half_life(uint64_t token, uint64_t n) { return crosses(token, n, kUseHalfLife); }

/// The most lookups a tier that picks its main card victims by use counts for an expert: one that was hot long ago gives way
/// within a few halvings.
constexpr uint16_t kLookCap = 15;

/// One more lookup of an expert, for a tier that picks its main card victims by use; the count stops at kLookCap.
inline void count_look(uint16_t& looks) {
    if (looks < kLookCap) ++looks;
}

/// With victims picked by use: whether a slot whose expert has `looks_a` lookups and was last used at `stamp_a` gives way
/// before one with `looks_b` and `stamp_b`. Fewer lookups first; the one used longest ago among equals.
inline bool yields_before(uint16_t looks_a, uint64_t stamp_a, uint16_t looks_b, uint64_t stamp_b) {
    return looks_a != looks_b ? looks_a < looks_b : stamp_a < stamp_b;
}

/// `last` is the token + 1 of the previous miss of an expert (0 = never); true when it falls within `window` tokens.
inline bool repeat_miss(uint64_t last, uint64_t token, int window) {
    return last != 0 && token + 1 - last <= (uint64_t) window;
}

/// How many experts of every layer each place holds.
struct Homes {
    int main = 0;   ///< on the main card and nowhere else; 0 when its slots are only copies of the RAM tier
    int peer = 0;   ///< on the second card and nowhere else
    int ram = 0;    ///< pinned in RAM
    int file = 0;   ///< read from the pack
};

/// `main_slots`: what the main card can hold through a prompt at the full context; `peer_slots`: the room on the second
/// card (0 without one); `ram_slots`: the room in RAM above the floor right now; `ram_cap`: the places per layer the
/// machine has for the tier whatever else is running (its total RAM less the engine's own buffers and the floor, not
/// limited to one layer's experts), or -1 when the tier's size was given and `ram_slots` is all there is.
/// The main card keeps its homes unless `ram_cap` takes what the second card does not and as many places again as the
/// main card would have homed: copies-only decodes slower than homes, so it is picked only where RAM leaves no doubt.
/// The choice reads `ram_cap` alone, so page-cache state and other readings of free memory never move it; `ram_slots`
/// only sizes the tier. What RAM cannot take stays in the file, so a shortfall of N places puts N experts there.
inline Homes plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap) {
    Homes h;
    h.peer = peer_slots < n_expert ? peer_slots : n_expert;
    const int left = n_expert - h.peer;
    const int homed = main_slots < left ? main_slots : left;
    const bool roomy = ram_cap < 0 ? ram_slots >= left : ram_cap >= left + homed;
    if (!roomy) h.main = homed;
    const int rest = left - h.main;
    h.ram = ram_slots < rest ? ram_slots : rest;
    h.file = rest - h.ram;
    return h;
}

/// Host RAM room a tier covering `n_layers` of the model's `total_layers` MoE layers counts toward `plan_homes`'s
/// `ram_cap` (the whole machine's expert RAM room shared proportionally by layer count). When this tier owns every
/// layer (`total_layers <= n_layers`, including `total_layers == 0`), returns `whole_room` unchanged.
inline uint64_t split_ram_share(uint64_t whole_room, int n_layers, int total_layers) {
    if (n_layers <= 0 || total_layers <= n_layers) return whole_room;
    const uint64_t n = (uint64_t) n_layers, t = (uint64_t) total_layers;
    return (whole_room / t) * n + (whole_room % t) * n / t;
}

/// Where the expert at routing rank `r` lives: the main card's homes first, then the head of the RAM tier when the
/// main card's slots copy it (`copies` slots), the second card's homes, the rest of the RAM tier, the file.
enum class Place { Main, Peer, Ram, File };
inline Place place_of_rank(const Homes& h, int copies, int r) {
    if (r < h.main) return Place::Main;
    const int lead = h.main > 0 ? 0 : copies < h.ram ? copies : h.ram;
    if (r - h.main < lead) return Place::Ram;
    if (r - h.main - lead < h.peer) return Place::Peer;
    return r < h.main + h.peer + h.ram ? Place::Ram : Place::File;
}

/// Several second cards: card c holds the second-card homes of layers [lo[c], hi[c]) and of no other layer, so each layer
/// still has exactly one second card. Blocks are contiguous and differ by at most one layer, the larger ones first.
struct PeerBlocks {
    std::vector<int> lo, hi;
};
inline PeerBlocks split_layers(int n_layers, int n_cards) {
    PeerBlocks b;
    const int each = n_layers / n_cards, extra = n_layers % n_cards;
    for (int c = 0, at = 0; c < n_cards; ++c) {
        b.lo.push_back(at);
        at += each + (c < extra ? 1 : 0);
        b.hi.push_back(at);
    }
    return b;
}
inline int owner_of(const PeerBlocks& b, int layer) {
    for (size_t c = 0; c < b.lo.size(); ++c)
        if (layer >= b.lo[c] && layer < b.hi[c]) return (int) c;
    return -1;
}
/// The second-card homes every layer gets: the fewest any card holds for its own block. `block_bytes[c]`: one slot in
/// every layer of card c's block (256-rounded blobs, the per-layer term of the tier's `one_each`); `reserve`: what each
/// card leaves free. One card with every layer is the single second card's count.
inline int uniform_peer_slots(const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes, uint64_t reserve,
                              int n_expert) {
    uint64_t slots = (uint64_t) n_expert;
    for (size_t c = 0; c < room.size(); ++c)
        slots = std::min<uint64_t>(slots, room[c] > reserve && block_bytes[c] > 0 ? (room[c] - reserve) / block_bytes[c] : 0);
    return (int) slots;
}
/// Blocks sized to each card's room: the contiguous split, in card order and with every card holding at least one layer,
/// that gives every layer the most second-card homes `homes` such that each card's block fits:
/// homes * (one slot in every layer of the block) <= room - reserve. `layer_bytes[l]`: one slot of layer l (256-rounded,
/// as the tier's one_each). `homes` 0 (blocks by count, for the record) when even one home per layer does not fit or there
/// are more cards than layers. Feasibility only falls as homes rise, so a binary search finds the best count; each count
/// is checked exactly over every contiguous split (reach[c][i]: the first c cards can hold the first i layers). Filling
/// each card as far as it goes is NOT enough when the cards' rooms differ: a big early block can starve a small card.
inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room, uint64_t reserve,
                                 int n_expert, int& homes) {
    const int L = (int) layer_bytes.size(), n = (int) room.size();
    auto fill = [&](uint64_t h, PeerBlocks& b) {
        // from[c][i]: where card c-1's block starts when the first c cards hold exactly the first i layers, -1: cannot
        std::vector<std::vector<int>> from((size_t) n + 1, std::vector<int>((size_t) L + 1, -1));
        from[0][0] = 0;
        for (int c = 0; c < n; ++c) {
            const uint64_t cap = room[(size_t) c] > reserve ? room[(size_t) c] - reserve : 0;
            for (int i = 0; i < L; ++i) {
                if (from[(size_t) c][(size_t) i] < 0) continue;
                uint64_t sum = 0;
                for (int j = i; j < L; ++j) {   // card c takes layers [i, j]
                    sum += layer_bytes[(size_t) j];
                    if (h * sum > cap) break;
                    if (from[(size_t) c + 1][(size_t) j + 1] < 0) from[(size_t) c + 1][(size_t) j + 1] = i;
                }
            }
        }
        if (from[(size_t) n][(size_t) L] < 0) return false;
        b.lo.assign((size_t) n, 0);
        b.hi.assign((size_t) n, 0);
        for (int c = n, i = L; c > 0; --c) {
            b.hi[(size_t) c - 1] = i;
            i = from[(size_t) c][(size_t) i];
            b.lo[(size_t) c - 1] = i;
        }
        return true;
    };
    homes = 0;
    PeerBlocks best = split_layers(L, n > 0 ? n : 1);
    if (n < 1 || n > L) return best;
    int lo = 1, hi = n_expert;
    PeerBlocks b;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (fill((uint64_t) mid, b)) {
            homes = mid;
            best = b;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

/// A second-card slot in its own card's numbering: the card's first layer starts at 0. The tier's global slot of
/// (layer, n) is layer * homes_peer + n.
inline int32_t local_slot(const PeerBlocks& b, int homes_peer, int layer, int n) {
    return (int32_t) ((layer - b.lo[(size_t) owner_of(b, layer)]) * homes_peer + n);
}

/// Slots per layer in proportion to `weights` (one per layer), `per_layer` a layer on average: the same total as every layer
/// holding `per_layer`, each layer within [lo, hi]. Shares are rounded down, then the slots left go one at a time to the
/// layers furthest below their exact share (the lower layer first on a tie), so the same weights always give the same
/// layout. When the bounds cannot hold the total, it holds as much of it as they allow.
inline std::vector<int64_t> layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi) {
    const size_t n = weights.size();
    std::vector<int64_t> out(n, 0);
    if (n == 0) return out;
    const int64_t total = per_layer * (int64_t) n;
    double sum = 0;
    for (float w : weights) sum += w > 0 ? w : 0;
    std::vector<double> exact(n);
    for (size_t l = 0; l < n; ++l) exact[l] = sum > 0 ? (double) total * (weights[l] > 0 ? weights[l] : 0) / sum : (double) per_layer;
    int64_t have = 0;
    for (size_t l = 0; l < n; ++l) {
        out[l] = std::clamp<int64_t>((int64_t) exact[l], lo, hi);
        have += out[l];
    }
    while (have != total) {
        const bool up = have < total;
        size_t pick = n;
        double gap = 0;
        for (size_t l = 0; l < n; ++l) {
            if (up ? out[l] >= hi : out[l] <= lo) continue;
            const double g = up ? exact[l] - (double) out[l] : (double) out[l] - exact[l];
            if (pick == n || g > gap) {
                pick = l;
                gap = g;
            }
        }
        if (pick == n) break;
        out[pick] += up ? 1 : -1;
        have += up ? 1 : -1;
    }
    return out;
}

/// Misses of a layer go half to the CPU (rounded up) and the rest to the bus; the file-backed ones can only go to the
/// CPU. Returns how many of the `pinned` misses the bus fetches, given `file` file-backed misses.
inline int bus_count(int pinned, int file) {
    const int m = pinned + file;
    const int cpu = (m + 1) / 2 > file ? (m + 1) / 2 : file;
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

/// Scratch slots on a second card for the misses its own link fetches: the most a layer sends it.
constexpr int kPeerFetchSlots = 8;

/// Splits `bus` PCIe-fetched misses between the main card's link (`link0`) and the peer card's link (`link1`),
/// weighted by their measured PCIe link rates. On symmetric links (`link0 == link1`), equals `bus / 2` for `bus >= 2`;
/// on asymmetric links (e.g., PCIe 5.0 x16 + PCIe 4.0 x4), keeps proportionally more misses on the faster link so the
/// slower link never becomes the straggler for the adaptive bus controller.
inline int adaptive_peer_bus_count(int bus, double link0 = 1.0, double link1 = 1.0) {
    if (bus < 2) return 0;
    if (link0 <= 0.0 || link1 <= 0.0) return bus / 2;
    const double share = link1 / (link0 + link1);
    const int n = (int) std::floor((double) bus * share + 1e-9);
    return std::clamp(n, 0, bus - 1);
}

/// Of the bus's misses (bus_count), how many a second card fetches over its own link and computes, the main card's link
/// taking the rest. Splits evenly across both links whenever the bus takes at least two misses (including odd miss counts
/// in speculative/batched windows where one link carrying 3+ blobs would bottleneck behind the CPU).
inline int peer_bus_count(int pinned, int file) { return adaptive_peer_bus_count(bus_count(pinned, file)); }

/// The bus's share of the misses an adaptive split hands to the PCIe bus instead of the CPU experts, per card and
/// decode-window regime (bus_regime): it starts at the even split, where adaptive_bus_count is bus_count, and walks
/// by kBusShareStep toward whatever the machine's bus and CPU finish first.
constexpr float kBusShareInit = 0.50f;
constexpr float kBusShareMin = 0.15f;
constexpr float kBusShareMax = 0.75f;
constexpr float kBusShareStep = 0.005f;
constexpr int kBusSmallMaxTokens = 2;   // a window of at most this many tokens is the small regime
constexpr int kBusRegimes = 2;

/// The regime a window of `n_tokens` decodes in: 0 the short windows, 1 the longer ones; their bus fetches and CPU
/// experts overlap differently, so each keeps its own share.
inline int bus_regime(int n_tokens) { return n_tokens <= kBusSmallMaxTokens ? 0 : 1; }

/// Like bus_count, at `share` instead of the even split: of `pinned + file` misses, `share` of them (rounded down)
/// would go to the bus, keeping at least 1 probe fetch whenever `pinned > 0` and `m >= 2` so small-K single-token
/// windows (e.g. K=6 at kBusShareMin=0.15) still observe fetch_ev_ and can recover from the floor; the CPU keeps every
/// file-backed miss and the bus never takes more than `pinned`. At share == kBusShareInit this is exactly bus_count.
inline int adaptive_bus_count(int pinned, int file, float share) {
    const float s = std::clamp(share, kBusShareMin, kBusShareMax);
    const int m = pinned + file;
    int want_bus = (int) ((float) m * s);
    if (want_bus == 0 && pinned > 0 && m >= 2) want_bus = 1;
    const int cpu = std::max(file, m - want_bus);
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

/// One fetch observation (the CPU share joined, the bus not awaited): the share shrinks when the bus was still busy,
/// grows when it was idle, and always stays in [kBusShareMin, kBusShareMax].
inline float update_bus_share(float share, bool bus_busy) {
    const float next = share + (bus_busy ? -kBusShareStep : kBusShareStep);
    return next < kBusShareMin ? kBusShareMin : next > kBusShareMax ? kBusShareMax : next;
}

/// The second card's share is queued before its plan, so its grouped kernels run this many groups side by side and stride
/// over the rest: about the experts a window of `n_tok` rows sends it.
inline int64_t peer_groups(int n_tok) { return 2 * (int64_t) n_tok + 1; }

/// Copies of at most kPieceBytes needed for `bytes`.
inline int pieces(uint64_t bytes) { return (int) ((bytes + kPieceBytes - 1) / kPieceBytes); }

/// Slots per layer that fit in `free_bytes` with `keep` left free; at most `most`.
inline int64_t slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most) {
    if (free_bytes <= keep || one_each == 0 || most <= 0) return 0;
    const uint64_t n = (free_bytes - keep) / one_each;
    return n < (uint64_t) most ? (int64_t) n : most;
}

/// Extra slots per layer beside `per_layer` open ones: what `free_bytes` holds above the tier's own room (`room`) and the
/// reserve (`floor`), within the expert count and the slot cap (`cap` < 0: none).
inline int64_t grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer, int n_expert, int64_t cap) {
    const int64_t limit = cap >= 0 && cap < n_expert ? cap : n_expert;
    return slots_beside(PhaseBudget{free_bytes, floor}.available(), room, one_each, limit - per_layer);
}

/// Whether a tier of `base` + `ext` slots per layer honours an exact count of `asked` per layer (`asked` <= 0: auto,
/// anything goes). The plan caps its slots at the count, so fewer than it means the card could not hold it.
inline bool holds_exact(int64_t asked, int64_t base, int64_t ext) { return asked <= 0 || base + ext >= asked; }

/// Slots per layer a lent arena opens again with: all `lent` when they fit above the reserve, else what fits above the
/// tier's own room and the reserve.
inline int64_t reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent) {
    const auto available = PhaseBudget{free_bytes, floor}.available();
    const int64_t whole = slots_beside(available, 0, one_each, lent);
    return whole == lent ? lent : slots_beside(available, room, one_each, lent);
}

/// The pinned expert of a layer to give up: the least recently used one not in `busy[0..n_busy)`; ties to the lowest id.
/// `idx[e] >= 0` marks pinned experts, `stamp[e]` the last use. Returns -1 when none qualifies.
inline int pick_victim(const int32_t* idx, const uint64_t* stamp, int n_expert, const int* busy, int n_busy) {
    int best = -1;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        bool skip = false;
        for (int i = 0; i < n_busy; ++i) skip = skip || busy[i] == e;
        if (skip) continue;
        if (best < 0 || stamp[e] < stamp[best]) best = e;
    }
    return best;
}

/// Asymmetric PCIe peer promotion parameters derived from measured main/peer H2D bandwidths.
struct PeerAdaptPolicy {
    int max_swaps = 0;
    float min_use = 2.0f;
    float min_margin = 1.5f;
};

/// Scales swap count, minimum admission count, and eviction hysteresis for asymmetric multi-GPU links so a slow peer link
/// (e.g. PCIe 4.0 x4 ~6.4 GB/s beside PCIe 4.0 x16 ~26.3 GB/s) does not stall active decode windows on low-gain churn.
inline PeerAdaptPolicy peer_adapt_policy(int base_swaps, double main_gbps, double peer_gbps, uint64_t blob_bytes) {
    if (base_swaps <= 0) return {0, 2.0f, 1.5f};
    if (main_gbps <= 0.0 || peer_gbps <= 0.0) return {base_swaps, 2.0f, 1.5f};
    const double ratio = std::clamp(peer_gbps / main_gbps, 0.10, 1.0);
    if (ratio >= 0.75) return {base_swaps, 2.0f, 1.5f};
    const double inv_sqrt = std::clamp(std::sqrt(main_gbps / peer_gbps), 1.0, 2.0);
    const float min_use = 2.0f * (float) std::min(inv_sqrt, 1.5);
    const float min_margin = 1.5f * (float) inv_sqrt;
    const int scaled = std::clamp((int) std::llround((double) base_swaps * ratio), 4, base_swaps);
    const int bw_cap = blob_bytes > 0
        ? std::max(4, (int) ((peer_gbps * 1e9 * 0.010) / (double) blob_bytes))
        : scaled;
    const int max_swaps = (ratio < 0.5) ? std::min(scaled, bw_cap) : scaled;
    return {max_swaps, min_use, min_margin};
}

/// Critical-path-weighted economic value per byte (routing gain * exposure / blob_bytes).
inline double economic_swap_score(float gain, float layer_exposure, uint64_t blob_bytes) {
    const double exp_w = (double) std::clamp(layer_exposure, 0.5f, 1.5f);
    return (double) gain * exp_w / (double) std::max<uint64_t>(blob_bytes, 1ull);
}

/// Scan-resistant S3-FIFO policy (Small 10% FIFO filter + Main 90% second-chance queue + Ghost FIFO)
/// per size class for RAM<->SSD expert tiers. Zero eviction of busy items.
class S3FifoRamCache {
public:
    enum QueueTag : uint8_t { kOut = 0, kSmall = 1, kMain = 2, kGhost = 3 };

    void reset(size_t n_items, double small_ratio = 0.10) {
        n_items_ = n_items;
        small_ratio_ = std::clamp(small_ratio, 0.01, 0.50);
        tag_.assign(n_items_, kOut);
        freq_.assign(n_items_, 0);
        class_of_.assign(n_items_, 0);
        classes_.clear();
    }

    bool empty() const { return n_items_ == 0 || classes_.empty(); }

    size_t add_class(size_t capacity) {
        ClassQueues cq;
        cq.total_cap = capacity;
        if (capacity > 0) {
            cq.small_cap = std::clamp((size_t) std::llround((double) capacity * small_ratio_), (size_t) 1, capacity);
            cq.main_cap = capacity - cq.small_cap;
            cq.ghost_cap = std::max<size_t>(1, cq.main_cap > 0 ? cq.main_cap : capacity);
        }
        classes_.push_back(std::move(cq));
        return classes_.size() - 1;
    }

    void seed_resident(size_t item, size_t cls) {
        if (item >= n_items_ || cls >= classes_.size() || tag_[item] == kSmall || tag_[item] == kMain) return;
        ClassQueues& cq = classes_[cls];
        class_of_[item] = (uint16_t) cls;
        if (cq.main_q.size() < cq.main_cap) {
            freq_[item] = 1;
            tag_[item] = kMain;
            cq.main_q.push_back(item);
        } else {
            freq_[item] = 0;   // tail overflow into Small stays cold until accessed
            tag_[item] = kSmall;
            cq.small_q.push_back(item);
        }
    }

    void on_hit(size_t item) {
        if (item >= n_items_) return;
        const QueueTag t = tag_[item];
        if ((t == kSmall || t == kMain) && freq_[item] < 3) ++freq_[item];
    }

    bool in_ghost(size_t item) const {
        return item < n_items_ && tag_[item] == kGhost;
    }

    template <class IsBusyFn>
    int64_t pick_victim_and_admit(size_t cls, size_t in_item, IsBusyFn&& is_busy) {
        if (cls >= classes_.size() || in_item >= n_items_) return -1;
        if (tag_[in_item] == kSmall || tag_[in_item] == kMain) {
            on_hit(in_item);
            return -1;
        }
        ClassQueues& cq = classes_[cls];
        if (cq.total_cap == 0 || (cq.small_q.empty() && cq.main_q.empty())) return -1;

        const bool was_ghost = (tag_[in_item] == kGhost);
        if (was_ghost) erase_from_queue(cq.ghost_q, in_item);
        tag_[in_item] = kOut;

        int64_t victim = -1;
        auto evict_from_main = [&]() -> int64_t {
            if (cq.main_q.empty()) return -1;
            const size_t max_steps = cq.main_q.size() * 4 + 1;
            for (size_t step = 0; step < max_steps && !cq.main_q.empty(); ++step) {
                const size_t x = cq.main_q.front();
                cq.main_q.pop_front();
                if (x >= n_items_ || tag_[x] != kMain) continue;
                if (is_busy(x)) {
                    cq.main_q.push_back(x);
                    continue;
                }
                if (freq_[x] > 0) {
                    --freq_[x];
                    cq.main_q.push_back(x);
                    continue;
                }
                push_ghost(cq, x);
                return (int64_t) x;
            }
            return -1;
        };

        auto evict_from_small = [&](bool allow_promote) -> int64_t {
            const size_t max_steps = cq.small_q.size() + 1;
            for (size_t step = 0; step < max_steps && !cq.small_q.empty(); ++step) {
                const size_t x = cq.small_q.front();
                cq.small_q.pop_front();
                if (x >= n_items_ || tag_[x] != kSmall) continue;
                if (is_busy(x)) {
                    cq.small_q.push_back(x);
                    continue;
                }
                if (allow_promote && freq_[x] > 0 && cq.main_cap > 0) {
                    freq_[x] = 0;
                    tag_[x] = kMain;
                    cq.main_q.push_back(x);
                    if (cq.main_q.size() > cq.main_cap) {
                        const int64_t mv = evict_from_main();
                        if (mv >= 0) return mv;
                    }
                    continue;
                }
                push_ghost(cq, x);
                return (int64_t) x;
            }
            return -1;
        };

        if (!cq.small_q.empty() && (cq.small_q.size() >= cq.small_cap || cq.main_q.empty()))
            victim = evict_from_small(true);
        if (victim < 0) victim = evict_from_main();
        if (victim < 0 && !cq.small_q.empty()) victim = evict_from_small(false);

        if (victim < 0) {
            if (was_ghost) push_ghost(cq, in_item);
            return -1;
        }

        class_of_[in_item] = (uint16_t) cls;
        freq_[in_item] = 0;
        if ((was_ghost || cq.small_cap == 0) && cq.main_cap > 0) {
            tag_[in_item] = kMain;
            cq.main_q.push_back(in_item);
        } else {
            tag_[in_item] = kSmall;
            cq.small_q.push_back(in_item);
        }
        return victim;
    }

    /// Reverts a failed/skipped promotion so residency tags stay aligned with the backing RAM table.
    void rollback_admit(size_t cls, size_t in_item, size_t victim_item, bool was_ghost) {
        if (cls >= classes_.size()) return;
        ClassQueues& cq = classes_[cls];
        if (in_item < n_items_ && (tag_[in_item] == kSmall || tag_[in_item] == kMain)) {
            erase_from_queue(cq.small_q, in_item);
            erase_from_queue(cq.main_q, in_item);
            freq_[in_item] = 0;
            if (was_ghost) push_ghost(cq, in_item);
            else tag_[in_item] = kOut;
        }
        if (victim_item < n_items_ && tag_[victim_item] != kSmall && tag_[victim_item] != kMain) {
            if (tag_[victim_item] == kGhost) erase_from_queue(cq.ghost_q, victim_item);
            class_of_[victim_item] = (uint16_t) cls;
            freq_[victim_item] = 0;
            if (cq.main_q.size() < cq.main_cap) {
                tag_[victim_item] = kMain;
                cq.main_q.push_back(victim_item);
            } else {
                tag_[victim_item] = kSmall;
                cq.small_q.push_back(victim_item);
            }
        }
    }

private:
    struct ClassQueues {
        size_t total_cap = 0;
        size_t small_cap = 0;
        size_t main_cap = 0;
        size_t ghost_cap = 0;
        std::deque<size_t> small_q;
        std::deque<size_t> main_q;
        std::deque<size_t> ghost_q;
    };

    static void erase_from_queue(std::deque<size_t>& q, size_t val) {
        for (auto it = q.begin(); it != q.end(); ++it) {
            if (*it == val) {
                q.erase(it);
                return;
            }
        }
    }

    void push_ghost(ClassQueues& cq, size_t item) {
        tag_[item] = kGhost;
        freq_[item] = 0;
        cq.ghost_q.push_back(item);
        while (cq.ghost_q.size() > cq.ghost_cap) {
            const size_t old = cq.ghost_q.front();
            cq.ghost_q.pop_front();
            if (old < n_items_ && tag_[old] == kGhost) tag_[old] = kOut;
        }
    }

    size_t n_items_ = 0;
    double small_ratio_ = 0.10;
    std::vector<QueueTag> tag_;
    std::vector<uint8_t> freq_;
    std::vector<uint16_t> class_of_;
    std::vector<ClassQueues> classes_;
};

}  // namespace basalt::core::policy
