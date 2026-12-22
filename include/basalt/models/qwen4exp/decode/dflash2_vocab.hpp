// include/basalt/models/qwen4exp/decode/dflash2_vocab.hpp - the DFlash 2 head's draft vocabulary (host only): which rows
// the head scores, the pack's list as bind accepts it, and the context rows a conversation adds to it.
#pragma once

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// What the drafter's head scores: every row, the 2-bit screen of every row, or the draft vocabulary's rows by id.
enum class Dflash2Head { Whole, Screen, Listed };

// Only count rejections of tested proposals. After three early rejections,
// spend at most four rounds on short blocks before trying full length again.
struct DraftSpan {
    int early = 0, short_left = 0;
    void observe(int offered, int accepted) {
        if (accepted >= 3) { early = short_left = 0; return; }
        if (offered <= accepted || short_left) return;
        early = accepted < 2 ? early + 1 : 0;
        if (early == 3) { short_left = 4; early = 0; }
    }
    int next(int maximum) {
        if (!short_left) return maximum;
        --short_left;
        return std::min(maximum, 3);
    }
};

// A single causal block, measured from submission through the target's keep decision.
// Every verified width contributes its measured cost and prefix survival. The graph
// cache holds at most a full and a short block; the target may verify any prefix.
struct DraftEconomy {
    double one_ms = 0, round_ms = 0, kept = 0;
    int samples = 0, poor = 0, pause = 0, backoff = 4;
    int narrow = 0, probe_after = 0;
    bool shortened = false;
    void observe(int width, int committed, double ms, bool neural) {
        if (!(ms > 0) || committed < 1 || committed > width) return;
        if (!neural) {
            if (width == 1) one_ms = one_ms ? .75 * one_ms + .25 * ms : ms;
            return;
        }
        const double alpha = samples ? .25 : 1;
        kept += alpha * (committed - kept);
        round_ms += alpha * (ms - round_ms);
        samples = std::min(samples + 1, 32);
        // Если verifier систематически берёт лишь начало блока, не строим
        // его хвост. После четырёх коротких попыток снова измеряем полный граф.
        if (width <= 3) {
            if (++narrow >= 4 && !shortened && !probe_after) {
                narrow = 0;
                probe_after = 4;
            }
        } else narrow = 0;
        if (committed >= 4) { poor = 0; shortened = false; backoff = 4; probe_after = 0; return; }
        if (samples < 4 || one_ms <= 0) return;
        if (round_ms > 1.08 * one_ms * kept) {
            if (++poor >= 3) {
                if (shortened) { pause = backoff; backoff = std::min(32, backoff * 2); }
                shortened = true;
                poor = 0;
            }
        } else if (round_ms < .92 * one_ms * kept) {
            poor = 0;
            if (committed == width && width >= 3) { shortened = false; backoff = 4; }
        }
    }
    int next(int maximum) {
        if (pause > 0) { --pause; return 0; }
        if (shortened) return std::min(maximum, 3);
        if (probe_after > 0) {
            --probe_after;
            if (!probe_after) narrow = 0;
            return std::min(maximum, 3);
        }
        return maximum;
    }
};

/// A present but malformed list must be refused by bind, not silently replaced
/// by a screen that was not in the memory plan.
inline Dflash2Head dflash2_head_mode(uint64_t list_bytes, bool q80, bool rows, bool screen) {
    if (!q80) return Dflash2Head::Whole;
    if (list_bytes > 0 && rows) return Dflash2Head::Listed;
    return screen ? Dflash2Head::Screen : Dflash2Head::Whole;
}

/// A list can have a second tier. The strictly ascending base ends at the first descent.
inline int64_t dflash2_list_base(const int32_t* ids, int64_t n, int64_t n_vocab, int top_k, std::string& why) {
    if (n < 1 || n > n_vocab) { why = "holds no ids or more ids than the vocabulary"; return 0; }
    int64_t n_base = n;
    for (int64_t i = 1; i < n; ++i)
        if (ids[i] <= ids[i - 1]) {
            if (ids[i] == ids[i - 1]) { why = "repeats a token id"; return 0; }
            n_base = i;
            break;
        }
    if (ids[0] < 0 || ids[n_base - 1] >= n_vocab) { why = "holds a token id outside the vocabulary"; return 0; }
    if (n_base < top_k) { why = "lists fewer tokens than the head's candidates"; return 0; }
    return n_base;
}

inline bool dflash2_read_list(const FileRange& r, int64_t n_vocab, int top_k, std::vector<int32_t>& base, std::string& err) {
    const uint64_t bytes = r.size();
    if (bytes == 0 || bytes % 4 != 0 || bytes / 4 > (uint64_t) n_vocab) {
        err = "dflash2: the draft vocabulary is not 1 .. n_vocab int32 token ids";
        return false;
    }
    std::vector<int32_t> ids((size_t) (bytes / 4));
    if (!read_range_at(r, 0, ids.data(), bytes, err)) return false;
    std::string why;
    const int64_t n_base = dflash2_list_base(ids.data(), (int64_t) ids.size(), n_vocab, top_k, why);
    if (n_base == 0) { err = "dflash2: the draft vocabulary " + why; return false; }
    ids.resize((size_t) n_base);
    base = std::move(ids);
    return true;
}

/// The context rows after the listed ones: tokens the list lacks that the conversations used, the oldest replaced
/// first.  The ring is the host's; `stage` copies its rows into a staging buffer the device copies from, and the
/// staging is not rewritten until `released`, so a prompt noted while a copy is pending cannot change what it reads.
/// Not locked: the caller serializes.
class Dflash2CtxRows {
public:
    static constexpr int64_t kRows = 1024;
    static constexpr int64_t kPromptRows = 768;   ///< the most a prompt takes

    struct Upload {
        int64_t first[2] = {0, 0}, n[2] = {0, 0};
        int spans = 0;
        int64_t upto = 0;
    };

    void reset(int64_t n_vocab, const int32_t* base, int64_t n_base) {
        scored_.assign((size_t) n_vocab, 0);
        for (int64_t i = 0; i < n_base; ++i) scored_[(size_t) base[i]] = 1;
        ring_.assign((size_t) kRows, -1);
        at_ = sent_ = 0;
        busy_ = false;
    }
    void note(int32_t t) {
        if (t < 0 || (size_t) t >= scored_.size() || scored_[(size_t) t] != 0) return;
        int32_t& slot = ring_[(size_t) (at_ % kRows)];
        if (slot >= 0) scored_[(size_t) slot] = 0;
        slot = t;
        scored_[(size_t) t] = 2;
        ++at_;
    }

    /// A prompt: its latest kPromptRows tokens the rows lack at entry (marked 3 while counted), noted in prompt order.
    void note_prompt(const int32_t* ids, int64_t n) {
        const int64_t nv = (int64_t) scored_.size();
        int64_t from = 0, distinct = 0;
        for (int64_t i = n - 1; i >= 0; --i) {
            const int32_t t = ids[i];
            if (t < 0 || t >= nv || scored_[(size_t) t] != 0) continue;
            if (distinct == kPromptRows) { from = i + 1; break; }
            scored_[(size_t) t] = 3;
            ++distinct;
        }
        for (int64_t i = from; i < n; ++i) {
            const int32_t t = ids[i];
            if (t < 0 || t >= nv || scored_[(size_t) t] != 3) continue;
            scored_[(size_t) t] = 0;
            note(t);
        }
    }

    /// A slot switch overwrites the entire device ring, including unused rows.
    Upload stage(int32_t* stage, bool refresh = false) {
        Upload u;
        const int64_t n = refresh ? kRows : std::min(at_ - sent_, kRows);
        if (busy_ || n == 0) return u;
        const int64_t first = refresh ? 0 : (at_ - n) % kRows, n1 = std::min(n, kRows - first);
        u.first[0] = first;
        u.n[0] = n1;
        u.spans = 1;
        if (n > n1) {
            u.n[1] = n - n1;
            u.spans = 2;
        }
        for (int k = 0; k < u.spans; ++k)
            std::copy(ring_.begin() + u.first[k], ring_.begin() + u.first[k] + u.n[k], stage + u.first[k]);
        u.upto = at_;
        busy_ = true;
        return u;
    }
    void sent(const Upload& u) { sent_ = std::max(sent_, u.upto); }
    void released() { busy_ = false; }
    bool busy() const { return busy_; }
    int32_t row(int64_t i) const { return ring_[(size_t) i]; }
    int scored(int32_t t) const { return scored_[(size_t) t]; }
    int64_t noted() const { return at_; }
private:
    std::vector<uint8_t> scored_;   ///< token id -> 0, 1, 2 (3 only inside note_prompt)
    std::vector<int32_t> ring_;
    int64_t at_ = 0, sent_ = 0;
    bool busy_ = false;
};

}  // namespace basalt::core
