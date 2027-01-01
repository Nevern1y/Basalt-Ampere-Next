// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

template <class At>
uint64_t trigram(const At& at, size_t end) {
    const uint64_t a = (uint32_t) at(end - 2), b = (uint32_t) at(end - 1), c = (uint32_t) at(end);
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
}

template <class At>
uint64_t long_key(const At& at, size_t end) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < SuffixDrafter::LONG_ORDER; ++i) h = mix(h ^ (uint32_t) at(end - i)) + (uint64_t) i;
    return h | 1ull;
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    size_t cap = std::min(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    hist_.clear();
    for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};   // only what was filled
    dirty_.clear();
    used_[0] = used_[1] = 0;
    last_match_ = 0;
    feedback_ = {};
    next_feedback_ = 0;
    ++generation_;
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {   // in the order they were filled, so each key probes as it did
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_slot(d & kLongBit ? long_ : table_, s.key) = s;
    }
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    last_match_ = 0;
    const size_t h = hist_.size();
    if (h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0)) {
        if (n > h) append(tokens + h, n - h);
        return;
    }
    reset();
    if (n > 0) append(tokens, n);
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    return trigram([&](size_t i) { return hist_[i]; }, end);
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    return long_key([&](size_t i) { return hist_[i]; }, end);
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            s.key = key;
            dirty_.push_back((uint32_t) i | (&table == &long_ ? kLongBit : 0u));
            ++used_[&table == &long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();   // up to max_cap_, the load factor stays <= 0.5
        push(find_slot(table_, key_at(end)), end);
        if (end >= (size_t) LONG_ORDER - 1) push(find_slot(long_, long_key_at(end)), end);
    }
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (s == nullptr) return;
    for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
    s->pos[0] = (uint32_t) end;
    if (s->n < WAYS) ++s->n;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    return search(nullptr, 0, max_k, out, &last_match_, nullptr);
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    return search(extra, extra_n, max_k, out, match_out, nullptr);
}

SuffixDrafter::Evidence SuffixDrafter::evidence_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, Tail tail) const {
    Evidence e;
    e.count = search(extra, extra_n, max_k, out, &e.match, &e, tail);
    return e;
}

int SuffixDrafter::search(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out, Evidence* e, Tail tail) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    const uint64_t tri_key = trigram(at, cur);
    const uint64_t lkey = tot >= LONG_ORDER ? long_key(at, cur) : 0;
    const Slot* slots[2] = {lkey ? find_slot_ro(long_, lkey) : nullptr, find_slot_ro(table_, tri_key)};
    // A long-key hit is also in the trigram table. Count each occurrence once. For evidence,
    // retain only the newest WAYS matches of the winning order, including speculative appends.
    size_t ends[WAYS];
    int best_len = 0, sources = 0;
    const auto consider = [&](size_t p) {
        if (p >= cur || (tail == Tail::Branch && p + 1 >= base_n)) return;
        int len = 0;
        while (len < max_match_ && (size_t) len <= p && at(p - len) == at(cur - len)) ++len;
        if (len < min_match_ || len < best_len) return;
        if (len > best_len) {
            best_len = len;
            sources = 0;
        }
        if (sources && (!e || sources == WAYS || std::find(ends, ends + sources, p) != ends + sources)) return;
        ends[sources++] = p;
    };
    int room[2] = {WAYS, WAYS};
    if (tail != Tail::Branch && extra_n) {
        // The new suffix itself occupies the newest slot but cannot propose. Earlier virtual
        // positions displace one occurrence per matching key, even when their match is shorter.
        --room[1];
        if (lkey) --room[0];
        for (size_t q = cur; q > base_n && q >= 3 && (room[0] || room[1]); --q) {
            if (trigram(at, q - 1) != tri_key) continue;
            const bool longer = room[0] && q >= LONG_ORDER && long_key(at, q - 1) == lkey;
            if (room[1] || longer) consider(q - 1);
            if (longer) --room[0];
            if (room[1]) --room[1];
        }
    }
    for (int key = 0; key < 2; ++key) {
        const Slot* s = slots[key];
        if (!s) continue;
        for (int w = 0; w < std::min(room[key], (int) s->n); ++w) consider(s->pos[w]);
    }
    if (!sources) return 0;
    if (match_out) *match_out = best_len;
    const size_t last = tail == Tail::Branch ? base_n - 1 : cur;
    const auto available = [&](size_t p) { return (int) std::min((size_t) max_k, last - p); };
    size_t best = ends[0];
    const size_t period = cur - best;
    // The longest match of a periodic tail can be only one token behind the
    // anchor. Reuse its observed period, never read beyond the accepted suffix.
    const bool repeat = tail == Tail::Consensus && sources == 1 && period <= (size_t) best_len / 2;
    if (repeat) {
        max_k = std::min(max_k, best_len);
        e->sources = e->support = 1;
        e->agree = max_k;
    } else if (tail == Tail::Consensus && sources > 1) {
        // Vote only among witnesses of the entire winning prefix. A token-by-token
        // plurality across branches can invent a continuation nobody ever wrote.
        int live = sources, depth = 0, unanimous = 0;
        while (depth < max_k) {
            int32_t candidate = 0;
            int balance = 0;
            for (int j = 0; j < live; ++j) {
                if (available(ends[j]) <= depth) continue;
                const auto id = at(ends[j] + depth + 1);
                if (!balance) candidate = id;
                balance += id == candidate ? 1 : -1;
            }
            int votes = 0;
            for (int j = 0; j < live; ++j)
                if (available(ends[j]) > depth && at(ends[j] + depth + 1) == candidate) ends[votes++] = ends[j];
            if (votes <= sources / 2) break;
            if (!depth) e->support = votes;
            best = ends[0];   // freshest witness, without treating both indexes as votes
            live = votes;
            ++depth;
            if (live == sources) unanimous = depth;
        }
        if (!depth) return 0;
        max_k = depth;
        e->sources = sources;
        e->agree = unanimous;
    } else if (e) {
        // A single recent outlier cannot beat a corroborated continuation. With equal support
        // prefer the longer observable prefix, then freshness (newest occurrence visited first).
        e->sources = sources;
        for (int i = 0; i < sources; ++i) {
            int votes = 0;
            for (int j = 0; j < sources; ++j) votes += at(ends[i] + 1) == at(ends[j] + 1);
            if (votes > e->support || (votes == e->support && available(ends[i]) > available(best))) {
                best = ends[i];
                e->support = votes;
            }
        }
        e->agree = available(best);
        for (int i = 0; i < sources; ++i) {
            const int n = std::min(e->agree, available(ends[i]));
            for (int j = 1; j <= n; ++j) {
                if (at(best + j) == at(ends[i] + j)) continue;
                e->agree = j - 1;
                break;
            }
        }
    }
    if (e) {
        e->distance = cur - best;
        e->first = at(best + 1);
        if (repeat && max_k > 1 && period == 1) e->second = e->first;
        else if (available(best) > 1) e->second = at(best + 2);
        e->indexed = best < base_n ? (int) std::min((size_t) max_k, base_n - best - 1) : 0;
        e->key = mix((best_len >= LONG_ORDER ? lkey : tri_key) ^ mix((uint32_t) at(best + 1))) | 1ull;
        e->generation = generation_;
        for (const Feedback& f : feedback_) {
            if (f.key != e->key) continue;
            e->accepted = f.accepted;
            e->rejected = f.rejected;
            e->cooled = tot < f.until;
            break;
        }
    }
    const int count = available(best);
    for (int j = 0; j < count; ++j) out[j] = at(best + 1 + j);
    if (!repeat) return count;
    for (int j = count; j < max_k; ++j) out[j] = out[j - count];
    return max_k;
}

void SuffixDrafter::observe(const Evidence& e, int offered, int accepted, bool terminal) {
    if (terminal || e.generation != generation_ || offered <= 0 || offered > e.count || accepted < 0 || accepted > offered) return;
    auto f = std::find_if(feedback_.begin(), feedback_.end(), [&](const Feedback& x) { return x.key == e.key; });
    if (f == feedback_.end()) {
        f = feedback_.begin() + (next_feedback_++ % WAYS);
        *f = Feedback{e.key};
    }
    f->accepted += accepted;
    if (accepted < offered) {
        ++f->rejected;  // a rejected prefix did not test the remaining edges
        f->until = hist_.size() + e.match + offered;
    } else {
        f->until = 0;
    }
}

}  // namespace basalt::spec
