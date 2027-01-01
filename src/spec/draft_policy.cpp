// src/spec/draft_policy.cpp - see include/basalt/spec/draft_policy.hpp.
#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only below the smallest measured size or
// while a single size is measured (two measured sizes give the cost of a row; measured round times replace both).
// `kShape` sits on the CPU-spilled MoE curve; `kResidentRow` is the flatter Tensor Core slope when all weights stay on card.
constexpr double kShape[] = {0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
                             3.95, 4.3, 4.65, 5.0, 5.35, 5.7, 6.05, 6.4};
constexpr double kResidentRow = 0.14;
// A round's cost is scale x base(size): the scale follows every round fast (the context grows, the tiers move, a
// request's first windows run cold), each size's base follows its own rounds slowly, so the costs of sizes not taken
// lately move with the ones taken
constexpr double kScaleAlpha = 0.2;
constexpr double kCostAlpha = 0.1;    // EMA weight of a size's new base
// A size's first rounds start from the base the other sizes imply, worth this many rounds: one cold round (a
// request's first windows run with the tiers still settling) cannot rule a size out
constexpr double kBasePrior = 3.0;
// Rounds after which a size's base is from another time (a cold start's, a past fixture's): the sizes measured since
// stand in for it until it is measured again, so a size measured dear once is not ruled out for good
constexpr long kStale = 64;
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it
// Stated chances: the bins' upper edges. A confidence head is best near 1, where long windows are decided, so the bins
// are finest there. Each bin starts from the stated chance, worth kChancePriorN tested drafts.
constexpr float kChanceEdge[] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
constexpr double kChanceDecay = 0.98;
constexpr double kChancePriorN = 10.0;
constexpr double kProbeChance = 0.85;   // the joint chance at which a drafter window one row past the best is probed

double copy_tokens(double q, int count) {
    double e = 1.0, p = 1.0;
    for (int i = 0; i < count; ++i) e += p *= q;
    return e;
}

// Discount the long key that found the source. A lone hit needs at least as much independent
// context as the prediction positions it displaces; alternatives at the same depth do not count.
bool corroborated(const SuffixDrafter::Evidence& e, int path) {
    return (e.sources > 1 && e.agree == e.count) || (e.accepted >= e.count && !e.rejected) ||
           e.match - SuffixDrafter::LONG_ORDER >= std::min(e.count, path - 1);
}

}  // namespace

DraftPolicy::DraftPolicy(int max_t, double margin, bool timed, double off_card_share, Cost cost)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin), timed_(timed), cost_(cost) {
    if (cost_ == Cost::Streamed) {
        shape_.fill(1.0);
        shape_[0] = 0.0;
        return;
    }
    const double w = std::clamp(off_card_share * 2.5, 0.0, 1.0);
    shape_[0] = 0.0;
    shape_[1] = 1.0;
    for (int t = 2; t <= kMaxT; ++t) {
        const double res = 1.0 + kResidentRow * (double) (t - 1);
        // The original profile ends at 16. Extend its last slope, not zero-filled array entries
        // (the first 17..32 row measurement would otherwise divide by zero).
        constexpr int last = (int) std::size(kShape) - 1;
        const double spilled = t <= last ? kShape[t] : kShape[last] + (t - last) * (kShape[last] - kShape[last - 1]);
        shape_[t] = (1.0 - w) * res + w * spilled;
    }
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

// measured fewer than kProbes times since it was new, or not for a long while
bool DraftPolicy::unmeasured(int t) const { return base_n_[t] < kBasePrior + kProbes || !recent(t); }

int DraftPolicy::chance_bin(float chance) {
    int b = 0;
    while (b < kChanceBins - 1 && chance >= kChanceEdge[b]) ++b;
    return b;
}

double DraftPolicy::chance_rate(float chance) const {
    if (!(chance >= 0 && chance <= 1)) return 0;  // a topology marker has no linear survival probability
    const int b = chance_bin(chance);
    return (c_ok_[b] + kChancePriorN * chance) / (c_n_[b] + kChancePriorN);
}

// each bin's rate at its top edge (a chance of 1 in the last bin): no stated chance gets more
double DraftPolicy::best_rate() const {
    double hi = 0.0;
    for (int b = 0; b < kChanceBins; ++b) {
        const double top = b < kChanceBins - 1 ? (double) kChanceEdge[b] : 1.0;
        hi = std::max(hi, (c_ok_[b] + kChancePriorN * top) / (c_n_[b] + kChancePriorN));
    }
    return hi;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

double DraftPolicy::calibrated(float probability, const Calibration& bins) const {
    const int b = chance_bin(probability);
    return (bins.ok[b] + kChancePriorN * probability) / (bins.tested[b] + kChancePriorN);
}

// `mass[i]` is the probability of reaching node i, not the product of everything stored before it.
// Preserve missing mass (the sampler can leave the tree). Independent bin calibration may put
// more than unit mass on a sibling set; in that case share the parent's mass proportionally.
double DraftPolicy::reach(const DraftProposal& p, int rows, int64_t max_new, double* mass) const {
    if (p.kind == DraftProposal::Kind::None || max_new < 1 || rows < 1 || rows > p.n_nodes || rows > max_t_) return 0;
    double siblings[kMaxT]{};
    for (int i = 1; i < rows; ++i) {
        const float edge = p.edge_p[i];
        if (p.depth[i] >= max_new) mass[i] = 0;
        else if (p.kind == DraftProposal::Kind::Linear) mass[i] = chance_rate(edge);
        else if (p.kind == DraftProposal::Kind::Lookup) mass[i] = edge;
        else mass[i] = calibrated(edge, i < p.neural_nodes ? tree_edges_ : history_edges_);
        siblings[p.parent[i]] += mass[i];
    }
    double e = mass[0] = 1;
    for (int i = 1; i < rows; ++i) {
        const int parent = p.parent[i];
        mass[i] *= mass[parent] / std::max(1.0, siblings[parent]);
        e += mass[i];
    }
    return e;
}

double DraftPolicy::expected(const DraftProposal& proposal, int rows, int64_t max_new) const {
    double mass[kMaxT];
    return reach(proposal, rows, max_new, mass);
}

void DraftPolicy::observe_tree(const DraftProposal& tree, int t, const int32_t* picks, int accepted, bool terminal) {
    if (terminal || !tree.tree() || t < 2 || t > tree.n_nodes || t > max_t_ || accepted < 0 || accepted >= t) return;
    // Validate the entire walk before training. In particular, a truncated walk whose bonus still
    // matches a child is not a rejection. Token IDs alone do not identify a branch.
    int path[kMaxT] = {};
    for (int i = 0; i < accepted; ++i) {
        path[i + 1] = tree.child(path[i], picks[i], t);
        if (path[i + 1] < 0) return;
    }
    if (tree.child(path[accepted], picks[accepted], t) >= 0) return;
    for (int i = 1; i < t; ++i) {
        const int depth = tree.depth[i] - 1;
        if (depth > accepted || tree.parent[i] != path[depth]) continue;
        auto& bins = i < tree.neural_nodes ? tree_edges_ : history_edges_;
        const int b = chance_bin(tree.edge_p[i]);
        bins.ok[b] = kChanceDecay * bins.ok[b] + (tree.tokens[i] == picks[depth]);
        bins.tested[b] = kChanceDecay * bins.tested[b] + 1;
    }
    if (tree.kind == DraftProposal::Kind::Tree) {
        double& mean = tree_tokens_[t];
        mean += (mean > 0 ? kTokAlpha : 1.0) * (accepted + 1 - mean);
    }
}

double DraftPolicy::copy_rate(const SuffixDrafter::Evidence& e) const {
    return (e.accepted + kPriorN * kPriorQ[bucket(e.match)]) / (e.accepted + e.rejected + kPriorN);
}

void DraftPolicy::Pace::observe(Arm arm, int emitted, double wall_ms, double target_ms, uint64_t h2d, uint64_t prefix_bytes) {
    if (emitted < 1 || !(target_ms > 0 && target_ms <= wall_ms) || !std::isfinite(wall_ms)) return;
    if (arm == Arm::Neural) verify_ms_ += target_ms;
    auto& sum = arm == Arm::Neural ? block_ : arm == Arm::Lookup ? history_ : plain_;
    // Short blocks for neural trials, slowly refresh the alternatives as the context grows.
    if (arm != Arm::Neural && sum.rounds >= kProbes) {
        constexpr double retain = 1.0 - 1.0 / kProbes;
        sum.ms *= retain;
        sum.bytes *= retain;
        sum.ids *= retain;
        --sum.rounds;
    }
    sum.ms += wall_ms;
    sum.bytes += (double) h2d;
    sum.ids += emitted;
    ++sum.rounds;
    if (pause_) pause_ = std::max(0, pause_ - emitted);
    if (arm == Arm::Plain) plain_age_ = 0;
    else if (plain_.rounds && ++plain_age_ >= kStale) plain_ = {};
    if (block_.rounds < kProbes) return;
    const double price = block_.ms / block_.ids;
    // A streamed verify already paid for one pass. Use its measured duration only
    // to decide whether a plain trial is warranted. Never pause on an estimate.
    constexpr double noise = 0.03;
    if (!plain_.rounds) {
        // Once the KV working set rivals the remaining transfers, a multi-row
        // verify is no proxy for one plain row. Measure that row on this placement.
        // Never convert bytes to milliseconds or add overlapped DMA to wall time.
        if (h2d <= prefix_bytes || price >= (1 - noise) * verify_ms_ / block_.rounds) return;
        // A profitable group needs no plain trial. Retire it even if a copy
        // split the group; its gains must not mask a later rejection streak.
        block_ = {};
        verify_ms_ = 0;
        losses_ = 0;
        return;
    }
    const double relative = price / (plain_.ms / plain_.ids);
    // A failed trial itself counts as a plain step. Long pauses need repeated
    // losses: a transient rejection run often ends with a very predictable span.
    if (relative > 1 + noise || (relative >= 1 - noise && block_.bytes / block_.ids >= plain_.bytes / plain_.ids)) {
        losses_ = std::min(losses_ + 1, 4);
        const int delay = (int) std::ceil(std::min(2.0, relative) * (1 << (losses_ - 1)));
        pause_ = std::max(1, delay - (arm == Arm::Plain));
    } else losses_ = 0;
    block_ = {};
    verify_ms_ = 0;
}

DraftPolicy::Pace::Arm DraftPolicy::Pace::choose(const DraftPolicy& policy, const SuffixDrafter::Evidence& e,
                                               bool neural, int width) const {
    if (width < 2) return Arm::Plain;
    const bool trial = block_.rounds >= kProbes && !plain_.rounds;
    const bool run = neural && !pause_ && !trial;
    if (!e.cooled && e.count > 0) {
        // Compare an actual, bounded copy against the normal block, not the number of
        // rows in its buffer. Never buy a neural launch just to override it with a copy.
        if (!neural) return Arm::Lookup;
        const bool strong = e.match >= SuffixDrafter::LONG_ORDER || e.accepted > e.rejected;
        if (strong) {
            if (!run) return Arm::Lookup;
            const double ids = copy_tokens(policy.copy_rate(e), std::min(e.count, width - 1));
            const auto& alt = history_.rounds ? history_ : plain_;
            double expected = block_.rounds ? block_.ids / block_.rounds : 1.0 + 0.7 * (width - 1);
            if (alt.rounds && block_.rounds) expected *= (alt.ms / alt.rounds) / (block_.ms / block_.rounds);
            if (ids > expected * (1.0 + policy.margin_)) return Arm::Lookup;
        }
    }
    return run ? Arm::Neural : Arm::Plain;
}

bool DraftPolicy::skip_lookup(const SuffixDrafter::Evidence& e, int window, int path, bool grammar) const {
    const int t = std::clamp(window, 1, max_t_);
    path = std::clamp(path, 1, t);
    const double q = copy_rate(e);
    if (e.cooled || e.agree < e.count || !corroborated(e, path) ||
        !SuffixDrafter::replaces_launch(e.match, e.count, t, q, grammar)) return false;
    // Both choices pay for a full streamed pass. Do not assume the unlaunched proposal's time
    // would all have been exposed, or charge a fraction of the DMA for a shorter verification.
    const double neural = tree_tokens_[t] > 0 ? tree_tokens_[t] : 1 + 0.7 * (path - 1);
    return copy_tokens(q, std::min(e.count, t - 1)) > neural * (1 + margin_);
}

DraftPolicy::Pick DraftPolicy::choose_tree(const DraftProposal& tree, int t, const SuffixDrafter::Evidence& e,
                                          int64_t max_new) const {
    const Pick keep{false, t};
    if (!tree.tree() || t < 2 || t > tree.n_nodes || e.cooled || e.match < SuffixDrafter::LONG_ORDER || max_new < 2) return keep;
    const int k = (int) std::min<int64_t>({e.count, e.agree, max_t_ - 1, max_new - 1});
    if (k <= 0) return keep;
    if (!corroborated(e, tree.trained_path)) {
        const int first = tree.child(0, e.first, t);
        if (first < 0 || k < 2 || tree.child(first, e.second, t) < 0) return keep;
    }
    if (copy_tokens(copy_rate(e), k) > expected(tree, t, max_new) * (1 + margin_)) return {true, k + 1};
    return keep;
}

bool DraftPolicy::graft(DraftProposal& tree, const SuffixDrafter& history, int32_t* drafts, float* conf,
                        int& n_draft, int most, int64_t max_new) const {
    using Kind = DraftProposal::Kind;
    const int width = std::min(most, max_t_);
    if (tree.kind != Kind::Tree || n_draft + 1 != tree.n_nodes || tree.n_nodes < 2 || width <= tree.trained_path ||
        max_new < 3 || !history.ends_with(tree.tokens[0]) || tree.pos != (int64_t) history.size() - 1 ||
        !std::equal(tree.tokens + 1, tree.tokens + tree.n_nodes, drafts)) return false;
    const int rows = std::min(tree.n_nodes, width);
    double mass[kMaxT], removed[kMaxT + 1]{};
    const double baseline = reach(tree, rows, max_new, mass);
    bool parent[kMaxT]{};
    for (int i = rows - 1; i > 0; --i) {
        parent[tree.parent[i]] = true;
        removed[i] = removed[i + 1] + mass[i];
    }
    // Keep the trained block's worth of best-first nodes and every ancestor of the chosen leaf.
    // Compare the expected value of each indexed extension to exactly the tail it would evict.
    double best_gain = margin_ * baseline;
    int leaf = 0, keep = 0, count = 0;
    float chance = 0;
    int32_t best[kMaxT];
    for (int i = 1; i < rows; ++i) {
        const int depth = tree.depth[i];
        const int room = (int) std::min<int64_t>(width - std::max(tree.trained_path, i + 1), max_new - depth - 1);
        if (parent[i] || room < 1 || mass[i] * room <= best_gain) continue;
        int32_t extra[kMaxT], tail[kMaxT];
        for (int j = i; j; j = tree.parent[j]) extra[tree.depth[j] - 1] = tree.tokens[j];
        const auto e = history.evidence_after(extra, depth, room, tail, SuffixDrafter::Tail::Branch);
        if (e.cooled || e.match < SuffixDrafter::LONG_ORDER || e.match <= depth) continue;
        const float q = (float) copy_rate(e);
        const double edge = calibrated(q, history_edges_);
        double joint = mass[i], gain = 0;
        int winning = 0;
        for (int k = 1; k <= std::min(e.indexed, e.agree) && tail[k - 1] >= 0; ++k) {
            joint *= edge;
            gain += joint;
            const int prefix = std::min(rows, width - k);
            const double net = gain - removed[prefix];
            if (net > best_gain) {
                best_gain = net;
                leaf = i;
                keep = prefix;
                count = k;
                chance = q;
                winning = k;
            }
        }
        if (winning) std::copy_n(tail, winning, best);
    }
    if (!count) return false;
    tree.kind = Kind::Hybrid;
    tree.n_nodes = tree.neural_nodes = keep;
    tree.max_path = 1 + *std::max_element(tree.depth, tree.depth + keep);
    for (int j = 0; j < count; ++j) {
        // A leaf has no child, and every following parent is new. Only this real chain is added.
        tree.append(leaf, best[j], chance);
        leaf = tree.n_nodes - 1;
        drafts[leaf - 1] = best[j];
        conf[leaf - 1] = 2.0f;
    }
    n_draft = tree.n_nodes - 1;
    return true;
}

void DraftPolicy::record(const Context& c, DraftProposal::Kind kind, int width, const Timing& timing) {
    const auto w = std::find(widths.begin(), widths.end(), width);
    if (!timed_ || w == widths.end() || width > max_t_ || kind == DraftProposal::Kind::None || c.placement == UINT64_MAX ||
        c.dma_bytes == UINT64_MAX || c.kv < 0 || c.slots < 1) return;
    double ms = timing.wall_ms;
    if (ms < 0) {
        if (timing.proposal_ms < 0 || timing.verify_ms <= 0 || timing.sampling_ms < 0 || timing.commit_ms < 0 ||
            timing.transition_ms < 0) return;
        ms = timing.proposal_ms + timing.verify_ms + timing.sampling_ms + timing.commit_ms + timing.transition_ms;
    }
    if (!(ms > 0) || !std::isfinite(ms)) return;
    Price& price = prices_[(int) kind][c.cold][w - widths.begin()];
    if (price.context == c) price.ms += kCostAlpha * (ms - price.ms);
    else price = {c, ms};
}

DraftPolicy::Shadow DraftPolicy::shadow(const DraftProposal& p, int64_t max_new, int64_t ctx_left, const Context& c) const {
    Shadow result;
    double best = 0;
    int measured = 0;
    for (size_t i = 0; i < widths.size(); ++i) {
        const int t = widths[i];
        if (t > p.n_nodes || t > max_t_ || t > ctx_left || max_new < 1 || p.kind == DraftProposal::Kind::None) break;
        result.useful[i] = expected(p, t, max_new);
        const auto kind = p.kind == DraftProposal::Kind::Hybrid && t <= p.neural_nodes ? DraftProposal::Kind::Tree : p.kind;
        const Price& price = prices_[(int) kind][c.cold][i];
        if (price.context != c || price.ms <= 0) continue;
        ++measured;
        result.ms[i] = price.ms;
        if (i && result.ms[i - 1] > 0) result.marginal_ms[i] = price.ms - result.ms[i - 1];
        const double rate = result.useful[i] / price.ms;
        if (rate > best) {
            best = rate;
            result.width = t;
        }
    }
    if (measured < 2) result.width = 0;
    return result;
}

bool DraftPolicy::recent(int t) const { return base_n_[t] > 0 && round_ - seen_[t] <= kStale; }

double DraftPolicy::base(int t) const {
    if (recent(t)) return base_[t];
    // sizes measured lately (else any measured) stand in for t: interpolated, extrapolated by the cost of a row, or
    // scaled by the prior shape
    for (const bool lately : {true, false}) {
        const double b = base_from(t, lately);
        if (b > 0) return b;
    }
    return shape_[t];
}

double DraftPolicy::base_from(int t, bool lately) const {
    // the measured sizes next to t: between two, the line through them; above the largest, its line on from the two
    // largest (the cost of a row on this machine); below the smallest, or with one, the prior shape scales it
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= kMaxT; ++u) {
        if (u == t || base_n_[u] <= 0 || (lately && !recent(u))) continue;
        if (u < t) { below = lo; lo = u; }
        else if (hi == 0) hi = u;
    }
    if (lo > 0 && hi > 0) return base_[lo] + (base_[hi] - base_[lo]) * (double) (t - lo) / (double) (hi - lo);
    if (lo > 0 && below > 0)
        return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / (double) (lo - below)) * (double) (t - lo);
    if (lo > 0) return base_[lo] * shape_[t] / shape_[lo];
    if (hi > 0) return base_[hi] * shape_[t] / shape_[hi];
    return -1.0;
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    return (scale_ > 0 ? scale_ : 1.0) * base(t);       // before any round: the prior shape
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match, int path) const {
    const int t = std::clamp(t_mtp, 1, max_t_);
    // A short repeat (for example a shared equation prefix) gives no evidence for the
    // rest of an already drafted block. Never give up a full DMA pass for a trigram alone.
    if (lookup_k <= 0 || (cost_ == Cost::Streamed && t > 1 && match < SuffixDrafter::LONG_ORDER))
        return {false, t};
    // A wider tree adds alternatives, not more prediction positions. Learn from the kept
    // tokens at the actual width; only the cold estimate scales with the longest path.
    const int depth = std::clamp(path, 1, t);
    const double tokens = mtp_n_[t] > 0 ? std::min(mtp_tok_[t], (double) depth) : 1.0 + 0.7 * (depth - 1);
    return lookup_over(t, tokens / cost_ms(t), lookup_k, match);
}

DraftPolicy::Pick DraftPolicy::choose_window(const float* chance, int n, int lookup_k, int match) const {
    Pick p;
    p.t = window(chance, n);
    if (lookup_k <= 0) return p;
    return lookup_over(p.t, drafter_tokens(chance, p.t) / cost_ms(p.t), lookup_k, match);
}

double DraftPolicy::drafter_tokens(const float* chance, int t) const {
    double e = 1.0, all = 1.0;
    for (int i = 0; i + 1 < t; ++i) {
        all *= chance_rate(chance[i]);
        e += all;
    }
    return e;
}

// `base`: the expected tokens per ms of the window of t the drafter would run
DraftPolicy::Pick DraftPolicy::lookup_over(int t, double base, int lookup_k, int match) const {
    Pick p;
    p.t = t;
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) { best = r; best_t = k + 1; }
    }
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet (or not for long), it is tried (verification keeps the output; only the one
    // round's speed is at stake)
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    if (t_full > p.t && unmeasured(t_full) && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
    }
    return p;
}

int DraftPolicy::window(const float* chance, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    double e = 1.0, all = 1.0, best = 1.0 / cost_ms(1);
    int best_t = 1;
    for (int t = 2; t <= most; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        const double r = e / cost_ms(t);
        if (r > best) { best = r; best_t = t; }
    }
    // as for lookup windows: a size whose cost is only guessed (or old) is tried a few times when its drafts are
    // likely accepted, so a guessed or stale cost cannot keep the window from ever growing
    if (best_t < most && unmeasured(best_t + 1)) {
        double joint = 1.0;
        for (int i = 0; i < best_t; ++i) joint *= chance_rate(chance[i]);
        if (joint >= kProbeChance) ++best_t;
    }
    return best_t;
}

// window()'s choice with draft j's chance known and the later ones at best_rate(): the windows without draft j are
// priced exactly; one with it wins only above them (E grows with every chance), or by the probe one row past t = j + 1
bool DraftPolicy::may_verify(const float* chance, int j, int n) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    if (j < 0 || j + 2 > most) return false;
    double e = 1.0, all = 1.0, best = 1.0 / cost_ms(1);
    int best_t = 1;
    for (int t = 2; t <= j + 1; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        const double r = e / cost_ms(t);
        if (r > best) { best = r; best_t = t; }
    }
    const double hi = best_rate();
    double joint = all * chance_rate(chance[j]);
    for (int t = j + 2; t <= most; ++t) {
        all *= t == j + 2 ? chance_rate(chance[j]) : hi;
        e += all;
        if (e / cost_ms(t) > best) return true;
    }
    return best_t == j + 1 && unmeasured(j + 2) && joint >= kProbeChance;
}

void DraftPolicy::observe_window(const float* chance, int t, int accepted, double round_ms) {
    observe_chances(chance, t, accepted);
    observe(false, t, accepted, 0, round_ms);
}

void DraftPolicy::observe_chances(const float* chance, int t, int accepted) {
    // drafts 0..accepted-1 were accepted given their prefix and draft `accepted` (if the window had it) was not; the
    // drafts after it were never tested
    const int tested = std::min(t - 1, accepted + 1);
    for (int i = 0; i < tested; ++i) {
        if (!(chance[i] >= 0 && chance[i] <= 1)) break;
        const int b = chance_bin(chance[i]);
        c_ok_[b] = kChanceDecay * c_ok_[b] + (i < accepted ? 1.0 : 0.0);
        c_n_[b] = kChanceDecay * c_n_[b] + 1.0;
    }
}

void DraftPolicy::observe_cost(int t, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    ++round_;
    if (!timed_) round_ms = shape_[t];
    if (round_ms > 0) {
        if (scale_ <= 0) scale_ = round_ms / shape_[t];          // the first round sets the scale
        if (!recent(t)) {                                        // new, or measured too long ago: start over from
            base_[t] = base(t);                                  // what the other sizes imply
            base_n_[t] = kBasePrior;
        }
        scale_ += kScaleAlpha * (round_ms / base_[t] - scale_);
        const double w = std::max(kCostAlpha, 1.0 / (base_n_[t] + 1.0));
        base_[t] = (1.0 - w) * base_[t] + w * round_ms / scale_;
        base_n_[t] += 1.0;
        seen_[t] = round_;
    }
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    observe_cost(t, round_ms);
    if (lookup) {
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else {
        const double got = accepted + 1.0;
        mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
        mtp_n_[t] += 1.0;
    }
}

}  // namespace basalt::spec
