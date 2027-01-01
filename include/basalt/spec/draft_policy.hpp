// include/basalt/spec/draft_policy.hpp - per verify round: the MTP's window, or a lookup (suffix) window? And for a
// drafter that states each draft's chance, how many of its drafts?
//
// The suffix drafter (prompt lookup) proposes the tokens that followed an earlier repeat of the context. Taken
// whenever it proposes more than the MTP, it lost 2-8% on ordinary text: a long lookup window costs much more to
// verify than the MTP's usual 3-4 tokens, and it is only worth that when enough of it is accepted. llama.cpp's
// lookup decoding answers the same problem with confidence thresholds on its n-gram statistics; here the policy
// learns both sides online and compares expected committed tokens per millisecond:
//
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
//
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times: a scale that follows every round times a base per window size that follows that size's rounds (sizes not
// measured lately are inferred from the ones that were, or scaled by a prior shape), so the policy adapts to the
// machine and the context length, and the costs of sizes not taken lately move with the ones taken. It only chooses which drafts to verify: the output is unchanged.
//
// A drafter that makes all its drafts in one pass and states each one's chance of acceptance (a block drafter with a
// confidence head) lets the window be chosen after the drafts are known, from the same costs:
//
//   drafter E(t) = 1 + q(c_0) + q(c_0) q(c_1) + ... (t - 1 terms), q = the acceptance rate of drafts whose stated chance
//           was about c (decayed counts per chance bin, the stated chance as the prior), at the measured cost of t
//
// and the window is the t with the most E(t) per millisecond. A row costs what it costs on this machine (more distinct
// experts on the CPU with every row where RAM holds many), so a window grows only where its drafts pay.
#pragma once

#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace basalt::spec {

/// A host proposal is a prefix-closed tree. Node 0 is the verified anchor; path lengths include it.
/// The linear ABI's 2.0 marker is never an edge probability. A new launch or rewind retires the generation.
struct DraftProposal {
    enum class Kind { None, Linear, Tree, Lookup, Hybrid };
    static constexpr int kMaxNodes = 32;
    Kind kind = Kind::None;
    int n_nodes = 0, neural_nodes = 0, max_path = 0, trained_path = 0;
    int64_t pos = 0;
    uint64_t generation = 0;
    int32_t tokens[kMaxNodes]{}, parent[kMaxNodes]{}, depth[kMaxNodes]{};
    uint32_t mask[kMaxNodes]{};
    float edge_p[kMaxNodes]{};

    bool tree() const { return kind == Kind::Tree || kind == Kind::Hybrid; }
    void invalidate() {
        kind = Kind::None;
        n_nodes = neural_nodes = max_path = 0;
        ++generation;
    }
    void begin(Kind source, int64_t at, int32_t anchor, int trained) {
        invalidate();
        kind = source;
        pos = at;
        trained_path = trained;
        n_nodes = max_path = 1;
        neural_nodes = source == Kind::Lookup ? 0 : 1;
        tokens[0] = anchor;
        parent[0] = -1;
        depth[0] = 0;
        mask[0] = 1;
        edge_p[0] = 1;
    }
    int child(int p, int32_t token, int rows) const {
        for (int i = p + 1; i < rows; ++i)
            if (parent[i] == p && tokens[i] == token) return i;
        return -1;
    }
    /// Follow the first child of each chosen node for a flat verifier. Both the available
    /// prefix and the output capacity exclude the anchor. Parents precede their children.
    int linearize(int32_t* ids, float* probabilities, int limit) const {
        int tip = 0, n = 0;
        const int last = std::min(limit, n_nodes - 1);
        for (int i = 1; i <= last; ++i) {
            if (parent[i] != tip) continue;
            ids[n] = tokens[i];
            probabilities[n] = edge_p[i];
            ++n;
            tip = i;
        }
        return n;
    }
    bool append(int p, int32_t token, float chance) {
        const int i = n_nodes;
        if (i >= kMaxNodes || kind == Kind::None || p < 0 || p >= i || token < 0 || !(chance >= 0 && chance <= 1) ||
            (!tree() && p != i - 1) || ((kind == Kind::Tree || kind == Kind::Linear) && depth[p] + 1 >= trained_path) ||
            child(p, token, i) >= 0) return false;
        tokens[i] = token;
        parent[i] = p;
        depth[i] = depth[p] + 1;
        mask[i] = mask[p] | (uint32_t{1} << i);
        edge_p[i] = chance;
        max_path = std::max(max_path, depth[i] + 1);
        ++n_nodes;
        if (kind == Kind::Tree || kind == Kind::Linear) neural_nodes = n_nodes;
        return true;
    }
    bool matches(int64_t at, const int32_t* ids, int rows) const {
        return kind != Kind::None && at == pos && rows >= 1 && rows <= n_nodes && std::equal(tokens, tokens + rows, ids);
    }
};

class DraftPolicy {
public:
    static constexpr int kMaxT = DraftProposal::kMaxNodes;
    static constexpr int kBuckets = 4;

    /// `timed` false: round times are not read, every round costs the prior shape of its size, so the picks follow the
    /// drafts' outcomes alone (the same tokens give the same windows on every run). `off_card_share` in [0, 1] blends the
    /// unmeasured prior from resident GPU Tensor Core scaling (0) to CPU-spilled MoE scaling (1).
    /// Streaming dense weights pays for a whole pass even for a single row. Measured costs
    /// replace this prior as usual; the gate on weak repeats only applies over an existing block.
    enum class Cost { PerRow, Streamed };
    explicit DraftPolicy(int max_t, double margin = 0.03, bool timed = true, double off_card_share = 1.0,
                         Cost cost = Cost::PerRow);

    struct Pick {
        bool lookup = false;
        int t = 1;                      // window size (1 + drafts)
    };

    // Request-local prices. Never compare different placements, or divide a shared
    // batch time among its clients. The plain arm retains the drafter's KV maintenance.
    class Pace {
    public:
        enum class Arm { Plain, Lookup, Neural };
        // target_ms is the part of wall_ms spent verifying and committing, not an extra cost.
        void observe(Arm arm, int emitted, double wall_ms, double target_ms, uint64_t h2d, uint64_t prefix_bytes);
        Arm choose(const DraftPolicy& policy, const SuffixDrafter::Evidence& copy, bool neural, int width) const;
    private:
        struct CostSum {
            double ms = 0, bytes = 0, ids = 0;
            int rounds = 0;
        } plain_, history_, block_;
        double verify_ms_ = 0;
        int pause_ = 0, plain_age_ = 0, losses_ = 0;
    };
    /// Calibrate only alternatives at visited parents, using the sampler's compact path and its last bonus pick.
    void observe_tree(const DraftProposal& tree, int t, const int32_t* picks, int accepted, bool terminal);
    double expected(const DraftProposal& proposal, int rows, int64_t max_new) const;
    Pick choose_tree(const DraftProposal& tree, int t, const SuffixDrafter::Evidence& e, int64_t max_new) const;
    bool skip_lookup(const SuffixDrafter::Evidence& e, int window, int path, bool grammar) const;
    /// The history includes the anchor. Exchange low-mass alternatives beyond a trained block for an
    /// indexed continuation of a real leaf, never passing the caller's physical cell or remaining output limit.
    bool graft(DraftProposal& tree, const SuffixDrafter& history, int32_t* drafts, float* conf, int& n_draft,
               int most, int64_t max_new = kMaxT) const;

    /// Diagnostic replay only. DMA bytes identify the full pass, not a per-row estimate. Never add
    /// overlapping work to the critical path: supply either five disjoint spans or a measured wall.
    struct Context {
        uint64_t placement = UINT64_MAX, dma_bytes = UINT64_MAX;
        int kv = -1, slots = 1;
        bool cold = false;
        bool operator==(const Context&) const = default;
    };
    struct Timing {
        double proposal_ms = -1, verify_ms = -1, sampling_ms = -1, commit_ms = -1, transition_ms = -1, wall_ms = -1;
    };
    static constexpr std::array<int, 3> widths{8, 16, 32};
    struct Shadow {
        int width = 0;  // no comparison until at least two eligible widths have matching measurements
        double useful[3] = {-1, -1, -1}, ms[3] = {-1, -1, -1}, marginal_ms[3] = {-1, -1, -1};
    };
    void record(const Context& context, DraftProposal::Kind kind, int width, const Timing& timing);
    Shadow shadow(const DraftProposal& proposal, int64_t max_new, int64_t ctx_left, const Context& context) const;

    /// `t_mtp` rows cost a full window; at most `path` rows can be kept. `lookup_k` linear
    /// proposals (0 = none) follow a history match of `match` tokens.
    Pick choose(int t_mtp, int lookup_k, int match, int path = kMaxT) const;
    /// After the round: the window it used, the drafts accepted, and the round's time (verify + commit + draft).
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    /// A drafter with stated chances: the window (1 + up to `n` drafts) with the most expected tokens per ms.
    int window(const float* chance, int n) const;
    /// Whether window(chance, n) can hold draft `j` (from 0) when only the chances of drafts 0..j are known: the later
    /// ones are taken at the best rate a stated chance can have. False means every window of those drafts leaves draft j
    /// out, so a drafter that makes its drafts in turn can stop before it.
    bool may_verify(const float* chance, int j, int n) const;
    /// The same drafter's window against a lookup proposal of `lookup_k` tokens behind a match of `match`: the lookup
    /// window when its expected tokens per ms beat the drafter's best by the margin.
    Pick choose_window(const float* chance, int n, int lookup_k, int match) const;
    /// After such a window: the chances of its t - 1 drafts, the drafts accepted, and the round's time.
    void observe_window(const float* chance, int t, int accepted, double round_ms);
    /// A window whose time is not its own (a batch's): only what its drafts' chances turned out to be worth.
    void observe_chances(const float* chance, int t, int accepted);
    /// Only the round's time for window size `t` (e.g. a grammar-modified window whose drafts were not all the drafter's).
    void observe_cost(int t, double round_ms);

    double lookup_rate(int match) const;   // current q for a match length
    double chance_rate(float chance) const;   // current q for a draft stated at `chance`
    double cost_ms(int t) const;           // measured or scaled round time of a window of t tokens

private:
    static constexpr int kChanceBins = 9;
    static int bucket(int match);
    static int chance_bin(float chance);
    double best_rate() const;              // the highest q any stated chance gets
    bool unmeasured(int t) const;          // a size measured too few times, or too long ago, to trust its cost
    bool recent(int t) const;              // measured within the last rounds
    double base(int t) const;              // a size's cost relative to the scale, measured or inferred
    double base_from(int t, bool lately) const;   // t's base from the other (recent) sizes; < 0 without any
    Pick lookup_over(int t, double rate, int lookup_k, int match) const;   // the lookup window, if it beats `rate` at t
    double drafter_tokens(const float* chance, int t) const;               // expected tokens of a drafter window of t

    int max_t_;
    double margin_;
    bool timed_;
    Cost cost_;
    std::array<double, kMaxT + 1> shape_{};
    double scale_ = 0.0;                                   // round ms = scale x base(size)
    std::array<double, kMaxT + 1> base_{}, base_n_{};      // by window size; rounds behind it
    std::array<long, kMaxT + 1> seen_{};                   // the round each size was last measured
    long round_ = 0;
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};    // tokens committed by MTP windows of that size
    std::array<double, kBuckets> ok_{}, bad_{};            // lookup drafts accepted / windows cut short, decayed
    std::array<double, kChanceBins> c_ok_{}, c_n_{};       // drafter drafts accepted / tested, by stated chance, decayed
    struct Calibration {
        std::array<double, kChanceBins> ok{}, tested{};
    };
    Calibration tree_edges_, history_edges_;
    std::array<double, kMaxT + 1> tree_tokens_{};
    double reach(const DraftProposal& proposal, int rows, int64_t max_new, double* mass) const;
    double copy_rate(const SuffixDrafter::Evidence& e) const;
    double calibrated(float probability, const Calibration& bins) const;
    struct Price {
        Context context;
        double ms = 0;
    };
    Price prices_[(int) DraftProposal::Kind::Hybrid + 1][2][widths.size()]{};
};

}  // namespace basalt::spec
