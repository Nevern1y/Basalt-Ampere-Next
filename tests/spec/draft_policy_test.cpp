// tests/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's? How many of a drafter's
// stated-chance drafts does a window take?
//
// Simulated rounds with measured window costs (about 10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a size measured too dear long ago is measured again.
// Drafter windows (stated chances, DeepSeek's measured shape: about 3.6 ms more per row on 13 ms):
//   7. drafts that are always accepted fill the window, which grows past a size measured too dear at the start;
//   8. middling chances stop the window where another row costs more than it returns;
//   9. a head that overstates its chances is calibrated down, and the window shrinks with it;
//  10. rows that cost little take more drafts at the same chances;
//  11. never more rows than the drafts, nor beyond the cap.
// A drafter with stated chances against a lookup proposal (choose_window):
//  12. no proposal keeps the drafter's window; a long, reliable copy takes a wider window than confident drafts would;
//  13. a short copy that keeps failing loses to confident drafts; windows past 8 rows stay within the cap.
#include "basalt/spec/draft_policy.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using basalt::spec::DraftPolicy;
using basalt::spec::DraftProposal;
using basalt::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
double ds_cost(int t) { return 13.0 + 3.6 * (t - 1); }  // DeepSeek's round: verify + commit + draft
// rounds of a drafter whose drafts are each accepted with chance `q` (a fixed-seed draw), stating `stated`; returns the
// window the policy picks most often over the last half
int run(DraftPolicy& p, float stated, float q, int rounds, double (*c)(int)) {
    const float ch[5] = {stated, stated, stated, stated, stated};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int seen[DraftPolicy::kMaxT + 1] = {};
    for (int i = 0; i < rounds; ++i) {
        const int t = p.window(ch, 5);
        int a = 0;
        while (a < t - 1 && u(rng) < q) ++a;
        p.observe_window(ch, t, a, c(t));
        if (2 * i >= rounds) ++seen[t];
    }
    int best = 1;
    for (int t = 1; t <= DraftPolicy::kMaxT; ++t)
        if (seen[t] > seen[best]) best = t;
    return best;
}
using Kind = DraftProposal::Kind;

void topology() {
    DraftPolicy policy(32, 0.03, true, 0, DraftPolicy::Cost::Streamed);
    DraftProposal p;
    p.begin(Kind::Tree, 37, 90, 4);
    p.append(0, 10, 0.5f);
    p.append(0, 20, 0.25f);
    p.append(1, 30, 0.875f);
    p.append(2, 30, 0.75f);
    p.append(4, 40, 1.f);
    const int32_t input[] = {90, 10, 20, 30, 30, 40};
    check(p.matches(37, input, 6) && p.matches(37, input, 3) && !p.matches(36, input, 6) &&
              !p.matches(37, input + 1, 3) && !p.matches(37, input, 7), "tree binds to position, anchor and full proposed prefix");
    check(p.child(1, 30, 6) == 3 && p.child(2, 30, 6) == 4 && p.depth[3] == p.depth[4] &&
              p.mask[3] == 11 && p.mask[4] == 21 && p.mask[5] == 53, "same ID at the same depth has distinct parents and masks");
    check(!p.append(2, 30, .5f) && !p.append(5, 50, .5f) && !p.append(6, 42, .5f) &&
              !p.append(1, 50, 2.f) && !p.append(1, 50, std::numeric_limits<float>::quiet_NaN()) && p.n_nodes == 6,
          "duplicate siblings, excess depth, forward edges and non-probabilities are rejected");
    check(policy.expected(p, 6, 99) == 2.5625 && policy.expected(p, 6, 2) == 1.75 &&
              policy.expected(p, 6, 1) == 1 && policy.expected(p, 6, 0) == 0 && policy.expected(p, 4, 4) == 2.1875,
          "tree E sums reachable mass only, clipped by output and verified nodes");
    DraftProposal siblings;
    siblings.begin(Kind::Tree, 10, 1, 2);
    siblings.append(0, 2, .875f);
    siblings.append(0, 3, .875f);
    check(policy.expected(siblings, 3, 3) == 2, "overconfident siblings cannot return two picks at one depth");
    const int32_t picks[] = {20, 30, 40, 50};
    policy.observe_tree(p, 6, picks, 3, true);
    policy.observe_tree(p, 6, picks, 1, false);
    const int32_t wrong[] = {10, 30, 40, 50};
    policy.observe_tree(p, 6, wrong, 3, false);
    check(policy.expected(p, 6, 99) == 2.5625, "terminal, truncated and wrong-parent feedback is ignored atomically");
    DraftProposal untouched;
    untouched.begin(Kind::Tree, 1, 5, 2);
    untouched.append(0, 6, .875f);
    const float marker[2] = {2, 2};
    const double linear = policy.chance_rate(.75f);
    for (int i = 0; i < 24; ++i) {
        policy.observe_tree(p, 6, picks, 3, false);
        policy.observe_chances(marker, 3, 0);
    }
    check(policy.expected(p, 6, 99) > 3 && policy.expected(untouched, 2, 2) == 1.875,
          "only siblings of visited parents, never a rejected branch, train the tree");
    check(policy.chance_rate(.75f) == linear && policy.chance_rate(1) == 1 && policy.chance_rate(2) == 0,
          "tree outcomes and the 2.0 marker do not train linear confidence bins");
    const auto generation = p.generation;
    p.invalidate();
    check(!p.tree() && !p.matches(37, input, 6) && p.generation != generation,
          "a rewind retires the previous generation even at the same anchor");
}

void linearization() {
    DraftProposal p;
    p.begin(Kind::Tree, 37, 90, 4);
    p.append(0, 10, .375f);
    p.append(0, 20, .625f);
    p.append(2, 30, .5f);
    p.append(1, 30, .75f);
    p.append(1, 50, .125f);
    p.append(3, 60, .5f);
    p.append(4, 70, .25f);
    const auto generation = p.generation;
    std::array<int32_t, 9> ids;
    std::array<float, 9> prob;
    ids.fill(-1);
    prob.fill(2.f);
    const auto extract = [&](int limit) { return p.linearize(ids.data() + 1, prob.data() + 1, limit); };
    check(extract(0) == 0 && ids[1] == -1 && prob[1] == 2.f, "a zero prefix writes no drafts");
    check(extract(3) == 1 && ids[1] == 10 && prob[1] == .375f && ids[2] == -1 && prob[2] == 2.f,
          "a prefix ending on a sibling's child cannot see the priority child's continuation");
    check(extract(7) == 3 && ids == std::array<int32_t, 9>{-1, 10, 30, 70, -1, -1, -1, -1, -1} &&
              prob == std::array<float, 9>{2, .375f, .75f, .25f, 2, 2, 2, 2, 2} && p.generation == generation &&
              p.child(2, 30, p.n_nodes) == 3 && p.child(3, 60, p.n_nodes) == 6,
          "flat verification follows priority edges across siblings with equal IDs and preserves the other branch");
    p.begin(Kind::Tree, 42, 91, 4);
    p.append(0, 11, .5f);
    p.append(1, 22, .125f);
    check(extract(7) == 2 && ids[1] == 11 && ids[2] == 22 && prob[1] == .5f && prob[2] == .125f,
          "a shorter chain never reads the previous tree's remaining nodes");
    p.invalidate();
    ids[1] = -1;
    prob[1] = 2.f;
    check(extract(7) == 0 && ids[1] == -1 && prob[1] == 2.f, "an invalidated proposal exposes no prior path");
}

void prices() {
    using Timing = DraftPolicy::Timing;
    using Context = DraftPolicy::Context;
    const Context c{7, 9000, 1, 2, false};
    DraftPolicy p(32, 0.03, true, 0, DraftPolicy::Cost::Streamed);
    DraftProposal tr;
    tr.begin(Kind::Tree, 40, 1, 32);
    for (int i = 1; i < 32; ++i) tr.append(i - 1, i + 1, 1.f);
    check(tr.mask[31] == UINT32_MAX && !tr.append(31, 33, .5f), "bit 31 is legal and a 33rd node is not");
    p.record(c, Kind::Tree, 8, Timing{5, 80, 4, 1, 10});
    p.record(c, Kind::Tree, 16, Timing{.verify_ms = 5});
    p.record(c, Kind::Linear, 16, Timing{.wall_ms = 8});
    p.record(c, Kind::Lookup, 32, Timing{.wall_ms = 3});
    auto z = p.shadow(tr, 32, 32, c);
    check(!z.width && z.ms[0] == 100 && z.ms[1] < 0 && z.ms[2] < 0 && z.useful[2] == 32,
          "one full measurement does not infer unknown stage costs, widths or sources");
    p.record(c, Kind::Tree, 16, Timing{.wall_ms = 150});
    p.record(c, Kind::Tree, 32, Timing{5, 380, 3, 2, 10});
    z = p.shadow(tr, 32, 32, c);
    check(z.width == 16 && z.marginal_ms[1] == 50 && z.marginal_ms[2] == 250 && z.ms[2] == 400,
          "E per complete critical path beats both the widest and cheapest window");
    check(p.shadow(tr, 3, 32, c).width == 8 && p.shadow(tr, 3, 32, c).useful[2] == 3 &&
              !p.shadow(tr, 16, 15, c).width && p.shadow(tr, 32, 31, c).ms[2] < 0 &&
              p.shadow(tr, 32, 7, c).useful[0] < 0 && !p.shadow(tr, 0, 32, c).width &&
              p.choose_tree(tr, 32, {}, 32).t == 32, "max_new caps utility, context caps cells and shadow never changes live width");
    bool isolated = true;
    for (const Context other : {Context{8, 9000, 1, 2}, Context{7, 9010, 1, 2}, Context{7, 9000, 0, 2},
                                Context{7, 9000, 1, 1}, Context{7, 9000, 1, 2, true}}) {
        z = p.shadow(tr, 32, 32, other);
        isolated &= !z.width && z.ms[0] < 0 && z.ms[1] < 0 && z.ms[2] < 0;
    }
    auto cold = c;
    cold.cold = true;
    p.record(cold, Kind::Tree, 16, Timing{.wall_ms = 120});
    p.record(cold, Kind::Tree, 32, Timing{.wall_ms = 100});
    check(isolated && p.shadow(tr, 32, 32, cold).width == 32 && p.shadow(tr, 32, 32, c).width == 16,
          "placement generation, DMA, KV, slots, cold and warm timings stay separate");
    DraftPolicy untimed(32, .03, false, 0, DraftPolicy::Cost::Streamed);
    for (int w : DraftPolicy::widths) untimed.record(c, Kind::Tree, w, Timing{.wall_ms = 100.0 / w});
    const auto u = untimed.shadow(tr, 32, 32, c);
    check(!u.width && u.ms[2] < 0 && u.useful[2] == 32, "reproducible replay ignores wall-clock changes");
    for (int width : {17, 31, 32}) {
        DraftPolicy spill(32);
        spill.observe_cost(width, 60.0);
        check(std::isfinite(spill.cost_ms(width)) && spill.cost_ms(width) > 0 && std::isfinite(spill.cost_ms(16)),
              "a first measurement beyond the original profile keeps finite costs");
    }
}

void sources() {
    DraftPolicy p(32, .03, false, 0, DraftPolicy::Cost::Streamed);
    SuffixDrafter s(3, 64);
    int32_t out[32]{};
    std::vector<int32_t> phrase;
    for (int i = 1; i <= 19; ++i) phrase.push_back(i);
    auto add = [&] { s.append(phrase.data(), phrase.size()); };
    add();
    for (int i = 0; i < 35; ++i) s.append(1000 + i);
    const auto predicted = s.evidence_after(phrase.data(), phrase.size(), 15, out);
    add();
    auto e = s.evidence(15, out);
    check(e.match == 19 && e.count == 15 && e.sources == 1 && e.support == 1 && predicted.key == e.key &&
              e.distance == predicted.distance && e.first == 1000 && e.second == 1001 && !p.skip_lookup(e, 16, 16, false),
          "a lone long equation prefix cannot suppress the neural pass; both tables count one occurrence");
    DraftProposal tr;
    tr.begin(Kind::Tree, (int64_t) s.size() - 1, phrase.back(), 16);
    tr.append(0, 1000, .6f);
    tr.append(1, 2000, .5f);
    check(!p.choose_tree(tr, 3, e, 16).lookup, "one matching token is not evidence for the rest of a divergent copy");
    s.observe(e, 15, 1, true);
    check(!s.evidence(15, out).cooled, "terminal clipping does not penalize an untested suffix");
    s.observe(e, 15, 1, false);
    auto failed = s.evidence(15, out);
    check(failed.cooled && failed.accepted == 1 && failed.rejected == 1 && !p.skip_lookup(failed, 16, 16, false),
          "only one tested failure cools the matching source");
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 24; ++j) s.append(4000 + j);
        if (i == 0) for (int j = 0; j < 32; ++j) s.append(5000 + j);
    }
    const auto other = s.evidence(15, out);
    check(!other.cooled && !other.rejected && p.skip_lookup(other, 16, 16, false) && !p.skip_lookup(other, 16, 16, true),
          "an unrelated source still qualifies and grammar keeps its fallback");
    s.sync(phrase.data(), phrase.size());
    for (int i = 0; i < 35; ++i) s.append(1000 + i);
    add();
    s.observe(e, 15, 0, false);
    check(!s.evidence(15, out).cooled, "shrink and divergent sync reject stale feedback from the prior conversation");
    s.reset();
    int delimiter = 302;  // make the competing contexts equally long, not one token longer via a common delimiter
    for (int next : {300, 300, 301}) {
        add();
        s.append(next);
        s.append(delimiter++);
    }
    add();
    e = s.evidence(15, out);
    check(e.match == (int) phrase.size() && e.sources == 3 && e.support == 2 && e.agree == 0 && out[0] == 300 &&
              !p.skip_lookup(e, 16, 16, false),
          "multiple sources outvote a recent outlier but disagreement prevents a launch skip");
    s.reset();
    for (int next : {311, 312}) { add(); s.append(310); s.append(next); }
    add();
    e = s.evidence(15, out);
    check(e.sources == 2 && e.support == 2 && e.agree == 1 && out[1] == 312,
          "equal evidence uses the freshest continuation and records the first divergence");
    for (int width : {16, 32}) {
        s.reset();
        std::vector<int32_t> text(180);
        for (int i = 0; i < 180; ++i) text[i] = i + 1;
        s.append(text.data(), text.size());
        s.append(text.data(), 27);
        int steps = 0, emitted = 0;
        while (emitted < 95) {
            e = s.evidence(width - 1, out);
            const auto choice = p.choose_tree(tr, 3, e, 95 - emitted);
            int accepted = 0;
            const int offered = p.skip_lookup(e, width, 16, false) ? width - 1 : choice.lookup ? choice.t - 1 : 0;
            while (accepted < offered && emitted + accepted < 95 && out[accepted] == text[27 + emitted + accepted]) ++accepted;
            const int n = std::min(95 - emitted, accepted + 1);
            s.append(text.data() + 27 + emitted, n);
            emitted += n;
            ++steps;
            s.observe(e, offered, accepted, emitted == 95);
        }
        check(steps == (width == 16 ? 6 : 3), width == 16 ? "95 copied tokens fit six 16-row verifications" :
                                                            "95 copied tokens fit three 32-row verifications");
    }
}

void paid_rounds() {
    using Pace = DraftPolicy::Pace;
    using Arm = Pace::Arm;
    DraftPolicy p(16, .03, true, 0, DraftPolicy::Cost::Streamed);
    for (uint64_t prefix : {0ull, 50ull, 100ull}) {
        Pace placement;
        const uint64_t dma = prefix ? 100 : 0;
        for (int i = 0; i < 3; ++i) placement.observe(Arm::Neural, 3, 15, 12, dma, prefix);
        const bool probe = placement.choose(p, {}, true, 16) == Arm::Plain;
        check(probe == (dma <= prefix), "long context or a resident target needs an actual single-row price");
        if (probe) {
            placement.observe(Arm::Plain, 1, 3, 2, dma, prefix);
            check(placement.choose(p, {}, true, 16) == Arm::Plain, "accepting two drafts can still lose to a resident target");
        }
    }
    Pace slow;
    const auto next = [&] { return slow.choose(p, {}, true, 16); };
    for (int i = 0; i < 3; ++i) slow.observe(Arm::Neural, 4, 60, 10, 200, 0);
    check(next() == Arm::Plain, "even 3 accepted drafts can lose: sample the same placement without a launch");
    slow.observe(Arm::Plain, 1, 0, 0, 200, 0);
    slow.observe(Arm::Plain, 1, std::numeric_limits<double>::infinity(), 1, 200, 0);
    slow.observe(Arm::Plain, 0, 200, 100, 200, 0);
    slow.observe(Arm::Plain, 1, 10, 9, 200, 0);
    SuffixDrafter::Evidence e;
    e.match = 32; e.support = e.sources = 2; e.count = 15;
    check(next() == Arm::Plain && slow.choose(p, e, true, 16) == Arm::Lookup, "a losing block rests, not the suffix index");
    slow.observe(Arm::Lookup, 9, 10, 9, 200, 0);
    check(next() == Arm::Neural && slow.choose(p, {}, false, 16) == Arm::Plain && slow.choose(p, e, true, 1) == Arm::Plain,
          "a long copy repays the pause, but cannot enable an absent drafter or overflow the reply");
    check(slow.choose(p, e, true, 16) == Arm::Lookup, "a supported complete span can replace a new block");
    e.cooled = true;
    check(slow.choose(p, e, true, 16) == Arm::Neural, "a cooled repeat cannot suppress a probe");
    for (int i = 0; i < 3; ++i) slow.observe(Arm::Neural, 1, 6, 5, 200, 0);
    check(next() == Arm::Neural, "zero accepted drafts at a lower measured price do not cause a blind shutdown");
    Pace burst;
    for (int n : {5, 13}) burst.observe(Arm::Neural, n, 79, 70, 864, 0);
    burst.observe(Arm::Lookup, 5, 71, 70, 864, 0);
    burst.observe(Arm::Neural, 3, 79, 70, 864, 0);
    check(burst.choose(p, {}, true, 16) == Arm::Neural, "no forced plain passes during a profitable run");
    for (int i = 0; i < 3; ++i) burst.observe(Arm::Neural, 1, 79, 70, 864, 0);
    check(burst.choose(p, {}, true, 16) == Arm::Plain, "three losses actually request a baseline");
    burst.observe(Arm::Plain, 1, 70, 69, 864, 0);
    burst.observe(Arm::Plain, 1, 70, 69, 864, 0);
    check(burst.choose(p, {}, true, 16) == Arm::Neural, "a transient rejection burst does not bury the next profitable span");
    Pace persistent;
    for (int i = 0; i < 3; ++i) persistent.observe(Arm::Neural, 1, 19, 9, 80, 0);
    persistent.observe(Arm::Plain, 1, 10, 9, 80, 0);
    persistent.observe(Arm::Plain, 1, 10, 9, 80, 0);
    for (int i = 0; i < 3; ++i) persistent.observe(Arm::Neural, 1, 19, 9, 80, 0);
    for (int i = 0; i < 4; ++i) {
        check(persistent.choose(p, {}, true, 16) == Arm::Plain, "a second sustained loss extends the cooldown");
        persistent.observe(Arm::Plain, 1, 10, 9, 80, 0);
    }
    check(persistent.choose(p, {}, true, 16) == Arm::Neural, "cost-based backoff always permits a new trial");
    for (const int bytes : {20, 60}) {
        Pace equal;
        for (int n : {1, 1, 4}) equal.observe(Arm::Neural, n, 20, 10, bytes, 0);
        equal.observe(Arm::Plain, 1, 10, 9, 18, 0);
        check(equal.choose(p, {}, true, 8) == (bytes == 20 ? Arm::Neural : Arm::Plain),
              "sum time / sum emitted, not a mean of ratios; compare actual DMA per emitted ID at a tie");
    }
}

void prefix_votes() {
    using Tail = SuffixDrafter::Tail;
    int32_t out[8]{}, pending[8]{};
    const int32_t key[] = {10, 20, 30};
    SuffixDrafter s;
    for (int i = 0; i < 5; ++i) {
        s.append(key, 3);
        s.append(40);
        s.append(i < 3 ? 50 : 51);
        s.append(i < 2 ? 60 : 61);
        s.append(100 + i);
    }
    // 61 has a majority in column three, but only one vote after 40,50.
    auto a = s.evidence_after(key, 3, 7, pending, Tail::Consensus);
    s.append(key, 3);
    auto b = s.evidence_after(nullptr, 0, 7, out, Tail::Consensus);
    check(a.key == b.key && a.sources == 5 && b.agree == 1 && a.count == 2 && b.count == 2 &&
          out[0] == 40 && out[1] == 50 && std::equal(out, out + 2, pending),
          "an outvoted recent suffix cannot donate its tail, even before the anchor is indexed");
    s.reset();
    for (int id : {44, 45, 44, 45}) { s.append(key, 3); s.append(id); }
    check(s.evidence_after(key, 3, 7, out, Tail::Consensus).count == 7 && out[0] == 44 && out[4] == 45,
          "a longer suffix disambiguates alternating replies");
    s.reset();
    int separator = 100;
    for (int id : {44, 45, 44, 45}) { s.append(key, 3); s.append(id); s.append(separator++); }
    check(!s.evidence_after(key, 3, 7, out, Tail::Consensus).count, "equally long alternating replies have no majority");
    s.reset();
    for (int i = 0; i < 32; ++i) s.append(1);
    const auto overlap = s.evidence_after(nullptr, 0, 3, out, Tail::Consensus);
    check(overlap.count == 3 && overlap.indexed == 1 && overlap.second == 1 && out[2] == 1,
          "overlapping copies obey the reply limit without claiming extra indexed rows");
    s.reset();
    for (int i = 0; i < 4; ++i) s.append(key, 3);
    check(s.evidence_after(nullptr, 0, 8, out, Tail::Consensus).count == 8 && out[3] == 10 && out[7] == 20,
          "a period longer than one repeats in order through a partial final period");
}

void virtual_eviction() {
    // A repeated suffix can fill both WAYS lists inside a single prediction window. Querying
    // before the write must see exactly the same sources and disagreement as the committed tail.
    std::mt19937 rng(4321);
    bool exact = true;
    for (int period = 1; period <= 18; ++period) {
        for (int extra : {1, 2, 7, 8, 15, 16, 31}) {
            SuffixDrafter s(3, 64, 256);
            int32_t seq[160];
            for (int i = 0; i < 160; ++i) seq[i] = i % period + (rng() % 50 == 0 ? 500 : 0);
            s.append(seq, 129);
            int32_t before[31], after[31];
            const auto a = s.evidence_after(seq + 129, extra, 31, before);
            s.append(seq + 129, extra);
            const auto b = s.evidence(31, after);
            exact &= a.match == b.match && a.sources == b.sources && a.support == b.support && a.count == b.count &&
                     a.agree == b.agree && a.distance == b.distance && std::equal(before, before + a.count, after);
        }
    }
    check(exact, "pending suffix queries model both WAYS evictions before skipping a neural launch");
    SuffixDrafter history;
    std::vector<int32_t> repeated(20, 45);
    const auto branch = history.evidence_after(repeated.data(), repeated.size(), 8, repeated.data(), SuffixDrafter::Tail::Branch);
    check(!branch.count && !branch.sources, "a speculative path cannot supply its own history or its own agreement");
}

void hybrid() {
    SuffixDrafter history(3, 64);
    DraftPolicy p(32, .03, false, 0, DraftPolicy::Cost::Streamed);
    for (int i = 0; i < 40; ++i) history.append(100 + i);
    history.append(100);
    DraftProposal tr;
    tr.begin(Kind::Tree, 40, 100, 16);
    tr.append(0, 999, .1f);
    tr.append(0, 101, .9f);
    for (int j = 2; j <= 15; ++j) tr.append(j, 100 + j, 1.f);
    for (int j = 0; j < 15; ++j) tr.append(1, 200 + j, .01f);
    int32_t ids[31];
    float conf[31];
    std::copy_n(tr.tokens + 1, 31, ids);
    std::fill_n(conf, 31, 2.f);
    int count = 31;
    const auto original = tr;
    check(!p.graft(tr, history, ids, conf, count, 16) && !p.graft(tr, history, ids, conf, count, 32, 16) &&
              tr.kind == Kind::Tree && tr.matches(40, original.tokens, 32), "no graft across the backing or reply limit");
    check(p.graft(tr, history, ids, conf, count, 32) && tr.kind == Kind::Hybrid && count == 31 && tr.max_path == 31 &&
              tr.neural_nodes == 17 && tr.depth[31] == 30 && tr.mask[31] == (UINT32_MAX ^ 2u) &&
              tr.parent[17] == 16 && ids[16] == 116 && ids[30] == 130 && conf[30] == 2 &&
              p.expected(tr, 32, 32) > p.expected(original, 32, 32),
          "history extends only the real anchor-to-leaf path past 15, evicting lower-mass alternatives");
    int32_t picks[32];
    for (int i = 0; i < 32; ++i) picks[i] = 101 + i;
    bool walked = true;
    for (int a = 0; a < tr.max_path; ++a) {
        DraftPolicy q(32);
        const double before = q.expected(tr, 32, 32);
        picks[a] = 777;
        q.observe_tree(tr, 32, picks, a, true);
        walked &= q.expected(tr, 32, 32) == before;
        q.observe_tree(tr, 32, picks, a, false);
        walked &= q.expected(tr, 32, 32) != before && q.chance_rate(.93f) == (double) .93f;
        picks[a] = 101 + a;
    }
    check(walked, "rejection at every depth trains its sampled path only; terminal observations train nothing");
    SuffixDrafter fake;
    fake.append(100);
    fake.append(999);
    for (int i = 1; i < 39; ++i) fake.append(100 + i);
    fake.append(100);
    tr = original;
    std::copy_n(tr.tokens + 1, 31, ids);
    check(!p.graft(tr, fake, ids, conf, count, 32), "a flattened alternative before a leaf cannot substitute for its real anchor");
    for (int cap : {17, 18, 23, 31, 32}) {
        auto limited = original;
        int offered = 31;
        std::copy_n(limited.tokens + 1, offered, ids);
        const bool gained = p.graft(limited, history, ids, conf, offered, cap);
        check(cap == 17 ? !gained : gained && limited.n_nodes == cap && offered == cap - 1 &&
                  limited.depth[cap - 1] == cap - 2 && limited.tokens[cap - 1] == 100 + cap - 2,
              "a partial window never admits an unbacked history child");
    }
    std::copy_n(original.tokens + 1, 31, ids);
    history.append(100);
    check(!p.graft(tr, history, ids, conf, count, 32), "the same anchor at another position cannot receive an old branch");
}

}  // namespace

int run_draft_policy_test() {
    std::printf("draft_policy_test\n");
    topology();
    linearization();
    prices();
    sources();
    paid_rounds();
    prefix_votes();
    virtual_eviction();
    hybrid();
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
        for (int i = 0; i < 300; ++i) p.observe(false, 4, 3, 0, cost(4));
        check(p.choose(4, 5, 40).lookup, "a size measured long ago is probed again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
        for (int i = 0; i < 20; ++i) {   // a cold start: size 6 measured dear beside size 1
            p.observe_window(nullptr, 1, 0, ds_cost(1));
            p.observe_window(ch, 6, 5, 3.0 * ds_cost(6));
        }
        check(p.window(ch, 5) < 6, "drafter: a size measured dear is not taken at first");
        const int t = run(p, 0.999f, 1.0f, 800, ds_cost);
        check(t == 6, "drafter: accepted drafts fill the window once its cost is known");
        check(p.cost_ms(6) < 1.2 * ds_cost(6), "drafter: the dear size's cost is measured again");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
        const int t = run(p, 0.6f, 0.6f, 300, ds_cost);
        // E/cost at q 0.6: t1 1/13 = .0769, t2 1.6/16.6 = .0964, t3 1.96/20.2 = .0970, t4 2.18/23.8 = .0914
        check(t == 2 || t == 3, "drafter: middling chances stop at 2 or 3 rows");
        check(p.window(ch, 5) <= 3, "drafter: no deeper than the rows pay");
    }
    {
        DraftPolicy p(6);
        const float ch[5] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        const int t0 = run(p, 0.95f, 0.95f, 200, ds_cost);
        DraftPolicy o(6);
        const int t1 = run(o, 0.95f, 0.45f, 300, ds_cost);   // stated 0.95, accepted 0.45
        check(o.chance_rate(0.95f) < 0.7, "drafter: an overstated chance is calibrated down");
        check(t1 < t0, "drafter: the window shrinks with the calibrated chance");
        (void) ch;
    }
    {
        DraftPolicy p(6), q(6);
        const int t_dear = run(p, 0.75f, 0.75f, 300, ds_cost);
        const int t_cheap = run(q, 0.75f, 0.75f, 300, [](int t) { return 13.0 + 0.8 * (t - 1); });
        check(t_cheap > t_dear, "drafter: cheap rows take more drafts at the same chances");
    }
    {
        DraftPolicy p(4);
        const float ch[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        check(p.window(ch, 2) <= 3, "drafter: never more rows than drafts + 1");
        check(p.window(ch, 5) <= 4, "drafter: never beyond the cap");
        check(p.window(ch, 0) == 1, "drafter: no drafts, one row");
    }
    {
        DraftPolicy p(DraftPolicy::kMaxT);
        const float ch[DraftPolicy::kMaxT - 1] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 200; ++i) {
            const int t = 1 + i % DraftPolicy::kMaxT;
            p.observe(true, t, t - 1, 40, 20.0 + 1.5 * (t - 1));   // copies behind long matches: all accepted, rows cheap
        }
        const DraftPolicy::Pick none = p.choose_window(ch, 7, 0, 0);
        check(!none.lookup && none.t == p.window(ch, 7), "drafter vs lookup: no proposal, the drafter's window");
        const DraftPolicy::Pick k = p.choose_window(ch, 7, 15, 40);
        check(k.lookup && k.t > 8, "drafter vs lookup: a long reliable copy takes a wide window");
        check(p.choose_window(ch, 7, 40, 40).t <= DraftPolicy::kMaxT, "drafter vs lookup: never beyond the cap");
        for (int i = 0; i < 200; ++i) p.observe(true, 6, 0, 4, 20.0 + 1.5 * 5);   // short matches: the first draft fails
        const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        check(!p.choose_window(sure, 7, 5, 4).lookup, "drafter vs lookup: a failing short copy loses to sure drafts");
    }
    {   // may_verify: a draft it rules out is in no window of any later chances, and stopping there keeps the window
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        bool sound = true, same = true;
        int stops = 0, asked = 0;
        for (int pass = 0; pass < 40; ++pass) {
            DraftPolicy p(6);
            const double row = 1.0 + 6.0 * u(rng);   // ms a row on top of a 15 ms round
            for (int i = 0; i < 30 + pass * 7; ++i) {
                float ch[5];
                for (float& c : ch) c = u(rng);
                const int t = p.window(ch, 5);
                int a = 0;
                while (a < t - 1 && u(rng) < ch[a]) ++a;
                p.observe_window(ch, t, a, 15.0 + row * (t - 1));
            }
            for (int k = 0; k < 200; ++k) {
                float ch[5];
                for (float& c : ch) c = u(rng) < 0.3f ? 0.99f + 0.01f * u(rng) : u(rng);
                const int n = 1 + k % 5;
                for (int j = 0; j < n; ++j) {
                    ++asked;
                    if (p.may_verify(ch, j, n)) continue;
                    ++stops;
                    const int cut = p.window(ch, j);   // the drafts made before the stop
                    for (int r = 0; r < 20; ++r) {
                        float full[5];
                        std::copy(ch, ch + 5, full);
                        for (int i = j + 1; i < n; ++i) full[i] = r == 0 ? 1.0f : u(rng);
                        const int t = p.window(full, n);
                        sound = sound && t <= j + 1;
                        same = same && t == cut;
                    }
                    break;
                }
            }
        }
        std::printf("  (may_verify stopped %d of %d asks)\n", stops, asked);
        check(sound, "may_verify: a draft ruled out is in no window of any later chances");
        check(same, "may_verify: the window of the drafts made is the full window");
        check(stops > asked / 10, "may_verify: drafts are ruled out");
        DraftPolicy p(6);
        for (int i = 0; i < 100; ++i) {   // prose-like: a first draft at 0.6, a second at 0.45
            const float ch[5] = {0.6f, 0.45f, 0.45f, 0.45f, 0.45f};
            const int t = p.window(ch, 2);
            p.observe_window(ch, t, i % 5 < 3 ? std::min(1, t - 1) : 0, 16.0 + 4.0 * (t - 1));
        }
        const float lo[2] = {0.6f, 0.2f};
        check(p.window(lo, 2) <= 2 && !p.may_verify(lo, 1, 2), "may_verify: a weak second draft is not made");
        const float none[1] = {0.0f};
        check(!p.may_verify(none, 0, 0) && !p.may_verify(none, 5, 5), "may_verify: no draft past the drafts or the cap");
    }
    {   // an untimed policy ignores round times: the same outcomes give the same picks whatever the clock said
        DraftPolicy fast(8, 0.03, false), slow(8, 0.03, false);
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> acc(0, 5);
        bool same = true;
        for (int i = 0; i < 300; ++i) {
            const int t = 2 + i % 6, a2 = std::min(acc(rng), t - 1), m = 3 + (i * 5) % 40;
            const bool lk = i % 3 == 0;
            fast.observe(lk, t, a2, m, 10.0 + 7.0 * t);
            slow.observe(lk, t, a2, m, 55.0 - 3.0 * t + (i % 11));
            const DraftPolicy::Pick x = fast.choose(t, 5 + i % 9, m), y = slow.choose(t, 5 + i % 9, m);
            same = same && x.lookup == y.lookup && x.t == y.t;
        }
        check(same, "untimed: the picks do not depend on the round times");
    }
    {   // resident vs spilled prior: on-card placement flattens unmeasured row cost; spilled matches the CPU-spilled shape
        DraftPolicy def(DraftPolicy::kMaxT), res(DraftPolicy::kMaxT, 0.03, true, 0.0);
        DraftPolicy spilled(DraftPolicy::kMaxT, 0.03, true, 0.45);
        bool exact = true;
        for (int t = 1; t <= DraftPolicy::kMaxT; ++t) exact = exact && def.cost_ms(t) == spilled.cost_ms(t);
        check(exact, "spill prior: spilled off-card share matches the CPU-spilled shape");
        check(res.cost_ms(1) == def.cost_ms(1) && res.cost_ms(8) < spilled.cost_ms(8),
              "spill prior: on-card placement has a flatter unmeasured row cost than spilled");
        const float block[4] = {0.78f, 0.50f, 0.81f, 0.97f};
        check(res.window(block, 4) > spilled.window(block, 4),
              "spill prior: non-monotonic block drafts take a wider window when resident");
        const int learned = run(res, 0.6f, 0.6f, 300, ds_cost);
        check(learned <= 3, "spill prior: measured round times still govern once observed");
    }
    {
        DraftPolicy tree(32, 0.03, true, 0.0, DraftPolicy::Cost::Streamed);
        const auto quoted = tree.choose(32, 31, 27, 16);
        check(quoted.lookup && quoted.t == 32, "a cold linear copy can beat twice as many nodes as neural positions");
        check(!tree.choose(32, 31, 27, 32).lookup, "a full-depth neural chain still uses its own prior");
        for (int i = 0; i < 40; ++i) tree.observe(true, 32, 0, 27, 480.0);
        check(!tree.choose(32, 31, 27, 16).lookup, "a long match is not trusted once its continuations diverge");
    }
    {
        // A streamed target pays for exactly the same weights at 8 and 16 rows. A weak
        // prefix must not displace a tree, but a long match can still use the full copy.
        DraftPolicy p(16, 0.03, true, 0.0, DraftPolicy::Cost::Streamed);
        p.observe(false, 16, 3, 0, 490.0);
        check(!p.choose(16, 15, 7).lookup, "streamed: a short shared prefix does not override a ready block");
        const auto repeat = p.choose(16, 13, 10);
        check(repeat.lookup && repeat.t == 14, "streamed: a long repeat is not truncated by a per-row prior");
        check(p.choose(1, 7, 3).lookup, "streamed: short matches remain useful in the absence of a draft");
        for (int i = 0; i < 40; ++i) p.observe(true, 14, 0, 10, 490.0);
        check(!p.choose(16, 13, 10).lookup, "streamed: rejected repeats still lose to the drafter");
        for (int i = 0; i < 24; ++i) {
            p.observe_cost(8, 100.0);
            p.observe_cost(16, 250.0);
        }
        check(p.cost_ms(16) > 2 * p.cost_ms(8), "streamed: a measured compute bottleneck supersedes the flat prior");
    }
    {
        // observe_cost calibrates window cost ratios without altering drafter confidence bins.
        DraftPolicy p(16, 0.03, true, 0.0), cold(16, 0.03, true, 0.0);
        const double q0 = p.chance_rate(0.05f);
        cold.observe_cost(1, 12.0);
        p.observe_cost(1, 12.0);
        for (int i = 0; i < 24; ++i) {
            p.observe_cost(1, 12.0);
            p.observe_cost(3, 12.4);
            p.observe_cost(8, 13.1);
        }
        check(p.cost_ms(8) / p.cost_ms(1) < cold.cost_ms(8) / cold.cost_ms(1) &&
                  p.cost_ms(8) < p.cost_ms(1) * 1.25,
              "observe_cost: learns flat resident cost curve across early windows");
        check(p.chance_rate(0.05f) == q0, "observe_cost: leaves drafter confidence bins untouched");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
