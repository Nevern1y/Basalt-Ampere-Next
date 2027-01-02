// tests/models/qwen35/state_words_test.cpp - the words a dense session's conversations on disk carry: with a drafter they tell
// the cuts of a layer split apart, one card's too; without one every cut gives the same bytes and there are none. No device.
#include "dense/session_internal.hpp"
#include "models/qwen35/adapter.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <string>

using namespace basalt::dense;

namespace {
std::string words(Drafter drafter, int main_gdn) {
    Model m;
    m.o.drafter = drafter;
    m.n_gdn = main_gdn;   // the main card's recurrent layers: all of them on one card
    std::string out;
    return Session(m).disk_identity_extra(out) ? out : "refused";
}
}  // namespace

int main() {
    bool ok = words(Drafter::None, 48).empty() && words(Drafter::None, 30).empty();
    for (const auto mode : {Drafter::None, Drafter::Mtp, Drafter::Block}) {
        Model m;
        m.o.drafter = mode;
        Session s(m);
        ok = ok && s.prefill_window_rows() > 0 &&
             (s.prefill_beside_rows() > s.prefill_window_rows()) == (mode != Drafter::None);
    }
    for (const Drafter d : {Drafter::Mtp, Drafter::Block})
        ok = ok && !words(d, 48).empty() && words(d, 30) != words(d, 33) && words(d, 30) != words(d, 48);
    ok = ok && words(Drafter::Mtp, 48) != words(Drafter::Block, 48);
    auto moe = basalt::models::qwen35::make_moe_adapter();
    auto dense = basalt::models::qwen35::make_adapter();
    for (const char* kv : {"compressed", "hybrid-kvarn7v6", "hybrid-kvarn4", "hybrid-kvarn4-lsa"}) {
        basalt::program::CommonOptions args;
        args.kv = kv;
        if (moe->finish_flags(args) != 2 || dense->finish_flags(args).has_value()) ok = false;
    }
    std::printf("%s\n", ok ? "all ok" : "FAILED");
    return ok ? 0 : 1;
}
