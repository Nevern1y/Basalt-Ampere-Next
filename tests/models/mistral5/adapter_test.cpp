// The --spec a Mistral 5 start takes when the flags give none: the block drafter's whole block where --drafter names it.
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "models/mistral5/model.hpp"

#include <cstdio>
#include <memory>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

int main() {
    using basalt::models::mistral5::kRows;
    const auto adapter = basalt::models::mistral5::make_adapter();
    struct Case {
        const char* what;
        const char* drafter;
        int batch;
        const char* gpu_mode;
        int given;   // --spec, -1: not given
        int want;    // -1: refused
    };
    const Case cases[] = {
        {"no drafter named", "", 1, "", -1, 4},
        {"the MTP block", "mtp", 1, "", -1, 4},
        {"the block drafter", "dflash2", 1, "", -1, kRows},
        {"the solo session of an unserved start", "dflash2", 0, "", -1, kRows},
        {"several slots", "dflash2", 2, "", -1, kRows},
        {"several slots beside a peer", "dflash2", 64, "peer", -1, kRows},
        {"a tensor pair's MTP block", "", 1, "tensor", -1, 4},
        {"the block drafter on a tensor pair", "dflash2", 1, "tensor", -1, -1},
        {"a drafter the model does not have", "dmtp", 1, "", -1, -1},
        {"--spec 6", "dflash2", 1, "", 6, 6},
        {"--spec 0", "dflash2", 1, "", 0, 0},
    };
    int failures = 0;
    for (const Case& c : cases) {
        basalt::program::CommonOptions o;
        o.drafter = c.drafter, o.batch = c.batch, o.gpu_mode = c.gpu_mode;
        if (c.given >= 0) o.spec = c.given, o.spec_given = true;
        const bool refused = adapter->finish_flags(o).has_value();
        if (c.want < 0 ? refused : !refused && o.spec == c.want && adapter->planned_spec(o) == (c.want >= 2 ? c.want : 0)) continue;
        std::fprintf(stderr, "%s: --spec %d%s, wanted %d\n", c.what, o.spec, refused ? " (refused)" : "", c.want);
        ++failures;
    }
    return failures ? 1 : 0;
}
