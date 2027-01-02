// Validate actual Muse pack metadata, layout and sidecar bindings without opening a CUDA context.
#include "models/museglimmer/pack.hpp"
#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    basalt::models::museglimmer::Pack pack;
    std::string err;
    if (!basalt::models::museglimmer::open_pack(argv[1], pack, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    uint64_t draft = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with("dflash.")) draft += t.bytes;
    std::printf("layers=%d tensors=%zu head_type=%d draft_layers=%d draft_bytes=%llu\n", pack.geo.n_layers,
                pack.tensors.size(), pack.find("output.weight") ? pack.find("output.weight")->type : -1,
                pack.geo.draft.layers, (unsigned long long) draft);
    return 0;
}
