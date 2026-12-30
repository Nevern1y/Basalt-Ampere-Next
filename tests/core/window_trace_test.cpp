#include "basalt/core/window_trace.hpp"
#include <filesystem>
#include <fstream>
#include <string>
using namespace basalt::core;
int main() {
    using namespace window_trace;
    const std::string path = "window_trace_" + std::to_string(Clock::now().time_since_epoch().count());
    diagnostics().draft_log = path;
    { TraceSink off; if (off.begin(2, 1) || active) return 1; }
    diagnostics().profile = true;
    diagnostics().draft_log = path + "/missing/trace";
    { TraceSink failed; if (failed.begin(1, 8) || active || layer(0)) return 7; }
    diagnostics().draft_log = path;
    {
        TraceSink sink;
        for (int i = 0; i < 289; ++i) {
            auto* w = sink.begin(i, 8);
            if (!w || layer(-1)) return 2;
            if (i == 0) {
                layer(89)->wait = 42;
                if (layer(128)) return 3;
                w->dense.h2d = 6000;
                w->dense.generation = 1;
                w->dense.ms[(size_t) Stage::h2d] = 0.5;
            }
            w->kept = 5;
            w->accepted = 4;
            w->offered = 7;
            w->emitted = 3;
            w->result = "eos";
            layer(0)->file = 4294967296ll;
        }
        sink.continue_in_slot();
    }
    std::ifstream in(path + ".jsonl");
    std::string line;
    for (int i = 0; i < 289; ++i) {
        if (!std::getline(in, line) || !line.starts_with("{\"window\":" + std::to_string(i) + ",") ||
            line.find("\"offered\":7,\"accepted\":4,\"emitted\":3,\"kept\":5,\"discarded\":3") == std::string::npos ||
            line.find("\"file_lookup_B\":4294967296") == std::string::npos) return 4;
        if ((line.find("\"doorbell_us\":42,") != std::string::npos) != (i == 0) ||
            (line.find("\"B_per_kept\":1200.00,\"B_per_emitted\":2000.00") != std::string::npos) != (i == 0) ||
            (line.find("\"result\":\"admit\"") != std::string::npos) != (i == 288) || !line.ends_with("]}")) return 6;
    }
    if (!std::getline(in, line) || line != "{\"end_request\":true,\"windows\":289,\"dropped\":0,\"dropped_layers\":1}" || std::getline(in, line)) return 5;
    in.close();
    std::filesystem::remove(path + ".jsonl");
}
