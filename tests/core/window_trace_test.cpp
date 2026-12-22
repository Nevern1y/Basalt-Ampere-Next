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
    {
        TraceSink sink;
        for (int i = 0; i < 256; ++i) {
            auto* w = sink.begin(i, 8);
            if (!w || layer(-1) || layer(64)) return 2;
            w->kept = 5;
            w->accepted = 4;
            w->offered = 7;
            w->emitted = 3;
            w->result = "eos";
            layer(0)->file = 4294967296ll;
        }
        if (sink.begin(256, 1) || active || layer(0)) return 3;
    }
    std::ifstream in(path + ".jsonl");
    std::string line;
    for (int i = 0; i < 256; ++i) {
        if (!std::getline(in, line) || !line.starts_with("{\"window\":" + std::to_string(i) + ",") ||
            line.find("\"offered\":7,\"accepted\":4,\"emitted\":3,\"kept\":5,\"discarded\":3") == std::string::npos ||
            line.find("\"file_lookup_B\":4294967296") == std::string::npos) return 4;
    }
    if (!std::getline(in, line) || line != "{\"end_request\":true,\"windows\":256,\"dropped\":1}") return 5;
    in.close();
    std::filesystem::remove(path + ".jsonl");
}
