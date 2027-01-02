// src/core/sha256.cpp - the lowercase hex SHA-256 the engine hashes strings with (adapter digests, run ids).
// Host only, no engine dependency: it lives in core so every target that hashes (dense, the models, the
// community row, the tests) reaches it without linking the program layer.
#include "basalt/program/community_row.hpp"

#include "basalt/core/sha256.hpp"

namespace basalt::program {
std::string sha256_hex(const std::string& data) {
    static constexpr char hex[] = "0123456789abcdef";
    const auto digest = core::sha256_bytes(data.data(), data.size());
    std::string out(64, '0');
    for (size_t i = 0; i < digest.size(); ++i) {
        out[2 * i] = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 15];
    }
    return out;
}
}  // namespace basalt::program
