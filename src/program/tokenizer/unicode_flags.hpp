// src/program/tokenizer/unicode_flags.hpp - Unicode category flags of a code point, for the qwen35 pre-tokenizer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::program::tokenizer {

enum CptFlag : uint16_t {
    kNumber = 0x0002,       // \p{N}
    kLetter = 0x0004,       // \p{L}
    kMark = 0x0010,         // \p{M}
    kPunctuation = 0x0020,  // \p{P}
    kSymbol = 0x0040,       // \p{S}
    kWhitespace = 0x0100,   // \s
};

inline constexpr uint32_t kOutOfRange = 0xFFFFFFFFu;

// ASCII (0x00..0x7F) subset of cpt_flag_table().
inline constexpr uint16_t kAsciiFlags[128] = {
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,
    0x0080, 0x0180, 0x0180, 0x0180, 0x0180, 0x0180, 0x0080, 0x0080,
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,
    0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080, 0x0080,
    0x0108, 0x0020, 0x0020, 0x0020, 0x0040, 0x0020, 0x0020, 0x0020,
    0x0020, 0x0020, 0x0020, 0x0040, 0x0020, 0x0020, 0x0020, 0x0020,
    0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002, 0x0002,
    0x0002, 0x0002, 0x0020, 0x0020, 0x0040, 0x0040, 0x0040, 0x0020,
    0x0020, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,
    0x0004, 0x0004, 0x0004, 0x0020, 0x0020, 0x0020, 0x0040, 0x0020,
    0x0040, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,
    0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004, 0x0004,
    0x0004, 0x0004, 0x0004, 0x0020, 0x0040, 0x0020, 0x0040, 0x0080,
};

inline constexpr bool is_ascii_letter(uint32_t c) { return ((c | 0x20u) - 'a') <= 25u; }
inline constexpr bool is_ascii_digit(uint32_t c) { return (c - '0') <= 9u; }
inline uint32_t ascii_lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

inline // A stray or truncated byte stands for U+FFFD and consumes one byte.
uint32_t decode_cp(const uint8_t* s, size_t n, size_t i, size_t& len) {
    const uint8_t c = s[i];
    len = 1;
    if (c < 0x80) return c;
    int extra = 0;
    uint32_t v = 0, lo = 0x80;
    if ((c & 0xE0) == 0xC0) { extra = 1; v = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { extra = 2; v = c & 0x0F; lo = 0x800; }
    else if ((c & 0xF8) == 0xF0) { extra = 3; v = c & 0x07; lo = 0x10000; }
    else return 0xFFFD;
    if (i + (size_t) extra >= n) return 0xFFFD;
    for (int k = 1; k <= extra; ++k) {
        if ((s[i + (size_t) k] & 0xC0) != 0x80) return 0xFFFD;
        v = (v << 6) | (s[i + (size_t) k] & 0x3F);
    }
    if (v < lo || v > 0x10FFFF) return 0xFFFD;
    len = (size_t) extra + 1;
    return v;
}

struct DecodedCp {
    uint32_t cp;
    uint16_t fl;
    size_t next;
};

inline DecodedCp peek_cp(const uint8_t* s, size_t size, const uint16_t* table, size_t i) {
    if (i >= size) return {kOutOfRange, 0, size};
    const uint8_t b = s[i];
    if (b < 0x80) return {b, kAsciiFlags[b], i + 1};
    size_t len = 0;
    const uint32_t c = decode_cp(s, size, i, len);
    return {c, table[c], i + len};
}

inline uint16_t peek_flags(const uint8_t* s, size_t size, const uint16_t* table, size_t i, size_t& next) {
    if (i >= size) {
        next = size;
        return 0;
    }
    const uint8_t b = s[i];
    if (b < 0x80) {
        next = i + 1;
        return kAsciiFlags[b];
    }
    size_t len = 0;
    const uint32_t c = decode_cp(s, size, i, len);
    next = i + len;
    return table[c];
}

/// The flags of every code point, 0x110000 entries; a code point that belongs to no category has a non-zero entry too
/// (undefined = 1), so "flags == 0" means out of range.
const uint16_t* cpt_flag_table();

/// Splits `text` (UTF-8) into the pieces the qwen35 pre-tokenizer yields and appends each piece's end byte offset.

}  // namespace basalt::program::tokenizer
