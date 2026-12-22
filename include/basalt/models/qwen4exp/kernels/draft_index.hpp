#pragma once

#include <cstdint>

namespace basalt::kernels::draft_index {

// Always score the BPE prefix and vocabulary tail on packs with no list.
constexpr int width = 2048, prefix = 32768, suffix = 512;
constexpr int shards = 16, probes = 16, postings = 2 * width * shards;
constexpr int extra_rows(int columns) { return columns * probes * shards; }

// Device buffers. One maximum per signed coordinate and shard, excluding the
// validated base IDs. The owner[vocab] workspace is reused across calls.
bool build(const void* head, int vocab, const int32_t* base, int nbase, int32_t* index, int32_t* owner, void* stream);
// tail begins with distinct non-base context IDs (or -1). Append extra_rows(columns)
// candidates, keeping only the first occurrence of each ID.
bool query(const float* hidden, int columns, const int32_t* index, int32_t* owner, int vocab,
           int32_t* tail, int context, void* stream);

}  // namespace basalt::kernels::draft_index
