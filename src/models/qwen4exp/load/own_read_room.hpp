// src/models/qwen4exp/load/own_read_room.hpp - the room a lone sequence's default verify rows leave a prompt read of one
// chunk. Such a read lays its buffers in memory of its own where they fit (serve::own_fit) and then lends no cache slot;
// rows nobody asked for never take that room. The start prices it when it sizes its cache (cache_size) and --gpu-plan
// counts it (memory_plan), both through room_after_rows.
#pragma once

#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "models/qwen4exp/serve/loan_moves.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// What the free memory a start predicts for a read may fall short by: rows nobody asked for keep this much beyond the
/// read's need.
inline constexpr int64_t kOwnReadMargin = 256ll << 20;

/// What a lone sequence's rows nobody asked for leave beside every expert for a read of one chunk (room_after_rows takes
/// it as `own_read`): 0 where the read lends at one glue tile's rows too, as wider rows then cost it nothing. `left_tile`:
/// the bytes free beside every expert and the reserve at one tile's rows; `own`: what the read needs free (own_read_bytes);
/// `reserve`: the reserve, which the read takes down to its floor.
inline int64_t own_read_room(int64_t left_tile, int64_t own, int64_t reserve) {
    if (own <= 0 || left_tile + reserve < own) return 0;
    return std::max<int64_t>(0, own + kOwnReadMargin - reserve);
}

/// The ceiling the automatic prompt chunk is scanned under, from the flags alone.
inline int64_t auto_chunk_ceiling(const Options& o) {
    if (o.prefill_auto_fit && !o.resident_cpu_experts) return 8192;
    return std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context));
}

/// The longest read of one chunk: the chunk given, or the most the automatic scan picks, the grid step at or above its
/// ceiling.
inline int64_t one_chunk_tokens(const Options& o) {
    return o.prefill_auto ? (auto_chunk_ceiling(o) + 255) / 256 * 256 : o.prefill_chunk;
}

/// What a read of one chunk of `chunk` tokens in the only slot needs free to take buffers of its own: the buffers, at the
/// shallow ring where the chunk's own is deeper, and the floor they leave (serve::own_floor). Every expert is in the cache
/// where this is asked, so the read streams none and the shallow ring costs it nothing.
inline uint64_t own_read_bytes(const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss, const Options& o,
                               int64_t chunk) {
    using basalt::prefill::Prefill;
    if (chunk <= 0) return 0;
    constexpr int kDeepest = 1 << 20;   // set_ring_depth bounds it to the deepest ring
    const bool deeper = Prefill::ring_slots_for(chunk) > serve::kOwnShallowRing;
    if (deeper) Prefill::set_ring_depth(serve::kOwnShallowRing);
    const uint64_t need = Prefill::bytes_needed(g, ss, chunk);
    if (deeper) Prefill::set_ring_depth(kDeepest);
    return need + serve::prompt_floor(o.vram_reserve_mib, o.vram_reserve_given, true);
}

}  // namespace basalt::models::qwen4exp::generate
