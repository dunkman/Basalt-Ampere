// src/models/qwen4exp/load/own_read_room.hpp - the room a lone sequence's default verify rows leave a prompt read of one
// chunk. Such a read lays its buffers in memory of its own where they fit (serve::own_fit) and then lends no cache slot;
// rows nobody asked for never take that room. The start prices it when it sizes its cache (cache_size) and --gpu-plan
// counts it (memory_plan), both through room_after_rows.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "models/qwen4exp/serve/loan_moves.hpp"
#include "pin_plan.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// What the free memory a start predicts for a read may fall short by: rows nobody asked for keep this much beyond the
/// read's need.
inline constexpr int64_t kOwnReadMargin = 256ll << 20;

/// Standard single-chunk prompt length protected when a larger chunk cap (such as STQ's 32,768-token auto cap) cannot
/// fit in free VRAM even at one glue tile's verify rows.
inline constexpr int64_t kOwnReadFallbackChunk = 16384;

/// Whether the expert layout uses STQ PAIR1 dequantization.
inline bool is_stq_dequant(const basalt::kernels::cpu::ExpertLayout& lay) {
    if (!lay.native) return false;
    for (const auto& lf : lay.fmt)
        if (basalt::kernels::cpu::stq_pair_supported(lf.gu_type)) return true;
    return false;
}

/// What a lone sequence's rows nobody asked for leave beside every expert for a read of one chunk (room_after_rows takes
/// it as `own_read`): 0 where the read lends at one glue tile's rows too, as wider rows then cost it nothing. `left_tile`:
/// the bytes free beside every expert and the reserve at one tile's rows; `own`: what the read needs free (own_read_bytes);
/// `reserve`: the reserve, which the read takes down to its floor.
inline int64_t own_read_room(int64_t left_tile, int64_t own, int64_t reserve) {
    if (own <= 0 || left_tile + reserve < own) return 0;
    return std::max<int64_t>(0, own + kOwnReadMargin - reserve);
}

/// Room reserved when a full chunk cap may not fit at one glue tile's rows, falling back to a smaller protected chunk
/// (`own_fallback`, or 0 for no fallback).
inline int64_t own_read_room_with_fallback(int64_t left_tile, int64_t own_full, int64_t own_fallback, int64_t reserve) {
    const int64_t room = own_read_room(left_tile, own_full, reserve);
    return room > 0 ? room : own_read_room(left_tile, own_fallback, reserve);
}

/// The ceiling the automatic prompt chunk is scanned under, from the flags and context length alone.
inline int64_t auto_chunk_ceiling(const Options& o, int64_t max_context) {
    if (o.prefill_auto_fit && !o.resident_cpu_experts) return 8192;
    return std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, max_context));
}
inline int64_t auto_chunk_ceiling(const Options& o) { return auto_chunk_ceiling(o, o.max_context); }

/// The longest read of one chunk on one card holding every expert in VRAM: the chunk given, or the most the automatic
/// scan can pick (bounded by `max_auto_chunk` for bare `--prefill auto`), rounded up to the 256-token grid.
inline int64_t one_chunk_tokens(const Options& o, int64_t max_context, int64_t max_auto_chunk) {
    if (!o.prefill_auto) return o.prefill_chunk;
    int64_t cap = auto_chunk_ceiling(o, max_context);
    if (o.prefill_auto_fit && max_auto_chunk > 0) cap = std::min(cap, max_auto_chunk);
    return (cap + 255) / 256 * 256;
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

/// Room reserved for a lone one-chunk prompt read (`own_read_room`): checks `chunk`, and if a cap above 16,384 tokens
/// (e.g. STQ's 32,768-token auto cap) does not fit even at one glue tile's rows, checks 16,384 tokens so wider verify
/// rows still leave a 16K read room for its own buffers.
inline int64_t own_read_room_for(int64_t left_tile, const basalt::core::ModelGeometry& g,
                                 const basalt::core::SessionState& ss, const Options& o, int64_t chunk,
                                 int64_t reserve) {
    const int64_t own_full = (int64_t) own_read_bytes(g, ss, o, chunk);
    const int64_t own_fb = chunk > kOwnReadFallbackChunk ? (int64_t) own_read_bytes(g, ss, o, kOwnReadFallbackChunk) : 0;
    return own_read_room_with_fallback(left_tile, own_full, own_fb, reserve);
}

}  // namespace basalt::models::qwen4exp::generate
