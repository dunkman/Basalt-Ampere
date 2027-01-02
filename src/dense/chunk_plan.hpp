// src/dense/chunk_plan.hpp - host-only fallback sizing for single-card prompt chunks.
#pragma once

#include <bit>
#include <cstddef>

namespace basalt::dense {

/// Largest power-of-two chunk width in [min_rows, max_rows] whose workspace fits in free_bytes
/// while leaving at least headroom bytes free. If even min_rows cannot leave headroom, returns
/// min_rows (or max_rows when max_rows <= min_rows).
template <class BytesFn>
int choose_chunk_rows(int max_rows, int min_rows, size_t free_bytes, size_t headroom, BytesFn&& bytes_for) {
    int rows = max_rows;
    while (rows > min_rows) {
        const size_t need = bytes_for(rows);
        if (free_bytes >= need && free_bytes - need >= headroom) return rows;
        rows = (int) std::bit_floor((unsigned) (rows - 1));
    }
    return rows;
}

}  // namespace basalt::dense
