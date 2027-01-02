// src/dense/input_rows.hpp - host-only validation and float32-to-bf16 conversion for external input embedding rows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace basalt::dense {

/// Validates `n_rows` float32 rows of width `n_embd` against `[0, capacity)` starting at `at`,
/// rejects NaN/Inf values, and writes round-to-nearest ties-to-even bf16 rows into `table`.
inline bool float32_to_bf16_rows(const float* rows, int n_rows, int at, int capacity, int n_embd,
                                 uint16_t* table, std::string& err) {
    if (rows == nullptr || table == nullptr || n_embd < 1 || n_rows < 1 || at < 0 || at > capacity - n_rows) {
        err = "input rows past the table";
        return false;
    }
    const size_t total = (size_t) n_rows * (size_t) n_embd;
    for (size_t i = 0; i < total; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, rows + i, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) {
            err = "an input row holds a value that is not finite";
            return false;
        }
    }
    uint16_t* out = table + (size_t) at * (size_t) n_embd;
    for (size_t i = 0; i < total; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, rows + i, 4);
        out[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    return true;
}

}  // namespace basalt::dense
