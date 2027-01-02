// tests/dense/serve_ext_test.cpp - host-only tests for external input-row conversion and explicit 3D M-RoPE positions.
#include "dense/input_rows.hpp"
#include "dense/pos3_table.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

uint16_t bf16_of_bits(uint32_t u) {
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void test_input_rows() {
    using basalt::dense::float32_to_bf16_rows;
    std::string err;
    uint16_t table[8] = {};

    // Exact rounding and ties-to-even (0x3f808000 ties between 0x3f80 and 0x3f81 -> even 0x3f80;
    // 0x3f818000 ties between 0x3f81 and 0x3f82 -> even 0x3f82).
    uint32_t bits[4] = {0x3f800000u, 0x3f808000u, 0x3f818000u, 0xc0000000u};
    float rows[4] = {};
    std::memcpy(rows, bits, sizeof(bits));
    check(float32_to_bf16_rows(rows, 2, 1, 4, 2, table, err), "valid finite rows succeed");
    check(table[2] == 0x3f80u, "1.0 -> bf16 0x3f80");
    check(table[3] == bf16_of_bits(0x3f808000u) && table[3] == 0x3f80u, "tie to even low");
    check(table[4] == bf16_of_bits(0x3f818000u) && table[4] == 0x3f82u, "tie to even high");
    check(table[5] == 0xc000u, "-2.0 -> bf16 0xc000");

    // Non-finite rejection.
    float bad_nan[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
    check(!float32_to_bf16_rows(bad_nan, 1, 0, 4, 2, table, err), "NaN rejected");
    float bad_pinf[2] = {std::numeric_limits<float>::infinity(), 0.0f};
    check(!float32_to_bf16_rows(bad_pinf, 1, 0, 4, 2, table, err), "+Inf rejected");
    float bad_ninf[2] = {-std::numeric_limits<float>::infinity(), 0.0f};
    check(!float32_to_bf16_rows(bad_ninf, 1, 0, 4, 2, table, err), "-Inf rejected");

    // Null and out-of-bounds rejection.
    check(!float32_to_bf16_rows(nullptr, 1, 0, 4, 2, table, err), "null rows rejected");
    check(!float32_to_bf16_rows(rows, 0, 0, 4, 2, table, err), "n_rows=0 rejected");
    check(!float32_to_bf16_rows(rows, 1, -1, 4, 2, table, err), "at<0 rejected");
    check(!float32_to_bf16_rows(rows, 2, 3, 4, 2, table, err), "past capacity rejected");
}

void test_pos3_table() {
    using basalt::dense::Pos3Table;
    Pos3Table tab;
    int32_t out[3] = {};
    std::string err;

    // Empty fallback to pos + rope_delta.
    tab.fill(5, 3, out);
    check(out[0] == 8 && out[1] == 8 && out[2] == 8, "empty fallback uses pos + rope_delta");

    // Explicit 3D coords after linear gap [0, 1].
    const int32_t frame[6] = {10, 2, 3, 10, 2, 4};
    check(tab.set(frame, 2, 2, 12, 16, err), "set at=2 succeeds");
    tab.fill(0, 99, out);
    check(out[0] == 0 && out[1] == 0 && out[2] == 0, "gap pos 0 filled linearly from 0");
    tab.fill(1, 99, out);
    check(out[0] == 1 && out[1] == 1 && out[2] == 1, "gap pos 1 filled linearly from 0");
    tab.fill(2, 99, out);
    check(out[0] == 10 && out[1] == 2 && out[2] == 3, "explicit pos 2");
    tab.fill(3, 99, out);
    check(out[0] == 10 && out[1] == 2 && out[2] == 4, "explicit pos 3");
    tab.fill(4, 99, out);
    check(out[0] == 12 && out[1] == 12 && out[2] == 12, "linear continuation pos 4");
    tab.fill(6, 99, out);
    check(out[0] == 14 && out[1] == 14 && out[2] == 14, "linear continuation pos 6");

    // Snapshot get/restore state rewind.
    int64_t saved_end = 0;
    int32_t saved_next = 0;
    tab.get_state(saved_end, saved_next);
    check(saved_end == 4 && saved_next == 12, "get_state returns (4, 12)");

    const int32_t later[3] = {20, 1, 1};
    check(tab.set(later, 1, 6, 25, 16, err), "set at=6 with gap succeeds");
    tab.fill(4, 0, out);
    check(out[0] == 12 && out[1] == 12 && out[2] == 12, "gap pos 4 filled from prev next=12");
    tab.fill(5, 0, out);
    check(out[0] == 13 && out[1] == 13 && out[2] == 13, "gap pos 5 filled from prev next=12");
    tab.fill(6, 0, out);
    check(out[0] == 20 && out[1] == 1 && out[2] == 1, "explicit pos 6");

    tab.restore_state(saved_end, saved_next);
    tab.fill(4, 0, out);
    check(out[0] == 12 && out[1] == 12 && out[2] == 12, "restored continuation pos 4");

    // Out-of-bounds rejection.
    check(!tab.set(later, 1, 16, 30, 16, err), "past max_context rejected");
    check(!tab.set(nullptr, 1, 0, 1, 16, err), "null pos3 rejected");

    // Clear resets to fallback.
    tab.clear();
    tab.fill(5, 2, out);
    check(out[0] == 7 && out[1] == 7 && out[2] == 7, "clear restores linear fallback");
}

}  // namespace

int main() {
    test_input_rows();
    test_pos3_table();
    std::printf("dense_serve_ext_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
