// tests/models/qwen35/chunk_plan_test.cpp - single-card prompt-chunk fallback sizing for KV pool headroom (host only).
#include "dense/chunk_plan.hpp"

#include <cstdio>

namespace {
int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

size_t linear_bytes(int rows) { return (size_t) rows * 256u * 1024u; }  // 256 KiB/row synthetic workspace
}  // namespace

int main() {
    using basalt::dense::choose_chunk_rows;
    constexpr size_t kMiB = 1024u * 1024u;
    check(choose_chunk_rows(4096, 512, 4096 * kMiB, 1024 * kMiB, linear_bytes) == 4096, "ample keeps 4096");
    check(choose_chunk_rows(4096, 512, 1100 * kMiB, 1024 * kMiB, linear_bytes) == 512, "tight drops to 512");
    check(choose_chunk_rows(4096, 512, 1550 * kMiB, 1024 * kMiB, linear_bytes) == 2048, "1550 MiB picks 2048");
    check(choose_chunk_rows(4096, 512, 1300 * kMiB, 1024 * kMiB, linear_bytes) == 1024, "1300 MiB picks 1024");
    check(choose_chunk_rows(4096, 512, 600 * kMiB, 1024 * kMiB, linear_bytes) == 512, "below headroom returns 512");
    check(choose_chunk_rows(256, 512, 4096 * kMiB, 1024 * kMiB, linear_bytes) == 256, "max < min returns max");
    std::printf("qwen35_chunk_plan_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
