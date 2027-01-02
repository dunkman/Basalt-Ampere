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
    // Monotonic step-down as required KV-pool headroom grows (dry-run largest_context invariant).
    int prev = 4096;
    const size_t free_fixed = 2048 * kMiB;
    for (size_t hr_mib : {512u, 1024u, 1280u, 1536u, 1792u, 2048u}) {
        const int r = choose_chunk_rows(4096, 512, free_fixed, hr_mib * kMiB, linear_bytes);
        check(r <= prev, "step-down is non-increasing as headroom grows");
        prev = r;
    }
    check(prev == 512, "large headroom settles at min_rows 512");
    std::printf("qwen35_chunk_plan_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
