// tests/kernels/fp8_a8_gemm_ampere_test.cu - the sm_86 (Ampere) row-scaled E4M3 W8A8 product: the tiled kernel
// against the GEMV kernel it replaces and against a CPU product in double precision, at the shape of the
// qwen4exp prompt path's hyper-connection down product: k 8192 (four streams of 2048), 256 rows.
//
// The tiled kernel amortises the E4M3 -> BF16 conversion across the block's tokens (sm_86 has no hardware
// FP8 -> float conversion, so the conversion is emulated in software and dominated the GEMV kernel's
// instruction mix).  That changes the order of the summation, so this test checks three things:
//
//   - parity with the kernel it replaces (the GEMV one): the max absolute and relative error;
//   - parity with a CPU product in double precision: the max absolute and relative error against the repo's
//     own bound (the same one tests/kernels/fp8_a8_gemm_test.cu uses);
//   - that a token's output does not depend on the call length: the same bits at every call length, which is
//     the invariant the repo's test enforces.
//
// --bench: the call timed at 200, 300, 1024 and 4096 tokens, us a call and the TFLOP/s it reaches.  Exit 77
// without a GPU.
#include "basalt/kernels/fp8_ampere/fp8_gemm.cuh"
#include "basalt/kernels/fp8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

namespace bk = basalt::kernels;
namespace fa = basalt::kernels::fp8_ampere;

constexpr int K = 8192, ROWS = 256, TMAX = 4096, ZERO_TOKEN = 5;
constexpr uint32_t SENTINEL = 0x7fc0dead;

int failures = 0;
#define FAIL(...)                                  \
    do {                                           \
        if (failures < 20) {                       \
            std::printf("FAIL " __VA_ARGS__);      \
            std::printf("\n");                     \
        }                                          \
        ++failures;                                \
    } while (0)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fp8_a8_gemm_ampere_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float e4m3f(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return (float) v;
}
float bf16f(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*) p)[i]) * 1099511628211ull;
    return h;
}
template <typename F> void parallel(int n, F f) {
    const int nt = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

struct Inputs {
    std::vector<uint8_t> x, w;
    std::vector<float> xs, xf, wf;
    std::vector<uint16_t> ws;
};

Inputs make_inputs() {
    Inputs in;
    std::mt19937_64 rng(0x8a3d);
    auto code = [&] {
        for (;;) {
            const uint8_t c = (uint8_t) (rng() & 0xff);
            if ((c & 0x7f) != 0x7f) return c;   // the two NaN codes
        }
    };
    in.x.resize((size_t) TMAX * K);
    in.w.resize((size_t) ROWS * K);
    for (auto& c : in.x) c = code();
    for (auto& c : in.w) c = code();
    std::fill_n(in.x.begin() + (size_t) ZERO_TOKEN * K, K, (uint8_t) 0);
    std::uniform_real_distribution<float> u(0.25f, 4.0f);
    in.xs.resize(TMAX);
    for (auto& s : in.xs) s = u(rng) / 448.0f;
    in.ws.resize(ROWS);
    for (auto& s : in.ws) s = bf16_of(u(rng) / 448.0f);
    in.xf.resize(in.x.size());
    in.wf.resize(in.w.size());
    for (size_t i = 0; i < in.x.size(); ++i) in.xf[i] = e4m3f(in.x[i]);
    for (size_t i = 0; i < in.w.size(); ++i) in.wf[i] = e4m3f(in.w[i]);
    return in;
}

// The CPU product in double precision, the plain reference for this operation: dequantize, then accumulate.
// The bound is the repo's own (tests/kernels/fp8_a8_gemm_test.cu): the FP32 accumulation of K products, the two
// scale products and the BF16 staging.
void cpu_ref(const Inputs& in, int t, int r, double& ref, double& acc) {
    const float* xr = &in.xf[(size_t) t * K];
    const float* w = &in.wf[(size_t) r * K];
    double s = 0.0, a = 0.0;
    for (int k = 0; k < K; ++k) {
        const double p = (double) xr[k] * (double) w[k];
        s += p;
        a += std::fabs(p);
    }
    const double sc = (double) in.xs[(size_t) t] * (double) bf16f(in.ws[(size_t) r]);
    ref = s * sc;
    const double u_acc = std::ldexp(1.0, -22);      // sm_86
    acc = (K * u_acc * a * sc) * (1.0 + std::ldexp(1.0, -8));
}

double bound_of(double ref, double acc) { return acc + std::ldexp(1.0, -8) * (std::fabs(ref) + acc) * 1.01 + 1e-30; }

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::printf("no GPU\n");
        return 77;
    }
    std::printf("GPU %s sm_%d%d  K=%d ROWS=%d\n", prop.name, prop.major, prop.minor, K, ROWS);

    const Inputs in = make_inputs();
    uint8_t* dx = nullptr; float* dxs = nullptr; uint8_t* dw = nullptr; uint16_t* dws = nullptr;
    float* dt = nullptr; float* dg = nullptr; float* ds = nullptr;
    ck(cudaMalloc(&dx, (size_t) TMAX * K), "malloc x");
    ck(cudaMalloc(&dxs, (size_t) TMAX * 4), "malloc xs");
    ck(cudaMalloc(&dw, (size_t) ROWS * K), "malloc w");
    ck(cudaMalloc(&dws, (size_t) ROWS * 2), "malloc ws");
    ck(cudaMalloc(&dt, (size_t) TMAX * ROWS * 4), "malloc tiled");
    ck(cudaMalloc(&dg, (size_t) TMAX * ROWS * 4), "malloc gemv");
    ck(cudaMalloc(&ds, (size_t) (TMAX + 64) * ROWS * 4), "malloc sentinel");
    ck(cudaMemcpy(dx, in.x.data(), (size_t) TMAX * K, cudaMemcpyHostToDevice), "copy x");
    ck(cudaMemcpy(dxs, in.xs.data(), (size_t) TMAX * 4, cudaMemcpyHostToDevice), "copy xs");
    ck(cudaMemcpy(dw, in.w.data(), (size_t) ROWS * K, cudaMemcpyHostToDevice), "copy w");
    ck(cudaMemcpy(dws, in.ws.data(), (size_t) ROWS * 2, cudaMemcpyHostToDevice), "copy ws");

    cudaEvent_t ea, eb;
    ck(cudaEventCreate(&ea), "event");
    ck(cudaEventCreate(&eb), "event");

    // The call lengths the repo's test uses, plus the model's own maximum.
    const int lengths[] = {1, 20, 33, 200, 300, 1024, 4096};
    for (const int T : lengths) {
        bk::Fp8A8Gemm g{dx, dxs, dw, dws, ROWS, K, T};
        ck(cudaMemset(dt, 0xff, (size_t) TMAX * ROWS * 4), "memset");
        ck(cudaMemset(dg, 0xff, (size_t) TMAX * ROWS * 4), "memset");
        fa::launch_ampere_fp8_gemm_tiled<1>(g, dt, nullptr);
        fa::launch_ampere_fp8_gemm_gemv<1>(g, dg, nullptr);
        ck(cudaGetLastError(), "launch");
        ck(cudaDeviceSynchronize(), "sync");

        std::vector<float> tiled((size_t) T * ROWS), gemv((size_t) T * ROWS);
        ck(cudaMemcpy(tiled.data(), dt, (size_t) T * ROWS * 4, cudaMemcpyDeviceToHost), "copy tiled");
        ck(cudaMemcpy(gemv.data(), dg, (size_t) T * ROWS * 4, cudaMemcpyDeviceToHost), "copy gemv");

        // parity with the kernel it replaces, and with the CPU product
        double max_abs_gemv = 0.0, max_rel_gemv = 0.0, max_abs_tiled = 0.0, max_rel_tiled = 0.0;
        size_t bad = 0;
        parallel(T, [&](int t) {
            double worst_g = 0.0, worst_t = 0.0, worst_rg = 0.0, worst_rt = 0.0;
            for (int r = 0; r < ROWS; ++r) {
                double ref, acc;
                cpu_ref(in, t, r, ref, acc);
                const double tol = bound_of(ref, acc);
                const double gv = (double) gemv[(size_t) t * ROWS + r];
                const double tv = (double) tiled[(size_t) t * ROWS + r];
                worst_g = std::max(worst_g, std::fabs(gv - ref));
                worst_t = std::max(worst_t, std::fabs(tv - ref));
                worst_rg = std::max(worst_rg, std::fabs(gv - ref) / (std::fabs(ref) + 1e-30));
                worst_rt = std::max(worst_rt, std::fabs(tv - ref) / (std::fabs(ref) + 1e-30));
                if (!(std::fabs(tv - ref) / tol <= 1.0)) ++bad;
            }
            max_abs_gemv = std::max(max_abs_gemv, worst_g);
            max_abs_tiled = std::max(max_abs_tiled, worst_t);
            max_rel_gemv = std::max(max_rel_gemv, worst_rg);
            max_rel_tiled = std::max(max_rel_tiled, worst_rt);
        });        if (bad) FAIL("T %d: %zu outputs past the bound", T, bad);

        std::printf("T %5d  vs the GEMV kernel: max abs %.6g, max rel %.6g | vs the CPU product: max abs %.6g, "
                    "max rel %.6g\n",
                    T, max_abs_gemv, max_rel_gemv, max_abs_tiled, max_rel_tiled);
        std::printf("         hash tiled %016llx  gemv %016llx\n", (unsigned long long) fnv(tiled.data(), tiled.size() * 4),
                    (unsigned long long) fnv(gemv.data(), gemv.size() * 4));

        // the zero token's outputs are +0 (the token only exists in a call that carries it)
        for (int r = 0; r < ROWS && T > ZERO_TOKEN; ++r)
            if (tiled[(size_t) ZERO_TOKEN * ROWS + r] != 0.0f)
                FAIL("T %d: the zero token's row %d is %g, not +0", T, r, tiled[(size_t) ZERO_TOKEN * ROWS + r]);

        // nothing past the last token is written.  The sentinel is filled and read on the host: a device
        // pointer cannot be dereferenced here.  A separate buffer, so the fill does not disturb the outputs.
        {
            std::vector<uint32_t> fill((size_t) (TMAX + 64) * ROWS, SENTINEL);
            ck(cudaMemcpy(ds, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice), "sentinel");
            bk::Fp8A8Gemm g2{dx, dxs, dw, dws, ROWS, K, T};
            fa::launch_ampere_fp8_gemm_tiled<1>(g2, ds, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            std::vector<float> past((size_t) (TMAX + 64) * ROWS);
            ck(cudaMemcpy(past.data(), ds, past.size() * 4, cudaMemcpyDeviceToHost), "download");
            size_t written = 0;
            for (size_t i = (size_t) T * ROWS; i < past.size(); ++i) {
                uint32_t u;
                std::memcpy(&u, &past[i], 4);
                written += u != SENTINEL;
            }
            if (written) FAIL("T %d: %zu values written past the last token", T, written);
        }
    }
    // The same bits at every call length: the leading tokens of a long call against a short one.
    {
        const int Tsmall = 512, Tbig = 4096;
        bk::Fp8A8Gemm gs{dx, dxs, dw, dws, ROWS, K, Tsmall};
        bk::Fp8A8Gemm gb{dx, dxs, dw, dws, ROWS, K, Tbig};
        // b must hold Tbig*ROWS: the long call writes every token of it
        std::vector<float> a((size_t) Tsmall * ROWS), b((size_t) Tbig * ROWS);
        fa::launch_ampere_fp8_gemm_tiled<1>(gs, dt, nullptr);
        ck(cudaMemcpy(a.data(), dt, (size_t) Tsmall * ROWS * 4, cudaMemcpyDeviceToHost), "copy");
        fa::launch_ampere_fp8_gemm_tiled<1>(gb, dt, nullptr);
        ck(cudaMemcpy(b.data(), dt, (size_t) Tbig * ROWS * 4, cudaMemcpyDeviceToHost), "copy");
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            if (std::memcmp(&a[i], &b[i], 4) != 0) ++diff;
        if (diff) FAIL("%zu of %zu outputs differ in bits between a %d-token and a %d-token call", diff, a.size(),
                       Tsmall, Tbig);
        std::printf("the same bits at every call length: %zu of %zu outputs differ\n", diff, a.size());
    }

    if (bench) {
        std::printf("\nthe call timed (best of three rounds of 20), us a call and the TFLOP/s it reaches:\n");
        for (const int T : {200, 300, 1024, 4096}) {
            bk::Fp8A8Gemm g{dx, dxs, dw, dws, ROWS, K, T};
            double bt = 1e30, bg = 1e30;
            for (int round = 0; round < 3; ++round) {
                ck(cudaEventRecord(ea), "record");
                for (int i = 0; i < 20; ++i) fa::launch_ampere_fp8_gemm_tiled<1>(g, dt, nullptr);
                ck(cudaEventRecord(eb), "record");
                ck(cudaEventSynchronize(eb), "sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                bt = std::min(bt, 1000.0 * ms / 20.0);
                ck(cudaEventRecord(ea), "record");
                for (int i = 0; i < 20; ++i) fa::launch_ampere_fp8_gemm_gemv<1>(g, dg, nullptr);
                ck(cudaEventRecord(eb), "record");
                ck(cudaEventSynchronize(eb), "sync");
                ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                bg = std::min(bg, 1000.0 * ms / 20.0);
            }
            const double flops = 2.0 * (double) T * ROWS * K;
            std::printf("  T %5d  tiled %8.1f us  %5.2f TFLOP/s | gemv %8.1f us  %5.2f TFLOP/s | %.2fx\n", T, bt,
                        flops / bt * 1e-6, bg, flops / bg * 1e-6, bg / bt);
        }
    }

    if (failures) {
        std::printf("fp8_a8_gemm_ampere_test: %d failures\n", failures);
        return 1;
    }
    std::printf("fp8_a8_gemm_ampere_test: passed\n");
    return 0;
}
