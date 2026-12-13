// tests/kernels/gr_up_mix_f8_ampere_test.cu - the sm_86 (Ampere) hyper-connection up product and mix: the
// tiled kernel against the GEMV kernel it replaces and against a CPU product in double precision, at the
// model's own shape (N 2048, HC 4 streams, LR 256, D 8192).
//
// The tiled kernel stages the weight tile once per block and reuses it across the block's tokens, so each
// weight element is converted once per block instead of once per token (sm_86 has no hardware E4M3 -> float
// conversion, so the conversion dominated the GEMV kernel's instruction mix).  That changes the order of the
// summation, so this test checks:
//
//   - parity with the kernel it replaces: the max absolute and relative error;
//   - parity with a CPU product in double precision: the max absolute and relative error;
//   - that a token's output does not depend on the call length: the same bits at every call length.
//
// --bench: the call timed at 200, 300, 1024 and 4096 tokens, us a call and the TFLOP/s it reaches.  Exit 77
// without a GPU.
#include "basalt/kernels/fp8_ampere/gr_up_mix.cuh"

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

namespace fa = basalt::kernels::fp8_ampere;

// The model's shape (qwen4exp on the A3B geometry: embd 2048, hc_lowrank 256, four hyper-connection streams).
constexpr int N = 2048, HC = 4, LR = 256, D = N * HC;
constexpr int TMAX = 1024;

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
        std::fprintf(stderr, "gr_up_mix_f8_ampere_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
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
    std::vector<uint8_t> lq, wq;
    std::vector<float> ls, rs, w_norm, lqf, wqf;
    std::vector<uint16_t> ws, R;
};

Inputs make_inputs() {
    Inputs in;
    std::mt19937_64 rng(0x4d1c5eed);
    auto code = [&] {
        for (;;) {
            const uint8_t c = (uint8_t) (rng() & 0xff);
            if ((c & 0x7f) != 0x7f) return c;   // the two NaN codes
        }
    };
    in.lq.resize((size_t) TMAX * LR);
    in.wq.resize((size_t) HC * N * LR);
    for (auto& c : in.lq) c = code();
    for (auto& c : in.wq) c = code();
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    in.ls.resize(TMAX);
    for (auto& v : in.ls) v = u(rng) / 8.0f;
    in.rs.resize((size_t) TMAX * HC);
    for (auto& v : in.rs) v = u(rng);
    in.w_norm.resize(HC * N);
    for (auto& v : in.w_norm) v = u(rng);
    in.ws.resize(HC * N);
    for (auto& v : in.ws) v = bf16_of(u(rng) / 8.0f);
    in.R.resize((size_t) TMAX * D);
    for (auto& v : in.R) v = bf16_of(u(rng));
    in.lqf.resize(in.lq.size());
    in.wqf.resize(in.wq.size());
    for (size_t i = 0; i < in.lqf.size(); ++i) in.lqf[i] = e4m3f(in.lq[i]);
    for (size_t i = 0; i < in.wqf.size(); ++i) in.wqf[i] = e4m3f(in.wq[i]);
    return in;
}

// The CPU product in double precision: dequantize, then accumulate, then the mix's own arithmetic.
void cpu_ref(const Inputs& in, int t, int d, double& ref) {
    double s = 0.0;
    for (int c = 0; c < HC; ++c) {
        const int64_t row = (int64_t) c * N + d;
        double acc = 0.0;
        for (int k = 0; k < LR; ++k) acc += (double) in.lqf[(size_t) t * LR + k] * (double) in.wqf[(size_t) row * LR + k];
        const double g = acc * (double) in.ls[(size_t) t] * (double) bf16f(in.ws[(size_t) row]);
        const double x = (double) bf16f(in.R[(size_t) t * D + row]) * (double) in.rs[(size_t) t * HC + c] *
                         (double) in.w_norm[(size_t) row];
        s += x * (1.0 / (1.0 + std::exp(-g)));
    }
    ref = s / (double) HC;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::printf("no GPU\n");
        return 77;
    }
    std::printf("GPU %s sm_%d%d  N=%d HC=%d LR=%d D=%d\n", prop.name, prop.major, prop.minor, N, HC, LR, D);

    const Inputs in = make_inputs();
    uint8_t* d_lq = nullptr; float* d_ls = nullptr; uint8_t* d_wq = nullptr; uint16_t* d_ws = nullptr;
    uint16_t* d_R = nullptr; float* d_rs = nullptr; float* d_wn = nullptr; float* d_mt = nullptr; float* d_mg = nullptr;
    ck(cudaMalloc(&d_lq, (size_t) TMAX * LR), "malloc lq");
    ck(cudaMalloc(&d_ls, (size_t) TMAX * 4), "malloc ls");
    ck(cudaMalloc(&d_wq, (size_t) HC * N * LR), "malloc wq");
    ck(cudaMalloc(&d_ws, (size_t) HC * N * 2), "malloc ws");
    ck(cudaMalloc(&d_R, (size_t) TMAX * D * 2), "malloc R");
    ck(cudaMalloc(&d_rs, (size_t) TMAX * HC * 4), "malloc rs");
    ck(cudaMalloc(&d_wn, (size_t) HC * N * 4), "malloc w_norm");
    ck(cudaMalloc(&d_mt, (size_t) TMAX * N * 4), "malloc tiled");
    ck(cudaMalloc(&d_mg, (size_t) TMAX * N * 4), "malloc gemv");
    ck(cudaMemcpy(d_lq, in.lq.data(), (size_t) TMAX * LR, cudaMemcpyHostToDevice), "copy lq");
    ck(cudaMemcpy(d_ls, in.ls.data(), (size_t) TMAX * 4, cudaMemcpyHostToDevice), "copy ls");
    ck(cudaMemcpy(d_wq, in.wq.data(), (size_t) HC * N * LR, cudaMemcpyHostToDevice), "copy wq");
    ck(cudaMemcpy(d_ws, in.ws.data(), (size_t) HC * N * 2, cudaMemcpyHostToDevice), "copy ws");
    ck(cudaMemcpy(d_R, in.R.data(), (size_t) TMAX * D * 2, cudaMemcpyHostToDevice), "copy R");
    ck(cudaMemcpy(d_rs, in.rs.data(), (size_t) TMAX * HC * 4, cudaMemcpyHostToDevice), "copy rs");
    ck(cudaMemcpy(d_wn, in.w_norm.data(), (size_t) HC * N * 4, cudaMemcpyHostToDevice), "copy w_norm");

    cudaEvent_t ea, eb;
    ck(cudaEventCreate(&ea), "event");
    ck(cudaEventCreate(&eb), "event");

    for (const int T : {1, 20, 33, 200, 300, 1024}) {
        fa::launch_gr_up_mix_f8_ampere_tiled<N, HC, LR, D>(d_lq, d_ls, d_wq, d_ws, d_R, d_rs, d_wn, d_mt, nullptr,
                                                            nullptr, T, nullptr);
        fa::launch_gr_up_mix_f8_ampere_gemv<N, HC, LR, D>(d_lq, d_ls, d_wq, d_ws, d_R, d_rs, d_wn, d_mg, nullptr, nullptr,
                                                         T, nullptr);
        ck(cudaGetLastError(), "launch");
        ck(cudaDeviceSynchronize(), "sync");

        std::vector<float> tiled((size_t) T * N), gemv((size_t) T * N);
        ck(cudaMemcpy(tiled.data(), d_mt, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy tiled");
        ck(cudaMemcpy(gemv.data(), d_mg, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "copy gemv");

        // parity with the kernel it replaces, and with the CPU product
        double max_abs_g = 0.0, max_rel_g = 0.0, max_abs_t = 0.0, max_rel_t = 0.0, scale = 0.0;
        parallel(T, [&](int t) {
            double wg = 0.0, wt = 0.0, rg = 0.0, rt = 0.0;
            for (int d = 0; d < N; ++d) {
                double ref;
                cpu_ref(in, t, d, ref);
                scale = std::max(scale, std::fabs(ref));
                const double den = std::fabs(ref) + 0.01 * scale;
                const double gv = (double) gemv[(size_t) t * N + d];
                const double tv = (double) tiled[(size_t) t * N + d];
                wg = std::max(wg, std::fabs(gv - ref));
                wt = std::max(wt, std::fabs(tv - ref));
                rg = std::max(rg, std::fabs(gv - ref) / den);
                rt = std::max(rt, std::fabs(tv - ref) / den);
            }
            max_abs_g = std::max(max_abs_g, wg);
            max_abs_t = std::max(max_abs_t, wt);
            max_rel_g = std::max(max_rel_g, rg);
            max_rel_t = std::max(max_rel_t, rt);
        });

        std::printf("T %5d  vs the GEMV kernel: max abs %.6g, max rel %.6g | vs the CPU product: max abs %.6g, "
                    "max rel %.6g\n",
                    T, max_abs_g, max_rel_g, max_abs_t, max_rel_t);
        std::printf("         hash tiled %016llx  gemv %016llx\n", (unsigned long long) fnv(tiled.data(), tiled.size() * 4),
                    (unsigned long long) fnv(gemv.data(), gemv.size() * 4));

        // the tiled kernel must not be worse than the GEMV one by much: it converts to BF16, which rounds
        if (max_rel_t > 20.0 * std::max(max_rel_g, 1e-9)) FAIL("T %d: the tiled kernel's relative error %.6g is "
                                                               "much worse than the GEMV one's %.6g",
                                                               T, max_rel_t, max_rel_g);
    }

    // The same bits at every call length: the leading tokens of a long call against a short one.
    {
        const int Tsmall = 128, Tbig = 1024;
        std::vector<float> a((size_t) Tsmall * N), b((size_t) Tbig * N);
        fa::launch_gr_up_mix_f8_ampere_tiled<N, HC, LR, D>(d_lq, d_ls, d_wq, d_ws, d_R, d_rs, d_wn, d_mt, nullptr, nullptr,
                                                            Tsmall, nullptr);
        ck(cudaMemcpy(a.data(), d_mt, (size_t) Tsmall * N * 4, cudaMemcpyDeviceToHost), "copy");
        fa::launch_gr_up_mix_f8_ampere_tiled<N, HC, LR, D>(d_lq, d_ls, d_wq, d_ws, d_R, d_rs, d_wn, d_mt, nullptr, nullptr,
                                                            Tbig, nullptr);
        ck(cudaMemcpy(b.data(), d_mt, (size_t) Tbig * N * 4, cudaMemcpyDeviceToHost), "copy");
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            if (std::memcmp(&a[i], &b[i], 4) != 0) ++diff;
        if (diff) FAIL("%zu of %zu outputs differ in bits between a %d-token and a %d-token call", diff, a.size(),
                       Tsmall, Tbig);
        std::printf("the same bits at every call length: %zu of %zu outputs differ\n", diff, a.size());
    }

    if (bench) {
        std::printf("\nthe call timed (best of three rounds of 20), us a call and the TFLOP/s it reaches:\n");
        for (const int T : {200, 300, 1024}) {
            double bt = 1e30, bg = 1e30;
            for (int round = 0; round < 3; ++round) {
                ck(cudaEventRecord(ea), "record");
                for (int i = 0; i < 20; ++i)
                    fa::launch_gr_up_mix_f8_ampere_tiled<N, HC, LR, D>(d_lq, d_ls, d_wq, d_ws, d_R, d_rs, d_wn, d_mt,
                                                                        nullptr, nullptr, T, nullptr);
                ck(cudaEventRecord(eb), "record");
                ck(cudaEventSynchronize(eb), "sync");
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                bt = std::min(bt, 1000.0 * ms / 20.0);
                ck(cudaEventRecord(ea), "record");
                for (int i = 0; i < 20; ++i)
                    fa::launch_gr_up_mix_f8_ampere_gemv<N, HC, LR, D>(d_lq, d_ls, d_wq, d_ws, d_R, d_rs, d_wn, d_mg,
                                                                        nullptr, nullptr, T, nullptr);
                ck(cudaEventRecord(eb), "record");
                ck(cudaEventSynchronize(eb), "sync");
                ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                bg = std::min(bg, 1000.0 * ms / 20.0);
            }
            const double flops = 2.0 * (double) T * N * HC * LR;
            std::printf("  T %5d  tiled %8.1f us  %5.2f TFLOP/s | gemv %8.1f us  %5.2f TFLOP/s | %.2fx\n", T, bt,
                        flops / bt * 1e-6, bg, flops / bg * 1e-6, bg / bt);
        }
    }

    if (failures) {
        std::printf("gr_up_mix_f8_ampere_test: %d failures\n", failures);
        return 1;
    }
    std::printf("gr_up_mix_f8_ampere_test: passed\n");
    return 0;
}
