// tests/kernels/mmvq_mx_parity.cu - the tensor-core products of MXFP8 (type 46) and BF16 (type 30) matrices, against
// exact references on the host (synthetic, at DeepSeek-V4.1's projection, head and DSpark drafter shapes; GPU, no
// model):
//
//   native_mmvq 46 / 30   every output against the double-precision sum of the exact weight values times the exact Q8_1
//                         values the GPU quantized (tolerance: fp32 accumulation, 2^-20 of the sum of magnitudes); every
//                         column of a T-column call bitwise equal to its single-column call, T from 1 to 40
//
//     build/mmvq_mx_parity [--bench]    --bench: decode GB/s (one and eight columns) at the model's shapes
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using basalt::kernels::native_mmvq;
using basalt::kernels::native_quantize_q8_1;

int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mmvq_mx_parity: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

double e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return NAN;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }
double bf16(uint16_t u) {
    const uint32_t b = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
double half_lo(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)), "malloc");
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

// A matrix of `rows` x `cols` in type 46 (block_mxfp8 rows) or 30 (BF16 rows), and its exact values.
struct Matrix {
    int type, rows, cols;
    std::vector<uint8_t> bytes;
    std::vector<double> v;   // [rows][cols]
};
Matrix make_matrix(int type, int rows, int cols, uint32_t seed) {
    Matrix m{type, rows, cols, {}, {}};
    std::mt19937 rng(seed);
    m.v.resize((size_t) rows * cols);
    if (type == 46) {
        const size_t rb = (size_t) cols / 128 * 132;
        m.bytes.resize(rb * rows);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < cols / 128; ++b) {
                uint8_t* blk = m.bytes.data() + r * rb + (size_t) b * 132;
                for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (116 + rng() % 8);
                for (int k = 0; k < 128; ++k) {
                    uint8_t c = (uint8_t) rng();
                    if ((c & 0x7F) == 0x7F) c = 0x38;
                    blk[4 + k] = c;
                    m.v[(size_t) r * cols + 128 * b + k] = e4m3(c) * ue8m0(blk[k / 32]);
                }
            }
    } else {
        std::normal_distribution<float> nd(0.0f, 0.02f);
        m.bytes.resize((size_t) rows * cols * 2);
        for (size_t i = 0; i < (size_t) rows * cols; ++i) {
            float f = nd(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t) (u >> 16);
            std::memcpy(m.bytes.data() + 2 * i, &b, 2);
            m.v[i] = bf16(b);
        }
    }
    return m;
}

__global__ void sweep_kernel(const uint4* p, size_t n, unsigned* sink) {
    uint4 a{};
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x9E3779B9u) *sink = 1;
}

// The time of one call with L2 cold (a 256 MiB buffer read before it: clean lines, none of the call's), the median of
// `reps`.
template <class F>
double cold_us(F&& call, cudaStream_t s, int reps = 15) {
    static void* flush = nullptr;
    const size_t fb = (size_t) 256 << 20;
    if (!flush) {
        ck(cudaMalloc(&flush, fb + 16), "malloc flush");
        ck(cudaMemset(flush, 1, fb + 16), "flush fill");
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<double> t;
    for (int i = 0; i < reps + 2; ++i) {
        sweep_kernel<<<1024, 256, 0, s>>>((const uint4*) flush, fb / 16, (unsigned*) ((char*) flush + fb));
        cudaEventRecord(a, s);
        call();
        cudaEventRecord(b, s);
        ck(cudaEventSynchronize(b), "bench");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        if (i >= 2) t.push_back(1e3 * ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void native_case(const Matrix& m, int max_cols, bool bench) {
    const int n_in = m.cols, n_out = m.rows;
    if (bench) max_cols = std::max(max_cols, 8);
    std::mt19937 rng(7 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) max_cols * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * max_cols), "malloc q");
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * max_cols), "malloc y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, n_in, max_cols, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> q = host((const uint8_t*) d_q, qrow * max_cols);
    // the activations' exact values
    std::vector<double> xv((size_t) max_cols * n_in);
    for (int c = 0; c < max_cols; ++c)
        for (int b = 0; b < n_in / 32; ++b) {
            const uint8_t* blk = q.data() + c * qrow + (size_t) b * 36;
            const double d = half_lo(blk);
            for (int k = 0; k < 32; ++k) xv[(size_t) c * n_in + 32 * b + k] = d * (int8_t) blk[4 + k];
        }
    const char* tn = m.type == 46 ? "MXFP8" : "BF16";
    // single columns: the references
    std::vector<std::vector<float>> single(max_cols);
    double worst = 0.0;
    for (int c = 0; c < max_cols; ++c) {
        native_mmvq(m.type, d_w, (const uint8_t*) d_q + c * qrow, d_y1, n_in, n_out, 1, s);
        single[c] = host(d_y1, n_out);
        for (int r = 0; r < n_out; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double p = m.v[(size_t) r * n_in + k] * xv[(size_t) c * n_in + k];
                sum += p;
                mag += std::fabs(p);
            }
            const double err = std::fabs((double) single[c][r] - sum) / std::max(mag, 1e-30);
            worst = std::max(worst, std::isfinite(single[c][r]) ? err : 1e9);
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "%s [%d x %d] vs exact sums, %d columns (worst %.2e of |sum|)", tn, n_out, n_in,
                  max_cols, worst);
    check(worst < std::ldexp(1.0, -20), what);
    bool same = true;
    for (int T : {2, 3, 8, 9, 16, 17, 31, 33, 40}) {
        if (T > max_cols) continue;
        native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, T, s);
        const std::vector<float> y = host(d_y, (size_t) n_out * T);
        for (int c = 0; c < T && same; ++c) same = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
    }
    std::snprintf(what, sizeof what, "%s [%d x %d]: T-column calls bitwise equal to single-column calls", tn, n_out, n_in);
    check(same, what);
    if (bench) {
        for (int T : {1, 8}) {
            const double us = cold_us([&] { native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, T, s); }, s);
            std::printf("  bench %-5s [%6d x %5d] T=%d  %8.1f us  %7.1f GB/s of weights (L2 cold)\n", tn, n_out, n_in, T,
                        us, (double) m.bytes.size() / (us * 1e3));
        }
    }
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaFree(d_y1);
    cudaStreamDestroy(s);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mmvq_mx_parity: no GPU\n");
        return 77;
    }
    std::printf("native_mmvq MXFP8 / BF16 (tensor cores, Q8_1 activations)\n");
    // DeepSeek-V4.1's projections: q_a [1280 x 5120], kv [512 x 5120], q_b [32768 x 1280], o_b [5120 x 8192]
    native_case(make_matrix(46, 1280, 5120, 1), 40, bench);
    native_case(make_matrix(46, 512, 5120, 2), 17, bench);
    native_case(make_matrix(46, 4096, 1280, 3), 17, bench);
    native_case(make_matrix(46, 256, 4224, 8), 17, false);       // 32-warp path with a block tail past 32 blocks
    native_case(make_matrix(30, 1024, 5120, 4), 33, bench);
    native_case(make_matrix(30, 128, 160, 9), 17, false);        // short-K BF16 (nb < 128)
    native_case(make_matrix(30, 256, 4192, 10), 17, false);      // 32-warp BF16 with a block tail past 32 blocks
    // The DSpark drafter's own tensors, as the 1214 pack stores them (MXFP8 rows, BF16 markov weights elsewhere)
    native_case(make_matrix(46, 15360, 5120, 21), 9, bench);     // fc.weight
    native_case(make_matrix(46, 5120, 512, 22), 9, false);       // blk.N.attn_kv.weight
    native_case(make_matrix(46, 5120, 2304, 23), 17, false);     // blk.N.ffn_gate_shexp.weight
    if (bench) {
        native_case(make_matrix(46, 32768, 1280, 5), 1, true);
        native_case(make_matrix(46, 5120, 8192, 6), 1, true);
        native_case(make_matrix(30, 129280, 5120, 7), 1, true);   // the output head
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
